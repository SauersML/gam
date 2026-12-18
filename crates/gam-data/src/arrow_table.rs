//! Tables that arrive typed: Arrow record batches and Parquet files.

use crate::blocks::{BLOCK_ROWS, ColumnScan, Reads, RowBlock, TableBuilder};
use crate::error::DataError;
use crate::levels::canonical_level_bits;
use crate::load::{projected_headers, resolve_requested_columns};
use crate::table::{
    ColumnKindTag, DataSchema, EncodedDataset, UnseenCategoryPolicy, check_names,
    project_encoded_to_schema,
};
use arrow::array::{Array, ArrayRef, AsArray};
use arrow::compute::{TakeOptions, cast, take};
use arrow::datatypes::{DataType, Float64Type};
use arrow::record_batch::{RecordBatch, RecordBatchReader};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

/// The type of a column's values, whatever dictionaries they are stored in. A dictionary says
/// nothing about the kind: pyarrow uses them for low-cardinality columns, numeric ones included.
fn value_type(data_type: &DataType) -> &DataType {
    match data_type {
        DataType::Dictionary(_, values) => value_type(values),
        plain => plain,
    }
}

fn is_string(data_type: &DataType) -> bool {
    matches!(
        value_type(data_type),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

/// How a typed column is read: strings are labels, and numbers are numbers
/// unless the formula uses the column as a factor.
fn reads_of(data_type: &DataType, is_factor: bool) -> Reads<'static> {
    if is_factor || is_string(data_type) {
        Reads::Labels
    } else {
        Reads::Numbers
    }
}

/// Encode one column of a batch into the `cells` of its row block. A missing cell is NaN in either
/// kind of column: which columns the model reads is not known here, and the fit and prediction
/// boundaries refuse a missing value in one it does.
fn encode_column<'v>(
    column: &ArrayRef,
    name: &str,
    first_row: usize,
    reads: &Reads<'_>,
    scan: &mut ColumnScan,
    cells: impl Iterator<Item = &'v mut f64>,
) -> Result<(), DataError> {
    let undecodable = |error: arrow::error::ArrowError| DataError::ParseError {
        reason: format!("failed to decode Arrow column '{name}': {error}"),
    };
    let mut column = column.clone();
    while let Some(dictionary) = column.as_any_dictionary_opt() {
        let bounds = Some(TakeOptions { check_bounds: true });
        column = take(dictionary.values(), dictionary.keys(), bounds).map_err(undecodable)?;
    }

    let encode_label = |scan: &mut ColumnScan, i: usize, label: Option<&str>| {
        scan.levels.encode(name, first_row + i, label)
    };
    let cells = cells.enumerate();
    match column.data_type() {
        DataType::Utf8 => {
            for ((i, cell), label) in cells.zip(column.as_string::<i32>()) {
                *cell = encode_label(scan, i, label)?;
            }
        }
        DataType::LargeUtf8 => {
            for ((i, cell), label) in cells.zip(column.as_string::<i64>()) {
                *cell = encode_label(scan, i, label)?;
            }
        }
        DataType::Utf8View => {
            for ((i, cell), label) in cells.zip(column.as_string_view()) {
                *cell = encode_label(scan, i, label)?;
            }
        }
        // A whole number's level is its digits. `f64` would make one level of IDs above 2^53.
        whole if whole.is_integer() && matches!(reads, Reads::Labels) => {
            let digits = cast(&column, &DataType::Utf8).map_err(undecodable)?;
            for ((_, cell), label) in cells.zip(digits.as_string::<i32>()) {
                *cell = label.map_or(f64::NAN, |label| scan.levels.intern(label) as f64);
            }
        }
        number if number.is_numeric() || *number == DataType::Boolean => {
            let numbers = cast(&column, &DataType::Float64).map_err(undecodable)?;
            let numbers = numbers.as_primitive::<Float64Type>();
            if matches!(reads, Reads::Labels) {
                let mut codes = HashMap::<u64, f64>::new();
                for ((_, cell), value) in cells.zip(numbers) {
                    *cell = match value.filter(|value| value.is_finite()) {
                        // Adding zero turns -0 into 0, which is the same level.
                        Some(value) => *codes
                            .entry(canonical_level_bits(value))
                            .or_insert_with(|| {
                                scan.levels.intern(&(value + 0.0).to_string()) as f64
                            }),
                        None => f64::NAN,
                    };
                }
            } else {
                // A non-finite value stays as it is, so the fit boundary can name `inf`.
                for ((_, cell), value) in cells.zip(numbers) {
                    let value = value.unwrap_or(f64::NAN);
                    if value.is_finite() {
                        scan.number(value);
                    }
                    *cell = value;
                }
            }
        }
        other => {
            return Err(DataError::InvalidValue {
                reason: format!("unsupported Arrow column type {other:?} for column '{name}'"),
            });
        }
    }
    Ok(())
}

fn encode_batch(
    batch: &RecordBatch,
    first_row: usize,
    headers: &[String],
    reads: &[Reads<'_>],
) -> Result<RowBlock, DataError> {
    let width = headers.len();
    let mut block = RowBlock::new(width);
    block.values = vec![0.0; batch.num_rows() * width];
    if block.values.is_empty() {
        return Ok(block);
    }
    for (j, column) in batch.columns().iter().enumerate() {
        encode_column(
            column,
            &headers[j],
            first_row,
            &reads[j],
            &mut block.columns[j],
            block.values[j..].iter_mut().step_by(width),
        )?;
    }
    Ok(block)
}

/// Encode an Arrow record-batch stream.
///
/// `headers` are the normalized public names in the order of the columns. Arrow's schema supplies
/// only the types: `Utf8`, `LargeUtf8`, `Utf8View` (Polars' strings) and dictionaries of strings are
/// categorical, and integer, floating-point, decimal and boolean columns are numeric.
///
/// A numeric column named in `factors` is read as a factor, so that whole numbers which are one
/// number in `f64` stay two levels. These are the factors of the formula, or for a prediction the
/// categorical columns of the model's schema. A name without a column is ignored here; the formula
/// reports it.
pub fn encode_arrow_table(
    reader: &mut dyn RecordBatchReader,
    headers: Vec<String>,
    factors: &HashSet<&str>,
) -> Result<EncodedDataset, DataError> {
    check_names(&headers)?;
    let schema = reader.schema();
    if schema.fields().len() != headers.len() {
        return Err(DataError::SchemaMismatch {
            reason: format!(
                "Arrow schema has {} columns, but {} normalized headers were supplied",
                schema.fields().len(),
                headers.len()
            ),
        });
    }
    let reads: Vec<_> = schema
        .fields()
        .iter()
        .zip(&headers)
        .map(|(field, name)| reads_of(field.data_type(), factors.contains(name.as_str())))
        .collect();

    let mut table = TableBuilder::new(headers.len());
    let wave_rows = 4 * BLOCK_ROWS * gam_runtime::parallel::num_threads();
    let mut batches = reader.peekable();
    while batches.peek().is_some() {
        // Producers cut their tables into batches of any size, so batches are
        // gathered until they are worth encoding together, and long ones are cut.
        let mut pieces = Vec::new();
        let mut end = table.rows();
        let wave_end = end + wave_rows;
        while end < wave_end && let Some(batch) = batches.next() {
            let batch = batch.map_err(|error| DataError::ParseError {
                reason: format!("failed to read Arrow record batch: {error}"),
            })?;
            if !batch.schema().fields().iter().map(|field| field.data_type()).eq(
                schema.fields().iter().map(|field| field.data_type()),
            ) {
                return Err(DataError::SchemaMismatch {
                    reason: format!(
                        "an Arrow record batch has columns {:?}, but its table declares {:?}",
                        batch.schema().fields(),
                        schema.fields()
                    ),
                });
            }
            let rows = batch.num_rows();
            for start in (0..rows).step_by(BLOCK_ROWS) {
                pieces.push((end + start + 1, batch.slice(start, BLOCK_ROWS.min(rows - start))));
            }
            end += rows;
        }
        gam_runtime::parallel::install(|| -> Result<(), DataError> {
            let blocks: Vec<_> = pieces
                .par_iter()
                .map(|(first_row, piece)| encode_batch(piece, *first_row, &headers, &reads))
                .collect();
            table.append(blocks.into_iter().collect::<Result<_, _>>()?);
            Ok(())
        })?;
    }
    if table.rows() == 0 {
        return Err(DataError::EmptyInput {
            reason: "Arrow table data cannot be empty".to_string(),
        });
    }
    gam_runtime::parallel::install(|| table.finish(headers, &reads))
}

/// A Parquet file whose footer has been read.
struct ParquetFile<'p> {
    path: &'p Path,
    metadata: ArrowReaderMetadata,
    headers: Vec<String>,
}

impl<'p> ParquetFile<'p> {
    fn open(path: &'p Path) -> Result<Self, DataError> {
        let file = open_parquet(path)?;
        let metadata = ArrowReaderMetadata::load(&file, Default::default()).map_err(|error| {
            DataError::ParseError {
                reason: format!("failed to read parquet metadata '{}': {error}", path.display()),
            }
        })?;
        let headers = metadata.schema().fields().iter().map(|f| f.name().clone()).collect();
        Ok(Self {
            path,
            metadata,
            headers,
        })
    }

    /// Read the `selected` columns of every row group, in parallel over the
    /// groups, and give what `encode` makes of each batch to `take` in row
    /// order. `encode` is told the batch's first 1-based row.
    fn scan<T: Send>(
        &self,
        selected: &[usize],
        encode: impl Fn(&RecordBatch, usize) -> Result<T, DataError> + Sync,
        mut take: impl FnMut(Vec<T>),
    ) -> Result<(), DataError> {
        let read_error = |error: &dyn std::fmt::Display| DataError::ParseError {
            reason: format!("failed to read parquet '{}': {error}", self.path.display()),
        };
        let projection =
            ProjectionMask::roots(self.metadata.parquet_schema(), selected.iter().copied());
        let mut groups = Vec::new();
        let mut first_row = 1;
        for (index, group) in self.metadata.metadata().row_groups().iter().enumerate() {
            groups.push((index, first_row));
            first_row += usize::try_from(group.num_rows()).map_err(|error| read_error(&error))?;
        }
        let read = |&(index, mut first_row): &(usize, usize), out: &mut dyn FnMut(T)| {
            // Each group opens the file again: a cloned handle would share one
            // read position with the others.
            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
                open_parquet(self.path)?,
                self.metadata.clone(),
            )
            .with_row_groups(vec![index])
            .with_projection(projection.clone())
            .with_batch_size(BLOCK_ROWS)
            .build()
            .map_err(|error| read_error(&error))?;
            for batch in reader {
                let batch = batch.map_err(|error| read_error(&error))?;
                out(encode(&batch, first_row)?);
                first_row += batch.num_rows();
            }
            Ok::<_, DataError>(())
        };
        for wave in groups.chunks(rayon::current_num_threads()) {
            if let [group] = wave {
                // It may be the whole file, so no second copy of it is held.
                read(group, &mut |batch| take(vec![batch]))?;
                continue;
            }
            let encoded: Vec<Result<Vec<T>, DataError>> = wave
                .par_iter()
                .map(|group| {
                    let mut encoded = Vec::new();
                    read(group, &mut |batch| encoded.push(batch))?;
                    Ok(encoded)
                })
                .collect();
            for group in encoded {
                take(group?);
            }
        }
        Ok(())
    }
}

fn open_parquet(path: &Path) -> Result<File, DataError> {
    File::open(path).map_err(|error| DataError::ParseError {
        reason: format!("failed to open parquet '{}': {error}", path.display()),
    })
}

/// Load the requested columns of a Parquet file. A numeric column named in
/// `factors` is read as a factor.
pub(crate) fn load_parquet(
    path: &Path,
    requested_columns: &[String],
    factors: &HashSet<&str>,
) -> Result<EncodedDataset, DataError> {
    let file = ParquetFile::open(path)?;
    if file.headers.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "parquet file has no columns".to_string(),
        });
    }
    let selected = resolve_requested_columns(&file.headers, requested_columns)?;
    let headers = projected_headers(&file.headers, &selected);
    let reads: Vec<_> = selected
        .iter()
        .zip(&headers)
        .map(|(&index, name)| {
            let field = file.metadata.schema().field(index);
            reads_of(field.data_type(), factors.contains(name.as_str()))
        })
        .collect();
    let mut table = TableBuilder::new(headers.len());
    let rows = file.metadata.metadata().file_metadata().num_rows();
    table.reserve_rows(usize::try_from(rows).unwrap_or(0));
    file.scan(
        &selected,
        |batch, first_row| encode_batch(batch, first_row, &headers, &reads),
        |blocks| table.append(blocks),
    )?;
    if table.rows() == 0 {
        return Err(DataError::EmptyInput {
            reason: "parquet file has no rows".to_string(),
        });
    }
    table.finish(headers, &reads)
}

/// Load the requested columns of a Parquet file against a fitted model's
/// schema. A column the schema calls categorical is read as a factor, whatever
/// its type in the file, as the fit read it.
pub(crate) fn load_parquet_with_schema(
    path: &Path,
    schema: &DataSchema,
    unseen_policy: &UnseenCategoryPolicy,
    requested_columns: &[String],
) -> Result<EncodedDataset, DataError> {
    let factors = schema
        .columns
        .iter()
        .filter(|column| column.kind == ColumnKindTag::Categorical)
        .map(|column| column.name.as_str())
        .collect();
    let inferred = load_parquet(path, requested_columns, &factors)?;
    project_encoded_to_schema(inferred, schema, unseen_policy)
}

/// One column's cells as text: integers are exact, floats use the shortest
/// text that round-trips (`17`, where Arrow's display writes `17.0`), and
/// every other type uses Arrow's display. A null is the empty string.
pub(crate) fn parquet_column_text(path: &Path, column: &str) -> Result<Vec<String>, DataError> {
    use arrow::array::{Float32Array, Float64Array};
    use arrow::util::display::{ArrayFormatter, FormatOptions};

    let file = ParquetFile::open(path)?;
    let selected = resolve_requested_columns(&file.headers, &[column.to_string()])?;
    let mut cells = Vec::new();
    file.scan(
        &selected,
        |batch, _| {
            let values = batch.column(0).as_any();
            if let Some(floats) = values.downcast_ref::<Float64Array>() {
                Ok(floats.iter().map(|v| v.map_or_else(String::new, |v| v.to_string())).collect::<Vec<_>>())
            } else if let Some(floats) = values.downcast_ref::<Float32Array>() {
                Ok(floats.iter().map(|v| v.map_or_else(String::new, |v| v.to_string())).collect::<Vec<_>>())
            } else {
                ArrayFormatter::try_new(batch.column(0), &FormatOptions::default())
                    .and_then(|text| {
                        (0..batch.num_rows())
                            .map(|row| text.value(row).try_to_string())
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .map_err(|error| DataError::InvalidValue {
                        reason: format!("cannot render parquet column '{column}' as text: {error}"),
                    })
            }
        },
        |batches| cells.extend(batches.into_iter().flatten()),
    )?;
    Ok(cells)
}

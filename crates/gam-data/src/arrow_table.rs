//! Tables that arrive typed: Arrow record batches and Parquet files.

use crate::blocks::{BLOCK_ROWS, ColumnScan, Reads, RowBlock, TableBuilder, table_of_blocks};
use crate::error::DataError;
use crate::load::{projected_headers, resolve_requested_columns, visited_columns};
use crate::table::{
    DataSchema, EncodedDataset, UnseenCategoryPolicy, project_encoded_to_schema,
    project_rows_to_schema,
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
use std::ops::ControlFlow;
use std::path::Path;

/// The type of a column's values, whatever dictionaries they are stored in.
///
/// Dictionary encoding is a *storage* detail, not a semantic type: pyarrow
/// dictionary-encodes low-cardinality columns by default, including numeric
/// ones (integer factor levels, small enums stored as ints).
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

/// Encode one column of a batch into the `cells` of its row block. A missing
/// cell is NaN in either kind of column: which columns the model reads is not
/// known here, and the fit and prediction boundaries refuse a missing value in
/// one it does.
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
        number if number.is_numeric() || *number == DataType::Boolean => {
            let numbers = cast(&column, &DataType::Float64).map_err(undecodable)?;
            let numbers = numbers.as_primitive::<Float64Type>();
            if matches!(reads, Reads::Labels) {
                let mut codes = HashMap::<u64, f64>::new();
                for ((_, cell), value) in cells.zip(numbers) {
                    *cell = match value.filter(|value| value.is_finite()) {
                        Some(value) => *codes
                            .entry(value.to_bits())
                            .or_insert_with(|| scan.levels.intern(&value.to_string()) as f64),
                        None => f64::NAN,
                    };
                }
            } else {
                // A non-finite value is kept as it is, so the fit boundary can
                // name `inf` as every other source's does.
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

/// Infer and encode an Arrow record-batch stream into gam's native dataset.
///
/// `headers` supplies the already-normalized public column names in record-
/// batch column order. The Arrow schema supplies only physical types: integer,
/// unsigned integer, floating-point, decimal and boolean columns remain
/// numeric, while `Utf8`, `LargeUtf8`, `Utf8View` (Polars' string layout), and
/// string-valued dictionaries become categorical.
pub fn encode_arrow_record_batch_reader_with_inferred_schema(
    reader: &mut dyn RecordBatchReader,
    headers: Vec<String>,
) -> Result<EncodedDataset, DataError> {
    if headers.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "Arrow table must have at least one header column".to_string(),
        });
    }
    let mut seen = HashSet::with_capacity(headers.len());
    for (column, header) in headers.iter().enumerate() {
        if header.trim().is_empty() {
            return Err(DataError::EmptyInput {
                reason: format!("Arrow header at column {} cannot be empty", column + 1),
            });
        }
        if !seen.insert(header.as_str()) {
            return Err(DataError::SchemaMismatch {
                reason: format!("duplicate Arrow header '{header}'"),
            });
        }
    }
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
    let reads: Vec<_> =
        schema.fields().iter().map(|field| reads_of(field.data_type(), false)).collect();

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
        for wave in groups.chunks(rayon::current_num_threads()) {
            let encoded: Vec<Result<Vec<T>, DataError>> = wave
                .par_iter()
                .map(|&(index, mut first_row)| {
                    // Each task opens the file again: a cloned handle would
                    // share one read position with the others.
                    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
                        open_parquet(self.path)?,
                        self.metadata.clone(),
                    )
                    .with_row_groups(vec![index])
                    .with_projection(projection.clone())
                    .with_batch_size(BLOCK_ROWS)
                    .build()
                    .map_err(|error| read_error(&error))?;
                    let mut encoded = Vec::new();
                    for batch in reader {
                        let batch = batch.map_err(|error| read_error(&error))?;
                        encoded.push(encode(&batch, first_row)?);
                        first_row += batch.num_rows();
                    }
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
/// schema, which already records each column's kind.
pub(crate) fn load_parquet_with_schema(
    path: &Path,
    schema: &DataSchema,
    unseen_policy: &UnseenCategoryPolicy,
    requested_columns: &[String],
) -> Result<EncodedDataset, DataError> {
    let inferred = load_parquet(path, requested_columns, &HashSet::new())?;
    project_encoded_to_schema(inferred, schema, unseen_policy)
}

/// Give the requested columns of a Parquet file, read against a fitted model's schema, to `visit` a
/// few record batches at a time, with the cells of `text_column` as text.
pub(crate) fn visit_parquet(
    path: &Path,
    requested_columns: &[String],
    text_column: Option<&str>,
    schema: &DataSchema,
    unseen_policy: &UnseenCategoryPolicy,
    mut visit: impl FnMut(EncodedDataset, Vec<String>) -> ControlFlow<()>,
) -> Result<(), DataError> {
    let read_error = |error: &dyn std::fmt::Display| DataError::ParseError {
        reason: format!("failed to read parquet '{}': {error}", path.display()),
    };
    let file = ParquetFile::open(path)?;
    let (selected, text) = visited_columns(&file.headers, requested_columns, text_column)?;
    let headers = projected_headers(&file.headers, &selected);
    let reads: Vec<_> = selected
        .iter()
        .map(|&index| reads_of(file.metadata.schema().field(index).data_type(), false))
        .collect();
    // A batch holds the columns it was asked for in file order.
    let mut read: Vec<usize> = selected.iter().copied().chain(text).collect();
    read.sort_unstable();
    read.dedup();
    let place = |index: &usize| read.partition_point(|other| other < index);
    let model_columns: Vec<usize> = selected.iter().map(place).collect();
    let text = text.map(|index| (place(&index), file.headers[index].as_str()));
    let projection = ProjectionMask::roots(file.metadata.parquet_schema(), read.iter().copied());
    // One reader in file order: a row group on every worker would hold as many rows as the groups
    // are long.
    let mut reader =
        ParquetRecordBatchReaderBuilder::new_with_metadata(open_parquet(path)?, file.metadata.clone())
            .with_projection(projection)
            .with_batch_size(BLOCK_ROWS)
            .build()
            .map_err(|error| read_error(&error))?;
    let mut first_row = 1;
    loop {
        let mut end = first_row;
        let mut batches = Vec::new();
        for batch in reader.by_ref().take(2 * rayon::current_num_threads()) {
            let batch = batch.map_err(|error| read_error(&error))?;
            let start = end;
            end += batch.num_rows();
            batches.push((start, batch));
        }
        if end == first_row {
            break;
        }
        let encoded: Vec<Result<_, DataError>> = batches
            .par_iter()
            .map(|(start, batch)| {
                let modelled = batch.project(&model_columns).map_err(|error| read_error(&error))?;
                let block = encode_batch(&modelled, *start, &headers, &reads)?;
                let cells = match text {
                    Some((place, name)) => text_cells(batch.column(place), name)?,
                    None => Vec::new(),
                };
                Ok((block, cells))
            })
            .collect();
        let (blocks, cells): (Vec<_>, Vec<_>) =
            encoded.into_iter().collect::<Result<Vec<_>, _>>()?.into_iter().unzip();
        let table = table_of_blocks(blocks, end - first_row, &headers, &reads)?;
        let table = project_rows_to_schema(table, first_row, schema, unseen_policy)?;
        if visit(table, cells.into_iter().flatten().collect()).is_break() {
            return Ok(());
        }
        first_row = end;
    }
    if first_row == 1 {
        return Err(DataError::EmptyInput {
            reason: "parquet file has no rows".to_string(),
        });
    }
    Ok(())
}

/// The cells of column `name` as text: integers are exact, floats use the
/// shortest text that round-trips (`17`, where Arrow's display writes `17.0`),
/// and every other type uses Arrow's display. A null is the empty string.
fn text_cells(column: &ArrayRef, name: &str) -> Result<Vec<String>, DataError> {
    use arrow::array::{Float32Array, Float64Array};
    use arrow::util::display::{ArrayFormatter, FormatOptions};

    let values = column.as_any();
    if let Some(floats) = values.downcast_ref::<Float64Array>() {
        Ok(floats.iter().map(|v| v.map_or_else(String::new, |v| v.to_string())).collect())
    } else if let Some(floats) = values.downcast_ref::<Float32Array>() {
        Ok(floats.iter().map(|v| v.map_or_else(String::new, |v| v.to_string())).collect())
    } else {
        ArrayFormatter::try_new(column, &FormatOptions::default())
            .and_then(|text| (0..column.len()).map(|row| text.value(row).try_to_string()).collect())
            .map_err(|error| DataError::InvalidValue {
                reason: format!("cannot render parquet column '{name}' as text: {error}"),
            })
    }
}

/// One column's cells as [`text_cells`].
pub(crate) fn parquet_column_text(path: &Path, column: &str) -> Result<Vec<String>, DataError> {
    let file = ParquetFile::open(path)?;
    let selected = resolve_requested_columns(&file.headers, &[column.to_string()])?;
    let mut cells = Vec::new();
    file.scan(
        &selected,
        |batch, _| text_cells(batch.column(0), column),
        |batches| cells.extend(batches.into_iter().flatten()),
    )?;
    Ok(cells)
}

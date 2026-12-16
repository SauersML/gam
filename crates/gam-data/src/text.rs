//! Cells that arrive as text: delimited files and string records.

use crate::blocks::{BLOCK_ROWS, ColumnScan, Reads, RowBlock, TableBuilder};
use crate::error::DataError;
use crate::table::{
    ColumnKindTag, DataSchema, EncodedDataset, UnseenCategoryPolicy, is_binary_value,
};
use csv::StringRecord;
use rayon::prelude::*;

/// Is this cell a MISSING-VALUE marker rather than a value?
///
/// The tokens are the ones the tools gam ingests from actually write for a
/// missing cell: `NA` is what R's `write.csv` emits and is by far the most
/// common in practice; `N/A` comes out of spreadsheet exports; `NULL` out of SQL
/// dumps. Matched case-insensitively because the same tools disagree on case.
///
/// Deliberately NOT here:
/// * the empty field — it is a hard `EmptyInput` error on every path, and
///   relaxing that is a separate decision with its own blast radius;
/// * `NaN` / `inf` — those *do* parse via `f64::from_str`, so they hit the
///   finiteness check and are refused. That is loud and correct.
///
/// The silent-wrong-data class this exists to kill is exactly the tokens that
/// neither parse as a number nor are a genuine category (#2495). A marker says
/// nothing about its column's kind: among numbers it is a missing number, and
/// among labels it is a label, because `NA` is a real category in the wild (it
/// is Namibia's ISO code).
fn is_missing_marker(cell: &str) -> bool {
    ["NA", "N/A", "NULL"].iter().any(|marker| cell.eq_ignore_ascii_case(marker))
}

/// Encode one cell of column `name`; `row` is its 1-based data row.
fn read_cell(
    name: &str,
    reads: &Reads<'_>,
    cell: &str,
    row: usize,
    scan: &mut ColumnScan,
) -> Result<f64, DataError> {
    let cell = cell.trim();
    match reads {
        Reads::Numbers => match cell.parse::<f64>() {
            Ok(value) if value.is_finite() => {
                scan.number(value);
                Ok(value)
            }
            Ok(_) => Err(DataError::non_finite_cell(name, row)),
            Err(_) if cell.is_empty() => Err(DataError::empty_cell(name, row)),
            Err(_) => {
                scan.text |= !is_missing_marker(cell);
                Ok(f64::NAN)
            }
        },
        Reads::Labels => {
            if let Some(code) = scan.levels.code(cell) {
                return Ok(code as f64);
            }
            if cell.is_empty() {
                return Err(DataError::empty_cell(name, row));
            }
            if cell.parse::<f64>().is_ok_and(|value| !value.is_finite()) {
                return Err(DataError::non_finite_cell(name, row));
            }
            Ok(scan.levels.intern(cell) as f64)
        }
        Reads::Schema {
            column,
            codes,
            unseen,
        } => {
            let kind = match column.kind {
                ColumnKindTag::Categorical => {
                    return codes.get(cell).copied().or(*unseen).ok_or_else(|| {
                        DataError::unseen_level_cell(name, row, cell, &column.levels)
                    });
                }
                ColumnKindTag::Continuous => "continuous",
                ColumnKindTag::Binary => "binary",
            };
            let value = match cell.parse::<f64>() {
                Ok(value) => value,
                Err(_) if cell.is_empty() => return Err(DataError::empty_cell(name, row)),
                // The model cannot read a missing value, so it is refused here,
                // where the row and the column are known.
                Err(_) if is_missing_marker(cell) => f64::NAN,
                Err(error) => {
                    return Err(DataError::SchemaMismatch {
                        reason: format!(
                            "column '{name}' is {kind} in schema but row {row} has non-numeric \
                             value '{cell}': {error}"
                        ),
                    });
                }
            };
            if !value.is_finite() {
                return Err(DataError::non_finite_cell(name, row));
            }
            if column.kind == ColumnKindTag::Binary && !is_binary_value(value) {
                return Err(DataError::SchemaMismatch {
                    reason: format!(
                        "column '{name}' is binary in schema but row {row} has value {value}; \
                         expected 0 or 1"
                    ),
                });
            }
            Ok(value)
        }
    }
}

/// The columns of a text table, as one pass over its rows reads them.
pub(crate) struct TextColumns<'a> {
    headers: &'a [String],
    reads: &'a [Reads<'a>],
}

impl<'a> TextColumns<'a> {
    pub(crate) fn new(headers: &'a [String], reads: &'a [Reads<'a>]) -> Self {
        Self { headers, reads }
    }

    pub(crate) fn new_block(&self) -> RowBlock {
        RowBlock::new(self.headers.len())
    }

    /// Append one row to `block`; `cell` gives the text of a column by its
    /// position in the table.
    pub(crate) fn push_row<'c>(
        &self,
        block: &mut RowBlock,
        row: usize,
        cell: impl Fn(usize) -> Result<&'c str, DataError>,
    ) -> Result<(), DataError> {
        for (j, ((name, reads), scan)) in self
            .headers
            .iter()
            .zip(self.reads)
            .zip(&mut block.columns)
            .enumerate()
        {
            block.values.push(read_cell(name, reads, cell(j)?, row, scan)?);
        }
        Ok(())
    }

    /// The columns read as numbers that `table` shows to be factors: they hold
    /// text or, over all rows, no number at all.
    fn factors_in(&self, table: &TableBuilder) -> Vec<usize> {
        self.reads
            .iter()
            .zip(&table.columns)
            .enumerate()
            .filter(|(_, (reads, scan))| {
                matches!(reads, Reads::Numbers)
                    && (scan.text || (table.complete && !scan.numbers))
            })
            .map(|(j, _)| j)
            .collect()
    }
}

/// Encode a text table with `pass`, which reads every row under the columns it
/// is given.
///
/// A column with no declared kind is read as numbers first. When a pass finds
/// text in it the whole column is a factor whose labels are the cells as they
/// were written, `01` and `1` apart, so the rows are read again with that
/// column as labels. A pass that goes on to the last row has seen every such
/// column, so there are at most two of those.
pub(crate) fn encode_text_table(
    headers: Vec<String>,
    mut reads: Vec<Reads<'_>>,
    pass: impl Fn(&TextColumns<'_>) -> Result<TableBuilder, DataError>,
) -> Result<EncodedDataset, DataError> {
    loop {
        let columns = TextColumns::new(&headers, &reads);
        let table = pass(&columns)?;
        let factors = columns.factors_in(&table);
        if factors.is_empty() {
            return table.finish(headers, &reads);
        }
        for j in factors {
            reads[j] = Reads::Labels;
        }
    }
}

/// Encode string records, inferring each column's kind from its cells.
pub fn encode_recordswith_inferred_schema(
    headers: Vec<String>,
    records: Vec<StringRecord>,
) -> Result<EncodedDataset, String> {
    let reads = headers.iter().map(|_| Reads::Numbers).collect();
    encode_records(headers, &records, reads).map_err(String::from)
}

/// Encode string records against a fitted model's schema. A column the schema
/// does not name is inferred from its cells.
pub fn encode_recordswith_schema(
    headers: Vec<String>,
    records: Vec<StringRecord>,
    schema: &DataSchema,
    unseen_policy: UnseenCategoryPolicy,
) -> Result<EncodedDataset, String> {
    let by_name = schema.by_name();
    let reads = headers
        .iter()
        .map(|name| match by_name.get(name.as_str()) {
            Some(column) => Reads::schema(column, &unseen_policy),
            None => Reads::Numbers,
        })
        .collect();
    encode_records(headers, &records, reads).map_err(String::from)
}

fn encode_records(
    headers: Vec<String>,
    records: &[StringRecord],
    reads: Vec<Reads<'_>>,
) -> Result<EncodedDataset, DataError> {
    if records.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "table data cannot be empty".to_string(),
        });
    }
    let width = headers.len();
    if width == 0 {
        return Err(DataError::EmptyInput {
            reason: "table data must have at least one header column".to_string(),
        });
    }
    if let Some((i, record)) = records.iter().enumerate().find(|(_, r)| r.len() != width) {
        return Err(DataError::SchemaMismatch {
            reason: format!(
                "row width mismatch at row {}: got {} fields, expected {width} (one per header)",
                i + 1,
                record.len(),
            ),
        });
    }
    gam_runtime::parallel::install(|| {
        encode_text_table(headers, reads, |columns| {
            let blocks: Vec<Result<RowBlock, DataError>> = records
                .par_chunks(BLOCK_ROWS)
                .enumerate()
                .map(|(k, records)| {
                    let mut block = columns.new_block();
                    for (i, record) in records.iter().enumerate() {
                        columns.push_row(&mut block, k * BLOCK_ROWS + i + 1, |j| Ok(&record[j]))?;
                    }
                    Ok(block)
                })
                .collect();
            let mut table = TableBuilder::new(width);
            table.reserve_rows(records.len());
            table.append(blocks.into_iter().collect::<Result<_, _>>()?);
            Ok(table)
        })
    })
}

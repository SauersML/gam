//! Tables encoded a block of rows at a time.
//!
//! Every reader cuts its input into runs of consecutive rows, encodes the runs
//! in parallel, each on its own, and appends them in row order. The table a
//! reader builds therefore does not depend on where the runs were cut or on
//! how many threads encoded them.

use crate::error::DataError;
use crate::levels::LevelInterner;
use crate::table::{
    ColumnKindTag, DataSchema, EncodedDataset, SchemaColumn, UnseenCategoryPolicy, is_binary_value,
};
use ndarray::Array2;
use rayon::prelude::*;
use std::collections::HashMap;

/// Rows encoded as one task by the readers whose input already has rows.
pub(crate) const BLOCK_ROWS: usize = 1 << 14;

/// What a column's cells are read as.
pub(crate) enum Reads<'a> {
    /// Numbers; the column is binary when every number is 0 or 1.
    Numbers,
    /// The labels of a factor whose levels are the labels that occur.
    Labels,
    /// The kind, and for a factor the levels, that a fitted model's schema fixed.
    Schema {
        column: &'a SchemaColumn,
        codes: HashMap<&'a str, f64>,
        /// The code a label outside the schema's levels takes, when it may have one.
        unseen: Option<f64>,
    },
}

impl<'a> Reads<'a> {
    pub(crate) fn schema(column: &'a SchemaColumn, policy: &UnseenCategoryPolicy) -> Self {
        Self::Schema {
            column,
            codes: column.level_codes(),
            unseen: policy.unseen_code_for(&column.name, column.levels.len()),
        }
    }
}

/// What the cells of one column showed.
#[derive(Default)]
pub(crate) struct ColumnScan {
    /// A finite number.
    pub(crate) numbers: bool,
    /// A finite number other than 0 and 1.
    beyond_binary: bool,
    /// Text, in a column read as numbers.
    pub(crate) text: bool,
    pub(crate) levels: LevelInterner,
}

impl ColumnScan {
    #[inline]
    pub(crate) fn number(&mut self, value: f64) {
        self.numbers = true;
        self.beyond_binary |= !is_binary_value(value);
    }

    /// Take in what the rows that follow showed, and return the code each of
    /// their levels has here.
    fn absorb(&mut self, next: Self) -> Vec<f64> {
        self.numbers |= next.numbers;
        self.beyond_binary |= next.beyond_binary;
        self.text |= next.text;
        next.levels
            .into_labels()
            .into_iter()
            .map(|label| self.levels.intern_owned(label) as f64)
            .collect()
    }
}

/// A run of consecutive rows, encoded on its own: the cells row by row, with
/// factor codes that count this block's levels in the order they occur.
pub(crate) struct RowBlock {
    pub(crate) values: Vec<f64>,
    pub(crate) columns: Vec<ColumnScan>,
}

impl RowBlock {
    pub(crate) fn new(width: usize) -> Self {
        Self {
            values: Vec::new(),
            columns: std::iter::repeat_with(ColumnScan::default).take(width).collect(),
        }
    }
}

/// The table built so far.
pub(crate) struct TableBuilder {
    values: Vec<f64>,
    pub(crate) columns: Vec<ColumnScan>,
    /// Whether every row was read; a reader that stops early says so here.
    pub(crate) complete: bool,
}

impl TableBuilder {
    pub(crate) fn new(width: usize) -> Self {
        let RowBlock { values, columns } = RowBlock::new(width);
        Self {
            values,
            columns,
            complete: true,
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.values.len() / self.columns.len().max(1)
    }

    /// Make room for `rows` rows in all.
    pub(crate) fn reserve_rows(&mut self, rows: usize) {
        let cells = rows.saturating_mul(self.columns.len());
        self.values.reserve_exact(cells.saturating_sub(self.values.len()));
    }

    /// Append blocks given in row order.
    pub(crate) fn append(&mut self, mut blocks: Vec<RowBlock>) {
        let width = self.columns.len();
        let codes: Vec<Vec<Vec<f64>>> = blocks
            .iter_mut()
            .map(|block| {
                self.columns
                    .iter_mut()
                    .zip(block.columns.drain(..))
                    .map(|(whole, part)| whole.absorb(part))
                    .collect()
            })
            .collect();
        blocks
            .par_iter_mut()
            .zip(&codes)
            .for_each(|(block, codes)| recode(&mut block.values, width, codes));
        for block in &blocks {
            self.values.extend_from_slice(&block.values);
        }
    }

    /// The finished table: the levels of each column read as labels take their
    /// canonical order, and the codes follow.
    pub(crate) fn finish(
        mut self,
        headers: Vec<String>,
        reads: &[Reads<'_>],
    ) -> Result<EncodedDataset, DataError> {
        let shape = (self.rows(), self.columns.len());
        let mut ranks = Vec::with_capacity(shape.1);
        let mut columns = Vec::with_capacity(shape.1);
        for ((name, reads), scan) in headers.iter().zip(reads).zip(self.columns) {
            let mut column_ranks = Vec::new();
            columns.push(match reads {
                Reads::Schema { column, .. } => (*column).clone(),
                Reads::Labels => {
                    let (levels, codes) = scan.levels.into_canonical();
                    column_ranks = codes;
                    SchemaColumn {
                        name: name.clone(),
                        kind: ColumnKindTag::Categorical,
                        levels,
                    }
                }
                Reads::Numbers => SchemaColumn {
                    name: name.clone(),
                    kind: if scan.numbers && !scan.beyond_binary {
                        ColumnKindTag::Binary
                    } else {
                        ColumnKindTag::Continuous
                    },
                    levels: Vec::new(),
                },
            });
            ranks.push(column_ranks);
        }
        self.values
            .par_chunks_mut(BLOCK_ROWS * shape.1.max(1))
            .for_each(|rows| recode(rows, shape.1, &ranks));
        Ok(EncodedDataset {
            headers,
            values: Array2::from_shape_vec(shape, self.values).map_err(|error| {
                DataError::EncodingFailure {
                    reason: format!("failed to shape the encoded table: {error}"),
                }
            })?,
            column_kinds: columns.iter().map(|column| column.kind).collect(),
            schema: DataSchema { columns },
        })
    }
}

/// The table of `rows` consecutive rows, encoded as `blocks`. The blocks of a table without columns
/// do not know how many rows they hold.
pub(crate) fn table_of_blocks(
    blocks: Vec<RowBlock>,
    rows: usize,
    headers: &[String],
    reads: &[Reads<'_>],
) -> Result<EncodedDataset, DataError> {
    let mut table = TableBuilder::new(headers.len());
    table.append(blocks);
    let mut table = table.finish(headers.to_vec(), reads)?;
    if headers.is_empty() {
        table.values = Array2::zeros((rows, 0));
    }
    Ok(table)
}

/// Replace each factor code by the code `codes` gives it. A column with no
/// entry in its list, and a missing cell, stay as they are.
fn recode(values: &mut [f64], width: usize, codes: &[Vec<f64>]) {
    for (j, codes) in codes.iter().enumerate() {
        if codes.iter().enumerate().all(|(old, &new)| new == old as f64) {
            continue;
        }
        for row in values.chunks_exact_mut(width) {
            if !row[j].is_nan() {
                row[j] = codes[row[j] as usize];
            }
        }
    }
}

//! The encoded table a fit or a prediction reads, and the schema that types it.

use crate::blocks::BLOCK_ROWS;
use crate::error::DataError;
use ndarray::{Array2, Axis};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DataSchema {
    pub columns: Vec<SchemaColumn>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SchemaColumn {
    pub name: String,
    pub kind: ColumnKindTag,
    #[serde(default)]
    pub levels: Vec<String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum ColumnKindTag {
    Continuous,
    Binary,
    Categorical,
}

impl DataSchema {
    pub(crate) fn by_name(&self) -> HashMap<&str, &SchemaColumn> {
        self.columns
            .iter()
            .map(|column| (column.name.as_str(), column))
            .collect()
    }
}

impl SchemaColumn {
    /// The code of each level.
    pub(crate) fn level_codes(&self) -> HashMap<&str, f64> {
        self.levels
            .iter()
            .enumerate()
            .map(|(code, level)| (level.as_str(), code as f64))
            .collect()
    }

    /// The source label of one present encoded cell of this column: the level
    /// name of a categorical code, `"0"`/`"1"` for a binary cell, the value
    /// itself for a continuous one.
    ///
    /// Generic ingestion keeps an absent categorical or binary cell as NaN
    /// because it cannot know whether the model consumes the column, and an
    /// unseen level can be encoded one past the last level. Neither names a
    /// label, so both are refused with the column and 1-based row instead of
    /// being cast: `NaN as usize` is `0`, which relabels a missing cell as
    /// the column's first level.
    pub fn present_cell_label(&self, value: f64, row: usize) -> Result<String, String> {
        let row = row + 1;
        if !value.is_finite() {
            return Err(format!(
                "column '{}' has no value at row {row} (encoded {value})",
                self.name
            ));
        }
        match self.kind {
            ColumnKindTag::Categorical => (value >= 0.0 && value.fract() == 0.0)
                .then(|| self.levels.get(value as usize))
                .flatten()
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "column '{}' has invalid category code {value} at row {row} ({} levels)",
                        self.name,
                        self.levels.len()
                    )
                }),
            ColumnKindTag::Binary if value == 0.0 => Ok("0".to_string()),
            ColumnKindTag::Binary if value == 1.0 => Ok("1".to_string()),
            ColumnKindTag::Binary => Err(format!(
                "column '{}' is binary but has value {value} at row {row}",
                self.name
            )),
            ColumnKindTag::Continuous => Ok(format!("{value:?}")),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UnseenCategoryPolicy {
    Error,
    EncodeUnknownForColumns(HashSet<String>),
}

impl UnseenCategoryPolicy {
    pub fn encode_unknown_for_columns(columns: HashSet<String>) -> Self {
        if columns.is_empty() {
            Self::Error
        } else {
            Self::EncodeUnknownForColumns(columns)
        }
    }

    pub(crate) fn unseen_code_for(&self, column_name: &str, level_count: usize) -> Option<f64> {
        match self {
            Self::Error => None,
            Self::EncodeUnknownForColumns(columns) => {
                columns.contains(column_name).then_some(level_count as f64)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct EncodedDataset {
    pub headers: Vec<String>,
    pub values: Array2<f64>,
    pub schema: DataSchema,
    pub column_kinds: Vec<ColumnKindTag>,
}

/// A table has columns, and no two of one name.
pub(crate) fn check_names(names: &[String]) -> Result<(), DataError> {
    if names.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "the table has no columns".to_string(),
        });
    }
    let mut seen = HashSet::with_capacity(names.len());
    match names.iter().find(|name| !seen.insert(name.as_str())) {
        Some(name) => Err(DataError::DegenerateColumn {
            column: name.clone(),
            problem: "has a duplicate name".to_string(),
        }),
        None => Ok(()),
    }
}

impl EncodedDataset {
    /// The table whose column `j` is described by `columns[j]`.
    pub fn new(columns: Vec<SchemaColumn>, values: Array2<f64>) -> Self {
        Self {
            headers: columns.iter().map(|column| column.name.clone()).collect(),
            column_kinds: columns.iter().map(|column| column.kind).collect(),
            schema: DataSchema { columns },
            values,
        }
    }

    /// The table of columns that were encoded one by one.
    pub fn from_columns(columns: Vec<(SchemaColumn, Vec<f64>)>) -> Result<Self, DataError> {
        let rows = columns.first().map_or(0, |(_, cells)| cells.len());
        let mut values = Array2::zeros((rows, columns.len()));
        let mut described = Vec::with_capacity(columns.len());
        for ((column, cells), mut out) in columns.into_iter().zip(values.columns_mut()) {
            if cells.len() != rows {
                return Err(DataError::SchemaMismatch {
                    reason: format!(
                        "column '{}' has {} rows and the first column has {rows}",
                        column.name,
                        cells.len()
                    ),
                });
            }
            out.assign(&ndarray::ArrayView1::from(&cells));
            described.push(column);
        }
        let table = Self::new(described, values);
        table.check_shape()?;
        Ok(table)
    }

    /// Whether the table has rows, and one column per name.
    fn check_shape(&self) -> Result<(), DataError> {
        check_names(&self.headers)?;
        if self.values.nrows() == 0 {
            return Err(DataError::EmptyInput {
                reason: "the table has no rows".to_string(),
            });
        }
        if self.values.ncols() != self.headers.len() {
            return Err(DataError::SchemaMismatch {
                reason: format!(
                    "table has {} headers but {} value columns",
                    self.headers.len(),
                    self.values.ncols()
                ),
            });
        }
        Ok(())
    }

    /// Validate the table at the common formula-fit boundary.
    ///
    /// This deliberately lives below formula materialization: library, CLI,
    /// and Python fits all carry an `EncodedDataset` through that seam, so a
    /// degenerate design can never acquire frontend-specific behaviour.
    ///
    /// The table-level checks (columns, duplicate names, observations, width)
    /// cover the whole table. The column checks (a factor with fewer than two
    /// levels, a single non-missing value, a non-finite cell) cover only
    /// `consumed`, the columns the fit reads (`fit_required_columns`): a column
    /// no term, response, weight or offset reads cannot refuse, change or block
    /// a fit, just as `gam fit` never loads it.
    ///
    /// Missing values are rejected, not dropped: a NaN or infinite cell in a
    /// consumed column is an error naming the column and its 1-based row, the
    /// same policy scikit-learn applies. Silently dropping rows would change
    /// which observations the fit describes without the caller saying so.
    ///
    /// Constancy is NOT a boundary rule: a constant column is legitimate input
    /// for many designs (an all-zero left-truncation entry time, an event
    /// indicator, a scalar term the model prunes) and the layers that judge it
    /// carry the specific message (an all-zero count response, #2255; a
    /// constant calibrated score column in a marginal-slope fit).
    pub fn validate_fit_boundary(
        &self,
        consumed: &std::collections::BTreeSet<String>,
    ) -> Result<(), DataError> {
        self.check_shape()?;
        let finite_counts = self.scan_columns(
            0,
            |count, value| *count += usize::from(value.is_finite()),
            |count, next| *count += next,
        );
        for (index, name) in self.headers.iter().enumerate() {
            if !consumed.contains(name) {
                continue;
            }
            if self.column_kinds.get(index) == Some(&ColumnKindTag::Categorical)
                && self
                    .schema
                    .columns
                    .get(index)
                    .is_some_and(|column| column.levels.len() < 2)
            {
                return Err(DataError::DegenerateColumn {
                    column: name.clone(),
                    problem: "is a factor with fewer than two levels".to_string(),
                });
            }
            let column = self.values.column(index);
            let finite_count = finite_counts[index];
            if finite_count == column.len() {
                continue;
            }
            if finite_count == 0 {
                return Err(DataError::DegenerateColumn {
                    column: name.clone(),
                    problem: "has no finite values (every value is NaN or infinite)"
                        .to_string(),
                });
            }
            if finite_count == 1 && column.len() > 1 {
                return Err(DataError::DegenerateColumn {
                    column: name.clone(),
                    problem: "has only one non-missing value".to_string(),
                });
            }
            if let Some((row, value)) = column
                .iter()
                .enumerate()
                .find(|(_, value)| !value.is_finite())
            {
                return Err(DataError::DegenerateColumn {
                    column: name.clone(),
                    problem: format!("has non-finite value {value} at row {}", row + 1),
                });
            }
        }
        Ok(())
    }

    pub fn column_map(&self) -> HashMap<String, usize> {
        self.headers
            .iter()
            .enumerate()
            .map(|(index, header)| (header.clone(), index))
            .collect()
    }

    /// Per-column finite (min, max) of the training values, parallel to
    /// `headers`. Columns with no finite values default to (0.0, 0.0) so that
    /// downstream clipping is a no-op for them. Used to populate
    /// `training_feature_ranges` so prediction can clip out-of-hull inputs
    /// to the training bounding box.
    pub fn feature_ranges(&self) -> Vec<(f64, f64)> {
        self.scan_columns(
            (f64::INFINITY, f64::NEG_INFINITY),
            |range, value| {
                if value.is_finite() {
                    *range = (range.0.min(value), range.1.max(value));
                }
            },
            |range, next| *range = (range.0.min(next.0), range.1.max(next.1)),
        )
        .into_iter()
        .map(|(lo, hi)| if lo <= hi { (lo, hi) } else { (0.0, 0.0) })
        .collect()
    }

    /// Fold each column's cells, all columns in one pass over the rows. The
    /// rows are folded in blocks, in parallel, and the blocks joined in row
    /// order, so the result does not depend on the number of threads.
    fn scan_columns<T: Clone + Send + Sync>(
        &self,
        start: T,
        cell: impl Fn(&mut T, f64) + Sync,
        join: impl Fn(&mut T, T),
    ) -> Vec<T> {
        let start = vec![start; self.values.ncols()];
        let blocks: Vec<Vec<T>> = gam_runtime::parallel::install(|| {
            self.values
                .axis_chunks_iter(Axis(0), BLOCK_ROWS)
                .into_par_iter()
                .map(|rows| {
                    let mut folded = start.clone();
                    for row in rows.rows() {
                        for (folded, &value) in folded.iter_mut().zip(row) {
                            cell(folded, value);
                        }
                    }
                    folded
                })
                .collect()
        });
        let mut whole = start;
        for block in blocks {
            for (whole, next) in whole.iter_mut().zip(block) {
                join(whole, next);
            }
        }
        whole
    }

    /// The table made of the rows `keep` (in that order), encoded exactly as
    /// that sub-table would have been encoded on its own.
    ///
    /// Everything the encoder derives from the rows is re-derived from the kept
    /// rows: a numeric column's kind is re-inferred (a column that is binary on
    /// the kept rows is `Binary`), and a categorical column keeps only the
    /// levels a kept row carries, in canonical order, with its codes remapped.
    /// A row absent from `keep` therefore leaves no trace in the result.
    pub fn select_rows(&self, keep: &[usize]) -> Result<EncodedDataset, DataError> {
        let n = self.values.nrows();
        if let Some(&row) = keep.iter().find(|&&row| row >= n) {
            return Err(DataError::InvalidValue {
                reason: format!("row selection index {row} is outside the table's {n} rows"),
            });
        }
        let mut values = self.values.select(Axis(0), keep);
        let mut schema = self.schema.clone();
        let mut column_kinds = self.column_kinds.clone();
        for (j, mut column) in values.axis_iter_mut(Axis(1)).enumerate() {
            let kind = column_kinds.get(j).copied().ok_or_else(|| DataError::SchemaMismatch {
                reason: format!("table column {j} has no kind"),
            })?;
            let schema_column =
                schema.columns.get_mut(j).ok_or_else(|| DataError::SchemaMismatch {
                    reason: format!("table column {j} has no schema entry"),
                })?;
            let kept_kind = match kind {
                ColumnKindTag::Categorical => {
                    let n_levels = schema_column.levels.len();
                    let mut used = vec![false; n_levels];
                    for &code in column.iter() {
                        if code.is_nan() {
                            continue;
                        }
                        if code < 0.0 || code.fract() != 0.0 || code >= n_levels as f64 {
                            return Err(DataError::EncodingFailure {
                                reason: format!(
                                    "categorical column '{}' has invalid encoded value {code}",
                                    schema_column.name
                                ),
                            });
                        }
                        used[code as usize] = true;
                    }
                    let mut remap = vec![f64::NAN; n_levels];
                    let mut levels = Vec::with_capacity(n_levels);
                    for (old, level) in schema_column.levels.iter().enumerate() {
                        if used[old] {
                            remap[old] = levels.len() as f64;
                            levels.push(level.clone());
                        }
                    }
                    for code in column.iter_mut() {
                        if !code.is_nan() {
                            *code = remap[*code as usize];
                        }
                    }
                    schema_column.levels = levels;
                    ColumnKindTag::Categorical
                }
                ColumnKindTag::Continuous | ColumnKindTag::Binary => {
                    infer_numeric_column_kind(column.iter().copied())
                }
            };
            schema_column.kind = kept_kind;
            column_kinds[j] = kept_kind;
        }
        Ok(EncodedDataset {
            headers: self.headers.clone(),
            values,
            schema,
            column_kinds,
        })
    }
}

/// Is this numeric cell a binary code?
///
/// A column is `Binary` only when every present cell is exactly `0` or `1`, and a
/// `Binary` schema column refuses any other cell. The test is exact on purpose: a
/// cell a rounding error away from `0` or `1` is a measurement, and typing it as an
/// indicator would store that measurement as a code. Every front door types and
/// checks binary cells through this one rule, so the same numbers make the same
/// column whether they arrive as text, as Arrow, or as a NumPy matrix.
pub fn is_binary_value(value: f64) -> bool {
    value == 0.0 || value == 1.0
}

/// The kind of a numeric column read from an in-memory matrix: `Binary` when it
/// holds at least one value and every value [`is_binary_value`], otherwise
/// `Continuous`.
///
/// A non-finite cell is a missing value, not a measurement, so it neither
/// makes nor breaks a binary column. This is the rule the text and Arrow
/// encoders apply (they skip missing cells and require one observed value), so
/// `[0, 1, NaN]` is `Binary` whether it arrives as a CSV, an Arrow table or a
/// NumPy vector.
pub fn infer_numeric_column_kind(values: impl IntoIterator<Item = f64>) -> ColumnKindTag {
    let mut observed = false;
    for value in values.into_iter().filter(|value| value.is_finite()) {
        if !is_binary_value(value) {
            return ColumnKindTag::Continuous;
        }
        observed = true;
    }
    if observed {
        ColumnKindTag::Binary
    } else {
        ColumnKindTag::Continuous
    }
}

/// Re-encode an already-typed table against a frozen training schema.
///
/// This is the one projection for tables that arrive typed: Parquet files here,
/// and Arrow and NumPy tables through gam-pyffi. The caller selects the columns
/// the model consumes, so every cell here is one the model will read. A column
/// the schema names takes the schema's kind. A string column cannot fill a
/// numeric schema column, and a numeric column cannot fill a categorical one. A
/// numeric column refuses a missing or non-finite cell, naming the row and the
/// column, as the delimited reader refuses a literal `nan` or `inf`. A binary
/// column also refuses a value that is not [`is_binary_value`]. A categorical
/// column is re-coded by level label onto the training levels; a label the
/// training data never had, or a missing label, takes the policy's unseen code
/// or is refused, because a missing label is not a level. A column the schema
/// does not name keeps its inferred kind.
pub fn project_encoded_to_schema(
    inferred: EncodedDataset,
    schema: &DataSchema,
    unseen_policy: &UnseenCategoryPolicy,
) -> Result<EncodedDataset, DataError> {
    let p = inferred.headers.len();
    let n = inferred.values.nrows();
    let schema_byname = schema.by_name();

    let mut column_kinds = Vec::<ColumnKindTag>::with_capacity(p);
    let mut schema_cols = Vec::<SchemaColumn>::with_capacity(p);
    let mut values = inferred.values;

    for j in 0..p {
        let name = &inferred.headers[j];
        let inferred_kind = inferred.column_kinds[j];
        let Some(sc) = schema_byname.get(name.as_str()) else {
            column_kinds.push(inferred_kind);
            schema_cols.push(inferred.schema.columns[j].clone());
            continue;
        };
        column_kinds.push(sc.kind);
        schema_cols.push((*sc).clone());
        match (sc.kind, inferred_kind) {
            (ColumnKindTag::Continuous | ColumnKindTag::Binary, ColumnKindTag::Categorical) => {
                return Err(DataError::SchemaMismatch {
                    reason: format!(
                        "column '{name}' is {} in schema but the data column is categorical",
                        if sc.kind == ColumnKindTag::Binary {
                            "binary"
                        } else {
                            "continuous"
                        }
                    ),
                });
            }
            (ColumnKindTag::Categorical, ColumnKindTag::Continuous | ColumnKindTag::Binary) => {
                return Err(DataError::SchemaMismatch {
                    reason: format!(
                        "column '{name}' is categorical in schema but the data column is numeric"
                    ),
                });
            }
            (ColumnKindTag::Continuous | ColumnKindTag::Binary, _) => {
                if let Some(row) = values.column(j).iter().position(|value| !value.is_finite()) {
                    return Err(DataError::non_finite_cell(name, row + 1));
                }
                if sc.kind == ColumnKindTag::Binary
                    && let Some(row) = values
                        .column(j)
                        .iter()
                        .position(|value| !is_binary_value(*value))
                {
                    return Err(DataError::SchemaMismatch {
                        reason: format!(
                            "column '{name}' is binary in schema but row {} has value {}; expected 0 or 1",
                            row + 1,
                            values[[row, j]]
                        ),
                    });
                }
            }
            (ColumnKindTag::Categorical, ColumnKindTag::Categorical) => {
                let inferred_levels = &inferred.schema.columns[j].levels;
                let schema_level_map = sc.level_codes();
                for i in 0..n {
                    let code = values[[i, j]];
                    let unseen = || unseen_policy.unseen_code_for(name, sc.levels.len());
                    values[[i, j]] = if code.is_nan() {
                        unseen().ok_or_else(|| DataError::missing_level_cell(name, i + 1))?
                    } else if code < 0.0 || code.fract() != 0.0 || code >= inferred_levels.len() as f64
                    {
                        return Err(DataError::EncodingFailure {
                            reason: format!(
                                "categorical column '{name}' has invalid encoded value {code} at row {}",
                                i + 1
                            ),
                        });
                    } else {
                        let label = inferred_levels[code as usize].as_str();
                        schema_level_map
                            .get(label)
                            .copied()
                            .or_else(unseen)
                            .ok_or_else(|| {
                                DataError::unseen_level_cell(name, i + 1, label, &sc.levels)
                            })?
                    };
                }
            }
        }
    }

    Ok(EncodedDataset {
        headers: inferred.headers,
        values,
        schema: DataSchema {
            columns: schema_cols,
        },
        column_kinds,
    })
}

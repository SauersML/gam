use csv::{ReaderBuilder, StringRecord};
use gam_problem::ErrorCategory;
use ndarray::{Array2, ArrayViewMut1, Axis, s};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

/// The canonical order of categorical level labels: byte order, except that
/// runs of ASCII digits compare by numeric value (`"x2" < "x10"`). Every
/// surface that sorts levels (canonical codes, two-level response coding)
/// uses this one comparator.
pub fn natural_level_cmp(a: &str, b: &str) -> Ordering {
    let mut ia = 0;
    let mut ib = 0;
    let ba = a.as_bytes();
    let bb = b.as_bytes();
    while ia < ba.len() && ib < bb.len() {
        if ba[ia].is_ascii_digit() && bb[ib].is_ascii_digit() {
            let sa = ia;
            let sb = ib;
            while ia < ba.len() && ba[ia].is_ascii_digit() {
                ia += 1;
            }
            while ib < bb.len() && bb[ib].is_ascii_digit() {
                ib += 1;
            }
            let da = &a[sa..ia];
            let db = &b[sb..ib];
            let ta = da.trim_start_matches('0');
            let tb = db.trim_start_matches('0');
            let ta = if ta.is_empty() { "0" } else { ta };
            let tb = if tb.is_empty() { "0" } else { tb };
            match ta.len().cmp(&tb.len()).then_with(|| ta.cmp(tb)) {
                Ordering::Equal if da.len() != db.len() => return da.len().cmp(&db.len()),
                Ordering::Equal => {}
                ord => return ord,
            }
        } else {
            match ba[ia].cmp(&bb[ib]) {
                Ordering::Equal => {
                    ia += 1;
                    ib += 1;
                }
                ord => return ord,
            }
        }
    }
    ba.len().cmp(&bb.len())
}

fn sort_levels_canonical(levels: &mut [String]) {
    levels.sort_by(|a, b| natural_level_cmp(a, b));
}

/// Encode a dtype-declared categorical column while preserving missing cells.
///
/// Generic table ingestion happens before a formula or fitted-model schema is
/// available, so it cannot decide whether a missing cell belongs to a column
/// the model will consume.  Missing categorical cells therefore travel in the
/// same representation as missing numeric cells (`NaN`) and are rejected only
/// after the caller projects to the model's actual input contract.  An empty
/// label is the same absence (the Arrow decoder reads an empty Utf8 value as
/// missing too); a label of only whitespace is refused.  Present labels retain
/// the canonical natural ordering used by every other ingestion path.
pub fn encode_optional_categorical_column(
    name: &str,
    column: &[Option<&str>],
) -> Result<(SchemaColumn, Vec<f64>), DataError> {
    if column.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "table data cannot be empty".to_string(),
        });
    }

    let mut levels = Vec::new();
    for (row, label) in column.iter().enumerate() {
        let Some(label) = label.filter(|label| !label.is_empty()) else {
            continue;
        };
        let label = label.trim();
        if label.is_empty() {
            return Err(DataError::EmptyInput {
                reason: format!("empty field at row {}, column '{name}'", row + 1),
            });
        }
        levels.push(label.to_string());
    }
    sort_levels_canonical(&mut levels);
    levels.dedup();
    let level_map = levels
        .iter()
        .enumerate()
        .map(|(index, level)| (level.as_str(), index as f64))
        .collect::<HashMap<_, _>>();
    let values = column
        .iter()
        .map(|value| match value {
            None | Some("") => Ok(f64::NAN),
            Some(label) => level_map.get(label.trim()).copied().ok_or_else(|| {
                DataError::EncodingFailure {
                    reason: format!(
                        "internal: level '{}' missing from freshly built map for column '{name}'",
                        label.trim()
                    ),
                }
            }),
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok((
        SchemaColumn {
            name: name.to_string(),
            kind: ColumnKindTag::Categorical,
            levels,
        },
        values,
    ))
}

/// One cell of a column that arrives without a declared type — a Python list,
/// an object array, a row of records — as the front end classified it.
///
/// A front end decides only what a single value *is*; what the column is
/// follows from all of its cells through [`encode_untyped_column`], so every
/// untyped source (dict, records, rows, object arrays, object-dtype frames)
/// gets one column rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UntypedCell<'a> {
    /// No value (`None`, or a numeric NaN).
    Missing,
    /// A value that converts to a number.
    Number(f64),
    /// A text value.
    Text(&'a str),
    /// A value that is neither text nor a number; the payload names its type.
    Unsupported(&'a str),
}

/// Infer and encode one untyped column.
///
/// The column is categorical iff any cell is text — a single string makes the
/// column a factor, as it does for an object column in a data-frame library —
/// and otherwise numeric, with [`infer_numeric_column_kind`] choosing between
/// `Binary` and `Continuous`. A numeric cell of a categorical column is a level
/// labelled by `label_number(row)`; the front end owns that spelling because the
/// label is the value's own display text in the source language. Missing cells
/// stay missing (`NaN`) in either kind, and a non-finite number in a categorical
/// column is missing because no level can name it.
pub fn encode_untyped_column<F>(
    name: &str,
    cells: &[UntypedCell<'_>],
    mut label_number: F,
) -> Result<(SchemaColumn, Vec<f64>), DataError>
where
    F: FnMut(usize) -> Result<String, DataError>,
{
    if cells.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "table data cannot be empty".to_string(),
        });
    }
    if let Some((row, type_name)) = cells.iter().enumerate().find_map(|(row, cell)| match cell {
        UntypedCell::Unsupported(type_name) => Some((row, *type_name)),
        _ => None,
    }) {
        return Err(DataError::InvalidValue {
            reason: format!(
                "unsupported value of type '{type_name}' at row {}, column '{name}'; \
                 cells must be numbers, strings or missing",
                row + 1
            ),
        });
    }
    if !cells.iter().any(|cell| matches!(cell, UntypedCell::Text(_))) {
        let values = cells
            .iter()
            .map(|cell| match cell {
                UntypedCell::Number(value) => *value,
                _ => f64::NAN,
            })
            .collect::<Vec<_>>();
        let kind = infer_numeric_column_kind(values.iter().copied());
        return Ok((
            SchemaColumn {
                name: name.to_string(),
                kind,
                levels: Vec::new(),
            },
            values,
        ));
    }
    let number_labels = cells
        .iter()
        .enumerate()
        .map(|(row, cell)| match cell {
            UntypedCell::Number(value) if value.is_finite() => label_number(row).map(Some),
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let labels = cells
        .iter()
        .zip(&number_labels)
        .map(|(cell, number_label)| match cell {
            UntypedCell::Text(text) => Some(*text),
            _ => number_label.as_deref(),
        })
        .collect::<Vec<_>>();
    encode_optional_categorical_column(name, &labels)
}

/// Encode a categorical column supplied as integer codes into its declared
/// `levels`, with `-1` marking a missing cell (the pandas `Categorical`
/// layout).
///
/// The declared categorical type is the caller's intent, so the column stays a
/// factor even when its labels look numeric. Only the levels that occur are
/// kept, and they take the canonical natural order and label rules of
/// [`encode_optional_categorical_column`], so a column encodes the same whether
/// it arrives as codes, as strings, or as an Arrow dictionary.
pub fn encode_categorical_codes(
    name: &str,
    codes: &[i64],
    levels: &[String],
) -> Result<(SchemaColumn, Vec<f64>), DataError> {
    let labels = codes
        .iter()
        .enumerate()
        .map(|(row, &code)| {
            if code == -1 {
                return Ok(None);
            }
            usize::try_from(code)
                .ok()
                .and_then(|code| levels.get(code))
                .map(|level| Some(level.as_str()))
                .ok_or_else(|| DataError::InvalidValue {
                    reason: format!(
                        "categorical code {code} at row {}, column '{name}' is outside \
                         its {} declared levels",
                        row + 1,
                        levels.len()
                    ),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    encode_optional_categorical_column(name, &labels)
}

/// Canonical bit key for a floating-point categorical / grouping level.
///
/// Factor dummies, random-effect groups, `by=` gates and factor-smooth blocks
/// all identify a level by the raw bits of its numeric code — they intern the
/// observed codes with `f64::to_bits()` and, at fit/predict time, gate each row
/// by `data_bits == level_bits`. Raw `to_bits()` is a **bit** identity, not the
/// **numeric** equality IEEE-754 defines, and the two disagree in exactly two
/// places:
///
/// * **Signed zero.** `+0.0` is `0x0000_0000_0000_0000` and `-0.0` is
///   `0x8000_0000_0000_0000`, yet IEEE-754 guarantees `+0.0 == -0.0`. Keying on
///   raw bits splits one physical group into two: a row whose code is `-0.0`
///   matches no `+0.0` dummy, so its factor / random effect silently drops and
///   the prediction collapses onto the intercept / population mean. Signed zero
///   arises routinely from ordinary float arithmetic on a computed group column
///   (`-1.0 * 0.0`, a centred/differenced column landing on `-0.0`, `np.round`
///   emitting `-0.0`), and the miss is silent — no schema error, `check()` still
///   reports `ok=True`. See #2145 (random effect) and #2146 (factor dummy).
/// * **NaN.** Every quiet/signalling NaN payload and sign bit denotes "not a
///   number", so `2^53`-ish distinct bit patterns would otherwise intern as
///   distinct levels. (NaN group codes are rejected upstream on most paths, but
///   canonicalising here keeps the key numerically honest regardless.)
///
/// This maps both encodings to a single canonical key while leaving every
/// ordinary finite value bit-stable, so that
/// `canonical_level_bits(a) == canonical_level_bits(b)` iff `a` and `b` name the
/// same real-valued level. Interning and lookup must **both** route through this
/// function; because it is idempotent, applying it to an already-canonical
/// frozen level set is a no-op.
#[inline]
pub fn canonical_level_bits(v: f64) -> u64 {
    if v == 0.0 {
        // Matches both +0.0 and -0.0 (IEEE-754: -0.0 == 0.0); collapse to +0.0.
        0.0_f64.to_bits()
    } else if v.is_nan() {
        // Collapse every NaN payload/sign to one canonical quiet-NaN key.
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

// ---------------------------------------------------------------------------
// Typed error
// ---------------------------------------------------------------------------

/// Typed error variants for the data-loading module.
///
/// Public entry points continue to return `Result<_, String>`; this enum is
/// materialized at leaf sites and converted at the boundary via
/// `From<DataError> for String` so error text remains byte-identical to the
/// previous ad-hoc `format!(...)` output.
#[derive(Debug, Clone)]
pub enum DataError {
    /// Schema/column shape disagrees with the file: row width mismatch,
    /// requested column missing from headers, schema-declared kind violated by
    /// a row, or an unseen categorical level encountered under
    /// `UnseenCategoryPolicy::Error`.
    SchemaMismatch { reason: String },
    /// Failed to open, decode, or read structural bytes of the source
    /// (CSV/TSV row read, parquet metadata, file extension detection, Arrow
    /// record-batch reads, or dictionary decoding).
    ParseError { reason: String },
    /// Internal encoding bookkeeping failed: a categorical map expected by the
    /// schema path was missing, or a level expected to be present in the
    /// per-column inference state was not found during fix-up.
    EncodingFailure { reason: String },
    /// The source has no headers, no rows, or contains an empty / missing
    /// field at a row that requires a value.
    EmptyInput { reason: String },
    /// A cell value cannot be used as a feature: an Arrow null or an
    /// unsupported Arrow data type for the column. A missing, non-finite or
    /// unseen cell of a column the model reads is [`DataError::InvalidCell`].
    InvalidValue { reason: String },
    /// One cell of a column the model reads cannot be encoded: a missing or
    /// non-finite numeric value, a missing categorical label, or a label the
    /// training data never had. Structured so every front end routes it by
    /// variant rather than by message: at predict time Python raises
    /// `PredictInputError` and the CLI prints the same text and advice.
    InvalidCell {
        /// The column holding the cell.
        column: String,
        /// The 1-based data row, as the message prints it.
        row: usize,
        problem: CellProblem,
        /// The data file the row came from, when the table was read from one.
        source: Option<String>,
    },
    /// A complete table reached the fitting boundary but one of its columns
    /// cannot identify a model effect. Unlike `InvalidValue`, this retains
    /// both pieces of machine-readable context for front ends.
    DegenerateColumn { column: String, problem: String },
    /// A formula or call site references a column name that is not present in
    /// the input data. Structured so the FFI boundary can raise a typed
    /// Python exception (`gamfit.errors.ColumnNotFoundError`) carrying the missing
    /// name, available columns, and similarity suggestions as attributes —
    /// not as a parsed-back-out substring of the human display text.
    ///
    ColumnNotFound {
        /// The missing column name, exactly as the user wrote it.
        name: String,
        /// Optional role label (`"response"`, `"entry"`, `"exit"`, etc.)
        /// supplied at the resolution site to disambiguate which slot in the
        /// formula referenced the bad name. `None` for bare term references.
        role: Option<String>,
        /// All headers present in the input table at resolution time, sorted.
        available: Vec<String>,
        /// Cheap similarity suggestions (case-insensitive substring or
        /// shared-prefix length ≥ 3), sorted; empty when no header is close.
        similar: Vec<String>,
        /// True iff the available set has exactly one entry and that entry
        /// contains a literal tab — i.e. the user almost certainly handed gam
        /// a TSV file under a `.csv` filename. Surfaced as a structured
        /// boolean rather than re-parsed from prose at the boundary.
        tsv_hint: bool,
    },
}

/// Why a cell of [`DataError::InvalidCell`] cannot be encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CellProblem {
    /// A missing, NaN or infinite value in a numeric column.
    NonFinite,
    /// A missing label in a categorical column: a missing label is not a level.
    MissingLevel,
    /// A label the training data never had, in a column whose levels were
    /// fixed at fit time.
    UnseenLevel {
        level: String,
        /// The column's training levels, in schema order.
        known_levels: Vec<String>,
    },
}

impl DataError {
    /// A missing or non-finite value in numeric column `column`.
    #[must_use]
    pub fn non_finite_cell(column: &str, row: usize) -> Self {
        Self::InvalidCell {
            column: column.to_string(),
            row,
            problem: CellProblem::NonFinite,
            source: None,
        }
    }

    /// A missing label in categorical column `column`.
    #[must_use]
    pub fn missing_level_cell(column: &str, row: usize) -> Self {
        Self::InvalidCell {
            column: column.to_string(),
            row,
            problem: CellProblem::MissingLevel,
            source: None,
        }
    }

    /// Label `level` of categorical column `column` is not a training level.
    #[must_use]
    pub fn unseen_level_cell(column: &str, row: usize, level: &str, known_levels: &[String]) -> Self {
        Self::InvalidCell {
            column: column.to_string(),
            row,
            problem: CellProblem::UnseenLevel {
                level: level.to_string(),
                known_levels: known_levels.to_vec(),
            },
            source: None,
        }
    }

    /// Attach the source file to errors produced while loading a table.
    ///
    /// Column lookup and degenerate-column errors already identify the
    /// offending column and expose structured fields to the Python boundary,
    /// so they deliberately remain unchanged. An invalid cell keeps its
    /// structured column and row and records the file beside them; all other
    /// ingest failures need the file identity in their reason.
    #[must_use]
    fn with_source_path(self, path: &Path) -> Self {
        let qualify = |reason: String| {
            if reason.contains(&path.display().to_string()) {
                reason
            } else {
                format!("data file '{}': {reason}", path.display())
            }
        };
        match self {
            Self::SchemaMismatch { reason } => Self::SchemaMismatch { reason: qualify(reason) },
            Self::ParseError { reason } => Self::ParseError { reason: qualify(reason) },
            Self::EncodingFailure { reason } => Self::EncodingFailure { reason: qualify(reason) },
            Self::EmptyInput { reason } => Self::EmptyInput { reason: qualify(reason) },
            Self::InvalidValue { reason } => Self::InvalidValue { reason: qualify(reason) },
            column @ Self::ColumnNotFound { .. } => column,
            degenerate @ Self::DegenerateColumn { .. } => degenerate,
            Self::InvalidCell {
                column,
                row,
                problem,
                source: _,
            } => Self::InvalidCell {
                column,
                row,
                problem,
                source: Some(path.display().to_string()),
            },
        }
    }

    /// The remediation a user can act on, when the failure has one; the single
    /// source of the advice every front end prints beside the error.
    #[must_use]
    pub fn advice(&self) -> Option<String> {
        match self {
            Self::SchemaMismatch { .. } => Some(
                "Verify the new data has the same columns and types as the training data \
                 and that the formula terms match."
                    .to_string(),
            ),
            Self::InvalidCell { column, problem, .. } => Some(match problem {
                CellProblem::NonFinite => format!(
                    "Drop or impute the rows whose '{column}' value is missing, NaN or \
                     infinite; the model reads every cell of the columns its terms use."
                ),
                CellProblem::MissingLevel => format!(
                    "Fill the missing '{column}' labels with one of its training levels, \
                     or drop those rows."
                ),
                CellProblem::UnseenLevel { .. } => format!(
                    "Map the label onto one of the training levels of '{column}' or drop \
                     those rows; fit the column as group({column}) for a random effect \
                     that predicts held-out levels."
                ),
            }),
            Self::ParseError { .. }
            | Self::EncodingFailure { .. }
            | Self::EmptyInput { .. }
            | Self::InvalidValue { .. }
            | Self::DegenerateColumn { .. }
            | Self::ColumnNotFound { .. } => None,
        }
    }

    /// The `Enum::Variant` name a front end prints beside the message.
    #[must_use]
    pub fn variant_name(&self) -> &'static str {
        match self {
            Self::SchemaMismatch { .. } => "DataError::SchemaMismatch",
            Self::ParseError { .. } => "DataError::ParseError",
            Self::EncodingFailure { .. } => "DataError::EncodingFailure",
            Self::EmptyInput { .. } => "DataError::EmptyInput",
            Self::InvalidValue { .. } => "DataError::InvalidValue",
            Self::InvalidCell { .. } => "DataError::InvalidCell",
            Self::DegenerateColumn { .. } => "DataError::DegenerateColumn",
            Self::ColumnNotFound { .. } => "DataError::ColumnNotFound",
        }
    }

    /// The user-facing category every front end classifies this failure by.
    ///
    /// A missing column is a defect of the request (the formula names a
    /// column the table does not have); encoding bookkeeping is an engine
    /// invariant; every other ingest failure is a property of the data.
    #[must_use]
    pub fn error_category(&self) -> ErrorCategory {
        match self {
            Self::ColumnNotFound { .. } => ErrorCategory::Formula,
            Self::EncodingFailure { .. } => ErrorCategory::Internal,
            Self::SchemaMismatch { .. }
            | Self::ParseError { .. }
            | Self::EmptyInput { .. }
            | Self::InvalidValue { .. }
            | Self::InvalidCell { .. }
            | Self::DegenerateColumn { .. } => ErrorCategory::Data,
        }
    }

    /// Build a typed `ColumnNotFound` from the column map of the resolved
    /// dataset. Centralises the similarity / TSV-hint heuristics that the
    /// legacy `missing_column_message` helper used to perform inline so all
    /// callers — leaf `resolve_col*` shims and the requested-columns
    /// projection — produce identical payloads.
    pub fn column_not_found(
        col_map: &HashMap<String, usize>,
        name: &str,
        role: Option<&str>,
    ) -> Self {
        let target_lower = name.to_lowercase();
        let mut similar: Vec<String> = col_map
            .keys()
            .filter(|k| {
                let k_lower = k.to_lowercase();
                k_lower.contains(&target_lower)
                    || target_lower.contains(&k_lower)
                    || shared_prefix(&k_lower, &target_lower) >= 3
            })
            .cloned()
            .collect();
        similar.sort_unstable();
        let mut available: Vec<String> = col_map.keys().cloned().collect();
        available.sort_unstable();
        let tsv_hint = available.len() == 1 && available[0].contains('\t');
        Self::ColumnNotFound {
            name: name.to_string(),
            role: role.map(str::to_string),
            available,
            similar,
            tsv_hint,
        }
    }
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataError::SchemaMismatch { reason }
            | DataError::ParseError { reason }
            | DataError::EncodingFailure { reason }
            | DataError::EmptyInput { reason }
            | DataError::InvalidValue { reason } => f.write_str(reason),
            DataError::DegenerateColumn { column, problem } => {
                write!(f, "column '{column}' {problem}")
            }
            DataError::InvalidCell {
                column,
                row,
                problem,
                source,
            } => {
                if let Some(source) = source {
                    write!(f, "data file '{source}': ")?;
                }
                match problem {
                    CellProblem::NonFinite => {
                        write!(f, "non-finite value at row {row}, column '{column}'")
                    }
                    CellProblem::MissingLevel => {
                        write!(f, "missing value at row {row}, categorical column '{column}'")
                    }
                    CellProblem::UnseenLevel {
                        level,
                        known_levels,
                    } => write!(
                        f,
                        "unseen level '{level}' in categorical column '{column}' at row {row}; \
                         allowed levels: {}",
                        known_levels.join(",")
                    ),
                }
            }
            DataError::ColumnNotFound {
                name,
                role,
                available,
                similar,
                tsv_hint,
            } => {
                let label = match role {
                    Some(r) => format!("{r} column '{name}'"),
                    None => format!("column '{name}'"),
                };
                let tsv_suffix = if *tsv_hint {
                    " — your file appears to be tab-separated; gam expects comma-separated CSV. \
         Replace tabs with commas, or pre-convert with `tr '\\t' ',' < file.tsv > file.csv`."
                } else {
                    ""
                };
                if similar.is_empty() {
                    write!(
                        f,
                        "{label} not found in data. Available columns: [{}]{tsv_suffix}",
                        available.join(", ")
                    )
                } else {
                    write!(
                        f,
                        "{label} not found in data. Did you mean one of [{}]? Full list: [{}]{tsv_suffix}",
                        similar.join(", "),
                        available.join(", ")
                    )
                }
            }
        }
    }
}

impl std::error::Error for DataError {}

impl From<DataError> for String {
    fn from(err: DataError) -> String {
        err.to_string()
    }
}

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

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

impl SchemaColumn {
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

    fn unseen_code_for(&self, column_name: &str, level_count: usize) -> Option<f64> {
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

impl EncodedDataset {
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
        if self.headers.is_empty() {
            return Err(DataError::DegenerateColumn {
                column: "<table>".to_string(),
                problem: "has no columns".to_string(),
            });
        }
        let mut seen = HashSet::with_capacity(self.headers.len());
        for name in &self.headers {
            if !seen.insert(name.as_str()) {
                return Err(DataError::DegenerateColumn {
                    column: name.clone(),
                    problem: "has a duplicate name".to_string(),
                });
            }
        }
        if self.values.nrows() == 0 {
            return Err(DataError::DegenerateColumn {
                column: "<table>".to_string(),
                problem: "has no observations".to_string(),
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
            let finite_count = column.iter().filter(|value| value.is_finite()).count();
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
        // Iterate column-by-column (contiguous in C-order Array2 along axis 0
        // only when the array is Fortran-order; here Array2 is row-major so
        // each column is strided. However, scanning one column at a time keeps
        // each column's working set hot, lets rayon parallelize across
        // columns, and avoids the previous outer-col/inner-row pattern that
        // re-streamed all rows per column with stride `p`.
        gam_runtime::parallel::install(|| {
            self.values
                .axis_iter(Axis(1))
                .into_par_iter()
                .map(|col| {
                    let (lo, hi) = col.iter().fold(
                        (f64::INFINITY, f64::NEG_INFINITY),
                        |(lo, hi), &v| {
                            if v.is_finite() {
                                (lo.min(v), hi.max(v))
                            } else {
                                (lo, hi)
                            }
                        },
                    );
                    if !lo.is_finite() || !hi.is_finite() {
                        (0.0, 0.0)
                    } else {
                        (lo, hi)
                    }
                })
                .collect()
        })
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

fn shared_prefix(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(ca, cb)| ca == cb)
        .count()
}

// ---------------------------------------------------------------------------
// Format detection
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DataFormat {
    Csv,
    Tsv,
    Parquet,
}

fn detect_format(path: &Path) -> Result<DataFormat, DataError> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match ext.as_str() {
        "csv" => Ok(DataFormat::Csv),
        "tsv" | "txt" | "tab" => Ok(DataFormat::Tsv),
        "parquet" | "pq" | "pqt" => Ok(DataFormat::Parquet),
        other => Err(DataError::ParseError {
            reason: format!(
                "unsupported data file extension '.{other}'; expected csv, tsv, txt, parquet, or pq: '{}'",
                path.display()
            ),
        }),
    }
}

// ---------------------------------------------------------------------------
// Unified public API  — format auto-detected, zero extra CLI args
// ---------------------------------------------------------------------------

pub fn load_dataset_projected(
    path: &Path,
    requested_columns: &[String],
) -> Result<EncodedDataset, DataError> {
    load_dataset_projected_with_categorical_roles(path, requested_columns, &HashSet::new())
}

/// Schema-inferring projected loader that forces a set of columns to
/// [`ColumnKindTag::Categorical`] regardless of whether their labels parse as
/// numbers.
///
/// An untyped CSV/TSV/parquet-numeric frame cannot carry the dtype the typed
/// Python frame stamps via [`CATEGORICAL_CELL_SENTINEL`], so the value-based
/// inferer would otherwise demote an integer/numeric-coded factor (e.g. a
/// `group(region)` grouping coded `0,1,2,3`) to `Continuous` and fit a single
/// numeric ramp instead of one centred factor level per code. That makes the
/// CLI's design strictly lower-capacity than the Python `gamfit.fit` design for
/// the same data, which generalizes worse on every seed.
///
/// `categorical_roles` is keyed on the *formula role*, not on a value
/// heuristic: a column is forced categorical only when the formula uses it in a
/// role that is a factor by construction (`group(g)` / `factor(g)`
/// random-effect terms, or a categorical/multinomial response). A bare `+ x`
/// linear term and a smooth argument `s(x)` are deliberately NOT included — they
/// stay value-inferred, so a genuinely continuous integer covariate like
/// `s(age)` or `+ age` remains `Continuous`. This mirrors the Python sentinel
/// outcome (`force_categorical`, the column-major inferer) while keying it on
/// the role the user actually declared.
pub fn load_dataset_projected_with_categorical_roles(
    path: &Path,
    requested_columns: &[String],
    categorical_roles: &HashSet<&str>,
) -> Result<EncodedDataset, DataError> {
    (match detect_format(path)? {
        DataFormat::Csv => {
            load_delimited_inferred(path, b',', requested_columns, categorical_roles)
        }
        DataFormat::Tsv => {
            load_delimited_inferred(path, b'\t', requested_columns, categorical_roles)
        }
        DataFormat::Parquet => load_parquet_inferred(path, requested_columns, categorical_roles),
    })
    .map_err(|error| error.with_source_path(path))
}

pub fn load_datasetwith_schema_projected(
    path: &Path,
    schema: &DataSchema,
    unseen_policy: UnseenCategoryPolicy,
    requested_columns: &[String],
) -> Result<EncodedDataset, DataError> {
    (match detect_format(path)? {
        DataFormat::Csv => {
            load_delimited_with_schema(path, b',', schema, unseen_policy, requested_columns)
        }
        DataFormat::Tsv => {
            load_delimited_with_schema(path, b'\t', schema, unseen_policy, requested_columns)
        }
        DataFormat::Parquet => {
            load_parquet_with_schema(path, schema, unseen_policy, requested_columns)
        }
    })
    .map_err(|error| error.with_source_path(path))
}

/// Read one column as text, one string per data row, with no kind inference.
///
/// This is for columns that are carried through rather than modelled, such as
/// a row identifier echoed into prediction output. It must return the text the
/// user wrote, not a re-rendering of a number. A numeric encoder would print
/// the ID `00123` as `123`, collapse int64 IDs above 2^53 onto their neighbours,
/// and refuse `NA`.
///
/// * CSV/TSV: each cell is returned trimmed, which is the text every loader
///   here sees. Headers, duplicate or missing column names, and row widths are
///   checked exactly as the inferred loader checks them.
/// * Parquet: integers are exact; floats use the shortest text that
///   round-trips the stored value; strings, dictionaries and every other Arrow
///   type use Arrow's display formatting. A null is the empty string, which is
///   how CSV writes an absent field.
pub fn load_column_text(path: &Path, column: &str) -> Result<Vec<String>, DataError> {
    (match detect_format(path)? {
        DataFormat::Csv => load_delimited_column_text(path, b',', column),
        DataFormat::Tsv => load_delimited_column_text(path, b'\t', column),
        DataFormat::Parquet => load_parquet_column_text(path, column),
    })
    .map_err(|error| error.with_source_path(path))
}

fn load_delimited_column_text(
    path: &Path,
    delimiter: u8,
    column: &str,
) -> Result<Vec<String>, DataError> {
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .delimiter(delimiter)
        .from_path(path)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed to open '{}': {e}", path.display()),
        })?;
    let all_headers: Vec<String> = rdr
        .headers()
        .map_err(|e| DataError::ParseError {
            reason: format!("failed to read headers: {e}"),
        })?
        .iter()
        .map(|s| s.trim().to_string())
        .collect();
    let selected = resolve_requested_columns(&all_headers, &[column.to_string()])?;
    let col_idx = selected[0];
    let mut out = Vec::new();
    let mut record = StringRecord::new();
    while rdr
        .read_record(&mut record)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed reading row: {e}"),
        })?
    {
        if record.len() != all_headers.len() {
            return Err(DataError::SchemaMismatch {
                reason: format!(
                    "row width mismatch at row {}: got {} fields, expected {}",
                    out.len() + 1,
                    record.len(),
                    all_headers.len()
                ),
            });
        }
        out.push(
            record
                .get(col_idx)
                .expect("record width was checked against the header row above")
                .trim()
                .to_string(),
        );
    }
    Ok(out)
}

fn load_parquet_column_text(path: &Path, column: &str) -> Result<Vec<String>, DataError> {
    use arrow::array::{Float32Array, Float64Array};
    use arrow::datatypes::DataType;
    use arrow::util::display::{ArrayFormatter, FormatOptions};
    use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};

    let file = std::fs::File::open(path).map_err(|e| DataError::ParseError {
        reason: format!("failed to open parquet '{}': {e}", path.display()),
    })?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| DataError::ParseError {
            reason: format!("failed to read parquet metadata '{}': {e}", path.display()),
        })?;
    let all_headers: Vec<String> = builder
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let selected = resolve_requested_columns(&all_headers, &[column.to_string()])?;
    let projection = ProjectionMask::roots(builder.parquet_schema(), selected.iter().copied());
    let reader = builder
        .with_projection(projection)
        .build()
        .map_err(|e| DataError::ParseError {
            reason: format!("failed to build parquet reader: {e}"),
        })?;
    let options = FormatOptions::default();
    let mut out = Vec::new();
    for batch_result in reader {
        let batch = batch_result.map_err(|e| DataError::ParseError {
            reason: format!("failed to read parquet record batch: {e}"),
        })?;
        let col = batch.column(0).as_ref();
        // Arrow's display writes a float with a trailing `.0`; the shortest
        // round-trip text keeps an integral float ID such as `17` unchanged.
        macro_rules! push_floats {
            ($array_type:ty) => {{
                let array = col
                    .as_any()
                    .downcast_ref::<$array_type>()
                    .expect("array type is the one this `col.data_type()` arm matched");
                out.extend(
                    array
                        .iter()
                        .map(|value| value.map_or_else(String::new, |value| value.to_string())),
                );
            }};
        }
        match col.data_type() {
            DataType::Float64 => push_floats!(Float64Array),
            DataType::Float32 => push_floats!(Float32Array),
            _ => {
                let formatter =
                    ArrayFormatter::try_new(col, &options).map_err(|e| DataError::InvalidValue {
                        reason: format!("cannot render parquet column '{column}' as text: {e}"),
                    })?;
                for i in 0..col.len() {
                    let row = out.len() + 1;
                    out.push(formatter.value(i).try_to_string().map_err(|e| {
                        DataError::InvalidValue {
                            reason: format!(
                                "cannot render parquet column '{column}' row {row} as text: {e}"
                            ),
                        }
                    })?);
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// CSV convenience loader — infers the schema from the file header.
// ---------------------------------------------------------------------------

pub fn load_csvwith_inferred_schema(path: &Path) -> Result<EncodedDataset, DataError> {
    load_delimited_inferred(path, b',', &[], &HashSet::new())
        .map_err(|error| error.with_source_path(path))
}

// ---------------------------------------------------------------------------
// Delimited (CSV / TSV) — streaming, columnar, single-pass
// ---------------------------------------------------------------------------

/// Maximum number of rows used for schema inference when no schema is provided.
/// Prefix a typed Python frame stamps onto a cell that originates from a
/// genuinely-categorical source column (string / object / categorical dtype).
/// Schema inference and the schema-guided predict ingest
/// (`gam-pyffi::string_records_from_rows`) both strip this prefix before
/// recording or matching a level; its presence forces
/// the column to `Categorical` even when every label parses as a number, so a
/// string column labeled "0","1","2" is one centred factor level per label
/// rather than a numeric ramp (#1317 / #1318). A leading NUL never appears in a
/// numeric literal, so an untyped CSV/array frame (no prefix) is unaffected.
pub const CATEGORICAL_CELL_SENTINEL: char = '\u{0}';

/// Strip the leading [`CATEGORICAL_CELL_SENTINEL`] from a cell if present,
/// returning the clean text and whether the marker was found.
pub fn strip_categorical_sentinel(cell: &str) -> (&str, bool) {
    match cell.strip_prefix(CATEGORICAL_CELL_SENTINEL) {
        Some(rest) => (rest, true),
        None => (cell, false),
    }
}

fn resolve_requested_columns(
    all_headers: &[String],
    requested_columns: &[String],
) -> Result<Vec<usize>, DataError> {
    if requested_columns.is_empty() {
        return Ok((0..all_headers.len()).collect());
    }

    let requested_set: HashSet<&str> = requested_columns.iter().map(String::as_str).collect();
    let mut selected = Vec::with_capacity(requested_set.len());
    let mut selected_names: HashSet<&str> = HashSet::with_capacity(requested_set.len());
    for (idx, name) in all_headers.iter().enumerate() {
        if requested_set.contains(name.as_str()) {
            // A requested column the file names twice cannot be projected onto
            // one column. Without this the count check below mistook the extra
            // match for a missing column and reported an empty list of names.
            if !selected_names.insert(name.as_str()) {
                return Err(DataError::DegenerateColumn {
                    column: name.clone(),
                    problem: "has a duplicate name".to_string(),
                });
            }
            selected.push(idx);
        }
    }

    // With duplicates refused above, a short selection means a requested name
    // the file does not have. The first one in request order is reported,
    // typed, exactly as formula resolution reports a missing column: the
    // request named a column the table lacks, the request's defect.
    let available_map: HashMap<String, usize> = all_headers
        .iter()
        .enumerate()
        .map(|(index, header)| (header.clone(), index))
        .collect();
    if let Some(missing) = requested_columns
        .iter()
        .find(|name| !available_map.contains_key(name.as_str()))
    {
        return Err(DataError::column_not_found(
            &available_map,
            missing,
            Some("requested"),
        ));
    }

    Ok(selected)
}

fn projected_headers(all_headers: &[String], selected_indices: &[usize]) -> Vec<String> {
    selected_indices
        .iter()
        .map(|&idx| all_headers[idx].clone())
        .collect()
}

fn load_delimited_inferred(
    path: &Path,
    delimiter: u8,
    requested_columns: &[String],
    categorical_roles: &HashSet<&str>,
) -> Result<EncodedDataset, DataError> {
    let t_open = std::time::Instant::now();
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .delimiter(delimiter)
        .from_path(path)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed to open '{}': {e}", path.display()),
        })?;

    let all_headers: Vec<String> = rdr
        .headers()
        .map_err(|e| DataError::ParseError {
            reason: format!("failed to read headers: {e}"),
        })?
        .iter()
        .map(|s| s.trim().to_string())
        .collect();
    if all_headers.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "file has no headers".to_string(),
        });
    }
    let selected_indices = resolve_requested_columns(&all_headers, requested_columns)?;
    let headers = projected_headers(&all_headers, &selected_indices);
    let p = headers.len();
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    if open_ms > 100.0 {
        log::debug!(
            "[DATA-LOAD] delim_open+headers | n_headers={} | n_proj={} | {:.1}ms",
            all_headers.len(),
            p,
            open_ms
        );
    }

    // Pass 1 discovers only the schema and row count. Keeping one inference
    // state per column (instead of one owned String per cell) makes peak memory
    // independent of the file's textual representation.
    let mut inference = vec![DelimitedInferenceState::default(); p];
    let mut total_rows: usize = 0;
    let t_stream = std::time::Instant::now();
    let mut record = StringRecord::new();
    while rdr
        .read_record(&mut record)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed reading row: {e}"),
        })?
    {
        if record.len() != all_headers.len() {
            return Err(DataError::SchemaMismatch {
                reason: format!(
                    "row width mismatch at row {}: got {} fields, expected {}",
                    total_rows + 1,
                    record.len(),
                    all_headers.len()
                ),
            });
        }
        total_rows += 1;
        for (j, &selected_idx) in selected_indices.iter().enumerate() {
            inference[j].observe(
                record
                    .get(selected_idx)
                    .expect("record width was checked against the header row above")
                    .trim(),
                total_rows,
                &headers[j],
            )?;
        }
    }

    let stream_ms = t_stream.elapsed().as_secs_f64() * 1000.0;
    if stream_ms > 100.0 {
        log::debug!(
            "[DATA-LOAD] delim_stream | n_rows={} | n_cols={} | {:.1}ms",
            total_rows,
            p,
            stream_ms
        );
    }

    if total_rows == 0 {
        return Err(DataError::EmptyInput {
            reason: "file has no rows".to_string(),
        });
    }

    let t_schema = std::time::Instant::now();
    let column_kinds = inference
        .iter()
        .enumerate()
        .map(|(j, state)| state.kind(categorical_roles.contains(headers[j].as_str())))
        .collect::<Vec<_>>();
    let schema_ms = t_schema.elapsed().as_secs_f64() * 1000.0;
    if schema_ms > 100.0 {
        let n_cat = column_kinds
            .iter()
            .filter(|k| matches!(k, ColumnKindTag::Categorical))
            .count();
        log::debug!(
            "[DATA-LOAD] delim_convert+infer | n_cols={} | n_cat={} | {:.1}ms",
            p,
            n_cat,
            schema_ms
        );
    }

    // Pass 2 parses directly into the one final allocation. Categorical cells
    // receive provisional encounter-order codes while only the UNIQUE level
    // strings remain resident; a final in-place remap establishes canonical
    // sorted codes without retaining a per-cell string table.
    let t_assemble = std::time::Instant::now();
    let mut values = Array2::<f64>::zeros((total_rows, p));
    let mut categorical_encoders = (0..p)
        .map(|j| {
            matches!(column_kinds[j], ColumnKindTag::Categorical).then(CategoricalEncoder::default)
        })
        .collect::<Vec<_>>();
    let mut encode_rdr = ReaderBuilder::new()
        .has_headers(true)
        .delimiter(delimiter)
        .from_path(path)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed to reopen '{}': {e}", path.display()),
        })?;
    encode_rdr.headers().map_err(|e| DataError::ParseError {
        reason: format!("failed to reread headers: {e}"),
    })?;
    let mut encoded_rows = 0usize;
    while encode_rdr
        .read_record(&mut record)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed reading row: {e}"),
        })?
    {
        if record.len() != all_headers.len() {
            return Err(DataError::SchemaMismatch {
                reason: format!(
                    "row width mismatch at row {}: got {} fields, expected {}",
                    encoded_rows + 1,
                    record.len(),
                    all_headers.len()
                ),
            });
        }
        if encoded_rows >= total_rows {
            return Err(DataError::SchemaMismatch {
                reason: "data file changed while its schema was being discovered".to_string(),
            });
        }
        for (j, &selected_idx) in selected_indices.iter().enumerate() {
            let raw = record
                .get(selected_idx)
                .expect("record width was checked against the header row above")
                .trim();
            values[[encoded_rows, j]] = match column_kinds[j] {
                ColumnKindTag::Continuous | ColumnKindTag::Binary => {
                    parse_inferred_numeric_cell(raw, encoded_rows + 1, &headers[j])?
                }
                ColumnKindTag::Categorical => {
                    if raw.is_empty() {
                        return Err(DataError::EmptyInput {
                            reason: format!(
                                "empty field at row {}, column '{}'",
                                encoded_rows + 1,
                                &headers[j]
                            ),
                        });
                    }
                    categorical_encoders[j]
                        .as_mut()
                        .expect("categorical encoder")
                        .encode(raw) as f64
                }
            };
        }
        encoded_rows += 1;
    }
    if encoded_rows != total_rows {
        return Err(DataError::SchemaMismatch {
            reason: "data file changed while its schema was being discovered".to_string(),
        });
    }

    let mut levels = vec![Vec::<String>::new(); p];
    for (j, encoder) in categorical_encoders.into_iter().enumerate() {
        if let Some(encoder) = encoder {
            levels[j] = encoder.finish(values.column_mut(j), LevelOrder::Canonical);
        }
    }
    let assemble_ms = t_assemble.elapsed().as_secs_f64() * 1000.0;
    if assemble_ms > 100.0 {
        log::debug!(
            "[DATA-LOAD] delim_assemble_array2 | n_rows={} | n_cols={} | {:.1}ms",
            total_rows,
            p,
            assemble_ms
        );
    }

    let schema = DataSchema {
        columns: headers
            .iter()
            .enumerate()
            .map(|(j, name)| SchemaColumn {
                name: name.clone(),
                kind: column_kinds[j],
                levels: std::mem::take(&mut levels[j]),
            })
            .collect(),
    };
    Ok(EncodedDataset {
        headers,
        values,
        schema,
        column_kinds,
    })
}

#[derive(Clone, Copy)]
struct DelimitedInferenceState {
    all_numeric: bool,
    all_binary: bool,
    /// At least one cell was actually present and parsed as a number. Without
    /// it an all-missing column would keep `all_numeric` vacuously true and
    /// become an all-NaN Binary column (#2495).
    saw_numeric: bool,
}

impl Default for DelimitedInferenceState {
    fn default() -> Self {
        Self {
            all_numeric: true,
            all_binary: true,
            saw_numeric: false,
        }
    }
}

impl DelimitedInferenceState {
    fn observe(&mut self, raw: &str, row: usize, header: &str) -> Result<(), DataError> {
        if raw.is_empty() {
            return Err(DataError::EmptyInput {
                reason: format!("empty field at row {row}, column '{header}'"),
            });
        }
        // #2495: a missing marker is neither a number nor a level — it must not
        // drag the column out of `all_numeric` and into a factor over its own
        // measurements. Same rule as `infer_schema_column`.
        if is_missing_marker(raw) {
            return Ok(());
        }
        match raw.parse::<f64>() {
            Ok(value) => {
                self.saw_numeric = true;
                if !value.is_finite() {
                    return Err(DataError::non_finite_cell(header, row));
                }
                if !is_binary_value(value) {
                    self.all_binary = false;
                }
            }
            Err(_) => {
                self.all_numeric = false;
                self.all_binary = false;
            }
        }
        Ok(())
    }

    fn kind(self, force_categorical: bool) -> ColumnKindTag {
        if force_categorical || !(self.all_numeric && self.saw_numeric) {
            ColumnKindTag::Categorical
        } else if self.all_binary {
            ColumnKindTag::Binary
        } else {
            ColumnKindTag::Continuous
        }
    }
}

/// Is this cell a MISSING-VALUE marker rather than a value?
///
/// The tokens are the ones the tools gam ingests from actually write for a
/// missing cell: `NA` is what R's `write.csv` emits and is by far the most
/// common in practice; `N/A` comes out of spreadsheet exports; `NULL` out of SQL
/// dumps. Matched case-insensitively because the same tools disagree on case.
///
/// Deliberately NOT here:
/// * the empty field — it is already a hard `EmptyInput` error on every path,
///   and relaxing that is a separate decision with its own blast radius;
/// * `NaN` / `inf` — those *do* parse via `f64::from_str`, so they already hit
///   the `!value.is_finite()` guard and raise `InvalidValue`. That is loud and
///   correct, and must stay that way.
///
/// The silent-wrong-data class this exists to kill is exactly the tokens that
/// neither parse as a number nor are a genuine category (#2495).
fn is_missing_marker(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_uppercase().as_str(),
        "NA" | "N/A" | "NULL"
    )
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

fn parse_inferred_numeric_cell(raw: &str, row: usize, header: &str) -> Result<f64, DataError> {
    if raw.is_empty() {
        return Err(DataError::EmptyInput {
            reason: format!("empty field at row {row}, column '{header}'"),
        });
    }
    // A missing cell in a numeric column IS the missing value, not a parse
    // failure. NaN is the representation callers already assume when they filter
    // with `is_finite()`; before #2495 the column was re-typed categorical and
    // the level index was handed back as the measurement.
    if is_missing_marker(raw) {
        return Ok(f64::NAN);
    }
    let value = raw
        .parse::<f64>()
        .map_err(|error| DataError::ParseError {
            reason: format!(
                "failed to parse numeric value '{raw}' at row {row}, column '{header}': {error}"
            ),
        })?;
    if !value.is_finite() {
        return Err(DataError::non_finite_cell(header, row));
    }
    Ok(value)
}

#[derive(Clone, Copy)]
enum LevelOrder {
    Encounter,
    Canonical,
}

/// Single-owner categorical encoder used by the file loaders.
///
/// The map owns each distinct label exactly once and assigns an encounter-order
/// code while rows stream into the final numeric matrix. Finalization consumes
/// the map, moving those same `String` allocations into the schema and, when a
/// canonical order is required, remapping only the numeric codes in place.
/// This avoids the former map + level-vector + canonicalization-clone triple
/// ownership, whose text payload became row-sized for high-cardinality factors.
#[derive(Default)]
struct CategoricalEncoder {
    encounter_codes: HashMap<String, usize>,
}

impl CategoricalEncoder {
    fn encode(&mut self, label: &str) -> usize {
        if let Some(&code) = self.encounter_codes.get(label) {
            return code;
        }
        let code = self.encounter_codes.len();
        self.encounter_codes.insert(label.to_owned(), code);
        code
    }

    fn finish(self, mut encoded: ArrayViewMut1<'_, f64>, order: LevelOrder) -> Vec<String> {
        match order {
            LevelOrder::Encounter => {
                let mut levels = std::iter::repeat_with(|| None)
                    .take(self.encounter_codes.len())
                    .collect::<Vec<Option<String>>>();
                for (level, old_code) in self.encounter_codes {
                    levels[old_code] = Some(level);
                }
                levels
                    .into_iter()
                    .map(|level| level.expect("encounter code must name one level"))
                    .collect()
            }
            LevelOrder::Canonical => {
                let mut levels_with_old_codes =
                    self.encounter_codes.into_iter().collect::<Vec<_>>();
                levels_with_old_codes
                    .sort_by(|(a, _), (b, _)| natural_level_cmp(a.as_str(), b.as_str()));
                let mut remap = vec![0usize; levels_with_old_codes.len()];
                for (new_code, (_, old_code)) in levels_with_old_codes.iter().enumerate() {
                    remap[*old_code] = new_code;
                }
                for code in encoded.iter_mut() {
                    if code.is_finite() {
                        *code = remap[*code as usize] as f64;
                    }
                }
                levels_with_old_codes
                    .into_iter()
                    .map(|(level, _)| level)
                    .collect()
            }
        }
    }
}

fn load_delimited_with_schema(
    path: &Path,
    delimiter: u8,
    schema: &DataSchema,
    unseen_policy: UnseenCategoryPolicy,
    requested_columns: &[String],
) -> Result<EncodedDataset, DataError> {
    let t_open = std::time::Instant::now();
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .delimiter(delimiter)
        .from_path(path)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed to open '{}': {e}", path.display()),
        })?;

    let all_headers: Vec<String> = rdr
        .headers()
        .map_err(|e| DataError::ParseError {
            reason: format!("failed to read headers: {e}"),
        })?
        .iter()
        .map(|s| s.trim().to_string())
        .collect();
    if all_headers.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "file has no headers".to_string(),
        });
    }
    let selected_indices = resolve_requested_columns(&all_headers, requested_columns)?;
    let headers = projected_headers(&all_headers, &selected_indices);
    let p = headers.len();
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    if open_ms > 100.0 {
        log::debug!(
            "[DATA-LOAD] delim_schema_open+headers | n_headers={} | n_proj={} | {:.1}ms",
            all_headers.len(),
            p,
            open_ms
        );
    }

    // Build per-column metadata from schema.
    let schema_byname: HashMap<&str, &SchemaColumn> = schema
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c))
        .collect();

    let mut col_meta = Vec::<ColMeta>::with_capacity(p);
    for name in &headers {
        if let Some(sc) = schema_byname.get(name.as_str()) {
            let level_map = if matches!(sc.kind, ColumnKindTag::Categorical) {
                Some(
                    sc.levels
                        .iter()
                        .enumerate()
                        .map(|(idx, v)| (v.as_str(), idx as f64))
                        .collect::<HashMap<_, _>>(),
                )
            } else {
                None
            };
            col_meta.push(ColMeta {
                kind: sc.kind,
                level_map,
                schema_col: (*sc).clone(),
            });
        } else {
            // Column not in schema — will be inferred below (fallback).
            col_meta.push(ColMeta {
                kind: ColumnKindTag::Continuous, // tentative
                level_map: None,
                schema_col: SchemaColumn {
                    name: name.clone(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                },
            });
        }
    }

    // Track which columns need inference (not in provided schema).
    let needs_inference: Vec<bool> = headers
        .iter()
        .map(|h| !schema_byname.contains_key(h.as_str()))
        .collect();

    // A complete supplied schema needs no discovery pass. Parse its rows once
    // in historical row-major error order into a growable row-major buffer;
    // `Array2::from_shape_vec` adopts that same allocation as the final matrix.
    // The two-pass path below remains only for projected columns absent from the
    // schema, whose kind genuinely has to be discovered before encoding.
    if needs_inference.iter().all(|needs| !needs) {
        let t_stream = std::time::Instant::now();
        let mut flat_values = Vec::<f64>::new();
        let mut total_rows = 0usize;
        let mut record = StringRecord::new();
        while rdr
            .read_record(&mut record)
            .map_err(|e| DataError::ParseError {
                reason: format!("failed reading row: {e}"),
            })?
        {
            if record.len() != all_headers.len() {
                return Err(DataError::SchemaMismatch {
                    reason: format!(
                        "row width mismatch at row {}: got {} fields, expected {}",
                        total_rows + 1,
                        record.len(),
                        all_headers.len()
                    ),
                });
            }
            total_rows += 1;
            for j in 0..p {
                let raw = record
                    .get(selected_indices[j])
                    .expect("record width was checked against the header row above")
                    .trim();
                flat_values.push(parse_cell_with_schema(
                    raw,
                    &col_meta[j],
                    total_rows,
                    &headers[j],
                    &unseen_policy,
                )?);
            }
        }
        if total_rows == 0 {
            return Err(DataError::EmptyInput {
                reason: "file has no rows".to_string(),
            });
        }
        let values = Array2::from_shape_vec((total_rows, p), flat_values).map_err(|error| {
            DataError::EncodingFailure {
                reason: format!("failed to assemble schema-guided delimited matrix: {error}"),
            }
        })?;
        let stream_ms = t_stream.elapsed().as_secs_f64() * 1000.0;
        if stream_ms > 100.0 {
            log::debug!(
                "[DATA-LOAD] delim_schema_direct | n_rows={} | n_cols={} | {:.1}ms",
                total_rows,
                p,
                stream_ms
            );
        }
        let column_kinds = col_meta.iter().map(|meta| meta.kind).collect();
        let schema_out = DataSchema {
            columns: col_meta.into_iter().map(|meta| meta.schema_col).collect(),
        };
        return Ok(EncodedDataset {
            headers,
            values,
            schema: schema_out,
            column_kinds,
        });
    }

    // Pass 1 validates schema-bound cells, discovers the kinds of schema-less
    // columns, and counts rows. No cell payload survives this pass.
    let mut inference = vec![DelimitedInferenceState::default(); p];
    let mut total_rows: usize = 0;
    let t_stream = std::time::Instant::now();
    let mut record = StringRecord::new();
    while rdr
        .read_record(&mut record)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed reading row: {e}"),
        })?
    {
        if record.len() != all_headers.len() {
            return Err(DataError::SchemaMismatch {
                reason: format!(
                    "row width mismatch at row {}: got {} fields, expected {}",
                    total_rows + 1,
                    record.len(),
                    all_headers.len()
                ),
            });
        }
        total_rows += 1;

        for j in 0..p {
            let raw = record
                    .get(selected_indices[j])
                    .expect("record width was checked against the header row above")
                    .trim();
            if needs_inference[j] {
                inference[j].observe(raw, total_rows, &headers[j])?;
            } else {
                parse_cell_with_schema(raw, &col_meta[j], total_rows, &headers[j], &unseen_policy)?;
            }
        }
    }

    let stream_ms = t_stream.elapsed().as_secs_f64() * 1000.0;
    if stream_ms > 100.0 {
        let n_inf = needs_inference.iter().filter(|x| **x).count();
        log::debug!(
            "[DATA-LOAD] delim_schema_stream | n_rows={} | n_cols={} | n_inf={} | {:.1}ms",
            total_rows,
            p,
            n_inf,
            stream_ms
        );
    }

    if total_rows == 0 {
        return Err(DataError::EmptyInput {
            reason: "file has no rows".to_string(),
        });
    }

    let t_finalize = std::time::Instant::now();
    for j in 0..p {
        if needs_inference[j] {
            let kind = inference[j].kind(false);
            col_meta[j].kind = kind;
            col_meta[j].schema_col.kind = kind;
        }
    }
    let finalize_ms = t_finalize.elapsed().as_secs_f64() * 1000.0;
    if finalize_ms > 100.0 {
        log::debug!(
            "[DATA-LOAD] delim_schema_finalize | n_cols={} | {:.1}ms",
            p,
            finalize_ms
        );
    }

    // Pass 2 parses directly into final storage. Only unique strings for newly
    // inferred categorical columns are retained until their in-place canonical
    // code remap.
    let t_assemble = std::time::Instant::now();
    let mut values = Array2::<f64>::zeros((total_rows, p));
    let mut inferred_encoders = (0..p)
        .map(|j| {
            (needs_inference[j] && matches!(col_meta[j].kind, ColumnKindTag::Categorical))
                .then(CategoricalEncoder::default)
        })
        .collect::<Vec<_>>();
    let mut encode_rdr = ReaderBuilder::new()
        .has_headers(true)
        .delimiter(delimiter)
        .from_path(path)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed to reopen '{}': {e}", path.display()),
        })?;
    encode_rdr.headers().map_err(|e| DataError::ParseError {
        reason: format!("failed to reread headers: {e}"),
    })?;
    let mut encoded_rows = 0usize;
    while encode_rdr
        .read_record(&mut record)
        .map_err(|e| DataError::ParseError {
            reason: format!("failed reading row: {e}"),
        })?
    {
        if record.len() != all_headers.len() {
            return Err(DataError::SchemaMismatch {
                reason: format!(
                    "row width mismatch at row {}: got {} fields, expected {}",
                    encoded_rows + 1,
                    record.len(),
                    all_headers.len()
                ),
            });
        }
        if encoded_rows >= total_rows {
            return Err(DataError::SchemaMismatch {
                reason: "data file changed while its schema was being discovered".to_string(),
            });
        }
        for j in 0..p {
            let raw = record
                    .get(selected_indices[j])
                    .expect("record width was checked against the header row above")
                    .trim();
            values[[encoded_rows, j]] = if !needs_inference[j] {
                parse_cell_with_schema(
                    raw,
                    &col_meta[j],
                    encoded_rows + 1,
                    &headers[j],
                    &unseen_policy,
                )?
            } else {
                match col_meta[j].kind {
                    ColumnKindTag::Continuous | ColumnKindTag::Binary => {
                        parse_inferred_numeric_cell(raw, encoded_rows + 1, &headers[j])?
                    }
                    ColumnKindTag::Categorical => {
                        if raw.is_empty() {
                            return Err(DataError::EmptyInput {
                                reason: format!(
                                    "empty field at row {}, column '{}'",
                                    encoded_rows + 1,
                                    &headers[j]
                                ),
                            });
                        }
                        let encoder = inferred_encoders[j]
                            .as_mut()
                            .expect("inferred categorical encoder");
                        encoder.encode(raw) as f64
                    }
                }
            };
        }
        encoded_rows += 1;
    }
    if encoded_rows != total_rows {
        return Err(DataError::SchemaMismatch {
            reason: "data file changed while its schema was being discovered".to_string(),
        });
    }
    for (j, encoder) in inferred_encoders.into_iter().enumerate() {
        if let Some(encoder) = encoder {
            col_meta[j].schema_col.levels =
                encoder.finish(values.column_mut(j), LevelOrder::Canonical);
        }
    }
    let assemble_ms = t_assemble.elapsed().as_secs_f64() * 1000.0;
    if assemble_ms > 100.0 {
        log::debug!(
            "[DATA-LOAD] delim_schema_assemble | n_rows={} | n_cols={} | {:.1}ms",
            total_rows,
            p,
            assemble_ms
        );
    }

    let column_kinds = col_meta.iter().map(|meta| meta.kind).collect();
    let schema_out = DataSchema {
        columns: col_meta.into_iter().map(|m| m.schema_col).collect(),
    };
    Ok(EncodedDataset {
        headers,
        values,
        schema: schema_out,
        column_kinds,
    })
}

fn parse_cell_with_schema(
    raw: &str,
    meta: &ColMeta<'_>,
    row: usize,
    col_name: &str,
    unseen_policy: &UnseenCategoryPolicy,
) -> Result<f64, DataError> {
    // This reader encodes a prediction file against a frozen training schema, and
    // only the columns the model reads (`load_datasetwith_schema_projected`). A
    // missing marker in a numeric schema column is the missing value (#2495), not
    // a parse failure and not a level, and the model cannot read a missing value.
    // Refuse it here with the text `project_encoded_to_schema` gives the same cell
    // in a typed table, so every front door names the row and the column instead
    // of handing NaN to the design.
    if matches!(meta.kind, ColumnKindTag::Continuous | ColumnKindTag::Binary)
        && is_missing_marker(raw)
    {
        return Err(DataError::non_finite_cell(col_name, row));
    }
    let val = match meta.kind {
        ColumnKindTag::Continuous => raw.parse::<f64>().map_err(|err| {
            DataError::SchemaMismatch {
                reason: format!(
                    "column '{}' is continuous in schema but row {} has non-numeric value '{}': {}",
                    col_name, row, raw, err
                ),
            }
        })?,
        ColumnKindTag::Binary => {
            let v = raw
                .parse::<f64>()
                .map_err(|err| DataError::SchemaMismatch {
                    reason: format!(
                        "column '{}' is binary in schema but row {} has non-numeric value '{}': {}",
                        col_name, row, raw, err
                    ),
                })?;
            if !is_binary_value(v) {
                return Err(DataError::SchemaMismatch {
                    reason: format!(
                        "column '{}' is binary in schema but row {} has value {}; expected 0 or 1",
                        col_name, row, v
                    ),
                });
            }
            v
        }
        ColumnKindTag::Categorical => {
            let map = meta
                .level_map
                .as_ref()
                .ok_or_else(|| DataError::EncodingFailure {
                    reason: "internal categorical schema map missing".to_string(),
                })?;
            match map.get(raw) {
                Some(v) => *v,
                None => unseen_policy
                    .unseen_code_for(col_name, meta.schema_col.levels.len())
                    .ok_or_else(|| {
                        DataError::unseen_level_cell(col_name, row, raw, &meta.schema_col.levels)
                    })?,
            }
        }
    };
    if !val.is_finite() {
        return Err(DataError::non_finite_cell(col_name, row));
    }
    Ok(val)
}

// Inner type used by load_delimited_with_schema; defined here to keep
// parse_cell_with_schema usable without forward-declaring inside the fn.
struct ColMeta<'a> {
    kind: ColumnKindTag,
    level_map: Option<HashMap<&'a str, f64>>,
    schema_col: SchemaColumn,
}

// ---------------------------------------------------------------------------
// Parquet — columnar, zero StringRecord, schema from metadata
// ---------------------------------------------------------------------------

/// True iff an Arrow column should be treated as a string/categorical column.
///
/// Dictionary encoding is a *storage* detail, not a semantic type: pyarrow
/// dictionary-encodes low-cardinality columns by default, including numeric
/// ones (integer factor levels, small enums stored as ints). A
/// `Dictionary(K, V)` column is categorical iff its *value* type `V` is a
/// string type; `Dictionary(_, Int*/UInt*/Float*/Bool)` is numeric. We recurse
/// through the value type so nested dictionaries resolve to their leaf type.
fn arrow_field_is_string(dt: &arrow::datatypes::DataType) -> bool {
    use arrow::datatypes::DataType;
    match dt {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
        DataType::Dictionary(_, value_type) => arrow_field_is_string(value_type),
        _ => false,
    }
}

fn write_arrow_numeric_values(
    values: impl IntoIterator<Item = Option<f64>>,
    mut output: ArrayViewMut1<'_, f64>,
    categorical_encoder: Option<&mut CategoricalEncoder>,
    all_binary: &mut bool,
    saw_numeric: &mut bool,
) {
    match categorical_encoder {
        Some(encoder) => {
            for (batch_row, value) in values.into_iter().enumerate() {
                output[batch_row] = match value.filter(|value| value.is_finite()) {
                    Some(value) => encoder.encode(&value.to_string()) as f64,
                    None => f64::NAN,
                };
            }
        }
        None => {
            for (batch_row, value) in values.into_iter().enumerate() {
                // A null is missing (NaN); a non-finite value is kept as is, so
                // the fit boundary names `inf` exactly as the CSV and NumPy
                // ingestion paths do.
                let Some(value) = value else {
                    output[batch_row] = f64::NAN;
                    continue;
                };
                if !value.is_finite() {
                    output[batch_row] = value;
                    continue;
                }
                *saw_numeric = true;
                if !is_binary_value(value) {
                    *all_binary = false;
                }
                output[batch_row] = value;
            }
        }
    }
}

fn arrow_dictionary_string_value_at<'a, K>(
    col: &'a dyn arrow::array::Array,
    index: usize,
    logical_row: usize,
    header: &str,
) -> Result<Option<&'a str>, DataError>
where
    K: arrow::datatypes::ArrowDictionaryKeyType,
{
    use arrow::array::DictionaryArray;

    let dictionary = col
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .ok_or_else(|| DataError::EncodingFailure {
            reason: format!(
                "Arrow dictionary column '{}' did not match its declared key type",
                header
            ),
        })?;
    let Some(value_index) = dictionary.key(index) else {
        return Ok(None);
    };
    if value_index >= dictionary.values().len() {
        return Err(DataError::EncodingFailure {
            reason: format!(
                "Arrow dictionary column '{}' has out-of-range key {} at row {}",
                header, value_index, logical_row
            ),
        });
    }
    arrow_string_value_at(
        dictionary.values().as_ref(),
        value_index,
        logical_row,
        header,
    )
}

/// Resolve a string or (possibly nested) dictionary-string value without
/// materializing a row-sized decoded string array.
fn arrow_string_value_at<'a>(
    col: &'a dyn arrow::array::Array,
    index: usize,
    logical_row: usize,
    header: &str,
) -> Result<Option<&'a str>, DataError> {
    use arrow::array::{LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::{
        DataType, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type,
        UInt64Type,
    };

    if index >= col.len() {
        return Err(DataError::EncodingFailure {
            reason: format!(
                "Arrow string column '{}' has out-of-range index {} at row {}",
                header, index, logical_row
            ),
        });
    }
    if col.is_null(index) {
        return Ok(None);
    }

    match col.data_type() {
        DataType::Utf8 => col
            .as_any()
            .downcast_ref::<StringArray>()
            .map(|array| Some(array.value(index)))
            .ok_or_else(|| DataError::EncodingFailure {
                reason: format!("Arrow column '{}' could not be read as Utf8", header),
            }),
        DataType::LargeUtf8 => col
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .map(|array| Some(array.value(index)))
            .ok_or_else(|| DataError::EncodingFailure {
                reason: format!("Arrow column '{}' could not be read as LargeUtf8", header),
            }),
        DataType::Utf8View => col
            .as_any()
            .downcast_ref::<StringViewArray>()
            .map(|array| Some(array.value(index)))
            .ok_or_else(|| DataError::EncodingFailure {
                reason: format!("Arrow column '{}' could not be read as Utf8View", header),
            }),
        DataType::Dictionary(key_type, _) => match key_type.as_ref() {
            DataType::Int8 => {
                arrow_dictionary_string_value_at::<Int8Type>(col, index, logical_row, header)
            }
            DataType::Int16 => {
                arrow_dictionary_string_value_at::<Int16Type>(col, index, logical_row, header)
            }
            DataType::Int32 => {
                arrow_dictionary_string_value_at::<Int32Type>(col, index, logical_row, header)
            }
            DataType::Int64 => {
                arrow_dictionary_string_value_at::<Int64Type>(col, index, logical_row, header)
            }
            DataType::UInt8 => {
                arrow_dictionary_string_value_at::<UInt8Type>(col, index, logical_row, header)
            }
            DataType::UInt16 => {
                arrow_dictionary_string_value_at::<UInt16Type>(col, index, logical_row, header)
            }
            DataType::UInt32 => {
                arrow_dictionary_string_value_at::<UInt32Type>(col, index, logical_row, header)
            }
            DataType::UInt64 => {
                arrow_dictionary_string_value_at::<UInt64Type>(col, index, logical_row, header)
            }
            other => Err(DataError::InvalidValue {
                reason: format!(
                    "unsupported Arrow dictionary key type {:?} for column '{}'",
                    other, header
                ),
            }),
        },
        other => Err(DataError::InvalidValue {
            reason: format!(
                "unsupported Arrow string column type {:?} for column '{}'",
                other, header
            ),
        }),
    }
}

/// Decode one Arrow column directly into its final matrix column.
///
/// The Arrow record batch remains the bounded input buffer. No Rust
/// `Vec<f64>` or per-cell `Vec<String>` is materialized beside it: primitive
/// values are converted into the strided ndarray view, and categorical labels
/// are interned immediately into their single-owner encoder.
fn decode_arrow_batch_column_into(
    col: &dyn arrow::array::Array,
    base_row: usize,
    header: &str,
    is_string_col: bool,
    mut output: ArrayViewMut1<'_, f64>,
    mut categorical_encoder: Option<&mut CategoricalEncoder>,
    all_binary: &mut bool,
    saw_numeric: &mut bool,
) -> Result<(), DataError> {
    use arrow::array::{
        Array as _, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
        Int64Array, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    };
    use arrow::datatypes::DataType;

    let n_rows = output.len();
    if col.len() != n_rows {
        return Err(DataError::SchemaMismatch {
            reason: format!(
                "Arrow column '{}' has {} rows, but its record batch has {}",
                header,
                col.len(),
                n_rows
            ),
        });
    }
    if is_string_col {
        let encoder =
            categorical_encoder
                .as_deref_mut()
                .ok_or_else(|| DataError::EncodingFailure {
                    reason: format!("categorical Arrow encoder missing for column '{header}'"),
                })?;
        for batch_row in 0..n_rows {
            let logical_row = base_row + batch_row + 1;
            output[batch_row] = match arrow_string_value_at(col, batch_row, logical_row, header)? {
                // The ordinary-table boundary turns an empty categorical
                // cell into `None` before encoding. Arrow carries the same
                // absence as an empty Utf8 value, so preserve it as NaN too:
                // generic ingestion still cannot know whether the model will
                // consume this column. Treating `""` as a factor level here
                // made otherwise-identical Arrow and mapping inputs disagree.
                Some("") | None => f64::NAN,
                // Labels are trimmed and a whitespace-only label is refused,
                // exactly as `encode_optional_categorical_column` does.
                Some(label) => match label.trim() {
                    "" => {
                        return Err(DataError::EmptyInput {
                            reason: format!("empty field at row {logical_row}, column '{header}'"),
                        });
                    }
                    label => encoder.encode(label) as f64,
                },
            };
        }
        return Ok(());
    }

    // Numeric-valued dictionary columns (pyarrow dictionary-encodes
    // low-cardinality numeric columns by default) are not directly a
    // primitive array. Decode them to their concrete value type so the normal
    // numeric arms below apply. `arrow_field_is_string` has already routed
    // string-valued dictionaries through the categorical branch above, so any
    // dictionary reaching here has a numeric value type.
    let decoded_col;
    let col: &dyn arrow::array::Array = if let DataType::Dictionary(_, value_type) = col.data_type()
    {
        decoded_col = arrow::compute::cast(col, value_type).map_err(|e| DataError::ParseError {
            reason: format!(
                "failed to decode dictionary-encoded numeric column '{}': {e}",
                header
            ),
        })?;
        decoded_col.as_ref()
    } else {
        col
    };
    macro_rules! write_primitive {
        ($array_type:ty, $convert:expr) => {{
            let array = col
                .as_any()
                .downcast_ref::<$array_type>()
                .expect("array type is the one this `col.data_type()` arm matched");
            write_arrow_numeric_values(
                (0..n_rows).map(|index| {
                    (!array.is_null(index)).then(|| $convert(array.value(index)))
                }),
                output,
                categorical_encoder.as_deref_mut(),
                all_binary,
                saw_numeric,
            );
            Ok(())
        }};
    }

    match col.data_type() {
        DataType::Float64 => write_primitive!(Float64Array, |value: f64| value),
        DataType::Float32 => write_primitive!(Float32Array, |value: f32| value as f64),
        DataType::Int64 => write_primitive!(Int64Array, |value: i64| value as f64),
        DataType::Int32 => write_primitive!(Int32Array, |value: i32| value as f64),
        DataType::Int16 => write_primitive!(Int16Array, |value: i16| value as f64),
        DataType::Int8 => write_primitive!(Int8Array, |value: i8| value as f64),
        DataType::UInt64 => write_primitive!(UInt64Array, |value: u64| value as f64),
        DataType::UInt32 => write_primitive!(UInt32Array, |value: u32| value as f64),
        DataType::UInt16 => write_primitive!(UInt16Array, |value: u16| value as f64),
        DataType::UInt8 => write_primitive!(UInt8Array, |value: u8| value as f64),
        DataType::Boolean => {
            let arr = col
                .as_any()
                .downcast_ref::<BooleanArray>()
                .expect("array type is BooleanArray in the DataType::Boolean arm");
            write_arrow_numeric_values(
                (0..n_rows).map(|index| {
                    (!arr.is_null(index)).then(|| if arr.value(index) { 1.0 } else { 0.0 })
                }),
                output,
                categorical_encoder.as_deref_mut(),
                all_binary,
                saw_numeric,
            );
            Ok(())
        }
        other => Err(DataError::InvalidValue {
            reason: format!(
                "unsupported Arrow column type {:?} for column '{}'",
                other, header
            ),
        }),
    }
}

/// Infer and encode an Arrow record-batch stream into gam's native dataset.
///
/// `headers` supplies the already-normalized public column names in record-
/// batch column order. The Arrow schema supplies only physical types: integer,
/// unsigned integer, floating-point, and boolean columns remain numeric, while
/// `Utf8`, `LargeUtf8`, `Utf8View` (Polars' string layout), and string-valued
/// dictionaries become categorical.
/// Categorical labels are interned as batches stream and canonicalized with the
/// same natural ordering as the other inferred ingestion paths.
///
/// The final row-major `N x P` `f64` allocation is grown in place and then
/// moved into [`EncodedDataset::values`] without a second dense allocation.
/// Apart from Arrow's current input batch, only one owned string per distinct
/// categorical level is retained; no row-major string table is materialized.
pub fn encode_arrow_record_batch_reader_with_inferred_schema(
    reader: &mut dyn arrow::record_batch::RecordBatchReader,
    headers: Vec<String>,
) -> Result<EncodedDataset, DataError> {
    if headers.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "Arrow table must have at least one header column".to_string(),
        });
    }

    let mut seen_headers = HashSet::<&str>::with_capacity(headers.len());
    for (column, header) in headers.iter().enumerate() {
        if header.trim().is_empty() {
            return Err(DataError::EmptyInput {
                reason: format!("Arrow header at column {} cannot be empty", column + 1),
            });
        }
        if !seen_headers.insert(header.as_str()) {
            return Err(DataError::SchemaMismatch {
                reason: format!("duplicate Arrow header '{}'", header),
            });
        }
    }

    let arrow_schema = reader.schema();
    let p = headers.len();
    if arrow_schema.fields().len() != p {
        return Err(DataError::SchemaMismatch {
            reason: format!(
                "Arrow schema has {} columns, but {} normalized headers were supplied",
                arrow_schema.fields().len(),
                p
            ),
        });
    }

    let is_string_col = arrow_schema
        .fields()
        .iter()
        .map(|field| arrow_field_is_string(field.data_type()))
        .collect::<Vec<_>>();
    let mut all_binary = vec![true; p];
    let mut saw_numeric = vec![false; p];
    let mut categorical_encoders = is_string_col
        .iter()
        .map(|&is_string| is_string.then(CategoricalEncoder::default))
        .collect::<Vec<_>>();
    let mut encoded_values = Vec::<f64>::new();
    let mut rows_seen = 0usize;

    for batch_result in reader {
        let batch = batch_result.map_err(|error| DataError::ParseError {
            reason: format!("failed to read Arrow record batch: {error}"),
        })?;
        if batch.num_columns() != p {
            return Err(DataError::SchemaMismatch {
                reason: format!(
                    "Arrow record batch has {} columns, but {} normalized headers were supplied",
                    batch.num_columns(),
                    p
                ),
            });
        }
        for j in 0..p {
            let expected = arrow_schema.field(j).data_type();
            let actual = batch.column(j).data_type();
            if actual != expected {
                return Err(DataError::SchemaMismatch {
                    reason: format!(
                        "Arrow column '{}' changed type between schema and batch: expected {:?}, got {:?}",
                        headers[j], expected, actual
                    ),
                });
            }
        }

        let n_rows = batch.num_rows();
        let batch_values = n_rows
            .checked_mul(p)
            .ok_or_else(|| DataError::EncodingFailure {
                reason: "Arrow batch dimensions do not fit in memory address space".to_string(),
            })?;
        let next_len = encoded_values
            .len()
            .checked_add(batch_values)
            .ok_or_else(|| DataError::EncodingFailure {
                reason: "Arrow dataset dimensions do not fit in memory address space".to_string(),
            })?;
        encoded_values
            .try_reserve(batch_values)
            .map_err(|error| DataError::EncodingFailure {
                reason: format!("failed to reserve Arrow dataset storage: {error}"),
            })?;
        let batch_offset = encoded_values.len();
        encoded_values.resize(next_len, 0.0);
        let mut batch_output = ndarray::ArrayViewMut2::from_shape(
            (n_rows, p),
            &mut encoded_values[batch_offset..next_len],
        )
        .map_err(|error| DataError::EncodingFailure {
            reason: format!("failed to shape Arrow batch output: {error}"),
        })?;

        let decoded_columns = gam_runtime::parallel::install(|| {
            batch_output
                .axis_iter_mut(Axis(1))
                .into_par_iter()
                .zip(categorical_encoders.par_iter_mut())
                .zip(all_binary.par_iter_mut())
                .zip(saw_numeric.par_iter_mut())
                .enumerate()
                .map(|(j, (((output, encoder), column_all_binary), column_saw_numeric))| {
                    decode_arrow_batch_column_into(
                        batch.column(j).as_ref(),
                        rows_seen,
                        &headers[j],
                        is_string_col[j],
                        output,
                        encoder.as_mut(),
                        column_all_binary,
                        column_saw_numeric,
                    )
                })
                .collect::<Vec<_>>()
        });
        for decoded in decoded_columns {
            decoded?;
        }
        rows_seen = rows_seen
            .checked_add(n_rows)
            .ok_or_else(|| DataError::EncodingFailure {
                reason: "Arrow row count does not fit in memory address space".to_string(),
            })?;
    }

    if rows_seen == 0 {
        return Err(DataError::EmptyInput {
            reason: "Arrow table data cannot be empty".to_string(),
        });
    }

    let mut values = Array2::from_shape_vec((rows_seen, p), encoded_values).map_err(|error| {
        DataError::EncodingFailure {
            reason: format!("failed to shape encoded Arrow dataset: {error}"),
        }
    })?;
    let mut levels = vec![Vec::<String>::new(); p];
    for (j, encoder) in categorical_encoders.into_iter().enumerate() {
        if let Some(encoder) = encoder {
            levels[j] = encoder.finish(values.column_mut(j), LevelOrder::Canonical);
        }
    }

    let mut schema_columns = Vec::<SchemaColumn>::with_capacity(p);
    let mut column_kinds = Vec::<ColumnKindTag>::with_capacity(p);
    for (j, name) in headers.iter().enumerate() {
        let kind = if is_string_col[j] {
            ColumnKindTag::Categorical
        } else if all_binary[j] && saw_numeric[j] {
            ColumnKindTag::Binary
        } else {
            ColumnKindTag::Continuous
        };
        column_kinds.push(kind);
        schema_columns.push(SchemaColumn {
            name: name.clone(),
            kind,
            levels: std::mem::take(&mut levels[j]),
        });
    }

    Ok(EncodedDataset {
        headers,
        values,
        schema: DataSchema {
            columns: schema_columns,
        },
        column_kinds,
    })
}

fn load_parquet_inferred(
    path: &Path,
    requested_columns: &[String],
    categorical_roles: &HashSet<&str>,
) -> Result<EncodedDataset, DataError> {
    use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
    use rayon::prelude::*;
    use std::fs::File;

    let t_open = std::time::Instant::now();
    let file = File::open(path).map_err(|e| DataError::ParseError {
        reason: format!("failed to open parquet '{}': {e}", path.display()),
    })?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| DataError::ParseError {
            reason: format!("failed to read parquet metadata '{}': {e}", path.display()),
        })?;

    let full_schema = builder.schema().clone();
    let all_headers: Vec<String> = full_schema
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    if all_headers.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "parquet file has no columns".to_string(),
        });
    }
    let selected_indices = resolve_requested_columns(&all_headers, requested_columns)?;
    let headers = projected_headers(&all_headers, &selected_indices);
    let selected_fields = selected_indices
        .iter()
        .map(|&idx| full_schema.fields()[idx].clone())
        .collect::<Vec<_>>();
    let total_rows =
        usize::try_from(builder.metadata().file_metadata().num_rows()).map_err(|_| {
            DataError::ParseError {
                reason: "parquet row count does not fit in memory address space".to_string(),
            }
        })?;
    if total_rows == 0 {
        return Err(DataError::EmptyInput {
            reason: "parquet file has no rows".to_string(),
        });
    }
    let projection =
        ProjectionMask::roots(builder.parquet_schema(), selected_indices.iter().copied());
    let reader =
        builder
            .with_projection(projection)
            .build()
            .map_err(|e| DataError::ParseError {
                reason: format!("failed to build parquet reader: {e}"),
            })?;
    let p = headers.len();
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    if open_ms > 100.0 {
        log::debug!(
            "[DATA-LOAD] parquet_open+meta | n_headers={} | n_proj={} | {:.1}ms",
            all_headers.len(),
            p,
            open_ms
        );
    }

    let t_batches = std::time::Instant::now();
    let is_string_col = selected_fields
        .iter()
        .map(|field| arrow_field_is_string(field.data_type()))
        .collect::<Vec<_>>();
    let forced_numeric_categorical = headers
        .iter()
        .enumerate()
        .map(|(j, header)| !is_string_col[j] && categorical_roles.contains(header.as_str()))
        .collect::<Vec<_>>();
    let mut values = Array2::<f64>::zeros((total_rows, p));
    let mut all_binary = vec![true; p];
    let mut saw_numeric = vec![false; p];
    let mut categorical_encoders = (0..p)
        .map(|j| {
            (is_string_col[j] || forced_numeric_categorical[j]).then(CategoricalEncoder::default)
        })
        .collect::<Vec<_>>();
    let mut rows_seen = 0usize;
    for batch_result in reader {
        let batch = batch_result.map_err(|e| DataError::ParseError {
            reason: format!("failed to read parquet record batch: {e}"),
        })?;
        let n_rows = batch.num_rows();
        if rows_seen.saturating_add(n_rows) > total_rows {
            return Err(DataError::SchemaMismatch {
                reason: "parquet row count changed while reading record batches".to_string(),
            });
        }

        let decoded_columns = gam_runtime::parallel::install(|| {
            values
                .slice_mut(s![rows_seen..rows_seen + n_rows, ..])
                .axis_iter_mut(Axis(1))
                .into_par_iter()
                .zip(categorical_encoders.par_iter_mut())
                .zip(all_binary.par_iter_mut())
                .zip(saw_numeric.par_iter_mut())
                .enumerate()
                .map(|(j, (((output, encoder), column_all_binary), column_saw_numeric))| {
                    decode_arrow_batch_column_into(
                        batch.column(j).as_ref(),
                        rows_seen,
                        &headers[j],
                        is_string_col[j],
                        output,
                        encoder.as_mut(),
                        column_all_binary,
                        column_saw_numeric,
                    )
                })
                .collect::<Vec<_>>()
        });

        // Rayon preserves indexed collection order, so checking the compact
        // per-column result vector from left to right retains the loader's
        // historical lowest-column error precedence without retaining decoded
        // cell payloads.
        for decoded in decoded_columns {
            decoded?;
        }
        rows_seen += n_rows;
    }

    if rows_seen != total_rows {
        return Err(DataError::SchemaMismatch {
            reason: format!(
                "parquet metadata reports {total_rows} rows but record batches yielded {rows_seen}"
            ),
        });
    }
    let batches_ms = t_batches.elapsed().as_secs_f64() * 1000.0;
    if batches_ms > 100.0 {
        log::debug!(
            "[DATA-LOAD] parquet_batches_decode | n_rows={} | n_cols={} | {:.1}ms",
            total_rows,
            p,
            batches_ms
        );
    }
    let t_schema = std::time::Instant::now();
    // Numeric factor roles use canonical sorted label order, matching the CSV
    // factor-by-construction path. String parquet columns retain their existing
    // encounter-order contract. Finalization consumes each label map, moving its
    // sole String allocation into the schema and remapping codes in place only
    // for the canonical case.
    let mut levels = vec![Vec::<String>::new(); p];
    for (j, encoder) in categorical_encoders.into_iter().enumerate() {
        if let Some(encoder) = encoder {
            let order = if forced_numeric_categorical[j] {
                LevelOrder::Canonical
            } else {
                LevelOrder::Encounter
            };
            levels[j] = encoder.finish(values.column_mut(j), order);
        }
    }
    let mut schema_cols = Vec::<SchemaColumn>::with_capacity(p);
    let mut column_kinds = Vec::<ColumnKindTag>::with_capacity(p);
    for j in 0..p {
        let kind = if is_string_col[j] || forced_numeric_categorical[j] {
            ColumnKindTag::Categorical
        } else if all_binary[j] && saw_numeric[j] {
            ColumnKindTag::Binary
        } else {
            ColumnKindTag::Continuous
        };
        column_kinds.push(kind);
        schema_cols.push(SchemaColumn {
            name: headers[j].clone(),
            kind,
            levels: std::mem::take(&mut levels[j]),
        });
    }
    let schema_ms = t_schema.elapsed().as_secs_f64() * 1000.0;
    if schema_ms > 100.0 {
        let n_cat = column_kinds
            .iter()
            .filter(|k| matches!(k, ColumnKindTag::Categorical))
            .count();
        log::debug!(
            "[DATA-LOAD] parquet_finalize_schema | n_cols={} | n_cat={} | {:.1}ms",
            p,
            n_cat,
            schema_ms
        );
    }

    Ok(EncodedDataset {
        headers,
        values,
        schema: DataSchema {
            columns: schema_cols,
        },
        column_kinds,
    })
}

fn load_parquet_with_schema(
    path: &Path,
    schema: &DataSchema,
    unseen_policy: UnseenCategoryPolicy,
    requested_columns: &[String],
) -> Result<EncodedDataset, DataError> {
    // No formula roles are threaded here: the saved schema already records each
    // column's categorical kind, and the projection pins kinds to it.
    let inferred = load_parquet_inferred(path, requested_columns, &HashSet::new())?;
    project_encoded_to_schema(inferred, schema, &unseen_policy)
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
    let schema_byname: HashMap<&str, &SchemaColumn> = schema
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c))
        .collect();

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
                let schema_level_map: HashMap<&str, f64> = sc
                    .levels
                    .iter()
                    .enumerate()
                    .map(|(idx, v)| (v.as_str(), idx as f64))
                    .collect();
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

pub fn encode_recordswith_inferred_schema(
    headers: Vec<String>,
    records: Vec<StringRecord>,
) -> Result<EncodedDataset, String> {
    if records.is_empty() {
        return Err(DataError::EmptyInput {
            reason: "table data cannot be empty".to_string(),
        }
        .into());
    }
    // Schema inference is column-independent: each column scans only its own
    // field across all rows. With wide frames (e.g. biobank: 22 cols × 194k
    // rows) the serial outer loop dominated ingest time, so fan the per-column
    // inference passes out over rayon. Order is preserved because `map` over an
    // indexed parallel iterator collects back in column order.
    let schema_cols = gam_runtime::parallel::install(|| {
        headers
            .par_iter()
            .enumerate()
            .map(|(j, name)| infer_schema_column(name, &records, j).map_err(String::from))
            .collect::<Result<Vec<SchemaColumn>, String>>()
    })?;
    let schema = DataSchema {
        columns: schema_cols,
    };
    encode_recordswith_schema(headers, records, &schema, UnseenCategoryPolicy::Error)
}

pub fn encode_recordswith_schema(
    headers: Vec<String>,
    records: Vec<StringRecord>,
    schema: &DataSchema,
    unseen_policy: UnseenCategoryPolicy,
) -> Result<EncodedDataset, String> {
    let n = records.len();
    if n == 0 {
        return Err(DataError::EmptyInput {
            reason: "table data cannot be empty".to_string(),
        }
        .into());
    }
    let p = headers.len();
    if p == 0 {
        return Err(DataError::EmptyInput {
            reason: "table data must have at least one header column".to_string(),
        }
        .into());
    }
    // Validate the row-width invariant up front. Without this check, records
    // wider than `headers` would be silently truncated (only the first
    // `headers.len()` fields per record would be encoded) and records
    // narrower than `headers` would only fail late when a per-column
    // `rec.get(j)` lookup returned `None`. Reject both cases explicitly so
    // callers cannot accidentally drop data via header/record shape skew.
    for (i, rec) in records.iter().enumerate() {
        if rec.len() != p {
            return Err(DataError::SchemaMismatch {
                reason: format!(
                    "row width mismatch at row {}: got {} fields, expected {} (one per header)",
                    i + 1,
                    rec.len(),
                    p
                ),
            }
            .into());
        }
    }
    let schema_byname: HashMap<&str, &SchemaColumn> = schema
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c))
        .collect();

    // Each column is encoded independently from the same row-major records, so
    // fan the per-column passes out over rayon (columns, not rows, so threads
    // never contend on a shared output cell). Each task returns its dense
    // `(kind, Vec<f64>)`; we then assemble the row-major `Array2` from the
    // collected columns. For wide frames this is the dominant ingest cost.
    let encoded_columns = gam_runtime::parallel::install(|| {
        headers
            .par_iter()
            .enumerate()
            .map(|(j, name)| {
                let inferred_for_extra;
                let col_schema = if let Some(s) = schema_byname.get(name.as_str()) {
                    *s
                } else {
                    inferred_for_extra =
                        infer_schema_column(name, &records, j).map_err(String::from)?;
                    &inferred_for_extra
                };
                let column = encode_one_column(name, &records, j, col_schema, &unseen_policy)?;
                Ok::<(ColumnKindTag, Vec<f64>), String>((col_schema.kind, column))
            })
            .collect::<Result<Vec<(ColumnKindTag, Vec<f64>)>, String>>()
    })?;

    let mut column_kinds = Vec::<ColumnKindTag>::with_capacity(p);
    let mut values = Array2::<f64>::zeros((n, p));
    for (j, (kind, column)) in encoded_columns.into_iter().enumerate() {
        column_kinds.push(kind);
        values
            .column_mut(j)
            .assign(&ndarray::ArrayView1::from(&column));
    }

    Ok(EncodedDataset {
        headers,
        values,
        schema: schema.clone(),
        column_kinds,
    })
}

/// Encode a single column `j` of `records` to its dense `f64` representation
/// under `col_schema`. Continuous/binary values are parsed; categorical values
/// are mapped to their level index (or the unseen code under `unseen_policy`).
/// This is the per-column work unit fanned out across columns in
/// [`encode_recordswith_schema`]; it scans only field `j` of each record so
/// distinct columns never touch shared state.
fn encode_one_column(
    name: &str,
    records: &[StringRecord],
    j: usize,
    col_schema: &SchemaColumn,
    unseen_policy: &UnseenCategoryPolicy,
) -> Result<Vec<f64>, String> {
    let level_map = if matches!(col_schema.kind, ColumnKindTag::Categorical) {
        Some(
            col_schema
                .levels
                .iter()
                .enumerate()
                .map(|(idx, v)| (v.as_str(), idx as f64))
                .collect::<HashMap<_, _>>(),
        )
    } else {
        None
    };

    let mut column = Vec::<f64>::with_capacity(records.len());
    for (i, rec) in records.iter().enumerate() {
        let raw = rec
            .get(j)
            .ok_or_else(|| {
                String::from(DataError::SchemaMismatch {
                    reason: format!("missing field at row {}, col {}", i + 1, j + 1),
                })
            })?
            .trim();
        if raw.is_empty() {
            return Err(DataError::EmptyInput {
                reason: format!("empty field at row {}, column '{}'", i + 1, name),
            }
            .into());
        }
        let val = match col_schema.kind {
            // The missing marker is the missing value, not a parse failure (#2495).
            ColumnKindTag::Continuous if is_missing_marker(raw) => f64::NAN,
            ColumnKindTag::Continuous => raw.parse::<f64>().map_err(|err| {
                String::from(DataError::SchemaMismatch {
                    reason: format!(
                        "column '{}' is continuous in schema but row {} has non-numeric value '{}': {}",
                        name,
                        i + 1,
                        raw,
                        err
                    ),
                })
            })?,
            ColumnKindTag::Binary if is_missing_marker(raw) => f64::NAN,
            ColumnKindTag::Binary => {
                let v = raw.parse::<f64>().map_err(|err| {
                    String::from(DataError::SchemaMismatch {
                        reason: format!(
                            "column '{}' is binary in schema but row {} has non-numeric value '{}': {}",
                            name,
                            i + 1,
                            raw,
                            err
                        ),
                    })
                })?;
                if !is_binary_value(v) {
                    return Err(DataError::SchemaMismatch {
                        reason: format!(
                            "column '{}' is binary in schema but row {} has value {}; expected 0 or 1",
                            name,
                            i + 1,
                            v
                        ),
                    }
                    .into());
                }
                v
            }
            ColumnKindTag::Categorical => {
                let map = level_map.as_ref().ok_or_else(|| {
                    String::from(DataError::EncodingFailure {
                        reason: "internal categorical schema map missing".to_string(),
                    })
                })?;
                match map.get(raw) {
                    Some(v) => *v,
                    None => unseen_policy
                        .unseen_code_for(name, col_schema.levels.len())
                        .ok_or_else(|| {
                            String::from(DataError::unseen_level_cell(
                                name,
                                i + 1,
                                raw,
                                &col_schema.levels,
                            ))
                        })?,
                }
            }
        };
        // NaN here is the encoded missing marker (#2495), not a bad value.
        if !val.is_finite() && !is_missing_marker(raw) {
            return Err(DataError::non_finite_cell(name, i + 1).into());
        }
        column.push(val);
    }
    Ok(column)
}

fn infer_schema_column(
    name: &str,
    records: &[StringRecord],
    col_idx: usize,
) -> Result<SchemaColumn, DataError> {
    let mut all_numeric = true;
    let mut all_binary = true;
    let mut saw_numeric = false;
    let mut levels = Vec::<String>::new();
    let mut level_index = HashMap::<String, usize>::new();
    // Cells that are missing markers, held aside during the scan. Whether they
    // are levels or missing values is a property of the COLUMN, not the cell,
    // and is only decidable once every cell has been seen — see below.
    let mut missing_markers = Vec::<String>::new();
    for (i, rec) in records.iter().enumerate() {
        let raw = rec
            .get(col_idx)
            .ok_or_else(|| DataError::SchemaMismatch {
                reason: format!("missing field at row {}, col {}", i + 1, col_idx + 1),
            })?
            .trim();
        if raw.is_empty() {
            return Err(DataError::EmptyInput {
                reason: format!("empty field at row {}, column '{}'", i + 1, name),
            });
        }
        if is_missing_marker(raw) {
            missing_markers.push(raw.to_string());
            continue;
        }
        if let Ok(v) = raw.parse::<f64>() {
            saw_numeric = true;
            if !v.is_finite() {
                return Err(DataError::non_finite_cell(name, i + 1));
            }
            if !is_binary_value(v) {
                all_binary = false;
            }
        } else {
            all_numeric = false;
            all_binary = false;
            level_index.entry(raw.to_string()).or_insert_with(|| {
                let idx = levels.len();
                levels.push(raw.to_string());
                idx
            });
        }
    }
    // #2495: a column whose present cells are all numeric is a NUMERIC column
    // with missing values. It must never be re-typed categorical just because
    // some cells are absent — that turned every distinct measurement into a
    // factor level and handed the level INDEX back as the value.
    //
    // When the column is genuinely categorical (it has non-numeric cells that
    // are not missing markers) the markers stay levels, exactly as before. That
    // is deliberate: `NA` is a real category label in the wild (it is Namibia's
    // ISO code), and only the numeric case is unambiguous enough to reinterpret.
    // `saw_numeric` guards the all-missing column: with no present cell at all
    // there is no evidence it is numeric, so it stays categorical (one degenerate
    // level) rather than silently becoming an all-NaN Binary column.
    let numeric_column = all_numeric && saw_numeric;
    if !numeric_column {
        for marker in missing_markers {
            level_index.entry(marker.clone()).or_insert_with(|| {
                let idx = levels.len();
                levels.push(marker);
                idx
            });
        }
    }
    let kind = if numeric_column {
        if all_binary {
            ColumnKindTag::Binary
        } else {
            ColumnKindTag::Continuous
        }
    } else {
        ColumnKindTag::Categorical
    };
    // Canonical natural-sorted level order, so the inferred schema does not depend
    // on row order (#1319).
    if matches!(kind, ColumnKindTag::Categorical) {
        sort_levels_canonical(&mut levels);
    }
    Ok(SchemaColumn {
        name: name.to_string(),
        kind,
        levels: if matches!(kind, ColumnKindTag::Categorical) {
            levels
        } else {
            Vec::new()
        },
    })
}

#[cfg(test)]
mod missing_value_inference_tests {
    use super::*;

    fn rows(cells: &[&[&str]]) -> Vec<StringRecord> {
        cells
            .iter()
            .map(|r| StringRecord::from(r.to_vec()))
            .collect()
    }

    #[test]
    fn dtype_categorical_missing_cell_is_not_promoted_to_a_level() {
        let column = [Some("g10"), None, Some("g2"), Some("g10")];
        let (schema, values) = encode_optional_categorical_column("group", &column)
            .expect("encode typed categorical values with a missing cell");

        assert_eq!(schema.kind, ColumnKindTag::Categorical);
        assert_eq!(schema.levels, vec!["g2", "g10"]);
        assert_eq!(values[0], 1.0);
        assert!(values[1].is_nan());
        assert_eq!(values[2], 0.0);
        assert_eq!(values[3], 1.0);
    }

    /// The #2495 defect, pinned. `parker` in `bench/datasets/wine.csv` is 29
    /// Parker scores spanning 65.0–94.4 plus 18 `NA`s. Before the fix the single
    /// non-parsing token re-typed the whole column CATEGORICAL, every distinct
    /// score became a factor level, and `encode(raw) as f64` handed back the
    /// level INDEX — so a 65–94 measurement arrived downstream as 0…29 and
    /// `is_finite()` stopped being an NA test.
    #[test]
    fn a_numeric_column_containing_na_can_never_infer_categorical() {
        let ds = encode_recordswith_inferred_schema(
            vec!["parker".to_string()],
            rows(&[&["94.4"], &["NA"], &["65.0"], &["88.0"], &["NA"]]),
        )
        .expect("encode a numeric column carrying NA");

        assert_eq!(
            ds.schema.columns[0].kind,
            ColumnKindTag::Continuous,
            "a column whose present cells are all numeric is numeric-with-missing, \
             never a factor over its own measurements"
        );
        assert!(
            ds.schema.columns[0].levels.is_empty(),
            "measurements must not be recorded as factor levels"
        );

        // The values survive as themselves, and the missing cells are NaN — the
        // representation callers already assume when they filter on is_finite().
        let col: Vec<f64> = ds.values.column(0).to_vec();
        assert_eq!(col[0], 94.4);
        assert_eq!(col[2], 65.0);
        assert_eq!(col[3], 88.0);
        assert!(col[1].is_nan() && col[4].is_nan(), "NA must encode as NaN");
        assert_eq!(
            col.iter().filter(|v| v.is_finite()).count(),
            3,
            "is_finite() must count exactly the present cells"
        );
    }

    /// The other half, and the reason the rule is about the COLUMN and not the
    /// cell: `NA` is a real category label in the wild (Namibia's ISO code). In a
    /// genuinely categorical column it must stay an ordinary level, not silently
    /// become missing data.
    #[test]
    fn na_stays_a_level_in_a_genuinely_categorical_column() {
        let ds = encode_recordswith_inferred_schema(
            vec!["country".to_string()],
            rows(&[&["NA"], &["ZA"], &["BW"], &["NA"]]),
        )
        .expect("encode a categorical column whose labels include NA");

        assert_eq!(ds.schema.columns[0].kind, ColumnKindTag::Categorical);
        assert!(
            ds.schema.columns[0].levels.iter().any(|l| l == "NA"),
            "NA is a country here, not missingness: levels were {:?}",
            ds.schema.columns[0].levels
        );
        assert!(
            ds.values.column(0).iter().all(|v| v.is_finite()),
            "a categorical column carries level codes, never NaN"
        );
    }

    /// Binary columns take the same rule: 0/1 with holes stays binary, and the
    /// hole is not a 0/1 violation.
    #[test]
    fn a_binary_column_containing_na_stays_binary_with_nan_holes() {
        let ds = encode_recordswith_inferred_schema(
            vec!["event".to_string()],
            rows(&[&["1"], &["NA"], &["0"], &["1"]]),
        )
        .expect("encode a binary column carrying NA");

        assert_eq!(ds.schema.columns[0].kind, ColumnKindTag::Binary);
        let col: Vec<f64> = ds.values.column(0).to_vec();
        assert_eq!((col[0], col[2], col[3]), (1.0, 0.0, 1.0));
        assert!(col[1].is_nan());
    }

    /// `NaN` and `inf` DO parse via `f64::from_str`, so they are not missing
    /// markers — they hit the existing non-finite guard and fail loudly. That
    /// distinction is the whole point: the silent class is the tokens that
    /// neither parse as a number nor name a category.
    #[test]
    fn a_parsed_non_finite_literal_still_fails_loudly() {
        let err = encode_recordswith_inferred_schema(
            vec!["x".to_string()],
            rows(&[&["1.0"], &["inf"], &["2.0"]]),
        )
        .expect_err("a literal infinity is a data error, not a missing value");
        assert!(
            err.contains("non-finite"),
            "expected the non-finite guard, got: {err}"
        );
    }

    /// Selecting rows of an encoded table is the same as encoding just those
    /// rows: kinds are re-inferred, and factor levels only the dropped rows
    /// carried disappear with the codes renumbered in canonical order.
    #[test]
    fn select_rows_matches_encoding_the_kept_rows_alone() {
        let headers = || vec!["x".to_string(), "b".to_string(), "g".to_string(), "w".to_string()];
        let all = [
            ["0.5", "0", "g2", "1"],
            ["1.5", "2", "g10", "0"],
            ["2.5", "1", "g1", "1"],
            ["3.5", "NA", "g10", "0"],
            ["4.5", "1", "g10", "1"],
        ];
        let record = |r: &[&str; 4]| StringRecord::from(r.to_vec());
        let full = encode_recordswith_inferred_schema(headers(), all.iter().map(record).collect())
            .expect("encode full table");
        let keep = [0usize, 2, 4];
        let subset = encode_recordswith_inferred_schema(
            headers(),
            keep.iter().map(|&i| record(&all[i])).collect(),
        )
        .expect("encode kept rows");
        assert_eq!(full.column_kinds[1], ColumnKindTag::Continuous);
        assert_eq!(full.schema.columns[2].levels, vec!["g1", "g2", "g10"]);
        let selected = full.select_rows(&keep).expect("select rows");
        assert_eq!(selected.headers, subset.headers);
        assert_eq!(format!("{:?}", selected.schema), format!("{:?}", subset.schema));
        assert_eq!(selected.column_kinds, subset.column_kinds);
        assert_eq!(selected.values, subset.values);
        assert_eq!(selected.column_kinds[1], ColumnKindTag::Binary);
        assert_eq!(selected.schema.columns[2].levels, vec!["g1", "g2", "g10"]);
        let without_g1 = full.select_rows(&[0, 1, 4]).expect("select rows");
        assert_eq!(without_g1.schema.columns[2].levels, vec!["g2", "g10"]);
        assert_eq!(without_g1.values.column(2).to_vec(), vec![0.0, 1.0, 1.0]);
        assert!(full.select_rows(&[5]).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::ArrayRef;
    use arrow::datatypes::{Field, Schema};
    use arrow::error::ArrowError;
    use arrow::record_batch::{RecordBatch, RecordBatchIterator};
    use std::sync::Arc;

    fn encode_single_arrow_array(array: ArrayRef) -> Result<EncodedDataset, DataError> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "source",
            array.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![array]).expect("record batch");
        let batches: Vec<Result<RecordBatch, ArrowError>> = vec![Ok(batch)];
        let mut reader = RecordBatchIterator::new(batches, schema);
        encode_arrow_record_batch_reader_with_inferred_schema(
            &mut reader,
            vec!["normalized".to_string()],
        )
    }

    /// A missing categorical cell is NaN in the encoded table. It used to be
    /// cast `NaN as usize == 0` by the row-id path, silently naming the row
    /// after the column's first level; it must be refused, naming the row.
    #[test]
    fn present_cell_label_refuses_a_missing_or_invalid_cell() {
        let categorical = SchemaColumn {
            name: "id".to_string(),
            kind: ColumnKindTag::Categorical,
            levels: vec!["alice".to_string(), "bob".to_string()],
        };
        assert_eq!(categorical.present_cell_label(1.0, 0).expect("bob"), "bob");
        let err = categorical
            .present_cell_label(f64::NAN, 2)
            .expect_err("a missing id cell names no level");
        assert!(err.contains("column 'id'") && err.contains("row 3"), "{err}");
        for code in [-0.5, 0.5, 2.0] {
            let err = categorical
                .present_cell_label(code, 0)
                .expect_err("a fractional, negative or unseen code names no level");
            assert!(err.contains("invalid category code"), "{err}");
        }

        let binary = SchemaColumn {
            name: "flag".to_string(),
            kind: ColumnKindTag::Binary,
            levels: Vec::new(),
        };
        assert_eq!(binary.present_cell_label(0.0, 0).expect("zero"), "0");
        assert_eq!(binary.present_cell_label(1.0, 0).expect("one"), "1");
        // A missing binary cell used to render as "1".
        assert!(binary.present_cell_label(f64::NAN, 0).is_err());
        assert!(binary.present_cell_label(0.5, 0).is_err());

        let continuous = SchemaColumn {
            name: "x".to_string(),
            kind: ColumnKindTag::Continuous,
            levels: Vec::new(),
        };
        assert_eq!(continuous.present_cell_label(3.0, 0).expect("value"), "3.0");
        assert!(continuous.present_cell_label(f64::INFINITY, 0).is_err());
    }

    /// End to end: an Arrow categorical column with a null cell keeps that
    /// cell as NaN, and its label is refused instead of becoming level 0.
    #[test]
    fn a_null_arrow_categorical_cell_has_no_label() {
        let array: ArrayRef = Arc::new(arrow::array::StringArray::from(vec![
            Some("alice"),
            None,
            Some("bob"),
        ]));
        let dataset = encode_single_arrow_array(array).expect("encode");
        let column = &dataset.schema.columns[0];
        assert_eq!(column.kind, ColumnKindTag::Categorical);
        assert!(dataset.values[[1, 0]].is_nan());
        let first = column
            .present_cell_label(dataset.values[[0, 0]], 0)
            .expect("present cell");
        assert_eq!(first, "alice");
        let err = column
            .present_cell_label(dataset.values[[1, 0]], 1)
            .expect_err("the null cell has no label");
        assert!(err.contains("row 2"), "{err}");
    }

    #[test]
    fn a_requested_column_the_file_lacks_is_a_typed_formula_error() {
        // A projected load (the CLI's `gam fit data.csv "y ~ absent"`) folded
        // a missing name into `SchemaMismatch`, a data failure, while the same
        // name missing from a Python frame raised `ColumnNotFoundError`.
        let headers = vec!["y".to_string(), "x".to_string()];
        let requested = vec!["y".to_string(), "absent".to_string(), "gone".to_string()];
        let error = resolve_requested_columns(&headers, &requested).expect_err("missing column");
        match &error {
            DataError::ColumnNotFound { name, available, .. } => {
                assert_eq!(name, "absent");
                assert_eq!(available, &["x".to_string(), "y".to_string()]);
            }
            other => panic!("expected ColumnNotFound, got {other:?}"),
        }
        assert_eq!(error.error_category(), ErrorCategory::Formula);
    }

    #[test]
    fn a_numeric_column_is_binary_only_when_every_cell_is_exactly_zero_or_one() {
        // gam-pyffi typed a NumPy column Binary within 1e-12 of {0, 1} while the
        // text and Arrow encoders required the codes exactly, so these numbers
        // trained a Binary column through gamfit and a Continuous one through `gam fit`.
        let near_codes = [0.0, 1.0e-13, 1.0];
        let codes = [0.0, 1.0, 1.0];
        assert!(is_binary_value(0.0) && is_binary_value(1.0));
        assert!(!is_binary_value(1.0 + 1.0e-13) && !is_binary_value(f64::NAN));
        assert_eq!(infer_numeric_column_kind(near_codes), ColumnKindTag::Continuous);
        assert_eq!(infer_numeric_column_kind(codes), ColumnKindTag::Binary);
        let as_text = |cells: &[f64]| -> Vec<StringRecord> {
            cells
                .iter()
                .map(|cell| StringRecord::from(vec![cell.to_string()]))
                .collect()
        };
        let text = encode_recordswith_inferred_schema(vec!["b".to_string()], as_text(&near_codes))
            .expect("text table with near codes");
        assert_eq!(text.column_kinds[0], ColumnKindTag::Continuous);
        let text = encode_recordswith_inferred_schema(vec!["b".to_string()], as_text(&codes))
            .expect("text table with codes");
        assert_eq!(text.column_kinds[0], ColumnKindTag::Binary);
    }

    #[test]
    fn missing_cells_do_not_decide_whether_a_numeric_column_is_binary() {
        // A NumPy/pandas column crosses with NaN for missing cells; the text and
        // Arrow encoders skip missing cells, so the vector rule must too.
        assert_eq!(
            infer_numeric_column_kind([0.0, f64::NAN, 1.0]),
            ColumnKindTag::Binary
        );
        assert_eq!(
            infer_numeric_column_kind([f64::NAN, f64::NAN]),
            ColumnKindTag::Continuous
        );
        assert_eq!(
            infer_numeric_column_kind([0.0, f64::NAN, 2.0]),
            ColumnKindTag::Continuous
        );
    }

    #[test]
    fn an_untyped_column_is_categorical_iff_it_holds_text() {
        let label = |row: usize| Ok(["1", "", "2.5", ""][row].to_string());
        let (schema, values) = encode_untyped_column(
            "g",
            &[
                UntypedCell::Number(1.0),
                UntypedCell::Text("a"),
                UntypedCell::Number(2.5),
                UntypedCell::Missing,
            ],
            label,
        )
        .expect("mixed text and numbers");
        assert_eq!(schema.kind, ColumnKindTag::Categorical);
        assert_eq!(schema.levels, vec!["1", "2.5", "a"]);
        assert_eq!(&values[..3], &[0.0, 2.0, 1.0]);
        assert!(values[3].is_nan());

        let (schema, values) = encode_untyped_column(
            "b",
            &[
                UntypedCell::Number(1.0),
                UntypedCell::Missing,
                UntypedCell::Number(0.0),
            ],
            |_| unreachable!("a numeric column labels nothing"),
        )
        .expect("numbers with a missing cell");
        assert_eq!(schema.kind, ColumnKindTag::Binary);
        assert_eq!(values[0], 1.0);
        assert!(values[1].is_nan());
    }

    #[test]
    fn an_untyped_column_names_the_row_and_column_of_an_unsupported_value() {
        let error = encode_untyped_column(
            "when",
            &[
                UntypedCell::Number(1.0),
                UntypedCell::Unsupported("datetime.datetime"),
            ],
            |_| Ok(String::new()),
        )
        .expect_err("a datetime is neither a number nor text");
        assert!(matches!(error, DataError::InvalidValue { .. }));
        assert_eq!(
            error.to_string(),
            "unsupported value of type 'datetime.datetime' at row 2, column 'when'; \
             cells must be numbers, strings or missing"
        );

        let error = encode_untyped_column("g", &[UntypedCell::Text("a"), UntypedCell::Text("  ")], |_| {
            Ok(String::new())
        })
        .expect_err("a whitespace-only label is not a level");
        assert!(error.to_string().contains("row 2, column 'g'"), "{error}");
    }

    #[test]
    fn categorical_codes_keep_used_levels_in_canonical_order() {
        let levels = ["10", "2", "unused", "b"].map(str::to_string);
        let (schema, values) =
            encode_categorical_codes("g", &[3, 0, -1, 1, 0], &levels).expect("valid codes");
        assert_eq!(
            schema.kind,
            ColumnKindTag::Categorical,
            "numeric-looking declared levels stay categorical"
        );
        assert_eq!(schema.levels, vec!["2", "10", "b"]);
        assert_eq!(values[0], 2.0);
        assert_eq!(values[1], 1.0);
        assert!(values[2].is_nan());
        assert_eq!(values[3], 0.0);

        let error = encode_categorical_codes("g", &[0, 4], &levels)
            .expect_err("a code past the declared levels");
        assert!(matches!(error, DataError::InvalidValue { .. }));
        assert!(error.to_string().contains("row 2, column 'g'"), "{error}");
    }

    #[test]
    fn arrow_reader_decodes_string_view_columns() {
        // Polars exports its String dtype as Utf8View, plain and as dictionary values.
        use arrow::array::{DictionaryArray, StringViewArray, UInt32Array};
        use arrow::datatypes::UInt32Type;

        let plain = encode_single_arrow_array(Arc::new(StringViewArray::from(vec![
            Some("b"),
            None,
            Some("a"),
        ])))
        .expect("Utf8View column");
        assert_eq!(plain.schema.columns[0].kind, ColumnKindTag::Categorical);
        assert_eq!(plain.schema.columns[0].levels, vec!["a", "b"]);
        assert_eq!(plain.values[[0, 0]], 1.0);
        assert!(plain.values[[1, 0]].is_nan());

        let dictionary = DictionaryArray::<UInt32Type>::new(
            UInt32Array::from(vec![1, 0, 1]),
            Arc::new(StringViewArray::from(vec!["x", "y"])),
        );
        let dictionary =
            encode_single_arrow_array(Arc::new(dictionary)).expect("dictionary of Utf8View");
        assert_eq!(dictionary.schema.columns[0].levels, vec!["x", "y"]);
        assert_eq!(dictionary.values.column(0).to_vec(), vec![1.0, 0.0, 1.0]);
    }

    #[test]
    fn arrow_reader_streams_typed_columns_in_supplied_order() {
        use arrow::array::{
            Array, BooleanArray, DictionaryArray, Float32Array, Int8Array, Int32Array, Int64Array,
            LargeStringArray, StringArray,
        };
        use arrow::datatypes::Int8Type;

        let string_dictionary_1: DictionaryArray<Int8Type> =
            vec!["beta", "alpha"].into_iter().collect();
        let string_dictionary_2: DictionaryArray<Int8Type> = vec!["beta"].into_iter().collect();
        let numeric_dictionary_1 = DictionaryArray::<Int8Type>::new(
            Int8Array::from(vec![0, 1]),
            Arc::new(Int64Array::from(vec![5, 7])),
        );
        let numeric_dictionary_2 = DictionaryArray::<Int8Type>::new(
            Int8Array::from(vec![0]),
            Arc::new(Int64Array::from(vec![5])),
        );

        let schema = Arc::new(Schema::new(vec![
            Field::new("source_float", arrow::datatypes::DataType::Float32, false),
            Field::new("source_integer", arrow::datatypes::DataType::Int32, false),
            Field::new("source_flag", arrow::datatypes::DataType::Boolean, false),
            Field::new("source_utf8", arrow::datatypes::DataType::Utf8, false),
            Field::new(
                "source_large_utf8",
                arrow::datatypes::DataType::LargeUtf8,
                false,
            ),
            Field::new(
                "source_dictionary_string",
                string_dictionary_1.data_type().clone(),
                false,
            ),
            Field::new(
                "source_dictionary_number",
                numeric_dictionary_1.data_type().clone(),
                false,
            ),
        ]));
        let batch_1 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Float32Array::from(vec![1.5, 2.5])) as ArrayRef,
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(BooleanArray::from(vec![true, false])),
                Arc::new(StringArray::from(vec!["item10", "item2"])),
                Arc::new(LargeStringArray::from(vec!["z", "a"])),
                Arc::new(string_dictionary_1),
                Arc::new(numeric_dictionary_1),
            ],
        )
        .expect("first record batch");
        let batch_2 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Float32Array::from(vec![-4.0])) as ArrayRef,
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(BooleanArray::from(vec![true])),
                Arc::new(StringArray::from(vec!["item1"])),
                Arc::new(LargeStringArray::from(vec!["z"])),
                Arc::new(string_dictionary_2),
                Arc::new(numeric_dictionary_2),
            ],
        )
        .expect("second record batch");
        let batches: Vec<Result<RecordBatch, ArrowError>> = vec![Ok(batch_1), Ok(batch_2)];
        let mut reader = RecordBatchIterator::new(batches, schema);
        let headers = [
            "float",
            "integer",
            "flag",
            "utf8",
            "large_utf8",
            "dictionary_string",
            "dictionary_number",
        ]
        .map(str::to_string)
        .to_vec();

        let dataset =
            encode_arrow_record_batch_reader_with_inferred_schema(&mut reader, headers.clone())
                .expect("Arrow stream should encode");

        assert_eq!(dataset.headers, headers);
        assert_eq!(
            dataset.column_kinds,
            vec![
                ColumnKindTag::Continuous,
                ColumnKindTag::Binary,
                ColumnKindTag::Binary,
                ColumnKindTag::Categorical,
                ColumnKindTag::Categorical,
                ColumnKindTag::Categorical,
                ColumnKindTag::Continuous,
            ]
        );
        assert_eq!(
            dataset.values,
            ndarray::arr2(&[
                [1.5, 0.0, 1.0, 2.0, 1.0, 1.0, 5.0],
                [2.5, 1.0, 0.0, 1.0, 0.0, 0.0, 7.0],
                [-4.0, 1.0, 1.0, 0.0, 1.0, 1.0, 5.0],
            ])
        );
        assert_eq!(
            dataset.schema.columns[3].levels,
            vec!["item1", "item2", "item10"]
        );
        assert_eq!(dataset.schema.columns[4].levels, vec!["a", "z"]);
        assert_eq!(dataset.schema.columns[5].levels, vec!["alpha", "beta"]);
        assert!(
            dataset
                .schema
                .columns
                .iter()
                .zip(dataset.headers.iter())
                .all(|(column, header)| column.name == *header)
        );
    }

    #[test]
    fn arrow_reader_rejects_empty_duplicate_and_mismatched_headers() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "source",
            arrow::datatypes::DataType::Int32,
            false,
        )]));

        let mut empty_name_reader = RecordBatchIterator::new(
            Vec::<Result<RecordBatch, ArrowError>>::new(),
            schema.clone(),
        );
        let empty_name = encode_arrow_record_batch_reader_with_inferred_schema(
            &mut empty_name_reader,
            vec!["  ".to_string()],
        )
        .expect_err("blank header should fail");
        assert!(matches!(empty_name, DataError::EmptyInput { .. }));

        let mut duplicate_reader = RecordBatchIterator::new(
            Vec::<Result<RecordBatch, ArrowError>>::new(),
            Arc::new(Schema::new(vec![
                Field::new("a", arrow::datatypes::DataType::Int32, false),
                Field::new("b", arrow::datatypes::DataType::Int32, false),
            ])),
        );
        let duplicate = encode_arrow_record_batch_reader_with_inferred_schema(
            &mut duplicate_reader,
            vec!["x".to_string(), "x".to_string()],
        )
        .expect_err("duplicate header should fail");
        assert!(matches!(duplicate, DataError::SchemaMismatch { .. }));

        let mut mismatch_reader =
            RecordBatchIterator::new(Vec::<Result<RecordBatch, ArrowError>>::new(), schema);
        let mismatch = encode_arrow_record_batch_reader_with_inferred_schema(
            &mut mismatch_reader,
            vec!["x".to_string(), "y".to_string()],
        )
        .expect_err("header count mismatch should fail");
        assert!(matches!(mismatch, DataError::SchemaMismatch { .. }));
    }

    #[test]
    fn arrow_reader_preserves_missing_cells_and_rejects_unsupported_types() {
        use arrow::array::{Date32Array, DictionaryArray, Float64Array, Int8Array, StringArray};
        use arrow::datatypes::Int8Type;

        let null_numeric =
            encode_single_arrow_array(Arc::new(Float64Array::from(vec![Some(1.0), None])))
                .expect("numeric null should remain representable until model projection");
        assert_eq!(null_numeric.values[[0, 0]], 1.0);
        assert!(null_numeric.values[[1, 0]].is_nan());

        let null_dictionary = DictionaryArray::<Int8Type>::new(
            Int8Array::from(vec![0, 1, 2]),
            Arc::new(StringArray::from(vec![Some("present"), Some(""), None])),
        );
        let logical_null = encode_single_arrow_array(Arc::new(null_dictionary))
            .expect("empty and null dictionary values should remain representable");
        assert_eq!(logical_null.schema.columns[0].levels, vec!["present"]);
        assert_eq!(logical_null.values[[0, 0]], 0.0);
        assert!(logical_null.values[[1, 0]].is_nan());
        assert!(logical_null.values[[2, 0]].is_nan());

        let nonfinite = encode_single_arrow_array(Arc::new(Float64Array::from(vec![
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ])))
        .expect("non-finite values should remain representable until model projection");
        let nonfinite_column = nonfinite.values.column(0);
        assert!(nonfinite_column[0].is_nan());
        assert_eq!(nonfinite_column[1], f64::INFINITY);
        assert_eq!(nonfinite_column[2], f64::NEG_INFINITY);
        assert_eq!(
            nonfinite.column_kinds,
            vec![ColumnKindTag::Continuous],
            "an all-missing typed numeric column is not vacuously binary"
        );

        let unsupported = encode_single_arrow_array(Arc::new(Date32Array::from(vec![1])))
            .expect_err("date column should fail");
        assert!(matches!(&unsupported, DataError::InvalidValue { .. }));
        assert!(
            unsupported
                .to_string()
                .contains("unsupported Arrow column type")
        );
    }

    #[test]
    fn encode_records_rejects_empty_input() {
        let headers = vec!["x".to_string()];
        let schema = DataSchema {
            columns: vec![SchemaColumn {
                name: "x".to_string(),
                kind: ColumnKindTag::Continuous,
                levels: Vec::new(),
            }],
        };

        let err = encode_recordswith_inferred_schema(headers.clone(), Vec::new())
            .expect_err("empty inferred records should error");
        assert_eq!(err, "table data cannot be empty");

        let err =
            encode_recordswith_schema(headers, Vec::new(), &schema, UnseenCategoryPolicy::Error)
                .expect_err("empty schema-guided records should error");
        assert_eq!(err, "table data cannot be empty");
    }

    #[test]
    fn encode_records_can_encode_unseen_named_categorical_column() {
        let schema = DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "g".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".to_string(), "b".to_string()],
                },
                SchemaColumn {
                    name: "x".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["low".to_string(), "high".to_string()],
                },
            ],
        };
        let headers = vec!["g".to_string(), "x".to_string()];
        let records = vec![StringRecord::from(vec!["new-group", "low"])];
        let policy =
            UnseenCategoryPolicy::encode_unknown_for_columns(HashSet::from(["g".to_string()]));

        let ds =
            encode_recordswith_schema(headers, records, &schema, policy).expect("encoded dataset");

        assert_eq!(ds.values[[0, 0]], 2.0);
        assert_eq!(ds.values[[0, 1]], 0.0);
    }

    #[test]
    fn categorical_encoder_consumes_labels_and_remaps_canonically() {
        use ndarray::Array1;

        let mut encoder = CategoricalEncoder::default();
        let mut encoded = Array1::from_vec(
            ["item10", "item2", "item1", "item2"]
                .into_iter()
                .map(|label| encoder.encode(label) as f64)
                .collect(),
        );

        let levels = encoder.finish(encoded.view_mut(), LevelOrder::Canonical);

        assert_eq!(levels, vec!["item1", "item2", "item10"]);
        assert_eq!(encoded.to_vec(), vec![2.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn complete_delimited_schema_encodes_projected_rows_directly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("schema_direct.csv");
        std::fs::write(
            &path,
            "y,group,flag,unused\n1.5,b,0,first\n2.5,a,1,second\n",
        )
        .expect("write csv");
        let schema = DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "group".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".to_string(), "b".to_string()],
                },
                SchemaColumn {
                    name: "flag".to_string(),
                    kind: ColumnKindTag::Binary,
                    levels: Vec::new(),
                },
                SchemaColumn {
                    name: "y".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                },
            ],
        };

        let loaded = load_datasetwith_schema_projected(
            &path,
            &schema,
            UnseenCategoryPolicy::Error,
            &["y".to_string(), "group".to_string(), "flag".to_string()],
        )
        .expect("schema-guided projected load");

        assert_eq!(loaded.headers, vec!["y", "group", "flag"]);
        assert_eq!(loaded.values.row(0).to_vec(), vec![1.5, 1.0, 0.0]);
        assert_eq!(loaded.values.row(1).to_vec(), vec![2.5, 0.0, 1.0]);
        assert_eq!(
            loaded.column_kinds,
            vec![
                ColumnKindTag::Continuous,
                ColumnKindTag::Categorical,
                ColumnKindTag::Binary,
            ]
        );
    }

    /// A prediction file's `NA` in a numeric column the model reads used to encode
    /// as NaN and reach the design, whose refusal counted rows from 0 and named no
    /// column. The typed-table projection refuses the same cell naming the row and
    /// the column, and the delimited reader now gives that text.
    #[test]
    fn delimited_schema_load_refuses_a_missing_marker_in_a_read_numeric_column() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("schema_missing.csv");
        let schema = DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "x".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                },
                SchemaColumn {
                    name: "flag".to_string(),
                    kind: ColumnKindTag::Binary,
                    levels: Vec::new(),
                },
            ],
        };
        let read = ["x".to_string(), "flag".to_string()];

        std::fs::write(&path, "x,flag,note\n0.5,1,first\nNA,0,second\n").expect("write csv");
        let continuous = String::from(
            load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &read)
                .expect_err("a missing marker in a read continuous column is refused"),
        );
        assert!(
            continuous.contains("non-finite value at row 2, column 'x'"),
            "got: {continuous}"
        );

        std::fs::write(&path, "x,flag,note\n0.5,1,first\n1.5,NA,second\n").expect("write csv");
        let binary = String::from(
            load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &read)
                .expect_err("a missing marker in a read binary column is refused"),
        );
        assert!(
            binary.contains("non-finite value at row 2, column 'flag'"),
            "got: {binary}"
        );

        std::fs::write(&path, "x,flag,note\n0.5,1,first\n1.5,0,NA\n").expect("write csv");
        let loaded =
            load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &read)
                .expect("a marker in a column the model does not read is never parsed");
        assert_eq!(loaded.values.row(1).to_vec(), vec![1.5, 0.0]);
    }

    #[test]
    fn direct_parquet_decoder_preserves_string_encounter_order() {
        use arrow::array::DictionaryArray;
        use arrow::datatypes::Int8Type;
        use ndarray::Array1;

        let dictionary: DictionaryArray<Int8Type> =
            vec!["beta", "alpha", "beta"].into_iter().collect();
        let mut encoded = Array1::<f64>::zeros(dictionary.len());
        let mut encoder = CategoricalEncoder::default();
        let mut all_binary = true;
        let mut saw_numeric = false;

        decode_arrow_batch_column_into(
            &dictionary,
            0,
            "group",
            true,
            encoded.view_mut(),
            Some(&mut encoder),
            &mut all_binary,
            &mut saw_numeric,
        )
        .expect("dictionary strings decode directly");
        let levels = encoder.finish(encoded.view_mut(), LevelOrder::Encounter);

        assert_eq!(levels, vec!["beta", "alpha"]);
        assert_eq!(encoded.to_vec(), vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn numeric_valued_dictionary_column_classifies_and_decodes_as_numeric() {
        // Regression for #1162: pyarrow dictionary-encodes low-cardinality
        // *numeric* columns by default (e.g. `Dictionary(Int8, Int64)`).
        // Dictionary encoding is a storage detail, not a semantic type, so such
        // a column must stay numeric — both at classification time
        // (`arrow_field_is_string`) and at decode time
        // (`decode_arrow_batch_column_into`). Previously the loader matched ALL
        // `Dictionary(_, _)` as string/categorical, silently flipping numeric
        // features to categorical and rejecting valid numeric prediction files
        // with SchemaMismatch.
        use arrow::array::{Array, ArrayRef, DictionaryArray, Int8Array, Int64Array};
        use arrow::datatypes::{DataType, Int8Type};
        use std::sync::Arc;

        // Logical column values: 5, 7, 5, 7, 5 (low-cardinality integers).
        let keys = Int8Array::from(vec![0i8, 1, 0, 1, 0]);
        let dict_values: ArrayRef = Arc::new(Int64Array::from(vec![5i64, 7]));
        let dict: DictionaryArray<Int8Type> = DictionaryArray::new(keys, dict_values);

        // The dictionary's *value* type is numeric, so the column must NOT be
        // classified as string/categorical.
        assert!(matches!(dict.data_type(), DataType::Dictionary(_, _)));
        assert!(
            !arrow_field_is_string(dict.data_type()),
            "Dictionary(Int8, Int64) must not be treated as a string column"
        );

        // A genuine string-valued dictionary still classifies as string.
        let str_dict: DictionaryArray<Int8Type> = vec!["a", "b", "a"].into_iter().collect();
        assert!(
            arrow_field_is_string(str_dict.data_type()),
            "Dictionary(Int8, Utf8) must remain a string column"
        );

        // Decoding the numeric dictionary with `is_string_col = false` must
        // resolve indices through the dictionary and write the underlying
        // numeric values directly into the destination view.
        let mut decoded = ndarray::Array1::<f64>::zeros(dict.len());
        let mut all_binary = true;
        let mut saw_numeric = false;
        decode_arrow_batch_column_into(
            &dict,
            0,
            "x",
            false,
            decoded.view_mut(),
            None,
            &mut all_binary,
            &mut saw_numeric,
        )
        .expect("numeric dictionary column should decode as numeric");
        assert_eq!(decoded.to_vec(), vec![5.0, 7.0, 5.0, 7.0, 5.0]);
        assert!(!all_binary);

        // End-to-end: write a real parquet file whose only column is the
        // dictionary-encoded numeric one, then load it both ways. This is the
        // exact repro from #1162 (pyarrow's default dictionary encoding of a
        // low-cardinality numeric column).
        use arrow::datatypes::{Field, Schema};
        use arrow::record_batch::RecordBatch;
        use parquet::arrow::ArrowWriter;

        let arrow_schema = Arc::new(Schema::new(vec![Field::new(
            "x",
            dict.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(dict.clone())])
            .expect("record batch with a dictionary numeric column");

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("dict_numeric.parquet");
        {
            let file = std::fs::File::create(&path).expect("create parquet");
            let mut writer =
                ArrowWriter::try_new(file, arrow_schema, None).expect("arrow parquet writer");
            writer.write(&batch).expect("write batch");
            writer.close().expect("close writer");
        }

        // Inferred load: the column must be Continuous (5 and 7 are not 0/1),
        // never Categorical.
        let inferred =
            load_parquet_inferred(&path, &[], &HashSet::new()).expect("inferred parquet load");
        assert_eq!(inferred.column_kinds, vec![ColumnKindTag::Continuous]);
        assert_eq!(
            inferred.values.column(0).to_vec(),
            vec![5.0, 7.0, 5.0, 7.0, 5.0]
        );

        // Schema-driven load with the column declared Continuous (as it would be
        // after training on CSV / non-dictionary parquet) must NOT raise the
        // SchemaMismatch that #1162 reported on valid numeric data.
        let schema = DataSchema {
            columns: vec![SchemaColumn {
                name: "x".to_string(),
                kind: ColumnKindTag::Continuous,
                levels: Vec::new(),
            }],
        };
        let schema_loaded =
            load_parquet_with_schema(&path, &schema, UnseenCategoryPolicy::Error, &[])
                .expect("dictionary-encoded numeric parquet must load against a Continuous schema");
        assert_eq!(schema_loaded.column_kinds, vec![ColumnKindTag::Continuous]);
        assert_eq!(
            schema_loaded.values.column(0).to_vec(),
            vec![5.0, 7.0, 5.0, 7.0, 5.0]
        );
    }

    #[test]
    fn a_missing_categorical_parquet_cell_takes_the_unseen_code_or_is_refused() {
        use arrow::array::{Float64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use parquet::arrow::ArrowWriter;

        // Row 2's label is null. The inferred Parquet encoder stores it as NaN,
        // and the schema pass used to cast that NaN to code 0, so the row
        // silently took a training level instead of being refused.
        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("g", DataType::Utf8, true),
            Field::new("x", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("b"), None, Some("a")])),
                Arc::new(Float64Array::from(vec![0.5, 1.5, 2.5])),
            ],
        )
        .expect("record batch with a null categorical cell");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("null_label.parquet");
        {
            let file = std::fs::File::create(&path).expect("create parquet");
            let mut writer =
                ArrowWriter::try_new(file, arrow_schema, None).expect("arrow parquet writer");
            writer.write(&batch).expect("write batch");
            writer.close().expect("close writer");
        }
        let schema = DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "g".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".to_string(), "b".to_string()],
                },
                SchemaColumn {
                    name: "x".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                },
            ],
        };

        let err = load_parquet_with_schema(&path, &schema, UnseenCategoryPolicy::Error, &[])
            .expect_err("a missing label must not take a training level");
        let message = err.to_string();
        assert!(message.contains("row 2") && message.contains("'g'"), "{message}");

        let policy =
            UnseenCategoryPolicy::encode_unknown_for_columns(HashSet::from(["g".to_string()]));
        let loaded = load_parquet_with_schema(&path, &schema, policy, &[])
            .expect("the random-effect policy gives the missing label the unknown-level code");
        assert_eq!(loaded.values.column(0).to_vec(), vec![1.0, 2.0, 0.0]);
        assert_eq!(loaded.values.column(1).to_vec(), vec![0.5, 1.5, 2.5]);
    }

    #[test]
    fn projection_re_codes_labels_and_refuses_what_the_schema_cannot_hold() {
        let schema = DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "g".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".to_string(), "b".to_string(), "c".to_string()],
                },
                SchemaColumn {
                    name: "b".to_string(),
                    kind: ColumnKindTag::Binary,
                    levels: Vec::new(),
                },
            ],
        };
        let table = |g_levels: &[&str], g: &[f64], b: &[f64]| EncodedDataset {
            headers: vec!["g".to_string(), "b".to_string()],
            values: Array2::from_shape_fn((g.len(), 2), |(i, j)| {
                if j == 0 { g[i] } else { b[i] }
            }),
            schema: DataSchema {
                columns: vec![
                    SchemaColumn {
                        name: "g".to_string(),
                        kind: ColumnKindTag::Categorical,
                        levels: g_levels.iter().map(|level| level.to_string()).collect(),
                    },
                    SchemaColumn {
                        name: "b".to_string(),
                        kind: ColumnKindTag::Binary,
                        levels: Vec::new(),
                    },
                ],
            },
            column_kinds: vec![ColumnKindTag::Categorical, ColumnKindTag::Binary],
        };
        let strict = UnseenCategoryPolicy::Error;

        let projected = project_encoded_to_schema(
            table(&["b", "c"], &[0.0, 1.0], &[1.0, 0.0]),
            &schema,
            &strict,
        )
        .expect("b and c are training levels");
        assert_eq!(projected.values.column(0).to_vec(), vec![1.0, 2.0]);
        assert_eq!(projected.values.column(1).to_vec(), vec![1.0, 0.0]);

        let missing = project_encoded_to_schema(
            table(&["b", "c"], &[0.0, 1.0], &[1.0, f64::NAN]),
            &schema,
            &strict,
        )
        .expect_err("the model consumes b, so its missing cell is refused");
        assert!(
            missing.to_string().contains("non-finite value at row 2, column 'b'"),
            "{missing}"
        );

        let unseen =
            project_encoded_to_schema(table(&["z"], &[0.0, 0.0], &[0.0, 1.0]), &schema, &strict)
                .expect_err("z is not a training level");
        assert!(unseen.to_string().contains("unseen level 'z'"), "{unseen}");
        let near_code = project_encoded_to_schema(
            table(&["a"], &[0.0, 0.0], &[0.0, 1.0e-13]),
            &schema,
            &strict,
        )
        .expect_err("1e-13 is not a binary code");
        assert!(
            near_code.to_string().contains("expected 0 or 1"),
            "{near_code}"
        );
        let invalid_code =
            project_encoded_to_schema(table(&["a"], &[0.0, 3.0], &[0.0, 1.0]), &schema, &strict)
                .expect_err("code 3 names no inferred level");
        assert!(
            invalid_code.to_string().contains("invalid encoded value 3"),
            "{invalid_code}"
        );
    }

    #[test]
    fn projection_names_the_cell_it_refuses_with_a_typed_error_and_advice() {
        let schema = DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "g".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".to_string(), "b".to_string()],
                },
                SchemaColumn {
                    name: "x".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                },
            ],
        };
        let table = |g_levels: &[&str], g: &[f64], x: &[f64]| EncodedDataset {
            headers: vec!["g".to_string(), "x".to_string()],
            values: Array2::from_shape_fn((g.len(), 2), |(i, j)| {
                if j == 0 { g[i] } else { x[i] }
            }),
            schema: DataSchema {
                columns: vec![
                    SchemaColumn {
                        name: "g".to_string(),
                        kind: ColumnKindTag::Categorical,
                        levels: g_levels.iter().map(|level| level.to_string()).collect(),
                    },
                    SchemaColumn {
                        name: "x".to_string(),
                        kind: ColumnKindTag::Continuous,
                        levels: Vec::new(),
                    },
                ],
            },
            column_kinds: vec![ColumnKindTag::Categorical, ColumnKindTag::Continuous],
        };
        let strict = UnseenCategoryPolicy::Error;

        let non_finite =
            project_encoded_to_schema(table(&["a"], &[0.0, 0.0], &[0.5, f64::NAN]), &schema, &strict)
                .expect_err("a NaN covariate is refused");
        assert!(
            matches!(
                &non_finite,
                DataError::InvalidCell { column, row: 2, problem: CellProblem::NonFinite, .. }
                    if column == "x"
            ),
            "{non_finite:?}"
        );
        let advice = non_finite.advice().expect("a refused cell carries advice");
        assert!(advice.contains("'x'"), "{advice}");

        let unseen =
            project_encoded_to_schema(table(&["a", "z"], &[0.0, 1.0], &[0.5, 1.5]), &schema, &strict)
                .expect_err("z is not a training level");
        assert!(
            matches!(
                &unseen,
                DataError::InvalidCell {
                    column,
                    row: 2,
                    problem: CellProblem::UnseenLevel { level, known_levels },
                    ..
                } if column == "g" && level == "z" && known_levels == &["a", "b"]
            ),
            "{unseen:?}"
        );
        let message = unseen.to_string();
        assert!(
            message.contains("unseen level 'z'") && message.contains("'g'"),
            "{message}"
        );
        let advice = unseen.advice().expect("an unseen level carries advice");
        assert!(advice.contains("group(g)"), "{advice}");

        let missing =
            project_encoded_to_schema(table(&["a"], &[0.0, f64::NAN], &[0.5, 1.5]), &schema, &strict)
                .expect_err("a missing label is refused under the strict policy");
        assert!(
            matches!(
                &missing,
                DataError::InvalidCell { column, row: 2, problem: CellProblem::MissingLevel, .. }
                    if column == "g"
            ),
            "{missing:?}"
        );
        assert!(missing.advice().is_some_and(|advice| advice.contains("'g'")));
    }

    #[test]
    fn encode_records_keeps_unlisted_categorical_columns_strict() {
        let schema = DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "g".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".to_string(), "b".to_string()],
                },
                SchemaColumn {
                    name: "x".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["low".to_string(), "high".to_string()],
                },
            ],
        };
        let headers = vec!["g".to_string(), "x".to_string()];
        let records = vec![StringRecord::from(vec!["a", "new-level"])];
        let policy =
            UnseenCategoryPolicy::encode_unknown_for_columns(HashSet::from(["g".to_string()]));

        let err = encode_recordswith_schema(headers, records, &schema, policy)
            .expect_err("ordinary categorical column should stay strict");

        assert!(err.contains("unseen level 'new-level' in categorical column 'x'"));
    }

    // -----------------------------------------------------------------------
    // strip_categorical_sentinel
    // -----------------------------------------------------------------------

    #[test]
    fn sentinel_strip_present_returns_rest_and_true() {
        let marked = format!("{}{}", CATEGORICAL_CELL_SENTINEL, "hello");
        let (rest, found) = strip_categorical_sentinel(&marked);
        assert_eq!(rest, "hello");
        assert!(found);
    }

    #[test]
    fn sentinel_strip_absent_returns_original_and_false() {
        let (rest, found) = strip_categorical_sentinel("hello");
        assert_eq!(rest, "hello");
        assert!(!found);
    }

    #[test]
    fn sentinel_strip_empty_string_returns_empty_and_false() {
        let (rest, found) = strip_categorical_sentinel("");
        assert_eq!(rest, "");
        assert!(!found);
    }

    #[test]
    fn sentinel_strip_only_sentinel_returns_empty_and_true() {
        let marked = CATEGORICAL_CELL_SENTINEL.to_string();
        let (rest, found) = strip_categorical_sentinel(&marked);
        assert_eq!(rest, "");
        assert!(found);
    }

    // -----------------------------------------------------------------------
    // EncodedDataset::feature_ranges
    // -----------------------------------------------------------------------

    #[test]
    fn feature_ranges_two_columns() {
        let values = ndarray::arr2(&[[1.0_f64, 10.0], [3.0, 20.0], [2.0, 15.0]]);
        let ds = EncodedDataset {
            headers: vec!["a".to_string(), "b".to_string()],
            values,
            schema: DataSchema { columns: vec![] },
            column_kinds: vec![ColumnKindTag::Continuous, ColumnKindTag::Continuous],
        };
        let ranges = ds.feature_ranges();
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], (1.0, 3.0));
        assert_eq!(ranges[1], (10.0, 20.0));
    }

    #[test]
    fn feature_ranges_single_row_min_equals_max() {
        let values = ndarray::arr2(&[[5.0_f64, -3.0]]);
        let ds = EncodedDataset {
            headers: vec!["x".to_string(), "y".to_string()],
            values,
            schema: DataSchema { columns: vec![] },
            column_kinds: vec![ColumnKindTag::Continuous, ColumnKindTag::Continuous],
        };
        let ranges = ds.feature_ranges();
        assert_eq!(ranges[0], (5.0, 5.0));
        assert_eq!(ranges[1], (-3.0, -3.0));
    }

    #[test]
    fn feature_ranges_all_nan_defaults_to_zero() {
        let values = ndarray::arr2(&[[f64::NAN], [f64::NAN]]);
        let ds = EncodedDataset {
            headers: vec!["x".to_string()],
            values,
            schema: DataSchema { columns: vec![] },
            column_kinds: vec![ColumnKindTag::Continuous],
        };
        let ranges = ds.feature_ranges();
        assert_eq!(ranges[0], (0.0, 0.0));
    }

    // -----------------------------------------------------------------------
    // EncodedDataset::column_map
    // -----------------------------------------------------------------------

    #[test]
    fn column_map_indexes_by_name() {
        let values = ndarray::arr2(&[[0.0_f64, 1.0], [2.0, 3.0]]);
        let ds = EncodedDataset {
            headers: vec!["alpha".to_string(), "beta".to_string()],
            values,
            schema: DataSchema { columns: vec![] },
            column_kinds: vec![ColumnKindTag::Continuous, ColumnKindTag::Continuous],
        };
        let map = ds.column_map();
        assert_eq!(map["alpha"], 0);
        assert_eq!(map["beta"], 1);
        assert_eq!(map.len(), 2);
    }

    // ── shared_prefix ─────────────────────────────────────────────────────────

    #[test]
    fn shared_prefix_identical_strings() {
        assert_eq!(shared_prefix("hello", "hello"), 5);
    }

    #[test]
    fn shared_prefix_no_common_prefix() {
        assert_eq!(shared_prefix("abc", "xyz"), 0);
    }

    #[test]
    fn shared_prefix_partial_match() {
        assert_eq!(shared_prefix("foobar", "foobaz"), 5);
    }

    #[test]
    fn shared_prefix_one_empty() {
        assert_eq!(shared_prefix("", "hello"), 0);
        assert_eq!(shared_prefix("hello", ""), 0);
    }

    #[test]
    fn shared_prefix_both_empty() {
        assert_eq!(shared_prefix("", ""), 0);
    }

    #[test]
    fn shared_prefix_shorter_string_is_prefix() {
        assert_eq!(shared_prefix("foo", "foobar"), 3);
    }

    // ── detect_format ─────────────────────────────────────────────────────────

    #[test]
    fn detect_format_csv() {
        let path = std::path::Path::new("data.csv");
        assert_eq!(detect_format(path).unwrap(), DataFormat::Csv);
    }

    #[test]
    fn detect_format_tsv() {
        assert_eq!(
            detect_format(std::path::Path::new("data.tsv")).unwrap(),
            DataFormat::Tsv
        );
        assert_eq!(
            detect_format(std::path::Path::new("data.txt")).unwrap(),
            DataFormat::Tsv
        );
        assert_eq!(
            detect_format(std::path::Path::new("data.tab")).unwrap(),
            DataFormat::Tsv
        );
    }

    #[test]
    fn detect_format_parquet() {
        assert_eq!(
            detect_format(std::path::Path::new("data.parquet")).unwrap(),
            DataFormat::Parquet
        );
        assert_eq!(
            detect_format(std::path::Path::new("data.pq")).unwrap(),
            DataFormat::Parquet
        );
        assert_eq!(
            detect_format(std::path::Path::new("data.pqt")).unwrap(),
            DataFormat::Parquet
        );
    }

    #[test]
    fn detect_format_uppercase_extension() {
        assert_eq!(
            detect_format(std::path::Path::new("data.CSV")).unwrap(),
            DataFormat::Csv
        );
    }

    #[test]
    fn detect_format_unknown_extension_is_error() {
        let err = detect_format(std::path::Path::new("data.json")).unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            msg.contains("json") || msg.contains("unsupported"),
            "error should mention extension, got: {msg}"
        );
    }

    // ── strip_categorical_sentinel ────────────────────────────────────────────

    #[test]
    fn strip_categorical_sentinel_marked_cell() {
        // Sentinel is a single NUL character prefix
        let marked = "\u{0}hello";
        let (text, found) = strip_categorical_sentinel(marked);
        assert!(found);
        assert_eq!(text, "hello");
    }

    #[test]
    fn strip_categorical_sentinel_unmarked_cell() {
        let (text, found) = strip_categorical_sentinel("plain");
        assert!(!found);
        assert_eq!(text, "plain");
    }

    #[test]
    fn strip_categorical_sentinel_empty_string() {
        let (text, found) = strip_categorical_sentinel("");
        assert!(!found);
        assert_eq!(text, "");
    }

    #[test]
    fn strip_categorical_sentinel_only_sentinel() {
        let s = "\u{0}";
        let (text, found) = strip_categorical_sentinel(s);
        assert!(found);
        assert_eq!(text, "");
    }

    // ── projected_headers ─────────────────────────────────────────────────────

    #[test]
    fn projected_headers_selects_by_index() {
        let all = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
        ];
        let selected = projected_headers(&all, &[1, 3]);
        assert_eq!(selected, vec!["b".to_string(), "d".to_string()]);
    }

    #[test]
    fn projected_headers_empty_selection() {
        let all = vec!["x".to_string(), "y".to_string()];
        let selected = projected_headers(&all, &[]);
        assert!(selected.is_empty());
    }

    #[test]
    fn projected_headers_all_indices() {
        let all = vec!["p".to_string(), "q".to_string()];
        let selected = projected_headers(&all, &[0, 1]);
        assert_eq!(selected, all);
    }

    #[test]
    fn canonical_level_bits_collapses_signed_zero() {
        // The whole point of the helper: +0.0 and -0.0 name the same real
        // number (IEEE-754: 0.0 == -0.0) and MUST map to the same key, even
        // though their raw bit patterns differ (#2145 / #2146).
        let pos = 0.0_f64;
        let neg = -0.0_f64;
        assert_ne!(
            pos.to_bits(),
            neg.to_bits(),
            "precondition: raw bits differ"
        );
        assert_eq!(pos, neg, "precondition: numerically equal");
        assert_eq!(canonical_level_bits(pos), canonical_level_bits(neg));
        assert_eq!(canonical_level_bits(neg), 0.0_f64.to_bits());
        // -0.0 reached via ordinary arithmetic is handled the same way.
        assert_eq!(canonical_level_bits(-1.0 * 0.0), 0.0_f64.to_bits());
        assert_eq!(canonical_level_bits(0.0 - 0.0), 0.0_f64.to_bits());
    }

    #[test]
    fn canonical_level_bits_is_bit_stable_on_ordinary_values() {
        // Every ordinary finite value keeps its raw key — the helper must not
        // perturb the identity of any genuine level.
        for &v in &[
            1.0_f64,
            -1.0,
            2.5,
            -3.75,
            1e300,
            -1e-300,
            f64::MIN,
            f64::MAX,
        ] {
            assert_eq!(canonical_level_bits(v), v.to_bits(), "value {v}");
        }
        // Distinct real values keep distinct keys.
        assert_ne!(canonical_level_bits(1.0), canonical_level_bits(2.0));
        assert_ne!(canonical_level_bits(0.0), canonical_level_bits(1.0));
        // Signed infinities are distinct (they are distinct real limits).
        assert_ne!(
            canonical_level_bits(f64::INFINITY),
            canonical_level_bits(f64::NEG_INFINITY)
        );
    }

    #[test]
    fn canonical_level_bits_collapses_nan_payloads() {
        // Every NaN encoding denotes "not a number"; they collapse to one key.
        let a = f64::NAN;
        let b = f64::from_bits(0x7ff8_0000_0000_0001); // a different NaN payload
        let c = -f64::NAN; // sign-bit-set NaN
        assert!(a.is_nan() && b.is_nan() && c.is_nan());
        assert_eq!(canonical_level_bits(a), canonical_level_bits(b));
        assert_eq!(canonical_level_bits(a), canonical_level_bits(c));
    }

    #[test]
    fn canonical_level_bits_is_idempotent() {
        // Re-canonicalizing an already-canonical key is a no-op — the property
        // the frozen-level resolution paths rely on.
        for &v in &[0.0_f64, -0.0, 1.0, -2.0, f64::NAN] {
            let once = canonical_level_bits(v);
            let twice = canonical_level_bits(f64::from_bits(once));
            assert_eq!(once, twice, "value {v}");
        }
    }
    #[test]
    fn fit_boundary_reports_each_degenerate_column_by_name() {
        let cases = [
            (
                vec![0.0, f64::NAN, 1.0],
                "has non-finite value NaN at row 2",
            ),
            (
                vec![0.0, f64::INFINITY, 1.0],
                "has non-finite value inf at row 2",
            ),
            (
                vec![0.0, f64::NEG_INFINITY, 1.0],
                "has non-finite value -inf at row 2",
            ),
            (
                vec![f64::NAN, 2.0, f64::NAN],
                "has only one non-missing value",
            ),
            (
                vec![f64::NAN, f64::INFINITY, f64::NAN],
                "has no finite values (every value is NaN or infinite)",
            ),
        ];
        for (values, expected) in cases {
            let dataset = EncodedDataset {
                headers: vec!["temperature".to_string()],
                values: Array2::from_shape_vec((3, 1), values).unwrap(),
                schema: DataSchema {
                    columns: vec![SchemaColumn {
                        name: "temperature".to_string(),
                        kind: ColumnKindTag::Continuous,
                        levels: Vec::new(),
                    }],
                },
                column_kinds: vec![ColumnKindTag::Continuous],
            };
            let consumed = std::collections::BTreeSet::from(["temperature".to_string()]);
            let error = dataset.validate_fit_boundary(&consumed).unwrap_err();
            assert!(matches!(error, DataError::DegenerateColumn { .. }));
            assert_eq!(
                error.to_string(),
                format!("column 'temperature' {expected}")
            );
        }
    }

    #[test]
    fn fit_boundary_rejects_empty_duplicate_and_one_level_factor() {
        let cases = [
            EncodedDataset {
                headers: vec!["x".into()],
                values: Array2::zeros((0, 1)),
                schema: DataSchema {
                    columns: vec![SchemaColumn {
                        name: "x".into(),
                        kind: ColumnKindTag::Continuous,
                        levels: vec![],
                    }],
                },
                column_kinds: vec![ColumnKindTag::Continuous],
            },
            EncodedDataset {
                headers: vec!["x".into(), "x".into()],
                values: Array2::from_shape_vec((2, 2), vec![0.0, 1.0, 1.0, 0.0]).unwrap(),
                schema: DataSchema { columns: vec![] },
                column_kinds: vec![ColumnKindTag::Continuous; 2],
            },
            EncodedDataset {
                headers: vec!["group".into()],
                values: Array2::zeros((2, 1)),
                schema: DataSchema {
                    columns: vec![SchemaColumn {
                        name: "group".into(),
                        kind: ColumnKindTag::Categorical,
                        levels: vec!["only".into()],
                    }],
                },
                column_kinds: vec![ColumnKindTag::Categorical],
            },
        ];
        let expected = [
            "column '<table>' has no observations",
            "column 'x' has a duplicate name",
            "column 'group' is a factor with fewer than two levels",
        ];
        let consumed = std::collections::BTreeSet::from(["x".to_string(), "group".to_string()]);
        for (dataset, expected) in cases.into_iter().zip(expected) {
            assert_eq!(
                dataset.validate_fit_boundary(&consumed).unwrap_err().to_string(),
                expected
            );
        }
    }

    #[test]
    fn fit_boundary_checks_only_the_columns_the_fit_reads() {
        // `unused` is all missing and `label` is a one-level factor, but no term
        // reads either, so they cannot block the fit. A NaN in the consumed `x`
        // is still refused by name.
        let dataset = |x: [f64; 3]| EncodedDataset {
            headers: vec!["x".into(), "unused".into(), "label".into()],
            values: Array2::from_shape_vec(
                (3, 3),
                vec![x[0], f64::NAN, 0.0, x[1], f64::NAN, 0.0, x[2], f64::NAN, 0.0],
            )
            .unwrap(),
            schema: DataSchema {
                columns: vec![
                    SchemaColumn {
                        name: "x".into(),
                        kind: ColumnKindTag::Continuous,
                        levels: vec![],
                    },
                    SchemaColumn {
                        name: "unused".into(),
                        kind: ColumnKindTag::Continuous,
                        levels: vec![],
                    },
                    SchemaColumn {
                        name: "label".into(),
                        kind: ColumnKindTag::Categorical,
                        levels: vec!["only".into()],
                    },
                ],
            },
            column_kinds: vec![
                ColumnKindTag::Continuous,
                ColumnKindTag::Continuous,
                ColumnKindTag::Categorical,
            ],
        };
        let consumed = std::collections::BTreeSet::from(["x".to_string()]);
        assert!(dataset([0.5, 1.0, 1.5]).validate_fit_boundary(&consumed).is_ok());
        assert_eq!(
            dataset([0.5, f64::NAN, 1.5])
                .validate_fit_boundary(&consumed)
                .unwrap_err()
                .to_string(),
            "column 'x' has non-finite value NaN at row 2"
        );
    }

    #[test]
    fn load_column_text_returns_the_written_id_not_a_numeric_rerendering() {
        // A pass-through ID column must come back as the text the user wrote:
        // the numeric loader turns `00123` into 123, rounds an int64 key above
        // 2^53 onto its neighbour, and has no value for `NA`.
        let dir = tempfile::tempdir().expect("tempdir");
        let csv_path = dir.path().join("ids.csv");
        std::fs::write(
            &csv_path,
            "id,x\n00123,1\n 9007199254740993 ,2\nNA,3\n1.10,4\n",
        )
        .expect("write csv");
        assert_eq!(
            load_column_text(&csv_path, "id").expect("csv id column"),
            vec!["00123", "9007199254740993", "NA", "1.10"]
        );
        assert!(load_column_text(&csv_path, "absent").is_err());

        let tsv_path = dir.path().join("ids.tsv");
        std::fs::write(&tsv_path, "x\tid\n1\t007\n2\tb\n").expect("write tsv");
        assert_eq!(
            load_column_text(&tsv_path, "id").expect("tsv id column"),
            vec!["007", "b"]
        );

        use arrow::array::{Float64Array, Int64Array, StringArray};
        use arrow::datatypes::DataType;
        use parquet::arrow::ArrowWriter;
        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, true),
            Field::new("score", DataType::Float64, true),
            Field::new("label", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![
                    Some(9_007_199_254_740_993),
                    Some(-7),
                    None,
                ])),
                Arc::new(Float64Array::from(vec![Some(17.0), Some(0.1), None])),
                Arc::new(StringArray::from(vec![Some("007"), None, Some("b")])),
            ],
        )
        .expect("record batch of id columns");
        let parquet_path = dir.path().join("ids.parquet");
        {
            let file = std::fs::File::create(&parquet_path).expect("create parquet");
            let mut writer =
                ArrowWriter::try_new(file, arrow_schema, None).expect("arrow parquet writer");
            writer.write(&batch).expect("write batch");
            writer.close().expect("close writer");
        }
        assert_eq!(
            load_column_text(&parquet_path, "key").expect("int64 id column"),
            vec!["9007199254740993", "-7", ""]
        );
        assert_eq!(
            load_column_text(&parquet_path, "score").expect("float64 id column"),
            vec!["17", "0.1", ""]
        );
        assert_eq!(
            load_column_text(&parquet_path, "label").expect("utf8 id column"),
            vec!["007", "", "b"]
        );
    }
}

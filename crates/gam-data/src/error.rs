//! The typed error every table reader and encoder returns.

use gam_problem::ErrorCategory;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

/// Why a table could not be read or encoded.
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
    /// `DataError` and the CLI prints the same text and advice.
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
        /// The headers of the input table, in its order.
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

    /// An empty field, in a source where that is an error rather than an absence.
    pub(crate) fn empty_cell(column: &str, row: usize) -> Self {
        Self::EmptyInput {
            reason: format!("no value at row {row}, column '{column}'; fill it in or drop the row"),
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
    pub(crate) fn with_source_path(self, path: &Path) -> Self {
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
        available.sort_unstable_by_key(|header| col_map[header]);
        let tsv_hint = available.len() == 1 && available[0].contains(['\t', ';']);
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
            } => f.write_str(&column_not_found_message(
                name,
                role.as_deref(),
                available,
                similar,
                *tsv_hint,
            )),
        }
    }
}

impl std::error::Error for DataError {}

/// The message for a column that a formula or an option names and the table lacks.
#[must_use]
pub fn column_not_found_message(
    name: &str,
    role: Option<&str>,
    available: &[String],
    similar: &[String],
    other_separator: bool,
) -> String {
    let role = role.map_or_else(String::new, |role| format!("{role} "));
    let columns = available.join(", ");
    let missing = format!("{role}column '{name}' not found in data");
    if other_separator {
        format!(
            "{missing}. The file has one column, '{columns}': it seems to separate its fields \
             with tabs or semicolons. Save it with commas"
        )
    } else if similar.is_empty() {
        format!("{missing}. Available columns: [{columns}]")
    } else {
        format!(
            "{missing}. Did you mean one of [{}]? Full list: [{columns}]",
            similar.join(", ")
        )
    }
}

pub(crate) fn not_binary(row: usize, column: &str, value: f64) -> DataError {
    DataError::SchemaMismatch {
        reason: format!("column '{column}' holds only 0 and 1 in the training data, but row {row} has {value}"),
    }
}

impl From<DataError> for String {
    fn from(err: DataError) -> String {
        err.to_string()
    }
}

pub(crate) fn shared_prefix(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(ca, cb)| ca == cb)
        .count()
}

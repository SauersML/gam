//! The typed error every table reader and encoder returns.

use crate::table::DataSchema;
use gam_problem::ErrorCategory;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

/// Why a table could not be read or encoded.
#[derive(Debug, Clone)]
pub enum DataError {
    /// The columns disagree with the schema: a record of another width, a kind the cells of a
    /// column violate, or parts of a table that do not fit together.
    SchemaMismatch { reason: String },
    /// The source could not be opened, decoded or read (delimited rows, their widths included,
    /// Parquet, Arrow batches and dictionaries, an unknown file extension).
    ParseError { reason: String },
    /// Internal bookkeeping failed: a categorical code outside its levels, or cells that do not
    /// fill the table.
    EncodingFailure { reason: String },
    /// The source has no columns or no rows, or an empty field where a value is required.
    EmptyInput { reason: String },
    /// A value or type no encoder reads, such as an unsupported Arrow type or a categorical code
    /// outside the declared levels. A missing, non-finite or unseen cell of a column the model
    /// reads is [`DataError::InvalidCell`].
    InvalidValue { reason: String },
    /// One cell of a column the model reads cannot be encoded. It has fields so that front ends
    /// route it by variant, not by message.
    InvalidCell {
        /// The column holding the cell.
        column: String,
        /// The 1-based data row.
        row: usize,
        problem: CellProblem,
        /// The data file, when the table was read from one.
        source: Option<String>,
    },
    /// A column of a complete table cannot identify a model effect, or has a duplicate name.
    DegenerateColumn { column: String, problem: String },
    /// A formula or a call names a column the data do not have. It has fields so that the Python
    /// boundary can raise `gamfit.errors.ColumnNotFoundError` with them as attributes.
    ColumnNotFound {
        /// As the user wrote it.
        name: String,
        /// Which slot named it (`"response"`, `"entry"`, `"exit"`); `None` for a bare term.
        role: Option<String>,
        /// The headers of the input table, in its order.
        available: Vec<String>,
        /// Headers that contain the name or are contained in it, or share a prefix of three or
        /// more characters, whatever their case; sorted.
        similar: Vec<String>,
        /// The only header contains a tab or a semicolon: the file probably has another separator
        /// than its extension says.
        tsv_hint: bool,
    },
}

/// Why a cell of [`DataError::InvalidCell`] cannot be encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CellProblem {
    /// A missing, NaN or infinite value in a numeric column.
    NonFinite,
    /// A missing label in a categorical column; it is not a level.
    MissingLevel,
    /// A label the training data never had.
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

    /// Attach the source file to an error of loading a table: beside the fields of an invalid
    /// cell, inside the reason of the others. Column errors name their column and stay as they
    /// are.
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

    /// What the user can do about the failure, when there is something. Every front end prints
    /// it beside the error.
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

    /// The category front ends classify the failure by. A missing column is a defect of the
    /// request, an encoding failure one of the engine, and every other a property of the data.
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

    /// This refusal of new rows for a model that was fitted on `schema`. The rows have to bring
    /// the columns of `schema`, so one that is missing is their fault; a missing column that only
    /// an option names stays the fault of the call.
    #[must_use]
    pub fn for_fitted(self, schema: &DataSchema) -> Self {
        if let Self::ColumnNotFound { name, .. } = &self
            && schema.columns.iter().any(|column| column.name == *name)
        {
            return Self::SchemaMismatch { reason: self.to_string() };
        }
        self
    }

    /// `ColumnNotFound` for `name`, with the similar headers and the separator hint, from the
    /// table's column map.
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

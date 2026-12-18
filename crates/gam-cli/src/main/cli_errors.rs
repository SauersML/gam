use super::*;
use gam::ErrorCategory;
use gam::event_history::EventHistoryError;
use gam_inference::predict::conformal_routes::FullConformalError;
use gam_inference::predict::response_geometry::ResponseGeometryError;

pub(crate) type CliResult<T> = Result<T, CliError>;

/// What `gam` prints on stderr when a command fails. It ends with the exit code of `category`.
///
/// An error of the library brings its own category and advice, so the exit code and the `help:`
/// line are those of the Python exception. A text alone is a refusal of this program, such as two
/// flags that exclude each other or an output path that it can't write. Then the call is wrong,
/// which has the exit code of the argument parser.
#[derive(Debug, Error)]
#[error("{message}")]
pub(crate) struct CliError {
    message: String,
    advice: Option<String>,
    category: ErrorCategory,
}

impl CliError {
    fn new(message: String, category: ErrorCategory) -> Self {
        Self { message, advice: None, category }
    }

    /// A table that a command can't use.
    pub(crate) fn data(message: String) -> Self {
        Self::new(message, ErrorCategory::Data)
    }

    /// A defect of this program.
    pub(crate) fn internal(message: String) -> Self {
        Self::new(message, ErrorCategory::Internal)
    }

    pub(crate) fn advice(&self) -> Option<&str> {
        self.advice.as_deref()
    }

    pub(crate) fn error_category(&self) -> ErrorCategory {
        self.category
    }

    /// The same error with the step that failed before its message.
    pub(crate) fn context(self, step: &str) -> Self {
        Self { message: format!("{step}: {}", self.message), ..self }
    }
}

impl From<String> for CliError {
    fn from(message: String) -> Self {
        Self::new(message, ErrorCategory::Formula)
    }
}

impl From<&str> for CliError {
    fn from(message: &str) -> Self {
        Self::from(message.to_string())
    }
}

impl From<gam::inference::formula_dsl::FormulaDslError> for CliError {
    fn from(error: gam::inference::formula_dsl::FormulaDslError) -> Self {
        Self::from(error.to_string())
    }
}

impl From<gam::data::DataError> for CliError {
    fn from(error: gam::data::DataError) -> Self {
        Self { advice: error.advice(), ..Self::new(error.to_string(), error.error_category()) }
    }
}

impl From<WorkflowError> for CliError {
    fn from(error: WorkflowError) -> Self {
        Self { advice: error.advice(), ..Self::new(error.to_string(), error.error_category()) }
    }
}

impl From<gam::estimate::EstimationError> for CliError {
    fn from(error: gam::estimate::EstimationError) -> Self {
        Self { advice: error.advice(), ..Self::new(error.to_string(), error.error_category()) }
    }
}

impl From<gam::inference::model::FittedModelError> for CliError {
    fn from(error: gam::inference::model::FittedModelError) -> Self {
        Self::new(error.to_string(), error.error_category())
    }
}

impl From<gam_problem::saved_model::SavedModelError> for CliError {
    fn from(error: gam_problem::saved_model::SavedModelError) -> Self {
        Self::new(error.to_string(), error.error_category())
    }
}

impl From<EventHistoryError> for CliError {
    fn from(error: EventHistoryError) -> Self {
        let category = match error {
            EventHistoryError::InvalidInput { .. } => ErrorCategory::Formula,
            EventHistoryError::NumericalFailure { .. }
            | EventHistoryError::ReferenceStep { .. }
            | EventHistoryError::Fit { .. } => ErrorCategory::Convergence,
        };
        Self::new(error.to_string(), category)
    }
}

impl From<FullConformalError> for CliError {
    fn from(error: FullConformalError) -> Self {
        let category = match error {
            FullConformalError::PriorWeights { .. } | FullConformalError::Unsupported(_) => {
                ErrorCategory::Formula
            }
            FullConformalError::Failed(_) => ErrorCategory::Data,
        };
        Self::new(error.to_string(), category)
    }
}

impl From<ResponseGeometryError> for CliError {
    fn from(error: ResponseGeometryError) -> Self {
        match error {
            ResponseGeometryError::Invalid(message) => Self::from(message),
            ResponseGeometryError::Fit(error) => Self::from(error),
            ResponseGeometryError::Engine(error) => Self::from(error),
            ResponseGeometryError::Saved(error) => Self::from(error),
        }
    }
}

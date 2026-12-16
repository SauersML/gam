//! [`Model`]: fit a formula, save the model, load it again.

use std::path::Path;

use gam_data::EncodedDataset;
use gam_models::fit_orchestration::{FitConfig, WorkflowError, is_multinomial_family_name};
use gam_models::inference::model::{FittedModel, FittedModelError};
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::multinomial::{
    MultinomialFitRequest, MultinomialModelEnvelope, MultinomialSavedModel,
    fit_penalized_multinomial_formula, is_saved_multinomial,
};

/// A fitted model. The command line, the Python package and Rust callers all
/// fit, save and load through this type, so one request gives one model.
///
/// ```
/// use gam::{FitConfig, Model, encode_recordswith_inferred_schema};
///
/// let rows = (0..60)
///     .map(|i| {
///         let x = f64::from(i) / 59.0;
///         let y = (6.0 * x).sin() + 0.1 * f64::from(i * 7 % 5);
///         csv::StringRecord::from(vec![x.to_string(), y.to_string()])
///     })
///     .collect();
/// let data = encode_recordswith_inferred_schema(vec!["x".into(), "y".into()], rows)?;
/// let model = Model::fit("y ~ s(x)", &data, &FitConfig::default())?;
/// let again = Model::from_bytes(&model.to_bytes()?)?;
/// assert_eq!(again.formula(), "y ~ s(x)");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub enum Model {
    /// Every family except multinomial.
    Formula(FittedModel),
    /// A softmax model of a response with three or more classes.
    Multinomial(MultinomialSavedModel),
}

impl Model {
    /// Fit `formula` to `data`. `config` names the family and every other setting.
    pub fn fit(
        formula: &str,
        data: &EncodedDataset,
        config: &FitConfig,
    ) -> Result<Self, WorkflowError> {
        crate::init_parallelism();
        if config
            .family
            .as_deref()
            .is_some_and(is_multinomial_family_name)
        {
            return fit_penalized_multinomial_formula(&MultinomialFitRequest::new(
                data, formula, config,
            ))
            .map(Self::Multinomial)
            .map_err(|error| WorkflowError::Fit(error.into()));
        }
        fit_formula_to_payload(formula.to_string(), data, config)
            .map(|payload| Self::Formula(FittedModel::from_payload(payload)))
    }

    /// The fitted formula, with an automatic `.` term written out.
    pub fn formula(&self) -> &str {
        match self {
            Self::Formula(model) => &model.formula,
            Self::Multinomial(model) => &model.formula,
        }
    }

    /// Where the fitted model differs from the literal request.
    pub fn notes(&self) -> &[String] {
        match self {
            Self::Formula(model) => &model.inference_notes,
            Self::Multinomial(model) => &model.inference_notes,
        }
    }

    /// The model as a saved document.
    pub fn to_bytes(&self) -> Result<Vec<u8>, FittedModelError> {
        match self {
            Self::Formula(model) => model.to_saved_bytes(),
            Self::Multinomial(model) => MultinomialModelEnvelope::new(model.clone())
                .and_then(|envelope| envelope.to_json_bytes())
                .map_err(corrupt),
        }
    }

    /// Read a saved document of either kind.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FittedModelError> {
        if is_saved_multinomial(bytes) {
            return MultinomialModelEnvelope::from_json_bytes(bytes)
                .map(|envelope| Self::Multinomial(envelope.saved))
                .map_err(corrupt);
        }
        FittedModel::from_saved_bytes(bytes).map(Self::Formula)
    }

    /// Write the model to `path`. A failed write leaves an existing file whole.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), FittedModelError> {
        gam_problem::saved_model::write_saved_model(path.as_ref(), &self.to_bytes()?)
            .map_err(corrupt)
    }

    /// Read the model saved at `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FittedModelError> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|error| corrupt(format!("failed to read model '{}': {error}", path.display())))?;
        Self::from_bytes(&bytes)
            .map_err(|error| error.with_context(&format!("failed to parse model '{}'", path.display())))
    }
}

fn corrupt(reason: impl ToString) -> FittedModelError {
    FittedModelError::PayloadCorrupt {
        reason: reason.to_string(),
    }
}

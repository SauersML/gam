//! What a formula describes on a table, found without a fit.

use super::ctn::structural_inputs;
use super::model::{JOINT_EXPECTILE_FAMILY_TAG, expectile_display_name, survival_names};
use crate::fit_orchestration::{
    FitConfig, FitFailure, FitRequest, WorkflowError, drop_zero_weight_rows,
    expand_automatic_fit_formula, expectile_levels_for_config, expectile_noise_formula,
    is_multinomial_family_name, materialize_structural,
};
use crate::multinomial::{MultinomialFitRequest, penalized_multinomial_formula_parts};
use crate::survival::construction::SurvivalLikelihoodMode;
use gam_data::EncodedDataset;
use gam_problem::types::inverse_link_to_binomial_spec;
use gam_terms::inference::formula_dsl::formula_response_column;
use serde::Serialize;

/// The model that a fit would give.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FormulaValidation {
    /// The formula, with the columns that an automatic `.` term stands for.
    pub formula: String,
    pub family_name: String,
    pub model_class: &'static str,
    /// `None` for a response of several columns, as in `Surv(...)`.
    pub response_column: Option<String>,
    pub columns: Vec<String>,
    /// The number of rows with a weight above zero.
    pub n_rows: usize,
}

/// Builds the request of a fit, with its designs, and stops there. What this refuses, a fit
/// refuses before its first iteration, with the same error.
pub fn validate_formula(
    formula: &str,
    data: &EncodedDataset,
    config: &FitConfig,
) -> Result<FormulaValidation, WorkflowError> {
    let data = &*drop_zero_weight_rows(data, config)?;
    let formula = expand_automatic_fit_formula(formula, data, config)?.formula;
    let (family_name, model_class) = fitted_names(&formula, data, config)?;
    Ok(FormulaValidation {
        response_column: formula_response_column(&formula),
        formula,
        family_name,
        model_class,
        columns: data.headers.clone(),
        n_rows: data.values.nrows(),
    })
}

/// The family and the class of the model, once its request has been built.
fn fitted_names(
    formula: &str,
    data: &EncodedDataset,
    config: &FitConfig,
) -> Result<(String, &'static str), WorkflowError> {
    if config.family.as_deref().is_some_and(is_multinomial_family_name) {
        let request = MultinomialFitRequest::new(data, formula, config);
        penalized_multinomial_formula_parts(&request).map_err(FitFailure::from)?;
        return Ok(("multinomial".to_string(), "multinomial"));
    }
    if config.ctn_stage1.is_some() || config.frozen_ctn.is_some() {
        let (outcome_data, outcome_config) = structural_inputs(formula, data, config)?;
        return fitted_names(formula, &outcome_data, &outcome_config);
    }
    if let Some(levels) = expectile_levels_for_config(config)? {
        // The fits inside an expectile fit are Gaussian: of the location, or of the location and
        // the scale for several levels.
        let mut working = FitConfig {
            family: Some("gaussian".to_string()),
            link: Some("identity".to_string()),
            expectile_tau: None,
            ..config.clone()
        };
        let family = match levels.as_slice() {
            [tau] => expectile_display_name(*tau),
            _ => {
                working.noise_formula = Some(expectile_noise_formula(formula, config)?);
                JOINT_EXPECTILE_FAMILY_TAG.to_string()
            }
        };
        return Ok((family, fitted_names(formula, data, &working)?.1));
    }
    let (family, class) = match &materialize_structural(formula, data, config)?.request {
        FitRequest::Standard(request) => (request.family.pretty_name(), "standard"),
        FitRequest::GaussianLocationScale(_) => {
            ("gaussian-location-scale", "gaussian location-scale")
        }
        FitRequest::BinomialLocationScale(_) => {
            ("binomial-location-scale", "binomial location-scale")
        }
        FitRequest::DispersionLocationScale(request) => {
            (request.spec.kind.family_tag(), "dispersion location-scale")
        }
        FitRequest::SurvivalLocationScale(_) => {
            survival_names(SurvivalLikelihoodMode::LocationScale, 1)
        }
        FitRequest::SurvivalTransformation(request) => {
            let codes = request.spec.event_target.view();
            let causes = crate::survival::cause_count_from_event_codes(codes)
                .map_err(|error| FitFailure::raised(error.failure_category(), error.to_string()))?;
            survival_names(request.spec.likelihood_mode, causes)
        }
        FitRequest::BernoulliMarginalSlope(request) => {
            let likelihood = inverse_link_to_binomial_spec(&request.spec.base_link)
                .map_err(|error| error.to_string())?;
            (likelihood.pretty_name(), "bernoulli marginal-slope")
        }
        FitRequest::SurvivalMarginalSlope(_) => {
            survival_names(SurvivalLikelihoodMode::MarginalSlope, 1)
        }
        FitRequest::LatentSurvival(_) => survival_names(SurvivalLikelihoodMode::Latent, 1),
        FitRequest::LatentBinary(_) => survival_names(SurvivalLikelihoodMode::LatentBinary, 1),
        FitRequest::TransformationNormal(_) => {
            ("Transformation-normal", "transformation-normal")
        }
    };
    Ok((family.to_string(), class))
}

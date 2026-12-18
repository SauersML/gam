//! Library-side orchestration for posterior sampling from a saved model.
//!
//! The CLI's `gam sample` subcommand and the Python `Model.sample(...)` API
//! both call into [`sample_saved_model`], which dispatches on the saved
//! model's class (standard GLM, standard with link-wiggle, or survival) and
//! returns a fully-converged [`PosteriorSamples`] over the original coefficient
//! space. Gaussian identity standard models are sampled from the saved
//! closed-form posterior, conditioning on the training fit rather than any
//! prediction rows supplied by the caller.

use std::collections::HashMap;
use std::sync::Arc;

use faer::Side;
use ndarray::parallel::prelude::{IntoParallelIterator, ParallelIterator};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, Axis, concatenate, s};
use rand::SeedableRng;

use crate::draws::chain_stream_seed;
use crate::glm_posterior::{
    GlmFlatInputs, GlmPosterior, explicit_fit_hessian_for_whitening,
};
use crate::linear_exposure::LinearExposure;
use crate::truncated_gaussian::{
    GaussianReference, LogDensity, sample_reflective_hmc, standard_normal,
};
pub use crate::draws::{CHAINS, PosteriorSampler, PosteriorSamples, SamplingConfig};
use gam_solve::model_types::InferenceCovarianceMode;
use crate::formula_dsl::parse_formula;
use crate::model::{
    FittedModel as SavedModel, PredictModelClass, load_survival_time_basis_config_from_model,
};
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh, fast_atv};
use gam_linalg::triangular::{
    back_substitution_lower_transpose_matrix, forward_substitution_lower_matrix,
};
use gam_models::survival::construction::{
    SurvivalBaselineConfig, SurvivalBaselineTarget, SurvivalLikelihoodMode,
    build_survival_time_basis, build_survival_time_offsets_for_likelihood,
    center_survival_time_designs_at_anchor, evaluate_survival_time_basis_row,
    normalize_survival_time_pair, resolved_survival_time_basis_config_from_build,
};
use gam_models::survival::predict::{
    FittedSurvivalRows, SurvivalPredictEstimand, SurvivalPredictRequest,
    fit_result_from_saved_model_for_prediction, fitted_survival_rows,
    require_saved_survival_likelihood_mode,
    resolve_saved_survival_time_columns, resolve_termspec_for_prediction,
    saved_baseline_timewiggle_components, saved_survival_runtime_baseline_config,
};
use gam_models::survival::{
    LatentSurvivalPosterior, PenaltyBlock, PenaltyBlocks, SurvivalBaselineOffsets,
    SurvivalLocationScalePosterior, SurvivalMarginalSlopePosterior, SurvivalTimeCovarInputs,
    WorkingModelSurvival, covariate_penalty_blocks, survival_event_code_from_value,
};
use gam_models::fit_orchestration::drivers::BoundedTangent;
use gam_models::fit_orchestration::{FitFailure, WorkflowError};
use gam_models::gamlss::{LocationScalePosterior, SavedRows};
use gam_models::transformation_normal::TransformationNormalPosterior;
use gam_models::inference::model::FittedEstimator;
use gam_models::inference::predict_input::build_predict_input_for_model;
use gam_models::inference::model_payload_builders::RealizedRawPenaltyTopology;
use gam_models::wiggle::{
    CentredWarp, buildwiggle_block_input_from_orders, split_wiggle_penalty_orders,
};
use gam_solve::constrained_posterior::ConstrainedPosteriorGeometry;
use gam_solve::estimate::{UnifiedFitResult, validate_all_finite};
use gam_solve::pirls::LinearInequalityConstraints;
use gam_terms::smooth::build_term_collection_design;
use gam_terms::smooth::weighted_blockwise_penalty_sum;
use gam_terms::term_builder::resolve_role_col;

fn sampling_sqrt_covariance_scale(
    fit: &UnifiedFitResult,
    context: &str,
) -> Result<f64, FitFailure> {
    let scale = fit.coefficient_covariance_scale().map_err(|err| {
        FitFailure::input(format!(
            "{context}: cannot resolve coefficient-covariance scale: {err}"
        ))
    })?;
    if !(scale.is_finite() && scale > 0.0) {
        return Err(FitFailure::input(format!(
            "{context}: posterior sampling requires a finite strictly-positive coefficient-covariance scale, got {scale}"
        )));
    }
    Ok(scale.sqrt())
}

fn resolved_fit_dispersion(
    fit: &UnifiedFitResult,
    context: &str,
) -> Result<gam_problem::Dispersion, FitFailure> {
    if let Some(dispersion) = fit.dispersion() {
        return Ok(dispersion);
    }
    let family = fit.likelihood_family.as_ref().ok_or_else(|| {
        FitFailure::input(format!(
            "{context}: fit has no engine-level family and no scalar dispersion"
        ))
    })?;
    let invalid_scale = |err: gam_problem::InvalidLikelihoodScale| {
        FitFailure::input(format!("{context}: invalid fitted likelihood scale: {err}"))
    };
    let likelihood = gam_problem::GlmLikelihoodSpec::try_new(family.clone(), fit.likelihood_scale)
        .map_err(invalid_scale)?;
    let profiled_standard_deviation = matches!(
        likelihood.resolved_scale().map_err(invalid_scale)?,
        gam_problem::ResolvedLikelihoodScale::ProfiledGaussian
    )
    .then_some(fit.standard_deviation);
    gam_solve::estimate::dispersion_from_likelihood(&likelihood, profiled_standard_deviation)
        .map_err(|err| {
            FitFailure::from(err).context(format!("{context}: cannot resolve fitted dispersion"))
        })
}

/// Resolve the fitted prior-weights column for saved-model sampling.
///
/// The fit optimized a weighted likelihood; reconstructing the target with
/// unit weights samples a DIFFERENT posterior — an intercept-only Bernoulli
/// with `(y, w) = (1, 100), (0, 1)` has its weighted mode at `log 100`, not 0
/// (#2245 finding 16). `None` weight column means the fit was unweighted.
fn saved_prior_weights(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
) -> Result<Array1<f64>, WorkflowError> {
    match model.weight_column.as_deref() {
        Some(name) => {
            let idx = resolve_role_col(col_map, name, "weights")?;
            let w = data.column(idx).to_owned();
            if !w.iter().all(|v| v.is_finite() && *v >= 0.0) {
                return Err(WorkflowError::InvalidData {
                    column: name.to_string(),
                    problem: "holds the prior weights, which must be finite and not negative".to_string(),
                });
            }
            Ok(w)
        }
        None => Ok(Array1::ones(data.nrows())),
    }
}

/// Re-apply the offset the model was fit with so the posterior targets the
/// same `η = Xβ + offset` as the fit and predict paths. The diagnostic loader
/// keeps the saved offset column in the frame; dropping the offset silently
/// sampled the wrong target for any `--offset-column` GLM (#882, #2245
/// finding 16).
fn saved_offset(
    column: Option<&str>,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
) -> Result<Option<Array1<f64>>, WorkflowError> {
    match column {
        Some(name) => {
            let idx = resolve_role_col(col_map, name, "offset")?;
            Ok(Some(data.column(idx).to_owned()))
        }
        None => Ok(None),
    }
}

/// The offsets of the two predictors of a location-scale model, zero where the fit had none.
fn saved_offsets(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
) -> Result<[Array1<f64>; 2], WorkflowError> {
    let offset = |column: &Option<String>| -> Result<Array1<f64>, WorkflowError> {
        Ok(saved_offset(column.as_deref(), data, col_map)?
            .unwrap_or_else(|| Array1::zeros(data.nrows())))
    };
    Ok([offset(&model.offset_column)?, offset(&model.noise_offset_column)?])
}

/// The event type of each row of a survival model that was fitted to `causes` types, zero where
/// the row is censored.
fn saved_event_codes(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    causes: usize,
) -> Result<Array1<u8>, WorkflowError> {
    let name = model
        .survival_event
        .as_ref()
        .ok_or_else(|| FitFailure::input("survival model missing event column metadata"))?;
    let events = data
        .column(resolve_role_col(col_map, name, "event")?)
        .iter()
        .enumerate()
        .map(|(row, &value)| survival_event_code_from_value(value, row))
        .collect::<Result<Array1<u8>, _>>()
        .map_err(FitFailure::input)?;
    if let Some(code) = events.iter().find(|&&code| usize::from(code) > causes) {
        return Err(FitFailure::input(format!(
            "the event column has an event of type {code}, but the model was fitted to {causes}"
        ))
        .into());
    }
    Ok(events)
}

/// Draw from the coefficient posterior of a saved model.
///
/// Dispatches on `model.predict_model_class()`:
///
/// * `Standard`: Gaussian identity models use the exact saved
///   `N(mode, φ·H⁻¹)` posterior, where `mode`, `φ`, and `H` all come from the
///   training fit. Every other standard GLM runs Hamiltonian Monte Carlo on its
///   exact posterior, split around the saved mode and curvature, at the fitted
///   smoothing parameters and dispersion ([`crate::glm_posterior`]), inside the
///   constraints of the fit, with a `bounded()` coefficient as its logit, and together with
///   the coefficients of a learned link.
/// * `Survival`: a Royston-Parmar or Weibull fit runs reflective HMC on its exact
///   posterior, inside the cone its time coefficients were fitted on, once for each
///   event type. So do a location-scale, a latent and a marginal-slope fit on their own. A
///   marginal slope with several scores draws the Laplace posterior.
/// * Location-scale models run the same sampler on their exact posterior, with the
///   coefficients of a link wiggle inside their constraints.
/// * Transformation-normal models run it on theirs, inside the cone where the transformation
///   rises.
/// * Bernoulli marginal-slope models run it on theirs, with the law of the score that the fit
///   used, inside the cone where a warp of the score or a deviation of the link rises.
pub fn sample_saved_model(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &SamplingConfig,
) -> Result<PosteriorSamples, WorkflowError> {
    // Every model class refuses the same draw counts, before any sampler runs (#399).
    cfg.validate()?;
    match model.predict_model_class() {
        PredictModelClass::Survival => {
            sample_survival(model, data, col_map, training_headers, cfg)
        }
        PredictModelClass::Standard => {
            sample_standard(model, data, col_map, training_headers, cfg)
        }
        PredictModelClass::GaussianLocationScale
        | PredictModelClass::BinomialLocationScale
        | PredictModelClass::DispersionLocationScale => {
            sample_location_scale(model, data, col_map, training_headers, cfg)
        }
        PredictModelClass::BernoulliMarginalSlope => {
            sample_marginal_slope(model, data, col_map, training_headers, cfg)
        }
        PredictModelClass::TransformationNormal => {
            sample_transformation_normal(model, data, col_map, training_headers, cfg)
        }
    }
}

/// Refuse Gaussian draws for a fit that withheld its covariance, with the fit's own
/// reason. The penalised Hessian it still carries gives back exactly what it declined:
/// a spread without the uncertainty the fit could not account for, and nothing in the
/// draws would say so (gam#2985).
fn refuse_withheld_covariance(
    fit: &UnifiedFitResult,
    rationale: &str,
) -> Result<(), FitFailure> {
    match fit.artifacts.covariance_declined.as_ref() {
        Some(declined) => {
            Err(FitFailure::input(format!("{rationale}: {}", declined.explain())))
        }
        None => Ok(()),
    }
}

/// Draw iid samples from the fit's PUBLISHED Gaussian posterior
/// approximation `N(mode, V)`, where `V` is the smoothing-corrected `Vp`
/// whenever the fit carries one and the conditional `Vb = cov_scale·H⁻¹`
/// otherwise — the same choice `summary()` and the default
/// `predict(interval=...)` make, so one fitted object publishes one
/// posterior (gam#2777).
///
/// With `Vp = L Lᵀ` the draw is `mode + L ε`; with only the penalised
/// Hessian `H = L Lᵀ` it is `mode + √cov_scale · L⁻ᵀ ε`. Either way the
/// finite-sample mean / std converge to `(mode, diag(V)^{1/2})`, and the
/// result records which `V` was used.
///
/// `rationale` is a short label appearing in error messages so callers
/// can tell which class it was. We mark `rhat = 1.0`
/// and `ess = n_total` because the draws are iid by construction.
pub(crate) fn sample_normal_approximation(
    model: &SavedModel,
    cfg: &SamplingConfig,
    rationale: &'static str,
) -> Result<PosteriorSamples, WorkflowError> {
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    refuse_withheld_covariance(&fit, rationale)?;
    let mut mode = fit.beta.clone();
    if let Some(shift) = fit.posterior_shift()? {
        mode += shift;
    }
    let p = mode.len();
    if p == 0 {
        return Err(FitFailure::input(format!(
            "{rationale}: cannot sample from an empty coefficient vector"
        ))
        .into());
    }
    // The draws must describe the SAME posterior that `summary()` and the
    // default `predict(interval=...)` publish (gam#2777). A REML fit with a
    // smoothing correction publishes `Vp = Vb + J·Var(ρ̂)·Jᵀ`; drawing from
    // the ρ̂-conditional `Vb = cov_scale·H⁻¹` instead put the posterior SDs up
    // to 43% below the SEs printed for the same coefficients. So: when the
    // fit carries the corrected covariance, factor it directly (`Vp = L Lᵀ`,
    // draw `mode + L ε`; the coefficient-covariance scale is already inside
    // `Vp`). Otherwise factor the PUBLISHED conditional `Vb` the same way:
    // it is the matrix `summary()` prices its conditional SEs from, it
    // already carries the dispersion and the coefficient gauge, and it is
    // what a custom-family fit (location-scale, marginal-slope) stores
    // instead of an engine-level family — asking such a fit for a scalar
    // covariance scale is asking the wrong question, and refusing on it
    // made every `sample()` on those classes die. Only a fit that persists
    // neither matrix falls back to rebuilding `Vb = cov_scale·H⁻¹` from the
    // penalised Hessian. Either way the provenance is stamped on the result.
    let published = |covariance: &Array2<f64>, source: InferenceCovarianceMode| {
        let label = source.as_str();
        if covariance.dim() != (p, p) {
            return Err(FitFailure::input(format!(
                "{rationale}: {label} covariance is {:?}, expected {p}x{p}",
                covariance.dim()
            )));
        }
        let factor = covariance.cholesky(Side::Lower).map_err(|err| {
            FitFailure::numerical(format!(
                "{rationale}: Cholesky factorisation of the {label} covariance failed: {err:?}"
            ))
        })?;
        Ok((factor.lower_triangular(), source))
    };
    // Under a curved link the draws are those of the posterior's nearest normal.
    let nearest = fit.nearest_normal().map(|nearest| {
        [&nearest.corrected, &nearest.conditional]
            .map(|root| root.as_ref().map(|root| root.dot(&root.t())))
    });
    let covariances = match &nearest {
        Some([corrected, conditional]) => (corrected.as_ref(), conditional.as_ref()),
        None => (fit.beta_covariance_corrected(), fit.beta_covariance()),
    };
    let (coloring, covariance) = match covariances {
        (Some(corrected), _) => published(corrected, InferenceCovarianceMode::SmoothingCorrected)?,
        (None, Some(conditional)) => published(conditional, InferenceCovarianceMode::Conditional)?,
        (None, None) => {
            let h = fit.penalized_hessian().ok_or_else(|| {
                FitFailure::input(format!(
                    "{rationale}: the fit saved neither a covariance nor the penalised Hessian; \
                     refit the model"
                ))
            })?;
            // `penalized_hessian` is stored unscaled. To draw Laplace
            // approximations of `N(mode, cov_scale·H⁻¹)` the draw is
            // `√cov_scale · L⁻ᵀ ε` (so `Var(L⁻ᵀ ε) = H⁻¹`), where
            // `cov_scale` is the *coefficient-covariance* scale the fit uses
            // for `Vb` — exactly the quantity `summary()`'s conditional Wald
            // SE is built from. This is `σ̂²` for a profiled Gaussian and
            // `1.0` for every family whose IRLS working weight already folds
            // the dispersion / full Fisher information into the stored `H`
            // (Binomial / Poisson / Gamma / Beta / Negative-Binomial /
            // Tweedie), so `Vb = H⁻¹` needs no extra dispersion factor. Using
            // the dispersion's `√φ` here instead would double-count the
            // dispersion for Beta, whose `dispersion()` is `Known(1/(1+φ))`
            // even though its `cov_scale` is `1.0`, shrinking every posterior
            // SD by `√(1/(1+φ))` (gam#1722). Like the sibling
            // bounded-coefficient path (gam#1514).
            let sqrt_cov_scale = sampling_sqrt_covariance_scale(&fit, rationale)?;
            if h.nrows() != p || h.ncols() != p {
                return Err(FitFailure::input(format!(
                    "{rationale}: penalised Hessian is {}x{}, expected {}x{}",
                    h.nrows(),
                    h.ncols(),
                    p,
                    p
                ))
                .into());
            }
            let chol = h.cholesky(Side::Lower).map_err(|err| {
                FitFailure::numerical(format!(
                    "{rationale}: Cholesky factorisation of the penalised Hessian failed: {err:?}"
                ))
            })?;
            let lower = chol.lower_triangular();
            // A squared pivot within the rounding of the sum it was subtracted
            // from is a direction the data and the penalty leave free. Its
            // variance is unbounded, not a quotient of that rounding.
            if let Some(free) = lower.rows().into_iter().enumerate().position(|(i, row)| {
                row[i] * row[i] <= p as f64 * f64::EPSILON * row.dot(&row)
            }) {
                return Err(FitFailure::input(format!(
                    "{rationale}: the penalised Hessian does not determine coefficient {free} \
                     given the ones before it, so the posterior has no finite spread along it"
                ))
                .into());
            }
            let root =
                back_substitution_lower_transpose_matrix(&lower, &Array2::eye(p)) * sqrt_cov_scale;
            (root, InferenceCovarianceMode::Conditional)
        }
    };

    let n_total = cfg.n_samples.saturating_mul(CHAINS);
    let mut normals = Array2::<f64>::zeros((n_total, p));
    for (chain, mut rows) in normals
        .axis_chunks_iter_mut(Axis(0), cfg.n_samples)
        .enumerate()
    {
        let mut rng = rand::rngs::StdRng::seed_from_u64(chain_stream_seed(
            cfg.seed,
            chain,
            0xA0B7_6C5D_E431_298F,
        ));
        rows.mapv_inplace(|_| standard_normal(&mut rng));
    }
    let samples = normals.dot(&coloring.t()) + &mode;

    Ok(PosteriorSamples::independent(samples, covariance))
}

/// The cone a fit was held to, if it has one.
///
/// The fit's own record decides. What the model declares says when that record is missing:
/// draws that ignored the cone would leave it, and a warped link that decreases, say, is not
/// a model the fit could have produced (#2438, #2536).
fn saved_cone<'a>(
    model: &SavedModel,
    fit: &'a UnifiedFitResult,
) -> Result<Option<&'a ConstrainedPosteriorGeometry>, FitFailure> {
    let saved = fit.geometry.as_ref().and_then(|geometry| geometry.constrained_posterior.as_ref());
    let declared = model.has_link_wiggle()
        || model.resolved_termspec.as_ref().is_some_and(|spec| {
            spec.linear_terms
                .iter()
                .any(|term| term.coefficient_min.is_some() || term.coefficient_max.is_some())
                || spec.smooth_terms.iter().any(|term| !term.shape.is_none())
        });
    if declared && saved.is_none() {
        return Err(FitFailure::input(
            "the model constrains its coefficients but its fit saved no posterior cut to the \
             constraints, and draws that ignore them would leave them; refit the model",
        ));
    }
    Ok(saved)
}

/// Draws for a model class without an exact sampler: from the normal approximation of its
/// posterior, cut to the cone of the fit where it has one.
fn sample_approximation(
    model: &SavedModel,
    cfg: &SamplingConfig,
    rationale: &'static str,
) -> Result<PosteriorSamples, WorkflowError> {
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    match saved_cone(model, &fit).map_err(|failure| failure.context(rationale))? {
        Some(_) => sample_saved_posterior(&fit, cfg, None),
        None => sample_normal_approximation(model, cfg, rationale),
    }
}

/// Draws of a location-scale model that is no survival model from its own likelihood.
///
/// Two kinds of fit stay with the approximation. One armed its Jeffreys prior, a term the density
/// does not have. The other holds joint expectiles, whose Gaussian likelihood is only a working one.
fn sample_location_scale(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &SamplingConfig,
) -> Result<PosteriorSamples, WorkflowError> {
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    if *model.estimator() != FittedEstimator::Likelihood
        || fit.artifacts.jeffreys_arming_evidence.is_some()
    {
        return sample_approximation(model, cfg, "location-scale posterior");
    }
    saved_cone(model, &fit).map_err(|failure| failure.context("location-scale posterior"))?;
    let rows = saved_rows(model, data, col_map, training_headers)?;
    let posterior = LocationScalePosterior::of_saved(model, rows)
        .map_err(|reason| FitFailure::input(format!("location-scale posterior: {reason}")))?;
    let chain = || -> LogDensity<'_> {
        Box::new(|beta, gradient| posterior.log_density(beta, gradient))
    };
    sample_saved_posterior(&fit, cfg, Some(&chain))
}

/// Draws of a transformation-normal model from its own likelihood.
fn sample_transformation_normal(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &SamplingConfig,
) -> Result<PosteriorSamples, WorkflowError> {
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    let rows = saved_rows(model, data, col_map, training_headers)?;
    let posterior = TransformationNormalPosterior::of_saved(model, rows)
        .map_err(|reason| {
            FitFailure::input(format!("transformation-normal posterior: {reason}"))
        })?;
    let chain = || -> LogDensity<'_> {
        Box::new(|beta, gradient| posterior.log_density(beta, gradient))
    };
    sample_saved_posterior(&fit, cfg, Some(&chain))
}

/// Draws of a Bernoulli marginal-slope model from its own likelihood. A fit that armed its
/// Jeffreys prior stays with the approximation, since the density has no such term.
fn sample_marginal_slope(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &SamplingConfig,
) -> Result<PosteriorSamples, WorkflowError> {
    const CONTEXT: &str = "marginal-slope posterior";
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    if fit.artifacts.jeffreys_arming_evidence.is_some() {
        return sample_approximation(model, cfg, CONTEXT);
    }
    saved_cone(model, &fit).map_err(|failure| failure.context(CONTEXT))?;
    let rows = saved_rows(model, data, col_map, training_headers)?;
    let input = build_predict_input_for_model(
        model,
        data,
        col_map,
        training_headers,
        &rows.offset,
        &rows.offset_noise,
        model.noise_offset_column.is_some(),
    )?;
    let posterior = model
        .bernoulli_marginal_slope_predictor()
        .map_err(FitFailure::input)?
        .saved_posterior(&fit, &input, &rows.response, &rows.prior_weights)
        .map_err(|error| FitFailure::from(error).context(CONTEXT))?;
    let chain = || -> LogDensity<'_> { Box::new(posterior.log_density()) };
    sample_saved_posterior(&fit, cfg, Some(&chain))
}

/// What the likelihood of a saved model reads from its training rows.
fn saved_rows<'a>(
    model: &SavedModel,
    data: ArrayView2<'a, f64>,
    col_map: &'a HashMap<String, usize>,
    training_headers: Option<&'a Vec<String>>,
) -> Result<SavedRows<'a>, WorkflowError> {
    let response = parse_formula(&model.formula)?.response;
    let response = data.column(resolve_role_col(col_map, &response, "response")?).to_owned();
    let [offset, offset_noise] = saved_offsets(model, data, col_map)?;
    Ok(SavedRows {
        data,
        col_map,
        training_headers,
        response,
        prior_weights: saved_prior_weights(model, data, col_map)?,
        offset,
        offset_noise,
    })
}

/// Draws of a location-scale survival model from its own likelihood. A fit that armed its Jeffreys
/// prior stays with the approximation, since the density has no such term.
fn sample_survival_location_scale(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &SamplingConfig,
) -> Result<PosteriorSamples, WorkflowError> {
    const CONTEXT: &str = "location-scale survival posterior";
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    if fit.artifacts.jeffreys_arming_evidence.is_some() {
        return sample_approximation(model, cfg, CONTEXT);
    }
    saved_cone(model, &fit).map_err(|failure| failure.context(CONTEXT))?;
    let posterior = survival_location_scale_posterior(model, data, col_map, training_headers)
        .map_err(|error| FitFailure::from(error).context(CONTEXT))?;
    let chain = || -> LogDensity<'_> {
        Box::new(|beta, gradient| posterior.log_density(beta, gradient))
    };
    sample_saved_posterior(&fit, cfg, Some(&chain))
}

fn survival_location_scale_posterior(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
) -> Result<SurvivalLocationScalePosterior, WorkflowError> {
    let rows = saved_survival_rows(model, data, col_map, training_headers)?;
    let events = saved_event_codes(model, data, col_map, 1)?.mapv(f64::from);
    let weights = saved_prior_weights(model, data, col_map)?;
    SurvivalLocationScalePosterior::of_saved(model, rows, events, weights)
        .map_err(|reason| FitFailure::input(reason).into())
}

/// Draws of a latent survival model from its own likelihood. A fit that armed its Jeffreys prior
/// stays with the approximation, since the density has no such term.
fn sample_latent_survival(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &SamplingConfig,
) -> Result<PosteriorSamples, WorkflowError> {
    const CONTEXT: &str = "latent survival posterior";
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    if fit.artifacts.jeffreys_arming_evidence.is_some() {
        return sample_approximation(model, cfg, CONTEXT);
    }
    saved_cone(model, &fit).map_err(|failure| failure.context(CONTEXT))?;
    let rows = saved_survival_rows(model, data, col_map, training_headers)?;
    let events = saved_event_codes(model, data, col_map, 1)?;
    let weights = saved_prior_weights(model, data, col_map)?;
    let posterior = LatentSurvivalPosterior::of_saved(model, rows, events, weights)
        .map_err(|reason| FitFailure::input(format!("{CONTEXT}: {reason}")))?;
    let chain = || -> LogDensity<'_> {
        Box::new(|beta, gradient| posterior.log_density(beta, gradient))
    };
    sample_saved_posterior(&fit, cfg, Some(&chain))
}

/// Draws of a marginal-slope survival model from its own likelihood.
///
/// Two kinds of fit stay with the approximation. One armed its Jeffreys prior, a term the density
/// does not have. The other is anchored on the joint law of several scores, and its rows are not
/// rebuilt from a saved model (#2929).
fn sample_survival_marginal_slope(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &SamplingConfig,
) -> Result<PosteriorSamples, WorkflowError> {
    const CONTEXT: &str = "survival marginal-slope posterior";
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    if fit.artifacts.jeffreys_arming_evidence.is_some()
        || model.survival_marginal_slope_joint_latent_law.is_some()
    {
        return sample_approximation(model, cfg, CONTEXT);
    }
    saved_cone(model, &fit).map_err(|failure| failure.context(CONTEXT))?;
    let rows = saved_survival_rows(model, data, col_map, training_headers)?;
    let events = saved_event_codes(model, data, col_map, 1)?.mapv(f64::from);
    let weights = saved_prior_weights(model, data, col_map)?;
    let posterior = SurvivalMarginalSlopePosterior::of_saved(model, rows, &events, &weights)
        .map_err(|reason| FitFailure::input(format!("{CONTEXT}: {reason}")))?;
    let chain = || -> LogDensity<'_> {
        Box::new(|beta, gradient| posterior.log_density(beta, gradient))
    };
    sample_saved_posterior(&fit, cfg, Some(&chain))
}

/// The rows on which the likelihood of a saved survival model stands.
fn saved_survival_rows(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
) -> Result<FittedSurvivalRows, WorkflowError> {
    let [primary_offset, noise_offset] = saved_offsets(model, data, col_map)?;
    fitted_survival_rows(&SurvivalPredictRequest {
        model,
        data,
        col_map,
        training_headers,
        primary_offset: &primary_offset,
        noise_offset: &noise_offset,
        time_grid: None,
        with_uncertainty: false,
        estimand: SurvivalPredictEstimand::Plugin,
    })
    .map_err(WorkflowError::from)
}

fn sample_standard(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &SamplingConfig,
) -> Result<PosteriorSamples, WorkflowError> {
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    let saved_spec = model.resolved_termspec.as_ref().ok_or_else(|| {
        FitFailure::input(
            "standard posterior sampling requires a frozen fitted term specification; refit",
        )
    })?;
    let has_bounded = saved_spec.has_bounded_linear_terms();
    let cone = saved_cone(model, &fit)
        .map_err(|failure| failure.context("standard constrained-coefficient posterior"))?;
    let constrained = cone.is_some();
    let is_gaussian = model.likelihood().is_gaussian_identity();
    let is_normal = is_gaussian && !has_bounded && !constrained;
    // Everything but the plain normal draws from the Gaussian working likelihood's own
    // posterior (its Hessian, or its log density). An expectile fit has no such likelihood:
    // its coefficient uncertainty is the published Newey–Powell sandwich, which only the
    // normal draws read.
    if let gam_models::inference::model::FittedEstimator::Expectile { tau } = model.estimator()
        && !is_normal
    {
        return Err(format!(
            "expectile(tau={tau}) posterior sampling draws from the published sandwich \
             covariance, which has no inequality-truncated or bounded-coefficient sampler; \
             this fit's constrained coefficients would be drawn from the Gaussian working \
             likelihood instead"
        )
        .into());
    }
    if is_normal {
        return sample_normal_approximation(model, cfg, "standard gaussian posterior");
    }
    // The quadratic expansion of a Gaussian posterior is the posterior.
    if constrained && is_gaussian && !has_bounded {
        return sample_saved_posterior(&fit, cfg, None);
    }

    let parsed = parse_formula(&model.formula)?;
    let y_col = resolve_role_col(col_map, &parsed.response, "response")?;
    let y = data.column(y_col).to_owned();
    let spec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let design = build_term_collection_design(data, &spec)
        .map_err(|e| FitFailure::from(e).context("failed to build term collection design"))?;

    // Its exact posterior over the raw design, under the same prior weights the fit optimized
    // (#2245 finding 16).
    let weights = saved_prior_weights(model, data, col_map)?;
    let dense_design_hmc = design
        .design
        .try_to_dense_governed("saved standard model HMC design")
        .map_err(FitFailure::input)?;
    let link = model.saved_link_wiggle()?;
    let knots = link.as_ref().map(|link| Array1::from_vec(link.knots.clone()));
    let degree = link.as_ref().map(|link| link.degree);
    let warp = match (&knots, degree) {
        (Some(knots), Some(degree)) => {
            Some(CentredWarp::new(knots, degree).map_err(FitFailure::input)?)
        }
        _ => None,
    };
    let topology = RealizedRawPenaltyTopology::from_standard_fit(
        &design,
        knots.as_ref(),
        degree,
        model.linkwiggle_penalty_metadata.as_ref(),
    )
    .map_err(FitFailure::input)?;
    let p = topology.coefficient_dim;
    // The fit records the parameters it estimated (negative-binomial θ, beta φ,
    // Student-t σ and ν) on its own family; the model's family holds the fitted link.
    let mut likelihood = model.likelihood();
    likelihood.response = fit
        .likelihood_family
        .as_ref()
        .ok_or_else(|| {
            FitFailure::input("standard posterior sampling requires the fitted family; refit")
        })?
        .response
        .clone();
    if fit.beta.len() != p {
        return Err(FitFailure::input(format!(
            "standard sample: saved model has {} coefficients but rebuilt design has {} columns",
            fit.beta.len(),
            p,
        ))
        .into());
    }
    if fit.lambdas.len() != topology.penalties.len() {
        return Err(FitFailure::input(format!(
            "standard sample: saved model has {} lambdas but rebuilt design has {} penalties",
            fit.lambdas.len(),
            topology.penalties.len(),
        ))
        .into());
    }
    let penalty = weighted_blockwise_penalty_sum(&topology.penalties, &fit.lambdas.to_vec(), p);
    // The warp's penalties are matrix products, symmetric up to their rounding.
    let mut penalty = (&penalty + &penalty.t()) / 2.0;
    // The only penalty on a bounded coefficient is a ridge on its logit.
    let mode = cone.map_or(&fit.beta, |law| &law.mode);
    let bounded = BoundedTangent::new(&spec, design.intercept_range.end, mode, &fit.beta)
        .map_err(FitFailure::input)?;
    let mut ridges = Array1::<f64>::zeros(p);
    for column in bounded.columns() {
        ridges[column] = std::mem::take(&mut penalty[[column, column]]);
    }

    let saved_offset_vec = saved_offset(model.offset_column.as_deref(), data, col_map)?;
    let base_offset =
        saved_offset_vec.unwrap_or_else(|| Array1::<f64>::zeros(design.design.nrows()));
    let offset_vec = design
        .compose_offset(base_offset.view(), "saved standard model sampling")
        .map_err(FitFailure::from)?;
    let posterior = GlmPosterior::new(
        likelihood,
        GlmFlatInputs {
            x: &dense_design_hmc,
            y: y.view(),
            weights: weights.view(),
            penalty_matrix: penalty.view(),
            likelihood_scale: fit.likelihood_scale,
            dispersion: resolved_fit_dispersion(&fit, "saved standard model")?,
            firth_bias_reduction: fit.artifacts.firth_bias_reduction,
            offset: Some(offset_vec.view()),
            warp: warp.as_ref(),
        },
    )
    .map_err(FitFailure::input)?;
    if has_bounded {
        sample_bounded(&fit, cfg, &bounded, &ridges, &posterior)
    } else {
        sample_saved_posterior(&fit, cfg, Some(&|| posterior.log_density()))
    }
}

/// Carry the smoothing-parameter uncertainty into exact-likelihood draws
/// conditional on `ρ̂`, so `sample()` describes the same smoothing-corrected
/// posterior `summary()` and `predict(se=True)` publish for every family.
///
/// The draws target `π(β | ρ̂, y)`, whose Laplace covariance is the published
/// conditional `Vb`. The published corrected `V_c` integrates over `ρ`, to first
/// order `Vb + J V_ρ Jᵀ` or as an average over each smoothing parameter, which can
/// sit below `Vb` in directions where the curvature grows with `λ`. Every draw is
/// mapped through
///
/// ```text
///     β ↦ β̄ + T (β − β̄),   T = (V_c Vb⁻¹)^{1/2} = L (L⁻¹ V_c L⁻ᵀ)^{1/2} L⁻¹,   Vb = L Lᵀ,
/// ```
///
/// about the draws' own mean `β̄`. `T Vb Tᵀ = V_c`, so draws with covariance
/// `Vb` leave with covariance `V_c` in either direction of change, while the
/// exact conditional shape (skew, saturation) is carried through the linear map.
/// In coefficients `A β` the same formula gives `A T A⁻¹`: the draws are the same
/// in every unit of the response and of the columns, which no symmetric `T`
/// gives.
///
/// A fit that publishes no corrected covariance (a typed absence recorded at
/// fit time) keeps its conditional draws and provenance; a fit with no
/// smoothing coordinate publishes `V_c = Vb`, so its draws are already the
/// corrected posterior.
fn recolor_to_smoothing_corrected_covariance(
    result: &mut PosteriorSamples,
    conditional: Option<&Array2<f64>>,
    corrected: Option<&Array2<f64>>,
) -> Result<(), FitFailure> {
    const CONTEXT: &str = "standard posterior smoothing-parameter correction";
    let Some(corrected) = corrected else {
        return Ok(());
    };
    let conditional = conditional.ok_or_else(|| {
        FitFailure::input(format!(
            "{CONTEXT}: the fit publishes a corrected covariance but no conditional one"
        ))
    })?;
    let p = result.samples.ncols();
    for (name, matrix) in [("conditional", conditional), ("corrected", corrected)] {
        if matrix.nrows() != p || matrix.ncols() != p {
            return Err(FitFailure::input(format!(
                "{CONTEXT}: {name} covariance is {}x{}, expected {p}x{p}",
                matrix.nrows(),
                matrix.ncols(),
            )));
        }
    }
    if !std::ptr::eq(conditional, corrected) {
        let factor = conditional
            .cholesky(Side::Lower)
            .map_err(|error| {
                FitFailure::numerical(format!(
                    "{CONTEXT}: the conditional covariance is not positive definite: {error:?}"
                ))
            })?
            .lower_triangular();
        let half = forward_substitution_lower_matrix(&factor, corrected);
        let whitened = forward_substitution_lower_matrix(&factor, &half.t());
        let (inner_values, inner_vectors) =
            symmetric_eigh(&whitened, CONTEXT, "whitened corrected")?;
        // `V_c` may be rank-deficient in principle; eigenvalues inside the
        // eigensolver's round-off band `p·ε·μ_max` are that null space, while a
        // negative eigenvalue beyond it means `V_c` is not a covariance.
        let largest = inner_values.iter().fold(0.0_f64, |acc, &value| acc.max(value.abs()));
        let round_off = p as f64 * f64::EPSILON * largest;
        if let Some(value) = inner_values.iter().find(|value| **value < -round_off) {
            return Err(FitFailure::numerical(format!(
                "{CONTEXT}: corrected covariance has eigenvalue {value:e} below the round-off \
                 band -{round_off:e}; it is not a covariance"
            )));
        }
        let inner_root = symmetric_function(&inner_values, &inner_vectors, |v| v.max(0.0).sqrt());
        let centre = result
            .samples
            .mean_axis(ndarray::Axis(0))
            .ok_or_else(|| FitFailure::invariant(format!("{CONTEXT}: sampler returned no draws")))?;
        let centred = &result.samples - &centre;
        let white = forward_substitution_lower_matrix(&factor, &centred.t());
        result.set_samples(factor.dot(&inner_root).dot(&white).t().to_owned() + &centre);
    }
    result.covariance = InferenceCovarianceMode::SmoothingCorrected;
    Ok(())
}

/// `(TᵀT)⁻¹Tᵀ`, which takes saved coefficients `Tθ` back to `θ`.
fn left_inverse(map: &Array2<f64>) -> Result<Array2<f64>, FitFailure> {
    let factor = map.t().dot(map).cholesky(Side::Lower).map_err(|error| {
        FitFailure::numerical(format!(
            "posterior draws: the map to the saved coefficients loses some: {error:?}"
        ))
    })?;
    Ok(factor.solve_mat(&map.t().to_owned()))
}

fn symmetric_eigh(
    matrix: &Array2<f64>,
    context: &str,
    name: &str,
) -> Result<(Array1<f64>, Array2<f64>), FitFailure> {
    let symmetric = (matrix + &matrix.t()) * 0.5;
    symmetric.eigh(Side::Lower).map_err(|err| {
        FitFailure::numerical(format!(
            "{context}: eigendecomposition of the {name} covariance failed: {err}"
        ))
    })
}

/// `U f(Λ) Uᵀ` for a symmetric matrix with eigendecomposition `U Λ Uᵀ`.
fn symmetric_function(
    eigenvalues: &Array1<f64>,
    eigenvectors: &Array2<f64>,
    function: impl Fn(f64) -> f64,
) -> Array2<f64> {
    let scaled = eigenvectors * &eigenvalues.mapv(function);
    scaled.dot(&eigenvectors.t())
}

/// Draws of a standard model with `bounded()` coefficients, which have no bound to meet in the
/// coordinates of `bounded`. `posterior` has the penalties of the other coefficients, and `ridges`
/// those of the logits. A fit that armed its Jeffreys prior, a term this density does not have, is
/// drawn from its normal approximation.
fn sample_bounded(
    fit: &UnifiedFitResult,
    cfg: &SamplingConfig,
    bounded: &BoundedTangent,
    ridges: &Array1<f64>,
    posterior: &GlmPosterior<'_>,
) -> Result<PosteriorSamples, WorkflowError> {
    let ridges = ridges / sampling_sqrt_covariance_scale(fit, "bounded coefficients")?.powi(2);
    let log_density = || -> LogDensity<'_> {
        let mut of_coefficients = posterior.log_density();
        let ridges = &ridges;
        Box::new(move |coordinates, gradient| {
            let mut beta = coordinates.clone();
            let slopes = bounded.to_coefficients(beta.view_mut());
            let value = of_coefficients(&beta, gradient)?;
            *gradient *= &slopes;
            Some(value + bounded.log_prior(coordinates, ridges, gradient)?)
        })
    };
    let followed: Option<&dyn Fn() -> _> = match fit.artifacts.jeffreys_arming_evidence {
        Some(_) => None,
        None => Some(&log_density),
    };
    let to_coefficients = |mut draws: ArrayViewMut2<'_, f64>| {
        for draw in draws.rows_mut() {
            bounded.to_coefficients(draw);
        }
    };
    sample_bent_posterior(fit, cfg, followed, Some(&to_coefficients))
}

/// Draws from the posterior of a saved fit at its smoothing parameters.
///
/// `log_density` makes one evaluator per chain of the log posterior of the saved coefficients
/// `β`. `None` stands for the quadratic expansion of that log posterior at the mode, cut to the
/// constraints of the fit. It is the posterior itself for a Gaussian response, and an
/// approximation for any other.
///
/// The chains move in the coordinates `θ` the fit was solved in, `β = T·θ + a`. The fit states
/// its curvature and its constraints there, and a coefficient that nothing identifies has no
/// coordinate of its own. They start at the published coefficients, the mean of the expansion
/// where there are constraints and its mode where there are none. A constraint that holds the
/// mode has the centre of the expansion beyond it (#2245).
fn sample_saved_posterior<'a>(
    fit: &UnifiedFitResult,
    cfg: &SamplingConfig,
    log_density: Option<&dyn Fn() -> LogDensity<'a>>,
) -> Result<PosteriorSamples, WorkflowError> {
    let cut = fit.geometry.as_ref().is_some_and(|saved| saved.constrained_posterior.is_some());
    if !cut && log_density.is_none() {
        return Err(FitFailure::input(
            "posterior draws: the fit saved no posterior cut to its constraints; refit",
        )
        .into());
    }
    sample_bent_posterior(fit, cfg, log_density, None)
}

/// [`sample_saved_posterior`] for a density of `v`, where `bend` turns draws of `v`, one to a row,
/// into draws of `β`. It leaves a draw that is not a number where `v` is outside the support.
///
/// The curvature and the constraints the fit saved are those of the density of `v`: to first order
/// `bend` is the identity at the published coefficients, and it changes no value of a constraint.
fn sample_bent_posterior<'a>(
    fit: &UnifiedFitResult,
    cfg: &SamplingConfig,
    log_density: Option<&dyn Fn() -> LogDensity<'a>>,
    bend: Option<&dyn Fn(ArrayViewMut2<'_, f64>)>,
) -> Result<PosteriorSamples, WorkflowError> {
    const CONTEXT: &str = "posterior draws";
    refuse_withheld_covariance(fit, CONTEXT)?;
    let geometry = fit
        .geometry
        .as_ref()
        .ok_or_else(|| {
            FitFailure::input(
                "posterior draws: the fit saved no curvature at its coefficients; refit",
            )
        })?;
    let gauge = &geometry.coefficient_gauge;
    gauge.validate().map_err(|reason| FitFailure::input(format!("posterior draws: {reason}")))?;
    if gauge.raw_total() != fit.beta.len() {
        return Err(FitFailure::input(format!(
            "posterior draws: the fit saved {} coefficients and a map to {}",
            fit.beta.len(),
            gauge.raw_total(),
        ))
        .into());
    }
    let law = geometry.constrained_posterior.as_ref();

    // A constrained fit is drawn in the units of its solve, whose tolerance the start answers to.
    let p = gauge.reduced_total();
    let (unit, origin, start, center) = match law {
        Some(law) => {
            let unit = law.coefficient_unit();
            let center = law.unconstrained_center()? / unit;
            (unit, &gauge.affine_shift, law.posterior_mean()? / unit, center)
        }
        None => (1.0, &fit.beta, Array1::zeros(p), Array1::zeros(p)),
    };
    let constraints = law.map(|law| LinearInequalityConstraints {
        a: law.constraints.a.clone(),
        b: &law.constraints.b / unit,
    });
    let lift = (unit != 1.0 || !gauge.is_identity()).then(|| &gauge.t_full * unit);
    let evaluator = log_density.map(|make| {
        let lift = lift.as_ref();
        move || -> LogDensity<'_> {
            let mut log_density = make();
            let mut saved_gradient = Array1::<f64>::zeros(origin.len());
            Box::new(move |active, gradient| match lift {
                Some(lift) => {
                    let saved = lift.dot(active) + origin;
                    let value = log_density(&saved, &mut saved_gradient)?;
                    gradient.assign(&fast_atv(lift, &saved_gradient));
                    Some(value)
                }
                None => log_density(&(active + origin), gradient),
            })
        }
    });
    let penalized_hessian = explicit_fit_hessian_for_whitening(fit, p, CONTEXT)
        .map_err(FitFailure::input)?;
    let sqrt_scale = sampling_sqrt_covariance_scale(fit, CONTEXT)?;
    let draws = sample_reflective_hmc(
        &GaussianReference {
            center: &center,
            penalized_hessian,
            sqrt_scale: sqrt_scale / unit,
        },
        &start,
        constraints.as_ref(),
        evaluator.as_ref().map(|make| make as &dyn Fn() -> _),
        cfg.n_samples,
        chain_stream_seed(cfg.seed, 0, 0x0F65_83B2_BC71_4D9E),
    )
    .map_err(|error| FitFailure::numerical(format!("posterior draws: {error}")))?;
    let sampler = match (log_density, law) {
        (Some(_), _) => PosteriorSampler::ReflectiveHmc {
            accepted: draws.accepted,
            proposals: CHAINS * cfg.n_samples,
        },
        (None, Some(_)) => PosteriorSampler::TruncatedLaplaceHmc,
        (None, None) => PosteriorSampler::Laplace,
    };
    // Diagnosed where the chains move. A coefficient without a coordinate is constant among the
    // saved ones, and has no R-hat.
    let mut result = draws.into_result(sampler);
    // The correction is a linear map, which would carry draws across a constraint (#3184). It acts
    // where the chains move, because a saved coefficient without a coordinate has no variance.
    // It starts from the covariance that the likelihood and the penalties give the draws. The
    // published conditional one can hold more: that of a marginal slope holds the uncertainty of
    // the score's estimated law (#2484).
    let drawn = bend.filter(|_| law.is_none()).map(|_| result.samples.clone());
    if law.is_none() {
        let back = lift.as_ref().map(left_inverse).transpose()?;
        let active = |covariance: &Array2<f64>| match &back {
            Some(back) => back.dot(covariance).dot(&back.t()),
            None => covariance.clone(),
        };
        let corrected = fit.beta_covariance_corrected();
        if let Some(published) = corrected.or(fit.beta_covariance()) {
            let spread = penalized_hessian
                .cholesky(Side::Lower)
                .map_err(|error| {
                    FitFailure::numerical(format!("posterior draws: the saved curvature: {error:?}"))
                })?
                .solve_mat(&(Array2::eye(p) * sqrt_scale.powi(2)));
            let published = active(published);
            recolor_to_smoothing_corrected_covariance(
                &mut result,
                Some(&spread),
                Some(&published),
            )?;
        }
        if corrected.is_none() {
            result.covariance = InferenceCovarianceMode::Conditional;
        }
    }
    let to_saved = |active: &Array2<f64>| {
        let mut samples = match &lift {
            Some(lift) => active.dot(&lift.t()) + origin,
            None => active + origin,
        };
        if let Some(bend) = bend {
            bend(samples.view_mut());
        }
        samples
    };
    let mut samples = to_saved(&result.samples);
    // Where the support ends, the correction can carry a draw beyond it. That one stays as drawn.
    if let Some(drawn) = drawn {
        let outside: Vec<usize> = (0..samples.nrows())
            .filter(|&row| samples.row(row).iter().any(|value| !value.is_finite()))
            .collect();
        let kept = to_saved(&drawn.select(Axis(0), &outside));
        for (&row, kept) in outside.iter().zip(kept.rows()) {
            samples.row_mut(row).assign(&kept);
        }
    }
    validate_all_finite("posterior draws", samples.iter().copied())
        .map_err(FitFailure::numerical)?;
    result.set_samples(samples);
    Ok(result)
}

/// Posterior draws for a Royston-Parmar or Weibull fit, from its exact posterior at the
/// fitted smoothing parameters. Every other survival likelihood draws from its Laplace law.
///
/// With several event types each has a hazard, coefficients and strengths of its own, and
/// an event of another type is a censored row to it. The log posterior is the sum of theirs.
///
/// The model is rebuilt on the supplied rows as the fit built it: the time basis
/// centred at the saved anchor, the time wiggle on the baseline offsets alone,
/// the prior weights, and the user's offset beside the covariate design's own.
/// A Royston-Parmar fit holds every time coefficient at `≥ 0`, which keeps the
/// cumulative hazard increasing between and beyond the observed times, and saves
/// that cone for the chains to reflect off.
///
/// The chains move where the log exposure of each hazard is linear. A model without an
/// intercept has no level to do that with, and moves in its coefficients.
fn sample_survival(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &SamplingConfig,
) -> Result<PosteriorSamples, WorkflowError> {
    let likelihood_mode = require_saved_survival_likelihood_mode(model)?;
    let weibull = match likelihood_mode {
        SurvivalLikelihoodMode::Transformation => false,
        SurvivalLikelihoodMode::Weibull => true,
        SurvivalLikelihoodMode::LocationScale => {
            return sample_survival_location_scale(model, data, col_map, training_headers, cfg);
        }
        SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary => {
            return sample_latent_survival(model, data, col_map, training_headers, cfg);
        }
        SurvivalLikelihoodMode::MarginalSlope => {
            return sample_survival_marginal_slope(model, data, col_map, training_headers, cfg);
        }
    };
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    // The density below has no Jeffreys term. A joint fit that armed it keeps its Laplace law.
    if fit.artifacts.jeffreys_arming_evidence.is_some() {
        return sample_approximation(model, cfg, "survival posterior");
    }
    let causes = model.survival_cause_count.unwrap_or(1);
    let expected_spec = if causes > 1 { "cause-specific" } else { "net" };
    if let Some(spec) = model.survivalspec.as_deref()
        && !spec.eq_ignore_ascii_case(expected_spec)
    {
        return Err(FitFailure::input(format!(
            "saved survival spec '{spec}' is not '{expected_spec}', which a fit with {causes} \
             event types has; refit the model"
        ))
        .into());
    }

    let n = data.nrows();
    let time_cols =
        resolve_saved_survival_time_columns(model, col_map).map_err(FitFailure::input)?;
    let mut age_entry = Array1::<f64>::zeros(n);
    let mut age_exit = Array1::<f64>::zeros(n);
    for i in 0..n {
        (age_entry[i], age_exit[i]) = normalize_survival_time_pair(
            time_cols.row_entry_time(data, i),
            data[[i, time_cols.exit_col]],
            i,
        )
        .map_err(FitFailure::input)?;
    }
    let events = saved_event_codes(model, data, col_map, causes)?;

    let termspec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let clipped = model.axis_clip_to_training_ranges(data, col_map);
    let covariates =
        build_term_collection_design(clipped.as_ref().map_or(data, |c| c.view()), &termspec)
            .map_err(|e| FitFailure::from(e).context("failed to build survival design"))?;
    let p_cov = covariates.design.ncols();

    let time_cfg = load_survival_time_basis_config_from_model(model)?;
    let mut time_build = build_survival_time_basis(&age_entry, &age_exit, time_cfg, None)
        .map_err(FitFailure::input)?;
    let anchor = model
        .survival_time_anchor
        .ok_or_else(|| FitFailure::input("saved survival model missing survival_time_anchor"))?;
    let p_base = time_build.x_exit_time.ncols();
    if p_base > 0 {
        let resolved = resolved_survival_time_basis_config_from_build(
            &time_build.basisname,
            time_build.degree,
            time_build.knots.as_ref(),
            time_build.keep_cols.as_ref(),
        )
        .map_err(FitFailure::input)?;
        let at_anchor =
            evaluate_survival_time_basis_row(anchor, &resolved).map_err(FitFailure::input)?;
        center_survival_time_designs_at_anchor(
            &mut time_build.x_entry_time,
            &mut time_build.x_exit_time,
            &at_anchor,
        )
        .map_err(FitFailure::input)?;
    }
    // A Weibull fit without a time wiggle carries its whole baseline in its
    // coefficients. The scale and shape it saves describe them.
    let baseline_cfg = if weibull && !model.has_baseline_time_wiggle() {
        SurvivalBaselineConfig {
            target: SurvivalBaselineTarget::Linear,
            scale: None,
            shape: None,
            rate: None,
            makeham: None,
        }
    } else {
        saved_survival_runtime_baseline_config(model)?
    };
    let (mut eta_offset_entry, mut eta_offset_exit, derivative_offset_exit) =
        build_survival_time_offsets_for_likelihood(
            &age_entry,
            &age_exit,
            &baseline_cfg,
            likelihood_mode,
            None,
        )
        .map_err(FitFailure::input)?;

    let dense = |design: &gam_linalg::matrix::DesignMatrix, what: &str| {
        design
            .try_to_dense_by_chunks(&format!("saved survival {what} design"))
            .map_err(FitFailure::input)
    };
    let mut time_entry = dense(&time_build.x_entry_time, "entry-time")?;
    let mut time_exit = dense(&time_build.x_exit_time, "exit-time")?;
    let mut time_derivative = dense(&time_build.x_derivative_time, "derivative-time")?;
    let mut penalties: Vec<(Array2<f64>, std::ops::Range<usize>, usize)> = time_build
        .penalties
        .into_iter()
        .zip(time_build.nullspace_dims)
        .map(|(matrix, nullspace_dim)| (matrix, 0..p_base, nullspace_dim))
        .collect();
    if let Some((entry, exit, derivative)) = saved_baseline_timewiggle_components(
        &eta_offset_entry,
        &eta_offset_exit,
        &derivative_offset_exit,
        model,
    )? {
        let range = p_base..p_base + exit.ncols();
        penalties.extend(
            saved_timewiggle_penalties(model, &eta_offset_entry, &eta_offset_exit)?
                .into_iter()
                .map(|(matrix, nullspace_dim)| (matrix, range.clone(), nullspace_dim)),
        );
        for (time, wiggle) in [
            (&mut time_entry, entry),
            (&mut time_exit, exit),
            (&mut time_derivative, derivative),
        ] {
            *time = concatenate![Axis(1), *time, wiggle];
        }
    }
    let p_time = time_exit.ncols();
    let p = p_time + p_cov;
    penalties.extend(
        covariate_penalty_blocks(
            &covariates.penalties,
            &covariates.nullspace_dims,
            p_cov,
            p_time,
        )
        .into_iter()
        .map(|block| (block.matrix.clone(), block.range, block.nullspace_dim)),
    );
    let strengths = penalties.len();
    let level = covariates
        .intercept_range
        .clone()
        .next()
        .map(|column| p_time + column)
        .filter(|level| penalties.iter().all(|(_, range, _)| !range.contains(level)));
    if fit.lambdas.len() != causes * strengths || fit.beta.len() != causes * p {
        return Err(FitFailure::input(format!(
            "the saved survival model has {} smoothing parameters and {} coefficients, but its \
             specification rebuilds {strengths} penalties and {p} coefficients for each of \
             {causes} event types; refit it",
            fit.lambdas.len(),
            fit.beta.len(),
        ))
        .into());
    }
    let penalties = penalties
        .into_iter()
        .zip(&fit.lambdas)
        .map(|((matrix, range, nullspace_dim), &lambda)| PenaltyBlock {
            matrix,
            lambda,
            range,
            nullspace_dim,
        })
        .collect();

    // Covariates enter the cumulative hazard at entry and at exit alike, and not
    // its time derivative.
    for eta in [&mut eta_offset_entry, &mut eta_offset_exit] {
        *eta += &covariates.affine_offset;
        if let Some(offset) = saved_offset(model.offset_column.as_deref(), data, col_map)? {
            *eta += &offset;
        }
    }
    let mut survival = WorkingModelSurvival::from_time_and_covariates(
        SurvivalTimeCovarInputs {
            age_entry: age_entry.view(),
            age_exit: age_exit.view(),
            event_target: events.mapv(|code| code.min(1)).view(),
            sampleweight: saved_prior_weights(model, data, col_map)?.view(),
            time_entry,
            time_exit,
            time_derivative,
            covariates: Arc::new(dense(&covariates.design, "covariate")?),
        },
        SurvivalBaselineOffsets {
            eta_entry: eta_offset_entry.view(),
            eta_exit: eta_offset_exit.view(),
            derivative_exit: derivative_offset_exit.view(),
        },
        PenaltyBlocks::new(penalties),
    )
    .map_err(|e| FitFailure::input(format!("failed to construct survival model: {e}")))?;
    if !weibull && p_time > 0 {
        survival
            .set_structural_monotonicity(p_time)
            .map_err(|e| {
                FitFailure::invariant(format!("failed to enable structural monotonicity: {e}"))
            })?;
        if fit.geometry.as_ref().is_none_or(|geometry| geometry.constrained_posterior.is_none()) {
            return Err(FitFailure::input(
                "the fit holds its time coefficients at or above zero but saved no posterior cut \
                 there; refit the model",
            )
            .into());
        }
    }

    let lambdas = fit.lambdas.to_vec();
    let hazards = vec![survival; causes]
        .into_iter()
        .enumerate()
        .map(|(cause, hazard)| {
            let own = events.mapv(|code| u8::from(usize::from(code) == cause + 1));
            let mut hazard = hazard.with_events(own);
            hazard
                .set_penalty_lambdas(&lambdas[cause * strengths..(cause + 1) * strengths])
                .map_err(|e| {
                    FitFailure::from(e).context("saved survival smoothing parameters")
                })?;
            Ok(hazard)
        })
        .collect::<Result<Vec<_>, FitFailure>>()?;
    let hazards = hazards
        .iter()
        .zip(fit.beta.exact_chunks(p))
        .map(|(hazard, center)| LinearExposure::at(hazard, level, &center.to_owned()))
        .collect::<Result<Vec<_>, String>>()
        .map_err(FitFailure::input)?;
    let log_density = || -> LogDensity<'_> {
        let mut own_gradient = Array1::<f64>::zeros(p);
        let mut parts: Vec<_> =
            hazards.iter().map(|hazard| (hazard, hazard.workspace())).collect();
        Box::new(move |v, gradient| {
            let mut value = 0.0;
            for (cause, (hazard, workspace)) in parts.iter_mut().enumerate() {
                let first = cause * p;
                let own = v.slice(s![first..first + p]).to_owned();
                value += hazard.log_density(&own, workspace, &mut own_gradient)?;
                gradient.slice_mut(s![first..first + p]).assign(&own_gradient);
            }
            Some(value)
        })
    };
    let to_coefficients = |mut draws: ArrayViewMut2<'_, f64>| {
        draws.axis_chunks_iter_mut(Axis(0), cfg.n_samples).into_par_iter().for_each(|mut chain| {
            for (cause, hazard) in hazards.iter().enumerate() {
                let mut workspace = hazard.workspace();
                let first = cause * p;
                for own in chain.slice_mut(s![.., first..first + p]).rows_mut() {
                    hazard.to_coefficients(own, &mut workspace);
                }
            }
        });
    };
    sample_bent_posterior(&fit, cfg, Some(&log_density), Some(&to_coefficients))
}

/// The time wiggle's penalties on the saved knots, each with its nullspace
/// dimension, in the fit's order.
fn saved_timewiggle_penalties(
    model: &SavedModel,
    eta_entry: &Array1<f64>,
    eta_exit: &Array1<f64>,
) -> Result<Vec<(Array2<f64>, usize)>, WorkflowError> {
    let saved = model
        .saved_baseline_time_wiggle()?
        .ok_or_else(|| {
            FitFailure::input(
                "saved baseline-timewiggle model missing baseline-timewiggle metadata",
            )
        })?;
    let (primary_order, extra_orders) =
        split_wiggle_penalty_orders(2, &saved.penalty_orders).map_err(FitFailure::input)?;
    let orders: Vec<usize> = std::iter::once(primary_order).chain(extra_orders).collect();
    // The gauge-closure coordinate is decided from what the whole set of orders
    // leaves unpenalized, so they are assembled in one call (gam#2647).
    let block = buildwiggle_block_input_from_orders(
        concatenate![Axis(0), *eta_entry, *eta_exit].view(),
        &Array1::from_vec(saved.knots),
        saved.degree,
        &orders,
        saved.double_penalty,
    )
    .map_err(|e| {
        FitFailure::input(format!("baseline-timewiggle penalty reconstruction failed: {e}"))
    })?;
    let width = block.design.ncols();
    Ok(block
        .penalties
        .iter()
        .enumerate()
        .map(|(i, penalty)| {
            (
                penalty.to_global(width),
                block.nullspace_dims.get(i).copied().unwrap_or(0),
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draws whose sample mean is `mean` and whose sample covariance is exactly
    /// `covariance`: standard-normal rows, centred and whitened by their own
    /// sample covariance, then coloured.
    fn draws_with_exact_moments(
        mean: &Array1<f64>,
        covariance: &Array2<f64>,
        n_draws: usize,
        seed: u64,
    ) -> PosteriorSamples {
        let p = mean.len();
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let raw = Array2::from_shape_fn((n_draws, p), |_| standard_normal(&mut rng));
        let raw_mean = raw.mean_axis(ndarray::Axis(0)).expect("draws");
        let centred = &raw - &raw_mean;
        let sample_covariance = centred.t().dot(&centred) / (n_draws as f64 - 1.0);
        let (values, vectors) = symmetric_eigh(&sample_covariance, "test", "sample").expect("eigh");
        let whiten = symmetric_function(&values, &vectors, |v| v.sqrt().recip());
        let (values, vectors) = symmetric_eigh(covariance, "test", "target").expect("eigh");
        let colour = symmetric_function(&values, &vectors, f64::sqrt);
        let samples = centred.dot(&whiten).dot(&colour) + mean;
        PosteriorSamples::independent(samples, InferenceCovarianceMode::Conditional)
    }

    fn sample_covariance(samples: &Array2<f64>) -> Array2<f64> {
        let mean = samples.mean_axis(ndarray::Axis(0)).expect("draws");
        let centred = samples - &mean;
        centred.t().dot(&centred) / (samples.nrows() as f64 - 1.0)
    }

    /// G3: exact-likelihood draws are conditional on `ρ̂`; after the
    /// correction their covariance must be the smoothing-corrected `V_c` that
    /// `summary()` publishes, and the result must say so. `V_c` here is the
    /// cubature shape — wider than `Vb` in one direction and NARROWER in
    /// another — which no additive displacement can reach.
    #[test]
    fn smoothing_correction_gives_draws_the_corrected_covariance() {
        let conditional = ndarray::array![[0.49, 0.2, -0.1], [0.2, 1.0, 0.3], [-0.1, 0.3, 1.96]];
        let widen = ndarray::array![[0.9, -0.2], [0.4, 0.6], [-0.3, 1.1]];
        let mut corrected = &conditional + &widen.dot(&widen.t());
        let narrow = ndarray::array![0.6, -0.5, 0.2];
        for i in 0..3 {
            for j in 0..3 {
                corrected[(i, j)] -= 0.3 * narrow[i] * narrow[j];
            }
        }
        let direction_variance = |covariance: &Array2<f64>| narrow.dot(&covariance.dot(&narrow));
        assert!(direction_variance(&corrected) < direction_variance(&conditional));

        let mean = ndarray::array![0.3, -1.2, 2.0];
        let mut result = draws_with_exact_moments(&mean, &conditional, 500, 7);
        let before = result.samples.clone();
        recolor_to_smoothing_corrected_covariance(&mut result, Some(&conditional), Some(&corrected))
            .expect("SPD covariances must be accepted");
        assert_eq!(result.covariance, InferenceCovarianceMode::SmoothingCorrected);

        let drawn = sample_covariance(&result.samples);
        for i in 0..3 {
            for j in 0..3 {
                approx::assert_abs_diff_eq!(drawn[(i, j)], corrected[(i, j)], epsilon = 1e-10);
            }
            approx::assert_abs_diff_eq!(result.posterior_mean[i], mean[i], epsilon = 1e-10);
            approx::assert_relative_eq!(
                result.posterior_std[i],
                drawn[(i, i)].sqrt(),
                max_relative = 1e-12
            );
        }
        // The map is affine: a draw's position within the conditional cloud
        // (and so the likelihood's shape) is carried through, not resampled.
        let displacement = &result.samples - &before;
        assert!(displacement.iter().any(|value| value.abs() > 1e-3));
    }

    /// Coefficients in other units, or mixed with one another, give the same draws.
    #[test]
    fn smoothing_correction_follows_a_linear_change_of_the_coefficients() {
        let conditional = ndarray::array![[0.49, 0.2, -0.1], [0.2, 1.0, 0.3], [-0.1, 0.3, 1.96]];
        let corrected = ndarray::array![[0.9, 0.1, 0.2], [0.1, 0.8, 0.1], [0.2, 0.1, 2.5]];
        let change = ndarray::array![[1e6, 0.0, 0.0], [0.5, 2.0, 0.0], [0.0, -3.0, 0.1]];
        let changed = |covariance: &Array2<f64>| change.dot(covariance).dot(&change.t());

        let mean = Array1::<f64>::zeros(3);
        let mut draws = draws_with_exact_moments(&mean, &conditional, 50, 11);
        let samples = draws.samples.dot(&change.t());
        let mut other = PosteriorSamples::independent(samples, InferenceCovarianceMode::Conditional);
        for (draws, conditional, corrected) in [
            (&mut draws, &conditional, &corrected),
            (&mut other, &changed(&conditional), &changed(&corrected)),
        ] {
            recolor_to_smoothing_corrected_covariance(draws, Some(conditional), Some(corrected))
                .expect("two covariances");
        }
        let expected = draws.samples.dot(&change.t());
        for j in 0..3 {
            let unit = other.posterior_std[j];
            for (drawn, expected) in other.samples.column(j).iter().zip(expected.column(j)) {
                approx::assert_abs_diff_eq!(drawn / unit, expected / unit, epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn smoothing_correction_absent_shared_or_invalid() {
        let identity = Array2::<f64>::eye(2);
        let mean = Array1::<f64>::zeros(2);
        let mut result = draws_with_exact_moments(&mean, &identity, 16, 3);
        let before = result.samples.clone();

        recolor_to_smoothing_corrected_covariance(&mut result, Some(&identity), None)
            .expect("no published correction leaves draws alone");
        assert_eq!(result.samples, before);
        assert_eq!(result.covariance, InferenceCovarianceMode::Conditional);

        // No smoothing coordinate: the fit publishes `Vb` itself as `V_c`.
        recolor_to_smoothing_corrected_covariance(&mut result, Some(&identity), Some(&identity))
            .expect("V_c = Vb is already the corrected posterior");
        assert_eq!(result.samples, before);
        assert_eq!(result.covariance, InferenceCovarianceMode::SmoothingCorrected);

        let indefinite = ndarray::array![[1.0, 0.0], [0.0, -0.5]];
        let err = recolor_to_smoothing_corrected_covariance(
            &mut result,
            Some(&identity),
            Some(&indefinite),
        )
        .expect_err("an indefinite corrected matrix is not a covariance");
        assert!(err.to_string().contains("not a covariance"), "{err}");
        let err = recolor_to_smoothing_corrected_covariance(
            &mut result,
            Some(&indefinite),
            Some(&identity),
        )
        .expect_err("an indefinite conditional matrix is not a covariance");
        assert!(err.to_string().contains("not positive definite"), "{err}");
        let wrong_shape = Array2::<f64>::eye(3);
        assert!(
            recolor_to_smoothing_corrected_covariance(&mut result, Some(&identity), Some(&wrong_shape))
                .is_err()
        );
        assert!(recolor_to_smoothing_corrected_covariance(&mut result, None, Some(&identity)).is_err());
        assert_eq!(result.samples, before);
    }

    /// A Gaussian location-scale fit of 200 rows, with or without a link wiggle.
    fn location_scale_payload(wiggle: bool) -> gam_models::inference::model::FittedModelPayload {
        use gam_models::fit_orchestration::{
            FitConfig, FitRequest, FitResult, LinkWiggleFormulaSpec, fit_model, materialize,
        };
        use gam_models::inference::model_payload_builders::payload_for_gaussian_location_scale;

        let mut rng = rand::rngs::StdRng::seed_from_u64(78);
        let rows = (0..200)
            .map(|i| {
                let x = -2.0 + 4.0 * i as f64 / 199.0;
                let y = 500.0 * (x.tanh() + 0.2 * standard_normal(&mut rng));
                vec![format!("{y:.17e}"), format!("{x:.17e}")].into()
            })
            .collect();
        let headers = vec!["y".to_string(), "x".to_string()];
        let data = gam_data::encode_recordswith_inferred_schema(headers, rows).expect("encode");
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            noise_formula: Some("1".to_string()),
            ..FitConfig::default()
        };
        let mut request = materialize("y ~ x", &data, &config).expect("materialize").request;
        let FitRequest::GaussianLocationScale(location_scale) = &mut request else {
            panic!("a noise formula makes a Gaussian location-scale request");
        };
        location_scale.wiggle = wiggle.then(|| LinkWiggleFormulaSpec {
            degree: 3,
            num_internal_knots: 4,
            penalty_orders: vec![2],
            double_penalty: true,
        });
        let FitResult::GaussianLocationScale(result) = fit_model(request).expect("fit") else {
            panic!("a Gaussian location-scale request gives such a fit");
        };
        payload_for_gaussian_location_scale("y ~ x".to_string(), &data, &config, result)
            .expect("payload")
    }

    /// The covariance a fit withholds is withheld from its draws, with and without a
    /// coefficient cone, although both could be drawn from the Hessian it carries.
    #[test]
    fn a_withheld_covariance_refuses_draws_with_its_reason_2985() {
        for wiggle in [false, true] {
            let mut payload = location_scale_payload(wiggle);
            let config = SamplingConfig { n_samples: 50, seed: 2985 };
            let draw = |payload| {
                sample_approximation(&SavedModel::from_payload(payload), &config, "draws")
            };
            let fit = payload.fit_result.as_mut().expect("a fitted state");
            fit.covariance_conditional = None;
            fit.covariance_corrected = None;
            draw(payload.clone()).expect("without a record the Hessian serves the draws");
            let fit = payload.fit_result.as_mut().expect("a fitted state");
            fit.artifacts.covariance_declined = Some(
                gam_solve::model_types::CovarianceDeclined::
                    BmsGeneratedRegressorResidualRepairChannelUnavailable {
                        unavailable_channel: "the test took it away".to_string(),
                    },
            );
            let error = draw(payload).expect_err("a withheld covariance gives no draws");
            assert!(error.to_string().contains("the test took it away"), "wiggle {wiggle}: {error}");
        }
    }

    /// A Gaussian location-scale fit is solved on the standardized response and saved in the
    /// response's units. With a link wiggle its posterior is truncated to nonnegative wiggle
    /// coefficients, and its draws must come out in the saved units: their mean is the
    /// published posterior mean, within five Monte Carlo standard errors. So must the draws that
    /// follow the same law as a density of the saved coefficients, which leaves nothing to reject.
    /// A fit that lost the cone is refused and not drawn from the normal distribution around it
    /// (#2536).
    #[test]
    fn link_wiggle_location_scale_draws_average_to_the_saved_coefficients() {
        let mut payload = location_scale_payload(true);
        let model = SavedModel::from_payload(payload.clone());
        let saved = fit_result_from_saved_model_for_prediction(&model).expect("saved fit");
        let config = SamplingConfig { n_samples: 2000, seed: 78 };
        let expansion =
            sample_approximation(&model, &config, "link-wiggle location-scale draws")
                .expect("truncated draws");

        // The same law at the saved coefficients: `θ = Mᵀ(β − a)` for `M = T(TᵀT)⁻¹`.
        let geometry = saved.geometry.as_ref().expect("saved geometry");
        let gauge = &geometry.coefficient_gauge;
        assert!(!gauge.is_identity(), "the units of the response are in the map");
        let law = geometry.constrained_posterior.as_ref().expect("a cone");
        let center = gauge.t_full.dot(law.unconstrained_center().expect("a centre"))
            + &gauge.affine_shift;
        let gram = gauge.t_full.t().dot(&gauge.t_full);
        let inverse = gram.cholesky(Side::Lower).expect("independent columns");
        let to_solve = gauge.t_full.dot(&inverse.solve_mat(&Array2::eye(gram.nrows())));
        let scale = saved.coefficient_covariance_scale().expect("a scale");
        let precision =
            to_solve.dot(geometry.penalized_hessian.as_array()).dot(&to_solve.t()) / scale;
        let density = || -> LogDensity<'_> {
            Box::new(|beta, gradient| {
                let step = &center - beta;
                gradient.assign(&precision.dot(&step));
                Some(-0.5 * step.dot(&*gradient))
            })
        };
        let followed =
            sample_saved_posterior(&saved, &config, Some(&density)).expect("draws of a density");
        let accepted = followed.sampler.acceptance_rate().expect("a Metropolis test");
        assert!(accepted > 0.99, "the reference is the density, but {accepted} were accepted");

        for draws in [expansion, followed] {
            for (index, &coefficient) in saved.beta.iter().enumerate() {
                let error = (draws.posterior_mean[index] - coefficient).abs();
                let bound = 5.0 * draws.posterior_std[index] / draws.ess.sqrt();
                assert!(
                    error <= bound,
                    "coefficient {index}: draws average {:.6e}, saved {coefficient:.6e}, bound {bound:.2e}",
                    draws.posterior_mean[index]
                );
            }
        }

        let fit = payload.fit_result.as_mut().expect("a fitted state");
        fit.geometry.as_mut().expect("saved geometry").constrained_posterior = None;
        let config = SamplingConfig::default();
        let error = sample_approximation(&SavedModel::from_payload(payload), &config, "draws")
            .expect_err("a wiggle without its cone");
        assert_eq!(error.error_category(), gam_problem::ErrorCategory::Data);
        assert!(error.to_string().contains("saved no posterior cut to the constraints"), "{error}");
    }

    /// A Gaussian location-scale model of `rows`, pairs of `x` and `y`, with its data.
    fn location_scale_model(
        formula: &str,
        rows: &[[f64; 2]],
    ) -> (SavedModel, gam_data::EncodedDataset) {
        use gam_models::fit_orchestration::{FitConfig, fit_formula_to_payload};

        let records = rows
            .iter()
            .map(|[x, y]| vec![format!("{x:.17e}"), format!("{y:.17e}")].into())
            .collect();
        let headers = vec!["x".to_string(), "y".to_string()];
        let data = gam_data::encode_recordswith_inferred_schema(headers, records).expect("encode");
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            noise_formula: Some("1".to_string()),
            ..FitConfig::default()
        };
        let payload =
            fit_formula_to_payload(formula.to_string(), &data, &config).expect("a fitted model");
        (SavedModel::from_payload(payload), data)
    }

    /// The draws take on a variance that was added to the published covariance, as that of a
    /// marginal slope's estimated score law is (#2484). Three times the covariance on top of it
    /// doubles the spread.
    #[test]
    fn draws_carry_a_variance_added_to_the_published_covariance() {
        let rows: Vec<[f64; 2]> = (0..40)
            .map(|i| {
                let x = f64::from(i) / 20.0 - 1.0;
                [x, x + 0.3 * (7.0 * f64::from(i)).sin()]
            })
            .collect();
        let (model, data) = location_scale_model("y ~ x", &rows);
        let mut payload = model.payload().clone();
        let fit = payload.fit_result.as_mut().expect("a fitted state");
        let published = fit.beta_covariance_corrected().or(fit.beta_covariance());
        let added = published.expect("a covariance") * 3.0;
        fit.add_coefficient_covariance_correction(&added).expect("a covariance");
        let [plain, widened] = [model, SavedModel::from_payload(payload)]
            .map(|model| draws_of(&model, &data, 500).posterior_std);
        for (plain, widened) in plain.iter().zip(&widened) {
            approx::assert_relative_eq!(*widened, 2.0 * plain, max_relative = 1e-8);
        }
    }

    /// Thirty lives, some of them censored. The cone holds the time coefficients alone, so along
    /// every other coefficient the slope of the log density averages to zero over its own draws.
    #[test]
    fn survival_location_scale_draws_are_from_the_likelihood_of_the_fit() {
        use gam_models::fit_orchestration::{FitConfig, fit_formula_to_payload};

        let mut rng = rand::rngs::StdRng::seed_from_u64(30);
        let records = (0..30)
            .map(|i| {
                let x = f64::from(i) / 14.5 - 1.0;
                let life = (0.5 * x + 0.6 * standard_normal(&mut rng)).exp();
                let censoring = 1.0 + 0.1 * f64::from(i % 10);
                [life.min(censoring), f64::from(u8::from(life <= censoring)), x]
                    .map(|value| format!("{value:.17e}"))
                    .to_vec()
                    .into()
            })
            .collect();
        let headers = ["time", "event", "x"].map(str::to_string).to_vec();
        let data = gam_data::encode_recordswith_inferred_schema(headers, records).expect("encode");
        let config = FitConfig {
            survival_likelihood: Some("location-scale".to_string()),
            survival_distribution: "gaussian".to_string(),
            noise_formula: Some("1".to_string()),
            ..FitConfig::default()
        };
        let formula = "Surv(time, event) ~ linear(x, double_penalty=false)".to_string();
        let payload = fit_formula_to_payload(formula, &data, &config).expect("a fitted model");
        let model = SavedModel::from_payload(payload);
        let columns = data.column_map();
        let posterior = survival_location_scale_posterior(
            &model,
            data.values.view(),
            &columns,
            model.training_headers.as_ref(),
        )
        .expect("the density");
        let fit = fit_result_from_saved_model_for_prediction(&model).expect("saved fit");
        let time_columns = fit.blocks[0].beta.len();
        assert!(fit.beta.len() > time_columns + 1, "a location and a scale beside the time");

        let draws = draws_of(&model, &data, 2000);
        assert!(draws.sampler.acceptance_rate().is_some(), "the draws follow a density");
        let mut slopes = Array2::<f64>::zeros(draws.samples.dim());
        for (draw, mut slope) in draws.samples.rows().into_iter().zip(slopes.rows_mut()) {
            let mut gradient = Array1::zeros(draw.len());
            posterior
                .log_density(&draw.to_owned(), &mut gradient)
                .expect("a density at every draw");
            slope.assign(&gradient);
        }
        for j in time_columns..fit.beta.len() {
            let slope = slopes.column(j);
            let mean = slope.mean().expect("draws");
            let error = slope.std(1.0) / draws.ess.sqrt();
            assert!(mean.abs() <= 5.0 * error, "coefficient {j}: mean slope {mean}, error {error}");
        }
    }

    /// Thirty yes/no rows leave the logit of a bounded slope a posterior far from normal, under
    /// the default prior and under a Beta prior. At the strength of the fit the draws have the
    /// means and the spreads that a grid over the intercept and the logit gives.
    #[test]
    fn draws_of_a_bounded_slope_match_quadrature() {
        use gam_math::special::softplus;
        use gam_models::fit_orchestration::{FitConfig, fit_formula_to_payload};
        use gam_terms::smooth::{BoundedCoefficientPriorSpec, LinearCoefficientGeometry};
        use rand::RngExt;

        let sigmoid = |logit: f64| (-softplus(-logit)).exp();
        let mut rng = rand::rngs::StdRng::seed_from_u64(31);
        let rows: Vec<(f64, bool)> = (0..30)
            .map(|i| f64::from(i) / 14.5 - 1.0)
            .map(|x| (x, rng.random::<f64>() < sigmoid(0.3 + 1.2 * x)))
            .collect();
        let records = rows
            .iter()
            .map(|(x, yes)| vec![format!("{x:.17e}"), u8::from(*yes).to_string()].into())
            .collect();
        let headers = vec!["x".to_string(), "y".to_string()];
        let data = gam_data::encode_recordswith_inferred_schema(headers, records).expect("encode");
        let config = FitConfig { family: Some("binomial".to_string()), ..FitConfig::default() };
        let terms = ["bounded(x, min=-1, max=3)", "bounded(x, min=0, max=2, target=0.5, strength=3)"];
        for term in terms {
            let mut payload =
                fit_formula_to_payload(format!("y ~ {term}"), &data, &config).expect("a model");
            let fit = payload.fit_result.as_mut().expect("a fitted state");
            // The grid is at one strength, so the draws take no correction for its uncertainty.
            fit.covariance_corrected = fit.covariance_conditional.clone();
            let strength = fit.lambdas.first().copied().unwrap_or(0.0);
            let model = SavedModel::from_payload(payload);
            let spec = model.resolved_termspec.as_ref().expect("saved terms");
            let LinearCoefficientGeometry::Bounded { min, max, prior } =
                spec.linear_terms[0].coefficient_geometry.clone()
            else {
                panic!("`{term}` has a bounded slope");
            };
            let design = build_term_collection_design(data.values.view(), spec).expect("a design");
            let log_prior = |logit: f64| match prior {
                BoundedCoefficientPriorSpec::Beta { a, b } => {
                    -a * softplus(-logit) - b * softplus(logit)
                }
                BoundedCoefficientPriorSpec::Shrinkage => {
                    let from_zero = logit - (-min / max).ln();
                    -0.5 * strength * design.penalties[0].local[[0, 0]] * from_zero.powi(2)
                }
            };
            let points = (-160..=160).flat_map(|i| (-400..=400).map(move |j| (i, j)));
            let nodes: Vec<([f64; 2], f64)> = points
                .map(|(i, j)| (0.05 * f64::from(i), 0.05 * f64::from(j)))
                .map(|(level, logit)| {
                    let slope = min + (max - min) * sigmoid(logit);
                    let log_likelihood: f64 = rows
                        .iter()
                        .map(|&(x, yes)| (level + slope * x) * if yes { 1.0 } else { -1.0 })
                        .map(|margin| -softplus(-margin))
                        .sum();
                    ([level, slope], log_likelihood + log_prior(logit))
                })
                .collect();
            let top = nodes.iter().fold(f64::NEG_INFINITY, |top, node| top.max(node.1));
            let mass: f64 = nodes.iter().map(|node| (node.1 - top).exp()).sum();
            let expect = |value: &dyn Fn(&[f64; 2]) -> f64| {
                nodes.iter().map(|(at, log)| value(at) * (log - top).exp()).sum::<f64>() / mass
            };

            let draws = draws_of(&model, &data, 4000);
            assert!(draws.sampler.acceptance_rate().is_some(), "{term}: they follow a density");
            assert!(draws.converged, "{term}: rhat {}, ess {}", draws.rhat, draws.ess);
            let error = 5.0 / draws.ess.sqrt();
            assert!(error < 0.1, "{term}: ess {}", draws.ess);
            for j in 0..2 {
                let mean = expect(&|at| at[j]);
                let sd = expect(&|at| (at[j] - mean).powi(2)).sqrt();
                let (got, spread) = (draws.posterior_mean[j], draws.posterior_std[j]);
                assert!((got - mean).abs() < error * sd, "{term}, {j}: mean {got}, not {mean}");
                assert!((spread / sd - 1.0).abs() < error, "{term}, {j}: sd {spread}, not {sd}");
            }
        }
    }

    fn draws_of(
        model: &SavedModel,
        data: &gam_data::EncodedDataset,
        n_samples: usize,
    ) -> PosteriorSamples {
        let columns = data.column_map();
        let config = SamplingConfig { n_samples, seed: 4 };
        let headers = model.training_headers.as_ref();
        sample_saved_model(model, data.values.view(), &columns, headers, &config).expect("draws")
    }

    /// Twelve rows and three coefficients: the mean and both 2.5 % points of the draws are those of
    /// numerical integration over the coefficients. The normal law around the fit misses the scale,
    /// whose maximum ignores what the line took from the residuals.
    #[test]
    fn location_scale_draws_are_those_of_the_integrated_posterior() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(12);
        let rows: Vec<[f64; 2]> = (0..12)
            .map(|i| f64::from(i) / 5.5 - 1.0)
            .map(|x| [x, 3.0 + 2.0 * x + standard_normal(&mut rng)])
            .collect();
        let (model, data) = location_scale_model("y ~ linear(x, double_penalty=false)", &rows);
        let fit = fit_result_from_saved_model_for_prediction(&model).expect("saved fit");
        assert_eq!((fit.beta.len(), fit.lambdas.len()), (3, 0));
        let spread = fit.beta_covariance().expect("a covariance").diag().mapv(f64::sqrt);
        let columns = data.column_map();
        let zeros = Array1::zeros(rows.len());
        let posterior = LocationScalePosterior::of_saved(
            &model,
            SavedRows {
                data: data.values.view(),
                col_map: &columns,
                training_headers: model.training_headers.as_ref(),
                response: data.values.column(columns["y"]).to_owned(),
                prior_weights: Array1::ones(rows.len()),
                offset: zeros.clone(),
                offset_noise: zeros,
            },
        )
        .expect("the density");

        // Each coefficient from 6 deviations below the fit to 9 above it.
        const STEPS: usize = 50;
        let node = |j: usize, k: usize| fit.beta[j] + spread[j] * (0.3 * k as f64 - 6.0);
        let mut gradient = Array1::zeros(3);
        let peak = posterior.log_density(&fit.beta, &mut gradient).expect("a density at the fit");
        let mut marginals = Array2::<f64>::zeros((3, STEPS));
        for (a, b, c) in cube(STEPS) {
            let beta = ndarray::array![node(0, a), node(1, b), node(2, c)];
            let value = posterior.log_density(&beta, &mut gradient).expect("a density everywhere");
            let mass = (value - peak).exp();
            for (j, k) in [a, b, c].into_iter().enumerate() {
                marginals[[j, k]] += mass;
            }
        }
        let quantile = |j: usize, level: f64| {
            let row = marginals.row(j);
            let target = level * row.sum();
            let mut below = 0.0;
            for k in 1..STEPS {
                let cell = (row[k - 1] + row[k]) / 2.0;
                if below + cell >= target {
                    // The density is a line on the cell, so its mass up to `t` is a quadratic.
                    let (left, rise, wanted) = (row[k - 1], row[k] - row[k - 1], target - below);
                    let t = 2.0 * wanted / (left + (left * left + 2.0 * rise * wanted).sqrt());
                    return node(j, k - 1) + t * (node(j, k) - node(j, k - 1));
                }
                below += cell;
            }
            panic!("the grid ends before the {level} point of coefficient {j}");
        };

        let draws = draws_of(&model, &data, 20_000);
        let normal = sample_normal_approximation(
            &model,
            &SamplingConfig { n_samples: 20_000, seed: 4 },
            "the normal law",
        )
        .expect("normal draws");
        let empirical = |samples: &Array2<f64>, j: usize, level: f64| {
            let mut column = samples.column(j).to_vec();
            column.sort_by(f64::total_cmp);
            column[(level * column.len() as f64) as usize]
        };
        let error = 1.0 / draws.ess.sqrt();
        for j in 0..3 {
            let row = marginals.row(j);
            let mean = (0..STEPS).map(|k| row[k] * node(j, k)).sum::<f64>() / row.sum();
            let off = (draws.posterior_mean[j] - mean).abs() / spread[j];
            assert!(off < 6.0 * error + 0.01, "mean of coefficient {j}: off by {off:.3}");
            for level in [0.025, 0.975] {
                let off = (empirical(&draws.samples, j, level) - quantile(j, level)) / spread[j];
                assert!(
                    off.abs() < 18.0 * error + 0.02,
                    "the {level} point of coefficient {j}: off by {off:.3} deviations"
                );
            }
        }
        let missed = (quantile(2, 0.975) - empirical(&normal.samples, 2, 0.975)) / spread[2];
        assert!(missed > 0.2, "the normal law misses the scale's upper point by {missed:.3}");
    }

    fn cube(side: usize) -> impl Iterator<Item = (usize, usize, usize)> {
        (0..side * side * side).map(move |i| (i / (side * side), i / side % side, i % side))
    }

    /// The units of the response are only units: a response 1024 times as large gives the same
    /// draws, with the location 1024 times as large and the log scale higher by `ln 1024`. A power
    /// of two leaves every rounding of the standardized fit as it was.
    #[test]
    fn location_scale_draws_follow_the_units_of_the_response() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1024);
        let rows: Vec<[f64; 2]> = (0..150)
            .map(|i| f64::from(i) / 37.0 - 2.0)
            .map(|x| [x, x.tanh() + 0.2 * standard_normal(&mut rng)])
            .collect();
        let larger: Vec<[f64; 2]> = rows.iter().map(|[x, y]| [*x, 1024.0 * y]).collect();
        let [first, second] = [&rows, &larger].map(|rows| {
            let (model, data) = location_scale_model("y ~ s(x)", rows);
            draws_of(&model, &data, 200).samples
        });
        let scale = first.ncols() - 1;
        for (small, large) in first.rows().into_iter().zip(second.rows()) {
            for j in 0..scale {
                let error = (large[j] / 1024.0 - small[j]).abs();
                assert!(error <= 1e-6 * (1.0 + small[j].abs()), "coefficient {j}: {error:.2e}");
            }
            let error = (large[scale] - 1024_f64.ln() - small[scale]).abs();
            assert!(error <= 1e-6, "log scale: {error:.2e}");
        }
    }
}

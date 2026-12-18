//! What two fitted models are compared by, from one fit of each.
//!
//! * The AIC. The conditional one, `−2ℓ + 2·edf`, takes the smoothing parameters as known and so
//!   favours the more flexible model. Wood, Pya and Säfken (2016, JASA) replace `edf = tr(F)` by
//!   `tr(F) + tr(XᵀWX·Σ_ρ)`, where `Σ_ρ` is the covariance the coefficients have because the
//!   smoothing parameters are estimated ([`UnifiedFitResult::smoothing_correction_first_order`]).
//! * The log predictive density of each row at the approximate predictor of a fit without it,
//!   which needs no other fit. The tail of the ratios between the densities at the fit and
//!   without the row says how much single rows decide. It does not change the densities.

use gam_problem::types::{
    GlmLikelihoodSpec, LikelihoodScaleMetadata, LikelihoodSpec, ResponseFamily,
};
use gam_solve::estimate::{EstimationError, UnifiedFitResult};
use gam_solve::inference::information_criteria::{CorrectedEdf, information_criteria};
use gam_solve::pirls::evaluate_full_log_likelihood_from_eta;
use gam_solve::psis::{WeightTailShape, pareto_smooth_weights};
use ndarray::ArrayView1;

/// How well a fit predicts the rows left out of it.
#[derive(Debug, Clone)]
pub struct AloElpd {
    /// The sum of the rows' log predictive densities.
    pub elpd: f64,
    /// Its standard error, `√(n · Var(rows))`. A single row has none.
    pub se: Option<f64>,
    /// The upper tail of the ratios of each row's density at the fit to the one without it.
    pub k_hat_max: Option<WeightTailShape>,
    /// The rows in that tail when it is heavier than `0.7`.
    pub n_k_bad: usize,
}

/// The criteria of one fit.
#[derive(Debug, Clone)]
pub struct ModelComparison {
    /// The log-likelihood at the fitted coefficients, with every constant.
    pub log_lik: f64,
    pub edf: CorrectedEdf,
    pub aic_conditional: f64,
    /// Absent where the fit has no covariance for its smoothing parameters.
    pub aic_corrected: Option<f64>,
    pub loo: Option<AloElpd>,
}

/// The criteria of `fit`, at its linear predictor `eta_hat` with the offset. `alo_eta_tilde` holds
/// each row's predictor in a fit without it. A custom family has no likelihood by rows here, so
/// it reports its own total and no predictive density.
pub fn model_comparison_from_unified(
    fit: &UnifiedFitResult,
    y: ArrayView1<'_, f64>,
    eta_hat: ArrayView1<'_, f64>,
    prior_weights: ArrayView1<'_, f64>,
    alo_eta_tilde: Option<ArrayView1<'_, f64>>,
) -> Result<ModelComparison, EstimationError> {
    let phi = fit.dispersion_phi()?;
    let fitted = match &fit.likelihood_family {
        Some(spec) => {
            let scale = reporting_scale(spec, &fit.likelihood_scale, phi);
            let glm = GlmLikelihoodSpec { spec: spec.clone(), scale };
            let rows = evaluate_full_log_likelihood_from_eta(y, eta_hat, &glm, prior_weights)?;
            Some((glm, rows))
        }
        None => None,
    };
    let log_lik = fitted.as_ref().map_or(fit.log_likelihood, |(_, rows)| rows.total());
    let criteria = information_criteria(fit, log_lik)?;
    let loo = match (alo_eta_tilde, &fitted) {
        (Some(eta), Some((glm, rows))) => {
            let left_out = evaluate_full_log_likelihood_from_eta(y, eta, glm, prior_weights)?;
            Some(alo_elpd(rows.pointwise(), left_out.pointwise(), left_out.total())?)
        }
        _ => None,
    };
    Ok(ModelComparison {
        log_lik,
        edf: criteria.edf,
        aic_conditional: criteria.aic_conditional,
        aic_corrected: criteria.aic_corrected,
        loo,
    })
}

/// The predictive density from the rows' log densities at the fit and without the row, of which
/// `elpd` is the sum.
fn alo_elpd(
    fitted: ArrayView1<'_, f64>,
    left_out: ArrayView1<'_, f64>,
    elpd: f64,
) -> Result<AloElpd, EstimationError> {
    let n = left_out.len();
    if n == 0 {
        return Err(EstimationError::InvalidInput(
            "a predictive density needs at least one row".to_string(),
        ));
    }
    let log_ratios = &fitted - &left_out;
    if let Some(row) = log_ratios.iter().position(|ratio| !ratio.is_finite()) {
        return Err(EstimationError::InvalidInput(format!(
            "row {row} has the log density {} at the fit and {} without it",
            fitted[row], left_out[row],
        )));
    }
    // A common factor does not change the shape of the tail.
    let largest = log_ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ratios: Vec<f64> = log_ratios.iter().map(|ratio| (ratio - largest).exp()).collect();
    let tail = pareto_smooth_weights(&ratios);
    let n_k_bad = match &tail {
        Some(tail) if matches!(tail.shape, WeightTailShape::Pareto(k_hat) if k_hat > 0.7) => {
            tail.tail_count
        }
        _ => 0,
    };
    Ok(AloElpd {
        elpd,
        se: (n > 1).then(|| (n as f64 * left_out.var(1.0)).sqrt()),
        k_hat_max: tail.map(|tail| tail.shape),
        n_k_bad,
    })
}

/// The scale at which the log-likelihood is a density of the response (#1583). A profiled Gaussian
/// has the estimated variance `phi`. Every other family states its own.
fn reporting_scale(
    spec: &LikelihoodSpec,
    scale: &LikelihoodScaleMetadata,
    phi: f64,
) -> LikelihoodScaleMetadata {
    match spec.response {
        ResponseFamily::Gaussian => match *scale {
            fixed @ LikelihoodScaleMetadata::FixedDispersion { .. } => fixed,
            LikelihoodScaleMetadata::ProfiledGaussian if phi.is_finite() && phi > 0.0 => {
                LikelihoodScaleMetadata::FixedDispersion { phi }
            }
            other => other,
        },
        _ => scale.clone(),
    }
}

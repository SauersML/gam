//! The cold start of an inner solve: the coefficients of a constant mean.

use super::*;
use gam_math::probability::standard_normal_quantile;

/// The coefficients an inner solve with no warm start begins from: the intercept
/// whose mean is the weighted mean response, in column zero, and zeros elsewhere.
/// In a model without an intercept column zero is a covariate, and gets the
/// coefficient that comes closest to that constant. For a column of ones the
/// factor is exactly one.
///
/// Where no linear predictor has that mean (an all-zero response under the log
/// link) the intercept stays zero and the solve judges the degenerate data
/// itself, instead of starting from an invented floor (#2469).
pub(crate) fn start_coefficients(
    x: &DesignMatrix,
    response: &ResponseFamily,
    inverse_link: &InverseLink,
    y: ArrayView1<f64>,
    priorweights: ArrayView1<f64>,
) -> Array1<f64> {
    let mut beta = Array1::<f64>::zeros(x.ncols());
    let (weighted_sum, total) = y
        .iter()
        .zip(priorweights)
        .fold((0.0, 0.0), |(sum, total), (&yi, &wi)| (sum + wi * yi, total + wi));
    if total > 0.0 {
        beta[0] = start_intercept(response, inverse_link, weighted_sum, total).unwrap_or(0.0);
    }
    if beta[0] != 0.0 {
        let (sum, squares) = x
            .extract_column(0)
            .iter()
            .zip(priorweights)
            .fold((0.0, 0.0), |(sum, squares), (&v, &w)| (sum + w * v, squares + w * v * v));
        beta[0] *= if squares > 0.0 { sum / squares } else { 0.0 };
    }
    beta
}

/// The linear predictor of the mean response. A probability is smoothed to
/// `(Σwy + ½)/(Σw + 1)`, which lies strictly inside `(0, 1)` for any response in
/// `[0, 1]` (until `Σw` nears 2⁵²), so no transform needs a clamp.
fn start_intercept(
    response: &ResponseFamily,
    inverse_link: &InverseLink,
    weighted_sum: f64,
    total: f64,
) -> Option<f64> {
    let mean = weighted_sum / total;
    let positive_mean = (mean > 0.0).then_some(mean);
    let prevalence = (weighted_sum + 0.5) / (total + 1.0);
    match inverse_link {
        InverseLink::Standard(StandardLink::Identity) => Some(mean),
        InverseLink::Standard(StandardLink::Log) if matches!(response, ResponseFamily::Binomial) => {
            Some(prevalence.ln())
        }
        InverseLink::Standard(StandardLink::Log) => positive_mean.map(f64::ln),
        InverseLink::Standard(StandardLink::Sqrt) => positive_mean.map(f64::sqrt),
        InverseLink::Standard(StandardLink::Inverse) => positive_mean.map(f64::recip),
        InverseLink::Standard(StandardLink::InverseSquared) => {
            positive_mean.map(|mean| (mean * mean).recip())
        }
        InverseLink::Standard(StandardLink::Logit) => Some((prevalence / (1.0 - prevalence)).ln()),
        InverseLink::Standard(StandardLink::Probit) => standard_normal_quantile(prevalence).ok(),
        InverseLink::Standard(StandardLink::CLogLog) | InverseLink::LatentCLogLog(_) => {
            Some((-(1.0 - prevalence).ln()).ln())
        }
        InverseLink::Standard(StandardLink::LogLog) => Some(-(-prevalence.ln()).ln()),
        InverseLink::Standard(StandardLink::Cauchit) => {
            Some((std::f64::consts::PI * (prevalence - 0.5)).tan())
        }
        InverseLink::Sas(_) | InverseLink::BetaLogistic(_) | InverseLink::Mixture(_) => {
            intercept_by_bisection(inverse_link, prevalence)
                .or_else(|| standard_normal_quantile(prevalence).ok())
        }
    }
}

/// The `η` with `μ(η) = mean` under an increasing link that has no closed-form
/// inverse, or the end of the widest bracket when `mean` lies outside it.
fn intercept_by_bisection(inverse_link: &InverseLink, mean: f64) -> Option<f64> {
    let excess = |eta: f64| {
        let jet = crate::mixture_link::inverse_link_jet_for_inverse_link(inverse_link, eta).ok()?;
        jet.mu.is_finite().then_some(jet.mu - mean)
    };
    let mut bound = 40.0;
    for _ in 0..8 {
        if excess(-bound)? <= 0.0 && excess(bound)? >= 0.0 {
            break;
        }
        bound *= 2.0;
    }
    if excess(-bound)? > 0.0 {
        return Some(-bound);
    }
    if excess(bound)? < 0.0 {
        return Some(bound);
    }
    let (mut lo, mut hi) = (-bound, bound);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if excess(mid)? > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

/// The Fisher working weights `w·(dμ/dη)²/V(μ)` at the cold P-IRLS start: the
/// coefficient guess [`start_coefficients`] that an inner solve with
/// no warm start begins from, pushed through the same working update that
/// solve's first iterate makes. It plays the part of the working weight at
/// `mustart` in mgcv's `initial.sp`: it needs no solve, so it exists wherever
/// an inner solve could refuse, and it follows the response's units exactly as
/// the fitted working weight does, because the start mean is the weighted mean
/// of `y`. The start is the unconstrained guess; shape constraints and coefficient
/// bounds only move it inside their cone during the solve.
pub(crate) fn start_working_weights(
    x: &DesignMatrix,
    y: ArrayView1<'_, f64>,
    priorweights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    config: &PirlsConfig,
) -> Result<Array1<f64>, EstimationError> {
    let beta = start_coefficients(
        x,
        &config.likelihood.spec.response,
        &config.link_kind,
        y,
        priorweights,
    );
    let eta = x.matrixvectormultiply(&beta) + &offset;
    Ok(working_rows(y, &eta, priorweights, &config.likelihood, &config.link_kind)?.0)
}

/// The Fisher working weights and the working response at the linear predictor `eta`. The score
/// of a row is its weight times what its response differs from `eta`.
pub(crate) fn working_rows(
    y: ArrayView1<'_, f64>,
    eta: &Array1<f64>,
    priorweights: ArrayView1<'_, f64>,
    likelihood: &GlmLikelihoodSpec,
    inverse_link: &InverseLink,
) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
    let mut mu = Array1::<f64>::zeros(eta.len());
    let mut weights = mu.clone();
    let mut z = mu.clone();
    WorkingRowRule::new(likelihood, inverse_link)?
        .fill(y, eta, priorweights, &mut mu, &mut weights, &mut z, None)?;
    Ok((weights, z))
}

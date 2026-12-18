//! Shared evaluation of the configured deterministic smoothing-parameter (ρ)
//! prior objective.
//!
//! The cost / gradient / Hessian of the configured [`RhoPrior`] is the same
//! math whether it is consumed by the custom-family outer objective or by the
//! REML/LAML runtime; only the *invalid-prior policy* differs between callers.
//! Custom-family handling surfaces malformed priors as hard errors, while the
//! REML runtime folds them into the objective as `+inf` cost (and `NaN`
//! gradient/Hessian) so the outer optimizer steps away from the offending
//! region. This module owns the single source of truth for the prior math and
//! lets each caller pick its policy explicitly via [`InvalidPriorPolicy`].
//!
//! For a single coordinate `r` (a log-precision, `λ = exp(r)`):
//!
//! * `Flat`           — cost 0, grad 0, Hessian 0.
//! * `Normal{mean,sd}`— with `inv_var = 1 / sd²`,
//!   cost `0.5 · (r − mean)² · inv_var`, grad `(r − mean) · inv_var`,
//!   Hessian `inv_var`.
//! * `GammaPrecision{shape,rate}` — Gamma(shape, rate) hyperprior on the
//!   precision `λ = exp(r)`, using the REML/LAML MAP-in-lambda convention and
//!   contributing (up to an additive constant) cost `rate · λ − (shape − 1) · r`,
//!   grad `rate · λ − (shape − 1)`, Hessian `rate · λ`.
//! * `Independent`    — one prior per coordinate; the same per-coordinate math
//!   summed/stacked, with nested `Independent` priors rejected as invalid.
//!
//! The Hessian is diagonal and is returned as `Some` only when at least one
//! diagonal entry is non-zero; an all-zero curvature contribution collapses to
//! `None` so callers can skip adding an empty block.

use gam_problem::RhoPrior;
use ndarray::{Array1, Array2};

/// Calibrated exponential rate `θ = −ln(tail_prob) / upper` of a
/// penalized-complexity prior, from the tail statement `P(d > upper) =
/// tail_prob` on the distance scale `d = exp(-ρ/2)`. Caller must validate the
/// hyperparameters first; with `0 < tail_prob < 1` and `upper > 0` the result
/// is finite and strictly positive.
pub(crate) fn pc_prior_rate(upper: f64, tail_prob: f64) -> f64 {
    -tail_prob.ln() / upper
}

/// Negative-log penalized-complexity prior contribution and its first/second
/// derivatives in the log-precision `r`, for calibrated rate `θ`. The objective
/// is minimized, so this returns the cost (up to the ρ-independent additive
/// constant `−ln(θ/2)`), gradient and Hessian:
///
/// ```text
/// cost = r/2 + θ exp(-r/2),  grad = 1/2 − (θ/2) exp(-r/2),  hess = (θ/4) exp(-r/2).
/// ```
///
/// The curvature is strictly positive (`θ > 0`), so the contribution is convex
/// and always supplies usable outer-Hessian information.
pub(crate) fn pc_prior_terms(theta: f64, r: f64) -> (f64, f64, f64) {
    let e = (-0.5 * r).exp();
    (0.5 * r + theta * e, 0.5 - 0.5 * theta * e, 0.25 * theta * e)
}

/// What a caller wants done when the configured prior is malformed (e.g. a
/// `Normal` with non-positive `sd`, a `GammaPrecision` with non-positive
/// `shape`, an `Independent` whose length disagrees with `ρ`, or a nested
/// `Independent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidPriorPolicy {
    /// Return a descriptive [`RhoPriorError`]. Used by custom-family handling,
    /// which validates configuration up front and reports problems precisely.
    HardError,
    /// Saturate the contribution so the outer optimizer is repelled: cost is
    /// `+inf` and gradient/Hessian entries are `NaN`. Used by the REML/LAML
    /// runtime, where the prior is one additive term inside a search.
    Saturate,
}

/// Structured malformed-prior diagnostic produced under
/// [`InvalidPriorPolicy::HardError`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RhoPriorError {
    /// A length / shape disagreement (e.g. an `Independent` prior whose number
    /// of coordinates does not match `ρ`).
    DimensionMismatch { reason: String },
    /// A structurally invalid prior, such as a nested `Independent` where a
    /// scalar prior is required.
    ConstraintViolation { reason: String },
}

impl RhoPriorError {
    pub(crate) fn dimension_mismatch(reason: String) -> Self {
        RhoPriorError::DimensionMismatch { reason }
    }

    pub(crate) fn constraint_violation(reason: String) -> Self {
        RhoPriorError::ConstraintViolation { reason }
    }
}

/// Cost, gradient, and (optional) diagonal Hessian of the configured ρ prior.
#[derive(Debug, Clone)]
pub struct RhoPriorEval {
    pub cost: f64,
    pub gradient: Array1<f64>,
    /// Diagonal Hessian, `Some` only when at least one entry is non-zero.
    pub hessian: Option<Array2<f64>>,
}

/// Per-coordinate scalar contribution `(cost, grad, hess)` of one *scalar*
/// prior at `r`, or a structured error when the scalar prior is malformed.
/// Nested `Independent` priors are not scalar and are rejected here.
pub(crate) fn scalar_terms(
    prior: &RhoPrior,
    r: f64,
    context: &str,
) -> Result<(f64, f64, f64), RhoPriorError> {
    match prior {
        RhoPrior::Flat => Ok((0.0, 0.0, 0.0)),
        RhoPrior::Normal { mean, sd } => {
            if !mean.is_finite() || !sd.is_finite() || *sd <= 0.0 {
                return Err(RhoPriorError::constraint_violation(format!(
                    "{context} Normal log-precision prior requires finite mean and sd > 0"
                )));
            }
            let inv_var = 1.0 / (*sd * *sd);
            let delta = r - *mean;
            Ok((0.5 * delta * delta * inv_var, delta * inv_var, inv_var))
        }
        RhoPrior::GammaPrecision { shape, rate } => {
            if !shape.is_finite() || *shape <= 0.0 || !rate.is_finite() || *rate < 0.0 {
                return Err(RhoPriorError::constraint_violation(format!(
                    "{context} Gamma precision prior requires shape > 0 and rate >= 0"
                )));
            }
            let lambda = gam_problem::checked_exp_log_strength(r).map_err(|error| {
                RhoPriorError::constraint_violation(format!("{context}: {error}"))
            })?;
            // Deterministic REML/LAML uses the MAP-in-lambda convention; rho samplers add the Jacobian.
            Ok((
                *rate * lambda - (*shape - 1.0) * r,
                *rate * lambda - (*shape - 1.0),
                *rate * lambda,
            ))
        }
        RhoPrior::PenalizedComplexity { upper, tail_prob } => {
            if !upper.is_finite() || *upper <= 0.0 {
                return Err(RhoPriorError::constraint_violation(format!(
                    "{context} penalized-complexity prior requires a finite upper > 0"
                )));
            }
            if !tail_prob.is_finite() || *tail_prob <= 0.0 || *tail_prob >= 1.0 {
                return Err(RhoPriorError::constraint_violation(format!(
                    "{context} penalized-complexity prior requires tail probability in (0, 1)"
                )));
            }
            let theta = pc_prior_rate(*upper, *tail_prob);
            Ok(pc_prior_terms(theta, r))
        }
        RhoPrior::Independent(_) => Err(RhoPriorError::constraint_violation(format!(
            "{context} must be a scalar rho prior, not a nested Independent prior"
        ))),
    }
}

/// Saturated contribution returned (under [`InvalidPriorPolicy::Saturate`])
/// when the prior is malformed: `+inf` cost, `NaN` gradient, `NaN` Hessian.
pub(crate) fn saturated(len: usize) -> RhoPriorEval {
    RhoPriorEval {
        cost: f64::INFINITY,
        gradient: Array1::from_elem(len, f64::NAN),
        hessian: Some(Array2::from_elem((len, len), f64::NAN)),
    }
}

/// Evaluate the configured ρ prior under the given invalid-prior `policy`.
///
/// On success returns the prior `cost`, `gradient`, and diagonal `hessian`
/// (the latter `Some` only when non-zero). Under [`InvalidPriorPolicy::Saturate`]
/// a malformed prior yields the saturated `+inf`/`NaN` contribution and never
/// errors; under [`InvalidPriorPolicy::HardError`] it returns the structured
/// [`RhoPriorError`].
pub fn evaluate(
    prior: &RhoPrior,
    rho: &Array1<f64>,
    policy: InvalidPriorPolicy,
) -> Result<RhoPriorEval, RhoPriorError> {
    match evaluate_strict(prior, rho) {
        Ok(eval) => Ok(eval),
        Err(err) => match policy {
            InvalidPriorPolicy::HardError => Err(err),
            InvalidPriorPolicy::Saturate => Ok(saturated(rho.len())),
        },
    }
}

/// Strict evaluation: always errors on a malformed prior. Policy mapping lives
/// in [`evaluate`].
pub(crate) fn evaluate_strict(prior: &RhoPrior, rho: &Array1<f64>) -> Result<RhoPriorEval, RhoPriorError> {
    let len = rho.len();
    let coordinates: Vec<(&RhoPrior, String)> = match prior {
        RhoPrior::Flat => {
            return Ok(RhoPriorEval { cost: 0.0, gradient: Array1::zeros(len), hessian: None });
        }
        RhoPrior::Normal { .. }
        | RhoPrior::GammaPrecision { .. }
        | RhoPrior::PenalizedComplexity { .. } => vec![(prior, "rho prior".to_string()); len],
        RhoPrior::Independent(priors) => {
            if priors.len() != len {
                return Err(RhoPriorError::dimension_mismatch(format!(
                    "Independent rho prior length mismatch: got {}, expected {}",
                    priors.len(),
                    len
                )));
            }
            let own = priors.iter().enumerate();
            own.map(|(idx, prior)| (prior, format!("rho prior coordinate {idx}"))).collect()
        }
    };
    let mut cost = 0.0;
    let mut gradient = Array1::<f64>::zeros(len);
    let mut hessian = Array2::<f64>::zeros((len, len));
    let mut any_hessian = false;
    for (idx, ((prior, name), &r)) in coordinates.iter().zip(rho.iter()).enumerate() {
        let (c, g, h) = scalar_terms(prior, r, name)?;
        cost += c;
        gradient[idx] = g;
        hessian[[idx, idx]] = h;
        any_hessian |= h != 0.0;
    }
    Ok(RhoPriorEval { cost, gradient, hessian: any_hessian.then_some(hessian) })
}

#[cfg(test)]
mod tests {
    use super::InvalidPriorPolicy::{HardError, Saturate};
    use super::*;
    use ndarray::array;

    /// Under both policies, which differ for a malformed prior only.
    #[test]
    fn the_slope_and_the_curvature_of_every_prior_are_those_of_its_cost() {
        let rho = array![-0.5, 0.25, 1.5, 0.7];
        for prior in [
            RhoPrior::Flat,
            RhoPrior::Normal { mean: 0.2, sd: 0.8 },
            RhoPrior::GammaPrecision { shape: 2.0, rate: 0.5 },
            RhoPrior::PenalizedComplexity { upper: 0.5, tail_prob: 0.05 },
            RhoPrior::Independent(vec![
                RhoPrior::Flat,
                RhoPrior::Normal { mean: -0.1, sd: 1.3 },
                RhoPrior::GammaPrecision { shape: 1.5, rate: 0.0 },
                RhoPrior::PenalizedComplexity { upper: 1.2, tail_prob: 0.01 },
            ]),
        ] {
            let beside = |k: usize, step: f64| {
                let mut rho = rho.clone();
                rho[k] += step;
                evaluate(&prior, &rho, HardError).expect("a valid prior")
            };
            let here = beside(0, 0.0);
            let other = evaluate(&prior, &rho, Saturate).expect("a valid prior");
            assert_eq!(
                (here.cost, &here.gradient, &here.hessian),
                (other.cost, &other.gradient, &other.hessian)
            );
            for k in 0..rho.len() {
                let (below, above) = (beside(k, -1e-6), beside(k, 1e-6));
                let slope = (above.cost - below.cost) / 2e-6;
                let off = (here.gradient[k] - slope).abs();
                assert!(off <= 1e-5, "{prior:?} at {k}: the slope is off by {off:e}");
                let bend = (above.gradient[k] - below.gradient[k]) / 2e-6;
                let off = (here.hessian.as_ref().map_or(0.0, |h| h[[k, k]]) - bend).abs();
                assert!(off <= 1e-5, "{prior:?} at {k}: the curvature is off by {off:e}");
            }
        }
    }

    /// The penalized-complexity prior says that `d = exp(-ρ/2)` is exponential and exceeds `upper`
    /// with probability `tail_prob`. So `P(ρ < r) = tail_prob^(exp(-r/2)/upper)`, and the slope of
    /// that is the density of `ρ`.
    #[test]
    fn the_penalized_complexity_prior_has_the_tail_it_states() {
        for (upper, tail_prob) in [(0.5_f64, 0.05_f64), (0.8, 0.02), (1.2, 0.01), (3.0, 0.25)] {
            let prior = RhoPrior::PenalizedComplexity { upper, tail_prob };
            let below = |r: f64| tail_prob.powf((-0.5 * r).exp() / upper);
            for r in [-2.0 * upper.ln(), -2.0, -0.3, 0.0, 1.7, 4.0] {
                let cost = evaluate(&prior, &array![r], HardError).expect("a valid prior").cost;
                let density = 0.5 * pc_prior_rate(upper, tail_prob) * (-cost).exp();
                let slope = (below(r + 1e-5) - below(r - 1e-5)) / 2e-5;
                let off = (density - slope).abs();
                assert!(off < 1e-8, "{prior:?} at {r}: {density}, not {slope}");
            }
        }
    }

    #[test]
    fn a_malformed_prior_is_refused_or_repels_the_search() {
        let rho = array![0.0, 0.0];
        let complexity = |upper, tail_prob| RhoPrior::PenalizedComplexity { upper, tail_prob };
        let nested = RhoPrior::Independent(vec![RhoPrior::Flat]);
        for prior in [
            RhoPrior::Normal { mean: 0.0, sd: -1.0 },
            complexity(0.0, 0.05),
            complexity(-1.0, 0.05),
            complexity(1.0, 0.0),
            complexity(1.0, 1.0),
            complexity(1.0, f64::NAN),
            RhoPrior::Independent(vec![nested, RhoPrior::Flat]),
        ] {
            let refusal = evaluate(&prior, &rho, HardError);
            assert!(matches!(refusal, Err(RhoPriorError::ConstraintViolation { .. })), "{prior:?}");
            let repelling = evaluate(&prior, &rho, Saturate).expect("a contribution");
            assert_eq!(repelling.cost, f64::INFINITY);
            assert!(repelling.gradient.iter().all(|value| value.is_nan()));
            assert!(repelling.hessian.iter().flatten().all(|value| value.is_nan()));
        }
        let short = evaluate(&RhoPrior::Independent(vec![RhoPrior::Flat]), &rho, HardError);
        assert!(matches!(short, Err(RhoPriorError::DimensionMismatch { .. })));
    }
}

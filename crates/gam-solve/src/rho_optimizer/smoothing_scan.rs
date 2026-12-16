//! Whether the criterion is lower than at a certified point anywhere along a
//! smoothing parameter.
//!
//! The first- and second-order tests of the certificate see one e-fold of `λ_k`
//! around the point. Towards `λ_k → ∞` and `λ_k → 0` the criterion levels off,
//! `V = V_∞ + c·e^{−ρ_k}` at the heavy end ([`rail_face`](super::rail_face)) and the
//! mirror image at the light one, and far enough out one e-fold changes it by less than
//! it resolves whatever the sign of `c`. Those tests then pass on a point the criterion
//! falls from by tens or hundreds further in. So the criterion itself is read along every
//! `ρ_k`, out to both ends of its interval.

use super::objective::OuterObjective;
use super::run::{
    OuterConfig, OuterResult, outer_dominance_band, outer_model_domain_bounds_template,
};
use crate::estimate::EstimationError;
use ndarray::Array1;

/// What [`scan_smoothing`] found.
pub(super) enum SmoothingScan {
    /// The criterion is nowhere lower by more than the dominance band. `at_infinity` lists
    /// the smoothing parameters it stays level in all the way out to the heavy end: their
    /// penalties hold completely, and a larger `λ_k` is the same fit.
    Minimum { evaluations: usize, at_infinity: Vec<usize> },
    /// The lowest state the scan reached.
    Falls { rho: Array1<f64>, value: f64 },
}

/// Read the criterion from the certified point `result` out to both ends of every `ρ_k`,
/// at two e-folds and then at doubling distances: the certificate has judged one e-fold,
/// and the distance to an end takes only its logarithm in evaluations.
///
/// "Lower" means by more than [`outer_dominance_band`], the decrease the certificate itself
/// leaves open plus the rounding of the two values, so a certified minimum is not refused
/// for being where the search is allowed to stop. Once one parameter has led to a lower
/// state, the next ones are read from there, and one new search starts below all of them.
///
/// A trial the criterion refuses says nothing about the certified point and is passed over.
pub(super) fn scan_smoothing(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    result: &OuterResult,
) -> Result<SmoothingScan, EstimationError> {
    let (lower, upper) = outer_model_domain_bounds_template(config, result.rho.len());
    let (mut rho, mut value) = (result.rho.clone(), result.final_value);
    let mut at_infinity = Vec::new();
    let mut evaluations = 0;
    let mut fell = false;
    for k in 0..obj.capability().theta_layout().rho_dim() {
        let (from, start) = (rho.clone(), value);
        for (end, outward) in [(lower[k], -1.0), (upper[k], 1.0)] {
            let mut level = end.is_finite() && from[k] != end;
            let mut distance = 2.0;
            let mut at_end = !level;
            while !at_end {
                let mut trial = from.clone();
                trial[k] = (from[k] + outward * distance).clamp(lower[k], upper[k]);
                at_end = trial[k] == end;
                distance *= 2.0;
                evaluations += 1;
                let cost = match obj.eval_cost(&trial) {
                    Ok(cost) if cost.is_finite() => cost,
                    Err(error) if error.is_fatal_outer_evaluation() => return Err(error),
                    _ => {
                        level = false;
                        continue;
                    }
                };
                level &= (cost - start).abs() <= outer_dominance_band(config, start, cost);
                if value - cost > outer_dominance_band(config, value, cost) {
                    (rho, value, fell) = (trial, cost, true);
                }
            }
            if level && outward > 0.0 {
                at_infinity.push(k);
            }
        }
    }
    Ok(if fell {
        SmoothingScan::Falls { rho, value }
    } else {
        SmoothingScan::Minimum { evaluations, at_infinity }
    })
}

#[cfg(test)]
#[path = "smoothing_scan_tests.rs"]
mod smoothing_scan_tests;

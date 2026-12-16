//! A smoothing parameter on the wrong side of its `λ → ∞` tail.
//!
//! As `λ_j = e^{ρ_j}` grows, the criterion approaches its limit as
//! `V = V_∞ + c·e^{−ρ_j}`, so `∂_jV = −c·e^{−ρ_j}` and `∂²_jV = −∂_jV`. With
//! `c > 0` the tail falls towards `λ = ∞`. With `c < 0` the slope points inward
//! and the curvature is negative: `λ = ∞` is a maximum along the coordinate, and
//! the criterion falls all the way in from it.
//!
//! Far out on such a tail both derivatives are below anything the criterion
//! resolves over one e-fold, so a test of the local quadratic model takes the
//! point for a minimum. The law itself says how far to look: a step `s` inward
//! lowers the criterion by `∂_jV·(e^s − 1)`, which reaches `2τ` at
//! `s = ln(1 + 2τ/∂_jV)`. One evaluation there decides.

use super::OuterThetaLayout;
use crate::estimate::EstimationError;
use ndarray::{Array1, Array2};

/// The free smoothing parameters whose derivatives are those of a tail that
/// falls inward: `∂_jV > 0` and `∂²_jV < 0`.
pub(super) fn inward_tail_coordinates(
    layout: OuterThetaLayout,
    railed: &[usize],
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
) -> Vec<usize> {
    (0..gradient.len())
        .filter(|&j| {
            layout.coordinate_is_log_smoothing(j)
                && !railed.contains(&j)
                && gradient[j] > 0.0
                && hessian[[j, j]] < 0.0
        })
        .collect()
}

/// Walk inward along each of `tails` from `rho`, where the criterion is `value`:
/// first to where the law predicts a decrease of `2·resolution`, then, once more
/// than `resolution` is measured, by doubling the step while the criterion falls.
/// Returns the lowest point reached, or `None` when no tail descends resolvably.
pub(super) fn descend_inward_tails(
    rho: &Array1<f64>,
    gradient: &Array1<f64>,
    tails: &[usize],
    lower: &Array1<f64>,
    value: f64,
    resolution: f64,
    mut criterion: impl FnMut(&Array1<f64>) -> Result<f64, EstimationError>,
) -> Option<Array1<f64>> {
    let mut point = rho.clone();
    let mut lowest = value;
    for &j in tails {
        let mut step = (2.0 * resolution / gradient[j]).ln_1p();
        let mut required = resolution;
        loop {
            let mut trial = point.clone();
            trial[j] = (rho[j] - step).max(lower[j]);
            // A trial the inner solve refuses ends this walk, as a rise does.
            let cost = criterion(&trial).unwrap_or(f64::INFINITY);
            if !(cost.is_finite() && lowest - cost > required) {
                break;
            }
            let on_face = trial[j] == lower[j];
            point = trial;
            lowest = cost;
            required = 0.0;
            if on_face {
                break;
            }
            step *= 2.0;
        }
    }
    (lowest < value).then_some(point)
}

#[cfg(test)]
#[path = "smoothing_tail_tests.rs"]
mod smoothing_tail_tests;

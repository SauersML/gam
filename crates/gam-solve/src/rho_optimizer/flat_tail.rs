//! Whether a point the search stopped at sits on a tail the criterion falls from.
//!
//! Towards `λ_k → ∞` and towards `λ_k → 0` the criterion levels off:
//! `V = V_∞ + c·e^{−ρ_k}` at the heavy end ([`rail_face`](super::rail_face)), and the
//! mirror image at the light one. Far enough out, the gradient and the curvature in `ρ_k`
//! are both below any resolution, whatever the sign of `c`. The first- and second-order
//! tests then pass on a point that is no minimum at all. The usual case is a penalty the
//! data contradict: as `λ_k → ∞` it becomes a constraint, the misfit it causes stays
//! bounded, and the search that has run out there sees a level criterion although `V`
//! falls by hundreds on the way in.
//!
//! The local model cannot tell the two signs apart, so the criterion has to: walk every
//! level coordinate inward together until each shows its sign. A refused point is asked the
//! same question about its railed coordinates, whose slope may already show (#2392).

use super::run::{OuterConfig, outer_dominance_band, outer_model_domain_bounds_template};
use super::{OuterEvalOrder, OuterObjective, OuterResult};
use crate::estimate::EstimationError;
use ndarray::Array1;

/// What [`walk_inward`] found.
pub(super) enum FlatTail {
    /// The point's own model rises inward in every coordinate, so nothing was evaluated.
    Rises,
    /// The criterion does not fall inward from the point.
    Minimum,
    /// The lowest state on the way in; its value is lower than the point's own by more
    /// than the dominance band.
    Falls { rho: Array1<f64>, value: f64 },
}

/// Walk the smoothing parameters of `result` inward, all of them or those in `among`.
///
/// A coordinate walks when the point's own quadratic model does not raise the criterion by
/// more than the dominance band ([`outer_dominance_band`]) over one e-fold of `λ_k` inward,
/// towards the farther end of its interval. All of them move together, so the number of
/// evaluations does not grow with their number. One leaves the walk once the
/// criterion rises inward by more than the band per e-fold, or at the end of its interval;
/// the next trial has it back where it was. Once the criterion has fallen, the
/// walk goes on for as long as it keeps falling, so a search can start from near the lower
/// basin and not from the edge of the tail.
///
/// On a tail the slope grows at most like `e^s` over `s` e-folds. A slope below the band
/// `b` is therefore still below `√b` half of `ln(1/b)` further in: that is the stride, and
/// it cannot step over the place where the slope first shows.
///
/// A trial the criterion refuses ends the walk. It says nothing about the point.
pub(super) fn walk_inward(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &OuterResult,
    among: Option<&[usize]>,
) -> Result<FlatTail, EstimationError> {
    let (rho, value) = (&result.rho, result.final_value);
    let Some(gradient) = result.final_gradient() else {
        return Ok(FlatTail::Rises);
    };
    let (lower, upper) = outer_model_domain_bounds_template(config, rho.len());
    let level = outer_dominance_band(config, value, value);
    let mut walking: Vec<(usize, f64)> = (0..obj.capability().theta_layout().rho_dim())
        .filter(|k| among.is_none_or(|among| among.contains(k)))
        .filter(|&k| lower[k].is_finite() && upper[k].is_finite())
        .map(|k| (k, if rho[k] - lower[k] > upper[k] - rho[k] { -1.0 } else { 1.0 }))
        .filter(|&(k, inward)| {
            let curvature = result.final_hessian.as_ref().map_or(0.0, |h| h[[k, k]]);
            inward * gradient[k] + 0.5 * curvature <= level
        })
        .collect();
    if walking.is_empty() {
        return Ok(FlatTail::Rises);
    }
    let stride = (-0.5 * level.ln()).max(1.0);
    let mut reach = 0.0;
    let mut lowest: Option<(Array1<f64>, f64)> = None;
    while !walking.is_empty() {
        reach += stride;
        let mut trial = rho.clone();
        for &(k, inward) in &walking {
            trial[k] = (rho[k] + inward * reach).clamp(lower[k], upper[k]);
        }
        let eval = match obj.eval_with_order(&trial, OuterEvalOrder::ValueAndGradient) {
            Ok(eval) if eval.cost.is_finite() => eval,
            Err(error) if error.is_fatal_outer_evaluation() => return Err(error),
            _ => {
                log::debug!(
                    "[CERTIFICATE] {context}: the walk inward along the coordinates \
                     {walking:?} stopped {reach:.1} e-folds in, where the criterion refused"
                );
                break;
            }
        };
        walking.retain(|&(k, inward)| {
            trial[k] > lower[k] && trial[k] < upper[k] && inward * eval.gradient[k] <= level
        });
        let floor = lowest.as_ref().map_or(value, |(_, lowest)| *lowest);
        if floor - eval.cost > outer_dominance_band(config, floor, eval.cost) {
            lowest = Some((trial, eval.cost));
        } else if lowest.is_some() {
            break;
        }
    }
    Ok(lowest.map_or(FlatTail::Minimum, |(rho, value)| FlatTail::Falls { rho, value }))
}

#[cfg(test)]
#[path = "flat_tail_tests.rs"]
mod flat_tail_tests;

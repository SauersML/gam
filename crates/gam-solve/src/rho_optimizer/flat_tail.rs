//! Whether a point the search stopped at sits on a tail the criterion falls from.
//!
//! Towards `λ_k → ∞` and towards `λ_k → 0` the criterion levels off:
//! `V = V_∞ + c·e^{−ρ_k}` at the heavy end ([`rail_face`](super::rail_face)), and the
//! mirror image at the light one. Far enough out, one e-fold of `λ_k` changes `V` by less
//! than the criterion resolves, whatever the sign of `c`, and every local test passes. With
//! `c > 0` that is right: the end of the tail is the optimum. With `c < 0` the criterion
//! falls all the way back from the tail. A first step can jump there from a good start (one
//! smooth on 100,000 rows: from `ρ = 11` to the bound at 28), or a start can lie there, and
//! the search then stops where it would be certified, although the criterion falls by tens or
//! hundreds further on.
//!
//! The local model cannot tell the two apart, so the criterion has to: walk every
//! coordinate that shows no minimum, all together, until each shows its slope. A refused
//! point is asked the same question about its railed coordinates (#2392).

use super::bridges::evaluate_with_certificate_evidence;
use super::decrement_bands::{coordinate_parts, outer_value_band};
use super::run::{
    OuterConfig, outer_dominance_band, outer_model_domain_bounds_template,
    outer_value_agreement_bound, terminal_state_is_reset,
};
use super::{OuterEvalOrder, OuterObjective, OuterResult};
use crate::estimate::outer_eval_capture::RhoGradientParts;
use ndarray::Array1;

/// What [`walk_tails`] found.
pub(super) enum FlatTail {
    /// In every coordinate the point's own model shows a minimum, or nothing can show further
    /// along ([`nothing_ahead`]), so nothing was evaluated.
    Settled,
    /// The criterion does not fall along the coordinates that walked, or by no more than its
    /// values can be trusted to.
    Minimum,
    /// A state whose value is lower than the point's own by more than the dominance band and the
    /// errors both values were computed with: the first one that shows a slope, or the lowest
    /// where none does.
    Falls { rho: Array1<f64>, value: f64 },
}

/// The sizes of the terms a smoothing parameter's slope is the sum of, added up: the penalty's
/// energy, the two log determinants together (each is about `rank/2` where the penalty is heavy,
/// and what is left of them is what the data hold against it), the change of the curvature with
/// the coefficients, which can have either sign, and everything else in the slope.
fn slope_size(part: &RhoGradientParts, slope: f64) -> f64 {
    let determinants = part.logdet_h - part.mode_response_logdet_h + part.logdet_s;
    let known = [part.fixed_beta, determinants, part.mode_response_logdet_h];
    known.map(f64::abs).iter().sum::<f64>() + (slope - known.iter().sum::<f64>()).abs()
}

/// Whether the rest of the way `way` from here, `room` e-folds long, can lower the criterion by
/// no more than about the band `b = level`, so that it needs no trial. Two cases:
///
/// * The terms stay so small that their growth by `e^room` keeps them below `b`.
/// * The way leads out of an end. The terms add up to less than `√b`, and either the penalty holds
///   its whole rank and gets heavier, or it holds none and gets lighter. Every term is then on
///   its last stretch and decays like `e^{−s}`, so all that is left of the way changes the
///   criterion by the slope, up to `O(b)`.
fn nothing_ahead(part: &RhoGradientParts, slope: f64, way: f64, room: f64, level: f64) -> bool {
    let (size, small) = (slope_size(part, slope), level.sqrt());
    let out_of_an_end = part.penalty_share.is_some_and(|share| {
        let shared = if way > 0.0 { part.rank as f64 - share } else { share };
        0.5 * shared.abs() <= small
    });
    size * room.exp() <= level || (size <= small && out_of_an_end && -way * slope <= level)
}

/// The e-folds left from `at` to the end of the interval that `way` leads to.
fn room(k: usize, way: f64, at: f64, lower: &Array1<f64>, upper: &Array1<f64>) -> f64 {
    if way < 0.0 { at - lower[k] } else { upper[k] - at }
}

/// The smoothing parameters of `result` that show no minimum there, each with its way:
/// the way its slope falls for `downhill = -1`, the other way for `1`.
///
/// A coordinate shows none when neither its slope that way nor its curvature raises the criterion
/// by more than the dominance band `b` ([`outer_dominance_band`]) over one e-fold of `λ_k`,
/// and its interval has that e-fold left. A curvature above that shows a minimum, which the
/// search reaches by itself however steep the slope is (#2454). A way on which nothing can show
/// ([`nothing_ahead`]) is left out.
fn level_coordinates(
    config: &OuterConfig,
    rho_dim: usize,
    result: &OuterResult,
    downhill: f64,
) -> Vec<(usize, f64)> {
    let Some(gradient) = result.final_gradient() else {
        return Vec::new();
    };
    let rho = &result.rho;
    let (lower, upper) = outer_model_domain_bounds_template(config, rho.len());
    let level = outer_dominance_band(config, result.final_value, result.final_value);
    (0..rho_dim)
        .filter(|&k| lower[k].is_finite() && upper[k].is_finite())
        .map(|k| (k, if gradient[k] > 0.0 { downhill } else { -downhill }))
        .filter(|&(k, way)| {
            let room = room(k, way, rho[k], &lower, &upper);
            let curvature = result.final_hessian.as_ref().map_or(0.0, |h| h[[k, k]]);
            room >= 1.0
                && (way * gradient[k]).max(0.0) + 0.5 * curvature <= level
                && coordinate_parts(config, &result.final_parts, k)
                    .is_none_or(|part| !nothing_ahead(part, gradient[k], way, room, level))
        })
        .collect()
}

/// Whether [`walk_tails`] would evaluate anything from `result`.
pub(super) fn shows_level_coordinates(
    config: &OuterConfig,
    rho_dim: usize,
    result: &OuterResult,
) -> bool {
    [-1.0, 1.0].iter().any(|&way| !level_coordinates(config, rho_dim, result, way).is_empty())
}

/// Walk the smoothing parameters of `result` that show no minimum there
/// ([`level_coordinates`]), all of them or those in `among`: each the way its slope falls, and
/// each the other way.
///
/// All of them move together and each is judged by its own slope, so the number of evaluations
/// does not grow with their number. One leaves once the criterion rises by more than the
/// dominance band `b` ([`outer_dominance_band`]) per e-fold, or at the end of its interval; the
/// next trial has it back where it was.
///
/// The walk ends at the first lower state where a walking coordinate has a slope above `b`: a
/// search sees that slope, reaches the minimum with its curvature, and is walked from there
/// again. A lower state without a slope ends nothing: a coordinate that gains a little at once
/// must not hide another that falls by hundreds further out.
///
/// Every term of the criterion is a transition in `ρ_k` whose slope grows at most like `e^s`
/// over `s` e-folds. A slope is the difference of such terms ([`slope_size`]), and it can be small
/// because they cancel, so their sizes are added up: the largest sum `g` among the walking
/// coordinates bounds every slope by `√b` until `ln(√b/g)` further on. That is the stride, and
/// it cannot step over the place where a slope first shows. A coordinate leaves the walk where
/// nothing can show on the rest of its way ([`nothing_ahead`]). An evaluation that publishes no
/// terms leaves `g` the slope itself, or the rounding of the criterion where that is larger.
///
/// A trial the criterion refuses says nothing about the point. Where several coordinates
/// moved, each half of them then walks by itself, and so on, so one that leads to a refusal
/// does not hide the others; a coordinate refused alone ends that way. A half goes on from the
/// last trial that all of them got through, where none of its slopes showed. That holds for a trial
/// that ends in an error too: the point is certified without it. Each group starts from
/// the baseline the point itself was evaluated from: where the inner problem has two modes, the
/// last trial can have left it in the worse one, which would hide a fall.
///
/// Towards either end the penalized Hessian can lose its condition, and the criterion is then
/// computed with an error far above the band `b`. A trial is lower only by what exceeds `b`
/// and the evaluation errors of both values ([`outer_value_band`]).
pub(super) fn walk_tails(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &OuterResult,
    among: Option<&[usize]>,
) -> FlatTail {
    let (rho, value) = (&result.rho, result.final_value);
    let Some(gradient) = result.final_gradient() else {
        return FlatTail::Settled;
    };
    let (lower, upper) = outer_model_domain_bounds_template(config, rho.len());
    let level = outer_dominance_band(config, value, value);
    let rounding = outer_value_agreement_bound(value, value);
    let mut walked = false;
    let own_error = result.criterion_certificate.as_ref().and_then(|own| own.value_band);
    let own_error = own_error.unwrap_or_else(|| outer_value_band(config, value, None));
    let mut lowest: Option<(Array1<f64>, f64, f64)> = None;
    let sizes = |parts: &[RhoGradientParts], slopes: &Array1<f64>| -> Array1<f64> {
        let size = |(k, &slope): (usize, &f64)| match coordinate_parts(config, parts, k) {
            Some(part) => slope_size(part, slope).max(f64::EPSILON),
            None => slope.abs().max(rounding),
        };
        slopes.iter().enumerate().map(size).collect()
    };
    for downhill in [-1.0, 1.0] {
        let rho_dim = obj.capability().theta_layout().rho_dim();
        let mut walking = level_coordinates(config, rho_dim, result, downhill);
        walking.retain(|(k, _)| among.is_none_or(|among| among.contains(k)));
        let mut groups = vec![(walking, 0.0, sizes(&result.final_parts, gradient))];
        while let Some((mut walking, mut passed, mut terms)) = groups.pop() {
            if !walking.is_empty() && terminal_state_is_reset(obj, config) {
                obj.reset();
            }
            while !walking.is_empty() {
                walked = true;
                let steepest = walking.iter().map(|&(k, _)| terms[k]).fold(0.0, f64::max);
                let reach = passed + (0.5 * level.ln() - steepest.min(level).ln()).max(1.0);
                let mut trial = rho.clone();
                for &(k, way) in &walking {
                    trial[k] = (rho[k] + way * reach).clamp(lower[k], upper[k]);
                }
                let (eval, evidence) = evaluate_with_certificate_evidence(true, || {
                    obj.eval_with_order(&trial, OuterEvalOrder::ValueAndGradient)
                });
                let eval = match eval {
                    Ok(eval) if eval.cost.is_finite() => eval,
                    _ => {
                        if walking.len() > 1 {
                            let half = walking.len().div_ceil(2);
                            groups.extend(
                                walking
                                    .chunks(half)
                                    .map(|half| (half.to_vec(), passed, terms.clone())),
                            );
                        }
                        log::info!(
                            "[CERTIFICATE] {context}: the walk along the smoothing parameters \
                             {walking:?} stopped {reach:.1} e-folds out, where the criterion \
                             refused"
                        );
                        break;
                    }
                };
                log::debug!(
                    "[CERTIFICATE] {context}: {reach:.1} e-folds along {walking:?} the criterion \
                     changes by {:.6e}",
                    eval.cost - value
                );
                let slopes = &eval.gradient;
                (passed, terms) = (reach, sizes(&evidence.parts, slopes));
                let slope_shows = walking.iter().any(|&(k, _)| slopes[k].abs() > level);
                walking.retain(|&(k, way)| {
                    let room = room(k, way, trial[k], &lower, &upper);
                    room > 0.0
                        && way * slopes[k] <= level
                        && coordinate_parts(config, &evidence.parts, k)
                            .is_none_or(|part| !nothing_ahead(part, slopes[k], way, room, level))
                });
                let error = outer_value_band(config, eval.cost, Some(&evidence));
                let (floor, floor_error) =
                    lowest.as_ref().map_or((value, own_error), |&(_, value, error)| (value, error));
                let (fall, errors) = (floor - eval.cost, floor_error + error);
                let band = outer_dominance_band(config, floor, eval.cost);
                if fall > band + errors {
                    if slope_shows {
                        return FlatTail::Falls { rho: trial, value: eval.cost };
                    }
                    lowest = Some((trial, eval.cost, error));
                } else if fall > band {
                    log::info!(
                        "[CERTIFICATE] {context}: {reach:.1} e-folds along {walking:?} the \
                         criterion is {fall:.6e} lower, but its values carry errors of up to \
                         {errors:.6e}, so the fall is not counted"
                    );
                }
            }
        }
    }
    match lowest {
        Some((rho, value, _)) => FlatTail::Falls { rho, value },
        None if walked => FlatTail::Minimum,
        None => FlatTail::Settled,
    }
}

#[cfg(test)]
#[path = "flat_tail_tests.rs"]
mod flat_tail_tests;

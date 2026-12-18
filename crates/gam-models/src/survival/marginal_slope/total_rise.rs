//! A marginal-slope fit averaged over the total rise of its baseline (gam#4644).
//!
//! When every row enters late, no row says how high the index already is at its entry. On each of
//! the paths of `frozen_time_limit` an intercept then runs to infinity while the time block's
//! coefficients `γ ≥ 0` shrink to zero in proportion, and the likelihood stays finite. It often
//! grows all the way, so there is no best fit, although the posterior is as proper as any other:
//! the volume `γ` can take shrinks as a power of the total rise `T = Σγ`.
//!
//! `T` goes to zero on all of these paths, so a fit whose `T` is held has a best fit. For a place
//! `c > 0` let `h_c(γ) = ½κ(T/c − 1)²`. Over `u = ln c`,
//!
//! `∫ e^{−h_c(γ)} du = ∫ e^{−κ(v−1)²/2} dv/v = √(2π/κ)·(1 + O(1/κ))`
//!
//! whatever `γ` is. The posterior is therefore the average over `u` of the held posteriors, and
//! `κ` cancels. With `V_c` the criterion of the fit held at `c`, the criterion is
//! `V = −ln ∫ √(κ/2π)·e^{−V_c} du`, with the gradient `E[V_c′]` and the Hessian
//! `E[V_c″] − Cov(V_c′)`. Every such fit goes this way, whether its likelihood has a best fit or
//! not.

use super::*;
use crate::custom_family::{
    CustomFamilyError, EvalMode, HeldMode, SharedCustomFamilyHyperLayout,
};
use crate::exact_mode_branch::{ExactCoefficientModeBranch, OuterWalkSignals};
use gam_problem::{HeldDirection, JointPenaltyBundle};
use gam_solve::line_average::{HOLD_OVER_DATA, Line, LineError, LinePoint, average_over_line};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

/// The error, in log density, up to which the first average is worked out. It only finds where the
/// posterior is on the line and how wide, and every later average runs over places set by it.
const FINDING: f64 = 0.1;

/// The weighted events of a fit whose rows leave the total rise of the baseline open; `None` for
/// every other fit. A baseline with a chart of its own rises whatever the time block does.
pub(super) fn events_of_an_open_rise(
    spec: &SurvivalMarginalSlopeTermSpec,
    entry_at_origin: &Array1<bool>,
) -> Option<f64> {
    let own_chart =
        matches!(spec.baseline_hyper, SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { .. });
    let every_row_enters_late = spec
        .weights
        .iter()
        .zip(entry_at_origin)
        .all(|(&weight, &at_origin)| weight <= 0.0 || !at_origin);
    let events = spec.weights.dot(&spec.event_target);
    (!own_chart && every_row_enters_late && events > 0.0).then_some(events)
}

/// The held modes of one evaluation at their places on the line.
pub(super) type HeldModes = Vec<(f64, HeldMode)>;

/// The averaged criterion at one point of the search.
pub(super) struct AveragedCriterion {
    pub(super) objective: f64,
    pub(super) gradient: Array1<f64>,
    /// `None` where it was not asked for or some place has none.
    pub(super) hessian: Option<Array2<f64>>,
    pub(super) modes: HeldModes,
}

pub(super) struct TotalRise {
    /// The time block's own columns, whose coefficients add up to the rise. They come first.
    columns: usize,
    stiffness: f64,
    resolution: f64,
    /// The line of `ln c`, and whether the first average has found the posterior on it.
    line: Cell<(Line, bool)>,
    signals: OuterWalkSignals,
    /// Each place follows its own mode through the search.
    branches: RefCell<BTreeMap<u64, ExactCoefficientModeBranch>>,
}

impl TotalRise {
    /// The average of a fit with `events` weighted events on `rows` rows. `start` is the total rise
    /// of the coefficients the search starts from.
    pub(super) fn new(
        events: f64,
        rows: usize,
        columns: usize,
        start: Option<f64>,
        signals: OuterWalkSignals,
    ) -> Option<Self> {
        let centre = start.filter(|rise| *rise > 0.0).map_or(0.0, f64::ln);
        Some(Self {
            columns,
            stiffness: HOLD_OVER_DATA * events,
            resolution: gam_solve::rho_optimizer::criterion_statistical_resolution(rows)?,
            line: Cell::new((Line::Whole { centre, scale: 1.0, reach: [centre; 2] }, false)),
            signals,
            branches: RefCell::new(BTreeMap::new()),
        })
    }

    /// The criterion at `theta = [rho | …]`, with the derivatives `mode` asks for. `solved` are the
    /// modes of a value-only evaluation at the same point.
    pub(super) fn evaluate(
        &self,
        family: &SurvivalMarginalSlopeFamily,
        blocks: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
        [theta, rho]: [&Array1<f64>; 2],
        layout: &SharedCustomFamilyHyperLayout,
        solved: HeldModes,
        mode: EvalMode,
    ) -> Result<AveragedCriterion, CustomFamilyError> {
        let mut solved: BTreeMap<u64, CustomFamilyJointHyperModeSelection> =
            solved.into_iter().map(|(place, held)| (place.to_bits(), held.selection)).collect();
        let mut price = |place: f64, next: Option<&LinePoint<HeldMode>>, mode: EvalMode| {
            let options = self.held_at(place, blocks, options)?;
            let mut branches = self.branches.borrow_mut();
            let branch = branches
                .entry(place.to_bits())
                .or_insert_with(|| ExactCoefficientModeBranch::new(self.signals.clone()));
            let selection = match solved.remove(&place.to_bits()) {
                Some(selection) => upgrade_custom_family_joint_hyper_mode_shared(
                    family, blocks, &options, rho, Arc::clone(layout), selection, mode,
                )?,
                None => {
                    let (_, mut starts) = branch.candidates(mode, theta, rho);
                    starts.extend(next.map(|next| Some(next.carried.selection.result.warm_start.clone())));
                    evaluate_custom_family_joint_hyper_best_mode_shared(
                        family, blocks, &options, rho, Arc::clone(layout), &starts, mode,
                    )?
                }
            };
            let result = &selection.result;
            branch.record_value(mode, theta, result.warm_start.clone(), result.inner_converged);
            if !result.inner_converged {
                return Err(CustomFamilyError::trial_point(format!(
                    "the fit with its total rise held at {:.3e} did not converge",
                    place.exp()
                )));
            }
            Ok(LinePoint {
                cost: result.objective - 0.5 * (self.stiffness / std::f64::consts::TAU).ln(),
                mean: Array1::zeros(0),
                variance: Array1::zeros(0),
                carried: HeldMode { share: 0.0, options, selection: selection.without_row_caches() },
            })
        };
        let named = |error| match error {
            LineError::Point(error) => error,
            error => CustomFamilyError::trial_point(format!(
                "the average over the total rise of the baseline: {error}"
            )),
        };
        if let (line, false) = self.line.get() {
            let first = average_over_line(line, FINDING, |place, next| {
                price(place, next, EvalMode::ValueOnly)
            })
            .map_err(named)?;
            let centre: f64 = first.nodes.iter().map(|node| node.weight * node.place).sum();
            let spread: f64 = first
                .nodes
                .iter()
                .map(|node| node.weight * (node.place - centre).powi(2))
                .sum();
            let scale = if spread > 0.0 { spread.sqrt() } else { 1.0 };
            log::debug!(
                "[survival-marginal-slope/total-rise] ln T is about {centre:.3} ± {scale:.3} at the start"
            );
            self.line.set((Line::Whole { centre, scale, reach: [centre; 2] }, true));
        }
        let average =
            average_over_line(self.line.get().0, self.resolution, |place, next| price(place, next, mode))
                .map_err(named)?;
        let modes: HeldModes = average
            .nodes
            .into_iter()
            .map(|node| (node.place, HeldMode { share: node.weight, ..node.point.carried }))
            .collect();
        let followed = modes.iter().any(|(_, held)| held.selection.result.warm_start.was_followed());
        self.signals.mode_was_followed.store(followed, Ordering::Relaxed);
        let (gradient, hessian) = averaged_derivatives(&modes, theta.len(), mode);
        Ok(AveragedCriterion { objective: average.cost, gradient, hessian, modes })
    }

    /// `options` with the total rise held near `e^place`.
    fn held_at(
        &self,
        place: f64,
        blocks: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<BlockwiseFitOptions, CustomFamilyError> {
        let width = blocks.iter().map(|block| block.design.ncols()).sum();
        let mut direction = Array1::<f64>::zeros(width);
        direction.slice_mut(s![..self.columns]).fill(1.0);
        let rise = place.exp();
        let hold = HeldDirection { direction, strength: self.stiffness / (rise * rise), place: rise };
        let bundle = JointPenaltyBundle::new(Arc::new(Vec::new()), Vec::new(), width)
            .and_then(|bundle| bundle.holding(hold))
            .map_err(CustomFamilyError::trial_point)?;
        Ok(BlockwiseFitOptions { joint_penalties: Some(Arc::new(bundle)), ..options.clone() })
    }
}

/// `E[V′]` and `E[V″] − Cov(V′)` over the places, as far as `mode` asks for them.
fn averaged_derivatives(
    modes: &[(f64, HeldMode)],
    coordinates: usize,
    mode: EvalMode,
) -> (Array1<f64>, Option<Array2<f64>>) {
    let mut gradient = Array1::<f64>::zeros(coordinates);
    if matches!(mode, EvalMode::ValueOnly) {
        return (gradient, None);
    }
    for (_, held) in modes {
        gradient.scaled_add(held.share, &held.selection.result.gradient);
    }
    if !matches!(mode, EvalMode::ValueGradientHessian) {
        return (gradient, None);
    }
    let mut hessian = Array2::<f64>::zeros((coordinates, coordinates));
    for (_, held) in modes {
        let result = &held.selection.result;
        let Some(curvature) = result.outer_hessian.as_ref() else {
            return (gradient, None);
        };
        hessian.scaled_add(held.share, curvature);
        let away = &result.gradient - &gradient;
        for (mut row, &part) in hessian.rows_mut().into_iter().zip(&away) {
            row.scaled_add(-held.share * part, &away);
        }
    }
    (gradient, Some(hessian))
}

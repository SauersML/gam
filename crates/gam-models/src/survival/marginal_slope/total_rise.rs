//! A marginal-slope fit averaged over the total rise of its baseline (gam#4644).
//!
//! When every row enters late, no row says how high the index already is at its entry. On each of
//! the paths of `frozen_time_limit` an intercept then runs to infinity while the time block's
//! coefficients `γ ≥ 0` shrink to zero in proportion, and the likelihood stays finite. It often
//! grows all the way, so there is no best fit, although the posterior is proper: per unit of `ln T`,
//! with `T = Σγ` the total rise, the volume of the `p` coefficients `γ` shrinks as `T^p`. Each of the
//! `q` coefficients of the marginal and the slope that no penalty holds grows as `1/T` on the way,
//! and its posterior widens in proportion. So the density falls as `T^{p−q}`, and the posterior is
//! proper exactly for `p > q`.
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
    CustomFamilyError, EvalMode, HeldMode, SharedCustomFamilyHyperLayout, unpenalized_directions,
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
    /// The average of a fit with `events` weighted events. `blocks` are its time, marginal and slope
    /// block, `columns` the time block's own columns, and `start` the total rise of the coefficients
    /// the search starts from. Refused where the posterior is improper.
    pub(super) fn new(
        events: f64,
        columns: usize,
        blocks: &[ParameterBlockSpec],
        start: Option<f64>,
        signals: OuterWalkSignals,
    ) -> Result<Self, SurvivalMarginalSlopeError> {
        let shrinking = blocks[0].design.ncols();
        let growing = unpenalized_directions(&blocks[1..])
            .map_err(|reason| SurvivalMarginalSlopeError::NumericalFailure { reason })?
            .ncols();
        if shrinking <= growing {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "every row enters late, so the data do not say how far the baseline rises, and \
                     here the posterior has no mean: as the rise goes to zero, {growing} \
                     coefficients of the marginal and slope formulas that no penalty holds grow \
                     without bound, against {shrinking} time columns. Penalize the terms of the two \
                     formulas or give the baseline more time columns: it needs at least {}",
                    growing + 1,
                ),
            });
        }
        let rows = blocks[0].design.nrows();
        let resolution = gam_solve::rho_optimizer::criterion_statistical_resolution(rows)
            .ok_or_else(|| SurvivalMarginalSlopeError::InvalidInput {
                reason: "a marginal-slope fit needs at least one row".to_string(),
            })?;
        let centre = start.filter(|rise| *rise > 0.0).map_or(0.0, f64::ln);
        Ok(Self {
            columns,
            stiffness: HOLD_OVER_DATA * events,
            resolution,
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

#[cfg(test)]
mod tests {
    use super::super::frozen_time_limit::tests::family;
    use super::*;
    use crate::custom_family::CustomFamilyHyperLayout;
    use ndarray::array;

    /// The late-entry rows of `frozen_time_limit` with one time column. A ridge holds the marginal
    /// coefficients and one the slope, so no held fit touches a bound and the criterion is smooth.
    struct Rows {
        family: SurvivalMarginalSlopeFamily,
        blocks: Vec<ParameterBlockSpec>,
    }

    impl Rows {
        fn new() -> Self {
            let mut family = family(None);
            let shape = array![[0.9], [0.05], [0.3]];
            let column = |design: &DesignMatrix| DesignMatrix::from(design.to_dense().dot(&shape));
            family.design_entry = column(&family.design_entry);
            family.design_exit = column(&family.design_exit);
            family.design_derivative_exit = column(&family.design_derivative_exit);
            let block = |name: &str, design: DesignMatrix, start: Array1<f64>| {
                let width = start.len();
                ParameterBlockSpec {
                    name: name.to_string(),
                    offset: Array1::zeros(design.nrows()),
                    design,
                    penalties: vec![PenaltyMatrix::Dense(Array2::eye(width))],
                    nullspace_dims: vec![0],
                    initial_log_lambdas: array![0.0],
                    initial_beta: Some(start),
                    ..ParameterBlockSpec::defaults()
                }
            };
            let blocks = vec![
                ParameterBlockSpec {
                    penalties: Vec::new(),
                    nullspace_dims: Vec::new(),
                    initial_log_lambdas: Array1::zeros(0),
                    ..block("time", family.design_exit.clone(), array![1.0])
                },
                block("marginal", family.marginal_design.clone(), array![0.0, 0.0]),
                block("slope", DesignMatrix::from(Array2::ones((family.n, 1))), array![0.0]),
            ];
            Self { family, blocks }
        }

        /// The average with the hold `stiffer` times as stiff as a fit uses, resolved to `1e-6`.
        fn average(&self, stiffer: f64) -> TotalRise {
            let events = self.family.weights.dot(&*self.family.event);
            let signals = OuterWalkSignals::default();
            let rise = TotalRise::new(events, 1, &self.blocks, None, signals).expect("it is proper");
            TotalRise { stiffness: stiffer * rise.stiffness, resolution: 1e-6, ..rise }
        }

        fn at(&self, rise: &TotalRise, rho: &Array1<f64>, mode: EvalMode) -> AveragedCriterion {
            let mut blocks = self.blocks.clone();
            for (block, &value) in blocks[1..].iter_mut().zip(rho) {
                block.initial_log_lambdas = array![value];
            }
            let options = BlockwiseFitOptions { inner_tol: 1e-8, ..BlockwiseFitOptions::default() };
            let options = crate::outer_subsample::exact_outer_options(&options);
            let layout = CustomFamilyHyperLayout::new(vec![Vec::new(); 3], Vec::new(), Array1::zeros(0))
                .expect("no coordinates beside the strengths");
            rise.evaluate(&self.family, &blocks, &options, [rho, rho], &Arc::new(layout), Vec::new(), mode)
                .expect("every held fit has a mode")
        }
    }

    /// The hold cancels out of the average up to the order of `1/κ`. A factor missing from a
    /// place's cost would show as `½ ln 4`.
    #[test]
    fn the_average_does_not_depend_on_the_stiffness_of_the_hold() {
        let rows = Rows::new();
        let rho = array![0.3, -0.5];
        let [soft, stiff] = [1.0, 4.0].map(|stiffer| rows.average(stiffer));
        let [at_soft, at_stiff] =
            [&soft, &stiff].map(|rise| rows.at(rise, &rho, EvalMode::ValueOnly).objective);
        let allowed = 10.0 / soft.stiffness;
        assert!((at_soft - at_stiff).abs() < allowed, "{at_soft} and {at_stiff}, allowed {allowed}");
    }

    #[test]
    fn the_averaged_derivatives_are_those_of_the_averaged_criterion() {
        let rows = Rows::new();
        let rise = rows.average(1.0);
        let rho = array![0.3, -0.5];
        let exact = rows.at(&rise, &rho, EvalMode::ValueGradientHessian);
        let hessian = exact.hessian.expect("every place has a Hessian");
        let step = 1e-3;
        for axis in 0..rho.len() {
            let [up, down] = [step, -step].map(|by| {
                let mut moved = rho.clone();
                moved[axis] += by;
                rows.at(&rise, &moved, EvalMode::ValueAndGradient)
            });
            let slope = (up.objective - down.objective) / (2.0 * step);
            let found = exact.gradient[axis];
            assert!((found - slope).abs() < 1e-4 * (1.0 + slope.abs()), "axis {axis}: {found}, {slope}");
            let bend = (&up.gradient - &down.gradient) / (2.0 * step);
            for (found, bend) in hessian.row(axis).iter().zip(&bend) {
                assert!((found - bend).abs() < 1e-3 * (1.0 + bend.abs()), "axis {axis}: {found}, {bend}");
            }
        }
    }

    /// One time column against a free marginal level: `p = q`, and the density has a flat tail.
    #[test]
    fn as_many_free_coefficients_as_time_columns_are_refused() {
        let mut rows = Rows::new();
        rows.blocks[1].penalties = vec![PenaltyMatrix::Dense(array![[0.0, 0.0], [0.0, 1.0]])];
        rows.blocks[1].nullspace_dims = vec![1];
        match TotalRise::new(1.0, 1, &rows.blocks, None, OuterWalkSignals::default()) {
            Err(SurvivalMarginalSlopeError::UnsupportedConfiguration { reason }) => {
                assert!(reason.contains("at least 2"), "{reason}");
            }
            Err(other) => panic!("refused for another reason: {other}"),
            Ok(_) => panic!("an improper posterior was averaged"),
        }
    }
}

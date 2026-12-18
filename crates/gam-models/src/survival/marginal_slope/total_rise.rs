//! A marginal-slope fit whose rows leave the total rise of its baseline open (gam#4644).
//!
//! When every row enters late, no row says how high the index already is at its entry. On each of
//! the paths of `frozen_time_limit` an intercept then runs to infinity while the time block's
//! coefficients `γ ≥ 0` shrink to zero in proportion, and the likelihood stays finite. It often
//! grows all the way, so there is no best fit, although the posterior is proper: per unit of `ln T`,
//! with `T = Σγ` the total rise, the volume of the `p` coefficients `γ` shrinks as `T^p`. Each of the
//! `q` coefficients of the marginal and the slope that no penalty holds grows as `1/T` on the way,
//! and its posterior widens in proportion. So the density falls as `T^m` with `m = p − q`, and the
//! posterior is proper exactly for `m > 0`.
//!
//! # The search
//! In the coordinates `ln T`, the shares `γ/T` and the growing coefficients times `T`, whose
//! Jacobian is `T^m`, the posterior has a mode and Laplace's rule holds as it does for any other fit.
//! The mode is that of the objective with `−m·ln T` beside the penalties
//! ([`gam_problem::VolumeAlong`]), and the smoothing strengths are those with the best criterion
//! there. Every such fit goes this way, whether its likelihood has a best fit or not.
//!
//! # The published law
//! The posterior is skewed along `ln T`, and its coefficients move far along it. So the mean and the
//! covariance are averages over `T` at the strengths the search has found. For a place `c > 0` let
//! `h_c(γ) = ½κ(T/c − 1)²`. Over `u = ln c`,
//!
//! `∫ e^{−h_c(γ)} du = ∫ e^{−κ(v−1)²/2} dv/v = √(2π/κ)·(1 + O(1/κ))`
//!
//! whatever `γ` is. The posterior is therefore the average over `u` of the posteriors held at `c`,
//! and `κ` cancels. With `V_c` the criterion of the fit held at `c`, the criterion of the average is
//! `−ln ∫ √(κ/2π)·e^{−V_c} du`, the integral that the search prices by Laplace's rule. The fit reports
//! the search's value, to which its certificate belongs.

use super::*;
use crate::custom_family::{
    CustomFamilyError, CustomFamilyHyperLayout, CustomFamilyOwnedMode, EvalMode, HeldMode,
    average_of_held_modes, evaluate_custom_family_joint_hyper_owned, extent_along,
    unpenalized_directions,
};
use gam_problem::{HeldDirection, JointPenaltyBundle, VolumeAlong};
use gam_solve::line_average::{HOLD_OVER_DATA, Line, LineError, LinePoint, average_over_line};

/// The largest error the average may read off itself, in log density. It is that of the sum over every
/// second place. The sum over all of them has about its fourth power, `1e-5`, where the density is near
/// a normal one.
const AVERAGED: f64 = 0.05;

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

pub(super) struct TotalRise {
    /// The time block's own columns, whose coefficients add up to the rise. They come first.
    columns: usize,
    /// `m`.
    power: f64,
    /// `κ`.
    stiffness: f64,
}

impl TotalRise {
    /// The rise of a fit with `events` weighted events. `blocks` are its time, marginal and slope
    /// block, and `columns` the time block's own columns. Refused where the posterior is improper.
    pub(super) fn new(
        events: f64,
        columns: usize,
        blocks: &[ParameterBlockSpec],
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
        Ok(Self {
            columns,
            power: (shrinking - growing) as f64,
            stiffness: HOLD_OVER_DATA * events,
        })
    }

    /// Gives a start whose baseline does not rise the same coefficient in every column. The search
    /// has no objective without a rise.
    pub(super) fn raise_the_start(&self, blocks: &mut [ParameterBlockSpec]) {
        let width = blocks[0].design.ncols();
        let start = blocks[0].initial_beta.get_or_insert_with(|| Array1::zeros(width));
        let mut own = start.slice_mut(s![..self.columns]);
        if !(own.sum() > 0.0) {
            own.fill(1.0 / self.columns as f64);
        }
    }

    /// `v` with `vᵀβ = T`, over the coefficients of all `blocks`.
    fn direction(&self, blocks: &[ParameterBlockSpec]) -> Array1<f64> {
        let width: usize = blocks.iter().map(|block| block.design.ncols()).sum();
        let mut direction = Array1::<f64>::zeros(width);
        direction.slice_mut(s![..self.columns]).fill(1.0);
        direction
    }

    /// `options` with `−m·ln T` in the objective, which the search solves.
    pub(super) fn with_its_volume(
        &self,
        options: &BlockwiseFitOptions,
        blocks: &[ParameterBlockSpec],
    ) -> Result<BlockwiseFitOptions, CustomFamilyError> {
        let volume = VolumeAlong { direction: self.direction(blocks), power: self.power };
        beside_nothing(options, volume.direction.len(), |bundle| bundle.beside(volume))
    }

    /// `options` with the total rise held near `e^place`.
    fn held_at(
        &self,
        place: f64,
        options: &BlockwiseFitOptions,
        blocks: &[ParameterBlockSpec],
    ) -> Result<BlockwiseFitOptions, CustomFamilyError> {
        let rise = place.exp();
        let hold = HeldDirection {
            direction: self.direction(blocks),
            strength: self.stiffness / (rise * rise),
            place: rise,
        };
        beside_nothing(options, hold.direction.len(), |bundle| bundle.holding(hold))
    }

    /// The posterior at the strengths of `found`, the mode the search ended at, as one mean and one
    /// covariance.
    pub(super) fn average(
        &self,
        family: &SurvivalMarginalSlopeFamily,
        blocks: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
        rho: &Array1<f64>,
        layout: &CustomFamilyHyperLayout,
        found: &CustomFamilyJointHyperModeSelection,
    ) -> Result<CustomFamilyOwnedMode, CustomFamilyError> {
        let (places, _) = self.places(family, blocks, options, rho, layout, found)?;
        average_of_held_modes(family, blocks, None, places, found.result.objective)
    }

    /// The fits held at places around `found`, each with its share, and the criterion of their
    /// average. The law at `found` says where the places lie and how far apart, and each fit starts
    /// from its neighbour's.
    fn places(
        &self,
        family: &SurvivalMarginalSlopeFamily,
        blocks: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
        rho: &Array1<f64>,
        layout: &CustomFamilyHyperLayout,
        found: &CustomFamilyJointHyperModeSelection,
    ) -> Result<(Vec<HeldMode>, f64), CustomFamilyError> {
        let started = std::time::Instant::now();
        let searched = self.with_its_volume(options, blocks)?;
        let [rise, spread] =
            extent_along(family, blocks, &searched, found, &self.direction(blocks))?;
        let (centre, scale) = (rise.ln(), spread / rise);
        if !(centre.is_finite() && scale.is_finite() && scale > 0.0) {
            return Err(CustomFamilyError::trial_point(format!(
                "the total rise of the baseline has the mean {rise:.3e} and the standard deviation \
                 {spread:.3e} where the search ended"
            )));
        }
        let line = Line::Whole { centre, scale, reach: [centre; 2] };
        // The scores of the ψ coordinates come with a gradient.
        let mode =
            if layout.is_empty() { EvalMode::ValueOnly } else { EvalMode::ValueAndGradient };
        let price = |place: f64,
                     next: Option<&LinePoint<HeldMode>>|
         -> Result<LinePoint<HeldMode>, CustomFamilyError> {
            let options = self.held_at(place, options, blocks)?;
            let start = match next {
                Some(next) => &next.carried.solved.result.warm_start,
                None => &found.result.warm_start,
            };
            let solved = evaluate_custom_family_joint_hyper_owned(
                family,
                blocks,
                &options,
                rho,
                layout,
                Some(start),
                mode,
            )?;
            Ok(LinePoint {
                cost: solved.result.objective - 0.5 * (self.stiffness / std::f64::consts::TAU).ln(),
                mean: Array1::zeros(0),
                variance: Array1::zeros(0),
                carried: HeldMode { share: 0.0, options, solved: solved.without_row_caches() },
            })
        };
        let average = average_over_line(line, AVERAGED, price).map_err(|error| match error {
            LineError::Point(error) => error,
            error => CustomFamilyError::trial_point(format!(
                "the average over the total rise of the baseline: {error}"
            )),
        })?;
        log::debug!(
            "[survival-marginal-slope/total-rise] ln T = {centre:.3} ± {scale:.3}: criterion {:.6e} at \
             the mode, {:.6e} averaged over {} places, elapsed={:.3}s",
            found.result.objective,
            average.cost,
            average.nodes.len(),
            started.elapsed().as_secs_f64(),
        );
        let places = average
            .nodes
            .into_iter()
            .map(|node| HeldMode { share: node.weight, ..node.point.carried })
            .collect();
        Ok((places, average.cost))
    }
}

/// `options` with what `add` puts beside no joint penalty over `width` coefficients.
fn beside_nothing(
    options: &BlockwiseFitOptions,
    width: usize,
    add: impl FnOnce(JointPenaltyBundle) -> Result<JointPenaltyBundle, String>,
) -> Result<BlockwiseFitOptions, CustomFamilyError> {
    let bundle = JointPenaltyBundle::new(Arc::new(Vec::new()), Vec::new(), width)
        .and_then(add)
        .map_err(CustomFamilyError::trial_point)?;
    Ok(BlockwiseFitOptions { joint_penalties: Some(Arc::new(bundle)), ..options.clone() })
}

#[cfg(test)]
mod tests {
    use super::super::frozen_time_limit::tests::family;
    use super::*;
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

        /// The rise with the hold `stiffer` times as stiff as a fit uses.
        fn rise(&self, stiffer: f64) -> TotalRise {
            let events = self.family.weights.dot(&*self.family.event);
            let rise = TotalRise::new(events, 1, &self.blocks).expect("it is proper");
            TotalRise { stiffness: stiffer * rise.stiffness, ..rise }
        }

        fn at(&self, rho: &Array1<f64>) -> Vec<ParameterBlockSpec> {
            let mut blocks = self.blocks.clone();
            for (block, &value) in blocks[1..].iter_mut().zip(rho) {
                block.initial_log_lambdas = array![value];
            }
            blocks
        }

        /// What the search evaluates at `rho`.
        fn searched(&self, rho: &Array1<f64>, mode: EvalMode) -> CustomFamilyJointHyperModeSelection {
            let blocks = self.at(rho);
            let options = self.rise(1.0).with_its_volume(&options(), &blocks).expect("a volume");
            evaluate_custom_family_joint_hyper_best_mode_shared(
                &self.family,
                &blocks,
                &options,
                rho,
                Arc::new(no_coordinates()),
                &[None],
                mode,
            )
            .expect("the objective with the volume has a mode")
        }

        /// The averaged criterion at `rho`.
        fn averaged(&self, rho: &Array1<f64>, stiffer: f64) -> f64 {
            let found = self.searched(rho, EvalMode::ValueOnly);
            let blocks = self.at(rho);
            self.rise(stiffer)
                .places(&self.family, &blocks, &options(), rho, &no_coordinates(), &found)
                .expect("every held fit has a mode")
                .1
        }
    }

    fn options() -> BlockwiseFitOptions {
        BlockwiseFitOptions { inner_tol: 1e-8, ..BlockwiseFitOptions::default() }
    }

    /// No coordinates beside the strengths.
    fn no_coordinates() -> CustomFamilyHyperLayout {
        CustomFamilyHyperLayout::new(vec![Vec::new(); 3], Vec::new(), Array1::zeros(0))
            .expect("an empty layout")
    }

    /// The hold cancels out of the average up to the order of `1/κ`. A factor missing from a
    /// place's cost would show as `½ ln 4`.
    #[test]
    fn the_average_does_not_depend_on_the_stiffness_of_the_hold() {
        let rows = Rows::new();
        let rho = array![0.3, -0.5];
        let [soft, stiff] = [1.0, 4.0].map(|stiffer| rows.averaged(&rho, stiffer));
        let allowed = 2.0 * AVERAGED + 10.0 / rows.rise(1.0).stiffness;
        assert!((soft - stiff).abs() < allowed, "{soft} and {stiff}, allowed {allowed}");
    }

    /// The search prices the integral the average works out. For a density `T^m·e^{−aT}` Laplace's rule
    /// is off by about `1/(12m)`, whatever `a` is, and here `m = 1`. A constant like that moves no
    /// strength, so between strengths far apart the two may part by much less.
    #[test]
    fn the_criterion_of_the_search_is_that_of_the_average() {
        let rows = Rows::new();
        let gaps: Vec<f64> = [array![0.3, -0.5], array![2.5, -0.5], array![0.3, 2.0], array![-1.5, -2.0]]
            .iter()
            .map(|rho| rows.searched(rho, EvalMode::ValueOnly).result.objective - rows.averaged(rho, 1.0))
            .collect();
        assert!(gaps.iter().all(|gap| gap.abs() < 0.2), "{gaps:?}");
        assert!(gaps.iter().all(|gap| (gap - gaps[0]).abs() < 0.1), "{gaps:?}");
    }

    #[test]
    fn the_derivatives_of_the_search_are_those_of_its_criterion() {
        let rows = Rows::new();
        let rho = array![0.3, -0.5];
        let exact = rows.searched(&rho, EvalMode::ValueGradientHessian).result;
        let hessian = exact.outer_hessian.expect("the family has every derivative");
        let step = 1e-3;
        for axis in 0..rho.len() {
            let [up, down] = [step, -step].map(|by| {
                let mut moved = rho.clone();
                moved[axis] += by;
                rows.searched(&moved, EvalMode::ValueAndGradient).result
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

    #[test]
    fn a_start_without_a_rise_gets_one() {
        let mut rows = Rows::new();
        let rise = rows.rise(1.0);
        rows.blocks[0].initial_beta = Some(array![0.0]);
        rise.raise_the_start(&mut rows.blocks);
        assert_eq!(rows.blocks[0].initial_beta, Some(array![1.0]));
        rows.blocks[0].initial_beta = Some(array![0.4]);
        rise.raise_the_start(&mut rows.blocks);
        assert_eq!(rows.blocks[0].initial_beta, Some(array![0.4]));
    }

    /// One time column against a free marginal level: `p = q`, and the density has a flat tail.
    #[test]
    fn as_many_free_coefficients_as_time_columns_are_refused() {
        let mut rows = Rows::new();
        rows.blocks[1].penalties = vec![PenaltyMatrix::Dense(array![[0.0, 0.0], [0.0, 1.0]])];
        rows.blocks[1].nullspace_dims = vec![1];
        match TotalRise::new(1.0, 1, &rows.blocks) {
            Err(SurvivalMarginalSlopeError::UnsupportedConfiguration { reason }) => {
                assert!(reason.contains("at least 2"), "{reason}");
            }
            Err(other) => panic!("refused for another reason: {other}"),
            Ok(_) => panic!("an improper posterior was averaged"),
        }
    }
}

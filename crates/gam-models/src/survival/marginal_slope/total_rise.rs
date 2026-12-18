//! A marginal-slope fit whose rows leave the total rise of its baseline open (gam#4644).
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
//! `T` goes to zero on all of these paths, so a fit whose `T` is held has a best fit. The posterior is
//! the average of the held ones over `T` ([`JointPoint::line_over_a_sum`]), and so are its integral,
//! which the search selects the strengths by, its mean and its covariance. Every such fit goes this
//! way, whether its likelihood has a best fit or not. A single Laplace value does not stand for the
//! integral, also not at the mode of the density of `ln T`: how much the other coefficients vary
//! changes along `ln T` as much as the density does.

use super::*;
use crate::custom_family::{CustomFamilyError, ModeLine, unpenalized_directions};
use gam_solve::line_average::HOLD_OVER_DATA;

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
    /// `κ` of the hold.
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
        Ok(Self { columns, stiffness: HOLD_OVER_DATA * events })
    }

    /// The line over `T` for the posterior at `point`, whose blocks are `blocks`.
    pub(super) fn line(
        &self,
        point: &JointPoint<'_, SurvivalMarginalSlopeFamily>,
        blocks: &[ParameterBlockSpec],
    ) -> Result<ModeLine, CustomFamilyError> {
        let width: usize = blocks.iter().map(|block| block.design.ncols()).sum();
        let mut direction = Array1::<f64>::zeros(width);
        direction.slice_mut(s![..self.columns]).fill(1.0);
        // The index is that of a probit, on whose scale a rise of one is an ordinary one.
        let start = blocks[0].initial_beta.as_ref().map(|start| start.slice(s![..self.columns]).sum());
        let start = start.filter(|rise| *rise > 0.0).unwrap_or(1.0);
        point.line_over_a_sum(&direction, self.stiffness, [start, 1.0])
    }
}

#[cfg(test)]
mod tests {
    use super::super::frozen_time_limit::tests::family;
    use super::*;
    use crate::custom_family::{CustomFamilyHyperLayout, EvalMode};
    use gam_solve::rho_optimizer::criterion_statistical_resolution;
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

        /// The line that a search with the hold `stiffer` times as stiff finds at `rho`.
        fn line(&self, rho: &Array1<f64>, stiffer: f64) -> ModeLine {
            let blocks = self.at(rho);
            JointPoint::new(&self.family, &blocks, &options(), rho, Arc::new(no_coordinates()))
                .and_then(|point| self.rise(stiffer).line(&point, &blocks))
                .expect("every held fit has a mode")
        }

        /// What a search along `line` evaluates at `rho`.
        fn searched(
            &self,
            rho: &Array1<f64>,
            line: &ModeLine,
            mode: EvalMode,
        ) -> CustomFamilyJointHyperModeSelection {
            let blocks = self.at(rho);
            JointPoint::new(&self.family, &blocks, &options(), rho, Arc::new(no_coordinates()))
                .and_then(|point| point.along(line, None, mode))
                .expect("every held fit has a mode")
        }

        fn criterion(&self, rho: &Array1<f64>, line: &ModeLine) -> f64 {
            self.searched(rho, line, EvalMode::ValueOnly).result.objective
        }

        /// What the data resolve in the criterion.
        fn resolution(&self) -> f64 {
            criterion_statistical_resolution(self.family.n as f64).expect("there are rows")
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
        let [soft, stiff] =
            [1.0, 4.0].map(|stiffer| rows.criterion(&rho, &rows.line(&rho, stiffer)));
        let allowed = 2.0 * rows.resolution() + 10.0 / rows.rise(1.0).stiffness;
        assert!((soft - stiff).abs() < allowed, "{soft} and {stiff}, allowed {allowed}");
    }

    /// A search keeps the line it found at its first strengths. The criterion of strengths far from
    /// there is the same on it as on the line that is found at them.
    #[test]
    fn the_criterion_does_not_depend_on_where_the_line_was_found() {
        let rows = Rows::new();
        let strengths = [array![0.3, -0.5], array![2.5, -0.5], array![0.3, 2.0], array![-1.5, -2.0]];
        let kept = rows.line(&strengths[0], 1.0);
        let gaps: Vec<f64> = strengths
            .iter()
            .map(|rho| rows.criterion(rho, &kept) - rows.criterion(rho, &rows.line(rho, 1.0)))
            .collect();
        let allowed = 2.0 * rows.resolution();
        assert!(gaps.iter().all(|gap| gap.abs() < allowed), "{gaps:?}, allowed {allowed}");
    }

    #[test]
    fn the_derivatives_of_the_search_are_those_of_its_criterion() {
        let rows = Rows::new();
        let rho = array![0.3, -0.5];
        let line = rows.line(&rho, 1.0);
        let exact = rows.searched(&rho, &line, EvalMode::ValueGradientHessian).result;
        let hessian = exact.outer_hessian.expect("the family has every derivative");
        let step = 1e-3;
        for axis in 0..rho.len() {
            let [up, down] = [step, -step].map(|by| {
                let mut moved = rho.clone();
                moved[axis] += by;
                rows.searched(&moved, &line, EvalMode::ValueAndGradient).result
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
        match TotalRise::new(1.0, 1, &rows.blocks) {
            Err(SurvivalMarginalSlopeError::UnsupportedConfiguration { reason }) => {
                assert!(reason.contains("at least 2"), "{reason}");
            }
            Err(other) => panic!("refused for another reason: {other}"),
            Ok(_) => panic!("an improper posterior was averaged"),
        }
    }
}

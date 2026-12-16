//! A one-cause survival fit averaged over the total rise of its baseline (#4593).
//!
//! When every row enters late, the likelihood has only differences of the cumulative hazard
//! `e^{b + γᵀI(t)}`. With `T = Σγ` the total rise, a baseline with `T → 0` and `b + ln T` held keeps
//! every difference finite. The likelihood then often grows all the way, so there is no best fit,
//! while the posterior is as proper as any other: the volume `γ` can take shrinks as `T^{p−1}`. A
//! Laplace value at the best fit does not exist there, and near there it is far off.
//!
//! # The average
//! For a place `c > 0` let `h_c(γ) = ½κ(T/c − 1)²` hold the total rise near `c`. Over `u = ln c`,
//!
//! `∫ e^{−h_c(γ)} du = ∫ e^{−κ(v−1)²/2} dv/v = √(2π/κ)·(1 + O(1/κ))`
//!
//! whatever `γ` is. So the posterior is the average over `u` of the posteriors of the held models:
//! its integral, its mean and its covariance come from theirs, and `κ` cancels. Each held model
//! has an ordinary best fit, since its total rise cannot run away. What the shares `θ = γ/c` do on
//! their bounds is priced by the constrained Laplace term.
//!
//! The held model is fitted in `θ`, where it is as well conditioned at a small rise as at a large
//! one. With `γ = cθ` for `p` time coefficients and `r` the rank of their penalty,
//! `dγ = c^p dθ` and `½ln|S|₊` is smaller by `r·u` than that of the penalty on `θ`.

use super::*;
use crate::survival::WorkingModelSurvival;
use gam_problem::HessianValue;
use gam_solve::constrained_posterior::ConeLaplace;
use gam_solve::estimate::EstimationError;
use gam_solve::line_average::{Line, LineAverage, LineError, LinePoint, average_over_line};
use gam_solve::pirls::{WorkingModelPirlsResult, WorkingState};
use gam_solve::rho_optimizer::OuterEvalOrder;

/// How many times stiffer the hold is than the data. The likelihood curves by at most about the
/// number of events in `ln T`, so at a hundred times that the held rise is normal to a hundredth of
/// its own width and stays within a hundredth of its place. The value itself cancels.
const HOLD_OVER_DATA: f64 = 100.0;

/// What a place contributes once its weight is known.
struct Held {
    /// The best fit in `θ`, from which the next place starts.
    coefficients: Array1<f64>,
    gradient: Array1<f64>,
    hessian: Option<Array2<f64>>,
    /// The covariance in the model's own coefficients, where it is wanted.
    covariance: Option<Array2<f64>>,
}

/// A survival fit at its selected smoothing strengths.
pub(super) struct SolvedSurvival {
    pub(super) beta: Array1<f64>,
    pub(super) summary: WorkingModelPirlsResult,
    pub(super) state: WorkingState,
    /// The same coefficients without the penalties.
    pub(super) likelihood: WorkingState,
    pub(super) reml_score: f64,
}

/// The criterion at one set of strengths, with both derivatives.
type Evaluation = (f64, Array1<f64>, Array2<f64>);

pub(super) struct RiseAverage {
    model: WorkingModelSurvival,
    lower_bounds: Array1<f64>,
    intercept: usize,
    stiffness: f64,
    resolution: f64,
    /// `r − p`.
    log_volume: f64,
    /// The constant hazard's `θ`, the start where no neighbour is known.
    start: Array1<f64>,
    /// The line of `ln c`. The first average finds where the posterior is and how wide.
    line: std::cell::Cell<(Line, bool)>,
    last: std::cell::RefCell<Option<(Array1<f64>, Evaluation)>>,
}

impl RiseAverage {
    /// `None` for a model whose total rise cannot run away or that has no constant hazard to start
    /// from.
    pub(super) fn of(
        model: &WorkingModelSurvival,
        penalty_blocks: &[PenaltyBlock],
        intercept: Option<usize>,
    ) -> Result<Option<Self>, FitFailure> {
        let columns = model.structural_time_columns();
        let events = model.weighted_events();
        if columns == 0 || !model.every_row_enters_late() || !(events > 0.0) {
            return Ok(None);
        }
        let Some((intercept, mut start)) =
            intercept.and_then(|column| Some((column, model.exponential_baseline_start(column)?)))
        else {
            return Ok(None);
        };
        let Some(resolution) =
            gam_solve::rho_optimizer::criterion_statistical_resolution(model.n_observations())
        else {
            return Ok(None);
        };
        let rise = start.slice(s![..columns]).sum();
        start.slice_mut(s![..columns]).mapv_inplace(|value| value / rise);
        let mut lower_bounds = Array1::from_elem(start.len(), f64::NEG_INFINITY);
        lower_bounds.slice_mut(s![..columns]).fill(0.0);
        // The rank of all time penalties together, each at the same size.
        let mut penalty = Array2::<f64>::zeros((columns, columns));
        for block in penalty_blocks.iter().filter(|block| block.range.end <= columns) {
            let size = block.matrix.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
            if size > 0.0 {
                penalty
                    .slice_mut(s![block.range.clone(), block.range.clone()])
                    .scaled_add(size.recip(), &block.matrix);
            }
        }
        let rank = penalty_matrix_root(&penalty).map_err(FitFailure::numerical)?.nrows();
        let centre = rise.ln();
        Ok(Some(Self {
            model: model.clone(),
            lower_bounds,
            intercept,
            stiffness: HOLD_OVER_DATA * events,
            resolution,
            log_volume: rank as f64 - columns as f64,
            start,
            line: std::cell::Cell::new((
                Line::Whole { centre, scale: 1.0, reach: [centre; 2] },
                false,
            )),
            last: std::cell::RefCell::new(None),
        }))
    }

    /// The criterion at `rho`, with the derivatives that `order` asks for.
    pub(super) fn evaluate(
        &self,
        rho: &Array1<f64>,
        order: OuterEvalOrder,
    ) -> Result<(f64, Option<Array1<f64>>, HessianValue), EstimationError> {
        let known = self.last.borrow().as_ref().filter(|(at, _)| at == rho).map(|(_, all)| all.clone());
        let (cost, gradient, hessian) = match known {
            Some(all) => all,
            None => {
                let all = self.differentiated(rho)?;
                *self.last.borrow_mut() = Some((rho.clone(), all.clone()));
                all
            }
        };
        Ok(match order {
            OuterEvalOrder::Value => (cost, None, HessianValue::Unavailable),
            OuterEvalOrder::ValueAndGradient => (cost, Some(gradient), HessianValue::Unavailable),
            OuterEvalOrder::ValueGradientHessian => (cost, Some(gradient), HessianValue::Dense(hessian)),
        })
    }

    /// `−ln ∫ e^{−V} du` has the gradient `E[V′]` and the Hessian `E[V″] − Cov(V′)`.
    fn differentiated(&self, rho: &Array1<f64>) -> Result<Evaluation, EstimationError> {
        let average = self.over_the_line(rho, gam_problem::EvalMode::ValueGradientHessian, false)?;
        let mut gradient = Array1::<f64>::zeros(rho.len());
        for node in &average.nodes {
            gradient.scaled_add(node.weight, &node.point.carried.gradient);
        }
        let mut hessian = Array2::<f64>::zeros((rho.len(), rho.len()));
        for node in &average.nodes {
            let held = &node.point.carried;
            let curvature = held.hessian.as_ref().ok_or_else(|| EstimationError::TrialPointRefused {
                reason: "a survival fit with its total rise held has no criterion Hessian".to_string(),
            })?;
            hessian.scaled_add(node.weight, curvature);
            let away = &held.gradient - &gradient;
            for (mut row, &part) in hessian.rows_mut().into_iter().zip(&away) {
                row.scaled_add(-node.weight * part, &away);
            }
        }
        Ok((average.cost, gradient, hessian))
    }

    /// The posterior at `rho` as one normal law, with the mean and the covariance of the average.
    pub(super) fn fit(&self, rho: &Array1<f64>) -> Result<SolvedSurvival, FitFailure> {
        let average = self.over_the_line(rho, gam_problem::EvalMode::ValueOnly, true)?;
        let mut covariance = average.covariance_of_means();
        for node in &average.nodes {
            if let Some(within) = &node.point.carried.covariance {
                covariance.scaled_add(node.weight, within);
            }
        }
        gam_linalg::matrix::symmetrize_in_place(&mut covariance);
        let precision = survival_conditional_covariance_from_penalized_hessian(&covariance)
            .map_err(FitFailure::numerical)?;
        let model = self.at_strengths(rho)?;
        let heaviest = average
            .nodes
            .iter()
            .max_by(|left, right| left.weight.total_cmp(&right.weight))
            .ok_or_else(|| FitFailure::invariant("the average over the total rise has no places"))?;
        let (_, summary) =
            self.held_fit(&model, heaviest.place, Some(&heaviest.point.carried.coefficients))?;

        let mut free = model.clone();
        free.set_penalty_lambdas(&vec![0.0; rho.len()])?;
        let mut state = model.update_state(&average.mean)?;
        let mut likelihood = free.update_state(&average.mean)?;
        // The law is stationary at its mean and curves by its own precision. What the penalties do
        // not account for is the data's.
        let penalty = state.hessian.to_dense() - likelihood.hessian.to_dense();
        let pull = &state.gradient - &likelihood.gradient;
        likelihood.hessian = gam_linalg::matrix::SymmetricMatrix::Dense(&precision - &penalty);
        likelihood.gradient = -pull;
        state.hessian = gam_linalg::matrix::SymmetricMatrix::Dense(precision);
        state.gradient.fill(0.0);
        Ok(SolvedSurvival {
            beta: average.mean,
            summary,
            state,
            likelihood,
            reml_score: average.cost,
        })
    }

    fn at_strengths(&self, rho: &Array1<f64>) -> Result<WorkingModelSurvival, EstimationError> {
        let mut model = self.model.clone();
        let strengths = gam_problem::checked_exp_log_strengths(rho.iter().copied())?;
        model.set_penalty_lambdas(&strengths)?;
        Ok(model)
    }

    fn over_the_line(
        &self,
        rho: &Array1<f64>,
        mode: gam_problem::EvalMode,
        moments: bool,
    ) -> Result<LineAverage<Held>, EstimationError> {
        let model = self.at_strengths(rho)?;
        loop {
            let (line, found) = self.line.get();
            let average = average_over_line(line, self.resolution, |place, next: Option<&LinePoint<Held>>| {
                self.priced(&model, rho, place, next.map(|next| &next.carried.coefficients), mode, moments)
            })
            .map_err(|error| match error {
                LineError::Point(error) => error,
                error => EstimationError::TrialPointRefused {
                    reason: format!("the survival fit's average over its baseline's total rise: {error}"),
                },
            })?;
            if found {
                return Ok(average);
            }
            // Every later average is a sum over the same places, so the criterion is smooth in `rho`.
            let centre: f64 = average.nodes.iter().map(|node| node.weight * node.place).sum();
            let spread: f64 = average.nodes.iter().map(|node| node.weight * (node.place - centre).powi(2)).sum();
            let scale = if spread > 0.0 { spread.sqrt() } else { 1.0 };
            self.line.set((Line::Whole { centre, scale, reach: [centre; 2] }, true));
        }
    }

    /// The fit with the total rise held near `e^place`.
    fn priced(
        &self,
        model: &WorkingModelSurvival,
        rho: &Array1<f64>,
        place: f64,
        next: Option<&Array1<f64>>,
        mode: gam_problem::EvalMode,
        moments: bool,
    ) -> Result<LinePoint<Held>, EstimationError> {
        let refused = |reason: String| EstimationError::TrialPointRefused {
            reason: format!("the survival fit with its total rise held at {:.3e}: {reason}", place.exp()),
        };
        let (held, summary) = self.held_fit(model, place, next)?;
        let coefficients = summary.beta.as_ref().to_owned();
        let state = held.update_state(&coefficients)?;
        let (cost, gradient, hessian, _) =
            held.unified_lamlobjective_and_rhogradient(&coefficients, &state, rho, mode)?;
        let hessian = hessian.materialize_dense().map_err(|error| refused(error.to_string()))?;
        let (mean, covariance) = if moments {
            let constraints = held
                .monotonicity_linear_constraints()
                .ok_or_else(|| refused("it has no monotonicity cone".to_string()))?;
            let law = ConeLaplace::evaluate(
                &constraints.a,
                &constraints.b,
                &coefficients,
                &state.gradient,
                &state.hessian.to_dense(),
            )
            .map_err(|error| refused(error.to_string()))?;
            let mut units = Array1::<f64>::ones(coefficients.len());
            units.slice_mut(s![..held.structural_time_columns()]).fill(place.exp());
            let mean = (&coefficients + law.mean_offset()) * &units;
            let mut covariance = law.laplace_precision_inverse().clone();
            for (mut row, &unit) in covariance.rows_mut().into_iter().zip(&units) {
                row *= &(&units * unit);
            }
            (mean, Some(covariance))
        } else {
            (Array1::zeros(0), None)
        };
        Ok(LinePoint {
            cost: cost + self.log_volume * place - 0.5 * (self.stiffness / std::f64::consts::TAU).ln(),
            variance: covariance.as_ref().map_or_else(|| Array1::zeros(0), |covariance| covariance.diag().to_owned()),
            mean,
            carried: Held { coefficients, gradient, hessian, covariance },
        })
    }

    /// The best fit with the total rise held near `e^place`, from the neighbour's shares or, where
    /// that fails, from those of the constant hazard. Either start gets the level of its place.
    fn held_fit(
        &self,
        model: &WorkingModelSurvival,
        place: f64,
        next: Option<&Array1<f64>>,
    ) -> Result<(WorkingModelSurvival, WorkingModelPirlsResult), EstimationError> {
        let mut held = model.with_rise_held(place.exp(), self.stiffness);
        let options = gam_solve::pirls::WorkingModelPirlsOptions {
            max_iterations: SURVIVAL_TRANSFORMATION_PIRLS_MAX_ITERATIONS,
            convergence_tolerance: SURVIVAL_TRANSFORMATION_PIRLS_CONVERGENCE_TOL,
            max_step_halving: SURVIVAL_TRANSFORMATION_PIRLS_MAX_STEP_HALVING,
            firth_bias_reduction: false,
            coefficient_lower_bounds: Some(self.lower_bounds.clone()),
            linear_constraints: None,
            initial_lm_lambda: None,
        };
        let mut failure = String::new();
        for from in next.into_iter().chain([&self.start]) {
            let mut start = from.clone();
            start[self.intercept] = 0.0;
            start[self.intercept] = held.stationary_level(&start).unwrap_or(from[self.intercept]);
            match gam_solve::pirls::runworking_model_pirls(
                &mut held,
                gam_problem::Coefficients::new(start),
                &options,
                None,
            ) {
                Ok(summary) if survival_pirls_status_is_certified(summary.status) => {
                    return Ok((held, summary));
                }
                Ok(summary) => {
                    failure = format!(
                        "status {:?} after {} iterations, gradient norm {:.3e}",
                        summary.status, summary.iterations, summary.lastgradient_norm
                    );
                }
                Err(error) => failure = error.to_string(),
            }
        }
        Err(EstimationError::TrialPointRefused {
            reason: format!(
                "the survival fit with its total rise held at {:.3e} did not converge: {failure}",
                place.exp()
            ),
        })
    }
}

#[cfg(test)]
#[path = "rise_average_tests.rs"]
mod rise_average_tests;

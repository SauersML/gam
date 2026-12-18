//! The hazards of a transformation or Weibull survival fit, one per cause, each with coefficients
//! and smoothing strengths of its own.
//!
//! The likelihood of competing risks is a sum over the causes, and in each cause's part an event of
//! another cause is a censored row. The causes share no coefficient and no penalty, so the criterion
//! is a sum as well. One search selects all strengths, and the fit holds the causes side by side
//! with nothing between them. A single hazard is the case of one cause.

use super::*;
use crate::survival::WorkingModelSurvival;
use gam_problem::RhoPrior;
use gam_solve::estimate::EstimationError;
use gam_solve::rho_optimizer::OuterEvalOrder;
use gam_solve::rho_prior_eval::{InvalidPriorPolicy, RhoPriorError, RhoPriorEval};
use std::cell::RefCell;

/// The value of a criterion, with the derivatives that were asked for.
type Criterion = (f64, Option<Array1<f64>>, Option<Array2<f64>>);

/// One hazard and its criterion at the strengths of its own penalties.
struct Hazard<'a> {
    model: WorkingModelSurvival,
    lower_bounds: Option<&'a Array1<f64>>,
    /// When every row enters late, the best fit can lie at a baseline that does not rise at all,
    /// where there is no mode to price. Every such fit is averaged over the total rise (#4593).
    averaged: Option<RiseAverage>,
    /// Every solved point with its value, its gradient and its certified inner mode: an evaluation
    /// is an inner solve over all rows, and the search asks for the same `ρ` more than once.
    ///
    /// A request for curvature, or for a gradient where only the value was asked for, evaluates
    /// again at the stored mode. P-IRLS continued from it stops at a second converged mode, whose
    /// LAML can differ by more than the outer audit admits, and value and curvature would be priced
    /// at two modes (#1082, #2912).
    ///
    /// No point is forgotten. The certificate follows the criterion away from its point and then
    /// asks for that point again, and P-IRLS from the last mode out there can stop short of the
    /// certificate's.
    solved: RefCell<Vec<(Array1<f64>, f64, Option<Array1<f64>>, Array1<f64>)>>,
    /// The start of the next inner solve: the last mode the LAML valued. The search moves `ρ` in
    /// steps, so that mode is near, while the cold start leaves the bounded solve unconverged once
    /// `ρ` has moved by several units (#2298).
    ///
    /// Under delayed entry one `ρ` can have several certified modes, and the start decides which is
    /// reached (#4589). The search then stays on the branch of its first mode, which
    /// `survival_first_inner_start` selects. Only a mode the LAML values moves the start, so a
    /// refused trial cannot lead it, or the published refit, to a branch where the criterion does
    /// not exist.
    start: RefCell<Array1<f64>>,
}

impl<'a> Hazard<'a> {
    /// The hazard of `model`, and the log strengths its search starts at.
    fn new(
        model: WorkingModelSurvival,
        penalty_blocks: &[PenaltyBlock],
        beta0: &Array1<f64>,
        lower_bounds: Option<&'a Array1<f64>>,
        intercept_column: Option<usize>,
        seed_rho: &Array1<f64>,
    ) -> Result<(Self, Array1<f64>), FitFailure> {
        let averaged = RiseAverage::of(&model, penalty_blocks, intercept_column)?;
        let (rho, start) = if averaged.is_some() || seed_rho.is_empty() {
            (seed_rho.clone(), beta0.clone())
        } else {
            let upper = model.resolvability_rho_domain().1;
            survival_first_inner_start(&model, beta0, intercept_column, lower_bounds, seed_rho, &upper)
        };
        let hazard = Self {
            model,
            lower_bounds,
            averaged,
            solved: RefCell::new(Vec::new()),
            start: RefCell::new(start),
        };
        Ok((hazard, rho))
    }

    /// The LAML at `rho`, its gradient when the order asks for one, and its analytic Hessian when it
    /// asks for curvature: set the strengths, solve for the coefficients, evaluate. A line-search
    /// value probe discards any gradient, so it asks for none.
    fn criterion(&self, rho: &Array1<f64>, order: OuterEvalOrder) -> Result<Criterion, EstimationError> {
        if let Some(averaged) = &self.averaged {
            return averaged.evaluate(rho, order);
        }
        let physical_smoothing =
            gam_problem::checked_exp_log_strengths(rho.iter().copied())?;
        // The memory holds no Hessian, so a curvature request always evaluates: at
        // the point's own mode where it was solved before, otherwise from P-IRLS. A
        // gradient request at a value probe's ρ evaluates the same way.
        let wants_hessian = matches!(order, OuterEvalOrder::ValueGradientHessian);
        let wants_gradient = !matches!(order, OuterEvalOrder::Value);
        let solved = self.solved.borrow();
        let cached_mode = match solved.iter().find(|(solved_rho, ..)| solved_rho == rho) {
            Some((_, cached_cost, cached_grad, cached_beta)) => {
                self.start.borrow_mut().clone_from(cached_beta);
                match (wants_hessian, wants_gradient, cached_grad) {
                    (false, false, _) => {
                        return Ok((*cached_cost, None, None));
                    }
                    (false, true, Some(gradient)) => {
                        return Ok((
                            *cached_cost,
                            Some(gradient.clone()),
                            None,
                        ));
                    }
                    _ => Some(cached_beta.clone()),
                }
            }
            None => None,
        };
        drop(solved);
        let mut candidate = self.model.clone();
        candidate
            .set_penalty_lambdas(&physical_smoothing)
            // The model refused a strength that this trial `ρ` produced. Another `ρ` can be fine,
            // so the refusal belongs to the trial point and the search retreats (#2531, #2590). The
            // other error, a length mismatch, cannot happen: there is one coordinate per penalty
            // block.
            .map_err(|error| {
                EstimationError::TrialPointRefused {
                    reason: format!("survival smoothing trial lambda rejected: {error}"),
                }
            })?;
        let beta = match cached_mode {
            Some(beta) => beta,
            None => {
                let summary = run_survival_pirls(
                    &mut candidate,
                    self.start.borrow().clone(),
                    &survival_pirls_options(self.lower_bounds),
                    "survival smoothing selection",
                )?;
                // The envelope gradient exists only at a certified optimum, so any other end is
                // refused and the search retreats from this `ρ`. The refusal carries the solve's
                // own status, because a solve can stop long before its iteration limit (#1561,
                // #2705).
                if !summary.status.is_converged() {
                    // The exact decrement is the half of the certificate a plateau exit
                    // misses by, so the refusal reports it on the same monotonicity rows,
                    // curvature correction and deviance scale the LAML gate uses.
                    let decrement = gam_solve::pirls::exact_newton_decrement_evidence(
                        &summary.state,
                        summary.beta.as_ref(),
                        candidate.monotonicity_linear_constraints().as_ref(),
                        gam_solve::pirls::WorkingModel::objective_hessian_matrix_correction(
                            &candidate,
                        ),
                        gam_solve::pirls::WorkingModel::penalized_deviance_scale(&candidate)?,
                    );
                    let decrement_note = match decrement.decrement_sq {
                        Some(decrement_sq) => format!("{decrement_sq:.3e}"),
                        None => "unavailable (the face curvature did not factorize)".to_string(),
                    };
                    return Err(EstimationError::TrialPointRefused {
                        reason: format!(
                            "survival transformation inner P-IRLS at this trial rho ended with \
                             status {:?} after {} of {} iteration(s) (projected gradient norm \
                             {:.6e}, exact Newton decrement {decrement_note} against threshold \
                             {:.3e}) without a strict convergence certificate; no envelope \
                             gradient exists at this rho",
                            summary.status,
                            summary.iterations,
                            SURVIVAL_TRANSFORMATION_PIRLS_MAX_ITERATIONS,
                            summary.lastgradient_norm,
                            decrement.threshold,
                        ),
                    });
                }
                summary.beta.as_ref().to_owned()
            }
        };
        let state = candidate.update_state(&beta).map_err(|error| {
            // Same rule as the LAML wrapper below: keep the source's
            // classification, add only context (#2531).
            error.wrap_preserving_trial_point("survival smoothing inner state evaluation failed")
        })?;
        // The proposal IS the active-penalty ρ, in block order, as the unified
        // survival LAML evaluator requires: every block is an outer coordinate,
        // so the evaluator sees the optimizer's ρ itself rather than an
        // `exp`/`ln` round trip of it.
        let mode = match order {
            OuterEvalOrder::Value => gam_problem::EvalMode::ValueOnly,
            OuterEvalOrder::ValueAndGradient => gam_problem::EvalMode::ValueAndGradient,
            OuterEvalOrder::ValueGradientHessian => gam_problem::EvalMode::ValueGradientHessian,
        };
        let (cost, grad_full, hessian, _resolution) = candidate
            .unified_lamlobjective_and_rhogradient(&beta, &state, rho, mode)
            // Adding context must not change the verdict. Re-rendering the
            // source into `InvalidInput` overwrote the producer's "this trial
            // point, not this problem" with "this configuration is wrong", and
            // the outer boundary reads only the variant (#2531).
            .map_err(|error| {
                error.wrap_preserving_trial_point("survival smoothing LAML evaluation failed")
            })?;
        // A gradient of the wrong length is a defect of the evaluator that no `ρ` mends, so it is
        // fatal. It is checked before the values, whose defects belong to the trial point.
        if grad_full.len() != rho.len() {
            return Err(EstimationError::InvalidInput(format!(
                "survival smoothing LAML gradient has {} entries for \
                 {} smoothing coordinates",
                grad_full.len(),
                rho.len()
            )));
        }
        // A non-finite cost IS rho-local, and the framework one layer down
        // grades exactly this condition recoverable:
        // `rho_optimizer/objective.rs` `finite_cost_or_error` returns
        // `ObjectiveEvalError::recoverable` for it. Grading it Fatal here
        // contradicted the layer this closure feeds (#2531/#2590).
        if !cost.is_finite() {
            return Err(EstimationError::TrialPointRefused {
                reason: "survival smoothing LAML cost was non-finite".to_string(),
            });
        }
        // A value probe's evaluator returns a placeholder gradient, which is not kept.
        let grad = wants_gradient.then_some(grad_full);
        // Also rho-local, and again the layer below agrees:
        // `rho_optimizer/objective.rs` `validate_outer_first_order` returns
        // `ObjectiveEvalError::recoverable` for a non-finite outer gradient.
        // `InvalidInput` was the one grading that short-circuits the seed
        // cascade (#2531/#2590).
        if grad
            .as_ref()
            .is_some_and(|gradient| gradient.iter().any(|g| !g.is_finite()))
        {
            return Err(EstimationError::TrialPointRefused {
                reason: "survival smoothing LAML gradient was non-finite".to_string(),
            });
        }
        // Advance the warm start: a certified inner mode the criterion has a value
        // at is the best available seed for the next, adjacent probe.
        *self.start.borrow_mut() = beta.clone();
        let mut solved = self.solved.borrow_mut();
        solved.retain(|(solved_rho, ..)| solved_rho != rho);
        solved.push((rho.to_owned(), cost, grad.clone(), beta));
        Ok((cost, grad, hessian))
    }

    /// The fit at the strengths `lambdas = exp(rho)`, which the model keeps.
    fn fit(&mut self, rho: &Array1<f64>, lambdas: &[f64]) -> Result<SolvedSurvival, FitFailure> {
        self.model.set_penalty_lambdas(lambdas).map_err(FitFailure::from)?;
        if let Some(averaged) = &self.averaged {
            return averaged.fit(rho);
        }
        // The final solve is the inner problem at the selected strengths, which the search has just
        // certified. From that mode it is a re-certification, not a second cold solve.
        let checkpoint = rho.to_vec();
        let options = survival_pirls_options(self.lower_bounds);
        let start = self.start.borrow().clone();
        let summary =
            run_survival_pirls(&mut self.model, start, &options, "survival transformation final")
                .map_err(|error| {
                    FitFailure::from(error)
                        .context(format!(
                            "survival transformation final fixed-lambda PIRLS failed at \
                             parameter_checkpoint={checkpoint:?}"
                        ))
                        .annotated("no fit was minted")
                })?;
        let beta = summary.beta.as_ref().to_owned();
        require_certified_survival_pirls(
            &summary,
            "survival transformation final fixed-lambda PIRLS",
            &checkpoint,
        )
        .map_err(|reason| FitFailure::raised(gam_problem::FailureCategory::Convergence, reason))?;
        let failed = |error: EstimationError| {
            FitFailure::from(error).context("failed to evaluate survival optimum")
        };
        let state = self.model.update_state(&beta).map_err(failed)?;
        // The fit reports the criterion the smoothing selection minimizes, read at the
        // published mode, so fits of the same rows can be compared by their marginal
        // likelihood. A fit with no smoothing coordinate has the same criterion. A
        // stationary point where it has no value is a saddle, or leaves a coefficient
        // direction unidentified, and is not a fit.
        let (reml_score, _, _, _) = self
            .model
            .unified_lamlobjective_and_rhogradient(&beta, &state, rho, gam_problem::EvalMode::ValueOnly)
            .map_err(|error| {
                FitFailure::from(error).context("survival criterion at the fitted mode")
            })?;
        self.model.set_penalty_lambdas(&vec![0.0; lambdas.len()]).map_err(failed)?;
        let likelihood = self.model.update_state(&beta).map_err(failed)?;
        self.model.set_penalty_lambdas(lambdas).map_err(failed)?;
        Ok(SolvedSurvival { beta, summary, state, likelihood, reml_score })
    }
}

/// The priors on the strengths of all causes, cause after cause.
fn prior_on_strengths(
    causes: usize,
    penalties: usize,
    gamma_priors: &[(String, f64, f64)],
) -> Result<RhoPrior, gam_problem::BasisError> {
    if gamma_priors.is_empty() {
        return Ok(RhoPrior::Flat);
    }
    let labels: Vec<String> = (1..=causes)
        .flat_map(|cause| {
            (0..penalties)
                .map(move |penalty| format!("cause_specific_survival_cause_{cause}_penalty_{penalty}"))
        })
        .collect();
    let keyed = gam_terms::smooth::penalty_priors::keyed_gamma_precision_priors(
        gamma_priors,
        &labels.iter().map(String::as_str).collect(),
    )?;
    let prior = |label: &String| keyed.get(label.as_str()).cloned().unwrap_or(RhoPrior::Flat);
    Ok(RhoPrior::Independent(labels.iter().map(prior).collect()))
}

fn priced_prior(prior: &RhoPrior, rho: &Array1<f64>) -> Result<RhoPriorEval, EstimationError> {
    gam_solve::rho_prior_eval::evaluate(prior, rho, InvalidPriorPolicy::HardError).map_err(
        |error| match error {
            RhoPriorError::DimensionMismatch { reason }
            | RhoPriorError::ConstraintViolation { reason } => EstimationError::InvalidInput(reason),
        },
    )
}

/// Selects one `λ` per penalty and hazard by LAML, over `ρ = log λ` (#563), starting at `start`.
/// Every inner solve keeps the structural bounds `γ ≥ 0`.
///
/// The LAML reads the observed information `H = X_exit'W_exit X_exit − X_entry'W_entry X_entry +
/// events + S(λ)`. Rows that enter late subtract, so below some `λ` it is indefinite at the inner
/// mode. That is no Laplace mode, and `unified_lamlobjective_and_rhogradient` refuses the trial
/// point. The search then moves away by itself, so the domain of `ρ` has no bound of its own for
/// left truncation (#1790, #1791, #2670, #2814).
fn select_strengths(
    hazards: &[Hazard<'_>],
    start: Array1<f64>,
    prior: &RhoPrior,
) -> Result<SurvivalSmoothingSelection, FitFailure> {
    use gam_problem::{Derivative, OuterEval};
    use gam_solve::rho_optimizer::OuterProblem;
    let coordinates = start.len();
    if coordinates == 0 {
        return Ok(SurvivalSmoothingSelection {
            log_lambdas: Array1::zeros(0),
            lambdas: Vec::new(),
            outer_iterations: 0,
            criterion_certificate: None,
            outer_hessian: None,
            outer_gradient: None,
        });
    }
    let penalties = coordinates / hazards.len();
    let own = |cause: usize| cause * penalties..(cause + 1) * penalties;
    // Derived per block from the exit design and the block's penalty (#2812). At an edge the block
    // is unpenalized, or collapsed to its null space, to working precision. That can be the honest
    // optimum: on a log-linear baseline the time block's is `λ → ∞` (#2670).
    let domains: Vec<_> = hazards.iter().map(|hazard| hazard.model.resolvability_rho_domain()).collect();
    let lower = side_by_side(domains.iter().map(|(lower, _)| lower));
    let upper = side_by_side(domains.iter().map(|(_, upper)| upper));
    if lower.len() != coordinates {
        return Err(FitFailure::invariant(format!(
            "survival smoothing domain has {} coordinates for {coordinates} smoothing coordinates",
            lower.len()
        )));
    }
    let criterion = |rho: &Array1<f64>, order: OuterEvalOrder| -> Result<Criterion, EstimationError> {
        let RhoPriorEval { mut cost, mut gradient, hessian } = priced_prior(prior, rho)?;
        let mut hessian = hessian.unwrap_or_else(|| Array2::zeros((coordinates, coordinates)));
        let (mut has_gradient, mut has_hessian) = (true, true);
        for (cause, hazard) in hazards.iter().enumerate() {
            let (value, slope, curvature) = hazard.criterion(&rho.slice(s![own(cause)]).to_owned(), order)?;
            cost += value;
            match slope {
                Some(slope) => {
                    let mut part = gradient.slice_mut(s![own(cause)]);
                    part += &slope;
                }
                None => has_gradient = false,
            }
            match curvature {
                Some(curvature) => {
                    let mut part = hessian.slice_mut(s![own(cause), own(cause)]);
                    part += &curvature;
                }
                None => has_hessian = false,
            }
        }
        Ok((cost, has_gradient.then_some(gradient), has_hessian.then_some(hessian)))
    };
    let evaluated = |rho: &Array1<f64>, order: OuterEvalOrder| -> Result<OuterEval, EstimationError> {
        let (cost, gradient, hessian) = criterion(rho, order)?;
        Ok(match gradient {
            Some(gradient) => OuterEval { cost, gradient, hessian, inner_beta_hint: None },
            None => OuterEval::value_only(cost, rho.len(), None),
        })
    };

    let context =
        format!("survival transformation smoothing-parameter selection (dim={coordinates})");
    let rows = hazards.first().map_or(0, |hazard| hazard.model.n_observations());
    let coefficients = hazards.iter().map(|hazard| hazard.start.borrow().len()).sum();
    // `run` returns `Ok` only with its certificate. Exhaustion is
    // `EstimationError::RemlDidNotConverge`, which carries the last `ρ`: a seed or a best-so-far
    // strength is never published as an estimate.
    let problem = OuterProblem::new(coordinates)
        .with_problem_size(rows, coefficients)
        .with_gradient(Derivative::Analytic)
        // The search uses the exact Hessian (#2912). On the gradient alone it stopped short of the
        // certificate with six coupled strengths, several of them near `λ → ∞` (#3201).
        .with_hessian(Derivative::Analytic)
        .with_bounds(lower, upper)
        .with_initial_rho(start);
    let mut objective = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), rho: &Array1<f64>| criterion(rho, OuterEvalOrder::Value).map(|(cost, _, _)| cost),
        |_: &mut (), rho: &Array1<f64>| evaluated(rho, OuterEvalOrder::ValueAndGradient),
        |_: &mut (), rho: &Array1<f64>, order: OuterEvalOrder| evaluated(rho, order),
        None::<fn(&mut ())>,
    );
    let result = problem.run(&mut objective, &context).map_err(FitFailure::from)?;
    let lambdas = gam_problem::checked_exp_log_strengths(result.rho.iter().copied()).map_err(|error| {
        FitFailure::raised(
            gam_problem::FailureCategory::Numerical,
            format!("survival transformation selected rho: {error}"),
        )
    })?;
    if lambdas.len() != coordinates {
        return Err(FitFailure::invariant(format!(
            "the survival smoothing search returned {} strengths for {coordinates}",
            lambdas.len()
        )));
    }
    Ok(SurvivalSmoothingSelection {
        log_lambdas: result.rho,
        lambdas,
        outer_iterations: result.iterations,
        criterion_certificate: result.criterion_certificate,
        outer_hessian: result.final_hessian,
        outer_gradient: result
            .final_measurement
            .map(gam_solve::rho_optimizer::OuterFirstOrderMeasurement::into_gradient),
    })
}

/// Selects the smoothing strengths of the hazards in `models`, solves each at its own and assembles
/// the fit. Every hazard has the penalties `penalty_blocks`, the start `beta0` and the bounds
/// `lower_bounds`. Also returns the fitted time coefficients of the first one.
pub(super) fn fit_hazards(
    spec: &SurvivalTransformationTermSpec,
    models: Vec<WorkingModelSurvival>,
    penalty_blocks: &[PenaltyBlock],
    beta0: &Array1<f64>,
    lower_bounds: Option<&Array1<f64>>,
    intercept_column: Option<usize>,
) -> Result<(UnifiedFitResult, Array1<f64>), FitFailure> {
    let (causes, penalties) = (models.len(), penalty_blocks.len());
    // The gamma priors are the caller's configuration.
    let prior = prior_on_strengths(causes, penalties, &spec.penalty_block_gamma_priors)
        .map_err(|error| FitFailure::input(error.to_string()))?;
    let seed_rho = Array1::from_vec(survival_transformation_log_lambdas(penalty_blocks)?);
    let mut hazards = Vec::with_capacity(causes);
    let mut starts = Vec::with_capacity(causes);
    for model in models {
        let (hazard, start) =
            Hazard::new(model, penalty_blocks, beta0, lower_bounds, intercept_column, &seed_rho)?;
        hazards.push(hazard);
        starts.push(start);
    }
    let selection = select_strengths(&hazards, side_by_side(&starts), &prior)?;
    let mut reml_score = priced_prior(&prior, &selection.log_lambdas).map_err(FitFailure::from)?.cost;
    let mut solved = Vec::with_capacity(causes);
    let mut penalized = Vec::with_capacity(causes);
    for (cause, hazard) in hazards.iter_mut().enumerate() {
        let own = cause * penalties..(cause + 1) * penalties;
        let lambdas = &selection.lambdas[own.clone()];
        let fitted = hazard.fit(&selection.log_lambdas.slice(s![own]).to_owned(), lambdas)?;
        reml_score += fitted.reml_score;
        solved.push(fitted);
        let mut blocks = penalty_blocks.to_vec();
        for (block, &lambda) in blocks.iter_mut().zip(lambdas) {
            block.lambda = lambda;
        }
        penalized.push(blocks);
    }
    let time_beta = solved
        .first()
        .map(|first| first.beta.slice(s![..spec.time_build.x_exit_time.ncols()]).to_owned())
        .ok_or_else(|| FitFailure::invariant("a survival fit has no hazard"))?;
    let fit = survival_unified_fit_result(
        spec,
        solved,
        selection,
        reml_score,
        &penalized,
        lower_bounds,
        &|coefficients: &Array1<f64>| {
            let (mut log_likelihood, mut deviance) = (0.0, 0.0);
            let own = coefficients.exact_chunks(beta0.len());
            for (hazard, own) in hazards.iter().zip(own) {
                let state = hazard
                    .model
                    .update_state(&own.to_owned())
                    .map_err(|error| format!("survival posterior-mean state: {error}"))?;
                log_likelihood += state.log_likelihood;
                deviance += state.deviance;
            }
            Ok((log_likelihood, deviance))
        },
    )
    // Result assembly from the fit's own state (#2937).
    .map_err(FitFailure::invariant)?;
    Ok((fit, time_beta))
}

pub(super) fn side_by_side<'a>(parts: impl IntoIterator<Item = &'a Array1<f64>>) -> Array1<f64> {
    parts.into_iter().flatten().copied().collect()
}

/// The square matrices `parts` down the diagonal, and zero between them.
pub(super) fn down_the_diagonal(parts: &[Array2<f64>]) -> Array2<f64> {
    let width = parts.iter().map(Array2::nrows).sum();
    let mut joint = Array2::zeros((width, width));
    let mut start = 0;
    for part in parts {
        let end = start + part.nrows();
        joint.slice_mut(s![start..end, start..end]).assign(part);
        start = end;
    }
    joint
}

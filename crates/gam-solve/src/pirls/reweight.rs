//! The inner loop: `runworking_model_pirls` takes a working model, a start and its options, and
//! takes damped Newton steps until a certificate holds or the budget ends.

use super::{
    CandidateEvaluation, ExportedLaplaceCurvature, HessianCurvatureKind,
    PirlsStatus, WorkingModel,
    WorkingModelPirlsOptions, WorkingModelPirlsResult, WorkingState,
    add_scaled_diagonal,
    compute_lm_d2, constraint_geometry_is_certified,
    constrained_stationarity_norm,
    project_coefficients_to_lower_bounds,
    newton_solve::gershgorin_min_eigenvalue_lower_bound,
    solve_newton_direction_dense, solve_newton_directionwith_linear_constraints,
    solve_newton_directionwith_lower_bounds,
};
use super::damping::{DAMPING_CAP, DAMPING_FLOOR, DampingSchedule, damping_can_grow};
use crate::estimate::EstimationError;
use faer::Side;
use gam_linalg::LinalgError;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::matrix::SymmetricMatrix;
use gam_linalg::sparse_exact::{factorize_sparse_spd, solve_sparse_spd};
use gam_linalg::utils::{array_is_finite, inf_norm};
use gam_problem::{Coefficients, LinearInequalityConstraints};
use ndarray::{Array1, Array2};
use std::ops::ControlFlow;

/// Only accepted steps come here, with `ρ > 0`, and for those the factor stays below 2.
#[inline]
pub(super) fn madsen_lm_accept_factor(rho: f64) -> f64 {
    let two_rho_minus_one = 2.0 * rho - 1.0;
    let cube = two_rho_minus_one * two_rho_minus_one * two_rho_minus_one;
    (1.0 - cube).clamp(1.0 / 3.0, 2.0)
}

/// The rounding band of `½·(s·D + βᵀSβ)`, whose differences this loop judges
/// ([`super::convergence::objective_rounding_band`]). It takes the sizes of the pieces and not of
/// their sum, and for the deviance the family's size before cancellation
/// ([`WorkingState::deviance_magnitude`]). A survival deviance that sums pieces of 9.5e3 to 36
/// rounds like the pieces: with a band from `|D|`, neutral steps counted as increases, and the
/// damping climbed past 1e11 (#2627).
fn penalized_objective_rounding_band(state: &WorkingState, dev_scale: f64) -> f64 {
    let magnitude =
        0.5 * (dev_scale * state.deviance_magnitude).abs() + 0.5 * state.penalty_term.abs();
    super::convergence::objective_rounding_band(state.eta.len(), state.gradient.len(), magnitude)
}

/// What the squared Newton decrement `gᵀH⁻¹g` is certified against, in the loop and after it
/// (#2469, #2814).
///
/// A Newton step promises `½·gᵀH⁻¹g`. Once that is inside the objective's rounding, no step can be
/// shown to gain anything. It is no tolerance to loosen: a threshold out of reach once exposed a
/// polish that stepped on `XᵀWX + S` where the curvature is `XᵀWX + S − HΦ` (#2273).
fn exact_newton_decrement_threshold(state: &WorkingState, dev_scale: f64) -> f64 {
    2.0 * penalized_objective_rounding_band(state, dev_scale)
}

/// The squared Newton decrement `gᵀH⁻¹g` on the penalized Hessian without damping, from a
/// factorization of its own. A bound from the damped step says nothing where the Hessian is stiff
/// and the damping large. `None` where the Hessian is indefinite, since `gᵀH⁻¹g` can be zero on a
/// slope there, or does not factorize; the loop then goes on.
fn exact_newton_decrement_sq(state: &WorkingState) -> Option<f64> {
    if !state.gradient.iter().all(|value| value.is_finite()) {
        return None;
    }
    let solution;
    match &state.hessian {
        SymmetricMatrix::Dense(hessian) => {
            if !hessian.iter().all(|value| value.is_finite()) {
                return None;
            }
            let curvature = state.firth.objective_curvature(hessian).ok()?;
            solution = curvature.cholesky(Side::Lower).ok()?.solvevec(&state.gradient);
        }
        SymmetricMatrix::Sparse(hessian) => {
            // `HΦ` is dense, and a model that has one assembles densely. If that changes, no
            // decrement is better than one in the wrong metric.
            state.firth.hessian().is_none().then_some(())?;
            let factor = factorize_sparse_spd(hessian).ok()?;
            solution = solve_sparse_spd(&factor, &state.gradient).ok()?;
        }
    }
    let decrement_sq = state.gradient.dot(&solution);
    (decrement_sq.is_finite() && decrement_sq >= 0.0).then_some(decrement_sq)
}

/// The inequalities of the fit: its linear rows, or those of its lower bounds.
fn inequality_system(
    options: &WorkingModelPirlsOptions,
) -> Option<std::borrow::Cow<'_, LinearInequalityConstraints>> {
    match options.linear_constraints.as_ref() {
        Some(rows) => Some(std::borrow::Cow::Borrowed(rows)),
        None => LinearInequalityConstraints::from_per_coordinate_lower_bounds(
            options.coefficient_lower_bounds.as_ref()?,
        )
        .map(std::borrow::Cow::Owned),
    }
}

/// Exact Newton direction `d = −H⁻¹ g` of the objective curvature `H`, or
/// `None` when `H` does not factorize as positive definite.
pub(crate) fn unconstrained_newton_direction(
    curvature: &Array2<f64>,
    gradient: &Array1<f64>,
) -> Option<Array1<f64>> {
    Some(-curvature.cholesky(Side::Lower).ok()?.solvevec(gradient))
}

/// Newton's direction on the active face, `d = Zu` with `(ZᵀHZ)u = −Zᵀg` and `Z` an orthonormal
/// basis of `null(A_active)`.
///
/// At a constrained optimum the active rows carry multipliers, and what is left of the gradient
/// lies in the face. This is Newton's step for that residual, and it stays on the face. The caller
/// checks the other rows and the residual at the new point.
///
/// `None` where the widths disagree or the reduced curvature is not positive definite. A face
/// without a free direction gives a step of zero.
pub(crate) fn active_face_newton_direction(
    curvature: &Array2<f64>,
    gradient: &Array1<f64>,
    a_active: &Array2<f64>,
) -> Option<Array1<f64>> {
    let p = gradient.len();
    if a_active.ncols() != p || curvature.nrows() != p || curvature.ncols() != p {
        return None;
    }
    // `rrqr_nullspace_basis(B)` returns an orthonormal basis of `null(Bᵀ)`;
    // with `B = A_activeᵀ` that is `null(A_active)`.
    let (null_basis, _rank) =
        gam_linalg::faer_ndarray::rrqr_nullspace_basis(&a_active.t().to_owned()).ok()?;
    if null_basis.ncols() == 0 {
        return Some(Array1::<f64>::zeros(p));
    }
    let reduced_curvature = gam_linalg::faer_ndarray::fast_atb(
        &null_basis,
        &gam_linalg::faer_ndarray::fast_ab(curvature, &null_basis),
    );
    let reduced_gradient = null_basis.t().dot(gradient);
    let reduced_direction = unconstrained_newton_direction(&reduced_curvature, &reduced_gradient)?;
    Some(null_basis.dot(&reduced_direction))
}

/// The Newton decrement on the face that binds at `beta`, `gᵀZ(ZᵀHZ)⁻¹Zᵀg`, which is that of the
/// residual the constrained certificate measures; without a binding row it is
/// [`exact_newton_decrement_sq`]. `None` without a dense finite Hessian, or where the reduced
/// curvature does not factorize.
fn exact_newton_decrement_sq_on_face(
    state: &WorkingState,
    beta: &Array1<f64>,
    inequalities: &LinearInequalityConstraints,
) -> Option<f64> {
    let hessian = state.hessian.as_dense()?;
    if !state.gradient.iter().all(|v| v.is_finite()) || !hessian.iter().all(|v| v.is_finite()) {
        return None;
    }
    let rows = crate::active_set::binding_constraint_rows(beta, &state.gradient, inequalities)?;
    let curvature = state.firth.objective_curvature(hessian).ok()?;
    let direction = if rows.nrows() > 0 {
        active_face_newton_direction(&curvature, &state.gradient, &rows)?
    } else {
        unconstrained_newton_direction(&curvature, &state.gradient)?
    };
    // `direction` is `−H⁻¹g` (on the face), so `gᵀH⁻¹g = −gᵀd`.
    let decrement_sq = -state.gradient.dot(&direction);
    (decrement_sq.is_finite() && decrement_sq >= 0.0).then_some(decrement_sq)
}

/// The exact-decrement half of the P-IRLS convergence certificate, measured on
/// a fully evaluated state: the squared Newton decrement and the threshold it is
/// certified against.
#[derive(Clone, Copy, Debug)]
pub struct ExactNewtonDecrementEvidence {
    /// `gᵀH⁻¹g` on the objective curvature, restricted to the binding face when
    /// the fit carries inequalities. `None` when that curvature does not
    /// factorize or the state is non-finite: no decrement, so no certificate.
    pub decrement_sq: Option<f64>,
    /// Twice the penalized objective's rounding band at the same state: the
    /// threshold P-IRLS certifies the decrement against.
    pub threshold: f64,
}

impl ExactNewtonDecrementEvidence {
    pub fn certifies(&self) -> bool {
        self.decrement_sq
            .is_some_and(|decrement_sq| decrement_sq <= self.threshold)
    }
}

/// The decrement's certificate, by which the loop converges beside strict KKT. A caller that has to
/// accept what the inner solver accepted uses this and not the gradient alone: under a stiff
/// penalty the gradient can stay above every band while `H⁻¹g` is below rounding (#2705).
///
/// `inequalities` is the system the solve ran under, with lower bounds as unit rows, and
/// `dev_scale` the model's [`WorkingModel::penalized_deviance_scale`]. A model with its own
/// [`WorkingModel::exact_unconstrained_decrement_sq`] certifies by that and not here.
pub fn exact_newton_decrement_evidence(
    state: &WorkingState,
    beta: &Array1<f64>,
    inequalities: Option<&LinearInequalityConstraints>,
    dev_scale: f64,
) -> ExactNewtonDecrementEvidence {
    let decrement_sq = match inequalities {
        Some(inequalities) => exact_newton_decrement_sq_on_face(state, beta, inequalities),
        None => exact_newton_decrement_sq(state),
    };
    ExactNewtonDecrementEvidence {
        decrement_sq,
        threshold: exact_newton_decrement_threshold(state, dev_scale),
    }
}

/// Certify that the observed Hessian at the mode is positive definite within its
/// own rounding, or return a lower bound on its spectrum and the tolerance the
/// bound was read against (NaN where the inertia is unknown).
fn certify_definite_at_mode(state: &WorkingState) -> Result<(), (f64, f64)> {
    let hessian = match &state.hessian {
        // Nothing upstream certified this matrix: the loop accepts indefinite
        // observed curvature.
        SymmetricMatrix::Sparse(hessian) => {
            if factorize_sparse_spd(hessian).is_ok() {
                return Ok(());
            }
            return Err((gershgorin_min_eigenvalue_lower_bound(hessian), 0.0));
        }
        SymmetricMatrix::Dense(hessian) => hessian,
    };
    if hessian.iter().all(|value| value.is_finite()) && hessian.cholesky(Side::Lower).is_ok() {
        return Ok(());
    }
    let Some((min_eigenvalue, max_eigenvalue)) = gam_linalg::utils::symmetric_extremes(hessian)
    else {
        return Err((f64::NAN, f64::NAN));
    };
    // An eigenvalue is known to the rounding of its Hessian only: `n` terms per entry and `p²`
    // products of the penalty, at the size of the largest eigenvalue (#2469).
    let p = state.gradient.len();
    let pd_tolerance = gam_linalg::roundoff::accumulation_growth(state.eta.len() + p * p)
        * min_eigenvalue.abs().max(max_eigenvalue.abs());
    if min_eigenvalue > -pd_tolerance {
        Ok(())
    } else {
        Err((min_eigenvalue, pd_tolerance))
    }
}

/// The inner problem of one fit: damped Newton steps until a certificate holds or the budget ends.
///
/// Every iterate uses the model's own curvature: observed information where the model has it, else
/// Fisher's. The Newton system depends on β alone and not on which solve failed before (#3962).
/// Away from the mode observed information may be indefinite. A dense solve then steps on
/// `descent_curvature`, whose eigenvalues are floored, and a sparse one is damped until it factors.
/// The gain ratio always compares with the Hessian itself.
///
/// At the mode the Hessian has to be observed information and positive definite. Laplace's
/// approximation is about the actual Hessian there, and Fisher's would make another criterion of
/// it. [`Self::curvature_at_the_mode`] certifies that and refuses a saddle.
///
/// No exit depends on the clock: a verdict that does changes with the load of the machine, and with
/// it β and the outer search's path (gam#979).
struct InnerSolve<'s, M: ?Sized> {
    model: &'s mut M,
    options: &'s WorkingModelPirlsOptions,
    /// The inequalities of the fit, with lower bounds as unit rows.
    inequalities: Option<&'s LinearInequalityConstraints>,
    beta: Coefficients,
    /// The damping that the next iteration starts from. It is gone at convergence: the fixed point
    /// is that of exact Newton steps (`ApproxKind: TemporarySolverDamping`).
    damping: f64,
    direction: Array1<f64>,
    /// The rows, or the bounds, that held the last step. The next one starts from them.
    active_rows: Option<Vec<usize>>,
    active_bounds: Option<Vec<usize>>,
    /// The storage of a damped dense Hessian.
    buffer: Option<SymmetricMatrix>,
    /// Whether the last step changed the objective by less than its rounding. The decrement's own
    /// factorization is paid once for each such plateau.
    at_plateau: bool,
    iterations: usize,
    gradient_norm: f64,
    /// The decrease of the objective in the last accepted step, and the trials it took.
    decrease: f64,
    trials: usize,
    lowest_objective: f64,
    max_abs_eta: f64,
}

/// What the trials from one iterate are judged by.
#[derive(Clone, Copy)]
struct Reference {
    /// The dispersion's factor `k` in the working weight.
    scale: f64,
    objective: f64,
    /// A reduction inside the objective's rounding is as good as none. The band scales with the
    /// units of `y` as the reductions do (#1127, #2469), and is zero for an objective of zero.
    rounding: f64,
}

/// A trial that was evaluated: how far the objective fell, and the state where it is accepted.
struct Trial {
    reduction: f64,
    /// The actual reduction over the predicted one.
    gain: f64,
    accepted: Option<WorkingState>,
}

/// The state an iteration ends in, and how the solve ended if it did.
type Iterated = (WorkingState, Option<PirlsStatus>);

/// `source` in the storage of `buffer`, where that has its shape.
fn copied_into(buffer: Option<SymmetricMatrix>, source: &SymmetricMatrix) -> SymmetricMatrix {
    match (buffer, source) {
        (Some(SymmetricMatrix::Dense(mut buffer)), SymmetricMatrix::Dense(source))
            if buffer.dim() == source.dim() =>
        {
            buffer.assign(source);
            SymmetricMatrix::Dense(buffer)
        }
        _ => source.clone(),
    }
}

/// Whether a trial nearer to the iterate may have the value that this one was refused.
fn a_shorter_step_may_pass(refusal: &EstimationError) -> bool {
    match refusal {
        EstimationError::LinearSystemSolveFailed(_)
        | EstimationError::HessianNotPositiveDefinite { .. } => true,
        EstimationError::InvalidInput(message) => {
            let message = message.to_ascii_lowercase();
            ["nan", "non-finite", "infinite", "overflow"].iter().any(|word| message.contains(word))
        }
        // More damping leads back to where the likelihood has a value.
        _ => refusal.is_outside_the_likelihood(),
    }
}

/// The maximum is on the edge of the link's domain: the last step toward it left the domain, as
/// `refusal` says, and the gradient did not vanish. `None` for any other refusal.
fn optimum_on_the_edge(
    refusal: &EstimationError,
    iterations: usize,
    gradient_norm: f64,
) -> Option<EstimationError> {
    let &EstimationError::InverseLinkDomainViolation { link, eta, lower, upper } = refusal else {
        return None;
    };
    Some(EstimationError::LinkFeasibilityBoundaryOptimum {
        link,
        eta,
        lower,
        upper,
        iterations,
        gradient_norm,
    })
}

/// Minimize the penalized objective from `beta`.
pub fn runworking_model_pirls<M>(
    model: &mut M,
    mut beta: Coefficients,
    options: &WorkingModelPirlsOptions,
) -> Result<WorkingModelPirlsResult, EstimationError>
where
    M: WorkingModel + ?Sized,
{
    if let Some(bounds) = options.coefficient_lower_bounds.as_ref() {
        project_coefficients_to_lower_bounds(&mut beta.0, bounds);
    }
    // Every step ends at a feasible point, so all iterates are feasible once the start is.
    if let Some(constraints) = options.linear_constraints.as_ref() {
        beta = Coefficients::new(crate::active_set::nearest_feasible_point(
            beta.as_ref(),
            constraints,
        )?);
    }
    if options.max_iterations == 0 {
        return Err(EstimationError::PirlsDidNotConverge {
            iterations: 0,
            budget: 0,
            stop: "no step was accepted".to_string(),
            last_change: f64::INFINITY,
        });
    }
    let inequalities = inequality_system(options);
    let solve = InnerSolve {
        model,
        options,
        inequalities: inequalities.as_deref(),
        direction: Array1::zeros(beta.len()),
        beta,
        // Every solve tries the undamped Newton step first and damps only when a step is rejected.
        // The damping an earlier solve ended on says nothing about this one: at an optimum a trial
        // is rejected on rounding alone, and a damping raised by many such solves in a row holds
        // the next one where it starts.
        damping: DAMPING_FLOOR,
        active_rows: options.linear_constraints.as_ref().map(|_| Vec::new()),
        active_bounds: options.coefficient_lower_bounds.as_ref().map(|_| Vec::new()),
        buffer: None,
        at_plateau: false,
        iterations: 0,
        gradient_norm: f64::INFINITY,
        decrease: f64::INFINITY,
        trials: 0,
        lowest_objective: f64::INFINITY,
        max_abs_eta: 0.0,
    };
    solve.run()
}

impl<M: WorkingModel + ?Sized> InnerSolve<'_, M> {
    fn run(mut self) -> Result<WorkingModelPirlsResult, EstimationError> {
        let own = if self.model.supports_observed_information_curvature() {
            HessianCurvatureKind::Observed
        } else {
            HessianCurvatureKind::Fisher
        };
        let mut state = self.model.update(&self.beta, own)?;
        let mut status = PirlsStatus::MaxIterationsReached;
        for iteration in 1..=self.options.max_iterations {
            self.iterations = iteration;
            let end;
            (state, end) = self.iterate(state)?;
            if let Some(end) = end {
                status = end;
                break;
            }
        }
        log::debug!(
            "[PIRLS solve-end] iters={} g_norm={:.3e} status={status:?}",
            self.iterations,
            self.gradient_norm,
        );
        state = self.polish(state)?;
        (state, status) = self.judge_the_end(state, status)?;
        // A model with a shape predicts that shape (#1786). The start is feasible and every step
        // ends at a feasible point, so a violation here is an error of the solve and is not
        // repaired.
        if let Some(constraints) = self.options.linear_constraints.as_ref() {
            let violation =
                crate::active_set::constraint_primal_feasibility(self.beta.as_ref(), constraints);
            let allowed = crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
            if !(violation <= allowed) {
                return Err(EstimationError::ParameterConstraintViolation(format!(
                    "the constrained solve ended {violation:.3e} outside its constraints, where \
                     {allowed:.3e} is rounding (#1786)"
                )));
            }
        }
        let exported_laplace_curvature = self.curvature_at_the_mode(&mut state);
        Ok(WorkingModelPirlsResult {
            constraint_kkt: self.inequalities.map(|rows| {
                crate::active_set::compute_constraint_kkt_diagnostics(
                    self.beta.as_ref(),
                    &state.gradient,
                    state.gradient_natural_scale,
                    rows,
                )
            }),
            beta: self.beta,
            state,
            status,
            iterations: self.iterations,
            lastgradient_norm: self.gradient_norm,
            last_deviance_change: self.decrease,
            last_step_halving: self.trials,
            max_abs_eta: self.max_abs_eta,
            min_penalized_deviance: self.lowest_objective,
            final_kkt_tolerance: Some(self.options.convergence_tolerance),
            exported_laplace_curvature,
        })
    }

    /// The gradient that is left at `beta` once the active inequalities have their multipliers.
    fn residual(&self, state: &WorkingState, beta: &Coefficients) -> f64 {
        constrained_stationarity_norm(
            &state.gradient,
            beta.as_ref(),
            self.options.coefficient_lower_bounds.as_ref(),
            self.options.linear_constraints.as_ref(),
        )
    }

    /// One iteration from `state`, the evaluation at `self.beta`: the damping grows until a trial
    /// is accepted. An accepted trial is the next iterate, already evaluated.
    fn iterate(&mut self, state: WorkingState) -> Result<Iterated, EstimationError> {
        // Before the work, so that the log of a killed process shows the iteration it was in.
        log::trace!(
            "[PIRLS] start iter {:>3} | damping {:.2e} | last trials {} | last decrease {:.3e}",
            self.iterations,
            self.damping,
            self.trials,
            self.decrease,
        );
        // Read after an evaluation, the first of which fixes a gamma shape for the whole solve.
        let scale = self.model.penalized_deviance_scale()?;
        let from = Reference {
            scale,
            objective: state.penalized_objective_at_scale(scale),
            rounding: penalized_objective_rounding_band(&state, scale),
        };
        if from.objective.is_finite() {
            self.lowest_objective = self.lowest_objective.min(from.objective);
        }
        // The evaluation overflowed. No step recovers from here and nothing certifies this state,
        // so it is named (#3525).
        if !array_is_finite(&state.gradient) {
            self.gradient_norm = f64::INFINITY;
            self.max_abs_eta = inf_norm(state.eta.iter().copied());
            return Ok((state, Some(PirlsStatus::Unstable)));
        }

        // The damping is scaled by the Hessian's diagonal, raised to its rounding band
        // (`compute_lm_d2`), so that columns of different scales are damped alike.
        let d2 = compute_lm_d2(&state.hessian);
        let mut damped = copied_into(self.buffer.take(), &state.hessian);
        let mut applied = 0.0;
        let mut damping = self.damping;
        let mut schedule = DampingSchedule::new();
        // Counts every pass, also those that end before a step is judged, so the loop is bounded
        // whichever branch it takes (#968).
        let mut trials = 0;
        let most_trials = self.options.max_step_halving.max(1);
        let exhausted = |trials: usize, damping: f64| {
            trials >= most_trials || !damping.is_finite() || damping > DAMPING_CAP
        };
        // The last trial of this iteration that left the link's domain. An earlier iteration's says
        // nothing about where the last iterate is.
        let mut outside: Option<EstimationError> = None;
        loop {
            trials += 1;
            add_scaled_diagonal(&mut damped, damping - applied, &d2)?;
            applied = damping;
            if let Some(refusal) = self.solve_for_direction(&state, &damped, damping, &d2)? {
                // More damping conditions the system better and shortens the step. A solve that
                // fails at the largest damping has no step to offer, and the fit ends with its
                // reason.
                if !damping_can_grow(damping) {
                    return Err(refusal);
                }
                schedule.grow(&mut damping);
                continue;
            }

            // The predicted reduction `−(gᵀδ + ½δᵀHδ)`, with the Hessian itself: the damping is no
            // part of the objective. `damped` holds `H + λD²`, so
            // `δᵀHδ = δᵀ(H + λD²)δ − λ·Σᵢ D²ᵢδᵢ²` (#295), and Jeffreys' `−HΦ` is added.
            let direction = &self.direction;
            let slope = state.gradient.dot(direction);
            let length_sq: f64 =
                direction.iter().zip(d2.iter()).map(|(step, scale)| scale * step * step).sum();
            let jeffreys = state.firth.hessian();
            let jeffreys = jeffreys.map_or(0.0, |own| direction.dot(&own.dot(direction)));
            let bend = direction.dot(&damped.dot(direction)) - damping * length_sq - jeffreys;
            let predicted = -(slope + 0.5 * bend);

            let mut at: Array1<f64> = self.beta.as_ref() + direction;
            if self.options.linear_constraints.is_none()
                && let Some(bounds) = self.options.coefficient_lower_bounds.as_ref()
            {
                project_coefficients_to_lower_bounds(&mut at, bounds);
            }
            let at = Coefficients::new(at);
            match self.judge(&at, state.hessian_curvature, from, predicted) {
                Ok(Trial { reduction, gain, accepted: Some(next) }) => {
                    log::trace!(
                        "[PIRLS] iter {:>3} | deviance {:.6e} | decrease {reduction:.3e} of \
                         {predicted:.3e} | trials {trials}",
                        self.iterations,
                        next.deviance,
                    );
                    self.beta = at;
                    self.damping = (damping * madsen_lm_accept_factor(gain)).max(DAMPING_FLOOR);
                    self.buffer = Some(damped);
                    self.decrease = reduction;
                    self.trials = trials;
                    return self.judge_the_step(next, from, outside.as_ref());
                }
                Ok(Trial { reduction, .. }) => {
                    // More damping promises less. Once the promise is below the objective's
                    // rounding, no trial can show a decrease, and the undamped steps and the
                    // certificates after the loop decide.
                    if predicted <= from.rounding || exhausted(trials, damping) {
                        self.gradient_norm = self.residual(&state, &self.beta);
                        self.max_abs_eta = inf_norm(state.eta.iter().copied());
                        log::trace!(
                            "[PIRLS] no step at iter {}: trials {trials}/{most_trials}, damping \
                             {damping:.3e}, gradient {:.3e} (relative {:.3e}), predicted decrease \
                             {predicted:.3e} (rounding {:.3e})",
                            self.iterations,
                            self.gradient_norm,
                            state.relative_gradient_norm(self.gradient_norm),
                            from.rounding,
                        );
                        return Ok((state, Some(PirlsStatus::LmStepSearchExhausted)));
                    }
                    // `δᵀHδ / δᵀD²δ` turns the new radius of a rejected step into a damping.
                    schedule.grow_from_rejected_trial(
                        &mut damping,
                        slope,
                        reduction,
                        bend / length_sq,
                    );
                }
                Err(refusal) => {
                    if !a_shorter_step_may_pass(&refusal) {
                        return Err(refusal);
                    }
                    if exhausted(trials, damping) {
                        let last_change = self.residual(&state, &self.beta);
                        let edge = optimum_on_the_edge(&refusal, self.iterations, last_change);
                        return Err(edge.unwrap_or_else(|| EstimationError::PirlsDidNotConverge {
                            iterations: self.iterations,
                            budget: self.options.max_iterations,
                            stop: "the Levenberg-Marquardt damping reached its bound without an \
                                   acceptable step"
                                .to_string(),
                            last_change,
                        }));
                    }
                    if matches!(refusal, EstimationError::InverseLinkDomainViolation { .. }) {
                        outside = Some(refusal);
                    }
                    schedule.grow(&mut damping);
                }
            }
        }
    }

    /// Solve `(H + λD²)·d = −g` into `self.direction`, where `damped` is `H + λD²`.
    ///
    /// `Some` is the refusal of a system that more damping may solve. Any other failure is an
    /// error.
    fn solve_for_direction(
        &mut self,
        state: &WorkingState,
        damped: &SymmetricMatrix,
        damping: f64,
        d2: &Array1<f64>,
    ) -> Result<Option<EstimationError>, EstimationError> {
        let rows = self.options.linear_constraints.as_ref();
        let bounds = self.options.coefficient_lower_bounds.as_ref();
        let constrained = rows.is_some() || bounds.is_some();
        let solved: Result<(), EstimationError> = match damped {
            SymmetricMatrix::Sparse(_) if constrained => {
                crate::bail_invalid_estim!(
                    "sparse-native PIRLS does not support constrained solves"
                )
            }
            SymmetricMatrix::Sparse(damped) => match factorize_sparse_spd(damped) {
                // More damping makes an indefinite curvature factor. Every other refusal is about
                // the pattern or the input.
                Err(refusal @ LinalgError::HessianNotPositiveDefinite { .. }) => {
                    Err(refusal.into())
                }
                factor => {
                    self.direction = -solve_sparse_spd(&factor?, &state.gradient)?;
                    Ok(())
                }
            },
            SymmetricMatrix::Dense(damped) => {
                let curvature = state.firth.objective_curvature(damped)?;
                let (curvature, gradient) = (curvature.as_ref(), &state.gradient);
                if let Some(rows) = rows {
                    solve_newton_directionwith_linear_constraints(
                        curvature,
                        gradient,
                        self.beta.as_ref(),
                        rows,
                        &mut self.direction,
                        self.active_rows.as_mut(),
                    )
                } else if let Some(bounds) = bounds {
                    solve_newton_directionwith_lower_bounds(
                        curvature,
                        gradient,
                        self.beta.as_ref(),
                        bounds,
                        &mut self.direction,
                        self.active_bounds.as_mut(),
                    )
                } else {
                    let direction = &mut self.direction;
                    match self.model.solve_direction_from_root(
                        &self.beta, state, damping, d2, direction,
                    ) {
                        Ok(true) => Ok(()),
                        Ok(false) => solve_newton_direction_dense(curvature, gradient, direction),
                        Err(refusal) => Err(refusal),
                    }
                }
            }
        };
        if solved.is_ok() && !array_is_finite(&self.direction) {
            return Ok(Some(EstimationError::InvalidInput(format!(
                "{}PIRLS produced non-finite step direction at iteration {} with damping \
                 λ={damping:.3e}",
                if constrained { "constrained " } else { "" },
                self.iterations,
            ))));
        }
        Ok(solved.err())
    }

    /// Evaluate the trial `at` and compare what it gains with `predicted`.
    ///
    /// Where the predicted reduction is inside the objective's rounding, and the actual one too,
    /// the step is neutral, with a gain of one, and not judged by the sign of noise. A trial is
    /// rejected for arithmetic that is not finite, never for the size of its predictor.
    fn judge(
        &mut self,
        at: &Coefficients,
        curvature: HessianCurvatureKind,
        from: Reference,
        predicted: f64,
    ) -> Result<Trial, EstimationError> {
        let candidate = self.model.evaluate_candidate(at, curvature)?;
        let objective = candidate.penalized_objective_at_scale(from.scale);
        let reduction = from.objective - objective;
        let gain = if predicted > from.rounding {
            reduction / predicted
        } else if reduction >= -from.rounding {
            1.0
        } else {
            -1.0
        };
        if !(gain > 0.0 && objective.is_finite() && candidate.arithmetic_finite()) {
            return Ok(Trial { reduction, gain, accepted: None });
        }
        let state = match candidate {
            CandidateEvaluation::Full(state) => state,
            CandidateEvaluation::Rows(..) => self.model.complete_candidate(at, curvature)?,
        };
        self.lowest_objective = self.lowest_objective.min(objective);
        Ok(Trial { reduction, gain, accepted: Some(state) })
    }

    /// Whether the solve ends at the step it has just taken from `from` to `state`.
    ///
    /// Strict KKT certifies it, or the decrement, where the gradient is large by nature and `H⁻¹g`
    /// is not. Feasibility and complementarity are required beside either and never folded into one
    /// maximum with it (#2705, [`constrained_stationarity_norm`]).
    fn judge_the_step(
        &mut self,
        state: WorkingState,
        from: Reference,
        outside: Option<&EstimationError>,
    ) -> Result<Iterated, EstimationError> {
        self.gradient_norm = self.residual(&state, &self.beta);
        self.max_abs_eta = inf_norm(state.eta.iter().copied());
        // Without measurable progress the decrement at the accepted state is computed, with a
        // factorization of its own. That of the damped step belongs to the state before it. Without
        // it a constrained plateau had no exit and ran through its whole budget.
        let plateau = self.decrease.abs() <= from.rounding;
        let known = std::mem::replace(&mut self.at_plateau, plateau);
        let evidence = if plateau && !known {
            Some(self.decrement_evidence(&state, from.scale)?)
        } else {
            None
        };
        let by_decrement = evidence.is_some_and(|evidence| evidence.certifies());
        let by_gradient =
            state.certifies_kkt(self.gradient_norm, self.options.convergence_tolerance);
        if let Some(evidence) = evidence {
            log::debug!(
                "[PIRLS exact-decrement] iter={} decrement_sq={:.6e} threshold={:.6e} \
                 gradient_norm={:.6e} relative_gradient={:.6e}",
                self.iterations,
                evidence.decrement_sq.unwrap_or(f64::NAN),
                evidence.threshold,
                self.gradient_norm,
                state.relative_gradient_norm(self.gradient_norm),
            );
        }
        // The decrement vanishes without the gradient where the curvature diverges, as it does for
        // a mean at the edge of its domain: `1/μ` for a Poisson mean with the identity link. If a
        // step toward that edge was rejected as infeasible as well, this is the edge and no mode.
        if by_decrement
            && !by_gradient
            && let Some(edge) = outside.and_then(|refusal| {
                optimum_on_the_edge(refusal, self.iterations, self.gradient_norm)
            })
        {
            return Err(edge);
        }
        if (by_gradient || by_decrement)
            && constraint_geometry_is_certified(
                self.beta.as_ref(),
                &state.gradient,
                state.gradient_natural_scale,
                self.options.linear_constraints.as_ref(),
            )
        {
            // This holds at a saddle too (#3318).
            if let Some(lower) = self.step_off_a_saddle(&state, from.scale)? {
                self.at_plateau = false;
                return Ok((lower, None));
            }
            return Ok((state, Some(PirlsStatus::Converged)));
        }
        // Below the objective's resolution the gain ratio cannot choose a damping any more, and
        // going on would accept neutral steps until the budget is gone (#2616). A decrement that
        // could be computed shows that the Hessian is there, and the state goes to the undamped
        // refinement, on its active face if it has one. That certifies it or leaves this status
        // standing.
        let spent = evidence.is_some_and(|evidence| evidence.decrement_sq.is_some());
        Ok((state, spent.then_some(PirlsStatus::LmStepSearchExhausted)))
    }

    /// [`exact_newton_decrement_evidence`] at `state`. Under constraints it is about the binding
    /// face. Without them a model that keeps a square root answers from it and not from the
    /// gradient, whose terms cancel.
    fn decrement_evidence(
        &mut self,
        state: &WorkingState,
        scale: f64,
    ) -> Result<ExactNewtonDecrementEvidence, EstimationError> {
        let own = match self.inequalities {
            Some(_) => None,
            None => self.model.exact_unconstrained_decrement_sq(&self.beta, state).transpose(),
        };
        let decrement_sq = match own {
            None => {
                let beta = self.beta.as_ref();
                return Ok(exact_newton_decrement_evidence(state, beta, self.inequalities, scale));
            }
            Some(Ok(decrement_sq)) => Some(decrement_sq),
            // The curvature has no Cholesky factor. A saddle has no decrement.
            Some(Err(EstimationError::LinearSystemSolveFailed(_))) => None,
            Some(Err(error)) => return Err(error),
        };
        let threshold = exact_newton_decrement_threshold(state, scale);
        Ok(ExactNewtonDecrementEvidence { decrement_sq, threshold })
    }

    /// Leaves a stationary point that is no minimum (#3318).
    ///
    /// A gradient of zero and a decrement of zero hold at a saddle too, and the objective with
    /// Jeffreys' term, `−ℓ + ½βᵀSβ − Φ`, is not convex. On a separated step whose design is
    /// symmetric under a reflection no iterate leaves the symmetric subspace, and the solve
    /// converged to a saddle with `λ_min = −3.9e-4`.
    ///
    /// An eigenvalue below the curvature's rounding `p·ε·‖H‖₂` is followed along its vector `v`,
    /// turned so that `vᵀg ≤ 0`. Two evaluations resolve a decrease beyond twice the objective's
    /// band, so the first step is the one that promises twice that, `½|λ|t² = 4·band`. A step is
    /// doubled as long as the objective falls by more than the resolution.
    ///
    /// The solve then stands at the lowest point, whose state is returned, evaluated last, so that
    /// the model's buffers describe it. `None` where the curvature is semidefinite to rounding or
    /// no step shows a decrease: this point then cannot be told from a minimum, and the model is
    /// evaluated at it again if a trial moved it.
    ///
    /// For dense Hessians, which every objective with Jeffreys' term has, and without inequalities,
    /// under which the condition is one on the critical cone.
    fn step_off_a_saddle(
        &mut self,
        state: &WorkingState,
        scale: f64,
    ) -> Result<Option<WorkingState>, EstimationError> {
        let Some(hessian) = state.hessian.as_dense().filter(|_| self.inequalities.is_none()) else {
            return Ok(None);
        };
        if !array_is_finite(hessian) || !array_is_finite(&state.gradient) {
            return Ok(None);
        }
        let curvature = state.firth.objective_curvature(hessian)?;
        if curvature.cholesky(Side::Lower).is_ok() {
            return Ok(None);
        }
        let Ok((eigenvalues, eigenvectors)) = curvature.eigh(Side::Lower) else {
            return Ok(None);
        };
        let spectral_radius = inf_norm(eigenvalues.iter().copied());
        let (lowest, eigenvalue) = eigenvalues
            .iter()
            .copied()
            .enumerate()
            .fold((0, f64::INFINITY), |best, next| if next.1 < best.1 { next } else { best });
        if !(eigenvalue < -f64::EPSILON * eigenvalues.len() as f64 * spectral_radius) {
            return Ok(None);
        }
        let mut direction = eigenvectors.column(lowest).to_owned();
        // At an exactly symmetric saddle `vᵀg` vanishes and either side descends equally. The
        // largest component is made positive there, so that the choice is deterministic.
        let slope = direction.dot(&state.gradient);
        let lead = direction
            .iter()
            .fold(0.0_f64, |lead, &v| if v.abs() > lead.abs() { v } else { lead });
        if slope > 0.0 || (slope == 0.0 && lead < 0.0) {
            direction.mapv_inplace(|v| -v);
        }

        let start = state.penalized_objective_at_scale(scale);
        let band = penalized_objective_rounding_band(state, scale);
        let mut step = (8.0 * band / eigenvalue.abs()).sqrt();
        if !(start.is_finite() && step.is_finite() && step > 0.0) {
            return Ok(None);
        }
        let mut lower: Option<(Coefficients, WorkingState)> = None;
        let mut reference = (start, band);
        let mut model_is_there = true;
        loop {
            let trial = Coefficients::new(self.beta.as_ref() + &(step * &direction));
            if !array_is_finite(&trial.0) {
                break;
            }
            model_is_there = false;
            let Ok(reached) = self.model.update(&trial, state.hessian_curvature) else {
                break;
            };
            let objective = reached.penalized_objective_at_scale(scale);
            let band = penalized_objective_rounding_band(&reached, scale);
            if !(objective.is_finite() && reference.0 - objective > reference.1 + band) {
                break;
            }
            reference = (objective, band);
            lower = Some((trial, reached));
            model_is_there = true;
            step *= 2.0;
        }
        log::debug!(
            "[PIRLS] stationary point with negative curvature (λ_min={eigenvalue:.3e}, \
             ‖H‖₂={spectral_radius:.3e}): objective {start:.12e} -> {:.12e}{}",
            reference.0,
            if lower.is_some() { "" } else { ", a minimum to resolution" },
        );
        let Some((beta, reached)) = lower else {
            if !model_is_there {
                self.model.update(&self.beta, state.hessian_curvature)?;
            }
            return Ok(None);
        };
        self.beta = beta;
        Ok(Some(if model_is_there {
            reached
        } else {
            self.model.update(&self.beta, state.hessian_curvature)?
        }))
    }

    /// A few undamped steps `β̂ ← β̂ − H⁻¹g` from where the loop ended (#1122).
    ///
    /// Both certificates are relative. A Gaussian fit meets them at its first accepted step, which
    /// was damped, and is then left with a gradient `λ·D²·β̂` parallel to `β̂`. That is negligible
    /// here but not outside: the outer gradient relies on `∇F(β̂) = 0`, and lacks the term
    /// `gᵀ·dβ̂/dψ` that a difference of the criterion shows. For a Matérn range the criterion
    /// multiplied it by about 259.
    ///
    /// The first step is exact for a quadratic objective, and none can make a fit worse
    /// ([`Self::polish_step`]).
    fn polish(&mut self, mut state: WorkingState) -> Result<WorkingState, EstimationError> {
        // Newton's steps converge quadratically here. A polish that has not certified after 8 is
        // not converging, and the certificate after it decides, never this count.
        const MOST_STEPS: usize = 8;
        for step in 1..=MOST_STEPS {
            match self.polish_step(&state)? {
                ControlFlow::Continue(polished) => state = polished,
                ControlFlow::Break(reason) => {
                    log::trace!("[PIRLS] undamped step {step} is not taken: {reason}");
                    break;
                }
            }
        }
        Ok(state)
    }

    /// Newton's step for the residual that the certificate measures, on the active face where there
    /// is one ([`active_face_newton_direction`]). It is taken only from a positive definite
    /// Hessian, and only for a smaller residual or a decrease beyond rounding, so a fit that is
    /// stationary to rounding does not move.
    fn polish_step(
        &mut self,
        state: &WorkingState,
    ) -> Result<ControlFlow<&'static str, WorkingState>, EstimationError> {
        use ControlFlow::{Break, Continue};
        // It carries no damping.
        let Some(hessian) = state.hessian.as_dense() else {
            return Ok(Break("the Hessian is not dense"));
        };
        let left = self.residual(state, &self.beta);
        if state.certifies_kkt(left, self.options.convergence_tolerance) {
            return Ok(Break("the gradient is certified"));
        }
        if !(left > 0.0 && array_is_finite(&state.gradient) && array_is_finite(hessian)) {
            return Ok(Break("no residual is left, or the state is not finite"));
        }
        let curvature = state.firth.objective_curvature(hessian)?;
        // The face is that of this iterate; a step can change it.
        let (at, gradient) = (self.beta.as_ref(), &state.gradient);
        let rows = self
            .inequalities
            .and_then(|rows| crate::active_set::binding_constraint_rows(at, gradient, rows))
            .filter(|rows| rows.nrows() > 0);
        let Some(direction) = (match rows.as_ref() {
            Some(rows) => active_face_newton_direction(&curvature, gradient, rows),
            None => unconstrained_newton_direction(&curvature, gradient),
        }) else {
            return Ok(Break("the curvature is not positive definite"));
        };
        // The refinement of a converged iterate is small beside it. A large step is the sign of a
        // nearly singular Hessian, which the damping had held.
        let most = 0.25 * at.dot(at).max(1.0);
        if !(array_is_finite(&direction) && direction.dot(&direction) <= most) {
            return Ok(Break("the step is too large for a refinement"));
        }
        let beta = Coefficients::new(at + &direction);
        let polished = match self.model.update(&beta, state.hessian_curvature) {
            Ok(polished) => polished,
            Err(error) => {
                log::trace!("[PIRLS] no evaluation after an undamped step: {error}");
                return Ok(Break("its end has no evaluation"));
            }
        };
        // The step says nothing about the rows that were inactive. A point outside the constraints
        // is refused and not projected: the projection is no Newton step, and the guard below would
        // judge another point than it measured (#2705).
        if self.inequalities.is_some_and(|rows| {
            let violation = crate::active_set::constraint_primal_feasibility(beta.as_ref(), rows);
            !(violation <= crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL)
        }) {
            return Ok(Break("it leaves the feasible set"));
        }
        // Kept only where the objective did not rise, which excludes an overshoot, and where there
        // is progress: a smaller residual, or a decrease beyond rounding. The second is what a
        // steep penalty allows to be seen, since the residual `XᵀW(η − z) + λSβ` is formed by
        // cancellation there and stays at a floor (#2668).
        let left_after = self.residual(&polished, &beta);
        let scale = self.model.penalized_deviance_scale()?;
        let [before, after] =
            [state, &polished].map(|state| state.penalized_objective_at_scale(scale));
        let [band_before, band_after] =
            [state, &polished].map(|state| penalized_objective_rounding_band(state, scale));
        // Two bounds on the rise. The difference of the values is one, up to their rounding, and
        // that exceeds their bands where a predictor is a small difference of large products. The
        // slope left at the end of the step is the other and takes no such difference: the Hessian
        // is positive definite, so the objective is convex along the step and rises by at most
        // `g₁·d`. One event in 50 rows has a predictor of 44,345. A step that shrank the gradient
        // 44 times and lowered the objective by 5e-16 was refused there, because the values had
        // risen by 2e-15.
        let rise = (after - before).min(polished.gradient.dot(&direction));
        let rose = !(before.is_finite() && after.is_finite() && rise <= band_before + band_after);
        let progress = left_after < left || before - after > band_before;
        if rose || !left_after.is_finite() || !progress {
            return Ok(Break("neither the residual nor the objective fell"));
        }
        log::trace!(
            "[PIRLS] undamped step: gradient {left:.3e} -> {left_after:.3e}, objective \
             {before:.12e} -> {after:.12e}"
        );
        self.beta = beta;
        self.gradient_norm = left_after;
        Ok(Continue(polished))
    }

    /// Judges the state the solve ended in, whichever way it did, unless it is judged already.
    ///
    /// In the loop the decrement is only computed on a plateau. A stiff system can make measurable
    /// progress in every iteration while its decrement is already below rounding, and a rejected
    /// trial can end the loop before it. The budget must not be part of what convergence means.
    fn judge_the_end(
        &mut self,
        state: WorkingState,
        status: PirlsStatus,
    ) -> Result<(WorkingState, PirlsStatus), EstimationError> {
        if matches!(status, PirlsStatus::Converged | PirlsStatus::Unstable) {
            return Ok((state, status));
        }
        let scale = self.model.penalized_deviance_scale()?;
        // The gradient alone passes a saddle (#3318). The loop has ended, so the lower point beside
        // it is handed back, and never as converged.
        if let Some(lower) = self.step_off_a_saddle(&state, scale)? {
            return Ok((lower, status));
        }
        let gradient_norm = self.residual(&state, &self.beta);
        let evidence = self.decrement_evidence(&state, scale)?;
        log::debug!(
            "[PIRLS final exact-decrement] decrement_sq={:.6e} threshold={:.6e} \
             gradient_norm={gradient_norm:.6e} status_before={status:?}",
            evidence.decrement_sq.unwrap_or(f64::NAN),
            evidence.threshold,
        );
        // The constraints' geometry is required beside either certificate: `gradient_norm` is the
        // gradient's residual alone (#2705).
        let certified = constraint_geometry_is_certified(
            self.beta.as_ref(),
            &state.gradient,
            state.gradient_natural_scale,
            self.inequalities,
        ) && (state.certifies_kkt(gradient_norm, self.options.convergence_tolerance)
            || evidence.certifies());
        Ok((state, if certified { PirlsStatus::Converged } else { status }))
    }

    /// The curvature at the mode, for Laplace's approximation. It needs the actual Hessian, and a
    /// mode is a minimum only where that is positive definite. The loop accepts an indefinite one
    /// on its way (#3962), so it is certified here:
    /// - positive definite within its rounding: `ObservedExact`;
    /// - a saddle, or not certified: `InvalidObservedCurvature`, with the witness, and the caller
    ///   decides. `state` still carries the matrix that the label describes;
    /// - a model without observed curvature, because its link is canonical or by design:
    ///   `ExpectedInformationSurrogate`.
    fn curvature_at_the_mode(&mut self, state: &mut WorkingState) -> ExportedLaplaceCurvature {
        if !self.model.supports_observed_information_curvature() {
            return ExportedLaplaceCurvature::ExpectedInformationSurrogate;
        }
        // The loop iterates on this curvature, so `state` is its reading at β̂ unless the model
        // substituted another kind.
        let reading = if state.hessian_curvature == HessianCurvatureKind::Observed {
            Ok(())
        } else {
            self.model
                .update(&self.beta, HessianCurvatureKind::Observed)
                .map(|observed| *state = observed)
        };
        let verdict = match reading {
            Ok(()) => certify_definite_at_mode(state),
            Err(error) => {
                log::debug!("[PIRLS] no observed Hessian at the mode: {error}");
                Err((f64::NAN, f64::NAN))
            }
        };
        let Err((min_eigenvalue, pd_tolerance)) = verdict else {
            return ExportedLaplaceCurvature::ObservedExact;
        };
        let gradient_norm = self.residual(state, &self.beta);
        log::debug!(
            "[PIRLS] the observed Hessian at the mode is not certified positive definite: \
             λ_min ≥ {min_eigenvalue:.3e}, pd_tol={pd_tolerance:.3e}, ‖g‖={gradient_norm:.3e}"
        );
        ExportedLaplaceCurvature::InvalidObservedCurvature {
            min_eigenvalue,
            pd_tolerance,
            gradient_norm,
        }
    }
}

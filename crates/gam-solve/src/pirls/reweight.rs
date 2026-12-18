//! The inner loop: `runworking_model_pirls` takes a working model, a start and its options, and
//! takes damped Newton steps until a certificate holds or the budget ends.

use super::{
    CandidateEvaluation, ExportedLaplaceCurvature, HessianCurvatureKind, PirlsAcceptedStateCacheKey,
    PirlsStatus, SoftAcceptProgress, WorkingModel, WorkingModelIterationInfo,
    WorkingModelPirlsOptions, WorkingModelPirlsResult, WorkingState,
    add_scaled_diagonal,
    compute_constraint_kkt_diagnostics, compute_lm_d2, constraint_geometry_is_certified,
    constrained_stationarity_norm,
    linear_constraints_from_lower_bounds, pirls_soft_acceptance,
    project_coefficients_to_lower_bounds,
    objective_curvature_for_direction,
    newton_solve::gershgorin_min_eigenvalue_lower_bound,
    solve_newton_directionwith_linear_constraints, solve_newton_directionwith_lower_bounds,
};
use crate::estimate::EstimationError;
use crate::loop_guard::{
    FlatStreak, IterationBound, LoopVerdict, MADSEN_DAMPING_FLOOR,
    RejectEscalator,
};
use faer::Side;
use gam_linalg::LinalgError;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::matrix::SymmetricMatrix;
use gam_linalg::sparse_exact::{factorize_sparse_spd, solve_sparse_spd};
use gam_linalg::utils::{array_is_finite, inf_norm};
use gam_problem::Coefficients;
use ndarray::{Array1, Array2};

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
pub(super) fn exact_newton_decrement_sq(
    state: &WorkingState,
    correction: Option<&Array2<f64>>,
) -> Option<f64> {
    if !state.gradient.iter().all(|value| value.is_finite()) {
        return None;
    }
    let solution;
    match &state.hessian {
        SymmetricMatrix::Dense(hessian) => {
            if !hessian.iter().all(|value| value.is_finite()) {
                return None;
            }
            let curvature = objective_curvature_for_direction(hessian, correction).ok()?;
            solution = curvature.cholesky(Side::Lower).ok()?.solvevec(&state.gradient);
        }
        SymmetricMatrix::Sparse(hessian) => {
            // A correction is dense, and a model that has one assembles densely. If that changes,
            // no decrement is better than one in the wrong metric.
            correction.is_none().then_some(())?;
            let factor = factorize_sparse_spd(hessian).ok()?;
            solution = solve_sparse_spd(&factor, &state.gradient).ok()?;
        }
    }
    let decrement_sq = state.gradient.dot(&solution);
    (decrement_sq.is_finite() && decrement_sq >= 0.0).then_some(decrement_sq)
}

/// The objective PIRLS minimizes at `state`: `½(k·D + βᵀSβ) − Φ`, the Jeffreys
/// term `Φ` entering only under Firth bias reduction (it is added to the
/// log-likelihood, so the deviance drops by `2Φ`).
fn penalized_objective_value(state: &WorkingState, dev_scale: f64, firth: bool) -> f64 {
    let value = 0.5 * (dev_scale * state.deviance + state.penalty_term);
    match state.jeffreys_logdet() {
        Some(jeffreys_logdet) if firth => value - jeffreys_logdet,
        _ => value,
    }
}

/// Leaves a stationary point that is no minimum (#3318).
///
/// A gradient of zero and a decrement of zero hold at a saddle too, and the objective with
/// Jeffreys' term, `−ℓ + ½βᵀSβ − Φ`, is not convex. On a separated step whose design is symmetric
/// under a reflection no iterate leaves the symmetric subspace, and the solve converged to a saddle
/// with `λ_min = −3.9e-4`.
///
/// An eigenvalue below the curvature's rounding `p·ε·‖H‖₂` is followed along its vector `v`, turned
/// so that `vᵀg ≤ 0`. Two evaluations resolve a decrease beyond twice the objective's band, so the
/// first step is the one that promises twice that, `½|λ|t² = 4·band`. A step is doubled as long as
/// the objective falls by more than the resolution.
///
/// The lowest point and its state are returned, evaluated last, so that the model's buffers
/// describe it. `None` where the curvature is semidefinite to rounding or no step shows a decrease:
/// this point then cannot be told from a minimum, and the model is evaluated at `beta` again if a
/// trial moved it.
///
/// For dense Hessians, which every objective with Jeffreys' term has.
fn resolvable_negative_curvature_step<M>(
    model: &mut M,
    beta: &Coefficients,
    state: &WorkingState,
    dev_scale: f64,
    firth: bool,
) -> Result<Option<(Coefficients, WorkingState)>, EstimationError>
where
    M: WorkingModel + ?Sized,
{
    let Some(hessian) = state.hessian.as_dense() else {
        return Ok(None);
    };
    if !hessian.iter().all(|value| value.is_finite())
        || !state.gradient.iter().all(|value| value.is_finite())
    {
        return Ok(None);
    }
    let correction = model.objective_hessian_matrix_correction().cloned();
    let curvature = objective_curvature_for_direction(hessian, correction.as_ref())?;
    if gam_linalg::faer_ndarray::FaerCholesky::cholesky(curvature.as_ref(), faer::Side::Lower)
        .is_ok()
    {
        return Ok(None);
    }
    let Ok((eigenvalues, eigenvectors)) =
        gam_linalg::faer_ndarray::FaerEigh::eigh(curvature.as_ref(), faer::Side::Lower)
    else {
        return Ok(None);
    };
    let p = eigenvalues.len();
    let spectral_radius = eigenvalues.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let (min_index, min_eigenvalue) = eigenvalues
        .iter()
        .copied()
        .enumerate()
        .fold((0, f64::INFINITY), |best, (k, value)| {
            if value < best.1 { (k, value) } else { best }
        });
    if !(min_eigenvalue < -f64::EPSILON * p as f64 * spectral_radius) {
        return Ok(None);
    }
    let mut direction = eigenvectors.column(min_index).to_owned();
    // Descend along `v`: `vᵀg ≤ 0`. At an exactly symmetric saddle `vᵀg`
    // vanishes and either side descends equally; the tie is broken by making
    // the largest-magnitude component positive, so the choice is deterministic.
    let slope = direction.dot(&state.gradient);
    let flip = if slope != 0.0 {
        slope > 0.0
    } else {
        let lead = direction
            .iter()
            .copied()
            .fold(0.0_f64, |acc, v| if v.abs() > acc.abs() { v } else { acc });
        lead < 0.0
    };
    if flip {
        direction.mapv_inplace(|v| -v);
    }

    let base_objective = penalized_objective_value(state, dev_scale, firth);
    let base_band = penalized_objective_rounding_band(state, dev_scale);
    let mut step = (8.0 * base_band / min_eigenvalue.abs()).sqrt();
    if !(base_objective.is_finite() && step.is_finite() && step > 0.0) {
        return Ok(None);
    }
    let mut best: Option<(Coefficients, WorkingState, f64)> = None;
    let mut model_at_best = true;
    loop {
        let trial = Coefficients::new(beta.as_ref() + &(step * &direction));
        if !trial.as_ref().iter().all(|v| v.is_finite()) {
            break;
        }
        model_at_best = false;
        let Ok(trial_state) = model.update_with_curvature(&trial, state.hessian_curvature) else {
            break;
        };
        let trial_objective = penalized_objective_value(&trial_state, dev_scale, firth);
        let (reference_objective, reference_band) = match best.as_ref() {
            Some((_, best_state, best_objective)) => (
                *best_objective,
                penalized_objective_rounding_band(best_state, dev_scale),
            ),
            None => (base_objective, base_band),
        };
        let resolution =
            reference_band + penalized_objective_rounding_band(&trial_state, dev_scale);
        if !(trial_objective.is_finite() && reference_objective - trial_objective > resolution) {
            break;
        }
        best = Some((trial, trial_state, trial_objective));
        model_at_best = true;
        step *= 2.0;
    }
    match best {
        Some((best_beta, best_state, best_objective)) => {
            log::debug!(
                "[PIRLS] stationary point has negative objective curvature \
                 (λ_min={min_eigenvalue:.3e}, ‖H‖₂={spectral_radius:.3e}): stepped \
                 ‖Δβ‖={:.3e} along its eigenvector, objective {base_objective:.12e} -> \
                 {best_objective:.12e}",
                0.5 * step
            );
            let best_state = if model_at_best {
                best_state
            } else {
                model.update_with_curvature(&best_beta, state.hessian_curvature)?
            };
            Ok(Some((best_beta, best_state)))
        }
        None => {
            if !model_at_best {
                model.update_with_curvature(beta, state.hessian_curvature)?;
            }
            log::debug!(
                "[PIRLS] stationary point has negative objective curvature \
                 (λ_min={min_eigenvalue:.3e}) but no step along it lowers the objective \
                 beyond its rounding band; certified as a minimum to resolution"
            );
            Ok(None)
        }
    }
}

/// Whether a constrained iterate meets the band of the outer search's own check of the constraints
/// (`enforce_constraint_kkt`), without which it is not accepted as a stalled minimum.
///
/// On a face near a vertex the objective can be flat while the constrained residual is far outside
/// that check. Accepting such a point made the success of a fit depend on the start, a cached one
/// or a cold one (#873).
///
/// Stationarity is held to `10·kkt_tolerance`, as in `near_stationary_kkt`, relative to
/// `gradient_scale` (`crate::active_set::exceeds_at_gradient_scale`): a gradient that sums n terms
/// does not leave a converged optimum outside a fixed band (#879, #989). `true` without
/// constraints.
pub(crate) fn constraint_kkt_admits_soft_accept(
    options: &WorkingModelPirlsOptions,
    beta: &Array1<f64>,
    gradient: &Array1<f64>,
    gradient_scale: f64,
    kkt_tolerance: f64,
) -> bool {
    // Mirror the exported-diagnostic construction in the result assembly (and
    // the outer gate's input): prefer explicit linear constraints, else derive
    // the constraint rows from the coordinate lower bounds.
    let diag = match options.linear_constraints.as_ref() {
        Some(lin) => Some(compute_constraint_kkt_diagnostics(
            beta,
            gradient,
            gradient_scale,
            lin,
        )),
        None => options.coefficient_lower_bounds.as_ref().and_then(|lb| {
            linear_constraints_from_lower_bounds(lb).map(|lin| {
                compute_constraint_kkt_diagnostics(beta, gradient, gradient_scale, &lin)
            })
        }),
    };
    match diag {
        None => true,
        Some(kkt) => {
            // By the predicate the outer check and the active-set solver use (#879, #989).
            kkt.primal_feasibility <= crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
                && !crate::active_set::exceeds_at_gradient_scale(
                    kkt.stationarity,
                    kkt_tolerance * 10.0,
                    kkt.gradient_scale,
                )
        }
    }
}

/// The inequalities of the fit: its linear rows, or those of its lower bounds. The polish takes its
/// face, its feasibility and its residual from here.
pub(crate) fn polish_inequality_system(
    options: &WorkingModelPirlsOptions,
) -> Option<std::borrow::Cow<'_, gam_problem::LinearInequalityConstraints>> {
    match options.linear_constraints.as_ref() {
        Some(lin) => Some(std::borrow::Cow::Borrowed(lin)),
        None => options
            .coefficient_lower_bounds
            .as_ref()
            .and_then(|lb| linear_constraints_from_lower_bounds(lb))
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
/// [`exact_newton_decrement_sq`]. `None` without inequalities, without a dense finite Hessian, or
/// where the reduced curvature does not factorize.
pub(crate) fn exact_face_newton_decrement_sq(
    state: &WorkingState,
    correction: Option<&Array2<f64>>,
    beta: &Array1<f64>,
    options: &WorkingModelPirlsOptions,
) -> Option<f64> {
    let inequalities = polish_inequality_system(options)?;
    exact_newton_decrement_sq_on_face(state, correction, beta, &inequalities)
}

/// [`exact_face_newton_decrement_sq`] for an explicit inequality system rather
/// than the one a set of solve options induces, so a consumer holding the
/// system itself measures the same face the solve certified on.
fn exact_newton_decrement_sq_on_face(
    state: &WorkingState,
    correction: Option<&Array2<f64>>,
    beta: &Array1<f64>,
    inequalities: &gam_problem::LinearInequalityConstraints,
) -> Option<f64> {
    let hessian = state.hessian.as_dense()?;
    if !state.gradient.iter().all(|v| v.is_finite()) || !hessian.iter().all(|v| v.is_finite()) {
        return None;
    }
    let rows = crate::active_set::binding_constraint_rows(beta, &state.gradient, inequalities)?;
    let curvature = objective_curvature_for_direction(hessian, correction).ok()?;
    let direction = if rows.nrows() > 0 {
        active_face_newton_direction(&curvature, &state.gradient, &rows)?
    } else {
        unconstrained_newton_direction(&curvature, &state.gradient)?
    };
    // `direction` is `−H⁻¹g` (on the face), so `gᵀH⁻¹g = −gᵀd`.
    let decrement_sq = -state.gradient.dot(&direction);
    (decrement_sq.is_finite() && decrement_sq >= 0.0).then_some(decrement_sq)
}

/// Where a P-IRLS trial point left the link's feasibility set: the typed
/// fields of the [`EstimationError::InverseLinkDomainViolation`] that rejected it.
#[derive(Clone, Copy, Debug)]
struct FeasibilityWitness {
    link: &'static str,
    eta: f64,
    lower: f64,
    upper: f64,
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
/// `inequalities` is the system the solve ran under, with lower bounds as unit rows, `correction`
/// the model's [`WorkingModel::objective_hessian_matrix_correction`], and `dev_scale` its
/// [`WorkingModel::penalized_deviance_scale`]. A model with its own
/// [`WorkingModel::exact_unconstrained_decrement_sq`] certifies by that and not here.
pub fn exact_newton_decrement_evidence(
    state: &WorkingState,
    beta: &Array1<f64>,
    inequalities: Option<&gam_problem::LinearInequalityConstraints>,
    correction: Option<&Array2<f64>>,
    dev_scale: f64,
) -> ExactNewtonDecrementEvidence {
    let decrement_sq = match inequalities {
        Some(inequalities) => {
            exact_newton_decrement_sq_on_face(state, correction, beta, inequalities)
        }
        None => exact_newton_decrement_sq(state, correction),
    };
    ExactNewtonDecrementEvidence {
        decrement_sq,
        threshold: exact_newton_decrement_threshold(state, dev_scale),
    }
}

/// Whether `beta` meets every inequality to the active-set solver's tolerance. A polishing step off
/// the constraints says nothing about where it lands (#2705).
pub(crate) fn iterate_is_primal_feasible(
    options: &WorkingModelPirlsOptions,
    beta: &Array1<f64>,
) -> bool {
    let primal_feasibility = match options.linear_constraints.as_ref() {
        Some(lin) => Some(crate::active_set::constraint_primal_feasibility(beta, lin)),
        None => options.coefficient_lower_bounds.as_ref().and_then(|lb| {
            linear_constraints_from_lower_bounds(lb)
                .map(|lin| crate::active_set::constraint_primal_feasibility(beta, &lin))
        }),
    };
    primal_feasibility
        .is_none_or(|value| value <= crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL)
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

/// Minimize the penalized objective from `beta`. `iteration_callback` hears of each accepted step.
pub fn runworking_model_pirls<M>(
    model: &mut M,
    mut beta: Coefficients,
    options: &WorkingModelPirlsOptions,
    mut iteration_callback: Option<&mut dyn FnMut(&WorkingModelIterationInfo)>,
) -> Result<WorkingModelPirlsResult, EstimationError>
where
    M: WorkingModel + ?Sized,
{
    fn reuse_regularized_hessian_buffer(
        existing: Option<SymmetricMatrix>,
        source: &SymmetricMatrix,
    ) -> SymmetricMatrix {
        match (existing, source.as_dense()) {
            (Some(SymmetricMatrix::Dense(mut buf)), Some(src))
                if buf.nrows() == src.nrows() && buf.ncols() == src.ncols() =>
            {
                buf.assign(src);
                SymmetricMatrix::Dense(buf)
            }
            _ => source.clone(),
        }
    }

    fn is_lm_retriable_candidate_error(err: &EstimationError) -> bool {
        match err {
            EstimationError::LinearSystemSolveFailed(_)
            | EstimationError::HessianNotPositiveDefinite { .. } => true,
            // A trial outside the link's domain is infeasible: it is damped, and neither projected
            // nor the end of the fit.
            EstimationError::InverseLinkDomainViolation { .. }
            | EstimationError::PirlsRowGeometryUnrepresentable { .. } => true,
            EstimationError::InvalidInput(message) => {
                let message = message.to_ascii_lowercase();
                message.contains("nan")
                    || message.contains("non-finite")
                    || message.contains("infinite")
                    || message.contains("overflow")
                    || message.contains("exceeds f64 range")
            }
            // A trial at which the likelihood does not exist, such as a cumulative hazard that
            // falls. More damping leads back.
            EstimationError::ParameterConstraintViolation(_) => true,
            _ => false,
        }
    }
    // The shared loop guard decides when to give up, so that no branch here has a rule of its own
    // (#874, #968).
    fn lm_can_retry(loop_lambda: f64) -> bool {
        crate::loop_guard::madsen_can_retry(loop_lambda)
    }
    /// Where the trial left the link's domain, or `None` for any other failure.
    fn feasibility_witness(err: &EstimationError) -> Option<FeasibilityWitness> {
        match *err {
            EstimationError::InverseLinkDomainViolation {
                link,
                eta,
                lower,
                upper,
            } => Some(FeasibilityWitness {
                link,
                eta,
                lower,
                upper,
            }),
            _ => None,
        }
    }
    /// The maximum is on the edge of the link's domain: the last step toward it left the domain,
    /// and the gradient did not vanish.
    fn boundary_optimum_error(
        witness: FeasibilityWitness,
        iteration: usize,
        gradient_norm: f64,
    ) -> EstimationError {
        EstimationError::LinkFeasibilityBoundaryOptimum {
            link: witness.link,
            eta: witness.eta,
            lower: witness.lower,
            upper: witness.upper,
            iterations: iteration,
            gradient_norm,
        }
    }
    fn lm_nonconvergence_error(
        options: &WorkingModelPirlsOptions,
        iteration: usize,
        last_change: f64,
    ) -> EstimationError {
        EstimationError::PirlsDidNotConverge {
            iterations: iteration,
            budget: options.max_iterations,
            stop: "the Levenberg-Marquardt damping reached its bound without an acceptable step"
                .to_string(),
            last_change,
        }
    }

    if let Some(lb) = options.coefficient_lower_bounds.as_ref() {
        project_coefficients_to_lower_bounds(&mut beta.0, lb);
    }
    // Every step ends at a feasible point, so all iterates are feasible once the start is.
    if let Some(constraints) = options.linear_constraints.as_ref() {
        beta = Coefficients::new(crate::active_set::nearest_feasible_point(
            beta.as_ref(),
            constraints,
        )?);
    }
    let mut lastgradient_norm = f64::INFINITY;
    let mut last_deviance_change = f64::INFINITY;
    let mut last_step_size = 0.0;
    let mut last_step_halving = 0usize;
    // The gain ratio of the last accepted step, for `final_accept_rho`.
    let mut last_iter_accept_rho: Option<f64> = None;
    let mut max_abs_eta = 0.0;
    let mut status = PirlsStatus::MaxIterationsReached;
    let mut iterations = 0usize;
    // Two iterations in a row have to meet the soft rule before the loop ends by it: one can meet
    // it by chance.
    let mut plateau_streak = FlatStreak::new(2);
    let polish_inequalities = polish_inequality_system(options);
    let has_explicit_constraints = polish_inequalities.is_some();
    let mut min_penalized_deviance = f64::INFINITY;
    let mut final_state: Option<WorkingState> = None;
    let mut final_state_cache_key: Option<PirlsAcceptedStateCacheKey> = None;
    // Initial gradient norm captured at iter 1 so the post-loop
    // `[PIRLS solve-end]` summary can report the geometric reduction
    // factor `(g_end / g_start)^(1/iters)` — the per-iter convergence
    // rate. r ≪ 0.5 means the inner Newton is converging fast; r > 0.7
    // means it's struggling. Bench runner aggregates this across
    // accepted PIRLS solves to give a per-fit diagnostic.
    let mut initial_gradient_norm: Option<f64> = None;
    let inner_solve_start = std::time::Instant::now();
    let mut newton_direction = Array1::<f64>::zeros(beta.len());
    let mut linear_active_hint: Option<Vec<usize>> =
        options.linear_constraints.as_ref().map(|_| Vec::new());
    let mut bound_active_hint: Option<Vec<usize>> = options
        .coefficient_lower_bounds
        .as_ref()
        .map(|_| Vec::new());
    // The decrement's own factorization is paid once for each plateau.
    let mut exact_decrement_checked_at_plateau = false;
    // Reused across LM attempts and PIRLS iterations. On acceptance we swap
    // the old beta allocation back into this buffer, so the hot path keeps
    // one O(p) candidate allocation for the whole solve.
    let mut candidate_buf: Array1<f64> = Array1::zeros(beta.len());
    let kkt_tolerance = options.convergence_tolerance;
    // Reused by every iteration.
    let mut regularized_buf: Option<SymmetricMatrix> = None;

    // The objective whose reductions are compared, `½(k·deviance + penalty)`. The gradient and the
    // Hessian come from weights scaled by the dispersion's factor `k`, so the value has to be as
    // well, or a heavily penalized gamma smooth stands still (#2128).
    let penalizedobjective = |state: &WorkingState, dev_scale: f64| {
        penalized_objective_value(state, dev_scale, options.firth_bias_reduction)
    };

    // Every solve tries the undamped Newton step first and damps only when a step is rejected.
    // The damping an earlier solve ended on says nothing about this one: at an optimum a trial
    // is rejected on rounding alone, and a damping raised by many such solves in a row holds
    // the next one where it starts.
    let mut lambda = MADSEN_DAMPING_FLOOR;
    let lm_max_attempts = options.max_step_halving.max(1);
    // The residual `‖g‖ / (‖score‖ + ‖S·β‖)` and the decrement have no units: the verdict is the
    // same at every n and in every unit of the response.

    // Every iterate uses the model's own curvature: observed information where the model has it,
    // else Fisher's. The Newton system depends on β alone and not on which solve failed before
    // (#3962). Away from the mode observed information may be indefinite. A dense solve then steps
    // on `descent_curvature`, whose eigenvalues are floored, and a sparse one is damped until it
    // factors. The gain ratio always compares with the Hessian itself.
    //
    // At the mode the Hessian has to be observed information and positive definite. Laplace's
    // approximation is about the actual Hessian there, and Fisher's would make another criterion of
    // it. The export below certifies that and refuses a saddle.
    'pirls_loop: for iter in 1..=options.max_iterations {
        iterations = iter;
        // The damping is gone at convergence: the fixed point is that of exact Newton steps
        // (`ApproxKind: TemporarySolverDamping`).
        let iter_start = std::time::Instant::now();
        // Before the work, so that the log of a killed process shows the iteration it was in.
        log::trace!(
            "[PIRLS] start iter {:>3} | lm_lambda {:.2e} | last_halving {} | last_dev_change {:.3e}",
            iter,
            lambda,
            last_step_halving,
            last_deviance_change
        );
        let preferred_curvature = if model.supports_observed_information_curvature() {
            HessianCurvatureKind::Observed
        } else {
            HessianCurvatureKind::Fisher
        };
        // Where a trial of this iteration left the link's domain. An earlier iteration's says
        // nothing about where the last iterate is.
        let mut feasibility_witness_this_iter: Option<FeasibilityWitness> = None;
        let curvature_start = std::time::Instant::now();
        // An accepted candidate is the next iterate, already evaluated, and the model's buffers are
        // at it. It is used again where the coefficients agree bit by bit and the kind of curvature
        // and Jeffreys' term are the same.
        let requested_cache_key =
            PirlsAcceptedStateCacheKey::requested(&beta, preferred_curvature, options);
        let cached_state_matches = iter > 1
            && final_state.is_some()
            && final_state_cache_key.as_ref() == Some(&requested_cache_key);
        let state = if cached_state_matches {
            final_state
                .take()
                .expect("cached_state_matches implies final_state.is_some()")
        } else {
            model.update_with_curvature(&beta, preferred_curvature)?
        };
        let mut curvature_total = curvature_start.elapsed();
        log::debug!(
            "[STAGE] PIRLS update_with_curvature iter={} curvature={:?} elapsed={:.3}s source={}",
            iter,
            state.hessian_curvature,
            curvature_total.as_secs_f64(),
            if cached_state_matches {
                "reused_prev_accept"
            } else {
                "rebuilt"
            },
        );
        // Per-iter LM-loop accumulators. Surface where the inner Newton
        // spends time when the LM has to halve repeatedly: solve-direction
        // work (assemble + factorize + back-solve), candidate evaluation
        // (model.evaluate_candidate — for FLEX margslope this is the per-row
        // sextic-kernel intercept root-find, the dominant cost at large-scale
        // shape per memory/scaling_law_margslope_inner_pirls.md), and the
        // predicted-reduction quadratic form. The breakdown emits at
        // iter-end alongside the existing [PIRLS iter-end] line, giving a
        // structured signal we can aggregate across the run to identify
        // which sub-phase to optimize next.
        let mut lm_solve_total = std::time::Duration::ZERO;
        let mut lm_candidate_total = std::time::Duration::ZERO;
        let mut lm_predred_total = std::time::Duration::ZERO;
        let mut lm_attempts_done = 0usize;
        // The dispersion's factor `k` in the working weight. Read after the update above, which
        // fixes a gamma shape for the whole solve.
        let penalized_dev_scale = model.penalized_deviance_scale()?;
        let current_penalized = penalizedobjective(&state, penalized_dev_scale);
        if current_penalized.is_finite() && current_penalized < min_penalized_deviance {
            min_penalized_deviance = current_penalized;
        }

        // Capture the initial gradient norm at iter 1 (the first iter
        // where `state.gradient` has been computed by `update_with_curvature`).
        // Used by the [PIRLS solve-end] summary log's convergence-rate report.
        if initial_gradient_norm.is_none() {
            let g0_sq: f64 = state
                .gradient
                .iter()
                .map(|g| if g.is_finite() { g * g } else { 0.0 })
                .sum();
            let g0 = g0_sq.sqrt();
            if g0.is_finite() && g0 > 0.0 {
                initial_gradient_norm = Some(g0);
            }
        }

        // The evaluation overflowed. No step recovers from here and nothing certifies this state,
        // so it is named (#3525).
        let current_grad_finite = state.gradient.iter().all(|g| g.is_finite());
        if !current_grad_finite {
            lastgradient_norm = f64::INFINITY;
            max_abs_eta = inf_norm(state.eta.iter().copied());
            final_state = Some(state);
            status = PirlsStatus::Unstable;
            break 'pirls_loop;
        }

        // --- Levenberg-Marquardt Step ---

        let mut loop_lambda = lambda;
        // Counts every pass, also those that end before a step is judged, so the loop below is
        // bounded whichever branch it takes (#968).
        let mut lm_bound = IterationBound::new(lm_max_attempts);
        // The damping this iteration starts from, for the `[PIRLS lm-trajectory]` log at its end.
        let lm_start_lambda = lambda;
        // The gain ratio of this iteration's accepted step.
        let lm_accept_rho: Option<f64>;
        // After each rejection the damping grows by 2, 4, 8, … (Madsen, Nielsen and Tingleff, eq.
        // 3.16). The guard owns the schedule, so that no branch can skip a step of it (#968).
        let mut madsen_escalator = RejectEscalator::new();

        // Copy the hessian into the reusable buffer (avoids allocation after first iteration).
        let mut regularized =
            reuse_regularized_hessian_buffer(regularized_buf.take(), &state.hessian);
        let mut applied_lambda = 0.0_f64;
        // The damping is scaled by the Hessian's diagonal, raised to its rounding band
        // (`compute_lm_d2`), so that columns of different scales are damped alike. The Hessian is
        // fixed within an iteration, and so is this.
        let lm_d2 = compute_lm_d2(&state.hessian);
        loop {
            lm_bound.tick();
            lm_attempts_done += 1;
            let attempt_solve_start = std::time::Instant::now();

            // 1. Solve (H + λD²)δ = -g
            // The diagonal moves by the change in λ alone, scaled per coordinate, so the
            // damping does not depend on the columns' scales.
            add_scaled_diagonal(&mut regularized, loop_lambda - applied_lambda, &lm_d2)?;
            applied_lambda = loop_lambda;

            let has_constraints =
                options.linear_constraints.is_some() || options.coefficient_lower_bounds.is_some();
            let direction = match if let Some(sparse_reg) = regularized.as_sparse() {
                if has_constraints {
                    Err(EstimationError::InvalidInput(
                        "sparse-native PIRLS does not support constrained solves".to_string(),
                    ))
                } else {
                    match factorize_sparse_spd(sparse_reg) {
                        // More damping makes an indefinite curvature factor. Every
                        // other refusal is about the pattern or the input.
                        Err(error @ LinalgError::HessianNotPositiveDefinite { .. }) => {
                            Err(error.into())
                        }
                        factor => {
                            newton_direction = -solve_sparse_spd(&factor?, &state.gradient)?;
                            Ok(())
                        }
                    }
                }
            } else {
                // Dense path: extract the concrete Array2 once — the compiler
                // ensures we never pass an unresolved SymmetricMatrix downstream.
                let dense_reg = regularized.as_dense().ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "PIRLS Newton step requires a dense Hessian but got a non-dense variant"
                            .to_string(),
                    )
                })?;
                // The curvature kept outside the stored Hessian belongs to the constrained solves
                // as well (#2273).
                let dense_reg = objective_curvature_for_direction(
                    dense_reg,
                    model.objective_hessian_matrix_correction(),
                )?;
                let dense_reg = dense_reg.as_ref();
                if let Some(lin) = options.linear_constraints.as_ref() {
                    solve_newton_directionwith_linear_constraints(
                        dense_reg,
                        &state.gradient,
                        beta.as_ref(),
                        lin,
                        &mut newton_direction,
                        linear_active_hint.as_mut(),
                    )
                } else if let Some(lb) = options.coefficient_lower_bounds.as_ref() {
                    solve_newton_directionwith_lower_bounds(
                        dense_reg,
                        &state.gradient,
                        beta.as_ref(),
                        lb,
                        &mut newton_direction,
                        bound_active_hint.as_mut(),
                    )
                } else {
                    model.solve_unconstrained_direction(
                        &beta,
                        &state,
                        loop_lambda,
                        &lm_d2,
                        dense_reg,
                        &mut newton_direction,
                    )
                }
            } {
                Ok(()) => &newton_direction,
                Err(error) => {
                    // More damping conditions the system better and shortens the step. A solve
                    // that fails at the largest damping has no step to offer, and the fit ends
                    // with its reason.
                    if lm_can_retry(loop_lambda) {
                        lm_solve_total += attempt_solve_start.elapsed();
                        madsen_escalator.escalate(&mut loop_lambda);
                        continue;
                    }
                    return Err(error);
                }
            };
            lm_solve_total += attempt_solve_start.elapsed();
            if !array_is_finite(direction) {
                if lm_can_retry(loop_lambda) {
                    madsen_escalator.escalate(&mut loop_lambda);
                    continue;
                }
                let detail = if has_constraints {
                    "constrained PIRLS produced non-finite step direction"
                } else {
                    "PIRLS produced non-finite step direction"
                };
                crate::bail_invalid_estim!(
                    "{detail} at iteration {iter} with damping λ={loop_lambda:.3e}"
                );
            }

            // 2. The predicted reduction `−(gᵀδ + ½δᵀHδ)`, with the Hessian itself: the damping is
            // no part of the objective. `regularized` holds `H + λD²`, so
            // `δᵀHδ = δᵀ(H + λD²)δ − λ·Σᵢ D²ᵢδᵢ²` (#295). The model adds the curvature it keeps
            // outside the state, Jeffreys' `−HΦ`.
            let predred_start = std::time::Instant::now();
            let lin = state.gradient.dot(direction);
            // `step_rayleigh_curvature` is `δᵀHδ / δᵀD²δ`, by which a rejected step's new radius
            // becomes a damping (`RejectEscalator::escalate_from_rejected_trial`).
            let (predicted_reduction, step_rayleigh_curvature) = {
                let q_term = regularized.dot(direction);
                // Σᵢ D²[i]·δᵢ²  (D²-weighted squared norm of the step)
                let d2_weighted_sq: f64 = direction
                    .iter()
                    .zip(lm_d2.iter())
                    .map(|(di, d2i)| d2i * di * di)
                    .sum();
                let model_curvature_correction =
                    model.objective_hessian_quadratic_correction(direction)?;
                let bare_quadratic = direction.dot(&q_term) - loop_lambda * d2_weighted_sq
                    + model_curvature_correction;
                (
                    -(lin + 0.5 * bare_quadratic),
                    bare_quadratic / d2_weighted_sq,
                )
            };
            lm_predred_total += predred_start.elapsed();

            // 3. Compute Actual Reduction
            // Reuse the hoisted candidate buffer: fill via assign + in-place add
            // rather than allocating a fresh Array1 per LM attempt.
            if candidate_buf.len() != beta.len() {
                candidate_buf = Array1::zeros(beta.len());
            }
            candidate_buf.assign(beta.as_ref());
            candidate_buf += direction;
            if options.linear_constraints.is_none()
                && let Some(lb) = options.coefficient_lower_bounds.as_ref()
            {
                project_coefficients_to_lower_bounds(&mut candidate_buf, lb);
            }
            let candidate_beta = Coefficients::new(std::mem::take(&mut candidate_buf));
            // A predicted reduction inside the objective's rounding is as good as none, and so is
            // the actual one: such a step is neutral, `ρ = 1`, and not judged by the sign of noise.
            // The band scales with the units of `y` as the reductions do (#1127, #2469), and is
            // zero for an objective of zero.
            let noise_floor = penalized_objective_rounding_band(&state, penalized_dev_scale);
            let candidate_eval_start = std::time::Instant::now();
            let candidate = model.evaluate_candidate(&candidate_beta, state.hessian_curvature);
            lm_candidate_total += candidate_eval_start.elapsed();
            let evaluated = candidate.and_then(|candidate| {
                let candidate_penalized = candidate
                    .penalized_objective(options.firth_bias_reduction, penalized_dev_scale);
                let actual_reduction = current_penalized - candidate_penalized;
                let rho = if predicted_reduction > noise_floor {
                    actual_reduction / predicted_reduction
                } else if actual_reduction >= -noise_floor {
                    1.0
                } else {
                    -1.0
                };
                // A trial is rejected for arithmetic that is not finite, never for the size of its
                // predictor.
                if !(rho > 0.0
                    && candidate_penalized.is_finite()
                    && candidate.arithmetic_finite())
                {
                    return Ok((actual_reduction, rho, None));
                }
                let accepted_state = match candidate {
                    CandidateEvaluation::Full(state) => state,
                    CandidateEvaluation::Rows(..) => {
                        let assembly_start = std::time::Instant::now();
                        let assembled =
                            model.complete_candidate(&candidate_beta, state.hessian_curvature)?;
                        curvature_total += assembly_start.elapsed();
                        assembled
                    }
                };
                min_penalized_deviance = min_penalized_deviance.min(candidate_penalized);
                Ok((actual_reduction, rho, Some(accepted_state)))
            });
            match evaluated {
                Ok((actual_reduction, rho, accepted)) => {
                    if let Some(accepted_state) = accepted {
                        if rho > 100.0 && actual_reduction > noise_floor {
                            log::debug!(
                                "[PIRLS gain-ratio audit] rho={:.6e} actual_reduction={:.6e} predicted_reduction={:.6e} linear_model_term={:.6e} direction_norm={:.6e} data_reduction={:.6e} penalty_reduction={:.6e} current_deviance={:.6e} candidate_deviance={:.6e} current_penalty={:.6e} candidate_penalty={:.6e}",
                                rho,
                                actual_reduction,
                                predicted_reduction,
                                lin,
                                direction.dot(direction).sqrt(),
                                0.5 * penalized_dev_scale
                                    * (state.deviance - accepted_state.deviance),
                                0.5 * (state.penalty_term - accepted_state.penalty_term),
                                state.deviance,
                                accepted_state.deviance,
                                state.penalty_term,
                                accepted_state.penalty_term,
                            );
                        }
                        lm_accept_rho = Some(rho);
                        last_iter_accept_rho = Some(rho);
                        lambda =
                            (loop_lambda * madsen_lm_accept_factor(rho)).max(MADSEN_DAMPING_FLOOR);

                        // The previous coefficients become the next candidate's buffer.
                        let old_beta = std::mem::replace(&mut beta, candidate_beta);
                        candidate_buf = old_beta.into();

                        let candidategrad_norm = constrained_stationarity_norm(
                            &accepted_state.gradient,
                            beta.as_ref(),
                            options.coefficient_lower_bounds.as_ref(),
                            options.linear_constraints.as_ref(),
                        );
                        let deviance_change = actual_reduction;

                        if let Some(observe) = iteration_callback.as_deref_mut() {
                            observe(&WorkingModelIterationInfo {
                                iteration: iter,
                                deviance: accepted_state.deviance,
                                gradient_norm: candidategrad_norm,
                                step_size: 1.0,
                                step_halving: lm_bound.used(), // attempt count
                            });
                        }

                        lastgradient_norm = candidategrad_norm;
                        last_deviance_change = deviance_change;
                        last_step_size = 1.0;
                        last_step_halving = lm_bound.used();
                        max_abs_eta = accepted_state
                            .eta
                            .iter()
                            .copied()
                            .map(f64::abs)
                            .fold(0.0, f64::max);

                        let convergence_grad_norm = candidategrad_norm;

                        final_state_cache_key = Some(PirlsAcceptedStateCacheKey::accepted(
                            &beta,
                            &accepted_state,
                        ));
                        final_state = Some(accepted_state);
                        let final_state_ref = final_state
                            .as_ref()
                            .expect("final_state set immediately above");

                        // Without measurable progress the decrement at the accepted state is
                        // computed, with a factorization of its own. That of the damped step
                        // belongs to the state before it.
                        let numerical_plateau = actual_reduction.abs() <= noise_floor;
                        let should_check_exact_nd =
                            numerical_plateau && !exact_decrement_checked_at_plateau;
                        exact_decrement_checked_at_plateau = numerical_plateau;
                        // Under constraints it is the decrement on the binding face, of the
                        // residual the certificate measures. Without it a constrained plateau had
                        // no exit and ran through its whole budget.
                        let exact_decrement_sq = if should_check_exact_nd
                            && has_explicit_constraints
                        {
                            let curvature_correction =
                                model.objective_hessian_matrix_correction().cloned();
                            exact_face_newton_decrement_sq(
                                final_state_ref,
                                curvature_correction.as_ref(),
                                beta.as_ref(),
                                options,
                            )
                        } else if should_check_exact_nd
                            && !has_explicit_constraints
                        {
                            // At the accepted state. A model that keeps a square root computes the
                            // decrement from it, without the gradient, whose terms cancel.
                            let curvature_correction =
                                model.objective_hessian_matrix_correction().cloned();
                            model
                                .exact_unconstrained_decrement_sq(&beta, final_state_ref)?
                                .or_else(|| {
                                    exact_newton_decrement_sq(
                                        final_state_ref,
                                        curvature_correction.as_ref(),
                                    )
                                })
                        } else {
                            None
                        };
                        let exact_nd_threshold =
                            exact_newton_decrement_threshold(final_state_ref, penalized_dev_scale);
                        let exact_nd_pass = exact_decrement_sq
                            .is_some_and(|decrement_sq| decrement_sq <= exact_nd_threshold);
                        if should_check_exact_nd {
                            log::debug!(
                                "[PIRLS exact-decrement] decrement_sq={:.6e} threshold={:.6e} pass={} gradient_norm={:.6e} relative_gradient={:.6e} natural_scale={:.6e} objective={:.6e} actual_reduction={:.6e} predicted_reduction={:.6e} linear_model_term={:.6e} direction_norm={:.6e} data_reduction={:.6e} penalty_reduction={:.6e}",
                                exact_decrement_sq.unwrap_or(f64::NAN),
                                exact_nd_threshold,
                                exact_nd_pass,
                                convergence_grad_norm,
                                final_state_ref.relative_gradient_norm(convergence_grad_norm),
                                final_state_ref.gradient_natural_scale,
                                final_state_ref.penalized_objective(),
                                actual_reduction,
                                predicted_reduction,
                                lin,
                                direction.dot(direction).sqrt(),
                                0.5 * penalized_dev_scale
                                    * (state.deviance - final_state_ref.deviance),
                                0.5 * (state.penalty_term - final_state_ref.penalty_term),
                            );
                        }

                        // Strict KKT, or the decrement, where the gradient is large by nature and
                        // `H⁻¹g` is not. Feasibility and complementarity are required beside either
                        // and never folded into one maximum with it (#2705,
                        // `constrained_stationarity_norm`).
                        let strict_kkt_pass =
                            final_state_ref.certifies_kkt(convergence_grad_norm, kkt_tolerance);
                        // The decrement vanishes without the gradient where the curvature diverges,
                        // as it does for a mean at the edge of its domain: `1/μ` for a Poisson mean
                        // with the identity link. If a step toward that edge was rejected as
                        // infeasible as well, this is the edge and no mode.
                        if exact_nd_pass
                            && !strict_kkt_pass
                            && let Some(witness) = feasibility_witness_this_iter
                        {
                            return Err(boundary_optimum_error(
                                witness,
                                iter,
                                convergence_grad_norm,
                            ));
                        }
                        if (strict_kkt_pass || exact_nd_pass)
                            && constraint_geometry_is_certified(
                                beta.as_ref(),
                                &final_state_ref.gradient,
                                final_state_ref.gradient_natural_scale,
                                options.linear_constraints.as_ref(),
                            )
                        {
                            // This holds at a saddle too (#3318). Under constraints the
                            // second-order condition is one on the critical cone, which this test
                            // does not describe.
                            if !has_explicit_constraints
                                && let Some((escaped_beta, escaped_state)) =
                                    resolvable_negative_curvature_step(
                                        model,
                                        &beta,
                                        final_state_ref,
                                        penalized_dev_scale,
                                        options.firth_bias_reduction,
                                    )?
                            {
                                final_state_cache_key = Some(
                                    PirlsAcceptedStateCacheKey::accepted(
                                        &escaped_beta,
                                        &escaped_state,
                                    ),
                                );
                                final_state = Some(escaped_state);
                                beta = escaped_beta;
                                exact_decrement_checked_at_plateau = false;
                                continue 'pirls_loop;
                            }
                            status = PirlsStatus::Converged;
                            break 'pirls_loop;
                        }

                        // Below the objective's resolution the gain ratio cannot choose a damping
                        // any more, and going on would accept neutral steps until the budget is
                        // gone (#2616). A decrement that could be computed shows that the Hessian
                        // is there, and the state goes to the undamped refinement below, on its
                        // active face if it has one. That certifies it or leaves this status
                        // standing.
                        if numerical_plateau
                            && exact_decrement_sq.is_some()
                        {
                            log::trace!(
                                "[PIRLS] objective resolution exhausted at iter {iter}; \
                                 handing exact-decrement state to undamped refinement \
                                 (decrement_sq={:.3e}, threshold={exact_nd_threshold:.3e})",
                                exact_decrement_sq.unwrap_or(f64::NAN),
                            );
                            status = PirlsStatus::LmStepSearchExhausted;
                            break 'pirls_loop;
                        }

                        // A plateau is no constrained optimum by itself (#873,
                        // `constraint_kkt_admits_soft_accept`).
                        let soft_accept_kkt_ok = !has_explicit_constraints
                            || constraint_kkt_admits_soft_accept(
                                options,
                                beta.as_ref(),
                                &final_state_ref.gradient,
                                final_state_ref.gradient_natural_scale,
                                kkt_tolerance,
                            );

                        // The rule that would accept this fit at the end of its budget, asked now.
                        // A constrained fit has no exit by a long plateau: a slow walk along a
                        // direction without a minimum looks the same (#2902).
                        let near_stationary_plateau = soft_accept_kkt_ok
                            && pirls_soft_acceptance(
                                final_state_ref,
                                convergence_grad_norm,
                                SoftAcceptProgress::Realized {
                                    dev_change: deviance_change,
                                },
                                options.convergence_tolerance,
                                kkt_tolerance,
                            );
                        if plateau_streak.note(near_stationary_plateau) == LoopVerdict::Plateaued {
                            log::trace!(
                                "[PIRLS] iter {iter} early-exit on soft acceptance: \
                                 near-stationary plateau (‖g‖={convergence_grad_norm:.3e}, \
                                 Δdev={deviance_change:.3e})"
                            );
                            status = PirlsStatus::StalledAtValidMinimum;
                            break 'pirls_loop;
                        }

                        break; // Break inner lambda loop, continue outer pirls loop
                    } else {
                        candidate_buf = candidate_beta.into();
                        // Reject Step
                        let stategrad_norm = constrained_stationarity_norm(
                            &state.gradient,
                            beta.as_ref(),
                            options.coefficient_lower_bounds.as_ref(),
                            options.linear_constraints.as_ref(),
                        );
                        let projected_grad = stategrad_norm;
                        // Every trial was rejected, but the gradient is tiny and the model promises
                        // almost nothing. By the same rule, with the promise in place of the
                        // progress.
                        let lm_rejection_soft = pirls_soft_acceptance(
                            &state,
                            projected_grad,
                            SoftAcceptProgress::Predicted {
                                predicted_reduction,
                                current_penalized,
                            },
                            options.convergence_tolerance,
                            kkt_tolerance,
                        );
                        let near_stationary_pass =
                            state.near_stationary_kkt(projected_grad, kkt_tolerance);

                        if lm_rejection_soft {
                            log::trace!(
                                "[PIRLS] LM-rejection soft acceptance: near-stationary plateau \
                                 (‖g‖={projected_grad:.3e}, \
                                 predicted_reduction={predicted_reduction:.3e})"
                            );
                            lastgradient_norm = stategrad_norm;
                            last_deviance_change = 0.0;
                            last_step_size = 0.0;
                            last_step_halving = lm_bound.used();
                            max_abs_eta = inf_norm(state.eta.iter().copied());
                            // `state` is unused after `break 'pirls_loop` — move it
                            // instead of cloning to avoid an n+p² full-state copy.
                            final_state = Some(state);
                            status = PirlsStatus::StalledAtValidMinimum;
                            break 'pirls_loop;
                        }

                        if lm_bound.exhausted_at(loop_lambda) {
                            lastgradient_norm = stategrad_norm;
                            // A stall counts as a minimum near stationarity only.
                            if near_stationary_pass {
                                status = PirlsStatus::StalledAtValidMinimum;
                            } else {
                                // Which bound was reached; the status does not say.
                                let ceiling = !lm_can_retry(loop_lambda);
                                let attempts_used = lm_bound.count_exhausted();
                                let max_abs_eta_now = state
                                    .eta
                                    .iter()
                                    .copied()
                                    .map(f64::abs)
                                    .fold(0.0_f64, f64::max);
                                let relative_grad = state.relative_gradient_norm(projected_grad);
                                log::trace!(
                                    "[PIRLS] LM step search exhausted at iter={}: \
                                     attempts={}/{} lambda={:.3e} (ceiling={}) \
                                     projected_grad={:.3e} (relative={:.3e}) \
                                     current_pen={:.6e} predicted_reduction={:.3e} \
                                     max|eta|={:.1} attempts_exhausted={}",
                                    iter,
                                    lm_bound.used(),
                                    lm_bound.max(),
                                    loop_lambda,
                                    ceiling,
                                    projected_grad,
                                    relative_grad,
                                    current_penalized,
                                    predicted_reduction,
                                    max_abs_eta_now,
                                    attempts_used,
                                );
                                status = PirlsStatus::LmStepSearchExhausted;
                            }
                            final_state = Some(state);
                            break 'pirls_loop;
                        }
                        madsen_escalator.escalate_from_rejected_trial(
                            &mut loop_lambda,
                            lin,
                            actual_reduction,
                            step_rayleigh_curvature,
                        );
                    }
                }
                Err(err) => {
                    candidate_buf = candidate_beta.into();
                    let witness = feasibility_witness(&err);
                    if witness.is_some() {
                        feasibility_witness_this_iter = witness;
                    }
                    if !is_lm_retriable_candidate_error(&err) {
                        return Err(err);
                    }
                    if lm_bound.exhausted_at(loop_lambda) {
                        if let Some(witness) = witness {
                            return Err(boundary_optimum_error(
                                witness,
                                iter,
                                constrained_stationarity_norm(
                                    &state.gradient,
                                    beta.as_ref(),
                                    options.coefficient_lower_bounds.as_ref(),
                                    options.linear_constraints.as_ref(),
                                ),
                            ));
                        }
                        return Err(lm_nonconvergence_error(
                            options,
                            iter,
                            constrained_stationarity_norm(
                                &state.gradient,
                                beta.as_ref(),
                                options.coefficient_lower_bounds.as_ref(),
                                options.linear_constraints.as_ref(),
                            ),
                        ));
                    }
                    // A numerical failure: more damping.
                    madsen_escalator.escalate(&mut loop_lambda);
                }
            }
        } // end loop (lambda search)
        regularized_buf = Some(regularized);
        // Per-iter wall-clock log: lets us see in CI logs how each
        // inner-Newton iter spent its time. Includes the final LM
        // damping (lambda) so we can see when the LM step search has
        // re-stabilized vs is still struggling. Foundation for the
        // adaptive-convergence work (task #3) — the path #3 schedule
        // is currently hardcoded; once we have per-iter timing we can
        // exit early when the iteration is cheap (small change) AND
        // the residual is small.
        let iter_elapsed = iter_start.elapsed();
        log::debug!(
            "[PIRLS iter-end] iter={:>3} elapsed={:.4}s lm_lambda={:.2e} g_norm={:.3e} last_dev_change={:.3e} last_halving={}",
            iter,
            iter_elapsed.as_secs_f64(),
            lambda,
            lastgradient_norm,
            last_deviance_change,
            last_step_halving,
        );
        // Per-iter LM-loop breakdown: tells us where the inner Newton
        // spent time. Sum of (curvature + solve + predred + candidate) is
        // a lower bound on iter_elapsed; the residual is everything else
        // (bookkeeping, soft-acceptance checks, KKT certification, etc).
        // For FLEX margslope at large-scale shape we expect candidate to
        // dominate (per-row sextic-kernel intercept root-find, see
        // memory/scaling_law_margslope_inner_pirls.md). For dense
        // standard-GAM with no per-row Newton inner, solve typically
        // dominates because of the O(p³) Cholesky in the LM solve.
        // Knowing which path is hot tells us where the next principled
        // optimization should land.
        if log::log_enabled!(log::Level::Debug) {
            let timed_total =
                curvature_total + lm_solve_total + lm_predred_total + lm_candidate_total;
            let other_total = iter_elapsed.saturating_sub(timed_total);
            log::debug!(
                "[PIRLS iter-breakdown] iter={:>3} attempts={} curvature={:.3}s solve={:.3}s predred={:.3}s candidate={:.3}s other={:.3}s",
                iter,
                lm_attempts_done,
                curvature_total.as_secs_f64(),
                lm_solve_total.as_secs_f64(),
                lm_predred_total.as_secs_f64(),
                lm_candidate_total.as_secs_f64(),
                other_total.as_secs_f64(),
            );
        }
        // One line per iteration on how the damping moved:
        //
        //   start_lambda  : at the start of the iteration, after the adaptive clamp
        //   final_lambda  : for the next iteration, after an accepted step's shrink or
        //                   expansion, or the last one tried if every step was rejected
        //   ratio         : log10 of final/start; below 0 for healthy Newton steps
        //   accept_rho    : gain ratio of the accepted step. Near 1 the quadratic model
        //                   was faithful, below 0.5 it overstated the reduction. NaN if
        //                   every step was rejected.
        if log::log_enabled!(log::Level::Debug) {
            let lambda_ratio_log10 = if lm_start_lambda > 0.0 && lambda > 0.0 {
                (lambda / lm_start_lambda).log10()
            } else {
                f64::NAN
            };
            log::debug!(
                "[PIRLS lm-trajectory] iter={:>3} start_lambda={:.3e} final_lambda={:.3e} \
                 log10_ratio={:.3} accept_rho={:.3} attempts={}",
                iter,
                lm_start_lambda,
                lambda,
                lambda_ratio_log10,
                lm_accept_rho.unwrap_or(f64::NAN),
                lm_attempts_done,
            );
        }

        // No exit depends on the clock: a verdict that does changes with the load of the machine,
        // and with it β and the outer search's path (gam#979). Convergence is certified only by the
        // tests above.
    }

    // Solve-end summary: one line per accepted (or rescued) PIRLS solve
    // capturing the per-iter geometric convergence rate and total
    // wall-clock. The bench runner aggregates these across all PIRLS
    // solves in a fit so CI logs end with a per-fit verdict on inner-
    // Newton convergence health: rate < 0.5 = healthy Newton; rate ≥ 0.7
    // = struggling (likely stuck near singular geometry or a
    // flat-warm-start that the predictor failed to refine).
    if log::log_enabled!(log::Level::Debug) {
        let total_iters = iterations.max(1) as f64;
        let convergence_rate = match initial_gradient_norm {
            Some(g0) if g0 > 0.0 && lastgradient_norm.is_finite() => {
                let ratio = lastgradient_norm / g0;
                ratio.powf(1.0 / total_iters)
            }
            _ => f64::NAN,
        };
        log::debug!(
            "[PIRLS solve-end] iters={} elapsed={:.4}s g_norm_initial={:.3e} g_norm_final={:.3e} convergence_rate={:.3e} status={:?}",
            iterations,
            inner_solve_start.elapsed().as_secs_f64(),
            initial_gradient_norm.unwrap_or(f64::NAN),
            lastgradient_norm,
            convergence_rate,
            status,
        );
    }

    let mut state = final_state.ok_or(EstimationError::PirlsDidNotConverge {
        iterations,
        budget: options.max_iterations,
        stop: "no step was accepted".to_string(),
        last_change: lastgradient_norm,
    })?;

    // ── Undamped Newton polish (#1122) ──────────────────────────────────────
    //
    // Both certificates are relative. A Gaussian fit meets them at its first accepted step, which
    // was damped, and is then left with a gradient `λ·D²·β̂` parallel to `β̂`. That is negligible
    // here but not outside: the outer gradient relies on `∇F(β̂) = 0`, and lacks the term
    // `gᵀ·dβ̂/dψ` that a difference of the criterion shows. For a Matérn range the criterion
    // multiplied it by about 259.
    //
    // So a few undamped steps `β̂ ← β̂ − H⁻¹g` follow. The first is exact for a quadratic
    // objective. None can make a fit worse:
    // - it is Newton's step for the residual the certificate measures, on the active face where
    //   there is one (`active_face_newton_direction`);
    // - the Hessian has to be positive definite and the step finite;
    // - the point is kept only for a smaller residual or a decrease beyond rounding. A fit that is
    //   stationary to rounding does not move.
    {
        // `HΦ` is read from the model, which holds the point it evaluated last. After a rejection
        // that is not `beta`, and the step would be Newton's for no point at all (#2273). So the
        // model is evaluated at `beta` first.
        if model.objective_hessian_matrix_correction().is_some() {
            state = model.update_with_curvature(&beta, state.hessian_curvature)?;
        }
        // Newton's steps converge quadratically here. A polish that has not certified after 8 is
        // not converging, and the caller's certificate decides, never this count.
        const MAX_UNDAMPED_POLISH_STEPS: usize = 8;
        for polish_iter in 0..MAX_UNDAMPED_POLISH_STEPS {
            let Some(bare_h) = state.hessian.as_dense() else {
                log::trace!(
                    "[PIRLS] undamped polish step {}: stop, the Hessian is not dense",
                    polish_iter + 1
                );
                break;
            };
            let g_norm_before = constrained_stationarity_norm(
                &state.gradient,
                beta.as_ref(),
                options.coefficient_lower_bounds.as_ref(),
                options.linear_constraints.as_ref(),
            );
            if state.certifies_kkt(g_norm_before, kkt_tolerance) {
                log::trace!(
                    "[PIRLS] undamped polish step {}: stop, strict KKT certified (‖g‖={g_norm_before:.3e})",
                    polish_iter + 1
                );
                break;
            }
            // Only bother when there is a residual worth removing and the
            // gradient/Hessian are finite — skip the work for already-exact fits.
            let bare_finite = state.gradient.iter().all(|v| v.is_finite())
                && bare_h.iter().all(|v| v.is_finite());
            if !(g_norm_before > 0.0 && bare_finite) {
                log::trace!(
                    "[PIRLS] undamped polish step {}: stop, residual {g_norm_before:.3e} is zero or \
                     the gradient/Hessian is not finite",
                    polish_iter + 1
                );
                break;
            }
            // `state.hessian` carries no damping, but it lacks `HΦ`, without which the step is
            // Newton's for another objective (#2273).
            let curvature = objective_curvature_for_direction(
                bare_h,
                model.objective_hessian_matrix_correction(),
            )?
            .into_owned();
            // The active set is a property of THIS iterate — a committed
            // polish step can change it — so it is re-read on every pass.
            let active_rows = polish_inequalities
                .as_deref()
                .and_then(|lin| {
                    crate::active_set::binding_constraint_rows(
                        beta.as_ref(),
                        &state.gradient,
                        lin,
                    )
                })
                .filter(|rows| rows.nrows() > 0);
            let active_row_count = active_rows.as_ref().map_or(0, |rows| rows.nrows());
            let Some(direction) = (match active_rows.as_ref() {
                Some(rows) => active_face_newton_direction(&curvature, &state.gradient, rows),
                None => unconstrained_newton_direction(&curvature, &state.gradient),
            }) else {
                log::trace!(
                    "[PIRLS] undamped polish step {}: stop, no Newton direction on a face with \
                     {active_row_count} binding row(s) (reduced curvature did not factorize)",
                    polish_iter + 1
                );
                break;
            };
            let step_finite = direction.iter().all(|v| v.is_finite());
            // Guard against a runaway step: an exact Newton refinement of a
            // converged iterate is small relative to ‖β̂‖. A large step signals
            // a near-singular bare H (the LM damping was load-bearing).
            let beta_norm_sq = beta.as_ref().dot(beta.as_ref());
            let step_norm_sq = direction.dot(&direction);
            let step_reasonable = step_finite && (step_norm_sq <= 0.25 * beta_norm_sq.max(1.0));
            if !step_reasonable {
                log::trace!(
                    "[PIRLS] undamped polish step {}: stop, step not reasonable \
                     (‖step‖²={step_norm_sq:.3e}, bound {:.3e}, finite={step_finite})",
                    polish_iter + 1,
                    0.25 * beta_norm_sq.max(1.0)
                );
                break;
            }
            let polished: Array1<f64> = beta.as_ref() + &direction;
            if !polished.iter().all(|v| v.is_finite()) {
                log::trace!(
                    "[PIRLS] undamped polish step {}: stop, polished iterate is not finite",
                    polish_iter + 1
                );
                break;
            }
            let polished_beta = Coefficients::new(polished);
            let polished_state =
                match model.update_with_curvature(&polished_beta, state.hessian_curvature) {
                    Ok(polished_state) => polished_state,
                    Err(error) => {
                        log::trace!(
                            "[PIRLS] undamped polish step {}: stop, re-evaluation failed: {error}",
                            polish_iter + 1
                        );
                        break;
                    }
                };
            // The step says nothing about the rows that were inactive. A point outside the
            // constraints is refused and not projected: the projection is no Newton step, and the
            // guard below would judge another point than it measured (#2705).
            if !iterate_is_primal_feasible(options, polished_beta.as_ref()) {
                log::trace!(
                    "[PIRLS] undamped Newton polish step {} would leave the feasible \
                     set; stopping the refinement at the last feasible iterate",
                    polish_iter + 1,
                );
                break;
            }
            let g_norm_after = constrained_stationarity_norm(
                &polished_state.gradient,
                polished_beta.as_ref(),
                options.coefficient_lower_bounds.as_ref(),
                options.linear_constraints.as_ref(),
            );
            // Kept only where the objective did not rise, which excludes an overshoot, and where
            // there is progress: a smaller residual, or a decrease beyond rounding. The second is
            // what a steep penalty allows to be seen, since the residual `XᵀW(η − z) + λSβ` is
            // formed by cancellation there and stays at a floor (#2668).
            let polish_dev_scale = model.penalized_deviance_scale()?;
            let obj_before = penalizedobjective(&state, polish_dev_scale);
            let obj_after = penalizedobjective(&polished_state, polish_dev_scale);
            // "Did not increase" is judged at the resolution of the two
            // evaluations: each carries its own rounding band, so an increase
            // inside their sum is arithmetic, not overshoot (#2469).
            let objective_ok = obj_before.is_finite()
                && obj_after.is_finite()
                && obj_after - obj_before
                    <= penalized_objective_rounding_band(&state, polish_dev_scale)
                        + penalized_objective_rounding_band(&polished_state, polish_dev_scale);
            let resolvable_decrease = obj_before - obj_after
                > penalized_objective_rounding_band(&state, polish_dev_scale);
            let residual_improved = g_norm_after < g_norm_before;
            if !(g_norm_after.is_finite()
                && objective_ok
                && (residual_improved || resolvable_decrease))
            {
                log::trace!(
                    "[PIRLS] undamped polish step {}: stop, no measured progress \
                     (‖g‖ {g_norm_before:.6e} -> {g_norm_after:.6e}, objective {obj_before:.15e} -> \
                     {obj_after:.15e}, Δ={:.3e}, ‖step‖={:.3e}, binding rows {active_row_count})",
                    polish_iter + 1,
                    obj_after - obj_before,
                    step_norm_sq.sqrt()
                );
                break;
            }
            log::trace!(
                "[PIRLS] undamped Newton polish (#1122) step {}: \
                 ‖g‖ {g_norm_before:.3e} → {g_norm_after:.3e}, ΔF={:.3e} \
                 (‖step‖={:.3e}, committed on {})",
                polish_iter + 1,
                obj_after - obj_before,
                step_norm_sq.sqrt(),
                if residual_improved { "residual" } else { "objective decrease" }
            );
            beta = polished_beta;
            state = polished_state;
            lastgradient_norm = g_norm_after;
        }
    }

    // What is certified below is certified by its gradient alone, which a saddle passes (#3318).
    // The loop has ended, so a saddle is handed back at the lower point beside it, and never as
    // converged.
    let mut second_order_admits_certification = true;
    if !status.is_converged() && status != PirlsStatus::Unstable && !has_explicit_constraints {
        let final_dev_scale = model.penalized_deviance_scale()?;
        if let Some((escaped_beta, escaped_state)) = resolvable_negative_curvature_step(
            model,
            &beta,
            &state,
            final_dev_scale,
            options.firth_bias_reduction,
        )? {
            beta = escaped_beta;
            state = escaped_state;
            second_order_admits_certification = false;
        }
    }

    // Post-loop rescue: use the constrained stationarity residual in the
    // current PIRLS basis, not the raw gradient norm.
    let final_projected_grad = constrained_stationarity_norm(
        &state.gradient,
        beta.as_ref(),
        options.coefficient_lower_bounds.as_ref(),
        options.linear_constraints.as_ref(),
    );
    // Every finite state that is not certified yet gets one exact decrement here, whichever way the
    // loop ended. In the loop that is only computed on a plateau, and a stiff system can make
    // measurable progress in every iteration while its decrement is already below rounding; an LM
    // rejection can end the loop before it. The budget must not be part of what convergence means.
    let can_still_certify = second_order_admits_certification
        && !status.is_converged()
        && status != PirlsStatus::Unstable;
    let final_exact_decrement_sq = if can_still_certify {
        let curvature_correction = model.objective_hessian_matrix_correction().cloned();
        if has_explicit_constraints {
            // Recompute on the final binding face, just as the in-loop
            // certificate does. A rejected rounded step can reach this exit
            // without ever entering the accepted-step plateau branch (#2668).
            exact_face_newton_decrement_sq(
                &state,
                curvature_correction.as_ref(),
                beta.as_ref(),
                options,
            )
        } else {
            model
                .exact_unconstrained_decrement_sq(&beta, &state)?
                .or_else(|| exact_newton_decrement_sq(&state, curvature_correction.as_ref()))
        }
    } else {
        None
    };
    let final_decrement_threshold = if final_exact_decrement_sq.is_some() {
        let final_dev_scale = model.penalized_deviance_scale()?;
        exact_newton_decrement_threshold(&state, final_dev_scale)
    } else {
        0.0
    };
    let final_exact_decrement_pass = final_exact_decrement_sq
        .is_some_and(|decrement_sq| decrement_sq <= final_decrement_threshold);
    if final_exact_decrement_sq.is_some() {
        log::debug!(
            "[PIRLS final exact-decrement] decrement_sq={:.6e} threshold={:.6e} pass={} gradient_norm={:.6e} status_before={:?}",
            final_exact_decrement_sq.unwrap_or(f64::NAN),
            final_decrement_threshold,
            final_exact_decrement_pass,
            final_projected_grad,
            status,
        );
    }
    if can_still_certify {
        // Strict KKT certifies however the loop ended, and the soft rule is the loop's own. The
        // constraints' geometry is required beside both; `final_projected_grad` is the gradient's
        // residual alone (#2705).
        let geometry_certified = constraint_geometry_is_certified(
            beta.as_ref(),
            &state.gradient,
            state.gradient_natural_scale,
            polish_inequalities.as_deref(),
        );
        if geometry_certified && state.certifies_kkt(final_projected_grad, kkt_tolerance) {
            log::trace!(
                "[PIRLS] final-state certification: strict KKT \
                 (‖g‖={final_projected_grad:.3e})",
            );
            status = PirlsStatus::Converged;
        } else if geometry_certified && final_exact_decrement_pass {
            log::trace!(
                "[PIRLS] final-state certification: exact decrement \
                 (‖g‖={final_projected_grad:.3e}, decrement_sq={:.3e})",
                final_exact_decrement_sq.unwrap_or(f64::NAN),
            );
            status = PirlsStatus::Converged;
        } else if status.is_failed_max_iterations()
            && pirls_soft_acceptance(
                &state,
                final_projected_grad,
                SoftAcceptProgress::Realized {
                    dev_change: last_deviance_change,
                },
                options.convergence_tolerance,
                kkt_tolerance,
            )
            // A constrained fit also has to meet the outer search's own check (#873).
            && (!has_explicit_constraints
                || constraint_kkt_admits_soft_accept(
                    options,
                    beta.as_ref(),
                    &state.gradient,
                    state.gradient_natural_scale,
                    kkt_tolerance,
                ))
        {
            log::trace!(
                "[PIRLS] post-loop rescue on soft acceptance \
                 (‖g‖={final_projected_grad:.3e}, \
                 Δdev={last_deviance_change:.3e})"
            );
            status = PirlsStatus::StalledAtValidMinimum;
        }
    }

    // A model with a shape predicts that shape (#1786). The start is feasible and every step
    // ends at a feasible point, so a violation here is an error of the solve and is not repaired.
    if let Some(constraints) = options.linear_constraints.as_ref() {
        let violation = crate::active_set::constraint_primal_feasibility(beta.as_ref(), constraints);
        let allowed = crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
        if !(violation <= allowed) {
            return Err(EstimationError::ParameterConstraintViolation(format!(
                "the constrained solve ended {violation:.3e} outside its constraints, where \
                 {allowed:.3e} is rounding (#1786)"
            )));
        }
    }

    // The curvature at the mode, for Laplace's approximation. It needs the actual Hessian, and a
    // mode is a minimum only where that is positive definite. The loop accepts an indefinite one on
    // its way (#3962), so it is certified here:
    // - positive definite within its rounding: `ObservedExact`;
    // - a saddle, or not certified: `InvalidObservedCurvature`, with the witness, and the caller
    //   decides;
    // - a model without observed curvature, because its link is canonical or by design:
    //   `ExpectedInformationSurrogate`.
    let exported_laplace_curvature = if model.supports_observed_information_curvature() {
        // The loop iterates on this curvature, so `state` is its reading at β̂
        // unless the model substituted another kind.
        let reading = if state.hessian_curvature == HessianCurvatureKind::Observed {
            Ok(())
        } else {
            model
                .update_with_curvature(&beta, HessianCurvatureKind::Observed)
                .map(|observed| state = observed)
        };
        let verdict = match reading {
            Ok(()) => certify_definite_at_mode(&state),
            Err(error) => {
                log::debug!("[PIRLS] post-convergence observed Hessian assembly failed: {error}");
                Err((f64::NAN, f64::NAN))
            }
        };
        match verdict {
            Ok(()) => ExportedLaplaceCurvature::ObservedExact,
            // The exported `state` still carries the matrix the label describes:
            // the caller is told that downstream log|H| is not trustworthy.
            Err((min_eigenvalue, pd_tolerance)) => {
                let gradient_norm = constrained_stationarity_norm(
                    &state.gradient,
                    beta.as_ref(),
                    options.coefficient_lower_bounds.as_ref(),
                    options.linear_constraints.as_ref(),
                );
                log::debug!(
                    "[PIRLS] post-convergence observed Hessian is not certified positive \
                     definite: λ_min ≥ {min_eigenvalue:.3e}, pd_tol={pd_tolerance:.3e}, \
                     ‖g‖={gradient_norm:.3e}"
                );
                ExportedLaplaceCurvature::InvalidObservedCurvature {
                    min_eigenvalue,
                    pd_tolerance,
                    gradient_norm,
                }
            }
        }
    } else {
        // Canonical link or surrogate-by-design: Observed = Fisher (canonical)
        // or Fisher used by explicit family choice. Either way, the exported
        // curvature is the Fisher information, labeled honestly.
        ExportedLaplaceCurvature::ExpectedInformationSurrogate
    };

    Ok(WorkingModelPirlsResult {
        constraint_kkt: options
            .linear_constraints
            .as_ref()
            .map(|lin| {
                compute_constraint_kkt_diagnostics(
                    beta.as_ref(),
                    &state.gradient,
                    state.gradient_natural_scale,
                    lin,
                )
            })
            .or_else(|| {
                options.coefficient_lower_bounds.as_ref().and_then(|lb| {
                    linear_constraints_from_lower_bounds(lb).map(|lin| {
                        compute_constraint_kkt_diagnostics(
                            beta.as_ref(),
                            &state.gradient,
                            state.gradient_natural_scale,
                            &lin,
                        )
                    })
                })
            }),
        beta,
        state,
        status,
        iterations,
        lastgradient_norm,
        last_deviance_change,
        last_step_size,
        last_step_halving,
        max_abs_eta,
        min_penalized_deviance,
        final_kkt_tolerance: Some(kkt_tolerance),
        final_accept_rho: last_iter_accept_rho,
        exported_laplace_curvature,
    })
}

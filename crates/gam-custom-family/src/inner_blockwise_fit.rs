//! The blockwise inner-fit driver (`inner_blockwise_fit`) and inner-result
//! assembly, split out of
//! `outer_objective.rs` by concern (#1145). Re-exported via
//! `custom_family` so existing paths stay stable.

use super::*;

mod exact_joint_fit;

use crate::face_model::FaceModel;
use exact_joint_fit::fit_exact_joint;

/// The certified product requested from one coefficient solve.
///
/// A continuation waypoint needs the exact constrained coefficient mode (and
/// its KKT/returned-curvature certificate) to warm-start the next waypoint. It
/// does not need a Laplace scalar. Keeping that distinction typed prevents an
/// interior corrector from paying for determinant artifacts that no caller can
/// consume, without weakening any fact that makes the returned coefficient
/// state a mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum InnerFitProduct {
    LaplaceReady,
    CoefficientMode,
}

impl InnerFitProduct {
    fn requires_laplace_artifacts(self) -> bool {
        self == Self::LaplaceReady
    }
}

pub(crate) struct ExactJointModeCurvatureCertificate {
    pub(crate) workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    pub(crate) minimum_whitened_eigenvalue: f64,
    pub(crate) numerical_floor: f64,
}

impl ExactJointModeCurvatureCertificate {
    pub(crate) fn has_resolvable_negative_curvature(&self) -> bool {
        self.minimum_whitened_eigenvalue < -self.numerical_floor
    }
}

/// The constraint face at an accepted iterate: independent representatives of
/// every row tight there, so two paths to one point record one face.
fn canonical_accepted_active_rows(
    constraints: &ConstraintSet,
    accepted_beta: &Array1<f64>,
) -> Result<Vec<usize>, CustomFamilyError> {
    let face = gam_solve::active_set::ConstraintSetReducedFace::reduced_face(
        constraints,
        accepted_beta.view(),
        gam_solve::active_set::ACTIVE_SET_WORKING_FACE_TOL,
    )
    .map_err(|error| {
        CustomFamilyError::trial_point(format!(
            "accepted constrained-Newton canonical face reduction failed: {error}"
        ))
    })?;
    Ok(face
        .representatives
        .into_iter()
        .map(|row| row.index())
        .collect())
}

#[cfg(test)]
mod accepted_face_tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_degenerate_vertex_has_one_canonical_face() {
        let constraints = ConstraintSet::Dense(
            LinearInequalityConstraints::new(
                array![[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                Array1::zeros(4),
            )
            .expect("degenerate vertex"),
        );
        let face = canonical_accepted_active_rows(&constraints, &Array1::zeros(2))
            .expect("canonical face");
        assert_eq!(face, vec![0, 2]);
    }
}

pub(crate) fn fused_first_attempt_log_likelihood<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    options: &BlockwiseFitOptions,
    specs: &[ParameterBlockSpec],
    states: &[ParameterBlockState],
    trust_attempt: usize,
    joint_workspace_requested: bool,
) -> Result<Option<(f64, Arc<dyn ExactNewtonJointHessianWorkspace>)>, CustomFamilyError> {
    if trust_attempt == 0 && joint_workspace_requested {
        joint_line_search_log_likelihood_with_workspace(family, options, specs, states)
    } else {
        Ok(None)
    }
}

/// The exact Jeffreys second-order remainder at one coefficient vector.
///
/// Once `H_Φ` is active, omitting this term changes the Hessian of the inner
/// objective. Returned-mode certification therefore requires an exact
/// completion: a fused contracted implementation when the family supplies one,
/// otherwise the mathematically identical pairwise directional assembly. An
/// unavailable completion is a derivative-contract error, never permission to
/// certify a different objective.
fn exact_joint_jeffreys_completion_at<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    z_joint: &Array2<f64>,
    total_p: usize,
    context: &str,
) -> Result<Array2<f64>, CustomFamilyError> {
    let h_information = family
        .joint_jeffreys_information_with_specs(states, specs)?
        .ok_or_else(|| {
            CustomFamilyError::trial_point(format!(
                "{context}: active Jeffreys term has no information matrix"
            ))
        })?;
    if h_information.dim() != (total_p, total_p) {
        return Err(CustomFamilyError::trial_point(format!(
            "{context}: Jeffreys information shape {:?}, expected ({total_p}, {total_p})",
            h_information.dim(),
        )));
    }
    // An inactive plan has a vanishing completion.
    let completion = custom_family_joint_jeffreys_second_order_completion(
        family,
        states,
        specs,
        &h_information,
        z_joint,
    )?
    .unwrap_or_else(|| Array2::zeros((total_p, total_p)));
    if completion.dim() != (total_p, total_p) || completion.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::trial_point(format!(
            "{context}: Jeffreys completion is non-finite or has shape {:?}, expected ({total_p}, {total_p})",
            completion.dim(),
        )));
    }
    Ok(completion)
}

/// Assemble the one authoritative Hessian of the coefficient objective:
///
/// `M_true = H_likelihood + S_lambda + H_Φ + H_completion`.
///
/// `H_Φ` and its completion are an atomic pair. A caller may assemble the
/// unaugmented objective by passing neither, but it may not certify a
/// Jeffreys-augmented objective with only the divided-difference component.
fn assemble_true_joint_objective_hessian(
    mut likelihood_hessian: Array2<f64>,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    hphi: Option<&Array2<f64>>,
    completion: Option<&Array2<f64>>,
    context: &str,
) -> Result<Array2<f64>, CustomFamilyError> {
    let total_p = likelihood_hessian.nrows();
    if likelihood_hessian.ncols() != total_p {
        return Err(CustomFamilyError::trial_point(format!(
            "{context}: likelihood Hessian is not square: {:?}",
            likelihood_hessian.dim(),
        )));
    }
    add_joint_penalty_to_matrix(
        &mut likelihood_hessian,
        ranges,
        s_lambdas,
        joint_bundle,
    );
    match (hphi, completion) {
        (None, None) => {}
        (Some(hphi), Some(completion))
            if hphi.dim() == (total_p, total_p) && completion.dim() == (total_p, total_p) =>
        {
            likelihood_hessian += hphi;
            likelihood_hessian += completion;
        }
        (Some(hphi), Some(completion)) => {
            return Err(CustomFamilyError::trial_point(format!(
                "{context}: Jeffreys curvature shape mismatch: H_phi={:?}, completion={:?}, expected ({total_p}, {total_p})",
                hphi.dim(),
                completion.dim(),
            )));
        }
        _ => {
            return Err(CustomFamilyError::trial_point(format!(
                "{context}: H_phi and its exact second-order completion must be supplied together"
            )));
        }
    }
    symmetrize_dense_in_place(&mut likelihood_hessian);
    if likelihood_hessian.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::trial_point(format!(
            "{context}: exact joint objective Hessian contains a non-finite value"
        )));
    }
    Ok(likelihood_hessian)
}

/// Rebuild the exact penalized coefficient Hessian at the coefficient vector
/// that an inner solve is about to return.
///
/// A first-order/stall exit inside the Newton cycle is only tentative for a
/// nonconvex family: the cycle's spectrum belongs to its head β, while an
/// accepted step changes β before several later exits can fire. This fresh
/// certificate uses the same structural dense materialization required by the
/// Laplace log-determinant, assembles the complete coefficient-objective
/// Hessian `H + S + H_Φ + completion`, and tests its inertia in the penalized
/// joint-diagonal trust metric. Solver stabilization, reflected curvature, trace-only ridge,
/// and component-wise PSD projections are deliberately excluded.
pub(crate) fn exact_joint_mode_curvature_certificate<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    total_p: usize,
    active_constraints: Option<&ActiveLinearConstraintBlock>,
) -> Result<ExactJointModeCurvatureCertificate, CustomFamilyError> {
    let workspace =
        family.exact_newton_joint_hessian_workspace_with_options(states, specs, options)?;
    let source = match workspace.as_ref() {
        Some(workspace) => exact_newton_joint_hessian_source_from_workspace(
            workspace,
            total_p,
            MaterializationIntent::LogdetFactorization,
            "fresh exact joint-mode curvature certificate",
        )?,
        None => None,
    };
    let likelihood_hessian = match source {
        Some(source) => materialize_joint_hessian_source(
            &source,
            total_p,
            "fresh exact joint-mode curvature certificate",
        )?,
        None => exact_newton_joint_hessian_symmetrized(
            family,
            states,
            specs,
            total_p,
            "fresh exact joint-mode curvature certificate",
        )?
        .ok_or_else(|| {
            "fresh exact joint-mode curvature certificate requires a joint Hessian".to_string()
        })?,
    };
    let metric = joint_penalty_preconditioner_diag(
        &likelihood_hessian.diag().to_owned(),
        ranges,
        s_lambdas,
        joint_bundle,
    );
    let mut jeffreys_score: Option<Array1<f64>> = None;
    let jeffreys_curvature = if family.joint_jeffreys_term_required() {
        let z_joint = build_joint_jeffreys_subspace(family, specs, ranges)?.ok_or_else(|| {
            "fresh exact joint-mode curvature certificate: Jeffreys family has no coefficient subspace"
                .to_string()
        })?;
        match custom_family_joint_jeffreys_term_with_score_band(
            family, states, specs, ranges, &z_joint,
        )? {
            Some(term) => {
                let completion = exact_joint_jeffreys_completion_at(
                    family,
                    states,
                    specs,
                    &z_joint,
                    total_p,
                    "fresh exact joint-mode curvature certificate",
                )?;
                jeffreys_score = Some(term.gradient);
                Some((term.curvature, completion))
            }
            None => None,
        }
    } else {
        None
    };
    // Only the multipliers of the tight rows read the gradient.
    let stationarity_rhs = match active_constraints {
        Some(_) => {
            let (_, likelihood_gradient, _, _) = crate::joint_newton::load_joint_gradient_evaluation(
                family,
                specs,
                options,
                states,
                false,
                workspace.clone(),
            )?;
            let beta = flatten_state_betas(states, specs);
            let mut rhs = &likelihood_gradient
                - &crate::covariance::apply_joint_block_penalty(
                    ranges,
                    s_lambdas,
                    &beta,
                    joint_bundle,
                );
            if let Some(score) = jeffreys_score {
                rhs += &score;
            }
            Some(rhs)
        }
        None => None,
    };
    let hessian = assemble_true_joint_objective_hessian(
        likelihood_hessian,
        ranges,
        s_lambdas,
        joint_bundle,
        jeffreys_curvature.as_ref().map(|(hphi, _)| hphi),
        jeffreys_curvature
            .as_ref()
            .map(|(_, completion)| completion),
        "fresh exact joint-mode curvature certificate",
    )?;
    // Constrained modes are certified on the active-face TANGENT null(A_act) —
    // the same geometry the terminal determinant integrates over
    // (`active_face_logdet`). Curvature normal to the face
    // is neither integrated by the Laplace approximation nor differentiated by
    // the constrained outer kernel, so full-space indefiniteness there is not
    // evidence against the mode; conversely a saddle WITHIN the face is
    // exactly the point a first-order KKT certificate cannot see (the #979
    // CTN cycle-97 witness: KKT-certified with tangent min_eig = -7.9, which
    // then killed the downstream SPD determinant). A fully pinned mode has no
    // free directions and is trivially certified.
    //
    // gam#2695 item 4: the face is the tight rows that carry a POSITIVE KKT multiplier, not every
    // tight row. At a KKT point the critical cone is
    //
    //     C = { d : aᵢᵀd = 0 for μᵢ > 0,  aᵢᵀd ≥ 0 for μᵢ = 0 },
    //
    // and second-order sufficiency asks for positive curvature on `C`. Nulling EVERY tight row
    // tests `null(A_tight)`, a strict SUBSET of `C` as soon as one tight row carries a zero
    // multiplier, so a saddle whose descent direction merely leaves that row's half-space passes:
    // the measured #2695 branch B certified with whitened tangent λ_min 4.28e-8 while its full
    // space carried −2.08e-3, became the warm cache, and latched BFGS at a cost 3.6 below the
    // mode every nearby probe returned. Nulling only the positive-multiplier rows tests
    // `null(A_pos)`, a SUPERSET of `C`, so passing it is sufficient for the condition on `C`.
    //
    // It is also NECESSARY wherever at most one tight row carries a zero multiplier: a quadratic
    // form is even, so its sign on a half-space through the origin is its sign on the whole
    // subspace, and `C ∪ (−C)` is then `null(A_pos)` exactly.
    //
    // The widening this narrows is kept whole. A row the QP left out of its recorded active set
    // but which genuinely blocks carries part of `∇E`, so the projection gives it a positive
    // multiplier and it stays nulled; the phantom indefiniteness the widening exists to remove
    // does not return. What is dropped is exactly the rows the projection certifies as carrying
    // none of the gradient.
    let certified_rows = match (active_constraints, stationarity_rhs.as_ref()) {
        (None, _) => None,
        (Some(active), None) => Some(active.a.clone()),
        (Some(active), Some(rhs)) => {
            let face =
                crate::blockwise_solve::positive_multiplier_face(&active.a, &rhs.mapv(|v| -v))
                    .ok_or_else(|| {
                        CustomFamilyError::trial_point(
                            "fresh exact joint-mode curvature certificate: the tight face's KKT \
                             multipliers could not be projected, so which rows block this mode \
                             is unknown (gam#2695)"
                                .to_string(),
                        )
                    })?;
            (!face.is_empty()).then(|| active.a.select(ndarray::Axis(0), &face))
        }
    };
    let (certificate_matrix, certificate_metric) = match certified_rows.as_ref() {
        Some(rows) => match active_constraint_tangent_geometry(rows)? {
            ActiveConstraintTangentGeometry::FullyPinned => {
                return Ok(ExactJointModeCurvatureCertificate {
                    workspace,
                    minimum_whitened_eigenvalue: f64::INFINITY,
                    numerical_floor: 0.0,
                });
            }
            ActiveConstraintTangentGeometry::Tangent(z) => {
                let reduced = z.t().dot(&hessian).dot(&z);
                // Diagonal of Zᵀ·diag(metric)·Z: the exact positive scaling of
                // the whitening metric expressed on the tangent basis.
                let mut reduced_metric = Array1::<f64>::zeros(z.ncols());
                for j in 0..z.ncols() {
                    let mut projected = 0.0;
                    for k in 0..z.nrows() {
                        projected += metric[k] * z[[k, j]] * z[[k, j]];
                    }
                    reduced_metric[j] = projected;
                }
                (reduced, reduced_metric)
            }
        },
        None => (hessian, metric),
    };
    let spectrum = whitened_spectrum::WhitenedHessianSpectrum::decompose(
        &certificate_matrix,
        &Array1::zeros(certificate_matrix.nrows()),
        &certificate_metric,
        KKT_REFUSAL_RANK_TOL,
    )?;
    let minimum_whitened_eigenvalue = spectrum.gamma.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum_whitened_eigenvalue = spectrum
        .gamma
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    log::debug!(
        "[979-MODE-HESSIAN] eig(M_true_tangent_whitened)=[{minimum_whitened_eigenvalue:.6e},{maximum_whitened_eigenvalue:.6e}] numerical_floor={:.6e} tangent_dim={}",
        spectrum.numerical_floor,
        certificate_matrix.nrows(),
    );
    Ok(ExactJointModeCurvatureCertificate {
        workspace,
        minimum_whitened_eigenvalue,
        numerical_floor: spectrum.numerical_floor,
    })
}

/// Seat every constrained block's starting β inside the constraint set THIS
/// evaluation declares, before anything evaluates the family there (#2714).
///
/// A warm seed is the mode another evaluation solved, under that evaluation's
/// constraints. When a family's constraints move with an outer coordinate, the
/// seed can sit outside the moved set. The latent survival chart is the case
/// this was measured on: its derivative guard `X_D β + o_D(θ) ≥ guard` moves
/// with θ, and job 657828 (`8c00ee3bb`) refused every backtracking probe of
/// `latent_loaded_vs_unloaded_fit_selects_its_background_with_rho_2714` at
/// entry, 0.009 s each, with `latent survival exact event requires positive
/// finite baseline hazard derivative, got -0.558`. No inner cycle ran. Those
/// trial points have nonempty feasible sets. They were refused only because the
/// seed came from an earlier probe at another θ. Seeds 1–8 then inherited the
/// same seed and were refused before solver start with the identical value.
///
/// `post_update_block_beta` cannot supply this. A constrained block's hook may
/// not repair (`reject_constrained_post_update_repair`), and the latent families
/// answer with the identity. The constraint is represented analytically, so the
/// repair belongs here, once, against the represented set. The gate is the one
/// the constrained joint-Newton cycle already refuses on
/// (`check_linear_feasibility`). A seed within the solver's own primal-feasibility
/// contract passes through unchanged, so feasible warm starts keep their exact
/// bits. A seed beyond it takes the strictly interior projection that the
/// reduced-face solve uses for an infeasible base. A set with no certified
/// interior point stays a typed trial-point refusal.
fn seat_inner_start_inside_block_constraints<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &mut [ParameterBlockState],
) -> Result<(), CustomFamilyError> {
    for b in 0..specs.len() {
        let Some(constraints) = family.block_linear_constraints(states, b, &specs[b])? else {
            continue;
        };
        let Err(infeasible) =
            crate::blockwise_solve::check_linear_feasibility(&states[b].beta, &constraints)
        else {
            continue;
        };
        let seated = gam_solve::active_set::project_point_strictly_into_feasible_constraint_set(
            &states[b].beta,
            &constraints,
        )
        .map_err(|error| {
            CustomFamilyError::trial_point(format!(
                "inner start of block '{}' lies outside this evaluation's constraints ({infeasible}) \
                 and the constraint set has no certified interior point: {error}",
                specs[b].name
            ))
        })?;
        log::debug!(
            "[PIRLS/inner start] block '{}' seed lies outside this evaluation's constraints \
             ({infeasible}); seated strictly inside them before the first evaluation (#2714)",
            specs[b].name
        );
        states[b].beta.assign(&seated);
        // A later block's constraints may read this block's predictor.
        refresh_single_block_eta(family, specs, states, b)?;
    }
    Ok(())
}

pub(crate) fn inner_blockwise_fit<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    inner_blockwise_fit_for_product(
        family,
        specs,
        block_log_lambdas,
        options,
        warm_start,
        InnerFitProduct::LaplaceReady,
    )
}

/// Correct a coefficient mode without constructing a Laplace product.
///
/// This is deliberately a distinct operation rather than an option bit: the
/// returned state is still required to pass the identical convergence, KKT,
/// active-face, and fresh returned-mode curvature certificates. Only the two
/// determinant artifacts are absent, because a continuation interior consumes
/// only the coefficient state as the next corrector's predictor.
pub(crate) fn inner_blockwise_coefficient_mode<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    inner_blockwise_fit_for_product(
        family,
        specs,
        block_log_lambdas,
        options,
        warm_start,
        InnerFitProduct::CoefficientMode,
    )
}

/// The Newton correction and Deuflhard's simplified correction of a single-block coefficient
/// solve at a predictor (gam#2973).
pub(crate) struct SimplifiedNewtonCorrections {
    /// `‖Δ⁰‖`, the block's Newton correction at the predictor `x⁰`.
    pub(crate) first_correction: f64,
    /// `‖Δ̄¹‖`, the simplified correction at `x¹ = x⁰ + Δ⁰`: the gradient at `x¹`, the
    /// curvature frozen at `x⁰`.
    pub(crate) second_correction: f64,
    /// The length rounding alone can give `Δ⁰` and `Δ̄¹`: that of the solve
    /// ([`FaceModel::step_resolution`])
    /// and that of the iterate the step lands on.
    pub(crate) first_resolution: f64,
    pub(crate) second_resolution: f64,
    /// The block coefficients at `x¹`.
    pub(crate) after_first: Vec<Array1<f64>>,
}

/// The rounding band of a single block's Newton right-hand side `g − S_λβ`, per coefficient
/// (gam#2973): the data gradient's `γ_n·|g_j|` over the `n` rows it sums, plus the penalty
/// product's band ([`exact_joint_fit::penalty_rounding_bands`]).
///
/// `|g_j|` is a lower bound on the absolute sum of the row terms coordinate `j` accumulates, so
/// the band can only be too narrow.
fn block_newton_rhs_rounding_band(
    spec: &ParameterBlockSpec,
    gradient: &Array1<f64>,
    s_lambda: &Array2<f64>,
    beta: &Array1<f64>,
) -> Array1<f64> {
    let data_growth =
        gam_linalg::roundoff::accumulation_growth(spec.solver_design().nrows().max(1));
    let (penalty_bands, _) =
        exact_joint_fit::penalty_rounding_bands(std::slice::from_ref(s_lambda), &[beta], None);
    Array1::from_shape_fn(gradient.len(), |j| {
        data_growth * gradient[j].abs() + penalty_bands[j]
    })
}

/// Whether [`single_block_simplified_newton_corrections`] covers a solve: one block, no joint
/// penalty, no Jeffreys term, and no Hessian-vector workspace.
pub(crate) fn single_block_newton_region_probe_applies<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> bool {
    specs.len() == 1
        && !family.inner_coefficient_hessian_hvp_available(specs)
        && !family.joint_jeffreys_term_required()
        && options
            .joint_penalties
            .as_deref()
            .is_none_or(|bundle| bundle.is_empty())
}

/// The joint solver's model of a single block at `beta`, on the likelihood curvature `hessian`.
fn single_block_model(
    hessian: &SymmetricMatrix,
    s_lambda: &Array2<f64>,
    rhs: Array1<f64>,
    beta: &Array1<f64>,
    constraints: Option<&ConstraintSet>,
) -> Result<FaceModel, CustomFamilyError> {
    exact_newton_hessian_finite_check(hessian, 0)?;
    let likelihood =
        symmetrized_square_matrix(hessian.to_dense(), beta.len(), "single-block Newton model")?;
    let metric = joint_penalty_preconditioner_diag(
        &likelihood.diag().to_owned(),
        &[(0, beta.len())],
        std::slice::from_ref(s_lambda),
        None,
    );
    FaceModel::new(likelihood + s_lambda, rhs, &metric, beta, constraints)
}

/// The Newton-region probe of a single-block coefficient solve at `predictor` (gam#2973).
///
/// `Δ⁰` is the block's Newton step at `x⁰` and `Δ̄¹` is the same step at `x¹ = x⁰ + Δ⁰`
/// with the exact-Newton curvature frozen at `x⁰`, which is Deuflhard's simplified correction.
/// A block that does not publish exact-Newton curvature has no frozen curvature to reuse and is
/// refused.
pub(crate) fn single_block_simplified_newton_corrections<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    predictor: &[Array1<f64>],
) -> Result<SimplifiedNewtonCorrections, CustomFamilyError> {
    if !single_block_newton_region_probe_applies(family, specs, options) {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the Newton-region probe covers a single-block solve with no joint penalty, \
                     Jeffreys term or Hessian-vector workspace (gam#2973)"
                .to_string(),
        });
    }
    let (Some(spec), Some(block_log_lambda), Some(predictor_beta)) =
        (specs.first(), block_log_lambdas.first(), predictor.first())
    else {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: "the Newton-region probe needs one block's spec, smoothing and predictor"
                .to_string(),
        });
    };
    if block_log_lambda.len() != spec.penalties.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "Newton-region probe: log-smoothing length {} does not match penalties {}",
                block_log_lambda.len(),
                spec.penalties.len()
            ),
        });
    }
    // The solver's own curvature: the penalty's structural roots (#2954).
    let s_lambda = crate::blockwise_solve::block_s_lambda(0, spec, block_log_lambda)?;
    let mut states = buildblock_states(family, specs)?;
    if predictor_beta.len() != states[0].beta.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "Newton-region probe: predictor has {} coefficients, the block {}",
                predictor_beta.len(),
                states[0].beta.len()
            ),
        });
    }
    let seated = family.post_update_block_beta(&states, 0, spec, predictor_beta.clone())?;
    states[0].beta.assign(&seated);
    refresh_all_block_etas(family, specs, &mut states)?;
    seat_inner_start_inside_block_constraints(family, specs, &mut states)?;
    let at_predictor = family.evaluate(&states)?;
    let Some(BlockWorkingSet::ExactNewton {
        gradient: predictor_gradient,
        hessian: frozen_hessian,
        ..
    }) = at_predictor.blockworking_sets.first()
    else {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the Newton-region probe needs the block's exact-Newton curvature at the \
                     predictor"
                .to_string(),
        });
    };
    let correct = |gradient: &Array1<f64>,
                   states: &[ParameterBlockState]|
     -> Result<(Array1<f64>, f64, f64), CustomFamilyError> {
        let beta = &states[0].beta;
        let constraints = family.block_linear_constraints(states, 0, spec)?;
        let model = single_block_model(
            frozen_hessian,
            &s_lambda,
            gradient - &s_lambda.dot(beta),
            beta,
            constraints.as_ref(),
        )?;
        let landed = beta + &model.step(beta, constraints.as_ref(), f64::INFINITY)?;
        let resolution = model.step_resolution(&block_newton_rhs_rounding_band(
            spec, gradient, &s_lambda, beta,
        )) + gam_linalg::roundoff::UNIT_ROUNDOFF * landed.dot(&landed).sqrt();
        let next = family.post_update_block_beta(states, 0, spec, landed)?;
        let correction = &next - beta;
        let length = correction.dot(&correction).sqrt();
        Ok((next, length, resolution))
    };
    let (x1, first_correction, first_resolution) = correct(predictor_gradient, &states)?;
    states[0].beta.assign(&x1);
    refresh_all_block_etas(family, specs, &mut states)?;
    let at_first = family.evaluate(&states)?;
    let Some(BlockWorkingSet::ExactNewton {
        gradient: first_gradient,
        ..
    }) = at_first.blockworking_sets.first()
    else {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the Newton-region probe needs the block's exact-Newton gradient after the \
                     first correction"
                .to_string(),
        });
    };
    let (_, second_correction, second_resolution) = correct(first_gradient, &states)?;
    Ok(SimplifiedNewtonCorrections {
        first_correction,
        second_correction,
        first_resolution,
        second_resolution,
        after_first: vec![x1],
    })
}

/// The IFT predictor of a certified single-block coefficient mode (gam#2973): the mode `β̂` at the
/// log-smoothing `from` moved to `to` along its tangent, `β̂ + Σ_k Δρ_k dβ̂/dρ_k` with
/// `dβ̂/dρ_k = −(H + S_λ)⁻¹ λ_k S_k β̂`.
///
/// `curvature` is the exact-Newton working set the mode's own solve ended on, so `H` is the
/// curvature that solve certified at `β̂`, and `S_λ` is the penalty at `from`, formed from the
/// structural roots `S_k = R_kᵀR_k` the solve reads
/// ([`crate::blockwise_solve::block_penalty_roots`]). The step is that of the solver's own model
/// with right-hand side `−Σ_k Δρ_k λ_k R_kᵀ(R_k β̂)` less the mode's multipliers, which hold
/// its strictly active rows: a row is left only when the step pays for its multiplier. Forming it
/// needs no evaluation of the family and no outer pricing.
pub(crate) fn single_block_ift_predictor<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    from: &[Array1<f64>],
    to: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    mode_beta: &[Array1<f64>],
    curvature: &BlockWorkingSet,
) -> Result<Vec<Array1<f64>>, CustomFamilyError> {
    if !single_block_newton_region_probe_applies(family, specs, options) {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the IFT predictor covers a single-block solve with no joint penalty, \
                     Jeffreys term or Hessian-vector workspace (gam#2973)"
                .to_string(),
        });
    }
    let (Some(spec), Some(from), Some(to), Some(mode_beta)) =
        (specs.first(), from.first(), to.first(), mode_beta.first())
    else {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: "the IFT predictor needs one block's spec, smoothing pair and mode".to_string(),
        });
    };
    if from.len() != spec.penalties.len() || to.len() != spec.penalties.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "IFT predictor: log-smoothing lengths {} and {} do not match penalties {}",
                from.len(),
                to.len(),
                spec.penalties.len()
            ),
        });
    }
    let BlockWorkingSet::ExactNewton { gradient, hessian } = curvature else {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the IFT predictor needs the mode's exact-Newton curvature".to_string(),
        });
    };
    // The solver's own penalty: the structural roots at `from` (#2954), so `S_λ` is the curvature
    // the mode's solve ended on and each `S_k β̂` is `R_kᵀ(R_k β̂)` of the same roots.
    let (s_lambda, terms) = crate::blockwise_solve::block_penalty_roots(0, spec, from)?;
    let mut states = buildblock_states(family, specs)?;
    if mode_beta.len() != states[0].beta.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "IFT predictor: the mode has {} coefficients, the block {}",
                mode_beta.len(),
                states[0].beta.len()
            ),
        });
    }
    let mut tangent_rhs = Array1::<f64>::zeros(mode_beta.len());
    for (term, (&to_k, &from_k)) in terms.iter().zip(to.iter().zip(from.iter())) {
        let delta = to_k - from_k;
        if delta != 0.0 {
            let root = term.root.as_ref();
            let pulled = root
                .t()
                .dot(&root.dot(&mode_beta.slice(ndarray::s![term.columns.clone()])));
            tangent_rhs
                .slice_mut(ndarray::s![term.columns.clone()])
                .scaled_add(-delta * term.lambda, &pulled);
        }
    }
    states[0].beta.assign(mode_beta);
    refresh_all_block_etas(family, specs, &mut states)?;
    let constraints = family.block_linear_constraints(&states, 0, spec)?;
    let stationarity = s_lambda.dot(mode_beta) - gradient;
    let multipliers = &stationarity
        - &projected_stationarity(
            stationarity.clone(),
            &states,
            std::slice::from_ref(&constraints),
        );
    let model = single_block_model(
        hessian,
        &s_lambda,
        tangent_rhs - multipliers,
        mode_beta,
        constraints.as_ref(),
    )?;
    let landed = mode_beta + &model.step(mode_beta, constraints.as_ref(), f64::INFINITY)?;
    Ok(vec![family.post_update_block_beta(&states, 0, spec, landed)?])
}

/// Refuse a workspace-source family whose declared dense joint curvature carries a
/// non-finite entry at the spec seed state (gam#1088, #979).
///
/// An inner solve of a workspace-source family consumes the workspace's source, not
/// the dense matrix the family declares through `exact_newton_joint_hessian_with_specs`,
/// so the solve examines only what it consumes: its prevalidation forms that source
/// through `exact_newton_joint_hessian_source_from_workspace`, which refuses a non-finite
/// dense build or operator diagonal as a `NumericalFailure` naming the inner-solve boundary.
/// This examines the declaration itself, once per fit, at the state `buildblock_states`
/// builds from the specs' `initial_beta`, with the canonical message the per-solve probe
/// of a no-workspace family raises. A family answering `false` to
/// `has_explicit_joint_hessian` materializes nothing here, and a family with no HVP
/// workspace is examined by each of its inner solves instead.
///
/// Every fit entry calls this. A route that searches through the joint-hyper evaluators
/// without entering one, such as the spatial exact-joint drivers BMS flex uses, reaches
/// it at its owned-mode finish. During that search each solve's prevalidation refuses a
/// non-finite entry in the source it consumes; an entry present only in the declaration
/// is refused at the finish.
pub(crate) fn refuse_non_finite_declared_joint_curvature<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Result<(), CustomFamilyError> {
    if !(family.inner_coefficient_hessian_hvp_available(specs) && family.has_explicit_joint_hessian()) {
        return Ok(());
    }
    let mut states = buildblock_states(family, specs)?;
    refresh_all_block_etas(family, specs, &mut states)?;
    match family.exact_newton_joint_hessian_with_specs(&states, specs)? {
        Some(joint_hessian) => crate::joint_newton::joint_hessian_source_finite_check(
            &crate::joint_newton::JointHessianSource::Dense(joint_hessian),
        ),
        None => Ok(()),
    }
}

fn inner_blockwise_fit_for_product<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    warm_start: Option<&ConstrainedWarmStart>,
    product: InnerFitProduct,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    let mut states = buildblock_states(family, specs)?;
    refresh_all_block_etas(family, specs, &mut states)?;
    let total_joint_p = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
    // The line search always applies `outer_score_subsample`, so the solve may see it
    // only when its gradient and Hessian apply it too, which is what a workspace
    // gradient does. Otherwise the trust region would compare the full-data objective
    // with the reweighted one, a constant apart, and reject every step (gam#1135).
    let inner_consumes_subsample = family.inner_coefficient_hessian_hvp_available(specs)
        && family.inner_joint_workspace_gradient_available(specs);
    let stripped_subsample_options;
    let options = if !inner_consumes_subsample && options.outer_score_subsample.is_some() {
        let mut cleaned = options.clone();
        cleaned.outer_score_subsample = None;
        stripped_subsample_options = cleaned;
        &stripped_subsample_options
    } else {
        options
    };
    let inner_tol = options.inner_tol;
    let joint_bundle: Option<&gam_problem::JointPenaltyBundle> = options.joint_penalties.as_deref();
    if let Some(bundle) = joint_bundle {
        for (i, spec) in bundle.specs().iter().enumerate() {
            if spec.dim() != total_joint_p {
                return Err(CustomFamilyError::trial_point(format!(
                    "joint penalty {i}: dim {} != total compiled p {}",
                    spec.dim(),
                    total_joint_p,
                )));
            }
        }
        assert_eq!(bundle.specs().len(), bundle.log_lambdas().len());
    }
    // The penalty as one function (#2954): every value, increment and curvature
    // below reads these roots.
    let penalty_roots = BlockPenaltyRoots::new(specs, block_log_lambdas, joint_bundle)?;
    let s_lambdas = penalty_roots.s_lambdas().to_vec();
    let objective_state =
        crate::assembly::InnerObjectiveState::new(family, block_log_lambdas, joint_bundle);
    // A mode refused only because the Jeffreys strength moved is the coefficient
    // homotopy tracking its branch (#2612); the run record says so.
    if let Some(cached) = warm_start.and_then(|seed| seed.cached_inner.as_ref())
        && cached.objective_state.jeffreys_strength() != objective_state.jeffreys_strength()
    {
        log::debug!(
            "[PIRLS/joint-Newton warm-start] cached inner mode is not this objective's: Jeffreys \
             augmentation strength {:.17e} -> {:.17e} at an unchanged smoothing state; correcting \
             rather than reusing (#2612)",
            cached.objective_state.jeffreys_strength(),
            objective_state.jeffreys_strength(),
        );
    }
    if let Some(seed) = warm_start
        && seed.block_beta.len() == states.len()
        && seed.active_sets.len() == states.len()
    {
        // The cached mode is reusable only when it was solved for THIS inner
        // coefficient objective — the per-block penalties, the joint bundle
        // (#2615), and the family's Jeffreys augmentation strength (#2612).
        if let Some(cached) = seed.cached_inner.as_ref()
            && cached.objective_state == objective_state
            && cached.converged
            && cached.solved_inner_tol <= inner_tol
            && (!product.requires_laplace_artifacts()
                || (cached.block_logdet_h.is_some_and(f64::is_finite)
                    && cached.block_logdet_s.is_some_and(f64::is_finite)))
            && seed
                .block_beta
                .iter()
                .zip(&states)
                .all(|(beta_seed, state)| beta_seed.len() == state.beta.len())
        {
            for (state, beta_seed) in states.iter_mut().zip(&seed.block_beta) {
                state.beta.assign(beta_seed);
            }
            refresh_all_block_etas(family, specs, &mut states)?;
            let local_ranges = block_param_ranges(specs);
            let block_constraints = collect_block_linear_constraints(family, &states, specs)?;
            let active_face = assemble_active_constraint_block(
                &block_constraints,
                &crate::blockwise_solve::widen_active_sets_to_tight_face(
                    &block_constraints,
                    &states,
                    &seed.active_sets,
                )?,
                &local_ranges,
                total_joint_p,
            );
            match exact_joint_mode_curvature_certificate(
                family,
                &states,
                specs,
                options,
                &local_ranges,
                &s_lambdas,
                joint_bundle,
                total_joint_p,
                active_face.as_ref(),
            ) {
                Ok(certificate) if !certificate.has_resolvable_negative_curvature() => {
                    return Ok(BlockwiseInnerResult {
                        cone_normalizer: None,
                        solved_inner_tol: cached.solved_inner_tol,
                        block_states: states,
                        terminal_working_sets: cached.terminal_working_sets.clone(),
                        terminal_likelihood_score: cached.terminal_likelihood_score.clone(),
                        active_sets: normalize_active_sets(seed.active_sets.clone()),
                        log_likelihood: cached.log_likelihood,
                        penalty_value: cached.penalty_value,
                        cycles: cached.cycles,
                        converged: cached.converged,
                        terminal_convergence_state: None,
                        terminal_carrying_block: None,
                        block_logdet_h: if product.requires_laplace_artifacts() {
                            cached.block_logdet_h
                        } else {
                            None
                        },
                        block_logdet_s: if product.requires_laplace_artifacts() {
                            cached.block_logdet_s
                        } else {
                            None
                        },
                        s_lambdas,
                        joint_workspace: certificate.workspace,
                        kkt_residual: cached.kkt_residual.clone(),
                        active_constraints: cached.active_constraints.clone(),
                        // Equal to `cached.objective_state` by the guard above.
                        objective_state,
                    });
                }
                Ok(certificate) => log::debug!(
                    "[joint-newton] cached mode refused: lambda_min={:.6e} < -floor={:.6e}; its \
                     beta only seeds the solve",
                    certificate.minimum_whitened_eigenvalue,
                    certificate.numerical_floor,
                ),
                Err(error) => log::debug!(
                    "[joint-newton] cached mode refused: its curvature could not be certified \
                     ({error}); its beta only seeds the solve"
                ),
            }
        }
        // Cold-start path: copy prior β where dimensions match
        // (best-effort; mismatched blocks keep the freshly-built
        // initial state).
        for (b, beta_seed) in seed.block_beta.iter().enumerate() {
            if beta_seed.len() == states[b].beta.len() {
                let beta_projected =
                    family.post_update_block_beta(&states, b, &specs[b], beta_seed.clone())?;
                states[b].beta.assign(&beta_projected);
            }
        }
        refresh_all_block_etas(family, specs, &mut states)?;
    }
    seat_inner_start_inside_block_constraints(family, specs, &mut states)?;
    fit_exact_joint(
        family,
        specs,
        block_log_lambdas,
        options,
        states,
        &penalty_roots,
        objective_state,
        product,
    )
}

/// Borrowed derivative provider for joint models that wraps closures with
/// non-`'static` lifetimes.
///
/// The closures borrow data from the calling stack frame (family, synced states,
/// specs), so we use borrowed closures with a non-`'static` lifetime.
/// Instead we borrow the closures and implement `HessianDerivativeProvider` directly.
///
/// # Sign convention
///
/// The unified evaluator passes `v_k = H⁻¹(A_k β̂)` to `hessian_derivative_correction`.
/// By the implicit function theorem, `dβ̂/dρ_k = −v_k`. The stored `compute_dh`
/// expects the actual perturbation direction `δβ`, so we negate `v_k` before calling it.
pub(crate) struct BorrowedJointDerivProvider<'a> {
    pub(crate) compute_dh: &'a DriftDerivFn<'a>,
    pub(crate) compute_dh_many: Option<&'a DriftDerivManyFn<'a>>,
    pub(crate) compute_d2h: &'a DriftSecondDerivFn<'a>,
    /// Optional batched second-derivative callback. The unified evaluator's
    /// outer-Hessian ρ-ρ pair loop precomputes all K(K+1)/2 (v_k, v_l, u_kl)
    /// triples and calls this once per outer Hessian assembly when set, so
    /// families that fuse the per-row D²H walk across pairs (e.g. survival
    /// marginal-slope which scans n rows once per outer eval) replace
    /// K(K+1)/2 separate row-walks with one. The default `None` falls back
    /// to the per-pair `compute_d2h` dispatch and preserves the historical
    /// dispatch cost.
    pub(crate) compute_d2h_many: Option<&'a DriftSecondDerivManyFn<'a>>,
    pub(crate) family_outer_hessian_operator: Option<Arc<dyn gam_problem::HessianOperator>>,
}

//! Inner-assembly construction, the unified joint cost/gradient/EFS
//! evaluators, the joint outer-evaluate entry points, and block-local penalty assembly, split out of
//! `outer_objective.rs` by concern (#1145). Re-exported via `custom_family`.

use super::*;

/// The unified REML/LAML assembly of an inner mode, and the smoothing coordinates its
/// penalties answer to: the blocks' own, then one per joint penalty (gam#1587).
///
/// `hessian_op` prices the log-determinant. A mode response on another operator and a
/// Jeffreys value are the caller's to add.
fn inner_assembly<'dp>(
    inner: &BlockwiseInnerResult,
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
    beta: &Array1<f64>,
    ranges: &[(usize, usize)],
    hessian_op: Arc<dyn HessianFactorization>,
    penalty_subspace_trace: Option<Arc<PenaltySubspaceTrace>>,
    rho_curvature_scale: f64,
    hessian_logdet_correction: f64,
    include_logdet_h: bool,
    include_logdet_s: bool,
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
    deriv_provider: Box<dyn HessianDerivativeProvider + 'dp>,
    ext_bundle: Option<ExtCoordBundle>,
) -> Result<(gam_solve::estimate::reml::assembly::InnerAssembly<'dp>, Vec<f64>), CustomFamilyError> {
    use gam_problem::PenaltyCoordinate;
    use rayon::iter::{IntoParallelIterator, ParallelIterator};

    // The criterion's value, its ρ-gradient and its `log|S|₊` all read the penalties'
    // structural roots, so they describe one function (#2954).
    let roots = (0..specs.len())
        .into_par_iter()
        .map(|b| crate::blockwise_solve::block_penalty_roots(b, &specs[b], &per_block[b]))
        .collect::<Result<Vec<_>, CustomFamilyError>>()?;
    let mut penalty_coords = Vec::new();
    let mut penalties: Vec<Vec<Array2<f64>>> = Vec::with_capacity(specs.len() + 1);
    for ((_, terms), &(start, end)) in roots.iter().zip(ranges) {
        penalties.push(terms.iter().map(|term| term.embedded_penalty(end - start)).collect());
        penalty_coords.extend(terms.iter().map(|term| {
            PenaltyCoordinate::from_block_root(
                term.root.as_ref().clone(),
                start + term.columns.start,
                start + term.columns.end,
                beta.len(),
            )
        }));
    }
    let mut log_lambdas = per_block.to_vec();
    if let Some(bundle) = options.joint_penalties.as_deref().filter(|bundle| !bundle.is_empty()) {
        penalty_coords.extend(bundle.roots().iter().cloned().map(PenaltyCoordinate::from_dense_root));
        penalties.push(bundle.specs().iter().map(|spec| spec.matrix.clone()).collect());
        log_lambdas.push(Array1::from(bundle.log_lambdas().to_vec()));
    }
    let penalties: Vec<&[Array2<f64>]> = penalties.iter().map(Vec::as_slice).collect();
    let penalty_logdet = compute_block_penalty_logdet_derivs(&log_lambdas, &penalties, 0.0)?;

    // `gam-solve` states the pair callbacks over rendered errors (gam#2689).
    let rendered = |pair: PsiPairFn| {
        Box::new(move |i: usize, j: usize| pair(i, j).map_err(|error| error.to_string()))
            as Box<dyn Fn(usize, usize) -> Result<HyperCoordPair, String> + Send + Sync>
    };
    let psi = ext_bundle.unwrap_or_default();
    let assembly = gam_solve::estimate::reml::assembly::InnerAssembly {
        log_likelihood: inner.log_likelihood,
        // `β̂ᵀSβ̂`; the inner result carries half of it.
        penalty_quadratic: 2.0 * inner.penalty_value,
        beta: beta.clone(),
        n_observations: inner.block_states.first().map_or(0, |state| state.eta.len()),
        hessian_op,
        mode_response_op: None,
        penalty_coords,
        penalty_logdet,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h,
            include_logdet_s,
        },
        rho_curvature_scale,
        rho_prior,
        hessian_logdet_correction,
        penalty_subspace_trace,
        deriv_provider: Some(deriv_provider),
        firth: None,
        nullspace_dim: None,
        barrier_config: None,
        ext_coords: psi.coords,
        ext_coord_pair_fn: psi.ext_ext_fn.map(rendered),
        rho_ext_pair_fn: psi.rho_ext_fn.map(rendered),
        fixed_drift_deriv: psi.drift_fn,
        contracted_psi_second_order: psi.contracted_psi_fn,
        kkt_residual: inner.kkt_residual.clone(),
        active_constraints: inner.active_constraints.clone(),
        cone_normalizer: inner.cone_normalizer.clone(),
    };
    Ok((assembly, log_lambdas.iter().flatten().copied().collect()))
}

/// `c·S_λ` over the blocks and the joint penalties, and `c·(H + S_λ)`, both symmetric, in the
/// scale `c` the family states its curvature in.
fn penalized_curvature(
    inner: &BlockwiseInnerResult,
    likelihood: &LikelihoodCurvature,
    ranges: &[(usize, usize)],
    total: usize,
    options: &BlockwiseFitOptions,
) -> (Array2<f64>, Array2<f64>) {
    let mut penalty = Array2::<f64>::zeros((total, total));
    add_joint_penalty_to_matrix(
        &mut penalty,
        ranges,
        &inner.s_lambdas,
        options.joint_penalties.as_deref(),
    );
    penalty *= likelihood.rho_curvature_scale;
    let mut precision = &likelihood.hessian + &penalty;
    symmetrize_dense_in_place(&mut precision);
    (penalty, precision)
}

/// The projected log-determinant of `precision`, as the kernel that differentiates it.
///
/// The correction from `operator`'s own log-determinant rides on the kernel, so a consumer
/// that declines the kernel cannot inherit a value it has no derivative for (#2765).
fn projected_kernel(
    inner: &BlockwiseInnerResult,
    precision: Array2<f64>,
    penalty: &Array2<f64>,
    operator: &dyn HessianFactorization,
) -> Result<Option<Arc<PenaltySubspaceTrace>>, CustomFamilyError> {
    // The constrained Laplace term integrates over the full space and carries the truncation;
    // a face determinant would drop the pinned directions a second time (gam#2765).
    let face = if inner.cone_normalizer.is_some() {
        None
    } else {
        criterion_face_tangent(inner)?
    };
    let priced = projected_log_determinant(precision, penalty, face.as_ref())?;
    Ok(priced.map(|(log_determinant, mut kernel)| {
        kernel.logdet_correction = log_determinant - operator.logdet();
        Arc::new(kernel)
    }))
}

/// A unified-evaluator failure as the custom family reports it (gam#2765): an inner mode at a fold,
/// or a constrained Laplace normalizer that cannot be formed, refuses the trial point by its typed
/// verdict, and any other failure keeps its diagnostic.
fn unified_evaluation_error(
    error: gam_solve::estimate::reml::reml_outer_engine::RemlLamlError,
    eval_mode: EvalMode,
    route: &str,
) -> CustomFamilyError {
    match error {
        gam_solve::estimate::reml::reml_outer_engine::RemlLamlError::InnerModeFold(fold) => {
            CustomFamilyError::TrialPointRefused {
                reason: format!("the {eval_mode:?} {route} refused this trial point: {fold}"),
            }
        }
        gam_solve::estimate::reml::reml_outer_engine::RemlLamlError::ConeNormalizer(refusal) => {
            CustomFamilyError::TrialPointRefused {
                reason: format!("the {eval_mode:?} {route} refused this trial point: {refusal}"),
            }
        }
        gam_solve::estimate::reml::reml_outer_engine::RemlLamlError::Failed(reason) => {
            CustomFamilyError::from(reason)
        }
    }
}

/// The factorization of an assembled, symmetrized joint matrix.
fn joint_operator(
    matrix: &Array2<f64>,
    mode: PseudoLogdetMode,
) -> Result<Arc<dyn HessianFactorization>, CustomFamilyError> {
    match BlockCoupledOperator::from_joint_hessian_with_mode(matrix, mode) {
        Ok(operator) => Ok(Arc::new(operator)),
        Err(error) => Err(CustomFamilyError::trial_point(format!(
            "BlockCoupledOperator from joint Hessian: {error}"
        ))),
    }
}

/// gam#2945 positive controls, for tests only: nothing outside a test sets it. An outer
/// finite-difference gate must show that it catches a missing second-order completion term, so a test
/// can omit one term from every value+gradient+Hessian evaluation in this process until it clears the
/// setting. Unset, the check is one atomic read per such evaluation and changes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionCurvatureAblation {
    /// Omit `∂²C/∂ψ_i∂ψ_j|_β` from each ψ pair's drift.
    PsiPair,
    /// Omit `∂_ψ D_β C[v]` from the fixed-drift derivative.
    BetaPsi,
}

static COMPLETION_CURVATURE_ABLATION: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl CompletionCurvatureAblation {
    fn code(self) -> u8 {
        match self {
            Self::PsiPair => 1,
            Self::BetaPsi => 2,
        }
    }
}

/// Set or clear the [`CompletionCurvatureAblation`] every later Hessian evaluation in this process reads.
/// For tests only.
pub fn set_completion_curvature_ablation(term: Option<CompletionCurvatureAblation>) {
    COMPLETION_CURVATURE_ABLATION.store(
        term.map_or(0, CompletionCurvatureAblation::code),
        std::sync::atomic::Ordering::SeqCst,
    );
}

pub(crate) fn completion_curvature_ablated(term: CompletionCurvatureAblation) -> bool {
    COMPLETION_CURVATURE_ABLATION.load(std::sync::atomic::Ordering::SeqCst) == term.code()
}

/// Whether the criterion's log-determinant is the projected one, `½ log|Zᵀ M Z|₊` on the inner
/// mode's active face (`Z = I` when no row is active).
///
/// Where the constrained Laplace term prices the criterion, its log-determinant is taken on
/// `Λ = M + AᵀT̃A`, which is positive definite at a strict cone minimum. A kept-spectrum projected
/// determinant beside it would be a second rule for the same quantity, one whose penalty-rank
/// floor dropped `M`'s material negative eigenvalues (gam#2765, gam#3303).
pub(crate) fn criterion_is_projected(
    inner: &BlockwiseInnerResult,
    project_hessian_logdet: bool,
    include_logdet_h: bool,
    include_logdet_s: bool,
    pseudo_logdet_mode: PseudoLogdetMode,
) -> bool {
    project_hessian_logdet
        && include_logdet_h
        && include_logdet_s
        && pseudo_logdet_mode == PseudoLogdetMode::Smooth
        && inner.cone_normalizer.is_none()
}

/// Price one inner mode: the criterion, its outer gradient and, when asked, its Hessian.
///
/// Two operators read the Jeffreys term (gam#979, #2612). The mode response `∂β̂/∂ρ_k` belongs
/// to the stationarity system the inner solve left, so it is solved on the complete coefficient
/// Hessian `H + S_λ + H_Φ + C`. The log-determinant, its trace kernel and the drifts that move
/// them are one object: the same Hessian where the family supplies the completion's derivatives
/// and the projected route prices it (gam#2894), and `H + S_λ + H_Φ`, whose drift is exact,
/// elsewhere (#2765).
pub(crate) fn joint_outer_evaluate(
    inner: &BlockwiseInnerResult,
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
    rho: &Array1<f64>,
    beta_flat: &Array1<f64>,
    likelihood: LikelihoodCurvature,
    drifts: JointDerivProvider,
    ranges: &[(usize, usize)],
    include_logdet_h: bool,
    include_logdet_s: bool,
    project_hessian_logdet: bool,
    eval_mode: EvalMode,
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
    pseudo_logdet_mode: PseudoLogdetMode,
    ext_bundle: Option<ExtCoordBundle>,
    jeffreys: Option<JeffreysCriterion>,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let total = beta_flat.len();
    let scale = likelihood.rho_curvature_scale;
    let (penalty, precision) = penalized_curvature(inner, &likelihood, ranges, total, options);
    let with_jeffreys = |curvature: Option<&Array2<f64>>| {
        let mut matrix = precision.clone();
        if let Some(curvature) = curvature {
            // The factorization reads one triangle, and near separation the two of `H_Φ`
            // round apart enough to move its spectrum (gam#1395, #1854).
            matrix.scaled_add(scale, curvature);
            symmetrize_dense_in_place(&mut matrix);
        }
        matrix
    };
    let curvature = jeffreys.as_ref().map(|jeffreys| &jeffreys.curvature);
    let hessian_op = joint_operator(&with_jeffreys(curvature), pseudo_logdet_mode)?;
    let mode_response_op = jeffreys
        .as_ref()
        .map(|jeffreys| {
            joint_operator(&with_jeffreys(Some(&jeffreys.complete)), pseudo_logdet_mode)
        })
        .transpose()?;

    let projected = criterion_is_projected(
        inner,
        project_hessian_logdet,
        include_logdet_h,
        include_logdet_s,
        pseudo_logdet_mode,
    );
    let kernel = if projected {
        let priced = match jeffreys.as_ref() {
            Some(jeffreys) if jeffreys.completion_priced => Some(&jeffreys.complete),
            _ => curvature,
        };
        projected_kernel(inner, with_jeffreys(priced), &penalty, hessian_op.as_ref())?
    } else {
        None
    };
    // A projected criterion that yields no kernel keeps rank zero (#2765).
    let criterion_rank =
        projected.then(|| kernel.as_ref().map_or(0, |kernel| kernel.h_proj_inverse.nrows()));

    let provider: Box<dyn HessianDerivativeProvider> = match jeffreys.as_ref() {
        Some(jeffreys) => Box::new(JeffreysAwareJointDerivatives {
            inner: Box::new(drifts),
            jeffreys: CriterionJeffreysDrifts {
                drifts: Arc::clone(&jeffreys.drifts),
                completion_priced: jeffreys.completion_priced,
                scale,
            },
            p: total,
        }),
        None => Box::new(drifts),
    };

    // The scores `g_j = ∂_{ψ_j} ∇_β F` in the natural frame, where `∂β̂/∂ψ_j = −H⁻¹ g_j`: the
    // evaluator below sees `c·g_j` against `c·H` (#2677).
    let psi_scores = ext_bundle
        .as_ref()
        .map(|bundle| {
            let mut scores = Array2::<f64>::zeros((total, bundle.coords.len()));
            for (mut column, coord) in scores.columns_mut().into_iter().zip(&bundle.coords) {
                if coord.g.len() != total {
                    return Err(CustomFamilyError::DimensionMismatch {
                        reason: format!(
                            "a psi score has length {}, expected {total}",
                            coord.g.len()
                        ),
                    });
                }
                column.assign(&coord.g);
            }
            Ok(scores)
        })
        .transpose()?;
    let psi_dimension = psi_scores.as_ref().map_or(0, Array2::ncols);

    let (mut assembly, coordinates) = inner_assembly(
        inner,
        specs,
        per_block,
        beta_flat,
        ranges,
        hessian_op,
        kernel,
        scale,
        likelihood.hessian_logdet_correction,
        include_logdet_h,
        include_logdet_s,
        options,
        rho_prior,
        provider,
        ext_bundle.map(|bundle| bundle.scaled(scale)),
    )?;
    assembly.mode_response_op = mode_response_op;
    // The inner mode minimizes `−ℓ + ½βᵀSβ − Φ`, so the criterion subtracts the same `Φ(β̂)`
    // (gam#979).
    assembly.firth = jeffreys
        .as_ref()
        .map(|jeffreys| ExactJeffreysTerm::value_only(jeffreys.value));
    let mut result = assembly
        .evaluate(&coordinates, eval_mode, None)
        .map_err(|error| unified_evaluation_error(error, eval_mode, "evaluation"))?;

    let dimension = coordinates.len() + psi_dimension;
    let gradient = result
        .gradient_for_mode(eval_mode, dimension)
        .map_err(|reason| CustomFamilyError::TrialPointRefused { reason })?;
    let non_finite = if !result.cost.is_finite() {
        Some("objective")
    } else if gradient.iter().any(|value| !value.is_finite()) {
        Some("gradient")
    } else {
        match &result.hessian {
            gam_problem::HessianValue::Dense(hessian)
                if hessian.iter().any(|value| !value.is_finite()) =>
            {
                Some("Hessian")
            }
            _ => None,
        }
    };
    if let Some(quantity) = non_finite {
        return Err(CustomFamilyError::NumericalFailure {
            reason: format!("joint outer evaluation produced a non-finite {quantity}"),
        });
    }
    if gradient.len() != dimension || result.hessian.dim().is_some_and(|dim| dim != dimension) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "joint outer evaluation returned {} gradient and {:?} Hessian coordinates, \
                 expected {dimension}",
                gradient.len(),
                result.hessian.dim()
            ),
        });
    }

    Ok(OuterObjectiveEvalResult {
        objective: result.cost,
        criterion_components: [
            result.criterion_components.fixed_beta,
            result.criterion_components.logdet_h,
            result.criterion_components.logdet_s,
            result.criterion_components.kkt,
        ],
        gradient,
        outer_hessian: result.hessian,
        warm_start: constrained_warm_start_from_inner(rho, inner),
        inner_converged: inner.converged,
        hyper_values: Array1::zeros(0),
        ext_mode_response_cols: result.ext_mode_response_cols,
        psi_scores,
        criterion_rank,
        // Only a mode SELECTION names this, and the selection happens above this assembly
        // (gam#3173): one coefficient mode priced here is its own publication.
        incumbent_mode_excess: None,
        inner_mode_fold: result.inner_mode_fold,
        inner: inner.clone(),
    })
}

/// The fixed-point step of a criterion without a Jeffreys term.
pub(crate) fn joint_outer_evaluate_efs(
    inner: &BlockwiseInnerResult,
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
    beta_flat: &Array1<f64>,
    likelihood: LikelihoodCurvature,
    drifts: JointDerivProvider,
    ranges: &[(usize, usize)],
    include_logdet_h: bool,
    include_logdet_s: bool,
    project_hessian_logdet: bool,
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
    pseudo_logdet_mode: PseudoLogdetMode,
    ext_bundle: Option<ExtCoordBundle>,
) -> Result<gam_problem::EfsEval, CustomFamilyError> {
    let scale = likelihood.rho_curvature_scale;
    let (penalty, precision) =
        penalized_curvature(inner, &likelihood, ranges, beta_flat.len(), options);
    let hessian_op = joint_operator(&precision, pseudo_logdet_mode)?;
    let kernel = if criterion_is_projected(
        inner,
        project_hessian_logdet,
        include_logdet_h,
        include_logdet_s,
        pseudo_logdet_mode,
    ) {
        projected_kernel(inner, precision, &penalty, hessian_op.as_ref())?
    } else {
        None
    };
    let (assembly, coordinates) = inner_assembly(
        inner,
        specs,
        per_block,
        beta_flat,
        ranges,
        hessian_op,
        kernel,
        scale,
        likelihood.hessian_logdet_correction,
        include_logdet_h,
        include_logdet_s,
        options,
        rho_prior,
        Box::new(drifts),
        ext_bundle.map(|bundle| bundle.scaled(scale)),
    )?;
    // The step `Δρ = log(1 − 2·g/q)` reads the complete gradient, so the terms outside the
    // trace structure move it as well.
    let mode = EvalMode::ValueAndGradient;
    let solution = assembly
        .build()
        .map_err(|error| unified_evaluation_error(error, mode, "EFS assembly"))?;
    let result =
        gam_solve::estimate::reml::assembly::evaluate_solution(&solution, &coordinates, mode, None)
            .map_err(|error| unified_evaluation_error(error, mode, "EFS evaluation"))?;
    let gradient = result
        .gradient
        .ok_or_else(|| "EFS evaluation did not return the required gradient".to_string())?
        .to_vec();
    let mut eval = gam_problem::EfsEval {
        cost: result.cost,
        steps: Vec::new(),
        beta: Some(solution.beta.clone()),
        psi_gradient: None,
        psi_indices: None,
        inner_hessian_scale: hessian_factorization_geometric_scale(solution.hessian_op.as_ref()),
        consecutive_restored_incumbents: None,
    };
    if solution.ext_coords.iter().all(|coord| coord.is_penalty_like) {
        eval.steps = compute_efs_update(&solution, &coordinates, &gradient)?;
    } else {
        let hybrid = compute_hybrid_efs_update(&solution, &coordinates, &gradient)?;
        eval.steps = hybrid.steps;
        if !hybrid.psi_gradient.is_empty() {
            eval.psi_gradient = Some(Array1::from_vec(hybrid.psi_gradient));
        }
        if !hybrid.psi_indices.is_empty() {
            eval.psi_indices = Some(hybrid.psi_indices);
        }
    }
    Ok(eval)
}

/// Orthonormal tangent `Z` of the inner mode's active constraint face (gam#2894), or `None`
/// when no row is active. A fully pinned face keeps the full-space criterion: it has no
/// tangent to integrate, and its mode response is zero.
fn criterion_face_tangent(
    inner: &BlockwiseInnerResult,
) -> Result<Option<Array2<f64>>, CustomFamilyError> {
    let Some(active) = inner.active_constraints.as_deref() else {
        return Ok(None);
    };
    if active.a.nrows() == 0 {
        return Ok(None);
    }
    Ok(match active_constraint_tangent_geometry(&active.a)? {
        ActiveConstraintTangentGeometry::Tangent(z) => Some(z),
        ActiveConstraintTangentGeometry::FullyPinned => None,
    })
}

pub(crate) fn outerobjectiveefs<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho: &Array1<f64>,
    warm_start: Option<&ConstrainedWarmStart>,
    rho_prior: gam_problem::RhoPrior,
) -> Result<
    (
        gam_problem::EfsEval,
        ConstrainedWarmStart,
        bool,
        BlockwiseInnerResult,
    ),
    CustomFamilyError,
> {
    let include_logdet_h = include_exact_newton_logdet_h(family, options);
    let include_logdet_s = include_exact_newton_logdet_s(family, options);
    let per_block = split_log_lambdas(rho, penalty_counts)?;
    let mut inner = inner_blockwise_fit(family, specs, &per_block, options, warm_start)?;
    if !inner.converged {
        log::debug!(
            "[OUTER] custom-family EFS inner solve did not converge after {} cycle(s); \
             skipping EFS derivative assembly for theta_dim={}",
            inner.cycles,
            rho.len(),
        );
        let (eval, warm, converged) = nonconverged_outer_efs_result(
            &inner,
            rho,
            rho.len(),
            "custom-family EFS non-converged inner solve",
        )?;
        return Ok((eval, warm, converged, inner));
    }

    refuse_efs_where_the_cone_normalizer_is_priced(family, specs, &inner.block_states)?;
    let ranges = block_param_ranges(specs);
    let mode = ModeCurvature::at(family, &inner, specs, options)?;
    mode.warm_up(EvalMode::ValueAndGradient)?;
    let drifts = mode.drifts(family, specs);
    let efs_eval = joint_outer_evaluate_efs(
        &inner,
        specs,
        &per_block,
        &mode.beta,
        mode.likelihood,
        drifts,
        &ranges,
        include_logdet_h,
        include_logdet_s,
        family.use_projected_penalty_logdet(),
        options,
        rho_prior,
        family.pseudo_logdet_mode(),
        None,
    )?;

    let warm = constrained_warm_start_from_inner(rho, &inner);

    Ok((efs_eval, warm, inner.converged, inner))
}

// The outer derivatives over `θ = [ρ, ψ]`. The caller has put the design coordinates `ψ` into
// the family, its specs and the derivative blocks. With `F = V_β`, `H = V_ββ`, and fixed-`β`
// derivatives written as subscripts,
//
//     J    = V + ½ log|H| − ½ log|S|₊
//     β_i  = −H⁻¹ F_i
//     β_ij = −H⁻¹(F_ij + H_i β_j + H_j β_i + D_βH[β_i] β_j)
//     Ḣ_i  = H_i + D_βH[β_i]
//     Ḧ_ij = H_ij + D_βH_i[β_j] + D_βH_j[β_i] + D_βH[β_ij] + D²_βH[β_i, β_j]
//     J_i  = V_i + ½ tr(H⁻¹Ḣ_i) − ½ ∂_i log|S|₊
//     J_ij = V_ij − F_iᵀH⁻¹F_j + ½ tr(H⁻¹Ḧ_ij) − ½ tr(H⁻¹Ḣ_j H⁻¹Ḣ_i) − ½ ∂²_ij log|S|₊
//
// A `ρ` coordinate moves `S` alone. A `ψ` coordinate moves `S` where a penalty depends on it,
// and the likelihood through the family's own derivatives.

/// `S_ψ = Σ_k λ_k ∂S_k/∂ψ` in the block's own coefficients.
pub(crate) fn assemble_block_local_s_psi(
    deriv: &CustomFamilyBlockPsiDerivative,
    per_block_lambdas: &Array1<f64>,
    p_block: usize,
) -> Array2<f64> {
    let mut s = Array2::<f64>::zeros((p_block, p_block));
    if let Some(parts) = &deriv.s_psi_penalty_components {
        for (penalty, part) in parts {
            part.add_scaled_to(per_block_lambdas[*penalty], &mut s);
        }
    } else if let Some(parts) = &deriv.s_psi_components {
        for (penalty, part) in parts {
            s.scaled_add(per_block_lambdas[*penalty], part);
        }
    } else if let Some(penalty) = deriv.penalty_index {
        s.scaled_add(per_block_lambdas[penalty], &deriv.s_psi);
    }
    s
}

/// `S_{ψ_i ψ_j} = Σ_k λ_k ∂²S_k/∂ψ_i∂ψ_j` in the block's own coefficients.
pub(crate) fn assemble_block_local_s_psi_psi(
    deriv_i: &CustomFamilyBlockPsiDerivative,
    local_j: usize,
    per_block_lambdas: &Array1<f64>,
    p_block: usize,
) -> Array2<f64> {
    let mut s = Array2::<f64>::zeros((p_block, p_block));
    if let Some(rows) = &deriv_i.s_psi_psi_penalty_components {
        for (penalty, part) in rows.get(local_j).into_iter().flatten() {
            part.add_scaled_to(per_block_lambdas[*penalty], &mut s);
        }
    } else if let Some(rows) = &deriv_i.s_psi_psi_components {
        for (penalty, part) in rows.get(local_j).into_iter().flatten() {
            s.scaled_add(per_block_lambdas[*penalty], part);
        }
    } else if let Some(part) = deriv_i.s_psi_psi.as_ref().and_then(|parts| parts.get(local_j))
        && let Some(penalty) = deriv_i.penalty_index
    {
        s.scaled_add(per_block_lambdas[penalty], part);
    }
    s
}

/// Refuse an EFS update at a mode whose family declares linear constraints (gam#2765).
///
/// The EFS fixed point models the penalty-trace structure of the criterion's gradient, not the
/// constrained Laplace normalizer's share of it, so such a mode has no EFS update. The custom-family
/// planner disables the fixed point for these families; this refusal keeps any other route from
/// iterating a fixed point of a different criterion.
pub(crate) fn refuse_efs_where_the_cone_normalizer_is_priced<F: CustomFamily + ?Sized>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &[ParameterBlockState],
) -> Result<(), CustomFamilyError> {
    if collect_block_linear_constraints(family, states, specs)?.iter().any(Option::is_some) {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "custom-family EFS cannot price the constrained Laplace normalizer (gam#2765); \
                     a gradient-based outer solver prices it"
                .to_string(),
        });
    }
    Ok(())
}

/// A block that declares linear inequality rows: how many, and over which joint coefficients.
struct ConedBlock {
    block: usize,
    rows: usize,
    columns: std::ops::Range<usize>,
}

/// One system per coned block, `None` for a zero one, stacked over the joint coefficients.
fn stack_cone_rows(
    blocks: &[ConedBlock],
    systems: &[Option<LinearInequalityConstraints>],
    total: usize,
) -> Result<(Array2<f64>, Array1<f64>), String> {
    let count = blocks.iter().map(|coned| coned.rows).sum::<usize>();
    let mut rows = Array2::<f64>::zeros((count, total));
    let mut bounds = Array1::<f64>::zeros(count);
    let mut start = 0;
    for (coned, system) in blocks.iter().zip(systems) {
        let end = start + coned.rows;
        if let Some(system) = system {
            if system.a.dim() != (coned.rows, coned.columns.len()) {
                return Err(format!(
                    "block {} has a {:?} constraint rate for a system of {} rows over {} \
                     coefficients",
                    coned.block,
                    system.a.dim(),
                    coned.rows,
                    coned.columns.len(),
                ));
            }
            rows.slice_mut(s![start..end, coned.columns.clone()]).assign(&system.a);
            bounds.slice_mut(s![start..end]).assign(&system.b);
        }
        start = end;
    }
    Ok((rows, bounds))
}

/// The motion with ψ of a constraint system built on a design (gam#3171), in the row order of
/// the system itself. It is formed on demand, per coordinate and per pair: a system of
/// `n·(p_resp − 1)` rows is already the largest object the normalizer reads.
struct CustomFamilyConeRowMotion<F> {
    family: F,
    specs: Vec<ParameterBlockSpec>,
    states: Vec<ParameterBlockState>,
    hyper_layout: CustomFamilyHyperLayout,
    blocks: Vec<ConedBlock>,
    total: usize,
}

impl<F> std::fmt::Debug for CustomFamilyConeRowMotion<F> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CustomFamilyConeRowMotion")
            .field("coned_blocks", &self.blocks.len())
            .field("total", &self.total)
            .finish()
    }
}

impl<F> CustomFamilyConeRowMotion<F> {
    /// The rates of all blocks, stacked. `None` when no block moves.
    fn assemble(
        &self,
        rate: impl Fn(usize) -> Result<Option<ConstraintSet>, String>,
    ) -> Result<Option<gam_solve::constrained_posterior::ConeRowMotion>, String> {
        let rates = self
            .blocks
            .iter()
            .map(|coned| rate(coned.block)?.map(|set| set.to_dense()).transpose())
            .collect::<Result<Vec<_>, String>>()?;
        if rates.iter().all(Option::is_none) {
            return Ok(None);
        }
        let (rows, bounds) = stack_cone_rows(&self.blocks, &rates, self.total)?;
        Ok(Some(gam_solve::constrained_posterior::ConeRowMotion { rows, bounds }))
    }
}

impl<F: CustomFamily + Clone + Send + Sync + 'static>
    gam_solve::estimate::reml::reml_outer_engine::ConeRowMotionSource
    for CustomFamilyConeRowMotion<F>
{
    fn first(
        &self,
        psi_index: usize,
    ) -> Result<Option<gam_solve::constrained_posterior::ConeRowMotion>, String> {
        self.assemble(|block| {
            self.family.block_linear_constraint_psi_derivative(
                &self.states,
                &self.specs,
                &self.hyper_layout,
                block,
                psi_index,
            )
        })
    }

    fn second(
        &self,
        psi_index_e: usize,
        psi_index_f: usize,
    ) -> Result<Option<gam_solve::constrained_posterior::ConeRowMotion>, String> {
        self.assemble(|block| {
            self.family.block_linear_constraint_psi_second_derivative(
                &self.states,
                &self.specs,
                &self.hyper_layout,
                block,
                psi_index_e,
                psi_index_f,
            )
        })
    }
}

/// The inputs of the constrained Laplace normalizer at a mode (gam#2765): every inequality row
/// of the family, and the gradient of the objective the certificate measured, `∇Φ` included.
/// Without `∇Φ` the normalizer would read `−∇Φ` as a multiplier at an unconstrained mode.
/// `None` when the family declares no constraint.
pub(crate) fn custom_family_cone_normalizer_input<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    hyper_layout: &CustomFamilyHyperLayout,
    inner: &BlockwiseInnerResult,
) -> Result<Option<Arc<gam_solve::estimate::reml::reml_outer_engine::ConeNormalizerInput>>, CustomFamilyError>
{
    let states = &inner.block_states;
    let sets = collect_block_linear_constraints(family, states, specs)?;
    let ranges = block_param_ranges(specs);
    let total = ranges.last().map_or(0, |(_, end)| *end);
    let mut blocks = Vec::new();
    let mut systems = Vec::new();
    for (block, (set, &(start, end))) in sets.iter().zip(&ranges).enumerate() {
        let Some(set) = set else { continue };
        let system = set.to_dense()?;
        blocks.push(ConedBlock { block, rows: system.a.nrows(), columns: start..end });
        systems.push(Some(system));
    }
    if blocks.is_empty() {
        return Ok(None);
    }
    let (rows, bounds) = stack_cone_rows(&blocks, &systems, total)?;
    Ok(Some(Arc::new(
        gam_solve::estimate::reml::reml_outer_engine::ConeNormalizerInput {
            rows,
            bounds,
            gradient: inner.gradient.clone(),
            gradient_motion: gam_solve::estimate::reml::reml_outer_engine::ConeGradientMotion::Stationary,
            constraint_motion: Some(Arc::new(CustomFamilyConeRowMotion {
                family: family.clone(),
                specs: specs.to_vec(),
                states: states.to_vec(),
                hyper_layout: hyper_layout.clone(),
                blocks,
                total,
            })),
            // The dispersion is fixed, so no scale divides the posterior (gam#3234).
            profiled_scale: None,
        },
    )))
}

/// The curvature the certificate of a mode was read from.
#[derive(Clone)]
pub(crate) struct CertifiedCurvature {
    /// `−∇²ℓ`.
    pub(crate) likelihood: Array2<f64>,
    /// `−∇²Φ`, its second-order part included.
    pub(crate) jeffreys: Option<Array2<f64>>,
}

#[derive(Clone)]
pub struct BlockwiseInnerResult {
    /// Requested relative tolerance used by the producing coefficient solve.
    /// A cached convergence verdict is valid only for an equally strict or
    /// looser request; changing accuracy requires correcting the stored mode.
    pub(crate) solved_inner_tol: f64,
    pub block_states: Vec<ParameterBlockState>,
    /// The rows' weights and responses at `block_states`, where the model is one block of
    /// diagonal curvature. Several blocks have several row measures, and an exact Newton
    /// block has none.
    pub(crate) working: Option<WorkingGeometry>,
    /// `∇F = S_λβ − ∇ℓ − ∇Φ` at `block_states`, before any projection.
    pub(crate) gradient: Array1<f64>,
    /// `Some` for a certified mode.
    pub(crate) curvature: Option<CertifiedCurvature>,
    /// The Jeffreys term at a certified mode where it acts. The outer criterion takes it out:
    /// its rows hold `p·m²` numbers, which no other reader of a mode needs.
    pub(crate) jeffreys: Option<JeffreysTerm>,
    pub log_likelihood: f64,
    pub penalty_value: f64,
    /// The objective the solve minimized, at `block_states`.
    pub(crate) objective: PenalizedObjective,
    pub cycles: usize,
    pub converged: bool,
    /// The solve's terminal decision variables. Unlike `kkt_residual`
    /// below, this is populated whether or not the solve converged — it is the
    /// diagnostic a non-convergence refusal needs, and it is NEVER an IFT input.
    pub terminal_convergence_state: Option<gam_problem::InnerConvergenceTerminalState>,
    /// Spec name of the block carrying the largest unresolved KKT residual when
    /// the solve stopped without certifying; `None` for a certified mode. The terminal `kkt_residual` is `None` off a converged
    /// iterate by design, so this is the only record of which block held the
    /// refusal (gam#2943).
    pub terminal_carrying_block: Option<String>,
    /// Cached assembled penalty matrices S(ρ) = Σ_k exp(ρ_k) S_k per block.
    /// Avoids redundant re-assembly in the outer objective evaluation.
    pub s_lambdas: Vec<Array2<f64>>,
    pub joint_workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    /// Projected KKT residual at the converged inner iterate, propagated to
    /// the unified evaluator's `InnerAssembly::kkt_residual` for the
    /// outer REML/LAML scoring path. `None` when the solve did not converge.
    pub kkt_residual: Option<ProjectedKktResidual>,
    /// Active linear-inequality constraint rows at the converged inner
    /// iterate. When `Some`, the unified evaluator builds the
    /// constraint-aware kernel `K_T = K_S − K_S Aᵀ (A K_S Aᵀ)⁻¹ A K_S`
    /// for per-coordinate mode responses `v_k = ∂β/∂ρ_k`.
    pub active_constraints: Option<Arc<ActiveLinearConstraintBlock>>,
    /// The constrained Laplace normalizer's inputs at this mode (gam#2765); `None` when the family
    /// declares no linear constraint.
    pub(crate) cone_normalizer: Option<Arc<gam_solve::estimate::reml::reml_outer_engine::ConeNormalizerInput>>,
}

impl BlockwiseInnerResult {
    pub(crate) fn certified_curvature(&self) -> Result<&CertifiedCurvature, CustomFamilyError> {
        self.curvature.as_ref().ok_or_else(|| {
            CustomFamilyError::trial_point("the coefficient solve certified no mode here")
        })
    }
}

impl std::fmt::Debug for BlockwiseInnerResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockwiseInnerResult")
            .field("block_states", &self.block_states)
            .field("log_likelihood", &self.log_likelihood)
            .field("penalty_value", &self.penalty_value)
            .field("cycles", &self.cycles)
            .field("converged", &self.converged)
            .field("s_lambdas", &self.s_lambdas)
            .field(
                "joint_workspace",
                &self.joint_workspace.as_ref().map(|_| "<workspace>"),
            )
            .finish()
    }
}

/// Where a coefficient solve starts, and the ρ it came from.
#[derive(Clone)]
pub(crate) struct ConstrainedWarmStart {
    pub(crate) rho: Array1<f64>,
    pub(crate) block_beta: Vec<Array1<f64>>,
}

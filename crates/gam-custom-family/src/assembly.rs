//! Inner-assembly construction, the unified joint cost/gradient/EFS
//! evaluators, the assembled-operator cache, the joint outer-evaluate
//! entry points, and block-local penalty assembly, split out of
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
) -> Result<(Array2<f64>, Array2<f64>), CustomFamilyError> {
    let mut penalty = Array2::<f64>::zeros((total, total));
    add_joint_penalty_to_matrix(
        &mut penalty,
        ranges,
        &inner.s_lambdas,
        options.joint_penalties.as_deref(),
    );
    penalty *= likelihood.rho_curvature_scale;
    let mut precision =
        materialize_joint_hessian_source(&likelihood.hessian, total, "outer criterion curvature")?;
    precision += &penalty;
    symmetrize_dense_in_place(&mut precision);
    Ok((penalty, precision))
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

/// Same-matrix assembled-operator reuse for the custom-family outer driver.
///
/// The outer Hessian operator the cost-side `hop.logdet()` and the gradient
/// traces consume is `BlockCoupledOperator::from_joint_hessian_with_mode(J, mode)`
/// for the assembled, symmetrized `J = H_unpen + S_λ + S_joint + scale·H_Φ`. Its
/// expensive part is the dense factorization and the spectral caches built
/// lazily inside `BlockCoupledOperator` the first time a logdet/trace method is
/// touched. BFGS issues a `Value` eval immediately followed by a
/// `ValueAndGradient` eval at the SAME ρ (and the line search re-probes ρ), so
/// without reuse the same operator is refactorized 2–4× per fit.
///
/// The key is the builder's complete input: the assembled matrix `J` itself and
/// the pseudo-logdet mode, compared by exact element equality (`±0.0` compare
/// equal, and `J` is finite because materialization refuses non-finite
/// curvature). A hit therefore hands back the operator a fresh build of the same
/// arguments would produce, for every source kind and for every fit sharing this
/// process-global cache: two fits whose `(ρ, β̂)` or Hessian diagonal coincide
/// but whose curvature differs have different `J` and never share an operator
/// (gam#3641). The key does not assume anything about which family, data or ψ
/// produced `J`.
///
/// A hit still pays the materialization of `J` (`Θ(n·p²)` for an operator
/// source); it skips the `O(p³)` factorization and the lazily built spectral
/// caches. Memory is bounded to the last two distinct assemblies, each held
/// once as `J` next to its operator.
struct AssembledOperatorCache {
    /// At most the last two distinct assemblies.
    entries: Vec<AssembledOperatorEntry>,
}

struct AssembledOperatorEntry {
    mode: PseudoLogdetMode,
    matrix: Array2<f64>,
    operator: Arc<dyn HessianFactorization>,
}

impl AssembledOperatorCache {
    const CAPACITY: usize = 2;

    fn get(
        &self,
        matrix: &Array2<f64>,
        mode: PseudoLogdetMode,
    ) -> Option<Arc<dyn HessianFactorization>> {
        self.entries
            .iter()
            .find(|entry| entry.mode == mode && entry.matrix == *matrix)
            .map(|entry| Arc::clone(&entry.operator))
    }

    fn insert(&mut self, entry: AssembledOperatorEntry) {
        if self.get(&entry.matrix, entry.mode).is_some() {
            return;
        }
        if self.entries.len() >= Self::CAPACITY {
            // Evict the oldest entry (front); newest assemblies stay resident so
            // the immediate Value→ValueAndGradient pair at one ρ always hits.
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }
}

fn assembled_operator_cache() -> &'static Mutex<AssembledOperatorCache> {
    static CACHE: OnceLock<Mutex<AssembledOperatorCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(AssembledOperatorCache {
            entries: Vec::with_capacity(AssembledOperatorCache::CAPACITY),
        })
    })
}

/// The outer Hessian operator for the assembled, symmetrized joint matrix `J`:
/// the cached operator when an earlier evaluation built one from exactly this
/// `(J, mode)`, a fresh `BlockCoupledOperator` otherwise. See
/// [`AssembledOperatorCache`].
pub(crate) fn assembled_joint_operator(
    matrix: Array2<f64>,
    mode: PseudoLogdetMode,
) -> Result<Arc<dyn HessianFactorization>, CustomFamilyError> {
    if let Some(cached) = assembled_operator_cache()
        .lock()
        .ok()
        .and_then(|cache| cache.get(&matrix, mode))
    {
        log::trace!("[OUTER hessian-route] reusing cached assembled operator (same matrix)");
        return Ok(cached);
    }
    let operator: Arc<dyn HessianFactorization> = Arc::new(
        BlockCoupledOperator::from_joint_hessian_with_mode(&matrix, mode).map_err(|e| {
            CustomFamilyError::trial_point(format!("BlockCoupledOperator from joint Hessian: {e}"))
        })?,
    );
    if let Ok(mut cache) = assembled_operator_cache().lock() {
        cache.insert(AssembledOperatorEntry {
            mode,
            matrix,
            operator: Arc::clone(&operator),
        });
    }
    Ok(operator)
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
    let (penalty, precision) = penalized_curvature(inner, &likelihood, ranges, total, options)?;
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
    let complete_curvature = jeffreys.as_ref().and_then(|jeffreys| {
        let completion = jeffreys.completion.as_ref()?;
        Some(&jeffreys.curvature + completion)
    });
    let hessian_op = assembled_joint_operator(with_jeffreys(curvature), pseudo_logdet_mode)?;
    let mode_response_op = complete_curvature
        .as_ref()
        .map(|curvature| assembled_joint_operator(with_jeffreys(Some(curvature)), pseudo_logdet_mode))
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
            Some(jeffreys) if jeffreys.completion_priced => complete_curvature.as_ref(),
            _ => curvature,
        };
        projected_kernel(inner, with_jeffreys(priced), &penalty, hessian_op.as_ref())?
    } else {
        None
    };
    // A projected criterion that yields no kernel keeps rank zero (#2765).
    let criterion_rank =
        projected.then(|| kernel.as_ref().map_or(0, |kernel| kernel.h_proj_inverse.nrows()));

    let provider: Box<dyn HessianDerivativeProvider> = match jeffreys
        .as_ref()
        .and_then(|jeffreys| Some((jeffreys.drifts.clone()?, jeffreys.completion_priced)))
    {
        Some((jeffreys_drifts, completion_priced)) => Box::new(JeffreysAwareJointDerivatives {
            inner: Box::new(drifts),
            jeffreys: CriterionJeffreysDrifts {
                drifts: jeffreys_drifts,
                completion_priced,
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
        penalized_curvature(inner, &likelihood, ranges, beta_flat.len(), options)?;
    let hessian_op = assembled_joint_operator(precision.clone(), pseudo_logdet_mode)?;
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

    refresh_all_block_etas(family, specs, &mut inner.block_states)?;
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

// ═══════════════════════════════════════════════════════════════════════════
//  Section: joint outer hyper surface — unified calculus for [rho, psi]
// ═══════════════════════════════════════════════════════════════════════════
//
// The callers have already applied the current spatial coordinates `psi` when
// constructing `family`, `specs`, and `derivative_blocks`, so the explicit
// input into the section below is still only the smoothing vector
// `rho_current`. Mathematically, however, the surface being differentiated
// is the full joint profiled/Laplace objective in
//
//     theta = [rho, psi].
//
// The exact outer calculus is unified across all hypercoordinates:
//
//     J(theta)
//     = V(beta^(theta), theta)
//       + 0.5 log|H(beta^(theta), theta)|
//       - 0.5 log|S(theta)|_+,
//
// with stationarity and joint curvature
//
//     F(beta, theta) := V_beta(beta, theta) = 0,
//     H(beta, theta) := V_beta_beta(beta, theta).
//
// For each theta_i we need the fixed-beta objects
//
//     V_i, g_i := F_i, H_i,
//
// and for each pair (i, j)
//
//     V_ij, g_ij, H_ij,
//
// together with the beta-curvature contractions
//
//     D_beta H[u], D_beta^2 H[u, v], T_i[u] := D_beta H_i[u].
//
// These determine the exact joint mode responses
//
//     beta_i  = -H^{-1} g_i,
//     beta_ij = -H^{-1}(g_ij + H_i beta_j + H_j beta_i + D_beta H[beta_i] beta_j),
//
// and the total Hessian drifts
//
//     dot H_i
//     = H_i + D_beta H[beta_i],
//
//     ddot H_ij
//     = H_ij
//       + T_i[beta_j]
//       + T_j[beta_i]
//       + D_beta H[beta_ij]
//       + D_beta^2 H[beta_i, beta_j].
//
// Therefore the exact joint outer derivatives are
//
//     J_i
//     = V_i
//       + 0.5 tr(H^{-1} dot H_i)
//       - 0.5 partial_i log|S(theta)|_+,
//
//     J_ij
//     = (V_ij - g_i^T H^{-1} g_j)
//       + 0.5 [ tr(H^{-1} ddot H_ij)
//               - tr(H^{-1} dot H_j H^{-1} dot H_i) ]
//       - 0.5 partial^2_{ij} log|S(theta)|_+.
//
// In this unified view rho and psi differ only in the likelihood-side
// fixed-beta derivative objects contributed by the family. The generic exact
// assembler always adds realized penalty motion through `S(theta)` for every
// hypercoordinate:
//
// - `rho` coordinates usually have zero likelihood-side objects and pick up
//   their fixed-beta derivatives entirely from `S_rho` / `S_{rho rho}`
// - `psi` coordinates contribute likelihood-side objects from the family's
//   joint exact psi hooks and may also pick up extra penalty terms through
//   `S_psi`, `S_{rho psi}`, and `S_{psi psi}` when realized penalties move
//   with `psi`
//
// The implementation below follows this unified calculus directly. Once a
// family supplies the joint fixed-beta psi objects and the mixed
// `D_beta H_psi[u]` contraction, exact joint hyper evaluation treats `rho`
// and `psi` identically and returns the full profiled/Laplace Hessian over
// `theta = [rho, psi]`.
//
// ═══════════════════════════════════════════════════════════════════════════
//  Unified HyperCoord builders for ψ coordinates
// ═══════════════════════════════════════════════════════════════════════════

/// Assemble the penalty derivative matrix S_ψ = Σ_k exp(ρ_k) ∂S_k/∂ψ
/// in the *block-local* coefficient space (p_block × p_block).
///
/// When the derivative carries multi-penalty components the sum iterates
/// over all `(penalty_idx, s_part)` pairs.  When only a single
/// `penalty_index` is stored the derivative `s_psi` is scaled by that
/// penalty's current lambda.  If neither is present, the derivative is
/// zero (the ψ coordinate does not move any realized penalty).
pub(crate) fn assemble_block_local_s_psi(
    deriv: &CustomFamilyBlockPsiDerivative,
    per_block_lambdas: &Array1<f64>,
    p_block: usize,
) -> Array2<f64> {
    if let Some(ref components) = deriv.s_psi_penalty_components {
        let mut s = Array2::<f64>::zeros((p_block, p_block));
        for (penalty_idx, s_part) in components {
            s_part.add_scaled_to(per_block_lambdas[*penalty_idx], &mut s);
        }
        return s;
    }
    if let Some(ref components) = deriv.s_psi_components {
        let mut s = Array2::<f64>::zeros((p_block, p_block));
        for (penalty_idx, s_part) in components {
            s.scaled_add(per_block_lambdas[*penalty_idx], s_part);
        }
        s
    } else if let Some(penalty_idx) = deriv.penalty_index {
        deriv.s_psi.mapv(|v| per_block_lambdas[penalty_idx] * v)
    } else {
        Array2::<f64>::zeros((p_block, p_block))
    }
}

/// Assemble the second penalty derivative matrix S_{ψ_i ψ_j} in block-local
/// coefficient space.
///
/// This mirrors the psi/psi branch of `joint_theta_penaltysecond_matrix` but
/// returns the block-local matrix directly instead of embedding it into the
/// full flattened coefficient space.
pub(crate) fn assemble_block_local_s_psi_psi(
    deriv_i: &CustomFamilyBlockPsiDerivative,
    local_j: usize,
    per_block_lambdas: &Array1<f64>,
    p_block: usize,
) -> Array2<f64> {
    if let Some(ref parts) = deriv_i.s_psi_psi_penalty_components {
        let mut s = Array2::<f64>::zeros((p_block, p_block));
        if let Some(pair_parts) = parts.get(local_j) {
            for (penalty_idx, s_part) in pair_parts {
                s_part.add_scaled_to(per_block_lambdas[*penalty_idx], &mut s);
            }
        }
        return s;
    }
    if let Some(ref parts) = deriv_i.s_psi_psi_components {
        let mut s = Array2::<f64>::zeros((p_block, p_block));
        if let Some(pair_parts) = parts.get(local_j) {
            for (penalty_idx, s_part) in pair_parts {
                s.scaled_add(per_block_lambdas[*penalty_idx], s_part);
            }
        }
        s
    } else if let Some(ref parts) = deriv_i.s_psi_psi {
        if let Some(s_part) = parts.get(local_j) {
            if let Some(penalty_index) = deriv_i.penalty_index {
                s_part.mapv(|v| per_block_lambdas[penalty_index] * v)
            } else {
                Array2::<f64>::zeros((p_block, p_block))
            }
        } else {
            Array2::<f64>::zeros((p_block, p_block))
        }
    } else {
        Array2::<f64>::zeros((p_block, p_block))
    }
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

/// The constrained Laplace normalizer's inputs at an inner mode (gam#2765): every linear
/// inequality row the family declares over the joint coefficients, and the unprojected gradient
/// `∇F(β̂) = S_λβ̂ + Jβ̂ − ∇ℓ(β̂) − ∇Φ(β̂)` of the objective the inner solve drove to its KKT
/// point. `None` when the family declares no constraint.
///
/// `F` is the objective the inner certificate measures: with the Jeffreys term armed it is
/// `−ℓ + ½βᵀSβ − Φ`, so its stationarity is `∇ℓ + ∇Φ − Sβ = 0` off the active rows. The gradient
/// is formed as the certificate's residual is, from the penalty's gradient
/// ([`apply_joint_block_penalty`]) and the likelihood score plus `∇Φ`. Without `∇Φ` the
/// normalizer reads `−∇Φ` as a KKT gradient at an unconstrained mode, where the evaluator takes
/// the gradient to be stationary, so the criterion's gradient does not differentiate its value.
/// The constraint system's ψ motion for a family that publishes it (gam#3171), assembled into
/// the same joint row space the value's rows were concatenated into.
///
/// It answers on demand: the engine asks once per ψ coordinate for the gradient and once per ψ
/// PAIR for the Hessian, and a cone with `n·(p_resp − 1)` rows is already the largest object the
/// term reads, so materializing the whole grid would square it.
struct CustomFamilyConeRowMotion<F> {
    family: F,
    specs: Vec<ParameterBlockSpec>,
    states: Vec<ParameterBlockState>,
    hyper_layout: CustomFamilyHyperLayout,
    /// The blocks that carry a cone, in the order the value's rows were laid down.
    coned_blocks: Vec<usize>,
    /// Each coned block's row count and its coefficient columns, so a rate whose shape disagrees
    /// with the value it differentiates is refused rather than placed.
    block_rows: Vec<usize>,
    ranges: Vec<(usize, usize)>,
    nrows: usize,
    total: usize,
}

impl<F> std::fmt::Debug for CustomFamilyConeRowMotion<F> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CustomFamilyConeRowMotion")
            .field("coned_blocks", &self.coned_blocks)
            .field("nrows", &self.nrows)
            .field("total", &self.total)
            .finish()
    }
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> CustomFamilyConeRowMotion<F> {
    /// Place one rate per coned block into the joint row space, in the value's own row order.
    /// `None` when no block moves: that is every family whose cone is a statement about
    /// coefficients alone, and it is the default the trait hooks return.
    fn assemble(
        &self,
        per_block: impl Fn(usize) -> Result<Option<gam_problem::ConstraintSet>, String>,
    ) -> Result<Option<gam_solve::constrained_posterior::ConeRowMotion>, String> {
        let mut rates: Vec<Option<gam_problem::LinearInequalityConstraints>> =
            Vec::with_capacity(self.coned_blocks.len());
        for &block in &self.coned_blocks {
            rates.push(match per_block(block)? {
                Some(set) => Some(set.to_dense()?),
                None => None,
            });
        }
        if rates.iter().all(Option::is_none) {
            return Ok(None);
        }
        let mut rows = Array2::<f64>::zeros((self.nrows, self.total));
        let mut bounds = Array1::<f64>::zeros(self.nrows);
        let mut out_row = 0usize;
        for (position, &block) in self.coned_blocks.iter().enumerate() {
            let count = self.block_rows[position];
            let Some(dense) = rates[position].as_ref() else {
                out_row += count;
                continue;
            };
            let (start, end) = self.ranges[block];
            if dense.a.nrows() != count || dense.a.ncols() != end - start {
                return Err(format!(
                    "block {block}'s constraint rate is {}x{} but its constraint system is \
                     {count}x{}; a rate must differentiate the rows it is the rate of",
                    dense.a.nrows(),
                    dense.a.ncols(),
                    end - start,
                ));
            }
            for row in 0..count {
                rows.row_mut(out_row + row)
                    .slice_mut(s![start..end])
                    .assign(&dense.a.row(row));
                bounds[out_row + row] = dense.b[row];
            }
            out_row += count;
        }
        Ok(Some(gam_solve::constrained_posterior::ConeRowMotion {
            rows,
            bounds,
        }))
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

pub(crate) fn custom_family_cone_normalizer_input<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    hyper_layout: &CustomFamilyHyperLayout,
    inner: &BlockwiseInnerResult,
) -> Result<Option<Arc<gam_solve::estimate::reml::reml_outer_engine::ConeNormalizerInput>>, CustomFamilyError>
{
    let states = &inner.block_states;
    let sets = collect_block_linear_constraints(family, states, specs)?;
    if sets.iter().all(Option::is_none) {
        return Ok(None);
    }
    let ranges = block_param_ranges(specs);
    let total = ranges.last().map(|(_, end)| *end).unwrap_or(0);
    let mut rows: Vec<Array1<f64>> = Vec::new();
    let mut bounds: Vec<f64> = Vec::new();
    let mut coned_blocks: Vec<usize> = Vec::new();
    let mut block_rows: Vec<usize> = Vec::new();
    for (block, set) in sets.iter().enumerate() {
        let Some(set) = set else { continue };
        let dense = set.to_dense().map_err(|reason| CustomFamilyError::Optimization {
            context: "constrained Laplace normalizer rows",
            reason,
        })?;
        let (start, end) = ranges[block];
        coned_blocks.push(block);
        block_rows.push(dense.a.nrows());
        for row in 0..dense.a.nrows() {
            let mut joint = Array1::<f64>::zeros(total);
            joint.slice_mut(s![start..end]).assign(&dense.a.row(row));
            rows.push(joint);
            bounds.push(dense.b[row]);
        }
    }
    let score = match inner
        .terminal_likelihood_score
        .as_ref()
        .filter(|terminal| terminal.evaluated_at(states))
    {
        Some(terminal) => terminal.score.clone(),
        // The inner solve's own gradient loader, at the returned states.
        None => load_joint_gradient_evaluation(
            family,
            specs,
            options,
            states,
            family.inner_joint_workspace_gradient_available(specs),
            None,
        )?
        .1,
    };
    let mut certified_score = score;
    if family.joint_jeffreys_term_required()
        && let Some(z_joint) = build_joint_jeffreys_subspace(family, specs, &ranges)?
        && let Some((_phi, grad_phi, _hphi)) =
            custom_family_joint_jeffreys_term(family, states, specs, &ranges, &z_joint)?
    {
        certified_score += &grad_phi;
    }
    let gradient = apply_joint_block_penalty(
        &ranges,
        &inner.s_lambdas,
        &flatten_state_betas(states, specs),
        options.joint_penalties.as_deref(),
    ) - &certified_score;
    let q = rows.len();
    let mut row_matrix = Array2::<f64>::zeros((q, total));
    for (index, row) in rows.into_iter().enumerate() {
        row_matrix.row_mut(index).assign(&row);
    }
    Ok(Some(Arc::new(
        gam_solve::estimate::reml::reml_outer_engine::ConeNormalizerInput {
            rows: row_matrix,
            bounds: Array1::from(bounds),
            gradient,
            gradient_motion: gam_solve::estimate::reml::reml_outer_engine::ConeGradientMotion::Stationary,
            // gam#3171: the rows of a cone built on a DESIGN move with that design's ψ
            // coordinates. The source answers per coordinate and per pair; a family whose rows
            // are a statement about coefficients alone answers `None` from the trait defaults,
            // which is the fixed-row case this criterion priced before.
            constraint_motion: Some(Arc::new(CustomFamilyConeRowMotion {
                family: family.clone(),
                specs: specs.to_vec(),
                states: states.to_vec(),
                hyper_layout: hyper_layout.clone(),
                coned_blocks,
                block_rows,
                ranges: ranges.clone(),
                nrows: q,
                total,
            })
                as Arc<dyn gam_solve::estimate::reml::reml_outer_engine::ConeRowMotionSource>),
            // Every custom family evaluates at fixed dispersion, so the posterior the term
            // truncates is the objective's own and no scale divides it (gam#3234).
            profiled_scale: None,
        },
    )))
}

/// A joint likelihood score together with the operating point it was
/// evaluated at.
///
/// The inner solve reloads `∇ℓ` immediately after every accepted step and
/// never moves β afterwards without reloading, so at a convergence exit the
/// score belongs to the returned `block_states`. Carrying `beta` alongside it
/// makes that an assertion the consumer checks rather than a property of how
/// the loop happens to be ordered.
#[derive(Clone)]
pub(crate) struct TerminalLikelihoodScore {
    /// Concatenated block coefficients, block-major.
    pub(crate) beta: Array1<f64>,
    /// `∇ℓ(beta)` in the same layout.
    pub(crate) score: Array1<f64>,
}

impl TerminalLikelihoodScore {
    /// Concatenate block coefficients in the layout the joint score uses.
    pub(crate) fn joint_beta(states: &[ParameterBlockState]) -> Array1<f64> {
        let total = states.iter().map(|state| state.beta.len()).sum::<usize>();
        let mut beta = Array1::<f64>::zeros(total);
        let mut offset = 0usize;
        for state in states {
            let end = offset + state.beta.len();
            beta.slice_mut(s![offset..end]).assign(&state.beta);
            offset = end;
        }
        beta
    }

    /// Whether this score was evaluated at exactly `states`.
    ///
    /// Bitwise: the states are carried out of the solve unmodified after the
    /// reload, so any difference at all means the score is stale.
    pub(crate) fn evaluated_at(&self, states: &[ParameterBlockState]) -> bool {
        self.beta == Self::joint_beta(states)
    }
}

/// The complete state an inner Laplace mode is a function of — the objective's
/// state, not merely the penalty's.
///
/// The mode `β̂` minimises the inner coefficient objective
///
/// ```text
///     ℓ_p(β)  =  −ℓ(β)  +  ½ βᵀ S_λ β  −  τ · Φ(β)
/// ```
///
/// so it is determined by the TOTAL penalty
///
/// ```text
///     S_λ = Σ_b Σ_k e^{ρ_{bk}} S_{bk}   +   Σ_j e^{ρ_j} S_j
///            ╰──── per-block ────╯          ╰─── joint ───╯
/// ```
///
/// AND by the family's Jeffreys/Firth augmentation strength `τ`. A cached mode
/// is reusable exactly when every one of those is unchanged. This records them
/// at the state the mode was actually solved at, and the cache lookup compares
/// against that record — the mode carries its own provenance instead of the
/// consumer reconstructing a key from whatever coordinates it happens to hold.
///
/// Equality is the reuse test, and it is BITWISE on purpose: a cached mode is
/// reusable only when the objective it minimises is the identical function. A
/// tolerance here would reintroduce exactly the failure this type exists to
/// remove — a criterion evaluated at one state and reported at another.
///
/// # Both halves of the state have failed, for the same reason
///
/// **The ρ half (#2615).** `physical_warm_start_for_labeled` rewrites a warm
/// start's `rho` to the PHYSICAL per-block coordinates before the inner solve
/// sees it, and a family whose smoothing lives entirely in the joint bundle has
/// none: since #1587 emptied the multinomial's `spec.penalties` into a centered
/// `M ⊗ S_t` bundle, `physical_count() == 0`. The old guard compared an empty
/// vector against an empty vector, answered `true` at every ρ, and returned the
/// mode solved at the FIRST ρ for every subsequent one — freezing `log|H|` at a
/// constant while `½log|S_λ|` kept growing, which leaves the profiled criterion
/// monotone in ρ and rails every coordinate at its upper bound.
///
/// **The τ half (#2612).** The same key, complete in ρ, was still the WHOLE
/// reuse test — so it answered `true` at every `τ`. That is not a corner case
/// for the one path that varies `τ`: `coefficient_mode_homotopy_member` defines
/// the armed coefficient mode as the endpoint of a continuation in `τ` **at
/// fixed ρ** (#2366), so on that path the ρ half is constant by construction and
/// the key matched at every waypoint. The only thing that kept the corrector
/// running was the fresh curvature certificate refusing a non-PSD incoming
/// point — and the finer the discretization, the less the mode moves per
/// waypoint and the more often that certificate passes. Measured on the
/// penguins stride-4 refit, 8-step sweep, `λ_min` at each incoming mode:
///
/// ```text
///   wp1 −7.88e-2   wp2 −8.74e-6   wp3 −7.26e-6   wp4 −4.82e-6
///   wp5 −2.46e-6   wp6 −7.38e-7   wp7 −5.16e-8   wp8 +2.78e-8  <- reused
/// ```
///
/// The endpoint of that sweep — the point the whole continuation exists to
/// produce — was the `τ = 0.875` mode relabelled as the `τ = 1` mode, and the
/// refinement that was supposed to make the path converge is precisely what
/// disabled its corrector.
///
/// # What belongs here
///
/// Anything the inner coefficient objective depends on that is not the data.
/// Today that is the two above: the family is immutable for the duration of a
/// fit, and the ONE mechanism that produces a different family value at the same
/// ρ is [`CustomFamily::coefficient_mode_homotopy_member`], whose contract
/// restricts it to the augmentation strength. A future homotopy over any other
/// family-carried quantity must extend this type in the same commit, because
/// this equality is the only thing standing between it and a mode served for the
/// wrong function.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct InnerObjectiveState {
    /// Per-block `log λ`, in block order.
    block: Vec<Array1<f64>>,
    /// Joint-bundle `log λ`, parallel to the bundle's specs; empty when the
    /// family declares no joint penalties.
    joint: Vec<f64>,
    /// The family's Jeffreys/Firth augmentation strength `τ`, which multiplies
    /// every Jeffreys value, score and curvature the inner objective carries.
    /// `0` on the unbiased objective, `1` on the fully armed one, and the
    /// homotopy coordinate in between.
    jeffreys_strength: f64,
}

impl InnerObjectiveState {
    pub(crate) fn new<F: CustomFamily + ?Sized>(
        family: &F,
        block_log_lambdas: &[Array1<f64>],
        joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    ) -> Self {
        Self {
            block: block_log_lambdas.to_vec(),
            joint: joint_bundle
                .map(|bundle| bundle.log_lambdas().to_vec())
                .unwrap_or_default(),
            jeffreys_strength: family.joint_jeffreys_term_strength(),
        }
    }

    /// Round-trip form for the on-disk warm-start record. A persisted mode is
    /// only reusable if the state it was solved at travels with it, so both
    /// smoothing halves are serialized rather than re-derived from the record's
    /// ρ (which carries no block/joint split).
    ///
    /// `τ` is deliberately NOT part of this pair: it reaches the persisted
    /// record through the cache KEY
    /// (`persistent_custom_family_key`), so a record that loads at all was
    /// written by a family with the identical strength, and `from_parts` takes
    /// that strength from the loading family. Serializing it as well would give
    /// the same fact two homes that could disagree.
    pub(crate) fn to_parts(&self) -> (Vec<Vec<f64>>, Vec<f64>) {
        (
            self.block.iter().map(|b| b.to_vec()).collect(),
            self.joint.clone(),
        )
    }

    pub(crate) fn from_parts<F: CustomFamily + ?Sized>(
        family: &F,
        block: Vec<Vec<f64>>,
        joint: Vec<f64>,
    ) -> Self {
        Self {
            block: block.into_iter().map(Array1::from_vec).collect(),
            joint,
            jeffreys_strength: family.joint_jeffreys_term_strength(),
        }
    }

    /// The augmentation strength this state was recorded at. Read by the reuse
    /// gate's own diagnostics so a refusal can say WHICH half of the state
    /// differed.
    pub(crate) fn jeffreys_strength(&self) -> f64 {
        self.jeffreys_strength
    }
}

/// Constructors that exist only for fixtures, kept out of the production impl
/// so no production site can reach one.
#[cfg(test)]
mod test_support {
    use super::{Array1, InnerObjectiveState};

    impl InnerObjectiveState {
        /// The state of an objective carrying NO Jeffreys augmentation.
        ///
        /// For fixtures that assemble a [`super::BlockwiseInnerResult`]
        /// directly and have no family to read the strength from. Every
        /// production site has one and must use [`InnerObjectiveState::new`],
        /// which cannot be handed the wrong number.
        pub(crate) fn unaugmented(
            block_log_lambdas: &[Array1<f64>],
            joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
        ) -> Self {
            Self {
                block: block_log_lambdas.to_vec(),
                joint: joint_bundle
                    .map(|bundle| bundle.log_lambdas().to_vec())
                    .unwrap_or_default(),
                jeffreys_strength: 0.0,
            }
        }
    }
}

#[derive(Clone)]
pub struct BlockwiseInnerResult {
    /// Requested relative tolerance used by the producing coefficient solve.
    /// A cached convergence verdict is valid only for an equally strict or
    /// looser request; changing accuracy requires correcting the stored mode.
    pub(crate) solved_inner_tol: f64,
    pub block_states: Vec<ParameterBlockState>,
    /// Exact working-set evidence evaluated at `block_states` by the inner
    /// solve. `None` only when an owned exact-Hessian workspace was the sole
    /// family evaluation source.
    pub(crate) terminal_working_sets: Option<Vec<BlockWorkingSet>>,
    /// Joint likelihood score the inner solve last loaded, carried with the
    /// coefficient vector it was evaluated at.
    ///
    /// This is the same vector the projected KKT residual is computed from, so
    /// wherever `kkt_residual` certifies the iterate this score is the gradient
    /// that certified it. It exists because a family with an analytic joint
    /// gradient never produces working sets — `load_joint_gradient_evaluation`
    /// returns the gradient and no `FamilyEvaluation` — so reconstructing the
    /// score downstream from `terminal_working_sets` is impossible for exactly
    /// the families that compute it most directly.
    pub(crate) terminal_likelihood_score: Option<TerminalLikelihoodScore>,
    pub active_sets: Vec<Option<Vec<usize>>>,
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
    /// Laplace Hessian log-determinant, defined only at a certified inner mode.
    pub block_logdet_h: Option<f64>,
    /// Penalty pseudo-logdeterminant, defined only at a certified inner mode.
    pub block_logdet_s: Option<f64>,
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
    /// The smoothing state this mode was solved at — the cache key a reuse
    /// decision must be taken against (#2615).
    pub(crate) objective_state: InnerObjectiveState,
    /// The constrained Laplace normalizer's inputs at this mode (gam#2765); `None` when the family
    /// declares no linear constraint.
    pub(crate) cone_normalizer: Option<Arc<gam_solve::estimate::reml::reml_outer_engine::ConeNormalizerInput>>,
}

impl std::fmt::Debug for BlockwiseInnerResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockwiseInnerResult")
            .field("block_states", &self.block_states)
            .field(
                "terminal_working_sets",
                &self.terminal_working_sets.as_ref().map(Vec::len),
            )
            .field("active_sets", &self.active_sets)
            .field("log_likelihood", &self.log_likelihood)
            .field("penalty_value", &self.penalty_value)
            .field("cycles", &self.cycles)
            .field("converged", &self.converged)
            .field("block_logdet_h", &self.block_logdet_h)
            .field("block_logdet_s", &self.block_logdet_s)
            .field("s_lambdas", &self.s_lambdas)
            .field(
                "joint_workspace",
                &self.joint_workspace.as_ref().map(|_| "<workspace>"),
            )
            .finish()
    }
}

#[derive(Clone)]
pub(crate) struct ConstrainedWarmStart {
    pub(crate) rho: Array1<f64>,
    pub(crate) block_beta: Vec<Array1<f64>>,
    pub(crate) active_sets: Vec<Option<Vec<usize>>>,
    pub(crate) cached_inner: Option<CachedInnerMode>,
}

#[derive(Clone)]
pub(crate) struct CachedInnerMode {
    pub(crate) solved_inner_tol: f64,
    pub(crate) log_likelihood: f64,
    pub(crate) penalty_value: f64,
    pub(crate) cycles: usize,
    pub(crate) converged: bool,
    pub(crate) block_logdet_h: Option<f64>,
    pub(crate) block_logdet_s: Option<f64>,
    // No joint Hessian workspace (#2996): a warm start keeps only arrays. The
    // reuse path re-certifies the cached mode and takes the certificate's
    // fresh workspace, so a filed workspace was never read, but it pinned an
    // n-row cache per warm-start carrier past the exact-cache store's bound.
    pub(crate) kkt_residual: Option<ProjectedKktResidual>,
    pub(crate) active_constraints: Option<Arc<ActiveLinearConstraintBlock>>,
    pub(crate) terminal_working_sets: Option<Vec<BlockWorkingSet>>,
    pub(crate) terminal_likelihood_score: Option<TerminalLikelihoodScore>,
    /// The smoothing state this cached mode was solved at (#2615). A lookup
    /// compares against this, not against a key rebuilt from the caller's
    /// coordinates.
    pub(crate) objective_state: InnerObjectiveState,
}

#[cfg(test)]
mod assembled_operator_cache_tests {
    use super::{
        AssembledOperatorCache, AssembledOperatorEntry, BlockCoupledOperator, HessianFactorization,
        PseudoLogdetMode, assembled_joint_operator,
    };
    use ndarray::array;
    use std::sync::Arc;

    /// gam#3641: the process-global cache is shared by every fit, so the key has
    /// to be the operator's whole build input. Two assemblies with the same
    /// diagonal (the old Operator-source key, together with coincident ρ and β̂)
    /// but different off-diagonal curvature must each be priced by their own
    /// matrix: `log|[[2,0],[0,2]]| = ln 4` and `log|[[2,1],[1,2]]| = ln 3`.
    #[test]
    fn same_diagonal_different_curvature_never_shares_an_operator_3641() {
        let uncoupled = array![[2.0, 0.0], [0.0, 2.0]];
        let coupled = array![[2.0, 1.0], [1.0, 2.0]];
        for mode in [
            PseudoLogdetMode::Smooth,
            PseudoLogdetMode::HardPseudo,
            PseudoLogdetMode::PositiveDefinite,
        ] {
            let first = assembled_joint_operator(uncoupled.clone(), mode).expect("uncoupled");
            let second = assembled_joint_operator(coupled.clone(), mode).expect("coupled");
            let again = assembled_joint_operator(uncoupled.clone(), mode).expect("uncoupled again");
            let fresh = |matrix| {
                BlockCoupledOperator::from_joint_hessian_with_mode(matrix, mode)
                    .expect("fresh build")
                    .logdet()
            };
            assert_eq!(first.logdet(), fresh(&uncoupled), "{mode:?}");
            assert_eq!(second.logdet(), fresh(&coupled), "{mode:?}");
            assert_eq!(again.logdet(), fresh(&uncoupled), "{mode:?}");
            assert!((first.logdet() - 4f64.ln()).abs() <= 1e-14, "{mode:?}");
            assert!((second.logdet() - 3f64.ln()).abs() <= 1e-14, "{mode:?}");
        }
    }

    /// The key is the exact `(matrix, mode)` pair: equal matrices under one mode
    /// hit, a different mode or a single differing entry misses. The previous
    /// fingerprint folded the mode to `mode == Smooth`, so `HardPseudo` and
    /// `PositiveDefinite` assemblies of one matrix aliased.
    #[test]
    fn the_cache_key_is_the_exact_matrix_and_mode_3641() {
        let matrix = array![[3.0, 0.5], [0.5, 1.0]];
        let operator: Arc<dyn HessianFactorization> = Arc::new(
            BlockCoupledOperator::from_joint_hessian_with_mode(
                &matrix,
                PseudoLogdetMode::HardPseudo,
            )
            .expect("build"),
        );
        let mut cache = AssembledOperatorCache {
            entries: Vec::with_capacity(AssembledOperatorCache::CAPACITY),
        };
        cache.insert(AssembledOperatorEntry {
            mode: PseudoLogdetMode::HardPseudo,
            matrix: matrix.clone(),
            operator: Arc::clone(&operator),
        });
        let hit = cache
            .get(&matrix, PseudoLogdetMode::HardPseudo)
            .expect("same matrix and mode must hit");
        assert!(Arc::ptr_eq(&hit, &operator));
        assert!(cache.get(&matrix, PseudoLogdetMode::PositiveDefinite).is_none());
        assert!(cache.get(&matrix, PseudoLogdetMode::Smooth).is_none());
        let mut perturbed = matrix.clone();
        perturbed[[1, 0]] = f64::from_bits(perturbed[[1, 0]].to_bits() + 1);
        assert!(cache.get(&perturbed, PseudoLogdetMode::HardPseudo).is_none());
        let mut signed_zero = array![[3.0, 0.0], [0.0, 1.0]];
        let zero_operator: Arc<dyn HessianFactorization> = Arc::new(
            BlockCoupledOperator::from_joint_hessian_with_mode(
                &signed_zero,
                PseudoLogdetMode::HardPseudo,
            )
            .expect("build"),
        );
        cache.insert(AssembledOperatorEntry {
            mode: PseudoLogdetMode::HardPseudo,
            matrix: signed_zero.clone(),
            operator: Arc::clone(&zero_operator),
        });
        signed_zero[[0, 1]] = -0.0;
        let zero_hit = cache
            .get(&signed_zero, PseudoLogdetMode::HardPseudo)
            .expect("-0.0 and +0.0 are the same entry");
        assert!(Arc::ptr_eq(&zero_hit, &zero_operator));
        assert_eq!(cache.entries.len(), AssembledOperatorCache::CAPACITY);
    }
}

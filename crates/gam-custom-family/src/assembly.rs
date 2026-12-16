//! Inner-assembly construction, the unified joint cost/gradient/EFS
//! evaluators, the assembled-operator cache, the joint outer-evaluate
//! entry points, and block-local penalty assembly, split out of
//! `outer_objective.rs` by concern (#1145). Re-exported via `custom_family`.

use super::*;
use crate::full_logdet::{WeightedRoot, full_logdet};

/// Build the canonical unified REML/LAML assembly for a custom-family outer
/// evaluation.
pub(crate) fn build_custom_family_inner_assembly<'dp>(
    inner: &BlockwiseInnerResult,
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
    beta_flat: &Array1<f64>,
    hessian_op: Arc<dyn HessianFactorization>,
    // #2612: the operator the IFT mode response `v_k = ∂β̂/∂ρ_k` is solved
    // against, when that is not `hessian_op`. `None` on every lane whose logdet
    // is priced on the inner objective's own Hessian.
    mode_response_op: Option<Arc<dyn HessianFactorization>>,
    ranges: &[(usize, usize)],
    total: usize,
    rho_curvature_scale: f64,
    hessian_logdet_correction: f64,
    penalty_subspace_trace: Option<Arc<PenaltySubspaceTrace>>,
    include_logdet_h: bool,
    include_logdet_s: bool,
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
    deriv_provider: Box<dyn HessianDerivativeProvider + 'dp>,
    ext_bundle: Option<ExtCoordBundle>,
    firth_value: Option<f64>,
) -> Result<
    (
        gam_solve::estimate::reml::assembly::InnerAssembly<'dp>,
        usize,
        Vec<f64>,
    ),
    CustomFamilyError,
> {
    use gam_problem::PenaltyCoordinate;
    use gam_solve::estimate::reml::assembly::InnerAssembly;

    // The penalty's structural roots (#2954): the criterion's value (the inner
    // result's `penalty_value`), its ρ-gradient coordinates and its `log|S|₊`
    // below all read these, so they describe one function. Each block's roots
    // depend only on that block's penalties.
    let per_block_roots = {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        (0..specs.len())
            .into_par_iter()
            .map(|b| crate::blockwise_solve::block_penalty_roots(b, &specs[b], &per_block[b]))
            .collect::<Result<Vec<_>, CustomFamilyError>>()?
    };
    // Each penalty as `RᵀR`, the matrix its root defines, for the pseudo-logdet.
    let per_block_penalties_dense: Vec<Vec<Array2<f64>>> = per_block_roots
        .iter()
        .enumerate()
        .map(|(b, (_, terms))| {
            let width = ranges[b].1 - ranges[b].0;
            terms
                .iter()
                .map(|term| term.embedded_penalty(width))
                .collect()
        })
        .collect();
    let mut penalty_coords: Vec<PenaltyCoordinate> = per_block_roots
        .iter()
        .enumerate()
        .flat_map(|(b, (_, terms))| {
            let start = ranges[b].0;
            terms.iter().map(move |term| {
                PenaltyCoordinate::from_block_root(
                    term.root.as_ref().clone(),
                    start + term.columns.start,
                    start + term.columns.end,
                    total,
                )
            })
        })
        .collect();

    // Compute penalty logdet derivatives.
    let mut per_block_penalties: Vec<&[Array2<f64>]> = per_block_penalties_dense
        .iter()
        .map(|v| v.as_slice())
        .collect();

    // gam#1587: append the full-width joint penalties as one extra pseudo-block.
    // Each `M⊗S_t` becomes a `PenaltyCoordinate::DenseRoot` (dim == total) at the
    // outer ρ slot following the per-block coords, and the same matrices form one
    // coupled logdet block `log|Σ_t λ_t M⊗S_t|₊`. The evaluator's positional
    // contract (penalty_coords.len() == rho_slice.len() == penalty_logdet.first
    // .len()) is preserved by extending all three in lock-step. Empty for every
    // family without joint penalties — `joint_log_lambdas` is then empty and the
    // assembly is byte-identical to the per-block-only path.
    let joint_bundle = options.joint_penalties.as_deref();
    let joint_log_lambdas: Vec<f64> = joint_bundle
        .map(|b| b.log_lambdas().to_vec())
        .unwrap_or_default();
    let joint_penalty_matrices: Vec<Array2<f64>> = joint_bundle
        .map(|b| b.specs().iter().map(|s| s.matrix.clone()).collect())
        .unwrap_or_default();
    let joint_penalty_roots = joint_bundle.map(|bundle| bundle.roots()).unwrap_or(&[]);
    if joint_penalty_roots.len() != joint_penalty_matrices.len() {
        return Err(CustomFamilyError::trial_point(format!(
            "joint penalty geometry mismatch: {} matrices vs {} cached roots",
            joint_penalty_matrices.len(),
            joint_penalty_roots.len(),
        )));
    }
    for root in joint_penalty_roots {
        penalty_coords.push(PenaltyCoordinate::from_dense_root(root.clone()));
    }
    let per_block_with_joint: Vec<Array1<f64>>;
    let penalty_logdet = if joint_penalty_matrices.is_empty() {
        compute_block_penalty_logdet_derivs(per_block, &per_block_penalties, 0.0)?
    } else {
        // Append the joint pseudo-block to the per-block rho list and penalty list
        // so its logdet value / ρ-derivatives slot in after the per-block coords.
        per_block_with_joint = per_block
            .iter()
            .cloned()
            .chain(std::iter::once(Array1::from(joint_log_lambdas.clone())))
            .collect();
        per_block_penalties.push(joint_penalty_matrices.as_slice());
        compute_block_penalty_logdet_derivs(
            &per_block_with_joint,
            &per_block_penalties,
            0.0,
        )?
    };

    let n_observations = inner.block_states.first().map(|s| s.eta.len()).unwrap_or(0);

    // Unpack optional ext-coord bundle.
    let (ext_coords, ext_coord_pair_fn, rho_ext_pair_fn, fixed_drift_deriv, contracted_psi_fn) =
        if let Some(bundle) = ext_bundle {
            (
                bundle.coords,
                bundle.ext_ext_fn,
                bundle.rho_ext_fn,
                bundle.drift_fn,
                bundle.contracted_psi_fn,
            )
        } else {
            (Vec::new(), None, None, None, None)
        };

    let ext_dim = ext_coords.len();

    let evaluator = InnerAssembly {
        log_likelihood: inner.log_likelihood,
        // inner.penalty_value includes the 0.5 factor (= 0.5 β̂ᵀSβ̂), but the
        // unified evaluator convention expects the FULL quadratic β̂ᵀSβ̂ and
        // applies 0.5 itself. Double to match the convention.
        penalty_quadratic: 2.0 * inner.penalty_value,
        beta: beta_flat.clone(),
        n_observations,
        hessian_op,
        mode_response_op,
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
        // Tier-B Firth fold (gam#979): the inner mode minimizes
        // `−ℓ + ½βᵀSβ − Φ`, so the LAML cost must subtract the same gated
        // `Φ(β̂)` or the envelope-based analytic outer gradient and the value
        // describe different criteria at every Firth-active mode.
        firth: firth_value.map(ExactJeffreysTerm::value_only),
        nullspace_dim: None,
        barrier_config: None,
        ext_coords,
        // Display boundary (gam#2689): `InnerAssembly` is a gam-solve struct
        // whose hyper-pair callbacks are declared over `Result<_, String>`, so
        // the typed error is rendered HERE, explicitly, rather than by a silent
        // blanket `From` at every `?` inside the closures.
        ext_coord_pair_fn: ext_coord_pair_fn.map(|f| {
            Box::new(move |i: usize, j: usize| f(i, j).map_err(|error| error.to_string()))
                as Box<dyn Fn(usize, usize) -> Result<HyperCoordPair, String> + Send + Sync>
        }),
        rho_ext_pair_fn: rho_ext_pair_fn.map(|f| {
            Box::new(move |i: usize, j: usize| f(i, j).map_err(|error| error.to_string()))
                as Box<dyn Fn(usize, usize) -> Result<HyperCoordPair, String> + Send + Sync>
        }),
        fixed_drift_deriv,
        contracted_psi_second_order: contracted_psi_fn,
        kkt_residual: inner.kkt_residual.clone(),
        active_constraints: inner.active_constraints.clone(),
        cone_normalizer: inner.cone_normalizer.clone(),
    };

    Ok((evaluator, ext_dim, joint_log_lambdas))
}

pub(crate) struct FirstOrderTraceSkipOperator {
    pub(crate) inner: Arc<dyn HessianFactorization>,
    pub(crate) remaining_first_order_traces: AtomicUsize,
}

impl FirstOrderTraceSkipOperator {
    pub(crate) fn new(inner: Arc<dyn HessianFactorization>, skip_count: usize) -> Self {
        Self {
            inner,
            remaining_first_order_traces: AtomicUsize::new(skip_count),
        }
    }

    pub(crate) fn first_order_skip_active(&self) -> bool {
        self.remaining_first_order_traces.load(Ordering::Acquire) > 0
    }

    pub(crate) fn consume_first_order_trace(&self) -> bool {
        let mut current = self.remaining_first_order_traces.load(Ordering::Acquire);
        while current > 0 {
            match self.remaining_first_order_traces.compare_exchange(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
        false
    }
}

impl HessianFactorization for FirstOrderTraceSkipOperator {
    fn logdet(&self) -> f64 {
        self.inner.logdet()
    }

    /// The inner backend's: `logdet` is the inner backend's, so its forward
    /// error is too (#3321).
    fn logdet_forward_error(&self) -> Option<f64> {
        self.inner.logdet_forward_error()
    }

    fn trace_hinv_product(&self, a: &Array2<f64>) -> f64 {
        self.inner.trace_hinv_product(a)
    }

    fn as_exact_dense_spectral(&self) -> Option<&DenseSpectralOperator> {
        if self.first_order_skip_active() {
            None
        } else {
            self.inner.as_exact_dense_spectral()
        }
    }

    /// Always the inner backend's: the skip list serves traces, and the span is what the
    /// forwarded `solve` divides by (gam#2765).
    fn inverted_span(&self) -> Option<gam_solve::estimate::reml::reml_outer_engine::InvertedSpan> {
        self.inner.inverted_span()
    }

    /// Always the inner backend's, skip list or not (gam#979).
    ///
    /// This wrapper exists to serve a precomputed list of FIRST-ORDER TRACES,
    /// and `as_exact_dense_spectral` above is gated because the eigenbasis
    /// batch route computes traces and would walk straight past that list. A
    /// dense stationarity curvature computes no trace and cannot bypass
    /// anything: its one consumer is `try_tangent_projected_evaluate`, which
    /// needs `Z' M Z` for the mode response at an ACTIVE-CONSTRAINT iterate.
    ///
    /// Refusing it there does not fall back to something slower — it refuses
    /// the whole trial point as infeasible. On the large-scale CTN
    /// preprocessor the cone constraints are active at nearly every trial
    /// point, so the outer κ search burned entire BFGS restarts on probes
    /// declined for a capability the backend underneath this wrapper has.
    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        self.inner.assemble_h_dense_for_tangent_projection()
    }

    fn trace_hinv_operator(&self, op: &dyn HyperOperator) -> f64 {
        self.inner.trace_hinv_operator(op)
    }

    fn solve(&self, rhs: &Array1<f64>) -> Array1<f64> {
        self.inner.solve(rhs)
    }

    fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64> {
        self.inner.solve_multi(rhs)
    }

    fn trace_hinv_product_cross(&self, a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        self.inner.trace_hinv_product_cross(a, b)
    }

    fn trace_hinv_matrix_operator_cross(
        &self,
        matrix: &Array2<f64>,
        op: &dyn HyperOperator,
    ) -> f64 {
        self.inner.trace_hinv_matrix_operator_cross(matrix, op)
    }

    fn trace_hinv_operator_cross(
        &self,
        left: &dyn HyperOperator,
        right: &dyn HyperOperator,
    ) -> f64 {
        self.inner.trace_hinv_operator_cross(left, right)
    }

    fn trace_logdet_gradient(&self, a: &Array2<f64>) -> f64 {
        if self.consume_first_order_trace() {
            0.0
        } else {
            self.inner.trace_logdet_gradient(a)
        }
    }

    fn xt_logdet_kernel_x_diagonal(&self, x: &DesignMatrix) -> Array1<f64> {
        self.inner.xt_logdet_kernel_x_diagonal(x)
    }

    fn trace_logdet_operator(&self, op: &dyn HyperOperator) -> f64 {
        if self.consume_first_order_trace() {
            0.0
        } else {
            self.inner.trace_logdet_operator(op)
        }
    }

    fn trace_logdet_h_k(
        &self,
        a_k: &Array2<f64>,
        third_deriv_correction: Option<&Array2<f64>>,
    ) -> f64 {
        if self.consume_first_order_trace() {
            0.0
        } else {
            self.inner.trace_logdet_h_k(a_k, third_deriv_correction)
        }
    }

    fn trace_logdet_block_local(
        &self,
        block: &Array2<f64>,
        scale: f64,
        start: usize,
        end: usize,
    ) -> f64 {
        if self.consume_first_order_trace() {
            0.0
        } else {
            self.inner
                .trace_logdet_block_local(block, scale, start, end)
        }
    }

    fn trace_logdet_hessian_cross(&self, h_i: &Array2<f64>, h_j: &Array2<f64>) -> f64 {
        self.inner.trace_logdet_hessian_cross(h_i, h_j)
    }

    fn trace_logdet_hessian_cross_matrix_operator(
        &self,
        h_i: &Array2<f64>,
        h_j: &dyn HyperOperator,
    ) -> f64 {
        self.inner
            .trace_logdet_hessian_cross_matrix_operator(h_i, h_j)
    }

    fn trace_logdet_hessian_cross_operator(
        &self,
        h_i: &dyn HyperOperator,
        h_j: &dyn HyperOperator,
    ) -> f64 {
        self.inner.trace_logdet_hessian_cross_operator(h_i, h_j)
    }

    fn active_rank(&self) -> usize {
        self.inner.active_rank()
    }

    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn is_dense(&self) -> bool {
        self.inner.is_dense()
    }

    fn logdet_traces_match_hinv_kernel(&self) -> bool {
        self.inner.logdet_traces_match_hinv_kernel()
    }

    fn as_dense_spectral(&self) -> Option<&DenseSpectralOperator> {
        if self.first_order_skip_active() {
            None
        } else {
            self.inner.as_dense_spectral()
        }
    }
}

/// Build an `InnerSolution` from joint Hessian data and call the unified evaluator.
///
/// Bridge between the custom family's joint Hessian infrastructure and the
/// unified REML/LAML evaluator, routed through the canonical assembly module.
pub(crate) fn unified_joint_cost_gradient(
    inner: &BlockwiseInnerResult,
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
    rho: &Array1<f64>,
    beta_flat: &Array1<f64>,
    hessian_op: Arc<dyn HessianFactorization>,
    // #2612: see `build_custom_family_inner_assembly`.
    mode_response_op: Option<Arc<dyn HessianFactorization>>,
    ranges: &[(usize, usize)],
    total: usize,
    rho_curvature_scale: f64,
    hessian_logdet_correction: f64,
    penalty_subspace_trace: Option<Arc<PenaltySubspaceTrace>>,
    include_logdet_h: bool,
    include_logdet_s: bool,
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
    deriv_provider: Box<dyn HessianDerivativeProvider + '_>,
    eval_mode: EvalMode,
    ext_bundle: Option<ExtCoordBundle>,
    first_order_trace_skip: Option<Array1<f64>>,
    // Gated Tier-B Jeffreys value `Φ(β̂)`, folded into the LAML cost
    // (`cost −= Φ`) so the outer criterion matches the Φ-augmented inner
    // objective (gam#979). `None` when the term is unavailable/gated to zero.
    firth_value: Option<f64>,
) -> Result<
    (
        f64,
        Array1<f64>,
        gam_problem::HessianValue,
        [f64; 4],
        Option<Array2<f64>>,
        Option<gam_solve::estimate::reml::reml_outer_engine::InnerModeFold>,
    ),
    CustomFamilyError,
> {
    let trace_skip = first_order_trace_skip
        .as_ref()
        .map(|v| v.len() as i64)
        .unwrap_or(-1);
    let hessian_op: Arc<dyn HessianFactorization> = match first_order_trace_skip.as_ref() {
        Some(trace_values) if !trace_values.is_empty() => Arc::new(
            FirstOrderTraceSkipOperator::new(hessian_op, trace_values.len()),
        ),
        _ => hessian_op,
    };
    let (evaluator, ext_dim, joint_log_lambdas) = build_custom_family_inner_assembly(
        inner,
        specs,
        per_block,
        beta_flat,
        hessian_op,
        mode_response_op,
        ranges,
        total,
        rho_curvature_scale,
        hessian_logdet_correction,
        penalty_subspace_trace,
        include_logdet_h,
        include_logdet_s,
        options,
        rho_prior,
        deriv_provider,
        ext_bundle,
        firth_value,
    )?;
    // gam#1587: the evaluator's penalty coords are per-block coords followed by
    // the appended joint coords, so the rho slice must carry the joint λ tail
    // (`[per_block_rho ; joint_log_lambdas]`). Empty joint tail ⇒ unchanged.
    let n_joint = joint_log_lambdas.len();
    let rho_with_joint: Array1<f64> = if n_joint == 0 {
        rho.clone()
    } else {
        rho.iter()
            .copied()
            .chain(joint_log_lambdas.iter().copied())
            .collect()
    };
    let rho_slice = rho_with_joint
        .as_slice()
        .ok_or_else(|| "outer rho vector must be contiguous".to_string())?;
    let first_order_trace_correction = first_order_trace_skip.map(|trace_values| {
        // Append zero corrections for the joint coords so the correction vector
        // aligns with the extended penalty-coordinate / rho length.
        let mut gradient_correction = trace_values.mapv(|trace| 0.5 * trace);
        if n_joint > 0 {
            let mut extended = Array1::<f64>::zeros(gradient_correction.len() + n_joint);
            extended
                .slice_mut(ndarray::s![..gradient_correction.len()])
                .assign(&gradient_correction);
            gradient_correction = extended;
        }
        (0.0, gradient_correction, None)
    });
    let mut result = evaluator
        .evaluate(rho_slice, eval_mode, first_order_trace_correction)
        .map_err(|error| unified_evaluation_error(error, eval_mode, "evaluation"))?;

    let cost = result.cost;
    let criterion_components = [
        result.criterion_components.fixed_beta,
        result.criterion_components.logdet_h,
        result.criterion_components.logdet_s,
        result.criterion_components.kkt,
    ];
    let gradient_present = result.gradient.is_some();
    let gradient = result
        .gradient_for_mode(eval_mode, rho.len() + n_joint + ext_dim)
        .map_err(|reason| CustomFamilyError::TrialPointRefused { reason })?;
    log::trace!(
        "[UNIFIED-GRAD] mode={eval_mode:?} present={gradient_present} trace_skip={trace_skip} \
         |g|={:.6e} len={} n_joint={n_joint} rho_len={} ext={ext_dim}",
        gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
        gradient.len(),
        rho.len(),
    );

    let hessian = result.hessian;
    let ext_mode_response_cols = result.ext_mode_response_cols;
    let inner_mode_fold = result.inner_mode_fold;

    Ok((
        cost,
        gradient,
        hessian,
        criterion_components,
        ext_mode_response_cols,
        inner_mode_fold,
    ))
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

pub(crate) fn unified_joint_efs_eval(
    inner: &BlockwiseInnerResult,
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
    rho: &Array1<f64>,
    beta_flat: &Array1<f64>,
    hessian_op: Arc<dyn HessianFactorization>,
    ranges: &[(usize, usize)],
    total: usize,
    rho_curvature_scale: f64,
    hessian_logdet_correction: f64,
    penalty_subspace_trace: Option<Arc<PenaltySubspaceTrace>>,
    include_logdet_h: bool,
    include_logdet_s: bool,
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
    deriv_provider: Box<dyn HessianDerivativeProvider + '_>,
    ext_bundle: Option<ExtCoordBundle>,
) -> Result<gam_problem::EfsEval, CustomFamilyError> {
    let (assembly, _, joint_log_lambdas) = build_custom_family_inner_assembly(
        inner,
        specs,
        per_block,
        beta_flat,
        hessian_op,
        // The EFS screening path evaluates the Φ-less criterion, so its logdet
        // operator IS its inner objective's Hessian and the mode response has
        // nothing to separate from (#2612).
        None,
        ranges,
        total,
        rho_curvature_scale,
        hessian_logdet_correction,
        penalty_subspace_trace,
        include_logdet_h,
        include_logdet_s,
        options,
        rho_prior,
        deriv_provider,
        ext_bundle,
        // The EFS screening path evaluates the Φ-less criterion with an
        // unaugmented operator throughout; it stays self-consistent without
        // the Tier-B Firth fold.
        None,
    )?;
    // gam#1587: extend the rho slice with the joint λ tail to match the appended
    // joint penalty coords (empty for every non-joint family ⇒ unchanged).
    let rho_with_joint: Array1<f64> = if joint_log_lambdas.is_empty() {
        rho.clone()
    } else {
        rho.iter()
            .copied()
            .chain(joint_log_lambdas.iter().copied())
            .collect()
    };
    let rho_slice = rho_with_joint
        .as_slice()
        .ok_or_else(|| "outer rho vector must be contiguous".to_string())?;
    let inner_solution = assembly.build().map_err(|error| {
        unified_evaluation_error(error, EvalMode::ValueAndGradient, "EFS assembly")
    })?;
    let has_psi = inner_solution
        .ext_coords
        .iter()
        .any(|coord| !coord.is_penalty_like);
    // Always evaluate gradient: the universal-form EFS step
    // `Δρ = log(1 − 2·g_full / q_eff)` reads it directly from the cost
    // gradient slot, so out-of-band cost terms (TK, prior, Firth,
    // barrier) shift the multiplicative target through
    // their gradient contribution without needing per-augmentation
    // post-corrections.
    let eval_mode = EvalMode::ValueAndGradient;
    let result = gam_solve::estimate::reml::assembly::evaluate_solution(
        &inner_solution,
        rho_slice,
        eval_mode,
        None,
    )
    .map_err(|error| unified_evaluation_error(error, eval_mode, "EFS evaluation"))?;

    let gradient = result
        .gradient
        .as_ref()
        .ok_or_else(|| "EFS evaluation did not return the required gradient".to_string())?;
    let gradient_slice = gradient
        .as_slice()
        .ok_or_else(|| "outer gradient must be contiguous for EFS".to_string())?;

    if has_psi {
        let inner_hessian_scale =
            hessian_factorization_geometric_scale(inner_solution.hessian_op.as_ref());
        let hybrid = compute_hybrid_efs_update(&inner_solution, rho_slice, gradient_slice)?;
        Ok(gam_problem::EfsEval {
            cost: result.cost,
            steps: hybrid.steps,
            beta: Some(inner_solution.beta.clone()),
            psi_gradient: if hybrid.psi_gradient.is_empty() {
                None
            } else {
                Some(Array1::from_vec(hybrid.psi_gradient))
            },
            psi_indices: if hybrid.psi_indices.is_empty() {
                None
            } else {
                Some(hybrid.psi_indices)
            },
            inner_hessian_scale,
            consecutive_restored_incumbents: None,
        })
    } else {
        let inner_hessian_scale =
            hessian_factorization_geometric_scale(inner_solution.hessian_op.as_ref());
        Ok(gam_problem::EfsEval {
            cost: result.cost,
            steps: compute_efs_update(&inner_solution, rho_slice, gradient_slice)?,
            beta: Some(inner_solution.beta.clone()),
            psi_gradient: None,
            psi_indices: None,
            inner_hessian_scale,
            consecutive_restored_incumbents: None,
        })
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

/// How much a criterion with `½·log|M|₊` from `operator` lacks because `operator` lost
/// directions of `M = H + scale·(H_Φ + S_λ)` ([`full_logdet`]).
///
/// `None` when that cannot be said: `M` has a direction nothing determines, or is no
/// minimum's Hessian, or the mode is `constrained`. The constrained Laplace term then takes
/// its determinant on another matrix with no rank rule, where a lost direction enters as
/// rounding noise.
fn logdet_shortfall(
    operator: &dyn HessianFactorization,
    constrained: bool,
    h_joint_unpen: &JointHessianSource,
    jeffreys: Option<&Array2<f64>>,
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
    ranges: &[(usize, usize)],
    joint_penalties: Option<&gam_problem::JointPenaltyBundle>,
    scale: f64,
) -> Result<Option<CriterionShortfall>, CustomFamilyError> {
    if operator.active_rank() == operator.dim() {
        return Ok(Some(CriterionShortfall::NONE));
    }
    if constrained {
        return Ok(None);
    }
    let mut curvature = materialize_joint_hessian_source(
        h_joint_unpen,
        operator.dim(),
        "directions a log-determinant lost",
    )?;
    if let Some(hphi) = jeffreys {
        curvature.scaled_add(scale, hphi);
    }
    let mut terms = Vec::new();
    for (b, spec) in specs.iter().enumerate() {
        let (_, block) = crate::blockwise_solve::block_penalty_roots(b, spec, &per_block[b])?;
        terms.extend(block.into_iter().map(|term| (ranges[b].0 + term.columns.start, term)));
    }
    let mut roots: Vec<WeightedRoot<'_>> = terms
        .iter()
        .map(|(start, term)| WeightedRoot {
            lambda: scale * term.lambda,
            root: term.root.as_ref(),
            start: *start,
        })
        .collect();
    if let Some(bundle) = joint_penalties {
        roots.extend(bundle.roots().iter().zip(bundle.log_lambdas()).map(
            |(root, log_lambda)| WeightedRoot { lambda: scale * log_lambda.exp(), root, start: 0 },
        ));
    }
    symmetrize_dense_in_place(&mut curvature);
    Ok(full_logdet(&curvature, &roots).map(|full| CriterionShortfall {
        amount: 0.5 * (full.value - operator.logdet()),
        error: 0.5 * full.error,
    }))
}

/// Shared implementation for the joint exact-Newton and surrogate outer paths.
///
/// Both paths differ only in:
/// - how the joint Hessian source is obtained (exact vs surrogate family methods)
/// - the closure for computing `D_β H_L[v]` (`compute_dh`)
/// - the closure for computing D²_β H_L[u, v] (`compute_d2h`)
/// - whether a tangent-basis projection is applied to the mode inverse
///
/// This function encapsulates all shared logic: penalty assembly, mode inverse
/// computation, precomputation of joint corrections + second-order traces, and
/// routing through `unified_joint_cost_gradient`.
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

fn completion_curvature_ablated(term: CompletionCurvatureAblation) -> bool {
    COMPLETION_CURVATURE_ABLATION.load(std::sync::atomic::Ordering::SeqCst) == term.code()
}

pub(crate) fn joint_outer_evaluate(
    inner: &BlockwiseInnerResult,
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
    rho: &Array1<f64>,
    beta_flat: &Array1<f64>,
    h_joint_unpen: JointHessianSource,
    ranges: &[(usize, usize)],
    total: usize,
    rho_curvature_scale: f64,
    hessian_logdet_correction: f64,
    include_logdet_h: bool,
    include_logdet_s: bool,
    project_hessian_logdet: bool,
    // Whether an explicit ψ coordinate of this evaluation moves the Jeffreys
    // completion (gam#2930). A property of the family and its hyper layout, the
    // same for every `eval_mode`: see `completion_priced` below.
    completion_moves_with_psi: bool,
    eval_mode: EvalMode,
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
    pseudo_logdet_mode: PseudoLogdetMode,
    compute_dh: &DriftDerivFn<'_>,
    compute_dh_many: Option<&DriftDerivManyFn<'_>>,
    compute_d2h: &DriftSecondDerivFn<'_>,
    compute_d2h_many: Option<&DriftSecondDerivManyFn<'_>>,
    owned_compute_dh: Option<
        Arc<dyn Fn(&Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError> + Send + Sync>,
    >,
    owned_compute_dh_many: Option<
        Arc<dyn Fn(&[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError> + Send + Sync>,
    >,
    owned_compute_d2h: Option<
        Arc<
            dyn Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError>
                + Send
                + Sync,
        >,
    >,
    owned_compute_d2h_many: Option<
        Arc<
            dyn Fn(&[(Array1<f64>, Array1<f64>)]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError>
                + Send
                + Sync,
        >,
    >,
    // The outer Hessian's second-order correction traces from the workspace's
    // row kernels (gam#2922), paired with the owned closures above.
    owned_second_correction_traces: Option<Arc<DriftSecondCorrectionTracesFn>>,
    ext_bundle: Option<ExtCoordBundle>,
    first_order_trace_skip: Option<Array1<f64>>,
    batched_outer_hessian_operator: Option<Arc<dyn gam_problem::HessianOperator>>,
    // Universal under-identification robustness (always armed when the family can
    // expose an exact joint Hessian). The
    // outer REML logdet AND its trace derivatives must run on the same
    // Jeffreys-augmented Hessian `H + S_λ + H_Φ` the inner Newton converged on,
    // or the LAML value and its analytic gradient describe different objectives.
    // Folding `H_Φ` into the operator's matvec augments the inverse/logdet, but is
    // NOT by itself sufficient: `H_Φ` depends on ρ THROUGH β̂, so the trace
    // contraction also needs its mode-response drift `D_β H_Φ[v_k]` — supplied
    // separately via `jeffreys_hphi_drift` and folded into the first-order trace
    // by `JeffreysHphiAwareJointDerivatives`. `None` means this evaluation has
    // no active Jeffreys curvature (empty system, unavailable exact derivatives,
    // or the conditioning gate proved the term zero), not a user-selected
    // robustness-off mode.
    // Gated Jeffreys VALUE `Φ(β̂)` paired with the divided-difference curvature
    // `H_Φ` and its (optional) second-order completion, all from the same term
    // evaluation. The value is folded into the LAML cost (`cost −= Φ`) so the
    // outer criterion is the Laplace approximation of the SAME Firth-augmented
    // objective the inner Newton converged on. The completion is folded into
    // the mode-response operator, and into the criterion when the family
    // supplies its β-drifts (see `custom_family_outer_jeffreys_hphi`) (gam#979,
    // gam#2894).
    robust_jeffreys_phi_hphi: Option<(f64, Array2<f64>, Option<Array2<f64>>)>,
    // Companion mode-response drift `D_β H_Φ[δβ]` for the outer gradient's trace
    // identity. `Some` exactly when `robust_jeffreys_phi_hphi` is `Some` (same
    // under-identified span); installing it wraps the derivative provider so the
    // first-order trace gains the `½ tr[(H+S_λ+H_Φ)⁻¹ D_β H_Φ[v_k]]` term that
    // makes the analytic gradient match the augmented objective. `None` ⇒ the
    // provider is used unwrapped.
    jeffreys_hphi_drift: Option<JeffreysHphiDriftBatchFn>,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let (robust_jeffreys_phi, robust_jeffreys_hphi, robust_jeffreys_completion): (
        Option<f64>,
        Option<Array2<f64>>,
        Option<Array2<f64>>,
    ) = match robust_jeffreys_phi_hphi {
        Some((phi, hphi, completion)) => (Some(phi), Some(hphi), completion),
        None => (None, None, None),
    };
    // Mode-response operator curvature: the divided-difference `H_Φ` PLUS its
    // second-order completion when available — the TRUE Hessian of the
    // Φ-augmented inner objective, which is what `v_k = ∂β̂/∂ρ_k` solves
    // against. The logdet VALUE and its trace kernel keep the bare `H_Φ`
    // unless the projected criterion prices the completion together with its
    // β-drifts (gam#2894); see `custom_family_outer_jeffreys_hphi`.
    //
    // #2765: the log-determinant operator must NEVER carry a term whose drift
    // the gradient cannot produce — on ANY route, not merely on the routes that
    // happen to hand the scalar to a different object.
    //
    // The completion was folded into `hessian_op` whenever the projected-logdet
    // route was going to own the value and the traces, on the reasoning that
    // the operator is then used only for solves and its `logdet()` cancels
    // exactly against `projected_logdet − hessian_op.logdet()`. That reasoning
    // is sound and it is also a PRECONDITION a downstream lane can invalidate,
    // which is what happens on an active inequality face: the tangent-projected
    // evaluator drops the projected kernel (correctly — a p-space subspace
    // kernel does not act on an m-dimensional face) and takes its determinant
    // from `hessian_op`'s dense assembly directly. The completion is then in
    // the VALUE with nothing to differentiate it, and the outer gradient is
    // short by `½tr(K · D_β[completion][v])` — a third directional derivative
    // no family exposes, so the term is not merely missing but unobtainable.
    // Measured on #2765 as the residual `logdet_h` gap after the correction
    // pairing was fixed: 4.4% on both ρ coordinates, identical to four digits,
    // and linear in `v` exactly as `D_β[·][v]` must be.
    //
    // So the completion goes to the IFT operator unconditionally, which is the
    // #2612 separation applied as an invariant instead of as a route-dependent
    // convenience. `hessian_op` is the value/trace object everywhere, and no
    // later lane can make it one by surprise.

    // The IFT operator differentiates the SELECTED INNER STATIONARITY system.
    // Its curvature is therefore the complete coefficient Hessian
    //
    //     M_true = H + S_λ + H_Φ + completion,
    //
    // not the divided-difference `H_Φ` used by the deliberately distinct
    // projected-logdet value/trace kernel. Whether `H_Φ + completion` is PSD
    // in isolation is irrelevant: an additive component of a valid Hessian may
    // be indefinite, and replacing it because of that changes `dβ̂/dθ`.
    // gam#2460 measured exactly that desynchronization on the selected Matérn
    // profile (6.0% / 22.1% coefficient-response error). The full penalized
    // operator below is the object whose solve decides the mode response.
    //
    // When no projected logdet owns the scalar criterion, `hessian_op` remains
    // the value/trace object and completion stays out: introducing it there
    // without its third-order drift would define a different scalar. Under the
    // projected route, however, the scalar and IFT kernels are already separate,
    // so every available completion belongs in the IFT operator unconditionally.
    let robust_jeffreys_hphi_for_operator: Option<Array2<f64>> = robust_jeffreys_hphi.clone();
    // Pre-scale the outer-REML Jeffreys curvature into the same rescaled space as
    // the penalties so the projected-logdet path and the operator agree. `None`
    // (flag OFF / no under-identified span) keeps the released outer REML exact.
    let scaled_robust_jeffreys_hphi: Option<Array2<f64>> = robust_jeffreys_hphi
        .as_ref()
        .map(|hphi| hphi.mapv(|value| rho_curvature_scale * value));

    // gam#2894 (option A). The projected route owns the scalar criterion and its traces, so
    // it prices `½·log|Zᵀ M Z|₊` on the inner mode's active face (`Z = I` when no row is
    // active). `M` carries the complete Jeffreys curvature `H_Φ + completion` when the family
    // supplies the completion's β-drifts, so the value, its traces and the mode response all
    // read `M_true`.
    //
    // gam#2930: that holds in every eval mode, whether or not a ψ coordinate moves the
    // completion. The rule it replaces kept `M_DD` where ψ moved the completion and read that
    // from whether this call had built the ψ completion action, which only a Hessian request
    // does: value screening and gradients priced `M_true`, the outer Hessian `M_DD`, and seed
    // validation refused every covariate-bearing constant-slope survival fit. `M_DD` is also
    // the curvature whose smallest eigenvalue crosses zero near survival optima (#2894). A
    // gradient of the `M_true` criterion adds the completion's explicit derivative
    // `∂C/∂ψ|_β` to each ψ coordinate's drift below. Its ψψ and ρψ curvature adds
    // `∂²C/∂ψ∂ψ|_β` to each ψ pair's drift and `∂_ψ D_β C[v]` to the fixed-drift derivative where
    // the workspace contracts every ψ-moved trace Hessian; elsewhere a Hessian request on such a
    // criterion is refused, and the fit declares no outer Hessian.
    // gam#2765: where the constrained Laplace term prices the criterion, its log-determinant is
    // taken on Λ = M + AᵀT̃A, which is positive definite and of full rank at a strict cone
    // minimum. A kept-spectrum projected determinant beside it would be a SECOND rule for the
    // same quantity — the rule whose penalty-rank floor silently dropped `M`'s material negative
    // eigenvalues (gam#3303) — so it is off wherever the term is on, exactly as `face_tangent` is.
    let projected_criterion = project_hessian_logdet
        && include_logdet_h
        && include_logdet_s
        && pseudo_logdet_mode == PseudoLogdetMode::Smooth
        && inner.cone_normalizer.is_none();
    let completion_priced = projected_criterion
        && robust_jeffreys_completion.is_some()
        && jeffreys_hphi_drift.as_ref().is_some_and(|drift| {
            drift.completion_first.is_some() && drift.completion_second.is_some()
        });
    let mut ext_bundle = ext_bundle;
    let mut completion_psi_partials: Vec<Array2<f64>> = Vec::new();
    if completion_priced && completion_moves_with_psi {
        let curvature_served = ext_bundle.as_ref().is_some_and(|bundle| {
            bundle.completion_psi_pair.is_some() && bundle.completion_beta_psi.is_some()
        });
        if eval_mode == EvalMode::ValueGradientHessian && !curvature_served {
            return Err(CustomFamilyError::UnsupportedConfiguration {
                reason: "the outer Hessian of a criterion that prices a psi-moving Jeffreys \
                         completion needs the completion's second psi partial and its mixed \
                         psi-beta drift, which this frame's workspace does not contract (gam#2930)"
                    .to_string(),
            });
        }
        if let Some(bundle) = ext_bundle.as_mut() {
            let completion_psi_partial = bundle.completion_psi_partial.clone().ok_or_else(|| {
                CustomFamilyError::trial_point(
                    "a criterion that prices a psi-moving Jeffreys completion requires the \
                     completion's explicit psi derivative (gam#2930)",
                )
            })?;
            for (psi, coord) in bundle.coords.iter_mut().enumerate() {
                let partial = completion_psi_partial(psi)?;
                if partial.dim() != (total, total) {
                    return Err(CustomFamilyError::trial_point(format!(
                        "the Jeffreys completion's psi partial for axis {psi} has shape {:?}, \
                         expected ({total}, {total}) (gam#2930)",
                        partial.dim()
                    )));
                }
                let partial = (&partial + &partial.t()).mapv(|value| 0.5 * value);
                match coord.drift.dense.as_mut() {
                    Some(dense) => *dense += &partial,
                    None => coord.drift.dense = Some(partial.clone()),
                }
                completion_psi_partials.push(partial);
            }
            if eval_mode == EvalMode::ValueGradientHessian
                && let (Some(pair), Some(beta_psi)) = (
                    bundle.completion_psi_pair.clone(),
                    bundle.completion_beta_psi.clone(),
                )
            {
                if !completion_curvature_ablated(CompletionCurvatureAblation::PsiPair)
                    && let Some(inner_pair) = bundle.ext_ext_fn.take()
                {
                    bundle.ext_ext_fn = Some(Box::new(move |psi_i: usize, psi_j: usize| {
                        let mut pair_terms = inner_pair(psi_i, psi_j)?;
                        let completion = pair(psi_i, psi_j)?;
                        let completion = (&completion + &completion.t()).mapv(|value| 0.5 * value);
                        if pair_terms.b_mat.dim() == completion.dim() {
                            pair_terms.b_mat += &completion;
                        } else {
                            pair_terms.b_operator = Some(Arc::new(CompositeHyperOperator {
                                dim_hint: completion.nrows(),
                                dense: Some(completion),
                                operators: pair_terms.b_operator.into_iter().collect(),
                            }));
                        }
                        Ok(pair_terms)
                    })
                        as Box<
                            dyn Fn(usize, usize) -> Result<HyperCoordPair, CustomFamilyError>
                                + Send
                                + Sync,
                        >);
                }
                if !completion_curvature_ablated(CompletionCurvatureAblation::BetaPsi) {
                    let inner_drift = bundle.drift_fn.take();
                    bundle.drift_fn = Some(Box::new(move |psi: usize, direction: &Array1<f64>| {
                        let completion = beta_psi(psi, direction).map_err(|error| error.to_string())?;
                        let inner = match inner_drift.as_ref() {
                            Some(drift) => drift(psi, direction)?,
                            None => None,
                        };
                        Ok(Some(match inner {
                            Some(DriftDerivResult::Dense(matrix)) => DriftDerivResult::Dense(matrix + completion),
                            Some(DriftDerivResult::Operator(operator)) => {
                                DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                                    dim_hint: completion.nrows(),
                                    dense: Some(completion),
                                    operators: vec![operator],
                                }))
                            }
                            None => DriftDerivResult::Dense(completion),
                        }))
                    }) as FixedDriftDerivFn);
                }
                // The direction-contracted ψψ hook carries no completion terms, so the per-pair
                // assembly above owns this criterion's ψψ curvature.
                bundle.contracted_psi_fn = None;
            }
        }
    }
    let scaled_criterion_jeffreys: Option<Array2<f64>> =
        match (robust_jeffreys_hphi.as_ref(), robust_jeffreys_completion.as_ref()) {
            (Some(hphi), Some(completion)) if completion_priced => {
                Some((hphi + completion).mapv(|value| rho_curvature_scale * value))
            }
            _ => scaled_robust_jeffreys_hphi,
        };
    // gam#2765: a mode whose constraints the constrained Laplace term integrates prices its
    // log-determinant over the full space, and the term carries the truncation; a face
    // determinant would drop the pinned directions a second time.
    let face_tangent = if inner.cone_normalizer.is_some() {
        None
    } else {
        criterion_face_tangent(inner)?
    };

    // Build derivative provider from the caller-supplied closures.
    let base_provider_box: Box<dyn HessianDerivativeProvider + '_> =
        if let (Some(owned_dh), Some(owned_d2h)) = (owned_compute_dh, owned_compute_d2h) {
            Box::new(OwnedJointDerivProvider {
                compute_dh: owned_dh,
                compute_dh_many: owned_compute_dh_many,
                compute_d2h: owned_d2h,
                compute_d2h_many: owned_compute_d2h_many,
                second_correction_traces: owned_second_correction_traces,
                family_outer_hessian_operator: batched_outer_hessian_operator.clone(),
            })
        } else {
            Box::new(BorrowedJointDerivProvider {
                compute_dh,
                compute_dh_many,
                compute_d2h,
                compute_d2h_many,
                family_outer_hessian_operator: batched_outer_hessian_operator.clone(),
            })
        };

    // Install the Jeffreys-`H_Φ` mode-response drift on top of the likelihood
    // drift whenever the Jeffreys term is active. This is the term that makes the
    // analytic outer gradient match the augmented objective `½ log|H+S_λ+H_Φ|`;
    // without it the gradient omits `D_β H_Φ[v_k]` and the line search / KKT
    // certification drifts in exactly the near-separating regime this machinery
    // exists for. `None` ⇒ provider used unwrapped (byte-identical released path).
    let provider_box: Box<dyn HessianDerivativeProvider + '_> = match jeffreys_hphi_drift {
        Some(mut drift) => {
            if !completion_priced {
                drift.completion_first = None;
                drift.completion_second = None;
            }
            drift.completion_psi = ext_bundle.as_ref().and_then(|bundle| bundle.completion_psi.clone());
            drift.response_scale = rho_curvature_scale;
            // gam#2765: without a completion the stationarity operator is the log-determinant
            // operator, so no right-hand-side correction exists.
            drift.completion_present = robust_jeffreys_completion.is_some();
            Box::new(JeffreysHphiAwareJointDerivatives::new(
            base_provider_box,
            drift,
            total,
        ))},
        None => base_provider_box,
    };

    let scaled_s_lambdas: Vec<Array2<f64>> = inner
        .s_lambdas
        .iter()
        .map(|matrix| {
            if rho_curvature_scale == 1.0 {
                matrix.clone()
            } else {
                matrix.mapv(|value| rho_curvature_scale * value)
            }
        })
        .collect();

    // gam#1587: the reconstructed outer `H_pen = H + S_λ` operator below adds
    // only the per-block `scaled_s_lambdas`. When a full-width joint penalty is
    // active (the centered `M⊗S_t` multinomial smoothing), its
    // `rho_curvature_scale · Σ_t λ_t S_joint_t` must ALSO be folded in, or the
    // LAML `log|H_pen|` and the trace kernel `K = H_pen⁻¹` disagree with the
    // inner-converged penalized Hessian (which DID include it). Precompute the
    // dense scaled joint penalty once (`total × total`); `None` for every family
    // without joint penalties keeps every operator path byte-identical.
    let scaled_joint_penalty: Option<Array2<f64>> =
        options.joint_penalties.as_deref().and_then(|bundle| {
            if bundle.is_empty() {
                return None;
            }
            let mut matrix = Array2::<f64>::zeros((total, total));
            bundle.add_to_matrix(&mut matrix);
            if rho_curvature_scale != 1.0 {
                matrix.mapv_inplace(|value| rho_curvature_scale * value);
            }
            Some(matrix)
        });

    // Assemble `H_unpen + S_λ + scale · J` for a caller-chosen Jeffreys curvature
    // `J`. Everything except `J` is fixed for this evaluation point, so the two
    // objects the outer criterion needs — the logdet/trace object (`J = H_Φ`) and
    // the IFT mode-response object (`J = H_Φ + completion`, the TRUE Hessian of
    // the Φ-augmented inner objective) — differ only in that argument.
    //
    // Reuse the assembled operator (and its lazily-built spectral factorization)
    // when an earlier eval assembled exactly this matrix (the BFGS
    // Value→ValueAndGradient pair and repeated line-search probes). The cache is
    // keyed on the assembled matrix itself, which includes `J`, so the two
    // objects never collide and a hit is the operator a fresh build would
    // return. See `AssembledOperatorCache`.
    let assemble_operator = |jeffreys_for_operator: Option<&Array2<f64>>| -> Result<
        Arc<dyn HessianFactorization>,
        CustomFamilyError,
    > {
        let mut j_for_traces = materialize_joint_hessian_source(
            &h_joint_unpen,
            total,
            "joint exact-newton Hessian materialization",
        )?;
        add_joint_penalty_to_matrix(&mut j_for_traces, ranges, &scaled_s_lambdas, 0.0, None);
        if let Some(joint) = scaled_joint_penalty.as_ref() {
            j_for_traces += joint;
        }
        if let Some(hphi) = jeffreys_for_operator {
            j_for_traces.scaled_add(rho_curvature_scale, hphi);
        }
        // gam#1395/#1854: `BlockCoupledOperator::from_joint_hessian_with_mode`
        // eigendecomposes via `eigh(Side::Lower)`, which reads ONLY the lower
        // triangle and assumes the input is already symmetric. The assembled
        // `H_unpen + S_λ + scale·H_Φ` is symmetric in exact arithmetic, but
        // reduction-order f.p. noise desyncs mirror entries — and on the
        // multinomial Firth/Jeffreys path the divided-difference `H_Φ` (plus
        // its second-order completion) carries an `O(1e10)` curvature scale in
        // the near-separation regime, so that asymmetry is large enough that
        // reading the raw lower triangle yields a materially different spectrum
        // (and logdet) than the symmetrized matrix. Symmetrize so the operator
        // realizes the penalized joint Hessian its logdet is meant to price.
        symmetrize_dense_in_place(&mut j_for_traces);
        assembled_joint_operator(j_for_traces, pseudo_logdet_mode)
    };

    let hessian_op = assemble_operator(robust_jeffreys_hphi_for_operator.as_ref())?;

    // THE IFT OPERATOR IS NOT THE LOGDET OPERATOR (#2612).
    //
    // `v_k = ∂β̂/∂ρ_k` is a property of the inner stationarity system, so it
    // solves against `M_true = H + S_λ + H_Φ + completion` — the exact Hessian
    // of the Φ-augmented objective the inner Newton converged on. The logdet
    // VALUE and its trace kernel must instead share ONE object whose β-drift the
    // provider supplies: `M_true` on the active face when the family supplies the
    // completion's drifts (gam#2894), and the divided-difference
    // `M_DD = H + S_λ + H_Φ` otherwise.
    //
    // Under the projected/`Smooth` route those two roles are ALREADY separate —
    // the projected kernel owns the value and the traces, so `hessian_op` is
    // free to carry the completion, which is what `completion_in_operator`
    // arranges. Under every other route (`PseudoLogdetMode::PositiveDefinite`,
    // which is what the multinomial declares) `hessian_op` is the value/trace
    // object, so the completion cannot go into it — and before this the mode
    // response silently borrowed that same object and solved on `M_DD`.
    //
    // `v_k` reaches the outer gradient through the drift trace
    // `½ tr(M_DD⁻¹ D_β M_DD[v_k])`, so a `v_k` from the wrong operator makes the
    // analytic gradient the derivative of a DIFFERENT function than the value —
    // measured on the penguins arm as up to 150% relative error with the sign
    // wrong on three coordinates, which is what dropped the Jeffreys-armed refit
    // into `line_search=StepSizeTooSmall` and refused the fit.
    //
    // So build the second object when, and only when, the completion exists and
    // is not already in `hessian_op`. `None` everywhere else keeps every other
    // family and every clean fit byte-identical: no completion (or no Jeffreys
    // term at all) means `M_true == M_DD` and there is nothing to separate.
    let mode_response_op: Option<Arc<dyn HessianFactorization>> = match (
        robust_jeffreys_hphi.as_ref(),
        robust_jeffreys_completion.as_ref(),
    ) {
        (Some(hphi), Some(completion)) => Some(assemble_operator(Some(&(hphi + completion)))?),
        _ => None,
    };

    // The pseudo-log-determinant this route installs and the kernel that
    // differentiates it are ONE object (#2765): the correction rides on the
    // kernel, so a consumer that declines the kernel cannot inherit a corrected
    // value it has no derivative for. That also removes the collapse the
    // `joint_penalty` doc above warns about — when the route yields no kernel
    // (`rank == 0`, or every eigenpair below threshold) the old code still
    // applied `0 − hop.logdet()` and silently deleted `½log|H_pen|` from the
    // cost while the gradient kept its `½tr(H⁻¹∂H)` derivative.
    let penalty_subspace_trace = if projected_criterion {
        let (projected_logdet, kernel) = joint_penalty_subspace_trace_parts(
            &h_joint_unpen,
            ranges,
            &scaled_s_lambdas,
            total,
            0.0,
            scaled_criterion_jeffreys.as_ref(),
            scaled_joint_penalty.as_ref(),
            face_tangent.as_ref(),
        )?;
        kernel.map(|mut kernel| {
            kernel.logdet_correction = projected_logdet - hessian_op.logdet();
            log::trace!(
                "[OUTER hessian-route] joint penalty subspace trace installed correction={:.6e}",
                kernel.logdet_correction
            );
            Arc::new(kernel)
        })
    } else {
        None
    };
    if let Some(kernel) = penalty_subspace_trace.as_ref() {
        for (psi, partial) in completion_psi_partials.iter().enumerate() {
            log::debug!(
                "[2930-COMPLETION-PSI] psi={psi} half_trace={:.6e}",
                0.5 * rho_curvature_scale * kernel.trace_projected_logdet(partial)
            );
        }
    }

    // gam#1587/#561: `unified_joint_cost_gradient` appends one coordinate per
    // full-width joint penalty (the centered `M⊗S_t` multinomial penalty) AFTER
    // the per-block ρ coordinates — the returned gradient/Hessian have length
    // `rho.len() + n_joint + ext`. The dimension contract validated below was
    // written before #1587 and omitted `n_joint`, so for any family whose
    // smoothing rides ENTIRELY on joint penalties (multinomial: per-block
    // penalties are emptied, so `rho.len() == 0`) every outer ρ-evaluation
    // returned a length-`n_joint` gradient against an `expected == 0` and was
    // rejected at startup validation — silently killing the entire REML/LAML
    // smoothing-parameter search (λ pinned at its seed, EDF near-unpenalized).
    // Count the joint coordinates so the contract matches the gradient the
    // evaluator actually produces.
    let n_joint = options
        .joint_penalties
        .as_deref()
        .map(|bundle| bundle.len())
        .unwrap_or(0);
    let expected_theta_dim = rho.len()
        + n_joint
        + ext_bundle
            .as_ref()
            .map(|bundle| bundle.coords.len())
            .unwrap_or(0);
    let has_penalty_subspace_trace = penalty_subspace_trace.is_some();
    // A projected criterion that yields no kernel keeps rank zero (#2765).
    let criterion_rank = projected_criterion.then(|| {
        penalty_subspace_trace
            .as_ref()
            .map_or(0, |kernel| kernel.h_proj_inverse.nrows())
    });
    let shortfall = match criterion_rank {
        _ if !include_logdet_h => Some(CriterionShortfall::NONE),
        // What a projected determinant dropped is not measured.
        Some(rank) => (rank == face_tangent.as_ref().map_or(total, |tangent| tangent.ncols()))
            .then_some(CriterionShortfall::NONE),
        None => logdet_shortfall(
            hessian_op.as_ref(),
            inner.cone_normalizer.is_some(),
            &h_joint_unpen,
            robust_jeffreys_hphi_for_operator.as_ref(),
            specs,
            per_block,
            ranges,
            options.joint_penalties.as_deref(),
            rho_curvature_scale,
        )?,
    };

    // Option C: when the caller already has the batched first-order
    // logdet traces, let the unified VGH path keep all mode-response,
    // second-order, and Hessian work, but short-circuit only the
    // soon-discarded first-order trace calls. The projected-subspace
    // trace path is left untouched because the Hessian shares that
    // kernel and it is not routed through HessianFactorization trace methods.
    // Bind the gating flag before `penalty_subspace_trace` is consumed by
    // the call below so the trace-skip choice does not depend on a moved
    // value (was: `if penalty_subspace_trace.is_none()` evaluated AFTER
    // the trace had already been forwarded to `unified_joint_cost_gradient`).
    let first_order_trace_skip = if penalty_subspace_trace.is_none() {
        first_order_trace_skip
    } else {
        None
    };
    // The ψ coordinates' fixed-β inner-gradient scores `g_j = ∂_{ψ_j} ∇_β F`,
    // read BEFORE the bundle is rescaled by `rho_curvature_scale`: the
    // unified evaluator sees `c·g_j` against `c·H`, while the reported
    // conditional covariance and the ρ scores `λ_k S_k β̂` live in the natural
    // frame, where `∂β̂/∂ψ_j = −H⁻¹ g_j` (#2677).
    if let Some(bundle) = ext_bundle.as_ref()
        && let Some(coord) = bundle.coords.iter().find(|coord| coord.g.len() != total)
    {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "joint outer evaluation received a psi score of length {}, expected {total}",
                coord.g.len()
            ),
        });
    }
    let psi_scores = ext_bundle.as_ref().map(|bundle| {
        let mut scores = Array2::<f64>::zeros((total, bundle.coords.len()));
        for (column, coord) in bundle.coords.iter().enumerate() {
            scores.column_mut(column).assign(&coord.g);
        }
        scores
    });
    let (
        objective,
        grad,
        outer_hessian,
        criterion_components,
        ext_mode_response_cols,
        inner_mode_fold,
    ) = unified_joint_cost_gradient(
            inner,
            specs,
            per_block,
            rho,
            beta_flat,
            hessian_op,
            mode_response_op,
            ranges,
            total,
            rho_curvature_scale,
            hessian_logdet_correction,
            penalty_subspace_trace,
            include_logdet_h,
            include_logdet_s,
            options,
            rho_prior,
            provider_box,
            eval_mode,
            ext_bundle.map(|bundle| bundle.scaled(rho_curvature_scale)),
            // Option C: when the caller already has the batched first-order
            // logdet traces, let the unified VGH path keep all mode-response,
            // second-order, and Hessian work, but short-circuit only the
            // soon-discarded first-order trace calls. The projected-subspace
            // trace path is left untouched because the Hessian shares that
            // kernel and it is not routed through HessianFactorization trace methods.
            if has_penalty_subspace_trace {
                None
            } else {
                first_order_trace_skip
            },
            robust_jeffreys_phi,
        )?;
    if !objective.is_finite() {
        log::debug!(
            "joint outer evaluation produced non-finite objective: log_likelihood={} penalty_value={} block_logdet_h={:?} block_logdet_s={:?} include_logdet_h={} include_logdet_s={} rho_curvature_scale={}",
            inner.log_likelihood,
            inner.penalty_value,
            inner.block_logdet_h,
            inner.block_logdet_s,
            include_logdet_h,
            include_logdet_s,
            rho_curvature_scale,
        );
        return Err(CustomFamilyError::NumericalFailure {
            reason: "joint outer evaluation produced a non-finite objective".to_string(),
        });
    }
    if grad.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::NumericalFailure {
            reason: "joint outer evaluation produced a non-finite gradient".to_string(),
        });
    }
    if grad.len() != expected_theta_dim {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "joint outer evaluation returned gradient length {}, expected {}",
                grad.len(),
                expected_theta_dim
            ),
        });
    }
    match &outer_hessian {
        gam_problem::HessianValue::Dense(hessian) => {
            if hessian.iter().any(|value| !value.is_finite()) {
                return Err(CustomFamilyError::NumericalFailure {
                    reason: "joint outer evaluation produced a non-finite Hessian".to_string(),
                });
            }
            if hessian.nrows() != expected_theta_dim || hessian.ncols() != expected_theta_dim {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "joint outer evaluation returned Hessian shape {}x{}, expected {}x{}",
                        hessian.nrows(),
                        hessian.ncols(),
                        expected_theta_dim,
                        expected_theta_dim
                    ),
                });
            }
        }
        gam_problem::HessianValue::Operator(op) => {
            if op.dim() != expected_theta_dim {
                return Err(CustomFamilyError::trial_point(format!(
                    "joint outer evaluation returned operator Hessian dim {}, expected {}",
                    op.dim(),
                    expected_theta_dim
                )));
            }
        }
        gam_problem::HessianValue::Unavailable => {}
    }

    let warm = ConstrainedWarmStart {
        rho: rho.clone(),
        block_beta: inner
            .block_states
            .iter()
            .map(|st| st.beta.clone())
            .collect(),
        active_sets: inner.active_sets.clone(),
        cached_inner: Some(cached_inner_mode_from_result(inner)),
    };

    Ok(OuterObjectiveEvalResult {
        objective,
        criterion_components,
        gradient: grad,
        outer_hessian,
        warm_start: warm,
        inner_converged: inner.converged,
        hyper_values: Array1::zeros(0),
        ext_mode_response_cols,
        psi_scores,
        criterion_rank,
        shortfall,
        // Only a mode SELECTION names this, and the selection happens above this assembly
        // (gam#3173): one coefficient mode priced here is its own publication.
        incumbent_mode_excess: None,
        inner_mode_fold,
        inner: inner.clone(),
    })
}

pub(crate) fn joint_outer_evaluate_efs(
    inner: &BlockwiseInnerResult,
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
    rho: &Array1<f64>,
    beta_flat: &Array1<f64>,
    h_joint_unpen: JointHessianSource,
    ranges: &[(usize, usize)],
    total: usize,
    rho_curvature_scale: f64,
    hessian_logdet_correction: f64,
    include_logdet_h: bool,
    include_logdet_s: bool,
    project_hessian_logdet: bool,
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
    pseudo_logdet_mode: PseudoLogdetMode,
    compute_dh: &DriftDerivFn<'_>,
    compute_dh_many: Option<&DriftDerivManyFn<'_>>,
    compute_d2h: &DriftSecondDerivFn<'_>,
    compute_d2h_many: Option<&DriftSecondDerivManyFn<'_>>,
    owned_compute_dh: Option<
        Arc<dyn Fn(&Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError> + Send + Sync>,
    >,
    owned_compute_dh_many: Option<
        Arc<dyn Fn(&[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError> + Send + Sync>,
    >,
    owned_compute_d2h: Option<
        Arc<
            dyn Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError>
                + Send
                + Sync,
        >,
    >,
    owned_compute_d2h_many: Option<
        Arc<
            dyn Fn(&[(Array1<f64>, Array1<f64>)]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError>
                + Send
                + Sync,
        >,
    >,
    ext_bundle: Option<ExtCoordBundle>,
) -> Result<gam_problem::EfsEval, CustomFamilyError> {
    let provider_box: Box<dyn HessianDerivativeProvider + '_> =
        if let (Some(owned_dh), Some(owned_d2h)) = (owned_compute_dh, owned_compute_d2h) {
            Box::new(OwnedJointDerivProvider {
                compute_dh: owned_dh,
                compute_dh_many: owned_compute_dh_many,
                compute_d2h: owned_d2h,
                compute_d2h_many: owned_compute_d2h_many,
                second_correction_traces: None,
                family_outer_hessian_operator: None,
            })
        } else {
            Box::new(BorrowedJointDerivProvider {
                compute_dh,
                compute_dh_many,
                compute_d2h,
                compute_d2h_many,
                family_outer_hessian_operator: None,
            })
        };

    let scaled_s_lambdas: Vec<Array2<f64>> = inner
        .s_lambdas
        .iter()
        .map(|matrix| {
            if rho_curvature_scale == 1.0 {
                matrix.clone()
            } else {
                matrix.mapv(|value| rho_curvature_scale * value)
            }
        })
        .collect();

    // gam#1587/#561: the full-width centered joint penalty must enter the EFS
    // path's operator AND its projected-logdet kernel, identically to the ARC
    // path above — otherwise the EFS step optimizes a criterion missing
    // `½log|H_pen|` (see `joint_penalty_subspace_trace_parts`). `None` for
    // every per-block-only family keeps this byte-identical.
    let scaled_joint_penalty: Option<Array2<f64>> =
        options.joint_penalties.as_deref().and_then(|bundle| {
            if bundle.is_empty() {
                return None;
            }
            let mut matrix = Array2::<f64>::zeros((total, total));
            bundle.add_to_matrix(&mut matrix);
            if rho_curvature_scale != 1.0 {
                matrix.mapv_inplace(|value| rho_curvature_scale * value);
            }
            Some(matrix)
        });

    let hessian_op: Arc<dyn HessianFactorization> = {
        let mut j_for_traces = materialize_joint_hessian_source(
            &h_joint_unpen,
            total,
            "joint exact-newton Hessian materialization for fixed-point evaluation",
        )?;
        add_joint_penalty_to_matrix(
            &mut j_for_traces,
            ranges,
            &scaled_s_lambdas,
            0.0,
            None,
        );
        if let Some(joint) = scaled_joint_penalty.as_ref() {
            j_for_traces += joint;
        }
        Arc::new(
            BlockCoupledOperator::from_joint_hessian_with_mode(&j_for_traces, pseudo_logdet_mode)
                .map_err(|e| CustomFamilyError::trial_point(format!("BlockCoupledOperator from joint Hessian: {e}")))?,
        )
    };

    // One object, as above (#2765): the corrected value rides on the kernel that
    // differentiates it.
    let penalty_subspace_trace = if project_hessian_logdet
        && include_logdet_h
        && include_logdet_s
        && pseudo_logdet_mode == PseudoLogdetMode::Smooth
    {
        let (projected_logdet, kernel) = joint_penalty_subspace_trace_parts(
            &h_joint_unpen,
            ranges,
            &scaled_s_lambdas,
            total,
            0.0,
            None,
            scaled_joint_penalty.as_ref(),
            if inner.cone_normalizer.is_some() {
                None
            } else {
                criterion_face_tangent(inner)?
            }
            .as_ref(),
        )?;
        kernel.map(|mut kernel| {
            kernel.logdet_correction = projected_logdet - hessian_op.logdet();
            log::trace!(
                "[OUTER hessian-route] joint EFS penalty subspace trace installed correction={:.6e}",
                kernel.logdet_correction
            );
            Arc::new(kernel)
        })
    } else {
        None
    };

    unified_joint_efs_eval(
        inner,
        specs,
        per_block,
        rho,
        beta_flat,
        hessian_op,
        ranges,
        total,
        rho_curvature_scale,
        hessian_logdet_correction,
        penalty_subspace_trace,
        include_logdet_h,
        include_logdet_s,
        options,
        rho_prior,
        provider_box,
        ext_bundle.map(|bundle| bundle.scaled(rho_curvature_scale)),
    )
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
    let total = ranges.last().map(|(_, end)| *end).unwrap_or(0);

    let efs_eval = {
        if let Some(joint_bundle) = build_joint_hessian_closures(
            family,
            &inner.block_states,
            specs,
            total,
            options,
            inner.joint_workspace.clone(),
            // The EFS evaluator always assembles the first-order (gradient)
            // fixed-point terms; the third-derivative directional cache is the
            // one it consumes (gam#979).
            EvalMode::ValueAndGradient,
        )? {
            let JointHessianBundle {
                source: h_joint_unpen,
                beta_flat,
                compute_dh,
                compute_dh_many,
                compute_d2h,
                compute_d2h_many,
                owned_compute_dh,
                owned_compute_dh_many,
                owned_compute_d2h,
                owned_compute_d2h_many,
                owned_second_correction_traces: _,
                rho_curvature_scale,
                hessian_logdet_correction,
            } = joint_bundle;
            joint_outer_evaluate_efs(
                &inner,
                specs,
                &per_block,
                rho,
                &beta_flat,
                h_joint_unpen,
                &ranges,
                total,
                rho_curvature_scale,
                hessian_logdet_correction,
                include_logdet_h,
                include_logdet_s,
                family.use_projected_penalty_logdet(),
                options,
                rho_prior.clone(),
                family.pseudo_logdet_mode(),
                compute_dh.as_ref(),
                compute_dh_many.as_deref(),
                compute_d2h.as_ref(),
                compute_d2h_many.as_deref(),
                owned_compute_dh,
                owned_compute_dh_many,
                owned_compute_d2h,
                owned_compute_d2h_many,
                None,
            )
        } else {
            if family.requires_joint_outer_hyper_path() {
                return Err(CustomFamilyError::trial_point(
                    "outer hyper fixed-point evaluation requires a joint exact path for this family",
                ));
            }
            if specs.len() != 1 {
                return Err(CustomFamilyError::trial_point(
                    "generic fixed-point outer fallback is only valid for single-block families; multi-block families must provide a joint outer path",
                ));
            }

            let eval = family.evaluate(&inner.block_states)?;
            let block_idx = 0;
            let spec = &specs[block_idx];
            let work = &eval.blockworking_sets[block_idx];
            let p = spec.design.ncols();
            let mut diagonal_design = None::<DesignMatrix>;
            let h_joint_unpen = match work {
                BlockWorkingSet::Diagonal {
                    working_response: _,
                    working_weights,
                }
                | BlockWorkingSet::NaturalDiagonal {
                    observed_curvature: working_weights,
                    ..
                } => with_block_geometry(
                    family,
                    &inner.block_states,
                    spec,
                    block_idx,
                    |x_dyn, _| {
                        let w = certify_finite_working_weights(working_weights)?;
                        let (xtwx, _) = weighted_normal_equations(x_dyn, w, None)?;
                        diagonal_design = Some(x_dyn.clone());
                        Ok(xtwx)
                    },
                )?,
                BlockWorkingSet::ExactNewton {
                    gradient: _,
                    hessian,
                } => {
                    if hessian.nrows() != p || hessian.ncols() != p {
                        return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                            "block {block_idx} exact-newton Hessian shape mismatch in fixed-point outer evaluation: got {}x{}, expected {}x{}",
                            hessian.nrows(),
                            hessian.ncols(),
                            p,
                            p
                        ) });
                    }
                    hessian.to_dense()
                }
            };
            let beta_flat = inner.block_states[block_idx].beta.clone();
            let compute_dh = |direction: &Array1<f64>| -> Result<Option<DriftDerivResult>, CustomFamilyError> {
                if !include_logdet_h {
                    return Ok(None);
                }
                match work {
                    BlockWorkingSet::ExactNewton { .. } => {
                        match family.exact_newton_hessian_directional_derivative(
                            &inner.block_states,
                            block_idx,
                            direction,
                        )? {
                            Some(h_exact) => {
                                Ok(Some(DriftDerivResult::Dense(symmetrized_square_matrix(
                                    h_exact,
                                    p,
                                    &format!(
                                        "block {block_idx} exact-newton dH shape mismatch in fixed-point outer evaluation"
                                    ),
                                )?)))
                            }
                            None => Err(CustomFamilyError::UnsupportedConfiguration { reason: format!(
                                "missing exact-newton dH callback for block {block_idx} while fixed-point evaluation requires H_beta term"
                            ) }),
                        }
                    }
                    BlockWorkingSet::Diagonal {
                        working_response: _,
                        working_weights,
                    }
                    | BlockWorkingSet::NaturalDiagonal {
                        observed_curvature: working_weights,
                        ..
                    } => {
                        let x_dyn = diagonal_design.as_ref().ok_or_else(|| {
                                    format!(
                                        "missing dynamic design for block {block_idx} diagonal fixed-point correction"
                                    )
                                })?;
                        let wwork = certify_finite_working_weights(working_weights)?;
                        let n = x_dyn.nrows();

                        let mut d_eta = x_dyn.matrixvectormultiply(direction);
                        let geom = family.block_geometry_directional_derivative(
                            &inner.block_states,
                            block_idx,
                            spec,
                            direction,
                        )?;
                        let mut d_design = None;
                        if let Some(geom_dir) = geom {
                            d_eta += &geom_dir.d_offset;
                            if let Some(dx) = geom_dir.d_design {
                                d_eta += &fast_av(&dx, &beta_flat);
                                d_design = Some(dx);
                            }
                        }

                        let dw = family
                                    .diagonalworking_weights_directional_derivative(
                                        &inner.block_states,
                                        block_idx,
                                        &d_eta,
                                    )?
                                    .ok_or_else(|| {
                                        format!(
                                            "missing diagonal dW callback for block {block_idx} while fixed-point evaluation requires H_beta term"
                                        )
                                    })?;
                        if dw.len() != n {
                            return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                                "block {block_idx} diagonal dW length mismatch in fixed-point outer evaluation: got {}, expected {}",
                                dw.len(),
                                n
                            ) });
                        }
                        let correction_mat = diagonal_block_hessian_drift(
                            x_dyn,
                            &dw,
                            d_design.as_ref().map(|dx| (dx, wwork)),
                        )?;
                        Ok(Some(DriftDerivResult::Dense(correction_mat)))
                    }
                }
            };
            let compute_d2h = |u: &Array1<f64>,
                               v: &Array1<f64>|
             -> Result<Option<DriftDerivResult>, CustomFamilyError> {
                if !include_logdet_h {
                    return Ok(None);
                }
                match work {
                    BlockWorkingSet::ExactNewton { .. } => {
                        match family.exact_newton_hessian_second_directional_derivative(
                            &inner.block_states,
                            block_idx,
                            u,
                            v,
                        )? {
                            Some(h_exact) => {
                                Ok(Some(DriftDerivResult::Dense(symmetrized_square_matrix(
                                    h_exact,
                                    p,
                                    &format!(
                                        "block {block_idx} exact-newton d2H shape mismatch in fixed-point outer evaluation"
                                    ),
                                )?)))
                            }
                            None => Err(CustomFamilyError::UnsupportedConfiguration { reason: format!(
                                "missing exact-newton d2H callback for block {block_idx} while fixed-point evaluation requires H_beta_beta term"
                            ) }),
                        }
                    }
                    BlockWorkingSet::Diagonal {
                        working_response: _,
                        // The diagonal d2H correction re-derives curvature through
                        // `diagonalworking_weights_second_directional_derivative`
                        // (`d2w` below), so the base working weights are unused here.
                        working_weights: _,
                    }
                    | BlockWorkingSet::NaturalDiagonal { .. } => {
                        let x_dyn = diagonal_design.as_ref().ok_or_else(|| {
                            format!(
                                "missing dynamic design for block {block_idx} diagonal fixed-point second correction"
                            )
                        })?;
                        let n = x_dyn.nrows();
                        let reject_second_order_geometry =
                            |label: &str,
                             geom: Option<BlockGeometryDirectionalDerivative>|
                             -> Result<(), CustomFamilyError> {
                                if let Some(geom_dir) = geom {
                                    let has_offset =
                                        geom_dir.d_offset.iter().any(|value| *value != 0.0);
                                    if geom_dir.d_design.is_some() || has_offset {
                                        return Err(CustomFamilyError::UnsupportedConfiguration { reason: format!(
                                            "block {block_idx} diagonal d2H requires second-order block-geometry derivatives for {label}; use an exact-newton or joint outer path"
                                        ) });
                                    }
                                }
                                Ok(())
                            };
                        reject_second_order_geometry(
                            "first direction",
                            family.block_geometry_directional_derivative(
                                &inner.block_states,
                                block_idx,
                                spec,
                                u,
                            )?,
                        )?;
                        reject_second_order_geometry(
                            "second direction",
                            family.block_geometry_directional_derivative(
                                &inner.block_states,
                                block_idx,
                                spec,
                                v,
                            )?,
                        )?;
                        let d_eta_u = x_dyn.matrixvectormultiply(u);
                        let d_eta_v = x_dyn.matrixvectormultiply(v);
                        let d2w = family
                            .diagonalworking_weights_second_directional_derivative(
                                &inner.block_states,
                                block_idx,
                                &d_eta_u,
                                &d_eta_v,
                            )?
                            .ok_or_else(|| {
                                format!(
                                    "missing diagonal d2W callback for block {block_idx} while fixed-point evaluation requires H_beta_beta term"
                                )
                            })?;
                        if d2w.len() != n {
                            return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                                "block {block_idx} diagonal d2W length mismatch in fixed-point outer evaluation: got {}, expected {}",
                                d2w.len(),
                                n
                            ) });
                        }
                        Ok(Some(DriftDerivResult::Dense(diagonal_block_hessian_drift(
                            x_dyn, &d2w, None,
                        )?)))
                    }
                }
            };
            joint_outer_evaluate_efs(
                &inner,
                specs,
                &per_block,
                rho,
                &beta_flat,
                JointHessianSource::Dense(h_joint_unpen),
                &ranges,
                total,
                1.0,
                0.0,
                include_logdet_h,
                include_logdet_s,
                family.use_projected_penalty_logdet(),
                options,
                rho_prior.clone(),
                family.pseudo_logdet_mode(),
                &compute_dh,
                None,
                &compute_d2h,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        }
    }?;

    let warm = ConstrainedWarmStart {
        rho: rho.clone(),
        block_beta: inner
            .block_states
            .iter()
            .map(|state| state.beta.clone())
            .collect(),
        active_sets: inner.active_sets.clone(),
        cached_inner: Some(cached_inner_mode_from_result(&inner)),
    };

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
/// is formed by the same functions that form the certificate's residual
/// ([`exact_newton_joint_stationarity_vector_from_gradient`] and
/// [`joint_penalty_stationarity_score`]) from the likelihood score plus `∇Φ`. Without `∇Φ` the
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
        .1
        .ok_or_else(|| CustomFamilyError::Optimization {
            context: "constrained Laplace normalizer gradient",
            reason: "the family publishes no joint likelihood gradient at the mode".to_string(),
        })?,
    };
    let mut certified_score = score;
    if family.joint_jeffreys_term_required()
        && let Some(z_joint) = build_joint_jeffreys_subspace(family, specs, &ranges)?
        && let Some((_phi, grad_phi, _hphi)) =
            custom_family_joint_jeffreys_term(family, states, specs, &ranges, &z_joint)?
    {
        certified_score += &grad_phi;
    }
    let mut gradient =
        exact_newton_joint_stationarity_vector_from_gradient(&certified_score, states, specs, &inner.s_lambdas)?;
    if let Some(joint_score) = joint_penalty_stationarity_score(options, specs, states) {
        gradient += &joint_score;
    }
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
    pub cycles: usize,
    pub converged: bool,
    /// The blockwise loop's terminal decision variables. Unlike `kkt_residual`
    /// below, this is populated whether or not the solve converged — it is the
    /// diagnostic a non-convergence refusal needs, and it is NEVER an IFT input.
    pub terminal_convergence_state: Option<gam_problem::InnerConvergenceTerminalState>,
    /// Spec name of the block carrying the largest unresolved KKT residual when
    /// the exact joint Newton route stopped without certifying, from its KKT
    /// refusal report; `None` for a certified mode and for routes that build no
    /// such report. The terminal `kkt_residual` is `None` off a converged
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
    /// outer REML/LAML scoring path. `None` when the solver path doesn't
    /// produce a typed KKT diagnostic (blockwise NR fallback, eager-stop).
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
mod first_order_trace_skip_tests {
    use super::{Arc, DenseSpectralOperator, FirstOrderTraceSkipOperator, HessianFactorization};
    use ndarray::array;

    /// gam#979: the trace-skip wrapper must not refuse a capability its inner
    /// backend has. `assemble_h_dense_for_tangent_projection` has one
    /// consumer — the active-constraint mode response — and its refusal is not
    /// a slow path but a REFUSED TRIAL POINT, which is what made the CTN
    /// preprocessor's outer search spend whole restarts on infeasible probes.
    ///
    /// The skip list itself still has to work, and `as_exact_dense_spectral`
    /// still has to be gated: that route batches traces in the eigenbasis and
    /// would walk past the list this wrapper is serving.
    #[test]
    fn the_trace_skip_still_hands_back_the_dense_stationarity_curvature_979() {
        let hessian = array![[4.0, 1.0], [1.0, 3.0]];
        let inner: Arc<dyn HessianFactorization> =
            Arc::new(DenseSpectralOperator::from_symmetric(&hessian).expect("SPD fixture"));
        let want = inner
            .assemble_h_dense_for_tangent_projection()
            .expect("the inner backend assembles its own stationarity curvature");
        // `DenseSpectralOperator` reconstructs `H` from its eigendecomposition,
        // so the round trip is exact only to accumulation order.
        for row in 0..hessian.nrows() {
            for column in 0..hessian.ncols() {
                let (got, expected) = (want[[row, column]], hessian[[row, column]]);
                assert!(
                    (got - expected).abs() <= 1.0e-12 * expected.abs().max(1.0),
                    "the fixture's own curvature is what comes back: [{row}, {column}] \
                     = {got:.17e} against {expected:.17e}"
                );
            }
        }

        let skipping = FirstOrderTraceSkipOperator::new(Arc::clone(&inner), 2);
        assert!(
            skipping.first_order_skip_active(),
            "the fixture must start with the skip list live, or the gate below is vacuous"
        );
        let got = skipping
            .assemble_h_dense_for_tangent_projection()
            .expect("a live skip list must not refuse the inner backend's curvature");
        assert_eq!(got, want);

        assert!(
            skipping.as_exact_dense_spectral().is_none(),
            "the eigenbasis batch route stays closed while the skip list is live"
        );
        assert!(skipping.consume_first_order_trace());
        assert!(skipping.consume_first_order_trace());
        assert!(!skipping.consume_first_order_trace());
        assert!(!skipping.first_order_skip_active());
        assert!(
            skipping.as_exact_dense_spectral().is_some(),
            "with the list exhausted the eigenbasis route reopens"
        );
        assert_eq!(
            skipping
                .assemble_h_dense_for_tangent_projection()
                .expect("still available once the list is exhausted"),
            want
        );
    }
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

#[cfg(test)]
mod logdet_shortfall_tests {
    use super::*;
    use ndarray::array;

    /// Two coefficients with curvature `[[2, -1], [-1, 2]]` and a penalty on their sum. The
    /// eigenvalues are `1 + 2λ` and 3, so where the heavy one hides the other the value
    /// lacks `½·ln 3`. Under a constraint that cannot be said, and a value that lost nothing
    /// lacks nothing either way.
    #[test]
    fn a_lost_direction_is_priced_and_under_a_constraint_unknown() {
        let curvature = array![[2.0, -1.0], [-1.0, 2.0]];
        let penalty = array![[1.0, 1.0], [1.0, 1.0]];
        let specs = [ParameterBlockSpec {
            name: "pair".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[
                1.0, 1.0
            ]])),
            offset: array![0.0],
            penalties: vec![PenaltyMatrix::Dense(penalty.clone())],
            nullspace_dims: vec![1],
            initial_log_lambdas: array![0.0],
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        }];
        let source = JointHessianSource::Dense(curvature.clone());
        for (rho, rank) in [(0.0_f64, 2), (40.0, 1)] {
            let operator = assembled_joint_operator(
                &curvature + &(&penalty * rho.exp()),
                PseudoLogdetMode::HardPseudo,
            )
            .expect("spectrum");
            assert_eq!(operator.active_rank(), rank, "fixture precondition at rho={rho}");
            let lacks = |constrained: bool| {
                logdet_shortfall(
                    operator.as_ref(),
                    constrained,
                    &source,
                    None,
                    &specs,
                    &[array![rho]],
                    &[(0, 2)],
                    None,
                    1.0,
                )
                .expect("a dense source")
            };
            if rank == 2 {
                assert_eq!(lacks(false), Some(CriterionShortfall::NONE));
                assert_eq!(lacks(true), Some(CriterionShortfall::NONE));
                continue;
            }
            let found = lacks(false).expect("the penalty and the curvature determine both");
            assert!(
                (found.amount - 0.5 * 3.0_f64.ln()).abs() <= found.error + 1e-13
                    && found.error < 1e-3,
                "{found:?}"
            );
            assert_eq!(lacks(true), None);
        }
    }
}

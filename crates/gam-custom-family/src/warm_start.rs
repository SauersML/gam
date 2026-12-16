//! Warm starts of the inner solve, and the results an outer evaluation hands back.

use super::*;

pub(crate) fn screened_outer_warm_start<'a>(
    warm_start: Option<&'a ConstrainedWarmStart>,
    rho: &Array1<f64>,
) -> Option<&'a ConstrainedWarmStart> {
    warm_start.filter(|seed| seed.rho.len() == rho.len())
}

pub(crate) fn cached_inner_mode_from_result(result: &BlockwiseInnerResult) -> CachedInnerMode {
    CachedInnerMode {
        solved_inner_tol: result.solved_inner_tol,
        log_likelihood: result.log_likelihood,
        penalty_value: result.penalty_value,
        cycles: result.cycles,
        converged: result.converged,
        block_logdet_h: result.block_logdet_h,
        block_logdet_s: result.block_logdet_s,
        kkt_residual: result.kkt_residual.clone(),
        active_constraints: result.active_constraints.clone(),
        terminal_working_sets: result.terminal_working_sets.clone(),
        terminal_likelihood_score: result.terminal_likelihood_score.clone(),
        objective_state: result.objective_state.clone(),
    }
}

/// Preserve the blockwise solver's complete terminal verdict at an outer
/// trial-point boundary.
///
/// Every custom-family outer route has the exact inner result in hand when it
/// learns that derivatives cannot be exposed. Constructing the refusal here
/// gives that verdict one schema and one owner; storing a sentence in
/// `CustomOuterState` and later stripping wrapper prefixes from it loses the
/// terminal decision variables #2658 exists to surface.
pub(crate) fn inner_solve_not_converged_error(
    inner: &BlockwiseInnerResult,
    options: &BlockwiseFitOptions,
    rho_dim: usize,
    psi_dim: usize,
) -> CustomFamilyError {
    CustomFamilyError::InnerSolveNotConverged {
        cycles: inner.cycles,
        terminal: inner.terminal_convergence_state.clone(),
        kkt_residual: inner
            .kkt_residual
            .as_ref()
            .map(ProjectedKktResidual::inf_norm),
        kkt_tol: inner
            .kkt_residual
            .as_ref()
            .and_then(ProjectedKktResidual::residual_tol),
        theta_dim: rho_dim + psi_dim,
        rho_dim,
        psi_dim,
        // The budget the solve actually ran against, exactly as the inner loop
        // derives it.
        cycle_budget: Some(options.inner_max_cycles.max(1)),
        // Recorded by the exact joint route from its KKT refusal report; the
        // terminal `kkt_residual` is `None` off a converged iterate by design.
        carrying_block: inner.terminal_carrying_block.clone(),
    }
}

pub(crate) fn constrained_warm_start_from_inner(
    rho: &Array1<f64>,
    inner: &BlockwiseInnerResult,
) -> ConstrainedWarmStart {
    ConstrainedWarmStart {
        rho: rho.clone(),
        block_beta: inner
            .block_states
            .iter()
            .map(|state| state.beta.clone())
            .collect(),
        active_sets: inner.active_sets.clone(),
        cached_inner: Some(cached_inner_mode_from_result(inner)),
    }
}

pub(crate) fn constrained_warm_start_from_cached_beta(
    rho_dim: usize,
    specs: &[ParameterBlockSpec],
    beta: &Array1<f64>,
) -> Result<ConstrainedWarmStart, EstimationError> {
    let expected = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
    if beta.len() != expected {
        crate::bail_invalid_estim!(
            "cached inner beta has length {}, but custom-family blocks require length {}",
            beta.len(),
            expected
        );
    }
    gam_problem::bail_if_cached_beta_non_finite(beta)?;

    let mut offset = 0usize;
    let mut block_beta = Vec::with_capacity(specs.len());
    for spec in specs {
        let end = offset + spec.design.ncols();
        block_beta.push(beta.slice(s![offset..end]).to_owned());
        offset = end;
    }

    Ok(ConstrainedWarmStart {
        rho: Array1::zeros(rho_dim),
        block_beta,
        active_sets: vec![None; specs.len()],
        cached_inner: None,
    })
}

pub(crate) fn inner_penalized_objective(
    inner: &BlockwiseInnerResult,
    include_logdet_h: bool,
    include_logdet_s: bool,
    context: &str,
) -> Result<f64, CustomFamilyError> {
    let reml_term = if include_logdet_h {
        0.5 * inner
            .block_logdet_h
            .ok_or_else(|| CustomFamilyError::trial_point(format!("{context}: certified Hessian logdet is unavailable")))?
    } else {
        0.0
    } - if include_logdet_s {
        0.5 * inner
            .block_logdet_s
            .ok_or_else(|| CustomFamilyError::trial_point(format!("{context}: certified penalty logdet is unavailable")))?
    } else {
        0.0
    };
    checked_penalizedobjective(
        inner.log_likelihood,
        inner.penalty_value,
        reml_term,
        context,
    )
}

pub(crate) fn nonconverged_outer_efs_result(
    inner: &BlockwiseInnerResult,
    rho: &Array1<f64>,
    theta_dim: usize,
    context: &str,
) -> Result<(gam_problem::EfsEval, ConstrainedWarmStart, bool), CustomFamilyError> {
    Ok((
        gam_problem::EfsEval {
            // A non-converged coefficient iterate is not a Laplace mode, so no
            // determinant exists. This finite scalar is diagnostic only; the
            // returned `false` makes the outer optimizer reject the sample.
            cost: checked_penalizedobjective(
                inner.log_likelihood,
                inner.penalty_value,
                0.0,
                context,
            )?,
            steps: vec![0.0; theta_dim],
            beta: None,
            psi_gradient: None,
            psi_indices: None,
            inner_hessian_scale: None,
            consecutive_restored_incumbents: None,
        },
        constrained_warm_start_from_inner(rho, inner),
        false,
    ))
}

pub(crate) fn warm_start_without_cached_inner_for_psi_derivatives(
    warm_start: Option<&ConstrainedWarmStart>,
    has_psi_derivatives: bool,
) -> Option<ConstrainedWarmStart> {
    if !has_psi_derivatives {
        return None;
    }
    warm_start.cloned().map(|mut warm| {
        warm.cached_inner = None;
        warm
    })
}

#[derive(Clone)]
pub struct CustomFamilyWarmStart {
    pub(crate) inner: ConstrainedWarmStart,
}

impl CustomFamilyWarmStart {
    pub fn compatible_with_rho(&self, rho: &Array1<f64>) -> bool {
        screened_outer_warm_start(Some(&self.inner), rho).is_some()
    }

    /// Borrow the converged per-block coefficient vector for `block_idx`.
    /// Callers that need to evaluate the block's fitted linear predictor
    /// `X·β` (rather than inspect raw coefficient magnitudes) read β through
    /// this view.
    pub fn block_beta_view(&self, block_idx: usize) -> Option<ArrayView1<'_, f64>> {
        self.inner.block_beta.get(block_idx).map(|beta| beta.view())
    }

    /// Build a warm-start payload from a flat cached β and the per-block
    /// coefficient widths. The returned warm-start carries a zero `rho`
    /// (the outer cache will overwrite it on the next eval) and empty
    /// active sets; only the per-block β slices feed the next inner
    /// PIRLS / Newton solve. Used by the spatial-joint outer cache to
    /// seed the family-owned warm-start slot on cache hits so the inner
    /// solve opens at the prior converged iterate instead of cold β.
    pub fn from_cached_beta(
        block_col_counts: &[usize],
        beta: &Array1<f64>,
    ) -> Result<Self, EstimationError> {
        let expected: usize = block_col_counts.iter().copied().sum();
        if beta.len() != expected {
            crate::bail_invalid_estim!(
                "cached inner beta has length {}, but spatial-joint blocks require length {}",
                beta.len(),
                expected
            );
        }
        gam_problem::bail_if_cached_beta_non_finite(beta)?;
        let mut offset = 0usize;
        let mut block_beta = Vec::with_capacity(block_col_counts.len());
        for &width in block_col_counts {
            let end = offset + width;
            block_beta.push(beta.slice(s![offset..end]).to_owned());
            offset = end;
        }
        Ok(CustomFamilyWarmStart {
            inner: ConstrainedWarmStart {
                rho: Array1::zeros(0),
                block_beta,
                active_sets: vec![None; block_col_counts.len()],
                cached_inner: None,
            },
        })
    }
}

pub struct CustomFamilyJointHyperResult {
    pub objective: f64,
    pub gradient: Array1<f64>,
    pub outer_hessian: gam_problem::HessianValue,
    /// Exact non-rho coordinates used to realize this evaluation.
    pub hyper_values: Array1<f64>,
    pub warm_start: CustomFamilyWarmStart,
    /// `false` when the inner blockwise/Newton solve hit its divergence
    /// early-exit or its max-cycle cap. Envelope-theorem outer gradients
    /// and analytic outer Hessians are valid only at a stationary β̂ —
    /// callers that consume `gradient`/`outer_hessian` MUST gate on this
    /// flag and treat non-converged evaluations as inexact (e.g. let ARC
    /// back off the trust region) rather than feeding pathological
    /// derivatives into the outer optimizer.
    pub inner_converged: bool,
}

/// Opaque ownership token for the exact coefficient mode that produced one
/// profiled outer-objective value.
///
/// A warm start is only a seed and cannot prove mode identity for a nonconvex
/// coefficient problem.  This carrier instead owns the complete converged
/// inner result, the exact profiled-objective bits, and the smoothing prefix
/// used to produce them.  Spatial optimization retains this token alongside
/// its terminal evaluation and fit assembly consumes it without another inner
/// solve.
pub struct CustomFamilyOwnedMode {
    pub(crate) objective: f64,
    pub(crate) rho: Array1<f64>,
    pub(crate) hyper_values: Array1<f64>,
    pub(crate) inner: BlockwiseInnerResult,
    /// The `p × ψ` fixed-β inner-gradient scores `g_j = ∂_{ψ_j} ∇_β F` of the
    /// evaluation that owns this mode, in the stacked coefficient frame of
    /// `inner`, so `∂β̂/∂ψ_j = −H⁻¹ g_j` (#2677). Read only when the mode has
    /// ψ coordinates; `None` when the owning evaluation assembled no ψ
    /// coordinate bundle (a value-only or ρ-only evaluation).
    pub(crate) psi_scores: Option<Array2<f64>>,
}

/// Analytic joint-hyper result together with its exact owned coefficient mode.
pub struct CustomFamilyJointHyperOwnedResult {
    pub result: CustomFamilyJointHyperResult,
    pub mode: CustomFamilyOwnedMode,
}

pub struct CustomFamilyJointHyperEfsResult {
    pub efs_eval: gam_problem::EfsEval,
    pub warm_start: CustomFamilyWarmStart,
    pub hyper_values: Array1<f64>,
    /// See [`CustomFamilyJointHyperResult::inner_converged`]. EFS gradients
    /// also assume a stationary inner solve.
    pub inner_converged: bool,
}

/// EFS joint-hyper result together with its exact owned coefficient mode.
pub struct CustomFamilyJointHyperEfsOwnedResult {
    pub result: CustomFamilyJointHyperEfsResult,
    pub mode: CustomFamilyOwnedMode,
}

pub(crate) struct OuterObjectiveEvalResult {
    pub(crate) objective: f64,
    pub(crate) criterion_components: [f64; 4],
    pub(crate) gradient: Array1<f64>,
    pub(crate) outer_hessian: gam_problem::HessianValue,
    pub(crate) warm_start: ConstrainedWarmStart,
    pub(crate) inner_converged: bool,
    pub(crate) hyper_values: Array1<f64>,
    pub(crate) ext_mode_response_cols: Option<Array2<f64>>,
    /// See [`CustomFamilyOwnedMode::psi_scores`].
    pub(crate) psi_scores: Option<Array2<f64>>,
    /// Kept rank of the pseudo-log-determinant this evaluation priced; `None` when the
    /// criterion is not projected. Two evaluations whose kept ranks differ price two
    /// different criteria (#2765).
    pub(crate) criterion_rank: Option<usize>,
    /// How far the mode the INCUMBENT's own start reached sat above the mode this evaluation
    /// published, at this θ (gam#3173). `None` when the incumbent's start won, certified no
    /// mode, or was not among the starts. It is the inner penalized objective `f`, not the
    /// criterion, so it carries no pseudo-log-determinant and two evaluations on two kept
    /// ranks can be compared through it.
    pub(crate) incumbent_mode_excess: Option<f64>,
    /// The inner mode's fold record along its softest direction at this evaluation (gam#2765,
    /// gam#3173). It names the saddle bounding this mode's basin, so a caller that must leave the
    /// basin has the start to leave it from. `None` when the mode response named no span to grade,
    /// or when the evaluation did not route through the unified evaluator.
    pub(crate) inner_mode_fold: Option<InnerModeFold>,
    /// The exact coefficient mode used to assemble this objective payload.
    ///
    /// Keeping the owned result here lets an atomic multi-start evaluation
    /// reuse the already-certified mode for derivative assembly. A warm start
    /// is only a seed/cache carrier and must never stand in for this identity:
    /// re-entering the inner solver can select a different nonconvex basin.
    pub(crate) inner: BlockwiseInnerResult,
}

pub(crate) fn outer_eval_result_into_joint_hyper_owned_result(
    result: OuterObjectiveEvalResult,
) -> CustomFamilyJointHyperOwnedResult {
    publish_outer_selected_evaluation(&result);
    let OuterObjectiveEvalResult {
        objective,
        gradient,
        outer_hessian,
        warm_start,
        inner_converged,
        hyper_values,
        inner,
        psi_scores,
        ..
    } = result;
    let rho = warm_start.rho.clone();
    CustomFamilyJointHyperOwnedResult {
        result: CustomFamilyJointHyperResult {
            objective,
            gradient,
            outer_hessian,
            hyper_values: hyper_values.clone(),
            warm_start: CustomFamilyWarmStart { inner: warm_start },
            inner_converged,
        },
        mode: CustomFamilyOwnedMode {
            objective,
            rho,
            hyper_values,
            inner,
            psi_scores,
        },
    }
}

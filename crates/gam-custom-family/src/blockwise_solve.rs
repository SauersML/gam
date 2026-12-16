//! Per-block pieces of the inner solve: the exact-Newton block step, weighted
//! normal equations, linear-constraint + lower-bound assembly and active
//! sets, block penalty/metric helpers, the total-quadratic-penalty objective, and
//! the SPD logdet / strict-solve / pseudo-inverse numeric kernels. Also the
//! labeled-rho aggregation/pullback helpers that drive the outer eval.

use super::*;

/// Convert one already-semantic log-smoothing vector to physical strengths.
/// This is the only custom-family conversion seam: it rejects the first bad
/// coordinate and never clamps or floors either representation.
pub(crate) fn exact_lambdas_from_log_strengths(
    log_strengths: &Array1<f64>,
    label: &str,
) -> Result<Array1<f64>, CustomFamilyError> {
    gam_problem::checked_exp_log_strengths(log_strengths.iter().copied())
        .map(Array1::from_vec)
        .map_err(|error| CustomFamilyError::ConstraintViolation {
            reason: format!("{label}: {error}"),
        })
}

pub(crate) fn exact_lambdas_by_block(
    block_log_strengths: &[Array1<f64>],
    label: &str,
) -> Result<Vec<Array1<f64>>, CustomFamilyError> {
    block_log_strengths
        .iter()
        .enumerate()
        .map(|(block, values)| {
            exact_lambdas_from_log_strengths(values, &format!("{label} block {block}"))
        })
        .collect()
}

pub(crate) fn aggregate_labeled_hessian(
    hessian: &Array2<f64>,
    layout: &PenaltyLabelLayout,
) -> Result<Array2<f64>, CustomFamilyError> {
    // gam#1587: the evaluator Hessian indexes the per-block physical coords
    // followed by the appended joint coords. Build the unified physical→outer map
    // over both ranges (joint always maps to a concrete outer coord).
    let n_joint = layout.joint_specs.len();
    let expected = layout.physical_count() + n_joint;
    if hessian.nrows() != expected || hessian.ncols() != expected {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "physical Hessian shape mismatch: got {}x{}, expected {}x{} (per-block {} + joint {})",
                hessian.nrows(),
                hessian.ncols(),
                expected,
                expected,
                layout.physical_count(),
                n_joint,
            ),
        });
    }
    let to_outer: Vec<Option<usize>> = layout
        .physical_to_outer
        .iter()
        .copied()
        .chain(layout.joint_to_outer.iter().map(|&o| Some(o)))
        .collect();
    let mut out = Array2::<f64>::zeros((layout.initial_rho.len(), layout.initial_rho.len()));
    for (i, oi) in to_outer.iter().enumerate() {
        let Some(oi) = *oi else { continue };
        for (j, oj) in to_outer.iter().enumerate() {
            if let Some(oj) = *oj {
                out[[oi, oj]] += hessian[[i, j]];
            }
        }
    }
    Ok(out)
}

/// Adapter over the shared [`rho_prior_eval`](gam_solve::rho_prior_eval)
/// engine using the custom-family invalid-prior policy
/// (`HardError`): the prior math is shared with the REML/LAML runtime, and a
/// malformed prior surfaces as a structured [`CustomFamilyError`] rather than
/// being folded into the objective.
pub(crate) fn rho_prior_cost_gradient_hessian(
    prior: &gam_problem::RhoPrior,
    rho: &Array1<f64>,
) -> Result<(f64, Array1<f64>, Option<Array2<f64>>), CustomFamilyError> {
    use gam_solve::rho_prior_eval::{InvalidPriorPolicy, RhoPriorError};
    match gam_solve::rho_prior_eval::evaluate(prior, rho, InvalidPriorPolicy::HardError) {
        Ok(eval) => Ok((eval.cost, eval.gradient, eval.hessian)),
        Err(RhoPriorError::DimensionMismatch { reason }) => {
            Err(CustomFamilyError::DimensionMismatch { reason })
        }
        Err(RhoPriorError::ConstraintViolation { reason }) => {
            Err(CustomFamilyError::ConstraintViolation { reason })
        }
    }
}

pub(crate) fn add_labeled_rho_prior_to_outer_eval(
    mut result: OuterObjectiveEvalResult,
    rho: &Array1<f64>,
    rho_prior: &gam_problem::RhoPrior,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    // For tied physical penalties, the likelihood/LAML contribution is first
    // evaluated in the expanded physical coordinates and then pulled back to
    // the user-facing labeled coordinates.  The configured prior lives on the
    // labeled precision itself, so it is added once after that pullback:
    //
    //   V_label(rho) = V_base(E rho) + pi(rho),
    //   ∇V_label     = E' ∇V_base(E rho) + ∇pi(rho),
    //   ∇²V_label    = E' ∇²V_base(E rho) E + ∇²pi(rho),
    //
    // where E maps each physical penalty piece to its outer label.  This is
    // the same change-of-variables identity used for overlapping/nested group
    // penalties; the prior is not repeated for each physical child component.
    if matches!(rho_prior, gam_problem::RhoPrior::Flat) {
        return Ok(result);
    }
    let (cost, gradient, hessian) = rho_prior_cost_gradient_hessian(rho_prior, rho)?;
    result.objective += cost;
    result.criterion_components[0] += cost;
    if eval_mode != EvalMode::ValueOnly {
        if result.gradient.len() != gradient.len() {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "rho prior gradient length mismatch: got {}, expected {}",
                    gradient.len(),
                    result.gradient.len()
                ),
            });
        }
        result.gradient += &gradient;
    }
    if eval_mode == EvalMode::ValueGradientHessian
        && let Some(prior_hessian) = hessian
    {
        gam_solve::objective_base::add_rho_block_dense_to_hessian(
            &mut result.outer_hessian,
            &prior_hessian,
        )?;
    }
    Ok(result)
}

pub(crate) fn physical_warm_start_for_labeled(
    warm_start: Option<&ConstrainedWarmStart>,
    physical_rho: &Array1<f64>,
    layout: &PenaltyLabelLayout,
) -> Option<ConstrainedWarmStart> {
    if !layout.physical_rho_requires_remap() {
        return None;
    }
    warm_start.map(|seed| {
        let mut physical_seed = seed.clone();
        physical_seed.rho = physical_rho.clone();
        physical_seed
    })
}

pub(crate) fn pullback_labeled_outer_eval(
    mut result: OuterObjectiveEvalResult,
    rho: &Array1<f64>,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    if eval_mode == EvalMode::ValueOnly {
        result.gradient = Array1::<f64>::zeros(layout.initial_rho.len());
    } else {
        let raw = result.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        let raw_len = result.gradient.len();
        let raw_head: Vec<f64> = result.gradient.iter().take(6).copied().collect();
        result.gradient = aggregate_labeled_gradient(&result.gradient, layout)?;
        log::trace!(
            "[LABELED-EVAL] mode={eval_mode:?} rho0={:.4} |g_physical|={raw:.6e} len={raw_len} \
             head={raw_head:?} |g_outer|={:.6e}",
            rho[0],
            result.gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
        );
    }
    if eval_mode == EvalMode::ValueGradientHessian {
        result.outer_hessian = match result.outer_hessian {
            gam_problem::HessianValue::Dense(hessian) => {
                gam_problem::HessianValue::Dense(aggregate_labeled_hessian(&hessian, layout)?)
            }
            gam_problem::HessianValue::Operator(operator) => gam_problem::HessianValue::Operator(
                Arc::new(LabeledHessianOperator::new(operator, layout)),
            ),
            gam_problem::HessianValue::Unavailable => gam_problem::HessianValue::Unavailable,
        };
    }
    result.warm_start.rho = rho.clone();
    add_labeled_rho_prior_to_outer_eval(result, rho, rho_prior, eval_mode)
}

/// Attach the joint penalties selected by one labeled rho vector to an inner
/// problem. Per-block penalties already travel through `physical_rho`; joint
/// penalties need this full-width bundle so coefficient correction and endpoint
/// criterion assembly see exactly the same objective.
pub(crate) fn labeled_options_for_rho<'a>(
    options: &'a BlockwiseFitOptions,
    specs: &[ParameterBlockSpec],
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
) -> Result<std::borrow::Cow<'a, BlockwiseFitOptions>, CustomFamilyError> {
    if layout.joint_specs.is_empty() {
        return Ok(std::borrow::Cow::Borrowed(options));
    }
    let total_compiled: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
    let joint_log_lambdas = layout.joint_log_lambdas(rho);
    let bundle = gam_problem::JointPenaltyBundle::from_validated_geometry(
        std::sync::Arc::clone(&layout.joint_specs),
        std::sync::Arc::clone(&layout.joint_roots),
        joint_log_lambdas,
        total_compiled,
    )?;
    let mut owned = options.clone();
    owned.joint_penalties = Some(std::sync::Arc::new(bundle));
    Ok(std::borrow::Cow::Owned(owned))
}

/// Correct one labeled-rho continuation waypoint to its certified coefficient
/// mode, without constructing a Laplace scalar that an interior waypoint would
/// discard.
pub(crate) fn correct_labeled_coefficient_mode<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<(BlockwiseInnerResult, ConstrainedWarmStart), CustomFamilyError> {
    correct_labeled_mode(
        family,
        specs,
        options,
        layout,
        rho,
        warm_start,
        inner_blockwise_coefficient_mode::<F>,
    )
}

/// Correct a labeled-rho continuation endpoint to its certified mode with the
/// determinant artifacts an ordinary inner solve carries, so the published mode
/// is the same reusable seed a direct evaluation files (gam#2973).
pub(crate) fn correct_labeled_laplace_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<(BlockwiseInnerResult, ConstrainedWarmStart), CustomFamilyError> {
    correct_labeled_mode(
        family,
        specs,
        options,
        layout,
        rho,
        warm_start,
        inner_blockwise_fit::<F>,
    )
}

type InnerModeSolve<F> = fn(
    &F,
    &[ParameterBlockSpec],
    &[Array1<f64>],
    &BlockwiseFitOptions,
    Option<&ConstrainedWarmStart>,
) -> Result<BlockwiseInnerResult, CustomFamilyError>;

fn correct_labeled_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
    warm_start: Option<&ConstrainedWarmStart>,
    solve: InnerModeSolve<F>,
) -> Result<(BlockwiseInnerResult, ConstrainedWarmStart), CustomFamilyError> {
    let physical_rho = expand_labeled_log_lambdas(rho, layout)?;
    let per_block = split_log_lambdas(&physical_rho, &layout.penalty_counts)?;
    let physical_warm_start = physical_warm_start_for_labeled(warm_start, &physical_rho, layout);
    let labeled_options = labeled_options_for_rho(options, specs, layout, rho)?;
    let inner = solve(
        family,
        specs,
        &per_block,
        labeled_options.as_ref(),
        physical_warm_start.as_ref().or(warm_start),
    )?;
    if !inner.converged {
        return Err(inner_solve_not_converged_error(
            &inner,
            labeled_options.as_ref(),
            physical_rho.len(),
            0,
        ));
    }
    checked_penalizedobjective(
        inner.log_likelihood,
        inner.penalty_value,
        0.0,
        "continuation coefficient corrector",
    )?;
    let mut warm_start = constrained_warm_start_from_inner(&physical_rho, &inner);
    warm_start.rho = rho.clone();
    Ok((inner, warm_start))
}

/// Complete the endpoint criterion in `eval_mode` from a continuation-owned mode.
/// The mode is consumed, so it cannot accidentally be paired with a different
/// endpoint after the call.
pub(crate) fn outerobjective_from_coefficient_mode_labeled<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
    rho_prior: &gam_problem::RhoPrior,
    inner: BlockwiseInnerResult,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let physical_rho = expand_labeled_log_lambdas(rho, layout)?;
    let labeled_options = labeled_options_for_rho(options, specs, layout, rho)?;
    let base = evaluate_custom_family_hyper_from_coefficient_mode(
        family,
        specs,
        labeled_options.as_ref(),
        &layout.penalty_counts,
        &physical_rho,
        gam_problem::RhoPrior::Flat,
        inner,
        eval_mode,
    )?;
    pullback_labeled_outer_eval(base, rho, layout, rho_prior, eval_mode)
        .map_err(CustomFamilyError::from)
}

pub(crate) fn split_log_lambdas(
    flat: &Array1<f64>,
    penalty_counts: &[usize],
) -> Result<Vec<Array1<f64>>, CustomFamilyError> {
    let expected: usize = penalty_counts.iter().sum();
    if flat.len() != expected {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "log-lambda length mismatch: got {}, expected {expected}",
                flat.len()
            ),
        });
    }
    // Certify the complete vector before producing any partial block output.
    // Every downstream physical conversion is therefore dominated by the
    // shared exact-domain contract even when it operates block-by-block.
    gam_problem::validate_log_strengths(flat.iter().copied()).map_err(|error| {
        CustomFamilyError::ConstraintViolation {
            reason: format!("log-smoothing vector: {error}"),
        }
    })?;
    let mut out = Vec::with_capacity(penalty_counts.len());
    let mut at = 0usize;
    for &k in penalty_counts {
        out.push(flat.slice(ndarray::s![at..at + k]).to_owned());
        at += k;
    }
    Ok(out)
}

pub(crate) fn buildblock_states<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Result<Vec<ParameterBlockState>, CustomFamilyError> {
    let mut states = Vec::with_capacity(specs.len());
    for (b, spec) in specs.iter().enumerate() {
        let p = spec.design.ncols();
        let beta = spec
            .initial_beta
            .clone()
            .unwrap_or_else(|| Array1::<f64>::zeros(p));
        let eta = with_block_geometry(family, &states, spec, b, |x, off| {
            let mut eta = x.matrixvectormultiply(&beta);
            eta += off;
            Ok(eta)
        })?;
        states.push(ParameterBlockState { beta, eta });
    }
    // After every block state is populated, pass each β through
    // `post_update_block_beta` so the invariant "every `states[b].beta`
    // in `inner_blockwise_fit` is feasible" holds from the first eval
    // call onward — matching the same projection the warm-start seed
    // path at 5932 already applies.  Defers projection to this second
    // pass because some family overrides (e.g.
    // `SurvivalMarginalSlopeFamily::post_update_block_beta`) read
    // `block_states[block_idx]` during projection, and `block_idx == b`
    // is only populated once the first pass has pushed all states.
    //
    // Without this, a caller that supplies `initial_beta = Some(infeasible)`
    // — or leaves it `None` for a family whose zero vector violates the
    // family's bounds — feeds an infeasible β into
    // `exact_newton_joint_hessian` / `evaluate` before the first
    // line-search trial, silently corrupting the fit or tripping
    // `max_feasible_step_size` guards on iteration 1.  The warm-start
    // path (5925-5938) projects on entry for exactly this reason; this
    // extends the invariant to the cold-start path too.
    for b in 0..specs.len() {
        let raw = states[b].beta.clone();
        let projected = family.post_update_block_beta(&states, b, &specs[b], raw)?;
        states[b].beta.assign(&projected);
    }
    // Note: the caller (`inner_blockwise_fit`) calls `refresh_all_block_etas`
    // immediately after this returns, so η is recomputed against the
    // projected β before any family evaluation runs.  We don't duplicate
    // the refresh here.
    Ok(states)
}

pub(crate) fn refresh_all_block_etas<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &mut [ParameterBlockState],
) -> Result<(), CustomFamilyError> {
    if family.block_geometry_is_dynamic() {
        for b in 0..specs.len() {
            refresh_single_block_eta(family, specs, states, b)?;
        }
        return Ok(());
    }

    use rayon::iter::{IntoParallelIterator, ParallelIterator};

    let refreshed_etas: Vec<Array1<f64>> = (0..specs.len())
        .into_par_iter()
        .map(|b| {
            specs[b]
                .solver_design()
                .matrixvectormultiply(&states[b].beta)
                + specs[b].solver_offset()
        })
        .collect();

    for (state, eta) in states.iter_mut().zip(refreshed_etas) {
        state.eta = eta;
    }
    Ok(())
}

pub(crate) fn refresh_single_block_eta<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &mut [ParameterBlockState],
    block_idx: usize,
) -> Result<(), CustomFamilyError> {
    let spec = &specs[block_idx];
    let beta = states[block_idx].beta.clone();
    states[block_idx].eta = with_block_geometry(family, states, spec, block_idx, |x, off| {
        Ok(x.matrixvectormultiply(&beta) + off)
    })?;
    Ok(())
}

/// `XᵀWX` for a finite signed `W`.
pub(crate) fn weighted_normal_equations(
    x: &DesignMatrix,
    w: &Array1<f64>,
) -> Result<Array2<f64>, CustomFamilyError> {
    if w.len() != x.nrows() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: "weighted normal-equation dimension mismatch".to_string(),
        });
    }
    Ok(x.xt_diag_x_signed_op(FiniteSignedWeightsView::try_from_array(w)?)?)
}

/// Directional derivative of a diagonal working-set block's data Hessian
/// `H = Xᵀ W X`:
///
/// `D_β H[d] = Xᵀ diag(dw) X + (dXᵀ W X + Xᵀ W dX)`,
///
/// where the bracket appears only when the block geometry moves the design,
/// i.e. `geometry = Some((dX, w))`. `X` is used as an operator throughout. The
/// signed Gram streams through `xt_diag_x_signed_op`, and `M = Xᵀ W dX` is
/// accumulated over bounded row chunks of `X`, with the bracket equal to
/// `M + Mᵀ`. No n×p copy of the design is ever formed.
pub(crate) fn diagonal_block_hessian_drift(
    x: &DesignMatrix,
    dw: &Array1<f64>,
    geometry: Option<(&Array2<f64>, &Array1<f64>)>,
) -> Result<Array2<f64>, CustomFamilyError> {
    let mut drift = weighted_normal_equations(x, dw)?;
    let Some((dx, w)) = geometry else {
        return Ok(drift);
    };
    let (n, p) = (x.nrows(), x.ncols());
    if dx.nrows() != n || dx.ncols() != p || w.len() != n {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "diagonal dH geometry shape mismatch: dX is {}x{}, weights {}, design {n}x{p}",
                dx.nrows(),
                dx.ncols(),
                w.len()
            ),
        });
    }
    let chunk = gam_linalg::utils::row_chunk_for_byte_budget(n, p);
    let mut x_rows = Array2::<f64>::zeros((chunk, p));
    let mut wdx_rows = Array2::<f64>::zeros((chunk, p));
    let mut xt_w_dx = Array2::<f64>::zeros((p, p));
    for start in (0..n).step_by(chunk) {
        let end = (start + chunk).min(n);
        let len = end - start;
        let mut x_view = x_rows.slice_mut(s![..len, ..]);
        gam_linalg::matrix::DenseDesignOperator::row_chunk_into(x, start..end, x_view.view_mut())
            .map_err(|error| error.to_string())?;
        let mut wdx_view = wdx_rows.slice_mut(s![..len, ..]);
        wdx_view.assign(&dx.slice(s![start..end, ..]));
        for (mut row, &wi) in wdx_view.rows_mut().into_iter().zip(w.slice(s![start..end])) {
            row *= wi;
        }
        xt_w_dx += &fast_atb(&x_view, &wdx_view);
    }
    drift += &xt_w_dx;
    drift += &xt_w_dx.t();
    Ok(drift)
}

pub(crate) fn shift_linear_constraints_to_delta(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
) -> Result<ConstraintSet, CustomFamilyError> {
    if constraints.ncols() != beta.len() {
        return Err(CustomFamilyError::ConstraintViolation {
            reason: "linear constraints: shape mismatch".to_string(),
        });
    }
    constraints
        .shifted_to_delta(beta.view())
        .map_err(|error| CustomFamilyError::trial_point(error.to_string()))
}

pub(crate) fn collect_block_linear_constraints<F: CustomFamily + ?Sized>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
) -> Result<Vec<Option<ConstraintSet>>, CustomFamilyError> {
    let mut constraints = Vec::with_capacity(specs.len());
    for (block_idx, spec) in specs.iter().enumerate() {
        constraints.push(family.block_linear_constraints(states, block_idx, spec)?);
    }
    Ok(constraints)
}

pub(crate) fn reject_constrained_post_update_repair(
    block_idx: usize,
    spec: &ParameterBlockSpec,
    raw_beta: &Array1<f64>,
    updated_beta: &Array1<f64>,
    constraints: Option<&ConstraintSet>,
) -> Result<(), CustomFamilyError> {
    let Some(constraints) = constraints else {
        return Ok(());
    };
    if raw_beta.len() != updated_beta.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "post-update beta length changed for constrained block '{}' (idx {block_idx}): raw={}, updated={}",
                spec.name,
                raw_beta.len(),
                updated_beta.len(),
            ),
        });
    }
    if raw_beta.len() != constraints.ncols() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "post-update constrained block '{}' (idx {block_idx}) width mismatch: beta={}, constraints={}",
                spec.name,
                raw_beta.len(),
                constraints.ncols(),
            ),
        });
    }
    let max_change = raw_beta
        .iter()
        .zip(updated_beta.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    let raw_scale = raw_beta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let updated_scale = updated_beta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    // Calibrate to the constrained QP's OWN primal feasibility tolerance. The
    // active-set solve holds a binding coordinate at its boundary only up to
    // `ACTIVE_SET_PRIMAL_FEASIBILITY_TOL` (1e-8), so an accepted step can leave a
    // bound coordinate a few ULPs to ~1e-8 inside the feasible side; a post-update
    // feasibility projection that snaps such sub-tolerance slop EXACTLY onto the
    // boundary (e.g. the monotone link-wiggle β≥0 clamp) does not change the KKT
    // point to feasibility tolerance — it is not the "repair an unrepresented
    // constraint" this guard rejects. A genuine post-hoc repair moves β by ≫1e-8
    // and still fails. The previous `1e-10` band was an order of magnitude tighter
    // than the solver can deliver, so it flagged legitimate KKT-slop cleanup.
    let tol = gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
        * (1.0 + raw_scale.max(updated_scale));
    if max_change > tol {
        return Err(CustomFamilyError::ConstraintViolation {
            reason: format!(
                "post-update hook materially changed constrained block '{}' (idx {block_idx}): \
                 max |β_post - β_qp|={max_change:.3e} > tol={tol:.3e}; \
                 constraints must be represented analytically in block_linear_constraints, not repaired after the Newton/QP solve",
                spec.name,
            ),
        });
    }
    Ok(())
}

pub(crate) fn assemble_joint_linear_constraints(
    block_constraints: &[Option<ConstraintSet>],
    ranges: &[(usize, usize)],
    total_p: usize,
) -> Result<Option<ConstraintSet>, CustomFamilyError> {
    if block_constraints.len() != ranges.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "joint linear constraint assembly mismatch: {} blocks but {} ranges",
                block_constraints.len(),
                ranges.len()
            ),
        });
    }
    let total_rows = block_constraints
        .iter()
        .map(|constraints| constraints.as_ref().map_or(0, ConstraintSet::nrows))
        .sum::<usize>();
    if total_rows == 0 {
        return Ok(None);
    }
    for (block_idx, constraints_opt) in block_constraints.iter().enumerate() {
        let Some(constraints) = constraints_opt else {
            continue;
        };
        let (start, end) = ranges[block_idx];
        if constraints.ncols() != end - start {
            return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                "joint linear constraint assembly mismatch for block {block_idx}: {} constraint columns, block width is {}",
                constraints.ncols(),
                end - start
            ) });
        }
    }
    let all_dense = block_constraints
        .iter()
        .all(|constraints| matches!(constraints, None | Some(ConstraintSet::Dense(_))));
    if all_dense {
        // Explicit-row concatenation, exactly the historical joint system.
        let mut a = Array2::<f64>::zeros((total_rows, total_p));
        let mut b = Array1::<f64>::zeros(total_rows);
        let mut row_offset = 0usize;
        for (block_idx, constraints_opt) in block_constraints.iter().enumerate() {
            let Some(ConstraintSet::Dense(constraints)) = constraints_opt else {
                continue;
            };
            let (start, end) = ranges[block_idx];
            let rows = constraints.a.nrows();
            a.slice_mut(s![row_offset..(row_offset + rows), start..end])
                .assign(&constraints.a);
            b.slice_mut(s![row_offset..(row_offset + rows)])
                .assign(&constraints.b);
            row_offset += rows;
        }
        return Ok(Some(ConstraintSet::Dense(LinearInequalityConstraints {
            a,
            b,
        })));
    }
    // At least one factored member: keep the joint system factored too.
    let mut placed = Vec::new();
    for (block_idx, constraints_opt) in block_constraints.iter().enumerate() {
        let Some(constraints) = constraints_opt else {
            continue;
        };
        placed.push(gam_problem::PlacedConstraintBlock {
            col_start: ranges[block_idx].0,
            set: constraints.clone(),
        });
    }
    Ok(Some(ConstraintSet::block_diagonal(placed, total_p)?))
}
pub(crate) fn scatter_joint_active_set(
    joint_active: &[usize],
    block_constraints: &[Option<ConstraintSet>],
) -> Vec<Option<Vec<usize>>> {
    let mut per_block = Vec::with_capacity(block_constraints.len());
    let mut offset = 0usize;
    for constraints_opt in block_constraints {
        let rows = constraints_opt.as_ref().map_or(0, ConstraintSet::nrows);
        if rows == 0 {
            per_block.push(None);
            continue;
        }
        let mut local = joint_active
            .iter()
            .copied()
            .filter(|&idx| idx >= offset && idx < offset + rows)
            .map(|idx| idx - offset)
            .collect::<Vec<_>>();
        offset += rows;
        local.sort_unstable();
        local.dedup();
        per_block.push(Some(local));
    }
    per_block
}

/// Assemble the **active rows** of the joint linear inequality constraint
/// matrix into a single `(k_active × total_p)` block, suitable for the
/// unified evaluator's constraint-aware kernel.
///
/// Inputs:
/// * `block_constraints`: per-block dense `LinearInequalityConstraints`
///   (the family's full inequality system per block, output of
///   `collect_block_linear_constraints`).
/// * `block_active_sets`: per-block indices of rows currently active
///   (output of the joint Newton's QP solver / `cached_active_sets`).
/// * `ranges`: per-block column ranges within the joint β.
/// * `total_p`: sum of block widths.
///
/// Returns `None` when no block has any active constraints — the caller
/// can then skip the constraint-aware kernel entirely.
/// Widen per-block QP-recorded active sets to the full NUMERICALLY-TIGHT face
/// at the current per-block β (gam#979).
///
/// At a degenerate binding vertex the QP can leave a row with scaled slack
/// inside the primal-feasibility band OUT of its recorded active set (a
/// phantom-dual / zero-multiplier omission). Such a row is on the active face
/// all the same: every mode-geometry consumer — the Laplace tangent of the
/// curvature certificate, the active-face logdet of the LAML value, the
/// constrained covariance — must null it, or the face tangent over-counts free
/// directions and curvature normal to the near-tight row leaks in as a phantom
/// indefiniteness (the measured survival marginal-slope terminal: tangent
/// min_eig=−1.09 on a 22-dim tangent whose true tight face is smaller, so the
/// certified constrained mode is refused as "no Laplace mode"). The union is
/// per block: the caller's recorded rows plus every finite-bound row whose
/// scaled slack `(a·β−b)/‖a‖` is below `ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`,
/// ascending and deduplicated.
pub(crate) fn widen_active_sets_to_tight_face(
    block_constraints: &[Option<ConstraintSet>],
    states: &[ParameterBlockState],
    cached_active_sets: &[Option<Vec<usize>>],
) -> Result<Vec<Option<Vec<usize>>>, CustomFamilyError> {
    let feasibility_tol = gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
    let mut tight_active_sets: Vec<Option<Vec<usize>>> =
        Vec::with_capacity(block_constraints.len());
    for (block_idx, constraints_opt) in block_constraints.iter().enumerate() {
        let Some(constraints) = constraints_opt else {
            tight_active_sets.push(None);
            continue;
        };
        let block_values = constraints.values(states[block_idx].beta.view())?;
        let mut rows: Vec<usize> = cached_active_sets
            .get(block_idx)
            .and_then(|active| active.clone())
            .unwrap_or_default();
        let norms = constraints.all_row_norms();
        let bounds = constraints.all_bounds();
        let mut recorded = vec![false; constraints.nrows()];
        for &row in &rows {
            if row < recorded.len() {
                recorded[row] = true;
            }
        }
        for row in 0..constraints.nrows() {
            if recorded[row] {
                continue;
            }
            let norm = norms[row];
            if !(norm.is_finite() && norm > 0.0) {
                continue;
            }
            let bound = bounds[row];
            if bound == f64::NEG_INFINITY {
                continue;
            }
            if (block_values[row] - bound) / norm < feasibility_tol {
                rows.push(row);
            }
        }
        rows.sort_unstable();
        rows.dedup();
        tight_active_sets.push((!rows.is_empty()).then_some(rows));
    }
    Ok(tight_active_sets)
}

/// The rows of a tight face that carry a POSITIVE KKT multiplier at this mode (gam#2695).
///
/// At a KKT point of `min E` on `Aβ ≥ b` the objective's gradient is a nonnegative combination
/// of the ACTIVE rows' normals, `∇E = Σ μᵢaᵢ` with `μ ≥ 0`. A tight row with `μᵢ = 0` carries
/// none of that gradient: it touches the mode without blocking it, and it constrains the mode to a
/// HALF-SPACE rather than to its own hyperplane. Which rows carry a positive multiplier is
/// therefore a property of the point, and it is read here through the one routine the reduced-face
/// solver already reads it through — the operator-native Lawson–Hanson projection onto the cone
/// the rows generate, which returns only the positive multipliers.
///
/// `rows` are the tight face's rows over the joint coefficients, at any row scale; `gradient` is
/// `∇E(β̂)` in the same layout. `None` when the projection cannot be certified, which is a refusal
/// rather than an empty face: an unprojected residual names no support at all.
pub(crate) fn positive_multiplier_face(
    rows: &Array2<f64>,
    gradient: &Array1<f64>,
) -> Option<Vec<usize>> {
    let (m, p) = (rows.nrows(), rows.ncols());
    if m == 0 || p != gradient.len() || rows.iter().chain(gradient.iter()).any(|v| !v.is_finite()) {
        return None;
    }
    let norms: Vec<f64> = (0..m)
        .map(|row| rows.row(row).dot(&rows.row(row)).sqrt())
        .collect();
    let (multipliers, _) = gam_solve::active_set::nonnegative_cone_projection_by_rows(
        &norms,
        gradient,
        |candidate| Some(rows.dot(candidate)),
        |ids| {
            let mut gathered = Array2::<f64>::zeros((ids.len(), p));
            for (out, &id) in ids.iter().enumerate() {
                if id >= m {
                    return None;
                }
                gathered.row_mut(out).assign(&rows.row(id));
            }
            Some(gathered)
        },
    )?;
    let mut face: Vec<usize> = multipliers.into_iter().map(|(row, _)| row).collect();
    face.sort_unstable();
    face.dedup();
    Some(face)
}

pub(crate) fn assemble_active_constraint_block(
    block_constraints: &[Option<ConstraintSet>],
    block_active_sets: &[Option<Vec<usize>>],
    ranges: &[(usize, usize)],
    total_p: usize,
) -> Option<ActiveLinearConstraintBlock> {
    if block_constraints.len() != ranges.len() || block_active_sets.len() != ranges.len() {
        return None;
    }
    let mut active_per_block: Vec<(usize, &[usize], &ConstraintSet)> = Vec::new();
    let mut total_active = 0usize;
    for (b, (range, (constraints_opt, active_opt))) in ranges
        .iter()
        .zip(block_constraints.iter().zip(block_active_sets.iter()))
        .enumerate()
    {
        let Some(constraints) = constraints_opt else {
            continue;
        };
        let Some(active) = active_opt else {
            continue;
        };
        if active.is_empty() {
            continue;
        }
        if constraints.ncols() != range.1 - range.0 {
            return None;
        }
        if !active.iter().all(|&r| r < constraints.nrows()) {
            return None;
        }
        total_active += active.len();
        active_per_block.push((b, active.as_slice(), constraints));
    }
    if total_active == 0 {
        return None;
    }
    let mut a = ndarray::Array2::<f64>::zeros((total_active, total_p));
    let mut out_row = 0usize;
    for (b_idx, active, constraints) in active_per_block {
        let (start, end) = ranges[b_idx];
        let block_p = end - start;
        let gathered = constraints.gather_rows(active).ok()?;
        for (gathered_row, _) in active.iter().enumerate() {
            for col in 0..block_p {
                a[[out_row, start + col]] = gathered.a[[gathered_row, col]];
            }
            out_row += 1;
        }
    }
    Some(ActiveLinearConstraintBlock { a })
}

pub(crate) fn normalize_active_set(mut active_set: Vec<usize>) -> Option<Vec<usize>> {
    active_set.sort_unstable();
    active_set.dedup();
    if active_set.is_empty() {
        None
    } else {
        Some(active_set)
    }
}

pub(crate) fn normalize_active_sets(
    active_sets: Vec<Option<Vec<usize>>>,
) -> Vec<Option<Vec<usize>>> {
    active_sets
        .into_iter()
        .map(|active_set| active_set.and_then(normalize_active_set))
        .collect()
}

/// Whether `beta` satisfies `constraints` to the active-set solver's own contract
/// ([`gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`]), which is stated on
/// unit-normalized rows: a step the solver returns as feasible passes here (#2719).
pub(crate) fn check_linear_feasibility(
    beta: &Array1<f64>,
    constraints: &ConstraintSet,
) -> Result<(), CustomFamilyError> {
    let violation = |reason: String| CustomFamilyError::ConstraintViolation { reason };
    if constraints.ncols() != beta.len() {
        return Err(violation("linear constraints: shape mismatch".to_string()));
    }
    let (worst, row) = constraints
        .max_scaled_violation(beta.view())
        .map_err(|error| violation(format!("linear constraints: {error}")))?;
    let tolerance = gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
    if worst > tolerance {
        return Err(violation(format!(
            "infeasible iterate: scaled violation={worst:.3e} exceeds the primal-feasibility \
             contract {tolerance:.3e} at constraint row {} of {}",
            row.unwrap_or(0),
            constraints.nrows()
        )));
    }
    Ok(())
}

/// One additive term `½·λ·‖R·β‖²` of the custom-family penalty (#2954), with
/// `S = RᵀR` the structural root [`gam_problem::structural_penalty_root`] forms.
///
/// A block-local penalty reads its block's coefficients (`block = Some(b)`); a
/// joint-bundle penalty reads every block's coefficients concatenated in block
/// order (`block = None`), the layout `flatten_state_betas` writes. `columns`
/// are the columns of that vector `root` acts on.
#[derive(Clone, Debug)]
pub(crate) struct PenaltyRootTerm {
    pub(crate) block: Option<usize>,
    pub(crate) columns: std::ops::Range<usize>,
    pub(crate) lambda: f64,
    pub(crate) root: Arc<Array2<f64>>,
}

impl PenaltyRootTerm {
    /// `RᵀR` embedded at [`Self::columns`] of a `width × width` matrix: the penalty
    /// matrix this term's root defines, in its block's (or the joint vector's)
    /// coordinates.
    pub(crate) fn embedded_penalty(&self, width: usize) -> Array2<f64> {
        let mut matrix = Array2::<f64>::zeros((width, width));
        matrix
            .slice_mut(ndarray::s![self.columns.clone(), self.columns.clone()])
            .assign(&self.root.t().dot(self.root.as_ref()));
        matrix
    }
}

/// The penalty `½Σ_k λ_k‖R_kβ‖²` at one coefficient vector, beside the bound on
/// its rounding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PenaltyValue {
    pub(crate) value: f64,
    /// Depth `m` of the accumulation that formed `value`, for the growth factor
    /// `γ_m` (see [`BlockPenaltyRoots::value`]).
    pub(crate) depth: usize,
    /// The magnitude that accumulation carries: `|fl(value) − value| ≤
    /// γ_depth·magnitude` for the roots as given.
    pub(crate) magnitude: f64,
}

/// The custom-family penalty as one function (#2954): every value, gradient and
/// curvature of `½Σ_k λ_k β_kᵀS_kβ_k` (plus the joint bundle's full-width terms) is
/// formed from the same structural roots `S_k = R_kᵀR_k`.
///
/// The dense `½βᵀS_λβ` this replaces was an unstable formula for a
/// well-conditioned quantity. The stored `S_k`'s null eigenvalues are
/// `O(u·‖S_k‖)`, so near the `λ → ∞` limit, where `β` lies in `S_k`'s null
/// space, the dense value carries `½λσ_null(uᵀβ)²` while the structural value
/// vanishes. On `declared_latent_law_2923` that is `λ·2.14e-16` at every point,
/// 1.8e-3 at `ρ = 29.78`, and the root form's error there is 2.8e-15. The
/// curvature `S_λ = Σ_k λ_k R_kᵀR_k` and the gradient `S_λβ` are the exact
/// Hessian and gradient of the root value, so an inner Newton model and the
/// objective it is accepted against describe one function, and the outer
/// criterion's value and its ρ-gradient read the same roots.
#[derive(Clone, Debug)]
pub(crate) struct BlockPenaltyRoots {
    terms: Vec<PenaltyRootTerm>,
    s_lambdas: Vec<Array2<f64>>,
    /// Whether any term is a joint-bundle term, which reads the concatenated
    /// coefficients.
    has_joint: bool,
}

impl BlockPenaltyRoots {
    /// Root every block penalty of `specs` at the strengths `block_log_lambdas`,
    /// and take the joint bundle's own validated roots.
    ///
    /// A block penalty's rank is [`gam_problem::structural_penalty_root`]'s: the
    /// one rank rule's resolved count, capped by a declared nullity
    /// (`nullspace_dims`, one per penalty), each of which only removes
    /// directions. Undeclared, the count is the rank; that is a named step toward
    /// declared null bases (gam#3023), not a second rule.
    pub(crate) fn new(
        specs: &[ParameterBlockSpec],
        block_log_lambdas: &[Array1<f64>],
        joint: Option<&gam_problem::JointPenaltyBundle>,
    ) -> Result<Self, CustomFamilyError> {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        if block_log_lambdas.len() != specs.len() {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "penalty roots: {} log-smoothing blocks for {} parameter blocks",
                    block_log_lambdas.len(),
                    specs.len()
                ),
            });
        }
        // Each block's roots depend only on that block's penalties, so blocks are
        // rooted on rayon workers and collected in block order.
        let per_block = (0..specs.len())
            .into_par_iter()
            .map(|b| block_penalty_roots(b, &specs[b], &block_log_lambdas[b]))
            .collect::<Result<Vec<_>, CustomFamilyError>>()?;
        let total: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        let mut s_lambdas = Vec::with_capacity(specs.len());
        let mut terms = Vec::new();
        for (s_lambda, block_terms) in per_block {
            s_lambdas.push(s_lambda);
            terms.extend(block_terms);
        }
        if let Some(bundle) = joint {
            for (root, &lambda) in bundle.roots().iter().zip(bundle.lambdas().iter()) {
                terms.push(PenaltyRootTerm {
                    block: None,
                    columns: 0..total,
                    lambda,
                    root: Arc::new(root.clone()),
                });
            }
        }
        let has_joint = terms.iter().any(|term| term.block.is_none());
        Ok(Self {
            terms,
            s_lambdas,
            has_joint,
        })
    }

    /// Each block's curvature `S_λ = Σ_k λ_k R_kᵀR_k`: the Hessian of the block
    /// terms of [`Self::value`]. The joint bundle's terms act on the full width
    /// and are applied by the bundle itself.
    pub(crate) fn s_lambdas(&self) -> &[Array2<f64>] {
        &self.s_lambdas
    }

    /// The depth of the accumulation [`Self::value`] charges, which the roots'
    /// shapes alone fix: the deepest term's `q + r + 2`, plus one per term summed.
    pub(crate) fn accumulation_depth(&self) -> usize {
        self.terms
            .iter()
            .map(|term| term.root.ncols() + term.root.nrows() + 2)
            .max()
            .unwrap_or(0)
            + self.terms.len()
    }

    /// The concatenated coefficients a joint term reads, formed only when a
    /// joint term exists (an empty vector otherwise, which no term reads).
    fn joint_coefficients<'a, B>(&self, block_beta: &B) -> Array1<f64>
    where
        B: Fn(usize) -> ndarray::ArrayView1<'a, f64>,
    {
        if !self.has_joint {
            return Array1::zeros(0);
        }
        (0..self.s_lambdas.len())
            .flat_map(|block| block_beta(block).to_vec())
            .collect()
    }

    fn value_with<'a, B>(&self, block_beta: B) -> PenaltyValue
    where
        B: Fn(usize) -> ndarray::ArrayView1<'a, f64>,
    {
        let joint = self.joint_coefficients(&block_beta);
        let mut value = 0.0_f64;
        let mut magnitude = 0.0_f64;
        for term in &self.terms {
            let coefficients = match term.block {
                Some(block) => block_beta(block),
                None => joint.view(),
            };
            let term_value =
                root_term_value(term, coefficients.slice(ndarray::s![term.columns.clone()]));
            value += term_value.value;
            magnitude += term_value.magnitude;
        }
        PenaltyValue {
            value,
            depth: self.accumulation_depth(),
            magnitude,
        }
    }

    /// `½Σ_k λ_k‖R_kβ‖²` over every term, with the accumulation that bounds its
    /// rounding.
    ///
    /// Error model (Higham, *ASNA* 2nd ed., §3.1 and 3.5), for the roots as given.
    /// Forming `y = R_kβ` by `q`-term dot products leaves `|ŷ_i − y_i| ≤ γ_q·m_i`
    /// with `m = |R_k||β|`, so `|ŷ_i² − y_i²| ≤ γ_q·m_i(2|ŷ_i| + γ_q·m_i)`.
    /// Squaring and summing the `r` rows, scaling by `λ_k` and halving add at most
    /// `γ_(r+2)` of `½λ_k‖ŷ‖²`. Since `γ_a + γ_b ≤ γ_(a+b)`, a term rounds by at most
    /// `γ_(q+r+2)·½λ_k(2|ŷ|ᵀm + γ_q‖m‖² + ‖ŷ‖²)`, and summing the `T` terms raises
    /// the depth by `T`. That is [`PenaltyValue`]'s `(depth, magnitude)`.
    ///
    /// On a null direction `ŷ ≈ 0` and the magnitude is `½λγ_q‖m‖²`, so the band
    /// is `O(λu²)`: the root form carries no first-order `λ`-amplified term, which
    /// the dense `½βᵀS_λβ` could not avoid.
    pub(crate) fn value(&self, betas: &[Array1<f64>]) -> PenaltyValue {
        self.value_with(|block| betas[block].view())
    }

    /// [`Self::value`] at the coefficients `states` carry.
    pub(crate) fn value_of_states(&self, states: &[ParameterBlockState]) -> PenaltyValue {
        self.value_with(|block| states[block].beta.view())
    }
}

/// Block `b`'s roots at `log_lambdas` and its curvature `S_λ = Σ_k λ_k R_kᵀR_k`
/// ([`BlockPenaltyRoots::new`] for one block). Every consumer of a block's
/// assembled penalty reads this, so the curvature, the pseudo-log-determinant
/// and the value describe one function.
pub(crate) fn block_penalty_roots(
    b: usize,
    spec: &ParameterBlockSpec,
    log_lambdas: &Array1<f64>,
) -> Result<(Array2<f64>, Vec<PenaltyRootTerm>), CustomFamilyError> {
    if log_lambdas.len() != spec.penalties.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "block {b} log-smoothing parameter length {} does not match \
                 penalties {}",
                log_lambdas.len(),
                spec.penalties.len()
            ),
        });
    }
    let lambdas =
        exact_lambdas_from_log_strengths(log_lambdas, &format!("inner block {b} log strength"))?;
    let declared = spec.nullspace_dims.len() == spec.penalties.len();
    let p = spec.design.ncols();
    let mut s_lambda = Array2::<f64>::zeros((p, p));
    let mut terms = Vec::with_capacity(spec.penalties.len());
    for (k, penalty) in spec.penalties.iter().enumerate() {
        // A block-local penalty declares the nullity of its own local matrix, the
        // convention the standard route's rank analysis reads
        // (`penalty_spec_local_matrix`), so it is rooted on those columns alone;
        // every other form is rooted as the block-wide matrix it is. No producer
        // carries its construction's formation band yet, so it is 0 here and a
        // declared nullity removes the structural zeros that rounding left
        // resolved (#2954).
        let (matrix, columns) = penalty_structure(penalty, p);
        let root = gam_problem::structural_penalty_root(
            &matrix,
            declared.then(|| spec.nullspace_dims[k]),
            0.0,
        )
        .map_err(|error| CustomFamilyError::InvalidInput {
            context: "custom-family penalty root",
            reason: format!("block {b} ({}) penalty {k}: {error}", spec.name),
        })?;
        s_lambda
            .slice_mut(ndarray::s![columns.clone(), columns.clone()])
            .scaled_add(lambdas[k], &root.t().dot(&root));
        terms.push(PenaltyRootTerm {
            block: Some(b),
            columns,
            lambda: lambdas[k],
            root: Arc::new(root),
        });
    }
    Ok((s_lambda, terms))
}

/// The matrix a penalty's declared nullity describes and the block columns it
/// acts on: a block-local penalty's own local matrix at its column range, and the
/// block-wide dense form of every other kind. Precision labels and fixed
/// strengths wrap the matrix without changing it.
fn penalty_structure(
    penalty: &PenaltyMatrix,
    width: usize,
) -> (Array2<f64>, std::ops::Range<usize>) {
    match penalty {
        PenaltyMatrix::Blockwise {
            local, col_range, ..
        } => (local.clone(), col_range.clone()),
        PenaltyMatrix::Labeled { inner, .. } | PenaltyMatrix::Fixed { inner, .. } => {
            penalty_structure(inner, width)
        }
        PenaltyMatrix::Dense(_)
        | PenaltyMatrix::Diagonal(_)
        | PenaltyMatrix::KroneckerFactored { .. } => (penalty.to_dense(), 0..width),
    }
}

/// The curvature half of [`block_penalty_roots`].
pub(crate) fn block_s_lambda(
    b: usize,
    spec: &ParameterBlockSpec,
    log_lambdas: &Array1<f64>,
) -> Result<Array2<f64>, CustomFamilyError> {
    block_penalty_roots(b, spec, log_lambdas).map(|(s_lambda, _)| s_lambda)
}

/// `½λ‖Rβ‖²` for one term, with its accumulation, by the error model at
/// [`BlockPenaltyRoots::value`].
fn root_term_value(term: &PenaltyRootTerm, beta: ndarray::ArrayView1<'_, f64>) -> PenaltyValue {
    let root = term.root.as_ref();
    let (r, q) = root.dim();
    let y = root.dot(&beta);
    // `m = |R||β|`: the magnitude each `q`-term row product accumulates.
    let m = root.mapv(f64::abs).dot(&beta.mapv(f64::abs));
    let squares = y.dot(&y);
    PenaltyValue {
        value: 0.5 * term.lambda * squares,
        depth: q + r + 2,
        magnitude: 0.5
            * term.lambda
            * (2.0 * y.mapv(f64::abs).dot(&m)
                + gam_linalg::roundoff::accumulation_growth(q) * m.dot(&m)
                + squares),
    }
}
/// Locate the first non-finite entry in a Hessian and report it as a
/// canonical "smooth-regularized logdet boundary" error. The same
/// message is used at every site that refuses to factor or iterate on
/// a non-finite Hessian — the logdet computation itself, and the
/// inner-fit entry where exact-Newton block Hessians arrive from the
/// family. A single canonical phrasing means callers and tests
/// recognise this as one mathematical event regardless of where it
/// was caught: a NaN entry is a contract violation against the
/// family's analytic second derivative, full stop.
pub(crate) fn smooth_regularized_logdet_hessian_finite_check(
    matrix: &Array2<f64>,
    block: Option<usize>,
) -> Result<(), CustomFamilyError> {
    let Some((row, col, value)) = matrix
        .indexed_iter()
        .find_map(|((row, col), &value)| (!value.is_finite()).then_some((row, col, value)))
    else {
        return Ok(());
    };
    let block_context = match block {
        Some(b) => format!(" for block {b}"),
        None => String::new(),
    };
    Err(CustomFamilyError::NumericalFailure { reason: format!(
        "smooth-regularized logdet Hessian contains non-finite entry at ({row}, {col}): {value}{block_context}"
    ) })
}

/// Refuse a single exact-Newton block Hessian carrying a non-finite entry,
/// using the canonical smooth-regularized logdet boundary message with the
/// offending block index appended: such an entry is a contract violation, not a
/// solver contingency to be absorbed by a ridge or a no-op step (gam#1088).
pub(crate) fn exact_newton_hessian_finite_check(
    hessian: &SymmetricMatrix,
    block: usize,
) -> Result<(), CustomFamilyError> {
    match hessian {
        SymmetricMatrix::Dense(matrix) => {
            smooth_regularized_logdet_hessian_finite_check(matrix, Some(block))?;
        }
        SymmetricMatrix::Sparse(matrix) => {
            let (symbolic, values) = matrix.parts();
            let col_ptr = symbolic.col_ptr();
            let row_idx = symbolic.row_idx();
            for col in 0..matrix.ncols() {
                let start = col_ptr[col];
                let end = col_ptr[col + 1];
                for idx in start..end {
                    let row = row_idx[idx];
                    let value = values[idx];
                    if !value.is_finite() {
                        return Err(CustomFamilyError::NumericalFailure { reason: format!(
                            "smooth-regularized logdet Hessian contains non-finite entry at ({row}, {col}): {value} for block {block}"
                        ) });
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn stable_logdet(matrix: &Array2<f64>) -> Result<f64, CustomFamilyError> {
    let mut a = matrix.clone();
    symmetrize_dense_in_place(&mut a);
    let p = a.nrows();

    // #2670 — one determinant semantics, so no dispatch. The deleted
    // `RidgeDeterminantMode::PositivePartApproximation` arm evaluated a smooth
    // positive-part spectral surrogate, which is a DIFFERENT estimand from the
    // exact SPD log-determinant this function's callers consume; no production
    // path ever selected it (every construction of the policy that reached it
    // lived under `#[cfg(test)]`). The surrogate itself is untouched and still
    // live in the REML outer engine's `DenseSpectralOperator`, which is where a
    // caller that wants it can get it together with its matching gradient.
    match a.cholesky(Side::Lower) {
        Ok(chol) => Ok(2.0 * chol.diag().mapv(f64::ln).sum()),
        Err(_) => {
            // Cholesky failed. Separate a genuinely INDEFINITE Hessian — a real
            // SPD-contract violation, no Laplace mode exists — from a PD-but-
            // ILL-CONDITIONED one (cond > 1/ε: every true eigenvalue is
            // positive, but a rounding-negative pivot aborts the
            // factorization). The latter is exactly what a competing-risks
            // joint Hessian produces from its near-duplicate cross-cause time
            // columns (fit_orchestration comment on the K block-pairs of
            // near-identical columns): min_eig ≫ 0 yet cond > 1/ε.
            //
            // For a PD matrix the exact SPD log-determinant still exists and
            // equals `Σ log σ_j` over the symmetric spectrum — the SAME
            // estimand as `2·Σ log L_ii`, computed stably — so return it rather
            // than failing the whole ρ evaluation, which otherwise strands the
            // outer REML search at a non-stationary point (the joint Hessian
            // logdet is unavailable at that ρ, so no gradient/value is
            // produced). Only a certified-negative eigenvalue propagates the
            // error. This is byte-identical on every input where Cholesky
            // already succeeds.
            let (evals, _) = gam_linalg::faer_ndarray::FaerEigh::eigh(&a, Side::Lower)
                .map_err(|_| {
                    format!(
                        "cholesky failed and the eigendecomposition also failed while computing the full logdet (p={p})"
                    )
                })?;
            let min_eig = evals.iter().copied().fold(f64::INFINITY, f64::min);
            let max_eig = evals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            // Negative-eigenvalue tolerance, relative to the spectrum scale.
            let neg_tol = CUSTOM_FAMILY_CONDITION_RELATIVE_FLOOR * max_eig.abs().max(1.0);
            if min_eig <= -neg_tol {
                return Err(CustomFamilyError::trial_point(format!(
                    "cholesky failed while computing the full logdet and the symmetric spectrum is genuinely indefinite (p={p}, min_eig={min_eig:.6e}, max_eig={max_eig:.6e}); an indefinite Hessian has no SPD log-determinant and defines no Laplace mode"
                )));
            }
            // PD but ill-conditioned: exact logdet from the positive spectrum,
            // flooring round-off-nonpositive eigenvalues at the negative-eigenvalue
            // tolerance so a numerically-singular direction contributes a bounded
            // (not `-inf`) term.
            Ok(evals.iter().map(|&e| e.max(neg_tol).ln()).sum())
        }
    }
}

pub(crate) fn symmetrize_dense_in_place(matrix: &mut Array2<f64>) {
    gam_linalg::matrix::symmetrize_in_place(matrix);
}

/// Relative condition guard for rejecting genuinely negative spectrum in the
/// penalty-direction projection.
pub(crate) const CUSTOM_FAMILY_CONDITION_RELATIVE_FLOOR: f64 = 1e-14;

/// Eigenpairs of a Laplace precision `M = H + S_λ (+ H_Φ)` that its generalized
/// log-determinant `log|M|₊` sums and its pseudo-inverse `M⁺` spans: the top
/// [`DenseSpectralOperator::identified_rank`] eigenpairs, the rule standard REML
/// prices `log|H|₊` on (#2901 V22), returned in index order.
///
/// An eigenvalue is resolved when it exceeds `M`'s rounding band `p·ε·‖M‖₂`.
/// `M ⪰ S_λ` puts `M`'s `k`-th largest eigenvalue at or above `S_λ`'s, so while
/// that many eigenvalues are positive the kept rank never falls below
/// `penalty_rank`, the rank of `S_λ` on `M`'s geometry
/// ([`penalty_rank_at_rounding_band`]). This replaces two rules standard REML
/// does not use: a Cholesky that certified `M` positive definite kept every
/// eigenpair however deep inside the band, and otherwise the cutoff
/// `100·p·ε·max σ` had a picked factor of 100 and no penalty floor (#2695). On
/// the #1569 survival location-scale fixture (job 445401) `max σ = 7.788e16`
/// put that cutoff at `4.5e4` beside eigenvalues of `0.013`–`0.5`. The band
/// there is `450`, and the eigensolver's backward error bounds each computed
/// eigenvalue only to within it.
///
/// Every eigenvalue the rank drops must itself lie inside that band. A dropped
/// positive eigenvalue always does (every resolved positive one is kept), but a
/// negative one below `−band` is resolved curvature: `M` is indefinite, `β̂` is
/// a saddle of the penalized objective, and no Laplace approximation exists
/// there. Pricing `log|M₊|` over the positive part would be a different
/// criterion, so that precision is refused by name, as
/// `DenseSpectralOperator::from_eigenpairs` refuses an excluded eigenvalue
/// outside the band (#3303). At the survival location-scale link-wiggle modes
/// of #3303 the floor kept 8 of 10 eigenpairs and silently dropped `−4.577` and
/// `−2.217` against a band of `1.3e-11`.
pub(crate) fn laplace_precision_kept_eigenpairs(
    eigenvalues: &[f64],
    penalty_rank: usize,
) -> Result<Vec<usize>, String> {
    let rank = DenseSpectralOperator::identified_rank(eigenvalues, penalty_rank);
    let mut order: Vec<usize> = (0..eigenvalues.len()).collect();
    order.sort_by(|&a, &b| eigenvalues[b].total_cmp(&eigenvalues[a]));
    let rounding_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(eigenvalues);
    let material_negative: Vec<f64> = order[rank..]
        .iter()
        .map(|&index| eigenvalues[index])
        .filter(|&value| !(value >= -rounding_band))
        .collect();
    if !material_negative.is_empty() {
        return Err(format!(
            "Laplace precision M is indefinite: {} dropped eigenvalue(s) lie below its \
             rounding band -p*eps*||M||_2 = {:.6e} (lowest {:.6e}; kept rank {rank} of {}), so \
             the mode is a saddle of the penalized objective and no Laplace approximation \
             exists here; log|M+| over the positive part is a different criterion and is not \
             priced in its place (#3303)",
            material_negative.len(),
            -rounding_band,
            material_negative
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
            eigenvalues.len(),
        ));
    }
    let mut kept = order;
    kept.truncate(rank);
    kept.sort_unstable();
    Ok(kept)
}

/// Rank of a penalty `S_λ` at its own rounding band `p·ε·‖S_λ‖₂`: the
/// `penalty_rank` that [`laplace_precision_kept_eigenpairs`] floors the kept
/// rank of a precision `M ⪰ S_λ` at, taken on `M`'s geometry (#2901 V22).
pub(crate) fn penalty_rank_at_rounding_band(penalty: &Array2<f64>) -> Result<usize, String> {
    if penalty.nrows() == 0 {
        return Ok(0);
    }
    let mut sym = penalty.clone();
    symmetrize_dense_in_place(&mut sym);
    let (spectrum, _) = FaerEigh::eigh(&sym, Side::Lower)
        .map_err(|e| format!("penalty rank eigendecomposition failed: {e}"))?;
    let eigenvalues = spectrum
        .as_slice()
        .ok_or_else(|| "penalty rank: the eigenvalue array is not contiguous".to_string())?;
    Ok(gam_linalg::roundoff::resolved_eigenvalue_count(
        eigenvalues,
        0.0,
    ))
}

/// Exact pseudo-Laplace log-determinant `log|H + S_λ|` of the REML/LAML
/// objective, computed from the eigenspectrum with **no δ-ridge** so the value
/// stays on the same objective as the analytic gradient `tr((H+S_λ)⁻¹ ·)`
/// (gam#748).
///
/// The earlier strict path returned `log|H + S_λ + δI|` with `δ = δ(ρ)`
/// escalated geometrically until factorization succeeded. That makes `V(ρ)`
/// carry a ρ-dependent, discontinuous `δ(ρ)` the analytic derivatives ignore —
/// exactly the objective/derivative mismatch the
/// operator-dense path's own comment forbids ("mixing an approximate
/// determinant with exact traces gives ARC a Hessian for a different
/// objective"). The strict path now computes one honest quantity:
///
/// - eigendecompose the symmetrised `H + S_λ`;
/// - **reject** (return `Err`) when any eigenvalue is genuinely negative
///   (`λ < −tol`). An indefinite joint coefficient Hessian is a real defect
///   (a non-stationary inner β or a mis-signed curvature block); rejecting it
///   tells the outer optimizer to step back, instead of masking it with a
///   biased finite number;
/// - sum `log λ` over the eigenpairs [`laplace_precision_kept_eigenpairs`]
///   keeps for `penalty_rank`, the rank of `S_λ` on this matrix's geometry:
///   the top identified rank, the rule standard REML prices `log|H|₊` on. A
///   structural null space contributes no term, matching the projected `tr`
///   derivative.
pub(crate) fn strict_exact_pseudo_logdet(
    matrix: &Array2<f64>,
    penalty_rank: usize,
    accumulation_depth: usize,
) -> Result<f64, CustomFamilyError> {
    let mut sym = matrix.clone();
    symmetrize_dense_in_place(&mut sym);
    let (evals, _) = FaerEigh::eigh(&sym, Side::Lower)
        .map_err(|e| CustomFamilyError::NumericalFailure { reason: format!("strict pseudo-laplace eigendecomposition failed: {e}") })?;
    let p = sym.nrows();
    let max_abs_eval = evals.iter().fold(0.0_f64, |acc, &ev| acc.max(ev.abs()));
    // Bauer-Fike: |δσ| ≤ p·‖δH‖_∞; n-term fma roundoff gives ‖δH‖_∞ ≤ ε·n·‖H‖,
    // so σ_noise ≤ ε·n·p·‖H‖₂. Tenfold slack absorbs sign cancellations,
    // and a 100·ε floor handles the ‖H‖→0 limit. This `neg_tol` is the
    // INDEFINITENESS-rejection band only: an eigenvalue below `−neg_tol` is a
    // genuine negative curvature (non-stationary β / mis-signed block) and is
    // rejected, not masked (gam#748).
    let eps = f64::EPSILON;
    let eps_np = eps * (accumulation_depth as f64) * (p as f64);
    // `neg_tol` is the INDEFINITENESS-rejection band only: an eigenvalue below
    // `−neg_tol` is a genuine negative curvature (non-stationary β / mis-signed
    // block) and is rejected, not masked (gam#748).
    let neg_tol = (10.0 * eps_np * max_abs_eval).max(100.0 * eps);
    // POSITIVE-eigenspace inclusion for the pseudo-logdet sum. This MUST be the
    // same kept set the analytic REML gradient's trace kernel uses
    // (`laplace_precision_kept_eigenpairs`, the `range(H+Sλ)` Moore–Penrose
    // pinv drop in `joint_penalty_subspace_trace_parts`), or the LAML VALUE
    // `½ log|H+Sλ|₊` and its analytic GRADIENT `½ tr((H+Sλ)⁺ ∂Sλ)` are evaluated
    // over DIFFERENT subspaces and describe DIFFERENT objectives — the "mixing
    // an approximate determinant with exact traces gives ARC a Hessian for a
    // different objective" trap (gam#748).
    //
    // Historically this sum used the Bauer–Fike `neg_tol = 10·ε·n·p·‖H‖`, a
    // factor of ~n/10 LARGER than the kernel's `100·ε·p·‖H‖`. At an oversmoothed
    // marginal-slope ρ probe a penalty-null trend eigenvalue lands in the band
    // `(100·ε·p·‖H‖, 10·ε·n·p·‖H‖)`: DROPPED from the value logdet but KEPT in
    // the gradient kernel, so the analytic outer gradient is the derivative of a
    // different objective than the value. ARC's predicted descent then never
    // matches the actual objective change and the outer optimizer freezes
    // (constant ‖g‖, stuck cost — gam#808). Sharing the kernel's rule here
    // removes the desync at the source.
    let evals_slice = evals.as_slice().ok_or_else(|| {
        "strict pseudo-laplace logdet: the eigenvalue array is not contiguous".to_string()
    })?;
    if evals.iter().any(|&ev| ev < -neg_tol) {
        let min_eval = evals.iter().copied().fold(f64::INFINITY, f64::min);
        let below = evals.iter().filter(|&&ev| ev < -neg_tol).count();
        return Err(CustomFamilyError::NumericalFailure {
            reason: format!(
                "strict pseudo-laplace logdet: {below} eigenvalue(s) below -neg_tol \
             (min(λ)={min_eval:.6e}, max|λ|={max_abs_eval:.6e}, neg_tol={neg_tol:.6e}, εnp={eps_np:.6e}); \
             indefinite joint coefficient Hessian rejected (no δ-ridge masking, gam#748)"
            ),
        });
    }
    Ok(laplace_precision_kept_eigenpairs(evals_slice, penalty_rank)
        .map_err(|reason| CustomFamilyError::NumericalFailure {
            reason: format!("strict pseudo-laplace logdet: {reason}"),
        })?
        .into_iter()
        .map(|index| evals[index].ln())
        .sum())
}

#[cfg(test)]
mod block_penalty_roots_tests {
    use super::*;
    use ndarray::array;

    /// Error-free double-double accumulation for the references below: `TwoSum`
    /// and an FMA `TwoProd` keep each partial result's rounding as a second word,
    /// so a dot product of `q` terms is accurate to `O(q·u²)` relative, far below
    /// every band these pins compare against.
    #[derive(Clone, Copy)]
    struct DoubleDouble {
        hi: f64,
        lo: f64,
    }

    impl DoubleDouble {
        const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

        fn two_sum(a: f64, b: f64) -> Self {
            let hi = a + b;
            let bb = hi - a;
            Self {
                hi,
                lo: (a - (hi - bb)) + (b - bb),
            }
        }

        fn add(self, other: Self) -> Self {
            let s = Self::two_sum(self.hi, other.hi);
            let lo = s.lo + self.lo + other.lo;
            Self::two_sum(s.hi, lo)
        }

        fn product(a: f64, b: f64) -> Self {
            let hi = a * b;
            Self {
                hi,
                lo: a.mul_add(b, -hi),
            }
        }

        fn mul(self, other: Self) -> Self {
            let p = Self::product(self.hi, other.hi);
            let lo = p.lo + self.hi * other.lo + self.lo * other.hi;
            Self::two_sum(p.hi, lo)
        }

        fn scale(self, factor: f64) -> Self {
            self.mul(Self {
                hi: factor,
                lo: 0.0,
            })
        }

        fn value(self) -> f64 {
            self.hi + self.lo
        }
    }

    fn dd_rows(root: &Array2<f64>, vector: &Array1<f64>) -> Vec<DoubleDouble> {
        root.rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .zip(vector.iter())
                    .fold(DoubleDouble::ZERO, |acc, (&r, &v)| {
                        acc.add(DoubleDouble::product(r, v))
                    })
            })
            .collect()
    }

    /// A first-difference penalty on reweighted coefficients: `A = D·W` with
    /// `W = diag(1/(j+3))` rounded to f64, stored as the formed `AᵀA`. Its null
    /// space is `W⁻¹·1` up to that rounding, and the stored matrix, like the
    /// 2923 time block's, is not exactly singular there.
    fn reweighted_difference_block(log_lambda: f64) -> (Vec<ParameterBlockSpec>, Vec<Array1<f64>>) {
        let p = 7;
        let mut a = Array2::<f64>::zeros((p - 1, p));
        for i in 0..p - 1 {
            a[[i, i]] = 1.0 / (i as f64 + 3.0);
            a[[i, i + 1]] = -1.0 / (i as f64 + 4.0);
        }
        let penalty = a.t().dot(&a);
        let spec = ParameterBlockSpec {
            name: "reweighted_difference".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::<f64>::eye(p),
            )),
            offset: Array1::zeros(p),
            penalties: vec![PenaltyMatrix::Dense(penalty)],
            nullspace_dims: vec![1],
            initial_log_lambdas: array![log_lambda],
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        };
        (vec![spec], vec![array![log_lambda]])
    }

    /// The bound on a value's rounding.
    fn band(value: &PenaltyValue) -> f64 {
        gam_linalg::roundoff::accumulation_growth(value.depth) * value.magnitude
    }

    /// Coefficients along the stored penalty's near-null direction `W⁻¹·1`, plus
    /// a small range component: the `λ → ∞` geometry a smoothing parameter
    /// crawling to its limit face produces.
    fn near_null_beta() -> Array1<f64> {
        Array1::from_iter((0..7).map(|j| (j as f64 + 3.0) + 1.0e-3 * (j as f64 - 3.0)))
    }

    /// #2954 (supersedes gam#2959's `block_quadratic_penalty_accumulation_matches_
    /// the_blas_value_2959`): the root-form value matches a double-double reference
    /// of `½λ‖Rβ‖²` on the evaluator's own roots within the band it states, at
    /// every strength up to the `λ = e³⁰` edge. The dense form of the same stored
    /// matrix, evaluated exactly, departs from it by more than that band there:
    /// the stored null eigenvalue times `λ`.
    #[test]
    fn the_root_form_value_is_within_its_band_of_a_double_double_reference_2954() {
        let beta = near_null_beta();
        for log_lambda in [0.0, 15.0, 30.0] {
            let (specs, log_lambdas) = reweighted_difference_block(log_lambda);
            let roots = BlockPenaltyRoots::new(&specs, &log_lambdas, None).expect("roots");
            let evaluated = roots.value(std::slice::from_ref(&beta));
            let term = &roots.terms[0];
            assert_eq!(term.root.nrows(), 6, "declared nullity 1 keeps rank 6");
            let reference = dd_rows(&term.root, &beta)
                .into_iter()
                .fold(DoubleDouble::ZERO, |acc, y| acc.add(y.mul(y)))
                .scale(0.5 * term.lambda)
                .value();
            let gap = (evaluated.value - reference).abs();
            assert!(
                gap <= band(&evaluated),
                "log λ={log_lambda}: root value {:e} against double-double {reference:e}: gap \
                 {gap:.3e} exceeds its band {:.3e}",
                evaluated.value,
                band(&evaluated)
            );
            if log_lambda == 30.0 {
                let stored = specs[0].penalties[0].to_dense();
                let dense_exact = dd_rows(&stored, &beta)
                    .into_iter()
                    .zip(beta.iter())
                    .fold(DoubleDouble::ZERO, |acc, (row, &b)| acc.add(row.scale(b)))
                    .scale(0.5 * term.lambda)
                    .value();
                assert!(
                    (dense_exact - reference).abs() > band(&evaluated),
                    "the stored matrix's exact dense value {dense_exact:e} must depart from \
                     the root form {reference:e} by more than the root band {:.3e} at λ = e³⁰",
                    band(&evaluated)
                );
            }
        }
    }

    /// #2954: value, gradient and curvature are one function. For a quadratic,
    /// `value(β + δ) − value(β) = gᵀδ + ½δᵀHδ` exactly, with `g = S_λβ` and `H =
    /// S_λ` from [`BlockPenaltyRoots::s_lambdas`]. At `λ = e³⁰` the two sides agree
    /// within the two values' bands plus the matrix products' own rounding,
    /// `γ_(r+p+1)·λ(|δ|ᵀ|R|ᵀ|R||β| + ½|δ|ᵀ|R|ᵀ|R||δ|)`.
    #[test]
    fn the_curvature_is_the_hessian_of_the_root_value_at_large_lambda_2954() {
        let (specs, log_lambdas) = reweighted_difference_block(30.0);
        let roots = BlockPenaltyRoots::new(&specs, &log_lambdas, None).expect("roots");
        let beta = near_null_beta();
        let delta = Array1::from_iter((0..7).map(|j| 1.0e-4 * ((j * j) as f64 - 5.0)));
        let (start, end) = (roots.value(&[beta.clone()]), roots.value(&[&beta + &delta]));
        let s_lambda = &roots.s_lambdas()[0];
        let model = delta.dot(&s_lambda.dot(&beta)) + 0.5 * delta.dot(&s_lambda.dot(&delta));
        let term = &roots.terms[0];
        let abs_gram = term.root.mapv(f64::abs).t().dot(&term.root.mapv(f64::abs));
        let abs_delta = delta.mapv(f64::abs);
        let product_band =
            gam_linalg::roundoff::accumulation_growth(term.root.nrows() + term.root.ncols() + 1)
                * term.lambda
                * (abs_delta.dot(&abs_gram.dot(&beta.mapv(f64::abs)))
                    + 0.5 * abs_delta.dot(&abs_gram.dot(&abs_delta)));
        let increment = end.value - start.value;
        let gap = (increment - model).abs();
        let bound = band(&start) + band(&end) + product_band;
        assert!(
            gap <= bound,
            "increment {increment:e} against gᵀδ + ½δᵀHδ = {model:e}: gap {gap:.3e} exceeds \
             {bound:.3e}"
        );
    }
}

#[cfg(test)]
mod penalty_logdet_unify_tests {
    use super::*;
    use gam_solve::estimate::reml::penalty_logdet::PenaltyPseudologdet;
    use ndarray::array;

    /// The penalty-logdet fallback was collapsed onto `strict_exact_pseudo_logdet`
    /// (deleting the ridge-escalating `penalty_logdet_cholesky_fallback`). This
    /// pins that the strict path computes the SAME quantity as the canonical
    /// `PenaltyPseudologdet::value()` the analytic REML gradient differentiates:
    /// the exact positive-eigenspace pseudo-logdet `Σ_{σ>tol} log σ`, so the
    /// fallback can never re-introduce a ridge-biased, gradient-inconsistent
    /// value. Covers both the rank-deficient (null space present) and the
    /// full-rank SPD case.
    #[test]
    fn strict_pseudo_logdet_matches_canonical_penalty_value() {
        // Rank-deficient PSD penalty: 2×2 active block + a structural null dim.
        // Active eigenvalues 1.5 and 2.5 ⇒ pseudo-logdet = ln 1.5 + ln 2.5.
        let s_rank_deficient = array![[2.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 0.0],];
        let expected_deficient = 1.5_f64.ln() + 2.5_f64.ln();
        let strict = strict_exact_pseudo_logdet(&s_rank_deficient, 0, 3).expect("strict logdet");
        let canonical =
            PenaltyPseudologdet::from_components(&[s_rank_deficient.clone()], &[1.0], 0.0)
                .expect("canonical pseudo-logdet")
                .value();
        assert!(
            (strict - expected_deficient).abs() < 1e-10,
            "strict pseudo-logdet {strict} != analytic {expected_deficient}"
        );
        assert!(
            (strict - canonical).abs() < 1e-10,
            "strict pseudo-logdet {strict} != canonical PenaltyPseudologdet value {canonical}"
        );

        // Full-rank SPD penalty: pseudo-logdet = log|S| = ln(det).
        let s_spd = array![[2.0, 0.5], [0.5, 3.0]];
        let expected_spd = (2.0_f64 * 3.0 - 0.5 * 0.5).ln();
        let strict_spd = strict_exact_pseudo_logdet(&s_spd, 0, 2).expect("strict spd logdet");
        let canonical_spd = PenaltyPseudologdet::from_components(&[s_spd.clone()], &[1.0], 0.0)
            .expect("canonical spd pseudo-logdet")
            .value();
        assert!(
            (strict_spd - expected_spd).abs() < 1e-10,
            "strict SPD logdet {strict_spd} != ln(det) {expected_spd}"
        );
        assert!(
            (strict_spd - canonical_spd).abs() < 1e-10,
            "strict SPD logdet {strict_spd} != canonical value {canonical_spd}"
        );
    }
}

//! Evaluates the custom-family hyper-objective over ρ and ψ (joint and EFS variants,
//! shared and public entry points).

use super::*;

/// A family's batched outer-gradient terms must carry one entry per outer hyperparameter
/// (ρ then ψ) in each of their three vectors. A length that disagrees is a family bug, not a
/// decline, so it is reported rather than silently replaced by the generic path.
fn batched_outer_gradient_terms_match(
    batch: &BatchedOuterGradientTerms,
    expected: usize,
) -> Result<(), CustomFamilyError> {
    let lengths = [
        batch.objective_theta.len(),
        batch.trace_h_inv_hdot.len(),
        batch.trace_s_pinv_sdot.len(),
    ];
    if lengths.iter().any(|&len| len != expected) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "batched outer gradient terms: objective_theta/trace_h_inv_hdot/trace_s_pinv_sdot \
                 lengths {}/{}/{} disagree with the {expected} outer hyperparameters",
                lengths[0], lengths[1], lengths[2],
            ),
        });
    }
    Ok(())
}

pub(crate) fn evaluate_custom_family_hyper_internal<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&ConstrainedWarmStart>,
    rho_prior: gam_problem::RhoPrior,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    evaluate_custom_family_hyper_internal_shared(
        family,
        specs,
        options,
        penalty_counts,
        rho_current,
        Arc::new(hyper_layout.clone()),
        warm_start,
        rho_prior,
        eval_mode,
        None,
    )
}

/// The options the ρ-only Laplace criterion's coefficient mode is solved to, where they differ
/// from the caller's: `Some` with `inner_tol` tightened to the stationarity floor, `None` when the
/// caller's options already are the criterion's.
///
/// gam#1820: for a COUPLED family whose joint Hessian depends on β, the
/// exact-Newton LAML outer GRADIENT `½tr(H⁻¹Ḣ)` — including its `D_βH[β_i]`
/// mode-response coupling across blocks — and the inner KKT-residual
/// correction are only mutually consistent at a JOINT-stationary β̂. The
/// inner solve certifies joint stationarity only to `inner_tol` (default
/// 1e-6 ⇒ ‖r‖≈3e-9; a deliberately loose 1e-3 ⇒ ‖r‖≈1.5e-4), and that
/// residual desyncs the analytic trace-gradient from all three autodiff
/// engines / the joint-stationarity requirement. The joint-Newton mode
/// converges quadratically, so tightening the criterion's inner solve to
/// a stationarity floor costs ~one extra step while pinning β̂ at the true
/// optimum where the trace-gradient's block-coupled `D_βH` term is exact.
/// The same accuracy is required for value-only line searches: log|H(β)|
/// has first-order sensitivity to coefficient error even though the
/// penalized likelihood is stationary. Evaluating values at a coarser mode
/// therefore changes the objective seen by the line search relative to its
/// analytic gradient. Coefficient quality belongs to the criterion, not to
/// the requested derivative order (#2668).
/// Restricted to the ρ-only joint path (`psi_dim == 0`): ψ-bearing
/// evaluations already pass through the monotone caller-authority rule in
/// `derivative_quality_options_and_warm_start`; this rule must not impose a
/// second, competing coefficient-quality policy.
///
/// A corrector whose mode the criterion will price solves to these options, so the evaluator
/// consumes the mode as it is instead of solving it again (gam#2973).
pub(crate) fn criterion_inner_solve_options<F: CustomFamily + ?Sized>(
    family: &F,
    options: &BlockwiseFitOptions,
    psi_dim: usize,
) -> Option<BlockwiseFitOptions> {
    const JOINT_LAML_INNER_TOL_FLOOR: f64 = 1e-11;
    let tighten_inner_for_laml = psi_dim == 0
        && include_exact_newton_logdet_h(family, options)
        && family.has_explicit_joint_hessian()
        && options.inner_tol > JOINT_LAML_INNER_TOL_FLOOR;
    tighten_inner_for_laml.then(|| {
        let mut tightened = options.clone();
        tightened.inner_tol = JOINT_LAML_INNER_TOL_FLOOR;
        tightened
    })
}

/// Evaluate the rho-only Laplace criterion in `eval_mode` from a coefficient mode this caller
/// already owns.
///
/// Continuation correctors deliberately produce no determinant artifacts. The
/// endpoint, however, is judged by the same complete criterion as every normal
/// outer evaluation. Consuming the owned mode here avoids a second
/// coefficient solve while leaving the authoritative joint outer evaluator in
/// sole ownership of the endpoint logdet and prior scalar. A derivative-bearing
/// evaluation also files the mode's IFT tangent, which a branch continuation's
/// next sub-step predicts from (gam#2973).
pub(crate) fn evaluate_custom_family_hyper_from_coefficient_mode<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    rho_prior: gam_problem::RhoPrior,
    inner: BlockwiseInnerResult,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let hyper_layout = CustomFamilyHyperLayout::new(
        vec![Vec::<CustomFamilyBlockPsiDerivative>::new(); specs.len()],
        Vec::new(),
        Array1::zeros(0),
    )?;
    evaluate_custom_family_hyper_internal_shared(
        family,
        specs,
        options,
        penalty_counts,
        rho_current,
        Arc::new(hyper_layout),
        None,
        rho_prior,
        eval_mode,
        Some(inner),
    )
}

/// Certify a solved coefficient mode as a mode of the trial point's posterior, and refresh its
/// block predictors: the solve converged, and the family does not prove the converged point is no
/// mode of this posterior (gam#3003). Every published mode passes this one certificate, whichever
/// start it was solved from (gam#3173).
pub(crate) fn certify_inner_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    inner: &mut BlockwiseInnerResult,
    rho_dim: usize,
    psi_dim: usize,
) -> Result<(), CustomFamilyError> {
    // The coefficient solver owns convergence, including curvature and
    // constraint checks. A small residual alone cannot turn an unfinished
    // solve (possibly at a saddle) into a Laplace mode.
    if !inner.converged {
        let theta_dim = rho_dim + psi_dim;
        // #2553: the fact that matters is "this trial point is
        // infeasible", and it belongs in the variant rather than the
        // message. `UnsupportedConfiguration` MEANS the configuration is
        // structurally unsupported — a fatal claim — so encoding a
        // recoverable per-theta condition in it forced every downstream
        // consumer to recover the distinction from prose, and two of them
        // reached opposite verdicts.
        return Err(CustomFamilyError::InnerSolveNotConverged {
            cycles: inner.cycles,
            // Carry the quantity the verdict was taken on. `inner.kkt_residual`
            // is live here and was previously dropped, so the refusal could say
            // only how many cycles ran — which cannot tell a budget-limited
            // solve apart from a stalled one.
            kkt_residual: inner
                .kkt_residual
                .as_ref()
                .map(ProjectedKktResidual::inf_norm),
            kkt_tol: inner
                .kkt_residual
                .as_ref()
                .and_then(ProjectedKktResidual::residual_tol),
            // `kkt_residual` is `None` off a converged iterate BY DESIGN — no
            // caller may trust an IFT correction at a non-KKT point, so that
            // field stays empty here and cannot be the diagnostic. The decision
            // variables the loop's verdict was actually taken on can be
            // reported, and they are what separates "needs more cycles" from
            // "the exact joint stationarity gate is the blocker".
            terminal: inner.terminal_convergence_state.clone(),
            theta_dim,
            rho_dim,
            psi_dim,
            cycle_budget: Some(options.inner_max_cycles.max(1)),
            carrying_block: inner.terminal_carrying_block.clone(),
        });
    }

    refresh_all_block_etas(family, specs, &mut inner.block_states)?;
    // gam#3003: a converged mode the family proves is not a mode of this trial
    // point's posterior refuses the trial point, as an unconverged one does.
    if let Some(refusal) = family
        .coefficient_mode_refusal(
            specs,
            &inner.block_states,
            inner.log_likelihood,
            inner.penalty_value,
            &inner.s_lambdas,
        )
        .map_err(CustomFamilyError::from)?
    {
        return Err(match refusal {
            CoefficientModeRefusal::NotIdentified { reason } => {
                CustomFamilyError::ModeNotIdentified { reason }
            }
        });
    }
    Ok(())
}

/// The pseudo-determinant of each block's penalty, which its value and every derivative in
/// ρ and ψ read, from the eigenspace of the assembled matrix (#192, #318, #2954).
fn penalty_logdet_blocks(
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
) -> Result<Vec<PenaltyPseudologdet>, CustomFamilyError> {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    (0..specs.len())
        .into_par_iter()
        .map(|b| {
            let s_lambda = crate::blockwise_solve::block_s_lambda(b, &specs[b], &per_block[b])?;
            PenaltyPseudologdet::from_assembled(s_lambda, None)
                .map_err(CustomFamilyError::trial_point)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect()
}

fn evaluate_custom_family_hyper_internal_shared<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    warm_start: Option<&ConstrainedWarmStart>,
    rho_prior: gam_problem::RhoPrior,
    eval_mode: EvalMode,
    precomputed_inner: Option<BlockwiseInnerResult>,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    if hyper_layout.block_count() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper layout block count mismatch: got {}, expected {}",
            hyper_layout.block_count(),
            specs.len()
        );
    }

    if penalty_counts.len() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper penalty-count block mismatch: got {}, expected {}",
            penalty_counts.len(),
            specs.len()
        );
    }
    let rho_dim = penalty_counts.iter().sum::<usize>();
    let psi_dim = hyper_layout.len();
    if rho_current.len() != rho_dim {
        crate::bail_dim_custom!(
            "joint hyper rho dimension mismatch: got {}, expected {} (psi={})",
            rho_current.len(),
            rho_dim,
            psi_dim
        );
    }

    let include_logdet_h = include_exact_newton_logdet_h(family, options);
    let include_logdet_s = include_exact_newton_logdet_s(family, options);
    let per_block = split_log_lambdas(rho_current, penalty_counts)?;
    let psi_safe_warm_start =
        warm_start_without_cached_inner_for_psi_derivatives(warm_start, psi_dim > 0);

    let tightened_options = criterion_inner_solve_options(family, options, psi_dim);
    let inner_solve_options = tightened_options.as_ref().unwrap_or(options);
    let mut inner = match precomputed_inner {
        Some(inner) if inner.solved_inner_tol <= inner_solve_options.inner_tol => inner,
        Some(inner) => {
            // Owning a mode does not upgrade its accuracy. Keep its coefficient
            // vector and active face as the corrector seed, and solve the same
            // objective to the accuracy required by this criterion evaluation.
            let seed = constrained_warm_start_from_inner(rho_current, &inner);
            inner_blockwise_fit(family, specs, &per_block, inner_solve_options, Some(&seed))?
        }
        None => inner_blockwise_fit(
            family,
            specs,
            &per_block,
            inner_solve_options,
            psi_safe_warm_start.as_ref().or(warm_start),
        )?,
    };
    certify_inner_mode(family, specs, options, &mut inner, rho_dim, psi_dim)?;
    // gam#2765: the constrained Laplace normalizer's inputs at this mode.
    inner.cone_normalizer = custom_family_cone_normalizer_input(
        family,
        specs,
        options,
        hyper_layout.as_ref(),
        &inner,
    )?;
    let ranges = block_param_ranges(specs);
    let mode = ModeCurvature::at(family, &inner, specs, options)?;
    let jeffreys = OuterJeffreys::at(family, &inner.block_states, specs, &ranges)?;
    // A family that contracts every gradient trace in one pass over its rows supplies the
    // whole gradient, where it differentiates the same objective: no prior on ρ, no
    // Jeffreys curvature, and a mode at its own KKT tolerance. Its terms are the envelope's;
    // the correction `−gᵀq + ½qᵀḢq` for a residual `r = Hq` left at the mode belongs to the
    // evaluator below, and `‖H⁻¹‖` can make it large.
    let at_kkt_tolerance = inner.kkt_residual.as_ref().is_none_or(|residual| {
        residual
            .residual_tol()
            .is_some_and(|tol| residual.as_array().iter().all(|entry| entry.abs() <= tol))
    });
    let batched_gradient = if eval_mode != EvalMode::ValueOnly
        && matches!(rho_prior, gam_problem::RhoPrior::Flat)
        && at_kkt_tolerance
        && batched_outer_gradient_contract_allows_override(
            jeffreys.as_ref().map(|jeffreys| &jeffreys.curvature),
        ) {
        family
            .batched_outer_gradient_terms(
                &mode.states,
                specs,
                hyper_layout.as_ref(),
                rho_current,
                options,
                mode.workspace.clone(),
            )?
            .map(|batch| {
                batched_outer_gradient_terms_match(&batch, rho_dim + psi_dim)?;
                let mut gradient = batch.objective_theta;
                if include_logdet_h {
                    gradient.scaled_add(0.5, &batch.trace_h_inv_hdot);
                }
                if include_logdet_s {
                    gradient.scaled_add(-0.5, &batch.trace_s_pinv_sdot);
                }
                Ok::<_, CustomFamilyError>(gradient)
            })
            .transpose()?
    } else {
        None
    };
    // Beside a batched gradient only the value, or the Hessian, is left to assemble.
    let assembly_mode = if batched_gradient.is_some() && eval_mode == EvalMode::ValueAndGradient {
        EvalMode::ValueOnly
    } else {
        eval_mode
    };
    mode.warm_up(assembly_mode)?;
    // The batched gradient contracts its traces through the family's smooth pseudo-logdet, so the
    // value beside it takes the same convention; the projected generalized determinant (#752)
    // belongs to the evaluator's own gradient.
    let project_hessian_logdet = batched_gradient.is_none() && family.use_projected_penalty_logdet();
    // Decided before the derivative order is looked at, so value screening and derivative
    // assembly price one criterion (gam#2930).
    let completion_priced = criterion_is_projected(
        &inner,
        project_hessian_logdet,
        include_logdet_h,
        include_logdet_s,
        family.pseudo_logdet_mode(),
    ) && jeffreys
        .as_ref()
        .is_some_and(OuterJeffreys::completion_is_differentiable);
    let ext_bundle = if psi_dim > 0 && assembly_mode != EvalMode::ValueOnly {
        Some(PsiCalculus::coordinates(
            family,
            &mode.states,
            specs,
            options,
            &hyper_layout,
            &per_block,
            include_logdet_s
                .then(|| penalty_logdet_blocks(specs, &per_block))
                .transpose()?,
            jeffreys
                .as_ref()
                .and_then(|jeffreys| jeffreys.calculus.as_ref()),
            completion_priced,
            assembly_mode,
        )?)
    } else {
        None
    };
    let drifts = mode.drifts(family, specs);
    let mut result = joint_outer_evaluate(
        &inner,
        specs,
        &per_block,
        rho_current,
        &mode.beta,
        mode.likelihood,
        drifts,
        &ranges,
        include_logdet_h,
        include_logdet_s,
        project_hessian_logdet,
        assembly_mode,
        options,
        rho_prior,
        family.pseudo_logdet_mode(),
        ext_bundle,
        None,
        jeffreys.map(|jeffreys| jeffreys.into_criterion(completion_priced)),
    )?;
    if let Some(gradient) = batched_gradient {
        result.gradient = gradient;
    }
    result.hyper_values = hyper_layout.values().clone();
    Ok(result)
}

pub fn evaluate_custom_family_joint_hyper<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
    eval_mode: EvalMode,
) -> Result<CustomFamilyJointHyperResult, CustomFamilyError> {
    Ok(evaluate_custom_family_joint_hyper_owned(
        family,
        specs,
        options,
        rho_current,
        hyper_layout,
        warm_start,
        eval_mode,
    )?
    .result)
}

/// Evaluate a joint hyperparameter point and retain the exact coefficient mode
/// that produced its objective and derivative payload.
pub fn evaluate_custom_family_joint_hyper_owned<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
    eval_mode: EvalMode,
) -> Result<CustomFamilyJointHyperOwnedResult, CustomFamilyError> {
    let penalty_counts = validate_blockspecs(specs)?;
    let has_psi_derivatives = !hyper_layout.is_empty();
    let (eval_options, strict_warm_start) =
        derivative_quality_options_and_warm_start(options, warm_start, has_psi_derivatives);
    let eval_result = evaluate_custom_family_hyper_internal(
        family,
        specs,
        &eval_options,
        &penalty_counts,
        rho_current,
        hyper_layout,
        strict_warm_start
            .as_ref()
            .map(|w| &w.inner)
            .or_else(|| warm_start.map(|w| &w.inner)),
        gam_problem::RhoPrior::Flat,
        eval_mode,
    )?;
    Ok(outer_eval_result_into_joint_hyper_owned_result(eval_result))
}

pub struct CustomFamilyJointHyperModeSelection {
    pub result: CustomFamilyJointHyperResult,
    pub selected_candidate: usize,
    /// Per start, in order, why it certified no mode; the start past the saddle,
    /// where one certified a mode, is the last entry.
    pub rejected_candidates: Vec<Option<String>>,
    /// Exact owned coefficient mode that produced `result`.
    ///
    /// Crate-internal finalization consumes this directly so a fixed-hyper fit
    /// cannot re-enter the nonconvex inner solver and silently change basins.
    pub(crate) mode: CustomFamilyOwnedMode,
}

/// Preserve the scalar value that ranked a coefficient-mode candidate while
/// proving that derivative assembly still describes that same objective.
///
/// Value-only and derivative-bearing paths can legitimately use different
/// reduction trees, so bitwise equality is not a valid identity test. The
/// outer optimizer already owns the canonical roundoff envelope for two
/// independently assembled values at the same point; mode selection uses that
/// same contract and retains the screened value as the scalar authority.
fn canonicalize_screened_objective(
    screened: f64,
    derivative_sample: f64,
    selected_candidate: usize,
) -> Result<f64, CustomFamilyError> {
    let bound = gam_solve::rho_optimizer::outer_value_agreement_bound(screened, derivative_sample);
    let disagreement = (screened - derivative_sample).abs();
    if !screened.is_finite()
        || !derivative_sample.is_finite()
        || !disagreement.is_finite()
        || disagreement > bound
    {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: format!(
                "best coefficient-mode candidate {selected_candidate} changed profile objective \
                 between value screening and derivative assembly: screened={screened:.16e}, \
                 derivative={derivative_sample:.16e}, disagreement={disagreement:.3e}, \
                 roundoff bound={bound:.3e}"
            ),
        });
    }
    Ok(screened)
}

/// Evaluate the outer criterion at the published mode ([`evaluate_lowest_mode`], gam#3173).
///
/// A caller carries the mode of its accepted iterate, which its search chose. The blocks' own
/// coefficients are the one start it did not choose, so they are added for a family whose inner
/// objective may have several modes.
pub fn evaluate_custom_family_joint_hyper_best_mode_shared<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    candidates: &[Option<CustomFamilyWarmStart>],
    eval_mode: EvalMode,
) -> Result<CustomFamilyJointHyperModeSelection, CustomFamilyError> {
    let mut starts: Vec<Option<&ConstrainedWarmStart>> = candidates
        .iter()
        .map(|start| start.as_ref().map(|start| &start.inner))
        .collect();
    if starts.is_empty() || inner_objective_may_have_several_modes(family) {
        starts.push(None);
    }
    let penalty_counts = validate_blockspecs(specs)?;
    let per_block = split_log_lambdas(rho_current, &penalty_counts)?;
    let has_psi_derivatives = !hyper_layout.is_empty();
    let psi_dim = hyper_layout.len();
    let (eval_options, _) =
        derivative_quality_options_and_warm_start(options, None, has_psi_derivatives);
    let criterion_options = criterion_inner_solve_options(family, &eval_options, psi_dim);
    let solve_options = criterion_options.as_ref().unwrap_or(&eval_options);
    let certify = |start: Option<&ConstrainedWarmStart>| {
        let uncached =
            warm_start_without_cached_inner_for_psi_derivatives(start, has_psi_derivatives);
        let mut inner = inner_blockwise_fit(
            family,
            specs,
            &per_block,
            solve_options,
            uncached.as_ref().or(start),
        )?;
        certify_inner_mode(
            family,
            specs,
            &eval_options,
            &mut inner,
            rho_current.len(),
            psi_dim,
        )?;
        Ok(inner)
    };
    let price = |inner: BlockwiseInnerResult| {
        evaluate_custom_family_hyper_internal_shared(
            family,
            specs,
            &eval_options,
            &penalty_counts,
            rho_current,
            Arc::clone(&hyper_layout),
            None,
            gam_problem::RhoPrior::Flat,
            eval_mode,
            Some(inner),
        )
    };
    let PublishedMode {
        evaluation,
        start: selected_candidate,
        refusals,
    } = evaluate_lowest_mode(family, rho_current, &starts, certify, price)?;

    if !matches!(eval_mode, EvalMode::ValueOnly) {
        validate_requested_best_mode_derivatives(
            &evaluation,
            eval_mode,
            rho_current.len() + psi_dim,
            selected_candidate,
        )?;
    } else if !evaluation.objective.is_finite() {
        return Err(CustomFamilyError::trial_point(
            "the published mode's profile objective is not finite",
        ));
    }
    let owned = outer_eval_result_into_joint_hyper_owned_result(evaluation);
    Ok(CustomFamilyJointHyperModeSelection {
        result: owned.result,
        selected_candidate,
        rejected_candidates: refusals
            .iter()
            .map(|refusal| refusal.as_ref().map(ToString::to_string))
            .collect(),
        mode: owned.mode,
    })
}

/// Upgrade a value-only coefficient-mode selection at the identical hyperpoint
/// into its requested analytic derivative payload without re-entering the
/// nonconvex inner solver.
///
/// Ownership is the identity proof: the supplied selection carries the exact
/// converged `BlockwiseInnerResult` that produced its screened scalar value.
/// Smoothing and family-hyper coordinates must match bit-for-bit; a warm start
/// or numerically-near point is deliberately insufficient.
pub fn upgrade_custom_family_joint_hyper_mode_shared<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    selection: CustomFamilyJointHyperModeSelection,
    eval_mode: EvalMode,
) -> Result<CustomFamilyJointHyperModeSelection, CustomFamilyError> {
    if matches!(eval_mode, EvalMode::ValueOnly) {
        return Ok(selection);
    }

    let CustomFamilyJointHyperModeSelection {
        result: screened_result,
        selected_candidate,
        rejected_candidates,
        mode,
    } = selection;
    let CustomFamilyOwnedMode {
        objective: owned_objective,
        rho: owned_rho,
        hyper_values: owned_hyper_values,
        inner: selected_inner,
        // The derivative evaluation below re-assembles the ψ scores at this mode.
        psi_scores: _,
    } = mode;

    let same_rho = owned_rho.len() == rho_current.len()
        && owned_rho
            .iter()
            .zip(rho_current.iter())
            .all(|(owned, current)| owned.to_bits() == current.to_bits());
    let current_hyper_values = hyper_layout.values();
    let same_hyper_values = owned_hyper_values.len() == current_hyper_values.len()
        && owned_hyper_values
            .iter()
            .zip(current_hyper_values.iter())
            .all(|(owned, current)| owned.to_bits() == current.to_bits());
    if !same_rho || !same_hyper_values {
        return Err(CustomFamilyError::InvalidInput {
            context: "upgrade_custom_family_joint_hyper_mode_shared",
            reason: format!(
                "owned coefficient mode belongs to a different hyperpoint:                  rho_match={same_rho}, family_hyper_match={same_hyper_values}"
            ),
        });
    }
    if owned_objective.to_bits() != screened_result.objective.to_bits() {
        return Err(CustomFamilyError::InvalidInput {
            context: "upgrade_custom_family_joint_hyper_mode_shared",
            reason: format!(
                "owned coefficient mode objective {:.16e} does not match screened authority {:.16e}",
                owned_objective, screened_result.objective,
            ),
        });
    }

    let penalty_counts = validate_blockspecs(specs)?;
    let has_psi_derivatives = !hyper_layout.is_empty();
    let (eval_options, _) =
        derivative_quality_options_and_warm_start(options, None, has_psi_derivatives);
    let mut derivative_eval = evaluate_custom_family_hyper_internal_shared(
        family,
        specs,
        &eval_options,
        &penalty_counts,
        rho_current,
        Arc::clone(&hyper_layout),
        None,
        gam_problem::RhoPrior::Flat,
        eval_mode,
        Some(selected_inner),
    )
    .map_err(|error| CustomFamilyError::UnsupportedConfiguration {
        reason: format!("owned coefficient mode failed requested derivative assembly: {error}"),
    })?;
    let derivative_objective = derivative_eval.objective;
    derivative_eval.objective = canonicalize_screened_objective(
        screened_result.objective,
        derivative_objective,
        selected_candidate,
    )?;
    derivative_eval.criterion_components[0] += derivative_eval.objective - derivative_objective;
    validate_requested_best_mode_derivatives(
        &derivative_eval,
        eval_mode,
        rho_current.len() + hyper_layout.len(),
        selected_candidate,
    )?;
    let owned = outer_eval_result_into_joint_hyper_owned_result(derivative_eval);
    Ok(CustomFamilyJointHyperModeSelection {
        result: owned.result,
        selected_candidate,
        rejected_candidates,
        mode: owned.mode,
    })
}

#[cfg(test)]
mod mode_selection_value_tests {
    use super::*;

    #[test]
    fn screened_objective_is_canonical_within_shared_roundoff_envelope() {
        let screened = 100.0;
        let bound = gam_solve::rho_optimizer::outer_value_agreement_bound(screened, screened);
        let derivative_sample = screened + 0.25 * bound;
        let canonical =
            canonicalize_screened_objective(screened, derivative_sample, 0).expect("same value");
        assert_eq!(canonical.to_bits(), screened.to_bits());

        let inconsistent_sample = screened + 2.0 * bound;
        assert!(
            canonicalize_screened_objective(screened, inconsistent_sample, 0).is_err(),
            "a derivative lane outside the shared roundoff envelope must be rejected"
        );
    }

    /// The fields [`validate_requested_best_mode_derivatives`] reads, with the rest of an
    /// evaluation's payload empty: it looks at the gradient, the objective, the inner solve's
    /// verdict and the outer Hessian, and at nothing else.
    fn requested_payload(
        gradient: Array1<f64>,
        outer_hessian: gam_problem::HessianValue,
        inner_converged: bool,
    ) -> OuterObjectiveEvalResult {
        OuterObjectiveEvalResult {
            objective: 1.5,
            criterion_components: [0.0; 4],
            gradient,
            outer_hessian,
            warm_start: ConstrainedWarmStart {
                rho: Array1::zeros(0),
                block_beta: Vec::new(),
                active_sets: Vec::new(),
                cached_inner: None,
            },
            inner_converged,
            hyper_values: Array1::zeros(0),
            ext_mode_response_cols: None,
            psi_scores: None,
            criterion_rank: None,
            incumbent_mode_excess: None,
            inner_mode_fold: None,
            inner: BlockwiseInnerResult {
                solved_inner_tol: 1e-6,
                block_states: Vec::new(),
                terminal_working_sets: None,
                terminal_likelihood_score: None,
                active_sets: Vec::new(),
                log_likelihood: 0.0,
                penalty_value: 0.0,
                objective: PenalizedObjective::default(),
                cycles: 1,
                converged: inner_converged,
                terminal_convergence_state: None,
                terminal_carrying_block: None,
                block_logdet_h: None,
                block_logdet_s: None,
                s_lambdas: Vec::new(),
                joint_workspace: None,
                kkt_residual: None,
                active_constraints: None,
                objective_state: crate::assembly::InnerObjectiveState::unaugmented(&[], None),
                cone_normalizer: None,
            },
        }
    }

    /// gam#3173: a payload the published mode could not produce AT THIS θ refuses the trial, not
    /// the fit; a payload of the wrong SHAPE is a configuration defect at every θ.
    ///
    /// `is_trial_point_infeasible` is the one question the exact-joint driver asks of this error
    /// (`ExactJointRefusal::into_trial_error`). Grading the θ-local failures
    /// `UnsupportedConfiguration` answered it `false`, so a trial the line search could have
    /// shortened past aborted the whole fit instead. The shape arms are the control: they must
    /// stay structural, or the search would grind through every trial on a defect no θ repairs.
    #[test]
    fn a_payload_the_mode_cannot_produce_here_refuses_the_trial_not_the_fit_3173() {
        let one_by_one = gam_problem::HessianValue::Dense(Array2::from_elem((1, 1), 1.0));
        let steppable = |gradient: Array1<f64>,
                         hessian: gam_problem::HessianValue,
                         inner_converged: bool,
                         eval_mode: EvalMode| {
            let error = validate_requested_best_mode_derivatives(
                &requested_payload(gradient, hessian, inner_converged),
                eval_mode,
                1,
                0,
            )
            .expect_err("this payload is not one the caller can use");
            assert!(
                error.is_trial_point_infeasible(),
                "the outer search must be able to step away from this θ: {error}"
            );
        };
        // A mode whose curvature is indefinite exposes no analytic outer Hessian here.
        steppable(
            Array1::from_vec(vec![0.25]),
            gam_problem::HessianValue::Unavailable,
            true,
            EvalMode::ValueGradientHessian,
        );
        // An inner solve that missed its condition at this θ, and a gradient that is not finite.
        steppable(
            Array1::from_vec(vec![0.25]),
            one_by_one.clone(),
            false,
            EvalMode::ValueAndGradient,
        );
        steppable(
            Array1::from_vec(vec![f64::NAN]),
            one_by_one.clone(),
            true,
            EvalMode::ValueAndGradient,
        );

        // The control: shape. Neither a gradient of the wrong length nor a Hessian of the wrong
        // order becomes right by moving θ.
        let structural = |gradient: Array1<f64>,
                          hessian: gam_problem::HessianValue,
                          eval_mode: EvalMode| {
            let error = validate_requested_best_mode_derivatives(
                &requested_payload(gradient, hessian, true),
                eval_mode,
                1,
                0,
            )
            .expect_err("this payload does not describe a one-coordinate outer point");
            assert!(
                !error.is_trial_point_infeasible(),
                "no θ repairs a payload of the wrong shape: {error}"
            );
        };
        structural(
            Array1::from_vec(vec![0.25, 0.5]),
            one_by_one.clone(),
            EvalMode::ValueAndGradient,
        );
        structural(
            Array1::from_vec(vec![0.25]),
            gam_problem::HessianValue::Dense(Array2::zeros((2, 2))),
            EvalMode::ValueGradientHessian,
        );

        // A gradient request owes no curvature, and a complete payload is refused at neither
        // order: the refusals above are the two failures and not the fixture.
        validate_requested_best_mode_derivatives(
            &requested_payload(
                Array1::from_vec(vec![0.25]),
                gam_problem::HessianValue::Unavailable,
                true,
            ),
            EvalMode::ValueAndGradient,
            1,
            0,
        )
        .expect("a gradient request owes no outer Hessian");
        validate_requested_best_mode_derivatives(
            &requested_payload(Array1::from_vec(vec![0.25]), one_by_one, true),
            EvalMode::ValueGradientHessian,
            1,
            0,
        )
        .expect("a finite analytic 1x1 Hessian completes a one-coordinate payload");
    }
}

/// The derivative payload the published mode owes its caller, and whose refusal each failure is.
///
/// A payload of the wrong SHAPE is a configuration defect: no θ makes a gradient the wrong length
/// or a Hessian the wrong order, so those keep the structural verdict. Everything else refused
/// here is a property of THIS trial point — an inner solve that missed its condition at this θ, a
/// non-finite objective, gradient or curvature, and a mode whose curvature is indefinite so the
/// evaluation exposes no analytic outer Hessian here, which is a property of the surface and not
/// an implementation fault. Grading those `UnsupportedConfiguration` answered `false` to
/// [`CustomFamilyError::is_trial_point_infeasible`], so a θ the outer search could have stepped
/// away from aborted the whole fit instead: the misclassification #2553, #2590 and gam#979's CTN
/// preprocessor each recorded once. A caller that asks for a Hessian its family never declares is
/// a different failure with its own detector — `rho_optimizer::run` refuses that construction by
/// name ("CONFIGURATION CONTRADICTION"), and the exact-joint drivers request curvature only where
/// the declared form carries it.
fn validate_requested_best_mode_derivatives(
    result: &OuterObjectiveEvalResult,
    eval_mode: EvalMode,
    expected_theta_dim: usize,
    selected_candidate: usize,
) -> Result<(), CustomFamilyError> {
    if result.gradient.len() != expected_theta_dim {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "best coefficient-mode candidate {selected_candidate} produced a gradient of {} \
                 coordinates at an outer point of {expected_theta_dim}",
                result.gradient.len()
            ),
        });
    }
    if !result.inner_converged
        || !result.objective.is_finite()
        || result.gradient.iter().any(|value| !value.is_finite())
    {
        return Err(CustomFamilyError::trial_point(format!(
            "best coefficient-mode candidate {selected_candidate} did not produce finite, \
             converged requested derivatives at this trial point"
        )));
    }
    if eval_mode != EvalMode::ValueGradientHessian {
        return Ok(());
    }
    if let Some(dim) = result.outer_hessian.dim()
        && dim != expected_theta_dim
    {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "best coefficient-mode candidate {selected_candidate} produced a {dim}x{dim} \
                 outer Hessian at an outer point of {expected_theta_dim}"
            ),
        });
    }
    if !result.outer_hessian.is_analytic() {
        return Err(CustomFamilyError::trial_point(format!(
            "best coefficient-mode candidate {selected_candidate} exposes no analytic \
             {expected_theta_dim}x{expected_theta_dim} outer Hessian at this trial point"
        )));
    }
    let dense = result
        .outer_hessian
        .materialize_dense()
        .map_err(|error| {
            CustomFamilyError::trial_point(format!(
                "best coefficient-mode candidate {selected_candidate} could not materialize its \
                 outer Hessian at this trial point: {error}"
            ))
        })?
        .ok_or_else(|| {
            CustomFamilyError::trial_point(format!(
                "best coefficient-mode candidate {selected_candidate} did not expose an analytic \
                 outer Hessian at this trial point"
            ))
        })?;
    if dense.dim() != (expected_theta_dim, expected_theta_dim) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "best coefficient-mode candidate {selected_candidate} materialized a {}x{} outer \
                 Hessian at an outer point of {expected_theta_dim}",
                dense.nrows(),
                dense.ncols()
            ),
        });
    }
    if dense.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::trial_point(format!(
            "best coefficient-mode candidate {selected_candidate} materialized a non-finite outer \
             Hessian at this trial point"
        )));
    }
    Ok(())
}

pub(crate) fn derivative_quality_options_and_warm_start(
    options: &BlockwiseFitOptions,
    warm_start: Option<&CustomFamilyWarmStart>,
    has_psi_derivatives: bool,
) -> (BlockwiseFitOptions, Option<CustomFamilyWarmStart>) {
    let mut eval_options = options.clone();
    // With zero ψ coordinates this API is the rho-only outer surface. Preserve
    // its coefficient-solve contract exactly.
    if !has_psi_derivatives {
        return (eval_options, None);
    }

    // A profiled ψ derivative differentiates F_β(β̂, θ) = 0. Its coefficient
    // mode therefore cannot be certified LESS accurately than the caller asked:
    // replacing a tight inner tolerance with a looser outer tolerance changes
    // β̂(θ), while the IFT still treats the selected mode as stationary. That
    // silently made the analytic response disagree with finite differences on
    // the selected Matérn profile (#2460).
    //
    // The relation is one-way. A stricter outer target may require a tighter
    // coefficient solve, but a looser outer target grants no authority to relax
    // the inner stationarity equation. No scale floor or size-dependent escape
    // belongs here: if the requested inner contract cannot be reached, the inner
    // solve must report that honestly instead of returning derivatives of a
    // different profiled objective.
    let derivative_inner_tol = eval_options.inner_tol.min(eval_options.outer_tol);
    let tighten =
        eval_options.inner_max_cycles > 1 && derivative_inner_tol < eval_options.inner_tol;
    let psi_safe_warm_start = warm_start_without_cached_inner_for_psi_derivatives(
        warm_start.map(|warm| &warm.inner),
        true,
    )
    .map(|inner| CustomFamilyWarmStart { inner });
    // The coefficient solve keeps the caller's cycle budget. A budget is not a
    // tolerance: the one-way rule above may tighten the stationarity target, but
    // nothing here raises or lowers the budget. A constructor that passed the
    // outer `max_iter` as the inner budget starved the solve (40 cycles against
    // the family's 1200); the fix was that constructor, not a floor (#2695).
    if !tighten {
        return (eval_options, psi_safe_warm_start);
    }
    eval_options.inner_tol = derivative_inner_tol;
    (eval_options, psi_safe_warm_start)
}

pub fn joint_hyper_options_for_outer_tolerance(
    options: &BlockwiseFitOptions,
    outer_tol: f64,
) -> BlockwiseFitOptions {
    let mut eval_options = options.clone();
    eval_options.outer_tol = eval_options.outer_tol.max(outer_tol);
    eval_options
}

pub(crate) fn evaluate_custom_family_joint_hyper_efs_internal_shared<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<
    (
        gam_problem::EfsEval,
        ConstrainedWarmStart,
        bool,
        BlockwiseInnerResult,
        Option<Array2<f64>>,
    ),
    CustomFamilyError,
> {
    if hyper_layout.block_count() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper layout block count mismatch: got {}, expected {}",
            hyper_layout.block_count(),
            specs.len()
        );
    }
    if penalty_counts.len() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper penalty-count block mismatch: got {}, expected {}",
            penalty_counts.len(),
            specs.len()
        );
    }

    let rho_dim = penalty_counts.iter().sum::<usize>();
    let psi_dim = hyper_layout.len();
    if psi_dim == 0 {
        return Err(CustomFamilyError::InvalidInput {
            context: "evaluate_custom_family_joint_hyper_efs",
            reason: "joint hyper EFS requires at least one ψ coordinate".to_string(),
        });
    }
    if rho_current.len() != rho_dim {
        crate::bail_dim_custom!(
            "joint hyper rho dimension mismatch: got {}, expected {} (psi={})",
            rho_current.len(),
            rho_dim,
            psi_dim
        );
    }

    let include_logdet_h = include_exact_newton_logdet_h(family, options);
    let include_logdet_s = include_exact_newton_logdet_s(family, options);
    let per_block = split_log_lambdas(rho_current, penalty_counts)?;
    let psi_safe_warm_start = warm_start_without_cached_inner_for_psi_derivatives(warm_start, true);
    let mut inner = inner_blockwise_fit(
        family,
        specs,
        &per_block,
        options,
        psi_safe_warm_start.as_ref().or(warm_start),
    )?;
    if !inner.converged {
        let theta_dim = rho_dim + psi_dim;
        log::debug!(
            "[OUTER] custom-family joint-hyper EFS inner solve did not converge after {} cycle(s); \
             skipping joint-hyper EFS derivative assembly for theta_dim={} (rho_dim={}, psi_dim={})",
            inner.cycles,
            theta_dim,
            rho_dim,
            psi_dim,
        );
        let (eval, warm, converged) = nonconverged_outer_efs_result(
            &inner,
            rho_current,
            theta_dim,
            "custom-family joint-hyper EFS non-converged inner solve",
        )
        .map_err(CustomFamilyError::from)?;
        return Ok((eval, warm, converged, inner, None));
    }

    refresh_all_block_etas(family, specs, &mut inner.block_states)?;
    refuse_efs_where_the_cone_normalizer_is_priced(family, specs, &inner.block_states)?;
    let ranges = block_param_ranges(specs);
    let mode = ModeCurvature::at(family, &inner, specs, options)?;
    mode.warm_up(EvalMode::ValueAndGradient)?;
    let total = mode.beta.len();
    // The fixed-point criterion carries no Jeffreys term.
    let ext_bundle = PsiCalculus::coordinates(
        family,
        &mode.states,
        specs,
        options,
        &hyper_layout,
        &per_block,
        include_logdet_s
            .then(|| penalty_logdet_blocks(specs, &per_block))
            .transpose()?,
        None,
        false,
        EvalMode::ValueAndGradient,
    )?;
    if let Some(coord) = ext_bundle.coords.iter().find(|coord| coord.g.len() != total) {
        crate::bail_dim_custom!(
            "joint-hyper EFS psi score length {}, expected {total}",
            coord.g.len()
        );
    }
    // The natural-frame ψ scores `g_j = ∂_{ψ_j} ∇_β F` the owned mode carries
    // to fit assembly (#2677); see `CustomFamilyOwnedMode::psi_scores`.
    let mut psi_scores = Array2::<f64>::zeros((total, ext_bundle.coords.len()));
    for (column, coord) in ext_bundle.coords.iter().enumerate() {
        psi_scores.column_mut(column).assign(&coord.g);
    }
    let drifts = mode.drifts(family, specs);
    let efs_eval = joint_outer_evaluate_efs(
        &inner,
        specs,
        &per_block,
        rho_current,
        &mode.beta,
        mode.likelihood,
        drifts,
        &ranges,
        include_logdet_h,
        include_logdet_s,
        family.use_projected_penalty_logdet(),
        options,
        gam_problem::RhoPrior::Flat,
        family.pseudo_logdet_mode(),
        Some(ext_bundle),
    )?;

    let warm = ConstrainedWarmStart {
        rho: rho_current.clone(),
        block_beta: inner
            .block_states
            .iter()
            .map(|state| state.beta.clone())
            .collect(),
        active_sets: inner.active_sets.clone(),
        cached_inner: Some(cached_inner_mode_from_result(&inner)),
    };

    Ok((efs_eval, warm, inner.converged, inner, Some(psi_scores)))
}

/// Evaluate the joint custom-family hyper-surface in fixed-point form for the
/// outer EFS / hybrid-EFS planners.
pub fn evaluate_custom_family_joint_hyper_efs<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
) -> Result<CustomFamilyJointHyperEfsResult, CustomFamilyError> {
    Ok(evaluate_custom_family_joint_hyper_efs_owned(
        family,
        specs,
        options,
        rho_current,
        hyper_layout,
        warm_start,
    )?
    .result)
}

/// Evaluate the EFS joint hyperparameter map and retain the exact coefficient
/// mode that produced it.
pub fn evaluate_custom_family_joint_hyper_efs_owned<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
) -> Result<CustomFamilyJointHyperEfsOwnedResult, CustomFamilyError> {
    evaluate_custom_family_joint_hyper_efs_owned_shared(
        family,
        specs,
        options,
        rho_current,
        Arc::new(hyper_layout.clone()),
        warm_start,
    )
}

/// Shared-layout variant of
/// [`evaluate_custom_family_joint_hyper_efs_owned`].
pub(crate) fn evaluate_custom_family_joint_hyper_efs_owned_shared<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
) -> Result<CustomFamilyJointHyperEfsOwnedResult, CustomFamilyError> {
    let penalty_counts = validate_blockspecs(specs)?;
    if hyper_layout.block_count() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper layout block count mismatch: got {}, expected {}",
            hyper_layout.block_count(),
            specs.len()
        );
    }
    let hyper_values = hyper_layout.values().clone();
    let (efs_eval, warm_start, inner_converged, inner, psi_scores) = if hyper_layout.is_empty() {
        let (efs_eval, warm_start, inner_converged, inner) = outerobjectiveefs(
            family,
            specs,
            options,
            &penalty_counts,
            rho_current,
            warm_start.map(|w| &w.inner),
            gam_problem::RhoPrior::Flat,
        )
        .map_err(CustomFamilyError::from)?;
        (efs_eval, warm_start, inner_converged, inner, None)
    } else {
        evaluate_custom_family_joint_hyper_efs_internal_shared(
            family,
            specs,
            options,
            &penalty_counts,
            rho_current,
            Arc::clone(&hyper_layout),
            warm_start.map(|w| &w.inner),
        )?
    };
    let mode = CustomFamilyOwnedMode {
        objective: efs_eval.cost,
        rho: warm_start.rho.clone(),
        hyper_values: hyper_values.clone(),
        inner,
        psi_scores,
    };
    Ok(CustomFamilyJointHyperEfsOwnedResult {
        result: outer_efs_result_to_joint_hyper_efs_result(
            efs_eval,
            warm_start,
            inner_converged,
            hyper_values,
        ),
        mode,
    })
}

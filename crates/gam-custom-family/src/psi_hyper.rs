//! Evaluates the custom-family hyper-objective over ρ and ψ.

use super::*;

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
        eval_mode,
        None,
    )
}

/// The options the ρ-only Laplace criterion's mode is solved to, where they are stricter than
/// the caller's.
///
/// The gradient `½tr(H⁻¹Ḣ)` with its response `D_βH[β_i]` is that of the criterion only at a
/// jointly stationary `β̂`, and `log|H(β)|` moves to first order with an error in `β`, so values
/// need the same mode as gradients (gam#1820, #2668). Newton's steps converge quadratically,
/// so the tighter tolerance costs about one of them. An evaluation with ψ coordinates takes
/// its tolerance from [`derivative_quality_options`].
///
/// A corrector whose mode the criterion will price solves to these options too, so the mode is
/// not solved again (gam#2973).
pub(crate) fn criterion_inner_solve_options(
    options: &BlockwiseFitOptions,
    psi_dim: usize,
) -> Option<BlockwiseFitOptions> {
    const CRITERION_INNER_TOL: f64 = 1e-11;
    (psi_dim == 0 && options.inner_tol > CRITERION_INNER_TOL).then(|| BlockwiseFitOptions {
        inner_tol: CRITERION_INNER_TOL,
        ..options.clone()
    })
}

/// Evaluate the Laplace criterion in `eval_mode` at `rho_current` and the family's own parameters
/// `parameters`, from a coefficient mode this caller already owns.
///
/// A derivative-bearing evaluation also files the mode's IFT tangent, which a branch
/// continuation's next sub-step predicts from (gam#2973).
pub(crate) fn evaluate_custom_family_hyper_from_coefficient_mode<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    parameters: Array1<f64>,
    inner: BlockwiseInnerResult,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let hyper_layout = CustomFamilyHyperLayout::of_the_family(specs.len(), parameters)?;
    evaluate_custom_family_hyper_internal_shared(
        family,
        specs,
        options,
        penalty_counts,
        rho_current,
        Arc::new(hyper_layout),
        None,
        eval_mode,
        Some(inner),
    )
}

/// Certify that a coefficient mode's solve converged. Every mode a trial point is priced at passes
/// this one certificate, whichever start it was solved from (gam#3173).
pub(crate) fn certify_inner_mode(
    options: &BlockwiseFitOptions,
    inner: &BlockwiseInnerResult,
    rho_dim: usize,
    psi_dim: usize,
) -> Result<(), CustomFamilyError> {
    if !inner.converged {
        return Err(inner_solve_not_converged_error(inner, options, rho_dim, psi_dim));
    }
    Ok(())
}

fn evaluate_custom_family_hyper_internal_shared<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    warm_start: Option<&ConstrainedWarmStart>,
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

    let per_block = split_log_lambdas(rho_current, penalty_counts)?;

    let tightened_options = criterion_inner_solve_options(options, psi_dim);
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
            warm_start,
        )?,
    };
    certify_inner_mode(options, &inner, rho_dim, psi_dim)?;
    // gam#2765: the constrained Laplace normalizer's inputs at this mode.
    inner.cone_normalizer = custom_family_cone_normalizer_input(
        family,
        specs,
        hyper_layout.as_ref(),
        &inner,
    )?;
    let solved = ModeCurvature::at(family, &inner, specs)?;
    // gam#2748: from here on `family` and `mode` have the curvature the criterion reads.
    let criterion_family = family.criterion_curvature_family();
    let (stationarity, mode) = match criterion_family.as_ref() {
        Some(criterion) => {
            let (remainder, mode) =
                StationarityRemainder::between(family, criterion, &solved, specs, &hyper_layout)?;
            (Some(remainder), mode)
        }
        None => (None, solved),
    };
    let family = criterion_family.as_ref().unwrap_or(family);
    let jeffreys = match inner.jeffreys.take() {
        Some(term) => Some(OuterJeffreys::new(family, &inner.block_states, specs, term)?),
        // The mode was priced before, and that evaluation took the term.
        None if inner.certified_curvature()?.jeffreys.is_some() => {
            OuterJeffreys::at(family, &inner.block_states, specs)?
        }
        None => None,
    };
    mode.warm_up(eval_mode)?;
    // Decided before the derivative order is looked at, so value screening and derivative
    // assembly price one criterion (gam#2930).
    let completion_priced = criterion_is_projected(&inner, family.pseudo_logdet_mode())
        && jeffreys
            .as_ref()
            .is_some_and(OuterJeffreys::completion_is_differentiable);
    let ext_bundle = if psi_dim > 0 && eval_mode != EvalMode::ValueOnly {
        Some(PsiCalculus::coordinates(
            family,
            &mode.states,
            specs,
            &hyper_layout,
            &inner.penalties,
            jeffreys
                .as_ref()
                .map(|jeffreys| &jeffreys.calculus),
            completion_priced,
            eval_mode,
        )?)
    } else {
        None
    };
    let drifts = JointDerivProvider { stationarity, ..mode.drifts(family, specs) };
    let mut result = joint_outer_evaluate(
        &inner,
        &per_block,
        rho_current,
        &mode.beta,
        mode.likelihood,
        drifts,
        specs,
        eval_mode,
        options,
        family.pseudo_logdet_mode(),
        ext_bundle,
        jeffreys.map(|jeffreys| jeffreys.into_criterion(completion_priced)),
    )?;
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
    let eval_options = derivative_quality_options(options, !hyper_layout.is_empty());
    let eval_result = evaluate_custom_family_hyper_internal(
        family,
        specs,
        &eval_options,
        &penalty_counts,
        rho_current,
        hyper_layout,
        warm_start.map(|warm| &warm.inner),
        eval_mode,
    )?;
    Ok(outer_eval_result_into_joint_hyper_owned_result(eval_result))
}

pub struct CustomFamilyJointHyperModeSelection {
    pub result: CustomFamilyJointHyperResult,
    pub selected_candidate: usize,
    /// Per start, in order, why it certified no mode. The starts past a saddle that
    /// certified one follow the given starts.
    pub rejected_candidates: Vec<Option<String>>,
    /// Exact owned coefficient mode that produced `result`.
    ///
    /// Crate-internal finalization consumes this directly so a fixed-hyper fit
    /// cannot re-enter the nonconvex inner solver and silently change basins.
    pub(crate) mode: CustomFamilyOwnedMode,
    /// The fits of the average where the criterion is one along a line; `mode` is then that of the
    /// heaviest. Empty otherwise.
    pub(crate) held: Vec<HeldMode>,
}

impl CustomFamilyJointHyperModeSelection {
    /// What a fit is assembled from: the mode, or the average's mean and covariance as one.
    /// `specs` and `options` are those of its point.
    pub fn into_posterior<F: CustomFamily + Clone + Send + Sync + 'static>(
        self,
        family: &F,
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<CustomFamilyOwnedMode, CustomFamilyError> {
        if self.held.is_empty() {
            return Ok(self.mode);
        }
        let joint = options.joint_penalties.as_deref();
        average_of_held_modes(family, specs, joint, self.held, self.mode.objective)
    }
}

impl CustomFamilyJointHyperOwnedResult {
    /// The result without the caches over the rows that its evaluation built. A later evaluation at
    /// the mode builds them again, so a caller that keeps many modes keeps them like this.
    pub fn without_row_caches(mut self) -> Self {
        self.mode.inner.joint_workspace = None;
        self.mode.inner.cone_normalizer = None;
        self
    }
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
                "an owned coefficient mode changed its profile objective between value \
                 screening and derivative assembly: screened={screened:.16e}, \
                 derivative={derivative_sample:.16e}, disagreement={disagreement:.3e}, \
                 roundoff bound={bound:.3e}"
            ),
        });
    }
    Ok(screened)
}

/// One point of a search that has hyperparameters of its own beside the smoothing strengths: the
/// objective there, how it is solved, and what the criterion is at a mode of it ([`SearchPoint`]).
pub struct JointPoint<'a, F> {
    family: &'a F,
    specs: &'a [ParameterBlockSpec],
    options: BlockwiseFitOptions,
    penalty_counts: Vec<usize>,
    rho: &'a Array1<f64>,
    layout: SharedCustomFamilyHyperLayout,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> SearchPoint for JointPoint<'_, F> {
    fn specs(&self) -> &[ParameterBlockSpec] {
        self.specs
    }

    fn rho(&self) -> &Array1<f64> {
        self.rho
    }

    fn options(&self) -> &BlockwiseFitOptions {
        &self.options
    }

    fn may_have_several_modes(&self) -> bool {
        inner_objective_may_have_several_modes(self.family)
    }

    fn observations(&self) -> f64 {
        self.family.observation_count(self.specs)
    }

    fn certified_mode(
        &self,
        options: &BlockwiseFitOptions,
        start: Option<&ConstrainedWarmStart>,
    ) -> Result<BlockwiseInnerResult, CustomFamilyError> {
        let tightened = criterion_inner_solve_options(options, self.layout.len());
        let inner = inner_blockwise_fit(
            self.family,
            self.specs,
            &split_log_lambdas(self.rho, &self.penalty_counts)?,
            tightened.as_ref().unwrap_or(options),
            start,
        )?;
        certify_inner_mode(options, &inner, self.rho.len(), self.layout.len())?;
        Ok(inner)
    }

    fn price(
        &self,
        options: &BlockwiseFitOptions,
        inner: BlockwiseInnerResult,
        eval_mode: EvalMode,
    ) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
        evaluate_custom_family_hyper_internal_shared(
            self.family,
            self.specs,
            options,
            &self.penalty_counts,
            self.rho,
            Arc::clone(&self.layout),
            None,
            eval_mode,
            Some(inner),
        )
    }
}

impl<'a, F: CustomFamily + Clone + Send + Sync + 'static> JointPoint<'a, F> {
    /// The point with the smoothing strengths `rho` and the other hyperparameters of `layout`, for
    /// which `family` and `specs` were built.
    pub fn new(
        family: &'a F,
        specs: &'a [ParameterBlockSpec],
        options: &BlockwiseFitOptions,
        rho: &'a Array1<f64>,
        layout: SharedCustomFamilyHyperLayout,
    ) -> Result<Self, CustomFamilyError> {
        Ok(Self {
            family,
            specs,
            options: derivative_quality_options(options, !layout.is_empty()),
            penalty_counts: validate_blockspecs(specs)?,
            rho,
            layout,
        })
    }

    pub fn rho(&self) -> &Array1<f64> {
        self.rho
    }

    /// The criterion at the published mode ([`evaluate_lowest_mode`], gam#3173).
    ///
    /// A caller carries the mode of its accepted iterate, which its search chose. The blocks' own
    /// coefficients are the one start it did not choose, so they are added for a family whose inner
    /// objective may have several modes.
    pub fn lowest_mode(
        &self,
        candidates: &[Option<CustomFamilyWarmStart>],
        eval_mode: EvalMode,
    ) -> Result<CustomFamilyJointHyperModeSelection, CustomFamilyError> {
        let mut starts: Vec<Option<&ConstrainedWarmStart>> = candidates
            .iter()
            .map(|start| start.as_ref().map(|start| &start.inner))
            .collect();
        if starts.is_empty() || inner_objective_may_have_several_modes(self.family) {
            starts.push(None);
        }
        let PublishedMode { evaluation, start, refusals } =
            evaluate_lowest_mode(self, &starts, eval_mode)?;
        self.validate(&evaluation, eval_mode, start)?;
        let owned = outer_eval_result_into_joint_hyper_owned_result(evaluation);
        Ok(CustomFamilyJointHyperModeSelection {
            result: owned.result,
            selected_candidate: start,
            rejected_candidates: refusals
                .iter()
                .map(|refusal| refusal.as_ref().map(ToString::to_string))
                .collect(),
            mode: owned.mode,
            held: Vec::new(),
        })
    }

    /// The criterion as the average along `line`, whose first fit starts from `start`.
    pub fn along(
        &self,
        line: &ModeLine,
        start: Option<&CustomFamilyWarmStart>,
        eval_mode: EvalMode,
    ) -> Result<CustomFamilyJointHyperModeSelection, CustomFamilyError> {
        self.averaged(line.average(self, start.map(|start| &start.inner), eval_mode)?, eval_mode)
    }

    fn averaged(
        &self,
        fits: HeldFits,
        eval_mode: EvalMode,
    ) -> Result<CustomFamilyJointHyperModeSelection, CustomFamilyError> {
        let evaluation = fits.evaluation();
        self.validate(&evaluation, eval_mode, 0)?;
        let held = fits.into_modes();
        // The last one made is the evaluation that the search hears of.
        let owned = outer_eval_result_into_joint_hyper_owned_result(evaluation);
        Ok(CustomFamilyJointHyperModeSelection {
            result: owned.result,
            selected_candidate: 0,
            rejected_candidates: Vec::new(),
            mode: owned.mode,
            held,
        })
    }

    /// The line through two solutions of the coefficients here, with the one that has the most mass
    /// ([`ModeLine::through_two_solutions`]). They are looked for from `starts` and from the blocks'
    /// own coefficients.
    pub fn line_through_two_solutions(
        &self,
        starts: &[Option<CustomFamilyWarmStart>],
    ) -> Result<Option<(ModeLine, CustomFamilyWarmStart)>, CustomFamilyError> {
        let mut starts: Vec<_> =
            starts.iter().map(|start| start.as_ref().map(|start| &start.inner)).collect();
        starts.push(None);
        Ok(ModeLine::through_two_solutions(self, &starts)?
            .map(|(line, first)| (line, CustomFamilyWarmStart { inner: first })))
    }

    /// `selection`, which was priced at this very point, with the derivatives of `eval_mode` at its
    /// mode, or at the mode of every place where it is an average. Nothing is solved again.
    pub fn with_derivatives(
        &self,
        selection: CustomFamilyJointHyperModeSelection,
        eval_mode: EvalMode,
    ) -> Result<CustomFamilyJointHyperModeSelection, CustomFamilyError> {
        if matches!(eval_mode, EvalMode::ValueOnly) {
            return Ok(selection);
        }
        let CustomFamilyJointHyperModeSelection {
            result,
            selected_candidate,
            rejected_candidates,
            mode,
            held,
        } = selection;
        if !held.is_empty() {
            let fits = HeldFits::again(result.objective, held, |options, solved| {
                self.derivatives_at(options, solved.result, solved.mode, eval_mode)
            })?;
            return self.averaged(fits, eval_mode);
        }
        let evaluation = self.derivatives_at(&self.options, result, mode, eval_mode)?;
        self.validate(&evaluation, eval_mode, selected_candidate)?;
        let owned = outer_eval_result_into_joint_hyper_owned_result(evaluation);
        Ok(CustomFamilyJointHyperModeSelection {
            result: owned.result,
            selected_candidate,
            rejected_candidates,
            mode: owned.mode,
            held,
        })
    }

    /// The evaluation in `eval_mode` at `mode`, which `options` solved here and whose value is
    /// `screened`.
    fn derivatives_at(
        &self,
        options: &BlockwiseFitOptions,
        screened: CustomFamilyJointHyperResult,
        mode: CustomFamilyOwnedMode,
        eval_mode: EvalMode,
    ) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
        let same_rho = same_bits(&mode.rho, self.rho);
        let same_hyper_values = same_bits(&mode.hyper_values, self.layout.values());
        if !same_rho || !same_hyper_values {
            return Err(CustomFamilyError::InvalidInput {
                context: "the derivatives at an owned mode",
                reason: format!(
                    "the mode belongs to another point: rho_match={same_rho}, \
                     family_hyper_match={same_hyper_values}"
                ),
            });
        }
        let mut evaluation = self.price(options, mode.inner, eval_mode).map_err(|error| {
            CustomFamilyError::UnsupportedConfiguration {
                reason: format!(
                    "owned coefficient mode failed requested derivative assembly: {error}"
                ),
            }
        })?;
        let sampled = evaluation.objective;
        evaluation.objective = canonicalize_screened_objective(screened.objective, sampled)?;
        evaluation.criterion_components[0] += evaluation.objective - sampled;
        evaluation.warm_start = screened.warm_start.inner;
        Ok(evaluation)
    }

    /// Refuses an evaluation without the finite numbers that `eval_mode` asks for.
    fn validate(
        &self,
        evaluation: &OuterObjectiveEvalResult,
        eval_mode: EvalMode,
        selected_candidate: usize,
    ) -> Result<(), CustomFamilyError> {
        if matches!(eval_mode, EvalMode::ValueOnly) {
            return if evaluation.objective.is_finite() {
                Ok(())
            } else {
                Err(CustomFamilyError::trial_point(
                    "the published mode's profile objective is not finite",
                ))
            };
        }
        validate_requested_best_mode_derivatives(
            evaluation,
            eval_mode,
            self.rho.len() + self.layout.len(),
            selected_candidate,
        )
    }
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
            canonicalize_screened_objective(screened, derivative_sample).expect("same value");
        assert_eq!(canonical.to_bits(), screened.to_bits());

        let inconsistent_sample = screened + 2.0 * bound;
        assert!(
            canonicalize_screened_objective(screened, inconsistent_sample).is_err(),
            "a derivative lane outside the shared roundoff envelope must be rejected"
        );
    }

    /// The fields [`validate_requested_best_mode_derivatives`] reads, with the rest of an
    /// evaluation's payload empty: it looks at the gradient, the objective, the inner solve's
    /// verdict and the outer Hessian, and at nothing else.
    fn requested_payload(
        gradient: Array1<f64>,
        outer_hessian: Option<Array2<f64>>,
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
                agreement: None,
            },
            inner_converged,
            hyper_values: Array1::zeros(0),
            ext_mode_response_cols: None,
            psi_scores: None,
            criterion_rank: None,
            incumbent_mode_excess: None,
            inner_mode_fold: None,
            inner: BlockwiseInnerResult {
                converged: inner_converged,
                ..crate::test_support::certified_mode(
                    Vec::new(),
                    BlockPenaltyRoots::default(),
                    Array2::zeros((0, 0)),
                    Array1::zeros(0),
                )
            },
        }
    }

    /// gam#3173: a payload the published mode could not produce at this θ refuses the trial, not
    /// the fit. A payload of the wrong shape is wrong at every θ, and is the control.
    #[test]
    fn a_payload_the_mode_cannot_produce_here_refuses_the_trial_not_the_fit_3173() {
        use EvalMode::{ValueAndGradient, ValueGradientHessian};
        let square = |order: usize| Some(Array2::from_elem((order, order), 1.0));
        // `None` is a payload the caller can use, `Some(true)` a refused trial.
        for (gradient, hessian, inner_converged, eval_mode, refused) in [
            // A mode with indefinite curvature has no analytic outer Hessian here.
            (vec![0.25], None, true, ValueGradientHessian, Some(true)),
            (vec![0.25], square(1), false, ValueAndGradient, Some(true)),
            (vec![f64::NAN], square(1), true, ValueAndGradient, Some(true)),
            (vec![0.25, 0.5], square(1), true, ValueAndGradient, Some(false)),
            (vec![0.25], square(2), true, ValueGradientHessian, Some(false)),
            (vec![0.25], None, true, ValueAndGradient, None),
            (vec![0.25], square(1), true, ValueGradientHessian, None),
        ] {
            let payload = requested_payload(Array1::from_vec(gradient), hessian, inner_converged);
            let verdict = validate_requested_best_mode_derivatives(&payload, eval_mode, 1, 0);
            assert_eq!(
                verdict.as_ref().err().map(CustomFamilyError::is_trial_point_infeasible),
                refused,
                "{verdict:?}"
            );
        }
    }
}

/// Whether the published mode's evaluation carries the derivatives its caller asked for.
///
/// A gradient or a Hessian of the wrong shape is wrong at every θ and stays a structural error.
/// Any other failure belongs to this trial point, so the outer search can step away from it.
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
    let refused = |what: String| {
        CustomFamilyError::trial_point(format!(
            "the outer Hessian of coefficient-mode candidate {selected_candidate} {what}"
        ))
    };
    let dense = result
        .outer_hessian
        .as_ref()
        .ok_or_else(|| refused("is not analytic at this trial point".to_string()))?;
    if dense.dim() != (expected_theta_dim, expected_theta_dim) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "the outer Hessian of coefficient-mode candidate {selected_candidate} is {:?} at \
                 an outer point of {expected_theta_dim}",
                dense.dim()
            ),
        });
    }
    if dense.iter().any(|value| !value.is_finite()) {
        return Err(refused("is not finite".to_string()));
    }
    Ok(())
}

/// The options of a coefficient solve whose mode is differentiated in ψ.
///
/// The derivative reads `F_β(β̂, θ) = 0`, so the mode is solved to the stricter of the inner
/// and the outer tolerance. A looser outer target does not relax the inner equation (#2460),
/// and the cycle budget stays the caller's (#2695).
pub(crate) fn derivative_quality_options(
    options: &BlockwiseFitOptions,
    has_psi_derivatives: bool,
) -> BlockwiseFitOptions {
    let mut options = options.clone();
    if has_psi_derivatives && options.inner_max_cycles > 1 {
        options.inner_tol = options.inner_tol.min(options.outer_tol);
    }
    options
}

pub fn joint_hyper_options_for_outer_tolerance(
    options: &BlockwiseFitOptions,
    outer_tol: f64,
) -> BlockwiseFitOptions {
    let mut eval_options = options.clone();
    eval_options.outer_tol = eval_options.outer_tol.max(outer_tol);
    eval_options
}

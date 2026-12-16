//! The outer search of a custom family: where it starts, what it remembers between
//! evaluations, and how it prices one point.

use super::*;
use gam_solve::estimate::outer_eval_capture::{
    CertificateEvidence, certificate_parts_capture_enabled, peek_certificate_evidence,
    republish_certificate_evidence,
};

/// The mode the certified optimum belongs to.
///
/// Its point, value and gradient must be the certified ones bit for bit. A nonconvex problem
/// can hold another mode with nearly the same numbers.
pub(crate) fn bind_certified_custom_family_terminal_mode(
    terminal: CustomFamilyTerminalMode,
    certified: &gam_solve::rho_optimizer::CertifiedOuterResult,
) -> Result<CustomFamilyOwnedMode, CustomFamilyError> {
    let CustomFamilyTerminalMode { gradient, mode } = terminal;
    let refused = |reason: String| CustomFamilyError::Optimization {
        context: "fit_custom_family terminal mode",
        reason,
    };
    if !same_bits(&mode.rho, certified.rho()) {
        return Err(refused(format!(
            "its smoothing parameters {} do not bitwise match the certified ones {}",
            mode.rho,
            certified.rho()
        )));
    }
    if mode.objective.to_bits() != certified.final_value().to_bits() {
        return Err(refused(format!(
            "its objective {:.17e} does not bitwise match the certified one {:.17e}",
            mode.objective,
            certified.final_value()
        )));
    }
    if !certified.final_gradient().is_some_and(|certified| same_bits(&gradient, certified)) {
        return Err(refused("its gradient does not bitwise match the certified one".to_string()));
    }
    Ok(mode)
}

/// The coefficient mode the outer search starts from, and the rule that chose it (#2661).
///
/// A nonconvex inner objective can hold several modes at one ρ, and then the criterion is a
/// function of ρ only once a rule picks one (#2366). A family's own homotopy at the caller's
/// ρ is the strongest rule, the walk from the most smoothed point `rho_anchor` is the next,
/// and `caller`'s start is what remains. A continuation that cannot certify its choice
/// declines, and the fit records that its mode came from a seed (#2612).
pub(crate) fn starting_coefficient_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    rho_anchor: &Array1<f64>,
    rho0: &Array1<f64>,
    caller: Option<ConstrainedWarmStart>,
) -> (
    Option<ConstrainedWarmStart>,
    gam_solve::model_types::CoefficientModeSelection,
) {
    use gam_solve::model_types::CoefficientModeSelection;
    match coefficient_objective_homotopy_seed(family, specs, options, layout, rho_prior, rho0) {
        Ok(Some(seed)) => {
            return (
                Some(seed.warm_start),
                CoefficientModeSelection::ObjectiveHomotopy { steps: seed.steps },
            );
        }
        Ok(None) => {}
        Err(refusal) => log::debug!("[OUTER] objective homotopy declined: {refusal}"),
    }
    if !inner_objective_may_have_several_modes(family) {
        return (caller, CoefficientModeSelection::UniqueMode);
    }
    match anchored_continuation_seed(family, specs, options, layout, rho_prior, rho_anchor, rho0) {
        Ok(seed) => (
            Some(seed.warm_start),
            CoefficientModeSelection::AnchoredContinuation {
                steps: seed.steps,
                endpoint_discrepancy: seed.endpoint_discrepancy,
            },
        ),
        Err(refusal) => {
            log::debug!("[OUTER] anchored continuation declined: {refusal}");
            (
                caller,
                CoefficientModeSelection::SeedSelected {
                    reason: refusal.to_string(),
                },
            )
        }
    }
}

/// [`evaluate_lowest_mode`] at the smoothing coordinates `rho` of `layout`.
pub(crate) fn evaluate_labeled_lowest_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
    starts: &[Option<&ConstrainedWarmStart>],
    rho_prior: &gam_problem::RhoPrior,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let criterion_options = criterion_inner_solve_options(family, options, 0);
    let solve_options = criterion_options.as_ref().unwrap_or(options);
    let labeled_options = labeled_options_for_rho(options, specs, layout, rho)?;
    let rho_dim = layout.penalty_counts.iter().sum::<usize>();
    evaluate_lowest_mode(
        family,
        rho,
        starts,
        |start| {
            let (mut inner, _) =
                correct_labeled_mode(family, specs, solve_options, layout, rho, start)?;
            certify_inner_mode(family, specs, &labeled_options, &mut inner, rho_dim, 0)?;
            Ok(inner)
        },
        |inner| {
            outerobjective_from_coefficient_mode_labeled(
                family, specs, options, layout, rho, rho_prior, inner, eval_mode,
            )
        },
    )
    .map(|published| published.evaluation)
}

/// The outer criterion of one fit. The search's own history is in [`CustomOuterState`].
pub(crate) struct OuterCriterion<'a> {
    pub(crate) specs: &'a [ParameterBlockSpec],
    pub(crate) options: &'a BlockwiseFitOptions,
    pub(crate) layout: &'a PenaltyLabelLayout,
    pub(crate) rho_prior: &'a gam_problem::RhoPrior,
    /// Where a cold evaluation starts: the mode the fit's rule chose, so that dropping the
    /// history does not change the branch (#2349).
    pub(crate) canonical_start: Option<&'a ConstrainedWarmStart>,
    pub(crate) store:
        Option<&'a crate::custom_family_persistent_warm_start::PersistentCustomFamilyCache>,
    pub(crate) hessian_declared: bool,
}

impl OuterCriterion<'_> {
    /// Price the criterion at `rho` with the derivatives `order` asks for.
    ///
    /// A failure is a statement about this `rho`: the search steps away from it, and a cause
    /// that does not depend on `rho` ends the run once every candidate has met it (#2590).
    pub(crate) fn evaluate<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        outer: &mut CustomOuterState,
        rho: &Array1<f64>,
        order: gam_solve::rho_optimizer::OuterEvalOrder,
    ) -> Result<gam_problem::OuterEval, gam_solve::model_types::EstimationError> {
        use gam_problem::OuterEval;
        use gam_solve::rho_optimizer::OuterEvalOrder;
        let mode = match order {
            OuterEvalOrder::Value => EvalMode::ValueOnly,
            OuterEvalOrder::ValueGradientHessian if self.hessian_declared => {
                EvalMode::ValueGradientHessian
            }
            _ => EvalMode::ValueAndGradient,
        };
        let force_cold = outer.take_force_cold();
        outer.adopt_accepted_steps();
        // A failed evaluation prices no criterion, so it publishes no rank (#2765).
        outer.last_criterion_rank = None;
        outer.last_incumbent_mode_excess = None;
        if mode != EvalMode::ValueOnly {
            outer.terminal_mode = None;
        }
        let seed = SeedIdentity::of(if force_cold {
            self.canonical_start
        } else {
            outer.seed_for(rho)
        });
        let mut answered = false;
        let priced = match outer.published_at(rho, &seed) {
            Some((published, incumbent_mode_excess)) => match published.answer(mode) {
                Some(eval) => {
                    answered = true;
                    Ok(eval)
                }
                None => outerobjective_from_coefficient_mode_labeled(
                    family,
                    self.specs,
                    self.options,
                    self.layout,
                    rho,
                    self.rho_prior,
                    published.evaluation.inner.clone(),
                    mode,
                ),
            }
            .map(|eval| OuterObjectiveEvalResult {
                incumbent_mode_excess,
                warm_start: published.evaluation.warm_start.clone(),
                ..eval
            }),
            None => {
                // Its outer Hessian may hold a whole workspace, and this solve needs the room.
                outer.published = None;
                let starts: Vec<_> = if force_cold {
                    std::iter::once(self.canonical_start)
                        .chain(outer.fixed_starts.iter().map(Option::as_ref))
                        .collect()
                } else {
                    outer.mode_starts_for(rho)
                };
                evaluate_labeled_lowest_mode(
                    family,
                    self.specs,
                    self.options,
                    self.layout,
                    rho,
                    &starts,
                    self.rho_prior,
                    mode,
                )
            }
        };
        let eval = match priced {
            Ok(eval) => eval,
            Err(error) => {
                let refusal = error.into_trial_point();
                outer.record_refusal(refusal.clone());
                return Err(refusal.into());
            }
        };
        if let Some(refusal) = self.refusal(&eval, mode, rho.len()) {
            outer.record_refusal(refusal);
            return Ok(OuterEval::infeasible(rho.len()));
        }
        publish_outer_selected_evaluation(&eval);
        if !answered {
            outer.published = Some(PublishedAt {
                theta: theta_bits(rho),
                seed,
                mode,
                evaluation: eval.clone(),
                evidence: peek_certificate_evidence(),
            });
        }
        outer.last_criterion_rank = eval.criterion_rank;
        outer.last_incumbent_mode_excess = eval.incumbent_mode_excess;
        outer.last_error = None;
        let inner_beta_hint = Some(Array1::from_iter(
            eval.warm_start
                .block_beta
                .iter()
                .flat_map(|beta| beta.iter().copied()),
        ));
        if mode == EvalMode::ValueOnly {
            return Ok(OuterEval::value_only(eval.objective, rho.len(), inner_beta_hint));
        }
        store_persistent_custom_family_warm_start(self.store, self.specs, &eval.warm_start);
        outer.record_first_order_mode(eval.warm_start);
        outer.terminal_mode = Some(CustomFamilyTerminalMode {
            gradient: eval.gradient.clone(),
            mode: CustomFamilyOwnedMode {
                objective: eval.objective,
                rho: rho.clone(),
                hyper_values: Array1::zeros(0),
                inner: eval.inner,
                psi_scores: None,
            },
        });
        Ok(OuterEval {
            cost: eval.objective,
            gradient: eval.gradient,
            hessian: eval.outer_hessian,
            inner_beta_hint,
        })
    }

    /// Why an evaluation at `mode` cannot be used, naming the channel that failed.
    fn refusal(
        &self,
        eval: &OuterObjectiveEvalResult,
        mode: EvalMode,
        dimension: usize,
    ) -> Option<CustomFamilyError> {
        use gam_problem::HessianValue;
        if !eval.inner_converged {
            return Some(inner_solve_not_converged_error(
                &eval.inner,
                self.options,
                dimension,
                0,
            ));
        }
        let requested = mode == EvalMode::ValueGradientHessian;
        let channel = if !eval.objective.is_finite() {
            "the objective is non-finite"
        } else if eval.gradient.iter().any(|value| !value.is_finite()) {
            "the outer gradient is non-finite"
        } else {
            match &eval.outer_hessian {
                HessianValue::Unavailable if requested => {
                    "the outer Hessian was requested and is unavailable"
                }
                HessianValue::Dense(hessian) if hessian.iter().any(|value| !value.is_finite()) => {
                    "the outer Hessian is non-finite"
                }
                HessianValue::Operator(operator) if requested && operator.dim() != dimension => {
                    "the outer Hessian does not match the outer dimension"
                }
                _ => return None,
            }
        };
        Some(CustomFamilyError::trial_point(format!(
            "custom-family outer evaluation refused: {channel} (objective={})",
            eval.objective
        )))
    }

    /// The Fellner–Schall step at `rho`. It exists only at a converged mode.
    pub(crate) fn fixed_point_step<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        outer: &mut CustomOuterState,
        rho: &Array1<f64>,
    ) -> Result<gam_problem::EfsEval, gam_solve::model_types::EstimationError> {
        let refusal = match outerobjectiveefs(
            family,
            self.specs,
            self.options,
            &self.layout.penalty_counts,
            rho,
            outer.seed_for(rho),
            self.rho_prior.clone(),
        ) {
            Ok((step, mode, true, _)) => {
                outer.warm_cache = Some(mode);
                outer.last_error = None;
                return Ok(step);
            }
            Ok((_, _, false, inner)) => {
                inner_solve_not_converged_error(&inner, self.options, rho.len(), 0)
            }
            Err(error) => error.into_trial_point(),
        };
        outer.record_refusal(refusal.clone());
        Err(refusal.into())
    }
}

/// What the outer search remembers between evaluations.
///
/// The criterion must be a function of `θ`, so an evaluation starts from the mode of the last
/// accepted iterate and never from a rejected trial's. Seeding from the last trial made two
/// modes at one `θ` alternate under the line search without end (#2668).
pub(crate) struct CustomOuterState {
    /// The mode of the last accepted iterate, or the caller's seed before there is one.
    pub(crate) warm_cache: Option<ConstrainedWarmStart>,
    pub(crate) reset_warm_cache: Option<ConstrainedWarmStart>,
    /// The mode the fit is built from, once its evaluation is certified.
    pub(crate) terminal_mode: Option<CustomFamilyTerminalMode>,
    /// Why the last failed evaluation failed. A diagnostic only.
    pub(crate) last_error: Option<CustomFamilyError>,
    /// The last coefficient solve of this search that did not converge. Nothing clears it: a
    /// search that ends without a certificate names it even after later finite trials (#2943).
    pub(crate) last_inner_refusal: Option<CustomFamilyError>,
    pub(crate) outer_derivative_pilot: Option<OuterDerivativePilotSchedule>,
    /// Raised by the optimizer to leave a stall that the history of modes caused (#2349).
    pub(crate) force_cold_signal: Arc<AtomicBool>,
    /// Set by the first such signal. Every later evaluation then starts cold, the terminal one
    /// included, so that the certificate reads the surface the search descended.
    pub(crate) force_cold_latched: bool,
    /// Accepted outer steps, counted by the optimizer.
    pub(crate) accepted_step_signal: Arc<AtomicUsize>,
    /// How many of them [`Self::adopt_accepted_steps`] has folded in.
    pub(crate) accepted_steps_adopted: usize,
    /// Whether `warm_cache` is an evaluated iterate's mode and not the caller's seed.
    pub(crate) incumbent_established: bool,
    /// The mode of the latest first-order evaluation, until its step is accepted.
    pub(crate) pending_first_order_mode: Option<ConstrainedWarmStart>,
    /// The mode of the current walk's latest accepted iterate.
    pub(crate) walk_iterate: Option<ConstrainedWarmStart>,
    /// The modes that ended walks last accepted, by the bits of their `θ` (#2627). The terminal
    /// evaluations come after a reset, and start from the winner's own mode here instead of
    /// solving it again from the caller's seed.
    pub(crate) walk_endpoints: Vec<(Vec<u64>, ConstrainedWarmStart)>,
    /// The latest successful evaluation (#979, #3322).
    pub(crate) published: Option<PublishedAt>,
    /// The kept rank of the criterion the latest successful evaluation priced (#2765).
    pub(crate) last_criterion_rank: Option<usize>,
    /// How far the incumbent's own mode sat above the published one there (gam#3173).
    pub(crate) last_incumbent_mode_excess: Option<f64>,
    /// Starts an evaluation solves from as well, to publish the lowest certified mode
    /// ([`evaluate_lowest_mode`], gam#3173), except while the search follows one that they agree
    /// on.
    pub(crate) fixed_starts: Vec<Option<ConstrainedWarmStart>>,
}

fn theta_bits(theta: &Array1<f64>) -> Vec<u64> {
    theta.iter().map(|value| value.to_bits()).collect()
}

/// The bits of a seed's θ and block coefficients. Two solves at one θ from seeds of one
/// identity are one deterministic computation.
#[derive(PartialEq)]
pub(crate) struct SeedIdentity {
    theta: Vec<u64>,
    block_beta: Vec<Vec<u64>>,
}

impl SeedIdentity {
    pub(crate) fn of(seed: Option<&ConstrainedWarmStart>) -> Option<Self> {
        seed.map(|seed| Self {
            theta: theta_bits(&seed.rho),
            block_beta: seed.block_beta.iter().map(theta_bits).collect(),
        })
    }
}

/// A finished evaluation, the `θ` it belongs to and the seed it was solved from.
///
/// An evaluation is one deterministic computation of `θ` and its seed, and a solve that starts
/// at a mode returns it. So a gradient asked for after its value prices this mode and solves
/// nothing, and a request for no more than this evaluation holds is answered by it. The runner
/// asks for the winner's `θ` six times after the search. At another `θ`, or from another seed,
/// nothing here is used.
pub(crate) struct PublishedAt {
    theta: Vec<u64>,
    seed: Option<SeedIdentity>,
    /// The derivatives it was asked for.
    mode: EvalMode,
    evaluation: OuterObjectiveEvalResult,
    /// What it told the certificate that listened to it, if one did (#3331).
    evidence: Option<CertificateEvidence>,
}

impl PublishedAt {
    /// The evaluation, cut to what `mode` asks for. `None` when it holds less, or when a
    /// certificate listens now and none did then: an answer without evidence would leave the
    /// certificate with nothing to stand on.
    fn answer(&self, mode: EvalMode) -> Option<OuterObjectiveEvalResult> {
        if mode != EvalMode::ValueOnly
            && mode != self.mode
            && self.mode != EvalMode::ValueGradientHessian
        {
            return None;
        }
        if certificate_parts_capture_enabled() {
            republish_certificate_evidence(self.evidence.as_ref()?);
        }
        let mut evaluation = self.evaluation.clone();
        if mode != EvalMode::ValueGradientHessian {
            evaluation.outer_hessian = gam_problem::HessianValue::Unavailable;
        }
        Some(evaluation)
    }
}

impl CustomOuterState {
    pub(crate) fn new_with_cold_signal(
        warm_start: Option<ConstrainedWarmStart>,
        force_cold_signal: Arc<AtomicBool>,
        accepted_step_signal: Arc<AtomicUsize>,
    ) -> Self {
        let accepted_steps_adopted = accepted_step_signal.load(Ordering::Relaxed);
        Self {
            warm_cache: warm_start.clone(),
            reset_warm_cache: warm_start,
            terminal_mode: None,
            last_error: None,
            last_inner_refusal: None,
            outer_derivative_pilot: None,
            force_cold_signal,
            force_cold_latched: false,
            accepted_step_signal,
            accepted_steps_adopted,
            incumbent_established: false,
            pending_first_order_mode: None,
            walk_iterate: None,
            walk_endpoints: Vec::new(),
            published: None,
            last_criterion_rank: None,
            last_incumbent_mode_excess: None,
            fixed_starts: Vec::new(),
        }
    }

    /// Install the fit's fixed starts (gam#3173).
    pub(crate) fn with_fixed_starts(
        mut self,
        fixed_starts: Vec<Option<ConstrainedWarmStart>>,
    ) -> Self {
        self.fixed_starts = fixed_starts;
        self
    }

    /// The starts of one outer evaluation at `theta` (gam#3173): [`Self::seed_for`]'s, then the
    /// fit's fixed starts.
    ///
    /// A seed that is already this rule's published mode at bitwise `theta` (a walk's, or the
    /// evaluated incumbent's own) was selected there against the same fixed starts, and solving
    /// them again reproduces that selection, so they are left out. A mode that the search only
    /// followed to `theta` was not.
    pub(crate) fn mode_starts_for(
        &self,
        theta: &Array1<f64>,
    ) -> Vec<Option<&ConstrainedWarmStart>> {
        let key = theta_bits(theta);
        let seed = self.seed_for(theta);
        let is_a_published_mode =
            self.incumbent_established || self.walk_endpoints.iter().any(|(bits, _)| *bits == key);
        let published_here = is_a_published_mode
            && seed.is_some_and(|mode| theta_bits(&mode.rho) == key && !mode.was_followed());
        let fixed: &[Option<ConstrainedWarmStart>] = if published_here {
            &[]
        } else {
            &self.fixed_starts
        };
        std::iter::once(seed)
            .chain(fixed.iter().map(Option::as_ref))
            .collect()
    }

    /// The seed of one outer evaluation at `theta`: the certified mode a walk
    /// accepted at `theta` when there is one, otherwise the incumbent's (#2627,
    /// #2668).
    pub(crate) fn seed_for(&self, theta: &Array1<f64>) -> Option<&ConstrainedWarmStart> {
        let key = theta_bits(theta);
        let endpoint = self
            .walk_endpoints
            .iter()
            .find(|(bits, _)| *bits == key)
            .map(|(_, mode)| mode);
        screened_outer_warm_start(endpoint.or(self.warm_cache.as_ref()), theta)
    }

    /// The latest evaluation where one at `theta` from `seed` would publish its mode again, with
    /// how far the incumbent's own mode sits above that mode.
    pub(crate) fn published_at(
        &self,
        theta: &Array1<f64>,
        seed: &Option<SeedIdentity>,
    ) -> Option<(&PublishedAt, Option<f64>)> {
        let published = self.published.as_ref()?;
        if published.theta != theta_bits(theta) {
            return None;
        }
        if published.seed == *seed {
            return Some((published, published.evaluation.incumbent_mode_excess));
        }
        let block_states = &published.evaluation.inner.block_states;
        let itself = SeedIdentity {
            theta: theta_bits(theta),
            block_beta: block_states.iter().map(|state| theta_bits(&state.beta)).collect(),
        };
        (seed.as_ref() == Some(&itself) && !published.evaluation.warm_start.was_followed())
            .then_some((published, None))
    }

    /// Whether this evaluation starts cold ([`Self::force_cold_latched`]).
    pub(crate) fn take_force_cold(&mut self) -> bool {
        if self.force_cold_signal.swap(false, Ordering::Relaxed) {
            self.force_cold_latched = true;
        }
        self.force_cold_latched
    }

    /// Fold in the steps accepted since the previous evaluation: the pending mode is the
    /// accepted iterate's and becomes the seed.
    pub(crate) fn adopt_accepted_steps(&mut self) {
        let reported = self.accepted_step_signal.load(Ordering::Relaxed);
        if reported == self.accepted_steps_adopted {
            return;
        }
        self.accepted_steps_adopted = reported;
        if let Some(mode) = self.pending_first_order_mode.take() {
            self.accept_iterate(mode);
        }
    }

    fn accept_iterate(&mut self, mode: ConstrainedWarmStart) {
        self.walk_iterate = Some(mode.clone());
        self.warm_cache = Some(mode);
    }

    /// Record the mode of a first-order evaluation. The first one after a reset is the walk's
    /// starting iterate and seeds at once, without an agreement to follow ([`StartAgreement`]).
    /// A later one waits for its step to be accepted.
    pub(crate) fn record_first_order_mode(&mut self, mode: ConstrainedWarmStart) {
        if self.incumbent_established {
            self.pending_first_order_mode = Some(mode);
        } else {
            self.accept_iterate(ConstrainedWarmStart { agreement: None, ..mode });
            self.incumbent_established = true;
        }
    }

    pub(crate) fn record_refusal(&mut self, refusal: CustomFamilyError) {
        if matches!(refusal, CustomFamilyError::InnerSolveNotConverged { .. }) {
            self.last_inner_refusal = Some(refusal.clone());
        }
        self.last_error = Some(refusal);
    }

    pub(crate) fn with_outer_derivative_pilot(
        mut self,
        schedule: Option<OuterDerivativePilotSchedule>,
    ) -> Self {
        self.outer_derivative_pilot = schedule;
        self
    }

    pub(crate) fn begin_exact_polish(&mut self) -> bool {
        let transitioned = self
            .outer_derivative_pilot
            .as_ref()
            .is_some_and(OuterDerivativePilotSchedule::enter_exact_phase);
        if transitioned {
            // The pilot's modes belong to the sampled measure. Its last one is a start only,
            // and what the other starts reached there says nothing about the exact likelihood.
            if let Some(mode) = self.warm_cache.as_mut() {
                mode.agreement = None;
            }
            self.reset_warm_cache = self.warm_cache.clone();
            self.terminal_mode = None;
            self.last_error = None;
            self.walk_endpoints.clear();
            self.walk_iterate = None;
            self.published = None;
            self.pending_first_order_mode = None;
        }
        transitioned
    }

    pub(crate) fn reset(&mut self) {
        // The optimizer stops after it reports the last step accepted, so that step is still
        // pending here (#2627).
        self.adopt_accepted_steps();
        if let Some(mode) = self.walk_iterate.take() {
            let key = theta_bits(&mode.rho);
            self.walk_endpoints.retain(|(bits, _)| *bits != key);
            self.walk_endpoints.push((key, mode));
        }
        self.warm_cache = self.reset_warm_cache.clone();
        self.terminal_mode = None;
        self.incumbent_established = false;
        self.pending_first_order_mode = None;
        self.accepted_steps_adopted = self.accepted_step_signal.load(Ordering::Relaxed);
    }

    pub(crate) fn seed_cached_beta(
        &mut self,
        rho_dim: usize,
        specs: &[ParameterBlockSpec],
        beta: &Array1<f64>,
    ) -> Result<gam_solve::rho_optimizer::SeedOutcome, EstimationError> {
        // The realized basis ranks can differ between fits that share a smoothing seed, such as
        // two folds of one model. The smoothing seed then stands alone.
        let widths: Vec<usize> = specs.iter().map(|spec| spec.design.ncols()).collect();
        if beta.len() != widths.iter().sum::<usize>() {
            return Ok(gam_solve::rho_optimizer::SeedOutcome::Incompatible);
        }
        let warm_start = constrained_warm_start_from_cached_beta(rho_dim, &widths, beta)?;
        self.reset_warm_cache = Some(warm_start.clone());
        self.warm_cache = Some(warm_start);
        // A caller's seed β is not an evaluated incumbent (#2668).
        self.incumbent_established = false;
        self.pending_first_order_mode = None;
        self.last_error = None;
        Ok(gam_solve::rho_optimizer::SeedOutcome::Installed)
    }
}

/// The mode the latest evaluation with derivatives priced, beside the gradient it reported.
pub(crate) struct CustomFamilyTerminalMode {
    pub(crate) gradient: Array1<f64>,
    pub(crate) mode: CustomFamilyOwnedMode,
}

/// Hand an evaluation's criterion components and coefficients to an outer-seed probe, where one
/// is listening on this thread.
pub(crate) fn publish_outer_selected_evaluation(result: &OuterObjectiveEvalResult) {
    if !gam_solve::estimate::outer_eval_capture::outer_seed_capture_armed() {
        return;
    }
    gam_solve::estimate::outer_eval_capture::record_outer_criterion_components(
        result.objective,
        result.criterion_components,
    );
    let selected_beta = Array1::from_iter(
        result
            .inner
            .block_states
            .iter()
            .flat_map(|state| state.beta.iter().copied()),
    );
    gam_solve::estimate::outer_eval_capture::record_outer_selected_mode(
        selected_beta,
        result.ext_mode_response_cols.clone(),
    );
}

#[cfg(test)]
mod test_support {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use super::{ConstrainedWarmStart, CustomOuterState};

    impl CustomOuterState {
        /// Test-only constructor: fresh private cold-reeval (#2349) and
        /// accepted-step (#2668) signals, for tests that exercise neither.
        pub(crate) fn new(warm_start: Option<ConstrainedWarmStart>) -> Self {
            Self::new_with_cold_signal(
                warm_start,
                Arc::new(AtomicBool::new(false)),
                Arc::new(AtomicUsize::new(0)),
            )
        }
    }
}

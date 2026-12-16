//! The outer search of a custom family: where it starts, what it remembers between
//! evaluations, and how it prices one point.

use super::*;

/// Bind one evaluator-owned coefficient mode to the optimizer-owned terminal
/// certificate and consume the carrier on success.
///
/// Every comparison is bitwise. Numerically close state is not interchangeable
/// provenance for a nonconvex profiled objective, and there is deliberately no
/// warm-start/re-evaluation fallback when any part of the identity differs.
pub(crate) fn bind_certified_custom_family_terminal_mode(
    terminal: CustomFamilyTerminalMode,
    certified_outer: &gam_solve::rho_optimizer::CertifiedOuterResult,
) -> Result<CustomFamilyOwnedMode, CustomFamilyError> {
    let certified_gradient = certified_outer.final_gradient().ok_or_else(|| {
        CustomFamilyError::Optimization {
            context: "fit_custom_family terminal gradient ownership",
            reason: "certified outer result retained no exact analytic terminal gradient; no fit was assembled"
                .to_string(),
        }
    })?;
    if !same_bits(&terminal.theta, certified_outer.rho()) {
        return Err(CustomFamilyError::InvalidInput {
            context: "fit_custom_family terminal theta identity",
            reason: format!(
                "terminal coefficient mode does not bitwise match the certified outer \
                 hyperparameter vector: terminal.theta={:?} vs certified.rho={:?}",
                terminal.theta.as_slice().unwrap_or(&[]),
                certified_outer.rho().as_slice().unwrap_or(&[]),
            ),
        });
    }
    if terminal.objective.to_bits() != certified_outer.final_value().to_bits() {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family terminal objective identity",
            reason: format!(
                "terminal coefficient-mode objective does not bitwise match the certified outer objective: terminal={:.17e}, certified={:.17e}",
                terminal.objective,
                certified_outer.final_value(),
            ),
        });
    }
    if !same_bits(&terminal.gradient, certified_gradient) {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family terminal gradient identity",
            reason: "terminal coefficient-mode gradient does not bitwise match the optimizer-owned analytic certificate gradient"
                .to_string(),
        });
    }
    if terminal.mode.objective.to_bits() != terminal.objective.to_bits()
        || !same_bits(&terminal.mode.rho, &terminal.theta)
    {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family terminal carrier identity",
            reason: "terminal outer payload and its owned coefficient mode have different objective or hyperparameter bits"
                .to_string(),
        });
    }
    Ok(terminal.mode)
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
                correct_labeled_laplace_mode(family, specs, solve_options, layout, rho, start)?;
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
            outer.begin_terminal_evaluation();
        }
        let starts = if force_cold {
            outer.cold_mode_starts_for(rho, self.canonical_start)
        } else {
            outer.mode_starts_for(rho)
        };
        let eval = match evaluate_labeled_lowest_mode(
            family,
            self.specs,
            self.options,
            self.layout,
            rho,
            &starts,
            self.rho_prior,
            mode,
        ) {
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
        // The next evaluation at this very θ is served the mode found here (#979, #3322).
        if force_cold {
            outer.record_cold_mode(rho, self.canonical_start, eval.warm_start.clone());
        } else if mode == EvalMode::ValueOnly {
            let seed = SeedIdentity::of(outer.seed_for(rho));
            outer.record_value_probe(rho, seed, eval.warm_start.clone());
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
        outer.install_terminal_mode(
            rho,
            eval.objective,
            &eval.gradient,
            CustomFamilyOwnedMode {
                objective: eval.objective,
                rho: rho.clone(),
                hyper_values: Array1::zeros(0),
                inner: eval.inner,
                psi_scores: None,
            },
        );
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
            outer.warm_start_for(rho),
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

pub(crate) struct CustomOuterState {
    /// Inner mode of the incumbent outer iterate, the seed of every search
    /// evaluation. Only an accepted iterate replaces it (#2668). When every trial
    /// wrote its own mode here, the next trial started from wherever the last one
    /// converged. The objective then depended on search history, and two
    /// converged inner modes at one ρ alternated under the line search without
    /// end: on row 30 of #2668, probes 1e-4 apart priced 348.108 and 351.557.
    pub(crate) warm_cache: Option<ConstrainedWarmStart>,
    pub(crate) reset_warm_cache: Option<ConstrainedWarmStart>,
    /// Exact derivative-bearing coefficient mode installed by the most recent
    /// analytic outer evaluation.
    ///
    /// This is deliberately an ownership slot rather than a warm-start cache:
    /// `CustomFamilyOwnedMode` is non-`Clone`, so fit assembly can consume the
    /// one inner result that produced the certified objective and derivatives
    /// without re-entering the (potentially nonconvex) coefficient solver.
    pub(crate) terminal_mode: Option<CustomFamilyTerminalMode>,
    /// Typed refusal from the last failed or infeasible objective evaluation.
    ///
    /// This is diagnostic evidence only; it never authorizes a fit. Keeping the
    /// source whole lets terminal reporting render it once and lets tests or
    /// downstream classifiers inspect exact inner convergence fields without
    /// parsing text.
    pub(crate) last_error: Option<CustomFamilyError>,
    /// The most recent uncertified inner solve any evaluation of this search
    /// raised, recorded by [`Self::record_refusal`].
    ///
    /// Unlike [`Self::last_error`], no later evaluation, reset or reseed clears
    /// it. When the search ends uncertified it becomes
    /// `OuterSmoothingFailed::search_inner_refusal`, which the fit boundary names
    /// even when finite trials ran after it (#2943).
    pub(crate) last_inner_refusal: Option<CustomFamilyError>,
    pub(crate) outer_derivative_pilot: Option<OuterDerivativePilotSchedule>,
    /// #2349 — one-shot "re-evaluate COLD" pulse shared with the outer
    /// cost-stall guard (via `OuterProblem::with_stuck_stall_cold_reeval_signal`).
    /// The guard raises it when it grants a STUCK-stall escape; the outer-eval
    /// closures observe it, drop the warm cache for that evaluation, and latch
    /// [`Self::force_cold_latched`] so the remainder of the outer run stays on
    /// the trajectory-independent COLD surface.
    pub(crate) force_cold_signal: Arc<AtomicBool>,
    /// Latched once the cold-reeval pulse has fired: every subsequent outer
    /// evaluation re-solves the inner problem cold, so the profiled objective
    /// ARC sees is a consistent function of ρ (no warm-start hysteresis) and the
    /// optimizer can descend past the near-separating stall. Survives
    /// [`Self::reset`] on purpose — the terminal certificate must be measured on
    /// the same cold surface the descent used (see `reset`).
    pub(crate) force_cold_latched: bool,
    /// Accepted outer steps, advanced by the optimizer's accept observer through
    /// the channel `OuterProblem::with_stuck_stall_cold_reeval_signal` wires.
    pub(crate) accepted_step_signal: Arc<AtomicUsize>,
    /// How many of those steps [`Self::adopt_accepted_steps`] has folded in.
    pub(crate) accepted_steps_adopted: usize,
    /// Whether `warm_cache` already holds an evaluated incumbent's mode rather
    /// than the caller's seed.
    pub(crate) incumbent_established: bool,
    /// Mode of the latest converged first-order evaluation since the last
    /// accepted step, held until the optimizer reports that step accepted.
    pub(crate) pending_first_order_mode: Option<ConstrainedWarmStart>,
    /// Certified mode of the current walk's latest accepted iterate: the walk's
    /// starting iterate, then each iterate the optimizer accepts (#2627).
    pub(crate) walk_iterate: Option<ConstrainedWarmStart>,
    /// Certified modes of the walks a reset has ended, keyed by the bits of the θ
    /// each walk last accepted (#2627).
    ///
    /// An evaluation at a θ a walk accepted is solved from that iterate's own
    /// certified mode, the rule `ExactCoefficientModeBranch` applies to the
    /// exact-joint drivers (gam#2765). The terminal certification resets before
    /// each of its installations at the winner's θ, and a reset leaves the
    /// caller's seed. Without this, every one of those installations re-solved
    /// from that seed the mode the walk had already certified at θ: six identical
    /// cold 26-cycle solves, about 61 s, on the event-history prior-centred fit
    /// (job 1212656). Solved from the certified mode, each is a same-ρ reuse, and
    /// finalize and certify still start from one state (#2334). A filed mode is
    /// a start, not a value: the inner solve reuses it only when its own same-ρ
    /// check accepts it under the evaluation's current contract, and otherwise
    /// seeds β from it. One mode per walk, not per iterate: inside a walk the
    /// incumbent's own θ is served by `warm_cache`.
    pub(crate) walk_endpoints: Vec<(Vec<u64>, ConstrainedWarmStart)>,
    /// The converged mode of the latest value probe, filed under the bits of its θ and
    /// the identity of the seed it was solved from (#979).
    ///
    /// A line search prices a trial θ by value, then asks for the gradient at the same θ,
    /// and both lanes start from the same seed. The second lane's inner solve therefore
    /// re-derives this mode: on the n=2000 BMS flex fit, 12 value/gradient pairs at 12 θ,
    /// every pair with matching cycle counts (job 1244570). The mode is served only at
    /// bitwise that θ, and only while [`Self::seed_for`] still returns a seed of the same
    /// identity. So it seeds no other θ (#2668), and a seed that moved never inherits it.
    /// Like a walk endpoint it is a start, not a value: the inner solve reuses it only
    /// when its own same-ρ check accepts it.
    pub(crate) value_probe: Option<ValueProbeMode>,
    /// Kept rank of the criterion the most recent successful evaluation priced (#2765),
    /// published to the outer search through `OuterObjective::criterion_rank`.
    pub(crate) last_criterion_rank: Option<usize>,
    /// How far the incumbent's own mode sat above the mode the most recent successful
    /// evaluation published (gam#3173), through `OuterObjective::incumbent_mode_excess`.
    pub(crate) last_incumbent_mode_excess: Option<f64>,
    /// The fit's fixed starts (gam#3173): every evaluation also solves a mode from each, and
    /// publishes the certified mode with the lowest penalized objective ([`evaluate_lowest_mode`]).
    pub(crate) fixed_starts: Vec<Option<ConstrainedWarmStart>>,
}

fn theta_bits(theta: &Array1<f64>) -> Vec<u64> {
    theta.iter().map(|value| value.to_bits()).collect()
}

/// What an inner solve's result depends on in its seed: the bits of the seed's θ, block
/// coefficients and active sets, and whose objective a carried cached mode was solved
/// for. Two solves at one θ from seeds of one identity are one deterministic computation.
#[derive(PartialEq)]
pub(crate) struct SeedIdentity {
    theta: Vec<u64>,
    block_beta: Vec<Vec<u64>>,
    active_sets: Vec<Option<Vec<usize>>>,
    cached_objective: Option<crate::assembly::InnerObjectiveState>,
}

impl SeedIdentity {
    pub(crate) fn of(seed: Option<&ConstrainedWarmStart>) -> Option<Self> {
        seed.map(|seed| Self {
            theta: theta_bits(&seed.rho),
            block_beta: seed.block_beta.iter().map(theta_bits).collect(),
            active_sets: seed.active_sets.clone(),
            cached_objective: seed
                .cached_inner
                .as_ref()
                .map(|cached| cached.objective_state.clone()),
        })
    }
}

/// A converged value probe's mode with the θ it priced and the seed it was solved from.
pub(crate) struct ValueProbeMode {
    theta: Vec<u64>,
    seed: Option<SeedIdentity>,
    mode: ConstrainedWarmStart,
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
            value_probe: None,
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

    /// The starts of one outer evaluation at `theta` (gam#3173): the incumbent's
    /// ([`Self::warm_start_for`]), then the fit's fixed starts.
    ///
    /// A start that is already this rule's published mode at bitwise `theta` (a value probe's, a
    /// walk's, or the evaluated incumbent's own) was selected there against the same fixed
    /// starts, and solving them again at `theta` reproduces that selection, so they are left out.
    pub(crate) fn mode_starts_for(
        &self,
        theta: &Array1<f64>,
    ) -> Vec<Option<&ConstrainedWarmStart>> {
        let key = theta_bits(theta);
        let seed = self.seed_for(theta);
        let published_here = self.walk_endpoints.iter().any(|(bits, _)| *bits == key)
            || self
                .value_probe
                .as_ref()
                .is_some_and(|probe| probe.theta == key && probe.seed == SeedIdentity::of(seed))
            || (self.incumbent_established
                && self
                    .warm_cache
                    .as_ref()
                    .is_some_and(|mode| theta_bits(&mode.rho) == key));
        let fixed: &[Option<ConstrainedWarmStart>] = if published_here {
            &[]
        } else {
            &self.fixed_starts
        };
        std::iter::once(self.warm_start_for(theta))
            .chain(fixed.iter().map(Option::as_ref))
            .collect()
    }

    /// The starts of one outer evaluation at `theta` once the cold-reeval latch holds
    /// (#2349): the canonical seed and the fit's fixed starts, unless the latest filed mode
    /// ([`Self::record_cold_mode`]) was solved at bitwise `theta` from a canonical seed of
    /// this identity (#3322).
    ///
    /// A cold evaluation is one deterministic computation of θ and the canonical seed, so
    /// solving it again at that θ reproduces the filed selection, and the filed mode is served
    /// alone. Without this every cold value probe's gradient, and every re-evaluation of the
    /// terminal point, solved all three starts again: 12 s of a 19 s outer iteration on the
    /// event-history risk-set centred fit. Like a value probe's mode it is a start, not a
    /// value: the inner solve reuses it only when its own same-ρ check accepts it.
    pub(crate) fn cold_mode_starts_for<'a>(
        &'a self,
        theta: &Array1<f64>,
        canonical: Option<&'a ConstrainedWarmStart>,
    ) -> Vec<Option<&'a ConstrainedWarmStart>> {
        match &self.value_probe {
            Some(probe)
                if probe.theta == theta_bits(theta)
                    && probe.seed == SeedIdentity::of(canonical) =>
            {
                vec![Some(&probe.mode)]
            }
            _ => std::iter::once(canonical)
                .chain(self.fixed_starts.iter().map(Option::as_ref))
                .collect(),
        }
    }

    /// File the selected mode of a converged cold evaluation at `theta`, value probe or
    /// first-order, solved from the canonical seed `canonical` (#3322). It replaces the
    /// previous filed mode, and [`Self::cold_mode_starts_for`] serves it at bitwise `theta`.
    pub(crate) fn record_cold_mode(
        &mut self,
        theta: &Array1<f64>,
        canonical: Option<&ConstrainedWarmStart>,
        mode: ConstrainedWarmStart,
    ) {
        self.record_value_probe(theta, SeedIdentity::of(canonical), mode);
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

    /// The start of one outer evaluation at `theta`: the latest value probe's mode when
    /// it priced bitwise this θ from a seed of the identity [`Self::seed_for`] returns now,
    /// otherwise that seed (#979).
    pub(crate) fn warm_start_for(&self, theta: &Array1<f64>) -> Option<&ConstrainedWarmStart> {
        let seed = self.seed_for(theta);
        match &self.value_probe {
            Some(probe) if probe.theta == theta_bits(theta) && probe.seed == SeedIdentity::of(seed) => {
                Some(&probe.mode)
            }
            _ => seed,
        }
    }

    /// File a converged value probe's mode at `theta`, solved from a seed of identity
    /// `seed` (#979). It replaces the previous probe's.
    pub(crate) fn record_value_probe(
        &mut self,
        theta: &Array1<f64>,
        seed: Option<SeedIdentity>,
        mode: ConstrainedWarmStart,
    ) {
        self.value_probe = Some(ValueProbeMode {
            theta: theta_bits(theta),
            seed,
            mode,
        });
    }

    /// Observe the shared cold-reeval pulse (consuming it) and the sticky
    /// latch: returns `true` when this and every following outer evaluation
    /// must re-solve the inner problem COLD (#2349). The pulse is raised by the
    /// outer cost-stall guard on a STUCK-stall escape; once seen it latches for
    /// the remainder of the run so ARC descends a consistent surface.
    pub(crate) fn take_force_cold(&mut self) -> bool {
        if self.force_cold_signal.swap(false, Ordering::Relaxed) {
            self.force_cold_latched = true;
        }
        self.force_cold_latched
    }

    /// Fold in every outer step the optimizer accepted since the previous
    /// evaluation (#2668). Called at the head of each search evaluation and by
    /// [`Self::reset`].
    ///
    /// The accept observer fires once the accepted iterate's first-order
    /// evaluation has run, so the pending mode is that iterate's, and it becomes
    /// the seed. A move the observer never reports leaves the older incumbent
    /// seeding, which still does not depend on any rejected trial.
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

    /// Record the inner mode of a converged first-order evaluation (#2668).
    ///
    /// The first one after a reset is the search's starting iterate and seeds at
    /// once. Every later one waits until [`Self::adopt_accepted_steps`] sees its
    /// step accepted, and a trial the optimizer rejects is replaced by the next
    /// trial's mode without ever seeding. Value probes record nothing.
    pub(crate) fn record_first_order_mode(&mut self, mode: ConstrainedWarmStart) {
        if self.incumbent_established {
            self.pending_first_order_mode = Some(mode);
        } else {
            self.accept_iterate(mode);
            self.incumbent_established = true;
        }
    }

    /// Record the typed refusal of one objective evaluation. An uncertified
    /// inner solve is also kept as the search's whole-search record, which
    /// neither a later evaluation nor a reset clears (#2943).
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
            // The sampled pilot's final converged inner mode is the exact
            // stage's warm baseline. `run_outer_uncertified` resets before its
            // seed loop, so promote the live cache into the reset slot first.
            self.reset_warm_cache = self.warm_cache.clone();
            self.terminal_mode = None;
            self.last_error = None;
            // The pilot's certified modes were solved on the sampled measure, so
            // none of them is the exact stage's certified mode at its θ (#2627).
            self.walk_endpoints.clear();
            self.walk_iterate = None;
            self.pending_first_order_mode = None;
        }
        transitioned
    }

    pub(crate) fn reset(&mut self) {
        // A reset ends the walk. Its last accepted iterate is usually still
        // pending, because the optimizer reports the final step accepted and then
        // stops, so no evaluation folds it in (#2627). Fold it in and file the
        // walk's certified mode under its θ before the caller's seed replaces the
        // incumbent.
        self.adopt_accepted_steps();
        if let Some(mode) = self.walk_iterate.take() {
            let key = theta_bits(&mode.rho);
            self.walk_endpoints.retain(|(bits, _)| *bits != key);
            self.walk_endpoints.push((key, mode));
        }
        self.warm_cache = self.reset_warm_cache.clone();
        self.terminal_mode = None;
        // The reset seed is the caller's, not an evaluated incumbent, and steps
        // accepted before the reset belong to the previous search (#2668).
        self.incumbent_established = false;
        self.pending_first_order_mode = None;
        self.accepted_steps_adopted = self.accepted_step_signal.load(Ordering::Relaxed);
        // #2349: the cold-reeval latch deliberately SURVIVES reset. `reset` runs
        // between screened seeds/retries AND immediately before terminal
        // certification (run.rs finalize/certify); clearing it there would
        // re-evaluate `result.rho` WARM — reintroducing the very warm-start
        // hysteresis whose descent found that point on the COLD surface, and the
        // certificate would disagree with the trajectory that produced it. Once
        // any evaluation has revealed the near-separating stall, the whole fit
        // (all remaining seeds and the terminal certificate) stays on the
        // consistent cold surface.
    }

    /// Begin one derivative-bearing outer evaluation transaction.
    ///
    /// Clearing happens before any fallible work. Only
    /// [`Self::install_terminal_mode`] commits a replacement, so every error or
    /// infeasible return leaves the state empty rather than exposing an older
    /// coefficient basin as terminal evidence.
    pub(crate) fn begin_terminal_evaluation(&mut self) {
        self.terminal_mode = None;
    }

    pub(crate) fn install_terminal_mode(
        &mut self,
        theta: &Array1<f64>,
        objective: f64,
        gradient: &Array1<f64>,
        mode: CustomFamilyOwnedMode,
    ) {
        self.terminal_mode = Some(CustomFamilyTerminalMode {
            theta: theta.clone(),
            objective,
            gradient: gradient.clone(),
            mode,
        });
    }

    pub(crate) fn seed_cached_beta(
        &mut self,
        rho_dim: usize,
        specs: &[ParameterBlockSpec],
        beta: &Array1<f64>,
    ) -> Result<gam_solve::rho_optimizer::SeedOutcome, EstimationError> {
        // A seed β whose length disagrees with this fit's per-block
        // coefficient widths is NOT an error: the outer warm-start cache
        // looks up a *row-relaxed* prefix (`cache_seed_key`), so two folds
        // of the same model share an ρ-dim and transfer ρ, but their
        // realized basis ranks — hence the flattened inner β length — are
        // row-population dependent and legitimately differ across folds
        // (the LOSO p=37-vs-p=85 case). Cross-length β transfer is the job
        // of the gauge-projected `FitArtifact` channel, which re-expresses
        // the parent's raw β into this fold's reduced subspace. Here we
        // simply decline the incompatible β and let the (already-installed)
        // ρ seed stand — a ρ-only resume, never a full cold start.
        let expected = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
        if beta.len() != expected {
            return Ok(gam_solve::rho_optimizer::SeedOutcome::Incompatible);
        }
        let warm_start = constrained_warm_start_from_cached_beta(rho_dim, specs, beta)?;
        self.reset_warm_cache = Some(warm_start.clone());
        self.warm_cache = Some(warm_start);
        // A caller's seed β is not an evaluated incumbent (#2668).
        self.incumbent_established = false;
        self.pending_first_order_mode = None;
        self.last_error = None;
        Ok(gam_solve::rho_optimizer::SeedOutcome::Installed)
    }
}

/// Sealed terminal payload owned by the custom-family outer objective.
///
/// `theta`, `objective`, and `gradient` are retained bit-for-bit beside the
/// coefficient mode so the optimizer's certified result can be bound to the
/// exact evaluator state before fit assembly consumes it.
pub(crate) struct CustomFamilyTerminalMode {
    pub(crate) theta: Array1<f64>,
    pub(crate) objective: f64,
    pub(crate) gradient: Array1<f64>,
    pub(crate) mode: CustomFamilyOwnedMode,
}

/// Publish an evaluation's criterion decomposition and its selected coefficient
/// mode to an in-flight outer-seed probe. A no-op outside a probe evaluation.
///
/// Every custom-family outer evaluator that owns a converged inner mode calls
/// this, so a probe lent at a seed sees the mode the evaluation priced whichever
/// route (ρ-only or joint-hyper) the fit took.
pub(crate) fn publish_outer_selected_evaluation(result: &OuterObjectiveEvalResult) {
    // An ordinary fit pays a thread-local read here, not a coefficient copy per
    // outer evaluation (#2460).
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

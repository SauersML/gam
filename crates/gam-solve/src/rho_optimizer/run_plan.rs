use super::*;

/// The criterion value and iteration count a first-order run ended at, when it ended by
/// converging or stalling: the ends at which the search may cross into the stratum of a
/// trial it refused for keeping a different rank (#2765). A budget verdict or a failure
/// crosses nothing. A run whose every probe was refused stalled where it started, and
/// the guard published that start (#3219).
fn stratum_run_end(
    outcome: &Result<Solution, BfgsError>,
    cost_stall_exit: &Mutex<Option<CostStallExit>>,
) -> Option<(f64, usize)> {
    match outcome {
        Ok(solution) => Some((solution.final_value, solution.iterations)),
        Err(BfgsError::LineSearchFailed { last_solution, .. }) => {
            Some((last_solution.final_value, last_solution.iterations))
        }
        Err(BfgsError::ObjectiveFailed { message }) if message == COST_STALL_CONVERGED_SENTINEL => {
            cost_stall_exit
                .lock()
                .ok()
                .and_then(|slot| slot.as_ref().map(|exit| (exit.value, exit.iterations)))
        }
        Err(_) => None,
    }
}

/// Where a trust-region run stopped without claiming convergence: its budget ran out, or its region
/// shrank to nothing without an accepted step. The certificate judges that point anew (#1476,
/// #2953). Where the guard of the cost stall saw a lower feasible iterate, that one is it: the last
/// one can be a corner of the box that shrinks a supported trend to nothing (#1371).
fn stopped_run_checkpoint(
    context: &str,
    stop: &str,
    last_solution: Solution,
    best_feasible: Option<CostStallExit>,
    the_plan: OuterPlan,
) -> OuterResult {
    // The guard's domain-wall evidence describes its incumbent point, so it travels
    // with the last iterate only when that iterate IS the incumbent (#3400).
    let wall_refusals = best_feasible
        .as_ref()
        .filter(|best| outer_theta_bitwise_eq(&best.rho, &last_solution.final_point))
        .map_or(0, |best| best.wall_refusals);
    match best_feasible {
        Some(best)
            if best.value.is_finite()
                && (!last_solution.final_value.is_finite()
                    || best.value < last_solution.final_value) =>
        {
            log::debug!(
                "[OUTER] {context}: {stop} last iterate (value={:.6e}) is worse than the best \
                 feasible iterate seen (value={:.6e}); substituting the best iterate so a \
                 degenerate box-corner does not over-shrink a supported penalty direction \
                 (#1371). The substituted iterate is a non-converged checkpoint, never a \
                 converged fit (#1476).",
                last_solution.final_value,
                best.value,
            );
            // The run spent its whole budget; `best.iterations` is only the index of
            // the iterate adopted here.
            best_iterate_checkpoint(best, last_solution.iterations, the_plan)
        }
        _ => {
            let mut result = solution_into_outer_result(last_solution, false, the_plan);
            result.domain_wall_refusals = wall_refusals;
            result
        }
    }
}

/// Let a trust-region run's result carry the refusals after its last accepted step.
fn with_refused_trials(
    outcome: Result<OuterResult, EstimationError>,
    ledger: &AcceptedStepLedger,
) -> Result<OuterResult, EstimationError> {
    outcome.map(|mut result| {
        result.refused_trials = ledger.refused_since_accepted();
        result
    })
}

/// What the cost-stall guard knows of a domain edge beside its best point (#3400), where the run
/// stopped at that point (`at`), and zero elsewhere.
fn published_wall_refusals(exit: &Mutex<Option<CostStallExit>>, at: &Array1<f64>) -> usize {
    exit.lock()
        .ok()
        .and_then(|slot| {
            slot.as_ref()
                .filter(|exit| outer_theta_bitwise_eq(&exit.rho, at))
                .map(|exit| exit.wall_refusals)
        })
        .unwrap_or(0)
}

/// The cost-stall guard's best feasible accepted iterate as a non-converged
/// checkpoint of a run that spent `iterations`.
fn best_iterate_checkpoint(
    best: CostStallExit,
    iterations: usize,
    the_plan: OuterPlan,
) -> OuterResult {
    let mut result = outer_result_with_gradient_norm(
        best.rho,
        best.value,
        iterations,
        Some(best.grad_norm),
        false,
        the_plan,
    );
    result.origin = OuterResultOrigin::ArcBestIterateSubstitution;
    result.domain_wall_refusals = best.wall_refusals;
    result
}

/// Adds what was spent before a new start to what the new start reports (#2817).
fn with_enclosing_attempt_ledger(
    outcome: PlanRunOutcome,
    spent_seed_iterations: usize,
) -> PlanRunOutcome {
    match outcome {
        PlanRunOutcome::Converged(mut result) => {
            result.iterations = result.iterations.saturating_add(spent_seed_iterations);
            PlanRunOutcome::Converged(result)
        }
        PlanRunOutcome::Exhausted(mut checkpoint) => {
            checkpoint.iterations = checkpoint.iterations.saturating_add(spent_seed_iterations);
            PlanRunOutcome::Exhausted(checkpoint)
        }
        other => other,
    }
}

/// The one point the search starts from: the caller's `initial_rho` where its length fits, else
/// `heuristic_log_lambdas`, else `ρ = 0`, which is `λ = 1` on the normalized penalties. It is
/// clamped into the model's domain (SPEC 20, #2902).
///
/// A search has one start. From a point that does not certify the search goes on by the
/// certificate's own evidence, never from an unrelated lattice point. A second search runs only
/// where a caller has shown that a lower basin exists: a custom family's declared levels
/// (gnomon#2359), or the standard path's face of least penalty (#1561).
pub(crate) fn outer_start_point(
    config: &OuterConfig,
    n_params: usize,
    model_domain_bounds: &(Array1<f64>, Array1<f64>),
) -> Result<Array1<f64>, EstimationError> {
    if let Some(initial) = config.initial_rho.as_ref()
        && initial.len() == n_params
    {
        return Ok(initial.clone());
    }
    let envelope = gam_problem::OrderedRhoBounds::envelope(
        model_domain_bounds.0.iter().copied(),
        model_domain_bounds.1.iter().copied(),
    )?;
    Ok(match config.heuristic_log_lambdas.as_deref() {
        Some(heuristic) if heuristic.len() == n_params => {
            heuristic.iter().map(|&value| envelope.clamp(value)).collect()
        }
        _ => Array1::from_elem(n_params, envelope.clamp(0.0)),
    })
}

/// The direction without a minimum that a custom family's inner solve reported, where a block's
/// penalty can close it.
fn ray_restoration_in(err: &EstimationError) -> Option<&gam_problem::RayRestoration> {
    let EstimationError::CustomFamily(error) = err else {
        return None;
    };
    match error.descending_ray_exit()? {
        gam_problem::DescendingRayExit::Closable(ray) => Some(ray),
        // No block's penalty opposes an unpenalized ray, so no raised strength
        // closes it.
        gam_problem::DescendingRayExit::Unpenalized => None,
    }
}

/// How far a strength may be raised to close such a direction, and how often: once for each
/// coordinate of ρ.
#[derive(Clone, Copy)]
struct RayRestorationDomain<'a> {
    upper: &'a Array1<f64>,
    rho_dim: usize,
}

/// Evaluate a seed. Where the inner solve finds a direction without a minimum, it names the block
/// whose penalty is too weak and the ratio that would close it (#2695). The seed is then
/// under-penalized and no failure: the strengths are raised by that ratio and it is evaluated
/// again, up to the domain's upper end and as often as ρ has coordinates. After that the first
/// refusal is returned.
///
/// The evidence of the evaluation comes with it (#3018).
fn eval_seed_restoring_rays(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    seed: &mut Array1<f64>,
    order: OuterEvalOrder,
    domain: RayRestorationDomain<'_>,
    context: &str,
    seed_idx: usize,
) -> Result<(OuterEval, crate::estimate::outer_eval_capture::CertificateEvidence), EstimationError> {
    let RayRestorationDomain { upper, rho_dim } = domain;
    let mut restorations = 0usize;
    loop {
        // Taken for each attempt on its own, so that a refused one's evidence does not reach the
        // seed (#3018).
        let (attempt, evidence) = super::bridges::evaluate_with_certificate_evidence(true, || {
            obj.eval_with_order(seed, order)
        });
        let err = match attempt {
            Ok(eval) => return Ok((eval, evidence)),
            Err(err) => err,
        };
        let Some(ray) = ray_restoration_in(&err) else {
            return Err(err);
        };
        if restorations >= rho_dim {
            log::debug!(
                "[OUTER] {context}: seed {seed_idx} still descends a ray after {restorations} \
                 restorations (one per rho coordinate); refusing it as evaluated: {ray}"
            );
            return Err(err);
        }
        let mut restored = seed.clone();
        // All of the block's strengths raised by `ln r` close the direction. Where some are at
        // their ceiling, raising the others is a smaller step the same way, and the loop evaluates
        // and raises again (#2695).
        let mut capped: Vec<(usize, f64, f64)> = Vec::new();
        let mut raised_any = false;
        for &j in &ray.rho_indices {
            let Some(current) = restored.get(j).copied() else {
                return Err(err);
            };
            let ceiling = upper.get(j).copied().unwrap_or(f64::INFINITY);
            // Beyond the domain's upper end the step goes to that end: a block that collapses to
            // its null space is a result (#2812).
            let raised = (current + ray.log_strength_ratio).min(ceiling);
            if !(raised.is_finite() && raised > current) {
                capped.push((j, current, ceiling));
                continue;
            }
            restored[j] = raised;
            raised_any = true;
        }
        if !raised_any {
            // No strength the model admits closes this direction.
            log::debug!(
                "[OUTER] {context}: seed {seed_idx} descends a ray whose every coordinate is \
                 already at its domain ceiling ({}); no admissible penalty strength closes it, \
                 so refusing it as evaluated: {ray}",
                capped
                    .iter()
                    .map(|(j, current, ceiling)| format!(
                        "rho[{}]={current:.4} vs ceiling {ceiling:.4}",
                        native_coordinate(config.native_coordinate_order.as_deref(), *j)
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            return Err(err);
        }
        if !capped.is_empty() {
            log::debug!(
                "[OUTER] {context}: seed {seed_idx} raises the {} coordinate(s) of this block \
                 that still have room and leaves {} at the ceiling ({}); the block gains less \
                 than the ray's full {:.4}, which is a step along it, not past it",
                ray.rho_indices.len() - capped.len(),
                capped.len(),
                capped
                    .iter()
                    .map(|(j, current, ceiling)| format!(
                        "rho[{}]={current:.4} vs ceiling {ceiling:.4}",
                        native_coordinate(config.native_coordinate_order.as_deref(), *j)
                    ))
                    .collect::<Vec<_>>()
                    .join(", "),
                ray.log_strength_ratio,
            );
        }
        log::debug!(
            "[OUTER] {context}: seed {seed_idx} is under-penalized, not failed — {ray}; \
             restoring rho{:?} from {:?} to {:?} and re-evaluating",
            native_coordinates(config.native_coordinate_order.as_deref(), &ray.rho_indices),
            ray.rho_indices.iter().map(|&j| seed[j]).collect::<Vec<_>>(),
            ray.rho_indices.iter().map(|&j| restored[j]).collect::<Vec<_>>(),
        );
        *seed = restored;
        restorations += 1;
    }
}

/// A solver's claim that the certificate has accepted. Only this enters `best`, so that a status
/// flag ranks nothing.
struct CertifiedOuterCandidate(OuterResult);

impl CertifiedOuterCandidate {
    fn from_solver_claim(
        obj: &mut dyn OuterObjective,
        config: &OuterConfig,
        context: &str,
        mut candidate: OuterResult,
    ) -> Result<Self, (OuterResult, EstimationError)> {
        // A screening, without a Hessian (#2359). A stationary point with the wrong curvature
        // passes here and is refused at the end.
        match certify_outer_optimality_with_fidelity(
            obj,
            config,
            context,
            &mut candidate,
            CertificationFidelity::Screening,
        ) {
            Ok(certificate) => {
                candidate.criterion_certificate = Some(certificate);
                Ok(Self(candidate))
            }
            Err(error) => Err((candidate, error)),
        }
    }

    fn result(&self) -> &OuterResult {
        &self.0
    }

    fn into_result(self) -> OuterResult {
        self.0
    }
}

fn retain_best_outer_checkpoint(slot: &mut Option<OuterResult>, candidate: OuterResult) {
    let improves = candidate.final_value.is_finite()
        && slot.as_ref().is_none_or(|checkpoint| {
            !checkpoint.final_value.is_finite() || candidate.final_value < checkpoint.final_value
        });
    if improves {
        *slot = Some(candidate);
    }
}

/// The objective, the seed and its box, for an
/// [`OuterSeedProbe`](crate::estimate::outer_eval_capture::OuterSeedProbe). Every evaluation starts
/// from the seed's own inner start, as the seed's evaluation does, and without the cap on inner
/// iterations.
struct RunnerSeedProbe<'a> {
    obj: &'a mut dyn OuterObjective,
    config: &'a OuterConfig,
    context: &'a str,
    layout: crate::estimate::outer_eval_capture::OuterSeedLayout,
}

impl crate::estimate::outer_eval_capture::OuterSeedProbe for RunnerSeedProbe<'_> {
    fn layout(&self) -> &crate::estimate::outer_eval_capture::OuterSeedLayout {
        &self.layout
    }

    fn evaluate(
        &mut self,
        theta: &Array1<f64>,
        order: crate::estimate::outer_eval_capture::OuterSeedOrder,
    ) -> Result<crate::estimate::outer_eval_capture::OuterSeedEvaluation, EstimationError> {
        if theta.len() != self.layout.seed.len() {
            return Err(EstimationError::InvalidInput(format!(
                "outer-seed probe received theta_dim={} at a seed of dim {}",
                theta.len(),
                self.layout.seed.len()
            )));
        }
        self.obj.reset();
        install_matching_initial_inner_seed(
            &mut *self.obj,
            self.config,
            &self.layout.seed,
            self.context,
        )?;
        crate::estimate::outer_eval_capture::begin_outer_seed_capture();
        let evaluated = match order {
            crate::estimate::outer_eval_capture::OuterSeedOrder::Value => {
                self.obj.eval_cost(theta).map(|cost| (cost, None, None))
            }
            crate::estimate::outer_eval_capture::OuterSeedOrder::ValueAndGradient => self
                .obj
                .eval_with_order(theta, OuterEvalOrder::ValueAndGradient)
                .map(|eval| (eval.cost, Some(eval.gradient), None)),
            crate::estimate::outer_eval_capture::OuterSeedOrder::ValueGradientHessian => self
                .obj
                .eval_with_order(theta, OuterEvalOrder::ValueGradientHessian)
                .map(|eval| (eval.cost, Some(eval.gradient), eval.hessian)),
        };
        let published = crate::estimate::outer_eval_capture::end_outer_seed_capture();
        let (cost, gradient, hessian) = evaluated?;
        Ok(published.into_evaluation(cost, gradient, hessian))
    }
}

/// One attempt with one plan. The new starts from a saddle and from a lower evaluated state are
/// taken only with `allow_certify_reseed`, and a retry runs without, so that none recurses.
pub(crate) fn run_outer_with_plan(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    cap: &OuterCapability,
    the_plan: &OuterPlan,
    allow_certify_reseed: bool,
) -> Result<PlanRunOutcome, EstimationError> {
    let model_domain_bounds = outer_model_domain_bounds_template(config, cap.n_params);
    let bounds_template = outer_search_bounds_template(config, cap.n_params);
    let seed_as_generated = project_to_bounds(
        &outer_start_point(config, cap.n_params, &model_domain_bounds)?,
        Some(&bounds_template),
    );
    let seed_idx = 0usize;

    // The certified winner, when the search from the start certifies.
    let mut best: Option<CertifiedOuterCandidate> = None;
    // The lowest state the search ended on without a certificate. The next attempt may start from
    // it, and a certified optimum has to lie no higher (#2596, #2627). It begins with an earlier
    // attempt's (#2953).
    let mut best_checkpoint: Option<OuterResult> = config.carried_checkpoint.clone();
    // The lower point beside a certified saddle, for one new start (#2357).
    let mut saddle_escape_reseed_point: Option<Array1<f64>> = None;
    // Every refusal of the start, with its typed error.
    let mut seed_rejections: Vec<SeedRejection> = Vec::new();
    let layout = cap.theta_layout();
    let mut started_seeds = 0usize;
    // Iterations spent by the search this attempt started (#2817).
    let mut spent_seed_iterations: usize = 0;

    'seed_attempt: {
        // The derived start, or that with a block's strengths raised (#2695).
        let mut seed_owned = seed_as_generated.clone();
        let seed = &mut seed_owned;
        log::debug!(
            "[OUTER] {context}: entering the outer search from the single derived start on \
             {the_plan}"
        );
        obj.reset();
        if let Some(observer) =
            crate::estimate::outer_eval_capture::take_outer_seed_observer(cap.psi_dim)
        {
            // A probe must not decide the fit it observes. If it fails, which is common at a cold
            // start on a spatial basis, there is a warning, and the objective is reset either way,
            // so that the search is the same as without it.
            let mut runner_probe = RunnerSeedProbe {
                obj: &mut *obj,
                config,
                context,
                layout: crate::estimate::outer_eval_capture::OuterSeedLayout {
                    seed: seed.clone(),
                    native_seed: match &config.native_coordinate_order {
                        Some(order) => permute_to_native(seed, order),
                        None => seed.clone(),
                    },
                    lower: bounds_template.0.clone(),
                    upper: bounds_template.1.clone(),
                    rho_dim: cap.theta_layout().rho_dim(),
                    psi_dim: cap.psi_dim,
                },
            };
            let probe: &mut dyn crate::estimate::outer_eval_capture::OuterSeedProbe =
                &mut runner_probe;
            if let Err(err) = observer(probe) {
                log::debug!(
                    "[OUTER] {context}: outer-seed observer refused at the start ({err}); the \
                     search proceeds unchanged"
                );
            }
            obj.reset();
        }
        install_matching_initial_inner_seed(obj, config, seed, context)?;
        // The certified point of an earlier fit was accepted for this criterion, and searching on
        // from it would let a warm cache decide where the fit ends (#2363, #3312). The certificate
        // judges the claim; if it fails, the search starts here.
        if let Some(seed_cost) = claim_prior_terminal_certificate(
            obj,
            config,
            seed,
            &bounds_template,
            seed_idx,
            context,
        ) {
            let mut candidate = OuterResult::new(seed.clone(), seed_cost, 0, true, *the_plan);
            candidate.origin = OuterResultOrigin::SeedAcceptedWithoutIteration;
            match CertifiedOuterCandidate::from_solver_claim(obj, config, context, candidate) {
                Ok(candidate) => {
                    started_seeds += 1;
                    best = Some(candidate);
                    break 'seed_attempt;
                }
                Err((_, error)) => {
                    log::debug!(
                        "[OUTER] {context}: zero-iteration start claimed acceptance but failed \
                         analytic certification ({error}); searching from it"
                    );
                    obj.reset();
                    install_matching_initial_inner_seed(obj, config, seed, context)?;
                }
            }
        }
        let t_seed_start = std::time::Instant::now();
        let result: Result<OuterResult, EstimationError> = match the_plan.solver {
            Solver::Arc => {
                let seed_eval = eval_seed_restoring_rays(
                    obj,
                    config,
                    seed,
                    OuterEvalOrder::ValueGradientHessian,
                    RayRestorationDomain { upper: &bounds_template.1, rho_dim: layout.rho_dim() },
                    context,
                    seed_idx,
                )
                    .map_err(|err| into_objective_error("outer eval failed", err));
                let (seed_eval, seed_evidence) = match seed_eval {
                    Ok(evaluated) => evaluated,
                    Err(err) if err.is_recoverable() => {
                        log::debug!(
                            "[OUTER] {context}: rejecting seed {seed_idx} before solver start: {err}"
                        );
                        seed_rejections.push(SeedRejection::from_objective_error(
                            seed_idx,
                            "validation",
                            &err,
                        ));
                        break 'seed_attempt;
                    }
                    Err(err) => {
                        return Err(EstimationError::fatal_objective_evaluation(
                            "outer ARC seed evaluation",
                            err,
                        ));
                    }
                };
                let seed_eval = finite_outer_eval_or_error("outer eval failed", layout, seed_eval);
                let seed_eval = match seed_eval {
                    Ok(seed_eval) => seed_eval,
                    Err(err) if err.is_recoverable() => {
                        log::debug!(
                            "[OUTER] {context}: rejecting seed {seed_idx} before solver start: {err}"
                        );
                        seed_rejections.push(SeedRejection::from_objective_error(
                            seed_idx,
                            "validation",
                            &err,
                        ));
                        break 'seed_attempt;
                    }
                    Err(err) => {
                        return Err(EstimationError::fatal_objective_evaluation(
                            "outer ARC seed validation",
                            err,
                        ));
                    }
                };
                started_seeds += 1;

                let hessian_source = the_plan.hessian_source;
                let (lo, hi) = &bounds_template;
                let bounds = outer_bounds(lo, hi)?;
                let grad_tol = outer_gradient_tolerance(config);
                let max_iter = outer_max_iterations(config.max_iter)?;

                // The guard against a stalled cost (#1082, #1089, #1237). Where classes are almost
                // separated the criterion falls on as λ → 0, several strengths run to their bound,
                // and the search would cycle until its budget ends. It is stopped at its best
                // iterate, and the gradient projected on the box decides whether that is an
                // optimum.
                let cost_stall_exit: Arc<Mutex<Option<CostStallExit>>> =
                    Arc::new(Mutex::new(None));
                let criterion_resolution = super::run::outer_criterion_resolution(config);

                // With its Hessian, since refused trials are no reason to stop at a saddle.
                let seed_hessian = hessian_for_source(hessian_source, seed_eval.hessian).map_err(|err| {
                    EstimationError::fatal_objective_evaluation(
                        "outer ARC seed Hessian preparation",
                        err,
                    )
                })?;
                // In the box every later iterate is judged in (#2412).
                let seed_rail_bounds = rail_relaxed_bounds(&(lo.clone(), hi.clone()));
                // And at the curvature resolution every later iterate is judged at (#1082, #3286).
                let seed_curvature_resolution = super::run::criterion_curvature_resolution(
                    super::decrement_bands::outer_resolution(
                        criterion_resolution,
                        super::decrement_bands::outer_value_band(
                            config,
                            seed_eval.cost,
                            Some(&seed_evidence),
                        ),
                    ),
                );
                let seed_hessian_psd = seed_hessian.as_ref().and_then(|dense| {
                    reduced_hessian_psd_at_point(
                        &seed,
                        &seed_eval.gradient,
                        dense,
                        Some((&seed_rail_bounds.0, &seed_rail_bounds.1)),
                        seed_curvature_resolution,
                    )
                });

                let mut cost_stall_guard =
                    CostStallGuard::new(config, cost_stall_exit.clone());
                let seed_resolution =
                    cost_stall_guard.value_resolution(seed_eval.cost, &seed_evidence);
                cost_stall_guard.observe_second_order_seed(
                    &seed,
                    seed_eval.cost,
                    seed_resolution,
                    // In the box of the later iterates and of the certificate (#2412).
                    rail_projected_gradient_norm(
                        &seed,
                        &seed_eval.gradient,
                        Some(&(lo.clone(), hi.clone())),
                    ),
                    seed_hessian_psd,
                );

                let last_objective_error: Arc<Mutex<Option<ObjectiveEvalError>>> =
                    Arc::new(Mutex::new(None));
                // The observer reports each ratio-test decision here, and the
                // bridge folds only the accepted trials into the guard (#3017).
                let accepted_steps: Arc<AcceptedStepLedger> = Arc::default();
                let objective = RetainingObjective::new(
                    OuterSecondOrderBridge {
                    obj,
                    layout,
                    hessian_source,
                    eval_count: 0,
                    inner_progress: config.inner_progress.clone(),
                    last_value_grad_rho: None,
                    cost_stall: Some(cost_stall_guard),
                    cost_stall_bounds: Some((lo.clone(), hi.clone())),
                    // The search stops at the decrement the certificate accepts (#2817).
                    curvature_stationary_resolution: Some(criterion_resolution),
                    accepted_trials: AcceptedTrialGate::new(Arc::clone(&accepted_steps)),
                    // The configuration goes with it, so that it is the certificate's own rule:
                    // where the route declares its size, the decrement on its rounding bands
                    // (#2954).
                    decrement_verdict_config: Some(config),
                    },
                    Arc::clone(&last_objective_error),
                );

                let initial_sample = SecondOrderSample {
                    value: seed_eval.cost,
                    gradient: seed_eval.gradient,
                    hessian: seed_hessian,
                    decrement_bands: None,
                };

                let mut optimizer = ArcOptimizer::new(seed.clone(), objective)
                    .with_bounds(bounds)
                    .with_gradient_tolerance(grad_tol)
                    .with_max_iterations(max_iter)
                    .with_initial_sample(seed.clone(), initial_sample);
                // A walk that ends on its budget has to be able to say whether it
                // crawled or thrashed (#2735).
                let arc_census = Arc::new(OuterStepCensus::default());
                optimizer = optimizer.with_observer(OuterAcceptObserver {
                    feedback: config.inner_progress.clone(),
                    accepted_steps: Arc::clone(&accepted_steps),
                    census: Some(Arc::clone(&arc_census)),
                });
                // A failed step stays with the exact Hessian instead of falling to BFGS. `opt`
                // refuses a missing Hessian and never estimates one.
                if matches!(hessian_source, HessianSource::Analytic) {
                    optimizer = optimizer.with_fallback_policy(OptFallbackPolicy::Never);
                }
                let outcome = match optimizer.run() {
                    Ok(sol) => {
                        // `opt` ends on a trial with a small enough gradient before it asks whether
                        // that trial is lower (#3279). At λ → ∞ the gradient vanishes at any
                        // height: one search stepped from 7857.5 onto the face at 26383.9 and
                        // returned that. So the lower iterate the guard kept becomes this attempt's
                        // checkpoint. Further down the claim loses to it, and the search goes on
                        // from there (#2596, #2627).
                        let best_exit =
                            cost_stall_exit.lock().ok().and_then(|slot| slot.clone());
                        if let Some(best) = best_exit.filter(|best| {
                            best.value.is_finite()
                                && (!sol.final_value.is_finite()
                                    || best.value < sol.final_value)
                        }) {
                            retain_best_outer_checkpoint(
                                &mut best_checkpoint,
                                best_iterate_checkpoint(best, sol.iterations, *the_plan),
                            );
                        }
                        Ok(solution_into_outer_result(sol, true, *the_plan))
                    }
                    Err(ArcError::MaxIterationsReached { last_solution, .. }) => {
                        log::debug!(
                            "[OUTER warning] {context}: ARC hit max_iter={} at final_value={:.6e} |g|={:.3e} | {}",
                            config.max_iter,
                            last_solution.final_value,
                            last_solution.final_gradient_norm.unwrap_or(f64::NAN),
                            arc_census
                                .describe()
                                .unwrap_or_else(|| "no step observed".to_string()),
                        );
                        // Out of budget, the best feasible iterate and not the last one (#1355,
                        // #1371): an indefinite Hessian can lead into a corner of the box, such as
                        // `ρ_nullspace → +∞`, which shrinks a supported trend to nothing.
                        let best_exit =
                            cost_stall_exit.lock().ok().and_then(|slot| slot.clone());
                        // A checkpoint for the certificate and no claim (#1371, #1476).
                        Ok(stopped_run_checkpoint(
                            context,
                            "ARC budget-exhaustion",
                            *last_solution,
                            best_exit,
                            *the_plan,
                        ))
                    }
                    // The regularization reached its ceiling without an accepted step. `opt`
                    // returns the iterate it stopped at, a checkpoint like that of a spent budget
                    // (#2953).
                    Err(ArcError::TrustRegionRejectFloor { last_solution }) => {
                        log::debug!(
                            "[OUTER warning] {context}: ARC regularization reached its ceiling \
                             with no accepted step at final_value={:.6e} |g|={:.3e} | {}; the \
                             iterate is kept as a checkpoint for the terminal certificate \
                             (#2953)",
                            last_solution.final_value,
                            last_solution.final_gradient_norm.unwrap_or(f64::NAN),
                            arc_census
                                .describe()
                                .unwrap_or_else(|| "no step observed".to_string()),
                        );
                        let best_exit =
                            cost_stall_exit.lock().ok().and_then(|slot| slot.clone());
                        Ok(stopped_run_checkpoint(
                            context,
                            "ARC reject-floor",
                            *last_solution,
                            best_exit,
                            *the_plan,
                        ))
                    }
                    Err(ArcError::ObjectiveFailed { message })
                        if message == ARC_INFEASIBLE_STALL_SENTINEL =>
                    {
                        // A run of probes that were not finite left no current Hessian to certify
                        // the best iterate with. It is a checkpoint and no claim (#979).
                        let exit = cost_stall_exit.lock().ok().and_then(|mut slot| slot.take());
                        match exit {
                            Some(exit) => {
                                let mut result = outer_result_with_gradient_norm(
                                    exit.rho,
                                    exit.value,
                                    // The exit counts accepted iterates only; the
                                    // run also spent its rejected steps (#2817).
                                    exit.iterations.max(arc_census.steps_taken()),
                                    Some(exit.grad_norm),
                                    false,
                                    *the_plan,
                                );
                                result.origin =
                                    OuterResultOrigin::ArcInfeasibleStallCheckpoint;
                                result.domain_wall_refusals = exit.wall_refusals;
                                // The stall window's evidence travels with the
                                // checkpoint as reported text only (#2817).
                                result.cost_stall_probe_scale = exit.probe_scale;
                                // How the solver stopped, for the certificate's message.
                                Ok(result)
                            }
                            None => Err(EstimationError::RemlOptimizationFailed(format!(
                                "ARC infeasible-stall sentinel fired without a published best \
                                 iterate ({context})"
                            ))),
                        }
                    }
                    Err(ArcError::ObjectiveFailed { message })
                        if message == ARC_UNPROGRESSING_STALL_SENTINEL =>
                    {
                        // No progress over a whole window: the best iterate, without a claim
                        // (#2817).
                        let exit = cost_stall_exit.lock().ok().and_then(|mut slot| slot.take());
                        match exit {
                            Some(exit) => {
                                let mut result = outer_result_with_gradient_norm(
                                    exit.rho,
                                    exit.value,
                                    exit.iterations.max(arc_census.steps_taken()),
                                    Some(exit.grad_norm),
                                    false,
                                    *the_plan,
                                );
                                result.origin =
                                    OuterResultOrigin::ArcUnprogressingStallCheckpoint;
                                result.domain_wall_refusals = exit.wall_refusals;
                                Ok(result)
                            }
                            None => Err(EstimationError::RemlOptimizationFailed(format!(
                                "ARC unprogressing-stall sentinel fired without a published \
                                 best iterate ({context})"
                            ))),
                        }
                    }
                    Err(ArcError::ObjectiveFailed { message })
                        if message == ARC_CURVATURE_STATIONARY_SENTINEL =>
                    {
                        // The search stopped where its own certificate accepts the point (#2817):
                        // with a semidefinite reduced Hessian and a decrement below the resolution,
                        // or at a saddle whose negative curvature the criterion contradicts
                        // (#1082). Unlike above, it had the Hessian there, so this is a claim. The
                        // final certificate judges it anew.
                        let exit = cost_stall_exit.lock().ok().and_then(|mut slot| slot.take());
                        match exit {
                            Some(exit) => {
                                let mut result = outer_result_with_gradient_norm(
                                    exit.rho,
                                    exit.value,
                                    exit.iterations.max(arc_census.steps_taken()),
                                    Some(exit.grad_norm),
                                    exit.claim.converged(),
                                    *the_plan,
                                );
                                result.origin =
                                    OuterResultOrigin::ArcCurvatureStationaryStop;
                                Ok(result)
                            }
                            None => Err(EstimationError::RemlOptimizationFailed(format!(
                                "ARC curvature-stationary sentinel fired without a published \
                                 iterate ({context})"
                            ))),
                        }
                    }
                    Err(ArcError::ObjectiveFailed { message }) => {
                        Err(objective_failure_from_publication(
                            "outer ARC evaluation",
                            message,
                            &last_objective_error,
                        ))
                    }
                    Err(e) => Err(EstimationError::RemlOptimizationFailed(format!(
                        "Arc solver failed: {e:?}"
                    ))),
                };
                with_refused_trials(outcome, &accepted_steps)
            }
            Solver::Bfgs => {
                // BFGS needs an analytic gradient. A plan without one is an error of the plan and
                // stops here.
                if cap.gradient != Derivative::Analytic {
                    return Err(EstimationError::RemlOptimizationFailed(format!(
                        "{context}: outer BFGS requires an analytic gradient capability; \
                         no non-analytic fallback is available (plan={the_plan}, \
                         declared gradient={:?})",
                        cap.gradient,
                    )));
                }
                let seed_eval = eval_seed_restoring_rays(
                        obj,
                        config,
                        seed,
                        OuterEvalOrder::ValueAndGradient,
                        RayRestorationDomain { upper: &bounds_template.1, rho_dim: layout.rho_dim() },
                        context,
                        seed_idx,
                    )
                    .map_err(|err| into_objective_error("outer eval failed", err));
                let (seed_eval, seed_evidence) = match seed_eval {
                    Ok(evaluated) => evaluated,
                    Err(err) if err.is_recoverable() => {
                        log::debug!(
                            "[OUTER] {context}: rejecting seed {seed_idx} before solver start: {err}"
                        );
                        seed_rejections.push(SeedRejection::from_objective_error(
                            seed_idx,
                            "validation",
                            &err,
                        ));
                        break 'seed_attempt;
                    }
                    Err(err) => {
                        return Err(EstimationError::fatal_objective_evaluation(
                            "outer BFGS seed evaluation",
                            err,
                        ));
                    }
                };
                let seed_eval = match finite_outer_first_order_eval_or_error(
                    "outer eval failed",
                    layout,
                    seed_eval,
                ) {
                    Ok(eval) => eval,
                    Err(err) if err.is_recoverable() => {
                        log::debug!(
                            "[OUTER] {context}: rejecting seed {seed_idx} before solver start: {err}"
                        );
                        seed_rejections.push(SeedRejection::from_objective_error(
                            seed_idx,
                            "validation",
                            &err,
                        ));
                        break 'seed_attempt;
                    }
                    Err(err) => {
                        return Err(EstimationError::fatal_objective_evaluation(
                            "outer BFGS seed validation",
                            err,
                        ));
                    }
                };
                started_seeds += 1;
                // `opt` takes the seed's value and gradient from here and does not evaluate it
                // again, so a zero gradient in this sample is a convergence in no iterations.
                log::debug!(
                    "[OUTER] {context}: BFGS start cost={:.6e} \
                     |g|={:.6e} rho={:?}",
                    seed_eval.cost,
                    seed_eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
                    seed.iter().map(|r| (r * 1e6).round() / 1e6).collect::<Vec<_>>(),
                );
                // The criterion's `½·log|ZᵀMZ|₊` is over a kept rank that changes where the inner
                // mode changes its face, and two ranks are two criteria (#2765). So one run stays
                // on one rank: trials on another are refused, and the lowest is kept. A run that
                // converges or stalls above that one by more than the rounding starts again there.
                // Each such crossing lowers the criterion, so they cannot cycle.
                let bfgs_start = std::time::Instant::now();
                let mut stratum_start = seed.clone();
                let mut stratum_eval = seed_eval;
                let mut stratum_evidence = seed_evidence;
                let mut crossed_iterations = 0usize;
                let (outcome, cost_stall_exit, last_objective_error, rank_boundary) = loop {
                    let stratum_rank = obj.criterion_rank();
                    let stratum_probe: Arc<Mutex<Option<StratumProbe>>> = Arc::default();
                    let (lo, hi) = &bounds_template;
                    let bounds = outer_bounds(lo, hi)?;
                    let grad_tol = outer_gradient_tolerance(config);
                    let max_iter = outer_max_iterations(config.max_iter)?;
                    // The best iterate of a stalled run comes back through this cell, since the
                    // bridge moves into the solver (#1089). A window whose steps each gain at most
                    // the criterion's statistical resolution has gained nothing.
                    let cost_stall_exit: Arc<Mutex<Option<CostStallExit>>> =
                        Arc::new(Mutex::new(None));
                    // Tells the guard which iterates were accepted (#2613), for the same reason.
                    let accepted_steps: Arc<AcceptedStepLedger> = Arc::default();
                    // A stall is a claim only where the projected gradient is within the
                    // certificate's band (`CostStallGuard::stationarity_band`, #2817).
                    let seed_grad_norm =
                        stratum_eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
                    let mut cost_stall_guard =
                        CostStallGuard::new(config, cost_stall_exit.clone());
                    let seed_resolution =
                        cost_stall_guard.value_resolution(stratum_eval.cost, &stratum_evidence);
                    cost_stall_guard.observe_seed(
                        &stratum_start,
                        stratum_eval.cost,
                        seed_resolution,
                        seed_grad_norm,
                    );
                    let last_objective_error: Arc<Mutex<Option<ObjectiveEvalError>>> =
                        Arc::new(Mutex::new(None));
                    let mut bridge = OuterFirstOrderBridge {
                            obj,
                            layout,
                            inner_progress: config.inner_progress.clone(),
                            first_order_evals: 0,
                            last_value_grad_rho: None,
                            value_probe_cache: Vec::new(),
                            cost_stall: Some(cost_stall_guard),
                            cost_stall_bounds: Some((lo.clone(), hi.clone())),
                            accepted_steps: Arc::clone(&accepted_steps),
                            pending_first_order: Vec::new(),
                            incumbent: Some(OuterIncumbent {
                                rho: stratum_start.clone(),
                                cost: stratum_eval.cost,
                                gradient: stratum_eval.gradient.clone(),
                            }),
                            stratum_rank: stratum_rank.clone(),
                            stratum_probe: Some(Arc::clone(&stratum_probe)),
                        };
                    let objective = RetainingObjective::new(
                        &mut bridge,
                        Arc::clone(&last_objective_error),
                    );
                    // The seed's value and gradient go along, which saves its inner solve.
                    let initial_sample = FirstOrderSample {
                        value: stratum_eval.cost,
                        gradient: stratum_eval.gradient.clone(),
                    };
                    let mut optimizer = Bfgs::new(stratum_start.clone(), objective)
                        .with_initial_sample(stratum_start.clone(), initial_sample)
                        .with_bounds(bounds)
                        .with_gradient_tolerance(grad_tol)
                        .with_max_iterations(max_iter)
                        // The guard here takes six iterates and the certificate judges the end.
                        // `opt`'s own test takes three and multiplies the gradient's tolerance by
                        // `1 + ‖ρ‖∞`: a railed strength then hides what an interior coordinate
                        // still has to gain (#2524).
                        .without_relative_stall();
                    // The first direction is `−g`, and its unit step overshoots along a heavily
                    // penalized strength. `H₀⁻¹ = I/‖g₀‖` makes it one e-fold long. It changes the
                    // way and not the stationary point. Without a finite positive reciprocal
                    // `opt`'s own start stands.
                    let g0_norm = stratum_eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
                    let scale = 1.0 / g0_norm;
                    if scale.is_finite() && scale > 0.0 {
                        optimizer = optimizer.with_initial_metric(InitialMetric::Scalar(scale));
                    }
                    // Always observed: the guard has to tell an accepted iterate from a trial of
                    // the line search (#2613).
                    optimizer = optimizer.with_observer(OuterAcceptObserver {
                        feedback: config.inner_progress.clone(),
                        accepted_steps: Arc::clone(&accepted_steps),
                        // BFGS has no trust radius to report.
                        census: None,
                    });
                    let outcome = optimizer.run();
                    drop(optimizer);
                    let rank_boundary = match &outcome {
                        Err(BfgsError::LineSearchFailed { last_solution, .. }) =>
                            bridge.terminal_rank_boundary(&last_solution.final_point),
                        _ => None,
                    };
                    drop(bridge);
                    let probe = stratum_probe.lock().ok().and_then(|mut slot| slot.take());
                    let run_end = stratum_run_end(&outcome, &cost_stall_exit);
                    let (Some(from_rank), Some(probe), Some((final_value, run_iterations))) =
                        (stratum_rank, probe, run_end)
                    else {
                        break (outcome, cost_stall_exit, last_objective_error, rank_boundary);
                    };
                    // The criterion value's own roundoff: a value lower by no more than
                    // this is not a lower criterion.
                    let resolution = f64::EPSILON * (1.0 + final_value.abs());
                    // Which refused trial is kept depends on its inner mode
                    // (`better_stratum_probe`, #3173). Whether the run crosses to it depends on the
                    // criterion alone, which every crossing lowers. The mode's excess is measured
                    // at the trial's own point, and crossing on it could cycle.
                    if !(probe.cost < final_value - resolution) {
                        break (outcome, cost_stall_exit, last_objective_error, rank_boundary);
                    }
                    let (crossing_eval, crossing_evidence) =
                        super::bridges::evaluate_with_certificate_evidence(true, || {
                            obj.eval_with_order(
                                &probe.rho,
                                OuterEvalOrder::ValueAndGradient,
                            )
                        });
                    let crossing_eval = crossing_eval
                    .map_err(|err| into_objective_error("outer eval failed", err))
                    .and_then(|eval| {
                        finite_outer_first_order_eval_or_error("outer eval failed", layout, eval)
                    });
                    match crossing_eval {
                        Ok(eval) if eval.cost < final_value - resolution => {
                            log::debug!(
                                "[OUTER] {context}: seed {seed_idx} crosses from kept rank \
                                 {from_rank} to {} at criterion {:.6e} -> {:.6e} (delta {:.3e}) \
                                 and restarts BFGS there; the trial's own mode sat below the \
                                 incumbent branch's there by {} (#2765, gam#3173)",
                                obj.criterion_rank()
                                    .map_or_else(|| "none".to_string(), |rank| rank.to_string()),
                                final_value,
                                eval.cost,
                                eval.cost - final_value,
                                probe.incumbent_mode_excess.map_or_else(
                                    || "no published mode".to_string(),
                                    |excess| format!("{excess:.3e}")
                                ),
                            );
                            crossed_iterations = crossed_iterations.saturating_add(run_iterations);
                            stratum_start = probe.rho;
                            stratum_eval = eval;
                            stratum_evidence = crossing_evidence;
                        }
                        Ok(eval) => {
                            log::debug!(
                                "[OUTER] {context}: seed {seed_idx} stays on kept rank {from_rank}: \
                                 the refused rank-{} trial re-evaluates at {:.6e}, not below the \
                                 run's {:.6e} by more than {:.3e}; its own mode sat below the \
                                 incumbent branch's by {} (#2765, gam#3173)",
                                probe.rank,
                                eval.cost,
                                final_value,
                                resolution,
                                probe.incumbent_mode_excess.map_or_else(
                                    || "no published mode".to_string(),
                                    |excess| format!("{excess:.3e}")
                                ),
                            );
                            break (outcome, cost_stall_exit, last_objective_error, rank_boundary);
                        }
                        Err(err) => {
                            log::debug!(
                                "[OUTER] {context}: seed {seed_idx} stays on kept rank {from_rank}: \
                                 the refused rank-{} trial did not re-evaluate: {err} (#2765)",
                                probe.rank,
                            );
                            break (outcome, cost_stall_exit, last_objective_error, rank_boundary);
                        }
                    }
                };
                let bfgs_elapsed = bfgs_start.elapsed().as_secs_f64();
                match &outcome {
                    Ok(sol) => log::debug!(
                        "[OUTER summary] BFGS converged in {} iters elapsed={:.3}s final_value={:.6e}",
                        sol.iterations,
                        bfgs_elapsed,
                        sol.final_value
                    ),
                    Err(BfgsError::MaxIterationsReached { last_solution }) => log::debug!(
                        "[OUTER summary] BFGS hit max_iter in {} iters elapsed={:.3}s final_value={:.6e}",
                        last_solution.iterations,
                        bfgs_elapsed,
                        last_solution.final_value
                    ),
                    Err(BfgsError::LineSearchFailed {
                        last_solution,
                        max_attempts,
                        failure_reason,
                        last_armijo_miss,
                    }) => log::debug!(
                        // `last_armijo_miss` says whether the last trial's predicted decrease was
                        // below what the evaluations resolve, or resolvable and not there (opt#17).
                        "[OUTER summary] BFGS line-search failed in {} iters elapsed={:.3}s final_value={:.6e} reason={:?} max_attempts={} |g|={:.3e} last_armijo_miss={:?} band_limited={:?}",
                        last_solution.iterations,
                        bfgs_elapsed,
                        last_solution.final_value,
                        failure_reason,
                        max_attempts,
                        last_solution.final_gradient_norm.unwrap_or(f64::NAN),
                        last_armijo_miss,
                        last_armijo_miss.map(|miss| miss.within_band()),
                    ),
                    Err(e) => log::debug!(
                        "[OUTER summary] BFGS failed elapsed={:.3}s err={:?}",
                        bfgs_elapsed,
                        e
                    ),
                }
                let stratum_result = match outcome {
                    Ok(sol) => Ok(solution_into_outer_result(sol, true, *the_plan)),
                    Err(BfgsError::MaxIterationsReached { last_solution }) => {
                        let wall_refusals = published_wall_refusals(
                            &cost_stall_exit,
                            &last_solution.final_point,
                        );
                        let mut outer_result =
                            solution_into_outer_result(*last_solution, false, *the_plan);
                        outer_result.domain_wall_refusals = wall_refusals;
                        Ok(outer_result)
                    }
                    Err(BfgsError::LineSearchFailed {
                        last_solution,
                        max_attempts,
                        failure_reason,
                        ..
                    }) => {
                        if last_solution.final_value.is_finite()
                            && last_solution.final_point.iter().all(|v| v.is_finite())
                            && last_solution
                                .final_gradient
                                .as_ref()
                                .is_none_or(|g| g.iter().all(|v| v.is_finite()))
                        {
                            // Kept beside the checkpoint: `StepSizeTooSmall`, where nothing along
                            // the direction was lower, and `MaxAttempts`, where the bracket never
                            // closed, are different defects (#2465).
                            let wall_refusals = published_wall_refusals(
                                &cost_stall_exit,
                                &last_solution.final_point,
                            );
                            let mut outer_result =
                                solution_into_outer_result(*last_solution, false, *the_plan);
                            outer_result.line_search_failure =
                                Some((failure_reason, max_attempts));
                            outer_result.rank_boundary_stall = rank_boundary;
                            outer_result.domain_wall_refusals = wall_refusals;
                            Ok(outer_result)
                        } else {
                            Err(EstimationError::RemlOptimizationFailed(
                                bfgs_line_search_failure_message(
                                    context,
                                    &last_solution,
                                    max_attempts,
                                    failure_reason,
                                ),
                            ))
                        }
                    }
                    Err(BfgsError::ObjectiveFailed { message })
                        if message == COST_STALL_CONVERGED_SENTINEL =>
                    {
                        // The guard stopped the run (#1089), and the result is the best iterate it
                        // kept: a claim only where the projected gradient is within the band, else
                        // a checkpoint like that of a spent budget.
                        let exit = cost_stall_exit.lock().ok().and_then(|mut slot| slot.take());
                        match exit {
                            Some(exit) => {
                                let mut result = outer_result_with_gradient_norm(
                                    exit.rho,
                                    exit.value,
                                    exit.iterations,
                                    Some(exit.grad_norm),
                                    exit.claim.converged(),
                                    *the_plan,
                                );
                                result.origin = OuterResultOrigin::BfgsCostStallExit;
                                // The stall window's evidence travels with the
                                // result as reported text only (#2817).
                                result.cost_stall_probe_scale = exit.probe_scale;
                                // So does a halt where the search's kept rank
                                // ends (#2939).
                                result.rank_boundary_stall = exit.rank_boundary;
                                // And whether it lies at an edge of the domain, which the ladder
                                // reads before it starts from there (#3400).
                                result.domain_wall_refusals = exit.wall_refusals;
                                // The band the claim was made in is the certificate's own at this
                                // point (#2817). With another one, relative to the score, points
                                // were claimed that the certificate then refused (#1689).
                                Ok(result)
                            }
                            None => Err(EstimationError::RemlOptimizationFailed(format!(
                                "BFGS cost-stall sentinel fired without a published best \
                                 iterate ({context})"
                            ))),
                        }
                    }
                    Err(BfgsError::ObjectiveFailed { message }) => {
                        Err(objective_failure_from_publication(
                            "outer BFGS evaluation",
                            message,
                            &last_objective_error,
                        ))
                    }
                    Err(e) => Err(EstimationError::RemlOptimizationFailed(format!(
                        "BFGS solver failed: {e:?}"
                    ))),
                };
                // A crossing ends one run and starts another; the seed spent both (#2817).
                stratum_result.map(|mut result| {
                    result.iterations = result.iterations.saturating_add(crossed_iterations);
                    result
                })
            }
        };

        let seed_elapsed = t_seed_start.elapsed().as_secs_f64();
        match result {
            Ok(candidate) => {
                log::trace!(
                    "[outer-timing] start ({:?}): {:.3}s  cost={:.6e}  converged={}",
                    the_plan.solver,
                    seed_elapsed,
                    candidate.final_value,
                    candidate.solver_claimed_convergence(),
                );
                spent_seed_iterations = spent_seed_iterations.saturating_add(candidate.iterations);
                if !candidate.solver_claimed_convergence() {
                    // A point to go on from, and no candidate.
                    retain_best_outer_checkpoint(&mut best_checkpoint, candidate);
                    break 'seed_attempt;
                }
                match CertifiedOuterCandidate::from_solver_claim(obj, config, context, candidate) {
                    Ok(candidate) => best = Some(candidate),
                    Err((checkpoint, error)) => {
                        log::debug!(
                            "[OUTER] {context}: solver convergence claim failed analytic \
                             certification: {error}; retaining only a resume checkpoint"
                        );
                        saddle_escape_reseed_point = checkpoint.saddle_escape_reseed.clone();
                        retain_best_outer_checkpoint(&mut best_checkpoint, checkpoint);
                        seed_rejections.push(SeedRejection::from_estimation_error(
                            seed_idx,
                            "certificate",
                            &error,
                        ));
                    }
                }
            }
            Err(e) => {
                if e.is_fatal_outer_evaluation() {
                    return Err(e);
                }
                log::trace!(
                    "[outer-timing] start ({:?}): {:.3}s  FAILED: {}",
                    the_plan.solver,
                    seed_elapsed,
                    e,
                );
                seed_rejections.push(SeedRejection::from_estimation_error(seed_idx, "solver", &e));
            }
        }
    }

    // A certified optimum is not published where this attempt evaluated a lower state (#2596,
    // #2627).
    //
    // A certificate says that a point is stationary, not that it is the best one found. On a face
    // of the domain the criterion is flat at any height, so a start there certifies at once, while
    // a search that got much lower may end without a certificate.
    //
    // The lowest checkpoint is evaluated again and compared by [`super::run::outer_dominance_band`]
    // (#4024). If it is lower, the search goes on from it once. If that certifies nothing, the
    // outcome is [`PlanRunOutcome::DominatedPlateau`] and the lower state is the checkpoint. Where
    // the objective does not evaluate it again, its stored value decides, and no search starts
    // there (#2953).
    let mut dominance: Option<(f64, f64)> = None;
    // Why the incumbent could not be re-evaluated at its own ρ, when it could not.
    let mut reevaluation_refusal: Option<EstimationError> = None;
    if let (Some(certified), Some(incumbent)) = (best.as_ref(), best_checkpoint.as_ref()) {
        let winner_value = certified.result().final_value;
        let cached_band =
            super::run::outer_dominance_band(config, winner_value, incumbent.final_value);
        if winner_value.is_finite()
            && incumbent.final_value.is_finite()
            && winner_value - incumbent.final_value > cached_band
        {
            let incumbent_rho = incumbent.rho.clone();
            obj.reset();
            install_matching_initial_inner_seed(obj, config, &incumbent_rho, context)?;
            let incumbent_value = match obj.eval_cost(&incumbent_rho) {
                Ok(value) => value,
                // Not evaluated again: the stored value decides (#2953).
                Err(error) if error.is_trial_point_infeasible() => {
                    log::debug!(
                        "[OUTER] {context}: certified winner rho={:?} cost={:.6e} sits above a stored \
                         checkpoint rho={:?} cost={:.6e} by more than the dominance band \
                         {:.3e}, and re-evaluating that checkpoint was refused ({error}); the winner is \
                         declined on the stored value, and no search continues from the checkpoint \
                         (#2953)",
                        certified.result().rho.to_vec(),
                        winner_value,
                        incumbent_rho.to_vec(),
                        incumbent.final_value,
                        cached_band,
                    );
                    reevaluation_refusal = Some(error);
                    incumbent.final_value
                }
                Err(error) => return Err(error),
            };
            obj.reset();
            let band = super::run::outer_dominance_band(config, winner_value, incumbent_value);
            if incumbent_value.is_finite() && winner_value - incumbent_value > band {
                dominance = Some((incumbent_value, band));
            }
        }
    }
    if let Some((incumbent_value, band)) = dominance
        && let Some(certified) = best.take()
        && let Some(mut incumbent) = best_checkpoint.take()
    {
        let plateau = certified.into_result();
        incumbent.final_value = incumbent_value;
        let gap = plateau.final_value - incumbent.final_value;
        let reevaluated = reevaluation_refusal.is_none();
        let mut continuation = match reevaluation_refusal {
            // No search can start from a point the objective refuses.
            Some(refusal) => DominanceContinuationStop::Failed {
                error: format!(
                    "re-evaluating the checkpoint at its own rho was refused: {refusal}"
                ),
            },
            None => {
                log::debug!(
                    "[OUTER] {context}: certified winner rho={:?} cost={:.6e} is dominated by an \
                     evaluated state rho={:?} cost={:.6e} (gap {:.3e} > the dominance band \
                     {:.3e}); it is not published, and the search continues from that \
                     state (#2596, #2627)",
                    plateau.rho.to_vec(),
                    plateau.final_value,
                    incumbent.rho.to_vec(),
                    incumbent.final_value,
                    gap,
                    band,
                );
                DominanceContinuationStop::NotRun
            }
        };
        if allow_certify_reseed && reevaluated {
            let mut retry_config = config.clone();
            // The continuation judges what it certifies against the state it starts from, so it
            // cannot publish the optimum that state just beat (#2953).
            retry_config.carried_checkpoint = Some(carried_checkpoint_of(&incumbent));
            retry_config.initial_rho = Some(incumbent.rho.clone());
            match run_outer_with_plan(obj, &retry_config, context, cap, the_plan, false) {
                Ok(PlanRunOutcome::Exhausted(retry_checkpoint)) => {
                    log::debug!(
                        "[OUTER] {context}: the retry from the dominating incumbent exhausted \
                         at cost {:.6e} without certifying (#2627)",
                        retry_checkpoint.final_value,
                    );
                    continuation = DominanceContinuationStop::Exhausted {
                        final_value: retry_checkpoint.final_value,
                    };
                    // The whole result: its other fields describe its own point, and a gradient
                    // left from another one once certified a point that was not stationary (#2953).
                    if retry_checkpoint.final_value < incumbent.final_value {
                        incumbent = retry_checkpoint;
                    }
                }
                Ok(PlanRunOutcome::DominatedPlateau(retry)) => {
                    log::debug!(
                        "[OUTER] {context}: the retry from the dominating incumbent ended on \
                         another dominated plateau at cost {:.6e} (#2627)",
                        retry.plateau.final_value,
                    );
                    continuation = DominanceContinuationStop::DominatedAgain {
                        plateau_value: retry.plateau.final_value,
                    };
                    if retry.incumbent.final_value < incumbent.final_value {
                        incumbent = retry.incumbent;
                    }
                }
                // Screened only: if the final certificate refuses it, the declined optimum is
                // reported with the refusal (#2953).
                Ok(PlanRunOutcome::Converged(mut retry_result)) => {
                    retry_result.dominated_plateau = lowest_dominated_plateau(
                        retry_result.dominated_plateau.take(),
                        Some(DominatedPlateauRecord {
                            plateau_rho: plateau.rho,
                            plateau_value: plateau.final_value,
                            gap,
                            band,
                            continuation: DominanceContinuationStop::Certified {
                                final_value: retry_result.final_value,
                            },
                        }),
                    );
                    return Ok(with_enclosing_attempt_ledger(
                        PlanRunOutcome::Converged(retry_result),
                        spent_seed_iterations,
                    ));
                }
                Err(retry_error) => {
                    log::debug!(
                        "[OUTER] {context}: the retry from the dominating incumbent failed \
                         ({retry_error}); returning the dominated plateau with the incumbent as \
                         the resume checkpoint (#2627)"
                    );
                    continuation = DominanceContinuationStop::Failed {
                        error: retry_error.to_string(),
                    };
                }
            }
        }
        incumbent.iterations = spent_seed_iterations;
        return Ok(PlanRunOutcome::DominatedPlateau(DominatedPlateau {
            plateau,
            incumbent,
            gap,
            band,
            continuation,
        }));
    }

    if let Some(certified) = best {
        let mut result = certified.into_result();
        // Certification attaches a certificate and changes no count, so the
        // winner's total is the ledger, its own run included.
        result.iterations = spent_seed_iterations;
        // Only screened here (#2359). `run_outer` certifies in full, and last, because the
        // evaluation of that certificate is the state the fit is assembled from.
        if config.inner_progress.is_some() {
            // Cleared first, or a stored value for this ρ would leave the objective at the last
            // trial's inner mode.
            obj.reset();
        }
        obj.finalize_outer_result(&result.rho, the_plan)?;
        return Ok(PlanRunOutcome::Converged(result));
    }

    // From a saddle the search starts again, once, at the lower point beside it (#2357). If that
    // fails, the attempt ends as it would have.
    if allow_certify_reseed && let Some(reseed) = saddle_escape_reseed_point {
        log::debug!(
            "[OUTER] {context}: retrying once from the negative-curvature saddle-escape \
             reseed {reseed} (#2357)"
        );
        let mut retry_config = config.clone();
        retry_config.initial_rho = Some(reseed);
        obj.reset();
        match run_outer_with_plan(obj, &retry_config, context, cap, the_plan, false) {
            Ok(outcome) => {
                return Ok(with_enclosing_attempt_ledger(outcome, spent_seed_iterations));
            }
            Err(retry_error) => {
                log::debug!(
                    "[OUTER] {context}: saddle-escape reseed retry failed ({retry_error}); \
                     falling through to the original exhaustion accounting"
                );
            }
        }
    }

    if let Some(mut checkpoint) = best_checkpoint {
        // Every start's iterations, this checkpoint's own included.
        checkpoint.iterations = spent_seed_iterations;
        return Ok(PlanRunOutcome::Exhausted(checkpoint));
    }

    Err({
        // One start was generated and screened; it either reached a rejection
        // site in this attempt or started the solver.
        let n_exact_validated = seed_rejections.len() + started_seeds;
        let stats = StartupStats::from_rejections(
            1,
            1,
            n_exact_validated,
            started_seeds,
            &seed_rejections,
        );
        if started_seeds == 0 {
            EstimationError::StartupSeedsRefused(format_no_seeds_passed(
                context,
                &stats,
                &seed_rejections,
            ))
        } else {
            let header = format!(
                "the outer start failed ({context}); generated={}, screened={}, \
                 exact_validated={}, solver_started={}",
                stats.generated, stats.screened, stats.exact_validated, stats.solver_started,
            );
            let body = format_no_seeds_passed(context, &stats, &seed_rejections);
            EstimationError::RemlOptimizationFailed(format!("{header}\n{body}"))
        }
    })
}

/// A solver's `ObjectiveFailed` as the error the objective itself raised.
///
/// `RetainingObjective` keeps the last evaluation's error. A solver can also fail without having
/// evaluated anything, over its seed or its first metric, and the kept error can be missing,
/// recoverable, different from the solver's message, or behind a poisoned lock. Each of these is a
/// fatal outer evaluation that names both messages, and none a panic (#1561).
fn objective_failure_from_publication(
    context: &str,
    solver_message: String,
    publication: &Mutex<Option<ObjectiveEvalError>>,
) -> EstimationError {
    match publication.lock().ok().and_then(|mut slot| slot.take()) {
        Some(published) if published.is_fatal() && published.message() == solver_message => {
            EstimationError::fatal_objective_evaluation(context, published)
        }
        Some(published) => EstimationError::fatal_outer_evaluation(
            context,
            EstimationError::RemlOptimizationFailed(format!(
                "the solver reported `{solver_message}`, but the objective bridge published {} error `{}`",
                if published.is_fatal() {
                    "a fatal"
                } else {
                    "a recoverable"
                },
                published.message()
            )),
        ),
        None => EstimationError::fatal_outer_evaluation(
            context,
            EstimationError::RemlOptimizationFailed(format!(
                "the solver reported `{solver_message}` with no published objective evaluation"
            )),
        ),
    }
}

#[cfg(test)]
#[path = "run_plan_tests.rs"]
mod run_plan_tests;


/// The criterion's value at `seed` where that is an earlier fit's certified point for this same
/// criterion: it is the resumed point itself, a first-order evaluation succeeds, and for a resumed
/// fit (`OuterConfig::resume_value`) the value is the recorded one. `None` otherwise, and the
/// ordinary search runs. It is a claim that every caller hands to the certificate.
fn claim_prior_terminal_certificate(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    seed: &Array1<f64>,
    bounds_template: &(Array1<f64>, Array1<f64>),
    seed_idx: usize,
    context: &str,
) -> Option<f64> {
    if !config.initial_rho_is_prior_terminal_certificate {
        return None;
    }
    if config.initial_rho.as_ref() != Some(seed) {
        return None;
    }
    let eval = obj
        .eval_with_order(seed, OuterEvalOrder::ValueAndGradient)
        .ok()?;
    if !eval.cost.is_finite() || eval.gradient.iter().any(|value| !value.is_finite()) {
        return None;
    }
    // A certificate belongs to a point and a criterion (#3002). Another criterion, a pilot's or an
    // earlier round's, has another value here. Its gradient may be small all the same, as on the
    // faces of the box, and proves nothing.
    if let Some(recorded) = config.resume_value
        && (eval.cost - recorded).abs()
            > crate::rho_optimizer::outer_value_agreement_bound(recorded, eval.cost)
    {
        log::debug!(
            "[OUTER] {context}: resumed certificate seed {seed_idx} was certified at \
             value {recorded:.12e}, this search's criterion is {:.12e} there; declining",
            eval.cost
        );
        return None;
    }
    // Whether it is stationary is left to the certificate. The plain band here would be stricter
    // than the rules the earlier fit was certified by: gamma, Tweedie and beta fits certified at
    // `|Pg|` up to 3.6e-2 were turned down at 1.6e-5 and searched on from their own optimum
    // (#3312).
    let projected = rail_projected_gradient_norm(seed, &eval.gradient, Some(bounds_template));
    log::debug!(
        "[OUTER] {context}: seed {seed_idx} is a prior fit's terminal certificate for this \
         criterion (|Pg|={projected:.6e}); claiming it with zero outer iterations for the \
         certificate to re-judge"
    );
    Some(eval.cost)
}

/// Accept an earlier fit's certified point where it stands, or decline (#3002,
/// `OuterConfig::resume_value`). It is claimed (`claim_prior_terminal_certificate`), screened,
/// installed, and certified by `run_outer` like any plan's result. Nothing searches from it:
/// declining costs one evaluation, and the caller then searches from a reset objective.
pub(crate) fn resume_prior_certificate(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    cap: &OuterCapability,
    context: &str,
) -> Result<OuterResult, EstimationError> {
    let declined = |reason: String| {
        EstimationError::RemlOptimizationFailed(format!(
            "{context}: the prior certificate is declined: {reason}"
        ))
    };
    let seed = config
        .initial_rho
        .clone()
        .ok_or_else(|| declined("the resume attempt carries no point".to_string()))?;
    let the_plan = plan(cap);
    let bounds_template = outer_search_bounds_template(config, cap.n_params);
    obj.reset();
    install_matching_initial_inner_seed(obj, config, &seed, context)?;
    let cost =
        claim_prior_terminal_certificate(obj, config, &seed, &bounds_template, 0, context)
            .ok_or_else(|| {
                declined("the point is not certified for this search's criterion".to_string())
            })?;
    let mut candidate = OuterResult::new(seed, cost, 0, true, the_plan);
    candidate.origin = OuterResultOrigin::SeedAcceptedWithoutIteration;
    let result = CertifiedOuterCandidate::from_solver_claim(obj, config, context, candidate)
        .map_err(|(_, error)| declined(format!("the analytic certificate refused it: {error}")))?
        .into_result();
    // Install the accepted point as the seed loop's winner is installed.
    if config.inner_progress.is_some() {
        obj.reset();
    }
    obj.finalize_outer_result(&result.rho, &the_plan)?;
    Ok(result)
}

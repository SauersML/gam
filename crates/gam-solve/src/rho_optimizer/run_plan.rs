use super::*;
use crate::estimate::outer_eval_capture::{self, CertificateEvidence};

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
                "[OUTER] {context}: ARC stopped {stop}, and its last iterate (value={:.6e}) is \
                 worse than the best feasible one (value={:.6e}), which becomes the checkpoint \
                 (#1371, #1476)",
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

/// The best iterate of a run that the guard of the cost stall stopped, as that run's result.
///
/// `spent` is the run's own count: the guard counts accepted iterates only, and a trust-region run
/// also spent its rejected steps (#2817). ARC's two stalls are checkpoints, whatever accepted the
/// point before. The other two stops are a claim where a certificate accepted it
/// ([`StationarityClaim::converged`]), and the final certificate judges that anew.
///
/// What the window measured is reported as text (#2817, #2939). A domain edge at the point is read
/// by the ladder before it starts from there (#3400); a stop by the curvature there is at none.
fn guarded_stop(
    origin: OuterResultOrigin,
    cost_stall_exit: &Mutex<Option<CostStallExit>>,
    spent: usize,
    context: &str,
    the_plan: OuterPlan,
) -> Result<OuterResult, EstimationError> {
    let Some(exit) = cost_stall_exit.lock().ok().and_then(|mut slot| slot.take()) else {
        return Err(EstimationError::RemlOptimizationFailed(format!(
            "a guarded stop ({origin:?}) without a published best iterate ({context})"
        )));
    };
    let by_curvature = origin == OuterResultOrigin::ArcCurvatureStationaryStop;
    let may_claim = by_curvature || origin == OuterResultOrigin::BfgsCostStallExit;
    let mut result = outer_result_with_gradient_norm(
        exit.rho,
        exit.value,
        exit.iterations.max(spent),
        Some(exit.grad_norm),
        may_claim && exit.claim.converged(),
        the_plan,
    );
    result.origin = origin;
    result.cost_stall_probe_scale = exit.probe_scale;
    result.rank_boundary_stall = exit.rank_boundary;
    result.domain_wall_refusals = if by_curvature { 0 } else { exit.wall_refusals };
    Ok(result)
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
    let envelope = crate::seeding::OrderedRhoBounds::envelope(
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
) -> Result<(OuterEval, CertificateEvidence), EstimationError> {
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
                "[OUTER] {context}: the start still descends a ray after {restorations} \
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
        let at_ceiling = || {
            let name = |j| native_coordinate(config.native_coordinate_order.as_deref(), j);
            let coordinates = capped.iter().map(|&(j, current, ceiling)| {
                format!("rho[{}]={current:.4} vs ceiling {ceiling:.4}", name(j))
            });
            coordinates.collect::<Vec<_>>().join(", ")
        };
        if !raised_any {
            // No strength the model admits closes this direction.
            log::debug!(
                "[OUTER] {context}: the start descends a ray whose every coordinate is \
                 already at its domain ceiling ({}); no admissible penalty strength closes it, \
                 so refusing it as evaluated: {ray}",
                at_ceiling()
            );
            return Err(err);
        }
        if !capped.is_empty() {
            log::debug!(
                "[OUTER] {context}: the start raises the {} coordinate(s) of this block \
                 that still have room and leaves {} at the ceiling ({}); the block gains less \
                 than the ray's full {:.4}, which is a step along it, not past it",
                ray.rho_indices.len() - capped.len(),
                capped.len(),
                at_ceiling(),
                ray.log_strength_ratio,
            );
        }
        log::debug!(
            "[OUTER] {context}: the start is under-penalized, not failed — {ray}; \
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

/// Keep the lower of two states to go on from.
pub(crate) fn retain_best_outer_checkpoint(slot: &mut Option<OuterResult>, candidate: OuterResult) {
    let improves = candidate.final_value.is_finite()
        && slot.as_ref().is_none_or(|checkpoint| {
            !checkpoint.final_value.is_finite() || candidate.final_value < checkpoint.final_value
        });
    if improves {
        *slot = Some(candidate);
    }
}

/// The objective, the seed and its box, for an
/// [`OuterSeedProbe`](outer_eval_capture::OuterSeedProbe). Every evaluation starts
/// from the seed's own inner start, as the seed's evaluation does, and without the cap on inner
/// iterations.
struct RunnerSeedProbe<'a> {
    obj: &'a mut dyn OuterObjective,
    config: &'a OuterConfig,
    context: &'a str,
    layout: outer_eval_capture::OuterSeedLayout,
}

impl outer_eval_capture::OuterSeedProbe for RunnerSeedProbe<'_> {
    fn layout(&self) -> &outer_eval_capture::OuterSeedLayout {
        &self.layout
    }

    fn evaluate(
        &mut self,
        theta: &Array1<f64>,
        order: OuterEvalOrder,
    ) -> Result<outer_eval_capture::OuterSeedEvaluation, EstimationError> {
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
        outer_eval_capture::begin_outer_seed_capture();
        let evaluated = match order {
            OuterEvalOrder::Value => {
                self.obj.eval_cost(theta).map(|cost| (cost, None, None))
            }
            OuterEvalOrder::ValueAndGradient => self
                .obj
                .eval_with_order(theta, OuterEvalOrder::ValueAndGradient)
                .map(|eval| (eval.cost, Some(eval.gradient), None)),
            OuterEvalOrder::ValueGradientHessian => self
                .obj
                .eval_with_order(theta, OuterEvalOrder::ValueGradientHessian)
                .map(|eval| (eval.cost, Some(eval.gradient), eval.hessian)),
        };
        let published = outer_eval_capture::end_outer_seed_capture();
        let (cost, gradient, hessian) = evaluated?;
        Ok(published.into_evaluation(cost, gradient, hessian))
    }
}

/// Where a solver starts: the point, its evaluation as the solver needs it, and the evidence of
/// that (#3018).
struct Start {
    rho: Array1<f64>,
    eval: OuterEval,
    evidence: CertificateEvidence,
}

/// Where a solver has to stay and when it has to end.
#[derive(Clone)]
struct SolverLimits {
    bounds: Bounds,
    gradient: GradientTolerance,
    iterations: MaxIterations,
}

/// What comes back out of a solver, which takes the objective and the guard for itself (#1089).
#[derive(Default)]
struct RunCells {
    /// The best iterate of a run that the guard of the cost stall stopped.
    stall: Arc<Mutex<Option<CostStallExit>>>,
    /// The error of the last evaluation.
    error: Arc<Mutex<Option<ObjectiveEvalError>>>,
    /// Which trials were accepted as steps. The guard judges only those (#2613, #3017).
    steps: Arc<AcceptedStepLedger>,
}

/// One BFGS run. It stays on the kept rank it starts on (#2765).
struct RankRun {
    outcome: Result<Solution, BfgsError>,
    cells: RunCells,
    rank: Option<CriterionRank>,
    /// The best trial that was refused for keeping another rank.
    refused: Option<StratumProbe>,
    boundary: Option<RankBoundaryStall>,
}

/// How the search from the start ended.
enum SearchEnd {
    Certified(CertifiedOuterCandidate),
    /// Without a certificate: the state it ended at, and what is said where that has no value.
    Unfinished { state: Option<OuterResult>, refusal: EstimationError },
}

/// An evaluated state below a certified winner by more than the dominance band (#4024).
struct LowerState {
    value: f64,
    band: f64,
    /// Why the objective did not evaluate it again. Its stored value decided then (#2953).
    refusal: Option<EstimationError>,
}

/// One search with one plan: what is the same from its start to its end.
#[derive(Clone, Copy)]
struct Search<'a> {
    config: &'a OuterConfig,
    context: &'a str,
    cap: &'a OuterCapability,
    plan: &'a OuterPlan,
    layout: OuterThetaLayout,
    /// The box that the iterates stay in and are judged in (#2412).
    bounds: &'a (Array1<f64>, Array1<f64>),
}

impl Search<'_> {
    fn failed(&self, error: &EstimationError) -> EstimationError {
        EstimationError::RemlOptimizationFailed(format!(
            "the outer search failed ({}): {error}",
            self.context
        ))
    }

    /// Hand the start to an observer that waits for it. A probe must not decide the fit it
    /// observes: if it fails, which is common at a cold start on a spatial basis, there is a note,
    /// and the objective is reset either way.
    fn show_the_start(&self, obj: &mut dyn OuterObjective, seed: &Array1<f64>) {
        let Search { config, context, cap, layout, bounds, .. } = *self;
        let Some(observer) = outer_eval_capture::take_outer_seed_observer(cap.psi_dim) else {
            return;
        };
        let mut probe = RunnerSeedProbe {
            obj: &mut *obj,
            config,
            context,
            layout: outer_eval_capture::OuterSeedLayout {
                seed: seed.clone(),
                native_seed: match &config.native_coordinate_order {
                    Some(order) => in_order(seed.view(), &inverse_order(order)),
                    None => seed.clone(),
                },
                lower: bounds.0.clone(),
                upper: bounds.1.clone(),
                rho_dim: layout.rho_dim(),
                psi_dim: cap.psi_dim,
            },
        };
        let probe: &mut dyn outer_eval_capture::OuterSeedProbe = &mut probe;
        if let Err(err) = observer(probe) {
            log::debug!(
                "[OUTER] {context}: outer-seed observer refused at the start ({err}); the search \
                 proceeds unchanged"
            );
        }
        obj.reset();
    }

    /// The start with its evaluation, checked to be finite. The inner error says that the
    /// criterion has no value there, the outer one ends the search.
    fn evaluate_start(
        &self,
        obj: &mut dyn OuterObjective,
        mut rho: Array1<f64>,
    ) -> Result<Result<Start, EstimationError>, EstimationError> {
        const FAILED: &str = "outer eval failed";
        let Search { config, context, layout, .. } = *self;
        let solver = self.plan.solver;
        let order = match solver {
            Solver::Arc => OuterEvalOrder::ValueGradientHessian,
            Solver::Bfgs => OuterEvalOrder::ValueAndGradient,
        };
        let domain = RayRestorationDomain { upper: &self.bounds.1, rho_dim: layout.rho_dim() };
        let evaluated = eval_seed_restoring_rays(obj, config, &mut rho, order, domain, context)
            .map_err(|err| into_objective_error(FAILED, err))
            .and_then(|(eval, evidence)| {
                let eval = match solver {
                    Solver::Arc => finite_outer_eval_or_error(FAILED, layout, eval),
                    Solver::Bfgs => finite_outer_first_order_eval_or_error(FAILED, layout, eval),
                }?;
                Ok((eval, evidence))
            });
        match evaluated {
            Ok((eval, evidence)) => Ok(Ok(Start { rho, eval, evidence })),
            Err(err) if err.is_recoverable() => {
                log::debug!("[OUTER] {context}: rejecting the start before {solver:?} runs: {err}");
                Ok(Err(EstimationError::StartupSeedsRefused(format!(
                    "the outer search has no usable start ({context}): {}",
                    err.message()
                ))))
            }
            Err(err) => Err(EstimationError::fatal_objective_evaluation(
                format!("outer {solver:?} start"),
                err,
            )),
        }
    }

    /// Search on the declared Hessian.
    fn arc(
        &self,
        obj: &mut dyn OuterObjective,
        start: Start,
        limits: SolverLimits,
    ) -> Result<OuterResult, EstimationError> {
        let Search { config, context, plan, layout, bounds, .. } = *self;
        let Start { rho: seed, eval, evidence } = start;
        let cells = RunCells::default();
        let criterion_resolution = super::run::outer_criterion_resolution(config);
        let hessian = hessian_for_source(plan.hessian_source, eval.hessian).map_err(|err| {
            EstimationError::fatal_objective_evaluation("outer ARC seed Hessian preparation", err)
        })?;
        // At the curvature resolution every later iterate is judged at (#1082, #3286).
        let curvature_resolution =
            super::run::criterion_curvature_resolution(super::decrement_bands::outer_resolution(
                criterion_resolution,
                super::decrement_bands::outer_value_band(config, eval.cost, Some(&evidence)),
            ));
        let (lower, upper) = rail_relaxed_bounds(bounds);
        let hessian_psd = hessian.as_ref().and_then(|hessian| {
            reduced_hessian_psd_at_point(
                &seed,
                &eval.gradient,
                hessian,
                Some((&lower, &upper)),
                curvature_resolution,
            )
        });
        // The guard against a stalled cost (#1082, #1089, #1237). Where classes are almost
        // separated the criterion falls on as λ → 0, several strengths run to their bound, and the
        // search would cycle until its budget ends. It is stopped at its best iterate, and the
        // gradient projected on the box decides whether that is an optimum. It knows the start's
        // Hessian, since refused trials are no reason to stop at a saddle.
        let mut guard = CostStallGuard::new(config, Arc::clone(&cells.stall));
        let resolution = guard.value_resolution(eval.cost, &evidence);
        let slope = rail_projected_gradient_norm(&seed, &eval.gradient, Some(bounds));
        guard.observe_second_order_seed(&seed, eval.cost, resolution, slope, hessian_psd);

        let objective = RetainingObjective::new(
            OuterSecondOrderBridge {
                obj,
                layout,
                hessian_source: plan.hessian_source,
                eval_count: 0,
                last_value_grad_rho: None,
                cost_stall: Some(guard),
                cost_stall_bounds: Some(bounds.clone()),
                // The search stops at the decrement the certificate accepts (#2817).
                curvature_stationary_resolution: Some(criterion_resolution),
                accepted_trials: AcceptedTrialGate::new(Arc::clone(&cells.steps)),
                // The configuration goes with it, so that it is the certificate's own rule: where
                // the route declares its size, the decrement on its rounding bands (#2954).
                decrement_verdict_config: Some(config),
            },
            Arc::clone(&cells.error),
        );
        let initial_sample = SecondOrderSample {
            value: eval.cost,
            gradient: eval.gradient,
            hessian,
            decrement_bands: None,
        };
        // A walk that ends on its budget has to be able to say whether it crawled or thrashed
        // (#2735).
        let census = Arc::new(OuterStepCensus::default());
        let mut optimizer = ArcOptimizer::new(seed.clone(), objective)
            .with_bounds(limits.bounds)
            .with_gradient_tolerance(limits.gradient)
            .with_max_iterations(limits.iterations)
            .with_log_strengths(
                (0..seed.len()).map(|k| layout.coordinate_is_log_smoothing(k)).collect(),
                criterion_resolution,
            )
            .with_initial_sample(seed.clone(), initial_sample)
            .with_observer(OuterAcceptObserver {
                counter: config.accepted_steps.clone(),
                accepted_steps: Arc::clone(&cells.steps),
                census: Some(Arc::clone(&census)),
            });
        // A failed step stays with the exact Hessian instead of falling to BFGS. `opt` refuses a
        // missing Hessian and never estimates one.
        if matches!(plan.hessian_source, HessianSource::Analytic) {
            optimizer = optimizer.with_fallback_policy(OptFallbackPolicy::Never);
        }
        let ended = optimizer.run();
        let stop = match &ended {
            Err(ArcError::TrustRegionRejectFloor { .. }) => "without an accepted step",
            _ => "at its iteration budget",
        };
        let mut result = match ended {
            Ok(solution) => solution_into_outer_result(solution, true, *plan),
            // The budget ran out, or the regularization reached its ceiling without an accepted
            // step (#2953). The best feasible iterate and not the last one (#1355, #1371): an
            // indefinite Hessian can lead into a corner of the box, such as `ρ_nullspace → +∞`,
            // which shrinks a supported trend to nothing. It is a checkpoint for the certificate
            // and no claim (#1476).
            Err(
                ArcError::MaxIterationsReached { last_solution, .. }
                | ArcError::TrustRegionRejectFloor { last_solution },
            ) => {
                log::debug!(
                    "[OUTER warning] {context}: ARC stopped {stop} (max_iter={}) at \
                     final_value={:.6e} |g|={:.3e} | {}",
                    config.max_iter,
                    last_solution.final_value,
                    last_solution.final_gradient_norm.unwrap_or(f64::NAN),
                    census.describe().unwrap_or_else(|| "no step observed".to_string()),
                );
                let best = cells.stall.lock().ok().and_then(|slot| slot.clone());
                stopped_run_checkpoint(context, stop, *last_solution, best, *plan)
            }
            Err(ArcError::ObjectiveFailed { message }) => {
                let origin = match message.as_str() {
                    // A run of probes that were not finite left no current Hessian to certify the
                    // best iterate with. It is a checkpoint and no claim (#979).
                    ARC_INFEASIBLE_STALL_SENTINEL => {
                        OuterResultOrigin::ArcInfeasibleStallCheckpoint
                    }
                    // No progress over a whole window: the best iterate, without a claim (#2817).
                    ARC_UNPROGRESSING_STALL_SENTINEL => {
                        OuterResultOrigin::ArcUnprogressingStallCheckpoint
                    }
                    // The search stopped where its own certificate accepts the point (#2817): with
                    // a semidefinite reduced Hessian and a decrement below the resolution, or at a
                    // saddle whose negative curvature the criterion contradicts (#1082). It had the
                    // Hessian there, so this is a claim. The final certificate judges it anew.
                    ARC_CURVATURE_STATIONARY_SENTINEL => {
                        OuterResultOrigin::ArcCurvatureStationaryStop
                    }
                    _ => {
                        return Err(objective_failure_from_publication(
                            "outer ARC evaluation",
                            message,
                            &cells.error,
                        ));
                    }
                };
                guarded_stop(origin, &cells.stall, census.steps_taken(), context, *plan)?
            }
            Err(e) => {
                return Err(EstimationError::RemlOptimizationFailed(format!(
                    "Arc solver failed: {e:?}"
                )));
            }
        };
        result.refused_trials = cells.steps.refused_since_accepted();
        Ok(result)
    }

    /// Search on gradients.
    ///
    /// The criterion's `½·log|ZᵀMZ|₊` is over a kept rank that changes where the inner mode changes
    /// its face, and two ranks are two criteria (#2765). So one run stays on one rank: trials on
    /// another are refused, and the lowest is kept. A run that converges or stalls above that one
    /// by more than the rounding starts again there. Each such crossing lowers the criterion, so
    /// they cannot cycle.
    fn bfgs(
        &self,
        obj: &mut dyn OuterObjective,
        mut start: Start,
        limits: SolverLimits,
    ) -> Result<OuterResult, EstimationError> {
        let Search { context, plan, .. } = *self;
        let began = std::time::Instant::now();
        let mut crossed_iterations = 0usize;
        let RankRun { outcome, cells, boundary, .. } = loop {
            let run = self.bfgs_on_one_rank(obj, &start, limits.clone());
            let Some((spent, lower)) = self.start_on_another_rank(obj, &run) else {
                break run;
            };
            crossed_iterations = crossed_iterations.saturating_add(spent);
            start = lower;
        };
        let told = |how: &str, last: &Solution| {
            log::debug!(
                "[OUTER summary] {context}: BFGS {how} in {} iters elapsed={:.3}s \
                 final_value={:.6e} |g|={:.3e}",
                last.iterations,
                began.elapsed().as_secs_f64(),
                last.final_value,
                last.final_gradient_norm.unwrap_or(f64::NAN),
            );
        };
        // An end without a claim, with what the guard knows of a domain edge there.
        let unfinished = |last: Solution| {
            let wall_refusals = published_wall_refusals(&cells.stall, &last.final_point);
            let mut result = solution_into_outer_result(last, false, *plan);
            result.domain_wall_refusals = wall_refusals;
            result
        };
        let mut result = match outcome {
            Ok(solution) => {
                told("converged", &solution);
                solution_into_outer_result(solution, true, *plan)
            }
            Err(BfgsError::MaxIterationsReached { last_solution }) => {
                told("hit max_iter", &last_solution);
                unfinished(*last_solution)
            }
            Err(BfgsError::LineSearchFailed {
                last_solution,
                max_attempts,
                failure_reason,
                last_armijo_miss,
            }) => {
                // `last_armijo_miss` says whether the last trial's predicted decrease was below
                // what the evaluations resolve, or resolvable and not there (opt#17).
                let how = format!(
                    "line search failed ({failure_reason:?} after {max_attempts} attempts, \
                     last_armijo_miss={last_armijo_miss:?}, band_limited={:?})",
                    last_armijo_miss.map(|miss| miss.within_band()),
                );
                told(&how, &last_solution);
                let gradient = last_solution.final_gradient.iter().flatten();
                let finite = last_solution.final_value.is_finite()
                    && last_solution.final_point.iter().chain(gradient).all(|v| v.is_finite());
                if !finite {
                    return Err(EstimationError::RemlOptimizationFailed(
                        bfgs_line_search_failure_message(
                            context,
                            &last_solution,
                            max_attempts,
                            failure_reason,
                        ),
                    ));
                }
                // Kept beside the checkpoint: `StepSizeTooSmall`, where nothing along the direction
                // was lower, and `MaxAttempts`, where the bracket never closed, are different
                // defects (#2465).
                let mut result = unfinished(*last_solution);
                result.line_search_failure = Some((failure_reason, max_attempts));
                result.rank_boundary_stall = boundary;
                result
            }
            // The guard stopped the run (#1089), and the result is the best iterate it kept: a
            // claim only where the projected gradient is within the certificate's own band at this
            // point (#2817), else a checkpoint like that of a spent budget. With another band,
            // relative to the score, points were claimed that the certificate then refused (#1689).
            Err(BfgsError::ObjectiveFailed { message })
                if message == COST_STALL_CONVERGED_SENTINEL =>
            {
                guarded_stop(OuterResultOrigin::BfgsCostStallExit, &cells.stall, 0, context, *plan)?
            }
            Err(BfgsError::ObjectiveFailed { message }) => {
                return Err(objective_failure_from_publication(
                    "outer BFGS evaluation",
                    message,
                    &cells.error,
                ));
            }
            Err(e) => {
                return Err(EstimationError::RemlOptimizationFailed(format!(
                    "BFGS solver failed: {e:?}"
                )));
            }
        };
        // A crossing ends one run and starts another; the search spent both (#2817).
        result.iterations = result.iterations.saturating_add(crossed_iterations);
        Ok(result)
    }

    fn bfgs_on_one_rank(
        &self,
        obj: &mut dyn OuterObjective,
        start: &Start,
        limits: SolverLimits,
    ) -> RankRun {
        let Search { config, context, layout, bounds, .. } = *self;
        let Start { rho: seed, eval, evidence } = start;
        let rank = obj.criterion_rank();
        let cells = RunCells::default();
        let kept_probe: Arc<Mutex<Option<StratumProbe>>> = Arc::default();
        let slope = eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        log::debug!(
            "[OUTER] {context}: BFGS start cost={:.6e} |g|={slope:.6e} rho={:?}",
            eval.cost,
            seed.iter().map(|r| (r * 1e6).round() / 1e6).collect::<Vec<_>>(),
        );
        // A window whose steps each gain at most the criterion's statistical resolution has gained
        // nothing. A stall is a claim only where the projected gradient is within the certificate's
        // band (`CostStallGuard::stationarity_band`, #2817).
        let mut guard = CostStallGuard::new(config, Arc::clone(&cells.stall));
        let resolution = guard.value_resolution(eval.cost, evidence);
        guard.observe_seed(seed, eval.cost, resolution, slope);
        let mut bridge = OuterFirstOrderBridge {
            obj,
            layout,
            first_order_evals: 0,
            last_value_grad_rho: None,
            cost_stall: Some(guard),
            cost_stall_bounds: Some(bounds.clone()),
            accepted_steps: Arc::clone(&cells.steps),
            pending_first_order: Vec::new(),
            incumbent: Some(OuterIncumbent {
                rho: seed.clone(),
                cost: eval.cost,
                gradient: eval.gradient.clone(),
            }),
            stratum_rank: rank.clone(),
            stratum_probe: Some(Arc::clone(&kept_probe)),
        };
        let objective = RetainingObjective::new(&mut bridge, Arc::clone(&cells.error));
        // `opt` takes the seed's value and gradient from here and does not evaluate it again, so a
        // zero gradient in this sample is a convergence in no iterations.
        let initial_sample = FirstOrderSample { value: eval.cost, gradient: eval.gradient.clone() };
        let mut optimizer = Bfgs::new(seed.clone(), objective)
            .with_initial_sample(seed.clone(), initial_sample)
            .with_bounds(limits.bounds)
            .with_gradient_tolerance(limits.gradient)
            .with_max_iterations(limits.iterations)
            // The guard here takes six iterates and the certificate judges the end. `opt`'s own
            // test takes three and multiplies the gradient's tolerance by `1 + ‖ρ‖∞`: a railed
            // strength then hides what an interior coordinate still has to gain (#2524).
            .without_relative_stall()
            // Always observed: the guard has to tell an accepted iterate from a trial of the line
            // search (#2613). BFGS has no trust radius to report.
            .with_observer(OuterAcceptObserver {
                counter: config.accepted_steps.clone(),
                accepted_steps: Arc::clone(&cells.steps),
                census: None,
            });
        // The first direction is `−g`, and its unit step overshoots along a heavily penalized
        // strength. `H₀⁻¹ = I/‖g₀‖` makes it one e-fold long. It changes the way and not the
        // stationary point. Without a finite positive reciprocal `opt`'s own start stands.
        let scale = 1.0 / slope;
        if scale.is_finite() && scale > 0.0 {
            optimizer = optimizer.with_initial_metric(InitialMetric::Scalar(scale));
        }
        let outcome = optimizer.run();
        drop(optimizer);
        let boundary = match &outcome {
            Err(BfgsError::LineSearchFailed { last_solution, .. }) => {
                bridge.terminal_rank_boundary(&last_solution.final_point)
            }
            _ => None,
        };
        drop(bridge);
        let refused = kept_probe.lock().ok().and_then(|mut slot| slot.take());
        RankRun { outcome, cells, rank, refused, boundary }
    }

    /// Where the search starts again after `run`, and the iterations that `run` spent.
    ///
    /// Which refused trial is kept depends on its inner mode (`better_stratum_probe`, #3173).
    /// Whether the search crosses to it depends on the criterion alone, which every crossing
    /// lowers. The mode's excess is measured at the trial's own point, and crossing on it could
    /// cycle.
    fn start_on_another_rank(
        &self,
        obj: &mut dyn OuterObjective,
        run: &RankRun,
    ) -> Option<(usize, Start)> {
        const FAILED: &str = "outer eval failed";
        let context = self.context;
        let (from_rank, probe) = (run.rank.as_ref()?, run.refused.as_ref()?);
        let (value, spent) = stratum_run_end(&run.outcome, &run.cells.stall)?;
        // The rounding of the criterion's own value: one lower by no more than this is no lower
        // criterion.
        let resolution = f64::EPSILON * (1.0 + value.abs());
        if !(probe.cost < value - resolution) {
            return None;
        }
        let (evaluated, evidence) = super::bridges::evaluate_with_certificate_evidence(true, || {
            obj.eval_with_order(&probe.rho, OuterEvalOrder::ValueAndGradient)
        });
        let evaluated = evaluated
            .map_err(|err| into_objective_error(FAILED, err))
            .and_then(|eval| finite_outer_first_order_eval_or_error(FAILED, self.layout, eval));
        let mode = probe.incumbent_mode_excess.map_or_else(
            || "no published mode".to_string(),
            |excess| format!("its own mode {excess:.3e} below the incumbent branch's"),
        );
        match evaluated {
            Ok(eval) if eval.cost < value - resolution => {
                log::debug!(
                    "[OUTER] {context}: BFGS crosses from kept rank {from_rank} to {} at criterion \
                     {value:.6e} -> {:.6e} (delta {:.3e}) and starts again there; {mode} (#2765, \
                     #3173)",
                    probe.rank,
                    eval.cost,
                    eval.cost - value,
                );
                Some((spent, Start { rho: probe.rho.clone(), eval, evidence }))
            }
            Ok(eval) => {
                log::debug!(
                    "[OUTER] {context}: BFGS stays on kept rank {from_rank}: the refused rank-{} \
                     trial evaluates again at {:.6e}, not below the run's {value:.6e} by more than \
                     {resolution:.3e}; {mode} (#2765, #3173)",
                    probe.rank,
                    eval.cost,
                );
                None
            }
            Err(err) => {
                log::debug!(
                    "[OUTER] {context}: BFGS stays on kept rank {from_rank}: the refused rank-{} \
                     trial did not evaluate again: {err} (#2765)",
                    probe.rank,
                );
                None
            }
        }
    }

    /// Search from the one start, and screen what the solver claims. The count is the iterations
    /// that took (#2817).
    fn from_start(
        &self,
        obj: &mut dyn OuterObjective,
        seed: Array1<f64>,
    ) -> Result<(usize, SearchEnd), EstimationError> {
        let Search { config, context, plan, bounds, .. } = *self;
        log::debug!(
            "[OUTER] {context}: entering the outer search from the single derived start on {plan}"
        );
        obj.reset();
        self.show_the_start(obj, &seed);
        install_matching_initial_inner_seed(obj, config, &seed, context)?;
        // The certified point of an earlier fit was accepted for this criterion, and searching on
        // from it would let a warm cache decide where the fit ends (#2363, #3312). The certificate
        // judges the claim; if it fails, the search starts here.
        match accepted_where_it_stands(obj, config, plan, &seed, bounds, context) {
            Some(Ok(certified)) => return Ok((0, SearchEnd::Certified(certified))),
            Some(Err(error)) => {
                log::debug!(
                    "[OUTER] {context}: zero-iteration start claimed acceptance but failed \
                     analytic certification ({error}); searching from it"
                );
                obj.reset();
                install_matching_initial_inner_seed(obj, config, &seed, context)?;
            }
            None => {}
        }
        let began = std::time::Instant::now();
        let start = match self.evaluate_start(obj, seed)? {
            Ok(start) => start,
            Err(refusal) => return Ok((0, SearchEnd::Unfinished { state: None, refusal })),
        };
        let limits = SolverLimits {
            bounds: outer_bounds(&bounds.0, &bounds.1)?,
            gradient: outer_gradient_tolerance(config),
            iterations: outer_max_iterations(config.max_iter)?,
        };
        let searched = match plan.solver {
            Solver::Arc => self.arc(obj, start, limits),
            Solver::Bfgs => self.bfgs(obj, start, limits),
        };
        let elapsed = began.elapsed().as_secs_f64();
        let solver = plan.solver;
        let candidate = match searched {
            Ok(candidate) => candidate,
            Err(error) if error.is_fatal_outer_evaluation() => return Err(error),
            Err(error) => {
                log::trace!("[outer-timing] start ({solver:?}): {elapsed:.3}s  FAILED: {error}");
                let refusal = self.failed(&error);
                return Ok((0, SearchEnd::Unfinished { state: None, refusal }));
            }
        };
        log::trace!(
            "[outer-timing] start ({solver:?}): {elapsed:.3}s  cost={:.6e}  converged={}",
            candidate.final_value,
            candidate.solver_claimed_convergence(),
        );
        let spent = candidate.iterations;
        if !candidate.solver_claimed_convergence() {
            let refusal = EstimationError::RemlOptimizationFailed(format!(
                "the outer search ended without a finite value ({context})"
            ));
            return Ok((spent, SearchEnd::Unfinished { state: Some(candidate), refusal }));
        }
        let judged = CertifiedOuterCandidate::from_solver_claim(obj, config, context, candidate);
        let end = match judged {
            Ok(certified) => SearchEnd::Certified(certified),
            Err((state, error)) => {
                log::debug!(
                    "[OUTER] {context}: solver convergence claim failed analytic certification: \
                     {error}; retaining only a resume checkpoint"
                );
                SearchEnd::Unfinished { state: Some(state), refusal: self.failed(&error) }
            }
        };
        Ok((spent, end))
    }

    /// Whether `state`, which an earlier attempt evaluated, beats a certified `winner` (#2596,
    /// #2627).
    ///
    /// A certificate says that a point is stationary, not that it is the best one found. On a face
    /// of the domain the criterion is flat at any height, so a start there certifies at once, while
    /// a search that got much lower may end without a certificate. The state is evaluated again and
    /// compared by [`super::run::outer_dominance_band`] (#4024).
    fn lower_state(
        &self,
        obj: &mut dyn OuterObjective,
        winner: &OuterResult,
        state: &OuterResult,
    ) -> Result<Option<LowerState>, EstimationError> {
        let Search { config, context, .. } = *self;
        let height = winner.final_value;
        let beaten_by = |value: f64| {
            let band = super::run::outer_dominance_band(config, height, value);
            let beaten = height.is_finite() && value.is_finite() && height - value > band;
            beaten.then_some(band)
        };
        if beaten_by(state.final_value).is_none() {
            return Ok(None);
        }
        obj.reset();
        install_matching_initial_inner_seed(obj, config, &state.rho, context)?;
        let (value, refusal) = match obj.eval_cost(&state.rho) {
            Ok(value) => (value, None),
            Err(error) if error.is_trial_point_infeasible() => (state.final_value, Some(error)),
            Err(error) => return Err(error),
        };
        obj.reset();
        Ok(beaten_by(value).map(|band| LowerState { value, band, refusal }))
    }

    /// Decline the certified `plateau`, and search once from the state that beat it. If that
    /// certifies nothing, the lower state is the checkpoint. Where the objective does not evaluate
    /// that state again, no search starts there (#2953), and none starts where `may_search` is not
    /// set.
    fn go_on_below(
        &self,
        obj: &mut dyn OuterObjective,
        plateau: OuterResult,
        mut lower: OuterResult,
        beaten: LowerState,
        may_search: bool,
        spent: usize,
    ) -> Result<PlanRunOutcome, EstimationError> {
        let Search { config, context, cap, plan, .. } = *self;
        let LowerState { value, band, refusal } = beaten;
        lower.final_value = value;
        let gap = plateau.final_value - value;
        log::debug!(
            "[OUTER] {context}: certified winner rho={:?} cost={:.6e} is not published: an \
             evaluated state rho={:?} cost={value:.6e} is lower (gap {gap:.3e} > the dominance \
             band {band:.3e}, #2596, #2627)",
            plateau.rho.to_vec(),
            plateau.final_value,
            lower.rho.to_vec(),
        );
        let continuation = match refusal {
            Some(refusal) => DominanceContinuationStop::Failed {
                error: format!(
                    "re-evaluating the checkpoint at its own rho was refused: {refusal}"
                ),
            },
            None if !may_search => DominanceContinuationStop::NotRun,
            None => {
                let mut retry_config = config.clone();
                // It judges what it certifies against the state it starts from, so it cannot
                // publish the optimum that state just beat (#2953).
                retry_config.carried_checkpoint = Some(carried_checkpoint_of(&lower));
                retry_config.initial_rho = Some(lower.rho.clone());
                let (stop, state) =
                    match run_outer_with_plan(obj, &retry_config, context, cap, plan, false) {
                        // Screened only: if the final certificate refuses it, the declined optimum
                        // is reported with the refusal (#2953).
                        Ok(PlanRunOutcome::Converged(mut certified)) => {
                            let declined = DominatedPlateauRecord {
                                plateau_rho: plateau.rho,
                                plateau_value: plateau.final_value,
                                gap,
                                band,
                                continuation: DominanceContinuationStop::Certified {
                                    final_value: certified.final_value,
                                },
                            };
                            certified.dominated_plateau = lowest_dominated_plateau(
                                certified.dominated_plateau.take(),
                                Some(declined),
                            );
                            certified.iterations = certified.iterations.saturating_add(spent);
                            return Ok(PlanRunOutcome::Converged(certified));
                        }
                        Ok(PlanRunOutcome::Exhausted(state)) => {
                            let final_value = state.final_value;
                            (DominanceContinuationStop::Exhausted { final_value }, Some(state))
                        }
                        Ok(PlanRunOutcome::DominatedPlateau(again)) => {
                            let plateau_value = again.plateau.final_value;
                            let stop = DominanceContinuationStop::DominatedAgain { plateau_value };
                            (stop, Some(again.incumbent))
                        }
                        Err(error) => {
                            (DominanceContinuationStop::Failed { error: error.to_string() }, None)
                        }
                    };
                log::debug!("[OUTER] {context}: the search from the lower state: {stop} (#2627)");
                // The whole result: its other fields describe its own point, and a gradient left
                // from another one once certified a point that was not stationary (#2953).
                if let Some(state) = state.filter(|state| state.final_value < value) {
                    lower = state;
                }
                stop
            }
        };
        lower.iterations = spent;
        let incumbent = lower;
        let declined = DominatedPlateau { plateau, incumbent, gap, band, continuation };
        Ok(PlanRunOutcome::DominatedPlateau(declined))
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
    if the_plan.solver == Solver::Bfgs && cap.gradient != Derivative::Analytic {
        return Err(EstimationError::RemlOptimizationFailed(format!(
            "{context}: outer BFGS requires an analytic gradient capability; no non-analytic \
             fallback is available (plan={the_plan}, declared gradient={:?})",
            cap.gradient,
        )));
    }
    let model_domain_bounds = outer_model_domain_bounds_template(config, cap.n_params);
    let bounds = outer_search_bounds_template(config, cap.n_params);
    let start = project_to_bounds(
        &outer_start_point(config, cap.n_params, &model_domain_bounds)?,
        Some(&bounds),
    );
    let layout = cap.theta_layout();
    let search = Search { config, context, cap, plan: the_plan, layout, bounds: &bounds };
    let (spent, end) = search.from_start(obj, start)?;
    // The lowest state without a certificate. The next attempt may start from it, and a certified
    // optimum has to lie no higher. It begins with an earlier attempt's (#2953).
    let mut checkpoint = config.carried_checkpoint.clone();
    let (state, refusal) = match end {
        SearchEnd::Certified(certified) => {
            let mut winner = certified.into_result();
            if let Some(lower) = checkpoint
                && let Some(beaten) = search.lower_state(obj, &winner, &lower)?
            {
                return search.go_on_below(obj, winner, lower, beaten, allow_certify_reseed, spent);
            }
            // Only screened here (#2359). `run_outer` certifies in full, and last, because the
            // evaluation of that certificate is the state the fit is assembled from.
            winner.iterations = spent;
            install_terminal_state(obj, &winner.rho, the_plan)?;
            return Ok(PlanRunOutcome::Converged(winner));
        }
        SearchEnd::Unfinished { state, refusal } => (state, refusal),
    };
    let beside_a_saddle = state
        .as_ref()
        .and_then(|state| state.reseed.as_ref())
        .filter(|reseed| reseed.kind == CertifyReseedKind::SaddleEscape)
        .map(|reseed| reseed.rho.clone());
    if let Some(state) = state {
        retain_best_outer_checkpoint(&mut checkpoint, state);
    }
    // From a saddle the search starts again, once, at the lower point beside it (#2357). If that
    // fails, the attempt ends as it would have.
    if allow_certify_reseed && let Some(reseed) = beside_a_saddle {
        log::debug!(
            "[OUTER] {context}: retrying once from the negative-curvature saddle-escape \
             reseed {reseed} (#2357)"
        );
        let mut retry_config = config.clone();
        retry_config.initial_rho = Some(reseed);
        obj.reset();
        match run_outer_with_plan(obj, &retry_config, context, cap, the_plan, false) {
            Ok(outcome) => return Ok(with_enclosing_attempt_ledger(outcome, spent)),
            Err(retry_error) => log::debug!(
                "[OUTER] {context}: saddle-escape reseed retry failed ({retry_error}); \
                 reporting the first attempt"
            ),
        }
    }
    let Some(mut checkpoint) = checkpoint else {
        return Err(refusal);
    };
    checkpoint.iterations = spent;
    Ok(PlanRunOutcome::Exhausted(checkpoint))
}

/// Bring the objective to the state of the point `rho`. An objective that starts every inner solve
/// from the last one is reset first ([`terminal_state_is_reset`]), or a stored value for this `rho`
/// would leave it at the last trial's inner mode.
pub(crate) fn install_terminal_state(
    obj: &mut dyn OuterObjective,
    rho: &Array1<f64>,
    plan: &OuterPlan,
) -> Result<(), EstimationError> {
    if terminal_state_is_reset(obj) {
        obj.reset();
    }
    obj.finalize_outer_result(rho, plan)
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
            "[OUTER] {context}: the resumed certificate was certified at \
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
        "[OUTER] {context}: the start is a prior fit's terminal certificate for this \
         criterion (|Pg|={projected:.6e}); claiming it with zero outer iterations for the \
         certificate to re-judge"
    );
    Some(eval.cost)
}

/// That claim, judged by the certificate. `None` where there is none.
fn accepted_where_it_stands(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    plan: &OuterPlan,
    seed: &Array1<f64>,
    bounds: &(Array1<f64>, Array1<f64>),
    context: &str,
) -> Option<Result<CertifiedOuterCandidate, EstimationError>> {
    let cost = claim_prior_terminal_certificate(obj, config, seed, bounds, context)?;
    let mut claim = OuterResult::new(seed.clone(), cost, 0, true, *plan);
    claim.origin = OuterResultOrigin::SeedAcceptedWithoutIteration;
    let judged = CertifiedOuterCandidate::from_solver_claim(obj, config, context, claim);
    Some(judged.map_err(|(_, error)| error))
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
    let result = accepted_where_it_stands(obj, config, &the_plan, &seed, &bounds_template, context)
        .ok_or_else(|| {
            declined("the point is not certified for this search's criterion".to_string())
        })?
        .map_err(|error| declined(format!("the analytic certificate refused it: {error}")))?
        .into_result();
    install_terminal_state(obj, &result.rho, &the_plan)?;
    Ok(result)
}

use super::*;
use opt::{BacktrackConfig, backtracking_line_search};

/// gam's outer objective as `opt::Bfgs` sees it.
pub(crate) struct OuterFirstOrderBridge<'a> {
    pub(crate) obj: &'a mut dyn OuterObjective,
    pub(crate) layout: OuterThetaLayout,
    /// Inner-PIRLS progress channel: the last inner solve's convergence flag, and
    /// the cold re-evaluation pulse a stuck stall raises.
    pub(crate) inner_progress: Option<InnerProgressFeedback>,
    /// Gradient evaluations, for the log. These are not outer iterations: a
    /// Strong-Wolfe search evaluates the gradient at every trial that clears
    /// Armijo. [`CostStallGuard::accepted_iters`] counts those (#2613).
    pub(crate) first_order_evals: usize,
    /// Most recent derivative-evaluation point, from which the log measures a
    /// value probe's distance.
    pub(crate) last_value_grad_rho: Option<Array1<f64>>,
    /// Exact memo of recent value probes: BFGS re-queries a rejected trial when it
    /// switches Wolfe strategies, and each probe is an inner solve.
    pub(crate) value_probe_cache: Vec<ValueProbeCacheEntry>,
    /// Stops the run where the criterion no longer moves. `opt::Bfgs` ends on a
    /// small projected gradient alone, which a shallow, weakly identified valley
    /// never reaches (#1089).
    pub(crate) cost_stall: Option<CostStallGuard>,
    /// The box the guard's projected gradient norm is measured against. A
    /// bound-pinned coordinate keeps an outward pull that the raw norm would count
    /// forever (#1082). `None`: unconstrained.
    pub(crate) cost_stall_bounds: Option<(Array1<f64>, Array1<f64>)>,
    /// The steps `opt` accepted, published by [`OuterAcceptObserver`]. The guard
    /// folds these, not every evaluated trial: a zoom toward one point is a run of
    /// near-equal costs inside a single iteration (#2613).
    pub(crate) accepted_steps: Arc<AcceptedStepLedger>,
    /// First-order evaluations made since the last accepted step, oldest first.
    /// Drained by [`Self::drain_accepted_steps`].
    pub(crate) pending_first_order: Vec<PendingOuterEval>,
    /// The last accepted iterate, starting with the seed. Accepted steps are
    /// matched against it, and a refused trial's linear model is taken at it
    /// (#3018, #3219).
    pub(crate) incumbent: Option<OuterIncumbent>,
    /// Kept rank of the criterion at this run's start (#2765), read from
    /// [`OuterObjective::criterion_rank`]. A trial whose criterion keeps a different
    /// rank prices a different function, so it is refused as a trial point and the line
    /// search shortens its step. `None` keeps no rank. A criterion with several rank
    /// decisions keeps all of them, compared component by component (#3436).
    pub(crate) stratum_rank: Option<CriterionRank>,
    /// The lowest-criterion trial refused for leaving [`Self::stratum_rank`], read by the
    /// seed loop, which restarts the search there when the run ends above it.
    pub(crate) stratum_probe: Option<Arc<Mutex<Option<StratumProbe>>>>,
}

pub(crate) const VALUE_PROBE_CACHE_CAPACITY: usize = 256;

/// Message of the fatal [`ObjectiveEvalError`] that stops BFGS at a cost stall.
/// `opt::Bfgs` returns it verbatim in [`BfgsError::ObjectiveFailed`], and the seed
/// loop rebuilds an outer result from the published [`CostStallExit`], whose
/// [`StationarityClaim`] says whether it converged.
pub(crate) const COST_STALL_CONVERGED_SENTINEL: &str = "OUTER_COST_STALL_CONVERGED";

/// Message that stops ARC at a refused trial which could not have shown progress.
/// The bridge holds no synchronized Hessian there, so the runner always reads it
/// as a non-converged checkpoint.
pub(crate) const ARC_INFEASIBLE_STALL_SENTINEL: &str = "OUTER_ARC_INFEASIBLE_STALL";

/// Message that stops ARC at a point its terminal certificate would accept, so the
/// search and the certificate are one standard (#2817). `opt::Arc` itself stops on
/// an absolute projected-gradient band, which on a flat REML valley is far
/// stricter than the certificate's test of the decrease left.
///
/// The runner reads it as converged: the bridge took the certificate's own test
/// ([`OuterSecondOrderBridge::curvature_stationary_exit`]), or its adjudication of
/// a strict saddle (#1082, #2612), on a synchronized analytic Hessian at this
/// point. The final certificate decides again from a fresh evaluation.
pub(crate) const ARC_CURVATURE_STATIONARY_SENTINEL: &str = "OUTER_ARC_CURVATURE_STATIONARY";

/// Message that stops a trust-region search at a stall with no progress since the
/// previous one ([`opt::StallMonitor::license_continuation`], #2817). The runner
/// reads the incumbent as a non-converged checkpoint, which the terminal
/// certificate judges. `opt` drops the message on the matrix-free route, so that
/// runner reads [`OuterOperatorBridge::unprogressing_stop`] instead.
pub(crate) const ARC_UNPROGRESSING_STALL_SENTINEL: &str = "OUTER_ARC_UNPROGRESSING_STALL";

/// The stall rule's own types (#3018). [`resolvably_below`] is the one test of
/// resolved descent: whether a step bought progress, whether the #2817 licence saw
/// descent, and whether a trial refused for its rank holds descent the seed loop
/// can cross to (#2939).
pub(crate) use opt::{StallSample, StallVerdict, resolvably_below};

pub(crate) use super::decrement_bands::value_representation_band;

/// Best iterate captured by a cost-stall convergence, handed from the bridge
/// (which is moved into `opt::Bfgs`) back to the seed-loop runner via the
/// guard's shared cell.
#[derive(Debug, Clone)]
pub(crate) struct CostStallExit {
    pub(crate) rho: Array1<f64>,
    pub(crate) value: f64,
    pub(crate) grad_norm: f64,
    /// Accepted outer iterates observed when the stall fired (for the runner's
    /// `OuterResult.iterations` field and logging).
    pub(crate) iterations: usize,
    /// What accepted the best iterate as a stationary optimum, if anything.
    /// The runner reports the rebuilt outer result as converged exactly when
    /// this names a certificate ([`StationarityClaim::converged`]).
    pub(crate) claim: StationarityClaim,
    /// `(noise_floor σ̂, probe_radius Δ)` measured over the stall window, reported
    /// as evidence and licensing no bound. See [`opt::StallMonitor::window_probe_scale`].
    pub(crate) probe_scale: Option<(f64, f64)>,
    /// Set when the window that halted the search held only trials refused for leaving
    /// its kept rank (#2939). See [`CostStallGuard::observe_off_stratum`].
    pub(crate) rank_boundary: Option<RankBoundaryStall>,
    /// Refused trials proposed from this incumbent whose model promised at most its
    /// resolution (#3400). See [`CostStallGuard::wall_refusals`].
    pub(crate) wall_refusals: usize,
}

/// What accepted the incumbent a [`CostStallExit`] publishes, if anything
/// (#2902). A publisher names it, so an exit that claims nothing says so.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum StationarityClaim {
    /// No certificate accepted this point; the terminal certificate judges the
    /// incumbent.
    None,
    /// The incumbent's projected gradient met the stationarity band the
    /// terminal certificate applies at that point
    /// ([`CostStallGuard::stationarity_band`]).
    FirstOrderBand { band: f64 },
    /// ARC evaluated its certificate's rung on a synchronized analytic Hessian
    /// AT this point and accepted it.
    ArcCertificate,
}

impl StationarityClaim {
    /// Whether the published exit reports a converged outer result.
    pub(crate) fn converged(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// The cost-stall guard every host outer route folds its samples into: opt's
/// [`opt::StallMonitor`], which owns the stall rule, the escapes, the replay cut
/// and the progress licence (SPEC rule 24, #2900 row 24.1), with what is this
/// criterion's own around it. The band a stall's claim is judged by is the
/// certificate's ([`Self::stationarity_band`]); a sample's resolution is its
/// evaluation's ([`Self::value_resolution`]); the incumbent carries its
/// reduced-Hessian facts so a strict-saddle refusal can say which curvature it
/// refused on (#1082); and every stop the monitor publishes is mirrored into the
/// shared cell the seed-loop runner reads, with the rank a run of unescapable
/// refusals ended at (#2939).
pub(crate) struct CostStallGuard {
    claim_config: OuterConfig,
    monitor: opt::StallMonitor<IncumbentCurvature>,
    /// The kept rank the latest trial refused for leaving it carried, named by a
    /// stop that a run of such refusals ended (#2939).
    refused_rank: Option<CriterionRank>,
    /// The monitor's exit revision last mirrored into [`Self::exit`], and the wall
    /// count last stamped there.
    mirrored_revision: u64,
    mirrored_wall_refusals: usize,
    /// Shared publication slot read by the seed-loop runner after
    /// `optimizer.run()` returns the sentinel error.
    exit: Arc<Mutex<Option<CostStallExit>>>,
}

impl CostStallGuard {
    pub(crate) fn new(claim_config: &OuterConfig, exit: Arc<Mutex<Option<CostStallExit>>>) -> Self {
        let band = super::run::outer_stationarity_band_and_rung(claim_config).bound;
        Self {
            claim_config: claim_config.clone(),
            monitor: opt::StallMonitor::new(move |_| band),
            refused_rank: None,
            mirrored_revision: 0,
            mirrored_wall_refusals: 0,
            exit,
        }
    }

    /// The runner's view of the monitor's published exit.
    fn cost_stall_exit(&self, exit: &opt::StallExit) -> CostStallExit {
        let band = self.stationarity_band();
        CostStallExit {
            rho: exit.point.clone(),
            value: exit.value,
            grad_norm: exit.grad_norm,
            iterations: exit.accepted,
            claim: if exit.converged {
                StationarityClaim::FirstOrderBand { band }
            } else {
                StationarityClaim::None
            },
            probe_scale: exit.probe_scale,
            rank_boundary: exit.unescapable_window.and_then(|window| {
                Some(RankBoundaryStall {
                    kept_rank: self.refused_rank.clone()?,
                    refused_trials: window.refused_trials,
                    band: window.band,
                })
            }),
            wall_refusals: exit.wall_refusals,
        }
    }

    /// Copy what the monitor published since the last mirror into the shared cell:
    /// a new exit whole, or only the wall count it stamped onto the one there,
    /// which may be a checkpoint a bridge published.
    fn mirror(&mut self) {
        let revision = self.monitor.exit_revision();
        let walls = self.monitor.wall_refusals();
        if revision != self.mirrored_revision {
            self.mirrored_revision = revision;
            self.mirrored_wall_refusals = walls;
            let Some(exit) = self.monitor.exit().map(|exit| self.cost_stall_exit(exit)) else {
                return;
            };
            if let Ok(mut slot) = self.exit.lock() {
                *slot = Some(exit);
            }
        } else if walls != self.mirrored_wall_refusals {
            self.mirrored_wall_refusals = walls;
            if let Ok(mut slot) = self.exit.lock()
                && let Some(exit) = slot.as_mut()
            {
                exit.wall_refusals = walls;
            }
        }
    }

    /// Mirror what the monitor published while it reached `verdict`.
    fn mirrored(&mut self, verdict: StallVerdict) -> StallVerdict {
        self.mirror();
        verdict
    }

    /// The incumbent to stop at when a stall is not licensed to continue
    /// ([`opt::StallMonitor::license_continuation`]: resolved descent, a contracted
    /// projected gradient, or a strict-saddle incumbent, #2817); `None` while
    /// continuing is licensed. Every route that installs the guard stops here.
    pub(crate) fn unprogressing_stop(&mut self) -> Option<CostStallExit> {
        let exit = self.monitor.unprogressing_stop()?;
        Some(self.cost_stall_exit(&exit))
    }

    /// Take [`Self::unprogressing_stop`] and publish it for the seed loop. `true`
    /// when the run must stop.
    fn stop_unprogressing(&mut self) -> bool {
        let Some(stop) = self.unprogressing_stop() else {
            return false;
        };
        if let Ok(mut slot) = self.exit.lock() {
            *slot = Some(stop);
        }
        true
    }

    /// Log a stall and the incumbent it was judged at. `trial` names what was
    /// folded.
    fn log_stall(&self, trial: &str, verdict: &StallVerdict) {
        if matches!(verdict, StallVerdict::Continue) {
            return;
        }
        log::debug!(
            "[OUTER] cost stall at {trial}: {verdict:?}; incumbent value={:.6e} (resolution \
             {:.3e}) |Pg|={:.3e} against band {:.3e}; {} consecutive refusal(s), {} of them off \
             the run's rank; escape {}",
            self.best_value(),
            self.best_resolution(),
            self.best_grad_norm(),
            self.stationarity_band(),
            self.infeasible_streak(),
            self.off_stratum_streak(),
            self.stuck_escapes(),
        );
    }

    /// The declared band a stall's claim is judged by (#2817), from one owner:
    /// [`outer_stationarity_band_and_rung`](super::run::outer_stationarity_band_and_rung).
    /// The certificate's per-coordinate band is at least this one wherever
    /// rounding is below the requested resolution (#2954), so the guard does
    /// not claim a point the certificate's first-order band would refuse. No
    /// criterion value enters.
    pub(crate) fn stationarity_band(&self) -> f64 {
        self.monitor.band(self.monitor.best_value())
    }

    /// Stage the reduced-Hessian facts of the sample about to be observed. They
    /// travel with the incumbent only if that sample becomes it (#1082).
    pub(crate) fn stage_sample_curvature(&mut self, curvature: Option<IncumbentCurvature>) {
        self.monitor.stage_payload(curvature);
    }

    pub(crate) fn claim_config(&self) -> &OuterConfig {
        &self.claim_config
    }

    /// A bound on the evaluation error of a criterion value (#3018).
    pub(crate) fn value_resolution(
        &self,
        cost: f64,
        evidence: &crate::estimate::outer_eval_capture::CertificateEvidence,
    ) -> f64 {
        super::decrement_bands::outer_value_band(&self.claim_config, cost, Some(evidence))
    }

    pub(crate) fn best_value(&self) -> f64 {
        self.monitor.best_value()
    }

    /// The evaluation resolution of [`Self::best_value`] (#3018).
    pub(crate) fn best_resolution(&self) -> f64 {
        self.monitor.best_resolution()
    }

    pub(crate) fn best_grad_norm(&self) -> f64 {
        self.monitor.best_grad_norm()
    }

    pub(crate) fn stuck_escapes(&self) -> usize {
        self.monitor.stuck_escapes
    }

    /// Consecutive refused outer trials since the last finite observation: evidence
    /// a stop reports, not a rule (#1082/#1237, #3018).
    pub(crate) fn infeasible_streak(&self) -> usize {
        self.monitor.refused_streak()
    }

    /// Refused trials at a domain wall since the incumbent was adopted (#3400).
    pub(crate) fn wall_refusals(&self) -> usize {
        self.monitor.wall_refusals()
    }

    /// How many of the current refused streak left the run's kept rank (#2939).
    pub(crate) fn off_stratum_streak(&self) -> usize {
        self.monitor.unescapable_streak()
    }

    /// A feasible trial ends a refusal streak even when Wolfe does not accept
    /// it. It grants no cost progress and does not consume an accepted step.
    pub(crate) fn observe_feasible_probe(&mut self) {
        self.monitor.observe_feasible_probe();
    }

    pub(crate) fn accepted_iters(&self) -> usize {
        self.monitor.accepted()
    }

    pub(crate) fn best_rho(&self) -> Option<&Array1<f64>> {
        self.monitor.best_point()
    }

    pub(crate) fn best_curvature(&self) -> Option<&IncumbentCurvature> {
        self.monitor.best_payload()
    }

    /// Take the flag a strict-saddle stall set when it granted its escape, so
    /// the second-order bridge adjudicates the curvature once (#1082).
    pub(crate) fn take_strict_saddle_refusal(&mut self) -> bool {
        let refused = self.monitor.take_strict_saddle_refusal();
        if refused {
            log::debug!(
                "[OUTER] cost stall at a strict-saddle incumbent ({}): refusing to certify the \
                 saddle and returning control to the solver (escape {}).",
                self.best_curvature_note(),
                self.monitor.stuck_escapes,
            );
        }
        refused
    }

    fn best_curvature_note(&self) -> String {
        self.monitor.best_payload().map_or_else(
            || "no reduced-Hessian facts recorded".to_string(),
            |curvature| curvature.render(self.claim_config.native_coordinate_order.as_deref()),
        )
    }

    /// Fold the seed: `value` at `rho`, computed to within `resolution`.
    pub(crate) fn observe_seed(
        &mut self,
        rho: &Array1<f64>,
        value: f64,
        resolution: f64,
        grad_norm: f64,
    ) {
        self.observe_second_order_seed(rho, value, resolution, grad_norm, None);
    }

    pub(crate) fn observe_second_order_seed(
        &mut self,
        rho: &Array1<f64>,
        value: f64,
        resolution: f64,
        grad_norm: f64,
        hessian_psd: Option<bool>,
    ) {
        self.monitor.observe_seed(StallSample {
            point: rho,
            value,
            resolution,
            grad_norm,
            trusted: true,
            curvature_psd: hessian_psd,
        });
        self.mirror();
    }

    /// Fold one accepted iterate, reached by a step whose own model predicted
    /// `predicted_decrease` (#3018): the cubic or quadratic model's for ARC and
    /// the trust region, the linear model's `−g_bᵀs` for a line search. The rule
    /// is [`opt::StallMonitor::observe`]'s: a step that buys no resolved progress
    /// while its model promised none either stalls, and one stalled step decides.
    ///
    /// `sample.trusted` is the inner-PIRLS convergence flag for THIS iterate's
    /// solve, the load-bearing #1426 input: at the under-penalized (λ→0) ridge the
    /// inner PIRLS hits its iteration cap, so the cost it reports is a half-fit
    /// artifact smaller than the honest criterion at the well-penalized optimum. A
    /// non-converged inner solve is therefore never recorded as best and never
    /// judged a stall.
    pub(crate) fn observe(
        &mut self,
        sample: StallSample<'_>,
        predicted_decrease: f64,
    ) -> StallVerdict {
        let verdict = self.monitor.observe(sample, predicted_decrease);
        self.mirrored(verdict)
    }

    /// Fold one REFUSED outer trial — a non-finite cost or a typed refusal,
    /// typically a near-λ=0 separating point whose inner softmax solve did not
    /// converge (#1082/#1237) — proposed by a step whose model predicted
    /// `predicted_decrease` ([`opt::StallMonitor::observe_refused`]).
    pub(crate) fn observe_infeasible(
        &mut self,
        rho: &Array1<f64>,
        predicted_decrease: f64,
    ) -> StallVerdict {
        let verdict = self.monitor.observe_refused(rho, predicted_decrease);
        self.mirrored(verdict)
    }

    /// Fold one finite trial the solver's ratio test REJECTED (#3017). The iterate
    /// did not move, so this is not an outer step and reaches no verdict.
    pub(crate) fn observe_rejected_trial(&mut self, rho: &Array1<f64>) {
        self.monitor.observe_rejected_trial(rho);
    }

    /// Fold one trial refused for keeping a different kept rank than the run's
    /// start (#2765) into the guard (#2939), with its own criterion value and
    /// resolution and its step's model decrease
    /// ([`opt::StallMonitor::observe_unescapable_refusal`]). A trial resolvably
    /// below the incumbent is descent this search cannot take on its own rank and
    /// the seed loop can, so it stops the run at once with no escape.
    pub(crate) fn observe_off_stratum(
        &mut self,
        rho: &Array1<f64>,
        kept_rank: CriterionRank,
        value: f64,
        resolution: f64,
        predicted_decrease: f64,
    ) -> StallVerdict {
        self.refused_rank = Some(kept_rank);
        let verdict =
            self.monitor
                .observe_unescapable_refusal(rho, value, resolution, predicted_decrease);
        self.mirrored(verdict)
    }

    /// Withdraw the monitor's first-order claim from the published exit. Only a
    /// synchronized reduced Hessian can accept a point on a second-order route, so
    /// there the exit is a checkpoint.
    fn revoke_published_convergence(&mut self) {
        if let Ok(mut slot) = self.exit.lock()
            && let Some(exit) = slot.as_mut()
        {
            exit.claim = StationarityClaim::None;
        }
    }
}

#[derive(Clone)]
pub(crate) struct ValueProbeCacheEntry {
    rho: Array1<f64>,
    outcome: CachedValueProbeOutcome,
}

#[derive(Clone)]
pub(crate) enum CachedValueProbeOutcome {
    Cost(f64),
    Recoverable(String),
    Fatal(String),
}

/// Compact rendering of an outer θ point for the `[STAGE] outer eval` trace, which
/// has to tell a λ̂ railed at the box from an interior one (#2596). Coordinates past
/// [`OUTER_TRACE_MAX_COORDS`] are elided.
pub(crate) fn format_outer_theta(theta: &Array1<f64>) -> String {
    const OUTER_TRACE_MAX_COORDS: usize = 12;
    let shown = theta.len().min(OUTER_TRACE_MAX_COORDS);
    let mut out = String::with_capacity(4 + 9 * shown);
    out.push('[');
    for (i, value) in theta.iter().take(shown).enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{value:+.4}"));
    }
    if theta.len() > shown {
        out.push_str(&format!(",…+{}", theta.len() - shown));
    }
    out.push(']');
    out
}

pub(crate) fn trial_rho_distance(reference: Option<&Array1<f64>>, trial: &Array1<f64>) -> f64 {
    let Some(reference) = reference else {
        return f64::NAN;
    };
    if reference.len() != trial.len() {
        return f64::NAN;
    }
    reference
        .iter()
        .zip(trial.iter())
        .map(|(a, b)| {
            let d = b - a;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

pub(crate) fn same_outer_point(a: &Array1<f64>, b: &Array1<f64>) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

pub(crate) fn cached_value_probe_result(
    outcome: &CachedValueProbeOutcome,
) -> Result<f64, ObjectiveEvalError> {
    match outcome {
        CachedValueProbeOutcome::Cost(cost) => Ok(*cost),
        CachedValueProbeOutcome::Recoverable(message) => {
            Err(ObjectiveEvalError::recoverable(message.clone()))
        }
        CachedValueProbeOutcome::Fatal(message) => Err(ObjectiveEvalError::fatal(message.clone())),
    }
}

pub(crate) fn cache_value_probe_result(
    result: &Result<f64, ObjectiveEvalError>,
) -> CachedValueProbeOutcome {
    match result {
        Ok(cost) => CachedValueProbeOutcome::Cost(*cost),
        Err(err) if err.is_recoverable() => {
            CachedValueProbeOutcome::Recoverable(err.message().to_string())
        }
        Err(err) => CachedValueProbeOutcome::Fatal(err.message().to_string()),
    }
}

pub(crate) fn value_probe_outcome_label(outcome: &CachedValueProbeOutcome) -> &'static str {
    match outcome {
        CachedValueProbeOutcome::Cost(_) => "cost",
        CachedValueProbeOutcome::Recoverable(_) => "recoverable",
        CachedValueProbeOutcome::Fatal(_) => "fatal",
    }
}

/// Whether a memoized value probe is a refused trial, kept across value+gradient
/// evaluations so a re-queried refusal does not pay another inner solve. A
/// finite cost is never a refusal: refusals arrive as typed
/// [`ObjectiveEvalError`]s, and `finite_cost_or_error` turns a non-finite cost
/// into one before it is cached (#3543).
pub(crate) fn value_probe_reject_outcome(outcome: &CachedValueProbeOutcome) -> bool {
    match outcome {
        CachedValueProbeOutcome::Cost(_) => false,
        CachedValueProbeOutcome::Recoverable(_) | CachedValueProbeOutcome::Fatal(_) => true,
    }
}

pub(crate) fn remember_value_probe(
    cache: &mut Vec<ValueProbeCacheEntry>,
    rho: &Array1<f64>,
    outcome: CachedValueProbeOutcome,
) {
    if let Some(entry) = cache
        .iter_mut()
        .find(|entry| same_outer_point(&entry.rho, rho))
    {
        entry.outcome = outcome;
        return;
    }
    if cache.len() == VALUE_PROBE_CACHE_CAPACITY {
        cache.remove(0);
    }
    cache.push(ValueProbeCacheEntry {
        rho: rho.clone(),
        outcome,
    });
}

/// Classify a failure of an evaluation a bridge makes for its solver.
///
/// Every such evaluation is at a trial point: `run_plan` evaluates the seed itself
/// and hands it over with `with_initial_sample`. The incumbent has a feasible
/// sample, so an inner Hessian that cannot be factored at one other `rho`, a
/// saturated row, or an `eta` outside an inverse link's domain says only that this
/// `rho` is outside the criterion's domain: `opt` must shorten the step, not end
/// the fit (#2273, #2627, #2685). The same types stay fatal through
/// [`into_objective_error`] at a seed and at the terminal certificate, where they
/// can describe the problem itself.
fn into_trial_error(context: &str, err: EstimationError) -> ObjectiveEvalError {
    match err {
        err @ EstimationError::HessianNotPositiveDefinite { .. }
        | err @ EstimationError::PirlsRowGeometryUnrepresentable { .. }
        | err @ EstimationError::InverseLinkDomainViolation { .. } => {
            ObjectiveEvalError::recoverable_from(err).with_context(context)
        }
        err => into_objective_error(context, err),
    }
}

#[cfg(test)]
#[path = "trial_error_tests.rs"]
mod trial_error_tests;

impl ZerothOrderObjective for OuterFirstOrderBridge<'_> {
    fn eval_cost(&mut self, x: &Array1<f64>) -> Result<f64, ObjectiveEvalError> {
        // A stall must halt this call rather than pay another inner solve first
        // (#2613).
        self.drain_accepted_steps()?;
        self.layout
            .validate_point_len(x, "outer eval_cost failed")?;
        let trial_rho_distance = trial_rho_distance(self.last_value_grad_rho.as_ref(), x);
        let stage_start = std::time::Instant::now();
        if let Some(entry) = self
            .value_probe_cache
            .iter()
            .find(|entry| same_outer_point(&entry.rho, x))
        {
            let outcome_label = value_probe_outcome_label(&entry.outcome);
            log::debug!(
                "[STAGE] outer eval start order=Value dim={} trial_rho_distance={:.3e} (first-order bridge, eval={}, cached=true)",
                x.len(),
                trial_rho_distance,
                self.first_order_evals
            );
            match &entry.outcome {
                CachedValueProbeOutcome::Cost(cost) => log::debug!(
                    "[STAGE] outer eval end order=Value elapsed={:.3}s cost={:.6e} trial_rho_distance={:.3e} (first-order bridge, eval={}, cached=true)",
                    stage_start.elapsed().as_secs_f64(),
                    cost,
                    trial_rho_distance,
                    self.first_order_evals
                ),
                CachedValueProbeOutcome::Recoverable(_) | CachedValueProbeOutcome::Fatal(_) => {
                    log::debug!(
                        "[STAGE] outer eval end order=Value elapsed={:.3}s outcome={} trial_rho_distance={:.3e} (first-order bridge, eval={}, cached=true)",
                        stage_start.elapsed().as_secs_f64(),
                        outcome_label,
                        trial_rho_distance,
                        self.first_order_evals
                    );
                }
            }
            if matches!(entry.outcome, CachedValueProbeOutcome::Cost(_))
                && let Some(guard) = self.cost_stall.as_mut()
            {
                guard.observe_feasible_probe();
            }
            return cached_value_probe_result(&entry.outcome);
        }
        log::debug!(
            "[STAGE] outer eval start order=Value dim={} trial_rho_distance={:.3e} (first-order bridge, eval={})",
            x.len(),
            trial_rho_distance,
            self.first_order_evals
        );
        // The refused trial's own criterion value when it left the run's stratum.
        let mut left_stratum: Option<f64> = None;
        let result = self
            .obj
            .eval_with_order(x, OuterEvalOrder::Value)
            .map_err(|err| into_trial_error("outer eval_cost failed", err))
            .and_then(|eval| finite_cost_or_error("outer eval_cost failed", eval.cost))
            .and_then(|cost| match self.refuse_off_stratum_trial(x, cost) {
                Some(refusal) => {
                    left_stratum = Some(cost);
                    Err(into_objective_error("outer eval_cost failed", refusal))
                }
                None => Ok(cost),
            });
        let cached_outcome = cache_value_probe_result(&result);
        remember_value_probe(&mut self.value_probe_cache, x, cached_outcome);
        match &result {
            Ok(cost) => {
                if let Some(guard) = self.cost_stall.as_mut() {
                    guard.observe_feasible_probe();
                }
                log::debug!(
                    "[STAGE] outer eval end order=Value elapsed={:.3}s cost={:.6e} trial_rho_distance={:.3e} (first-order bridge, eval={}) theta={}",
                    stage_start.elapsed().as_secs_f64(),
                    cost,
                    trial_rho_distance,
                    self.first_order_evals,
                    format_outer_theta(x),
                );
            }
            Err(err) if err.is_recoverable() => {
                log::debug!(
                    "[STAGE] outer eval end order=Value elapsed={:.3}s outcome=recoverable trial_rho_distance={:.3e} (first-order bridge, eval={}) theta={} reason={}",
                    stage_start.elapsed().as_secs_f64(),
                    trial_rho_distance,
                    self.first_order_evals,
                    format_outer_theta(x),
                    err,
                );
                // A refused probe has no value, so the linear model at the incumbent
                // decides whether it stalls (#3018). This also ends a run whose every
                // probe is refused (#3219): backtracking by a factor `β` along `d`
                // brings the model decrease `α·|gᵀd|` down to the incumbent's
                // resolution `R` within `⌈log_{1/β}(α₀·|gᵀd| / R)⌉ + 1` probes.
                let predicted_decrease = self
                    .incumbent
                    .as_ref()
                    .map_or(f64::NAN, |incumbent| incumbent.linear_model_decrease(x));
                if let Some(guard) = self.cost_stall.as_mut() {
                    let verdict = match (left_stratum, self.stratum_rank.as_ref()) {
                        (Some(refused_cost), Some(kept_rank)) => {
                            // The value lane publishes no evidence, so the trial's
                            // value carries only its own rounding.
                            let refused_resolution =
                                guard.value_resolution(refused_cost, &Default::default());
                            guard.observe_off_stratum(
                                x,
                                kept_rank.clone(),
                                refused_cost,
                                refused_resolution,
                                predicted_decrease,
                            )
                        }
                        _ => guard.observe_infeasible(x, predicted_decrease),
                    };
                    self.act_on_stall(verdict, "a refused BFGS probe")?;
                }
            }
            Err(_err) => {
                log::debug!(
                    "[STAGE] outer eval end order=Value elapsed={:.3}s outcome=fatal trial_rho_distance={:.3e} (first-order bridge, eval={})",
                    stage_start.elapsed().as_secs_f64(),
                    trial_rho_distance,
                    self.first_order_evals
                );
            }
        }
        result
    }
}

// Keep the bridge available after BFGS returns so its terminal refusal streak
// can accompany a line-search failure without changing the solver's verdict.
impl ZerothOrderObjective for &mut OuterFirstOrderBridge<'_> {
    fn eval_cost(&mut self, x: &Array1<f64>) -> Result<f64, ObjectiveEvalError> {
        (**self).eval_cost(x)
    }
}

impl FirstOrderObjective for &mut OuterFirstOrderBridge<'_> {
    fn eval_grad(&mut self, x: &Array1<f64>) -> Result<FirstOrderSample, ObjectiveEvalError> {
        (**self).eval_grad(x)
    }
}

impl FirstOrderObjective for OuterFirstOrderBridge<'_> {
    fn eval_grad(&mut self, x: &Array1<f64>) -> Result<FirstOrderSample, ObjectiveEvalError> {
        self.layout.validate_point_len(x, "outer eval failed")?;
        self.drain_accepted_steps()?;
        // Rescue steps can ask for a gradient without a preceding value probe.
        // On a rank-constrained search, establish feasibility first: derivatives
        // across the rank boundary belong to another criterion. Ordinary Wolfe
        // probes already have a cached value and pay no additional evaluation.
        let at_incumbent = self.incumbent.as_ref()
            .is_some_and(|incumbent| same_outer_point(&incumbent.rho, x));
        let priced_here = self.value_probe_cache.iter().any(|entry| {
            same_outer_point(&entry.rho, x)
                && matches!(entry.outcome, CachedValueProbeOutcome::Cost(_))
        });
        if self.stratum_rank.is_some() && !at_incumbent && !priced_here {
            self.eval_cost(x)?;
        }
        let stage_start = std::time::Instant::now();
        log::debug!(
            "[STAGE] outer eval start order=ValueAndGradient dim={} (first-order bridge, eval={})",
            x.len(),
            self.first_order_evals
        );
        let (evaluated, evidence) = evaluate_with_certificate_evidence(
            self.cost_stall.is_some(),
            || self.obj.eval_with_order(x, OuterEvalOrder::ValueAndGradient),
        );
        let evaluated = evaluated
            .map_err(|err| into_trial_error("outer eval failed", err))
            .and_then(|eval| {
                finite_outer_first_order_eval_or_error("outer eval failed", self.layout, eval)
            })
            .and_then(|eval| match self.refuse_off_stratum_trial(x, eval.cost) {
                Some(refusal) => Err(into_objective_error("outer eval failed", refusal)),
                None => Ok(eval),
            });
        // `opt` answers a recoverable failure by halving the step and keeps no
        // reason, so the reason is written here (#2982).
        let eval = match evaluated {
            Ok(eval) => eval,
            Err(err) => {
                log::debug!(
                    "[STAGE] outer eval end order=ValueAndGradient elapsed={:.3}s outcome={} trial_rho_distance={:.3e} (first-order bridge, eval={}) theta={} reason={}",
                    stage_start.elapsed().as_secs_f64(),
                    if err.is_recoverable() {
                        "recoverable"
                    } else {
                        "fatal"
                    },
                    trial_rho_distance(self.last_value_grad_rho.as_ref(), x),
                    self.first_order_evals,
                    format_outer_theta(x),
                    err,
                );
                return Err(err);
            }
        };
        let g_norm = eval.gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
        let gradient = eval.gradient;
        self.last_value_grad_rho = Some(x.clone());
        self.value_probe_cache
            .retain(|entry| value_probe_reject_outcome(&entry.outcome));
        log::debug!(
            "[STAGE] outer eval end order=ValueAndGradient elapsed={:.3}s cost={:.6e} |g|={:.3e} (first-order bridge, eval={}) theta={} g={}",
            stage_start.elapsed().as_secs_f64(),
            eval.cost,
            g_norm,
            self.first_order_evals,
            format_outer_theta(x),
            format_outer_theta(&gradient),
        );
        self.first_order_evals = self.first_order_evals.saturating_add(1);
        // This evaluation may be a rejected trial, so it is only recorded here;
        // `drain_accepted_steps` folds it once `opt` reports which one it accepted
        // (#2613). The inner convergence flag describes the solve this evaluation
        // just ran, so it is read now (#1426).
        let inner_converged = inner_solve_converged(self.inner_progress.as_ref());
        if let Some(guard) = self.cost_stall.as_ref() {
            let resolution = guard.value_resolution(eval.cost, &evidence);
            // The KKT residual against the rail-relaxed box, as the terminal
            // certificate measures it (#1082, #2412).
            let projected_grad_norm =
                rail_projected_gradient_norm(x, &gradient, self.cost_stall_bounds.as_ref());
            let sample = PendingOuterEval {
                rho: x.clone(),
                cost: eval.cost,
                resolution,
                gradient: gradient.clone(),
                projected_grad_norm,
                inner_converged,
            };
            if self.pending_first_order.len() >= PENDING_FIRST_ORDER_CAPACITY {
                self.pending_first_order.remove(0);
            }
            self.pending_first_order.push(sample);
        }
        Ok(FirstOrderSample {
            value: eval.cost,
            gradient,
        })
    }
}

impl OuterFirstOrderBridge<'_> {
    /// Evidence for a line search exhausted solely by rank refusals at its
    /// accepted checkpoint. This reports the cause; it grants no convergence.
    pub(crate) fn terminal_rank_boundary(&self, point: &Array1<f64>) -> Option<RankBoundaryStall> {
        let incumbent = self.incumbent.as_ref()?;
        let guard = self.cost_stall.as_ref()?;
        if !same_outer_point(&incumbent.rho, point)
            || guard.off_stratum_streak() == 0
            || guard.off_stratum_streak() != guard.infeasible_streak()
        {
            return None;
        }
        Some(RankBoundaryStall {
            kept_rank: self.stratum_rank.clone()?,
            refused_trials: guard.off_stratum_streak(),
            band: guard.stationarity_band(),
        })
    }

    /// Refuse a trial whose criterion keeps a different rank than this run's start (#2765).
    ///
    /// Called once an evaluation has validated, with the criterion value it returned. The
    /// refusal is a trial-point refusal, so the line search shortens its step as it does
    /// at any infeasible trial, and it stands whatever the trial's mode says: two ranks
    /// price two criteria and a line search comparing them compares nothing (#2939).
    ///
    /// What the trial's mode does decide is which refused trial the run keeps to restart
    /// from ([`better_stratum_probe`]): a trial whose published mode sat below the one the
    /// incumbent's own branch reached at that same θ is on a branch this run is not, and
    /// that comparison is in `f` at one θ rather than across two criteria (gam#3173).
    fn refuse_off_stratum_trial(&self, x: &Array1<f64>, cost: f64) -> Option<EstimationError> {
        let stratum_rank = self.stratum_rank.as_ref()?;
        let rank = self.obj.criterion_rank()?;
        if rank == *stratum_rank {
            return None;
        }
        let incumbent_mode_excess = self.obj.incumbent_mode_excess();
        if let Some(cell) = self.stratum_probe.as_ref()
            && let Ok(mut slot) = cell.lock()
            && slot
                .as_ref()
                .is_none_or(|probe| better_stratum_probe(incumbent_mode_excess, cost, probe))
        {
            *slot = Some(StratumProbe {
                rho: x.clone(),
                cost,
                rank: rank.clone(),
                incumbent_mode_excess,
            });
        }
        Some(EstimationError::TrialPointRefused {
            reason: format!(
                "the criterion at this trial keeps rank {rank}, not the rank {stratum_rank} this \
                 search started on; two ranks price two criteria"
            ),
        })
    }

    /// Fold every accepted outer step `opt` has reported since the last evaluation
    /// into the cost-stall guard (#2613). Both evaluations start here: the accept
    /// fires after the line search that produced the step, and an error is the only
    /// way to stop `opt::Bfgs`.
    fn drain_accepted_steps(&mut self) -> Result<(), ObjectiveEvalError> {
        let steps = self.accepted_steps.drain();
        if self.cost_stall.is_none() || steps.is_empty() {
            return Ok(());
        }
        let mut outcome = Ok(());
        for step in &steps {
            match self.resolve_accepted_iterate(step) {
                Some(sample) => {
                    self.incumbent = Some(OuterIncumbent::at(&sample));
                    outcome = self.fold_accepted_iterate(&sample, step.predicted_decrease);
                    if outcome.is_err() {
                        break;
                    }
                }
                None => log::trace!(
                    "[OUTER] accepted outer step {} (step_norm={:.3e}, actual_decrease={:.3e}) \
                     matched none of the {} first-order evaluations since the last accept; \
                     the cost-stall guard skips it rather than fold a point opt did not accept",
                    step.iter,
                    step.step_norm,
                    step.actual_decrease,
                    self.pending_first_order.len(),
                ),
            }
        }
        self.pending_first_order.clear();
        outcome
    }

    /// Decide WHICH pending first-order evaluation is the iterate `opt`
    /// accepted.
    ///
    /// `opt::StepInfo` carries no point: only `actual_decrease = f_k − f_next`
    /// and `step_norm = ‖x_next − x_k‖`. Both are reconcilable against the
    /// bridge's own incumbent, and the cost is the sharper of the two (an f64
    /// criterion value pins an iterate; a step LENGTH does not distinguish two
    /// trials equidistant from `x_k`). So match on the reconstructed cost
    /// first, newest candidate wins, and fall back to the step length only when
    /// no cost matches — which happens when `opt` moved the incumbent through
    /// one of its rescue paths (global-best salvage, trust-region dogleg), none
    /// of which fire the observer, leaving this bridge's incumbent stale.
    fn resolve_accepted_iterate(&self, step: &AcceptedOuterStep) -> Option<PendingOuterEval> {
        if self.pending_first_order.is_empty() {
            return None;
        }
        let target = self
            .incumbent
            .as_ref()
            .map(|incumbent| incumbent.cost - step.actual_decrease)
            .filter(|target| target.is_finite());
        if let Some(target) = target {
            let slack = ACCEPTED_STEP_COST_MATCH_ULPS * f64::EPSILON * (1.0 + target.abs());
            if let Some(found) = self
                .pending_first_order
                .iter()
                .rev()
                .find(|entry| (entry.cost - target).abs() <= slack)
            {
                return Some(found.clone());
            }
        }
        // Step-length fallback. Without a usable incumbent ρ there is nothing
        // to measure a length against, so take the most recent evaluation —
        // the line search returns the trial it evaluated last on every path
        // that does not go through a rescue.
        let Some(incumbent_rho) = self.incumbent.as_ref().map(|incumbent| &incumbent.rho) else {
            return self.pending_first_order.last().cloned();
        };
        if !step.step_norm.is_finite() {
            return self.pending_first_order.last().cloned();
        }
        self.pending_first_order
            .iter()
            .rev()
            .map(|entry| {
                let moved = entry
                    .rho
                    .iter()
                    .zip(incumbent_rho.iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                (entry, (moved - step.step_norm).abs())
            })
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(entry, _)| entry.clone())
    }

    /// Fold one accepted outer iterate into the cost-stall guard.
    fn fold_accepted_iterate(
        &mut self,
        sample: &PendingOuterEval,
        predicted_decrease: f64,
    ) -> Result<(), ObjectiveEvalError> {
        let Some(guard) = self.cost_stall.as_mut() else {
            return Ok(());
        };
        let verdict = guard.observe(
            StallSample {
                point: &sample.rho,
                value: sample.cost,
                resolution: sample.resolution,
                grad_norm: sample.projected_grad_norm,
                trusted: sample.inner_converged,
                curvature_psd: None,
            },
            predicted_decrease,
        );
        // A steep point that stalls has a cost and a gradient that disagree. Every
        // inner solve runs to its residual tolerance (#3536), so what remains is
        // warm-start hysteresis on a near-flat inner ridge (#2349): ask for a cold
        // re-evaluation, which only subscribed objectives act on
        // (`InnerProgressFeedback::force_cold`).
        if matches!(verdict, StallVerdict::Escape { .. })
            && let Some(feedback) = self.inner_progress.as_ref()
        {
            feedback.force_cold.store(true, Ordering::Relaxed);
        }
        self.act_on_stall(verdict, "an accepted BFGS step")
    }

    /// Go on, or stop the run at the incumbent the guard published. An escape is a
    /// continuation, and continuing needs evidence that it buys something (#2817).
    fn act_on_stall(
        &mut self,
        verdict: StallVerdict,
        trial: &str,
    ) -> Result<(), ObjectiveEvalError> {
        let Some(guard) = self.cost_stall.as_mut() else {
            return Ok(());
        };
        guard.log_stall(trial, &verdict);
        let stops = match verdict {
            StallVerdict::Continue => false,
            StallVerdict::Escape { .. } => guard.stop_unprogressing(),
            StallVerdict::Converged | StallVerdict::Floor { .. } => true,
        };
        if stops {
            return Err(ObjectiveEvalError::fatal(
                COST_STALL_CONVERGED_SENTINEL.to_string(),
            ));
        }
        Ok(())
    }
}

/// Whether the inner solve of the outer evaluation that just ran converged. `true`
/// where no feedback is wired or no inner solve has reported: the guard withholds
/// trust only from a solve known not to have converged (#1426).
pub(crate) fn inner_solve_converged(feedback: Option<&InnerProgressFeedback>) -> bool {
    match feedback {
        Some(feedback) if feedback.last_iters.load(Ordering::Relaxed) != 0 => {
            feedback.last_converged.load(Ordering::Relaxed)
        }
        _ => true,
    }
}

#[cfg(test)]
#[path = "value_gradient_refusal_2982_tests.rs"]
mod value_gradient_refusal_2982_tests;

pub(crate) struct OuterSecondOrderBridge<'a> {
    pub(crate) obj: &'a mut dyn OuterObjective,
    pub(crate) layout: OuterThetaLayout,
    pub(crate) hessian_source: HessianSource,
    /// Gradient and Hessian evaluations, for the log.
    pub(crate) eval_count: usize,
    pub(crate) inner_progress: Option<InnerProgressFeedback>,
    /// See [`OuterFirstOrderBridge::last_value_grad_rho`].
    pub(crate) last_value_grad_rho: Option<Array1<f64>>,
    /// See [`OuterFirstOrderBridge::cost_stall`]. On a near-separable multinomial
    /// fit the criterion keeps falling as λ → 0 and ARC would bounce off the lower
    /// box until its iteration cap (#1237).
    pub(crate) cost_stall: Option<CostStallGuard>,
    /// See [`OuterFirstOrderBridge::cost_stall_bounds`].
    pub(crate) cost_stall_bounds: Option<(Array1<f64>, Array1<f64>)>,
    /// The criterion's statistical resolution `τ_stat`
    /// ([`super::run::outer_criterion_resolution`]) for the online decrement stop,
    /// or `None` on a route without that stop.
    pub(crate) curvature_stationary_resolution: Option<f64>,
    /// The last evaluated trial, held until `opt::Arc`'s ratio test decides it,
    /// and the ledger the run's [`OuterAcceptObserver`] reports that decision
    /// through (#3017).
    pub(crate) accepted_trials: AcceptedTrialGate<PendingSecondOrderTrial>,
    /// The configuration the terminal certificate takes its Newton-decrement
    /// verdict under (#2954), or `None` on a route that takes none. When set, every
    /// Hessian evaluation publishes its certificate evidence and
    /// [`Self::curvature_stationary_exit`] decides on that verdict.
    pub(crate) decrement_verdict_config: Option<&'a OuterConfig>,
}

impl ZerothOrderObjective for OuterSecondOrderBridge<'_> {
    fn eval_cost(&mut self, x: &Array1<f64>) -> Result<f64, ObjectiveEvalError> {
        self.layout
            .validate_point_len(x, "outer eval_cost failed")?;
        let trial_rho_distance = trial_rho_distance(self.last_value_grad_rho.as_ref(), x);
        let stage_start = std::time::Instant::now();
        log::debug!(
            "[STAGE] outer eval start order=Value dim={} trial_rho_distance={:.3e}",
            x.len(),
            trial_rho_distance
        );
        let eval = self
            .obj
            .eval_with_order(x, OuterEvalOrder::Value)
            .map_err(|err| into_trial_error("outer eval_cost failed", err))?;
        let cost = finite_cost_or_error("outer eval_cost failed", eval.cost)?;
        log::debug!(
            "[STAGE] outer eval end order=Value elapsed={:.3}s cost={:.6e} trial_rho_distance={:.3e}",
            stage_start.elapsed().as_secs_f64(),
            cost,
            trial_rho_distance
        );
        Ok(cost)
    }
}

impl FirstOrderObjective for OuterSecondOrderBridge<'_> {
    fn eval_grad(&mut self, x: &Array1<f64>) -> Result<FirstOrderSample, ObjectiveEvalError> {
        self.layout.validate_point_len(x, "outer eval failed")?;
        let stage_start = std::time::Instant::now();
        log::debug!(
            "[STAGE] outer eval start order=ValueAndGradient dim={}",
            x.len()
        );
        let eval = self
            .obj
            .eval_with_order(x, OuterEvalOrder::ValueAndGradient)
            .map_err(|err| into_trial_error("outer eval failed", err))?;
        let eval = finite_outer_first_order_eval_or_error("outer eval failed", self.layout, eval)?;
        self.eval_count += 1;
        let g_norm = eval.gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
        self.last_value_grad_rho = Some(x.clone());
        log::debug!(
            "[STAGE] outer eval end order=ValueAndGradient elapsed={:.3}s cost={:.6e} |g|={:.3e}",
            stage_start.elapsed().as_secs_f64(),
            eval.cost,
            g_norm,
        );
        log::debug!(
            "[OUTER] eval#{n} (grad) cost={cost:.6e} |g|={gnorm:.3e} rho=[{rho}]",
            n = self.eval_count,
            cost = eval.cost,
            gnorm = g_norm,
            rho = x
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join(","),
        );
        Ok(FirstOrderSample {
            value: eval.cost,
            gradient: eval.gradient,
        })
    }
}

impl OuterSecondOrderBridge<'_> {
    /// Act on `opt::Arc`'s decision about the pending trial (#3017). An
    /// accepted trial is folded into the cost-stall guard as the new iterate,
    /// with the decrease its step's cubic model predicted (#3018), and a stop
    /// that fold reaches is returned; a rejected one is recorded as a trial
    /// that did not move the iterate
    /// ([`CostStallGuard::observe_rejected_trial`]); and a refused one is judged
    /// by the decrease its step's model predicted
    /// ([`Self::observe_cost_stall_infeasible`]).
    ///
    /// `eval_hessian` calls this before it evaluates anything, since the
    /// observer reports on the previous trial only after that trial's
    /// evaluation has returned. A stop therefore ends the run at the accepted
    /// iterate before the new trial is spent.
    pub(crate) fn settle_pending_trial(&mut self) -> Option<ObjectiveEvalError> {
        match self.accepted_trials.decide()? {
            TrialDecision::Accepted(trial, predicted_decrease) => {
                self.observe_cost_stall(&trial, predicted_decrease)
            }
            TrialDecision::Rejected(trial) => {
                self.cost_stall
                    .as_mut()?
                    .observe_rejected_trial(&trial.rho);
                None
            }
            TrialDecision::Refused(point, predicted_decrease) => {
                self.observe_cost_stall_infeasible(&point, predicted_decrease)
            }
        }
    }

    /// Fold one accepted ARC iterate into the cost-stall guard (#3017), and decide
    /// whether the run stops there.
    ///
    /// The guard's verdict is first-order, so it cannot halt a second-order search:
    /// the certificate's own test decides (#2817), whatever the guard says, and it
    /// refuses available descent, a strict saddle and a point that is not the
    /// incumbent. Where that test does not accept a stalled point, going on needs
    /// evidence that it buys something.
    fn observe_cost_stall(
        &mut self,
        trial: &PendingSecondOrderTrial,
        predicted_decrease: f64,
    ) -> Option<ObjectiveEvalError> {
        let projected_grad_norm = rail_projected_gradient_norm(
            &trial.rho,
            &trial.gradient,
            self.cost_stall_bounds.as_ref(),
        );
        let guard = self.cost_stall.as_mut()?;
        // What this step bought against the incumbent it left, and the evaluation
        // error of that difference (#3287).
        let step_decrease = guard.best_value() - trial.cost;
        let step_resolution = guard.best_resolution() + trial.resolution;
        guard.stage_sample_curvature(trial.curvature.clone());
        let verdict = guard.observe(
            StallSample {
                point: &trial.rho,
                value: trial.cost,
                resolution: trial.resolution,
                grad_norm: projected_grad_norm,
                trusted: trial.inner_converged,
                curvature_psd: trial.hessian_psd,
            },
            predicted_decrease,
        );
        guard.log_stall("an accepted ARC step", &verdict);
        match verdict {
            StallVerdict::Continue => {}
            // As in `OuterFirstOrderBridge::fold_accepted_iterate` (#2349).
            StallVerdict::Escape { .. } => {
                if let Some(feedback) = self.inner_progress.as_ref() {
                    feedback.force_cold.store(true, Ordering::Relaxed);
                }
            }
            StallVerdict::Converged | StallVerdict::Floor { .. } => {
                guard.revoke_published_convergence();
            }
        }
        // An escape granted at a strict-saddle incumbent is adjudicated against the
        // criterion before it is spent (#1082).
        if let Some(stop) = self.adjudicate_strict_saddle_refusal(&trial.rho) {
            return Some(stop);
        }
        if let Some(stop) = self.curvature_stationary_exit(trial, step_decrease, step_resolution) {
            return Some(stop);
        }
        let stalled = !matches!(verdict, StallVerdict::Continue);
        (stalled && self.cost_stall.as_mut()?.stop_unprogressing())
            .then(|| ObjectiveEvalError::fatal(ARC_UNPROGRESSING_STALL_SENTINEL.to_string()))
    }

    /// The certificate's own acceptance test, applied to a point ARC has accepted
    /// (#2817). Returns the halt sentinel exactly when the terminal certificate
    /// would accept the point.
    ///
    /// Where the evaluation published its certificate evidence and the route
    /// declares its size, the test is the Newton-decrement verdict (#2954) with the
    /// certificate's face. It is taken at every accepted point: on a smoothing
    /// parameter penalized out of the fit the gradient decays as `e^{−ρ}` and each
    /// Newton step is one e-fold, so waiting for a stall walks several e-folds past
    /// the first certified point.
    ///
    /// Where that verdict is not taken, or is a genuine saddle the certificate
    /// leaves to its first-order ladder, the certificate's curvature-resolvability
    /// rung decides: `½·gᵀH⁻¹g ≤ τ` at a reduced Hessian that is PSD at the
    /// criterion's curvature resolution. A residual along a near-flat direction
    /// inflates `gᵀH⁻¹g`, so descent still available is refused. The rung also
    /// requires that the accepted step did not resolvably buy more than `τ`, which
    /// would contradict it.
    ///
    /// The point must be the best the trajectory has produced.
    fn curvature_stationary_exit(
        &mut self,
        trial: &PendingSecondOrderTrial,
        step_decrease: f64,
        step_resolution: f64,
    ) -> Option<ObjectiveEvalError> {
        let PendingSecondOrderTrial {
            rho: x,
            cost,
            gradient,
            hessian,
            hessian_psd,
            evidence,
            ..
        } = trial;
        let (cost, evidence) = (*cost, evidence.as_ref());
        let tau_stat = self.curvature_stationary_resolution?;
        // The resolution at this point's own value (#3286): at a route that
        // declares no size, its arithmetic resolution, never zero.
        let resolution = super::decrement_bands::outer_resolution(
            tau_stat,
            super::decrement_bands::outer_value_band(
                self.cost_stall.as_ref()?.claim_config(),
                cost,
                evidence,
            ),
        );
        if *hessian_psd != Some(true)
            || !cost.is_finite()
            || !resolution.is_finite()
            || resolution <= 0.0
        {
            return None;
        }
        let hessian = hessian.as_ref()?;
        let rail_bounds = self.cost_stall_bounds.as_ref().map(rail_relaxed_bounds);
        let projected = project_gradient_vector(x, gradient, rail_bounds.as_ref());
        let projected_norm = projected.iter().map(|v| v * v).sum::<f64>().sqrt();
        // #2954: the certificate's verdict, where it is taken, is the rung.
        let verdict_decided = self
            .decrement_verdict_config
            .zip(evidence)
            .and_then(|(config, evidence)| {
                match super::decrement_bands::outer_decrement_verdict(
                    config,
                    hessian,
                    &projected,
                    &certificate_railed_coordinates(x, config),
                    cost,
                    evidence,
                ) {
                    Ok(decision) => Some(decision),
                    Err(reason) => {
                        log::debug!(
                            "[OUTER] ARC online stop: Newton-decrement verdict not taken: \
                             {reason}; the curvature-resolvability rung decides (#2954)"
                        );
                        None
                    }
                }
            })
            .and_then(|decision| {
                super::decrement_bands::decrement_stationarity_bound(
                    projected_norm,
                    &decision.verdict,
                )
                .map(|standard| (decision.verdict, standard.bound))
            });
        let rung = match verdict_decided {
            Some((verdict, bound)) => {
                if !(projected_norm <= bound) {
                    log::debug!(
                        "[OUTER] ARC online stop declined: Newton-decrement verdict {verdict:?} \
                         refuses |Pg|={projected_norm:.3e} against bound {bound:.3e}, as the \
                         certificate would (#2954)"
                    );
                    return None;
                }
                format!("Newton-decrement verdict {verdict:?} (bound {bound:.3e})")
            }
            None => {
                if !(step_decrease <= resolution + step_resolution) {
                    return None;
                }
                // `hessian_psd` was judged at the criterion's curvature resolution,
                // so the decrement is taken there too: at the arithmetic shift alone
                // it could find no factor (#1082).
                let decrement = super::run::newton_predicted_decrease_at_resolution(
                    hessian,
                    &projected,
                    super::run::criterion_curvature_resolution(resolution),
                )?;
                if !decrement.is_finite() || decrement > resolution {
                    return None;
                }
                format!(
                    "Newton ½gᵀH⁻¹g={decrement:.3e} ≤ criterion resolution τ={resolution:.3e} \
                     at |V|={cost:.6e}"
                )
            }
        };
        let guard = self.cost_stall.as_mut()?;
        // The guard has already folded this point in, so this says that the point is
        // the incumbent. A trial it declined to adopt cannot end the run.
        if !(cost <= guard.best_value()) {
            return None;
        }
        log::debug!(
            "[OUTER] ARC stopping at the point its own certificate accepts: {rung}; reduced \
             Hessian PSD; |Pg|={projected_norm:.3e} after {iters} accepted outer iteration(s). The \
             absolute gradient band the solver was driven to is a different and unrelated \
             standard (#2817).",
            iters = guard.accepted_iters(),
        );
        if let Ok(mut slot) = guard.exit.lock() {
            *slot = Some(CostStallExit {
                rho: x.clone(),
                value: cost,
                grad_norm: projected_norm,
                iterations: guard.accepted_iters(),
                claim: StationarityClaim::ArcCertificate,
                // No stall fired, so no stall evidence is reported: the
                // rung that stopped this run is the decrement.
                probe_scale: None,
                rank_boundary: None,
                wall_refusals: guard.wall_refusals(),
            });
        }
        Some(ObjectiveEvalError::fatal(
            ARC_CURVATURE_STATIONARY_SENTINEL.to_string(),
        ))
    }

    /// The terminal certificate's adjudication of a strict saddle, run when the
    /// guard refuses the stall rather than after the budget is spent (#1082).
    ///
    /// `run::adjudicate_negative_curvature` steps along the most negative
    /// eigenvector, both signs, down to where the predicted decrease reaches the
    /// criterion's resolution, with the certificate's inputs at the incumbent. ARC
    /// stops only when the claimed curvature is contradicted, or unresolvable at
    /// every allowed step (#3036), and `|Pg|` is inside
    /// [`CostStallGuard::stationarity_band`]. Otherwise the escape stands, and the
    /// objective is re-evaluated at `x` so ARC's next trial starts from its state.
    fn adjudicate_strict_saddle_refusal(
        &mut self,
        x: &Array1<f64>,
    ) -> Option<ObjectiveEvalError> {
        let tau_stat = self.curvature_stationary_resolution?;
        let bounds = self.cost_stall_bounds.clone()?;
        let guard = self.cost_stall.as_mut()?;
        // The resolution at the incumbent's own value (#3286).
        let objective_resolution =
            super::decrement_bands::outer_resolution(tau_stat, guard.best_resolution());
        if !guard.take_strict_saddle_refusal()
            || !(guard.best_grad_norm() <= guard.stationarity_band())
            || !guard.best_value().is_finite()
        {
            return None;
        }
        let rho = guard.best_rho().cloned()?;
        let curvature = guard.best_curvature().cloned()?;
        let value = guard.best_value();
        let grad_norm = guard.best_grad_norm();
        let grad_threshold = guard.stationarity_band();
        let iterations = guard.accepted_iters();
        let railed: Vec<usize> = curvature.railed.iter().map(|railed| railed.index).collect();
        let curvature_note = curvature.render(guard.claim_config().native_coordinate_order.as_deref());
        let invariance = self.obj.criterion_invariant_directions(&rho);
        let context = "ARC strict-saddle stall refusal";
        match super::run::adjudicate_negative_curvature(
            &mut *self.obj,
            &rho,
            &curvature.gradient,
            &curvature.hessian,
            &railed,
            invariance.as_ref(),
            value,
            objective_resolution,
            &bounds,
            context,
        ) {
            super::run::SaddleAdjudication::Contradicted {
                probed,
                smallest_step,
                ..
            } => {
                log::debug!(
                    "[OUTER] ARC stopping at the strict-saddle incumbent its own certificate \
                     accepts: the criterion CONTRADICTS the reported negative curvature \
                     ({curvature_note}; {probed} trial(s) down to step {smallest_step:.3e} lowered \
                     the objective nowhere against resolution {objective_resolution:.3e}), and \
                     |Pg|={grad_norm:.3e} is inside the certificate's band {grad_threshold:.3e} after \
                     {iterations} accepted outer iteration(s) (value={value:.6e}; #1082, #2612).",
                );
                self.stop_at_accepted_strict_saddle(rho, value, grad_norm, iterations)
            }
            super::run::SaddleAdjudication::Unresolvable {
                lambda_min,
                predicted_at_largest,
                ..
            } => {
                log::debug!(
                    "[OUTER] ARC stopping at the strict-saddle incumbent its own certificate \
                     accepts: the reported negative curvature is UNRESOLVABLE by the criterion \
                     ({curvature_note}; lambda_min={lambda_min:.6e} predicts at most \
                     {predicted_at_largest:.3e} at the largest step, against resolution \
                     {objective_resolution:.3e}), and |Pg|={grad_norm:.3e} is inside the \
                     certificate's band {grad_threshold:.3e} after {iterations} accepted outer \
                     iteration(s) (value={value:.6e}; #1082, #3036).",
                );
                self.stop_at_accepted_strict_saddle(rho, value, grad_norm, iterations)
            }
            other => {
                if let super::run::SaddleAdjudication::Declined(reason) = &other {
                    log::debug!(
                        "[OUTER] {context}: adjudication declined -- {reason}; the escape stands."
                    );
                }
                if let Err(err) = self.obj.eval_cost(x) {
                    log::debug!(
                        "[OUTER] {context}: failed to restore the objective to the ARC iterate \
                         after adjudicating the incumbent: {err}"
                    );
                }
                None
            }
        }
    }

    /// Stop ARC at a strict-saddle incumbent whose curvature verdict the
    /// criterion withdrew, contradicted (#2612) or unresolvable (#3036): publish
    /// the incumbent as a converged cost-stall exit and hand `opt` the sentinel.
    fn stop_at_accepted_strict_saddle(
        &mut self,
        rho: Array1<f64>,
        value: f64,
        grad_norm: f64,
        iterations: usize,
    ) -> Option<ObjectiveEvalError> {
        let guard = self.cost_stall.as_mut()?;
        if let Ok(mut slot) = guard.exit.lock() {
            *slot = Some(CostStallExit {
                rho,
                value,
                grad_norm,
                iterations,
                claim: StationarityClaim::ArcCertificate,
                // No stall's evidence is reported: the rung that
                // stopped this run is the certificate's band.
                probe_scale: None,
                rank_boundary: None,
                wall_refusals: guard.wall_refusals(),
            });
        }
        Some(ObjectiveEvalError::fatal(
            ARC_CURVATURE_STATIONARY_SENTINEL.to_string(),
        ))
    }

    /// Fold one ARC trial the objective refused, or whose cost is not finite, into
    /// the cost-stall guard with the decrease its step's cubic model predicted. One
    /// whose model promised no more than the incumbent's resolution could not have
    /// shown progress, so the run halts at the incumbent (#1237, #3018). One whose
    /// model promised more is ARC still raising σ, and its σ ceiling ends that run.
    fn observe_cost_stall_infeasible(
        &mut self,
        x: &Array1<f64>,
        predicted_decrease: f64,
    ) -> Option<ObjectiveEvalError> {
        let guard = self.cost_stall.as_mut()?;
        let verdict = guard.observe_infeasible(x, predicted_decrease);
        guard.log_stall("a refused ARC trial", &verdict);
        if matches!(verdict, StallVerdict::Continue | StallVerdict::Escape { .. }) {
            return None;
        }
        guard.revoke_published_convergence();
        Some(ObjectiveEvalError::fatal(
            ARC_INFEASIBLE_STALL_SENTINEL.to_string(),
        ))
    }
}

impl SecondOrderObjective for OuterSecondOrderBridge<'_> {
    fn eval_hessian(&mut self, x: &Array1<f64>) -> Result<SecondOrderSample, ObjectiveEvalError> {
        self.layout.validate_point_len(x, "outer eval failed")?;
        if let Some(stop) = self.settle_pending_trial() {
            return Err(stop);
        }
        let stage_start = std::time::Instant::now();
        log::debug!(
            "[STAGE] outer eval start order=ValueGradientHessian dim={}",
            x.len()
        );
        // The evidence is taken before the error is surfaced, so a failed evaluation
        // leaves the capture disarmed. A refused trial and a non-finite cost are held
        // alike until `opt` reports the decrease the step's model predicted (#2735,
        // #3018).
        let (evaluated, evidence) = evaluate_with_certificate_evidence(
            self.decrement_verdict_config.is_some() || self.cost_stall.is_some(),
            || self.obj.eval_with_order(x, OuterEvalOrder::ValueGradientHessian),
        );
        // `opt` keeps no reason for a refused trial, so it is written here (#3430).
        let log_refusal = |err: &ObjectiveEvalError| {
            log::debug!(
                "[STAGE] outer eval end order=ValueGradientHessian elapsed={:.3}s outcome={} theta={} reason={}",
                stage_start.elapsed().as_secs_f64(),
                if err.is_recoverable() { "recoverable" } else { "fatal" },
                format_outer_theta(x),
                err,
            );
        };
        let eval = match evaluated {
            Ok(eval) => eval,
            Err(err) => {
                let err = into_trial_error("outer eval failed", err);
                log_refusal(&err);
                if err.is_recoverable() && self.cost_stall.is_some() {
                    self.accepted_trials.stage_refusal(x.clone());
                }
                return Err(err);
            }
        };
        if !eval.cost.is_finite() && self.cost_stall.is_some() {
            self.accepted_trials.stage_refusal(x.clone());
        }
        let eval = finite_outer_eval_or_error("outer eval failed", self.layout, eval)
            .inspect_err(|err| log_refusal(err))?;
        self.eval_count += 1;
        let g_norm = eval.gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
        self.last_value_grad_rho = Some(x.clone());
        log::debug!(
            "[STAGE] outer eval end order=ValueGradientHessian elapsed={:.3}s cost={:.6e} |g|={:.3e}",
            stage_start.elapsed().as_secs_f64(),
            eval.cost,
            g_norm,
        );
        log::debug!(
            "[OUTER] eval#{n} (hess) cost={cost:.6e} |g|={gnorm:.3e} rho=[{rho}]",
            n = self.eval_count,
            cost = eval.cost,
            gnorm = g_norm,
            rho = x
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join(","),
        );
        let hessian = build_bridge_hessian_for_source(
            self.hessian_source,
            eval.hessian,
        )?;
        // The rail-relaxed box (#2412): a bound approached only in the limit never
        // passes the strict-activity test. Coordinates that push inward stay free, so
        // this free set contains the certificate's and the verdict is no more
        // permissive.
        let rail_bounds = self.cost_stall_bounds.as_ref().map(rail_relaxed_bounds);
        // Definiteness is judged at the criterion's curvature resolution (#1082), as
        // the terminal adjudication judges it.
        let curvature_resolution = self
            .curvature_stationary_resolution
            .map_or(0.0, |tau_stat| {
                // At this trial's own value (#3286).
                let band = match self.cost_stall.as_ref() {
                    Some(guard) => super::decrement_bands::outer_value_band(
                        guard.claim_config(),
                        eval.cost,
                        Some(&evidence),
                    ),
                    None => super::decrement_bands::value_representation_band(eval.cost),
                };
                super::run::criterion_curvature_resolution(
                    super::decrement_bands::outer_resolution(tau_stat, band),
                )
            });
        let hessian_psd = hessian.as_ref().and_then(|dense| {
            reduced_hessian_psd_at_point(
                x,
                &eval.gradient,
                dense,
                rail_bounds.as_ref().map(|(lower, upper)| (lower, upper)),
                curvature_resolution,
            )
        });
        // Hold this trial until ARC's ratio test decides it (#3017). ARC must
        // receive this exact sample so its projected-gradient + reduced-Hessian
        // gate can either certify a mode or exploit negative curvature (#979);
        // the guard sees it on the next evaluation, as an iterate only if it
        // was accepted.
        if let Some(guard) = self.cost_stall.as_ref() {
            let curvature = match (hessian_psd, hessian.as_ref()) {
                (Some(false), Some(dense)) => incumbent_curvature(
                    x,
                    &eval.gradient,
                    dense,
                    rail_bounds.as_ref().map(|(lower, upper)| (lower, upper)),
                    curvature_resolution,
                ),
                _ => None,
            };
            let resolution = guard.value_resolution(eval.cost, &evidence);
            self.accepted_trials.stage(PendingSecondOrderTrial {
                rho: x.clone(),
                cost: eval.cost,
                resolution,
                gradient: eval.gradient.clone(),
                hessian: hessian.clone(),
                hessian_psd,
                curvature,
                inner_converged: inner_solve_converged(self.inner_progress.as_ref()),
                evidence: self.decrement_verdict_config.is_some().then_some(evidence),
            });
        }
        Ok(SecondOrderSample {
            value: eval.cost,
            gradient: eval.gradient,
            hessian,
            decrement_bands: None,
        })
    }
}

/// Reports what `opt` decided about each step to the bridges: accepted steps to
/// the inner-progress channel and the ledger, refused trials to the ledger, and
/// both kinds of step to the census.
pub(crate) struct OuterAcceptObserver {
    /// Inner-PIRLS progress channel. `None` on routes that carry no inner
    /// progress feedback; the observer is still installed
    /// for [`Self::accepted_steps`] and [`Self::census`].
    pub(crate) feedback: Option<InnerProgressFeedback>,
    /// Trajectory census (#2735), read by the runner after the solver returns.
    /// `None` on routes whose summary does not report one.
    pub(crate) census: Option<Arc<OuterStepCensus>>,
    /// Accepted-outer-step ledger shared with the route's bridge, which drains
    /// it to decide which of its own evaluations were accepted iterates
    /// (#2613, #3017). Every route that installs the observer drains one (#3018).
    pub(crate) accepted_steps: Arc<AcceptedStepLedger>,
}

/// What a trust-region trajectory did, counted as `opt` reported it (#2735). A walk
/// that ends on its iteration budget is either a crawl (every step accepted, the
/// radius never grown) or a thrash (steps rejected, the radius collapsing), and its
/// final value and gradient cannot say which.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OuterStepCensusData {
    /// Steps `opt` accepted.
    pub(crate) accepted: usize,
    /// Steps `opt` rejected. A run with rejections shrank its radius.
    pub(crate) rejected: usize,
    /// Accepted steps that sat on the trust boundary (`‖s‖ ≥ 0.99·Δ`), which is
    /// `opt`'s own test for whether the radius — not the curvature — chose the
    /// step length. A walk whose accepted steps are all boundary-limited is
    /// being paced by its region.
    pub(crate) accepted_on_boundary: usize,
    /// Smallest and largest radius any step was taken under.
    pub(crate) radius_min: f64,
    pub(crate) radius_max: f64,
    /// Summed `f_k − f_trial` over accepted steps: what the whole walk bought.
    pub(crate) total_decrease: f64,
}

impl Default for OuterStepCensusData {
    fn default() -> Self {
        Self {
            accepted: 0,
            rejected: 0,
            accepted_on_boundary: 0,
            radius_min: f64::INFINITY,
            radius_max: 0.0,
            total_decrease: 0.0,
        }
    }
}

/// Shared cell the observer writes and the seed-loop runner reads once the
/// solver has returned. See [`OuterStepCensusData`].
#[derive(Debug, Default)]
pub(crate) struct OuterStepCensus {
    data: Mutex<OuterStepCensusData>,
}

impl OuterStepCensus {
    pub(crate) fn observe(&self, info: &StepInfo, accepted: bool) {
        let Ok(mut data) = self.data.lock() else {
            return;
        };
        if accepted {
            data.accepted += 1;
            if info.actual_decrease.is_finite() {
                data.total_decrease += info.actual_decrease;
            }
        } else {
            data.rejected += 1;
        }
        if let Some(radius) = info.trust_radius.filter(|r| r.is_finite()) {
            data.radius_min = data.radius_min.min(radius);
            data.radius_max = data.radius_max.max(radius);
            // `opt`'s own boundary test, reproduced rather than approximated:
            // the same `0.99` it uses to decide whether to grow the region.
            if accepted && info.step_norm >= 0.99 * radius {
                data.accepted_on_boundary += 1;
            }
        }
    }

    /// Every step `opt` completed, accepted or rejected: the run's iteration
    /// count. A cost-stall exit publishes only its accepted iterates.
    pub(crate) fn steps_taken(&self) -> usize {
        self.data.lock().map_or(0, |data| data.accepted + data.rejected)
    }

    /// One line for the run summary, or `None` when nothing was observed (no
    /// step was ever taken, or no observer was installed).
    pub(crate) fn describe(&self) -> Option<String> {
        let data = self.data.lock().ok()?;
        if data.accepted == 0 && data.rejected == 0 {
            return None;
        }
        Some(format!(
            "steps accepted={} rejected={} boundary_limited={}/{} radius=[{:.3e}, {:.3e}] \
             total_decrease={:.6e}",
            data.accepted,
            data.rejected,
            data.accepted_on_boundary,
            data.accepted,
            data.radius_min,
            data.radius_max,
            data.total_decrease,
        ))
    }
}

impl OptimizerObserver for OuterAcceptObserver {
    fn on_step_accepted(&mut self, info: &StepInfo) {
        log::trace!(
            "outer step accepted iter={} step_norm={:.3e} predicted_decrease={:.3e} actual_decrease={:.3e}",
            info.iter,
            info.step_norm,
            info.predicted_decrease,
            info.actual_decrease,
        );
        if let Some(feedback) = self.feedback.as_ref() {
            feedback.accepted_iter.fetch_add(1, Ordering::Relaxed);
        }
        self.accepted_steps.push(AcceptedOuterStep {
            iter: info.iter,
            step_norm: info.step_norm,
            actual_decrease: info.actual_decrease,
            predicted_decrease: info.predicted_decrease,
        });
        if let Some(census) = self.census.as_ref() {
            census.observe(info, true);
        }
    }

    fn on_step_rejected(&mut self, info: &StepInfo) {
        log::trace!(
            "outer step rejected iter={} step_norm={:.3e} predicted_decrease={:.3e} actual_decrease={:.3e}",
            info.iter,
            info.step_norm,
            info.predicted_decrease,
            info.actual_decrease,
        );
        if let Some(census) = self.census.as_ref() {
            census.observe(info, false);
        }
    }

    fn on_trial_refused(&mut self, info: &StepInfo) {
        log::trace!(
            "outer trial refused iter={} step_norm={:.3e} predicted_decrease={:.3e}",
            info.iter,
            info.step_norm,
            info.predicted_decrease,
        );
        self.accepted_steps.push_refused(info.predicted_decrease);
    }
}

/// One accepted outer step as `opt` reports it through
/// [`opt::OptimizerObserver::on_step_accepted`].
///
/// `StepInfo` carries no point, cost or gradient — only the two scalars below
/// plus the iteration index — so the bridge identifies WHICH of its own
/// evaluations was accepted by reconciling them against its incumbent. See
/// [`OuterFirstOrderBridge::drain_accepted_steps`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct AcceptedOuterStep {
    pub(crate) iter: usize,
    /// `‖x_next − x_k‖`.
    pub(crate) step_norm: f64,
    /// `f_k − f_next`.
    pub(crate) actual_decrease: f64,
    /// The decrease the step's own model predicted (`opt::StepInfo::predicted_decrease`):
    /// the cubic or quadratic model's for ARC and the trust region, the linear
    /// model's `−g_kᵀs_k` for BFGS. The stall rule asks whether it was
    /// resolvable (#3018).
    pub(crate) predicted_decrease: f64,
}

/// Accepted-outer-step channel from [`OuterAcceptObserver`] to
/// [`OuterFirstOrderBridge`] (#2613).
///
/// The observer and the objective are two separate values, both moved into
/// `opt::Bfgs`, so the only way for the accept signal to reach the objective's
/// cost-stall guard is a shared cell. Entries are pushed by the observer as
/// `opt` accepts steps and drained by the bridge on its next evaluation — the
/// accept fires *after* the line search that produced it, so the bridge cannot
/// consume it any earlier.
#[derive(Debug, Default)]
pub(crate) struct AcceptedStepLedger {
    steps: Mutex<Vec<AcceptedOuterStep>>,
    /// The model decrease of each trial the objective refused, as `opt` reported
    /// it through [`opt::OptimizerObserver::on_trial_refused`] (#3018).
    refused: Mutex<Vec<f64>>,
}

impl AcceptedStepLedger {
    pub(crate) fn push(&self, step: AcceptedOuterStep) {
        if let Ok(mut steps) = self.steps.lock() {
            steps.push(step);
        }
    }

    /// Take everything queued so far, oldest first.
    pub(crate) fn drain(&self) -> Vec<AcceptedOuterStep> {
        match self.steps.lock() {
            Ok(mut steps) => std::mem::take(&mut *steps),
            Err(_) => Vec::new(),
        }
    }

    pub(crate) fn push_refused(&self, predicted_decrease: f64) {
        if let Ok(mut refused) = self.refused.lock() {
            refused.push(predicted_decrease);
        }
    }

    /// Take every refused trial's model decrease queued so far, oldest first.
    pub(crate) fn drain_refused(&self) -> Vec<f64> {
        match self.refused.lock() {
            Ok(mut refused) => std::mem::take(&mut *refused),
            Err(_) => Vec::new(),
        }
    }
}

/// One first-order outer evaluation the bridge has made and that `opt` has not
/// yet classified as accepted or rejected (#2613).
///
/// Everything the cost-stall guard needs is captured HERE, at evaluation time,
/// rather than re-derived when the accept arrives: `projected_grad_norm` needs
/// the rail-relaxed box, `inner_converged` is a snapshot of the inner-progress
/// feedback that is only valid immediately after this ρ's solve, and
/// `resolution` is charged from what this evaluation published (#3018).
#[derive(Debug, Clone)]
pub(crate) struct PendingOuterEval {
    pub(crate) rho: Array1<f64>,
    pub(crate) cost: f64,
    /// A bound on `cost`'s evaluation error ([`CostStallGuard::value_resolution`]).
    pub(crate) resolution: f64,
    /// The criterion's gradient at `rho`, kept so the linear model at this point
    /// can price a refused trial's step should it become the incumbent (#3018).
    pub(crate) gradient: Array1<f64>,
    pub(crate) projected_grad_norm: f64,
    pub(crate) inner_converged: bool,
}

/// The last iterate the first-order bridge knows was accepted, with the gradient
/// evaluated there (#3018).
///
/// A trial the objective refuses has no value, so whether it stalls is decided by
/// its step's model decrease alone ([`CostStallGuard::observe_infeasible`]). For a
/// line search that model is the linear one at the incumbent, the same model an
/// accepted step's `−g_kᵀs_k` is taken against.
#[derive(Debug, Clone)]
pub(crate) struct OuterIncumbent {
    pub(crate) rho: Array1<f64>,
    pub(crate) cost: f64,
    pub(crate) gradient: Array1<f64>,
}

impl OuterIncumbent {
    pub(crate) fn at(sample: &PendingOuterEval) -> Self {
        Self {
            rho: sample.rho.clone(),
            cost: sample.cost,
            gradient: sample.gradient.clone(),
        }
    }

    /// The linear model's decrease from the incumbent to `x`, `−gᵀ(x − ρ)`.
    /// `NaN` when `x` or the gradient does not share the incumbent's dimension,
    /// so a mismatched point decides nothing.
    pub(crate) fn linear_model_decrease(&self, x: &Array1<f64>) -> f64 {
        if x.len() != self.rho.len() || self.gradient.len() != self.rho.len() {
            return f64::NAN;
        }
        -self
            .gradient
            .iter()
            .zip(x.iter().zip(self.rho.iter()))
            .map(|(g, (trial, incumbent))| g * (trial - incumbent))
            .sum::<f64>()
    }
}

/// Run one objective evaluation with the certificate capture armed when
/// `armed`, and take what it published (#3018): the resolution of the value the
/// evaluation computed is charged from it. The capture is taken on every path,
/// so no evaluation leaves it armed for the next; unarmed, nothing is recorded
/// and the evidence is empty.
pub(crate) fn evaluate_with_certificate_evidence<T>(
    armed: bool,
    evaluate: impl FnOnce() -> T,
) -> (T, crate::estimate::outer_eval_capture::CertificateEvidence) {
    if !armed {
        return (evaluate(), Default::default());
    }
    crate::estimate::outer_eval_capture::begin_certificate_parts_capture();
    let result = evaluate();
    (
        result,
        crate::estimate::outer_eval_capture::take_certificate_evidence(),
    )
}

/// The one evaluated trial a trust-region-type solver has not yet accepted or
/// rejected, held until `opt` says which it was (#3017).
///
/// `opt::Arc` and `opt::MatrixFreeTrustRegion` evaluate the objective at every
/// trial `x_k + s`, and only then run the ratio test. Each iteration evaluates at
/// most one finite trial, and the observer reports the decision before the next
/// evaluation, so the pending trial is the one that decision is about. A rejected
/// trial left `x_k` unchanged, so it is no iterate.
pub(crate) struct AcceptedTrialGate<S> {
    ledger: Arc<AcceptedStepLedger>,
    pending: Option<PendingTrial<S>>,
}

/// The trial a gate holds: one the objective evaluated, or the point of one it
/// refused (#3018).
enum PendingTrial<S> {
    Evaluated(S),
    Refused(Array1<f64>),
}

/// What `opt` decided about the gate's pending trial.
pub(crate) enum TrialDecision<S> {
    /// The trial became the next iterate, by a step whose model predicted the
    /// decrease carried beside it (#3018).
    Accepted(S, f64),
    /// The ratio test rejected it; the iterate did not move.
    Rejected(S),
    /// The objective refused the trial at this point, proposed by a step whose
    /// model predicted the decrease carried beside it, as `opt` reported it
    /// ([`opt::OptimizerObserver::on_trial_refused`]); `NaN` when `opt` reported
    /// none (#3018).
    Refused(Array1<f64>, f64),
}

impl<S> AcceptedTrialGate<S> {
    pub(crate) fn new(ledger: Arc<AcceptedStepLedger>) -> Self {
        Self {
            ledger,
            pending: None,
        }
    }

    /// Hold `sample`, the trial just evaluated, until `opt` decides on it.
    /// The previous pending trial must already have been [`Self::decide`]d.
    pub(crate) fn stage(&mut self, sample: S) {
        self.pending = Some(PendingTrial::Evaluated(sample));
    }

    /// Hold the point of a trial the objective just refused, until `opt` reports
    /// the decrease its step's model predicted (#3018).
    pub(crate) fn stage_refusal(&mut self, point: Array1<f64>) {
        self.pending = Some(PendingTrial::Refused(point));
    }

    /// Consume `opt`'s decision on the pending trial. Called at the top of the
    /// next evaluation, the first point the bridge can act after the observer
    /// has run. `None` when nothing is pending (no trial was evaluated since the
    /// last decision). An accepted or refused trial carries the decrease its
    /// step's model predicted, which the stall rule needs (#3018).
    pub(crate) fn decide(&mut self) -> Option<TrialDecision<S>> {
        let accepted = self.ledger.drain().pop();
        let refused = self.ledger.drain_refused().pop();
        Some(match self.pending.take()? {
            PendingTrial::Evaluated(trial) => match accepted {
                Some(step) => TrialDecision::Accepted(trial, step.predicted_decrease),
                None => TrialDecision::Rejected(trial),
            },
            PendingTrial::Refused(point) => {
                TrialDecision::Refused(point, refused.unwrap_or(f64::NAN))
            }
        })
    }
}

/// One finite dense-ARC trial as the cost-stall guard needs it, captured at
/// evaluation time (#3017). `inner_converged` is the inner-progress snapshot,
/// valid only immediately after this ρ's solve, and `curvature` is the
/// reduced-Hessian description the guard attaches to the incumbent should this
/// trial become it.
pub(crate) struct PendingSecondOrderTrial {
    pub(crate) rho: Array1<f64>,
    pub(crate) cost: f64,
    /// A bound on `cost`'s evaluation error, charged from what the evaluation
    /// published (#3018).
    pub(crate) resolution: f64,
    pub(crate) gradient: Array1<f64>,
    pub(crate) hessian: Option<Array2<f64>>,
    pub(crate) hessian_psd: Option<bool>,
    pub(crate) curvature: Option<IncumbentCurvature>,
    pub(crate) inner_converged: bool,
    /// The certificate evidence this trial's evaluation published, when the
    /// route takes the Newton-decrement verdict (#2954).
    pub(crate) evidence: Option<crate::estimate::outer_eval_capture::CertificateEvidence>,
}

/// A trial the first-order bridge refused because its criterion keeps a different rank
/// than the run's start (#2765): the point, its criterion value, the rank it kept, and what
/// its inner mode said about the run's branch (gam#3173).
#[derive(Debug, Clone)]
pub(crate) struct StratumProbe {
    pub(crate) rho: Array1<f64>,
    pub(crate) cost: f64,
    pub(crate) rank: CriterionRank,
    /// How far the mode the incumbent's own start reached at THIS trial's θ sat above the mode
    /// the trial published ([`OuterObjective::incumbent_mode_excess`]). `None` when the
    /// incumbent's start won there, or when the objective publishes no inner mode.
    pub(crate) incumbent_mode_excess: Option<f64>,
}

/// Whether a refused trial replaces the one the run is holding as its restart candidate
/// (gam#3173).
///
/// The run restarts at ONE of the trials it refused for leaving its stratum, so the choice
/// between them has to be a comparison that is well posed. Two refused trials on two different
/// kept ranks price two different criteria, and that is #2939's own rule — yet a comparison of
/// their criterion values is what chose between them. The inner mode answers it instead: at a
/// trial's own θ, the published mode's penalized objective `f` sat below the one the incumbent's
/// branch reached there, and `f` carries no pseudo-log-determinant, so it is the same quantity
/// whatever rank either trial kept. A trial with that evidence is demonstrably on a branch the
/// run's is not, so it outranks a trial with none, and between two that carry it the larger
/// excess wins. Where neither carries any — an objective that publishes no inner mode names
/// none — the criterion value is the only thing on offer and decides as it did before.
fn better_stratum_probe(
    offered_excess: Option<f64>,
    offered_cost: f64,
    held: &StratumProbe,
) -> bool {
    match (offered_excess, held.incumbent_mode_excess) {
        (Some(offered), Some(held_excess)) => offered > held_excess,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => offered_cost < held.cost,
    }
}

/// Cap on [`OuterFirstOrderBridge::pending_first_order`]. One BFGS iteration
/// spends at most a bracketing phase plus a 15-attempt zoom plus a
/// backtracking fallback plus a coordinate rescue; 256 is far above that and
/// bounds the memory a pathological direction can pin.
pub(crate) const PENDING_FIRST_ORDER_CAPACITY: usize = 256;

/// Relative slack when matching a pending evaluation's cost against the cost
/// reconstructed from `StepInfo.actual_decrease`.
///
/// `actual_decrease = f_k − f_next` is one subtraction of two f64s, and the
/// bridge reconstructs `f_next = incumbent − actual_decrease` with one more.
/// Each rounds at most a half-ulp of the larger operand, so eight ulps is a
/// generous two-sided envelope that still cannot collide two genuinely
/// different iterates: consecutive line-search trials on a criterion flat
/// enough to sit inside eight ulps of each other are the same point for every
/// purpose the guard has.
pub(crate) const ACCEPTED_STEP_COST_MATCH_ULPS: f64 = 8.0;

/// Bridge that exposes gam's outer objective as an
/// `opt::OperatorObjective`. Used on the matrix-free trust-region
/// route; the dense-Hessian / first-order routes still use
/// `OuterSecondOrderBridge` / `OuterFirstOrderBridge`.
pub(crate) struct OuterOperatorBridge<'a> {
    pub(crate) obj: &'a mut dyn OuterObjective,
    pub(crate) layout: OuterThetaLayout,
    /// Inner-PIRLS progress channel, mirroring the BFGS / ARC bridges.
    pub(crate) inner_progress: Option<InnerProgressFeedback>,
    /// Counts gradient/Hessian evaluations for progress logs.
    pub(crate) eval_count: usize,
    /// Most recent derivative-evaluation point, used to log value-probe
    /// displacement in line-search STAGE traces.
    pub(crate) last_value_grad_rho: Option<Array1<f64>>,
    /// The progress certificate that ends a stalled search on this route
    /// (#2817). opt's matrix-free trust region has no stall stop of its own,
    /// so without it a boundary-limited crawl buying sub-resolution descent
    /// ended only when its iteration count ran out.
    pub(crate) cost_stall: Option<CostStallGuard>,
    /// The box the guard's projected residual is measured against.
    pub(crate) cost_stall_bounds: Option<(Array1<f64>, Array1<f64>)>,
    /// Where an unprogressing stop publishes its incumbent. opt reports an
    /// objective failure without its message, so this slot, written only when
    /// the guard stops the run, is how the runner tells that stop from a
    /// genuine evaluation failure.
    pub(crate) unprogressing_stop: Arc<Mutex<Option<CostStallExit>>>,
    /// The last evaluated trial, held until the trust region's ratio test
    /// decides it, and the ledger the run's [`OuterAcceptObserver`] reports
    /// that decision through (#3017).
    pub(crate) accepted_trials: AcceptedTrialGate<PendingOuterEval>,
}

impl OuterOperatorBridge<'_> {
    /// Act on the trust region's decision about the pending trial (#3017):
    /// fold an accepted one as the new iterate, record a rejected one as a
    /// trial that did not move it, and judge a refused one by its step's model
    /// decrease (#3018). See [`OuterSecondOrderBridge::settle_pending_trial`].
    pub(crate) fn settle_pending_trial(&mut self) -> Option<ObjectiveEvalError> {
        match self.accepted_trials.decide()? {
            TrialDecision::Accepted(trial, predicted_decrease) => {
                self.observe_unprogressing_stall(&trial, predicted_decrease)
            }
            TrialDecision::Rejected(trial) => {
                self.cost_stall
                    .as_mut()?
                    .observe_rejected_trial(&trial.rho);
                None
            }
            TrialDecision::Refused(point, predicted_decrease) => {
                let verdict = self
                    .cost_stall
                    .as_mut()?
                    .observe_infeasible(&point, predicted_decrease);
                self.act_on_stall(verdict)
            }
        }
    }

    /// Fold one accepted iterate, reached by a step whose quadratic model
    /// predicted `predicted_decrease` (#3018), into the stall guard. This route holds
    /// only a Hessian operator, so there is no second-order test to run here.
    fn observe_unprogressing_stall(
        &mut self,
        trial: &PendingOuterEval,
        predicted_decrease: f64,
    ) -> Option<ObjectiveEvalError> {
        let guard = self.cost_stall.as_mut()?;
        let sample = StallSample {
            point: &trial.rho,
            value: trial.cost,
            resolution: trial.resolution,
            grad_norm: trial.projected_grad_norm,
            trusted: trial.inner_converged,
            curvature_psd: None,
        };
        let verdict = guard.observe(sample, predicted_decrease);
        self.act_on_stall(verdict)
    }

    /// Act on the guard's verdict on an accepted iterate or a refused trial:
    /// continue, or stop at the incumbent when the stall has bought nothing
    /// since the previous one (#2817).
    fn act_on_stall(&mut self, verdict: StallVerdict) -> Option<ObjectiveEvalError> {
        let guard = self.cost_stall.as_mut()?;
        guard.log_stall("a matrix-free trial", &verdict);
        match verdict {
            StallVerdict::Continue => return None,
            StallVerdict::Escape { .. } => {
                if let Some(feedback) = self.inner_progress.as_ref() {
                    feedback.force_cold.store(true, Ordering::Relaxed);
                }
            }
            StallVerdict::Converged | StallVerdict::Floor { .. } => {
                guard.revoke_published_convergence();
            }
        }
        let stop = guard.unprogressing_stop()?;
        if let Ok(mut slot) = self.unprogressing_stop.lock() {
            *slot = Some(stop);
        }
        Some(ObjectiveEvalError::fatal(
            ARC_UNPROGRESSING_STALL_SENTINEL.to_string(),
        ))
    }
}

impl ZerothOrderObjective for OuterOperatorBridge<'_> {
    fn eval_cost(&mut self, x: &Array1<f64>) -> Result<f64, ObjectiveEvalError> {
        self.layout
            .validate_point_len(x, "outer eval_cost failed")?;
        let trial_rho_distance = trial_rho_distance(self.last_value_grad_rho.as_ref(), x);
        let stage_start = std::time::Instant::now();
        log::debug!(
            "[STAGE] outer eval start order=Value dim={} trial_rho_distance={:.3e} (operator bridge)",
            x.len(),
            trial_rho_distance
        );
        let eval = self
            .obj
            .eval_with_order(x, OuterEvalOrder::Value)
            .map_err(|err| into_trial_error("outer eval_cost failed", err))?;
        let cost = finite_cost_or_error("outer eval_cost failed", eval.cost)?;
        log::debug!(
            "[STAGE] outer eval end order=Value elapsed={:.3}s cost={:.6e} trial_rho_distance={:.3e} (operator bridge)",
            stage_start.elapsed().as_secs_f64(),
            cost,
            trial_rho_distance
        );
        Ok(cost)
    }
}

impl FirstOrderObjective for OuterOperatorBridge<'_> {
    fn eval_grad(&mut self, x: &Array1<f64>) -> Result<FirstOrderSample, ObjectiveEvalError> {
        self.layout.validate_point_len(x, "outer eval failed")?;
        let eval = self
            .obj
            .eval_with_order(x, OuterEvalOrder::ValueAndGradient)
            .map_err(|err| into_trial_error("outer eval failed", err))?;
        let eval = finite_outer_first_order_eval_or_error("outer eval failed", self.layout, eval)?;
        self.last_value_grad_rho = Some(x.clone());
        Ok(FirstOrderSample {
            value: eval.cost,
            gradient: eval.gradient,
        })
    }
}

impl OperatorObjective for OuterOperatorBridge<'_> {
    fn eval_value_grad_op(
        &mut self,
        x: &Array1<f64>,
    ) -> Result<OperatorSample, ObjectiveEvalError> {
        self.layout.validate_point_len(x, "outer eval failed")?;
        if let Some(stop) = self.settle_pending_trial() {
            return Err(stop);
        }
        let stage_start = std::time::Instant::now();
        log::debug!(
            "[STAGE] outer eval start order=ValueGradientHessian dim={} (operator bridge)",
            x.len(),
        );
        let (evaluated, evidence) = evaluate_with_certificate_evidence(
            self.cost_stall.is_some(),
            || self.obj.eval_with_order(x, OuterEvalOrder::ValueGradientHessian),
        );
        let eval = match evaluated
            .map_err(|err| into_trial_error("outer eval failed", err))
            .and_then(|eval| finite_outer_eval_or_error("outer eval failed", self.layout, eval))
        {
            Ok(eval) => eval,
            Err(err) => {
                // `opt` keeps no reason for a refused trial (#3430).
                log::debug!(
                    "[STAGE] outer eval end elapsed={:.3}s outcome={} (operator bridge) theta={} reason={}",
                    stage_start.elapsed().as_secs_f64(),
                    if err.is_recoverable() { "recoverable" } else { "fatal" },
                    format_outer_theta(x),
                    err,
                );
                // A refused trial is judged by its step's model decrease once
                // the trust region reports it, before the next evaluation
                // (#3018).
                if err.is_recoverable() && self.cost_stall.is_some() {
                    self.accepted_trials.stage_refusal(x.clone());
                }
                return Err(err);
            }
        };
        self.eval_count += 1;
        let g_norm = eval.gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
        self.last_value_grad_rho = Some(x.clone());
        // Hold this trial until the ratio test decides it (#3017).
        if let Some(guard) = self.cost_stall.as_ref() {
            let resolution = guard.value_resolution(eval.cost, &evidence);
            self.accepted_trials.stage(PendingOuterEval {
                rho: x.clone(),
                cost: eval.cost,
                resolution,
                gradient: eval.gradient.clone(),
                projected_grad_norm: rail_projected_gradient_norm(
                    x,
                    &eval.gradient,
                    self.cost_stall_bounds.as_ref(),
                ),
                inner_converged: inner_solve_converged(self.inner_progress.as_ref()),
            });
        }
        log::debug!(
            "[STAGE] outer eval end elapsed={:.3}s cost={:.6e} |g|={:.3e} (operator bridge)",
            stage_start.elapsed().as_secs_f64(),
            eval.cost,
            g_norm,
        );
        Ok(OperatorSample {
            value: eval.cost,
            gradient: eval.gradient,
            hessian: eval.hessian,
        })
    }
}

/// The gradient with the infeasible part removed on every axis pinned at a box
/// bound: opt's `kkt_projected_gradient`, which opt's own box-bounded solvers apply.
///
/// Minimization descends along `-g_i`. At a lower bound a positive `g_i` asks for a
/// step out of the box, so it is a KKT multiplier and is zeroed, and a negative one
/// is feasible descent and is kept; an upper bound mirrors this. A coordinate is
/// pinned only exactly at its bound.
pub(crate) fn project_gradient_vector(
    x: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: Option<&(Array1<f64>, Array1<f64>)>,
) -> Array1<f64> {
    match bounds {
        Some((lower, upper)) => opt::kkt_projected_gradient(x, gradient, lower, upper, 0.0),
        None => gradient.clone(),
    }
}

/// The KKT residual of a box-constrained minimization: the norm of
/// [`project_gradient_vector`].
pub(crate) fn projected_gradient_norm(
    x: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: Option<&(Array1<f64>, Array1<f64>)>,
) -> f64 {
    project_gradient_vector(x, gradient, bounds)
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
}

/// The search box relaxed inward by [`CERTIFICATE_RAIL_MARGIN`] — the box a
/// projected *stationarity residual* must be measured against.
///
/// A penalty creeping toward its infinite-smoothing face never reaches the bound
/// exactly, so an exact test reads it as interior and keeps its outward pull in the
/// residual. The rail detector and the terminal certificate flag it by margin, and
/// the search must measure the same residual or it runs on past points the
/// certificate accepts (#2299, #2412). Only the outward half is removed, so a
/// near-bound coordinate with feasible descent still counts.
pub(crate) fn rail_relaxed_bounds(
    bounds: &(Array1<f64>, Array1<f64>),
) -> (Array1<f64>, Array1<f64>) {
    let (lower, upper) = bounds;
    let margins: Vec<f64> = lower
        .iter()
        .zip(upper.iter())
        .map(|(lo, hi)| coordinate_rail_margin(*lo, *hi))
        .collect();
    (
        Array1::from_iter(lower.iter().zip(&margins).map(|(v, m)| v + m)),
        Array1::from_iter(upper.iter().zip(&margins).map(|(v, m)| v - m)),
    )
}

/// The inward rail margin for ONE coordinate — the single definition of "close
/// enough to a bound to count as railed", shared by [`rail_relaxed_bounds`] and
/// by the certificate's rail flag (`outer_coordinate_is_railed`). "Railed" is
/// therefore exactly `x <= lower + margin || x >= upper - margin`, and the two
/// layers cannot disagree about a coordinate.
///
/// The margin is capped at a quarter of the coordinate's own width. Without the
/// cap a box narrower than twice [`CERTIFICATE_RAIL_MARGIN`] has its two margin
/// bands cover the WHOLE interval, so every feasible point reads railed at both
/// ends — including the exact centre. That is not a conservative reading in
/// either consumer. The residual projector would zero the coordinate's pull
/// outright, and the certificate deletes railed rows and columns from its
/// reduced Hessian, so a fully-covered box leaves an empty interior sub-block
/// whose second-order condition passes vacuously: a silent false certification
/// on exactly the tightly-boxed coordinates that most need a real one.
///
/// Narrow boxes are the normal case for the non-ρ blocks a joint search carries
/// in the same θ vector. A constant-curvature term's raw-κ window is
/// `±F / R²` with `F = 1 − ε^{1/6}` (`constant_curvature_kappa_chart_fraction`), width
/// `2F/R²`, so any data whose farthest point sits at squared chart radius `R² ≥ 2`
/// — every standardised feature set — has a κ window at most `2 ×
/// CERTIFICATE_RAIL_MARGIN` wide, and an absolute margin would flag flat κ = 0
/// railed. κ = 0 is the *centre* of that window and the interior point the raw-κ
/// coordinate exists to keep reachable (#2462).
///
/// The cap keeps at least the middle half of every box interior, so the centre
/// is never railed and a relaxed interval can never invert. A fixed or
/// degenerate coordinate (`upper <= lower`, or a NaN width) gets no relaxation
/// and stays on the exact bound test.
pub(crate) fn coordinate_rail_margin(lower: f64, upper: f64) -> f64 {
    let quarter_width = (upper - lower) * 0.25;
    if quarter_width > 0.0 {
        CERTIFICATE_RAIL_MARGIN.min(quarter_width)
    } else {
        0.0
    }
}

/// Projected stationarity-residual norm measured against [`rail_relaxed_bounds`].
///
/// Every comparison of a projected residual against a stationarity bound must
/// go through here rather than projecting against the raw box, so the search
/// loop and the terminal certificate cannot disagree about whether a railed
/// coordinate contributes. Bound-free problems are unaffected.
pub(crate) fn rail_projected_gradient_norm(
    x: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: Option<&(Array1<f64>, Array1<f64>)>,
) -> f64 {
    match bounds {
        Some(bounds) => projected_gradient_norm(x, gradient, Some(&rail_relaxed_bounds(bounds))),
        None => projected_gradient_norm(x, gradient, None),
    }
}

/// Apply the same strict-complementarity critical-cone reduction used by the
/// optimizer, then adjudicate second-order stationarity with the final outer
/// certificate's PSD rule. This keeps the infeasible-stall guard from treating
/// an interior (or weak-bound) strict saddle as a terminal neighbourhood.
///
/// The definiteness test is taken at a MEASURED curvature resolution through `run::certificate_hessian_is_psd_at_resolution`
/// — the certificate's single owner of "resolvable curvature" (#2748) — rather
/// than at the arithmetic shift alone (#1082).
///
/// The search route passes `2·ε_f`, with `ε_f` the criterion's own resolution at the
/// evaluated value (`decrement_bands::outer_resolution`, #3286). Along an eigenvector
/// of `λ < 0` at a stationary point the claim predicts the decrease `½|λ|α²`, and
/// the largest step the negative-curvature adjudication takes is one e-fold of
/// `log λ` (`α = 1`), so a direction with `½|λ| ≤ ε_f` predicts nothing the
/// criterion can represent. `0.0` is the arithmetic shift alone.
pub(crate) fn reduced_hessian_psd_at_point(
    x: &Array1<f64>,
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    bounds: Option<(&Array1<f64>, &Array1<f64>)>,
    measured_resolution: f64,
) -> Option<bool> {
    let n = x.len();
    if gradient.len() != n || hessian.nrows() != n || hessian.ncols() != n {
        return None;
    }
    if bounds.is_some_and(|(lower, upper)| lower.len() != n || upper.len() != n) {
        return None;
    }
    let free = reduced_free_coordinates(x, gradient, bounds);
    if free.is_empty() {
        return Some(true);
    }
    let reduced = Array2::from_shape_fn((free.len(), free.len()), |(row, column)| {
        hessian[[free[row], free[column]]]
    });
    super::run::certificate_hessian_is_psd_at_resolution(&reduced, measured_resolution)
}

/// The coordinates [`reduced_hessian_psd_at_point`] judges: every coordinate except
/// fixed ones and those strictly active at a bound with an outward gradient.
fn reduced_free_coordinates(
    x: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: Option<(&Array1<f64>, &Array1<f64>)>,
) -> Vec<usize> {
    (0..x.len())
        .filter(|&index| {
            let Some((lower, upper)) = bounds else {
                return true;
            };
            let fixed = lower[index] == upper[index];
            let strict_lower = x[index] <= lower[index] + 1.0e-10 && gradient[index] > 0.0;
            let strict_upper = x[index] >= upper[index] - 1.0e-10 && gradient[index] < 0.0;
            !(fixed || strict_lower || strict_upper)
        })
        .collect()
}

/// One margin-railed coordinate of a strict-saddle incumbent.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RailedCurvature {
    index: usize,
    rho: f64,
    gradient: f64,
    curvature: f64,
}

/// The reduced-Hessian facts behind a strict-saddle verdict (#1082).
///
/// The guard judges definiteness on [`reduced_free_coordinates`]; the terminal
/// certificate judges the interior sub-block, with every margin-railed coordinate
/// removed. A refusal that keeps a search running at a point the certificate later
/// accepts shows up here as `free_min < −resolution` with `interior_min` at or
/// above it, and `railed` names the coordinates that make the difference.
#[derive(Clone, Debug)]
pub(crate) struct IncumbentCurvature {
    free_min: f64,
    interior_min: Option<f64>,
    resolution: f64,
    railed: Vec<RailedCurvature>,
    /// The synchronized gradient and Hessian the verdict was taken on, so a
    /// refusal can be adjudicated against the criterion (#1082).
    gradient: Array1<f64>,
    hessian: Array2<f64>,
}

impl IncumbentCurvature {
    /// One-line rendering naming each railed coordinate in the run's native order
    /// (`order` = `OuterConfig::native_coordinate_order`, #2817). The facts
    /// themselves stay in canonical slots, which is what the adjudication indexes.
    fn render(&self, order: Option<&[usize]>) -> String {
        let interior = match self.interior_min {
            Some(value) => format!("{value:.3e}"),
            None => "none (every coordinate railed)".to_string(),
        };
        let railed = self
            .railed
            .iter()
            .map(|railed| {
                format!(
                    "#{} ρ={:.4e} g={:.3e} H_kk={:.3e}",
                    native_coordinate(order, railed.index),
                    railed.rho,
                    railed.gradient,
                    railed.curvature
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        format!(
            "free-set λ_min={:.3e}, interior λ_min={interior}, resolution={:.3e}, railed=[{railed}]",
            self.free_min, self.resolution
        )
    }
}

/// Smallest eigenvalue of `hessian` restricted to `indices`, or `None` when the
/// restriction is empty or the eigensolver fails.
fn restricted_min_eigenvalue(hessian: &Array2<f64>, indices: &[usize]) -> Option<f64> {
    use gam_linalg::faer_ndarray::FaerEigh;
    if indices.is_empty() {
        return None;
    }
    let restricted = Array2::from_shape_fn((indices.len(), indices.len()), |(row, column)| {
        hessian[[indices[row], indices[column]]]
    });
    let (eigenvalues, _) = restricted.eigh(faer::Side::Lower).ok()?;
    eigenvalues.iter().copied().reduce(f64::min)
}

/// The facts [`IncumbentCurvature`] carries, at the same point, free set, rail box
/// and resolution the verdict was taken at. `bounds` is the rail-relaxed box, whose
/// endpoints are exactly the certificate's railed thresholds.
pub(crate) fn incumbent_curvature(
    x: &Array1<f64>,
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    bounds: Option<(&Array1<f64>, &Array1<f64>)>,
    resolution: f64,
) -> Option<IncumbentCurvature> {
    let n = x.len();
    if gradient.len() != n || hessian.dim() != (n, n) {
        return None;
    }
    let free_min =
        restricted_min_eigenvalue(hessian, &reduced_free_coordinates(x, gradient, bounds))?;
    let railed_indices: Vec<usize> = match bounds {
        Some((lower, upper)) => (0..n).filter(|&k| x[k] <= lower[k] || x[k] >= upper[k]).collect(),
        None => Vec::new(),
    };
    let interior: Vec<usize> = (0..n).filter(|k| !railed_indices.contains(k)).collect();
    Some(IncumbentCurvature {
        free_min,
        interior_min: restricted_min_eigenvalue(hessian, &interior),
        resolution,
        railed: railed_indices
            .into_iter()
            .map(|index| RailedCurvature {
                index,
                rho: x[index],
                gradient: gradient[index],
                curvature: hessian[[index, index]],
            })
            .collect(),
        gradient: gradient.clone(),
        hessian: hessian.clone(),
    })
}

#[cfg(test)]
#[path = "projected_gradient_tests.rs"]
mod projected_gradient_tests;

#[cfg(test)]
#[path = "resolvable_curvature_1082_tests.rs"]
mod resolvable_curvature_1082_tests;
#[cfg(test)]
#[path = "cost_stall_claim_valley_2817_tests.rs"]
mod cost_stall_claim_valley_2817_tests;

#[inline]
pub(crate) fn project_to_bounds(
    x: &Array1<f64>,
    bounds: Option<&(Array1<f64>, Array1<f64>)>,
) -> Array1<f64> {
    match bounds {
        Some((lower, upper)) => opt::project_to_box(x, lower, upper),
        None => x.clone(),
    }
}

/// Translate an `OuterEval`'s Hessian into the `Option<Array2<f64>>`
/// shape expected by `opt::SecondOrderSample`, enforcing the contract
/// implied by the planner's `HessianSource`.
///
/// For `HessianSource::Analytic` (the exact second-order route) a missing
/// or non-materializable Hessian is FATAL. opt refuses `None` too, but with a
/// generic missing-Hessian message; refusing here names the planner/runtime
/// mismatch that produced it, so the seed loop can either retry, demote the
/// plan, or fail the seed on the route's own diagnosis.
///
/// Operator Hessians that `operator_hessian_densifies` admits are converted to
/// dense in place so dense ARC can run an exact factorization. The seed loop
/// applies the same predicate and sends every other
/// operator Hessian to `opt::MatrixFreeTrustRegion` before a bridge
/// exists, so reaching this branch with one on the analytic route means
/// the runtime contradicted the seed-time decision, which is the same
/// kind of mismatch we treat as fatal.
///
/// For `HessianSource::BfgsApprox`, `EfsFixedPoint`, and
/// `HybridEfsFixedPoint` we deliberately return `None`: those routes do
/// not consume an analytic Hessian and feed the Hessian into a
/// quasi-Newton/fixed-point update instead. (Today these `HessianSource`
/// variants don't actually drive `opt`'s second-order solvers, but the
/// match preserves the original behavior in case a future routing
/// reuses this bridge.)
pub(crate) fn build_bridge_hessian_for_source(
    source: HessianSource,
    hessian: HessianValue,
) -> Result<Option<Array2<f64>>, ObjectiveEvalError> {
    match source {
        HessianSource::Analytic => match hessian {
            HessianValue::Dense(h) => Ok(Some(h)),
            HessianValue::Operator(op) if operator_hessian_densifies(op.as_ref()) => {
                op.materialize_dense()
                    .map(Some)
                    .map_err(|error| ObjectiveEvalError::fatal(format!("outer Hessian operator materialization failed: {error}")))
            }
            HessianValue::Operator(op) => Err(ObjectiveEvalError::fatal(format!(
                    "outer plan declared HessianSource::Analytic but the runtime returned a \
                     non-materializable Hessian operator (dim={}, materialization={:?}); \
                     the analytic route requires an explicit Hessian",
                    op.dim(),
                    op.materialization(),
                ))),
            HessianValue::Unavailable => Err(ObjectiveEvalError::fatal("outer plan declared HessianSource::Analytic but the runtime returned \
                          HessianValue::Unavailable; the analytic route requires an explicit \
                          Hessian"
                    .to_string())),
        },
        HessianSource::BfgsApprox
        | HessianSource::EfsFixedPoint
        | HessianSource::HybridEfsFixedPoint => Ok(None),
    }
}

/// The progress certificate that ends a stalled fixed-point walk instead of an
/// iteration count (#2817).
///
/// A fixed-point walk is not a descent method: neither its cost nor its step is
/// monotone along it, and a limit cycle of the map buys nothing forever. Each
/// evaluation is judged on its own, by the two things a walk can buy (#3176):
///
/// - a resolved improvement of the incumbent: a value [`resolvably_below`] the
///   best one so far. An EFS evaluation publishes no certificate evidence, so
///   each value is charged only its own rounding `γ₁·|V|`
///   ([`value_representation_band`]): the improvement is
///   judged against `γ₁|V_best| + γ₁|V|`. The criterion's statistical
///   resolution `τ` is a decrease-*left* quantity, the certificate's decrement
///   tolerance, not the arithmetic error of one value; charging it here would
///   stop a walk still improving by less than `τ` but by far more than its
///   values' rounding.
/// - contraction of the map: a proposed step shorter than the previous one.
///   A fixed-point iteration converges only where its map contracts, so a
///   step that shrinks is the walk's evidence it is closing on a fixed point.
///
/// An evaluation that buys neither stops the walk: the map is not contracting
/// there and the criterion saw no resolvable progress, so no evidence says
/// another step would. The stop is no convergence claim; the runner judges the
/// best iterate and continues on the analytic gradient where one is declared.
///
/// Termination needs no count. The criterion is bounded below on the declared
/// domain and each resolved improvement strictly lowers the floating-point
/// incumbent, so resolved improvements are finite, and between two of them
/// every continuing evaluation strictly lowers a floating-point step norm
/// bounded below by zero.
pub(crate) struct FixedPointProgress {
    best_value: f64,
    previous_step_norm: f64,
    evaluations: usize,
}

impl FixedPointProgress {
    pub(crate) fn new() -> Self {
        Self {
            best_value: f64::INFINITY,
            previous_step_norm: f64::INFINITY,
            evaluations: 0,
        }
    }

    /// Fold one evaluated point in. `true` when it bought neither a resolved
    /// improvement of the incumbent nor a contraction of the step, so the walk
    /// should stop.
    pub(crate) fn observe(&mut self, value: f64, step_norm: f64) -> bool {
        self.evaluations = self.evaluations.saturating_add(1);
        if !value.is_finite() || !step_norm.is_finite() {
            return false;
        }
        let improved = resolvably_below(
            self.best_value,
            value_representation_band(self.best_value),
            value,
            value_representation_band(value),
        );
        let contracted = step_norm < self.previous_step_norm;
        self.best_value = self.best_value.min(value);
        self.previous_step_norm = step_norm;
        !(improved || contracted)
    }

    /// Evaluations folded in so far.
    pub(crate) fn evaluations(&self) -> usize {
        self.evaluations
    }
}

pub(crate) struct OuterFixedPointBridge<'a> {
    pub(crate) obj: &'a mut dyn OuterObjective,
    pub(crate) layout: OuterThetaLayout,
    pub(crate) barrier_config: Option<BarrierConfig>,
    /// The outer configuration: the ψ stall guard reads the certificate band
    /// it applies at a point's cost (#2817).
    pub(crate) config: &'a super::run::OuterConfig,
    /// Exact coefficient state produced by the most recent finite EFS
    /// evaluation, bound to the outer coordinate that produced it.
    ///
    /// The fixed-point driver owns this bridge while it runs.  Publishing the
    /// pair through a shared slot lets the runner preserve the inner basin when
    /// a later trial rho is refused and the analytic-gradient fallback resumes
    /// from the last finite fixed-point incumbent.
    pub(crate) evaluated_inner_seed: Arc<Mutex<Option<BoundInnerSeed>>>,
    /// Restore streak reported by the previous fixed-point evaluation.  Keeping
    /// this in the bridge requires the certificate to recur across two distinct
    /// outer evaluations; multiple inner-refinement chunks at one rho cannot
    /// terminate the outer walk by themselves.
    pub(crate) last_restored_incumbent_streak: Option<usize>,
    /// Publication slot for the recurrent-restored-incumbent stop (#2235
    /// verdict 2). The bridge is moved into the `opt::FixedPoint` driver, so
    /// when the model-state fixed point fires the streak count is handed back
    /// to `run_fixed_point_outer_solver` through this shared cell and stamped
    /// onto the returned [`OuterResult`] as
    /// [`OuterConvergedVia::RecurrentIncumbent`]. `None` slot after the run
    /// means the walk stopped through the ordinary step-norm test instead.
    pub(crate) recurrent_incumbent_exit: Arc<Mutex<Option<usize>>>,
    /// The progress certificate that stops a walk that has bought nothing since
    /// its previous window (#2817).
    pub(crate) progress: FixedPointProgress,
    /// Publication slot for that stop: the evaluations folded in when it fired.
    /// `None` after the run means the walk stopped some other way.
    pub(crate) unprogressing_exit: Arc<Mutex<Option<usize>>>,
}

impl OuterFixedPointBridge<'_> {
    /// Refuse a HybridEFS iterate whose ψ block has stopped moving while its
    /// gradient has not.
    ///
    /// "Stopped moving" is the map's own arithmetic: every ψ component of the
    /// step is at or below `√ε·(1 + |ψ_i|)`, below which a proposal computed from
    /// traces and logs cannot be told from roundoff. "Has not" is the
    /// declared band `outer_stationarity_band_and_rung`, which no criterion
    /// value scales (#2954). Both used to be the absolute `config.tolerance`,
    /// a raw gradient bound applied in step currency as well (#2817).
    fn reject_nonstationary_tiny_psi_step(
        &self,
        x: &Array1<f64>,
        step: &Array1<f64>,
        psi_indices: Option<&[usize]>,
        psi_gradient: Option<&Array1<f64>>,
        cost: f64,
    ) -> Result<(), ObjectiveEvalError> {
        let Some(psi_indices) = psi_indices else {
            return Ok(());
        };
        let Some(psi_gradient) = psi_gradient else {
            return Ok(());
        };
        let psi_step_at_resolution = psi_indices
            .iter()
            .all(|&idx| step[idx].abs() <= f64::EPSILON.sqrt() * (1.0 + x[idx].abs()));
        let psi_grad_inf = psi_gradient.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let band = super::run::outer_stationarity_band_and_rung(self.config).bound;
        if psi_step_at_resolution && psi_grad_inf > band {
            let psi_step_inf = psi_indices
                .iter()
                .map(|&idx| step[idx].abs())
                .fold(0.0_f64, f64::max);
            return Err(first_order_fallback_error(format!(
                "HybridEFS ψ nonstationary: every ψ step is at its coordinate's arithmetic \
                 resolution (||Δψ||∞={:.3e}) but raw ||gψ||∞={:.3e} exceeds the certificate \
                 band {:.3e} (rho_dim={}, psi_dim={}, n_params={}, cost={:.6e})",
                psi_step_inf,
                psi_grad_inf,
                band,
                self.layout.rho_dim(),
                self.layout.psi_dim,
                self.layout.n_params,
                cost,
            )));
        }
        Ok(())
    }
}

/// Contraction of the EFS cost line search: each rejected trial halves α.
const EFS_BACKTRACK_CONTRACTION: f64 = 0.5;

/// Whether every component of `α·step` is at the fixed-point map's own
/// arithmetic resolution at `x`.
///
/// An EFS step is computed from traces and logs, so its roundoff is `√ε`
/// relative to the coordinate it moves: a component at or below
/// `√ε·(1 + |x_i|)` cannot be told from the map's arithmetic (the same test
/// [`OuterFixedPointBridge::reject_nonstationary_tiny_psi_step`] and
/// `run::fixed_point_step_resolution` read).
fn efs_step_at_resolution(x: &Array1<f64>, step: &Array1<f64>, alpha: f64) -> bool {
    x.iter()
        .zip(step.iter())
        .all(|(value, delta)| (alpha * delta).abs() <= f64::EPSILON.sqrt() * (1.0 + value.abs()))
}

/// The number of trials `α ∈ {1, 1/2, 1/4, …}` along `step` that the EFS cost
/// line search can take (#3539).
///
/// Wood–Fasiolo prove the EFS direction is an ascent direction for REML/LAML on
/// penalty-like coordinates but not full-step monotonicity, so the step is
/// contracted until its cost is within the criterion's resolution of the
/// current value. The search ends at the first contraction whose every
/// component is at the map's arithmetic resolution
/// ([`efs_step_at_resolution`]), not after a picked count of halvings: such a
/// trial is a step the map cannot distinguish from its own roundoff, so it
/// carries no evidence about the direction.
fn efs_resolvable_trials(x: &Array1<f64>, step: &Array1<f64>) -> usize {
    let mut alpha = 1.0_f64;
    let mut trials = 0usize;
    while alpha > 0.0 && !efs_step_at_resolution(x, step, alpha) {
        trials += 1;
        alpha *= EFS_BACKTRACK_CONTRACTION;
    }
    trials
}

impl FixedPointObjective for OuterFixedPointBridge<'_> {
    fn eval_step(&mut self, x: &Array1<f64>) -> Result<FixedPointSample, ObjectiveEvalError> {
        self.layout.validate_point_len(x, "outer EFS eval failed")?;
        let eval = match self.obj.eval_efs(x) {
            Ok(eval) => eval,
            Err(err @ EstimationError::GradientUnavailable { .. })
                if self.obj.capability().gradient == Derivative::Analytic =>
            {
                log::debug!(
                    "[STAGE] EFS -> gradient fallback: gradient unavailable at \
                     fixed-point dispatch; retrying with fixed-point disabled \
                     (rho_dim={}, psi_dim={}, n_params={})",
                    self.layout.rho_dim(),
                    self.layout.psi_dim,
                    self.layout.n_params,
                );
                return Err(first_order_fallback_error(format!(
                    "outer EFS eval failed: {err}"
                )));
            }
            // A REML/inner-solve failure is POINT-LOCAL evidence about this ρ —
            // another seed can solve fine — so it must surface as recoverable:
            // at seed evaluation the driver maps it to SeedRejected and the
            // seed cascade tries the next candidate without spending the
            // rejected slot's budget (#2367). Blanket-classifying it fatal
            // turned one invalid startup seed into a whole-fit
            // "Fatal outer-objective evaluation failure". Structural errors
            // (dimension mismatches, invalid layouts) remain fatal below.
            Err(err @ EstimationError::RemlOptimizationFailed(_)) => {
                return Err(
                    ObjectiveEvalError::recoverable_from(err).with_context("outer EFS eval failed")
                );
            }
            Err(err) => return Err(into_objective_error("outer EFS eval failed", err)),
        };
        self.layout
            .validate_efs_eval(&eval, "outer EFS eval failed")?;
        if !eval.cost.is_finite() {
            return Err(ObjectiveEvalError::recoverable(
                "outer EFS eval failed: objective returned a non-finite cost".to_string(),
            ));
        }
        // Reject non-finite EFS step components at the bridge boundary with
        // full diagnostic context (which coord, its value, and whether it is
        // a ρ or ψ coord). Without this, a NaN/Inf step flows into the
        // hybrid-EFS backtrack loop, which halves it via `NaN * 0.5^k = NaN`
        // until backtracking exhausts, then silently zeros the ψ block and
        // applies only the ρ step — masking the analytic-gradient bug that
        // produced the NaN. The opt crate's FixedPoint::run also detects
        // this downstream (opt 0.2.2 lib.rs:4949) but surfaces only the bare
        // `NonFiniteStep` variant with no context, which is not actionable.
        if let Some((idx, value)) = eval.steps.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            let psi_indices = eval.psi_indices.as_deref();
            let coord_kind = match psi_indices {
                Some(indices) if indices.contains(&idx) => "ψ",
                Some(_) => "ρ/τ",
                None => "ρ",
            };
            return Err(ObjectiveEvalError::recoverable(format!(
                "outer EFS eval failed: non-finite {coord_kind} step at coord {idx} \
                 (step[{idx}]={value}, rho_dim={}, psi_dim={}, n_params={}, cost={:.6e})",
                self.layout.rho_dim(),
                self.layout.psi_dim,
                self.layout.n_params,
                eval.cost,
            )));
        }
        *self
            .evaluated_inner_seed
            .lock()
            .expect("fixed-point inner-state publication lock poisoned") = eval
            .beta
            .as_ref()
            .filter(|beta| beta.iter().all(|value| value.is_finite()))
            .map(|beta| BoundInnerSeed {
                theta: x.clone(),
                beta: beta.clone(),
            });
        if let Some(ref barrier_cfg) = self.barrier_config
            && let Some(ref beta) = eval.beta
        {
            // Scale-free precondition check for EFS. Wood–Fasiolo's
            // multiplicative log-λ update is derived under the
            // assumption that the inner Hessian is ≈ X'WX + S. A log
            // barrier adds τ/(β_j−l_j)² to the Hessian diagonal at the
            // constrained coords; when the tightest slack is much
            // smaller than the typical slack, that diagonal becomes
            // locally dominant and the EFS direction is no longer
            // guaranteed-ascent. Comparing slack *ratios* is
            // dimensionless — independent of τ, β scale, and the
            // inner-Hessian magnitude — which is exactly the regime
            // change EFS cannot represent. The earlier criterion
            // `barrier_curvature_is_significant(β, ref_diag=1.0, 0.01)`
            // was dimensionful and depended on three quantities the
            // bridge has no way to set correctly.
            //
            // Two principled triggers, each catching a distinct
            // failure mode of the EFS precondition:
            //  • `ratio = 0.1`        — asymmetric concentration:
            //    the worst slack is ≥10× tighter than the median.
            //    Catches the common "one coefficient hits its bound
            //    while others stay healthy" case.
            //  • `saturation = 1.0`   — absolute saturation:
            //    `max_j τ/Δ_j² ≥ 1`, i.e. at least one barrier-
            //    diagonal entry has reached the natural unit penalty
            //    scale. Catches the symmetric near-boundary regime
            //    that ratio-only checks would let through (median Δ
            //    also small, so min/median ratio stays near 1, but
            //    EFS's "ignore the barrier diagonal" assumption is
            //    still violated everywhere on the active set).
            const LOCAL_CONCENTRATION_RATIO: f64 = 0.1;
            const BARRIER_CURVATURE_SATURATION: f64 = 1.0;
            const BARRIER_CURVATURE_RELATIVE_THRESHOLD: f64 = 0.05;
            if let Some(hessian_scale) = eval.inner_hessian_scale
                && hessian_scale.is_finite()
                && hessian_scale > 0.0
                && barrier_cfg.barrier_curvature_is_significant(
                    beta,
                    hessian_scale,
                    BARRIER_CURVATURE_RELATIVE_THRESHOLD,
                )
            {
                return Err(first_order_fallback_error(format!(
                    "EFS barrier curvature significant relative to inner Hessian \
                         (rho_dim={}, psi_dim={}, n_params={}, cost={:.6e}, ref_diag={:.3e})",
                    self.layout.rho_dim(),
                    self.layout.psi_dim,
                    self.layout.n_params,
                    eval.cost,
                    hessian_scale,
                )));
            }
            if barrier_cfg.barrier_curvature_locally_concentrated(
                beta,
                LOCAL_CONCENTRATION_RATIO,
                BARRIER_CURVATURE_SATURATION,
            ) {
                return Err(first_order_fallback_error(format!(
                    "EFS barrier curvature locally concentrated \
                         (rho_dim={}, psi_dim={}, n_params={}, cost={:.6e})",
                    self.layout.rho_dim(),
                    self.layout.psi_dim,
                    self.layout.n_params,
                    eval.cost,
                )));
            }
        }
        let status = FixedPointStatus::Continue;

        let raw_step = Array1::from_vec(eval.steps);
        let psi_indices = eval.psi_indices.clone();
        self.reject_nonstationary_tiny_psi_step(
            x,
            &raw_step,
            psi_indices.as_deref(),
            eval.psi_gradient.as_ref(),
            eval.cost,
        )?;
        // The EFS step arrives whole, with no box on its length (#2902). The
        // only bound on it is the outer domain, the same box opt's fixed-point
        // loop projects every applied step onto, so the step is clipped to that
        // domain here and the progress test, the resolution test and the cost
        // line search all read the step that can actually be taken.
        let raw_step = {
            let (lower, upper) =
                super::run::outer_search_bounds_template(self.config, self.layout.n_params);
            if lower.len() != x.len() || upper.len() != x.len() {
                return Err(ObjectiveEvalError::fatal(format!(
                    "outer EFS eval failed: outer domain dimension mismatch \
                     (parameters={}, lower={}, upper={})",
                    x.len(),
                    lower.len(),
                    upper.len(),
                )));
            }
            let mut clipped = raw_step;
            for (i, delta) in clipped.iter_mut().enumerate() {
                *delta = (x[i] + *delta).max(lower[i]).min(upper[i]) - x[i];
            }
            clipped
        };
        let current_cost = eval.cost;
        // #2241 — an objective may certify that consecutive inner solves
        // returned to the same banked incumbent after non-monotone boundary
        // mutations. One restore is merely a repair; a second consecutive
        // restore is the first possible recurrence and proves that another outer
        // update did not change the fitted state. Terminate on that model-state
        // certificate instead of guessing flatness from a relative-cost scalar
        // or exhausting an iteration budget. The current rho/cost is retained;
        // `FixedPointStatus::Stop` prevents the non-stationary proposal from
        // being applied.
        let restored_incumbent_recurred = match (
            self.last_restored_incumbent_streak,
            eval.consecutive_restored_incumbents,
        ) {
            (Some(previous), Some(current)) => current > previous && current > 1,
            _ => false,
        };
        self.last_restored_incumbent_streak = eval.consecutive_restored_incumbents;
        if restored_incumbent_recurred {
            let restores = eval.consecutive_restored_incumbents.unwrap_or_default();
            if let Ok(mut slot) = self.recurrent_incumbent_exit.lock() {
                *slot = Some(restores);
            }
            log::debug!(
                "[OUTER] fixed-point convergence by recurrent restored incumbent: \
                 consecutive_restores={} cost={current_cost:.6e} rho_dim={} psi_dim={}",
                restores,
                self.layout.rho_dim(),
                self.layout.psi_dim,
            );
            return Ok(FixedPointSample {
                value: current_cost,
                step: raw_step,
                status: FixedPointStatus::Stop,
            });
        }
        // #2817/#3176 — an evaluation that bought neither a resolved
        // improvement nor a smaller step stops the walk, rather than walking
        // until an iteration count runs out.
        if self
            .progress
            .observe(current_cost, raw_step.dot(&raw_step).sqrt())
        {
            let evaluations = self.progress.evaluations();
            if let Ok(mut slot) = self.unprogressing_exit.lock() {
                *slot = Some(evaluations);
            }
            log::debug!(
                "[OUTER] fixed-point walk stopping at an unprogressing stall after \
                 {evaluations} evaluation(s): the evaluation bought no resolved improvement of \
                 the incumbent and no contraction of the step; the terminal certificate judges \
                 the best iterate (#2817, #3176). cost={current_cost:.6e}"
            );
            return Ok(FixedPointSample {
                value: current_cost,
                step: raw_step,
                status: FixedPointStatus::Stop,
            });
        }
        // A raw step at the map's own arithmetic resolution in every coordinate
        // (which includes a step that no longer moves the iterate at all): the
        // iteration is at a fixed point to the map's precision and no
        // contraction of it is a resolvable trial. Pass it through so opt's
        // step-norm test (`run::fixed_point_step_resolution`, the same
        // per-coordinate bound) stops the walk and the runner screens the point
        // (#2817, #2469).
        if efs_step_at_resolution(x, &raw_step, 1.0) {
            return Ok(FixedPointSample {
                value: current_cost,
                step: raw_step,
                status,
            });
        }

        // Every EFS step passes the sufficient-decrease test (#3539). A
        // small-step exemption (‖Δθ‖∞ below a picked radius in log λ) assumed the
        // multiplicative update is inside its quadratic basin there, but that
        // radius depends on the problem's curvature and the Wood–Fasiolo
        // monotonicity assumptions fail on the HybridEFS / non-Gaussian LAML
        // routes this bridge serves, so an uphill step inside it was applied
        // with no test at all.
        //
        // Wood–Fasiolo give ascent in the EFS direction but not full-step
        // monotonicity, so the *whole* step vector (ρ and ψ alike) is
        // contracted until its cost is within the criterion's resolution of the
        // current value.
        if let Some(scaled) = self.efs_backtrack(x, &raw_step, current_cost)? {
            return Ok(FixedPointSample {
                value: current_cost,
                step: scaled,
                status,
            });
        }

        // No resolvable contraction of the EFS direction stays within the
        // criterion's resolution of the current cost: the direction is not a
        // descent direction here, which the ratio-of-traces map cannot repair.
        // Surface the typed request so the runner continues on a joint
        // gradient-based solver, where stationarity in every coordinate (ψ
        // included) is part of the optimality condition. A ψ-zeroed retry used
        // to run here, but every outcome of it surfaced this same request, so it
        // only spent inner solves.
        let kind = if psi_indices.is_some() { "HybridEFS" } else { "EFS" };
        log::debug!(
            "[STAGE] {kind} -> gradient fallback: no resolvable contraction of the \
             step stays within the criterion resolution of the current cost \
             (rho_dim={}, psi_dim={}, n_params={}, cost={:.6e})",
            self.layout.rho_dim(),
            self.layout.psi_dim,
            self.layout.n_params,
            current_cost,
        );
        Err(first_order_fallback_error(format!(
            "{kind} step rejected: no resolvable contraction of the step stays within \
             the criterion resolution of the current cost \
             (rho_dim={}, psi_dim={}, n_params={}, cost={:.6e})",
            self.layout.rho_dim(),
            self.layout.psi_dim,
            self.layout.n_params,
            current_cost,
        )))
    }
}

impl OuterFixedPointBridge<'_> {
    /// Backtrack the cost along `raw_step` by halving α ∈ {1, 1/2, …} while the
    /// trial is resolvable ([`efs_resolvable_trials`]).
    /// Returns `Some(α·raw_step)` for the first α whose finite cost is within
    /// the criterion resolution `τ` of the current cost, or `None` when every
    /// evaluable trial is rejected. A typed objective error means the evaluation
    /// artifact could not be constructed and is propagated without further probes.
    fn efs_backtrack(
        &mut self,
        x: &Array1<f64>,
        raw_step: &Array1<f64>,
        current_cost: f64,
    ) -> Result<Option<Array1<f64>>, ObjectiveEvalError> {
        // Accept `c(x + αs) ≤ c(x) + τ` with `τ` the criterion's own resolution
        // (`outer_criterion_resolution`), the band BFGS/ARC and the cost-stall
        // guard use for "not resolvably worse" (#3539). A cost difference under
        // `τ` is not evidence the step went uphill. With no resolution declared
        // (`τ = 0`) the test is plain non-increase.
        let cost_floor = current_cost + super::run::outer_criterion_resolution(self.config);
        // `bt` counts trials so the accepted step can report its halving count
        // (trial `bt` runs at α = 2^-bt). A refusal arrives as a typed error
        // (`is_trial_point_infeasible`) and is contracted as `Ok(None)` without an
        // accept test, so the search keeps halving; any other error is a broken
        // evaluation artifact and leaves the search immediately (#2735).
        let mut bt = 0usize;
        let accepted = backtracking_line_search::<_, ObjectiveEvalError>(
            BacktrackConfig {
                initial_step: 1.0,
                contraction: EFS_BACKTRACK_CONTRACTION,
                max_steps: efs_resolvable_trials(x, raw_step),
            },
            |alpha| {
                bt += 1;
                let trial_step = raw_step * alpha;
                let trial = x + &trial_step;
                let cost = match self.obj.eval_cost(&trial) {
                    Ok(cost) => cost,
                    Err(error) if error.is_trial_point_infeasible() => {
                        log::debug!(
                            "[EFS] backtrack α=2^-{bt}={alpha:.4e}: trial refused ({error}), halving",
                            bt = bt - 1,
                        );
                        return Ok(None);
                    }
                    Err(error) => {
                        return Err(into_objective_error(
                            "EFS backtracking cost evaluation failed",
                            error,
                        ));
                    }
                };
                if !(cost.is_finite() && cost <= cost_floor) {
                    log::trace!(
                        "[EFS] backtrack α=2^-{bt}={alpha:.4e}: trial cost {cost:.6e} not below current {current_cost:.6e}, halving",
                        bt = bt - 1,
                    );
                }
                Ok(Some((cost, trial_step)))
            },
            |_, c| c.is_finite() && c <= cost_floor,
        )?;
        Ok(accepted.map(|step| {
            let halvings = bt - 1;
            if halvings > 0 {
                log::trace!(
                    "[EFS] backtrack accepted at α=2^-{halvings}={alpha:.4e} \
                     after {halvings} halvings (cost: {current_cost:.6e} → {c:.6e})",
                    alpha = step.step,
                    c = step.value,
                );
            }
            step.payload
        }))
    }
}

pub(crate) fn solution_into_outer_result(
    solution: Solution,
    converged: bool,
    plan_used: OuterPlan,
) -> OuterResult {
    let final_measurement = solution.final_gradient.map(|gradient| {
        OuterFirstOrderMeasurement::new(
            solution.final_point.clone(),
            solution.final_value,
            gradient,
        )
    });
    let mut result = OuterResult::new(
        solution.final_point,
        solution.final_value,
        solution.iterations,
        converged,
        plan_used,
    );
    result.final_grad_norm = solution.final_gradient_norm;
    result.final_measurement = final_measurement;
    result.final_hessian = solution.final_hessian;
    // #2547: carry the solver's own verdict instead of reconstructing one.
    // Every route that produces an `opt::Solution` funnels through here,
    // so populating the stop reason at this single site is what makes it
    // present on the BFGS / ARC / Newton / fixed-point routes at all — it
    // used to be hand-set on the matrix-free branch only, leaving `None`
    // everywhere else and making "why did it stop" unanswerable.
    result.operator_stop_reason = Some(stop_reason_from(solution.termination));
    result.solver_termination = Some(solution.termination);
    result
}

/// Project `opt`'s [`TerminationReason`] onto gam's coarser
/// [`OperatorTrustRegionStopReason`].
///
/// A lossy projection kept for the retry orchestrator, which dispatches
/// on the coarse category. Consumers that need the test that actually
/// fired — and the quantity it was judged against — read
/// `OuterResult::termination`; that is the point of carrying it.
pub(crate) fn stop_reason_from(reason: TerminationReason) -> OperatorTrustRegionStopReason {
    match reason {
        // A cost stall whose best-iterate projected gradient cleared the
        // outer tolerance is a KKT-stationary success, and the retry
        // orchestrator has always treated it as `Converged`. Preserved
        // exactly rather than unified with the floor case, because
        // changing it would change which fits certify.
        //
        // Worth flagging while touching this: `CostStallFlatValley`'s own
        // doc says the final analytic certificate needs that provenance in
        // BOTH cases — "the in-loop guard may already have certified the
        // score-relative residual OR may have returned a non-stationary
        // floor; either way the final analytic certificate needs this
        // provenance". Mapping the certified half to `Converged` discards
        // it. Real question, separate change; `OuterResult::termination`
        // now carries the undiscarded fact either way.
        TerminationReason::CostStallStationary { .. } => OperatorTrustRegionStopReason::Converged,
        TerminationReason::CostStallFloor { .. } => {
            OperatorTrustRegionStopReason::CostStallFlatValley
        }
        TerminationReason::TrustRegionRejectFloor { .. } => {
            OperatorTrustRegionStopReason::RejectFloor
        }
        TerminationReason::IterationBudget { .. } => OperatorTrustRegionStopReason::IterationBudget,
        // The fixed-point map proposed a small step. That is not a stationarity
        // test, so it is not `Converged`: `run_fixed_point_outer_solver` judges
        // the stop with the screening certificate (#2817).
        TerminationReason::StepNormTolerance { .. } => OperatorTrustRegionStopReason::StepNormStall,
        // A stop the solver stands behind: it applied a test and the test
        // passed. Not a trust-region event, so it reports as converged.
        TerminationReason::GradientTolerance { .. }
        | TerminationReason::SmallStepFlatObjective { .. }
        | TerminationReason::RelativeStationarityWindow { .. }
        | TerminationReason::ModelNoiseFloor { .. }
        // The caller's own resolution rung: the solver stopped because the
        // model's interior Newton decrement fell below the tolerance THIS
        // crate handed it — the certificate's own test, applied online.
        | TerminationReason::ModelDecrementTolerance { .. }
        | TerminationReason::FixedPointRequestedStop { .. } => {
            OperatorTrustRegionStopReason::Converged
        }
        // A failure. These used to join the arm above, on the premise that
        // they are "a hard failure the caller sees through the `Err` arm" --
        // which is false for `LineSearchFailed` on the path it actually
        // takes: `run_plan` returns `Ok(non-converged)` whenever the last
        // iterate is finite, because that iterate is a usable checkpoint. So
        // the caller sees no `Err`, and the coarse reason it does see said
        // `Converged`. A binomial/logit REML fit that never accepted a single
        // step reported `stop_reason=Converged after 1 outer iteration(s)`
        // (#2614). The comment immediately below already argues that
        // defaulting an unknown stop to `Converged` would be wrong; three
        // KNOWN failures were doing exactly that.
        TerminationReason::LineSearchFailed { .. }
        | TerminationReason::ObjectiveFailed
        | TerminationReason::NumericalFailure => OperatorTrustRegionStopReason::SolverFailure,
        // `TerminationReason` is `#[non_exhaustive]`: a variant added
        // upstream lands here rather than breaking the build. Treating an
        // unknown stop as `Converged` would be the wrong default, so it
        // maps to the budget category, which the orchestrator already
        // handles as "did not certify".
        _ => OperatorTrustRegionStopReason::IterationBudget,
    }
}

pub(crate) fn outer_result_with_gradient_norm(
    rho: Array1<f64>,
    final_value: f64,
    iterations: usize,
    final_grad_norm: Option<f64>,
    converged: bool,
    plan_used: OuterPlan,
) -> OuterResult {
    let mut result = OuterResult::new(rho, final_value, iterations, converged, plan_used);
    result.final_grad_norm = final_grad_norm;
    result
}

pub(crate) fn outer_result_with_gradient(
    rho: Array1<f64>,
    final_value: f64,
    iterations: usize,
    final_grad_norm: Option<f64>,
    final_gradient: Option<Array1<f64>>,
    converged: bool,
    plan_used: OuterPlan,
) -> OuterResult {
    let final_measurement = final_gradient
        .map(|gradient| OuterFirstOrderMeasurement::new(rho.clone(), final_value, gradient));
    let mut result = outer_result_with_gradient_norm(
        rho,
        final_value,
        iterations,
        final_grad_norm,
        converged,
        plan_used,
    );
    result.final_measurement = final_measurement;
    result
}

use gam_problem::diagnostics::format_top_abs as format_top_abs_components;

pub(crate) fn bfgs_line_search_failure_message(
    context: &str,
    solution: &Solution,
    max_attempts: usize,
    failure_reason: impl std::fmt::Debug,
) -> String {
    let grad_norm = solution
        .final_gradient_norm
        .or_else(|| {
            solution
                .final_gradient
                .as_ref()
                .map(|gradient| gradient.iter().map(|v| v * v).sum::<f64>().sqrt())
        })
        .unwrap_or(f64::NAN);
    let gradient_detail = solution
        .final_gradient
        .as_ref()
        .map(|gradient| format_top_abs_components(gradient, "top_abs_gradient", 6))
        .unwrap_or_else(|| "top_abs_gradient=<unavailable>".to_string());
    format!(
        "{context}: BFGS line search failed; reason={failure_reason:?} \
         max_attempts={max_attempts} iterations={} final_value={:.6e} \
         |g|={:.3e} func_evals={} grad_evals={} {} {}",
        solution.iterations,
        solution.final_value,
        grad_norm,
        solution.func_evals,
        solution.grad_evals,
        format_top_abs_components(&solution.final_point, "top_abs_rho", 6),
        gradient_detail,
    )
}

#[cfg(test)]
mod termination_provenance_tests {
    use super::*;

    /// #2547: the stop reason must be present on EVERY route, not only
    /// the matrix-free branch that used to hand-set it. Every route funnels
    /// through `solution_into_outer_result`, so exercising that funnel is
    /// what proves the coverage.
    #[test]
    fn every_solver_derived_result_carries_its_stop_reason() {
        let solution = Solution {
            final_point: Array1::from_vec(vec![0.5, -1.25]),
            final_value: -3.0,
            final_gradient: Some(Array1::from_vec(vec![1.0e-9, -2.0e-9])),
            final_hessian: None,
            final_gradient_norm: Some(2.236e-9),
            final_step_norm: None,
            stationarity_kind: opt::StationarityKind::ProjectedGradient,
            iterations: 12,
            func_evals: 30,
            grad_evals: 30,
            hess_evals: 0,
            termination: TerminationReason::GradientTolerance {
                grad_norm: 2.236e-9,
                threshold: 1.0e-8,
            },
        };
        let plan = OuterPlan {
            solver: crate::rho_optimizer::capability::Solver::Bfgs,
            hessian_source: crate::rho_optimizer::capability::HessianSource::BfgsApprox,
        };
        let result = solution_into_outer_result(solution, true, plan);
        let carried = result
            .solver_termination
            .expect("a solver-derived result must carry the solver's verdict");
        let evidence = carried
            .stationarity_evidence()
            .expect("a gradient-tolerance stop was decided against a threshold");
        assert!(evidence.measured <= evidence.threshold);
        assert_eq!(
            result.operator_stop_reason,
            Some(OperatorTrustRegionStopReason::Converged)
        );
    }

    /// A stop that made no stationarity claim must not present one. An
    /// iteration budget knows a gradient norm but never compared it to
    /// anything, and reporting it as evidence is the defect #2465 names.
    #[test]
    fn a_budget_exhaustion_reports_no_stationarity_evidence() {
        let reason = TerminationReason::IterationBudget {
            iterations: 200,
            grad_norm: 1.58e2,
            threshold: 1.0e-3,
        };
        assert!(reason.stationarity_evidence().is_none());
        assert!(reason.grad_norm().is_some());
        assert!(!reason.is_stationary_claim());
        assert_eq!(
            stop_reason_from(reason),
            OperatorTrustRegionStopReason::IterationBudget
        );
    }

    /// The weak exit and the strong one both succeed, and the projection
    /// to gam's coarse enum cannot tell them apart — which is exactly why
    /// `termination` is carried alongside it rather than replaced by it.
    #[test]
    fn the_relative_window_exit_is_distinguishable_only_through_termination() {
        let strong = TerminationReason::GradientTolerance {
            grad_norm: 1.0e-9,
            threshold: 1.0e-8,
        };
        let weak = TerminationReason::RelativeStationarityWindow {
            grad_inf: 6.984e-2,
            threshold: 1.0e-3 * (1.0 + 30.0),
            window: 3,
        };
        assert_eq!(stop_reason_from(strong), stop_reason_from(weak));
        let s = strong.stationarity_evidence().unwrap();
        let w = weak.stationarity_evidence().unwrap();
        assert_eq!(s.scaling, opt::StationarityScaling::Absolute);
        assert_eq!(w.scaling, opt::StationarityScaling::RelativeToIterate);
        assert!(w.threshold > s.threshold);
    }

    /// A stop that FAILED must not project onto the same coarse reason as a
    /// stop that passed a test.
    ///
    /// `LineSearchFailed` reached this projection reporting `Converged`, and
    /// the path that produces it is not hypothetical: `run_plan` returns
    /// `Ok(non-converged)` whenever the failed search's last iterate is
    /// finite, so the caller sees no `Err` and reads only this label. A
    /// binomial/logit REML fit that accepted no step at all reported
    /// `stop_reason=Converged after 1 outer iteration(s)` (#2614). The three
    /// failure variants are asserted together because they entered the
    /// defect together, in one `|` chain.
    #[test]
    fn a_failed_stop_does_not_project_onto_converged() {
        let passed = TerminationReason::GradientTolerance {
            grad_norm: 1.0e-9,
            threshold: 1.0e-8,
        };
        assert_eq!(
            stop_reason_from(passed),
            OperatorTrustRegionStopReason::Converged,
            "a satisfied gradient test is still a convergence"
        );
        for failed in [
            TerminationReason::LineSearchFailed {
                grad_norm: 1.484_825,
            },
            TerminationReason::ObjectiveFailed,
            TerminationReason::NumericalFailure,
        ] {
            let projected = stop_reason_from(failed);
            assert_eq!(
                projected,
                OperatorTrustRegionStopReason::SolverFailure,
                "{failed:?} is a failure, not a convergence; it projected to {projected:?}"
            );
            assert!(
                failed.stationarity_evidence().is_none(),
                "{failed:?} compared nothing to anything, so it has no stationarity evidence to \
                 report -- if it grows one, this projection needs revisiting"
            );
        }
    }
}

#[cfg(test)]
mod stratum_probe_choice_3173_tests {
    use super::*;

    fn probe(cost: f64, rank: usize, incumbent_mode_excess: Option<f64>) -> StratumProbe {
        StratumProbe {
            rho: Array1::from_vec(vec![0.5]),
            cost,
            rank: CriterionRank::single(rank),
            incumbent_mode_excess,
        }
    }

    /// gam#3173: the run restarts at ONE of the trials it refused for leaving its stratum, and
    /// between two refused trials it is the inner mode that decides, not the criterion.
    ///
    /// Two refused trials on two kept ranks price two criteria, so comparing their values
    /// certifies nothing — that is #2939's own rule, and comparing them is what the previous
    /// choice did. A trial whose published mode sat below the one the incumbent's branch reached
    /// at that trial's own θ is on a branch the run is not, and `f` carries no
    /// pseudo-log-determinant, so that comparison is well posed whatever rank either trial kept.
    ///
    /// Each evidence arm is driven with the two criterion values ORDERED THE OTHER WAY, so a
    /// choice that still read the value would fail it. The last arm is the control: where neither
    /// trial published a mode there is no such evidence, and the value decides as it did before.
    #[test]
    fn the_restart_candidate_is_chosen_by_the_mode_not_the_criterion_3173() {
        // Evidence outranks none, whichever way the two criterion values happen to compare.
        assert!(better_stratum_probe(
            Some(1.0e-3),
            500.0,
            &probe(1.0, 30, None)
        ));
        assert!(!better_stratum_probe(
            None,
            1.0,
            &probe(500.0, 30, Some(1.0e-3))
        ));

        // Between two trials that both carry it, the larger excess: the further the incumbent's
        // branch sat above the published mode there, the more decisively that trial is elsewhere.
        assert!(better_stratum_probe(
            Some(2.0e-3),
            500.0,
            &probe(1.0, 30, Some(1.0e-3))
        ));
        assert!(!better_stratum_probe(
            Some(1.0e-3),
            1.0,
            &probe(500.0, 30, Some(2.0e-3))
        ));
        assert!(
            !better_stratum_probe(Some(1.0e-3), 1.0, &probe(500.0, 30, Some(1.0e-3))),
            "equal evidence keeps the trial the run is already holding"
        );

        // The control: with no published mode on either side, the criterion value decides.
        assert!(better_stratum_probe(None, 1.0, &probe(2.0, 30, None)));
        assert!(!better_stratum_probe(None, 2.0, &probe(1.0, 30, None)));
    }
}

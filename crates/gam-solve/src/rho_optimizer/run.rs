use super::decrement_bands::{
    decrement_at_own_resolution, decrement_stationarity_bound, outer_decrement_verdict,
};
use super::newton_polish::resolvable_decrease_evidence;
use super::flat_tail::FlatTail;
use super::*;
use gam_problem::{DominanceRefusalKind, StationarityRung, StationarityStandard};

use super::asymptote_certificate::{
    AsymptoteSample, AsymptoteSide, AsymptoteVerdict, AsymptoteWindow, MIN_TAIL_SAMPLES,
    assess_coordinate,
};
use super::rail_face::{
    RailFaceLimitOutcome, RailFaceProof, RailFaceVerdict, certify_rail_face,
};
use super::zero_smoothing_face::{
    ZeroSmoothingFaceOutcome, ZeroSmoothingProof, certify_zero_smoothing_face,
};

/// Inner coefficients and the one outer point they belong to, so that no seed of a multistart
/// starts from another basin's coefficients.
#[derive(Clone, Debug)]
pub(crate) struct BoundInnerSeed {
    pub(crate) theta: Array1<f64>,
    pub(crate) beta: Array1<f64>,
}

pub(crate) fn outer_theta_bitwise_eq(left: &Array1<f64>, right: &Array1<f64>) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

/// Why a search on the parent's own inputs did not take the parent's point.
pub(crate) const RESUME_DECLINED: &str = "the parent's certified point is not certified for this search's criterion (a pilot, an \
     evidence fit or an alternation round, or a criterion this version computes differently), \
     so this search ran as it runs cold";

/// `config` as the resume attempt for a warm start on the parent's own inputs (gam#3002): the
/// parent's point as the one seed, with its inner mode and its recorded value. The search accepts
/// the point where it stands or declines (`resume_prior_certificate`).
pub(crate) fn resume_config(
    config: &OuterConfig,
    warm_start: &gam_problem::custom_family::WarmStart,
) -> OuterConfig {
    let mut resume = config.clone();
    resume.initial_rho = Some(warm_start.theta.clone());
    resume.initial_inner_seed = Some(BoundInnerSeed {
        theta: warm_start.theta.clone(),
        beta: warm_start.beta.clone(),
    });
    resume.initial_rho_is_prior_terminal_certificate = true;
    resume.resume_value = Some(warm_start.value);
    resume
}

/// Install the cached inner state, at no other outer point than its own: after the reset of a
/// seed's attempt and before the seed is evaluated.
pub(crate) fn install_matching_initial_inner_seed(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    seed: &Array1<f64>,
    context: &str,
) -> Result<(), EstimationError> {
    let Some(bound) = config.initial_inner_seed.as_ref() else {
        return Ok(());
    };
    if !outer_theta_bitwise_eq(&bound.theta, seed) {
        return Ok(());
    }
    match obj.seed_inner_state(&bound.beta)? {
        SeedOutcome::Installed => log::debug!(
            "[CACHE] beta-warm context={} theta_dim={} beta_dim={} action=installed",
            context,
            bound.theta.len(),
            bound.beta.len(),
        ),
        SeedOutcome::NoSlot => log::debug!(
            "[CACHE] beta-warm context={} theta_dim={} beta_dim={} action=skip \
             reason=objective_has_no_inner_beta_slot",
            context,
            bound.theta.len(),
            bound.beta.len(),
        ),
        SeedOutcome::Incompatible => log::debug!(
            "[CACHE] beta-warm context={} theta_dim={} beta_dim={} action=rho-only \
             reason=seed_beta_incompatible_with_inner_state",
            context,
            bound.theta.len(),
            bound.beta.len(),
        ),
    }
    Ok(())
}

/// The size of the problem behind an outer objective, as its route declares it. The certificate's
/// rounding bands read the rows and coefficients (`outer_decrement_bands`; without them there is no
/// band verdict), its statistical resolution the information count.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct OuterProblemSize {
    /// The rows the criterion's sums run over, with which its rounding grows
    /// (`accumulation_growth(n + p²)`).
    pub(crate) n_obs: Option<usize>,
    pub(crate) p_coefficients: Option<usize>,
    /// The information count `n_eff`, where it is not the row count: `Σ wᵢ` for a likelihood whose
    /// prior weights replicate rows ([`OuterProblem::with_information_count`]; #3192).
    pub(crate) information_count: Option<f64>,
}

impl OuterProblemSize {
    /// The criterion's statistical resolution `τ_stat = 1/(2·n_eff)`, in its own absolute units.
    ///
    /// With a decrease of at most `G` left, every linear functional of the hyperparameters is
    /// within `√(2G)` standard errors of its value at the optimum (Cauchy–Schwarz in the inner
    /// product of `H`), and by the delta method so is every smooth one: edf, fitted values, AIC.
    /// `τ_stat` makes that `n_eff^{-1/2}` standard errors, which is below the `O(n^{-1/2})` error
    /// of inference built on `λ̂`, as `τ_stat` itself is of the order of the Laplace
    /// approximation's `O(1/n)` (Tierney & Kadane 1986). It sees neither the units of `y` nor a
    /// constant in `V`. Gaussian REML has no Laplace error, and `1/edf` or `1/(n − p)` could be
    /// argued there; that is a constant factor (#3192).
    ///
    /// The count is one of information. A row of replication weight `c` is `c` rows, with the same
    /// `V`, so `n_eff = Σ wᵢ`: by the row count a binomial fit with trials as weights was certified
    /// `mean(w)` times looser than the same data in Bernoulli rows. Where a profiled scale absorbs
    /// the weights, `V` does not see `w → c·w` and the count is the rows.
    ///
    /// `None` without an observation count, or with an information count that is not finite and
    /// positive.
    pub(crate) fn statistical_resolution(&self) -> Option<f64> {
        match self.information_count {
            Some(n_eff) => statistical_resolution_over(n_eff),
            None => self.n_obs.and_then(criterion_statistical_resolution),
        }
    }
}

/// `τ_stat = 1/(2n)` over `n_obs` observations (`OuterProblemSize::statistical_resolution`), for a
/// caller that examines a certified point again and has to hold it to the certificate's own
/// resolution: the endpoints of the κ profile (#3245, #3453). `None` at zero.
pub fn criterion_statistical_resolution(n_obs: usize) -> Option<f64> {
    statistical_resolution_over(n_obs as f64)
}

/// The one place the resolution is formed. `None` for a count that is not finite and positive.
fn statistical_resolution_over(n_eff: f64) -> Option<f64> {
    (n_eff.is_finite() && n_eff > 0.0).then(|| 0.5 / n_eff)
}

/// Who follows the criterion from a certified point along the coordinates that show no minimum
/// ([`flat_tail`](super::flat_tail)).
#[derive(Clone, Debug)]
pub(crate) enum TailWalk {
    /// The search itself, from every point it certifies.
    Own,
    /// The multistart this search is one seed of, once it has compared the seeds' certified ends:
    /// a level stretch around an end that loses to another one is not worth its evaluations.
    LeftToMultistart,
    /// This run, from the multistart's winner. It evaluates nothing at the winner, and searches
    /// only where the walk finds a lower state ([`search_below_the_winner`]). `walked` is set once
    /// the walk is made, whatever it finds.
    From {
        winner: Box<OuterResult>,
        walked: Arc<std::sync::atomic::AtomicBool>,
    },
}

/// Configuration for the outer optimization runner.
#[derive(Clone, Debug)]
pub(crate) struct OuterConfig {
    pub(crate) tolerance: f64,
    pub(crate) max_iter: usize,
    /// The model's feasible outer domain, which every certificate and rail report reads.
    pub(crate) model_domain_bounds: Option<(Array1<f64>, Array1<f64>)>,
    /// Which faces of `model_domain_bounds` are a limit of the model, per coordinate, lower then
    /// upper (#2954, #2627): past a resolvability edge (#2812) the term is its null-space or
    /// unpenalized fit to the gradient's resolution. Any other face only keeps numbers
    /// representable, and stationarity against it says nothing about the data. `None`: the route
    /// declared none.
    pub(crate) model_domain_limit_faces: Option<(Vec<bool>, Vec<bool>)>,
    /// The narrower box of an active-set polish. No certificate reads it.
    pub(crate) search_bounds_override: Option<(Array1<f64>, Array1<f64>)>,
    /// The start derived from the model, one entry per outer coordinate, taken without an
    /// `initial_rho` ([`crate::rho_optimizer::run_plan::outer_start_point`]).
    pub(crate) heuristic_log_lambdas: Option<Vec<f64>>,
    pub(crate) initial_rho: Option<Array1<f64>>,
    /// The lowest state an earlier search of this criterion evaluated: its resume checkpoint, with
    /// an iteration count of zero, because that work has been counted (#2953).
    ///
    /// A search starts with it as its own lowest state, so a candidate it certifies is judged
    /// against it before it is published (#2596, #2627). With one start per search it is the only
    /// other state there is. It is in native order on entry to [`run_outer`], which permutes it
    /// with the rest of the configuration.
    pub(crate) carried_checkpoint: Option<OuterResult>,
    pub(crate) initial_inner_seed: Option<BoundInnerSeed>,
    pub(crate) fallback_policy: FallbackPolicy,
    /// `initial_rho` is a point that an earlier outer run certified as stationary, so that
    /// searching from it could only move it. A heuristic, a checkpoint of an unfinished run or a
    /// caller's guess is not.
    pub(crate) initial_rho_is_prior_terminal_certificate: bool,
    /// A resume attempt (gam#3002), with the value a prior fit certified at `initial_rho`. It
    /// accepts that point where it stands if the value agrees within the rounding envelope and the
    /// projected gradient is inside the band, and declines with an error otherwise. It never
    /// searches (`resume_prior_certificate`).
    pub(crate) resume_value: Option<f64>,
    /// What the last inner solve reported ([`InnerProgressFeedback`]). A certificate refuses
    /// stationarity at an inner mode that has not converged, and the terminal one solves again from
    /// a clean state. It never limits the inner iterations (#3536).
    pub(crate) inner_progress: Option<InnerProgressFeedback>,
    pub(crate) problem_size: OuterProblemSize,
    /// One structural key per ρ coordinate, in the native order of the formula. The search runs in
    /// the order the keys sort to, and [`run_outer`] turns `ρ`, gradient and Hessian back at the
    /// end. So the order in which terms and tensor margins were written changes neither the starts
    /// nor a tie, and not the fitted surface (#1538, #1539). `None` keeps the native order.
    pub(crate) rho_canonical_keys: Option<Vec<u64>>,
    /// `order[c]` is the native coordinate at canonical slot `c` (#2817). Only
    /// `canonicalize_outer_config` sets it, for the canonical run, and only
    /// [`native_coordinate`](super::objective::native_coordinate) reads it: a refusal or a log line
    /// names a coordinate as the caller knows it.
    pub(crate) native_coordinate_order: Option<Vec<usize>>,
    /// The terminal certificate needs a Hessian measured as positive semidefinite. In general it
    /// may pass a tiny negative direction that the gradient's own rounding explains; a family with
    /// a profiled nonconvex coefficient selects its branch as a local minimum, and that would not
    /// do. Known here, the search can escape and go on, instead of failing at the fit's assembly.
    pub(crate) require_measured_psd: bool,
    /// See [`OuterProblem::with_preliminary`].
    pub(crate) preliminary: bool,
    pub(crate) tails: TailWalk,
    /// A strict saddle was certified earlier in this solve, so every later run searches on the
    /// analytic Hessian (#2939).
    ///
    /// `OuterCapability::prefer_gradient_only` prices the Hessian once, at the certificate, which
    /// pays while the search descends. From a saddle's escape point it does not: along the ray the
    /// gradient grows only as `α·|λ_min|` and is still inside the band, a secant search stops at
    /// iteration 0, and the next certificate finds the same saddle, a whole certification per
    /// round. ARC stops on a positive semidefinite free Hessian only and follows the negative
    /// curvature on.
    ///
    /// The reseed loop sets it and nothing clears it within the solve.
    pub(crate) curvature_search_latched: bool,
}

/// No count of outer iterations, unless a caller declares one. A search that stalls ends on a
/// certificate of its progress (#2817): the ARC bridge and BFGS open another window of the cost
/// stall only after a resolved descent or a smaller residual
/// (`opt::StallMonitor::license_continuation`). A fixed count decided when a search that had not
/// converged was refused.
pub(crate) const UNBOUNDED_OUTER_ITERATIONS: usize = usize::MAX;

impl Default for OuterConfig {
    fn default() -> Self {
        Self {
            tolerance: 1e-5,
            require_measured_psd: false,
            preliminary: false,
            tails: TailWalk::Own,
            max_iter: UNBOUNDED_OUTER_ITERATIONS,
            model_domain_bounds: None,
            model_domain_limit_faces: None,
            search_bounds_override: None,
            heuristic_log_lambdas: None,
            initial_rho: None,
            carried_checkpoint: None,
            initial_inner_seed: None,
            fallback_policy: FallbackPolicy::Automatic,
            initial_rho_is_prior_terminal_certificate: false,
            resume_value: None,
            inner_progress: None,
            problem_size: OuterProblemSize::default(),
            rho_canonical_keys: None,
            native_coordinate_order: None,
            curvature_search_latched: false,
        }
    }
}


/// An outer problem as its route declares it. The [`OuterCapability`] and the `OuterConfig` of a
/// run are derived from it, so that no call site copies flags by hand.
#[derive(Clone)]
pub struct OuterProblem {
    n_params: usize,
    gradient: Derivative,
    hessian: Derivative,
    prefer_gradient_only: bool,
    psi_dim: usize,
    tolerance: f64,
    require_measured_psd: bool,
    preliminary: bool,
    /// Set by a multistart on the runs it makes.
    tails: TailWalk,
    max_iter: usize,
    bounds: Option<(Array1<f64>, Array1<f64>)>,
    limit_faces: Option<(Vec<bool>, Vec<bool>)>,
    heuristic_log_lambdas: Option<Vec<f64>>,
    initial_rho: Option<Array1<f64>>,
    fallback_policy: FallbackPolicy,
    inner_progress: Option<InnerProgressFeedback>,
    problem_size: OuterProblemSize,
    rho_canonical_keys: Option<Vec<u64>>,
    /// The inner mode at one seed of a multistart (`install_matching_initial_inner_seed`).
    warm_start: Option<BoundInnerSeed>,
    /// A prior fit's certified point (`with_warm_start`, gam#3002).
    warm_start_source: Option<gam_problem::custom_family::WarmStart>,
    /// A multistart's resume attempt: a declined certificate is returned as the error, and the
    /// multistart runs the cold seeds itself.
    resume_only: bool,
    /// One seed of a parallel multistart, released once a certified quorum of the others confirms
    /// the optimum that would be published and this seed's own evidence cannot beat it (#3325).
    seed_release: Option<multistart::SeedReleaseHandle>,
}

impl OuterProblem {
    pub fn new(n_params: usize) -> Self {
        Self {
            n_params,
            gradient: Derivative::Unavailable,
            hessian: Derivative::Unavailable,
            // The families' routes turn it on: their outer Hessian takes fourth derivatives of the
            // likelihood, which only the certificate pays for (#2359).
            prefer_gradient_only: false,
            psi_dim: 0,
            tolerance: 1e-5,
            require_measured_psd: false,
            preliminary: false,
            tails: TailWalk::Own,
            max_iter: UNBOUNDED_OUTER_ITERATIONS,
            bounds: None,
            limit_faces: None,
            heuristic_log_lambdas: None,
            initial_rho: None,
            fallback_policy: FallbackPolicy::Automatic,
            inner_progress: None,
            problem_size: OuterProblemSize::default(),
            rho_canonical_keys: None,
            warm_start: None,
            warm_start_source: None,
            resume_only: false,
            seed_release: None,
        }
    }

    /// See `OuterConfig::rho_canonical_keys`.
    pub(crate) fn with_rho_canonical_keys(mut self, keys: Option<Vec<u64>>) -> Self {
        self.rho_canonical_keys = keys;
        self
    }

    pub fn with_gradient(mut self, d: Derivative) -> Self {
        self.gradient = d;
        self
    }
    pub fn with_hessian(mut self, form: Derivative) -> Self {
        self.hessian = form;
        self
    }
    /// Choose whether analytic Hessian work is reserved for terminal
    /// certification (`true`, the generic derivative-ladder protocol) or may
    /// also be consumed by the search (`false`, for closed-form objectives).
    pub fn with_prefer_gradient_only(mut self, prefer_gradient_only: bool) -> Self {
        self.prefer_gradient_only = prefer_gradient_only;
        self
    }
    pub fn with_psi_dim(mut self, dim: usize) -> Self {
        self.psi_dim = dim;
        self
    }
    pub fn with_tolerance(mut self, tol: f64) -> Self {
        self.tolerance = tol;
        self
    }
    /// The absolute stationarity tolerance this problem declares.
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }
    pub fn with_max_iter(mut self, n: usize) -> Self {
        self.max_iter = n;
        self
    }
    /// The outer iteration budget this problem declares.
    pub fn max_iter(&self) -> usize {
        self.max_iter
    }
    pub fn with_bounds(mut self, lo: Array1<f64>, hi: Array1<f64>) -> Self {
        self.bounds = Some((lo, hi));
        self
    }
    /// See `OuterConfig::model_domain_limit_faces`.
    pub fn with_limit_faces(mut self, lower: Vec<bool>, upper: Vec<bool>) -> Self {
        self.limit_faces = Some((lower, upper));
        self
    }
    pub fn with_heuristic_log_lambdas(mut self, h: Vec<f64>) -> Self {
        self.heuristic_log_lambdas = Some(h);
        self
    }
    pub fn with_initial_rho(mut self, rho: Array1<f64>) -> Self {
        self.initial_rho = Some(rho);
        self
    }
    /// Offer this search a prior fit's certified outer point (gam#3002). It never changes the point
    /// the search reports for its own criterion (see [`gam_problem::custom_family::WarmStart`]):
    /// - on the parent's own inputs the point is offered as a certificate first. Where it holds for
    ///   this criterion the search takes it without an iteration (`resume_prior_certificate`), and
    ///   otherwise runs as it runs cold, from a reset objective;
    /// - on other inputs an independent multistart adds it as one more seed, so that its minimum is
    ///   over more than the cold seeds. A single search certifies from its one derived start: it
    ///   runs cold and records why. A point of another outer dimension belongs to another search,
    ///   and this one runs cold.
    pub fn with_warm_start(mut self, warm_start: &gam_problem::custom_family::WarmStart) -> Self {
        self.warm_start_source = Some(warm_start.clone());
        self
    }
    /// This problem with no warm start: the search a cold fit runs.
    fn without_warm_start(&self) -> Self {
        let mut cold = self.clone();
        cold.warm_start = None;
        cold.warm_start_source = None;
        cold.resume_only = false;
        cold
    }
    /// The warm start this search can take, if its point has this search's outer
    /// dimension. A point of another dimension is recorded as not used here.
    fn warm_start_for_this_search(&self) -> Option<&gam_problem::custom_family::WarmStart> {
        let warm_start = self.warm_start_source.as_ref()?;
        if warm_start.theta.len() != self.n_params {
            warm_start.record(gam_problem::custom_family::WarmStartOutcome::NotUsed(
                "the parent's certified point has another outer dimension than this search",
            ));
            return None;
        }
        Some(warm_start)
    }
    /// Give the bridges what the inner solver reports after each solve, so that no stationarity is
    /// certified at an inner mode that has not converged. The caller passes the atomics of its
    /// `RemlObjectiveState`.
    pub(crate) fn with_inner_progress_feedback(mut self, feedback: InnerProgressFeedback) -> Self {
        self.inner_progress = Some(feedback);
        self
    }

    /// Count the accepted outer steps in `accepted_steps`. The caller reads it in its objective, so
    /// that only an accepted iterate seeds its inner solve: a rejected trial that seeded the next
    /// one made the objective depend on the search's history (#2668). No inner solve reports in
    /// this channel, which then reads as converged.
    pub fn with_accepted_step_counter(self, accepted_steps: Arc<AtomicUsize>) -> Self {
        self.with_inner_progress_feedback(InnerProgressFeedback {
            accepted_iter: accepted_steps,
            last_iters: Arc::new(AtomicUsize::new(0)),
            last_converged: Arc::new(AtomicBool::new(true)),
        })
    }

    pub fn with_problem_size(mut self, n_obs: usize, p_coefficients: usize) -> Self {
        self.problem_size.n_obs = Some(n_obs);
        self.problem_size.p_coefficients = Some(p_coefficients);
        self
    }

    /// Declare the information count where it is not the row count
    /// (`OuterProblemSize::statistical_resolution`; #3192). The rounding bands keep to the rows.
    pub fn with_information_count(mut self, information_count: f64) -> Self {
        self.problem_size.information_count = Some(information_count);
        self
    }

    /// Override the fallback policy. Default is [`FallbackPolicy::Automatic`].
    ///
    /// Set [`FallbackPolicy::Disabled`] when the caller requires the primary
    /// plan to stand on its own. Exact-Hessian objectives use this to ensure
    /// failures surface on the analytic geometry instead of being reinterpreted
    /// by a different optimizer class.
    pub fn with_fallback_policy(mut self, policy: FallbackPolicy) -> Self {
        self.fallback_policy = policy;
        self
    }

    /// See `OuterConfig::require_measured_psd`.
    pub fn with_require_measured_psd(mut self, required: bool) -> Self {
        self.require_measured_psd = required;
        self
    }

    /// The answer is only where another search starts: stop at the first certified point,
    /// without the Newton steps it still has and without following the criterion along the
    /// coordinates that show no minimum ([`flat_tail`](super::flat_tail)). The later search
    /// does both at its own end.
    pub(crate) fn with_preliminary(mut self, preliminary: bool) -> Self {
        self.preliminary = preliminary;
        self
    }

    /// Derive the capability flags from the builder state.
    pub(crate) fn capability(&self) -> OuterCapability {
        OuterCapability {
            gradient: self.gradient,
            hessian: self.hessian,
            prefer_gradient_only: self.prefer_gradient_only,
            n_params: self.n_params,
            psi_dim: self.psi_dim,
        }
    }

    /// Derive the runner configuration from the builder state.
    pub(crate) fn config(&self) -> OuterConfig {
        OuterConfig {
            tolerance: self.tolerance,
            require_measured_psd: self.require_measured_psd,
            preliminary: self.preliminary,
            tails: self.tails.clone(),
            max_iter: self.max_iter,
            model_domain_bounds: self.bounds.clone(),
            model_domain_limit_faces: self.limit_faces.clone(),
            search_bounds_override: None,
            heuristic_log_lambdas: self.heuristic_log_lambdas.clone(),
            initial_rho: self.initial_rho.clone(),
            carried_checkpoint: None,
            initial_inner_seed: self.warm_start.clone(),
            fallback_policy: self.fallback_policy,
            // Only the resume attempt of a warm start and the cache's final hit know such a point,
            // and they say so themselves.
            initial_rho_is_prior_terminal_certificate: false,
            resume_value: None,
            inner_progress: self.inner_progress.clone(),
            problem_size: self.problem_size,
            rho_canonical_keys: self.rho_canonical_keys.clone(),
            // Set only on the recursive canonical run's config (#2817).
            native_coordinate_order: None,
            // Latched only by the certify-last reseed loop (#2939).
            curvature_search_latched: false,
        }
    }

    /// Construct a [`ClosureObjective`] whose capability is the one this builder
    /// declares, so no call site hand-copies its flags.
    pub fn build_objective<S, Fc, Fe, Fr>(
        &self,
        state: S,
        cost_fn: Fc,
        eval_fn: Fe,
        reset_fn: Option<Fr>,
    ) -> ClosureObjective<S, Fc, Fe, Fr>
    where
        Fc: FnMut(&mut S, &Array1<f64>) -> Result<f64, EstimationError>,
        Fe: FnMut(&mut S, &Array1<f64>) -> Result<OuterEval, EstimationError>,
        Fr: FnMut(&mut S),
    {
        ClosureObjective {
            state,
            cap: self.capability(),
            cost_fn,
            eval_fn,
            eval_order_fn: None,
            reset_fn,
            rail_face_limit_fn: None,
            zero_smoothing_face_fn: None,
            criterion_invariance_fn: None,
            criterion_rank_fn: None,
            incumbent_mode_excess_fn: None,
            seed_fn: None::<fn(&mut S, &Array1<f64>) -> Result<SeedOutcome, EstimationError>>,
            terminal_eval_order: None,
        }
    }

    /// A [`ClosureObjective`] that is told which derivatives an evaluation has to carry.
    pub fn build_objective_with_eval_order<S, Fc, Fe, Feo, Fr>(
        &self,
        state: S,
        cost_fn: Fc,
        eval_fn: Fe,
        eval_order_fn: Feo,
        reset_fn: Option<Fr>,
    ) -> ClosureObjective<S, Fc, Fe, Fr, Feo>
    where
        Fc: FnMut(&mut S, &Array1<f64>) -> Result<f64, EstimationError>,
        Fe: FnMut(&mut S, &Array1<f64>) -> Result<OuterEval, EstimationError>,
        Feo: FnMut(&mut S, &Array1<f64>, OuterEvalOrder) -> Result<OuterEval, EstimationError>,
        Fr: FnMut(&mut S),
    {
        ClosureObjective {
            state,
            cap: self.capability(),
            cost_fn,
            eval_fn,
            eval_order_fn: Some(eval_order_fn),
            reset_fn,
            rail_face_limit_fn: None,
            zero_smoothing_face_fn: None,
            criterion_invariance_fn: None,
            criterion_rank_fn: None,
            incumbent_mode_excess_fn: None,
            seed_fn: None::<fn(&mut S, &Array1<f64>) -> Result<SeedOutcome, EstimationError>>,
            terminal_eval_order: None,
        }
    }

    /// Run the search. A multistart's seed runs its objective behind its release guard, so that it
    /// ends at its next evaluation once a certified quorum has made it redundant (#3325).
    pub fn run(
        &self,
        obj: &mut dyn OuterObjective,
        context: &str,
    ) -> Result<OuterResult, EstimationError> {
        let config = self.config();
        match &self.seed_release {
            Some(release) => {
                let domain = outer_model_domain_bounds_template(&config, self.n_params);
                self.run_configured(&mut release.guard(obj, domain, context), config, context)
            }
            None => self.run_configured(obj, config, context),
        }
    }

    /// [`Self::run`] on `config`.
    fn run_configured(
        &self,
        obj: &mut dyn OuterObjective,
        config: OuterConfig,
        context: &str,
    ) -> Result<OuterResult, EstimationError> {
        // `with_warm_start` states what a warm start may do.
        if let Some(warm_start) = self.warm_start_for_this_search() {
            if warm_start.same_inputs {
                match run_outer(obj, &resume_config(&config, warm_start), context) {
                    Ok(result) => {
                        warm_start.record(gam_problem::custom_family::WarmStartOutcome::Resumed);
                        return Ok(result);
                    }
                    Err(decline) if self.resume_only => return Err(decline),
                    Err(decline) => {
                        log::debug!(
                            "[OUTER] {context}: the parent's certified point is not certified \
                             for this search's criterion ({decline}); running the cold search"
                        );
                        warm_start.record(
                            gam_problem::custom_family::WarmStartOutcome::NotUsed(RESUME_DECLINED),
                        );
                        obj.reset();
                    }
                }
            } else {
                warm_start.record(gam_problem::custom_family::WarmStartOutcome::NotUsed(
                    "the fit's inputs differ from the parent's, and this search certifies from \
                     its one derived start, so a new start would change the point it reports",
                ));
            }
        }
        run_outer(obj, &config, context)
    }

    /// [`Self::run`] for a fit: only this gives a [`CertifiedOuterResult`], which no caller can
    /// construct from a result of its own making.
    pub fn run_certified(
        &self,
        obj: &mut dyn OuterObjective,
        context: &str,
    ) -> Result<CertifiedOuterResult, EstimationError> {
        let result = self.run(obj, context)?;
        CertifiedOuterResult::from_optimizer_result(result).map_err(|reason| {
            EstimationError::RemlOptimizationFailed(format!(
                "{context}: outer result failed certified-fit validation: {reason}"
            ))
        })
    }
}

/// How one attempt of a plan ended. An exhausted one carries a checkpoint to resume from, which
/// never becomes a fit.
pub(crate) enum PlanRunOutcome {
    Converged(OuterResult),
    Exhausted(OuterResult),
    /// A certified candidate an evaluated state beat (#2596, #2627); see
    /// [`DominatedPlateau`].
    DominatedPlateau(DominatedPlateau),
}

/// A certified candidate that an evaluated but uncertified state of the same attempt beats by more
/// than the dominance band (#2596, #2627, #4024). A certificate says that a point is stationary,
/// not that it is the best one measured: on a face of the domain the criterion is flat and a seed
/// there certifies in no iterations, whatever its value, while a search in the interior that got
/// far lower may fail to certify. The candidate is not published, and the search goes on from the
/// lower state.
pub(crate) struct DominatedPlateau {
    /// The certified candidate the attempt declined to publish.
    pub(crate) plateau: OuterResult,
    /// The lowest state of the attempt, evaluated again, or with its stored value where the
    /// objective refused that (#2953). A continuation that ends lower moves it there.
    pub(crate) incumbent: OuterResult,
    /// The plateau's value less the incumbent's, at the decline.
    pub(crate) gap: f64,
    /// The band the gap was judged against (`outer_dominance_band`; #4024).
    pub(crate) band: f64,
    /// How the search from the incumbent ended (#2953).
    pub(crate) continuation: DominanceContinuationStop,
}

/// How the search from the state that beat a declined certified optimum ended (#2953).
#[derive(Clone, Debug, PartialEq)]
pub enum DominanceContinuationStop {
    /// No continuation ran: the attempt was itself a continuation, which starts no other.
    NotRun,
    /// The continuation exhausted without certifying.
    Exhausted { final_value: f64 },
    /// The continuation declined another certified optimum.
    DominatedAgain { plateau_value: f64 },
    /// The continuation certified for the screening, and the terminal certificate refused.
    Certified { final_value: f64 },
    /// The continuation could not run.
    Failed { error: String },
}

impl std::fmt::Display for DominanceContinuationStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotRun => f.write_str("was not run, because the attempt was itself a continuation"),
            Self::Exhausted { final_value } => {
                write!(f, "exhausted at objective {final_value:.6e} without certifying")
            }
            Self::DominatedAgain { plateau_value } => write!(
                f,
                "declined another certified optimum at objective {plateau_value:.6e}"
            ),
            Self::Certified { final_value } => write!(
                f,
                "certified at objective {final_value:.6e} under the screening certificate, which \
                 the terminal certificate did not confirm"
            ),
            Self::Failed { error } => write!(f, "could not run ({error})"),
        }
    }
}

/// A [`DominatedPlateau`] as the result carries it, so that a terminal refusal can report it
/// (#2953).
#[derive(Clone, Debug, PartialEq)]
pub struct DominatedPlateauRecord {
    /// Where the declined optimum sits.
    pub plateau_rho: Array1<f64>,
    /// The declined optimum's value.
    pub plateau_value: f64,
    /// `plateau_value` less the value of the state that beat it.
    pub gap: f64,
    /// The criterion's statistical resolution and its rounding envelope ([`outer_dominance_band`],
    /// #4024).
    pub band: f64,
    /// How the search from that state ended.
    pub continuation: DominanceContinuationStop,
}

/// A checkpoint as a later search carries it ([`OuterConfig::carried_checkpoint`]).
pub(crate) fn carried_checkpoint_of(checkpoint: &OuterResult) -> OuterResult {
    let mut carried = checkpoint.clone();
    carried.iterations = 0;
    carried
}

/// Of two declined optima, the one a refusal reports: the lower (#2953).
pub(crate) fn lowest_dominated_plateau(
    kept: Option<DominatedPlateauRecord>,
    candidate: Option<DominatedPlateauRecord>,
) -> Option<DominatedPlateauRecord> {
    match (kept, candidate) {
        (Some(kept), Some(candidate)) if candidate.plateau_value < kept.plateau_value => {
            Some(candidate)
        }
        (Some(kept), _) => Some(kept),
        (None, candidate) => candidate,
    }
}

/// Which certificate ended a converged run (#2235, #2241). Each is a fit. A search that ran out has
/// none: it is an error that carries its checkpoint (SPEC 20).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OuterConvergedVia {
    /// The projected analytic gradient is within the solver's absolute or score-scaled tolerance.
    GradientStationary,
    /// The criterion stalled over its window, and the projected gradient is within
    /// `certificate_bound` (#2241, #2253): the band anchored at the point, or the slope at which
    /// the Newton step's predicted decrease `½·gᵀH⁻¹g` falls below the objective's tolerance
    /// (`newton_predicted_decrease`).
    CriterionFlat {
        residual_grad_norm: f64,
        certificate_bound: f64,
    },
    /// The coordinates off the box are stationary, and each one at an end of its range is on a
    /// confirmed exponential tail (Thm 2.1) whose limit has been reached to within the estimand's
    /// tolerance (#2299, #2348).
    AsymptoteStationary { rails: usize },
}

impl OuterConvergedVia {
    /// The name in termination reports and bindings.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::GradientStationary => "converged_stationary",
            Self::CriterionFlat { .. } => "converged_criterion_flat",
            Self::AsymptoteStationary { .. } => "converged_asymptote_rail",
        }
    }
}

/// Where a result stands. The solver's claim and the certificate are stages of one state, so that
/// no certified verdict outlives a later refusal.
#[derive(Clone, Copy, Debug, PartialEq)]
enum OuterTermination {
    /// The solver exhausted or refused without claiming convergence.
    Exhausted,
    /// The solver claimed convergence, and no certificate stands.
    SolverClaimed,
    /// A terminal certificate stands, for this reason.
    Certified(OuterConvergedVia),
}

impl OuterTermination {
    fn from_solver_claim(claimed: bool) -> Self {
        if claimed {
            Self::SolverClaimed
        } else {
            Self::Exhausted
        }
    }

    fn solver_claimed_convergence(self) -> bool {
        !matches!(self, Self::Exhausted)
    }

    fn is_certified(self) -> bool {
        matches!(self, Self::Certified(_))
    }

    fn certified_via(self) -> Option<OuterConvergedVia> {
        match self {
            Self::Certified(via) => Some(via),
            Self::Exhausted | Self::SolverClaimed => None,
        }
    }

    /// Every verdict is earned again: an earlier certificate ends here.
    fn begin_certification(&mut self) {
        if !matches!(*self, Self::Exhausted) {
            *self = Self::SolverClaimed;
        }
    }

    fn certify(&mut self, via: OuterConvergedVia) {
        *self = Self::Certified(via);
    }

    /// The solver's claim stays, for a resume to read; the certificate does not.
    fn refuse_certificate(&mut self) {
        if !matches!(*self, Self::Exhausted) {
            *self = Self::SolverClaimed;
        }
    }
}

/// What produced an [`OuterResult`]. Where no `opt` solver did, `OuterResult::solver_termination`
/// is `None` and a refusal could not say what had stopped the search (#2465).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OuterResultOrigin {
    /// An `opt` solver ran and its solution was translated into this result.
    Solver,
    /// A seed was accepted as its own optimum with zero outer iterations.
    SeedAcceptedWithoutIteration,
    /// ARC ran out at an iterate above the best feasible one it had seen, which stands in its place
    /// (#1371, #1476).
    ArcBestIterateSubstitution,
    /// ARC met a run of infeasible probes without a Hessian of its point; the checkpoint is its
    /// best iterate.
    ArcInfeasibleStallCheckpoint,
    /// A full window of ARC's cost stall brought neither a resolved descent nor a smaller projected
    /// gradient at the best iterate, where the search was stopped (#2817).
    ArcUnprogressingStallCheckpoint,
    /// ARC was stopped where its terminal certificate accepts: the decrement `½gᵀH⁻¹g` of the
    /// projected gradient is within the criterion's resolution under a positive semidefinite
    /// reduced Hessian (#2817), or the criterion contradicted the negative curvature of a saddle
    /// inside the band (#1082).
    ArcCurvatureStationaryStop,
    /// The cost-stall guard of BFGS halted the search at its best iterate.
    BfgsCostStallExit,
    /// The parameter space is empty; there was nothing to optimize.
    EmptyParameterSpace,
    /// A caller's point, audited without a search.
    StationaryPointAudit,
}

/// Result of a completed outer optimization.
#[derive(Clone, Debug)]
pub struct OuterResult {
    /// Optimized log-smoothing parameters.
    pub rho: Array1<f64>,
    /// Final objective value.
    pub final_value: f64,
    /// Total outer iterations across all solver restarts.
    pub iterations: usize,
    /// Final gradient norm, when the solver computed an actual gradient.
    pub final_grad_norm: Option<f64>,
    /// Final value and gradient, with the ρ they were measured at.
    pub final_measurement: Option<OuterFirstOrderMeasurement>,
    /// Final Hessian when the solver tracks one.
    pub final_hessian: Option<Array2<f64>>,
    /// What each smoothing parameter's slope at `rho` was summed from, as the certificate's
    /// evaluation published it. Empty where it published none.
    pub(crate) final_parts: Vec<crate::estimate::outer_eval_capture::RhoGradientParts>,
    /// Private, so that no caller makes a converged result.
    termination: OuterTermination,
    /// The plan that was used, which is not the first one if that failed.
    pub plan_used: OuterPlan,
    /// The test the `opt` solver stopped on and the quantity it read (#2547): its own account of
    /// why it stopped searching, which the certificate need not share. `None` where no `opt` solver
    /// produced the result.
    pub solver_termination: Option<TerminationReason>,
    /// The audit of the returned point (#934), made once after the search. `None` where no analytic
    /// gradient was measured or a probe failed to evaluate.
    pub criterion_certificate: Option<OuterCriterionCertificate>,
    /// Why the solver's line search gave up and after how many attempts, where it did (#2465).
    /// `StepSizeTooSmall` had a descent direction and no step that descends: value and gradient
    /// disagree, or evaluations are noisy. With `MaxAttempts` the bracket never closed, which is
    /// the landscape's.
    pub line_search_failure: Option<(LineSearchFailureReason, usize)>,
    /// Where to start again from a certified strict saddle (#2357): a small projected gradient,
    /// `hessian_psd = Some(false)` and nothing railed. A search that stops on the gradient can
    /// arrive there and leave a direction of descent untaken. The point is `ρ + α·v` along the
    /// eigenvector of the most negative curvature, at a lower value; the plan runner starts from it
    /// once.
    pub saddle_escape_reseed: Option<Array1<f64>>,
    /// Where to start again when the criterion falls along a tail from the point
    /// (`flat_tail::walk_tails`): the lowest state of that walk. Set by a refused
    /// certificate whose railed coordinates went to the wrong bound (#2392).
    pub wrong_rail_reseed: Option<Array1<f64>>,
    /// Where to start again when the interior is not stationary and a coordinate sits on the box
    /// with a gradient of rounding only (#2392). That coordinate's ill-conditioned row spoils the
    /// joint step, so it is frozen at its bound and the interior converges without it. The
    /// certificate is then taken under the original bounds, and a frozen coordinate that no longer
    /// wants its bound is released.
    pub active_set_reseed: Option<ActiveSetReseed>,
    /// `(σ̂, Δ)` over the window of a cost stall: the objective's change per step, and the radius
    /// the accepted steps moved. `Δ` tells a flat surface from a search that took microscopic
    /// steps. Reported only; no bound reads it (#2817).
    pub cost_stall_probe_scale: Option<(f64, f64)>,
    /// The search halted where its kept rank ends (#2939). Reported, never a claim of convergence.
    pub rank_boundary_stall: Option<RankBoundaryStall>,
    /// How many trials from this point the objective refused although the step's model promised at
    /// most the point's resolution (#3400). Each shows that the criterion ends within an
    /// unresolvable step in that direction: at a fold of the inner mode (#2765) or where it is not
    /// finite. No later plan resumes from such a point (#3306).
    pub domain_wall_refusals: usize,
    /// The trials the objective refused a trust-region search after its last accepted step.
    /// Reported when the point is refused; no decision reads it.
    pub refused_trials: Option<RefusedTrials>,
    /// What produced this result.
    pub origin: OuterResultOrigin,
    /// The lowest certified optimum that this search declined because an evaluated state beat it
    /// (#2596, #2627). If the terminal certificate then refuses this result and nothing continues
    /// it, the refusal is [`EstimationError::DominatedCertifiedPlateau`] (#2953).
    pub dominated_plateau: Option<DominatedPlateauRecord>,
}

/// The trials the objective refused since a trust-region search last accepted a step. "The
/// radius reached its floor" does not say that the criterion had no value there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefusedTrials {
    pub count: usize,
    /// What the objective said about the last one.
    pub last_reason: String,
}

/// A first-order search that halts where its kept rank ends (#2939): its last trials were all
/// refused for a rank other than the one it started on (#2765). The point it halted at is published
/// as not converged, and the terminal certificate judges it.
#[derive(Clone, Debug, PartialEq)]
pub struct RankBoundaryStall {
    /// The kept rank of the criterion: one component for a face's log-determinant, one per rank
    /// decision for a criterion with several (#3436).
    pub kept_rank: CriterionRank,
    /// The last trials in a row that were refused for leaving that rank.
    pub refused_trials: usize,
    /// The stationarity band at the point, which its projected gradient exceeded.
    pub band: f64,
}

/// See [`OuterResult::active_set_reseed`].
#[derive(Clone, Debug)]
pub struct ActiveSetReseed {
    /// The refused checkpoint with the frozen coordinates at their bounds.
    pub rho: Array1<f64>,
    /// The original box, with `lower[k] == upper[k]` for each frozen coordinate.
    pub bounds: (Array1<f64>, Array1<f64>),
}

impl OuterResult {
    pub fn new(
        rho: Array1<f64>,
        final_value: f64,
        iterations: usize,
        solver_claimed_convergence: bool,
        plan_used: OuterPlan,
    ) -> Self {
        Self {
            rho,
            final_value,
            iterations,
            final_grad_norm: None,
            final_measurement: None,
            final_hessian: None,
            final_parts: Vec::new(),
            termination: OuterTermination::from_solver_claim(solver_claimed_convergence),
            plan_used,
            solver_termination: None,
            criterion_certificate: None,
            line_search_failure: None,
            saddle_escape_reseed: None,
            wrong_rail_reseed: None,
            active_set_reseed: None,
            cost_stall_probe_scale: None,
            rank_boundary_stall: None,
            domain_wall_refusals: 0,
            refused_trials: None,
            origin: OuterResultOrigin::Solver,
            dominated_plateau: None,
        }
    }

    /// Whether a terminal certificate stands.
    pub fn converged(&self) -> bool {
        self.termination.is_certified()
    }

    /// Which certificate ended this run.
    pub fn converged_via(&self) -> Option<OuterConvergedVia> {
        self.termination.certified_via()
    }

    /// Whether the solver claimed convergence, with or without a certificate since.
    pub(crate) fn solver_claimed_convergence(&self) -> bool {
        self.termination.solver_claimed_convergence()
    }

    /// `final_grad_norm` for a message; `"n/a"` where none was measured.
    pub fn final_grad_norm_report(&self) -> String {
        match self.final_grad_norm {
            Some(g) => format!("{g:.3e}"),
            None => "n/a".to_string(),
        }
    }
}

/// An outer result at a finite point that its certificate certifies. The [`OuterResult`] in it is
/// private, so that no fit is assembled from a status flag.
#[derive(Clone, Debug)]
pub struct CertifiedOuterResult {
    result: OuterResult,
}

impl CertifiedOuterResult {
    /// Private, and called by [`OuterProblem::run_certified`] only: a public conversion would let a
    /// caller certify a result that no objective was run for.
    fn from_optimizer_result(result: OuterResult) -> Result<Self, String> {
        if !result.converged() {
            return Err(format!(
                "outer optimization did not converge after {} iterations",
                result.iterations
            ));
        }
        if !result.final_value.is_finite() {
            return Err(format!(
                "outer optimization returned a non-finite objective: {}",
                result.final_value
            ));
        }
        if result.rho.iter().any(|value| !value.is_finite()) {
            return Err("outer optimization returned non-finite hyperparameters".to_string());
        }
        if result
            .final_grad_norm
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(format!(
                "outer optimization returned an invalid gradient norm: {:?}",
                result.final_grad_norm
            ));
        }
        let certificate = result
            .criterion_certificate
            .as_ref()
            .ok_or_else(|| "outer optimization returned no analytic certificate".to_string())?;
        if !certificate.certifies() {
            return Err(format!(
                "outer optimization certificate does not certify: {}",
                certificate.summary()
            ));
        }
        Ok(Self { result })
    }

    /// The point the certificate covers.
    pub fn rho(&self) -> &Array1<f64> {
        &self.result.rho
    }

    pub fn iterations(&self) -> usize {
        self.result.iterations
    }

    pub fn final_value(&self) -> f64 {
        self.result.final_value
    }

    pub fn final_grad_norm(&self) -> Option<f64> {
        self.result.final_grad_norm
    }

    /// The gradient the certificate measured, by which a caller recognizes the payload evaluated at
    /// `rho()`.
    pub fn final_gradient(&self) -> Option<&Array1<f64>> {
        self.result.final_gradient()
    }

    pub fn criterion_certificate(&self) -> &OuterCriterionCertificate {
        self.result
            .criterion_certificate
            .as_ref()
            .expect("CertifiedOuterResult always owns a validated certificate")
    }

    /// The Hessian behind the certificate's curvature verdict, where it was kept. Its inverse is
    /// the `V_ρ` of the smoothing correction (#2346).
    pub fn final_hessian(&self) -> Option<&Array2<f64>> {
        self.result.final_hessian.as_ref()
    }
}

#[cfg(test)]
#[path = "certified_outer_result_tests.rs"]
mod certified_outer_result_tests;

#[cfg(test)]
#[path = "closed_form.rs"]
mod closed_form;
#[cfg(test)]
pub(crate) use closed_form::*;

#[path = "multistart.rs"]
mod multistart;
pub use multistart::MultistartOutcome;
pub(crate) use multistart::certified_optimum;
pub use multistart::probe_face_for_a_lower_basin;

/// A refusal of [`audit_stationary_point`]: the point with everything measured there, and why that
/// does not certify it.
#[derive(Debug)]
pub struct OuterStationaryPointRejection {
    pub result: OuterResult,
    pub source: EstimationError,
}

impl std::fmt::Display for OuterStationaryPointRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.source, f)
    }
}

impl std::error::Error for OuterStationaryPointRejection {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Certify a caller's point without a search and without a step.
///
/// Evaluating the point may change the objective's profiled state; a caller that audits an
/// installed inner state freezes its objective first. The problem size is the one
/// [`OuterProblem::with_problem_size`] declares, so the point is held to the resolution a search
/// would stop at.
pub fn audit_stationary_point(
    obj: &mut dyn OuterObjective,
    rho: Array1<f64>,
    n_obs: usize,
    p_coefficients: usize,
    context: &str,
) -> Result<OuterResult, OuterStationaryPointRejection> {
    let config = OuterConfig {
        problem_size: OuterProblemSize {
            n_obs: Some(n_obs),
            p_coefficients: Some(p_coefficients),
            information_count: None,
        },
        ..OuterConfig::default()
    };
    audit_stationary_point_in(obj, config, rho, context)
}

/// [`audit_stationary_point`] under a caller's configuration, against the domain
/// [`OuterProblem::run`] would search.
pub(crate) fn audit_stationary_point_in(
    obj: &mut dyn OuterObjective,
    config: OuterConfig,
    rho: Array1<f64>,
    context: &str,
) -> Result<OuterResult, OuterStationaryPointRejection> {
    let capability = obj.capability();
    let selected_plan = plan(&capability);
    // Infinity: no search produced a value that the certificate's own could be compared with.
    let mut result = OuterResult::new(rho, f64::INFINITY, 0, false, selected_plan);
    result.origin = OuterResultOrigin::StationaryPointAudit;
    match certify_outer_optimality(obj, &config, context, &mut result) {
        Ok(certificate) => {
            result.criterion_certificate = Some(certificate);
            Ok(result)
        }
        Err(source) => Err(OuterStationaryPointRejection { result, source }),
    }
}


// The certificate (#934): where value and gradient disagree, a search claims convergence at a point
// that is not stationary, or stalls with a strength on its rail (#748, #752, #808, #901). So every
// outer fit is checked once at its end, from analytic derivatives only: the projected gradient
// against the band the search accepts a stall with (#1690), the curvature, and the rails. What
// fails is no fit (SPEC 2 and 20).
//
// The definiteness verdict, its shift and the Newton decrement are those of `opt` (SPEC 24, #2900).
// The shift is the larger of a measured curvature resolution and `√ε·max(max|H_ii|, 1)`: an outer
// Hessian is a derivative through an inner solve, a log-determinant and a trace, and its error is
// not bounded by `√ε·‖H‖` (#2748). Whoever judges a direction again takes the certificate's shift.
pub(crate) use opt::{
    certificate_curvature_shift,
    hessian_is_psd_at_resolution as certificate_hessian_is_psd_at_resolution,
    newton_predicted_decrease, newton_predicted_decrease_at_resolution,
};

/// Whether the outer Hessian is positive semidefinite off its railed coordinates, the
/// reduced-Hessian condition of the box (#2299).
///
/// A coordinate on a face of the domain with an outward gradient is at its constrained optimum. Its
/// row is the flat or indefinite plateau of a saturated penalty and offers no descent, but it makes
/// the whole Hessian indefinite. An indefinite direction inside keeps its verdict. With every
/// coordinate railed there is no curvature to judge, and the signs of the slopes are the
/// certificate.
///
/// The directions of `invariance` leave the criterion exactly constant
/// ([`crate::penalty_invariance`]) and are taken out as well (#2676). Along such a `t`,
/// `tᵀHt = Σ_k g_k t_k²`, so its sign is only that of the disagreement between the gradient's code
/// and the Hessian's.
pub(crate) fn certificate_hessian_is_psd_off_railed(
    hessian: &Array2<f64>,
    railed: &[usize],
    invariance: Option<&Array2<f64>>,
) -> Option<bool> {
    certificate_hessian_is_psd_off_railed_at_resolution(hessian, railed, invariance, 0.0)
}

/// [`certificate_hessian_is_psd_off_railed`] at a measured curvature resolution (#2748).
pub(crate) fn certificate_hessian_is_psd_off_railed_at_resolution(
    hessian: &Array2<f64>,
    railed: &[usize],
    invariance: Option<&Array2<f64>>,
    measured_resolution: f64,
) -> Option<bool> {
    let n = hessian.nrows();
    let deflate = invariance.filter(|basis| basis.nrows() == n && basis.ncols() > 0);
    if railed.is_empty() && deflate.is_none() {
        return certificate_hessian_is_psd_at_resolution(hessian, measured_resolution);
    }
    let judged = crate::penalty_invariance::judged_subspace_basis(n, railed, deflate);
    let Some(judged) = judged else {
        // Every coordinate is railed, or the criterion is flat in every direction.
        return Some(true);
    };
    if deflate.is_none() {
        // `judged` holds coordinate axes here, so the block is cut out rather than multiplied out.
        let railed_set: std::collections::BTreeSet<usize> = railed.iter().copied().collect();
        let interior: Vec<usize> = (0..n).filter(|k| !railed_set.contains(k)).collect();
        let mut sub = Array2::<f64>::zeros((interior.len(), interior.len()));
        for (i, &ri) in interior.iter().enumerate() {
            for (j, &rj) in interior.iter().enumerate() {
                sub[[i, j]] = hessian[[ri, rj]];
            }
        }
        return certificate_hessian_is_psd_at_resolution(&sub, measured_resolution);
    }
    let compressed = crate::penalty_invariance::compress_to_judged_subspace(hessian, &judged);
    certificate_hessian_is_psd_at_resolution(&compressed, measured_resolution)
}

/// How far the outer Hessian is known to be off, `‖δH‖₂` from below, by the larger of two
/// quantities that would be zero in exact arithmetic (#2748):
/// - `‖(H − Hᵀ)/2‖₂`: `H[i,j]` and `H[j,i]` are two accumulations of one mixed partial;
/// - `‖Tᵀ(H − diag(g))T‖₂` along the directions the certificate takes out, on which
///   `tᵀHt = Σ_k g_k t_k²`.
///
/// `None` when a measurement fails. The curvature then has no verdict; a zero would say that the
/// assembly is exact.
pub(crate) fn measured_outer_curvature_resolution(
    hessian: &Array2<f64>,
    railed: &[usize],
    gradient: &Array1<f64>,
    invariance: Option<&Array2<f64>>,
) -> Option<f64> {
    let n = hessian.nrows();
    let symmetrization = gam_linalg::matrix::symmetrization_defect_2norm(hessian).ok()?;
    let deflate = invariance.filter(|basis| basis.nrows() == n && basis.ncols() > 0);
    let removed = deflate
        .and_then(|basis| crate::penalty_invariance::judged_subspace_basis(n, railed, Some(basis)))
        .and_then(|judged| crate::penalty_invariance::deflated_directions(n, &judged));
    let along_flat = match removed {
        Some(removed) => {
            crate::penalty_invariance::invariance_residual_2norm(hessian, gradient, &removed).ok()?
        }
        None => 0.0,
    };
    Some(symmetrization.max(along_flat))
}

/// Whether the curvature evidence is enough for a caller that asks for a certified local minimum.
pub(crate) fn certificate_meets_curvature_requirement(
    certificate: &OuterCriterionCertificate,
    require_measured_psd: bool,
    fidelity: CertificationFidelity,
) -> bool {
    matches!(fidelity, CertificationFidelity::Screening)
        || !require_measured_psd
        || certificate.hessian_psd() == Some(true)
        // The criterion contradicted the negative direction: no step along it, over the whole range
        // where it predicts a decrease that could be resolved, lowered the objective (#2612), or
        // there is no such range (#3036). That no descent exists along it is the strongest
        // statement there is.
        || certificate.curvature.withdrawn_by_criterion()
        // No solver can supply the terms a model does not publish.
        || matches!(certificate.curvature, CurvatureEvidence::Incomplete { .. })
}

/// Whether `H + diag(|g|)` is positive semidefinite off the excluded coordinates (#2349).
///
/// Where the trace pair behind a diagonal entry `λ²V_λλ` cancels to rounding, what stays of the
/// entry is `λV_λ = g_k`: the size of the gradient, with any sign. One such entry of −1.02e-3
/// beside `g = −1.02e-3` refused a fit whose other five eigenvalues were 0.135 and above.
///
/// By Weyl's inequality `λ_min(H) + min|g| ≤ λ_min(H + diag|g|) ≤ λ_min(H) + max|g|` over the
/// judged coordinates, so the floor takes in at most their largest slope. Where the verdict can
/// certify, that is within the stationarity bound, and an eigenvalue of −0.5 beside slopes of 1e-3
/// (#2357) stays negative. An excluded coordinate's large slope does not enter. A wider floor needs
/// a bound of its own: `g²/2|H|` is none, because along negative curvature a step's gain is limited
/// by the trust radius and not by the curvature.
pub(crate) fn certificate_hessian_is_psd_off_railed_above_gradient_floor(
    hessian: &Array2<f64>,
    excluded: &[usize],
    gradient: &Array1<f64>,
    invariance: Option<&Array2<f64>>,
) -> Option<bool> {
    let n = hessian.nrows();
    if gradient.len() != n {
        return certificate_hessian_is_psd_off_railed(hessian, excluded, invariance);
    }
    let mut floored = hessian.clone();
    for k in 0..n {
        floored[[k, k]] += gradient[k].abs();
    }
    // Measured on `H` and `g` as evaluated, whose identities they are (#2748). `diag(|g|)` is no
    // part of the assembly.
    let measured_resolution =
        measured_outer_curvature_resolution(hessian, excluded, gradient, invariance)?;
    certificate_hessian_is_psd_off_railed_at_resolution(
        &floored,
        excluded,
        invariance,
        measured_resolution,
    )
}

/// What [`certificate_hessian_is_psd_off_railed_above_gradient_floor`] judged, for the record
/// beside the raw measurement ([`crate::model_types::CurvatureFloorClearance`]): the smallest
/// eigenvalue as assembled, the floor, and the verdict.
pub(crate) fn interior_curvature_floor_clearance(
    hessian: &Array2<f64>,
    excluded: &[usize],
    gradient: &Array1<f64>,
    invariance: Option<&Array2<f64>>,
) -> Option<CurvatureFloorClearance> {
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;

    let n = hessian.nrows();
    if n == 0 || hessian.ncols() != n || gradient.len() != n {
        return None;
    }
    let excluded_set: std::collections::BTreeSet<usize> = excluded.iter().copied().collect();
    let interior: Vec<usize> = (0..n).filter(|k| !excluded_set.contains(k)).collect();
    if interior.is_empty() {
        return None;
    }
    let m = interior.len();
    let mut sub = Array2::<f64>::zeros((m, m));
    for (i, &ri) in interior.iter().enumerate() {
        for (j, &rj) in interior.iter().enumerate() {
            sub[[i, j]] = 0.5 * (hessian[[ri, rj]] + hessian[[rj, ri]]);
        }
    }
    if sub.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // The smallest eigenvalue of the block the verdict was reached on, not of one with directions
    // in it that the decision left out (#2676).
    let deflate = invariance.filter(|basis| basis.nrows() == n && basis.ncols() > 0);
    let sub = match deflate
        .and_then(|basis| crate::penalty_invariance::judged_subspace_basis(n, excluded, Some(basis)))
    {
        Some(judged) => crate::penalty_invariance::compress_to_judged_subspace(hessian, &judged),
        None => sub,
    };
    if sub.nrows() == 0 {
        return None;
    }
    let interior_min_eigenvalue = sub
        .eigh(Side::Lower)
        .ok()?
        .0
        .iter()
        .fold(f64::INFINITY, |acc, v| acc.min(*v));
    if !interior_min_eigenvalue.is_finite() {
        return None;
    }
    // Of the judged coordinates only, so that the large slope of a railed one cannot raise the
    // floor.
    let gradient_floor = interior
        .iter()
        .fold(0.0_f64, |acc, &k| acc.max(gradient[k].abs()));
    let cleared = certificate_hessian_is_psd_off_railed_above_gradient_floor(
        hessian, excluded, gradient, invariance,
    ) == Some(true);
    // The smallest eigenvalue of `H + diag(|g|)`, on which the verdict was taken (#2748). The two
    // values above are only the ends of
    // `λ_min(H) + min|g| ≤ λ_min(H + diag|g|) ≤ λ_min(H) + max|g|`.
    let mut floored = hessian.clone();
    for k in 0..n {
        floored[[k, k]] += gradient[k].abs();
    }
    let floored_block = match invariance
        .filter(|basis| basis.nrows() == n && basis.ncols() > 0)
        .and_then(|basis| {
            crate::penalty_invariance::judged_subspace_basis(n, excluded, Some(basis))
        }) {
        Some(judged) => crate::penalty_invariance::compress_to_judged_subspace(&floored, &judged),
        None => {
            let mut block = Array2::<f64>::zeros((m, m));
            for (i, &ri) in interior.iter().enumerate() {
                for (j, &rj) in interior.iter().enumerate() {
                    block[[i, j]] = 0.5 * (floored[[ri, rj]] + floored[[rj, ri]]);
                }
            }
            block
        }
    };
    let floored_min_eigenvalue = if floored_block.nrows() == 0 {
        0.0
    } else {
        floored_block
            .eigh(Side::Lower)
            .ok()?
            .0
            .iter()
            .fold(f64::INFINITY, |acc, v| acc.min(*v))
    };
    let measured_resolution =
        measured_outer_curvature_resolution(hessian, excluded, gradient, invariance)?;
    Some(CurvatureFloorClearance {
        interior_min_eigenvalue,
        gradient_floor,
        floored_min_eigenvalue,
        measured_resolution,
        // The shift of the same test on the same block (#2748).
        decided_at_resolution: certificate_curvature_shift(&floored_block, measured_resolution),
        cleared,
    })
}

/// What the criterion said about a negative direction of its Hessian (#2155, #2357, #2612). "It
/// descends", "nothing along it descends" and "it could not be tried" are three states, and the
/// second is a measurement of the criterion.
#[derive(Debug)]
pub(crate) enum SaddleAdjudication {
    /// A feasible point along the direction is lower: the point is no minimum, and the search
    /// starts again from here, once.
    Descended(Array1<f64>),
    /// No feasible step along the direction lowered the objective, on either side, from one e-fold
    /// down to the step whose predicted decrease reaches the criterion's resolution. The claim is
    /// falsified over the whole range where it can be.
    Contradicted {
        /// Trials evaluated: of finite cost and not clamped back onto ρ.
        probed: usize,
        /// Smallest step the ladder reached.
        smallest_step: f64,
        /// `½|λ_min|·α_min²`, the decrease the claim predicted at that step.
        predicted_at_smallest: f64,
        /// The criterion's own resolution, which ended the ladder.
        objective_resolution: f64,
        /// Best objective seen, against the baseline it had to beat.
        best_seen_cost: f64,
    },
    /// There is no such range (#3036): even the largest step predicts a decrease the criterion
    /// cannot resolve, and none was tried. A curvature it cannot resolve refuses no point.
    Unresolvable {
        /// The eigenvalue in dispute.
        lambda_min: f64,
        /// `½|λ_min|·α_max²`, the claim's prediction at its largest step.
        predicted_at_largest: f64,
        /// The resolution that prediction does not exceed.
        objective_resolution: f64,
    },
    /// Nothing was tried and nothing is known: no negative direction is resolved, nothing is left
    /// after rails and invariance, the eigensolver failed, or no trial could be evaluated.
    Declined(String),
}

/// Tries the most negative direction of the outer Hessian on the criterion (#2155, #2357, #2612):
/// the way down from a saddle, or the verdict that the matrix was wrong.
///
/// The trials are those of `opt::adjudicate_negative_curvature` (SPEC 24). What belongs to this
/// criterion is here: the subspace is the one the certificate judged, so rails stay fixed and
/// invariant directions stay out (#2676); the largest step is one e-fold
/// ([`NEGATIVE_CURVATURE_LADDER_LARGEST_STEP`]); and the inner state is back at `rho` afterwards,
/// where a refusal measures it.
pub(crate) fn adjudicate_negative_curvature(
    obj: &mut dyn OuterObjective,
    rho: &Array1<f64>,
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    railed: &[usize],
    invariance: Option<&Array2<f64>>,
    baseline_cost: f64,
    objective_resolution: f64,
    bounds: &(Array1<f64>, Array1<f64>),
    context: &str,
) -> SaddleAdjudication {
    let n = hessian.nrows();
    if n == 0 || hessian.ncols() != n || hessian.iter().any(|v| !v.is_finite()) {
        return SaddleAdjudication::Declined(format!(
            "the analytic Hessian is not a usable square finite matrix (rows={}, cols={}, \
             all_finite={})",
            n,
            hessian.ncols(),
            hessian.iter().all(|v| v.is_finite()),
        ));
    }
    let railed_set: std::collections::BTreeSet<usize> = railed.iter().copied().collect();
    let interior: Vec<usize> = (0..n).filter(|k| !railed_set.contains(k)).collect();
    if interior.is_empty() {
        return SaddleAdjudication::Declined(format!(
            "every one of the {n} outer coordinates is railed, so there is no feasible interior \
             direction to descend"
        ));
    }
    let deflate = invariance.filter(|basis| basis.nrows() == n && basis.ncols() > 0);
    let Some(judged) = crate::penalty_invariance::judged_subspace_basis(n, railed, deflate) else {
        return SaddleAdjudication::Declined(
            "after removing the railed coordinates and the criterion's own invariance there is \
             no direction left to search"
                .to_string(),
        );
    };
    let reduced = crate::penalty_invariance::compress_to_judged_subspace(hessian, &judged);
    // The rounding a negative eigenvalue has to clear, on the scale the reduced verdict takes it.
    let diagonal_scale = interior
        .iter()
        .fold(0.0_f64, |acc, &j| acc.max(hessian[[j, j]].abs()));
    let query = opt::NegativeCurvatureQuery {
        point: rho,
        gradient,
        basis: &judged,
        reduced_hessian: &reduced,
        diagonal_scale,
        lower: &bounds.0,
        upper: &bounds.1,
        baseline_cost,
        objective_resolution,
        largest_step: NEGATIVE_CURVATURE_LADDER_LARGEST_STEP,
    };
    let mut moved = false;
    let verdict = opt::adjudicate_negative_curvature(&query, |trial| {
        moved = true;
        obj.eval_cost(trial)
    });
    // A verdict reached without a trial left the objective where it was (#3036).
    if moved && let Err(err) = obj.eval_cost(rho) {
        log::debug!(
            "[CERTIFICATE] {context}: failed to restore the objective to the checkpoint after \
             adjudicating its negative curvature: {err}"
        );
    }
    use opt::{NegativeCurvatureDecline as Decline, NegativeCurvatureVerdict as Verdict};
    match verdict {
        Verdict::Descended {
            point,
            cost,
            lambda_min,
            confirmed_step,
            step,
            doublings,
            on_box_face,
        } => {
            log::debug!(
                "[CERTIFICATE] {context}: the criterion CONFIRMS the interior strict saddle \
                 (λ_min={lambda_min:.3e}): a feasible step along its eigenvector lowers the \
                 objective {baseline_cost:.6e} → {cost:.6e} (confirmed at α={confirmed_step:.3e}, \
                 taken at α={step:.3e} after {doublings} doubling(s){}); the caller decides \
                 whether that point seeds a retry (#2357, #2612)",
                if on_box_face { ", on the box face" } else { "" },
            );
            SaddleAdjudication::Descended(point)
        }
        Verdict::Contradicted {
            lambda_min,
            probed,
            smallest_step,
            predicted_at_smallest,
            best_seen_cost,
            decrease_floor,
        } => {
            log::debug!(
                "[CERTIFICATE] {context}: the criterion CONTRADICTS the reported negative \
                 curvature: lambda_min={lambda_min:.6e} on the judged sub-block, and {probed} \
                 evaluated trial(s) down to step {smallest_step:.3e} (predicted decrease \
                 {predicted_at_smallest:.3e}) lowered the objective nowhere; best cost seen \
                 {best_seen_cost:.9e} against baseline {baseline_cost:.9e} and decrease floor \
                 {decrease_floor:.3e} (#2612)."
            );
            SaddleAdjudication::Contradicted {
                probed,
                smallest_step,
                predicted_at_smallest,
                objective_resolution,
                best_seen_cost,
            }
        }
        Verdict::Unresolvable {
            lambda_min,
            predicted_at_largest,
        } => {
            log::debug!(
                "[CERTIFICATE] {context}: the reported negative curvature is UNRESOLVABLE by the \
                 criterion: lambda_min={lambda_min:.6e} predicts at most \
                 {predicted_at_largest:.3e} at the largest step, which does not exceed the \
                 criterion's resolution {objective_resolution:.3e}. No trial was evaluated (#3036)."
            );
            SaddleAdjudication::Unresolvable {
                lambda_min,
                predicted_at_largest,
                objective_resolution,
            }
        }
        Verdict::Declined(decline) => SaddleAdjudication::Declined(match decline {
            Decline::Malformed => {
                "the judged sub-block is not a usable square finite matrix".to_string()
            }
            Decline::EmptySubspace => "the judged subspace is empty".to_string(),
            Decline::Eigendecomposition(err) => {
                format!("the interior sub-block's eigendecomposition failed ({err})")
            }
            Decline::WithinRoundoff { lambda_min, margin } => format!(
                "the interior sub-block's most negative eigenvalue does not clear the roundoff \
                 margin: lambda_min={lambda_min:.6e}, neg_margin={margin:.6e} (= sqrt(EPSILON) \
                 * max(1, max_k |H_kk|) with max_diag={diagonal_scale:.6e}), interior_dim={}",
                judged.ncols(),
            ),
            Decline::UnusableDirection { lambda_min, norm } => format!(
                "the lambda_min={lambda_min:.6e} eigenvector has an unusable norm {norm:.6e}"
            ),
            Decline::NoEvaluableTrial {
                lambda_min,
                margin,
                clamped_onto_point,
                failed,
                non_finite,
                steps,
            } => format!(
                "a certified strict saddle (lambda_min={lambda_min:.6e}, neg_margin={margin:.6e}) \
                 produced no EVALUABLE trial at all: clamped_back_onto_rho={clamped_onto_point}, \
                 eval_failed={failed}, non_finite={non_finite} over {steps} step(s)"
            ),
        }),
    }
}

/// Which rule set the stationarity bound (#2458). `certify_outer_optimality` takes the bound from
/// one of several, and they are no calibrations of one quantity: some are derived from what a
/// gradient does to the criterion, the others are sizes of a gradient. A refusal names the one it
/// was judged by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StationarityBoundSource {
    /// The caller's absolute tolerance, where the route published no parts of its gradient to
    /// derive a band from (#2954). It depends on the declared problem only, on no row count and no
    /// offset of the objective.
    SolverBand,
    /// The band of Theorem 9 (#2954): coordinate `j` certifies where `|Pĝ_j| ≤ τ_j − ε_j`, with the
    /// resolution `τ_j = tolerance·(1 + s_j)` of its own scale `s_j = ½·rank_j + |½λ_jβ̂ᵀS_jβ̂|`
    /// and the rounding `ε_j` of its evaluated parts. Then `|Pg_j| ≤ τ_j` for the exact gradient.
    /// Both are of the order of the rank, so neither the row count nor an offset of the criterion
    /// enters.
    CoordinateBand,
    /// The same test where `2ε_j > τ_j` (#2954, fp-error-analysis §6.3). No computed component can
    /// prove `|Pg_j| ≤ τ_j` there. The band is `ε_j`, a pass proves `|Pg_j| ≤ 2ε_j`, and the label
    /// says that the resolution asked for is out of the arithmetic's reach.
    ArithmeticLimited,
    /// `|Pg|·√(τ/Δpred) = √(2·h·τ)`, below which the criterion cannot resolve a descent (#2015,
    /// #2091, #2249, #2253).
    CurvatureResolvability,
    /// The verdict of the Newton decrement as a bound on the gradient along the measured direction,
    /// `|Pg|·√((tol − band_λ²)/λ̂²)` (#2954). It certifies where
    /// `λ̂² + band_λ² ≤ tol = max(τ_stat − band_f, band_f)`, with `τ_stat = 1/(2·n_eff)`. No
    /// tolerance of the caller and no scale enters, and it may be tighter than every rule above.
    NewtonDecrement,
    /// The decrement could not certify (#2954): its rounding reached the objective's band, a flat
    /// direction carried a gradient, or the reduced Hessian did not decompose. The bound is `0`.
    NewtonDecrementUndecided,
    /// The polish stopped short of a face its step heads to, and the face only keeps numbers
    /// representable (#2627, #2954). Stationarity against it says nothing about the data, so the
    /// point is refused and not railed. The bound is the decrement's.
    RepresentabilityFace,
    /// The polish backtracked along its Newton step to where the model's own decrease reaches
    /// `band_f`, and neither a step nor a limit face lowered the criterion by more (#3012). The
    /// promised decrease is not there, and the point is refused. The bound is the decrement's.
    NewtonBacktrackUnresolved,
}

impl StationarityBoundSource {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::SolverBand => "solver-band",
            Self::CoordinateBand => "coordinate-band",
            Self::ArithmeticLimited => "arithmetic-limited",
            Self::CurvatureResolvability => "curvature-resolvability",
            Self::NewtonDecrement => "newton-decrement",
            Self::NewtonDecrementUndecided => "newton-decrement-undecided",
            Self::RepresentabilityFace => "representability-face",
            Self::NewtonBacktrackUnresolved => "newton-backtrack-unresolved",
        }
    }

    /// Whether the rule is derived from what the criterion resolves, and not a size of a gradient
    /// taken for want of a curvature.
    pub(crate) fn is_derived_standard(self) -> bool {
        matches!(
            self,
            Self::CurvatureResolvability
                | Self::CoordinateBand
                | Self::NewtonDecrement
                | Self::NewtonDecrementUndecided
        )
    }

    /// The rule as a refusal carries it.
    pub(crate) fn provenance(self) -> StationarityRung {
        StationarityRung {
            label: self.label(),
            derived_standard: self.is_derived_standard(),
        }
    }
}

/// A stationarity bound and the rule it came from, so that no refusal reports a number without its
/// standard (#2458). A refusal before there is a gradient to judge has no bound: it carries
/// [`StationarityStandard::NoComparison`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct StationarityBound {
    value: f64,
    source: StationarityBoundSource,
}

impl StationarityBound {
    pub(crate) fn from_ladder(value: f64, source: StationarityBoundSource) -> Self {
        Self { value, source }
    }

    pub(crate) fn value(self) -> f64 {
        self.value
    }

    /// Whether the bound was derived through this problem's Hessian. Such a bound cannot be carried
    /// over to a reduced face, which derives its own.
    pub(crate) fn requires_face_local_derivation(self) -> bool {
        self.source.is_derived_standard()
    }

    pub(crate) fn rung(self) -> StationarityRung {
        self.source.provenance()
    }
}

impl From<StationarityBound> for StationarityStandard {
    fn from(bound: StationarityBound) -> Self {
        Self::Measured {
            bound: bound.value(),
            rung: bound.rung(),
        }
    }
}

/// The certificate's summary with every coordinate named in the caller's native order (#2817);
/// within a canonical run it holds canonical slots.
fn native_certificate_summary(certificate: &OuterCriterionCertificate, config: &OuterConfig) -> String {
    match config.native_coordinate_order.as_deref() {
        Some(order) => {
            let mut native = certificate.clone();
            criterion_certificate_to_native(&mut native, order);
            native.summary()
        }
        None => certificate.summary(),
    }
}

pub(super) fn outer_nonconvergence_error(
    context: &str,
    reason: &str,
    result: &OuterResult,
    projected_grad_norm: Option<f64>,
    stationarity_standard: impl Into<StationarityStandard>,
) -> EstimationError {
    // Why the search stopped here, in every refusal: "7 outer iterations" at 75 times the bound,
    // with nothing railed, leaves exactly that open (#1561, #1575). `converged` separates a solver
    // that claimed convergence, which alone is resumed (#2273, #2374), from one that ran out.
    let reason = format!(
        "{reason}; solver provenance: origin={:?}, plan={}, claimed_converged={}{}{}",
        result.origin,
        result.plan_used,
        result.solver_claimed_convergence(),
        // The test the solver applied and what it was judged against (#2547), or that it made no
        // claim of stationarity.
        result
            .solver_termination
            .map(|t| {
                let evidence = match t.stationarity_evidence() {
                    Some(e) => format!(
                        " [measured={:.6e} vs threshold={:.6e}, {:?}, {:?}]",
                        e.measured, e.threshold, e.norm, e.scaling
                    ),
                    None => " [made no stationarity claim]".to_string(),
                };
                format!(", termination={t}{evidence}")
            })
            .unwrap_or_else(|| ", termination=<no opt solver produced this result>".to_string()),
        result
            .converged_via()
            .map(|via| format!(", converged_via={via:?}"))
            .unwrap_or_default(),
    );
    // The window of a cost stall: reported, and no bound reads it (#2817).
    let reason = match result.cost_stall_probe_scale {
        Some((noise_floor, probe_radius)) => format!(
            "{reason}, cost_stall_window=[noise_floor={noise_floor:.6e}, \
             probe_radius={probe_radius:.6e}]"
        ),
        None => reason,
    };
    // Where the kept rank ended: the rank, the trials refused, and the band that was missed
    // (#2939).
    let reason = match &result.rank_boundary_stall {
        Some(stall) => format!(
            "{reason}, rank_boundary=[kept_rank={}, refused_trials={}, band={:.6e}: every \
             trial in the filled window kept a different rank, so the search stopped where its \
             rank ends]",
            stall.kept_rank, stall.refused_trials, stall.band,
        ),
        None => reason,
    };
    let reason = match &result.refused_trials {
        Some(RefusedTrials { count, last_reason }) => format!(
            "{reason}, trials refused by the objective since the last accepted step: {count}, \
             the last one: {last_reason}"
        ),
        None => reason,
    };
    let reason = match result.line_search_failure {
        Some((failure_reason, max_attempts)) => format!(
            "{reason}, line_search={failure_reason:?} after {max_attempts} attempt(s) \
             [StepSizeTooSmall = the direction descended but no step improved the \
             objective; MaxAttempts = the bracket never closed]"
        ),
        None => reason,
    };
    EstimationError::RemlDidNotConverge {
        context: context.to_string(),
        reason,
        iterations: result.iterations,
        final_value: result.final_value,
        projected_grad_norm,
        stationarity_standard: stationarity_standard.into(),
        rho_checkpoint: result.rho.to_vec(),
    }
}

/// How far two values of the criterion at one point may differ, assembled with and without
/// derivatives. The two may use other kernels and other orders of summation. A difference beyond
/// the square root of the machine epsilon means that the derivatives are not those of the value the
/// search ranks.
pub fn outer_value_agreement_bound(value_only: f64, derivative_sample: f64) -> f64 {
    f64::EPSILON.sqrt() * value_only.abs().max(derivative_sample.abs()).max(1.0)
}

/// `lane_inner_convergence` is for the value and for the derivatives, each read right after its own
/// evaluation: `inner_solve_converged` knows the last one only (#2228).
fn audit_outer_value_agreement(
    context: &str,
    value_only: f64,
    derivative_sample: f64,
    result: &mut OuterResult,
    projected_grad_norm: Option<f64>,
    stationarity_standard: impl Into<StationarityStandard>,
    lane_inner_convergence: (bool, bool),
) -> Result<(), EstimationError> {
    let bound = outer_value_agreement_bound(value_only, derivative_sample);
    let disagreement = (value_only - derivative_sample).abs();
    if disagreement <= bound {
        return Ok(());
    }
    // An inner solve that has not converged is another basin rather than rounding, for which the
    // bound was not derived.
    let lane_note = |converged: bool| if converged { "converged" } else { "NOT-CONVERGED" };
    let inner_evidence = format!(
        ", inner solve: value-lane={}, derivative-lane={}",
        lane_note(lane_inner_convergence.0),
        lane_note(lane_inner_convergence.1),
    );

    // The search ranks by the value alone, so that is what the checkpoint keeps. No certificate
    // stands on mixed evidence.
    result.final_value = value_only;
    Err(outer_nonconvergence_error(
        context,
        &format!(
            "cost-only value disagrees with analytic-sample value at the same outer point: \
             value-only={value_only:.16e}, analytic-sample={derivative_sample:.16e}, \
             disagreement={disagreement:.3e}, roundoff bound={bound:.3e}{inner_evidence}"
        ),
        result,
        projected_grad_norm,
        stationarity_standard,
    ))
}

/// Which derivatives a certification may spend (#2359). The outer Hessian of a family takes fourth
/// derivatives of its likelihood, the gradient third ones. Every stop of the search is screened on
/// its gradient, and a missing curvature verdict passes there. The one that ends the search is
/// measured once in full.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CertificationFidelity {
    /// At each candidate stop: no fourth derivatives.
    Screening,
    /// At the end, once: with the analytic Hessian, where the objective declares one.
    Mint,
}

/// Whether the terminal certificate and the final state start from a reset objective.
///
/// Objectives with inner progress start every inner solve from the last one, and those that own a
/// terminal mode install it (#2334). At the end the evaluation must depend on the point alone and
/// not on the way there. The certificate and `finalize_outer_result` start from the same baseline,
/// so that the installed mode has the certified value to the last bit, also where the inner solve
/// has two modes. Other objectives keep their state.
pub(crate) fn terminal_state_is_reset(obj: &dyn OuterObjective, config: &OuterConfig) -> bool {
    config.inner_progress.is_some() || obj.owns_terminal_coefficient_mode()
}

/// Certify the point of `result`, or say why it is none to publish.
///
/// The point is evaluated once for its value alone and once with derivatives, and the two values
/// have to agree within their rounding ([`outer_value_agreement_bound`]). Evidence that is missing,
/// not finite or split is non-convergence, whatever the solver's status says. The curvature is the
/// objective's own analytic Hessian where it declares one, never the geometry a BFGS search has
/// built up.
pub(crate) fn certify_outer_optimality(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &mut OuterResult,
) -> Result<OuterCriterionCertificate, EstimationError> {
    certify_outer_optimality_with_fidelity(obj, config, context, result, CertificationFidelity::Mint)
}

pub(crate) fn certify_outer_optimality_with_fidelity(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &mut OuterResult,
    fidelity: CertificationFidelity,
) -> Result<OuterCriterionCertificate, EstimationError> {
    result.termination.begin_certification();
    if terminal_state_is_reset(obj, config) {
        obj.reset();
    }
    let outcome = certify_outer_optimality_at_terminal_fidelity(
        obj, config, context, result, true, fidelity, None,
    );
    if outcome.is_err() {
        result.termination.refuse_certificate();
    }
    outcome
}

/// Follow the criterion from a certified point along the coordinates that show no minimum
/// ([`flat_tail`](super::flat_tail)). `Some` where it falls: the lower state to start again from,
/// and the refusal that names it. Otherwise the objective holds the certified point again. A
/// preliminary search's point is taken as it is, and so is that of a multistart's seed.
fn fall_from_certified_point(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &mut OuterResult,
) -> Result<Option<(EstimationError, CertifyReseed)>, EstimationError> {
    if config.preliminary || matches!(config.tails, TailWalk::LeftToMultistart) {
        return Ok(None);
    }
    match super::flat_tail::walk_tails(obj, config, context, result, None) {
        FlatTail::Settled => Ok(None),
        FlatTail::Minimum => {
            own_certified_point_again(obj, config, context, result)?;
            Ok(None)
        }
        FlatTail::Falls { rho, value } => {
            let reason = format!(
                "the point sits on a level tail, and the criterion is {:.6e} lower further \
                 along, at rho {:?}",
                result.final_value - value,
                rho.to_vec(),
            );
            let refusal = outer_nonconvergence_error(
                context,
                &reason,
                result,
                result.final_grad_norm,
                StationarityStandard::NoComparison,
            );
            let (kind, search_bounds_override) = (CertifyReseedKind::WrongRail, None);
            Ok(Some((refusal, CertifyReseed { rho, search_bounds_override, kind })))
        }
    }
}

/// Walk from a multistart's certified `winner` ([`TailWalk::From`]), and search from the lower
/// state the walk finds. An error says that nothing lower was certified: the winner stands, which
/// was certified without this run.
fn search_below_the_winner(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    winner: &OuterResult,
    walked: &std::sync::atomic::AtomicBool,
    context: &str,
) -> Result<OuterResult, EstimationError> {
    let walk = super::flat_tail::walk_tails(obj, config, context, winner, None);
    walked.store(true, Ordering::Release);
    let FlatTail::Falls { rho, .. } = walk else {
        return Err(EstimationError::RemlOptimizationFailed(format!(
            "{context}: the criterion falls from the multistart's winner along no level coordinate"
        )));
    };
    let lower = OuterConfig {
        initial_rho: Some(rho),
        heuristic_log_lambdas: None,
        tails: TailWalk::Own,
        ..config.clone()
    };
    obj.reset();
    let refusal = match run_outer(obj, &lower, context) {
        Ok(mut found) if found.final_value < winner.final_value => {
            found.iterations = found.iterations.saturating_add(winner.iterations);
            return Ok(found);
        }
        Ok(found) => EstimationError::RemlOptimizationFailed(format!(
            "{context}: the search from the lower state certified {:.9e}, above the winner's {:.9e}",
            found.final_value, winner.final_value
        )),
        Err(refusal) => refusal,
    };
    log::warn!("[OUTER] {context}: {NOTHING_LOWER_CERTIFIED}");
    Err(refusal)
}

/// A walk found a lower state, and the search from it certified nothing below the published point.
const NOTHING_LOWER_CERTIFIED: &str = "the criterion is lower at other smoothing parameters than \
     at the published ones, but no lower optimum could be certified";

/// Evaluate the certified point again after probes elsewhere, and record that as the end: the
/// evaluator's terminal mode belongs to the last point it evaluated, and the fit's assembly
/// compares it with the certified point bit by bit (#2155). It starts from the terminal state's
/// baseline, as the certificate did. From a reset one the value comes first and the derivatives
/// reuse its inner solution; a solve for them from the baseline is another one and can fail where
/// the certificate's did not.
pub(super) fn own_certified_point_again(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &mut OuterResult,
) -> Result<(), EstimationError> {
    let baseline = if terminal_state_is_reset(obj, config) {
        obj.reset();
        obj.eval_with_order(&result.rho, OuterEvalOrder::Value).map(drop)
    } else {
        Ok(())
    };
    let restored = baseline
        .and_then(|()| obj.eval_with_order(&result.rho, OuterEvalOrder::ValueAndGradient))
        .map_err(|err| {
            EstimationError::RemlOptimizationFailed(format!(
                "{context}: failed to evaluate the certified point again after probing \
                 elsewhere: {err}"
            ))
        })?;
    let bounds = outer_model_domain_bounds_template(config, result.rho.len());
    let projected = project_gradient_vector(
        &result.rho,
        &restored.gradient,
        Some(&rail_relaxed_bounds(&bounds)),
    );
    result.final_value = restored.cost;
    result.final_grad_norm = Some(projected.dot(&projected).sqrt());
    result.record_measurement_at_rho(restored.cost, restored.gradient);
    Ok(())
}

pub(super) fn certify_outer_optimality_at_terminal_fidelity(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &mut OuterResult,
    allow_certify_reseed: bool,
    fidelity: CertificationFidelity,
    // The Newton polish taken so far (#2954).
    polish: Option<super::newton_polish::PolishWalk>,
) -> Result<OuterCriterionCertificate, EstimationError> {
    let capability = obj.capability();
    let layout = capability.theta_layout();
    layout
        .validate_point_len(&result.rho, "outer certificate point")
        .map_err(|err| {
            EstimationError::RemlOptimizationFailed(format!(
                "{context}: invalid outer certificate point: {err}"
            ))
        })?;
    if result.rho.iter().any(|value| !value.is_finite()) {
        return Err(outer_nonconvergence_error(
            context,
            "the selected checkpoint contains non-finite coordinates",
            result,
            None,
            StationarityStandard::NoComparison,
        ));
    }
    if layout.n_params == 0 {
        let value = obj.eval_cost(&result.rho).map_err(|err| {
            outer_nonconvergence_error(
                context,
                &format!("zero-dimensional final objective evaluation failed: {err}"),
                result,
                Some(0.0),
                StationarityStandard::NoComparison,
            )
        })?;
        if !value.is_finite() {
            return Err(outer_nonconvergence_error(
                context,
                "the zero-dimensional final objective is non-finite",
                result,
                Some(0.0),
                StationarityStandard::NoComparison,
            ));
        }
        let certificate = OuterCriterionCertificate {
            stationarity: OuterStationarityCertificate::AnalyticGradient {
                grad_norm: 0.0,
                projected_grad_norm: 0.0,
                bound: outer_gradient_tolerance(config).abs,
                // Nothing is estimated: an empty score is stationary, without a band to clear
                // (#2530).
                rung: StationarityRung::EMPTY_ESTIMAND.into(),
            },
            // Nor is there a curvature (#2561).
            curvature: CurvatureEvidence::NoEstimand,
            lambdas_railed: Vec::new(),
            railed_facts: Vec::new(),
            newton_polish: None,
            curvature_floor: None,
            criterion_error: None,
            value_band: None,
        };
        result.final_value = value;
        result.final_grad_norm = Some(0.0);
        result.record_measurement_at_rho(value, Array1::zeros(0));
        result.final_hessian = None;
        result
            .termination
            .certify(OuterConvergedVia::GradientStationary);
        result.criterion_certificate = Some(certificate.clone());
        return Ok(certificate);
    }
    if capability.gradient != Derivative::Analytic {
        return Err(outer_nonconvergence_error(
            context,
            "the objective exposes no analytic gradient for final certification",
            result,
            None,
            StationarityStandard::NoComparison,
        ));
    }

    // The value alone first, then the derivatives, at both fidelities (#2583):
    // - the derivatives come with an inner solve from the installed state, which advances it. A
    //   value taken afterwards prices another state, or is the one the derivatives just stored,
    //   compared with itself;
    // - the last evaluation owns the terminal mode that every later reader takes (#2359), and it
    //   has to be the one with derivatives;
    // - the value's inner solution is stored under `rho`, and the derivatives reuse it instead of
    //   solving again.
    //
    // A screened candidate pays for this too: the multistart ranks by this value (#2414), and one
    // that its derivatives contradict could win the ranking and then be refused in place of a sound
    // runner-up.
    let value_only = obj
        .eval_with_order(&result.rho, OuterEvalOrder::Value)
        .map_err(|err| {
            outer_nonconvergence_error(
                context,
                &format!("terminal value-only certificate evaluation failed: {err}"),
                result,
                result.final_grad_norm,
                StationarityStandard::NoComparison,
            )
        })?
        .cost;
    // Read here, while the snapshot still describes this evaluation (#2228).
    let value_lane_inner_converged = inner_solve_converged(config.inner_progress.as_ref());
    if !value_only.is_finite() {
        return Err(outer_nonconvergence_error(
            context,
            "terminal value-only certificate evaluation returned a non-finite objective value",
            result,
            result.final_grad_norm,
            StationarityStandard::NoComparison,
        ));
    }

    // A screened candidate is not asked for its Hessian (#2359), and so it is not refused for want
    // of one either: the request and the requirement below are one flag. Where its gradient misses
    // the band, `screening_bound_curvature` asks for the Hessian after all, for the bound alone
    // (#2596).
    let wants_analytic_hessian =
        capability.hessian.is_analytic() && matches!(fidelity, CertificationFidelity::Mint);
    let order = if wants_analytic_hessian {
        OuterEvalOrder::ValueGradientHessian
    } else {
        OuterEvalOrder::ValueAndGradient
    };
    // The decrement charges each component of the gradient by the sizes of the terms it was summed
    // from, which only this evaluation carries (#2954). They are taken before its error is looked
    // at, so that a failed evaluation leaves no capture armed.
    crate::estimate::outer_eval_capture::begin_certificate_parts_capture();
    let evaluation = obj.eval_with_order(&result.rho, order);
    let terminal_evidence = super::newton_polish::terminal_certificate_evidence(
        &result.rho,
        polish.as_ref(),
        crate::estimate::outer_eval_capture::take_certificate_evidence(),
    );
    let evaluation = evaluation.map_err(|err| {
        outer_nonconvergence_error(
            context,
            &format!("analytic final-point evaluation failed: {err}"),
            result,
            result.final_grad_norm,
            StationarityStandard::NoComparison,
        )
    })?;
    result.final_parts.clone_from(&terminal_evidence.parts);
    // What the criterion resolves at this value (#3286): its statistical resolution less the
    // value's own band or, where the route declares no size, that band. Every rule below that
    // compares a decrease with the resolution reads this number, and a comparison of two values
    // charges both bands.
    let tau_stat = outer_criterion_resolution(config);
    let point_band =
        super::decrement_bands::outer_value_band(config, evaluation.cost, Some(&terminal_evidence));
    let point_resolution = super::decrement_bands::outer_resolution(tau_stat, point_band);

    let analytic_lane_inner_converged = inner_solve_converged(config.inner_progress.as_ref());
    if !analytic_lane_inner_converged {
        return Err(outer_nonconvergence_error(
            context,
            "terminal analytic evidence was evaluated at a non-converged inner state",
            result,
            None,
            StationarityStandard::NoComparison,
        ));
    }
    layout
        .validate_gradient_len(&evaluation.gradient, "outer certificate gradient")
        .map_err(|err| {
            outer_nonconvergence_error(
                context,
                &format!("malformed analytic final gradient: {err}"),
                result,
                None,
                StationarityStandard::NoComparison,
            )
        })?;
    if !evaluation.cost.is_finite() || evaluation.gradient.iter().any(|value| !value.is_finite()) {
        return Err(outer_nonconvergence_error(
            context,
            "the analytic final-point value or gradient is non-finite",
            result,
            None,
            StationarityStandard::NoComparison,
        ));
    }

    let bounds = outer_model_domain_bounds_template(config, layout.n_params);
    // A strength on its way to infinity stops short of the face, at 29.9938 of 30 (#2299). The rail
    // detector allows for that by its margin, and the projection has to allow for the same one, or
    // the outward pull of a railed coordinate counts as a residual. Only the outward half is
    // removed: a slope that leads back inside stays.
    let rail_projection_bounds = rail_relaxed_bounds(&bounds);
    let grad_norm = evaluation.gradient.dot(&evaluation.gradient).sqrt();
    // The norm is what stationarity is judged by, the vector is what the decrement is taken from.
    let projected_gradient = project_gradient_vector(
        &result.rho,
        &evaluation.gradient,
        Some(&rail_projection_bounds),
    );
    let projected_grad_norm = projected_gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
    // Which coordinates were projected, and against which face (#2514): the box of a temporary
    // active set can differ from the model's, and then two passes print the same point and gradient
    // and judge different residuals. Only the log is capped.
    if log::log_enabled!(log::Level::Debug) {
        const PROJECTION_RECORD_LIMIT: usize = 32;
        let mut active_or_projected = 0usize;
        let mut projection_records = Vec::new();
        for k in 0..result.rho.len() {
            let detector_railed = outer_coordinate_is_railed(&result.rho, k, config);
            let raw = evaluation.gradient[k];
            let projected = projected_gradient[k];
            if detector_railed || raw.to_bits() != projected.to_bits() {
                active_or_projected += 1;
                if projection_records.len() < PROJECTION_RECORD_LIMIT {
                    projection_records.push((
                        k,
                        result.rho[k],
                        bounds.0[k],
                        bounds.1[k],
                        rail_projection_bounds.0[k],
                        rail_projection_bounds.1[k],
                        raw,
                        projected,
                        detector_railed,
                    ));
                }
            }
        }
        if active_or_projected > 0 {
            log::debug!(
                "[CERTIFICATE-PROJECTION] {context}: fidelity={fidelity:?}, active_or_projected={active_or_projected}, records(index,rho,model_lo,model_hi,projection_lo,projection_hi,raw_g,projected_g,detector_railed)={projection_records:?}{}",
                if active_or_projected > projection_records.len() {
                    " (truncated)"
                } else {
                    ""
                },
            );
        }
    }
    // The band of each coordinate from this evaluation's own parts (#2954), with the rule it came
    // from (#2688). The value of the criterion is no scale for it: that grows with the row count
    // and with any offset, and the resolution of the gradient does not (#2613).
    let band_at_point = outer_certificate_band_at(config, &projected_gradient, &terminal_evidence);
    let solver_bound = band_at_point.bound;
    let mut bound_source = band_at_point.source;
    // How the search stopped selects no rule: the bound belongs to the criterion at this point,
    // whichever way led here (#2458). The `σ̂/Δ` of a stalled window is none either, since it
    // bounds the gradient only along the steps the window took (#2817).
    let mut stationarity_bound = solver_bound;
    audit_outer_value_agreement(
        context,
        value_only,
        evaluation.cost,
        result,
        Some(projected_grad_norm),
        StationarityBound::from_ladder(stationarity_bound, bound_source),
        (value_lane_inner_converged, analytic_lane_inner_converged),
    )?;

    // Recorded before the curvature is looked at, so that a refusal there still leaves the value
    // and the gradient on the checkpoint.
    result.final_value = evaluation.cost;
    result.final_grad_norm = Some(projected_grad_norm);
    result.record_measurement_at_rho(evaluation.cost, evaluation.gradient);

    // A screening must not refuse by a stricter standard than the final certificate (#2596). A
    // missing Hessian passes the curvature verdict, but it also withholds the rule that may widen
    // the bound. One search reached its interior optimum with `|Pg|` at 1.4 times the plain band;
    // both interior candidates were refused, and an oversmoothed corner, where the projection
    // leaves no gradient at all, was published at 26 times the criterion.
    //
    // So where the plain band would refuse, the Hessian is asked for, for the bound alone. It
    // reaches neither the curvature verdict nor the rails, and can only turn a refusal into a pass.
    let screening_bound_curvature = if !wants_analytic_hessian
        && capability.hessian.is_analytic()
        && projected_grad_norm > stationarity_bound
    {
        log::debug!(
            "[CERTIFICATE] {context}: screening's first-order band would refuse \
             (|Pg|={projected_grad_norm:.3e} > bound={stationarity_bound:.3e}, rung={}); \
             spending the order-four ladder so this refusal is judged by the SAME \
             stationarity bound the mint applies (#2596)",
            bound_source.label(),
        );
        // Without a usable Hessian the plain band stands, and the candidate is judged by it.
        match obj.eval_with_order(&result.rho, OuterEvalOrder::ValueGradientHessian) {
            Ok(escalated) => match escalated.hessian {
                Some(hessian)
                    if layout
                        .validate_hessian_shape(&hessian, "outer certificate Hessian")
                        .is_ok()
                        && hessian.iter().all(|value| value.is_finite()) =>
                {
                    Some(hessian)
                }
                _ => {
                    log::debug!(
                        "[CERTIFICATE] {context}: the escalated order-four evaluation \
                         supplied no usable curvature; keeping the first-order bound"
                    );
                    None
                }
            },
            Err(error) => {
                log::debug!(
                    "[CERTIFICATE] {context}: the escalated order-four evaluation failed \
                     ({error}); keeping the first-order bound"
                );
                None
            }
        }
    } else {
        None
    };

    let analytic_hessian = if wants_analytic_hessian {
        match evaluation.hessian {
            Some(hessian) => {
                layout
                    .validate_hessian_shape(&hessian, "outer certificate Hessian")
                    .map_err(|err| {
                        outer_nonconvergence_error(
                            context,
                            &format!("malformed analytic final Hessian: {err}"),
                            result,
                            Some(projected_grad_norm),
                            StationarityBound::from_ladder(stationarity_bound, bound_source),
                        )
                    })?;
                if hessian.iter().any(|value| !value.is_finite()) {
                    return Err(outer_nonconvergence_error(
                        context,
                        "the analytic final Hessian contains non-finite entries",
                        result,
                        Some(projected_grad_norm),
                        StationarityBound::from_ladder(stationarity_bound, bound_source),
                    ));
                }
                Some(hessian)
            }
            None => {
                return Err(outer_nonconvergence_error(
                    context,
                    "the objective declared analytic curvature but returned none at the final point",
                    result,
                    Some(projected_grad_norm),
                    StationarityBound::from_ladder(stationarity_bound, bound_source),
                ));
            }
        }
    } else {
        None
    };


    // Whether a gradient above its band still promises a descent is a question of curvature (#2015,
    // #2091, #2249, #2253). The Newton decrement `½gᵀH⁻¹g` answers it: the decrease a second-order
    // step would gain. At or below what the criterion resolves, the point is stationary however the
    // search stopped. As the decrement is quadratic in `‖g‖`, the bound along this gradient is
    // `‖Pg‖·√(resolution/decrement)`. It widens a band and never narrows it; a gradient along a
    // flat direction has a large decrement and stays refused, and an indefinite Hessian is refused
    // by the curvature verdict.
    //
    // Where the route declares its size, the decrement on its rounding bands is the standard itself
    // and may also be tighter than the bands (#2954). A saddle keeps the first-order rules, so that
    // its negative curvature is still tried below.
    //
    // A route without an analytic Hessian is held to the plain band, and the record says
    // `derived_standard=false`. No Hessian is estimated for it here: that would decide by finite
    // differences which fits are certified (#2458, #2901, SPEC 2).
    //
    // The railed coordinates, `ρ` and others alike: on a rail the saturated curvature makes the
    // whole Hessian indefinite, so everything below judges the interior block (#2299).
    let certificate_railed = certificate_railed_coordinates(&result.rho, config);
    // A Hessian that lacks terms bounds nothing.
    let bounding_hessian = analytic_hessian
        .as_ref()
        .or(screening_bound_curvature.as_ref())
        .filter(|_| terminal_evidence.missing_curvature.get().is_none());
    let decrement_decided = bounding_hessian
        .and_then(|hessian| {
            match outer_decrement_verdict(
                config,
                hessian,
                &projected_gradient,
                &certificate_railed,
                evaluation.cost,
                &terminal_evidence,
            ) {
                Ok(decision) => Some(decision),
                Err(reason) => {
                    log::debug!(
                        "[CERTIFICATE] {context}: Newton-decrement verdict not taken: {reason}; \
                         the first-order ladder decides (#2954)"
                    );
                    None
                }
            }
        })
        .and_then(|decision| {
            decrement_stationarity_bound(projected_grad_norm, &decision.verdict)
                .map(|decided| (decision, decided))
        });
    if let Some((decision, (bound, source))) = decrement_decided.as_ref() {
        let verdict = &decision.verdict;
        log::debug!(
            "[CERTIFICATE] {context}: Newton-decrement verdict {verdict:?} (tolerance \
             {:.3e} = max(τ_stat {:.3e} − band_f, band_f), arithmetic-limited {}; band_f = \
             channels {:.3e} + factor {:.3e} + inner residual {:.3e} + quadrature {:.3e}); \
             face {:?}, released \
             {:?}; bound {bound:.3e} (rung {}) replaces {stationarity_bound:.3e} (rung {}) at \
             |Pg|={projected_grad_norm:.3e} (#2954)",
            decision.tolerance.value(),
            decision.tolerance.tau_stat,
            decision.tolerance.arithmetic_limited(),
            decision.objective_band.channels,
            decision.objective_band.factor,
            decision.objective_band.inner_residual,
            decision.objective_band.quadrature,
            decision.face,
            decision.released,
            source.label(),
            bound_source.label(),
        );
        stationarity_bound = *bound;
        bound_source = *source;
    } else if let Some(hessian) = bounding_hessian
        // At the curvature resolution the search's own stop takes its decrement at (#2817), or a
        // slightly negative eigenvalue leaves no factor here and less is certified than the search
        // had stopped on.
        && let Some(predicted_decrease) = newton_predicted_decrease_at_resolution(
            hessian,
            &projected_gradient,
            criterion_curvature_resolution(point_resolution),
        )
        && predicted_decrease.is_finite()
        && predicted_decrease > 0.0
    {
        // The resolution at which the search itself declares a stall.
        let objective_tol = point_resolution;
        let curvature_grad_bound =
            projected_grad_norm * (objective_tol / predicted_decrease).sqrt();
        if curvature_grad_bound.is_finite() && curvature_grad_bound > stationarity_bound {
            let relation = if predicted_decrease <= objective_tol { "≤" } else { ">" };
            log::debug!(
                "[CERTIFICATE] {context}: curvature-scaled flat-valley bound {curvature_grad_bound:.3e} \
                 (|Pg|={projected_grad_norm:.3e}, Newton ½gᵀH⁻¹g={predicted_decrease:.3e} {relation} tol {objective_tol:.3e}) \
                 widened from gradient-band {stationarity_bound:.3e}"
            );
            stationarity_bound = curvature_grad_bound;
            bound_source = StationarityBoundSource::CurvatureResolvability;
        }
    }

    // A decrement the criterion resolves is polished away, railed at a limit model, or refused by
    // name (`newton_polish::polish_the_mint`, #2954). The polish returns `None` where no step along
    // Newton's direction lowers the criterion by more than `band_f`: the criterion then contradicts
    // the decrement, which says nothing about this point, and the first-order rules decide (#3228).
    //
    // A certified point takes the Newton steps it still has (`settle_the_mint`), except the
    // parent's own, which a resumed fit keeps bit by bit (#3002), and the end of a preliminary
    // search. A search that was offered the parent's point and ended elsewhere is an ordinary one.
    let parents_point = config.initial_rho_is_prior_terminal_certificate
        && config.initial_rho.as_ref().is_some_and(|rho| outer_theta_bitwise_eq(rho, &result.rho));
    let certified = decrement_decided.as_ref().and_then(|(decision, _)| match &decision.verdict {
        opt::DecrementVerdict::Certified(evidence) => {
            (evidence.lambda_sq > evidence.band_f && !parents_point && !config.preliminary)
                .then_some(evidence)
        }
        _ => None,
    });
    let mut probes_ran = false;
    if matches!(fidelity, CertificationFidelity::Mint)
        && let Some((decision, _)) = decrement_decided.as_ref()
        && let Some(evidence) = resolvable_decrease_evidence(&decision.verdict).or(certified)
    {
        let inputs = super::newton_polish::MintPolish {
            allow_certify_reseed,
            fidelity,
            // Read again below where the polish certifies nothing (#3228).
            polish: polish.clone(),
            decision,
            evidence,
            cost: evaluation.cost,
            analytic_hessian: &analytic_hessian,
            projected_gradient: &projected_gradient,
            projected_grad_norm,
            bounds: &bounds,
            layout,
            stationarity_bound,
            bound_source,
        };
        let polished = if certified.is_some() {
            let probed = &mut probes_ran;
            super::newton_polish::settle_the_mint(obj, config, context, result, inputs, probed)?
        } else {
            super::newton_polish::polish_the_mint(obj, config, context, result, inputs)?
        };
        if let Some(certificate) = polished {
            return Ok(certificate);
        }
        if certified.is_none() {
            // The decrement's bound lies below `|Pg|` by construction and goes with it.
            stationarity_bound = solver_bound;
            bound_source = band_at_point.source;
        }
    }

    // Always logged: which rule set the bound, at which fidelity and at which exact point (#2458,
    // #2479).
    log::debug!(
        "[CERTIFICATE-BOUND] {context}: fidelity={fidelity:?}, rho={:?}, \
         bound {stationarity_bound:.6e} set by {} (derived_standard={}, \
         |Pg|={projected_grad_norm:.6e}, |g|={grad_norm:.6e}, \
         solver_band={solver_bound:.6e}, cost={:.6e})",
        result.rho.to_vec(),
        bound_source.label(),
        bound_source.is_derived_standard(),
        evaluation.cost,
    );

    // The directions along which the penalty map leaves this criterion exactly constant (#2676).
    // They are read once and go to every curvature test below, so that the certificate and the
    // smoothing correction judge one subspace.
    let criterion_invariance = obj.criterion_invariant_directions(&result.rho);
    if let Some(basis) = criterion_invariance.as_ref() {
        log::debug!(
            "[CERTIFICATE] {context}: deflating {} criterion-invariant direction(s) of {} \
             before the curvature verdict -- their rho-curvature is the chain-rule term \
             `sum_k g_k t_k^2` identically, so its sign measures the gradient code against \
             the Hessian code, not the fit (#2676)",
            basis.ncols(),
            basis.nrows(),
        );
    }
    // The same for the smoothing parameters alone, which `lambdas_railed` counts.
    let railed_lambda_block = certificate_railed_lambdas(&result.rho, layout.rho_dim(), config);

    // Only the decrement bounds how far the criterion is above its minimum, so only it records such
    // a bound (#3331). It does so at the criterion's own rounding too, where that exceeds the
    // statistical resolution and the curvature rule certifies the point: without the bound, a basis
    // there cannot be compared with a larger one and never grows (#3993).
    let at_own_resolution = match (&decrement_decided, analytic_hessian.as_ref()) {
        (None, Some(hessian)) => decrement_at_own_resolution(
            config,
            hessian,
            &projected_gradient,
            &certificate_railed,
            evaluation.cost,
            &terminal_evidence,
        )
        .ok(),
        _ => None,
    };
    let decrement_bound = decrement_decided
        .as_ref()
        .map(|(decision, _)| decision)
        .or(at_own_resolution.as_ref())
        .and_then(|decision| match &decision.verdict {
            // The curvature rule certifies `½λ̂²`, so `λ̂²` may be above the tolerance there.
            opt::DecrementVerdict::Certified(evidence)
            | opt::DecrementVerdict::DecrementAboveTolerance(evidence) => {
                Some(CriterionErrorBound {
                    decrease_left: evidence.lambda_sq + evidence.band_lambda_sq,
                    value_band: decision.objective_band.total(),
                })
            }
            _ => None,
        });
    // An optimum at infinite or no smoothing (#2299, #2337 Theorem 2.1, #2348): the interior is
    // stationary, and every railed coordinate sits on an exponential tail that has reached its
    // limit, so that neither the criterion nor the coefficients would still move by more than the
    // tolerance.
    //
    // Only where a railed coordinate pulls outward, and only with a Hessian. A coordinate that
    // rests near a bound without a slope is an ordinary one.
    let asymptote_objective_tol = point_resolution;
    let rail_outcome = match analytic_hessian.as_ref() {
        Some(hessian) if !certificate_railed.is_empty() && grad_norm > stationarity_bound => {
            Some(try_certify_asymptote_rail(
                obj,
                &AsymptoteRailInputs {
                    rho: &result.rho,
                    projected_gradient: &projected_gradient,
                    railed: &certificate_railed,
                    layout,
                    hessian,
                    bounds: &bounds,
                    stationarity_bound: StationarityBound::from_ladder(stationarity_bound, bound_source),
                    objective_tol: asymptote_objective_tol,
                    context,
                    config,
                },
            )?)
        }
        _ => None,
    };
    // Why the rails were not certified, for the refusal at the end.
    let mut asymptote_rail_note: Option<String> = None;
    probes_ran |= rail_outcome.is_some();
    if let Some(outcome) = rail_outcome {
        match outcome {
            Err(reason) => asymptote_rail_note = Some(reason),
            Ok(minted) => {
                let (interior_projected_grad_norm, effective_interior_bound, rails) = minted;
                // The probes left the evaluator's terminal mode at the last of them, and the fit's
                // assembly compares it with the certified point bit by bit (#2155). What was
                // judged, the interior norm and the rails, stays.
                own_certified_point_again(obj, config, context, result)?;
                // What the free coordinates have left, and what each rail would still gain on the
                // way to its limit. A growing basis is compared with the next one by this bound.
                let criterion_error = decrement_bound.map(|free| CriterionErrorBound {
                    decrease_left: free.decrease_left
                        + rails.iter().map(|rail| rail.value_gap).sum::<f64>(),
                    ..free
                });
                let certificate = OuterCriterionCertificate {
                    stationarity: OuterStationarityCertificate::AsymptoteRail {
                        interior_projected_grad_norm,
                        // The bound that admitted the interior: the plain one, or the wider one of
                        // the interior block's own decrement.
                        bound: effective_interior_bound.value(),
                        rung: effective_interior_bound.rung().into(),
                        rails,
                    },
                    curvature: CurvatureEvidence::Measured { psd: true },
                    lambdas_railed: railed_lambda_block.clone(),
                    railed_facts: railed_coordinate_facts(
                        &result.rho,
                        // All of θ (#2624).
                        &certificate_railed,
                        config,
                    ),
                    newton_polish: None,
                    curvature_floor: None,
                    criterion_error,
                    value_band: Some(point_band),
                };
                result.final_hessian = analytic_hessian;
                result.criterion_certificate = Some(certificate.clone());
                if !certificate.certifies() {
                    return Err(outer_nonconvergence_error(
                        context,
                        &native_certificate_summary(&certificate, config),
                        result,
                        Some(interior_projected_grad_norm),
                        StationarityBound::from_ladder(stationarity_bound, bound_source),
                    ));
                }
                result
                    .termination
                    .certify(OuterConvergedVia::AsymptoteStationary {
                        rails: certificate.stationarity.rails().len(),
                    });
                log::debug!("[CERTIFICATE] {context}: {}", native_certificate_summary(&certificate, config));
                return Ok(certificate);
            }
        }
    }

    let mut certified_projected_grad_norm = projected_grad_norm;
    // Whether the probes below moved coordinates onto the face. What they have left is then bounded
    // across the probe only and not to the minimum, and the value carries no error bound (#3331).
    let mut flatness_moved_face = false;
    if projected_grad_norm > stationarity_bound
        && let Some(hessian) = analytic_hessian.as_ref()
        && certificate_hessian_is_psd_off_railed(
            hessian,
            &certificate_railed,
            criterion_invariance.as_ref(),
        ) == Some(true)
    {
        let n = layout.n_params;
        // A coordinate that has collapsed onto its penalty's null space (λ about 1e12) can keep a
        // gradient that is only the cancellation error of the log-determinant's derivative (#2299).
        // It is the same in every run, and the decrement makes it larger, because the direction is
        // almost flat. So the criterion is asked itself, one e-fold to either side: where it does
        // not move, the component is no slope and leaves the residual. Where it moves, the
        // component stays and the point is refused.
        //
        // Asked only of coordinates without a curvature the arithmetic can resolve: the largest
        // entry of the row is below `√ε·max(max|H_ii|, 1)`, the margin by which the definiteness
        // test tells curvature from rounding.
        let max_diag = (0..n).fold(0.0_f64, |acc, j| acc.max(hessian[[j, j]].abs()));
        let null_curvature_threshold = f64::EPSILON.sqrt() * max_diag.max(1.0);
        // A probe compares two values and charges both their bands (#3286).
        let objective_tol = point_resolution;
        let probe_tol = |probe: f64| {
            super::decrement_bands::outer_resolution(
                tau_stat,
                point_band + super::decrement_bands::value_representation_band(probe),
            )
        };
        // Together the two probes span a factor of e² in λ, over which no real slope can hide.
        const LARGE_STEP_DELTA: f64 = 1.0;
        let mut saturated_flat: Vec<usize> = Vec::new();
        let mut probe_reports: Vec<String> = Vec::new();
        let mut probed_any = false;
        let mut probe_failed = false;
        for k in 0..n {
            let row_inf = (0..n).fold(0.0_f64, |acc, j| acc.max(hessian[[k, j]].abs()));
            // Only a flat coordinate with a gradient can be why `|Pg|` exceeds the band.
            if row_inf > null_curvature_threshold || projected_gradient[k] == 0.0 {
                continue;
            }
            let mut plus = result.rho.clone();
            plus[k] += LARGE_STEP_DELTA;
            let mut minus = result.rho.clone();
            minus[k] -= LARGE_STEP_DELTA;
            probed_any = true;
            let (Ok(cost_plus), Ok(cost_minus)) = (obj.eval_cost(&plus), obj.eval_cost(&minus))
            else {
                // A failed probe is no evidence of flatness.
                probe_failed = true;
                break;
            };
            if !cost_plus.is_finite() || !cost_minus.is_finite() {
                probe_failed = true;
                break;
            }
            let up = (cost_plus - evaluation.cost).abs();
            let down = (cost_minus - evaluation.cost).abs();
            if up <= probe_tol(cost_plus) && down <= probe_tol(cost_minus) {
                saturated_flat.push(k);
                probe_reports.push(format!(
                    "k={} |ΔV|+={up:.3e} |ΔV|-={down:.3e}",
                    native_coordinate(config.native_coordinate_order.as_deref(), k)
                ));
            }
        }
        if !probe_failed && !saturated_flat.is_empty() {
            flatness_moved_face = true;
            let reduced_sq = (0..n)
                .filter(|k| !saturated_flat.contains(k))
                .map(|k| projected_gradient[k] * projected_gradient[k])
                .sum::<f64>();
            certified_projected_grad_norm = reduced_sq.sqrt();
            let flat_list = saturated_flat
                .iter()
                .map(|&k| native_coordinate(config.native_coordinate_order.as_deref(), k).to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let probe_summary = probe_reports.join("; ");
            log::debug!(
                "[CERTIFICATE] {context}: large-step flatness certificate classified \
                 coordinate(s) [{flat_list}] saturated-flat (curvature row ≤ \
                 {null_curvature_threshold:.3e}, probed Δ=±{LARGE_STEP_DELTA} with \
                 {probe_summary}, cost-flat to tol {objective_tol:.3e}); projected \
                 gradient reduced from {projected_grad_norm:.3e} to \
                 {certified_projected_grad_norm:.3e}"
            );
            // The flat coordinates join the face, and the decrement is taken again on the rest
            // (#2954).
            if decrement_decided.is_some() {
                let mut face = certificate_railed.clone();
                let mut reduced = projected_gradient.clone();
                for &k in &saturated_flat {
                    reduced[k] = 0.0;
                    face.push(k);
                }
                if let Ok(decision) = outer_decrement_verdict(
                    config,
                    hessian,
                    &reduced,
                    &face,
                    evaluation.cost,
                    &terminal_evidence,
                ) && let Some((bound, source)) =
                    decrement_stationarity_bound(certified_projected_grad_norm, &decision.verdict)
                {
                    let verdict = &decision.verdict;
                    log::debug!(
                        "[CERTIFICATE] {context}: Newton-decrement verdict {verdict:?} with the \
                         saturated-flat coordinate(s) on the face; bound {bound:.3e} (rung {}) at \
                         |Pg|={certified_projected_grad_norm:.3e} (#2954)",
                        source.label(),
                    );
                    stationarity_bound = bound;
                    bound_source = source;
                }
            }
        }
        // The probes moved the objective off the certified point.
        if probed_any {
            obj.eval_cost(&result.rho).map_err(|err| {
                outer_nonconvergence_error(
                    context,
                    &format!(
                        "failed to restore the objective to the certified point after \
                         flatness probing: {err}"
                    ),
                    result,
                    Some(certified_projected_grad_norm),
                    StationarityBound::from_ladder(stationarity_bound, bound_source),
                )
            })?;
        }
    }

    let mut certificate = OuterCriterionCertificate {
        stationarity: OuterStationarityCertificate::AnalyticGradient {
            grad_norm,
            projected_grad_norm: certified_projected_grad_norm,
            bound: stationarity_bound,
            rung: bound_source.provenance().into(),
        },
        // As measured, without the floor.
        curvature: match analytic_hessian.as_ref() {
            Some(hessian) => CurvatureEvidence::from_measurement(
                certificate_hessian_is_psd_off_railed(
                    hessian,
                    &certificate_railed,
                    criterion_invariance.as_ref(),
                ),
            ),
            // A screening asked for no Hessian; at the end there is none to ask for (#2561).
            None if matches!(fidelity, CertificationFidelity::Screening) => {
                CurvatureEvidence::NotSpent
            }
            None => CurvatureEvidence::NotAvailable,
        },
        lambdas_railed: railed_lambda_block.clone(),
        // All of θ, on which the curvature was judged: a railed ψ can be the only coordinate that
        // carries a gradient (#2624).
        railed_facts: railed_coordinate_facts(&result.rho, &certificate_railed, config),
        // The Newton steps taken before this verdict, with `λ̂²` at the judged point (#2954).
        newton_polish: polish.map(|walk| walk.record).map(|mut record| {
            if let Some((decision, _)) = decrement_decided.as_ref()
                && let opt::DecrementVerdict::Certified(evidence) = &decision.verdict
            {
                record.lambda_sq_after = evidence.lambda_sq;
            }
            record
        }),
        curvature_floor: analytic_hessian.as_ref().and_then(|hessian| {
            interior_curvature_floor_clearance(
                hessian,
                &certificate_railed,
                &projected_gradient,
                criterion_invariance.as_ref(),
            )
        }),
        criterion_error: decrement_bound.filter(|_| !flatness_moved_face),
        value_band: Some(point_band),
    };
    // A refused candidate stays as a checkpoint and carries what was measured at it.
    result.final_hessian = analytic_hessian;
    result.criterion_certificate = Some(certificate.clone());
    // A caller's demand for a measured curvature is one on the end of the search, not on a
    // candidate that was asked for none.
    let mut curvature_requirement_met =
        certificate_meets_curvature_requirement(&certificate, config.require_measured_psd, fidelity);
    // A negative curvature is tried on the criterion before it refuses anything (#2612). The matrix
    // can be wrong and not only imprecise: one had `λ_min = −1721.5` where the criterion's
    // curvature along that eigenvector was +121.6 (#2665). A step that descends confirms the saddle
    // and gives the point to start again from. If none does, over the whole range where the matrix
    // predicts a decrease that can be resolved, the matrix is contradicted.
    //
    // The trial is a measurement and always made. Only starting again is limited to once
    // (`allow_certify_reseed`).
    let strict_curvature_refused =
        config.require_measured_psd && certificate.hessian_psd() == Some(false);
    // The floor takes a negative entry for the rounding residue `λV_λ = g`. A genuine `e^{−ρ}` tail
    // has `H_kk = −g_k` too: one point was published with `H₁₁ = −g₁ = −7.27e-6` at a resolution of
    // 1.3e-7, and the criterion still fell from there (#2627). So an entry beyond the resolution is
    // tried like a refused curvature.
    let floor_cleared_resolvable_negative = matches!(
        certificate.curvature,
        CurvatureEvidence::Measured { psd: false }
    ) && certificate.curvature_floor.is_some_and(|clearance| {
        clearance.cleared && clearance.interior_min_eigenvalue < -clearance.decided_at_resolution
    });
    result.saddle_escape_reseed = None;
    let mut criterion_descends = false;
    if certificate.is_stationary()
        && (!certificate.curvature_not_refused()
            || strict_curvature_refused
            || floor_cleared_resolvable_negative)
        && let Some(hessian) = result.final_hessian.clone()
        && let Some(gradient) = result.final_gradient().cloned()
    {
        let saddle_rho = result.rho.clone();
        let baseline_cost = result.final_value;
        // Rails stay fixed on the face the curvature was judged on (#2155). The list of railed
        // strengths alone would let a railed ψ step out of its box.
        let adjudication = adjudicate_negative_curvature(
            obj,
            &saddle_rho,
            &gradient,
            &hessian,
            &certificate_railed,
            criterion_invariance.as_ref(),
            baseline_cost,
            asymptote_objective_tol,
            &bounds,
            context,
        );
        // Decided without a trial (#3036).
        probes_ran |= !matches!(adjudication, SaddleAdjudication::Unresolvable { .. });
        match adjudication {
            SaddleAdjudication::Descended(point) => {
                criterion_descends = true;
                // The direction is not indistinguishable from zero after all: the floor goes, and
                // the negative curvature refuses.
                if floor_cleared_resolvable_negative {
                    certificate.curvature_floor = None;
                    result.criterion_certificate = Some(certificate.clone());
                }
                if allow_certify_reseed {
                    result.saddle_escape_reseed = Some(point);
                } else {
                    log::debug!(
                        "[CERTIFICATE] {context}: the criterion CONFIRMS the reported negative \
                         curvature (a feasible trial along its eigenvector lowers the objective \
                         by more than the criterion's resolution), and the one-shot escape \
                         reseed has already been spent on this fit. The refusal that follows is \
                         a measured saddle, not an unmeasured one (#2612)."
                    );
                }
            }
            SaddleAdjudication::Contradicted {
                probed,
                smallest_step,
                predicted_at_smallest,
                objective_resolution,
                best_seen_cost,
            } => {
                log::debug!(
                    "[CERTIFICATE] {context}: WITHDRAWING the curvature verdict — {probed} \
                     evaluated trial(s) down to step {smallest_step:.3e}, where the claim's own \
                     predicted decrease {predicted_at_smallest:.3e} reaches the criterion's \
                     resolution {objective_resolution:.3e}; best cost seen {best_seen_cost:.9e} \
                     never fell below the checkpoint. The certificate records \
                     `criterion-contradicted`, NOT a PSD claim (#2612)."
                );
                // Withdrawn and not inverted: nothing here shows a minimum. The floor's numbers go
                // with it, since they describe the matrix that was just contradicted (#2550).
                certificate.curvature = CurvatureEvidence::CriterionContradicted;
                certificate.curvature_floor = None;
                result.criterion_certificate = Some(certificate.clone());
                curvature_requirement_met = certificate_meets_curvature_requirement(
                    &certificate,
                    config.require_measured_psd,
                    fidelity,
                );
            }
            SaddleAdjudication::Unresolvable {
                lambda_min,
                predicted_at_largest,
                objective_resolution,
            } => {
                log::debug!(
                    "[CERTIFICATE] {context}: WITHDRAWING the curvature verdict — \
                     lambda_min={lambda_min:.6e} predicts at most {predicted_at_largest:.3e} at \
                     the adjudication's largest step, which the criterion's resolution \
                     {objective_resolution:.3e} does not resolve. The certificate records \
                     `criterion-unresolvable`, NOT a PSD claim (#3036)."
                );
                // Withdrawn like a contradicted one.
                certificate.curvature = CurvatureEvidence::CriterionUnresolvable;
                certificate.curvature_floor = None;
                // The withdrawal bounds the decrease that is left (#3331, #3993): the Newton
                // decrease along the directions the criterion resolves, and `predicted_at_largest`
                // along the one it does not. An indefinite matrix has no decrement verdict, and
                // without this bound the point could be compared with no other: a default `s(x)`
                // behind an outlier stopped refining its knots at a flat fit with two degrees of
                // freedom.
                if certificate.criterion_error.is_none()
                    && let Some(resolved) = newton_predicted_decrease_at_resolution(
                        &hessian,
                        &projected_gradient,
                        criterion_curvature_resolution(point_resolution),
                    )
                    && resolved.is_finite()
                    && resolved >= 0.0
                    && predicted_at_largest.is_finite()
                    && point_band.is_finite()
                {
                    certificate.criterion_error = Some(CriterionErrorBound {
                        decrease_left: resolved + predicted_at_largest,
                        value_band: point_band,
                    });
                }
                result.criterion_certificate = Some(certificate.clone());
                curvature_requirement_met = certificate_meets_curvature_requirement(
                    &certificate,
                    config.require_measured_psd,
                    fidelity,
                );
            }
            SaddleAdjudication::Declined(reason) => {
                log::debug!("[CERTIFICATE] {context}: saddle escape declined -- {reason}");
            }
        }
    }
    if !criterion_descends
        && super::decrement_bands::withhold_unchecked_curvature(
            context,
            &terminal_evidence,
            &mut certificate,
        )
    {
        result.criterion_certificate = Some(certificate.clone());
        curvature_requirement_met = certificate_meets_curvature_requirement(
            &certificate,
            config.require_measured_psd,
            fidelity,
        );
    }
    if !certificate.certifies() || !curvature_requirement_met {
        // Where to start again belongs to this point, not to one that was certified before (#2392).
        result.wrong_rail_reseed = None;
        result.active_set_reseed = None;
        // A stationary point refused for its curvature without a trial: say what was missing for
        // one, so that the refusal is not read as proof that nothing lower exists (#2665).
        if certificate.is_stationary()
            && (!certificate.curvature_not_refused() || strict_curvature_refused)
        {
            let escape_blocker = if result.final_hessian.is_none() {
                Some("final_hessian=None (no terminal Hessian retained on this route)")
            } else if result.final_measurement.is_none() {
                Some("final_measurement=None (no terminal gradient retained on this route)")
            } else {
                None
            };
            if let Some(reason) = escape_blocker {
                log::debug!(
                    "[CERTIFICATE] {context}: negative-curvature saddle escape NOT ATTEMPTED at a \
                     first-order-stationary point that is being refused for curvature \
                     (hessian_psd={:?}, require_measured_psd={}); blocked by {reason}. The \
                     refusal that follows is therefore not evidence that no escape exists — \
                     the remedy was never run (#2665).",
                    certificate.hessian_psd(),
                    config.require_measured_psd,
                );
            }
        }
        // Where to start again from a railed point (#2392), once:
        // - on the wrong rail: the criterion falls along the tails of the railed coordinates
        //   (`flat_tail`), and the lowest state of that walk is the start. A true rail rises inward
        //   and stays;
        // - with the rails frozen: the interior is not stationary, because a railed coordinate's
        //   ill-conditioned row spoils the joint step. The interior is searched alone, and the
        //   point it finds is certified in the original box.
        //
        // The first comes first: a wrong rail is never frozen.
        if allow_certify_reseed && !certificate_railed.is_empty() {
            let (lower, upper) = &bounds;
            let walk =
                super::flat_tail::walk_tails(obj, config, context, result, Some(&certificate_railed));
            if let FlatTail::Falls { rho, .. } = walk {
                result.wrong_rail_reseed = Some(rho);
            } else if let Some(hessian) = result.final_hessian.as_ref() {
                // Freezing takes a Hessian, to show that the interior has something left. Leaving a
                // wrong rail does not, so that a search on gradients alone recovers too.
                let interior_indices =
                    interior_face_indices(&projected_gradient, &certificate_railed);
                let interior_not_stationary = !interior_indices.is_empty()
                    && certify_interior_stationarity(
                        &projected_gradient,
                        &hessian,
                        &interior_indices,
                        StationarityBound::from_ladder(stationarity_bound, bound_source),
                        asymptote_objective_tol,
                    )
                    .is_err();
                if interior_not_stationary {
                    let mut froz_lower = lower.clone();
                    let mut froz_upper = upper.clone();
                    let mut reseed = result.rho.clone();
                    let mut froze_any = false;
                    for &k in certificate_railed.iter() {
                        if k >= reseed.len() {
                            continue;
                        }
                        // Only a coordinate whose projected gradient is zero is held by its bound
                        // (#2454). Near the bound with a slope that leads inside, it is interior,
                        // and freezing it would pin the very descent that is missing: a Matérn ψ
                        // that started on the edge of its box stayed there for 26 iterations with a
                        // slope of −4.3, while the rest converged around it.
                        //
                        // It has to be decided here: the search starts again only once, and a
                        // frozen coordinate comes off its bound afterwards only where the criterion
                        // falls inward.
                        if projected_gradient
                            .get(k)
                            .is_some_and(|component| *component != 0.0)
                        {
                            log::debug!(
                                "[ACTIVE-SET] {context}: coordinate {} is within the rail \
                                 margin of its bound but its projected gradient is \
                                 {:.6e} (feasible descent remains), so it is INTERIOR and \
                                 stays free rather than being frozen (#2454)",
                                native_coordinate(config.native_coordinate_order.as_deref(), k),
                                projected_gradient[k],
                            );
                            continue;
                        }
                        let rail = if (upper[k] - reseed[k]).abs() <= (reseed[k] - lower[k]).abs() {
                            upper[k]
                        } else {
                            lower[k]
                        };
                        reseed[k] = rail;
                        froz_lower[k] = rail;
                        froz_upper[k] = rail;
                        froze_any = true;
                    }
                    if froze_any {
                        result.active_set_reseed = Some(ActiveSetReseed {
                            rho: reseed,
                            bounds: (froz_lower, froz_upper),
                        });
                    }
                }
            }
        }
        // The refusal says which part of the certificate refused.
        let mut summary = native_certificate_summary(&certificate, config);
        // Which coordinates carry `|Pg|`: a railed one points to the projection, an interior one to
        // the search. Listed by size, until what is left of the squared norm is below its own
        // rounding, `p·ε` for a sum of `p` squares (#3321).
        {
            let squared_norm: f64 = projected_gradient.iter().map(|g| g * g).sum();
            if squared_norm > 0.0 {
                let unresolved = projected_gradient.len() as f64 * f64::EPSILON * squared_norm;
                let mut order: Vec<usize> = (0..projected_gradient.len()).collect();
                order.sort_by(|&a, &b| {
                    projected_gradient[b]
                        .abs()
                        .total_cmp(&projected_gradient[a].abs())
                });
                let mut accounted = 0.0_f64;
                let mut carriers: Vec<String> = Vec::new();
                for k in order {
                    if squared_norm - accounted <= unresolved {
                        break;
                    }
                    accounted += projected_gradient[k] * projected_gradient[k];
                    carriers.push(format!(
                        "#{} theta={:.4e} Pg={:.3e}",
                        native_coordinate(config.native_coordinate_order.as_deref(), k),
                        result.rho[k],
                        projected_gradient[k]
                    ));
                }
                summary = format!("{summary}; |Pg| carriers: [{}]", carriers.join(", "));
            }
        }
        if !curvature_requirement_met {
            // Two opposite grounds (#2641): the curvature was measured and is indefinite, a verdict
            // about the point, or it was never measured and there is none. The second is a
            // contradiction in the configuration where the problem demands a measured curvature and
            // declares no Hessian. No search can satisfy that.
            let detail = match certificate.hessian_psd() {
                Some(false) => "this objective requires a positive-semidefinite analytic Hessian \
                     at the selected local minimum, and the Hessian measured HERE is indefinite \
                     (`hessian_psd=no`) — a curvature verdict about this point, not a missing \
                     measurement"
                    .to_string(),
                _ if !capability.hessian.is_analytic() => format!(
                    "this objective requires a MEASURED positive-semidefinite analytic Hessian at \
                     the selected local minimum, but the problem declared \
                     `{:?}`, so no Hessian was ever evaluated and `hessian_psd` is \
                     unavailable. CONFIGURATION CONTRADICTION: the same outer problem both \
                     suppressed the analytic Hessian and required a measured one. No optimizer \
                     result can satisfy this — fix the construction (declare the Hessian, at \
                     least for the terminal certification evaluation) rather than the search",
                    capability.hessian
                ),
                _ => "this objective requires a MEASURED positive-semidefinite analytic Hessian \
                     at the selected local minimum. The Hessian is declared available, yet none \
                     was materialized at certification, so `hessian_psd` is unavailable and NO \
                     curvature verdict has been reached about this point"
                    .to_string(),
            };
            summary = format!("{summary}; {detail}");
        }
        // `railed=[…]` lists strengths only. A railed κ or ψ, whose pull the projection removed, is
        // named here, or nothing explains where `|g|` went (#979).
        if certificate_railed.len() != railed_lambda_block.len() {
            summary = format!(
                "{summary}; outer coordinates railed (theta-wide, incl. non-rho blocks): \
                 {certificate_railed:?}"
            );
        }
        // The box each rail was tested against (#2465).
        if !certificate_railed.is_empty() {
            summary = format!(
                "{summary}; rail tests: [{}]",
                rail_test_summary(&result.rho, &certificate_railed, config)
            );
        }
        // A search with frozen coordinates reports a `|g|` over the free ones, and `|Pg|` here is
        // over all of θ (#2454, #2465). Side by side, 1.0e-4 and 4.3 read as a contradiction.
        if let Some((search_lower, search_upper)) = config.search_bounds_override.as_ref() {
            let pinned: Vec<usize> = (0..search_lower.len().min(search_upper.len()))
                .filter(|&k| search_lower[k] == search_upper[k])
                .collect();
            if !pinned.is_empty() {
                let pinned = native_coordinates(config.native_coordinate_order.as_deref(), &pinned);
                summary = format!(
                    "{summary}; NOTE the run that produced this point searched a REDUCED box \
                     with coordinate(s) {pinned:?} pinned (active-set reduction), so the \
                     solver-provenance |g| below ranges over the FREE coordinates only and is \
                     NOT comparable with the |Pg| above, which ranges over all of theta under \
                     the model domain"
                );
            }
        }
        if let Some(note) = asymptote_rail_note {
            summary = format!("{summary}; asymptote-rail declined: {note}");
        }
        if let Some(two_solutions) = terminal_evidence.likelier_optimum.as_ref() {
            summary = format!("{summary}; {two_solutions}");
        }
        return Err(outer_nonconvergence_error(
            context,
            &summary,
            result,
            Some(certified_projected_grad_norm),
            StationarityBound::from_ladder(stationarity_bound, bound_source),
        ));
    }

    // Probes ran, also those of a rail that was then declined, and the evaluator's terminal mode is
    // at the last of them (#2155). What was judged stays as measured.
    if probes_ran {
        own_certified_point_again(obj, config, context, result)?;
    }
    // By which band the point is stationary: the search's own, or only the wider one of a flat
    // criterion (#2235, #2241).
    let via = if certified_projected_grad_norm <= solver_bound {
        OuterConvergedVia::GradientStationary
    } else {
        OuterConvergedVia::CriterionFlat {
            residual_grad_norm: certified_projected_grad_norm,
            certificate_bound: stationarity_bound,
        }
    };
    result.termination.certify(via);
    log::debug!("[CERTIFICATE] {context}: {}", native_certificate_summary(&certificate, config));
    Ok(certificate)
}

/// What [`try_certify_asymptote_rail`] reads.
struct AsymptoteRailInputs<'a> {
    rho: &'a Array1<f64>,
    projected_gradient: &'a Array1<f64>,
    railed: &'a [usize],
    /// Which slots of `rho` carry `log λ`, and so a tail ([`tail_law_coordinates`]).
    layout: OuterThetaLayout,
    hessian: &'a Array2<f64>,
    bounds: &'a (Array1<f64>, Array1<f64>),
    /// The bound the full problem was judged by, with its rule. One that is a size of a gradient
    /// holds on the face too. One derived from a curvature is replaced by the interior block's own,
    /// and the certificate or the refusal names that one (#2458, #2559).
    stationarity_bound: StationarityBound,
    /// What the criterion resolves. The interior block's decrement is judged against it, and a rail
    /// is certified only once running on to its limit would gain less.
    objective_tol: f64,
    context: &'a str,
    /// For the native names of the coordinates (#2817) and the problem size behind the probes'
    /// rounding bands ([`outer_coordinate_bands`], #3565).
    config: &'a OuterConfig,
}

impl AsymptoteRailInputs<'_> {
    /// The run's map to native coordinates (#2817).
    fn native_order(&self) -> Option<&[usize]> {
        self.config.native_coordinate_order.as_deref()
    }

    /// The railed coordinates that are a `log λ`, and the others (#2453).
    ///
    /// Both leave the interior. Only for a `log λ` is `ĉ = ∓e^{±ρ}·∂V/∂ρ` a law of the tail, so
    /// only those have to show one. The bound of any other coordinate is attained, and the outward
    /// slope that the projection removed is its whole first-order certificate.
    fn tail_law_coordinates(&self) -> (Vec<usize>, Vec<usize>) {
        self.railed
            .iter()
            .copied()
            .partition(|&k| self.layout.coordinate_is_log_smoothing(k))
    }
}

/// Certify an optimum on the rails (#2348): the interior is stationary on its own and its curvature
/// is that of a minimum, and every railed coordinate is within the criterion's resolution of its
/// limit.
///
/// The inner `Err` says why not, and the caller goes on without the rails. The outer one is an
/// objective that cannot be put back at the certified point after probing.
fn try_certify_asymptote_rail(
    obj: &mut dyn OuterObjective,
    inputs: &AsymptoteRailInputs<'_>,
) -> Result<Result<(f64, StationarityBound, Vec<RailCoordinate>), String>, EstimationError> {
    let rho = inputs.rho;
    let projected_gradient = inputs.projected_gradient;
    let railed = inputs.railed;
    // The rails say nothing about the interior, which has to be stationary on its own.
    let interior_indices = interior_face_indices(projected_gradient, railed);
    let (interior_projected_grad_norm, effective_interior_bound) =
        match certify_interior_stationarity(
            projected_gradient,
            inputs.hessian,
            &interior_indices,
            inputs.stationarity_bound,
            inputs.objective_tol,
        ) {
            Ok(certified) => certified,
            Err(reason) => return Ok(Err(reason)),
        };
    // The railed direction may be indefinite, the interior may not. The invariant directions stay
    // out here as in the ordinary verdict, or the two would disagree about one matrix (#2676).
    let criterion_invariance = obj.criterion_invariant_directions(rho);
    if certificate_hessian_is_psd_off_railed_above_gradient_floor(
        inputs.hessian,
        railed,
        projected_gradient,
        criterion_invariance.as_ref(),
    ) != Some(true)
    {
        return Ok(Err("interior Hessian sub-block is not PSD".to_string()));
    }
    let (lower, upper) = inputs.bounds;

    // A railed ψ has no asymptote. Its outward slope certifies it (#2453).
    let (tail_railed, box_railed) = inputs.tail_law_coordinates();
    if tail_railed.is_empty() {
        return Ok(Err(format!(
            "no railed coordinate parameterizes log λ; {} bound-active ψ coordinate(s) {:?} carry \
             no exponential tail to certify",
            box_railed.len(),
            native_coordinates(inputs.native_order(), &box_railed),
        )));
    }
    if !box_railed.is_empty() {
        log::debug!(
            "[CERTIFICATE] {}: {} bound-active ψ coordinate(s) {:?} held out of the tail law \
             (their box endpoints are attainable, so complementarity certifies them); tail law \
             runs on log-λ coordinate(s) {:?}",
            inputs.context,
            box_railed.len(),
            native_coordinates(inputs.native_order(), &box_railed),
            native_coordinates(inputs.native_order(), &tail_railed),
        );
    }

    // The nearer end of the box: `Upper` is λ → ∞, where the penalty pins the model, `Lower` is λ →
    // 0, where it leaves it. The two limits have different laws, and a face is proven at one end
    // only.
    let mut upper_face: Vec<usize> = Vec::with_capacity(tail_railed.len());
    let mut lower_face: Vec<usize> = Vec::new();
    for &k in tail_railed.iter() {
        if k >= rho.len() || k >= lower.len() || k >= upper.len() {
            return Ok(Err(format!(
                "railed coordinate {} outside the box layout",
                native_coordinate(inputs.native_order(), k)
            )));
        }
        if (upper[k] - rho[k]).abs() <= (rho[k] - lower[k]).abs() {
            upper_face.push(k);
        } else {
            lower_face.push(k);
        }
    }

    // At λ → 0 the criterion is analytic in λ where the design covers the penalty's range, so the
    // signs of the slopes `∂V/∂λ_j` prove the face (#2348). Nothing is measured here: a coordinate
    // the law refuses is on a barrier, an exact fit or outside the closed form, and no tail makes a
    // minimum of that.
    if !lower_face.is_empty() {
        if !upper_face.is_empty() {
            return Ok(Err(format!(
                "the face spans both ends of the box: coordinate(s) {:?} rail at λ → ∞ and {:?} \
                 at λ → 0, and no closed form expands the criterion jointly at that corner",
                native_coordinates(inputs.native_order(), &upper_face),
                native_coordinates(inputs.native_order(), &lower_face),
            )));
        }
        return match try_certify_zero_smoothing_face_analytically(
            obj,
            inputs,
            &lower_face,
        )? {
            Ok((rails, proof)) => {
                log::debug!(
                    "[CERTIFICATE] {}: analytic λ=0 face proof on {} coordinate(s): binding \
                     slope c'={:.6e} > band {:.3e}, remaining value gap {:.3e}, estimand \
                     travel {:.3e}",
                    inputs.context,
                    rails.len(),
                    proof.statistic,
                    proof.band,
                    proof.value_gap,
                    proof.estimand_travel,
                );
                Ok(Ok((
                    interior_projected_grad_norm,
                    effective_interior_bound,
                    rails,
                )))
            }
            Err(reason) => Ok(Err(reason)),
        };
    }

    // At λ → ∞ the limit itself is formed: the fit restricted to the penalties' null space, and the
    // first-order form of the determinants and traces there (#2348). It proves the whole face
    // against every way of leaving it: by the form's positive definiteness; where the released
    // ranges are independent (`Σ rank A_j = q`, every single-penalty face), by `c_j > τ_j`; and
    // where they overlap, by a lower bound over the whole release simplex. A measured tail speaks
    // for one coordinate along one ray, and asks for derivatives exactly where the determinants
    // cancel, so it serves only where the limit cannot be formed or proves nothing.
    match try_certify_face_analytically(obj, inputs, &upper_face)? {
        Ok((rails, proof)) => {
            log::debug!(
                "[CERTIFICATE] {}: analytic λ=∞ face proof on {} coordinate(s) via {:?}: \
                 statistic {:.6e} > band {:.3e}, joint pencil ĉ={:.6e}, remaining value gap \
                 {:.3e}, estimand travel {:.3e}",
                inputs.context,
                rails.len(),
                proof.route,
                proof.statistic,
                proof.band,
                proof.joint_tail_constant,
                proof.value_gap,
                proof.estimand_travel,
            );
            return Ok(Ok((
                interior_projected_grad_norm,
                effective_interior_bound,
                rails,
            )));
        }
        Err(reason) => log::debug!(
            "[CERTIFICATE] {}: analytic λ=∞ face proof declined ({reason}); measuring the tail \
             instead",
            inputs.context,
        ),
    }

    let mut rails: Vec<RailCoordinate> = Vec::new();
    let mut decline: Option<String> = None;
    let mut probed_any = false;
    for &k in upper_face.iter() {
        probed_any = true;
        match build_and_assess_rail_coordinate(
            obj,
            rho,
            k,
            AsymptoteSide::Upper,
            inputs.config,
            inputs.objective_tol,
            (lower[k], upper[k]),
        )? {
            Ok(rail) => rails.push(rail),
            Err(reason) => {
                decline = Some(reason);
                break;
            }
        }
    }

    // The probes moved the inner solve away from the certified point.
    if probed_any {
        obj.eval_cost(rho).map_err(|err| {
            EstimationError::RemlOptimizationFailed(format!(
                "{}: failed to restore the objective to the certified point after \
                 asymptote-rail probing: {err}",
                inputs.context
            ))
        })?;
    }

    if let Some(reason) = decline {
        return Ok(Err(reason));
    }
    if rails.is_empty() {
        return Ok(Err(
            "no railed coordinate produced a certifiable tail".to_string()
        ));
    }
    Ok(Ok((
        interior_projected_grad_norm,
        effective_interior_bound,
        rails,
    )))
}

/// Prove a face at λ → ∞ from the objective's own limit (#2348), or say why not.
///
/// No value is spent on it. That the closed form expands the criterion that is minimized is tested
/// beside `RemlState::rail_face_limit`.
fn try_certify_face_analytically(
    obj: &mut dyn OuterObjective,
    inputs: &AsymptoteRailInputs<'_>,
    upper_face: &[usize],
) -> Result<Result<(Vec<RailCoordinate>, RailFaceProof), String>, EstimationError> {
    // Which of the two it is matters to the reader: another closed form may cover the first.
    let limit = match obj.rail_face_limit(inputs.rho, upper_face)? {
        RailFaceLimitOutcome::Available(limit) => *limit,
        RailFaceLimitOutcome::OutsideClosedForm { reason } => {
            return Ok(Err(format!("outside the analytic closed form: {reason}")));
        }
        RailFaceLimitOutcome::FaceUnavailable { reason } => {
            return Ok(Err(format!("the λ=∞ face is unavailable: {reason}")));
        }
    };
    let proof = match certify_rail_face(&limit) {
        RailFaceVerdict::Certified(proof) => proof,
        RailFaceVerdict::Refused { reason } => return Ok(Err(reason)),
    };
    // An optimal limit does not make this fit the limit. What is left on the way there,
    // `V(ρ̂) − V_∞`, has to be below what the data resolve, as for a measured tail. A tolerance on
    // the coefficients would be a chosen number (#3565).
    if !(proof.value_gap <= inputs.objective_tol) {
        return Ok(Err(format!(
            "λ=∞ face proven, but the shipped fit has not reached it: remaining value gap \
             {:.3e} > criterion resolution {:.3e}",
            proof.value_gap, inputs.objective_tol
        )));
    }
    let rails: Vec<RailCoordinate> = limit
        .face
        .iter()
        .zip(limit.face_rho.iter())
        .zip(proof.tail_constants.iter())
        .map(|((&index, &rho_k), &tail_constant)| RailCoordinate {
            index,
            side: AsymptoteSide::Upper,
            tail_constant,
            // The tail law's own gap `c_k·e^{−ρ_k}`. A coordinate that the rest of the face pins
            // already has `c_k = 0`: releasing it does not move the criterion.
            value_gap: tail_constant * (-rho_k).exp(),
            estimand_travel_bound: proof.estimand_travel,
            // The rounding of the assembled form, not that of a difference.
            evidence: RailTailEvidence::AnalyticFaceProof {
                route: proof.route,
                statistic: proof.statistic,
                band: proof.band,
            },
        })
        .collect();
    Ok(Ok((rails, proof)))
}

/// Prove a face at λ → 0 from the criterion's slopes there, each beyond its rounding (#2348), or
/// say why not. As at the other end no value is spent, and the law is tested beside
/// `RemlState::zero_smoothing_face`.
fn try_certify_zero_smoothing_face_analytically(
    obj: &mut dyn OuterObjective,
    inputs: &AsymptoteRailInputs<'_>,
    lower_face: &[usize],
) -> Result<Result<(Vec<RailCoordinate>, ZeroSmoothingProof), String>, EstimationError> {
    let law = match obj.zero_smoothing_face(inputs.rho, lower_face)? {
        ZeroSmoothingFaceOutcome::Available(law) => *law,
        ZeroSmoothingFaceOutcome::OutsideClosedForm { reason } => {
            return Ok(Err(format!(
                "outside the zero-smoothing closed form: {reason}"
            )));
        }
        ZeroSmoothingFaceOutcome::FaceUnavailable { reason } => {
            return Ok(Err(format!("the λ=0 face is unavailable: {reason}")));
        }
    };
    let proof = match certify_zero_smoothing_face(&law) {
        Ok(proof) => proof,
        Err(reason) => return Ok(Err(reason)),
    };
    // As at λ → ∞: what is left on the way, `V(ρ̂) − V(0) = Σ_j c′_j λ_j`, has to be below what the
    // data resolve (#3565).
    if !(proof.value_gap <= inputs.objective_tol) {
        return Ok(Err(format!(
            "λ=0 face proven, but the shipped fit has not reached it: remaining value gap \
             {:.3e} > criterion resolution {:.3e}",
            proof.value_gap, inputs.objective_tol
        )));
    }
    let rails: Vec<RailCoordinate> = law
        .face
        .iter()
        .zip(law.face_rho.iter())
        .zip(law.slopes.iter())
        .map(|((&index, &rho_k), &slope)| RailCoordinate {
            index,
            side: AsymptoteSide::Lower,
            // At λ → 0 the tail constant `e^{−ρ}·∂V/∂ρ` is the slope `∂V/∂λ_k`.
            tail_constant: slope,
            value_gap: slope * rho_k.exp(),
            estimand_travel_bound: proof.estimand_travel,
            evidence: RailTailEvidence::AnalyticFaceProof {
                route: FacePositivityRoute::CoveredZeroSmoothing,
                statistic: proof.statistic,
                band: proof.band,
            },
        })
        .collect();
    Ok(Ok((rails, proof)))
}

/// The coordinates a stationarity residual counts: all but those that the box holds.
///
/// A railed coordinate is held where the projection removed its whole gradient. A component that
/// leads back inside is descent and stays, so the norm over these indices is `‖Pg‖`. Leaving out
/// every railed coordinate once hid 99.99% of the residual and made a point at 67 times the bound
/// look like one at 1.1 times (#2471).
///
/// The curvature is taken from this same set of coordinates: a decrement cannot be carried from one
/// block of the Hessian to another.
pub(crate) fn interior_face_indices(
    projected_gradient: &Array1<f64>,
    railed: &[usize],
) -> Vec<usize> {
    (0..projected_gradient.len())
        .filter(|k| !railed.contains(k) || projected_gradient[*k] != 0.0)
        .collect()
}

/// Whether the coordinates of `interior_indices` are stationary on their own (#2348, #2559), with
/// the bound that admitted them.
///
/// A bound that is a size of a gradient judges the block's residual directly. One that was derived
/// from the full Hessian does not, and is derived again from the block: its Newton step must gain
/// at most `objective_tol`, what the criterion resolves. A residual of exactly zero needs no
/// curvature.
pub(crate) fn certify_interior_stationarity(
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    interior_indices: &[usize],
    stationarity_bound: StationarityBound,
    objective_tol: f64,
) -> Result<(f64, StationarityBound), String> {
    let interior_grad_norm = interior_indices
        .iter()
        .map(|&k| gradient[k] * gradient[k])
        .sum::<f64>()
        .sqrt();
    if interior_grad_norm <= stationarity_bound.value()
        && (interior_grad_norm == 0.0
            || !stationarity_bound.requires_face_local_derivation())
    {
        return Ok((interior_grad_norm, stationarity_bound));
    }
    let m = interior_indices.len();
    let mut sub_h = Array2::<f64>::zeros((m, m));
    let mut sub_g = Array1::<f64>::zeros(m);
    for (i, &ri) in interior_indices.iter().enumerate() {
        sub_g[i] = gradient[ri];
        for (j, &rj) in interior_indices.iter().enumerate() {
            sub_h[[i, j]] = hessian[[ri, rj]];
        }
    }
    match newton_predicted_decrease(&sub_h, &sub_g) {
        Some(predicted_decrease) if predicted_decrease.is_finite() && predicted_decrease > 0.0 => {
            if predicted_decrease <= objective_tol {
                let curvature_grad_bound =
                    interior_grad_norm * (objective_tol / predicted_decrease).sqrt();
                if curvature_grad_bound.is_finite() && curvature_grad_bound >= interior_grad_norm {
                    // The block's own bound goes under its own rule (#2458).
                    return Ok((
                        interior_grad_norm,
                        StationarityBound::from_ladder(
                            curvature_grad_bound,
                            StationarityBoundSource::CurvatureResolvability,
                        ),
                    ));
                }
            }
            Err(format!(
                "interior not stationary: active-face |Pg|={interior_grad_norm:.3e}, \
                 caller bound {:.3e} from {}; active-face Newton decrement \
                 {predicted_decrease:.3e} > cost resolution {objective_tol:.3e}",
                stationarity_bound.value(),
                stationarity_bound.rung().label,
            ))
        }
        _ => Err(format!(
            "interior not stationary: active-face |Pg|={interior_grad_norm:.3e}, \
             caller bound {:.3e} from {}; the active-face Hessian and residual \
             yield no positive finite PD Newton decrement",
            stationarity_bound.value(),
            stationarity_bound.rung().label,
        )),
    }
}

/// A probe on a rail's tail: where the coordinate stood, its slope `∂V/∂ρ` with the bound on that
/// slope's rounding, and the coefficients the evaluation settled at (#3565).
struct RailProbe {
    rho: f64,
    grad: f64,
    grad_band: f64,
    beta: Option<Array1<f64>>,
}

/// Where to probe the tail of a coordinate at `rho_k` on `side`'s rail: at whole e-folds toward the
/// interior.
///
/// The tail is a law in `e^{∓ρ}`, so from one e-fold to the next the tail constant's differences
/// shrink by `e^{−1}`, which [`settle_tail_constant`] resolves. The ladder ends at the middle of
/// the box: beyond it the other rail is nearer, and a probe samples that one's tail. So every probe
/// is inside the box and at least one e-fold off its rail (#2388).
///
/// `None` where the box is not finite or does not contain `rho_k`.
fn rail_probe_ladder(rho_k: f64, side: AsymptoteSide, domain: (f64, f64)) -> Option<Vec<f64>> {
    let (lower, upper) = domain;
    if !(lower.is_finite() && upper.is_finite() && (lower..=upper).contains(&rho_k)) {
        return None;
    }
    let midpoint = 0.5 * (lower + upper);
    // Away from the rail.
    let sign = match side {
        AsymptoteSide::Upper => -1.0,
        AsymptoteSide::Lower => 1.0,
    };
    Some(
        (1_u32..)
            .map(|j| rho_k + sign * f64::from(j))
            .take_while(|&stepped| {
                lower < stepped
                    && stepped < upper
                    && match side {
                        AsymptoteSide::Upper => stepped > midpoint,
                        AsymptoteSide::Lower => stepped < midpoint,
                    }
            })
            .collect(),
    )
}

/// The slope of the criterion along `coord` with that coordinate at `stepped`, and the bound on its
/// rounding from the parts the evaluation published ([`outer_coordinate_bands`]), or the caller's
/// `tolerance` where it published none.
///
/// `None` where the evaluation fails or is not finite: that is no evidence about the tail.
fn probe_rail_gradient(
    obj: &mut dyn OuterObjective,
    rho: &Array1<f64>,
    coord: usize,
    stepped: f64,
    config: &OuterConfig,
) -> Option<RailProbe> {
    let mut probe = rho.clone();
    probe[coord] = stepped;
    let (eval, evidence) = super::bridges::evaluate_with_certificate_evidence(true, || {
        obj.eval_with_order(&probe, OuterEvalOrder::ValueAndGradient)
    });
    let eval = eval.ok()?;
    if !eval.cost.is_finite() || coord >= eval.gradient.len() || !eval.gradient[coord].is_finite() {
        return None;
    }
    let grad_band = outer_coordinate_bands(config, eval.gradient.len(), &evidence)
        .and_then(|bands| bands.get(coord).copied().flatten())
        .map_or(config.tolerance, |band| band.epsilon);
    Some(RailProbe {
        rho: stepped,
        grad: eval.gradient[coord],
        grad_band,
        beta: eval.inner_beta_hint,
    })
}

/// The probes of one run, which come nearest the rail first, as a window that runs toward the rail.
/// Each sample carries the coefficients' move since the next deeper probe; the deepest has none.
fn rail_tail_window(run: &[RailProbe]) -> AsymptoteWindow {
    let mut window = AsymptoteWindow::with_capacity(run.len());
    let mut deeper: Option<&RailProbe> = None;
    for probe in run.iter().rev() {
        let coef_step_norm = match (probe.beta.as_ref(), deeper.and_then(|d| d.beta.as_ref())) {
            (Some(here), Some(before)) if here.len() == before.len() => {
                (here - before).iter().map(|v| v * v).sum::<f64>().sqrt()
            }
            _ => 0.0,
        };
        window.push(AsymptoteSample {
            rho: probe.rho,
            grad: probe.grad,
            grad_band: probe.grad_band,
            coef_step_norm,
        });
        deeper = Some(probe);
    }
    window
}

/// `(ρ, ∂V/∂ρ, ε, ĉ)` for every probe, for decline messages.
fn rail_probe_rows(side: AsymptoteSide, probes: &[RailProbe]) -> String {
    probes
        .iter()
        .map(|p| {
            format!(
                "(ρ={:.2}, g={:.3e}, ε={:.1e}, ĉ={:.3e})",
                p.rho,
                p.grad,
                p.grad_band,
                side.tail_constant(p.rho, p.grad)
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Measure one railed coordinate's exponential tail, one e-fold at a time from the rail inward
/// ([`rail_probe_ladder`]), and judge it by the tail law (#2337 Theorem 2.1, #2348, #3565).
///
/// - A slope within its rounding has no sign: it ends the run, and the next one starts deeper.
/// - A resolved slope away from the rail shows that no single tail joins this point to it.
/// - The first three resolved probes in a row whose tail constants settle ([`assess_coordinate`])
///   decide. The gap from here to the rail has to be within `value_gap_tol`, what the criterion
///   resolves. Three that do not settle move one probe deeper.
fn build_and_assess_rail_coordinate(
    obj: &mut dyn OuterObjective,
    rho: &Array1<f64>,
    coord: usize,
    side: AsymptoteSide,
    config: &OuterConfig,
    value_gap_tol: f64,
    domain: (f64, f64),
) -> Result<Result<RailCoordinate, String>, EstimationError> {
    let native = native_coordinate(config.native_coordinate_order.as_deref(), coord);
    let Some(ladder) = rail_probe_ladder(rho[coord], side, domain) else {
        return Ok(Err(format!(
            "k={native}: no finite box around ρ={:.3} to probe its {side:?} rail from",
            rho[coord]
        )));
    };
    let mut probes: Vec<RailProbe> = Vec::with_capacity(ladder.len());
    let mut run_start = 0_usize;
    let mut last_reason = "no probe resolved above its rounding band".to_string();
    for stepped in ladder {
        let Some(probe) = probe_rail_gradient(obj, rho, coord, stepped, config) else {
            last_reason = format!("probe at ρ={stepped:.2} failed to evaluate");
            break;
        };
        let resolved = probe.grad.abs() > probe.grad_band;
        let constant = side.tail_constant(probe.rho, probe.grad);
        probes.push(probe);
        if !resolved {
            run_start = probes.len();
            continue;
        }
        if !(constant > 0.0) {
            return Ok(Err(format!(
                "k={native}: the resolved gradient at ρ={stepped:.2} points away from the \
                 {side:?} rail (ĉ={constant:.3e}); no single tail joins the shipped point to \
                 the rail; probes {}",
                rail_probe_rows(side, &probes)
            )));
        }
        if probes.len() - run_start < MIN_TAIL_SAMPLES {
            continue;
        }
        let window = rail_tail_window(&probes[probes.len() - MIN_TAIL_SAMPLES..]);
        match assess_coordinate(&window, side, rho[coord], value_gap_tol) {
            AsymptoteVerdict::CertifiedAtAsymptote {
                side,
                tail_constant,
                extrapolation_radius,
                gradient_band,
                value_gap,
                estimand_travel_bound,
            } => {
                return Ok(Ok(RailCoordinate {
                    index: coord,
                    side,
                    tail_constant,
                    value_gap,
                    estimand_travel_bound,
                    evidence: RailTailEvidence::ProbedTail {
                        gradient_band,
                        extrapolation_radius,
                    },
                }));
            }
            AsymptoteVerdict::OnTailNotYetEquivalent {
                side,
                tail_constant,
                extrapolation_radius,
                value_gap,
                value_gap_tol,
            } => {
                return Ok(Err(format!(
                    "k={native}: settled {side:?} tail ĉ={tail_constant:.3e} ± \
                     {extrapolation_radius:.3e} still leaves a value gap {value_gap:.3e} > \
                     criterion resolution {value_gap_tol:.3e}; probes {}",
                    rail_probe_rows(side, &probes)
                )));
            }
            AsymptoteVerdict::NoAsymptote { reason } => last_reason = reason,
        }
    }
    Ok(Err(format!(
        "k={native}: no settled tail window ({last_reason}); probes {}",
        rail_probe_rows(side, &probes)
    )))
}

/// By how much a new start has to lower the certified value to count as descent rather than
/// rounding (#2374, #2817). It is rounding and not the coarser floor of a cost stall: a flat valley
/// is left in small steps, a transformation survival model in steps of 4e-5 relative, and the
/// coarser floor would end that after the first.
const CERTIFY_RESUME_PROGRESS_REL: f64 = 32.0 * f64::EPSILON;

/// How a refused certificate says to start again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CertifyReseedKind {
    /// From a lower point beside a saddle (#2155, #2357, #2612).
    SaddleEscape,
    /// From the lowest state along the tail of a coordinate on the wrong rail (#2392).
    WrongRail,
    /// With the railed coordinates frozen, so that the interior converges (#2392).
    ActiveSet,
}

/// Where the search starts again, and within which box where that is a reduced one.
struct CertifyReseed {
    rho: Array1<f64>,
    search_bounds_override: Option<(Array1<f64>, Array1<f64>)>,
    kind: CertifyReseedKind,
}

/// Take the new start a refused certificate published: a saddle's before a wrong rail's before a
/// frozen set. The others are dropped, so that none is left over for a later point.
///
/// It is taken whether or not the solver claimed convergence: with an exact Hessian the terminal
/// certificate can be the first to find the point stationary. Without one the refusal stands. The
/// same search from the same point would only add iterations (SPEC 21 and 23, #2817).
fn take_certify_reseed(result: &mut OuterResult) -> Option<CertifyReseed> {
    let saddle_escape = result.saddle_escape_reseed.take();
    let wrong_rail = result.wrong_rail_reseed.take();
    let active_set = result.active_set_reseed.take();
    if let Some(reseed) = saddle_escape {
        return Some(CertifyReseed {
            rho: reseed,
            search_bounds_override: None,
            kind: CertifyReseedKind::SaddleEscape,
        });
    }
    if let Some(reseed) = wrong_rail {
        return Some(CertifyReseed {
            rho: reseed,
            search_bounds_override: None,
            kind: CertifyReseedKind::WrongRail,
        });
    }
    active_set.map(|reseed| CertifyReseed {
        rho: reseed.rho,
        search_bounds_override: Some(reseed.bounds),
        kind: CertifyReseedKind::ActiveSet,
    })
}

/// How to call the refusal where a lower state than the certified optimum was refused itself
/// (#2953). `untaken_reseed` is what its certificate published and could not take.
///
/// It is a saddle that could not be left where that was a saddle's, or where the point is
/// stationary with a curvature that is no minimum's.
fn dominance_refusal_kind(
    result: &OuterResult,
    untaken_reseed: Option<CertifyReseedKind>,
) -> DominanceRefusalKind {
    use crate::model_types::CurvatureAdmissibility;
    // Every case is named, so that a new one cannot fall into a kind by default.
    let untaken_escape = match untaken_reseed {
        Some(CertifyReseedKind::SaddleEscape) => true,
        Some(CertifyReseedKind::WrongRail | CertifyReseedKind::ActiveSet) | None => false,
    };
    let measured_saddle = result.criterion_certificate.as_ref().is_some_and(|certificate| {
        certificate.is_stationary()
            && match certificate.curvature_verdict() {
                CurvatureAdmissibility::Inadmissible { .. } => true,
                CurvatureAdmissibility::Admissible
                | CurvatureAdmissibility::Unevaluated { .. }
                | CurvatureAdmissibility::CriterionContradicted => false,
            }
    });
    if untaken_escape || measured_saddle {
        DominanceRefusalKind::IncumbentUnescapableSaddle
    } else {
        DominanceRefusalKind::DominanceUnresolved
    }
}

/// The refusal that stands, with why the new start could not run (#2953).
fn with_reseed_failure(
    context: &str,
    refusal: EstimationError,
    kind: CertifyReseedKind,
    reseed_error: &EstimationError,
) -> EstimationError {
    match refusal {
        EstimationError::RemlDidNotConverge {
            context: refusal_context,
            reason,
            iterations,
            final_value,
            projected_grad_norm,
            stationarity_standard,
            rho_checkpoint,
        } => EstimationError::RemlDidNotConverge {
            context: refusal_context,
            reason: format!(
                "{reason}; the certificate's {kind:?} reseed could not run ({reseed_error})"
            ),
            iterations,
            final_value,
            projected_grad_norm,
            stationarity_standard,
            rho_checkpoint,
        },
        other => {
            log::debug!(
                "[OUTER] {context}: the certificate's {kind:?} reseed could not run \
                 ({reseed_error}); the refusal from the point it started at stands: {other}"
            );
            other
        }
    }
}

/// What `run_outer` returns where the terminal certificate refuses `result` and nothing continues
/// it (#2953). If a certified optimum was declined on the way, the refusal reports it beside the
/// state that beat it ([`EstimationError::DominatedCertifiedPlateau`]).
fn dominated_plateau_refusal(
    context: &str,
    result: &OuterResult,
    kind: DominanceRefusalKind,
    refusal: EstimationError,
) -> EstimationError {
    let Some(plateau) = result.dominated_plateau.as_ref() else {
        return refusal;
    };
    let incumbent_projected_grad_norm = match &refusal {
        EstimationError::RemlDidNotConverge {
            projected_grad_norm,
            ..
        } => *projected_grad_norm,
        _ => None,
    };
    EstimationError::DominatedCertifiedPlateau {
        context: context.to_string(),
        kind,
        plateau_rho: plateau.plateau_rho.to_vec(),
        plateau_value: plateau.plateau_value,
        incumbent_rho: result.rho.to_vec(),
        incumbent_value: result.final_value,
        incumbent_projected_grad_norm,
        gap: plateau.gap,
        band: plateau.band,
        continuation: plateau.continuation.to_string(),
        terminal_refusal: Box::new(refusal),
    }
}

/// Choose the smoothing parameters: plan from the objective's capabilities, search from the seeds,
/// and certify the end. This is the one entry for every outer search. A caller declares what its
/// objective can evaluate and does not recover from a failure around this call.
pub(crate) fn run_outer(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
) -> Result<OuterResult, EstimationError> {
    // The order of the terms must not decide the result (#1538, #1539). With structural keys the
    // whole search runs in one canonical order, so seeds and ties are the same for every order, and
    // only the result or the refusal is mapped back.
    if let Some(keys) = config.rho_canonical_keys.as_ref()
        && let Some(perm) = canonical_permutation(keys)
    {
        let canonical_config = canonicalize_outer_config(config, &perm);
        let mut canonical_obj = CanonicalizedObjective::new(obj, perm.clone());
        // The log below is in canonical order; this line maps it back.
        log::debug!(
            "[OUTER] {context}: searching in canonical coordinate order; canonical slot c \
             holds native coordinate perm[c], perm={perm:?}"
        );
        let result = run_outer(&mut canonical_obj, &canonical_config, context)
            .map_err(|error| outer_error_to_native(error, &perm))?;
        return Ok(outer_result_to_native(result, &perm));
    }
    if let TailWalk::From { winner, walked } = &config.tails {
        return search_below_the_winner(obj, config, winner, walked, context);
    }
    let mut result = run_outer_uncertified(obj, config, context)?;
    // One certificate at the end of every search, whatever solver, budget or log level (#934).
    //
    // The state is installed first and certified last. On a criterion with several inner modes a
    // certificate taken before the installation describes another mode than the caller gets:
    // 9.1671e2 against 9.1931e2 on a survival model with several causes. This way the certificate's
    // own evaluation is the state that the fit is assembled from, bit by bit.
    let certify_and_install = |obj: &mut dyn OuterObjective,
                               result: &mut OuterResult|
     -> Result<OuterCriterionCertificate, EstimationError> {
        // The state of `result.rho`, and not of the last point the search tried: a start for β
        // restores no weights, factors or link. The reset makes it a real installation instead of a
        // stored value. An objective outside `terminal_state_is_reset` keeps the state its
        // evaluation depends on.
        if terminal_state_is_reset(obj, config) {
            obj.reset();
        }
        let terminal_installation = obj.finalize_outer_result(&result.rho, &result.plan_used);
        let terminal_inner_converged = inner_solve_converged(config.inner_progress.as_ref());
        terminal_installation?;
        if !terminal_inner_converged {
            return Err(outer_nonconvergence_error(
                context,
                "final outer state installation did not converge at full inner fidelity",
                result,
                result.final_grad_norm,
                StationarityStandard::NoComparison,
            ));
        }
        certify_outer_optimality(obj, config, context, result)
    };
    // Where the certificate refuses and says where to start again (`take_certify_reseed`), the
    // search runs from there and is certified in turn (#2348, #2357, #2392). After the first, a new
    // start is taken only while the certified value still falls (`certify_reseed_admitted`), so the
    // loop ends without a count. What counts is the certified value and not the solver's own
    // (#2155, #2363).
    //
    // A certified point is left too where the criterion falls from it along a level stretch. It is
    // a local minimum all the same and stands if the search from the lower state certifies nothing
    // lower, as in `probe_face_for_a_lower_basin`.
    let mut stands: Option<OuterResult> = None;
    let mut last_refused_certified_value: Option<f64> = None;
    // After a certified saddle every later search uses the declared Hessian (#2939).
    let mut curvature_search_latched = config.curvature_search_latched;
    let mut saddle_escapes = 0usize;
    let outcome = loop {
        let refused = match certify_and_install(obj, &mut result) {
            Ok(certificate) => match fall_from_certified_point(obj, config, context, &mut result)? {
                None => break Ok(certificate),
                Some((refusal, reseed)) => {
                    if stands.as_ref().is_none_or(|one| result.final_value < one.final_value) {
                        stands = Some(result.clone());
                    }
                    (refusal, Some(reseed))
                }
            },
            Err(refusal) => (refusal, take_certify_reseed(&mut result)),
        };
        match refused {
            (refusal, None) => {
                break Err(dominated_plateau_refusal(
                    context,
                    &result,
                    dominance_refusal_kind(&result, None),
                    refusal,
                ));
            }
            (refusal, Some(reseed)) => {
                let certified_value = result.final_value;
                if !certify_reseed_admitted(last_refused_certified_value, certified_value) {
                    break Err(dominated_plateau_refusal(
                        context,
                        &result,
                        dominance_refusal_kind(&result, Some(reseed.kind)),
                        refusal,
                    ));
                }
                last_refused_certified_value = Some(certified_value);
                let prior_iterations = result.iterations;
                log::debug!(
                    "[OUTER] {context}: analytic certification refused after \
                     {prior_iterations} iteration(s) (final_value={certified_value:.6e}); re-running \
                     from the certificate's reseed {} (#2357/#2348/#2392)",
                    match reseed.kind {
                        CertifyReseedKind::SaddleEscape => {
                            "off the negative-curvature saddle ridge"
                        }
                        CertifyReseedKind::WrongRail => {
                            "further along the tail that the criterion falls from"
                        }
                        CertifyReseedKind::ActiveSet => {
                            "with the poisoned rail frozen so the interior polishes in the reduced box"
                        }
                    }
                );
                let mut retry_cfg = config.clone();
                retry_cfg.initial_rho = Some(reseed.rho);
                // With frozen rails the search has a smaller box (#2392). The certificate at the
                // top of the loop reads `model_domain_bounds`, which this cannot narrow, and the
                // next run starts from `config` again.
                if let Some(frozen_bounds) = reseed.search_bounds_override {
                    retry_cfg.search_bounds_override = Some(frozen_bounds);
                }
                retry_cfg.heuristic_log_lambdas = None;
                // The new start is below every state carried so far, so none of them can beat what
                // it certifies. Carried on, one could only come back as the end of a search whose
                // start was refused (#2953).
                retry_cfg.carried_checkpoint = None;
                // Beside a saddle the gradient is within its band, and a search on gradients alone
                // would stop where it starts (#2939, `saddle_escape_latch`).
                if reseed.kind == CertifyReseedKind::SaddleEscape {
                    curvature_search_latched = curvature_search_latched
                        || super::saddle_escape_latch::saddle_escape_needs_curvature_search(
                            obj,
                            config,
                            context,
                            retry_cfg.initial_rho.as_ref(),
                            saddle_escapes,
                        );
                    saddle_escapes += 1;
                }
                retry_cfg.curvature_search_latched = curvature_search_latched;
                obj.reset();
                match run_outer_uncertified(obj, &retry_cfg, context) {
                    Ok(mut retried) => {
                        retried.iterations = retried.iterations.saturating_add(prior_iterations);
                        retried.dominated_plateau = lowest_dominated_plateau(
                            result.dominated_plateau.take(),
                            retried.dominated_plateau.take(),
                        );
                        result = retried;
                    }
                    // A fatal failure is why the fit stopped, and an older refusal must not cover
                    // it (#2953). After any other the refusal of the point before stands, with this
                    // failure attached.
                    Err(reseed_error) if reseed_error.is_fatal_outer_evaluation() => {
                        break Err(reseed_error);
                    }
                    Err(reseed_error) => {
                        break Err(dominated_plateau_refusal(
                            context,
                            &result,
                            dominance_refusal_kind(&result, Some(reseed.kind)),
                            with_reseed_failure(context, refusal, reseed.kind, &reseed_error),
                        ));
                    }
                }
            }
        }
    };
    let lower = |stands: &OuterResult| outcome.is_ok() && result.final_value < stands.final_value;
    let certificate = match stands.filter(|stands| !lower(stands)) {
        None => outcome?,
        Some(stands) => {
            log::warn!("[OUTER] {context}: {NOTHING_LOWER_CERTIFIED}");
            if let Err(refusal) = outcome {
                log::debug!("[OUTER] {context}: the search from the lower state ended: {refusal}");
            }
            result = stands;
            certify_and_install(obj, &mut result)?
        }
    };
    result.criterion_certificate = Some(certificate);
    Ok(result)
}

/// `config` in canonical order, for the search that does not depend on the order of the terms
/// (#1538, #1539). `perm[c]` is the native coordinate at slot `c`. The keys are cleared, so that
/// the inner [`run_outer`] searches as it is.
fn canonicalize_outer_config(config: &OuterConfig, perm: &[usize]) -> OuterConfig {
    // Other lengths pass through; the validation names them.
    let permute_vec = |v: &[f64]| -> Vec<f64> {
        if v.len() == perm.len() {
            perm.iter().map(|&i| v[i]).collect()
        } else {
            v.to_vec()
        }
    };
    let permute_arr = |a: &Array1<f64>| -> Array1<f64> {
        if a.len() == perm.len() {
            Array1::from_iter(perm.iter().map(|&i| a[i]))
        } else {
            a.clone()
        }
    };
    let mut canonical = config.clone();
    canonical.rho_canonical_keys = None;
    canonical.native_coordinate_order = Some(perm.to_vec());
    if let Some(initial) = config.initial_rho.as_ref() {
        canonical.initial_rho = Some(permute_arr(initial));
    }
    if let Some(bound) = config.initial_inner_seed.as_ref() {
        canonical.initial_inner_seed = Some(BoundInnerSeed {
            theta: permute_arr(&bound.theta),
            beta: bound.beta.clone(),
        });
    }
    if let Some(h) = config.heuristic_log_lambdas.as_ref() {
        canonical.heuristic_log_lambdas = Some(permute_vec(h));
    }
    if let Some((lower, upper)) = config.model_domain_bounds.as_ref() {
        canonical.model_domain_bounds = Some((permute_arr(lower), permute_arr(upper)));
    }
    if let Some((lower, upper)) = config.model_domain_limit_faces.as_ref() {
        let permute_faces = |faces: &[bool]| -> Vec<bool> {
            if faces.len() == perm.len() {
                perm.iter().map(|&i| faces[i]).collect()
            } else {
                faces.to_vec()
            }
        };
        canonical.model_domain_limit_faces = Some((permute_faces(lower), permute_faces(upper)));
    }
    if let Some((lower, upper)) = config.search_bounds_override.as_ref() {
        canonical.search_bounds_override = Some((permute_arr(lower), permute_arr(upper)));
    }
    // These are in native order, and the map to it under the inverse permutation leads to canonical
    // order.
    let mut inverse = vec![0usize; perm.len()];
    for (c, &i) in perm.iter().enumerate() {
        inverse[i] = c;
    }
    if let Some(checkpoint) = config.carried_checkpoint.as_ref() {
        canonical.carried_checkpoint = Some(outer_result_to_native(checkpoint.clone(), &inverse));
    }
    if let TailWalk::From { winner, walked } = &config.tails {
        canonical.tails = TailWalk::From {
            winner: Box::new(outer_result_to_native(winner.as_ref().clone(), &inverse)),
            walked: Arc::clone(walked),
        };
    }
    canonical
}

/// The search behind [`run_outer`], without its certificate.
pub(crate) fn run_outer_uncertified(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
) -> Result<OuterResult, EstimationError> {
    let cap = primary_capability_for_config(obj.capability(), config, context);
    cap.validate_layout(context)?;
    // A box can invert where an upper bound is derived apart from the lower one (the custom
    // family's limit on the effective degrees of freedom), and `f64::clamp` panics at an inverted
    // bound or one that is not a number. The box every consumer reads is checked here (#2370).
    {
        let (model_lo, model_hi) =
            outer_model_domain_bounds_template(config, cap.n_params);
        let (bound_lo, bound_hi) = outer_search_bounds_template(config, cap.n_params);
        if model_lo.len() != cap.n_params
            || model_hi.len() != cap.n_params
            || bound_lo.len() != cap.n_params
            || bound_hi.len() != cap.n_params
        {
            return Err(EstimationError::InvalidInput(format!(
                "{context}: outer bound dimension mismatch: parameters={}, model_lower={}, model_upper={}, search_lower={}, search_upper={}",
                cap.n_params,
                model_lo.len(),
                model_hi.len(),
                bound_lo.len(),
                bound_hi.len(),
            )));
        }
        for i in 0..cap.n_params {
            let native = native_coordinate(config.native_coordinate_order.as_deref(), i);
            if !(model_lo[i].is_finite() && model_hi[i].is_finite())
                || model_lo[i] > model_hi[i]
            {
                return Err(EstimationError::InvalidInput(format!(
                    "{context}: outer model-domain bounds are invalid at coordinate {native}: lower={}, upper={}",
                    model_lo[i], model_hi[i]
                )));
            }
            if bound_lo[i] < model_lo[i] || bound_hi[i] > model_hi[i] {
                return Err(EstimationError::InvalidInput(format!(
                    "{context}: outer search bounds escape the model domain at coordinate {native}: model=[{}, {}], search=[{}, {}]",
                    model_lo[i], model_hi[i], bound_lo[i], bound_hi[i]
                )));
            }
            if !(bound_lo[i].is_finite() && bound_hi[i].is_finite()) {
                return Err(EstimationError::InvalidInput(format!(
                    "{context}: outer rho bounds are non-finite at coordinate {native}: \
                     lower={}, upper={}",
                    bound_lo[i], bound_hi[i]
                )));
            }

            // Both bounds are named: they say which two independently derived limits drifted
            // apart (#2370).
            if bound_lo[i] > bound_hi[i] {
                return Err(EstimationError::InvalidInput(format!(
                    "{context}: outer rho bounds are inverted at coordinate {native}: \
                     lower bound {} exceeds upper bound {}",
                    bound_lo[i], bound_hi[i]
                )));
            }
        }
        outer_bounds(&bound_lo, &bound_hi)
            .map_err(|err| EstimationError::InvalidInput(format!("{context}: {err}")))?;
    }
    if let Some(initial_rho) = config.initial_rho.as_ref() {
        cap.theta_layout()
            .validate_point_len(initial_rho, "initial outer seed")
            .map_err(|err| {
                EstimationError::fatal_objective_evaluation(
                    format!("{context}: initial outer seed validation"),
                    err,
                )
            })?;
    }
    // A resumed fit keeps the certificate where it stands, or declines. No search starts from it
    // (#3002).
    if config.resume_value.is_some() {
        return resume_prior_certificate(obj, config, &cap, context);
    }
    if cap.n_params == 0 {
        let cost = obj.eval_cost(&Array1::zeros(0))?;
        let the_plan = plan(&cap);
        let mut result =
            outer_result_with_gradient_norm(Array1::zeros(0), cost, 0, Some(0.0), true, the_plan);
        result.origin = OuterResultOrigin::EmptyParameterSpace;
        return Ok(result);
    }

    // The declared capability first, then those derived from it with less.
    let fallback_attempts = match config.fallback_policy {
        FallbackPolicy::Automatic => automatic_fallback_attempts(&cap),
        FallbackPolicy::Disabled => Vec::new(),
    };
    let mut attempts: Vec<OuterCapability> = Vec::with_capacity(1 + fallback_attempts.len());
    attempts.push(cap.clone());
    for degraded in fallback_attempts {
        attempts.push(degraded);
    }

    let mut last_error: Option<EstimationError> = None;
    // A state an earlier search evaluated is what the first attempt is judged against too (#2953).
    let mut best_checkpoint: Option<OuterResult> = config
        .carried_checkpoint
        .as_ref()
        .map(carried_checkpoint_of);
    // The lowest certified optimum declined because an evaluated state beat it, for the refusal
    // (#2953).
    let mut dominated_plateau: Option<DominatedPlateauRecord> = None;
    // Where the next plan starts: the lowest state an earlier attempt of this ladder ended at
    // without a claim (#3306). Another plan moves differently on the same objective, and starting
    // from the seed again would throw away every accepted step. A state carried in from an earlier
    // search is only compared with: this ladder's seed was chosen by its caller.
    //
    // A stop against the edge of the criterion's domain (`domain_wall_refusals`) is no such start
    // (#3400). Resumed at a fold of the inner mode (#2765), at 78.6854, ARC spent 78 iterations on
    // refused trials; from the derived start it certified 77.2273. So the next plan starts there,
    // and the stop is only compared with.
    //
    // Another plan may still descend from the edge in another direction. If nothing is certified
    // from the derived start, the last plan runs once more, from the edge: on a binomial
    // location-scale fit ARC certified 21.5395 from there and nothing otherwise.
    let mut ladder_incumbent: Option<OuterResult> = None;
    let mut walled_incumbent: Option<OuterResult> = None;
    // The iterations of attempts that are discarded, which the result's total includes (#2817).
    let mut spent_iterations: usize = 0;

    for (attempt_idx, attempt_cap) in attempts.iter().chain(attempts.last()).enumerate() {
        let the_plan = plan(attempt_cap);
        if attempt_idx == attempts.len() {
            // The solver that stopped at the wall would only stop there again.
            match walled_incumbent.take() {
                Some(walled) if walled.plan_used.solver != the_plan.solver => {
                    ladder_incumbent = Some(walled);
                }
                _ => break,
            }
        }
        if attempt_idx > 0 {
            log::trace!("[OUTER] {context}: primary plan failed; falling back to {the_plan}");
        }
        log_plan(context, attempt_cap, &the_plan);

        obj.reset();

        let mut attempt_config = config.clone();
        // What this attempt certifies must not lie above a state an earlier one evaluated (#2953).
        attempt_config.carried_checkpoint = best_checkpoint.as_ref().map(carried_checkpoint_of);
        if let Some(incumbent) = ladder_incumbent.as_ref() {
            attempt_config.initial_rho = Some(incumbent.rho.clone());
            // The inner seed belongs to the configured start.
            attempt_config.initial_inner_seed = None;
            // Nor is this the certified point of an earlier fit.
            attempt_config.initial_rho_is_prior_terminal_certificate = false;
            log::debug!(
                "[OUTER] {context}: resuming {the_plan} from the lowest finite state an \
                 earlier attempt of this ladder ended at ({:?}, {} iteration(s)): \
                 cost={:.6e}, |g|={:?}",
                incumbent.plan_used.solver,
                incumbent.iterations,
                incumbent.final_value,
                incumbent.final_grad_norm,
            );
        }
        // An exhausted budget is no reason to search on: the checkpoint goes to the certificate,
        // which accepts only a stationary point (SPEC 21 and 23, #2817).
        let outcome = match run_outer_with_plan(
            obj,
            &attempt_config,
            context,
            attempt_cap,
            &the_plan,
            true,
        ) {
            Ok(PlanRunOutcome::Converged(result) | PlanRunOutcome::Exhausted(result)) => Ok(result),
            Ok(PlanRunOutcome::DominatedPlateau(dominated)) => {
                log::debug!(
                    "[OUTER] {context}: attempt {} (plan={the_plan}) declined a certified \
                     winner at cost {:.6e}, dominated by an evaluated state at cost {:.6e} \
                     (gap {:.3e} > dominance band {:.3e}); that state is the resume \
                     checkpoint (#2596, #2627)",
                    attempt_idx + 1,
                    dominated.plateau.final_value,
                    dominated.incumbent.final_value,
                    dominated.gap,
                    dominated.band,
                );
                dominated_plateau = lowest_dominated_plateau(
                    dominated_plateau,
                    Some(DominatedPlateauRecord {
                        plateau_rho: dominated.plateau.rho,
                        plateau_value: dominated.plateau.final_value,
                        gap: dominated.gap,
                        band: dominated.band,
                        continuation: dominated.continuation,
                    }),
                );
                Ok(dominated.incumbent)
            }
            Err(e) => Err(e),
        };

        match outcome {
            Ok(mut result) => {
                if result.solver_claimed_convergence() {
                    result.iterations = result.iterations.saturating_add(spent_iterations);
                    result.dominated_plateau =
                        lowest_dominated_plateau(result.dominated_plateau.take(), dominated_plateau);
                    return Ok(result);
                }

                spent_iterations = spent_iterations.saturating_add(result.iterations);
                let improves_checkpoint = result.final_value.is_finite()
                    && best_checkpoint.as_ref().is_none_or(|checkpoint| {
                        !checkpoint.final_value.is_finite()
                            || result.final_value < checkpoint.final_value
                    });
                if result.final_value.is_finite() {
                    if result.domain_wall_refusals > 0 {
                        // The first one: a later wall is the last plan's own.
                        walled_incumbent.get_or_insert_with(|| result.clone());
                    } else if ladder_incumbent
                        .as_ref()
                        .is_none_or(|incumbent| result.final_value < incumbent.final_value)
                    {
                        ladder_incumbent = Some(result.clone());
                    }
                }
                if improves_checkpoint {
                    best_checkpoint = Some(result);
                }

                let message = format!(
                    "{context}: attempt {} (plan={the_plan}) exhausted without convergence",
                    attempt_idx + 1
                );
                log::trace!("[OUTER] {message}; trying degraded fallback plan");
                last_error = Some(EstimationError::RemlOptimizationFailed(message));
            }
            Err(e) => {
                if e.is_fatal_outer_evaluation() {
                    return Err(e);
                }
                log::trace!(
                    "[OUTER] {context}: attempt {} (plan={the_plan}) failed: {e}",
                    attempt_idx + 1
                );
                last_error = Some(e);
            }
        }
    }

    if let Some(mut checkpoint) = best_checkpoint {
        checkpoint.iterations = spent_iterations;
        // No solver claimed convergence, but none can see an optimum on a rail, where the raw
        // gradient stays large, or a flat one. The certificate in `run_outer` can, and it decides
        // about this checkpoint.
        checkpoint.dominated_plateau =
            lowest_dominated_plateau(checkpoint.dominated_plateau.take(), dominated_plateau);
        return Ok(checkpoint);
    }

    Err(last_error.unwrap_or_else(|| {
        EstimationError::RemlOptimizationFailed(format!("all plan attempts exhausted ({context})"))
    }))
}

#[cfg(test)]
#[path = "inverted_rho_box_tests.rs"]
mod inverted_rho_box_tests;

/// The outer box. `opt` takes a coordinate to be at its bound within this tolerance: the minimum of
/// a smooth objective is resolved to `√ε` in ρ and not better (#2469).
pub(crate) fn outer_bounds(lo: &Array1<f64>, hi: &Array1<f64>) -> Result<Bounds, EstimationError> {
    Bounds::new(lo.clone(), hi.clone(), f64::EPSILON.sqrt()).map_err(|err| {
        EstimationError::InvalidInput(format!("outer rho bounds are invalid: {err}"))
    })
}

/// The declared domain, or the range of `log λ` on which `exp` is exact
/// (`gam_problem::log_strength`). Every route of the engine declares one derived from its data
/// (#2812, #2902).
pub(crate) fn outer_model_domain_bounds_template(
    config: &OuterConfig,
    n: usize,
) -> (Array1<f64>, Array1<f64>) {
    config.model_domain_bounds.clone().unwrap_or_else(|| {
        (
            Array1::<f64>::from_elem(n, gam_problem::LOG_STRENGTH_MIN),
            Array1::<f64>::from_elem(n, gam_problem::LOG_STRENGTH_MAX),
        )
    })
}

pub(crate) fn outer_search_bounds_template(
    config: &OuterConfig,
    n: usize,
) -> (Array1<f64>, Array1<f64>) {
    config
        .search_bounds_override
        .clone()
        .unwrap_or_else(|| outer_model_domain_bounds_template(config, n))
}

/// What the data resolve of the criterion: `τ_stat = 1/(2·n_eff)`
/// ([`OuterProblemSize::statistical_resolution`]). A smaller decrease moves no reported quantity by
/// more than its sampling error of order `n^{−1/2}`. It depends neither on the units of `y` nor on
/// a constant in `V`, and shrinks as `n` grows (#2954).
///
/// It is no resolution on its own. Each test of the decrease that is left combines it with the
/// rounding of the values it compares
/// ([`outer_resolution`](super::decrement_bands::outer_resolution), #3286). What one step gained is
/// another question, which the cost stall asks of each value
/// ([`sample_resolution`](super::bridges::sample_resolution)).
///
/// `0.0` where the route declares no count: then rounding alone decides.
pub(crate) fn outer_criterion_resolution(config: &OuterConfig) -> f64 {
    config
        .problem_size
        .statistical_resolution()
        .filter(|tau| tau.is_finite() && *tau > 0.0)
        .unwrap_or(0.0)
}

/// By how much an evaluated state has to lie below a certified optimum to contradict its
/// certificate: `τ_stat + √ε·max(|V_w|, |V_i|, 1)` (#4024).
///
/// The certificate allows a remaining decrease of `τ_stat` ([`outer_criterion_resolution`]) and the
/// two values are rounded apart ([`outer_value_agreement_bound`]). Within that sum the two are the
/// same to the data. Beyond it the certified optimum is not the lowest: a face was once certified
/// at 110.94 over an evaluated 4.19 (#2596). With the rounding alone, two stops of one flat valley
/// declined each other.
pub(crate) fn outer_dominance_band(config: &OuterConfig, winner: f64, incumbent: f64) -> f64 {
    outer_criterion_resolution(config) + outer_value_agreement_bound(winner, incumbent)
}

/// The largest step along a negative direction ([`adjudicate_negative_curvature`]): one e-fold of
/// λ.
pub(crate) const NEGATIVE_CURVATURE_LADDER_LARGEST_STEP: f64 = 1.0;

/// The smallest curvature the criterion resolves, given what it resolves of its value (#1082,
/// #2817, #3286).
///
/// A direction with eigenvalue `λ < 0` promises `½|λ|α²`. If that is unresolvable at the largest
/// step ([`NEGATIVE_CURVATURE_LADDER_LARGEST_STEP`]), nothing the search may try can tell. The
/// search's definiteness tests, its stop and the certificate all shift by this number
/// (`opt::unresolvable_curvature_magnitude`, #3036). `0.0` without a usable resolution.
pub(crate) fn criterion_curvature_resolution(objective_resolution: f64) -> f64 {
    opt::unresolvable_curvature_magnitude(
        NEGATIVE_CURVATURE_LADDER_LARGEST_STEP,
        objective_resolution,
    )
    .unwrap_or(0.0)
}

/// Whether the certified value fell from one refusal to the next by more than
/// `rel_cost_floor·(1 + min(|prior|, |retried|))` (#2374, #2817). A value that is not finite is no
/// progress.
pub(crate) fn certify_resume_made_progress(
    prior_value: f64,
    retried_value: f64,
    rel_cost_floor: f64,
) -> bool {
    let floor = rel_cost_floor * (1.0 + prior_value.abs().min(retried_value.abs()));
    retried_value.is_finite() && retried_value < prior_value - floor
}

/// Whether a refused certificate's new start is taken: the first always, a later one only after the
/// certified value has fallen, so that the loop ends without a count (#2817).
fn certify_reseed_admitted(previous_certified_value: Option<f64>, certified_value: f64) -> bool {
    previous_certified_value.is_none_or(|previous| {
        certify_resume_made_progress(previous, certified_value, CERTIFY_RESUME_PROGRESS_REL)
    })
}

/// The stationarity band of the search itself: the caller's absolute `tolerance`.
///
/// Nothing of the point or the seed enters. `opt` takes a tolerance relative to the cost once, at
/// the seed: where the criterion was 1.79e13 there, the search claimed convergence on a wrong rail
/// against a threshold of 1.8e8 (#2392). Two seeds that reach one optimum must reach one verdict.
///
/// Nor does the row count (#2954): the gradient `½[λ_k tr(H⁻¹S_k) − rank(S_k) + λ_k β̂ᵀS_kβ̂]` is a
/// difference of terms of the size of the rank and the penalty energy, and no sum over rows. The
/// certificate's band ([`outer_certificate_band_at`]) is at least this one wherever rounding stays
/// below the coordinate's own resolution.
pub(crate) fn outer_gradient_tolerance(config: &OuterConfig) -> GradientTolerance {
    GradientTolerance {
        abs: outer_stationarity_band_and_rung(config).bound,
        rel_initial_grad: None,
        // `opt` would take it at the seed.
        rel_cost: None,
        projected: true,
    }
}

/// A band with the rule it came from, decided together (#2688).
#[derive(Debug, Clone, Copy)]
pub(crate) struct CertificateBandAt {
    pub(crate) bound: f64,
    pub(crate) source: StationarityBoundSource,
}

/// The band where no parts of the gradient are at hand: the caller's `tolerance`, at every point
/// and row count (#2954).
pub(crate) fn outer_stationarity_band_and_rung(config: &OuterConfig) -> CertificateBandAt {
    CertificateBandAt {
        bound: config.tolerance,
        source: StationarityBoundSource::SolverBand,
    }
}

/// One coordinate's band by Theorem 9 (#2954): its resolution `τ_j` and the bound `ε_j` on the
/// rounding of its computed gradient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CoordinateBand {
    pub(crate) tau: f64,
    pub(crate) epsilon: f64,
}

impl CoordinateBand {
    /// `max(ε_j, τ_j − ε_j)`. Where `2ε_j ≤ τ_j`, `|ĝ_j| ≤ τ_j − ε_j` proves `|g_j| ≤ τ_j`. Where
    /// not, a stationary point's computed gradient may lie anywhere within `ε_j`: that is the
    /// narrowest band none of them fails, and it proves `|g_j| ≤ 2ε_j`.
    pub(crate) fn band(self) -> f64 {
        self.epsilon.max(self.tau - self.epsilon)
    }

    /// The arithmetic cannot certify `τ_j` itself.
    pub(crate) fn is_arithmetic_limited(self) -> bool {
        2.0 * self.epsilon > self.tau
    }
}

/// The bands of a gradient whose parts the evaluation published (#2954), `None` for a coordinate
/// without.
///
/// - `τ_j = tolerance·(1 + s_j)` with `s_j = ½·rank(S_j) + |½λ_jβ̂ᵀS_jβ̂|`, the size of the terms
///   the component is a difference of, since `λ_j tr(H⁻¹S_j) ≤ rank(S_j)`. The rank and the
///   roughness of the fit set it, never `n`.
/// - `ε_j = γ_m·(|fixed_beta_j| + |logdet_h_j| + |logdet_s_j| + |kkt_j|)`, the rounding of the four
///   parts it is summed from, with the growth `γ_m` of a sum of `m = n + p²` terms, as in
///   `outer_decrement_bands`.
///
/// `None` for all without a declared problem size, which `m` is taken from.
pub(crate) fn outer_coordinate_bands(
    config: &OuterConfig,
    coordinates: usize,
    evidence: &crate::estimate::outer_eval_capture::CertificateEvidence,
) -> Option<Vec<Option<CoordinateBand>>> {
    let size = &config.problem_size;
    let (Some(n_obs), Some(p_coefficients)) = (size.n_obs, size.p_coefficients) else {
        return None;
    };
    let growth = gam_linalg::roundoff::accumulation_growth(n_obs + p_coefficients * p_coefficients);
    Some(
        (0..coordinates)
            .map(|k| {
                let part = super::decrement_bands::coordinate_parts(config, &evidence.parts, k)?;
                let kkt = part.total - (part.fixed_beta + part.logdet_h + part.logdet_s);
                let scale = 0.5 * part.rank as f64 + part.fixed_beta.abs();
                let band = CoordinateBand {
                    tau: config.tolerance * (1.0 + scale),
                    epsilon: growth
                        * (part.fixed_beta.abs()
                            + part.logdet_h.abs()
                            + part.logdet_s.abs()
                            + kkt.abs()),
                };
                (band.tau.is_finite() && band.epsilon.is_finite()).then_some(band)
            })
            .collect(),
    )
}

/// The stationarity band at a point, from the parts of the evaluation that measured
/// `projected_gradient` (#2954, Theorem 9).
///
/// Each coordinate has its band `b_j` ([`CoordinateBand`]), or the caller's `tolerance` where no
/// parts were published. The certificate compares one norm, so the test is given as
///
/// ```text
/// bound = ‖Pĝ‖₂ / max_j (|(Pĝ)_j| / b_j),
/// ```
///
/// which `‖Pĝ‖₂` clears exactly when every coordinate clears its own band. A component of exactly
/// zero constrains nothing. At `Pĝ = 0` the bound is the smallest band.
///
/// The rule named is that of the coordinate that binds,
/// [`StationarityBoundSource::ArithmeticLimited`] where `2ε_j > τ_j`. Without a declared problem
/// size there is no rounding to charge and [`outer_stationarity_band_and_rung`] holds.
pub(crate) fn outer_certificate_band_at(
    config: &OuterConfig,
    projected_gradient: &Array1<f64>,
    evidence: &crate::estimate::outer_eval_capture::CertificateEvidence,
) -> CertificateBandAt {
    let Some(bands) = outer_coordinate_bands(config, projected_gradient.len(), evidence) else {
        return outer_stationarity_band_and_rung(config);
    };
    if bands.iter().all(Option::is_none) {
        return outer_stationarity_band_and_rung(config);
    }
    let band_of = |band: Option<CoordinateBand>| band.map_or(config.tolerance, CoordinateBand::band);
    let norm = projected_gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
    let source_of = |band: Option<CoordinateBand>| match band {
        Some(band) if band.is_arithmetic_limited() => StationarityBoundSource::ArithmeticLimited,
        _ => StationarityBoundSource::CoordinateBand,
    };
    // The coordinate that binds. Every band is at least `τ_j/2`, so the ratio is finite.
    let mut binding: Option<(f64, Option<CoordinateBand>)> = None;
    for (&component, &band) in projected_gradient.iter().zip(bands.iter()) {
        if component == 0.0 {
            continue;
        }
        let ratio = component.abs() / band_of(band);
        if binding.is_none_or(|(worst, _)| ratio > worst) {
            binding = Some((ratio, band));
        }
    }
    let Some((ratio, band)) = binding else {
        let (smallest, band) = bands.iter().fold(
            (f64::INFINITY, None),
            |(smallest, chosen), &band| {
                let b = band_of(band);
                if b < smallest { (b, band) } else { (smallest, chosen) }
            },
        );
        return CertificateBandAt {
            bound: smallest,
            source: source_of(band),
        };
    };
    CertificateBandAt {
        bound: norm / ratio,
        source: source_of(band),
    }
}

pub(crate) fn outer_max_iterations(value: usize) -> Result<MaxIterations, EstimationError> {
    MaxIterations::new(value)
        .map_err(|err| EstimationError::InvalidInput(format!("outer max_iter is invalid: {err}")))
}

/// Keeps an objective's typed error past an `opt` solver, which returns only its message. A fatal
/// one ends the search, a recoverable one belongs to its ρ. Written at every evaluation and cleared
/// by a success, so that none is read late.
pub(crate) struct RetainingObjective<ObjFn> {
    inner: ObjFn,
    last_error: Arc<Mutex<Option<ObjectiveEvalError>>>,
}

impl<ObjFn> RetainingObjective<ObjFn> {
    pub(crate) fn new(
        inner: ObjFn,
        last_error: Arc<Mutex<Option<ObjectiveEvalError>>>,
    ) -> Self {
        Self { inner, last_error }
    }

    fn publish<T>(&self, outcome: &Result<T, ObjectiveEvalError>) {
        *self
            .last_error
            .lock()
            .expect("objective error publication lock poisoned") =
            outcome.as_ref().err().cloned();
    }
}

impl<ObjFn> ZerothOrderObjective for RetainingObjective<ObjFn>
where
    ObjFn: ZerothOrderObjective,
{
    fn eval_cost(&mut self, x: &Array1<f64>) -> Result<f64, ObjectiveEvalError> {
        let outcome = self.inner.eval_cost(x);
        self.publish(&outcome);
        outcome
    }
}

impl<ObjFn> FirstOrderObjective for RetainingObjective<ObjFn>
where
    ObjFn: FirstOrderObjective,
{
    fn eval_grad(&mut self, x: &Array1<f64>) -> Result<FirstOrderSample, ObjectiveEvalError> {
        let outcome = self.inner.eval_grad(x);
        self.publish(&outcome);
        outcome
    }
}

impl<ObjFn> SecondOrderObjective for RetainingObjective<ObjFn>
where
    ObjFn: SecondOrderObjective,
{
    fn eval_hessian(&mut self, x: &Array1<f64>) -> Result<SecondOrderSample, ObjectiveEvalError> {
        let outcome = self.inner.eval_hessian(x);
        self.publish(&outcome);
        outcome
    }
}

#[cfg(test)]
#[path = "asymptote_rail_certify_tests.rs"]
mod asymptote_rail_certify_tests;

#[cfg(test)]
#[path = "certify_resume_progress_tests.rs"]
mod certify_resume_progress_tests;

#[cfg(test)]
#[path = "canonical_checkpoint_order_tests.rs"]
mod canonical_checkpoint_order_tests;

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OuterThetaLayout {
    pub n_params: usize,
    pub psi_dim: usize,
}

impl OuterThetaLayout {
    pub const fn new(n_params: usize, psi_dim: usize) -> Self {
        Self { n_params, psi_dim }
    }

    pub const fn rho_dim(&self) -> usize {
        self.n_params.saturating_sub(self.psi_dim)
    }

    /// Does outer coordinate `k` parameterize a smoothing parameter as
    /// `λ = e^ρ`?
    ///
    /// The θ vector is one contiguous array under one box, and every layer
    /// that reasons about a *bound* — the projector, the active set, the PSD
    /// sub-block — is right to treat all of it alike: a box constraint is a
    /// statement about a coordinate, not about what the coordinate means.
    ///
    /// The asymptote/tail law is not that kind of rule. `ĉ = ∓e^{±ρ}·∂V/∂ρ`
    /// is derived from `λ = e^ρ` together with the REML criterion's `O(1/λ)`
    /// behaviour, and it exists because the ρ box is a **proxy** for a limit
    /// the search can never actually reach: `λ = ∞` is at `ρ = ∞`, so the
    /// remaining gap to the optimum has to be extrapolated rather than
    /// observed. A ψ coordinate is a different quantity — a sectional
    /// curvature, a log length-scale, a measure exponent — and its box is a
    /// **real** constraint (chart validity, `s ∈ (0, 2)`) whose endpoint a
    /// point can sit exactly on. There the ordinary complementarity the
    /// projector already applies IS the first-order certificate, and
    /// exponentiating the coordinate has no derivation at all (#2453).
    ///
    /// Answering this question by position is exactly what makes it a
    /// question about the quantity: `psi_dim` is declared by the call site
    /// that knows what it put in each slot, and the trailing block is the ψ
    /// block by construction.
    pub(crate) const fn coordinate_is_log_smoothing(&self, k: usize) -> bool {
        k < self.rho_dim()
    }

    fn validate_capability(&self, context: &str) -> Result<(), EstimationError> {
        if self.psi_dim > self.n_params {
            return Err(EstimationError::RemlOptimizationFailed(format!(
                "{context}: invalid outer theta layout (psi_dim={} exceeds n_params={})",
                self.psi_dim, self.n_params
            )));
        }
        Ok::<(), _>(())
    }

    pub(crate) fn validate_point_len(
        &self,
        theta: &Array1<f64>,
        context: &str,
    ) -> Result<(), ObjectiveEvalError> {
        if theta.len() != self.n_params {
            return Err(ObjectiveEvalError::fatal(format!(
                "{context}: outer theta length mismatch: got {}, expected {} (rho_dim={}, psi_dim={})",
                theta.len(),
                self.n_params,
                self.rho_dim(),
                self.psi_dim
            )));
        }
        Ok::<(), _>(())
    }

    pub(crate) fn validate_gradient_len(
        &self,
        gradient: &Array1<f64>,
        context: &str,
    ) -> Result<(), ObjectiveEvalError> {
        if gradient.len() != self.n_params {
            return Err(ObjectiveEvalError::fatal(format!(
                "{context}: outer gradient length mismatch: got {}, expected {} (rho_dim={}, psi_dim={})",
                gradient.len(),
                self.n_params,
                self.rho_dim(),
                self.psi_dim
            )));
        }
        Ok::<(), _>(())
    }

    pub(crate) fn validate_hessian_shape(
        &self,
        hessian: &Array2<f64>,
        context: &str,
    ) -> Result<(), ObjectiveEvalError> {
        if hessian.nrows() != self.n_params || hessian.ncols() != self.n_params {
            return Err(ObjectiveEvalError::fatal(format!(
                "{context}: outer Hessian shape mismatch: got {}x{}, expected {}x{} (rho_dim={}, psi_dim={})",
                hessian.nrows(),
                hessian.ncols(),
                self.n_params,
                self.n_params,
                self.rho_dim(),
                self.psi_dim
            )));
        }
        Ok::<(), _>(())
    }
}

/// Declares what a specific model path can provide to the outer optimizer.
///
/// Each call site that optimizes smoothing parameters constructs one of these
/// to describe its analytic derivative coverage. The [`plan`] function then
/// selects the optimizer and Hessian strategy.
#[derive(Clone, Debug)]
pub struct OuterCapability {
    pub gradient: Derivative,
    /// Declared shape of the analytic Hessian (or its absence). Replaces
    /// the binary `Derivative` so the planner can route between dense
    /// ARC and matrix-free trust-region *before* seed evaluation. See
    /// [`DeclaredHessianForm`].
    pub hessian: DeclaredHessianForm,
    /// Number of smoothing (+ any auxiliary hyper-) parameters being optimized.
    pub n_params: usize,
    /// Number of ψ (design-moving) coordinates among the extended
    /// hyperparameter coordinates.
    pub psi_dim: usize,
    /// Whether the objective implements `eval_efs()`, the step of the per-atom
    /// fixed point that takes over at [`PER_ATOM_EFS_MIN_RHO_DIM`] strengths.
    ///
    /// [`PER_ATOM_EFS_MIN_RHO_DIM`]: crate::estimate::reml::per_atom_efs::PER_ATOM_EFS_MIN_RHO_DIM
    pub fixed_point_available: bool,
    /// Reserve analytic Hessian work for the terminal mint certificate.
    ///
    /// The generic REML/LAML Hessian consumes the row-family derivative ladder
    /// through order four, while its analytic gradient stops at order three.
    /// When this is true, search therefore uses analytic-gradient BFGS and the
    /// exact Hessian remains declared for the one terminal
    /// `ValueGradientHessian` certification. Closed-form objectives whose
    /// Hessian does not consume an order-four family tower may set this false
    /// and use ARC during search.
    pub prefer_gradient_only: bool,
    /// The caller's word that the fixed point's step does not hold for this
    /// criterion: the Wood–Fasiolo property (`H^{-1/2} B_k H^{-1/2} ≽ 0` and a null
    /// space that does not move) fails, for instance under a joint Hessian that
    /// moves with β across blocks.
    pub disable_fixed_point: bool,
}

impl OuterCapability {
    pub(crate) const fn theta_layout(&self) -> OuterThetaLayout {
        OuterThetaLayout::new(self.n_params, self.psi_dim)
    }

    pub fn validate_layout(&self, context: &str) -> Result<(), EstimationError> {
        self.theta_layout().validate_capability(context)
    }

    /// True when all coordinates are penalty-like (no ψ coords).
    pub(crate) const fn all_penalty_like(&self) -> bool {
        self.psi_dim == 0
    }

    fn declared_hessian_for_planning(&self) -> Derivative {
        if self.hessian.is_analytic() {
            Derivative::Analytic
        } else {
            Derivative::Unavailable
        }
    }
}

/// Which solver algorithm to use for the outer optimization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// Adaptive Regularized Cubic; fastest convergence, requires Hessian.
    Arc,
    /// BFGS; gradient only, builds a dense curvature approximation.
    Bfgs,
}

/// How the Hessian will be obtained for the outer optimizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HessianSource {
    /// Exact analytic Hessian provided by the objective.
    Analytic,
    /// No explicit Hessian; BFGS builds a rank-2 approximation from
    /// gradient history.
    BfgsApprox,
}

/// Requested derivative order for an outer objective evaluation.
///
/// This enum is for the shared `eval` bridge where the runner needs value-only,
/// first-order, or second-order information depending on the active plan.
///
/// Single-sourced on the lower `gam-problem` crate so the gam-models
/// fit_orchestration drivers and the gam-solve runner share one type (#1521).
pub use gam_problem::OuterEvalOrder;

/// The outer optimization plan. Produced by [`plan`], consumed by the runner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OuterPlan {
    pub solver: Solver,
    /// Curvature used by the search algorithm, not by the mandatory terminal
    /// certificate. A gradient-only BFGS search can still be audited by the
    /// objective's exact analytic Hessian at mint time (#2359, #2641).
    pub hessian_source: HessianSource,
}

/// Whether outer_strategy should automatically derive a retry ladder from the
/// primary capability, or disable retries entirely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackPolicy {
    /// Centralized retry path chosen from the declared capability.
    Automatic,
    /// No retries; use only the primary plan.
    Disabled,
}

impl std::fmt::Display for OuterPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "solver={:?}, search_hessian_source={:?}",
            self.solver, self.hessian_source
        )
    }
}

impl OuterPlan {
    /// Stable, grep-friendly routing token for large-scale/log regression
    /// assertions. Emits `solver=<Solver>;hessian=<Source>;matrix-free=<bool>`.
    /// Planning alone does not prove the runtime Hessian representation;
    /// matrix-free routing is decided after the seed evaluation returns an
    /// operator Hessian, so the static plan token reports `false`.
    pub(crate) fn routing_log_line(&self) -> String {
        let matrix_free = false;
        format!(
            "solver={:?};hessian={:?};matrix-free={}",
            self.solver, self.hessian_source, matrix_free
        )
    }
}

/// Select the outer optimization strategy from the declared capability.
///
/// This is a pure function with no side effects. All policy lives here.
pub fn plan(cap: &OuterCapability) -> OuterPlan {
    use Derivative as D;
    use HessianSource as H;
    use Solver as S;

    match (cap.gradient, cap.declared_hessian_for_planning()) {
        (D::Analytic, D::Analytic) if cap.prefer_gradient_only => OuterPlan {
            solver: S::Bfgs,
            hessian_source: H::BfgsApprox,
        },
        (D::Analytic, D::Analytic) => OuterPlan {
            solver: S::Arc,
            hessian_source: H::Analytic,
        },
        // Gradient-only problems should use a gradient-only optimizer.
        (D::Analytic, D::Unavailable) => OuterPlan {
            solver: S::Bfgs,
            hessian_source: H::BfgsApprox,
        },
        // No analytic gradient (with or without a declared Hessian). Every outer
        // objective in the tree now supplies an analytic gradient, so a cost-only
        // capability is a programming error. Emit a BFGS plan so it surfaces
        // loudly with context: the runner rejects it because BFGS requires the
        // analytic gradient this capability declares is absent. We deliberately
        // do NOT invent a working primary here — a cost-only objective has no
        // solver, by design.
        (D::Unavailable, _) => OuterPlan {
            solver: S::Bfgs,
            hessian_source: H::BfgsApprox,
        },
    }
}

/// Log the outer optimization plan. Called once per fit at the start of
/// outer optimization so the user can see what strategy was selected and why.
pub(crate) fn log_plan(context: &str, cap: &OuterCapability, the_plan: &OuterPlan) {
    let hess_warning = match the_plan.hessian_source {
        HessianSource::BfgsApprox if cap.n_params > 0 => {
            " [no Hessian: BFGS approximation]".to_string()
        }
        _ => String::new(),
    };
    // Promoted to info: this fires once per outer optimization dispatch and
    // tells the user immediately whether ARC or BFGS was selected
    // and why. That information is otherwise inferred only from the per-iter
    // log tag prefix once the loop has started.
    log::debug!(
        "[OUTER] {context}: n_params={}, gradient={:?}, hessian={:?} -> {} [{}]{hess_warning}",
        cap.n_params,
        cap.gradient,
        cap.hessian,
        the_plan,
        the_plan.routing_log_line(),
    );
}

pub(crate) fn automatic_fallback_attempts(cap: &OuterCapability) -> Vec<OuterCapability> {
    // Production fallback ladder is strictly analytic-gradient.
    //
    // The cascade is:
    //   1. If the primary plan is Arc (declared (Analytic, Analytic)
    //      capability), do NOT add a degraded fallback. Demoting to
    //      BFGS+BfgsApprox in this case discards the analytic outer Hessian
    //      ARC was using — a strictly weaker geometry — and silently masks
    //      ARC's actual failure mode (e.g. budget exhaustion, indefinite
    //      curvature) under a BFGS Strong-Wolfe plateau on a flat surface.
    //      ARC retries are handled by the per-attempt budget-bump retry
    //      ladder in `run_outer_with_strategy`; once that is exhausted, the
    //      caller surfaces the underlying ARC failure verbatim.
    //   2. If the primary plan is BFGS only because the capability prefers
    //      gradient-only search over a declared analytic Hessian (#2359), retry
    //      with that preference cleared, i.e. ARC on the declared curvature.
    //   3. Otherwise ((Analytic, Unavailable), the BFGS primary), there is
    //      nothing to degrade further — the caller surfaces the RemlOptimizationFailed error so the
    //      non-convergence is visible.
    let mut attempts = Vec::new();

    // Gradient-only primary over a declared analytic Hessian: the search keeps
    // order four out of every fit it certifies, and a search that exhausts
    // without claiming convergence gets the declared curvature once before the
    // refusal surfaces (#2898). A positive-definite secant model cannot follow
    // negative curvature, which a nonconvex criterion such as the Firth-armed
    // multinomial refit presents along its search path (#2627).
    if cap.prefer_gradient_only
        && cap.gradient == Derivative::Analytic
        && cap.declared_hessian_for_planning() == Derivative::Analytic
    {
        let mut exact_curvature = cap.clone();
        exact_curvature.prefer_gradient_only = false;
        attempts.push(exact_curvature);
        return attempts;
    }

    // Arc primary: no lateral demotion to BFGS. The runner's ARC-budget-bump
    // retry covers cases where ARC needed more iterations; if even that is
    // exhausted, the caller sees the genuine analytic-Hessian non-convergence
    // rather than a misleading BFGS-on-flat-surface plateau.
    if matches!(plan(cap).solver, Solver::Arc) {
        return attempts;
    }

    attempts
}

pub(crate) fn primary_capability_for_config(
    mut cap: OuterCapability,
    config: &OuterConfig,
    context: &str,
) -> OuterCapability {
    if config.curvature_search_latched
        && cap.prefer_gradient_only
        && cap.gradient == Derivative::Analytic
        && cap.declared_hessian_for_planning() == Derivative::Analytic
    {
        // A positive-definite secant model cannot follow the negative curvature
        // the mint just measured, and restarted inside its own gradient band it
        // stops at iteration 0 (#2939). The declared Hessian takes over the
        // search for the rest of this solve.
        log::debug!(
            "[OUTER] {context}: a certified strict saddle latched the declared analytic \
             Hessian into the search; planning ARC instead of gradient-only BFGS (#2939)"
        );
        cap.prefer_gradient_only = false;
    }
    cap
}

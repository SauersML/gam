//! Why a custom-family fit failed, what its inner solve last measured, and the conversions from
//! text.

use thiserror::Error;

use crate::IdentifiabilityAudit;


#[derive(Debug, Clone, PartialEq)]
pub enum JointNewtonTerminalReason {
    CycleBudget,
    /// No trial step was accepted down to the smallest trust radius.
    FullyRejectedAtTrustRegionFloor {
        joint_trust_radius: f64,
        rejection_counts: [usize; 4],
        /// What the family said about the last trial it had no likelihood for.
        no_likelihood: Option<String>,
    },
    /// The residual still contracted over the window (`rate_per_cycle < 1`), but too slowly for
    /// the cycles left, and the accepted step descended no ray. A slow rate alone does not say
    /// that the objective has no minimizer.
    SlowGeometricRate {
        rate_per_cycle: f64,
        window_cycles: usize,
        projected_cycles_to_tolerance: usize,
        residual: f64,
        residual_tol: f64,
    },
    /// The residual did not contract over the window (`rate_per_cycle >= 1`, or no positive
    /// starting residual), and the accepted step descended no ray that a penalty strength could
    /// close. The solve is not slow, it does not converge (#2902).
    ResidualNotContracting {
        rate_per_cycle: f64,
        window_cycles: usize,
        residual: f64,
        residual_tol: f64,
    },
    /// The cycles ran out while the last accepted step descended a direction that a block's
    /// penalty opposes but does not close (#2695). The seed is under-penalized, not failed: the
    /// outer search raises that block's strengths.
    StalledOnDescendingRay {
        residual: f64,
        residual_tol: f64,
        cycles: usize,
        ray: RayRestoration,
    },
    /// The cycles ran out while the last accepted step `δ` descended the penalized objective,
    /// `∇(−ℓ)·δ + (S_λβ)·δ < 0`, and no block's penalty rose along it: `(λ_b S_b β)·δ ≤ 0` for
    /// every penalized block. No strength resists the step, so no ρ closes this ray, unlike
    /// [`Self::StalledOnDescendingRay`], and the objective has no finite minimizer in reach at
    /// this ρ (#4592).
    StalledOnUnpenalizedRay {
        residual: f64,
        residual_tol: f64,
        cycles: usize,
        /// `∇(−ℓ)·δ` over the whole accepted step (negative).
        likelihood_slope: f64,
        /// `(S_λβ)·δ` over the whole accepted step (non-positive).
        penalty_slope: f64,
        /// `‖δ‖∞`.
        step_inf: f64,
    },
    /// The residual does not contract, and the penalized Hessian has `nullity` null directions on
    /// the face the iterate is pressed against. The score has no curvature to stop at along them.
    NullPenalizedHessian {
        residual: f64,
        residual_tol: f64,
        nullity: usize,
    },
    /// The joint Hessian had a non-finite entry at `cycle`, after the solve had moved β, so no
    /// certificate exists at this iterate (#1088).
    NonFiniteCurvature {
        cycle: usize,
    },
    /// The inner state became non-finite (#554). The three values say which of them did.
    NonFiniteInnerState {
        residual: f64,
        objective: f64,
        log_likelihood: f64,
    },
}

/// A ray that the joint Newton was descending when it stopped, read for one block.
///
/// Along the last accepted step `δ` the likelihood term slopes down by
/// `likelihood_slope = ∇(−ℓ)·δ`, and block `b` opposes it by `penalty_slope = (λ_b S_b β)·δ > 0`.
/// Scaling that block's strengths by `r` changes only its own term, so with the other blocks'
/// penalty slopes `P_c` the penalized objective is stationary along `δ` at
/// `r = −(likelihood_slope + Σ_{c≠b} P_c) / penalty_slope > 1`. Raising every log strength of the
/// block by `log_strength_ratio = ln r` closes the ray at the iterate where the solve stopped.
/// The slopes are those of the whole coupled step, because the descent can sit in an unpenalized
/// block while another block's penalty is the one that rises (#4592).
#[derive(Clone, Debug, PartialEq)]
pub struct RayRestoration {
    /// The parameter block that carries the ray. For a penalty that spans blocks, the one it rises
    /// in most.
    pub block: usize,
    /// The log strengths to raise, each once. The solve counts them block by block and then the
    /// penalties across blocks. A search with tied or fixed strengths counts its own coordinates,
    /// and there the list can be empty.
    pub rho_indices: Vec<usize>,
    /// `ln r`, how much each of `rho_indices` has to rise.
    pub log_strength_ratio: f64,
    /// `∇(−ℓ)·δ`, negative.
    pub likelihood_slope: f64,
    /// `(λ_b S_b β)·δ`, positive.
    pub penalty_slope: f64,
    /// `‖δ_b‖∞`, the block's share of the accepted step.
    pub block_step_inf: f64,
    /// The accepted step `δ = β_new − β_old` over the joint coefficients. Where the refusal is
    /// raised it is in the inner solve's reduced coordinates; when the refusal leaves the fit,
    /// the identifiability gauge lifts it to raw joint order (#979).
    pub direction: std::sync::Arc<[f64]>,
}

impl std::fmt::Display for RayRestoration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "block {} is under-penalized along the accepted step (likelihood slope \
             {:.3e}, penalty slope {:.3e}, block step {:.3e}): the ray closes at \
             {:.4}x its penalty strength, i.e. rho{:?} += {:.4}",
            self.block,
            self.likelihood_slope,
            self.penalty_slope,
            self.block_step_inf,
            self.log_strength_ratio.exp(),
            self.rho_indices,
            self.log_strength_ratio,
        )
    }
}

/// What an inner joint Newton that stopped on a descending ray says about it; see
/// [`CustomFamilyError::descending_ray_exit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DescendingRayExit<'a> {
    /// Raising the block's log strengths by [`RayRestoration::log_strength_ratio`] closes it.
    Closable(&'a RayRestoration),
    /// No block's penalty opposes the step, so no `rho` closes the ray.
    Unpenalized,
}

impl std::fmt::Display for JointNewtonTerminalReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CycleBudget => write!(f, "cycle budget"),
            Self::FullyRejectedAtTrustRegionFloor {
                joint_trust_radius,
                rejection_counts,
                no_likelihood,
            } => {
                write!(
                    f,
                    "every trial step was rejected down to the absolute trust-region floor \
                     {joint_trust_radius:.6e}; rejects \
                     [model,likelihood,objective,feasibility]={rejection_counts:?}"
                )?;
                match no_likelihood {
                    Some(why) => write!(f, "; the last trial without a likelihood: {why}"),
                    None => Ok(()),
                }
            }
            Self::SlowGeometricRate {
                rate_per_cycle,
                window_cycles,
                projected_cycles_to_tolerance,
                residual,
                residual_tol,
            } => write!(
                f,
                "residual {residual:.6e} still contracting at {rate_per_cycle:.4}x per \
                 cycle over the last {window_cycles} cycles, which takes about \
                 {projected_cycles_to_tolerance} further cycles to reach {residual_tol:.6e}"
            ),
            Self::ResidualNotContracting {
                rate_per_cycle,
                window_cycles,
                residual,
                residual_tol,
            } => write!(
                f,
                "residual {residual:.6e} did not contract over the last {window_cycles} cycles \
                 ({rate_per_cycle:.4}x per cycle) and cannot reach {residual_tol:.6e}, and the \
                 accepted step descends no ray a penalty strength could close: the solve is not \
                 converging"
            ),
            Self::StalledOnDescendingRay {
                residual,
                residual_tol,
                cycles,
                ray,
            } => write!(
                f,
                "residual {residual:.6e} was not reaching {residual_tol:.6e} after \
                 {cycles} cycles while the accepted steps kept descending a direction with no \
                 finite minimizer in reach, so the seed is under-penalized rather than \
                 failed; {ray}"
            ),
            Self::StalledOnUnpenalizedRay {
                residual,
                residual_tol,
                cycles,
                likelihood_slope,
                penalty_slope,
                step_inf,
            } => write!(
                f,
                "residual {residual:.6e} was not reaching {residual_tol:.6e} after \
                 {cycles} cycles while the accepted step kept descending a direction no \
                 block's penalty rises along (likelihood slope {likelihood_slope:.3e}, penalty \
                 slope {penalty_slope:.3e}, step {step_inf:.3e}): no penalty strength closes \
                 this ray"
            ),
            Self::NullPenalizedHessian {
                residual,
                residual_tol,
                nullity,
            } => write!(
                f,
                "residual {residual:.6e} does not contract to {residual_tol:.6e} and the \
                 penalized Hessian has {nullity} null directions: the score along them has no \
                 curvature to stop at"
            ),
            Self::NonFiniteCurvature { cycle } => write!(
                f,
                "non-finite curvature at cycle {cycle}: the joint Hessian source carries a \
                 non-finite entry, so no certificate exists at this iterate"
            ),
            Self::NonFiniteInnerState {
                residual,
                objective,
                log_likelihood,
            } => {
                let diverged: Vec<String> = [
                    ("stationarity residual", *residual),
                    ("objective", *objective),
                    ("log-likelihood", *log_likelihood),
                ]
                .into_iter()
                .filter(|(_, value)| !value.is_finite())
                .map(|(name, value)| format!("{name}={value}"))
                .collect();
                write!(f, "non-finite inner state: {}", diverged.join(", "))
            }
        }
    }
}

/// The stationarity residual on the scale of its own gate.
///
/// The gate of the inner joint Newton is `R ≤ inner_tol · (1 + scale)` with
/// `scale = max(‖∇L‖∞, ‖Sβ‖∞, ‖∇Φ‖∞)`, so
///
/// ```text
/// relative_stationarity(R, scale) = R / (1 + scale) ≤ inner_tol   ⟺   gate accepts
/// ```
///
/// Rank refusals by this value (#2713). `R` alone does not compare solves, because `scale` spans
/// many orders of magnitude: `R = 5.3` is stationary to one part in a million at `scale = 5.3e6`
/// and not at all at `scale = 1`. `R/residual_tol` does not either, because `inner_tol` has two
/// values, the default `1e-6` and `1e-11` for solves whose derivatives are taken. The `1 +`
/// matters as `scale → 0`: the test becomes the absolute `R ≤ inner_tol`, where `R/scale` would
/// divide by zero.
///
/// Do not apply it to `best_stationarity_residual`, which comes from another iterate whose
/// `scale` is not kept.
#[must_use]
pub fn relative_stationarity(stationarity_residual: f64, stationarity_scale: f64) -> f64 {
    stationarity_residual / (1.0 + stationarity_scale)
}

/// The quantities on which an inner loop's last convergence verdict was taken.
///
/// The blockwise loop certifies when
/// `max_accepted_step <= step_tol && objective_change <= objective_tol` and also
/// `joint_stationarity_ok || max_proposed_step <= step_tol`. `joint_stationarity_ok` is `true`
/// only for a joint residual that was measured and passed; a family without exact joint curvature
/// measures none. `max_proposed_step` is the step before the trust region truncates it, which
/// vanishes exactly at a fixed point of the block map. A truncated step proves nothing: a
/// collapsed trust radius makes it zero anywhere.
///
/// The conjunct that failed tells the cause. Large steps: more cycles are needed. Tiny accepted
/// steps with a large proposed one: the line search or trust region stalled short of a stationary
/// point. `objective_change` above its tolerance: the iterate still moves.
///
/// None of this is a KKT residual. `BlockwiseInnerResult::kkt_residual` is `None` off a converged
/// iterate, because no caller may trust an implicit-function correction there.
#[derive(Debug, Clone, PartialEq)]
pub enum InnerConvergenceTerminalState {
    /// The last cycle of the blockwise Gauss-Seidel route.
    Blockwise {
        cycle: usize,
        max_accepted_step: f64,
        max_proposed_step: f64,
        step_tol: f64,
        objective_change: f64,
        objective_tol: f64,
        joint_stationarity_ok: bool,
    },
    /// The last cycle of the exact joint-Newton route, which has a true stationarity residual.
    /// `resolvable_negative_curvature` marks a strict saddle: the score and the Newton proposal
    /// vanish, but the exact penalized Hessian has negative curvature beyond its resolution.
    /// Convergence is then refused whatever the budget.
    JointNewton {
        cycle: usize,
        stationarity_residual: f64,
        residual_tol: f64,
        /// `max(‖∇L‖∞, ‖Sβ‖∞, ‖∇Φ‖∞)` at the terminal iterate, the `scale` in
        /// `residual_tol = inner_tol · (1 + scale)`. [`relative_stationarity`] needs it.
        stationarity_scale: f64,
        step_inf: f64,
        step_tol: f64,
        resolvable_negative_curvature: bool,
        /// The smallest stationarity residual of this solve, and the cycles since it was reached.
        /// They tell a solve that never came close from one that came within reach of its tolerance
        /// and then drifted away (#2600).
        best_stationarity_residual: f64,
        cycles_since_best_residual: usize,
        termination_reason: JointNewtonTerminalReason,
    },
}

impl std::fmt::Display for InnerConvergenceTerminalState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Blockwise {
                cycle,
                max_accepted_step,
                max_proposed_step,
                step_tol,
                objective_change,
                objective_tol,
                joint_stationarity_ok,
            } => write!(
                f,
                "blockwise terminal cycle {cycle}: max_accepted_step={max_accepted_step:.6e} \
                 (tol={step_tol:.6e}), max_proposed_step={max_proposed_step:.6e}, \
                 objective_change={objective_change:.6e} (tol={objective_tol:.6e}), \
                 joint_stationarity_ok={joint_stationarity_ok}"
            ),
            Self::JointNewton {
                cycle,
                stationarity_residual,
                residual_tol,
                stationarity_scale,
                step_inf,
                step_tol,
                resolvable_negative_curvature,
                best_stationarity_residual,
                cycles_since_best_residual,
                termination_reason,
            } => write!(
                f,
                "joint-Newton terminal cycle {cycle}: \
                 stationarity_residual={stationarity_residual:.6e} (tol={residual_tol:.6e}), \
                 relative_stationarity={:.6e} \
                 (= residual/(1+scale), scale={stationarity_scale:.6e}; \
                 THIS is the comparable column, not residual/tol), \
                 step_inf={step_inf:.6e} (tol={step_tol:.6e}), \
                 resolvable_negative_curvature={resolvable_negative_curvature}, \
                 best_stationarity_residual={best_stationarity_residual:.6e} \
                 (last improved {cycles_since_best_residual} cycle(s) before this one), \
                 termination={termination_reason}",
                relative_stationarity(*stationarity_residual, *stationarity_scale),
            ),
        }
    }
}

/// The projected KKT residual against its tolerance, for a refusal's message. A missing value
/// says that it is missing, and which one: "no diagnostic on this path" and "far above the
/// tolerance" call for different next steps (#2600).
fn render_projected_kkt_comparison(residual: Option<f64>, tol: Option<f64>) -> String {
    match (residual, tol) {
        (Some(residual), Some(tol)) => {
            format!("projected KKT residual |r|_inf={residual:.6e} against tol={tol:.6e}")
        }
        (Some(residual), None) => format!(
            "projected KKT residual |r|_inf={residual:.6e}; \
             no stationarity tolerance was recorded to compare it against"
        ),
        (None, Some(tol)) => format!(
            "no projected KKT residual was recorded; the stationarity tolerance \
             on this path was {tol:.6e}"
        ),
        (None, None) => "this solver path emits no typed projected-KKT diagnostic, so \
                         neither a residual nor a tolerance was recorded — read the \
                         terminal decision variables above instead"
            .to_string(),
    }
}

impl JointNewtonTerminalReason {
    /// A stable snake_case name, for language bindings that branch on the reason. The match has no
    /// wildcard arm, so a new reason has to be named.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::CycleBudget => "cycle_budget",
            Self::FullyRejectedAtTrustRegionFloor { .. } => "fully_rejected_at_trust_region_floor",
            Self::SlowGeometricRate { .. } => "slow_geometric_rate",
            Self::ResidualNotContracting { .. } => "residual_not_contracting",
            Self::StalledOnDescendingRay { .. } => "stalled_on_descending_ray",
            Self::StalledOnUnpenalizedRay { .. } => "stalled_on_unpenalized_ray",
            Self::NullPenalizedHessian { .. } => "null_penalized_hessian",
            Self::NonFiniteCurvature { .. } => "non_finite_curvature",
            Self::NonFiniteInnerState { .. } => "non_finite_inner_state",
        }
    }
}

impl InnerConvergenceTerminalState {
    /// The label of the verdict: the joint-Newton reason, or the blockwise route's own exit.
    #[must_use]
    pub fn reason_label(&self) -> &'static str {
        match self {
            Self::Blockwise { .. } => "blockwise_not_converged",
            Self::JointNewton {
                termination_reason, ..
            } => termination_reason.label(),
        }
    }
}

/// The facts of a fit that ended without convergence, for language bindings (#2943). The message
/// is built from the same facts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalInnerModeEvidence<'a> {
    /// Name of the block with the largest unresolved KKT residual.
    pub carrying_block: Option<&'a str>,
    /// Cycles the terminal inner solve ran.
    pub cycles: usize,
    /// The cycle budget of that solve, if its producer recorded one.
    pub cycle_budget: Option<usize>,
    /// Sup-norm of the projected KKT residual at the terminal iterate.
    pub kkt_residual: Option<f64>,
    /// The stationarity tolerance of that residual.
    pub kkt_tol: Option<f64>,
    /// [`InnerConvergenceTerminalState::reason_label`] of the last verdict.
    pub terminal_reason: Option<&'static str>,
}

/// The message of [`CustomFamilyError::FitEndedWithoutCertifiedInnerMode`]. It does not reuse the
/// refusal's own text, which says that the outer search may step away: that is untrue once the
/// fit has ended (#2943).
fn render_fit_ended_without_certified_inner_mode(refusal: &CustomFamilyError) -> String {
    let CustomFamilyError::InnerSolveNotConverged {
        cycles,
        terminal,
        kkt_residual,
        kkt_tol,
        cycle_budget,
        carrying_block,
        ..
    } = refusal
    else {
        return "custom-family fit ended without a certified inner mode; no fitted model was \
                assembled"
            .to_string();
    };
    let cycles_run = match cycle_budget {
        Some(budget) => format!("{cycles} of {budget} cycle(s)"),
        None => format!("{cycles} cycle(s) (no budget was recorded)"),
    };
    format!(
        "custom-family fit ended without a certified inner mode, so no fitted model was \
         assembled: the terminal inner solve stopped after {cycles_run} without certifying; \
         carrying block: {}; {}; terminal verdict: {}",
        carrying_block.as_deref().unwrap_or("not identified"),
        render_projected_kkt_comparison(*kkt_residual, *kkt_tol),
        match terminal {
            Some(state) => state.to_string(),
            None => "no terminal convergence state was recorded".to_string(),
        },
    )
}

#[derive(Debug, Clone, Error)]
pub enum CustomFamilyError {
    #[error("custom-family invalid input in {context}: {reason}")]
    InvalidInput {
        context: &'static str,
        reason: String,
    },
    #[error("custom-family optimization error in {context}: {reason}")]
    Optimization {
        context: &'static str,
        reason: String,
    },
    #[error("{reason}")]
    DimensionMismatch { reason: String },
    #[error("{reason}")]
    NumericalFailure { reason: String },
    #[error("{reason}")]
    ConstraintViolation { reason: String },
    #[error("{reason}")]
    UnsupportedConfiguration { reason: String },
    /// The inner solve did not reach its KKT condition at this trial point. The analytic outer
    /// gradient and Hessian need `F_beta(beta, theta) = 0`, so they cannot be given out.
    ///
    /// It is a statement about one `theta`, and the outer search backs off and goes on (#2553).
    #[error(
        "custom-family inner solve did not converge after {cycles} cycle(s) [{}] \
         ({}); \
         refusing to expose profile objective derivatives for theta_dim={theta_dim} \
         (rho_dim={rho_dim}, psi_dim={psi_dim}). The analytic outer gradient/Hessian \
         require the inner KKT equation F_beta(beta, theta)=0; returning a value with \
         zero or shape-only derivatives is mathematically inconsistent. This trial \
         point is infeasible; the outer search may step away from it.",
        match terminal {
            Some(state) => state.to_string(),
            None => "no terminal convergence state was recorded".to_string(),
        },
        render_projected_kkt_comparison(*kkt_residual, *kkt_tol)
    )]
    InnerSolveNotConverged {
        cycles: usize,
        /// What the inner loop's verdict was taken on.
        terminal: Option<InnerConvergenceTerminalState>,
        /// Sup-norm of the projected KKT residual at the last inner iterate. Near its tolerance the
        /// budget was too small; many orders above it the solve stalled or diverged. `None` when
        /// the solve measures none (the blockwise solver, an early stop).
        kkt_residual: Option<f64>,
        /// The stationarity tolerance of `kkt_residual`.
        kkt_tol: Option<f64>,
        theta_dim: usize,
        rho_dim: usize,
        psi_dim: usize,
        /// The cycle budget of the inner solve (`inner_max_cycles`), or `None` where the producer
        /// did not know it. The boundary that ends a fit reads it here, since it has no handle on
        /// the options (#2943).
        cycle_budget: Option<usize>,
        /// Name of the block with the largest unresolved projected KKT residual; `None` where that
        /// residual is not laid out in joint coefficient order (#2943).
        carrying_block: Option<String>,
    },
    /// The fit ended without a certified inner mode, so there is no model (#2943).
    ///
    /// [`Self::InnerSolveNotConverged`] rejects one trial point that the outer search may step
    /// away from. Here nothing stepped away. `refusal` is that last `InnerSolveNotConverged`,
    /// whole. Only [`CustomFamilyError::fit_ended_without_certified_inner_mode`] builds it, at
    /// the boundary that hands a fit to its caller.
    ///
    /// It is no evidence for arming the Jeffreys prior: it is made above everything that arms
    /// (#979).
    #[error("{}", render_fit_ended_without_certified_inner_mode(refusal))]
    FitEndedWithoutCertifiedInnerMode { refusal: Box<CustomFamilyError> },
    #[error("{reason}")]
    BasisDecompositionFailed { reason: String },
    /// The identifiability audit before the fit refused it: across the `ParameterBlockSpec`s two
    /// or more blocks contribute the same direction, or more than two are aliased together with no
    /// pair to blame. `audit` holds the alias pairs and the summary.
    #[error("identifiability audit refused the fit: {}", audit.summary)]
    IdentifiabilityFailure { audit: IdentifiabilityAudit },
    /// A numerical verdict at one trial point: there is no Laplace mode here, or the curvature
    /// on this active face is not certified, or this quadratic subproblem is degenerate.
    ///
    /// Like [`Self::InnerSolveNotConverged`] it concerns one `theta`, and the outer search steps
    /// away: an indefinite point at one rho is an ordinary mode at another. That variant's fields
    /// and message are about a KKT condition, which would be untrue here.
    #[error("inner solve refused this trial point: {reason}")]
    TrialPointRefused { reason: String },
    /// The family proves that the fitted point is not the optimum of its objective, which falls
    /// below it along a boundary that the coefficients approach without reaching (#3003).
    /// Another point may still be a proper optimum below that boundary, so this is no verdict on
    /// the data (#3209, #4577).
    #[error("the fitted point is not the optimum: {reason}")]
    ModeNotIdentified { reason: String },
    /// The posterior at the mode has no covariance, and `evidence` says why: along a direction that
    /// no penalty reaches the likelihood has no information. A family that can take the Jeffreys
    /// prior is fitted again under it.
    #[error("the posterior is improper along a direction no penalty reaches: {reason}")]
    ImproperPosterior {
        evidence: crate::jeffreys_arming::JeffreysArmingEvidence,
        reason: String,
    },
    /// The outer smoothing search ended without a certified optimum, so no fit was assembled.
    ///
    /// `last_refusal` is the refusal of the search's last evaluation, or `None` if that one did
    /// not refuse. `search_inner_refusal` is the most recent `InnerSolveNotConverged` of any
    /// evaluation, which a later finite trial does not clear.
    ///
    /// The boundary that ends the fit (`FitFailure::ending_the_fit`) names the inner solve that
    /// decided it from these (#2943). Jeffreys arming reads `last_refusal` first and the other
    /// only when that one proves nothing; see [`Self::jeffreys_arming_evidence`].
    #[error("custom-family optimization error in fit_custom_family outer smoothing: {reason}")]
    OuterSmoothingFailed {
        reason: String,
        last_refusal: Option<Box<CustomFamilyError>>,
        search_inner_refusal: Option<Box<CustomFamilyError>>,
        /// The outer search's own verdict, which `reason` renders. It decides the failure's
        /// category: a search whose every seed was refused and one that did not converge have the
        /// same sentence here (#2937).
        outer_error: std::sync::Arc<crate::EstimationError>,
    },
}

impl CustomFamilyError {
    /// A numerical refusal at one trial point. Prefer it to the `From<String>` below, which only
    /// assumes that this is what the text means.
    pub fn trial_point(reason: impl Into<String>) -> Self {
        Self::TrialPointRefused {
            reason: reason.into(),
        }
    }

    /// The same error as a refusal of the trial point, for a boundary that evaluates at one rho
    /// (#2590). An error that already says so stays untouched: rendering it again would lose its
    /// variant and prefix its text twice (#2667).
    #[must_use]
    pub fn into_trial_point(self) -> Self {
        if self.is_trial_point_infeasible() {
            self
        } else {
            Self::TrialPointRefused {
                reason: self.to_string(),
            }
        }
    }

    /// The ray the inner joint Newton was still descending when it stopped, or `None` for every
    /// other refusal. Either kind says that the objective has no finite minimizer in reach along
    /// that direction at this `rho` (#979). The outer seed loop closes a
    /// [`DescendingRayExit::Closable`] ray by raising the strengths it names.
    ///
    /// The match has no wildcard arm, so a new terminal reason has to be classified.
    #[must_use]
    pub fn descending_ray_exit(&self) -> Option<DescendingRayExit<'_>> {
        let Self::InnerSolveNotConverged {
            terminal:
                Some(InnerConvergenceTerminalState::JointNewton {
                    termination_reason,
                    ..
                }),
            ..
        } = self
        else {
            return None;
        };
        match termination_reason {
            JointNewtonTerminalReason::StalledOnDescendingRay { ray, .. } => {
                Some(DescendingRayExit::Closable(ray))
            }
            JointNewtonTerminalReason::StalledOnUnpenalizedRay { .. } => {
                Some(DescendingRayExit::Unpenalized)
            }
            JointNewtonTerminalReason::CycleBudget
            | JointNewtonTerminalReason::SlowGeometricRate { .. }
            | JointNewtonTerminalReason::FullyRejectedAtTrustRegionFloor { .. }
            | JointNewtonTerminalReason::ResidualNotContracting { .. }
            | JointNewtonTerminalReason::NullPenalizedHessian { .. }
            | JointNewtonTerminalReason::NonFiniteCurvature { .. }
            | JointNewtonTerminalReason::NonFiniteInnerState { .. } => None,
        }
    }
}

impl From<String> for CustomFamilyError {
    /// A text cannot say whether the failure concerns the trial point or the problem, so the
    /// conversion has to assume one, and the two mistakes do not cost the same (#2590):
    ///
    /// * A structural failure taken for a local one comes back at every rho. The seed loop runs
    ///   out and the fit fails with the same reason, after a bounded number of cheap failures.
    /// * A local refusal taken for a structural one ends a fit that would have worked one rho
    ///   away (#2553).
    ///
    /// So it assumes a trial point. A caller that knows better builds the variant it means.
    fn from(value: String) -> Self {
        Self::TrialPointRefused { reason: value }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An inner solve that ended after 8 cycles, in a joint Newton solve for `reason`.
    fn not_converged(
        reason: Option<JointNewtonTerminalReason>,
        [kkt_residual, kkt_tol]: [Option<f64>; 2],
    ) -> CustomFamilyError {
        CustomFamilyError::InnerSolveNotConverged {
            cycles: 8,
            terminal: reason.map(|termination_reason| InnerConvergenceTerminalState::JointNewton {
                cycle: 8,
                stationarity_residual: 1.081e3,
                residual_tol: 1.338e-2,
                stationarity_scale: 1.0,
                step_inf: 7.314e-2,
                step_tol: 1.0e-8,
                resolvable_negative_curvature: false,
                best_stationarity_residual: 1.081e3,
                cycles_since_best_residual: 0,
                termination_reason,
            }),
            kkt_residual,
            kkt_tol,
            theta_dim: 2,
            rho_dim: 2,
            psi_dim: 0,
            cycle_budget: Some(8),
            carrying_block: Some("slope_surface".to_string()),
        }
    }

    #[test]
    fn a_fit_ending_refusal_wraps_only_an_uncertified_inner_solve_2943() {
        let refusal = not_converged(
            Some(JointNewtonTerminalReason::CycleBudget),
            [Some(1.081e3), Some(5.352e-2)],
        );
        assert!(refusal.is_trial_point_infeasible());
        assert!(
            refusal.terminal_inner_mode_evidence().is_none(),
            "a trial refusal is not the end of a fit"
        );

        let ended = CustomFamilyError::fit_ended_without_certified_inner_mode(refusal);
        assert!(
            !ended.is_trial_point_infeasible(),
            "no outer search remains once a fit has ended"
        );
        assert_eq!(
            ended.terminal_inner_mode_evidence(),
            Some(TerminalInnerModeEvidence {
                carrying_block: Some("slope_surface"),
                cycles: 8,
                cycle_budget: Some(8),
                kkt_residual: Some(1.081e3),
                kkt_tol: Some(5.352e-2),
                terminal_reason: Some("cycle_budget"),
            })
        );
        let message = ended.to_string();
        for words in [
            "ended without a certified inner mode",
            "8 of 8 cycle(s)",
            "carrying block: slope_surface",
        ] {
            assert!(message.contains(words), "missing {words:?} in: {message}");
        }
        assert!(
            !message.contains("step away"),
            "a fit that has ended must not say the outer search may step away: {message}"
        );

        let other = CustomFamilyError::TrialPointRefused {
            reason: "indefinite active face".to_string(),
        };
        let passed = CustomFamilyError::fit_ended_without_certified_inner_mode(other);
        assert!(
            matches!(passed, CustomFamilyError::TrialPointRefused { .. }),
            "only an uncertified inner solve is marked as a fit ending"
        );
        assert!(passed.terminal_inner_mode_evidence().is_none());
    }

    #[test]
    fn regrading_a_trial_point_refusal_does_not_prefix_it_twice_2667() {
        let inner = CustomFamilyError::trial_point(
            "synthetic outer objective failure: block[0] evaluate()",
        );
        let regraded = inner.clone().into_trial_point();
        assert_eq!(
            regraded
                .to_string()
                .matches("inner solve refused this trial point:")
                .count(),
            1,
            "an error that already answers the question must not be re-wrapped: {regraded}"
        );
        assert_eq!(regraded.to_string(), inner.to_string());
        assert!(regraded.is_trial_point_infeasible());

        // An error that does NOT answer the question is genuinely reclassified,
        // and keeps its own text as the reason.
        let structural = CustomFamilyError::DimensionMismatch {
            reason: "log-lambda length mismatch: got 3, expected 4".to_string(),
        };
        let structural_text = structural.to_string();
        let regraded = structural.into_trial_point();
        assert!(regraded.is_trial_point_infeasible());
        assert!(
            regraded.to_string().contains(&structural_text),
            "reclassification must not drop the original text: {regraded}"
        );
    }

    /// #2600: "no diagnostic on this path" and "the residual is 4e5x tol" call
    /// for different next steps, so the message names a missing side and prints
    /// a comparison only where both sides were measured.
    #[test]
    fn a_missing_kkt_side_is_named_and_not_reported_as_a_comparison_2600() {
        for (kkt_residual, kkt_tol, words) in [
            (None, None, "emits no typed projected-KKT diagnostic"),
            (
                Some(1.906428e0),
                Some(8.307952e-4),
                "|r|_inf=1.906428e0 against tol=8.307952e-4",
            ),
            (Some(4.069e3), None, "no stationarity tolerance was recorded"),
        ] {
            let msg = not_converged(None, [kkt_residual, kkt_tol]).to_string();
            assert!(msg.contains(words), "missing {words:?} in: {msg}");
            assert!(!msg.contains("None against"), "{msg}");
        }
    }

    /// A solve that came within 1.9x of its tolerance and then drifted says so
    /// (#2600), and prints the scale-relative residual by which two refusals
    /// can be ranked, which residual over tolerance cannot (gam#2713).
    #[test]
    fn a_joint_newton_ending_reports_its_best_and_its_relative_residual_2600_2713() {
        let msg = InnerConvergenceTerminalState::JointNewton {
            cycle: 52,
            stationarity_residual: 1.906428e0,
            residual_tol: 8.307952e-4,
            stationarity_scale: 829.7952,
            step_inf: 4.958893e0,
            step_tol: 8.493315e-5,
            resolvable_negative_curvature: true,
            best_stationarity_residual: 1.578e-3,
            cycles_since_best_residual: 27,
            termination_reason: JointNewtonTerminalReason::CycleBudget,
        }
        .to_string();
        let relative = relative_stationarity(1.906428e0, 829.7952);
        for words in [
            "stationarity_residual=1.906428e0",
            "best_stationarity_residual=1.578000e-3",
            "27 cycle(s) before this one",
            &format!("relative_stationarity={relative:.6e}"),
            "scale=",
        ] {
            assert!(msg.contains(words), "missing {words:?} in: {msg}");
        }
    }

    /// The scale-free end of [`relative_stationarity`]: with no scale to be
    /// relative to, the criterion is the absolute residual against `inner_tol`,
    /// NOT a division by zero.
    #[test]
    fn relative_stationarity_degrades_to_the_absolute_residual_at_zero_scale_2713() {
        let absolute = relative_stationarity(3.7e-9, 0.0);
        assert!(
            absolute.to_bits() == 3.7e-9_f64.to_bits(),
            "with no scale the criterion is the absolute residual, got {absolute:.6e}"
        );
    }

    /// gam#2590: a refusal that crosses a `String` boundary stays a retreat of
    /// the outer search and does not end the fit as an invalid input does.
    #[test]
    fn a_string_boundary_refusal_is_recoverable_not_invalid_input_2590() {
        let err = CustomFamilyError::from("no Laplace mode at this rho".to_string());
        assert!(matches!(err, CustomFamilyError::TrialPointRefused { .. }));
        assert!(err.is_trial_point_infeasible());
        assert!(err.to_string().contains("no Laplace mode at this rho"));
        assert!(
            !CustomFamilyError::InvalidInput {
                context: "c",
                reason: "r".to_string(),
            }
            .is_trial_point_infeasible()
        );
    }

    #[test]
    fn every_non_converged_joint_newton_exit_names_its_reason_2695() {
        for (reason, words) in [
            (
                JointNewtonTerminalReason::NullPenalizedHessian {
                    residual: 3.807134e2,
                    residual_tol: 2.790772e-3,
                    nullity: 2,
                },
                "the penalized Hessian has 2 null directions",
            ),
            (
                JointNewtonTerminalReason::NonFiniteCurvature { cycle: 12 },
                "non-finite curvature at cycle 12",
            ),
            (
                JointNewtonTerminalReason::NonFiniteInnerState {
                    residual: f64::NAN,
                    objective: 4.0e1,
                    log_likelihood: f64::NEG_INFINITY,
                },
                "non-finite inner state: stationarity residual=NaN, log-likelihood=-inf",
            ),
            (
                JointNewtonTerminalReason::ResidualNotContracting {
                    rate_per_cycle: 1.1096,
                    window_cycles: 16,
                    residual: 3.252e1,
                    residual_tol: 6.525e-7,
                },
                "did not contract over the last 16 cycles (1.1096x per cycle)",
            ),
        ] {
            let text = reason.to_string();
            assert!(text.contains(words), "missing {words:?} in: {text}");
            assert!(!text.contains("cycle budget") && !text.contains("objective="), "{text}");
            let refusal = not_converged(Some(reason), [None; 2]).to_string();
            assert!(refusal.contains(words), "missing {words:?} in: {refusal}");
        }
    }

    #[test]
    fn descending_ray_exit_reads_every_ray_carrying_terminal_reason_979() {
        let ray = RayRestoration {
            block: 1,
            rho_indices: vec![2],
            log_strength_ratio: 0.75,
            likelihood_slope: -3.0,
            penalty_slope: 1.4,
            block_step_inf: 0.2,
            direction: std::sync::Arc::from(vec![0.1, -0.2, 0.3]),
        };
        let refusal = |reason| not_converged(Some(reason), [None; 2]);
        let stalled = refusal(JointNewtonTerminalReason::StalledOnDescendingRay {
            residual: 1.0e-1,
            residual_tol: 1.0e-6,
            cycles: 9,
            ray: ray.clone(),
        });
        assert_eq!(
            stalled.descending_ray_exit(),
            Some(DescendingRayExit::Closable(&ray))
        );

        // Negative controls: a residual that did not contract, and a refusal
        // that is not an inner exit, carry no ray.
        let not_contracting = refusal(JointNewtonTerminalReason::ResidualNotContracting {
            rate_per_cycle: 1.2,
            window_cycles: 4,
            residual: 1.0e-1,
            residual_tol: 1.0e-6,
        });
        assert_eq!(not_contracting.descending_ray_exit(), None);
        assert_eq!(
            CustomFamilyError::trial_point("no Laplace mode at this rho").descending_ray_exit(),
            None
        );
    }

    /// gam#4577: the not-identified verdict keeps its own variant for a caller
    /// reading the type, also where a search over whole fits steps back from it.
    #[test]
    fn mode_not_identified_keeps_its_type_4577() {
        let refusal = || CustomFamilyError::ModeNotIdentified {
            reason: "the fitted objective 1.0e0 is not below the frozen-time limit 9.0e-1".to_string(),
        };
        assert!(refusal().is_trial_point_infeasible());
        assert_eq!(refusal().variant_name(), "CustomFamilyError::ModeNotIdentified");
        assert_eq!(refusal().failure_category(), crate::FailureCategory::Convergence);
        assert!(matches!(
            refusal().into_trial_point(),
            CustomFamilyError::ModeNotIdentified { .. }
        ));
        assert!(
            refusal()
                .to_string()
                .starts_with("the fitted point is not the optimum: the fitted objective")
        );
    }
}

impl CustomFamilyError {
    /// Whether this failure concerns only the trial point it was raised at, or the whole outer
    /// run. The variant decides, never the text (#2553), and the match has no wildcard arm, so
    /// whoever adds a variant has to decide.
    #[must_use]
    pub fn is_trial_point_infeasible(&self) -> bool {
        match self {
            Self::InnerSolveNotConverged { .. } => true,
            // The refusal becomes true or false by moving theta (#2590).
            Self::TrialPointRefused { .. }
            | Self::ModeNotIdentified { .. }
            | Self::ImproperPosterior { .. } => true,
            // Facts about the configuration, the data or the numerics at every theta.
            Self::InvalidInput { .. }
            | Self::Optimization { .. }
            | Self::DimensionMismatch { .. }
            | Self::NumericalFailure { .. }
            | Self::ConstraintViolation { .. }
            | Self::UnsupportedConfiguration { .. }
            | Self::BasisDecompositionFailed { .. }
            | Self::IdentifiabilityFailure { .. }
            // The whole search refused. Its last refusal is there to be read, not graded again.
            | Self::OuterSmoothingFailed { .. }
            // The fit is over: no search is left that could step away (#2943).
            | Self::FitEndedWithoutCertifiedInnerMode { .. } => false,
        }
    }

    /// The fixed category of this failure (#2937). No wildcard arm, as in
    /// [`Self::is_trial_point_infeasible`].
    #[must_use]
    pub fn failure_category(&self) -> crate::FailureCategory {
        use crate::FailureCategory;
        match self {
            // An optimizer ended without its certificate.
            Self::Optimization { .. }
            | Self::InnerSolveNotConverged { .. }
            | Self::FitEndedWithoutCertifiedInnerMode { .. }
            // At this boundary a refused trial point means that the search never found one
            // it could evaluate.
            | Self::TrialPointRefused { .. }
            | Self::ModeNotIdentified { .. }
            | Self::ImproperPosterior { .. } => FailureCategory::Convergence,
            Self::OuterSmoothingFailed { outer_error, .. } => outer_error.failure_category(),
            Self::InvalidInput { .. }
            | Self::UnsupportedConfiguration { .. }
            // Refused block specifications: duplicate names, bound layouts.
            | Self::ConstraintViolation { .. }
            | Self::IdentifiabilityFailure { .. } => FailureCategory::Input,
            Self::DimensionMismatch { .. } => FailureCategory::Invariant,
            Self::NumericalFailure { .. } | Self::BasisDecompositionFailed { .. } => {
                FailureCategory::Numerical
            }
        }
    }

    /// Who has to act on this failure, as every front end asks. A configuration that the family
    /// does not implement is a defect of the request; the rest follows [`Self::failure_category`].
    #[must_use]
    pub fn error_category(&self) -> crate::ErrorCategory {
        match self {
            Self::UnsupportedConfiguration { .. } => crate::ErrorCategory::Formula,
            Self::OuterSmoothingFailed { outer_error, .. } => outer_error.error_category(),
            _ => self.failure_category().error_category(),
        }
    }

    /// The `Enum::Variant` name that a front end prints beside the message (#2937). A refusal of
    /// the whole search is named by the outer verdict it carries.
    #[must_use]
    pub fn variant_name(&self) -> &'static str {
        match self {
            Self::InvalidInput { .. } => "CustomFamilyError::InvalidInput",
            Self::Optimization { .. } => "CustomFamilyError::Optimization",
            Self::DimensionMismatch { .. } => "CustomFamilyError::DimensionMismatch",
            Self::NumericalFailure { .. } => "CustomFamilyError::NumericalFailure",
            Self::ConstraintViolation { .. } => "CustomFamilyError::ConstraintViolation",
            Self::UnsupportedConfiguration { .. } => "CustomFamilyError::UnsupportedConfiguration",
            Self::InnerSolveNotConverged { .. } => "CustomFamilyError::InnerSolveNotConverged",
            Self::BasisDecompositionFailed { .. } => "CustomFamilyError::BasisDecompositionFailed",
            Self::IdentifiabilityFailure { .. } => "CustomFamilyError::IdentifiabilityFailure",
            Self::TrialPointRefused { .. } => "CustomFamilyError::TrialPointRefused",
            Self::ModeNotIdentified { .. } => "CustomFamilyError::ModeNotIdentified",
            Self::ImproperPosterior { .. } => "CustomFamilyError::ImproperPosterior",
            Self::OuterSmoothingFailed { outer_error, .. } => outer_error.variant_name(),
            Self::FitEndedWithoutCertifiedInnerMode { .. } => {
                "CustomFamilyError::FitEndedWithoutCertifiedInnerMode"
            }
        }
    }

    /// The error of a fit that ended on `refusal`: an [`Self::InnerSolveNotConverged`] is wrapped
    /// whole as [`Self::FitEndedWithoutCertifiedInnerMode`], any other refusal stays as it is.
    ///
    /// Call it only where a fit is handed to its caller. Inside a trial the refusal must stay
    /// `InnerSolveNotConverged`, which the outer search steps away from (#2943).
    #[must_use]
    pub fn fit_ended_without_certified_inner_mode(refusal: CustomFamilyError) -> CustomFamilyError {
        match refusal {
            refusal @ Self::InnerSolveNotConverged { .. } => {
                Self::FitEndedWithoutCertifiedInnerMode {
                    refusal: Box::new(refusal),
                }
            }
            other => other,
        }
    }

    /// The facts of a fit that ended without a certified inner mode; `None` for every other error.
    #[must_use]
    pub fn terminal_inner_mode_evidence(&self) -> Option<TerminalInnerModeEvidence<'_>> {
        let Self::FitEndedWithoutCertifiedInnerMode { refusal } = self else {
            return None;
        };
        let Self::InnerSolveNotConverged {
            cycles,
            terminal,
            kkt_residual,
            kkt_tol,
            cycle_budget,
            carrying_block,
            ..
        } = refusal.as_ref()
        else {
            return None;
        };
        Some(TerminalInnerModeEvidence {
            carrying_block: carrying_block.as_deref(),
            cycles: *cycles,
            cycle_budget: *cycle_budget,
            kkt_residual: *kkt_residual,
            kkt_tol: *kkt_tol,
            terminal_reason: terminal
                .as_ref()
                .map(InnerConvergenceTerminalState::reason_label),
        })
    }


}

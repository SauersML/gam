use crate::active_set::ConstraintKktDiagnostics;
use crate::estimate::EstimationError;
use crate::estimate::reml::penalized_root::PenalizedRoot;
use gam_linalg::matrix::{DesignMatrix, ReparamOperator, SignedWeightsView, SymmetricMatrix};
use gam_problem::LinearInequalityConstraints;
use gam_problem::{Coefficients, GlmLikelihoodSpec, InverseLink, LinearPredictor};
use gam_terms::construction::ReparamResult;
use ndarray::{ArcArray1, Array1, Array2, ArrayView1};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::{compute_observed_hessian_curvature_arrays, computeworkingweight_derivatives_from_eta};

/// Whether the solve operates in sparse-native or dense-transformed coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PirlsLinearSolvePath {
    DenseTransformed,
    SparseNative,
}

/// The basis of a P-IRLS result: the reparameterization's `Qs`, or the design's own (`Qs = I`), in
/// which a sparse solve and a Gaussian fit without constraints stay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PirlsCoordinateFrame {
    TransformedQs,
    Original,
}

/// Firth bias-reduction diagnostics at convergence.
#[derive(Debug, Clone, Default)]
pub enum FirthDiagnostics {
    #[default]
    Inactive,
    Active {
        jeffreys_logdet: f64,
        /// `∂Φ/∂η`, row by row.
        eta_score: Array1<f64>,
    },
}

impl FirthDiagnostics {
    #[inline]
    pub fn jeffreys_logdet(&self) -> Option<f64> {
        match self {
            Self::Inactive => None,
            Self::Active {
                jeffreys_logdet, ..
            } => Some(*jeffreys_logdet),
        }
    }
}

/// Which information matrix the penalized Hessian carries at the current
/// PIRLS iterate.
///
/// Canonical links (logit-Binomial, log-Poisson) have W_obs == W_Fisher, so
/// the two choices coincide. Non-canonical links (probit, cloglog, mixture,
/// flexible, Gamma-log, ...) need observed information W_obs = W_Fisher -
/// (y - mu) * B for the outer REML/Laplace log|H| and trace terms to be
/// exact; Fisher weights alone yield a PQL-type surrogate. The kind is a
/// property of the model, never of the solve history (#3962): a model that
/// supports observed information iterates on it at every iterate, and an
/// indefinite observed Hessian away from the mode is answered by the Newton
/// direction's Gill–Murray modification and the LM damping, not by switching
/// to a different likelihood surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HessianCurvatureKind {
    /// Expected (Fisher) information: W_Fisher = h'^2 / (phi * V(mu)).
    /// The iteration matrix of a model without observed-information support.
    Fisher,
    /// Observed information: W_obs = W_Fisher - (y - mu) * B.
    /// Required for the outer REML log|H| and trace terms (exact Laplace).
    Observed,
}

/// The exported Laplace curvature kind used for the outer REML criterion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExportedLaplaceCurvature {
    ObservedExact,
    ExpectedInformationSurrogate,
    InvalidObservedCurvature {
        min_eigenvalue: f64,
        pd_tolerance: f64,
        gradient_norm: f64,
    },
}

/// Working state at a PIRLS iterate: gradient, Hessian, deviance, etc.
#[derive(Debug, Clone)]
pub struct WorkingState {
    pub eta: LinearPredictor,
    pub gradient: Array1<f64>,
    pub hessian: gam_linalg::matrix::SymmetricMatrix,
    /// Inner data log-kernel. A profiled Gaussian stores exactly `-D/2` for
    /// conventional deviance `D`; likelihoods with a resolved physical scale
    /// store the strict eta-space log-likelihood omitting response constants.
    pub log_likelihood: f64,
    pub deviance: f64,
    /// The magnitude `deviance` accumulates before any cancellation: the sum of
    /// its per-row pieces' absolute values. A family whose unit deviances share a
    /// sign stores `|deviance|`. A likelihood whose per-row pieces cancel (a
    /// survival cumulative hazard against its event log terms) stores the pieces'
    /// absolute sum, which is what the deviance's rounding scales with (#2627).
    pub deviance_magnitude: f64,
    pub penalty_term: f64,
    pub firth: FirthDiagnostics,
    pub hessian_curvature: HessianCurvatureKind,
    // Natural scale of the penalized gradient, used to form a scale-invariant
    // KKT certificate: [`penalized_gradient_natural_scale`] of the terms whose
    // combination is the gradient, ||X'W eta||_2 + ||X'W z||_2 + ||S*beta||_2.
    // Under stochastic noise the score operands scale as O(sqrt(n)) or faster,
    // so an absolute ||g||_2 < tol test rejects fits whose normalized
    // stationarity residual is already negligible. Convergence uses
    // ||g||_2 / this.
    pub gradient_natural_scale: f64,
}

impl WorkingState {
    /// Value minimized by PIRLS for this fully evaluated state.
    #[inline]
    pub fn penalized_objective(&self) -> f64 {
        0.5 * (self.deviance + self.penalty_term)
    }

    #[inline]
    pub fn jeffreys_logdet(&self) -> Option<f64> {
        self.firth.jeffreys_logdet()
    }

    /// Scale-invariant relative gradient residual
    /// `‖g‖ / (‖XᵀWη‖ + ‖XᵀWz‖ + ‖S·β‖)`.
    ///
    /// `g_norm` is the projected/constrained stationarity residual in the
    /// current PIRLS basis; the denominator is the natural magnitude of the
    /// penalized gradient `g = score + S·β`, so the ratio carries no units: it
    /// is unchanged when the objective is rescaled (`F → c·F`) and when the
    /// coefficients are (`β → β/d`, which rescales every gradient by `d`). An
    /// additive constant in the denominator (the former `1 + …`) would give the
    /// ratio the gradient's own units, and then a response recorded in small
    /// units, whose gradients are all tiny, would certify any iterate: a
    /// canonical inverse-Gaussian fit stopped after two P-IRLS steps at edf
    /// 1.4 where the same data in larger units took nine steps to its edf-13
    /// mode, so its REML surface read the `λ → ∞` plateau. A zero residual is exactly stationary
    /// whatever its scale; a nonzero residual on a zero natural scale is not
    /// resolved by this ratio (it is infinite) and is left to the exact Newton
    /// decrement.
    #[inline]
    pub fn relative_gradient_norm(&self, g_norm: f64) -> f64 {
        relative_gradient_residual(g_norm, self.gradient_natural_scale)
    }

    /// Strict KKT acceptance: the relative stationarity residual
    /// [`Self::relative_gradient_norm`] is below `tol`.
    ///
    /// The certificate is dimensionless, so `tol` means the same thing at
    /// every sample size and in every response unit. At large `n` the score
    /// and `S·β` grow together (both `O(√n)` for standardized columns), so the
    /// ratio does not tighten with `n` the way an absolute `‖g‖ < τ` test does.
    /// Ill-conditioned states whose gradient stays large while `H⁻¹g` is below
    /// the objective's rounding are certified by the exact Newton decrement,
    /// the solver's other acceptance.
    #[inline]
    pub fn certifies_kkt(&self, g_norm: f64, tol: f64) -> bool {
        self.relative_gradient_norm(g_norm) < tol
    }

    /// Near-stationary band (10× the strict KKT tolerance) on the same
    /// dimensionless residual. Used as a "good-enough" plateau check
    /// that classifies a fit as `StalledAtValidMinimum` rather than as a
    /// hard non-convergence. The band is `10 · tol` without a
    /// floor — a caller asking for `tol = 1e-12` gets a 1e-11 band, not
    /// the 1e-5 the old `tol.max(1e-6) * 10` formula silently widened it
    /// to. The 1e-6 floor was masking real convergence regressions
    /// (e.g. an LM-ridge induced 2.5e-8 bias visible only when the user
    /// asked for sub-1e-6 precision).
    #[inline]
    pub(crate) fn near_stationary_kkt(&self, g_norm: f64, tol: f64) -> bool {
        self.relative_gradient_norm(g_norm) <= tol * 10.0
    }
}

/// `‖g‖ / natural_scale`, the dimensionless stationarity residual of
/// [`WorkingState::relative_gradient_norm`], with an exactly zero residual
/// reading zero on any natural scale (including zero).
#[inline]
pub fn relative_gradient_residual(g_norm: f64, natural_scale: f64) -> f64 {
    if g_norm == 0.0 {
        0.0
    } else {
        g_norm / natural_scale
    }
}

/// Natural scale of the penalized gradient `g = XᵀW(η − z) + S_λβ`: the norms
/// of the terms whose combination forms it, `‖XᵀWη‖ + ‖XᵀWz‖ + ‖S_λβ‖`.
///
/// The scale is read at the optimum, where `g` cancels, so it has to be built
/// from the operands of that cancellation rather than from any part of the
/// result. The score `XᵀW(η − z)` is itself cancelled: at an interior optimum
/// of an unpenalised coefficient `S_λβ = 0` and the score is rounding-level,
/// so a scale `‖score‖ + ‖S_λβ‖` collapsed to the gradient's own magnitude and
/// the stationarity ratio read about 1 on a fully converged fit (#3339).
/// `XᵀWη` and `XᵀWz` are the P-IRLS analogue of the metric projection's `Hβ`
/// and `rhs`: they are what the score subtracts, they stay at the data's
/// magnitude however well the fit has converged, and they scale with the
/// objective (`W → cW`) and with the coefficients (`X → XD`) exactly as the
/// gradient does, so the ratio stays unit-free. By the triangle inequality the
/// scale is never smaller than `‖score‖ + ‖S_λβ‖`.
///
/// `xt_w_eta` and `xt_w_z` must be in the basis the gradient is reported in,
/// and `s_beta` is the penalty's shifted gradient `S_λβ − shift` the producer
/// added to the score.
#[inline]
pub fn penalized_gradient_natural_scale(
    xt_w_eta: &Array1<f64>,
    xt_w_z: &Array1<f64>,
    s_beta: &Array1<f64>,
) -> f64 {
    array1_l2_norm(xt_w_eta) + array1_l2_norm(xt_w_z) + array1_l2_norm(s_beta)
}

/// Numerically stable Euclidean norm of an `Array1<f64>`.
///
/// Used to assemble the penalized-gradient natural scale at every
/// `WorkingState` construction site (main GAM, identity-link short circuit,
/// survival, test mocks). Centralizing here avoids drift between sites and
/// makes the convergence certificate's denominator a single source of truth.
///
/// One pass, no allocation, O(p). At p≈10⁴ the cost is ≪ the O(np²) PIRLS
/// inner work, so this is free in any setting where it matters.
#[inline]
pub fn array1_l2_norm(v: &Array1<f64>) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Per-iteration PIRLS diagnostic info reported to the callback.
#[derive(Clone, Debug)]
pub struct WorkingModelIterationInfo {
    pub iteration: usize,
    pub deviance: f64,
    pub gradient_norm: f64,
    pub step_size: f64,
    pub step_halving: usize,
}

/// Result of the inner `runworking_model_pirls` loop.
#[derive(Clone)]
pub struct WorkingModelPirlsResult {
    pub beta: Coefficients,
    pub state: WorkingState,
    pub status: PirlsStatus,
    pub iterations: usize,
    pub lastgradient_norm: f64,
    pub last_deviance_change: f64,
    pub last_step_size: f64,
    pub last_step_halving: usize,
    pub max_abs_eta: f64,
    pub constraint_kkt: Option<ConstraintKktDiagnostics>,
    /// The KKT tolerance this solve's convergence certificate was actually
    /// decided against (`WorkingModelPirlsOptions::convergence_tolerance`).
    ///
    /// Carried because a refusal that says "the inner mode did not converge"
    /// is unreadable without it: the certificate is
    /// `‖g‖/natural scale < tol`, and the bound moves
    /// with `tol`, which the REML caller tightens to the outer-derivative
    /// tolerance `reml_tolerance/100`. Without this number
    /// a reader cannot tell a fit that stalled from a fit that was asked for
    /// more precision than the inner solver's own tolerances can deliver
    /// (#2705 group B).
    ///
    /// `None` where no certificate was evaluated at all — the zero-iteration
    /// closed-form syntheses, which are exact and have nothing to certify. An
    /// absent measurement stays absent rather than borrowing the configured
    /// tolerance as if it had decided something.
    pub final_kkt_tolerance: Option<f64>,
    /// Levenberg-Marquardt damping coefficient at the last accepted
    /// inner iter. Used by the REML runtime to seed the next PIRLS call
    /// at the same outer fit, avoiding 4-6 iters of damping rediscovery
    /// when the geometry calls for `λ_LM > 1e-6`.
    pub final_lm_lambda: f64,
    /// Gain ratio (`actual_reduction / predicted_reduction`) at the
    /// last accepted inner iter. `None` when no step was accepted
    /// (rejection-exhausted, MaxIterationsReached without acceptance).
    /// Programmatic counterpart to the per-iter `[PIRLS lm-trajectory]`
    /// log line's `accept_rho` field — the log is grep-only, this
    /// field is queryable by the outer schedule and convergence guard.
    /// Values near 1.0 indicate the quadratic model is faithful;
    /// values much smaller indicate the LM model is over-stating
    /// predicted reduction and the inner Newton may benefit from
    /// shorter steps.
    pub final_accept_rho: Option<f64>,
    /// Minimum penalized objective (`½(state.deviance + state.penalty_term)`)
    /// observed across all iterations whose state was computed during the
    /// inner P-IRLS loop. The penalized objective is monotonically decreasing
    /// along any descent path the inner solver takes, so this minimum is a
    /// diagnostic that remains meaningful even when the solver hit its
    /// iteration cap before reaching the mode. `f64::INFINITY`
    /// when no state was ever computed (paths that synthesize a result
    /// without iterating, e.g. zero-iteration warm-only paths).
    pub min_penalized_deviance: f64,
    pub exported_laplace_curvature: ExportedLaplaceCurvature,
}

/// The status of the P-IRLS convergence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PirlsStatus {
    /// Converged successfully within tolerance.
    Converged,
    /// Reached the iteration limit at a near-stationary checkpoint whose local
    /// gradient/Hessian diagnostics look minimum-like. This remains a
    /// non-converged checkpoint; only `Converged` may mint a fit.
    StalledAtValidMinimum,
    /// Reached maximum iterations without converging.
    MaxIterationsReached,
    /// Levenberg-Marquardt step search exhausted its retry budget (damping λ
    /// reached its ceiling, attempts counter expired, or λ went non-finite)
    /// before the projected gradient entered the near-stationary band. Distinct
    /// from `MaxIterationsReached`, which means the outer iteration counter
    /// itself ran out — that exhaustion is a "looped 100×, made progress each
    /// time but never converged" signal, while this one is a "no acceptable
    /// step direction even after damping" signal pointing at curvature trouble
    /// or saturated likelihoods.
    LmStepSearchExhausted,
    /// Fitting process became unstable, likely due to perfect separation.
    Unstable,
}

impl PirlsStatus {
    /// Whether the inner loop concluded without producing a usable mode.
    /// Both the iteration-cap and LM-exhausted exits should be treated the
    /// same by callers that just want to know "did we get a valid solution?".
    #[inline]
    pub(crate) const fn is_failed_max_iterations(self) -> bool {
        matches!(
            self,
            PirlsStatus::MaxIterationsReached | PirlsStatus::LmStepSearchExhausted
        )
    }

    /// Short human-readable label for reports and diagnostics. Stable text
    /// (not the `Debug` rendering) so report output does not silently change if
    /// the variant identifiers are ever renamed.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            PirlsStatus::Converged => "Converged",
            PirlsStatus::StalledAtValidMinimum => "Stalled at valid minimum",
            PirlsStatus::MaxIterationsReached => "Max iterations reached",
            PirlsStatus::LmStepSearchExhausted => "LM step search exhausted",
            PirlsStatus::Unstable => "Unstable (possible separation)",
        }
    }

    /// Whether this status represents a clean convergence to the mode. Only
    /// `Converged` qualifies; every other state carries a caveat a reader
    /// should see flagged.
    #[inline]
    pub const fn is_converged(self) -> bool {
        matches!(self, PirlsStatus::Converged)
    }
}

/// Holds the result of a converged P-IRLS inner loop for a fixed rho.
///
/// # Basis of Returned Tensors
///
/// **IMPORTANT:** All vector and matrix outputs in this struct (`beta_transformed`,
/// `penalized_hessian_transformed`) are in the **stable, transformed basis**
/// that was computed for the given set of smoothing parameters.
///
/// To obtain coefficients in the original, interpretable basis, the caller must
/// back-transform them using the `qs` matrix from the `reparam_result` field:
/// `beta_original = reparam_result.qs.dot(&beta_transformed)`
///
/// # Fields
///
/// * `beta_transformed`: The estimated coefficient vector in the STABLE, TRANSFORMED basis.
/// * `penalized_hessian_transformed`: The penalized Hessian matrix at convergence
///   (`X'W_H X + S_λ`, with `W_H` equal to Fisher or observed curvature,
///   depending on the accepted PIRLS step) in the STABLE, TRANSFORMED basis.
/// * `deviance`: The final deviance value. This is family-specific:
///    - Gaussian identity: weighted residual sum of squares.
///    - Binomial families: binomial deviance.
///    - Poisson log: Poisson deviance.
///    - Gamma log: Gamma unit deviance scaled by the fitted Gamma shape.
/// * `finalweights`: The final Hessian-side working weights at convergence.
/// * `solveweights`: The final score-side Fisher weights used in
///   `X'W(z-eta) - S beta`.
/// * `reparam_result`: Contains the transformation matrix (`qs`) and other reparameterization data.
///
/// # Point Estimate: Posterior Mode (MAP)
///
/// The coefficients returned by PIRLS are the **posterior mode** (Maximum A Posteriori estimate),
/// not the posterior mean. For risk predictions, the posterior mean is theoretically preferable
/// mode ≈ mean and it doesn't matter. For asymmetric posteriors (rare events, boundary effects),
/// the mean would give more accurate calibrated probabilities. To obtain the posterior mean,
/// one would need MCMC sampling from the posterior and average f(patient, β) over samples.
#[derive(Clone)]
pub struct PirlsResult {
    pub likelihood: GlmLikelihoodSpec,
    // Coefficients and Hessian are now in the STABLE, TRANSFORMED basis
    pub beta_transformed: Coefficients,
    pub penalized_hessian_transformed: SymmetricMatrix,
    // Single stabilized Hessian for consistent cost/gradient computation
    pub stabilizedhessian_transformed: SymmetricMatrix,

    // The unpenalized deviance, calculated from mu and y
    pub deviance: f64,

    // Effective degrees of freedom at the solution
    pub edf: f64,

    // The penalty term, calculated stably within P-IRLS.
    // This is beta_transformed' * S_transformed * beta_transformed; no
    // stabilization ridge is added (#2901 V22).
    pub stable_penalty_term: f64,

    /// Firth diagnostics in the converged PIRLS state.
    pub firth: FirthDiagnostics,

    // Diagonal weights defining the Hessian surface returned to outer REML/LAML.
    //
    // For canonical links Fisher = Observed identically. For non-canonical links,
    // PIRLS always recomputes observed weights at the accepted β̂ in a
    // post-convergence finalization step (see "Post-convergence Laplace curvature
    // finalization"), so `finalweights` carries the *observed-information* diagonal
    // whenever the model supports it. Exact label of what these represent is in
    // `exported_laplace_curvature`, which also carries the inertia certificate of
    // the observed Hessian at β̂.
    // #1868: the length-`n` row fields are `ArcArray1` (reference-counted
    // ndarray, O(1) clone) so the criterion-only ρ path can share the
    // once-built row bundle across trials instead of re-materialising these
    // placeholders per callback. On the exact path they
    // are built owned and moved into the shared representation via
    // `.into_shared()` (O(1) — no element copy). `ArcArray1` is an `ArrayBase`,
    // so reads (indexing, iteration, `.dot`, `&a - &b`, `.len`, `.view`) work
    // unchanged; only sites needing an owned `Array1`/`&Array1` take
    // `.to_owned()`/`.view()`.
    pub finalweights: ArcArray1<f64>,
    // Additional PIRLS state captured at the accepted step to support
    // cost/gradient consistency in the outer optimization
    pub final_offset: ArcArray1<f64>,
    pub final_eta: ArcArray1<f64>,
    pub finalmu: ArcArray1<f64>,
    /// Score-side Fisher weights used in `X'W(z-eta) - S beta`.
    pub solveweights: ArcArray1<f64>,
    pub solveworking_response: ArcArray1<f64>,
    pub solvemu: ArcArray1<f64>,
    pub solve_dmu_deta: ArcArray1<f64>,
    pub solve_d2mu_deta2: ArcArray1<f64>,
    pub solve_d3mu_deta3: ArcArray1<f64>,
    /// First eta-derivative of the diagonal Hessian curvature W_H(eta):
    /// c_i := dW_i/deta_i at the accepted PIRLS solution.
    ///
    /// This carries 3rd-order likelihood information used in exact dH/dρ
    /// terms for outer LAML derivatives.
    pub solve_c_array: ArcArray1<f64>,
    /// Exact certificate that at least one entry of `solve_c_array` is nonzero.
    ///
    /// Assembly uses this to choose the intrinsic-Hessian correction. Carrying
    /// the fact from row finalization prevents every value-only REML probe from
    /// rescanning all observations; Gaussian identity stamps `false`
    /// analytically because its working curvature is eta-invariant (#2435).
    pub solve_c_nontrivial: bool,
    /// Second eta-derivative of the diagonal Hessian curvature W_H(eta):
    /// d_i := d²W_i/deta_i² at the accepted PIRLS solution.
    ///
    /// This carries 4th-order likelihood information used in exact d²H/dρ²
    /// terms for the outer LAML Hessian.
    pub solve_d_array: ArcArray1<f64>,

    // Keep all other fields as they are
    pub status: PirlsStatus,
    pub iteration: usize,
    pub max_abs_eta: f64,
    pub lastgradient_norm: f64,
    /// Natural scale of the penalized gradient at the accepted PIRLS state,
    /// equal to ‖Xᵀ(weighted residual)‖₂ + ‖Sβ‖₂ (+ ridge·‖β‖₂ when active).
    /// Mirrors `WorkingState::gradient_natural_scale` so that callers reading
    /// `PirlsResult` directly (e.g. diagnostics) can form
    /// the scale-invariant residual r_g = ‖g‖ / (1 + this) without rebuilding
    /// the score and penalty norms.
    pub gradient_natural_scale: f64,
    /// Penalized inner KKT residual `r = ∇_β L_pen(β̂) = Sβ̂ − ∇ℓ(β̂) (+ridge·β̂)`
    /// at the accepted P-IRLS iterate, in the STABLE/TRANSFORMED coefficient
    /// basis (the same frame as `beta_transformed` and the transformed penalized
    /// Hessian). This is the exact vector whose L2 norm `lastgradient_norm`
    /// records (see `WorkingState::gradient`, assembled as `Xᵀ(η−z)·w + Sβ`,
    /// which equals `Sβ − ∇ℓ` because `Xᵀ(η−z)·w = −∇ℓ`). Storing the vector —
    /// not just its norm — lets the outer REML/LAML evaluator engage the
    /// inner-KKT envelope correction `Ṽ = V − ½·rᵀH⁻¹r` on design-moving
    /// flexible-link and ψ/anisotropy paths, where the inner solve certifies β̂
    /// at a finite KKT tolerance short of exact stationarity. The
    /// correction and its θ-gradient vanish as `r → 0`, so a fully-converged
    /// fit is unchanged. See [`crate::model_types::ProjectedKktResidual`].
    pub penalized_gradient_transformed: Array1<f64>,
    pub last_deviance_change: f64,
    pub last_step_halving: usize,
    pub hessian_curvature: HessianCurvatureKind,
    pub exported_laplace_curvature: ExportedLaplaceCurvature,
    /// Levenberg-Marquardt damping coefficient at the converged inner
    /// iter. Cached by the REML runtime so the next PIRLS call in the
    /// same outer optimization can seed `λ_LM` to this value instead
    /// of cold-starting at `MADSEN_DAMPING_FLOOR`. Mirrors `WorkingModelPirlsResult::final_lm_lambda`.
    pub final_lm_lambda: f64,
    /// Gain ratio of the last accepted LM step inside this PIRLS solve,
    /// `None` when no step was accepted (e.g. zero-iteration synthesis,
    /// rejection-exhausted, MaxIterations without acceptance). Mirrors
    /// `WorkingModelPirlsResult::final_accept_rho`. Programmatic
    /// counterpart to the per-iter `[PIRLS lm-trajectory]` log line's
    /// `accept_rho` field, queryable by outer consumers (diagnostics,
    /// convergence guard) for inner-Newton model-fidelity decisions.
    pub final_accept_rho: Option<f64>,
    /// Optional KKT diagnostics when inequality constraints were active.
    pub constraint_kkt: Option<ConstraintKktDiagnostics>,
    /// The KKT tolerance the inner convergence certificate was decided
    /// against, or `None` where no certificate was evaluated. Mirrors
    /// [`WorkingModelPirlsResult::final_kkt_tolerance`]; see there for why a
    /// refusal is unreadable without it (#2705 group B).
    pub final_kkt_tolerance: Option<f64>,
    /// Linear inequality system enforced in transformed PIRLS coordinates:
    /// `A * beta_transformed >= b`.
    pub linear_constraints_transformed: Option<LinearInequalityConstraints>,

    // Pass through the entire reparameterization result for use in the gradient
    pub reparam_result: ReparamResult,
    // Cached X·Qs for this PIRLS result (transformed design matrix)
    pub x_transformed: DesignMatrix,
    pub coordinate_frame: PirlsCoordinateFrame,
    /// True when this result was compacted for REML LRU storage and needs
    /// cold artifacts (for example `x_transformed`) rehydrated before exact
    /// bundle construction.
    pub cache_compacted: bool,
    /// Minimum penalized objective observed across the inner P-IRLS loop.
    /// Mirrors `WorkingModelPirlsResult::min_penalized_deviance`; reported in
    /// inner-solve diagnostics.
    pub min_penalized_deviance: f64,
    /// The factorization a dense Gaussian fit without constraints was solved with, on which the
    /// outer criterion is priced.
    pub(crate) penalized_root: Option<Arc<PenalizedRoot>>,
}

impl PirlsResult {
    /// Export the stabilized transformed Hessian as an exact dense matrix for
    /// downstream solve paths that require explicit Hessians.
    ///
    /// The returned matrix is the convergence Hessian already used by PIRLS and
    /// REML (`X'W_HX + S_λ`, plus the explicit stabilization ridge when active).
    /// Sparse-native fits are materialized from their assembled sparse Hessian;
    /// no numerical Hessian approximation or compatibility fallback is used.
    pub fn dense_stabilizedhessian_transformed(
        &self,
        context: &str,
    ) -> Result<Array2<f64>, EstimationError> {
        self.stabilizedhessian_transformed
            .try_to_dense_exact(context)
            .map_err(EstimationError::InvalidInput)
    }

    /// How many directions of the coefficients the likelihood integrates over: those that the rows
    /// or a penalty see, where the fit was solved through their root. A column that repeats others
    /// adds none, so it takes no degree of freedom from the residuals.
    pub(crate) fn seen_dim(&self) -> usize {
        self.penalized_root.as_ref().map_or(self.beta_transformed.0.len(), |root| root.rank())
    }

    #[inline]
    pub fn jeffreys_logdet(&self) -> Option<f64> {
        self.firth.jeffreys_logdet()
    }

    /// Typed view of the Hessian-side working weight diagonal stored on this
    /// result, sign-honest. `finalweights` carries the observed-information
    /// diagonal whenever the model supports it (see `exported_laplace_curvature`),
    /// and observed weights `W_obs = W_F - (y - μ) · B` can be negative for
    /// non-canonical links. Consumers feeding this into the asymmetric
    /// `X_iᵀ W X_j` path, `weighted_crossprod_dense_rows`, or
    /// `xt_diag_x_signed_op` must use this typed view rather than borrowing
    /// the raw `Array1<f64>` so the function-boundary type contract from
    /// `linalg/matrix.rs` is construction-enforced.
    #[inline]
    pub(crate) fn final_weights_signed(&self) -> SignedWeightsView<'_> {
        SignedWeightsView::new(self.finalweights.view())
    }

    /// `∂ℓ/∂η` at the accepted step. The working response of a Firth solve also carries the
    /// Jeffreys score `∂Φ/∂η`, which is taken out here.
    pub fn likelihood_score(&self) -> Array1<f64> {
        let mut score = &self.solveweights * &(&self.solveworking_response - &self.final_eta);
        if let FirthDiagnostics::Active { eta_score, .. } = &self.firth {
            score -= eta_score;
        }
        score
    }

    /// Scale-invariant relative gradient residual at the accepted PIRLS state.
    ///
    /// Returns ‖g‖ / (‖score‖ + ‖Sβ‖ + ridge·‖β‖), the dimensionless residual
    /// of [`WorkingState::relative_gradient_norm`]. Numerator is
    /// `lastgradient_norm`; denominator is `gradient_natural_scale`.
    /// This is the scale-invariant inner gradient residual "r_g".
    #[inline]
    pub fn relative_gradient_norm(&self) -> f64 {
        relative_gradient_residual(self.lastgradient_norm, self.gradient_natural_scale)
    }

    pub(crate) fn compact_for_reml_cache(&self) -> Self {
        Self {
            likelihood: self.likelihood.clone(),
            beta_transformed: self.beta_transformed.clone(),
            penalized_hessian_transformed: self.penalized_hessian_transformed.clone(),
            stabilizedhessian_transformed: self.stabilizedhessian_transformed.clone(),
            final_kkt_tolerance: self.final_kkt_tolerance,
            deviance: self.deviance,
            edf: self.edf,
            stable_penalty_term: self.stable_penalty_term,
            firth: self.firth.clone(),
            finalweights: ArcArray1::zeros(0),
            final_offset: ArcArray1::zeros(0),
            final_eta: self.final_eta.clone(),
            finalmu: ArcArray1::zeros(0),
            solveweights: self.solveweights.clone(),
            solveworking_response: self.solveworking_response.clone(),
            solvemu: self.solvemu.clone(),
            solve_dmu_deta: ArcArray1::zeros(0),
            solve_d2mu_deta2: ArcArray1::zeros(0),
            solve_d3mu_deta3: ArcArray1::zeros(0),
            solve_c_array: self.solve_c_array.clone(),
            solve_c_nontrivial: self.solve_c_nontrivial,
            solve_d_array: self.solve_d_array.clone(),
            status: self.status,
            iteration: self.iteration,
            max_abs_eta: self.max_abs_eta,
            lastgradient_norm: self.lastgradient_norm,
            gradient_natural_scale: self.gradient_natural_scale,
            // Length-p vector; carried across compaction/rehydration so the
            // inner-KKT envelope correction survives an LRU round-trip without
            // rebuilding the score from the (dropped) transformed design.
            penalized_gradient_transformed: self.penalized_gradient_transformed.clone(),
            last_deviance_change: self.last_deviance_change,
            last_step_halving: self.last_step_halving,
            hessian_curvature: self.hessian_curvature,
            exported_laplace_curvature: self.exported_laplace_curvature.clone(),
            final_lm_lambda: self.final_lm_lambda,
            final_accept_rho: self.final_accept_rho,
            constraint_kkt: self.constraint_kkt.clone(),
            linear_constraints_transformed: self.linear_constraints_transformed.clone(),
            reparam_result: self.reparam_result.clone(),
            x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::zeros((0, 0)),
            )),
            coordinate_frame: self.coordinate_frame,
            cache_compacted: true,
            min_penalized_deviance: self.min_penalized_deviance,
            penalized_root: self.penalized_root.clone(),
        }
    }

    pub(crate) fn rehydrate_after_reml_cache(
        &self,
        x_original: &DesignMatrix,
        y: ArrayView1<'_, f64>,
        priorweights: ArrayView1<'_, f64>,
        offset: ArrayView1<'_, f64>,
        inverse_link: &InverseLink,
    ) -> Result<Self, EstimationError> {
        if !self.cache_compacted {
            return Ok(self.clone());
        }

        // #1868: cold LRU rehydration path — materialise the compacted rows from
        // the frozen link/derivatives and re-wrap into the shared `ArcArray1`
        // fields (`.into()`, O(1) once owned).
        let final_eta_owned = self.final_eta.to_owned();
        let (score_c_array, score_d_array, solve_dmu_deta, solve_d2mu_deta2, solve_d3mu_deta3) =
            computeworkingweight_derivatives_from_eta(
                &self.likelihood,
                inverse_link,
                y,
                &final_eta_owned,
                priorweights,
            )?;
        let (finalweights, solve_c_array, solve_d_array): (
            ArcArray1<f64>,
            ArcArray1<f64>,
            ArcArray1<f64>,
        ) = if self.hessian_curvature == HessianCurvatureKind::Observed {
            let (fw, sc, sd) = compute_observed_hessian_curvature_arrays(
                &self.likelihood,
                inverse_link,
                &final_eta_owned,
                y,
                priorweights,
            )?;
            (fw.into(), sc.into(), sd.into())
        } else {
            (
                self.solveweights.clone(),
                score_c_array.clone().into(),
                score_d_array.clone().into(),
            )
        };
        // `X·Qs` stays a lazy operator.
        let x_transformed = match self.coordinate_frame {
            PirlsCoordinateFrame::Original => x_original.clone(),
            PirlsCoordinateFrame::TransformedQs => {
                let qs = Arc::new(self.reparam_result.qs.clone());
                let product = ReparamOperator::new(x_original.clone(), qs);
                DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(product)))
            }
        };
        Ok(Self {
            likelihood: self.likelihood.clone(),
            beta_transformed: self.beta_transformed.clone(),
            penalized_hessian_transformed: self.penalized_hessian_transformed.clone(),
            stabilizedhessian_transformed: self.stabilizedhessian_transformed.clone(),
            final_kkt_tolerance: self.final_kkt_tolerance,
            deviance: self.deviance,
            edf: self.edf,
            stable_penalty_term: self.stable_penalty_term,
            firth: self.firth.clone(),
            finalweights,
            final_offset: offset.to_owned().into(),
            final_eta: self.final_eta.clone(),
            finalmu: self.solvemu.clone(),
            solveweights: self.solveweights.clone(),
            solveworking_response: self.solveworking_response.clone(),
            solvemu: self.solvemu.clone(),
            solve_dmu_deta: solve_dmu_deta.into(),
            solve_d2mu_deta2: solve_d2mu_deta2.into(),
            solve_d3mu_deta3: solve_d3mu_deta3.into(),
            solve_c_array,
            solve_c_nontrivial: self.solve_c_nontrivial,
            solve_d_array,
            status: self.status,
            iteration: self.iteration,
            max_abs_eta: self.max_abs_eta,
            lastgradient_norm: self.lastgradient_norm,
            gradient_natural_scale: self.gradient_natural_scale,
            // Length-p vector; carried across compaction/rehydration so the
            // inner-KKT envelope correction survives an LRU round-trip without
            // rebuilding the score from the (dropped) transformed design.
            penalized_gradient_transformed: self.penalized_gradient_transformed.clone(),
            last_deviance_change: self.last_deviance_change,
            last_step_halving: self.last_step_halving,
            hessian_curvature: self.hessian_curvature,
            exported_laplace_curvature: self.exported_laplace_curvature.clone(),
            final_lm_lambda: self.final_lm_lambda,
            final_accept_rho: self.final_accept_rho,
            constraint_kkt: self.constraint_kkt.clone(),
            linear_constraints_transformed: self.linear_constraints_transformed.clone(),
            reparam_result: self.reparam_result.clone(),
            x_transformed,
            coordinate_frame: self.coordinate_frame,
            cache_compacted: false,
            min_penalized_deviance: self.min_penalized_deviance,
            penalized_root: self.penalized_root.clone(),
        })
    }
}

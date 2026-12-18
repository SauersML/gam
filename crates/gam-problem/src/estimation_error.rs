use gam_linalg::LinalgError;
use gam_linalg::faer_ndarray::FaerLinalgError;
use serde::{Deserialize, Serialize};

use crate::{BasisError, CustomFamilyError, FailureCategory};

/// Which rule produced the bound that a refusal weighed a gradient against (#2458).
///
/// Only one rule, the curvature resolvability standard `√(2·h·τ)`, derives the bound from what a
/// gradient of that size does to the criterion. The others bound the gradient's magnitude where
/// that standard is not available. The rules live in the solver; this is their neutral name, so
/// that this crate need not import the solver's types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StationarityRung {
    /// Stable name of the rule, e.g. `"curvature-resolvability"`.
    pub label: &'static str,
    /// Whether it is the derived standard and not a substitute.
    pub derived_standard: bool,
}

impl StationarityRung {
    /// An outer problem without smoothing parameters (#2530). Its score is empty and so
    /// stationary by construction; nothing was compared, and the certificate's `bound` is a
    /// formality.
    pub const EMPTY_ESTIMAND: Self = Self {
        label: "empty-estimand",
        derived_standard: false,
    };
}

impl std::fmt::Display for StationarityRung {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "rung={} derived_standard={}",
            self.label, self.derived_standard
        )
    }
}

/// What a non-convergence refusal was decided against (#2458, #2465).
///
/// The bound and the rule that produced it are one value, so neither is reported alone. A refusal
/// that comes before any comparison (a failed terminal evaluation, a malformed gradient, a
/// non-converged inner state) says [`Self::NoComparison`]. It must not name the configured
/// tolerance, which the point was never weighed against.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
// `StationarityRung::label` is a `&'static str`, a fixed vocabulary, so only a deserializer that
// borrows from `'static` can produce one. Stating it keeps the label free of an allocation.
#[serde(bound(deserialize = "'de: 'static"))]
pub enum StationarityStandard {
    /// The point's residual was weighed against `bound`, which `rung` derived from this point's
    /// own evidence.
    Measured { bound: f64, rung: StationarityRung },
    /// No residual was weighed against a bound: the terminal evidence was refused before a
    /// residual existed, or the test was one of identity or existence. The refusal's `reason`
    /// says which.
    NoComparison,
}

impl StationarityStandard {
    /// The bound, if one was applied.
    pub fn bound(&self) -> Option<f64> {
        match self {
            Self::Measured { bound, .. } => Some(*bound),
            Self::NoComparison => None,
        }
    }

    /// The rule behind the bound, if one was applied.
    pub fn rung(&self) -> Option<StationarityRung> {
        match self {
            Self::Measured { rung, .. } => Some(*rung),
            Self::NoComparison => None,
        }
    }
}

impl std::fmt::Display for StationarityStandard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Measured { bound, rung } => {
                write!(f, "against stationarity bound {bound:.3e} ({rung})")
            }
            Self::NoComparison => f.write_str(
                "against no stationarity bound: this refusal was decided by the reason \
                 above, not by a stationarity comparison",
            ),
        }
    }
}

/// What the convergence gate of fit assembly weighed (#2427, #2530).
///
/// As in [`StationarityStandard`], the residual and its bound are one value. Without a certificate
/// no comparison was made, and a gradient norm from another source must not stand in for the
/// residual.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FitStationarityEvidence {
    /// The residual at the rejected point and its bound, both from the same certificate.
    Certified { residual: f64, bound: f64 },
    /// There was no certificate. The refusal's status strings say why.
    NoComparison,
}

impl std::fmt::Display for FitStationarityEvidence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Certified { residual, bound } => {
                write!(f, "residual {residual:.3e} against bound {bound:.3e}")
            }
            Self::NoComparison => f.write_str("not compared: no certificate was assembled"),
        }
    }
}

/// Why a declined certified optimum left nothing to publish (#2953), read from how the terminal
/// certificate's continuation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DominanceRefusalKind {
    /// The checkpoint that beat the declined optimum is a strict saddle, first-order
    /// stationary on inadmissible curvature, and its escape could not be taken: the escape
    /// declined, certified descent did not admit it, or the search from it could not run.
    IncumbentUnescapableSaddle,
    /// The checkpoint that beat the declined optimum did not certify, and no strategy
    /// change its certificate published moved it to a point that does.
    DominanceUnresolved,
}

impl std::fmt::Display for DominanceRefusalKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::IncumbentUnescapableSaddle => {
                "the checkpoint that beat it is a strict saddle whose escape could not be taken"
            }
            Self::DominanceUnresolved => {
                "the checkpoint that beat it did not certify, and no strategy change moved it \
                 to a point that does"
            }
        })
    }
}

/// The failure that crossed a fatal outer-objective boundary, with its type.
///
/// Direct evaluators return [`EstimationError`]. Evaluators that face the optimizer return
/// [`opt::ObjectiveEvalError`], which holds the producer's verdict (recoverable or fatal) and,
/// where there is one, its typed source. That error is kept whole: rendering it into a new
/// message would lose the source that terminal classification and the language bindings read.
#[derive(Debug, thiserror::Error)]
pub enum OuterObjectiveErrorSource {
    #[error(transparent)]
    Estimation(Box<EstimationError>),
    #[error(transparent)]
    Objective(opt::ObjectiveEvalError),
}

impl OuterObjectiveErrorSource {
    /// The engine error behind this failure. `None` when an objective error came from another
    /// client of the optimizer.
    #[must_use]
    pub fn estimation_error(&self) -> Option<&EstimationError> {
        match self {
            Self::Estimation(source) => Some(source),
            Self::Objective(source) => source.downcast_ref::<EstimationError>(),
        }
    }
}

/// Everything that can stop an estimation. The variant decides what a caller may do next: see
/// [`Self::is_trial_point_infeasible`], [`Self::failure_category`] and [`Self::advice`].
#[derive(thiserror::Error)]
pub enum EstimationError {
    #[error(transparent)]
    InvalidStabilization(#[from] crate::InvalidStabilization),

    #[error("Underlying basis function generation failed: {0}")]
    BasisError(#[from] BasisError),

    #[error("Custom-family fit failed: {0}")]
    CustomFamily(#[from] CustomFamilyError),

    #[error("A linear system solve failed. The penalized Hessian may be singular. Error: {0}")]
    LinearSystemSolveFailed(FaerLinalgError),

    #[error("Eigendecomposition failed: {0}")]
    EigendecompositionFailed(FaerLinalgError),

    #[error(
        "Penalty spectrum check failed in '{context}': non-finite eigenvalue {value:?} at index {index}"
    )]
    PenaltySpectrumNonFinite {
        context: String,
        index: usize,
        value: f64,
    },

    #[error(
        "Penalty spectrum check failed in '{context}': indefinite eigenvalue {value:.3e} at index {index} (tolerance {tolerance:.3e}, scale {scale:.3e})"
    )]
    PenaltySpectrumIndefinite {
        context: String,
        index: usize,
        value: f64,
        tolerance: f64,
        scale: f64,
    },

    #[error("Parameter constraint violation: {0}")]
    ParameterConstraintViolation(String),

    #[error(
        "The P-IRLS inner loop stopped without converging after {iterations} of {budget} iteration(s): {stop}. Last gradient norm was {last_change:.6e}."
    )]
    PirlsDidNotConverge {
        /// Iterations the solve ran before it stopped, which is less than `budget` when it stopped
        /// on a numerical plateau (#2705, #1561).
        iterations: usize,
        /// The iteration budget of that solve: the configured cap, or the scheduled or screening
        /// cap where one applied.
        budget: usize,
        /// Why the solve stopped without a convergence certificate.
        stop: String,
        last_change: f64,
    },

    #[error(
        "{context} has no certified smoothing optimum: {reason}. \
         A fit is only minted from a converged optimization; resume the search \
         from the log smoothing parameters {rho_checkpoint:?}."
    )]
    BlockRemlDidNotConverge {
        /// Which solver refused.
        context: &'static str,
        /// Why the certified Newton trust region on the scale-profiled
        /// objective returned no stationary point.
        reason: String,
        /// Last iterate of the smoothing search, where a new one can start.
        rho_checkpoint: Vec<f64>,
    },

    #[error(
        "the estimated scale of the {family} family did not settle: after {passes} pass(es) at the \
         selected smoothing it moved from {from:.6e} to {to:.6e}, and {reason}. A fit is reported \
         only where the scale is the estimate at the fitted mean and the mean is stationary at that \
         scale. A Beta precision or Gamma shape that keeps growing means that the response has no \
         dispersion around the fitted mean."
    )]
    ScaleDidNotSettle {
        family: &'static str,
        /// Times the scale was estimated at a solved mean.
        passes: usize,
        /// Scale of the last solved mean.
        from: f64,
        /// Scale that failed.
        to: f64,
        reason: String,
    },

    #[error(
        "Perfect or quasi-perfect separation detected during model fitting at iteration {iteration}. \
        The model cannot converge because a predictor perfectly separates the binary outcomes. \
        (Diagnostic: max|eta| = {max_abs_eta:.2e})."
    )]
    PerfectSeparationDetected { iteration: usize, max_abs_eta: f64 },

    #[error(
        "Pre-fit perfect separation detected in the realized binomial inverse-link design: column {column_index} \
        has a threshold {threshold:.6e} that separates the binary outcomes \
        (positive_above_threshold={positive_above_threshold}). The likelihood has no finite maximizer along that column, and the Jeffreys prior that bounds it \
        cannot be combined with optimized SAS or mixture link parameters; fix the link parameters or \
        remove/reparameterize the separating column."
    )]
    PrefitPerfectSeparationDetected {
        column_index: usize,
        threshold: f64,
        positive_above_threshold: bool,
    },

    #[error(
        "Pre-fit linear separation detected in the realized binomial inverse-link design: \
        {num_unpenalized_columns} directions no roughness penalty bounds (parametric columns, and a smooth's penalty null space, \
        unpenalized or penalized only by a ridge) admit a separating direction \
        with minimum signed margin {min_signed_margin:.6e}, zero for quasi-complete separation (columns {column_indices:?}). \
        The likelihood has no finite maximizer along that direction, and the Jeffreys prior that bounds it \
        cannot be combined with optimized SAS or mixture link parameters; fix the link parameters or \
        remove/reparameterize the separating columns."
    )]
    PrefitLinearSeparationDetected {
        min_signed_margin: f64,
        num_unpenalized_columns: usize,
        column_indices: Vec<usize>,
    },

    #[error(
        "Pre-fit separation detected in the Bernoulli marginal-slope latent score: the threshold \
        {threshold:.6e} on z separates the binary outcomes (positive_above_threshold={positive_above_threshold}), \
        so the pooled probit likelihood of y on z has no finite mode. Enable Firth/Jeffreys bias \
        reduction or supply a latent score that does not separate the outcomes."
    )]
    PrefitLatentScoreSeparationDetected {
        threshold: f64,
        positive_above_threshold: bool,
    },

    #[error(
        "Not enough observations to identify the model: {n_observations} positive-weight rows but \
        {unpenalized_dim} unpenalized coefficient directions (intercept, parametric terms and the \
        penalty null spaces, out of {total_columns} columns). REML/LAML estimate the smoothing \
        parameters from the n − {unpenalized_dim} residual contrasts the unpenalized directions \
        cannot absorb, so n must exceed {unpenalized_dim}; the total column count need not be below n. \
        Add observations, drop parametric terms, or penalize the unpenalized directions \
        (double-penalty smooths contribute none)."
    )]
    PrefitUnpenalizedSpaceExceedsObservations {
        n_observations: usize,
        unpenalized_dim: usize,
        total_columns: usize,
    },

    #[error(
        "Pre-fit rank deficiency: some unpenalized terms carry the same information, so their coefficients \
        are not determined (rank {rank} < {num_unpenalized_columns} columns; min eigenvalue {min_eigenvalue:.3e}, \
        tolerance {tolerance:.3e}, design columns {column_indices:?})."
    )]
    PrefitRankDeficientDesignDetected {
        rank: usize,
        num_unpenalized_columns: usize,
        min_eigenvalue: f64,
        tolerance: f64,
        column_indices: Vec<usize>,
    },

    #[error(
        "Perfect or quasi-perfect separation detected during multinomial fitting at iteration {iteration}. \
        The active class-{active_class_index} logit against the reference class is saturated at training row {row_index}, \
        so the unpenalized softmax MLE is not finite in that direction. \
        (Diagnostic: max|eta| = {max_abs_eta:.2e})."
    )]
    MultinomialSeparationDetected {
        iteration: usize,
        max_abs_eta: f64,
        active_class_index: usize,
        row_index: usize,
    },

    #[error("{}", hessian_not_positive_definite_message(*min_eigenvalue))]
    HessianNotPositiveDefinite { min_eigenvalue: f64 },

    /// A posterior-predictive spread was requested from a fit whose objective has a term beyond
    /// the penalized likelihood, and near the published mode that term's second-order model is
    /// no proper posterior (#1082).
    ///
    /// `Q = T − XᵀW(β̂)X`, the curvature at the mode of all that the objective has beyond the
    /// likelihood, has an eigenvalue that is negative or within its rounding band of zero. The
    /// likelihood is bounded above, so along a negative direction of `Q` the second-order
    /// posterior grows without bound and has no spread. Point predictions do not read `Q` and
    /// are published.
    #[error(
        "posterior predictive intervals declined: the fitted posterior's curvature beyond the \
         likelihood has inertia ({positive} positive, {negative} negative, {unresolved} within \
         its rounding band {rounding_band:e}; lowest eigenvalue {lowest_eigenvalue:e}), so its \
         second-order model is not a proper posterior and has no spread to publish. Point \
         predictions are unaffected."
    )]
    PredictiveIntervalsDeclined {
        positive: usize,
        negative: usize,
        unresolved: usize,
        lowest_eigenvalue: f64,
        rounding_band: f64,
    },

    /// The identified rank of the penalized Hessian at the fitted smoothing parameters is not
    /// certified constant over the outer certificate's Newton step (#2901).
    ///
    /// The criterion takes `½log|H|₊` over the eigenvalues above the rounding band `p·ε·‖H‖₂`,
    /// so a direction that crosses the band moves it by `½ln σ`. If the smallest identified
    /// eigenvalue can fall under the band within the step, or the largest unidentified one rise
    /// over it, the certificate describes a criterion that jumps in its own neighbourhood.
    #[error(
        "the penalized Hessian's identified rank {rank} of {coefficients} coefficient directions \
         is not certified constant over the outer certificate's Newton step, so log|H|+ can jump \
         inside the neighbourhood the certificate vouches for: the smallest identified eigenvalue \
         {smallest_identified:.4e} can fall to {reachable_smallest_identified:.4e}{}, against a \
         rounding band {band:.4e} that can move within [{:.4e}, {:.4e}]",
        unidentified_eigenvalue_motion(*largest_unidentified, *reachable_largest_unidentified),
        reachable_band.0,
        reachable_band.1
    )]
    IdentifiedRankNotLocallyConstant {
        rank: usize,
        coefficients: usize,
        smallest_identified: f64,
        largest_unidentified: Option<f64>,
        band: f64,
        reachable_smallest_identified: f64,
        reachable_largest_unidentified: Option<f64>,
        reachable_band: (f64, f64),
    },

    /// A penalty block's trace `λ_k·tr(H⁻¹S_k)` is not finite, or lies outside `[0, rank_k]` by
    /// more than the rounding band of the solve on a block whose `EdfRankBound` proves both ends
    /// (#2901).
    ///
    /// A certified `H ⪰ λ_k S_k` with `H` nonsingular gives `H ≻ 0`, so the trace lies in
    /// `[0, rank_k]`. One outside by more than its band means that the Hessian and the penalty
    /// are not one operator, and clamping it to the rank would publish a plausible but wrong
    /// effective dimension. A block that is not certified publishes its finite raw trace, below
    /// zero too.
    #[error(
        "penalty block {block}'s trace {trace:.6e} lies outside [0, {rank}] by more than the \
         rounding band {band:.4e} of the solve that produced it: the Hessian and this penalty \
         are not one operator, so no effective degrees of freedom are published. The band's \
         second-order term rests on a lower-bound estimate of the inverse's norm"
    )]
    EdfTraceOutsideRank {
        block: usize,
        trace: f64,
        rank: usize,
        band: f64,
    },

    #[error("REML smoothing optimization failed to converge: {0}")]
    RemlOptimizationFailed(String),

    /// Startup validation refused every candidate seed, so no outer solver started (#2937). The
    /// remedy differs from that of a search that did not converge
    /// ([`Self::RemlOptimizationFailed`], whose text it shares): another start or another
    /// problem, not a longer search.
    #[error("REML smoothing optimization failed to converge: {0}")]
    StartupSeedsRefused(String),

    /// A numerical refusal at one trial point of the outer search: at this rho there is no
    /// Laplace mode, or the inner solve missed its KKT bar, or the Hessian is indefinite.
    ///
    /// The search maps the point to `OuterEval::infeasible` and steps away. A producer must use
    /// this variant for such a verdict and not [`InvalidInput`](Self::InvalidInput) or
    /// `RemlOptimizationFailed`, which [`Self::is_trial_point_infeasible`] grades fatal, so that
    /// one rho would end the fit (#2531, #2590). The text is the bare reason.
    #[error("{reason}")]
    TrialPointRefused { reason: String },

    /// The block-local quadrature correction (#784) refused at `stage`.
    ///
    /// Most stages are facts about this trial point, and the outer search backs away from it. The
    /// others break a contract at every rho and are fatal; see
    /// [`BlockQuadratureCorrectionStage::is_trial_point_local`]. The refusal must not become a
    /// correction of zero, which would score the rho as if it needed none.
    #[error("#784 block-local quadrature correction refused: {stage}")]
    BlockQuadratureCorrectionRefused {
        stage: BlockQuadratureCorrectionStage,
    },

    #[error("Fatal outer-objective evaluation failure ({context}): {source}")]
    OuterObjectiveEvaluationFailed {
        context: String,
        #[source]
        source: OuterObjectiveErrorSource,
    },

    #[error(
        "Outer smoothing-parameter optimization did not certify a stationary optimum \
         ({context}): {reason} after {iterations} outer iteration(s); final objective \
         {final_value:.6e}, projected gradient norm {} {stationarity_standard}. A fit is \
         only minted from a converged optimization; the best iterate is carried as a \
         checkpoint — resume by seeding the outer search at rho_checkpoint = \
         {rho_checkpoint:?}.",
        .projected_grad_norm.map_or_else(|| "unmeasured".to_string(), |g| format!("{g:.3e}")),
    )]
    RemlDidNotConverge {
        /// The fit's label, as the outer runner logs it.
        context: String,
        /// Which certificate failed: budget exhaustion, line-search collapse,
        /// non-stationary cost stall, or a failed post-solve stationarity
        /// certificate.
        reason: String,
        /// Outer iterations over all solver restarts.
        iterations: usize,
        /// Objective value at the abandoned best iterate.
        final_value: f64,
        /// KKT-projected gradient norm at the best iterate; `None` if no gradient was measured
        /// there.
        projected_grad_norm: Option<f64>,
        /// What the refusal was decided against.
        stationarity_standard: StationarityStandard,
        /// The best feasible outer iterate, to resume from. It is not a fit.
        rho_checkpoint: Vec<f64>,
    },

    /// A certified optimum that another evaluated state of the same search beats by more than
    /// the dominance band, the criterion's statistical resolution plus its rounding envelope
    /// (#4024), with nothing certified in its place (#2953).
    ///
    /// A certificate says that a point is stationary, not that it is the best one the search
    /// measured. So the plan runner declines such an optimum and goes on from the state that
    /// beats it (#2596, #2627). When nothing certifies after that, no fit is published: the
    /// declined optimum is not the best point and the better one is not stationary. The refusal
    /// carries both.
    #[error(
        "Outer smoothing-parameter optimization declined a certified optimum that an \
         evaluated state beats, and certified nothing in its place ({context}): {kind}. The \
         declined optimum has objective {plateau_value:.6e} at rho {plateau_rho:?}; a state \
         {gap:.3e} below it, beyond the dominance band {band:.3e}, resumed the \
         search, and that continuation {continuation}. The best checkpoint has objective \
         {incumbent_value:.6e} and projected gradient norm {}; resume by seeding the outer \
         search at rho_checkpoint = {incumbent_rho:?}. Its terminal certificate refused: \
         {terminal_refusal}",
        .incumbent_projected_grad_norm.map_or_else(|| "unmeasured".to_string(), |g| format!("{g:.3e}")),
    )]
    DominatedCertifiedPlateau {
        /// The fit's label, as the outer runner logs it.
        context: String,
        /// Why nothing certified in the declined optimum's place.
        kind: DominanceRefusalKind,
        /// Where the declined certified optimum sits.
        plateau_rho: Vec<f64>,
        /// The declined optimum's objective.
        plateau_value: f64,
        /// The checkpoint the terminal certificate refused, and the resume point.
        incumbent_rho: Vec<f64>,
        /// The objective the terminal certificate evaluated at `incumbent_rho`.
        incumbent_value: f64,
        /// KKT-projected gradient norm at `incumbent_rho`, if the terminal certificate measured
        /// one.
        incumbent_projected_grad_norm: Option<f64>,
        /// The declined optimum's objective minus that of the state that beat it, which is
        /// evaluated again when the optimum is declined.
        gap: f64,
        /// The dominance band the gap was judged against (#4024).
        band: f64,
        /// How the search from the state that beat the optimum ended.
        continuation: String,
        /// The terminal certificate's own refusal at `incumbent_rho`.
        terminal_refusal: Box<EstimationError>,
    },

    #[error(
        "Fit assembly rejected a non-converged optimization state: inner status \
         {inner_status}, outer status {outer_status}, after {outer_iterations} outer \
         iteration(s); final objective {}; stationarity {stationarity}, \
         step {step}. The best rho checkpoint is \
         {rho_checkpoint:?}; no fitted-model API was constructed.",
        .final_value.map_or_else(
            || "unavailable (this fit has no criterion value)".to_string(),
            |value| format!("{value:.6e}"),
        ),
    )]
    FitDidNotConverge {
        /// Terminal status of the inner solver, as text: its enum lives in the fitting crates.
        inner_status: String,
        /// Outer terminal/certificate verdict.
        outer_status: String,
        /// Completed outer iterations at the rejected checkpoint.
        outer_iterations: usize,
        /// Objective at the best checkpoint; `None` when the rejected fit has no criterion value,
        /// as at the exact-fit Gaussian boundary.
        final_value: Option<f64>,
        /// The first-order residual and its bound.
        stationarity: FitStationarityEvidence,
        /// The accepted step and its bound. The one production site has no such comparison to
        /// report and passes `NoComparison`.
        step: FitStationarityEvidence,
        /// Smoothing parameters to resume from. Not a fit.
        rho_checkpoint: Vec<f64>,
    },

    #[error("{context}: unified evaluator returned no gradient in {mode} mode")]
    GradientUnavailable {
        context: &'static str,
        mode: &'static str,
    },

    #[error("An internal error occurred during model layout or coefficient mapping: {0}")]
    LayoutError(String),

    /// A penalized object of the inner solve did not resolve at this ρ: the Hessian
    /// `H = XᵀWX + S(λ)` and its solves, the augmented design `[√W X; E(λ)]`, or the reduced
    /// Fisher at the coefficients they produce. All of them carry `λ`, so a heavier penalty can
    /// resolve them, and the outer search walks away from the point (#4468).
    #[error(
        "The penalized inner solve did not resolve at this smoothing strength ({context}). The object that failed carries the penalty, so a heavier penalty can resolve it; the outer search treats this smoothing strength as infeasible."
    )]
    InnerSolveUnresolvedAtRho { context: &'static str },

    /// Design and penalty together do not identify the model at any smoothing strength: the
    /// weighted design has no rank, or the penalty leaves a direction of the design's null space
    /// free, so that `XᵀWX + λS` is singular for every `λ`, or the unpenalized directions use up
    /// the rows. It is fatal, and the one class where fewer knots or more regularization is the
    /// right advice (#3310, #4468).
    #[error(
        "The model is not identified by its design and penalty together ({context}), so no \
         smoothing parameter can be scored. Reduce the number of basis functions, or penalize \
         the direction the design does not identify."
    )]
    ModelIsUnidentified { context: &'static str },

    /// A triangular factor lost rank at one coordinate, with the pivot read there. Its producers
    /// factor objects without `λ` (the Gram `XᵀWX`, a tangent precision), so no smoothing
    /// strength repairs it (#4468).
    #[error(
        "The {context} factor is singular at coordinate {index}: its pivot is {pivot:.3e}. The factored operator carries no penalty, so no smoothing strength repairs it."
    )]
    SingularFactorPivot {
        context: &'static str,
        index: usize,
        pivot: f64,
    },

    /// The symbolic stage of a sparse factorization failed: the fill-reducing ordering or the
    /// symbolic Cholesky. It reads only the sparsity pattern, so neither conditioning nor a
    /// smoothing strength plays a part (#4468).
    #[error(
        "The sparse factorization's {stage} stage failed. That stage reads only the sparsity pattern, so the failure is structural: it carries no conditioning and no smoothing strength changes it."
    )]
    SymbolicFactorizationFailed { stage: &'static str },

    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// An assembled fit result contradicts itself, e.g. the conditional covariance of its
    /// inference block differs from the top-level one (#1789). A defect of the engine and not of
    /// the input (#2937), although the text is that of [`Self::InvalidInput`].
    #[error("Invalid input: {0}")]
    FitResultInvariantViolated(String),

    /// Gaussian REML's profiled residual for output `output` is not positive beyond its own
    /// arithmetic resolution at `rho`. The design reproduces its response, so the profiled
    /// dispersion has no finite value and no smoothing parameter can be scored (#2723). A caller
    /// that compares candidates must tell this from a failed one (#2280). A full-column-rank
    /// design with as many `design_columns` as positive-weight `observations` reproduces any
    /// response, so its refusal says nothing about this one.
    #[error(
        "Invalid input: Gaussian REML profiled residual {output} is not resolvably positive at rho={rho}: {residual} against its own arithmetic resolution {resolution} (gamma_m * 2 * ywy, ywy={ywy}); the design interpolates its response ({design_columns} columns on {observations} observations), so the profiled dispersion has no finite value"
    )]
    ProfiledResidualUnresolved {
        output: usize,
        rho: f64,
        residual: f64,
        resolution: f64,
        ywy: f64,
        design_columns: usize,
        observations: usize,
    },

    #[error(
        "Inverse-link domain violation for {link}: eta={eta:?} is outside the supported \
         interval [{lower}, {upper}]"
    )]
    InverseLinkDomainViolation {
        link: &'static str,
        eta: f64,
        lower: f64,
        upper: f64,
    },

    /// The likelihood of a link whose range exceeds the family's mean domain (identity Poisson,
    /// log binomial, ...) has its maximum on the edge of the link's feasible set. There is no
    /// interior mode to report, and a clamped one would be a wrong mean.
    ///
    /// P-IRLS detects it where the Newton decrement has collapsed, because the curvature
    /// diverges as a mean nears the edge of its domain, while the gradient has not, and the step
    /// was rejected in the same iteration for leaving the feasible set.
    #[error(
        "The {link} link's likelihood maximum lies on the boundary of its feasibility set: \
         after {iterations} P-IRLS iteration(s) the gradient norm is still \
         {gradient_norm:.6e}, and the step toward the maximum leaves the feasible linear \
         predictor (eta={eta:?}, feasible set {}). There is no interior maximum to report.",
        feasible_eta_set(*.lower, *.upper)
    )]
    LinkFeasibilityBoundaryOptimum {
        link: &'static str,
        eta: f64,
        lower: f64,
        upper: f64,
        iterations: usize,
        gradient_norm: f64,
    },

    #[error(
        "PIRLS row geometry is not representable at row {row}: {quantity} evaluated from \
         eta={eta:?} produced {value:?}"
    )]
    PirlsRowGeometryUnrepresentable {
        row: usize,
        quantity: &'static str,
        eta: f64,
        value: f64,
    },

    #[error(
        "Exact Tweedie series work limit at row {row}: at least {required_terms_lower_bound:?} terms are required, budget is {budget}"
    )]
    ExactTweedieSeriesWorkLimit {
        row: usize,
        required_terms_lower_bound: f64,
        budget: usize,
    },
    /// A dense copy past the memory governor's cap for a single one: a fact about the problem's
    /// size, not about rho.
    #[error(
        "{context}: a dense {rows}x{cols} copy needs {requested_bytes} bytes, past the memory \
         governor's single-materialization cap of {cap_bytes} bytes"
    )]
    DenseMaterializationRefused {
        context: String,
        rows: usize,
        cols: usize,
        requested_bytes: usize,
        cap_bytes: usize,
    },

    #[error(
        "Log-strength domain violation at coordinate {coordinate}: value={value:?} is outside \
         the supported interval [{lower}, {upper}]"
    )]
    LogStrengthDomainViolation {
        coordinate: usize,
        value: f64,
        lower: f64,
        upper: f64,
    },

    #[error("Invalid specification: {0}")]
    InvalidSpecification(String),
}

/// The open interval `(lower, upper)` of a link's linear predictor as an inequality. An endpoint
/// at `±f64::MAX` or beyond is unbounded, so `(0, f64::MAX)` reads `eta > 0`.
fn feasible_eta_set(lower: f64, upper: f64) -> String {
    match (lower > -f64::MAX, upper < f64::MAX) {
        (true, true) => format!("{lower} < eta < {upper}"),
        (true, false) => format!("eta > {lower}"),
        (false, true) => format!("eta < {upper}"),
        (false, false) => "every finite eta".to_string(),
    }
}

// As `Display`, so that a debug print keeps the line breaks.
impl core::fmt::Debug for EstimationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self)
    }
}

impl EstimationError {
    /// A row quantity of the family that `f64` cannot hold at the linear predictor `eta`: a mean
    /// that rounded to the boundary, a weight that overflowed, a deviance that is not finite.
    #[must_use]
    pub fn pirls_row_geometry_unrepresentable(
        row: usize,
        quantity: &'static str,
        eta: f64,
        value: f64,
    ) -> Self {
        Self::PirlsRowGeometryUnrepresentable {
            row,
            quantity,
            eta,
            value,
        }
    }

    /// What a user can do about this failure, if anything. The command line prints it as `help:`
    /// and the Python exception carries it. It depends on the variant, never on the text (#2470).
    #[must_use]
    pub fn advice(&self) -> Option<String> {
        const SEPARATION: &str = "Use Firth/Jeffreys bias reduction (firth=True, or --firth on the \
             command line), remove or regularize the separating predictor, or switch link via \
             link(type=...).";
        // A binomial fit that can use Firth takes the Jeffreys prior when the pre-fit certificate
        // finds separation (#3129). So the certificate reaches a caller only where that prior
        // cannot be armed: with optimized link parameters (#2654).
        const PREFIT_SEPARATION: &str = "Fix the SAS or mixture link parameters instead of \
             optimizing them so the Jeffreys prior can be fitted, remove or regularize the \
             separating predictor, or switch link via link(type=...).";
        const NOT_CONVERGED: &str = "There is no model, because the fit stopped before it reached \
             an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme \
             values, or two columns that carry the same information. If that does not help, please \
             report this message at https://github.com/SauersML/gam/issues.";
        match self {
            Self::BasisError(inner) => inner.advice(),
            Self::OuterObjectiveEvaluationFailed { source, .. } => {
                source.estimation_error().and_then(Self::advice)
            }
            // `innermost_estimation_error` reads through this wrapper too: the advice must be about
            // the failure that is named.
            Self::CustomFamily(CustomFamilyError::OuterSmoothingFailed { outer_error, .. }) => {
                outer_error.advice()
            }
            Self::PerfectSeparationDetected { .. } | Self::MultinomialSeparationDetected { .. } => {
                Some(format!("Detected (quasi-)separation. {SEPARATION}"))
            }
            Self::PrefitPerfectSeparationDetected { column_index, .. } => Some(format!(
                "Detected separation driven by unpenalized column {column_index}. {PREFIT_SEPARATION}"
            )),
            Self::PrefitLinearSeparationDetected { column_indices, .. } => Some(format!(
                "Detected separation driven by unpenalized columns {column_indices:?}. {PREFIT_SEPARATION}"
            )),
            Self::PrefitLatentScoreSeparationDetected { .. } => Some(format!(
                "Detected separation driven by the marginal-slope latent score. {SEPARATION}"
            )),
            Self::LinkFeasibilityBoundaryOptimum { link, .. } => Some(format!(
                "The {link} link's range exceeds the family's mean domain and the data put \
                 a fitted mean on the edge of that domain. Use a link whose range is the \
                 whole mean domain (the canonical link), or remove the predictor or rows \
                 that force the mean to the boundary."
            )),
            Self::PrefitRankDeficientDesignDetected { column_indices, .. } => Some(format!(
                "Look among design columns {column_indices:?} for one that is constant, a copy or a \
                 sum of others, and remove it."
            )),
            Self::ModelIsUnidentified { .. }
            | Self::InnerSolveUnresolvedAtRho { .. }
            | Self::SingularFactorPivot { .. }
            | Self::SymbolicFactorizationFailed { .. }
            | Self::HessianNotPositiveDefinite { .. }
            | Self::LinearSystemSolveFailed(_)
            | Self::EigendecompositionFailed(_) => Some(
                "Look for constant or collinear predictors, and try a smaller k.".to_string(),
            ),
            _ => matches!(
                self.failure_category(),
                FailureCategory::Convergence | FailureCategory::StartupSeeds
            )
            .then(|| NOT_CONVERGED.to_string()),
        }
    }

    /// Whether this failure concerns only the trial point it was raised at, so that the outer
    /// search can back off and go on.
    ///
    /// The producer decides, by its choice of variant; nobody reads the text (#2553). `true` only
    /// for a failure that another theta can cure. Everything else is fatal, because a structural
    /// failure taken for a local one lets the search grind through a problem that cannot work.
    /// The match has no wildcard arm, so whoever adds a variant has to decide (#2590).
    #[must_use]
    pub fn is_trial_point_infeasible(&self) -> bool {
        match self {
            Self::CustomFamily(err) => err.is_trial_point_infeasible(),
            Self::TrialPointRefused { .. } => true,
            Self::BlockQuadratureCorrectionRefused { stage } => stage.is_trial_point_local(),
            // The inner problem at this rho is too hard to evaluate (#2593).
            Self::InnerSolveUnresolvedAtRho { .. }
            | Self::PerfectSeparationDetected { .. }
            | Self::MultinomialSeparationDetected { .. }
            | Self::PirlsDidNotConverge { .. } => true,
            // A heavier penalty can pull the maximum inside the feasible set, as it can pull a
            // quasi-separated fit back from infinity.
            Self::LinkFeasibilityBoundaryOptimum { .. } => true,
            // Structural failures, terminal outer verdicts, and statements about the
            // configuration, the data or the prediction request.
            Self::InvalidStabilization { .. }
            | Self::BasisError { .. }
            // Facts about operators without λ, or about the sparsity pattern (#4468).
            | Self::ModelIsUnidentified { .. }
            | Self::SingularFactorPivot { .. }
            | Self::SymbolicFactorizationFailed { .. }
            | Self::LinearSystemSolveFailed { .. }
            | Self::EigendecompositionFailed { .. }
            | Self::PenaltySpectrumNonFinite { .. }
            | Self::PenaltySpectrumIndefinite { .. }
            | Self::ParameterConstraintViolation { .. }
            | Self::BlockRemlDidNotConverge { .. }
            | Self::ScaleDidNotSettle { .. }
            | Self::PrefitPerfectSeparationDetected { .. }
            | Self::PrefitLinearSeparationDetected { .. }
            | Self::PrefitLatentScoreSeparationDetected { .. }
            | Self::PrefitUnpenalizedSpaceExceedsObservations { .. }
            | Self::PrefitRankDeficientDesignDetected { .. }
            | Self::HessianNotPositiveDefinite { .. }
            | Self::IdentifiedRankNotLocallyConstant { .. }
            | Self::EdfTraceOutsideRank { .. }
            | Self::PredictiveIntervalsDeclined { .. }
            | Self::RemlOptimizationFailed { .. }
            | Self::StartupSeedsRefused { .. }
            | Self::OuterObjectiveEvaluationFailed { .. }
            | Self::RemlDidNotConverge { .. }
            | Self::DominatedCertifiedPlateau { .. }
            | Self::FitDidNotConverge { .. }
            | Self::GradientUnavailable { .. }
            | Self::LayoutError { .. }
            | Self::InvalidInput { .. }
            | Self::FitResultInvariantViolated { .. }
            | Self::ProfiledResidualUnresolved { .. }
            | Self::InverseLinkDomainViolation { .. }
            | Self::PirlsRowGeometryUnrepresentable { .. }
            | Self::ExactTweedieSeriesWorkLimit { .. }
            | Self::DenseMaterializationRefused { .. }
            | Self::LogStrengthDomainViolation { .. }
            | Self::InvalidSpecification { .. } => false,
        }
    }

    /// Wrap a failure that made an outer evaluation impossible. A refusal of a trial point must
    /// be returned as a finite outcome (`+inf`, `OuterEval::infeasible`) and never get here: an
    /// `Err` is not retried at another point. A failure that is already wrapped is not wrapped
    /// again.
    pub fn fatal_outer_evaluation(context: impl Into<String>, source: EstimationError) -> Self {
        if matches!(
            &source,
            EstimationError::OuterObjectiveEvaluationFailed { .. }
        ) {
            source
        } else {
            EstimationError::OuterObjectiveEvaluationFailed {
                context: context.into(),
                source: OuterObjectiveErrorSource::Estimation(Box::new(source)),
            }
        }
    }

    /// Wrap a fatal failure of an evaluator that faces the optimizer, with its type.
    ///
    /// # Panics
    ///
    /// When the producer called the failure recoverable: the caller must first have turned those
    /// into rejected trial points.
    pub fn fatal_objective_evaluation(
        context: impl Into<String>,
        source: opt::ObjectiveEvalError,
    ) -> Self {
        assert!(
            source.is_fatal(),
            "fatal_objective_evaluation requires a producer-classified fatal error"
        );
        EstimationError::OuterObjectiveEvaluationFailed {
            context: context.into(),
            source: OuterObjectiveErrorSource::Objective(source),
        }
    }

    pub fn is_fatal_outer_evaluation(&self) -> bool {
        matches!(self, EstimationError::OuterObjectiveEvaluationFailed { .. })
    }

    /// The same failure with more context, and with the same answer to
    /// [`Self::is_trial_point_infeasible`].
    ///
    /// Use it wherever context is added to an error that came from elsewhere. Rendering the
    /// source into a variant of one's own choice overwrites the producer's verdict and can end a
    /// fit over one rho (#2531, #2590). A fatal source stays typed inside
    /// [`Self::OuterObjectiveEvaluationFailed`], so `innermost_estimation_error`,
    /// `failure_category` and `advice` still answer for it.
    #[must_use]
    pub fn wrap_preserving_trial_point(self, context: &str) -> Self {
        if self.is_trial_point_infeasible() {
            Self::TrialPointRefused {
                reason: format!("{context}: {self}"),
            }
        } else {
            // Not through `fatal_outer_evaluation`, which does not wrap twice and so would drop
            // this context.
            Self::OuterObjectiveEvaluationFailed {
                context: context.to_string(),
                source: OuterObjectiveErrorSource::Estimation(Box::new(self)),
            }
        }
    }

    /// The error that stopped the fit: the innermost engine error inside the wrappers, or `self`.
    /// It is what a caller needs to see named and categorized (#2937).
    #[must_use]
    pub fn innermost_estimation_error(&self) -> &EstimationError {
        match self {
            Self::OuterObjectiveEvaluationFailed { source, .. } => source
                .estimation_error()
                .map_or(self, Self::innermost_estimation_error),
            Self::CustomFamily(CustomFamilyError::OuterSmoothingFailed { outer_error, .. }) => {
                outer_error.innermost_estimation_error()
            }
            _ => self,
        }
    }

    /// The fixed category of this failure (#2937). No wildcard arm, as in
    /// [`Self::is_trial_point_infeasible`]. A variant whose producers are of different kinds
    /// answers for what they share, and says so.
    #[must_use]
    pub fn failure_category(&self) -> FailureCategory {
        match self {
            Self::CustomFamily(err) => err.failure_category(),
            Self::OuterObjectiveEvaluationFailed { source, .. } => source
                .estimation_error()
                .map_or(FailureCategory::Unclassified, Self::failure_category),
            // A stage local to its rho is a refusal like `TrialPointRefused`; the others break an
            // invariant of the engine.
            Self::BlockQuadratureCorrectionRefused { stage } => {
                if stage.is_trial_point_local() {
                    FailureCategory::Convergence
                } else {
                    FailureCategory::Invariant
                }
            }
            Self::PirlsDidNotConverge { .. }
            | Self::BlockRemlDidNotConverge { .. }
            | Self::ScaleDidNotSettle { .. }
            | Self::IdentifiedRankNotLocallyConstant { .. }
            | Self::RemlOptimizationFailed(_)
            | Self::TrialPointRefused { .. }
            | Self::RemlDidNotConverge { .. }
            | Self::DominatedCertifiedPlateau { .. }
            | Self::FitDidNotConverge { .. }
            // The exact Tweedie series ran out of its term budget.
            | Self::ExactTweedieSeriesWorkLimit { .. } => FailureCategory::Convergence,
            Self::StartupSeedsRefused(_) => FailureCategory::StartupSeeds,
            Self::FitResultInvariantViolated(_)
            // The Hessian and the penalty were not one operator.
            | Self::EdfTraceOutsideRank { .. }
            | Self::GradientUnavailable { .. }
            | Self::LayoutError(_) => FailureCategory::Invariant,
            Self::InvalidStabilization(_)
            | Self::BasisError(_)
            | Self::PerfectSeparationDetected { .. }
            | Self::LinkFeasibilityBoundaryOptimum { .. }
            | Self::PrefitPerfectSeparationDetected { .. }
            | Self::PrefitLinearSeparationDetected { .. }
            | Self::PrefitLatentScoreSeparationDetected { .. }
            | Self::PrefitUnpenalizedSpaceExceedsObservations { .. }
            | Self::PrefitRankDeficientDesignDetected { .. }
            | Self::MultinomialSeparationDetected { .. }
            | Self::PredictiveIntervalsDeclined { .. }
            | Self::ModelIsUnidentified { .. }
            | Self::InvalidInput(_)
            | Self::ProfiledResidualUnresolved { .. }
            // The size of the caller's data.
            | Self::DenseMaterializationRefused { .. }
            | Self::InvalidSpecification(_) => FailureCategory::Input,
            Self::LinearSystemSolveFailed(_)
            | Self::EigendecompositionFailed(_)
            | Self::InnerSolveUnresolvedAtRho { .. }
            | Self::SingularFactorPivot { .. }
            | Self::SymbolicFactorizationFailed { .. }
            | Self::PenaltySpectrumNonFinite { .. }
            | Self::PenaltySpectrumIndefinite { .. }
            // Survival monotonicity, refused for a row at the current coefficients.
            | Self::ParameterConstraintViolation(_)
            | Self::HessianNotPositiveDefinite { .. }
            | Self::InverseLinkDomainViolation { .. }
            | Self::PirlsRowGeometryUnrepresentable { .. }
            | Self::LogStrengthDomainViolation { .. } => FailureCategory::Numerical,
        }
    }

    /// The coarser category every front end uses. It follows [`Self::failure_category`], except
    /// that a model specification refused before any data is read is a defect of the request and
    /// not of the data.
    #[must_use]
    pub fn error_category(&self) -> crate::ErrorCategory {
        let decisive = self.innermost_estimation_error();
        match decisive {
            Self::InvalidSpecification(_) | Self::InvalidStabilization(_) | Self::BasisError(_) => {
                crate::ErrorCategory::Formula
            }
            Self::CustomFamily(err) => err.error_category(),
            _ => decisive.failure_category().error_category(),
        }
    }

    /// The `Enum::Variant` name that a front end prints beside the message (#2937): that of
    /// [`Self::innermost_estimation_error`].
    #[must_use]
    pub fn variant_name(&self) -> &'static str {
        match self.innermost_estimation_error() {
            Self::CustomFamily(err) => err.variant_name(),
            Self::InvalidStabilization(_) => "EstimationError::InvalidStabilization",
            Self::BasisError(_) => "EstimationError::BasisError",
            Self::LinearSystemSolveFailed(_) => "EstimationError::LinearSystemSolveFailed",
            Self::EigendecompositionFailed(_) => "EstimationError::EigendecompositionFailed",
            Self::PenaltySpectrumNonFinite { .. } => "EstimationError::PenaltySpectrumNonFinite",
            Self::PenaltySpectrumIndefinite { .. } => "EstimationError::PenaltySpectrumIndefinite",
            Self::ParameterConstraintViolation(_) => {
                "EstimationError::ParameterConstraintViolation"
            }
            Self::PirlsDidNotConverge { .. } => "EstimationError::PirlsDidNotConverge",
            Self::BlockRemlDidNotConverge { .. } => {
                "EstimationError::BlockRemlDidNotConverge"
            }
            Self::ScaleDidNotSettle { .. } => {
                "EstimationError::ScaleDidNotSettle"
            }
            Self::PerfectSeparationDetected { .. } => "EstimationError::PerfectSeparationDetected",
            Self::PrefitPerfectSeparationDetected { .. } => {
                "EstimationError::PrefitPerfectSeparationDetected"
            }
            Self::PrefitLinearSeparationDetected { .. } => {
                "EstimationError::PrefitLinearSeparationDetected"
            }
            Self::PrefitLatentScoreSeparationDetected { .. } => {
                "EstimationError::PrefitLatentScoreSeparationDetected"
            }
            Self::PrefitUnpenalizedSpaceExceedsObservations { .. } => {
                "EstimationError::PrefitUnpenalizedSpaceExceedsObservations"
            }
            Self::PrefitRankDeficientDesignDetected { .. } => {
                "EstimationError::PrefitRankDeficientDesignDetected"
            }
            Self::MultinomialSeparationDetected { .. } => {
                "EstimationError::MultinomialSeparationDetected"
            }
            Self::HessianNotPositiveDefinite { .. } => {
                "EstimationError::HessianNotPositiveDefinite"
            }
            Self::PredictiveIntervalsDeclined { .. } => {
                "EstimationError::PredictiveIntervalsDeclined"
            }
            Self::IdentifiedRankNotLocallyConstant { .. } => {
                "EstimationError::IdentifiedRankNotLocallyConstant"
            }
            Self::EdfTraceOutsideRank { .. } => "EstimationError::EdfTraceOutsideRank",
            Self::RemlOptimizationFailed(_) => "EstimationError::RemlOptimizationFailed",
            Self::StartupSeedsRefused(_) => "EstimationError::StartupSeedsRefused",
            Self::TrialPointRefused { .. } => "EstimationError::TrialPointRefused",
            Self::BlockQuadratureCorrectionRefused { .. } => {
                "EstimationError::BlockQuadratureCorrectionRefused"
            }
            Self::OuterObjectiveEvaluationFailed { .. } => {
                "EstimationError::OuterObjectiveEvaluationFailed"
            }
            Self::RemlDidNotConverge { .. } => "EstimationError::RemlDidNotConverge",
            Self::DominatedCertifiedPlateau { .. } => "EstimationError::DominatedCertifiedPlateau",
            Self::FitDidNotConverge { .. } => "EstimationError::FitDidNotConverge",
            Self::GradientUnavailable { .. } => "EstimationError::GradientUnavailable",
            Self::LayoutError(_) => "EstimationError::LayoutError",
            Self::InnerSolveUnresolvedAtRho { .. } => "EstimationError::InnerSolveUnresolvedAtRho",
            Self::ModelIsUnidentified { .. } => "EstimationError::ModelIsUnidentified",
            Self::SingularFactorPivot { .. } => "EstimationError::SingularFactorPivot",
            Self::SymbolicFactorizationFailed { .. } => {
                "EstimationError::SymbolicFactorizationFailed"
            }
            Self::InvalidInput(_) => "EstimationError::InvalidInput",
            Self::FitResultInvariantViolated(_) => "EstimationError::FitResultInvariantViolated",
            Self::ProfiledResidualUnresolved { .. } => {
                "EstimationError::ProfiledResidualUnresolved"
            }
            Self::InverseLinkDomainViolation { .. } => {
                "EstimationError::InverseLinkDomainViolation"
            }
            Self::LinkFeasibilityBoundaryOptimum { .. } => {
                "EstimationError::LinkFeasibilityBoundaryOptimum"
            }
            Self::PirlsRowGeometryUnrepresentable { .. } => {
                "EstimationError::PirlsRowGeometryUnrepresentable"
            }
            Self::ExactTweedieSeriesWorkLimit { .. } => {
                "EstimationError::ExactTweedieSeriesWorkLimit"
            }
            Self::DenseMaterializationRefused { .. } => {
                "EstimationError::DenseMaterializationRefused"
            }
            Self::LogStrengthDomainViolation { .. } => {
                "EstimationError::LogStrengthDomainViolation"
            }
            Self::InvalidSpecification(_) => "EstimationError::InvalidSpecification",
        }
    }
}

#[cfg(test)]
mod advice_policy_tests {
    use super::*;

    #[test]
    fn advice_is_keyed_on_the_variant_and_flows_through_the_basis_wrapper() {
        let separation = EstimationError::PrefitPerfectSeparationDetected {
            column_index: 3,
            threshold: 0.5,
            positive_above_threshold: true,
        };
        let advice = separation.advice().expect("separation advice");
        assert!(advice.contains("column 3"), "{advice}");
        assert!(advice.contains("Jeffreys"), "{advice}");
        assert!(advice.contains("Fix the SAS or mixture link parameters"), "{advice}");

        let conditioning = EstimationError::ModelIsUnidentified {
            context: "weighted design range",
        };
        let advice = conditioning.advice().expect("conditioning advice");
        assert!(advice.contains("collinear"), "{advice}");

        let basis = EstimationError::BasisError(BasisError::duchon_smoothness_insufficient(
            "hybrid diagonal",
            0,
            3,
            1,
            0.5,
        ));
        let advice = basis.advice().expect("basis advice");
        assert!(advice.contains("power"), "{advice}");

        assert!(
            EstimationError::InvalidInput("dimension=16".into())
                .advice()
                .is_none()
        );
    }

    #[test]
    fn advice_reads_through_a_custom_family_outer_smoothing_failure() {
        let wrapped = EstimationError::CustomFamily(CustomFamilyError::OuterSmoothingFailed {
            reason: "outer smoothing optimization failed".to_string(),
            last_refusal: None,
            search_inner_refusal: None,
            outer_error: std::sync::Arc::new(EstimationError::ModelIsUnidentified {
                context: "weighted design range",
            }),
        });
        assert_eq!(
            wrapped.variant_name(),
            "EstimationError::ModelIsUnidentified"
        );
        let advice = wrapped
            .advice()
            .expect("the wrapped failure's advice survives the custom-family wrapper");
        assert!(advice.contains("collinear"), "{advice}");
    }
}

#[cfg(test)]
mod trial_point_classification_tests {
    use super::*;

    /// Every inner-solve retreat is a trial-point infeasibility (#2593).
    #[test]
    fn every_inner_solve_retreat_is_a_trial_point_infeasibility() {
        let retreats = [
            EstimationError::InnerSolveUnresolvedAtRho {
                context: "penalized Hessian factorization",
            },
            EstimationError::PerfectSeparationDetected {
                iteration: 3,
                max_abs_eta: 1.0e3,
            },
            EstimationError::MultinomialSeparationDetected {
                iteration: 3,
                max_abs_eta: 1.0e3,
                active_class_index: 1,
                row_index: 2,
            },
            EstimationError::PirlsDidNotConverge {
                iterations: 40,
                budget: 40,
                stop: "max iterations reached".to_string(),
                last_change: 1.0e-2,
            },
        ];
        for error in retreats {
            assert!(error.is_trial_point_infeasible(), "fixture must be a retreat: {error}");
        }
    }

    /// The failure #2590 is about: a refusal produced at one rho must not be
    /// graded fatal because it crossed a boundary that kept only its text.
    #[test]
    fn a_custom_family_trial_point_refusal_stays_recoverable() {
        let reason = "joint Newton returned an indefinite mode at this rho";
        assert!(
            EstimationError::CustomFamily(CustomFamilyError::trial_point(reason))
                .is_trial_point_infeasible()
        );
        assert!(
            !EstimationError::RemlOptimizationFailed(reason.to_string())
                .is_trial_point_infeasible(),
            "the prose-only variant is exactly what must NOT carry a rho-local refusal"
        );
    }
}

impl From<LinalgError> for EstimationError {
    fn from(error: LinalgError) -> Self {
        match error {
            LinalgError::InvalidInput(message) => EstimationError::InvalidInput(message),
            LinalgError::HessianNotPositiveDefinite { min_eigenvalue } => {
                EstimationError::HessianNotPositiveDefinite { min_eigenvalue }
            }
            // gam-linalg speaks of the matrix it was given. P-IRLS gives it the penalized Hessian,
            // so a lost pivot there is ρ-local. The symbolic stages read only the sparsity pattern
            // (#4468).
            LinalgError::PenalizedPivotUnresolvedAtRho { context } => {
                EstimationError::InnerSolveUnresolvedAtRho { context }
            }
            LinalgError::SymbolicFactorizationFailed { stage } => {
                EstimationError::SymbolicFactorizationFailed { stage }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A boundary optimum is an input-class, trial-infeasible refusal whose
    /// message states the feasible set as an inequality, not as an interval
    /// with a `f64::MAX` endpoint spelled out in full.
    #[test]
    fn link_feasibility_boundary_optimum_reads_its_feasible_set() {
        let boundary = |lower, upper| EstimationError::LinkFeasibilityBoundaryOptimum {
            link: "identity",
            eta: 0.0,
            lower,
            upper,
            iterations: 2,
            gradient_norm: 282.8,
        };
        let above = boundary(0.0, f64::MAX);
        assert!(above.is_trial_point_infeasible());
        assert_eq!(above.failure_category(), FailureCategory::Input);
        let message = above.to_string();
        assert!(message.contains("feasible set eta > 0)"), "{message}");
        assert!(!message.contains("1797693"), "{message}");
        assert!(boundary(-f64::MAX, 0.0).to_string().contains("feasible set eta < 0)"));
        assert!(boundary(0.0, 1.0).to_string().contains("feasible set 0 < eta < 1)"));
    }

    // ── stationarity rung provenance (#2458) ─────────────────────────────────

    fn reml_refusal(standard: StationarityStandard) -> EstimationError {
        EstimationError::RemlDidNotConverge {
            context: "unit".to_string(),
            reason: "budget exhausted".to_string(),
            iterations: 7,
            final_value: -1.25,
            projected_grad_norm: Some(7.5e-1),
            stationarity_standard: standard,
            rho_checkpoint: vec![0.5],
        }
    }

    fn measured(label: &'static str, derived_standard: bool) -> StationarityStandard {
        StationarityStandard::Measured {
            bound: 1.0e-2,
            rung: StationarityRung {
                label,
                derived_standard,
            },
        }
    }

    /// A refusal states its bound, its gradient norm and which standard it was
    /// held to, so a reader does not have to infer the rung from the numbers.
    #[test]
    fn refusal_message_carries_the_rung_and_whether_it_is_derived() {
        let derived = reml_refusal(measured("curvature-resolvability", true)).to_string();
        assert!(
            derived.contains("rung=curvature-resolvability"),
            "refusal must name its rung: {derived}"
        );
        assert!(
            derived.contains("derived_standard=true"),
            "refusal must say whether the rung is the derived standard: {derived}"
        );

        let substitute = reml_refusal(measured("solver-band", false)).to_string();
        assert!(substitute.contains("rung=solver-band"), "{substitute}");
        assert!(
            substitute.contains("derived_standard=false"),
            "a gradient-magnitude substitute must not read as the derived standard: {substitute}"
        );
        assert!(substitute.contains("1.000e-2"), "bound: {substitute}");
        assert!(substitute.contains("7.500e-1"), "gradient norm: {substitute}");
    }

    /// A refusal reached before any stationarity comparison prints no bound:
    /// one would read as a comparison that never happened.
    #[test]
    fn a_refusal_without_a_comparison_reports_no_bound() {
        let message = reml_refusal(StationarityStandard::NoComparison).to_string();
        assert!(
            message.contains("against no stationarity bound"),
            "a refusal that applied no bound must say so: {message}"
        );
        assert!(
            !message.contains("rung="),
            "no rung may be claimed where no bound was applied: {message}"
        );
        assert!(
            !message.contains("1.000e-2"),
            "no bound value may appear where none was applied: {message}"
        );
    }

    // ── is_trial_point_infeasible ─────────────────────────────────────────────

    /// The penalized object carries λ, so its failure is a fact about this ρ
    /// and the search retreats (the table above); no ρ repairs these (#4468).
    #[test]
    fn lambda_free_failures_are_not_a_retreat() {
        for fatal in [
            EstimationError::InvalidInput("bad".to_string()),
            EstimationError::ModelIsUnidentified {
                context: "weighted design range",
            },
            EstimationError::SingularFactorPivot {
                context: "lower-triangular solve",
                index: 3,
                pivot: 0.0,
            },
            EstimationError::SymbolicFactorizationFailed {
                stage: "fill-reducing ordering",
            },
        ] {
            assert!(
                !fatal.is_trial_point_infeasible(),
                "{} is λ-free, so no ρ repairs it",
                fatal.variant_name()
            );
        }
    }

    #[test]
    fn fatal_outer_evaluation_is_typed_and_idempotent() {
        let error = EstimationError::fatal_outer_evaluation(
            "seed screening",
            EstimationError::InvalidInput("frame mismatch".to_string()),
        );
        assert!(error.is_fatal_outer_evaluation());
        assert!(error.to_string().contains("frame mismatch"));

        let nested = EstimationError::fatal_outer_evaluation("fallback plan", error);
        assert!(nested.is_fatal_outer_evaluation());
        assert_eq!(
            nested.to_string().matches("Fatal outer-objective").count(),
            1,
            "fatal provenance must not be re-wrapped at every orchestration layer"
        );
    }

    #[test]
    fn repeated_trial_context_preserves_typed_source_and_each_context() {
        let wrapped = EstimationError::HessianNotPositiveDefinite {
            min_eigenvalue: -0.5,
        }
        .wrap_preserving_trial_point("row likelihood")
        .wrap_preserving_trial_point("outer smoothing");
        let message = wrapped.to_string();
        assert!(message.contains("row likelihood"), "{message}");
        assert!(message.contains("outer smoothing"), "{message}");
        assert!(matches!(wrapped.innermost_estimation_error(),
            EstimationError::HessianNotPositiveDefinite { min_eigenvalue } if *min_eigenvalue == -0.5));
        assert_eq!(wrapped.failure_category(), FailureCategory::Numerical);
        assert_eq!(
            wrapped.variant_name(),
            "EstimationError::HessianNotPositiveDefinite"
        );
        assert!(
            wrapped
                .advice()
                .expect("typed advice")
                .contains("collinear")
        );
        assert!(std::error::Error::source(&wrapped).is_some());
        assert!(!wrapped.is_trial_point_infeasible());
        assert!(wrapped.is_fatal_outer_evaluation());

        let refused = EstimationError::TrialPointRefused {
            reason: "outside domain".into(),
        }
        .wrap_preserving_trial_point("row likelihood")
        .wrap_preserving_trial_point("outer smoothing");
        assert!(refused.is_trial_point_infeasible());
        assert!(!refused.is_fatal_outer_evaluation());
        for context in ["outside domain", "row likelihood", "outer smoothing"] {
            assert!(refused.to_string().contains(context));
        }
    }

    // ── error message content ─────────────────────────────────────────────────

    #[test]
    fn pirls_did_not_converge_names_iterations_budget_and_stop() {
        // A solve that stopped after 3 of 42 iterations on a plateau must say so,
        // not claim to have spent the budget (#2705, #1561).
        let err = EstimationError::PirlsDidNotConverge {
            iterations: 3,
            budget: 42,
            stop: "LM step search exhausted".to_string(),
            last_change: 0.001,
        };
        let message = err.to_string();
        assert!(message.contains("after 3 of 42 iteration(s)"), "{message}");
        assert!(message.contains("LM step search exhausted"), "{message}");
        assert!(!message.contains("within 42 iterations"), "{message}");
    }

    /// A stage that is a fact about the trial point backs the outer search off it
    /// (#784). A corrector that breaks its contract does so at every ρ.
    #[test]
    fn block_quadrature_correction_refusals_back_off_only_at_rho_local_stages_784() {
        use BlockQuadratureCorrectionStage as Stage;
        for (stage, local, category) in [
            (
                Stage::NonPositivePenalizedCurvature { min_eigenvalue: -1e-3 },
                true,
                FailureCategory::Convergence,
            ),
            (
                Stage::WithoutObservedCurvature { block_dim: 2 },
                true,
                FailureCategory::Convergence,
            ),
            (
                Stage::CorrectorReturnedNoMoments { block_dim: 3 },
                false,
                FailureCategory::Invariant,
            ),
        ] {
            let error = EstimationError::BlockQuadratureCorrectionRefused { stage };
            assert_eq!(error.is_trial_point_infeasible(), local, "{error}");
            assert_eq!(error.failure_category(), category, "{error}");
        }
    }
}

/// The text of [`EstimationError::HessianNotPositiveDefinite`].
///
/// A Cholesky that fails although the smallest eigenvalue is positive does not show an indefinite
/// matrix, but a condition number beyond float precision or a non-finite assembly. The text names
/// the case that the eigenvalue indicates (#2316).
fn hessian_not_positive_definite_message(min_eigenvalue: f64) -> String {
    if min_eigenvalue.is_finite() && min_eigenvalue > 0.0 {
        format!(
            "Hessian factorization failed although the (lower-triangle) spectrum is positive \
             (minimum eigenvalue: {min_eigenvalue:.4e}): the condition number exceeds float \
             precision or the assembled matrix is asymmetric/non-finite outside the factored \
             triangle. This indicates a numerical instability in the Hessian assembly or scaling."
        )
    } else {
        format!(
            "Hessian matrix is not positive definite (minimum eigenvalue: {min_eigenvalue:.4e}). \
             This indicates a numerical instability."
        )
    }
}

/// The clause of [`EstimationError::IdentifiedRankNotLocallyConstant`] about the unidentified
/// eigenvalues, empty for a full-rank Hessian.
fn unidentified_eigenvalue_motion(largest: Option<f64>, reachable: Option<f64>) -> String {
    match (largest, reachable) {
        (Some(sigma), Some(reachable)) => {
            format!("; the largest unidentified eigenvalue {sigma:.4e} can rise to {reachable:.4e}")
        }
        _ => String::new(),
    }
}

/// Where the block-local quadrature correction (#784) refused, with what it measured there.
#[derive(Clone, Debug)]
pub enum BlockQuadratureCorrectionStage {
    /// The order search could not resolve every block axis at this rho.
    OrderSearchRefused(crate::laplace_sampler_contract::BlockQuadratureOrderRefusal),
    /// Before the admission latched, the selected rule's paired differences did not resolve
    /// `min(|Δ_b|, 1/n_eff²)` at this rho.
    UnresolvedAtAdmission {
        quadrature_error: f64,
        resolution_target: f64,
        axis_orders: Vec<usize>,
        node_count: usize,
    },
    /// The corrector returned no gradient moments for a non-empty block. Its contract allows
    /// that only for an empty one, so this is a defect at every rho.
    CorrectorReturnedNoMoments { block_dim: usize },
    /// The admission latched a block dimension without the block's functionals, or with ones of
    /// another coefficient dimension. The two latch together, so this is a defect at every rho.
    LatchedBlockUnavailable { block_dim: usize, coefficient_dim: usize },
    /// At this rho the admitted block's functionals are not told apart by the posterior, so the
    /// axes that move them are not determined.
    BlockFunctionalsDependent { smallest_spread: f64, resolution: f64 },
    /// The penalized Hessian at this rho's mode has a non-positive or non-finite eigenvalue, so
    /// the implicit mode response the exact gradient channels contract against is undefined.
    NonPositivePenalizedCurvature { min_eigenvalue: f64 },
    /// At admission the per-eigenpair residual bounds that decide whether an eigenvalue gap is
    /// measured could not be computed.
    EigenpairResolutionUnavailable { reason: String },
    /// At admission a flagged eigenvalue and another one of the penalized Hessian lie within the
    /// sum of their measured resolutions, where the directions to integrate are not determined.
    EigenframeNearDegeneracy {
        block_eigenvalue: f64,
        other_eigenvalue: f64,
        gap: f64,
        tolerance: f64,
    },
    /// The inner solve at this rho could not certify the observed curvature. The block marginal's
    /// mixed-axis term and its derivatives need the Hessian weights to be the likelihood's own
    /// second derivative.
    WithoutObservedCurvature { block_dim: usize },
}

impl BlockQuadratureCorrectionStage {
    /// Whether the stage is a fact about its trial point, which the outer search can back away
    /// from. No wildcard arm, as in [`EstimationError::is_trial_point_infeasible`].
    #[must_use]
    pub fn is_trial_point_local(&self) -> bool {
        match self {
            Self::OrderSearchRefused(_)
            | Self::UnresolvedAtAdmission { .. }
            | Self::NonPositivePenalizedCurvature { .. }
            | Self::BlockFunctionalsDependent { .. }
            | Self::EigenpairResolutionUnavailable { .. }
            | Self::EigenframeNearDegeneracy { .. }
            | Self::WithoutObservedCurvature { .. } => true,
            Self::CorrectorReturnedNoMoments { .. } | Self::LatchedBlockUnavailable { .. } => {
                false
            }
        }
    }
}

impl std::fmt::Display for BlockQuadratureCorrectionStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OrderSearchRefused(refusal) => {
                write!(f, "the order search refused at this rho: {refusal}")
            }
            Self::UnresolvedAtAdmission {
                quadrature_error,
                resolution_target,
                axis_orders,
                node_count,
            } => write!(
                f,
                "at admission the paired Gauss-Hermite error {quadrature_error:.4e} does not \
                 resolve min(|Δ_b|, 1/n_eff²)={resolution_target:.4e} (axis orders \
                 {axis_orders:?}, {node_count} nodes)"
            ),
            Self::CorrectorReturnedNoMoments { block_dim } => write!(
                f,
                "the corrector returned no gradient moments for a {block_dim}-direction block; \
                 its contract reserves absent moments for the empty block"
            ),
            Self::LatchedBlockUnavailable { block_dim, coefficient_dim } => write!(
                f,
                "the admission latched a {block_dim}-direction block whose functionals are absent \
                 or not over this fit's {coefficient_dim} coefficients"
            ),
            Self::BlockFunctionalsDependent { smallest_spread, resolution } => write!(
                f,
                "the admitted block's functionals are not told apart at this rho: their smallest \
                 spread {smallest_spread:.3e} is within its resolution {resolution:.3e}"
            ),
            Self::NonPositivePenalizedCurvature { min_eigenvalue } => write!(
                f,
                "the penalized Hessian at this rho's mode has the non-positive eigenvalue \
                 {min_eigenvalue:.4e}, so the implicit mode response is undefined"
            ),
            Self::EigenpairResolutionUnavailable { reason } => {
                write!(
                    f,
                    "the eigenpair residual bounds are unavailable at this rho: {reason}"
                )
            }
            Self::EigenframeNearDegeneracy {
                block_eigenvalue,
                other_eigenvalue,
                gap,
                tolerance,
            } => write!(
                f,
                "block eigenvalue {block_eigenvalue:.6e} and eigenvalue {other_eigenvalue:.6e} \
                 differ by {gap:.3e}, within their summed resolution {tolerance:.3e}, so the \
                 directions to integrate are not determined"
            ),
            Self::WithoutObservedCurvature { block_dim } => write!(
                f,
                "the {block_dim}-direction block marginal needs the observed curvature, which this \
                 rho's inner solve could not certify"
            ),
        }
    }
}

use ndarray::{Array1, ArrayView1};
use serde::{Deserialize, Serialize};

/// Hyperprior placed on a coefficient group's precision / log-precision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CoefficientGroupPrior {
    Flat,
    NormalLogPrecision {
        mean: f64,
        sd: f64,
    },
    GammaPrecision {
        shape: f64,
        rate: f64,
    },
    /// Penalized-complexity prior calibrated by `P(exp(-rho/2) > upper) =
    /// tail_prob`; see [`RhoPrior::PenalizedComplexity`].
    PenalizedComplexity {
        upper: f64,
        tail_prob: f64,
    },
}

impl CoefficientGroupPrior {
    pub fn to_rho_prior(&self) -> RhoPrior {
        match *self {
            Self::Flat => RhoPrior::Flat,
            Self::NormalLogPrecision { mean, sd } => RhoPrior::Normal { mean, sd },
            Self::GammaPrecision { shape, rate } => RhoPrior::GammaPrecision { shape, rate },
            Self::PenalizedComplexity { upper, tail_prob } => {
                RhoPrior::PenalizedComplexity { upper, tail_prob }
            }
        }
    }

    pub fn validate(&self, context: &str) -> Result<(), String> {
        match *self {
            Self::Flat => Ok(()),
            Self::NormalLogPrecision { mean, sd } => {
                if !mean.is_finite() {
                    return Err(format!(
                        "{context} Normal log-precision prior requires finite mean, got {mean}"
                    ));
                }
                if !sd.is_finite() || sd <= 0.0 {
                    return Err(format!(
                        "{context} Normal log-precision prior requires sd > 0, got {sd}"
                    ));
                }
                Ok(())
            }
            Self::GammaPrecision { shape, rate } => {
                if !shape.is_finite() || shape <= 0.0 {
                    return Err(format!(
                        "{context} Gamma precision prior requires shape > 0, got {shape}"
                    ));
                }
                if !rate.is_finite() || rate < 0.0 {
                    return Err(format!(
                        "{context} Gamma precision prior requires rate >= 0, got {rate}"
                    ));
                }
                Ok(())
            }
            Self::PenalizedComplexity { upper, tail_prob } => {
                if !upper.is_finite() || upper <= 0.0 {
                    return Err(format!(
                        "{context} penalized-complexity prior requires upper > 0, got {upper}"
                    ));
                }
                if !tail_prob.is_finite() || tail_prob <= 0.0 || tail_prob >= 1.0 {
                    return Err(format!(
                        "{context} penalized-complexity prior requires tail probability in (0, 1), got {tail_prob}"
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Shared default for monotone wiggle/deviation blocks. Formula DSL defaults,
/// workflow configs, and runtime deviation blocks should all derive from this
/// type so reproducible presets do not drift across layers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WigglePenaltyConfig {
    pub degree: usize,
    pub num_internal_knots: usize,
    pub penalty_orders: Vec<usize>,
    pub double_penalty: bool,
    pub monotonicity_eps: f64,
}

impl WigglePenaltyConfig {
    pub fn cubic_triple_operator_default() -> Self {
        Self {
            degree: 3,
            num_internal_knots: 8,
            penalty_orders: vec![1, 2, 3],
            double_penalty: true,
            monotonicity_eps: 1e-4,
        }
    }
}

/// Shared engine-level link selector for generalized models. This is the
/// "wide" link descriptor: CLI parsing, formula DSL, and the projection from
/// `InverseLink::link_function()` all live in this enum, so it carries every
/// link kind the engine knows about — including the state-bearing
/// `Sas` / `BetaLogistic` cases.
///
/// `LinkFunction` is *not* the right type for the state-less `InverseLink::Standard`
/// cell. Use [`StandardLink`] there: the type system then refuses to construct
/// a state-less `Standard(Sas)` / `Standard(BetaLogistic)` placeholder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LinkFunction {
    Logit,
    Probit,
    CLogLog,
    LogLog,
    Cauchit,
    Sas,
    BetaLogistic,
    Identity,
    Log,
    /// Square-root link `g(mu) = sqrt(mu)`, `mu = eta^2` on `eta > 0`: the
    /// variance-stabilising Poisson link.
    Sqrt,
    /// Reciprocal link `g(mu) = 1/mu`, `mu = 1/eta`: the canonical Gamma link.
    Inverse,
    /// Inverse-square link `g(mu) = 1/mu^2`, `mu = eta^(-1/2)`: the canonical
    /// inverse-Gaussian link.
    InverseSquared,
}

impl LinkFunction {
    /// Every link, in the order error messages list them. The single source of
    /// the link vocabulary: parsers, legality listings and diagnostics derive
    /// their name sets from this table rather than spelling them out.
    pub const ALL: [LinkFunction; 12] = [
        Self::Identity,
        Self::Log,
        Self::Sqrt,
        Self::Inverse,
        Self::InverseSquared,
        Self::Logit,
        Self::Probit,
        Self::CLogLog,
        Self::LogLog,
        Self::Cauchit,
        Self::Sas,
        Self::BetaLogistic,
    ];

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Logit => "logit",
            Self::Probit => "probit",
            Self::CLogLog => "cloglog",
            Self::LogLog => "loglog",
            Self::Cauchit => "cauchit",
            Self::Sas => "sas",
            Self::BetaLogistic => "beta-logistic",
            Self::Identity => "identity",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Inverse => "inverse",
            Self::InverseSquared => "inverse-squared",
        }
    }

    /// Link spellings that are not accepted, each with the one canonical
    /// [`Self::name`] that means the same link (SPEC R25: one spelling per
    /// behavior). [`UnknownLinkName`] names the canonical spelling when a
    /// caller writes one of these.
    const REMOVED_SPELLINGS: [(&'static str, Self); 5] = [
        ("1/mu", Self::Inverse),
        ("1/mu^2", Self::InverseSquared),
        ("inv-squared", Self::InverseSquared),
        ("inv_squared", Self::InverseSquared),
        ("betalogistic", Self::BetaLogistic),
    ];

    /// The binomial links' family-qualified names (`binomial-probit`), so a
    /// `--family` value is also a valid `--link` / `link(type=...)` / `link=`.
    const fn family_qualified_name(self) -> Option<&'static str> {
        match self {
            Self::Logit => Some("binomial-logit"),
            Self::Probit => Some("binomial-probit"),
            Self::CLogLog => Some("binomial-cloglog"),
            Self::LogLog
            | Self::Cauchit
            | Self::Sas
            | Self::BetaLogistic
            | Self::Identity
            | Self::Log
            | Self::Sqrt
            | Self::Inverse
            | Self::InverseSquared => None,
        }
    }

    /// Parse a link name: one of the canonical [`Self::name`]s (or a binomial
    /// link's family-qualified name), compared case-insensitively. Returns
    /// `None` for any other spelling; callers report it through
    /// [`UnknownLinkName`], whose message lists [`Self::ALL`] and names the
    /// canonical spelling of a removed one.
    pub fn from_name(raw: &str) -> Option<Self> {
        let normalized = raw.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|link| {
            link.name() == normalized || link.family_qualified_name() == Some(normalized.as_str())
        })
    }

    /// The canonical link a refused spelling stands for: a removed alias, or
    /// an underscore spelling of a hyphenated name (`inverse_squared`).
    pub fn canonical_for_unknown(raw: &str) -> Option<Self> {
        let normalized = raw.trim().to_ascii_lowercase();
        Self::REMOVED_SPELLINGS
            .into_iter()
            .find(|(removed, _)| *removed == normalized)
            .map(|(_, link)| link)
            .or_else(|| {
                normalized
                    .contains('_')
                    .then(|| Self::from_name(&normalized.replace('_', "-")))
                    .flatten()
            })
    }

    /// `a|b|c` listing of the given links' canonical names.
    pub fn join_names(links: &[LinkFunction]) -> String {
        links
            .iter()
            .map(|link| link.name())
            .collect::<Vec<_>>()
            .join("|")
    }
}

/// An unrecognised link name. The message lists the full canonical link
/// vocabulary, generated from [`LinkFunction::ALL`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownLinkName(pub String);

impl std::fmt::Display for UnknownLinkName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match LinkFunction::canonical_for_unknown(&self.0) {
            Some(canonical) => write!(
                f,
                "unknown link `{}`; use `{}`",
                self.0.trim(),
                canonical.name()
            ),
            None => write!(
                f,
                "unsupported link type '{}'; use one of {}",
                self.0,
                LinkFunction::join_names(&LinkFunction::ALL)
            ),
        }
    }
}

impl std::error::Error for UnknownLinkName {}

/// Legal-only link descriptor for the state-less `InverseLink::Standard` cell.
///
/// `Sas` / `BetaLogistic` are state-bearing and live in their own
/// `InverseLink::Sas(_)` / `InverseLink::BetaLogistic(_)` variants. The type
/// system enforces that fact by omitting them here, so the historical
/// "state-less placeholder" pattern (`InverseLink::Standard(LinkFunction::Sas)`)
/// no longer compiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StandardLink {
    Logit,
    Probit,
    CLogLog,
    LogLog,
    Cauchit,
    Identity,
    Log,
    Sqrt,
    Inverse,
    InverseSquared,
}

impl StandardLink {
    #[inline]
    pub const fn name(self) -> &'static str {
        self.as_link_function().name()
    }

    #[inline]
    pub const fn as_link_function(self) -> LinkFunction {
        match self {
            Self::Logit => LinkFunction::Logit,
            Self::Probit => LinkFunction::Probit,
            Self::CLogLog => LinkFunction::CLogLog,
            Self::LogLog => LinkFunction::LogLog,
            Self::Cauchit => LinkFunction::Cauchit,
            Self::Identity => LinkFunction::Identity,
            Self::Log => LinkFunction::Log,
            Self::Sqrt => LinkFunction::Sqrt,
            Self::Inverse => LinkFunction::Inverse,
            Self::InverseSquared => LinkFunction::InverseSquared,
        }
    }
}

impl From<StandardLink> for LinkFunction {
    #[inline]
    fn from(link: StandardLink) -> Self {
        link.as_link_function()
    }
}

/// Error returned when narrowing a wide [`LinkFunction`] into a [`StandardLink`].
/// `Sas` and `BetaLogistic` are state-bearing and have no legal `Standard(_)`
/// representation; they must be routed through `InverseLink::Sas` /
/// `InverseLink::BetaLogistic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateBearingLinkInStandardSlot(pub LinkFunction);

impl std::fmt::Display for StateBearingLinkInStandardSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "state-bearing link `{}` cannot be carried by `InverseLink::Standard`; \
             route through `InverseLink::Sas` / `InverseLink::BetaLogistic`",
            self.0.name()
        )
    }
}

impl std::error::Error for StateBearingLinkInStandardSlot {}

impl TryFrom<LinkFunction> for StandardLink {
    type Error = StateBearingLinkInStandardSlot;

    #[inline]
    fn try_from(link: LinkFunction) -> Result<Self, Self::Error> {
        match link {
            LinkFunction::Logit => Ok(Self::Logit),
            LinkFunction::Probit => Ok(Self::Probit),
            LinkFunction::CLogLog => Ok(Self::CLogLog),
            LinkFunction::LogLog => Ok(Self::LogLog),
            LinkFunction::Cauchit => Ok(Self::Cauchit),
            LinkFunction::Identity => Ok(Self::Identity),
            LinkFunction::Log => Ok(Self::Log),
            LinkFunction::Sqrt => Ok(Self::Sqrt),
            LinkFunction::Inverse => Ok(Self::Inverse),
            LinkFunction::InverseSquared => Ok(Self::InverseSquared),
            LinkFunction::Sas | LinkFunction::BetaLogistic => {
                Err(StateBearingLinkInStandardSlot(link))
            }
        }
    }
}

/// Supported inverse-link components for convex blended inverse links.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LinkComponent {
    Probit,
    Logit,
    CLogLog,
    LogLog,
    Cauchit,
}

impl LinkComponent {
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Probit => "probit",
            Self::Logit => "logit",
            Self::CLogLog => "cloglog",
            Self::LogLog => "loglog",
            Self::Cauchit => "cauchit",
        }
    }

    /// The standalone link this mixture component IS.
    ///
    /// Every component of a blended link is one of the standard bounded links, so
    /// anything defined per standard link — a cancellation-free tail complement,
    /// for instance — applies to a component unchanged. Making the correspondence
    /// a method rather than a match at each use site is what keeps a new
    /// component from silently acquiring a default.
    #[inline]
    pub const fn as_standard_link(self) -> StandardLink {
        match self {
            Self::Probit => StandardLink::Probit,
            Self::Logit => StandardLink::Logit,
            Self::CLogLog => StandardLink::CLogLog,
            Self::LogLog => StandardLink::LogLog,
            Self::Cauchit => StandardLink::Cauchit,
        }
    }
}

/// User-facing configuration for a blended inverse link.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixtureLinkSpec {
    pub components: Vec<LinkComponent>,
    /// Free logits for components [0..K-2]. The final component logit is fixed at 0.
    pub initial_rho: Array1<f64>,
}

/// Runtime blended-link state with precomputed softmax weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixtureLinkState {
    pub components: Vec<LinkComponent>,
    /// Free logits for components [0..K-2]. The final component logit is fixed at 0.
    pub rho: Array1<f64>,
    /// Softmax-normalized component weights (length K).
    pub pi: Array1<f64>,
}

/// User-facing configuration for the continuous sinh-arcsinh inverse link.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SasLinkSpec {
    pub initial_epsilon: f64,
    pub initial_log_delta: f64,
}

/// Runtime state shared by the two-parameter `Sas` and `BetaLogistic` links:
/// an `epsilon` skew/asymmetry term plus a raw log-scale parameter (`log_delta`)
/// and its derived positive companion (`delta`). The `delta` field's meaning is
/// link-specific — see its doc — so derivative kernels must consume `log_delta`,
/// never `delta`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SasLinkState {
    pub epsilon: f64,
    /// Raw optimization parameter. For `Sas` this is the pre-bound log-tail; for
    /// `BetaLogistic` it is the unconstrained log geometric-mean beta shape (the
    /// `log_shape_center` the beta-logistic kernels expect).
    pub log_delta: f64,
    /// Derived positive companion of `log_delta`. Its meaning depends on the link:
    /// - `Sas`: effective tail parameter `delta = exp(g(log_delta))`, with `g` the
    ///   interior-exact compact-support map of `mixture_link::smooth_bound_jet` on
    ///   the log-delta chart's own domain (`sas_log_delta_domain_bound`).
    /// - `BetaLogistic`: geometric-mean beta shape `exp(log_delta) = sqrt(a*b)`.
    ///
    /// The beta-logistic derivative kernels take `log_delta` (the log center), so
    /// passing this exponentiated `delta` to them would be off by an `exp`.
    pub delta: f64,
}

/// Fixed latent Gaussian scale for the exact marginal cloglog family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LatentCLogLogState {
    pub latent_sd: f64,
}

impl LatentCLogLogState {
    #[inline]
    pub fn new(latent_sd: f64) -> Result<Self, String> {
        if !latent_sd.is_finite() || latent_sd < 0.0 {
            return Err(format!(
                "latent cloglog standard deviation must be finite and >= 0, got {latent_sd}"
            ));
        }
        Ok(Self { latent_sd })
    }
}

/// Parameterized inverse-link selector used where mu/derivatives are evaluated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum InverseLink {
    Standard(StandardLink),
    LatentCLogLog(LatentCLogLogState),
    Sas(SasLinkState),
    BetaLogistic(SasLinkState),
    Mixture(MixtureLinkState),
}

impl InverseLink {
    /// The link's name as a model reports it. Unlike
    /// [`InverseLink::link_function`], every state-bearing link keeps its own
    /// name: a blended mixture is not a logit link.
    #[inline]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Standard(link) => link.name(),
            Self::LatentCLogLog(_) => "latent-cloglog",
            Self::Sas(_) => "sas",
            Self::BetaLogistic(_) => "beta-logistic",
            Self::Mixture(_) => "mixture",
        }
    }

    #[inline]
    pub const fn link_function(&self) -> LinkFunction {
        match self {
            Self::Standard(link) => link.as_link_function(),
            Self::LatentCLogLog(_) => LinkFunction::CLogLog,
            Self::Sas(_) => LinkFunction::Sas,
            Self::BetaLogistic(_) => LinkFunction::BetaLogistic,
            Self::Mixture(_) => LinkFunction::Logit,
        }
    }

    #[inline]
    pub const fn mixture_state(&self) -> Option<&MixtureLinkState> {
        match self {
            Self::Mixture(state) => Some(state),
            _ => None,
        }
    }

    #[inline]
    pub const fn sas_state(&self) -> Option<&SasLinkState> {
        match self {
            Self::Sas(state) | Self::BetaLogistic(state) => Some(state),
            _ => None,
        }
    }

    #[inline]
    pub const fn latent_cloglog_state(&self) -> Option<&LatentCLogLogState> {
        match self {
            Self::LatentCLogLog(state) => Some(state),
            _ => None,
        }
    }

    /// Whether this inverse link exposes the Fisher-weight jet consumed by
    /// higher-order Firth/Jeffreys corrections.
    ///
    /// The numerical jet evaluation lives in `gam-solve`; the capability is a
    /// property of the link vocabulary and therefore belongs here with the
    /// variants it classifies.
    #[inline]
    pub const fn has_fisher_weight_jet(&self) -> bool {
        matches!(
            self,
            Self::Standard(
                StandardLink::Logit
                    | StandardLink::Probit
                    | StandardLink::CLogLog
                    | StandardLink::LogLog
                    | StandardLink::Cauchit,
            ) | Self::LatentCLogLog(_)
                | Self::Sas(_)
                | Self::BetaLogistic(_)
                | Self::Mixture(_)
        )
    }
}

/// The `InverseLink` a bare [`LinkFunction`] names, for legality probing only.
/// `is_legal_cell` never reads a SAS / beta-logistic state, so the neutral
/// state (`ε = 0`, `log δ = 0`) stands in for it.
fn legality_probe(link: LinkFunction) -> InverseLink {
    const NEUTRAL: SasLinkState = SasLinkState {
        epsilon: 0.0,
        log_delta: 0.0,
        delta: 1.0,
    };
    match link {
        LinkFunction::Sas => InverseLink::Sas(NEUTRAL),
        LinkFunction::BetaLogistic => InverseLink::BetaLogistic(NEUTRAL),
        LinkFunction::Logit => InverseLink::Standard(StandardLink::Logit),
        LinkFunction::Probit => InverseLink::Standard(StandardLink::Probit),
        LinkFunction::CLogLog => InverseLink::Standard(StandardLink::CLogLog),
        LinkFunction::LogLog => InverseLink::Standard(StandardLink::LogLog),
        LinkFunction::Cauchit => InverseLink::Standard(StandardLink::Cauchit),
        LinkFunction::Identity => InverseLink::Standard(StandardLink::Identity),
        LinkFunction::Log => InverseLink::Standard(StandardLink::Log),
        LinkFunction::Sqrt => InverseLink::Standard(StandardLink::Sqrt),
        LinkFunction::Inverse => InverseLink::Standard(StandardLink::Inverse),
        LinkFunction::InverseSquared => InverseLink::Standard(StandardLink::InverseSquared),
    }
}

/// Fixed prior family for smoothing parameters in joint HMC refinement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RhoPrior {
    Flat,
    Normal {
        mean: f64,
        sd: f64,
    },
    /// Gamma(shape, rate) conjugate hyperprior on the precision lambda = exp(rho).
    ///
    /// The deterministic REML/LAML objective uses the MAP-in-lambda convention
    /// and is minimized, so this contributes `rate * exp(rho) - (shape - 1) * rho`
    /// up to an additive constant. Samplers over rho include the +rho Jacobian
    /// from lambda = exp(rho), so their log-density contribution is
    /// `shape * rho - rate * exp(rho)`. For a block with effective dimension n_p
    /// and centered quadratic
    /// `(beta - mu)'S_p(beta - mu)`, the conditional posterior is
    /// `Gamma(shape + n_p/2, rate + quadratic/2)` and the closed-form MAP
    /// precision is `(shape + n_p/2 - 1) / (rate + quadratic/2)`.
    /// `Gamma(1, 0)` is the explicit flat/default case and reproduces the
    /// current MacKay/Tipping fixed point.
    GammaPrecision {
        shape: f64,
        rate: f64,
    },
    /// Penalized-complexity (PC) prior on the smoothing parameter
    /// (Simpson, Rue, Riebler, Martins, Sørbye, *Statistical Science* 2017).
    ///
    /// A PC prior fixes a *base* model (here the infinitely-smooth limit, where
    /// the penalized component collapses to its null space) and puts an
    /// exponential prior on the distance away from it. For a Gaussian smooth
    /// with precision `λ = exp(ρ)` the relevant distance is the marginal
    /// standard-deviation scale `d = λ^{-1/2} = exp(-ρ/2)`, and a constant-rate
    /// penalization `p(d) = θ exp(-θ d)` induces the closed-form log-prior
    ///
    /// ```text
    /// log p(ρ) = ln(θ/2) − ρ/2 − θ exp(−ρ/2).
    /// ```
    ///
    /// The rate `θ` is calibrated by the single interpretable tail statement
    /// `P(d > upper) = tail_prob`, i.e. `θ = −ln(tail_prob) / upper`. The prior
    /// is reparameterization-invariant and shrinks toward the simpler model
    /// (an exponential wall against under-smoothing, only a gentle linear pull
    /// toward over-smoothing), which is exactly the Occam behaviour wanted for
    /// high-variance flexible components. The REML/LAML objective is minimized,
    /// so this contributes `ρ/2 + θ exp(−ρ/2)` (up to an additive constant) to
    /// the cost, with gradient `1/2 − (θ/2) exp(−ρ/2)` and (always positive)
    /// curvature `(θ/4) exp(−ρ/2)`.
    PenalizedComplexity {
        /// Upper bound `U` on the distance scale `d = exp(-ρ/2)` (the marginal
        /// SD scale of the penalized component) in the tail statement
        /// `P(d > U) = tail_prob`. Must be finite and strictly positive.
        upper: f64,
        /// Tail probability `α` in `P(d > U) = α`. Must satisfy `0 < α < 1`.
        tail_prob: f64,
    },
    /// Coordinate-specific priors for models whose smoothing parameters do
    /// not share one prior family, such as nested coefficient groups.
    Independent(Vec<RhoPrior>),
}

impl RhoPrior {
    /// Does this prior contribute **nothing** to `∂V/∂ρ_k` in the λ→∞
    /// (`ρ_k → +∞`) tail?
    ///
    /// Every rail-reasoning path in the outer certificate — the analytic λ=∞
    /// face form and the measured-tail probe alike — decides by the law
    ///
    /// ```text
    /// ĉ = −e^{ρ} ∂V/∂ρ   is CONSTANT along the tail,
    /// ```
    ///
    /// which is a statement about a REML/LAML criterion, whose λ=∞ face gives
    /// `∂V/∂ρ = O(e^{−ρ})`. It holds only when the criterion really is that
    /// one. Any ρ-prior whose own gradient survives into the tail adds a term
    /// the law does not model, `ĉ` diverges, and **there is no λ=∞ face to
    /// certify at any box width** (#2450: under `Normal { 0, 3 }` the measured
    /// `∂V/∂ρ → ρ/9` and `ĉ → −ρe^{ρ}/9`).
    ///
    /// Carrying the answer here rather than re-deriving it at each consumer is
    /// the point: the previous consumer-side test was `matches!(prior, Flat)`,
    /// which silently misclassifies the two other spellings of a flat
    /// coordinate.
    ///
    /// True exactly for the families whose ρ-gradient is identically zero on
    /// the identified upper tail:
    ///
    /// * `Flat` — the deterministic REML/LAML criterion evaluates it directly:
    ///   cost, gradient, and Hessian are identically zero for every finite `ρ`.
    /// * `GammaPrecision { shape: 1, rate: 0 }` — exactly flat under the
    ///   MAP-in-λ convention (cost, gradient and Hessian all vanish); the same
    ///   "unset" coordinate as `Flat`, spelled differently.
    ///
    /// False for every other family, each for a nameable reason: `Normal`
    /// leaves `(ρ − mean)/sd² → ∞`; `PenalizedComplexity` leaves its persistent
    /// `+1/2` Occam pull; a `GammaPrecision` with `rate > 0` leaves
    /// `rate·e^{ρ}`, which diverges faster than the law's own scale.
    ///
    /// `coordinate` indexes the ρ vector, so an `Independent` prior answers per
    /// coordinate — a face can be certifiable on one coordinate and not on
    /// another. A nested `Independent` is structurally invalid and answers
    /// `false` rather than pretending to know.
    pub(crate) fn upper_tail_gradient_vanishes(&self, coordinate: usize) -> bool {
        fn scalar_vanishes(prior: &RhoPrior) -> bool {
            match prior {
                RhoPrior::Flat => true,
                RhoPrior::GammaPrecision { shape, rate } => *shape == 1.0 && *rate == 0.0,
                RhoPrior::Normal { .. }
                | RhoPrior::PenalizedComplexity { .. }
                | RhoPrior::Independent(_) => false,
            }
        }
        match self {
            RhoPrior::Independent(priors) => priors.get(coordinate).is_some_and(scalar_vanishes),
            scalar => scalar_vanishes(scalar),
        }
    }

    /// Does the upper-tail law hold on **every** coordinate of a `ρ` of length
    /// `rho_dim`? An `Independent` prior shorter than `rho_dim` is malformed
    /// and answers `false`.
    pub fn upper_tail_gradient_vanishes_everywhere(&self, rho_dim: usize) -> bool {
        (0..rho_dim).all(|k| self.upper_tail_gradient_vanishes(k))
    }

    /// The prior's exact slope in `λ_k = e^{ρ_k}` on the zero-smoothing
    /// (`ρ_k → −∞`) tail, when that slope is a constant.
    ///
    /// The covered zero-smoothing face certificate expands the criterion as
    /// `V(λ_L) = V(0) + Σ_j c′_j λ_j + O(|λ|²)` and decides the face by the
    /// signs of the `c′_j`. A prior enters that law only if its cost is itself
    /// `rate·λ` plus a constant, i.e. `∂/∂ρ = rate·e^{ρ}` exactly:
    ///
    /// * `Flat` — contributes nothing: `Some(0)`.
    /// * `GammaPrecision { shape: 1, rate }` — cost `rate·λ`, so its slope is
    ///   exactly `rate` (and `Some(0)` for the flat spelling `rate = 0`).
    ///
    /// Every other family answers `None`, each because its ρ-gradient does not
    /// vanish as `λ → 0`: `Normal` leaves `(ρ − mean)/sd² → −∞`,
    /// `PenalizedComplexity` its exponential wall `−(θ/2)e^{−ρ/2}`, and a
    /// `GammaPrecision` with `shape ≠ 1` the constant `−(shape − 1)`. Under any
    /// of them `λ = 0` is not a face of the criterion. A malformed rate or a
    /// nested / short `Independent` also answers `None`.
    pub fn lower_tail_linear_rate(&self, coordinate: usize) -> Option<f64> {
        fn scalar_rate(prior: &RhoPrior) -> Option<f64> {
            match prior {
                RhoPrior::Flat => Some(0.0),
                RhoPrior::GammaPrecision { shape, rate }
                    if *shape == 1.0 && rate.is_finite() && *rate >= 0.0 =>
                {
                    Some(*rate)
                }
                RhoPrior::GammaPrecision { .. }
                | RhoPrior::Normal { .. }
                | RhoPrior::PenalizedComplexity { .. }
                | RhoPrior::Independent(_) => None,
            }
        }
        match self {
            RhoPrior::Independent(priors) => priors.get(coordinate).and_then(scalar_rate),
            scalar => scalar_rate(scalar),
        }
    }

    /// Did the caller leave this prior UNSET, or did they configure it?
    ///
    /// `RhoPrior::default()` is `Flat`, so "unset" and "explicitly asked for a
    /// flat coordinate" are the same value and deliberately indistinguishable —
    /// both mean *the criterion is pure REML/LAML here*, which is what any
    /// consumer of this predicate actually wants to know. What is NOT the same
    /// is a configured `Normal` / `PenalizedComplexity` / non-trivial
    /// `GammaPrecision`: that value is a modelling choice someone wrote down,
    /// and a subsystem that rewrites it is discarding an instruction (#2463).
    ///
    /// Unset has more than one spelling. `GammaPrecision { shape: 1, rate: 0 }`
    /// is "the explicit flat/default case" by this enum's own documentation —
    /// its cost, gradient and Hessian all vanish under the MAP-in-λ convention —
    /// so a `matches!(prior, Flat)` test silently misclassifies it as
    /// configured. Carrying the answer here rather than re-deriving it at each
    /// consumer is the point (#2427): the same question asked in three places
    /// must not get three answers.
    ///
    /// An `Independent` prior is unset only when EVERY coordinate is, since a
    /// single configured coordinate is still an instruction. An empty
    /// `Independent` carries no instruction and is therefore unset.
    pub fn is_unset(&self) -> bool {
        match self {
            RhoPrior::Flat => true,
            RhoPrior::GammaPrecision { shape, rate } => *shape == 1.0 && *rate == 0.0,
            RhoPrior::Normal { .. } | RhoPrior::PenalizedComplexity { .. } => false,
            RhoPrior::Independent(priors) => priors.iter().all(RhoPrior::is_unset),
        }
    }
}

/// `Flat`, because the *deterministic* criterion is REML/LAML by contract.
///
/// SPEC: "REML (or LAML) always used for fitting, never GCV" and "posterior
/// mean must always be the default (never MAP)". A `Default` that installs a
/// proper prior on `ρ` makes the shipped deterministic criterion
/// `REML + Σ_k ρ_k²/(2 sd²)` — MAP in `ρ` — which is a different estimator,
/// not a stabilised version of the same one. `gam-custom-family` has always
/// passed `Flat` explicitly at its entry point for exactly this reason; the
/// `gam-models` / CLI / Python path reached the same solver through
/// `FitOptions::default()` and inherited a prior the enum's own doc comment
/// scopes to *joint HMC refinement* (#2450).
///
/// **The sampler does not lose its prior by this.** A flat prior on `ρ` gives
/// an IMPROPER joint posterior — as `ρ → ∞` the REML criterion tends to the
/// finite λ=∞ face value, so `exp(−V)` does not decay and `∫dρ` diverges — and
/// that is precisely why joint HMC needs a proper one. The runtime already
/// separates the two: `rho_prior_distribution_correction` adds the
/// weakly-informative penalized-complexity default at the boundary for consumers
/// that need a *distribution* (such as joint-HMC refinement), while
/// the REML/LAML objective evaluates those same configured coordinates directly
/// as exact zero. One default cannot serve both questions; `Flat` is the answer
/// to "what criterion am I minimizing", and the sampler's answer is derived at
/// the sampling boundary rather than shared with fitting.
impl Default for RhoPrior {
    fn default() -> Self {
        Self::Flat
    }
}

// ---------------------------------------------------------------------------
// Unified likelihood specification
// ---------------------------------------------------------------------------
//
// `LikelihoodSpec { response: ResponseFamily, link: InverseLink }` is the
// canonical likelihood selector. `ResponseFamily` is a pure response-
// distribution selector that carries the per-family scalars
// (`Tweedie { p }`, `NegativeBinomial { theta }`, `Beta { phi }`); `InverseLink`
// is the parameterized inverse-link selector. Splitting (response, link)
// removes the drift bug that the former flat likelihood enum allowed
// when its variant disagreed with a separately-stored `InverseLink`.

/// Pure response distribution selector — no link information.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ResponseFamily {
    Gaussian,
    Binomial,
    Poisson,
    Tweedie {
        p: f64,
    },
    NegativeBinomial {
        theta: f64,
        /// `true` when `theta` was supplied by the user as a held-fixed value
        /// (`--negative-binomial-theta`, issue #983): the fit must use exactly
        /// this overdispersion — `Var(y) = μ + μ²/θ`, IRLS weight
        /// `W = μθ/(θ+μ)`, coefficients/covariance/SEs all reflect it — and
        /// the inner solver must never overwrite it. `false` means `theta` is
        /// the running seed/estimate refined from the data each inner solve
        /// (the #802 default). Carried on the family variant — the canonical
        /// `theta` store — so the estimated-vs-fixed contract can never desync
        /// from the value itself; `default_scale_metadata` derives the
        /// matching scale variant.
        theta_fixed: bool,
    },
    Beta {
        phi: f64,
    },
    Gamma,
    /// Inverse-Gaussian (Wald) response, `y > 0`, variance function
    /// `V(μ) = μ³` and exponential-dispersion `φ` (`Var(y) = φ·μ³`). The
    /// dispersion is stored as `φ` itself (never `√φ`) in the scale metadata,
    /// estimated jointly with the mean by default.
    InverseGaussian,
    RoystonParmar,
    /// Scaled Student-t response on the identity link:
    /// `y = η + σ·T_ν`, density
    /// `Γ((ν+1)/2) / (Γ(ν/2)·√(νπ)·σ) · (1 + r²/(νσ²))^{-(ν+1)/2}`, `r = y − η`.
    /// The scale `σ` and the degrees of freedom `ν` are hyperparameters of the
    /// marginal likelihood, estimated jointly with the smoothing parameters by
    /// LAML; the values carried here are the current point on that search (the
    /// seed at construction, the estimate on a fitted model).
    StudentT {
        sigma: f64,
        nu: f64,
    },
}

impl ResponseFamily {
    /// One value of every variant, for walking the legality table by family.
    /// [`LikelihoodSpec::is_legal_cell`] matches on the variant alone, so the
    /// parameters carried here (Tweedie `p`, NB `theta`, Beta `phi`, Student-t
    /// `sigma` and `nu`) are any valid value and are never read.
    pub const LEGALITY_PROBES: [ResponseFamily; 10] = [
        Self::Gaussian,
        Self::Binomial,
        Self::Poisson,
        Self::Tweedie { p: 1.5 },
        Self::NegativeBinomial {
            theta: 1.0,
            theta_fixed: false,
        },
        Self::Beta { phi: 1.0 },
        Self::Gamma,
        Self::InverseGaussian,
        Self::RoystonParmar,
        Self::StudentT {
            sigma: 1.0,
            nu: 4.0,
        },
    ];

    #[inline]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::Binomial => "binomial",
            Self::Poisson => "poisson",
            Self::Tweedie { .. } => "tweedie",
            Self::NegativeBinomial { .. } => "negative-binomial",
            Self::Beta { .. } => "beta",
            Self::Gamma => "gamma",
            Self::InverseGaussian => "inverse-gaussian",
            Self::RoystonParmar => "royston-parmar",
            Self::StudentT { .. } => "student-t",
        }
    }

    /// Closed-interval bounds for the mean (response-scale) of this family.
    ///
    /// Used by predict-side CI clamps that keep transformed interval endpoints
    /// within the support of the response. The clamp bounds reported endpoints
    /// only (no logit is taken of a clamped value), so every probability-valued
    /// family, Beta included, uses the closed `[0, 1]` its mean reaches as a
    /// limit. Unbounded (continuous-real or non-negative-real) families return
    /// `None` — the caller should not clamp.
    #[inline]
    pub fn mean_clamp_bounds(&self) -> Option<(f64, f64)> {
        match self {
            Self::Binomial | Self::RoystonParmar | Self::Beta { .. } => Some((0.0, 1.0)),
            Self::Gaussian
            | Self::StudentT { .. }
            | Self::Poisson
            | Self::Tweedie { .. }
            | Self::NegativeBinomial { .. }
            | Self::Gamma
            | Self::InverseGaussian => None,
        }
    }

    /// Per-family textual description of the response-support requirement.
    /// `None` means the family is supported on the entire real line at the
    /// validation layer (Gaussian) or has its support enforced by a downstream
    /// pathway (RoystonParmar via the survival pipeline).
    ///
    /// `Binomial` accepts Bernoulli observations and grouped-binomial
    /// proportions. With prior/trial weights folded into the row weight, the
    /// per-unit log-likelihood is `ℓ(η) = y·η − log(1 + exp(η))`, which is
    /// bounded exactly for `0 ≤ y ≤ 1`; outside that interval one tail is
    /// unbounded and the binomial deviance leaves its domain. Strict `{0, 1}`
    /// binarity remains an auto-inference policy, not the support of an
    /// explicitly requested binomial model.
    ///
    /// `Poisson` and `NegativeBinomial` are count distributions: their support
    /// is the non-negative integers, and a non-integer `y` is refused rather
    /// than evaluated through the `ln_gamma` continuation of the log-mass
    /// (see [`is_count_value`]). `Tweedie` (1 < p < 2) is the family whose
    /// support is the non-negative reals, so it is what the refusal points at.
    #[inline]
    pub(crate) fn response_support_requirement(&self) -> Option<&'static str> {
        match self {
            Self::Gamma | Self::InverseGaussian => {
                Some("strictly positive response values (y > 0)")
            }
            Self::Poisson => Some(POISSON_RESPONSE_SUPPORT_REQUIREMENT),
            Self::NegativeBinomial { .. } => Some(COUNT_RESPONSE_SUPPORT_REQUIREMENT),
            Self::Tweedie { .. } => Some("non-negative response values (y ≥ 0)"),
            Self::Beta { .. } => Some(
                "response values strictly in the open interval (0, 1) \
                 (a binary {0, 1} response is a Binomial GLM, not Beta; route it through the Binomial family instead)",
            ),
            Self::Binomial => Some("response values in the closed interval [0, 1]"),
            Self::Gaussian | Self::StudentT { .. } | Self::RoystonParmar => None,
        }
    }

    /// Predicate that returns `true` iff `yi` lies in this family's response
    /// support. Only meaningful for families with a non-trivial domain
    /// constraint at the validation layer; `validate_response_support` calls
    /// this only after `response_support_requirement` returns `Some`, so the
    /// "unconstrained" families (Gaussian / RoystonParmar) never hit this code
    /// path.
    ///
    /// `Binomial` accepts Bernoulli outcomes and grouped-binomial proportions:
    /// `y` must be finite and lie in the closed unit interval. The stricter
    /// `{0, 1}` predicate is used only where the code is specifically asking
    /// whether a numeric response is binary (auto-inference and all-boundary
    /// degeneracy checks).
    #[inline]
    fn response_support_contains(&self, yi: f64) -> bool {
        match self {
            Self::Gamma | Self::InverseGaussian => yi.is_finite() && yi > 0.0,
            Self::Poisson => is_poisson_response(yi),
            Self::NegativeBinomial { .. } => is_count_value(yi),
            Self::Tweedie { .. } => yi.is_finite() && yi >= 0.0,
            Self::Beta { .. } => yi.is_finite() && yi > 0.0 && yi < 1.0,
            Self::Binomial => yi.is_finite() && (0.0..=1.0).contains(&yi),
            Self::Gaussian | Self::StudentT { .. } | Self::RoystonParmar => true,
        }
    }

    /// Human-readable family label used in domain-violation error messages
    /// (capitalised to match user-facing prose, distinct from `name()` which
    /// returns the lowercase canonical identifier).
    #[inline]
    fn response_support_label(&self) -> &'static str {
        match self {
            Self::Gaussian => "Gaussian",
            Self::Binomial => "Binomial",
            Self::Poisson => "Poisson",
            Self::Tweedie { .. } => "Tweedie",
            Self::NegativeBinomial { .. } => "Negative-Binomial",
            Self::Beta { .. } => "Beta",
            Self::Gamma => "Gamma",
            Self::InverseGaussian => "Inverse-Gaussian",
            Self::RoystonParmar => "Royston-Parmar",
            Self::StudentT { .. } => "Student-t",
        }
    }

    /// Validate that every element of `y` lies in this family's response
    /// support. The check is the upfront, fit-blocking enforcement of the
    /// family's distributional support — e.g. Gamma rejects `y ≤ 0` because
    /// the log-likelihood contains `log(y)`, Poisson rejects `y < 0` because
    /// the log-mass contains `log(y!)`.
    ///
    /// Returns `Ok(())` for families whose support is the entire real line at
    /// this layer (Gaussian) or whose support is enforced by a downstream
    /// pathway (RoystonParmar via the survival pipeline). `Binomial` is
    /// enforced here: `0 ≤ y ≤ 1` keeps the Bernoulli / grouped-binomial
    /// log-likelihood bounded.
    ///
    /// Only rows with a positive prior weight are judged. A zero weight is
    /// this workspace's excluded-row convention (the count certification, the
    /// deviance and the dispersion estimators all skip such rows), so an
    /// excluded row's response never enters the likelihood and cannot make the
    /// model ill-posed. `weights` must be the caller-validated prior weights
    /// (finite, non-negative) of the same length as `y`; an unweighted fit
    /// passes ones.
    ///
    /// Up to `ResponseSupportViolation::MAX_REPORTED` offending row indices
    /// are returned in the violation so the message stays bounded on large
    /// datasets while still identifying offending rows.
    pub fn validate_response_support(
        &self,
        y: ArrayView1<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<(), ResponseSupportViolation> {
        assert_eq!(
            y.len(),
            weights.len(),
            "response and prior-weight vectors must have one entry per row"
        );
        let requirement = match self.response_support_requirement() {
            Some(r) => r,
            None => return Ok(()),
        };
        let mut offending: Vec<(usize, f64)> = Vec::new();
        let mut total_violations: usize = 0;
        for (i, (&yi, &wi)) in y.iter().zip(weights.iter()).enumerate() {
            if wi > 0.0 && !self.response_support_contains(yi) {
                total_violations += 1;
                if offending.len() < ResponseSupportViolation::MAX_REPORTED {
                    offending.push((i, yi));
                }
            }
        }
        if total_violations == 0 {
            Ok(())
        } else {
            Err(ResponseSupportViolation {
                family_label: self.response_support_label(),
                requirement,
                offending,
                total_violations,
            })
        }
    }

    /// Detect a *degenerate* response: one whose value distribution makes the
    /// family's REML log-likelihood non-finite even though every individual
    /// `y_i` lies inside the family's distributional support.
    ///
    /// Symmetric counterpart to [`Self::validate_response_support`]: support
    /// rejects out-of-domain *values* (e.g. a negative Poisson count); this
    /// rejects *distributions* that send the saturated MLE to a boundary at
    /// which the score diverges. Each family answers the question for itself
    /// — adding a new family does not require touching workflow.rs. As for
    /// support, only positive-weight rows are judged: a response that is
    /// all-ones among the rows that enter the likelihood is degenerate however
    /// many zero-weight rows carry a 0.
    ///
    /// Concretely:
    /// * `Binomial` — refuses an all-zero or all-one response: the saturated
    ///   logit is ±∞ and the REML score is +∞ (issue #331).
    /// * `Poisson` / `NegativeBinomial` — refuse an all-zero response: the
    ///   count-rate optimum is at η = −∞, so no finite mode or posterior
    ///   moments exist (#2255).
    ///
    /// `Gaussian` has no degeneracy rule. Its REML criterion is equivariant
    /// under `y → c·y`: the profiled scale becomes `c²·σ²` and the criterion
    /// shifts by the constant `n·log|c|`, so the smoothing parameters and the
    /// fitted surface (times `c`) are unchanged. A response's absolute spread
    /// therefore says nothing about whether its fit is well posed, and any
    /// absolute floor on it refuses valid data measured in small units (#332
    /// refused `N(0, 1e-13)` noise that fits exactly like `N(0, 1)`). The one
    /// Gaussian limit with no finite scale, an exactly constant response, is
    /// the deterministic zero-dispersion fit (#1856, #2254).
    pub fn validate_response_degeneracy(
        &self,
        y: ArrayView1<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<(), ResponseDegeneracy> {
        assert_eq!(
            y.len(),
            weights.len(),
            "response and prior-weight vectors must have one entry per row"
        );
        let mut included = y
            .iter()
            .zip(weights.iter())
            .filter(|&(_, &wi)| wi > 0.0)
            .map(|(&yi, _)| yi)
            .peekable();
        if included.peek().is_none() {
            return Ok(());
        }
        let kind = match self {
            Self::Binomial => {
                let (mut any_nonzero, mut any_nonone) = (false, false);
                for yi in included {
                    any_nonzero |= yi != 0.0;
                    any_nonone |= yi != 1.0;
                }
                if !any_nonzero {
                    ResponseDegeneracyKind::BinomialAllZeros
                } else if !any_nonone {
                    ResponseDegeneracyKind::BinomialAllOnes
                } else {
                    return Ok(());
                }
            }
            Self::Poisson | Self::NegativeBinomial { .. } => {
                if !included.all(|yi| yi == 0.0) {
                    return Ok(());
                }
                if matches!(self, Self::Poisson) {
                    ResponseDegeneracyKind::PoissonAllZeros
                } else {
                    ResponseDegeneracyKind::NegativeBinomialAllZeros
                }
            }
            Self::Gaussian
            | Self::Tweedie { .. }
            | Self::Beta { .. }
            | Self::Gamma
            | Self::InverseGaussian
            | Self::RoystonParmar
            | Self::StudentT { .. } => return Ok(()),
        };
        Err(ResponseDegeneracy {
            family_label: self.response_support_label(),
            kind,
        })
    }

    /// Auto-infer a likelihood family when the user did not specify one.
    ///
    /// Policy:
    ///   * A string-valued (`Categorical`) response column with exactly two
    ///     levels (e.g. `"yes"`/`"no"`) is a binary outcome and maps to
    ///     `Binomial`. The fit orchestration layer codes its levels to `0`/`1`
    ///     in canonical sorted level order before the fit, so the second
    ///     level in sorted order is the event.
    ///   * Any other string-valued response column is refused: its level
    ///     indices (`0.0, 1.0, 2.0, ...`) are labels, not counts or magnitudes,
    ///     and reading them as either would produce a model the user never
    ///     asked for.
    ///   * A strictly-binary numeric response (`Binary` kind, or `Numeric`
    ///     with only `{0, 1}` values) maps to `Binomial`.
    ///   * A non-negative integer-valued count response (every value finite,
    ///     `>= 0`, and exactly integer-valued) that reaches
    ///     beyond the binary `{0, 1}` window (i.e. carries at least one value
    ///     `>= 2`) maps to `Poisson` (log link). This is the "magic-by-default"
    ///     count detection: mgcv/statsmodels users expect `0,1,2,3,...` to fit a
    ///     Poisson GLM, not an identity-link Gaussian.
    ///   * Anything else (any fractional or negative value) maps to `Gaussian`.
    ///
    /// The fallback to `is_binary_response` inside the `Numeric` arm is what
    /// historically lived directly inside `resolve_family`; centralising the
    /// policy here means every entry point (formula API, CLI, future bindings)
    /// gets the same default-inference behaviour.
    pub fn infer_from_response(
        y: ArrayView1<'_, f64>,
        y_kind: ResponseColumnKind,
    ) -> Result<Self, ResponseInferenceRefusal> {
        match y_kind {
            ResponseColumnKind::Categorical { levels } if levels.len() == 2 => Ok(Self::Binomial),
            ResponseColumnKind::Categorical { levels } => Err(ResponseInferenceRefusal {
                reason: ResponseInferenceRefusalReason::NonNumericResponse,
                levels,
            }),
            ResponseColumnKind::Binary => Ok(Self::Binomial),
            ResponseColumnKind::Numeric => {
                let binary = !y.is_empty() && y.iter().all(|&v| v == 0.0 || v == 1.0);
                if binary {
                    return Ok(Self::Binomial);
                }
                // Count signature: every value finite, non-negative, and exactly
                // an integer, with at least one value `>= 2` so it is not the
                // (already-handled) binary case and not a degenerate all-zero
                // column. A single fractional or negative value disqualifies the
                // whole response, keeping continuous and signed data on the
                // conservative Gaussian default. A decimal integer below 2^53
                // parses to itself exactly, so a value a rounding away from an
                // integer did not come from an integer column.
                let count = !y.is_empty()
                    && y.iter().all(|&v| is_count_value(v))
                    && y.iter().any(|&v| v >= 2.0);
                if count {
                    Ok(Self::Poisson)
                } else {
                    Ok(Self::Gaussian)
                }
            }
        }
    }
}

/// Domain-violation detail produced by [`ResponseFamily::validate_response_support`].
///
/// Owns its own `Display` impl so call sites in the workflow, the CLI, and the
/// external-design GLM path produce identical user-facing prose. The
/// `total_violations` counter is kept distinct from `offending.len()` so the
/// message can honestly say `(N total)` even when only the first
/// `MAX_REPORTED` indices are surfaced.
#[derive(Debug, Clone)]
pub struct ResponseSupportViolation {
    pub family_label: &'static str,
    pub requirement: &'static str,
    pub offending: Vec<(usize, f64)>,
    pub total_violations: usize,
}

impl ResponseSupportViolation {
    /// Maximum number of offending row indices reported in the error message.
    /// Keeps the message bounded on large-scale data while still pointing
    /// the user at concrete bad rows to inspect.
    pub(crate) const MAX_REPORTED: usize = 5;

    /// The violation as the problem clause of a data error on the response
    /// column: `column '<name>' <problem>`. Rows are reported 1-based, like
    /// every other fit-boundary data error.
    pub fn problem(&self) -> String {
        let (first_row, first_value) = self.offending[0];
        let more = if self.total_violations > 1 {
            let rows = self
                .offending
                .iter()
                .map(|(i, _)| (i + 1).to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let prefix = if self.total_violations > self.offending.len() {
                "first "
            } else {
                ""
            };
            format!(
                " ({} offending rows; {prefix}rows {rows})",
                self.total_violations
            )
        } else {
            String::new()
        };
        format!(
            "is outside the {family} family's support, which requires {req}; \
             first offending row {row} has value {first_value}{more}",
            family = self.family_label,
            req = self.requirement,
            row = first_row + 1,
        )
    }

    /// Format the violation against a specific response column name. The
    /// column name is supplied by the caller because [`ResponseFamily`] does
    /// not know which column the user pointed at.
    pub fn message_for(&self, response_name: &str) -> String {
        format!("column '{response_name}' {}", self.problem())
    }
}

impl std::fmt::Display for ResponseSupportViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message_for("y"))
    }
}

impl std::error::Error for ResponseSupportViolation {}

/// Classifier for a [`ResponseDegeneracy`]. Each variant carries the family-
/// specific evidence the caller needs to format a useful message without
/// having to re-derive the diagnostic.
#[derive(Debug, Clone)]
pub enum ResponseDegeneracyKind {
    /// Bernoulli / Binomial response with every observed value equal to 0.
    BinomialAllZeros,
    /// Bernoulli / Binomial response with every observed value equal to 1.
    BinomialAllOnes,
    /// Poisson response with no positive counts. The log-rate likelihood has
    /// its supremum at η = −∞, not at a finite fitted mode.
    PoissonAllZeros,
    /// Negative-Binomial response with no positive counts. As for Poisson, the
    /// log-rate likelihood has no finite optimum or finite posterior moments.
    NegativeBinomialAllZeros,
}

/// Degenerate-response detail produced by
/// [`ResponseFamily::validate_response_degeneracy`].
///
/// Mirrors [`ResponseSupportViolation`]: it owns its own `Display` and
/// `message_for(column_name)` so call sites in the workflow, the CLI, and
/// any future binding produce identical user-facing prose without coupling
/// each one to the family-internal classifier.
#[derive(Debug, Clone)]
pub struct ResponseDegeneracy {
    pub family_label: &'static str,
    pub kind: ResponseDegeneracyKind,
}

impl ResponseDegeneracy {
    /// The degeneracy as the problem clause of a data error on the response
    /// column: `column '<name>' <problem>`.
    pub fn problem(&self) -> String {
        let family = self.family_label;
        match self.kind {
            ResponseDegeneracyKind::BinomialAllZeros => format!(
                "is degenerate for the {family} family: all values are 0 (no events). \
                 The maximum-likelihood logit is −∞ at this boundary, so the REML score \
                 is not finite. Fix: ensure the response contains at least one 0 and \
                 at least one 1 (e.g. drop the offending subgroup, or refit on a pooled \
                 sample that includes both classes). Rows with zero weight are excluded."
            ),
            ResponseDegeneracyKind::BinomialAllOnes => format!(
                "is degenerate for the {family} family: all values are 1 (no non-events). \
                 The maximum-likelihood logit is +∞ at this boundary, so the REML score \
                 is not finite. Fix: ensure the response contains at least one 0 and \
                 at least one 1 (e.g. drop the offending subgroup, or refit on a pooled \
                 sample that includes both classes). Rows with zero weight are excluded."
            ),
            ResponseDegeneracyKind::PoissonAllZeros
            | ResponseDegeneracyKind::NegativeBinomialAllZeros => format!(
                "is degenerate for the {family} family: all counts are 0. \
                 The log-rate likelihood is maximized only as η → −∞, so there is no \
                 finite fitted mode or finite posterior mean/variance to report. Fix: \
                 ensure the response contains at least one positive count (for example, \
                 drop the empty subgroup or pool it with observations containing events). \
                 Rows with zero weight are excluded."
            ),
        }
    }

    /// Format the degeneracy against a specific response column name. The
    /// column name is supplied by the caller because [`ResponseFamily`] does
    /// not know which column the user pointed at.
    pub fn message_for(&self, response_name: &str) -> String {
        format!("column '{response_name}' {}", self.problem())
    }
}

impl std::fmt::Display for ResponseDegeneracy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message_for("y"))
    }
}

impl std::error::Error for ResponseDegeneracy {}

/// Caller-supplied description of the response column's *source* kind.
///
/// `Categorical { levels }` flags a column that arrived as non-numeric strings
/// (the ingest layer encoded its levels to `0.0, 1.0, ...` indices) — the
/// `levels` list is preserved so a two-level column can be coded as a binary
/// outcome and any other level count's auto-inference refusal can echo them
/// back to the user verbatim. `Binary` is the ingest-layer signal that a
/// numeric column already contains only `{0, 1}` (used to short-circuit the
/// scan inside [`ResponseFamily::infer_from_response`]). `Numeric` is the
/// generic continuous case.
#[derive(Debug, Clone)]
pub enum ResponseColumnKind {
    Numeric,
    Binary,
    Categorical { levels: Vec<String> },
}

/// Reason [`ResponseFamily::infer_from_response`] refused to pick a default
/// family. Kept as an enum so future policy extensions (e.g. "refuse on
/// constant response" — currently a separate CLI-side check) can be added
/// without breaking the call site's match arms.
#[derive(Debug, Clone)]
pub enum ResponseInferenceRefusalReason {
    NonNumericResponse,
}

/// Auto-inference refusal carrying the levels seen in the source column so
/// the workflow error can echo them in its message.
#[derive(Debug, Clone)]
pub struct ResponseInferenceRefusal {
    pub reason: ResponseInferenceRefusalReason,
    pub levels: Vec<String>,
}

impl ResponseInferenceRefusal {
    /// Format the refusal against a specific response column name.
    pub fn message_for(&self, response_name: &str) -> String {
        match self.reason {
            ResponseInferenceRefusalReason::NonNumericResponse => {
                let n = self.levels.len().min(5);
                let head = self
                    .levels
                    .iter()
                    .take(n)
                    .map(|s| format!("'{s}'"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let preview = if self.levels.len() > n {
                    format!("[{head}, ...]")
                } else {
                    format!("[{head}]")
                };
                format!(
                    "response column '{name}' holds {count} distinct non-numeric label(s) \
                     {preview}; a family is inferred only for a two-level label column \
                     (binomial). Name the family explicitly (family='multinomial' for a \
                     categorical outcome), or encode '{name}' numerically first.",
                    name = response_name,
                    count = self.levels.len(),
                    preview = preview,
                )
            }
        }
    }
}

impl std::fmt::Display for ResponseInferenceRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message_for("y"))
    }
}

impl std::error::Error for ResponseInferenceRefusal {}

/// Unified likelihood specification: response distribution + parameterized link.
///
/// `ResponseFamily` carries the per-family scalars (Tweedie p, NegBin theta,
/// Beta phi); `InverseLink` carries the parameterized link state. Together
/// they replace the former flat likelihood enum.
///
/// Only the legal `(response, link)` cells enumerated by [`LikelihoodSpec::kind`]
/// are representable through the public surface: [`LikelihoodSpec::try_new`]
/// validates the legal matrix on construction, and deserialization routes
/// through `LikelihoodSpecWire` (`#[serde(try_from / into)]`) so saved bytes
/// cannot resurrect an illegal cell. The on-wire shape is byte-identical to the
/// historical `{ response, link }` struct, so legal saved models load unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "LikelihoodSpecWire", into = "LikelihoodSpecWire")]
pub struct LikelihoodSpec {
    pub response: ResponseFamily,
    pub link: InverseLink,
}

/// Transparent serde shadow of [`LikelihoodSpec`] with the identical wire shape
/// (`response`, `link`). All (de)serialization of `LikelihoodSpec` routes
/// through this type so the legal-matrix check in
/// [`TryFrom<LikelihoodSpecWire>`] runs on every load, closing the
/// saved-bytes hole: an illegal `(response, link)` cell deserializes into a
/// serde error instead of a silently-masked spec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LikelihoodSpecWire {
    pub response: ResponseFamily,
    pub link: InverseLink,
}

impl From<LikelihoodSpec> for LikelihoodSpecWire {
    #[inline]
    fn from(spec: LikelihoodSpec) -> Self {
        Self {
            response: spec.response,
            link: spec.link,
        }
    }
}

impl TryFrom<LikelihoodSpecWire> for LikelihoodSpec {
    type Error = IllegalLikelihoodCell;

    #[inline]
    fn try_from(wire: LikelihoodSpecWire) -> Result<Self, Self::Error> {
        Self::try_new(wire.response, wire.link)
    }
}

/// Error returned when an illegal `(ResponseFamily, InverseLink)` cell is
/// presented to [`LikelihoodSpec::try_new`] or surfaced during
/// deserialization. Only the cells enumerated by [`LikelihoodSpec::kind`] are
/// legal; every other product cell would silently mask a wrong response
/// transformation (e.g. `Poisson + Identity` predicting `μ = η`, which can go
/// negative).
#[derive(Debug, Clone, PartialEq)]
pub struct IllegalLikelihoodCell {
    pub response: &'static str,
    pub link: &'static str,
    /// The links legal for `response`, from [`LikelihoodSpec::legal_links_for`].
    pub legal_links: Vec<LinkFunction>,
    /// The modelling reason a cell is rejected, from
    /// [`LikelihoodSpec::illegal_cell_hint`].
    pub hint: Option<&'static str>,
}

impl std::fmt::Display for IllegalLikelihoodCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "illegal likelihood cell: response `{}` does not admit inverse link `{}`; \
             legal links for `{}`: {}",
            self.response,
            self.link,
            self.response,
            LinkFunction::join_names(&self.legal_links)
        )?;
        if let Some(hint) = self.hint {
            write!(f, "; {hint}")?;
        }
        Ok(())
    }
}

impl std::error::Error for IllegalLikelihoodCell {}

/// The half-line of linear predictors a likelihood cell's mean map sends into
/// the family's mean domain; see [`LikelihoodSpec::eta_feasibility`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EtaFeasibility {
    /// Every finite `η`.
    Unrestricted,
    /// `η > 0`.
    Positive,
    /// `η < 0`.
    Negative,
}

impl EtaFeasibility {
    /// Whether `η` lies in the open feasible set.
    #[inline]
    pub fn admits(self, eta: f64) -> bool {
        eta.is_finite()
            && match self {
                Self::Unrestricted => true,
                Self::Positive => eta > 0.0,
                Self::Negative => eta < 0.0,
            }
    }

    /// The open interval `(lower, upper)` of the feasible set.
    #[inline]
    pub const fn interval(self) -> (f64, f64) {
        match self {
            Self::Unrestricted => (f64::NEG_INFINITY, f64::INFINITY),
            Self::Positive => (0.0, f64::INFINITY),
            Self::Negative => (f64::NEG_INFINITY, 0.0),
        }
    }
}

/// The exponential-dispersion cells with no hand-written kernel: each is one
/// variance function composed with one inverse link and is served by the
/// generic variance × link row kernel (`gam_math::edm_row`). The canonical
/// cells (Gaussian-identity, Poisson-log, Gamma-log, the Bernoulli probability
/// links, …) keep their dedicated fast paths and are the oracles the generic
/// kernel is pinned against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GenericEdmCell {
    GaussianLog,
    GaussianSqrt,
    GaussianInverseSquared,
    PoissonIdentity,
    PoissonSqrt,
    PoissonInverse,
    PoissonInverseSquared,
    GammaIdentity,
    GammaSqrt,
    GammaInverseSquared,
    InverseGaussianIdentity,
    InverseGaussianSqrt,
    InverseGaussianInverse,
    BinomialLog,
}

impl GenericEdmCell {
    /// The generic cell `(response, link)` names, or `None` for a cell served
    /// by a dedicated kernel (or an illegal one).
    #[inline]
    pub const fn classify(response: &ResponseFamily, link: &InverseLink) -> Option<Self> {
        let InverseLink::Standard(link) = link else {
            return None;
        };
        Some(match (response, link) {
            (ResponseFamily::Gaussian, StandardLink::Log) => Self::GaussianLog,
            (ResponseFamily::Gaussian, StandardLink::Sqrt) => Self::GaussianSqrt,
            (ResponseFamily::Gaussian, StandardLink::InverseSquared) => Self::GaussianInverseSquared,
            (ResponseFamily::Poisson, StandardLink::Identity) => Self::PoissonIdentity,
            (ResponseFamily::Poisson, StandardLink::Sqrt) => Self::PoissonSqrt,
            (ResponseFamily::Poisson, StandardLink::Inverse) => Self::PoissonInverse,
            (ResponseFamily::Poisson, StandardLink::InverseSquared) => Self::PoissonInverseSquared,
            (ResponseFamily::Gamma, StandardLink::Identity) => Self::GammaIdentity,
            (ResponseFamily::Gamma, StandardLink::Sqrt) => Self::GammaSqrt,
            (ResponseFamily::Gamma, StandardLink::InverseSquared) => Self::GammaInverseSquared,
            (ResponseFamily::InverseGaussian, StandardLink::Identity) => Self::InverseGaussianIdentity,
            (ResponseFamily::InverseGaussian, StandardLink::Sqrt) => Self::InverseGaussianSqrt,
            (ResponseFamily::InverseGaussian, StandardLink::Inverse) => Self::InverseGaussianInverse,
            (ResponseFamily::Binomial, StandardLink::Log) => Self::BinomialLog,
            _ => return None,
        })
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::GaussianLog => "gaussian-log",
            Self::GaussianSqrt => "gaussian-sqrt",
            Self::GaussianInverseSquared => "gaussian-inverse-squared",
            Self::PoissonIdentity => "poisson-identity",
            Self::PoissonSqrt => "poisson-sqrt",
            Self::PoissonInverse => "poisson-inverse",
            Self::PoissonInverseSquared => "poisson-inverse-squared",
            Self::GammaIdentity => "gamma-identity",
            Self::GammaSqrt => "gamma-sqrt",
            Self::GammaInverseSquared => "gamma-inverse-squared",
            Self::InverseGaussianIdentity => "inverse-gaussian-identity",
            Self::InverseGaussianSqrt => "inverse-gaussian-sqrt",
            Self::InverseGaussianInverse => "inverse-gaussian-inverse",
            Self::BinomialLog => "binomial-log",
        }
    }

    #[inline]
    pub const fn pretty_name(self) -> &'static str {
        match self {
            Self::GaussianLog => "Gaussian Log",
            Self::GaussianSqrt => "Gaussian Sqrt",
            Self::GaussianInverseSquared => "Gaussian Inverse-Squared",
            Self::PoissonIdentity => "Poisson Identity",
            Self::PoissonSqrt => "Poisson Sqrt",
            Self::PoissonInverse => "Poisson Inverse",
            Self::PoissonInverseSquared => "Poisson Inverse-Squared",
            Self::GammaIdentity => "Gamma Identity",
            Self::GammaSqrt => "Gamma Sqrt",
            Self::GammaInverseSquared => "Gamma Inverse-Squared",
            Self::InverseGaussianIdentity => "Inverse-Gaussian Identity",
            Self::InverseGaussianSqrt => "Inverse-Gaussian Sqrt",
            Self::InverseGaussianInverse => "Inverse-Gaussian Inverse",
            Self::BinomialLog => "Binomial Log",
        }
    }

    /// The cell's inverse link.
    #[inline]
    pub const fn link(self) -> StandardLink {
        match self {
            Self::GaussianLog => StandardLink::Log,
            Self::GaussianSqrt => StandardLink::Sqrt,
            Self::GaussianInverseSquared => StandardLink::InverseSquared,
            Self::PoissonIdentity => StandardLink::Identity,
            Self::PoissonSqrt => StandardLink::Sqrt,
            Self::PoissonInverse => StandardLink::Inverse,
            Self::PoissonInverseSquared => StandardLink::InverseSquared,
            Self::GammaIdentity => StandardLink::Identity,
            Self::GammaSqrt => StandardLink::Sqrt,
            Self::GammaInverseSquared => StandardLink::InverseSquared,
            Self::InverseGaussianIdentity => StandardLink::Identity,
            Self::InverseGaussianSqrt => StandardLink::Sqrt,
            Self::InverseGaussianInverse => StandardLink::Inverse,
            Self::BinomialLog => StandardLink::Log,
        }
    }
}

/// Legal-only enumeration of the `(ResponseFamily, InverseLink)` cells the
/// engine recognises. `LikelihoodSpec` is the product type with ~40 nominal
/// cells (8 response variants × 5 inverse-link variants), but only the cells
/// listed here are honoured by the family math; the rest are silently masked
/// by fallback arms. `FamilySpecKind` is the canonical projection used by
/// naming, predicates, and dispatch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FamilySpecKind {
    GaussianIdentity,
    GaussianInverse,
    PoissonLog,
    GammaLog,
    GammaInverse,
    InverseGaussianInverseSquared,
    InverseGaussianLog,
    TweedieLog { p: f64 },
    NegativeBinomialLog { theta: f64 },
    BetaLogit { phi: f64 },
    StudentTIdentity { sigma: f64, nu: f64 },
    RoystonParmar,
    BinomialLogit,
    BinomialProbit,
    BinomialCLogLog,
    BinomialLogLog,
    BinomialCauchit,
    BinomialLatentCLogLog(LatentCLogLogState),
    BinomialSas(SasLinkState),
    BinomialBetaLogistic(SasLinkState),
    BinomialMixture(MixtureLinkState),
    /// A cell served by the generic variance × link kernel.
    GenericEdm(GenericEdmCell),
}

impl FamilySpecKind {
    /// Short identifier matching the legacy `LikelihoodSpec::name()` strings.
    #[inline]
    pub(crate) const fn name(&self) -> &'static str {
        match self {
            Self::GaussianIdentity => "gaussian",
            Self::GaussianInverse => "gaussian-inverse",
            Self::PoissonLog => "poisson-log",
            Self::TweedieLog { .. } => "tweedie-log",
            Self::NegativeBinomialLog { .. } => "negative-binomial-log",
            Self::BetaLogit { .. } => "beta-regression-logit",
            Self::StudentTIdentity { .. } => "student-t",
            Self::GammaLog => "gamma-log",
            Self::GammaInverse => "gamma-inverse",
            Self::InverseGaussianInverseSquared => "inverse-gaussian-inverse-squared",
            Self::InverseGaussianLog => "inverse-gaussian-log",
            Self::RoystonParmar => "royston-parmar",
            Self::BinomialLogit => "binomial-logit",
            Self::BinomialProbit => "binomial-probit",
            Self::BinomialCLogLog => "binomial-cloglog",
            Self::BinomialLogLog => "binomial-loglog",
            Self::BinomialCauchit => "binomial-cauchit",
            Self::BinomialLatentCLogLog(_) => "latent-cloglog-binomial",
            Self::BinomialSas(_) => "binomial-sas",
            Self::BinomialBetaLogistic(_) => "binomial-beta-logistic",
            Self::BinomialMixture(_) => "binomial-blended-inverse-link",
            Self::GenericEdm(cell) => cell.name(),
        }
    }

    /// Human-readable label matching the legacy `LikelihoodSpec::pretty_name()` strings.
    #[inline]
    pub(crate) const fn pretty_name(&self) -> &'static str {
        match self {
            Self::GaussianIdentity => "Gaussian Identity",
            Self::GaussianInverse => "Gaussian Inverse",
            Self::PoissonLog => "Poisson Log",
            Self::TweedieLog { .. } => "Tweedie Log",
            Self::NegativeBinomialLog { .. } => "Negative-Binomial Log",
            Self::BetaLogit { .. } => "Beta Regression Logit",
            Self::StudentTIdentity { .. } => "Student-t Identity",
            Self::GammaLog => "Gamma Log",
            Self::GammaInverse => "Gamma Inverse",
            Self::InverseGaussianInverseSquared => "Inverse-Gaussian Inverse-Squared",
            Self::InverseGaussianLog => "Inverse-Gaussian Log",
            Self::RoystonParmar => "Royston Parmar",
            Self::BinomialLogit => "Binomial Logit",
            Self::BinomialProbit => "Binomial Probit",
            Self::BinomialCLogLog => "Binomial CLogLog",
            Self::BinomialLogLog => "Binomial LogLog",
            Self::BinomialCauchit => "Binomial Cauchit",
            Self::BinomialLatentCLogLog(_) => "Latent CLogLog Binomial",
            Self::BinomialSas(_) => "Binomial SAS",
            Self::BinomialBetaLogistic(_) => "Binomial Beta-Logistic",
            Self::BinomialMixture(_) => "Binomial Blended Inverse-Link",
            Self::GenericEdm(cell) => cell.pretty_name(),
        }
    }

    #[inline]
    pub(crate) const fn is_binomial(&self) -> bool {
        matches!(
            self,
            Self::BinomialLogit
                | Self::BinomialProbit
                | Self::BinomialCLogLog
                | Self::BinomialLogLog
                | Self::BinomialCauchit
                | Self::BinomialLatentCLogLog(_)
                | Self::BinomialSas(_)
                | Self::BinomialBetaLogistic(_)
                | Self::BinomialMixture(_)
                | Self::GenericEdm(GenericEdmCell::BinomialLog)
        )
    }

    #[inline]
    pub(crate) const fn is_gaussian_identity(&self) -> bool {
        matches!(self, Self::GaussianIdentity)
    }

    #[inline]
    pub(crate) const fn is_royston_parmar(&self) -> bool {
        matches!(self, Self::RoystonParmar)
    }

    #[inline]
    pub(crate) const fn is_latent_cloglog(&self) -> bool {
        matches!(self, Self::BinomialLatentCLogLog(_))
    }

    #[inline]
    pub(crate) const fn is_binomial_mixture(&self) -> bool {
        matches!(self, Self::BinomialMixture(_))
    }

    #[inline]
    pub(crate) const fn is_binomial_sas(&self) -> bool {
        matches!(self, Self::BinomialSas(_))
    }

    #[inline]
    pub(crate) const fn is_binomial_beta_logistic(&self) -> bool {
        matches!(self, Self::BinomialBetaLogistic(_))
    }
}

impl LikelihoodSpec {
    /// Whether `E[g⁻¹(η)]` over the coefficients' posterior differs from `g⁻¹(E[η])`, so that a
    /// posterior-mean prediction reads their covariance. An identity link is linear, except in a
    /// Royston-Parmar model, whose response is a survival probability.
    pub fn has_curved_mean(&self) -> bool {
        self.link_function() != LinkFunction::Identity
            || self.response == ResponseFamily::RoystonParmar
    }

    /// Unchecked constructor: assembles a `(response, link)` cell *without*
    /// validating the legal matrix. Reserved for the in-crate named const
    /// constructors below (`gaussian_identity`, `poisson_log`, `gamma_log`,
    /// the `binomial_*` family, …), every one of which builds a cell that is
    /// legal by construction. The public, fallible entry point for an arbitrary
    /// `(response, link)` pair is [`LikelihoodSpec::try_new`]; the serde path
    /// also validates via `LikelihoodSpecWire`. Do not expose illegal cells
    /// through this method.
    #[inline]
    pub const fn new(response: ResponseFamily, link: InverseLink) -> Self {
        Self { response, link }
    }

    /// Returns `true` when the `(response, link)` pair is one of the legal cells
    /// the family math honours — exactly the cells enumerated by
    /// [`LikelihoodSpec::kind`] before any masking. This is the single legality
    /// table: [`LikelihoodSpec::legal_links_for`] (and therefore every "legal
    /// links for this family" error message) is generated from it.
    ///
    /// Legality is support-based. For the four exponential-dispersion
    /// families with a free mean scale (Gaussian, Poisson, Gamma,
    /// inverse Gaussian) every link of the power/log ladder — identity, log,
    /// sqrt, `1/μ`, `1/μ²` — is legal, and a link whose range exceeds the
    /// family's mean domain (identity for a positive mean, the reciprocal and
    /// square-root links' `η > 0` branch) carries the feasibility set
    /// [`LikelihoodSpec::eta_feasibility`], which the inner solver enforces by
    /// recoverable step rejection. The Bernoulli mean admits every
    /// probability link and the log link (relative-risk regression, feasible
    /// on `η < 0`). A linear-probability model (`binomial + identity`) is
    /// rejected: its mean map leaves `(0, 1)` on a half-space of every design,
    /// and a constant-variance probability model is a Gaussian model and is
    /// spelled as one.
    #[inline]
    pub fn is_legal_cell(response: &ResponseFamily, link: &InverseLink) -> bool {
        match response {
            // Pure-identity families.
            ResponseFamily::StudentT { .. } | ResponseFamily::RoystonParmar => {
                matches!(link, InverseLink::Standard(StandardLink::Identity))
            }
            // The power/log link ladder over the free-scale EDM families.
            ResponseFamily::Gaussian
            | ResponseFamily::Poisson
            | ResponseFamily::Gamma
            | ResponseFamily::InverseGaussian => matches!(
                link,
                InverseLink::Standard(
                    StandardLink::Identity
                        | StandardLink::Log
                        | StandardLink::Sqrt
                        | StandardLink::Inverse
                        | StandardLink::InverseSquared
                )
            ),
            // Log-link families whose extra shape parameter has no
            // non-log kernel.
            ResponseFamily::Tweedie { .. } | ResponseFamily::NegativeBinomial { .. } => {
                matches!(link, InverseLink::Standard(StandardLink::Log))
            }
            // Logit-link family.
            ResponseFamily::Beta { .. } => {
                matches!(link, InverseLink::Standard(StandardLink::Logit))
            }
            // Binomial admits every probability link and the relative-risk
            // log link.
            ResponseFamily::Binomial => match link {
                InverseLink::Standard(
                    StandardLink::Logit
                    | StandardLink::Probit
                    | StandardLink::CLogLog
                    | StandardLink::LogLog
                    | StandardLink::Cauchit
                    | StandardLink::Log,
                ) => true,
                InverseLink::Standard(
                    StandardLink::Identity
                    | StandardLink::Sqrt
                    | StandardLink::Inverse
                    | StandardLink::InverseSquared,
                ) => false,
                InverseLink::LatentCLogLog(_)
                | InverseLink::Sas(_)
                | InverseLink::BetaLogistic(_)
                | InverseLink::Mixture(_) => true,
            },
        }
    }

    /// The explanation an illegal cell's error carries beyond the legal-link
    /// listing, for the cells whose rejection is a modelling statement rather
    /// than a missing kernel.
    pub fn illegal_cell_hint(response: &ResponseFamily, link: LinkFunction) -> Option<&'static str> {
        match (response, link) {
            (ResponseFamily::Binomial, LinkFunction::Identity) => Some(
                "a linear probability GAM is a Gaussian model and should be spelled as one \
                 (family=gaussian)",
            ),
            _ => None,
        }
    }

    /// The set of linear predictors `η` whose mean `μ = h(η)` lies in the
    /// family's mean domain (and in the link's own domain). A cell with a
    /// restricted set is legal; the inner solver rejects any trial point
    /// outside it (a recoverable step rejection), seeds inside it by
    /// construction, and reports a converged optimum on its boundary as a
    /// typed error. The set is always a half-line through the origin, because
    /// every restricting mean map here (identity, `η²`, `1/η`, `η^{-1/2}`,
    /// `exp(η) < 1`) changes admissibility only at `η = 0`.
    pub fn eta_feasibility(&self) -> EtaFeasibility {
        match (&self.response, &self.link) {
            (_, InverseLink::Standard(StandardLink::Sqrt | StandardLink::Inverse | StandardLink::InverseSquared)) => {
                EtaFeasibility::Positive
            }
            (
                ResponseFamily::Poisson | ResponseFamily::Gamma | ResponseFamily::InverseGaussian,
                InverseLink::Standard(StandardLink::Identity),
            ) => EtaFeasibility::Positive,
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Log)) => {
                EtaFeasibility::Negative
            }
            _ => EtaFeasibility::Unrestricted,
        }
    }

    /// The links legal for `response`, in [`LinkFunction::ALL`] order, generated
    /// from [`LikelihoodSpec::is_legal_cell`] so error messages can never drift
    /// from the table. A state-bearing link (SAS, beta-logistic) is probed with
    /// its default state; legality never depends on the state value.
    pub fn legal_links_for(response: &ResponseFamily) -> Vec<LinkFunction> {
        LinkFunction::ALL
            .into_iter()
            .filter(|&link| Self::is_legal_cell(response, &legality_probe(link)))
            .collect()
    }

    /// The clause ``legal links for `family`: a|b`` every illegal-cell error
    /// ends with, generated from [`LikelihoodSpec::legal_links_for`].
    pub fn legal_links_clause(response: &ResponseFamily) -> String {
        format!(
            "legal links for `{}`: {}",
            response.name(),
            LinkFunction::join_names(&Self::legal_links_for(response))
        )
    }

    /// The response families whose legal links include `link`, in declaration
    /// order, generated from [`LikelihoodSpec::is_legal_cell`]. A link that more
    /// than one family admits (`log`, `inverse`) does not determine the family,
    /// and the error that says so names these.
    pub fn families_admitting(link: LinkFunction) -> Vec<&'static str> {
        let probe = legality_probe(link);
        ResponseFamily::LEGALITY_PROBES
            .iter()
            .filter(|response| Self::is_legal_cell(response, &probe))
            .map(ResponseFamily::name)
            .collect()
    }

    /// Fallible constructor over an arbitrary `(response, link)` pair. Validates
    /// the legal matrix ([`LikelihoodSpec::is_legal_cell`]) so that an illegal
    /// cell — one whose stored link would drive a wrong response transformation
    /// — is rejected instead of silently masked by [`LikelihoodSpec::kind`].
    #[inline]
    pub fn try_new(
        response: ResponseFamily,
        link: InverseLink,
    ) -> Result<Self, IllegalLikelihoodCell> {
        if Self::is_legal_cell(&response, &link) {
            Ok(Self::new(response, link))
        } else {
            Err(IllegalLikelihoodCell {
                response: response.name(),
                link: link.link_function().name(),
                legal_links: Self::legal_links_for(&response),
                hint: Self::illegal_cell_hint(&response, link.link_function()),
            })
        }
    }

    #[inline]
    pub const fn gaussian_identity() -> Self {
        Self::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        )
    }

    #[inline]
    pub const fn binomial_probit() -> Self {
        Self::new(
            ResponseFamily::Binomial,
            InverseLink::Standard(StandardLink::Probit),
        )
    }


    #[inline]
    pub fn binomial_mixture(state: MixtureLinkState) -> Self {
        Self::new(ResponseFamily::Binomial, InverseLink::Mixture(state))
    }

    #[inline]
    pub const fn poisson_log() -> Self {
        Self::new(
            ResponseFamily::Poisson,
            InverseLink::Standard(StandardLink::Log),
        )
    }

    #[inline]
    pub const fn gamma_log() -> Self {
        Self::new(
            ResponseFamily::Gamma,
            InverseLink::Standard(StandardLink::Log),
        )
    }

    #[inline]
    pub const fn royston_parmar() -> Self {
        Self::new(
            ResponseFamily::RoystonParmar,
            InverseLink::Standard(StandardLink::Identity),
        )
    }

    #[inline]
    pub const fn link_function(&self) -> LinkFunction {
        self.link.link_function()
    }

    /// Once-and-for-all classification into the legal-only `FamilySpecKind`.
    ///
    /// `(ResponseFamily, InverseLink)` is a 40-cell product (8 response × 5
    /// inverse-link); only the cells listed here are legal. Construction
    /// ([`LikelihoodSpec::try_new`]) and deserialization (the
    /// `LikelihoodSpecWire` `try_from`) both enforce
    /// [`LikelihoodSpec::is_legal_cell`], so an illegal cell can never reach
    /// this method. Each link-pinned family therefore matches its *one* legal
    /// link explicitly; the remaining (now-unreachable) illegal combinations
    /// are `unreachable!()` so the historical silent masking — collapsing e.g.
    /// `Poisson + Identity` to `PoissonLog` while the transform predicted
    /// `μ = η` — can never silently happen again.
    pub fn kind(&self) -> FamilySpecKind {
        // `legal_cell_kind` returns `Some` for every legal cell and `None`
        // for the (by-construction-unreachable) illegal ones. Construction
        // (`try_new`) and deserialization (`LikelihoodSpecWire` try_from)
        // both enforce `is_legal_cell`, so the `None` branch can never fire
        // on a value that exists — `.expect` is the idiomatic loud-on-
        // impossible-state assertion (a banned `unreachable!`/`panic!` macro
        // would be the same panic with worse provenance). If it ever does
        // fire, the message names the offending cell so the silent-masking
        // regression this guards against (e.g. `Poisson + Identity`
        // collapsing to `PoissonLog`) stays impossible.
        self.legal_cell_kind().expect(
            "illegal likelihood cell reached kind(): construction (try_new) and \
             deserialization (LikelihoodSpecWire) guarantee legality",
        )
    }

    fn legal_cell_kind(&self) -> Option<FamilySpecKind> {
        if !Self::is_legal_cell(&self.response, &self.link) {
            return None;
        }
        if let Some(cell) = self.generic_edm_cell() {
            return Some(FamilySpecKind::GenericEdm(cell));
        }
        Some(match (&self.response, &self.link) {
            (ResponseFamily::Gaussian, InverseLink::Standard(StandardLink::Identity)) => {
                FamilySpecKind::GaussianIdentity
            }
            (ResponseFamily::Gaussian, InverseLink::Standard(StandardLink::Inverse)) => {
                FamilySpecKind::GaussianInverse
            }
            (ResponseFamily::Gamma, InverseLink::Standard(StandardLink::Inverse)) => {
                FamilySpecKind::GammaInverse
            }
            (
                ResponseFamily::InverseGaussian,
                InverseLink::Standard(StandardLink::InverseSquared),
            ) => FamilySpecKind::InverseGaussianInverseSquared,
            (ResponseFamily::InverseGaussian, InverseLink::Standard(StandardLink::Log)) => {
                FamilySpecKind::InverseGaussianLog
            }
            (ResponseFamily::RoystonParmar, InverseLink::Standard(StandardLink::Identity)) => {
                FamilySpecKind::RoystonParmar
            }
            (
                ResponseFamily::StudentT { sigma, nu },
                InverseLink::Standard(StandardLink::Identity),
            ) => FamilySpecKind::StudentTIdentity {
                sigma: *sigma,
                nu: *nu,
            },
            (ResponseFamily::Poisson, InverseLink::Standard(StandardLink::Log)) => {
                FamilySpecKind::PoissonLog
            }
            (ResponseFamily::Gamma, InverseLink::Standard(StandardLink::Log)) => {
                FamilySpecKind::GammaLog
            }
            (ResponseFamily::Tweedie { p }, InverseLink::Standard(StandardLink::Log)) => {
                FamilySpecKind::TweedieLog { p: *p }
            }
            (
                ResponseFamily::NegativeBinomial { theta, .. },
                InverseLink::Standard(StandardLink::Log),
            ) => FamilySpecKind::NegativeBinomialLog { theta: *theta },
            (ResponseFamily::Beta { phi }, InverseLink::Standard(StandardLink::Logit)) => {
                FamilySpecKind::BetaLogit { phi: *phi }
            }
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Logit)) => {
                FamilySpecKind::BinomialLogit
            }
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Probit)) => {
                FamilySpecKind::BinomialProbit
            }
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::CLogLog)) => {
                FamilySpecKind::BinomialCLogLog
            }
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::LogLog)) => {
                FamilySpecKind::BinomialLogLog
            }
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Cauchit)) => {
                FamilySpecKind::BinomialCauchit
            }
            (ResponseFamily::Binomial, InverseLink::LatentCLogLog(state)) => {
                FamilySpecKind::BinomialLatentCLogLog(*state)
            }
            (ResponseFamily::Binomial, InverseLink::Sas(state)) => {
                FamilySpecKind::BinomialSas(*state)
            }
            (ResponseFamily::Binomial, InverseLink::BetaLogistic(state)) => {
                FamilySpecKind::BinomialBetaLogistic(*state)
            }
            (ResponseFamily::Binomial, InverseLink::Mixture(state)) => {
                FamilySpecKind::BinomialMixture(state.clone())
            }
            // Every remaining product cell is illegal. `try_new` /
            // `LikelihoodSpecWire::try_from` reject these, so construction and
            // deserialization guarantee they are unreachable here; `None`
            // surfaces that to `kind()`, which aborts loudly via `.expect`
            // rather than misclassify the family (a wrong `FamilySpecKind`
            // would silently corrupt every downstream likelihood/gradient
            // evaluation). A banned `panic!`/`unreachable!` macro would be the
            // same divergence with worse provenance.
            _ => return None,
        })
    }

    #[inline]
    pub fn is_binomial(&self) -> bool {
        self.kind().is_binomial()
    }

    /// The generic variance × link cell this likelihood is, or `None` for a
    /// cell with a dedicated kernel.
    #[inline]
    pub const fn generic_edm_cell(&self) -> Option<GenericEdmCell> {
        GenericEdmCell::classify(&self.response, &self.link)
    }

    #[inline]
    pub fn is_gaussian_identity(&self) -> bool {
        self.kind().is_gaussian_identity()
    }

    #[inline]
    pub fn is_royston_parmar(&self) -> bool {
        self.kind().is_royston_parmar()
    }

    #[inline]
    pub fn is_latent_cloglog(&self) -> bool {
        self.kind().is_latent_cloglog()
    }

    #[inline]
    pub fn is_binomial_mixture(&self) -> bool {
        self.kind().is_binomial_mixture()
    }

    #[inline]
    pub fn is_binomial_sas(&self) -> bool {
        self.kind().is_binomial_sas()
    }

    #[inline]
    pub fn is_binomial_beta_logistic(&self) -> bool {
        self.kind().is_binomial_beta_logistic()
    }

    /// Default scale metadata for this (response, link).
    #[inline]
    pub fn default_scale_metadata(&self) -> LikelihoodScaleMetadata {
        match &self.response {
            // The identity link profiles `σ²` out of the closed-form penalized
            // least-squares criterion. A non-identity Gaussian mean is a genuine
            // non-linear GLM, so its `φ` is a jointly estimated dispersion, the
            // same contract as the inverse-Gaussian `φ`.
            ResponseFamily::Gaussian => match self.link {
                InverseLink::Standard(StandardLink::Identity) => {
                    LikelihoodScaleMetadata::ProfiledGaussian
                }
                _ => LikelihoodScaleMetadata::EstimatedDispersion { phi: 1.0 },
            },
            ResponseFamily::Gamma => LikelihoodScaleMetadata::EstimatedGammaShape { shape: 1.0 },
            // Inverse-Gaussian `φ` (`Var(y) = φ·μ³`) is estimated jointly with the
            // mean; `φ = 1` is only the seed, refined at the converged η.
            ResponseFamily::InverseGaussian => {
                LikelihoodScaleMetadata::EstimatedDispersion { phi: 1.0 }
            }
            // Binomial and Poisson have `phi ≡ 1` (variance fully pinned by the
            // mean), so a fixed unit dispersion is correct.
            ResponseFamily::Binomial | ResponseFamily::Poisson => {
                LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 }
            }
            // Negative-Binomial's overdispersion `theta` (`Var(y)=mu+mu^2/theta`)
            // is a genuine free parameter estimated jointly with the mean by
            // default — the family-variant `theta` is only the seed, refined from
            // the converged-η ML score during fitting, exactly like the Gamma
            // shape / Beta precision / Tweedie φ. Freezing it at the seed made
            // every variance-derived output (coefficient/η SEs, Wald and credible
            // intervals, predictive intervals, `generate` draws) ignore the
            // data's overdispersion (issue #802). `phi` itself stays `≡ 1`.
            //
            // A user-supplied `--negative-binomial-theta` is the opposite
            // contract (issue #983): `theta_fixed = true` routes to the
            // non-estimated scale variant, so the inner solver's refresh gate
            // (open only for `EstimatedNegBinTheta`) stays closed and the fit honours
            // the held value everywhere it enters.
            ResponseFamily::NegativeBinomial { theta, theta_fixed } => {
                if *theta_fixed {
                    LikelihoodScaleMetadata::FixedNegBinTheta { theta: *theta }
                } else {
                    LikelihoodScaleMetadata::EstimatedNegBinTheta { theta: *theta }
                }
            }
            // Tweedie's dispersion `phi` is a genuine free parameter
            // (`Var(y) = phi · mu^p`) and is estimated jointly with the mean by
            // default, exactly like the Gamma shape and Beta precision. The seed
            // `phi = 1` is refined from the converged-η Pearson residuals during
            // fitting (issue #771). Freezing it at 1 made every variance-derived
            // output (SEs, intervals, generate draws) ignore the data's spread.
            ResponseFamily::Tweedie { .. } => {
                LikelihoodScaleMetadata::EstimatedTweediePhi { phi: 1.0 }
            }
            // Beta precision is estimated jointly with the mean by default
            // (magic-by-default, issue #567): the family-variant `phi` is the
            // seed, refined from the working residuals during fitting.
            ResponseFamily::Beta { phi } => LikelihoodScaleMetadata::EstimatedBetaPhi { phi: *phi },
            // The Student-t scale σ and degrees of freedom ν live on the family
            // variant and are outer LAML hyperparameters; the likelihood carries
            // no separate exponential-dispersion multiplier.
            ResponseFamily::StudentT { .. } => LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
            ResponseFamily::RoystonParmar => LikelihoodScaleMetadata::Unspecified,
        }
    }

    /// Human-readable label, routed through `FamilySpecKind`.
    #[inline]
    pub fn pretty_name(&self) -> &'static str {
        self.kind().pretty_name()
    }

    /// Short identifier, routed through `FamilySpecKind`.
    #[inline]
    pub fn name(&self) -> &'static str {
        self.kind().name()
    }

    #[inline]
    pub fn supports_firth(&self) -> bool {
        matches!(self.response, ResponseFamily::Binomial) && self.link.has_fisher_weight_jet()
    }

    /// Family-level fixed-dispersion contract. Returns the dispersion parameter
    /// `phi` that the GLM log-likelihood / weight expressions treat as fixed
    /// for the given `ResponseFamily`, or `None` when the family carries no
    /// fixed scale (profiled or jointly estimated).
    ///
    /// - `Gaussian` and `Gamma` profile/estimate the scale jointly with the
    ///   mean, so no fixed `phi` is exposed here.
    /// - `Binomial` and `Poisson` are unit-scale exponential-family fits, so the
    ///   contract is `Some(1.0)`. NegativeBinomial's overdispersion lives in
    ///   `theta` (a separate parameter / flag), not in a free `phi`, so it also
    ///   returns `Some(1.0)`.
    /// - `Tweedie { p }` carries its variance power on the family variant. Its
    ///   free dispersion `phi` lives in `LikelihoodScaleMetadata` and is
    ///   estimated by default (`EstimatedTweediePhi`, issue #771), so this
    ///   family-level contract only exposes the unit seed used when callers ask
    ///   the response family without scale metadata.
    /// - `Beta { phi }` carries its precision parameter directly on the family
    ///   variant; the contract returns that exact value rather than the
    ///   placeholder used elsewhere for unit-scale GLMs.
    /// - `RoystonParmar` has no GLM-style dispersion slot.
    #[inline]
    pub const fn fixed_dispersion(&self) -> Option<f64> {
        match self.response {
            ResponseFamily::Gaussian
            | ResponseFamily::Gamma
            | ResponseFamily::InverseGaussian
            | ResponseFamily::RoystonParmar
            | ResponseFamily::StudentT { .. } => None,
            ResponseFamily::Binomial
            | ResponseFamily::Poisson
            | ResponseFamily::Tweedie { .. }
            | ResponseFamily::NegativeBinomial { .. } => Some(1.0),
            ResponseFamily::Beta { phi } => Some(phi),
        }
    }

    /// Whether a prior weight `w` counts `w` observations: the weighted
    /// likelihood `w·ℓ(y; μ)` is then exactly `w` replicated rows, so the data
    /// carry `Σ w` observations' worth of information.
    ///
    /// That holds where no dispersion parameter reads the weight as a
    /// precision: Binomial and Poisson have unit scale, and the
    /// negative-binomial `θ` enters every row's density unweighted. A family
    /// with a dispersion (`Var = φ·V(μ)/w`) reads `w` as a relative precision
    /// instead, so `w` and its replication estimate different scales, and a
    /// row counts once however it is weighted.
    #[inline]
    pub const fn prior_weights_are_frequencies(&self) -> bool {
        matches!(
            self.response,
            ResponseFamily::Binomial
                | ResponseFamily::Poisson
                | ResponseFamily::NegativeBinomial { .. }
        )
    }
}

#[inline]
pub const fn is_valid_tweedie_power(p: f64) -> bool {
    p.is_finite() && p > 1.0 && p < 2.0
}

/// The count families' response-support contract, written once.
///
/// `NegativeBinomial` refuses a non-integer `y` at TWO layers: the
/// fit-boundary support check ([`ResponseFamily::validate_response_support`],
/// which reaches the caller first) and the P-IRLS row scan
/// (`gam_solve::pirls::certify_count_responses`, which is what runs once a fit
/// is under way). Each used to carry its own wording, so the earlier one
/// shadowed the later and a caller matching on the later's text saw a refusal it
/// could not recognise. Both now name this one string, so the contract reads the
/// same wherever it is enforced and a caller matches on the constant rather than
/// on a copy of it.
pub const COUNT_RESPONSE_SUPPORT_REQUIREMENT: &str =
    "non-negative integer counts (y = 0, 1, 2, ...); for non-negative non-integer data use \
     family='poisson', whose log-mass extends to real y, or a Tweedie family (for example \
     family='tweedie(p=1.5)')";

/// The Poisson family's response-support contract (gam#4572): finite and
/// non-negative, integer or not.
///
/// A non-integer `y` is evaluated through the `ln Γ(y + 1)` continuation of the
/// log-mass, `y·η − e^η − ln Γ(y + 1)`. That is not a probability mass, and it
/// is not meant to be one: under a log link the fit's score equations, its
/// Laplace/REML criterion and its posterior covariance depend on `y` only
/// through `Xᵀy` plus a term free of both `β` and `ρ`, so ANY non-negative `y*`
/// with `Xᵀy* = Xᵀy` yields the same coefficients, smoothing parameters and
/// covariance. That is the sufficient-statistic fit #4572 asks for (pseudo-counts
/// from iterative proportional fitting to known margins, for example), and it is
/// the Poisson quasi-likelihood at dispersion one, which mgcv and `glm` also fit.
///
/// Negative binomial keeps [`COUNT_RESPONSE_SUPPORT_REQUIREMENT`], and response
/// auto-inference still chooses Poisson only for an all-integer column, so a
/// non-integer response reaches this contract only when the caller names the
/// family.
pub const POISSON_RESPONSE_SUPPORT_REQUIREMENT: &str =
    "finite non-negative response values (y ≥ 0); a non-integer y is evaluated through the \
     ln Γ(y+1) continuation of the log-mass, which under a log link leaves the fit a function of \
     Xᵀy (the Poisson quasi-likelihood at dispersion one)";

/// The row-level Poisson response contract: finite and non-negative. See
/// [`POISSON_RESPONSE_SUPPORT_REQUIREMENT`] for why integrality is not required.
#[inline]
pub fn is_poisson_response(y: f64) -> bool {
    y.is_finite() && y >= 0.0
}

/// The row-level count-response contract: finite, non-negative, and an exact
/// integer.
///
/// The integrality test is EXACT (`y == y.round()`), and that is a derivation
/// rather than a strictness preference. Every count `k` with `|k| < 2^53` is
/// exactly representable in `f64`, so a genuine count read from data satisfies
/// `y == y.round()` with no slack to allocate -- there is no rounding step
/// between "the datum is an integer" and "the bits say so". A tolerance band
/// would therefore admit only values that are NOT counts, and the Poisson /
/// negative-binomial log-likelihood is defined (through `ln_gamma`) at
/// non-integer `y`, so such a value does not fail loudly downstream: it
/// silently evaluates a different likelihood.
///
/// This is the single definition: the fit-boundary support check
/// ([`ResponseFamily::validate_response_support`]), count auto-inference, and
/// the solver's P-IRLS / HMC count certification all call it.
#[inline]
pub fn is_count_value(y: f64) -> bool {
    y.is_finite() && y >= 0.0 && y == y.round()
}

/// Error returned when an `InverseLink` cannot be paired with a particular
/// response family because the link is structurally unsupported for that
/// family. Carries the link name so call sites can produce a useful message
/// without losing the offending variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedLinkError {
    pub family: &'static str,
    pub link_name: String,
}

impl UnsupportedLinkError {
    /// Construct an `UnsupportedLinkError` tagged with the response-family
    /// name (`"binomial"`, `"gaussian"`, ...) and a printable name for the
    /// offending `InverseLink` variant (extracted via the module-private
    /// `inverse_link_diagnostic_name`). No allocation beyond the link name.
    #[inline]
    pub fn new(family: &'static str, link: &InverseLink) -> Self {
        Self {
            family,
            link_name: inverse_link_diagnostic_name(link),
        }
    }
}

impl std::fmt::Display for UnsupportedLinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "inverse link `{}` is not supported by the {} response family",
            self.link_name, self.family
        )
    }
}

impl std::error::Error for UnsupportedLinkError {}

#[inline]
pub(crate) fn inverse_link_diagnostic_name(link: &InverseLink) -> String {
    link.name().to_string()
}

/// Resolve a binomial-flavoured `LikelihoodSpec` from an `InverseLink`.
///
/// `StandardLink::Logit | Probit | CLogLog` and the state-bearing
/// `LatentCLogLog / Sas / BetaLogistic / Mixture` variants are accepted as
/// binomial-compatible. `StandardLink::Log | Identity` have no canonical
/// binomial meaning and return `UnsupportedLinkError`. Since
/// `InverseLink::Standard` carries `StandardLink` (not `LinkFunction`), the
/// previously-required `Standard(LinkFunction::Sas | BetaLogistic)` arm is
/// structurally impossible and has been removed.
#[inline]
pub fn inverse_link_to_binomial_spec(
    link: &InverseLink,
) -> Result<LikelihoodSpec, UnsupportedLinkError> {
    match link {
        InverseLink::Standard(StandardLink::Logit)
        | InverseLink::Standard(StandardLink::Probit)
        | InverseLink::Standard(StandardLink::CLogLog)
        | InverseLink::Standard(StandardLink::LogLog)
        | InverseLink::Standard(StandardLink::Cauchit) => {
            Ok(LikelihoodSpec::new(ResponseFamily::Binomial, link.clone()))
        }
        InverseLink::LatentCLogLog(_)
        | InverseLink::Sas(_)
        | InverseLink::BetaLogistic(_)
        | InverseLink::Mixture(_) => {
            Ok(LikelihoodSpec::new(ResponseFamily::Binomial, link.clone()))
        }
        InverseLink::Standard(
            StandardLink::Log
            | StandardLink::Identity
            | StandardLink::Sqrt
            | StandardLink::Inverse
            | StandardLink::InverseSquared,
        ) => Err(UnsupportedLinkError::new("binomial", link)),
    }
}

/// How a likelihood's scale parameter is handled by the fit/result contract.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LikelihoodScaleMetadata {
    /// Gaussian identity fits profile sigma outside the fixed-scale GLM machinery.
    ProfiledGaussian,
    /// Fixed exponential-dispersion parameter `phi`.
    FixedDispersion { phi: f64 },
    /// Fixed Gamma shape `k`, equivalent to `phi = 1 / k`.
    FixedGammaShape { shape: f64 },
    /// Gamma shape `k` estimated jointly with the mean model. The reported fit
    /// takes the root of the Laplace marginal-likelihood shape score at fixed λ,
    /// the profile score less the `edf/(2k)` charge of `−½ log|H|`, so a large
    /// shape tracks `(n₊ − edf)/D` rather than `n₊/D` (#4075).
    EstimatedGammaShape { shape: f64 },
    /// Beta-regression precision `phi` estimated jointly with the mean model.
    /// `Var(y) = mu(1-mu)/(1+phi)`; larger `phi` means less noise. Estimated
    /// from the working residuals after each mean fit and refreshed across outer
    /// iterations, exactly like the Gamma shape (issue #567).
    EstimatedBetaPhi { phi: f64 },
    /// Beta-regression precision `phi` held FIXED for the duration of the
    /// smoothing-parameter (λ) search (#2369). Identical role to
    /// `EstimatedBetaPhi` in every weight / variance / covariance expression
    /// (`Var(y) = mu(1-mu)/(1+phi)`, the digamma mean score reads `phi` through
    /// the same `Beta { phi }` family variant), but the inner solver's
    /// per-solve Pearson refresh is gated off (its guard is
    /// `beta_phi_is_estimated()`, which `FixedBetaPhi` does not satisfy). The
    /// fixed/estimated split mirrors `FixedGammaShape` vs `EstimatedGammaShape`
    /// and `FixedNegBinTheta` vs `EstimatedNegBinTheta`. This is a *transient*
    /// λ-search form produced only by
    /// `with_beta_phi_frozen_for_search`; the single final reported fit
    /// Pearson-refreshes `phi` at the converged η and records `EstimatedBetaPhi`.
    FixedBetaPhi { phi: f64 },
    /// Tweedie exponential-dispersion `phi` estimated jointly with the mean
    /// model. `Var(y) = phi · mu^p` with `phi` a genuine free parameter (unlike
    /// Binomial/Poisson, where `phi ≡ 1`). Estimated by the Pearson moment
    /// estimator `phî = Σ wᵢ (yᵢ − μᵢ)² / μᵢ^p / (n₊ − edf)` (prior weights are
    /// precisions, `Var(yᵢ) = phi · μᵢ^p / wᵢ`; `n₊` counts the positive-weight
    /// rows and `edf` is the mean model's effective degrees of freedom, #4075)
    /// at the converged η and
    /// refreshed across outer iterations, exactly like the Gamma shape and the
    /// Beta precision. `phi` enters the IRLS working weight `prior·μ^{2−p}/phi`,
    /// so the coefficient covariance `Vb = H⁻¹` already scales as `phi` and the
    /// reported SEs track `√phi` (issue #771).
    EstimatedTweediePhi { phi: f64 },
    /// Exponential-dispersion `phi` estimated jointly with the mean model, for
    /// the families whose log-density couples `phi` to the data only through
    /// the unit deviance, `ℓ = −d(y,μ)/(2φ) − ½·log(2πφ·a(y))`: inverse-Gaussian
    /// (`a(y) = y³`) and Gaussian with a non-identity link (`a(y) = 1`). The
    /// reported estimate under precision prior weights (`φ/wᵢ` per row) is the
    /// stationary point of the Laplace marginal likelihood at fixed λ,
    /// `phî = Σ wᵢ dᵢ / (n₊ − edf)` over the `n₊` positive-weight rows at the
    /// converged η (#4075; the plug-in MLE `Σ wᵢ dᵢ / n₊` ignores the edf the
    /// mean model spent). `phi` is
    /// stored as the dispersion itself (not `√phi`) and enters the IRLS working
    /// weight as `prior·(dμ/dη)²/(phi·V(μ))`, so `Vb = H⁻¹` already scales as
    /// `phi`. Held as [`Self::FixedDispersion`] across the λ search and
    /// refreshed at the final fit, exactly like the Tweedie `phi`.
    EstimatedDispersion { phi: f64 },
    /// Negative-Binomial overdispersion `theta` estimated jointly with the mean
    /// model. `Var(y) = mu + mu^2 / theta`; larger `theta` means less
    /// overdispersion (the Poisson limit is `theta → ∞`). Estimated by the
    /// maximum-likelihood `theta` score
    /// `Σ wᵢ[ψ(yᵢ+θ) − ψ(θ) + lnθ + 1 − ln(θ+μᵢ) − (yᵢ+θ)/(μᵢ+θ)] = 0` at the
    /// converged η (MASS `glm.nb`'s `theta.ml`) and refreshed across outer
    /// iterations, exactly like the Gamma shape / Beta precision / Tweedie φ.
    /// Unlike those, `theta` is *not* a dispersion scale `phi`: it enters only
    /// the IRLS working weight `W = μθ/(θ+μ)` (the full NB2 Fisher information),
    /// so the stored penalized Hessian is already the true one and the
    /// coefficient covariance `Vb = H⁻¹` takes no post-hoc multiply — `phi ≡ 1`
    /// for NB, the overdispersion lives in the variance function. The `theta`
    /// carried here mirrors `ResponseFamily::NegativeBinomial { theta }` (the
    /// canonical store every weight/deviance expression reads), kept in sync by
    /// `with_negbin_theta`, exactly as `EstimatedBetaPhi` mirrors `Beta { phi }`
    /// (issue #802).
    EstimatedNegBinTheta { theta: f64 },
    /// Negative-Binomial overdispersion `theta` held fixed at a user-supplied
    /// value (`--negative-binomial-theta`, issue #983). Identical role to
    /// `EstimatedNegBinTheta` in every weight / variance / covariance
    /// expression (`W = μθ/(θ+μ)`, `Var(y) = μ + μ²/θ`, `phi ≡ 1`), but the
    /// inner solver's ML refresh is gated off: the recorded `theta` is the
    /// user's, by construction. The fixed/estimated split mirrors
    /// `FixedGammaShape` vs `EstimatedGammaShape`.
    FixedNegBinTheta { theta: f64 },
    /// The engine does not expose fixed-scale semantics for this family.
    /// Family has no scalar GLM scale by model definition (currently only
    /// Royston-Parmar). This is not a missing-value fallback.
    Unspecified,
}

impl LikelihoodScaleMetadata {
    #[inline]
    pub const fn fixed_phi(self) -> Option<f64> {
        match self {
            Self::FixedDispersion { phi }
            | Self::EstimatedBetaPhi { phi }
            | Self::FixedBetaPhi { phi }
            | Self::EstimatedTweediePhi { phi }
            | Self::EstimatedDispersion { phi } => Some(phi),
            Self::FixedGammaShape { shape } | Self::EstimatedGammaShape { shape } => {
                Some(1.0 / shape)
            }
            // NB's dispersion scale is `phi ≡ 1` (the overdispersion is carried
            // by `theta` inside the variance function, not a scale multiply), so
            // the fixed-`phi` contract is `Some(1.0)` — NOT `theta`.
            Self::EstimatedNegBinTheta { .. } | Self::FixedNegBinTheta { .. } => Some(1.0),
            Self::ProfiledGaussian | Self::Unspecified => None,
        }
    }

    /// The Negative-Binomial `theta` carried in the scale metadata (estimated
    /// or user-fixed), or `None` for non-NB families.
    #[inline]
    pub const fn negbin_theta(self) -> Option<f64> {
        match self {
            Self::EstimatedNegBinTheta { theta } | Self::FixedNegBinTheta { theta } => Some(theta),
            _ => None,
        }
    }

    /// Whether the Beta-regression precision `phi` is estimated from data.
    #[inline]
    pub(crate) const fn beta_phi_is_estimated(self) -> bool {
        matches!(self, Self::EstimatedBetaPhi { .. })
    }

    /// Whether the Tweedie exponential-dispersion `phi` is estimated from data.
    #[inline]
    pub(crate) const fn tweedie_phi_is_estimated(self) -> bool {
        matches!(self, Self::EstimatedTweediePhi { .. })
    }

    /// Whether the generic exponential-dispersion `phi`
    /// ([`Self::EstimatedDispersion`]) is estimated from data.
    #[inline]
    pub const fn dispersion_phi_is_estimated(self) -> bool {
        matches!(self, Self::EstimatedDispersion { .. })
    }

    #[inline]
    pub const fn gamma_shape(self) -> Option<f64> {
        match self {
            Self::FixedGammaShape { shape } | Self::EstimatedGammaShape { shape } => Some(shape),
            _ => None,
        }
    }

    #[inline]
    pub(crate) const fn gamma_shape_is_estimated(self) -> bool {
        matches!(self, Self::EstimatedGammaShape { .. })
    }

    /// Whether the dispersion `φ` that multiplies the coefficient covariance
    /// `Vb = φ·H⁻¹` was estimated from THIS fit's own residuals.
    ///
    /// This is the predicate that selects a Wald/parametric reference
    /// distribution: an estimated `φ̂` carries its own sampling variability, so
    /// the reference must spend `n − edf` denominator degrees of freedom on it
    /// (Student-`t` for a parametric coefficient, `F_{ref_df, residual_df}` for
    /// the Wood smooth test). A `φ` the user supplied carries none, and the
    /// reference is the known-scale normal / `χ²`. Getting this backwards is
    /// anti-conservative in one direction and needlessly wide in the other.
    ///
    /// It is stated here, on the metadata, and matched EXHAUSTIVELY on purpose.
    /// The two summary surfaces each wrote their own `matches!` and they had
    /// drifted apart (issue #2470): the in-process CLI summary keyed on this
    /// metadata, while the persisted-model summary the Python `summary()` reads
    /// keyed on the *family name* (`ResponseFamily::{Gaussian, Gamma}`) — so a
    /// Gamma fit with a user-pinned shape got a `χ²` reference from one surface
    /// and an `F` reference from the other for the same fitted model. A family
    /// name cannot answer this question, because `FixedGammaShape` and
    /// `EstimatedGammaShape` are the same family. Only the scale metadata can.
    ///
    /// The exhaustive `match` (no wildcard arm) is the durable half of the fix:
    /// a new scale variant cannot be added without an author deciding whether
    /// its `φ` is estimated, which is exactly the decision both call sites were
    /// silently making by omission.
    #[inline]
    pub const fn wald_scale_is_estimated(self) -> bool {
        match self {
            // `σ̂²` is profiled out of the Gaussian likelihood against this
            // fit's residuals — the canonical estimated scale.
            Self::ProfiledGaussian => true,
            // `φ = 1/k̂` with `k̂` fit jointly with the mean model.
            Self::EstimatedGammaShape { .. } => true,
            // `φ̂` refreshed from the working residuals after each mean fit
            // (Beta, #567) / by the Pearson moment estimator at the converged
            // `η` (Tweedie, #771). Both multiply the reported covariance, so
            // both carry their own sampling variability.
            Self::EstimatedBetaPhi { .. } | Self::EstimatedTweediePhi { .. } => true,
            // Inverse-Gaussian / non-identity Gaussian `φ̂ = Σw·d/Σw` from the
            // converged fit's unit deviances.
            Self::EstimatedDispersion { .. } => true,
            // Supplied by the caller, or held fixed for the duration of the λ
            // search: no estimation variance to spend degrees of freedom on.
            Self::FixedDispersion { .. }
            | Self::FixedGammaShape { .. }
            | Self::FixedBetaPhi { .. } => false,
            // Negative-Binomial's dispersion scale is `φ ≡ 1` by construction —
            // the overdispersion lives in the variance function as `θ`, not as a
            // multiply on `Vb` (see `fixed_phi`, which returns `Some(1.0)` for
            // both NB variants). Estimating `θ` therefore does NOT make the
            // covariance's scale estimated, and this stays `false` for the
            // estimated variant too.
            Self::EstimatedNegBinTheta { .. } | Self::FixedNegBinTheta { .. } => false,
            // No scalar GLM scale exists by model definition, so there is no
            // estimated dispersion for a reference distribution to account for.
            Self::Unspecified => false,
        }
    }
}

/// Positive finite likelihood-scale scalar with its stable log coordinate.
///
/// The raw value is retained exactly for ordinary arithmetic while the log is
/// computed once during validation. Consumers that only need log-density
/// algebra never materialize a reciprocal (notably Gamma `log(shape)` when the
/// input contract is a fixed dispersion `phi`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositiveLikelihoodScale {
    value: f64,
    log_value: f64,
}

impl PositiveLikelihoodScale {
    fn try_new(value: f64, name: &str) -> Result<Self, InvalidLikelihoodScale> {
        if !(value.is_finite() && value > 0.0) {
            return Err(InvalidLikelihoodScale::new(format!(
                "{name} must be finite and strictly positive, got {value:?}"
            )));
        }
        let log_value = value.ln();
        if !log_value.is_finite() {
            return Err(InvalidLikelihoodScale::new(format!(
                "log({name}) is not representable for {value:?}: {log_value:?}"
            )));
        }
        Ok(Self { value, log_value })
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.value
    }

    #[inline]
    pub const fn log_value(self) -> f64 {
        self.log_value
    }
}

/// Gamma may be resolved from a shape directly or from a fixed dispersion
/// `phi = 1 / shape`. Keeping the provenance avoids an eager reciprocal that
/// can overflow even though `log(shape) = -log(phi)` remains representable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResolvedGammaScale {
    Shape(PositiveLikelihoodScale),
    Dispersion(PositiveLikelihoodScale),
}

/// Validated, family-aware likelihood-scale ownership.
///
/// Unlike [`LikelihoodScaleMetadata`] alone, this enum is constructed jointly
/// with [`ResponseFamily`]. A value therefore proves both scalar validity and
/// family/metadata agreement; downstream kernels never need to invent a unit
/// fallback for a missing or mismatched scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResolvedLikelihoodScale {
    ProfiledGaussian,
    FixedGaussian {
        phi: PositiveLikelihoodScale,
    },
    Unit,
    Gamma {
        scale: ResolvedGammaScale,
        estimated: bool,
    },
    Tweedie {
        phi: PositiveLikelihoodScale,
        estimated: bool,
    },
    BetaPrecision {
        precision: PositiveLikelihoodScale,
        estimated: bool,
    },
    NegativeBinomial {
        theta: PositiveLikelihoodScale,
        estimated: bool,
    },
    /// Generic exponential-dispersion `φ` of the inverse-Gaussian family and
    /// of a non-identity-link Gaussian (see
    /// [`LikelihoodScaleMetadata::EstimatedDispersion`]).
    Dispersion {
        phi: PositiveLikelihoodScale,
        estimated: bool,
    },
    Unspecified,
}

impl ResolvedLikelihoodScale {
    fn wrong_family(self, expected: &str) -> InvalidLikelihoodScale {
        InvalidLikelihoodScale::new(format!(
            "resolved likelihood scale {self:?} does not carry {expected}"
        ))
    }

    /// `log(shape)` for Gamma without reciprocal materialization.
    pub fn gamma_log_shape(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::Gamma {
                scale: ResolvedGammaScale::Shape(shape),
                ..
            } => Ok(shape.log_value()),
            Self::Gamma {
                scale: ResolvedGammaScale::Dispersion(phi),
                ..
            } => Ok(-phi.log_value()),
            other => Err(other.wrong_family("a Gamma shape")),
        }
    }

    /// Representable Gamma shape. A subnormal fixed dispersion can have a
    /// finite log-shape but a reciprocal beyond `f64`; that is rejected here,
    /// at the raw-shape consumer, rather than earlier in log-density code.
    pub fn gamma_shape(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::Gamma {
                scale: ResolvedGammaScale::Shape(shape),
                ..
            } => Ok(shape.value()),
            Self::Gamma {
                scale: ResolvedGammaScale::Dispersion(phi),
                ..
            } => {
                let shape = 1.0 / phi.value();
                if shape.is_finite() && shape > 0.0 {
                    Ok(shape)
                } else {
                    Err(InvalidLikelihoodScale::new(format!(
                        "Gamma shape 1 / phi is not representable for phi={:?}: {shape:?}",
                        phi.value()
                    )))
                }
            }
            other => Err(other.wrong_family("a Gamma shape")),
        }
    }

    pub fn gamma_phi(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::Gamma {
                scale: ResolvedGammaScale::Dispersion(phi),
                ..
            } => Ok(phi.value()),
            Self::Gamma {
                scale: ResolvedGammaScale::Shape(shape),
                ..
            } => {
                let phi = 1.0 / shape.value();
                if phi.is_finite() && phi > 0.0 {
                    Ok(phi)
                } else {
                    Err(InvalidLikelihoodScale::new(format!(
                        "Gamma dispersion 1 / shape is not representable for shape={:?}: {phi:?}",
                        shape.value()
                    )))
                }
            }
            other => Err(other.wrong_family("a Gamma dispersion")),
        }
    }

    pub fn tweedie_log_phi(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::Tweedie { phi, .. } => Ok(phi.log_value()),
            other => Err(other.wrong_family("a Tweedie dispersion")),
        }
    }

    pub fn tweedie_phi(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::Tweedie { phi, .. } => Ok(phi.value()),
            other => Err(other.wrong_family("a Tweedie dispersion")),
        }
    }

    /// The generic exponential-dispersion `φ` ([`Self::Dispersion`]).
    pub fn dispersion_phi(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::Dispersion { phi, .. } => Ok(phi.value()),
            other => Err(other.wrong_family("an exponential-dispersion phi")),
        }
    }

    /// `ln φ` of the generic exponential dispersion ([`Self::Dispersion`]).
    pub fn dispersion_log_phi(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::Dispersion { phi, .. } => Ok(phi.log_value()),
            other => Err(other.wrong_family("an exponential-dispersion phi")),
        }
    }

    pub fn negative_binomial_theta(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::NegativeBinomial { theta, .. } => Ok(theta.value()),
            other => Err(other.wrong_family("a negative-binomial theta")),
        }
    }

    pub fn beta_precision(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::BetaPrecision { precision, .. } => Ok(precision.value()),
            other => Err(other.wrong_family("a Beta precision")),
        }
    }

    /// `ln φ` of a Gaussian whose dispersion is a value rather than profiled:
    /// the fixed identity-link dispersion, or the estimated/fixed dispersion of
    /// a non-identity link.
    pub fn gaussian_log_phi(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::FixedGaussian { phi } | Self::Dispersion { phi, .. } => Ok(phi.log_value()),
            other => Err(other.wrong_family("a fixed Gaussian dispersion")),
        }
    }

    pub fn gaussian_phi(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::FixedGaussian { phi } | Self::Dispersion { phi, .. } => Ok(phi.value()),
            other => Err(other.wrong_family("a fixed Gaussian dispersion")),
        }
    }
}

/// Failure to resolve family and scale metadata into one likelihood contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidLikelihoodScale {
    reason: String,
}

impl InvalidLikelihoodScale {
    fn new(reason: String) -> Self {
        Self { reason }
    }

    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl std::fmt::Display for InvalidLikelihoodScale {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid resolved likelihood scale: {}", self.reason)
    }
}

impl std::error::Error for InvalidLikelihoodScale {}

/// Whether a stored log-likelihood includes response-only normalization constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogLikelihoodNormalization {
    Full,
    UserProvided,
}

/// Explicit GLM likelihood specification: response/link spec plus scale semantics.
///
/// `spec` is the canonical `(ResponseFamily, InverseLink)` selector. `scale`
/// records how the scale parameter is handled (profiled Gaussian sigma, fixed
/// dispersion, fixed/estimated Gamma shape). The Gamma shape is mutated in
/// place during PIRLS via `with_gamma_shape`; preserving that field on this
/// struct is what lets the inner solver thread the estimated shape into
/// deviance / log-likelihood / weight evaluation without a separate side
/// channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "UncheckedGlmLikelihoodSpec")]
pub struct GlmLikelihoodSpec {
    pub spec: LikelihoodSpec,
    pub scale: LikelihoodScaleMetadata,
}

/// Serde-only wire representation. Deserialization must pass through
/// `GlmLikelihoodSpec::try_new` so persisted contradictory family/metadata
/// pairs never enter the runtime as a `GlmLikelihoodSpec`.
#[derive(Deserialize)]
struct UncheckedGlmLikelihoodSpec {
    spec: LikelihoodSpec,
    scale: LikelihoodScaleMetadata,
}

impl TryFrom<UncheckedGlmLikelihoodSpec> for GlmLikelihoodSpec {
    type Error = InvalidLikelihoodScale;

    fn try_from(unchecked: UncheckedGlmLikelihoodSpec) -> Result<Self, Self::Error> {
        Self::try_new(unchecked.spec, unchecked.scale)
    }
}

impl GlmLikelihoodSpec {
    /// Construct a likelihood only when family and scale metadata jointly form
    /// one valid scalar-ownership contract.
    pub fn try_new(
        spec: LikelihoodSpec,
        scale: LikelihoodScaleMetadata,
    ) -> Result<Self, InvalidLikelihoodScale> {
        let likelihood = Self { spec, scale };
        likelihood.resolved_scale()?;
        Ok(likelihood)
    }

    /// Build a `GlmLikelihoodSpec` from a `LikelihoodSpec`, deriving the
    /// canonical default scale metadata for the response family.
    #[inline]
    pub fn canonical(spec: LikelihoodSpec) -> Self {
        let scale = spec.default_scale_metadata();
        Self { spec, scale }
    }

    /// Resolve and validate response-family plus scale metadata atomically.
    ///
    /// This is the only scale-ownership boundary kernels should consume. It
    /// rejects non-positive/non-finite scalars, wrong metadata variants, and
    /// duplicated Beta/NB values that disagree bit-for-bit with the family
    /// selector.
    pub fn resolved_scale(&self) -> Result<ResolvedLikelihoodScale, InvalidLikelihoodScale> {
        use LikelihoodScaleMetadata as Metadata;
        use ResolvedLikelihoodScale as Resolved;

        let positive = |value, name| PositiveLikelihoodScale::try_new(value, name);
        let mismatch = |expected: &str| {
            InvalidLikelihoodScale::new(format!(
                "family {} requires {expected}, got {:?}",
                self.spec.response.name(),
                self.scale
            ))
        };

        let identity_link = matches!(
            self.spec.link,
            InverseLink::Standard(StandardLink::Identity)
        );
        match (&self.spec.response, self.scale) {
            (ResponseFamily::Gaussian, Metadata::ProfiledGaussian) if identity_link => {
                Ok(Resolved::ProfiledGaussian)
            }
            (ResponseFamily::Gaussian, Metadata::FixedDispersion { phi }) if identity_link => {
                Ok(Resolved::FixedGaussian {
                    phi: positive(phi, "Gaussian dispersion phi")?,
                })
            }
            (ResponseFamily::Gaussian, _) if identity_link => {
                Err(mismatch("ProfiledGaussian or FixedDispersion metadata"))
            }
            (ResponseFamily::Gaussian | ResponseFamily::InverseGaussian, Metadata::EstimatedDispersion { phi }) => {
                Ok(Resolved::Dispersion {
                    phi: positive(phi, "dispersion phi")?,
                    estimated: true,
                })
            }
            (ResponseFamily::Gaussian | ResponseFamily::InverseGaussian, Metadata::FixedDispersion { phi }) => {
                Ok(Resolved::Dispersion {
                    phi: positive(phi, "dispersion phi")?,
                    estimated: false,
                })
            }
            (ResponseFamily::Gaussian | ResponseFamily::InverseGaussian, _) => {
                Err(mismatch("EstimatedDispersion or FixedDispersion metadata"))
            }

            (
                ResponseFamily::Binomial | ResponseFamily::Poisson,
                Metadata::FixedDispersion { phi },
            ) if phi.to_bits() == 1.0_f64.to_bits() => Ok(Resolved::Unit),
            (ResponseFamily::Binomial | ResponseFamily::Poisson, _) => {
                Err(mismatch("exact FixedDispersion { phi: 1.0 } metadata"))
            }

            // Student-t: σ and ν are validated on the family variant; the
            // likelihood carries no further dispersion multiplier.
            (ResponseFamily::StudentT { sigma, nu }, Metadata::FixedDispersion { phi })
                if phi.to_bits() == 1.0_f64.to_bits() =>
            {
                positive(*sigma, "Student-t scale sigma")?;
                positive(*nu, "Student-t degrees of freedom nu")?;
                Ok(Resolved::Unit)
            }
            (ResponseFamily::StudentT { .. }, _) => {
                Err(mismatch("exact FixedDispersion { phi: 1.0 } metadata"))
            }

            (ResponseFamily::Gamma, Metadata::FixedGammaShape { shape }) => Ok(Resolved::Gamma {
                scale: ResolvedGammaScale::Shape(positive(shape, "Gamma shape")?),
                estimated: false,
            }),
            (ResponseFamily::Gamma, Metadata::EstimatedGammaShape { shape }) => {
                Ok(Resolved::Gamma {
                    scale: ResolvedGammaScale::Shape(positive(shape, "Gamma shape")?),
                    estimated: true,
                })
            }
            (ResponseFamily::Gamma, Metadata::FixedDispersion { phi }) => Ok(Resolved::Gamma {
                scale: ResolvedGammaScale::Dispersion(positive(phi, "Gamma dispersion phi")?),
                estimated: false,
            }),
            (ResponseFamily::Gamma, _) => Err(mismatch(
                "FixedGammaShape, EstimatedGammaShape, or FixedDispersion metadata",
            )),

            (ResponseFamily::Tweedie { .. }, Metadata::EstimatedTweediePhi { phi }) => {
                Ok(Resolved::Tweedie {
                    phi: positive(phi, "Tweedie dispersion phi")?,
                    estimated: true,
                })
            }
            (ResponseFamily::Tweedie { .. }, Metadata::FixedDispersion { phi }) => {
                Ok(Resolved::Tweedie {
                    phi: positive(phi, "Tweedie dispersion phi")?,
                    estimated: false,
                })
            }
            (ResponseFamily::Tweedie { .. }, _) => {
                Err(mismatch("EstimatedTweediePhi or FixedDispersion metadata"))
            }

            (ResponseFamily::Beta { phi }, Metadata::EstimatedBetaPhi { phi: metadata_phi }) => {
                if phi.to_bits() != metadata_phi.to_bits() {
                    return Err(InvalidLikelihoodScale::new(format!(
                        "Beta family precision {phi:?} disagrees with metadata precision {metadata_phi:?}"
                    )));
                }
                Ok(Resolved::BetaPrecision {
                    precision: positive(*phi, "Beta precision")?,
                    estimated: true,
                })
            }
            // The λ-search freeze form (#2369). Same mirror invariant as the
            // estimated arm — the frozen `phi` is written onto BOTH the family
            // variant and the metadata by `with_beta_phi_frozen_for_search` —
            // but `estimated: false` so the inner per-solve Pearson refresh is
            // gated off and `F(ρ) = REML(ρ, φ_frozen)` is stationary in ρ.
            (ResponseFamily::Beta { phi }, Metadata::FixedBetaPhi { phi: metadata_phi }) => {
                if phi.to_bits() != metadata_phi.to_bits() {
                    return Err(InvalidLikelihoodScale::new(format!(
                        "Beta family precision {phi:?} disagrees with frozen metadata precision {metadata_phi:?}"
                    )));
                }
                Ok(Resolved::BetaPrecision {
                    precision: positive(*phi, "Beta precision")?,
                    estimated: false,
                })
            }
            (ResponseFamily::Beta { .. }, _) => Err(mismatch(
                "matching EstimatedBetaPhi or FixedBetaPhi metadata",
            )),

            (
                ResponseFamily::NegativeBinomial {
                    theta,
                    theta_fixed: false,
                },
                Metadata::EstimatedNegBinTheta {
                    theta: metadata_theta,
                },
            )
            | (
                ResponseFamily::NegativeBinomial {
                    theta,
                    theta_fixed: true,
                },
                Metadata::FixedNegBinTheta {
                    theta: metadata_theta,
                },
            ) => {
                if theta.to_bits() != metadata_theta.to_bits() {
                    return Err(InvalidLikelihoodScale::new(format!(
                        "negative-binomial family theta {theta:?} disagrees with metadata theta {metadata_theta:?}"
                    )));
                }
                Ok(Resolved::NegativeBinomial {
                    theta: positive(*theta, "negative-binomial theta")?,
                    estimated: !matches!(self.scale, Metadata::FixedNegBinTheta { .. }),
                })
            }
            (ResponseFamily::NegativeBinomial { .. }, _) => Err(mismatch(
                "matching EstimatedNegBinTheta/FixedNegBinTheta metadata and ownership flag",
            )),

            (ResponseFamily::RoystonParmar, Metadata::Unspecified) => Ok(Resolved::Unspecified),
            (ResponseFamily::RoystonParmar, _) => {
                Err(mismatch("Unspecified metadata (no scalar GLM scale)"))
            }
        }
    }

    #[inline]
    pub fn resolved_gamma_shape(&self) -> Result<f64, InvalidLikelihoodScale> {
        self.resolved_scale()?.gamma_shape()
    }

    #[inline]
    pub fn resolved_tweedie_phi(&self) -> Result<f64, InvalidLikelihoodScale> {
        self.resolved_scale()?.tweedie_phi()
    }

    #[inline]
    pub fn resolved_dispersion_phi(&self) -> Result<f64, InvalidLikelihoodScale> {
        self.resolved_scale()?.dispersion_phi()
    }

    #[inline]
    pub fn resolved_negbin_theta(&self) -> Result<f64, InvalidLikelihoodScale> {
        self.resolved_scale()?.negative_binomial_theta()
    }

    #[inline]
    pub fn resolved_beta_precision(&self) -> Result<f64, InvalidLikelihoodScale> {
        self.resolved_scale()?.beta_precision()
    }


    #[inline]
    pub fn resolved_gaussian_log_phi(&self) -> Result<f64, InvalidLikelihoodScale> {
        self.resolved_scale()?.gaussian_log_phi()
    }


    #[inline]
    pub fn link_function(&self) -> LinkFunction {
        self.spec.link_function()
    }

    /// Multiplier converting the stored unscaled inverse penalized Hessian
    /// `H⁻¹` into the reported coefficient covariance `Vb = H⁻¹ · scale`.
    ///
    /// # Invariant
    ///
    /// `Vb` is the inverse of the Hessian of the *actual penalized objective the
    /// inner solver minimizes*. The stored Hessian is always assembled as
    /// `H = XᵀWX + S_λ`, with the penalty `S_λ` added **unscaled** (see
    /// `pirls::penalty::add_to_hessian`). Whether `H` is already that true
    /// objective Hessian — and hence whether any post-hoc dispersion multiply is
    /// warranted — is decided entirely by what the IRLS working weight `W`
    /// carries:
    ///
    /// * **Working weight already carries the reciprocal dispersion / full
    ///   Fisher information.** Then `H = Xᵀ(W_sf/φ)X + S_λ` already equals the
    ///   true penalized Hessian (e.g. mgcv's `XᵀW_sfX/φ + S_λ` for Gamma), so
    ///   `Vb = H⁻¹` and the scale is exactly `1.0`. This is the case for Gamma
    ///   (`W = prior·shape = prior/φ`), Tweedie (`W = prior·μ^{2−p}/φ`), Beta
    ///   and Negative-Binomial (the working weight is the complete fixed-scale
    ///   Fisher information), and the fixed-scale exponential families
    ///   Poisson/Binomial (`φ ≡ 1`). Multiplying `H⁻¹` by the dispersion again
    ///   for any of these double-counts it and shrinks every SE by `√dispersion`.
    ///
    /// * **Working weight is scale-free** (`W = priorweights`, the profiled
    ///   Gaussian convention). Then the data term carries an implicit unit scale
    ///   and `H = XᵀPX + S_λ` is the Hessian of `½·(scaled deviance)·σ²⁻¹`
    ///   *without* the `σ²`. The correct covariance restores it:
    ///   `Vb = H⁻¹ · σ̂²`. Only this branch returns a non-unit scale.
    ///
    /// `profiled_gaussian_phi` is the profiled residual variance `σ̂²` and is
    /// consulted **only** for the scale-free profiled-Gaussian branch; every
    /// other family ignores it. This deliberately does NOT touch
    /// `dispersion()` / `dispersion_from_likelihood`, which still report the
    /// response-level observation noise (`1/shape` for Gamma, `1/(1+φ)` for
    /// Beta, …) used by predictive-interval construction — a distinct quantity
    /// from the coefficient-covariance scale defined here.
    #[inline]
    pub fn coefficient_covariance_scale(
        &self,
        profiled_gaussian_phi: f64,
    ) -> Result<f64, InvalidLikelihoodScale> {
        match self.resolved_scale()? {
            // Scale-free working weight: restore the profiled variance.
            ResolvedLikelihoodScale::ProfiledGaussian => {
                if profiled_gaussian_phi.is_finite() && profiled_gaussian_phi >= 0.0 {
                    Ok(profiled_gaussian_phi)
                } else {
                    Err(InvalidLikelihoodScale::new(format!(
                        "profiled Gaussian covariance scale must be finite and non-negative, got {profiled_gaussian_phi:?}"
                    )))
                }
            }
            // Working weight already carries the dispersion / full Fisher
            // information, so the stored H is the true penalized Hessian and no
            // further dispersion multiply is warranted.
            //
            // FixedDispersion covers the explicitly-scaled Gaussian submodel
            // (W·=1/φ above) and Negative-Binomial; the Gamma, Beta and Tweedie
            // variants fold their reciprocal-dispersion / precision / φ into W
            // (Tweedie W = prior·μ^{2−p}/φ, so the SE already scales as √φ); and
            // Unspecified families never expose a separate post-hoc scale.
            ResolvedLikelihoodScale::FixedGaussian { .. }
            | ResolvedLikelihoodScale::Unit
            | ResolvedLikelihoodScale::Gamma { .. }
            | ResolvedLikelihoodScale::BetaPrecision { .. }
            | ResolvedLikelihoodScale::Tweedie { .. }
            // Inverse-Gaussian / non-identity Gaussian fold `1/φ` into
            // `W = prior·h'²/(φ·V)`, exactly like Tweedie.
            | ResolvedLikelihoodScale::Dispersion { .. }
            // Negative-Binomial folds `theta` into the working weight
            // `W = μθ/(θ+μ)` (the full NB2 Fisher information), so the stored
            // `H = XᵀWX + S_λ` is already the true penalized Hessian and the
            // covariance scale is `1.0` (`phi ≡ 1`). The reported SEs respond to
            // the data's overdispersion entirely through that `theta`-dependent
            // weight (issue #802) — multiplying again would double-count it.
            // The same holds verbatim for a user-fixed `theta` (issue #983).
            | ResolvedLikelihoodScale::NegativeBinomial { .. }
            // A family with no GLM dispersion (Royston-Parmar) stores the full
            // observed information of its own likelihood: nothing is profiled out,
            // so there is no post-hoc scale to restore and `H⁻¹` is the covariance
            // (gam#3568).
            | ResolvedLikelihoodScale::Unspecified => Ok(1.0),
        }
    }

    #[inline]
    pub fn gamma_shape(&self) -> Option<f64> {
        self.scale.gamma_shape()
    }

    /// Mutate the Gamma shape parameter in place while preserving the rest of
    /// the spec. The shape only takes effect for Gamma families; for other
    /// families the scale metadata is left untouched.
    #[inline]
    #[must_use]
    pub fn with_gamma_shape(mut self, shape: f64) -> Self {
        self.scale = match self.scale {
            LikelihoodScaleMetadata::FixedGammaShape { .. } => {
                LikelihoodScaleMetadata::FixedGammaShape { shape }
            }
            LikelihoodScaleMetadata::EstimatedGammaShape { .. } => {
                LikelihoodScaleMetadata::EstimatedGammaShape { shape }
            }
            other => match &self.spec.response {
                ResponseFamily::Gamma => LikelihoodScaleMetadata::EstimatedGammaShape { shape },
                _ => other,
            },
        };
        self
    }

    /// Mutate the Beta precision `phi` in place, on BOTH the family variant
    /// (where every PIRLS weight / deviance / log-likelihood expression reads it
    /// via `ResponseFamily::Beta { phi }`) and the scale metadata (the
    /// estimated-vs-fixed contract). No-op for non-Beta families. The inner
    /// solver calls this once per inner solve after a moment estimate of `phi`
    /// from the working residuals, so the IRLS weights `Var(y)=mu(1-mu)/(1+phi)`
    /// reflect the true precision rather than the `phi=1` seed (issue #567).
    #[inline]
    #[must_use]
    pub fn with_beta_phi(mut self, phi: f64) -> Self {
        if let ResponseFamily::Beta { phi: family_phi } = &mut self.spec.response {
            *family_phi = phi;
            self.scale = LikelihoodScaleMetadata::EstimatedBetaPhi { phi };
        }
        self
    }

    /// Set the Student-t scale `σ` and degrees of freedom `ν` on the family
    /// variant, where every PIRLS weight / deviance / log-likelihood expression
    /// reads them. The outer LAML search moves `(log σ, log ν)` and installs
    /// each trial point through this mutator. No-op for non-Student-t families.
    #[inline]
    #[must_use]
    pub fn with_student_t(mut self, sigma: f64, nu: f64) -> Self {
        if let ResponseFamily::StudentT {
            sigma: family_sigma,
            nu: family_nu,
        } = &mut self.spec.response
        {
            *family_sigma = sigma;
            *family_nu = nu;
        }
        self
    }

    /// The Student-t `(σ, ν)` carried on the family variant, validated finite
    /// and positive; `None` for every other family.
    #[inline]
    pub fn student_t_parameters(&self) -> Option<Result<(f64, f64), InvalidLikelihoodScale>> {
        match self.spec.response {
            ResponseFamily::StudentT { sigma, nu } => Some(
                PositiveLikelihoodScale::try_new(sigma, "Student-t scale sigma").and_then(
                    |sigma| {
                        PositiveLikelihoodScale::try_new(nu, "Student-t degrees of freedom nu")
                            .map(|nu| (sigma.value(), nu.value()))
                    },
                ),
            ),
            _ => None,
        }
    }

    /// Mutate the Tweedie dispersion `phi` in place. Unlike Beta, the Tweedie
    /// power `p` (not `phi`) is what is carried on the `ResponseFamily::Tweedie`
    /// variant; the dispersion lives purely in the scale metadata and is read by
    /// the IRLS weight (`prior·μ^{2−p}/phi`) through `fixed_phi()`. So updating
    /// the metadata here is sufficient to thread the estimated `phi` into every
    /// weight / covariance expression. No-op for non-Tweedie families (issue
    /// #771).
    #[inline]
    #[must_use]
    pub fn with_tweedie_phi(mut self, phi: f64) -> Self {
        if matches!(self.spec.response, ResponseFamily::Tweedie { .. }) {
            self.scale = LikelihoodScaleMetadata::EstimatedTweediePhi { phi };
        }
        self
    }

    /// Mutate the jointly estimated exponential-dispersion `phi`
    /// ([`LikelihoodScaleMetadata::EstimatedDispersion`]) in place. No-op for
    /// any other scale, including a user-fixed `phi`.
    #[inline]
    #[must_use]
    pub fn with_dispersion_phi(mut self, phi: f64) -> Self {
        if self.scale.dispersion_phi_is_estimated() {
            self.scale = LikelihoodScaleMetadata::EstimatedDispersion { phi };
        }
        self
    }

    /// Pin the estimated exponential-dispersion `phi` for the λ search: the
    /// `EstimatedDispersion` scale becomes the statistically identical
    /// `FixedDispersion`, closing the per-inner-solve refresh so
    /// `F(ρ) = REML(ρ, φ_frozen)` is stationary in ρ. Same rationale as
    /// [`Self::with_tweedie_phi_frozen_for_search`]; `phi` is refreshed at the
    /// final reported fit. No-op for every other scale.
    #[inline]
    #[must_use]
    pub fn with_dispersion_phi_frozen_for_search(mut self, phi: f64) -> Self {
        if self.scale.dispersion_phi_is_estimated() {
            self.scale = LikelihoodScaleMetadata::FixedDispersion { phi };
        }
        self
    }

    /// Mutate the Negative-Binomial overdispersion `theta` in place, on BOTH the
    /// family variant (where every PIRLS weight / deviance / log-likelihood
    /// expression reads it via `ResponseFamily::NegativeBinomial { theta }`) and
    /// the scale metadata (the estimated-vs-fixed contract). No-op for non-NB
    /// families. The inner solver calls this once per inner solve after a
    /// maximum-likelihood estimate of `theta` from the working residuals, so the
    /// IRLS weight `W = μθ/(θ+μ)` and the variance `Var(y)=mu+mu^2/theta` reflect
    /// the data's overdispersion rather than the seed `theta` (issue #802). This
    /// mirrors `with_beta_phi` exactly — both keep the family variant and the
    /// scale metadata as two synchronized views of one estimated parameter.
    /// No-op for a user-fixed `theta` (`theta_fixed = true` /
    /// `FixedNegBinTheta`, issue #983): the held value is the contract, and
    /// this mutator must never let an estimation path overwrite it — the
    /// PIRLS refresh gate (open only for `EstimatedNegBinTheta`) already skips the
    /// call, this enforces the same invariant at the data itself.
    #[inline]
    #[must_use]
    pub fn with_negbin_theta(mut self, theta: f64) -> Self {
        if let ResponseFamily::NegativeBinomial {
            theta: family_theta,
            theta_fixed,
        } = &mut self.spec.response
            && !*theta_fixed
        {
            *family_theta = theta;
            self.scale = LikelihoodScaleMetadata::EstimatedNegBinTheta { theta };
        }
        self
    }

    /// Produce a copy of this spec with the Tweedie exponential-dispersion
    /// `phi` PINNED at `phi` for the duration of the smoothing-parameter (λ)
    /// search (#1477). Converts an `EstimatedTweediePhi` scale into the
    /// statistically-identical `FixedDispersion` form, which gates off the
    /// per-inner-solve Pearson refresh in
    /// `GamWorkingModel::update_with_curvature` (its guard is
    /// `tweedie_phi_is_estimated()`, which `FixedDispersion` does not satisfy)
    /// while leaving every weight / variance / covariance expression unchanged
    /// (they read `phi` through `fixed_phi()`, which `FixedDispersion` answers
    /// identically).
    ///
    /// Rationale: with `phi` estimated, the inner solver re-derives it from each
    /// outer iterate's *warm-start* η (the Pearson moment estimator
    /// `phî = Σ wᵢ(yᵢ−μᵢ)²/μᵢ^p / n₊`). The Tweedie LAML omits the
    /// `phi`-dependent saddlepoint normalizer `a(y,φ)` from `−ℓ(β̂)` — valid only
    /// when `phi` is fixed across the surface — so a drifting `phi` makes
    /// `F(ρ)` a non-stationary function of ρ that REWARDS dispersion inflation:
    /// driving a double-penalty null-space `λ` up kills a genuinely-supported
    /// linear trend, the residuals grow, the warm-start `phî` rises, and the
    /// `[yθ−κ]/φ` deviance term shrinks with no compensating normalizer penalty,
    /// so the criterion falls and the outer optimizer rails `λ_null` to the box
    /// bound (the #1477 Tweedie double-penalty boundary blow-up). Holding `phi`
    /// fixed across the λ-search makes `F(ρ) = REML(ρ, φ_frozen)` a genuine
    /// stationary function of ρ, exactly as for the Gaussian profiled scale
    /// (whose `(n−Mp)/2·log(2πφ̂)` normalizer is retained) and as mgcv does for
    /// Tweedie. `phi` is still Pearson-refreshed at the single final reported fit
    /// (the `refine_dispersion_at_converged_eta = true` accept-fit). No-op for
    /// non-Tweedie families and for a user-fixed `phi`.
    #[inline]
    #[must_use]
    pub fn with_tweedie_phi_frozen_for_search(mut self, phi: f64) -> Self {
        if matches!(self.spec.response, ResponseFamily::Tweedie { .. })
            && self.scale.tweedie_phi_is_estimated()
        {
            self.scale = LikelihoodScaleMetadata::FixedDispersion { phi };
        }
        self
    }

    /// Produce a copy of this spec with the Negative-Binomial overdispersion
    /// `theta` PINNED at `theta` for the duration of the smoothing-parameter
    /// (λ) search (#1082). Converts an `EstimatedNegBinTheta` spec into the
    /// statistically-identical `FixedNegBinTheta` form (`theta_fixed = true`),
    /// which gates off the per-inner-solve ML refresh in
    /// `GamWorkingModel::update_with_curvature` (its guard admits only
    /// `EstimatedNegBinTheta`).
    ///
    /// Rationale: with θ estimated, the inner solver re-derives θ from each
    /// outer iterate's *warm-start* η, so θ — and hence the NB working response,
    /// deviance and penalty-logdet that feed the REML criterion — drifts every
    /// outer evaluation. The outer optimizer then chases a moving target and the
    /// projected-gradient convergence test never trips, grinding the loop to
    /// `max_iter` (the #1082 negative-binomial tensor timeout). Holding θ fixed
    /// across the λ-search makes the REML objective `F(ρ) = REML(ρ, θ_frozen)` a
    /// genuine stationary function of ρ, so the loop converges in a handful of
    /// iterations — and θ is still ML-refreshed at the single final, reported fit
    /// (the `refine_dispersion_at_converged_eta = true` accept-fit), exactly as
    /// the function-level docs require ("estimate the scale at the converged fit,
    /// not inside the λ search; mgcv likewise"). No-op for non-NB families and
    /// for an already user-fixed θ.
    #[inline]
    #[must_use]
    pub fn with_negbin_theta_frozen_for_search(mut self, theta: f64) -> Self {
        if let ResponseFamily::NegativeBinomial {
            theta: family_theta,
            theta_fixed,
        } = &mut self.spec.response
        {
            *family_theta = theta;
            *theta_fixed = true;
            self.scale = LikelihoodScaleMetadata::FixedNegBinTheta { theta };
        }
        self
    }

    /// Produce a copy of this spec with the Gamma shape `k = 1/φ` PINNED at
    /// `shape` for the duration of the smoothing-parameter (λ) search (#1074).
    /// Converts an `EstimatedGammaShape` scale into the statistically-identical
    /// `FixedGammaShape` form, which gates off the per-inner-solve shape refresh
    /// in `GamWorkingModel::update_with_curvature` (its guard is
    /// `gamma_shape_is_estimated()`, which `FixedGammaShape` does not satisfy)
    /// while leaving every weight / deviance / log-likelihood expression
    /// unchanged (they read the shape through `gamma_shape()` / `fixed_phi()`,
    /// which `FixedGammaShape` answers identically).
    ///
    /// Rationale: with the shape estimated, the inner solver re-derives it from
    /// each outer iterate's *warm-start* η (the converged-η MLE
    /// `k̂` solving `ln k − ψ(k) = mean[y/μ − ln(y/μ) − 1]`). The Gamma working
    /// weight is `W = prior·k` and the omitting-constants log-likelihood is
    /// `ℓ(β̂) = −k·½·D(ρ)` (the `k`-dependent saturated normalizer is dropped,
    /// #359), so a `k` that swings 2×↔ with the warm-start η makes BOTH the
    /// likelihood-curvature `H = k·XᵀX + λS` and the data-fit term `k·½D` jump
    /// discontinuously with ρ — the REML criterion `V(ρ)` develops deterministic
    /// spikes between the smooth basin floors (e.g. a flat warm-start η at a
    /// just-rejected over-smoothed trial gives `k≈2.3`, the fitted-surface η at
    /// the neighbor gives `k≈4.7`, doubling `−ℓ` with β̂ essentially unchanged).
    /// The analytic outer gradient holds `k` fixed, so it can never agree with
    /// the realized cost's `k(ρ)` motion: the projected gradient floors at
    /// `O(|∂k/∂ρ|·½D)` and the ARC descent stalls on a weakly-identified valley,
    /// railing `λ` to the over-smoothed corner (the #1074 te/Gamma tensor
    /// under-recovery). Holding `k` fixed across the λ-search makes
    /// `F(ρ) = REML(ρ, k_frozen)` a genuine stationary function of ρ, exactly as
    /// the sibling Tweedie-φ (#1477) and NB-θ (#1082) freezes do, and as mgcv
    /// does (it fixes the scale across the smoothness search for the scale-free
    /// Gamma mean). `k` is still ML-refreshed at the single final reported fit
    /// (the `refine_dispersion_at_converged_eta = true` accept-fit), so the
    /// reported dispersion / SEs remain the converged-η estimate. No-op for
    /// non-Gamma families and for a user-fixed shape.
    #[inline]
    #[must_use]
    pub fn with_gamma_shape_frozen_for_search(mut self, shape: f64) -> Self {
        if matches!(self.spec.response, ResponseFamily::Gamma)
            && self.scale.gamma_shape_is_estimated()
        {
            self.scale = LikelihoodScaleMetadata::FixedGammaShape { shape };
        }
        self
    }

    /// Produce a copy of this spec with the Beta-regression precision `phi`
    /// PINNED at `phi` for the duration of the smoothing-parameter (λ) search
    /// (#2369). Converts an `EstimatedBetaPhi` scale into the
    /// statistically-identical `FixedBetaPhi` form, which gates off the
    /// per-inner-solve Pearson refresh in
    /// `GamWorkingModel::update_with_curvature` (its guard is
    /// `beta_phi_is_estimated()`, which `FixedBetaPhi` does not satisfy) while
    /// leaving every weight / deviance / mean-score / log-likelihood expression
    /// unchanged (they read `phi` through the `Beta { phi }` family variant and
    /// `fixed_phi()`, which `FixedBetaPhi` answers identically). Both the family
    /// variant and the metadata are set to the frozen value so the
    /// `resolved_scale` mirror invariant holds.
    ///
    /// Rationale: with `phi` estimated, the inner solver re-derives it from each
    /// outer iterate's *warm-start* η via the Pearson moment estimator
    /// `1+phî = Σw / Σ w·(y−μ)²/(μ(1−μ))`. Unlike a canonical-link GLM the Beta
    /// precision does NOT factor out of the mean: the β score is
    /// `∂ℓ/∂β = phi·Σ xᵢ(y*ᵢ − μ*ᵢ)` with `μ*ᵢ = ψ(μᵢφ) − ψ((1−μᵢ)φ)`, so a
    /// `phi` that swings with the warm-start η makes BOTH the mean fit β̂(ρ) and
    /// the REML data-fit / log-det terms jump with ρ. The analytic outer
    /// gradient holds `phi` fixed, so it can never agree with the realized
    /// cost's `phi(ρ)` motion: the projected gradient floors above tolerance and
    /// the outer optimizer refuses ("NOT STATIONARY"), exactly as the sibling
    /// Gamma-shape (#1074), Tweedie-φ (#1477) and NB-θ (#1082) freezes document.
    /// Holding `phi` fixed across the λ-search makes `F(ρ) = REML(ρ, φ_frozen)`
    /// a genuine stationary function of ρ. `phi` is still Pearson-refreshed at
    /// the single final reported fit (the
    /// `refine_dispersion_at_converged_eta = true` accept-fit), so the reported
    /// precision / SEs remain the converged-η estimate. No-op for non-Beta
    /// families and for an already-fixed `phi`.
    #[inline]
    #[must_use]
    pub fn with_beta_phi_frozen_for_search(mut self, phi: f64) -> Self {
        if let ResponseFamily::Beta { phi: family_phi } = &mut self.spec.response
            && self.scale.beta_phi_is_estimated()
        {
            *family_phi = phi;
            self.scale = LikelihoodScaleMetadata::FixedBetaPhi { phi };
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr1;

    /// Unit prior weights for `y`: every row enters the likelihood.
    fn unit_weights(y: &Array1<f64>) -> Array1<f64> {
        Array1::ones(y.len())
    }

    #[test]
    fn the_same_gamma_family_answers_the_wald_scale_question_by_its_shape_ownership() {
        // The divergence this predicate exists to remove (#2470). Both fits are
        // `ResponseFamily::Gamma` with the SAME shape, so a family-name test
        // cannot separate them — yet one estimated that shape from the data and
        // the other was handed it. Only the scale metadata knows.
        assert!(
            LikelihoodScaleMetadata::EstimatedGammaShape { shape: 2.5 }
                .wald_scale_is_estimated()
        );
        assert!(
            !LikelihoodScaleMetadata::FixedGammaShape { shape: 2.5 }.wald_scale_is_estimated()
        );
    }

    #[test]
    fn an_estimated_dispersion_is_the_one_that_multiplies_the_covariance() {
        // `φ̂` is refreshed from this fit's own residuals and multiplies `Vb`.
        for scale in [
            LikelihoodScaleMetadata::ProfiledGaussian,
            LikelihoodScaleMetadata::EstimatedGammaShape { shape: 3.0 },
            LikelihoodScaleMetadata::EstimatedBetaPhi { phi: 4.0 },
            LikelihoodScaleMetadata::EstimatedTweediePhi { phi: 0.75 },
        ] {
            assert!(
                scale.wald_scale_is_estimated(),
                "{scale:?} carries a dispersion estimated from the fit's residuals"
            );
        }
        // Caller-supplied, or frozen for the λ search: no estimation variance.
        for scale in [
            LikelihoodScaleMetadata::FixedDispersion { phi: 1.5 },
            LikelihoodScaleMetadata::FixedGammaShape { shape: 3.0 },
            LikelihoodScaleMetadata::FixedBetaPhi { phi: 4.0 },
            LikelihoodScaleMetadata::Unspecified,
        ] {
            assert!(
                !scale.wald_scale_is_estimated(),
                "{scale:?} carries no dispersion estimated from the fit's residuals"
            );
        }
    }

    #[test]
    fn estimating_negative_binomial_theta_does_not_make_the_covariance_scale_estimated() {
        // `θ` is a variance-FUNCTION parameter, not a scale multiply: NB's
        // dispersion is `φ ≡ 1`, which `fixed_phi` already states. Reading
        // "Estimated…" in the variant name as "the scale was estimated" would
        // spend denominator degrees of freedom on a `φ` that was never fit.
        for scale in [
            LikelihoodScaleMetadata::EstimatedNegBinTheta { theta: 2.0 },
            LikelihoodScaleMetadata::FixedNegBinTheta { theta: 2.0 },
        ] {
            assert_eq!(scale.fixed_phi(), Some(1.0));
            assert!(!scale.wald_scale_is_estimated(), "{scale:?}");
        }
    }

    // -----------------------------------------------------------------------
    // CoefficientGroupPrior::validate
    // -----------------------------------------------------------------------

    #[test]
    fn prior_flat_always_ok() {
        assert!(CoefficientGroupPrior::Flat.validate("ctx").is_ok());
    }

    #[test]
    fn prior_normal_log_precision_valid() {
        assert!(
            CoefficientGroupPrior::NormalLogPrecision { mean: 0.0, sd: 1.0 }
                .validate("ctx")
                .is_ok()
        );
    }

    #[test]
    fn prior_normal_log_precision_infinite_mean_errors() {
        assert!(
            CoefficientGroupPrior::NormalLogPrecision {
                mean: f64::INFINITY,
                sd: 1.0
            }
            .validate("ctx")
            .is_err()
        );
    }

    #[test]
    fn prior_normal_log_precision_zero_sd_errors() {
        assert!(
            CoefficientGroupPrior::NormalLogPrecision { mean: 0.0, sd: 0.0 }
                .validate("ctx")
                .is_err()
        );
    }

    #[test]
    fn prior_normal_log_precision_negative_sd_errors() {
        assert!(
            CoefficientGroupPrior::NormalLogPrecision {
                mean: 0.0,
                sd: -1.0
            }
            .validate("ctx")
            .is_err()
        );
    }

    #[test]
    fn prior_gamma_precision_valid() {
        assert!(
            CoefficientGroupPrior::GammaPrecision {
                shape: 1.0,
                rate: 0.0
            }
            .validate("ctx")
            .is_ok()
        );
    }

    #[test]
    fn prior_gamma_precision_zero_shape_errors() {
        assert!(
            CoefficientGroupPrior::GammaPrecision {
                shape: 0.0,
                rate: 1.0
            }
            .validate("ctx")
            .is_err()
        );
    }

    #[test]
    fn prior_gamma_precision_negative_rate_errors() {
        assert!(
            CoefficientGroupPrior::GammaPrecision {
                shape: 1.0,
                rate: -0.1
            }
            .validate("ctx")
            .is_err()
        );
    }

    #[test]
    fn prior_penalized_complexity_valid() {
        assert!(
            CoefficientGroupPrior::PenalizedComplexity {
                upper: 1.0,
                tail_prob: 0.05
            }
            .validate("ctx")
            .is_ok()
        );
    }

    #[test]
    fn prior_penalized_complexity_zero_upper_errors() {
        assert!(
            CoefficientGroupPrior::PenalizedComplexity {
                upper: 0.0,
                tail_prob: 0.05
            }
            .validate("ctx")
            .is_err()
        );
    }

    #[test]
    fn prior_penalized_complexity_tail_prob_zero_errors() {
        assert!(
            CoefficientGroupPrior::PenalizedComplexity {
                upper: 1.0,
                tail_prob: 0.0
            }
            .validate("ctx")
            .is_err()
        );
    }

    #[test]
    fn prior_penalized_complexity_tail_prob_one_errors() {
        assert!(
            CoefficientGroupPrior::PenalizedComplexity {
                upper: 1.0,
                tail_prob: 1.0
            }
            .validate("ctx")
            .is_err()
        );
    }

    // -----------------------------------------------------------------------
    // LatentCLogLogState::new
    // -----------------------------------------------------------------------

    #[test]
    fn latent_cloglog_zero_sd_ok() {
        assert!(LatentCLogLogState::new(0.0).is_ok());
    }

    #[test]
    fn latent_cloglog_positive_sd_ok() {
        assert!(LatentCLogLogState::new(1.5).is_ok());
    }

    #[test]
    fn latent_cloglog_negative_sd_errors() {
        assert!(LatentCLogLogState::new(-0.1).is_err());
    }

    #[test]
    fn latent_cloglog_infinite_sd_errors() {
        assert!(LatentCLogLogState::new(f64::INFINITY).is_err());
    }

    #[test]
    fn latent_cloglog_nan_errors() {
        assert!(LatentCLogLogState::new(f64::NAN).is_err());
    }

    // -----------------------------------------------------------------------
    // WigglePenaltyConfig::cubic_triple_operator_default
    // -----------------------------------------------------------------------

    #[test]
    fn wiggle_penalty_default_fields() {
        let cfg = WigglePenaltyConfig::cubic_triple_operator_default();
        assert_eq!(cfg.degree, 3);
        assert_eq!(cfg.num_internal_knots, 8);
        assert_eq!(cfg.penalty_orders, vec![1, 2, 3]);
        assert!(cfg.double_penalty);
        assert!((cfg.monotonicity_eps - 1e-4).abs() < 1e-15);
    }

    // -----------------------------------------------------------------------
    // is_valid_tweedie_power
    // -----------------------------------------------------------------------

    #[test]
    fn tweedie_power_valid_interior() {
        assert!(is_valid_tweedie_power(1.5));
        assert!(is_valid_tweedie_power(1.1));
        assert!(is_valid_tweedie_power(1.9));
    }

    #[test]
    fn tweedie_power_boundaries_invalid() {
        assert!(!is_valid_tweedie_power(1.0));
        assert!(!is_valid_tweedie_power(2.0));
    }

    #[test]
    fn tweedie_power_outside_interval_invalid() {
        assert!(!is_valid_tweedie_power(0.5));
        assert!(!is_valid_tweedie_power(2.5));
        assert!(!is_valid_tweedie_power(-1.0));
        assert!(!is_valid_tweedie_power(f64::INFINITY));
    }

    // -----------------------------------------------------------------------
    // StandardLink <-> LinkFunction conversions
    // -----------------------------------------------------------------------

    #[test]
    fn standard_link_roundtrip_to_link_function() {
        assert_eq!(StandardLink::Logit.as_link_function(), LinkFunction::Logit);
        assert_eq!(
            StandardLink::Probit.as_link_function(),
            LinkFunction::Probit
        );
        assert_eq!(
            StandardLink::CLogLog.as_link_function(),
            LinkFunction::CLogLog
        );
        assert_eq!(
            StandardLink::Identity.as_link_function(),
            LinkFunction::Identity
        );
        assert_eq!(StandardLink::Log.as_link_function(), LinkFunction::Log);
    }

    #[test]
    fn standard_link_from_link_function_state_bearing_errors() {
        assert!(StandardLink::try_from(LinkFunction::Sas).is_err());
        assert!(StandardLink::try_from(LinkFunction::BetaLogistic).is_err());
    }

    #[test]
    fn standard_link_from_link_function_standard_ok() {
        assert_eq!(
            StandardLink::try_from(LinkFunction::Logit),
            Ok(StandardLink::Logit)
        );
        assert_eq!(
            StandardLink::try_from(LinkFunction::Log),
            Ok(StandardLink::Log)
        );
    }

    // -----------------------------------------------------------------------
    // LikelihoodSpec: legal-cell matrix
    // -----------------------------------------------------------------------

    #[test]
    fn legal_cells_accepted() {
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Identity)
            )
            .is_ok()
        );
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Poisson,
                InverseLink::Standard(StandardLink::Log)
            )
            .is_ok()
        );
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Gamma,
                InverseLink::Standard(StandardLink::Log)
            )
            .is_ok()
        );
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Beta { phi: 1.0 },
                InverseLink::Standard(StandardLink::Logit)
            )
            .is_ok()
        );
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Logit)
            )
            .is_ok()
        );
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Probit)
            )
            .is_ok()
        );
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::CLogLog)
            )
            .is_ok()
        );
    }

    #[test]
    fn illegal_cells_rejected() {
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Logit)
            )
            .is_err()
        );
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Identity)
            )
            .is_err()
        );
        for link in [StandardLink::Sqrt, StandardLink::Inverse, StandardLink::InverseSquared] {
            assert!(
                LikelihoodSpec::try_new(ResponseFamily::Binomial, InverseLink::Standard(link))
                    .is_err()
            );
        }
        assert!(
            LikelihoodSpec::try_new(
                ResponseFamily::Tweedie { p: 1.5 },
                InverseLink::Standard(StandardLink::Identity)
            )
            .is_err()
        );
    }

    #[test]
    fn linear_probability_cell_is_rejected_with_the_gaussian_spelling() {
        let message = LikelihoodSpec::try_new(
            ResponseFamily::Binomial,
            InverseLink::Standard(StandardLink::Identity),
        )
        .unwrap_err()
        .to_string();
        assert!(
            message.contains(
                "a linear probability GAM is a Gaussian model and should be spelled as one"
            ),
            "{message}"
        );
    }

    #[test]
    fn noncanonical_cells_are_legal_and_carry_their_feasibility_set() {
        use EtaFeasibility as F;
        use ResponseFamily as R;
        use StandardLink as L;
        let cases = [
            (R::Poisson, L::Identity, F::Positive, Some(GenericEdmCell::PoissonIdentity)),
            (R::Poisson, L::Sqrt, F::Positive, Some(GenericEdmCell::PoissonSqrt)),
            (R::Gaussian, L::Log, F::Unrestricted, Some(GenericEdmCell::GaussianLog)),
            (R::Gaussian, L::Identity, F::Unrestricted, None),
            (R::Gamma, L::Inverse, F::Positive, None),
            (R::Gamma, L::Identity, F::Positive, Some(GenericEdmCell::GammaIdentity)),
            (R::InverseGaussian, L::Inverse, F::Positive, Some(GenericEdmCell::InverseGaussianInverse)),
            (R::Binomial, L::Log, F::Negative, Some(GenericEdmCell::BinomialLog)),
            (R::Binomial, L::Logit, F::Unrestricted, None),
        ];
        for (response, link, feasibility, cell) in cases {
            let spec = LikelihoodSpec::try_new(response, InverseLink::Standard(link))
                .expect("support-based legality admits the cell");
            assert_eq!(spec.eta_feasibility(), feasibility, "{}", spec.name());
            assert_eq!(spec.generic_edm_cell(), cell, "{}", spec.name());
        }
        let binomial_log = LikelihoodSpec::try_new(
            ResponseFamily::Binomial,
            InverseLink::Standard(StandardLink::Log),
        )
        .unwrap();
        assert_eq!(binomial_log.name(), "binomial-log");
        assert!(binomial_log.is_binomial());
        assert!(!binomial_log.supports_firth());
        assert!(F::Negative.admits(-1e-300) && !F::Negative.admits(0.0));
        assert!(F::Positive.admits(1e-300) && !F::Positive.admits(0.0));
        assert!(!F::Unrestricted.admits(f64::NAN));
    }

    // -----------------------------------------------------------------------
    // ResponseFamily::infer_from_response
    // -----------------------------------------------------------------------

    #[test]
    fn infer_binary_kind_gives_binomial() {
        let y = arr1(&[0.0_f64, 1.0]);
        let result = ResponseFamily::infer_from_response(y.view(), ResponseColumnKind::Binary);
        assert!(matches!(result, Ok(ResponseFamily::Binomial)));
    }

    #[test]
    fn infer_two_level_categorical_kind_gives_binomial() {
        let y = arr1(&[0.0_f64, 1.0, 1.0]);
        let result = ResponseFamily::infer_from_response(
            y.view(),
            ResponseColumnKind::Categorical {
                levels: vec!["yes".to_string(), "no".to_string()],
            },
        );
        assert!(matches!(result, Ok(ResponseFamily::Binomial)));
    }

    #[test]
    fn infer_categorical_kind_with_other_level_counts_refuses() {
        for levels in [vec!["a"], vec!["a", "b", "c"]] {
            let y = arr1(&vec![0.0_f64; levels.len()]);
            let levels: Vec<String> = levels.into_iter().map(str::to_string).collect();
            let count = levels.len();
            let refusal = ResponseFamily::infer_from_response(
                y.view(),
                ResponseColumnKind::Categorical { levels },
            )
            .expect_err("only a two-level label column infers a family");
            let message = refusal.message_for("y");
            assert!(
                message.contains(&format!("holds {count} distinct non-numeric")),
                "{message}"
            );
        }
    }

    #[test]
    fn infer_numeric_binary_values_gives_binomial() {
        let y = arr1(&[0.0_f64, 1.0, 0.0, 1.0, 0.0]);
        let result = ResponseFamily::infer_from_response(y.view(), ResponseColumnKind::Numeric);
        assert!(matches!(result, Ok(ResponseFamily::Binomial)));
    }

    #[test]
    fn infer_numeric_count_values_gives_poisson() {
        let y = arr1(&[0.0_f64, 1.0, 2.0, 3.0, 5.0]);
        let result = ResponseFamily::infer_from_response(y.view(), ResponseColumnKind::Numeric);
        assert!(matches!(result, Ok(ResponseFamily::Poisson)));
    }

    #[test]
    fn infer_numeric_fractional_gives_gaussian() {
        let y = arr1(&[1.5_f64, 2.3, 3.7]);
        let result = ResponseFamily::infer_from_response(y.view(), ResponseColumnKind::Numeric);
        assert!(matches!(result, Ok(ResponseFamily::Gaussian)));
    }

    #[test]
    fn infer_numeric_negative_gives_gaussian() {
        let y = arr1(&[-1.0_f64, 0.0, 1.0]);
        let result = ResponseFamily::infer_from_response(y.view(), ResponseColumnKind::Numeric);
        assert!(matches!(result, Ok(ResponseFamily::Gaussian)));
    }

    #[test]
    fn infer_numeric_value_one_ulp_below_one_is_not_binary() {
        let y = arr1(&[0.0_f64, 1.0 - f64::EPSILON / 2.0]);
        let result = ResponseFamily::infer_from_response(y.view(), ResponseColumnKind::Numeric);
        assert!(matches!(result, Ok(ResponseFamily::Gaussian)));
    }

    #[test]
    fn binomial_response_one_ulp_from_all_ones_is_not_saturated() {
        let saturated = arr1(&[1.0_f64, 1.0, 1.0]);
        assert!(matches!(
            ResponseFamily::Binomial.validate_response_degeneracy(saturated.view(), unit_weights(&saturated).view()),
            Err(ResponseDegeneracy {
                kind: ResponseDegeneracyKind::BinomialAllOnes,
                ..
            })
        ));
        let soft = arr1(&[1.0_f64, 1.0 - f64::EPSILON / 2.0, 1.0]);
        assert!(
            ResponseFamily::Binomial
                .validate_response_degeneracy(soft.view(), unit_weights(&soft).view())
                .is_ok()
        );
    }

    // -----------------------------------------------------------------------
    // ResponseFamily::validate_response_support
    // -----------------------------------------------------------------------

    #[test]
    fn gaussian_support_accepts_any_finite() {
        let y = arr1(&[-100.0_f64, 0.0, 100.0]);
        assert!(
            ResponseFamily::Gaussian
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn gamma_support_rejects_zero() {
        let y = arr1(&[0.0_f64, 1.0, 2.0]);
        assert!(
            ResponseFamily::Gamma
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_err()
        );
    }

    #[test]
    fn gamma_support_rejects_negative() {
        let y = arr1(&[-1.0_f64, 1.0]);
        assert!(
            ResponseFamily::Gamma
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_err()
        );
    }

    #[test]
    fn gamma_support_accepts_positive() {
        let y = arr1(&[0.1_f64, 1.0, 100.0]);
        assert!(
            ResponseFamily::Gamma
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn binomial_support_accepts_fractional_proportions() {
        let y = arr1(&[0.0_f64, 0.5, 1.0]);
        assert!(
            ResponseFamily::Binomial
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn binomial_support_rejects_values_outside_unit_interval() {
        let y = arr1(&[0.0_f64, -0.1, 1.1]);
        assert!(
            ResponseFamily::Binomial
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_err()
        );
    }

    #[test]
    fn binomial_support_accepts_binary() {
        let y = arr1(&[0.0_f64, 1.0, 0.0, 1.0]);
        assert!(
            ResponseFamily::Binomial
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn poisson_support_rejects_negative() {
        let y = arr1(&[-1.0_f64, 0.0, 1.0]);
        assert!(
            ResponseFamily::Poisson
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_err()
        );
    }

    #[test]
    fn poisson_support_accepts_nonneg() {
        let y = arr1(&[0.0_f64, 1.0, 2.0, 10.0]);
        assert!(
            ResponseFamily::Poisson
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn beta_support_rejects_zero_boundary() {
        let y = arr1(&[0.0_f64, 0.5]);
        assert!(
            ResponseFamily::Beta { phi: 1.0 }
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_err()
        );
    }

    #[test]
    fn beta_support_rejects_one_boundary() {
        let y = arr1(&[0.5_f64, 1.0]);
        assert!(
            ResponseFamily::Beta { phi: 1.0 }
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_err()
        );
    }

    #[test]
    fn beta_support_accepts_open_interval() {
        let y = arr1(&[0.1_f64, 0.5, 0.9]);
        assert!(
            ResponseFamily::Beta { phi: 1.0 }
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn count_support_rejects_non_integer_values() {
        let y = arr1(&[0.0_f64, 1.0, 2.5, 4.0]);
        let err = ResponseFamily::NegativeBinomial {
            theta: 1.0,
            theta_fixed: true,
        }
        .validate_response_support(y.view(), unit_weights(&y).view())
        .expect_err("a non-integer count is outside the negative-binomial support");
        assert_eq!(err.offending, vec![(2, 2.5)]);
        let msg = err.message_for("count");
        assert!(msg.contains("tweedie"), "message: {msg}");
        assert!(msg.contains("poisson"), "message: {msg}");
    }

    /// gam#4572: Poisson's support is the finite non-negative reals; a
    /// non-integer response is evaluated through the `ln Γ(y+1)` continuation.
    /// A negative value is still outside it.
    #[test]
    fn poisson_support_is_the_non_negative_reals_4572() {
        let y = arr1(&[0.0_f64, 1.0, 2.5, 4.0]);
        assert!(
            ResponseFamily::Poisson
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_ok()
        );
        let bad = arr1(&[0.0_f64, -0.5, 3.0]);
        let err = ResponseFamily::Poisson
            .validate_response_support(bad.view(), unit_weights(&bad).view())
            .expect_err("a negative response is outside the Poisson support");
        assert_eq!(err.offending, vec![(1, -0.5)]);
    }

    #[test]
    fn tweedie_support_accepts_non_integer_non_negative_values() {
        let y = arr1(&[0.0_f64, 0.25, 2.5]);
        assert!(
            ResponseFamily::Tweedie { p: 1.5 }
                .validate_response_support(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn support_is_judged_over_positive_weight_rows_only() {
        // Zero weight is the excluded-row convention: an out-of-support value
        // in an excluded row never enters the likelihood.
        let y = arr1(&[0.0_f64, 1.0, 2.0]);
        let excluded = arr1(&[0.0_f64, 1.0, 1.0]);
        assert!(
            ResponseFamily::Gamma
                .validate_response_support(y.view(), excluded.view())
                .is_ok()
        );
        let included = arr1(&[0.5_f64, 1.0, 1.0]);
        assert!(
            ResponseFamily::Gamma
                .validate_response_support(y.view(), included.view())
                .is_err()
        );
    }

    // -----------------------------------------------------------------------
    // ResponseFamily::validate_response_degeneracy
    // -----------------------------------------------------------------------

    #[test]
    fn binomial_degeneracy_all_zeros_errors() {
        let y = arr1(&[0.0_f64, 0.0, 0.0]);
        assert!(
            ResponseFamily::Binomial
                .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                .is_err()
        );
    }

    #[test]
    fn binomial_degeneracy_all_ones_errors() {
        let y = arr1(&[1.0_f64, 1.0, 1.0]);
        assert!(
            ResponseFamily::Binomial
                .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                .is_err()
        );
    }

    #[test]
    fn binomial_degeneracy_mixed_ok() {
        let y = arr1(&[0.0_f64, 1.0, 0.0]);
        assert!(
            ResponseFamily::Binomial
                .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn binomial_degeneracy_fractional_proportions_ok() {
        let y = arr1(&[0.0_f64, 0.5, 0.75]);
        assert!(
            ResponseFamily::Binomial
                .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn poisson_degeneracy_all_zeros_errors() {
        let y = arr1(&[0.0_f64, 0.0, 0.0]);
        let error = ResponseFamily::Poisson
            .validate_response_degeneracy(y.view(), unit_weights(&y).view())
            .expect_err("an all-zero Poisson response has no finite log-rate optimum");
        assert!(matches!(
            error.kind,
            ResponseDegeneracyKind::PoissonAllZeros
        ));
        assert!(
            error
                .message_for("count")
                .contains("at least one positive count")
        );
    }

    #[test]
    fn negative_binomial_degeneracy_all_zeros_errors() {
        let y = arr1(&[0.0_f64, 0.0, 0.0]);
        let family = ResponseFamily::NegativeBinomial {
            theta: 1.0,
            theta_fixed: true,
        };
        let error = family
            .validate_response_degeneracy(y.view(), unit_weights(&y).view())
            .expect_err("an all-zero negative-binomial response has no finite log-rate optimum");
        assert!(matches!(
            error.kind,
            ResponseDegeneracyKind::NegativeBinomialAllZeros
        ));
    }

    #[test]
    fn count_degeneracy_with_positive_event_is_valid() {
        let y = arr1(&[0.0_f64, 0.0, 2.0]);
        assert!(
            ResponseFamily::Poisson
                .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                .is_ok()
        );
        assert!(
            ResponseFamily::NegativeBinomial {
                theta: 1.0,
                theta_fixed: true,
            }
            .validate_response_degeneracy(y.view(), unit_weights(&y).view())
            .is_ok()
        );
    }

    #[test]
    fn gaussian_degeneracy_exactly_constant_ok() {
        // A *genuinely* zero-variance response — every value bit-for-bit
        // identical — is the well-posed constant limit: the fit collapses
        // to the constant (intercept = the shared value, smooths shrunk to
        // zero) through the deterministic zero-dispersion fit (#1856).
        let y = arr1(&[1.0_f64, 1.0, 1.0]);
        assert!(
            ResponseFamily::Gaussian
                .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn gaussian_degeneracy_has_no_absolute_spread_floor() {
        // The Gaussian REML criterion is equivariant under `y -> c*y`, so the
        // same relative pattern is accepted at every scale; the retired #332
        // floor refused the 1e-13 copy of data it accepted at unit scale.
        for scale in [1.0e-300_f64, 1.0e-13, 1.0, 1.0e13, 1.0e300] {
            let y = arr1(&[5.0_f64, 5.1, 4.9, 5.2, 4.8]).mapv(|v| v * scale);
            assert!(
                ResponseFamily::Gaussian
                    .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                    .is_ok(),
                "scale {scale:e}"
            );
        }
    }

    #[test]
    fn gaussian_degeneracy_well_conditioned_ok() {
        // A genuinely varying response (sd ~ O(1)) is never tripped.
        let y = arr1(&[-2.0_f64, 0.5, 1.7, 3.0, -1.1, 2.2]);
        assert!(
            ResponseFamily::Gaussian
                .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                .is_ok()
        );
    }

    #[test]
    fn degeneracy_is_judged_over_positive_weight_rows_only() {
        // The only 0 sits in an excluded (zero-weight) row, so the rows that
        // enter the likelihood are all ones: the saturated logit is +inf.
        let y = arr1(&[1.0_f64, 0.0, 1.0, 1.0]);
        let w = arr1(&[1.0_f64, 0.0, 2.0, 1.0]);
        assert!(matches!(
            ResponseFamily::Binomial.validate_response_degeneracy(y.view(), w.view()),
            Err(ResponseDegeneracy {
                kind: ResponseDegeneracyKind::BinomialAllOnes,
                ..
            })
        ));
        // Likewise a single positive count in an excluded row leaves no
        // positive count in the likelihood.
        let y = arr1(&[0.0_f64, 3.0, 0.0]);
        let w = arr1(&[1.0_f64, 0.0, 1.0]);
        assert!(matches!(
            ResponseFamily::Poisson.validate_response_degeneracy(y.view(), w.view()),
            Err(ResponseDegeneracy {
                kind: ResponseDegeneracyKind::PoissonAllZeros,
                ..
            })
        ));
    }

    // -----------------------------------------------------------------------
    // ResponseFamily::mean_clamp_bounds
    // -----------------------------------------------------------------------

    #[test]
    fn mean_clamp_bounds_binomial_unit_interval() {
        assert_eq!(
            ResponseFamily::Binomial.mean_clamp_bounds(),
            Some((0.0, 1.0))
        );
    }

    /// A Beta mean interval is clamped to the same closed unit interval as a
    /// Binomial one: the clamp bounds reported endpoints and takes no logit.
    #[test]
    fn mean_clamp_bounds_beta_is_the_closed_unit_interval() {
        assert_eq!(
            ResponseFamily::Beta { phi: 2.0 }.mean_clamp_bounds(),
            Some((0.0, 1.0))
        );
    }

    #[test]
    fn mean_clamp_bounds_gaussian_none() {
        assert_eq!(ResponseFamily::Gaussian.mean_clamp_bounds(), None);
    }

    #[test]
    fn mean_clamp_bounds_poisson_none() {
        assert_eq!(ResponseFamily::Poisson.mean_clamp_bounds(), None);
    }

    // -----------------------------------------------------------------------
    // ResponseSupportViolation::message_for
    // -----------------------------------------------------------------------

    #[test]
    fn violation_message_names_column() {
        let y = arr1(&[-1.0_f64]);
        let err = ResponseFamily::Gamma
            .validate_response_support(y.view(), unit_weights(&y).view())
            .unwrap_err();
        let msg = err.message_for("my_column");
        assert!(msg.contains("my_column"), "message: {msg}");
        assert!(msg.contains("Gamma"), "message: {msg}");
    }

    #[test]
    fn violation_message_reports_first_offending_row_one_based() {
        let y = arr1(&[0.0_f64, 1.0, 0.0, 0.5, 2.0]);
        let err = ResponseFamily::Binomial
            .validate_response_support(y.view(), unit_weights(&y).view())
            .unwrap_err();
        let msg = err.message_for("y");
        assert!(msg.starts_with("column 'y' "), "message: {msg}");
        assert!(msg.contains("Binomial family"), "message: {msg}");
        assert!(
            msg.contains("first offending row 5 has value 2"),
            "message: {msg}"
        );
    }

    // -----------------------------------------------------------------------
    // inverse_link_to_binomial_spec
    // -----------------------------------------------------------------------

    #[test]
    fn binomial_spec_from_logit_link_ok() {
        let link = InverseLink::Standard(StandardLink::Logit);
        assert!(inverse_link_to_binomial_spec(&link).is_ok());
    }

    #[test]
    fn binomial_spec_from_log_link_errors() {
        let link = InverseLink::Standard(StandardLink::Log);
        assert!(inverse_link_to_binomial_spec(&link).is_err());
    }

    #[test]
    fn binomial_spec_from_identity_link_errors() {
        let link = InverseLink::Standard(StandardLink::Identity);
        assert!(inverse_link_to_binomial_spec(&link).is_err());
    }

    // -----------------------------------------------------------------------
    // FamilySpecKind::name / pretty_name
    // -----------------------------------------------------------------------

    #[test]
    fn family_spec_kind_name_non_binomial_variants() {
        assert_eq!(FamilySpecKind::GaussianIdentity.name(), "gaussian");
        assert_eq!(FamilySpecKind::PoissonLog.name(), "poisson-log");
        assert_eq!(FamilySpecKind::GammaLog.name(), "gamma-log");
        assert_eq!(FamilySpecKind::TweedieLog { p: 1.5 }.name(), "tweedie-log");
        assert_eq!(
            FamilySpecKind::NegativeBinomialLog { theta: 2.0 }.name(),
            "negative-binomial-log"
        );
        assert_eq!(
            FamilySpecKind::BetaLogit { phi: 5.0 }.name(),
            "beta-regression-logit"
        );
        assert_eq!(FamilySpecKind::RoystonParmar.name(), "royston-parmar");
    }

    #[test]
    fn family_spec_kind_name_binomial_variants() {
        assert_eq!(FamilySpecKind::BinomialLogit.name(), "binomial-logit");
        assert_eq!(FamilySpecKind::BinomialProbit.name(), "binomial-probit");
        assert_eq!(FamilySpecKind::BinomialCLogLog.name(), "binomial-cloglog");
    }

    #[test]
    fn family_spec_kind_pretty_name_gaussian() {
        assert_eq!(
            FamilySpecKind::GaussianIdentity.pretty_name(),
            "Gaussian Identity"
        );
    }

    #[test]
    fn family_spec_kind_pretty_name_binomial_logit() {
        assert_eq!(
            FamilySpecKind::BinomialLogit.pretty_name(),
            "Binomial Logit"
        );
    }

    // -----------------------------------------------------------------------
    // FamilySpecKind::is_binomial and companions
    // -----------------------------------------------------------------------

    #[test]
    fn is_binomial_true_for_all_binomial_variants() {
        assert!(FamilySpecKind::BinomialLogit.is_binomial());
        assert!(FamilySpecKind::BinomialProbit.is_binomial());
        assert!(FamilySpecKind::BinomialCLogLog.is_binomial());
    }

    #[test]
    fn is_binomial_false_for_non_binomial_variants() {
        assert!(!FamilySpecKind::GaussianIdentity.is_binomial());
        assert!(!FamilySpecKind::PoissonLog.is_binomial());
        assert!(!FamilySpecKind::GammaLog.is_binomial());
        assert!(!FamilySpecKind::RoystonParmar.is_binomial());
        assert!(!FamilySpecKind::TweedieLog { p: 1.5 }.is_binomial());
        assert!(!FamilySpecKind::NegativeBinomialLog { theta: 1.0 }.is_binomial());
        assert!(!FamilySpecKind::BetaLogit { phi: 1.0 }.is_binomial());
    }

    #[test]
    fn is_gaussian_identity_true_only_for_gaussian() {
        assert!(FamilySpecKind::GaussianIdentity.is_gaussian_identity());
        assert!(!FamilySpecKind::PoissonLog.is_gaussian_identity());
        assert!(!FamilySpecKind::BinomialLogit.is_gaussian_identity());
    }

    #[test]
    fn is_royston_parmar_true_only_for_royston_parmar() {
        assert!(FamilySpecKind::RoystonParmar.is_royston_parmar());
        assert!(!FamilySpecKind::GaussianIdentity.is_royston_parmar());
        assert!(!FamilySpecKind::BinomialLogit.is_royston_parmar());
    }

    /// The three spellings of "no prior on this coordinate" must agree, because
    /// consumers branch on the answer and a family-name test misclassifies two
    /// of them.
    #[test]
    fn every_spelling_of_an_unset_coordinate_answers_the_same_2450() {
        assert!(RhoPrior::Flat.upper_tail_gradient_vanishes(0));
        assert!(
            RhoPrior::GammaPrecision {
                shape: 1.0,
                rate: 0.0
            }
            .upper_tail_gradient_vanishes(0),
            "Gamma(1, 0) is exactly flat in the MAP-in-lambda convention"
        );
        // ...and every configured family is correctly excluded, each because
        // its own gradient has a nonzero limit as rho -> +infinity.
        assert!(
            !RhoPrior::Normal { mean: 0.0, sd: 3.0 }.upper_tail_gradient_vanishes(0),
            "Normal leaves (rho - mean)/sd^2, which diverges"
        );
        assert!(
            !RhoPrior::PenalizedComplexity {
                upper: 10.0,
                tail_prob: 0.01
            }
            .upper_tail_gradient_vanishes(0),
            "PC leaves its persistent +1/2 Occam pull"
        );
        assert!(
            !RhoPrior::GammaPrecision {
                shape: 1.0,
                rate: 0.5
            }
            .upper_tail_gradient_vanishes(0),
            "rate > 0 leaves rate*exp(rho), which diverges faster than the law's own scale"
        );
        // An Independent prior answers PER COORDINATE: a face can be
        // certifiable on one coordinate and not on its neighbour.
        let mixed = RhoPrior::Independent(vec![
            RhoPrior::Flat,
            RhoPrior::Normal { mean: 0.0, sd: 3.0 },
        ]);
        assert!(mixed.upper_tail_gradient_vanishes(0));
        assert!(!mixed.upper_tail_gradient_vanishes(1));
        assert!(!mixed.upper_tail_gradient_vanishes_everywhere(2));
        // Out of range is malformed, not flat.
        assert!(!mixed.upper_tail_gradient_vanishes(2));
    }

    /// The zero-smoothing tail law admits exactly the priors whose cost is
    /// `rate·λ`: their slope in `λ` is the rate itself.
    #[test]
    fn lower_tail_rate_is_exact_for_linear_in_lambda_priors_only() {
        assert_eq!(RhoPrior::Flat.lower_tail_linear_rate(0), Some(0.0));
        assert_eq!(
            RhoPrior::GammaPrecision {
                shape: 1.0,
                rate: 0.0
            }
            .lower_tail_linear_rate(0),
            Some(0.0)
        );
        assert_eq!(
            RhoPrior::GammaPrecision {
                shape: 1.0,
                rate: 0.75
            }
            .lower_tail_linear_rate(0),
            Some(0.75),
            "Gamma(1, rate) costs rate*lambda, whose lambda-slope is the rate"
        );
        assert_eq!(
            RhoPrior::GammaPrecision {
                shape: 2.0,
                rate: 0.75
            }
            .lower_tail_linear_rate(0),
            None,
            "shape != 1 leaves the constant rho-gradient -(shape - 1)"
        );
        assert_eq!(
            RhoPrior::Normal { mean: 0.0, sd: 3.0 }.lower_tail_linear_rate(0),
            None
        );
        assert_eq!(
            RhoPrior::PenalizedComplexity {
                upper: 10.0,
                tail_prob: 0.01
            }
            .lower_tail_linear_rate(0),
            None
        );
        let mixed = RhoPrior::Independent(vec![
            RhoPrior::GammaPrecision {
                shape: 1.0,
                rate: 2.0,
            },
            RhoPrior::Normal { mean: 0.0, sd: 3.0 },
        ]);
        assert_eq!(mixed.lower_tail_linear_rate(0), Some(2.0));
        assert_eq!(mixed.lower_tail_linear_rate(1), None);
        assert_eq!(mixed.lower_tail_linear_rate(2), None);
    }

    // -----------------------------------------------------------------------
    // Link vocabulary and the legality table
    // -----------------------------------------------------------------------

    #[test]
    fn every_link_name_round_trips_through_the_one_vocabulary() {
        for link in LinkFunction::ALL {
            assert_eq!(LinkFunction::from_name(link.name()), Some(link));
            assert_eq!(
                LinkFunction::from_name(&link.name().to_ascii_uppercase()),
                Some(link),
                "case must not matter for {}",
                link.name()
            );
        }
        // The binomial family names name their link too.
        assert_eq!(LinkFunction::from_name("binomial-logit"), Some(LinkFunction::Logit));
        assert_eq!(LinkFunction::from_name("Binomial-CLogLog"), Some(LinkFunction::CLogLog));
        assert_eq!(LinkFunction::from_name("binomial_probit"), None);
        assert_eq!(LinkFunction::from_name("sqrt"), Some(LinkFunction::Sqrt));
        assert_eq!(LinkFunction::from_name("cube-root"), None);
    }

    /// SPEC R25: each link has one spelling. The other spellings are refused,
    /// and the error names the canonical one.
    #[test]
    fn removed_link_spellings_are_refused_and_name_the_canonical_one() {
        for (raw, canonical) in [
            ("1/mu", "inverse"),
            ("1/mu^2", "inverse-squared"),
            ("inv_squared", "inverse-squared"),
            ("inv-squared", "inverse-squared"),
            ("betalogistic", "beta-logistic"),
            ("inverse_squared", "inverse-squared"),
            ("Beta_Logistic", "beta-logistic"),
        ] {
            assert_eq!(LinkFunction::from_name(raw), None, "{raw} must be refused");
            let message = UnknownLinkName(raw.to_string()).to_string();
            assert_eq!(
                message,
                format!("unknown link `{raw}`; use `{canonical}`"),
                "{raw}"
            );
        }
    }

    #[test]
    fn unknown_link_message_lists_the_whole_vocabulary() {
        let message = UnknownLinkName("cube-root".to_string()).to_string();
        assert!(message.contains("'cube-root'"), "{message}");
        for link in LinkFunction::ALL {
            assert!(message.contains(link.name()), "{message} is missing {}", link.name());
        }
    }

    #[test]
    fn legality_table_is_support_based() {
        use ResponseFamily as R;
        let legal = |response: &ResponseFamily| LikelihoodSpec::legal_links_for(response);
        let ladder = vec![
            LinkFunction::Identity,
            LinkFunction::Log,
            LinkFunction::Sqrt,
            LinkFunction::Inverse,
            LinkFunction::InverseSquared,
        ];
        for response in [R::Gaussian, R::Poisson, R::Gamma, R::InverseGaussian] {
            assert_eq!(legal(&response), ladder, "{}", response.name());
        }
        assert_eq!(
            legal(&R::Binomial)[..2],
            [LinkFunction::Log, LinkFunction::Logit],
            "binomial admits log (relative risk) and the probability links"
        );
        for link in [
            LinkFunction::Identity,
            LinkFunction::Sqrt,
            LinkFunction::Inverse,
            LinkFunction::InverseSquared,
        ] {
            assert!(!legal(&R::Binomial).contains(&link));
        }
        // Every listed link is a legal cell, and every cell `try_new` accepts
        // is listed: the listing is the table, not a copy of it.
        for response in [R::Gaussian, R::Gamma, R::InverseGaussian, R::Poisson, R::Binomial] {
            for link in LinkFunction::ALL {
                let probe = legality_probe(link);
                assert_eq!(
                    LikelihoodSpec::try_new(response.clone(), probe).is_ok(),
                    legal(&response).contains(&link),
                    "{} / {}",
                    response.name(),
                    link.name()
                );
            }
        }
    }

    #[test]
    fn illegal_cell_error_lists_the_family_legal_links() {
        let err = LikelihoodSpec::try_new(
            ResponseFamily::Gamma,
            InverseLink::Standard(StandardLink::Logit),
        )
        .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("legal links for `gamma`: identity|log|sqrt|inverse|inverse-squared"),
            "{message}"
        );

        let err = LikelihoodSpec::try_new(
            ResponseFamily::NegativeBinomial {
                theta: 1.0,
                theta_fixed: false,
            },
            InverseLink::Standard(StandardLink::Inverse),
        )
        .unwrap_err();
        let message = err.to_string();
        assert!(message.contains("legal links for `negative-binomial`: log"), "{message}");
    }

    #[test]
    fn inverse_gaussian_support_is_the_strictly_positive_reals() {
        let spec = LikelihoodSpec::new(
            ResponseFamily::InverseGaussian,
            InverseLink::Standard(StandardLink::InverseSquared),
        );
        let weights = arr1(&[1.0, 1.0]);
        assert!(
            spec.response
                .validate_response_support(arr1(&[0.5, 2.0]).view(), weights.view())
                .is_ok()
        );
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let violation = spec
                .response
                .validate_response_support(arr1(&[1.0, bad]).view(), weights.view())
                .unwrap_err();
            assert_eq!(violation.total_violations, 1, "y = {bad}");
        }
    }
}

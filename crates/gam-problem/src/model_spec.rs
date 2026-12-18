use ndarray::{Array1, ArrayView1};
use serde::{Deserialize, Serialize};

/// Default shape of the monotone wiggle/deviation blocks. The formula language, the workflow
/// configs and the runtime blocks all derive theirs from it, so the presets agree.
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

/// The name of a link, without its state: what the command line and the formula language parse
/// and what [`InverseLink::link_function`] projects to. It includes the links that need a state
/// (`Sas`, `BetaLogistic`); [`StandardLink`] is the subset that needs none.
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
    /// Reciprocal link `g(mu) = 1/mu`, `mu = 1/eta`: the canonical link of Gamma.
    Inverse,
    /// Inverse-square link `g(mu) = 1/mu^2`, `mu = eta^(-1/2)`: the canonical link of the
    /// inverse Gaussian.
    InverseSquared,
}

impl LinkFunction {
    /// Every link, in the order error messages list them. Parsers, legality listings and
    /// diagnostics take their names from this table.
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

    /// Refused spellings, each with the link it means: one spelling per behavior (SPEC R25).
    /// [`UnknownLinkName`] uses it to name the accepted one.
    const REMOVED_SPELLINGS: [(&'static str, Self); 8] = [
        ("1/mu", Self::Inverse),
        ("1/mu^2", Self::InverseSquared),
        ("inv-squared", Self::InverseSquared),
        ("inv_squared", Self::InverseSquared),
        ("betalogistic", Self::BetaLogistic),
        ("binomial-logit", Self::Logit),
        ("binomial-probit", Self::Probit),
        ("binomial-cloglog", Self::CLogLog),
    ];

    /// The link of this [`Self::name`], ignoring case and outer blanks. `None` for any other
    /// spelling; report that through [`UnknownLinkName`].
    pub fn from_name(raw: &str) -> Option<Self> {
        let normalized = raw.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|link| link.name() == normalized)
    }

    /// The link a refused spelling stands for: one of `REMOVED_SPELLINGS`, or an underscore
    /// spelling of a hyphenated name (`inverse_squared`).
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

    /// The links' names as `a|b|c`.
    pub fn join_names(links: &[LinkFunction]) -> String {
        links
            .iter()
            .map(|link| link.name())
            .collect::<Vec<_>>()
            .join("|")
    }
}

/// An unrecognised link name. The message names the accepted spelling if the name is a known
/// refused one, else it lists [`LinkFunction::ALL`].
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

/// The links that need no state, for [`InverseLink::Standard`]. `Sas` and `BetaLogistic` carry a
/// state and have variants of their own there, so a stateless placeholder for them does not
/// compile.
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

/// A link that carries a state (`Sas`, `BetaLogistic`) where a [`StandardLink`] is needed. Use
/// [`InverseLink::Sas`] or [`InverseLink::BetaLogistic`].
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

/// A component of a [`MixtureLinkSpec`], a convex blend of inverse links.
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
}

/// What a user configures of a blended inverse link.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixtureLinkSpec {
    pub components: Vec<LinkComponent>,
    /// Free logits for components [0..K-2]. The final component logit is fixed at 0.
    pub initial_rho: Array1<f64>,
}

/// A blended inverse link at one value of its logits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixtureLinkState {
    pub components: Vec<LinkComponent>,
    /// As [`MixtureLinkSpec::initial_rho`].
    pub rho: Array1<f64>,
    /// Softmax weights of the components, one for each.
    pub pi: Array1<f64>,
}

/// What a user configures of the sinh-arcsinh inverse link.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SasLinkSpec {
    pub initial_epsilon: f64,
    pub initial_log_delta: f64,
}

/// State of the two-parameter links `Sas` and `BetaLogistic`: the skew `epsilon` and a log scale.
/// Derivative kernels take `log_delta`, never `delta`, whose meaning depends on the link.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SasLinkState {
    pub epsilon: f64,
    /// The parameter the optimizer moves. `Sas`: log tail weight before the bound is applied.
    /// `BetaLogistic`: log of the geometric mean of the two beta shapes.
    pub log_delta: f64,
    /// The positive companion of `log_delta`:
    /// - `Sas`: tail parameter `exp(g(log_delta))`, with `g` the compact-support map
    ///   `mixture_link::smooth_bound_jet` on the domain `sas_log_delta_domain_bound`.
    /// - `BetaLogistic`: geometric-mean beta shape `exp(log_delta) = sqrt(a*b)`.
    pub delta: f64,
}

/// Fixed standard deviation of the latent Gaussian in the exact marginal cloglog family.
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

/// An inverse link with its parameters: all that is needed to evaluate `mu` and its derivatives.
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

    /// Whether the link has the Fisher-weight jet that higher-order Firth/Jeffreys corrections
    /// read. `gam-solve` evaluates the jet.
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

/// An `InverseLink` of this name for legality questions only. `is_legal_cell` never reads the
/// state of a link, so a neutral one (`ε = 0`, `log δ = 0`) stands in.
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

/// Prior on the log smoothing parameters `ρ = ln λ`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RhoPrior {
    Flat,
    Normal {
        mean: f64,
        sd: f64,
    },
    /// Gamma(shape, rate) prior on the precision `λ = exp(ρ)`.
    ///
    /// The minimized REML/LAML objective takes the MAP in λ, so the prior adds
    /// `rate·exp(ρ) − (shape − 1)·ρ` up to a constant. A sampler over ρ also has the Jacobian of
    /// `λ = exp(ρ)`, so its log density gains `shape·ρ − rate·exp(ρ)`. For a block of effective
    /// dimension `n_p` and centered quadratic `q = (β − μ)ᵀS_p(β − μ)` the prior is conjugate: the
    /// conditional posterior is `Gamma(shape + n_p/2, rate + q/2)` and its MAP precision
    /// `(shape + n_p/2 − 1) / (rate + q/2)`. `Gamma(1, 0)` is flat and gives the MacKay/Tipping
    /// fixed point.
    GammaPrecision {
        shape: f64,
        rate: f64,
    },
    /// Penalized-complexity prior on the smoothing parameter (Simpson, Rue, Riebler, Martins,
    /// Sørbye, *Statistical Science* 2017).
    ///
    /// The base model is the infinitely smooth limit, where the penalized component collapses to
    /// its null space. The distance from it is the marginal standard-deviation scale
    /// `d = λ^{-1/2} = exp(−ρ/2)`, and an exponential prior `p(d) = θ exp(−θd)` on it induces
    ///
    /// ```text
    /// log p(ρ) = ln(θ/2) − ρ/2 − θ exp(−ρ/2).
    /// ```
    ///
    /// The rate comes from the tail statement `P(d > upper) = tail_prob`:
    /// `θ = −ln(tail_prob) / upper`. The prior does not depend on how the smoothing parameter is
    /// written. It is an exponential wall against under-smoothing and only a linear pull toward
    /// over-smoothing, which suits flexible components of high variance. The minimized objective
    /// gains `ρ/2 + θ exp(−ρ/2)` up to a constant, with gradient `1/2 − (θ/2) exp(−ρ/2)` and
    /// curvature `(θ/4) exp(−ρ/2) > 0`.
    PenalizedComplexity {
        /// The bound `U` on the scale `d = exp(−ρ/2)` in `P(d > U) = tail_prob`. Finite, positive.
        upper: f64,
        /// The tail probability in `P(d > U)`, strictly between 0 and 1.
        tail_prob: f64,
    },
    /// One prior for each coordinate of ρ.
    Independent(Vec<RhoPrior>),
}

impl RhoPrior {
    /// Whether the prior adds nothing to `∂V/∂ρ_k` as `ρ_k → +∞`.
    ///
    /// The outer certificate judges a coordinate at the λ = ∞ rail by the law
    ///
    /// ```text
    /// ĉ = −e^{ρ} ∂V/∂ρ   is constant along the tail,
    /// ```
    ///
    /// which holds for a REML/LAML criterion alone, where `∂V/∂ρ = O(e^{−ρ})`. A prior whose
    /// gradient survives in the tail makes `ĉ` diverge, and then there is no λ = ∞ face to
    /// certify (#2450): `Normal` leaves `(ρ − mean)/sd²`, `PenalizedComplexity` leaves `1/2`, a
    /// `GammaPrecision` leaves `rate·e^{ρ} − (shape − 1)`. True only for the two flat spellings,
    /// `Flat` and `GammaPrecision { shape: 1, rate: 0 }`, whose gradient is zero everywhere.
    ///
    /// `coordinate` indexes ρ, so an `Independent` prior answers for each coordinate. A nested or
    /// too short `Independent` is malformed and answers `false`.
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

    /// [`Self::upper_tail_gradient_vanishes`] on every coordinate of a `ρ` of length `rho_dim`.
    pub fn upper_tail_gradient_vanishes_everywhere(&self, rho_dim: usize) -> bool {
        (0..rho_dim).all(|k| self.upper_tail_gradient_vanishes(k))
    }

    /// The prior's slope in `λ_k = e^{ρ_k}` as `ρ_k → −∞`, when that slope is a constant.
    ///
    /// The certificate of the zero-smoothing face expands the criterion as
    /// `V(λ_L) = V(0) + Σ_j c′_j λ_j + O(|λ|²)` and decides by the signs of the `c′_j`. A prior
    /// fits that law only if its cost is `rate·λ` plus a constant: `Flat` gives `Some(0)` and
    /// `GammaPrecision { shape: 1, rate }` gives `Some(rate)`.
    ///
    /// Under any other prior `λ = 0` is not a face of the criterion, because the gradient in ρ
    /// does not vanish there: `Normal` leaves `(ρ − mean)/sd² → −∞`, `PenalizedComplexity` its
    /// wall `−(θ/2)e^{−ρ/2}`, a `GammaPrecision` with `shape ≠ 1` the constant `−(shape − 1)`.
    /// Those answer `None`, as do a malformed rate and a nested or short `Independent`.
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

    /// Whether nobody configured this prior, so that the criterion is pure REML/LAML.
    ///
    /// A configured prior is a modelling choice, which a subsystem must not rewrite (#2463).
    /// Unset has two spellings, `Flat` (the default) and `GammaPrecision { shape: 1, rate: 0 }`,
    /// so ask here instead of matching on `Flat` (#2427). An `Independent` prior is unset when
    /// every coordinate is, so an empty one is unset too.
    pub fn is_unset(&self) -> bool {
        match self {
            RhoPrior::Flat => true,
            RhoPrior::GammaPrecision { shape, rate } => *shape == 1.0 && *rate == 0.0,
            RhoPrior::Normal { .. } | RhoPrior::PenalizedComplexity { .. } => false,
            RhoPrior::Independent(priors) => priors.iter().all(RhoPrior::is_unset),
        }
    }
}

/// `Flat`: the deterministic criterion is REML/LAML by contract. A proper prior here would make
/// it `REML + Σ_k ρ_k²/(2 sd²)`, a MAP in `ρ` and so another estimator (#2450).
///
/// A flat prior gives an improper joint posterior: as `ρ → ∞` the REML criterion tends to its
/// finite λ=∞ value, so `exp(−V)` does not decay and `∫dρ` diverges. A caller that needs a
/// distribution over `ρ` must configure a proper prior.
impl Default for RhoPrior {
    fn default() -> Self {
        Self::Flat
    }
}

/// The distribution of the response with its own parameters, without the link.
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
        /// `true` when the user fixed `theta` (`--negative-binomial-theta`, #983): the inner solver
        /// must never overwrite it. `false` when `theta` is a seed or estimate that fitting refines
        /// (#802). Either way it enters as `Var(y) = μ + μ²/θ` and IRLS weight `W = μθ/(θ+μ)`.
        /// `default_scale_metadata` derives the matching scale variant from this flag.
        theta_fixed: bool,
    },
    Beta {
        phi: f64,
    },
    Gamma,
    /// Inverse-Gaussian (Wald) response `y > 0` with `Var(y) = φ·μ³`. The scale metadata holds
    /// `φ` itself, never `√φ`. By default `φ` is estimated jointly with the mean.
    InverseGaussian,
    RoystonParmar,
    /// Scaled Student-t response on the identity link: `y = η + σ·T_ν`, with density
    /// `Γ((ν+1)/2) / (Γ(ν/2)·√(νπ)·σ) · (1 + r²/(νσ²))^{-(ν+1)/2}`, `r = y − η`.
    /// LAML estimates `σ` and `ν` jointly with the smoothing parameters. The values here are the
    /// current point of that search: the seed at construction, the estimate on a fitted model.
    StudentT {
        sigma: f64,
        nu: f64,
    },
}

impl ResponseFamily {
    /// One value of every variant, for walking the legality table by family.
    /// [`LikelihoodSpec::is_legal_cell`] never reads the parameters, so any valid ones do.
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

    /// The closed interval predict clamps the endpoints of a mean's interval to, or `None` for a
    /// family whose mean is unbounded. It is `[0, 1]` for every family whose mean is a
    /// probability, Beta included: only reported endpoints are clamped, and no logit is taken of
    /// them, so the limits 0 and 1 may be reached.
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

    /// The support of the response in words, or `None` if this layer checks nothing: the support
    /// is the whole real line (Gaussian, Student-t), or the survival pipeline checks it
    /// (Royston-Parmar).
    ///
    /// `Binomial` accepts proportions as well as 0 and 1. With the number of trials in the row
    /// weight, a row's log-likelihood `y·η − log(1 + exp(η))` is bounded exactly for
    /// `0 ≤ y ≤ 1`. Only auto-inference asks for strict 0 and 1.
    ///
    /// `NegativeBinomial` refuses a non-integer `y` (see [`is_count_value`]); `Poisson` does not
    /// (see [`POISSON_RESPONSE_SUPPORT_REQUIREMENT`]).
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

    /// Whether `yi` lies in the support that [`Self::response_support_requirement`] states.
    /// Always `true` for a family without a requirement.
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

    /// The family's name as error messages write it, unlike the lowercase identifier `name()`.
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

    /// Check every `y` against the family's support before a fit: outside it the log-likelihood is
    /// not defined, as `log(y)` for Gamma at `y ≤ 0`.
    ///
    /// Only rows with a positive weight are judged. A zero weight excludes a row from the
    /// likelihood everywhere, so its response cannot make the model ill-posed. `weights` must be
    /// finite, non-negative and as long as `y`; pass ones for an unweighted fit.
    ///
    /// # Errors
    ///
    /// The violation names the first `ResponseSupportViolation::MAX_REPORTED` offending rows and
    /// their total number.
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

    /// Refuse a response whose values all lie in the support but whose likelihood has its maximum
    /// at infinity. Only rows with a positive weight are judged, as in
    /// [`Self::validate_response_support`].
    ///
    /// * `Binomial`: all zero or all one. The saturated logit is ±∞ and the REML score +∞ (#331).
    /// * `Poisson` and `NegativeBinomial`: all zero. The optimum is at η = −∞, so there is no
    ///   finite mode and no posterior moments (#2255).
    ///
    /// `Gaussian` has no such rule. Its REML criterion is equivariant under `y → c·y`: the
    /// profiled scale becomes `c²·σ²` and the criterion shifts by `n·log|c|`, so the smoothing
    /// parameters stay. The absolute spread of a response therefore says nothing about whether
    /// its fit is well posed, and a floor on it would refuse valid data in small units (#332).
    /// An exactly constant response is the zero-dispersion fit (#1856, #2254).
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

    /// The family for a response whose user named none:
    ///
    /// * a column of strings with exactly two levels is `Binomial`. The fit orchestration codes
    ///   the levels 0 and 1 in sorted order, so the second one is the event;
    /// * any other column of strings is refused: its level indices are labels, not numbers;
    /// * numbers that are all 0 or 1 are `Binomial`;
    /// * non-negative integers with at least one value `>= 2` are `Poisson`: a user with counts
    ///   expects a Poisson model, not an identity-link Gaussian;
    /// * anything else is `Gaussian`.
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
                // A decimal integer below 2^53 parses to itself exactly, so a value that is only
                // near an integer did not come from an integer column. A value `>= 2` is asked
                // for so that an all-zero column does not count.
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

/// The rows [`ResponseFamily::validate_response_support`] refused. `offending` holds
/// `(row, value)` of the first ones, `total_violations` the number of all.
#[derive(Debug, Clone)]
pub struct ResponseSupportViolation {
    pub family_label: &'static str,
    pub requirement: &'static str,
    pub offending: Vec<(usize, f64)>,
    pub total_violations: usize,
}

impl ResponseSupportViolation {
    /// The most rows a violation lists, so that its message stays short on large data.
    pub(crate) const MAX_REPORTED: usize = 5;

    /// The violation as the clause after `column '<name>'` in a data error. Rows count from 1,
    /// as in every data error of a fit.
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

    /// The whole message, for the column the caller names.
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

/// Which degenerate response it is.
#[derive(Debug, Clone)]
pub enum ResponseDegeneracyKind {
    /// Binomial response with every value 0.
    BinomialAllZeros,
    /// Binomial response with every value 1.
    BinomialAllOnes,
    /// Poisson response with no positive count: the likelihood has its supremum at η = −∞.
    PoissonAllZeros,
    /// Negative-binomial response with no positive count: the supremum is at η = −∞ as well.
    NegativeBinomialAllZeros,
}

/// What [`ResponseFamily::validate_response_degeneracy`] refused.
#[derive(Debug, Clone)]
pub struct ResponseDegeneracy {
    pub family_label: &'static str,
    pub kind: ResponseDegeneracyKind,
}

impl ResponseDegeneracy {
    /// The degeneracy as the clause after `column '<name>'` in a data error.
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

    /// The whole message, for the column the caller names.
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

/// How the response column arrived, for [`ResponseFamily::infer_from_response`]. `Categorical`
/// is a column of strings, which ingest encodes as level indices `0.0, 1.0, ...`; its `levels`
/// decide the family or are named in the refusal. `Binary` says ingest already found only 0
/// and 1, so the values are not scanned again. `Numeric` is any other column of numbers.
#[derive(Debug, Clone)]
pub enum ResponseColumnKind {
    Numeric,
    Binary,
    Categorical { levels: Vec<String> },
}

/// Why [`ResponseFamily::infer_from_response`] picked no family.
#[derive(Debug, Clone)]
pub enum ResponseInferenceRefusalReason {
    NonNumericResponse,
}

/// A refused inference, with the levels of the column for the message.
#[derive(Debug, Clone)]
pub struct ResponseInferenceRefusal {
    pub reason: ResponseInferenceRefusalReason,
    pub levels: Vec<String>,
}

impl ResponseInferenceRefusal {
    /// The whole message, for the column the caller names.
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

/// A likelihood: the distribution of the response with its parameters, and the inverse link with
/// its state.
///
/// Build it from any pair with [`LikelihoodSpec::try_new`], which checks
/// [`LikelihoodSpec::is_legal_cell`]. Deserialization checks it too, through
/// `LikelihoodSpecWire`, so a saved model cannot carry an illegal cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "LikelihoodSpecWire", into = "LikelihoodSpecWire")]
pub struct LikelihoodSpec {
    pub response: ResponseFamily,
    pub link: InverseLink,
}

/// The serialized shape of [`LikelihoodSpec`]. Every load passes through its
/// `TryFrom`, which refuses an illegal `(response, link)` cell with a serde error.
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

/// A `(ResponseFamily, InverseLink)` cell that [`LikelihoodSpec::is_legal_cell`] refuses.
#[derive(Debug, Clone, PartialEq)]
pub struct IllegalLikelihoodCell {
    pub response: &'static str,
    pub link: &'static str,
    /// The links legal for `response`, from [`LikelihoodSpec::legal_links_for`].
    pub legal_links: Vec<LinkFunction>,
    /// Why the cell makes no sense as a model, from [`LikelihoodSpec::illegal_cell_hint`].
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

/// The linear predictors whose mean lies in the family's mean domain; see
/// [`LikelihoodSpec::eta_feasibility`].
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

/// The exponential-dispersion cells without a kernel of their own. Each is one variance function
/// composed with one inverse link, served by the generic row kernel `gam_math::edm_row`. The
/// cells with a dedicated fast path (Gaussian-identity, Poisson-log, Gamma-log, the Bernoulli
/// probability links, …) are the oracles that kernel is tested against.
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
    /// The generic cell of `(response, link)`, or `None` if a dedicated kernel serves it or it is
    /// illegal.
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

/// The legal cells of [`LikelihoodSpec`], one variant each, for naming, predicates and dispatch.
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
    /// Short identifier, as [`LikelihoodSpec::name`] returns it.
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

    /// Label for people, as [`LikelihoodSpec::pretty_name`] returns it.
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

    /// Assemble a cell without the legality check. The caller must know that the cell is legal, as
    /// the named constructors below do; otherwise use [`LikelihoodSpec::try_new`].
    #[inline]
    pub const fn new(response: ResponseFamily, link: InverseLink) -> Self {
        Self { response, link }
    }

    /// The table of legal cells. [`LikelihoodSpec::legal_links_for`] and every error message that
    /// lists legal links are generated from it.
    ///
    /// A cell is legal by the support of its mean. The exponential-dispersion families with a free
    /// mean scale (Gaussian, Poisson, Gamma, inverse Gaussian) take every link of the ladder
    /// identity, log, sqrt, `1/μ`, `1/μ²`. Where such a link leaves the family's mean domain, the
    /// cell carries a feasible set ([`LikelihoodSpec::eta_feasibility`]) that the inner solver
    /// enforces. The Bernoulli mean takes every probability link and the log link (relative-risk
    /// regression, feasible on `η < 0`). `binomial + identity` is refused: its mean leaves `(0, 1)`
    /// on a half-space of every design, and a probability model of constant variance is a Gaussian
    /// model and is spelled as one.
    #[inline]
    pub fn is_legal_cell(response: &ResponseFamily, link: &InverseLink) -> bool {
        match response {
            ResponseFamily::StudentT { .. } | ResponseFamily::RoystonParmar => {
                matches!(link, InverseLink::Standard(StandardLink::Identity))
            }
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
            // The shape parameter has no kernel for another link.
            ResponseFamily::Tweedie { .. } | ResponseFamily::NegativeBinomial { .. } => {
                matches!(link, InverseLink::Standard(StandardLink::Log))
            }
            ResponseFamily::Beta { .. } => {
                matches!(link, InverseLink::Standard(StandardLink::Logit))
            }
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

    /// What an illegal cell's error says beyond the legal links, for a cell refused because the
    /// model makes no sense and not because a kernel is missing.
    pub fn illegal_cell_hint(response: &ResponseFamily, link: LinkFunction) -> Option<&'static str> {
        match (response, link) {
            (ResponseFamily::Binomial, LinkFunction::Identity) => Some(
                "a linear probability GAM is a Gaussian model and should be spelled as one \
                 (family=gaussian)",
            ),
            _ => None,
        }
    }

    /// The linear predictors `η` whose mean `μ = h(η)` lies in the family's mean domain and in the
    /// link's own. A cell with a restricted set is legal: the inner solver seeds inside the set,
    /// rejects a trial step that leaves it, and reports an optimum on its boundary as a typed
    /// error. The set is a half-line from the origin, because every restricting mean map here
    /// (identity, `η²`, `1/η`, `η^{-1/2}`, `exp(η) < 1`) changes admissibility only at `η = 0`.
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

    /// The links legal for `response`, in [`LinkFunction::ALL`] order, read off
    /// [`LikelihoodSpec::is_legal_cell`].
    pub fn legal_links_for(response: &ResponseFamily) -> Vec<LinkFunction> {
        LinkFunction::ALL
            .into_iter()
            .filter(|&link| Self::is_legal_cell(response, &legality_probe(link)))
            .collect()
    }

    /// The clause ``legal links for `family`: a|b`` that ends every illegal-cell error.
    pub fn legal_links_clause(response: &ResponseFamily) -> String {
        format!(
            "legal links for `{}`: {}",
            response.name(),
            LinkFunction::join_names(&Self::legal_links_for(response))
        )
    }

    /// The names of the families that take `link`, in declaration order. A link that several take
    /// (`log`, `inverse`) does not determine the family, and the error that says so lists these.
    pub fn families_admitting(link: LinkFunction) -> Vec<&'static str> {
        let probe = legality_probe(link);
        ResponseFamily::LEGALITY_PROBES
            .iter()
            .filter(|response| Self::is_legal_cell(response, &probe))
            .map(ResponseFamily::name)
            .collect()
    }

    /// The likelihood of any `(response, link)` pair.
    ///
    /// # Errors
    ///
    /// [`IllegalLikelihoodCell`] when [`LikelihoodSpec::is_legal_cell`] refuses the pair.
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

    /// The cell's variant of [`FamilySpecKind`].
    ///
    /// # Panics
    ///
    /// On an illegal cell, which neither [`LikelihoodSpec::try_new`] nor deserialization lets
    /// through. Collapsing it to a neighbour (`Poisson + Identity` to `PoissonLog`) would evaluate
    /// a wrong likelihood unnoticed.
    pub fn kind(&self) -> FamilySpecKind {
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
            // Illegal cells. `kind` panics on them.
            _ => return None,
        })
    }

    #[inline]
    pub fn is_binomial(&self) -> bool {
        self.kind().is_binomial()
    }

    /// The generic variance × link cell this likelihood is, or `None` if a dedicated kernel
    /// serves it.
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

    /// How this likelihood treats its scale unless a caller says otherwise. The value of an
    /// estimated scale is only the seed. A scale frozen at its seed would keep the data's spread
    /// out of every standard error, interval and generated draw (#567, #771, #802).
    #[inline]
    pub fn default_scale_metadata(&self) -> LikelihoodScaleMetadata {
        match &self.response {
            // The identity link profiles `σ²` out of the closed-form criterion. Any other link is a
            // non-linear GLM, so its `φ` is estimated like the inverse-Gaussian one.
            ResponseFamily::Gaussian => match self.link {
                InverseLink::Standard(StandardLink::Identity) => {
                    LikelihoodScaleMetadata::ProfiledGaussian
                }
                _ => LikelihoodScaleMetadata::EstimatedDispersion { phi: 1.0 },
            },
            ResponseFamily::Gamma => LikelihoodScaleMetadata::EstimatedGammaShape { shape: 1.0 },
            ResponseFamily::InverseGaussian => {
                LikelihoodScaleMetadata::EstimatedDispersion { phi: 1.0 }
            }
            // The mean pins the variance: `phi ≡ 1`.
            ResponseFamily::Binomial | ResponseFamily::Poisson => {
                LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 }
            }
            // `theta` is estimated, but `phi ≡ 1`. A theta the user fixed (#983) takes the variant
            // that the inner solver's refresh leaves alone.
            ResponseFamily::NegativeBinomial { theta, theta_fixed } => {
                if *theta_fixed {
                    LikelihoodScaleMetadata::FixedNegBinTheta { theta: *theta }
                } else {
                    LikelihoodScaleMetadata::EstimatedNegBinTheta { theta: *theta }
                }
            }
            ResponseFamily::Tweedie { .. } => {
                LikelihoodScaleMetadata::EstimatedTweediePhi { phi: 1.0 }
            }
            ResponseFamily::Beta { phi } => LikelihoodScaleMetadata::EstimatedBetaPhi { phi: *phi },
            // σ and ν live on the family variant and are outer LAML hyperparameters; there is no
            // separate dispersion.
            ResponseFamily::StudentT { .. } => LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
            ResponseFamily::RoystonParmar => LikelihoodScaleMetadata::Unspecified,
        }
    }

    /// Label for people, such as `Gaussian Identity`.
    #[inline]
    pub fn pretty_name(&self) -> &'static str {
        self.kind().pretty_name()
    }

    /// Short identifier, such as `gaussian`.
    #[inline]
    pub fn name(&self) -> &'static str {
        self.kind().name()
    }

    #[inline]
    pub fn supports_firth(&self) -> bool {
        matches!(self.response, ResponseFamily::Binomial) && self.link.has_fisher_weight_jet()
    }

    /// The dispersion `phi` that the response family alone fixes, or `None` when its scale is
    /// profiled, estimated or absent.
    ///
    /// `Some(1.0)` for `Binomial` and `Poisson`, and for `NegativeBinomial`, whose overdispersion
    /// is `theta` and not `phi`. `Beta { phi }` returns its precision. For `Tweedie` the `1.0` is
    /// only the seed: its `phi` lives in [`LikelihoodScaleMetadata`] and is estimated by default
    /// (#771), so a caller that has the metadata must ask it instead.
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

    /// Whether a prior weight `w` counts `w` observations, so that `w·ℓ(y; μ)` is `w` replicated
    /// rows and the data carry `Σ w` observations.
    ///
    /// That holds where no dispersion reads the weight as a precision: Binomial and Poisson have
    /// unit scale, and the negative-binomial `θ` enters every row's density unweighted. Under
    /// `Var = φ·V(μ)/w` a weight is a relative precision, `w` and its replication estimate
    /// different scales, and a row counts once however it is weighted.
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

/// The support of a negative-binomial response in words. The check before a fit
/// ([`ResponseFamily::validate_response_support`]) and the row scan of P-IRLS
/// (`gam_solve::pirls::certify_count_responses`) both use this text, so a caller can match on the
/// constant wherever the refusal comes from.
pub const COUNT_RESPONSE_SUPPORT_REQUIREMENT: &str =
    "non-negative integer counts (y = 0, 1, 2, ...); for non-negative non-integer data use \
     family='poisson', whose log-mass extends to real y, or a Tweedie family (for example \
     family='tweedie(p=1.5)')";

/// The support of a Poisson response in words: finite and non-negative, integer or not (#4572).
///
/// A non-integer `y` is evaluated through the continuation `y·η − e^η − ln Γ(y + 1)` of the
/// log-mass. That is no probability mass, but under a log link the score equations, the
/// Laplace/REML criterion and the posterior covariance depend on `y` only through `Xᵀy` plus a
/// term free of `β` and `ρ`. So any non-negative `y*` with `Xᵀy* = Xᵀy` yields the same
/// coefficients, smoothing parameters and covariance: a fit to sufficient statistics, for
/// example to pseudo-counts from iterative proportional fitting. It is also the Poisson
/// quasi-likelihood at dispersion one, which mgcv and `glm` fit.
///
/// Auto-inference chooses Poisson only for an all-integer column, so a non-integer response gets
/// here only when the caller names the family.
pub const POISSON_RESPONSE_SUPPORT_REQUIREMENT: &str =
    "finite non-negative response values (y ≥ 0), whole numbers or not";

/// The row-level test of [`POISSON_RESPONSE_SUPPORT_REQUIREMENT`].
#[inline]
pub fn is_poisson_response(y: f64) -> bool {
    y.is_finite() && y >= 0.0
}

/// Whether `y` is a count: finite, non-negative and an exact integer.
///
/// The test has no tolerance, because every integer below `2^53` is exact in `f64`: a count read
/// from data equals its rounding. A band would admit only values that are not counts, and
/// those would not fail later: `ln_gamma` is defined there, so another likelihood would be
/// evaluated unnoticed.
#[inline]
pub fn is_count_value(y: f64) -> bool {
    y.is_finite() && y >= 0.0 && y == y.round()
}

/// A link that a response family cannot take, by name for the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedLinkError {
    pub family: &'static str,
    pub link_name: String,
}

impl UnsupportedLinkError {
    /// The refusal of `link` by the family called `family` (`"binomial"`, ...).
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

/// The binomial likelihood of a probability link: logit, probit, cloglog, loglog, cauchit and
/// every link that carries a state.
///
/// # Errors
///
/// [`UnsupportedLinkError`] for the links of the power/log ladder.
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

/// What a fit does with the scale of its likelihood, and the scale's current value.
///
/// An estimated scale is held fixed while the smoothing parameters are searched (see
/// [`GlmLikelihoodSpec::with_dispersion_phi_frozen_for_search`]). In every variant with a value,
/// the IRLS weight already carries it, so the coefficient covariance is `H⁻¹` with no further
/// factor ([`GlmLikelihoodSpec::coefficient_covariance_scale`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LikelihoodScaleMetadata {
    /// Gaussian with identity link: `σ²` is profiled out of the criterion.
    ProfiledGaussian,
    /// Exponential dispersion `phi`, fixed.
    FixedDispersion { phi: f64 },
    /// Gamma shape `k = 1/phi`, fixed.
    FixedGammaShape { shape: f64 },
    /// Gamma shape `k`, estimated. The reported fit takes the root of the Laplace
    /// marginal-likelihood shape score at fixed λ, the profile score less the `edf/(2k)` charge of
    /// `−½ log|H|`, so a large shape tracks `(n₊ − edf)/D` and not `n₊/D` (#4075).
    EstimatedGammaShape { shape: f64 },
    /// Beta precision `phi`, estimated from the working residuals (#567).
    /// `Var(y) = mu(1-mu)/(1+phi)`: a larger `phi` means less noise.
    EstimatedBetaPhi { phi: f64 },
    /// Beta precision `phi`, held fixed while λ is searched (#2369). It enters every expression as
    /// `EstimatedBetaPhi` does, but the inner solver does not refresh it
    /// (`beta_phi_is_estimated()` is false). Only `with_beta_phi_frozen_for_search` makes it; the
    /// reported fit refreshes `phi` and records `EstimatedBetaPhi`.
    FixedBetaPhi { phi: f64 },
    /// Tweedie dispersion `phi`, estimated (#771). `Var(yᵢ) = phi · μᵢ^p / wᵢ`, since prior weights
    /// are precisions. The estimator is the Pearson moment
    /// `phî = Σ wᵢ (yᵢ − μᵢ)² / μᵢ^p / (n₊ − edf)` at the converged η, where `n₊` counts the rows
    /// of positive weight and `edf` is the mean model's effective degrees of freedom (#4075).
    /// `phi` enters the IRLS weight `prior·μ^{2−p}/phi`.
    EstimatedTweediePhi { phi: f64 },
    /// Exponential dispersion `phi`, estimated, for the families whose log-density couples `phi`
    /// to the data only through the unit deviance, `ℓ = −d(y,μ)/(2φ) − ½·log(2πφ·a(y))`: inverse
    /// Gaussian (`a(y) = y³`) and Gaussian with a non-identity link (`a(y) = 1`). With prior
    /// weights as precisions (`φ/wᵢ` per row) the reported value is the stationary point of the
    /// Laplace marginal likelihood at fixed λ, `phî = Σ wᵢ dᵢ / (n₊ − edf)` over the `n₊` rows of
    /// positive weight at the converged η. The plug-in MLE `Σ wᵢ dᵢ / n₊` would ignore the edf the
    /// mean spent (#4075). It is the dispersion itself, not `√phi`, and enters the IRLS weight
    /// `prior·(dμ/dη)²/(phi·V(μ))`.
    EstimatedDispersion { phi: f64 },
    /// Negative-binomial `theta`, estimated (#802). `Var(y) = mu + mu^2/theta`: a larger `theta`
    /// means less overdispersion, with Poisson as `theta → ∞`. The outer search moves it together
    /// with ρ. A search over ρ alone takes it from its first converged solve (#1082), as the root
    /// of the maximum-likelihood score
    /// `Σ wᵢ[ψ(yᵢ+θ) − ψ(θ) + lnθ + 1 − ln(θ+μᵢ) − (yᵢ+θ)/(μᵢ+θ)] = 0` (MASS `theta.ml`).
    /// It is not a dispersion: `phi ≡ 1`, and `theta` enters through the IRLS weight
    /// `W = μθ/(θ+μ)`, the NB2 Fisher information. The value mirrors
    /// `ResponseFamily::NegativeBinomial { theta }`, which every weight and deviance expression
    /// reads; `with_estimated_scale` keeps the two equal.
    EstimatedNegBinTheta { theta: f64 },
    /// Negative-binomial `theta`, fixed by the user (`--negative-binomial-theta`, #983) or for the
    /// λ search. It enters as `EstimatedNegBinTheta` does, but the inner solver does not refresh
    /// it.
    FixedNegBinTheta { theta: f64 },
    /// The family has no scalar GLM scale by definition (Royston-Parmar). Not a fallback for a
    /// missing value.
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
            // `phi ≡ 1`, not `theta`: the overdispersion is part of the variance function.
            Self::EstimatedNegBinTheta { .. } | Self::FixedNegBinTheta { .. } => Some(1.0),
            Self::ProfiledGaussian | Self::Unspecified => None,
        }
    }

    /// The negative-binomial `theta`, estimated or fixed; `None` for another family.
    #[inline]
    pub const fn negbin_theta(self) -> Option<f64> {
        match self {
            Self::EstimatedNegBinTheta { theta } | Self::FixedNegBinTheta { theta } => Some(theta),
            _ => None,
        }
    }

    /// Whether the Beta precision is estimated.
    #[inline]
    pub(crate) const fn beta_phi_is_estimated(self) -> bool {
        matches!(self, Self::EstimatedBetaPhi { .. })
    }

    /// Whether the Tweedie dispersion is estimated.
    #[inline]
    pub(crate) const fn tweedie_phi_is_estimated(self) -> bool {
        matches!(self, Self::EstimatedTweediePhi { .. })
    }

    /// Whether the generic dispersion ([`Self::EstimatedDispersion`]) is estimated.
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

    /// Whether the dispersion `φ` in the coefficient covariance was estimated from this fit's own
    /// residuals.
    ///
    /// It selects the reference distribution of a Wald test. An estimated `φ̂` varies from sample
    /// to sample, so the reference spends `n − edf` denominator degrees of freedom on it: Student-t
    /// for a parametric coefficient, `F_{ref_df, residual_df}` for the Wood smooth test. A known
    /// `φ` takes the normal or `χ²`. A `χ²` in place of the `F` is anti-conservative, an `F` in
    /// place of the `χ²` needlessly wide.
    ///
    /// Every summary must ask here and not the family's name, which cannot answer:
    /// `FixedGammaShape` and `EstimatedGammaShape` are one family (#2470). The match has no
    /// wildcard arm, so whoever adds a variant has to decide.
    #[inline]
    pub const fn wald_scale_is_estimated(self) -> bool {
        match self {
            Self::ProfiledGaussian => true,
            Self::EstimatedGammaShape { .. } => true,
            Self::EstimatedBetaPhi { .. } | Self::EstimatedTweediePhi { .. } => true,
            Self::EstimatedDispersion { .. } => true,
            // Given by the caller, or held for the λ search.
            Self::FixedDispersion { .. }
            | Self::FixedGammaShape { .. }
            | Self::FixedBetaPhi { .. } => false,
            // `φ ≡ 1` in both: estimating `θ` does not make the covariance's scale estimated.
            Self::EstimatedNegBinTheta { .. } | Self::FixedNegBinTheta { .. } => false,
            Self::Unspecified => false,
        }
    }
}

/// A positive finite scale with its logarithm. Log-density code reads the logarithm and never
/// forms a reciprocal, notably Gamma's `log(shape)` from a fixed dispersion `phi`.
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

/// Gamma's scale as it was given: a shape, or a dispersion `phi = 1/shape`. The reciprocal is not
/// taken early, because it can overflow where `log(shape) = −log(phi)` is still finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResolvedGammaScale {
    Shape(PositiveLikelihoodScale),
    Dispersion(PositiveLikelihoodScale),
}

/// A scale checked against its family. A value proves that the scalars are valid and that the
/// family and its [`LikelihoodScaleMetadata`] agree, so a kernel needs no fallback for a missing
/// or mismatched scale.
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
    /// `φ` of the inverse Gaussian or of a Gaussian with a non-identity link; see
    /// [`LikelihoodScaleMetadata::EstimatedDispersion`].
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

    /// `log(shape)` of Gamma, without a reciprocal.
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

    /// The Gamma shape. A subnormal fixed dispersion has a finite log-shape but a reciprocal
    /// beyond `f64`, which is an error here and not in log-density code.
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

    /// `φ` of [`Self::Dispersion`].
    pub fn dispersion_phi(self) -> Result<f64, InvalidLikelihoodScale> {
        match self {
            Self::Dispersion { phi, .. } => Ok(phi.value()),
            other => Err(other.wrong_family("an exponential-dispersion phi")),
        }
    }

    /// `ln φ` of [`Self::Dispersion`].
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

    /// `ln φ` of a Gaussian whose dispersion is a value and not profiled: a fixed one under the
    /// identity link, any under another link.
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

/// A scale that is invalid or does not fit its family.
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

/// Whether a stored log-likelihood includes the constants that depend on the response alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogLikelihoodNormalization {
    Full,
    UserProvided,
}

/// A likelihood with its scale: what the inner solver fits.
///
/// During P-IRLS an estimated scale is replaced through `with_estimated_scale`, so the deviance,
/// the log-likelihood and the weights all read the current value from here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "UncheckedGlmLikelihoodSpec")]
pub struct GlmLikelihoodSpec {
    pub spec: LikelihoodSpec,
    pub scale: LikelihoodScaleMetadata,
}

/// The serialized shape of [`GlmLikelihoodSpec`]. Loading passes through
/// `GlmLikelihoodSpec::try_new`, so a contradictory family and scale is refused.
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
    /// The likelihood, if its family and scale agree (see [`Self::resolved_scale`]).
    pub fn try_new(
        spec: LikelihoodSpec,
        scale: LikelihoodScaleMetadata,
    ) -> Result<Self, InvalidLikelihoodScale> {
        let likelihood = Self { spec, scale };
        likelihood.resolved_scale()?;
        Ok(likelihood)
    }

    /// The likelihood with its family's default scale ([`LikelihoodSpec::default_scale_metadata`]).
    #[inline]
    pub fn canonical(spec: LikelihoodSpec) -> Self {
        let scale = spec.default_scale_metadata();
        Self { spec, scale }
    }

    /// The scale, checked against the family. Kernels read the scale only through this.
    ///
    /// # Errors
    ///
    /// A scalar that is not positive and finite, a scale variant of another family, or a Beta or
    /// negative-binomial value that differs in any bit from the one on the family variant.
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

            // σ and ν live on the family variant; there is no further dispersion.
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
            // Frozen for the λ search (#2369): `with_beta_phi_frozen_for_search` writes `phi` to
            // both places, and `estimated: false` keeps the inner solver from refreshing it.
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
    pub fn resolved_negbin_theta(&self) -> Result<f64, InvalidLikelihoodScale> {
        self.resolved_scale()?.negative_binomial_theta()
    }

    #[inline]
    pub fn resolved_beta_precision(&self) -> Result<f64, InvalidLikelihoodScale> {
        self.resolved_scale()?.beta_precision()
    }

    #[inline]
    pub fn link_function(&self) -> LinkFunction {
        self.spec.link_function()
    }

    /// The factor that turns the stored inverse penalized Hessian into the coefficient covariance:
    /// `Vb = H⁻¹ · scale`.
    ///
    /// `Vb` is the inverse Hessian of the penalized objective that the inner solver minimizes. The
    /// stored Hessian is `H = XᵀWX + S_λ` with the penalty unscaled (see
    /// `pirls::penalty::add_to_hessian`), so the IRLS weight `W` decides:
    ///
    /// * `W` carries the reciprocal dispersion or the full Fisher information. Then `H` is that
    ///   Hessian (mgcv's `XᵀW_sfX/φ + S_λ` for Gamma) and the scale is `1`. A second factor would
    ///   count the dispersion twice. So for Gamma (`W = prior·shape`), Tweedie
    ///   (`W = prior·μ^{2−p}/φ`), Beta, negative binomial (`W = μθ/(θ+μ)`, #802, #983), the generic
    ///   dispersion (`W = prior·h'²/(φ·V)`), and Poisson and Binomial (`φ ≡ 1`).
    /// * `W = prior` is free of the scale, as for the profiled Gaussian. Then `H` lacks the `σ²`,
    ///   and `Vb = H⁻¹ · σ̂²`.
    ///
    /// `profiled_gaussian_phi` is the profiled residual variance `σ̂²`, read only in the second
    /// case. The observation noise that predictive intervals use (`1/shape` for Gamma, `1/(1+φ)`
    /// for Beta) is another quantity; `dispersion()` and `dispersion_from_likelihood` report it.
    #[inline]
    pub fn coefficient_covariance_scale(
        &self,
        profiled_gaussian_phi: f64,
    ) -> Result<f64, InvalidLikelihoodScale> {
        match self.resolved_scale()? {
            ResolvedLikelihoodScale::ProfiledGaussian => {
                if profiled_gaussian_phi.is_finite() && profiled_gaussian_phi >= 0.0 {
                    Ok(profiled_gaussian_phi)
                } else {
                    Err(InvalidLikelihoodScale::new(format!(
                        "profiled Gaussian covariance scale must be finite and non-negative, got {profiled_gaussian_phi:?}"
                    )))
                }
            }
            ResolvedLikelihoodScale::FixedGaussian { .. }
            | ResolvedLikelihoodScale::Unit
            | ResolvedLikelihoodScale::Gamma { .. }
            | ResolvedLikelihoodScale::BetaPrecision { .. }
            | ResolvedLikelihoodScale::Tweedie { .. }
            | ResolvedLikelihoodScale::Dispersion { .. }
            | ResolvedLikelihoodScale::NegativeBinomial { .. }
            // Royston-Parmar stores the observed information of its own likelihood. Nothing is
            // profiled out, so `H⁻¹` is the covariance (#3568).
            | ResolvedLikelihoodScale::Unspecified => Ok(1.0),
        }
    }

    #[inline]
    pub fn gamma_shape(&self) -> Option<f64> {
        self.scale.gamma_shape()
    }

    /// The value of the scale that the data estimate: a Gamma shape, a Beta precision, a
    /// negative-binomial `theta` or a dispersion `phi`. `None` when the scale is fixed, profiled or
    /// absent.
    pub fn estimated_scale(&self) -> Result<Option<f64>, InvalidLikelihoodScale> {
        use ResolvedLikelihoodScale as Resolved;
        Ok(match self.resolved_scale()? {
            Resolved::Gamma {
                scale: ResolvedGammaScale::Shape(value),
                estimated: true,
            }
            | Resolved::Tweedie {
                phi: value,
                estimated: true,
            }
            | Resolved::Dispersion {
                phi: value,
                estimated: true,
            }
            | Resolved::BetaPrecision {
                precision: value,
                estimated: true,
            }
            | Resolved::NegativeBinomial {
                theta: value,
                estimated: true,
            } => Some(value.value()),
            _ => None,
        })
    }

    /// Install a new value of the scale that the data estimate. Beta and negative-binomial families
    /// carry their scale themselves, so it is set there too. A fixed, profiled or absent scale
    /// stays.
    #[must_use]
    pub fn with_estimated_scale(mut self, value: f64) -> Self {
        use LikelihoodScaleMetadata as Scale;
        self.scale = match (self.scale, &mut self.spec.response) {
            (Scale::EstimatedGammaShape { .. }, _) => Scale::EstimatedGammaShape { shape: value },
            (Scale::EstimatedTweediePhi { .. }, _) => Scale::EstimatedTweediePhi { phi: value },
            (Scale::EstimatedDispersion { .. }, _) => Scale::EstimatedDispersion { phi: value },
            (Scale::EstimatedBetaPhi { .. }, ResponseFamily::Beta { phi }) => {
                *phi = value;
                Scale::EstimatedBetaPhi { phi: value }
            }
            (
                Scale::EstimatedNegBinTheta { .. },
                ResponseFamily::NegativeBinomial { theta, .. },
            ) => {
                *theta = value;
                Scale::EstimatedNegBinTheta { theta: value }
            }
            (other, _) => other,
        };
        self
    }

    /// Set `σ` and `ν` on the Student-t family variant, where every P-IRLS expression reads them.
    /// The outer LAML search moves `(log σ, log ν)` and installs each trial point here. No other
    /// family changes.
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

    /// The Student-t `(σ, ν)`, checked to be finite and positive; `None` for every other family.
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

    /// Hold the estimated dispersion at `phi` while the smoothing parameters are searched.
    ///
    /// The five `with_*_frozen_for_search` functions do this for one family each, and leave every
    /// other family as it is. All but the negative-binomial one also leave a scale that is
    /// already fixed. An estimated scale becomes its fixed variant, which enters every weight,
    /// deviance and covariance the same way but which `GamWorkingModel::update_with_curvature`
    /// does not refresh in each inner solve. A refresh would take the scale from the warm-start η
    /// of that solve and make it move with ρ, while the analytic outer gradient holds it fixed:
    /// the projected gradient could not reach its tolerance. With the scale frozen,
    /// `F(ρ) = REML(ρ, scale)` is one function of ρ; mgcv holds the scale of a Tweedie or Gamma
    /// model in the same way. Except for the negative-binomial `theta`, the reported fit
    /// estimates the scale again at the converged η (`refine_dispersion_at_converged_eta`).
    #[inline]
    #[must_use]
    pub fn with_dispersion_phi_frozen_for_search(mut self, phi: f64) -> Self {
        if self.scale.dispersion_phi_is_estimated() {
            self.scale = LikelihoodScaleMetadata::FixedDispersion { phi };
        }
        self
    }

    /// [`Self::with_dispersion_phi_frozen_for_search`] for the Tweedie dispersion (#1477), which
    /// becomes `FixedDispersion`.
    ///
    /// Here a moving `phi` would also reward over-smoothing. The Tweedie LAML omits the saddlepoint
    /// normalizer `a(y,φ)` from `−ℓ(β̂)`, which is valid only for a fixed `phi`. A larger
    /// null-space `λ` that removes a real linear trend raises the residuals and so `phî`; the
    /// deviance term `[yθ−κ]/φ` shrinks with no normalizer to charge for it, and `λ` runs to its
    /// bound. The Gaussian profiled scale keeps its normalizer `(n−Mp)/2·log(2πφ̂)` and is safe.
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

    /// [`Self::with_dispersion_phi_frozen_for_search`] for the negative-binomial `theta` (#1082),
    /// which becomes `FixedNegBinTheta` with `theta_fixed = true`. The working response, the
    /// deviance and the penalty log-determinant all read it. The reported fit keeps this `theta`.
    /// A `theta` the user fixed is overwritten too, so call this only for an estimated one.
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

    /// [`Self::with_dispersion_phi_frozen_for_search`] for the Gamma shape `k = 1/φ` (#1074), which
    /// becomes `FixedGammaShape`.
    ///
    /// The working weight is `W = prior·k` and the log-likelihood without its constants
    /// `ℓ(β̂) = −k·½·D(ρ)`, since the saturated normalizer that depends on `k` is dropped (#359). A
    /// `k` that follows the warm-start η would make `H = k·XᵀX + λS` and the data fit `k·½D` jump
    /// with ρ while β̂ hardly moves, and `V(ρ)` would have spikes between its smooth basins.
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

    /// [`Self::with_dispersion_phi_frozen_for_search`] for the Beta precision (#2369), which
    /// becomes `FixedBetaPhi`. `phi` is set on the family variant and in the metadata, which
    /// `resolved_scale` needs to agree.
    ///
    /// The Beta precision does not factor out of the mean: the score is
    /// `∂ℓ/∂β = phi·Σ xᵢ(y*ᵢ − μ*ᵢ)` with `μ*ᵢ = ψ(μᵢφ) − ψ((1−μᵢ)φ)`. A `phi` that follows the
    /// warm-start η would move β̂(ρ) itself, not only the data fit and the log-determinant.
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

    /// #2470: only the scale metadata says whether the fit estimated a
    /// dispersion that multiplies the covariance. The same Gamma shape is
    /// estimated in one fit and handed over in another. A negative-binomial
    /// `θ` is a variance-function parameter: its `φ` is 1 and never fitted.
    #[test]
    fn the_wald_scale_is_estimated_exactly_where_the_fit_estimated_a_dispersion_2470() {
        for scale in [
            LikelihoodScaleMetadata::ProfiledGaussian,
            LikelihoodScaleMetadata::EstimatedGammaShape { shape: 3.0 },
            LikelihoodScaleMetadata::EstimatedBetaPhi { phi: 4.0 },
            LikelihoodScaleMetadata::EstimatedTweediePhi { phi: 0.75 },
        ] {
            assert!(scale.wald_scale_is_estimated(), "{scale:?}");
        }
        for scale in [
            LikelihoodScaleMetadata::FixedDispersion { phi: 1.5 },
            LikelihoodScaleMetadata::FixedGammaShape { shape: 3.0 },
            LikelihoodScaleMetadata::FixedBetaPhi { phi: 4.0 },
            LikelihoodScaleMetadata::Unspecified,
        ] {
            assert!(!scale.wald_scale_is_estimated(), "{scale:?}");
        }
        for scale in [
            LikelihoodScaleMetadata::EstimatedNegBinTheta { theta: 2.0 },
            LikelihoodScaleMetadata::FixedNegBinTheta { theta: 2.0 },
        ] {
            assert_eq!(scale.fixed_phi(), Some(1.0));
            assert!(!scale.wald_scale_is_estimated(), "{scale:?}");
        }
    }

    #[test]
    fn a_latent_cloglog_sd_is_finite_and_non_negative() {
        for (sd, ok) in [
            (0.0, true),
            (1.5, true),
            (-0.1, false),
            (f64::INFINITY, false),
            (f64::NAN, false),
        ] {
            assert_eq!(LatentCLogLogState::new(sd).is_ok(), ok, "sd {sd}");
        }
    }

    #[test]
    fn a_tweedie_power_lies_strictly_between_one_and_two() {
        for p in [1.1, 1.5, 1.9] {
            assert!(is_valid_tweedie_power(p), "{p}");
        }
        for p in [1.0, 2.0, 0.5, 2.5, -1.0, f64::INFINITY] {
            assert!(!is_valid_tweedie_power(p), "{p}");
        }
    }

    #[test]
    fn standard_links_convert_back_and_state_bearing_links_are_refused() {
        for link in [
            StandardLink::Logit,
            StandardLink::Probit,
            StandardLink::CLogLog,
            StandardLink::Identity,
            StandardLink::Log,
        ] {
            assert_eq!(StandardLink::try_from(link.as_link_function()), Ok(link));
        }
        assert!(StandardLink::try_from(LinkFunction::Sas).is_err());
        assert!(StandardLink::try_from(LinkFunction::BetaLogistic).is_err());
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

    #[test]
    fn the_response_column_infers_its_family() {
        use ResponseColumnKind as K;
        use ResponseFamily as R;
        let labels = vec!["yes".to_string(), "no".to_string()];
        let cases = [
            (vec![0.0_f64, 1.0], K::Binary, R::Binomial),
            (vec![0.0, 1.0, 1.0], K::Categorical { levels: labels }, R::Binomial),
            (vec![0.0, 1.0, 0.0, 1.0, 0.0], K::Numeric, R::Binomial),
            (vec![0.0, 1.0, 2.0, 3.0, 5.0], K::Numeric, R::Poisson),
            (vec![1.5, 2.3, 3.7], K::Numeric, R::Gaussian),
            (vec![-1.0, 0.0, 1.0], K::Numeric, R::Gaussian),
            // One ulp below 1 is not a binary label.
            (vec![0.0, 1.0 - f64::EPSILON / 2.0], K::Numeric, R::Gaussian),
        ];
        for (y, kind, expected) in cases {
            let inferred = ResponseFamily::infer_from_response(arr1(&y).view(), kind)
                .expect("the column infers a family");
            assert_eq!(inferred, expected, "{y:?}");
        }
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

    /// Poisson takes the finite non-negative reals: a non-integer response is
    /// evaluated through the `ln Γ(y+1)` continuation (gam#4572).
    #[test]
    fn each_family_accepts_exactly_its_support() {
        use ResponseFamily as R;
        let beta = R::Beta { phi: 1.0 };
        let cases: [(R, &[f64], usize); 17] = [
            (R::Gaussian, &[-100.0, 0.0, 100.0], 0),
            (R::Gamma, &[0.0, 1.0, 2.0], 1),
            (R::Gamma, &[-1.0, 1.0], 1),
            (R::Gamma, &[0.1, 1.0, 100.0], 0),
            (R::Binomial, &[0.0, 0.5, 1.0], 0),
            (R::Binomial, &[0.0, -0.1, 1.1], 2),
            (beta.clone(), &[0.0, 0.5], 1),
            (beta.clone(), &[0.5, 1.0], 1),
            (beta, &[0.1, 0.5, 0.9], 0),
            (R::Tweedie { p: 1.5 }, &[0.0, 0.25, 2.5], 0),
            (R::Poisson, &[0.0, 1.0, 2.5, 4.0], 0),
            (R::Poisson, &[0.0, -0.5, 3.0], 1),
            (R::InverseGaussian, &[0.5, 2.0], 0),
            (R::InverseGaussian, &[1.0, 0.0], 1),
            (R::InverseGaussian, &[1.0, -1.0], 1),
            (R::InverseGaussian, &[1.0, f64::NAN], 1),
            (R::InverseGaussian, &[1.0, f64::INFINITY], 1),
        ];
        for (family, y, violations) in cases {
            let y = arr1(y);
            let found = family
                .validate_response_support(y.view(), unit_weights(&y).view())
                .map_or_else(|refused| refused.total_violations, |()| 0);
            assert_eq!(found, violations, "{} at {y}", family.name());
        }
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

    /// A log rate or a logit has no finite optimum where every count is zero or
    /// every label is the same.
    #[test]
    fn a_response_is_degenerate_only_where_its_family_has_no_finite_optimum() {
        use ResponseDegeneracyKind as K;
        use ResponseFamily as R;
        let negative_binomial = R::NegativeBinomial { theta: 1.0, theta_fixed: true };
        for (family, y, expected) in [
            (R::Binomial, [0.0, 0.0, 0.0], Some(K::BinomialAllZeros)),
            (R::Binomial, [1.0, 1.0, 1.0], Some(K::BinomialAllOnes)),
            (R::Binomial, [0.0, 1.0, 0.0], None),
            (R::Binomial, [0.0, 0.5, 0.75], None),
            (R::Binomial, [1.0, 1.0 - f64::EPSILON / 2.0, 1.0], None),
            (R::Poisson, [0.0, 0.0, 0.0], Some(K::PoissonAllZeros)),
            (R::Poisson, [0.0, 0.0, 2.0], None),
            (negative_binomial.clone(), [0.0, 0.0, 0.0], Some(K::NegativeBinomialAllZeros)),
            (negative_binomial, [0.0, 0.0, 2.0], None),
        ] {
            let y = arr1(&y);
            let refused = family
                .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                .err();
            assert_eq!(
                refused.as_ref().map(|refused| std::mem::discriminant(&refused.kind)),
                expected.as_ref().map(std::mem::discriminant),
                "{} at {y}: {refused:?}",
                family.name()
            );
            if matches!(expected, Some(K::PoissonAllZeros)) {
                let message = refused.expect("a refusal").message_for("count");
                assert!(message.contains("at least one positive count"), "{message}");
            }
        }
    }

    /// A constant response has a well-posed fit (#1856), and the Gaussian REML
    /// criterion is equivariant under `y -> c*y`, so the same relative pattern
    /// is accepted at every scale (#332).
    #[test]
    fn gaussian_degeneracy_has_no_absolute_spread_floor() {
        let pattern = arr1(&[5.0_f64, 5.1, 4.9, 5.2, 4.8]);
        let mut responses = vec![arr1(&[1.0_f64, 1.0, 1.0])];
        responses.extend([1.0e-300, 1.0e-13, 1.0, 1.0e13, 1.0e300].map(|scale: f64| &pattern * scale));
        for y in responses {
            assert!(
                ResponseFamily::Gaussian
                    .validate_response_degeneracy(y.view(), unit_weights(&y).view())
                    .is_ok(),
                "{y:e}"
            );
        }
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

    /// A reported mean interval is clamped to the closed unit interval for the
    /// two families whose mean is a probability or a proportion.
    #[test]
    fn mean_clamp_bounds_are_the_closed_unit_interval_or_none() {
        for (family, bounds) in [
            (ResponseFamily::Binomial, Some((0.0, 1.0))),
            (ResponseFamily::Beta { phi: 2.0 }, Some((0.0, 1.0))),
            (ResponseFamily::Gaussian, None),
            (ResponseFamily::Poisson, None),
        ] {
            assert_eq!(family.mean_clamp_bounds(), bounds, "{}", family.name());
        }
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

    #[test]
    fn a_binomial_spec_takes_logit_and_refuses_log_and_identity() {
        for (link, ok) in [
            (StandardLink::Logit, true),
            (StandardLink::Log, false),
            (StandardLink::Identity, false),
        ] {
            let spec = inverse_link_to_binomial_spec(&InverseLink::Standard(link));
            assert_eq!(spec.is_ok(), ok, "{link:?}");
        }
    }

    /// Every spelling of "no prior on this coordinate" answers the same on the
    /// upper tail (#2450). The lower tail's law admits the priors whose cost is
    /// `rate·λ`, and their slope in `λ` is the rate.
    #[test]
    fn a_prior_enters_the_tail_laws_by_its_own_gradient_2450() {
        let gamma = |shape: f64, rate: f64| RhoPrior::GammaPrecision { shape, rate };
        let normal = RhoPrior::Normal { mean: 0.0, sd: 3.0 };
        let complexity = RhoPrior::PenalizedComplexity { upper: 10.0, tail_prob: 0.01 };
        for (prior, upper_vanishes, lower_rate) in [
            (RhoPrior::Flat, true, Some(0.0)),
            (gamma(1.0, 0.0), true, Some(0.0)),
            (gamma(1.0, 0.75), false, Some(0.75)),
            // The constant ρ-gradient `−(shape − 1)` stays.
            (gamma(2.0, 0.75), false, None),
            (normal.clone(), false, None),
            (complexity, false, None),
        ] {
            assert_eq!(prior.upper_tail_gradient_vanishes(0), upper_vanishes, "{prior:?}");
            assert_eq!(prior.lower_tail_linear_rate(0), lower_rate, "{prior:?}");
        }
        // Each coordinate answers for itself, and one that does not exist is not flat.
        let mixed = RhoPrior::Independent(vec![RhoPrior::Flat, normal.clone()]);
        assert_eq!([0, 1, 2].map(|k| mixed.upper_tail_gradient_vanishes(k)), [true, false, false]);
        assert!(!mixed.upper_tail_gradient_vanishes_everywhere(2));
        let mixed = RhoPrior::Independent(vec![gamma(1.0, 2.0), normal]);
        assert_eq!([0, 1, 2].map(|k| mixed.lower_tail_linear_rate(k)), [Some(2.0), None, None]);
    }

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
            ("binomial-logit", "logit"),
            ("binomial-probit", "probit"),
            ("Binomial-CLogLog", "cloglog"),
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
        for (response, link, admitted) in [
            (R::Beta { phi: 1.0 }, StandardLink::Logit, true),
            (R::Binomial, StandardLink::Probit, true),
            (R::Binomial, StandardLink::CLogLog, true),
            (R::Tweedie { p: 1.5 }, StandardLink::Identity, false),
        ] {
            let cell = LikelihoodSpec::try_new(response, InverseLink::Standard(link));
            assert_eq!(cell.is_ok(), admitted, "{link:?}: {cell:?}");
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
    fn a_refused_cell_says_what_to_write_instead() {
        use ResponseFamily as R;
        let negative_binomial = R::NegativeBinomial { theta: 1.0, theta_fixed: false };
        for (response, link, advice) in [
            (
                R::Gamma,
                StandardLink::Logit,
                "legal links for `gamma`: identity|log|sqrt|inverse|inverse-squared",
            ),
            (negative_binomial, StandardLink::Inverse, "legal links for `negative-binomial`: log"),
            (
                R::Binomial,
                StandardLink::Identity,
                "a linear probability GAM is a Gaussian model and should be spelled as one",
            ),
        ] {
            let message = LikelihoodSpec::try_new(response, InverseLink::Standard(link))
                .unwrap_err()
                .to_string();
            assert!(message.contains(advice), "{message}");
        }
    }
}

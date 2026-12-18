//! Certified full conformal for the non-Gaussian families of the predict route
//! (`model.predict(interval="conformal", training_data=...)`,
//! `gam predict --conformal`).
//!
//! # The fitting map
//!
//! At the fitted penalty `Ŝ` (frozen at the training fit) the augmented fit for
//! a candidate response `z` at the test row `(x_*, o_*)` is
//!
//! ```text
//!   β̂(z) = argmin_β  Σ_{i≤n} ℓ(x_iβ + o_i; y_i) + ℓ(x_*β + o_*; z) + ½ βᵀŜβ
//! ```
//!
//! with `ℓ` the family's negative log-likelihood at unit dispersion. A fixed
//! dispersion `φ` only rescales the likelihood, so it is folded into `Ŝ`
//! (`Ŝ = φ·Sλ`) and the minimiser is the fit's own. Every `ℓ` here is convex in
//! `η` and `Ŝ ⪰ 0`, so `β̂(z)` is unique whenever it exists.
//!
//! # The score, and why it is symmetric
//!
//! The conformity score of an augmented point `j` is `|u_j|` with
//! `u_j = −∂ℓ/∂η (x_jβ̂ + o_j; y_j)`, the working score of that point at the
//! augmented fit:
//!
//! | family            | `u`                    | as a residual                  |
//! |-------------------|------------------------|--------------------------------|
//! | Bernoulli (logit) | `y − μ`                | raw residual                   |
//! | Poisson (log)     | `y − μ`                | `(y − μ)·μ/V(μ)`               |
//! | NB(θ) (log)       | `θ(y − μ)/(θ + μ)`     | `(y − μ)·μ/V(μ)`               |
//! | Gamma (log)       | `y/μ − 1`              | Pearson `(y − μ)/√V(μ)`, `V = μ²` |
//!
//! The augmented fit is the minimiser of a sum over the `n + 1` points plus a
//! penalty that does not look at them, so it is a symmetric function of the
//! multiset of points; each point's score is the same fixed function of that
//! point and the fit. Permuting the points permutes the scores, which is the
//! exchangeability the conformal rank argument needs. The working score is
//! also strictly increasing in the candidate (`du_*/dz > 0`), which is what
//! turns the candidate line into a monotone walk and makes the tails provable.
//!
//! The penalty is frozen at the training fit, whose smoothing parameters saw
//! the n training responses and not the test response. A row of a fit that
//! selected a smoothing parameter (except under the re-selecting maps below) or
//! a negative-binomial θ therefore reports
//! a typed refusal certificate: the numerical enclosure uses a frozen map
//! without a guarantee for training-selected strengths. The maps below
//! re-select their strengths; see [`ConformalGlmFamily::certificate`].
//!
//! # Strength re-selection, and the level walk it forces
//!
//! With selected smoothing strengths, each candidate level is fitted at the
//! strengths the augmented data select: the LAML objective over `ρ ∈ R^K` at
//! `Σ_k e^{ρ_k} S_k`, each component at unit Frobenius norm and each coordinate
//! bounded to its own resolvability interval (gam#4103). Scaling a stored penalty
//! changes neither its shape nor the deterministic zero coefficient start. The
//! criterion carries its exact gradient and Hessian, and the shared outer solver
//! certifies a local solution; this is not a proof of global LAML minimization.
//! Selection failures propagate as errors, without a frozen-fit replacement. The
//! score comparison remains a conservative numerical enclosure, now for the
//! re-selecting fitting map.
//!
//! One strength needs only the fitted penalty, which is its component up to
//! scale. Several need the components themselves, because the criterion's
//! `log|Σ_k e^{ρ_k}S_k|₊` is not a function of their sum; a payload written
//! before they were carried (v39 or older) keeps
//! [`ConformalRefusal::MultiPenalty`].
//!
//! Counts are unbounded, so their walk has to end, and a strength that moved
//! with every level would never let it: at each fixed strength the test score
//! rises with the candidate, but nothing orders the scores of two levels fitted
//! at different strengths. The strengths of a count family are therefore selected
//! on the augmented responses rounded and then capped. Each count `y` is rounded
//! down to a multiple of `⌊√y⌋`, by less than the spread of a Poisson count at
//! that mean and not at all below 4, and the cap is the second largest rounded
//! response. The rounding is one fixed function and the cap a function of the
//! multiset of augmented responses, so the fitting map stays symmetric and the
//! rank argument is untouched; the fit and the scores use the responses as they
//! are. All candidates that round alike share one strength, so the levels up to
//! `m` take about `3√m` searches and not `m`. Once the candidate reaches the
//! step of the largest labeled count the capped responses no longer contain it
//! and every larger level is fitted at one strength. Within a step, and from
//! there on, the frozen-penalty walk below decides the levels together, and the
//! last walk closes on its own tail.
//!
//! Re-selection applies to the families whose likelihood carries no nuisance
//! parameter beside the strength — Bernoulli-logit and Poisson-log. The Gamma
//! dispersion and the negative-binomial θ are themselves estimated from the
//! responses, so re-selecting the strength alone would move the asymmetry
//! rather than remove it, and those rows keep their frozen-penalty refusal.
//!
//! Two steps of counts have different strengths and share no score map, so each
//! is decided by its own walk. Scaling the penalty
//! leaves its zero rows and columns zero, so the unpenalised intercept that the
//! tail argument needs is the same column at every strength.
//!
//! Symmetry requires a fixed basis and penalty shape that treat all augmented
//! rows symmetrically. Removing the fitted strength cannot make a learned,
//! training-only basis or penalty shape symmetric. Coverage statements are
//! marginal under exchangeability, not conditional on the test features.
//!
//! # Certified solves
//!
//! Each augmented problem is solved by damped Newton, and the answer carries a
//! proof of how far it can be from the true minimiser. At an iterate `β̃` with
//! Hessian `H̃`, gradient `g`, `ν = ‖g‖_{H̃⁻¹}` and per-row leverage
//! `l_i = ‖x_i‖_{H̃⁻¹}`: every `w = ∂²ℓ/∂η²` here satisfies
//! `|d ln w/dη| ≤ 1`, so on the `H̃`-ball of radius `R` each weight stays within
//! a factor `e^{l_i R}` of its value at `β̃`. With `R = 4ν` and
//! `max_i l_i · R ≤ ln 2` the Hessian is `⪰ ½H̃` on the ball, and then the
//! minimiser exists and lies within `‖β̂ − β̃‖_{H̃} ≤ 2ν =: e`. It follows that
//! `|Δη_i| ≤ l_i e` and `|Δu_i| ≤ 2 w̃_i l_i e` for every row. A rank decision
//! is taken only when these bounds cannot flip it; otherwise the candidate
//! stays in the set (it can only be conservative, never wrong).
//!
//! # The candidate support
//!
//! * Bernoulli: both levels `{0, 1}` are tested, each at its own `ρ̂(z)` when
//!   the map re-selects.
//! * Poisson under the honest map: the levels are walked as the frozen counts
//!   are, one step of counts with its own `ρ̂` at a time, and the levels from the
//!   step of the largest labeled count on in one walk.
//! * Poisson (frozen) and NB: the counts are walked in the test-score coordinate, from
//!   the score of the count `0` up to a tail score derived from the data,
//!   beyond which no count can be in the set:
//!   - NB: `u ∈ (−θ, y)`, so once the test score reaches `max(max y, θ)` no
//!     training score can match it;
//!   - Poisson and NB (with an unpenalised intercept): the intercept KKT row
//!     `Σ u_i + u_* = 0` and `u_i < y_i` bound the number of training scores at
//!     least `s` by `1 + Σy/s`, which drops below the rank the set needs once
//!     `s ≥ max(max y, Σy/K)`. NB takes the smaller of its two tails, which
//!     keeps the enumeration short when a near-Poisson fit estimates a large
//!     `θ`.
//!   The score interval is bisected as for Gamma below, one certified solve
//!   deciding a whole sub-interval, and a run of member pieces covers the
//!   counts strictly inside the images of its end scores. The counts inside an
//!   end image's slack, inside an undecided sliver, or tied with a training
//!   row are each decided by their own solve, so the work follows the set's
//!   boundaries rather than the width of the count range. Without a provable
//!   tail the set is honestly `[0, ∞)`.
//! * Gamma: the candidate line is walked in the test-score coordinate
//!   `s = u_* ∈ (−1, ∞)`, where the augmented problem is the training fit tilted
//!   by `−s·η_*` (same KKT system as the response problem at
//!   `z = μ_*(1 + s)`). The intercept KKT row and `u_i > −1` exclude every
//!   `s ≥ max(1, (n − r)/(r + 1))`. The interval `[−1, s_top]` is bisected,
//!   certifying a whole sub-interval per solve, until each piece is decided or
//!   its width is below the anchor's own error. `z` is increasing in `s`, so a
//!   run of included pieces maps to `[z(s_lo), z(s_hi)]`; each endpoint is
//!   mapped by its own certified solve at that `s`, so the set's edges are
//!   exact boundaries to solver accuracy.
//!
//! # Independent randomization and numerical ties
//!
//! All families use one `U` per inversion, shared by all candidate labels:
//! [`conformal_tie_uniform`] of the test row's position in the request, a
//! fixed function of that position and of nothing in the data. Averaged over
//! `U`, exact smoothed ranks have marginal coverage `1 − α` for exchangeable
//! supplied rows and a fitting map symmetric in all augmented rows; at the
//! row's fixed `U` it is within `1/(n + 1)` of that (see
//! [`conformal_tie_uniform`]). This is not a conditional-on-features
//! guarantee; a training-only learned basis or penalty need not be symmetric.
//! Numerical uncertainty is retained as a conservative enclosure, so this
//! implementation does not claim exact coverage. Gamma uses the same independent-U
//! threshold with conservative tie bounds. Fixed-U entry points support reproducible
//! tests without deriving randomization from the observations.

use std::ops::Range;

use faer::Side;
use ndarray::{ArcArray2, Array1, Array2, ArrayView1, Axis, s};

use gam_linalg::faer_ndarray::{
    FaerCholesky, FaerCholeskyFactor, FaerEigh, fast_atv, fast_av, fast_xt_diag_x,
};
use gam_math::special::{logistic as sigmoid, softplus};
use gam_problem::types::LikelihoodSpec;
use gam_problem::FamilySpecKind;
use gam_runtime::resource::{LIBRARY_ROW_CHUNK_TARGET_BYTES, rows_for_target_bytes};
use opt::{BacktrackConfig, backtracking_line_search};

use super::full_conformal::{
    ConformalCertificate, ConformalInterval, ConformalRefusal, conformal_rank_threshold,
    conformal_tie_uniform, validate_tie_uniform,
};

/// Maximum damped-Newton iterations for a cold augmented GLM fit.
const GLM_NEWTON_MAX_ITERS: usize = 200;

/// Maximum Armijo backtracking halvings per cold Newton iteration.
const GLM_NEWTON_MAX_BACKTRACKS: usize = 60;

/// Strict scale-invariant KKT tolerance declaring convergence, applied to the
/// RAW penalized gradient (dimension-scaled OR natural-scale relative — the
/// same certificate the main P-IRLS solver uses). NOT a tolerance on the
/// preconditioned Newton step.
const GLM_CONVERGENCE_RTOL: f64 = 1e-12;

/// Armijo sufficient-decrease constant for the cold-fit line search —
/// sourced from the shared optimizer constants so the workspace has exactly
/// one `c₁`.
const GLM_ARMIJO_C1: f64 = opt::constants::ARMIJO_C1;

#[inline]
fn vec_norm(v: &Array1<f64>) -> f64 {
    v.dot(v).sqrt()
}

/// A non-Gaussian family the certified full-conformal set supports. Each has a
/// negative log-likelihood convex in `η` whose curvature satisfies
/// `|d ln w/dη| ≤ 1`, which the solve certificate relies on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConformalGlmFamily {
    BernoulliLogit,
    PoissonLog,
    NegativeBinomialLog { theta: f64 },
    GammaLog,
}

impl ConformalGlmFamily {
    /// The conformal family of a fitted likelihood; `None` for every family
    /// this arm does not support (the negative log-likelihood of the
    /// inverse-Gaussian log link, for one, is not convex in `η`).
    pub fn from_likelihood(spec: &LikelihoodSpec) -> Option<Self> {
        match spec.kind() {
            FamilySpecKind::BinomialLogit => Some(Self::BernoulliLogit),
            FamilySpecKind::PoissonLog => Some(Self::PoissonLog),
            FamilySpecKind::NegativeBinomialLog { theta } => {
                Some(Self::NegativeBinomialLog { theta })
            }
            FamilySpecKind::GammaLog => Some(Self::GammaLog),
            _ => None,
        }
    }

    /// What this arm's set guarantees for a fit that selected `penalty_count`
    /// smoothing parameters (`None` for a payload that did not record it), with
    /// `component_count` the per-penalty blocks the payload carries.
    ///
    /// With no smoothing parameter the frozen-penalty fitting map selects
    /// nothing from the responses (the Gamma dispersion does not enter an
    /// unpenalized fit, and the score is dispersion-free), so the numerical set is
    /// a conservative enclosure. The selected strengths are re-selected on the
    /// augmented rows for the two families whose likelihood has no nuisance
    /// parameter beside them — Bernoulli and Poisson. The Gamma dispersion and
    /// the negative-binomial θ are themselves estimated from the responses, so
    /// re-selecting the strengths alone would move the asymmetry rather than
    /// remove it; those rows keep [`ConformalRefusal::GlmFrozenPenalty`].
    ///
    /// One strength re-selects off the frozen sum alone, because its criterion's
    /// `log|e^ρS|₊` is `rank(S)·ρ` plus a constant. Several need the components:
    /// `log|Σ_k e^{ρ_k}S_k|₊` is a function of the blocks, which their sum has
    /// lost (#2644). So more than one strength is honest only when the payload
    /// carries one component per strength, and keeps
    /// [`ConformalRefusal::MultiPenalty`] otherwise (gam#4103).
    pub fn certificate(
        self,
        penalty_count: Option<usize>,
        component_count: usize,
    ) -> ConformalCertificate {
        match (self, penalty_count) {
            (_, None) => ConformalCertificate::Refused(ConformalRefusal::UnknownPenaltyStructure),
            (Self::NegativeBinomialLog { .. }, _) => {
                ConformalCertificate::Refused(ConformalRefusal::GlmFrozenPenalty)
            }
            (_, Some(0)) => ConformalCertificate::ConservativeFrozen,
            (Self::BernoulliLogit | Self::PoissonLog, Some(1)) => ConformalCertificate::HonestRefit,
            (Self::BernoulliLogit | Self::PoissonLog, Some(count)) if count == component_count => {
                ConformalCertificate::HonestRefit
            }
            (Self::BernoulliLogit | Self::PoissonLog, Some(_)) => {
                ConformalCertificate::Refused(ConformalRefusal::MultiPenalty)
            }
            (_, Some(_)) => ConformalCertificate::Refused(ConformalRefusal::GlmFrozenPenalty),
        }
    }

    fn is_discrete(self) -> bool {
        !matches!(self, Self::GammaLog)
    }

    fn name(self) -> &'static str {
        match self {
            Self::BernoulliLogit => "binomial-logit",
            Self::PoissonLog => "poisson-log",
            Self::NegativeBinomialLog { .. } => "negative-binomial-log",
            Self::GammaLog => "gamma-log",
        }
    }

    fn validate_response(self, y: f64) -> Result<(), String> {
        let ok = match self {
            Self::BernoulliLogit => y == 0.0 || y == 1.0,
            Self::PoissonLog | Self::NegativeBinomialLog { .. } => {
                y.is_finite() && y >= 0.0 && y.fract() == 0.0
            }
            Self::GammaLog => y.is_finite() && y > 0.0,
        };
        if ok {
            Ok(())
        } else {
            let support = match self {
                Self::BernoulliLogit => "0 or 1",
                Self::PoissonLog | Self::NegativeBinomialLog { .. } => "a non-negative integer",
                Self::GammaLog => "positive and finite",
            };
            Err(format!(
                "{} full conformal: labeled response {y} is not {support}",
                self.name()
            ))
        }
    }

    /// `ℓ(η; y)` up to terms free of `η`.
    fn nll(self, eta: f64, y: f64) -> f64 {
        match self {
            Self::BernoulliLogit => softplus(eta) - y * eta,
            Self::PoissonLog => eta.exp() - y * eta,
            Self::NegativeBinomialLog { theta } => {
                (y + theta) * softplus(eta - theta.ln()) - y * eta
            }
            Self::GammaLog => y * (-eta).exp() + eta,
        }
    }

    /// Working score `u = −∂ℓ/∂η` and curvature `w = ∂²ℓ/∂η²`.
    fn score_weight(self, eta: f64, y: f64) -> (f64, f64) {
        match self {
            Self::BernoulliLogit => {
                let p = sigmoid(eta);
                (y - p, p * sigmoid(-eta))
            }
            Self::PoissonLog => {
                let mu = eta.exp();
                (y - mu, mu)
            }
            Self::NegativeBinomialLog { theta } => {
                let t = eta - theta.ln();
                let p = sigmoid(t);
                let q = sigmoid(-t);
                (y * q - theta * p, (y + theta) * p * q)
            }
            Self::GammaLog => {
                let r = y * (-eta).exp();
                (r - 1.0, r)
            }
        }
    }

    /// Sum of the nonnegative operands of the score, before cancellation.
    fn score_operand_scale(self, eta: f64, y: f64) -> f64 {
        match self {
            Self::BernoulliLogit => y + sigmoid(eta),
            Self::PoissonLog => y + eta.exp(),
            Self::NegativeBinomialLog { theta } => {
                let t = eta - theta.ln();
                y * sigmoid(-t) + theta * sigmoid(t)
            }
            Self::GammaLog => y * (-eta).exp() + 1.0,
        }
    }

    /// Response-scale mean `μ(η)`.
    pub fn mean(self, eta: f64) -> f64 {
        match self {
            Self::BernoulliLogit => sigmoid(eta),
            _ => eta.exp(),
        }
    }

    /// The IRLS curvature `w = ∂²ℓ/∂η²` and its first two `η`-derivatives —
    /// the only family-specific content of the honest map's Laplace-REML jet
    /// ([`GlmFullConformalSubstrate::laml_jet`]).
    ///
    /// Bernoulli-logit: `w = σ(η)σ(−η)`, `w′ = w(1 − 2μ)`, `w″ = w(1 − 6w)`.
    /// Poisson-log: `w = μ = e^η`, which is its own derivative, so
    /// `w = w′ = w″ = μ`.
    ///
    /// `None` for the families the honest map does not build
    /// ([`Self::certificate`] refuses them before a jet is ever asked for), so
    /// this returns a curvature only where one is used rather than carrying an
    /// unreachable arm.
    fn weight_jet(self, eta: f64) -> Option<(f64, f64, f64)> {
        match self {
            Self::BernoulliLogit => {
                let w = sigmoid(eta) * sigmoid(-eta);
                let mu = sigmoid(eta);
                Some((w, w * (1.0 - 2.0 * mu), w * (1.0 - 6.0 * w)))
            }
            Self::PoissonLog => {
                let mu = eta.exp();
                Some((mu, mu, mu))
            }
            Self::NegativeBinomialLog { .. } | Self::GammaLog => None,
        }
    }

    /// The response whose working score at `η` is `s` (the inverse of
    /// `z ↦ u(η; z)`). Increasing in `η` wherever `s` is a reachable score.
    fn response_of_score(self, eta: f64, s: f64) -> f64 {
        match self {
            Self::BernoulliLogit => sigmoid(eta) + s,
            Self::PoissonLog => eta.exp() + s,
            Self::NegativeBinomialLog { theta } => {
                let mu = eta.exp();
                mu + s * (theta + mu) / theta
            }
            Self::GammaLog => eta.exp() * (1.0 + s),
        }
    }

    /// An enclosure of the responses at `η ∈ [eta_lo, eta_hi]` and `s ∈
    /// [s_lo, s_hi]` that also holds in floating point: the computed ends are
    /// widened by a rounding bound on `exp`, the products and the sums, so a
    /// count sitting exactly on an end (the count `0` at the score of `0`)
    /// is never rounded out of it. No response is negative.
    fn response_enclosure(self, eta_lo: f64, eta_hi: f64, s_lo: f64, s_hi: f64) -> (f64, f64) {
        let pad = |eta: f64, s: f64| {
            let mu = eta.exp();
            let scale = match self {
                Self::NegativeBinomialLog { theta } => mu + s.abs() * (theta + mu) / theta,
                Self::GammaLog => mu * (1.0 + s.abs()),
                _ => mu + s.abs(),
            };
            16.0 * f64::EPSILON * scale * (1.0 + eta.abs())
        };
        (
            (self.response_of_score(eta_lo, s_lo) - pad(eta_lo, s_lo)).max(0.0),
            self.response_of_score(eta_hi, s_hi) + pad(eta_hi, s_hi),
        )
    }

    /// The whole response support, returned when no candidate can be excluded.
    fn whole_support(self) -> Vec<ConformalInterval> {
        let hi = match self {
            Self::BernoulliLogit => 1.0,
            _ => f64::INFINITY,
        };
        vec![ConformalInterval::closed(0.0, hi)]
    }
}

/// How the test point enters the augmented problem.
#[derive(Clone, Copy, Debug)]
enum Augmentation {
    /// The test row carries the candidate response `z`.
    Response(f64),
    /// The test row's score is fixed at `s`: the objective gains `−s·η_*` and
    /// the test row leaves the Hessian. Its minimiser is the `Response` fit at
    /// the `z` whose score there is `s`.
    Tilt(f64),
}

/// The test row of one prediction.
struct TestRow<'a> {
    x: &'a Array1<f64>,
    offset: f64,
}

/// A certified solve of one augmented problem at the iterate `β̃`.
struct Node {
    beta: Array1<f64>,
    eta_star: f64,
    /// Training working scores `ũ_i`, curvatures `w̃_i` and leverages `l_i`.
    score: Array1<f64>,
    weight: Array1<f64>,
    lever: Array1<f64>,
    lever_star: f64,
    /// `ũ_*` for a response solve, the fixed `s` for a tilt.
    score_star: f64,
    /// `w̃_*` for a response solve; zero for a tilt (the row is not in `H̃`).
    weight_star: f64,
    /// `e = 2ν`, the certified `H̃`-norm distance to the minimiser.
    error: f64,
    /// Largest leverage over the rows in the Hessian.
    max_lever_hessian: f64,
}

impl Node {
    /// Whether a `H̃`-norm error of `e` keeps every Hessian row's curvature
    /// within a factor two on the ball of radius `2e` (see the module doc).
    fn certifies(&self, e: f64) -> bool {
        e.is_finite() && self.max_lever_hessian * 2.0 * e <= std::f64::consts::LN_2
    }

    /// Largest training-score error the anchor's own residual allows.
    fn score_floor(&self) -> f64 {
        let mut floor = 0.0_f64;
        for i in 0..self.score.len() {
            floor = floor.max(2.0 * self.weight[i] * self.lever[i] * self.error);
        }
        floor
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Verdict {
    Member,
    NonMember,
    Undecided,
}

/// Gradient-side quantities at one iterate.
struct State {
    score: Array1<f64>,
    weight: Array1<f64>,
    eta_star: f64,
    score_star: f64,
    weight_star: f64,
    grad: Array1<f64>,
    natural_scale: f64,
}

/// Full-conformal prediction set of one test row.
#[derive(Clone, Debug)]
pub struct GlmFullConformalSet {
    /// Maximal pieces of the set, sorted and disjoint. For the discrete
    /// families each piece is a run of consecutive integers `lo..=hi`.
    pub intervals: Vec<ConformalInterval>,
    pub alpha: f64,
    /// The validated fitting-map certificate for this inversion.
    pub certificate: ConformalCertificate,
}

/// The smoothing strengths the honest map re-selects per candidate level
/// (gam#4103).
#[derive(Clone, Debug)]
struct Reselection {
    /// The penalty of each strength at unit Frobenius norm, `S_k/‖S_k‖_F`; the
    /// map fits at `Σ_k e^{ρ_k} S_k`, formed from these. A lone strength's is
    /// the fitted penalty itself.
    units: Vec<Array2<f64>>,
    /// `XᵀX` of the labeled rows; the test row adds `x_* x_*ᵀ`.
    gram: Array2<f64>,
}

impl Reselection {
    /// `Σ_k λ_k S_k` over the unit components.
    fn penalty_at(&self, lambdas: &[f64]) -> Array2<f64> {
        let p = self.gram.nrows();
        let mut penalty = Array2::<f64>::zeros((p, p));
        for (unit, &lambda) in self.units.iter().zip(lambdas) {
            penalty.scaled_add(lambda, unit);
        }
        penalty
    }
}

/// One Laplace-REML evaluation of the honest map at `ρ ∈ R^K`.
struct LamlJet {
    value: f64,
    gradient: Array1<f64>,
    hessian: Array2<f64>,
    beta: Array1<f64>,
}

/// The first and the last of the counts that share the strengths of the count `y`. The first is `y`
/// rounded down to a multiple of `⌊√y⌋`, which is less than a Poisson standard deviation away.
fn strength_step(y: f64) -> (f64, f64) {
    let width = y.sqrt().floor().max(1.0);
    let first = width * (y / width).floor();
    (first, (first + width).min((width + 1.0).powi(2)) - 1.0)
}

/// The maximal runs of consecutive integers that `runs` of integers cover, sorted.
fn merged_runs(mut runs: Vec<ConformalInterval>) -> Vec<ConformalInterval> {
    runs.retain(|run| run.lo <= run.hi);
    runs.sort_by(|a, b| a.lo.total_cmp(&b.lo));
    let mut merged = Vec::<ConformalInterval>::new();
    for run in runs {
        match merged.last_mut() {
            Some(last) if run.lo <= last.hi + 1.0 => {
                *last = ConformalInterval::closed(last.lo, last.hi.max(run.hi));
            }
            _ => merged.push(run),
        }
    }
    merged
}

/// `S/‖S‖_F` for a symmetric `S` whose largest entry magnitude is `largest`
/// (nonzero), refusing a normalization that erases an entry or a penalty that
/// is not resolved positive semidefinite with a nonzero rank.
fn unit_penalty(penalty: &Array2<f64>, largest: f64) -> Result<Array2<f64>, String> {
    // Scale before squaring: a finite penalty of any magnitude
    // must not become an infinite norm or a false zero penalty.
    let scaled = penalty.mapv(|v| v / largest);
    if penalty
        .iter()
        .zip(scaled.iter())
        .any(|(&original, &value)| original != 0.0 && value == 0.0)
    {
        return Err("honest conformal: penalty normalization loses a nonzero entry".into());
    }
    let norm = scaled.iter().map(|v| v * v).sum::<f64>().sqrt();
    let unit = scaled.mapv(|v| v / norm);
    if scaled
        .iter()
        .zip(unit.iter())
        .any(|(&scaled, &value)| scaled != 0.0 && value == 0.0)
    {
        return Err("honest conformal: unit penalty normalization loses a nonzero entry".into());
    }
    let (evals, _) = unit
        .eigh(Side::Lower)
        .map_err(|e| format!("honest conformal: penalty eigendecomposition failed: {e:?}"))?;
    let evals = evals.to_vec();
    let threshold =
        gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(&evals);
    if evals.iter().any(|&v| !v.is_finite() || v < -threshold) {
        return Err("honest conformal: penalty is not resolved positive semidefinite".into());
    }
    if !evals.iter().any(|&v| v > threshold) {
        return Err("honest conformal: nonzero penalty rank is unresolved".into());
    }
    Ok(unit)
}

/// Labeled rows, frozen penalty and warm start of a non-Gaussian full-conformal
/// set. Built per prediction call from the rows the caller supplies; never
/// persisted.
#[derive(Clone, Debug)]
pub struct GlmFullConformalSubstrate {
    family: ConformalGlmFamily,
    /// Shared by the copies at trial strengths and capped responses.
    x: ArcArray2<f64>,
    y: Array1<f64>,
    offset: Array1<f64>,
    s_lambda: Array2<f64>,
    warm_start: Array1<f64>,
    /// A column that is identically one on the labeled rows with an all-zero
    /// penalty row and column: the unpenalised intercept the tail bounds use.
    intercept: Option<usize>,
    /// The number of strengths the fit selected, which [`Self::with_components`]
    /// checks the blocks it is given against.
    penalty_count: Option<usize>,
    certificate: ConformalCertificate,
    /// The re-selecting map; `None` for a frozen penalty.
    reselection: Option<Reselection>,
}

impl GlmFullConformalSubstrate {
    /// `x` and `offset` are the labeled rows' design and offsets, `y` their
    /// responses, `s_lambda` the frozen penalty in unit-dispersion units (it
    /// must be positive semidefinite), `penalty_count` declares how many strengths
    /// were selected from the training responses, and `warm_start` gives the fitted
    /// coefficients, the Newton starting point of every augmented solve.
    ///
    /// Carries no penalty components, so a fit that selected more than one
    /// strength keeps [`ConformalRefusal::MultiPenalty`] until
    /// [`Self::with_components`] supplies them.
    pub fn new(
        family: ConformalGlmFamily,
        x: Array2<f64>,
        y: Array1<f64>,
        offset: Array1<f64>,
        s_lambda: Array2<f64>,
        penalty_count: Option<usize>,
        warm_start: Array1<f64>,
    ) -> Result<Self, String> {
        let n = x.nrows();
        let p = x.ncols();
        if y.len() != n || offset.len() != n {
            return Err(format!(
                "{} full conformal: {n} labeled design rows but {} responses and {} offsets",
                family.name(),
                y.len(),
                offset.len()
            ));
        }
        if n < 2 {
            return Err(format!(
                "{} full conformal needs at least two labeled rows, got {n}",
                family.name()
            ));
        }
        if s_lambda.nrows() != p || s_lambda.ncols() != p || warm_start.len() != p {
            return Err(format!(
                "{} full conformal: design has p={p} but the penalty is {}×{} and the warm \
                 start has {} entries",
                family.name(),
                s_lambda.nrows(),
                s_lambda.ncols(),
                warm_start.len()
            ));
        }
        if let ConformalGlmFamily::NegativeBinomialLog { theta } = family
            && !(theta.is_finite() && theta > 0.0)
        {
            return Err(format!(
                "negative-binomial full conformal: theta must be positive and finite, got {theta}"
            ));
        }
        if x.iter()
            .chain(offset.iter())
            .chain(s_lambda.iter())
            .any(|v| !v.is_finite())
        {
            return Err(format!(
                "{} full conformal: labeled design, offsets and penalty must be finite",
                family.name()
            ));
        }
        for &yi in &y {
            family.validate_response(yi)?;
        }
        let intercept = (0..p).find(|&c| {
            x.column(c).iter().all(|&v| v == 1.0)
                && s_lambda.row(c).iter().all(|&v| v == 0.0)
                && s_lambda.column(c).iter().all(|&v| v == 0.0)
        });
        if warm_start.iter().any(|v| !v.is_finite()) {
            return Err("full conformal: warm-start coefficients must be finite".into());
        }
        // No components yet: several strengths refuse here, and
        // `with_components` re-reads the certificate once it holds the blocks.
        let mut certificate = family.certificate(penalty_count, 0);
        let mut reselection = None;
        if certificate == ConformalCertificate::HonestRefit {
            let largest = s_lambda.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            if largest == 0.0 {
                certificate = ConformalCertificate::ConservativeFrozen;
            } else {
                for a in 0..p {
                    for b in 0..a {
                        if s_lambda[[a, b]] != s_lambda[[b, a]] {
                            return Err("honest conformal: penalty must be symmetric".into());
                        }
                    }
                }
                reselection = Some(Reselection {
                    units: vec![unit_penalty(&s_lambda, largest)?],
                    gram: x.t().dot(&x),
                });
            }
        }
        Ok(Self {
            family,
            x: x.into_shared(),
            y,
            offset,
            s_lambda,
            warm_start,
            intercept,
            penalty_count,
            certificate,
            reselection,
        })
    }

    /// Carry the penalty's components in the fit's own basis, one `p × p` block
    /// per selected strength, aligned with the strengths the fit selected
    /// (gam#4103). An empty list changes nothing.
    ///
    /// Several strengths are re-selected against these blocks
    /// (`Self::select_strengths`), and only here does such a fit's certificate
    /// become [`ConformalCertificate::HonestRefit`]: the map that certificate
    /// names exists once the blocks do. One strength re-selects off `s_lambda`,
    /// which is its block up to scale, so its block is validated and not read.
    ///
    /// Each block is held at unit Frobenius norm, as a lone penalty is, so the selection does not depend on the units a block was
    /// stored in. The fitted `ln λ_k` are deliberately not an input: they were
    /// selected on the training rows alone, and a search started from them
    /// would treat the test row differently from the rows it joins. The outer
    /// engine starts from its own start, as it does for one strength.
    pub fn with_components(mut self, components: Vec<Array2<f64>>) -> Result<Self, String> {
        if components.is_empty() {
            return Ok(self);
        }
        let family = self.family.name();
        if self.penalty_count != Some(components.len()) {
            return Err(format!(
                "{family} full conformal: {} penalty component(s) against a fit that selected \
                 {:?} smoothing parameter(s)",
                components.len(),
                self.penalty_count
            ));
        }
        let p = self.p();
        for (index, block) in components.iter().enumerate() {
            if block.nrows() != p || block.ncols() != p {
                return Err(format!(
                    "{family} full conformal: penalty component {index} is {}x{} on a \
                     {p}-column design",
                    block.nrows(),
                    block.ncols()
                ));
            }
            if block.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "{family} full conformal: penalty component {index} is not finite"
                ));
            }
        }
        let certificate = self
            .family
            .certificate(self.penalty_count, components.len());
        if certificate != ConformalCertificate::HonestRefit || components.len() == 1 {
            return Ok(self);
        }
        let mut units = Vec::with_capacity(components.len());
        for (index, block) in components.iter().enumerate() {
            let context = |reason: String| format!("penalty component {index}: {reason}");
            // A component is `RᵀR` for the term's penalty root, and a
            // non-mirroring product leaves its two triangles disagreeing by at
            // most its assembly band; past that it is not a symmetric penalty.
            // Inside it the two triangles are averaged, the `(M + Mᵀ)/2` every
            // symmetric reader of it would otherwise take one half of.
            let assembly = gam_linalg::roundoff::SymmetricAssembly::penalized_gram(0, p);
            let mut symmetric = block.clone();
            for a in 0..p {
                for b in 0..a {
                    let band = gam_linalg::roundoff::symmetric_assembly_band(
                        assembly,
                        block[[a, a]],
                        block[[b, b]],
                    );
                    if !((block[[a, b]] - block[[b, a]]).abs() <= band) {
                        return Err(context(
                            "honest conformal: penalty must be symmetric".into(),
                        ));
                    }
                    let average = 0.5 * block[[a, b]] + 0.5 * block[[b, a]];
                    symmetric[[a, b]] = average;
                    symmetric[[b, a]] = average;
                }
            }
            let largest = symmetric.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            if largest == 0.0 {
                return Err(context(
                    "honest conformal: a selected strength scales a zero penalty".into(),
                ));
            }
            // The rank is re-read by the criterion's pseudo-determinant over the
            // sum; here it only has to be resolved, which `unit_penalty` checks.
            units.push(unit_penalty(&symmetric, largest).map_err(context)?);
        }
        self.certificate = certificate;
        self.reselection = Some(Reselection {
            units,
            gram: self.x.t().dot(&self.x),
        });
        Ok(self)
    }

    fn n(&self) -> usize {
        self.x.nrows()
    }

    fn p(&self) -> usize {
        self.x.ncols()
    }

    /// The full-conformal set at level `1 − alpha` for the test row
    /// `(x_star, offset_star)` at position `row_index` of the prediction
    /// request, which selects its [`conformal_tie_uniform`].
    pub fn prediction_set(
        &self,
        x_star: &Array1<f64>,
        offset_star: f64,
        alpha: f64,
        row_index: u64,
    ) -> Result<GlmFullConformalSet, String> {
        self.prediction_set_with_uniform(
            x_star,
            offset_star,
            alpha,
            conformal_tie_uniform(row_index),
        )
    }

    /// Invert with one externally supplied independent uniform variate.
    /// Reusing this value across candidates defines a coherent randomized set.
    pub fn prediction_set_with_uniform(
        &self,
        x_star: &Array1<f64>,
        offset_star: f64,
        alpha: f64,
        tie_uniform: f64,
    ) -> Result<GlmFullConformalSet, String> {
        validate_tie_uniform(tie_uniform)?;
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err(format!(
                "full conformal: alpha must be in (0, 1), got {alpha}"
            ));
        }
        if x_star.len() != self.p() {
            return Err(format!(
                "full conformal: test row has {} entries but the design has p={}",
                x_star.len(),
                self.p()
            ));
        }
        if !offset_star.is_finite() || x_star.iter().any(|v| !v.is_finite()) {
            return Err("full conformal: test row and offset must be finite".to_string());
        }
        let row = TestRow {
            x: x_star,
            offset: offset_star,
        };
        let tau = conformal_rank_threshold(alpha, self.n() + 1);
        let intervals = if let Some(reselection) = &self.reselection {
            self.honest_discrete_set(reselection, &row, tau, tie_uniform)?
        } else if self.family.is_discrete() {
            self.discrete_set(&row, tau, tie_uniform)
        } else {
            self.continuous_set(&row, tau, tie_uniform)
        };
        Ok(GlmFullConformalSet {
            intervals,
            alpha,
            certificate: self.certificate,
        })
    }

    fn objective(&self, beta: &Array1<f64>, row: &TestRow<'_>, aug: Augmentation) -> f64 {
        let eta = fast_av(&self.x, beta);
        let mut value = 0.5 * beta.dot(&self.s_lambda.dot(beta));
        for i in 0..self.n() {
            value += self.family.nll(eta[i] + self.offset[i], self.y[i]);
        }
        let eta_star = row.x.dot(beta) + row.offset;
        match aug {
            Augmentation::Response(z) => value + self.family.nll(eta_star, z),
            Augmentation::Tilt(s) => value - s * eta_star,
        }
    }

    fn state(&self, beta: &Array1<f64>, row: &TestRow<'_>, aug: Augmentation) -> State {
        let n = self.n();
        let eta = fast_av(&self.x, beta);
        let mut score = Array1::<f64>::zeros(n);
        let mut weight = Array1::<f64>::zeros(n);
        for i in 0..n {
            let (u, w) = self.family.score_weight(eta[i] + self.offset[i], self.y[i]);
            score[i] = u;
            weight[i] = w;
        }
        let eta_star = row.x.dot(beta) + row.offset;
        let (score_star, weight_star) = match aug {
            Augmentation::Response(z) => self.family.score_weight(eta_star, z),
            Augmentation::Tilt(s) => (s, 0.0),
        };
        let xtu = fast_atv(&self.x, &score);
        let s_beta = self.s_lambda.dot(beta);
        let mut grad = &s_beta - &xtu;
        grad.scaled_add(-score_star, row.x);
        let training_scale: f64 = (0..n)
            .map(|i| {
                self.x
                    .row(i)
                    .iter()
                    .fold(0.0_f64, |norm, value| norm.hypot(*value))
                    * self
                        .family
                        .score_operand_scale(eta[i] + self.offset[i], self.y[i])
            })
            .sum();
        let test_scale = match aug {
            Augmentation::Response(z) => self.family.score_operand_scale(eta_star, z),
            Augmentation::Tilt(s) => s.abs(),
        };
        let natural_scale = 1.0 + training_scale + vec_norm(&s_beta) + vec_norm(row.x) * test_scale;
        State {
            score,
            weight,
            eta_star,
            score_star,
            weight_star,
            grad,
            natural_scale,
        }
    }

    fn hessian(&self, state: &State, row: &TestRow<'_>) -> Array2<f64> {
        self.gram(state.weight.view(), state.weight_star, row) + &self.s_lambda
    }

    /// `Σ_j w_j x_j x_jᵀ` over the labeled rows and the test row.
    fn gram(
        &self,
        weights: ArrayView1<'_, f64>,
        weight_star: f64,
        row: &TestRow<'_>,
    ) -> Array2<f64> {
        let mut gram = fast_xt_diag_x(&self.x, &weights);
        if weight_star != 0.0 {
            for (mut column, &x) in gram.columns_mut().into_iter().zip(row.x) {
                column.scaled_add(weight_star * x, row.x);
            }
        }
        gram
    }

    /// `x_iᵀH⁻¹x_i` of every labeled row, in blocks so that a solve holds no copy of the design.
    fn leverages(&self, factor: &FaerCholeskyFactor) -> Array1<f64> {
        let block = rows_for_target_bytes(LIBRARY_ROW_CHUNK_TARGET_BYTES, self.p());
        let mut leverages = Array1::<f64>::zeros(self.n());
        for (rows, mut out) in self
            .x
            .axis_chunks_iter(Axis(0), block)
            .zip(leverages.axis_chunks_iter_mut(Axis(0), block))
        {
            let solved = factor.solve_mat(&rows.t().to_owned());
            for ((value, row), solved) in out.iter_mut().zip(rows.rows()).zip(solved.columns()) {
                *value = row.dot(&solved);
            }
        }
        leverages
    }

    /// Same scale-invariant KKT acceptance as the Layer-2 homotopy's cold fit.
    fn kkt_converged(&self, state: &State) -> bool {
        let g_norm = vec_norm(&state.grad);
        let dimension_scale = ((self.n() + 1) as f64).sqrt() * (self.p() as f64).sqrt();
        g_norm.is_finite()
            && state.natural_scale.is_finite()
            && (g_norm < GLM_CONVERGENCE_RTOL * dimension_scale
                || g_norm / state.natural_scale < GLM_CONVERGENCE_RTOL)
    }

    /// Damped Newton on the augmented problem from `init`, then the solve
    /// certificate at the final iterate. Acceptance is the caller's, through
    /// [`Node::certifies`].
    fn solve(
        &self,
        row: &TestRow<'_>,
        aug: Augmentation,
        init: &Array1<f64>,
    ) -> Result<Node, String> {
        let mut beta = init.clone();
        let mut value = self.objective(&beta, row, aug);
        if !value.is_finite() {
            beta = Array1::zeros(self.p());
            value = self.objective(&beta, row, aug);
        }
        if !value.is_finite() {
            return Err("full conformal: augmented objective is not finite".to_string());
        }
        for _ in 0..GLM_NEWTON_MAX_ITERS {
            let state = self.state(&beta, row, aug);
            if self.kkt_converged(&state) {
                break;
            }
            let chol = self
                .hessian(&state, row)
                .cholesky(Side::Lower)
                .map_err(|e| format!("full conformal: augmented Hessian not SPD: {e:?}"))?;
            let step = chol.solvevec(&state.grad);
            let decrease = state.grad.dot(&step);
            let accepted = if decrease > f64::EPSILON * value.abs() {
                let search = backtracking_line_search::<_, std::convert::Infallible>(
                    BacktrackConfig {
                        initial_step: 1.0,
                        contraction: 0.5,
                        max_steps: GLM_NEWTON_MAX_BACKTRACKS,
                    },
                    |t| {
                        let mut cand = beta.clone();
                        cand.scaled_add(-t, &step);
                        let cand_value = self.objective(&cand, row, aug);
                        Ok(if cand_value.is_finite() {
                            Some((cand_value, cand))
                        } else {
                            None
                        })
                    },
                    |t, cand_value| {
                        cand_value < value && cand_value <= value - GLM_ARMIJO_C1 * t * decrease
                    },
                );
                match search {
                    Ok(accepted) => accepted,
                    Err(never) => match never {},
                }
            } else {
                None
            };
            match accepted {
                Some(accepted) => {
                    beta = accepted.payload;
                    value = accepted.value;
                }
                // No step resolves a decrease of the objective above its
                // round-off, so the objective can no longer rank iterates: take
                // the full Newton step while it shrinks the gradient, which is
                // still resolved, and stop at the gradient's own floor.
                None => {
                    let mut cand = beta.clone();
                    cand.scaled_add(-1.0, &step);
                    let cand_value = self.objective(&cand, row, aug);
                    if !(cand_value.is_finite()
                        && vec_norm(&self.state(&cand, row, aug).grad) < vec_norm(&state.grad))
                    {
                        break;
                    }
                    beta = cand;
                    value = cand_value;
                }
            }
        }
        let state = self.state(&beta, row, aug);
        let chol = self
            .hessian(&state, row)
            .cholesky(Side::Lower)
            .map_err(|e| format!("full conformal: augmented Hessian not SPD: {e:?}"))?;
        let nu = state.grad.dot(&chol.solvevec(&state.grad)).max(0.0).sqrt();
        let lever = self.leverages(&chol).mapv(|v| v.max(0.0).sqrt());
        let lever_star = row.x.dot(&chol.solvevec(row.x)).max(0.0).sqrt();
        let mut max_lever_hessian = lever.iter().fold(0.0_f64, |m, &v| m.max(v));
        if state.weight_star > 0.0 {
            max_lever_hessian = max_lever_hessian.max(lever_star);
        }
        let error = 2.0 * nu;
        if !(error.is_finite() && max_lever_hessian.is_finite() && state.eta_star.is_finite()) {
            return Err("full conformal: augmented solve is not finite".to_string());
        }
        Ok(Node {
            beta,
            eta_star: state.eta_star,
            score: state.score,
            weight: state.weight,
            lever,
            lever_star,
            score_star: state.score_star,
            weight_star: state.weight_star,
            error,
            max_lever_hessian,
        })
    }

    /// Rank decision for every candidate whose true test score lies in
    /// `[t_lo, t_hi]` and whose fit lies within `H̃`-distance `e` of `node`.
    /// `self_weight` is the p-value numerator's own term (`1`, or `U(1 + T)`
    /// when ties are randomised) and `tied` marks rows excluded as ties.
    fn verdict(
        &self,
        node: &Node,
        e: f64,
        t_lo: f64,
        t_hi: f64,
        self_weight: f64,
        tau: f64,
        tied: Option<&[bool]>,
    ) -> Verdict {
        let mut certain = 0usize;
        let mut possible = 0usize;
        for i in 0..self.n() {
            if tied.is_some_and(|t| t[i]) {
                continue;
            }
            let a = node.score[i].abs();
            let err = 2.0 * node.weight[i] * node.lever[i] * e;
            if a - err > t_hi {
                certain += 1;
            }
            if a + err >= t_lo {
                possible += 1;
            }
        }
        if certain as f64 + self_weight > tau {
            Verdict::Member
        } else if possible as f64 + self_weight <= tau {
            Verdict::NonMember
        } else {
            Verdict::Undecided
        }
    }

    /// The discrete set with randomised ties: both Bernoulli levels by their
    /// own solves, the counts by [`Self::count_set`].
    fn discrete_set(&self, row: &TestRow<'_>, tau: f64, u_tie: f64) -> Vec<ConformalInterval> {
        if tau < u_tie {
            return self.family.whole_support();
        }
        let k_max = (tau - u_tie).floor() as usize;
        let twin = self.twin_rows(row);
        if self.family != ConformalGlmFamily::BernoulliLogit {
            return self.count_set(row, tau, u_tie, k_max, &twin, (0.0, f64::INFINITY));
        }
        merged_runs(
            [0.0, 1.0]
                .into_iter()
                .filter(|&z| self.count_member(row, z, u_tie, &twin, tau))
                .map(|z| ConformalInterval::closed(z, z))
                .collect(),
        )
    }

    /// The training rows that share the test row's covariates and offset.
    fn twin_rows(&self, row: &TestRow<'_>) -> Vec<bool> {
        (0..self.n())
            .map(|i| {
                self.offset[i] == row.offset
                    && self.x.row(i).iter().zip(row.x.iter()).all(|(a, b)| a == b)
            })
            .collect()
    }

    /// The discrete set of the honest map: each candidate level `z` is fitted at
    /// the strengths `ρ̂(z)` the augmented data select, and its rank is decided by
    /// the certified solve at that penalty. Returns the reason when a selection
    /// does not complete; there is no frozen-fit substitution.
    ///
    /// The counts of one [`strength_step`] share their strengths, and so do all
    /// counts from the step of the largest labeled one on
    /// ([`Self::selection_cap`]), so [`Self::count_set`] decides each such range at
    /// one penalty. A level alone in its step, as both Bernoulli levels are, is
    /// decided by its own solve.
    fn honest_discrete_set(
        &self,
        reselection: &Reselection,
        row: &TestRow<'_>,
        tau: f64,
        u_tie: f64,
    ) -> Result<Vec<ConformalInterval>, String> {
        if tau < u_tie {
            return Ok(self.family.whole_support());
        }
        let twin = self.twin_rows(row);
        let k_max = (tau - u_tie).floor() as usize;
        let counts = self.family != ConformalGlmFamily::BernoulliLogit;
        let shared_from = if counts {
            let largest = self.y.iter().fold(0.0_f64, |largest, &y| largest.max(y));
            strength_step(largest).0
        } else {
            2.0
        };
        let mut runs = Vec::new();
        let mut z = 0.0;
        while z < shared_from {
            let (_, last) = strength_step(z);
            let refit = self.reselected(reselection, row, z)?;
            if last > z {
                runs.extend(refit.count_set(row, tau, u_tie, k_max, &twin, (z, last)));
            } else if refit.count_member(row, z, u_tie, &twin, tau) {
                runs.push(ConformalInterval::closed(z, z));
            }
            z = last + 1.0;
        }
        if counts {
            let refit = self.reselected(reselection, row, shared_from)?;
            let range = (shared_from, f64::INFINITY);
            runs.extend(refit.count_set(row, tau, u_tie, k_max, &twin, range));
        }
        Ok(merged_runs(runs))
    }

    /// The cap on the rounded augmented responses the strengths of level `z` are
    /// selected on: for a count family their second largest, or their largest when
    /// only one is positive, so that a positive count remains; none for Bernoulli.
    ///
    /// It is a function of the multiset of the `n + 1` responses, so selecting on
    /// the capped responses treats the test row as every other row. For every `z`
    /// from the step of `max_i y_i > 0` on it is the first count of that step, the
    /// capped responses are the labeled ones and that cap, and the selection no
    /// longer depends on `z`.
    ///
    /// Without a cap no count could end the walk. The test row's score rises with
    /// `z` at fixed strengths, but along `ρ` it changes by `μ_*·x_*ᵀH⁻¹S_ρβ̂`,
    /// which can have either sign, so a larger count could come back into the set.
    fn selection_cap(&self, z: f64) -> f64 {
        if self.family == ConformalGlmFamily::BernoulliLogit {
            return f64::INFINITY;
        }
        let (mut largest, mut second) = (strength_step(z).0, 0.0);
        for &y in &self.y {
            let y = strength_step(y).0;
            if y > largest {
                (largest, second) = (y, largest);
            } else if y > second {
                second = y;
            }
        }
        if second > 0.0 { second } else { largest }
    }

    /// This substrate at the penalty the augmented rows of level `z` select.
    fn reselected(
        &self,
        reselection: &Reselection,
        row: &TestRow<'_>,
        z: f64,
    ) -> Result<Self, String> {
        let (rho, beta) = self.select_strengths(reselection, row, z)?;
        self.at_strengths(reselection, &rho, beta)
    }

    /// `x_jᵀ direction` of the labeled rows, then of the test row.
    fn on_augmented_rows(&self, row: &TestRow<'_>, direction: &Array1<f64>) -> Array1<f64> {
        let mut index = Array1::<f64>::zeros(self.n() + 1);
        index.slice_mut(s![..self.n()]).assign(&fast_av(&self.x, direction));
        index[self.n()] = row.x.dot(direction);
        index
    }

    /// `λ_k = e^{ρ_k}` for one strength per component of `reselection`.
    fn strengths(&self, reselection: &Reselection, rho: &Array1<f64>) -> Result<Vec<f64>, String> {
        let family = self.family.name();
        if rho.len() != reselection.units.len() {
            return Err(format!(
                "{family} honest full conformal: {} log-strength(s) for {} penalty component(s)",
                rho.len(),
                reselection.units.len()
            ));
        }
        gam_problem::checked_exp_log_strengths(rho.iter().copied())
            .map_err(|error| format!("{family} honest conformal strength: {error}"))
    }

    /// This substrate at the penalty `Σ_k e^{ρ_k} S_k`, warm-started at `beta`.
    fn at_strengths(
        &self,
        reselection: &Reselection,
        rho: &Array1<f64>,
        beta: Array1<f64>,
    ) -> Result<Self, String> {
        let lambdas = self.strengths(reselection, rho)?;
        Ok(Self {
            s_lambda: reselection.penalty_at(&lambdas),
            warm_start: beta,
            reselection: None,
            ..self.clone()
        })
    }

    /// `ρ̂(z) ∈ R^K`: a certified local Laplace-REML solution for the augmented
    /// rows of level `z` over `Σ_k e^{ρ_k} S_k`, their responses rounded to the
    /// start of their [`strength_step`] and capped at [`Self::selection_cap`], with
    /// the fitted coefficients at it (gam#4103). It comes from the outer engine's
    /// own start, and a failure propagates.
    ///
    /// Each coordinate is bounded to its #2812 resolvability interval against
    /// the augmented Gram, the workspace's per-coordinate reading of a component
    /// among the others on its columns (`resolvability_domain_from_gram_blocks`),
    /// which widens a component's own interval by the strengths at which its
    /// companions pin or free the directions it shares with them. A component
    /// that no row resolves keeps the precision box, as in every other search.
    /// The box is a property of the augmented Gram and the
    /// penalty shapes, the same at every candidate level; only the criterion
    /// moves with `z`.
    fn select_strengths(
        &self,
        reselection: &Reselection,
        row: &TestRow<'_>,
        z: f64,
    ) -> Result<(Array1<f64>, Array1<f64>), String> {
        use gam_problem::{Derivative, OuterEval};
        use gam_solve::estimate::EstimationError;
        use gam_solve::estimate::rho_domain::resolvability_domain_from_gram_blocks;
        use gam_solve::rho_optimizer::OuterProblem;

        let p = self.p();
        let family = self.family.name();
        let mut gram = reselection.gram.clone();
        for a in 0..p {
            for b in 0..p {
                gram[[a, b]] += row.x[a] * row.x[b];
            }
        }
        let (lower, upper) = resolvability_domain_from_gram_blocks(
            &gram,
            reselection.units.iter().map(|unit| (0..p, unit)),
            reselection.units.len(),
        );
        let context = format!("{family} honest full conformal at z={z}");
        let cap = self.selection_cap(z);
        let selected_on = |y: f64| strength_step(y).0.min(cap);
        let level = selected_on(z);
        let capped = Self {
            y: self.y.mapv(selected_on),
            ..self.clone()
        };
        let evaluate = |warm: &mut Array1<f64>,
                        rho: &Array1<f64>|
         -> Result<LamlJet, EstimationError> {
            let jet = capped
                .laml_jet(reselection, row, level, rho, warm)
                .map_err(|reason| EstimationError::TrialPointRefused { reason })?;
            warm.assign(&jet.beta);
            Ok(jet)
        };
        let problem = OuterProblem::new(reselection.units.len())
            .with_problem_size(self.n() + 1, p)
            .with_gradient(Derivative::Analytic)
            .with_hessian(gam_problem::Derivative::Analytic)
            .with_bounds(lower, upper);
        let mut objective = problem.objective(
            Array1::<f64>::zeros(p),
            |warm: &mut Array1<f64>, rho: &Array1<f64>, _| {
                let jet = evaluate(warm, rho)?;
                Ok(OuterEval {
                    cost: jet.value,
                    gradient: jet.gradient,
                    hessian: Some(jet.hessian),
                    inner_beta_hint: None,
                })
            },
        );
        let result = problem
            .run_certified(&mut objective, &context)
            .map_err(|e| format!("{context}: {e}"))?;
        let rho = result.rho().clone();
        let jet = capped.laml_jet(reselection, row, level, &rho, &Array1::zeros(p))?;
        Ok((rho, jet.beta))
    }

    /// The Laplace-REML criterion of the `n + 1` augmented rows at
    /// `Sρ = Σ_k e^{ρ_k} S_k`, with its first two `ρ`-derivatives in closed form
    /// (gam#4103):
    ///
    /// ```text
    ///   V(ρ) = Σ_j ℓ(η_j; y_j) + ½ β̂ᵀSρβ̂ + ½ ln|H| − ½ ln|Sρ|₊,
    ///   H    = X_aᵀ W X_a + Sρ,
    /// ```
    ///
    /// `β̂` the certified augmented fit. With `S_kρ = e^{ρ_k} S_k`,
    /// `β̇_k = −H⁻¹S_kρβ̂`, `η̇_k = X_aβ̇_k`, `Ḣ_k = S_kρ + X_aᵀ diag(w′η̇_k) X_a`
    /// and the family's own curvature derivatives `w′`, `w″` from
    /// [`ConformalGlmFamily::weight_jet`]:
    ///
    /// ```text
    ///   V_k  = ½ β̂ᵀS_kρβ̂ + ½ tr(H⁻¹Ḣ_k) − ½ ∂_k ln|Sρ|₊,
    ///   V_kl = ½ δ_kl β̂ᵀS_kρβ̂ + β̂ᵀS_kρβ̇_l
    ///          + ½ [tr(H⁻¹Ḧ_kl) − tr(H⁻¹Ḣ_k H⁻¹Ḣ_l)] − ½ ∂²_kl ln|Sρ|₊,
    ///   Ḧ_kl = δ_kl S_kρ + X_aᵀ diag(w″η̇_kη̇_l + w′η̈_kl) X_a,   η̈_kl = X_aβ̈_kl,
    ///   β̈_kl = −H⁻¹(Ḣ_lβ̇_k + S_kρβ̇_l + δ_kl S_kρβ̂).
    /// ```
    ///
    /// Each `tr(H⁻¹X_aᵀ diag(v) X_a)` is `Σ_j v_j x_jᵀH⁻¹x_j`, so a pair of
    /// strengths costs one solve and `O(np)`. `ln|Sρ|₊` and its derivatives are
    /// read from the components through the workspace's one pseudo-determinant,
    /// which prices them off the stacked scaled roots rather than the assembled
    /// sum and holds the structural rank fixed as the strengths spread (#2644,
    /// #1237).
    fn laml_jet(
        &self,
        reselection: &Reselection,
        row: &TestRow<'_>,
        z: f64,
        rho: &Array1<f64>,
        warm: &Array1<f64>,
    ) -> Result<LamlJet, String> {
        let n = self.n();
        let family = self.family.name();
        let lambdas = self.strengths(reselection, rho)?;
        let refit = self.at_strengths(reselection, rho, warm.clone())?;
        let node = refit.solve(row, Augmentation::Response(z), warm)?;
        if !node.certifies(node.error) {
            return Err(format!(
                "{family} honest full conformal: the augmented fit at ρ={rho} did not certify"
            ));
        }
        let s_rho = &refit.s_lambda;
        let beta = node.beta;
        let mut eta = self.on_augmented_rows(row, &beta);
        eta.slice_mut(s![..n]).scaled_add(1.0, &self.offset);
        eta[n] += row.offset;
        let mut w = Array1::<f64>::zeros(n + 1);
        let mut w1 = Array1::<f64>::zeros(n + 1);
        let mut w2 = Array1::<f64>::zeros(n + 1);
        for j in 0..=n {
            (w[j], w1[j], w2[j]) = self.family.weight_jet(eta[j]).ok_or_else(|| {
                format!("{family} honest full conformal: this family has no re-selecting map")
            })?;
        }

        let h = self.gram(w.slice(s![..n]), w[n], row) + s_rho;
        let chol = h.cholesky(Side::Lower).map_err(|e| {
            format!("{family} honest full conformal: penalized Hessian not SPD: {e:?}")
        })?;
        let pseudo_logdet =
            gam_solve::estimate::reml::penalty_logdet::PenaltyPseudologdet::from_components(
                &reselection.units,
                &lambdas,
            )
            .map_err(|error| {
                format!(
                    "{family} honest full conformal: penalty pseudo-determinant at ρ={rho}: \
                     {error}"
                )
            })?;
        let (logdet_gradient, logdet_hessian) =
            pseudo_logdet.rho_derivatives(&reselection.units, &lambdas)?;
        let mut value = 0.5 * beta.dot(&s_rho.dot(&beta))
            + chol.diag().iter().map(|d| d.ln()).sum::<f64>()
            - 0.5 * pseudo_logdet.value();
        for (&eta, &y) in eta.iter().zip(self.y.iter().chain([&z])) {
            value += self.family.nll(eta, y);
        }

        let leverage = self.leverages(&chol);
        let leverage_star = row.x.dot(&chol.solvevec(row.x));
        struct Direction {
            s_beta: Array1<f64>,
            /// `β̂ᵀS_kρβ̂`.
            penalty: f64,
            /// `tr(H⁻¹S_kρ)`.
            trace_s: f64,
            d_beta: Array1<f64>,
            d_eta: Array1<f64>,
            s: Array2<f64>,
            h_dot: Array2<f64>,
            /// `H⁻¹Ḣ_k`.
            m: Array2<f64>,
        }
        let directions: Vec<Direction> = reselection
            .units
            .iter()
            .zip(&lambdas)
            .map(|(unit, &lambda)| {
                let s = unit.mapv(|v| lambda * v);
                let s_beta = s.dot(&beta);
                let d_beta = chol.solvevec(&s_beta).mapv(|v| -v);
                let d_eta = self.on_augmented_rows(row, &d_beta);
                let h_dot = self.gram((&w1 * &d_eta).slice(s![..n]), w1[n] * d_eta[n], row) + &s;
                Direction {
                    penalty: beta.dot(&s_beta),
                    trace_s: chol.solve_mat(&s).diag().sum(),
                    m: chol.solve_mat(&h_dot),
                    s_beta,
                    d_beta,
                    d_eta,
                    s,
                    h_dot,
                }
            })
            .collect();
        let k_total = directions.len();
        let mut gradient = Array1::<f64>::zeros(k_total);
        let mut hessian = Array2::<f64>::zeros((k_total, k_total));
        for (k, first) in directions.iter().enumerate() {
            let trace_m = first.m.diag().sum();
            gradient[k] = 0.5 * first.penalty + 0.5 * trace_m - 0.5 * logdet_gradient[k];
            for (l, second) in directions.iter().enumerate().take(k + 1) {
                let mut rhs = second.h_dot.dot(&first.d_beta) + first.s.dot(&second.d_beta);
                let mut own = 0.0;
                let mut trace_ddot = 0.0;
                if k == l {
                    rhs += &first.s_beta;
                    own = 0.5 * first.penalty;
                    trace_ddot = first.trace_s;
                }
                let dd_eta = self.on_augmented_rows(row, &chol.solvevec(&rhs).mapv(|v| -v));
                let d_weight = &w2 * &first.d_eta * &second.d_eta + &w1 * &dd_eta;
                trace_ddot += d_weight.slice(s![..n]).dot(&leverage) + d_weight[n] * leverage_star;
                let trace_mm = (&first.m * &second.m.t()).sum();
                let entry = own + first.s_beta.dot(&second.d_beta)
                    + 0.5 * (trace_ddot - trace_mm)
                    - 0.5 * logdet_hessian[[k, l]];
                hessian[[k, l]] = entry;
                hessian[[l, k]] = entry;
            }
        }
        if !(value.is_finite() && gradient.iter().chain(&hessian).all(|v| v.is_finite())) {
            return Err(format!(
                "{family} honest full conformal: criterion is not finite at ρ={rho}"
            ));
        }
        Ok(LamlJet {
            value,
            gradient,
            hessian,
            beta,
        })
    }

    /// Exact membership of the response level `z` by its own certified solve,
    /// with the training rows that share the test row's covariates, offset and
    /// response counted as ties. A solve that fails or does not certify keeps
    /// `z`.
    fn count_member(&self, row: &TestRow<'_>, z: f64, u_tie: f64, twin: &[bool], tau: f64) -> bool {
        let Ok(node) = self.solve(row, Augmentation::Response(z), &self.warm_start) else {
            return true;
        };
        if !node.certifies(node.error) {
            return true;
        }
        let t = node.score_star.abs();
        let err = 2.0 * node.weight_star * node.lever_star * node.error;
        let tied: Vec<bool> = (0..self.n()).map(|i| twin[i] && self.y[i] == z).collect();
        let ties = tied.iter().filter(|&&is_tied| is_tied).count();
        let self_weight = u_tie * (1 + ties) as f64;
        self.verdict(
            &node,
            node.error,
            (t - err).max(0.0),
            t + err,
            self_weight,
            tau,
            Some(&tied),
        ) != Verdict::NonMember
    }

    /// The test score past which no count can be in the set, from the
    /// provable tails of the module doc; `None` when no tail is provable.
    fn count_score_tail(&self, row: &TestRow<'_>, k_max: usize) -> Option<f64> {
        let max_y = self.y.iter().fold(0.0_f64, |m, &v| m.max(v));
        // The intercept-KKT bound holds for both count families (`u_i < y_i`
        // for each); NB also has its score bound `θ`, and the smaller wins.
        let kkt_score = self
            .intercept
            .filter(|&c| row.x[c] == 1.0 && k_max > 0)
            .map(|_| max_y.max(self.y.sum() / k_max as f64));
        let tail_score = match self.family {
            ConformalGlmFamily::NegativeBinomialLog { theta } => {
                kkt_score.map_or(max_y.max(theta), |s| s.min(max_y.max(theta)))
            }
            ConformalGlmFamily::PoissonLog => kkt_score?,
            _ => return None,
        };
        (tail_score > 0.0 && tail_score.is_finite()).then_some(tail_score)
    }

    /// Certified walk over the test-score coordinate for the count families, for
    /// the counts `from..=to`, where `to` may be infinite.
    ///
    /// The candidate counts map increasingly onto test scores `s ∈ [s(from),
    /// min(s(to), s_tail)]`, and the response fit at `z` is the tilt fit at `s = u_*(z)`,
    /// so the score interval is bisected as in [`Self::continuous_set`], one
    /// solve deciding a whole sub-interval. A run of member pieces covers the
    /// counts strictly inside the images of its end scores, each mapped by its
    /// own certified solve; the counts inside those images' slack, inside an
    /// undecided sliver, or tied with a training twin are decided by
    /// [`Self::count_member`]. The work follows the set's boundaries, not the
    /// width of the count range.
    fn count_set(
        &self,
        row: &TestRow<'_>,
        tau: f64,
        u_tie: f64,
        k_max: usize,
        twin: &[bool],
        (from, to): (f64, f64),
    ) -> Vec<ConformalInterval> {
        let whole = vec![ConformalInterval::closed(from, to)];
        // The test score of one count between its certified ends, with the fit.
        let score_of = |z: f64| {
            let node = self.solve(row, Augmentation::Response(z), &self.warm_start).ok()?;
            let error = 2.0 * node.weight_star * node.lever_star * node.error;
            let ends = (node.score_star - error, node.score_star + error);
            node.certifies(node.error).then_some((ends, node.beta))
        };
        let tail = self.count_score_tail(row, k_max);
        let end = if to.is_finite() {
            score_of(to).map(|((_, highest), _)| tail.map_or(highest, |tail| tail.min(highest)))
        } else {
            tail
        };
        let (Some(s_top), Some(((mut s_bot, _), start))) = (end, score_of(from)) else {
            return whole;
        };
        // NB scores exceed `−θ`, where `z(s)` stops increasing in `η_*`.
        if let ConformalGlmFamily::NegativeBinomialLog { theta } = self.family {
            s_bot = s_bot.max(-theta);
        }
        if !(s_bot < s_top) {
            // Even the smallest count scores past the tail: the set is empty.
            return Vec::new();
        }
        #[derive(Clone, Copy, PartialEq)]
        enum Kind {
            Member,
            NonMember,
            Undecided,
            Unknown,
        }
        struct Leaf {
            kind: Kind,
            s_lo: f64,
            s_hi: f64,
            z_lo: f64,
            z_hi: f64,
            warm: Array1<f64>,
        }
        let mut leaves = Vec::<Leaf>::new();
        let mut stack = vec![(s_bot, s_top, start)];
        while let Some((a, b, warm)) = stack.pop() {
            let m = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            let splittable = m > a && m < b;
            let unknown = |warm| Leaf {
                kind: Kind::Unknown,
                s_lo: a,
                s_hi: b,
                z_lo: from,
                z_hi: to,
                warm,
            };
            let node = match self.solve(row, Augmentation::Tilt(m), &warm) {
                Ok(node) => node,
                Err(_) => {
                    leaves.push(unknown(warm));
                    continue;
                }
            };
            let e = node.error + 2.0 * half * node.lever_star;
            if !node.certifies(e) {
                // Narrower pieces shrink only the width term; a solve whose
                // own error does not certify gains nothing from a split.
                if splittable && node.certifies(node.error) {
                    stack.push((m, b, node.beta.clone()));
                    stack.push((a, m, node.beta));
                } else {
                    leaves.push(unknown(node.beta));
                }
                continue;
            }
            let (t_lo, t_hi) = if a <= 0.0 && 0.0 <= b {
                (0.0, a.abs().max(b.abs()))
            } else {
                (a.abs().min(b.abs()), a.abs().max(b.abs()))
            };
            let kind = match self.verdict(&node, e, t_lo, t_hi, u_tie, tau, None) {
                Verdict::Member => Kind::Member,
                Verdict::NonMember => Kind::NonMember,
                Verdict::Undecided => {
                    if splittable && half > node.score_floor() {
                        stack.push((m, b, node.beta.clone()));
                        stack.push((a, m, node.beta));
                        continue;
                    }
                    Kind::Undecided
                }
            };
            let slack = node.lever_star * e;
            let (z_lo, z_hi) =
                self.family
                    .response_enclosure(node.eta_star - slack, node.eta_star + slack, a, b);
            leaves.push(Leaf {
                kind,
                s_lo: a,
                s_hi: b,
                z_lo,
                z_hi,
                warm: node.beta,
            });
        }
        // The image `[z(s) lower, z(s) upper]` of one score by its own solve,
        // whose slack is the solve error alone.
        let image = |s: f64, warm: &Array1<f64>| -> Option<(f64, f64)> {
            let node = self.solve(row, Augmentation::Tilt(s), warm).ok()?;
            if !node.certifies(node.error) {
                return None;
            }
            let slack = node.lever_star * node.error;
            Some(
                self.family
                    .response_enclosure(node.eta_star - slack, node.eta_star + slack, s, s),
            )
        };
        // The counts `lo..=hi` of a real range that lie in `from..=to`.
        let counts = |lo: f64, hi: f64| (lo.max(from).ceil(), hi.min(to).floor());
        let mut ranges = Vec::<ConformalInterval>::new();
        let mut exact = Vec::<f64>::new();
        let push_exact = |lo: f64, hi: f64, exact: &mut Vec<f64>| {
            let (lo, hi) = counts(lo, hi);
            let mut z = lo;
            while z <= hi {
                exact.push(z);
                z += 1.0;
            }
        };
        // Leaves come off the stack left to right.
        let mut i = 0;
        while i < leaves.len() {
            let kind = leaves[i].kind;
            let mut j = i;
            while j + 1 < leaves.len() && leaves[j + 1].kind == kind {
                j += 1;
            }
            let (first, last) = (&leaves[i], &leaves[j]);
            match kind {
                Kind::NonMember => {}
                Kind::Unknown => {
                    let (lo, hi) = counts(first.z_lo, last.z_hi);
                    ranges.push(ConformalInterval::closed(lo, hi));
                }
                Kind::Undecided => push_exact(first.z_lo, last.z_hi, &mut exact),
                Kind::Member => {
                    // Counts strictly above the low end's image and strictly
                    // below the high end's are members; the counts inside
                    // each image are decided alone. An end whose solve does
                    // not certify keeps its leaf's wider bound.
                    let lo = match image(first.s_lo, &first.warm) {
                        Some((z_min, z_max)) => {
                            push_exact(z_min, z_max, &mut exact);
                            z_max.floor() + 1.0
                        }
                        None => first.z_lo.max(from).ceil(),
                    };
                    let hi = match image(last.s_hi, &last.warm) {
                        Some((z_min, z_max)) => {
                            push_exact(z_min, z_max, &mut exact);
                            z_min.ceil() - 1.0
                        }
                        None => last.z_hi.floor(),
                    };
                    ranges.push(ConformalInterval::closed(lo.max(from), hi.min(to)));
                }
            }
            i = j + 1;
        }
        for (i, &is_twin) in twin.iter().enumerate() {
            if is_twin && (from..=to).contains(&self.y[i]) {
                exact.push(self.y[i]);
            }
        }
        exact.sort_by(f64::total_cmp);
        exact.dedup();
        let (kept, dropped): (Vec<f64>, Vec<f64>) = exact
            .into_iter()
            .partition(|&z| self.count_member(row, z, u_tie, twin, tau));
        ranges.extend(kept.into_iter().map(|z| ConformalInterval::closed(z, z)));
        let mut merged = merged_runs(ranges);
        // A count decided out by its own solve leaves every range it is in.
        for z in dropped {
            merged = merged
                .into_iter()
                .flat_map(|r| {
                    if r.lo <= z && z <= r.hi {
                        [
                            ConformalInterval::closed(r.lo, z - 1.0),
                            ConformalInterval::closed(z + 1.0, r.hi),
                        ]
                        .into_iter()
                        .filter(|p| p.lo <= p.hi)
                        .collect::<Vec<_>>()
                    } else {
                        vec![r]
                    }
                })
                .collect();
        }
        merged
    }

    /// Certified walk over the test-score coordinate for the continuous
    /// (Gamma) family.
    fn continuous_set(
        &self,
        row: &TestRow<'_>,
        tau: f64,
        tie_uniform: f64,
    ) -> Vec<ConformalInterval> {
        let whole = self.family.whole_support();
        if tau < tie_uniform {
            return whole;
        }
        // r: the fewest dominating training rows that keep a candidate in.
        let r = (tau - tie_uniform).floor() + 1.0;
        let Some(c) = self.intercept else {
            return whole;
        };
        if row.x[c] != 1.0 {
            return whole;
        }
        let n = self.n() as f64;
        let s_top = 1.0_f64.max((n - r) / (r + 1.0));
        // A tilt at s ≥ n has no minimiser (Σu_i = −s with every u_i > −1).
        if !(s_top < n) {
            return whole;
        }
        struct Leaf {
            included: bool,
            s_lo: f64,
            s_hi: f64,
            z_lo: f64,
            z_hi: f64,
            warm: Array1<f64>,
        }
        let mut leaves = Vec::<Leaf>::new();
        let mut stack = vec![(-1.0_f64, s_top, self.warm_start.clone())];
        while let Some((a, b, warm)) = stack.pop() {
            let m = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            let splittable = m > a && m < b;
            let node = match self.solve(row, Augmentation::Tilt(m), &warm) {
                Ok(node) => node,
                Err(_) => {
                    leaves.push(Leaf {
                        included: true,
                        s_lo: a,
                        s_hi: b,
                        z_lo: 0.0,
                        z_hi: f64::INFINITY,
                        warm,
                    });
                    continue;
                }
            };
            let e = node.error + 2.0 * half * node.lever_star;
            if !node.certifies(e) {
                // Narrower pieces shrink only the width term; a solve whose
                // own error does not certify gains nothing from a split.
                if splittable && node.certifies(node.error) {
                    stack.push((m, b, node.beta.clone()));
                    stack.push((a, m, node.beta));
                } else {
                    leaves.push(Leaf {
                        included: true,
                        s_lo: a,
                        s_hi: b,
                        z_lo: 0.0,
                        z_hi: f64::INFINITY,
                        warm: node.beta,
                    });
                }
                continue;
            }
            let (t_lo, t_hi) = if a <= 0.0 && 0.0 <= b {
                (0.0, a.abs().max(b.abs()))
            } else {
                (a.abs().min(b.abs()), a.abs().max(b.abs()))
            };
            let included = match self.verdict(&node, e, t_lo, t_hi, tie_uniform, tau, None) {
                Verdict::Member => true,
                Verdict::NonMember => false,
                Verdict::Undecided => {
                    if splittable && half > node.score_floor() {
                        stack.push((m, b, node.beta.clone()));
                        stack.push((a, m, node.beta));
                        continue;
                    }
                    true
                }
            };
            let slack = node.lever_star * e;
            let (z_lo, z_hi) =
                self.family
                    .response_enclosure(node.eta_star - slack, node.eta_star + slack, a, b);
            leaves.push(Leaf {
                included,
                s_lo: a,
                s_hi: b,
                z_lo,
                z_hi,
                warm: node.beta,
            });
        }
        // Leaves come off the stack left to right; consecutive included leaves
        // form one run in s, hence one piece in z (z is increasing in s).
        struct Run {
            s_lo: f64,
            s_hi: f64,
            piece: ConformalInterval,
            warm_lo: Array1<f64>,
            warm_hi: Array1<f64>,
        }
        let mut runs = Vec::<Run>::new();
        let mut in_run = false;
        for leaf in leaves {
            if leaf.included {
                match runs.last_mut() {
                    Some(last) if in_run => {
                        last.s_hi = leaf.s_hi;
                        last.piece.lo = last.piece.lo.min(leaf.z_lo);
                        last.piece.hi = last.piece.hi.max(leaf.z_hi);
                        last.warm_hi = leaf.warm;
                    }
                    _ => runs.push(Run {
                        s_lo: leaf.s_lo,
                        s_hi: leaf.s_hi,
                        piece: ConformalInterval::closed(leaf.z_lo, leaf.z_hi),
                        warm_lo: leaf.warm.clone(),
                        warm_hi: leaf.warm,
                    }),
                }
            }
            in_run = leaf.included;
        }
        // A leaf's z bounds carry its whole width's slack in `η_*`, and a
        // decided leaf next to an excluded one ends on the exact boundary in
        // `s`. The run's image is `[z(s_lo), z(s_hi)]`, so each endpoint is
        // mapped by its own solve at that `s`, whose slack is the solve error
        // alone; the leaf bounds stay when that solve does not certify.
        let endpoint = |s: f64, warm: &Array1<f64>| -> Option<(f64, f64)> {
            let node = self.solve(row, Augmentation::Tilt(s), warm).ok()?;
            if !node.certifies(node.error) {
                return None;
            }
            let slack = node.lever_star * node.error;
            Some(
                self.family
                    .response_enclosure(node.eta_star - slack, node.eta_star + slack, s, s),
            )
        };
        let mut pieces = Vec::<ConformalInterval>::new();
        for run in runs {
            let mut piece = run.piece;
            if run.s_lo > -1.0 && piece.lo > 0.0 {
                if let Some((lo, _)) = endpoint(run.s_lo, &run.warm_lo) {
                    piece.lo = piece.lo.max(lo);
                }
            }
            if piece.hi.is_finite() {
                if let Some((_, hi)) = endpoint(run.s_hi, &run.warm_hi) {
                    piece.hi = piece.hi.min(hi);
                }
            }
            pieces.push(ConformalInterval::closed(piece.lo, piece.hi));
        }
        pieces.sort_by(|p, q| p.lo.total_cmp(&q.lo));
        let mut merged = Vec::<ConformalInterval>::new();
        for piece in pieces {
            match merged.last_mut() {
                Some(last) if piece.lo <= last.hi => {
                    *last = ConformalInterval::closed(last.lo, last.hi.max(piece.hi));
                }
                _ => merged.push(piece),
            }
        }
        merged
    }
}

/// The frozen penalty of a converged GLM fit, recovered from its penalized
/// Hessian `H = XᵀWX + Sλ` and weighted Gram `XᵀWX` (same weights) as
/// `scale·(H − XᵀWX)`. Coefficients outside every `penalized` column range carry
/// no penalty and get exact zeros; the penalized block is projected onto the
/// positive semidefinite cone, which removes the round-off of the difference
/// (the solve certificate needs `Ŝ ⪰ 0`). `scale` is the fit's dispersion,
/// which converts the penalty to the unit-dispersion likelihood.
pub fn penalty_from_normal_and_gram(
    normal: &Array2<f64>,
    gram: &Array2<f64>,
    penalized: &[Range<usize>],
    scale: f64,
) -> Result<Array2<f64>, String> {
    let p = normal.nrows();
    if normal.ncols() != p || gram.nrows() != p || gram.ncols() != p {
        return Err(format!(
            "full conformal penalty: penalized Hessian is {}×{} but the weighted Gram is {}×{}",
            normal.nrows(),
            normal.ncols(),
            gram.nrows(),
            gram.ncols()
        ));
    }
    if !(scale.is_finite() && scale > 0.0) {
        return Err(format!(
            "full conformal penalty: dispersion must be positive and finite, got {scale}"
        ));
    }
    let mut covered = vec![false; p];
    for range in penalized {
        if range.end > p {
            return Err(format!(
                "full conformal penalty: penalty block {range:?} exceeds p={p}"
            ));
        }
        for j in range.clone() {
            covered[j] = true;
        }
    }
    let idx: Vec<usize> = (0..p).filter(|&j| covered[j]).collect();
    let mut s = Array2::<f64>::zeros((p, p));
    if idx.is_empty() {
        return Ok(s);
    }
    let k = idx.len();
    let mut block = Array2::<f64>::zeros((k, k));
    for (a, &ia) in idx.iter().enumerate() {
        for (b, &ib) in idx.iter().enumerate() {
            let d_ab = normal[[ia, ib]] - gram[[ia, ib]];
            let d_ba = normal[[ib, ia]] - gram[[ib, ia]];
            block[[a, b]] = 0.5 * (d_ab + d_ba);
        }
    }
    if block.iter().any(|v| !v.is_finite()) {
        return Err("full conformal penalty: penalized Hessian is not finite".to_string());
    }
    let (evals, evecs) = block
        .eigh(Side::Lower)
        .map_err(|e| format!("full conformal penalty: eigendecomposition failed: {e:?}"))?;
    let mut scaled = evecs.clone();
    for (j, &lambda) in evals.iter().enumerate() {
        let keep = lambda.max(0.0) * scale;
        scaled.column_mut(j).mapv_inplace(|v| v * keep);
    }
    let psd = scaled.dot(&evecs.t());
    for (a, &ia) in idx.iter().enumerate() {
        for (b, &ib) in idx.iter().enumerate().take(a + 1) {
            let value = 0.5 * psd[[a, b]] + 0.5 * psd[[b, a]];
            s[[ia, ib]] = value;
            s[[ib, ia]] = value;
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests;

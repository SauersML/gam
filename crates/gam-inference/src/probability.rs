use gam_math::probability::{beta_quantile, is_binomial_trial_count};
use gam_math::special::stirling_gap;
use beta_binomial::SuccessLaw;
use statrs::function::beta::beta_reg;

/// Standard normal PDF φ(x).  Implementation lives in `gam-math`; re-exported
/// to keep `crate::probability::normal_pdf` resolving for all existing callers.
pub use gam_math::probability::normal_pdf;

/// Standard normal CDF Φ(x) via the exact identity `Φ(x) = 0.5·erfc(−x/√2)`.
/// Implementation lives in `gam-math`; re-exported to keep
/// `crate::probability::normal_cdf` resolving for all existing callers.
pub use gam_math::probability::normal_cdf;

/// Inverse-Gaussian CDF `IG(μ, λ)`. Implementation lives in `gam-math`.
pub use gam_math::probability::inverse_gaussian_cdf;

/// Two-sided standard-normal probability `P(|Z| ≥ |z|)`, evaluated directly
/// without subtracting a CDF from one.
pub use gam_math::probability::normal_two_sided_probability;

/// Two-sided Student-t probability `P(|T_ν| ≥ |t|)`, evaluated through the
/// direct regularized-beta tail in `gam-math`.
pub use gam_math::probability::student_t_two_sided_probability;

/// Chi-squared survival probability, evaluated through the regularized upper
/// incomplete gamma in `gam-math`.
pub use gam_math::probability::chi_square_sf;

/// Fisher-Snedecor survival probability, evaluated through the complementary
/// regularized-beta identity in `gam-math`.
pub use gam_math::probability::fisher_snedecor_sf;

/// Scaled complementary error function `erfcx(x) = exp(x²) · erfc(x)`,
/// specialized to `x ≥ 0`.  The implementation now lives in the lowest crate
/// (`gam-math`) so the survival/probit cluster can consume it without reaching
/// up into `inference`; re-exported here to keep
/// `crate::probability::erfcx_nonnegative` resolving for all existing callers.
pub use gam_math::probability::erfcx_nonnegative;

/// Computes `log(1 - exp(-a))` for `a >= 0` without cancellation.  Implementation
/// lives in `gam-math`; re-exported to keep `crate::probability::log1mexp_positive`
/// resolving for all existing callers.
pub use gam_math::probability::log1mexp_positive;

/// Numerically stable signed log-sum-exp.  Implementation lives in `gam-math`;
/// re-exported to keep `crate::probability::signed_log_sum_exp` resolving for all
/// existing callers.
pub use gam_math::probability::signed_log_sum_exp;

/// Numerically stable `C(n,k) = n! / (k!·(n−k)!)` as `f64`.  The
/// implementation now lives in the lowest crate (`gam-math`) so the
/// terms/basis cluster can consume it without reaching up into `inference`;
/// re-exported here to keep `crate::probability::binomial_coefficient_f64`
/// resolving for all existing callers.
pub use gam_math::special::binomial_coefficient_f64;

/// Evaluate `(Σ_k coeffs[k]·x^k) · exp(−x)` without overflow. The
/// implementation lives in `gam-math` so terms/basis code can consume it without
/// reaching up into `inference`.
pub use gam_math::special::stable_polynomial_times_exp_neg;

/// Numerically stable `ln Φ(x)` for the standard normal CDF.  Implementation lives
/// in `gam-math`; re-exported to keep `crate::probability::normal_logcdf` resolving
/// for all existing callers.
pub use gam_math::probability::normal_logcdf;

/// Numerically stable `ln(1 − Φ(x)) = ln Φ(−x)` for the standard normal survival
/// function.  Implementation lives in `gam-math`; re-exported to keep
/// `crate::probability::normal_logsf` resolving for all existing callers.
pub use gam_math::probability::normal_logsf;

/// Joint evaluation of `ln Φ(x)` and the Mills-ratio analogue `φ(x) / Φ(x)`.
/// Implementation lives in `gam-math`; re-exported to keep
/// `crate::probability::signed_probit_logcdf_and_mills_ratio` resolving for all
/// existing callers.
pub use gam_math::probability::signed_probit_logcdf_and_mills_ratio;

/// Standard normal quantile Φ⁻¹(p).
/// Implementation lives in `gam-math`; re-exported to keep
/// `crate::probability::standard_normal_quantile` resolving for all existing callers.
pub use gam_math::probability::standard_normal_quantile;

mod beta_binomial;

/// The regularized incomplete gamma pair and its inverse live in `gam-math`,
/// beside the chi-square tails built on them.
use gam_math::probability::{inverse_regularized_lower_gamma, regularized_incomplete_gamma_pair};

/// Quantile (inverse CDF) of a Gamma distribution parameterized by shape
/// `k > 0` and scale `θ > 0` at probability `p ∈ (0, 1)`: the value `x` with
/// `P(X ≤ x) = p` for `X ~ Gamma(shape = k, scale = θ)` (mean `kθ`, variance
/// `kθ²`).
///
/// Equals `θ · Q(p; k)`, where `Q(p; k)` inverts the regularized lower
/// incomplete gamma `P(k, x)` (the unit-scale Gamma CDF). `p ≤ 0` maps to the
/// `0` support floor and `p ≥ 1` to `+∞`; a non-finite or non-positive shape or
/// scale yields `NaN`.
///
/// This is the building block for *skew-aware* response-scale predictive
/// (observation) intervals: a Gamma response is strongly right-skewed, so the
/// symmetric `μ ± z·σ` band mis-covers each tail even when its width (variance)
/// is correct. Equal-tailed Gamma quantiles place the right mass in each tail.
pub(crate) fn gamma_quantile(p: f64, shape: f64, scale: f64) -> f64 {
    if !(shape.is_finite() && shape > 0.0 && scale.is_finite() && scale > 0.0) {
        return f64::NAN;
    }
    scale * inverse_regularized_lower_gamma(p, shape)
}

/// The band of the point mass at zero, the one law on `[0, ∞)` whose mean is zero:
/// what a predictive mean that underflows to zero, with no spread, describes. A
/// non-negative response's moment-matched predictive takes it before asking for a
/// positive mean, so such a row has the exact band `[0, 0]` rather than none
/// (#3140).
fn zero_point_mass(mu: f64, total_var: f64) -> Option<(f64, f64)> {
    (mu == 0.0 && total_var == 0.0).then_some((0.0, 0.0))
}

/// Mass the point mass at zero of [`zero_point_mass`] puts on `[lower, upper]`:
/// one when the set holds zero, else none. `None` when the moments are not that
/// law's.
fn zero_point_mass_content(mu: f64, total_var: f64, lower: f64, upper: f64) -> Option<f64> {
    zero_point_mass(mu, total_var)
        .map(|_| if lower <= 0.0 && 0.0 <= upper { 1.0 } else { 0.0 })
}

/// Equal-tailed predictive interval for a strictly-positive, right-skewed
/// response modelled as a Gamma whose first two moments match a point
/// prediction: mean `mu` and total predictive variance `total_var`
/// (estimation + observation noise). Returns the pair of Gamma quantiles at
/// lower-tail probabilities `p_lo < p_hi` — the skew-correct replacement for a
/// symmetric `mu ± z·σ` band, which for a Gamma pins the lower edge near the
/// support floor and mis-covers each tail (#817).
///
/// Moment matching fixes `shape k = mu²/V` and `scale θ = V/mu`, so the
/// predictive carries exactly the requested mean and variance. When estimation
/// uncertainty vanishes (`total_var → φμ²`) this is *exact*: `k → 1/φ`,
/// `θ → φμ`, recovering the conditional Gamma `Gamma(shape = 1/φ, scale = φμ)`.
/// With nonzero estimation variance it is the moment-matched Gamma predictive —
/// the minimal skew-correct widening.
///
/// Returns `None` when the inputs are degenerate (non-positive mean or
/// variance, non-finite), or when the incomplete-gamma inverse yields a
/// non-finite / mis-ordered pair. An enormous shape is not such a case: the
/// incomplete gamma is evaluated by Temme's uniform expansion wherever the
/// series and the continued fraction stall (#4068), so the band stays the
/// Gamma's own however close to Gaussian it is.
pub fn gamma_moment_matched_interval(
    mu: f64,
    total_var: f64,
    p_lo: f64,
    p_hi: f64,
) -> Option<(f64, f64)> {
    if let Some(band) = zero_point_mass(mu, total_var) {
        return Some(band);
    }
    if !(mu.is_finite() && mu > 0.0 && total_var.is_finite() && total_var > 0.0) {
        return None;
    }
    let shape = mu * mu / total_var;
    let scale = total_var / mu;
    let q_lo = gamma_quantile(p_lo, shape, scale);
    let q_hi = gamma_quantile(p_hi, shape, scale);
    if q_lo.is_finite() && q_hi.is_finite() && q_hi >= q_lo {
        Some((q_lo, q_hi))
    } else {
        None
    }
}

/// Equal-tailed predictive interval for a `(0, 1)`-bounded response modelled as a
/// Beta whose first two moments match a point prediction: mean `mu ∈ [0, 1]`, its
/// complement `complement = 1 − mu` carried separately (see below), and total
/// predictive variance `total_var` (estimation + observation noise).
/// Returns the pair of Beta quantiles at lower-tail probabilities `p_lo < p_hi` —
/// the skew-correct replacement for a symmetric `mu ± z·σ` band, which for a
/// skewed Beta lands *both* edges below the corresponding true quantile and so
/// mis-covers each tail (#1194).
///
/// Moment matching fixes the precision `φ = a + b = μ(1−μ)/V − 1`, then
/// `a = μφ`, `b = (1−μ)φ`, so the predictive carries exactly the requested mean
/// and variance. When estimation uncertainty vanishes
/// (`total_var → μ(1−μ)/(1+φ₀)`) this is *exact*: `φ → φ₀`, recovering the
/// conditional `Beta(μφ₀, (1−μ)φ₀)`. With nonzero estimation variance it is the
/// moment-matched Beta predictive — the minimal skew-correct widening.
///
/// The Bernoulli ceiling `μ(1−μ)` and the shape `b` are read from `complement`,
/// never from `1 − mu`: where the mean rounds to one, `1 − mu` is exactly zero
/// while the complement is still a positive number, and the band lives on it
/// (#3140). A predictive with no spread (`total_var = 0`) is the point mass at
/// its mean, whose band is that point.
///
/// Returns `None` when the inputs are not the moments of a law on `[0, 1]`
/// (negative or non-finite, or a variance at or past the Bernoulli ceiling
/// `μ(1−μ)`, which no Beta reaches), or when the quantiles come out non-finite
/// or mis-ordered.
pub fn beta_moment_matched_interval(
    mu: f64,
    complement: f64,
    total_var: f64,
    p_lo: f64,
    p_hi: f64,
) -> Option<(f64, f64)> {
    if !(mu.is_finite()
        && mu >= 0.0
        && complement.is_finite()
        && complement >= 0.0
        && total_var.is_finite()
        && total_var >= 0.0)
    {
        return None;
    }
    if total_var == 0.0 {
        return Some((mu, mu));
    }
    // A Beta on (0,1) with mean μ can carry variance only up to the Bernoulli
    // limit μ(1−μ); at or beyond it no Beta exists, so the moment match fails.
    let max_var = mu * complement;
    if total_var >= max_var {
        return None;
    }
    let precision = max_var / total_var - 1.0; // = a + b > 0
    let a = mu * precision;
    let b = complement * precision;
    // A law whose mass sits nearer one is read through its mirror `1 − Y ~ Beta(b, a)`,
    // whose mass sits near zero, where `beta_quantile`'s lower-tail series resolves a
    // quantile to relative precision (#2528); one minus that quantile is then exact to
    // the resolution of the support near one. Read directly, a shape `b` below the
    // resolution of one is left to `inv_beta_reg`'s absolute tolerance.
    let (q_lo, q_hi) = if complement < mu {
        (
            1.0 - beta_quantile(1.0 - p_lo, b, a),
            1.0 - beta_quantile(1.0 - p_hi, b, a),
        )
    } else {
        (beta_quantile(p_lo, a, b), beta_quantile(p_hi, a, b))
    };
    if q_lo.is_finite() && q_hi.is_finite() && q_hi >= q_lo {
        Some((q_lo, q_hi))
    } else {
        None
    }
}

/// Quantile of `IG(μ, λ)` at `p ∈ (0, 1)`: the CDF is continuous and strictly
/// increasing on `(0, ∞)`, so a geometric bracket around the mean followed by
/// geometric bisection converges to the adjacent-float pair that straddles `p`.
fn inverse_gaussian_quantile(p: f64, mu: f64, lambda: f64) -> f64 {
    if !(p > 0.0 && p < 1.0 && mu.is_finite() && mu > 0.0 && lambda.is_finite() && lambda > 0.0) {
        return f64::NAN;
    }
    let mut lo = mu;
    while inverse_gaussian_cdf(lo, mu, lambda) >= p {
        lo *= 0.5;
        if lo == 0.0 {
            return 0.0;
        }
    }
    let mut hi = mu;
    while inverse_gaussian_cdf(hi, mu, lambda) < p {
        hi *= 2.0;
        if !hi.is_finite() {
            return f64::INFINITY;
        }
    }
    loop {
        let mid = (lo * hi).sqrt();
        if mid <= lo || mid >= hi {
            return hi;
        }
        if inverse_gaussian_cdf(mid, mu, lambda) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}

/// Equal-tailed predictive interval for a strictly-positive response modelled
/// as an inverse Gaussian whose first two moments match a point prediction:
/// mean `mu` and total predictive variance `total_var` (estimation +
/// observation noise). Moment matching fixes `λ = μ³/V`; when estimation
/// uncertainty vanishes (`total_var → φμ³`) this is the exact conditional
/// `IG(μ, 1/φ)`, and with nonzero estimation variance it widens inside the
/// inverse-Gaussian family, keeping its right skew.
///
/// Returns `None` for degenerate inputs (non-positive or non-finite mean or
/// variance) or a mis-ordered pair, in which case the caller refuses the
/// interval.
pub fn inverse_gaussian_moment_matched_interval(
    mu: f64,
    total_var: f64,
    p_lo: f64,
    p_hi: f64,
) -> Option<(f64, f64)> {
    if let Some(band) = zero_point_mass(mu, total_var) {
        return Some(band);
    }
    if !(mu.is_finite() && mu > 0.0 && total_var.is_finite() && total_var > 0.0) {
        return None;
    }
    let lambda = mu.powi(3) / total_var;
    let q_lo = inverse_gaussian_quantile(p_lo, mu, lambda);
    let q_hi = inverse_gaussian_quantile(p_hi, mu, lambda);
    if q_lo.is_finite() && q_hi.is_finite() && q_hi >= q_lo {
        Some((q_lo, q_hi))
    } else {
        None
    }
}

/// CDF of a Negative-Binomial with mean `μ ≥ 0` and dispersion `θ > 0`
/// (`Var = μ + μ²/θ`) at the integer count `k ≥ 0`:
/// `P(Y ≤ k) = I_{θ/(θ+μ)}(θ, k+1)`, the regularized incomplete beta. Increasing
/// in `k`; `P(Y ≤ 0) = (θ/(θ+μ))^θ` is the zero mass.
fn negative_binomial_cdf_at(k: f64, mu: f64, theta: f64) -> f64 {
    let (small, large) = (theta.min(k + 1.0), theta.max(k + 1.0));
    if small > CONTINUED_FRACTION_SMALL_SHAPE || large > CONTINUED_FRACTION_LARGE_SHAPE {
        beta_binomial::negative_binomial_cdf(k, mu, theta)
    } else {
        beta_reg(theta, k + 1.0, theta / (theta + mu))
    }
}

/// `beta_reg` ends its continued fraction after 140 steps. It needs about 80 when
/// the smaller shape is this, and more than 500 at a million, where it is wrong by
/// a percent.
const CONTINUED_FRACTION_SMALL_SHAPE: f64 = 1.0e3;

/// `beta_reg`'s front factor is the exponential of a difference of log-gammas, each
/// about `x ln x` at the larger shape `x`. Their rounding is a relative `1e-9` at
/// this shape, `1e-3` at `1e12` and several units at `1e15`.
const CONTINUED_FRACTION_LARGE_SHAPE: f64 = 1.0e6;

/// `2⁵³`, the magnitude below which every integer is representable as an `f64`.
const EXACT_INTEGER_LIMIT: f64 = (1_u64 << f64::MANTISSA_DIGITS) as f64;

/// Smallest integer `k` with `cdf(k) ≥ p`, found by a geometric bracket grown
/// from `seed` followed by an integer bisection (invariant `cdf(lo) < p ≤
/// cdf(hi)`). `cdf` must be a monotone non-decreasing lower-tail CDF on the
/// non-negative integers. Returns `+∞` once the upper bracket passes `2⁵³`
/// without reaching `p`: past it consecutive integers are not representable, so
/// no bisection can name the smallest one.
///
/// Shared root finder for the discrete count quantiles (Negative-Binomial,
/// Poisson): both seed a normal approximation on their own moments and then run
/// this identical bracket-and-bisect. Callers must already have handled the
/// `cdf(0) ≥ p` zero-atom short-circuit.
fn count_quantile_bracket_bisect(cdf: impl Fn(f64) -> f64, seed: f64, p: f64) -> f64 {
    let mut lo: f64;
    let mut hi: f64;
    if cdf(seed) >= p {
        hi = seed;
        lo = 0.0;
        // Tighten `lo` upward toward `hi` so the bisection starts narrow.
        let mut step = 1.0;
        let mut cand = seed - 1.0;
        while cand > 0.0 && cdf(cand) >= p {
            hi = cand;
            step *= 2.0;
            cand = seed - step;
        }
        if cand > 0.0 {
            lo = cand; // CDF(cand) < p
        }
    } else {
        lo = seed; // CDF(seed) < p
        let mut step = 1.0;
        let mut cand = seed + 1.0;
        // CDF → 1 as k → ∞ and p < 1, so this terminates unless the root lies
        // past `2⁵³`, where the integer bisection below could no longer shrink a
        // bracket whose midpoint rounds onto one of its ends.
        while cdf(cand) < p {
            lo = cand;
            step *= 2.0;
            cand = seed + step;
            if cand > EXACT_INTEGER_LIMIT {
                return f64::INFINITY;
            }
        }
        hi = cand;
    }

    // Bisection for the smallest integer k with CDF(k) ≥ p, maintaining the
    // invariant CDF(lo) < p ≤ CDF(hi).
    while hi - lo > 1.0 {
        let mid = (lo + (hi - lo) / 2.0).floor();
        if !(lo < mid && mid < hi) {
            // Past `2⁵³` neighbouring doubles are more than one apart.
            return f64::INFINITY;
        }
        if cdf(mid) >= p {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Quantile (inverse CDF) of a Negative-Binomial with mean `μ ≥ 0` and
/// dispersion `θ > 0` at probability `p ∈ (0, 1)`: the smallest integer count
/// `k ≥ 0` with `P(Y ≤ k) ≥ p`, returned as an `f64`.
///
/// `p ≤ 0` maps to the `0` support floor and `p ≥ 1` to `+∞`; a non-finite or
/// non-positive dispersion, or a non-finite / negative mean, yields `NaN`; a
/// zero mean is the degenerate point mass at `0`.
///
/// Unlike the continuous Gamma/Beta quantiles, the NB is *discrete* with a real
/// atom at zero, so its skew-correct predictive band must come from the genuine
/// integer quantiles — a moment-matched *continuous* surrogate (e.g. a Gamma)
/// has no zero atom and grossly over-covers the lower tail on low-mean counts
/// (#1193). A normal-approximation seed brackets the root, then an exact
/// bisection on the incomplete-beta CDF finds the smallest qualifying integer.
pub(crate) fn negative_binomial_quantile(p: f64, mu: f64, theta: f64) -> f64 {
    if !(mu.is_finite() && mu >= 0.0 && theta.is_finite() && theta > 0.0) {
        return f64::NAN;
    }
    if !p.is_finite() || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if mu == 0.0 {
        return 0.0;
    }
    let cdf = |k: f64| negative_binomial_cdf_at(k, mu, theta);

    // The zero atom already covers the requested lower-tail mass on low-mean
    // counts (the common right-skewed case), so short-circuit before bracketing.
    if cdf(0.0) >= p {
        return 0.0;
    }

    // Normal-approximation seed on the NB moments, floored into the support.
    let var = mu + mu * mu / theta;
    let z = standard_normal_quantile(p).unwrap_or(0.0);
    let seed = (mu + z * var.sqrt()).floor().max(1.0);

    // Bracket the smallest integer with CDF ≥ p: `lo` always satisfies
    // CDF(lo) < p (starts at 0, which failed the short-circuit) and `hi`
    // satisfies CDF(hi) ≥ p. Grow geometrically from the seed in whichever
    // direction is needed.
    count_quantile_bracket_bisect(&cdf, seed, p)
}

/// The moment-matched count predictive a count band and its content are both read
/// from: the exact conditional Poisson, or the Negative-Binomial that carries the
/// excess variance. One constructor fixes the law, so the edges and the mass
/// reported for them cannot come from two different laws.
#[derive(Clone, Copy, Debug)]
enum CountPredictive {
    Poisson { mu: f64 },
    NegativeBinomial { mu: f64, theta: f64 },
}

impl CountPredictive {
    /// Count predictive with mean `mu` and total variance `total_var ≥ μ`: the
    /// Gamma–Poisson NB carrying the excess, or the exact
    /// Poisson when there is none (see [`poisson_moment_matched_interval`]).
    fn new(mu: f64, total_var: f64) -> Option<Self> {
        if !(mu.is_finite() && mu > 0.0 && total_var.is_finite() && total_var > 0.0) {
            return None;
        }
        // Estimation uncertainty inflates the count variance beyond the Poisson
        // floor `Var(Y|μ) = μ`; the excess is the (approximate) sampling variance
        // of `μ̂`. A `total_var` below `μ` is degenerate (a caller broke the
        // contract).
        let excess = total_var - mu;
        if excess < 0.0 {
            return None;
        }
        let theta = mu * mu / excess;
        Some(if theta.is_finite() {
            Self::NegativeBinomial { mu, theta }
        } else {
            Self::Poisson { mu }
        })
    }

    fn quantile(self, p: f64) -> f64 {
        match self {
            Self::Poisson { mu } => poisson_quantile(p, mu),
            Self::NegativeBinomial { mu, theta } => negative_binomial_quantile(p, mu, theta),
        }
    }

    /// `P(Y ≤ k)` at an integer `k`; zero below the support.
    fn cdf(self, k: f64) -> f64 {
        if k < 0.0 {
            return 0.0;
        }
        match self {
            Self::Poisson { mu } => poisson_cdf_at(k, mu),
            Self::NegativeBinomial { mu, theta } => negative_binomial_cdf_at(k, mu, theta),
        }
    }

    /// Equal-tailed band `[F⁻¹(p_lo), F⁻¹(p_hi)]`, or `None` when the quantiles
    /// come out non-finite or mis-ordered.
    fn band(self, p_lo: f64, p_hi: f64) -> Option<(f64, f64)> {
        let q_lo = self.quantile(p_lo);
        let q_hi = self.quantile(p_hi);
        (q_lo.is_finite() && q_hi.is_finite() && q_hi >= q_lo).then_some((q_lo, q_hi))
    }

    /// Mass on the integer set `{lower, …, upper}`: `F(upper) − F(lower − 1)`.
    fn content(self, lower: f64, upper: f64) -> f64 {
        self.cdf(upper) - self.cdf(lower - 1.0)
    }
}

/// CDF of a Poisson with mean `mu ≥ 0` at the integer count `k ≥ 0`:
/// `P(Y ≤ k) = Q(k+1, μ)`, the regularized *upper* incomplete gamma (the standard
/// Poisson↔gamma identity). Increasing in `k`; `P(Y ≤ 0) = e^{−μ}` is the zero mass.
#[inline]
fn poisson_cdf_at(k: f64, mu: f64) -> f64 {
    // P(Y ≤ k) = Q(k+1, μ) is the *upper* incomplete gamma, so take it from the
    // pair evaluator, which computes it directly by continued fraction. Forming
    // it as `1 − P` instead destroys it whenever the count sits far below the
    // mean and the answer is small: at μ = 50, k = 0 the true mass is 1.93e-22 and
    // `1 − P` returns exactly 0, because `P` has already rounded to 1.
    regularized_incomplete_gamma_pair(k + 1.0, mu)
        .1
        .clamp(0.0, 1.0)
}

/// Quantile (inverse CDF) of a Poisson with mean `mu ≥ 0` at probability
/// `p ∈ (0, 1)`: the smallest integer count `k ≥ 0` with `P(Y ≤ k) ≥ p`,
/// returned as an `f64`.
///
/// `p ≤ 0` maps to the `0` support floor and `p ≥ 1` to `+∞`; a non-finite or
/// negative mean yields `NaN`; a zero mean is the degenerate point mass at `0`.
///
/// Like the Negative-Binomial, the Poisson is *discrete* with a real atom at
/// zero, so its skew-correct predictive band must come from the genuine integer
/// quantiles — a symmetric `μ ± z·σ` band sits below the true upper quantile on
/// low-rate counts and under-covers the upper tail (the #817 defect, Poisson
/// sibling of #1193). A normal-approximation seed brackets the root, then an
/// exact bisection on the gamma-tail CDF finds the smallest qualifying integer.
pub(crate) fn poisson_quantile(p: f64, mu: f64) -> f64 {
    if !(mu.is_finite() && mu >= 0.0) {
        return f64::NAN;
    }
    if !p.is_finite() || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if mu == 0.0 {
        return 0.0;
    }
    let cdf = |k: f64| poisson_cdf_at(k, mu);

    // The zero atom already covers the requested lower-tail mass on low-rate
    // counts (the common right-skewed case), so short-circuit before bracketing.
    if cdf(0.0) >= p {
        return 0.0;
    }

    // Normal-approximation seed on the Poisson moments (Var = μ), floored into
    // the support.
    let z = standard_normal_quantile(p).unwrap_or(0.0);
    let seed = (mu + z * mu.sqrt()).floor().max(1.0);

    // Bracket the smallest integer with CDF ≥ p: `lo` always satisfies
    // CDF(lo) < p (starts at 0, which failed the short-circuit) and `hi`
    // satisfies CDF(hi) ≥ p. Grow geometrically from the seed in whichever
    // direction is needed.
    count_quantile_bracket_bisect(&cdf, seed, p)
}

/// Equal-tailed predictive interval for a Poisson count response whose
/// conditional law has mean `mu > 0` (so `Var(Y|μ) = μ`), widened for estimation
/// uncertainty to a total predictive variance `total_var ≥ μ` (estimation +
/// observation noise). Returns the pair of integer quantiles at lower-tail
/// probabilities `p_lo < p_hi` — the skew-correct, zero-atom-aware replacement
/// for a symmetric `mu ± z·σ` band, which on low-rate counts sits below the true
/// upper quantile and under-covers the upper tail (#817, #1193).
///
/// A Negative-Binomial response has variance `μ + μ²/θ`, so it is the same law: its
/// `total_var` recovers `θ_eff = θ` exactly without estimation uncertainty.
///
/// A pure Poisson has no free dispersion parameter to absorb estimation
/// uncertainty, so the widening is carried by the *conjugate over-dispersed count
/// law*: if the point estimate `μ̂` carries (approximately) a Gamma sampling
/// uncertainty with mean `μ` and variance `SE(μ̂)² = total_var − μ`, the posterior
/// predictive for a *new* Poisson draw is exactly a Negative-Binomial — the
/// Gamma–Poisson mixture — with mean `μ` and dispersion `θ_eff = μ² / (total_var − μ)`
/// (matching the inflated variance `μ + μ²/θ_eff = total_var`). Without estimation
/// uncertainty (`total_var = μ`) `θ_eff` is infinite and the law is the exact
/// conditional Poisson, which the NB approaches at a distance of about `μ/θ_eff`.
///
/// Returns `None` for degenerate inputs (non-positive mean, non-finite, or a
/// total variance below the Poisson floor `μ`), or a numerically mis-ordered
/// pair, in which case the caller refuses the interval.
pub fn poisson_moment_matched_interval(
    mu: f64,
    total_var: f64,
    p_lo: f64,
    p_hi: f64,
) -> Option<(f64, f64)> {
    if let Some(band) = zero_point_mass(mu, total_var) {
        return Some(band);
    }
    CountPredictive::new(mu, total_var)?.band(p_lo, p_hi)
}

/// Mass the count predictive of [`poisson_moment_matched_interval`] — the same
/// law, in the same regime — puts on the integer set `{lower, …, upper}`.
///
/// A discrete law's quantile set cannot carry an arbitrary mass: it carries
/// `F(upper) − F(lower − 1) ≥ p_hi − p_lo`, the excess being the atoms at its
/// edges. That is the coverage the band promises, so a coverage audit targets it
/// rather than `p_hi − p_lo`. `None` for the moments the interval also refuses.
pub fn poisson_moment_matched_content(
    mu: f64,
    total_var: f64,
    lower: f64,
    upper: f64,
) -> Option<f64> {
    if let Some(content) = zero_point_mass_content(mu, total_var, lower, upper) {
        return Some(content);
    }
    Some(CountPredictive::new(mu, total_var)?.content(lower, upper))
}

/// Equal-tailed predictive interval for the observed proportion `K/m` of a new
/// binomial row with `m` trials, whose success probability `p` has posterior
/// mean `mu`, complement `complement = E[1 − p]` (carried separately, as in
/// [`beta_moment_matched_interval`]) and variance `mean_variance`. Returns the
/// pair of predictive quantiles of `K/m` at lower-tail probabilities
/// `p_lo < p_hi`, each a multiple of `1/m`.
///
/// The conditional law is `K | p ~ Binomial(m, p)`. Estimation uncertainty in
/// `p` is carried by the Beta whose mean and variance match its posterior
/// moments, precision `a + b = μ(1−μ)/v − 1`, `a = μ(a+b)`, `b = (1−μ)(a+b)`,
/// and the Beta mixture of binomials is exactly the beta-binomial
/// `K ~ BetaBinomial(m, a, b)`. Its variance, divided by `m²`, is
/// `μ(1−μ)/m + v(m−1)/m`, the conditional binomial spread plus the estimation
/// variance each trial shares. With `v = 0` it is the exact
/// `Binomial(m, μ)`, and with `m = 1` it is `Bernoulli(μ)` for every `v`,
/// because a single trial sees only the mean of `p`.
///
/// Rows of few trials are walked count by count (`walked_count_band`); past
/// `WALKED_TRIALS` the tails come from a sum whose length does not depend on
/// `m` (`beta_binomial::count_band`). Both give the same edges.
///
/// Returns `None` when the inputs are not the moments of a probability (negative
/// or non-finite, or a variance at or past the Bernoulli ceiling `μ(1−μ)`,
/// which no Beta reaches), when `trials` is not an integer in `[1, 2⁵³]`, or when
/// a tail does not evaluate (a mean within underflow of a support edge while the
/// other side carries mass).
pub fn binomial_proportion_interval(
    mu: f64,
    complement: f64,
    trials: f64,
    mean_variance: f64,
    p_lo: f64,
    p_hi: f64,
) -> Option<(f64, f64)> {
    if !(mu.is_finite()
        && mu >= 0.0
        && complement.is_finite()
        && complement >= 0.0
        && mean_variance.is_finite()
        && mean_variance >= 0.0
        && is_binomial_trial_count(trials))
    {
        return None;
    }
    let max_var = mu * complement;
    if mean_variance > 0.0 && mean_variance >= max_var {
        return None;
    }
    // With no success probability the law is the point mass at zero, and with
    // no failure probability (which admits no spread) the point mass at one.
    if mu == 0.0 {
        return Some((0.0, 0.0));
    }
    if complement == 0.0 {
        return Some((1.0, 1.0));
    }
    // The known `p` is the `a + b → ∞` limit, which a variance too small to
    // resolve against the Bernoulli ceiling also reaches.
    let precision = max_var / mean_variance - 1.0;
    let law = if precision.is_finite() {
        SuccessLaw::Beta { a: mu * precision, b: complement * precision }
    } else {
        SuccessLaw::Known { odds: mu / complement }
    };
    let (lower, upper) = if trials <= WALKED_TRIALS {
        walked_count_band(trials, law, p_lo, p_hi)?
    } else {
        let variance = trials * (max_var + mean_variance * (trials - 1.0));
        beta_binomial::count_band(trials, law, trials * mu, variance, p_lo, p_hi)?
    };
    (upper >= lower).then_some((lower / trials, upper / trials))
}

/// The most trials [`binomial_proportion_interval`] walks count by count. The sum of
/// [`beta_binomial`] gives the same edges in the time of about 300 walked trials for
/// a known `p`, and of up to 20 000 for a Beta with a shape under one. In between,
/// neither route takes more than about eight times as long as the other would.
const WALKED_TRIALS: f64 = 2048.0;

/// Smallest `k` with `P(K ≤ k) ≥ p_lo` and smallest with `P(K > k) ≤ 1 − p_hi`,
/// for a count of `m` trials, at `O(m)` cost.
///
/// The log pmf through log-gamma differences cancels catastrophically once the
/// precision `a + b` is large, the regime of a well-determined `p`, so the pmf is
/// walked in log space by its exact term ratios
/// `pmf(k+1)/pmf(k) = (m−k)/(k+1) · (a+k)/(b+m−k−1)`, whose `a + b → ∞` limit
/// is the binomial ratio `(m−k)/(k+1) · odds`: an unnormalized sweep over
/// `0..=m` gives the normalizing mass, an ascending sweep the lower edge and a
/// descending sweep the upper edge, each tail summed from its own end so neither
/// is formed as a complement.
fn walked_count_band(m: f64, law: SuccessLaw, p_lo: f64, p_hi: f64) -> Option<(f64, f64)> {
    let log_ratio = |k: f64| -> f64 {
        let counts = ((m - k) / (k + 1.0)).ln();
        match law {
            SuccessLaw::Beta { a, b } => counts + ((a + k) / (b + (m - k - 1.0))).ln(),
            SuccessLaw::Known { odds } => counts + odds.ln(),
        }
    };

    // Unnormalized log weights `ℓ(0) = 0`, `ℓ(k+1) = ℓ(k) + ln ratio(k)`, and
    // their streaming log-sum-exp.
    let mut log_weight = 0.0_f64;
    let mut log_max = 0.0_f64;
    let mut scaled_mass = 1.0_f64;
    let mut k = 0.0;
    while k < m {
        let step = log_ratio(k);
        if !step.is_finite() {
            return None;
        }
        log_weight += step;
        if log_weight > log_max {
            scaled_mass = scaled_mass * (log_max - log_weight).exp() + 1.0;
            log_max = log_weight;
        } else {
            scaled_mass += (log_weight - log_max).exp();
        }
        k += 1.0;
    }
    let log_mass = log_max + scaled_mass.ln();
    let log_weight_at_m = log_weight;

    // Lower edge: the smallest `k` with `P(K ≤ k) ≥ p_lo`.
    let lower = if p_lo <= 0.0 {
        0.0
    } else {
        let mut cumulative = 0.0;
        let mut log_weight = 0.0;
        let mut k = 0.0;
        loop {
            cumulative += (log_weight - log_mass).exp();
            if cumulative >= p_lo || k >= m {
                break k;
            }
            log_weight += log_ratio(k);
            k += 1.0;
        }
    };
    // Upper edge: the smallest `k` with `P(K > k) ≤ 1 − p_hi`, reading the upper
    // tail `P(K ≥ k)` down from `k = m`.
    let upper = if p_hi >= 1.0 {
        m
    } else {
        let tail_limit = 1.0 - p_hi;
        let mut tail = 0.0;
        let mut log_weight = log_weight_at_m;
        let mut k = m;
        loop {
            tail += (log_weight - log_mass).exp();
            if tail > tail_limit || k <= 0.0 {
                break k;
            }
            log_weight -= log_ratio(k - 1.0);
            k -= 1.0;
        }
    };
    Some((lower, upper))
}

/// CDF of a Tweedie compound Poisson–Gamma response (power `1 < p < 2`) with
/// mean `mu > 0` and dispersion `phi > 0` at `y ≥ 0`:
/// `P(Y ≤ y) = e^{−λ} + Σ_{k≥1} Poisson(k; λ)·GammaCDF(y; kα, γ)`, the mixture of
/// a point mass at zero (no jumps) and `k` i.i.d. Gamma jumps. The Tweedie
/// parameters map to `λ = μ^{2−p} / (φ(2−p))` (Poisson mean number of jumps),
/// Gamma jump shape `α = (2−p)/(p−1)` and scale `γ = φ(p−1)μ^{p−1}`, which
/// reproduce `E[Y] = μ` and `Var(Y) = φμ^p`.
///
/// The sum starts at the most likely number of jumps and runs outwards. Both ways
/// the Poisson weights fall by a ratio that keeps falling, so what is left is under
/// a geometric series, and a side ends once that is under a rounding of the sum:
/// after about `√λ` terms, not `λ`.
fn tweedie_cdf_at(y: f64, mu: f64, phi: f64, power: f64) -> f64 {
    if !(y.is_finite() && y >= 0.0) {
        return f64::NAN;
    }
    let lambda = mu.powf(2.0 - power) / (phi * (2.0 - power));
    if !lambda.is_finite() {
        // Without dispersion the law is the point mass at its mean.
        return if y >= mu { 1.0 } else { 0.0 };
    }
    let alpha = (2.0 - power) / (power - 1.0);
    let scale = phi * (power - 1.0) * mu.powf(power - 1.0);
    let zero_mass = (-lambda).exp();
    if y <= 0.0 {
        return zero_mass;
    }
    let jumps_below = |k: f64| regularized_lower_gamma(alpha * k, y / scale);
    let unit = gam_linalg::roundoff::UNIT_ROUNDOFF;
    let mode = lambda.floor().max(1.0);
    let at_mode =
        (mode * (lambda / mode).ln() + (mode - lambda) + stirling_gap(mode) - mode.ln()).exp();
    let mut mass = zero_mass;
    let (mut k, mut weight) = (mode, at_mode);
    loop {
        // More jumps make a sum below `y` less likely, so the terms fall at least
        // as fast as the weights.
        let term = weight * jumps_below(k);
        mass += term;
        k += 1.0;
        let ratio = lambda / k;
        if term * ratio <= unit * mass * (1.0 - ratio) {
            break;
        }
        weight *= ratio;
    }
    let (mut k, mut weight) = (mode, at_mode);
    while k > 1.0 {
        weight *= k / lambda;
        k -= 1.0;
        mass += weight * jumps_below(k);
        let ratio = k / lambda;
        if weight * ratio <= unit * mass * (1.0 - ratio) {
            break;
        }
    }
    mass.min(1.0)
}

/// Quantile (inverse CDF) of a Tweedie compound Poisson–Gamma response
/// (power `1 < p < 2`) with mean `mu > 0` and dispersion `phi > 0` at
/// probability `q ∈ (0, 1)`: the value `y ≥ 0` with `P(Y ≤ y) = q`.
///
/// `q ≤ 0` maps to the `0` support floor and `q ≥ 1` to `+∞`. If the requested
/// lower-tail probability is at or below the zero atom `e^{−λ}` the quantile is
/// exactly `0` (the common right-skewed lower-tail case). Otherwise a normal seed
/// on the Tweedie moments brackets the root, which is then refined by bisection
/// on `tweedie_cdf_at` — the continuous part above the atom is strictly
/// increasing, so the bracket converges.
pub(crate) fn tweedie_quantile(q: f64, mu: f64, phi: f64, power: f64) -> f64 {
    if !(mu.is_finite()
        && mu > 0.0
        && phi.is_finite()
        && phi > 0.0
        && power.is_finite()
        && power > 1.0
        && power < 2.0)
    {
        return f64::NAN;
    }
    if !q.is_finite() || q <= 0.0 {
        return 0.0;
    }
    if q >= 1.0 {
        return f64::INFINITY;
    }
    let lambda = mu.powf(2.0 - power) / (phi * (2.0 - power));
    let zero_mass = (-lambda).exp();
    // The zero atom carries the lower-tail mass: q at or below it ⇒ quantile 0.
    if q <= zero_mass {
        return 0.0;
    }

    // Normal-approximation seed on the Tweedie moments, then geometric bracketing.
    // Any positive edge brackets the root once doubled past it, so a seed at or
    // below the support floor starts from the mean instead.
    let var = phi * mu.powf(power);
    let z = standard_normal_quantile(q).unwrap_or(0.0);
    let seed = mu + z * var.sqrt();
    let mut hi = if seed > 0.0 { seed } else { mu };
    let cdf = |y: f64| tweedie_cdf_at(y, mu, phi, power);

    // Grow `hi` until it covers `q`; `lo` stays below it. CDF → 1 as y → ∞, so
    // only an edge doubled past the largest finite float fails to cover `q`.
    let mut lo = 0.0_f64;
    while cdf(hi) < q {
        lo = hi;
        hi *= 2.0;
        if !hi.is_finite() {
            return f64::INFINITY;
        }
    }

    // Bisection on the strictly-increasing continuous part above the atom.
    // Bisect until no representable `y` lies strictly between the bracket's
    // ends; every step halves the bracket, so the float grid ends the loop.
    loop {
        let mid = 0.5 * (lo + hi);
        if !(lo < mid && mid < hi) {
            break;
        }
        if cdf(mid) < q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Equal-tailed predictive interval for a Tweedie compound Poisson–Gamma
/// response (power `1 < p < 2`) whose conditional law has mean `mu > 0` and
/// dispersion `phi > 0`, widened for estimation uncertainty to a total
/// predictive variance `total_var` (estimation + observation noise). Returns the
/// pair of Tweedie quantiles at lower-tail probabilities `p_lo < p_hi` — the
/// skew-correct, zero-atom-aware replacement for a symmetric `mu ± z·σ` band,
/// which on a right-skewed Tweedie sits below the true upper quantile and
/// under-covers the upper tail (the #817 defect, Tweedie sibling of #1193).
///
/// Estimation uncertainty is folded in through an *effective dispersion*: a
/// Tweedie with mean `μ` has variance `φμ^p`, so the `φ_eff` matching the
/// inflated total variance solves `φ_eff·μ^p = total_var`, i.e.
/// `φ_eff = total_var / μ^p`. When estimation uncertainty vanishes
/// (`total_var → φμ^p`) this is *exact*: `φ_eff → φ`, recovering the conditional
/// Tweedie. With nonzero estimation variance `φ_eff > φ` widens the band inside
/// the Tweedie family — the minimal skew-correct widening. Unlike a moment-
/// matched Gamma surrogate, this keeps the genuine zero atom, so it does not
/// over-cover the lower tail on low-mean rows (#1193).
///
/// Returns `None` for degenerate inputs (non-positive mean / variance,
/// non-finite, power outside `(1, 2)`) or a mis-ordered pair, in which case the
/// caller refuses the interval.
pub fn tweedie_moment_matched_interval(
    mu: f64,
    phi: f64,
    power: f64,
    total_var: f64,
    p_lo: f64,
    p_hi: f64,
) -> Option<(f64, f64)> {
    if let Some(band) = zero_point_mass(mu, total_var) {
        return Some(band);
    }
    let phi_eff = tweedie_effective_dispersion(mu, phi, power, total_var)?;
    let q_lo = tweedie_quantile(p_lo, mu, phi_eff, power);
    let q_hi = tweedie_quantile(p_hi, mu, phi_eff, power);
    if q_lo.is_finite() && q_hi.is_finite() && q_hi >= q_lo {
        Some((q_lo, q_hi))
    } else {
        None
    }
}

/// Effective dispersion `φ_eff = total_var / μ^p` of the Tweedie predictive with
/// mean `mu` and total variance `total_var`, the one law both
/// [`tweedie_moment_matched_interval`] and [`tweedie_moment_matched_content`]
/// read. `None` for degenerate inputs.
fn tweedie_effective_dispersion(mu: f64, phi: f64, power: f64, total_var: f64) -> Option<f64> {
    if !(mu.is_finite()
        && mu > 0.0
        && phi.is_finite()
        && phi > 0.0
        && power.is_finite()
        && power > 1.0
        && power < 2.0
        && total_var.is_finite()
        && total_var > 0.0)
    {
        return None;
    }
    let phi_eff = total_var / mu.powf(power);
    (phi_eff.is_finite() && phi_eff > 0.0).then_some(phi_eff)
}

/// Mass the Tweedie predictive of [`tweedie_moment_matched_interval`] puts on
/// `[lower, upper]`: `F(upper) − P(Y < lower)`. Above zero the law is continuous,
/// so `P(Y < lower) = F(lower)`; a band whose lower edge is the support floor
/// holds the zero atom whole. The content is `p_hi − p_lo` wherever both edges sit
/// on the continuous part and exceeds it by the atom's surplus when the band
/// starts at zero. `None` for the moments the interval also refuses.
pub fn tweedie_moment_matched_content(
    mu: f64,
    phi: f64,
    power: f64,
    total_var: f64,
    lower: f64,
    upper: f64,
) -> Option<f64> {
    if let Some(content) = zero_point_mass_content(mu, total_var, lower, upper) {
        return Some(content);
    }
    let phi_eff = tweedie_effective_dispersion(mu, phi, power, total_var)?;
    if !(upper.is_finite() && upper >= 0.0) {
        return None;
    }
    let below = if lower > 0.0 {
        tweedie_cdf_at(lower, mu, phi_eff, power)
    } else {
        0.0
    };
    Some(tweedie_cdf_at(upper, mu, phi_eff, power) - below)
}

/// Regularized lower incomplete gamma `P(a, x)` alone — see
/// [`regularized_incomplete_gamma_pair`], which computes whichever tail is small
/// directly and is what callers wanting `Q` must use.
fn regularized_lower_gamma(a: f64, x: f64) -> f64 {
    regularized_incomplete_gamma_pair(a, x).0
}

#[cfg(test)]
mod tests;

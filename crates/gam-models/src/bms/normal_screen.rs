//! Whether a score passes for a standard normal one: the screen in front of the closed form (gam#2926).

use super::*;

/// The standard-normal adequacy screen's design false-fail rate (gam#2926): the
/// probability that a score drawn exactly N(0, 1) fails it. It is a stated
/// policy, not a tuning knob. Each clause's bound is the null quantile of its own
/// statistic at the sample's Kish effective size, at this level split evenly over
/// the clauses, so no bound is a constant and the screen's family-wise
/// false-fail rate is at most this. The screen decides only which route a fit
/// starts on; the post-fit `D̂` certificate carries the accuracy claim.
pub(crate) const AUTO_Z_NORMAL_SCREEN_ALPHA: f64 = 0.05;

/// The screen's clauses: mean, sd, skewness, excess kurtosis, KS distance, the
/// two tail masses and the largest `|z|`.
const AUTO_Z_NORMAL_SCREEN_CLAUSES: f64 = 8.0;

/// Inner σ level at which the empirical tail mass of latent z is compared
/// against the standard normal's two-sided tail in the adequacy screen.
pub(crate) const AUTO_Z_NORMAL_TAIL_SIGMA_INNER: f64 = 4.0;

/// Outer σ level for the same tail-mass comparison; catches heavier far-tail
/// excess that the inner level can miss.
pub(crate) const AUTO_Z_NORMAL_TAIL_SIGMA_OUTER: f64 = 6.0;

/// The standard-normal adequacy verdict on a latent-z sample: every statistic
/// the gate forms, beside the bound it was judged against.
///
/// Every field is in the units of its own clause; no field is a ratio, so a
/// consumer can report either the raw statistic or its margin.
///
/// Persisted in [`LatentLawConsumed::EstimatedGaussianAdequate`], which is minted
/// only when every clause passed, so every persisted statistic is finite.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentNormalAdequacy {
    /// Kish effective sample size `(Σw)² / Σw²`, which sets the moment bounds.
    pub effective_n: f64,
    pub mean: f64,
    pub mean_tol: f64,
    pub sd: f64,
    pub sd_tol: f64,
    pub skew: f64,
    pub skew_tol: f64,
    pub excess_kurtosis: f64,
    pub excess_kurtosis_tol: f64,
    pub ks: f64,
    pub ks_tol: f64,
    pub tail_mass_inner: f64,
    pub tail_bound_inner: f64,
    pub tail_mass_outer: f64,
    pub tail_bound_outer: f64,
    pub max_abs: f64,
    pub max_abs_tol: f64,
}

impl LatentNormalAdequacy {
    /// The nine-clause conjunction that admits the closed-form standard-normal
    /// kernel. A `NaN` statistic never passes: the `is_finite` clauses and the
    /// comparisons both reject it, which is how a degenerate sample (constant
    /// or non-finite) is refused without being reported as a large deviation it
    /// was never measured to have.
    pub(crate) fn passes(&self) -> bool {
        self.mean.abs() <= self.mean_tol
            && (self.sd - 1.0).abs() <= self.sd_tol
            && self.skew.is_finite()
            && self.skew.abs() <= self.skew_tol
            && self.excess_kurtosis.is_finite()
            && self.excess_kurtosis.abs() <= self.excess_kurtosis_tol
            && self.ks.is_finite()
            && self.ks <= self.ks_tol
            && self.tail_mass_inner <= self.tail_bound_inner
            && self.tail_mass_outer <= self.tail_bound_outer
            && self.max_abs < self.max_abs_tol
    }

    /// One line naming every clause, its statistic, its bound, and the factor by
    /// which it missed -- so a reader can tell a marginal failure from a
    /// structural one without re-running the fit. `x` is the ratio of the
    /// statistic to its bound; a clause with `x <= 1` passed.
    pub(crate) fn ledger(&self) -> String {
        fn clause(name: &str, value: f64, bound: f64) -> String {
            format!(
                "{name}={value:.4e}/{bound:.4e}(x{:.2})",
                (value / bound).abs()
            )
        }
        format!(
            "n_eff={:.1} {} {} {} {} {} {} {} {}",
            self.effective_n,
            clause("|mean|", self.mean, self.mean_tol),
            clause("|sd-1|", self.sd - 1.0, self.sd_tol),
            clause("|skew|", self.skew, self.skew_tol),
            clause(
                "|excess_kurtosis|",
                self.excess_kurtosis,
                self.excess_kurtosis_tol
            ),
            clause("ks", self.ks, self.ks_tol),
            clause(
                "tail_mass_inner",
                self.tail_mass_inner,
                self.tail_bound_inner
            ),
            clause(
                "tail_mass_outer",
                self.tail_mass_outer,
                self.tail_bound_outer
            ),
            clause("max_abs", self.max_abs, self.max_abs_tol),
        )
    }
}

/// The adequacy screen's bounds at Kish effective size `n` (gam#2926). Each is the
/// level-`α/8` null quantile of its clause's statistic for `n` draws of an exact
/// N(0, 1) score, so such a score fails the screen with probability at most
/// [`AUTO_Z_NORMAL_SCREEN_ALPHA`], at every `n`. The mean and sd bounds are the
/// two-sided normal quantile over their standard errors, skewness and excess
/// kurtosis the same over their exact normal-sample moments, the KS distance
/// Kolmogorov's critical value in Stephens' finite-`n` form, each tail mass the
/// Poisson upper quantile of its expected count, and `max |z|` the level `n` draws
/// exceed with probability `α/8`. Below four effective draws skewness and excess kurtosis have
/// no such quantile, and the screen refuses only a skewness beyond 4 or an excess kurtosis
/// beyond 20.
struct NormalScreenBounds {
    mean: f64,
    sd: f64,
    skew: f64,
    excess_kurtosis: f64,
    ks: f64,
    tail_inner: f64,
    tail_outer: f64,
    max_abs: f64,
}

fn normal_screen_bounds(n: f64) -> Result<NormalScreenBounds, String> {
    let alpha = AUTO_Z_NORMAL_SCREEN_ALPHA / AUTO_Z_NORMAL_SCREEN_CLAUSES;
    let two_sided = standard_normal_quantile(1.0 - alpha / 2.0)?;
    let (skew, excess_kurtosis) = if n > 3.0 {
        let skew_sd = (6.0 * (n - 2.0) / ((n + 1.0) * (n + 3.0))).sqrt();
        let kurtosis_mean = -6.0 / (n + 1.0);
        let kurtosis_sd = (24.0 * n * (n - 2.0) * (n - 3.0)
            / ((n + 1.0) * (n + 1.0) * (n + 3.0) * (n + 5.0)))
            .sqrt();
        (
            two_sided * skew_sd,
            kurtosis_mean.abs() + two_sided * kurtosis_sd,
        )
    } else {
        (4.0, 20.0)
    };
    let tail = |sigma: f64| {
        poisson_upper_quantile(n * normal_two_sided_probability(sigma), alpha) / n
    };
    // 1 − (1 − α)^{1/n}: the per-draw exceedance that n draws reach with
    // probability α.
    let per_draw = -((-alpha).ln_1p() / n).exp_m1();
    let max_abs = -standard_normal_quantile(per_draw / 2.0)?;
    Ok(NormalScreenBounds {
        mean: two_sided / n.sqrt(),
        sd: two_sided / (2.0 * (n - 1.0).max(1.0)).sqrt(),
        skew,
        excess_kurtosis,
        ks: kolmogorov_critical_distance(alpha, n),
        tail_inner: tail(AUTO_Z_NORMAL_TAIL_SIGMA_INNER),
        tail_outer: tail(AUTO_Z_NORMAL_TAIL_SIGMA_OUTER),
        max_abs,
    })
}

/// The distance from their law that `n` draws exceed with probability `alpha`, in Stephens'
/// finite-`n` form of Kolmogorov's limit.
pub(super) fn kolmogorov_critical_distance(alpha: f64, n: f64) -> f64 {
    let root_n = n.sqrt();
    kolmogorov_upper_quantile(alpha) / (root_n + 0.12 + 0.11 / root_n)
}

/// `λ` with `P(K > λ) = α` for Kolmogorov's limit law,
/// `P(K > λ) = 2 Σ_{j≥1} (−1)^{j−1} e^{−2 j² λ²}`, by bisection on its
/// decreasing survival function.
fn kolmogorov_upper_quantile(alpha: f64) -> f64 {
    // `P(K > λ) = 2 Σ_{j≥1} (−1)^{j−1} e^{−2j²λ²}` alternates with strictly
    // decreasing terms, so the tail after term `j` is bounded by term `j + 1`,
    // and the series is summed until a term no longer resolves against the
    // partial sum: every later one is smaller still. `e^{−2j²λ²}` gets there at a
    // finite `j` for every `λ > 0`; the bisection below evaluates it on `(0.2, 5)`.
    let survival = |lambda: f64| {
        let mut sum = 0.0_f64;
        let mut j = 1_u32;
        loop {
            let jf = f64::from(j);
            let term = (-2.0 * jf * jf * lambda * lambda).exp();
            if term <= gam_linalg::roundoff::UNIT_ROUNDOFF * sum {
                break;
            }
            sum += if j % 2 == 1 { term } else { -term };
            j += 1;
        }
        2.0 * sum
    };
    let (mut low, mut high) = (0.2_f64, 5.0_f64);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if survival(middle) > alpha {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// The smallest count `k` with `P(X > k) ≤ α` for `X ~ Poisson(mean)`.
fn poisson_upper_quantile(mean: f64, alpha: f64) -> f64 {
    let mut log_pmf = -mean;
    let mut cdf = log_pmf.exp();
    let mut k = 0.0_f64;
    while 1.0 - cdf > alpha {
        k += 1.0;
        log_pmf += mean.ln() - k.ln();
        cdf += log_pmf.exp();
    }
    k
}

/// The total weight of a score and its Kish effective size, refused below two effective
/// observations.
fn effective_sample(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    context: &str,
) -> Result<(f64, f64), String> {
    if z.len() != weights.len() {
        return Err(format!(
            "{context} latent-score length mismatch: z={}, weights={}",
            z.len(),
            weights.len()
        ));
    }
    let total_weight = weights.iter().copied().sum::<f64>();
    let square_sum = weights.iter().map(|&w| w * w).sum::<f64>();
    if !(total_weight.is_finite()
        && total_weight > 0.0
        && square_sum.is_finite()
        && square_sum > 0.0)
    {
        return Err(format!("{context} requires positive finite total weight"));
    }
    let effective_n = total_weight * total_weight / square_sum;
    if !(effective_n.is_finite() && effective_n > 1.0) {
        return Err(format!(
            "{context} requires at least two effective observations of the latent score"
        ));
    }
    Ok((total_weight, effective_n))
}

/// The weighted mean and standard deviation of `z`, refused where the weights
/// carry fewer than two effective observations or the spread is inside the
/// weighted mean's rounding band.
pub(crate) fn weighted_location_scale(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    context: &str,
) -> Result<(f64, f64), String> {
    let (total_weight, _) = effective_sample(z, weights, context)?;
    let (mean, var) = weighted_mean_and_variance(z.view(), weights.view(), total_weight);
    let sd = var.sqrt();
    // A spread inside the weighted mean's rounding band `γ_{n+1}·max|z|` is arithmetic,
    // not variation.
    let z_magnitude = z.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if !(sd.is_finite()
        && sd > gam_linalg::roundoff::accumulation_growth(z.len() + 1) * z_magnitude)
    {
        return Err(format!(
            "{context} requires z with positive finite weighted standard deviation"
        ));
    }
    Ok((mean, sd))
}

/// Measure a latent-z sample against the standard-normal adequacy gate,
/// returning every statistic and bound rather than only the verdict.
pub(crate) fn latent_z_normal_adequacy(
    z: &Array1<f64>,
    weights: &Array1<f64>,
) -> Result<LatentNormalAdequacy, String> {
    let (total_weight, effective_n) =
        effective_sample(z, weights, "latent-measure auto-detection")?;
    let (mean, var) = weighted_mean_and_variance(z.view(), weights.view(), total_weight);
    let sd = var.sqrt();
    let bounds = normal_screen_bounds(effective_n)?;
    // A constant or non-finite sample has no shape: every standardized statistic divides by `sd`,
    // so each is undefined rather than large. `passes` refuses a `NaN`.
    let mut shape = [f64::NAN; 6];
    if mean.is_finite() && sd.is_finite() && sd > 0.0 {
        let standardized_moment = |order: i32| {
            z.iter()
                .zip(weights.iter())
                .map(|(&zi, &wi)| wi * ((zi - mean) / sd).powi(order))
                .sum::<f64>()
                / total_weight
        };
        let tail = |cutoff| weighted_tail_mass(z, weights, total_weight, cutoff);
        shape = [
            standardized_moment(3),
            standardized_moment(4) - 3.0,
            weighted_ks_to_standard_normal(z, weights, total_weight)?,
            tail(AUTO_Z_NORMAL_TAIL_SIGMA_INNER),
            tail(AUTO_Z_NORMAL_TAIL_SIGMA_OUTER),
            z.iter().fold(0.0_f64, |acc, &zi| acc.max(zi.abs())),
        ];
    }
    let [skew, excess_kurtosis, ks, tail_mass_inner, tail_mass_outer, max_abs] = shape;
    Ok(LatentNormalAdequacy {
        effective_n,
        mean,
        mean_tol: bounds.mean,
        sd,
        sd_tol: bounds.sd,
        skew,
        skew_tol: bounds.skew,
        excess_kurtosis,
        excess_kurtosis_tol: bounds.excess_kurtosis,
        ks,
        ks_tol: bounds.ks,
        tail_mass_inner,
        tail_bound_inner: bounds.tail_inner,
        tail_mass_outer,
        tail_bound_outer: bounds.tail_outer,
        max_abs,
        max_abs_tol: bounds.max_abs,
    })
}

pub(crate) fn weighted_ks_to_standard_normal(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    total_weight: f64,
) -> Result<f64, String> {
    let mut pairs = Vec::<(f64, f64)>::with_capacity(z.len());
    for (&zi, &wi) in z.iter().zip(weights.iter()) {
        if !zi.is_finite() || !wi.is_finite() || wi < 0.0 {
            return Err(
                "latent-measure KS diagnostic requires finite z and non-negative finite weights"
                    .to_string(),
            );
        }
        if wi > 0.0 {
            pairs.push((zi, wi));
        }
    }
    pairs.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .expect("validated latent z values are finite")
    });
    let mut prev = 0.0;
    let mut ks = 0.0_f64;
    for (zi, wi) in pairs {
        let cdf = normal_cdf(zi);
        let next = prev + wi / total_weight;
        ks = ks.max((cdf - prev).abs()).max((cdf - next).abs());
        prev = next;
    }
    Ok(ks)
}

pub(crate) fn weighted_tail_mass(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    total_weight: f64,
    cutoff: f64,
) -> f64 {
    z.iter()
        .zip(weights.iter())
        .filter(|&(&zi, _)| zi.abs() > cutoff)
        .map(|(_, &wi)| wi)
        .sum::<f64>()
        / total_weight
}

#[cfg(test)]
mod tests;

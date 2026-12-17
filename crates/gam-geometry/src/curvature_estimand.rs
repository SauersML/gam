//! What an estimate of a curvature reports: its interval, and a likelihood-ratio test of flatness.
//!
//! The criterion `V_p(κ)` is a negative log-likelihood or evidence with everything but `κ` at its
//! best value. Zero is an interior point of the family from spheres over flat space to hyperbolic
//! space, so the reference of the test is `χ²` with one degree of freedom.

/// Inverse standard-normal CDF using the shared tail-stable implementation.
fn inv_std_normal(p: f64) -> f64 {
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    gam_math::probability::standard_normal_quantile(p).unwrap_or(f64::NAN)
}

/// χ²₁ survival function `P(χ²₁ > t)` for `t ≥ 0` — the p-value of an
/// interior-point likelihood-ratio statistic on one degree of freedom.
///
/// Evaluated as the identity `P(χ²₁ > t) = P(|Z| > √t) = 2Φ(−√t) = erfc(√(t/2))`
/// rather than as the `2(1 − Φ(√t))` the definition is usually written in.
/// Those are the same function on paper and nothing alike in `f64`: `Φ(√t)`
/// closes on `1`, so the subtraction throws away every digit the answer is made
/// of. Measured against a 40-digit reference, it passed 1% relative error at
/// `t = 59.7`, reached 18% at `t = 67`, and returned **exactly zero** for every
/// `t ≥ 68.764` — the point where the true tail `1.11e−16` falls under
/// `ulp(1)/2` and `Φ(√t)` rounds to `1.0`. An LR statistic of 100 reported
/// `p = 0` where the truth is `1.5e−23`. That is not a rounding difference in a
/// diagnostic; it is a p-value of zero, and `flatness_lr_test` publishes it
/// through `FlatnessTest::p_value` into the Python `summary()`.
///
/// The `erfc` form subtracts nothing, so it holds full relative precision for
/// as long as its own result is representable: `t ≤ 1409` in the normal range,
/// and non-zero (subnormal, so with digits falling away) out to `t = 1482`.
/// That is 21x further out in `t` than the subtractive form reached, and the
/// range it gains is entirely the range where a p-value is worth computing at
/// all — below `t ≈ 60` the two forms agree to 14 digits.
///
/// The argument is routed through `erfcx` so the square is carried exactly:
/// `erfc(u) = erfcx(u)·exp(−u²)` with `u² = t/2`, and halving is exact in
/// binary. Handing `√(t/2)` to `erfc` directly instead would re-round the
/// square, and `erfc` converts a relative perturbation of its argument into
/// `2u²= t` times as much relative error in its result — `5.5e−14` at
/// `t = 1000`, against the `~ε` this form holds. It is the same correction
/// `probability::square_residual` exists for, available here for free because
/// `t/2` is exact and never has to be recovered.
pub(crate) fn chi2_1_sf(t: f64) -> f64 {
    if !(t > 0.0) {
        // Also catches NaN, for which no tail probability is defined.
        return if t.is_nan() { f64::NAN } else { 1.0 };
    }
    let half = 0.5 * t;
    gam_math::probability::erfcx_nonnegative(half.sqrt()) * (-half).exp()
}

/// `χ²₁(level)` quantile, evaluated from the small normal tail so a coverage
/// strictly below one never rounds its normal probability up to one.
pub(crate) fn chi2_1_quantile(level: f64) -> f64 {
    let z = inv_std_normal(0.5 * (1.0 - level));
    z * z
}

/// The geometric verdict implied by the sign of the κ confidence interval — a
/// topology-free, likelihood-based answer to "what curvature does my latent
/// space have?". Composes *within* a fixed topology candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvatureVerdict {
    /// CI lies strictly in `(0, ∞)` — spherical at the chosen level.
    Spherical,
    /// CI lies strictly in `(−∞, 0)` — hyperbolic at the chosen level.
    Hyperbolic,
    /// The CI contains `0`: the data do not tell the sign.
    Undetermined,
}

impl CurvatureVerdict {
    /// The name in reports.
    pub fn label(self) -> &'static str {
        match self {
            Self::Spherical => "spherical",
            Self::Hyperbolic => "hyperbolic",
            Self::Undetermined => "undetermined",
        }
    }
}

/// Where the point estimate `κ̂` sits relative to the chart-feasible search box
/// it was optimized in — the provenance the CI's `*_at_bound` flags give for the
/// interval's endpoints, and which `κ̂` itself did not carry (gam#2687).
///
/// `κ̂` is the argmin of `V_p` **over the box**. When the box constraint is
/// active, that argmin is a readout of the box rather than of the data: the
/// criterion never turned over inside it, and moving the box moves `κ̂` by
/// exactly as much. #2687 measured that directly — on the coverage fixture
/// `V_p` is strictly decreasing across the entire admissible interval, so
/// `κ̂ = 1.391` is the endpoint `0.5/max‖x‖²` to four figures in every
/// replicate, and widening the box to the resolution-derived end moves it to
/// 2.78 against a planted 1.5.
///
/// Consumers must not read a railed `κ̂` as an estimate. Two statistics
/// downstream of it change meaning when it is railed, and neither can detect it
/// on its own:
///
/// * the **profile CI** thresholds `2[V_p(κ) − V_p(κ̂)]` against `χ²₁`, which is
///   the Wilks region only when `κ̂` is an interior stationary point;
/// * the **flatness LR** compares `V_p(0)` against `V_p(κ̂)`, so a railed `κ̂`
///   understates the statistic (the true alternative optimum, if any, lies
///   outside the box) — an error in the conservative direction, but an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KappaEstimateSupport {
    /// `κ̂` is an interior stationary point of `V_p`: an estimate.
    Interior,
    /// `κ̂` IS `kappa_min`. The criterion was still descending toward the
    /// hyperbolic chart wall when the box stopped the search.
    RailedAtLowerBound,
    /// `κ̂` IS `kappa_max`. The criterion was still descending toward the
    /// antipodal fold when the box stopped the search.
    RailedAtUpperBound,
}

impl KappaEstimateSupport {
    /// Serialized provenance label, for the report surfaces.
    pub fn label(self) -> &'static str {
        match self {
            Self::Interior => "interior",
            Self::RailedAtLowerBound => "railed_at_lower_bound",
            Self::RailedAtUpperBound => "railed_at_upper_bound",
        }
    }
}

/// Where the profiled range `ℓ̂` sits relative to the range chart it was solved
/// in — the range coordinate's analogue of [`KappaEstimateSupport`], and for the
/// same reason (gam#2747).
///
/// `ℓ̂` is the argmin of `V(κ̂, ·)` over the chart, and the magnitude alone
/// cannot say whether the criterion turned over inside it. Unlike the κ box,
/// though, the range chart's two ends are not the same kind of place, and the
/// whole of gam#2747 on this coordinate is that conflating them hid a defect:
/// the bottom is an evaluability wall (below it the Gram's dynamic range exceeds
/// what a double-precision Cholesky resolves), while the TOP is the model's own
/// limit — `k → −d_κ`, the geodesic-distance kernel, which is conditionally
/// positive definite on all three space forms and therefore an ordinary smooth.
///
/// So a reader must be able to tell three things apart, not two:
///
/// * an interior minimum — `ℓ̂` is an estimate;
/// * an ARRIVAL at the distance-kernel face — `ℓ̂` is a lower bound with a
///   meaning, "the kernel is the geodesic distance", and nothing past it is a
///   different model;
/// * anything else — pinned by the user, stopped at the evaluability wall, or a
///   solve whose η-curvature does not identify the reduction.
///
/// The middle case is what `20bde053f` reported as "a readout of the box rather
/// than of the data" and reverted an enrollment over. It is not one, and saying
/// which of the three happened is how a consumer stops having to guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeEstimateSupport {
    /// `V_η = 0` with `V_ηη > 0` strictly inside the chart: an estimate, and the
    /// only case in which the profile's envelope/Schur reduction applies.
    Interior,
    /// `ℓ̂` is at the top of the chart, where the kernel has become `−d_κ` to
    /// within `√ε` in every design entry. An arrival, not a rail.
    DistanceKernelLimit,
    /// Pinned by an explicit `length_scale=`, parked at the evaluability wall,
    /// or otherwise not certified as an interior minimizer. `η̂` is locally
    /// constant in κ, so the profile takes the plain κ slice.
    LocallyFixed,
}

impl RangeEstimateSupport {
    /// Serialized provenance label, for the report surfaces.
    pub fn label(self) -> &'static str {
        match self {
            Self::Interior => "interior",
            Self::DistanceKernelLimit => "distance_kernel_limit",
            Self::LocallyFixed => "locally_fixed",
        }
    }
}

/// Profile-likelihood confidence interval for the fitted curvature `κ̂`.
///
/// The set is the Wilks region `{κ : 2[V_p(κ) − V_p(κ̂)] ≤ χ²_{1,1−α}}` where
/// `V_p` is the caller's profiled criterion (LAML/REML negative log-evidence,
/// already maximised over ρ and any nuisance ψ at each κ; `κ̂` is its minimiser,
/// so the profile *drop* `V_p(κ) − V_p(κ̂) ≥ 0` is what the CI walk thresholds at
/// `½χ²`). Because κ=0 is an
/// **interior** point of the smooth `S^d ← ℝ^d → H^d` family, no half-χ²
/// boundary correction is applied.
#[derive(Clone, Copy, Debug)]
pub struct KappaProfileCi {
    /// The profile minimiser κ̂ (caller-supplied; echoed for convenience).
    pub kappa_hat: f64,
    /// Lower CI endpoint.
    pub ci_lo: f64,
    /// Upper CI endpoint.
    pub ci_hi: f64,
    /// `true` if the lower walk hit the `kappa_min` chart bound before the
    /// profile drop reached the threshold (CI is left-open at the bound).
    pub lo_at_bound: bool,
    /// `true` if the upper walk hit the `kappa_max` chart bound before the
    /// profile drop reached the threshold (CI is right-open at the bound).
    pub hi_at_bound: bool,
    /// Whether the POINT ESTIMATE `κ̂` is itself a box endpoint (gam#2687).
    /// The two flags above answer "is this CI endpoint real?"; this one answers
    /// the prior question "is `κ̂` an estimate at all?", which nothing was
    /// answering. See [`KappaEstimateSupport`].
    pub kappa_hat_support: KappaEstimateSupport,
    /// Geometry verdict from the CI sign.
    pub verdict: CurvatureVerdict,
}

/// Result of the interior-point κ=0 likelihood-ratio test.
#[derive(Clone, Copy, Debug)]
pub struct FlatnessTest {
    /// LR statistic `2[V_p(0) − V_p(κ̂)] ≥ 0` (`V_p` is a negative log-evidence,
    /// so the constrained fit κ=0 has the larger `V_p`).
    pub lr_stat: f64,
    /// p-value against the **interior** χ²₁ reference (no boundary correction).
    pub p_value: f64,
    /// The fitted curvature, echoed.
    pub kappa_hat: f64,
}

/// Wald starting bracket `κ̂ ± z_{1−α/2} / √(∂²(−V_p)/∂κ²)` from the exact outer
/// curvature `v_pp = ∂²V_p/∂κ²` at κ̂ (which is `∂²(−V_p_evidence)` in the
/// negative-log-evidence convention used here, i.e. positive at a minimiser).
///
/// `v_pp` must be `> 0` (a genuine minimiser of `V_p`); the returned half-width
/// is `z / √v_pp`. Returns `None` when `v_pp` is non-positive (the Wald
/// approximation is undefined) or the coverage is outside `(0, 1)`.
pub fn wald_half_width(v_pp: f64, level: f64) -> Option<f64> {
    if !(v_pp.is_finite()) || v_pp <= 0.0 || !(level > 0.0 && level < 1.0) {
        return None;
    }
    let z = -inv_std_normal(0.5 * (1.0 - level));
    Some(z / v_pp.sqrt())
}

/// Interior-point likelihood-ratio test of `κ = 0` (flatness).
///
/// `lr = 2[V_p(0) − V_p(κ̂)] ~ χ²₁` under H₀: κ=0. Because the constant-curvature
/// family interpolates `S^d ← ℝ^d → H^d` smoothly, κ=0 is an interior point —
/// the reference is the full χ²₁, **not** the ½χ²₀ + ½χ²₁ mixture of a
/// variance-component boundary test. The p-value is `P(χ²₁ > lr)`.
///
/// * `v_p` — the profiled criterion (negative log-evidence).
/// * `kappa_hat` — the unconstrained fitted curvature.
///
/// `lr` is clamped at `0` to absorb tiny numerical negativity when κ̂≈0.
pub fn flatness_lr_test<F>(mut v_p: F, kappa_hat: f64) -> Result<FlatnessTest, String>
where
    F: FnMut(f64) -> Result<f64, String>,
{
    let v_hat = v_p(kappa_hat)?;
    let v_zero = v_p(0.0)?;
    if !v_hat.is_finite() || !v_zero.is_finite() {
        return Err("V_p evaluated to a non-finite value in the flatness test".into());
    }
    let lr_stat = (2.0 * (v_zero - v_hat)).max(0.0);
    let p_value = chi2_1_sf(lr_stat);
    Ok(FlatnessTest {
        lr_stat,
        p_value,
        kappa_hat,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_normal_remains_finite_for_subnormal_probability() {
        let quantile = inv_std_normal(f64::from_bits(1));
        assert!(quantile.is_finite() && quantile < -38.0 && quantile > -39.0);
        assert!(inv_std_normal(-0.1).is_nan());
        assert!(inv_std_normal(1.1).is_nan());
    }

    /// A criterion with its minimum `v0` at `k_star`, where its second derivative is `a`.
    fn quad(v0: f64, a: f64, k_star: f64) -> impl Fn(f64) -> Result<f64, String> {
        move |k: f64| Ok(v0 + 0.5 * a * (k - k_star) * (k - k_star))
    }

    #[test]
    fn wald_half_width_matches_closed_form() {
        let level = 0.95;
        let a = 3.0;
        let h = wald_half_width(a, level).expect("positive curvature");
        let z = inv_std_normal(0.5 * (1.0 + level));
        assert!((h - z / a.sqrt()).abs() < 1e-12);
        assert!(wald_half_width(0.0, level).is_none());
        assert!(wald_half_width(-1.0, level).is_none());
    }

    #[test]
    fn the_highest_coverage_has_a_finite_wald_interval() {
        let level = f64::from_bits(1.0_f64.to_bits() - 1);
        let width = wald_half_width(1.0, level).unwrap();
        assert!(width.is_finite() && width > 8.0 && width < 9.0);
        let tail = chi2_1_sf(chi2_1_quantile(level));
        assert!((tail / (1.0 - level) - 1.0).abs() < 2.0e-13);
    }

    #[test]
    fn wald_half_width_rejects_invalid_coverage() {
        for level in [0.0, -0.1, 1.0, 1.1, f64::NAN, f64::INFINITY] {
            assert!(wald_half_width(1.0, level).is_none());
        }
    }

    #[test]
    fn flatness_test_zero_when_minimiser_is_flat() {
        // κ̂ = 0 ⇒ lr = 0 ⇒ p = 1.
        let f = quad(1.0, 4.0, 0.0);
        let t = flatness_lr_test(|k| f(k), 0.0).unwrap();
        assert!(t.lr_stat.abs() < 1e-12);
        assert!((t.p_value - 1.0).abs() < 1e-12);
    }

    #[test]
    fn flatness_test_lr_and_pvalue_match_chi2_1() {
        // lr = 2[V_p(0) − V_p(κ̂)] = a κ⋆²; p = χ²₁ survival at that stat.
        let a = 3.0;
        let k_star = 0.8;
        let f = quad(0.5, a, k_star);
        let t = flatness_lr_test(|k| f(k), k_star).unwrap();
        let expected_lr = a * k_star * k_star;
        assert!((t.lr_stat - expected_lr).abs() < 1e-10, "lr {}", t.lr_stat);
        let expected_p = chi2_1_sf(expected_lr);
        assert!((t.p_value - expected_p).abs() < 1e-12);
        // No boundary correction: an interior χ²₁ p-value, NOT a half-χ². The
        // half-χ² mixture would give exactly half this tail; assert we did NOT
        // apply it.
        let half_chi2_p = 0.5 * expected_p;
        assert!((t.p_value - half_chi2_p).abs() > 1e-6);
    }

    #[test]
    fn chi2_1_sf_matches_known_quantiles() {
        // χ²₁(0.95) = 3.841459…; survival at that point is 0.05.
        let q = chi2_1_quantile(0.95);
        assert!((q - 3.841_458_820_694_124).abs() < 1e-6, "q {}", q);
        assert!((chi2_1_sf(q) - 0.05).abs() < 1e-9);
        assert!((chi2_1_sf(chi2_1_quantile(0.99)) - 0.01).abs() < 1e-9);
    }

    /// The tail is where an LR test actually reports, and it is the half of the
    /// domain the quantile check above cannot see: both of its probes sit at
    /// `t < 7`, where the discarded `2(1 − Φ(√t))` form was still correct to 16
    /// digits. References are `mpmath.erfc(sqrt(t/2))` at 40 digits.
    ///
    /// `t = 70` and beyond are the cases that used to return exactly `0.0`.
    #[test]
    fn chi2_1_sf_holds_relative_precision_into_the_deep_tail() {
        const CASES: [(f64, f64); 8] = [
            (4.0, 0.045_500_263_896_358_414),
            (25.0, 5.733_031_437_583_878_2e-7),
            (50.0, 1.537_459_794_428_034_9e-12),
            (67.0, 2.715_071_321_942_525_9e-16),
            (70.0, 5.930_445_850_082_486_8e-17),
            (100.0, 1.523_970_604_832_105_2e-23),
            (200.0, 2.088_487_583_762_544_8e-45),
            (1000.0, 1.795_832_784_800_726_2e-219),
        ];
        for (t, expected) in CASES {
            let got = chi2_1_sf(t);
            let relative = (got - expected).abs() / expected;
            assert!(
                relative < 1e-14,
                "chi2_1_sf({t}) = {got:e}, expected {expected:e}, rel {relative:e}"
            );
        }
    }

    /// A p-value is a probability: it must be finite, in `[0, 1]`, and
    /// monotonically non-increasing in the statistic. The subtractive form
    /// violated the last of these in the tail, where it quantized to a staircase
    /// of multiples of `2·ε` before flattening onto zero.
    #[test]
    fn chi2_1_sf_is_a_monotone_probability_across_the_whole_domain() {
        assert_eq!(chi2_1_sf(0.0), 1.0);
        assert_eq!(chi2_1_sf(-1.0), 1.0);
        assert!(chi2_1_sf(f64::NAN).is_nan());
        assert_eq!(chi2_1_sf(f64::INFINITY), 0.0);

        let mut previous = 1.0_f64;
        for step in 0..=14_000 {
            let t = 0.1 * f64::from(step);
            let p = chi2_1_sf(t);
            assert!(
                (0.0..=1.0).contains(&p),
                "chi2_1_sf({t}) = {p} is not a probability"
            );
            assert!(p <= previous, "chi2_1_sf rose at t={t}: {previous} -> {p}");
            assert!(p > 0.0, "chi2_1_sf({t}) underflowed to zero");
            previous = p;
        }
    }
}

//! What an estimate of a curvature reports: its interval, and a likelihood-ratio test of flatness.
//!
//! The criterion `V_p(κ)` is a negative log-likelihood or evidence with everything but `κ` at its
//! best value. Zero is an interior point of the family from spheres over flat space to hyperbolic
//! space, so the reference of the test is `χ²` with one degree of freedom.

fn inv_std_normal(p: f64) -> f64 {
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    gam_math::probability::standard_normal_quantile(p).unwrap_or(f64::NAN)
}

/// χ²₁ survival function `P(χ²₁ > t)` for `t ≥ 0`: the p-value of an interior-point
/// likelihood-ratio statistic on one degree of freedom.
///
/// It is `erfc(√(t/2))`, not the equal `2(1 − Φ(√t))`. There `Φ(√t)` closes on 1 and the
/// subtraction loses the digits of the answer: the relative error is 1% at `t = 59.7`, and from
/// `t = 68.764` on the result is zero. The `erfc` form keeps full relative precision while the
/// result is a normal number, `t ≤ 1409`, and is above zero until `t = 1482`.
///
/// `erfc(u) = erfcx(u)·exp(−u²)` with `u² = t/2` carries the square exactly, because halving is
/// exact in binary. `erfc` of a rounded `√(t/2)` would turn the rounding of its argument into `t`
/// times as much relative error: `5.5e−14` at `t = 1000`.
pub(crate) fn chi2_1_sf(t: f64) -> f64 {
    if !(t > 0.0) {
        // Also catches NaN, for which no tail probability is defined.
        return if t.is_nan() { f64::NAN } else { 1.0 };
    }
    let half = 0.5 * t;
    gam_math::probability::erfcx_nonnegative(half.sqrt()) * (-half).exp()
}

/// `χ²₁(level)` quantile, from the small normal tail, so that a coverage just below one does not
/// round up to one.
pub(crate) fn chi2_1_quantile(level: f64) -> f64 {
    let z = inv_std_normal(0.5 * (1.0 - level));
    z * z
}

/// What the sign of the κ confidence interval says about the geometry of the latent space, within
/// a fixed topology candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvatureVerdict {
    /// The interval lies in `(0, ∞)`.
    Spherical,
    /// The interval lies in `(−∞, 0)`.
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

/// Where the estimate `κ̂` sits in the box it was searched in (#2687).
///
/// `κ̂` is the argmin of `V_p` **over the box**. At an end of the box it says where the box ends,
/// not what the data hold: the criterion never turned over inside, and moving the box moves `κ̂` as
/// much. It must not be read as an estimate, and two statistics change meaning with it, neither of
/// which can tell:
///
/// * the **profile CI** compares `2[V_p(κ) − V_p(κ̂)]` with `χ²₁`, which is the Wilks region only
///   when `κ̂` is an interior stationary point;
/// * the **flatness LR** compares `V_p(0)` with `V_p(κ̂)`, so a railed `κ̂` understates the
///   statistic, an error in the conservative direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KappaEstimateSupport {
    /// `κ̂` is an interior stationary point of `V_p`: an estimate.
    Interior,
    /// `κ̂` is `kappa_min`: the criterion still fell toward the hyperbolic chart wall.
    RailedAtLowerBound,
    /// `κ̂` is `kappa_max`: the criterion still fell toward the antipodal fold.
    RailedAtUpperBound,
}

impl KappaEstimateSupport {
    /// The name in reports.
    pub fn label(self) -> &'static str {
        match self {
            Self::Interior => "interior",
            Self::RailedAtLowerBound => "railed_at_lower_bound",
            Self::RailedAtUpperBound => "railed_at_upper_bound",
        }
    }
}

/// Where the profiled range `ℓ̂`, the argmin of `V(κ̂, ·)`, sits in the chart it was solved in
/// (#2747).
///
/// The two ends of the chart are different places. The bottom is an evaluability wall: below it the
/// Gram's dynamic range exceeds what a double-precision Cholesky resolves. The top is the model's
/// own limit `k → −d_κ`, the geodesic-distance kernel, which is conditionally positive definite on
/// all three space forms and therefore an ordinary smooth. There `ℓ̂` is a lower bound with a
/// meaning, and nothing past it is a different model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeEstimateSupport {
    /// `V_η = 0` with `V_ηη > 0` strictly inside the chart: an estimate, and the only case in
    /// which the profile's envelope/Schur reduction applies.
    Interior,
    /// `ℓ̂` is at the top of the chart, where the kernel is `−d_κ` to within `√ε` in every design
    /// entry.
    DistanceKernelLimit,
    /// Pinned by an explicit `length_scale=`, at the evaluability wall, or otherwise not certified
    /// as an interior minimizer. `η̂` is locally constant in κ, so the profile takes the plain κ
    /// slice.
    LocallyFixed,
}

impl RangeEstimateSupport {
    /// The name in reports.
    pub fn label(self) -> &'static str {
        match self {
            Self::Interior => "interior",
            Self::DistanceKernelLimit => "distance_kernel_limit",
            Self::LocallyFixed => "locally_fixed",
        }
    }
}

/// Profile-likelihood confidence interval for the curvature `κ̂`: the Wilks region
/// `{κ : 2[V_p(κ) − V_p(κ̂)] ≤ χ²_{1,1−α}}`.
///
/// `V_p` is the caller's negative log-evidence (LAML/REML) with ρ and any nuisance ψ at their best
/// values at each κ, and `κ̂` its minimizer. κ=0 is an **interior** point of the smooth family
/// `S^d ← ℝ^d → H^d`, so there is no half-χ² boundary correction.
#[derive(Clone, Copy, Debug)]
pub struct KappaProfileCi {
    /// The minimizer, as the caller gave it.
    pub kappa_hat: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    /// The lower walk hit `kappa_min` before the profile reached the threshold: the interval is
    /// open there.
    pub lo_at_bound: bool,
    /// The same at `kappa_max`.
    pub hi_at_bound: bool,
    /// Whether `κ̂` itself is an end of the box.
    pub kappa_hat_support: KappaEstimateSupport,
    pub verdict: CurvatureVerdict,
}

/// Result of [`flatness_lr_test`].
#[derive(Clone, Copy, Debug)]
pub struct FlatnessTest {
    /// `2[V_p(0) − V_p(κ̂)] ≥ 0`.
    pub lr_stat: f64,
    /// Against χ²₁.
    pub p_value: f64,
    /// The minimizer, as the caller gave it.
    pub kappa_hat: f64,
}

/// Wald half-width `z_{1−α/2} / √v_pp` around `κ̂`, for the curvature `v_pp = ∂²V_p/∂κ²` of the
/// negative log-evidence there.
///
/// `None` when `v_pp` is not positive, where there is no Wald approximation, or the coverage is
/// outside `(0, 1)`.
pub fn wald_half_width(v_pp: f64, level: f64) -> Option<f64> {
    if !(v_pp.is_finite()) || v_pp <= 0.0 || !(level > 0.0 && level < 1.0) {
        return None;
    }
    let z = -inv_std_normal(0.5 * (1.0 - level));
    Some(z / v_pp.sqrt())
}

/// Likelihood-ratio test of `κ = 0` (flatness): `2[V_p(0) − V_p(κ̂)] ~ χ²₁` under H₀.
///
/// κ=0 is an interior point of the family, so the reference is the full χ²₁, **not** the
/// ½χ²₀ + ½χ²₁ mixture of a variance component at its boundary. `v_p` is the negative log-evidence
/// and `kappa_hat` its minimizer. The statistic is clamped at 0, below which only rounding takes
/// it.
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

    #[test]
    fn wald_half_width_matches_closed_form() {
        let level = 0.95;
        let a = 3.0;
        let h = wald_half_width(a, level).expect("positive curvature");
        let z = inv_std_normal(0.5 * (1.0 + level));
        assert!((h - z / a.sqrt()).abs() < 1e-12);
        for (bend, level) in [
            (0.0, level),
            (-1.0, level),
            (1.0, 0.0),
            (1.0, -0.1),
            (1.0, 1.0),
            (1.0, 1.1),
            (1.0, f64::NAN),
            (1.0, f64::INFINITY),
        ] {
            assert!(wald_half_width(bend, level).is_none(), "{bend} at {level}");
        }
    }

    #[test]
    fn the_highest_coverage_has_a_finite_wald_interval() {
        let level = f64::from_bits(1.0_f64.to_bits() - 1);
        let width = wald_half_width(1.0, level).unwrap();
        assert!(width.is_finite() && width > 8.0 && width < 9.0);
        let tail = chi2_1_sf(chi2_1_quantile(level));
        assert!((tail / (1.0 - level) - 1.0).abs() < 2.0e-13);
    }

    /// Twice the drop from κ = 0 to the minimum, against χ²₁: zero is inside the range of κ, so
    /// the p-value is not halved as at a boundary.
    #[test]
    fn flatness_test_lr_and_pvalue_match_chi2_1() {
        for (bend, minimum, expected_p) in [(4.0, 0.0, 1.0), (4.0, 1.0, 0.045_500_263_896_358_414)] {
            let criterion = |k: f64| Ok(0.5 + 0.5 * bend * (k - minimum) * (k - minimum));
            let test = flatness_lr_test(criterion, minimum).unwrap();
            assert!((test.lr_stat - bend * minimum * minimum).abs() < 1e-12, "{}", test.lr_stat);
            assert!((test.p_value - expected_p).abs() < 1e-12, "{}", test.p_value);
        }
    }

    /// Against `mpmath.erfc(sqrt(t/2))` at 40 digits. From `t = 70` on `2(1 − Φ(√t))` is zero.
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
        for (t, expected) in [(0.0, 1.0), (-1.0, 1.0), (f64::INFINITY, 0.0)] {
            assert_eq!(chi2_1_sf(t), expected);
        }
        assert!(chi2_1_sf(f64::NAN).is_nan());
        assert!((chi2_1_quantile(0.95) - 3.841_458_820_694_124).abs() < 1e-6);
    }
}

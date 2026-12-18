//! The dilogarithm `Li₂` and the trilogarithm `Li₃` on `[0, 1]`, for the kernels of the sphere.
//!
//! Up to `z = 0.5` both are their power series, summed until a term changes nothing. Above it:
//!
//! * `Li₂(z) = π²/6 − ln z·ln(1−z) − Li₂(1−z)`.
//! * `Li₃` has no such formula with two terms. Landen's
//!   `Li₃(z) + Li₃(1−z) + Li₃(z/(z−1)) = ζ(3) + …` needs `z/(z−1)`, where the power series doesn't
//!   converge. It is a series in `μ = ln z` (Wood 1992 §4): the limit `s → 3` of
//!   `Li_s(e^μ) = Γ(1−s)(−μ)^{s−1} + Σ_{k≥0} ζ(s−k) μ^k/k!`, in which the first term and that of
//!   `k = 2` diverge and their sum doesn't.
//!
//! The power series is no way to `Li₃` near 1 (#2475). What is left out after `K` terms is about
//! `K/2` times the last term, and 5000 terms left an error of 1.7e-8 for `z ≳ 0.9999`. That is
//! where two opposite points of the sphere are, `z = (1−cos γ)/2 → 1` in the kernel for `m = 3`,
//! and centers that are chosen far apart have such pairs. The series in `μ` has 10 terms and a
//! relative error of at most 5.0e-16 in the tests.

/// `Σ_{k≥1} z^k / k^power` for `z ∈ (0, 0.5]`, summed until a term changes nothing. Each term is at
/// most half of the one before, so all later ones together change nothing either.
fn unit_polylog_series(z: f64, power: i32) -> f64 {
    let mut sum = 0.0_f64;
    let mut zk = z;
    let mut k = 1.0_f64;
    loop {
        let next = sum + zk / k.powi(power);
        if next == sum {
            return sum;
        }
        sum = next;
        zk *= z;
        k += 1.0;
    }
}

/// The coefficients `ζ(3−k) / k!` of the series of `Li₃` in `μ = ln z`, for `k ≥ 3`.
///
/// `ζ(0) = −1/2`, and `ζ(−n) = −B_{n+1}/(n+1)` is 0 for every even `n ≥ 2`, so the odd `k ≥ 5` are
/// missing. Up to `k = 14` the relative error on `[0.5, 1)` is 5.0e-16.
const TRILOG_MU_SERIES: [(i32, f64); 7] = [
    (3, -1.0 / 12.0),                      // ζ(0)/3!    = (−1/2)/6
    (4, -1.0 / 288.0),                     // ζ(−1)/4!   = (−1/12)/24
    (6, 1.0 / 86_400.0),                   // ζ(−3)/6!   = (1/120)/720
    (8, -1.0 / 10_160_640.0),              // ζ(−5)/8!   = (−1/252)/40320
    (10, 1.0 / 870_912_000.0),             // ζ(−7)/10!  = (1/240)/3628800
    (12, -1.0 / 63_228_211_200.0),         // ζ(−9)/12!  = (−1/132)/479001600
    (14, 691.0 / 2_855_960_819_712_000.0), // ζ(−11)/14! = (691/32760)/14!
];

/// `Li₂(z) = Σ_{k≥1} z^k / k²` for `z ∈ [0, 1]`, and `NaN` for a `z` that is not finite.
#[inline]
pub(crate) fn dilog_unit(z: f64) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    let z = z.clamp(0.0, 1.0);
    if z == 0.0 {
        return 0.0;
    }
    if z >= 1.0 {
        return std::f64::consts::PI * std::f64::consts::PI / 6.0;
    }
    if z <= 0.5 {
        unit_polylog_series(z, 2)
    } else {
        let one_minus_z = 1.0 - z;
        let pi2_6 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
        pi2_6 - z.ln() * one_minus_z.ln() - dilog_unit(one_minus_z)
    }
}

/// `Li₂(v)` for `u + v = 1` where each was computed on its own, as `sin²(γ/2)` and `cos²(γ/2)` on
/// the sphere.
///
/// Only the smaller one has all its digits. Where two points meet `u` is exactly 0 and `v` is 1 up
/// to rounding, and `dilog_unit(v)` would differ in the last bit from center to center. So for
/// `u < v` it is `π²/6 − ln u · ln v − Li₂(u)`, whose product of logarithms is 0 at `u = 0`.
#[inline]
pub(crate) fn dilog_of_complement(u: f64, v: f64) -> f64 {
    if u <= v {
        let cross = if u <= 0.0 { 0.0 } else { u.ln() * v.ln() };
        std::f64::consts::PI * std::f64::consts::PI / 6.0 - cross - dilog_unit(u)
    } else {
        dilog_unit(v)
    }
}

/// `Li₃(z) = Σ_{k≥1} z^k / k³` for `z ∈ [0, 1]`, `ζ(3)` at 1 and `NaN` for a `z` that is not
/// finite. Above 0.5 (see the module) it is
///
/// ```text
/// Li₃(e^μ) = ζ(3) + ζ(2)·μ + (μ²/2)·(3/2 − ln(−μ)) + Σ_{k≥3} ζ(3−k)·μ^k/k!
/// ```
#[inline]
pub(crate) fn trilog_unit(z: f64) -> f64 {
    const ZETA3: f64 = 1.2020569031595942853997381615114499907649862923404988817922;
    const ZETA2: f64 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
    if !z.is_finite() {
        return f64::NAN;
    }
    let z = z.clamp(0.0, 1.0);
    if z == 0.0 {
        return 0.0;
    }
    if z >= 1.0 {
        return ZETA3;
    }
    if z > 0.5 {
        // `μ = ln z ∈ (−ln 2, 0)`; `μ → 0⁻` as `z → 1⁻`.
        let mu = z.ln();
        if mu == 0.0 {
            // `z < 1` but `ln z` underflowed to `-0.0`: the whole expansion
            // past `ζ(3)` is then below one ulp of `ζ(3)` anyway.
            return ZETA3;
        }
        let mut sum = ZETA3 + ZETA2 * mu + 0.5 * mu * mu * (1.5 - (-mu).ln());
        for (k, coeff) in TRILOG_MU_SERIES {
            sum += coeff * mu.powi(k);
        }
        return sum;
    }
    unit_polylog_series(z, 3)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── dilog_unit ────────────────────────────────────────────────────────────

    #[test]
    fn dilog_unit_zero_is_zero() {
        assert_eq!(dilog_unit(0.0), 0.0);
    }

    #[test]
    fn dilog_unit_at_one_is_pi_squared_over_six() {
        let expected = std::f64::consts::PI * std::f64::consts::PI / 6.0;
        assert!((dilog_unit(1.0) - expected).abs() < 1e-15);
    }

    #[test]
    fn dilog_unit_nan_input_returns_nan() {
        assert!(dilog_unit(f64::NAN).is_nan());
    }

    #[test]
    fn dilog_unit_at_half_matches_reflection_identity() {
        // Li₂(1/2) = π²/12 − (ln 2)²/2  (reflection at z = 1/2)
        let expected = std::f64::consts::PI.powi(2) / 12.0 - (2.0_f64).ln().powi(2) / 2.0;
        assert!((dilog_unit(0.5) - expected).abs() < 1e-14);
    }

    #[test]
    fn dilog_unit_is_positive_on_open_unit_interval() {
        for z in [0.1, 0.25, 0.5, 0.75, 0.9] {
            assert!(dilog_unit(z) > 0.0, "dilog_unit({z}) should be positive");
        }
    }

    #[test]
    fn dilog_unit_clamps_below_zero() {
        assert_eq!(dilog_unit(-1.0), dilog_unit(0.0));
    }

    #[test]
    fn dilog_unit_clamps_above_one() {
        assert!((dilog_unit(2.0) - dilog_unit(1.0)).abs() < 1e-15);
    }

    // ── trilog_unit ───────────────────────────────────────────────────────────

    #[test]
    fn trilog_unit_zero_is_zero() {
        assert_eq!(trilog_unit(0.0), 0.0);
    }

    #[test]
    fn trilog_unit_at_one_is_zeta3() {
        const ZETA3: f64 = 1.2020569031595942853997381615114499907649862923404988817922;
        assert!((trilog_unit(1.0) - ZETA3).abs() < 1e-14);
    }

    #[test]
    fn trilog_unit_nan_input_returns_nan() {
        assert!(trilog_unit(f64::NAN).is_nan());
    }

    #[test]
    fn trilog_unit_at_half_matches_known_value() {
        // Li₃(1/2) = 7ζ(3)/8 − π²·ln2/12 + (ln 2)³/6 ≈ 0.5372131936080403
        // (the previous literal 0.5372131936432659 was a stale, mistyped oracle;
        //  it disagreed with the true closed form by ~3.5e-11. The series
        //  Σ z^k/k³ this code computes matches the closed form to machine eps.)
        let expected = 0.5372131936080403_f64;
        assert!((trilog_unit(0.5) - expected).abs() < 1e-13);
    }

    #[test]
    fn trilog_unit_is_positive_on_open_unit_interval() {
        for z in [0.1, 0.25, 0.5, 0.75, 0.9] {
            assert!(trilog_unit(z) > 0.0, "trilog_unit({z}) should be positive");
        }
    }

    #[test]
    fn trilog_unit_clamps_below_zero() {
        assert_eq!(trilog_unit(-0.5), trilog_unit(0.0));
    }

    #[test]
    fn trilog_unit_clamps_above_one() {
        assert!((trilog_unit(2.0) - trilog_unit(1.0)).abs() < 1e-14);
    }

    /// `Li₃(z)` from `mpmath.polylog(3, z)` at 40 decimal digits, rounded to
    /// `f64`. Spans both branches and the antipodal approach `z → 1⁻`.
    const TRILOG_REFERENCE: [(f64, f64); 16] = [
        (0.05, 5.031_722_986_057_436_7e-2),
        (0.125, 1.270_295_409_793_486_0e-1),
        (0.25, 2.584_613_957_965_732_9e-1),
        (0.5, 5.372_131_936_080_402_1e-1),
        // First point on the `μ`-expansion side of the branch cut.
        (0.500_000_000_000_000_1, 5.372_131_936_080_403_2e-1),
        (0.6, 6.560_025_136_329_806_8e-1),
        (0.75, 8.444_258_088_622_044_2e-1),
        (0.9, 1.049_658_950_186_439_9),
        (0.95, 1.123_574_584_279_198_9),
        (0.99, 1.185_832_933_645_036_8),
        (0.999, 1.200_415_353_995_464_3),
        (0.9999, 1.201_892_455_084_581_5),
        (0.999_999, 1.202_055_258_232_362_7),
        (0.999_999_999, 1.202_056_901_514_660_3),
        (0.999_999_999_999, 1.202_056_903_157_949_3),
        (0.999_999_999_999_999, 1.202_056_903_159_592_7),
    ];

    #[test]
    fn trilog_unit_matches_high_precision_reference_across_both_branches() {
        // The old 5000-term direct series plateaued at 1.7e-8 relative for
        // `z ≳ 0.9999` (the antipodal end of the Sobolev m=3 sphere kernel).
        // The `μ` expansion is uniform to a few ulps across the whole range.
        let mut worst = 0.0_f64;
        let mut worst_z = f64::NAN;
        println!(
            "\n{:>22} {:>24} {:>24} {:>10}",
            "z", "reference Li3", "trilog_unit", "rel"
        );
        for (z, want) in TRILOG_REFERENCE {
            let got = trilog_unit(z);
            let rel = (got - want).abs() / want.abs();
            if rel > worst {
                worst = rel;
                worst_z = z;
            }
            println!("{z:>22.17} {want:>24.17e} {got:>24.17e} {rel:>10.2e}");
        }
        println!("\n  worst: {worst:.3e} at z = {worst_z}\n");
        assert!(
            worst < 4.0 * f64::EPSILON,
            "trilog_unit is off by {worst:.3e} relative at z = {worst_z}; the \
             mu expansion should hold the whole interval to a few ulps"
        );
    }

    #[test]
    fn trilog_unit_is_continuous_across_the_branch_switch() {
        // `z = 0.5` takes the direct series, the next representable value takes
        // the `μ` expansion. Two different algorithms must agree to roundoff or
        // the Gram matrix inherits a step.
        let below = trilog_unit(0.5);
        let above = trilog_unit(f64::from_bits(0.5_f64.to_bits() + 1));
        let jump = (above - below).abs() / below;
        println!("\n  branch switch at z=0.5: {below:.17e} -> {above:.17e}, rel step {jump:.2e}\n");
        assert!(
            jump < 4.0 * f64::EPSILON,
            "branch switch at z = 0.5 steps by {jump:.3e} relative"
        );
    }

    #[test]
    fn trilog_unit_is_monotone_increasing_up_to_zeta3() {
        // `Li₃` is strictly increasing on [0,1]. A truncation-tail artefact
        // near `z = 1` shows up here as a non-monotone approach to ζ(3).
        const ZETA3: f64 = 1.202_056_903_159_594_3;
        let mut prev = 0.0_f64;
        for i in 0..=2000 {
            let z = i as f64 / 2000.0;
            let v = trilog_unit(z);
            assert!(v >= prev, "trilog_unit decreased at z = {z}: {prev} -> {v}");
            assert!(
                v <= ZETA3 + 4.0 * f64::EPSILON,
                "trilog_unit({z}) = {v} > zeta(3)"
            );
            prev = v;
        }
        // And the approach to ζ(3) is monotone right up to the boundary. This
        // is the assertion the old 5000-term series could not make: its tail
        // error grew as `z → 1`, so `Li₃` crept back DOWN toward the plateau.
        let mut prev_tail = 0.0_f64;
        for k in 1..=15 {
            let z = 1.0 - 10.0_f64.powi(-k); // 0.9, 0.99, … increasing to 1⁻
            let v = trilog_unit(z);
            assert!(
                v >= prev_tail,
                "trilog_unit decreased approaching z = 1 at 1 - 1e-{k}: {prev_tail} -> {v}"
            );
            assert!(v <= ZETA3, "trilog_unit(1 - 1e-{k}) = {v} exceeds zeta(3)");
            prev_tail = v;
        }
        // The approach is not just monotone, it has the right SLOPE:
        // `Li₃'(z) = Li₂(z)/z`, so `Li₃(1−δ) = ζ(3) − ζ(2)·δ + O(δ² ln δ)`.
        // δ = 1e-12 keeps the difference ~1.6e-12, four orders above the ulp of
        // ζ(3), so the gap is resolved to ~1e-4 despite the cancellation. This
        // is the assertion that pins the boundary behaviour: the old series
        // approached a plateau 1.7e-8 BELOW ζ(3), which fails it by six orders.
        const ZETA2: f64 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
        let delta = 1e-12_f64;
        let gap = ZETA3 - trilog_unit(1.0 - delta);
        let predicted = ZETA2 * delta;
        let rel = (gap - predicted).abs() / predicted;
        println!(
            "\n  zeta(3) - Li3(1-1e-12) = {gap:.6e}, predicted zeta(2)*delta = {predicted:.6e}, rel {rel:.2e}\n"
        );
        assert!(
            rel < 1e-3,
            "the approach to zeta(3) has the wrong slope: gap {gap:.6e} vs \
             zeta(2)*delta {predicted:.6e} (rel {rel:.3e})"
        );
    }

    #[test]
    fn dilog_unit_matches_high_precision_reference() {
        // `mpmath.polylog(2, z)` at 40 dps, rounded to f64. The reflection
        // branch was already sound; this pins it alongside Li₃.
        const REFERENCE: [(f64, f64); 8] = [
            (0.05, 5.063_929_246_449_602_7e-2),
            (0.25, 2.676_526_390_827_326_2e-1),
            (0.5, 5.822_405_264_650_124_5e-1),
            (0.75, 9.784_693_929_303_061_0e-1),
            (0.9, 1.299_714_723_004_958_8),
            (0.99, 1.588_625_448_076_375_3),
            (0.999, 1.637_022_605_276_117_7),
            (0.999_999_999, 1.644_934_045_124_961_2),
        ];
        let mut worst = 0.0_f64;
        for (z, want) in REFERENCE {
            let rel = (dilog_unit(z) - want).abs() / want.abs();
            worst = worst.max(rel);
        }
        println!("\n  dilog_unit worst relative error: {worst:.3e}\n");
        assert!(
            worst < 4.0 * f64::EPSILON,
            "dilog_unit is off by {worst:.3e} relative"
        );
    }

    #[test]
    fn dilog_of_complement_is_one_number_at_coincidence() {
        // At coincidence the sphere hands over `u = 0` exactly and `v = 1` up to
        // rounding. `dilog_unit(v)` then differs by the last bits of `v`; the
        // complement form is `π²/6` for every such `v`.
        let pi2_6 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
        let below = f64::from_bits(1.0_f64.to_bits() - 1);
        let two_below = f64::from_bits(1.0_f64.to_bits() - 2);
        let above = f64::from_bits(1.0_f64.to_bits() + 1);
        for v in [two_below, below, 1.0, above] {
            assert_eq!(dilog_of_complement(0.0, v), pi2_6, "v = {v:e}");
        }
        assert_ne!(dilog_unit(below), dilog_unit(1.0));
    }

    #[test]
    fn dilog_of_complement_matches_high_precision_reference() {
        // Same `mpmath.polylog(2, v)` references as above, entered as the pair
        // `(1 − v, v)` so both branches of the complement form are exercised.
        const REFERENCE: [(f64, f64); 8] = [
            (0.05, 5.063_929_246_449_602_7e-2),
            (0.25, 2.676_526_390_827_326_2e-1),
            (0.5, 5.822_405_264_650_124_5e-1),
            (0.75, 9.784_693_929_303_061_0e-1),
            (0.9, 1.299_714_723_004_958_8),
            (0.99, 1.588_625_448_076_375_3),
            (0.999, 1.637_022_605_276_117_7),
            (0.999_999_999, 1.644_934_045_124_961_2),
        ];
        let mut worst = 0.0_f64;
        for (v, want) in REFERENCE {
            let rel = (dilog_of_complement(1.0 - v, v) - want).abs() / want.abs();
            worst = worst.max(rel);
        }
        println!("\n  dilog_of_complement worst relative error: {worst:.3e}\n");
        assert!(
            worst < 4.0 * f64::EPSILON,
            "dilog_of_complement is off by {worst:.3e} relative"
        );
    }
}

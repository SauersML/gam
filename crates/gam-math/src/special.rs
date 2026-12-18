//! Scalar special-function kernels that need only `std` and `libm`. They live in the lowest
//! crate so that any term, basis or inference code can use them without a dependency cycle.

use crate::double_double::DoubleDouble;
use std::sync::OnceLock;

pub use crate::polygamma::{
    digamma, ln_gamma_binet_remainder, ln_gamma_shift_gap, pentagamma, polygamma_shift_gap_stack,
    polygamma_stack, stirling_gap, stirling_gap_stack, tetragamma, trigamma,
};

/// `½ ln 2π`, the double nearest: Stirling's constant, and `−ln φ(0)` of the standard normal.
pub const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_8;

/// `C(n,k) = n! / (k!·(n−k)!)` as `f64`, exact up to `2^53`; `0.0` for `k > n`. The recurrence
/// `C(n,j+1) = C(n,j)·(n−j)/(j+1)` runs `min(k, n−k)` steps and forms no factorial.
#[inline]
pub fn binomial_coefficient_f64(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    if k == 0 || k == n {
        return 1.0;
    }
    let k_eff = k.min(n - k);
    // The recurrence runs in u128. At step `j` the product is the integer `C(n, j)`, and after
    // multiplying by `n-j` it is divisible by `j + 1`, so each division is exact. In f64
    // `(n−j)/(j+1)` is generally inexact and the drift misses the true integer well below
    // `2^53` (`C(54,24)` by one).
    let mut num: u128 = 1;
    for j in 0..k_eff {
        match num.checked_mul((n - j) as u128) {
            Some(scaled) => num = scaled / (j as u128 + 1),
            None => {
                // The product overflows u128: the coefficient is above `2^53`, past the
                // exactness contract, so the recurrence finishes in f64.
                let mut out = num as f64;
                for jj in j..k_eff {
                    // Divide the integer factors first: the unscaled product can overflow
                    // when the coefficient is finite.
                    out *= (n - jj) as f64 / (jj + 1) as f64;
                    if out.is_infinite() {
                        // Coefficients increase up to n/2: every remaining step is infinite.
                        return out;
                    }
                }
                return out;
            }
        }
    }
    num as f64
}

#[inline]
fn horner_polynomial(x: f64, coeffs: &[f64]) -> f64 {
    coeffs.iter().rev().fold(0.0, |acc, &c| acc * x + c)
}

/// `(Σ_k coeffs[k]·x^k) · exp(−x)` without overflow of the polynomial or underflow of the
/// exponential. Ordinary inputs use Horner; extreme ones carry Horner's signed magnitude in log
/// space and include `exp(-x)` before the final exponentiation. An empty polynomial is zero, NaN
/// propagates, and an infinite argument uses the polynomial's limiting sign.
#[inline]
pub fn stable_polynomial_times_exp_neg(x: f64, coeffs: &[f64]) -> f64 {
    if coeffs.is_empty() {
        return 0.0;
    }
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        if coeffs.iter().any(|c| !c.is_finite()) {
            return f64::NAN;
        }
        let Some(degree) = coeffs.iter().rposition(|&c| c != 0.0) else {
            return 0.0;
        };
        let sign = coeffs[degree].signum();
        return if x.is_sign_positive() {
            0.0_f64.copysign(sign)
        } else {
            f64::INFINITY.copysign(if degree % 2 == 0 { sign } else { -sign })
        };
    }
    if x == 0.0 {
        return coeffs[0];
    }
    if x <= 600.0 {
        let polynomial = horner_polynomial(x, coeffs);
        let exponential = (-x).exp();
        if polynomial.is_finite() && exponential.is_finite() {
            return polynomial * exponential;
        }
    }

    let log_x = x.abs().ln();
    let mut sign = 0.0_f64;
    let mut log_abs = f64::NEG_INFINITY;
    for &coefficient in coeffs.iter().rev() {
        if !coefficient.is_finite() {
            return f64::NAN;
        }
        log_abs += log_x;
        sign *= x.signum();
        if coefficient == 0.0 {
            continue;
        }
        let log_coefficient = coefficient.abs().ln();
        if sign == 0.0 {
            sign = coefficient.signum();
            log_abs = log_coefficient;
        } else if sign == coefficient.signum() {
            log_abs = logaddexp(log_abs, log_coefficient);
        } else if log_abs == log_coefficient {
            sign = 0.0;
            log_abs = f64::NEG_INFINITY;
        } else if log_abs > log_coefficient {
            log_abs += log_abs_one_minus_exp(log_coefficient - log_abs);
        } else {
            sign = coefficient.signum();
            log_abs = log_coefficient + log_abs_one_minus_exp(log_abs - log_coefficient);
        }
    }
    sign * (log_abs - x).exp()
}

/// The Gauss-Legendre rule with `n` points on `[-1, 1]`: `(nodes, weights)`, the nodes ascending, every
/// number within one unit in the last place of its true value. For odd `n` the middle node is `0.0`.
///
/// The nodes are the roots of the Legendre polynomial `P_n`. The weight of the root `x` is
/// `2/Σ_{i<n} (2i + 1)·P_i(x)²`, a sum of positive terms. The roots are found and the sum is formed in
/// double-double, because near `±1` a change of the node reaches the weight up to `4x/(1 − x²)` times
/// larger. That is 11,000 for the outermost of 128 nodes, so a weight read off a node in `f64` keeps
/// twelve digits there.
///
/// Up to [`KEPT_RULES`] points a rule is built once per process, because predictions ask for one at
/// every row.
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    static RULES: [OnceLock<(Vec<f64>, Vec<f64>)>; KEPT_RULES + 1] =
        [const { OnceLock::new() }; KEPT_RULES + 1];
    match RULES.get(n) {
        Some(rule) => rule.get_or_init(|| build_gauss_legendre(n)).clone(),
        None => build_gauss_legendre(n),
    }
}

/// The largest Gauss-Legendre rule that is kept.
const KEPT_RULES: usize = 384;

// A sum of two `DoubleDouble`s can lose digits under cancellation. A root's own correction shrinks what
// that costs, and the weight is a sum of positive terms.
fn build_gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut nodes, mut weights) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n.div_ceil(2) {
        let opposite = n - 1 - i;
        let guess = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let root = legendre_root(n, guess);
        if i != opposite {
            (nodes[i], nodes[opposite]) = (-root.high, root.high);
        }
        let values = legendre_values(n, root);
        let norm = (0..n).fold(DoubleDouble::ZERO, |sum, k| {
            sum + DoubleDouble::from_f64((2 * k + 1) as f64) * (values[k] * values[k])
        });
        weights[i] = 2.0 / norm.high;
        weights[opposite] = weights[i];
    }
    (nodes, weights)
}

/// `P_0, …, P_n` at `x`, by Bonnet's recurrence `(j + 1)P_{j+1} = (2j + 1)x·P_j − j·P_{j−1}`.
fn legendre_values(n: usize, x: DoubleDouble) -> Vec<DoubleDouble> {
    let mut values = Vec::with_capacity(n + 1);
    values.extend([DoubleDouble::from_f64(1.0), x]);
    for j in 1..n {
        let degree = j as f64;
        let rising = DoubleDouble::from_f64(2.0 * degree + 1.0) * x * values[j];
        let falling = DoubleDouble::from_f64(degree) * values[j - 1];
        values.push((rising - falling) / DoubleDouble::from_f64(degree + 1.0));
    }
    values
}

/// The root of `P_n` near `guess`, by Newton's method with `P_n' = n(x·P_n − P_{n−1})/(x² − 1)`.
///
/// Newton contracts quadratically from the cosine guess, so every step is smaller than the one before
/// until the iterate reaches the root's rounding band. The first step that does not shrink is noise and
/// is not taken. The magnitudes strictly decrease through a finite set of floats, so the loop ends
/// without a cap.
fn legendre_root(n: usize, guess: f64) -> DoubleDouble {
    let mut root = DoubleDouble::from_f64(guess);
    let mut last_step = f64::INFINITY;
    loop {
        let values = legendre_values(n, root);
        let slope = DoubleDouble::from_f64(n as f64) * (root * values[n] - values[n - 1])
            / (root * root - DoubleDouble::from_f64(1.0));
        let step = values[n] / slope;
        if !(step.high.abs() < last_step) {
            return root;
        }
        root = root - step;
        last_step = step.high.abs();
    }
}

// Exponential-family scalar kernels, from which every deviance, KL and working-weight
// evaluation is built. Each is accurate where the naive formula cancels (small arguments,
// probabilities near the boundary), and no branch forms an intermediate that overflows before a
// representable result (#2470).

/// `softplus(x) = ln(1 + e^x)`, as `max(x, 0) + ln(1 + e^{-|x|})` so that neither tail overflows.
#[inline]
pub fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// The logistic function `σ(x) = 1 / (1 + e^{-x})`, with the exponential always of a
/// non-positive argument.
#[inline]
pub fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `x·ln(y)` with the convention `0·ln(0) = 0` of the deviance kernels.
#[inline]
pub fn xlogy(x: f64, y: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x * y.ln() }
}

/// `ln(e^a + e^b)` without forming either exponential; `-∞` when both arguments are `-∞`.
#[inline]
pub fn logaddexp(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let hi = a.max(b);
    let lo = a.min(b);
    if hi.is_infinite() {
        hi
    } else {
        hi + (lo - hi).exp().ln_1p()
    }
}

/// `e^x − 1 − x`. For `|x| ≤ 1/2` the Taylor tail is summed directly, so nothing cancels against
/// `x`; beyond that `exp_m1` is accurate on its own.
#[inline]
pub fn expm1_minus_x(x: f64) -> f64 {
    if !x.is_finite() {
        return x.abs();
    }
    if x.abs() > 0.5 {
        return x.exp_m1() - x;
    }
    exponential_from_square(0.5 * x * x, x)
}

/// `term·(1 + x/3 + x²/(3·4) + …)` for `|x| ≤ 1/2`: the series of the exponential from its square
/// term on, which the caller gives.
#[inline]
fn exponential_from_square(mut term: f64, x: f64) -> f64 {
    let mut sum = term;
    let mut k = 2.0;
    loop {
        k += 1.0;
        term *= x / k;
        let next = sum + term;
        if next == sum {
            return next;
        }
        sum = next;
    }
}

/// `ln(1 + x) − x`.
///
/// With `u = x/(2 + x)`, `ln(1 + x) = 2 atanh(u)` and `2u − x = −x u`, so the remainder is
/// `−u (x − 2(atanh(u)/u − 1))`. For `|x| ≤ 1/2` that is [`atanh_excess`] at `u² ≤ 1/9`, whose
/// double is below a sixth of `|x|`: nothing cancels. Beyond it `ln_1p` is accurate on its own.
#[inline]
pub fn log1p_minus_x(x: f64) -> f64 {
    ln_1p_and_remainder(x).1
}

/// `(ln(1 + x), ln(1 + x) − x)` for one logarithm or one series ([`log1p_minus_x`]). In the
/// series branch the remainder is at most `0.4 |x|`, so adding it to `x` is accurate.
#[inline]
pub fn ln_1p_and_remainder(x: f64) -> (f64, f64) {
    if x.is_nan() || x == f64::INFINITY {
        return (x, -x);
    }
    if x.abs() > 0.5 {
        let log = x.ln_1p();
        return (log, log - x);
    }
    let u = x / (2.0 + x);
    let remainder = -u * (x - 2.0 * atanh_excess(u * u));
    (x + remainder, remainder)
}

/// `atanh(√z)/√z − 1 = Σ_{j≥1} z^j/(2j + 1)` for `0 ≤ z ≤ 1/9`.
///
/// Every term is positive. The terms past `j = 16` add at most `z^17/(35(1 − z))`, below half a
/// unit roundoff of the sum, which is at least `z/3`. Up to `z = 1/81` the terms past `j = 8` add
/// at most `z^9/(19(1 − z))`, below one unit roundoff, and are left out. Estrin's order has a
/// dependency chain of four steps where Horner's has sixteen.
#[inline(always)]
pub(crate) fn atanh_excess(z: f64) -> f64 {
    const TERMS: [f64; 16] = {
        let mut terms = [0.0; 16];
        let mut index = 0;
        while index < terms.len() {
            terms[index] = 1.0 / (2 * index + 3) as f64;
            index += 1;
        }
        terms
    };
    let z2 = z * z;
    let z4 = z2 * z2;
    let z8 = z4 * z4;
    let pair = |i: usize| TERMS[i] + TERMS[i + 1] * z;
    let quad = |i: usize| pair(i) + pair(i + 2) * z2;
    let octet = |i: usize| quad(i) + quad(i + 4) * z4;
    if z <= 1.0 / 81.0 {
        z * octet(0)
    } else {
        z * (octet(0) + octet(8) * z8)
    }
}

/// The nonconstant Taylor terms of exprel for finite `|x| <= 1/2`. Without the leading one,
/// log_exprel can use log1p and keep the first-order term near zero.
#[inline]
fn exprel_minus_one_small(x: f64) -> f64 {
    exponential_from_square(0.5 * x, x)
}

/// `ln(exprel(x))`; no exponential of a positive argument is formed.
#[inline]
pub fn log_exprel(x: f64) -> f64 {
    if !x.is_finite() {
        x
    } else if x.abs() <= 0.5 {
        exprel_minus_one_small(x).ln_1p()
    } else if x > 0.0 {
        x + (-(-x).exp()).ln_1p() - x.ln()
    } else {
        (-x.exp()).ln_1p() - (-x).ln()
    }
}

/// `ln|1 − e^x|` for `x ≠ 0`, through [`crate::probability::log1mexp_positive`] on both sides.
#[inline]
pub fn log_abs_one_minus_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + crate::probability::log1mexp_positive(x)
    } else {
        crate::probability::log1mexp_positive(-x)
    }
}

/// The Bregman divergence `bd0(x, m) = x·ln(x/m) + m − x` of the Poisson deviance (Loader's
/// `bd0`), summed as a series in `(x − m)/(x + m)` when the arguments are within 20% of each
/// other, so that near-equal logarithms never cancel. `bd0(0, m) = m` exactly.
#[inline]
pub fn bd0(x: f64, m: f64) -> f64 {
    if x == 0.0 {
        return m;
    }
    if x == m {
        return 0.0;
    }
    let hi = x.max(m);
    let lo = x.min(m);
    let relative_gap = (x - m).abs() / hi;
    if relative_gap < 0.2 {
        let v = ((x - m) / hi) / (1.0 + lo / hi);
        let mut sum = (x - m) * v;
        let mut ej = 2.0 * (x * v);
        let v2 = v * v;
        let mut denominator = 3.0;
        loop {
            ej *= v2;
            let next = sum + ej / denominator;
            if next == sum {
                return next;
            }
            sum = next;
            denominator += 2.0;
        }
    }
    x * (x.ln() - m.ln()) + (m - x)
}

/// Bernoulli KL divergence in natural coordinates, `KL(σ(a) ‖ σ(b))`, without subtracting an
/// entropy from a cross entropy. For `|b − a| ≤ 1/2` only second-order remainders are evaluated;
/// the tail branches orient the event so the reference probability never rounds to one.
#[inline]
pub fn bernoulli_kl_from_logits(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == b {
        return 0.0;
    }
    if a == f64::NEG_INFINITY {
        return softplus(b);
    }
    if a == f64::INFINITY {
        return softplus(-b);
    }
    if b.is_infinite() {
        return f64::INFINITY;
    }
    let h = b - a;
    if h.abs() <= 0.5 {
        // Orient toward the rarer reference event: a large positive `a` would round `σ(a)` to
        // one and erase a representable right-tail KL.
        let (p, local_h) = if a <= 0.0 {
            (logistic(a), h)
        } else {
            (logistic(-a), -h)
        };
        let em1 = local_h.exp_m1();
        let x = p * em1;
        return log1p_minus_x(x) + p * expm1_minus_x(local_h);
    }
    let (reference, target) = if a <= 0.0 { (a, b) } else { (-a, -b) };
    // Weight each logit before subtracting: target-reference can overflow. exp(reference) is
    // split in half so that a tiny probability does not round to zero before a large logit
    // brings the product back into range.
    let half_exp = (0.5 * reference).exp();
    let weighted_reference = (reference * half_exp) * half_exp;
    let weighted_target = (target * half_exp) * half_exp;
    (weighted_reference - weighted_target) / (1.0 + half_exp * half_exp)
        + softplus(target) - softplus(reference)
}


/// Exact power-of-two decomposition `x = mantissa · 2^exponent` for a positive
/// finite `f64`, including subnormals. The mantissa lies in `[1, 2)`.
#[inline]
pub(crate) fn positive_frexp(x: f64) -> (f64, i32) {
    assert!(x.is_finite() && x > 0.0);
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);
    if raw_exp != 0 {
        let mantissa = f64::from_bits((1023_u64 << 52) | fraction);
        (mantissa, raw_exp - 1023)
    } else {
        let leading = 63_i32 - fraction.leading_zeros() as i32;
        let shift = 52_i32 - leading;
        let normalized = fraction << shift;
        let mantissa = f64::from_bits((1023_u64 << 52) | (normalized & ((1_u64 << 52) - 1)));
        (mantissa, -1022 - shift)
    }
}

/// `mantissa · 2^exponent` for a positive mantissa, first renormalised into `[1, 2)`, so the
/// result overflows or underflows only when it is unrepresentable itself. A subnormal result is
/// scaled in units of the least positive subnormal, so it is rounded once.
#[inline]
pub(crate) fn scale_normalized_power_of_two(mut mantissa: f64, mut exponent: i32) -> f64 {
    while mantissa >= 2.0 {
        mantissa *= 0.5;
        exponent += 1;
    }
    while mantissa < 1.0 {
        mantissa *= 2.0;
        exponent -= 1;
    }
    if exponent > 1023 {
        return f64::INFINITY;
    }
    if exponent >= -1022 {
        let power = f64::from_bits(((exponent + 1023) as u64) << 52);
        return mantissa * power;
    }
    if exponent < -1075 {
        return 0.0;
    }
    let units = mantissa * 2.0_f64.powi(exponent + 1074);
    units * f64::from_bits(1)
}

/// `a·b·c/d` for positive finite inputs. The binary exponent is carried separately, so no
/// intermediate overflow or underflow changes a representable result.
#[inline]
pub fn scaled_positive_product_quotient(a: f64, b: f64, c: f64, d: f64) -> f64 {
    assert!(a.is_finite() && a > 0.0);
    assert!(b.is_finite() && b > 0.0);
    assert!(c.is_finite() && c > 0.0);
    assert!(d.is_finite() && d > 0.0);
    let (ma, ea) = positive_frexp(a);
    let (mb, eb) = positive_frexp(b);
    let (mc, ec) = positive_frexp(c);
    let (md, ed) = positive_frexp(d);
    scale_normalized_power_of_two((ma * mb) * (mc / md), ea + eb + ec - ed)
}

#[cfg(test)]
mod exponential_family_kernel_tests {
    use super::*;

    #[test]
    fn log_exprel_preserves_small_arguments_and_reflection() {
        for x in [1e-8_f64, 1e-16, 1e-100, 1e-300] {
            for sign in [-1.0, 1.0] {
                let argument = sign * x;
                let expected = argument * 0.5 + argument * argument / 24.0;
                let got = log_exprel(argument);
                assert!((got / expected - 1.0).abs() < 4.0 * f64::EPSILON,
                    "x={argument}: got {got}, expected {expected}");
            }
            let difference = log_exprel(x) - log_exprel(-x);
            assert!((difference / x - 1.0).abs() < 4.0 * f64::EPSILON);
        }
    }

    /// `ln(1 + x) − x` against 70-digit values across the series branch, at both of
    /// its ends (`u² = 1/9` at `x = −1/2`) and where `ln(1 + x)` cancels against `x`.
    #[test]
    fn log1p_minus_x_matches_high_precision_references() {
        for (x, reference) in [
            (-0.5_f64, -1.9314718055994530942e-1),
            (-0.25, -3.7682072451780927439e-2),
            (-0.001, -5.0033358353350016382e-7),
            (1e-09, -4.9999999966666672920e-19),
            (0.125, -7.2169643436165454612e-3),
            (0.375, -5.6546268881465384190e-2),
            (0.5, -9.4534891891835618022e-2),
        ] {
            let relative = ((log1p_minus_x(x) - reference) / reference).abs();
            assert!(relative <= 4.0 * f64::EPSILON, "x={x:e}: relative error {relative:e}");
        }
    }

    #[test]
    fn exponential_family_kernels_have_correct_infinite_limits_and_propagate_nan() {
        assert_eq!(expm1_minus_x(f64::INFINITY), f64::INFINITY);
        assert_eq!(expm1_minus_x(f64::NEG_INFINITY), f64::INFINITY);
        assert_eq!(log1p_minus_x(f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(log_exprel(f64::INFINITY), f64::INFINITY);
        assert_eq!(log_exprel(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(logaddexp(f64::INFINITY, f64::INFINITY), f64::INFINITY);
        assert!(expm1_minus_x(f64::NAN).is_nan());
        assert!(log1p_minus_x(f64::NAN).is_nan());
        assert!(log_exprel(f64::NAN).is_nan());
        for x in [0.0, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(logaddexp(f64::NAN, x).is_nan());
            assert!(logaddexp(x, f64::NAN).is_nan());
        }
    }

    #[test]
    fn softplus_and_logistic_agree_with_their_definitions_away_from_the_tails() {
        for &x in &[-3.0_f64, -0.7, 0.0, 0.4, 2.5] {
            assert!((softplus(x) - (1.0 + x.exp()).ln()).abs() <= 4.0 * f64::EPSILON);
            assert!((logistic(x) - 1.0 / (1.0 + (-x).exp())).abs() <= 4.0 * f64::EPSILON);
        }
        assert_eq!(softplus(800.0), 800.0);
        assert_eq!(softplus(-800.0), 0.0);
        assert_eq!(logistic(800.0), 1.0);
        assert_eq!(logistic(-800.0), 0.0);
    }

    #[test]
    fn remainders_match_the_direct_formula_where_it_does_not_cancel() {
        for &x in &[-0.75_f64, 0.6, 1.5] {
            assert!((expm1_minus_x(x) - (x.exp_m1() - x)).abs() <= 8.0 * f64::EPSILON);
            assert!((log1p_minus_x(x) - (x.ln_1p() - x)).abs() <= 8.0 * f64::EPSILON);
            assert!((log_exprel(x) - (x.exp_m1() / x).ln()).abs() <= 8.0 * f64::EPSILON);
        }
        // The series branch keeps relative accuracy where the naive form
        // would return pure cancellation noise.
        let x = 1.0e-6;
        let series = expm1_minus_x(x);
        assert!((series - 0.5 * x * x).abs() <= 1.0e-6 * 0.5 * x * x);
    }

    #[test]
    fn bd0_is_the_poisson_bregman_divergence() {
        assert_eq!(bd0(0.0, 2.5), 2.5);
        assert_eq!(bd0(3.0, 3.0), 0.0);
        for &(x, m) in &[(3.0_f64, 2.0_f64), (10.0, 10.5), (0.2, 7.0)] {
            let direct = x * (x / m).ln() + m - x;
            assert!((bd0(x, m) - direct).abs() <= 16.0 * f64::EPSILON * direct.abs().max(1.0));
        }
        let large = bd0(1e308, 1.1e308);
        let expected = 1e307 * bd0(10.0, 11.0);
        assert!((large / expected - 1.0).abs() < 3e-14);
    }

    #[test]
    fn bernoulli_kl_from_logits_is_the_kl_divergence_between_the_two_bernoullis() {
        for &(a, b) in &[(0.3_f64, -0.2_f64), (-2.0, -1.8), (4.0, 1.0), (0.0, 0.0)] {
            let p = logistic(a);
            let q = logistic(b);
            let direct = xlogy(p, p / q) + xlogy(1.0 - p, (1.0 - p) / (1.0 - q));
            assert!((bernoulli_kl_from_logits(a, b) - direct).abs() <= 1.0e-13);
        }
    }

    #[test]
    fn bernoulli_kl_retains_finite_extreme_logit_divergences() {
        for sign in [-1.0, 1.0] {
            assert_eq!(bernoulli_kl_from_logits(sign * f64::MAX, -sign * f64::MAX), f64::MAX);
            let got = bernoulli_kl_from_logits(-sign * 1000.0, -sign * 1e308);
            assert!(got > 0.0 && got.is_finite());
            // The omitted terms are smaller by more than 300 decimal orders.
            let expected_log = -1000.0 + 1e308_f64.ln();
            assert!((got.ln() - expected_log).abs() < 2e-13);
        }
    }

    #[test]
    fn bernoulli_kl_respects_deterministic_distribution_limits() {
        for a in [f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(bernoulli_kl_from_logits(a, a), 0.0);
            assert_eq!(bernoulli_kl_from_logits(a, -a), f64::INFINITY);
            assert_eq!(bernoulli_kl_from_logits(a, 0.0), std::f64::consts::LN_2);
            assert_eq!(bernoulli_kl_from_logits(1000.0, a), f64::INFINITY);
            assert!(bernoulli_kl_from_logits(a, f64::NAN).is_nan());
            assert!(bernoulli_kl_from_logits(f64::NAN, a).is_nan());
        }
    }

    #[test]
    fn logaddexp_and_log_abs_one_minus_exp_handle_their_edge_cases() {
        assert_eq!(logaddexp(f64::NEG_INFINITY, f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!((logaddexp(1.0, 2.0) - (1.0_f64.exp() + 2.0_f64.exp()).ln()).abs() <= 4.0 * f64::EPSILON);
        assert!((log_abs_one_minus_exp(-1.0) - (1.0 - (-1.0_f64).exp()).ln()).abs() <= 4.0 * f64::EPSILON);
        assert!((log_abs_one_minus_exp(1.0) - (1.0_f64.exp() - 1.0).ln()).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn binary_exponent_arithmetic_round_trips_and_survives_intermediate_overflow() {
        for &x in &[1.0_f64, 0.3, 1.0e300, 5.0e-320, f64::MIN_POSITIVE] {
            let (mantissa, exponent) = positive_frexp(x);
            assert!((1.0..2.0).contains(&mantissa));
            assert_eq!(scale_normalized_power_of_two(mantissa, exponent), x);
        }
        // The inputs are decimal literals, so the exact product is a few ulps
        // off the decimal result; the point is that no intermediate overflowed
        // or underflowed on the way there.
        let got = scaled_positive_product_quotient(1.0e-300, 1.0, 1.0e308, 1.0);
        assert!((got - 1.0e8).abs() <= 4.0 * f64::EPSILON * 1.0e8);
        let got = scaled_positive_product_quotient(1.0e-300, 1.0e-200, 1.0, 1.0e-300);
        assert!((got - 1.0e-200).abs() <= 4.0 * f64::EPSILON * 1.0e-200);
        assert_eq!(scaled_positive_product_quotient(2.0, 3.0, 5.0, 4.0), 7.5);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The polygamma family, as single functions and as one stack, against a 50-digit `mpmath` evaluation. The rows
    /// reach from the pole over the positive root of ψ and the end of the recurrence to the asymptotic limit.
    #[test]
    fn polygamma_family_matches_independent_high_precision_reference() {
        // (x, ψ(x), ψ₁(x), ψ₂(x), ψ₃(x))
        const POLYGAMMA_REFERENCE: [[f64; 5]; 22] = [
            [1e-08, -100000000.57721564, 1.0000000000000002e+16, -2e+24, 5.999999999999999e+32],
            [0.0001, -10000.577051183514, 100000001.64469367, -2000000000002.403, 5.999999999999999e+16],
            [0.01, -100.56088545786868, 10001.621213528313, -2000002.340398677, 600000006.2510618],
            [0.1, -10.423754940411076, 101.43329915079275, -2001.8614573783436, 60004.51287679026],
            [0.25, -4.2274535333762655, 17.19732915450711, -129.32773993753693, 1538.7821440091884],
            [0.5, -1.9635100260214235, 4.934802200544679, -16.82879664423432, 97.40909103400244],
            [1.0, -0.5772156649015329, 1.6449340668482264, -2.4041138063191885, 6.493939402266829],
            [1.4616321449683622, -9.241265521729427e-17, 0.9676722454476212, -0.8855263379671844, 1.5509985657339065],
            [2.0, 0.42278433509846713, 0.6449340668482264, -0.4041138063191886, 0.49393940226682914],
            [3.5, 1.103156640645243, 0.3303577561002349, -0.1082040516417274, 0.07030584881725205],
            [7.0, 1.8727843350984672, 0.15354517795933756, -0.023530472985855238, 0.007198198563125445],
            [8.0, 2.01564147795561, 0.1331370146940314, -0.017699569195767775, 0.004699239795945104],
            [10.0, 2.251752589066721, 0.10516633568168575, -0.011049834970802067, 0.0023199013042898686],
            [19.0, 2.9178924132947808, 0.05404090603769619, -0.0029197100973139254, 0.0003154143837079449],
            [19.999, 2.9704727201051075, 0.05127345119229945, -0.0026283917972403977, 0.00026941563155986057],
            [20.0, 2.970523992242149, 0.05127082293520312, -0.0026281224023146548, 0.0002693742213396389],
            [20.001, 2.970575261751068, 0.05126819494748101, -0.0026278530487948894, 0.0002693328196036835],
            [25.0, 3.198742512851974, 0.04081066325722558, -0.001665279318422468, 0.0001358846365082737],
            [100.0, 4.600161852738087, 0.010050166663333571, -0.00010100499983335, 2.030199990001333e-06],
            [10000.0, 9.210290371142849, 0.00010000500016666666, -1.000100005e-08, 2.00030002e-12],
            [100000000.0, 18.420680738952367, 1.000000005e-08, -1.00000001e-16, 2.0000000300000002e-24],
            [1000000000000000.0, 34.538776394910684, 1.0000000000000005e-15, -1.000000000000001e-30, 2.000000000000003e-45],
        ];

        let scalars: [fn(f64) -> f64; 4] = [digamma, trigamma, tetragamma, pentagamma];
        for [x, reference @ ..] in POLYGAMMA_REFERENCE {
            let stack = polygamma_stack(x, 4);
            assert_eq!(stack[4], 0.0, "polygamma_stack({x}, 4) past its orders");
            for (order, want) in reference.into_iter().enumerate() {
                // The absolute term binds only at the root of ψ, where the recurrence cancels.
                let budget = 1e-14 * want.abs() + 1e-15;
                for got in [scalars[order](x), stack[order]] {
                    let error = (got - want).abs();
                    assert!(
                        error <= budget,
                        "ψ_{order}({x}): got {got:.17e}, want {want:.17e} (error {error:.3e} > {budget:.3e})"
                    );
                }
            }
        }
        // Non-positive and non-finite arguments are outside the domain.
        for bad in [0.0_f64, -1.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(scalars.iter().all(|polygamma| polygamma(bad).is_nan()), "ψ_k({bad}) must be NaN");
            let stack = polygamma_stack(bad, 3);
            assert!(
                stack[..3].iter().all(|entry| entry.is_nan()) && stack[3..] == [0.0, 0.0],
                "polygamma_stack({bad}, 3) = {stack:?}"
            );
        }
    }

    #[test]
    fn gauss_legendre_integrates_polynomials_exactly() {
        // An n-point rule is exact for polynomials of degree ≤ 2n−1.
        for n in [1usize, 2, 3, 5, 8, 40, 64] {
            let (nodes, weights) = gauss_legendre(n);
            assert_eq!(nodes.len(), n);
            assert_eq!(weights.len(), n);
            assert!(nodes.windows(2).all(|w| w[0] < w[1]), "nodes ascending");
            if !n.is_multiple_of(2) {
                assert_eq!(nodes[n / 2], 0.0, "odd-n central node is exact zero");
            }
            // The odd degrees integrate to zero by symmetry, so the error is measured against `Σ|w·xᵈ|`, the size of
            // the terms that cancel. At even degrees that is the exact value itself.
            for degree in 0..(2 * n) {
                let term = |(x, w): (&f64, &f64)| w * x.powi(degree as i32);
                let quadrature: f64 = nodes.iter().zip(&weights).map(term).sum();
                let magnitude: f64 = nodes.iter().zip(&weights).map(|p| term(p).abs()).sum();
                let exact = if degree % 2 == 1 {
                    0.0
                } else {
                    2.0 / (degree as f64 + 1.0)
                };
                let scale = magnitude.max(exact);
                // `n = 1` puts its only node at exactly zero, so every odd
                // degree has nothing to cancel and must come out exactly zero.
                if scale == 0.0 {
                    assert_eq!(quadrature, 0.0, "n={n}, x^{degree}");
                    continue;
                }
                assert!(
                    (quadrature - exact).abs() / scale < 1.0e-13,
                    "n={n} rule must integrate x^{degree} exactly: got {quadrature:.17e}, \
                     want {exact:.17e}"
                );
            }
        }
    }

    /// `(node, weight)` over the positive half, from a root solve with sixty digits. The rule is symmetric.
    const GL8: [(f64, f64); 4] = [
        (0.183434642495649805, 0.362683783378361983),
        (0.525532409916328986, 0.313706645877887287),
        (0.796666477413626740, 0.222381034453374471),
        (0.960289856497536232, 0.101228536290376259),
    ];
    const GL16: [(f64, f64); 8] = [
        (0.0950125098376374402, 0.189450610455068496),
        (0.281603550779258913, 0.182603415044923589),
        (0.458016777657227386, 0.169156519395002538),
        (0.617876244402643748, 0.149595988816576732),
        (0.755404408355003034, 0.124628971255533872),
        (0.865631202387831744, 0.0951585116824927848),
        (0.944575023073232576, 0.0622535239386478929),
        (0.989400934991649933, 0.0271524594117540949),
    ];

    /// The two outermost nodes of 128, where a weight read off a rounded node was wrong by 3e-13.
    const GL128: [(f64, f64); 2] = [
        (0.999077459977375895, 0.00104581267934034878),
        (0.999824887947131914, 0.000449380960292090376),
    ];

    #[test]
    fn gauss_legendre_matches_sixty_digits_to_one_unit_in_the_last_place() {
        for (n, reference) in [(8usize, &GL8[..]), (16, &GL16[..]), (128, &GL128[..])] {
            let (nodes, weights) = gauss_legendre(n);
            for (k, &(node, weight)) in reference.iter().enumerate() {
                let index = n - reference.len() + k;
                let (got_node, got_weight) = (nodes[index], weights[index]);
                assert!((got_node / node - 1.0).abs() <= f64::EPSILON, "n={n}: {got_node:e} for {node:e}");
                let relative = (got_weight / weight - 1.0).abs();
                assert!(relative <= f64::EPSILON, "n={n}: {got_weight:e} for {weight:e}");
                let mirror = n - 1 - index;
                assert_eq!((nodes[mirror], weights[mirror]), (-got_node, got_weight));
            }
        }
    }

    #[test]
    fn binom_small_exact_values() {
        for (n, k, exact) in [
            (3, 5, 0.0),
            (0, 1, 0.0),
            (0, 0, 1.0),
            (100, 0, 1.0),
            (20, 20, 1.0),
            (5, 2, 10.0),
            (10, 3, 120.0),
            (10, 7, 120.0),
            (20, 10, 184_756.0),
            // One short of the integer when the recurrence runs in f64.
            (54, 24, 1_402_659_561_581_460.0),
            (54, 30, 1_402_659_561_581_460.0),
        ] {
            assert_eq!(binomial_coefficient_f64(n, k), exact, "C({n}, {k})");
        }
    }

    #[test]
    fn binom_large_finite_row_sums_to_the_binomial_theorem() {
        let total: f64 = (0..=1023).map(|k| binomial_coefficient_f64(1023, k)).sum();
        let expected = f64::from_bits(2046_u64 << 52); // 2^1023
        assert!((total / expected - 1.0).abs() < 2e-14, "row sum={total:e}");
        assert!(binomial_coefficient_f64(1029, 514).is_finite());
        assert_eq!(binomial_coefficient_f64(1030, 515), f64::INFINITY);
    }

    #[test]
    fn poly_exp_nonfinite_x_uses_mathematical_limits() {
        assert_eq!(
            stable_polynomial_times_exp_neg(f64::INFINITY, &[1.0, 2.0]),
            0.0
        );
        assert_eq!(
            stable_polynomial_times_exp_neg(f64::NEG_INFINITY, &[1.0, 2.0]),
            f64::NEG_INFINITY
        );
        assert!(stable_polynomial_times_exp_neg(f64::NAN, &[1.0]).is_nan());
        assert_eq!(stable_polynomial_times_exp_neg(f64::NEG_INFINITY, &[1.0]), f64::INFINITY);
    }

    #[test]
    fn poly_exp_retains_products_with_unrepresentable_factors() {
        for (x, coefficients, log_expected) in [
            (800.0_f64, vec![1e308], 1e308_f64.ln() - 800.0),
            (100.0, vec![0.0, 1e308], 1e308_f64.ln() + 100.0_f64.ln() - 100.0),
            (-800.0, vec![1e-308], 1e-308_f64.ln() + 800.0),
            (750.0, vec![0.0, 0.0, 0.0, 0.0, 0.0, -1.0], 5.0 * 750.0_f64.ln() - 750.0),
        ] {
            let actual = stable_polynomial_times_exp_neg(x, &coefficients);
            assert!(actual.is_finite() && actual != 0.0);
            assert!((actual.abs().ln() - log_expected).abs() < 2e-12);
        }
        assert_eq!(stable_polynomial_times_exp_neg(800.0, &[0.0, 0.0]), 0.0);
        let mut coefficients = vec![1e308];
        coefficients.resize(1000, 0.0);
        let actual = stable_polynomial_times_exp_neg(800.0, &coefficients);
        assert!((actual.ln() - (1e308_f64.ln() - 800.0)).abs() < 1e-12);
    }

    #[test]
    fn poly_exp_matches_its_definition_on_the_direct_and_the_log_space_path() {
        assert_eq!(stable_polynomial_times_exp_neg(1.0, &[]), 0.0);
        // At x = 0 the result is the constant coefficient.
        assert_eq!(stable_polynomial_times_exp_neg(0.0, &[3.0, 1.0, 2.0]), 3.0);
        let got = stable_polynomial_times_exp_neg(1.5, &[2.0, 3.0]);
        assert!((got - 6.5 * (-1.5_f64).exp()).abs() < 1e-14, "got={got}");
        // Past x = 600 the logarithmic path; x² e^{−x} is still a normal double at x = 620.
        for (x, coefficients, expected) in [
            (700.0_f64, &[1.0][..], (-700.0_f64).exp()),
            (620.0, &[0.0, 0.0, 1.0][..], (2.0 * 620.0_f64.ln() - 620.0).exp()),
        ] {
            let got = stable_polynomial_times_exp_neg(x, coefficients);
            assert!((got - expected).abs() / expected < 1e-12, "x={x}: got={got:e} expected={expected:e}");
        }
    }
}

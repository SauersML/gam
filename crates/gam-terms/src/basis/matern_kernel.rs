//! A Matérn kernel: its value and its radial derivatives.

use super::*;

/// Canonical domain guard for Matérn kernel evaluations: distance `r` must be
/// finite and non-negative, length scale must be finite and positive. Single
/// source of truth for the `(r, length_scale)` validity check shared by every
/// Matérn kernel/derivative function below.
#[inline(always)]
pub(crate) fn validate_matern_inputs(r: f64, length_scale: f64) -> Result<(), BasisError> {
    if !r.is_finite() || r < 0.0 {
        crate::bail_invalid_basis!("Matérn kernel distance must be finite and non-negative");
    }
    validate_matern_length_scale(length_scale)
}

/// Canonical guard for the length-scale-only Matérn sites: length scale must be
/// finite and positive. Shared by `validate_matern_inputs` and by callers that
/// validate the distance separately (or have no distance argument).
#[inline(always)]
pub(crate) fn validate_matern_length_scale(length_scale: f64) -> Result<(), BasisError> {
    if !length_scale.is_finite() || length_scale <= 0.0 {
        crate::bail_invalid_basis!("Matérn length_scale must be finite and positive");
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn matern_kernel_from_distance(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
) -> Result<f64, BasisError> {
    validate_matern_inputs(r, length_scale)?;
    // `φ = P(a)·e^{−a}` with `a = √(2ν)·r/ℓ`.
    let (root, polynomial): (f64, &[f64]) = match nu {
        MaternNu::Half => (1.0, &[1.0]),
        MaternNu::ThreeHalves => (3.0_f64.sqrt(), &[1.0, 1.0]),
        MaternNu::FiveHalves => (5.0_f64.sqrt(), &[1.0, 1.0, 1.0 / 3.0]),
        MaternNu::SevenHalves => (7.0_f64.sqrt(), &[1.0, 1.0, 2.0 / 5.0, 1.0 / 15.0]),
        MaternNu::NineHalves => (3.0, &[1.0, 1.0, 3.0 / 7.0, 2.0 / 21.0, 1.0 / 105.0]),
    };
    let a = root * (r / length_scale);
    Ok(stable_nonnegative_poly_times_exp_neg(a, polynomial))
}

/// `θ_n = (2n − 1)·θ_{n−1} + a²·θ_{n−2}`, by powers of `a`.
const REVERSE_BESSEL: [&[f64]; 5] = [
    &[1.0],
    &[1.0, 1.0],
    &[3.0, 3.0, 1.0],
    &[15.0, 15.0, 6.0, 1.0],
    &[105.0, 105.0, 45.0, 10.0, 1.0],
];

/// The functions `φ_0 = φ`, `φ_{k+1} = φ_k'(r)/r` of a Matérn kernel at one distance, each times
/// `exp(decay)`.
pub(crate) struct MaternLadder {
    n: usize,
    s: f64,
    a: f64,
    /// `exp((decay − a)/2)`. One half is multiplied before the polynomial and one behind it, so a
    /// result is zero only when it is too small for `f64` itself.
    half: f64,
}

impl MaternLadder {
    /// With a `decay` other than zero ([`nearest_decay`]), `r` must be positive.
    pub(crate) fn new(
        r: f64,
        length_scale: f64,
        nu: MaternNu,
        decay: f64,
    ) -> Result<Self, BasisError> {
        validate_matern_inputs(r, length_scale)?;
        let s = (2.0 * nu.half_integer_value()).sqrt() / length_scale;
        let a = s * r;
        let n = nu.half_integer_value() as usize;
        Ok(Self { n, s, a, half: (0.5 * (decay - a)).exp() })
    }

    /// `r^(2k−m)·φ_k`, which is `s^m` times a function of `a` alone. Infinite at `r = 0` where it
    /// has no limit.
    ///
    /// `φ_k = (−s²)^k·e^{−a}·θ_{n−k}(a)/θ_n(0)`, where `θ_{−j}(a) = θ_{j−1}(a)/a^{2j−1}`.
    pub(crate) fn rung(&self, k: usize, m: usize) -> f64 {
        if self.half == 0.0 {
            // The polynomial can be infinite here.
            return 0.0;
        }
        let n = self.n;
        let (theta, power) = if k <= n {
            (REVERSE_BESSEL[n - k], 2 * k as i32 - m as i32)
        } else {
            (REVERSE_BESSEL[k - n - 1], 2 * n as i32 + 1 - m as i32)
        };
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let size = sign * self.s.powi(m as i32) * self.a.powi(power) / REVERSE_BESSEL[n][0];
        let polynomial = theta.iter().rev().fold(0.0_f64, |sum, c| sum * self.a + c);
        size * self.half * polynomial * self.half
    }
}

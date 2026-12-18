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
    let (a, polynomial) = matern_polynomial(r, length_scale, nu);
    Ok(stable_nonnegative_poly_times_exp_neg(a, polynomial))
}

/// `a = √(2ν)·r/ℓ` and the coefficients of `P` in the kernel `φ = P(a)·e^{−a}`.
#[inline(always)]
fn matern_polynomial(r: f64, length_scale: f64, nu: MaternNu) -> (f64, &'static [f64]) {
    let (root, polynomial): (f64, &[f64]) = match nu {
        MaternNu::Half => (1.0, &[1.0]),
        MaternNu::ThreeHalves => (3.0_f64.sqrt(), &[1.0, 1.0]),
        MaternNu::FiveHalves => (5.0_f64.sqrt(), &[1.0, 1.0, 1.0 / 3.0]),
        MaternNu::SevenHalves => (7.0_f64.sqrt(), &[1.0, 1.0, 2.0 / 5.0, 1.0 / 15.0]),
        MaternNu::NineHalves => (3.0, &[1.0, 1.0, 3.0 / 7.0, 2.0 / 21.0, 1.0 / 105.0]),
    };
    (root * (r / length_scale), polynomial)
}

/// `φ(r) − 1`.
///
/// `φ` is rounded by `ε` however close to `1` it is, and in a kernel far longer than `r` it differs
/// from `1` by no more than about `(r/ℓ)²`. This keeps the digits that `φ` loses there.
///
/// `φ − 1 = −e^{−a}·(e^a − P(a))`. No coefficient of `P` is larger than the `1/j!` of `e^a`, so the
/// series of the difference has terms of one sign. From `a = 1` on `φ` is far enough from `1`.
pub(crate) fn matern_kernel_less_one(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
) -> Result<f64, BasisError> {
    validate_matern_inputs(r, length_scale)?;
    let (a, polynomial) = matern_polynomial(r, length_scale, nu);
    if a >= 1.0 {
        return Ok(stable_nonnegative_poly_times_exp_neg(a, polynomial) - 1.0);
    }
    let (mut power, mut inverse_factorial, mut difference) = (1.0_f64, 1.0_f64, 0.0_f64);
    // 1/21! is below the rounding of the first term.
    for j in 1_u32..=20 {
        power *= a;
        inverse_factorial /= f64::from(j);
        let own = polynomial.get(j as usize).copied().unwrap_or(0.0);
        difference += (inverse_factorial - own) * power;
    }
    Ok(-difference * (-a).exp())
}

/// The value of a Matérn kernel as a function of `r`, `ℓ` and `ν`.
pub(crate) type MaternValue = fn(f64, f64, MaternNu) -> Result<f64, BasisError>;

/// The function that the columns of a smooth with this `chart` are made of, and whether it is
/// `φ − 1` instead of `φ`.
///
/// Where every column of the chart sums to zero, up to the rounding of a factorization, a constant
/// added to the kernel changes nothing. The digits that `φ` loses in a long kernel moved the
/// criterion by as much as it can resolve, and the search for the length ended there (#2668).
pub(crate) fn matern_value(chart: Option<ArrayView2<'_, f64>>) -> (MaternValue, bool) {
    let sums_to_zero = chart.is_some_and(|chart| {
        let growth = gam_linalg::roundoff::accumulation_growth(chart.nrows() * chart.nrows());
        chart.columns().into_iter().all(|column| {
            column.sum().abs() <= growth * column.iter().map(|value| value.abs()).sum::<f64>()
        })
    });
    if sums_to_zero {
        (matern_kernel_less_one, true)
    } else {
        (matern_kernel_from_distance, false)
    }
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

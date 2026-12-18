//! Double-double arithmetic in binary64 (#2946).
//!
//! A [`DoubleDouble`] is a pair `high + low` formed by error-free transformations, and it carries
//! no bound. The proofs in `probability::normal_table`'s tests pair one with `rounding`, a rigorous
//! upper bound on `|high + low − exact|`, where `exact` is the value the operations that formed it
//! would give on exact inputs.
//!
//! Every bound rests only on IEEE-754 binary64 semantics under round-to-nearest, with no overflow,
//! and on no published double-word constant:
//! - [`DoubleDouble::two_sum`] (Knuth, *TAOCP* Vol. 2, §4.2.2; Møller 1965) gives `s + t = a + b`
//!   exactly.
//! - [`DoubleDouble::product`] forms `p = fl(ab)` and `e = fma(a, b, −p)`. The fused multiply-add is
//!   correctly rounded, so `|p + e − ab|` is at most `η/2` with `η = 2⁻¹⁰⁷⁴`, and zero while
//!   `|ab| ≥ 2⁻⁹⁷⁰`.
//! - Any other correctly rounded `+ − × ÷ √` errs by at most `u·|x| + η/2` of its exact result `x`,
//!   with `u = ε/2`. Against the computed result that is at most `u·|fl(x)|/(1 − u) + η/2`.
//!
//! **Rounding of the bounds themselves.** Each bound is a nonnegative expression evaluated in
//! `f64`. With `m` rounded operations, and one more for each `u·|fl(x)|` charged in place of
//! `u·|x|`, the computed value can fall short of the exact one by at most the factor `(1 − u)^m`.
//! Since `(1 − u)^−m ≤ 1 + γ_m`, with Wilkinson's `γ_m = m·u/(1 − m·u)`, every operation there
//! returns its formula times `1 + γ_{m+3}`; the three extra operations cover forming that factor
//! and the product. Each operation's comment states its `m`.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// The smallest positive subnormal, `η = 2⁻¹⁰⁷⁴`: twice the most any correctly rounded operation or
/// fused remainder errs by beyond its relative band.
pub(crate) const SMALLEST_SUBNORMAL: f64 = f64::from_bits(1);

/// A double-double number `high + low` with `|low| ≤ ulp(high)/2`: about 32 decimal digits. It carries
/// no error bound.
#[derive(Clone, Copy, Debug)]
pub struct DoubleDouble {
    pub high: f64,
    pub low: f64,
}

impl DoubleDouble {
    pub const ZERO: Self = Self { high: 0.0, low: 0.0 };

    pub fn from_f64(value: f64) -> Self {
        Self { high: value, low: 0.0 }
    }

    /// The nearest `f64`.
    pub fn to_f64(self) -> f64 {
        self.high + self.low
    }

    /// Knuth's `2Sum`: `high + low = a + b` exactly, whatever the magnitudes.
    #[inline(always)]
    pub fn two_sum(a: f64, b: f64) -> Self {
        let sum = a + b;
        let virtual_b = sum - a;
        Self {
            high: sum,
            low: (a - (sum - virtual_b)) + (b - virtual_b),
        }
    }

    /// `2Prod`: `high + low = ab` within `η/2`, by one fused multiply-add.
    #[inline(always)]
    pub fn product(a: f64, b: f64) -> Self {
        let product = a * b;
        Self {
            high: product,
            low: a.mul_add(b, -product),
        }
    }

    /// Fast2Sum: `high + low` renormalized, for `|high| ≥ |low|`.
    fn renormalized(high: f64, low: f64) -> Self {
        let sum = high + low;
        Self {
            high: sum,
            low: low - (sum - high),
        }
    }

    /// One Newton correction on the `f64` root, which doubles its digits. Zero for a value that isn't
    /// positive: a difference that is zero can round to just below it.
    pub fn sqrt(self) -> Self {
        if self.high <= 0.0 {
            return Self::ZERO;
        }
        let root = self.high.sqrt();
        let remainder = self - Self::product(root, root);
        Self::renormalized(root, remainder.to_f64() / (2.0 * root))
    }
}

/// The sloppy sum. Its error is relative to `|self| + |other|`, so under cancellation the result can
/// lose all relative accuracy.
impl Add for DoubleDouble {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let head = Self::two_sum(self.high, other.high);
        Self::renormalized(head.high, head.low + self.low + other.low)
    }
}

impl Neg for DoubleDouble {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            high: -self.high,
            low: -self.low,
        }
    }
}

impl Sub for DoubleDouble {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl Mul for DoubleDouble {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let head = Self::product(self.high, other.high);
        Self::renormalized(head.high, head.low + (self.high * other.low + self.low * other.high))
    }
}

/// Three quotient digits, each divided off the remainder.
impl Div for DoubleDouble {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        let first = self.high / other.high;
        let remainder = self - other * Self::from_f64(first);
        let second = remainder.high / other.high;
        let rest = remainder - other * Self::from_f64(second);
        Self::renormalized(first, second) + Self::from_f64(rest.high / other.high)
    }
}

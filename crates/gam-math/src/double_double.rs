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
//! - A fused product forms `p = fl(ab)` and `e = fma(a, b, −p)`. The fused multiply-add is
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

/// The smallest positive subnormal, `η = 2⁻¹⁰⁷⁴`: twice the most any correctly rounded operation or
/// fused remainder errs by beyond its relative band.
pub(crate) const SMALLEST_SUBNORMAL: f64 = f64::from_bits(1);

/// A double-double number `high + low` with `|low| ≤ ulp(high)/2`. It carries no error bound.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DoubleDouble {
    pub(crate) high: f64,
    pub(crate) low: f64,
}

impl DoubleDouble {
    pub(crate) fn from_f64(value: f64) -> Self {
        Self { high: value, low: 0.0 }
    }

    /// Knuth's `2Sum`: `high + low = a + b` exactly, whatever the magnitudes.
    #[inline(always)]
    pub(crate) fn two_sum(a: f64, b: f64) -> Self {
        let sum = a + b;
        let virtual_b = sum - a;
        Self {
            high: sum,
            low: (a - (sum - virtual_b)) + (b - virtual_b),
        }
    }
}

/// The arithmetic of the Gauss-Legendre rule (`special::gauss_legendre`). `add` is the sloppy form: it
/// can lose all relative accuracy under cancellation. A root's own correction shrinks what that costs,
/// and the weight is a sum of positive terms.
impl DoubleDouble {
    /// Fast2Sum: `high + low` renormalized, for `|high| ≥ |low|`.
    pub(crate) fn renormalized(high: f64, low: f64) -> Self {
        let sum = high + low;
        Self {
            high: sum,
            low: low - (sum - high),
        }
    }

    pub(crate) fn add(self, other: Self) -> Self {
        let head = Self::two_sum(self.high, other.high);
        Self::renormalized(head.high, head.low + self.low + other.low)
    }

    pub(crate) fn negated(self) -> Self {
        Self {
            high: -self.high,
            low: -self.low,
        }
    }

    pub(crate) fn sub(self, other: Self) -> Self {
        self.add(other.negated())
    }

    pub(crate) fn mul(self, other: Self) -> Self {
        let product = self.high * other.high;
        let residual = self.high.mul_add(other.high, -product);
        Self::renormalized(product, residual + (self.high * other.low + self.low * other.high))
    }

    /// Three quotient digits, each divided off the remainder.
    pub(crate) fn div(self, other: Self) -> Self {
        let first = self.high / other.high;
        let remainder = self.sub(other.mul(Self::from_f64(first)));
        let second = remainder.high / other.high;
        let rest = remainder.sub(other.mul(Self::from_f64(second)));
        Self::renormalized(first, second).add(Self::from_f64(rest.high / other.high))
    }
}

//! Elementary functions over any [`JetField`] scalar, so the exact-marginal
//! event-history likelihood is written once and evaluated as a plain `f64`,
//! as a one-direction dual ([`OneSeed`]) for `D_θ H[u]`, or as a two-direction
//! dual ([`TwoSeed`]) for `D²_θ H[u, v]`.
//!
//! Every function composes through [`JetField::compose_unary`] with the exact
//! derivative stack of the outer real function, so no derivative channel is
//! ever approximated.

use gam_math::nested_dual::JetField;

/// A jet that states the highest total order of the derivatives it carries. A jet
/// minus its own value is nilpotent of that degree, so a polynomial through real
/// nodes needs no more Taylor terms than that at a jet point.
pub(crate) trait Jet: JetField {
    const ORDER: usize;

    /// `self += factor · other` in the channels of total order at most `order`: all
    /// that is left of a term which a nilpotent factor of degree `ORDER − order` goes
    /// on to multiply. This one serves a jet of order zero.
    #[inline]
    fn accumulate(&mut self, other: &Self, factor: f64, order: usize) {
        assert!(order <= Self::ORDER, "a jet of order {} has none above it", Self::ORDER);
        *self = self.add(&other.scale(factor));
    }
}

impl Jet for f64 {
    const ORDER: usize = 0;
}

/// `W` independent tangent directions over another jet, every channel itself
/// an `S`. One level carries a block of first derivatives: over `f64`, the exact
/// gradient of the computed value, which a trust-region Newton with a value-based
/// acceptance test needs near an optimum. Two levels,
/// `Rows<Rows<S, W>, W>`, carry the `W × W` block of the reference law's second
/// derivatives between two blocks of coefficients, each entry still carrying
/// the directions `S` was seeded with, which supplies the third and fourth
/// derivatives LAML reads. Every channel differentiates the *computed* filter,
/// including reference-law evolution and adaptive grid placement.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rows<S, const W: usize> {
    pub base: S,
    pub rows: [S; W],
}

/// A dual along one direction.
pub(crate) type OneSeed = Rows<f64, 1>;
/// A dual along two directions, with their mixed derivative.
pub(crate) type TwoSeed = Rows<OneSeed, 1>;

impl<S: JetField, const W: usize> Rows<S, W> {
    /// `base` with derivative `tangents[k]` along direction `k`.
    pub fn seed(base: S, tangents: [f64; W]) -> Self {
        let rows = std::array::from_fn(|k| base.constant_like(tangents[k]));
        Self { base, rows }
    }
}

impl<S: Jet, const W: usize> Jet for Rows<S, W> {
    const ORDER: usize = S::ORDER + 1;

    #[inline]
    fn accumulate(&mut self, other: &Self, factor: f64, order: usize) {
        self.base.accumulate(&other.base, factor, order.min(S::ORDER));
        if order > 0 {
            for (row, term) in self.rows.iter_mut().zip(&other.rows) {
                row.accumulate(term, factor, (order - 1).min(S::ORDER));
            }
        }
    }
}

impl<S: JetField, const W: usize> JetField for Rows<S, W> {
    #[inline]
    fn value(&self) -> f64 { self.base.value() }
    #[inline]
    fn add(&self, other: &Self) -> Self {
        Self { base: self.base.add(&other.base),
            rows: std::array::from_fn(|k| self.rows[k].add(&other.rows[k])) }
    }
    #[inline]
    fn sub(&self, other: &Self) -> Self {
        Self { base: self.base.sub(&other.base),
            rows: std::array::from_fn(|k| self.rows[k].sub(&other.rows[k])) }
    }
    #[inline]
    fn neg(&self) -> Self {
        Self { base: self.base.neg(), rows: std::array::from_fn(|k| self.rows[k].neg()) }
    }
    #[inline]
    fn scale(&self, factor: f64) -> Self {
        Self { base: self.base.scale(factor),
            rows: std::array::from_fn(|k| self.rows[k].scale(factor)) }
    }
    #[inline]
    fn mul(&self, other: &Self) -> Self {
        Self { base: self.base.mul(&other.base),
            rows: std::array::from_fn(|k|
                self.rows[k].mul(&other.base).add(&self.base.mul(&other.rows[k]))) }
    }
    #[inline]
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        let first = self.base.compose_unary([d[1], d[2], d[3], d[4], 0.0]);
        Self { base: self.base.compose_unary(d),
            rows: std::array::from_fn(|k| first.mul(&self.rows[k])) }
    }
    #[inline]
    fn constant_like(&self, value: f64) -> Self {
        Self { base: self.base.constant_like(value),
            rows: std::array::from_fn(|_| self.base.constant_like(0.0)) }
    }
    #[inline]
    fn with_value(&self, value: f64) -> Self {
        Self { base: self.base.with_value(value), rows: self.rows.clone() }
    }
}

/// The coefficient directions one forward jet sweep carries: the channel count
/// of `Rows<f64, W>` in the gradient sweeps and of each level of
/// `Rows<Rows<S, W>, W>` in the reference law's second derivatives. It sets how
/// many evaluations a derivative takes and how many channels each jet holds,
/// never a derivative's value: every channel is formed from the same operands
/// in the same order at any width, so any width gives the same entries bit for
/// bit.
pub(crate) const TANGENT_WIDTH: usize = 8;

/// `exp(x)`.
#[inline]
pub(crate) fn exp<S: JetField>(x: &S) -> S {
    let e = x.value().exp();
    x.compose_unary([e, e, e, e, e])
}

/// `ln(x)` for `x > 0`.
#[inline]
pub(crate) fn ln<S: JetField>(x: &S) -> S {
    let u = x.value();
    let i = 1.0 / u;
    let i2 = i * i;
    x.compose_unary([u.ln(), i, -i2, 2.0 * i2 * i, -6.0 * i2 * i2])
}

/// `sqrt(x)` for `x > 0`.
#[inline]
pub(crate) fn sqrt<S: JetField>(x: &S) -> S {
    let u = x.value();
    let s = u.sqrt();
    let i = 1.0 / u;
    let i2 = i * i;
    x.compose_unary([
        s,
        0.5 * s * i,
        -0.25 * s * i2,
        0.375 * s * i2 * i,
        -0.9375 * s * i2 * i2,
    ])
}

/// `1 / x` for `x != 0`.
#[inline]
pub(crate) fn recip<S: JetField>(x: &S) -> S {
    let i = 1.0 / x.value();
    let i2 = i * i;
    x.compose_unary([i, -i2, 2.0 * i2 * i, -6.0 * i2 * i2, 24.0 * i2 * i2 * i])
}

/// `a / b`.
#[inline]
pub(crate) fn div<S: JetField>(a: &S, b: &S) -> S {
    a.mul(&recip(b))
}

/// `x + c` for a real constant `c`.
#[inline]
pub(crate) fn add_real<S: JetField>(x: &S, c: f64) -> S {
    x.add(&x.constant_like(c))
}

/// `x * x`.
#[inline]
pub(crate) fn square<S: JetField>(x: &S) -> S {
    x.mul(x)
}

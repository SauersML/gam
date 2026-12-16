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
/// `Rows<Rows<S, W>, W>`, carry the `W × W` block of second derivatives between
/// two blocks of coefficients, each entry still carrying the directions `S` was
/// seeded with, which supplies the third and fourth derivatives LAML reads.
/// Every channel differentiates the *computed* filter, including reference-law
/// evolution and adaptive grid placement.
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

/// A jet with its derivatives along `W` directions and the sum of its second
/// derivatives along them, which is all that `Σ_c f_cᵀ ∇²ℓ f_c` needs. A product
/// takes `3W + 3` products of `S`, where one `Rows<Rows<S, 1>, 1>` per direction
/// takes `9W`.
#[derive(Clone, Debug)]
pub(crate) struct Trace<S, const W: usize> {
    pub base: S,
    pub rows: [S; W],
    pub second: S,
}

impl<S: JetField, const W: usize> Trace<S, W> {
    /// `base` with derivative `tangents[k]` along direction `k`.
    pub fn seed(base: S, tangents: [f64; W]) -> Self {
        let rows = std::array::from_fn(|k| base.constant_like(tangents[k]));
        let second = base.constant_like(0.0);
        Self { base, rows, second }
    }

    fn contracted(&self, other: &Self) -> S {
        self.rows.iter().zip(&other.rows).fold(self.base.constant_like(0.0), |sum, (a, b)| sum.add(&a.mul(b)))
    }
}

impl<S: Jet, const W: usize> Jet for Trace<S, W> {
    const ORDER: usize = S::ORDER + 2;

    #[inline]
    fn accumulate(&mut self, other: &Self, factor: f64, order: usize) {
        self.base.accumulate(&other.base, factor, order.min(S::ORDER));
        if order > 0 {
            for (row, term) in self.rows.iter_mut().zip(&other.rows) {
                row.accumulate(term, factor, (order - 1).min(S::ORDER));
            }
        }
        if order > 1 {
            self.second.accumulate(&other.second, factor, order - 2);
        }
    }
}

impl<S: JetField, const W: usize> JetField for Trace<S, W> {
    fn value(&self) -> f64 { self.base.value() }
    fn add(&self, other: &Self) -> Self {
        Self { base: self.base.add(&other.base),
            rows: std::array::from_fn(|k| self.rows[k].add(&other.rows[k])),
            second: self.second.add(&other.second) }
    }
    fn sub(&self, other: &Self) -> Self {
        Self { base: self.base.sub(&other.base),
            rows: std::array::from_fn(|k| self.rows[k].sub(&other.rows[k])),
            second: self.second.sub(&other.second) }
    }
    fn neg(&self) -> Self {
        Self { base: self.base.neg(), rows: std::array::from_fn(|k| self.rows[k].neg()), second: self.second.neg() }
    }
    fn scale(&self, factor: f64) -> Self {
        Self { base: self.base.scale(factor),
            rows: std::array::from_fn(|k| self.rows[k].scale(factor)),
            second: self.second.scale(factor) }
    }
    fn mul(&self, other: &Self) -> Self {
        Self { base: self.base.mul(&other.base),
            rows: std::array::from_fn(|k|
                self.rows[k].mul(&other.base).add(&self.base.mul(&other.rows[k]))),
            second: self.second.mul(&other.base).add(&self.base.mul(&other.second))
                .add(&self.contracted(other).scale(2.0)) }
    }
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        let first = self.base.compose_unary([d[1], d[2], d[3], d[4], 0.0]);
        let curved = self.base.compose_unary([d[2], d[3], d[4], 0.0, 0.0]);
        Self { base: self.base.compose_unary(d),
            rows: std::array::from_fn(|k| first.mul(&self.rows[k])),
            second: first.mul(&self.second).add(&curved.mul(&self.contracted(self))) }
    }
    fn constant_like(&self, value: f64) -> Self {
        Self::seed(self.base.constant_like(value), [0.0; W])
    }
    fn with_value(&self, value: f64) -> Self {
        Self { base: self.base.with_value(value), rows: self.rows.clone(), second: self.second.clone() }
    }
}

/// The directions one evaluation of a correction trace carries. More share one
/// base evaluation, fewer waste less where the last group is not full.
pub(crate) const TRACE_WIDTH: usize = 4;

/// The coefficient directions one forward jet sweep carries: the channel count
/// of `Rows<f64, W>` in the gradient sweeps and of each level of
/// `Rows<Rows<S, W>, W>` in the Hessian block sweeps. It sets how many path
/// evaluations a derivative takes and how many channels each jet scalar holds,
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

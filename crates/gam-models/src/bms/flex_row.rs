//! One FLEX row: its negative log-likelihood and every derivative the fit reads,
//! from one lowering (gam#3290, gam#4564).
//!
//! In the row's primaries `x = (q, b, β_h, β_w)` the probit index at a score `z`
//! is
//!
//! ```text
//!     η(z; a, x) = s·(u + b·h(z) + w(u)),   u = a + b·z,
//!     h = Σ_k β_h,k·H_k,   w = Σ_k β_w,k·W_k,
//! ```
//!
//! the intercept `a(x)` solves `E[Φ(η(Z))]/N = Φ(q)/N` over the row's latent law
//! in its calibration unit `N`, and the row's objective is `ℓ(η(z_obs))`.
//!
//! # Where the width goes
//!
//! On one span every column of a deviation is one polynomial of [`TERMS`] terms in the
//! span's local coordinate, so the law reaches the score columns only through the
//! powers of `t = z − left`, and the link columns only through those of
//! `σ = u − left`. On a cell, which is one score span and one
//! link span, the calibration's derivatives read the law only through
//! `E[φ(η)·σ^n·t^m]` and `E[η·φ(η)·σ^n·t^m]`: tables whose size does not depend on
//! the deviations' widths. Each span's column table carries them to the columns
//! once per span, and the width enters only there and in the row's `r × r`
//! finalizer.
//!
//! # One kind of law
//!
//! A law is a list of weighted nodes. A finite law brings its own. The standard
//! normal's are the Gauss–Legendre nodes of its cells, as many on each as its integrand
//! needs to be exact to rounding ([`FlexIndex::for_each_piece`]).
//! A cell sums its nodes once, at the row's root, into the moments `E[φ(η)·t^k]/N`;
//! its index is a polynomial in `t`, so every table above, at every order of
//! differentiation, is algebra on those moments ([`FlexRow::cell_law`]).
//!
//! # One lowering, every order
//!
//! [`FlexRow::derivatives`] is the gradient and Hessian over a scalar `S`. At
//! `f64` it is the row's order two. At a truncated scalar seeded along directions
//! `d` of the primaries it is exact forward differentiation of that same Hessian:
//! [`OneSeed`] carries `∂³ℓ[d, ·, ·]` and [`TwoSeed`] carries `∂⁴ℓ[d, d′, ·, ·]`,
//! several directions at once. [`Traced`] carries `Σ_d ∂⁴ℓ[d, d, ·, ·]` alone, at
//! half the work. The third derivative traced against a Gram matrix is
//! [`FlexRow::third_trace`].

use super::exact_eval_cache::BernoulliMarginalSlopeExactEvalCache;
use super::family::BernoulliMarginalSlopeFamily;
use super::flex_index::{CalibrationLaw, Deviations, FlexIndex, Piece};
use super::hessian_paths::{
    BernoulliMarginalSlopeFlexRowScratch, BernoulliMarginalSlopeRowExactContext,
};
use super::DeviationRuntime;
use crate::latent_anchor::CalibrationUnit;
use gam_problem::ParameterBlockState;
use ndarray::{Array1, Array2};
use std::ops::{Add, AddAssign, Mul, Neg, Range, Sub};

/// Directions a seeded scalar carries at once.
const LANES: usize = 4;

/// The coefficients of a deviation on a span: its degree, a cubic's, and one.
pub(super) const TERMS: usize = 4;
/// The powers of `σ` and `t` together that a second derivative of the calibration reads.
const CURVED: usize = 2 * TERMS - 1;
/// The degree of `η²` on a cell.
const SQUARE_DEGREE: usize = 2 * (TERMS - 1);

/// The degree of the moments a row needs for its gradient, its Hessian, and its Hessian
/// along one and two directions: every seed order multiplies the integrand by `η` times
/// the index's move, which has the degree of `η²`.
pub(super) const GRADIENT_DEGREE: usize = TERMS - 1;
pub(super) const HESSIAN_DEGREE: usize = GRADIENT_DEGREE + SQUARE_DEGREE;
pub(super) const THIRD_DEGREE: usize = HESSIAN_DEGREE + SQUARE_DEGREE;
pub(super) const FOURTH_DEGREE: usize = THIRD_DEGREE + SQUARE_DEGREE;
/// Room for all of them, in whole lanes.
const MOMENTS: usize = (FOURTH_DEGREE + 1).next_multiple_of(LANES);

/// A scalar of the row lowering: `f64`, or `f64` with nilpotent seed parts.
trait RowScalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
    + AddAssign
{
    /// The highest product of seeds that is not zero.
    const ORDER: usize;
    fn constant(value: f64) -> Self;
    fn value(self) -> f64;
    /// `f(self)` from `(f, f′, f″)` at the scalar's value.
    fn compose(self, stack: [f64; 3]) -> Self;
    /// The seed parts alone.
    fn seeds(self) -> Self;
}

impl RowScalar for f64 {
    const ORDER: usize = 0;
    #[inline(always)]
    fn constant(value: f64) -> Self {
        value
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self
    }
    #[inline(always)]
    fn compose(self, stack: [f64; 3]) -> Self {
        stack[0]
    }
    #[inline(always)]
    fn seeds(self) -> Self {
        0.0
    }
}

/// `v + Σ_l ε_l·d[l]` with `ε_l·ε_m = 0`: `L` first derivatives.
#[derive(Clone, Copy)]
struct OneSeed<const L: usize> {
    v: f64,
    d: [f64; L],
}

/// `v + ε·s[l] + δ·t[l] + εδ·st[l]` in each lane, `ε² = δ² = 0`: `L` mixed
/// second derivatives.
#[derive(Clone, Copy)]
struct TwoSeed<const L: usize> {
    v: f64,
    s: [f64; L],
    t: [f64; L],
    st: [f64; L],
}

/// `v + Σ_l ε_l·d[l]` with the sum `trace` of its second derivatives along the `L` directions. A
/// product's trace reads only its factors' traces and first derivatives, so no direction's own
/// second derivative is kept.
#[derive(Clone, Copy)]
struct Traced<const L: usize> {
    v: f64,
    d: [f64; L],
    trace: [f64; 1],
}

#[inline(always)]
fn lanes<const L: usize>(f: impl Fn(usize) -> f64) -> [f64; L] {
    std::array::from_fn(f)
}

/// What a seeded scalar does in every part alike, its value and each array of lanes. Its product and
/// its composition are its own.
macro_rules! linear_in_parts {
    ($scalar:ident { $($part:ident),+ }) => {
        impl<const L: usize> Add for $scalar<L> {
            type Output = Self;
            #[inline(always)]
            fn add(self, o: Self) -> Self {
                Self { v: self.v + o.v, $($part: lanes(|l| self.$part[l] + o.$part[l])),+ }
            }
        }

        impl<const L: usize> Sub for $scalar<L> {
            type Output = Self;
            #[inline(always)]
            fn sub(self, o: Self) -> Self {
                Self { v: self.v - o.v, $($part: lanes(|l| self.$part[l] - o.$part[l])),+ }
            }
        }

        impl<const L: usize> Mul<f64> for $scalar<L> {
            type Output = Self;
            #[inline(always)]
            fn mul(self, c: f64) -> Self {
                Self { v: self.v * c, $($part: lanes(|l| self.$part[l] * c)),+ }
            }
        }

        impl<const L: usize> Neg for $scalar<L> {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                self * -1.0_f64
            }
        }

        impl<const L: usize> AddAssign for $scalar<L> {
            #[inline(always)]
            fn add_assign(&mut self, o: Self) {
                *self = *self + o;
            }
        }
    };
}

linear_in_parts!(OneSeed { d });
linear_in_parts!(TwoSeed { s, t, st });
linear_in_parts!(Traced { d, trace });

impl<const L: usize> Mul for OneSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: lanes(|l| self.v * o.d[l] + self.d[l] * o.v),
        }
    }
}

impl<const L: usize> RowScalar for OneSeed<L> {
    const ORDER: usize = 1;
    #[inline(always)]
    fn constant(value: f64) -> Self {
        Self {
            v: value,
            d: [0.0; L],
        }
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self.v
    }
    #[inline(always)]
    fn compose(self, stack: [f64; 3]) -> Self {
        Self {
            v: stack[0],
            d: lanes(|l| stack[1] * self.d[l]),
        }
    }
    #[inline(always)]
    fn seeds(self) -> Self {
        Self { v: 0.0, d: self.d }
    }
}

impl<const L: usize> Mul for TwoSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            s: lanes(|l| self.v * o.s[l] + self.s[l] * o.v),
            t: lanes(|l| self.v * o.t[l] + self.t[l] * o.v),
            st: lanes(|l| {
                self.v * o.st[l] + self.s[l] * o.t[l] + self.t[l] * o.s[l] + self.st[l] * o.v
            }),
        }
    }
}

impl<const L: usize> RowScalar for TwoSeed<L> {
    const ORDER: usize = 2;
    #[inline(always)]
    fn constant(value: f64) -> Self {
        Self {
            v: value,
            s: [0.0; L],
            t: [0.0; L],
            st: [0.0; L],
        }
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self.v
    }
    #[inline(always)]
    fn compose(self, stack: [f64; 3]) -> Self {
        Self {
            v: stack[0],
            s: lanes(|l| stack[1] * self.s[l]),
            t: lanes(|l| stack[1] * self.t[l]),
            st: lanes(|l| stack[1] * self.st[l] + stack[2] * self.s[l] * self.t[l]),
        }
    }
    #[inline(always)]
    fn seeds(self) -> Self {
        Self { v: 0.0, ..self }
    }
}

/// `Σ_l left[l]·right[l]`.
#[inline(always)]
fn dot_lanes<const L: usize>(left: &[f64; L], right: &[f64; L]) -> f64 {
    (0..L).map(|l| left[l] * right[l]).sum()
}

impl<const L: usize> Mul for Traced<L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        let across = 2.0 * dot_lanes(&self.d, &o.d);
        Self {
            v: self.v * o.v,
            d: lanes(|l| self.v * o.d[l] + self.d[l] * o.v),
            trace: [self.v * o.trace[0] + across + self.trace[0] * o.v],
        }
    }
}

impl<const L: usize> RowScalar for Traced<L> {
    const ORDER: usize = 2;
    #[inline(always)]
    fn constant(value: f64) -> Self {
        Self {
            v: value,
            d: [0.0; L],
            trace: [0.0],
        }
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self.v
    }
    #[inline(always)]
    fn compose(self, stack: [f64; 3]) -> Self {
        Self {
            v: stack[0],
            d: lanes(|l| stack[1] * self.d[l]),
            trace: [stack[1] * self.trace[0] + stack[2] * dot_lanes(&self.d, &self.d)],
        }
    }
    #[inline(always)]
    fn seeds(self) -> Self {
        Self { v: 0.0, ..self }
    }
}

/// One span of a deviation basis: column `k` is `Σ_m columns[m][k]·x^m` over
/// `m < terms` in the local coordinate `x = value − left`. Past the support every
/// column is the constant it saturated at, one term. An absent deviation is one
/// constant span with no columns.
#[derive(Clone, Copy)]
struct Span<'a> {
    left: f64,
    /// The values strictly inside belong to this span.
    inside: [f64; 2],
    columns: [&'a [f64]; TERMS],
    terms: usize,
}

impl<'a> Span<'a> {
    fn at(runtime: Option<&'a DeviationRuntime>, value: f64) -> Result<Self, String> {
        let mut columns: [&[f64]; TERMS] = [&[]; TERMS];
        let Some(runtime) = runtime else {
            return Ok(Self {
                left: 0.0,
                inside: [f64::NEG_INFINITY, f64::INFINITY],
                columns,
                terms: 1,
            });
        };
        let rows = runtime.rows_at::<TERMS>(value)?;
        let mut terms = 0;
        for (column, row) in columns.iter_mut().zip(rows.powers.into_iter().flatten()) {
            *column = row
                .to_slice()
                .ok_or_else(|| "deviation span tables are not contiguous".to_string())?;
            terms += 1;
        }
        let (first, last) = runtime.support_interval()?;
        let inside = if value < first {
            [f64::NEG_INFINITY, first]
        } else if value > last {
            [last, f64::INFINITY]
        } else {
            [rows.left, rows.right]
        };
        Ok(Self { left: rows.left, inside, columns, terms })
    }

    /// Room for every span a monotone walk over `runtime` can enter.
    fn room(runtime: Option<&DeviationRuntime>) -> usize {
        runtime.map_or(1, |runtime| runtime.breakpoints().len() + 1)
    }

    /// The index in `spans` of the one holding `value`. The values are visited in
    /// order, so it is the last one or a new one.
    fn enter(
        spans: &mut Vec<Self>,
        runtime: Option<&'a DeviationRuntime>,
        value: f64,
    ) -> Result<usize, String> {
        let holds = |span: &Self| span.inside[0] < value && value < span.inside[1];
        if !spans.last().is_some_and(holds) {
            let next = Self::at(runtime, value)?;
            if !spans.last().is_some_and(|last| last.inside == next.inside) {
                spans.push(next);
            }
        }
        Ok(spans.len() - 1)
    }

    fn powers(&self) -> Range<usize> {
        0..self.terms
    }

    /// The coefficients of `Σ_k β_k·column_k`.
    fn combine<S: RowScalar>(&self, beta: &[S]) -> [S; TERMS] {
        let mut out = [S::constant(0.0); TERMS];
        for m in self.powers() {
            for (&beta, &column) in beta.iter().zip(self.columns[m]) {
                out[m] += beta * column;
            }
        }
        out
    }

    /// `out_k += Σ_m column_k,m·sums_m`.
    #[inline]
    fn lift<S: RowScalar>(&self, sums: &[S; TERMS], out: &mut [S]) {
        for m in self.powers() {
            for (out, &column) in out.iter_mut().zip(self.columns[m]) {
                *out += sums[m] * column;
            }
        }
    }

    /// The columns' weights against a local power vector: `out_m = Σ_k
    /// column_k,m·row_k`, the transpose of [`Self::lift`].
    fn restrict(&self, row: &[f64]) -> [f64; TERMS] {
        let mut out = [0.0; TERMS];
        for m in self.powers() {
            out[m] = self.columns[m].iter().zip(row).map(|(c, r)| c * r).sum();
        }
        out
    }
}

/// A node of the row's latent law, at the row's root.
#[derive(Clone, Copy)]
struct Node {
    z: f64,
    /// `z − left` in the node's cell.
    t: f64,
    eta: f64,
    /// `ω·φ(η)/N`.
    density: f64,
}

/// A stretch of the law on one score span and one link span, with both deviations'
/// polynomials there.
struct Cell {
    score: usize,
    link: usize,
    /// The score at `t = 0`: the left end of the score span, and `centre` where the span is one
    /// constant.
    left: f64,
    /// A node in the middle of the cell's. About a point far from them, the powers through the
    /// row's degree are large and cancel in those of `σ`.
    centre: f64,
    h: [f64; TERMS],
    w: [f64; TERMS],
    nodes: Range<usize>,
    /// `E[φ(η)·(z − centre)^k]/N` over the stretch, `k` through the row's degree.
    moments: [f64; MOMENTS],
}

/// A score at which `u` meets a link knot under the standard normal. The link
/// deviation's third derivative jumps there, so its fourth is a point mass, which only
/// the calibration's fourth derivatives see: `mass·∂u ⊗ ∂u ⊗ ∂u ⊗ ∂u`.
struct Kink {
    z: f64,
    mass: f64,
}

/// A functional applied to the powers `σ^n·t^m` of a cell's local coordinates,
/// `[n][m]` over `n + m < D`.
type Powers<S, const D: usize> = [[S; D]; D];

/// What the calibration's derivatives read of the law on one cell.
struct CellLaw<S> {
    /// `s·E[φ(η)·σ^n·t^m]`.
    first: Powers<S, TERMS>,
    /// `s²·E[η·φ(η)·σ^n·t^m]`.
    second: Powers<S, CURVED>,
}

/// A cell's deviations over the scalar: `h(z) = Σ_m h_m·t^m` with
/// `t = z − left`, and `w(u) = Σ_n w_n·σ^n` with
/// `σ = u − link_left = offset + b·t`.
struct CellPoint<S> {
    h: [S; TERMS],
    w: [S; TERMS],
    link_left: f64,
    offset: S,
    b: S,
}

impl<S: RowScalar> CellPoint<S> {
    /// The index `η` as a polynomial in `t`.
    fn index(&self, scale: f64) -> [S; TERMS] {
        let mut index = through_affine(&self.w, self.offset, self.b);
        for (index, &warp) in index.iter_mut().zip(&self.h) {
            *index += warp * self.b;
        }
        index[0] += self.offset + S::constant(self.link_left);
        index[1] += self.b;
        index.map(|coefficient| coefficient * scale)
    }
}

/// The primaries and what the lowering reads beside them, over a scalar.
struct RowPoint<S> {
    q: S,
    b: S,
    beta_h: Vec<S>,
    beta_w: Vec<S>,
    a: S,
    z: S,
}

/// `∂` of the calibration `F(a, x) = E[Φ(η)]/N − Φ(q)/N`. `xx` holds the upper
/// triangle row-major at width `r`.
struct CalibrationJet<S> {
    a: S,
    x: Vec<S>,
    aa: S,
    ax: Vec<S>,
    xx: Vec<S>,
}

/// `∂` of the observed index `η(z_obs; a, x)`. Its only nonzero second
/// derivatives in `x` are the slope's, `bx`.
struct ObservedJet<S> {
    eta: S,
    a: S,
    x: Vec<S>,
    aa: S,
    ax: Vec<S>,
    bx: Vec<S>,
}

impl<S: RowScalar> CalibrationJet<S> {
    /// `1/F_a`.
    fn inverse_a(&self) -> S {
        let a = self.a.value();
        self.a.compose([1.0 / a, -1.0 / (a * a), 2.0 / (a * a * a)])
    }
}

/// The gradient and Hessian (upper triangle, row-major at width `r`) of the
/// row's objective, with the intercept's own gradient.
pub(super) struct RowDerivatives<S> {
    pub(super) gradient: Vec<S>,
    pub(super) hessian: Vec<S>,
    pub(super) intercept_gradient: Vec<S>,
}

/// The law on one span, in its local powers. `first` weighs by the
/// density; the others are the second-order rows against `a`, against `b` and
/// against the span itself, whose entries depend on the powers' sum alone.
/// `deviation` is the deviation itself there.
struct SpanSums<S> {
    deviation: [S; TERMS],
    first: [S; TERMS],
    with_a: [S; TERMS],
    with_b: [S; TERMS],
    own: [S; CURVED],
}

impl<S: RowScalar> SpanSums<S> {
    fn over(spans: &[Span<'_>], beta: &[S]) -> Vec<Self> {
        let zero = S::constant(0.0);
        spans
            .iter()
            .map(|span| Self {
                deviation: span.combine(beta),
                first: [zero; TERMS],
                with_a: [zero; TERMS],
                with_b: [zero; TERMS],
                own: [zero; CURVED],
            })
            .collect()
    }
}

/// `x^m`.
#[inline(always)]
fn powers<S: RowScalar>(x: S) -> [S; TERMS] {
    let mut out = [S::constant(1.0); TERMS];
    for m in 1..TERMS {
        out[m] = out[m - 1] * x;
    }
    out
}

/// `x^m` and its first three derivatives, `[order][m]`.
#[inline(always)]
fn power_derivatives(x: f64) -> [[f64; TERMS]; 4] {
    let mut out = [powers(x), [0.0; TERMS], [0.0; TERMS], [0.0; TERMS]];
    for order in 1..4 {
        for m in order..TERMS {
            out[order][m] = m as f64 * out[order - 1][m - 1];
        }
    }
    out
}

/// `Σ_m left_m·right_m`.
#[inline(always)]
fn dot_terms<S: RowScalar>(left: &[S; TERMS], right: &[S; TERMS]) -> S {
    let mut sum = left[0] * right[0];
    for m in 1..TERMS {
        sum += left[m] * right[m];
    }
    sum
}

/// `Σ_k c_k·x^k`.
#[inline(always)]
fn horner<S: RowScalar>(c: &[S; TERMS], x: S) -> S {
    let mut sum = c[TERMS - 1];
    for &next in c[..TERMS - 1].iter().rev() {
        sum = sum * x + next;
    }
    sum
}

/// The coefficients of `d/dx Σ_k c_k·x^k`.
#[inline(always)]
fn slope_terms<S: RowScalar>(c: &[S; TERMS]) -> [S; TERMS - 1] {
    std::array::from_fn(|k| c[k + 1] * (k + 1) as f64)
}

/// `Σ_k c_k·row(k)` over the terms of a slope.
#[inline(always)]
fn along_slope<S: RowScalar>(c: &[S; TERMS - 1], row: impl Fn(usize) -> S) -> S {
    let mut sum = c[0] * row(0);
    for (k, &c) in c.iter().enumerate().skip(1) {
        sum += c * row(k);
    }
    sum
}

/// The coefficients in `x` of `Σ_k c_k·(offset + slope·x)^k`.
#[inline]
fn through_affine<S: RowScalar>(c: &[S; TERMS], offset: S, slope: S) -> [S; TERMS] {
    let mut out = [S::constant(0.0); TERMS];
    out[0] = c[TERMS - 1];
    for &next in c[..TERMS - 1].iter().rev() {
        for k in (1..TERMS).rev() {
            out[k] = out[k] * offset + out[k - 1] * slope;
        }
        out[0] = out[0] * offset + next;
    }
    out
}

/// The coefficients in `x` of the polynomial `c` at `x + shift`.
#[inline]
fn about<S: RowScalar>(mut c: [S; TERMS], shift: f64) -> [S; TERMS] {
    for done in 0..TERMS - 1 {
        for k in (done..TERMS - 1).rev() {
            let above = c[k + 1] * shift;
            c[k] += above;
        }
    }
    c
}

/// A functional's values on `(x + shift)^k` from those on `x^k`, `k < D`.
#[inline]
fn moved_powers<S: RowScalar, const D: usize>(mut moments: [S; D], shift: f64) -> [S; D] {
    for done in 1..D {
        for k in (done..D).rev() {
            let below = moments[k - 1] * shift;
            moments[k] += below;
        }
    }
    moments
}

/// A functional's values on `σ^n·t^m` from those on `t^k`, `k < D`, for
/// `σ = offset + b·t`.
fn local_powers<S: RowScalar, const D: usize>(moments: [S; D], offset: S, b: S) -> Powers<S, D> {
    let mut out = [[S::constant(0.0); D]; D];
    out[0] = moments;
    for n in 1..D {
        for m in 0..D - n {
            out[n][m] = out[n - 1][m] * offset + out[n - 1][m + 1] * b;
        }
    }
    out
}

pub(super) struct FlexRow<'a> {
    r: usize,
    q: f64,
    b: f64,
    beta_h: &'a [f64],
    beta_w: &'a [f64],
    /// The score that `z`, the nodes and the cells are measured from once the row is built: the
    /// law's mean under `φ(η)`. The model is the same about any score. In a tail the law's mass is
    /// far from zero, and a derivative in `b` about zero is a difference of large powers.
    origin: f64,
    /// `u` at `origin`.
    a: f64,
    scale: f64,
    z: f64,
    /// `Φ(q)/N` and its `q`-derivatives.
    marginal: [f64; 5],
    /// `ℓ` and its derivatives in the observed index.
    loss: [f64; 5],
    score_spans: Vec<Span<'a>>,
    link_spans: Vec<Span<'a>>,
    cells: Vec<Cell>,
    nodes: Vec<Node>,
    kinks: Vec<Kink>,
    /// The degree through which the cells hold their moments.
    degree: usize,
    observed_spans: [Span<'a>; 2],
}

/// The data a [`FlexRow`] is built from.
pub(super) struct FlexRowInput<'a> {
    pub(super) index: FlexIndex<'a, TERMS>,
    pub(super) law: CalibrationLaw<'a>,
    /// The degree of the moments the row is read through: [`GRADIENT_DEGREE`] and its
    /// kin.
    pub(super) degree: usize,
    /// The marginal index.
    pub(super) q: f64,
    /// The calibration's root.
    pub(super) a: f64,
    pub(super) z: f64,
    pub(super) y: f64,
    pub(super) weight: f64,
}

impl<'a> FlexRow<'a> {
    pub(super) fn new(input: FlexRowInput<'a>) -> Result<Self, String> {
        let FlexRowInput { index, law, degree, q, a, z, y, weight } = input;
        let curves = [index.warp, index.link];
        let [beta_h, beta_w] = curves.map(|curve| curve.map_or(&[][..], |curve| curve.beta));
        let deviations = curves.map(|curve| curve.map(|curve| curve.runtime));
        let [score_warp, link_dev] = deviations;
        let b = index.slope;
        let atoms = match law {
            CalibrationLaw::Finite(grid) => grid.len(),
            CalibrationLaw::Gaussian { .. } => 0,
        };
        let unit = CalibrationUnit::new(q);
        let mut row = Self {
            r: 2 + beta_h.len() + beta_w.len(),
            q,
            b,
            beta_h,
            beta_w,
            origin: 0.0,
            a,
            scale: index.scale,
            z,
            marginal: unit.marginal_stack(),
            loss: [0.0; 5],
            score_spans: Vec::with_capacity(Span::room(score_warp)),
            link_spans: Vec::with_capacity(Span::room(link_dev)),
            cells: Vec::with_capacity(Span::room(score_warp) + Span::room(link_dev)),
            nodes: Vec::with_capacity(atoms),
            kinks: Vec::new(),
            degree,
            observed_spans: [Span::at(score_warp, z)?, Span::at(link_dev, a + b * z)?],
        };
        // The nodes are chosen for the smaller tail of `E[Φ(η)]`, whose density is `φ(η)` too.
        let sign = if q >= 0.0 { -1.0 } else { 1.0 };
        let mut link_before = None;
        index.for_each_piece(law, a, sign, degree, |piece| {
            if let (Some(before), Some(z)) = (link_before.replace(piece.link), piece.edge) {
                let [third_before, third] =
                    [before, piece.link].map(|link| link.derivatives::<4>(a + b * z)[3]);
                if third != third_before {
                    let log_density = -0.5 * (z * z + std::f64::consts::TAU.ln());
                    let density = unit.weighted_density(log_density, index.at(a, z)[0]);
                    let mass = density * index.scale * (third - third_before) / b;
                    row.kinks.push(Kink { z, mass });
                }
            }
            let cell = row.enter(deviations, &piece)?;
            for &(z, log_weight) in piece.nodes {
                row.add_node(cell, &unit, z, log_weight);
            }
            Ok(())
        })?;
        let sign = 2.0 * y - 1.0;
        let [eta, ..] = index.at(a, z);
        let stack = super::gradient_paths::signed_probit_neglog_unary_stack(sign * eta, weight);
        row.loss = [
            stack[0],
            sign * stack[1],
            stack[2],
            sign * stack[3],
            stack[4],
        ];
        row.measure_from_the_mean();
        Ok(row)
    }

    /// Moves `origin` from zero to the law's mean under `φ(η)`, and `a` with it.
    fn measure_from_the_mean(&mut self) {
        let (mut mass, mut first) = (0.0, 0.0);
        for Cell { centre, moments, .. } in &self.cells {
            mass += moments[0];
            first += moments[0] * centre + moments[1];
        }
        let origin = first / mass;
        if !origin.is_finite() {
            return;
        }
        self.origin = origin;
        self.a += self.b * origin;
        self.z -= origin;
        self.observed_spans[0].left -= origin;
        for cell in &mut self.cells {
            cell.left -= origin;
            cell.centre -= origin;
        }
        for node in &mut self.nodes {
            node.z -= origin;
        }
        for kink in &mut self.kinks {
            kink.z -= origin;
        }
    }

    /// The index in `cells` of the one holding `piece`. The pieces are visited in the order of
    /// the score, so it is the last one or a new one.
    fn enter(
        &mut self,
        [score_warp, link_dev]: [Option<&'a DeviationRuntime>; 2],
        piece: &Piece<'_, TERMS>,
    ) -> Result<usize, String> {
        let z = piece.probe;
        let score = Span::enter(&mut self.score_spans, score_warp, z)?;
        let link = Span::enter(&mut self.link_spans, link_dev, self.a + self.b * z)?;
        if !self.cells.last().is_some_and(|cell| cell.score == score && cell.link == link) {
            let first = self.nodes.len();
            let centre = piece.nodes.get(piece.nodes.len() / 2).map_or(z, |&(node, _)| node);
            let span = &self.score_spans[score];
            let left = if span.terms > 1 { span.left } else { centre };
            self.cells.push(Cell {
                score,
                link,
                left,
                centre,
                h: piece.warp.coefficients,
                w: piece.link.coefficients,
                nodes: first..first,
                moments: [0.0; MOMENTS],
            });
        }
        Ok(self.cells.len() - 1)
    }

    /// `η` at the score `z`, on the polynomials of `cell`.
    #[inline]
    fn index(&self, cell: usize, z: f64) -> f64 {
        let cell = &self.cells[cell];
        let u = self.a + self.b * z;
        let warp = horner(&cell.h, z - cell.left);
        let link = horner(&cell.w, u - self.link_spans[cell.link].left);
        self.scale * (u + self.b * warp + link)
    }

    /// Adds a node of weight `exp(log_weight)` to the last cell, `cell`.
    fn add_node(&mut self, cell: usize, unit: &CalibrationUnit, z: f64, log_weight: f64) {
        let eta = self.index(cell, z);
        let density = unit.weighted_density(log_weight, eta);
        let cell = &mut self.cells[cell];
        let x = z - cell.centre;
        let square = x * x;
        let mut powers = [density, density * x, density * square, density * square * x];
        let step = square * square;
        let held = (self.degree + 1).next_multiple_of(LANES);
        for moments in cell.moments[..held].chunks_exact_mut(LANES) {
            for (moment, power) in moments.iter_mut().zip(&mut powers) {
                *moment += *power;
                *power *= step;
            }
        }
        cell.nodes.end += 1;
        self.nodes.push(Node { z, t: z - cell.left, eta, density });
    }

    /// `cell` with the deviations' polynomials `h` and `w`, at the intercept `a` and the
    /// slope `b`.
    fn cell_point<S: RowScalar>(
        &self,
        cell: usize,
        h: [S; TERMS],
        w: [S; TERMS],
        a: S,
        b: S,
    ) -> CellPoint<S> {
        let Cell { left, link, .. } = self.cells[cell];
        let link_left = self.link_spans[link].left;
        let offset = a + b * left - S::constant(link_left);
        CellPoint { h, w, link_left, offset, b }
    }

    pub(super) fn neglog(&self) -> f64 {
        self.loss[0]
    }

    fn h(&self) -> Range<usize> {
        2..2 + self.beta_h.len()
    }

    fn w(&self) -> Range<usize> {
        2 + self.beta_h.len()..self.r
    }

    fn at_root(&self) -> RowPoint<f64> {
        self.shifted(&|_| 0.0, self.z)
    }

    /// The row's primaries plus `seed(axis)`, at the row's own intercept.
    fn shifted<S: RowScalar>(&self, seed: &impl Fn(usize) -> S, z: S) -> RowPoint<S> {
        let shifted = |axis: usize, value: f64| S::constant(value) + seed(axis);
        RowPoint {
            q: shifted(0, self.q),
            b: shifted(1, self.b),
            beta_h: self
                .h()
                .zip(self.beta_h)
                .map(|(axis, &beta)| shifted(axis, beta))
                .collect(),
            beta_w: self
                .w()
                .zip(self.beta_w)
                .map(|(axis, &beta)| shifted(axis, beta))
                .collect(),
            a: S::constant(self.a),
            z,
        }
    }

    /// The row's primaries plus `seed(axis)`, with the intercept carried along the
    /// calibration: `a(x + δ) = a + ½·(a_x(x) + a_x(x + δ))·δ` through second order
    /// in `δ`.
    fn point<S: RowScalar>(&self, seed: impl Fn(usize) -> S, z: S) -> RowPoint<S> {
        let mut point = self.shifted(&seed, z);
        let at_root = self.intercept_gradient(&self.calibration(&self.at_root(), false));
        let mut step = S::constant(0.0);
        for (axis, &a) in at_root.iter().enumerate() {
            step += seed(axis) * a;
        }
        point.a += step;
        if S::ORDER > 1 {
            let moved = self.intercept_gradient(&self.calibration(&point, false));
            for (axis, &a) in moved.iter().enumerate() {
                step += seed(axis) * a;
            }
            point.a = S::constant(self.a) + step * 0.5_f64;
        }
        point
    }

    /// `a_x = −F_x/F_a`.
    fn intercept_gradient<S: RowScalar>(&self, calibration: &CalibrationJet<S>) -> Vec<S> {
        let inverse = calibration.inverse_a();
        calibration.x.iter().map(|&f| -(f * inverse)).collect()
    }

    /// The law on `cell` at `point`, from the cell's moments at the row's root.
    ///
    /// Off the root the index moves by `δ`, its seed part, and
    /// `φ(η + δ) = φ(η)·(1 − η·δ + (η² − 1)·δ²/2)` turns the moved moments into
    /// combinations of the held ones: `η` and `δ` are polynomials in `x = z − centre`.
    fn cell_law<S: RowScalar>(
        &self,
        cell: &Cell,
        point: &CellPoint<S>,
        second: bool,
    ) -> CellLaw<S> {
        let zero = S::constant(0.0);
        let s = self.scale;
        let held = &cell.moments[..=self.degree];
        // `t = x + shift`.
        let shift = cell.centre - cell.left;
        let index = about(point.index(s), shift);
        let mut factor = [zero; 2 * SQUARE_DEGREE + 1];
        factor[0] = S::constant(1.0);
        if S::ORDER > 0 {
            let delta = index.map(S::seeds);
            let eta = index.map(S::value);
            for (i, &eta) in eta.iter().enumerate() {
                for (j, &delta) in delta.iter().enumerate() {
                    factor[i + j] += delta * -eta;
                }
            }
            if S::ORDER > 1 {
                let mut bend = [0.0; SQUARE_DEGREE + 1];
                let mut square = [zero; SQUARE_DEGREE + 1];
                bend[0] = -0.5;
                for i in 0..TERMS {
                    for j in 0..TERMS {
                        bend[i + j] += 0.5 * eta[i] * eta[j];
                        square[i + j] += delta[i] * delta[j];
                    }
                }
                for (i, &bend) in bend.iter().enumerate() {
                    for (j, &square) in square.iter().enumerate() {
                        factor[i + j] += square * bend;
                    }
                }
            }
        }
        let count = 1 + if second { HESSIAN_DEGREE } else { GRADIENT_DEGREE };
        let reach = SQUARE_DEGREE * S::ORDER;
        let mut moments = [zero; HESSIAN_DEGREE + 1];
        for (k, moment) in moments[..count].iter_mut().enumerate() {
            for (&factor, &held) in factor[..=reach].iter().zip(&held[k..=k + reach]) {
                *moment += factor * held;
            }
        }

        let first = std::array::from_fn(|k| moments[k] * s);
        let mut law = CellLaw {
            first: local_powers(moved_powers(first, shift), point.offset, point.b),
            second: [[zero; CURVED]; CURVED],
        };
        if second {
            let by_index = std::array::from_fn(|k| {
                let mut sum = index[0] * moments[k];
                for (m, &index) in index.iter().enumerate().skip(1) {
                    sum += index * moments[k + m];
                }
                sum * (s * s)
            });
            law.second = local_powers(moved_powers(by_index, shift), point.offset, point.b);
        }
        law
    }

    /// The calibration's first derivatives and, with `second`, its second ones.
    fn calibration<S: RowScalar>(&self, point: &RowPoint<S>, second: bool) -> CalibrationJet<S> {
        let zero = S::constant(0.0);
        let r = self.r;
        let (p_h, p_w) = (self.beta_h.len(), self.beta_w.len());
        let mut out = CalibrationJet {
            a: zero,
            x: vec![zero; r],
            aa: zero,
            ax: vec![zero; r],
            xx: vec![zero; if second { r * r } else { 0 }],
        };
        let mut score = SpanSums::over(&self.score_spans, &point.beta_h);
        let mut link = SpanSums::over(&self.link_spans, &point.beta_w);
        // `s²·E[η·φ(η)·σ^n·t^m]` per cell, `[m][n]`.
        let crossed = second && p_h > 0 && p_w > 0;
        let mut cross = vec![[[zero; TERMS]; TERMS]; if crossed { self.cells.len() } else { 0 }];
        let mut first_b = zero;
        let mut slope_slope = zero;
        let mut slope_a = zero;
        for (index, cell) in self.cells.iter().enumerate() {
            let left = cell.left;
            let (score, link) = (&mut score[cell.score], &mut link[cell.link]);
            let (h, w) = (score.deviation, link.deviation);
            let local = self.cell_point(index, h, w, point.a, point.b);
            let CellLaw { first, second: curved } = self.cell_law(cell, &local, second);
            // `∂η/∂a = s·e_a` and `∂η/∂b = s·e_b`, with `e_a = 1 + w′(u)` a
            // polynomial in `σ` and `e_b = z·e_a + h(z)`.
            let mut e_a = slope_terms(&w);
            e_a[0] += S::constant(1.0);
            let over_h = |row: &[S]| {
                let mut sum = h[0] * row[0];
                for m in 1..TERMS {
                    sum += h[m] * row[m];
                }
                sum
            };
            let by_a = along_slope(&e_a, |n| first[n][0]);
            out.a += by_a;
            first_b += by_a * left + along_slope(&e_a, |n| first[n][1]) + over_h(&first[0]);
            for m in 0..TERMS {
                score.first[m] += first[0][m];
                link.first[m] += first[m][0];
            }
            if !second {
                continue;
            }
            // A term's second derivative is `φ(η)·(η″ − η·η′η′ᵀ)`. These are the
            // tables of `η·φ(η)·e_a` and `η·φ(η)·e_b`.
            let mut with_a = [[zero; TERMS + 1]; TERMS + 1];
            for n in 0..=TERMS {
                for m in 0..=TERMS - n {
                    with_a[n][m] = along_slope(&e_a, |k| curved[n + k][m]);
                }
            }
            let mut with_b = [[zero; TERMS]; TERMS];
            for n in 0..TERMS {
                for m in 0..TERMS - n {
                    with_b[n][m] = with_a[n][m] * left + with_a[n][m + 1] + over_h(&curved[n][m..]);
                }
            }
            // `w″(u)` against `1`, `t` and `t²`.
            let bend = [0, 1, 2].map(|m| {
                let mut sum = zero;
                for n in 2..TERMS {
                    sum += w[n] * first[n - 2][m] * (n * (n - 1)) as f64;
                }
                sum
            });
            let a_b = along_slope(&e_a, |n| with_b[n][0]);
            out.aa += bend[0] - along_slope(&e_a, |n| with_a[n][0]);
            slope_a += bend[0] * left + bend[1] - a_b;
            slope_slope += bend[0] * (left * left) + bend[1] * (2.0 * left) + bend[2]
                - (a_b * left + along_slope(&e_a, |n| with_b[n][1]) + over_h(&with_b[0]));
            for m in 0..TERMS {
                score.with_a[m] += -with_a[0][m];
                score.with_b[m] += -with_b[0][m];
                link.with_a[m] += -with_a[m][0];
                link.with_b[m] += -with_b[m][0];
            }
            // `∂σ^n/∂u = n·σ^{n−1}`.
            for n in 1..TERMS {
                let lower = &first[n - 1];
                link.with_a[n] += lower[0] * n as f64;
                link.with_b[n] += (lower[0] * left + lower[1]) * n as f64;
            }
            for k in 0..CURVED {
                score.own[k] += curved[0][k];
                link.own[k] += curved[k][0];
            }
            if crossed {
                cross[index] = std::array::from_fn(|m| std::array::from_fn(|n| curved[n][m]));
            }
        }

        if second && S::ORDER > 1 {
            for &Kink { z, mass } in &self.kinks {
                let moved = point.a.seeds() + point.b.seeds() * z;
                // Twice the product of the two seeds' parts.
                let term = moved * moved * (0.5 * mass);
                out.aa += term;
                slope_a += term * z;
                slope_slope += term * (z * z);
            }
        }

        // Span sums to columns.
        let (h, w) = (self.h(), self.w());
        out.x[1] = first_b;
        for (span, sums) in self.score_spans.iter().zip(&score) {
            span.lift(&sums.first, &mut out.x[h.clone()]);
        }
        for (span, sums) in self.link_spans.iter().zip(&link) {
            span.lift(&sums.first, &mut out.x[w.clone()]);
        }
        if second {
            let b = point.b;
            out.ax[1] = slope_a;
            out.xx[r + 1] = slope_slope;
            for (span, sums) in self.score_spans.iter().zip(&score) {
                span.lift(&sums.with_a, &mut out.ax[h.clone()]);
                span.lift(&sums.with_b, &mut out.xx[r + h.start..r + h.end]);
                lift_gram(span, &sums.own, h.start, r, &mut out.xx);
            }
            for (span, sums) in self.link_spans.iter().zip(&link) {
                span.lift(&sums.with_a, &mut out.ax[w.clone()]);
                span.lift(&sums.with_b, &mut out.xx[r + w.start..r + w.end]);
                lift_gram(span, &sums.own, w.start, r, &mut out.xx);
            }
            // The cross block's score side is lifted once per score span.
            if crossed {
                let mut rows = vec![zero; TERMS * p_w];
                for (index, cell) in self.cells.iter().enumerate() {
                    for (row, sums) in rows.chunks_exact_mut(p_w).zip(&cross[index]) {
                        self.link_spans[cell.link].lift(sums, row);
                    }
                    if self.cells.get(index + 1).is_some_and(|next| next.score == cell.score) {
                        continue;
                    }
                    let span = &self.score_spans[cell.score];
                    for m in span.powers() {
                        for (k, &column) in span.columns[m].iter().enumerate() {
                            if column != 0.0 {
                                let start = (h.start + k) * r + w.start;
                                let target = &mut out.xx[start..start + p_w];
                                for (target, &value) in target.iter_mut().zip(&rows[m * p_w..]) {
                                    *target += value * -column;
                                }
                            }
                        }
                    }
                    rows.fill(zero);
                }
            }
            // The score columns enter the index as `b·H_k`.
            let b_squared = b * b;
            for k in h.clone() {
                out.ax[k] = out.ax[k] * b;
                out.xx[r + k] = out.xx[r + k] * b + out.x[k];
                for l in k..r {
                    let factor = if h.contains(&l) { b_squared } else { b };
                    out.xx[k * r + l] = out.xx[k * r + l] * factor;
                }
            }
            out.xx[0] = -point.q.compose([self.marginal[2], self.marginal[3], self.marginal[4]]);
        }
        for k in h {
            out.x[k] = out.x[k] * point.b;
        }
        out.x[0] = -point.q.compose([self.marginal[1], self.marginal[2], self.marginal[3]]);
        out
    }

    /// The observed index and its derivatives.
    fn observed<S: RowScalar>(&self, point: &RowPoint<S>) -> ObservedJet<S> {
        let zero = S::constant(0.0);
        let one = S::constant(1.0);
        let [score, link] = &self.observed_spans;
        let (h, w) = (self.h(), self.w());
        let u = point.a + point.b * point.z;
        let t = point.z - S::constant(score.left);
        let sigma = u - S::constant(link.left);
        // `∂x^m/∂x` from `x^(m − 1)`.
        let lowered = |powers: &[S; TERMS]| -> [S; TERMS] {
            std::array::from_fn(|m| if m == 0 { zero } else { powers[m - 1] * m as f64 })
        };
        let (t, sigma) = (powers(t), powers(sigma));
        let steepen = lowered(&sigma);
        let (warp, bent) = (score.combine(&point.beta_h), link.combine(&point.beta_w));
        let warp = dot_terms(&warp, &t);
        let slope = one + dot_terms(&bent, &steepen);
        let curvature = dot_terms(&bent, &lowered(&steepen));
        let s = self.scale;
        let scaled = |powers: &[S; TERMS], factor: S| powers.map(|power| power * factor * s);
        let mut out = ObservedJet {
            eta: (u + point.b * warp + dot_terms(&bent, &sigma)) * s,
            a: slope * s,
            x: vec![zero; self.r],
            aa: curvature * s,
            ax: vec![zero; self.r],
            bx: vec![zero; self.r],
        };
        out.x[1] = (slope * point.z + warp) * s;
        score.lift(&scaled(&t, point.b), &mut out.x[h.clone()]);
        link.lift(&scaled(&sigma, one), &mut out.x[w.clone()]);
        out.ax[1] = curvature * point.z * s;
        link.lift(&scaled(&steepen, one), &mut out.ax[w.clone()]);
        out.bx[1] = curvature * point.z * point.z * s;
        score.lift(&scaled(&t, one), &mut out.bx[h]);
        link.lift(&scaled(&steepen, point.z), &mut out.bx[w]);
        out
    }

    /// The row's gradient and, with `second`, its Hessian.
    fn derivatives<S: RowScalar>(&self, point: &RowPoint<S>, second: bool) -> RowDerivatives<S> {
        let r = self.r;
        let [_, l1, l2, l3, l4] = self.loss;
        let calibration = self.calibration(point, second);
        let observed = self.observed(point);
        let inverse = calibration.inverse_a();
        let a_x = self.intercept_gradient(&calibration);
        let mut eta_x = observed.x;
        for (eta, &a) in eta_x.iter_mut().zip(&a_x) {
            *eta += observed.a * a;
        }
        let first = observed.eta.compose([l1, l2, l3]);
        let mut hessian = calibration.xx;
        if second {
            // `ℓ″·η_xη_xᵀ + ℓ′·η_xx` with the intercept's own second derivative
            // `a_xx = −(F_xx + F_xa·a_xᵀ + a_x·F_axᵀ + F_aa·a_x·a_xᵀ)/F_a`
            // substituted, so each pair reads it once.
            let bend = observed.eta.compose([l2, l3, l4]);
            let carried = -(first * observed.a * inverse);
            let mut along_a = calibration.ax;
            for (i, along) in along_a.iter_mut().enumerate() {
                *along = carried * (*along + calibration.aa * a_x[i] * 0.5_f64)
                    + first * (observed.ax[i] + observed.aa * a_x[i] * 0.5_f64);
            }
            for i in 0..r {
                let (curved, along, a_i) = (bend * eta_x[i], along_a[i], a_x[i]);
                let row = i * r;
                for j in i..r {
                    hessian[row + j] = carried * hessian[row + j]
                        + along * a_x[j]
                        + a_i * along_a[j]
                        + curved * eta_x[j];
                }
            }
            for j in 1..r {
                hessian[r + j] += first * observed.bx[j];
            }
        }
        for eta in &mut eta_x {
            *eta = first * *eta;
        }
        RowDerivatives {
            gradient: eta_x,
            hessian,
            intercept_gradient: a_x,
        }
    }

    /// The row's gradient and Hessian.
    pub(super) fn order2(&self, need_hessian: bool) -> RowDerivatives<f64> {
        self.derivatives(&self.at_root(), need_hessian)
    }

    /// `d(−∇ℓ)/dz_obs` at the row's fixed calibration.
    pub(super) fn score_sensitivity(&self) -> Vec<f64> {
        let z = OneSeed::<1> {
            v: self.z,
            d: [1.0],
        };
        self.derivatives(&self.shifted(&|_| OneSeed::constant(0.0), z), false)
            .gradient
            .iter()
            .map(|gradient| -gradient.d[0])
            .collect()
    }

    /// Visits `d(−∇ℓ)/dz_k` for every node `k` of a finite law, in the law's order.
    ///
    /// Moving the node by one moves the calibration's target `M(q) = Φ(q)/N` by `−F_k`,
    /// `F_k = ω_k·φ(η_k)·η_z(z_k)/N`, so `∂ℓ/∂z_k = c·F_k` with `c = −ℓ_q/M′(q)`. Differentiated
    /// along the primaries with the intercept following that is `Dc·F_k + c·DF_k`, and
    /// `M″ = −q·M′` leaves `Dc = −∇ℓ_q/M′(q)`, with `q·c` more in `q` itself.
    pub(super) fn node_sensitivities(
        &self,
        mut visit: impl FnMut(usize, &[f64]) -> Result<(), String>,
    ) -> Result<(), String> {
        let (s, b) = (self.scale, self.b);
        let RowDerivatives { gradient, hessian, intercept_gradient: a_x } = self.order2(true);
        let c = -gradient[0] / self.marginal[1];
        let mut c_x: Vec<f64> =
            hessian[..self.r].iter().map(|by_q| -by_q / self.marginal[1]).collect();
        c_x[0] += self.q * c;
        let (h, w) = (self.h(), self.w());
        // `Dη` and `Dη_z` at the node, then the node's row.
        let mut eta_x = vec![0.0; self.r];
        let mut slope_x = vec![0.0; self.r];
        let mut out = vec![0.0; self.r];
        for cell in &self.cells {
            let (score, link) = (&self.score_spans[cell.score], &self.link_spans[cell.link]);
            for k in cell.nodes.clone() {
                let Node { z, t, eta, density } = self.nodes[k];
                let t = power_derivatives(t);
                let sigma = power_derivatives(self.a + b * z - link.left);
                // `η = s·(u + b·h(z) + w(u))`, so `η_a = s·(1 + w′)` and `η_z = s·b·(1 + w′ + h′)`.
                let along_a = 1.0 + dot_terms(&cell.w, &sigma[1]);
                let bend = dot_terms(&cell.w, &sigma[2]);
                let warp = dot_terms(&cell.h, &t[0]);
                let along_z = along_a + dot_terms(&cell.h, &t[1]);
                let slope = s * b * along_z;
                for (i, &a) in a_x.iter().enumerate() {
                    eta_x[i] = s * along_a * a;
                    slope_x[i] = s * b * bend * a;
                }
                eta_x[1] += s * (along_a * z + warp);
                slope_x[1] += s * (along_z + b * z * bend);
                score.lift(&t[0].map(|power| s * b * power), &mut eta_x[h.clone()]);
                score.lift(&t[1].map(|power| s * b * power), &mut slope_x[h.clone()]);
                link.lift(&sigma[0].map(|power| s * power), &mut eta_x[w.clone()]);
                link.lift(&sigma[1].map(|power| s * b * power), &mut slope_x[w.clone()]);
                for (i, out) in out.iter_mut().enumerate() {
                    let moved = slope_x[i] - eta * slope * eta_x[i];
                    *out = -density * (c_x[i] * slope + c * moved);
                }
                visit(k, &out)?;
            }
        }
        Ok(())
    }

    /// `∂³ℓ[d, ·, ·]` for each direction.
    pub(super) fn third(&self, directions: &[&Array1<f64>]) -> Vec<Array2<f64>> {
        let mut out = Vec::with_capacity(directions.len());
        for chunk in directions.chunks(LANES) {
            if let [direction] = chunk {
                self.third_lanes::<1>(&[*direction], &mut out);
            } else {
                self.third_lanes::<LANES>(chunk, &mut out);
            }
        }
        out
    }

    fn third_lanes<const L: usize>(&self, directions: &[&Array1<f64>], out: &mut Vec<Array2<f64>>) {
        let seed = |axis: usize| OneSeed::<L> {
            v: 0.0,
            d: lanes(|l| directions.get(l).map_or(0.0, |direction| direction[axis])),
        };
        let jet = self.derivatives(&self.point(seed, OneSeed::constant(self.z)), true);
        out.extend((0..directions.len()).map(|l| self.symmetric(|index| jet.hessian[index].d[l])));
    }

    /// `∂⁴ℓ[d, d′, ·, ·]` for each pair of directions.
    pub(super) fn fourth(&self, pairs: &[(&Array1<f64>, &Array1<f64>)]) -> Vec<Array2<f64>> {
        let mut out = Vec::with_capacity(pairs.len());
        for chunk in pairs.chunks(LANES) {
            if let [pair] = chunk {
                let jet = self.fourth_lanes::<1>(&[*pair]);
                out.push(self.symmetric(|index| jet.hessian[index].st[0]));
            } else {
                let jet = self.fourth_lanes::<LANES>(chunk);
                out.extend(
                    (0..chunk.len()).map(|l| self.symmetric(|index| jet.hessian[index].st[l])),
                );
            }
        }
        out
    }

    fn fourth_lanes<const L: usize>(
        &self,
        pairs: &[(&Array1<f64>, &Array1<f64>)],
    ) -> RowDerivatives<TwoSeed<L>> {
        let seed = |axis: usize| TwoSeed::<L> {
            v: 0.0,
            s: lanes(|l| pairs.get(l).map_or(0.0, |pair| pair.0[axis])),
            t: lanes(|l| pairs.get(l).map_or(0.0, |pair| pair.1[axis])),
            st: [0.0; L],
        };
        self.derivatives(&self.point(seed, TwoSeed::constant(self.z)), true)
    }

    /// `Σ_ab G_ab·∂⁴ℓ/∂x_a∂x_b∂x_c∂x_d` from a root `G = R·Rᵀ`, given row-major
    /// as `r × rank`.
    pub(super) fn fourth_trace(&self, root: &[f64], rank: usize) -> Array2<f64> {
        let columns: Vec<Array1<f64>> = (0..rank)
            .map(|k| (0..self.r).map(|axis| root[axis * rank + k]).collect())
            .filter(|column: &Array1<f64>| column.iter().any(|&value| value != 0.0))
            .collect();
        let mut sum = vec![0.0; self.r * self.r];
        for chunk in columns.chunks(LANES) {
            let seed = |axis: usize| Traced::<LANES> {
                v: 0.0,
                d: lanes(|l| chunk.get(l).map_or(0.0, |column| column[axis])),
                trace: [0.0],
            };
            let jet = self.derivatives(&self.point(seed, Traced::constant(self.z)), true);
            for (sum, entry) in sum.iter_mut().zip(&jet.hessian) {
                *sum += entry.trace[0];
            }
        }
        self.symmetric(|index| sum[index])
    }

    fn symmetric(&self, upper: impl Fn(usize) -> f64) -> Array2<f64> {
        let r = self.r;
        Array2::from_shape_fn((r, r), |(i, j)| upper(i.min(j) * r + i.max(j)))
    }

    /// `Σ_ab G_ab·∂³ℓ/∂x_a∂x_b∂x_c`, for a Gram matrix `G` read through its
    /// symmetric part.
    ///
    /// Differentiating the index `η(a(x), x)` three times and tracing two of
    /// the slots against `G` gives, for the observed index and for the
    /// calibration alike,
    ///
    /// ```text
    ///     Lᵀ·E‴[LGLᵀ] + ⟨G, a_xx⟩·ε + 2·a_xx·G·ε + E_a·⟨G, a_xxx⟩,
    ///     L = ∂(a, x)/∂x,   ε = Lᵀ·E″·e_a,
    /// ```
    ///
    /// and the calibration's vanishes, which gives `⟨G, a_xxx⟩`. `E‴[LGLᵀ]` is
    /// one vector of node sums.
    pub(super) fn third_trace(&self, gram: &[f64]) -> Array1<f64> {
        let r = self.r;
        let [_, l1, l2, l3, _] = self.loss;
        let point = self.at_root();
        let calibration = self.calibration(&point, true);
        let observed = self.observed(&point);
        let inverse = 1.0 / calibration.a;
        let a_x: Vec<f64> = calibration.x.iter().map(|f| -f * inverse).collect();
        let gram: Vec<f64> = (0..r * r)
            .map(|index| 0.5 * (gram[index] + gram[(index % r) * r + index / r]))
            .collect();
        let apply = |v: &[f64]| -> Vec<f64> { gram.chunks_exact(r).map(|row| dot(row, v)).collect() };

        let along = |ax: &[f64], aa: f64| -> Vec<f64> {
            ax.iter().zip(&a_x).map(|(ax, a)| ax + aa * a).collect()
        };
        let calibration_along = along(&calibration.ax, calibration.aa);
        let observed_along = along(&observed.ax, observed.aa);
        let a_xx: Vec<f64> = (0..r * r)
            .map(|index| {
                let (i, j) = ((index / r).min(index % r), (index / r).max(index % r));
                -(calibration.xx[i * r + j]
                    + calibration.ax[i] * a_x[j]
                    + a_x[i] * calibration_along[j])
                    * inverse
            })
            .collect();
        let a_xx_apply =
            |v: &[f64]| -> Vec<f64> { a_xx.chunks_exact(r).map(|row| dot(row, v)).collect() };
        let a_trace = dot(&gram, &a_xx);

        let lifted = LiftedGram::new(&gram, &a_x, r);
        let mut node_third = self.calibration_third_trace(&lifted);
        node_third.x[0] = -self.marginal[3] * gram[0];
        let observed_third = self.observed_third_trace(&lifted);
        // `Lᵀ·E‴[LGLᵀ] + ⟨G, a_xx⟩·ε + 2·a_xx·G·ε`.
        let pulled = |third: &ThirdTrace, along: &[f64]| -> Vec<f64> {
            let turned = a_xx_apply(&apply(along));
            (0..r)
                .map(|c| third.a * a_x[c] + third.x[c] + a_trace * along[c] + 2.0 * turned[c])
                .collect()
        };
        let calibration_side = pulled(&node_third, &calibration_along);
        let observed_side = pulled(&observed_third, &observed_along);

        let eta_x: Vec<f64> = a_x
            .iter()
            .zip(&observed.x)
            .map(|(a, x)| observed.a * a + x)
            .collect();
        let turned = apply(&eta_x);
        // `η_xx·v` and `⟨G, η_xx⟩` from the parts of `η_xx`.
        let through_a = a_xx_apply(&turned);
        let (a_v, along_v) = (dot(&a_x, &turned), dot(&observed.ax, &turned));
        let bx_v = dot(&observed.bx, &turned) - observed.bx[1] * turned[1];
        let mut eta_xx_v: Vec<f64> = (0..r)
            .map(|c| {
                observed.a * through_a[c]
                    + observed_along[c] * a_v
                    + a_x[c] * along_v
                    + observed.bx[c] * turned[1]
            })
            .collect();
        eta_xx_v[1] += bx_v;
        let gram_a = apply(&a_x);
        let eta_xx_trace = observed.a * a_trace
            + dot(&gram_a, &observed.ax)
            + dot(&gram_a, &observed_along)
            + 2.0 * dot(&gram[r..2 * r], &observed.bx)
            - gram[r + 1] * observed.bx[1];
        let along_eta = l3 * dot(&eta_x, &turned) + l2 * eta_xx_trace;
        (0..r)
            .map(|c| {
                along_eta * eta_x[c]
                    + 2.0 * l2 * eta_xx_v[c]
                    + l1 * (observed_side[c] - observed.a * inverse * calibration_side[c])
            })
            .collect()
    }

    /// `F‴[LGLᵀ]` over the calibration's nodes, without the marginal's own term.
    fn calibration_third_trace(&self, gram: &LiftedGram<'_>) -> ThirdTrace {
        let s = self.scale;
        let mut score = vec![[0.0; TERMS]; self.score_spans.len()];
        let mut link = vec![[0.0; TERMS]; self.link_spans.len()];
        let mut out = ThirdTrace {
            a: 0.0,
            x: vec![0.0; self.r],
        };
        let mut local = LocalGram::default();
        let mut previous = [usize::MAX; 2];
        for cell in &self.cells {
            let spans = [&self.score_spans[cell.score], &self.link_spans[cell.link]];
            let changed = [previous[0] != cell.score, previous[1] != cell.link];
            local.restrict(gram, spans, changed, self.h(), self.w());
            previous = [cell.score, cell.link];
            for node in &self.nodes[cell.nodes.clone()] {
                let t = powers(node.t);
                let sigma = power_derivatives(self.a + self.b * node.z - spans[1].left);
                let jet = IndexJet::new(node.z, self.b, dot_terms(&cell.h, &t), &cell.w, t, sigma);
                let (square, turned) = local.apply(&jet);
                let traced = local.second_trace(&jet);
                let Node { eta, density, .. } = *node;
                jet.accumulate_third(
                    &local,
                    &turned,
                    [
                        density * s * s * ((eta * eta - 1.0) * s * square - eta * traced),
                        -2.0 * density * eta * s * s,
                        density * s,
                    ],
                    [&mut out.a, &mut out.x[1]],
                    &mut score[cell.score],
                    &mut link[cell.link],
                );
            }
        }
        for (span, sums) in self.score_spans.iter().zip(&score) {
            span.lift(sums, &mut out.x[2..2 + self.beta_h.len()]);
        }
        let w = self.w();
        for (span, sums) in self.link_spans.iter().zip(&link) {
            span.lift(sums, &mut out.x[w.clone()]);
        }
        out
    }

    /// `η‴[LGLᵀ]` at the observed score.
    fn observed_third_trace(&self, gram: &LiftedGram<'_>) -> ThirdTrace {
        let [score, link] = &self.observed_spans;
        let mut out = ThirdTrace {
            a: 0.0,
            x: vec![0.0; self.r],
        };
        let mut local = LocalGram::default();
        local.restrict(gram, [score, link], [true; 2], self.h(), self.w());
        let t = powers(self.z - score.left);
        let sigma = power_derivatives(self.a + self.b * self.z - link.left);
        let warp = dot_terms(&score.combine(self.beta_h), &t);
        let jet = IndexJet::new(self.z, self.b, warp, &link.combine(self.beta_w), t, sigma);
        let (_, turned) = local.apply(&jet);
        let (mut score_sums, mut link_sums) = ([0.0; TERMS], [0.0; TERMS]);
        jet.accumulate_third(
            &local,
            &turned,
            [0.0, 0.0, self.scale],
            [&mut out.a, &mut out.x[1]],
            &mut score_sums,
            &mut link_sums,
        );
        let w = self.w();
        link.lift(&link_sums, &mut out.x[w]);
        out
    }
}

/// `out[start + k, start + l] −= Σ_mn column_k,m·sums[m + n]·column_l,n` over
/// `k ≤ l`.
fn lift_gram<S: RowScalar>(span: &Span<'_>, sums: &[S; CURVED], start: usize, r: usize, out: &mut [S]) {
    let width = span.columns[0].len();
    for k in 0..width {
        // `Σ_m column_k,m·sums[m + n]` for each `n`.
        let mut row = [S::constant(0.0); TERMS];
        for m in span.powers() {
            let column = -span.columns[m][k];
            for (n, row) in row.iter_mut().enumerate() {
                *row += sums[m + n] * column;
            }
        }
        for n in span.powers() {
            let out = &mut out[(start + k) * r + start..][k..width];
            for (out, &column) in out.iter_mut().zip(&span.columns[n][k..]) {
                *out += row[n] * column;
            }
        }
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}

/// A third derivative in `(a, x)` traced over two slots.
struct ThirdTrace {
    a: f64,
    x: Vec<f64>,
}

/// `L·G·Lᵀ` over `(a, x)`: the intercept's rows beside `G` itself.
struct LiftedGram<'a> {
    aa: f64,
    ax: Vec<f64>,
    xx: &'a [f64],
    r: usize,
}

impl<'a> LiftedGram<'a> {
    fn new(gram: &'a [f64], a_x: &[f64], r: usize) -> Self {
        let ax: Vec<f64> = gram.chunks_exact(r).map(|row| dot(row, a_x)).collect();
        Self {
            aa: dot(&ax, a_x),
            ax,
            xx: gram,
            r,
        }
    }
}

/// The lifted Gram restricted to a cell's coordinates `(a, b, t^m, σ^m)`.
#[derive(Default)]
struct LocalGram {
    aa: f64,
    ab: f64,
    bb: f64,
    a_score: [f64; TERMS],
    b_score: [f64; TERMS],
    a_link: [f64; TERMS],
    b_link: [f64; TERMS],
    score: [[f64; TERMS]; TERMS],
    link: [[f64; TERMS]; TERMS],
    /// `score_link[m][n]` pairs `t^m` with `σ^n`.
    score_link: [[f64; TERMS]; TERMS],
    /// The score side of `score_link`, still over the link columns.
    half: Vec<f64>,
    scratch: Vec<f64>,
}

impl LocalGram {
    /// Move to the cell of `spans`, redoing only what a changed span enters.
    fn restrict(
        &mut self,
        gram: &LiftedGram<'_>,
        spans: [&Span<'_>; 2],
        changed: [bool; 2],
        h: Range<usize>,
        w: Range<usize>,
    ) {
        let r = gram.r;
        let row = |i: usize| &gram.xx[i * r..(i + 1) * r];
        (self.aa, self.ab, self.bb) = (gram.aa, gram.ax[1], gram.xx[r + 1]);
        let [score, link] = spans;
        if changed[0] {
            self.a_score = score.restrict(&gram.ax[h.clone()]);
            self.b_score = score.restrict(&row(1)[h.clone()]);
            self.score = [[0.0; TERMS]; TERMS];
            self.half.clear();
            self.half.resize(TERMS * w.len(), 0.0);
            for m in score.powers() {
                self.scratch.clear();
                self.scratch.resize(r, 0.0);
                for (k, &column) in h.clone().zip(score.columns[m]) {
                    if column != 0.0 {
                        for (sum, &value) in self.scratch.iter_mut().zip(row(k)) {
                            *sum += column * value;
                        }
                    }
                }
                self.score[m] = score.restrict(&self.scratch[h.clone()]);
                self.half[m * w.len()..(m + 1) * w.len()]
                    .copy_from_slice(&self.scratch[w.clone()]);
            }
        }
        if changed[1] {
            self.a_link = link.restrict(&gram.ax[w.clone()]);
            self.b_link = link.restrict(&row(1)[w.clone()]);
            self.link = [[0.0; TERMS]; TERMS];
            for m in link.powers() {
                self.scratch.clear();
                self.scratch.resize(w.len(), 0.0);
                for (k, &column) in w.clone().zip(link.columns[m]) {
                    if column != 0.0 {
                        for (sum, &value) in self.scratch.iter_mut().zip(&row(k)[w.clone()]) {
                            *sum += column * value;
                        }
                    }
                }
                self.link[m] = link.restrict(&self.scratch);
            }
        }
        if changed[0] || changed[1] {
            for m in 0..TERMS {
                self.score_link[m] = link.restrict(&self.half[m * w.len()..(m + 1) * w.len()]);
            }
        }
    }

    /// `(ζᵀGζ, Gζ)` for the index's gradient `ζ`.
    #[inline]
    fn apply(&self, jet: &IndexJet) -> (f64, LocalVector) {
        let turned = LocalVector {
            a: self.aa * jet.a
                + self.ab * jet.b
                + dot_terms(&self.a_score, &jet.score)
                + dot_terms(&self.a_link, &jet.sigma[0]),
            b: self.ab * jet.a
                + self.bb * jet.b
                + dot_terms(&self.b_score, &jet.score)
                + dot_terms(&self.b_link, &jet.sigma[0]),
            score: lanes(|m| {
                self.a_score[m] * jet.a
                    + self.b_score[m] * jet.b
                    + dot_terms(&self.score[m], &jet.score)
                    + dot_terms(&self.score_link[m], &jet.sigma[0])
            }),
            link: lanes(|n| {
                self.a_link[n] * jet.a
                    + self.b_link[n] * jet.b
                    + (0..TERMS).map(|m| self.score_link[m][n] * jet.score[m]).sum::<f64>()
                    + dot_terms(&self.link[n], &jet.sigma[0])
            }),
        };
        let square = turned.a * jet.a
            + turned.b * jet.b
            + dot_terms(&turned.score, &jet.score)
            + dot_terms(&turned.link, &jet.sigma[0]);
        (square, turned)
    }

    /// `G` against the direction `u = a + b·z` in both slots.
    #[inline]
    fn index_index(&self, z: f64) -> f64 {
        self.aa + z * (2.0 * self.ab + z * self.bb)
    }

    /// `G` against `u` in one slot and `Σ_m c_m·σ^m` in the other.
    #[inline]
    fn index_link(&self, z: f64, powers: &[f64; TERMS]) -> f64 {
        dot_terms(&self.a_link, powers) + z * dot_terms(&self.b_link, powers)
    }

    /// `⟨G, ζ′⟩` for the index's second derivative `ζ′`.
    #[inline]
    fn second_trace(&self, jet: &IndexJet) -> f64 {
        jet.bend * self.index_index(jet.z)
            + 2.0 * dot_terms(&self.b_score, &jet.t)
            + 2.0 * self.index_link(jet.z, &jet.sigma[1])
    }
}

struct LocalVector {
    a: f64,
    b: f64,
    score: [f64; TERMS],
    link: [f64; TERMS],
}

/// The unscaled index `u + b·h(z) + w(u)` at one score, in the coordinates
/// `(a, b, t^m, σ^m)`: its gradient is `(a, b, score, sigma[0])`.
struct IndexJet {
    z: f64,
    a: f64,
    b: f64,
    t: [f64; TERMS],
    /// `b·t^m`.
    score: [f64; TERMS],
    /// `σ^m` and its first three derivatives.
    sigma: [[f64; TERMS]; 4],
    /// `w″(u)` and `w‴(u)`.
    bend: f64,
    twist: f64,
}

impl IndexJet {
    #[inline]
    fn new(
        z: f64,
        b: f64,
        warp: f64,
        w: &[f64; TERMS],
        t: [f64; TERMS],
        sigma: [[f64; TERMS]; 4],
    ) -> Self {
        let a = 1.0 + dot_terms(w, &sigma[1]);
        Self {
            z,
            a,
            b: z * a + warp,
            t,
            score: t.map(|power| b * power),
            sigma,
            bend: dot_terms(w, &sigma[2]),
            twist: dot_terms(w, &sigma[3]),
        }
    }

    /// Add `c₀·ζ + c₁·ζ′·v + c₂·ζ″[G]`, with `ζ`, `ζ′` and `ζ″` the index's
    /// first three derivatives and `v = turned`.
    #[inline]
    fn accumulate_third(
        &self,
        gram: &LocalGram,
        turned: &LocalVector,
        [c0, c1, c2]: [f64; 3],
        [out_a, out_b]: [&mut f64; 2],
        out_score: &mut [f64; TERMS],
        out_link: &mut [f64; TERMS],
    ) {
        let z = self.z;
        let along_u = turned.a + z * turned.b;
        let index_index = gram.index_index(z);
        let through_u = c1 * (self.bend * along_u + dot_terms(&self.sigma[1], &turned.link))
            + c2 * (self.twist * index_index + 2.0 * gram.index_link(z, &self.sigma[2]));
        *out_a += c0 * self.a + through_u;
        *out_b += c0 * self.b + z * through_u + c1 * dot_terms(&self.t, &turned.score);
        for m in 0..TERMS {
            out_score[m] += c0 * self.score[m] + c1 * turned.b * self.t[m];
            out_link[m] += c0 * self.sigma[0][m]
                + c1 * along_u * self.sigma[1][m]
                + c2 * index_index * self.sigma[2][m];
        }
    }
}

impl BernoulliMarginalSlopeFamily {
    /// Both deviations at their coefficients.
    pub(super) fn flex_deviations<'a>(
        &'a self,
        beta_h: Option<&'a Array1<f64>>,
        beta_w: Option<&'a Array1<f64>>,
    ) -> Result<Deviations<'a, TERMS>, String> {
        Deviations::new(
            self.probit_frailty_scale(),
            self.score_warp.as_ref().zip(beta_h),
            self.link_dev.as_ref().zip(beta_w),
        )
    }

    /// Read `row`'s lowering at its block states and solved intercept, through moments of
    /// degree `degree`.
    pub(super) fn with_flex_row<T>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        degree: usize,
        read: impl FnOnce(&FlexRow<'_>) -> T,
    ) -> Result<T, String> {
        self.with_flex_row_at(
            row,
            block_states[0].eta[row],
            block_states[1].eta[row],
            self.score_beta(block_states)?,
            self.link_beta(block_states)?,
            Self::row_ctx(cache, row),
            degree,
            read,
        )
    }

    /// [`Self::with_flex_row`] at explicit primaries.
    pub(super) fn with_flex_row_at<T>(
        &self,
        row: usize,
        q: f64,
        b: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        row_ctx: &BernoulliMarginalSlopeRowExactContext,
        degree: usize,
        read: impl FnOnce(&FlexRow<'_>) -> T,
    ) -> Result<T, String> {
        let a = row_ctx.intercept;
        if !(a.is_finite() && row_ctx.m_a.is_finite() && row_ctx.m_a > 0.0) {
            return Err(format!(
                "flex row {row}: intercept {a} with calibration slope {}",
                row_ctx.m_a
            ));
        }
        let q = self.marginal_link_map(q)?.q;
        let deviations = self.flex_deviations(beta_h, beta_w)?;
        self.with_row_law(row, |law| {
            let lowered = FlexRow::new(FlexRowInput {
                index: deviations.at_slope(b),
                law,
                degree,
                q,
                a,
                z: self.z[row],
                y: self.y[row],
                weight: self.weights[row],
            })?;
            Ok(read(&lowered))
        })
        .map_err(|error| format!("row {row}: {error}"))
    }

    /// Lower `row` into `scratch`: its objective, its gradient and, with
    /// `need_hessian`, its Hessian.
    pub(super) fn lower_flex_row(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        row_ctx: &BernoulliMarginalSlopeRowExactContext,
        need_hessian: bool,
        scratch: &mut BernoulliMarginalSlopeFlexRowScratch,
    ) -> Result<f64, String> {
        let (q, b) = (block_states[0].eta[row], block_states[1].eta[row]);
        let (beta_h, beta_w) = (self.score_beta(block_states)?, self.link_beta(block_states)?);
        let degree = if need_hessian { HESSIAN_DEGREE } else { GRADIENT_DEGREE };
        self.with_flex_row_at(row, q, b, beta_h, beta_w, row_ctx, degree, |lowered| {
            let order2 = lowered.order2(need_hessian);
            scratch.grad.assign(&ndarray::ArrayView1::from(&order2.gradient));
            if need_hessian {
                for ((i, j), entry) in scratch.hess.indexed_iter_mut() {
                    *entry = order2.hessian[i.min(j) * lowered.r + i.max(j)];
                }
            }
            // `u` at the row's origin is `a + b·origin`.
            let mut a_x = order2.intercept_gradient;
            a_x[1] -= lowered.origin;
            self.cache_row_intercept_predictor(row, row_ctx.intercept, q, b, beta_h, beta_w, &a_x);
            lowered.neglog()
        })
    }
}

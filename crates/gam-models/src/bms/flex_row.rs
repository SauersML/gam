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
//! # Two laws
//!
//! A finite law sums its nodes into the tables. The standard normal reads them
//! off the moments `∫ z^k·e^{−(z² + η²)/2} dz` of its partition cells
//! ([`FlexRow::moment_law`]).
//!
//! # One lowering, every order
//!
//! [`FlexRow::derivatives`] is the gradient and Hessian over a scalar `S`. At
//! `f64` it is the row's order two. At a truncated scalar seeded along directions
//! `d` of the primaries it is exact forward differentiation of that same Hessian:
//! [`OneSeed`] carries `∂³ℓ[d, ·, ·]` and [`TwoSeed`] carries `∂⁴ℓ[d, d′, ·, ·]`,
//! several directions at once. The third derivative traced against a Gram matrix
//! is [`FlexRow::third_trace`].

use super::DeviationRuntime;
use super::family::{BernoulliMarginalLinkMap, BernoulliMarginalSlopeFamily};
use super::exact_eval_cache::BernoulliMarginalSlopeExactEvalCache;
use super::exact_kernel::{self, PartitionEdge};
use super::hessian_paths::{
    BernoulliMarginalSlopeFlexRowScratch, BernoulliMarginalSlopeRowExactContext,
    CachedDenestedCellMoments,
};
use crate::cell_moment_family::{CellFamilyForest, ComboKey};
use crate::latent_anchor::CalibrationUnit;
use gam_problem::ParameterBlockState;
use ndarray::{Array1, Array2};
use std::borrow::Cow;
use std::ops::{Add, AddAssign, Mul, Neg, Range, Sub};

/// Directions a seeded scalar carries at once.
const LANES: usize = 4;

/// The coefficients of a deviation on a span: its degree, a cubic's, and one.
pub(super) const TERMS: usize = 4;
/// The powers of `σ` and `t` together that a second derivative of the calibration reads.
const CURVED: usize = 2 * TERMS - 1;
/// The degree of `η²` on a cell.
const SQUARE_DEGREE: usize = 2 * (TERMS - 1);

/// The cell-moment degree a standard-normal row needs for its gradient, its
/// Hessian, and its Hessian along one and two directions: every seed order
/// multiplies the integrand by `η` times the index's move, which has the degree of `η²`.
pub(super) const GRADIENT_DEGREE: usize = TERMS - 1;
pub(super) const HESSIAN_DEGREE: usize = GRADIENT_DEGREE + SQUARE_DEGREE;
pub(super) const THIRD_DEGREE: usize = HESSIAN_DEGREE + SQUARE_DEGREE;
pub(super) const FOURTH_DEGREE: usize = THIRD_DEGREE + SQUARE_DEGREE;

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

#[inline(always)]
fn lanes<const L: usize>(f: impl Fn(usize) -> f64) -> [f64; L] {
    std::array::from_fn(f)
}

impl<const L: usize> Add for OneSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d: lanes(|l| self.d[l] + o.d[l]),
        }
    }
}

impl<const L: usize> Sub for OneSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d: lanes(|l| self.d[l] - o.d[l]),
        }
    }
}

impl<const L: usize> Neg for OneSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self * -1.0_f64
    }
}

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

impl<const L: usize> Mul<f64> for OneSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, c: f64) -> Self {
        Self {
            v: self.v * c,
            d: lanes(|l| self.d[l] * c),
        }
    }
}

impl<const L: usize> AddAssign for OneSeed<L> {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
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

impl<const L: usize> Add for TwoSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            s: lanes(|l| self.s[l] + o.s[l]),
            t: lanes(|l| self.t[l] + o.t[l]),
            st: lanes(|l| self.st[l] + o.st[l]),
        }
    }
}

impl<const L: usize> Sub for TwoSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            s: lanes(|l| self.s[l] - o.s[l]),
            t: lanes(|l| self.t[l] - o.t[l]),
            st: lanes(|l| self.st[l] - o.st[l]),
        }
    }
}

impl<const L: usize> Neg for TwoSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self * -1.0_f64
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

impl<const L: usize> Mul<f64> for TwoSeed<L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, c: f64) -> Self {
        Self {
            v: self.v * c,
            s: lanes(|l| self.s[l] * c),
            t: lanes(|l| self.t[l] * c),
            st: lanes(|l| self.st[l] * c),
        }
    }
}

impl<const L: usize> AddAssign for TwoSeed<L> {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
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

/// A calibration node in the row's coordinates, at the row's root.
#[derive(Clone, Copy)]
struct Node {
    z: f64,
    /// `t^m` on the node's score span.
    t: [f64; CURVED],
    eta: f64,
    /// `ω·φ(η)/N`.
    density: f64,
}

/// A stretch of the law on one score span and one link span: consecutive nodes of
/// a finite law, or one partition cell of the standard normal.
struct Cell {
    score: usize,
    link: usize,
    terms: Range<usize>,
}

/// The row's latent law on its cells.
enum Law<'a> {
    Nodes(Vec<Node>),
    Moments(&'a [CachedDenestedCellMoments]),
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
    /// What the cell's moving edges add to the second derivatives in `(a, a)`,
    /// `(a, b)` and `(b, b)`.
    edges: [S; 3],
}

/// A cell's deviations over the scalar: `h(z) = Σ_m h_m·t^m` with
/// `t = z − score_left`, and `w(u) = Σ_n w_n·σ^n` with
/// `σ = u − link_left = offset + b·t`.
struct CellPoint<S> {
    h: [S; TERMS],
    w: [S; TERMS],
    score_left: f64,
    link_left: f64,
    offset: S,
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

impl<S: RowScalar> CellLaw<S> {
    fn zero() -> Self {
        let zero = S::constant(0.0);
        Self {
            first: [[zero; TERMS]; TERMS],
            second: [[zero; CURVED]; CURVED],
            edges: [zero; 3],
        }
    }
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

/// `x^m` and its first three derivatives, `[order][m]`.
#[inline(always)]
fn power_derivatives(x: f64) -> [[f64; TERMS]; 4] {
    let mut out = [[0.0; TERMS]; 4];
    let mut power = 1.0;
    for entry in &mut out[0] {
        *entry = power;
        power *= x;
    }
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

/// The coefficients in `z` of `Σ_k c_k·(offset + slope·z)^k`.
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

/// `φ(z)·φ(η)`.
#[inline]
fn pair_density<S: RowScalar>(z: S, eta: S) -> S {
    let exponent = (z * z + eta * eta) * 0.5_f64;
    let density = (-exponent.value()).exp() / std::f64::consts::TAU;
    exponent.compose([density, -density, density])
}

/// Add `weight·σ^n·t^m` to each power.
#[inline(always)]
fn add_powers<S: RowScalar, const D: usize>(
    sums: &mut Powers<S, D>,
    weight: S,
    sigma: S,
    t: &[f64; CURVED],
) {
    let mut power = weight;
    for (n, row) in sums.iter_mut().enumerate() {
        if n > 0 {
            power = power * sigma;
        }
        for (sum, &t) in row[..D - n].iter_mut().zip(t) {
            *sum += power * t;
        }
    }
}

/// A functional's values on `σ^n·t^m` from those on `z^k`, `k < D`, for
/// `t = z − left` and `σ = offset + b·t`.
fn local_powers<S: RowScalar, const D: usize>(
    mut moments: [S; D],
    left: f64,
    offset: S,
    b: S,
) -> Powers<S, D> {
    let mut out = [[S::constant(0.0); D]; D];
    for m in 0..D {
        out[0][m] = moments[0];
        for k in 0..D - 1 - m {
            moments[k] = moments[k + 1] + moments[k] * -left;
        }
    }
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
    law: Law<'a>,
    /// The ends of the link deviation's support, where it is continuous but its
    /// slope drops to zero.
    link_support: [f64; 2],
    observed_spans: [Span<'a>; 2],
}

/// A row's latent law: a finite one, or the standard normal through its partition
/// cells and their moments.
pub(super) enum RowLaw<'a> {
    Finite(&'a super::EmpiricalZGrid),
    StandardNormal(&'a [CachedDenestedCellMoments]),
}

/// The data a [`FlexRow`] is built from.
pub(super) struct FlexRowInput<'a> {
    pub(super) score_warp: Option<&'a DeviationRuntime>,
    pub(super) link_dev: Option<&'a DeviationRuntime>,
    pub(super) law: RowLaw<'a>,
    pub(super) marginal: BernoulliMarginalLinkMap,
    pub(super) b: f64,
    pub(super) beta_h: &'a [f64],
    pub(super) beta_w: &'a [f64],
    /// The calibration's root.
    pub(super) a: f64,
    pub(super) scale: f64,
    pub(super) z: f64,
    pub(super) y: f64,
    pub(super) weight: f64,
}

impl<'a> FlexRow<'a> {
    pub(super) fn new(input: FlexRowInput<'a>) -> Result<Self, String> {
        let FlexRowInput {
            score_warp,
            link_dev,
            law,
            marginal,
            b,
            beta_h,
            beta_w,
            a,
            scale,
            z,
            y,
            weight,
        } = input;
        for (label, runtime, beta) in [("score warp", score_warp, beta_h), ("link", link_dev, beta_w)] {
            let width = runtime.map_or(0, DeviationRuntime::basis_dim);
            if width != beta.len() {
                return Err(format!(
                    "flex row: {label} has {} coefficients for {width} columns",
                    beta.len()
                ));
            }
        }
        let link_support = link_dev.map_or(Ok((f64::NAN, f64::NAN)), DeviationRuntime::support_interval)?;
        let mut row = Self {
            r: 2 + beta_h.len() + beta_w.len(),
            q: marginal.q,
            b,
            beta_h,
            beta_w,
            a,
            scale,
            z,
            marginal: [marginal.mu, marginal.mu1, marginal.mu2, marginal.mu3, marginal.mu4],
            loss: [0.0; 5],
            score_spans: Vec::with_capacity(Span::room(score_warp)),
            link_spans: Vec::with_capacity(Span::room(link_dev)),
            cells: Vec::with_capacity(Span::room(score_warp) + Span::room(link_dev)),
            law: Law::Nodes(Vec::new()),
            link_support: [link_support.0, link_support.1],
            observed_spans: [
                Span::at(score_warp, z)?,
                Span::at(link_dev, a + b * z)?,
            ],
        };
        match law {
            RowLaw::Finite(grid) => {
                let unit = CalibrationUnit::new(marginal.q);
                row.marginal = unit.marginal_stack();
                let mut nodes = Vec::with_capacity(grid.nodes.len());
                let mut h = [0.0; TERMS];
                let mut w = [0.0; TERMS];
                for (index, (node, node_weight)) in grid.pairs().enumerate() {
                    let u = a + b * node;
                    let score = Span::enter(&mut row.score_spans, score_warp, node)?;
                    let link = Span::enter(&mut row.link_spans, link_dev, u)?;
                    match row.cells.last_mut() {
                        Some(cell) if cell.score == score && cell.link == link => {
                            cell.terms.end = index + 1;
                        }
                        _ => {
                            h = row.score_spans[score].combine(beta_h);
                            w = row.link_spans[link].combine(beta_w);
                            row.cells.push(Cell {
                                score,
                                link,
                                terms: index..index + 1,
                            });
                        }
                    }
                    let x = node - row.score_spans[score].left;
                    let warp = horner(&h, x);
                    let mut t = [1.0; CURVED];
                    for m in 1..CURVED {
                        t[m] = t[m - 1] * x;
                    }
                    let eta = scale * (u + b * warp + horner(&w, u - row.link_spans[link].left));
                    nodes.push(Node {
                        z: node,
                        t,
                        eta,
                        density: node_weight * unit.density(eta),
                    });
                }
                row.law = Law::Nodes(nodes);
            }
            RowLaw::StandardNormal(cells) => {
                for (index, entry) in cells.iter().enumerate() {
                    let cell = entry.partition_cell.cell;
                    let inside = exact_kernel::interval_probe_point(cell.left, cell.right)?;
                    row.cells.push(Cell {
                        score: Span::enter(&mut row.score_spans, score_warp, inside)?,
                        link: Span::enter(&mut row.link_spans, link_dev, a + b * inside)?,
                        terms: index..index + 1,
                    });
                }
                row.law = Law::Moments(cells);
            }
        }
        let sign = 2.0 * y - 1.0;
        let [score, link] = &row.observed_spans;
        let u = a + b * z;
        let warp = horner(&score.combine(beta_h), z - score.left);
        let eta = scale * (u + b * warp + horner(&link.combine(beta_w), u - link.left));
        let stack = super::gradient_paths::signed_probit_neglog_unary_stack(sign * eta, weight);
        row.loss = [
            stack[0],
            sign * stack[1],
            stack[2],
            sign * stack[3],
            stack[4],
        ];
        Ok(row)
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

    /// The law of a cell of nodes.
    fn node_law<S: RowScalar>(
        &self,
        nodes: &[Node],
        b: S,
        cell: &CellPoint<S>,
        second: bool,
    ) -> CellLaw<S> {
        let mut law = CellLaw::zero();
        let link_left = S::constant(cell.link_left);
        for node in nodes {
            let Node { eta, density, t, .. } = node;
            let mut warp = cell.h[0];
            for m in 1..TERMS {
                warp += cell.h[m] * t[m];
            }
            let sigma = cell.offset + b * t[1];
            let index = (sigma + link_left + b * warp + horner(&cell.w, sigma)) * self.scale;
            let weight = index.compose([*density, -eta * density, (eta * eta - 1.0) * density])
                * self.scale;
            add_powers(&mut law.first, weight, sigma, t);
            if second {
                add_powers(&mut law.second, weight * index * self.scale, sigma, t);
            }
        }
        law
    }

    /// The standard normal on one of its partition cells.
    ///
    /// The cell holds its moments at the row's root. Off the root the index moves
    /// by `δ`, its seed part, and
    /// `φ(η + δ) = φ(η)·(1 − η·δ + (η² − 1)·δ²/2)` turns the moved moments into
    /// combinations of the held ones. An edge where `u` crosses a link knot `τ`
    /// sits at `z = (τ − a)/b` and moves with the row. The strip it sweeps is one
    /// midpoint step, exact because a third power of the seeds is zero.
    ///
    /// The link deviation is `C²` at its interior knots, so there the two cells'
    /// integrands agree at the edge. At an end of its support its slope drops to
    /// zero, and the edge's motion enters the second derivatives themselves.
    fn moment_law<S: RowScalar>(
        &self,
        entry: &CachedDenestedCellMoments,
        point: &RowPoint<S>,
        cell: &CellPoint<S>,
        second: bool,
    ) -> CellLaw<S> {
        let zero = S::constant(0.0);
        let one = S::constant(1.0);
        let (s, b) = (self.scale, point.b);
        // The index as a polynomial in `z`.
        let warp = through_affine(&cell.h, S::constant(-cell.score_left), one);
        let link = through_affine(&cell.w, point.a - S::constant(cell.link_left), b);
        let mut index: [S; TERMS] = std::array::from_fn(|k| warp[k] * b + link[k]);
        index[0] += point.a;
        index[1] += b;
        let index = index.map(|coefficient| coefficient * s);

        let mut factor = [zero; 2 * SQUARE_DEGREE + 1];
        factor[0] = one;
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
        let held: &[f64] = &entry.state.moments;
        let count = 1 + if second { HESSIAN_DEGREE } else { GRADIENT_DEGREE };
        let mut moments = [zero; HESSIAN_DEGREE + 1];
        for (k, moment) in moments[..count].iter_mut().enumerate() {
            let reach = SQUARE_DEGREE * S::ORDER;
            for (&factor, &held) in factor[..=reach].iter().zip(&held[k..=k + reach]) {
                *moment += factor * held;
            }
            *moment = *moment * (1.0 / std::f64::consts::TAU);
        }

        let mut law = CellLaw::zero();
        let partition = &entry.partition_cell;
        for (edge, sign) in [(partition.left_edge, -1.0_f64), (partition.right_edge, 1.0)] {
            let PartitionEdge::Crossing { tau } = edge else {
                continue;
            };
            let inverse_b = b.compose([
                1.0 / self.b,
                -1.0 / (self.b * self.b),
                2.0 / (self.b * self.b * self.b),
            ]);
            let z = (S::constant(tau) - point.a) * inverse_b;
            if S::ORDER > 0 {
                let swept = z.seeds();
                let middle = z - swept * 0.5_f64;
                let mut strip = swept * pair_density(middle, horner(&index, middle)) * sign;
                for moment in &mut moments[..count] {
                    *moment += strip;
                    strip = strip * middle;
                }
            }
            if second && self.link_support.contains(&tau) {
                let x = tau - cell.link_left;
                let mut slope = zero;
                for &next in slope_terms(&cell.w).iter().rev() {
                    slope = slope * x + next;
                }
                let term = slope * pair_density(z, horner(&index, z)) * inverse_b * (-sign * s);
                law.edges[0] += term;
                law.edges[1] += term * z;
                law.edges[2] += term * z * z;
            }
        }

        let first = std::array::from_fn(|k| moments[k] * s);
        law.first = local_powers(first, cell.score_left, cell.offset, b);
        if second {
            let by_index = std::array::from_fn(|k| {
                let mut sum = index[0] * moments[k];
                for (m, &index) in index.iter().enumerate().skip(1) {
                    sum += index * moments[k + m];
                }
                sum * (s * s)
            });
            law.second = local_powers(by_index, cell.score_left, cell.offset, b);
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
            let left = self.score_spans[cell.score].left;
            let link_left = self.link_spans[cell.link].left;
            let (score, link) = (&mut score[cell.score], &mut link[cell.link]);
            let (h, w) = (score.deviation, link.deviation);
            let local = CellPoint {
                h,
                w,
                score_left: left,
                link_left,
                offset: point.a + point.b * left - S::constant(link_left),
            };
            let CellLaw { first, second: curved, edges } = match &self.law {
                Law::Nodes(nodes) => {
                    self.node_law(&nodes[cell.terms.clone()], point.b, &local, second)
                }
                Law::Moments(cells) => {
                    self.moment_law(&cells[cell.terms.start], point, &local, second)
                }
            };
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
            out.aa += bend[0] - along_slope(&e_a, |n| with_a[n][0]) + edges[0];
            slope_a += bend[0] * left + bend[1] - a_b + edges[1];
            slope_slope += bend[0] * (left * left) + bend[1] * (2.0 * left) + bend[2]
                - (a_b * left + along_slope(&e_a, |n| with_b[n][1]) + over_h(&with_b[0]))
                + edges[2];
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
        let powers = |x: S| {
            let mut out = [one; TERMS];
            for m in 1..TERMS {
                out[m] = out[m - 1] * x;
            }
            out
        };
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
            let pairs: Vec<_> = chunk.iter().map(|column| (column, column)).collect();
            let jet = self.fourth_lanes::<LANES>(&pairs);
            for (sum, entry) in sum.iter_mut().zip(&jet.hessian) {
                *sum += entry.st.iter().sum::<f64>();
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
    ///
    /// A cell of the standard normal is one term whatever the order, so there the
    /// trace is `Σ_a ∂_{e_a}∂_{G e_a}` of the gradient over [`TwoSeed`]. A finite
    /// law pays every seed at each of its nodes, and this adjoint once.
    pub(super) fn third_trace(&self, gram: &[f64]) -> Array1<f64> {
        let r = self.r;
        let nodes = match &self.law {
            Law::Nodes(nodes) => nodes,
            Law::Moments(_) => return self.seeded_third_trace(gram),
        };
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
        let mut node_third = self.calibration_third_trace(nodes, &lifted);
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

    fn seeded_third_trace(&self, gram: &[f64]) -> Array1<f64> {
        let r = self.r;
        let mut trace = Array1::zeros(r);
        for start in (0..r).step_by(LANES) {
            let seed = |axis: usize| TwoSeed::<LANES> {
                v: 0.0,
                s: lanes(|l| if start + l == axis { 1.0 } else { 0.0 }),
                t: lanes(|l| gram.get((start + l) * r + axis).copied().unwrap_or(0.0)),
                st: [0.0; LANES],
            };
            let jet = self.derivatives(&self.point(seed, TwoSeed::constant(self.z)), false);
            for (trace, gradient) in trace.iter_mut().zip(&jet.gradient) {
                *trace += gradient.st.iter().sum::<f64>();
            }
        }
        trace
    }

    /// `F‴[LGLᵀ]` over the calibration's nodes, without the marginal's own term.
    fn calibration_third_trace(&self, nodes: &[Node], gram: &LiftedGram<'_>) -> ThirdTrace {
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
            let h = spans[0].combine(self.beta_h);
            let w = spans[1].combine(self.beta_w);
            for node in &nodes[cell.terms.clone()] {
                let t: [f64; TERMS] = std::array::from_fn(|m| node.t[m]);
                let sigma = power_derivatives(self.a + self.b * node.z - spans[1].left);
                let jet = IndexJet::new(node.z, self.b, dot_terms(&h, &t), &w, t, sigma);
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
        let t = power_derivatives(self.z - score.left)[0];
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

/// Where a standard-normal row's cell moments may already be: built for the row, or
/// in the certified families of its cells.
#[derive(Clone, Copy, Default)]
pub(super) struct CellMomentSource<'a> {
    pub(super) cells: Option<&'a [CachedDenestedCellMoments]>,
    pub(super) forest: Option<&'a CellFamilyForest>,
}

impl BernoulliMarginalSlopeExactEvalCache {
    /// Row `row`'s cell moments through `degree`, as far as this cache holds them.
    pub(super) fn cell_moments(&self, row: usize, degree: usize) -> CellMomentSource<'_> {
        let stored = [&self.row_cell_moments_d15, &self.row_cell_moments_d21]
            .into_iter()
            .filter_map(|bundle| bundle.get()?.as_ref().ok()?.as_ref());
        CellMomentSource {
            cells: self
                .row_cell_moments
                .iter()
                .chain(stored)
                .find_map(|bundle| bundle.row(row, degree)),
            forest: self.cell_family_forest.as_ref(),
        }
    }
}

impl BernoulliMarginalSlopeFamily {
    /// Read `row`'s lowering at its block states and solved intercept. Under the
    /// standard normal `read` may take cell moments through `degree`.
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
            cache.cell_moments(row, degree),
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
        moments: CellMomentSource<'_>,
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
        let grid = self.training_row_grid(row)?;
        let cells: Cow<'_, [CachedDenestedCellMoments]> = match &grid {
            Some(_) => Cow::default(),
            None => self.standard_normal_row_cells(row, a, b, beta_h, beta_w, moments, degree)?,
        };
        fn coefficients(beta: Option<&Array1<f64>>) -> Result<&[f64], String> {
            match beta {
                Some(beta) => beta
                    .as_slice()
                    .ok_or_else(|| "flex row: deviation coefficients are not contiguous".to_string()),
                None => Ok(&[]),
            }
        }
        let lowered = FlexRow::new(FlexRowInput {
            score_warp: self.score_warp.as_ref(),
            link_dev: self.link_dev.as_ref(),
            law: match &grid {
                Some(grid) => RowLaw::Finite(grid),
                None => RowLaw::StandardNormal(&cells),
            },
            marginal: self.marginal_link_map(q)?,
            b,
            beta_h: coefficients(beta_h)?,
            beta_w: coefficients(beta_w)?,
            a,
            scale: self.probit_frailty_scale(),
            z: self.z[row],
            y: self.y[row],
            weight: self.weights[row],
        })
        .map_err(|error| format!("row {row}: {error}"))?;
        Ok(read(&lowered))
    }

    /// Lower `row` into `scratch`: its objective, its gradient and, with
    /// `need_hessian`, its Hessian.
    pub(super) fn lower_flex_row(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        row_ctx: &BernoulliMarginalSlopeRowExactContext,
        moments: CellMomentSource<'_>,
        need_hessian: bool,
        scratch: &mut BernoulliMarginalSlopeFlexRowScratch,
    ) -> Result<f64, String> {
        self.lower_flex_row_at(
            row,
            block_states[0].eta[row],
            block_states[1].eta[row],
            self.score_beta(block_states)?,
            self.link_beta(block_states)?,
            row_ctx,
            moments,
            need_hessian,
            scratch,
        )
    }

    /// [`Self::lower_flex_row`] at explicit primaries.
    pub(super) fn lower_flex_row_at(
        &self,
        row: usize,
        q: f64,
        b: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        row_ctx: &BernoulliMarginalSlopeRowExactContext,
        moments: CellMomentSource<'_>,
        need_hessian: bool,
        scratch: &mut BernoulliMarginalSlopeFlexRowScratch,
    ) -> Result<f64, String> {
        let degree = if need_hessian { HESSIAN_DEGREE } else { GRADIENT_DEGREE };
        self.with_flex_row_at(row, q, b, beta_h, beta_w, row_ctx, moments, degree, |lowered| {
            let order2 = lowered.order2(need_hessian);
            scratch.grad.assign(&ndarray::ArrayView1::from(&order2.gradient));
            if need_hessian {
                for ((i, j), entry) in scratch.hess.indexed_iter_mut() {
                    *entry = order2.hessian[i.min(j) * lowered.r + i.max(j)];
                }
            }
            let slope = &order2.intercept_gradient;
            self.cache_row_intercept_predictor(row, row_ctx.intercept, q, b, beta_h, beta_w, slope);
            lowered.neglog()
        })
    }

    /// `row`'s partition cells with their moments through `degree`: the ones
    /// `moments` holds, else a certified family's, else evaluated here.
    fn standard_normal_row_cells<'c>(
        &self,
        row: usize,
        a: f64,
        b: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        moments: CellMomentSource<'c>,
        degree: usize,
    ) -> Result<Cow<'c, [CachedDenestedCellMoments]>, String> {
        if let Some(cells) = moments.cells {
            return Ok(Cow::Borrowed(cells));
        }
        self.denested_partition_cells(a, b, beta_h, beta_w)?
            .into_iter()
            .map(|partition_cell| {
                let cell = partition_cell.cell;
                let mut family = [0.0; HESSIAN_DEGREE + 1];
                let certified = degree <= HESSIAN_DEGREE
                    && cell.left.is_finite()
                    && cell.right.is_finite()
                    && moments.forest.is_some_and(|forest| {
                        let key = ComboKey::new(
                            partition_cell.score_span,
                            partition_cell.link_span,
                            partition_cell.left_edge,
                            partition_cell.right_edge,
                        );
                        forest.moments_into(row, key, a, b, &mut family).is_some()
                    });
                let state = if certified {
                    exact_kernel::CellDerivativeMomentState {
                        branch: exact_kernel::branch_cell(cell)?,
                        moments: exact_kernel::CellMomentVec::from_slice(&family),
                    }
                } else {
                    exact_kernel::evaluate_cell_derivative_moments_uncached(cell, degree)?
                };
                Ok(CachedDenestedCellMoments { partition_cell, state })
            })
            .collect::<Result<Vec<_>, String>>()
            .map(Cow::Owned)
    }
}

//! One FLEX row under a finite latent law: its negative log-likelihood and every
//! derivative the fit reads, from one lowering (gam#3290, gam#4564).
//!
//! In the row's primaries `x = (q, b, β_h, β_w)` the probit index at a score `z`
//! is
//!
//! ```text
//!     η(z; a, x) = s·(u + b·h(z) + w(u)),   u = a + b·z,
//!     h = Σ_k β_h,k·H_k,   w = Σ_k β_w,k·W_k,
//! ```
//!
//! the intercept `a(x)` solves `Σ_j ω_j Φ(η(z_j))/N = Φ(q)/N` over the law's
//! nodes in the row's calibration unit `N`, and the row's objective is
//! `ℓ(η(z_obs))`.
//!
//! # Where the width goes
//!
//! On one span every column of a deviation is one cubic in the span's local
//! coordinate, so a node reaches the score columns only through
//! `(1, t, t², t³)`, `t = z − left`, and the link columns only through
//! `(1, σ, σ², σ³)`, `σ = u − left`. A node therefore adds to sums whose size
//! does not depend on the deviations' widths, and each span's column table
//! carries those sums to the columns once per span. The width enters only
//! there and in the row's `r × r` finalizer.
//!
//! # One lowering, every order
//!
//! [`EmpiricalFlexRow::derivatives`] is the gradient and Hessian over a scalar
//! `S`. At `f64` it is the row's order two. At a truncated scalar seeded along
//! directions `d` of the primaries it is exact forward differentiation of that
//! same Hessian: [`OneSeed`] carries `∂³ℓ[d, ·, ·]` and [`TwoSeed`] carries
//! `∂⁴ℓ[d, d′, ·, ·]`, several directions at once. The third derivative traced
//! against a Gram matrix has its own adjoint,
//! [`EmpiricalFlexRow::third_trace`], because the outer gradient reads it for
//! every row and needs one vector rather than `r` contractions.

use super::DeviationRuntime;
use super::family::BernoulliMarginalSlopeFamily;
use super::hessian_paths::BernoulliMarginalSlopeRowExactContext;
use crate::latent_anchor::CalibrationUnit;
use gam_problem::ParameterBlockState;
use ndarray::{Array1, Array2};
use std::ops::{Add, AddAssign, Mul, Neg, Range, Sub};

/// Directions a seeded scalar carries at once.
const LANES: usize = 4;

/// A scalar of the row lowering: `f64`, or `f64` with nilpotent seed parts.
pub(super) trait RowScalar:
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
pub(super) struct OneSeed<const L: usize> {
    v: f64,
    d: [f64; L],
}

/// `v + ε·s[l] + δ·t[l] + εδ·st[l]` in each lane, `ε² = δ² = 0`: `L` mixed
/// second derivatives.
#[derive(Clone, Copy)]
pub(super) struct TwoSeed<const L: usize> {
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

/// One span of a deviation basis: column `k` is `Σ_m columns[m][k]·x^m` in the
/// local coordinate `x = value − left`. Past the support every column is the
/// constant it saturated at, so only `columns[0]` is read there. An absent
/// deviation is one flat span with no columns.
#[derive(Clone, Copy)]
struct Span<'a> {
    left: f64,
    columns: [&'a [f64]; 4],
    flat: bool,
}

impl<'a> Span<'a> {
    fn at(runtime: Option<&'a DeviationRuntime>, value: f64) -> Result<Self, String> {
        const EMPTY: &[f64] = &[];
        let Some(runtime) = runtime else {
            return Ok(Self {
                left: 0.0,
                columns: [EMPTY; 4],
                flat: true,
            });
        };
        let contiguous = || "deviation span tables are not contiguous".to_string();
        let (left_end, right_end) = runtime.support_interval()?;
        if value < left_end || value > right_end {
            let (left, saturated) = if value < left_end {
                (left_end, runtime.span_c0().row(0).to_slice())
            } else {
                (right_end, runtime.right_boundary_value_row.as_slice())
            };
            return Ok(Self {
                left,
                columns: [saturated.ok_or_else(contiguous)?, EMPTY, EMPTY, EMPTY],
                flat: true,
            });
        }
        let index = runtime.left_biased_span_index_for(value)?;
        let (left, _) = runtime.span_interval(index)?;
        let row = |table: &'a Array2<f64>| table.row(index).to_slice().ok_or_else(contiguous);
        Ok(Self {
            left,
            columns: [
                row(runtime.span_c0())?,
                row(runtime.span_c1())?,
                row(runtime.span_c2())?,
                row(runtime.span_c3())?,
            ],
            flat: false,
        })
    }

    /// The span holding `value`, reusing the last of `spans` when it is the same
    /// one: the nodes are visited in order, so a span's nodes are consecutive.
    fn intern(spans: &mut Vec<Self>, next: Self) -> usize {
        let same = |last: &Self| last.left == next.left && last.flat == next.flat;
        if !spans.last().is_some_and(same) {
            spans.push(next);
        }
        spans.len() - 1
    }

    fn powers(&self) -> Range<usize> {
        0..if self.flat { 1 } else { 4 }
    }

    /// The coefficients of `Σ_k β_k·column_k`.
    fn combine<S: RowScalar>(&self, beta: &[S]) -> [S; 4] {
        let mut out = [S::constant(0.0); 4];
        for m in self.powers() {
            for (&beta, &column) in beta.iter().zip(self.columns[m]) {
                out[m] += beta * column;
            }
        }
        out
    }

    /// `out_k += Σ_m column_k,m·sums_m`.
    #[inline]
    fn lift<S: RowScalar>(&self, sums: &[S; 4], out: &mut [S]) {
        for m in self.powers() {
            for (out, &column) in out.iter_mut().zip(self.columns[m]) {
                *out += sums[m] * column;
            }
        }
    }

    /// The columns' weights against a local power vector: `out_m = Σ_k
    /// column_k,m·row_k`, the transpose of [`Self::lift`].
    fn restrict(&self, row: &[f64]) -> [f64; 4] {
        let mut out = [0.0; 4];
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
    /// `t^m` on the node's score span, `m = 0..=6`.
    t: [f64; 7],
    eta: f64,
    /// `ω·φ(η)/N`.
    density: f64,
}

/// Consecutive nodes on one score span and one link span.
struct Cell {
    score: usize,
    link: usize,
    nodes: Range<usize>,
}

/// The primaries and what the lowering reads beside them, over a scalar.
pub(super) struct RowPoint<S> {
    q: S,
    b: S,
    beta_h: Vec<S>,
    beta_w: Vec<S>,
    a: S,
    z: S,
}

/// `∂` of the calibration `F(a, x) = Σ_j ω_j Φ(η_j)/N − Φ(q)/N`. `xx` holds the
/// upper triangle row-major at width `r`.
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

/// The gradient and Hessian (upper triangle, row-major at width `r`) of the
/// row's objective, with the intercept's own gradient.
pub(super) struct RowDerivatives<S> {
    pub(super) gradient: Vec<S>,
    pub(super) hessian: Vec<S>,
    pub(super) intercept_gradient: Vec<S>,
}

/// The node sums of one span, in its local powers. `first` weighs by the
/// density; the others are the second-order rows against `a`, against `b` and
/// against the span itself, whose entries depend on the powers' sum alone.
#[derive(Clone, Copy)]
struct SpanSums<S> {
    first: [S; 4],
    with_a: [S; 4],
    with_b: [S; 4],
    own: [S; 7],
}

impl<S: RowScalar> SpanSums<S> {
    fn zero() -> Self {
        let zero = S::constant(0.0);
        Self {
            first: [zero; 4],
            with_a: [zero; 4],
            with_b: [zero; 4],
            own: [zero; 7],
        }
    }
}

/// `x^m`'s first, second and third derivatives for `m = 0..=3`.
#[inline(always)]
fn power_derivatives(x: f64) -> [[f64; 4]; 4] {
    let x2 = x * x;
    [
        [1.0, x, x2, x2 * x],
        [0.0, 1.0, 2.0 * x, 3.0 * x2],
        [0.0, 0.0, 2.0, 6.0 * x],
        [0.0, 0.0, 0.0, 6.0],
    ]
}

#[inline(always)]
fn dot4(left: &[f64; 4], right: &[f64; 4]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2] + left[3] * right[3]
}

pub(super) struct EmpiricalFlexRow<'a> {
    r: usize,
    q: f64,
    b: f64,
    beta_h: &'a [f64],
    beta_w: &'a [f64],
    a: f64,
    scale: f64,
    z: f64,
    f_a: f64,
    /// `Φ(q)/N` and its `q`-derivatives.
    marginal: [f64; 5],
    /// `ℓ` and its derivatives in the observed index.
    loss: [f64; 5],
    score_spans: Vec<Span<'a>>,
    link_spans: Vec<Span<'a>>,
    cells: Vec<Cell>,
    nodes: Vec<Node>,
    observed_spans: [Span<'a>; 2],
}

/// The data an [`EmpiricalFlexRow`] is built from.
pub(super) struct EmpiricalFlexRowInput<'a> {
    pub(super) score_warp: Option<&'a DeviationRuntime>,
    pub(super) link_dev: Option<&'a DeviationRuntime>,
    pub(super) grid: &'a super::EmpiricalZGrid,
    /// The probit index of the row's marginal.
    pub(super) q: f64,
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

impl<'a> EmpiricalFlexRow<'a> {
    pub(super) fn new(input: EmpiricalFlexRowInput<'a>) -> Result<Self, String> {
        let EmpiricalFlexRowInput {
            score_warp,
            link_dev,
            grid,
            q,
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
                    "empirical flex row: {label} has {} coefficients for {width} columns",
                    beta.len()
                ));
            }
        }
        let unit = CalibrationUnit::new(q);
        let mut row = Self {
            r: 2 + beta_h.len() + beta_w.len(),
            q,
            b,
            beta_h,
            beta_w,
            a,
            scale,
            z,
            f_a: 0.0,
            marginal: unit.marginal_stack(),
            loss: [0.0; 5],
            score_spans: Vec::new(),
            link_spans: Vec::new(),
            cells: Vec::new(),
            nodes: Vec::with_capacity(grid.nodes.len()),
            observed_spans: [
                Span::at(score_warp, z)?,
                Span::at(link_dev, a + b * z)?,
            ],
        };
        let mut h = [0.0; 4];
        let mut w = [0.0; 4];
        for (index, (node, node_weight)) in grid.pairs().enumerate() {
            let u = a + b * node;
            let score = Span::intern(&mut row.score_spans, Span::at(score_warp, node)?);
            let link = Span::intern(&mut row.link_spans, Span::at(link_dev, u)?);
            match row.cells.last_mut() {
                Some(cell) if cell.score == score && cell.link == link => cell.nodes.end = index + 1,
                _ => {
                    h = row.score_spans[score].combine(beta_h);
                    w = row.link_spans[link].combine(beta_w);
                    row.cells.push(Cell {
                        score,
                        link,
                        nodes: index..index + 1,
                    });
                }
            }
            let x = node - row.score_spans[score].left;
            let (x2, x3) = (x * x, x * x * x);
            let t = [1.0, x, x2, x3, x2 * x2, x2 * x3, x3 * x3];
            let sigma = power_derivatives(u - row.link_spans[link].left);
            let eta = scale
                * (u + b * (h[0] + h[1] * t[1] + h[2] * t[2] + h[3] * t[3]) + dot4(&w, &sigma[0]));
            let density = node_weight * unit.density(eta);
            row.f_a += density * scale * (1.0 + dot4(&w, &sigma[1]));
            row.nodes.push(Node {
                z: node,
                t,
                eta,
                density,
            });
        }
        if !(row.f_a.is_finite() && row.f_a > 0.0) {
            return Err(format!(
                "empirical flex row: the calibration's intercept derivative is {}",
                row.f_a
            ));
        }
        let sign = 2.0 * y - 1.0;
        let eta = row.observed(&row.point(|_| 0.0, z)).eta;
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

    /// The row's primaries plus `seed(axis)`, with the intercept carried along
    /// the calibration.
    fn point<S: RowScalar>(&self, seed: impl Fn(usize) -> S, z: S) -> RowPoint<S> {
        let shifted = |axis: usize, value: f64| S::constant(value) + seed(axis);
        let mut point = RowPoint {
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
        };
        // Newton on the residual's seed parts with the value's own slope: each
        // pass makes one more seed order exact, and the value part is the root.
        for _ in 0..S::ORDER {
            let mut residual = -point.q.compose([self.marginal[0], self.marginal[1], self.marginal[2]]);
            self.for_each_index(&point, |node, index| {
                let Node { eta, density, .. } = *node;
                residual += index.eta.compose([0.0, density, -eta * density]);
            });
            point.a = point.a - residual.seeds() * (1.0 / self.f_a);
        }
        point
    }

    /// Visit every node with its index over the scalar.
    #[inline(always)]
    fn for_each_index<S: RowScalar>(
        &self,
        point: &RowPoint<S>,
        mut visit: impl FnMut(&Node, NodeIndex<S>),
    ) {
        let score: Vec<[S; 4]> = self
            .score_spans
            .iter()
            .map(|span| span.combine(&point.beta_h))
            .collect();
        let link: Vec<[S; 4]> = self
            .link_spans
            .iter()
            .map(|span| span.combine(&point.beta_w))
            .collect();
        for (cell_index, cell) in self.cells.iter().enumerate() {
            let h = &score[cell.score];
            let w = &link[cell.link];
            let left = S::constant(self.link_spans[cell.link].left);
            for node in &self.nodes[cell.nodes.clone()] {
                let warp = h[0] + h[1] * node.t[1] + h[2] * node.t[2] + h[3] * node.t[3];
                let u = point.a + point.b * node.z;
                let sigma = u - left;
                let sigma2 = sigma * sigma;
                let sigma3 = sigma2 * sigma;
                let link_value = w[0] + w[1] * sigma + w[2] * sigma2 + w[3] * sigma3;
                visit(
                    node,
                    NodeIndex {
                        eta: (u + point.b * warp + link_value) * self.scale,
                        warp,
                        slope: S::constant(1.0)
                            + w[1]
                            + w[2] * sigma * 2.0_f64
                            + w[3] * sigma2 * 3.0_f64,
                        curvature: w[2] * 2.0_f64 + w[3] * sigma * 6.0_f64,
                        sigma: [S::constant(1.0), sigma, sigma2, sigma3],
                        cell: cell_index,
                    },
                );
            }
        }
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
        let mut score = vec![SpanSums::<S>::zero(); self.score_spans.len()];
        let mut link = vec![SpanSums::<S>::zero(); self.link_spans.len()];
        // `Σ g·t^m·σ^n` per cell: a cell is one score span and one link span.
        let mut cross = vec![[[zero; 4]; 4]; self.cells.len()];
        let mut first_b = zero;
        let mut slope_slope = zero;
        let mut slope_a = zero;
        self.for_each_index(point, |node, index| {
            let Node {
                z, t, eta, density, ..
            } = *node;
            let density = index
                .eta
                .compose([density, -eta * density, (eta * eta - 1.0) * density])
                * self.scale;
            // `∂η/∂a = s·e_a` and `∂η/∂b = s·e_b`.
            let e_a = index.slope;
            let e_b = e_a * z + index.warp;
            out.a += density * e_a;
            first_b += density * e_b;
            let cell = &self.cells[index.cell];
            let score = &mut score[cell.score];
            let link = &mut link[cell.link];
            let density_sigma = [
                density,
                density * index.sigma[1],
                density * index.sigma[2],
                density * index.sigma[3],
            ];
            for m in 0..4 {
                score.first[m] += density * t[m];
                link.first[m] += density_sigma[m];
            }
            if !second {
                return;
            }
            // The second derivative of a node's term is `d·(η″ − η·η′η′ᵀ)`.
            let g = density * index.eta * self.scale;
            let g_a = g * e_a;
            let g_b = g * e_b;
            let bend = density * index.curvature;
            out.aa += bend - g_a * e_a;
            slope_a += bend * z - g_a * e_b;
            slope_slope += bend * (z * z) - g_b * e_b;
            for m in 0..4 {
                score.with_a[m] += g_a * -t[m];
                score.with_b[m] += g_b * -t[m];
            }
            for (own, &power) in score.own.iter_mut().zip(&t) {
                *own += g * power;
            }
            // `∂σ^m/∂u = m·σ^{m−1}`.
            let steepen = [
                zero,
                density_sigma[0],
                density_sigma[1] * 2.0_f64,
                density_sigma[2] * 3.0_f64,
            ];
            for m in 0..4 {
                link.with_a[m] += steepen[m] - g_a * index.sigma[m];
                link.with_b[m] += steepen[m] * z - g_b * index.sigma[m];
            }
            let g1 = g * index.sigma[1];
            let g2 = g * index.sigma[2];
            let g3 = g * index.sigma[3];
            let powers = [
                g,
                g1,
                g2,
                g3,
                g2 * index.sigma[2],
                g3 * index.sigma[2],
                g3 * index.sigma[3],
            ];
            for (own, power) in link.own.iter_mut().zip(powers) {
                *own += power;
            }
            if p_h > 0 && p_w > 0 {
                let cross = &mut cross[index.cell];
                for m in 0..4 {
                    for n in 0..4 {
                        cross[m][n] += powers[n] * t[m];
                    }
                }
            }
        });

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
            if p_h > 0 && p_w > 0 {
                let mut rows = vec![zero; 4 * p_w];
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
        let (t2, sigma2) = (t * t, sigma * sigma);
        let t = [one, t, t2, t2 * t];
        let sigma = [one, sigma, sigma2, sigma2 * sigma];
        let steepen = [zero, one, sigma[1] * 2.0_f64, sigma2 * 3.0_f64];
        let (warp, bent) = (score.combine(&point.beta_h), link.combine(&point.beta_w));
        let sum = |left: &[S; 4], right: &[S; 4]| {
            left[0] * right[0] + left[1] * right[1] + left[2] * right[2] + left[3] * right[3]
        };
        let warp = sum(&warp, &t);
        let slope = one + sum(&bent, &steepen);
        let curvature = bent[2] * 2.0_f64 + bent[3] * sigma[1] * 6.0_f64;
        let s = self.scale;
        let scaled = |powers: &[S; 4], factor: S| powers.map(|power| power * factor * s);
        let mut out = ObservedJet {
            eta: (u + point.b * warp + sum(&bent, &sigma)) * s,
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
        let f_a = self.f_a;
        let inverse = calibration
            .a
            .compose([1.0 / f_a, -1.0 / (f_a * f_a), 2.0 / (f_a * f_a * f_a)]);
        let a_x: Vec<S> = calibration.x.iter().map(|&f| -(f * inverse)).collect();
        let eta_x: Vec<S> = a_x
            .iter()
            .zip(&observed.x)
            .map(|(&a, &x)| observed.a * a + x)
            .collect();
        let first = observed.eta.compose([l1, l2, l3]);
        let gradient = eta_x.iter().map(|&eta| first * eta).collect();
        let mut hessian = Vec::new();
        if second {
            // `ℓ″·η_xη_xᵀ + ℓ′·η_xx` with the intercept's own second derivative
            // `a_xx = −(F_xx + F_xa·a_xᵀ + a_x·F_axᵀ + F_aa·a_x·a_xᵀ)/F_a`
            // substituted, so each pair reads it once.
            let bend = observed.eta.compose([l2, l3, l4]);
            let carried = -(first * observed.a * inverse);
            let along_a: Vec<S> = (0..r)
                .map(|i| {
                    carried * (calibration.ax[i] + calibration.aa * a_x[i] * 0.5_f64)
                        + first * (observed.ax[i] + observed.aa * a_x[i] * 0.5_f64)
                })
                .collect();
            hessian = vec![S::constant(0.0); r * r];
            for i in 0..r {
                let (curved, along, a_i) = (bend * eta_x[i], along_a[i], a_x[i]);
                let row = i * r;
                for j in i..r {
                    hessian[row + j] = carried * calibration.xx[row + j]
                        + along * a_x[j]
                        + a_i * along_a[j]
                        + curved * eta_x[j];
                }
            }
            for j in 1..r {
                hessian[r + j] += first * observed.bx[j];
            }
        }
        RowDerivatives {
            gradient,
            hessian,
            intercept_gradient: a_x,
        }
    }

    /// The row's gradient and Hessian.
    pub(super) fn order2(&self, need_hessian: bool) -> RowDerivatives<f64> {
        self.derivatives(&self.point(|_| 0.0, self.z), need_hessian)
    }

    /// `d(−∇ℓ)/dz_obs` at the row's fixed calibration.
    pub(super) fn score_sensitivity(&self) -> Vec<f64> {
        let z = OneSeed::<1> {
            v: self.z,
            d: [1.0],
        };
        self.derivatives(&self.point(|_| OneSeed::constant(0.0), z), false)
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
    pub(super) fn third_trace(&self, gram: &[f64]) -> Array1<f64> {
        let r = self.r;
        let [_, l1, l2, l3, _] = self.loss;
        let point = self.point(|_| 0.0, self.z);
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
        let mut score = vec![[0.0; 4]; self.score_spans.len()];
        let mut link = vec![[0.0; 4]; self.link_spans.len()];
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
            for node in &self.nodes[cell.nodes.clone()] {
                let t = [node.t[0], node.t[1], node.t[2], node.t[3]];
                let sigma = power_derivatives(self.a + self.b * node.z - spans[1].left);
                let jet = IndexJet::new(node.z, self.b, dot4(&h, &t), &w, t, sigma);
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
        let warp = dot4(&score.combine(self.beta_h), &t);
        let jet = IndexJet::new(self.z, self.b, warp, &link.combine(self.beta_w), t, sigma);
        let (_, turned) = local.apply(&jet);
        let (mut score_sums, mut link_sums) = ([0.0; 4], [0.0; 4]);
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

/// The index at one node over the scalar, before the density: `slope` is
/// `1 + w′(u)`, `curvature` is `w″(u)` and `warp` is `h(z)`.
struct NodeIndex<S> {
    eta: S,
    warp: S,
    slope: S,
    curvature: S,
    sigma: [S; 4],
    /// The node's cell.
    cell: usize,
}

/// `out[start + k, start + l] −= Σ_mn column_k,m·sums[m + n]·column_l,n` over
/// `k ≤ l`.
fn lift_gram<S: RowScalar>(span: &Span<'_>, sums: &[S; 7], start: usize, r: usize, out: &mut [S]) {
    let width = span.columns[0].len();
    let mut rows = vec![S::constant(0.0); width];
    for m in span.powers() {
        rows.fill(S::constant(0.0));
        span.lift(&[sums[m], sums[m + 1], sums[m + 2], sums[m + 3]], &mut rows);
        for (k, &column) in span.columns[m].iter().enumerate() {
            if column != 0.0 {
                let row = (start + k) * r + start;
                for (out, &value) in out[row + k..row + width].iter_mut().zip(&rows[k..]) {
                    *out += value * -column;
                }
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
    a_score: [f64; 4],
    b_score: [f64; 4],
    a_link: [f64; 4],
    b_link: [f64; 4],
    score: [[f64; 4]; 4],
    link: [[f64; 4]; 4],
    /// `score_link[m][n]` pairs `t^m` with `σ^n`.
    score_link: [[f64; 4]; 4],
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
            self.score = [[0.0; 4]; 4];
            self.half.clear();
            self.half.resize(4 * w.len(), 0.0);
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
            self.link = [[0.0; 4]; 4];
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
            for m in 0..4 {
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
                + dot4(&self.a_score, &jet.score)
                + dot4(&self.a_link, &jet.sigma[0]),
            b: self.ab * jet.a
                + self.bb * jet.b
                + dot4(&self.b_score, &jet.score)
                + dot4(&self.b_link, &jet.sigma[0]),
            score: lanes(|m| {
                self.a_score[m] * jet.a
                    + self.b_score[m] * jet.b
                    + dot4(&self.score[m], &jet.score)
                    + dot4(&self.score_link[m], &jet.sigma[0])
            }),
            link: lanes(|n| {
                self.a_link[n] * jet.a
                    + self.b_link[n] * jet.b
                    + (0..4).map(|m| self.score_link[m][n] * jet.score[m]).sum::<f64>()
                    + dot4(&self.link[n], &jet.sigma[0])
            }),
        };
        let square = turned.a * jet.a
            + turned.b * jet.b
            + dot4(&turned.score, &jet.score)
            + dot4(&turned.link, &jet.sigma[0]);
        (square, turned)
    }

    /// `G` against the direction `u = a + b·z` in both slots.
    #[inline]
    fn index_index(&self, z: f64) -> f64 {
        self.aa + z * (2.0 * self.ab + z * self.bb)
    }

    /// `G` against `u` in one slot and `Σ_m c_m·σ^m` in the other.
    #[inline]
    fn index_link(&self, z: f64, powers: &[f64; 4]) -> f64 {
        dot4(&self.a_link, powers) + z * dot4(&self.b_link, powers)
    }

    /// `⟨G, ζ′⟩` for the index's second derivative `ζ′`.
    #[inline]
    fn second_trace(&self, jet: &IndexJet) -> f64 {
        jet.bend * self.index_index(jet.z)
            + 2.0 * dot4(&self.b_score, &jet.t)
            + 2.0 * self.index_link(jet.z, &jet.sigma[1])
    }
}

struct LocalVector {
    a: f64,
    b: f64,
    score: [f64; 4],
    link: [f64; 4],
}

/// The unscaled index `u + b·h(z) + w(u)` at one score, in the coordinates
/// `(a, b, t^m, σ^m)`: its gradient is `(a, b, score, sigma[0])`.
struct IndexJet {
    z: f64,
    a: f64,
    b: f64,
    t: [f64; 4],
    /// `b·t^m`.
    score: [f64; 4],
    /// `σ^m` and its first three derivatives.
    sigma: [[f64; 4]; 4],
    /// `w″(u)` and `w‴(u)`.
    bend: f64,
    twist: f64,
}

impl IndexJet {
    #[inline]
    fn new(z: f64, b: f64, warp: f64, w: &[f64; 4], t: [f64; 4], sigma: [[f64; 4]; 4]) -> Self {
        let a = 1.0 + dot4(w, &sigma[1]);
        Self {
            z,
            a,
            b: z * a + warp,
            t,
            score: t.map(|power| b * power),
            sigma,
            bend: dot4(w, &sigma[2]),
            twist: dot4(w, &sigma[3]),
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
        out_score: &mut [f64; 4],
        out_link: &mut [f64; 4],
    ) {
        let z = self.z;
        let along_u = turned.a + z * turned.b;
        let index_index = gram.index_index(z);
        let through_u = c1 * (self.bend * along_u + dot4(&self.sigma[1], &turned.link))
            + c2 * (self.twist * index_index + 2.0 * gram.index_link(z, &self.sigma[2]));
        *out_a += c0 * self.a + through_u;
        *out_b += c0 * self.b + z * through_u + c1 * dot4(&self.t, &turned.score);
        for m in 0..4 {
            out_score[m] += c0 * self.score[m] + c1 * turned.b * self.t[m];
            out_link[m] += c0 * self.sigma[0][m]
                + c1 * along_u * self.sigma[1][m]
                + c2 * index_index * self.sigma[2][m];
        }
    }
}

impl BernoulliMarginalSlopeFamily {
    /// Read `row`'s lowering at its block states and solved intercept, or `None`
    /// where the row's latent law is not a finite one.
    pub(super) fn with_empirical_flex_row<T>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        row_ctx: &BernoulliMarginalSlopeRowExactContext,
        read: impl FnOnce(&EmpiricalFlexRow<'_>) -> T,
    ) -> Result<Option<T>, String> {
        self.with_empirical_flex_row_at(
            row,
            block_states[0].eta[row],
            block_states[1].eta[row],
            self.score_beta(block_states)?,
            self.link_beta(block_states)?,
            row_ctx,
            read,
        )
    }

    /// [`Self::with_empirical_flex_row`] at explicit primaries.
    pub(super) fn with_empirical_flex_row_at<T>(
        &self,
        row: usize,
        q: f64,
        b: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        row_ctx: &BernoulliMarginalSlopeRowExactContext,
        read: impl FnOnce(&EmpiricalFlexRow<'_>) -> T,
    ) -> Result<Option<T>, String> {
        let Some(grid) = self.training_row_grid(row)? else {
            return Ok(None);
        };
        if !row_ctx.intercept.is_finite() {
            return Err(format!("empirical flex row {row}: the intercept is not finite"));
        }
        let coefficients = |beta: Option<&'_ Array1<f64>>| -> Vec<f64> {
            beta.map_or_else(Vec::new, |values| values.to_vec())
        };
        let (beta_h, beta_w) = (coefficients(beta_h), coefficients(beta_w));
        let lowered = EmpiricalFlexRow::new(EmpiricalFlexRowInput {
            score_warp: self.score_warp.as_ref(),
            link_dev: self.link_dev.as_ref(),
            grid: &grid,
            q: self.marginal_link_map(q)?.q,
            b,
            beta_h: &beta_h,
            beta_w: &beta_w,
            a: row_ctx.intercept,
            scale: self.probit_frailty_scale(),
            z: self.z[row],
            y: self.y[row],
            weight: self.weights[row],
        })
        .map_err(|error| format!("row {row}: {error}"))?;
        Ok(Some(read(&lowered)))
    }
}

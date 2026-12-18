//! The posterior of a smooth with a shape under the prior "the nearest curve of that shape".
//!
//! A Gaussian truncated to the increasing curves puts no mass on a curve with a flat stretch: every
//! step is positive with probability one, and many small positive steps add up. Its band misses
//! the flat part of such a curve (gam#4633). This law gives a flat stretch a probability.
//!
//! # The law
//!
//! Let `v ~ N(0, S⁻¹)` be the coefficients of the smooth without its shape, under the prior its
//! penalty stands for. The curve the data see has the coefficients
//!
//! ```text
//! u = argmin (u − v)ᵀM(u − v)   over   u_j ≥ 0, j bounded,
//! ```
//!
//! where `uᵀMu` is the mean square of the curve. So `u` is the curve of that shape nearest to
//! `v`. With `G` and `h` the information the data hold about these coefficients, the others
//! integrated out, the posterior of `v` is
//!
//! ```text
//! log π(v) = −½·vᵀSv − ½·uᵀGu + hᵀu.
//! ```
//!
//! With the other coefficients `r` the data hold the precision `H_rr` on them, so given the curve they
//! are normal about a line in `u`. That is the decomposition of the parent module with `u` for the
//! constraint normals, and only the law of `u` is another one.
//!
//! # Uncertain strengths
//!
//! The strengths of the penalties are estimated. In the fit without the shape that turns the
//! covariance `Σ` of `v` into another one, `Σ'`, which can be smaller in some directions. The curve
//! then is the one nearest to `v̄ + K·(v − v̄)`, with `v̄` the posterior mean of `v` and `K` the
//! symmetric matrix with `K·Σ·K = Σ'`. It keeps its shape and its flat stretches, and where nothing
//! is held this is the law without the shape. The shape itself does not weigh the strengths again.
//!
//! # Drawing from it
//!
//! Let `w_j = u_j` where a coefficient is free, and `w_j = (M(v − u))_j ≤ 0` where it is held. Then
//! `v = u + M⁻¹·(w on the held ones)`, `v` and `w` determine each other, and on one set `J` of held
//! coefficients `w` is normal, cut off where a coefficient changes over. `|∂v/∂w| = det (M⁻¹)_JJ`
//! weighs the sets against each other.
//!
//! The data say nothing about how far `v` lies beyond the shape. A held `w_j` spreads as far as the
//! penalty lets it, a free one only as far as the data do. A round has three steps, and each of them
//! alone keeps the posterior:
//!
//! - an elliptical slice step (Murray, Adams and MacKay 2010) about the fit without the shape. That
//!   fit is a normal, and `π` is it times `exp(q(v) − q(u))` with `q(x) = ½·xᵀGx − hᵀx`. The step
//!   moves all coefficients at once, and draws independently where nothing is held,
//! - a draw of every `w_j` given the others, which is a half normal on each side of zero,
//! - an elliptical slice step about the normal law on the present set `J`, within that set.
//!
//! With the first step alone, chains creep where data contradict the shape: its steps are as short as
//! the data make the free fit, and `v` has all the room of the penalty to cross. With the second
//! alone they creep on a flat curve, where the next coefficient takes over what one gives up.
//!
//! Independent chains say how well the moments are known.

use super::ConstrainedPosteriorCorrection;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::matrix::symmetrize_in_place;
use gam_linalg::utils::splitmix64;
use gam_math::probability::{
    normal_logsf, standard_normal_quantile, standard_normal_quantile_from_log_cdf,
};
use gam_problem::LinearInequalityConstraints;
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate, s};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use std::sync::Mutex;

/// Independent chains. The spread of their means has one degree of freedom fewer.
pub(super) const CHAINS: usize = 32;

/// Rounds from one node of a chain to the next.
const ROUNDS_PER_NODE: usize = 10;

/// Nodes of a chain before it counts, and those before the first look at the error.
const SETTLING_NODES: usize = 32;
const FIRST_NODES: usize = 32;

/// Nodes of one chain past which the law is refused.
const MAXIMUM_NODES: usize = 1 << 14;

/// A slice this short, in radians, has closed in on the point it started from. Its weight, computed
/// again, can lie below the level by its rounding.
const SMALLEST_SLICE: f64 = 1e-12;

/// The part of the largest coefficient by which one may be on the wrong side of zero in the nearest
/// curve. Rounding could otherwise move it back and forth.
const SETTLED: f64 = 1e-10;

/// Exchanges past which no nearest curve is found. They end by themselves, usually after a few.
const MAXIMUM_EXCHANGES: usize = 1 << 14;

/// Standard error of the posterior mean along a direction, over the posterior standard deviation
/// there. It moves neither end of an interval by more than two hundredths of its half-width.
const MEAN_STANDARD_ERROR: f64 = 0.02;

/// A direction in which the law keeps less than this part of the variance of the free fit is
/// judged against that part.
const RESOLVED_VARIANCE: f64 = 0.01;

static LOOK: std::sync::LazyLock<[Option<f64>; 4]> = std::sync::LazyLock::new(|| {
    ["ISO_OLD", "ISO_SEED", "ISO_ERROR", "ISO_NODES"]
        .map(|name| std::env::var(name).ok().and_then(|value| value.parse().ok()))
});

/// A square matrix by rows.
struct Square {
    side: usize,
    entries: Vec<f64>,
}

impl Square {
    fn of(matrix: &Array2<f64>) -> Self {
        Self { side: matrix.nrows(), entries: matrix.iter().copied().collect() }
    }

    fn row(&self, index: usize) -> &[f64] {
        &self.entries[index * self.side..(index + 1) * self.side]
    }

    fn times(&self, vector: &[f64], out: &mut [f64]) {
        for (index, value) in out.iter_mut().enumerate() {
            *value = dot(self.row(index), vector);
        }
    }

    /// A draw from the normal about zero whose covariance has this root.
    fn draw(&self, random: &mut u64) -> Result<Vec<f64>, String> {
        let mut value = vec![0.0; self.side];
        self.times(&standard_normals(random, self.side)?, &mut value);
        Ok(value)
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn add_scaled(to: &mut [f64], factor: f64, from: &[f64]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to += factor * from;
    }
}

/// Sweep the symmetric `table` on coordinate `k`. A second sweep undoes the first.
///
/// Swept on the free coordinates `F`, the table of `M` holds `−M_FF⁻¹` on them, `M_FF⁻¹M_FJ` between
/// them and the held ones `J`, and the Schur complement of `M_FF` on `J`.
fn sweep(table: &mut [f64], side: usize, k: usize) {
    let pivot = table[k * side + k];
    // The formulas of a second sweep give row and column `k` the other sign.
    let sign = pivot.signum();
    for i in (0..side).filter(|&i| i != k) {
        let factor = table[i * side + k] / pivot;
        for j in (0..side).filter(|&j| j != k) {
            table[i * side + j] -= factor * table[k * side + j];
        }
        table[i * side + k] = sign * factor;
    }
    for j in (0..side).filter(|&j| j != k) {
        table[k * side + j] *= sign / pivot;
    }
    table[k * side + k] = -1.0 / pivot;
}

/// The curve nearest to a point `v`, with the table of the metric swept on the free coefficients.
#[derive(Clone)]
struct Nearest {
    /// `u_j` of a free coefficient, and `(M(v − u))_j ≤ 0` of a held one.
    values: Vec<f64>,
    free: Vec<bool>,
    table: Vec<f64>,
}

impl Nearest {
    /// The table for the present free coefficients, computed anew: every sweep adds rounding.
    fn renew_table(&mut self, metric: &Square) {
        self.table.clone_from(&metric.entries);
        for k in (0..metric.side).filter(|&k| self.free[k]) {
            sweep(&mut self.table, metric.side, k);
        }
    }

    /// Hold coefficient `k`, or free it, with `v` where it is.
    fn change_side(&mut self, k: usize) {
        let side = self.free.len();
        let pivot = self.table[k * side + k];
        let moved = self.values[k] / pivot;
        for i in (0..side).filter(|&i| i != k) {
            self.values[i] -= self.table[i * side + k] * moved;
        }
        self.values[k] = pivot.signum() * moved;
        sweep(&mut self.table, side, k);
        self.free[k] = !self.free[k];
    }

    /// `u`.
    fn curve(&self) -> Vec<f64> {
        let sides = self.values.iter().zip(&self.free);
        sides.map(|(&value, &free)| if free { value } else { 0.0 }).collect()
    }
}

/// A point on the ellipse about `center` through `from` and `across`, as near to `from` as it takes
/// until `accepts` agrees. `None` where nothing but `from` itself is left.
fn on_ellipse(
    random: &mut u64,
    center: &[f64],
    from: &[f64],
    across: &[f64],
    mut accepts: impl FnMut(&[f64]) -> Result<bool, String>,
) -> Result<Option<Vec<f64>>, String> {
    let mut angle = TAU * uniform(random);
    let (mut low, mut high) = (angle - TAU, angle);
    while high - low > SMALLEST_SLICE {
        let (sine, cosine) = angle.sin_cos();
        let sides = center.iter().zip(from).zip(across);
        let point: Vec<f64> = sides
            .map(|((center, from), across)| center + (from - center) * cosine + across * sine)
            .collect();
        if accepts(&point)? {
            return Ok(Some(point));
        }
        *(if angle < 0.0 { &mut low } else { &mut high }) = angle;
        angle = low + (high - low) * uniform(random);
    }
    Ok(None)
}

/// A uniform number inside `(0, 1)`.
fn uniform(random: &mut u64) -> f64 {
    ((splitmix64(random) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
}

/// `count` independent standard normals.
fn standard_normals(random: &mut u64, count: usize) -> Result<Vec<f64>, String> {
    (0..count).map(|_| standard_normal_quantile(uniform(random))).collect()
}

/// The law in units of the free fit's standard deviations.
struct ScaledLaw {
    bounded: Vec<bool>,
    metric: Square,
    data: Square,
    score: Vec<f64>,
    /// The free fit: its mean, and the lower Cholesky factor of its covariance.
    center: Vec<f64>,
    factor: Square,
    /// `M⁻¹`.
    lift: Square,
    /// The precision of `w` between two free coefficients, between a free row and a held column, and
    /// between two held ones: `S + G`, `S·M⁻¹` and `M⁻¹·S·M⁻¹`.
    open: Square,
    across: Square,
    held: Square,
}

impl ScaledLaw {
    /// `w` at `v`, with the sides as they are.
    fn express(&self, v: &[f64], at: &mut Nearest) {
        let side = self.bounded.len();
        let mut pull = vec![0.0; side];
        self.metric.times(v, &mut pull);
        for (i, value) in at.values.iter_mut().enumerate() {
            let row = &at.table[i * side..(i + 1) * side];
            let through: f64 = (0..side).filter(|&k| at.free[k]).map(|k| row[k] * pull[k]).sum();
            *value = if at.free[i] { -through } else { pull[i] - through };
        }
    }

    /// The coefficients on the wrong side by more than `settled`.
    fn wrong(&self, at: &Nearest, settled: f64) -> Vec<usize> {
        let beyond = |k: usize| if at.free[k] { -at.values[k] } else { at.values[k] };
        (0..self.bounded.len()).filter(|&k| self.bounded[k] && beyond(k) > settled).collect()
    }

    /// Take `at` from any other point to `v`. All coefficients on the wrong side change over at once
    /// while they get fewer, and else only the first one (Murty's rule), which cannot go in circles
    /// but can take exponentially many exchanges.
    fn place(&self, v: &[f64], at: &mut Nearest) -> Result<(), String> {
        self.express(v, at);
        let settled = SETTLED * v.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        let mut fewest = usize::MAX;
        for _ in 0..MAXIMUM_EXCHANGES {
            let mut wrong = self.wrong(at, settled);
            if wrong.is_empty() {
                let sides = at.values.iter_mut().zip(&at.free).zip(&self.bounded);
                for ((value, &free), _) in sides.filter(|&(_, &bounded)| bounded) {
                    *value = if free { value.max(0.0) } else { value.min(0.0) };
                }
                return Ok(());
            }
            if wrong.len() < fewest {
                fewest = wrong.len();
            } else {
                wrong.truncate(1);
            }
            wrong.into_iter().for_each(|k| at.change_side(k));
        }
        Err(format!("no nearest curve of the shape after {MAXIMUM_EXCHANGES} exchanges"))
    }

    /// `v` from `w`.
    fn point(&self, at: &Nearest) -> Vec<f64> {
        let mut v = at.curve();
        for k in (0..v.len()).filter(|&k| !at.free[k]) {
            add_scaled(&mut v, at.values[k], self.lift.row(k));
        }
        v
    }

    /// The precision of `w` between coefficient `k`, free or not, and `l`.
    fn precision(&self, k: usize, k_free: bool, l: usize, l_free: bool) -> f64 {
        match (k_free, l_free) {
            (true, true) => self.open.row(k)[l],
            (true, false) => self.across.row(k)[l],
            (false, true) => self.across.row(l)[k],
            (false, false) => self.held.row(k)[l],
        }
    }

    /// `q(v) − q(u)`. It is exactly zero where nothing is held, not the rounding of a difference.
    fn log_weight(&self, v: &[f64], at: &Nearest) -> f64 {
        if at.free.iter().all(|&free| free) {
            return 0.0;
        }
        let curve = at.curve();
        let gap: Vec<f64> = v.iter().zip(&curve).map(|(v, u)| v - u).collect();
        let (mut slope, mut bend) = (vec![0.0; gap.len()], vec![0.0; gap.len()]);
        self.data.times(&curve, &mut slope);
        self.data.times(&gap, &mut bend);
        dot(&gap, &slope) - dot(&gap, &self.score) + 0.5 * dot(&gap, &bend)
    }

    /// A chain that starts at a draw from the free fit and has settled.
    fn start(&self, mut random: u64) -> Result<Chain, String> {
        let side = self.bounded.len();
        let mut v = self.center.clone();
        add_scaled(&mut v, 1.0, &self.factor.draw(&mut random)?);
        let table = self.metric.entries.clone();
        let mut at = Nearest { values: vec![0.0; side], free: vec![true; side], table };
        at.renew_table(&self.metric);
        self.place(&v, &mut at)?;
        let mut chain = Chain { v, at, random, free: Vec::new(), nodes: Vec::new() };
        for _ in 0..SETTLING_NODES {
            self.advance(&mut chain)?;
        }
        Ok(chain)
    }

    /// An elliptical slice step about the free fit.
    fn slice(&self, chain: &mut Chain) -> Result<(), String> {
        let across = self.factor.draw(&mut chain.random)?;
        let level = self.log_weight(&chain.v, &chain.at) + uniform(&mut chain.random).ln();
        let mut next = chain.at.clone();
        let moved = on_ellipse(&mut chain.random, &self.center, &chain.v, &across, |v| {
            self.place(v, &mut next)?;
            Ok(self.log_weight(v, &next) > level)
        })?;
        if let Some(v) = moved {
            (chain.v, chain.at) = (v, next);
        }
        Ok(())
    }

    /// Draw each `w_k` given the others.
    fn draw_each(&self, at: &mut Nearest, random: &mut u64) -> Result<(), String> {
        let side = self.bounded.len();
        for k in 0..side {
            // `b/√p` and `√p` of the density `exp(−½·p·w² + b·w)`, for a free `k` and a held one.
            let [open, held] = [true, false].map(|own| {
                let others = (0..side).filter(|&l| l != k);
                let pull: f64 =
                    others.map(|l| self.precision(k, own, l, at.free[l]) * at.values[l]).sum();
                let score = if own { self.score[k] } else { 0.0 };
                let root = self.precision(k, own, k, own).sqrt();
                ((score - pull) / root, root)
            });
            if !self.bounded[k] {
                at.values[k] = (open.0 + standard_normal_quantile(uniform(random))?) / open.1;
                continue;
            }
            let held = (-held.0, held.1);
            // `ln ∫ exp(−½·p·w² + b·w) dw` over the half line, less `½·ln 2π`.
            let mass = |(a, root): (f64, f64)| 0.5 * a * a + normal_logsf(-a) - root.ln();
            // `det (M⁻¹)_JJ` with `k` held, over the one with `k` free.
            let pivot = at.table[k * side + k];
            let volume = if at.free[k] { -pivot } else { pivot.recip() };
            let free = uniform(random) * (1.0 + (mass(held) + volume.ln() - mass(open)).exp()) < 1.0;
            let (a, root) = if free { open } else { held };
            // A normal about `a` of unit variance, cut off at zero: `a − z` with `z ≤ a`.
            let below = uniform(random).ln() + normal_logsf(-a);
            let size = (a - standard_normal_quantile_from_log_cdf(below)?).max(0.0) / root;
            if free != at.free[k] {
                sweep(&mut at.table, side, k);
                at.free[k] = free;
            }
            at.values[k] = if free { size } else { -size };
        }
        Ok(())
    }

    /// An elliptical slice step about the normal law of `w` on the present sides, which it keeps.
    fn slice_within(&self, at: &mut Nearest, random: &mut u64) -> Result<(), String> {
        let side = self.bounded.len();
        let free = &at.free;
        let precision =
            Array2::from_shape_fn((side, side), |(k, l)| self.precision(k, free[k], l, free[l]));
        let factor = precision
            .cholesky(faer::Side::Lower)
            .map_err(|_| "the law of the held coefficients of a shaped smooth is singular")?;
        let score = Array1::from_shape_fn(side, |k| if free[k] { self.score[k] } else { 0.0 });
        let center = factor.solvevec(&score).to_vec();
        // `L⁻ᵀz`.
        let root = factor.lower_triangular();
        let mut across = standard_normals(random, side)?;
        for k in (0..side).rev() {
            let known: f64 = (k + 1..side).map(|l| root[[l, k]] * across[l]).sum();
            across[k] = (across[k] - known) / root[[k, k]];
        }
        let moved = on_ellipse(random, &center, &at.values, &across, |w| {
            let mut sides = w.iter().zip(free).zip(&self.bounded);
            Ok(sides.all(|((&w, &free), &bounded)| !bounded || (w > 0.0) == free))
        })?;
        if let Some(w) = moved {
            at.values = w;
        }
        Ok(())
    }

    fn advance(&self, chain: &mut Chain) -> Result<(), String> {
        chain.at.renew_table(&self.metric);
        for _ in 0..ROUNDS_PER_NODE {
            self.slice(chain)?;
            if LOOK[0].is_some() {
                continue;
            }
            self.draw_each(&mut chain.at, &mut chain.random)?;
            self.slice_within(&mut chain.at, &mut chain.random)?;
            chain.v = self.point(&chain.at);
        }
        Ok(())
    }
}

/// One chain, and its nodes so far: `v` in `free`, and the curves in `nodes`.
struct Chain {
    v: Vec<f64>,
    at: Nearest,
    random: u64,
    free: Vec<f64>,
    nodes: Vec<f64>,
}

/// Sums over the nodes of a chain.
#[derive(Clone)]
struct Moments {
    count: f64,
    sum: Array1<f64>,
    products: Array2<f64>,
}

impl Moments {
    fn new(side: usize) -> Self {
        Self { count: 0.0, sum: Array1::zeros(side), products: Array2::zeros((side, side)) }
    }

    fn add(&mut self, values: &[f64]) {
        self.count += 1.0;
        for (i, (&value, mut row)) in values.iter().zip(self.products.rows_mut()).enumerate() {
            self.sum[i] += value;
            for (entry, &other) in row.iter_mut().zip(values) {
                *entry += value * other;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.sum += &other.sum;
        self.products += &other.products;
    }

    fn mean(&self) -> Array1<f64> {
        &self.sum / self.count
    }

    fn covariance(&self) -> Array2<f64> {
        let mean = self.mean().insert_axis(Axis(1));
        &self.products / self.count - mean.dot(&mean.t())
    }
}

/// `matrix⁻¹` of a symmetric matrix, refused where it is not positive definite.
fn inverse(matrix: &Array2<f64>, what: &str) -> Result<Array2<f64>, String> {
    let factor = matrix
        .cholesky(faer::Side::Lower)
        .map_err(|_| format!("{what} of the smooths with a shape is singular"))?;
    let mut inverse = factor.solve_mat(&Array2::eye(matrix.nrows()));
    symmetrize_in_place(&mut inverse);
    Ok(inverse)
}

/// The coordinates `u = T·β` of the curves with a shape in a model: first every constraint row,
/// then rows that complete them. The curves have the shape where the first ones are not negative.
#[derive(Clone, Debug)]
pub struct ShapedCurves {
    /// The rows of `T` beside the constraint rows.
    free: Array2<f64>,
    /// The coefficients of the curves at the coordinates: `T·back = I`, with rows of zeros for the
    /// other coefficients.
    back: Array2<f64>,
    /// The mean square of the curves, one block for each, in these coordinates.
    metric: Array2<f64>,
}

/// One curve: its first column in the model, its constraint rows on its own coefficients, and the
/// mean square of the curve as a quadratic form of them.
pub struct ShapedCurve<'a> {
    pub first: usize,
    pub rows: &'a Array2<f64>,
    pub mean_square: &'a Array2<f64>,
}

impl ShapedCurves {
    /// `None` where the rows of a curve depend on each other, so that they are no coordinates.
    pub fn of(width: usize, curves: &[ShapedCurve<'_>]) -> Result<Option<Self>, String> {
        let held: usize = curves.iter().map(|curve| curve.rows.nrows()).sum();
        let side: usize = curves.iter().map(|curve| curve.rows.ncols()).sum();
        if side < held {
            return Ok(None);
        }
        let mut free = Array2::zeros((side - held, width));
        let mut back = Array2::zeros((width, side));
        let mut metric = Array2::zeros((side, side));
        let (mut row, mut beside) = (0, held);
        for curve in curves {
            let (rows, columns) = curve.rows.dim();
            if rows > columns {
                return Ok(None);
            }
            let Ok(gram) = curve.rows.dot(&curve.rows.t()).cholesky(faer::Side::Lower) else {
                return Ok(None);
            };
            // The curves without a slope in any row, and their products with every curve.
            let across = curve.rows.t().dot(&gram.solve_mat(curve.rows));
            let (values, vectors) = (Array2::<f64>::eye(columns) - across)
                .eigh(faer::Side::Lower)
                .map_err(|error| format!("the free part of a shaped smooth: {error:?}"))?;
            let open: Vec<usize> = (0..columns).filter(|&k| values[k] > 0.5).collect();
            if open.len() != columns - rows {
                return Ok(None);
            }
            let mut completing = vectors.select(Axis(1), &open).t().dot(curve.mean_square);
            for mut row in completing.rows_mut() {
                let norm = row.dot(&row).sqrt();
                row /= norm;
            }
            let all = concatenate(Axis(0), &[curve.rows.view(), completing.view()])
                .map_err(|error| error.to_string())?;
            let mut own = inverse(&all.t().dot(&all), "the coordinates")?.dot(&all.t());
            own = &own + &own.dot(&(Array2::<f64>::eye(columns) - all.dot(&own)));
            let mean_square = own.t().dot(curve.mean_square).dot(&own);
            let place = |k: usize| if k < rows { row + k } else { beside + k - rows };
            for k in 0..columns {
                back.slice_mut(s![curve.first..curve.first + columns, place(k)]).assign(&own.column(k));
                for l in 0..columns {
                    metric[[place(k), place(l)]] = 0.5 * (mean_square[[k, l]] + mean_square[[l, k]]);
                }
            }
            for (k, completing) in completing.rows().into_iter().enumerate() {
                free.slice_mut(s![beside - held + k, curve.first..curve.first + columns])
                    .assign(&completing);
            }
            row += rows;
            beside += columns - rows;
        }
        Ok(Some(Self { free, back, metric }))
    }

    /// The coordinates `T` and the law of these curves in a fit with the penalized Hessian
    /// `hessian`, the penalty `penalty` in it, and `scale·hessian⁻¹` for the covariance of its
    /// coefficients. `constraints` has the rows of the curves and no others. The columns of the
    /// curves carry a penalty, so the conditioning of the parametric columns leaves them alone.
    pub(crate) fn law(
        &self,
        constraints: &LinearInequalityConstraints,
        hessian: &Array2<f64>,
        penalty: &Array2<f64>,
        scale: f64,
    ) -> Result<(Array2<f64>, NearestCurveLaw), String> {
        let coordinates = concatenate(Axis(0), &[constraints.a.view(), self.free.view()])
            .map_err(|error| error.to_string())?;
        if coordinates.nrows() != self.metric.nrows() {
            return Err(format!(
                "{} constraint rows for curves with {} coordinates, {} of them free",
                constraints.a.nrows(),
                self.metric.nrows(),
                self.free.nrows()
            ));
        }
        let (own, others): (Vec<usize>, Vec<usize>) = (0..hessian.nrows())
            .partition(|&row| self.back.row(row).iter().any(|&entry| entry != 0.0));
        let back = self.back.select(Axis(0), &own);
        let block = |matrix: &Array2<f64>, rows: &[usize], columns: &[usize]| {
            matrix.select(Axis(0), rows).select(Axis(1), columns)
        };
        let penalty = block(penalty, &own, &own);
        let mut data = block(hessian, &own, &own) - &penalty;
        if !others.is_empty() {
            let across = block(hessian, &others, &own);
            let factor = block(hessian, &others, &others)
                .cholesky(faer::Side::Lower)
                .map_err(|_| "the information about the other coefficients is singular".to_string())?;
            data -= &across.t().dot(&factor.solve_mat(&across));
        }
        let seen = |matrix: &Array2<f64>| {
            let mut seen = back.t().dot(matrix).dot(&back) / scale;
            symmetrize_in_place(&mut seen);
            seen
        };
        let law = NearestCurveLaw {
            free: self.free.clone(),
            metric: self.metric.clone(),
            prior: seen(&penalty),
            data: seen(&data),
            uncertain: None,
        };
        Ok((coordinates, law))
    }
}

/// What the data and the penalties say about the coordinates `u` of the curves with a shape, at one
/// dispersion.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NearestCurveLaw {
    /// The rows of the coordinates beside the retained constraint rows.
    free: Array2<f64>,
    /// `M`, the mean square of the curves.
    metric: Array2<f64>,
    /// `S`, the precision of the prior of `v`.
    prior: Array2<f64>,
    /// `G`, the information of the data with the other coefficients integrated out.
    data: Array2<f64>,
    /// `Σ'`, the covariance the uncertain strengths of the penalties give the free fit.
    uncertain: Option<Array2<f64>>,
}

impl NearestCurveLaw {
    pub(super) fn free(&self) -> &Array2<f64> {
        &self.free
    }

    pub(super) fn tables(&self) -> impl Iterator<Item = &Array2<f64>> {
        [&self.metric, &self.prior, &self.data].into_iter().chain(&self.uncertain)
    }

    /// The same law of coefficients `scale` times as large.
    pub(super) fn rescale(&mut self, scale: f64) {
        self.prior /= scale * scale;
        self.data /= scale * scale;
        if let Some(uncertain) = &mut self.uncertain {
            *uncertain *= scale * scale;
        }
    }

    /// This law where the uncertain strengths give the free fit's coordinates this covariance.
    pub(super) fn under(&self, covariance: Array2<f64>) -> Self {
        Self { uncertain: Some(covariance), ..self.clone() }
    }

    /// The moments of the coefficients under this law. `coordinates` are the rows `T`, `normals` is
    /// `Σ·Tᵀ` with `Σ` the covariance of the free fit, uncertain strengths included, and `center` is
    /// the mean of `u` in it.
    pub(crate) fn correction(
        self,
        coordinates: &Array2<f64>,
        normals: ArrayView2<'_, f64>,
        center: &Array1<f64>,
    ) -> Result<ConstrainedPosteriorCorrection, String> {
        let side = center.len();
        let mut covariance = coordinates.dot(&normals);
        symmetrize_in_place(&mut covariance);
        let lift = normals.dot(&inverse(&covariance, "the covariance")?);
        // One Newton step towards `T·lift = I`, so that the curves of the draws have their shape.
        let lift = &lift + &lift.dot(&(Array2::<f64>::eye(side) - coordinates.dot(&lift)));
        let moments = self.rule(center, 0)?.moments(MEAN_STANDARD_ERROR)?;
        Ok(ConstrainedPosteriorCorrection {
            lift,
            removed_normal_variance: covariance - &moments.covariance,
            normal_mean_shift: moments.mean - center,
            rows: (0..side - self.free.nrows()).collect(),
            walls: LinearInequalityConstraints { a: Array2::zeros((0, side)), b: Array1::zeros(0) },
            nearest: Some(self),
        })
    }

    /// Chains of this law, `center` being the mean of `u` in the fit without the shape.
    pub(super) fn rule(&self, center: &Array1<f64>, seed: u64) -> Result<NearestCurveRule, String> {
        let side = center.len();
        // Without a prior in every direction a flat curve would have infinite weight.
        inverse(&self.prior, "the penalty")?;
        let free = inverse(&(&self.prior + &self.data), "the information")?;
        let units = free.diag().mapv(f64::sqrt);
        let scaled = |matrix: &Array2<f64>| {
            Array2::from_shape_fn((side, side), |(i, j)| units[i] * matrix[[i, j]] * units[j])
        };
        let relative = |matrix: &Array2<f64>| {
            Array2::from_shape_fn((side, side), |(i, j)| matrix[[i, j]] / (units[i] * units[j]))
        };
        // The nearest curve is the same in any multiple of the metric.
        let mut metric = scaled(&self.metric);
        metric /= metric.diag().sum() / side as f64;
        let lift = inverse(&metric, "the mean square")?;
        let prior = scaled(&self.prior);
        let across = prior.dot(&lift);
        let correlation = relative(&free);
        let factor = correlation
            .cholesky(faer::Side::Lower)
            .map_err(|_| "the free fit of the smooths with a shape is singular".to_string())?;
        // `K = L⁻ᵀ·(Lᵀ·Σ'·L)^½·L⁻¹` with `Σ = L·Lᵀ`.
        let root = factor.lower_triangular();
        let map = self.uncertain.as_ref().map(|uncertain| {
            let seen = root.t().dot(&relative(uncertain)).dot(&root);
            let (values, vectors) = seen
                .eigh(faer::Side::Lower)
                .map_err(|error| format!("the covariance with uncertain strengths: {error:?}"))?;
            if values.iter().any(|&value| value.is_nan() || value <= 0.0) {
                return Err("the covariance with uncertain strengths is singular".to_string());
            }
            let back = factor.solve_mat(&root.dot(&vectors));
            Ok(Square::of(&(&back * &values.mapv(f64::sqrt)).dot(&back.t())))
        });
        let law = ScaledLaw {
            bounded: (0..side).map(|k| k + self.free.nrows() < side).collect(),
            score: ((&self.prior + &self.data).dot(center) * &units).to_vec(),
            factor: Square::of(&root),
            center: (center / &units).to_vec(),
            metric: Square::of(&metric),
            data: Square::of(&scaled(&self.data)),
            open: Square::of(&(&prior + &scaled(&self.data))),
            held: Square::of(&lift.dot(&across)),
            across: Square::of(&across),
            lift: Square::of(&lift),
        };
        let chains = (0..CHAINS as u64)
            .into_par_iter()
            .map(|chain| {
                let seed = seed + LOOK[1].unwrap_or(0.0) as u64 * 1000;
                let mut random = seed.wrapping_mul(CHAINS as u64).wrapping_add(chain);
                law.start(splitmix64(&mut random)).map(Mutex::new)
            })
            .collect::<Result<_, String>>()?;
        let mut rule = NearestCurveRule { law, units, correlation, chains, uncertain: None };
        if let Some(map) = map.transpose()? {
            let count = rule.certified_nodes()?;
            rule.uncertain = Some((rule.forget_curves(count), map));
        }
        Ok(rule)
    }
}

/// Chains of one law, which go on as far as somebody asks.
pub(super) struct NearestCurveRule {
    law: ScaledLaw,
    units: Array1<f64>,
    /// The correlation of the free fit.
    correlation: Array2<f64>,
    chains: Vec<Mutex<Chain>>,
    /// `v̄` and `K`.
    uncertain: Option<(Vec<f64>, Square)>,
}

/// The moments of `u`, and how many nodes of each chain they took.
pub(super) struct NearestCurveMoments {
    pub(super) nodes: usize,
    pub(super) mean: Array1<f64>,
    pub(super) covariance: Array2<f64>,
}

impl NearestCurveRule {
    /// Take `chain` on until it has `count` nodes.
    fn extend(&self, chain: &mut Chain, count: usize) -> Result<(), String> {
        let side = self.units.len();
        while chain.free.len() < count * side {
            self.law.advance(chain)?;
            chain.free.extend(&chain.v);
        }
        let mut at = chain.at.clone();
        while chain.nodes.len() < count * side {
            let v = &chain.free[chain.nodes.len()..][..side];
            at.renew_table(&self.law.metric);
            match &self.uncertain {
                None => self.law.place(v, &mut at)?,
                Some((middle, map)) => {
                    let away: Vec<f64> = v.iter().zip(middle).map(|(v, middle)| v - middle).collect();
                    let mut moved = vec![0.0; side];
                    map.times(&away, &mut moved);
                    add_scaled(&mut moved, 1.0, middle);
                    self.law.place(&moved, &mut at)?;
                }
            }
            chain.nodes.extend(at.curve());
        }
        Ok(())
    }

    /// The mean of `v` over the first `count` nodes of all chains, whose curves are dropped.
    fn forget_curves(&mut self, count: usize) -> Vec<f64> {
        let side = self.units.len();
        let mut mean = vec![0.0; side];
        for chain in &mut self.chains {
            let chain = chain.get_mut().unwrap_or_else(|poisoned| poisoned.into_inner());
            chain.nodes.clear();
            for v in chain.free[..count * side].chunks(side) {
                add_scaled(&mut mean, 1.0 / (count * CHAINS) as f64, v);
            }
        }
        mean
    }

    /// Nodes `first..last` of one chain, a row for each, all of one weight.
    pub(super) fn nodes(&self, chain: usize, first: usize, last: usize) -> Result<Array2<f64>, String> {
        let side = self.units.len();
        let mut chain = self.chains[chain].lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.extend(&mut chain, last)?;
        let nodes = chain.nodes[first * side..last * side].to_vec();
        let nodes = Array2::from_shape_vec((last - first, side), nodes);
        Ok(nodes.map_err(|error| error.to_string())? * &self.units)
    }

    /// How many nodes of each chain the reported moments take.
    pub(super) fn certified_nodes(&self) -> Result<usize, String> {
        Ok(self.moments(MEAN_STANDARD_ERROR)?.nodes)
    }

    /// The moments, the mean with a standard error of at most `error` posterior standard
    /// deviations, the root mean square over all directions.
    fn moments(&self, error: f64) -> Result<NearestCurveMoments, String> {
        let side = self.units.len();
        let begun = std::time::Instant::now();
        let error = if error == MEAN_STANDARD_ERROR { LOOK[2].unwrap_or(error) } else { error };
        let mut count = FIRST_NODES;
        loop {
            let own = (0..CHAINS)
                .into_par_iter()
                .map(|chain| {
                    let mut chain =
                        self.chains[chain].lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    self.extend(&mut chain, count)?;
                    let mut moments = Moments::new(side);
                    chain.nodes[..count * side].chunks(side).for_each(|curve| moments.add(curve));
                    Ok(moments)
                })
                .collect::<Result<Vec<Moments>, String>>()?;
            let (mut total, mut means) = (Moments::new(side), Moments::new(side));
            for moments in &own {
                total.merge(moments);
                means.add(&moments.mean().to_vec());
            }
            let covariance = total.covariance();
            let resolved = &covariance + &(&self.correlation * RESOLVED_VARIANCE);
            // Variance of the pooled mean, from the spread of the chains' own.
            let of_mean = means.covariance() / (CHAINS - 1) as f64;
            let relative = inverse(&resolved, "the posterior")?.dot(&of_mean).diag().sum();
            let reached = (relative / side as f64).max(0.0).sqrt();
            let last = count >= LOOK[3].map_or(MAXIMUM_NODES, |nodes| nodes as usize);
            if reached <= error || last {
                let factor = resolved.cholesky(faer::Side::Lower).expect("a factor").lower_triangular();
                let solve = |mut right: Array2<f64>| {
                    for k in 0..side {
                        for l in 0..k {
                            let row = right.row(l).to_owned();
                            right.row_mut(k).scaled_add(-factor[[k, l]], &row);
                        }
                        right.row_mut(k).mapv_inplace(|entry| entry / factor[[k, k]]);
                    }
                    right
                };
                let seen = solve(solve(of_mean.clone()).t().to_owned());
                let (worst, _) = seen.eigh(faer::Side::Lower).expect("values");
                let mut spread = 0.0_f64;
                for k in 0..side {
                    let (mut sum, mut squares, mut seen) = (0.0, 0.0, 0.0);
                    for chain in &self.chains {
                        let chain = chain.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                        for v in chain.free[..count * side].chunks(side) {
                            sum += v[k];
                            squares += v[k] * v[k];
                            seen += 1.0;
                        }
                    }
                    spread = spread.max((squares / seen - (sum / seen) * (sum / seen)).sqrt());
                }
                eprintln!(
                    "LAW side {side} old {} seed {} nodes {count} error {reached:.4} worst {:.4} spread {spread:.1} seconds {:.3} {}",
                    LOOK[0].is_some(), LOOK[1].unwrap_or(0.0), worst[side - 1].max(0.0).sqrt(),
                    begun.elapsed().as_secs_f64(), if reached <= error { "ok" } else { "REFUSED" }
                );
            }
            if reached <= error {
                let covariance = Array2::from_shape_fn((side, side), |(i, j)| {
                    self.units[i] * covariance[[i, j]] * self.units[j]
                });
                return Ok(NearestCurveMoments {
                    nodes: count,
                    mean: total.mean() * &self.units,
                    covariance,
                });
            }
            if last {
                return Err(format!(
                    "the posterior mean of the smooths with a shape has a standard error of \
                     {reached:.3} standard deviations after {count} nodes of {CHAINS} chains, \
                     {error} is asked for"
                ));
            }
            count *= 2;
        }
    }
}

/// Independent standard normals for node `node` of `chain`, the same whenever it is visited.
pub(super) fn node_normals(chain: usize, node: usize, seed: u64, count: usize) -> Result<Vec<f64>, String> {
    let mut place = seed ^ ((chain as u64) << 48) ^ (node as u64);
    let mut random = splitmix64(&mut place) ^ 0x9E37_79B9_7F4A_7C15;
    standard_normals(&mut random, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use serde_json::Value;

    fn vector(value: &Value) -> Array1<f64> {
        value.as_array().expect("a list").iter().map(|entry| entry.as_f64().expect("a number")).collect()
    }

    fn matrix(value: &Value) -> Array2<f64> {
        let rows: Vec<Array1<f64>> = value.as_array().expect("rows").iter().map(vector).collect();
        Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j])
    }

    /// A law of coordinates in any order, and the order it takes them in.
    fn law(
        bounded: &[bool],
        metric: &Array2<f64>,
        prior: &Array2<f64>,
        data: &Array2<f64>,
    ) -> (NearestCurveLaw, Vec<usize>) {
        let (held, open): (Vec<usize>, Vec<usize>) = (0..bounded.len()).partition(|&k| bounded[k]);
        let order = [held, open.clone()].concat();
        let sorted = |matrix: &Array2<f64>| matrix.select(Axis(0), &order).select(Axis(1), &order);
        let law = NearestCurveLaw {
            free: Array2::zeros((open.len(), bounded.len())),
            metric: sorted(metric),
            prior: sorted(prior),
            data: sorted(data),
            uncertain: None,
        };
        (law, order)
    }

    /// The chains that give the moments of `law` to `error`.
    fn chains(
        law: &NearestCurveLaw,
        center: &Array1<f64>,
        error: f64,
    ) -> (NearestCurveMoments, Vec<Array2<f64>>) {
        let rule = law.rule(center, 0).expect("chains");
        let moments = rule.moments(error).expect("moments");
        let nodes = (0..CHAINS).map(|chain| rule.nodes(chain, 0, moments.nodes).expect("nodes"));
        let nodes = nodes.collect();
        (moments, nodes)
    }

    /// The share of nodes that hold exactly the coordinates `set`, with its standard error from the
    /// chains.
    fn share_held(chains: &[Array2<f64>], held: usize, set: &[usize]) -> (f64, f64) {
        let shares: Vec<f64> = chains
            .iter()
            .map(|chain| {
                let rows = chain.rows().into_iter();
                let holding = rows
                    .filter(|node| (0..held).all(|j| (node[j] == 0.0) == set.contains(&j)))
                    .count();
                holding as f64 / chain.nrows() as f64
            })
            .collect();
        let share = shares.iter().sum::<f64>() / CHAINS as f64;
        let spread = shares.iter().map(|part| (part - share).powi(2)).sum::<f64>();
        (share, (spread / (CHAINS * (CHAINS - 1)) as f64).sqrt())
    }

    /// Two made-up laws, and three of a spline of four coefficients with thirty rows: increasing with
    /// a flat truth, increasing with a step, and convex with a corner. The exact numbers are integrals
    /// over `v` for each set of held coefficients, by quadrature.
    #[test]
    fn a_few_coefficients_have_their_exact_law() {
        const ERROR: f64 = 4e-3;
        let cases: Value =
            serde_json::from_str(include_str!("nearest_curve_cases.json")).expect("the exact cases");
        for case in cases.as_array().expect("a list of cases") {
            let name = &case["name"];
            let bounded: Vec<bool> = case["bounded"]
                .as_array()
                .expect("a list")
                .iter()
                .map(|bounded| bounded.as_bool().expect("a truth value"))
                .collect();
            let start = std::time::Instant::now();
            let (law, order) = law(
                &bounded,
                &matrix(&case["metric"]),
                &matrix(&case["prior"]),
                &matrix(&case["data"]),
            );
            let center = vector(&case["center"]).select(Axis(0), &order);
            let (moments, nodes) = chains(&law, &center, ERROR);
            println!("{name}: {} nodes a chain, {:?}", moments.nodes, start.elapsed());
            let held = bounded.iter().filter(|&&bounded| bounded).count();
            let sets = case["held"].as_array().expect("a list of sets");
            for (set, mass) in sets.iter().zip(&vector(&case["mass"])) {
                let set: Vec<usize> = vector(set).iter().map(|&index| index as usize).collect();
                let places: Vec<usize> = (0..held).filter(|&j| set.contains(&order[j])).collect();
                let (share, error) = share_held(&nodes, held, &places);
                assert!(
                    (share - mass).abs() <= 5.0 * error + 1e-4,
                    "{name}: {set:?} is held in {share} of the nodes, exactly {mass}, error {error:.1e}"
                );
            }
            let mean = vector(&case["mean"]).select(Axis(0), &order);
            let covariance = matrix(&case["covariance"]);
            let covariance = covariance.select(Axis(0), &order).select(Axis(1), &order);
            for i in 0..bounded.len() {
                let deviation = covariance[[i, i]].sqrt();
                let gap = (moments.mean[i] - mean[i]).abs() / deviation;
                assert!(gap <= 6.0 * ERROR, "{name}: mean {i} is off by {gap:.1e} deviations");
                for j in 0..=i {
                    let scale = deviation * covariance[[j, j]].sqrt();
                    let gap = (moments.covariance[[i, j]] - covariance[[i, j]]).abs() / scale;
                    assert!(gap <= 12.0 * ERROR, "{name}: covariance {i}, {j} is off by {gap:.1e}");
                }
            }
        }
    }

    /// One coefficient: the mass at zero is that of a half normal of the prior, one half. In the second
    /// case `v` spreads 170 times as far below zero as the free fit does above it.
    #[test]
    fn one_coefficient_has_its_closed_form() {
        for (prior, data, center) in [(0.7, 3.0, 0.2 * 3.0 / 3.7), (1e-4, 3.0, 1.726)] {
            let (one, metric) = (|value: f64| array![[value]], array![[2.5]]);
            let (law, _) = law(&[true], &metric, &one(prior), &one(data));
            let (moments, nodes) = chains(&law, &array![center], 2e-3);
            let precision: f64 = prior + data;
            let alpha = center * precision.sqrt();
            let below = gam_math::probability::normal_cdf(alpha);
            let up = (prior / precision).sqrt() * (0.5 * alpha * alpha).exp() * below;
            let density = (-0.5 * alpha * alpha).exp() / std::f64::consts::TAU.sqrt();
            let mean = up / (up + 0.5) * (center + density / below / precision.sqrt());
            let zeros = nodes.iter().flatten().filter(|value| **value == 0.0).count() as f64;
            let count = nodes.iter().map(Array2::len).sum::<usize>() as f64;
            let (share, exact) = (zeros / count, 0.5 / (up + 0.5));
            assert!((share - exact).abs() <= 5e-3, "{share} of the nodes at zero, exactly {exact}");
            assert!((moments.mean[0] - mean).abs() <= 5e-3, "{} against {mean}", moments.mean[0]);
        }
    }

    /// The nearest curve on random cones is the one that single exchanges find, and it meets the
    /// conditions of a minimum. On some of them the wrong coefficients don't get fewer when all
    /// change over at once.
    #[test]
    fn exchanges_of_any_size_find_the_nearest_curve() {
        let mut random = 7;
        let mut stalled = 0;
        for cone in 0..60 {
            let side = 2 + cone % 11;
            let normals = standard_normals(&mut random, side * side).expect("normals");
            let normals = Array2::from_shape_vec((side, side), normals).expect("a square");
            let metric = normals.dot(&normals.t()) + Array2::<f64>::eye(side) * 1e-3;
            let one = Array2::<f64>::eye(side);
            let (law, _) = law(&vec![true; side], &metric, &one, &one);
            let law = law.rule(&Array1::zeros(side), 0).expect("chains").law;
            let mut at = Nearest {
                values: vec![0.0; side],
                free: vec![true; side],
                table: law.metric.entries.clone(),
            };
            at.renew_table(&law.metric);
            let mut single = at.clone();
            let mut together = at.clone();
            for _ in 0..40 {
                for place in [&mut at, &mut single, &mut together] {
                    place.renew_table(&law.metric);
                }
                let v = standard_normals(&mut random, side).expect("normals");
                law.place(&v, &mut at).expect("the nearest curve");
                law.express(&v, &mut single);
                while let Some(&first) = law.wrong(&single, 1e-10).first() {
                    single.change_side(first);
                }
                law.express(&v, &mut together);
                let before = law.wrong(&together, 1e-10);
                before.iter().for_each(|&k| together.change_side(k));
                stalled += usize::from(!before.is_empty() && law.wrong(&together, 1e-10).len() >= before.len());
                let curve = at.curve();
                for (one, other) in curve.iter().zip(single.curve()) {
                    assert!((one - other).abs() <= 1e-7, "cone {cone}: {one} and {other}");
                }
                let gap: Vec<f64> = v.iter().zip(&curve).map(|(v, u)| v - u).collect();
                let mut slope = vec![0.0; side];
                law.metric.times(&gap, &mut slope);
                for k in 0..side {
                    let held = curve[k] == 0.0 && slope[k] <= 1e-7;
                    assert!(held || (curve[k] > 0.0 && slope[k].abs() <= 1e-7), "cone {cone}, {k}");
                }
            }
        }
        assert!(stalled > 0, "all at once always leaves fewer wrong ones");
    }

    /// `v` and `w` determine each other.
    #[test]
    fn both_coordinates_are_the_same_point() {
        let metric = array![[1.0, 0.6, 0.1], [0.6, 0.8, 0.3], [0.1, 0.3, 1.5]];
        let one = Array2::<f64>::eye(3);
        let (law, _) = law(&[true, true, false], &metric, &one, &one);
        let law = law.rule(&Array1::zeros(3), 0).expect("chains").law;
        for v in [[1.0, -2.0, 0.3], [-1.0, -0.5, -2.0], [-3.0, 1.0, 0.0], [0.4, 0.2, 1.0]] {
            let table = law.metric.entries.clone();
            let mut at = Nearest { values: vec![0.0; 3], free: vec![true; 3], table };
            at.renew_table(&law.metric);
            law.place(&v, &mut at).expect("the nearest curve");
            for (back, v) in law.point(&at).iter().zip(v) {
                assert!((back - v).abs() <= 1e-12, "{back} and {v}");
            }
        }
    }

    /// Ten steps of a cumulative basis, with a flat truth: how many nodes and how long, printed, and
    /// the same law in other units.
    #[test]
    fn a_flat_curve_with_ten_steps_is_drawn_in_any_units() {
        const STEPS: usize = 10;
        let curves = Array2::from_shape_fn((200, STEPS), |(row, step)| {
            let x = (row as f64 + 0.5) / 200.0 * STEPS as f64;
            (x - step as f64).clamp(0.0, 1.0)
        });
        let centered = &curves - &curves.mean_axis(Axis(0)).expect("rows");
        let metric = centered.t().dot(&centered) / 200.0;
        let difference = Array2::from_shape_fn((STEPS - 1, STEPS), |(row, step)| {
            f64::from(step == row + 1) - f64::from(step == row)
        });
        let prior = difference.t().dot(&difference) * 40.0 + Array2::<f64>::eye(STEPS) * 0.5;
        let data = centered.t().dot(&centered) * 4.0;
        let center = Array1::from_shape_fn(STEPS, |step| 0.05 * ((step * 7 % 5) as f64 - 2.0));
        let start = std::time::Instant::now();
        let (mut law, _) = law(&[true; STEPS], &metric, &prior, &data);
        let (moments, _) = chains(&law, &center, MEAN_STANDARD_ERROR);
        println!(
            "ten steps: {} nodes in each of {CHAINS} chains, {:?} on {} threads",
            moments.nodes,
            start.elapsed(),
            rayon::current_num_threads()
        );
        let unit = 1024.0;
        law.rescale(unit);
        let (same, _) = chains(&law, &(&center * unit), MEAN_STANDARD_ERROR);
        for (one, other) in moments.mean.iter().zip(&same.mean) {
            assert!((one * unit - other).abs() <= 1e-9 * other.abs(), "{one} and {other}");
        }
    }

    /// Far from every constraint the law is the free fit's, uncertain strengths included.
    #[test]
    fn a_curve_that_nothing_holds_keeps_the_free_fit() {
        let metric = array![[1.0, 0.2, 0.1], [0.2, 0.8, 0.0], [0.1, 0.0, 1.5]];
        let prior = array![[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 1.0]];
        let data = array![[6.0, -1.0, 0.3], [-1.0, 5.0, 0.0], [0.3, 0.0, 3.0]];
        let (law, _) = law(&[true, true, false], &metric, &prior, &data);
        let own = inverse(&(&prior + &data), "the information").expect("a covariance");
        let covariance = &own + &array![[0.10, 0.03, 0.0], [0.03, -0.05, 0.0], [0.0, 0.0, 0.2]];
        let law = law.under(covariance.clone());
        let center = array![30.0, 40.0, -5.0];
        let (moments, nodes) = chains(&law, &center, 5e-3);
        assert_eq!(share_held(&nodes, 2, &[]).0, 1.0);
        for i in 0..3 {
            let gap = (moments.mean[i] - center[i]).abs() / covariance[[i, i]].sqrt();
            assert!(gap <= 0.03, "mean {i} is off by {gap:.1e} deviations");
            for j in 0..=i {
                let scale = (covariance[[i, i]] * covariance[[j, j]]).sqrt();
                let gap = (moments.covariance[[i, j]] - covariance[[i, j]]).abs() / scale;
                assert!(gap <= 0.05, "covariance {i}, {j} is off by {gap:.1e}");
            }
        }
    }

    /// The coordinates of two curves, one of them with free directions, invert exactly, and the mean
    /// square is the one of the coefficients.
    #[test]
    fn coordinates_complete_the_rows_of_each_curve() {
        let steps = array![[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [1.0, 0.5, 0.0]];
        let bends = array![[1.0, -2.0, 1.0, 0.0], [0.0, 1.0, -2.0, 1.0]];
        let square = |side: usize| {
            Array2::from_shape_fn((side, side), |(i, j)| 0.4_f64.powi((i as i32 - j as i32).abs()))
        };
        let (first, second) = (square(3), square(4));
        let curves = ShapedCurves::of(
            9,
            &[
                ShapedCurve { first: 1, rows: &steps, mean_square: &first },
                ShapedCurve { first: 5, rows: &bends, mean_square: &second },
            ],
        )
        .expect("coordinates")
        .expect("independent rows");
        let mut held = Array2::zeros((5, 9));
        held.slice_mut(s![0..3, 1..4]).assign(&steps);
        held.slice_mut(s![3..5, 5..9]).assign(&bends);
        let all = concatenate(Axis(0), &[held.view(), curves.free.view()]).expect("rows");
        let gap = all.dot(&curves.back) - Array2::<f64>::eye(7);
        assert!(gap.iter().all(|value| value.abs() <= 1e-13), "{gap:.1e}");
        let coefficients = array![0.0, 0.3, -1.2, 0.7, 0.0, 2.0, -0.4, 0.1, 0.9];
        let own = |range: std::ops::Range<usize>, square: &Array2<f64>| {
            let part = coefficients.slice(s![range]).to_owned();
            part.dot(&square.dot(&part))
        };
        let expected = own(1..4, &first) + own(5..9, &second);
        let u = all.dot(&coefficients);
        let measured = u.dot(&curves.metric.dot(&u));
        assert!((measured - expected).abs() <= 1e-12 * expected, "{measured} and {expected}");
    }
}

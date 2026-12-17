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
//! # One number for each coefficient
//!
//! The conditions for the minimum are `v = u + M⁻¹w` with `w_j ≤ 0` on the coefficients `J` that
//! are held at zero and `w_j = 0` elsewhere. Put `w_j = u_j` where a coefficient is free. Then
//! `w ↦ v` is one to one and piecewise linear, with the volume factor `det (M⁻¹)_JJ`. A
//! coefficient is held where its number is negative.
//!
//! # Drawing from it
//!
//! On a line `w + t·d` the log density is a parabola between the points where a coefficient
//! changes sides, so a point of the line is drawn exactly: first the piece, then a truncated
//! normal on it. The lines are the coefficients themselves and the principal axes of a pilot
//! run, along which strongly correlated coefficients move together. Independent chains say how
//! well the moments are known.

use super::{log1mexp_of_log_removed_mass, scalar_truncated_quantile};
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::utils::splitmix64;
use gam_math::probability::normal_logsf;
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;

/// Independent chains. The spread of their means has one degree of freedom fewer.
const CHAINS: usize = 32;

/// Rounds of the pilot run. The first half finds the law, the second half gives its axes and the
/// starting points of the chains.
const PILOT_ROUNDS: usize = 1024;

/// Rounds a chain runs before it counts, and those it runs before the first look at the error.
const SETTLING_ROUNDS: usize = 64;
const FIRST_ROUNDS: usize = 64;

/// Rounds of one chain past which the law is refused. A chain of independent draws needs about
/// `1/(CHAINS·error²)` of them.
const MAXIMUM_ROUNDS: usize = 1 << 16;

/// Rounds between two fresh sweeps of the table, which otherwise collects rounding.
const ROUNDS_PER_TABLE: usize = 64;

/// Standard error of the posterior mean along a direction, over the posterior standard deviation
/// there. It moves neither end of an interval by more than two hundredths of its half-width.
pub(super) const MEAN_STANDARD_ERROR: f64 = 0.02;

/// A direction in which the law keeps less than this part of the variance of the free fit is
/// judged against that part.
const RESOLVED_VARIANCE: f64 = 0.01;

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
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn add_scaled(to: &mut [f64], factor: f64, from: &[f64]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to += factor * from;
    }
}

/// Sweep the symmetric `table` on coordinate `k`. A second sweep undoes the first up to the signs
/// of row and column `k`, which no diagonal entry and no later sweep reads.
///
/// Swept on the free coordinates `F`, the table of `M` has the diagonal `−(M_FF⁻¹)_jj` at a free
/// coordinate and the Schur complement of `M_FF` in `M` at a held one. With `J` the held
/// coordinates these are, up to sign, the factors by which `det (M⁻¹)_JJ` grows or shrinks when
/// `j` changes sides.
fn sweep(table: &mut [f64], side: usize, k: usize) {
    let pivot = table[k * side + k];
    for i in (0..side).filter(|&i| i != k) {
        let factor = table[i * side + k] / pivot;
        for j in (0..side).filter(|&j| j != k) {
            table[i * side + j] -= factor * table[k * side + j];
        }
        table[i * side + k] = factor;
    }
    for j in (0..side).filter(|&j| j != k) {
        table[k * side + j] /= pivot;
    }
    table[k * side + k] = -1.0 / pivot;
}

/// `ln ∫₀^length exp(−slope·t − ½·curvature·t²) dt`.
fn log_mass(slope: f64, curvature: f64, length: f64) -> f64 {
    let root = curvature.sqrt();
    let (start, end) = (slope / root, slope / root + length * root);
    let (low, high) = if start + end < 0.0 { (-end, -start) } else { (start, end) };
    let tail = normal_logsf(low);
    0.5 * start * start + 0.5 * std::f64::consts::TAU.ln() - root.ln()
        + tail
        + log1mexp_of_log_removed_mass(normal_logsf(high) - tail)
}

/// The law in units of the free fit's standard deviations.
struct ScaledLaw {
    bounded: Vec<bool>,
    metric: Square,
    /// `M⁻¹`.
    inverse: Square,
    prior: Square,
    /// `M⁻¹S`, whose row `j` is `S` times column `j` of `M⁻¹`.
    inverse_prior: Square,
    data: Square,
    score: Vec<f64>,
}

impl ScaledLaw {
    fn side(&self) -> usize {
        self.bounded.len()
    }
}

/// A stretch of a line on which no coefficient changes sides.
struct Piece {
    start: f64,
    length: f64,
    slope: f64,
    curvature: f64,
    log_mass: f64,
}

/// One direction along a line: its pieces, and the coefficients that change sides between them.
struct Ray {
    sign: f64,
    pieces: Vec<Piece>,
    crossings: Vec<usize>,
}

/// One chain.
struct Chain<'a> {
    law: &'a ScaledLaw,
    /// The number of each coefficient, and whether it is free.
    numbers: Vec<f64>,
    free: Vec<bool>,
    table: Vec<f64>,
    /// `u`, and the gradients `Sv` and `Gu − h`.
    curve: Vec<f64>,
    prior_gradient: Vec<f64>,
    data_gradient: Vec<f64>,
    random: u64,
    rounds: usize,
}

impl<'a> Chain<'a> {
    fn new(law: &'a ScaledLaw, numbers: Vec<f64>, seed: u64) -> Self {
        let side = law.side();
        let free = numbers.iter().zip(&law.bounded).map(|(&at, &bounded)| !bounded || at > 0.0);
        let mut chain = Self {
            free: free.collect(),
            law,
            numbers,
            table: Vec::new(),
            curve: vec![0.0; side],
            prior_gradient: vec![0.0; side],
            data_gradient: vec![0.0; side],
            random: seed,
            rounds: 0,
        };
        chain.locate();
        chain
    }

    fn renew_table(&mut self) {
        self.table = self.law.metric.entries.clone();
        for k in (0..self.free.len()).filter(|&k| self.free[k]) {
            sweep(&mut self.table, self.free.len(), k);
        }
    }

    /// `u` and the gradients at the present numbers.
    fn locate(&mut self) {
        let mut start = vec![0.0; self.numbers.len()];
        for (j, (&number, &free)) in self.numbers.iter().zip(&self.free).enumerate() {
            self.curve[j] = if free { number } else { 0.0 };
            if free {
                start[j] += number;
            } else {
                add_scaled(&mut start, number, self.law.inverse.row(j));
            }
        }
        self.law.prior.times(&start, &mut self.prior_gradient);
        self.law.data.times(&self.curve, &mut self.data_gradient);
        add_scaled(&mut self.data_gradient, -1.0, &self.law.score);
    }

    fn uniform(&mut self) -> f64 {
        ((splitmix64(&mut self.random) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    /// The pieces of the ray `numbers + t·sign·direction`, `t ≥ 0`.
    fn ray(&self, direction: &[f64], sign: f64) -> Ray {
        let (law, side) = (self.law, self.numbers.len());
        let mut breaks: Vec<(f64, usize)> = (0..side)
            .filter(|&j| law.bounded[j] && direction[j] != 0.0)
            .filter(|&j| self.free[j] == (sign * direction[j] < 0.0))
            .map(|j| ((-self.numbers[j] / (sign * direction[j])).max(0.0), j))
            .collect();
        breaks.sort_by(|a, b| a.0.total_cmp(&b.0));

        // The rates of `v` and `u` along the ray.
        let (mut start_rate, mut curve_rate) = (vec![0.0; side], vec![0.0; side]);
        for (j, &rate) in direction.iter().enumerate() {
            if self.free[j] {
                start_rate[j] += sign * rate;
                curve_rate[j] = sign * rate;
            } else {
                add_scaled(&mut start_rate, sign * rate, law.inverse.row(j));
            }
        }
        let (mut prior_rate, mut data_rate) = (vec![0.0; side], vec![0.0; side]);
        law.prior.times(&start_rate, &mut prior_rate);
        law.data.times(&curve_rate, &mut data_rate);
        let mut prior_gradient = self.prior_gradient.clone();
        let mut data_gradient = self.data_gradient.clone();
        let mut table = self.table.clone();
        let (mut at, mut level) = (0.0, 0.0);
        let mut pieces = Vec::with_capacity(breaks.len() + 1);
        for next in 0..=breaks.len() {
            let slope = dot(&start_rate, &prior_gradient) + dot(&curve_rate, &data_gradient);
            let curvature = dot(&start_rate, &prior_rate) + dot(&curve_rate, &data_rate);
            let length = breaks.get(next).map_or(f64::INFINITY, |&(end, _)| end - at);
            let log_mass = level + log_mass(slope, curvature, length);
            pieces.push(Piece { start: at, length, slope, curvature, log_mass });
            let Some(&(end, j)) = breaks.get(next) else { break };
            level -= length * (slope + 0.5 * curvature * length);
            add_scaled(&mut prior_gradient, length, &prior_rate);
            add_scaled(&mut data_gradient, length, &data_rate);
            at = end;
            // From its own column of the identity to that of `M⁻¹`, or back.
            let rate = sign * direction[j];
            let turn = if self.free[j] { rate } else { -rate };
            add_scaled(&mut start_rate, turn, law.inverse.row(j));
            start_rate[j] -= turn;
            add_scaled(&mut prior_rate, turn, law.inverse_prior.row(j));
            add_scaled(&mut prior_rate, -turn, law.prior.row(j));
            curve_rate[j] = if self.free[j] { 0.0 } else { rate };
            add_scaled(&mut data_rate, -turn, law.data.row(j));
            level += table[j * side + j].abs().ln();
            sweep(&mut table, side, j);
        }
        Ray { sign, pieces, crossings: breaks.into_iter().map(|(_, j)| j).collect() }
    }

    /// Draw a new point of the line through the present one along `direction`.
    fn step(&mut self, direction: &[f64]) -> Result<(), String> {
        let rays = [self.ray(direction, 1.0), self.ray(direction, -1.0)];
        let pieces = || rays.iter().flat_map(|ray| ray.pieces.iter().map(move |piece| (ray, piece)));
        let highest = pieces().map(|(_, piece)| piece.log_mass).fold(f64::NEG_INFINITY, f64::max);
        if !highest.is_finite() {
            return Err(format!("the density on a line has the log mass {highest}"));
        }
        let weight = |piece: &Piece| (piece.log_mass - highest).exp();
        let total: f64 = pieces().map(|(_, piece)| weight(piece)).sum();
        let mut left = self.uniform() * total;
        let mut chosen = None;
        for ray in &rays {
            for (crossed, piece) in ray.pieces.iter().enumerate() {
                if weight(piece) > 0.0 && (chosen.is_none() || left > 0.0) {
                    chosen = Some((ray, crossed, piece));
                    left -= weight(piece);
                }
            }
        }
        let (ray, crossed, piece) = chosen.ok_or("a line without mass")?;
        let probability = self.uniform();
        let mean = -piece.slope / piece.curvature;
        let along =
            scalar_truncated_quantile(mean, 1.0 / piece.curvature, piece.length, probability)?;
        let move_by = ray.sign * (piece.start + along);
        for &j in &ray.crossings[..crossed] {
            self.free[j] = !self.free[j];
            sweep(&mut self.table, self.numbers.len(), j);
        }
        for (j, number) in self.numbers.iter_mut().enumerate() {
            *number += move_by * direction[j];
            if self.law.bounded[j] {
                // Rounding may leave a number on the other side of zero from its coefficient.
                *number = if self.free[j] { number.max(0.0) } else { number.min(0.0) };
            }
        }
        self.locate();
        Ok(())
    }

    /// One pass over the coefficients and over `axes`.
    fn round(&mut self, axes: &[Vec<f64>]) -> Result<(), String> {
        if self.rounds % ROUNDS_PER_TABLE == 0 {
            self.renew_table();
        }
        self.rounds += 1;
        let mut single = vec![0.0; self.numbers.len()];
        for j in 0..single.len() {
            single[j] = 1.0;
            self.step(&single)?;
            single[j] = 0.0;
        }
        axes.iter().try_for_each(|axis| self.step(axis))
    }
}

/// The rows of the principal axes of `covariance`, each one standard deviation long.
fn principal_axes(covariance: &Array2<f64>) -> Result<Vec<Vec<f64>>, String> {
    let (values, vectors) = covariance
        .eigh(faer::Side::Lower)
        .map_err(|error| format!("the axes of a shaped smooth's posterior: {error:?}"))?;
    Ok(values
        .iter()
        .zip(vectors.columns())
        .filter(|(value, _)| **value > 0.0)
        .map(|(value, vector)| vector.iter().map(|entry| entry * value.sqrt()).collect())
        .collect())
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

/// What the data and the penalty say about the coefficients of the smooths with a shape, at one
/// dispersion.
pub(super) struct NearestCurve<'a> {
    /// The coefficients that may not be negative.
    pub(super) bounded: &'a [bool],
    /// `M`, the mean square of the curves.
    pub(super) metric: &'a Array2<f64>,
    /// `S`, the precision of the prior of `v`.
    pub(super) prior: &'a Array2<f64>,
    /// `G`, the information of the data with the other coefficients integrated out.
    pub(super) data: &'a Array2<f64>,
    /// The mean of these coefficients in the fit without the shape.
    pub(super) center: &'a Array1<f64>,
}

/// Draws from the law of `u`, and its moments.
pub(super) struct NearestCurveNodes {
    /// One row for each node of each chain, all of one weight.
    pub(super) chains: Vec<Array2<f64>>,
    pub(super) mean: Array1<f64>,
    pub(super) covariance: Array2<f64>,
}

impl NearestCurve<'_> {
    /// Nodes whose mean has a standard error of at most `error` posterior standard deviations,
    /// the root mean square over all directions.
    pub(super) fn nodes(&self, error: f64) -> Result<NearestCurveNodes, String> {
        let side = self.bounded.len();
        let invert = |matrix: &Array2<f64>, what: &str| -> Result<Array2<f64>, String> {
            let factor = matrix
                .cholesky(faer::Side::Lower)
                .map_err(|_| format!("{what} of the smooths with a shape is singular"))?;
            let mut inverse = factor.solve_mat(&Array2::eye(side));
            gam_linalg::matrix::symmetrize_in_place(&mut inverse);
            Ok(inverse)
        };
        // Without a prior in every direction a flat curve would have infinite weight.
        invert(self.prior, "the penalty")?;
        let free = invert(&(self.prior + self.data), "the information")?;
        let units = free.diag().mapv(f64::sqrt);
        let scaled = |matrix: &Array2<f64>| {
            Array2::from_shape_fn((side, side), |(i, j)| units[i] * matrix[[i, j]] * units[j])
        };
        let (metric, prior, data) = (scaled(self.metric), scaled(self.prior), scaled(self.data));
        let inverse = invert(&metric, "the mean square")?;
        let correlation = Array2::from_shape_fn((side, side), |(i, j)| {
            free[[i, j]] / (units[i] * units[j])
        });
        let center = self.center / &units;
        let law = ScaledLaw {
            bounded: self.bounded.to_vec(),
            inverse_prior: Square::of(&inverse.dot(&prior)),
            inverse: Square::of(&inverse),
            score: (prior.dot(&center) + data.dot(&center)).to_vec(),
            metric: Square::of(&metric),
            prior: Square::of(&prior),
            data: Square::of(&data),
        };

        let mut pilot = Chain::new(&law, center.to_vec(), 0);
        let axes = principal_axes(&correlation)?;
        let mut spread = Moments::new(side);
        let mut visited = Vec::with_capacity(PILOT_ROUNDS / 2);
        for round in 0..PILOT_ROUNDS {
            pilot.round(&axes)?;
            if round >= PILOT_ROUNDS / 2 {
                spread.add(&pilot.numbers);
                visited.push(pilot.numbers.clone());
            }
        }
        let axes = principal_axes(&spread.covariance())?;
        let mut chains: Vec<(Chain, Moments, Vec<f64>)> = visited
            .chunks(visited.len() / CHAINS)
            .take(CHAINS)
            .enumerate()
            .map(|(index, visited)| {
                let chain = Chain::new(&law, visited[0].clone(), index as u64 + 1);
                (chain, Moments::new(side), Vec::new())
            })
            .collect();
        chains.par_iter_mut().try_for_each(|(chain, _, _)| {
            (0..SETTLING_ROUNDS).try_for_each(|_| chain.round(&axes))
        })?;

        let (mut done, mut rounds) = (0, FIRST_ROUNDS);
        loop {
            chains.par_iter_mut().try_for_each(|(chain, moments, nodes)| {
                for _ in 0..rounds {
                    chain.round(&axes)?;
                    moments.add(&chain.curve);
                    nodes.extend(&chain.curve);
                }
                Ok::<(), String>(())
            })?;
            done += rounds;
            let mut total = Moments::new(side);
            let mut means = Moments::new(side);
            for (_, moments, _) in &chains {
                total.merge(moments);
                means.add(&moments.mean().to_vec());
            }
            let covariance = total.covariance();
            let resolved = &covariance + &(&correlation * RESOLVED_VARIANCE);
            // Variance of the pooled mean, from the spread of the chains' own.
            let of_mean = means.covariance() / (CHAINS - 1) as f64;
            let relative = invert(&resolved, "the posterior")?.dot(&of_mean).diag().sum();
            let reached = (relative / side as f64).max(0.0).sqrt();
            if reached <= error {
                let mean = total.mean() * &units;
                let nodes = chains
                    .into_iter()
                    .map(|(_, _, nodes)| {
                        let mut nodes = Array2::from_shape_vec((done, side), nodes)
                            .map_err(|error| error.to_string())?;
                        nodes *= &units;
                        Ok(nodes)
                    })
                    .collect::<Result<_, String>>()?;
                return Ok(NearestCurveNodes { chains: nodes, mean, covariance: scaled(&covariance) });
            }
            if done >= MAXIMUM_ROUNDS {
                return Err(format!(
                    "the posterior mean of the smooths with a shape has a standard error of \
                     {reached:.3} standard deviations after {done} rounds of {CHAINS} chains, \
                     {error} is asked for"
                ));
            }
            rounds = done;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Solve a small system by elimination.
    fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for k in 0..n {
            for i in (0..n).filter(|&i| i != k) {
                let factor = a[i][k] / a[k][k];
                let row = a[k].clone();
                add_scaled(&mut a[i], -factor, &row);
                b[i] -= factor * b[k];
            }
        }
        (0..n).map(|k| b[k] / a[k][k]).collect()
    }

    /// The nearest point to `v`, by trying every set of held coordinates.
    fn nearest(metric: &Array2<f64>, bounded: &[bool], v: &[f64]) -> Option<Vec<f64>> {
        let n = v.len();
        let pull: Vec<f64> = (0..n).map(|i| (0..n).map(|j| metric[[i, j]] * v[j]).sum()).collect();
        for held in 0..1_usize << n {
            let free: Vec<usize> = (0..n).filter(|&j| held >> j & 1 == 0).collect();
            if (0..n).any(|j| held >> j & 1 == 1 && !bounded[j]) {
                continue;
            }
            let block = free.iter().map(|&i| free.iter().map(|&j| metric[[i, j]]).collect());
            let solved = solve(block.collect(), free.iter().map(|&i| pull[i]).collect());
            let mut u = vec![0.0; n];
            for (&j, &value) in free.iter().zip(&solved) {
                u[j] = value;
            }
            let inside = (0..n).all(|j| !bounded[j] || u[j] >= 0.0);
            let pushed = (0..n).filter(|&j| held >> j & 1 == 1).all(|j| {
                (0..n).map(|i| metric[[j, i]] * u[i]).sum::<f64>() - pull[j] >= -1e-12
            });
            if inside && pushed {
                return Some(u);
            }
        }
        None
    }

    /// Mean and covariance of `u` and the chance that each coordinate is held, by the midpoint
    /// rule over `v`. It shares nothing with the chains.
    fn by_quadrature(law: &NearestCurve, half: f64, cells: usize) -> (Moments, Vec<f64>) {
        let n = law.bounded.len();
        let score = law.prior.dot(law.center) + law.data.dot(law.center);
        let width = 2.0 * half / cells as f64;
        let rows: Vec<(Moments, Vec<f64>)> = (0..cells)
            .into_par_iter()
            .map(|first| {
                let (mut moments, mut held) = (Moments::new(n), vec![0.0; n]);
                for rest in 0..cells.pow(n as u32 - 1) {
                    let mut index = rest * cells + first;
                    let v: Vec<f64> = (0..n)
                        .map(|_| {
                            let at = -half + (index % cells) as f64 * width + 0.5 * width;
                            index /= cells;
                            at
                        })
                        .collect();
                    let u = nearest(law.metric, law.bounded, &v).expect("a nearest point");
                    let (at, curve) = (Array1::from(v), Array1::from(u.clone()));
                    let log = -0.5 * at.dot(&law.prior.dot(&at))
                        - 0.5 * curve.dot(&law.data.dot(&curve))
                        + score.dot(&curve);
                    let weight = log.exp();
                    moments.count += weight;
                    for i in 0..n {
                        moments.sum[i] += weight * u[i];
                        held[i] += if law.bounded[i] && u[i] == 0.0 { weight } else { 0.0 };
                        for j in 0..n {
                            moments.products[[i, j]] += weight * u[i] * u[j];
                        }
                    }
                }
                (moments, held)
            })
            .collect();
        let (mut total, mut held) = (Moments::new(n), vec![0.0; n]);
        for (moments, part) in &rows {
            total.merge(moments);
            add_scaled(&mut held, 1.0, part);
        }
        held.iter_mut().for_each(|held| *held /= total.count);
        (total, held)
    }

    fn agree(law: &NearestCurve, half: f64, cells: usize) {
        const ERROR: f64 = 2e-3;
        let (exact, held) = by_quadrature(law, half, cells);
        let nodes = law.nodes(ERROR).expect("nodes");
        let (mean, covariance) = (exact.mean(), exact.covariance());
        let count = nodes.chains.iter().map(Array2::nrows).sum::<usize>() as f64;
        for i in 0..law.bounded.len() {
            // Each chain's own share of held nodes says how well the pooled one is known.
            let shares: Vec<f64> = nodes
                .chains
                .iter()
                .map(|chain| {
                    let held = chain.column(i).iter().filter(|value| **value == 0.0).count();
                    if law.bounded[i] { held as f64 / chain.nrows() as f64 } else { 0.0 }
                })
                .collect();
            let share = shares.iter().sum::<f64>() / CHAINS as f64;
            let spread = shares.iter().map(|part| (part - share).powi(2)).sum::<f64>();
            let error = (spread / (CHAINS * (CHAINS - 1)) as f64).sqrt();
            assert!(
                (share - held[i]).abs() <= 5.0 * error + 2e-3,
                "coordinate {i} is held in {share} of {count} nodes and exactly in {}",
                held[i]
            );
            let sd = covariance[[i, i]].sqrt();
            assert!(
                (nodes.mean[i] - mean[i]).abs() <= 0.012 * sd,
                "mean {i}: {} against {}, standard deviation {sd}",
                nodes.mean[i],
                mean[i]
            );
            for j in 0..=i {
                let scale = sd * covariance[[j, j]].sqrt();
                assert!(
                    (nodes.covariance[[i, j]] - covariance[[i, j]]).abs() <= 0.02 * scale,
                    "covariance {i}, {j}: {} against {}",
                    nodes.covariance[[i, j]],
                    covariance[[i, j]]
                );
            }
        }
        println!("held {held:?}, mean {mean:?}, {count} nodes");
    }

    /// One coefficient: the mass at zero is that of a half normal, one half.
    #[test]
    fn one_coefficient_has_its_closed_form() {
        let (prior, data, center) = (0.7, 3.0, 0.2 * 3.0 / 3.7);
        let (one, metric) = (|value: f64| array![[value]], array![[2.5]]);
        let nodes = NearestCurve {
            bounded: &[true],
            metric: &metric,
            prior: &one(prior),
            data: &one(data),
            center: &array![center],
        }
        .nodes(2e-3)
        .expect("nodes");
        let precision: f64 = prior + data;
        let alpha = center * precision.sqrt();
        let below = gam_math::probability::normal_cdf(alpha);
        let up = (prior / precision).sqrt() * (0.5 * alpha * alpha).exp() * below;
        let density = (-0.5 * alpha * alpha).exp() / std::f64::consts::TAU.sqrt();
        let mean = up / (up + 0.5) * (center + density / below / precision.sqrt());
        let zeros = nodes.chains.iter().flatten().filter(|value| **value == 0.0).count() as f64;
        let count = nodes.chains.iter().map(Array2::len).sum::<usize>() as f64;
        assert!((zeros / count - 0.5 / (up + 0.5)).abs() <= 5e-3, "{}", zeros / count);
        assert!((nodes.mean[0] - mean).abs() <= 5e-3, "{} against {mean}", nodes.mean[0]);
    }

    /// Two and three coefficients with strongly coupled metrics, with a coefficient without a
    /// bound among them, and data that ask for a negative step.
    #[test]
    fn a_few_coefficients_have_the_moments_of_a_quadrature() {
        let two = NearestCurve {
            bounded: &[true, true],
            metric: &array![[1.0, 0.8], [0.8, 1.0]],
            prior: &array![[1.0, -0.4], [-0.4, 0.8]],
            data: &array![[4.0, 2.5], [2.5, 3.0]],
            center: &array![0.5, -0.4],
        };
        agree(&two, 9.0, 900);
        let opposed = NearestCurve {
            metric: &array![[1.0, -0.7], [-0.7, 0.6]],
            center: &array![-0.6, -0.3],
            ..two
        };
        agree(&opposed, 9.0, 900);
        let three = NearestCurve {
            bounded: &[false, true, true],
            metric: &array![[1.0, 0.6, 0.3], [0.6, 0.9, 0.5], [0.3, 0.5, 0.7]],
            prior: &array![[1.2, 0.3, 0.0], [0.3, 1.0, -0.3], [0.0, -0.3, 1.5]],
            data: &array![[3.0, 1.5, 0.5], [1.5, 2.0, 0.8], [0.5, 0.8, 1.0]],
            center: &array![-0.5, 0.4, -0.2],
        };
        agree(&three, 6.5, 150);
    }

    /// Ten steps of a cumulative basis: how many nodes and how long, printed, and the same law
    /// in other units.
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
        let bounded = [true; STEPS];
        let start = std::time::Instant::now();
        let law = NearestCurve {
            bounded: &bounded,
            metric: &metric,
            prior: &prior,
            data: &data,
            center: &center,
        };
        let nodes = law.nodes(MEAN_STANDARD_ERROR).expect("nodes");
        println!(
            "{} rounds of {CHAINS} chains in {:?} on {} threads",
            nodes.chains[0].nrows(),
            start.elapsed(),
            rayon::current_num_threads()
        );
        let unit = 1024.0;
        let same = NearestCurve {
            prior: &(&prior / (unit * unit)),
            data: &(&data / (unit * unit)),
            center: &(&center * unit),
            ..law
        }
        .nodes(MEAN_STANDARD_ERROR)
        .expect("nodes in other units");
        for (one, other) in nodes.mean.iter().zip(&same.mean) {
            assert!((one * unit - other).abs() <= 1e-9 * other.abs(), "{one} and {other}");
        }
    }
}

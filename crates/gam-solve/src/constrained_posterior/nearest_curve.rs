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
//! Two kinds of steps take turns, because each is slow where the other is fast.
//!
//! - **Slices.** Without the shape the posterior of `v` is a normal, and `π` is that normal times
//!   `exp(q(v) − q(u))` with `q(x) = ½·xᵀGx − hᵀx`. An elliptical slice step (Murray, Adams and
//!   MacKay 2010) moves all coefficients at once, and draws independently where nothing is held.
//! - **Passes.** Given all other numbers, one number has a normal's density on either side of zero,
//!   and is drawn exactly.
//!
//! Independent chains say how well the moments are known.

use super::scalar_truncated_quantile;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::utils::splitmix64;
use gam_math::probability::{normal_logsf, standard_normal_quantile};
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;
use std::f64::consts::TAU;

/// Independent chains. The spread of their means has one degree of freedom fewer.
const CHAINS: usize = 32;

/// Slices, and then passes, in one turn of a chain. Each leaves a node.
const STEPS_PER_TURN: usize = 10;

/// Turns of a chain before it counts, and those before the first look at the error.
const SETTLING_TURNS: usize = 8;
const FIRST_TURNS: usize = 8;

/// Turns of one chain past which the law is refused.
const MAXIMUM_TURNS: usize = 1 << 11;

/// A slice this short, in radians, has closed in on the point it started from. Its weight, computed
/// again, can lie below the level by its rounding.
const SMALLEST_SLICE: f64 = 1e-12;

/// The part of the largest coefficient by which one may be on the wrong side of zero in the nearest
/// curve. Rounding could otherwise move it back and forth.
const SETTLED: f64 = 1e-10;

/// Changes of side past which no nearest curve is found. They end by themselves, usually after a few.
const MAXIMUM_CHANGES: usize = 1 << 14;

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

/// Sweep the symmetric `table` on coordinate `k`. A second sweep undoes the first.
///
/// Swept on the free coordinates `F`, the table of `M` holds `−M_FF⁻¹` on them, `M_FF⁻¹M_FJ` between
/// them and the held ones `J`, and the Schur complement of `M_FF` on `J`. A diagonal entry is, up to
/// its sign, the factor by which `det (M⁻¹)_JJ` changes when its coordinate changes sides.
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

/// A point `v` as its numbers, with the table of the metric swept on the free coefficients.
#[derive(Clone)]
struct Numbers {
    values: Vec<f64>,
    free: Vec<bool>,
    table: Vec<f64>,
}

impl Numbers {
    /// The table for the present free coefficients, computed anew: every sweep adds rounding.
    fn renew_table(&mut self, metric: &Square) {
        self.table.clone_from(&metric.entries);
        for k in (0..metric.side).filter(|&k| self.free[k]) {
            sweep(&mut self.table, metric.side, k);
        }
    }

    /// Put coefficient `k` on the other side with `v` where it is, which changes every number.
    fn change_side(&mut self, k: usize) {
        let side = self.free.len();
        let pivot = self.table[k * side + k];
        let moved = self.values[k] / pivot;
        for i in (0..side).filter(|&i| i != k) {
            self.values[i] -= self.table[i * side + k] * moved;
        }
        self.values[k] = pivot.signum() * moved;
        self.turn_over(k);
    }

    fn turn_over(&mut self, k: usize) {
        sweep(&mut self.table, self.free.len(), k);
        self.free[k] = !self.free[k];
    }

    /// `u`.
    fn curve(&self) -> Vec<f64> {
        let sides = self.values.iter().zip(&self.free);
        sides.map(|(&value, &free)| if free { value } else { 0.0 }).collect()
    }
}

/// One side of zero for one number: minus the log density is `slope·t + ½·curvature·t²`, `t ≥ 0`.
struct HalfLine {
    slope: f64,
    curvature: f64,
}

impl HalfLine {
    /// The log of its mass, without the `½·ln 2π` that all have.
    fn log_mass(&self) -> f64 {
        let start = self.slope / self.curvature.sqrt();
        0.5 * (start * start - self.curvature.ln()) + normal_logsf(start)
    }

    fn quantile(&self, probability: f64) -> Result<f64, String> {
        let variance = self.curvature.recip();
        scalar_truncated_quantile(-self.slope * variance, variance, f64::INFINITY, probability)
    }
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
    /// The free fit: its mean, and the lower Cholesky factor of its covariance.
    center: Vec<f64>,
    factor: Square,
}

impl ScaledLaw {
    /// The numbers of `v`, from those of any other point. The first coefficient on the wrong side
    /// changes over until none is left (Murty's rule, which cannot go in circles).
    fn place(&self, v: &[f64], at: &mut Numbers) -> Result<(), String> {
        let side = self.bounded.len();
        let mut pull = vec![0.0; side];
        self.metric.times(v, &mut pull);
        for (i, value) in at.values.iter_mut().enumerate() {
            let row = &at.table[i * side..(i + 1) * side];
            let through: f64 = (0..side).filter(|&k| at.free[k]).map(|k| row[k] * pull[k]).sum();
            *value = if at.free[i] { -through } else { pull[i] - through };
        }
        let settled = SETTLED * v.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        for _ in 0..MAXIMUM_CHANGES {
            let wrong = (0..side).find(|&k| {
                let beyond = if at.free[k] { -at.values[k] } else { at.values[k] };
                self.bounded[k] && beyond > settled
            });
            if let Some(k) = wrong {
                at.change_side(k);
                continue;
            }
            for (k, value) in at.values.iter_mut().enumerate().filter(|&(k, _)| self.bounded[k]) {
                *value = if at.free[k] { value.max(0.0) } else { value.min(0.0) };
            }
            return Ok(());
        }
        Err(format!("no nearest curve of the shape after {MAXIMUM_CHANGES} changes"))
    }

    /// `q(v) − q(u)`. It is exactly zero where nothing is held, not the rounding of a difference.
    fn log_weight(&self, v: &[f64], at: &Numbers) -> f64 {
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
}

/// One chain.
struct Chain<'a> {
    law: &'a ScaledLaw,
    v: Vec<f64>,
    at: Numbers,
    random: u64,
}

impl<'a> Chain<'a> {
    /// A chain that starts at a draw from the free fit.
    fn new(law: &'a ScaledLaw, seed: u64) -> Result<Self, String> {
        let side = law.bounded.len();
        let at = Numbers { values: vec![0.0; side], free: vec![true; side], table: Vec::new() };
        let mut chain = Self { law, v: law.center.clone(), at, random: seed };
        let deviation = chain.deviation()?;
        add_scaled(&mut chain.v, 1.0, &deviation);
        chain.at.renew_table(&law.metric);
        law.place(&chain.v, &mut chain.at)?;
        Ok(chain)
    }

    fn uniform(&mut self) -> f64 {
        ((splitmix64(&mut self.random) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    /// A draw from the free fit, less its mean.
    fn deviation(&mut self) -> Result<Vec<f64>, String> {
        let mut white = vec![0.0; self.v.len()];
        for value in &mut white {
            *value = standard_normal_quantile(self.uniform())?;
        }
        let mut deviation = vec![0.0; white.len()];
        self.law.factor.times(&white, &mut deviation);
        Ok(deviation)
    }

    /// An elliptical slice step about the free fit.
    fn slice(&mut self) -> Result<(), String> {
        let across = self.deviation()?;
        let level = self.law.log_weight(&self.v, &self.at) + self.uniform().ln();
        let mut angle = TAU * self.uniform();
        let (mut low, mut high) = (angle - TAU, angle);
        let mut next = self.at.clone();
        while high - low > SMALLEST_SLICE {
            let (sine, cosine) = angle.sin_cos();
            let sides = self.law.center.iter().zip(&self.v).zip(&across);
            let v: Vec<f64> =
                sides.map(|((mean, v), across)| mean + (v - mean) * cosine + across * sine).collect();
            self.law.place(&v, &mut next)?;
            if self.law.log_weight(&v, &next) > level {
                (self.v, self.at) = (v, next);
                return Ok(());
            }
            *(if angle < 0.0 { &mut low } else { &mut high }) = angle;
            angle = low + (high - low) * self.uniform();
        }
        Ok(())
    }

    /// Draw every number once, given all others.
    fn pass(&mut self) -> Result<(), String> {
        let law = self.law;
        let side = law.bounded.len();
        // `Sv` and `Gu − h`.
        let (mut prior, mut data) = (vec![0.0; side], vec![0.0; side]);
        law.prior.times(&self.v, &mut prior);
        law.data.times(&self.at.curve(), &mut data);
        add_scaled(&mut data, -1.0, &law.score);
        for j in 0..side {
            let shift = |prior: &mut [f64], data: &mut [f64], free: bool, by: f64| {
                if free {
                    add_scaled(prior, by, law.prior.row(j));
                    add_scaled(data, by, law.data.row(j));
                } else {
                    add_scaled(prior, by, law.inverse_prior.row(j));
                }
            };
            shift(&mut prior, &mut data, self.at.free[j], -self.at.values[j]);
            let free = HalfLine {
                slope: prior[j] + data[j],
                curvature: law.prior.row(j)[j] + law.data.row(j)[j],
            };
            let value = if law.bounded[j] {
                let held = HalfLine {
                    slope: -dot(law.inverse.row(j), &prior),
                    curvature: dot(law.inverse.row(j), law.inverse_prior.row(j)),
                };
                let volume = self.at.table[j * side + j];
                let volume = -volume.signum() * volume.abs().ln();
                let odds = held.log_mass() + volume - free.log_mass();
                let hold = self.uniform() * (1.0 + (-odds).exp()) < 1.0;
                if hold == self.at.free[j] {
                    self.at.turn_over(j);
                }
                let probability = self.uniform();
                if hold { -held.quantile(probability)? } else { free.quantile(probability)? }
            } else {
                standard_normal_quantile(self.uniform())? / free.curvature.sqrt()
                    - free.slope / free.curvature
            };
            self.at.values[j] = value;
            shift(&mut prior, &mut data, self.at.free[j], value);
        }
        self.v = self.at.curve();
        for j in (0..side).filter(|&j| !self.at.free[j]) {
            add_scaled(&mut self.v, self.at.values[j], law.inverse.row(j));
        }
        Ok(())
    }

    /// One turn, with `visit` called at every node.
    fn turn(&mut self, mut visit: impl FnMut(&[f64])) -> Result<(), String> {
        self.at.renew_table(&self.law.metric);
        for _ in 0..STEPS_PER_TURN {
            self.slice()?;
            visit(&self.at.curve());
        }
        self.at.renew_table(&self.law.metric);
        for _ in 0..STEPS_PER_TURN {
            self.pass()?;
            visit(&self.at.curve());
        }
        Ok(())
    }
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
        let factor = |matrix: &Array2<f64>, what: &str| {
            matrix
                .cholesky(faer::Side::Lower)
                .map_err(|_| format!("{what} of the smooths with a shape is singular"))
        };
        let invert = |matrix: &Array2<f64>, what: &str| -> Result<Array2<f64>, String> {
            let mut inverse = factor(matrix, what)?.solve_mat(&Array2::eye(side));
            gam_linalg::matrix::symmetrize_in_place(&mut inverse);
            Ok(inverse)
        };
        // Without a prior in every direction a flat curve would have infinite weight.
        factor(self.prior, "the penalty")?;
        let free = invert(&(self.prior + self.data), "the information")?;
        let units = free.diag().mapv(f64::sqrt);
        let scaled = |matrix: &Array2<f64>| {
            Array2::from_shape_fn((side, side), |(i, j)| units[i] * matrix[[i, j]] * units[j])
        };
        let (mut metric, prior, data) = (scaled(self.metric), scaled(self.prior), scaled(self.data));
        // The nearest curve is the same in any multiple of the metric.
        metric /= metric.diag().sum() / side as f64;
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
            factor: Square::of(&factor(&correlation, "the free fit")?.lower_triangular()),
            center: center.to_vec(),
            metric: Square::of(&metric),
            prior: Square::of(&prior),
            data: Square::of(&data),
        };

        let mut chains = (0..CHAINS as u64)
            .into_par_iter()
            .map(|seed| {
                let mut chain = Chain::new(&law, seed)?;
                (0..SETTLING_TURNS).try_for_each(|_| chain.turn(|_| ()))?;
                Ok::<_, String>((chain, Moments::new(side), Vec::new()))
            })
            .collect::<Result<Vec<(Chain, Moments, Vec<f64>)>, String>>()?;
        let (mut done, mut turns) = (0, FIRST_TURNS);
        loop {
            chains.par_iter_mut().try_for_each(|(chain, moments, nodes)| {
                (0..turns).try_for_each(|_| {
                    chain.turn(|curve| {
                        moments.add(curve);
                        nodes.extend(curve);
                    })
                })
            })?;
            done += turns;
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
                        let mut nodes = Array2::from_shape_vec((nodes.len() / side, side), nodes)
                            .map_err(|error| error.to_string())?;
                        nodes *= &units;
                        Ok(nodes)
                    })
                    .collect::<Result<_, String>>()?;
                return Ok(NearestCurveNodes { chains: nodes, mean, covariance: scaled(&covariance) });
            }
            if done >= MAXIMUM_TURNS {
                return Err(format!(
                    "the posterior mean of the smooths with a shape has a standard error of \
                     {reached:.3} standard deviations after {done} turns of {CHAINS} chains, \
                     {error} is asked for"
                ));
            }
            turns = done;
        }
    }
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

    /// The share of nodes that hold exactly `set`, with its standard error from the chains.
    fn share_held(nodes: &NearestCurveNodes, bounded: &[bool], set: &[usize]) -> (f64, f64) {
        let holds = |node: ndarray::ArrayView1<f64>| {
            (0..bounded.len()).all(|j| (bounded[j] && node[j] == 0.0) == set.contains(&j))
        };
        let shares: Vec<f64> = nodes
            .chains
            .iter()
            .map(|chain| {
                let holding = chain.rows().into_iter().filter(|node| holds(*node)).count();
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
            let nodes = NearestCurve {
                bounded: &bounded,
                metric: &matrix(&case["metric"]),
                prior: &matrix(&case["prior"]),
                data: &matrix(&case["data"]),
                center: &vector(&case["center"]),
            }
            .nodes(ERROR)
            .expect("nodes");
            println!("{name}: {} nodes a chain, {:?}", nodes.chains[0].nrows(), start.elapsed());
            let sets = case["held"].as_array().expect("a list of sets");
            for (set, mass) in sets.iter().zip(&vector(&case["mass"])) {
                let set: Vec<usize> = vector(set).iter().map(|&index| index as usize).collect();
                let (share, error) = share_held(&nodes, &bounded, &set);
                assert!(
                    (share - mass).abs() <= 5.0 * error + 1e-4,
                    "{name}: {set:?} is held in {share} of the nodes, exactly {mass}, error {error:.1e}"
                );
            }
            let (mean, covariance) = (vector(&case["mean"]), matrix(&case["covariance"]));
            for i in 0..bounded.len() {
                let deviation = covariance[[i, i]].sqrt();
                let gap = (nodes.mean[i] - mean[i]).abs() / deviation;
                assert!(gap <= 6.0 * ERROR, "{name}: mean {i} is off by {gap:.1e} deviations");
                for j in 0..=i {
                    let scale = deviation * covariance[[j, j]].sqrt();
                    let gap = (nodes.covariance[[i, j]] - covariance[[i, j]]).abs() / scale;
                    assert!(gap <= 12.0 * ERROR, "{name}: covariance {i}, {j} is off by {gap:.1e}");
                }
            }
        }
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
            "ten steps: {} nodes in each of {CHAINS} chains, {:?} on {} threads",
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

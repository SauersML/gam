//! `−ln ∫ exp(−F(β)) dβ` where Laplace's approximation of it is poor, with its derivatives in the
//! log strengths of the penalties.
//!
//! `F` is the penalized negative log-likelihood. With few cases it is far from a parabola along
//! some directions. Those are integrated one after the other, and all other coefficients follow. Let
//! `g₁ … g_m` be linear functionals of the coefficients. With the first `k − 1` of them held at
//! `μ₁ … μ_{k−1}`, let
//!
//! ```text
//!   Φ_k(τ) = min { F(β) : g_i(β) = μ_i for i < k, g_k(β) = τ } + ½ ln|H_rest|
//! ```
//!
//! be Laplace's value over the coefficients that are left. Then
//!
//! ```text
//!   I_k = −ln ∫ exp(−Φ_k(τ)) dτ/√(2π),     μ_k = the mean of τ under exp(−Φ_k),
//! ```
//!
//! and `Σ_k [I_k − Φ_{k−1}(μ_{k−1})]` is what is added to Laplace's value `Φ₀`. Each term puts the
//! integral along one functional in the place of its parabola, at the means of those before it.
//!
//! The functionals do not change with the strengths, so everything here is a smooth function of
//! them, whatever order the curvatures sort into. Directions that followed the order of the
//! curvatures made the criterion step where two of them cross (#2748), and coefficients that stood
//! still at the mode missed most of the error with few cases.

use crate::pirls::{DevianceRowMeasure, WorkingRowRule, deviance_eta_row_on_measure};
use faer::{Par, Side};
use gam_linalg::faer_ndarray::{
    FaerCholesky, FaerCholeskyFactor, fast_ab, fast_ata, fast_atv, fast_av,
    fast_xt_diag_x_with_parallelism,
};
use gam_linalg::triangular::forward_substitution_lower_matrix;
use gam_problem::estimation_error::SkewnessRefusal;
use gam_problem::GlmLikelihoodSpec;
use ndarray::{Array1, Array2, ArrayView1, Axis, s};
use rayon::prelude::*;

/// `−ln p(y | η)` by rows, up to a constant.
pub(super) struct Rows<'t> {
    y: ArrayView1<'t, f64>,
    weights: ArrayView1<'t, f64>,
    measures: Vec<DevianceRowMeasure>,
    likelihood: &'t GlmLikelihoodSpec,
    rule: WorkingRowRule<'t>,
}

impl<'t> Rows<'t> {
    /// `phi` divides the half-deviance into a negative log-likelihood.
    pub(super) fn new(
        y: ArrayView1<'t, f64>,
        weights: ArrayView1<'t, f64>,
        likelihood: &'t GlmLikelihoodSpec,
        phi: f64,
    ) -> Result<Self, crate::estimate::EstimationError> {
        Ok(Self {
            y,
            weights,
            measures: DevianceRowMeasure::rows(weights, -phi.ln()),
            likelihood,
            rule: WorkingRowRule::new(likelihood)?,
        })
    }

    /// The sum and its slope in each `η_i`. `None` where a row has no finite value.
    fn value_and_slope(&self, eta: &Array1<f64>) -> Option<(f64, Array1<f64>)> {
        let mut slope = Array1::zeros(eta.len());
        let mut value = 0.0;
        for (i, (slope, &eta)) in slope.iter_mut().zip(eta).enumerate() {
            let measure = &self.measures[i];
            let row =
                deviance_eta_row_on_measure(i, self.y[i], eta, self.likelihood, measure).ok()?;
            value += row.half_deviance;
            *slope = row.eta_score;
        }
        value.is_finite().then_some((value, slope))
    }

    /// The curvature of each row in `η_i`, and its first two derivatives.
    fn curvature(&self, eta: &Array1<f64>) -> Option<[Array1<f64>; 3]> {
        let mut out = [(); 3].map(|()| Array1::zeros(eta.len()));
        for (i, &eta) in eta.iter().enumerate() {
            let row = self.rule.observed_row(i, self.y[i], eta, self.weights[i]).ok()?;
            for (out, value) in out.iter_mut().zip(row) {
                out[i] = value;
            }
        }
        out.iter().all(|values| values.iter().all(|value| value.is_finite())).then_some(out)
    }
}

/// `F` in coordinates `y` with `β = β̂ + Py`.
pub(super) struct Objective<'t> {
    rows: &'t Rows<'t>,
    /// `η` at `y = 0`.
    eta: Array1<f64>,
    /// `XP`.
    design: Array2<f64>,
    penalties: Vec<CoordinatePenalty>,
    /// The sum of the penalties' `matrix` and that of their `slope`.
    bend: Array2<f64>,
    pull: Array1<f64>,
}

/// `½λ(β̂ + Py)ᵀS(β̂ + Py) = energy + slope·y + ½yᵀ·matrix·y`.
struct CoordinatePenalty {
    matrix: Array2<f64>,
    slope: Array1<f64>,
    energy: f64,
}

/// A minimum of `F` over the coordinates that are not held, and Laplace's value over them.
struct Conditional {
    y: Array1<f64>,
    value: f64,
}

/// How the held coordinates move with the log strengths: one vector per strength, one per pair.
struct Motion {
    first: Vec<Array1<f64>>,
    second: Vec<Array1<f64>>,
}

/// A value with its derivatives in the log strengths.
#[derive(Clone, Debug)]
pub(super) struct Derived {
    pub(super) value: f64,
    pub(super) gradient: Array1<f64>,
    pub(super) hessian: Option<Array2<f64>>,
}

impl Derived {
    fn zero(strengths: usize, second: bool) -> Self {
        let hessian = second.then(|| Array2::zeros((strengths, strengths)));
        Self { value: 0.0, gradient: Array1::zeros(strengths), hessian }
    }

    fn add(&mut self, sign: f64, other: &Self) {
        self.value += sign * other.value;
        self.gradient.scaled_add(sign, &other.gradient);
        if let (Some(total), Some(part)) = (&mut self.hessian, &other.hessian) {
            total.scaled_add(sign, part);
        }
    }
}

/// What is added to Laplace's value.
pub(super) struct Correction {
    pub(super) terms: Derived,
    /// A bound of the error of the one-dimensional rules.
    pub(super) error: f64,
    pub(super) positions: usize,
}

/// Twice what a last Newton step may gain. The coordinates are then right to its root.
const SETTLED: f64 = 1e-20;
/// A smaller gain is lost in the rounding of the values, and the whole step is right anyway.
const MEASURED: f64 = 1e-9;
/// A position whose density is `exp(−NEGLIGIBLE)` of the highest ends the rule on its side.
const NEGLIGIBLE: f64 = 40.0;
/// The first rule has step ½, and each finer one half the step of the last.
const FINEST: u32 = 5;

impl<'t> Objective<'t> {
    /// `frame` is `P` and `mode` is `β̂`. Each penalty comes with its strength.
    pub(super) fn new<'p>(
        rows: &'t Rows<'t>,
        eta: Array1<f64>,
        design: Array2<f64>,
        frame: &Array2<f64>,
        mode: &Array1<f64>,
        penalties: impl Iterator<Item = (f64, &'p gam_terms::construction::CanonicalPenalty)>,
    ) -> Self {
        let penalties: Vec<CoordinatePenalty> = penalties
            .map(|(strength, penalty)| {
                let columns = penalty.col_range.clone();
                let moved = penalty.root.dot(&frame.slice(s![columns.clone(), ..]));
                let at_mode = penalty.root.dot(&mode.slice(s![columns]));
                CoordinatePenalty {
                    matrix: fast_ata(&moved) * strength,
                    slope: fast_atv(&moved, &at_mode) * strength,
                    energy: 0.5 * strength * at_mode.dot(&at_mode),
                }
            })
            .collect();
        let size = frame.ncols();
        let mut bend = Array2::zeros((size, size));
        let mut pull = Array1::zeros(size);
        for penalty in &penalties {
            bend += &penalty.matrix;
            pull += &penalty.slope;
        }
        Self { rows, eta, design, penalties, bend, pull }
    }

    fn size(&self) -> usize {
        self.pull.len()
    }

    fn predictor(&self, y: &Array1<f64>) -> Array1<f64> {
        &self.eta + &fast_av(&self.design, y)
    }

    /// `F` and its slope in `y`.
    fn value_and_slope(&self, y: &Array1<f64>) -> Option<(f64, Array1<f64>)> {
        let (rows, scores) = self.rows.value_and_slope(&self.predictor(y))?;
        let bent = self.bend.dot(y);
        let energy: f64 = self.penalties.iter().map(|penalty| penalty.energy).sum();
        let value = rows + energy + self.pull.dot(y) + 0.5 * y.dot(&bent);
        value.is_finite().then(|| (value, fast_atv(&self.design, &scores) + &self.pull + bent))
    }

    /// The Hessian of `F` over the coordinates from `held` on.
    fn hessian(&self, weights: &Array1<f64>, held: usize) -> Array2<f64> {
        let design = self.design.slice(s![.., held..]);
        fast_xt_diag_x_with_parallelism(&design, weights, Par::Seq)
            + self.bend.slice(s![held.., held..])
    }

    fn factor(&self, y: &Array1<f64>, held: usize) -> Option<FaerCholeskyFactor> {
        let [weights, ..] = self.rows.curvature(&self.predictor(y))?;
        self.hessian(&weights, held).cholesky(Side::Lower).ok()
    }

    /// The minimum of `F` over the coordinates from `held` on, by Newton's method from `y`. A
    /// factor is used again as long as each step with it leaves a hundredth of the last gain.
    fn follow(&self, mut y: Array1<f64>, held: usize) -> Option<Conditional> {
        const MOST: usize = 200;
        let (mut value, mut slope) = self.value_and_slope(&y)?;
        if held == self.size() {
            return Some(Conditional { y, value });
        }
        let mut factor = self.factor(&y, held)?;
        let (mut fresh, mut last, mut last_fresh) = (true, f64::INFINITY, f64::INFINITY);
        for _ in 0..MOST {
            let rest = slope.slice(s![held..]).to_owned();
            let step = factor.solvevec(&rest);
            let gain = rest.dot(&step);
            if !gain.is_finite() {
                return None;
            }
            if !fresh && (gain <= SETTLED || gain > 0.01 * last) {
                factor = self.factor(&y, held)?;
                fresh = true;
                continue;
            }
            // What rounding leaves of the slope can hold the gain above `SETTLED`.
            if gain <= SETTLED || (fresh && gain < MEASURED && gain > 0.25 * last_fresh) {
                let log_determinant = 2.0 * factor.diag().mapv(f64::ln).sum();
                return Some(Conditional { y, value: value + 0.5 * log_determinant });
            }
            if fresh {
                last_fresh = gain;
            }
            let mut length = 1.0;
            loop {
                let mut trial = y.clone();
                trial.slice_mut(s![held..]).scaled_add(-length, &step);
                if let Some((next, next_slope)) = self.value_and_slope(&trial)
                    && (gain < MEASURED || next <= value - 1e-4 * length * gain)
                {
                    (y, value, slope) = (trial, next, next_slope);
                    break;
                }
                length *= 0.5;
                if length < 1e-12 {
                    return None;
                }
            }
            (last, fresh) = (gain, false);
        }
        None
    }

    /// Laplace's value over the coordinates from `held` on at their minimum `point`, with its
    /// derivatives along the motion of the held ones.
    ///
    /// With `P_j`, `f_j` the parts of `∂_jF` in the slope and the value, `K` the inverse Hessian of
    /// the rest, `h` its leverages, `c`, `d` the derivatives of the weights, and `E_j`, `E_jl` the
    /// motion of the held coordinates, all coordinates move by `u_j = E_j − K(P_j + HE_j)`, the
    /// Hessian by `D_j = S_j + Aᵀ diag(c·Au_j) A`, and
    ///
    /// ```text
    ///   Φ_j  = f_j + ∇F·E_j + ½tr(KS_j) + ½(h·c)ᵀAu_j,
    ///   Φ_jl = δ_jl(f_j + ½tr(KS_j) − q·P_j) + P_j·u_l + P_l·u_j + u_jᵀHu_l − ½tr(KD_jKD_l)
    ///          + Σ(½hd − cAq)(Au_j)(Au_l) − q·(S_ju_l + S_lu_j) + (∇F + ½Aᵀ(hc) − Hq)·E_jl
    /// ```
    ///
    /// with `q = ½KAᵀ(h·c)`.
    fn derive(
        &self,
        point: &Conditional,
        held: usize,
        motion: &Motion,
        second: bool,
    ) -> Option<Derived> {
        let (size, count) = (self.size(), self.penalties.len());
        let y = &point.y;
        let [w, c, d] = self.rows.curvature(&self.predictor(y))?;
        let (_, slope) = self.value_and_slope(y)?;
        let hessian = self.hessian(&w, 0);
        let rest = self.design.slice(s![.., held..]);
        let factor = if held < size {
            Some(hessian.slice(s![held.., held..]).cholesky(Side::Lower).ok()?)
        } else {
            None
        };
        // `Kv`, zero along the held coordinates.
        let inverse = |v: &Array1<f64>| {
            let mut out = Array1::zeros(size);
            if let Some(factor) = &factor {
                out.slice_mut(s![held..]).assign(&factor.solvevec(&v.slice(s![held..]).to_owned()));
            }
            out
        };
        let covariance =
            factor.as_ref().map(|factor| factor.solve_mat(&Array2::eye(size - held)));
        let leverages = match &covariance {
            Some(covariance) => (&rest.dot(covariance) * &rest).sum_axis(Axis(1)),
            None => Array1::zeros(w.len()),
        };
        let turned = &leverages * &c;
        let carried = fast_atv(&self.design, &turned);
        let q = inverse(&carried) * 0.5;

        let mut value_parts = Vec::with_capacity(count);
        let mut traces = Vec::with_capacity(count);
        let mut pushes = Vec::with_capacity(count);
        let mut moves = Vec::with_capacity(count);
        let mut predictor_moves = Vec::with_capacity(count);
        let mut gradient = Array1::zeros(count);
        for (j, penalty) in self.penalties.iter().enumerate() {
            let bent = penalty.matrix.dot(y);
            let part = penalty.energy + penalty.slope.dot(y) + 0.5 * y.dot(&bent);
            let push = bent + &penalty.slope;
            let trace = covariance.as_ref().map_or(0.0, |covariance| {
                0.5 * (covariance * &penalty.matrix.slice(s![held.., held..])).sum()
            });
            let given = &motion.first[j];
            let mut moved = inverse(&(&push + &hessian.dot(given)));
            moved = given - &moved;
            let predictor_move = fast_av(&self.design, &moved);
            gradient[j] = part + slope.dot(given) + trace + 0.5 * turned.dot(&predictor_move);
            value_parts.push(part);
            traces.push(trace);
            pushes.push(push);
            moves.push(moved);
            predictor_moves.push(predictor_move);
        }
        let hessian = second.then(|| {
            let far = &slope + &(&carried * 0.5) - hessian.dot(&q);
            let curved = &leverages * &d * 0.5 - &c * &fast_av(&self.design, &q);
            let bent: Vec<Array1<f64>> = moves.iter().map(|moved| hessian.dot(moved)).collect();
            let sheared: Vec<Array1<f64>> =
                self.penalties.iter().map(|penalty| penalty.matrix.dot(&q)).collect();
            // `KD_j`.
            let turns: Vec<Array2<f64>> = match &factor {
                Some(factor) => self
                    .penalties
                    .iter()
                    .zip(&predictor_moves)
                    .map(|(penalty, moved)| {
                        let drift = fast_xt_diag_x_with_parallelism(&rest, &(&c * moved), Par::Seq);
                        factor.solve_mat(&(drift + penalty.matrix.slice(s![held.., held..])))
                    })
                    .collect(),
                None => Vec::new(),
            };
            let mut out = Array2::zeros((count, count));
            for j in 0..count {
                for l in 0..=j {
                    let mut entry = pushes[j].dot(&moves[l])
                        + pushes[l].dot(&moves[j])
                        + moves[j].dot(&bent[l])
                        - sheared[j].dot(&moves[l])
                        - sheared[l].dot(&moves[j])
                        + far.dot(&motion.second[j * count + l]);
                    entry += ndarray::Zip::from(&curved)
                        .and(&predictor_moves[j])
                        .and(&predictor_moves[l])
                        .fold(0.0, |sum, &weight, &a, &b| sum + weight * a * b);
                    if !turns.is_empty() {
                        entry -= 0.5 * (&turns[j] * &turns[l].t()).sum();
                    }
                    if j == l {
                        entry += value_parts[j] + traces[j] - q.dot(&pushes[j]);
                    }
                    out[[j, l]] = entry;
                    out[[l, j]] = entry;
                }
            }
            out
        });
        Some(Derived { value: point.value, gradient, hessian })
    }

    /// Multiply every strength by `factor`.
    pub(super) fn weaken(&mut self, factor: f64) {
        for penalty in &mut self.penalties {
            penalty.matrix *= factor;
            penalty.slope *= factor;
            penalty.energy *= factor;
        }
        self.bend *= factor;
        self.pull *= factor;
    }

    /// The minimum of `F`.
    pub(super) fn mode(&self) -> Option<Array1<f64>> {
        self.follow(Array1::zeros(self.size()), 0).map(|point| point.y)
    }

    /// The rows at `y` in coordinates where the Hessian there is one.
    pub(super) fn whitened(&self, y: &Array1<f64>) -> Option<Whitened> {
        let [weights, c, d] = self.rows.curvature(&self.predictor(y))?;
        let root = self.hessian(&weights, 0).cholesky(Side::Lower).ok()?.lower_triangular();
        let rows = forward_substitution_lower_matrix(&root, self.design.t()).reversed_axes();
        Some(Whitened { rows, root, c, d })
    }

    /// The correction for the functionals that move the first `count` coordinates, each one only
    /// the first so many. `target` is the error that is small enough for the caller.
    pub(super) fn correction(
        &self,
        count: usize,
        target: f64,
        second: bool,
    ) -> Result<Correction, SkewnessRefusal> {
        let (size, strengths) = (self.size(), self.penalties.len());
        let mut motion = Motion {
            first: vec![Array1::zeros(size); strengths],
            second: vec![Array1::zeros(size); if second { strengths * strengths } else { 0 }],
        };
        let mut terms = Derived::zero(strengths, second);
        let (mut error, mut positions) = (0.0, 0);
        let mut start = Array1::zeros(size);
        for k in 0..count {
            let missing = || SkewnessRefusal::NoConditionalMode { direction: k };
            let center = self.follow(start, k).ok_or_else(missing)?;
            let before = self.derive(&center, k, &motion, second).ok_or_else(missing)?;
            let line = Line::through(self, &center, k).ok_or_else(missing)?;
            let rule = line.integrate(target).ok_or_else(missing)?;
            let parts = rule
                .points
                .par_iter()
                .map(|(_, point)| self.derive(point, k + 1, &motion, second))
                .collect::<Option<Vec<Derived>>>()
                .ok_or_else(missing)?;
            let along = rule.average(&parts, k, &mut motion);
            terms.add(1.0, &along);
            terms.add(-1.0, &before);
            error += rule.error;
            positions += rule.points.len();
            start = rule.at_mean(&line);
        }
        Ok(Correction { terms, error, positions })
    }
}

/// The line that one coordinate moves along while those behind it follow, to first order.
struct Line<'o, 't> {
    objective: &'o Objective<'t>,
    center: &'o Conditional,
    /// The coordinate.
    k: usize,
    /// How the coordinates behind `k` follow it at the center.
    lean: Array1<f64>,
    /// One standard deviation of the coordinate at the center.
    unit: f64,
}

/// A one-dimensional rule for `∫ exp(−Φ(τ)) dτ/√(2π)`, with the positions that carry it.
struct LineRule {
    /// `−ln` of the integral.
    value: f64,
    error: f64,
    mean: f64,
    /// `(probability, position)`, by the coordinate.
    points: Vec<(f64, Conditional)>,
}

impl<'o, 't> Line<'o, 't> {
    fn through(objective: &'o Objective<'t>, center: &'o Conditional, k: usize) -> Option<Self> {
        let [weights, ..] = objective.rows.curvature(&objective.predictor(&center.y))?;
        let hessian = objective.hessian(&weights, k);
        let beside = hessian.slice(s![1.., 0]).to_owned();
        let lean = if beside.is_empty() {
            Array1::zeros(0)
        } else {
            -hessian.slice(s![1.., 1..]).cholesky(Side::Lower).ok()?.solvevec(&beside)
        };
        let curvature = hessian[[0, 0]] + beside.dot(&lean);
        let unit = (curvature > 0.0).then(|| curvature.sqrt().recip())?;
        Some(Self { objective, center, k, lean, unit })
    }

    /// `y` with the coordinate at `to` and those behind it moved along the lean.
    fn moved(&self, y: &Array1<f64>, to: f64) -> Array1<f64> {
        let mut out = y.clone();
        let by = to - y[self.k];
        out[self.k] = to;
        out.slice_mut(s![self.k + 1..]).scaled_add(by, &self.lean);
        out
    }

    /// The coordinate and `ln` of its share of the measure at the argument `a` of the rule: `τ` is
    /// the center plus `sinh a` units, so a tail that falls like an exponential ends soon.
    fn position(&self, a: f64) -> (f64, f64) {
        let to = self.center.y[self.k] + a.sinh() * self.unit;
        (to, (a.cosh() * self.unit).ln() - 0.5 * (2.0 * std::f64::consts::PI).ln())
    }

    /// The trapezoid rule in `a`, halved until its error is below `target`. On the whole line its
    /// error falls to about its square with each halving, so the difference of two rules bounds the
    /// finer one's. Four of its squares are taken.
    fn integrate(&self, target: f64) -> Option<LineRule> {
        // From the center out on each side with step ½. A position's number is `a` in units of the
        // finest step.
        let finest = 0.5_f64.powi(FINEST as i32);
        let stride = 1_i64 << (FINEST - 1);
        let at = |number: i64| self.position(number as f64 * finest);
        // The center is the mode with the coordinate held there as well, and the determinants
        // differ by the curvature along it.
        let middle =
            Conditional { y: self.center.y.clone(), value: self.center.value + self.unit.ln() };
        let side = |sign: i64| -> Option<Vec<(i64, f64, Conditional)>> {
            let mut highest = at(0).1 - middle.value;
            let mut out: Vec<(i64, f64, Conditional)> = Vec::new();
            let mut last = self.center.y.clone();
            for step in 1.. {
                let number = sign * step * stride;
                let (to, share) = at(number);
                let start = self.moved(&last, to);
                // Out here a mean leaves the range of its numbers.
                let ended = out.last().is_some_and(|(_, density, _)| *density < highest - 30.0);
                let point = match self.objective.follow(start, self.k + 1) {
                    Some(point) => point,
                    None if ended => break,
                    None => return None,
                };
                let density = share - point.value;
                last.assign(&point.y);
                out.push((number, density, point));
                highest = highest.max(density);
                if density < highest - NEGLIGIBLE {
                    break;
                }
            }
            Some(out)
        };
        let (down, up) = rayon::join(|| side(-1), || side(1));
        let (mut down, up) = (down?, up?);
        down.reverse();
        let mut points = down;
        points.push((0, at(0).1 - middle.value, middle));
        points.extend(up);

        let mut level = 1;
        let mut total = log_sum(points.iter().map(|&(_, density, _)| density));
        let mut value = -(total + 0.5_f64.ln());
        loop {
            level += 1;
            let between = points
                .par_windows(2)
                .map(|pair| {
                    let number = (pair[0].0 + pair[1].0) / 2;
                    let (to, share) = at(number);
                    // The middle of two neighbours is right to second order.
                    let mut start = (&pair[0].2.y + &pair[1].2.y) * 0.5;
                    start[self.k] = to;
                    let point = self.objective.follow(start, self.k + 1)?;
                    Some((number, share - point.value, point))
                })
                .collect::<Option<Vec<_>>>()?;
            points.extend(between);
            points.sort_by_key(|&(number, ..)| number);
            total = log_sum(points.iter().map(|&(_, density, _)| density));
            let finer = -(total + 0.5_f64.powi(level as i32).ln());
            let difference = (finer - value).abs();
            value = finer;
            let error = difference * (4.0 * difference).min(1.0);
            if error <= target || level == FINEST as usize {
                let highest = points.iter().map(|&(_, density, _)| density).fold(f64::MIN, f64::max);
                let points: Vec<(f64, Conditional)> = points
                    .into_iter()
                    .filter(|&(_, density, _)| density > highest - NEGLIGIBLE)
                    .map(|(_, density, point)| ((density - total).exp(), point))
                    .collect();
                let mean = points.iter().map(|(share, point)| share * point.y[self.k]).sum();
                return Some(LineRule { value, error, mean, points });
            }
        }
    }
}

impl LineRule {
    /// The integral with its derivatives, from those of `Φ` at its positions. Writes the motion of
    /// the mean into the coordinate `k` of `motion`.
    fn average(&self, parts: &[Derived], k: usize, motion: &mut Motion) -> Derived {
        let count = motion.first.len();
        let mut gradient = Array1::<f64>::zeros(count);
        for ((share, _), part) in self.points.iter().zip(parts) {
            gradient.scaled_add(*share, &part.gradient);
        }
        let mut lean = Array1::<f64>::zeros(count);
        let mut hessian = parts.first().and_then(|part| part.hessian.as_ref()).map(|_| {
            (Array2::<f64>::zeros((count, count)), Array2::<f64>::zeros((count, count)))
        });
        for ((share, point), part) in self.points.iter().zip(parts) {
            let away = point.y[k] - self.mean;
            let excess = &part.gradient - &gradient;
            lean.scaled_add(-share * away, &excess);
            if let (Some((bend, swing)), Some(own)) = (&mut hessian, &part.hessian) {
                for ((j, l), &own) in own.indexed_iter() {
                    let product = excess[j] * excess[l];
                    bend[[j, l]] += share * (own - product);
                    swing[[j, l]] -= share * away * (own - product);
                }
            }
        }
        for (j, held) in motion.first.iter_mut().enumerate() {
            held[k] = lean[j];
        }
        let hessian = hessian.map(|(bend, swing)| {
            for (held, &swing) in motion.second.iter_mut().zip(&swing) {
                held[k] = swing;
            }
            bend
        });
        Derived { value: self.value, gradient, hessian }
    }

    /// Where the search for the next center starts: the position next to the mean, moved to it.
    fn at_mean(&self, line: &Line<'_, '_>) -> Array1<f64> {
        let distance = |point: &Conditional| (point.y[line.k] - self.mean).abs();
        let nearest = self
            .points
            .iter()
            .map(|(_, point)| point)
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))
            .unwrap_or(line.center);
        line.moved(&nearest.y, self.mean)
    }
}

fn log_sum(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let highest = values.clone().fold(f64::NEG_INFINITY, f64::max);
    highest + values.map(|value| (value - highest).exp()).sum::<f64>().ln()
}

/// The rows at one point in coordinates where the Hessian is one.
pub(super) struct Whitened {
    rows: Array2<f64>,
    /// The root `L` of the Hessian that was taken out of the rows.
    root: Array2<f64>,
    c: Array1<f64>,
    d: Array1<f64>,
}

impl Whitened {
    /// Two of the three parts of the next term of Laplace's expansion, each without its sign,
    /// because they cancel at one strength and not at the next, and a bound of the third.
    fn parts(&self) -> (f64, f64) {
        let leverages = (&self.rows * &self.rows).sum_axis(Axis(1));
        let quartic = (&self.d * &leverages * &leverages).sum().abs() / 8.0;
        let slope = fast_atv(&self.rows, &(&self.c * &leverages));
        let spread = self.c.mapv(f64::abs) * leverages.mapv(f64::sqrt);
        let gram = fast_xt_diag_x_with_parallelism(&self.rows, &spread, Par::Seq);
        (quartic + slope.dot(&slope) / 8.0, (&gram * &gram).sum() / 12.0)
    }

    /// A bound of [`Self::second_order`] from one product of the rows.
    pub(super) fn bound(&self) -> f64 {
        let (two, third) = self.parts();
        two + third
    }

    /// The size of the next term of Laplace's expansion. Its third part sums the squares of all
    /// third derivatives, over the coordinates or over pairs of rows, whichever are fewer. It is
    /// left at its bound where that gives no more than `enough`.
    pub(super) fn second_order(&self, enough: f64) -> f64 {
        let (two, third) = self.parts();
        if two + third <= enough || two > enough {
            return two + third;
        }
        let (n, size) = self.rows.dim();
        let squares: f64 = if 2 * n > size * size {
            (0..size)
                .into_par_iter()
                .map(|r| {
                    let along = &self.c * &self.rows.column(r);
                    let slice = fast_xt_diag_x_with_parallelism(&self.rows, &along, Par::Seq);
                    (&slice * &slice).sum()
                })
                .sum()
        } else {
            // `Σ_ij c_i c_j (a_i·a_j)³`.
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let along = fast_av(&self.rows, &self.rows.row(i));
                    let cubes = along.iter().zip(&self.c).map(|(a, c)| c * a * a * a);
                    self.c[i] * cubes.sum::<f64>()
                })
                .sum()
        };
        two + squares / 12.0
    }

    /// The unit direction along which the third derivative is largest, found from the axes where it
    /// is large. `None` where no row is skewed.
    fn most_skewed(&self) -> Option<Array1<f64>> {
        const STARTS: usize = 4;
        const STEPS: usize = 60;
        let cubic = |u: &Array1<f64>| {
            let along = fast_av(&self.rows, u);
            ndarray::Zip::from(&self.c).and(&along).fold(0.0, |sum, &c, &a| sum + c * a * a * a)
        };
        let axes: Vec<f64> = self
            .rows
            .columns()
            .into_iter()
            .map(|column| column.iter().zip(&self.c).map(|(a, c)| c * a * a * a).sum::<f64>().abs())
            .collect();
        let mut order: Vec<usize> = (0..axes.len()).collect();
        order.sort_by(|&a, &b| axes[b].total_cmp(&axes[a]).then(a.cmp(&b)));
        let mut best: Option<(f64, Array1<f64>)> = None;
        for &axis in order.iter().take(STARTS) {
            let mut u = Array1::zeros(axes.len());
            u[axis] = 1.0;
            for _ in 0..STEPS {
                let along = fast_av(&self.rows, &u);
                let mut next = fast_atv(&self.rows, &(&self.c * &along * &along));
                let length = next.dot(&next).sqrt();
                if !(length > 0.0) {
                    break;
                }
                next /= if next.dot(&u) < 0.0 { -length } else { length };
                let change = (&next - &u).mapv(|value| value * value).sum();
                u = next;
                if change < 1e-18 {
                    break;
                }
            }
            let size = cubic(&u).abs();
            if size > 0.0 && best.as_ref().is_none_or(|(largest, _)| size > *largest) {
                best = Some((size, u));
            }
        }
        best.map(|(_, u)| u)
    }

    /// Functionals of the coordinates in which the rows' Hessian isn't one yet, one per column. They
    /// belong to the most skewed direction, then to the most skewed one of those left, until the next
    /// term of Laplace's expansion over the others is at most `left`.
    pub(super) fn functionals(mut self, left: f64) -> Array2<f64> {
        let size = self.rows.ncols();
        let mut found: Vec<Array1<f64>> = Vec::new();
        while found.len() < size && self.second_order(left) > left {
            let Some(mut u) = self.most_skewed() else { break };
            // The rows have nothing left along the earlier ones, up to rounding.
            for earlier in &found {
                let overlap = earlier.dot(&u);
                u.scaled_add(-overlap, earlier);
            }
            u /= u.dot(&u).sqrt();
            let along = fast_av(&self.rows, &u);
            for (mut row, &by) in self.rows.rows_mut().into_iter().zip(&along) {
                row.scaled_add(-by, &u);
            }
            found.push(u);
        }
        let directions = Array2::from_shape_fn((size, found.len()), |(i, k)| found[k][i]);
        fast_ab(&self.root, &directions)
    }
}

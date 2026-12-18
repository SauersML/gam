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
    /// The Hessian of `F` there, over all coordinates.
    hessian: Array2<f64>,
}

/// Where the search for a [`Conditional`] begins. A Hessian from near by serves until the end of the
/// search, which always takes its own.
struct Start {
    y: Array1<f64>,
    hessian: Array2<f64>,
    /// Whether `hessian` is that at `y`.
    own: bool,
}

impl Start {
    fn at(point: &Conditional) -> Self {
        Self { y: point.y.clone(), hessian: point.hessian.clone(), own: true }
    }

    /// The point that has gone `part` of the way from `low` to `high`.
    fn between(low: &Conditional, high: &Conditional, part: f64) -> Self {
        Self {
            y: &low.y * (1.0 - part) + &high.y * part,
            hessian: &low.hessian * (1.0 - part) + &high.hessian * part,
            own: false,
        }
    }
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
/// A position whose density is below `exp(−NEGLIGIBLE)` of the highest is the last on its side. It
/// also stands for those beyond it ([`closed`]), and what that leaves is below `10⁻⁹`. Farther out
/// a mean at the end of its range would drown the other curvatures in rounding.
const NEGLIGIBLE: f64 = 14.0;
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

    /// The Hessian of `F` at `y`.
    fn hessian(&self, y: &Array1<f64>) -> Option<Array2<f64>> {
        let [weights, ..] = self.rows.curvature(&self.predictor(y))?;
        Some(fast_xt_diag_x_with_parallelism(&self.design, &weights, Par::Seq) + &self.bend)
    }

    /// A search that begins at `y`.
    fn start(&self, y: Array1<f64>) -> Option<Start> {
        let hessian = self.hessian(&y)?;
        Some(Start { y, hessian, own: true })
    }

    /// `F` and its slope, tilted along the coordinate `held` if there is a tilt.
    fn tilted(
        &self,
        y: &Array1<f64>,
        held: usize,
        tilt: Option<&Tilt>,
    ) -> Option<(f64, Array1<f64>)> {
        let (value, mut slope) = self.value_and_slope(y)?;
        let Some(tilt) = tilt else { return Some((value, slope)) };
        slope[held] += tilt.slope(y[held]);
        Some((value + tilt.energy(y[held]), slope))
    }

    /// The minimum of `F` over the coordinates from `held` on, by Newton's method from `start`, and
    /// Laplace's value over them. A factor is used again as long as each step with it leaves a
    /// hundredth of the last gain.
    ///
    /// With a tilt the minimum is that of the tilted `F`, a position on the line of the coordinate
    /// `held`, and its value is the `Ψ` of [`Line`].
    fn follow(
        &self,
        start: Start,
        held: usize,
        tilt: Option<&Tilt>,
    ) -> Option<Conditional> {
        const MOST: usize = 200;
        let Start { mut y, mut hessian, own: mut fresh } = start;
        let (mut value, mut slope) = self.tilted(&y, held, tilt)?;
        let mut factor = factor_from(&hessian, held, tilt)?;
        let (mut last, mut last_fresh) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..MOST {
            let rest = slope.slice(s![held..]).to_owned();
            let step = factor.solvevec(&rest);
            let gain = rest.dot(&step);
            if !gain.is_finite() {
                return None;
            }
            if !fresh && (gain <= SETTLED || gain > 0.01 * last) {
                hessian = self.hessian(&y)?;
                factor = factor_from(&hessian, held, tilt)?;
                fresh = true;
                continue;
            }
            // What rounding leaves of the slope can hold the gain above `SETTLED`.
            if gain <= SETTLED || (fresh && gain < MEASURED && gain > 0.25 * last_fresh) {
                value += factor.diag().mapv(f64::ln).sum();
                if let Some(tilt) = tilt {
                    value -= tilt.energy(y[held]) + 0.5 * first_variance(&factor).ln();
                }
                return Some(Conditional { y, value, hessian });
            }
            if fresh {
                last_fresh = gain;
            }
            let mut length = 1.0;
            loop {
                let mut trial = y.clone();
                trial.slice_mut(s![held..]).scaled_add(-length, &step);
                if let Some((next, next_slope)) = self.tilted(&trial, held, tilt)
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

    /// The value of `point` with its derivatives, while the held coordinates move by `motion`: that
    /// is Laplace's over the coordinates from `held` on, or, on a line of the stiffness `line`, the
    /// `Ψ` of [`Line`]. There the coordinate `held` moves too, and its derivatives are the second
    /// result.
    ///
    /// `R` are the coordinates that Laplace's parabola is over: those from `held` on, on a line
    /// without the first of them. `K` is the inverse of `F`'s Hessian `H` over `R`. A line has
    /// `r = (1, −K·H_{R,held})` and `s = rᵀHr + line`, and `K̃ = K + rrᵀ/s` is the inverse of the
    /// tilted Hessian; without a line `K̃ = K`, and `r` is zero. `f_j` and `P_j` are the parts of
    /// `∂_jF` in the value and the slope, `c` and `d` the derivatives of the weights, `E_j` and
    /// `E_jl` the motion of the held coordinates, and `h` the leverages of `C = ½K + rrᵀ/s`. Then
    /// the coordinates move by `u_j = E_j − K̃(P_j + HE_j)`, `H` by `D_j = S_j + Aᵀdiag(c·Au_j)A`,
    /// and with `v = ∇F + Aᵀ(h·c)`
    ///
    /// ```text
    ///   Ψ_j  = f_j + tr(CS_j) + ∇F·u_j + (h·c)ᵀAu_j,
    ///   Ψ_jl = δ_jl(f_j + tr(CS_j)) + P_j·u_l + P_l·u_j + u_jᵀHu_l + Σ hd(Au_j)(Au_l)
    ///          − ½tr(KD_jKD_l) − 2rᵀD_jKD_lr/s − (rᵀD_jr)(rᵀD_lr)/s² + v·E_jl − (K̃v)·Z_jl,
    ///   Z_jl = HE_jl + Aᵀ(c·Au_j·Au_l) + S_ju_l + S_lu_j + δ_jl·P_j,
    /// ```
    ///
    /// while the coordinate `held` has the derivatives `u_j[held]` and `−(r/s)·Z_jl`.
    fn derive(
        &self,
        point: &Conditional,
        held: usize,
        line: Option<f64>,
        motion: &Motion,
        second: bool,
    ) -> Option<(Derived, Option<Derived>)> {
        let (size, count) = (self.size(), self.penalties.len());
        let free = held + usize::from(line.is_some());
        let y = &point.y;
        let [_, c, d] = self.rows.curvature(&self.predictor(y))?;
        let (_, slope) = self.value_and_slope(y)?;
        let hessian = &point.hessian;
        let rest = self.design.slice(s![.., free..]);
        let factor = if free < size {
            Some(hessian.slice(s![free.., free..]).cholesky(Side::Lower).ok()?)
        } else {
            None
        };
        // `Kv`, zero along the other coordinates.
        let over_rest = |v: &Array1<f64>| {
            let mut out = Array1::zeros(size);
            if let Some(factor) = &factor {
                out.slice_mut(s![free..]).assign(&factor.solvevec(&v.slice(s![free..]).to_owned()));
            }
            out
        };
        // `r/√s`.
        let along = line.map(|stiffness| {
            let column = hessian.column(held).to_owned();
            let mut r = -over_rest(&column);
            r[held] = 1.0;
            let spread = column.dot(&r) + stiffness;
            r / spread.sqrt()
        });
        // `K̃v`.
        let inverse = |v: &Array1<f64>| {
            let mut out = over_rest(v);
            if let Some(along) = &along {
                out.scaled_add(along.dot(v), along);
            }
            out
        };
        let covariance =
            factor.as_ref().map(|factor| factor.solve_mat(&Array2::eye(size - free)));
        let predicted_along = along.as_ref().map(|along| fast_av(&self.design, along));
        let mut leverages = match &covariance {
            Some(covariance) => (&rest.dot(covariance) * &rest).sum_axis(Axis(1)) * 0.5,
            None => Array1::zeros(c.len()),
        };
        if let Some(predicted) = &predicted_along {
            leverages += &(predicted * predicted);
        }
        let turned = &leverages * &c;

        let mut parts = Vec::with_capacity(count);
        let mut pushes = Vec::with_capacity(count);
        let mut moves = Vec::with_capacity(count);
        let mut predictor_moves = Vec::with_capacity(count);
        let mut gradient = Array1::zeros(count);
        for (j, penalty) in self.penalties.iter().enumerate() {
            let bent = penalty.matrix.dot(y);
            let mut part = penalty.energy + penalty.slope.dot(y) + 0.5 * y.dot(&bent);
            if let Some(covariance) = &covariance {
                part += 0.5 * (covariance * &penalty.matrix.slice(s![free.., free..])).sum();
            }
            if let Some(along) = &along {
                part += along.dot(&penalty.matrix.dot(along));
            }
            let push = bent + &penalty.slope;
            let given = &motion.first[j];
            let moved = given - &inverse(&(&push + &hessian.dot(given)));
            let predictor_move = fast_av(&self.design, &moved);
            gradient[j] = part + slope.dot(&moved) + turned.dot(&predictor_move);
            parts.push(part);
            pushes.push(push);
            moves.push(moved);
            predictor_moves.push(predictor_move);
        }
        let mut position = line.map(|_| Derived {
            value: y[held],
            gradient: moves.iter().map(|moved| moved[held]).collect(),
            hessian: None,
        });
        if !second {
            return Some((Derived { value: point.value, gradient, hessian: None }, position));
        }

        // `q·Z_jl` over all pairs, for one `q`.
        let weighed = |q: &Array1<f64>| {
            let across = hessian.dot(q);
            let weights = &c * &fast_av(&self.design, q);
            let sheared: Vec<Array1<f64>> =
                self.penalties.iter().map(|penalty| penalty.matrix.dot(q)).collect();
            symmetric(count, |j, l| {
                let mut entry = across.dot(&motion.second[j * count + l])
                    + sheared[j].dot(&moves[l])
                    + sheared[l].dot(&moves[j])
                    + triple(&weights, &predictor_moves[j], &predictor_moves[l]);
                if j == l {
                    entry += q.dot(&pushes[j]);
                }
                entry
            })
        };
        let pull = &slope + &fast_atv(&self.design, &turned);
        let curved = &leverages * &d;
        let bent: Vec<Array1<f64>> = moves.iter().map(|moved| hessian.dot(moved)).collect();
        // `KD_j`.
        let turns: Vec<Array2<f64>> = match &factor {
            Some(factor) => self
                .penalties
                .iter()
                .zip(&predictor_moves)
                .map(|(penalty, moved)| {
                    let drift = fast_xt_diag_x_with_parallelism(&rest, &(&c * moved), Par::Seq);
                    factor.solve_mat(&(drift + penalty.matrix.slice(s![free.., free..])))
                })
                .collect(),
            None => Vec::new(),
        };
        // `D_jr`, `KD_jr` and `rᵀD_jr`, each with its share of `1/s`.
        let swings: Vec<[Array1<f64>; 2]> = match (&along, &predicted_along) {
            (Some(along), Some(predicted)) => self
                .penalties
                .iter()
                .zip(&predictor_moves)
                .map(|(penalty, moved)| {
                    let swing = penalty.matrix.dot(along)
                        + &fast_atv(&self.design, &(&c * moved * predicted));
                    let followed = over_rest(&swing);
                    [swing, followed]
                })
                .collect(),
            _ => Vec::new(),
        };
        let turning: Vec<f64> = match &along {
            Some(along) => swings.iter().map(|[swing, _]| along.dot(swing)).collect(),
            None => Vec::new(),
        };
        let own = symmetric(count, |j, l| {
            let mut entry = pushes[j].dot(&moves[l])
                + pushes[l].dot(&moves[j])
                + moves[j].dot(&bent[l])
                + pull.dot(&motion.second[j * count + l])
                + triple(&curved, &predictor_moves[j], &predictor_moves[l]);
            if !turns.is_empty() {
                entry -= 0.5 * (&turns[j] * &turns[l].t()).sum();
            }
            if !swings.is_empty() {
                entry -= 2.0 * swings[j][0].dot(&swings[l][1]) + turning[j] * turning[l];
            }
            if j == l {
                entry += parts[j];
            }
            entry
        });
        if let (Some(position), Some(along)) = (&mut position, &along) {
            position.hessian = Some(weighed(&(along * -along[held])));
        }
        let hessian = Some(own - weighed(&inverse(&pull)));
        Some((Derived { value: point.value, gradient, hessian }, position))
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
        self.follow(self.start(Array1::zeros(self.size()))?, 0, None).map(|point| point.y)
    }

    /// The rows at `y` in coordinates where the Hessian there is one.
    pub(super) fn whitened(&self, y: &Array1<f64>) -> Option<Whitened> {
        let [_, c, d] = self.rows.curvature(&self.predictor(y))?;
        let root = self.hessian(y)?.cholesky(Side::Lower).ok()?.lower_triangular();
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
        let mut start = self.start(Array1::zeros(size));
        for k in 0..count {
            let missing = || SkewnessRefusal::NoConditionalMode { direction: k };
            let center = start.and_then(|start| self.follow(start, k, None)).ok_or_else(missing)?;
            let (before, _) =
                self.derive(&center, k, None, &motion, second).ok_or_else(missing)?;
            let line = Line::through(self, &center, k).ok_or_else(missing)?;
            let rule = line.integrate(target).ok_or_else(missing)?;
            let parts = rule
                .points
                .par_iter()
                .map(|(_, point)| self.derive(point, k, Some(line.stiffness()), &motion, second))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(missing)?;
            let along = rule.average(&parts, k, &mut motion, second);
            terms.add(1.0, &along);
            terms.add(-1.0, &before);
            error += rule.error;
            positions += rule.points.len();
            start = Some(rule.at_mean(k));
        }
        Ok(Correction { terms, error, positions })
    }
}

/// `½·stiffness·(τ − center)² − push·(τ − center)`, added to `F` along one coordinate `τ`.
struct Tilt {
    stiffness: f64,
    center: f64,
    push: f64,
}

impl Tilt {
    fn energy(&self, to: f64) -> f64 {
        let away = to - self.center;
        away * (0.5 * self.stiffness * away - self.push)
    }

    fn slope(&self, to: f64) -> f64 {
        self.stiffness * (to - self.center) - self.push
    }
}

/// The integral along one coordinate `τ` while those behind it follow.
///
/// Its positions are `z = sinh a` at equal steps of `a`, where
///
/// ```text
///   z = ½[(τ − c)√κ + F′(τ)/√κ]
/// ```
///
/// with `c` the center, `κ` the curvature there of `F` along the line, and `F′` its slope. Both terms
/// grow with `τ`, so `z` runs over the whole line. On an open side the first one does it. Where the
/// range of `τ` ends because a mean leaves its own, as with the links `1/μ` and `1/μ²`, the second
/// one does, and the end need not be known. The position is the minimum of `F` with the [`Tilt`] of
/// stiffness `κ` and push `2z√κ`. With `F″(τ)` the curvature along the line there,
/// `dτ/dz = 2√κ/(κ + F″)`, and
///
/// ```text
///   Ψ = F + ½ln|H_rest| + ln(κ + F″)
/// ```
///
/// is all of the integrand that depends on `F`. The center and `κ` only place the positions, so they
/// count as fixed in the derivatives.
struct Line<'o, 't> {
    objective: &'o Objective<'t>,
    center: &'o Conditional,
    /// The coordinate.
    k: usize,
    /// `1/√κ`, one standard deviation of the coordinate at the center.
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
        let variance = first_variance(&factor_from(&center.hessian, k, None)?);
        (variance > 0.0).then(|| Self { objective, center, k, unit: variance.sqrt() })
    }

    fn stiffness(&self) -> f64 {
        self.unit.powi(-2)
    }

    /// The position at the argument `a` of the rule, searched from `start`, and `ln` of its density
    /// in `a`.
    fn position(&self, a: f64, start: Start) -> Option<(f64, Conditional)> {
        let tilt = Tilt {
            stiffness: self.stiffness(),
            center: self.center.y[self.k],
            push: 2.0 * a.sinh() / self.unit,
        };
        let point = self.objective.follow(start, self.k, Some(&tilt))?;
        let measure = (2.0 * a.cosh() / self.unit).ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
        Some((measure - point.value, point))
    }

    /// The trapezoid rule in `a`, halved until its error is below `target`. On the whole line its
    /// error falls to about its square with each halving, so the difference of two rules bounds the
    /// finer one's. Four of its squares are taken.
    fn integrate(&self, target: f64) -> Option<LineRule> {
        // From the center out on each side with step ½. A position's number is `a` in units of the
        // finest step.
        let finest = 0.5_f64.powi(FINEST as i32);
        let stride = 1_i64 << (FINEST - 1);
        let middle = self.position(0.0, Start::at(self.center))?;
        let side = |sign: i64| -> Option<Vec<(i64, f64, Conditional)>> {
            let mut highest = middle.0;
            let mut out: Vec<(i64, f64, Conditional)> = Vec::new();
            for step in 1.. {
                let number = sign * step * stride;
                let start = Start::at(out.last().map_or(self.center, |(.., point)| point));
                let (density, point) = self.position(number as f64 * finest, start)?;
                out.push((number, density, point));
                highest = highest.max(density);
                if density < highest - NEGLIGIBLE {
                    break;
                }
            }
            Some(out)
        };
        let (down, up) = rayon::join(|| side(-1), || side(1));
        let (mut points, up) = (down?, up?);
        points.reverse();
        points.push((0, middle.0, middle.1));
        points.extend(up);

        let mut level = 1;
        let mut value = -(log_sum(&closed(&points)) + 0.5_f64.ln());
        loop {
            level += 1;
            let between = points
                .par_windows(2)
                .map(|pair| {
                    let number = (pair[0].0 + pair[1].0) / 2;
                    // The middle of two neighbours is in the range, which is convex, and right to
                    // second order.
                    let start = Start::between(&pair[0].2, &pair[1].2, 0.5);
                    let (density, point) = self.position(number as f64 * finest, start)?;
                    Some((number, density, point))
                })
                .collect::<Option<Vec<_>>>()?;
            points.extend(between);
            points.sort_by_key(|&(number, ..)| number);
            let densities = closed(&points);
            let total = log_sum(&densities);
            let finer = -(total + 0.5_f64.powi(level as i32).ln());
            let difference = (finer - value).abs();
            value = finer;
            let error = difference * (4.0 * difference).min(1.0);
            if error <= target || level == FINEST as usize {
                let points: Vec<(f64, Conditional)> = points
                    .into_iter()
                    .zip(densities)
                    .map(|((.., point), density)| ((density - total).exp(), point))
                    .collect();
                let mean: f64 = points.iter().map(|(share, point)| share * point.y[self.k]).sum();
                return (value.is_finite() && mean.is_finite())
                    .then_some(LineRule { value, error, mean, points });
            }
        }
    }
}

/// `ln` of the densities, of which the first and the last also stand for all positions beyond them.
/// Out there the density falls by one ratio a step, as a power of the distance where the range ends,
/// and faster on an open side.
fn closed(points: &[(i64, f64, Conditional)]) -> Vec<f64> {
    let mut out: Vec<f64> = points.iter().map(|&(_, density, _)| density).collect();
    let last = out.len() - 1;
    let beyond = |end: f64, beside: f64| -(-(end - beside).exp()).ln_1p();
    let (first_more, last_more) = (beyond(out[0], out[1]), beyond(out[last], out[last - 1]));
    out[0] += first_more;
    out[last] += last_more;
    out
}

impl LineRule {
    /// The integral with its derivatives, from those of `Ψ` and of the coordinate at its positions.
    /// Writes the motion of the mean into the coordinate `k` of `motion`.
    fn average(
        &self,
        parts: &[(Derived, Option<Derived>)],
        k: usize,
        motion: &mut Motion,
        second: bool,
    ) -> Derived {
        let count = motion.first.len();
        let mut gradient = Array1::<f64>::zeros(count);
        for ((share, _), (part, _)) in self.points.iter().zip(parts) {
            gradient.scaled_add(*share, &part.gradient);
        }
        let mut first = Array1::<f64>::zeros(count);
        let mut bend = Array2::<f64>::zeros((count, count));
        let mut swing = Array2::<f64>::zeros((count, count));
        for ((share, _), (part, position)) in self.points.iter().zip(parts) {
            let Some(position) = position else { continue };
            let away = position.value - self.mean;
            let excess = &part.gradient - &gradient;
            first.scaled_add(*share, &position.gradient);
            first.scaled_add(-share * away, &excess);
            if let (Some(own), Some(moved)) = (&part.hessian, &position.hessian) {
                for ((j, l), &own) in own.indexed_iter() {
                    let left = own - excess[j] * excess[l];
                    bend[[j, l]] += share * left;
                    swing[[j, l]] += share
                        * (moved[[j, l]]
                            - position.gradient[j] * excess[l]
                            - position.gradient[l] * excess[j]
                            - away * left);
                }
            }
        }
        for (held, &by) in motion.first.iter_mut().zip(&first) {
            held[k] = by;
        }
        if second {
            for (held, &by) in motion.second.iter_mut().zip(&swing) {
                held[k] = by;
            }
        }
        Derived { value: self.value, gradient, hessian: second.then_some(bend) }
    }

    /// Where the search for the next center starts: between the two positions beside the mean.
    fn at_mean(&self, k: usize) -> Start {
        let above = self.points.partition_point(|(_, point)| point.y[k] < self.mean);
        let above = above.clamp(1, self.points.len() - 1);
        let [low, high] = [above - 1, above].map(|i| &self.points[i].1);
        let part = (self.mean - low.y[k]) / (high.y[k] - low.y[k]);
        let mut out = Start::between(low, high, part);
        out.y[k] = self.mean;
        out
    }
}

/// The factor of `hessian` over the coordinates from `held` on, tilted along the first of them.
fn factor_from(
    hessian: &Array2<f64>,
    held: usize,
    tilt: Option<&Tilt>,
) -> Option<FaerCholeskyFactor> {
    let mut rest = hessian.slice(s![held.., held..]).to_owned();
    if let Some(tilt) = tilt {
        rest[[0, 0]] += tilt.stiffness;
    }
    rest.cholesky(Side::Lower).ok()
}

/// The first entry on the diagonal of the inverse.
fn first_variance(factor: &FaerCholeskyFactor) -> f64 {
    let mut first = Array1::zeros(factor.diag().len());
    first[0] = 1.0;
    factor.solvevec(&first)[0]
}

fn symmetric(count: usize, entry: impl Fn(usize, usize) -> f64) -> Array2<f64> {
    let mut out = Array2::zeros((count, count));
    for j in 0..count {
        for l in 0..=j {
            out[[j, l]] = entry(j, l);
            out[[l, j]] = out[[j, l]];
        }
    }
    out
}

/// `Σ a_i b_i c_i`.
fn triple(a: &Array1<f64>, b: &Array1<f64>, c: &Array1<f64>) -> f64 {
    ndarray::Zip::from(a).and(b).and(c).fold(0.0, |sum, &a, &b, &c| sum + a * b * c)
}

fn log_sum(values: &[f64]) -> f64 {
    let highest = values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    highest + values.iter().map(|value| (value - highest).exp()).sum::<f64>().ln()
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

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
    use gam_terms::construction::canonicalize_penalty_specs;

    /// Four groups of two rows with a common level, and a ridge on each pair of groups. The scale is
    /// one.
    struct Groups {
        y: [f64; 8],
        likelihood: GlmLikelihoodSpec,
        /// A level inside the range.
        level: f64,
        /// Up to where the exact integral goes in `ln η`, or from `−η` to `η` on the whole line.
        positive: bool,
    }

    const POSITIVE: [f64; 8] = [0.6, 1.3, 0.2, 0.5, 2.4, 0.9, 1.1, 0.3];

    impl Groups {
        fn new(y: [f64; 8], response: ResponseFamily, link: StandardLink) -> Self {
            let spec = LikelihoodSpec::new(response, InverseLink::Standard(link));
            let positive = !matches!(link, StandardLink::Logit);
            let level = if positive { 1.0 } else { 0.0 };
            Self { y, likelihood: GlmLikelihoodSpec::canonical(spec), level, positive }
        }

        fn all() -> [(&'static str, Self); 3] {
            let yes = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0];
            [
                ("1/mu", Self::new(POSITIVE, ResponseFamily::Gamma, StandardLink::Inverse)),
                (
                    "1/mu^2",
                    Self::new(POSITIVE, ResponseFamily::InverseGaussian, StandardLink::InverseSquared),
                ),
                ("logit", Self::new(yes, ResponseFamily::Binomial, StandardLink::Logit)),
            ]
        }

        /// Laplace's criterion, and that with an integral along every coefficient.
        fn criterion(&self, rho: [f64; 2], second: bool) -> (f64, Derived) {
            let x = Array2::from_shape_fn((8, 5), |(i, j)| f64::from(j == 4 || j == i / 2));
            let specs = [[1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0]].map(|weights| {
                let weights = Array1::from(weights.to_vec());
                crate::estimate::PenaltySpec::Dense(Array2::from_diag(&weights))
            });
            let penalties = canonicalize_penalty_specs(&specs, &[3, 3], 5, "groups").expect("ridges");
            let (y, ones) = (Array1::from(self.y.to_vec()), Array1::ones(8));
            let rows = Rows::new(y.view(), ones.view(), &self.likelihood, 1.0).expect("the rows");
            let start = Array1::from(vec![0.0, 0.0, 0.0, 0.0, self.level]);
            let strengths = rho.map(f64::exp).into_iter().zip(&penalties);
            let frame = Array2::eye(5);
            let objective = Objective::new(&rows, x.dot(&start), x, &frame, &start, strengths);
            let motion = Motion { first: vec![Array1::zeros(5); 2], second: vec![Array1::zeros(5); 4] };
            let start = objective.start(Array1::zeros(5)).expect("a Hessian");
            let mode = objective.follow(start, 0, None).expect("the mode");
            let (mut total, _) = objective.derive(&mode, 0, None, &motion, second).expect("Laplace");
            // Each ridge has rank two.
            total.value -= rho[0] + rho[1];
            total.gradient -= 1.0;
            let laplace = total.value;
            total.add(1.0, &objective.correction(5, 1e-10, second).expect("the integrals").terms);
            (laplace, total)
        }

        /// The marginal likelihood up to a constant, as nested sums over the level and the groups.
        fn exact(&self, rho: [f64; 2]) -> f64 {
            let minus_log = |y: f64, eta: f64| match self.likelihood.spec.response {
                ResponseFamily::Gamma => y * eta - eta.ln(),
                ResponseFamily::InverseGaussian => 0.5 * y * eta - eta.sqrt(),
                _ => eta.max(0.0) + (-eta.abs()).exp().ln_1p() - y * eta,
            };
            let nodes: Vec<(f64, f64)> = (-1300..=1300)
                .map(|i| {
                    let u = 0.02 * f64::from(i);
                    if self.positive { ((u - 10.0).exp(), u - 10.0) } else { (2.0 * u, 0.0) }
                })
                .collect();
            let of_level = |level: f64| -> f64 {
                (0..4)
                    .map(|group| {
                        let rho = rho[group / 2];
                        let [a, b] = [self.y[2 * group], self.y[2 * group + 1]];
                        let terms: Vec<f64> = nodes
                            .iter()
                            .map(|&(eta, measure)| {
                                let away = eta - level;
                                measure
                                    - minus_log(a, eta)
                                    - minus_log(b, eta)
                                    - 0.5 * rho.exp() * away * away
                            })
                            .collect();
                        log_sum(&terms) + 0.5 * rho
                    })
                    .sum()
            };
            let levels: Vec<f64> = (-100..=100).map(|i| of_level(0.2 * f64::from(i))).collect();
            -log_sum(&levels)
        }
    }

    /// Two rows a group are far from normal. What is left of Laplace's error comes from the
    /// integrals standing at the means of those before them.
    #[test]
    fn the_integrals_follow_the_exact_marginal_likelihood_2748() {
        let spread = |errors: &[f64]| {
            errors.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
                - errors.iter().fold(f64::INFINITY, |a, &b| a.min(b))
        };
        for ((case, groups), limit) in Groups::all().into_iter().zip([0.012, 0.055, 0.007]) {
            let (mut without, mut with) = (Vec::new(), Vec::new());
            for rho in [[-1.0, -1.0], [0.0, 1.0], [2.0, 0.0], [3.0, 3.0]] {
                let (laplace, total) = groups.criterion(rho, false);
                let exact = groups.exact(rho);
                without.push(laplace - exact);
                with.push(total.value - exact);
            }
            let [with, without] = [spread(&with), spread(&without)];
            assert!(with < limit && with < 0.6 * without, "{case}: {with}, Laplace's {without}");
        }
    }

    /// The positions along a line move with the strengths, and at the end of a range the integrand
    /// does not vanish. Both have to be in the derivatives.
    #[test]
    fn the_integrals_have_both_derivatives_2748() {
        const STEP: f64 = 1e-3;
        for (case, groups) in Groups::all() {
            let rho = [0.3, 1.2];
            let (_, there) = groups.criterion(rho, true);
            let hessian = there.hessian.expect("the Hessian was asked for");
            for k in 0..2 {
                let [above, below] = [STEP, -STEP].map(|by| {
                    let mut moved = rho;
                    moved[k] += by;
                    groups.criterion(moved, false).1
                });
                let slope = (above.value - below.value) / (2.0 * STEP);
                assert!(
                    (there.gradient[k] - slope).abs() < 1e-6,
                    "{case}: the gradient {k} is {:e}, the difference {slope:e}",
                    there.gradient[k]
                );
                for i in 0..2 {
                    let bend = (above.gradient[i] - below.gradient[i]) / (2.0 * STEP);
                    assert!(
                        (hessian[[i, k]] - bend).abs() < 1e-6,
                        "{case}: the Hessian {i}, {k} is {:e}, the difference {bend:e}",
                        hessian[[i, k]]
                    );
                }
            }
        }
    }
}

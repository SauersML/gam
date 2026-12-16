//! The coefficients averaged over one smoothing parameter instead of read at its best value.
//!
//! Where the data hardly support a bend, the best strength `λ` of its penalty is infinite: the
//! curve is a straight line, and its interval treats the line as certain. The average over `λ`
//! keeps the bends that the data still allow, in the curve and in its interval.
//!
//! # Along the line
//! `S = RᵀR` is the penalty, `d = λ^(−1/2)`, and `d = 0` is the limit. The other strengths stay at
//! their optimum, and the likelihood is quadratic with Hessian `G` and `XᵀWz = Gβ̂ + ∂ℓ/∂β`, exactly
//! so for a Gaussian. With `H₀ = G + Σ_{j≠k} λ_j S_j + λ₀S` for any one finite `λ₀`, let
//! `RH₀⁻¹Rᵀ = UθUᵀ`, `W = H₀⁻¹RᵀU`, `a = 1 − λ₀θ` and `γ = WᵀXᵀWz`. Each direction adds
//! `e_i(d) = d²/(θ_i(a_i d² + θ_i))` to the limit:
//!
//! - the coefficients are `b(0) + W(e∘γ)`,
//! - `H(d)⁻¹ = H(0)⁻¹ + W·diag(e)·Wᵀ`,
//! - the penalized deviance is `D(0) − Σ e_i γ_i²`,
//! - `ln|H(d)| − ln|S(d)|₊ = Σ ln(a_i d² + θ_i) − Σ ln(a'_i d² + θ'_i)` up to a constant, with `θ'`
//!   and `a'` the same numbers of the penalties alone.
//!
//! A direction that neither the data nor another penalty sees has `a = 0`. One that only this
//! penalty restrains has `a' = 0`.
//!
//! # The prior
//! Every number of degrees of freedom that the term can have is equally likely. The density of `d`
//! is then the slope of those degrees of freedom, and it has no scale to choose.

use crate::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold;
use crate::line_average::{Line, LinePoint, average_over_line};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh, FaerSvd};
use gam_linalg::roundoff::accumulation_growth;
use gam_terms::construction::CanonicalPenalty;
use ndarray::{Array1, Array2, s};
use std::convert::Infallible;

/// The largest error of an averaged mean, in its standard deviations, and of a variance, relative.
const RESOLUTION: f64 = 1e-4;

/// The noise variance `φ` in the coefficients' law `N(β̂, φH⁻¹)`.
#[derive(Clone, Copy, Debug)]
pub enum NoiseVariance {
    Known(f64),
    /// The penalized deviance over `degrees`, estimated anew at every strength.
    Profiled { estimate: f64, degrees: f64 },
}

impl NoiseVariance {
    pub fn estimate(self) -> f64 {
        match self {
            Self::Known(estimate) | Self::Profiled { estimate, .. } => estimate,
        }
    }
}

/// A fit at its optimum, with a likelihood that is quadratic in the coefficients. `gram` and
/// `response` are `G` and `XᵀWz`, both without the factor `1/φ`.
pub struct QuadraticFit<'a> {
    pub gram: &'a Array2<f64>,
    pub response: &'a Array1<f64>,
    pub penalties: &'a [CanonicalPenalty],
    pub strengths: &'a Array1<f64>,
    pub noise: NoiseVariance,
}

/// What the average over one strength makes of the law `N(β̂, φ̂H⁻¹)`: its mean is `β̂ + shift` and its
/// covariance `noise·H⁻¹ + directions·spread·directionsᵀ`.
pub struct StrengthAverage {
    pub shift: Array1<f64>,
    pub noise: f64,
    pub directions: Array2<f64>,
    pub spread: Array2<f64>,
    /// `∂β̂/∂ln λ` at the optimum.
    pub slope: Array1<f64>,
}

/// `θ` and `a` of the directions of one penalty.
struct Directions {
    held: Array1<f64>,
    free: Array1<f64>,
}

impl Directions {
    /// From `θ` at the strength `reference`. `a` below its own rounding is zero.
    fn new(held: Array1<f64>, reference: f64, terms: usize) -> Self {
        let free = held.mapv(|held| {
            let free = 1.0 - reference * held;
            if free > accumulation_growth(terms) { free } else { 0.0 }
        });
        Self { held, free }
    }

    /// `a_i d² + θ_i`.
    fn denominators(&self, squared: f64) -> Array1<f64> {
        &self.free * squared + &self.held
    }
}

fn trace(penalty: &CanonicalPenalty) -> f64 {
    penalty.root.iter().map(|entry| entry * entry).sum()
}

impl QuadraticFit<'_> {
    /// The average over the strength of penalty `index`, or `None` where the data say nothing
    /// about the coefficients that it restrains.
    pub fn averaged_over(&self, index: usize) -> Result<Option<StrengthAverage>, String> {
        let penalty = &self.penalties[index];
        let block = penalty.col_range.clone();
        let data: f64 = block.clone().map(|column| self.gram[[column, column]]).sum();
        let reference = data / trace(penalty);
        if !(reference.is_finite() && reference > 0.0) {
            return Ok(None);
        }
        let p = self.gram.nrows();
        let mut hessian = self.gram.clone();
        for (other, penalty) in self.penalties.iter().enumerate() {
            let strength = if other == index { reference } else { self.strengths[other] };
            let columns = penalty.col_range.clone();
            hessian
                .slice_mut(s![columns.clone(), columns])
                .scaled_add(strength, &penalty.local);
        }
        let factor = hessian
            .cholesky(Side::Lower)
            .map_err(|error| format!("the Hessian at a moderate strength has no factor: {error:?}"))?;
        let mut solved = Array2::<f64>::zeros((p, penalty.root.nrows()));
        solved.slice_mut(s![block.clone(), ..]).assign(&penalty.root.t());
        factor.solve_mat_in_place(&mut solved);
        let mut held = penalty.root.dot(&solved.slice(s![block, ..]));
        gam_linalg::matrix::symmetrize_in_place(&mut held);
        let (held, rotation) = held
            .eigh(Side::Lower)
            .map_err(|error| format!("the penalized directions have no spectrum: {error}"))?;
        if held.iter().any(|&held| !(held > 0.0)) {
            return Err(format!("a penalized direction has no variance under its penalty: {held}"));
        }
        let own = Directions::new(held, reference, p);
        let directions = solved.dot(&rotation);
        let pull = directions.t().dot(self.response);

        let mut elsewhere = Array1::<f64>::zeros(pull.len());
        for (other, penalty) in self.penalties.iter().enumerate().filter(|&(other, _)| other != index) {
            let part = penalty.root.dot(&directions.slice(s![penalty.col_range.clone(), ..]));
            elsewhere.scaled_add(self.strengths[other], &(&part * &part).sum_axis(ndarray::Axis(0)));
        }
        // How much of a direction's freedom, once it is unpenalized, the data hold.
        let seen: Array1<f64> = ndarray::Zip::from(&own.held)
            .and(&own.free)
            .and(&elsewhere)
            .map_collect(|&held, &free, &elsewhere| {
                if free > 0.0 { (1.0 - elsewhere / (held * free)).max(0.0) } else { 0.0 }
            });
        let freedom = seen.sum();
        if !(freedom > 0.0) {
            return Ok(None);
        }
        let shared = self.shared_directions(index, reference)?;

        let excess = |squared: f64| squared / (&own.held * &own.denominators(squared));
        let fitted = excess(self.strengths[index].recip());
        let explained = |excess: &Array1<f64>| -> f64 {
            excess.iter().zip(&pull).map(|(excess, pull)| excess * pull * pull).sum()
        };
        let at_fit = explained(&fitted);
        let point = |d: f64| {
            let squared = d * d;
            let excess = excess(squared);
            let explained = explained(&excess);
            let (misfit, noise) = match self.noise {
                NoiseVariance::Known(noise) => (-explained / (2.0 * noise), noise),
                NoiseVariance::Profiled { estimate, degrees } => {
                    let deviance = estimate * degrees + at_fit - explained;
                    (0.5 * degrees * deviance.ln(), deviance / degrees)
                }
            };
            let denominators = own.denominators(squared);
            let density: f64 = ndarray::Zip::from(&seen)
                .and(&own.free)
                .and(&own.held)
                .and(&denominators)
                .fold(0.0, |sum, seen, free, held, under| {
                    sum + seen * free * held * 2.0 * d / (under * under)
                });
            let volume = denominators.mapv(f64::ln).sum()
                - shared.denominators(squared).mapv(f64::ln).sum();
            LinePoint {
                cost: misfit + 0.5 * volume - (density / freedom).ln(),
                mean: &excess * &pull,
                variance: excess * noise,
                carried: noise,
            }
        };
        let line = Line::Half { scale: reference.sqrt().recip() };
        let average = average_over_line(line, RESOLUTION, |d, _| Ok::<_, Infallible>(point(d)))
            .map_err(|error| error.to_string())?;

        let noise: f64 = average.nodes.iter().map(|node| node.weight * node.point.carried).sum();
        let mut within = &fitted * -noise;
        for node in &average.nodes {
            within.scaled_add(node.weight, &node.point.variance);
        }
        let mut spread = average.covariance_of_means();
        for (entry, within) in spread.diag_mut().into_iter().zip(&within) {
            *entry += within;
        }
        let squared = self.strengths[index].recip();
        let under = own.denominators(squared);
        Ok(Some(StrengthAverage {
            shift: directions.dot(&(&average.mean - &(&fitted * &pull))),
            noise,
            slope: -directions.dot(&(&pull * squared / (&under * &under))),
            directions,
            spread,
        }))
    }

    /// The directions of penalty `index` that another penalty restrains too.
    fn shared_directions(&self, index: usize, reference: f64) -> Result<Directions, String> {
        let mut span = self.penalties[index].col_range.clone();
        let mut together = vec![index];
        while let Some(next) = (0..self.penalties.len()).find(|other| {
            let columns = &self.penalties[*other].col_range;
            !together.contains(other) && columns.start < span.end && span.start < columns.end
        }) {
            let columns = &self.penalties[next].col_range;
            span = span.start.min(columns.start)..span.end.max(columns.end);
            together.push(next);
        }
        if together.len() == 1 {
            return Ok(Directions { held: Array1::zeros(0), free: Array1::zeros(0) });
        }
        // The roots are stacked and not the penalties added: a strength at its limit is larger than
        // the others by more than the digits of a sum.
        let rows = together.iter().map(|&other| self.penalties[other].root.nrows()).sum();
        let mut stacked = Array2::<f64>::zeros((rows, span.len()));
        let mut first = 0;
        for &other in &together {
            let penalty = &self.penalties[other];
            let strength = if other == index { reference } else { self.strengths[other] };
            let columns = penalty.col_range.start - span.start..penalty.col_range.end - span.start;
            stacked
                .slice_mut(s![first..first + penalty.root.nrows(), columns])
                .assign(&(&penalty.root * strength.sqrt()));
            first += penalty.root.nrows();
        }
        let (_, lengths, vectors) = stacked
            .svd(false, true)
            .map_err(|error| format!("the penalties together have no spectrum: {error:?}"))?;
        let vectors = vectors.ok_or("the penalties together have no singular vectors")?;
        let smallest = positive_eigenvalue_threshold(lengths.as_slice().ok_or("strided lengths")?);
        let mut part = Array2::<f64>::zeros((self.penalties[index].root.nrows(), 0));
        let own = &self.penalties[index];
        let columns = own.col_range.start - span.start..own.col_range.end - span.start;
        for (&length, vector) in lengths.iter().zip(vectors.rows()) {
            if length > smallest {
                let image = own.root.dot(&vector.slice(s![columns.clone()])) / length;
                part.push_column(image.view()).map_err(|error| error.to_string())?;
            }
        }
        let mut held = part.dot(&part.t());
        gam_linalg::matrix::symmetrize_in_place(&mut held);
        let (held, _) = held
            .eigh(Side::Lower)
            .map_err(|error| format!("the shared directions have no spectrum: {error}"))?;
        Ok(Directions::new(held, reference, span.len()))
    }
}

#[cfg(test)]
#[path = "strength_average_tests.rs"]
mod strength_average_tests;

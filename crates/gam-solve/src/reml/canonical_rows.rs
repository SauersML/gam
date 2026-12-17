//! The #784 excess of a canonical one-parameter family in closed form.
//!
//! With `s` a row's displacement, `ψ(η̂+s) − ψ(η̂) − ψ'(η̂)s` is free of the
//! response when the link is canonical, and it is a difference of two terms of
//! the size of `s` where the half-deviances it replaces are of the size of the
//! deviance. So a row costs one exponential and at most one logarithm, and its
//! rounding is that of the remainder.
//!
//! Binomial-logit, with `ρ = σ(−|η̂|) ≤ ½` the probability of the rarer outcome,
//! `s' = ±s` the displacement toward it and `E = e^{s'} − 1`:
//!
//! ```text
//!   ψ(η̂+s) − ψ(η̂) − ψ'(η̂)s = w [ln(1 + ρE) − ρs'],
//!   ψ'(η̂+s) − ψ'(η̂) = ±w ρ(1−ρ)E/(1 + ρE),   ψ''(η̂+s) = w ρ(1−ρ)(1 + E)/(1 + ρE)².
//! ```
//!
//! Reading the rarer outcome keeps `1 + ρE ≥ ½`, so nothing cancels in it.
//! Poisson-log, with `m = w e^η̂` and `E = e^s − 1`: `m(E − s)`, `mE`, `m(1 + E)`.

use gam_linalg::roundoff::{accumulation_growth, compensated_band};
use gam_math::branch_free::{EXP_ARGUMENT_LIMIT, FUNCTION_ROUNDINGS, Row, RowKernel, exp_m1_exp, ln_1p, sweep_rows};
use gam_problem::{GlmLikelihoodSpec, InverseLink, ResponseFamily, StandardLink};
use ndarray::ArrayView1;
use std::marker::PhantomData;
use std::ops::Range;

/// The roundings behind one row of the excess, against the magnitudes
/// [`Band`] sums: `ρ` (4), `E` and the logarithm, and the six operations that
/// join them, scale by `w/φ` and subtract the quadratic.
const ROW_ROUNDINGS: usize = 2 * FUNCTION_ROUNDINGS + 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    BinomialLogit,
    PoissonLog,
}

/// A row at the mode.
#[derive(Clone, Copy)]
struct ModeRow {
    /// `±1`: `s' = toward·s`.
    toward: f64,
    /// `ρ`.
    tail: f64,
    /// What multiplies the bracket: `w/φ`, or `m`.
    scale: f64,
    /// `ψ''(η̂)`.
    curvature: f64,
}

impl Family {
    /// `ψ'(η)` up to the constant that the response adds.
    fn mean(self, weight: f64, eta: f64) -> f64 {
        match self {
            Self::BinomialLogit => weight / (1.0 + (-eta).exp()),
            Self::PoissonLog => weight * eta.exp(),
        }
    }

    fn mode_row(self, weight: f64, eta: f64) -> ModeRow {
        match self {
            Self::BinomialLogit => {
                let odds = (-eta.abs()).exp();
                let tail = odds / (1.0 + odds);
                ModeRow {
                    toward: if eta > 0.0 { -1.0 } else { 1.0 },
                    tail,
                    scale: weight,
                    curvature: weight * tail / (1.0 + odds),
                }
            }
            Self::PoissonLog => {
                let mean = weight * eta.exp();
                ModeRow { toward: 1.0, tail: 0.0, scale: mean, curvature: mean }
            }
        }
    }
}

/// A row at a displacement of its predictor.
struct Displaced {
    /// `ψ(η̂+s) − ψ(η̂) − ψ'(η̂)s`.
    remainder: f64,
    /// What the rounding of `remainder` is relative to: the two terms whose
    /// difference it is, and for the logarithm `|∂remainder/∂(ρE)·ρE|`.
    magnitude: f64,
    /// `ψ'(η̂+s) − ψ'(η̂)`.
    score: f64,
    /// `ψ''(η̂+s)`.
    curvature: f64,
}

/// NaN past the range of the exponential, for the caller to see in its sums.
#[inline(always)]
fn exponential(s: f64) -> (f64, f64) {
    exp_m1_exp(if s.abs() <= EXP_ARGUMENT_LIMIT { s } else { f64::NAN })
}

trait DisplacedRow {
    fn displaced(s: f64, mode: ModeRow) -> Displaced;
}

struct BinomialLogit;
impl DisplacedRow for BinomialLogit {
    #[inline(always)]
    fn displaced(s: f64, mode: ModeRow) -> Displaced {
        let s = mode.toward * s;
        let (exp_m1, exp) = exponential(s);
        let moved = mode.tail * exp_m1;
        let share = 1.0 / (1.0 + moved);
        let (nonlinear, linear) = (ln_1p(moved), mode.tail * s);
        Displaced {
            remainder: mode.scale * (nonlinear - linear),
            magnitude: mode.scale * (nonlinear.abs() + linear.abs() + moved.abs() * share),
            score: mode.toward * mode.curvature * (exp_m1 * share),
            curvature: mode.curvature * (exp * share * share),
        }
    }
}

struct PoissonLog;
impl DisplacedRow for PoissonLog {
    #[inline(always)]
    fn displaced(s: f64, mode: ModeRow) -> Displaced {
        let (exp_m1, exp) = exponential(s);
        Displaced {
            remainder: mode.scale * (exp_m1 - s),
            magnitude: mode.scale * (exp_m1.abs() + s.abs()),
            score: mode.curvature * exp_m1,
            curvature: mode.curvature * exp,
        }
    }
}

/// The excess row and the displaced score `ψ'(η̂+s)`.
struct Excess<F>(PhantomData<F>);
impl<F: DisplacedRow> RowKernel<0, 7, 1, 1> for Excess<F> {
    #[inline(always)]
    fn at(row: Row<0, 7, 1>) -> ([f64; 1], [f64; 1]) {
        let [s, weight, base_score, toward, tail, scale, curvature] = row.inputs;
        let row = F::displaced(s, ModeRow { toward, tail, scale, curvature });
        ([base_score + row.score], [row.remainder - 0.5 * (weight * s) * s])
    }
}

/// The magnitude each excess row's rounding is relative to, and the excess's
/// first-order response to a move of `s` by `moved`: `∂ΔF/∂s = ψ'(η̂+s) −
/// ψ'(η̂) − W s`, itself formed in [`ROW_ROUNDINGS`].
struct Band<F>(PhantomData<F>);
impl<F: DisplacedRow> RowKernel<1, 7, 0, 2> for Band<F> {
    #[inline(always)]
    fn at(row: Row<1, 7, 0>) -> ([f64; 0], [f64; 2]) {
        let [growth] = row.parameters;
        let [s, weight, moved, toward, tail, scale, curvature] = row.inputs;
        let row = F::displaced(s, ModeRow { toward, tail, scale, curvature });
        let linear = weight * s;
        let magnitude = row.magnitude + 0.5 * (linear * s).abs();
        let sensitivity = (row.score - linear).abs() + growth * (row.score.abs() + linear.abs());
        ([], [magnitude, sensitivity * moved])
    }
}

/// `ψ'(η̂+s) − ψ'(η̂)` and `ψ''(η̂+s)`.
struct Derivatives<F>(PhantomData<F>);
impl<F: DisplacedRow> RowKernel<0, 5, 2, 0> for Derivatives<F> {
    #[inline(always)]
    fn at(row: Row<0, 5, 2>) -> ([f64; 2], [f64; 0]) {
        let [s, toward, tail, scale, curvature] = row.inputs;
        let row = F::displaced(s, ModeRow { toward, tail, scale, curvature });
        ([row.score, row.curvature], [])
    }
}

/// `sweep_rows::<$kernel<F>, …>` at the family's `F`.
macro_rules! sweep {
    ($rows:expr, $kernel:ident, $($argument:expr),*) => {
        match $rows.family {
            Family::BinomialLogit => sweep_rows::<$kernel<BinomialLogit>, _, _, _, _>($($argument),*),
            Family::PoissonLog => sweep_rows::<$kernel<PoissonLog>, _, _, _, _>($($argument),*),
        }
    };
}

/// The rows of a canonical family at the mode, a column per field of [`ModeRow`].
pub(crate) struct CanonicalRows {
    family: Family,
    weight: Vec<f64>,
    toward: Vec<f64>,
    tail: Vec<f64>,
    scale: Vec<f64>,
    curvature: Vec<f64>,
}

impl CanonicalRows {
    /// `None` for a family without the closed form.
    pub(crate) fn new(
        likelihood: &GlmLikelihoodSpec,
        inverse_link: &InverseLink,
        eta_hat: ArrayView1<'_, f64>,
        prior_weights: ArrayView1<'_, f64>,
        phi: f64,
    ) -> Option<Self> {
        let family = match (&likelihood.spec.response, inverse_link) {
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Logit)) => Family::BinomialLogit,
            (ResponseFamily::Poisson, InverseLink::Standard(StandardLink::Log)) => Family::PoissonLog,
            _ => return None,
        };
        let column = || Vec::with_capacity(eta_hat.len());
        let mut rows = Self {
            family,
            weight: column(),
            toward: column(),
            tail: column(),
            scale: column(),
            curvature: column(),
        };
        for (&eta, prior_weight) in eta_hat.iter().zip(prior_weights) {
            let weight = prior_weight / phi;
            let ModeRow { toward, tail, scale, curvature } = family.mode_row(weight, eta);
            rows.weight.push(weight);
            rows.toward.push(toward);
            rows.tail.push(tail);
            rows.scale.push(scale);
            rows.curvature.push(curvature);
        }
        Some(rows)
    }

    /// `ΔF` at the displacement `s`, with `ψ'(η̂+s)` written into `score`. Not
    /// finite where a row leaves the range of the closed form.
    pub(crate) fn excess(&self, s: &[f64], weights_obs: &[f64], base_score: &[f64], score: &mut [f64]) -> f64 {
        let Self { toward, tail, scale, curvature, .. } = self;
        let [excess] = sweep!(
            self,
            Excess,
            [],
            [s, weights_obs, base_score, toward, tail, scale, curvature],
            [score]
        );
        excess
    }

    /// The rounding band of [`Self::excess`] at an `s` that rounds within
    /// `design_growth·moved`.
    pub(crate) fn excess_band(&self, s: &[f64], weights_obs: &[f64], moved: &[f64], design_growth: f64) -> f64 {
        let Self { toward, tail, scale, curvature, .. } = self;
        let [magnitude, design] = sweep!(
            self,
            Band,
            [accumulation_growth(ROW_ROUNDINGS)],
            [s, weights_obs, moved, toward, tail, scale, curvature],
            []
        );
        compensated_band(ROW_ROUNDINGS, magnitude) + design_growth * design
    }

    /// `ψ'(η̂+s) − ψ'(η̂)` into `score` and `ψ''(η̂+s)` into `curvature` on the rows
    /// `rows`. A row past the range of the closed form is evaluated at `η̂+s`.
    pub(crate) fn displaced(
        &self,
        rows: Range<usize>,
        eta_hat: ArrayView1<'_, f64>,
        s: &[f64],
        score: &mut [f64],
        curvature: &mut [f64],
    ) {
        let [toward, tail, scale, at_mode] =
            [&self.toward, &self.tail, &self.scale, &self.curvature].map(|column| &column[rows.clone()]);
        sweep!(self, Derivatives, [], [s, toward, tail, scale, at_mode], [&mut *score, &mut *curvature]);
        for (k, i) in rows.enumerate() {
            if !(score[k].is_finite() && curvature[k].is_finite()) {
                let (weight, eta) = (self.weight[i], eta_hat[i]);
                score[k] = self.family.mean(weight, eta + s[k]) - self.family.mean(weight, eta);
                curvature[k] = self.family.mode_row(weight, eta + s[k]).curvature;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::LikelihoodSpec;
    use ndarray::Array1;

    fn likelihood(response: ResponseFamily, link: StandardLink) -> GlmLikelihoodSpec {
        GlmLikelihoodSpec::canonical(LikelihoodSpec::new(response, InverseLink::Standard(link)))
    }

    /// Each row alone, so no other row's rounding hides its error, against the
    /// integral `∫₀ˢ (s − v)(ψ''(η̂+v) − W) dv` by 64-point Gauss–Legendre: a sum
    /// of terms that do not cancel at small `s`.
    #[test]
    fn rows_match_the_integral_of_their_curvature() {
        let (nodes, weights) = gam_math::special::gauss_legendre(64);
        let mut checked = 0;
        for (response, link) in [
            (ResponseFamily::Binomial, StandardLink::Logit),
            (ResponseFamily::Poisson, StandardLink::Log),
        ] {
            let likelihood = likelihood(response, link);
            let inverse_link = likelihood.spec.link.clone();
            for eta in [-35.0, -3.0, -0.4, 0.0, 0.7, 4.0, 30.0] {
                for s in [-6.0, -0.8, -1.0e-3, 1.0e-3, 0.5, 5.0] {
                    let eta_hat = Array1::from_elem(1, eta);
                    let prior = Array1::from_elem(1, 1.7);
                    let rows = CanonicalRows::new(&likelihood, &inverse_link, eta_hat.view(), prior.view(), 0.9)
                        .expect("a canonical family");
                    let displaced = |v: f64| {
                        let (mut score, mut curvature) = ([0.0], [0.0]);
                        rows.displaced(0..1, eta_hat.view(), &[v], &mut score, &mut curvature);
                        (score[0], curvature[0])
                    };
                    let curvature = |v: f64| displaced(v).1;
                    let weight = curvature(0.0);
                    let integral = |f: &dyn Fn(f64) -> f64| -> f64 {
                        nodes.iter().zip(&weights).map(|(x, w)| 0.5 * s * w * f(0.5 * s * (1.0 + x))).sum()
                    };
                    let expected = integral(&|v| (s - v) * (curvature(v) - weight));
                    let expected_score = integral(&curvature);
                    let mut score = [0.0];
                    let excess = rows.excess(&[s], &[weight], &[0.0], &mut score);
                    let band = rows.excess_band(&[s], &[weight], &[0.0], 0.0);
                    assert!(
                        (excess - expected).abs() <= 1e-11 * expected.abs() + band,
                        "{:?} η={eta} s={s}: {excess:e} against {expected:e}, band {band:e}",
                        rows.family
                    );
                    assert!((score[0] - expected_score).abs() <= 1e-12 * expected_score.abs());
                    assert_eq!(displaced(s).0, score[0]);
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 84);
    }

    #[test]
    fn a_displacement_past_the_exponential_is_reported_and_its_derivatives_still_read() {
        let likelihood = likelihood(ResponseFamily::Binomial, StandardLink::Logit);
        let eta_hat = Array1::from_vec(vec![0.3, -0.2]);
        let prior = Array1::ones(2);
        let rows =
            CanonicalRows::new(&likelihood, &likelihood.spec.link, eta_hat.view(), prior.view(), 1.0).unwrap();
        let s = [0.5, -900.0];
        let mut out = [f64::NAN; 2];
        assert!(!rows.excess(&s, &[0.2, 0.2], &[0.0, 0.0], &mut out).is_finite());
        let mut score = [f64::NAN; 2];
        rows.displaced(0..2, eta_hat.view(), &s, &mut score, &mut out);
        let mean = |eta: f64| 1.0 / (1.0 + (-eta).exp());
        approx::assert_relative_eq!(out[0], mean(0.8) * (1.0 - mean(0.8)), max_relative = 1e-14);
        approx::assert_relative_eq!(score[0], mean(0.8) - mean(0.3), max_relative = 1e-14);
        assert_eq!((score[1], out[1]), (-mean(-0.2), 0.0));
        // A later range of rows reads its own rows.
        rows.displaced(1..2, eta_hat.view(), &s[1..], &mut score[..1], &mut out[..1]);
        assert_eq!((score[0], out[0]), (-mean(-0.2), 0.0));
    }
}

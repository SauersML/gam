//! The families whose #784 excess has a closed form that runs in vector lanes:
//! the canonical ones ([`CanonicalRows`]) and the binomial probit.
//!
//! With `L(q) = −ln Φ(q)` and `m(q) = φ(q)/Φ(q) = −L'(q)`, a probit row of `a`
//! successes and `b` failures (each on the likelihood scale) is
//!
//! ```text
//!   ψ(η) = a L(η) + b L(−η),   ψ'(η) = b m(−η) − a m(η),
//!   ψ''(η) = a m(η)(m(η) + η) + b m(−η)(m(−η) − η).
//! ```
//!
//! All six terms come from one scaled tail and one exponential
//! ([`neg_log_cdf_and_mills`]), where the row oracle spends several library calls.

use super::canonical_rows::CanonicalRows;
use gam_linalg::roundoff::{accumulation_growth, compensated_band};
use gam_math::branch_free::{NORMAL_TAIL_ROUNDINGS, Row, RowKernel, neg_log_cdf_and_mills, sweep_rows};
use gam_problem::{GlmLikelihoodSpec, InverseLink, ResponseFamily, StandardLink};
use ndarray::ArrayView1;
use std::ops::Range;

pub(crate) enum ClosedRows {
    Canonical(CanonicalRows),
    Probit(ProbitRows),
}

impl ClosedRows {
    /// `None` for a family without a closed form.
    pub(crate) fn new(
        likelihood: &GlmLikelihoodSpec,
        inverse_link: &InverseLink,
        eta_hat: ArrayView1<'_, f64>,
        y: ArrayView1<'_, f64>,
        prior_weights: ArrayView1<'_, f64>,
        phi: f64,
    ) -> Option<Self> {
        match (&likelihood.spec.response, inverse_link) {
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Probit)) => {
                Some(Self::Probit(ProbitRows::new(eta_hat, y, prior_weights, phi)))
            }
            _ => CanonicalRows::new(likelihood, inverse_link, eta_hat, prior_weights, phi)
                .map(Self::Canonical),
        }
    }

    /// Whether the expected curvature is the observed one.
    pub(crate) fn is_canonical(&self) -> bool {
        matches!(self, Self::Canonical(_))
    }

    /// `ΔF` at the displacement `s`, with `ψ'(η̂+s)` written into `score`. Not
    /// finite where a row leaves the range of the closed form.
    pub(crate) fn excess(&self, s: &[f64], weights_obs: &[f64], base_score: &[f64], score: &mut [f64]) -> f64 {
        match self {
            Self::Canonical(rows) => rows.excess(s, weights_obs, base_score, score),
            Self::Probit(rows) => rows.excess(s, weights_obs, score),
        }
    }

    /// The rounding band of [`Self::excess`] at an `s` that rounds within
    /// `design_growth·moved`.
    pub(crate) fn excess_band(&self, s: &[f64], weights_obs: &[f64], moved: &[f64], design_growth: f64) -> f64 {
        match self {
            Self::Canonical(rows) => rows.excess_band(s, weights_obs, moved, design_growth),
            Self::Probit(rows) => rows.excess_band(s, weights_obs, moved, design_growth),
        }
    }

    /// `ψ'(η̂+s) − ψ'(η̂)` into `score` and `ψ''(η̂+s)` into `curvature` on the rows
    /// `rows`.
    pub(crate) fn displaced(
        &self,
        rows: Range<usize>,
        eta_hat: ArrayView1<'_, f64>,
        s: &[f64],
        score: &mut [f64],
        curvature: &mut [f64],
    ) {
        match self {
            Self::Canonical(canonical) => canonical.displaced(rows, eta_hat, s, score, curvature),
            Self::Probit(probit) => probit.displaced(rows, s, score, curvature),
        }
    }
}

/// The roundings behind one row's `ψ`, against the magnitudes [`Band`] sums: the
/// tail's, two to weigh and join its two terms, one for `η̂+s`, and the five that
/// take off the linear and the quadratic term.
const ROW_ROUNDINGS: usize = NORMAL_TAIL_ROUNDINGS + 8;

/// `ψ`, `ψ'` and `ψ''` at `eta`.
#[inline(always)]
fn probit_row(eta: f64, successes: f64, failures: f64) -> [f64; 3] {
    let [(success, success_mills), (failure, failure_mills)] = neg_log_cdf_and_mills(eta);
    let (up, down) = (failures * failure_mills, successes * success_mills);
    [
        successes * success + failures * failure,
        up - down,
        down * (success_mills + eta) + up * (failure_mills - eta),
    ]
}

/// The excess row and the displaced score `ψ'(η̂+s)`.
struct Excess;
impl RowKernel<0, 7, 1, 1> for Excess {
    #[inline(always)]
    fn at(row: Row<0, 7, 1>) -> ([f64; 1], [f64; 1]) {
        let [s, weight, eta, successes, failures, at_mode, slope] = row.inputs;
        let [value, score, _] = probit_row(eta + s, successes, failures);
        ([score], [(value - at_mode) - slope * s - 0.5 * (weight * s) * s])
    }
}

/// The magnitude each excess row's rounding is relative to, and the excess's
/// first-order response to a move of `s` by `moved`.
struct Band;
impl RowKernel<1, 8, 0, 2> for Band {
    #[inline(always)]
    fn at(row: Row<1, 8, 0>) -> ([f64; 0], [f64; 2]) {
        let [growth] = row.parameters;
        let [s, weight, moved, eta, successes, failures, at_mode, slope] = row.inputs;
        let [value, score, _] = probit_row(eta + s, successes, failures);
        let linear = weight * s;
        let magnitude =
            value + at_mode + (slope * s).abs() + 0.5 * (linear * s).abs() + (score * (eta + s)).abs();
        let sensitivity =
            (score - slope - linear).abs() + growth * (score.abs() + slope.abs() + linear.abs());
        ([], [magnitude, sensitivity * moved])
    }
}

/// `ψ'(η̂+s) − ψ'(η̂)` and `ψ''(η̂+s)`.
struct Derivatives;
impl RowKernel<0, 5, 2, 0> for Derivatives {
    #[inline(always)]
    fn at(row: Row<0, 5, 2>) -> ([f64; 2], [f64; 0]) {
        let [s, eta, successes, failures, slope] = row.inputs;
        let [_, score, curvature] = probit_row(eta + s, successes, failures);
        ([score - slope, curvature], [])
    }
}

/// The rows of a binomial probit at the mode.
pub(crate) struct ProbitRows {
    eta: Vec<f64>,
    successes: Vec<f64>,
    failures: Vec<f64>,
    /// `ψ(η̂)` and `ψ'(η̂)`, from the same expression as the displaced rows, so an
    /// excess at `s = 0` is zero.
    value: Vec<f64>,
    slope: Vec<f64>,
}

impl ProbitRows {
    fn new(eta_hat: ArrayView1<'_, f64>, y: ArrayView1<'_, f64>, prior_weights: ArrayView1<'_, f64>, phi: f64) -> Self {
        let n = eta_hat.len();
        let column = || Vec::with_capacity(n);
        let mut rows =
            Self { eta: eta_hat.to_vec(), successes: column(), failures: column(), value: column(), slope: column() };
        for ((&eta, &y), &prior_weight) in eta_hat.iter().zip(y).zip(prior_weights) {
            let weight = prior_weight / phi;
            let (successes, failures) = (weight * y, weight * (1.0 - y));
            let [value, slope, _] = probit_row(eta, successes, failures);
            rows.successes.push(successes);
            rows.failures.push(failures);
            rows.value.push(value);
            rows.slope.push(slope);
        }
        rows
    }

    fn excess(&self, s: &[f64], weights_obs: &[f64], score: &mut [f64]) -> f64 {
        let Self { eta, successes, failures, value, slope } = self;
        let inputs: [&[f64]; 7] = [s, weights_obs, eta, successes, failures, value, slope];
        let [excess] = sweep_rows::<Excess, 0, 7, 1, 1>([], inputs, [score]);
        excess
    }

    fn excess_band(&self, s: &[f64], weights_obs: &[f64], moved: &[f64], design_growth: f64) -> f64 {
        let Self { eta, successes, failures, value, slope } = self;
        let inputs: [&[f64]; 8] = [s, weights_obs, moved, eta, successes, failures, value, slope];
        let [magnitude, design] =
            sweep_rows::<Band, 1, 8, 0, 2>([accumulation_growth(ROW_ROUNDINGS)], inputs, []);
        compensated_band(ROW_ROUNDINGS, magnitude) + design_growth * design
    }

    fn displaced(&self, rows: Range<usize>, s: &[f64], score: &mut [f64], curvature: &mut [f64]) {
        let [eta, successes, failures, slope] =
            [&self.eta, &self.successes, &self.failures, &self.slope].map(|column| &column[rows.clone()]);
        sweep_rows::<Derivatives, 0, 5, 2, 0>([], [s, eta, successes, failures, slope], [score, curvature]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr1;

    /// Each row alone, so no other row's rounding hides its error, against the
    /// integral `∫₀ˢ (s − v)(ψ''(η̂+v) − W) dv` by 64-point Gauss–Legendre: a sum
    /// of terms that do not cancel at small `s`. The derivatives are read against
    /// the scalar tower of `ln Φ`.
    #[test]
    fn probit_rows_match_the_integral_of_their_curvature() {
        let (nodes, weights) = gam_math::special::gauss_legendre(64);
        let tower = gam_math::probability::normal_logcdf_derivatives;
        let mut checked = 0;
        for y in [0.0, 1.0, 0.3] {
            for eta in [-9.0, -3.0, -0.4, 0.0, 0.7, 4.0, 8.0] {
                for s in [-3.0, -0.8, -1.0e-3, 1.0e-3, 0.5, 2.5] {
                    let (prior, phi) = (1.7, 0.9);
                    let rows = ProbitRows::new(arr1(&[eta]).view(), arr1(&[y]).view(), arr1(&[prior]).view(), phi);
                    let curvature = |v: f64| {
                        let (up, down) = (tower(eta + v), tower(-eta - v));
                        -prior / phi * (y * up[2] + (1.0 - y) * down[2])
                    };
                    let weight = curvature(0.0);
                    let integral = |f: &dyn Fn(f64) -> f64| -> f64 {
                        nodes.iter().zip(&weights).map(|(x, w)| 0.5 * s * w * f(0.5 * s * (1.0 + x))).sum()
                    };
                    let expected = integral(&|v| (s - v) * (curvature(v) - weight));
                    let mut score = [0.0];
                    let excess = rows.excess(&[s], &[weight], &mut score);
                    let band = rows.excess_band(&[s], &[weight], &[0.0], 0.0);
                    assert!(
                        (excess - expected).abs() <= 1e-11 * expected.abs() + band,
                        "y={y} η={eta} s={s}: {excess:e} against {expected:e}, band {band:e}"
                    );
                    let (mut moved, mut displaced) = ([0.0], [0.0]);
                    rows.displaced(0..1, &[s], &mut moved, &mut displaced);
                    let scale = eta.abs() + s.abs() + 1.0;
                    let allowed = 64.0 * f64::EPSILON * scale * scale * prior / phi;
                    assert!((displaced[0] - curvature(s)).abs() <= allowed, "ψ'' y={y} η={eta} s={s}");
                    assert!((moved[0] - integral(&curvature)).abs() <= allowed, "ψ' y={y} η={eta} s={s}");
                    assert_eq!(score[0] - rows.slope[0], moved[0]);
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 126);
    }
}

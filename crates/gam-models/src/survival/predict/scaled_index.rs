//! One cell of a location-scale survival surface when the coefficients are jointly normal.
//!
//! With location `m`, log scale `s` and time transform `h`, put `u = h − m`. The index and its rate
//! are
//!
//! ```text
//! η = e^{−s}·u,    η' = e^{−s}·(u' − u·s'),
//! ```
//!
//! and `(u, s, u', s')` is linear in the coefficients. The moments are an integral over `s` of an
//! integral over `u` given `s`.
//!
//! A survival far in its tail owes its mean to coefficients many deviations out. At an index of
//! `8 ± 1` it is `7.7e-9`, nearly all of it from indices near 4, where nodes drawn from the
//! posterior do not lie. Both integrals go outwards until nothing further out can matter.

use std::array::from_fn;

use gam_linalg::roundoff::accumulation_band;
use gam_math::probability::normal_pdf;
use gam_solve::quadrature::QuadratureContext;

use super::surface::CellPosterior;
use super::*;
use crate::sigma_link::exp_sigma_inverse_from_eta_scalar;

/// `(u, d, u', s')` of a cell, `d` the deviation of the log scale from its mean and `u` and `u'` in
/// units of the scale there.
pub(super) struct ScaledIndexCell {
    /// The mean of `d` is zero.
    mean: [f64; 4],
    covariance: [[f64; 4]; 4],
}

impl ScaledIndexCell {
    /// From the values of `(u, s, u', s')` at the posterior mean of the coefficients, their
    /// gradients in the coefficients, and the coefficients' covariance.
    pub(super) fn new(
        values: [f64; 4],
        gradients: &Array2<f64>,
        covariance: &Array2<f64>,
    ) -> Result<Self, String> {
        let projected = gradients.dot(covariance).dot(&gradients.t());
        if let Some(entry) = projected.iter().chain(&values).find(|entry| !entry.is_finite()) {
            return Err(format!("a location-scale cell has a projected coefficient law of {entry}"));
        }
        let inverse_scale = exp_sigma_inverse_from_eta_scalar(values[1]);
        let unit = [inverse_scale, 1.0, inverse_scale, 1.0];
        let mut mean: [f64; 4] = from_fn(|a| unit[a] * values[a]);
        mean[1] = 0.0;
        Ok(Self {
            mean,
            covariance: from_fn(|a| {
                from_fn(|b| unit[a] * unit[b] * 0.5 * (projected[[a, b]] + projected[[b, a]]))
            }),
        })
    }

    /// `law(η, η')` is `(S, f)`. The rates enter through `f` alone, which is linear in them, so
    /// their mean given `(u, s)` stands for them and `E f` is the decline of `E S`.
    ///
    /// The band is the central interval of `η` carried through the decreasing `S` (gam#3560).
    pub(super) fn posterior(
        &self,
        quadrature: &QuadratureContext,
        band_level: Option<f64>,
        law: impl Fn(f64, f64) -> Result<(f64, f64), String>,
    ) -> Result<CellPosterior, String> {
        let [index, _, location_rate, scale_rate] = self.mean;
        let covariance = &self.covariance;
        let spread = covariance[1][1];
        // The regressions on `d`, and what they leave of the covariances with `u`.
        let slope = |a: usize| if spread > 0.0 { covariance[a][1] / spread } else { 0.0 };
        let left = |a: usize| covariance[a][0] - slope(a) * covariance[1][0];
        let variance = left(0);
        let certain = variance <= accumulation_band(2, covariance[0][0]);
        let deviation = if certain { 0.0 } else { variance.sqrt() };
        let along = |a: usize| if certain { 0.0 } else { left(a) / deviation };
        let (slopes, along) = ([0, 2, 3].map(slope), [2, 3].map(along));

        let at_mean = law(index, 0.0)?.0;
        let given = |d: f64| {
            let inverse_scale = (-d).exp();
            let centre = index + slopes[0] * d;
            let rates = [location_rate + slopes[1] * d, scale_rate + slopes[2] * d];
            let at = |z: f64| {
                let u = centre + deviation * z;
                let [u_rate, s_rate] = from_fn(|k| rates[k] + along[k] * z);
                let (survival, density) =
                    law(inverse_scale * u, inverse_scale * (u_rate - u * s_rate))?;
                let (survival, eta) = (survival - at_mean, inverse_scale * u - index);
                Ok([survival, survival * survival, density, eta, eta * eta])
            };
            if certain { at(0.0) } else { standard_normal_average(at) }
        };
        let averages = if spread > 0.0 {
            standard_normal_average(|z| given(spread.sqrt() * z))?
        } else {
            given(0.0)?
        };
        if averages.iter().any(|average| !average.is_finite()) {
            return Err(format!(
                "a location-scale cell with index {index} has no finite posterior moments"
            ));
        }
        let [survival, survival_square, density, eta, eta_square] = averages;
        let moment = |origin: f64, first: f64, second: f64| {
            PosteriorMoment::from_mean_variance(origin + first, (second - first * first).max(0.0))
        };
        let mean = at_mean + survival;
        let band = match band_level {
            None => (mean, mean),
            Some(level) => {
                let primaries = [0, 1].map(|a| [0, 1].map(|b| covariance[a][b]));
                let (low, high) = bivariate_central_interval(
                    quadrature,
                    [index, 0.0],
                    primaries,
                    level,
                    |u, d| Ok((-d).exp() * u),
                )?;
                (law(high, 0.0)?.0, law(low, 0.0)?.0)
            }
        };
        Ok(CellPosterior {
            survival: moment(at_mean, survival, survival_square),
            density,
            eta: moment(index, eta, eta_square),
            band,
        })
    }
}

/// The averages of `S − S₀`, `(S − S₀)²`, `f`, `η − η₀` and `(η − η₀)²`, where `S₀` and `η₀` are the
/// values at the mean of the coefficients.
type Averages = [f64; 5];

/// Halving the step of the rule squares its error on a smooth integrand, so when two sums agree to
/// this the finer one is right to rounding.
const AGREEMENT: f64 = 1e-6;

/// The part of a sum that may be left out beyond its last node, below the error of a settled sum.
const NEGLIGIBLE: f64 = AGREEMENT * AGREEMENT;

/// Nodes this close place a jump, the least smooth integrand there is, to a hundredth of a deviation.
const FINEST_STEP: f64 = 1.0 / 128.0;

/// `E[f(Z)]` of a standard normal `Z` by the trapezoidal rule. Its step is halved until every sum
/// agrees with its last value, relative to `E|f(Z)|`.
fn standard_normal_average(
    f: impl Fn(f64) -> Result<Averages, String>,
) -> Result<Averages, String> {
    let mut magnitude = [0.0_f64; 5];
    // Sums over `±first, ±(first + step), …` until the terms no longer matter, and would not even
    // if `(S − S₀)²`, whose average is the smallest, were one from there on.
    let mut outwards = |first: f64, step: f64| -> Result<(Averages, Averages), String> {
        let mut sum = [0.0_f64; 5];
        let mut z = first;
        loop {
            // The centre is its own mirror image.
            let share = if z == 0.0 { 0.5 } else { 1.0 };
            let weight = share * normal_pdf(z);
            let mut matters = false;
            if weight > 0.0 {
                for values in [f(z)?, f(-z)?] {
                    for (k, value) in values.into_iter().enumerate() {
                        let term = weight * value;
                        sum[k] += term;
                        magnitude[k] += term.abs();
                        matters |= term.abs() > NEGLIGIBLE * magnitude[k];
                    }
                }
                matters |= weight > NEGLIGIBLE * magnitude[1];
            }
            if !matters {
                return Ok((sum, magnitude));
            }
            z += step;
        }
    };
    let mut step = 1.0;
    let (mut sum, _) = outwards(0.0, step)?;
    loop {
        let (between, magnitude) = outwards(0.5 * step, step)?;
        let apart =
            (0..5).any(|k| (between[k] - sum[k]).abs() > AGREEMENT * magnitude[k]);
        for k in 0..5 {
            sum[k] += between[k];
        }
        step *= 0.5;
        if !apart || step <= FINEST_STEP {
            return Ok(sum.map(|total| total * step));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn probit(index: f64, rate: f64) -> Result<(f64, f64), String> {
        Ok((probit_survival(index), normal_pdf(index) * rate))
    }

    fn logistic(index: f64, rate: f64) -> Result<(f64, f64), String> {
        let survival = 1.0 / (1.0 + index.exp());
        Ok((survival, survival * (1.0 - survival) * rate))
    }

    fn close(found: f64, expected: f64, relative: f64, what: &str) {
        assert!(
            (found - expected).abs() <= relative * expected.abs(),
            "{what}: {found:e} instead of {expected:e}"
        );
    }

    /// With a known scale `E S = Φ(−μ/r)` and `E f = φ(μ/r)/r` for the index `μ ± σ`, its rate one
    /// and `r = sqrt(1 + σ²)`, whatever the scale is.
    #[test]
    fn a_probit_tail_is_exact() {
        let quadrature = QuadratureContext::new();
        for (index, deviation) in
            [(6.0, 1.0), (8.0, 1.0), (12.0, 2.0), (20.0, 0.5), (0.5, 5.0), (1.0, 10.0), (-6.0, 1.0)]
        {
            let wide = f64::hypot(1.0, deviation);
            let mean = probit_survival(index / wide);
            let step = 1e-3;
            let variance: f64 = (-30_000..=30_000)
                .map(|node| step * f64::from(node))
                .map(|z| (z, probit_survival(index + deviation * z) - mean))
                .map(|(z, error)| step * normal_pdf(z) * error * error)
                .sum();
            for scale in [1.0_f64, 0.02, 40.0] {
                let mut covariance = Array2::<f64>::zeros((4, 4));
                covariance[[0, 0]] = (scale * deviation).powi(2);
                let values = [scale * index, scale.ln(), scale, 0.0];
                let cell = ScaledIndexCell::new(values, &Array2::eye(4), &covariance).expect("a cell");
                let found = cell.posterior(&quadrature, None, probit).expect("moments");
                let what = format!("index {index} ± {deviation} at scale {scale}");
                close(found.survival.mean(), mean, 1e-9, &what);
                close(found.survival.variance(), variance, 1e-6, &what);
                close(found.density, normal_pdf(index / wide) / wide, 1e-9, &what);
                close(found.eta.mean(), index, 1e-9, &what);
                close(found.eta.variance().sqrt(), deviation, 1e-9, &what);
            }
        }
    }

    /// `E f = −dE[S]/dt` with every pair of `(u, s, u', s')` correlated: moving the cell along its
    /// own rates changes its mean survival by its density.
    #[test]
    fn the_density_is_the_decline_of_the_mean_survival() {
        let quadrature = QuadratureContext::new();
        let factor = array![
            [0.90, 0.00, 0.00, 0.00],
            [0.08, 0.24, 0.00, 0.00],
            [0.30, -0.20, 0.50, 0.00],
            [-0.05, 0.04, 0.03, 0.10]
        ];
        let covariance = factor.dot(&factor.t());
        for index in [-1.0, 1.5, 5.0] {
            let values = array![index, 0.2, 1.3, 0.15];
            for law in [probit, logistic] {
                let at = |time: f64| {
                    let mut gradients = Array2::<f64>::eye(4);
                    gradients[[0, 2]] = time;
                    gradients[[1, 3]] = time;
                    let moved = gradients.dot(&values);
                    ScaledIndexCell::new(from_fn(|k| moved[k]), &gradients, &covariance)
                        .expect("a cell")
                        .posterior(&quadrature, None, law)
                        .expect("moments")
                };
                let step = 1e-4;
                let decline = at(-step).survival.mean() - at(step).survival.mean();
                close(at(0.0).density, decline / (2.0 * step), 1e-4, &format!("index {index}"));
            }
        }
    }

    /// With an uncertain scale the moments are those of a fine sum over the plane of `(u, s)`.
    #[test]
    fn an_uncertain_scale_is_integrated_into_the_tail() {
        for (index, deviation, spread, correlation) in
            [(1.0, 0.3, 0.1, 0.3), (8.0, 1.0, 0.1, -0.5), (12.0, 1.0, 0.3, 0.5)]
        {
            let across = deviation * f64::sqrt(1.0 - correlation * correlation);
            let step = 0.125;
            let axis = || (-96..=96).map(|node| step * f64::from(node));
            let plane = |of: &dyn Fn(f64) -> f64| -> f64 {
                axis()
                    .flat_map(|d| axis().map(move |z| (d, z)))
                    .map(|(d, z)| {
                        let u = index + correlation * deviation * d + across * z;
                        let survival = probit_survival((-spread * d).exp() * u);
                        step * step * normal_pdf(d) * normal_pdf(z) * of(survival)
                    })
                    .sum()
            };
            let mean = plane(&|survival| survival);
            let variance = plane(&|survival| (survival - mean).powi(2));
            let mut covariance = Array2::<f64>::zeros((4, 4));
            covariance[[0, 0]] = deviation * deviation;
            covariance[[1, 1]] = spread * spread;
            covariance[[0, 1]] = correlation * deviation * spread;
            covariance[[1, 0]] = covariance[[0, 1]];
            let found = ScaledIndexCell::new([index, 0.0, 1.0, 0.0], &Array2::eye(4), &covariance)
                .expect("a cell")
                .posterior(&QuadratureContext::new(), None, probit)
                .expect("moments")
                .survival;
            let what = format!("index {index} ± {deviation}, log scale ± {spread}");
            close(found.mean(), mean, 1e-9, &what);
            close(found.variance(), variance, 1e-8, &what);
        }
    }

    /// With a known scale the band is the image of `μ ± z·σ`.
    #[test]
    fn the_band_is_the_image_of_the_index_interval() {
        let mut covariance = Array2::<f64>::zeros((4, 4));
        covariance[[0, 0]] = 0.25;
        let band = ScaledIndexCell::new([1.0, 0.0, 1.0, 0.0], &Array2::eye(4), &covariance)
            .expect("a cell")
            .posterior(&QuadratureContext::new(), Some(0.95), probit)
            .expect("a band")
            .band;
        let z = gam_math::probability::standard_normal_quantile(0.975).expect("a quantile");
        close(band.0, probit_survival(1.0 + 0.5 * z), 1e-6, "the lower end");
        close(band.1, probit_survival(1.0 - 0.5 * z), 1e-6, "the upper end");
    }
}

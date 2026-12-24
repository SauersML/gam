//! The binomial location-scale model: `P(Y = 1) = g⁻¹(η)` with `η = w(q)`, `q = −t/σ` and
//! `σ = exp(s)`, for the linear predictors `t` of the threshold and `s` of the scale, and `w` the
//! fitted link warp when there is one.

use crate::predict::PredictInput;
use crate::predict::linalg::{PredictionCovarianceBackend, block_gradient};
use crate::predict::linear_block::{LinearBlock, second_design, second_predictor};
use crate::predict::observation::MeanMoments;
use crate::predict::predictor::{
    EtaPosterior, Predictor, QUADRATURE, ScoreDerivative, add_to, bivariate_expectations,
    expectations_given_second,
};
use gam_models::family_runtime::{ResolvedFamilyStrategy, strategy_for_spec};
use gam_models::inference::model::SavedLinkWiggleRuntime;
use gam_problem::{EstimationError, InverseLink, LikelihoodSpec, ResponseFamily};
use gam_solve::quadrature::GhqValue;
use ndarray::{Array1, Array2, Axis, arr2, concatenate, s, stack};
use std::ops::Range;

/// The coefficients are `[threshold | log σ | link warp]`.
#[derive(Clone)]
pub(crate) struct BinomialLocationScalePredictor {
    pub(crate) beta_threshold: Array1<f64>,
    pub(crate) beta_noise: Array1<f64>,
    pub(crate) inverse_link: InverseLink,
    pub(crate) link_wiggle: Option<SavedLinkWiggleRuntime>,
}

/// `|q|` past which every inverse link has reached its limit. It keeps `q` finite where `σ`
/// underflows.
const SATURATED_ARGUMENT: f64 = 1e6;

/// `q = −t/σ`, with `∂q/∂t` and `∂q/∂s`, which are zero where `q` is held at its bound.
fn standardized_argument(threshold: f64, log_sigma: f64) -> (f64, f64, f64) {
    let sigma = log_sigma.exp().max(f64::MIN_POSITIVE);
    let argument = -threshold / sigma;
    if argument.abs() < SATURATED_ARGUMENT {
        (argument, -1.0 / sigma, -argument)
    } else {
        (argument.clamp(-SATURATED_ARGUMENT, SATURATED_ARGUMENT), 0.0, 0.0)
    }
}

/// `A⁺` of a positive semidefinite `A = [[a, b], [b, c]]`. A direction whose eigenvalue is within
/// roundoff of zero is certain and carries nothing to condition on.
fn pseudo_inverse_2x2(a: f64, b: f64, c: f64) -> [[f64; 2]; 2] {
    let half_trace = 0.5 * (a + c);
    let radius = (0.5 * (a - c)).hypot(b);
    let largest = half_trace + radius;
    if !(largest > 0.0) {
        return [[0.0; 2]; 2];
    }
    if half_trace - radius > 2.0 * f64::EPSILON * largest {
        let determinant = a * c - b * b;
        return [[c / determinant, -b / determinant], [-b / determinant, a / determinant]];
    }
    // `v·vᵀ/λ` for the leading eigenvector, read off the larger row of `A − λ·I`.
    let (first, second) = ((b, largest - a), (largest - c, b));
    let (x, y) = if first.0.hypot(first.1) >= second.0.hypot(second.1) {
        first
    } else {
        second
    };
    let scale = 1.0 / (largest * (x * x + y * y));
    [[x * x * scale, x * y * scale], [x * y * scale, y * y * scale]]
}

/// The law of a row's warp coefficients given its `(t, s)`: the mean moves by `gain·(t − t̂, s − ŝ)`.
struct WarpGivenRow {
    gain: Array2<f64>,
    covariance: Array2<f64>,
}

impl BinomialLocationScalePredictor {
    fn threshold(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        LinearBlock {
            design: &input.design,
            offset: &input.offset,
            beta: &self.beta_threshold,
            warp: None,
        }
        .linear_predictor()
    }

    /// The gradients of `t` and `s` in the coefficients.
    fn predictor_gradients(
        &self,
        input: &PredictInput,
        rows: Range<usize>,
    ) -> Result<[Array2<f64>; 2], EstimationError> {
        let width = self.coefficients();
        Ok([
            block_gradient(&input.design, rows.clone(), 0, width)?,
            block_gradient(second_design(input)?, rows, self.beta_threshold.len(), width)?,
        ])
    }

    /// `E[f(m, sd)]` over the posterior of `(t, s)`, where `η | (t, s) ~ N(m, sd²)`: the warp's
    /// coefficients given `(t, s)` are Gaussian and `η` is linear in them. Without a warp `sd = 0`.
    fn expectations<R: GhqValue + Send>(
        &self,
        input: &PredictInput,
        covariance: &PredictionCovarianceBackend<'_>,
        f: impl Fn(usize, f64, f64) -> Result<R, EstimationError> + Sync,
    ) -> Result<Vec<R>, EstimationError> {
        let threshold = self.threshold(input)?;
        let log_sigma = second_predictor(input, &self.beta_noise)?;
        let gradients = |rows| self.predictor_gradients(input, rows);
        let warp = self
            .link_wiggle
            .as_ref()
            .map(|warp| {
                let given = self.warp_given_rows(covariance, &gradients, threshold.len())?;
                Ok::<_, EstimationError>((warp, given))
            })
            .transpose()?;
        bivariate_expectations(
            covariance,
            [&threshold, &log_sigma],
            &gradients,
            |row, t, s| {
                let (argument, _, _) = standardized_argument(t, s);
                let Some((warp, given)) = &warp else {
                    return f(row, argument, 0.0);
                };
                let basis = warp.basis_row_scalar(argument)?;
                let WarpGivenRow { gain, covariance } = &given[row];
                let moved = basis.dot(gain);
                let mean = argument
                    + basis.dot(&Array1::from(warp.beta.clone()))
                    + moved[0] * (t - threshold[row])
                    + moved[1] * (s - log_sigma[row]);
                let variance = basis.dot(&covariance.dot(&basis));
                // Conditioning leaves a direction of no variance at roundoff, on either side of zero.
                f(row, mean, if variance < 0.0 { 0.0 } else { variance.sqrt() })
            },
        )
    }

    fn warp_given_rows(
        &self,
        covariance: &PredictionCovarianceBackend<'_>,
        gradients: &impl Fn(Range<usize>) -> Result<[Array2<f64>; 2], EstimationError>,
        rows: usize,
    ) -> Result<Vec<WarpGivenRow>, EstimationError> {
        let width = self.coefficients();
        let start = self.beta_threshold.len() + self.beta_noise.len();
        let mut columns = Array2::zeros((width, width - start));
        columns.slice_mut(s![start.., ..]).diag_mut().fill(1.0);
        let columns = covariance
            .apply_columns(&columns)
            .map_err(EstimationError::InvalidInput)?;
        let marginal = columns.slice(s![start.., ..]);
        let [threshold, scale] = gradients(0..rows)?;
        let applied = covariance
            .apply_columns(&concatenate![Axis(1), threshold.t(), scale.t()])
            .map_err(EstimationError::InvalidInput)?;
        Ok((0..rows)
            .map(|row| {
                let (t, s) = (applied.column(row), applied.column(rows + row));
                let inverse = pseudo_inverse_2x2(
                    threshold.row(row).dot(&t),
                    0.5 * (threshold.row(row).dot(&s) + scale.row(row).dot(&t)),
                    scale.row(row).dot(&s),
                );
                let cross = stack![Axis(1), t.slice(s![start..]), s.slice(s![start..])];
                let gain = cross.dot(&arr2(&inverse));
                WarpGivenRow {
                    covariance: &marginal - &gain.dot(&cross.t()),
                    gain,
                }
            })
            .collect())
    }
}

impl Predictor for BinomialLocationScalePredictor {
    fn law(&self) -> ResolvedFamilyStrategy {
        strategy_for_spec(&LikelihoodSpec {
            response: ResponseFamily::Binomial,
            link: self.inverse_link.clone(),
        })
    }

    fn coefficients(&self) -> usize {
        self.beta_threshold.len()
            + self.beta_noise.len()
            + self.link_wiggle.as_ref().map_or(0, |warp| warp.beta.len())
    }

    fn moved(&self, shift: &Array1<f64>) -> Box<dyn Predictor> {
        let mut moved = self.clone();
        add_to(moved.beta_threshold.iter_mut().chain(&mut moved.beta_noise).chain(moved.link_wiggle.iter_mut().flat_map(|warp| &mut warp.beta)), shift);
        Box::new(moved)
    }

    fn linear_predictor(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        let mut argument = self.threshold(input)?;
        let log_sigma = second_predictor(input, &self.beta_noise)?;
        argument.zip_mut_with(&log_sigma, |t, &s| *t = standardized_argument(*t, s).0);
        match &self.link_wiggle {
            Some(warp) => Ok(warp.apply(&argument)?),
            None => Ok(argument),
        }
    }

    fn gradient(
        &self,
        input: &PredictInput,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, EstimationError> {
        let (scale_start, width) = (self.beta_threshold.len(), self.coefficients());
        let warp_start = scale_start + self.beta_noise.len();
        let mut by_threshold = block_gradient(&input.design, rows.clone(), 0, width)?;
        let mut by_scale = block_gradient(second_design(input)?, rows.clone(), scale_start, width)?;
        let threshold = by_threshold
            .slice(s![.., ..scale_start])
            .dot(&self.beta_threshold)
            + &input.offset.slice(s![rows.clone()]);
        let mut log_sigma = by_scale
            .slice(s![.., scale_start..warp_start])
            .dot(&self.beta_noise);
        if let Some(offset) = &input.offset_noise {
            log_sigma += &offset.slice(s![rows]);
        }
        let mut argument = Array1::zeros(threshold.len());
        for (row, (&t, &s)) in threshold.iter().zip(&log_sigma).enumerate() {
            let (value, slope_t, slope_s) = standardized_argument(t, s);
            argument[row] = value;
            by_threshold.row_mut(row).mapv_inplace(|entry| slope_t * entry);
            by_scale.row_mut(row).mapv_inplace(|entry| slope_s * entry);
        }
        let mut gradient = by_threshold + by_scale;
        if let Some(warp) = &self.link_wiggle {
            gradient *= &warp.derivative_q0(&argument)?.insert_axis(Axis(1));
            gradient
                .slice_mut(s![.., warp_start..])
                .assign(&warp.design(&argument)?);
        }
        Ok(gradient)
    }

    fn posterior_mean(
        &self,
        posterior: &EtaPosterior<'_>,
    ) -> Result<(Array1<f64>, Option<ScoreDerivative>), EstimationError> {
        let law = self.law();
        let EtaPosterior { input, covariance, .. } = *posterior;
        let mean = if self.link_wiggle.is_some() {
            self.expectations(input, covariance, |_, argument, error| {
                law.posterior_mean(&QUADRATURE, argument, error)
            })?
        } else {
            // Given `s` the argument is normal. A rule for both predictors would have to resolve
            // the step that `g⁻¹(−t/σ)` is in `t` where `σ` is small.
            expectations_given_second(
                covariance,
                [&self.threshold(input)?, &second_predictor(input, &self.beta_noise)?],
                |rows| self.predictor_gradients(input, rows),
                |_, s, t, error| {
                    let sigma = s.exp().max(f64::MIN_POSITIVE);
                    let scale = (1.0 / sigma).min(SATURATED_ARGUMENT / t.abs().max(error));
                    law.posterior_mean(&QUADRATURE, -scale * t, scale * error)
                },
            )?
        };
        Ok((Array1::from(mean), None))
    }

    fn posterior_moments(
        &self,
        posterior: &EtaPosterior<'_>,
    ) -> Result<MeanMoments, EstimationError> {
        let law = self.law();
        let centre = law.inverse_link_array(posterior.eta.view())?;
        let about = self.expectations(posterior.input, posterior.covariance, |row, argument, error| {
            let (mean, variance) = law.posterior_meanvariance(&QUADRATURE, argument, error)?;
            let deviation = mean - centre[row];
            Ok((deviation, variance + deviation * deviation))
        })?;
        Ok(MeanMoments::about(&centre, &about))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::test_support::{intercepts, mean_fit};
    use crate::predict::{BandRequest, InferenceCovarianceMode, RowTerms, with_posterior};
    use gam_math::probability::{normal_cdf, normal_pdf};
    use gam_problem::StandardLink;
    use gam_solve::model_types::UnifiedFitResult;
    use ndarray::array;

    /// Intercept-only blocks and, past the first two coefficients, a cubic warp.
    fn model(beta: &Array1<f64>) -> BinomialLocationScalePredictor {
        let warp = beta.slice(s![2..]).to_vec();
        BinomialLocationScalePredictor {
            beta_threshold: array![beta[0]],
            beta_noise: array![beta[1]],
            inverse_link: InverseLink::Standard(StandardLink::Probit),
            link_wiggle: (!warp.is_empty()).then(|| SavedLinkWiggleRuntime {
                knots: vec![-2.0, -2.0, -2.0, -2.0, -0.7, 0.3, 1.1, 2.0, 2.0, 2.0, 2.0],
                degree: 3,
                beta: warp,
                centred: false,
            }),
        }
    }

    /// The published mean of the only row.
    fn mean(beta: &Array1<f64>, fit: &UnifiedFitResult, input: &PredictInput) -> f64 {
        with_posterior(&model(beta), fit, None, None, |posterior| {
            posterior.predict(input, RowTerms::default())
        })
        .and_then(|prediction| prediction)
        .expect("a prediction")
        .mean[0]
    }

    #[test]
    fn the_gradient_is_that_of_the_linear_predictor() {
        let input = intercepts(array![0.05, -0.6], array![0.0, 0.3]);
        let knots = array![-2.0, -2.0, -2.0, -2.0, -0.7, 0.3, 1.1, 2.0, 2.0, 2.0, 2.0];
        let warp = gam_models::wiggle::monotone_wiggle_basis_with_derivative_order(
            array![0.0].view(),
            &knots,
            3,
            0,
        )
        .expect("a basis")
        .ncols();
        for coefficients in [2, 2 + warp] {
            let beta = Array1::from_shape_fn(coefficients, |index| match index {
                0 => -0.4,
                1 => 0.1,
                _ => 0.13 + 0.11 * index as f64,
            });
            let gradient = model(&beta).gradient(&input, 0..2).expect("a gradient");
            assert_eq!(gradient.dim(), (2, coefficients));
            let step = 1e-5;
            for column in 0..coefficients {
                let at = |shift: f64| {
                    let mut moved = beta.clone();
                    moved[column] += shift;
                    model(&moved).linear_predictor(&input).expect("η")
                };
                let slope = (at(step) - at(-step)) / (2.0 * step);
                for row in 0..2 {
                    let found = gradient[[row, column]];
                    assert!((found - slope[row]).abs() < 1e-8, "[{row}, {column}]: {found}");
                }
            }
            let second = model(&beta).gradient(&input, 1..2).expect("the second row's");
            assert_eq!(second.row(0), gradient.row(1));
        }
    }

    /// `E[Φ(−t/σ)]` over the posterior of `t` and `log σ`: one integral of `Φ(−m/√(σ² + v))` over
    /// `log σ`. A rule of 51 by 51 nodes left 0.003 in the first case, whose threshold is uncertain
    /// against a scale that is well known.
    #[test]
    fn the_mean_is_the_integral_over_threshold_and_scale() {
        let beta: Array1<f64> = array![-0.4, -1.3];
        let input = intercepts(array![0.0], array![0.0]);
        for ([threshold, cross, scale], bar) in [
            ([4.0_f64, 0.0, 0.04], 1e-12),
            ([0.02, 0.05, 0.3], 1e-8),
            ([0.2, 0.0, 10.0], 1e-4),
            ([0.2, 1.5, 20.0], 2e-3),
        ] {
            let step = 1e-3;
            let exact: f64 = (-9000..=9000)
                .map(|node| {
                    let deviate = step * f64::from(node);
                    let log_sigma = beta[1] + scale.sqrt() * deviate;
                    let centre = beta[0] + cross / scale * (log_sigma - beta[1]);
                    let variance = threshold - cross * cross / scale;
                    let argument = -centre / (log_sigma.exp().powi(2) + variance).sqrt();
                    step * normal_pdf(deviate) * normal_cdf(argument)
                })
                .sum();
            let fit = mean_fit(beta.clone(), array![[threshold, cross], [cross, scale]]);
            let found = mean(&beta, &fit, &input);
            assert!((found - exact).abs() < bar, "{found}, not {exact}, with Var(log σ) = {scale}");
        }
    }

    /// With a warp the mean is that of the probabilities of drawn coefficients. Their normal law
    /// gives some warps that fall somewhere. A saved model may not have one, so `η` is added up here.
    #[test]
    fn the_mean_of_a_warped_link_is_that_of_its_draws() {
        use rand::SeedableRng;
        use rand_distr::{Distribution, StandardNormal};
        let beta: Array1<f64> = array![-0.4, -1.3, 0.25, 0.10, 0.05, 0.02, 0.05, 0.10];
        let variances: Array1<f64> = array![0.2, 10.0, 0.4, 0.3, 0.2, 0.1, 0.1, 0.1];
        let input = intercepts(array![0.0], array![0.0]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(99);
        let warp = model(&beta).link_wiggle.expect("a warp");
        let draws = 80_000;
        let sampled = (0..draws)
            .map(|_| {
                let drawn = Array1::from_shape_fn(beta.len(), |index| {
                    let deviate: f64 = StandardNormal.sample(&mut rng);
                    beta[index] + variances[index].sqrt() * deviate
                });
                let (argument, _, _) = standardized_argument(drawn[0], drawn[1]);
                let basis = warp.basis_row_scalar(argument).expect("a row");
                normal_cdf(argument + basis.dot(&drawn.slice(s![2..])))
            })
            .sum::<f64>()
            / f64::from(draws);
        let fit = mean_fit(beta.clone(), Array2::from_diag(&variances));
        let found = mean(&beta, &fit, &input);
        // Five standard errors of the draws are 0.009, and the rule itself leaves up to 0.01.
        assert!((found - sampled).abs() < 0.02, "{found}, and the draws have {sampled}");
    }

    /// `Var(q) = g·V·gᵀ` with `g = (−1/σ, t/σ)`, on the scale of `q`, not of the probability, whose
    /// own standard error tends to `φ(q)·SE(q)` for a tight posterior.
    #[test]
    fn the_standard_error_keeps_the_covariance_of_threshold_and_scale() {
        let beta = array![-0.5, 2.0_f64.ln()];
        let input = intercepts(array![0.0], array![0.0]);
        for cross in [-0.02_f64, 0.02] {
            let covariance = array![[0.04, cross], [cross, 0.09]] * 1e-6;
            let gradient = array![-0.5, -0.25];
            let expected = gradient.dot(&covariance.dot(&gradient)).sqrt();
            let bands = BandRequest {
                level: 0.95,
                covariance: InferenceCovarianceMode::Conditional,
                observation: false,
            };
            let fit = mean_fit(beta.clone(), covariance);
            let found = with_posterior(&model(&beta), &fit, None, Some(&bands), |posterior| {
                posterior.predict(&input, RowTerms::default())
            })
            .and_then(|prediction| prediction)
            .expect("a prediction");
            assert!((found.eta[0] - 0.25).abs() < 1e-15);
            let band = found.credible.expect("a band");
            assert!((band.eta_standard_error[0] / expected - 1.0).abs() < 1e-12);
            let slope = band.standard_error[0] / expected;
            assert!((slope / normal_pdf(0.25) - 1.0).abs() < 1e-6, "{slope}");
        }
    }

    #[test]
    fn a_saturated_argument_moves_with_no_coefficient() {
        let model = model(&array![-2.0 * SATURATED_ARGUMENT, 0.0]);
        let input = intercepts(array![0.0], array![0.0]);
        assert_eq!(model.linear_predictor(&input).expect("η")[0], SATURATED_ARGUMENT);
        let gradient = model.gradient(&input, 0..1).expect("a gradient");
        assert_eq!(gradient, array![[0.0, 0.0]]);
    }
}

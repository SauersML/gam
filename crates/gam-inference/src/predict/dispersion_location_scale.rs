//! Location-scale models of the families with a dispersion of their own (gam#913): the mean through
//! the family's inverse link, and a precision `exp(η_d)` per row.
//!
//! | family | precision | `Var(Y | μ)` |
//! |---|---|---|
//! | negative binomial | `θ` | `μ + μ²/θ` |
//! | Gamma | shape `ν` | `μ²/ν` |
//! | Beta | `φ` | `μ(1 − μ)/(1 + φ)` |
//! | Tweedie | `1/φ` | `φ·μ^p` |

use crate::predict::PredictInput;
use crate::predict::linalg::{PredictionCovarianceBackend, block_gradient};
use crate::predict::linear_block::{LinearBlock, second_design, second_predictor};
use crate::predict::predictor::{
    FittedScale, Predictor, ScaleMoments, add_to, bivariate_expectations,
};
use gam_models::family_runtime::{ResolvedFamilyStrategy, strategy_for_spec};
use gam_problem::{EstimationError, LikelihoodSpec, ResponseFamily};
use ndarray::{Array1, Array2};
use std::ops::Range;

/// The coefficients are `[mean | log precision]`.
#[derive(Clone)]
pub(crate) struct DispersionLocationScalePredictor {
    pub(crate) beta_mu: Array1<f64>,
    pub(crate) beta_noise: Array1<f64>,
    pub(crate) likelihood: LikelihoodSpec,
}

/// `exp(η_d)`, held above zero so that a variance of it stays defined where it underflows.
fn precision(log_precision: f64) -> f64 {
    log_precision.exp().max(f64::MIN_POSITIVE)
}

impl DispersionLocationScalePredictor {
    fn mean<'a>(&'a self, input: &'a PredictInput) -> LinearBlock<'a> {
        LinearBlock {
            design: &input.design,
            offset: &input.offset,
            beta: &self.beta_mu,
            warp: None,
        }
    }

    fn response_variance(&self, mean: f64, precision: f64) -> Result<f64, EstimationError> {
        match &self.likelihood.response {
            ResponseFamily::NegativeBinomial { .. } => Ok(mean + mean * mean / precision),
            ResponseFamily::Gamma => Ok(mean * mean / precision),
            ResponseFamily::Beta { .. } => Ok(mean * (1.0 - mean) / (1.0 + precision)),
            ResponseFamily::Tweedie { p } => Ok(mean.powf(*p) / precision),
            other => Err(EstimationError::InvalidInput(format!(
                "{} is not a dispersion location-scale family",
                other.name()
            ))),
        }
    }
}

impl Predictor for DispersionLocationScalePredictor {
    fn law(&self) -> ResolvedFamilyStrategy {
        strategy_for_spec(&self.likelihood)
    }

    fn coefficients(&self) -> usize {
        self.beta_mu.len() + self.beta_noise.len()
    }

    fn moved(&self, shift: &Array1<f64>) -> Box<dyn Predictor> {
        let mut moved = self.clone();
        add_to(moved.beta_mu.iter_mut().chain(&mut moved.beta_noise), shift);
        Box::new(moved)
    }

    fn linear_predictor(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        self.mean(input).linear_predictor()
    }

    fn gradient(
        &self,
        input: &PredictInput,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, EstimationError> {
        self.mean(input).gradient(rows, self.coefficients())
    }

    fn fitted_scale(&self) -> Option<&dyn FittedScale> {
        Some(self)
    }
}

impl FittedScale for DispersionLocationScalePredictor {
    fn standard_deviation(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        let mean = self.predict_plugin_response(input)?.mean;
        let log_precision = second_predictor(input, &self.beta_noise)?;
        mean.iter()
            .zip(&log_precision)
            .map(|(&mean, &value)| Ok(self.response_variance(mean, precision(value))?.sqrt()))
            .collect()
    }

    fn family_scale(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        let log_precision = second_predictor(input, &self.beta_noise)?;
        let sign = match self.likelihood.response {
            ResponseFamily::Tweedie { .. } => -1.0,
            _ => 1.0,
        };
        Ok(log_precision.mapv(|value| precision(sign * value)))
    }

    /// Over the joint posterior of both linear predictors, which `σ` reads.
    fn scale_moments(
        &self,
        input: &PredictInput,
        covariance: &PredictionCovarianceBackend<'_>,
    ) -> Result<ScaleMoments, EstimationError> {
        let law = self.law();
        let design_noise = second_design(input)?;
        let moments = bivariate_expectations(
            covariance,
            [&self.linear_predictor(input)?, &second_predictor(input, &self.beta_noise)?],
            |rows| {
                Ok([
                    self.gradient(input, rows.clone())?,
                    block_gradient(design_noise, rows, self.beta_mu.len(), self.coefficients())?,
                ])
            },
            |_, eta, log_precision| {
                let variance =
                    self.response_variance(law.inverse_link(eta)?, precision(log_precision))?;
                Ok((variance.sqrt(), variance))
            },
        )?;
        Ok(ScaleMoments {
            mean: moments.iter().map(|row| row.0).collect(),
            square: moments.iter().map(|row| row.1).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::predictor::{EtaPosterior, law_moments};
    use crate::predict::test_support::intercepts;
    use gam_problem::{InverseLink, StandardLink};
    use ndarray::array;

    fn model(response: ResponseFamily, link: StandardLink) -> DispersionLocationScalePredictor {
        DispersionLocationScalePredictor {
            beta_mu: array![0.0],
            beta_noise: array![0.0],
            likelihood: LikelihoodSpec::new(response, InverseLink::Standard(link)),
        }
    }

    fn fresh_variance(
        model: &DispersionLocationScalePredictor,
        input: &PredictInput,
        covariance: Array2<f64>,
    ) -> f64 {
        let eta = model.linear_predictor(input).expect("η");
        let backend = PredictionCovarianceBackend::from_dense(&covariance);
        let posterior = EtaPosterior {
            input,
            eta: &eta,
            standard_error: Array1::from_elem(eta.len(), covariance[[0, 0]].sqrt()),
            covariance: &backend,
            truncated: None,
        };
        let moments = law_moments(&model.law(), &posterior).expect("moments of the mean");
        let noise = model.scale_moments(input, &backend).expect("the moments of σ");
        noise.square[0] + moments.variance[0]
    }

    #[test]
    fn each_family_reads_its_own_dispersion_from_the_precision() {
        let theta = ResponseFamily::NegativeBinomial {
            theta: 1.0,
            theta_fixed: false,
        };
        let cases = [
            (theta, 2.0, 4.0, 2.0 + 4.0 / 4.0, 4.0),
            (ResponseFamily::Gamma, 3.0, 5.0, 9.0 / 5.0, 5.0),
            (ResponseFamily::Tweedie { p: 1.5 }, 2.0, 4.0, 2.0_f64.powf(1.5) / 4.0, 0.25),
            (ResponseFamily::Beta { phi: 1.0 }, 0.25, 7.0, 0.1875 / 8.0, 7.0),
        ];
        for (response, mean, precision, variance, dispersion) in cases {
            let mean: f64 = mean;
            let (link, eta) = match response {
                ResponseFamily::Beta { .. } => (StandardLink::Logit, (mean / (1.0 - mean)).ln()),
                _ => (StandardLink::Log, mean.ln()),
            };
            let model = model(response, link);
            let input = intercepts(array![eta], array![f64::ln(precision)]);
            let sigma = model.standard_deviation(&input).expect("σ")[0];
            assert!((sigma * sigma / variance - 1.0).abs() < 1e-14, "{sigma}² vs {variance}");
            let found = model.family_scale(&input).expect("a scale");
            assert!((found[0] / dispersion - 1.0).abs() < 1e-14);
            let certain = fresh_variance(&model, &input, Array2::zeros((2, 2)));
            assert!((certain / variance - 1.0).abs() < 1e-14);
        }
    }

    /// `μ²/ν = exp(2η − η_d)` is log-normal under a joint Gaussian posterior.
    #[test]
    fn the_noise_integrates_the_joint_posterior_of_both_predictors() {
        let model = model(ResponseFamily::Gamma, StandardLink::Log);
        let input = intercepts(array![0.7], array![1.6]);
        for cross in [-0.03_f64, 0.03] {
            let (v, w) = (0.04_f64, 0.09_f64);
            let noise = (2.0 * 0.7 - 1.6 + 0.5 * (4.0 * v + w - 4.0 * cross)).exp();
            let of_the_mean = (1.4 + v).exp() * v.exp_m1();
            let found = fresh_variance(&model, &input, array![[v, cross], [cross, w]]);
            let expected = noise + of_the_mean;
            assert!((found / expected - 1.0).abs() < 1e-10, "{found} vs {expected}");
        }
    }

    #[test]
    fn a_family_or_an_input_without_a_dispersion_is_refused() {
        let gaussian = model(ResponseFamily::Gaussian, StandardLink::Identity);
        let input = intercepts(array![0.0], array![0.0]);
        let refused = gaussian.standard_deviation(&input).expect_err("a Gaussian");
        assert!(refused.to_string().contains("not a dispersion location-scale"), "{refused}");
        let gamma = model(ResponseFamily::Gamma, StandardLink::Log);
        let input = PredictInput {
            design_noise: None,
            ..input
        };
        assert!(gamma.standard_deviation(&input).is_err());
    }
}

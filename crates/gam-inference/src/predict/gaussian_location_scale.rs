//! The Gaussian location-scale model: an identity-link mean and `σ = s·f + exp(η_σ)`.

use crate::predict::PredictInput;
use crate::predict::linalg::{PredictionCovarianceBackend, block_gradient, rowwise_covariances};
use crate::predict::linear_block::{LinearBlock, second_design, second_predictor};
use crate::predict::predictor::{FittedScale, Predictor, ScaleMoments, add_to};
use gam_models::family_runtime::{ResolvedFamilyStrategy, strategy_for_spec};
use gam_models::inference::model::SavedLinkWiggleRuntime;
use gam_models::sigma_link::{
    logb_sigma_from_eta_scalar, logb_sigma_posterior_mean_with_floor_scalar,
};
use gam_problem::{EstimationError, LikelihoodSpec};
use ndarray::{Array1, Array2, Zip};
use std::ops::Range;

/// The coefficients are `[mean | log σ | link warp]`. `beta_noise` is in raw response units: the fit
/// shifts the log-σ intercept by `ln(response_scale)`, so `exp(η_σ)` carries that factor already.
/// The floor sits outside the exponential and stays in standardized units, so it alone is multiplied
/// by `response_scale` here (gam#1874, gam#1928).
#[derive(Clone)]
pub struct GaussianLocationScalePredictor {
    pub beta_mu: Array1<f64>,
    pub beta_noise: Array1<f64>,
    pub sigma_floor: f64,
    pub response_scale: f64,
    pub link_wiggle: Option<SavedLinkWiggleRuntime>,
}

/// `E[(floor + exp(Z))²]` for `Z ~ N(mean, variance)`.
fn shifted_lognormal_second_moment(mean: f64, variance: f64, floor: f64) -> f64 {
    floor * floor
        + 2.0 * floor * (mean + 0.5 * variance).exp()
        + (2.0 * (mean + variance)).exp()
}

impl GaussianLocationScalePredictor {
    fn mean<'a>(&'a self, input: &'a PredictInput) -> LinearBlock<'a> {
        LinearBlock {
            design: &input.design,
            offset: &input.offset,
            beta: &self.beta_mu,
            warp: self.link_wiggle.as_ref(),
        }
    }

    fn floor(&self) -> f64 {
        self.response_scale * self.sigma_floor
    }
}

impl Predictor for GaussianLocationScalePredictor {
    fn law(&self) -> ResolvedFamilyStrategy {
        strategy_for_spec(&LikelihoodSpec::gaussian_identity())
    }

    fn coefficients(&self) -> usize {
        self.beta_mu.len()
            + self.beta_noise.len()
            + self.link_wiggle.as_ref().map_or(0, |warp| warp.beta.len())
    }

    fn moved(&self, shift: &Array1<f64>) -> Box<dyn Predictor> {
        let mut moved = self.clone();
        add_to(moved.beta_mu.iter_mut().chain(&mut moved.beta_noise).chain(moved.link_wiggle.iter_mut().flat_map(|warp| &mut warp.beta)), shift);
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

impl FittedScale for GaussianLocationScalePredictor {
    fn standard_deviation(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        let eta = second_predictor(input, &self.beta_noise)?;
        Ok(eta.mapv(|eta| logb_sigma_from_eta_scalar(self.floor(), eta)))
    }

    fn family_scale(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        self.standard_deviation(input)
    }

    fn scale_moments(
        &self,
        input: &PredictInput,
        covariance: &PredictionCovarianceBackend<'_>,
    ) -> Result<ScaleMoments, EstimationError> {
        let (design, eta) = (second_design(input)?, second_predictor(input, &self.beta_noise)?);
        let mut projected = rowwise_covariances(&[covariance], eta.len(), |rows| {
            Ok([block_gradient(design, rows, self.beta_mu.len(), self.coefficients())?])
        })?;
        let [[variance]] = projected.swap_remove(0);
        let (rows, floor) = (Zip::from(&eta).and(&variance), self.floor());
        Ok(ScaleMoments {
            mean: rows.clone().map_collect(|&eta, &variance| {
                logb_sigma_posterior_mean_with_floor_scalar(floor, eta, variance)
            }),
            square: rows.map_collect(|&eta, &variance| {
                shifted_lognormal_second_moment(eta, variance, floor)
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::test_support::{intercepts, location_scale_fit};
    use crate::predict::{
        BandRequest, InferenceCovarianceMode, IntervalReference, PosteriorPrediction, RowTerms,
        with_posterior,
    };
    use InferenceCovarianceMode::{Conditional, SmoothingCorrected};
    use gam_solve::model_types::UnifiedFitResult;
    use ndarray::array;

    fn model(log_sigma: f64, response_scale: f64) -> GaussianLocationScalePredictor {
        GaussianLocationScalePredictor {
            beta_mu: array![0.0],
            beta_noise: array![log_sigma],
            sigma_floor: 0.01,
            response_scale,
            link_wiggle: None,
        }
    }

    #[test]
    fn sigma_is_the_scaled_floor_plus_the_exponential_of_its_predictor() {
        let input = intercepts(array![0.0, 0.0], array![3.0_f64.ln(), 5.0_f64.ln()]);
        let sigma = model(0.0, 2.0).standard_deviation(&input);
        for (found, expected) in sigma.expect("σ").iter().zip([3.02, 5.02]) {
            assert!((found - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn the_posterior_moments_of_sigma_are_the_lognormal_ones() {
        let model = model(0.3, 2.0);
        let input = intercepts(array![0.0], array![0.0]);
        let covariance = array![[1.0, 0.0], [0.0, 0.4]];
        let sigma = model
            .scale_moments(&input, &PredictionCovarianceBackend::from_dense(&covariance))
            .expect("the moments of σ");
        let (mean, square) = (0.5_f64.exp(), 1.4_f64.exp());
        assert!((sigma.mean[0] / (0.02 + mean) - 1.0).abs() < 1e-14);
        assert!((sigma.square[0] / (4e-4 + 0.04 * mean + square) - 1.0).abs() < 1e-14);
    }

    /// gam#4326: `E[σ²]` is taken under the covariance of the band it belongs to, and the mean's
    /// standard error reads the mean block alone. Without a smoothing coordinate the corrected
    /// covariance is the conditional one.
    #[test]
    fn both_terms_of_an_observation_band_read_the_bands_covariance_4326() {
        let mut fit =
            location_scale_fit(array![0.0], array![0.0], array![[1.0, 0.0], [0.0, 0.1]]);
        assert_eq!(IntervalReference::of_fit(&fit).expect("a law"), IntervalReference::Normal);
        let input = intercepts(array![0.0], array![0.0]);
        let predict = |fit: &UnifiedFitResult, covariance| -> PosteriorPrediction {
            let bands = BandRequest {
                level: 0.95,
                covariance,
                observation: true,
            };
            with_posterior(&model(0.0, 1.0), fit, None, Some(&bands), |posterior| {
                posterior.predict(&input, RowTerms::default())
            })
            .and_then(|prediction| prediction)
            .expect("a prediction")
        };
        let check = |fit: &UnifiedFitResult, mode, mean_error: f64, scale_variance: f64| {
            let found = predict(fit, mode);
            let credible = found.credible.expect("a credible band");
            assert!((credible.standard_error[0] - mean_error).abs() < 1e-15);
            let z = credible.eta_upper[0] / credible.eta_standard_error[0];
            let half = found.observation.expect("an observation band").upper[0] / z;
            let noise = 1e-4
                + 0.02 * (0.5 * scale_variance).exp()
                + (2.0 * scale_variance).exp();
            assert!((half / (mean_error.powi(2) + noise).sqrt() - 1.0).abs() < 1e-14);
        };
        check(&fit, Conditional, 1.0, 0.1);
        check(&fit, SmoothingCorrected, 1.0, 0.1);
        fit.covariance_corrected = Some(array![[9.0, 0.0], [0.0, 0.5]]);
        check(&fit, Conditional, 1.0, 0.1);
        check(&fit, SmoothingCorrected, 3.0, 0.5);
    }

    #[test]
    fn the_second_moment_of_sigma_is_the_lognormal_one() {
        let (mean, variance, floor) = (0.3_f64, 0.4_f64, 0.2_f64);
        let nodes = 200_001;
        let step = 24.0 / (nodes - 1) as f64;
        let integral: f64 = (0..nodes)
            .map(|node| {
                let z = -12.0 + step * node as f64;
                let sigma = floor + (mean + variance.sqrt() * z).exp();
                sigma * sigma * (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt() * step
            })
            .sum();
        let found = shifted_lognormal_second_moment(mean, variance, floor);
        assert!((found / integral - 1.0).abs() < 1e-12, "{found} vs {integral}");
        let certain = shifted_lognormal_second_moment(mean, 0.0, floor);
        assert!((certain.sqrt() / (floor + mean.exp()) - 1.0).abs() < 1e-14);
    }
}

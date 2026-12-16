//! The predictor of a saved model.

use crate::binomial_location_scale::BinomialLocationScalePredictor;
use crate::dispersion_location_scale::DispersionLocationScalePredictor;
use crate::gaussian_location_scale::GaussianLocationScalePredictor;
use crate::predictor::Predictor;
use crate::standard::StandardPredictor;
use gam_models::inference::model::{
    FittedModel, PredictModelClass, binomial_location_scale_threshold_beta,
    gaussian_location_scale_mean_beta, gaussian_location_scale_saved_response_scale,
    gaussian_location_scale_saved_sigma_floor, location_scale_noise_beta,
};
use gam_models::inference::predict_io::{BernoulliMarginalSlopePredictor, LatentConditioningSpan};
use gam_problem::LikelihoodSpec;

pub trait FittedModelPredictExt {
    /// The predictor of the saved model, or why its state cannot be replayed.
    fn predictor(&self) -> Result<Box<dyn Predictor>, String>;
    fn bernoulli_marginal_slope_predictor(&self)
    -> Result<BernoulliMarginalSlopePredictor, String>;
}

impl FittedModelPredictExt for FittedModel {
    fn predictor(&self) -> Result<Box<dyn Predictor>, String> {
        let class = self.predict_model_class();
        let runtime = self
            .saved_prediction_runtime()
            .map_err(|err| format!("{class:?} predictor runtime: {err}"))?;
        let fit = self
            .fit_result
            .as_ref()
            .ok_or_else(|| format!("{class:?} predictor requires a saved fit result"))?;
        let missing = |block: &str| format!("{class:?} predictor requires a {block} block");
        let noise = || location_scale_noise_beta(fit).ok_or_else(|| missing("scale"));
        let location = || gaussian_location_scale_mean_beta(fit).ok_or_else(|| missing("location"));
        let link_wiggle = runtime.link_wiggle.clone();
        let mut likelihood = self.family_state.likelihood();
        if let Some(link) = &runtime.inverse_link {
            likelihood = LikelihoodSpec::new(likelihood.response, link.clone());
        }
        Ok(match class {
            PredictModelClass::Standard => Box::new(
                StandardPredictor::new(fit, &likelihood, link_wiggle)
                    .map_err(|error| error.to_string())?,
            ),
            PredictModelClass::GaussianLocationScale => Box::new(GaussianLocationScalePredictor {
                beta_mu: location()?,
                beta_noise: noise()?,
                sigma_floor: gaussian_location_scale_saved_sigma_floor(self.payload())
                    .map_err(|error| error.to_string())?,
                response_scale: gaussian_location_scale_saved_response_scale(self.payload())
                    .map_err(|error| error.to_string())?,
                link_wiggle,
            }),
            PredictModelClass::BinomialLocationScale => Box::new(BinomialLocationScalePredictor {
                beta_threshold: binomial_location_scale_threshold_beta(fit)
                    .ok_or_else(|| missing("threshold"))?,
                beta_noise: noise()?,
                inverse_link: runtime
                    .inverse_link
                    .ok_or_else(|| format!("{class:?} predictor requires a resolved inverse link"))?,
                link_wiggle,
            }),
            PredictModelClass::DispersionLocationScale => {
                Box::new(DispersionLocationScalePredictor {
                    beta_mu: location()?,
                    beta_noise: noise()?,
                    likelihood,
                })
            }
            PredictModelClass::BernoulliMarginalSlope => {
                Box::new(self.bernoulli_marginal_slope_predictor()?)
            }
            PredictModelClass::Survival => {
                return Err("a survival model predicts surfaces, not one value per row".to_string());
            }
            PredictModelClass::TransformationNormal => {
                return Err(
                    "a transformation-normal model predicts a response law, not a linear predictor"
                        .to_string(),
                );
            }
        })
    }

    fn bernoulli_marginal_slope_predictor(
        &self,
    ) -> Result<BernoulliMarginalSlopePredictor, String> {
        if !matches!(
            self.predict_model_class(),
            PredictModelClass::BernoulliMarginalSlope
        ) {
            return Err(format!(
                "bernoulli_marginal_slope_predictor: model is not a bernoulli marginal-slope \
                 model (class {:?})",
                self.predict_model_class()
            ));
        }
        let runtime = self
            .saved_prediction_runtime()
            .map_err(|err| format!("bernoulli marginal-slope predictor runtime: {err}"))?;
        let unified = self.unified().ok_or_else(|| {
            "bernoulli marginal-slope predictor requires a unified fit".to_string()
        })?;
        let payload = self.payload();
        let z_column = payload.z_column.clone().ok_or_else(|| {
            "bernoulli marginal-slope predictor requires a saved z column".to_string()
        })?;
        BernoulliMarginalSlopePredictor::from_unified(
            unified,
            z_column,
            payload.latent_z_normalization.ok_or_else(|| {
                "marginal-slope predictor requires saved latent-z normalization".to_string()
            })?,
            payload.latent_measure.clone().ok_or_else(|| {
                "marginal-slope predictor requires a saved latent measure".to_string()
            })?,
            payload.marginal_baseline.ok_or_else(|| {
                "marginal-slope predictor requires a saved marginal baseline".to_string()
            })?,
            payload.baseline_slope.ok_or_else(|| {
                "marginal-slope predictor requires a saved slope baseline".to_string()
            })?,
            runtime.inverse_link.clone().ok_or_else(|| {
                "marginal-slope predictor requires a resolved inverse link".to_string()
            })?,
            self.family_state
                .frailty()
                .ok_or_else(|| {
                    "marginal-slope predictor requires a saved frailty spec".to_string()
                })?
                .clone(),
            runtime.score_warp,
            runtime.link_deviation,
            runtime.latent_z_rank_int_calibration,
            runtime.latent_z_conditional_calibration,
            // The Bernoulli predictor's primary design IS the marginal design.
            LatentConditioningSpan::PrimaryDesign,
            runtime.residual_repair,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{input_of, location_scale_fit, mean_fit};
    use gam_models::inference::model::{FittedFamily, FittedModelPayload, ModelKind};
    use gam_problem::StandardLink;
    use gam_solve::model_types::UnifiedFitResult;
    use ndarray::{Array2, array};

    fn standard_model(fit: Option<UnifiedFitResult>) -> FittedModel {
        let family = FittedFamily::Standard {
            likelihood: LikelihoodSpec::gaussian_identity(),
            link: Some(StandardLink::Identity),
            latent_cloglog_state: None,
            mixture_state: None,
            sas_state: None,
        };
        let mut payload = FittedModelPayload::new(
            "y ~ 1".to_string(),
            ModelKind::Standard,
            family,
            "gaussian".to_string(),
        );
        payload.fit_result = fit;
        FittedModel::from_payload(payload)
    }

    fn refusal(model: &FittedModel) -> String {
        match model.predictor() {
            Ok(_) => panic!("the model has a predictor"),
            Err(reason) => reason,
        }
    }

    #[test]
    fn a_saved_standard_model_predicts() {
        let model = standard_model(Some(mean_fit(array![2.0], array![[0.25]])));
        let input = input_of(array![[1.0], [3.0]], array![0.5, -0.5]);
        let prediction = model
            .predictor()
            .expect("a predictor")
            .predict_plugin_response(&input)
            .expect("a prediction");
        assert_eq!(prediction.mean, array![2.5, 5.5]);
    }

    #[test]
    fn a_missing_fit_or_block_is_refused() {
        let reason = refusal(&standard_model(None));
        assert!(reason.contains("saved fit result"), "{reason}");
        let mut fit = mean_fit(array![2.0], array![[0.25]]);
        // The flattened `beta` stays usable and is no substitute for the block.
        fit.blocks.clear();
        let reason = refusal(&standard_model(Some(fit)));
        assert!(reason.contains("reads one mean block"), "{reason}");
    }

    #[test]
    fn a_gaussian_location_scale_model_needs_its_response_scale() {
        let model = |response_scale: Option<f64>| {
            let family = FittedFamily::LocationScale {
                likelihood: LikelihoodSpec::gaussian_identity(),
                base_link: None,
            };
            let mut payload = FittedModelPayload::new(
                "y ~ 1".to_string(),
                ModelKind::LocationScale,
                family,
                "gaussian-location-scale".to_string(),
            );
            let covariance = Array2::zeros((2, 2));
            payload.fit_result = Some(location_scale_fit(array![2.0], array![0.0], covariance));
            payload.gaussian_sigma_floor = Some(0.01);
            payload.gaussian_response_scale = response_scale;
            FittedModel::from_payload(payload)
        };
        model(Some(3.0)).predictor().expect("a predictor");
        for scale in [None, Some(0.0), Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
            let reason = refusal(&model(scale));
            assert!(reason.contains("response standardization scale"), "{reason}");
        }
    }
}

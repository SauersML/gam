pub mod affine_design;
pub mod alo;
mod bernoulli_marginal_slope;
mod binomial_location_scale;
pub mod conformal;
pub mod conformal_routes;
mod covariance;
mod dispersion_location_scale;
mod eta_interval;
pub mod expectile_curves;
pub mod gaussian_location_scale;
pub mod generative;
pub mod input;
pub mod linalg;
mod linear_block;
pub mod model_frame;
mod model_predictor;
pub mod model_report;
mod observation;
pub mod partial_effect;
pub mod posterior_predict;
mod predictor;
pub mod response_geometry;
mod standard;
pub mod survival_table;
pub mod table;
pub mod term_diagnostics;
pub mod topology_selection;
mod transformation_normal;

pub use affine_design::*;
pub use alo::*;
pub use conformal::*;
pub use covariance::reported_covariance;
pub use expectile_curves::*;
pub use gam_inference::interval_reference::IntervalReference;
pub use gam_models::inference::predict_io::{
    BernoulliMarginalSlopePredictor, LatentConditioningSpan, PredictInput, PredictResult,
};
pub use gam_problem::dispersion_cov::se_from_covariance;
pub use gam_solve::model_types::InferenceCovarianceMode;
pub use generative::*;
pub use model_predictor::FittedModelPredictExt;
pub use observation::{MeanMoments, ObservationBand};
pub use posterior_predict::*;
pub use predictor::{
    BandRequest, CredibleBand, EtaPosterior, FittedScale, Posterior, PosteriorPrediction, Predictor,
    RowTerms, ScaleMoments, ScoreDerivative, predict_gam, predict_gam_posterior, with_posterior,
};
pub use survival_table::{SurvivalSurfaces, predict_survival_surfaces};
pub use table::*;
pub use transformation_normal::{TransformationNormalPrediction, predict_transformation_normal};

#[cfg(test)]
mod anchored_posterior_predictive_tests;
#[cfg(test)]
mod conformal_coverage_quality_tests;
#[cfg(test)]
mod dispersion_location_scale_generate_predict_variance_agreement_tests;
#[cfg(test)]
mod dispersion_location_scale_observation_interval_symmetric_1346_tests;
#[cfg(test)]
mod gamma_dispersion_location_scale_predictable_1119_tests;
#[cfg(test)]
mod gaussian_location_scale_gauge_lifted_precision_1561_tests;
#[cfg(test)]
mod gaussian_location_scale_wiggle_replay_3001_tests;
#[cfg(test)]
mod large_scale_reml_stress_tests;
#[cfg(test)]
mod quality_vs_inla_binomial_smooth_probability_tests;
#[cfg(test)]
mod quality_vs_interpretml_ebm_poisson_log_tests;
#[cfg(test)]
mod survival_marginal_slope_posterior_tests;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod topology_selection_tests;

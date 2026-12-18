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

pub use affine_design::*;
pub use alo::*;
pub use conformal::*;
pub use covariance::{curve_coefficients, reported_covariance};
pub use expectile_curves::*;
pub use crate::interval_reference::IntervalReference;
pub use gam_models::inference::predict_io::{
    BernoulliMarginalSlopePredictor, PredictInput, PredictResult,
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

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod topology_selection_tests;

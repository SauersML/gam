//! Fits of `P(Y = 1 | x, z) = Φ(α(x) + slope(x) z)`, with `α` such that the mean over the law
//! of the score `z` is `Φ(risk(x))`. For a normal score `α` is `risk(x) √(1 + slope(x)²)`.

use super::config;
use gam::data::EncodedDataset;
use gam::families::bms::BernoulliMarginalSlopeFitResult;
use gam::{FitConfig, FitResult, fit_from_formula};

/// The settings for a slope with these terms.
pub(crate) fn settings(slope: &str) -> FitConfig {
    #[cfg(target_os = "macos")]
    gam::gpu::configure_global_policy(gam::gpu::GpuPolicy::Off);
    FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some(slope.to_string()),
        ..config("bernoulli-marginal-slope")
    }
}

#[track_caller]
pub(crate) fn fit(
    formula: &str,
    data: &EncodedDataset,
    settings: &FitConfig,
) -> BernoulliMarginalSlopeFitResult {
    match fit_from_formula(formula, data, settings) {
        Ok(FitResult::BernoulliMarginalSlope(fit)) => fit,
        Ok(_) => panic!("`{formula}` is not a marginal-slope fit"),
        Err(error) => panic!("`{formula}` failed: {error}"),
    }
}

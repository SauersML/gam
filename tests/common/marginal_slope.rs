//! Fits of `P(Y = 1 | x, z) = Φ(α(x) + slope(x) z)`, with `α` such that the mean over the law
//! of the score `z` is `Φ(risk(x))`. For a normal score `α` is `risk(x) √(1 + slope(x)²)`.

use super::{config, spectrum};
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

/// The fit has a covariance, and its standard errors are those of that matrix. Once they were
/// those of the matrix before its correction (#2943).
#[track_caller]
pub(crate) fn assert_covariance(fit: &BernoulliMarginalSlopeFitResult) {
    let fit = &fit.fit;
    let declined = &fit.artifacts.covariance_declined;
    assert!(declined.is_none() && fit.penalized_hessian().is_some(), "{declined:?}");
    assert!(fit.beta_standard_errors().is_some(), "no standard errors");
    for (errors, covariance) in [
        (fit.beta_standard_errors(), fit.beta_covariance()),
        (fit.beta_standard_errors_corrected(), fit.beta_covariance_corrected()),
    ] {
        let Some(errors) = errors else { continue };
        let covariance = covariance.expect("the covariance of these standard errors");
        let (least, greatest) = spectrum(covariance);
        assert!(least >= -1e-9 * greatest, "eigenvalues from {least} to {greatest}");
        for ((i, j), value) in covariance.indexed_iter() {
            assert!((value - covariance[[j, i]]).abs() <= 1e-9 * greatest, "not symmetric");
            let gap = (errors[i] * errors[i] - value).abs();
            assert!(i != j || gap <= 1e-12 * greatest, "{i}: {} for {value}", errors[i]);
        }
    }
}

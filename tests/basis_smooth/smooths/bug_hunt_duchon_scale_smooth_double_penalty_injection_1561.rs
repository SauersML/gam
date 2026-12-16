//! Smooths of log sigma get `double_penalty=false` unless the formula says otherwise. A
//! Duchon spline has no such option and refused the fit (#1561).

use crate::common::{config, dataset, noisy_curve};
use gam::{FitConfig, FitResult, fit_from_formula};
use std::f64::consts::TAU;

fn fit(noise_formula: &str) -> Result<FitResult, String> {
    let [x, noise] = noisy_curve(240, 1561, 1.0, |_| 0.0);
    let y: Vec<f64> = x
        .iter()
        .zip(&noise)
        .map(|(x, z)| (TAU * x).sin() + (0.3 + 0.2 * (TAU * x).sin()) * z)
        .collect();
    let noise_formula = Some(noise_formula.to_string());
    let config = FitConfig { noise_formula, ..config("gaussian") };
    fit_from_formula("y ~ s(x)", &dataset(&[("x", &x), ("y", &y)]), &config)
        .map_err(|error| error.to_string())
}

#[test]
fn duchon_scale_smooth_does_not_abort_on_1561_double_penalty_injection() {
    let fit = fit("duchon(x)").unwrap_or_else(|error| panic!("log sigma ~ duchon(x): {error}"));
    assert!(matches!(fit, FitResult::GaussianLocationScale(_)));
}

#[test]
fn explicit_double_penalty_on_duchon_scale_smooth_is_still_rejected() {
    let error = fit("duchon(x, double_penalty=true)").err().expect("an unknown option");
    assert!(error.contains("double_penalty"), "{error}");
}

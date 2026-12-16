//! Every kind of fit that chooses smoothing parameters publishes the covariance corrected
//! for their error, which intervals use by default.

use crate::common::covariance::{assert_corrected, assert_covariance};
use crate::common::{config, dataset, fit_standard, grid, numbers, table};
use gam::data::EncodedDataset;
use gam::solver::estimate::UnifiedFitResult;
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitConfig, FitResult, fit_from_formula};
use std::f64::consts::TAU;

/// The bounded coefficient is fitted in a latent coordinate, and the correction once stayed
/// there.
#[test]
fn bounded_fit_publishes_smoothing_corrected_covariance_2903() {
    let mut rng = TestRng::new(2903);
    let z = grid(400);
    let x: Vec<f64> = z.iter().map(|_| rng.unit()).collect();
    let rate = |x: f64, z: f64| (0.2 + 0.6 * x + 0.8 * (TAU * z).sin()).exp();
    let y: Vec<f64> = x.iter().zip(&z).map(|(&x, &z)| rng.poisson(rate(x, z)) as f64).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    let formula = "y ~ bounded(x, min=0, max=1) + s(z)";
    let fit = fit_standard(formula, &data, &config("poisson")).fit;
    assert_corrected(&fit);
    let [conditional, corrected, correction] =
        [fit.beta_covariance(), fit.beta_covariance_corrected(), fit.smoothing_correction()]
            .map(|matrix| matrix.expect("checked above"));
    for (i, added) in correction.diag().iter().enumerate() {
        let (before, after) = (conditional[[i, i]], corrected[[i, i]]);
        assert!((after - before - added).abs() <= 1e-12 * after, "{before} + {added} = {after}");
    }
}

/// From 256 coefficients on the criterion factors a sparse Hessian. The correction once got an
/// empty matrix in its place, and the process ended (#819).
#[test]
fn group_intercepts_have_a_corrected_covariance_below_and_above_the_sparse_threshold_819() {
    for (groups, size) in [(254, 8), (300, 20)] {
        let mut rng = TestRng::new(819);
        let means: Vec<f64> = (0..groups).map(|_| 5.0 + 2.0 * rng.normal()).collect();
        let y: Vec<f64> = (0..groups * size).map(|i| means[i % groups] + rng.normal()).collect();
        let site = (0..groups * size).map(|i| format!("g{}", i % groups)).collect();
        let data = table(&[("site", site), ("y", numbers(&y))]);
        let fit = fit_standard("y ~ group(site)", &data, &config("gaussian")).fit;
        assert_eq!(fit.beta.len(), groups + 1);
        assert_corrected(&fit);
        let error = |g: usize| fit.beta[0] + fit.beta[g + 1] - means[g];
        let rmse = ((0..groups).map(|g| error(g).powi(2)).sum::<f64>() / groups as f64).sqrt();
        let noise = 1.0 / (size as f64).sqrt();
        assert!(rmse < 1.2 * noise, "{groups} groups: the means are off by {rmse}, not {noise}");
    }
}

/// The response is exact, so the smoothing parameter goes to its bound. A parameter that is not
/// free has no error to pass on (#2490).
#[test]
fn an_exact_response_has_a_covariance_2490() {
    let x: Vec<f64> = grid(160).iter().map(|t| 6.0 * t - 3.0).collect();
    let wave: Vec<f64> = x.iter().map(|x| (1.7 * x).sin()).collect();
    let y: Vec<f64> = x.iter().zip(&wave).map(|(x, w)| 0.8 - 1.1 * x + 0.55 * w).collect();
    let data = dataset(&[("x", &x), ("wave", &wave), ("y", &y)]);
    let formula = "y ~ linear(x, double_penalty=false) + linear(wave)";
    let fit = fit_standard(formula, &data, &config("gaussian")).fit;
    assert_covariance(&fit);
    let correction = fit.smoothing_correction_first_order().expect("the correction");
    let certificate = fit.convergence_evidence().outer_certificate();
    let at_bound = certificate.is_some_and(|found| found.lambdas_railed.contains(&0));
    let is_zero = correction.iter().all(|&v| v == 0.0);
    assert_eq!(is_zero, at_bound, "{correction} at {:?}", fit.log_lambdas);
}

fn survival(formula: &str, data: &EncodedDataset, config: &FitConfig) -> UnifiedFitResult {
    match fit_from_formula(formula, data, config) {
        Ok(FitResult::SurvivalTransformation(fit)) => fit.fit,
        Ok(_) => panic!("`{formula}` is not a survival transformation fit"),
        Err(error) => panic!("`{formula}`: {error:?}"),
    }
}

/// The hazard of one cause rises with x and that of the other falls.
#[test]
fn competing_risks_fit_carries_smoothing_corrected_covariance_2346() {
    let mut rng = TestRng::new(2346);
    let [mut time, mut event, mut x] = [(); 3].map(|()| Vec::new());
    for _ in 0..600 {
        let at = rng.unit();
        let mut wait = |slope: f64| rng.exponential() / (0.18 * (slope * (at - 0.5)).exp());
        let (first, second) = (wait(0.9), wait(-0.9));
        let end = first.min(second);
        time.push(end.min(6.0));
        event.push(if end > 6.0 { 0.0 } else if first <= second { 1.0 } else { 2.0 });
        x.push(at);
    }
    let data = dataset(&[("time", &time), ("event", &event), ("x", &x)]);
    let config = FitConfig {
        survival_likelihood: Some("weibull".to_string()),
        ..FitConfig::default()
    };
    assert_corrected(&survival("Surv(time, event) ~ s(x, bs='tps')", &data, &config));
}

/// A Gompertz hazard. A Weibull one is straight in log time and leaves nothing to smooth.
#[test]
fn survival_transformation_fit_publishes_smoothing_corrected_covariance_2912() {
    let mut rng = TestRng::new(2912);
    let [mut time, mut event, mut x] = [(); 3].map(|()| Vec::new());
    for _ in 0..600 {
        let at = rng.normal();
        let death = (1.0 + 0.9 * rng.exponential() / (0.05 * (0.7 * at).exp())).ln() / 0.9;
        let censored = (6.0 * rng.exponential()).min(12.0);
        time.push(death.min(censored));
        event.push(f64::from(death <= censored));
        x.push(at);
    }
    let data = dataset(&[("t", &time), ("event", &event), ("x", &x)]);
    let config = FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        time_basis: "ispline".to_string(),
        time_degree: 3,
        time_num_internal_knots: 6,
        ..FitConfig::default()
    };
    assert_corrected(&survival("Surv(t, event) ~ x + survmodel(spec=net)", &data, &config));
}

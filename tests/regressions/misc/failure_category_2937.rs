//! #2937: a fit that refuses its input says so by category.
//!
//! The fitting routes returned text, and `From<String>` recorded text as
//! unclassified (or, on the survival location-scale route, every failure as an
//! invalid configuration), so Python raised the wrong exception class. Each
//! refusal must now reach the caller typed, with its message unchanged.
//! `survival_transformation_failure_category_2937` covers a failed search.

use crate::common::{config, dataset};
use gam::data::EncodedDataset;
use gam::families::fit_orchestration::WorkflowError;
use gam::{
    FailureCategory, FitConfig, FitRequest, FitResult, fit_from_formula, fit_model,
    init_parallelism, materialize,
};

fn line(n: usize) -> Vec<f64> {
    (0..n).map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64).collect()
}

fn refusal(outcome: Result<FitResult, WorkflowError>) -> WorkflowError {
    match outcome {
        Ok(_) => panic!("#2937: the request must be refused, not fitted"),
        Err(error) => error,
    }
}

fn assert_input_refusal(outcome: Result<FitResult, WorkflowError>, message: &str) {
    let error = refusal(outcome);
    assert_eq!(error.failure_category(), FailureCategory::Input, "{error}");
    assert_eq!(error.variant_name(), "FitFailure::Input", "{error}");
    assert!(error.to_string().contains(message), "the message must stay `{message}`: {error}");
}

#[test]
fn bernoulli_marginal_slope_spec_refusal_raises_its_category_2937() {
    init_parallelism();
    let x = line(80);
    let z: Vec<f64> = (0..80).map(|i| (1.7 * i as f64).sin()).collect();
    let y: Vec<f64> = x.iter().zip(&z).map(|(x, z)| f64::from(x + 0.5 * z > 0.0)).collect();
    let config = FitConfig {
        slope_formula: Some("x".to_string()),
        z_column: Some("z".to_string()),
        ..FitConfig::default()
    };
    let data = dataset(&[("y", &y), ("x", &x), ("z", &z)]);
    let mut materialized = materialize("y ~ x", &data, &config).expect("materialize");
    let FitRequest::BernoulliMarginalSlope(ref mut request) = materialized.request else {
        panic!("expected a Bernoulli marginal-slope request");
    };
    request.spec.y[0] = 0.5;
    assert_input_refusal(
        fit_model(materialized.request),
        "bernoulli-marginal-slope requires binary y in {0,1}",
    );
}

#[test]
fn binomial_location_scale_spec_refusal_raises_its_category_2937() {
    init_parallelism();
    let x = line(80);
    let y: Vec<f64> = x.iter().map(|&x| f64::from(x > 0.0)).collect();
    let config = FitConfig { noise_formula: Some("s(x, k=6)".to_string()), ..config("binomial") };
    assert_input_refusal(
        fit_from_formula("y ~ s(x, k=8)", &dataset(&[("y", &y), ("x", &x)]), &config),
        "identify only the composite q = -threshold / sigma",
    );
}

#[test]
fn transformation_normal_response_basis_refusal_raises_its_category_2937() {
    init_parallelism();
    let x = line(60);
    let y: Vec<f64> = x.iter().map(|x| x + 0.25 * (7.0 * x).sin()).collect();
    let config =
        FitConfig { family: Some("transformation-normal".to_string()), ..FitConfig::default() };
    let data = dataset(&[("x", &x), ("y", &y)]);
    let mut materialized = materialize("y ~ s(x, k=6)", &data, &config).expect("materialize");
    let FitRequest::TransformationNormal(ref mut request) = materialized.request else {
        panic!("expected a transformation-normal request");
    };
    request.config.response_degree = 0;
    assert_input_refusal(
        fit_model(materialized.request),
        "response_degree must be >= 1 for the I-spline basis, got 0",
    );
}

/// The two refusals this route raises before any fit runs.
#[test]
fn survival_location_scale_baseline_refusals_are_configuration_errors_2937() {
    init_parallelism();
    let fit = |time: &[f64], every: usize, noise: Option<&str>| {
        let x = line(30);
        let event: Vec<f64> = (0..30).map(|i| f64::from(i % every == 0)).collect();
        let data: EncodedDataset = dataset(&[("time", time), ("event", &event), ("x", &x)]);
        let config = FitConfig {
            survival_likelihood: Some("location-scale".to_string()),
            baseline_target: "weibull".to_string(),
            noise_formula: noise.map(str::to_string),
            ..FitConfig::default()
        };
        refusal(fit_from_formula("Surv(time, event) ~ s(x, k=6)", &data, &config))
    };
    // With a constant scale and no time wiggle the fit reads no time offset, so
    // the baseline target has no parameter.
    let times: Vec<f64> = (1..=30).map(f64::from).collect();
    let unread = fit(&times, 3, None);
    assert_eq!(unread.variant_name(), "WorkflowError::InvalidConfig", "{unread}");
    // Tied exit times give the time basis no knot domain.
    let tied = fit(&[5.0; 30], 2, Some("x"));
    assert_eq!(tied.variant_name(), "WorkflowError::InvalidConfig", "{tied}");
}

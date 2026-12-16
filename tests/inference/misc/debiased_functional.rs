//! The average of a fitted curve and of its slope, corrected for the penalty.

use crate::common::{config, dataset, saved};
use gam::FitConfig;
use gam::inference::debiased_functional::{DebiasedFunctionalTarget, debiased_functional};
use gam::test_support::rng::TestRng;

const N: usize = 1500;

/// The average slope was once the average value (#1120). A model with a linear term was refused.
/// Weights of 7 gave a seventh of the standard error (#3542).
#[test]
fn the_averages_of_a_curve_and_of_its_slope_recover_the_truth() {
    let mut rng = TestRng::new(1120);
    let [x, z] = [0, 1].map(|_| (0..N).map(|_| 2.0 * rng.unit()).collect::<Vec<f64>>());
    let mean: Vec<f64> = x.iter().zip(&z).map(|(x, z)| x * x - 0.7 * z).collect();
    let y: Vec<f64> = mean.iter().map(|mean| mean + 0.1 * rng.normal()).collect();
    let average = |values: &[f64]| values.iter().sum::<f64>() / N as f64;
    let config = FitConfig { weight_column: Some("w".to_string()), ..config("gaussian") };
    let report = |terms: &str, weight: f64, target: &DebiasedFunctionalTarget| {
        let data = dataset(&[("x", &x), ("z", &z), ("y", &y), ("w", &[weight; N])]);
        let model = saved(&format!("y ~ {terms}"), &data, &config);
        debiased_functional(&model, &config, &data, target)
            .unwrap_or_else(|error| panic!("{terms}, {}: {error}", target.label()))
    };
    let value = DebiasedFunctionalTarget::AverageValue { weights: None };
    let derivative_column = None;
    let slope = DebiasedFunctionalTarget::AverageDerivative { weights: None, derivative_column };
    for (target, truth) in [(&value, average(&mean)), (&slope, 2.0 * average(&x))] {
        let [one, seven] = [1.0, 7.0].map(|weight| report("s(x) + z", weight, target));
        let (what, estimate, error) = (target.label(), one.theta_debiased, one.se);
        eprintln!("{what}: {estimate} with an error of {error}, the truth is {truth}");
        assert!(0.0 < error && error < 0.05, "{what}: an error of {error}");
        assert!((estimate - truth).abs() < 4.0 * error, "{what}: {estimate}, not {truth}");
        for (a, b) in [
            (estimate, seven.theta_debiased),
            (error, seven.se),
            (one.ci_lower, seven.ci_lower),
            (one.ci_upper, seven.ci_upper),
        ] {
            assert!((b / a - 1.0).abs() < 1e-6, "{what}: {b} under weights of 7, not {a}");
        }
    }
    // The residuals of a model with an intercept add up to zero.
    for terms in ["x", "s(x) + z"] {
        let found = report(terms, 1.0, &value).theta_plugin;
        assert!((found - average(&y)).abs() < 1e-8, "{terms}: {found}, not {}", average(&y));
    }
}

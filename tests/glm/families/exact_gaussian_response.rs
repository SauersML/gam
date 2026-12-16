//! Gaussian fits to a response without noise.

use crate::common::{config, dataset, fit_standard, grid};
use gam::inference::model_payload_builders::{StandardPayloadInputs, assemble_standard_payload};

/// The fit to a constant had no inference, so it could not be saved, and then one with a wrong
/// number of degrees of freedom (#2254).
#[test]
fn a_constant_response_gives_a_complete_fit_2254() {
    let x = grid(120);
    for level in [3.7, 0.0, -2.5] {
        let data = dataset(&[("x", &x), ("y", &[level; 120])]);
        for terms in ["1", "x", "s(x, k=10)", "duchon(x, centers=8)", "matern(x, centers=8)"] {
            let formula = format!("y ~ {terms}");
            let what = format!("{formula} at {level}");
            let result = fit_standard(&formula, &data, &config("gaussian"));
            let fit = &result.fit;
            let size = fit.beta.len();
            // An infinite penalty leaves only some coefficients free.
            let gauge = &fit.geometry.as_ref().expect("a geometry").coefficient_gauge;
            assert_eq!(gauge.raw_total(), size, "{what}");
            let hessian = fit.penalized_hessian().expect("a Hessian");
            assert_eq!([hessian.nrows(), hessian.ncols()], [gauge.reduced_total(); 2], "{what}");
            assert!(hessian.iter().all(|value| value.is_finite()), "{what}: the Hessian");

            let inference = fit.inference.as_ref().expect("an inference");
            let traces = &inference.penalty_block_trace;
            let counts = [traces.len(), inference.edf_by_block.len()];
            assert_eq!(counts, [fit.lambdas.len(); 2], "{what}");
            let mut parts = traces.iter().chain(&inference.edf_by_block);
            assert!(parts.all(|part| part.is_finite() && *part >= -1e-9), "{what}: {traces:?}");
            let influence = inference.coefficient_influence.as_ref().expect("the influence");
            assert_eq!(influence.dim(), (size, size), "{what}");
            let edf = fit.edf_total().expect("the degrees of freedom");
            for sum in [influence.diag().sum(), size as f64 - traces.iter().sum::<f64>()] {
                assert!((sum - edf).abs() <= 1e-6 * (1.0 + edf), "{what}: {sum} is not {edf}");
            }
            // A penalty has nothing to give way to.
            let most = size as f64 + if traces.is_empty() { 1e-6 } else { -1e-6 };
            assert!((0.0..=most).contains(&edf), "{what}: {edf} of {size} degrees of freedom");

            let fitted = result.design.design.dot(&fit.beta);
            assert!(fitted.iter().all(|value| (value - level).abs() <= 1e-8), "{what}: {fitted}");
            let payload = assemble_standard_payload(StandardPayloadInputs {
                formula,
                dataset: &data,
                fit_config: &config("gaussian"),
                result,
            });
            assert!(payload.is_ok(), "{what}: {:?}", payload.err());
        }
    }
}

/// The dispersion is zero because the line holds each value, not because all are equal.
#[test]
fn a_response_on_a_line_has_no_dispersion_2254() {
    let y = [1.0, 2.0, 3.0, 4.0];
    let data = dataset(&[("x", &[0.0, 1.0, 2.0, 3.0]), ("y", &y)]);
    let fit = fit_standard("y ~ x", &data, &config("gaussian"));
    assert_eq!(fit.fit.standard_deviation, 0.0);
    for (fitted, y) in fit.design.design.dot(&fit.fit.beta).iter().zip(y) {
        assert!((fitted - y).abs() <= 4.0 * f64::EPSILON * (fitted + y), "{fitted} is not {y}");
    }
    let covariance = fit.fit.beta_covariance().expect("a covariance");
    assert!(covariance.iter().all(|value| *value == 0.0));
}

/// The smallest noise is still noise.
#[test]
fn a_nearly_constant_response_has_a_dispersion_2254() {
    let noise = 1e-13;
    let y: Vec<f64> = (0..96).map(|i| 1.0 + f64::from(i % 2) * noise).collect();
    let data = dataset(&[("x", &grid(96)), ("y", &y)]);
    let fit = fit_standard("y ~ s(x, k=10)", &data, &config("gaussian"));
    assert!(fit.fit.standard_deviation > 0.0);
    let range = 1.0 - 1.001 * noise..=1.0 + 2.001 * noise;
    for fitted in fit.design.design.dot(&fit.fit.beta) {
        assert!(range.contains(&fitted), "{fitted} is not in {range:?}");
    }
}

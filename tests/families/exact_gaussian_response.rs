//! Gaussian fits to a response without noise.

use crate::common::{config, dataset, fit_standard, grid};
use gam::data::EncodedDataset;
use gam::estimate::UnifiedFitResult;
use gam::inference::model_payload_builders::{StandardPayloadInputs, assemble_standard_payload};
use gam::{FitResult, StandardFitResult, fit_model, materialize};
use gam_problem::LOG_STRENGTH_MIN;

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

/// The ridge of `x` is the mean square of `x`. Beside 1e16 the penalties of `s(z)` were rounding,
/// so its directions counted as free.
#[test]
fn the_unit_of_a_covariate_does_not_change_the_fit_to_a_constant() {
    let x = grid(120);
    let z: Vec<f64> = (0..120).map(|i| (7 * i % 120) as f64 / 119.0).collect();
    let fit = |unit: f64| {
        let x: Vec<f64> = x.iter().map(|value| unit * value).collect();
        let data = dataset(&[("x", &x), ("z", &z), ("y", &[3.7; 120])]);
        fit_standard("y ~ x + s(z, k=10)", &data, &config("gaussian")).fit
    };
    let traces = |fit: &UnifiedFitResult| {
        fit.inference.as_ref().expect("an inference").penalty_block_trace.clone()
    };
    let plain = traces(&fit(1.0));
    for unit in [1.0, 1e-8, 1e8] {
        let fit = fit(unit);
        let edf = fit.edf_total().expect("the degrees of freedom");
        assert!((edf - 1.0).abs() <= 1e-9, "x in units of {unit:e}: {edf}");
        for (trace, plain) in traces(&fit).iter().zip(&plain) {
            assert!((trace - plain).abs() <= 1e-9, "x in units of {unit:e}: {trace}, not {plain}");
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

/// The fit of `formula`, and the one that does not look for an exact response first.
fn both_ways(formula: &str, data: &EncodedDataset) -> [StandardFitResult; 2] {
    let settings = config("gaussian");
    let request = materialize(formula, data, &settings).expect("a request").request;
    let Ok(FitResult::Standard(direct)) = fit_model(request) else {
        panic!("`{formula}` did not return the standard fit")
    };
    [fit_standard(formula, data, &settings), direct]
}

fn assert_no_criterion(fit: &UnifiedFitResult, what: &str) {
    let criteria = [fit.reml_score(), fit.penalized_objective(), fit.reported_log_likelihood()];
    assert_eq!(criteria, [None; 3], "{what}");
    assert!(fit.at_zero_dispersion_boundary(), "{what}");
}

/// The residuals are rounding, and so was a criterion made of them: one way gave -641, the
/// other 0 (#2595).
#[test]
fn an_exact_fit_has_no_criterion_2595() {
    let x: Vec<f64> = grid(80).iter().map(|x| 2.0 * x - 1.0).collect();
    for (terms, level, slope) in [("1", 3.0, 0.0), ("x", 0.5, 1.25), ("s(x)", 0.5, 1.25)] {
        let y: Vec<f64> = x.iter().map(|x| level + slope * x).collect();
        for fit in both_ways(&format!("y ~ {terms}"), &dataset(&[("x", &x), ("y", &y)])) {
            assert_no_criterion(&fit.fit, terms);
            assert_eq!([fit.fit.standard_deviation, fit.fit.deviance], [0.0; 2], "{terms}");
            for (fitted, y) in fit.design.design.dot(&fit.fit.beta).iter().zip(&y) {
                assert!((fitted - y).abs() <= 1e-9, "{terms}: {fitted} is not {y}");
            }
            if terms == "s(x)" {
                // The wiggles are forbidden and the line is free.
                let rho = &fit.fit.log_lambdas;
                let free = rho.iter().filter(|rho| **rho == LOG_STRENGTH_MIN).count();
                let forbidden = rho.iter().filter(|rho| **rho > 0.0).count();
                assert_eq!([rho.len(), free, forbidden], [2, 1, 1], "{rho}");
                let edf = fit.fit.edf_total().expect("the degrees of freedom");
                assert!((edf - 2.0).abs() < 1e-5, "{edf} degrees of freedom");
            }
            let saved = serde_json::to_string(&fit.fit).expect("a saved fit");
            assert!(saved.contains("\"reml_score\":null"), "{terms}: {saved}");
            assert_no_criterion(&serde_json::from_str(&saved).expect("the fit"), terms);
        }
    }
}

/// A tensor has penalties for its curvature and for each part of what that leaves. A plane has
/// the two slopes but no part in `x z`, so the penalty of that part does not give way.
#[test]
fn an_exact_plane_takes_three_degrees_of_freedom_2663() {
    let point = |i: usize| [(i / 12) as f64 * 2.0 / 11.0 - 1.0, (i % 12) as f64 * 1.6 / 11.0 - 0.8];
    let [x, z] = [0, 1].map(|axis| (0..144).map(|i| point(i)[axis]).collect::<Vec<f64>>());
    let y: Vec<f64> = x.iter().zip(&z).map(|(x, z)| 0.5 + 1.25 * x - 0.75 * z).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    let fit = fit_standard("y ~ te(x, z)", &data, &config("gaussian"));
    assert_no_criterion(&fit.fit, "te(x, z)");
    assert_eq!(fit.fit.standard_deviation, 0.0);
    let rho = &fit.fit.log_lambdas;
    let free = rho.iter().filter(|rho| **rho == LOG_STRENGTH_MIN).count();
    assert!(0 < free && free < rho.len(), "{rho}");
    let edf = fit.fit.edf_total().expect("the degrees of freedom");
    assert!((edf - 3.0).abs() < 1e-5, "{edf} degrees of freedom");
    for (fitted, y) in fit.design.design.dot(&fit.fit.beta).iter().zip(&y) {
        assert!((fitted - y).abs() < 1e-9, "{fitted} is not {y}");
    }
}

#[test]
fn a_fit_with_noise_has_a_criterion_2595() {
    let x: Vec<f64> = grid(80).iter().map(|x| 2.0 * x - 1.0).collect();
    let noise = |i: usize| 0.01 * ((i % 7) as f64 - 3.0);
    let y: Vec<f64> = x.iter().enumerate().map(|(i, x)| 0.5 + 1.25 * x + noise(i)).collect();
    let [fit, direct] = both_ways("y ~ x", &dataset(&[("x", &x), ("y", &y)])).map(|fit| fit.fit);
    let [score, other] = [&fit, &direct].map(|fit| fit.reml_score().expect("a criterion"));
    assert!((score - other).abs() <= 1e-9, "{score} and {other}");
    assert!(fit.standard_deviation > 0.0 && !fit.at_zero_dispersion_boundary());

    // A number that was saved for an exact fit is not read as its criterion.
    let mut saved = serde_json::to_value(&fit).expect("a saved fit");
    assert!(saved["reml_score"].is_number(), "{saved}");
    saved["standard_deviation"] = serde_json::json!(0.0);
    assert_no_criterion(&serde_json::from_value(saved).expect("the fit"), "without dispersion");
}

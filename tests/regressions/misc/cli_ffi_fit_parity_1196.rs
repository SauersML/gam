//! The command line (`fit_from_formula`) and the Python package (`fit_formula_to_payload`)
//! return the same fit (#1196). Each once built its own request with its own tolerances,
//! and a shape-constrained smooth that fitted in one failed in the other (#1191).

use crate::common::{dataset, fit_standard, noisy_curve};
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::solver::fit_orchestration::{
    FitRequest, StandardFitOptionsInputs, canonical_standard_fit_options, materialize,
};
use gam::{FitConfig, init_parallelism};

#[test]
fn cli_and_ffi_standard_fit_paths_are_identical_by_construction() {
    init_parallelism();
    let [x, y] = noisy_curve(400, 11, 0.05, f64::sqrt);
    let data = dataset(&[("x", &x), ("y", &y)]);
    let config = FitConfig::default();
    let inputs = StandardFitOptionsInputs {
        firth_bias_reduction: config.firth,
        ..Default::default()
    };
    let policy = canonical_standard_fit_options(&config, inputs);
    for shape in ["", "monotone_increasing", "monotone_decreasing", "convex", "concave"] {
        let formula = match shape {
            "" => "y ~ s(x)".to_string(),
            _ => format!("y ~ s(x, shape={shape})"),
        };
        let request = materialize(&formula, &data, &config).expect("materialize");
        let FitRequest::Standard(request) = &request.request else {
            panic!("`{formula}` is not a standard request");
        };
        let used = &request.options;
        assert_eq!(
            (used.tol, used.max_iter, used.compute_inference, used.skip_rho_posterior_inference),
            (
                policy.tol,
                policy.max_iter,
                policy.compute_inference,
                policy.skip_rho_posterior_inference
            ),
            "`{formula}` does not use the shared options"
        );
        if shape.is_empty() {
            // The exact spline scan takes this one, and its coefficients are of another kind.
            continue;
        }
        let payload = fit_formula_to_payload(formula.clone(), &data, &config)
            .unwrap_or_else(|error| panic!("`{formula}`: {error}"));
        let python = &payload.fit_result.as_ref().expect("the payload has a fit").beta;
        let cli = fit_standard(&formula, &data, &config).fit.beta;
        assert_eq!(python.len(), cli.len(), "`{formula}`");
        let scale = cli.iter().fold(1.0_f64, |a, b| a.max(b.abs()));
        for (a, b) in python.iter().zip(&cli) {
            assert!((a - b).abs() < 1e-8 * scale, "`{formula}`: {a} from Python, {b} from the CLI");
        }
    }
}

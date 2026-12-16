//! Regression: in the low-noise regime (σ = 0.01, n = 400),
//! a smooth fit should recover its truth essentially exactly. REML should
//! pick a very small smoothing parameter; the only error source is basis
//! truncation. For a smooth truth like sin(2π·x), any reasonable smoother
//! should achieve RMSE ≤ 0.005 (= σ/2).
//!
//! Any failure here points to (a) the smoothing-parameter optimizer
//! plateauing too early, (b) a hidden penalty floor that prevents
//! λ → 0, or (c) a basis representation defect.

use crate::common::{config, eta_at, fit_standard};
use crate::basis_smooth::smooths::matern_nu_sweep_easy_truth::build_data;
use gam::test_support::reference::rmse;
use gam::init_parallelism;

fn fit_predict(formula: &str, data: &gam::data::EncodedDataset, x_test: &[f64]) -> Vec<f64> {
    let fit = fit_standard(formula, data, &config("gaussian"));
    eta_at(&fit, 2, &[(0, x_test)])
}

#[test]
fn low_noise_smooth_truth_recovered_tightly() {
    init_parallelism();
    let sigma = 0.01_f64;
    let data = build_data(400, sigma, 151);
    let x_test: Vec<f64> = (0..400).map(|i| 0.001 + 0.998 * i as f64 / 399.0).collect();
    let y_truth: Vec<f64> = x_test
        .iter()
        .map(|&t| (2.0 * std::f64::consts::PI * t).sin())
        .collect();

    let cases: &[(&str, &str)] = &[
        ("matern", "matern(x)"),
        ("duchon", "duchon(x)"),
        ("smooth", "smooth(x)"),
        ("s_default", "s(x)"),
    ];

    // Budget: 0.005 = σ/2. Noise floor at this n is much smaller, so this
    // is generous.
    let budget = 0.005_f64;
    let mut violations = Vec::<String>::new();
    for (label, body) in cases {
        let yhat = fit_predict(&format!("y ~ {body}"), &data, &x_test);
        let r = rmse(&yhat, &y_truth);
        eprintln!("[low-noise] {label:10} rmse={r:.5}");
        if r > budget {
            violations.push(format!("{label}: rmse {r:.5} > {budget}"));
        }
    }
    assert!(
        violations.is_empty(),
        "low-noise (σ=0.01) smooth fit not tight to truth:\n  - {}",
        violations.join("\n  - "),
    );
}

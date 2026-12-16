//! Regression: predicting at the exact training input rows
//! should reproduce the in-sample fitted values to high precision. Any
//! discrepancy indicates a bug in the predict-time design rebuild (it's
//! constructing a different basis from the fit-time design).
//!
//! Setup: 200 sorted x ∈ [0, 1], y = 0.6 sin(2π x) + ε with σ = 0.05.
//! Fit with `s(x)`, then call build_term_collection_design at the same
//! x values. Compare to the in-sample yhat = design.apply(beta). The
//! per-point difference should be ≤ 1e-9.

use crate::common::{config, dataset, eta_at, fit_standard};
use gam::matrix::LinearOperator;
use gam::init_parallelism;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

#[test]
fn predict_at_training_points_matches_fitted_values() {
    init_parallelism();
    let mut rng = StdRng::seed_from_u64(229);
    let noise = Normal::new(0.0, 0.05).expect("normal");
    let n = 200usize;
    let x: Vec<f64> = (0..n)
        .map(|i| 0.01 + 0.98 * i as f64 / (n as f64 - 1.0))
        .collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&t| 0.6 * (2.0 * std::f64::consts::PI * t).sin() + noise.sample(&mut rng))
        .collect();

    let data = dataset(&[("x", &x), ("y", &y)]);

    let fit = fit_standard("y ~ s(x, k=10)", &data, &config("gaussian"));

    // In-sample fitted: use the design captured in the fit
    let fitted = fit.design.design.apply(&fit.fit.beta).to_vec();

    // Predict-time rebuild at the same x's
    let pred = eta_at(&fit, 2, &[(0, &x)]);

    assert_eq!(
        fitted.len(),
        pred.len(),
        "fitted and predicted vectors have different length"
    );
    let mut max_diff = 0.0_f64;
    let mut bad_count = 0usize;
    for i in 0..n {
        let d = (fitted[i] - pred[i]).abs();
        if d > max_diff {
            max_diff = d;
        }
        if d > 1e-9 {
            bad_count += 1;
        }
    }
    eprintln!("[predict-train] max_diff={max_diff:.3e} bad_count={bad_count}/{n}");
    assert!(
        max_diff <= 1e-9,
        "predict-at-training mismatched fitted values: max |fit − pred| = {max_diff:.3e} \
         ({bad_count} points exceed 1e-9). This indicates the predict-time design \
         rebuild produces a different basis from the fit-time design."
    );
}

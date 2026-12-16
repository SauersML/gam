//! Regression: `matern(x, nu=ν)` should produce
//! similar-quality fits across ν ∈ {1/2, 3/2, 5/2, 7/2, 9/2} for a smooth
//! truth that all ν values can represent.
//!
//! Truth: f(x) = sin(2π·x), σ = 0.05, n = 240. RMSE budget is 0.10 (~2σ).
//! Several ν values previously collapsed (RMSE > 0.5) due to a basin
//! / length-scale init issue. The data-aware length_scale auto-init fixed
//! some ν values, but not all. This test asserts uniform quality across
//! all five ν values.

use crate::common::{config, dataset, eta_at, fit_standard};
use gam::test_support::reference::rmse;
use gam::init_parallelism;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

pub(crate) fn build_data(n: usize, sigma: f64, seed: u64) -> gam::data::EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let ux = Uniform::new(0.0, 1.0).expect("uniform");
    let noise = Normal::new(0.0, sigma).expect("normal");
    let mut x: Vec<f64> = (0..n).map(|_| ux.sample(&mut rng)).collect();
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let y: Vec<f64> = x
        .iter()
        .map(|&t| (2.0 * std::f64::consts::PI * t).sin() + noise.sample(&mut rng))
        .collect();
    dataset(&[("x", &x), ("y", &y)])
}

fn fit_predict(formula: &str, data: &gam::data::EncodedDataset, x_test: &[f64]) -> Vec<f64> {
    let fit = fit_standard(formula, data, &config("gaussian"));
    eta_at(&fit, 2, &[(0, x_test)])
}

#[test]
fn matern_nu_sweep_uniform_quality_on_sin1() {
    init_parallelism();
    let data = build_data(240, 0.05, 137);
    let x_test: Vec<f64> = (0..400).map(|i| 0.001 + 0.998 * i as f64 / 399.0).collect();
    let y_truth: Vec<f64> = x_test
        .iter()
        .map(|&t| (2.0 * std::f64::consts::PI * t).sin())
        .collect();

    let cases: &[(&str, &str)] = &[
        ("nu=1/2", "matern(x, nu=1/2)"),
        ("nu=3/2", "matern(x, nu=3/2)"),
        ("nu=5/2", "matern(x, nu=5/2)"),
        ("nu=7/2", "matern(x, nu=7/2)"),
        ("nu=9/2", "matern(x, nu=9/2)"),
    ];

    // sin(2π x) is in C^∞ and exactly representable by any Matern of any ν
    // (in the basis-completion limit). RMSE should be at noise-floor
    // ~σ/√(n/k) ~ 0.05/√24 ≈ 0.01 for any well-tuned fit. Budget 0.08 to
    // accommodate any tightness loss from k or length_scale init.
    let budget = 0.08_f64;
    let mut violations = Vec::<String>::new();
    for (label, body) in cases {
        let yhat = fit_predict(&format!("y ~ {body}"), &data, &x_test);
        let r = rmse(&yhat, &y_truth);
        eprintln!("[matern-nu] {label:8} rmse={r:.4}");
        if r > budget {
            violations.push(format!("{label}: rmse {r:.4} > {budget:.2}"));
        }
    }
    assert!(
        violations.is_empty(),
        "matern ν sweep not uniformly good on easy sin1 truth:\n  - {}",
        violations.join("\n  - "),
    );
}

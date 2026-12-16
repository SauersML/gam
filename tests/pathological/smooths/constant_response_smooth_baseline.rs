//! Regression: when the response y is constant (no signal),
//! a 1D smooth fit should produce predictions tightly clustered around
//! that constant. Predicted span on a dense grid must be ≤ a few σ.
//!
//! Setup: n=200 uniform x ∈ [0, 1], y = 0.7 + ε with σ = 0.05. The truth
//! is f(x) = 0.7. Any sane smooth should drive λ → ∞ and recover a
//! near-constant prediction with span ≤ 0.05. A failure here indicates
//! the smoothing-parameter optimizer is not properly going to the
//! infinite-smoothness limit.

use crate::common::{config, dataset, eta_at, fit_standard};
use gam::init_parallelism;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

fn build_data(n: usize, sigma: f64, c: f64, seed: u64) -> gam::data::EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let ux = Uniform::new(0.0, 1.0).expect("uniform");
    let noise = Normal::new(0.0, sigma).expect("normal");
    let mut x: Vec<f64> = (0..n).map(|_| ux.sample(&mut rng)).collect();
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let y: Vec<f64> = (0..n).map(|_| c + noise.sample(&mut rng)).collect();
    dataset(&[("x", &x), ("y", &y)])
}

fn fit_predict(formula: &str, data: &gam::data::EncodedDataset, x_test: &[f64]) -> Vec<f64> {
    let fit = fit_standard(formula, data, &config("gaussian"));
    eta_at(&fit, 2, &[(0, x_test)])
}

fn span(v: &[f64]) -> f64 {
    let mx = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
    mx - mn
}

#[test]
fn constant_truth_predicted_span_is_tight() {
    init_parallelism();
    let data = build_data(200, 0.05, 0.7, 97);
    let x_test: Vec<f64> = (0..400).map(|i| 0.001 + 0.998 * i as f64 / 399.0).collect();
    let cases: &[(&str, &str)] = &[
        ("matern", "matern(x)"),
        ("duchon", "duchon(x)"),
        ("smooth", "smooth(x)"),
        ("s_default", "s(x)"),
    ];
    // Truth has span 0. Predicted span should be at most a few times σ; we
    // allow 0.05 (= 1 × σ). Larger spans indicate REML failed to drive λ
    // toward infinity for a no-signal truth.
    let budget = 0.05_f64;
    let mut violations = Vec::<String>::new();
    for (label, body) in cases {
        let yhat = fit_predict(&format!("y ~ {body}"), &data, &x_test);
        let s = span(&yhat);
        let mean: f64 = yhat.iter().sum::<f64>() / yhat.len() as f64;
        eprintln!("[const-truth] {label:10} span={s:.4} mean={mean:.3}");
        if s > budget {
            violations.push(format!(
                "{label}: span {s:.4} > {budget:.2} (REML did not max-smooth a constant truth)"
            ));
        }
    }
    assert!(
        violations.is_empty(),
        "constant-truth fit has too-large prediction span:\n  - {}",
        violations.join("\n  - "),
    );
}

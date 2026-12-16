//! Regression: every standard 1D smooth family must recover
//! a low-degree polynomial truth to near noise-floor accuracy. A cubic
//! polynomial is in the null space of most penalty terms (second derivative
//! squared), so REML can drive the smoothing parameter to zero with no
//! penalty cost — the fit should be effectively unbiased.
//!
//! Truth: f(x) = 0.5 + 1.2 x − 1.5 x² + 0.8 x³ on x ∈ [0, 1], σ = 0.05,
//! n = 240. Truth peak-to-peak ≈ 1.0. Sane fit should achieve
//! RMSE ≤ 0.025 (= σ/2) for every family — this is what an OLS cubic fit
//! gets on the same data.

use crate::common::{config, dataset, eta_at, fit_standard};
use gam::test_support::reference::rmse;
use gam::init_parallelism;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

fn build_data(n: usize, sigma: f64, seed: u64) -> gam::data::EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let ux = Uniform::new(0.0, 1.0).expect("uniform");
    let noise = Normal::new(0.0, sigma).expect("normal");
    let mut x: Vec<f64> = (0..n).map(|_| ux.sample(&mut rng)).collect();
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let f = |t: f64| 0.5 + 1.2 * t - 1.5 * t * t + 0.8 * t * t * t;
    let y: Vec<f64> = x.iter().map(|&t| f(t) + noise.sample(&mut rng)).collect();
    dataset(&[("x", &x), ("y", &y)])
}

fn fit_predict(formula: &str, data: &gam::data::EncodedDataset, x_test: &[f64]) -> Vec<f64> {
    let fit = fit_standard(formula, data, &config("gaussian"));
    eta_at(&fit, 2, &[(0, x_test)])
}

#[test]
fn cubic_polynomial_truth_recovered_at_noise_floor() {
    init_parallelism();
    let data = build_data(240, 0.05, 53);
    let x_test: Vec<f64> = (0..400).map(|i| 0.001 + 0.998 * i as f64 / 399.0).collect();
    let f = |t: f64| 0.5 + 1.2 * t - 1.5 * t * t + 0.8 * t * t * t;
    let y_truth: Vec<f64> = x_test.iter().map(|&t| f(t)).collect();

    let cases: &[(&str, &str)] = &[
        ("matern", "matern(x)"),
        ("duchon", "duchon(x)"),
        ("smooth", "smooth(x)"),
        ("s_default", "s(x)"),
    ];

    // A cubic polynomial sits in (or very near) the null space of every
    // standard smoothing penalty. REML should drive λ → 0 and recover the
    // truth to noise-floor / sqrt(n). With n=240 and σ=0.05, the noise-
    // limited RMSE bound is ~0.05 / sqrt(240/8) ≈ 0.009; allow 0.030
    // for any reasonable mid-basis fit.
    let budget = 0.030_f64;
    let mut violations = Vec::<String>::new();
    for (label, body) in cases {
        let yhat = fit_predict(&format!("y ~ {body}"), &data, &x_test);
        let r = rmse(&yhat, &y_truth);
        eprintln!("[poly] {label:10} rmse={r:.4}");
        if r > budget {
            violations.push(format!("{label}: rmse {r:.4} > {budget:.3}"));
        }
    }
    assert!(
        violations.is_empty(),
        "cubic polynomial truth not recovered to noise floor:\n  - {}",
        violations.join("\n  - "),
    );
}

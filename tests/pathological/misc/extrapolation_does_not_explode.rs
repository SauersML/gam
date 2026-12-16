//! Regression guard: predictions just outside the training support must
//! stay bounded — no orders-of-magnitude blow-up characteristic of TPS
//! kernels exploding outside the convex hull of their centres.
//!
//! Fit a smooth on x ∈ [0, 1]. Predict at x ∈ {-0.05, -0.02, 1.02, 1.05}.
//! Truth peak-to-peak is ~2 (sin curve); a sane extrapolation should stay
//! within a few times the training range. Asserts |pred| ≤ 10 (very
//! lenient — a real failure would be 100x larger).
//!
//! Currently passing — kept as a regression guard.

use crate::common::{config, dataset, eta_at, fit_standard};
use gam::init_parallelism;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

fn fit_predict(formula: &str, x_train: &[f64], y_train: &[f64], x_test: &[f64]) -> Vec<f64> {
    let data = dataset(&[("x", x_train), ("y", y_train)]);
    let fit = fit_standard(formula, &data, &config("gaussian"));
    eta_at(&fit, 2, &[(0, x_test)])
}

fn make_sin_data() -> (Vec<f64>, Vec<f64>) {
    let mut rng = StdRng::seed_from_u64(17);
    let u = Uniform::new(0.0, 1.0).expect("uniform");
    let noise = Normal::new(0.0, 0.05).expect("normal");
    let n = 200usize;
    let mut x: Vec<f64> = (0..n).map(|_| u.sample(&mut rng)).collect();
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let y: Vec<f64> = x
        .iter()
        .map(|t| (2.0 * std::f64::consts::PI * t).sin() + noise.sample(&mut rng))
        .collect();
    (x, y)
}

#[test]
fn smooth_predictions_just_outside_training_range_stay_bounded() {
    init_parallelism();
    let (x, y) = make_sin_data();
    // Slightly outside both ends — well within "natural extrapolation" range.
    let x_test = vec![-0.05, -0.02, 1.02, 1.05];

    let cases: &[(&str, &str)] = &[
        ("smooth", "smooth(x)"),
        ("matern", "matern(x)"),
        ("duchon", "duchon(x)"),
    ];
    for (label, body) in cases {
        let pred = fit_predict(&format!("y ~ {body}"), &x, &y, &x_test);
        let abs_max = pred
            .iter()
            .cloned()
            .fold(0.0_f64, f64::max)
            .max(pred.iter().cloned().fold(0.0_f64, |a, v| a.max(v.abs())));
        eprintln!(
            "[extrap] {label:10}  preds={:?}  abs_max={abs_max:.3}",
            pred
        );
        assert!(
            abs_max < 10.0,
            "{label}: extrapolation exploded to abs max {abs_max:.3} (budget 10.0); preds={pred:?}"
        );
    }
}

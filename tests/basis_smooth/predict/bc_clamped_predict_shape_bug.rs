//! Regression guard for the original `s(x, bc=clamped)` predict-shape
//! bug:
//!
//!     failed to build prediction design: Dimension mismatch:
//!     frozen identifiability transform mismatch: design has 22 columns
//!     but transform has 24 rows
//!
//! The fit's frozen spec stored an identifiability transform sized for
//! the *unconstrained* basis (24 cols), but the predict-time design
//! builder applied the BC linear constraints first, producing a 22-col
//! design that didn't match the saved transform. Fixed by freezing the
//! post-constraint transform so predict and fit see the same basis.
//!
//! This test currently passes; keep it as a regression guard so any
//! future reintroduction of the column-count mismatch fails loudly.
//! See `bc_predict_dimension_invariants.rs` for broader BC-variant
//! dimension coverage.

use crate::common::{config, dataset, fit_standard};
use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::init_parallelism;
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

#[test]
fn bspline_bc_clamped_predict_at_new_points_succeeds() {
    init_parallelism();
    let mut rng = StdRng::seed_from_u64(7);
    let u = Uniform::new(0.0, 1.0).expect("uniform");
    let noise = Normal::new(0.0, 0.05).expect("normal");
    let n = 200usize;
    let mut x: Vec<f64> = (0..n).map(|_| u.sample(&mut rng)).collect();
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let y: Vec<f64> = x
        .iter()
        .map(|t| (2.0 * std::f64::consts::PI * t).sin() + noise.sample(&mut rng))
        .collect();

    let data = dataset(&[("x", &x), ("y", &y)]);

    let fit = fit_standard("y ~ s(x, bc=clamped)", &data, &config("gaussian"));

    // Predict at 50 new uniform points.
    let n_test = 50;
    let mut new_data = Array2::<f64>::zeros((n_test, 2));
    for i in 0..n_test {
        let xt = 0.01 + 0.98 * (i as f64) / ((n_test - 1) as f64);
        new_data[[i, 0]] = xt;
        new_data[[i, 1]] = 0.0;
    }

    // The original bug failed here with "frozen identifiability transform
    // mismatch: design has N columns but transform has M rows".
    let design = build_term_collection_design(new_data.view(), &fit.resolvedspec)
        .expect("BC clamped predict design should rebuild from frozen spec");
    let pred = design.design.apply(&fit.fit.beta);
    assert_eq!(pred.len(), n_test, "predict returned wrong length");
    assert!(
        pred.iter().all(|v| v.is_finite()),
        "predict produced non-finite values"
    );
}

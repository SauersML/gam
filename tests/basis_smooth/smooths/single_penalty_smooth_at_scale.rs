//! `s(x, double_penalty=false)` is fitted like every other smooth, at every size.
//!
//! The error is held against the fit's own variance: a REML fit whose basis can
//! follow the curve has a mean squared error near `σ²·edf/n`, bias included. What
//! the basis itself cannot follow is not in that variance. A linear spline with
//! `k` pieces misses a sine of `p` periods by about `(2πp/k)⁴/1440`, so its error
//! stays below the noise's share on one period, but not on five.

use csv::StringRecord;
use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Normal};

const NOISE_SD: f64 = 0.3;

fn truth(periods: f64, x: f64) -> f64 {
    (periods * std::f64::consts::TAU * x).sin()
}

fn assert_recovers_truth(formula: &str, n: usize, periods: f64) {
    let mut rng = StdRng::seed_from_u64(n as u64);
    let noise = Normal::new(0.0, NOISE_SD).expect("normal");
    let rows = (0..n)
        .map(|_| {
            let x: f64 = rng.random();
            let y = truth(periods, x) + noise.sample(&mut rng);
            StringRecord::from(vec![x.to_string(), y.to_string()])
        })
        .collect();
    let headers = ["x", "y"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode");
    let config = FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() };
    let FitResult::Standard(fit) = fit_from_formula(formula, &data, &config).expect("fit") else {
        panic!("{formula}: expected a standard fit");
    };
    let grid = Array2::from_shape_fn((400, 2), |(row, column)| {
        if column == 0 { 0.02 + 0.96 * row as f64 / 399.0 } else { 0.0 }
    });
    let design = build_term_collection_design(grid.view(), &fit.resolvedspec).expect("grid design");
    let curve = design.design.apply(&fit.fit.beta);
    let mse = curve
        .iter()
        .zip(grid.column(0))
        .map(|(value, &x)| (value - truth(periods, x)).powi(2))
        .sum::<f64>()
        / grid.nrows() as f64;
    let edf = fit.fit.edf_total().expect("edf");
    let variance = NOISE_SD * NOISE_SD * edf / n as f64;
    let case = format!("{formula}, n = {n}, {periods} periods, {} columns", fit.fit.beta.len());
    assert!(edf > 2.0 * periods && edf < n as f64 / 4.0, "{case}: edf {edf}");
    assert!(mse < 2.0 * variance, "{case}: MSE {mse:e}, σ²·edf/n = {variance:e}");
}

#[test]
fn a_single_penalty_smooth_recovers_its_curve_from_200_to_200_000_rows() {
    init_parallelism();
    for n in [200, 4_000, 200_000] {
        assert_recovers_truth("y ~ s(x, double_penalty=false)", n, 5.0);
    }
}

#[test]
fn linear_and_quintic_single_penalty_smooths_recover_their_curve() {
    init_parallelism();
    assert_recovers_truth("y ~ s(x, bs=ps, degree=1, penalty_order=1, double_penalty=false)", 4_000, 1.0);
    assert_recovers_truth("y ~ s(x, bs=ps, degree=5, penalty_order=3, double_penalty=false)", 4_000, 5.0);
}

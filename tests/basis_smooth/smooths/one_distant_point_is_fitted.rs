//! One `x` far from the rest leaves directions of `s(x)` that only the penalty
//! holds. Their curvature falls with `λ` through the rounding band of `XᵀWX + S_λ`
//! before the search reaches its optimum. A criterion that drops such a direction
//! jumps by `½·|ln σ|` there, about 14, and the search ends at the jump with a
//! large gradient. About one data set in four met it.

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

const ROWS: usize = 300;
const NOISE_SD: f64 = 0.2;

#[test]
fn one_distant_point_leaves_a_fit_that_recovers_the_curve() {
    init_parallelism();
    let config = FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() };
    let noise = Normal::new(0.0, NOISE_SD).expect("normal");
    let grid = Array2::from_shape_fn((200, 2), |(row, column)| {
        if column == 0 { 0.05 + 0.9 * row as f64 / 199.0 } else { 0.0 }
    });
    let (mut squared_error, mut variance) = (0.0, 0.0);
    for seed in 0..12 {
        let mut rng = StdRng::seed_from_u64(seed);
        let rows = (0..ROWS)
            .map(|row| {
                let x: f64 = if row == 0 { 100.0 } else { rng.random() };
                let y = (6.0 * x).sin() + noise.sample(&mut rng);
                StringRecord::from(vec![x.to_string(), y.to_string()])
            })
            .collect();
        let headers = ["x", "y"].map(String::from).to_vec();
        let data = encode_recordswith_inferred_schema(headers, rows).expect("encode");
        let fit = match fit_from_formula("y ~ s(x)", &data, &config) {
            Ok(FitResult::Standard(fit)) => fit,
            Ok(_) => panic!("seed {seed}: expected a standard fit"),
            Err(error) => panic!("seed {seed}: {error}"),
        };
        let design = build_term_collection_design(grid.view(), &fit.resolvedspec).expect("grid");
        let curve = design.design.apply(&fit.fit.beta);
        squared_error += curve
            .iter()
            .zip(grid.column(0))
            .map(|(value, &x)| (value - (6.0 * x).sin()).powi(2))
            .sum::<f64>()
            / grid.nrows() as f64;
        variance += NOISE_SD * NOISE_SD * fit.fit.edf_total().expect("edf") / ROWS as f64;
    }
    assert!(
        squared_error < 2.0 * variance,
        "summed MSE {squared_error:e}, summed σ²·edf/n = {variance:e}"
    );
}

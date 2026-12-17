//! The covariance of the noise predictor: over repeated samples its standard errors
//! are as large as the errors of the fitted log standard deviation, and they vary
//! along the covariate instead of repeating one number.

use csv::StringRecord;
use gam::smooth::build_term_collection_design;
use gam::solver::estimate::BlockRole;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use ndarray::{Array1, Array2, Axis, s};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use std::f64::consts::TAU;

const N: usize = 600;
const GRID: usize = 40;

fn log_sigma(x: f64) -> f64 {
    0.4 * (TAU * x).sin() - 0.2
}

#[test]
fn errors_of_the_noise_predictor_are_as_large_as_stated() {
    init_parallelism();
    let config = FitConfig {
        family: Some("gaussian".to_string()),
        noise_formula: Some("s(x)".to_string()),
        ..FitConfig::default()
    };
    let grid = Array2::from_shape_fn((GRID, 2), |(i, column)| match column {
        0 => 0.04 + 0.92 * i as f64 / (GRID - 1) as f64,
        _ => 0.0,
    });
    let truth = grid.column(0).mapv(log_sigma);
    let mut rng = StdRng::seed_from_u64(0x9E37_79B9);
    let (mut stated, mut made) = (Array1::<f64>::zeros(GRID), Array1::<f64>::zeros(GRID));
    for _ in 0..40 {
        let rows = (0..N)
            .map(|i| {
                let x = (i as f64 + 0.5) / N as f64;
                let z: f64 = StandardNormal.sample(&mut rng);
                let y = 2.0 * (3.0 * x).sin() + log_sigma(x).exp() * z;
                StringRecord::from(vec![x.to_string(), y.to_string()])
            })
            .collect();
        let headers = ["x", "y"].map(String::from).to_vec();
        let data = encode_recordswith_inferred_schema(headers, rows).expect("the table encodes");
        let FitResult::GaussianLocationScale(fit) =
            fit_from_formula("y ~ s(x)", &data, &config).expect("the fit")
        else {
            panic!("not a location-scale fit")
        };
        let design = build_term_collection_design(grid.view(), &fit.fit.noisespec_resolved)
            .expect("the noise design")
            .design
            .to_dense();
        let fit = &fit.fit.fit;
        let block = |role| &fit.block_by_role(role).expect("both predictors").beta;
        let beta = block(BlockRole::Scale);
        let start = block(BlockRole::Location).len();
        let own = start..start + beta.len();
        let covariance = fit.covariance_conditional.as_ref().expect("a covariance");
        let covariance = covariance.slice(s![own.clone(), own]);
        stated += &(design.dot(&covariance) * &design).sum_axis(Axis(1));
        made += &(design.dot(beta) - &truth).mapv(|error| error * error);
    }
    let ratio = (stated.sum() / made.sum()).sqrt();
    let largest = stated.iter().copied().fold(0.0, f64::max);
    let smallest = stated.iter().copied().fold(f64::INFINITY, f64::min);
    println!("stated / made error {ratio:.3}, variances from {smallest:.3e} to {largest:.3e}");
    assert!((ratio - 1.0).abs() < 0.2, "stated / made error {ratio:.3}");
    assert!(largest > 1.3 * smallest, "the stated variance is flat");
}

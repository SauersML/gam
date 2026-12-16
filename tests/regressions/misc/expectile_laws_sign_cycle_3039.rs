//! Each residual has the weight 0.9 or 0.1 by its sign. For these data one row next to the
//! curve changes its sign with every step, so the steps never end, and the fit was refused
//! (#3039). At the minimum the residual of that row is 0, and its weight is in between.

use crate::common::{config, dataset, fit_standard};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::f64::consts::TAU;

const ROWS: usize = 800;

#[test]
fn expectile_laws_reaches_generalized_fixed_point_through_sign_cycle_3039() {
    let mut rng = StdRng::seed_from_u64(1001);
    let unit = Uniform::new(0.0_f64, 1.0).expect("a law");
    let normal = Normal::new(0.0, 1.0).expect("a law");
    let x: Vec<f64> = (0..ROWS).map(|_| unit.sample(&mut rng)).collect();
    let mut row = |x: &f64| (TAU * x).sin() + (0.2 + 0.8 * x) * normal.sample(&mut rng);
    let y: Vec<f64> = x.iter().map(&mut row).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let fit = fit_standard("y ~ s(x)", &data, &config("expectile(0.9)"));
    let curve = fit.design.design.dot(&fit.fit.beta);

    // The intercept has no penalty and the smooth has the mean 0, so the weighted residuals
    // sum to 0.
    let [mut sum, mut weights, mut squares, mut above] = [0.0; 4];
    for (y, curve) in y.iter().zip(&curve) {
        let residual = y - curve;
        let weight = if residual > 0.0 { 0.9 } else { 0.1 };
        sum += weight * residual;
        weights += weight;
        squares += weight * residual * residual;
        above += f64::from(residual > 0.0) / ROWS as f64;
    }
    let sum = sum.abs() / f64::sqrt(weights * squares);
    assert!(sum <= 1e-8, "the weighted residuals sum to {sum:e}");
    // The expectile of the normal law is 0.8617, and 0.194 of the law is above it.
    assert!((above - 0.194).abs() <= 5.0 * 0.014, "{above} of the rows are above the curve");
}

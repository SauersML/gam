//! Each residual has the weight τ or 1 − τ by its sign. For some data one row next to the curve
//! changes its sign with every step, so the steps never end, and the fit was refused (#3039). At
//! the minimum the residual of that row is 0, and its weight is in between. At τ = 0.95 the
//! residual has to come nearer to 0 than a new search for the smoothing parameter can place it.

use crate::common::{config, dataset};
use gam::{FitConfig, FitResult, fit_from_formula};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::f64::consts::TAU;

const ROWS: usize = 800;

/// The relative sum of the weighted residuals of a fit, and the share of rows above the curve.
/// The intercept has no penalty and the smooth has the mean 0, so the sum is 0 at the minimum.
fn residuals(seed: u64, level: f64) -> Result<(f64, f64), String> {
    let mut rng = StdRng::seed_from_u64(seed);
    let unit = Uniform::new(0.0_f64, 1.0).expect("a law");
    let normal = Normal::new(0.0, 1.0).expect("a law");
    let x: Vec<f64> = (0..ROWS).map(|_| unit.sample(&mut rng)).collect();
    let mut row = |x: &f64| (TAU * x).sin() + (0.2 + 0.8 * x) * normal.sample(&mut rng);
    let y: Vec<f64> = x.iter().map(&mut row).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let request = FitConfig { expectile_tau: Some(vec![level]), ..config("expectile") };
    let fit = fit_from_formula("y ~ s(x)", &data, &request).map_err(|error| error.to_string())?;
    let FitResult::Standard(fit) = fit else {
        return Err("not a standard fit".to_string());
    };
    let curve = fit.design.design.dot(&fit.fit.beta);
    let [mut sum, mut weights, mut squares, mut above] = [0.0; 4];
    for (y, curve) in y.iter().zip(&curve) {
        let residual = y - curve;
        let weight = if residual > 0.0 { level } else { 1.0 - level };
        sum += weight * residual;
        weights += weight;
        squares += weight * residual * residual;
        above += f64::from(residual > 0.0) / ROWS as f64;
    }
    Ok((sum.abs() / f64::sqrt(weights * squares), above))
}

#[test]
fn expectile_laws_reaches_generalized_fixed_point_through_sign_cycle_3039() {
    let (sum, above) = residuals(1001, 0.9).expect("a fit");
    assert!(sum <= 1e-8, "the weighted residuals sum to {sum:e}");
    // The expectile of the normal law is 0.8617, and 0.194 of the law is above it.
    assert!((above - 0.194).abs() <= 5.0 * 0.014, "{above} of the rows are above the curve");
}

#[test]
fn expectile_fits_at_the_95th_level_reach_their_certificate() {
    // The coverage of the bands at this level (expectile_bands.rs) fits sixteen more of them.
    let failures: Vec<String> = (1020..1024)
        .filter_map(|seed| match residuals(seed, 0.95) {
            Ok((sum, _)) if sum <= 1e-8 => None,
            other => Some(format!("seed {seed}: {other:?}")),
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

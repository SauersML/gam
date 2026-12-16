//! #2351: moving a cloud of responses must not change their estimated curvature.
//!
//! The search for the curvature once ended at a bound taken from the distances to the origin of
//! the coordinates, not to the middle of the cloud. Unit vectors came out hyperbolic there, and
//! flat after a move.

use gam::geometry::estimate_curvature;
use ndarray::Array2;

// Deterministic RNG (splitmix64 -> unit / gaussian), no external deps.
use gam::utils::splitmix64;
fn next_unit(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
}
fn next_gauss(state: &mut u64) -> f64 {
    let u1 = next_unit(state).max(1.0e-12);
    let u2 = next_unit(state);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// `n` random directions in `R^dim`: a thin shell, all at distance one from the origin.
fn unit_normalized_cloud(n: usize, dim: usize, seed: u64) -> Array2<f64> {
    let mut st = seed;
    let mut out = Array2::<f64>::zeros((n, dim));
    for mut row in out.rows_mut() {
        let mut norm_sq = 0.0_f64;
        for j in 0..dim {
            let g = next_gauss(&mut st);
            row[j] = g;
            norm_sq += g * g;
        }
        let norm = norm_sq.sqrt();
        for j in 0..dim {
            row[j] /= norm;
        }
    }
    out
}

#[test]
fn the_estimate_moves_with_the_cloud() {
    let cloud = unit_normalized_cloud(500, 4, 0xC0FF_EE12_3456_7890);
    let here = estimate_curvature(cloud.view(), None, 0.95).expect("an estimate");
    let there = estimate_curvature((&cloud + 10.0).view(), None, 0.95).expect("an estimate");
    let near = |a: f64, b: f64| (a - b).abs() <= 1.0e-6 * a.abs();
    assert!(near(here.curvature, there.curvature), "{here:?} {there:?}");
    assert!(near(here.interval.0, there.interval.0), "{here:?} {there:?}");
    assert!(near(here.interval.1, there.interval.1), "{here:?} {there:?}");
    assert!(near(here.flatness_statistic, there.flatness_statistic), "{here:?} {there:?}");

    // In flat space the distances would follow a chi law. Only in hyperbolic space does normal
    // noise put all points at one distance, so the estimate is negative, and bounded.
    assert!(here.interval.0.is_finite() && here.interval.1 < 0.0, "{here:?}");
    assert!(here.flatness_statistic > 1.0e3, "{here:?}");
}

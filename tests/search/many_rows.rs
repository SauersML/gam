//! Fits on a hundred thousand to a million rows.

use crate::common::{config, dataset, fit_standard, grid};
use gam::test_support::rng::TestRng;
use std::f64::consts::TAU;

/// `n` even angles from 0 to 2π, without the end.
fn angles(n: usize) -> Vec<f64> {
    (0..n).map(|i| TAU * (i as f64) / (n as f64)).collect()
}

/// `n` latitudes and longitudes in degrees that cover the sphere evenly.
fn sphere(n: usize) -> [Vec<f64>; 2] {
    let lat = |i: usize| (1.0 - 2.0 * (i as f64) / (n as f64)).asin().to_degrees();
    let lon = |i: usize| (TAU * ((i as f64) * 0.61803398875).fract()).to_degrees() - 180.0;
    [(0..n).map(lat).collect(), (0..n).map(lon).collect()]
}

/// The response is `mean` with noise of size 0.1. The estimate of that size has a relative bias of
/// at most p/n and a relative standard error of 1/√(2(n − p)). A fit that stops too early has more
/// residual variance than that.
#[track_caller]
fn assert_noise(formula: &str, columns: &[(&str, &[f64])], mean: impl Fn(usize) -> f64) {
    let n = columns[0].1.len();
    let mut rng = TestRng::new(42);
    let y: Vec<f64> = (0..n).map(|i| mean(i) + 0.1 * rng.normal()).collect();
    let mut columns = columns.to_vec();
    columns.push(("y", &y));
    let fit = fit_standard(formula, &dataset(&columns), &config("gaussian")).fit;
    let (n, p) = (n as f64, fit.beta.len() as f64);
    let bound = p / n + 4.0 / (2.0 * (n - p)).sqrt();
    let error = fit.standard_deviation / 0.1 - 1.0;
    assert!(error.abs() <= bound, "`{formula}`: noise of 0.1 is off by {error}, over {bound}");
}

/// The truth is in the span up to an error of about 1e-3.
#[test]
fn a_hundred_thousand_rows_around_a_tube_give_the_size_of_the_noise() {
    let theta = angles(100_000);
    let h: Vec<f64> = (0..theta.len()).map(|i| -1.0 + 2.0 * ((i % 16) as f64) / 15.0).collect();
    let tube = "y ~ te(theta, h, periodic=[0], period=[6.283185307179586, None])";
    assert_noise(tube, &[("theta", &theta), ("h", &h)], |i| {
        1.0 + 0.55 * theta[i].cos() - 0.25 * (2.0 * theta[i]).sin() + 0.3 * h[i]
    });
}

/// Harmonics of degree 0, 1 and 2.
#[test]
fn a_million_rows_on_a_sphere_give_the_size_of_the_noise() {
    let [lat, lon] = sphere(1_000_000);
    let harmonic = "y ~ sphere(lat, lon, method=harmonic, max_degree=4)";
    assert_noise(harmonic, &[("lat", &lat), ("lon", &lon)], |i| {
        let [north, east] = [lat[i].to_radians(), lon[i].to_radians()];
        1.0 + north.sin() + (2.0 * east).cos() * north.cos().powi(2)
    });
}

/// Without noise the criterion is steep, and the search was refused where it stopped.
#[test]
fn three_smooths_of_a_hundred_thousand_rows_without_noise_are_fitted() {
    let n = 100_000;
    let (theta, x, [lat, lon]) = (angles(n), grid(n), sphere(n));
    let y: Vec<f64> = (0..n)
        .map(|i| theta[i].cos() + x[i] * (1.0 - x[i]) + lat[i].to_radians().sin())
        .collect();
    let columns: [(&str, &[f64]); 5] =
        [("theta", &theta), ("x", &x), ("lat", &lat), ("lon", &lon), ("y", &y)];
    let formula = "y ~ cyclic(theta, origin=0, period=6.283185307179586) \
                   + s(x, bc=anchored) + sphere(lat, lon, method=harmonic, max_degree=3)";
    let fit = fit_standard(formula, &dataset(&columns), &config("gaussian")).fit;
    // The part of the wave that the cyclic spline cannot follow.
    assert!(fit.standard_deviation < 1e-2, "{} is left of the response", fit.standard_deviation);
}

//! Fits on a hundred thousand to a million rows. Their times are printed but not checked,
//! because a shared machine has no steady times.

use crate::common::{config, dataset, grid};
use gam::data::EncodedDataset;
use gam::test_support::rng::TestRng;
use gam::{FitResult, fit_from_formula};
use std::f64::consts::TAU;
use std::time::Instant;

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

/// The number of coefficients and the residual scale of a Gaussian fit.
#[track_caller]
fn time_fit(formula: &str, data: &EncodedDataset) -> (usize, f64) {
    let start = Instant::now();
    let result = fit_from_formula(formula, data, &config("gaussian"));
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let fit = match result {
        Ok(FitResult::Standard(result)) => result.fit,
        Ok(_) => panic!("`{formula}` did not return the standard fit"),
        Err(error) => panic!("`{formula}` failed after {ms:.0} ms: {error}"),
    };
    let p = fit.beta.len();
    eprintln!("{formula}: n={} p={p} {ms:.0} ms", data.values.nrows());
    assert!(p > 0 && fit.beta.iter().all(|b| b.is_finite()), "`{formula}`: {:?}", fit.beta);
    (p, fit.standard_deviation)
}

#[test]
fn a_million_rows_on_a_sphere_are_fitted() {
    let [lat, lon] = sphere(1_000_000);
    let mean = |(lat, lon): (&f64, &f64)| {
        1.0 + lat.to_radians().sin() + (2.0 * lon.to_radians()).cos() * lat.to_radians().cos()
    };
    let y: Vec<f64> = lat.iter().zip(&lon).map(mean).collect();
    let data = dataset(&[("lat", &lat), ("lon", &lon), ("y", &y)]);
    time_fit("y ~ sphere(lat, lon, method=harmonic, max_degree=4)", &data);
}

/// Rows around a cylinder. The truth is in the span up to an error of about 1e-3. The estimate
/// of the residual scale then has a relative bias of at most p/n and a relative standard error
/// of 1/√(2(n − p)). A fit that stops too early has more residual variance than that.
#[test]
fn a_hundred_thousand_rows_give_the_size_of_the_noise() {
    let (n, sd) = (100_000, 0.1);
    let theta = angles(n);
    let h: Vec<f64> = (0..n).map(|i| -1.0 + 2.0 * ((i % 16) as f64) / 15.0).collect();
    let mut rng = TestRng::new(42);
    let y: Vec<f64> = theta
        .iter()
        .zip(&h)
        .map(|(t, h)| 1.0 + 0.55 * t.cos() - 0.25 * (2.0 * t).sin() + 0.3 * h + sd * rng.normal())
        .collect();
    let data = dataset(&[("theta", &theta), ("h", &h), ("y", &y)]);
    let tube = "y ~ te(theta, h, periodic=[0], period=[6.283185307179586, None])";
    let (p, estimate) = time_fit(tube, &data);
    let (n, p) = (n as f64, p as f64);
    let bound = p / n + 4.0 / (2.0 * (n - p)).sqrt();
    let error = estimate / sd - 1.0;
    assert!(error.abs() <= bound, "the residual scale {estimate} is off by {error}, over {bound}");
}

#[test]
fn large_scale_perf_mixed_three_smooths_n100k() {
    let n = 100_000;
    let (theta, x, [lat, lon]) = (angles(n), grid(n), sphere(n));
    let y: Vec<f64> = (0..n)
        .map(|i| theta[i].cos() + x[i] * (1.0 - x[i]) + lat[i].to_radians().sin())
        .collect();
    let columns: [(&str, &[f64]); 5] =
        [("theta", &theta), ("x", &x), ("lat", &lat), ("lon", &lon), ("y", &y)];
    let formula = "y ~ cyclic(theta, origin=0, period=6.283185307179586) \
                   + s(x, bc=anchored) + sphere(lat, lon, method=harmonic, max_degree=3)";
    time_fit(formula, &dataset(&columns));
}

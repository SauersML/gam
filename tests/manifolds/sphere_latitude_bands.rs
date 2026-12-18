//! The error of a sphere smooth may not depend on the latitude (#1246). Few rows are near the
//! poles, so the errors of one sample say little there, and eight samples count together.

use crate::common::{config, dataset, eta_at, fit_standard};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::f64::consts::TAU;

/// The equator is the third.
const BANDS: [(f64, f64); 5] = [(-1.4, -1.2), (-1.0, -0.8), (-0.4, 0.4), (0.8, 1.0), (1.2, 1.4)];

/// Harmonics up to degree 2 of angles in radians.
fn truth(lat: f64, lon: f64) -> f64 {
    let (x, y) = (lat.cos() * lon.cos(), lat.cos() * lon.sin());
    1.0 + 0.6 * lat.sin() + 0.4 * (x * x - y * y) + 0.6 * x * y
}

/// The sum of the squared errors in each band after a fit to 800 rows, spread evenly.
fn errors(formula: &str, seed: u64) -> [f64; 5] {
    let mut rng = StdRng::seed_from_u64(seed);
    let height = Uniform::new(-1.0_f64, 1.0).expect("a range");
    let turn = Uniform::new(0.0_f64, TAU).expect("a range");
    let noise = Normal::new(0.0, 0.1).expect("a deviation");
    let mut columns = [const { Vec::new() }; 3];
    for _ in 0..800 {
        let (lat, lon) = (height.sample(&mut rng).asin(), turn.sample(&mut rng));
        let y = truth(lat, lon) + noise.sample(&mut rng);
        columns.iter_mut().zip([lat, lon, y]).for_each(|(column, value)| column.push(value));
    }
    let [lat, lon, y] = &columns;
    let data = dataset(&[("lat", lat), ("lon", lon), ("y", y)]);
    let fit = fit_standard(formula, &data, &config("gaussian"));
    BANDS.map(|(south, north)| {
        let (lats, lons): (Vec<f64>, Vec<f64>) = (0..256)
            .map(|i| (f64::from(i / 32), f64::from(i % 32)))
            .map(|(i, j)| (south + (north - south) * (i + 0.5) / 8.0, TAU * j / 32.0))
            .unzip();
        let fitted = eta_at(&fit, 3, &[(0, &lats), (1, &lons)]);
        let gaps = fitted.iter().zip(lats.iter().zip(&lons)).map(|(v, (a, b))| v - truth(*a, *b));
        gaps.map(|gap| gap * gap).sum()
    })
}

/// The error in the worst band, relative to the equator, without one of the samples.
fn unevenness(samples: &[[f64; 5]], left_out: Option<usize>) -> f64 {
    let total = |band: usize| -> f64 {
        let kept = samples.iter().enumerate().filter(|(i, _)| left_out != Some(*i));
        kept.map(|(_, errors)| errors[band]).sum()
    };
    let worst = [0, 1, 3, 4].map(total).into_iter().fold(0.0, f64::max);
    (worst / total(2)).sqrt()
}

/// The harmonics may be worse than the kernel by three deviations of the difference, which come
/// from the fits without one of the samples.
#[test]
fn the_error_of_a_sphere_smooth_is_even_over_the_latitudes_1246() {
    let samples = ["method=harmonic, max_degree=8", "k=100"].map(|size| {
        let formula = format!("y ~ sphere(lat, lon, radians=true, {size})");
        [2025, 7, 101, 2026, 99, 13, 44, 256].map(|seed| errors(&formula, seed))
    });
    let ratios = |left_out| samples.each_ref().map(|samples| unevenness(samples, left_out));
    let [harmonic, kernel] = ratios(None);
    assert!(harmonic < 1.4, "the worst band has {harmonic} times the error of the equator");
    let differences: Vec<f64> = (0..8)
        .map(|i| ratios(Some(i)))
        .map(|[harmonic, kernel]| harmonic - kernel)
        .collect();
    let mean = differences.iter().sum::<f64>() / 8.0;
    let squares: f64 = differences.iter().map(|difference| (difference - mean).powi(2)).sum();
    let deviation = (7.0 / 8.0 * squares).sqrt();
    let difference = harmonic - kernel;
    assert!(difference <= 3.0 * deviation, "{harmonic} and {kernel}, deviation {deviation}");
}

//! The interval `μ̂ ± z·√(Var(μ̂) + σ̂²)` for a new observation, where a fit spends a quarter
//! of its rows as degrees of freedom (#1765). Two mistakes make it too narrow there: a `σ̂²` that
//! divides by `n` instead of `n − edf`, and leaving out the variance of the mean.

use super::*;
use gam_math::probability::normal_cdf;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::f64::consts::PI;

#[test]
fn an_observation_interval_covers_where_the_fit_is_very_flexible_1765() {
    const N: usize = 300;
    const WAVES: usize = 160;
    const NOISE: f64 = 0.02;
    let n = N as f64;
    let at = |row: usize| row as f64 / (N - 1) as f64;
    let mut rng = StdRng::seed_from_u64(13);
    let mut noise = || {
        let (u1, u2): (f64, f64) = (rng.random(), rng.random());
        (-2.0 * u1.max(1e-12).ln()).sqrt() * (2.0 * PI * u2).cos() * NOISE
    };
    let x = Array2::from_shape_fn((N, WAVES), |(row, wave)| {
        let turn = PI * wave.div_ceil(2) as f64 * at(row);
        if wave % 2 == 1 { turn.sin() } else { turn.cos() }
    });
    let truth = Array1::from_shape_fn(N, |row| {
        (1..=8).map(|k| f64::from(k).recip() * (PI * f64::from(k) * at(row)).sin()).sum::<f64>()
    });
    let y = Array1::from_shape_fn(N, |row| truth[row] + noise());
    let fit = |compute_inference: bool| {
        fit_gamwith_heuristic_log_lambdas(
            x.clone(),
            y.view(),
            Array1::ones(N).view(),
            Array1::zeros(N).view(),
            &[BlockwisePenalty::new(0..WAVES, Array2::eye(WAVES))],
            None,
            LikelihoodSpec::new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Identity),
            ),
            &FitOptions {
                max_iter: 200,
                tol: 1e-11,
                nullspace_dims: vec![0],
                compute_inference,
                ..FitOptions::default()
            },
        )
        .expect("a fit")
    };
    let bare = fit(false).standard_deviation;
    let fit = fit(true);
    let sigma = fit.standard_deviation;
    assert!((bare / sigma - 1.0).abs() < 1e-9, "{bare} without standard errors, {sigma} with them");

    let edf = fit.edf_total().expect("the degrees of freedom");
    let fitted = x.dot(&fit.beta);
    let residual: f64 = y.iter().zip(&fitted).map(|(y, fitted)| (y - fitted).powi(2)).sum();
    let (variance, wanted) = (sigma * sigma, residual / (n - edf));
    assert!(edf / n > 0.15, "{edf} degrees of freedom are too few to tell the divisors apart");
    assert!((variance / wanted - 1.0).abs() < 5e-3, "a variance of {variance}, not {wanted}");
    assert!((0.7..=1.4).contains(&(sigma / NOISE)), "a noise of {sigma} instead of {NOISE}");

    // New observations at the same places. Beside the interval, the two that the mistakes give.
    let covariance = fit.beta_covariance_corrected().expect("the covariance");
    let of_the_mean = (x.dot(covariance) * &x).sum_axis(Axis(1));
    let mut covered = [0.0; 3];
    let mut places = Vec::new();
    for row in 0..N {
        let off = truth[row] + noise() - fitted[row];
        let whole = of_the_mean[row] + variance;
        for (share, band) in covered.iter_mut().zip([whole, variance, whole * (1.0 - edf / n)]) {
            *share += f64::from(u8::from(off.abs() <= 1.959964 * band.sqrt())) / n;
        }
        places.push(normal_cdf(off / whole.sqrt()));
    }
    let [covered, without_the_mean, over_n] = covered;
    assert!((0.925..=0.975).contains(&covered), "a 95% interval covers {covered}");
    assert!(without_the_mean < covered - 0.02, "{without_the_mean} without the mean's variance");
    assert!(over_n < covered - 0.02, "{over_n} with a variance over n");

    // Kolmogorov's distance of the places in the predictive distribution from evenly spread ones.
    places.sort_by(f64::total_cmp);
    let distance = places.iter().enumerate().map(|(rank, place)| {
        (place - rank as f64 / n).abs().max(((rank + 1) as f64 / n - place).abs())
    });
    let distance = distance.fold(0.0, f64::max);
    assert!(distance < 0.07, "the predictive distribution is off by {distance}");
}

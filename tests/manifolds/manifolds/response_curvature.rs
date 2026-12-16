//! The curvature κ of a cloud of responses, on clouds that were made with a known one (#944).
//!
//! The points are exp(σz) in a plane. For small σ one of them carries the Fisher information
//! 64σ⁴/9 about κ, so the standard error of the estimate is 3 / (8σ²√n).

use gam::geometry::constant_curvature::ConstantCurvature;
use gam::geometry::{
    CurvatureVerdict, ResponseCurvatureFit, RiemannianManifold, fit_response_curvature,
    response_curvature_criterion,
};
use gam::test_support::rng::TestRng;
use ndarray::{Array1, Array2};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::f64::consts::{FRAC_PI_4, PI};

const SIGMA: f64 = 0.1;
/// The 95 % quantile of χ² with one degree of freedom.
const LIMIT: f64 = 3.841458820694124;

fn tangents(rows: usize, seed: u64) -> Array2<f64> {
    let mut rng = TestRng::new(seed);
    Array2::from_shape_simple_fn((rows, 2), || SIGMA * rng.normal())
}

fn cloud(kappa: f64, mut points: Array2<f64>) -> Array2<f64> {
    let manifold = ConstantCurvature::new(points.ncols(), kappa);
    let origin = Array1::zeros(points.ncols());
    for mut point in points.rows_mut() {
        let end = manifold.exp_map(origin.view(), point.view()).expect("a point");
        point.assign(&end);
    }
    points
}

fn fit(points: &Array2<f64>) -> ResponseCurvatureFit {
    fit_response_curvature(points.view(), points.ncols(), 0.95).expect("a curvature")
}

/// All clouds have the same z, so the error is nearly the same in each.
#[test]
fn the_estimate_follows_the_curvature() {
    const ROWS: usize = 12_000;
    let error = 3.0 / (8.0 * SIGMA * SIGMA * (ROWS as f64).sqrt());
    let mut last = f64::NEG_INFINITY;
    for kappa in [-3.0, -1.0, 0.0, 1.0, 3.0] {
        let fit = fit(&cloud(kappa, tangents(ROWS, 944)));
        let estimate = fit.kappa_hat;
        assert!((estimate - kappa).abs() < 3.0 * error, "{estimate} for {kappa} ± {error}");
        assert!(estimate > last, "{estimate} for {kappa} is not above {last}");
        assert!(!fit.railed_at_resolution_limit && !fit.railed_at_hyperbolic_resolution_limit);
        last = estimate;
    }
}

/// Twice the drop of the criterion from the truth to the estimate has mean 1 and variance 2.
/// The interval holds the curvatures with a drop below the limit, and the sign counts as known
/// when 0 is not one of them. At κ = −0.5 that is rare, and with |κ| = 3 it happens in 70 of
/// 100 clouds.
#[test]
fn the_interval_and_the_test_of_flatness_have_their_level() {
    const DRAWS: usize = 80;
    for (row, kappa) in [-3.0, -0.5, 0.0, 3.0].into_iter().enumerate() {
        let draw = |draw: usize| {
            let points = cloud(kappa, tangents(1000, (1000 * row + draw) as u64));
            let fit = fit(&points);
            let criterion = |kappa: f64| {
                response_curvature_criterion(points.view(), 2, kappa).expect("a criterion").0
            };
            let drop = |kappa: f64| 2.0 * (criterion(kappa) - criterion(fit.kappa_hat));
            let interval = fit.profile_ci.ci_lo..=fit.profile_ci.ci_hi;
            for kappa in [kappa, 0.0] {
                let inside = interval.contains(&kappa);
                let drop = drop(kappa);
                assert!(inside == (drop < LIMIT) || (drop - LIMIT).abs() < 1e-3, "{fit:?}");
            }
            let verdict = match (interval.start() > &0.0, interval.end() < &0.0) {
                (true, _) => CurvatureVerdict::Spherical,
                (_, true) => CurvatureVerdict::Hyperbolic,
                _ => CurvatureVerdict::Flat,
            };
            assert_eq!(fit.profile_ci.verdict, verdict, "{fit:?}");
            assert_eq!(fit.sign_resolved, verdict != CurvatureVerdict::Flat, "{fit:?}");
            assert!((fit.flatness.lr_stat - drop(0.0)).abs() < 1e-6, "{fit:?}");
            [drop(kappa), f64::from(drop(kappa) < LIMIT), f64::from(fit.sign_resolved)]
        };
        let draws: Vec<[f64; 3]> = (0..DRAWS).into_par_iter().map(draw).collect();
        let mean = |i: usize| draws.iter().map(|draw| draw[i]).sum::<f64>() / DRAWS as f64;
        let [drop, covered, curved] = [0, 1, 2].map(mean);
        assert!((drop - 1.0).abs() < 4.0 * f64::sqrt(2.0 / DRAWS as f64), "{kappa}: {drop}");
        assert!(covered >= 0.85, "{kappa}: {covered} of the intervals hold it");
        if kappa.abs() < 1.0 {
            assert!(curved < 0.2, "{kappa}: {curved} of the clouds are not flat");
        } else {
            assert!(curved > 0.55, "{kappa}: only {curved} of the clouds are not flat");
        }
    }
}

/// The cloud nearly fills a half sphere, so the criterion falls up to the largest curvature that
/// the distances allow. The estimate is only a bound then, and it was given as an estimate
/// (#1104).
#[test]
fn a_cloud_that_fills_its_sphere_gives_a_bound() {
    let mut rng = TestRng::new(1104);
    let mut points = Array2::from_shape_simple_fn((2000, 5), || rng.normal());
    for mut point in points.rows_mut() {
        let length = (0.55 + 0.37 * rng.unit()) * FRAC_PI_4;
        point *= length / point.dot(&point).sqrt();
    }
    let fit = fit(&cloud(4.0, points));
    assert!(fit.railed_at_resolution_limit, "{} is given as an estimate", fit.kappa_hat);
    let share = fit.kappa_r2 / (PI * PI);
    assert!((share - 1.0).abs() < 1e-6, "the bound is {share} of the largest curvature");
}

/// The lower end of the search once came from the distance to the origin of the coordinates and
/// not to the center of the cloud, so points on a unit sphere were called hyperbolic with full
/// confidence (#2351).
#[test]
fn constant_curvature_verdict_is_translation_invariant() {
    let mut rng = TestRng::new(0xC0FF_EE12_3456_7890);
    let mut cloud = Array2::from_shape_simple_fn((500, 4), || rng.normal());
    for mut row in cloud.rows_mut() {
        let norm = row.dot(&row).sqrt();
        row /= norm;
    }
    let [here, moved] = [fit(&cloud), fit(&(&cloud + 10.0))];
    assert_eq!(here.profile_ci.verdict, moved.profile_ci.verdict);
    let at_the_edge = here.railed_at_resolution_limit
        || here.railed_at_hyperbolic_resolution_limit
        || here.profile_ci.lo_at_bound
        || here.profile_ci.hi_at_bound;
    assert!(!at_the_edge, "the estimate {} is at an edge of the search", here.kappa_hat);
    assert!(!moved.railed_at_hyperbolic_resolution_limit);
}

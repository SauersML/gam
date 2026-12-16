//! The curvature of a `curv(x1, x2)` smooth as an estimate: its sign, its interval and
//! the test of flatness, on data from the model itself at a known curvature (#944).
//! #1404 and #1464 found every estimate at the upper end of the search.

use crate::common::{config, dataset, fit_standard, term_spec};
use gam::data::EncodedDataset;
use gam::geometry::curvature_estimand::{CurvatureVerdict, KappaEstimateSupport};
use gam::init_parallelism;
use gam::smooth::{CurvatureInference, SmoothBasisSpec, curvature_inference_forspec};
use gam::terms::basis::{
    build_constant_curvature_basis, constant_curvature_realized_centers,
    realized_constant_curvature_length_scale,
};
use gam::test_support::rng::TestRng;
use gam::types::LikelihoodSpec;
use ndarray::{Array1, Array2};

struct Design {
    rows: usize,
    options: &'static str,
    radius: f64,
    noise: f64,
    /// The range of the truth over the reference range; the range of the fit if absent.
    range: Option<f64>,
}

/// Points in a disk. The response is a function of the smooth's own span at curvature
/// `kappa`, scaled to variance 1, plus noise; without `kappa` it is only noise.
fn draw(design: &Design, formula: &str, kappa: Option<f64>, seed: u64) -> EncodedDataset {
    let mut rng = TestRng::new(seed);
    let mut points = Array2::zeros((design.rows, 2));
    let mut noise = Array1::zeros(design.rows);
    for (mut point, noise) in points.rows_mut().into_iter().zip(&mut noise) {
        let (a, b) = loop {
            let (a, b) = (2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0);
            if a * a + b * b <= 1.0 {
                break (a, b);
            }
        };
        (point[0], point[1]) = (a * design.radius, b * design.radius);
        *noise = design.noise * rng.normal();
    }
    let (x1, x2) = (points.column(0).to_vec(), points.column(1).to_vec());
    let with = |y: Array1<f64>| dataset(&[("y", &y.to_vec()), ("x1", &x1), ("x2", &x2)]);
    let Some(kappa) = kappa else { return with(noise) };
    let term = term_spec(formula, &with(Array1::zeros(design.rows))).expect(formula);
    let SmoothBasisSpec::ConstantCurvature { spec, .. } = &term.smooth_terms[0].basis else {
        panic!("`{formula}` is not a constant-curvature term");
    };
    let mut truth = spec.clone();
    (truth.kappa, truth.kappa_fixed, truth.double_penalty) = (kappa, true, false);
    if let Some(range) = design.range {
        let centers = constant_curvature_realized_centers(points.view(), &truth).expect("centers");
        let reference = realized_constant_curvature_length_scale(centers.view(), 0.0);
        truth.length_scale = range * reference.expect("a range");
        truth.length_scale_fixed = true;
    }
    let basis = build_constant_curvature_basis(points.view(), &truth).expect("the true basis");
    let columns = basis.design.to_dense();
    let signal = columns.dot(&Array1::from_shape_fn(columns.ncols(), |j| 1.0 / (1.0 + j as f64)));
    let (mean, sd) = (signal.sum() / design.rows as f64, signal.std(0.0));
    assert!(sd > 0.0, "the truth at {kappa} is constant");
    with((signal - mean) / sd + noise)
}

fn infer(design: &Design, kappa: Option<f64>, seed: u64) -> CurvatureInference {
    init_parallelism();
    let formula = format!("y ~ curv(x1, x2, {})", design.options);
    let data = draw(design, &formula, kappa, seed);
    let fit = fit_standard(&formula, &data, &config("gaussian"));
    let (ones, zeros) = (Array1::ones(design.rows), Array1::zeros(design.rows));
    curvature_inference_forspec(
        data.values.view(),
        data.values.column(0),
        ones.view(),
        zeros.view(),
        &fit.resolvedspec,
        0,
        LikelihoodSpec::gaussian_identity(),
        0.95,
    )
    .expect("inference")
}

#[test]
fn the_sign_of_the_curvature_is_found() {
    let large = Design { rows: 600, options: "centers=10", radius: 0.68, noise: 0.02, range: None };
    let fixed_range = Design {
        rows: 220,
        options: "centers=12, length_scale=0.8",
        radius: 0.45,
        ..large
    };
    for (design, kappa, seed) in [
        (&large, 0.75, 0x5151_0001),
        (&large, -0.75, 0x5151_0003),
        (&large, 2.0, 0x5151_0001),
        (&large, -2.0, 0x5151_0003),
        (&fixed_range, 2.0, 11),
        (&fixed_range, -2.0, 11),
    ] {
        let found = infer(design, Some(kappa), seed);
        let wrong =
            if kappa > 0.0 { CurvatureVerdict::Hyperbolic } else { CurvatureVerdict::Spherical };
        assert!(found.kappa_hat * kappa > 0.0, "{kappa}: found {}", found.kappa_hat);
        assert_ne!(found.ci.verdict, wrong, "{kappa}");
        assert!(found.flatness.p_value < 0.05, "{kappa}: p {}", found.flatness.p_value);
    }
    let found = infer(&large, None, 0x5151_0002);
    assert!(found.flatness.p_value > 0.05, "noise: p {}", found.flatness.p_value);
    assert_eq!(found.ci.verdict, CurvatureVerdict::Flat, "noise");
}

/// Of nine data sets, three for each range of the truth. A rate of 5 % gives more than
/// two misses once in 120 runs.
const DATA_SETS: u64 = 9;
const MISSES: usize = 2;

fn replicates(kappa: f64, seed: u64) -> Vec<CurvatureInference> {
    let found: Vec<_> = (0..DATA_SETS)
        .map(|r| {
            let range = Some([0.5, 1.0, 2.0][r as usize % 3]);
            let design = Design { rows: 120, options: "centers=6", radius: 0.6, noise: 0.10, range };
            infer(&design, Some(kappa), seed ^ (r << 8))
        })
        .collect();
    let missed = found.iter().filter(|found| {
        let ci = &found.ci;
        let (below, above) = (kappa < ci.ci_lo, kappa > ci.ci_hi);
        // An end at the edge of the search says nothing about what lies beyond.
        let open = below && ci.lo_at_bound || above && ci.hi_at_bound;
        let inside = ci.kappa_hat_support == KappaEstimateSupport::Interior;
        assert!(!(below || above) || inside && !open, "no answer for {kappa}: {ci:?}");
        below || above
    });
    assert!(missed.count() <= MISSES, "the intervals miss {kappa}");
    found
}

#[test]
fn intervals_cover_the_true_curvature() {
    for (kappa, seed) in [(1.0, 0x5EED_0944_0000_0000), (-1.0, 0x5EED_0944_2747_0000)] {
        let found = replicates(kappa, seed);
        let estimates: Vec<f64> = found.iter().map(|found| found.kappa_hat).collect();
        let at_the_edge = |found: &&CurvatureInference| {
            found.ci.kappa_hat_support != KappaEstimateSupport::Interior
        };
        assert!(found.iter().filter(at_the_edge).count() < found.len() / 2, "{estimates:?}");
        let wrong = estimates.iter().filter(|estimate| **estimate * kappa <= 0.0).count();
        assert!(wrong <= MISSES, "{kappa}: {estimates:?}");
        let mean = estimates.iter().sum::<f64>() / estimates.len() as f64;
        assert!((mean - kappa).abs() < 1.0, "{kappa}: mean {mean}");
    }
}

#[test]
fn the_flatness_test_holds_its_size() {
    let found = replicates(0.0, 0x71A7_0944_0000_0000);
    let p: Vec<f64> = found.iter().map(|found| found.flatness.p_value).collect();
    assert!(p.iter().filter(|p| **p < 0.05).count() <= MISSES, "{p:?}");
    let mean = p.iter().sum::<f64>() / p.len() as f64;
    let deviation = (1.0 / (12.0 * p.len() as f64)).sqrt();
    assert!((mean - 0.5).abs() <= 4.0 * deviation, "mean p {mean}: {p:?}");
}

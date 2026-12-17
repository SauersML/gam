//! Measure-jet smooths in the marginal-slope and transformation models.

use crate::common::{config, dataset, fit_standard};
use gam::families::bms::BernoulliMarginalSlopeFitResult;
use gam::matrix::LinearOperator;
use gam::smooth::{SmoothBasisSpec, TermCollectionSpec, build_term_collection_design};
use gam::test_support::capture_logs;
use gam::test_support::reference::{pearson, rmse};
use gam::test_support::rng::TestRng;
use gam::{FitConfig, FitResult, fit_from_formula};
use gam_math::probability::normal_cdf;
use log::LevelFilter;
use ndarray::{Array1, Array2};
use std::f64::consts::PI;

fn level(x1: f64, x2: f64) -> f64 {
    -0.2 + 0.7 * (PI * x1).sin() + 0.3 * (PI * x2).cos()
}

fn slope(x1: f64) -> f64 {
    0.2 + 0.9 * x1
}

/// `n` rows of the covariates, the outcome and the score.
fn draw(n: usize, seed: u64) -> [Vec<f64>; 4] {
    let mut rng = TestRng::new(seed);
    let mut outcomes = TestRng::new(seed.wrapping_add(1));
    let mut columns = [const { Vec::new() }; 4];
    for _ in 0..n {
        let (x1, x2, z) = (rng.unit(), rng.unit(), rng.normal());
        let chance = normal_cdf(level(x1, x2) + slope(x1) * z);
        let y = f64::from(outcomes.unit() < chance);
        columns.iter_mut().zip([x1, x2, y, z]).for_each(|(column, value)| column.push(value));
    }
    columns
}

/// The fit with the same smooth for the level and for the slope.
fn fit(smooth: &str, [x1, x2, y, z]: &[Vec<f64>; 4]) -> BernoulliMarginalSlopeFitResult {
    let config = FitConfig {
        link: Some("probit".to_string()),
        slope_formula: Some(smooth.to_string()),
        z_column: Some("z".to_string()),
        ..config("bernoulli-marginal-slope")
    };
    let data = dataset(&[("x1", x1), ("x2", x2), ("y", y), ("z", z)]);
    match fit_from_formula(&format!("y ~ {smooth}"), &data, &config) {
        Ok(FitResult::BernoulliMarginalSlope(fit)) => fit,
        Ok(_) => panic!("`{smooth}` gave another kind of fit"),
        Err(error) => panic!("`{smooth}` failed: {error}"),
    }
}

/// The smooth of these terms at new points.
fn values(terms: &TermCollectionSpec, beta: &Array1<f64>, points: &Array2<f64>) -> Vec<f64> {
    let design = build_term_collection_design(points.view(), terms).expect("a basis");
    design.design.apply(beta).to_vec()
}

/// The range of the functions, and the scales that go with the centers.
fn range_and_scales(terms: &TermCollectionSpec) -> (f64, Vec<f64>) {
    let SmoothBasisSpec::MeasureJet { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("another smooth");
    };
    let saved = spec.frozen_quadrature.as_ref().expect("the centers of the fit");
    (spec.length_scale, saved.eps_band.clone())
}

/// Each smooth has its energy, and a ridge on what the energy leaves free.
#[test]
fn the_slope_is_recovered() {
    let out = fit("mjs(x1, x2, centers=16, scales=3)", &draw(1500, 0x315A_2026_0612_0001));
    let points = Array2::from_shape_fn((49, 2), |(i, k)| [i / 7, i % 7][k] as f64 / 6.0);
    let fitted = values(&out.slopespec_resolved, &out.fit.blocks[1].beta, &points);
    let truth: Vec<f64> = points.column(0).iter().map(|&x1| slope(x1)).collect();
    let correlation = pearson(&fitted, &truth);
    assert!(correlation > 0.8, "the correlation with the slope is {correlation}");
    assert!(!range_and_scales(&out.marginalspec_resolved).1.is_empty());
    assert_eq!([&out.marginal_design, &out.slope_design].map(|d| d.penalties.len()), [2, 2]);
}

/// Both have one function for each of ten centers. One sample decides nothing, because the ratio
/// of the errors varies by 12 %, so the mean of eight counts, with three of its deviations. With
/// a fixed range the error was 0.12 (#1041).
#[test]
fn the_level_is_as_accurate_as_with_matern_1041() {
    let (mut ratios, mut errors) = (Vec::new(), Vec::new());
    for sample in 0_u64..8 {
        let shift = sample.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let data = draw(1500, 0x1041_2026_0613_0001_u64.wrapping_add(shift));
        let mut rng = TestRng::new(0x1041_2026_0613_0003_u64.wrapping_add(shift));
        let points = Array2::from_shape_simple_fn((600, 2), || rng.unit());
        let truth: Vec<f64> =
            points.rows().into_iter().map(|row| normal_cdf(level(row[0], row[1]))).collect();
        let [own, matern] = ["mjs(x1, x2, centers=10)", "matern(x1, x2, k=10)"].map(|smooth| {
            let out = fit(smooth, &data);
            let fitted = values(&out.marginalspec_resolved, &out.fit.blocks[0].beta, &points);
            let chances = fitted.iter().map(|value| normal_cdf(out.baseline_marginal + value));
            rmse(&chances.collect::<Vec<_>>(), &truth)
        });
        ratios.push((own / matern).ln());
        errors.push(own);
    }
    let mean = |values: &[f64]| values.iter().sum::<f64>() / 8.0;
    let center = mean(&ratios);
    let variance = ratios.iter().map(|ratio| (ratio - center).powi(2)).sum::<f64>() / 7.0;
    assert!(center <= 3.0 * (variance / 8.0).sqrt(), "the logarithms of the ratios are {ratios:?}");
    assert!(mean(&errors) <= 0.065, "the errors are {errors:?}");
}

/// The range is a choice of the model, so it comes from the rows and the response alone. The
/// marginal-slope fit once took the distance of the centers, and the others looked for the best
/// value (#2754).
#[test]
fn the_range_does_not_depend_on_the_family_2754() {
    let columns = draw(800, 0x2754_2026_0811_0007);
    let [x1, x2, y, _] = &columns;
    let formula = "y ~ mjs(x1, x2, centers=10, learn_length_scale=false)";
    let data = dataset(&[("x1", x1), ("x2", x2), ("y", y)]);
    let standard = fit_standard(formula, &data, &FitConfig::default());
    let out = fit("mjs(x1, x2, centers=10)", &columns);
    let expected = range_and_scales(&standard.resolvedspec);
    assert_eq!(range_and_scales(&out.marginalspec_resolved), expected);
    let (range, scales) = range_and_scales(&out.slopespec_resolved);
    assert!(range.is_finite() && scales[0] > 0.0 && range >= scales[0], "{range} of {scales:?}");
}

/// The transformation fit reports when it looks for the range. The response is skewed, because
/// with little noise around a smooth surface the search has no end (#2754).
#[test]
fn the_transformation_fit_looks_for_the_range_2754() {
    let search = capture_logs(LevelFilter::Debug, |line| {
        line.contains("[#2750] screened the representer range")
            && line.contains("transformation-normal")
    });
    let mut rng = TestRng::new(0x2754_2026_0811_00c7);
    let mut columns = [const { Vec::new() }; 3];
    for _ in 0..600 {
        let (x1, x2) = (rng.unit(), rng.unit());
        let w = (0.8 * level(x1, x2) + 0.5 * rng.normal()).exp();
        columns.iter_mut().zip([x1, x2, w]).for_each(|(column, value)| column.push(value));
    }
    let [x1, x2, w] = &columns;
    let formula = "w ~ mjs(x1, x2, centers=10, learn_length_scale=false)";
    let data = dataset(&[("x1", x1), ("x2", x2), ("w", w)]);
    let out = fit_from_formula(formula, &data, &config("transformation-normal"));
    let found = search.lines().len();
    match out {
        Ok(FitResult::TransformationNormal(_)) => assert!(found > 0, "no search for the range"),
        Ok(_) => panic!("another kind of fit"),
        Err(error) => panic!("the fit failed after {found} searches: {error}"),
    }
}

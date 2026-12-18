#![cfg(test)]
//! Gaussian smooths whose REML criterion is hard to search, and what the fit reports of them.
//!
//! The criterion of a smooth can be flat, or have two basins. A search that stops on such a
//! plateau publishes a constant, or degrees of freedom that contradict its own coefficients.

use super::fit_from_formula;
use super::request::{FitConfig, FitResult, StandardFitResult};
use gam_data::EncodedDataset;
use gam_solve::estimate::OuterStationarityCertificate;
use gam_solve::model_types::{
    FaceProbe, FaceSearch, FaceValue, OuterCriterionCertificate, UnifiedFitResult,
};
use gam_terms::smooth::build_term_collection_design;
use gam_test_support::reference::{pearson, rmse};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::f64::consts::TAU;

/// The certified fit of `formula`. A search that stalls is a typed error, so the fit existing at
/// all is the proof of convergence.
fn fit(formula: &str, data: &EncodedDataset, offset: Option<&str>) -> StandardFitResult {
    let config = FitConfig {
        family: Some("gaussian".to_string()),
        offset_column: offset.map(str::to_string),
        ..FitConfig::default()
    };
    match fit_from_formula(formula, data, &config) {
        Ok(FitResult::Standard(result)) => result,
        Ok(_) => panic!("{formula}: expected a standard fit"),
        Err(error) => panic!("{formula}: {error}"),
    }
}

/// The fitted mean, without an offset, at the rows of `data`.
fn mean_at(result: &StandardFitResult, data: &EncodedDataset) -> Vec<f64> {
    let design = build_term_collection_design(data.values.view(), &result.resolvedspec)
        .expect("the fitted terms at other rows");
    design.design.matrixvectormultiply(&result.fit.beta).to_vec()
}

const THREE_SMOOTHS: &str = "y ~ s(x1) + s(x2) + s(x3)";

/// `n` rows of three uniform covariates and `surface` of them with normal noise.
fn draw(
    rng: &mut StdRng,
    n: usize,
    surface: fn([f64; 3]) -> f64,
    noise_sd: f64,
) -> EncodedDataset {
    let unit = Uniform::new(0.0_f64, 1.0).unwrap();
    let noise = Normal::new(0.0, noise_sd).unwrap();
    let rows = (0..n).map(|_| {
        let x = [(); 3].map(|()| unit.sample(rng));
        [x[0], x[1], x[2], surface(x) + noise.sample(rng)]
    });
    EncodedDataset::from_rows(["x1", "x2", "x3", "y"], rows)
}

fn additive([a, b, c]: [f64; 3]) -> f64 {
    (TAU * a).sin() + 0.6 * (TAU * b).cos() + 3.0 * (c - 0.5).powi(2)
}

/// #1788: at a stalled search with every `λ` at its ceiling the trace gave one degree of freedom
/// in all and none per smooth, beside coefficients that bend and predict well. Three smooths of a
/// strong signal (`R² ≈ 0.75`) have an interior optimum, so every seed converges, and its degrees
/// of freedom are the blocks' and the few of the unpenalized columns.
#[test]
fn degrees_of_freedom_agree_with_the_coefficients_1788() {
    for seed in 0..12 {
        let data = draw(&mut StdRng::seed_from_u64(seed), 600, additive, 0.5);
        let result = fit(THREE_SMOOTHS, &data, None);
        let response = data.values.column(3).to_vec();
        let correlation = pearson(&mean_at(&result, &data), &response);
        let active = result.fit.beta.iter().filter(|b| b.abs() > 1e-6).count();
        assert!(correlation > 0.5 && active >= 10, "seed {seed}: {correlation:.3}, {active}");

        let edf = result.fit.edf_total().expect("the fit has degrees of freedom");
        let blocks = result.fit.edf_by_block();
        let unpenalized = edf - blocks.iter().sum::<f64>();
        assert!(
            edf > 3.0 && (0.0..=2.0).contains(&unpenalized) && blocks.iter().any(|&e| e > 0.5),
            "seed {seed}: {edf:.4} degrees of freedom, by block {blocks:?}"
        );
        assert!(seed != 3 || (8.0..30.0).contains(&edf), "seed 3 has about 16, not {edf:.3}");
    }
}

/// `σ̂²` is `RSS/(n − edf)` and not the maximum likelihood `RSS/n`.
fn check_residual_scale(result: &StandardFitResult, data: &EncodedDataset) {
    let mean = mean_at(result, data);
    let rss: f64 = data.values.column(3).iter().zip(&mean).map(|(y, m)| (y - m).powi(2)).sum();
    let edf = result.fit.edf_total().expect("the fit has degrees of freedom");
    let expected = rss / (mean.len() as f64 - edf);
    let scale = result.fit.standard_deviation.powi(2);
    assert!((scale - expected).abs() < 1e-2 * expected, "{scale:.10} against {expected:.10}");
}

/// One-sample Kolmogorov–Smirnov statistic against Uniform(0,1).
fn ks_vs_uniform(mut u: Vec<f64>) -> f64 {
    u.sort_by(f64::total_cmp);
    let n = u.len() as f64;
    u.iter().enumerate().fold(0.0_f64, |d, (i, &ui)| {
        d.max((ui - i as f64 / n).abs()).max(((i as f64 + 1.0) / n - ui).abs())
    })
}

/// #1765: a wrong divisor made `σ̂²` too small, so 95 % observation intervals held less than 75 %
/// of new responses (KS 0.18). The half-width here leaves out the variance of the mean, which is
/// negligible at this size.
#[test]
fn observation_intervals_hold_new_responses_1765() {
    let mut rng = StdRng::seed_from_u64(1765);
    let data = draw(&mut rng, 2000, additive, 0.02);
    let result = fit(THREE_SMOOTHS, &data, None);
    check_residual_scale(&result, &data);

    let new = draw(&mut rng, 1000, additive, 0.02);
    let sigma = result.fit.standard_deviation;
    let standardized: Vec<f64> = new
        .values
        .column(3)
        .iter()
        .zip(mean_at(&result, &new))
        .map(|(y, mean)| (y - mean) / sigma)
        .collect();
    let covered = standardized.iter().filter(|r| r.abs() <= 1.959964).count() as f64 / 1000.0;
    assert!((0.90..=0.99).contains(&covered), "{covered} covered with sigma {sigma}");
    let ks = ks_vs_uniform(
        standardized.into_iter().map(gam_math::probability::normal_cdf).collect(),
    );
    assert!(ks < 0.08, "KS {ks:.4}");
}

/// The scale is the residual one also where the model is wrong: three smooths cannot follow an
/// interaction (the table of #1765).
#[test]
fn the_scale_of_a_misspecified_fit_is_the_residual_one_1765() {
    let interaction = |[a, b, c]: [f64; 3]| (3.0 * a).cos() * (3.0 * b).sin() + c * c;
    let data = draw(&mut StdRng::seed_from_u64(42), 2500, interaction, 0.01);
    check_residual_scale(&fit(THREE_SMOOTHS, &data, None), &data);
}

/// #2299, #2348: `0.6 + 1.2·x` lies in the null space of the bending penalty, so the optimum is
/// `λ = ∞` and the criterion only levels off. The search certifies that instead of running to its
/// iteration cap: by the whole projected gradient, or, where a coordinate's gradient stays above
/// the bound all the way to its rail, by the exponential tail it confirms there.
#[test]
fn a_straight_line_with_an_offset_is_certified_at_infinite_smoothing_2299() {
    let mut rng = StdRng::seed_from_u64(2299);
    let covariate = Uniform::new(-1.5_f64, 1.5).unwrap();
    let noise = Normal::new(0.0, 0.08).unwrap();
    let rows = (0..160).map(|_| {
        let x = covariate.sample(&mut rng);
        let offset = 0.35 * (1.7 * x).sin() - 0.1;
        [x, offset, 0.6 + 1.2 * x + offset + noise.sample(&mut rng)]
    });
    let data = EncodedDataset::from_rows(["x", "offset", "y"], rows);
    let fit = fit("y ~ s(x)", &data, Some("offset")).fit;
    assert!(fit.outer_iterations < 200, "{} iterations", fit.outer_iterations);

    let evidence = fit.convergence_evidence();
    let certificate = evidence.outer_certificate().expect("a searched fit has a certificate");
    let stationarity = &certificate.stationarity;
    assert!(stationarity.projected_norm() <= stationarity.bound(), "{stationarity:?}");
    if let OuterStationarityCertificate::AsymptoteRail { rails, .. } = stationarity {
        assert!(!rails.is_empty());
        let error = certificate.criterion_error.expect("a bound for the next larger basis");
        let gaps = rails.iter().map(|rail| rail.value_gap).sum::<f64>();
        assert!(error.decrease_left >= gaps && error.value_band.is_finite(), "{error:?}");
        for rail in rails {
            assert!(rail.tail_constant.is_finite() && rail.tail_constant > 0.0, "{rail:?}");
            assert!(rail.value_gap < 1.0e-2 && rail.estimand_travel_bound < 1.0e-2, "{rail:?}");
        }
    }
    let edf = fit.edf_total().expect("the fit has degrees of freedom");
    assert!((0.5..8.0).contains(&edf), "a line has few degrees of freedom, not {edf}");
}

fn eight_periods(x: f64) -> f64 {
    (8.0 * TAU * x).sin()
}

fn one_period(x: f64) -> f64 {
    (TAU * x).sin()
}

fn one_and_three_periods(x: f64) -> f64 {
    one_period(x) + 0.4 * one_period(3.0 * x)
}

/// The fit of `formula` to rows of `(x, y)`, and its error against `truth` inside (0, 1).
fn recover(
    formula: &str,
    rows: Vec<[f64; 2]>,
    truth: fn(f64) -> f64,
) -> (UnifiedFitResult, f64) {
    let result = fit(formula, &EncodedDataset::from_rows(["x", "y"], rows), None);
    let grid = (0..201).map(|i| 0.005 + 0.99 * i as f64 / 200.0);
    let at_grid = EncodedDataset::from_rows(["x", "y"], grid.map(|x| [x, truth(x)]));
    let error = rmse(&mean_at(&result, &at_grid), &at_grid.values.column(1).to_vec());
    (result.fit, error)
}

/// `duchon(x, k=20)` of 200 even rows, with what the probe of the least-penalized face saw.
fn probed(truth: fn(f64) -> f64, noise_sd: f64) -> (FaceProbe, f64, f64) {
    let mut rng = StdRng::seed_from_u64(123);
    let noise = Normal::new(0.0, noise_sd).unwrap();
    let rows = (0..200)
        .map(|i| i as f64 / 199.0)
        .map(|x| [x, truth(x) + noise.sample(&mut rng)])
        .collect();
    let (fit, error) = recover("y ~ duchon(x, k=20)", rows, truth);
    let probe = fit.artifacts.lower_face_probe.clone().expect("the first search is probed");
    let FaceValue::Evaluated { criterion } = probe.face else {
        panic!("the face's inner solve refused: {:?}", probe.face);
    };
    (probe, criterion, error)
}

/// #1561: the signal lives in the most penalized directions, so from the least-penalized face the
/// criterion falls to a basin that fits it, rises over a ridge, and falls again to a `λ → ∞`
/// plateau where the smooth is flat. The derived start leads to the plateau, as mgcv's does (there
/// 216.28, in the lower basin −147.7). A face below the certified optimum proves a lower basin, a
/// second search runs from it, and the lower optimum is published. A flat smooth is off by 0.71.
#[test]
fn a_start_on_the_plateau_publishes_the_lower_basin_1561() {
    let (probe, face, error) = probed(eight_periods, 0.05);
    let published = match probe.second_search {
        FaceSearch::Certified { criterion, published: true, .. } => criterion,
        _ => probe.certified_criterion,
    };
    assert!(published <= face, "{published} is above the face {face}: {:?}", probe.second_search);
    assert!(error < 0.35, "truth RMSE {error}");
}

/// A smooth signal has an interior optimum and no lower basin: the face lies above the certified
/// optimum, no second search runs, and the fit is the first search's.
#[test]
fn a_face_above_the_certified_optimum_changes_nothing_1561() {
    let (probe, face, _) = probed(one_period, 0.3);
    assert!(face >= probe.certified_criterion, "{face} below {}", probe.certified_criterion);
    assert_eq!(probe.second_search, FaceSearch::NotRun);
}

/// `n` even rows of `truth` with a low-discrepancy sequence of standard deviation `noise_sd` as
/// noise, so the data do not depend on a random generator.
fn fixed_noise(n: usize, truth: fn(f64) -> f64, noise_sd: f64) -> Vec<[f64; 2]> {
    let golden = 0.5 * (5.0_f64.sqrt() - 1.0);
    (0..n)
        .map(|i| {
            let x = (i as f64 + 0.5) / n as f64;
            let uniform = ((i + 1) as f64 * golden).fract() - 0.5;
            [x, truth(x) + noise_sd * 12.0_f64.sqrt() * uniform]
        })
        .collect()
}

fn certificate(fit: &UnifiedFitResult) -> &OuterCriterionCertificate {
    fit.artifacts.criterion_certificate.as_ref().expect("a certified fit")
}

/// The derived start puts the trend penalty at `ln λ ≈ 1.7`, on a tail whose slope is at
/// the criterion's resolution, and the optimum is near `ln λ = −12.5` and `−15`, with the
/// criterion 28 and 57 lower. A search that takes the tail for a minimum shrinks the trend
/// away: truth RMSE 0.035 and 0.071, against 0.005 and 0.011 at the optimum.
#[test]
fn a_trend_penalty_that_starts_on_its_tail_reaches_the_optimum() {
    let cases: [(&str, usize, fn(f64) -> f64, f64, f64); 2] = [
        ("y ~ duchon(x, k=30)", 300, one_and_three_periods, 0.07, 0.01),
        ("y ~ duchon(x, centers=50)", 500, eight_periods, 0.1, 0.02),
    ];
    for (formula, n, truth, noise_sd, most) in cases {
        let (fit, error) = recover(formula, fixed_noise(n, truth, noise_sd), truth);
        assert!(error < most, "{formula}: truth RMSE {error}, ln lambda {:?}", fit.log_lambdas);
        assert_eq!(certificate(&fit).hessian_psd(), Some(true), "{formula}");
    }
}

/// On a straight line the curvature penalty's optimum is `λ = ∞`. The criterion only
/// levels off there, so the fit is the line, and it is certified.
#[test]
fn a_straight_line_is_certified_with_an_infinite_curvature_penalty() {
    let line = |x: f64| 1.5 * x;
    let (fit, error) = recover("y ~ duchon(x, k=30)", fixed_noise(300, line, 0.1), line);
    let edf = fit.edf_total().expect("effective degrees of freedom");
    assert!(error < 0.002 && (edf - 2.0).abs() < 0.01, "truth RMSE {error}, edf {edf}");
    assert!(certificate(&fit).certifies(), "ln lambda {:?}", fit.log_lambdas);
}

/// One smoothing parameter with one interior optimum: the fit is at that optimum. The number is the
/// zero of the restricted likelihood's slope, found by bisection in 60 digits from this fit's
/// design, penalty and response alone (rank 10, curvature 4.72 there), so it does not depend on
/// where a search stops. At 2.334238, where the search used to stop, the slope is 1.0e-2.
#[test]
fn a_single_interior_optimum_is_not_moved() {
    let formula = "y ~ s(x, bs=cr, k=12, double_penalty=false)";
    let (fit, _) = recover(formula, fixed_noise(300, one_period, 0.1), one_period);
    assert_eq!(fit.log_lambdas.len(), 1);
    assert!((fit.log_lambdas[0] - 2.332_095_6).abs() < 1.0e-4, "ln lambda {}", fit.log_lambdas[0]);
}

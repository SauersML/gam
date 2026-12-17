//! The standard REML path's lower-face probe (#1561).
//!
//! A certified outer optimum is a local minimum of the REML criterion. On
//! `y = sin(16πx) + N(0, 0.05²)`, `n = 200`, `duchon(x, k=20)` the criterion has
//! two basins: the signal lives in the basis's most-penalized directions, so
//! from the least-penalized face the criterion falls to a basin that fits it,
//! rises over a ridge, and falls again to a `λ → ∞` plateau where the smooth is
//! flat. The analytic `initial.sp` start sits on the plateau's side, and a search
//! that certifies the plateau predicts a constant (truth RMSE 0.7063 against the
//! signal's own RMS 0.7071, reference-quality `gam_duchon_1d_matches_mgcv_ds`). mgcv's REML stops on the same plateau; on
//! its scale the criterion there is 216.28 and in the lower basin −147.7.
//!
//! The probe reads the criterion once at the domain's least-penalized face. A
//! value below the certified optimum's proves a lower basin, a second certified
//! search runs from the face, and keep-best publishes the lower optimum. The
//! control is a smooth signal whose optimum is interior, where the face value
//! is above the optimum and nothing runs.
//!
//! The face says nothing about a basin inside the box, and a plateau is not a
//! minimum. The walk along every smoothing parameter that shows no minimum handles both
//! (`rho_optimizer/flat_tail.rs`); the tests at the end hold whole fits to it. So the
//! probe decides only where the first search ends in a true local minimum, which
//! `multistart_tests.rs` covers.
//!
//! The single declaration of this module in `fit_orchestration.rs` is
//! `#[cfg(test)] mod ...;`, so this file is test-only.
#![cfg(test)]

use super::fit_from_formula;
use super::request::{FitConfig, FitResult, StandardFitResult};
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_solve::model_types::{
    FaceProbe, FaceSearch, FaceValue, OuterCriterionCertificate, UnifiedFitResult,
};
use gam_terms::smooth::build_term_collection_design;
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

/// The Gaussian fit of `formula` to `(x, y)`, with the truth RMSE of the fitted
/// smooth on an interior grid and the truth's own RMS there (the error of a flat
/// predictor).
fn fit_smooth(
    formula: &str,
    x: &[f64],
    y: &[f64],
    truth: fn(f64) -> f64,
) -> (UnifiedFitResult, f64, f64) {
    let rows = x
        .iter()
        .zip(y)
        .map(|(t, y)| StringRecord::from(vec![t.to_string(), y.to_string()]))
        .collect();
    let headers = ["x", "y"].into_iter().map(String::from).collect();
    let ds = encode_recordswith_inferred_schema(headers, rows).expect("encode");
    let x_idx = ds.column_map()["x"];
    let cfg = FitConfig {
        family: Some("gaussian".to_string()),
        ..FitConfig::default()
    };
    let StandardFitResult {
        fit, resolvedspec, ..
    } = match fit_from_formula(formula, &ds, &cfg).expect("gam duchon fit") {
        FitResult::Standard(standard) => standard,
        _ => panic!("expected a standard fit for a Gaussian Duchon smooth"),
    };

    let m = 201usize;
    let grid_x: Vec<f64> = (0..m).map(|i| 0.005 + 0.99 * i as f64 / (m as f64 - 1.0)).collect();
    let mut grid = Array2::<f64>::zeros((m, ds.headers.len()));
    for (i, &t) in grid_x.iter().enumerate() {
        grid[[i, x_idx]] = t;
    }
    let design = build_term_collection_design(grid.view(), &resolvedspec).expect("grid design");
    let fitted = design.design.matrixvectormultiply(&fit.beta);
    let squared_error: f64 =
        grid_x.iter().zip(fitted.iter()).map(|(&t, &f)| (f - truth(t)).powi(2)).sum();
    let squared_truth: f64 = grid_x.iter().map(|&t| truth(t).powi(2)).sum();
    eprintln!(
        "[1561-LOWER-FACE] {formula}: probe {:?} reml {:?} log_lambdas {:?} edf {:?}",
        fit.artifacts.lower_face_probe,
        fit.reml_score(),
        fit.log_lambdas.to_vec(),
        fit.edf_total(),
    );
    (
        fit,
        (squared_error / m as f64).sqrt(),
        (squared_truth / m as f64).sqrt(),
    )
}

/// `duchon(x, k=20)` on `n = 200` evenly spaced `x` with `N(0, noise_sd²)`
/// noise, and the probe record it published.
fn fit_duchon(truth: fn(f64) -> f64, noise_sd: f64) -> (FaceProbe, f64, f64) {
    let n = 200usize;
    let mut rng = StdRng::seed_from_u64(123);
    let noise = Normal::new(0.0, noise_sd).expect("normal");
    let x: Vec<f64> = (0..n).map(|i| i as f64 / (n as f64 - 1.0)).collect();
    let y: Vec<f64> = x.iter().map(|&t| truth(t) + noise.sample(&mut rng)).collect();
    let (fit, rmse, flat) = fit_smooth("y ~ duchon(x, k=20)", &x, &y, truth);
    let probe = fit
        .artifacts
        .lower_face_probe
        .clone()
        .expect("the standard REML path's first search is probed at the lower face");
    (probe, rmse, flat)
}

fn eight_periods(x: f64) -> f64 {
    (16.0 * std::f64::consts::PI * x).sin()
}

fn one_period(x: f64) -> f64 {
    (2.0 * std::f64::consts::PI * x).sin()
}

fn one_and_three_periods(x: f64) -> f64 {
    one_period(x) + 0.4 * one_period(3.0 * x)
}

/// The derived start leads to the `λ → ∞` plateau. Whichever search finds the lower basin,
/// the fit published is the one there: no higher than the face, and a smooth that recovers
/// the signal rather than a constant.
#[test]
fn a_start_on_the_plateau_publishes_the_lower_basin_1561() {
    let (probe, rmse, flat) = fit_duchon(eight_periods, 0.05);
    let FaceValue::Evaluated { criterion: face } = probe.face else {
        panic!("the face's inner solve refused: {:?}", probe.face);
    };
    let published = match probe.second_search {
        FaceSearch::Certified { criterion, published: true, .. } => criterion,
        _ => probe.certified_criterion,
    };
    assert!(
        published <= face,
        "the published optimum {published} is above the face {face}: {:?}",
        probe.second_search
    );
    assert!(
        rmse < 0.5 * flat,
        "the published smooth must recover the signal, not the plateau's constant: truth RMSE \
         {rmse} against the flat predictor's {flat}"
    );
}

/// A smooth signal has an interior optimum and no lower basin: the face is
/// above the certified optimum, no second search runs, and the fit is the first
/// search's.
#[test]
fn a_face_above_the_certified_optimum_changes_nothing_1561() {
    let (probe, _, _) = fit_duchon(one_period, 0.3);
    let FaceValue::Evaluated { criterion: face } = probe.face else {
        panic!("the face's inner solve refused: {:?}", probe.face);
    };
    assert!(
        face >= probe.certified_criterion,
        "the control's face {face} must not be below its certified optimum {}",
        probe.certified_criterion
    );
    assert_eq!(probe.second_search, FaceSearch::NotRun);
}

/// In a yes/no fit of a smooth curve the expansion at the optimum already puts the face above
/// it. The inner solve there, which separates rows, is not run (#4595).
#[test]
fn a_binomial_face_far_above_the_optimum_is_not_solved_for_4595() {
    let n = 1000;
    let mut rng = StdRng::seed_from_u64(4595);
    let noise = Normal::new(0.0, 1.0).expect("normal");
    let rows = (0..n)
        .map(|i| {
            let x = (i as f64 + 0.5) / n as f64;
            let yes = 1.5 * one_period(x) + noise.sample(&mut rng) > 0.0;
            StringRecord::from(vec![x.to_string(), u8::from(yes).to_string()])
        })
        .collect();
    let headers = ["x", "y"].into_iter().map(String::from).collect();
    let ds = encode_recordswith_inferred_schema(headers, rows).expect("encode");
    let cfg = FitConfig {
        family: Some("binomial".to_string()),
        ..FitConfig::default()
    };
    let FitResult::Standard(standard) = fit_from_formula("y ~ s(x, k=40)", &ds, &cfg).expect("fit")
    else {
        panic!("a yes/no smooth is a standard fit");
    };
    let probe = standard.fit.artifacts.lower_face_probe.expect("the first search looks at the face");
    assert_eq!(probe.second_search, FaceSearch::NotRun);
    let FaceValue::Modelled { rise } = probe.face else {
        panic!("the face was solved for: {:?}", probe.face);
    };
    assert!(rise > 0.0 && rise.is_finite(), "{rise}");
}

/// `n` evenly spaced `x` and `truth` with a fixed low-discrepancy sequence of standard
/// deviation `noise_sd` as noise, so the data do not depend on a random generator.
fn fixed_noise(n: usize, truth: fn(f64) -> f64, noise_sd: f64) -> (Vec<f64>, Vec<f64>) {
    let golden = 0.5 * (5.0_f64.sqrt() - 1.0);
    let x: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let uniform = ((i + 1) as f64 * golden).fract() - 0.5;
            truth(t) + noise_sd * 12.0_f64.sqrt() * uniform
        })
        .collect();
    (x, y)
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
    for (formula, n, truth, noise_sd, error) in cases {
        let (x, y) = fixed_noise(n, truth, noise_sd);
        let (fit, rmse, _) = fit_smooth(formula, &x, &y, truth);
        assert!(rmse < error, "{formula}: truth RMSE {rmse}, ln lambda {:?}", fit.log_lambdas);
        assert_eq!(certificate(&fit).hessian_psd(), Some(true), "{formula}");
    }
}

/// On a straight line the curvature penalty's optimum is `λ = ∞`. The criterion only
/// levels off there, so the fit is the line, and it is certified.
#[test]
fn a_straight_line_is_certified_with_an_infinite_curvature_penalty() {
    let (x, y) = fixed_noise(300, |x| 1.5 * x, 0.1);
    let (fit, rmse, _) = fit_smooth("y ~ duchon(x, k=30)", &x, &y, |x| 1.5 * x);
    let edf = fit.edf_total().expect("effective degrees of freedom");
    assert!(rmse < 0.002 && (edf - 2.0).abs() < 0.01, "truth RMSE {rmse}, edf {edf}");
    assert!(certificate(&fit).certifies(), "ln lambda {:?}", fit.log_lambdas);
}

/// One smoothing parameter with one interior optimum: the fit is at that optimum. The number is the
/// zero of the restricted likelihood's slope, found by bisection in 60 digits from this fit's
/// design, penalty and response alone (rank 10, curvature 4.72 there), so it does not depend on
/// where a search stops. At 2.334238, where the search used to stop, the slope is 1.0e-2.
#[test]
fn a_single_interior_optimum_is_not_moved() {
    let (x, y) = fixed_noise(300, one_period, 0.1);
    let (fit, _, _) = fit_smooth("y ~ s(x, bs=cr, k=12, double_penalty=false)", &x, &y, one_period);
    assert_eq!(fit.log_lambdas.len(), 1);
    assert!((fit.log_lambdas[0] - 2.332_095_6).abs() < 1.0e-4, "ln lambda {}", fit.log_lambdas[0]);
}

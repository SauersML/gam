//! Every kind of fit that chooses smoothing parameters publishes the covariance corrected
//! for their error, which intervals use by default.

use crate::common::covariance::{assert_averaged, assert_corrected, assert_covariance};
use crate::common::{config, dataset, design_at, fit_standard, grid, numbers, table};
use gam::data::EncodedDataset;
use gam::estimate::{FitOptions, UnifiedFitResult, fit_gamwith_heuristic_log_lambdas};
use gam::model_types::SmoothingCorrectionMethod;
use gam::smooth::BlockwisePenalty;
use gam::test_support::rng::{Distributions, TestRng};
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam::{FitConfig, FitResult, fit_from_formula};
use ndarray::{Array1, Array2, array};
use std::f64::consts::{PI, TAU};

/// The bounded coefficient is fitted in a latent coordinate, and the correction once stayed
/// there.
#[test]
fn bounded_fit_publishes_smoothing_corrected_covariance_2903() {
    let mut rng = TestRng::new(2903);
    let z = grid(400);
    let x: Vec<f64> = z.iter().map(|_| rng.unit()).collect();
    let rate = |x: f64, z: f64| (0.2 + 0.6 * x + 0.8 * (TAU * z).sin()).exp();
    let y: Vec<f64> = x.iter().zip(&z).map(|(&x, &z)| rng.poisson(rate(x, z)) as f64).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    let formula = "y ~ bounded(x, min=0, max=1) + s(z)";
    let fit = fit_standard(formula, &data, &config("poisson")).fit;
    assert_corrected(&fit, 0);
    let [conditional, corrected, correction] =
        [fit.beta_covariance(), fit.beta_covariance_corrected(), fit.smoothing_correction()]
            .map(|matrix| matrix.expect("checked above"));
    for (i, added) in correction.diag().iter().enumerate() {
        let (before, after) = (conditional[[i, i]], corrected[[i, i]]);
        assert!((after - before - added).abs() <= 1e-12 * after, "{before} + {added} = {after}");
    }
}

/// Ten smooths with 20 penalties, a third of them on functions that are not there. One such
/// penalty at its bound once took the correction away from all others.
#[test]
fn ten_smooths_have_a_correction_for_all_their_penalties() {
    let truth = |term: usize, x: f64| match term % 4 {
        0 => (2.5 * x + 0.2 * term as f64).sin(),
        1 => 0.6 * x,
        2 => 0.8 * (-4.0 * (x - 0.1 * (term % 3) as f64).powi(2)).exp() - 0.35,
        _ => 0.0,
    };
    let names: Vec<String> = (0..10).map(|term| format!("x{term}")).collect();
    let smooths: Vec<String> = names.iter().map(|name| format!("s({name}, k=10)")).collect();
    for seed in 0..4 {
        let mut rng = TestRng::new(seed);
        let x: Vec<Vec<f64>> =
            names.iter().map(|_| (0..300).map(|_| 2.0 * rng.unit() - 1.0).collect()).collect();
        let mean = |row: usize| (0..10).map(|term| truth(term, x[term][row])).sum::<f64>();
        let y: Vec<f64> = (0..300).map(|row| mean(row) + 0.6 * rng.normal()).collect();
        let mut columns: Vec<(&str, &[f64])> =
            names.iter().zip(&x).map(|(name, x)| (name.as_str(), x.as_slice())).collect();
        columns.push(("y", &y));
        let formula = format!("y ~ {}", smooths.join(" + "));
        let fit = fit_standard(&formula, &dataset(&columns), &config("gaussian")).fit;
        assert_eq!(fit.lambdas.len(), 20);
        assert_corrected(&fit, 0);
    }
}

/// From 256 coefficients on the criterion factors a sparse Hessian. The correction once got an
/// empty matrix in its place, and the process ended (#819).
#[test]
fn group_intercepts_have_a_corrected_covariance_below_and_above_the_sparse_threshold_819() {
    for (groups, size) in [(254, 8), (300, 20)] {
        let mut rng = TestRng::new(819);
        let means: Vec<f64> = (0..groups).map(|_| 5.0 + 2.0 * rng.normal()).collect();
        let y: Vec<f64> = (0..groups * size).map(|i| means[i % groups] + rng.normal()).collect();
        let site = (0..groups * size).map(|i| format!("g{}", i % groups)).collect();
        let data = table(&[("site", site), ("y", numbers(&y))]);
        let fit = fit_standard("y ~ group(site)", &data, &config("gaussian")).fit;
        assert_eq!(fit.beta.len(), groups + 1);
        assert_corrected(&fit, 0);
        let error = |g: usize| fit.beta[0] + fit.beta[g + 1] - means[g];
        let rmse = ((0..groups).map(|g| error(g).powi(2)).sum::<f64>() / groups as f64).sqrt();
        let noise = 1.0 / (size as f64).sqrt();
        assert!(rmse < 1.2 * noise, "{groups} groups: the means are off by {rmse}, not {noise}");
    }
}

/// All groups have the same mean, so their precision grows without a limit. No interval could be
/// had from such a fit. What the unknown precision adds to the error of a group stays below that
/// of the group's own mean, which has 50 of the 300 rows. The estimated effects are zero at every
/// precision, so the first-order correction, which follows their change, is zero here.
#[test]
fn groups_without_an_effect_have_a_corrected_covariance() {
    let mut rng = TestRng::new(6);
    let mut y: Vec<f64> = (0..300).map(|_| rng.normal()).collect();
    for group in 0..6 {
        let mean = y.iter().skip(group).step_by(6).sum::<f64>() / 50.0;
        y.iter_mut().skip(group).step_by(6).for_each(|y| *y -= mean);
    }
    let group = (0..300).map(|i| format!("g{}", i % 6)).collect();
    let data = table(&[("g", group), ("y", numbers(&y))]);
    let fit = fit_standard("y ~ group(g)", &data, &config("gaussian")).fit;
    assert_averaged(&fit, 0);
    let size = |correction: Option<&Array2<f64>>| {
        correction.expect("a correction").iter().fold(0.0_f64, |most, v| most.max(v.abs()))
    };
    let first_order = size(fit.smoothing_correction_first_order());
    let average = size(fit.smoothing_correction());
    assert!(first_order < 1e-12 && average > 1e-6, "{first_order:e} and {average:e}");
    let [conditional, corrected] = [fit.beta_covariance(), fit.beta_covariance_corrected()]
        .map(|matrix| matrix.expect("checked above"));
    for i in 1..7 {
        let error = |v: &Array2<f64>| (v[[0, 0]] + 2.0 * v[[0, i]] + v[[i, i]]).sqrt();
        let ratio = error(corrected) / error(conditional);
        eprintln!("group {i}: {} times {ratio}", error(conditional));
        assert!((1.0 - 1e-9..6.0_f64.sqrt()).contains(&ratio), "group {i}: {ratio} times");
    }
}

/// Some of the penalties on the slope along each axis go to their end. Along such a direction the
/// correction once made the standard errors eleven times the spread of the fit (#2728). The rows
/// stay the same here and only the noise is new, so the spread is what the errors have to tell.
/// They also hold the bias of smoothing, which makes them larger.
#[test]
fn the_errors_of_a_surface_of_four_covariates_are_near_its_spread_2728() {
    const FITS: usize = 16;
    let mut rng = TestRng::new(2728);
    let mut sample =
        |n: usize| [(); 4].map(|()| (0..n).map(|_| rng.normal()).collect::<Vec<f64>>());
    let ([a, b, c, d], new) = (sample(4_000), sample(400));
    let truth = |i: usize| {
        let away = (a[i] - 0.3).powi(2) + (b[i] + 0.2).powi(2) + (c[i] - 0.1).powi(2) + d[i] * d[i];
        let line = 0.55 * a[i] - 0.4 * b[i] + 0.3 * c[i] + 0.2 * d[i];
        line + (-away / 1.28).exp() + 0.4 * (PI * a[i]).sin()
    };
    let at: Vec<(usize, &[f64])> = new.iter().map(Vec::as_slice).enumerate().collect();
    let formula = "y ~ duchon(a, b, c, d, power=1, centers=80, scale_dims=true)";
    let mut variance: f64 = 0.0;
    let mut surfaces = Vec::new();
    for draw in 0..FITS {
        let y: Vec<f64> = (0..a.len()).map(|i| truth(i) + 0.3 * rng.normal()).collect();
        let data = dataset(&[("a", &a), ("b", &b), ("c", &c), ("d", &d), ("y", &y)]);
        let fit = fit_standard(formula, &data, &config("gaussian"));
        let design = design_at(&fit, 5, &at).to_dense();
        if draw == 0 {
            assert_averaged(&fit.fit, 0);
            let covariance = fit.fit.beta_covariance_corrected().expect("checked above");
            variance = design.outer_iter().map(|row| row.dot(&covariance.dot(&row))).sum();
        }
        surfaces.push(design.dot(&fit.fit.beta));
    }
    let spread = |i: usize| {
        let mean = surfaces.iter().map(|surface| surface[i]).sum::<f64>() / FITS as f64;
        let squares = surfaces.iter().map(|surface| (surface[i] - mean).powi(2));
        squares.sum::<f64>() / (FITS - 1) as f64
    };
    let ratio = (variance / (0..new[0].len()).map(spread).sum::<f64>()).sqrt();
    eprintln!("the standard errors are {ratio:.3} times the spread");
    assert!((0.9..3.0).contains(&ratio), "the standard errors are {ratio} times the spread");
}

/// The response is exact, so the smoothing parameter goes to its bound. A parameter that is not
/// free has no error to pass on (#2490).
#[test]
fn an_exact_response_has_a_covariance_2490() {
    let x = Array2::from_shape_fn((160, 3), |(i, j)| {
        let at = 6.0 * (i as f64 + 0.5) / 160.0 - 3.0;
        [1.0, at, (1.7 * at).sin()][j]
    });
    let y = x.dot(&array![0.8, -1.1, 0.55]);
    let penalty = BlockwisePenalty::new(0..3, Array2::from_diag(&array![0.0, 0.0, 1.0]));
    let options = FitOptions {
        max_iter: 80,
        tol: 1e-8,
        nullspace_dims: vec![2],
        ..FitOptions::default()
    };
    let identity = InverseLink::Standard(StandardLink::Identity);
    let fit = fit_gamwith_heuristic_log_lambdas(
        x.view(),
        y.view(),
        Array1::ones(160).view(),
        Array1::zeros(160).view(),
        &[penalty],
        None,
        LikelihoodSpec::new(ResponseFamily::Gaussian, identity),
        &options,
    )
    .expect("a fit");
    let dispersion = fit.dispersion_phi().expect("a dispersion");
    assert!(dispersion.is_finite() && dispersion > 0.0, "the dispersion is {dispersion}");
    assert_covariance(&fit);
    let correction = fit.smoothing_correction_first_order().expect("the correction");
    let certificate = fit.convergence_evidence().outer_certificate();
    let at_bound = certificate.is_some_and(|found| found.lambdas_railed.contains(&0));
    let is_zero = correction.iter().all(|&v| v == 0.0);
    assert_eq!(is_zero, at_bound, "{correction} at {:?}", fit.log_lambdas);
}

fn survival(formula: &str, data: &EncodedDataset, config: &FitConfig) -> UnifiedFitResult {
    match fit_from_formula(formula, data, config) {
        Ok(FitResult::SurvivalTransformation(fit)) => fit.fit,
        Ok(_) => panic!("`{formula}` is not a survival transformation fit"),
        Err(error) => panic!("`{formula}`: {error:?}"),
    }
}

/// The hazard of one cause rises with x and that of the other falls.
#[test]
fn competing_risks_fit_carries_smoothing_corrected_covariance_2346() {
    let mut rng = TestRng::new(2347);
    let [mut time, mut event, mut x] = [(); 3].map(|()| Vec::new());
    for _ in 0..600 {
        let at = rng.unit();
        let mut wait = |slope: f64| rng.exponential() / (0.18 * (slope * (at - 0.5)).exp());
        let (first, second) = (wait(0.9), wait(-0.9));
        let end = first.min(second);
        time.push(end.min(6.0));
        event.push(if end > 6.0 { 0.0 } else if first <= second { 1.0 } else { 2.0 });
        x.push(at);
    }
    let data = dataset(&[("time", &time), ("event", &event), ("x", &x)]);
    let config = FitConfig {
        survival_likelihood: Some("weibull".to_string()),
        ..FitConfig::default()
    };
    assert_corrected(&survival("Surv(time, event) ~ s(x, bs='tps')", &data, &config), 0);
}

/// A Gompertz hazard. A Weibull one is straight in log time and leaves nothing to smooth. Draws of
/// this fit meet the bound of a hazard at zero. An average over the strength of the time curve would
/// not know that bound, so this one keeps its first-order correction. That of the slope is averaged.
#[test]
fn survival_transformation_fit_publishes_smoothing_corrected_covariance_2912() {
    let mut rng = TestRng::new(2912);
    let [mut time, mut event, mut x] = [(); 3].map(|()| Vec::new());
    for _ in 0..600 {
        let at = rng.normal();
        let death = (1.0 + 0.9 * rng.exponential() / (0.05 * (0.7 * at).exp())).ln() / 0.9;
        let censored = (6.0 * rng.exponential()).min(12.0);
        time.push(death.min(censored));
        event.push(f64::from(death <= censored));
        x.push(at);
    }
    let data = dataset(&[("t", &time), ("event", &event), ("x", &x)]);
    let config = FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        time_basis: "ispline".to_string(),
        time_degree: 3,
        time_num_internal_knots: 6,
        ..FitConfig::default()
    };
    let fit = survival("Surv(t, event) ~ x + survmodel(spec=net)", &data, &config);
    assert!(fit.outer_iterations > 0, "no smoothing parameter was chosen");
    let method = fit.smoothing_correction_method();
    let averaged =
        SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 2, first_order: 1, unbounded: 0 };
    assert_eq!(method, Some(averaged), "{:?}", fit.smoothing_correction_absence());
    assert!(fit.beta_covariance_corrected().is_some(), "no corrected covariance");
    assert_covariance(&fit);
    let correction = fit.smoothing_correction().expect("the correction");
    assert!(correction.diag().iter().any(|&added| added > 0.0), "the correction is zero");
}

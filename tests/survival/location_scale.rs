//! Survival fits of `log T = location(x) + scale(x) noise`.

use crate::common::dataset;
use gam::data::EncodedDataset;
use gam::estimate::BlockRole;
use gam::solver::estimate::UnifiedFitResult;
use gam::test_support::rng::TestRng;
use gam::{FitConfig, FitResult, fit_from_formula};
use std::f64::consts::PI;

#[track_caller]
fn fit(formula: &str, data: &EncodedDataset, config: FitConfig) -> UnifiedFitResult {
    let likelihood = Some("location-scale".to_string());
    match fit_from_formula(formula, data, &FitConfig { survival_likelihood: likelihood, ..config })
    {
        Ok(FitResult::SurvivalLocationScale(fit)) => fit.fit.fit,
        Ok(_) => panic!("`{formula}`: another kind of fit"),
        Err(error) => panic!("`{formula}`: {error}"),
    }
}

/// Noise of this law. Two inner knots leave no free curve of the time, only `log T` itself.
fn plain_time(law: &str) -> FitConfig {
    FitConfig {
        survival_distribution: law.to_string(),
        time_num_internal_knots: 2,
        ..FitConfig::default()
    }
}

/// The curve of the time was kept as a block that could not move, and it held all other blocks
/// at zero (#1110).
#[test]
fn loglogistic_aft_recovers_location_slope_not_pinned_to_zero() {
    let mut rng = TestRng::new(0x5EED_1110_C0DE_A17F);
    let mut logistic = || {
        let u = rng.unit();
        0.55 * (u / (1.0 - u)).ln()
    };
    let x: Vec<f64> = (0..320).map(|i| 30.0 + 53.0 * f64::from(i) / 319.0).collect();
    let [mut time, mut event] = [(); 2].map(|()| Vec::new());
    for x in &x {
        let death = (2.4 - 0.025 * (x - 56.5) + logistic()).exp();
        let end = (3.3 + logistic()).exp();
        time.push(death.min(end));
        event.push(f64::from(death <= end));
    }
    let data = dataset(&[("time", &time), ("event", &event), ("x", &x)]);
    let config = FitConfig { noise_formula: Some("1".to_string()), ..plain_time("logistic") };
    let fit = fit("Surv(time, event) ~ x", &data, config);
    assert!(fit.beta_time().iter().all(|b| *b == 0.0), "{}", fit.beta_time());
    let [_, slope] = fit.beta_threshold().to_vec()[..] else { panic!("{}", fit.beta_threshold()) };
    assert!((slope + 0.025).abs() < 0.01, "the slope is {slope}, not -0.025");
    let [log_scale] = fit.beta_log_sigma().to_vec()[..] else { panic!("{}", fit.beta_log_sigma()) };
    let scale = log_scale.exp();
    assert!(scale > 0.3 && scale < 0.9, "the scale is {scale}, not 0.55");
}

/// With a constant scale one part of the derivative of the Hessian is zero. It was summed over
/// all rows again and again, and the fit did not end (#1389).
#[test]
fn survival_location_scale_constant_scale_fit_terminates_1389() {
    let mut rng = TestRng::new(1389);
    let [mut time, mut event, mut x, mut z] = [(); 4].map(|()| Vec::new());
    for _ in 0..300 {
        let [at, place] = [(); 2].map(|()| 2.0 * rng.unit() - 1.0);
        let death = (-0.5 + 0.8 * at + (PI * place).sin() + 0.7 * rng.normal()).exp();
        let end = -0.9 * rng.unit().ln();
        time.push(death.min(end).max(1e-6));
        event.push(f64::from(death <= end));
        x.push(at);
        z.push(place);
    }
    let data = dataset(&[("time", &time), ("event", &event), ("x", &x), ("z", &z)]);
    let formula = "Surv(time, event) ~ x + s(z, bs=tps, k=5)";
    let fit = fit(formula, &data, plain_time("gaussian"));
    // The standard errors are about 0.09 and 0.05.
    let slope = fit.beta_threshold()[1];
    assert!((slope - 0.8).abs() < 0.35, "the slope is {slope}, not 0.8");
    let scale = fit.beta_log_sigma()[0].exp();
    assert!((scale - 0.7).abs() < 0.2, "the scale is {scale}, not 0.7");
}

/// 84 rows, on which the parts of the time and the location were once not told apart.
#[test]
fn a_small_fit_needs_no_column_of_entry_times_156() {
    let exit = [
        4.586, 9.777, 2.415, 4.232, 6.961, 4.661, 2.418, 3.780, 6.800, 8.354, 7.595, 3.442,
        11.360, 3.894, 11.371, 3.915, 9.432, 4.935, 1.930, 4.911, 4.417, 6.641, 3.693,
        2.264, 7.858, 6.522, 5.836, 1.430, 4.544, 3.287, 5.184, 5.795, 9.912, 9.260, 3.426,
        1.454, 6.579, 1.536, 6.355, 6.149, 2.401, 10.135, 10.333, 11.774, 5.472, 11.840,
        5.859, 9.155, 7.041, 9.129, 2.257, 11.918, 7.496, 9.229, 5.776, 2.478, 1.555,
        6.072, 8.475, 10.038, 4.058, 4.680, 3.199, 9.940, 6.143, 4.929, 3.687, 12.228,
        7.460, 6.848, 3.461, 11.638, 9.773, 3.901, 5.900, 3.525, 8.204, 4.693, 8.072,
        2.176, 4.373, 9.135, 5.531, 1.360,
    ];
    let x = [
        -1.513, 0.190, 0.847, -0.757, -1.625, -0.281, 0.297, 0.957, -1.505, -1.586, 0.540,
        0.293, 1.420, 0.834, -0.319, -0.503, 2.523, -0.518, -1.046, -1.422, -0.110, -0.057,
        -0.578, -0.277, 0.079, 0.525, 0.955, 0.012, -2.115, 0.535, -1.721, -0.394, -1.779,
        -0.209, -1.039, 0.016, 3.299, -0.263, 0.685, -1.619, -0.518, 0.493, -0.310, 0.183,
        -0.101, -1.281, 0.388, -1.075, 1.780, -0.749, 0.519, -0.209, 0.802, -0.852, 0.851,
        -0.343, 1.133, 0.453, -0.061, -1.041, 0.605, 0.287, 1.535, -0.612, 0.379, 0.329,
        0.090, 0.010, -0.018, -0.848, -1.290, -0.633, 0.417, 1.396, 0.828, 0.909, 0.616,
        0.532, -0.016, 0.609, 1.675, -0.560, -0.949, 1.874,
    ];
    let event =
        "101100111011011100111011100101010011111111011010111000111001111011100010111111010011";
    let event: Vec<f64> = event.bytes().map(|digit| f64::from(digit - b'0')).collect();
    let columns = |entry: f64| {
        dataset(&[("entry", &[entry; 84]), ("exit", &exit), ("event", &event), ("x", &x)])
    };
    let beta = |response: &str, entry| {
        let config = FitConfig { noise_formula: Some("1".to_string()), ..FitConfig::default() };
        fit(&format!("Surv({response}, event) ~ x"), &columns(entry), config).beta
    };
    let late = beta("entry, exit", 1.0);
    assert!(late.iter().all(|b| b.is_finite()), "{late}");
    assert_eq!(beta("exit", 0.0), beta("entry, exit", 0.0));
}

/// The degrees of freedom were the numbers of coefficients, whatever the penalties took away
/// (#2106). Here nothing depends on `x`.
#[test]
fn survival_location_scale_penalized_edf_below_ncoef_2106() {
    let mut rng = TestRng::new(2106);
    let [mut time, mut event, mut x] = [(); 3].map(|()| Vec::new());
    for _ in 0..240 {
        x.push(4.0 * rng.unit() - 2.0);
        let (death, end) = (rng.normal().exp(), (1.5 + 3.0 * rng.unit()).exp());
        time.push(death.min(end));
        event.push(f64::from(death <= end));
    }
    let data = dataset(&[("time", &time), ("event", &event), ("x", &x)]);
    let config = FitConfig {
        survival_distribution: "gaussian".to_string(),
        noise_formula: Some("s(x, k=8)".to_string()),
        ..FitConfig::default()
    };
    let fit = fit("Surv(time, event) ~ s(x, k=8)", &data, config);
    let total: f64 = fit.blocks.iter().map(|block| block.edf).sum();
    // A coefficient that identification removes is not free. The Hessian has a row for each other.
    let solved = fit.geometry.as_ref().expect("the fit's geometry").penalized_hessian.dim().0;
    assert!(total > 0.0 && total < solved as f64 - 1.0, "{total} of {solved}");
    for role in [BlockRole::Threshold, BlockRole::Scale] {
        let block = fit.block_by_role(role).expect("a block");
        let columns = block.beta.len() as f64;
        assert!(!block.lambdas.is_empty(), "{role:?} has no penalty");
        // A trace over this many cells is exact to this many roundings.
        let rounding = columns * columns * f64::EPSILON;
        assert!(block.edf > 0.0 && columns - block.edf > rounding, "{role:?}: {}", block.edf);
    }
}

//! Small survival tables that once had no fit, or one that depended on the fit before it.

use crate::common::{cli_fit, dataset, grid, write_csv};
use gam::data::EncodedDataset;
use gam::test_support::rng::TestRng;
use gam::{FailureCategory, FitConfig, FitResult, fit_from_formula};

fn settings(likelihood: &str) -> FitConfig {
    FitConfig { survival_likelihood: Some(likelihood.to_string()), ..FitConfig::default() }
}

/// The coefficients of all blocks.
fn fit(formula: &str, data: &EncodedDataset, settings: &FitConfig) -> Vec<f64> {
    let blocks = match fit_from_formula(formula, data, settings) {
        Ok(FitResult::SurvivalLocationScale(fit)) => fit.fit.fit.blocks,
        Ok(FitResult::SurvivalTransformation(fit)) => fit.fit.blocks,
        Ok(_) => panic!("{formula}: another kind of fit"),
        Err(error) => panic!("{formula}, {:?}: {error:?}", settings.survival_likelihood),
    };
    blocks.iter().flat_map(|block| block.beta.to_vec()).collect()
}

/// Numbers between 0 and 1 from a linear congruence.
fn uniform(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1_u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12)
    }
}

/// Without a formula for the scale, the columns of s(x) also went into the block of the scale.
/// They were then removed there, but its gradient kept their number (#512).
#[test]
fn a_smooth_survival_fit_needs_no_formula_for_the_scale_512() {
    let x: Vec<f64> = grid(600).iter().map(|t| 2.0 * t - 1.0).collect();
    let draw = |i: usize| {
        let hashed = ((i as u64).wrapping_mul(1_103_515_245).wrapping_add(12345) >> 7) % 9999;
        -((hashed + 1) as f64 / 1e4).ln() * (0.5 + 0.6 * x[i]).exp()
    };
    let exit: Vec<f64> =
        (0..600).map(|i| if i % 7 == 0 { 0.5 * draw(i) } else { draw(i) }).collect();
    let event: Vec<f64> = (0..600).map(|i| f64::from(i % 7 != 0)).collect();
    let entry = [0.0; 600];
    let data = dataset(&[("entry", &entry), ("exit", &exit), ("event", &event), ("x", &x)]);
    for likelihood in ["transformation", "weibull", "location-scale"] {
        let beta = fit("Surv(entry, exit, event) ~ s(x, k=10)", &data, &settings(likelihood));
        assert!(beta.iter().all(|b| b.is_finite()), "{likelihood}: {beta:?}");
        assert!(beta.iter().any(|b| b.abs() > 1e-10), "{likelihood}: {beta:?}");
    }
}

#[test]
fn a_survival_fit_does_not_depend_on_the_fit_before_it() {
    fn rows(start: f64, first: f64, event: fn(usize) -> bool) -> EncodedDataset {
        let exit: Vec<f64> = (0..12).map(|i| start + i as f64).collect();
        let event: Vec<f64> = (0..12).map(|i| f64::from(event(i))).collect();
        let x: Vec<f64> = (0..12).map(|i| first + 0.3 * i as f64).collect();
        dataset(&[("entry", &[1.0; 12]), ("exit", &exit), ("event", &event), ("x", &x)])
    }
    let (data, other) = (rows(2.0, -1.0, |i| i % 2 == 0), rows(2.5, -0.8, |i| i % 4 == 2));
    let constant = FitConfig { noise_formula: Some("1".to_string()), ..settings("location-scale") };
    let [first, _, again] =
        [&data, &other, &data].map(|data| fit("Surv(entry, exit, event) ~ x", data, &constant));
    assert_eq!(first, again);
}

/// The search for the smoothing of the baseline tried a penalty at which the coefficients did not
/// settle, and took that for the end of the fit. That was so in two of five samples (#1123).
#[test]
fn a_trial_of_the_search_does_not_end_the_fit_1123() {
    let mut rng = TestRng::new(0);
    let shape = 0.4_f64.exp();
    let mut columns = [(); 4].map(|()| Vec::new());
    for _ in 0..300 {
        let x = rng.normal();
        let death = (-0.8 * x / shape).exp() * (-rng.unit().ln()).powf(1.0 / shape);
        let end = -1.4 * rng.unit().ln();
        let row = [0.0, death.min(end).max(1e-6), f64::from(death <= end), x];
        columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
    }
    let [entry, exit, event, x] = &columns;
    let data = dataset(&[("entry", entry), ("exit", exit), ("event", event), ("x", x)]);
    let beta = fit("Surv(entry, exit, event) ~ x", &data, &settings("transformation"));
    // With 200 events the slope has an error of about 0.08.
    let slope = beta[beta.len() - 1];
    assert!((slope - 0.8).abs() < 0.32, "the slope is {slope}, not 0.8");
}

/// One penalty of the baseline is at the end of its range, where the search took a gradient ten
/// times too large for a flat criterion and stopped (#2373).
#[test]
fn two_smooths_beside_a_smooth_baseline_are_fitted_2373() {
    let mut unit = uniform(0x2373_A5EED_C0FFEE);
    let mut columns = [(); 4].map(|()| Vec::new());
    for _ in 0..800 {
        let [a, b] = [(); 2].map(|()| 4.0 * unit() - 2.0);
        let death = ((0.5 * b - 0.7 * a) / 1.6).exp() * (-unit().ln()).powf(1.0 / 1.6);
        let end = -3.0 * unit().ln();
        let row = [death.min(end), f64::from(death <= end), a, b];
        columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
    }
    let [time, event, a, b] = &columns;
    let data = dataset(&[("time", time), ("event", event), ("a", a), ("b", b)]);
    let two_knots = FitConfig {
        time_basis: "ispline".to_string(),
        time_degree: 3,
        time_num_internal_knots: 2,
        ..settings("transformation")
    };
    fit("Surv(time, event) ~ s(a) + s(b)", &data, &two_knots);
}

/// The likelihood of rows that enter late has only differences of the cumulative hazard. On these
/// it grows as the baseline stops rising and its level makes up for it, so no fit is best. The
/// posterior exists all the same, and the fit averages over the rise (#4593).
#[test]
fn late_rows_without_a_best_fit_have_an_averaged_one_4593() {
    let data = dataset(&[
        ("entry", &[10.0, 20.0, 40.0, 80.0, 120.0, 160.0]),
        ("exit", &[15.0, 35.0, 60.0, 100.0, 150.0, 220.0]),
        ("event", &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0]),
    ]);
    let knots =
        FitConfig { time_degree: 2, time_num_internal_knots: 4, ..settings("transformation") };
    let found = fit_from_formula("Surv(entry, exit, event) ~ 1", &data, &knots).expect("a fit");
    let FitResult::SurvivalTransformation(found) = found else {
        panic!("another kind of fit");
    };
    let rises = &found.fit.beta.to_vec()[..found.time_base_ncols];
    assert!(rises.iter().all(|&rise| rise >= 0.0), "the baseline falls: {rises:?}");
    assert!(rises.iter().sum::<f64>() > 0.0, "the baseline does not rise: {rises:?}");
    let covariance = found.fit.covariance_conditional.as_ref().expect("a covariance");
    let variances = covariance.diag();
    assert!(variances.iter().all(|&v| v.is_finite() && v > 0.0), "the variances {variances}");
}

/// Every row has its event at `exp(x)`. A baseline that rises as `c log t` and a slope of `−c` give
/// all rows the same cumulative hazard, so the likelihood grows with `c` for ever, and neither the
/// penalty of a rough baseline nor one of the slope is in its way. The error was once text without
/// a category (#2937).
#[test]
fn a_likelihood_without_a_maximum_is_refused_at_the_start_2937() {
    let x: Vec<f64> = grid(80).iter().map(|t| 2.0 * t - 1.0).collect();
    let time: Vec<f64> = x.iter().map(|x| x.exp()).collect();
    let data = dataset(&[("time", &time), ("event", &[1.0; 80]), ("x", &x)]);
    let formula = "Surv(time, event) ~ linear(x, double_penalty=false)";
    let error = match fit_from_formula(formula, &data, &settings("transformation")) {
        Ok(_) => panic!("a fit without a maximum"),
        Err(error) => error,
    };
    assert_eq!(error.failure_category(), FailureCategory::StartupSeeds, "{error}");
    assert!(error.to_string().contains("survival transformation"), "{error}");
}

/// With late entry the Hessian of a row can be indefinite away from the optimum. Newton steps
/// went to the saddle there, and the last fit began far from the optimum already found.
#[test]
fn a_cohort_with_late_entry_is_fitted_2670() {
    let mut unit = uniform(2814_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1));
    let median = 4.0 * std::f64::consts::LN_2.powf(1.0 / 1.5);
    let [mut entry, mut exit, mut event, mut x] = [(); 4].map(|()| Vec::new());
    while x.len() < 1800 {
        let at = 2.0 * unit() - 1.0;
        let death = 4.0 * (-unit().ln() / (0.8 * at).exp()).powf(1.0 / 1.5);
        let start = 0.6 * median * unit();
        if death > start {
            let end = start - 6.0 * unit().ln();
            entry.push(start);
            exit.push(death.min(end));
            event.push(f64::from(death <= end));
            x.push(at);
        }
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let rows = dir.path().join("rows.csv");
    write_csv(&rows, &[("entry", &entry), ("exit", &exit), ("event", &event), ("x", &x)]);
    for effect in ["x", "s(x)"] {
        let model = dir.path().join(format!("{effect}.json"));
        cli_fit(&rows, &format!("Surv(entry, exit, event) ~ {effect}"), &[], &model);
    }
}

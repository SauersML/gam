use crate::common::{cli_fit, dataset, grid, write_csv};
use gam::data::EncodedDataset;
use gam::{FitConfig, FitResult, fit_from_formula};

/// The coefficients of all blocks.
fn fit(formula: &str, data: &EncodedDataset, likelihood: &str, noise: Option<&str>) -> Vec<f64> {
    let config = FitConfig {
        survival_likelihood: Some(likelihood.to_string()),
        noise_formula: noise.map(str::to_string),
        ..FitConfig::default()
    };
    let blocks = match fit_from_formula(formula, data, &config) {
        Ok(FitResult::SurvivalLocationScale(fit)) => fit.fit.fit.blocks,
        Ok(FitResult::SurvivalTransformation(fit)) => fit.fit.blocks,
        Ok(_) => panic!("{likelihood}: another kind of fit"),
        Err(error) => panic!("{likelihood}: {error:?}"),
    };
    blocks.iter().flat_map(|block| block.beta.to_vec()).collect()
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
        let beta = fit("Surv(entry, exit, event) ~ s(x, k=10)", &data, likelihood, None);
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
    let [first, _, again] = [&data, &other, &data]
        .map(|data| fit("Surv(entry, exit, event) ~ x", data, "location-scale", Some("1")));
    assert_eq!(first, again);
}

/// With late entry the Hessian of a row can be indefinite away from the optimum. Newton steps
/// went to the saddle there, and the last fit began far from the optimum already found.
#[test]
fn a_cohort_with_late_entry_is_fitted_2670() {
    let mut state = 2814_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut unit = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1_u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12)
    };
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

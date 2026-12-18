//! Survival fits with a slope of the score `z`: of the rows with the covariates `x`, the part
//! `Φ(q(t, x) √(1 + b²) + b z)` has had the event by the time `t`. Over a normal score that is
//! `Φ(q)` on average.

use crate::common::dataset;
use gam::data::EncodedDataset;
use gam::families::survival::marginal_slope::SurvivalMarginalSlopeFitResult;
use gam::terms::basis::{CenterStrategy, MaternLengthScale};
use gam::terms::smooth::{SmoothBasisSpec, TermCollectionSpec};
use gam::test_support::calibration::standard_normal_quantile;
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitConfig, FitResult, fit_from_formula};

/// The settings for a slope with these terms.
fn settings(slope: &str) -> FitConfig {
    #[cfg(target_os = "macos")]
    gam::gpu::configure_global_policy(gam::gpu::GpuPolicy::Off);
    FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some(slope.to_string()),
        baseline_target: "linear".to_string(),
        ..FitConfig::default()
    }
}

#[track_caller]
fn fit(
    formula: &str,
    data: &EncodedDataset,
    settings: &FitConfig,
) -> SurvivalMarginalSlopeFitResult {
    let rows = data.values.nrows();
    match fit_from_formula(formula, data, settings) {
        Ok(FitResult::SurvivalMarginalSlope(fit)) => fit,
        Ok(_) => panic!("`{formula}` is another kind of fit"),
        Err(error) => panic!("`{formula}`, {rows} rows: {error}"),
    }
}

/// Shift and scale to mean 0 and variance 1.
fn standardize(values: &mut [f64]) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sd = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    values.iter_mut().for_each(|v| *v = (*v - mean) / sd);
}

/// The mean over the score is one at each `x`, so a score that goes with `x` has to lose the part
/// that `x` gives it. That part was left in, and it turned the risk of 0.5 along `x` into 0.195.
/// Nothing shows in the law of all scores: `z = x / 2 + √(3/4) rest` is standard normal (#2768).
#[test]
fn the_risk_is_the_same_for_a_score_that_goes_with_a_covariate_2768() {
    let mut rng = TestRng::new(0x2768_5EED_C0FF_EE01);
    let [mut time, mut event, mut z, mut rest, mut x] = [const { Vec::new() }; 5];
    for _ in 0..3_000 {
        let [at, score] = [rng.normal(), rng.normal()];
        let index = standard_normal_quantile(rng.unit());
        let q = (index - 0.6 * score) / 1.36_f64.sqrt();
        let death = ((q + 1.0 - 0.5 * at) / 0.8).exp();
        let end = 1.5 + 3.0 * rng.unit();
        time.push(death.min(end).max(1e-6));
        event.push(f64::from(death <= end));
        z.push(0.5 * at + 0.75_f64.sqrt() * score);
        rest.push(score);
        x.push(at);
    }
    let data =
        dataset(&[("time", &time), ("event", &event), ("z", &z), ("rest", &rest), ("x", &x)]);
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let center = mean(&x);
    let centered: Vec<f64> = x.iter().map(|at| at - center).collect();
    let square: f64 = centered.iter().map(|at| at * at).sum();
    let risks = [("z", None), ("rest", None), ("z", Some("conditional-location-scale"))].map(
        |(score, law)| {
            let settings = FitConfig {
                z_column: Some(score.to_string()),
                latent_measure: law.map(str::to_string),
                ..settings("s(x)")
            };
            let fit = fit("Surv(time, event) ~ s(x)", &data, &settings);
            let blocks = &fit.fit.blocks;
            let curve = fit.marginal_design.design.dot(&blocks[1].beta);
            let risk = centered.iter().zip(&curve).map(|(at, q)| at * q).sum::<f64>() / square;
            let slopes = fit.slope_design.design.dot(&blocks[2].beta) + fit.baseline_slope;
            let slope = mean(&slopes.to_vec());
            let found = fit.latent_law_consumed.label();
            let what = format!("`{score}` with the law {found}: risk {risk:.4}, slope {slope:.4}");
            eprintln!("{what}");
            assert!((risk - 0.5).abs() < 0.06 && (slope - 0.6).abs() < 0.08, "{what}");
            risk
        },
    );
    assert!(risks.iter().all(|risk| (risk - risks[1]).abs() < 0.05), "{risks:?}");
}

/// The length scale that the fit chose for the one Matérn term of `spec`.
#[track_caller]
fn chosen_scale(spec: &TermCollectionSpec) -> f64 {
    let [term] = &spec.smooth_terms[..] else { panic!("there is one smooth term") };
    let SmoothBasisSpec::Matern { spec, .. } = &term.basis else { panic!("it is a Matérn term") };
    let CenterStrategy::UserProvided(centers) = &spec.center_strategy else {
        panic!("the saved term does not hold its centers: {:?}", spec.center_strategy);
    };
    assert_eq!(centers.dim(), (12, 2));
    let MaternLengthScale::Auto { resolved: Some(scale) } = spec.length_scale else {
        panic!("the length scale is not a chosen one: {:?}", spec.length_scale);
    };
    scale
}

/// The search for the length scales of the risk and of the slope did not end (#1040).
#[test]
fn matern_surfaces_of_the_risk_and_the_slope_choose_their_length_scales_1040() {
    let mut rng = TestRng::new(0x5CA1_AB1E_1040_C0DE);
    let [mut a, mut b, mut z, mut age] = [const { Vec::new() }; 4];
    for _ in 0..1_000 {
        a.push(0.5 * rng.normal());
        b.push(0.5 * rng.normal());
        z.push(rng.normal());
        age.push(-rng.unit().ln());
    }
    standardize(&mut z);
    let [mut time, mut event] = [const { Vec::new() }; 2];
    for i in 0..z.len() {
        let death = age[i] / (0.4 * a[i] - 0.3 * b[i] + 0.35 * z[i]).exp();
        let end = 1.5 * rng.unit();
        time.push(death.min(end).max(1e-4));
        event.push(f64::from(death <= end));
    }
    let data = dataset(&[("time", &time), ("event", &event), ("z", &z), ("a", &a), ("b", &b)]);
    let surface = "matern(a, b, centers=12)";
    let fit = fit(&format!("Surv(time, event) ~ {surface}"), &data, &settings(surface));
    for spec in [&fit.marginalspec_resolved, &fit.slopespec_resolved] {
        let scale = chosen_scale(spec);
        assert!(scale.is_finite() && scale > 0.0, "a length scale of {scale}");
    }
    assert!(fit.fit.beta.iter().all(|b| b.is_finite()), "{:?}", fit.fit.beta);
}

/// The size and the shape at which a fit failed in use: from every start the inner solve gave up
/// with nearly the whole gradient left in the block of the baseline. Half of the rows end with an
/// event; with fewer, a fit of this shape fails in another place (#979).
#[test]
fn a_fit_of_two_hundred_thousand_rows_with_late_entry_ends_979() {
    const ROWS: usize = 195_780;
    let mut rng = TestRng::new(0xA0B10B);
    let [mut a, mut b, mut c, mut sex, mut z, mut entry, mut exit] = [const { Vec::new() }; 7];
    for _ in 0..ROWS {
        a.push((0.0243522 + 0.042 * rng.normal()).clamp(-0.339466, 0.118391));
        b.push((0.0807963 + 0.030 * rng.normal()).clamp(-0.186896, 0.144561));
        c.push((-0.00891745 + 0.036 * rng.normal()).clamp(-0.313383, 0.0562003));
        sex.push(f64::from(rng.unit() < 0.391184));
        z.push(rng.normal());
        let start = (45.0827 + 18.0 * rng.normal()).clamp(1.54689, 121.963);
        let end = start + rng.gamma(1.7, 4.4) + 0.05;
        entry.push(start);
        exit.push(end.min(122.47).max(start + 1e-3));
    }
    standardize(&mut z);
    let centers = [&a, &b, &c].map(|values| values.iter().sum::<f64>() / ROWS as f64);
    let risk: Vec<f64> = (0..ROWS)
        .map(|i| {
            let place = 2.4 * (a[i] - centers[0]) - 1.6 * (b[i] - centers[1])
                + 1.9 * (c[i] - centers[2]);
            0.34 * z[i] + 0.15 * sex[i] + place + rng.normal()
        })
        .collect();
    let mut sorted = risk.clone();
    sorted.sort_by(f64::total_cmp);
    let event: Vec<f64> = risk.iter().map(|&risk| f64::from(risk >= sorted[ROWS / 2])).collect();
    let data = dataset(&[
        ("entry", &entry),
        ("exit", &exit),
        ("event", &event),
        ("sex", &sex),
        ("z", &z),
        ("a", &a),
        ("b", &b),
        ("c", &c),
    ]);
    let surface = "duchon(a, b, c, centers=10, order=1)";
    fit(&format!("Surv(entry, exit, event) ~ {surface} + sex"), &data, &settings(surface));
}

/// A fit with one surface in the risk and in the slope, and with `risk` and `slope` beside it.
/// The two copies differ only by the score of each row. Returned are the steps it took.
#[track_caller]
fn steps_with_one_surface_twice(rows: usize, centers: usize, risk: &str, slope: &str) -> usize {
    let mut rng = TestRng::new(0xB10B_A11C_5EED_2026);
    let mut columns = [const { Vec::new() }; 8];
    for _ in 0..rows {
        let [a, b, c] = [(); 3].map(|()| rng.normal() * 0.5);
        let z = rng.normal();
        let sex = f64::from(rng.unit() < 0.5);
        let entry = 40.0 + 5.0 * rng.unit();
        let exit = entry + 0.5 + 8.0 * rng.unit();
        let risk = 0.3 * z + 0.4 * a - 0.3 * b + 0.2 * c + 0.15 * sex;
        let event = f64::from(risk + 0.2 * rng.normal() > 0.0);
        let row = [entry, exit, event, z, a, b, c, sex];
        columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
    }
    let names = ["entry", "exit", "event", "z", "a", "b", "c", "sex"];
    let columns: Vec<(&str, &[f64])> =
        names.into_iter().zip(columns.iter().map(Vec::as_slice)).collect();
    let surface = format!("duchon(a, b, c, centers={centers}, order=1)");
    let formula = format!("Surv(entry, exit, event) ~ {surface}{risk}");
    let fit = fit(&formula, &dataset(&columns), &settings(&format!("{surface}{slope}")));
    assert!(fit.fit.beta.iter().all(|b| b.is_finite()), "{:?}", fit.fit.beta);
    fit.fit.inner_cycles
}

#[test]
fn one_surface_can_be_in_the_risk_and_in_the_slope() {
    steps_with_one_surface_twice(300, 6, " + 1", "");
}

/// It took 1000 to 1200 steps, and with 195,780 rows an hour. A healthy fit takes a handful
/// (#979).
#[test]
fn free_links_beside_a_shared_surface_take_few_steps_979() {
    let steps = steps_with_one_surface_twice(400, 6, " + sex + linkwiggle()", " + linkwiggle()");
    assert!(steps <= 120, "{steps} steps");
}

/// With the columns of the fit that failed in use, and enough rows to tell them apart.
#[test]
fn free_links_beside_a_shared_surface_of_ten_centers_are_fitted() {
    steps_with_one_surface_twice(5_000, 10, " + sex + linkwiggle()", " + linkwiggle()");
}

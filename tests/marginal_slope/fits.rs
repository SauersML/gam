//! Marginal-slope fits with surfaces that share curves with each other, with the intercept or
//! with the score.

use crate::common::covariance::assert_covariance;
use crate::common::marginal_slope::{fit, settings};
use crate::common::{dataset, saved};
use gam::data::EncodedDataset;
use gam::families::bms::LatentMeasureKind;
use gam::inference::model::{ColumnKindTag, DataSchema, FittedModel, SchemaColumn};
use gam::test_support::reference::rmse;
use gam::test_support::rng::TestRng;
use gam::transformation_normal::TransformationNormalConfig;
use gam::{CtnStage1Recipe, FitConfig, fit_from_formula};
use gam_math::probability::normal_cdf;
use ndarray::Array2;
use std::f64::consts::TAU;

/// The risk and the slope of the score are smooth in the same covariate, and the score goes
/// with it, so parts of the two surfaces are the same. Those columns are taken out of the
/// slope. A penalty in place of that let the coefficients run away to 60.
#[test]
fn a_score_that_follows_the_covariate_leaves_bounded_coefficients() {
    let mut rng = TestRng::new(0x0B11_5C0F);
    let [mut x, mut z, mut y] = [(); 3].map(|()| Vec::new());
    for i in 0..400 {
        let at = (f64::from(i) + 0.5) / 400.0;
        let wave = TAU * at;
        // The variance is 2.4² / 12 + 0.15².
        let score = (2.4 * (at - 0.5) + 0.15 * rng.normal()) / 0.709;
        let risk = -0.1 + 0.9 * wave.sin() + 0.4 * (2.0 * wave).cos();
        let slope = 0.25 + 0.5 * wave.cos();
        let eta = risk * (1.0 + slope * slope).sqrt() + slope * score;
        x.push(at);
        z.push(score);
        y.push(f64::from(rng.unit() < normal_cdf(eta)));
    }
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    let slope = settings("s(x, bs=ps, k=12, double_penalty=false)");
    let fit = fit("y ~ s(x, bs=ps, k=14, double_penalty=false)", &data, &slope).fit;
    assert!(fit.blocks[0].beta.iter().all(|b| b.abs() < 6.0), "{}", fit.blocks[0].beta);
    assert!(fit.beta.iter().all(|b| b.is_finite()), "{}", fit.beta);
    assert!(fit.outer_gradient_norm.is_none_or(|g| g < 1e-2), "{:?}", fit.outer_gradient_norm);
}

/// A constant offset of the slope is taken back by the intercept of the slope. A slope that is not
/// 0 where the coefficients are once stopped every fit (#370).
#[test]
fn a_constant_offset_of_the_slope_changes_nothing_370() {
    let mut rng = TestRng::new(370);
    let [mut x, mut z, mut y] = [(); 3].map(|()| Vec::new());
    for _ in 0..400 {
        let (at, score) = (2.0 * rng.unit() - 1.0, rng.normal());
        let eta = 0.8 * (std::f64::consts::PI * at).sin() - 0.4 + 0.3 * score;
        x.push(at);
        z.push(score);
        y.push(f64::from(rng.unit() < normal_cdf(eta)));
    }
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y), ("lift", &[1.7; 400])]);
    let surfaces = |lift: Option<&str>| {
        let lifted = FitConfig { noise_offset_column: lift.map(str::to_string), ..settings("1") };
        let fit = fit("y ~ s(x, bs=ps, k=10, double_penalty=false)", &data, &lifted);
        let blocks = &fit.fit.blocks;
        let risk = fit.marginal_design.design.dot(&blocks[0].beta) + fit.baseline_marginal;
        let slope = fit.slope_design.design.dot(&blocks[1].beta) + fit.baseline_slope;
        [risk.to_vec(), (slope + lift.map_or(0.0, |_| 1.7)).to_vec()]
    };
    let ([risk, slope], lifted) = (surfaces(None), surfaces(Some("lift")));
    assert!(slope.iter().all(|slope| (0.05..0.6).contains(slope)), "a slope of {}", slope[0]);
    for (what, one, other) in [("risk", &risk, &lifted[0]), ("slope", &slope, &lifted[1])] {
        let gap = rmse(one, other);
        assert!(gap < 1e-3, "the offset moves the {what} by {gap:e}");
    }
}

/// A constant is among the curves of a radial basis, which was refused as a copy of the
/// intercept (#531). With a Duchon basis, and with a Matérn basis whose range is searched, the
/// search did not end (#979).
#[test]
fn radial_surfaces_of_the_risk_and_the_slope_are_recovered() {
    let mut rng = TestRng::new(979);
    let mut columns = [(); 6].map(|()| Vec::new());
    let mut truth = [(); 2].map(|()| Vec::new());
    for _ in 0..1500 {
        let [a, b, c] = [(); 3].map(|()| 2.0 * rng.unit() - 1.0);
        let w = f64::from(rng.unit() < 0.5);
        let z = rng.normal();
        let risk = 0.3 * w - 0.4 + (1.6 * a).sin() + 0.5 * (1.2 * b).cos();
        let slope = 0.5 + 0.8 * a;
        let eta = risk * (1.0 + slope * slope).sqrt() + slope * z;
        let row = [a, b, c, w, z, f64::from(rng.unit() < normal_cdf(eta))];
        columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
        truth.iter_mut().zip([risk, slope]).for_each(|(column, value)| column.push(value));
    }
    let [a, b, c, w, z, y] = &columns;
    let data = dataset(&[("a", a), ("b", b), ("c", c), ("w", w), ("z", z), ("y", y)]);
    for surface in [
        "matern(a, b, c, nu=1.5, centers=10, length_scale=1)",
        "duchon(a, b, c, centers=10, power=0)",
        "duchon(a, b, centers=10)",
        "matern(a, b, centers=20)",
    ] {
        let fit = fit(&format!("y ~ w + {surface}"), &data, &settings(surface));
        let blocks = &fit.fit.blocks;
        let risk = fit.marginal_design.design.dot(&blocks[0].beta) + fit.baseline_marginal;
        let slope = fit.slope_design.design.dot(&blocks[1].beta) + fit.baseline_slope;
        // The standard error of a surface of ten curves is about 0.1, of twenty at most 0.15. The
        // surfaces themselves vary by 0.75 and 0.46.
        let errors = [rmse(&risk.to_vec(), &truth[0]), rmse(&slope.to_vec(), &truth[1])];
        assert!(errors.iter().all(|error| *error < 0.25), "{surface}: {errors:?}");
    }
}

const NAMES: [&str; 11] = ["y", "sex", "age", "t1", "t2", "t3", "t4", "z", "a", "b", "c"];

/// Data with these columns, of which the first two have two values.
fn rows(n: usize, row: impl Fn(usize) -> [f64; 11]) -> EncodedDataset {
    let kind = |j| if j < 2 { ColumnKindTag::Binary } else { ColumnKindTag::Continuous };
    let column = |(j, name): (usize, &str)| SchemaColumn {
        name: name.to_string(),
        kind: kind(j),
        levels: Vec::new(),
    };
    let values = (0..n).flat_map(row).collect();
    EncodedDataset {
        headers: NAMES.map(str::to_string).to_vec(),
        values: Array2::from_shape_vec((n, 11), values).expect("rows"),
        schema: DataSchema { columns: NAMES.into_iter().enumerate().map(column).collect() },
        column_kinds: (0..11).map(kind).collect(),
    }
}

/// One curve of the age is constant, like the intercept.
fn few_rows(score_of_components: bool) -> EncodedDataset {
    rows(96, |i| {
        let at = i as f64;
        let [sex, age, t] = [(i % 2) as f64, (at - 47.5) / 18.0, ((i % 19) as f64 - 9.0) / 9.0];
        let [a, b] = [(at * 0.17).sin(), (at * 0.23).cos()];
        let c = (at * 0.31).sin() * (at * 0.07).cos();
        let z = ((i * 37 % 101) as f64 - 50.0) / 22.0;
        let risk = -0.15 + 0.25 * sex + 0.18 * age + 0.16 * t + 0.10 * z + 0.08 * a;
        let y = f64::from(risk + ((i * 13 % 17) as f64 - 8.0) / 11.0 > 0.0);
        let z = if score_of_components { a + 0.1 * b } else { z };
        [y, sex, age, 1.0, t, t * t, t * t * t, z, a, b, c]
    })
}

fn four_points() -> EncodedDataset {
    let points =
        [[-1.0, -0.5, 0.25], [-0.25, 0.75, -0.5], [0.5, -0.75, 0.75], [1.0, 0.5, -0.25]];
    rows(160, |i| {
        let [sex, age] = [(i % 2) as f64, (i as f64 - 79.5) / 30.0];
        let t = ((i % 29) as f64 - 14.0) / 14.0;
        let z = ((i * 17 % 131) as f64 - 65.0) / 31.0;
        let [a, b, c] = points[i % 4];
        let risk = -0.05 + 0.12 * sex + 0.08 * age + 0.06 * t + 0.05 * z + 0.04 * a;
        let y = f64::from(risk + ((i * 11 % 23) as f64 - 11.0) / 10.0 > 0.0);
        [y, sex, age, t, t * t, t * t * t, t * t * t * t, z, a, b, c]
    })
}

/// The score is nearly a sum of the components.
fn more_rows() -> EncodedDataset {
    rows(384, |i| {
        let at = i as f64;
        let [sex, age] = [(i % 2) as f64, (at - 191.5) / 95.0];
        let t = ((i % 73) as f64 - 36.0) / 36.0;
        let a = (at * 0.071).sin() + 0.15 * (at * 0.017).cos();
        let b = (at * 0.097).cos() + 0.10 * (at * 0.023).sin();
        let c = (at * 0.043).sin() * (at * 0.031).cos() + 0.05 * t;
        let z = 0.92 * a - 0.37 * b + 0.18 * c + 0.04 * ((i % 11) as f64 - 5.0);
        let risk = -0.22 + 0.12 * sex + 0.24 * age + 0.18 * t - 0.07 * (t * t) + 0.11 * z
            + 0.16 * a
            - 0.08 * b;
        let y = f64::from(risk + ((i * 29 % 41) as f64 - 20.0) / 12.0 > 0.0);
        [y, sex, age, t, t * t, t * t * t, t * t * t * t, z, a, b, c]
    })
}

/// The formula of the risk and the settings, with a surface of the components in both.
fn model(options: &str) -> (String, FitConfig) {
    let surface = format!("matern(a, b, c, {options})");
    (format!("y ~ {surface} + sex + age + t1 + t2 + t3 + t4"), settings(&surface))
}

/// The constant curve was taken for a fault of the surface, and the fit was refused.
#[test]
fn binary_outcome_shape_bms_matern_fit_is_not_refused_by_identifiability_audit() {
    let (formula, settings) = model("centers=4");
    let fit = fit(&formula, &few_rows(false), &settings).fit;
    assert!(fit.beta.iter().all(|b| b.is_finite()), "{}", fit.beta);
}

/// The search for the smoothing parameters did not start for a score made of the components
/// (#754).
#[test]
fn a_score_made_of_the_components_does_not_stop_a_fit_754() {
    for (data, options) in [
        (few_rows(true), "centers=6, length_scale=1"),
        (more_rows(), "centers=10, length_scale=1"),
        (more_rows(), "centers=6"),
    ] {
        let (formula, settings) = model(options);
        let fit = fit(&formula, &data, &settings).fit;
        let mut values = fit.beta.iter().chain(&fit.log_lambdas);
        assert!(values.all(|value| value.is_finite()), "{options}: {} {}", fit.beta, fit.lambdas);
    }
}

/// The first score has nothing normal left without the mean that the components give it. Such
/// a fit had no covariance (#2484), and before that it was lost (#2718). Later the correction for
/// that mean reached one of two copies of the covariance only, so the standard errors were not
/// its own and the saved model was refused (#2943). The second surface has 60 centers for four
/// points.
#[test]
fn hard_fits_have_a_covariance_2718() {
    let law = Some("conditional-location-scale".to_string());
    let (formula, settings) = model("centers=6, length_scale=1");
    let settings = FitConfig { latent_measure: law, ..settings };
    let first = saved(&formula, &few_rows(true), &settings);
    let measure = &first.latent_measure;
    assert!(matches!(measure, Some(LatentMeasureKind::GlobalEmpirical { .. })), "{measure:?}");
    assert!(first.latent_z_conditional_calibration.is_some(), "the score was left as it is");
    let result = first.fit_result.as_ref().expect("a fit");
    assert_covariance(result);
    for (errors, covariance) in [
        (result.beta_standard_errors(), result.beta_covariance()),
        (result.beta_standard_errors_corrected(), result.beta_covariance_corrected()),
    ] {
        let errors = errors.expect("standard errors").mapv(|error| error * error);
        let variances = covariance.expect("a covariance").diag();
        assert_eq!(errors.len(), variances.len());
        for (square, variance) in errors.iter().zip(variances) {
            assert!((square - variance).abs() <= 1e-12 * variance.max(1.0), "{errors}");
        }
    }
    let written = serde_json::to_vec(&first).expect("a file");
    let read: FittedModel = serde_json::from_slice(&written).expect("a model");
    read.validate_for_persistence().expect("a model that can be used");
    read.validate_numeric_finiteness().expect("a model of numbers");

    let (formula, settings) = model("centers=60, length_scale=1");
    assert_covariance(&fit(&formula, &four_points(), &settings).fit);
}

/// The rest of the score is skewed, so the fit takes the law of the scores themselves. A row with a
/// flexible link or a warp of the score had no derivative in that law, and such a fit had no
/// covariance (#2484).
#[test]
fn a_flexible_fit_on_the_law_of_its_scores_has_a_covariance_2484() {
    let mut rng = TestRng::new(2484);
    let [mut x, mut z, mut y] = [(); 3].map(|()| Vec::new());
    for _ in 0..400 {
        let (at, rest) = (2.0 * rng.unit() - 1.0, -rng.unit().ln() - 1.0);
        x.push(at);
        z.push(0.8 * at + rest);
        y.push(f64::from(rng.unit() < normal_cdf(-0.3 + 0.5 * at + 0.6 * rest)));
    }
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    let settings = FitConfig {
        latent_measure: Some("conditional-location-scale".to_string()),
        ..settings("1 + linkwiggle(internal_knots=3)")
    };
    let model = saved("y ~ x + linkwiggle(internal_knots=3)", &data, &settings);
    let measure = &model.latent_measure;
    assert!(matches!(measure, Some(LatentMeasureKind::GlobalEmpirical { .. })), "{measure:?}");
    assert!(model.latent_z_conditional_calibration.is_some(), "the score was left as it is");
    assert_covariance(model.fit_result.as_ref().expect("a fit"));
}

/// Which rows are independent is for the user to say, so there are no folds by default.
#[test]
fn survival_ctn_requires_explicit_independence_groups_or_folds() {
    let columns: [fn(f64) -> f64; 4] = [|_| 0.0, |i| i + 1.0, |i| i % 2.0, |i| i / 12.0];
    let [entry, exit, event, score] =
        columns.map(|column| (0..12).map(f64::from).map(column).collect::<Vec<f64>>());
    let data = [("entry", &entry), ("exit", &exit), ("event", &event), ("score", &score)];
    let data = dataset(&data.map(|(name, values)| (name, &values[..])));
    let recipe = TransformationNormalConfig::default();
    let recipe = CtnStage1Recipe::new("score", "1", recipe, None, None).expect("a first stage");
    let settings = FitConfig {
        ctn_stage1: Some(recipe),
        survival_likelihood: Some("marginal-slope".to_string()),
        slope_formula: Some("1".to_string()),
        ..FitConfig::default()
    };
    let error = fit_from_formula("Surv(entry, exit, event) ~ 1", &data, &settings).err();
    let error = error.expect("no folds").to_string();
    assert!(error.contains("requires fold_column or group_column"), "{error}");
}

//! Coefficient draws from a saved Gaussian model.

use crate::common::{dataset, grid};
use gam::FitConfig;
use gam::data::EncodedDataset;
use gam::hmc::NutsConfig;
use gam::inference::model::FittedModel;
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::sample::sample_saved_model;
use gam::smooth::build_term_collection_design;
use ndarray::{Array1, Array2, ArrayView2, Axis, s};

fn saved(formula: &str, data: &EncodedDataset) -> FittedModel {
    gam::init_parallelism();
    let payload = fit_formula_to_payload(formula.to_string(), data, &FitConfig::default());
    FittedModel::from_payload(payload.expect("a Gaussian fit"))
}

/// One draw per row, given `rows` of the training columns.
fn draws(model: &FittedModel, data: &EncodedDataset, rows: ArrayView2<f64>) -> Array2<f64> {
    let p = model.fit_result.as_ref().expect("a saved fit").beta.len();
    let config = NutsConfig { n_samples: 600, seed: 1507, ..NutsConfig::for_dimension(p) };
    let headers = model.training_headers.as_ref();
    let result = sample_saved_model(model, rows, &data.column_map(), headers, &config);
    let result = result.expect("posterior draws");
    assert!(result.converged && result.samples.nrows() > 0 && result.samples.ncols() == p);
    result.samples
}

/// The first six rows lie exactly on the plane. The sampler once refitted the
/// dispersion on the rows it was given, so these six gave a posterior thousands of
/// times too narrow (#521).
#[test]
fn draws_do_not_depend_on_the_rows_passed_in() {
    let t: Vec<f64> = (0..600).map(f64::from).collect();
    let x1: Vec<f64> = t.iter().map(|t| (t / 17.0).sin() + 0.003 * t).collect();
    let x2: Vec<f64> = t.iter().map(|t| (t / 29.0).cos() - 0.002 * t).collect();
    let noise = |t: f64| match t < 6.0 {
        true => 0.0,
        false => 0.08 * (t * 1.618).sin() + 0.03 * (t * 0.37).cos(),
    };
    let y: Vec<f64> =
        (0..600).map(|i| 1.25 + 2.0 * x1[i] - 1.5 * x2[i] + noise(t[i])).collect();
    let data = dataset(&[("x1", &x1), ("x2", &x2), ("y", &y)]);
    let model = saved("y ~ x1 + x2", &data);
    let all = draws(&model, &data, data.values.view());
    let fit = model.fit_result.as_ref().expect("a saved fit");
    let expected = fit.beta_standard_errors().expect("standard errors");
    for (sd, expected) in all.std_axis(Axis(0), 1.0).iter().zip(&expected) {
        assert!((sd / expected - 1.0).abs() < 0.2, "the draws spread {sd}, not {expected}");
    }
    let few = draws(&model, &data, data.values.slice(s![..6, ..]));
    assert!(all == few, "six rows give other draws than all rows");
}

/// The slope is -3, outside both bounds. The mode sits on the bound, and the reported
/// coefficient and every draw are inside. A sampler that ignored the bounds put half
/// of its draws outside (#1507).
#[test]
fn draws_respect_coefficient_bounds() {
    let golden = (5.0_f64.sqrt() - 1.0) / 2.0;
    let x: Vec<f64> = (1..=200).map(|k| (f64::from(k) * golden).fract() * 2.0 - 1.0).collect();
    let y: Vec<f64> =
        (1..=200).zip(&x).map(|(k, x)| -3.0 * x + 0.5 * (f64::from(k) * 1.234).sin()).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let cases =
        [("y ~ nonnegative(x)", 0.0, f64::INFINITY), ("y ~ linear(x, min=-1, max=1)", -1.0, 1.0)];
    for (formula, low, high) in cases {
        let model = saved(formula, &data);
        let fit = model.unified().expect("a saved fit");
        let posterior = fit.geometry.as_ref().and_then(|g| g.constrained_posterior.as_ref());
        let mode = posterior.expect("a constrained posterior").mode[1];
        assert!((mode - low).abs() < 1e-8, "{formula}: the mode is {mode}, not on the bound");
        let reported = fit.beta[1];
        assert!(low < reported && reported < high, "{formula}: the coefficient is {reported}");
        let slopes = draws(&model, &data, data.values.view()).column(1).to_owned();
        let outside = slopes.iter().filter(|&&d| d < low - 1e-8 || d > high + 1e-8).count();
        assert_eq!(outside, 0, "{formula}: draws outside the bounds, of {}", slopes.len());
        // The coefficient is the mean of the posterior inside the bounds.
        let mean = slopes.sum() / slopes.len() as f64;
        let ratio = (mean - low) / (reported - low);
        assert!((ratio - 1.0).abs() < 0.25, "{formula}: the draws have the mean {mean}");
    }
}

/// The signal is flat from 0.4 on, so many of the smooth's monotonicity constraints
/// are active. A sampler that ignored them gave falling curves in 30% of the draws
/// (#1509).
#[test]
fn draws_of_a_monotone_smooth_are_monotone() {
    let x = grid(300);
    let noise = |i: usize| 0.30 * ((i as f64 * 12.9898).sin() * 43758.547).fract();
    let y: Vec<f64> =
        x.iter().enumerate().map(|(i, x)| (2.5 * x).min(1.0) + noise(i)).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let model = saved("y ~ s(x, shape='monotone_increasing')", &data);
    let terms = model.resolved_termspec.as_ref().expect("saved terms");
    let design = build_term_collection_design(data.values.view(), terms).expect("the design");
    let rule = design.linear_constraints.expect("the smooth's constraints");
    let slack = |beta: &Array1<f64>| {
        (rule.a.dot(beta) - &rule.b).fold(f64::INFINITY, |least: f64, s| least.min(*s))
    };
    let fitted = slack(&model.fit_result.as_ref().expect("a saved fit").beta);
    assert!(rule.a.nrows() > 0 && fitted >= -1e-6, "the fit breaks a constraint by {fitted:.1e}");
    let draws = draws(&model, &data, data.values.view());
    let broken = draws.outer_iter().filter(|draw| slack(&draw.to_owned()) < -1e-6).count();
    assert_eq!(broken, 0, "draws that are not monotone, of {}", draws.nrows());
}

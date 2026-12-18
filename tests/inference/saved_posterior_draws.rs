//! Coefficient draws from a saved model.

use crate::common::{SHAPES, assert_shape, config, dataset, grid, noisy_curve, saved};
use gam::FitConfig;
use gam::data::EncodedDataset;
use gam::sample::SamplingConfig;
use gam::inference::model::FittedModel;
use gam::sample::sample_saved_model;
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::{Distributions, TestRng};
use gam_math::special::logistic;
use ndarray::{Array2, ArrayView2, Axis, array, s};
use std::f64::consts::TAU;

/// One draw per row, given `rows` of the training columns.
fn draws(model: &FittedModel, data: &EncodedDataset, rows: ArrayView2<f64>) -> Array2<f64> {
    let p = model.fit_result.as_ref().expect("a saved fit").beta.len();
    let config = SamplingConfig { n_samples: 600, seed: 1507 };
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
    let model = saved("y ~ x1 + x2", &data, &config("gaussian"));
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
        let model = saved(formula, &data, &config("gaussian"));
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

/// The slope is near its upper limit. The draws were once those of a normal law, with many of
/// them above the limit (#1508), and they spread without regard to the noise (#1514). With a
/// flat prior the law is a normal one between the limits. By default it is skewed in the logit
/// too, and a grid gives its mean and spread.
#[test]
fn draws_of_a_bounded_coefficient_follow_its_posterior() {
    let flat = "y ~ bounded(x, min=0, max=1, prior=uniform)";
    let default = "y ~ bounded(x, min=0, max=1)";
    for (formula, family) in [(flat, "gaussian"), (flat, "binomial"), (default, "gaussian")] {
        let mut rng = TestRng::new(1508);
        let x: Vec<f64> = (0..300).map(|_| 2.0 * rng.unit() - 1.0).collect();
        let y: Vec<f64> = match family {
            "gaussian" => x.iter().map(|x| 2.0 + 0.94 * x + 0.3 * rng.normal()).collect(),
            _ => x.iter().map(|x| f64::from(rng.unit() < logistic(0.9 * x))).collect(),
        };
        let data = dataset(&[("x", &x), ("y", &y)]);
        let model = saved(formula, &data, &config(family));
        let fit = model.unified().expect("a saved fit");
        let mut slope = fit.beta[1];
        let mut error = fit.beta_standard_errors().expect("standard errors")[1];
        let mut draws = draws(&model, &data, data.values.view()).column(1).to_owned();
        assert!(draws.iter().all(|&d| 0.0 < d && d < 1.0), "`{formula}`: a draw is outside");
        if formula == default {
            // 0.031 is the error of the slope without limits.
            assert!((error / 0.031 - 1.0).abs() < 0.3, "`{formula}`: the error is {error}");
            let terms = model.resolved_termspec.as_ref().expect("saved terms");
            let design = build_term_collection_design(data.values.view(), terms).expect("a design");
            let ridge = fit.lambdas[0] * design.penalties[0].local[[0, 0]];
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            let (level, center) = (mean(&y), mean(&x));
            // The level is integrated out, which leaves the residuals about both means.
            let weighted: Vec<[f64; 2]> = (-4000..=4000)
                .map(|step| 0.01 * f64::from(step))
                .map(|logit| {
                    let slope = logistic(logit);
                    let misfit = |(y, x): (&f64, &f64)| y - level - slope * (x - center);
                    let squares: f64 = y.iter().zip(&x).map(|row| misfit(row).powi(2)).sum();
                    let doubled = squares + ridge * logit.powi(2);
                    [logit, doubled / (2.0 * fit.standard_deviation.powi(2))]
                })
                .collect();
            let least = weighted.iter().fold(f64::INFINITY, |least, [_, at]| least.min(*at));
            let moment = |power: i32, about: f64| -> f64 {
                weighted.iter().map(|[t, at]| (t - about).powi(power) * (least - at).exp()).sum()
            };
            slope = moment(1, 0.0) / moment(0, 0.0);
            // The draws spread wider by the uncertainty of the ridge.
            let variance = |v: Option<&Array2<f64>>| v.expect("a covariance")[[1, 1]];
            let wider = variance(fit.beta_covariance_corrected()) / variance(fit.beta_covariance());
            error = (moment(2, slope) / moment(0, 0.0) * wider).sqrt();
            draws.mapv_inplace(|p| (p / (1.0 - p)).ln());
        }
        let off = (draws.mean().expect("draws") - slope) / error;
        let spread = draws.std(1.0) / error;
        assert!(off.abs() < 0.2, "`{formula}`, {family}: the mean is off by {off} errors");
        assert!((spread - 1.0).abs() < 0.2, "`{formula}`, {family}: they spread {spread} errors");
    }
}

/// The data pull one slope below zero and the other one has an interval. Each draw respects both.
/// The yes/no data favour a slope at the end of its interval. Its logit then runs far beyond 37,
/// where the slope rounds to the end itself.
/// For a Gaussian the draws have the means and spreads of a grid over both slopes, the second one's
/// in its logit. Its posterior is skewed there, with a mean 0.3 spreads from the reported slope.
#[test]
fn draws_respect_a_bound_beside_a_bounded_coefficient() {
    let formula = "y ~ nonnegative(x) + bounded(z, min=0, max=1)";
    for family in ["gaussian", "binomial"] {
        let mut rng = TestRng::new(1510);
        let [x, z] = [(); 2].map(|()| (0..300).map(|_| 2.0 * rng.unit() - 1.0).collect::<Vec<_>>());
        let at = x.iter().zip(&z).map(|(x, z)| 0.8 * z - x);
        let y: Vec<f64> = match family {
            "gaussian" => at.map(|mean| mean + 0.3 * rng.normal()).collect(),
            _ => at.map(|mean| f64::from(rng.unit() < logistic(mean))).collect(),
        };
        let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
        let model = saved(formula, &data, &config(family));
        let fit = model.unified().expect("a saved fit");
        let draws = draws(&model, &data, data.values.view());
        let [held, inside] = [1, 2].map(|column| draws.column(column).to_owned());
        assert!(held.iter().all(|&d| d >= -1e-8), "{family}: a draw is below the bound");
        let ratio = held.mean().expect("draws") / fit.beta[1];
        assert!((ratio - 1.0).abs() < 0.25, "{family}: the mean is {ratio} of the coefficient");
        assert!(inside.iter().all(|d| (0.0..=1.0).contains(d)), "{family}: a draw left its interval");
        if family != "gaussian" {
            continue;
        }
        let terms = model.resolved_termspec.as_ref().expect("saved terms");
        let design = build_term_collection_design(data.values.view(), terms).expect("a design");
        let ridges = [1, 2].map(|column| -> f64 {
            let penalties = design.penalties.iter().zip(&fit.lambdas);
            let own = penalties.filter(|(penalty, _)| penalty.col_range.start == column);
            own.map(|(penalty, strength)| strength * penalty.local[[0, 0]]).sum()
        });
        // The level is integrated out, which leaves the columns about their means.
        let columns = &data.values - &data.values.mean_axis(Axis(0)).expect("rows");
        let products = columns.t().dot(&columns);
        let nodes: Vec<[f64; 3]> = (0..400 * 1001)
            .map(|node| {
                let slope = 0.05 * fit.beta[1] * (f64::from(node / 1001) + 0.5);
                let logit = 0.02 * f64::from(node % 1001 - 500);
                let at = array![slope, logistic(logit), -1.0];
                let ridge = ridges[0] * slope.powi(2) + ridges[1] * logit.powi(2);
                let doubled = at.dot(&products.dot(&at)) + ridge;
                [slope, logit, doubled / (2.0 * fit.standard_deviation.powi(2))]
            })
            .collect();
        let least = nodes.iter().fold(f64::INFINITY, |least, node| least.min(node[2]));
        let sum = |value: &dyn Fn(&[f64; 3]) -> f64| -> f64 {
            nodes.iter().map(|node| value(node) * (least - node[2]).exp()).sum()
        };
        let mass = sum(&|_| 1.0);
        let logits = inside.mapv(|p| (p / (1.0 - p)).ln());
        for (column, drawn) in [&held, &logits].into_iter().enumerate() {
            let mean = sum(&|node| node[column]) / mass;
            let spread = (sum(&|node| (node[column] - mean).powi(2)) / mass).sqrt();
            let off = (drawn.mean().expect("draws") - mean) / spread;
            let wider = drawn.std(1.0) / spread;
            assert!(off.abs() < 0.2, "slope {column}: the mean is off by {off} of the spread");
            assert!((wider - 1.0).abs() < 0.2, "slope {column}: they spread {wider} times as far");
        }
    }
}

/// The data go up and down, so every shape binds. A sampler that ignored the constraints
/// gave falling curves in 30% of the draws of a rising smooth (#1509).
#[test]
fn draws_of_a_shaped_smooth_have_the_shape() {
    let [x, y] = noisy_curve(200, 1509, 0.2, |x| (TAU * x).sin() + 0.5 * x);
    let data = dataset(&[("x", &x), ("y", &y)]);
    let at = dataset(&[("x", &grid(60)), ("y", &[0.0; 60])]);
    for shape in SHAPES {
        let model = saved(&format!("y ~ s(x, shape={shape})"), &data, &config("gaussian"));
        let terms = model.resolved_termspec.as_ref().expect("saved terms");
        let design = build_term_collection_design(at.values.view(), terms).expect("the design");
        let draws = draws(&model, &data, data.values.view());
        let curves = draws.dot(&design.design.to_dense().t());
        for curve in curves.outer_iter() {
            assert_shape(shape, &curve.to_vec(), 1.0);
        }
        let spread = curves.std_axis(Axis(0), 1.0).fold(0.0_f64, |most, sd| most.max(*sd));
        assert!(spread > 5e-3, "{shape}: the draws spread by {spread} at most");
    }
}

/// `Surv(t, event)` saves no entry column, and the sampler once asked for one.
#[test]
fn a_survival_model_without_entry_times_can_be_sampled() {
    let mut rng = TestRng::new(156);
    let [mut time, mut event, mut x] = [(); 3].map(|()| Vec::new());
    for _ in 0..200 {
        let at = 2.0 * rng.unit() - 1.0;
        let (death, censored) = (rng.exponential() / (0.6 * at).exp(), rng.exponential() / 0.3);
        time.push(death.min(censored));
        event.push(f64::from(death <= censored));
        x.push(at);
    }
    let data = dataset(&[("t", &time), ("event", &event), ("x", &x)]);
    let config = FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        ..FitConfig::default()
    };
    let model = saved("Surv(t, event) ~ x", &data, &config);
    assert!(model.survival_entry.is_none(), "the model names an entry column");
    let fit = model.fit_result.as_ref().expect("a saved fit");
    let slope = fit.beta.len() - 1;
    let sd = fit.beta_standard_errors().expect("standard errors")[slope];
    let draws = draws(&model, &data, data.values.view()).column(slope).to_owned();
    let (mean, spread) = (draws.mean().expect("draws"), draws.std(1.0));
    let fitted = fit.beta[slope];
    assert!((mean - fitted).abs() < 0.4 * sd, "the draws have the mean {mean}, not {fitted}");
    assert!((spread / sd - 1.0).abs() < 0.25, "the draws spread {spread}, not {sd}");
}

/// The sampler took θ = 1, where the estimate starts. For these counts that makes the draws
/// spread 1.7 times too far (#1463).
#[test]
fn draws_for_counts_use_the_estimated_dispersion_1463() {
    let mut rng = TestRng::new(1463);
    let x: Vec<f64> = (0..400).map(|_| 2.0 * rng.unit() - 1.0).collect();
    let mut count = |x: &f64| {
        let rate = rng.gamma(10.0, (1.0 + 0.5 * x).exp() / 10.0);
        rng.poisson(rate) as f64
    };
    let y: Vec<f64> = x.iter().map(&mut count).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let model = saved("y ~ x", &data, &config("negative-binomial"));
    let fit = model.fit_result.as_ref().expect("a saved fit");
    let expected = fit.beta_standard_errors().expect("standard errors");
    let draws = draws(&model, &data, data.values.view());
    for (sd, expected) in draws.std_axis(Axis(0), 1.0).iter().zip(&expected) {
        assert!((sd / expected - 1.0).abs() < 0.25, "the draws spread {sd}, not {expected}");
    }
}

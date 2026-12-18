//! The posterior of a smooth with `shape=`: that of the curve of the shape nearest to an
//! unconstrained one (#4633).

use crate::common::{config, dataset, grid, noisy_curve, saved};
use gam::data::EncodedDataset;
use gam::inference::model::FittedModel;
use gam::sample::{SamplingConfig, sample_saved_model};
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::TestRng;
use gam_math::special::logistic;
use gam_solve::constrained_posterior::ConstrainedProjectionLaw;
use gam_solve::model_types::InferenceCovarianceMode;
use ndarray::{Array1, Array2, Axis};
use std::f64::consts::TAU;

const POINTS: usize = 41;

/// Rows of the linear predictor at even points of `x`, every other covariate at one half.
fn rows(model: &FittedModel, data: &EncodedDataset) -> Array2<f64> {
    let columns: Vec<(String, Vec<f64>)> = data
        .headers
        .iter()
        .map(|name| (name.clone(), if name == "x" { grid(POINTS) } else { vec![0.5; POINTS] }))
        .collect();
    let columns: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (name.as_str(), values.as_slice())).collect();
    let terms = model.resolved_termspec.as_ref().expect("saved terms");
    let at = dataset(&columns);
    let design = build_term_collection_design(at.values.view(), terms).expect("the design");
    design.design.to_dense()
}

/// The mean and the 95 % interval of the linear predictor at those rows.
struct Band {
    middle: Vec<f64>,
    low: Vec<f64>,
    high: Vec<f64>,
}

fn band(model: &FittedModel, rows: &Array2<f64>) -> Band {
    let fit = model.fit_result.as_ref().expect("a saved fit");
    let (ambient, law) =
        fit.constrained_law(InferenceCovarianceMode::SmoothingCorrected).expect("the law");
    assert!(law.nearest_curves().is_some(), "the shape has the normal cut off at it");
    let middle = rows.dot(&fit.beta).to_vec();
    let curves = ConstrainedProjectionLaw::new(&ambient, &law).expect("the law of the curve");
    let limits = curves.equal_tailed_intervals(rows.view(), 0.95).expect("intervals");
    let (low, high) = limits.into_iter().unzip();
    Band { middle, low, high }
}

fn draws(model: &FittedModel, data: &EncodedDataset) -> Array2<f64> {
    let config = SamplingConfig { n_samples: std::env::var("ISO_DRAWS").map_or(1000, |n| n.parse().expect("a count")), seed: 4633 };
    let headers = model.training_headers.as_ref();
    let rows = data.values.view();
    let result = sample_saved_model(model, rows, &data.column_map(), headers, &config);
    let result = result.expect("posterior draws");
    assert!(result.converged, "R-hat {}, {} effective draws", result.rhat, result.ess);
    result.samples
}

/// The width of the interval that `band` has at each point.
fn widths(band: &Band) -> Vec<f64> {
    band.high.iter().zip(&band.low).map(|(high, low)| high - low).collect()
}

/// A decreasing curve is an increasing one upside down, and a concave one a convex one. The chains
/// of the two are different where a direction of the curve is free.
#[test]
fn turned_data_have_the_turned_posterior() {
    let step = |x: f64| if x > 0.5 { 1.0 } else { 0.0 };
    let corner = |x: f64| 3.0 * (x - 0.6).max(0.0);
    type Truth<'a> = &'a dyn Fn(f64) -> f64;
    let cases: [(&str, &str, Truth); 2] =
        [("monotone_increasing", "monotone_decreasing", &step), ("convex", "concave", &corner)];
    for (shape, turned, truth) in cases {
        let [x, y] = noisy_curve(200, 5, 0.5, truth);
        let below: Vec<f64> = y.iter().map(|y| -y).collect();
        let fitted = |shape: &str, y: &[f64]| {
            let data = dataset(&[("x", &x), ("y", y)]);
            let model = saved(&format!("y ~ s(x, k=12, shape={shape})"), &data, &config("gaussian"));
            band(&model, &rows(&model, &data))
        };
        let (one, other) = (fitted(shape, &y), fitted(turned, &below));
        let width = widths(&one);
        for i in 0..POINTS {
            for (what, gap) in [
                ("mean", one.middle[i] + other.middle[i]),
                ("lower limit", one.low[i] + other.high[i]),
                ("upper limit", one.high[i] + other.low[i]),
            ] {
                let width = width[i];
                assert!(
                    gap.abs() <= 0.05 * width,
                    "{turned}: the {what} at point {i} is off by {gap:.2e}, the width is {width:.2e}"
                );
            }
        }
    }
}

/// Clear data far from the limits of the shape: the fit, its intervals and its draws are those of
/// the smooth without a shape.
#[test]
fn a_shape_that_holds_nothing_changes_nothing() {
    let [x, y] = noisy_curve(400, 3, 0.02, |x| 3.0 * x);
    let data = dataset(&[("x", &x), ("y", &y)]);
    let free = saved("y ~ s(x, k=5)", &data, &config("gaussian"));
    let held = saved("y ~ s(x, k=5, shape=monotone_increasing)", &data, &config("gaussian"));
    let rows = rows(&free, &data);
    let fit = free.fit_result.as_ref().expect("a saved fit");
    let covariance = fit.beta_covariance_corrected().expect("a corrected covariance");
    let expected = rows.dot(&fit.beta);
    let shaped = band(&held, &rows);
    let drawn = draws(&held, &data).dot(&rows.t());
    let (mean, spread) = (drawn.mean_axis(Axis(0)).expect("draws"), drawn.std_axis(Axis(0), 1.0));
    for (i, row) in rows.rows().into_iter().enumerate() {
        let deviation = row.dot(&covariance.dot(&row)).sqrt();
        assert!((shaped.middle[i] - expected[i]).abs() <= 0.05 * deviation, "the mean at {i}");
        assert!((mean[i] - expected[i]).abs() <= 0.1 * deviation, "the mean of the draws at {i}");
        assert!((spread[i] / deviation - 1.0).abs() <= 0.05, "the draws at {i} spread {}", spread[i]);
        let half = 1.959964 * deviation;
        for (limit, exact) in
            [(shaped.low[i], expected[i] - half), (shaped.high[i], expected[i] + half)]
        {
            assert!((limit - exact).abs() <= 0.1 * deviation, "{limit} and {exact} at point {i}");
        }
    }
}

/// The interval of a difference between two points from the law and from the draws, for a normal, a
/// yes/no and a count response, beside a free smooth and a second one with a shape. A flat truth has
/// flat draws.
#[test]
fn draws_and_intervals_are_of_one_law() {
    let n = 400;
    let mut rng = TestRng::new(8);
    let mut column = || -> Vec<f64> { (0..n).map(|_| rng.unit()).collect() };
    let (x, w, z, chance) = (column(), column(), column(), column());
    let noise: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let eta = |i: usize| (x[i] - 0.5).max(0.0) * 2.0 + w[i] + 0.4 * (TAU * z[i]).sin();
    for family in ["gaussian", "binomial", "poisson"] {
        let y: Vec<f64> = (0..n)
            .map(|i| match family {
                "gaussian" => eta(i) + 0.5 * noise[i],
                "binomial" => f64::from(chance[i] < logistic(eta(i) - 1.0)),
                _ => {
                    // The count at which the distribution function passes `chance`.
                    let mean = eta(i).exp();
                    let (mut count, mut mass, mut below) = (0.0, (-mean).exp(), (-mean).exp());
                    while below < chance[i] && count < 100.0 {
                        count += 1.0;
                        mass *= mean / count;
                        below += mass;
                    }
                    count
                }
            })
            .collect();
        let data = dataset(&[("x", &x), ("w", &w), ("z", &z), ("y", &y)]);
        let formula =
            "y ~ s(x, k=10, shape=monotone_increasing) + s(w, k=8, shape=monotone_increasing) + s(z)";
        let model = saved(formula, &data, &config(family));
        let rows = rows(&model, &data);
        let drawn = draws(&model, &data).dot(&rows.t());
        let fit = model.fit_result.as_ref().expect("a saved fit");
        let (ambient, law) =
            fit.constrained_law(InferenceCovarianceMode::SmoothingCorrected).expect("the law");
        let curves = ConstrainedProjectionLaw::new(&ambient, &law).expect("the law of the curve");
        let mut flat = 0;
        for (from, to) in [(0, 10), (0, 20), (20, 40), (0, 40)] {
            let row = (&rows.row(to) - &rows.row(from)).to_owned();
            let difference: Array1<f64> = &drawn.column(to) - &drawn.column(from);
            assert!(difference.iter().all(|&value| value >= -1e-9), "{family}: a falling draw");
            flat += difference.iter().filter(|value| value.abs() <= 1e-9).count();
            let spread = difference.std(1.0);
            let mut sorted = difference.to_vec();
            sorted.sort_by(f64::total_cmp);
            for level in [0.5, 0.95] {
                let contrast = row.view().insert_axis(Axis(0));
                let limits = curves.equal_tailed_intervals(contrast, level).expect("intervals");
                let (low, high) = limits[0];
                for (p, exact) in [(0.5 - 0.5 * level, low), (0.5 + 0.5 * level, high)] {
                    let counted = sorted[(p * sorted.len() as f64) as usize];
                    eprintln!("LIMIT {family} {from} {to} {p} {exact:.5} {counted:.5} {spread:.5}");
                    if std::env::var("ISO_LOOK").is_ok() {
                        continue;
                    }
                    assert!(
                        (exact - counted).abs() <= 0.2 * spread,
                        "{family}, points {from} and {to}: quantile {p} is {exact} and {counted} \
                         in the draws, which spread {spread}"
                    );
                }
            }
        }
        assert!(flat > 0, "{family}: no draw is flat anywhere");
    }
}

/// Data that contradict the shape have a posterior too.
#[test]
fn data_against_the_shape_are_fitted() {
    let wave = |x: f64| (TAU * x).sin();
    let hill = |x: f64| (0.5 * TAU * x).sin();
    let fall = |x: f64| -3.0 * x;
    type Truth<'a> = &'a dyn Fn(f64) -> f64;
    let cases: [(&str, Truth); 4] = [
        ("monotone_increasing", &wave),
        ("monotone_increasing", &hill),
        ("monotone_increasing", &fall),
        ("convex", &hill),
    ];
    for (shape, truth) in cases {
        for (count, noise) in [(200, 0.5), (1000, 0.1)] {
            let [x, y] = noisy_curve(count, 11, noise, truth);
            let data = dataset(&[("x", &x), ("y", &y)]);
            let model = saved(&format!("y ~ s(x, shape={shape})"), &data, &config("gaussian"));
            let band = band(&model, &rows(&model, &data));
            assert!(widths(&band).iter().all(|width| width.is_finite()), "{shape}: {count} rows");
        }
    }
}

/// The law is saved with the model.
#[test]
fn a_saved_model_keeps_the_law() {
    let [x, y] = noisy_curve(200, 9, 0.5, |x| if x > 0.5 { 1.0 } else { 0.0 });
    let data = dataset(&[("x", &x), ("y", &y)]);
    let model = saved("y ~ s(x, k=12, shape=monotone_increasing)", &data, &config("gaussian"));
    let text = serde_json::to_string(&model).expect("a saved model");
    let read: FittedModel = serde_json::from_str(&text).expect("the model again");
    let rows = rows(&model, &data);
    let (one, other) = (band(&model, &rows), band(&read, &rows));
    let same = |left: &[f64], right: &[f64]| {
        left.iter().zip(right).all(|(left, right)| (left - right).abs() <= 1e-9)
    };
    assert!(same(&one.middle, &other.middle), "the mean changed");
    assert!(same(&one.low, &other.low) && same(&one.high, &other.high), "the interval changed");
}

/// A bound on a slope beside the shape, and a shape without a penalty on its straight part, keep the
/// normal cut off at the constraints.
#[test]
fn other_constraints_keep_the_cut_off_normal() {
    let [x, y] = noisy_curve(200, 9, 0.5, |x| if x > 0.5 { 1.0 } else { 0.0 });
    let z: Vec<f64> = (0..200).map(|i| f64::from(i * 37 % 200) / 200.0).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    for formula in [
        "y ~ s(x, k=8, shape=monotone_increasing) + linear(z, min=0)",
        "y ~ s(x, k=8, shape=monotone_increasing, double_penalty=False)",
    ] {
        let model = saved(formula, &data, &config("gaussian"));
        let fit = model.fit_result.as_ref().expect("a saved fit");
        let posterior = fit.geometry.as_ref().and_then(|held| held.constrained_posterior.as_ref());
        let posterior = posterior.expect("a constrained posterior");
        assert!(posterior.nearest_curves().is_none(), "`{formula}` has the law of the shape alone");
    }
}

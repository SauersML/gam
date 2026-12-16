//! A level of `group(g)` that training never saw is a new draw from the groups. It is predicted as
//! the model extended by that level predicts it, and its band covers the means of new groups. A
//! model whose predictor adds no variance per row still gives its band.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_math::probability::normal_cdf;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_extension::ExtendGroupRequest;
use gam_models::inference::model_payload_builders::{
    StandardPayloadInputs, assemble_standard_payload,
};
use gam_predict::FittedModelPredictExt;
use gam_predict::input::build_predict_input_for_model;
use gam_predict::interval_policy::{
    PredictionColumns, PredictionRequest, resolve_prediction_request,
};
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use std::collections::HashMap;

/// The value of `η` in a group without an effect.
const POPULATION: f64 = -1.0;

/// `y ~ group(g)` on groups numbered from 0, whose effects are drawn from `N(0, spread²)`.
fn fitted(family: &str, groups: usize, rows: usize, spread: f64, seed: u64) -> FittedModel {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut records = Vec::with_capacity(groups * rows);
    for group in 0..groups {
        let effect: f64 = StandardNormal.sample(&mut rng);
        let eta = POPULATION + spread * effect;
        for _ in 0..rows {
            let y = if family == "gaussian" {
                let noise: f64 = StandardNormal.sample(&mut rng);
                eta + noise
            } else {
                f64::from(rng.random::<f64>() * (1.0 + (-eta).exp()) < 1.0)
            };
            records.push(vec![y.to_string(), group.to_string()].into());
        }
    }
    saved(family, "y ~ group(g)", &["y", "g"], records)
}

fn saved(family: &str, formula: &str, names: &[&str], records: Vec<StringRecord>) -> FittedModel {
    let headers = names.iter().map(|name| name.to_string()).collect();
    let dataset = encode_recordswith_inferred_schema(headers, records).expect("encode a sample");
    let formula = formula.to_string();
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    let result = match fit_from_formula(&formula, &dataset, &config) {
        Ok(FitResult::Standard(result)) => result,
        Ok(_) => panic!("{formula} is a standard fit"),
        Err(error) => panic!("{family}, {formula}: {error}"),
    };
    let inputs = StandardPayloadInputs {
        formula,
        dataset: &dataset,
        fit_config: &config,
        result,
    };
    FittedModel::from_payload(assemble_standard_payload(inputs).expect("the fit has a payload"))
}

/// The covariates of `rows` in training order.
fn predicted<const N: usize>(
    model: &FittedModel,
    rows: &[[f64; N]],
    interval: Option<f64>,
) -> PredictionColumns {
    let data = Array2::from_shape_fn((rows.len(), N + 1), |(row, column)| {
        if column == 0 { 0.0 } else { rows[row][column - 1] }
    });
    let headers = model.training_headers.as_ref();
    let names = headers.expect("the saved model names its columns").iter().cloned();
    let columns: HashMap<String, usize> = names.zip(0..).collect();
    let offset = Array1::zeros(rows.len());
    let input =
        build_predict_input_for_model(model, data.view(), &columns, headers, &offset, &offset, false)
            .expect("valid rows");
    let fit = model.payload().fit_result.as_ref().expect("the saved fit");
    let request = PredictionRequest {
        interval,
        covariance_mode: fit.published_covariance_mode(),
        observation_interval: false,
        observation_prior_weights: None,
        extrapolation_variance: model
            .extrapolation_variance(data.view(), &columns)
            .expect("the rows' own variance"),
    };
    let predictor = model.predictor().expect("the saved model predicts");
    let averages = model.prediction_uses_posterior_mean();
    resolve_prediction_request(predictor.as_ref(), &input, fit, averages, &request)
        .expect("a prediction")
}

#[test]
fn an_unseen_group_is_predicted_as_the_model_extended_by_it() {
    // The first level is a training one, the last is unknown to both models.
    let levels = [[3.0], [500.0], [900.0]];
    for family in ["gaussian", "binomial"] {
        let model = fitted(family, 40, 15, 1.0, 7);
        let mut extended = model.clone();
        extended
            .extend_with_group(ExtendGroupRequest {
                level: Some(serde_json::json!(500.0)),
                ..ExtendGroupRequest::default()
            })
            .expect("the model takes a new level");
        let ours = predicted(&model, &levels, Some(0.9));
        let theirs = predicted(&extended, &levels, Some(0.9));
        let band = |columns: &PredictionColumns| {
            [
                Some(columns.linear_predictor_plugin.clone()),
                Some(columns.mean_plugin.clone()),
                columns.posterior_mean.clone(),
                columns.linear_predictor_standard_error.clone(),
                columns.posterior_mean_standard_error.clone(),
                columns.posterior_mean_lower.clone(),
                columns.posterior_mean_upper.clone(),
            ]
            .map(|column| column.expect("an interval request fills every column"))
        };
        for (index, (ours, theirs)) in band(&ours).iter().zip(&band(&theirs)).enumerate() {
            for (level, (ours, theirs)) in levels.iter().zip(ours.iter().zip(theirs)) {
                assert!(
                    (ours - theirs).abs() <= 1e-9 * theirs.abs(),
                    "{family}, column {index}, level {level:?}: {ours} against {theirs}"
                );
            }
        }
        // Asking for a band does not move the mean.
        let mean = ours.posterior_mean.expect("a mean");
        let alone = predicted(&model, &levels, None).posterior_mean.expect("a mean");
        assert_eq!(mean, alone, "{family}");
        if family == "binomial" {
            // Below one half, the average over groups lies above the value of an average group.
            assert!(mean[1] > 1.05 * ours.mean_plugin[1], "{} {}", mean[1], ours.mean_plugin[1]);
        }
    }
}

/// A new group's mean is `POPULATION + N(0, spread²)`, so the coverage of a band is known exactly.
#[test]
fn the_band_of_an_unseen_group_covers_the_means_of_new_groups() {
    let (samples, spread) = (30, 0.5);
    let mut covered = 0.0;
    for seed in 0..samples {
        let model = fitted("gaussian", 20, 10, spread, seed);
        let columns = predicted(&model, &[[500.0]], Some(0.95));
        let below = |edge: Option<Array1<f64>>| {
            normal_cdf((edge.expect("a band has edges")[0] - POPULATION) / spread)
        };
        covered += below(columns.posterior_mean_upper) - below(columns.posterior_mean_lower);
    }
    let covered = covered / samples as f64;
    eprintln!("[new groups] a 95 % band covers {covered:.3} of new groups, {samples} samples");
    assert!((0.88..0.98).contains(&covered), "{covered}");
}

/// With `s(x, g, bs="re")` a new group has its own level and slope, independent at the middle of
/// `x`, so its mean at `x` is `2x + N(0, 0.5² + (x - 0.5)²)`.
#[test]
fn the_band_of_an_unseen_group_contains_its_slope() {
    let (samples, points) = (20, [0.1, 0.5, 1.5]);
    let mut covered = [0.0; 3];
    for seed in 0..samples {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut draw = |spread: f64| {
            let z: f64 = StandardNormal.sample(&mut rng);
            spread * z
        };
        let mut records = Vec::new();
        for group in 0..40 {
            let (level, slope) = (draw(0.5), draw(1.0));
            for row in 0..15 {
                let x = f64::from(row) / 14.0;
                let y = 2.0 * x + level + slope * (x - 0.5) + draw(0.3);
                records.push(vec![y.to_string(), x.to_string(), format!("g{group}")].into());
            }
        }
        let model = saved("gaussian", "y ~ x + s(x, g, bs=\"re\")", &["y", "x", "g"], records);
        let columns = predicted(&model, &points.map(|x| [x, 500.0]), Some(0.95));
        let edge = |edge: Option<Array1<f64>>| edge.expect("a band has edges").to_vec();
        let lower = edge(columns.posterior_mean_lower);
        let upper = edge(columns.posterior_mean_upper);
        for (index, x) in points.into_iter().enumerate() {
            let spread = f64::hypot(0.5, x - 0.5);
            let below = |edge: f64| normal_cdf((edge - 2.0 * x) / spread);
            covered[index] += (below(upper[index]) - below(lower[index])) / samples as f64;
        }
    }
    eprintln!("[new groups] with slopes a 95 % band covers {covered:.3?} at x = {points:?}");
    assert!(covered.iter().all(|share| (0.88..0.98).contains(share)), "{covered:?}");
}

/// The law of a fit under inequality constraints takes no further variance, wherever its rows lie.
#[test]
fn a_constrained_fit_with_a_measure_jet_term_gives_its_band() {
    let mut rng = StdRng::seed_from_u64(11);
    let mut records = Vec::new();
    for row in 0..160 {
        let x = f64::from(row) / 159.0;
        let z: f64 = rng.random();
        let noise: f64 = StandardNormal.sample(&mut rng);
        let y = (6.0 * x).sin() + 2.0 * z + 0.3 * noise;
        records.push(vec![y.to_string(), x.to_string(), z.to_string()].into());
    }
    let formula = "y ~ mjs(x, centers=12) + s(z, shape=monotone_increasing)";
    let model = saved("gaussian", formula, &["y", "x", "z"], records);
    let geometry = model.fit_result.as_ref().and_then(|fit| fit.geometry.as_ref());
    assert!(geometry.is_some_and(|geometry| geometry.constrained_posterior.is_some()));
    // The last row lies far outside the data.
    let points = [[0.2, 0.5], [0.8, 0.1], [3.0, 0.5]];
    let columns = predicted(&model, &points, Some(0.95));
    let edge = |edge: Option<Array1<f64>>| edge.expect("a band has edges").to_vec();
    let (lower, upper) = (edge(columns.posterior_mean_lower), edge(columns.posterior_mean_upper));
    for (lower, upper) in lower.iter().zip(&upper) {
        assert!(lower < upper && (upper - lower).is_finite(), "{lower} {upper}");
    }
}

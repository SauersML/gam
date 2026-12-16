//! A level of `group(g)` that training never saw is a new draw from the groups. It is predicted as
//! the model extended by that level predicts it, and its band covers the means of new groups.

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
    let headers = ["y", "g"].map(String::from).to_vec();
    let dataset = encode_recordswith_inferred_schema(headers, records).expect("encode a sample");
    let formula = "y ~ group(g)".to_string();
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    let result = match fit_from_formula(&formula, &dataset, &config) {
        Ok(FitResult::Standard(result)) => result,
        Ok(_) => panic!("a random intercept is a standard fit"),
        Err(error) => panic!("{family}, seed {seed}: {error}"),
    };
    let inputs = StandardPayloadInputs {
        formula,
        dataset: &dataset,
        fit_config: &config,
        result,
    };
    FittedModel::from_payload(assemble_standard_payload(inputs).expect("the fit has a payload"))
}

/// One row for each of `levels`.
fn predicted(model: &FittedModel, levels: &[f64], interval: Option<f64>) -> PredictionColumns {
    let data = Array2::from_shape_fn((levels.len(), 2), |(row, column)| [0.0, levels[row]][column]);
    let columns = HashMap::from([("y".to_string(), 0), ("g".to_string(), 1)]);
    let offset = Array1::zeros(levels.len());
    let headers = model.training_headers.as_ref();
    let input =
        build_predict_input_for_model(model, data.view(), &columns, headers, &offset, &offset, false)
            .expect("an unseen group is a valid row");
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
    let levels = [3.0, 500.0, 900.0];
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
                    "{family}, column {index}, level {level}: {ours} against {theirs}"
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
        let columns = predicted(&model, &[500.0], Some(0.95));
        let below = |edge: Option<Array1<f64>>| {
            normal_cdf((edge.expect("a band has edges")[0] - POPULATION) / spread)
        };
        covered += below(columns.posterior_mean_upper) - below(columns.posterior_mean_lower);
    }
    let covered = covered / samples as f64;
    eprintln!("[new groups] a 95 % band covers {covered:.3} of new groups, {samples} samples");
    assert!((0.88..0.98).contains(&covered), "{covered}");
}

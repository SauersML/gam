//! Under a canonical link the averaged predictions of the training rows add up to the events that
//! were seen, as the plug-in ones do. Averaged over a normal at the mode of a skewed posterior they
//! came to half as many again with five events, and to 1e37 with one. A posterior that has no
//! centre for a normal to stand on is refused, and the refusal names the events.

use std::collections::HashMap;

use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_models::inference::model::{FittedModel, FittedModelPayload};
use gam_models::inference::model_payload_builders::{
    StandardPayloadInputs, assemble_standard_payload,
};
use gam_predict::input::build_predict_input_for_model;
use gam_predict::{
    FittedModelPredictExt, PosteriorMeanOptions, PredictPosteriorMeanResult, PredictResult,
};
use gam_problem::EstimationError;
use gam_solve::model_types::PosteriorCenter;
use ndarray::Array1;

/// Evenly spaced rows with a response of one at `events` and zero elsewhere.
fn data(rows: usize, events: &[usize]) -> EncodedDataset {
    let records = (0..rows)
        .map(|row| {
            let x = (row as f64 + 0.5) / rows as f64;
            let y = if events.contains(&row) { "1" } else { "0" };
            vec![y.to_string(), x.to_string()].into()
        })
        .collect();
    encode_recordswith_inferred_schema(["y", "x"].map(String::from).to_vec(), records)
        .expect("encode a simulated dataset")
}

/// The payload of a smooth, or why the fit itself was refused.
fn fitted(family: &str, dataset: &EncodedDataset) -> Result<FittedModelPayload, String> {
    let formula = "y ~ s(x)".to_string();
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    let result = match fit_from_formula(&formula, dataset, &config) {
        Ok(FitResult::Standard(fit)) => fit,
        Ok(_) => panic!("a {family} smooth is a standard fit"),
        Err(error) => return Err(format!("{family}: {error}")),
    };
    let inputs = StandardPayloadInputs {
        formula,
        dataset,
        fit_config: &config,
        result,
    };
    Ok(assemble_standard_payload(inputs).expect("the fit has a payload"))
}

/// The plug-in and the averaged prediction of the training rows by the saved model.
fn predicted(
    payload: &FittedModelPayload,
    dataset: &EncodedDataset,
) -> Result<(PredictResult, PredictPosteriorMeanResult), EstimationError> {
    let text = serde_json::to_vec(payload).expect("the payload serializes");
    let model = FittedModel::from_payload(serde_json::from_slice(&text).expect("and reads back"));
    let columns = HashMap::from([("x".to_string(), 1)]);
    let offset = Array1::zeros(dataset.values.nrows());
    let headers = Some(&dataset.headers);
    let rows = dataset.values.view();
    let input =
        build_predict_input_for_model(&model, rows, &columns, headers, &offset, &offset, false)
            .expect("the training rows are valid rows");
    let predictor = model.predictor().expect("the saved model predicts");
    let fit = model.payload().fit_result.as_ref().expect("the saved fit");
    let options = PosteriorMeanOptions {
        confidence_level: Some(0.95),
        ..PosteriorMeanOptions::point_only()
    };
    let averaged = predictor.predict_posterior_mean(&input, fit, &options)?;
    Ok((predictor.predict_plugin_response(&input)?, averaged))
}

#[test]
fn averaged_predictions_add_up_to_the_events() {
    let dataset = data(300, &[40, 130, 170, 220, 285]);
    for family in ["binomial", "poisson"] {
        let model = fitted(family, &dataset).expect("a fit");
        let (plugin, averaged) = predicted(&model, &dataset).expect("a posterior mean");
        assert!((plugin.mean.sum() / 5.0 - 1.0).abs() < 1e-6, "{family}: {}", plugin.mean.sum());
        assert!((averaged.mean.sum() / 5.0 - 1.0).abs() < 2e-3, "{family}: {}", averaged.mean.sum());
        // The band stands on the centre of the average, below the mode.
        assert!((&averaged.eta - &plugin.eta).sum() < 0.0, "{family}");
        let lower = averaged.mean_lower.expect("a band has a lower edge");
        let upper = averaged.mean_upper.expect("a band has an upper edge");
        let logit = |mean: &f64| if family == "binomial" { (mean / (1.0 - mean)).ln() } else { mean.ln() };
        for ((lower, upper), center) in lower.iter().zip(&upper).zip(&averaged.eta) {
            let middle = 0.5 * (logit(lower) + logit(upper));
            assert!((middle - center).abs() < 1e-6, "{family}: {middle} against {center}");
        }
    }
}

#[test]
fn a_fit_of_one_or_two_events_adds_up_or_is_refused() {
    let (mut refused, mut unfitted) = (0, 0);
    for family in ["binomial", "poisson"] {
        for (rows, events) in
            [(50, vec![25]), (50, vec![10, 30]), (100, vec![48]), (200, vec![90, 140])]
        {
            let dataset = data(rows, &events);
            let count = events.len();
            let model = match fitted(family, &dataset) {
                Ok(model) => model,
                // The search for the smoothing parameter can refuse its own optimum on a Poisson
                // response, whatever a prediction would then do.
                Err(reason) if family == "poisson" => {
                    eprintln!("[rare events] no fit of {count} in {rows} rows, {reason}");
                    unfitted += 1;
                    continue;
                }
                Err(reason) => panic!("{reason}"),
            };
            match predicted(&model, &dataset) {
                Ok((_, averaged)) => {
                    let total = averaged.mean.sum() / count as f64;
                    assert!((total - 1.0).abs() < 1e-2, "{family}, {rows} rows, {count}: {total}");
                }
                Err(error) => {
                    let noun = if count == 1 { "event" } else { "events" };
                    let evidence = format!("{count} {noun} in {rows} rows");
                    assert!(error.to_string().contains(&evidence), "{error}");
                    refused += 1;
                }
            }
        }
    }
    eprintln!("[rare events] of 8, {unfitted} not fitted and {refused} without a posterior mean");
    assert!(unfitted < 4, "no Poisson fit is left");
}

#[test]
fn a_posterior_without_a_centre_refuses_every_average() {
    let dataset = data(300, &[40, 130, 170, 220, 285]);
    let mut model = fitted("binomial", &dataset).expect("a fit");
    let fit = model.fit_result.as_mut().expect("the saved fit");
    fit.artifacts.posterior_center = PosteriorCenter::NotFound("too few events".to_string());
    match predicted(&model, &dataset) {
        Ok(_) => panic!("a posterior without a centre gave an average"),
        Err(error) => assert!(error.to_string().contains("too few events"), "{error}"),
    }
}

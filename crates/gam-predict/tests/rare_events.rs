//! Under a canonical link the averaged predictions of the training rows add up to the events that were
//! seen, as the plug-in ones do. Averaged over a normal at the mode of a skewed posterior they
//! came to half as many again with five events, and to 1e37 with one. A posterior that has no
//! centre for a normal to stand on is refused, and the refusal names the events.

use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use gam_predict::{
    BandRequest, InferenceCovarianceMode, PosteriorPrediction, RowTerms, predict_gam_posterior,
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

/// A smooth, or why the fit itself was refused.
fn fitted(family: &str, rows: usize, events: &[usize]) -> Result<StandardFitResult, String> {
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    match fit_from_formula("y ~ s(x)", &data(rows, events), &config) {
        Ok(FitResult::Standard(fit)) => Ok(fit),
        Ok(_) => panic!("a {family} smooth is a standard fit"),
        Err(error) => Err(format!("{family}, {rows} rows, events at {events:?}: {error}")),
    }
}

fn predicted(model: &StandardFitResult) -> Result<PosteriorPrediction, EstimationError> {
    let design = model.design.design.clone();
    let offset = Array1::zeros(design.nrows());
    let family = model.fit.likelihood_family.clone().expect("the fit names its family");
    let request = BandRequest {
        level: 0.95,
        covariance: InferenceCovarianceMode::Conditional,
        observation: false,
    };
    let terms = RowTerms::default();
    predict_gam_posterior(design, offset.view(), &family, &model.fit, Some(&request), terms)
}

#[test]
fn averaged_predictions_add_up_to_the_events() {
    let events = [40, 130, 170, 220, 285];
    for family in ["binomial", "poisson"] {
        let model = fitted(family, 300, &events).expect("a fit");
        let found = predicted(&model).expect("five events have a posterior mean");
        assert!((found.mean_plugin.sum() / 5.0 - 1.0).abs() < 1e-6, "{}", found.mean_plugin.sum());
        assert!((found.mean.sum() / 5.0 - 1.0).abs() < 2e-3, "{family}: {}", found.mean.sum());
        // The band has the centre of the average, below the mode's.
        let band = found.credible.expect("its band");
        let center = 0.5 * (&band.eta_lower + &band.eta_upper);
        assert!((&center - &found.eta).sum() < 0.0, "{family}");
    }
}

#[test]
fn a_fit_of_one_or_two_events_adds_up_or_is_refused() {
    let (mut refused, mut unfitted) = (0, 0);
    for family in ["binomial", "poisson"] {
        for (rows, events) in [(50, vec![25]), (50, vec![10, 30]), (100, vec![48]), (200, vec![90, 140])] {
            let model = match fitted(family, rows, &events) {
                Ok(model) => model,
                // The search for the smoothing parameter can refuse its own optimum on a Poisson
                // response, whatever a prediction would then do.
                Err(reason) if family == "poisson" => {
                    eprintln!("[rare events] no fit: {reason}");
                    unfitted += 1;
                    continue;
                }
                Err(reason) => panic!("{reason}"),
            };
            let count = events.len();
            match predicted(&model) {
                Ok(found) => {
                    let total = found.mean.sum() / count as f64;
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
    let mut model = fitted("binomial", 300, &[40, 130, 170, 220, 285]).expect("a fit");
    model.fit.artifacts.posterior_center = PosteriorCenter::NotFound("too few events".to_string());
    let error = predicted(&model).expect_err("no centre");
    assert!(error.to_string().contains("too few events"), "{error}");
}

//! The standard errors and intervals of a flexible-link fit, held against what they claim to
//! describe: how far the fit lands from the truth when the data are drawn again. Every sample is
//! refitted from scratch, so nothing here repeats the calculation under test.

use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::normal_cdf;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::{
    StandardPayloadInputs, assemble_standard_payload,
};
use gam_models::inference::saved_summary::saved_model_summary;
use gam_predict::input::build_predict_input_for_model;
use gam_predict::{FittedModelPredictExt, PosteriorMeanOptions};
use gam_solve::model_types::InferenceCovarianceMode;
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::HashMap;

const ROWS: usize = 500;
const SAMPLES: usize = 100;

/// A probit model whose link is steeper in the middle than the probit it is fitted with.
///
/// Only points with a true index within 1.5 are judged. Further out 95% intervals cover the truth
/// 78 to 87% of the time (200 samples of this size), which is a fault of its own.
fn true_eta(x: [f64; 2]) -> f64 {
    let index = 0.2 + 0.7 * x[0] - 0.5 * x[1];
    index + 0.8 * (1.5 * index).tanh()
}

fn sample(seed: u64) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let records = (0..ROWS)
        .map(|_| {
            let x = [0, 1].map(|_| -1.5 + 3.0 * rng.random::<f64>());
            let y = usize::from(rng.random::<f64>() < normal_cdf(true_eta(x)));
            vec![y.to_string(), x[0].to_string(), x[1].to_string()].into()
        })
        .collect();
    let headers = ["y", "x1", "x2"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, records).expect("encode sample")
}

/// The saved model of a fit, or why the fit was refused.
fn saved_fit(link: &str, dataset: &EncodedDataset) -> Result<FittedModel, String> {
    let formula = format!("y ~ x1 + x2 + link(type={link})");
    let config = FitConfig {
        family: Some("binomial".to_string()),
        ..FitConfig::default()
    };
    let result = match fit_from_formula(&formula, dataset, &config) {
        Ok(FitResult::Standard(result)) => result,
        Ok(_) => panic!("a binomial fit with one predictor is a standard fit"),
        Err(error) => return Err(error.to_string()),
    };
    let payload = assemble_standard_payload(StandardPayloadInputs {
        formula,
        dataset,
        fit_config: &config,
        result,
    });
    Ok(FittedModel::from_payload(
        payload.expect("assemble payload"),
    ))
}

/// The summary warns about the tails as long as their intervals cover too little.
#[test]
fn only_a_flexible_link_summary_warns_about_its_tails() {
    for (link, warnings) in [("flexible(probit)", 1), ("probit", 0)] {
        let model = (0..5)
            .find_map(|seed| saved_fit(link, &sample(seed)).ok())
            .expect("one of five samples fits");
        let notes = saved_model_summary(&model).expect("summary").notes;
        let found = notes
            .iter()
            .filter(|note| note.contains("in the tails"))
            .count();
        assert_eq!(found, warnings, "{link}: {notes:?}");
    }
}

/// A learned link never falls: along the index, and far beyond the rows of the fit too, the
/// predicted probability only rises.
#[test]
fn a_learned_link_never_falls_4630() {
    let mut steepest = 0.0_f64;
    for seed in 0..4 {
        let dataset = sample(seed);
        let model = saved_fit("flexible(probit)", &dataset).expect("fit");
        let fit = model.payload().fit_result.as_ref().expect("saved fit");
        let mean = &fit.blocks[0].beta;
        // Rows whose index rises evenly: they run along the two slopes.
        let along = 1.0 / (mean[1] * mean[1] + mean[2] * mean[2]);
        let grid = Array2::from_shape_fn((801, 2), |(i, j)| {
            (i as f64 - 400.0) * 0.02 * mean[1 + j] * along
        });
        let columns = HashMap::from([("x1".to_string(), 0), ("x2".to_string(), 1)]);
        let offset = Array1::zeros(grid.nrows());
        let headers = Some(&dataset.headers);
        let input = build_predict_input_for_model(
            &model, grid.view(), &columns, headers, &offset, &offset, false,
        )
        .expect("prediction design");
        let eta = model
            .predictor()
            .expect("predictor")
            .predict_plugin_response(&input)
            .expect("prediction")
            .eta;
        let rises: Vec<f64> = eta.iter().zip(eta.iter().skip(1)).map(|(a, b)| b - a).collect();
        let least = rises.iter().copied().fold(f64::INFINITY, f64::min);
        let most = rises.iter().copied().fold(0.0, f64::max);
        println!("sample {seed}: steps of 0.02 in the index move the predictor by {least} to {most}");
        assert!(least > -1e-8, "sample {seed}: the link falls by {least}");
        steepest = steepest.max(most);
    }
    // A sample may call for no correction; the probit itself takes steps of 0.02.
    assert!(steepest > 0.022, "no sample bends its link, the largest step is {steepest}");
}

#[test]
fn flexible_link_intervals_cover_the_truth_under_repeated_sampling_2141() {
    let axis = [-1.2, -0.72, -0.24, 0.24, 0.72, 1.2];
    let grid = Array2::from_shape_fn((36, 2), |(i, j)| axis[[i / 6, i % 6][j]]);
    let truth = Array1::from_shape_fn(36, |i| true_eta([grid[[i, 0]], grid[[i, 1]]]));
    let judged: Vec<usize> = (0..36).filter(|&i| truth[i].abs() <= 1.5).collect();
    let offset = Array1::zeros(36);
    let columns = HashMap::from([("x1".to_string(), 0), ("x2".to_string(), 1)]);
    let (mut variance, mut squared_error, mut covered, mut fitted) = (0.0, 0.0, 0usize, 0usize);
    let mut refused = Vec::new();
    for seed in 0..SAMPLES as u64 {
        let dataset = sample(seed);
        let model = match saved_fit("flexible(probit)", &dataset) {
            Ok(model) => model,
            Err(error) => {
                refused.push(format!("sample {seed}: {error}"));
                continue;
            }
        };
        fitted += 1;
        let input = build_predict_input_for_model(
            &model,
            grid.view(),
            &columns,
            Some(&dataset.headers),
            &offset,
            &offset,
            false,
        )
        .expect("prediction design");
        let fit = model.payload().fit_result.as_ref().expect("saved fit");
        let options = PosteriorMeanOptions {
            confidence_level: Some(0.95),
            covariance_mode: InferenceCovarianceMode::Conditional,
            ..PosteriorMeanOptions::point_only()
        };
        let prediction = model
            .predictor()
            .expect("predictor")
            .predict_posterior_mean(&input, fit, &options)
            .expect("prediction");
        let lower = prediction.mean_lower.expect("lower bound");
        let upper = prediction.mean_upper.expect("upper bound");
        for &i in &judged {
            let eta = truth[i];
            variance += prediction.eta_standard_error[i].powi(2);
            squared_error += (prediction.eta[i] - eta).powi(2);
            covered += usize::from((lower[i]..=upper[i]).contains(&normal_cdf(eta)));
        }
    }
    let ratio = (variance / squared_error).sqrt();
    let coverage = covered as f64 / (judged.len() * fitted) as f64;
    println!(
        "{fitted} fits, {} refused; reported over actual error {ratio:.3}, coverage {coverage:.4}",
        refused.len()
    );
    // 3 of 200 samples were refused when this was written, which is a fault of its own.
    assert!(refused.len() <= 5, "refused: {refused:#?}");
    // On 197 other samples the ratio was 0.96 and the coverage 0.92; 0.88 is about 2.5 Monte
    // Carlo standard errors lower for 100. Intervals that are too wide fail too.
    assert!(
        (0.8..=1.25).contains(&ratio),
        "reported over actual error {ratio:.3}"
    );
    assert!((0.88..=0.98).contains(&coverage), "coverage {coverage:.4}");
}

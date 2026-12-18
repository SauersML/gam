//! The standard errors and intervals of a flexible-link fit, held against what they claim to
//! describe: how far the fit lands from the truth when the data are drawn again. Every sample is
//! refitted from scratch, so nothing here repeats the calculation under test.

use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::normal_cdf;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::inference::predict_input::build_predict_input_for_model;
use gam_models::inference::saved_summary::saved_model_summary;
use gam_inference::predict::{
    FittedModelPredictExt, InferenceCovarianceMode, PredictOptions, predict_table,
};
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
    fit_formula_to_payload(formula, dataset, &config)
        .map(FittedModel::from_payload)
        .map_err(|error| error.to_string())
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
    let grid: Vec<[f64; 2]> = (0..36).map(|i| [axis[i / 6], axis[i % 6]]).collect();
    let truth: Vec<f64> = grid.iter().map(|&x| true_eta(x)).collect();
    let judged: Vec<usize> = (0..36).filter(|&i| truth[i].abs() <= 1.5).collect();
    let records = grid.iter().map(|x| vec![x[0].to_string(), x[1].to_string()].into()).collect();
    let points =
        encode_recordswith_inferred_schema(["x1", "x2"].map(String::from).to_vec(), records)
            .expect("encode the points");
    let options = PredictOptions {
        level: Some(0.95),
        covariance_mode: Some(InferenceCovarianceMode::Conditional),
        ..PredictOptions::default()
    };
    let (mut variance, mut squared_error, mut covered, mut fitted) = (0.0, 0.0, 0usize, 0usize);
    let mut refused = Vec::new();
    for seed in 0..SAMPLES as u64 {
        let model = match saved_fit("flexible(probit)", &sample(seed)) {
            Ok(model) => model,
            Err(error) => {
                refused.push(format!("sample {seed}: {error}"));
                continue;
            }
        };
        fitted += 1;
        let prediction = predict_table(&model, &points, &options).expect("a prediction");
        let column = |name: &str| prediction.column(name).expect("a published column");
        let eta = column("linear_predictor_plugin");
        let standard_error = column("linear_predictor_standard_error");
        let (lower, upper) = (column("posterior_mean_lower"), column("posterior_mean_upper"));
        for &i in &judged {
            variance += standard_error[i].powi(2);
            squared_error += (eta[i] - truth[i]).powi(2);
            covered += usize::from((lower[i]..=upper[i]).contains(&normal_cdf(truth[i])));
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

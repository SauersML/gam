//! Regression for #2705: a saved survival model predicts with the time anchor of its fit.
//!
//! The baseline's time basis is centered at an anchor: the earliest entry of right-censored data,
//! and the median exit as soon as a row enters late. Prediction once left the centering out for
//! the default likelihood. At the earliest entry the basis is zero, so that changed nothing. With
//! late entries every cumulative hazard was off by one factor, 17.5 in the first report.
//!
//! Half of the rows here enter late, the hazard is known, and the library and `gam predict` must
//! both find it.

use std::path::Path;
use std::process::Command;

use csv::StringRecord;
use gam::encode_recordswith_inferred_schema;
use gam::families::survival::predict::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
    predict_survival,
};
use gam::inference::model::FittedModel;
use gam::test_support::cli_harness::run_or_panic;
use ndarray::{Array1, Array2};

const GRID: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];
const COVARIATES: [f64; 3] = [-0.7, 0.0, 0.7];
const HEADERS: [&str; 4] = ["entry", "exit", "event", "x"];

fn hazard(x: f64) -> f64 {
    0.5 * (0.8 * x).exp()
}

/// Every other row enters at a time spread over (0, 1). The hazard is constant in time, so what
/// is left of a row's life at its entry has the same law as a whole life.
fn write_training_csv(path: &Path) {
    let mut state = 2705_u64;
    let mut unit = move || {
        ((gam::utils::splitmix64(&mut state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut writer = csv::Writer::from_path(path).expect("create training csv");
    writer.write_record(HEADERS).expect("write header");
    for row in 0..600 {
        let entry = if row % 2 == 0 { 0.0 } else { unit() };
        let x = 2.0 * unit() - 1.0;
        let life = -unit().ln() / hazard(x);
        let censored = -unit().ln() * 5.0;
        let exit = entry + life.min(censored).max(1e-3);
        let event = f64::from(u8::from(life <= censored));
        writer
            .write_record([entry, exit, event, x].map(|value| value.to_string()))
            .expect("write training row");
    }
    writer.flush().expect("flush training csv");
}

fn library_survival(model: &FittedModel) -> Array2<f64> {
    let rows = COVARIATES
        .iter()
        .map(|x| StringRecord::from(vec!["0".into(), "9".into(), "1".into(), x.to_string()]))
        .collect();
    let dataset = encode_recordswith_inferred_schema(HEADERS.map(str::to_string).to_vec(), rows)
        .expect("encode prediction rows");
    let no_offset = Array1::<f64>::zeros(COVARIATES.len());
    let request = SurvivalPredictRequest {
        model,
        data: dataset.values.view(),
        col_map: &dataset.column_map(),
        training_headers: model.payload().training_headers.as_ref(),
        primary_offset: &no_offset,
        noise_offset: &no_offset,
        time_grid: Some(&GRID),
        with_uncertainty: false,
        estimand: SurvivalPredictEstimand::Plugin,
    };
    predict_survival(request, SurvivalPredictionCovarianceMode::Conditional)
        .expect("library survival predict")
        .survival
}

fn command_line_survival(model_path: &Path, dir: &Path) -> Array2<f64> {
    let (rows_path, output_path) = (dir.join("rows.csv"), dir.join("prediction.csv"));
    let mut writer = csv::Writer::from_path(&rows_path).expect("create prediction rows");
    writer.write_record(HEADERS).expect("write header");
    for x in COVARIATES {
        for time in GRID {
            writer
                .write_record([0.0, time, 1.0, x].map(|value| value.to_string()))
                .expect("write prediction row");
        }
    }
    writer.flush().expect("flush prediction rows");
    let mut predict = Command::new(gam::gam_binary!());
    predict.arg("predict").arg(model_path).arg(&rows_path).arg("--out").arg(&output_path);
    run_or_panic(predict, "gam predict");

    let mut reader = csv::Reader::from_path(&output_path).expect("open the prediction");
    let headers = reader.headers().expect("prediction headers").clone();
    // The library is asked for the plug-in surface above, so this is the column to compare.
    let column = headers
        .iter()
        .position(|name| name == "survival_prob_plugin")
        .unwrap_or_else(|| panic!("no survival_prob_plugin in {headers:?}"));
    let values = reader
        .records()
        .map(|record| record.expect("prediction row")[column].parse::<f64>().expect("a probability"))
        .collect::<Vec<_>>();
    Array2::from_shape_vec((COVARIATES.len(), GRID.len()), values).expect("one row per time")
}

#[test]
fn a_fit_with_late_entries_predicts_the_law_of_its_data_2705() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let (train_path, model_path) = (dir.path().join("train.csv"), dir.path().join("model.json"));
    write_training_csv(&train_path);
    let mut fit = Command::new(gam::gam_binary!());
    fit.arg("fit")
        .arg(&train_path)
        .arg("Surv(entry, exit, event) ~ s(x)")
        .arg("--out")
        .arg(&model_path);
    run_or_panic(fit, "gam fit");
    let model = FittedModel::load_from_path(&model_path).expect("load the saved model");
    let anchor = model.payload().survival_time_anchor.expect("a saved time anchor");
    assert!(anchor > 0.3, "late entries move the anchor off the origin, got {anchor}");

    let library = library_survival(&model);
    let command_line = command_line_survival(&model_path, dir.path());
    for (row, x) in COVARIATES.into_iter().enumerate() {
        for (column, time) in GRID.into_iter().enumerate() {
            let truth = (-hazard(x) * time).exp();
            let (a, b) = (library[[row, column]], command_line[[row, column]]);
            assert!((a - truth).abs() < 0.1, "library S({time} | {x}) = {a}, truth {truth}");
            assert!((a - b).abs() < 1e-6, "S({time} | {x}): library {a}, command line {b}");
        }
    }
}

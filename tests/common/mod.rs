//! Fixtures the whole suite shares: datasets and CSV files from columns, fits
//! through the library and the `gam` binary, and predictions at new points.

pub(crate) mod covariance;
pub(crate) mod coverage;
pub(crate) mod marginal_slope;
pub(crate) mod outer_criterion;
pub(crate) mod recovery;
#[path = "misc/smooth_truth_scoring.rs"]
pub(crate) mod smooth_truth_scoring;

use csv::StringRecord;
use gam::data::EncodedDataset;
use gam::inference::formula_dsl::parse_formula;
use gam::inference::model::FittedModel;
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::matrix::{DesignMatrix, LinearOperator};
use gam::predict::PredictInput;
use gam::predict::input::build_predict_input_for_model;
use gam::smooth::{TermCollectionSpec, build_term_collection_design};
use gam::terms::term_builder::build_termspec;
use gam::test_support::cli_harness::run_or_panic;
use gam::test_support::rng::TestRng;
use gam::{
    FitConfig, FitResult, StandardFitResult, encode_recordswith_inferred_schema, fit_from_formula,
};
use gam_linalg::faer_ndarray::FaerEigh;
use ndarray::{Array1, Array2, ArrayView1};
use std::path::Path;
use std::process::Command;

/// `n` even points from 0 to 1.
pub(crate) fn grid(n: usize) -> Vec<f64> {
    (0..n).map(|i| i as f64 / (n - 1) as f64).collect()
}

/// `n` sorted uniform points and `truth` there plus normal noise of size `sd`.
pub(crate) fn noisy_curve(
    n: usize,
    seed: u64,
    sd: f64,
    truth: impl Fn(f64) -> f64,
) -> [Vec<f64>; 2] {
    let mut rng = TestRng::new(seed);
    let mut x: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
    x.sort_by(f64::total_cmp);
    let y = x.iter().map(|&x| truth(x) + sd * rng.normal()).collect();
    [x, y]
}

/// The least and the greatest eigenvalue of a symmetric matrix.
#[track_caller]
pub(crate) fn spectrum(matrix: &Array2<f64>) -> (f64, f64) {
    let (values, _) = matrix.eigh(faer::Side::Lower).expect("eigenvalues");
    values.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)))
}

/// Signed ulp distance between two `f64`s, using the monotone ordering of their
/// bit patterns so the count stays meaningful across zero.
pub(crate) fn ulp_distance(left: f64, right: f64) -> i128 {
    let order = |value: f64| -> i128 {
        let bits = value.to_bits() as i64;
        if bits < 0 {
            (i64::MIN - bits) as i128
        } else {
            bits as i128
        }
    };
    order(left) - order(right)
}

/// The default configuration with `family` named.
pub(crate) fn config(family: &str) -> FitConfig {
    FitConfig { family: Some(family.to_string()), ..FitConfig::default() }
}

/// The name and the cells of a column.
pub(crate) type Column<'a> = (&'a str, Vec<String>);

/// A dataset from columns of equal length.
#[track_caller]
pub(crate) fn table(columns: &[Column]) -> EncodedDataset {
    let n = columns[0].1.len();
    assert!(columns.iter().all(|(_, cells)| cells.len() == n), "columns differ in length");
    let headers = columns.iter().map(|(name, _)| name.to_string()).collect();
    let rows = (0..n)
        .map(|i| columns.iter().map(|(_, cells)| cells[i].as_str()).collect::<StringRecord>())
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode dataset")
}

pub(crate) fn numbers(values: &[f64]) -> Vec<String> {
    values.iter().map(f64::to_string).collect()
}

/// A dataset from numeric columns.
#[track_caller]
pub(crate) fn dataset(columns: &[(&str, &[f64])]) -> EncodedDataset {
    let columns: Vec<Column> =
        columns.iter().map(|&(name, values)| (name, numbers(values))).collect();
    table(&columns)
}

/// The terms that `formula` builds on `data`.
pub(crate) fn term_spec(
    formula: &str,
    data: &EncodedDataset,
) -> Result<TermCollectionSpec, String> {
    let parsed = parse_formula(formula).map_err(|error| error.to_string())?;
    build_termspec(&parsed.terms, data, &data.column_map(), &mut Vec::new())
        .map_err(|error| error.to_string())
}

/// Fit `formula` and require the standard fit.
#[track_caller]
pub(crate) fn fit_standard(
    formula: &str,
    data: &EncodedDataset,
    config: &FitConfig,
) -> StandardFitResult {
    match fit_from_formula(formula, data, config) {
        Ok(FitResult::Standard(fit)) => fit,
        Ok(_) => panic!("`{formula}` did not return the standard fit"),
        Err(error) => panic!("`{formula}` failed: {error:?}"),
    }
}

/// The error that refuses `formula`.
#[track_caller]
pub(crate) fn refusal(formula: &str, data: &EncodedDataset) -> String {
    match fit_from_formula(formula, data, &config("gaussian")) {
        Ok(_) => panic!("`{formula}` was accepted"),
        Err(error) => error.to_string(),
    }
}

/// The design of a fit at rows of `width` data columns that hold the given
/// `(column, values)` and are zero elsewhere.
#[track_caller]
pub(crate) fn design_at(
    fit: &StandardFitResult,
    width: usize,
    columns: &[(usize, &[f64])],
) -> DesignMatrix {
    let mut points = Array2::zeros((columns[0].1.len(), width));
    for &(column, values) in columns {
        points.column_mut(column).assign(&ArrayView1::from(values));
    }
    build_term_collection_design(points.view(), &fit.resolvedspec)
        .expect("rebuild the design at new points")
        .design
}

/// The fitted linear predictor at the rows of `design_at`.
#[track_caller]
pub(crate) fn eta_at(
    fit: &StandardFitResult,
    width: usize,
    columns: &[(usize, &[f64])],
) -> Vec<f64> {
    design_at(fit, width, columns).apply(&fit.fit.beta).to_vec()
}

/// Write named numeric columns to `path` as CSV with a header.
pub(crate) fn write_csv(path: &Path, columns: &[(&str, &[f64])]) {
    let mut writer = csv::Writer::from_path(path).expect("create csv");
    writer.write_record(columns.iter().map(|(name, _)| name)).expect("write csv header");
    for i in 0..columns[0].1.len() {
        writer
            .write_record(columns.iter().map(|(_, values)| values[i].to_string()))
            .expect("write csv row");
    }
    writer.flush().expect("flush csv");
}

/// The numeric column `name` of a CSV file.
#[track_caller]
pub(crate) fn read_column(path: &Path, name: &str) -> Vec<f64> {
    let mut reader = csv::Reader::from_path(path).expect("open csv");
    let headers = reader.headers().expect("csv headers").clone();
    let Some(column) = headers.iter().position(|header| header == name) else {
        panic!("no `{name}` column in {headers:?}");
    };
    let parse = |row: Result<StringRecord, csv::Error>| {
        let row = row.expect("csv row");
        row[column].parse().unwrap_or_else(|e| panic!("`{name}` holds {:?}: {e}", &row[column]))
    };
    reader.records().map(parse).collect()
}

/// `gam fit <data> <formula> <options> --out <model>`, which must succeed.
pub(crate) fn cli_fit(data: &Path, formula: &str, options: &[&str], model: &Path) {
    let mut command = Command::new(gam::gam_binary!());
    command.arg("fit").arg(data).arg(formula).args(options).arg("--out").arg(model);
    run_or_panic(command, &format!("gam fit `{formula}` {options:?}"));
    assert!(model.is_file(), "gam fit `{formula}` wrote no model");
}

/// `gam predict <model> <rows> <options> --out <out>`, which must succeed.
pub(crate) fn cli_predict(model: &Path, rows: &Path, options: &[&str], out: &Path) {
    let mut command = Command::new(gam::gam_binary!());
    command.arg("predict").arg(model).arg(rows).args(options).arg("--out").arg(out);
    run_or_panic(command, &format!("gam predict {options:?}"));
}

pub(crate) const SHAPES: [&str; 4] =
    ["monotone_increasing", "monotone_decreasing", "convex", "concave"];

/// The shape holds up to rounding at the given scale of the curve.
#[track_caller]
pub(crate) fn assert_shape(shape: &str, curve: &[f64], scale: f64) {
    let (order, sign, slack) = match shape {
        "monotone_increasing" => (1, 1.0, 1e-6),
        "monotone_decreasing" => (1, -1.0, 1e-6),
        "convex" => (2, 1.0, 1e-5),
        "concave" => (2, -1.0, 1e-5),
        _ => panic!("unknown shape {shape}"),
    };
    for w in curve.windows(order + 1) {
        let difference = if order == 1 { w[1] - w[0] } else { w[2] - 2.0 * w[1] + w[0] };
        assert!(sign * difference >= -slack * scale.max(1.0), "{shape}: difference {difference:e}");
    }
}

/// The model that the command line and Python save.
pub(crate) fn saved(formula: &str, data: &EncodedDataset, config: &FitConfig) -> FittedModel {
    gam::init_parallelism();
    let payload = fit_formula_to_payload(formula.to_string(), data, config);
    FittedModel::from_payload(payload.unwrap_or_else(|error| panic!("`{formula}`: {error:?}")))
}

/// The rows of `data` as `model` predicts them.
pub(crate) fn prediction_input(model: &FittedModel, data: &EncodedDataset) -> PredictInput {
    let zeros = Array1::zeros(data.values.nrows());
    let headers = model.training_headers.as_ref();
    let (rows, columns) = (data.values.view(), data.column_map());
    build_predict_input_for_model(model, rows, &columns, headers, &zeros, &zeros, false)
        .expect("the prediction input")
}

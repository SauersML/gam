//! Fixtures the whole suite shares: a dataset from columns, a standard fit,
//! and the fitted linear predictor at new points.

#[path = "misc/smooth_truth_scoring.rs"]
pub(crate) mod smooth_truth_scoring;

use csv::StringRecord;
use gam::data::EncodedDataset;
use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::{
    FitConfig, FitResult, StandardFitResult, encode_recordswith_inferred_schema, fit_from_formula,
};
use ndarray::{Array2, ArrayView1};

/// The default configuration with `family` named.
pub(crate) fn config(family: &str) -> FitConfig {
    FitConfig { family: Some(family.to_string()), ..FitConfig::default() }
}

/// A dataset from named numeric columns of equal length.
pub(crate) fn dataset(columns: &[(&str, &[f64])]) -> EncodedDataset {
    let n = columns[0].1.len();
    assert!(columns.iter().all(|(_, values)| values.len() == n), "columns differ in length");
    let headers = columns.iter().map(|(name, _)| name.to_string()).collect();
    let rows = (0..n)
        .map(|i| columns.iter().map(|(_, values)| values[i].to_string()).collect::<StringRecord>())
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode dataset")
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

/// The fitted linear predictor at rows of `width` data columns that hold the
/// given `(column, values)` and are zero elsewhere.
#[track_caller]
pub(crate) fn eta_at(
    fit: &StandardFitResult,
    width: usize,
    columns: &[(usize, &[f64])],
) -> Vec<f64> {
    let mut points = Array2::zeros((columns[0].1.len(), width));
    for &(column, values) in columns {
        points.column_mut(column).assign(&ArrayView1::from(values));
    }
    let design = build_term_collection_design(points.view(), &fit.resolvedspec)
        .expect("rebuild the design at new points");
    design.design.apply(&fit.fit.beta).to_vec()
}

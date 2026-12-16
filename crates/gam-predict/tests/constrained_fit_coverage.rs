//! The smoothing-corrected law of a constrained fit is `N(ĉ, Σ + J·V_ρ·Jᵀ)` truncated once to
//! the constraints (gam#3229). A bound far outside the data's reach is no information, so it may
//! not move a standard error.

use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use gam_predict::{InferenceCovarianceMode, PredictUncertaintyOptions, predict_gamwith_uncertainty};
use gam_test_support::calibration::CalibrationRng;
use ndarray::Array1;

const GROUPS: usize = 30;
const ROWS_PER_GROUP: usize = 5;

/// Thirty group effects of unit standard deviation under unit noise, five rows each.
fn grouped_rows(rng: &mut CalibrationRng) -> EncodedDataset {
    let effects: Vec<f64> = (0..GROUPS).map(|_| rng.standard_normal()).collect();
    let records = (0..GROUPS * ROWS_PER_GROUP)
        .map(|row| {
            let group = row % GROUPS;
            let x = rng.standard_normal();
            let y = 0.5 * x + effects[group] + rng.standard_normal();
            vec![y.to_string(), x.to_string(), format!("g{group:02}")].into()
        })
        .collect();
    encode_recordswith_inferred_schema(["y", "x", "g"].map(String::from).to_vec(), records)
        .expect("encode a simulated dataset")
}

fn fitted(formula: &str, data: &EncodedDataset) -> StandardFitResult {
    let config = FitConfig {
        family: Some("gaussian".to_string()),
        ..FitConfig::default()
    };
    match fit_from_formula(formula, data, &config) {
        Ok(FitResult::Standard(fit)) => fit,
        Ok(_) => panic!("`{formula}` is a standard Gaussian fit"),
        Err(error) => panic!("`{formula}`: {error}"),
    }
}

/// The width of the 95 % interval of the mean at every row the model was fitted to.
fn interval_widths(fit: &StandardFitResult, mode: InferenceCovarianceMode) -> Array1<f64> {
    let design = fit.design.design.clone();
    let offset = Array1::zeros(design.nrows());
    let options = PredictUncertaintyOptions {
        confidence_level: 0.95,
        covariance_mode: mode,
        includeobservation_interval: false,
        ..PredictUncertaintyOptions::default()
    };
    let fit = &fit.fit;
    let family = fit.likelihood_family.clone().expect("the fit names its family");
    let predicted =
        predict_gamwith_uncertainty(design, fit.beta.view(), offset.view(), family, fit, &options)
            .expect("an interval at the fitted rows");
    predicted.mean_upper - predicted.mean_lower
}

/// The two searches for the smoothing strength may stop at slightly different points. With thirty
/// groups of this spread the strength is well determined, and that moves a width by less than the
/// tolerance here.
#[test]
fn a_bound_out_of_reach_moves_no_standard_error() {
    let data = grouped_rows(&mut CalibrationRng::new(0x3229_0001));
    let free = fitted("y ~ linear(x, double_penalty=false) + group(g)", &data);
    let bounded =
        fitted("y ~ linear(x, min=-100, max=100, double_penalty=false) + group(g)", &data);
    let furthest = [
        InferenceCovarianceMode::Conditional,
        InferenceCovarianceMode::SmoothingCorrected,
    ]
    .map(|mode| {
        let ratio = interval_widths(&bounded, mode) / interval_widths(&free, mode);
        let furthest = ratio.iter().fold(0.0_f64, |most, ratio| most.max((ratio - 1.0).abs()));
        eprintln!("[slack bound] {mode:?}: a width changed by up to {furthest:.3e}");
        furthest
    });
    assert!(
        furthest.iter().all(|&change| change <= 1.0e-3),
        "a bound a hundred units away changed an interval's width by {furthest:?}"
    );
}

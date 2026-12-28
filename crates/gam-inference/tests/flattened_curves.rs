//! Weak data often have a straight line at their best smoothing parameter, while most of the smoothing
//! parameters that they allow leave the curve a bend. The posterior mean and its band are averaged over
//! all of them, and once both sat on the line.

use gam_data::encode_recordswith_inferred_schema;
use gam_inference::predict::{
    BandRequest, InferenceCovarianceMode, PosteriorPrediction, RowTerms, predict_gam_posterior,
};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_test_support::rng::TestRng;
use ndarray::{Array1, ArrayView1};

const ROWS: usize = 120;

fn place(row: usize) -> f64 {
    (row as f64 + 0.5) / ROWS as f64
}

/// The curve of `y ~ s(x)` at the rows and its default band.
fn predicted(y: &Array1<f64>) -> PosteriorPrediction {
    predicted_under(y, InferenceCovarianceMode::SmoothingCorrected)
}

/// The curve of `y ~ s(x)` at the rows and its band under `covariance`.
fn predicted_under(y: &Array1<f64>, covariance: InferenceCovarianceMode) -> PosteriorPrediction {
    let records = y
        .indexed_iter()
        .map(|(row, y)| vec![format!("{y:e}"), place(row).to_string()].into())
        .collect();
    let columns = ["y", "x"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(columns, records).expect("a data set");
    let config = FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() };
    let model = match fit_from_formula("y ~ s(x)", &data, &config).expect("a fit") {
        FitResult::Standard(model) => model,
        _ => panic!("a curve is a standard fit"),
    };
    let family = model.fit.likelihood_family.clone().expect("the fit names its family");
    let request = BandRequest { level: 0.95, covariance, observation: false };
    let (design, offset) = (model.design.design.clone(), Array1::zeros(ROWS));
    predict_gam_posterior(design, offset.view(), &family, &model.fit, Some(&request), RowTerms::default())
        .expect("a prediction")
}

/// What the best straight line leaves of a curve.
fn bend(curve: ArrayView1<'_, f64>) -> Array1<f64> {
    let x = Array1::from_shape_fn(ROWS, |row| place(row) - 0.5);
    let level = curve.sum() / ROWS as f64;
    let slope = x.dot(&curve) / x.dot(&x);
    &curve - level - &x * slope
}

fn length(values: &Array1<f64>) -> f64 {
    values.dot(values).sqrt()
}

#[test]
fn a_flattened_curve_keeps_the_bend_that_the_data_allow() {
    let wave = Array1::from_shape_fn(ROWS, |row| (std::f64::consts::TAU * place(row)).sin());
    let direction = bend(wave.view());
    let (mut flattened, mut along) = (0, 0.0);
    for seed in 0..12 {
        let mut rng = TestRng::new(4631 + seed);
        let y = Array1::from_shape_fn(ROWS, |row| 0.3 * wave[row] + rng.normal());
        let found = predicted(&y);
        assert_eq!(found.point_covariance, Some(InferenceCovarianceMode::SmoothingCorrected));
        let band = found.credible.as_ref().expect("its band");
        let middle = 0.5 * (&band.eta_lower + &band.eta_upper);
        assert!(length(&(middle - &found.mean)) < 1e-10 * length(&found.mean));
        // The response may have any unit.
        let other = predicted(&y.mapv(|y| 50.0 + 1e3 * y));
        let gap = length(&(&other.mean - 50.0 - &found.mean * 1e3));
        assert!(gap < 1e-5 * length(&other.mean), "data set {seed}: {gap:e}");
        let (mode, mean) = (bend(found.mean_plugin.view()), bend(found.mean.view()));
        if length(&mode) < 0.02 * length(&direction) {
            flattened += 1;
            assert!(length(&mean) > 2.0 * length(&mode), "data set {seed} kept no bend");
            along += mean.dot(&direction) / length(&direction).powi(2);
        }
    }
    assert!(flattened >= 3, "only {flattened} of 12 data sets have a line at their best strength");
    let along = along / f64::from(flattened);
    assert!(along > 0.02 && along < 0.3, "the flattened curves have {along} of a wave of 0.3");
}

/// A band at the best smoothing parameter lies around the curve there, and the point is that curve
/// too, not the one averaged over the smoothing parameters (gam#4663).
#[test]
fn a_conditional_band_holds_the_curve_at_the_best_smoothing_parameter() {
    let wave = Array1::from_shape_fn(ROWS, |row| (std::f64::consts::TAU * place(row)).sin());
    let mut beside = 0;
    for seed in 0..12 {
        let mut rng = TestRng::new(4663 + seed);
        let y = Array1::from_shape_fn(ROWS, |row| 0.3 * wave[row] + rng.normal());
        let found = predicted_under(&y, InferenceCovarianceMode::Conditional);
        assert_eq!(found.point_covariance, None, "data set {seed}");
        let band = found.credible.as_ref().expect("its band");
        let middle = 0.5 * (&band.eta_lower + &band.eta_upper);
        assert!(length(&(&middle - &found.mean)) < 1e-10 * length(&found.mean), "data set {seed}");
        assert!(length(&(&found.mean - &found.mean_plugin)) < 1e-12 * length(&found.mean));
        let averaged = predicted(&y).mean;
        if length(&(&averaged - &found.mean)) > 1e-3 * length(&found.mean) {
            beside += 1;
        }
    }
    assert!(beside >= 3, "only {beside} of 12 data sets average to another curve");
}

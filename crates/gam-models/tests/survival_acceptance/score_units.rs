//! On a finite latent law the units of a score are a choice of coordinates. The anchor
//! `Σ_k w_k Φ(a + b·u_k) = Φ(q)` does not change under `z → (z − m)/s`, `u_k → (u_k − m)/s`,
//! `b → b·s`, `a → a + b·m`, so a table with the score recorded as `C + D·z` is the same model.
//!
//! A score once reached the solver as recorded, so that at the scale of a real polygenic score
//! its slope was near 2000 and every start of the outer search was off by as much (#3231, #3477).
//! With two scores only the first was mapped, and a saved model with two scores was refused
//! because it held one map (#4331).

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::normal_cdf;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::inference::predict_input::build_predict_input_for_model;
use gam_models::survival::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
    predict_survival,
};
use gam_predict::FittedModelPredictExt;
use gam_test_support::calibration::standard_normal_quantile;
use gam_test_support::rng::TestRng;
use ndarray::Array1;

const N: usize = 500;
const SLOPES: [f64; 2] = [0.9, 0.7];
/// The mean of the first score at `x` is `SHIFT·x`, so its pooled law is not its law at one `x`.
const SHIFT: f64 = 0.6;
/// The spread of a real polygenic score, and a centre away from 0.
const SCALE: f64 = 4.51e-4;
const CENTER: f64 = 1.3e-2;

/// Probit data given `x` and two scores: a label that reads the first score, and a time with
/// censoring that reads both.
fn cohort() -> EncodedDataset {
    let mut rng = TestRng::new(0x3231);
    let residual = 1.0 - SHIFT * SHIFT;
    let of_first = SLOPES[0].powi(2) * residual;
    let rows = (0..N).map(|_| {
        let x = rng.normal();
        let first = SHIFT * x + residual.sqrt() * rng.normal();
        let second = rng.normal();
        let drive = SLOPES[0] * (first - SHIFT * x);
        let label = rng.unit() < normal_cdf((0.5 * x - 0.4) * (1.0 + of_first).sqrt() + drive);
        // The time solves Φ(−η(T)) = u with η(t) = q(t)·√(1 + Var(drive)) + drive.
        let drive = drive + SLOPES[1] * second;
        let spread = (1.0 + of_first + SLOPES[1].powi(2)).sqrt();
        let q = (-standard_normal_quantile(rng.unit()) - drive) / spread;
        let event = ((q + 1.15 - 0.4 * x) / 0.95).exp().clamp(1e-3, 1e3);
        let censored = 0.35 + 5.0 * rng.unit();
        let seen = f64::from(event <= censored);
        let row = [event.min(censored), seen, f64::from(label), x, first, second];
        StringRecord::from(row.map(|value| value.to_string()).to_vec())
    });
    let names = ["time", "event", "label", "x", "z0", "z1"].map(str::to_string).to_vec();
    encode_recordswith_inferred_schema(names, rows.collect()).expect("the cohort")
}

fn predicted_probability(model: &FittedModel, data: &EncodedDataset) -> Array1<f64> {
    let zeros = Array1::zeros(N);
    let input = build_predict_input_for_model(
        model,
        data.values.view(),
        &data.column_map(),
        model.training_headers.as_ref(),
        &zeros,
        &zeros,
        false,
    );
    let predictor = model.predictor().expect("a predictor");
    let predicted = predictor.predict_plugin_response(&input.expect("the prediction input"));
    predicted.expect("the prediction").mean
}

/// The survival of each row at its own time.
fn predicted_survival(model: &FittedModel, data: &EncodedDataset) -> Array1<f64> {
    let zeros = Array1::zeros(N);
    let request = SurvivalPredictRequest {
        model,
        data: data.values.view(),
        col_map: &data.column_map(),
        training_headers: Some(&data.headers),
        primary_offset: &zeros,
        noise_offset: &zeros,
        time_grid: None,
        with_uncertainty: false,
        estimand: SurvivalPredictEstimand::Plugin,
    };
    let predicted = predict_survival(request, SurvivalPredictionCovarianceMode::Conditional);
    predicted.expect("the prediction").survival.column(0).to_owned()
}

fn assert_close(what: &str, one: &Array1<f64>, other: &Array1<f64>, band: f64) {
    assert_eq!(one.len(), other.len(), "{what}");
    for (a, b) in one.iter().zip(other) {
        assert!((a - b).abs() <= band, "{what}: {a} and {b} differ by more than {band:e}");
    }
}

/// Fits the cohort as drawn and with `score` recorded as `CENTER + SCALE·z`. The coefficients,
/// the likelihood and the predictions must agree. Returns both models.
fn assert_unit_free(
    formula: &str,
    config: &FitConfig,
    score: &str,
    predict: fn(&FittedModel, &EncodedDataset) -> Array1<f64>,
) -> [FittedModel; 2] {
    super::initialize_cpu_fitting();
    let drawn = cohort();
    let mut raw = drawn.clone();
    let column = drawn.column_map()[score];
    raw.values.column_mut(column).mapv_inplace(|z| CENTER + SCALE * z);

    let results = [&drawn, &raw].map(|data| {
        let payload = fit_formula_to_payload(formula.to_string(), data, config);
        let model = FittedModel::from_payload(payload.unwrap_or_else(|e| panic!("{formula}: {e}")));
        let fit = model.fit_result.as_ref().expect("a fitted state");
        let beta: Array1<f64> = fit.blocks.iter().flat_map(|block| block.beta.to_vec()).collect();
        let likelihood = Array1::from_elem(1, fit.log_likelihood);
        let predicted = predict(&model, data);
        (model, beta, likelihood, predicted)
    });
    let [(drawn, beta, likelihood, predicted), (raw, raw_beta, raw_likelihood, raw_predicted)] =
        results;
    // The scores differ by the rounding of their standardization, and the inner solver stops at a
    // gradient that the outer criterion sees in second order only: hence the square root.
    let band = f64::EPSILON.sqrt();
    let largest = |values: &Array1<f64>| values.iter().fold(1.0_f64, |most, v| most.max(v.abs()));
    assert_close("coefficients", &beta, &raw_beta, band * largest(&beta));
    assert_close("log-likelihoods", &likelihood, &raw_likelihood, band * largest(&likelihood));
    assert_close("predictions", &predicted, &raw_predicted, band);
    [drawn, raw]
}

/// The saved map of the only or first score: its mean and standard deviation.
fn score_map(model: &FittedModel) -> (f64, f64) {
    let map = model.latent_z_normalization.as_ref().expect("a saved score map");
    (map.mean, map.sd)
}

/// The saved units follow the recording up to the rounding of two sums over the rows.
fn assert_units_follow(drawn: (f64, f64), raw: (f64, f64)) {
    let rounding = N as f64 * f64::EPSILON;
    let mean_gap = raw.0 - (CENTER + SCALE * drawn.0);
    assert!(mean_gap.abs() <= rounding * (CENTER + SCALE), "means {} and {}", drawn.0, raw.0);
    let ratio = raw.1 / (SCALE * drawn.1);
    assert!((ratio - 1.0).abs() <= rounding, "deviations {} and {}", drawn.1, raw.1);
}

fn label_config(law: &str) -> FitConfig {
    FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some("z0".to_string()),
        slope_formula: Some("1".to_string()),
        latent_measure: Some(law.to_string()),
        ..FitConfig::default()
    }
}

fn survival_config(slope: &str) -> FitConfig {
    FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z0".to_string()),
        slope_formula: Some(slope.to_string()),
        time_num_internal_knots: 3,
        latent_measure: Some("global-empirical".to_string()),
        ..FitConfig::default()
    }
}

#[test]
fn a_label_fit_on_the_pooled_law_does_not_depend_on_the_units_3231() {
    let config = label_config("global-empirical");
    let models = assert_unit_free("label ~ x", &config, "z0", predicted_probability);
    let [drawn, raw] = models.each_ref().map(score_map);
    assert_units_follow(drawn, raw);
}

/// Here the residual of the score is standardized at each `x`, which already removes the units.
#[test]
fn a_label_fit_on_the_law_at_each_x_does_not_depend_on_the_units_3231() {
    let config = label_config("conditional-location-scale");
    let models = assert_unit_free("label ~ x", &config, "z0", predicted_probability);
    assert_eq!(models.each_ref().map(score_map), [(0.0, 1.0); 2]);
}

#[test]
fn a_survival_fit_does_not_depend_on_the_units_of_its_score_3477() {
    let formula = "Surv(time, event) ~ x";
    let models = assert_unit_free(formula, &survival_config("1"), "z0", predicted_survival);
    let [drawn, raw] = models.each_ref().map(score_map);
    assert_units_follow(drawn, raw);
}

#[test]
fn a_survival_fit_does_not_depend_on_the_units_of_its_second_score_4331() {
    let formula = "Surv(time, event) ~ x";
    let config = survival_config("slope(z0, 1) + slope(z1, 1)");
    let models = assert_unit_free(formula, &config, "z1", predicted_survival);
    let [drawn, raw] = models.each_ref().map(|model| {
        let law = model.survival_marginal_slope_joint_latent_law.as_ref().expect("a joint law");
        let maps = [0, 1].map(|score| (law.score_location[score], law.score_scale[score]));
        // A reader of one score sees the map of the first.
        assert_eq!(score_map(model), maps[0]);
        maps
    });
    assert_eq!(drawn[0], raw[0], "the first score is the same in both tables");
    assert_units_follow(drawn[1], raw[1]);
}

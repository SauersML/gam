//! `timewiggle(...)` bends the fitted baseline of a transformation or Weibull
//! survival fit away from its parametric target.
//!
//! The likelihood once read zero columns for the wiggle while prediction read the
//! real ones, so the term never moved the fit.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::utils::splitmix64;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::{FittedModel, FittedModelPayload};
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::survival::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
    predict_survival,
};
use ndarray::{Array1, Array2};

const N: usize = 1_500;
const CHANGE: f64 = 2.0;
const EARLY_HAZARD: f64 = 0.1;
const LATE_HAZARD: f64 = 1.0;
const GRID: [f64; 4] = [1.0, 2.0, 2.5, 3.0];

/// A hazard of 0.1 up to time 2 and 1.0 after it, which no Weibull has.
fn true_survival(t: f64) -> f64 {
    (-(EARLY_HAZARD * t.min(CHANGE) + LATE_HAZARD * (t - CHANGE).max(0.0))).exp()
}

/// Rows from that hazard, censored uniformly, with an `x` that has no effect.
/// With `causes == 2` every event is given one of two causes at random.
fn cohort(causes: u8) -> EncodedDataset {
    let mut state = 0x71AE_0000_0009_u64;
    let mut unit = move || ((splitmix64(&mut state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let rows = (0..N)
        .map(|_| {
            let x = 2.0 * unit() - 1.0;
            let mass = -unit().ln();
            let early = EARLY_HAZARD * CHANGE;
            let event_time = if mass <= early {
                mass / EARLY_HAZARD
            } else {
                CHANGE + (mass - early) / LATE_HAZARD
            };
            let censor = 0.5 + 5.0 * unit();
            let cause = 1 + u8::from(causes == 2 && unit() < 0.5);
            StringRecord::from(vec![
                event_time.min(censor).to_string(),
                if event_time <= censor { cause } else { 0 }.to_string(),
                x.to_string(),
            ])
        })
        .collect();
    let headers = ["time", "event", "x"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, rows).expect("encode the change-point cohort")
}

fn fit(data: &EncodedDataset, likelihood: &str, formula: &str) -> FittedModelPayload {
    super::initialize_cpu_fitting();
    let config = FitConfig {
        survival_likelihood: Some(likelihood.to_string()),
        baseline_target: "weibull".to_string(),
        ..FitConfig::default()
    };
    fit_formula_to_payload(formula.to_string(), data, &config)
        .unwrap_or_else(|error| panic!("{likelihood} fit of `{formula}` failed: {error}"))
}

fn log_likelihood(payload: &FittedModelPayload) -> f64 {
    payload.fit_result.as_ref().expect("a saved unified fit").log_likelihood
}

fn survival_on_grid(payload: FittedModelPayload, data: &EncodedDataset) -> Array2<f64> {
    let model = FittedModel::from_payload(payload);
    let zeros = Array1::<f64>::zeros(data.values.nrows());
    predict_survival(
        SurvivalPredictRequest {
            model: &model,
            data: data.values.view(),
            col_map: &data.column_map(),
            training_headers: Some(&data.headers),
            primary_offset: &zeros,
            noise_offset: &zeros,
            time_grid: Some(&GRID),
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
        },
        SurvivalPredictionCovarianceMode::Conditional,
    )
    .expect("predict the fitted survival")
    .survival
}

/// The largest gap to the true survival over every row and grid time.
fn worst_gap(survival: &Array2<f64>) -> f64 {
    survival
        .indexed_iter()
        .map(|((_, j), s)| (s - true_survival(GRID[j])).abs())
        .fold(0.0, f64::max)
}

const PLAIN: &str = "Surv(time, event) ~ x";
const WIGGLED: &str = "Surv(time, event) ~ x + timewiggle(internal_knots=6)";

#[test]
fn a_time_wiggle_recovers_a_hazard_no_weibull_has() {
    let data = cohort(1);
    let weibull = fit(&data, "weibull", PLAIN);
    let plain_log_likelihood = log_likelihood(&weibull);
    let plain_gap = worst_gap(&survival_on_grid(weibull, &data));
    for likelihood in ["weibull", "transformation"] {
        let wiggled = fit(&data, likelihood, WIGGLED);
        let gain = log_likelihood(&wiggled) - plain_log_likelihood;
        let wiggle = wiggled.beta_baseline_timewiggle.clone().expect("saved wiggle coefficients");
        assert!(wiggle.iter().all(|b| *b >= 0.0), "{likelihood}: {wiggle:?}");
        let gap = worst_gap(&survival_on_grid(wiggled, &data));
        eprintln!(
            "[timewiggle] {likelihood}: log-likelihood gain {gain:.2}, worst survival gap \
             {gap:.4} against {plain_gap:.4} without the wiggle, coefficients {wiggle:?}"
        );
        assert!(gain > 10.0, "{likelihood}: the wiggle gained {gain:.3} in log-likelihood");
        assert!(gap < 0.5 * plain_gap, "{likelihood}: {gap:.4} against {plain_gap:.4}");
    }
}

#[test]
fn every_cause_gets_its_own_time_wiggle() {
    let data = cohort(2);
    let gain = log_likelihood(&fit(&data, "transformation", WIGGLED))
        - log_likelihood(&fit(&data, "weibull", PLAIN));
    eprintln!("[timewiggle] two causes: log-likelihood gain {gain:.2}");
    assert!(gain > 10.0, "the wiggles gained {gain:.3} in log-likelihood");
}

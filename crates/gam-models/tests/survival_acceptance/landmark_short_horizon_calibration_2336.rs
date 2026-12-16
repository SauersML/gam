//! A landmarked cohort: every row enters at time 0, most are followed for more than a year, events are
//! rare and the score has a weak effect. The marginal-slope model once predicted a risk of 1.5 % in one
//! year where 3.3 % was observed. Its baseline kept the shape of its start, and each row was
//! conditioned on a survival below 1 at its entry, which put 3 % of the risk at time 0.
//!
//! The hazards are proportional, so none of the models holds the truth exactly.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::normal_cdf;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::survival::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
    predict_survival,
};
use gam_test_support::rng::TestRng;
use ndarray::{Array1, Array2, Axis};
use std::collections::HashMap;

const N: usize = 4_000;
const FORMULA: &str = "Surv(entry, exit, event) ~ age0 + sex";
/// Times on the way to the origin, 1e-9 being the smallest that is allowed, and three horizons.
const TIMES: [f64; 9] = [1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.5, 1.0, 3.0];

struct Cohort {
    data: EncodedDataset,
    /// The time of each row and whether an event ended it, in the order of the times.
    exits: Vec<(f64, bool)>,
}

fn cohort(entry: f64) -> Cohort {
    let mut rng = TestRng::new(0x2336_0000_0001);
    let people: Vec<[f64; 3]> = (0..N)
        .map(|_| [18.0 + 62.0 * rng.unit(), f64::from(rng.unit() < 0.5), rng.normal()])
        .collect();
    let scores: Array1<f64> = people.iter().map(|person| person[2]).collect();
    let (mean, sd) = (scores.sum() / N as f64, scores.std(0.0));
    let mut exits = Vec::with_capacity(N);
    let records = people.iter().map(|&[age, sex, score]| {
        let score = (score - mean) / sd;
        let hazard = 0.032 * (0.025 * (age - 50.0) + 0.15 * sex + 0.12 * score).exp();
        let event = -rng.unit().ln() / hazard;
        let censored = (0.05 + 5.45 * rng.unit()).min(-rng.unit().ln() / 0.04);
        let time = event.min(censored);
        exits.push((time, event <= censored));
        let row = [entry, entry + time, f64::from(event <= censored), age, sex, score];
        StringRecord::from(row.map(|value| value.to_string()).to_vec())
    });
    let records = records.collect();
    let headers = ["entry", "exit", "event", "age0", "sex", "z"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, records).expect("a table");
    exits.sort_by(|one, other| one.0.total_cmp(&other.0));
    Cohort { data, exits }
}

impl Cohort {
    /// The share with an event by the horizon, each event weighted for the censoring before it, and
    /// the number of these events.
    fn observed(&self, horizon: f64) -> (f64, f64) {
        let (mut uncensored, mut share, mut events) = (1.0, 0.0, 0.0);
        let by_then = self.exits.iter().take_while(|exit| exit.0 <= horizon);
        for (before, (_, event)) in by_then.enumerate() {
            if *event {
                share += 1.0 / uncensored;
                events += 1.0;
            } else {
                uncensored *= 1.0 - 1.0 / (N - before) as f64;
            }
        }
        (share / N as f64, events)
    }

    /// The cumulative hazard of each row at the times.
    fn hazards(&self, model: &FittedModel, times: &[f64]) -> Array2<f64> {
        let names = self.data.headers.iter().cloned();
        let columns: HashMap<String, usize> = names.zip(0..).collect();
        let zeros = Array1::zeros(N);
        let request = SurvivalPredictRequest {
            model,
            data: self.data.values.view(),
            col_map: &columns,
            training_headers: Some(&self.data.headers),
            primary_offset: &zeros,
            noise_offset: &zeros,
            time_grid: Some(times),
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
        };
        let predicted = predict_survival(request, SurvivalPredictionCovarianceMode::Conditional);
        predicted.map_err(|error| error.to_string()).expect("a prediction").cumulative_hazard
    }
}

fn install() {
    super::joint_latent_law_2929::install();
}

fn marginal_slope() -> FitConfig {
    FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        frozen_score: true,
        slope_formula: Some("1".to_string()),
        time_num_internal_knots: 6,
        ..FitConfig::default()
    }
}

/// The quantile of a probability far below the rounding of 1.
fn lower_quantile(p: f64) -> f64 {
    let (mut low, mut high) = (-40.0, 40.0);
    for _ in 0..64 {
        let middle = 0.5 * (low + high);
        if normal_cdf(middle) < p { low = middle } else { high = middle }
    }
    0.5 * (low + high)
}

/// The predicted risks at the three horizons, after a check of them and of the times near 0.
fn checked_risks(name: &str, cohort: &Cohort, config: &FitConfig) -> [f64; 3] {
    let payload = fit_formula_to_payload(FORMULA.to_string(), &cohort.data, config)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let probit = config.survival_likelihood.as_deref() == Some("marginal-slope");
    let hazards = cohort.hazards(&FittedModel::from_payload(payload), &TIMES);
    let mean = |f: &dyn Fn(f64) -> f64| hazards.mapv(f).sum_axis(Axis(0)) / N as f64;
    let survival = mean(&|hazard| (-hazard).exp());
    let index = mean(&|hazard| {
        if probit { lower_quantile(-(-hazard).exp_m1()) } else { hazard.ln() }
    });
    let risks = mean(&|hazard| -(-hazard).exp_m1());
    eprintln!("{name}: risks {risks:.6}, index {index:.6}");

    // Within three standard errors of the number of events.
    for (time, risk) in TIMES.iter().zip(&risks).skip(6) {
        let (observed, events) = cohort.observed(*time);
        let gap = (risk / observed - 1.0).abs();
        assert!(gap <= 3.0 / events.sqrt(), "{name}: {risk} by {time}, {observed} observed");
    }
    // The survival starts at 1, so an entry just after 0 is like one at 0.
    assert!(survival[1] >= 1.0 - 1e-6, "{name}: a survival of {} at 1e-6", survival[1]);
    let total = hazards.sum_axis(Axis(0));
    for (what, values) in [("hazard", &total), ("index", &index)] {
        let grows = values.iter().zip(values.iter().skip(1)).all(|(one, next)| one < next);
        assert!(grows, "{name}: the {what} does not fall toward 0: {values}");
    }
    assert!(total[0] >= 0.0, "{name}: a hazard of {}", total[0]);
    // Before the first exit the index is a line in the logarithm of the time.
    let decades = (index[1] - index[0]) / (index[2] - index[1]);
    assert!((decades - 1.5).abs() <= 1e-6, "{name}: {decades} for three decades over two");
    [6, 7, 8].map(|column| risks[column])
}

#[test]
fn landmark_marginal_slope_is_calibrated_at_short_horizons_and_continuous_at_origin_2336() {
    install();
    let cohort = cohort(0.0);
    let default = checked_risks("default anchor", &cohort, &marginal_slope());
    let config = FitConfig { survival_time_anchor: Some(0.0), ..marginal_slope() };
    let origin = checked_risks("anchor at 0", &cohort, &config);
    // The anchor only centres the basis of the time.
    for (one, other) in default.iter().zip(origin) {
        assert!((one / other - 1.0).abs() <= 0.02, "the anchor moves {other} to {one}");
    }
}

#[test]
fn landmark_transformation_reference_is_calibrated_at_short_horizons_2336() {
    install();
    let config = FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        time_num_internal_knots: 6,
        ..FitConfig::default()
    };
    checked_risks("transformation", &cohort(0.0), &config);
}

/// With an entry just after 0 the same fit ends on a boundary, where its posterior is improper and
/// the approximation for a boundary is refused (#979). The model is saved with that reason. It
/// predicts from its coefficients and refuses posterior means.
#[test]
fn landmark_delayed_entry_boundary_mode_is_saved_with_its_decline_2336() {
    install();
    let cohort = cohort(1e-6);
    let payload = fit_formula_to_payload(FORMULA.to_string(), &cohort.data, &marginal_slope())
        .unwrap_or_else(|error| panic!("the fit is not saved: {error}"));
    let fit = payload.fit_result.as_ref().expect("a fit");
    let decline = fit.posterior_moment_decline().expect("a reason");
    let summary = decline.summary();
    assert!(summary.contains("no boundary-mode approximation"), "{summary}");
    let refusal = decline.boundary_approximation_refusal.as_ref().expect("a refusal");
    let certificate = refusal.certificate.as_ref().expect("a certificate");
    let range = certificate.tolerance..=1.0;
    let mass = certificate.overturn_tail_mass;
    assert!(mass != certificate.tolerance && range.contains(&mass), "{mass} in {range:?}");
    assert!(refusal.reason.contains("not certified"), "{refusal}");
    assert!(fit.require_posterior_mean("survival posterior mean").is_err());
    let hazards = cohort.hazards(&FittedModel::from_payload(payload), &TIMES[6..]);
    assert!(hazards.iter().all(|hazard| hazard.is_finite() && *hazard >= 0.0));
}

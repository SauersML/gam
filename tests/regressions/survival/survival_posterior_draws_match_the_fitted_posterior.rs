//! Posterior draws of a saved survival fit come from the posterior it was fitted
//! to: its prior weights, offset, delayed entry and centred time basis, inside
//! the cone its time coefficients are held on.
//!
//! An intercept-only Weibull model has a posterior known to one integral. With
//! `c = ln t − ln t_anchor`, events `d`, weights `w` and offsets `o`,
//!
//! ```text
//! log π(k, α | y) = Σ w d (α + o + k c + ln k) − e^α G(k),
//! G(k) = Σ w e^o (e^{k c_exit} − e^{k c_entry}).
//! ```
//!
//! So `e^α G(k) | k ~ Gamma(D, 1)` with `D = Σ w d`, and the marginal density of
//! the shape is `∝ k^D exp(k Σ w d c_exit) G(k)^{−D}`.

use csv::StringRecord;
use gam::inference::data::EncodedDataset;
use gam::inference::model::FittedModel;
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::sample::{PosteriorSampler, PosteriorSamples, SamplingConfig, sample_saved_model};
use gam::{FitConfig, encode_recordswith_inferred_schema, init_parallelism};
use statrs::function::gamma::digamma;

struct Row {
    entry: f64,
    exit: f64,
    event: f64,
    weight: f64,
    offset: f64,
    x: f64,
}

/// Right-censored Weibull times whose rate depends on `x` and on the offset,
/// observed from time zero or from a delayed entry.
fn rows(n: usize, delayed_entry: bool) -> Vec<Row> {
    let mut state: u64 = 0x5EED_0F5E_7E57;
    let mut uniform = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|i| {
            let x = 2.0 * uniform() - 1.0;
            let offset = 0.8 * uniform();
            let entry = if delayed_entry { 0.2 + uniform() } else { 0.0 };
            let shape = 1.4;
            let rate = 0.4 * (0.5 * x + offset).exp();
            // The time to event given survival to entry.
            let time = (entry.powf(shape) - uniform().ln() / rate).powf(shape.recip());
            let censored = entry + 4.0 * uniform();
            Row {
                entry,
                exit: time.min(censored),
                event: f64::from(u8::from(time <= censored)),
                weight: [0.5, 1.0, 2.5][i % 3],
                offset,
                x,
            }
        })
        .collect()
}

fn encode(rows: &[Row]) -> EncodedDataset {
    let headers = ["entry", "exit", "event", "w", "off", "x"].map(String::from);
    let records = rows
        .iter()
        .map(|r| {
            let fields = [r.entry, r.exit, r.event, r.weight, r.offset, r.x];
            StringRecord::from(fields.map(|v| format!("{v:.17e}")).to_vec())
        })
        .collect();
    encode_recordswith_inferred_schema(headers.to_vec(), records).expect("encode survival rows")
}

fn fit(formula: &str, likelihood: &str, dataset: &EncodedDataset) -> FittedModel {
    let config = FitConfig {
        survival_likelihood: Some(likelihood.to_string()),
        weight_column: Some("w".to_string()),
        offset_column: Some("off".to_string()),
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload(formula.to_string(), dataset, &config)
        .unwrap_or_else(|error| panic!("fit {formula} as {likelihood}: {error}"));
    FittedModel::from_payload(payload)
}

fn anchor(model: &FittedModel) -> f64 {
    let anchor = model
        .payload()
        .survival_time_anchor
        .expect("a saved survival fit carries its anchor");
    assert!(
        anchor.ln().abs() > 0.1,
        "at the anchor {anchor} an uncentred time basis would go unnoticed"
    );
    anchor
}

/// Mean and standard deviation of the shape `k` and of the intercept `α`, where the events are
/// those of type `code`.
fn exact_weibull(rows: &[Row], anchor: f64, code: f64) -> [(f64, f64); 2] {
    let of_type = || rows.iter().filter(|r| r.event == code);
    let events: f64 = of_type().map(|r| r.weight).sum();
    let slope: f64 = of_type().map(|r| r.weight * (r.exit / anchor).ln()).sum();
    let log_exposure = |k: f64| {
        rows.iter()
            .map(|r| {
                r.weight
                    * r.offset.exp()
                    * ((r.exit / anchor).powf(k) - (r.entry / anchor).powf(k))
            })
            .sum::<f64>()
            .ln()
    };
    let nodes: Vec<(f64, f64, f64)> = (1..=20_000)
        .map(|i| {
            let k = i as f64 * 5e-4;
            let log_g = log_exposure(k);
            (k, log_g, events * k.ln() + slope * k - events * log_g)
        })
        .collect();
    let peak = nodes.iter().fold(f64::NEG_INFINITY, |m, node| m.max(node.2));
    let expect = |f: &dyn Fn(f64, f64) -> f64| {
        let (mut total, mut mass) = (0.0, 0.0);
        for &(k, log_g, log_density) in &nodes {
            let weight = (log_density - peak).exp();
            total += weight * f(k, log_g);
            mass += weight;
        }
        total / mass
    };
    let last = nodes.last().expect("nodes").2;
    assert!(last - peak < -40.0, "the shape grid must hold the whole posterior");
    // Var log Gamma(D, 1) = ψ′(D), here by a central difference of ψ.
    let trigamma = (digamma(events + 1e-3) - digamma(events - 1e-3)) / 2e-3;
    let shape = expect(&|k, _| k);
    let intercept = expect(&|_, log_g| digamma(events) - log_g);
    [
        (shape, expect(&|k, _| (k - shape).powi(2)).sqrt()),
        (
            intercept,
            (trigamma + expect(&|_, log_g| (digamma(events) - log_g - intercept).powi(2))).sqrt(),
        ),
    ]
}

fn draw(model: &FittedModel, dataset: &EncodedDataset, n_samples: usize, seed: u64) -> PosteriorSamples {
    let draws = sample_saved_model(
        model,
        dataset.values.view(),
        &dataset.column_map(),
        Some(&dataset.headers),
        &SamplingConfig { n_samples, seed },
    )
    .expect("sample the survival posterior");
    assert!(matches!(draws.sampler, PosteriorSampler::ReflectiveHmc { .. }));
    assert!(draws.converged, "rhat {}, ess {}", draws.rhat, draws.ess);
    draws
}

fn assert_moments(draws: &PosteriorSamples, exact: &[(f64, f64)]) {
    assert_eq!(draws.samples.ncols(), exact.len());
    let error = 5.0 / draws.ess.sqrt();
    assert!(error < 0.15, "ess {} is too small to compare", draws.ess);
    for (j, &(mean, sd)) in exact.iter().enumerate() {
        let (got_mean, got_sd) = (draws.posterior_mean[j], draws.posterior_std[j]);
        println!("coefficient {j}: mean {got_mean} exact {mean}; sd {got_sd} exact {sd}");
        assert!(
            (got_mean - mean).abs() < error * sd,
            "coefficient {j}: mean {got_mean} against {mean} (sd {sd}, ess {})",
            draws.ess
        );
        assert!(
            (got_sd / sd - 1.0).abs() < error,
            "coefficient {j}: sd {got_sd} against {sd} (ess {})",
            draws.ess
        );
    }
}

#[test]
fn weibull_draws_match_the_posterior_integrated_by_quadrature() {
    init_parallelism();
    let rows = rows(60, true);
    let dataset = encode(&rows);
    let model = fit("Surv(entry, exit, event) ~ 1", "weibull", &dataset);
    let exact = exact_weibull(&rows, anchor(&model), 1.0);
    assert_moments(&draw(&model, &dataset, 4000, 11), &exact);
}

/// Every type of event has the posterior of a model of its own, in which the other types are
/// censored, and no draw of the one says anything about the other.
#[test]
fn weibull_draws_of_two_event_types_match_the_posterior_of_each() {
    init_parallelism();
    let mut rows = rows(60, true);
    for row in rows.iter_mut().step_by(2) {
        row.event *= 2.0;
    }
    let dataset = encode(&rows);
    let model = fit("Surv(entry, exit, event) ~ 1", "weibull", &dataset);
    let anchor = anchor(&model);
    let exact = [1.0, 2.0].map(|code| exact_weibull(&rows, anchor, code)).concat();
    let draws = draw(&model, &dataset, 4000, 14);
    assert_moments(&draws, &exact);
    let deviations = &draws.samples - &draws.posterior_mean;
    for (one, other) in [(0, 2), (0, 3), (1, 2), (1, 3)] {
        let covariance = (&deviations.column(one) * &deviations.column(other)).mean();
        let scale = draws.posterior_std[one] * draws.posterior_std[other];
        let correlation = covariance.expect("draws") / scale;
        assert!(
            correlation.abs() < 5.0 / draws.ess.sqrt(),
            "coefficients {one} and {other} of two types correlate by {correlation}"
        );
    }
}

#[test]
fn royston_parmar_draws_stay_in_the_fitted_cone() {
    init_parallelism();
    let dataset = encode(&rows(300, false));
    let model = fit("Surv(entry, exit, event) ~ x", "transformation", &dataset);
    let fit = model.unified().expect("a saved fit").clone();
    let covariates = 2; // the intercept and x
    let time_columns = fit.beta.len() - covariates;
    let draws = draw(&model, &dataset, 1000, 12);
    let lowest = draws
        .samples
        .slice(ndarray::s![.., ..time_columns])
        .iter()
        .fold(f64::INFINITY, |low, &value| low.min(value));
    assert!(lowest >= -1e-9, "a time coefficient was drawn at {lowest}");
    // The fit publishes the mean of the Gaussian approximation on the same cone.
    for j in 0..fit.beta.len() {
        let gap = (draws.posterior_mean[j] - fit.beta[j]).abs();
        assert!(
            gap < draws.posterior_std[j],
            "coefficient {j}: draw mean {} against the published {} (sd {})",
            draws.posterior_mean[j],
            fit.beta[j],
            draws.posterior_std[j]
        );
    }
    let again = draw(&model, &dataset, 1000, 12);
    assert_eq!(again.samples, draws.samples, "a seed must reproduce its draws");
}

#[test]
fn competing_risks_draws_stay_in_the_fitted_cone() {
    init_parallelism();
    let mut rows = rows(300, false);
    for (i, row) in rows.iter_mut().enumerate() {
        if row.event > 0.0 && i % 3 == 0 {
            row.event = 2.0;
        }
    }
    let dataset = encode(&rows);
    let model = fit("Surv(entry, exit, event) ~ x", "transformation", &dataset);
    let coefficients = model.unified().expect("a saved fit").beta.len();
    let per_cause = coefficients / 2;
    let draws = draw(&model, &dataset, 500, 13);
    assert_eq!(draws.samples.ncols(), coefficients);
    for cause in 0..2 {
        let start = cause * per_cause;
        let lowest = draws
            .samples
            .slice(ndarray::s![.., start..start + per_cause - 2])
            .iter()
            .fold(f64::INFINITY, |low, &value| low.min(value));
        assert!(
            lowest >= -1e-9,
            "cause {}: a time coefficient was drawn at {lowest}",
            cause + 1
        );
    }
}

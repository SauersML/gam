//! A saved survival marginal-slope model has to predict the function it was
//! fitted with: at the training rows, the log density `log h + log S` of an
//! event and `log S` of a censored row add up to the fit's own log-likelihood.
//!
//! With a score warp or a link deviation, the fit reads a flexible basis at the
//! row's argument and at the nodes of the calibration integral. Its training
//! design used to carry a per-row projection onto the other blocks as well;
//! prediction subtracted that projection, the likelihood never had.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::utils::splitmix64;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_test_support::rng::TestRng;

const N: usize = 120;

fn next_unit(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
}

fn next_gauss(state: &mut u64) -> f64 {
    let u1 = next_unit(state).max(f64::MIN_POSITIVE);
    let u2 = next_unit(state);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Rows of `Φ(ε) = S(T)` with a probit index linear in `log t` and `x`. The case's flexible block
/// has an effect to find: a score effect that flattens above zero, or skewed noise, which bends
/// the link.
fn frame(bent_link: bool) -> EncodedDataset {
    let headers = ["time", "event", "z", "x"].map(str::to_string).to_vec();
    let mut state = 0x3320_0000_5EED_0001;
    let rows = (0..N)
        .map(|_| {
            let (x, z) = (next_gauss(&mut state), next_gauss(&mut state));
            let gauss = next_gauss(&mut state);
            let (noise, score) = if bent_link {
                (((0.5 * gauss).exp() - 1.0) / 0.5, 0.6 * z)
            } else {
                (gauss, if z > 0.0 { 0.2 * z } else { 1.1 * z })
            };
            let event_time = ((-noise + 1.15 - 0.4 * x - score) / 0.95).exp();
            let censoring = 0.35 + 5.0 * next_unit(&mut state);
            let event = u8::from(event_time <= censoring);
            let time = event_time.min(censoring).clamp(1e-3, 1e3);
            StringRecord::from(vec![
                format!("{time:.17e}"),
                event.to_string(),
                format!("{z:.17e}"),
                format!("{x:.17e}"),
            ])
        })
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode the frame")
}

/// The training rows' log-likelihood by the saved model's own predictions.
fn predicted_log_likelihood(model: &FittedModel, data: &EncodedDataset) -> f64 {
    let prediction = super::predict_at_training_rows(model, data);
    let event = data.values.column(data.column_map()["event"]);
    (0..data.values.nrows())
        .map(|row| {
            let log_survival = prediction.survival[[row, 0]].ln();
            log_survival + event[row] * prediction.hazard[[row, 0]].ln().max(f64::MIN)
        })
        .sum()
}

#[test]
fn flexible_blocks_predict_the_training_log_likelihood() {
    super::initialize_cpu_fitting();
    for (formula, slope, bent_link) in [
        ("Surv(time, event) ~ x", "1 + linkwiggle(internal_knots=2)", false),
        ("Surv(time, event) ~ x + linkwiggle(internal_knots=2)", "1", true),
    ] {
        let data = frame(bent_link);
        let config = FitConfig {
            survival_likelihood: Some("marginal-slope".to_string()),
            z_column: Some("z".to_string()),
            slope_formula: Some(slope.to_string()),
            latent_measure: Some("gaussian".to_string()),
            time_num_internal_knots: 3,
            ..FitConfig::default()
        };
        let label = format!("{formula} | {slope}");
        let model = FittedModel::from_payload(
            fit_formula_to_payload(formula.to_string(), &data, &config)
                .unwrap_or_else(|error| panic!("fit {label}: {error}")),
        );
        let fit = model.fit_result.as_ref().expect("a fitted state");
        let deviation = fit.blocks[3].beta.iter().fold(0.0_f64, |m, b| m.max(b.abs()));
        let predicted = predicted_log_likelihood(&model, &data);
        let gap = predicted - fit.log_likelihood;
        eprintln!(
            "[flex replay] {label}: log-likelihood {:.9}, by prediction {predicted:.9}, \
             gap {gap:.3e}, largest deviation coefficient {deviation:.3e}",
            fit.log_likelihood
        );
        assert!(deviation > 1e-3, "{label}: the flexible block must carry an effect");
        assert!(
            gap.abs() <= 1e-6 * N as f64,
            "{label}: prediction must replay the fitted rows, gap {gap:.3e}"
        );
    }
}

/// The mean of the score follows the surface of the main formula, whose length scale is searched. The
/// fit conditions the score on the columns its search starts from and the search moves them, so a
/// model that conditioned it on the columns of the finished surface would predict another function
/// (gam#2768).
#[test]
fn a_searched_length_scale_leaves_the_conditioning_of_the_score_2768() {
    super::initialize_cpu_fitting();
    let n = 400;
    let mut rng = TestRng::new(0x2768_0000_5EED_0001);
    let rows = (0..n)
        .map(|_| {
            let (a, b) = (2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0);
            let (surface, zeta) = ((3.0 * a).sin() * (1.5 * b).cos(), rng.normal());
            let event_time = ((1.15 - rng.normal() - 0.5 * surface - 0.6 * zeta) / 0.95).exp();
            let censoring = 0.35 + 5.0 * rng.unit();
            let time = event_time.min(censoring).clamp(1e-3, 1e3);
            let event = f64::from(event_time <= censoring);
            let row = [time, event, 0.8 * surface + 0.6 * zeta, a, b];
            StringRecord::from(row.map(|value| value.to_string()).to_vec())
        })
        .collect();
    let headers = ["time", "event", "z", "a", "b"].map(str::to_string).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode the frame");
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        latent_measure: Some("conditional-location-scale".to_string()),
        time_num_internal_knots: 3,
        ..FitConfig::default()
    };
    let formula = "Surv(time, event) ~ matern(a, b, centers=12)".to_string();
    let payload = fit_formula_to_payload(formula, &data, &config).expect("a saved model");
    let saved = serde_json::to_string(&payload).expect("the model written");
    let mut model =
        FittedModel::from_payload(serde_json::from_str(&saved).expect("the model read back"));
    let fitted = model.fit_result.as_ref().expect("a fitted state").log_likelihood;
    let gap = predicted_log_likelihood(&model, &data) - fitted;
    assert!(gap.abs() <= 1e-6 * f64::from(n), "the log-likelihood by prediction is off by {gap:.3e}");

    model.latent_conditioning_spec = model.resolved_termspec.clone();
    let gap = predicted_log_likelihood(&model, &data) - fitted;
    assert!(gap.abs() > 1e-3, "the search left the surface where it was: {gap:.3e}");
}

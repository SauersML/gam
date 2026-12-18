//! A saved model predicts with the function that was fitted. So the density of the events and the
//! survival of the other rows, as it predicts them, make up the log-likelihood of the fit.

use super::predict_at_training_rows;
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};
use gam_test_support::rng::TestRng;
use std::f64::consts::FRAC_PI_2;

const ROWS: usize = 180;

/// Lognormal times whose location and spread move with `x`, and whose location moves with `z`.
fn table() -> EncodedDataset {
    let mut rng = TestRng::new(2695);
    let records = (0..ROWS)
        .map(|_| {
            let (x, z) = (4.0 * rng.unit() - 2.0, rng.normal());
            let spread = (0.6 * (FRAC_PI_2 * x).cos()).exp();
            let time = ((FRAC_PI_2 * x).sin() - 0.4 * z + spread * rng.normal()).exp();
            let end = (0.4 + 3.6 * rng.unit()).exp();
            let row = [time.min(end), f64::from(time <= end), x, z];
            StringRecord::from(row.map(|value| value.to_string()).to_vec())
        })
        .collect();
    let names = ["time", "event", "x", "z"].map(str::to_string).to_vec();
    encode_recordswith_inferred_schema(names, records).expect("a table")
}

/// The rows of a location-scale fit were once conditioned on surviving to a start at zero, which
/// put its predictions 155 to 215 below its own fit.
#[test]
fn a_saved_model_predicts_the_likelihood_of_its_fit_2695() {
    super::install();
    let data = table();
    let of_kind = |kind: &str| FitConfig {
        survival_likelihood: Some(kind.to_string()),
        ..FitConfig::default()
    };
    let location = |law: &str, spread: Option<&str>| FitConfig {
        survival_distribution: law.to_string(),
        noise_formula: spread.map(str::to_string),
        ..of_kind("location-scale")
    };
    let slope = FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        ..of_kind("marginal-slope")
    };
    let frailty = FitConfig {
        baseline_target: "weibull".to_string(),
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma: 0.5 },
            loading: HazardLoading::Full,
        },
        ..of_kind("latent")
    };
    let gompertz =
        FitConfig { baseline_target: "gompertz".to_string(), ..of_kind("transformation") };
    let mut wrong = Vec::new();
    for (what, config) in [
        ("a free baseline", of_kind("transformation")),
        ("beside a Gompertz baseline", gompertz),
        ("Weibull", of_kind("weibull")),
        ("a normal location", location("gaussian", None)),
        ("a normal location and spread", location("gaussian", Some("s(x, k=8)"))),
        ("a logistic location and spread", location("logistic", Some("s(x, k=8)"))),
        ("a Gumbel location and spread", location("gumbel", Some("s(x, k=8)"))),
        ("a score", slope),
        ("a frailty", frailty),
    ] {
        let formula = "Surv(time, event) ~ s(x, k=8)".to_string();
        let model = match fit_formula_to_payload(formula, &data, &config) {
            Ok(model) => model,
            Err(error) => {
                wrong.push(format!("{what}: {error}"));
                continue;
            }
        };
        let fitted = model.fit_result.as_ref().expect("a fit").log_likelihood;
        let saved = serde_json::to_string(&model).expect("a saved model");
        let model = FittedModel::from_payload(serde_json::from_str(&saved).expect("read back"));
        let predicted = predict_at_training_rows(&model, &data);
        let (mut sum, mut size) = (0.0, ROWS as f64);
        for row in 0..ROWS {
            let survival = predicted.survival[[row, 0]].ln();
            let event = data.values[[row, 1]] == 1.0;
            let hazard = if event { predicted.hazard[[row, 0]].ln() } else { 0.0 };
            sum += survival + hazard;
            size += survival.abs() + hazard.abs();
        }
        let gap = sum - fitted;
        eprintln!("{what}: {fitted:.6}, and {gap:.1e} more by its predictions");
        // The rounding of a few hundred operations on each of the terms.
        if gap.is_nan() || gap.abs() > 5e-14 * size {
            wrong.push(format!("{what}: {fitted} as fitted and {sum} as predicted"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

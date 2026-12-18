//! A saved model is the fit the library returns: its coefficients, its notes and the terms it
//! removed. That each family's saved model predicts what it did before it was saved is tested in
//! `saved_model_round_trip`.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula_with_notes};
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_test_support::rng::TestRng;

/// 200 rows, some of them with the weight 0, which a fit leaves out.
fn table() -> EncodedDataset {
    let mut rng = TestRng::new(0x5A7E_D0F1);
    let headers = ["x", "w", "weight", "y", "time", "event", "cause"];
    let rows = (0..200)
        .map(|row| {
            let (x, w) = (rng.unit(), rng.unit());
            let y = (4.0 * x).sin() + 0.5 * w + (0.2 + 0.3 * x) * rng.normal();
            let death = 20.0 * (-rng.unit().ln() / (0.7 * x).exp()).powf(0.7);
            let censoring = 5.0 + 60.0 * rng.unit();
            let event = f64::from(u8::from(death <= censoring));
            let cause = event * if w > 0.5 { 2.0 } else { 1.0 };
            let weight = if row % 29 == 7 { 0.0 } else { 1.0 };
            let values = [x, w, weight, y, death.min(censoring), event, cause];
            StringRecord::from(values.map(|value| value.to_string()).to_vec())
        })
        .collect();
    encode_recordswith_inferred_schema(headers.map(String::from).to_vec(), rows).expect("a table")
}

fn gaussian() -> FitConfig {
    FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() }
}

/// Fit twice, once to save and once for the library's caller, and compare. The two fits run
/// separately and agree to rounding.
fn saved_and_returned_agree(formula: &str, data: &EncodedDataset, config: &FitConfig) {
    let saved = fit_formula_to_payload(formula.to_string(), data, config)
        .unwrap_or_else(|error| panic!("{formula}, saved: {error}"));
    let returned = fit_from_formula_with_notes(formula, data, config)
        .unwrap_or_else(|error| panic!("{formula}, returned: {error}"));
    assert_eq!(saved.formula, returned.formula);
    assert_eq!(saved.inference_notes, returned.inference_notes.advisories, "{formula}");
    assert_eq!(saved.informational_notes, returned.inference_notes.informational, "{formula}");
    let removed = [&saved.unidentified_scalar_terms, &returned.unidentified_scalar_terms];
    let [one, other] = removed.map(|terms| format!("{terms:?}"));
    assert_eq!(one, other, "{formula}");
    let fit = match &returned.result {
        FitResult::Standard(fit) => &fit.fit,
        FitResult::GaussianLocationScale(fit) => &fit.fit.fit,
        FitResult::SurvivalTransformation(fit) => &fit.fit,
        _ => panic!("{formula} is not one of these fits"),
    };
    let one = &saved.fit_result.as_ref().expect("a saved fit").beta;
    assert_eq!(one.len(), fit.beta.len(), "{formula}");
    let largest = fit.beta.iter().fold(0.0_f64, |top, value| top.max(value.abs()));
    for (one, other) in one.iter().zip(&fit.beta) {
        assert!((one - other).abs() <= 1e-6 * largest, "{formula}: {one}, {other}");
    }
}

#[test]
fn a_saved_model_is_the_fit_the_library_returns() {
    let data = table();
    let weighted = |config: FitConfig| FitConfig {
        weight_column: Some("weight".to_string()),
        ..config
    };
    let survival = FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        ..FitConfig::default()
    };
    let with_noise = FitConfig { noise_formula: Some("1 + x".to_string()), ..gaussian() };
    for (formula, config) in [
        ("y ~ s(x) + s(w)", weighted(gaussian())),
        ("y ~ s(x)", with_noise),
        ("Surv(time, event) ~ x", weighted(survival.clone())),
        ("Surv(time, cause) ~ s(x, k=5)", survival),
    ] {
        saved_and_returned_agree(formula, &data, &config);
    }
}

/// `y ~ .` is saved under the formula it stands for, with the note that says so.
#[test]
fn an_automatic_term_is_saved_as_the_formula_it_stands_for() {
    let full = table();
    let columns = ["x", "w", "y"].map(|name| full.column_map()[name]);
    let rows = full
        .values
        .rows()
        .into_iter()
        .map(|row| StringRecord::from(columns.map(|column| row[column].to_string()).to_vec()))
        .collect();
    let headers = ["x", "w", "y"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("a table");
    saved_and_returned_agree("y ~ .", &data, &gaussian());
    let returned = fit_from_formula_with_notes("y ~ .", &data, &gaussian()).expect("a fit");
    assert_ne!(returned.formula, "y ~ .");
    assert!(!returned.inference_notes.advisories.is_empty());
}

/// The bounded solver and the link-wiggle stage do not read precision priors. Both used
/// to fit without them.
#[test]
fn priors_are_refused_where_the_fit_would_drop_them() {
    let data = table();
    for (formula, model) in [
        ("y ~ bounded(x, min=0, max=1) + w", "gaussian"),
        ("event ~ x + w + linkwiggle(internal_knots=3)", "binomial"),
    ] {
        let config = FitConfig {
            family: Some(model.to_string()),
            penalty_block_gamma_priors: vec![("w".to_string(), 2.0, 1.0)],
            ..FitConfig::default()
        };
        let error = fit_from_formula_with_notes(formula, &data, &config)
            .err()
            .unwrap_or_else(|| panic!("{formula} was fitted without the prior"))
            .to_string();
        assert!(error.contains("precision_hyperpriors"), "{formula}: {error}");
    }
}

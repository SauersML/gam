//! #2937: a survival transformation fit whose smoothing search cannot certify
//! raises the category of the engine error that stopped it.
//!
//! `fit_survival_transformation_model` used to hand back text, and `fit_model`
//! recorded that text as `FitFailure::Unclassified`, so Python raised the bare
//! `FitError`. On main 666558f622 this fixture reported
//! `variant=FitFailure::Unclassified category=Unclassified` with the message
//! "REML smoothing optimization failed to converge: survival transformation
//! smoothing-parameter selection (dim=3): ...". The outer search's
//! `EstimationError` now reaches the boundary whole, so the class names
//! convergence and the message is the engine's.
//!
//! The fixture needs a fit without an optimum. Every event happens to the row
//! with the lowest `x` still at risk, so the likelihood rises for ever as the
//! slope of `x` falls, and only an unpenalized slope lets it. With `s(x, k=8)`,
//! which this test used before, all directions are penalized and the fit has a
//! finite optimum. The pin names the category, the typed variant and the
//! route's own words, not one verdict's text.

use csv::StringRecord;
use gam::{
    FailureCategory, FitConfig, encode_recordswith_inferred_schema, fit_from_formula,
    init_parallelism,
};

/// The first half of the rows, those with the lowest `x`, have their events one
/// after the other in the order of `x`; the others are censored long after.
fn separable_survival_rows(n: usize) -> gam::data::EncodedDataset {
    let headers = vec!["time".to_string(), "event".to_string(), "x".to_string()];
    let rows = (0..n)
        .map(|i| {
            let time = if i < n / 2 {
                1.0 + i as f64 * 0.01
            } else {
                50.0 + i as f64
            };
            let event = u8::from(i < n / 2);
            let x = -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
            StringRecord::from(vec![time.to_string(), event.to_string(), x.to_string()])
        })
        .collect::<Vec<_>>();
    encode_recordswith_inferred_schema(headers, rows).expect("encode the #2937 fixture")
}

#[test]
fn survival_transformation_search_failure_raises_its_category_2937() {
    init_parallelism();
    let data = separable_survival_rows(80);
    let config = FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        ..FitConfig::default()
    };
    let formula = "Surv(time, event) ~ linear(x, double_penalty=false)";
    let error = match fit_from_formula(formula, &data, &config) {
        Ok(_) => panic!("#2937: a likelihood without a maximum must be refused, not fitted"),
        Err(error) => error,
    };
    eprintln!(
        "[#2937] variant={} category={:?} message={error}",
        error.variant_name(),
        error.failure_category()
    );
    assert_eq!(
        error.failure_category(),
        FailureCategory::Convergence,
        "{error}"
    );
    assert!(
        error.variant_name().starts_with("EstimationError::"),
        "the engine error must reach the boundary typed, got {}",
        error.variant_name()
    );
    assert!(
        error.to_string().contains("survival transformation"),
        "the message must stay the engine's: {error}"
    );
}

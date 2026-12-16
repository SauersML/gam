//! #2937: a survival transformation fit whose smoothing search cannot certify
//! raises the category of the engine error that stopped it.
//!
//! `fit_survival_transformation_model` used to hand back text, and `fit_model`
//! recorded that text as `FitFailure::Unclassified`, so Python raised the bare
//! `FitError`. On main 666558f622 this fixture reported
//! `variant=FitFailure::Unclassified category=Unclassified` with the message
//! "REML smoothing optimization failed to converge: survival transformation
//! smoothing-parameter selection (dim=3): ...". The outer search's
//! `EstimationError` now reaches the boundary whole, so the class names where the
//! search stopped and the message is the engine's.
//!
//! The fixture needs a fit without an optimum. Every row has its event, at a time
//! whose logarithm is `x` itself, so a baseline that rises as `c·log t` and a slope
//! `−c` of `x` give all rows the same cumulative hazard. The likelihood then grows
//! as `n·log c` for ever. Neither penalty holds it back: a straight line in `log t`
//! is not rough, and the slope of `x` is not penalized. With `s(x, k=8)`, which this
//! test used before, every direction is penalized and the fit has an optimum. The
//! first point of the search already has no curvature left along that direction, so
//! the search is refused at its start and the category is `StartupSeeds`. The pin
//! names the category, the typed variant and the route's own words, not one
//! verdict's text.

use csv::StringRecord;
use gam::{
    FailureCategory, FitConfig, encode_recordswith_inferred_schema, fit_from_formula,
    init_parallelism,
};

/// Every row has its event at `exp(x)`.
fn rows_without_scatter(n: usize) -> gam::data::EncodedDataset {
    let headers = vec!["time".to_string(), "event".to_string(), "x".to_string()];
    let rows = (0..n)
        .map(|i| {
            let x = -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
            StringRecord::from(vec![x.exp().to_string(), "1".to_string(), x.to_string()])
        })
        .collect::<Vec<_>>();
    encode_recordswith_inferred_schema(headers, rows).expect("encode the #2937 fixture")
}

#[test]
fn survival_transformation_search_failure_raises_its_category_2937() {
    init_parallelism();
    let data = rows_without_scatter(80);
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
        FailureCategory::StartupSeeds,
        "{error}"
    );
    assert_eq!(
        error.variant_name(),
        "EstimationError::StartupSeedsRefused",
        "the engine error must reach the boundary typed"
    );
    assert!(
        error.to_string().contains("survival transformation"),
        "the message must stay the engine's: {error}"
    );
}

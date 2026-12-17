//! #4593: a survival fit of rows that all enter late returns a law where no single fit is best.
//!
//! The likelihood of such rows has only differences of the cumulative hazard. On these six it
//! grows as the baseline stops rising and its level makes up for it, so there is no best fit, and
//! the smoothing search used to refuse the table. The posterior exists all the same, and every
//! fit of such rows now averages over the baseline's total rise.

use csv::StringRecord;
use gam::{FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism};

/// Entry, exit and event.
const ROWS: [(f64, f64, u8); 6] = [
    (10.0, 15.0, 1),
    (20.0, 35.0, 0),
    (40.0, 60.0, 1),
    (80.0, 100.0, 0),
    (120.0, 150.0, 1),
    (160.0, 220.0, 1),
];

#[test]
fn late_entry_without_a_best_fit_returns_the_averaged_law_4593() {
    init_parallelism();
    let headers = ["entry", "exit", "event"].map(String::from).to_vec();
    let rows = ROWS
        .iter()
        .map(|(entry, exit, event)| {
            StringRecord::from(vec![entry.to_string(), exit.to_string(), event.to_string()])
        })
        .collect::<Vec<_>>();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode the six rows");
    let config = FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        time_degree: 2,
        time_num_internal_knots: 4,
        ..FitConfig::default()
    };
    let result = fit_from_formula("Surv(entry, exit, event) ~ 1", &data, &config)
        .unwrap_or_else(|error| panic!("#4593: six late rows with four events have a posterior: {error}"));
    let FitResult::SurvivalTransformation(result) = result else {
        panic!("expected a survival-transformation fit result");
    };
    let fit = &result.fit;
    let rises = &fit.beta.as_slice().expect("contiguous coefficients")[..result.time_base_ncols];
    assert!(rises.iter().all(|&rise| rise >= 0.0), "the baseline never falls: {rises:?}");
    assert!(rises.iter().sum::<f64>() > 0.0, "and its mean rises: {rises:?}");
    let covariance = fit.covariance_conditional.as_ref().expect("the law has a covariance");
    for (coefficient, variance) in covariance.diag().iter().enumerate() {
        assert!(
            variance.is_finite() && *variance > 0.0,
            "coefficient {coefficient} has the variance {variance}"
        );
    }
}

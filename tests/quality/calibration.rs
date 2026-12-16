//! Every uncertainty that a result reports is measured by a named test (#1891).
//!
//! The results are listed field by field: a new field does not compile until this
//! file says which tests compare it with the truth, or that it claims nothing.

use gam::families::multinomial::{MultinomialPredictionIntervals, MultinomialSmoothSignificance};
use gam::families::survival::predict::SurvivalPredictResult;
use gam::terms::inference::smooth_score_test::SmoothTestResult;
use gam_predict::{InferenceCovarianceMode, PredictPosteriorMeanResult, PredictUncertaintyResult};
use gam_solve::inference::alo::AloDiagnostics;
use std::collections::BTreeSet;
use std::path::Path;

type Tests = &'static [&'static str];

const NO_CLAIM: Tests = &[];
const MEAN: Tests = &[
    "gaussian_mean_band_covers_truth_under_both_covariance_modes",
    "binomial_glm_response_band_covers_truth_at_nominal",
    "poisson_glm_mean_band_covers_truth_at_nominal",
    "gamma_log_eta_wald_intervals_have_nominal_coverage",
];
const OBSERVATION: Tests = &[
    "gaussian_predictive_interval_covers_new_observation_at_nominal",
    "location_scale_predictive_interval_covers_new_observation_at_nominal",
    "poisson_predictive_interval_covers_new_observation_at_nominal",
    "negative_binomial_predictive_interval_covers_new_observation_at_nominal",
    "tweedie_predictive_interval_covers_new_observation_at_nominal",
    "gamma_predictive_interval_covers_new_observation_at_nominal",
    "beta_predictive_interval_covers_new_observation_at_nominal",
    "binomial_predictive_interval_covers_new_observation_at_nominal",
];
const SURVIVAL: Tests = &[
    "survival_probability_band_covers_truth_at_nominal",
    "survival_posterior_mean_se_covers_true_survival_probability_at_nominal",
    "survival_location_scale_delta_method_se_covers_true_survival_probability_at_nominal",
];
const CLASS_PROBABILITY: Tests = &[
    "multinomial_mean_prediction_interval_covers_true_probability_at_nominal",
    "multinomial_conditional_band_is_narrower_than_the_corrected_band",
    "multinomial_probability_errors_are_as_large_as_stated",
];
const LEAVE_ONE_OUT: Tests = &["gaussian_leave_one_out_and_both_standard_errors_equal_refits"];
const SMOOTH_P_VALUE: Tests = &[
    "gaussian_null_smooth_wald_size_is_within_monte_carlo_error",
    "poisson_null_smooth_wald_size_is_within_monte_carlo_error",
    "binomial_null_smooth_wald_size_is_within_monte_carlo_error",
    "gamma_null_smooth_wald_size_is_within_monte_carlo_error",
    "negative_binomial_null_smooth_wald_size_is_within_monte_carlo_error",
    "tweedie_null_smooth_wald_size_is_within_monte_carlo_error",
    "beta_null_smooth_wald_size_is_within_monte_carlo_error",
];
const CLASS_P_VALUE: Tests = &[
    "multinomial_binary_smooth_score_row_is_two_tailed_calibrated_under_the_null",
    "multinomial_three_class_smooth_score_rows_are_calibrated_under_the_global_null",
    "multinomial_class_row_is_calibrated_when_only_another_class_moves",
    "multinomial_joint_row_is_invariant_to_the_reference_class",
];
/// Uncertainties that are no field of a result struct listed here.
const ELSEWHERE: Tests = &[
    "gaussian_exact_full_conformal_covers_under_misspecification_and_is_efficient",
    "draws_for_nearly_separated_logits_are_calibrated",
    "draws_for_sparse_counts_in_few_groups_are_calibrated",
];

/// A field's name and the tests that measure it. The pattern has no `..`.
macro_rules! measured {
    ($result:ident { $($field:ident: $tests:expr),* $(,)? }) => {{
        const EVERY_FIELD: fn($result) = |$result { $($field: _),* }| ();
        std::hint::black_box(EVERY_FIELD);
        [$((concat!(stringify!($result), ".", stringify!($field)), $tests)),*]
    }};
}

fn reported() -> Vec<(&'static str, Tests)> {
    let mut fields = vec![("no struct", ELSEWHERE)];
    fields.extend(measured!(PredictUncertaintyResult {
        eta: NO_CLAIM,
        mean: NO_CLAIM,
        eta_standard_error: MEAN,
        mean_standard_error: MEAN,
        eta_lower: MEAN,
        eta_upper: MEAN,
        mean_lower: MEAN,
        mean_upper: MEAN,
        observation_lower: OBSERVATION,
        observation_upper: OBSERVATION,
        observation_content: OBSERVATION,
        covariance_source: NO_CLAIM,
    }));
    fields.extend(measured!(PredictPosteriorMeanResult {
        eta: NO_CLAIM,
        eta_standard_error: MEAN,
        mean: NO_CLAIM,
        score_derivative: NO_CLAIM,
        mean_standard_error: MEAN,
        mean_lower: MEAN,
        mean_upper: MEAN,
        observation_lower: OBSERVATION,
        observation_upper: OBSERVATION,
        point_covariance_source: NO_CLAIM,
        uncertainty_covariance_source: NO_CLAIM,
        point_covariance_provenance: NO_CLAIM,
    }));
    fields.extend(measured!(MultinomialPredictionIntervals {
        mean: NO_CLAIM,
        standard_error: CLASS_PROBABILITY,
        mean_lower: CLASS_PROBABILITY,
        mean_upper: CLASS_PROBABILITY,
        level: NO_CLAIM,
        covariance_source: NO_CLAIM,
        mass_defect: NO_CLAIM,
        declined: NO_CLAIM,
    }));
    fields.extend(measured!(SurvivalPredictResult {
        times: NO_CLAIM,
        hazard: NO_CLAIM,
        survival: NO_CLAIM,
        cumulative_hazard: NO_CLAIM,
        linear_predictor: NO_CLAIM,
        likelihood_mode: NO_CLAIM,
        survival_se: SURVIVAL,
        eta_se: SURVIVAL,
        covariance_source: NO_CLAIM,
        survival_plugin: NO_CLAIM,
        survival_lower: SURVIVAL,
        survival_upper: SURVIVAL,
    }));
    fields.extend(measured!(AloDiagnostics {
        eta_tilde: LEAVE_ONE_OUT,
        se_bayes: LEAVE_ONE_OUT,
        se_sandwich: LEAVE_ONE_OUT,
        leverage: NO_CLAIM,
    }));
    fields.extend(measured!(SmoothTestResult {
        statistic: NO_CLAIM,
        ref_df: NO_CLAIM,
        p_value: SMOOTH_P_VALUE,
        signed_root: NO_CLAIM,
    }));
    fields.extend(measured!(MultinomialSmoothSignificance {
        contrast: NO_CLAIM,
        term_label: NO_CLAIM,
        edf: NO_CLAIM,
        test: CLASS_P_VALUE,
    }));
    fields
}

/// The test that measures the bands built from this covariance. A new kind does
/// not compile here until it has one.
fn band_test(covariance: InferenceCovarianceMode) -> &'static str {
    match covariance {
        InferenceCovarianceMode::Conditional | InferenceCovarianceMode::SmoothingCorrected => {
            "gaussian_mean_band_covers_truth_under_both_covariance_modes"
        }
    }
}

#[test]
fn every_reported_uncertainty_is_measured_by_a_test_that_exists() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut folders = vec![root.join("tests"), root.join("crates")];
    let mut functions = BTreeSet::new();
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).expect("a source folder") {
            let path = entry.expect("a source entry").path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|kind| kind == "rs") {
                let source = std::fs::read_to_string(&path).expect("a source file");
                let named = source.split("fn ").skip(1);
                functions
                    .extend(named.filter_map(|rest| Some(rest.split_once("()")?.0.to_string())));
            }
        }
    }
    for covariance in [
        InferenceCovarianceMode::Conditional,
        InferenceCovarianceMode::SmoothingCorrected,
    ] {
        assert!(functions.contains(band_test(covariance)), "{covariance:?}");
    }
    for (field, tests) in reported() {
        for test in tests {
            assert!(
                functions.contains(*test),
                "{field}: there is no test {test}"
            );
        }
    }
}

//! The UQ-surface registry and completeness lint (issue #1891).
//!
//! This is the *contract* half of the standing calibration harness. The engine
//! (SBC rank uniformity + coverage sweep + Wilson verdict) and the registry
//! TYPES live in `gam_test_support::calibration`; here we (a) enumerate every
//! uncertainty surface the library exposes as a [`CalibrationTarget`], and (b)
//! run the completeness lint that walks the public result payloads field by
//! field and asserts each uncertainty-bearing field maps to a registered target.
//!
//! The lint has two independent teeth:
//!   * **Membership** — every field classified `AuditedBy(t)` must name a
//!     registered target (`assert_registry_covers_fields`).
//!   * **Exhaustiveness** — the classification walk destructures each payload
//!     struct with NO `..` rest pattern (`PredictUncertaintyResult`,
//!     `PredictPosteriorMeanResult`) and matches
//!     the covariance/interval mode enums with no wildcard, so adding a new field
//!     or mode fails to compile until it is classified here. That is what stops
//!     the next recycled-SE (#1875) from shipping unaudited.
//!
//! The registry deliberately lists surfaces that are gated by *other* files too
//! (the six standing `tests/sbc_*.rs` gates, the conformal route quality test):
//! the registry is the single index of what is audited and by which gate, not a
//! second copy of those gates.

use gam::families::multinomial::{
    MultinomialPredictionIntervals, MultinomialSmoothContrast, MultinomialSmoothSignificance,
};
use gam::families::survival::predict::SurvivalPredictResult;
use gam::terms::inference::smooth_test::SmoothTestResult;
use gam_predict::{
    InferenceCovarianceMode, PredictPosteriorMeanResult,
    PredictUncertaintyResult,
};
use gam_test_support::calibration::{
    AuditMode, CalibrationTarget, FieldAudit, SurfaceKind, assert_registry_covers_fields,
    assert_registry_well_formed,
};
use ndarray::Array1;

/// The definitive registry of the library's uncertainty surfaces.
///
/// Every row is a surface a user can read a coverage/credibility/size claim off
/// of. `audited_by` names the gate test that exercises it end to end; `guards`
/// lists the cluster issues whose regression that gate would catch.
pub fn uq_surface_registry() -> Vec<CalibrationTarget> {
    vec![
        // ---- Credible bands, split by scale × covariance mode -------------
        // The band is the #1870/#1871 core. The covariance mode is a real axis:
        // the conditional band uses H⁻¹; the smoothing-corrected band adds
        // J·Var(ρ̂)·Jᵀ. #1870 (mean-band collapse to 0.157) and #1871 (0.731 vs
        // INLA) are the SAME field (mean_lower/upper) under the two modes, which
        // is exactly why both are registered and both gated by the new
        // covariance-mode sweep.
        CalibrationTarget {
            name: "eta_credible_band_conditional",
            kind: SurfaceKind::CredibleBand {
                smoothing_corrected: false,
            },
            mode: AuditMode::CoverageSweep,
            guards: &[1870],
            audited_by: "sbc_gaussian_mean_band_covariance_modes (Conditional arm)",
        },
        CalibrationTarget {
            name: "eta_credible_band_smoothing_corrected",
            kind: SurfaceKind::CredibleBand {
                smoothing_corrected: true,
            },
            mode: AuditMode::CoverageSweep,
            guards: &[1871],
            audited_by: "sbc_gaussian_mean_band_covariance_modes (Preferred arm) \
                         + sbc_gaussian_smooth_band_coverage",
        },
        CalibrationTarget {
            name: "mean_credible_band_conditional",
            kind: SurfaceKind::CredibleBand {
                smoothing_corrected: false,
            },
            mode: AuditMode::CoverageSweep,
            guards: &[1870, 1878],
            audited_by: "sbc_gaussian_mean_band_covariance_modes (Conditional arm) \
                         + sbc_glm_binomial_band_coverage + sbc_glm_poisson_band_coverage",
        },
        CalibrationTarget {
            name: "mean_credible_band_smoothing_corrected",
            kind: SurfaceKind::CredibleBand {
                smoothing_corrected: true,
            },
            mode: AuditMode::CoverageSweep,
            guards: &[1871],
            audited_by: "sbc_gaussian_smooth_band_coverage \
                         + sbc_gaussian_mean_band_covariance_modes (Preferred arm)",
        },
        // ---- Predictive (observation) intervals, per response family -----
        // `family_observation_band` (gam-predict lib.rs:2041) emits a predictive
        // interval Var(μ̂)+Var(Y|μ) for each family below. Gaussian is gated
        // (in-process + location-scale + conformal); the non-Gaussian families
        // are gated by the parameterized per-family predictive-interval sweep
        // `sbc_family_predictive_interval_coverage`, which draws a genuinely NEW
        // family response and checks the skew-correct observation band covers it
        // (#817/#1193/#1194 skew + #1875/#1878 composition). `royston_parmar`
        // returns (None,None) (lib.rs:2261): it exposes NO predictive interval
        // and is deliberately NOT registered (the family enumeration test pins
        // that as a known gap, not drift).
        CalibrationTarget {
            name: "predictive_interval_gaussian",
            kind: SurfaceKind::PredictiveInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[1875, 1878],
            audited_by: "sbc_gaussian_predictive_interval_coverage \
                         + sbc_location_scale_predictive_coverage",
        },
        CalibrationTarget {
            name: "predictive_interval_poisson",
            kind: SurfaceKind::PredictiveInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[1875, 817],
            audited_by: "sbc_family_predictive_interval_coverage \
                         (poisson_predictive_interval_covers_new_observation_at_nominal)",
        },
        CalibrationTarget {
            name: "predictive_interval_negative_binomial",
            kind: SurfaceKind::PredictiveInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[1875, 1193],
            audited_by: "sbc_family_predictive_interval_coverage \
                         (negative_binomial_predictive_interval_covers_new_observation_at_nominal)",
        },
        CalibrationTarget {
            name: "predictive_interval_tweedie",
            kind: SurfaceKind::PredictiveInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[1875, 817],
            audited_by: "sbc_family_predictive_interval_coverage \
                         (tweedie_predictive_interval_covers_new_observation_at_nominal)",
        },
        CalibrationTarget {
            name: "predictive_interval_gamma",
            kind: SurfaceKind::PredictiveInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[1875, 817],
            audited_by: "sbc_family_predictive_interval_coverage \
                         (gamma_predictive_interval_covers_new_observation_at_nominal)",
        },
        CalibrationTarget {
            name: "predictive_interval_beta",
            kind: SurfaceKind::PredictiveInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[1875, 1194],
            audited_by: "sbc_family_predictive_interval_coverage \
                         (beta_predictive_interval_covers_new_observation_at_nominal)",
        },
        CalibrationTarget {
            name: "predictive_interval_binomial",
            kind: SurfaceKind::PredictiveInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[1875],
            audited_by: "sbc_family_predictive_interval_coverage \
                         (binomial_predictive_interval_covers_new_observation_at_nominal)",
        },
        // Heteroscedastic location-scale predictive interval (#1561).
        CalibrationTarget {
            name: "predictive_interval_location_scale",
            kind: SurfaceKind::PredictiveInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[1561],
            audited_by: "sbc_location_scale_predictive_coverage",
        },
        // Survival S(t|x) band (CLI-level mean_lower/mean_upper columns).
        CalibrationTarget {
            name: "survival_probability_band",
            kind: SurfaceKind::CredibleBand {
                smoothing_corrected: true,
            },
            mode: AuditMode::CoverageSweep,
            guards: &[1869, 1870, 1871],
            audited_by: "sbc_survival_probability_band_coverage",
        },
        // `SurvivalPredictResult::survival_se`/`eta_se` (#1891 follow-up): a
        // SEPARATE code path from `survival_probability_band` above — the
        // spherical-radial posterior-quadrature pipeline
        // (`predict_survival_posterior_mean`) that `predict_survival` runs when
        // `with_uncertainty = true`, not the CLI's band columns. Found
        // unregistered by a completeness sweep of every public payload struct.
        CalibrationTarget {
            name: "survival_posterior_mean_se",
            kind: SurfaceKind::CredibleBand {
                smoothing_corrected: false,
            },
            mode: AuditMode::CoverageSweep,
            guards: &[1891],
            audited_by: "sbc_survival_prediction_se_coverage \
                         (survival_posterior_mean_se_covers_true_survival_probability_at_nominal \
                         + survival_location_scale_delta_method_se_covers_true_survival_probability_at_nominal)",
        },
        // ---- Coefficient Wald/delta intervals -----------------------------
        CalibrationTarget {
            name: "coefficient_wald_interval",
            kind: SurfaceKind::WaldDeltaInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[1875, 1878],
            audited_by: "gamma_log_coefficient_se_coverage",
        },
        // ---- ALO / LOO predictive standard errors (#1869) -----------------
        // The Bayesian H⁻¹ SE and the frequentist sandwich SE, each compared with
        // the influence matrix obtained by exact refits.
        CalibrationTarget {
            name: "alo_se_bayes",
            kind: SurfaceKind::AloStandardError,
            mode: AuditMode::CoverageSweep,
            guards: &[1869],
            audited_by: "gaussian_leave_one_out_and_both_standard_errors_equal_refits",
        },
        CalibrationTarget {
            name: "alo_se_sandwich",
            kind: SurfaceKind::AloStandardError,
            mode: AuditMode::CoverageSweep,
            guards: &[1869],
            audited_by: "gaussian_leave_one_out_and_both_standard_errors_equal_refits",
        },
        // ---- Conformal predictive intervals -------------------------------
        CalibrationTarget {
            name: "conformal_interval",
            kind: SurfaceKind::ConformalInterval,
            mode: AuditMode::CoverageSweep,
            guards: &[942, 1054, 1098],
            audited_by: "full_conformal_predict_route_quality",
        },
        // ---- Frequentist test p-values (type-I size curves) ---------------
        // Skovgaard r*: first-order, corrected, corrected-empirical p-values
        // (skovgaard.rs:132/134/143). #1872 (post-selection LR anti-conservative)
        // is the corrected p-value's size under selection.
        CalibrationTarget {
            name: "skovgaard_lr_pvalue",
            kind: SurfaceKind::TestPValue,
            mode: AuditMode::TestSizeCurve,
            guards: &[1872, 939],
            audited_by: "sbc_skovgaard_rstar_size_curve \
                         (skovgaard_rstar_corrected_pvalue_is_calibrated_under_the_null) \
                         + bug_hunt_smooth_significance_ref_df_floor_and_null_fpr_test",
        },
        // Summary smooth-term p-value (the variance-component score test) +
        // Bartlett/Lawley LR correction (#1873). The family sweep gates the
        // null p-value's uniformity per response family (IRLS weights, scale
        // predicate and reference law all change with the family).
        CalibrationTarget {
            name: "wood_smooth_test_pvalue",
            kind: SurfaceKind::TestPValue,
            mode: AuditMode::TestSizeCurve,
            guards: &[1873],
            audited_by: "bug_hunt_smooth_significance_ref_df_floor_and_null_fpr_test \
                         + sbc_wood_smooth_test_family_size_curve",
        },
        // Multinomial smooth-term score test (#1891 follow-up, #3569): the
        // shared variance-component score primitive evaluated at the softmax
        // working score of the fitted multinomial model, one row per active
        // class plus a joint (all classes) row — reached through
        // `gam-models::multinomial`'s own class-major block plumbing.
        CalibrationTarget {
            name: "multinomial_smooth_test_pvalue",
            kind: SurfaceKind::TestPValue,
            mode: AuditMode::TestSizeCurve,
            guards: &[1891, 3569],
            audited_by: "sbc_multinomial_smooth_significance_size_curve \
                         (multinomial_binary_smooth_score_row_is_two_tailed_calibrated_under_the_null \
                         + multinomial_three_class_smooth_score_rows_are_calibrated_under_the_global_null \
                         + multinomial_class_row_is_calibrated_when_only_another_class_moves \
                         + multinomial_joint_row_is_invariant_to_the_reference_class)",
        },
        // ---- Posterior surfaces ------------------------------------------
        // The ρ-posterior (smoothing-hyperparameter) quadrature is checked for exact
        // moments and normalizers on Gaussian criteria. No test measures the
        // coverage of a band built from it.
        CalibrationTarget {
            name: "rho_posterior_adequacy",
            kind: SurfaceKind::PosteriorSample,
            mode: AuditMode::CoverageSweep,
            guards: &[1810, 938],
            audited_by: "rho_posterior_escalation_tiers_tests",
        },
        // ---- Multinomial mean-probability prediction interval -------------
        // A completeness sweep of the library's public payload structs (#1891
        // follow-up) found `MultinomialPredictionIntervals` — the separate
        // `gam-models::multinomial` driver's own mean/SE/interval payload — was
        // not one of the three structs this file's completeness lint walked, so
        // nothing forced it onto the registry. Registered here and given its own
        // real end-to-end coverage sweep.
        // The band this driver ACTUALLY publishes is the smoothing-corrected
        // one whenever the fit retained a ρ-uncertainty correction, exactly as
        // `PredictUncertaintyOptions::default()` does for every other family.
        // It was registered as conditional-only because it WAS conditional-only:
        // `fit_penalized_multinomial_formula` stored `covariance_conditional`
        // and dropped the correction the same fit had already computed, which is
        // what made the coverage sweep below anti-conservative (gam#2612). Both
        // modes are registered now, as the Gaussian pair above is, because a
        // fit that cannot produce the correction still legitimately publishes
        // the conditional band and says so in `covariance_source`.
        CalibrationTarget {
            name: "multinomial_mean_prediction_interval",
            kind: SurfaceKind::CredibleBand {
                smoothing_corrected: true,
            },
            mode: AuditMode::CoverageSweep,
            guards: &[1891, 2612],
            audited_by: "sbc_multinomial_prediction_interval_coverage \
                         (multinomial_mean_prediction_interval_covers_true_probability_at_nominal)",
        },
        CalibrationTarget {
            name: "multinomial_mean_prediction_interval_conditional",
            kind: SurfaceKind::CredibleBand {
                smoothing_corrected: false,
            },
            mode: AuditMode::CoverageSweep,
            guards: &[1891, 2612],
            audited_by: "sbc_multinomial_prediction_interval_coverage \
                         (multinomial_conditional_band_is_narrower_than_the_corrected_band)",
        },
    ]
}

/// Exhaustive classification of every field of [`PredictUncertaintyResult`].
///
/// The destructure names EVERY field with no `..` rest pattern: a new payload
/// field will fail to compile here until it is classified, which is the
/// completeness lint's exhaustiveness tooth.
fn predict_payload_field_audits(payload: &PredictUncertaintyResult) -> Vec<FieldAudit> {
    let PredictUncertaintyResult {
        eta,
        mean,
        eta_standard_error,
        mean_standard_error,
        eta_lower,
        eta_upper,
        mean_lower,
        mean_upper,
        observation_lower,
        observation_upper,
        observation_content,
        covariance_source,
    } = payload;
    // Consume the bound references so the exhaustive pattern is not flagged
    // unused; the values themselves are irrelevant, only the field set matters.
    std::hint::black_box((
        eta,
        mean,
        eta_standard_error,
        mean_standard_error,
        eta_lower,
        eta_upper,
        mean_lower,
        mean_upper,
        observation_lower,
        observation_upper,
        observation_content,
        covariance_source,
    ));
    vec![
        FieldAudit::point("eta"),
        FieldAudit::point("mean"),
        FieldAudit::audited("eta_standard_error", "eta_credible_band_conditional"),
        FieldAudit::audited("mean_standard_error", "mean_credible_band_conditional"),
        FieldAudit::audited("eta_lower", "eta_credible_band_conditional"),
        FieldAudit::audited("eta_upper", "eta_credible_band_conditional"),
        FieldAudit::audited("mean_lower", "mean_credible_band_conditional"),
        FieldAudit::audited("mean_upper", "mean_credible_band_conditional"),
        FieldAudit::audited("observation_lower", "predictive_interval_gaussian"),
        FieldAudit::audited("observation_upper", "predictive_interval_gaussian"),
        // The band's predictive probability is the coverage target the family
        // SBC gates each band against; the Bernoulli set, all atom, is where it
        // departs furthest from the nominal level.
        FieldAudit::audited("observation_content", "predictive_interval_binomial"),
        // Provenance metadata, not a coverage-bearing value.
        FieldAudit::point("covariance_source"),
    ]
}

/// Exhaustive classification of every field of [`PredictPosteriorMeanResult`] —
/// the posterior-mean predict path surfaced by the FFI/CLI predict tables
/// (`std_error` / `mean_lower` / `mean_upper` columns, #1536). This is the very
/// surface a recycled/mis-scaled response SE (#1875) would ship on, so walking
/// it here is the completeness lint's highest-value tooth.
fn posterior_mean_payload_field_audits(payload: &PredictPosteriorMeanResult) -> Vec<FieldAudit> {
    let PredictPosteriorMeanResult {
        eta,
        eta_standard_error,
        mean,
        score_derivative,
        mean_standard_error,
        mean_lower,
        mean_upper,
        observation_lower,
        observation_upper,
        point_covariance_source,
        uncertainty_covariance_source,
        point_covariance_provenance,
    } = payload;
    std::hint::black_box((
        eta,
        eta_standard_error,
        mean,
        score_derivative,
        mean_standard_error,
        mean_lower,
        mean_upper,
        observation_lower,
        observation_upper,
        point_covariance_source,
        uncertainty_covariance_source,
        point_covariance_provenance,
    ));
    vec![
        FieldAudit::point("eta"),
        FieldAudit::audited("eta_standard_error", "eta_credible_band_conditional"),
        FieldAudit::point("mean"),
        // The point's own derivative in the score column: a point, not a band.
        FieldAudit::point("score_derivative"),
        FieldAudit::audited("mean_standard_error", "mean_credible_band_conditional"),
        FieldAudit::audited("mean_lower", "mean_credible_band_conditional"),
        FieldAudit::audited("mean_upper", "mean_credible_band_conditional"),
        FieldAudit::audited("observation_lower", "predictive_interval_gaussian"),
        FieldAudit::audited("observation_upper", "predictive_interval_gaussian"),
        FieldAudit::point("point_covariance_source"),
        FieldAudit::point("uncertainty_covariance_source"),
        FieldAudit::point("point_covariance_provenance"),
    ]
}

/// Exhaustive classification of every field of [`MultinomialPredictionIntervals`].
fn multinomial_payload_field_audits(payload: &MultinomialPredictionIntervals) -> Vec<FieldAudit> {
    let MultinomialPredictionIntervals {
        mean,
        standard_error,
        mean_lower,
        mean_upper,
        level,
        covariance_source,
        mass_defect,
        declined,
    } = payload;
    std::hint::black_box((
        mean,
        standard_error,
        mean_lower,
        mean_upper,
        level,
        covariance_source,
        mass_defect,
        declined,
    ));
    vec![
        FieldAudit::point("mean"),
        FieldAudit::audited("standard_error", "multinomial_mean_prediction_interval"),
        FieldAudit::audited("mean_lower", "multinomial_mean_prediction_interval"),
        FieldAudit::audited("mean_upper", "multinomial_mean_prediction_interval"),
        FieldAudit::point("level"),
        // Provenance of the band, not a band: the same disposition
        // `SurvivalPredictResult::covariance_source` carries (gam#2612).
        FieldAudit::point("covariance_source"),
        // The predictive's measured per-row error and the per-row declines it
        // drives: statements about where a band exists, not a band (#1082).
        FieldAudit::point("mass_defect"),
        FieldAudit::point("declined"),
    ]
}

/// Exhaustive classification of every field of [`SurvivalPredictResult`].
fn survival_payload_field_audits(payload: &SurvivalPredictResult) -> Vec<FieldAudit> {
    let SurvivalPredictResult {
        times,
        hazard,
        survival,
        cumulative_hazard,
        linear_predictor,
        likelihood_mode,
        survival_se,
        eta_se,
        covariance_source,
        survival_plugin,
        survival_lower,
        survival_upper,
    } = payload;
    std::hint::black_box((
        times,
        hazard,
        survival,
        cumulative_hazard,
        linear_predictor,
        likelihood_mode,
        survival_se,
        eta_se,
        covariance_source,
        survival_plugin,
        survival_lower,
        survival_upper,
    ));
    vec![
        // Point surfaces: the plug-in/posterior-mean curves themselves carry
        // no coverage claim on their own (only their SEs do).
        FieldAudit::point("times"),
        FieldAudit::point("hazard"),
        FieldAudit::point("survival"),
        FieldAudit::point("cumulative_hazard"),
        FieldAudit::point("linear_predictor"),
        FieldAudit::point("likelihood_mode"),
        FieldAudit::audited("survival_se", "survival_posterior_mean_se"),
        FieldAudit::audited("eta_se", "survival_posterior_mean_se"),
        // Result-owned provenance tag (#2296): names the covariance definition
        // behind the SEs; it is metadata about the audited SE fields, not an
        // uncertainty surface of its own.
        FieldAudit::point("covariance_source"),
        // The plug-in surface the posterior mean integrated: a point surface
        // like `survival` itself, carrying no coverage claim of its own.
        FieldAudit::point("survival_plugin"),
        // The central posterior band of `survival` (gam#3560): a credible band
        // on the same posterior law the audited `survival_se` describes.
        FieldAudit::audited("survival_lower", "survival_posterior_mean_se"),
        FieldAudit::audited("survival_upper", "survival_posterior_mean_se"),
    ]
}

/// A minimal well-formed `SurvivalPredictResult` probe.
fn survival_probe() -> SurvivalPredictResult {
    use gam::families::survival::construction::SurvivalLikelihoodMode;
    let one1 = Array1::<f64>::zeros(1);
    let one2 = ndarray::Array2::<f64>::zeros((1, 1));
    let one2b = ndarray::Array2::<f64>::zeros((1, 1));
    SurvivalPredictResult {
        times: vec![1.0],
        hazard: one2.clone(),
        survival: one2.clone(),
        cumulative_hazard: one2.clone(),
        linear_predictor: one1.clone(),
        likelihood_mode: SurvivalLikelihoodMode::Weibull,
        survival_se: Some(one2),
        eta_se: Some(one1),
        covariance_source: Some(
            gam::families::survival::predict::SurvivalPredictionCovarianceMode::Conditional,
        ),
        survival_plugin: Some(one2b.clone()),
        survival_lower: Some(one2b.clone()),
        survival_upper: Some(one2b),
    }
}

/// Exhaustive classification of every field of [`MultinomialSmoothSignificance`].
fn multinomial_smooth_significance_field_audits(
    payload: &MultinomialSmoothSignificance,
) -> Vec<FieldAudit> {
    let MultinomialSmoothSignificance {
        contrast,
        term_label,
        edf,
        test,
    } = payload;
    std::hint::black_box((contrast, term_label, edf, test));
    vec![
        FieldAudit::point("contrast"),
        FieldAudit::point("term_label"),
        FieldAudit::point("edf"),
        // The test result carries the score statistic, its reference df and
        // the p-value; the p-value is the calibrated surface.
        FieldAudit::audited("test", "multinomial_smooth_test_pvalue"),
    ]
}

/// A minimal well-formed `MultinomialSmoothSignificance` probe.
fn multinomial_smooth_significance_probe() -> MultinomialSmoothSignificance {
    MultinomialSmoothSignificance {
        contrast: MultinomialSmoothContrast::Class("class0".to_string()),
        term_label: "s(x)".to_string(),
        edf: Some(3.0),
        test: Ok(SmoothTestResult {
            statistic: 1.0,
            ref_df: 3.0,
            p_value: 0.5,
        }),
    }
}

/// A minimal well-formed `MultinomialPredictionIntervals` probe.
fn multinomial_probe() -> MultinomialPredictionIntervals {
    let one = ndarray::Array2::<f64>::zeros((1, 1));
    MultinomialPredictionIntervals {
        mean: one.clone(),
        standard_error: one.clone(),
        mean_lower: one.clone(),
        mean_upper: one,
        level: 0.95,
        covariance_source: InferenceCovarianceMode::SmoothingCorrected,
        mass_defect: ndarray::Array1::<f64>::zeros(1),
        declined: vec![None],
    }
}

/// A minimal well-formed `PredictUncertaintyResult` used only as the target of
/// the exhaustive destructure — the field SET, not the values, is under audit.
fn payload_probe() -> PredictUncertaintyResult {
    let one = Array1::<f64>::zeros(1);
    PredictUncertaintyResult {
        eta: one.clone(),
        mean: one.clone(),
        eta_standard_error: one.clone(),
        mean_standard_error: one.clone(),
        eta_lower: one.clone(),
        eta_upper: one.clone(),
        mean_lower: one.clone(),
        mean_upper: one.clone(),
        observation_lower: None,
        observation_upper: None,
        observation_content: None,
        covariance_source: InferenceCovarianceMode::SmoothingCorrected,
    }
}

/// A minimal well-formed `PredictPosteriorMeanResult` probe.
fn posterior_mean_probe() -> PredictPosteriorMeanResult {
    let one = Array1::<f64>::zeros(1);
    PredictPosteriorMeanResult {
        score_derivative: None,
        eta: one.clone(),
        eta_standard_error: one.clone(),
        mean: one.clone(),
        mean_standard_error: None,
        mean_lower: None,
        mean_upper: None,
        observation_lower: None,
        observation_upper: None,
        point_covariance_source: InferenceCovarianceMode::Conditional,
        uncertainty_covariance_source: None,
        point_covariance_provenance: None,
    }
}

#[test]
fn registry_is_internally_well_formed() {
    assert_registry_well_formed(&uq_surface_registry());
}

/// Every file or test named in `audited_by` must exist, or the surface has no audit.
#[test]
fn every_named_gate_exists() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut folders = vec![root.join("tests"), root.join("crates")];
    let mut gates = std::collections::BTreeSet::new();
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).expect("source folder") {
            let path = entry.expect("source entry").path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|kind| kind == "rs" || kind == "py") {
                let source = std::fs::read_to_string(&path).expect("source file");
                let functions = source.split("fn ").skip(1);
                gates.extend(functions.filter_map(|rest| Some(rest.split_once("()")?.0.to_string())));
                gates.extend(path.file_stem().map(|stem| stem.to_string_lossy().into_owned()));
            }
        }
    }
    for target in uq_surface_registry() {
        let words = target.audited_by.split([' ', '+', '(', ')']);
        for gate in words.filter(|word| word.contains('_')) {
            assert!(
                gates.contains(gate),
                "`{}` is audited by `{gate}`, which does not exist",
                target.name
            );
        }
    }
}

#[test]
fn predict_payload_uncertainty_fields_are_all_registered() {
    let registry = uq_surface_registry();
    let audits = predict_payload_field_audits(&payload_probe());
    assert_registry_covers_fields(&audits, &registry);
}

#[test]
fn posterior_mean_payload_uncertainty_fields_are_all_registered() {
    let registry = uq_surface_registry();
    let audits = posterior_mean_payload_field_audits(&posterior_mean_probe());
    assert_registry_covers_fields(&audits, &registry);
}

#[test]
fn multinomial_payload_uncertainty_fields_are_all_registered() {
    let registry = uq_surface_registry();
    let audits = multinomial_payload_field_audits(&multinomial_probe());
    assert_registry_covers_fields(&audits, &registry);
}

#[test]
fn survival_predict_payload_uncertainty_fields_are_all_registered() {
    let registry = uq_surface_registry();
    let audits = survival_payload_field_audits(&survival_probe());
    assert_registry_covers_fields(&audits, &registry);
}

#[test]
fn multinomial_smooth_significance_fields_are_all_registered() {
    let registry = uq_surface_registry();
    let audits =
        multinomial_smooth_significance_field_audits(&multinomial_smooth_significance_probe());
    assert_registry_covers_fields(&audits, &registry);
}

/// The covariance MODES a caller can select are each backed by a
/// registered band target — the "credible bands (conditional and smoothing-
/// corrected)" completeness requirement in #1891. The `match` is exhaustive (no
/// wildcard), so a new mode variant must be classified here.
#[test]
fn covariance_and_interval_modes_map_to_registered_bands() {
    let registry = uq_surface_registry();
    let names: std::collections::BTreeSet<&str> = registry.iter().map(|t| t.name).collect();

    for mode in [
        InferenceCovarianceMode::Conditional,
        InferenceCovarianceMode::SmoothingCorrected,
    ] {
        let target = match mode {
            InferenceCovarianceMode::Conditional => "mean_credible_band_conditional",
            InferenceCovarianceMode::SmoothingCorrected => "mean_credible_band_smoothing_corrected",
        };
        assert!(
            names.contains(target),
            "covariance mode {mode:?} maps to unregistered band `{target}`"
        );
    }
}

/// Every response family whose `family_observation_band` (gam-predict lib.rs:2041)
/// emits a predictive interval must have a registered `predictive_interval_<fam>`
/// target; every family that returns `(None, None)` (RoystonParmar, lib.rs:2261)
/// must NOT — so a family silently gaining OR losing a predictive interval trips
/// this gate. This is the per-family completeness half the single family-agnostic
/// `observation_lower/upper` field cannot express on its own.
#[test]
fn every_family_predictive_interval_is_registered_or_a_known_gap() {
    let registry = uq_surface_registry();
    let names: std::collections::BTreeSet<&str> = registry.iter().map(|t| t.name).collect();
    // (family, exposes a closed-form predictive/observation interval).
    let families = [
        ("gaussian", true),
        ("poisson", true),
        ("negative_binomial", true),
        ("tweedie", true),
        ("gamma", true),
        ("beta", true),
        ("binomial", true),
        // Royston–Parmar returns (None, None): mean band only, no predictive
        // interval. A KNOWN gap, pinned so it can't drift unnoticed.
        ("royston_parmar", false),
    ];
    let mut drift = Vec::new();
    for (fam, has_interval) in families {
        let target = format!("predictive_interval_{fam}");
        let registered = names.contains(target.as_str());
        if has_interval && !registered {
            drift.push(format!(
                "family `{fam}` emits a predictive interval but `{target}` is unregistered"
            ));
        }
        if !has_interval && registered {
            drift.push(format!(
                "family `{fam}` emits NO predictive interval yet `{target}` is registered"
            ));
        }
    }
    assert!(
        drift.is_empty(),
        "family predictive-interval registry drift:\n{}",
        drift.join("\n")
    );
}

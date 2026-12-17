//! gam#3297: the summary of a Weibull (Royston-Parmar) survival fit reports no
//! scalar dispersion, because that family's scale contract has none, instead
//! of refusing the whole summary (and with it Python's `repr`).
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::inference::saved_summary::saved_model_summary;
use gam_test_support::rng::TestRng;

#[test]
fn weibull_survival_summary_reports_no_scalar_dispersion_3297() {
    let headers = ["entry", "exit", "event", "age"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let mut rng = TestRng::new(0x3297);
    let rows = (0..500)
        .map(|_| {
            let age = 40.0 + 40.0 * rng.unit();
            let scale = (-(age - 60.0) / 20.0).exp() * 10.0;
            let u = rng.unit();
            let latent = scale * (-u.ln()).powf(1.0 / 1.5);
            let censor = 20.0 * rng.unit();
            StringRecord::from(vec![
                "0".to_string(),
                format!("{:.17e}", latent.min(censor)),
                u8::from(latent <= censor).to_string(),
                format!("{age:.17e}"),
            ])
        })
        .collect();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode dataset");
    let config = FitConfig {
        survival_likelihood: Some("weibull".to_string()),
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload(
        "Surv(entry, exit, event) ~ s(age)".to_string(),
        &data,
        &config,
    )
    .expect("fit");
    let summary = saved_model_summary(&FittedModel::from_payload(payload)).expect("summary");
    assert_eq!(
        summary.scale, None,
        "Royston-Parmar has no scalar dispersion"
    );
    assert!(summary.deviance.is_finite());
    assert!(!summary.coefficients.is_empty());
    // A full likelihood with no dispersion: both AICs are defined and spend no
    // scale degree of freedom. The inverse Hessian is the coefficients'
    // covariance as it stands, so the correction for the smoothing parameters
    // has a scale, and not knowing them only adds degrees of freedom.
    let criteria = &summary.information_criteria;
    assert_eq!(criteria.scale_dof, Some(0.0));
    let log_likelihood = summary.log_likelihood.expect("log-likelihood");
    let edf = summary.edf_total.expect("conditional EDF");
    let aic = criteria.aic_conditional.expect("conditional AIC");
    assert!((aic - (-2.0 * log_likelihood + 2.0 * edf)).abs() <= 1e-9 * aic.abs().max(1.0));
    assert_eq!(criteria.aic_corrected_unavailable, None);
    let edf = criteria.edf_corrected.expect("corrected EDF");
    assert!(edf >= summary.edf_total.expect("conditional EDF"));
    let aic = criteria.aic_corrected.expect("corrected AIC");
    assert!((aic - (-2.0 * log_likelihood + 2.0 * edf)).abs() <= 1e-9 * aic.abs().max(1.0));
}

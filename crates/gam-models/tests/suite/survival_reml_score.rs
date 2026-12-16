//! A single-hazard survival fit reports the criterion its smoothing selection minimizes, not the
//! penalized log-likelihood, so fits of the same rows can be compared by their marginal likelihood.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;

/// The parametric Weibull fit of `~ 1` has no penalty and its shape is far from the bound, so its
/// criterion is the negative log-likelihood plus half the log-determinant of the Hessian.
#[test]
fn an_unpenalized_weibull_fit_reports_its_laplace_marginal_likelihood() {
    // The quantiles of a Weibull law with shape 1.4 and scale 3, censored at 5.
    let records = (0..200)
        .map(|i| {
            let time = 3.0 * (-((i as f64 + 0.5) / 200.0).ln()).powf(1.0 / 1.4);
            StringRecord::from(vec![
                "0".to_string(),
                format!("{:.12}", time.min(5.0)),
                u8::from(time < 5.0).to_string(),
            ])
        })
        .collect();
    let headers = ["entry", "time", "event"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, records).expect("encode");
    let config = FitConfig {
        survival_likelihood: Some("weibull".to_string()),
        ..FitConfig::default()
    };
    let formula = "Surv(entry, time, event) ~ 1".to_string();
    let payload = fit_formula_to_payload(formula, &data, &config).expect("Weibull fit");
    let fit = payload.fit_result.as_ref().expect("fit result");
    assert!(fit.lambdas.is_empty(), "the parametric fit selects no smoothing");
    let hessian = fit.geometry.as_ref().expect("geometry").penalized_hessian.as_array();
    let factor = hessian.cholesky(faer::Side::Lower).expect("positive-definite Hessian");
    let half_log_det: f64 = factor.diag().iter().map(|pivot| pivot.ln()).sum();
    let near = |got: f64, want: f64| (got - want).abs() <= 1e-10 * want.abs().max(1.0);
    let objective = fit.penalized_objective().expect("penalized objective");
    let score = fit.reml_score().expect("criterion");
    assert!(near(objective, -fit.log_likelihood_at_mode()), "penalized objective {objective}");
    assert!(near(score, objective + half_log_det), "{score} vs {objective} + {half_log_det}");
    assert!(half_log_det > 1.0, "the two numbers differ here: {half_log_det}");
}

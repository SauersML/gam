//! #3059: a learnable Gaussian-shift frailty σ no longer pins the Bernoulli
//! marginal-slope fit to the standard-normal closed form. The rigid kernel
//! differentiates σ on whichever law the row anchors on, so a skewed score
//! whose estimated law beats the closed form is fitted on that law instead of
//! being recorded as `gaussian-uncertified`.
//!
//! The probit likelihood reads σ only through the observed slope `s(σ)·g(x)`,
//! so σ is identified only when the fixed part of `g` (pilot baseline + slope
//! offset) lies outside the slope design's span. An intercept slope (`"1"`)
//! absorbs every σ move and is refused as an input error; a slope without its
//! own intercept (`"0 + x"`) leaves σ identified and fits.
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_math::probability::normal_cdf;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::{FittedFamily, FittedModel};
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec};
use gam_test_support::rng::TestRng;

/// The issue's reproducer: a standardised Gamma(2, 1) score (skewness √2).
fn skewed_score_dataset() -> gam_data::EncodedDataset {
    let headers = ["y", "z", "x"].iter().map(|s| s.to_string()).collect();
    let mut rng = TestRng::new(0x3059);
    let rows = (0..3000)
        .map(|_| {
            let x = rng.normal();
            let u1 = rng.unit();
            let u2 = rng.unit();
            let z = (-u1.ln() - u2.ln() - 2.0) / std::f64::consts::SQRT_2;
            let y = u8::from(rng.unit() < normal_cdf(-0.3 + 0.5 * x + z));
            StringRecord::from(vec![
                y.to_string(),
                format!("{z:.17e}"),
                format!("{x:.17e}"),
            ])
        })
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode dataset")
}

fn learned_sigma_config(slope_formula: &str) -> FitConfig {
    FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some(slope_formula.to_string()),
        frailty: FrailtySpec::GaussianShift {
            scale: FrailtyScale::Learned { initial_sigma: 0.5 },
        },
        ..FitConfig::default()
    }
}

#[test]
fn learned_sigma_under_an_intercept_slope_is_refused_as_unidentified_3059() {
    let err = fit_formula_to_payload(
        "y ~ x".to_string(),
        &skewed_score_dataset(),
        &learned_sigma_config("1"),
    )
    .err()
    .expect("σ is matched exactly by rescaling the slope intercept and must be refused");
    let message = err.to_string();
    assert!(
        message.contains("not identified"),
        "the refusal names the identifiability failure: {message}"
    );
}

#[test]
fn identified_learned_sigma_fits_a_skewed_score_on_its_finite_law_3059() {
    let payload = fit_formula_to_payload(
        "y ~ x".to_string(),
        &skewed_score_dataset(),
        &learned_sigma_config("0 + x"),
    )
    .unwrap_or_else(|e| panic!("identified learned-σ fit: {e}"));
    let consumed = payload
        .latent_law_consumed
        .as_ref()
        .expect("BMS payload records the latent law it consumed");
    assert!(
        !matches!(
            consumed.label(),
            "gaussian-uncertified" | "estimated-gaussian-adequate"
        ),
        "a skewed score under a learned σ is fitted on its estimated law, not the closed form: {}",
        consumed.label()
    );
    assert!(
        payload.fit_result.is_some(),
        "the finite-law learned-σ fit converged"
    );
    // The model keeps the σ that the fit found. With the one it started from, a model could be
    // neither saved nor asked for a prediction.
    let FittedFamily::MarginalSlope { frailty, .. } = &payload.family_state else {
        panic!("a marginal slope, not {:?}", payload.family_state);
    };
    let sigma = frailty.fixed_gaussian_shift_sd().expect("a known σ").expect("a frailty");
    assert!(sigma > 0.0 && sigma != 0.5, "σ = {sigma} is where the search began");
    FittedModel::from_payload(payload).validate_for_persistence().expect("a model that saves");
}

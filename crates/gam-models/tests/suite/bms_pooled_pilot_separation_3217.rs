//! #3217: a latent score that separates the outcomes gives the pooled probit
//! of y on z — the Bernoulli marginal-slope fit's rigid pilot — no finite
//! mode. The unarmed pilot used to stop its Newton where the likelihood had
//! underflowed to zero and read that as a mode: the pilot slope was a point
//! far along the separating ray, every row's IRLS metric underflowed, and the
//! confound audit refused the fit as fully confounded. The unarmed pilot now
//! certifies the separation exactly, the certificate is typed Jeffreys arming
//! evidence, and the armed pilot is the Jeffreys-penalized mode, which is
//! finite.
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_math::probability::normal_cdf;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_problem::jeffreys_arming::JeffreysArmingEvidence;
use gam_test_support::rng::TestRng;

#[test]
fn separating_latent_score_arms_the_pooled_pilot_3217() {
    let headers = ["y", "z", "x"].iter().map(|s| s.to_string()).collect();
    let mut rng = TestRng::new(0x3217);
    let rows = (0..400)
        .map(|_| {
            let x = rng.normal();
            let z = rng.normal();
            let y = u8::from(z > 0.0);
            StringRecord::from(vec![
                y.to_string(),
                format!("{z:.17e}"),
                format!("{x:.17e}"),
            ])
        })
        .collect();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode dataset");
    let config = FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload("y ~ x".to_string(), &data, &config)
        .unwrap_or_else(|e| panic!("separated latent score fit: {e}"));
    let evidence = payload
        .fit_result
        .expect("BMS payload carries its fit")
        .artifacts
        .jeffreys_arming_evidence;
    match evidence {
        Some(JeffreysArmingEvidence::PrefitLatentScoreSeparation {
            threshold,
            positive_above_threshold,
        }) => {
            assert!(positive_above_threshold, "successes lie above the threshold");
            assert!(threshold.is_finite());
        }
        other => panic!("expected latent-score separation evidence, got {other:?}"),
    }
}

/// Four rows lie so far out that their predictor is about 80 and `1 - Φ(80)` is zero in double
/// precision. The other rows overlap, so the likelihood has its finite mode near the planted
/// coefficients, and nothing asks for the prior. The size of a predictor is no sign of separation.
#[test]
fn a_row_far_out_is_no_separation() {
    let headers = ["y", "z", "x"].map(str::to_string).to_vec();
    let mut rng = TestRng::new(0x3217_0000_5EED_0002);
    let rows = (0..600)
        .map(|row| {
            let x = if row < 4 { [-100.0, -90.0, 90.0, 100.0][row] } else { rng.normal() };
            let z = rng.normal();
            let index = 0.8 * x * (1.0_f64 + 0.6 * 0.6).sqrt() + 0.6 * z;
            let y = f64::from(rng.unit() < normal_cdf(index));
            StringRecord::from([y, z, x].map(|value| value.to_string()).to_vec())
        })
        .collect();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode dataset");
    let config = FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        latent_measure: Some("standard-normal".to_string()),
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload("y ~ x".to_string(), &data, &config)
        .unwrap_or_else(|error| panic!("a fit with four rows far out: {error}"));
    let fit = payload.fit_result.expect("the saved fit");
    assert!(fit.artifacts.jeffreys_arming_evidence.is_none(), "nothing is separated");
    let slope = fit.blocks[0].beta[1];
    assert!((slope - 0.8).abs() < 0.3, "the planted slope 0.8 came out as {slope}");
}

//! The beta-logistic link: recovery of a known probability surface with an
//! estimated link shape, and the link jet against the Beta distribution itself.

// True beta-logistic parameters (spec): natural-scale delta = 1.2, epsilon = 0.15.
// The link's additive shape term is `log_delta = ln(delta)`, so a = exp(log_delta
// - epsilon), b = exp(log_delta + epsilon) = 1.2*exp(-/+0.15) — the same Beta
// shapes VGAM's betabinomial mixes over.

use csv::StringRecord;
use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::test_support::reference::rmse;
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily};
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use gam_predict::{PredictUncertaintyOptions, predict_gamwith_uncertainty};
use gam_solve::mixture_link::beta_logistic_inverse_link_jet;
use gam_solve::model_types::FittedLinkState;
use ndarray::Array1;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use statrs::distribution::{Beta, Continuous, ContinuousCDF};
use statrs::function::gamma::digamma;

#[test]
fn beta_logistic_link_recovers_probabilities_and_matches_the_beta_law() {
    init_parallelism();
    const N: usize = 400;
    let a = 1.2 * (-0.15_f64).exp();
    let b = 1.2 * 0.15_f64.exp();
    let distribution = Beta::new(a, b).expect("beta truth");
    let mut rng = StdRng::seed_from_u64(1082);
    let x: Vec<f64> = (0..N).map(|_| 10.0 * rng.random::<f64>()).collect();
    let z: Vec<f64> = (0..N).map(|_| 10.0 * rng.random::<f64>()).collect();
    let eta: Vec<f64> = x
        .iter()
        .zip(&z)
        .map(|(&x, &z)| {
            0.2 + 0.9 * ((x - 5.0) * std::f64::consts::PI / 10.0).sin()
                + 0.7 * ((z - 5.0) * std::f64::consts::PI / 12.0).cos()
        })
        .collect();
    // Generate independently of the production link kernel under test.
    let truth: Vec<f64> = eta
        .iter()
        .map(|&eta| distribution.cdf(1.0 / (1.0 + (-eta).exp())))
        .collect();
    let y: Vec<f64> = truth
        .iter()
        .map(|&p| if rng.random::<f64>() < p { 1.0 } else { 0.0 })
        .collect();
    let rows = (0..N)
        .map(|i| StringRecord::from(vec![x[i].to_string(), z[i].to_string(), y[i].to_string()]))
        .collect();
    let ds = encode_recordswith_inferred_schema(vec!["x".into(), "z".into(), "y".into()], rows)
        .expect("encode beta-logistic sample");
    let result = fit_from_formula(
        "y ~ s(x) + s(z)",
        &ds,
        &FitConfig {
            family: Some("binomial".into()),
            link: Some("beta-logistic".into()),
            ..FitConfig::default()
        },
    )
    .expect("converged beta-logistic fit");
    let FitResult::Standard(fit) = result else {
        panic!("expected standard beta-logistic fit")
    };
    let FittedLinkState::BetaLogistic { state, .. } = &fit.fit.fitted_link else {
        panic!("formula fit must retain its estimated beta-logistic shape")
    };
    // Predictions use the ESTIMATED shape, never the generating shape applied
    // to the fitted predictor. This is the probability surface users receive.
    let fitted_family =
        LikelihoodSpec::new(ResponseFamily::Binomial, InverseLink::BetaLogistic(*state));
    let design = build_term_collection_design(ds.values.view(), &fit.resolvedspec)
        .expect("frozen prediction design");
    let offset = Array1::zeros(N);
    let prediction = predict_gamwith_uncertainty(
        design.design,
        fit.fit.beta.view(),
        offset.view(),
        fitted_family,
        &fit.fit,
        &PredictUncertaintyOptions::default(),
    )
    .expect("posterior-mean beta-logistic predictions");
    let probabilities = prediction.mean.to_vec();
    assert!(
        probabilities
            .iter()
            .all(|&p| p.is_finite() && p > 0.0 && p < 1.0)
    );
    let constant = vec![y.iter().sum::<f64>() / N as f64; N];
    let error = rmse(&probabilities, &truth);
    let constant_error = rmse(&constant, &truth);
    let noise = (truth.iter().map(|&p| p * (1.0 - p)).sum::<f64>() / N as f64).sqrt();
    let nll = |p: &[f64]| {
        y.iter()
            .zip(p)
            .map(|(&y, &p)| if y == 1.0 { -p.ln() } else { -(1.0 - p).ln() })
            .sum::<f64>()
            / N as f64
    };
    eprintln!(
        "#1082 beta-logistic: truth_rmse={error}, constant_rmse={constant_error}, nll={}, constant_nll={}",
        nll(&probabilities),
        nll(&constant)
    );
    assert!(
        error <= 0.5 * noise,
        "truth RMSE={error}, Bernoulli SD={noise}"
    );
    assert!(
        error <= 0.85 * constant_error,
        "truth RMSE={error}, constant RMSE={constant_error}"
    );
    assert!(nll(&probabilities) < nll(&constant));

    // The latent logit is standardized by the Beta law's own logit mean and spread.
    let trigamma = |v: f64| {
        let tail = v + 1000.0;
        (0..1000).map(|k| (v + k as f64).powi(-2)).sum::<f64>()
            + 1.0 / tail
            + 0.5 / tail.powi(2)
            + 1.0 / (6.0 * tail.powi(3))
    };
    let location = digamma(a) - digamma(b);
    let scale = ((trigamma(a) + trigamma(b)) / (2.0 * trigamma(1.0))).sqrt();
    let u = |eta: f64| 1.0 / (1.0 + (-(location + scale * eta)).exp());
    for &eta in &eta {
        let jet = beta_logistic_inverse_link_jet(eta, 1.2_f64.ln(), 0.15);
        let at = u(eta);
        assert!((jet.mu - distribution.cdf(at)).abs() < 1e-10);
        assert!((jet.d1 - scale * distribution.pdf(at) * at * (1.0 - at)).abs() < 1e-10);
    }
}

#[test]
fn beta_logistic_parametric_fit_keeps_logit_scale_2902() {
    init_parallelism();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/gam-cli/tests/fixtures/bug_hunt_sas_link_cap_guard.csv");
    let mut reader = csv::Reader::from_path(&path).expect("read the #2685 fixture");
    let headers: Vec<String> = reader
        .headers()
        .expect("fixture headers")
        .iter()
        .map(|h| h.to_string())
        .collect();
    let rows: Vec<StringRecord> = reader.records().map(|r| r.expect("fixture row")).collect();
    let ds = encode_recordswith_inferred_schema(headers, rows).expect("encode the #2685 fixture");
    let result = fit_from_formula(
        "y ~ x",
        &ds,
        &FitConfig {
            family: Some("binomial".into()),
            link: Some("beta-logistic".into()),
            ..FitConfig::default()
        },
    )
    .expect("the standardized beta-logistic fit certifies on the #2685 fixture");
    let FitResult::Standard(fit) = result else {
        panic!("expected a standard beta-logistic fit")
    };
    assert!(
        matches!(fit.fit.fitted_link, FittedLinkState::BetaLogistic { .. }),
        "the fit must retain its estimated beta-logistic shape"
    );
    let design = build_term_collection_design(ds.values.view(), &fit.resolvedspec)
        .expect("frozen fixture design");
    let eta = design.design.apply(&fit.fit.beta);
    let max_eta = eta
        .iter()
        .fold(0.0_f64, |largest, &value| largest.max(value.abs()));
    let resolvable = -(f64::EPSILON / 2.0).ln();
    assert!(
        max_eta.is_finite() && max_eta < resolvable,
        "the standardized fit's linear predictor left logit's scale: max|eta| = {max_eta} \
         against the logistic resolution edge {resolvable} (the scale gauge reached 438.4)"
    );
}

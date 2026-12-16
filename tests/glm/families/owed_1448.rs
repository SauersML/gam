//! The smoothing parameters of a negative-binomial fit with estimated theta are
//! optimal for the theta it reports (#1448).
//!
//! `(rho, ln theta)` is one optimum of the LAML criterion, so refitting with theta
//! held at `theta_hat` must select the same `rho`. A search that holds an early
//! theta and re-estimates it once at the end misses by about 0.8 in log lambda on
//! this fixture: overdispersed counts with a strong, wiggly mean and a rich basis,
//! where theta still moves while the mean is being resolved.

use csv::StringRecord;
use gam::types::LikelihoodScaleMetadata;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Gamma, Poisson, Uniform};

const N: usize = 700;
const THETA_TRUE: f64 = 6.0;
/// Amplitude, period and baseline of the mean on the log scale.
const ETA_AMP: f64 = 2.5;
const ETA_PERIOD: f64 = 1.0;
const ETA_BASE: f64 = 3.0;
const SPLINE_K: usize = 20;
const SEED: u64 = 55;

/// Sample one NB2(mu, theta) count via the gamma-Poisson mixture:
/// lambda ~ Gamma(shape=theta, scale=mu/theta), y ~ Poisson(lambda), giving
/// Var(y) = mu + mu^2/theta.
fn sample_negbin(mu: f64, theta: f64, rng: &mut StdRng) -> f64 {
    let gamma = Gamma::new(theta, mu / theta).expect("gamma params valid");
    let lambda = gamma.sample(rng);
    let pois = Poisson::new(lambda.max(1e-12)).expect("poisson rate valid");
    pois.sample(rng)
}

#[test]
fn estimated_negbin_theta_and_smoothing_are_one_optimum_1448() {
    init_parallelism();

    // ---- synthesize strongly-overdispersed counts with a smooth mean -------
    let mut rng = StdRng::seed_from_u64(SEED);
    let ux = Uniform::new(0.0, 10.0).expect("uniform x");
    let mut x = vec![0.0_f64; N];
    let mut y = vec![0.0_f64; N];
    for i in 0..N {
        let xi = ux.sample(&mut rng);
        let eta = ETA_BASE + ETA_AMP * (xi * std::f64::consts::PI / ETA_PERIOD).sin();
        let mu = eta.exp();
        x[i] = xi;
        y[i] = sample_negbin(mu, THETA_TRUE, &mut rng);
    }

    let headers = vec!["x".to_string(), "y".to_string()];
    let rows: Vec<StringRecord> = (0..N)
        .map(|i| StringRecord::from(vec![x[i].to_string(), y[i].to_string()]))
        .collect();
    let ds = encode_recordswith_inferred_schema(headers, rows).expect("encode negbin dataset");

    // ---- Fit A: ESTIMATED theta (negative_binomial_theta = None) -----------
    let cfg_estimated = FitConfig {
        family: Some("negative-binomial".to_string()),
        negative_binomial_theta: None,
        ..FitConfig::default()
    };
    let formula = format!("y ~ s(x, k={SPLINE_K})");
    let FitResult::Standard(fit_est) =
        fit_from_formula(&formula, &ds, &cfg_estimated).expect("gam estimated-θ NB fit")
    else {
        panic!("negative-binomial GLM should produce a Standard fit");
    };
    let theta_hat = fit_est
        .fit
        .likelihood_scale
        .negbin_theta()
        .expect("estimated NB fit must report an estimated theta_hat");
    assert!(
        matches!(
            fit_est.fit.likelihood_scale,
            LikelihoodScaleMetadata::EstimatedNegBinTheta { .. }
        ),
        "Fit A must be in ESTIMATED-θ mode",
    );
    let rho_estimated = fit_est.fit.log_lambdas.clone();

    // Non-vacuity guard: the recovered θ̂ must be a genuinely finite, overdispersed
    // value: in the Poisson limit ρ would not depend on θ.
    assert!(
        theta_hat.is_finite() && (0.5..50.0).contains(&theta_hat),
        "fixture not exercising the NB θ path: θ̂={theta_hat:.4} is railed or degenerate \
         (expected a finite, overdispersed θ near θ_true={THETA_TRUE})",
    );

    // ---- Fit B: theta held FIXED at the estimated θ̂ ------------------------
    let cfg_fixed = FitConfig {
        family: Some("negative-binomial".to_string()),
        negative_binomial_theta: Some(theta_hat),
        ..FitConfig::default()
    };
    let FitResult::Standard(fit_fixed) =
        fit_from_formula(&formula, &ds, &cfg_fixed).expect("gam fixed-θ̂ NB fit")
    else {
        panic!("negative-binomial GLM should produce a Standard fit");
    };
    assert!(
        !matches!(
            fit_fixed.fit.likelihood_scale,
            LikelihoodScaleMetadata::EstimatedNegBinTheta { .. }
        ),
        "Fit B must be in FIXED-θ mode",
    );
    let rho_fixed = fit_fixed.fit.log_lambdas.clone();

    assert_eq!(
        rho_estimated.len(),
        rho_fixed.len(),
        "both fits share the same smooth structure ⇒ same ρ dimension",
    );
    const RHO_JOINT_STATIONARY_TOL: f64 = 0.05;
    for (k, (re, rf)) in rho_estimated.iter().zip(rho_fixed.iter()).enumerate() {
        let gap = (re - rf).abs();
        assert!(
            gap <= RHO_JOINT_STATIONARY_TOL,
            "component {k} of ρ is {re:.4} with θ estimated and {rf:.4} with θ fixed at the \
             reported θ̂={theta_hat:.4}: {gap:.4} > {RHO_JOINT_STATIONARY_TOL}",
        );
    }
}

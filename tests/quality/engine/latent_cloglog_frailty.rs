//! Binary data with an unobserved Gaussian frailty: the latent cloglog family
//! recovers the marginal probability, as well as a cloglog fit that ignores it.

use csv::StringRecord;
use gam::data::EncodedDataset;
use gam::estimate::FittedLinkState;
use gam::families::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};
use gam::matrix::LinearOperator;
use gam::mixture_link::inverse_link_mu_d1_for_inverse_link;
use gam::smooth::build_term_collection_design;
use gam::test_support::reference::rmse;
use gam::types::{InverseLink, StandardLink};
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal, Uniform};
use std::f64::consts::{PI, TAU};

/// Probability at `x` given a frailty; its marginal runs from 0.41 to 0.79.
fn conditional(x: f64, frailty: f64) -> f64 {
    -(-(1.5 * (PI * x).sin() - 0.8 + frailty).exp()).exp_m1()
}

/// The frailty N(0, 1) integrated out by the trapezoid rule.
fn marginal(x: f64) -> f64 {
    let nodes = (-160..=160).map(|node| node as f64 / 16.0);
    let sum: f64 = nodes
        .map(|z| conditional(x, z) * (-0.5 * z * z).exp())
        .sum();
    sum / 16.0 / TAU.sqrt()
}

/// Fitted probabilities at `x`, and whether the fit has the latent link.
fn fitted(data: &EncodedDataset, x: &[f64], config: &FitConfig) -> (Vec<f64>, bool) {
    let FitResult::Standard(fit) = fit_from_formula("y ~ s(x)", data, config).expect("the fit")
    else {
        panic!("not a standard fit")
    };
    let (link, latent) = match &fit.fit.fitted_link {
        FittedLinkState::LatentCLogLog { state } => (InverseLink::LatentCLogLog(*state), true),
        _ => (InverseLink::Standard(StandardLink::CLogLog), false),
    };
    let points = Array2::from_shape_fn((x.len(), 2), |(i, column)| match column {
        0 => x[i],
        _ => 0.0,
    });
    let design = build_term_collection_design(points.view(), &fit.resolvedspec)
        .expect("the design at the data");
    let eta = design.design.apply(&fit.fit.beta);
    let probability = |&eta: &f64| {
        inverse_link_mu_d1_for_inverse_link(&link, eta).expect("a probability").0
    };
    (eta.iter().map(probability).collect(), latent)
}

#[test]
fn latent_cloglog_recovers_the_marginal_probability() {
    init_parallelism();
    let mut rng = StdRng::seed_from_u64(20260622);
    let unit = Uniform::new(0.0, 1.0).expect("a valid range");
    let mut x = Vec::new();
    let mut rows = Vec::new();
    for _ in 0..2000 {
        let at: f64 = unit.sample(&mut rng);
        let frailty: f64 = StandardNormal.sample(&mut rng);
        let event = unit.sample(&mut rng) < conditional(at, frailty);
        let y = if event { "1" } else { "0" };
        rows.push(StringRecord::from(vec![at.to_string(), y.to_string()]));
        x.push(at);
    }
    let headers = ["x", "y"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("the table encodes");
    let truth: Vec<f64> = x.iter().map(|&x| marginal(x)).collect();

    let (probabilities, latent) = fitted(
        &data,
        &x,
        &FitConfig {
            family: Some("latent-cloglog-binomial".to_string()),
            frailty: FrailtySpec::HazardMultiplier {
                scale: FrailtyScale::Fixed { sigma: 1.0 },
                loading: HazardLoading::Full,
            },
            ..FitConfig::default()
        },
    );
    assert!(latent, "the fit has no latent link");
    let error = rmse(&probabilities, &truth);
    let (probabilities, latent) = fitted(
        &data,
        &x,
        &FitConfig {
            family: Some("binomial".to_string()),
            link: Some("cloglog".to_string()),
            ..FitConfig::default()
        },
    );
    assert!(!latent, "the plain fit has a latent link");
    let plain = rmse(&probabilities, &truth);
    println!("error of the marginal probability {error:.4}, ignoring frailty {plain:.4}");
    // Five effective coefficients on 2000 rows give about 0.023.
    assert!(error < 0.04, "error {error:.4}");
    assert!(error <= 1.02 * plain, "error {error:.4}, plain {plain:.4}");
}

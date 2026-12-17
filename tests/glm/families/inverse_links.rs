//! Inverse links far from zero, their averages over a normal linear predictor, and the links
//! that have parameters.

use super::estimated_dispersion::{information, inverse_gaussian, line};
use crate::common::{config, dataset, eta_at, fit_standard, grid};
use faer::Side;
use gam::FitConfig;
use gam::faer_ndarray::FaerCholesky;
use gam::families::survival::lognormal_kernel::latent_cloglog_jet5;
use gam::inference::quadrature::{
    QuadratureContext, integrated_family_moments_jet, integrated_inverse_link_mean_and_derivative,
};
use gam::mixture_link::{
    inverse_link_mu_d1_for_inverse_link, sas_link_state_from_raw, sas_log_delta_domain_bound,
    state_from_beta_logisticspec, state_from_sasspec, state_fromspec,
};
use gam::pirls::update_glmvectors_by_family;
use gam::test_support::reference::rmse;
use gam::test_support::rng::{Distributions, TestRng};
use gam::types::{
    GlmLikelihoodSpec, InverseLink, LatentCLogLogState, LikelihoodSpec, LinkComponent,
    LinkFunction, MixtureLinkSpec, ResponseFamily, SasLinkSpec, StandardLink,
};
use gam_math::special::logistic;
use ndarray::{Array1, array};
use statrs::distribution::{ContinuousCDF, Normal};
use std::f64::consts::{E, FRAC_2_PI, PI, TAU};

/// The means of a link without parameters, as fits and predictions read them.
fn means(link: StandardLink, eta: &[f64]) -> Vec<f64> {
    let link = InverseLink::Standard(link);
    let mean = |&eta: &f64| inverse_link_mu_d1_for_inverse_link(&link, eta).expect("a mean").0;
    eta.iter().map(mean).collect()
}

/// All probabilities below exp(-50) were once the same, and those below exp(-36) had no
/// digits left (#344, #746, #756).
#[test]
fn small_complementary_log_log_probabilities_keep_their_digits() {
    let probabilities = |eta: &[f64]| means(StandardLink::CLogLog, eta);
    let eta: Vec<f64> = (-1400..=6).map(|i| 0.5 * f64::from(i)).collect();
    let p = probabilities(&eta);
    for (eta, p) in eta.iter().zip(&p) {
        let expected = -(-eta.exp()).exp_m1();
        assert!((p - expected).abs() <= 1e-12 * expected, "{p:e} at {eta}, not {expected:e}");
    }
    assert!(p.windows(2).all(|pair| pair[0] < pair[1]), "not increasing: {p:?}");
    let high = probabilities(&[5.0, 20.0, 100.0, 709.0, 710.0, 1000.0, f64::INFINITY]);
    assert!(high.iter().all(|&p| p == 1.0), "{high:?}");
    let low = probabilities(&[-745.0, -750.0, -1000.0, f64::NEG_INFINITY]);
    assert!(low.iter().all(|p| (0.0..1e-300).contains(p)), "{low:?}");
}

/// A probability made of `1 + erf` is 0 from -9 on (#351).
#[test]
fn small_probit_probabilities_keep_their_digits() {
    let normal = Normal::new(0.0, 1.0).expect("a normal law");
    let eta: Vec<f64> = (-48..=48).map(|i| 0.25 * f64::from(i)).collect();
    let p = means(StandardLink::Probit, &eta);
    for ((eta, p), other) in eta.iter().zip(&p).zip(p.iter().rev()) {
        let expected = normal.cdf(*eta);
        assert!((p - expected).abs() <= 1e-9 * expected, "{p:e} at {eta}, not {expected:e}");
        assert!((p + other - 1.0).abs() < 1e-12, "{p} at {eta} and {other} on the other side");
    }
    assert!(p[..=48].windows(2).all(|pair| pair[0] < pair[1]), "not increasing: {p:?}");
}

/// The lower tail of a Cauchy law is `1/(πx)`, which `1/2 - atan(x)/π` rounds to 0.
#[test]
fn small_cauchit_probabilities_keep_their_digits() {
    for x in [1e8, 1e20, 1e300] {
        let p = means(StandardLink::Cauchit, &[-x])[0];
        assert!((p * x * PI - 1.0).abs() < 2e-14, "{p:e} at -{x:e}");
    }
}

#[test]
fn working_values_are_finite_for_extreme_predictors() {
    let y = array![0.0, 1.0, 0.0, 1.0, 1.0];
    let eta = array![-100.0, -20.0, 0.0, 20.0, 100.0];
    for (link, middle, weight) in [
        (StandardLink::Probit, 0.5, Some(FRAC_2_PI)),
        (StandardLink::CLogLog, 1.0 - 1.0 / E, None),
    ] {
        let family = LikelihoodSpec::new(ResponseFamily::Binomial, InverseLink::Standard(link));
        let family = GlmLikelihoodSpec::canonical(family);
        let [mut mu, mut weights, mut working] = [(); 3].map(|()| Array1::zeros(5));
        let ones = Array1::ones(5);
        update_glmvectors_by_family(
            y.view(),
            &eta,
            &family,
            ones.view(),
            &mut mu,
            &mut weights,
            &mut working,
        )
        .expect("working values");
        assert!(mu[0] >= 0.0 && mu[1] < 1e-6 && mu[3] > 1.0 - 1e-6 && mu[4] <= 1.0, "{mu}");
        assert!(mu.windows(2).into_iter().all(|pair| pair[0] <= pair[1]), "{mu}");
        assert!((mu[2] - middle).abs() < 1e-9, "the mean at 0 is {}, not {middle}", mu[2]);
        assert!(weights.iter().all(|w| w.is_finite() && *w >= 0.0), "{weights}");
        assert!(weights[0] < 1e-6 && weights[4] < 1e-6, "{weights}");
        assert!(weight.is_none_or(|weight| (weights[2] - weight).abs() < 1e-10), "{weights}");
        // The working response lies on the side of the predictor where the response is.
        assert!(working.iter().all(|z| z.is_finite()), "{working}");
        let pull = (&y - &mu) * (&working - &eta);
        assert!(pull.iter().all(|&pull| pull >= -1e-12), "{working} from {eta}");
    }
}

/// A step of Fisher scoring from the fitted line goes nowhere, so the line has the largest
/// likelihood. The mean is `η⁻ᵃ`, and the variance is proportional to its power `p`.
#[test]
fn a_line_with_a_reciprocal_link_has_the_largest_likelihood() {
    type Response = fn(&mut TestRng, f64) -> f64;
    let gaussian: Response = |rng, mean| mean + 0.1 * rng.normal();
    let gamma: Response = |rng, mean| rng.gamma(5.0, mean / 5.0);
    let wald: Response = |rng, mean| inverse_gaussian(rng, mean, 0.2);
    for (family, link, a, p, respond) in [
        ("gaussian", "inverse", 1.0, 0, gaussian),
        ("gamma", "inverse", 1.0, 2, gamma),
        ("inverse-gaussian", "inverse-squared", 0.5, 3, wald),
    ] {
        let mut rng = TestRng::new(2026);
        let x: Vec<f64> = (0..800).map(|_| rng.unit()).collect();
        let y: Vec<f64> =
            x.iter().map(|x| respond(&mut rng, (1.0 + 0.8 * x).powf(-a))).collect();
        let given = FitConfig { link: Some(link.to_string()), ..config(family) };
        let (fit, [basis, _]) = line(&x, &y, &given);
        let eta = basis.dot(&fit.fit.beta);
        let mean = eta.mapv(|eta| eta.powf(-a));
        let slope = eta.mapv(|eta| -a * eta.powf(-a - 1.0));
        let pull = &slope / &mean.mapv(|mean| mean.powi(p));
        let score = basis.t().dot(&((Array1::from(y) - &mean) * &pull));
        let factor = information(&basis, pull * &slope).cholesky(Side::Lower);
        let step = factor.expect("a positive definite matrix").solvevec(&score);
        for (step, beta) in step.iter().zip(&fit.fit.beta) {
            assert!(step.abs() <= 1e-6 * beta.abs(), "{family}: {beta} is off by {step:e}");
        }
    }
}

/// The noise is 0.17 to 0.41, and the curve about 0.18 around its mean.
#[test]
fn a_wave_with_an_inverse_gaussian_response_is_recovered() {
    let mut rng = TestRng::new(3);
    let x = grid(600);
    let truth: Vec<f64> =
        x.iter().map(|x| (1.5 + 0.8 * (TAU * x).sin()).powf(-0.5)).collect();
    let y: Vec<f64> = truth.iter().map(|&mean| inverse_gaussian(&mut rng, mean, 0.1)).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let links: [(&str, fn(f64) -> f64); 2] =
        [("inverse-squared", |eta| eta.powf(-0.5)), ("log", f64::exp)];
    for (link, mean) in links {
        let given = FitConfig { link: Some(link.to_string()), ..config("inverse-gaussian") };
        let fit = fit_standard("y ~ s(x)", &data, &given);
        let fitted: Vec<f64> = eta_at(&fit, 2, &[(0, &x)]).into_iter().map(mean).collect();
        let error = rmse(&fitted, &truth);
        eprintln!("{link}: the error is {error}");
        assert!(error < 0.06, "{link}: the error is {error}");
    }
}

/// The means of an inverse link and of its slope for a normal predictor, by the trapezoid
/// rule.
fn averages(link: fn(f64) -> [f64; 2], mu: f64, sigma: f64) -> [f64; 2] {
    let step = 5e-4;
    let mut sums = [0.0; 2];
    for i in -20_000..=20_000 {
        let z = step * f64::from(i);
        let weight = step * (-0.5 * z * z).exp() / TAU.sqrt();
        for (sum, value) in sums.iter_mut().zip(link(mu + sigma * z)) {
            *sum += weight * value;
        }
    }
    sums
}

/// The slope of the logit once was twice too large for small deviations, its mean off by 0.1
/// for large ones, and the slope of the complementary log-log fell to 0 there.
#[test]
fn averages_over_a_normal_predictor_are_those_of_the_integral() {
    let logit: fn(f64) -> [f64; 2] = |x| [logistic(x), logistic(x) * logistic(-x)];
    let cloglog: fn(f64) -> [f64; 2] = |x| [-(-x.exp()).exp_m1(), (x - x.exp()).exp()];
    let context = QuadratureContext::new();
    let library = |link, mu, sigma| {
        let result = integrated_inverse_link_mean_and_derivative(&context, link, mu, sigma);
        let result = result.expect("averages");
        [result.mean, result.dmean_dmu]
    };
    let mut results = Vec::new();
    let small = [(0.0, 0.3), (0.0, 0.4), (0.0, 0.5)];
    let large = [(3.0, 3.0), (4.0, 4.0), (2.0, 5.0), (5.0, 5.0)];
    for (mu, sigma) in small.into_iter().chain(large) {
        results.push(("logit", mu, sigma, library(LinkFunction::Logit, mu, sigma), logit));
    }
    for (mu, sigma) in [(1.0, 4.0), (0.5, 4.0), (-1.0, 4.0), (0.0, 4.0)] {
        results.push(("cloglog", mu, sigma, library(LinkFunction::CLogLog, mu, sigma), cloglog));
    }
    for (mu, sigma) in [(0.0, 8.0), (0.0, 12.0), (10.0, 10.0), (-2.0, 30.0)] {
        let jet = latent_cloglog_jet5(&context, mu, sigma).expect("averages");
        results.push(("latent cloglog", mu, sigma, [jet.mean, jet.d1], cloglog));
    }
    for (link, mu, sigma, got, function) in results {
        let expected = averages(function, mu, sigma);
        let near = got.iter().zip(&expected).all(|(got, expected)| (got - expected).abs() < 1e-4);
        assert!(near, "{link} with mean {mu} and deviation {sigma}: {got:?}, not {expected:?}");
    }
}

#[test]
fn integrated_family_moments_jet_matches_lognormal_mean_for_poisson_log_link() {
    let context = QuadratureContext::new();
    let link = InverseLink::Standard(StandardLink::Log);
    let family = GlmLikelihoodSpec::canonical(LikelihoodSpec::new(ResponseFamily::Poisson, link));
    for i in 0..32 {
        let eta = -2.0 + 4.0 * f64::from(13 * i % 32) / 31.0;
        let sigma = 0.01 + 1.19 * f64::from(i) / 31.0;
        let mean = integrated_family_moments_jet(&context, &family, eta, sigma);
        let ratio = mean.expect("averages").mean / (eta + 0.5 * sigma * sigma).exp();
        assert!((ratio - 1.0).abs() < 2e-8, "mean {eta}, deviation {sigma}: off by {ratio}");
    }
}

#[test]
fn links_with_a_parameter_are_distribution_functions() {
    let sas = sas_link_state_from_raw(0.7, 2.0).expect("a link");
    let latent = LatentCLogLogState::new(1.0).expect("a link");
    for link in [InverseLink::Sas(sas), InverseLink::LatentCLogLog(latent)] {
        let mean = |eta: f64| inverse_link_mu_d1_for_inverse_link(&link, eta).expect("a mean").0;
        let p: Vec<f64> = (-500..=500).map(|i| mean(0.08 * f64::from(i))).collect();
        assert!(p.windows(2).all(|pair| pair[0] <= pair[1] + 1e-15), "{link:?} falls: {p:?}");
        assert!(p.iter().all(|p| (0.0..=1.0).contains(p)), "{link:?} leaves [0, 1]: {p:?}");
        let ends = [-1e6, 1e6].map(mean);
        assert!(ends[0] <= 1e-12 && ends[1] >= 1.0 - 1e-12, "{link:?} ends at {ends:?}");
    }
}

/// The last logarithm of a weight is 0. A blend of links that have no name of their own could
/// not be saved.
#[test]
fn a_blend_has_weights_that_sum_to_one_and_a_named_link() {
    let blend = |components: &[LinkComponent], logs: Array1<f64>| {
        state_fromspec(&MixtureLinkSpec { components: components.to_vec(), initial_rho: logs })
    };
    let named = [LinkComponent::Probit, LinkComponent::Logit, LinkComponent::CLogLog];
    let weights = blend(&named, array![2.0, -1.0]).expect("a blend").pi;
    let terms = [2.0, -1.0, 0.0].map(f64::exp);
    for (weight, term) in weights.iter().zip(terms) {
        assert!((weight - term / terms.iter().sum::<f64>()).abs() < 1e-12, "{weights}");
    }
    let error = blend(&[LinkComponent::Cauchit, LinkComponent::LogLog], array![0.0]);
    let error = error.expect_err("no named link").to_ascii_lowercase();
    assert!(error.contains("cauchit") || error.contains("loglog"), "{error}");
}

#[test]
fn the_exponent_of_a_link_is_bounded() {
    let far = SasLinkSpec { initial_epsilon: 0.3, initial_log_delta: 100.0 };
    let most = sas_log_delta_domain_bound().exp();
    for link in [state_from_sasspec(far), state_from_beta_logisticspec(far)] {
        let delta = link.expect("a link").delta;
        assert!((delta - most).abs() <= 1e-12, "{delta} is not {most}");
    }
}

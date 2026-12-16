//! Inverse links far from zero, and their averages over a normal linear predictor.

use gam::families::inverse_link::apply_inverse_link_vec;
use gam::families::survival::lognormal_kernel::latent_cloglog_jet5;
use gam::inference::quadrature::{QuadratureContext, integrated_inverse_link_mean_and_derivative};
use gam::pirls::update_glmvectors_by_family;
use gam::types::{
    GlmLikelihoodSpec, InverseLink, LikelihoodSpec, LinkFunction, ResponseFamily, StandardLink,
};
use gam_math::special::logistic;
use ndarray::{Array1, array};
use statrs::distribution::{ContinuousCDF, Normal};
use std::f64::consts::{E, FRAC_2_PI, TAU};

/// All probabilities below exp(-50) were once the same, and those below exp(-36) had no
/// digits left (#344, #746, #756).
#[test]
fn small_complementary_log_log_probabilities_keep_their_digits() {
    let probabilities =
        |eta: &[f64]| apply_inverse_link_vec(eta, "cloglog").expect("probabilities");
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
    let p = apply_inverse_link_vec(&eta, "probit").expect("probabilities");
    for ((eta, p), other) in eta.iter().zip(&p).zip(p.iter().rev()) {
        let expected = normal.cdf(*eta);
        assert!((p - expected).abs() <= 1e-9 * expected, "{p:e} at {eta}, not {expected:e}");
        assert!((p + other - 1.0).abs() < 1e-12, "{p} at {eta} and {other} on the other side");
    }
    assert!(p[..=48].windows(2).all(|pair| pair[0] < pair[1]), "not increasing: {p:?}");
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

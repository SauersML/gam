//! [`likelihood_rows`] is one function per family: every derivative it returns is the derivative of
//! the entry before it, starting from the log-likelihood.

use super::*;
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, SasLinkSpec, StandardLink};

fn rows(likelihood: &GlmLikelihoodSpec, y: f64, eta: f64, weight: f64) -> LikelihoodRows {
    let [y, eta, weight] = [y, eta, weight].map(|value| Array1::from_elem(1, value));
    likelihood_rows(y.view(), &eta, weight.view(), likelihood).expect("the row is representable")
}

/// `[ℓ, ℓ′, ℓ″, ℓ‴, ℓ⁗, ℓ⁽⁵⁾]` of a single row.
fn derivatives(rows: &LikelihoodRows) -> [f64; 6] {
    let [w, w1, w2, w3] = [0, 1, 2, 3].map(|order| -rows.observed[order][0]);
    [rows.log_likelihood, rows.score[0], w, w1, w2, w3]
}

fn check(likelihood: &GlmLikelihoodSpec, y: f64, eta: f64) {
    let label = format!("{:?} at y = {y}, eta = {eta}", likelihood.spec);
    let (h, weight) = (2e-3, 1.7);
    let center = rows(likelihood, y, eta, weight);
    let at = |step: f64| derivatives(&rows(likelihood, y, eta + step * h, weight));
    let [far_left, left, right, far_right] = [-2.0, -1.0, 1.0, 2.0].map(at);
    let got = derivatives(&center);
    for order in 1..6 {
        let below = |side: &[f64; 6]| side[order - 1];
        let slope = (below(&far_left) - 8.0 * below(&left) + 8.0 * below(&right)
            - below(&far_right))
            / (12.0 * h);
        assert!(
            (got[order] - slope).abs() <= 1e-7 * (1.0 + slope.abs()),
            "{label}: derivative {order} is {}, the difference below it {slope}",
            got[order]
        );
    }
    let newton = eta + center.score[0] / center.expected[0];
    assert!(
        (center.response[0] - newton).abs() <= 1e-10 * (1.0 + newton.abs()),
        "{label}: working response {} against {newton}",
        center.response[0]
    );
}

#[test]
fn each_family_has_rows_that_are_the_derivatives_of_its_log_likelihood() {
    use ResponseFamily as Family;
    use StandardLink as Link;
    let positive = [
        (Family::Poisson, Link::Log),
        (Family::Poisson, Link::Sqrt),
        (Family::Gamma, Link::Log),
        (Family::Gamma, Link::Inverse),
        (Family::InverseGaussian, Link::Log),
        (Family::InverseGaussian, Link::InverseSquared),
        (Family::Tweedie { p: 1.45 }, Link::Log),
        (Family::NegativeBinomial { theta: 1.8, theta_fixed: true }, Link::Log),
        (Family::Gaussian, Link::Identity),
        (Family::Gaussian, Link::Inverse),
        (Family::StudentT { sigma: 0.8, nu: 5.0 }, Link::Identity),
    ];
    for (response, link) in positive {
        let spec = LikelihoodSpec::try_new(response, InverseLink::Standard(link)).expect("legal");
        for (y, eta) in [(3.0, 0.7), (1.0, 1.4)] {
            check(&GlmLikelihoodSpec::canonical(spec.clone()), y, eta);
        }
    }
    let zero = [Family::Poisson, Family::Tweedie { p: 1.45 }];
    for response in zero {
        let spec = LikelihoodSpec::new(response, InverseLink::Standard(Link::Log));
        check(&GlmLikelihoodSpec::canonical(spec), 0.0, -0.4);
    }
    let beta = LikelihoodSpec::new(Family::Beta { phi: 3.5 }, InverseLink::Standard(Link::Logit));
    check(&GlmLikelihoodSpec::canonical(beta), 0.35, -0.3);

    let shape = SasLinkSpec { initial_epsilon: 0.3, initial_log_delta: -0.2 };
    let sas = crate::mixture_link::state_from_sasspec(shape).expect("a SAS link");
    let beta_logistic =
        crate::mixture_link::state_from_beta_logisticspec(shape).expect("a beta-logistic link");
    let links = [Link::Logit, Link::Probit, Link::CLogLog, Link::LogLog, Link::Cauchit]
        .map(InverseLink::Standard)
        .into_iter()
        .chain([InverseLink::Sas(sas), InverseLink::BetaLogistic(beta_logistic)]);
    for link in links {
        let likelihood = GlmLikelihoodSpec::canonical(LikelihoodSpec::new(Family::Binomial, link));
        // The outer places are on both sides of the series of a small cloglog or loglog probability.
        for eta in [-5.0, -2.5, -0.25, 0.7, 2.5, 5.0] {
            for y in [0.0, 0.3, 1.0] {
                check(&likelihood, y, eta);
            }
        }
    }
}

/// A profiled Gaussian has no variance of its own: its rows are those of unit variance. A given
/// variance divides all of them.
#[test]
fn gaussian_rows_carry_the_variance_they_are_given() {
    let spec = LikelihoodSpec::gaussian_identity();
    let profiled = rows(&GlmLikelihoodSpec::canonical(spec.clone()), 1.3, 0.4, 2.0);
    let scale = gam_problem::LikelihoodScaleMetadata::FixedDispersion { phi: 4.0 };
    let given = GlmLikelihoodSpec::try_new(spec, scale).expect("a given variance");
    let given = rows(&given, 1.3, 0.4, 2.0);
    let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-15, "{a} against {b}");
    close(profiled.log_likelihood, -0.81);
    close(profiled.score[0], 1.8);
    close(profiled.expected[0], 2.0);
    close(given.log_likelihood, profiled.log_likelihood / 4.0);
    close(given.score[0], profiled.score[0] / 4.0);
    close(given.observed[0][0], profiled.observed[0][0] / 4.0);
}

/// A weight of zero takes a row out: nobody reads its response. A row that counts needs one.
#[test]
fn a_row_without_weight_is_not_read() {
    let likelihood = GlmLikelihoodSpec::canonical(LikelihoodSpec::gaussian_identity());
    let out = rows(&likelihood, f64::NAN, 0.4, 0.0);
    assert_eq!([out.log_likelihood, out.score[0], out.expected[0], out.observed[0][0]], [0.0; 4]);
    assert_eq!(out.response[0], 0.4);
    let one = |value: f64| Array1::from_elem(1, value);
    let refused = |y: f64, weight: f64| {
        likelihood_rows(one(y).view(), &one(0.4), one(weight).view(), &likelihood).is_err()
    };
    assert!(refused(f64::NAN, 1.0) && refused(1.0, -1.0) && refused(1.0, f64::NAN));
}

/// A tiny weight and a huge mean, or the other way round, balance before either is judged.
#[test]
fn log_link_rows_weigh_their_tails_before_they_leave_the_range() {
    let poisson = GlmLikelihoodSpec::canonical(LikelihoodSpec::poisson_log());
    let poisson = rows(&poisson, 0.0, 700.0, 1e-300);
    assert!(poisson.expected[0] > 1.0 && poisson.score[0] < -1.0);
    let gamma = GlmLikelihoodSpec::canonical(LikelihoodSpec::gamma_log());
    let gamma = rows(&gamma, 1.0, -700.0, 1e-300);
    assert!(gamma.observed[0][0] > 1.0 && gamma.score[0] > 1.0);
}

/// The reciprocal links end at zero, and the inner solver shortens a step that leaves them.
#[test]
fn a_reciprocal_link_names_its_domain() {
    for (response, link) in [
        (ResponseFamily::Gamma, StandardLink::Inverse),
        (ResponseFamily::InverseGaussian, StandardLink::InverseSquared),
    ] {
        let likelihood = GlmLikelihoodSpec::canonical(LikelihoodSpec::new(response, InverseLink::Standard(link)));
        for eta in [0.0, -0.3] {
            let one = |value: f64| Array1::from_elem(1, value);
            let refusal = likelihood_rows(one(2.0).view(), &one(eta), one(1.0).view(), &likelihood);
            assert!(matches!(refusal, Err(EstimationError::InverseLinkDomainViolation { .. })));
        }
    }
}

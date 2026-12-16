//! Binomial fits with each link, as it is and with a flexible part.

use crate::common::{config, dataset, fit_standard};
use gam::test_support::rng::TestRng;
use gam_math::probability::normal_cdf;
use gam_math::special::logistic;
use gam_predict::predict_gam;
use ndarray::Array1;
use std::f64::consts::PI;

/// The log-log and the Cauchy link could be named but not fitted (#2158).
#[test]
fn a_binomial_fit_uses_the_link_it_was_asked_for() {
    let n = 4000;
    let mut rng = TestRng::new(2158);
    let [x, uniform] = [(3.0, -1.5), (1.0, 0.0)]
        .map(|(width, from)| -> Vec<f64> { (0..n).map(|_| from + width * rng.unit()).collect() });
    let links: [(&str, fn(f64) -> f64); 5] = [
        ("logit", logistic),
        ("probit", normal_cdf),
        ("cloglog", |eta| -(-eta.exp()).exp_m1()),
        ("loglog", |eta| (-(-eta).exp()).exp()),
        ("cauchit", |eta| 0.5 + eta.atan() / PI),
    ];
    let truth = [0.3, 1.2];
    for (link, inverse) in links {
        let hit = |(x, uniform): (&f64, &f64)| {
            f64::from(*uniform < inverse(truth[0] + truth[1] * x))
        };
        let y: Vec<f64> = x.iter().zip(&uniform).map(hit).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        let formula = format!("y ~ x + link(type={link})");
        let fit = fit_standard(&formula, &data, &config("binomial"));
        let design = fit.design.design.to_dense();
        let fit = fit.fit;
        let family = fit.likelihood_family.clone().expect("a family");
        assert_eq!(family.link.link_function().name(), link);
        let errors = fit.beta_standard_errors().expect("standard errors");
        for ((beta, truth), error) in fit.beta.iter().zip(truth).zip(errors) {
            assert!((beta - truth).abs() <= 4.5 * error, "{link}: {beta} ± {error}, not {truth}");
        }

        // A logit fits data of the Cauchy link with nearly the same coefficients, but not with
        // the same probabilities.
        let offset = Array1::zeros(n);
        let eta = design.dot(&fit.beta);
        let mean = predict_gam(design, fit.beta.view(), offset.view(), family);
        let mean = mean.expect("probabilities").mean;
        let mut deviance = 0.0;
        for ((eta, mean), y) in eta.iter().zip(&mean).zip(y) {
            let p = inverse(*eta);
            assert!((mean - p).abs() <= 1e-12, "{link}: {mean} at {eta}, not {p}");
            deviance -= 2.0 * if y == 1.0 { p.ln() } else { (1.0 - p).ln() };
        }
        let gap = (fit.deviance - deviance).abs();
        assert!(gap <= 1e-9 * deviance, "{link}: {}, not {deviance}", fit.deviance);
    }
}

/// The same two links were accepted as the base of a flexible one and failed inside the solver
/// (#2155).
#[test]
fn a_flexible_link_keeps_its_base() {
    let mut rng = TestRng::new(2155);
    let [mut x, mut y] = [(); 2].map(|()| Vec::new());
    for _ in 0..600 {
        let at = 4.0 * rng.unit() - 2.0;
        x.push(at);
        y.push(f64::from(rng.unit() < logistic(0.8 * at)));
    }
    let data = dataset(&[("x", &x), ("y", &y)]);
    let [first, others @ ..] = ["cloglog", "loglog", "cauchit"].map(|link| {
        let formula = format!("y ~ x + link(type=flexible({link}))");
        let fit = fit_standard(&formula, &data, &config("binomial"));
        assert!(fit.wiggle_degree.is_some() && fit.wiggle_knots.is_some(), "{link}: not flexible");
        assert!(fit.fit.deviance.is_finite(), "{link}: {}", fit.fit.deviance);
        fit.fit.beta
    });
    for other in others {
        assert_eq!(other.len(), first.len());
        let gap = (&other - &first).mapv(f64::abs).fold(0.0_f64, |a, b| a.max(*b));
        assert!(gap > 1e-4, "{other} is the fit with another base");
    }
}

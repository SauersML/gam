//! The derivatives of the smoothing criterion read the third and fourth derivatives of a
//! log-likelihood, for each response under each link.

use crate::estimate::criterion_fixture::{CriterionFixture, Probe};
use crate::mixture_link::inverse_link_jet_for_inverse_link;
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};

/// 240 rows whose two covariates fill the unit square evenly. An intercept and six bumps along
/// each covariate, under a second-difference penalty of their own. The linear predictor is
/// `level + swing·s` with a signal `s` between −1.5 and 1.5, and the noise is of the kind that the
/// response allows.
fn two_smooths(
    response: ResponseFamily,
    link: StandardLink,
    [level, swing]: [f64; 2],
) -> CriterionFixture {
    const BUMPS: usize = 6;
    let (n, link) = (240, InverseLink::Standard(link));
    let covariates =
        |row: usize| [0.618_033_988_75, 0.754_877_666_25].map(|by| (row as f64 * by).fract());
    let x = Array2::from_shape_fn((n, 1 + 2 * BUMPS), |(row, column)| {
        let Some(bump) = column.checked_sub(1) else { return 1.0 };
        let centre = (bump % BUMPS) as f64 / (BUMPS - 1) as f64;
        (-((covariates(row)[bump / BUMPS] - centre) / 0.18).powi(2) / 2.0).exp()
    });
    let mut rng = StdRng::seed_from_u64(17);
    let y = Array1::from_shape_fn(n, |row| {
        let [first, second] = covariates(row);
        let signal = 0.9 * (std::f64::consts::TAU * first).sin() + 1.2 * (second - 0.5);
        let mean = inverse_link_jet_for_inverse_link(&link, level + swing * signal)
            .expect("a predictor inside the domain of the link")
            .mu;
        let noise: f64 = StandardNormal.sample(&mut rng);
        match response {
            ResponseFamily::Gaussian => mean * (1.0 + 0.05 * noise),
            ResponseFamily::Binomial => {
                f64::from(u8::from(gam_math::probability::normal_cdf(noise) < mean))
            }
            ResponseFamily::Poisson => (mean + mean.sqrt() * noise).round().max(0.0),
            _ => mean * (0.5 * noise - 0.125).exp(),
        }
    });
    let bend = gam_linalg_test_support::coefficient_difference_penalty(BUMPS, 2);
    let penalties = [1..1 + BUMPS, 1 + BUMPS..1 + 2 * BUMPS]
        .map(|columns| (BlockwisePenalty::new(columns, bend.clone()), 2));
    CriterionFixture::new(x, y, Vec::from(penalties), LikelihoodSpec::new(response, link))
}

/// A scale is held, as a search for the strengths holds it.
#[test]
fn the_derivatives_are_exact_for_every_response_and_link() {
    use ResponseFamily::{Binomial, Gamma, Gaussian, InverseGaussian, Poisson};
    use StandardLink::{CLogLog, Identity, Inverse, InverseSquared, Log, Logit, Probit, Sqrt};
    for (response, link, predictor, scale) in [
        (Binomial, Logit, [0.0, 1.0], None),
        (Binomial, Probit, [0.0, 1.0], None),
        (Binomial, CLogLog, [-0.4, 1.0], None),
        (Binomial, Log, [-1.2, 0.4], None),
        (Poisson, Log, [0.6, 0.7], None),
        (Poisson, Identity, [4.0, 1.5], None),
        (Poisson, Sqrt, [2.0, 0.5], None),
        (Poisson, Inverse, [0.3, 0.1], None),
        (Poisson, InverseSquared, [0.1, 0.03], None),
        (Gaussian, Log, [0.5, 0.3], Some(0.0025)),
        (Gaussian, Sqrt, [1.5, 0.3], Some(0.0025)),
        (Gaussian, InverseSquared, [1.0, 0.3], Some(0.0025)),
        (Gamma, Log, [0.3, 0.6], Some(2.0)),
        (Gamma, Identity, [2.0, 0.8], Some(2.0)),
        (Gamma, Sqrt, [1.5, 0.3], Some(2.0)),
        (Gamma, InverseSquared, [1.0, 0.3], Some(2.0)),
        (InverseGaussian, Identity, [1.5, 0.5], Some(0.3)),
        (InverseGaussian, Sqrt, [1.2, 0.25], Some(0.3)),
        (InverseGaussian, Inverse, [1.0, 0.3], Some(0.3)),
    ] {
        let name = format!("{response:?} under {link:?}");
        let mut fit = two_smooths(response, link, predictor);
        if let Some(scale) = scale {
            fit.config.likelihood = fit.config.likelihood.with_scale_held(scale);
        }
        for at in [vec![0.5, -0.5], vec![3.0, 1.5]] {
            Probe {
                name: name.clone(),
                fit: fit.clone(),
                searched: None,
                at,
                gradient: (1e-4, 5e-6),
                hessian: Some((1e-4, 1e-4)),
            }
            .check();
        }
    }
}

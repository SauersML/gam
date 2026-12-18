//! The residuals against the formulas of a textbook, written out here from `(y, μ)`.

use super::*;
use gam_problem::{GlmLikelihoodSpec, InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use ndarray::array;

/// A family with its link, and four rows of it.
struct Case {
    response: ResponseFamily,
    link: StandardLink,
    mean: fn(f64) -> f64,
    /// `dμ/dη` and `V(μ)`, both by `μ`.
    slope: fn(f64) -> f64,
    variance: fn(f64) -> f64,
    /// The deviance of one observation `y` of weight one at `μ`.
    deviance: fn(f64, f64) -> f64,
    /// `y`, `η` and the weight.
    rows: [[f64; 3]; 4],
}

#[test]
fn every_residual_is_that_of_the_textbook() {
    for case in [
        Case {
            response: ResponseFamily::Gaussian,
            link: StandardLink::Identity,
            mean: |eta| eta,
            slope: |_| 1.0,
            variance: |_| 1.0,
            deviance: |y, mu| (y - mu).powi(2),
            rows: [[1.5, 1.0, 1.0], [-0.25, 0.5, 4.0], [3.0, 2.0, 0.25], [0.0, 0.75, 0.0]],
        },
        Case {
            response: ResponseFamily::Poisson,
            link: StandardLink::Log,
            mean: f64::exp,
            slope: |mu| mu,
            variance: |mu| mu,
            deviance: |y, mu| 2.0 * (if y == 0.0 { 0.0 } else { y * (y / mu).ln() } - (y - mu)),
            rows: [[0.0, 0.3, 1.0], [1.0, -0.2, 2.0], [4.0, 1.1, 1.0], [2.0, 0.693, 0.5]],
        },
        Case {
            response: ResponseFamily::Gamma,
            link: StandardLink::Log,
            mean: f64::exp,
            slope: |mu| mu,
            variance: |mu| mu * mu,
            deviance: |y, mu| 2.0 * ((y - mu) / mu - (y / mu).ln()),
            rows: [[0.5, 0.1, 1.0], [2.0, 0.9, 1.0], [7.5, 1.6, 3.0], [1.0, -0.4, 0.5]],
        },
        Case {
            response: ResponseFamily::Binomial,
            link: StandardLink::Logit,
            mean: |eta| 1.0 / (1.0 + (-eta).exp()),
            slope: |mu| mu * (1.0 - mu),
            variance: |mu| mu * (1.0 - mu),
            deviance: |y, mu| -2.0 * (if y == 1.0 { mu } else { 1.0 - mu }).ln(),
            rows: [[0.0, -1.2, 1.0], [1.0, 0.4, 1.0], [1.0, 2.5, 2.0], [0.0, 0.8, 1.0]],
        },
    ] {
        let link = InverseLink::Standard(case.link);
        let likelihood = LikelihoodSpec::new(case.response.clone(), link.clone());
        let likelihood = GlmLikelihoodSpec::canonical(likelihood);
        let column = |k: usize| Array1::from_iter(case.rows.iter().map(|row| row[k]));
        let (y, eta, w) = (column(0), column(1), column(2));
        for kind in ResidualKind::ALL {
            let got = glm_residuals(y.view(), eta.view(), w.view(), &likelihood, &link, kind);
            for (&[y, eta, w], &got) in case.rows.iter().zip(&got.expect("the residuals")) {
                let mu = (case.mean)(eta);
                let wanted = match kind {
                    ResidualKind::Response => y - mu,
                    ResidualKind::Working => (y - mu) / (case.slope)(mu),
                    ResidualKind::Pearson => (y - mu) * (w / (case.variance)(mu)).sqrt(),
                    ResidualKind::Deviance => {
                        (y - mu).signum() * (w * (case.deviance)(y, mu)).sqrt()
                    }
                };
                assert!(
                    (got - wanted).abs() <= 1e-12 * (1.0 + wanted.abs()),
                    "{kind} residual of {:?} at y {y}, η {eta}: {got}, not {wanted}",
                    case.response
                );
            }
        }
    }
}

#[test]
fn residual_kind_names_round_trip_and_unknown_names_are_refused() {
    for kind in ResidualKind::ALL {
        assert_eq!(kind.name().parse::<ResidualKind>(), Ok(kind));
        assert_eq!(kind.to_string(), kind.name());
    }
    let err = "raw".parse::<ResidualKind>().unwrap_err();
    assert_eq!(
        err,
        "unknown residual type 'raw'; expected one of: response, working, deviance, pearson"
    );
}

#[test]
fn mismatched_lengths_are_refused() {
    let link = InverseLink::Standard(StandardLink::Identity);
    let likelihood = LikelihoodSpec::new(ResponseFamily::Gaussian, link.clone());
    let likelihood = GlmLikelihoodSpec::canonical(likelihood);
    let (two, one) = (array![1.0, 2.0], array![1.0]);
    let kind = ResidualKind::Response;
    let got = glm_residuals(two.view(), one.view(), two.view(), &likelihood, &link, kind);
    assert!(got.is_err());
}

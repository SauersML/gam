//! The sinh-arcsinh, beta-logistic and mixture links equal their definitions, with
//! three derivatives. Jets differentiate the definitions, so none of the links' own
//! algebra enters the reference.

use gam::mixture_link::{
    InverseLinkJet, beta_logistic_inverse_link_jet, mixture_inverse_link_jet, sas_inverse_link_jet,
    state_fromspec,
};
use gam::types::{LinkComponent, MixtureLinkSpec};
use gam_math::jet_scalar::{JetField, JetScalar};
use gam_math::jet_tower::Tower4;
use gam_math::probability::{normal_cdf, normal_pdf};
use gam_math::special::{digamma, trigamma};
use ndarray::array;
use statrs::function::beta::{beta_reg, ln_beta};

type Jet = Tower4<1>;

fn predictors() -> impl Iterator<Item = f64> {
    (0..=120).map(|i| -3.0 + i as f64 / 20.0)
}

fn logistic(x: &Jet) -> Jet {
    x.scale(-1.0).exp().add(&Jet::constant(1.0)).recip()
}

fn normal(x: &Jet) -> Jet {
    let (u, density) = (x.v, normal_pdf(x.v));
    let derivatives = [1.0, -u, u * u - 1.0, 3.0 * u - u * u * u].map(|h| h * density);
    let [first, second, third, fourth] = derivatives;
    x.compose_unary([normal_cdf(u), first, second, third, fourth])
}

fn assert_link(what: &str, link: InverseLinkJet, truth: &Jet) {
    let link = [link.mu, link.d1, link.d2, link.d3];
    let truth = [truth.v, truth.g[0], truth.h[0][0], truth.t3[0][0][0]];
    for (order, (got, want)) in link.into_iter().zip(truth).enumerate() {
        assert!(
            (got - want).abs() <= 1e-10 * (1.0 + want.abs()),
            "{what}, derivative {order}: {got} for {want}"
        );
    }
}

/// Φ(sinh(δ asinh η + ε)).
#[test]
fn sinh_arcsinh_link_equals_its_definition() {
    for epsilon in [-0.5, 0.0, 0.5] {
        for log_delta in [-1.0_f64, 0.0, 1.0] {
            for eta in predictors() {
                let r = 1.0 / (1.0 + eta * eta).sqrt();
                let latent = Jet::variable(eta, 0)
                    .compose_unary([
                        eta.asinh(),
                        r,
                        -eta * r.powi(3),
                        (2.0 * eta * eta - 1.0) * r.powi(5),
                        eta * (9.0 - 6.0 * eta * eta) * r.powi(7),
                    ])
                    .scale(log_delta.exp())
                    .add(&Jet::constant(epsilon));
                let falling = latent.scale(-1.0).exp().scale(-1.0);
                let truth = normal(&latent.exp().add(&falling).scale(0.5));
                let link = sas_inverse_link_jet(eta, epsilon, log_delta).expect("a finite value");
                let what = format!("epsilon {epsilon}, log delta {log_delta}, eta {eta}");
                assert_link(&what, link, &truth);
            }
        }
    }
}

/// The Beta(a, b) distribution function on the logit scale, standardised by the mean
/// and spread of a Beta variable's logit.
#[test]
fn beta_logistic_link_equals_its_definition() {
    for (center, epsilon) in [(1.2_f64, 0.15_f64), (0.6, -0.4), (3.0, 0.0)] {
        let (a, b) = (center * (-epsilon).exp(), center * epsilon.exp());
        let location = digamma(a) - digamma(b);
        let scale = ((trigamma(a) + trigamma(b)) / (2.0 * trigamma(1.0))).sqrt();
        for eta in predictors() {
            let logit = Jet::variable(eta, 0)
                .scale(scale)
                .add(&Jet::constant(location));
            let (below, above) = (logistic(&logit), logistic(&logit.scale(-1.0)));
            let slope = below
                .ln()
                .scale(a)
                .add(&above.ln().scale(b))
                .add(&Jet::constant(scale.ln() - ln_beta(a, b)))
                .exp();
            let mut truth = Jet::constant(beta_reg(a, b, below.v));
            truth.g[0] = slope.v;
            truth.h[0][0] = slope.g[0];
            truth.t3[0][0][0] = slope.h[0][0];
            let link = beta_logistic_inverse_link_jet(eta, center.ln(), epsilon);
            assert_link(&format!("a {a}, b {b}, eta {eta}"), link, &truth);
        }
    }
}

/// Softmax weights, the last logit being zero, times the component links.
#[test]
fn mixture_link_equals_its_definition() {
    let weights = [0.40_f64, 0.35, 0.25];
    let state = state_fromspec(&MixtureLinkSpec {
        components: vec![
            LinkComponent::Logit,
            LinkComponent::Probit,
            LinkComponent::CLogLog,
        ],
        initial_rho: array![
            (weights[0] / weights[2]).ln(),
            (weights[1] / weights[2]).ln()
        ],
    })
    .expect("the link state");
    assert_eq!(state.pi.len(), 3);
    for (got, want) in state.pi.iter().zip(weights) {
        assert!((got - want).abs() < 1e-12, "weight {got} for {want}");
    }
    for eta in predictors() {
        let x = Jet::variable(eta, 0);
        let cloglog = x
            .exp()
            .scale(-1.0)
            .exp()
            .scale(-1.0)
            .add(&Jet::constant(1.0));
        let truth = logistic(&x)
            .scale(weights[0])
            .add(&normal(&x).scale(weights[1]))
            .add(&cloglog.scale(weights[2]));
        let link = mixture_inverse_link_jet(&state, eta);
        assert_link(&format!("eta {eta}"), link, &truth);
    }
}

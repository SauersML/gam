//! Inverse-link derivatives against exact dual-number differentiation.

use gam::mixture_link::component_inverse_link_jet;
use gam::types::LinkComponent;
use num_dual::{DualNum, second_derivative, third_derivative};

fn normal_pdf<D: DualNum<f64> + Copy>(x: D) -> D {
    (x * x * -0.5).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn logistic<D: DualNum<f64> + Copy>(x: D) -> D {
    ((-x).exp() + 1.0).recip()
}

fn assert_close(what: &str, eta: f64, actual: f64, exact: f64) {
    assert!(
        (actual - exact).abs() <= 64.0 * f64::EPSILON * exact.abs().max(1.0),
        "{what} at eta={eta}: {actual:.16e}, exact {exact:.16e}"
    );
}

#[test]
fn mixture_probit_jet_matches_autodiff() {
    for eta in [-3.0, -1.4, -0.4, 0.0, 0.4, 1.1, 2.7] {
        let jet = component_inverse_link_jet(LinkComponent::Probit, eta);
        let (d1, d2, d3) = second_derivative(normal_pdf, eta);
        assert_close("probit d1", eta, jet.d1, d1);
        assert_close("probit d2", eta, jet.d2, d2);
        assert_close("probit d3", eta, jet.d3, d3);
    }
}

#[test]
fn mixture_logit_jet_matches_autodiff() {
    for eta in [-4.0, -1.6, -0.3, 0.0, 0.6, 1.9, 4.0] {
        let jet = component_inverse_link_jet(LinkComponent::Logit, eta);
        let (mu, d1, d2, d3) = third_derivative(logistic, eta);
        assert_close("logit mu", eta, jet.mu, mu);
        assert_close("logit d1", eta, jet.d1, d1);
        assert_close("logit d2", eta, jet.d2, d2);
        assert_close("logit d3", eta, jet.d3, d3);
    }
}

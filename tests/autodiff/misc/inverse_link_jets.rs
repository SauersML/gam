//! Inverse-link derivatives against exact dual-number differentiation.

use gam::mixture_link::{component_inverse_link_jet, sas_inverse_link_jetwith_param_partials};
use gam::types::LinkComponent;
use num_dual::{DualNum, first_derivative, second_derivative, third_derivative};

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

/// The first three `η` derivatives of `μ = Φ(sinh(δ asinh η + ε))`, `δ = exp(log δ)`.
///
/// The library also bounds `δ asinh η + ε` and `log δ`, with a splice that is
/// exactly the identity except near bounds far outside the points tested here.
fn sas_eta_derivatives<D: DualNum<f64> + Copy>(eta: f64, epsilon: D, log_delta: D) -> [D; 3] {
    let (delta, root) = (log_delta.exp(), eta.hypot(1.0));
    let u = delta * eta.asinh() + epsilon;
    let u1 = delta / root;
    let u2 = delta * (-eta / root.powi(3));
    let u3 = delta * ((2.0 * eta * eta - 1.0) / root.powi(5));
    let (z, c) = (u.sinh(), u.cosh());
    let z1 = c * u1;
    let z2 = z * u1 * u1 + c * u2;
    let z3 = c * u1 * u1 * u1 + z * u1 * u2 * 3.0 + c * u3;
    let density = normal_pdf(z);
    [
        density * z1,
        density * (z2 - z * z1 * z1),
        density * (z3 - z * z1 * z2 * 3.0 + (z * z - 1.0) * z1 * z1 * z1),
    ]
}

#[test]
fn sas_jet_and_its_parameter_partials_match_autodiff() {
    for (eta, epsilon, log_delta) in [
        (-1.2, -0.4, -0.3),
        (-0.5, 0.2, 0.1),
        (0.0, -0.2, 0.0),
        (0.8, 0.3, -0.2),
        (1.4, -0.1, 0.25),
    ] {
        let out = sas_inverse_link_jetwith_param_partials(eta, epsilon, log_delta)
            .expect("finite SAS eta");
        let (jet, by_epsilon, by_log_delta) = (out.jet, out.djet_depsilon, out.djet_dlog_delta);

        let scaled = f64::exp(log_delta) * f64::asinh(eta);
        let slope = normal_pdf((scaled + epsilon).sinh()) * (scaled + epsilon).cosh();
        assert_close("dmu/depsilon", eta, by_epsilon.mu, slope);
        assert_close("dmu/dlog_delta", eta, by_log_delta.mu, slope * scaled);

        for (order, (value, epsilon_partial, log_delta_partial)) in [
            (jet.d1, by_epsilon.d1, by_log_delta.d1),
            (jet.d2, by_epsilon.d2, by_log_delta.d2),
            (jet.d3, by_epsilon.d3, by_log_delta.d3),
        ]
        .into_iter()
        .enumerate()
        {
            let (exact, exact_epsilon) = first_derivative(
                |e| sas_eta_derivatives(eta, e, log_delta.into())[order],
                epsilon,
            );
            let (_, exact_log_delta) = first_derivative(
                |l| sas_eta_derivatives(eta, epsilon.into(), l)[order],
                log_delta,
            );
            let name = format!("SAS eta derivative {}", order + 1);
            assert_close(&name, eta, value, exact);
            assert_close(&format!("{name} by epsilon"), eta, epsilon_partial, exact_epsilon);
            assert_close(&format!("{name} by log_delta"), eta, log_delta_partial, exact_log_delta);
        }
    }
}

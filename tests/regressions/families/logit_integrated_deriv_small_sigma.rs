//! Bug hunt: `integrated_inverse_link_mean_and_derivative` returns a wrong
//! d/dmu E[sigmoid(eta)] for the Logit link on the erfcx "exact" branch.
//!
//! By the location identity, d/dmu E[f(mu + sigma Z)] = E[f'(mu + sigma Z)],
//! so for the logit link d/dmu E[sigmoid(eta)] = E[sigmoid'(eta)] with
//! sigmoid'(x) = sigmoid(x)(1 - sigmoid(x)). At mu = 0 this expectation is a
//! modest positive number (< 0.25, shrinking as sigma grows), yet the scalar
//! dispatcher's `ExactSpecialFunction` (erfcx-series) branch returns ~0.58 at
//! sigma = 0.3 — more than 2x the true value. The mean on this branch is fine;
//! only the derivative formula is wrong.
//!
//! Reference: dense composite-Simpson quadrature over +/-18 sigma, independently
//! validated by finite-differencing the mean (matches to < 1e-6).

use super::cloglog_integrated_large_sigma::gaussian_expectation;
use gam::inference::quadrature::{QuadratureContext, integrated_inverse_link_mean_and_derivative};
use gam::types::LinkFunction;
use gam_math::special::logistic;

#[test]
fn logit_integrated_derivative_matches_expected_integrand() {
    let ctx = QuadratureContext::new();
    // Points on the erfcx exact branch where the derivative is mishandled.
    let cases = [(0.0, 0.3), (0.0, 0.5), (0.0, 0.4)];
    let tol = 1e-4;
    let mut worst = 0.0f64;
    let mut worst_at = (0.0, 0.0, 0.0, 0.0);
    for (mu, sigma) in cases {
        let got = integrated_inverse_link_mean_and_derivative(&ctx, LinkFunction::Logit, mu, sigma)
            .unwrap();
        // E[sigmoid'(eta)] = d/dmu E[sigmoid(eta)].
        let want = gaussian_expectation(|x| logistic(x) * (1.0 - logistic(x)), mu, sigma);
        let err = (got.dmean_dmu - want).abs();
        if err > worst {
            worst = err;
            worst_at = (mu, sigma, got.dmean_dmu, want);
        }
    }
    assert!(
        worst < tol,
        "Logit integrated d/dmu off by {worst:.3e} (tol {tol:.0e}) at \
         (mu={}, sigma={}): got {}, want {}",
        worst_at.0,
        worst_at.1,
        worst_at.2,
        worst_at.3
    );
}

//! The probability of surviving a window under log-normal frailty equals direct quadrature.

use gam::families::survival::latent_window_log_survival;
use gam::quadrature::QuadratureContext;

/// Mean of `g(exp(U))` for U ~ N(mu, sigma²) by the trapezoid rule, which converges
/// geometrically for these smooth integrands.
fn mean(mu: f64, sigma: f64, g: impl Fn(f64) -> f64) -> f64 {
    const STEP: f64 = 1.0 / 32.0;
    let nodes = (-320..=320).map(|node| node as f64 * STEP);
    let sum: f64 = nodes
        .map(|z| g((mu + sigma * z).exp()) * (-0.5 * z * z).exp())
        .sum();
    sum * STEP / std::f64::consts::TAU.sqrt()
}

#[test]
fn frailty_survival_equals_direct_quadrature() {
    let quadrature = QuadratureContext::new();
    let mut wrong = Vec::new();
    // The cumulative hazards at entry and exit: the part the frailty multiplies, then the rest.
    for (loaded, unloaded) in [((0.01, 0.8), (0.0, 0.0)), ((0.3, 2.0), (0.1, 0.4))] {
        for mu in [-1.0, 0.0, 0.7] {
            for sigma in [0.1, 0.5, 1.0, 2.0] {
                let alive = |load: f64, rest: f64| mean(mu, sigma, |v| (-load * v - rest).exp());
                let direct = (alive(loaded.1, unloaded.1) / alive(loaded.0, unloaded.0)).ln();
                let logs = (f64::ln(loaded.0), f64::ln(loaded.1));
                let value = latent_window_log_survival(&quadrature, logs, unloaded, mu, sigma)
                    .expect("the window evaluates");
                if !((value - direct).abs() <= 1e-8 * (1.0 + direct.abs())) {
                    wrong.push(format!(
                        "mu {mu}, sigma {sigma}, {loaded:?}, {unloaded:?}: {value} for {direct}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

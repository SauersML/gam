//! Every kind of row of the log-normal frailty likelihood equals direct
//! quadrature, with two derivatives in the mean and in the log scale of the frailty.

use gam::families::survival::lognormal_kernel::{
    LatentSurvivalEventType, LatentSurvivalRow, LatentSurvivalRowJet,
};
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

/// Log-likelihood of a row given survival up to its entry.
fn direct(row: &LatentSurvivalRow, mu: f64, sigma: f64) -> f64 {
    let alive = |loaded: f64, unloaded: f64, frailty: f64| (-loaded * frailty - unloaded).exp();
    let observed = mean(mu, sigma, |v| {
        let at_exit = alive(row.mass_exit, row.mass_unloaded_exit, v);
        match row.event_type {
            LatentSurvivalEventType::RightCensored => at_exit,
            LatentSurvivalEventType::ExactEvent => {
                (row.hazard_loaded * v + row.hazard_unloaded) * at_exit
            }
            LatentSurvivalEventType::IntervalCensored => {
                alive(row.mass_left, row.mass_unloaded_left, v)
                    - alive(row.mass_right, row.mass_unloaded_right, v)
            }
        }
    });
    let entered = mean(mu, sigma, |v| {
        alive(row.mass_entry, row.mass_unloaded_entry, v)
    });
    (observed / entered).ln()
}

/// First and negative second derivative at 0 by five-point differences.
fn slopes(f: impl Fn(f64) -> f64) -> [f64; 2] {
    const H: f64 = 1e-2;
    let (near, far) = ([f(-H), f(H)], [f(-2.0 * H), f(2.0 * H)]);
    let first = 8.0 * (near[1] - near[0]) - (far[1] - far[0]);
    let second = 16.0 * (near[0] + near[1]) - (far[0] + far[1]) - 30.0 * f(0.0);
    [first / (12.0 * H), -second / (12.0 * H * H)]
}

#[test]
fn frailty_likelihood_equals_direct_quadrature() {
    let quadrature = QuadratureContext::new();
    let rows = [
        LatentSurvivalRow::right_censored(0.0, 0.8, 0.0, 0.0),
        LatentSurvivalRow::right_censored(0.3, 2.0, 0.1, 0.4),
        LatentSurvivalRow::exact_event(0.0, 0.8, 0.0, 0.0, 0.1, 0.0),
        LatentSurvivalRow::exact_event(0.3, 2.0, 0.1, 0.4, 0.2, 0.05),
        LatentSurvivalRow::interval_censored(0.0, 0.4, 1.5, 0.0, 0.0, 0.0),
        LatentSurvivalRow::interval_censored(0.2, 0.4, 1.5, 0.05, 0.1, 0.3),
    ];
    let mut wrong = Vec::new();
    for row in &rows {
        for mu in [-1.0, 0.0, 0.7] {
            for sigma in [0.1, 0.5, 1.0, 2.0] {
                let jet = LatentSurvivalRowJet::evaluate(&quadrature, row, mu, sigma)
                    .expect("the row evaluates");
                let in_mean = slopes(|step| direct(row, mu + step, sigma));
                let in_scale = slopes(|step| direct(row, mu, sigma * step.exp()));
                for (what, value, reference, tolerance) in [
                    ("value", jet.log_lik, direct(row, mu, sigma), 1e-8),
                    ("score", jet.score, in_mean[0], 1e-6),
                    ("information", jet.neg_hessian, in_mean[1], 1e-6),
                    ("scale score", jet.score_log_sigma, in_scale[0], 1e-6),
                    (
                        "scale information",
                        jet.neg_hessian_log_sigma,
                        in_scale[1],
                        1e-6,
                    ),
                ] {
                    if !((value - reference).abs() <= tolerance * (1.0 + reference.abs())) {
                        wrong.push(format!(
                            "{what} at mu {mu}, sigma {sigma}: {value} for {reference}, {row:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

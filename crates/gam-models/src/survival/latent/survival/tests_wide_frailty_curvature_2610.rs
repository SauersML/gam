//! #2610: the row curvature at a wide frailty scale, against integrals that do not cancel.
//!
//! With `a = q + μ` a right-censored row reads `ln K₀(a, σ)`, `K₀ = E[g(a + σZ)]`,
//! `g(u) = exp(−eᵘ)`. Formed from kernel ratios its derivatives are differences that lose about
//! `σ` in relative accuracy with each order, up to `σ⁴` in the second derivative by `ln σ`.

use super::*;

/// `[K₀, σ∂ₐK₀, …, σ⁴∂ₐ⁴K₀]`.
///
/// Integration by parts puts every derivative on `g'`, which never changes sign:
/// `σʲ∂ₐʲK₀ = σ E[He_{j−1}(Z) g'(a + σZ)]`. The trapezoid rule has converged to rounding at
/// eight nodes per unit of `Z` and of `a + σZ`.
fn reference_tower(a: f64, sigma: f64) -> [f64; 5] {
    let nodes_per_unit = 8.0 * sigma.max(1.0);
    let half_width = (10.0 * nodes_per_unit).ceil() as i64;
    let mut tower = [0.0; 5];
    for node in -half_width..=half_width {
        let z = node as f64 / nodes_per_unit;
        let weight = (-0.5 * z * z).exp() / (nodes_per_unit * std::f64::consts::TAU.sqrt());
        let u = a + sigma * z;
        let slope = -(u - u.exp()).exp() * sigma * weight;
        tower[0] += (-u.exp()).exp() * weight;
        tower[1] += slope;
        tower[2] += z * slope;
        tower[3] += (z * z - 1.0) * slope;
        tower[4] += (z * z * z - 3.0 * z) * slope;
    }
    tower
}

/// `∂ₐ²`, `∂ₐ∂_{ln σ}` and `∂²_{ln σ}` of `ln K₀`, by the heat equation `∂_{ln σ}K₀ = σ²∂ₐ²K₀`.
fn censored_curvature(a: f64, sigma: f64) -> [f64; 3] {
    let t = reference_tower(a, sigma);
    let [d1, d2, d3, d4] = [t[1] / t[0], t[2] / t[0], t[3] / t[0], t[4] / t[0]];
    [
        (d2 - d1 * d1) / (sigma * sigma),
        (d3 - d1 * d2) / sigma,
        2.0 * d2 + d4 - d2 * d2,
    ]
}

/// `∂ₐ² ln(−∂ₐK₀)`, the exact-event row along the exit time.
fn event_curvature(a: f64, sigma: f64) -> f64 {
    let t = reference_tower(a, sigma);
    (t[3] / t[1] - (t[2] / t[1]).powi(2)) / (sigma * sigma)
}

#[test]
fn row_curvature_holds_at_wide_frailty_scales_2610() {
    const Q_ENTRY: f64 = -0.6;
    const Q_EXIT: f64 = 0.1;
    const ACCURACY: f64 = 1e-10;
    let quadctx = QuadratureContext::new();
    let mut worst_kernel = 0.0_f64;
    let mut worst_subtraction = 0.0_f64;
    for half_steps in 0..=14 {
        let log_sigma = 0.5 * half_steps as f64;
        let sigma = log_sigma.exp();
        let mut errors = [0.0_f64; 5];
        let mut subtraction = 0.0_f64;
        for mu in [-1.3, 0.0, 1.1] {
            let curvature = |event_code: u8| {
                let row = build_latent_survival_row(
                    0,
                    HazardLoading::Full,
                    latent_survival_event_type_for(event_code),
                    Q_ENTRY,
                    Q_EXIT,
                    0.85,
                    Q_EXIT,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
                .expect("latent survival row");
                let point = LatentSurvivalPrimaryPoint {
                    q_entry: Q_ENTRY,
                    q_exit: Q_EXIT,
                    qdot_exit: 0.85,
                    q_right: Q_EXIT,
                    mu,
                    sigma,
                };
                latent_survival_row_primary_gradient_hessian(&quadctx, &row, point, true)
                    .expect("row curvature")
                    .2
                    .mapv(|information| -information)
            };
            let entry = censored_curvature(Q_ENTRY + mu, sigma);
            let exit = censored_curvature(Q_EXIT + mu, sigma);
            let event = event_curvature(Q_EXIT + mu, sigma);
            let (qe, qx, ls) = (
                LATENT_SURVIVAL_PRIMARY_Q_ENTRY,
                LATENT_SURVIVAL_PRIMARY_Q_EXIT,
                LATENT_SURVIVAL_PRIMARY_LOG_SIGMA,
            );
            let censored = curvature(0);
            for (error, got, want, size) in [
                (0, censored[[qx, qx]], exit[0], exit[0].abs()),
                (1, censored[[qe, qe]], -entry[0], entry[0].abs()),
                (2, censored[[qx, ls]], exit[1], exit[1].abs()),
                (3, censored[[ls, ls]], exit[2] - entry[2], exit[2].abs() + entry[2].abs()),
                (4, curvature(1)[[qx, qx]], event, event.abs()),
            ] {
                errors[error] = errors[error].max((got - want).abs() / size);
            }

            let mass = Q_EXIT.exp();
            let bundle =
                crate::survival::lognormal_kernel::log_kernel_bundle(&quadctx, mass, mu, sigma, 2)
                    .expect("kernel bundle");
            let ratio = |k: usize| (bundle.get(k) - bundle.get(0)).exp();
            let formed = -mass * ratio(1) + mass * mass * (ratio(2) - ratio(1).powi(2));
            subtraction = subtraction.max((formed - exit[0]).abs() / exit[0].abs());
        }
        eprintln!(
            "[2610] log sigma {log_sigma:.1}: exit {:.1e}, entry {:.1e}, exit x log sigma {:.1e}, \
             log sigma {:.1e}, event {:.1e}; kernel-ratio subtraction {subtraction:.1e}",
            errors[0], errors[1], errors[2], errors[3], errors[4]
        );
        worst_kernel = errors.into_iter().fold(worst_kernel, f64::max);
        worst_subtraction = worst_subtraction.max(subtraction);
    }
    assert!(
        worst_subtraction > ACCURACY,
        "the sweep must reach the scales where the kernel ratios are not accurate enough; \
         their worst relative error is {worst_subtraction:.1e}"
    );
    assert!(
        worst_kernel < ACCURACY,
        "#2610: a row curvature is off by {worst_kernel:.1e} of its size"
    );
}

//! The sinh-arcsinh link jet against the sinh-arcsinh normal CDF.

use gam::mixture_link::{InverseLinkJet, sas_inverse_link_jet};
use gam::test_support::reference::{max_abs_diff, relative_l2};
use statrs::distribution::{ContinuousCDF, Normal};

#[test]
fn sas_link_jet_matches_the_sinh_arcsinh_cdf() {
    // ---- shared grid: eta in [-3, 3] x 100, (epsilon, log_delta) x 9 --------
    let eta_grid: Vec<f64> = (0..100).map(|i| -3.0 + 6.0 * (i as f64) / 99.0).collect();
    let epsilons = [-0.5_f64, 0.0, 0.5];
    let log_deltas = [-1.0_f64, 0.0, 1.0];

    // Flatten the (epsilon, log_delta, eta) grid into parallel columns so the
    // reference engine receives byte-identical inputs to gam.
    let mut eta_col: Vec<f64> = Vec::new();
    let mut eps_col: Vec<f64> = Vec::new();
    let mut logd_col: Vec<f64> = Vec::new();
    for &eps in &epsilons {
        for &ld in &log_deltas {
            for &eta in &eta_grid {
                eta_col.push(eta);
                eps_col.push(eps);
                logd_col.push(ld);
            }
        }
    }
    let n = eta_col.len();
    assert_eq!(n, 100 * 3 * 3, "grid size");

    // The reference below is gam's INTERIOR-EXACT latent map (`smooth_bound` is
    // the identity for |x| <= 0.8*B, gam#2389). Assert this grid — including the
    // widest finite-difference stencil offset (3h below) — stays inside that
    // identity region so the elementary-function reference is gam's exact math
    // (the pure sinh-arcsinh CDF), not the C^5 splice. If a future grid extends
    // past it, this fails loudly instead of silently comparing against the wrong
    // reference.
    // Conservative interiors: both are inside the charts' own domains, so a grid
    // point this certifies is in production's exact-identity region too.
    const LATENT_INTERIOR_BOUND: f64 = 50.0;
    const LOG_DELTA_INTERIOR_BOUND: f64 = 12.0;
    const FD_MAX_OFFSET: f64 = 3.0 * 1.5e-3; // widest stencil reach (3h)
    for i in 0..n {
        let delta = logd_col[i].exp(); // identity region ⇒ delta = exp(log_delta)
        let eta_far = eta_col[i].abs() + FD_MAX_OFFSET;
        let u_raw = delta * eta_far.asinh() + eps_col[i].abs();
        assert!(
            u_raw.abs() < 0.8 * LATENT_INTERIOR_BOUND,
            "grid point leaves the SAS latent identity interior: |u_raw|={:.3} >= {:.1}",
            u_raw.abs(),
            0.8 * LATENT_INTERIOR_BOUND
        );
        assert!(
            logd_col[i].abs() < 0.8 * LOG_DELTA_INTERIOR_BOUND,
            "grid log_delta leaves the identity interior: |log_delta|={:.3} >= {:.1}",
            logd_col[i].abs(),
            0.8 * LOG_DELTA_INTERIOR_BOUND
        );
    }

    // ---- gam: evaluate the SAS inverse-link jet at every grid point ---------
    let mut gam_mu = Vec::with_capacity(n);
    let mut gam_d1 = Vec::with_capacity(n);
    let mut gam_d2 = Vec::with_capacity(n);
    let mut gam_d3 = Vec::with_capacity(n);
    for i in 0..n {
        let InverseLinkJet { mu, d1, d2, d3 } =
            sas_inverse_link_jet(eta_col[i], eps_col[i], logd_col[i]).expect("finite SAS eta");
        gam_mu.push(mu);
        gam_d1.push(d1);
        gam_d2.push(d2);
        gam_d3.push(d3);
    }

    // ---- STRUCTURE: invariants of gam's link, asserted directly on output ---
    // A CDF must lie in [0, 1]; its first eta-derivative (the implied pdf times
    // the positive latent slope) must be nonnegative.
    for i in 0..n {
        assert!(
            (0.0..=1.0).contains(&gam_mu[i]),
            "gam SAS mu out of [0,1] at eta={} eps={} log_delta={}: mu={}",
            eta_col[i],
            eps_col[i],
            logd_col[i],
            gam_mu[i]
        );
        assert!(
            gam_d1[i] >= -1e-15,
            "gam SAS d1 negative at eta={} eps={} log_delta={}: d1={}",
            eta_col[i],
            eps_col[i],
            logd_col[i],
            gam_d1[i]
        );
    }

    // Derivatives are checked by central differences of the closed-form CDF, so no
    // part of the jet's own algebra enters the reference.
    let normal = Normal::new(0.0, 1.0).expect("standard normal");
    let h = 1.5e-3;
    let mut reference = [const { Vec::new() }; 4];
    for i in 0..n {
        let f = |steps: f64| {
            normal.cdf((logd_col[i].exp() * (eta_col[i] + steps * h).asinh() + eps_col[i]).sinh())
        };
        reference[0].push(f(0.0));
        reference[1].push((f(-2.0) - 8.0 * f(-1.0) + 8.0 * f(1.0) - f(2.0)) / (12.0 * h));
        reference[2].push(
            (-f(-2.0) + 16.0 * f(-1.0) - 30.0 * f(0.0) + 16.0 * f(1.0) - f(2.0)) / (12.0 * h * h),
        );
        reference[3].push(
            (f(-3.0) - 8.0 * f(-2.0) + 13.0 * f(-1.0) - 13.0 * f(1.0) + 8.0 * f(2.0) - f(3.0))
                / (8.0 * h.powi(3)),
        );
    }
    let mu_max = max_abs_diff(&gam_mu, &reference[0]);
    assert!(
        mu_max < 1e-10,
        "SAS value differs from its CDF by {mu_max:.3e}"
    );
    // Bounds follow the stencils' rounding error, which grows with the order.
    for (order, (jet, bound)) in [(&gam_d1, 1e-7), (&gam_d2, 1e-5), (&gam_d3, 1e-3)]
        .into_iter()
        .enumerate()
    {
        let error = relative_l2(jet, &reference[order + 1]);
        assert!(
            error < bound,
            "SAS derivative {} is off by {error:.3e}",
            order + 1
        );
    }
}

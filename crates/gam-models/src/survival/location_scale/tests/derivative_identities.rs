//! Survival location-scale derivative identities: the all-axes and per-axis directional
//! derivatives of the observed information against differences of lower orders and against
//! the dense axes contracted (#2668, #2677), and the closed-form ratio, log-survival and log-pdf
//! derivative stacks against independent finite-difference witnesses.
#![cfg(test)]

use super::*;

/// #2677: the all-axes third directional derivative of the observed
/// information is the β-derivative of its second directional derivative. For
/// every residual distribution with closed-form fifth stacks, a five-point
/// difference of `I''[u, v]` along each coefficient axis reproduces
/// `{I'''[u, v, e_a]}` built from the row program's fifth-order contraction,
/// and the family declares that channel available. LogLog and Cauchit read
/// their fourth-order stacks from the generic pdf-jet dispatch and their fifth
/// from the Bernoulli tail kernels (#2903).
#[test]
fn survival_ls_third_directional_all_axes_matches_difference_of_second_2677() {
    use crate::custom_family::CustomFamily;
    use crate::row_kernel::row_kernel_third_directional_derivative_all_axes;

    let beta = [0.3, -0.4, 0.2];
    let u = array![0.7, -0.5, 0.9];
    let v = array![-0.4, 1.1, 0.6];
    for distribution in [
        residual_distribution_inverse_link(ResidualDistribution::Gaussian),
        residual_distribution_inverse_link(ResidualDistribution::Gumbel),
        residual_distribution_inverse_link(ResidualDistribution::Logistic),
        InverseLink::Standard(StandardLink::LogLog),
        InverseLink::Standard(StandardLink::Cauchit),
    ] {
        let family = survival_exact_newton_test_familywith_inverse_link(distribution.clone());
        assert!(
            family.jeffreys_third_information_derivative().is_some(),
            "{distribution:?}: a closed-form link must declare the third information derivative"
        );
        let states = survival_exact_newton_test_states(&family, beta[0], beta[1], beta[2]);
        let dynamic = family
            .build_dynamic_geometry(&states)
            .expect("dynamic geometry");
        let kernel = family.survival_ls_row_kernel_rescaled(&dynamic, 0.0);
        let axes = row_kernel_third_directional_derivative_all_axes(
            &kernel,
            u.as_slice().expect("contiguous u"),
            v.as_slice().expect("contiguous v"),
        )
        .expect("third directional derivative");
        assert_eq!(axes.len(), beta.len(), "{distribution:?}: one matrix per axis");
        let second_at = |axis: usize, t: f64| {
            let mut moved = beta;
            moved[axis] += t;
            let moved_states =
                survival_exact_newton_test_states(&family, moved[0], moved[1], moved[2]);
            family
                .exact_newton_joint_hessian_second_directional_derivative_rescaled(
                    &moved_states,
                    &u,
                    &v,
                    0.0,
                )
                .expect("second directional derivative")
                .expect("second directional derivative present")
        };
        let h = 1.0e-3;
        let mut largest = 0.0_f64;
        for axis in 0..beta.len() {
            let difference = (-second_at(axis, 2.0 * h) + 8.0 * second_at(axis, h)
                - 8.0 * second_at(axis, -h)
                + second_at(axis, -2.0 * h))
                / (12.0 * h);
            for ((a, b), &want) in difference.indexed_iter() {
                let got = axes[axis][[a, b]];
                largest = largest.max(got.abs());
                assert!(
                    (got - want).abs() <= 1.0e-6 * (1.0 + want.abs().max(got.abs())),
                    "{distribution:?} axis {axis} I'''[{a}][{b}]: generated {got:+.15e}, \
                     difference {want:+.15e}"
                );
            }
        }
        assert!(
            largest > 1.0e-3,
            "{distribution:?}: the third information derivative is too small ({largest:.3e}) \
             for the agreement to say anything"
        );
    }
}

/// #932: independent finite-difference witness of the residual-distribution
/// **fourth** PDF derivative `f''''(z)` for every residual distribution.
///
/// `pdfthird_derivative` was directly FD-guarded
/// (`residual_pdfthird_derivative_matchessecond_derivativefd`) but
/// `pdffourth_derivative` — the highest-order, most error-dense scalar tower
/// feeding the survival-LS outer-Hessian `m4` term — was only covered
/// transitively through the row-kernel oracle, where a sign slip can cancel
/// against another term. This pins it directly: a Richardson O(h⁴) central
/// difference of `pdfthird_derivative` (independent of the closed-form fourth)
/// must match `pdffourth_derivative`, and a planted sign flip must be rejected.
#[test]
fn residual_pdffourth_derivative_matches_independent_fd_witness() {
    let dists = [
        ResidualDistribution::Gaussian,
        ResidualDistribution::Gumbel,
        ResidualDistribution::Logistic,
    ];
    let zs = [-1.3_f64, -0.5, 0.3, 1.1];
    // Richardson-extrapolated central difference of f'''(z): cancels the O(h²)
    // error of the plain central stencil, giving an O(h⁴) witness independent of
    // the analytic fourth-derivative code path.
    let central = |dist: &ResidualDistribution, z: f64, h: f64| {
        (dist.pdfthird_derivative(z + h) - dist.pdfthird_derivative(z - h)) / (2.0 * h)
    };
    for &dist in &dists {
        for &z in &zs {
            let h = 1e-3_f64;
            let coarse = central(&dist, z, h);
            let fine = central(&dist, z, h * 0.5);
            let fd = (4.0 * fine - coarse) / 3.0;
            let analytic = dist.pdffourth_derivative(z);
            assert!(
                (analytic - fd).abs() <= 1e-4 * analytic.abs().max(1.0) + 1e-7,
                "pdf'''' mismatch for {dist:?} at z={z}: analytic={analytic} fd={fd}"
            );
            // Planted-corruption tripwire: a sign flip must leave the witness band.
            if analytic.abs() > 1e-6 {
                let corrupted = -analytic;
                assert!(
                    (corrupted - fd).abs() > 1e-4 * analytic.abs().max(1.0) + 1e-7,
                    "witness failed to reject a planted pdf'''' sign flip for {dist:?} at z={z}"
                );
            }
        }
    }
}

/// #932: independent finite-difference witness of the log-survival and
/// log-pdf scalar derivative stacks across all residual links.
///
/// The survival-LS row oracle (`SurvivalLsJointNllProgram`) seeds its tower
/// from `exact_survival_neglog_derivatives_fourth_rescaled` /
/// `exact_log_pdf_derivatives_rescaled`, so it tests the Faà-di-Bruno
/// composition but TRUSTS those scalar stacks as inputs. Outside the
/// identity/probit closed-form special cases they had no general independent
/// witness. This pins each stack's d1..d4 by differencing its OWN value
/// channel (the value is independently anchored by the closed-form tests):
/// a Richardson-extrapolated central stencil of `log S(eta)` / `log f(eta)`
/// must reproduce the analytic derivative channels for logit / probit / cloglog
/// over a range of eta, and a planted sign flip must be rejected.
#[test]
fn survival_log_survival_and_pdf_stacks_match_independent_fd_witness() {
    // LogLog and Cauchit reach the generic (jet-composed) arm of both stacks,
    // which the closed-form links never exercise; without them that arm had
    // no independent witness at all.
    let links = [
        InverseLink::Standard(StandardLink::Probit),
        InverseLink::Standard(StandardLink::Logit),
        InverseLink::Standard(StandardLink::CLogLog),
        InverseLink::Standard(StandardLink::LogLog),
        InverseLink::Standard(StandardLink::Cauchit),
    ];
    let etas = [-0.8_f64, -0.2, 0.4, 1.0];

    // Richardson O(h⁴) central stencil of an arbitrary scalar f(eta) to the
    // requested derivative order (1..=4).
    fn stencil(order: usize) -> &'static [(i64, f64)] {
        match order {
            1 => &[(-1, -0.5), (1, 0.5)],
            2 => &[(-1, 1.0), (0, -2.0), (1, 1.0)],
            3 => &[(-2, -0.5), (-1, 1.0), (1, -1.0), (2, 0.5)],
            4 => &[(-2, 1.0), (-1, -4.0), (0, 6.0), (1, -4.0), (2, 1.0)],
            _ => panic!("stencil supports derivative orders 1..=4, got {order}"),
        }
    }
    let central = |value: &dyn Fn(f64) -> f64, eta: f64, order: usize, h: f64| -> f64 {
        let one = |hh: f64| {
            stencil(order)
                .iter()
                .map(|&(off, c)| c * value(eta + (off as f64) * hh))
                .sum::<f64>()
                / hh.powi(order as i32)
        };
        (4.0 * one(h * 0.5) - one(h)) / 3.0
    };

    for link in &links {
        // log S(eta): value = slot 0; analytic derivatives are -r, -dr, -ddr, -dddr.
        let log_s_value = |eta: f64| {
            SurvivalLocationScaleFamily::exact_survival_neglog_derivatives_fourth_rescaled(
                link, eta, 0.0,
            )
            .expect("log-survival stack")
            .0
        };
        // log f(eta): value = slot 0; analytic derivatives are d1..d4.
        let log_pdf_value = |eta: f64| {
            SurvivalLocationScaleFamily::exact_log_pdf_derivatives_rescaled(link, eta, 0.0)
                .expect("log-pdf stack")
                .0
        };
        for &eta in &etas {
            let (_, r, dr, ddr, dddr) =
                SurvivalLocationScaleFamily::exact_survival_neglog_derivatives_fourth_rescaled(
                    link, eta, 0.0,
                )
                .expect("log-survival stack");
            let log_s_analytic = [-r, -dr, -ddr, -dddr];
            let (_, p1, p2, p3, p4) =
                SurvivalLocationScaleFamily::exact_log_pdf_derivatives_rescaled(link, eta, 0.0)
                    .expect("log-pdf stack");
            let log_pdf_analytic = [p1, p2, p3, p4];

            for (k, &analytic) in log_s_analytic.iter().enumerate() {
                let order = k + 1;
                let h = match order {
                    1 | 2 => 1e-3,
                    3 => 3e-3,
                    4 => 1e-2,
                    _ => unreachable!("stencil supports derivative orders 1..=4"),
                };
                let fd = central(&log_s_value, eta, order, h);
                assert!(
                    (analytic - fd).abs() <= 5e-4 * analytic.abs().max(1.0) + 1e-6,
                    "logS d{order} mismatch for {link:?} at eta={eta}: analytic={analytic} fd={fd}"
                );
                if analytic.abs() > 1e-5 {
                    assert!(
                        (-analytic - fd).abs() > 5e-4 * analytic.abs().max(1.0) + 1e-6,
                        "witness failed to reject logS d{order} sign flip for {link:?} at eta={eta}"
                    );
                }
            }
            for (k, &analytic) in log_pdf_analytic.iter().enumerate() {
                let order = k + 1;
                let h = match order {
                    1 | 2 => 1e-3,
                    3 => 3e-3,
                    4 => 1e-2,
                    _ => unreachable!("stencil supports derivative orders 1..=4"),
                };
                let fd = central(&log_pdf_value, eta, order, h);
                assert!(
                    (analytic - fd).abs() <= 5e-4 * analytic.abs().max(1.0) + 1e-6,
                    "logpdf d{order} mismatch for {link:?} at eta={eta}: analytic={analytic} fd={fd}"
                );
            }
        }
    }
}

#[test]
fn exact_log_pdf_derivatives_rescaled_scale_cloglog_uniformly() {
    let eta = 501.0;
    let log_scale = 1.0;
    let (logf, d1, d2, d3, d4) = SurvivalLocationScaleFamily::exact_log_pdf_derivatives_rescaled(
        &InverseLink::Standard(StandardLink::CLogLog),
        eta,
        log_scale,
    )
    .expect("rescaled cloglog log-pdf derivatives");
    let (unscaled_logf, u1, u2, u3, u4) =
        SurvivalLocationScaleFamily::exact_log_pdf_derivatives_rescaled(
            &InverseLink::Standard(StandardLink::CLogLog),
            eta,
            0.0,
        )
        .expect("unscaled cloglog log-pdf derivatives");
    let scale = (-log_scale).exp();
    let expected_d1 = scale * u1;
    let expected_d2 = scale * u2;
    let expected_d3 = scale * u3;
    let expected_d4 = scale * u4;

    assert_eq!(logf, unscaled_logf);
    assert!((d1 - expected_d1).abs() <= 1e-12 * expected_d1.abs());
    assert!((d2 - expected_d2).abs() <= 1e-12 * expected_d2.abs());
    assert!((d3 - expected_d3).abs() <= 1e-12 * expected_d3.abs());
    assert!((d4 - expected_d4).abs() <= 1e-12 * expected_d4.abs());
}

#[test]
fn exact_survival_neglog_derivatives_rescaled_scale_cloglog_uniformly() {
    // The survival ratio stack must carry the SAME exp(-L) derivative rescale
    // as the log-pdf stack: the two enter the joint Hessian side by side, and
    // the logdet correction `logdet(H_exact) = logdet(H_scaled) + p*L` is only
    // valid if EVERY row's curvature (event, censored, and left-truncated
    // alike) is scaled uniformly. The log S value channel stays unshifted.
    let eta = 2.25_f64;
    let log_scale = 1.5_f64;
    let raw = eta.exp();
    let scaled = (eta - log_scale).exp();

    let (log_s, r, dr, ddr, dddr) =
        SurvivalLocationScaleFamily::exact_survival_neglog_derivatives_fourth_rescaled(
            &InverseLink::Standard(StandardLink::CLogLog),
            eta,
            log_scale,
        )
        .expect("rescaled cloglog survival derivatives");

    assert!((log_s + raw).abs() <= 1e-15 * raw);
    for (label, actual) in [("r", r), ("dr", dr), ("ddr", ddr), ("dddr", dddr)] {
        assert!(
            (actual - scaled).abs() <= 1e-15 * scaled,
            "CLogLog survival ratio derivative {label} must scale by exp(-L): actual={actual} expected={scaled}"
        );
    }

    let ((pair_log_s, pair_r, pair_dr, pair_ddr, pair_dddr), _) =
        SurvivalLocationScaleFamily::clglog_exit_pair(eta, log_scale);
    assert!((pair_log_s + raw).abs() <= 1e-15 * raw);
    for (label, actual) in [
        ("pair r", pair_r),
        ("pair dr", pair_dr),
        ("pair ddr", pair_ddr),
        ("pair dddr", pair_dddr),
    ] {
        assert!(
            (actual - scaled).abs() <= 1e-15 * scaled,
            "fused CLogLog survival ratio derivative {label} must scale by exp(-L): actual={actual} expected={scaled}"
        );
    }
}

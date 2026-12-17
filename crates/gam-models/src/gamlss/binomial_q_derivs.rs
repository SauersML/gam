//! Derivatives of the binomial negative log-likelihood in the latent index `q`:
//!
//! ```text
//! F(q) = −w [y log G(q) + (1 − y) log(1 − G(q))]
//! ```
//!
//! for the inverse link `G`. The exact joint Newton calculus of the binomial
//! location-scale families reads the stack `[F′, F″, F‴, F⁗]`. Probit, logit and
//! cloglog have closed forms that stay exact in both tails; every other link
//! composes its inverse-link jet with the log-likelihood's derivatives in `μ`.
//! No probability is floored anywhere: a derivative that underflows is zero, and
//! a tail probability of `1e-200` is used as it is (#948).

use gam_math::jet_tower::Tower4;
use gam_math::probability::normal_logcdf_derivatives;
use gam_problem::{InverseLink, StandardLink};
use gam_solve::mixture_link::inverse_link_pdfthird_derivative_for_inverse_link;

/// `[F′, F″, F‴]` at `q`, where `mu, d1, d2, d3` are `G(q)` and its first three
/// derivatives.
#[inline]
pub(super) fn binomial_neglog_q_derivatives_dispatch(
    y: f64,
    weight: f64,
    q: f64,
    mu: f64,
    d1: f64,
    d2: f64,
    d3: f64,
    link_kind: &InverseLink,
) -> (f64, f64, f64) {
    let [m1, m2, m3, _] = closed_form_stack(y, weight, q, link_kind)
        .unwrap_or_else(|| stack_from_jet(y, weight, [mu, d1, d2, d3], None));
    (m1, m2, m3)
}

/// `[F′, F″, F‴, F⁗]` at `q`, where `jet` is `G(q)` and its first three
/// derivatives. A link without a closed form evaluates `G⁗` for the last entry
/// only if `fourth` asks for it, and leaves it zero otherwise.
#[inline]
pub(super) fn binomial_neglog_q_derivative_stack(
    y: f64,
    weight: f64,
    q: f64,
    jet: [f64; 4],
    link_kind: &InverseLink,
    fourth: bool,
) -> Result<[f64; 4], String> {
    if let Some(stack) = closed_form_stack(y, weight, q, link_kind) {
        return Ok(stack);
    }
    // `G⁗` is the THIRD derivative of the density `G′` (#947).
    let d4 = if fourth {
        Some(
            inverse_link_pdfthird_derivative_for_inverse_link(link_kind, q).map_err(|e| {
                format!("binomial inverse-link third derivative evaluation failed: {e}")
            })?,
        )
    } else {
        None
    };
    Ok(stack_from_jet(y, weight, jet, d4))
}

#[inline]
fn closed_form_stack(y: f64, weight: f64, q: f64, link_kind: &InverseLink) -> Option<[f64; 4]> {
    match link_kind {
        InverseLink::Standard(StandardLink::Probit) => Some(probit_stack(y, weight, q)),
        InverseLink::Standard(StandardLink::Logit) => Some(logit_stack(y, weight, q)),
        InverseLink::Standard(StandardLink::CLogLog) => Some(cloglog_stack(y, weight, q)),
        _ => None,
    }
}

/// The stack of any link from `jet = [μ, μ′, μ″, μ‴]` and `μ⁗`: the composition
/// `ℓ(μ(q))` as one jet, so that no chain-rule coefficient is written by hand.
/// Without `μ⁗` the fourth entry is zero.
#[inline]
fn stack_from_jet(
    y: f64,
    weight: f64,
    [mu, d1, d2, d3]: [f64; 4],
    d4: Option<f64>,
) -> [f64; 4] {
    // A saturated μ has no finite derivatives in μ, but those in q have vanished
    // with the inverse link's density, so zero is their value (#948).
    if weight == 0.0 || !(mu > 0.0 && mu < 1.0) {
        return [0.0; 4];
    }
    let mut inner = Tower4::<1>::constant(mu);
    inner.g[0] = d1;
    inner.h[0][0] = d2;
    inner.t3[0][0][0] = d3;
    inner.t4[0][0][0][0] = d4.unwrap_or(0.0);
    let [l1, l2, l3, l4] = loglik_mu_derivatives(y, mu);
    let loglik = inner.compose_unary([0.0, l1, l2, l3, l4]);
    let fourth = match d4 {
        Some(d4) if [d1, d2, d3, d4].into_iter().all(f64::is_finite) => {
            -weight * loglik.t4[0][0][0][0]
        }
        _ => 0.0,
    };
    [
        -weight * loglik.g[0],
        -weight * loglik.h[0][0],
        -weight * loglik.t3[0][0][0],
        fourth,
    ]
}

/// `[ℓ′, ℓ″, ℓ‴, ℓ⁗]` of `ℓ(μ) = y ln μ + (1 − y) ln(1 − μ)` for `μ` in `(0, 1)`.
/// A term whose coefficient (`y` or `1 − y`) is zero is dropped, so a saturated μ
/// on a compatible observation cannot make `0/0`.
#[inline]
fn loglik_mu_derivatives(y: f64, mu: f64) -> [f64; 4] {
    let [a1, a2, a3, a4] = if y == 0.0 {
        [0.0; 4]
    } else {
        let im = 1.0 / mu;
        let y_im = y * im;
        [
            y_im,
            -y_im * im,
            2.0 * y_im * im * im,
            -6.0 * y_im * im * im * im,
        ]
    };
    let z = 1.0 - y;
    let [b1, b2, b3, b4] = if z == 0.0 {
        [0.0; 4]
    } else {
        let io = 1.0 / (1.0 - mu);
        let z_io = z * io;
        [
            -z_io,
            -z_io * io,
            -2.0 * z_io * io * io,
            -6.0 * z_io * io * io * io,
        ]
    };
    [a1 + b1, a2 + b2, a3 + b3, a4 + b4]
}

/// Probit: `F = −w [y log Φ(q) + (1 − y) log Φ(−q)]`, from the shared `log Φ`
/// stack, which carries both separated tails without cancellation.
#[inline]
pub(super) fn probit_stack(y: f64, weight: f64, q: f64) -> [f64; 4] {
    if weight == 0.0 {
        return [0.0; 4];
    }
    let left = normal_logcdf_derivatives(q);
    let right = normal_logcdf_derivatives(-q);
    let y0 = 1.0 - y;
    let mut out = [0.0; 4];
    for order in 1..=4 {
        let left_term = coefficient_product(y, left[order]);
        let reflected = if order % 2 == 0 {
            right[order]
        } else {
            -right[order]
        };
        let right_term = coefficient_product(y0, reflected);
        let derivative = -weight * (left_term + right_term);
        out[order - 1] = if derivative == 0.0 { 0.0 } else { derivative };
    }
    out
}

/// `coefficient * value`, with a zero coefficient beating an infinite value.
#[inline]
fn coefficient_product(coefficient: f64, value: f64) -> f64 {
    if coefficient == 0.0 {
        0.0
    } else {
        coefficient * value
    }
}

/// Logit: with `p = σ(q)` and `s = p(1 − p)`,
/// `[w(p − y), ws, ws(1 − 2p), ws(1 − 6s)]`.
///
/// `s` is formed from the tail exponential `t = e^{−|q|}` as `t/(1 + t)²`, so it
/// keeps full relative accuracy after `p` has rounded to 0 or 1, and vanishes
/// only when it underflows.
#[inline]
pub(super) fn logit_stack(y: f64, weight: f64, q: f64) -> [f64; 4] {
    if weight == 0.0 || !q.is_finite() {
        return [0.0; 4];
    }
    let t = (-q.abs()).exp();
    let denom = 1.0 + t;
    let p = if q >= 0.0 { 1.0 / denom } else { t / denom };
    let s = t / (denom * denom);
    let weighted_variance = weight * s;
    [
        weight * (p - y),
        weighted_variance,
        weighted_variance * (1.0 - 2.0 * p),
        weighted_variance * (1.0 - 6.0 * s),
    ]
}

/// `h(z) = z / (eᶻ − 1)`, with its limit 1 at `z = 0` and no overflow for large `z`.
#[inline]
fn cloglog_stable_h(z: f64) -> f64 {
    if z == 0.0 {
        return 1.0;
    }
    let expm1_z = z.exp_m1();
    if expm1_z.is_infinite() {
        // `z` itself may be infinite, and `inf * 0` is not zero.
        let r = (-z).exp();
        return if r == 0.0 { 0.0 } else { z * r / (1.0 - r) };
    }
    z / expm1_z
}

/// Cloglog: `G(q) = 1 − exp(−z)` with `z = e^q`, so the `y = 0` part of `F` is
/// `wz`, which is its own derivative, and the `y = 1` part is
/// `−w log(1 − e^{−z})`, whose derivatives are polynomials in `z` and
/// `h = z/(eᶻ − 1)` times `h`:
///
/// ```text
/// F′ = w[(1−y)z − yh]
/// F″ = w[(1−y)z + yh(h + z − 1)]
/// F‴ = w[(1−y)z − yh(2h² + 3(z−1)h + z² − 3z + 1)]
/// F⁗ = w[(1−y)z + yh(6h³ + 12(z−1)h² + (7z² − 18z + 7)h + z³ − 6z² + 7z − 1)]
/// ```
#[inline]
pub(super) fn cloglog_stack(y: f64, weight: f64, q: f64) -> [f64; 4] {
    if weight == 0.0 || !q.is_finite() {
        return [0.0; 4];
    }
    let z = q.exp();
    let h = cloglog_stable_h(z);
    let y0 = 1.0 - y;
    let y0_term = if y0 == 0.0 { 0.0 } else { y0 * z };
    // Once h rounds to zero, the y = 1 part is below precision, and its
    // polynomials would be `0 * inf`.
    if y == 0.0 || h == 0.0 {
        return [weight * y0_term; 4];
    }
    let h2 = h * h;
    let h3 = h2 * h;
    let z2 = z * z;
    let z3 = z2 * z;
    let y1_poly = 6.0 * h3 + 12.0 * (z - 1.0) * h2 + (7.0 * z2 - 18.0 * z + 7.0) * h + z3
        - 6.0 * z2
        + 7.0 * z
        - 1.0;
    [
        weight * (y0_term - y * h),
        weight * (y0_term + y * h * (h + z - 1.0)),
        weight * (y0_term - y * h * (2.0 * h2 + 3.0 * (z - 1.0) * h + z2 - 3.0 * z + 1.0)),
        weight * (y0_term + y * h * y1_poly),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `h(z) = z/expm1(z)` is `0/0` only at `z = 0`: the limit is exact there, and
    /// any nonzero argument, however small, is the quotient itself, which
    /// `expm1`'s accuracy keeps on the series `1 − z/2 + z²/12`.
    #[test]
    fn cloglog_stable_h_takes_its_limit_only_at_zero() {
        assert_eq!(cloglog_stable_h(0.0), 1.0);
        assert_eq!(cloglog_stable_h(-0.0), 1.0);
        // `expm1`'s one-ulp accuracy counts as two roundings, the division as one,
        // and the series' subtraction and addition as two more.
        let band = gam_linalg::roundoff::accumulation_growth(5);
        for z in [1.0e-300, -1.0e-300, 1.0e-13, -1.0e-13, 1.0e-9, -1.0e-9] {
            let h = cloglog_stable_h(z);
            let series = 1.0 - 0.5 * z + z * z / 12.0;
            assert!((h - series).abs() <= band, "z={z:e}: h={h:e}, series={series:e}");
        }
    }

    #[test]
    fn probit_closed_form_preserves_separated_and_compatible_tail_limits() {
        for (y, q, want) in [
            (1.0, f64::INFINITY, [0.0, 0.0, 0.0]),
            (0.0, f64::INFINITY, [f64::INFINITY, 2.0, 0.0]),
            (0.0, f64::NEG_INFINITY, [0.0, 0.0, 0.0]),
            (1.0, f64::NEG_INFINITY, [f64::NEG_INFINITY, 2.0, 0.0]),
        ] {
            assert_eq!(probit_stack(y, 2.0, q)[..3], want, "y={y}, q={q}");
        }
        assert!(probit_stack(0.5, 2.0, f64::NAN)[..3].iter().all(|m| m.is_nan()));
    }

    #[test]
    fn probit_closed_form_keeps_deep_tail_curvature_and_subnormal_channels() {
        let [m1, m2, m3, m4] = probit_stack(0.0, 1.0, 1.0e100);
        assert_eq!(m1, 1.0e100);
        assert_eq!(m2, 1.0);
        assert!(m3 > 0.0 && m3.is_finite());
        assert_eq!(m4, 0.0);

        let [m1, m2, m3, m4] = probit_stack(1.0, 1.0, 38.6);
        assert_eq!(m1, 0.0);
        assert!(m2 > 0.0 && m2.is_subnormal());
        assert!(m3 < 0.0 && m3.is_subnormal());
        assert!(m4 > 0.0 && m4.is_subnormal());
    }

    // Each `*_jet` is μ(q) and its first four derivatives, derived independently of
    // the production link machinery.

    /// Cauchit, `μ = ½ + atan(q)/π`. With `u = 1 + q²`:
    ///   μ' = 1/(πu), μ'' = −2q/(πu²), μ''' = 2(3q² − 1)/(πu³), μ'''' = 24q(1 − q²)/(πu⁴)
    fn cauchit_jet(q: f64) -> ([f64; 4], f64) {
        let u = 1.0 + q * q;
        let pi = std::f64::consts::PI;
        (
            [
                0.5 + q.atan() / pi,
                1.0 / (pi * u),
                -2.0 * q / (pi * u.powi(2)),
                2.0 * (3.0 * q * q - 1.0) / (pi * u.powi(3)),
            ],
            24.0 * q * (1.0 - q * q) / (pi * u.powi(4)),
        )
    }

    /// Logit, `μ = p = σ(q)`. With `s = p(1 − p)`:
    ///   μ' = s, μ'' = s(1 − 2p), μ''' = s(1 − 6s), μ'''' = s(1 − 2p)(1 − 12s)
    fn logit_jet(q: f64) -> ([f64; 4], f64) {
        let p = 1.0 / (1.0 + (-q).exp());
        let s = p * (1.0 - p);
        (
            [p, s, s * (1.0 - 2.0 * p), s * (1.0 - 6.0 * s)],
            s * (1.0 - 2.0 * p) * (1.0 - 12.0 * s),
        )
    }

    /// Cloglog, `μ = 1 − e^{−t}` with `t = e^q`. With `A = t e^{−t}`:
    ///   μ' = A, μ'' = A(1 − t), μ''' = A(1 − 3t + t²), μ'''' = A(1 − 7t + 6t² − t³)
    fn cloglog_jet(q: f64) -> ([f64; 4], f64) {
        let t = q.exp();
        let a = t * (-t).exp();
        (
            [
                -(-t).exp_m1(),
                a,
                a * (1.0 - t),
                a * (1.0 - 3.0 * t + t * t),
            ],
            a * (1.0 - 7.0 * t + 6.0 * t * t - t * t * t),
        )
    }

    fn stack_of(jet: fn(f64) -> ([f64; 4], f64), y: f64, weight: f64, q: f64) -> [f64; 4] {
        let (jet, d4) = jet(q);
        stack_from_jet(y, weight, jet, Some(d4))
    }

    /// A five-point central difference.
    fn central_fd(sample: impl Fn(f64) -> f64, q: f64, h: f64) -> f64 {
        (-sample(q + 2.0 * h) + 8.0 * sample(q + h) - 8.0 * sample(q - h) + sample(q - 2.0 * h))
            / (12.0 * h)
    }

    #[test]
    fn generic_binomial_m4_matches_finite_difference_of_m3_cauchit() {
        // Pins the composition's fourth derivative without reading which helper the
        // dispatch takes `μ⁗` from (#947: the wrong one flipped sign and size).
        for (y, weight, q) in [(0.3, 2.0, 0.7), (0.8, 1.0, -0.4), (0.1, 3.0, 1.3), (0.6, 0.5, -1.1)] {
            let fd = central_fd(|x| stack_of(cauchit_jet, y, weight, x)[2], q, 1e-4);
            let analytic = stack_of(cauchit_jet, y, weight, q)[3];
            assert!(
                (analytic - fd).abs() < 1e-5 * (1.0 + analytic.abs()),
                "cauchit m4 (y={y}, w={weight}, q={q}): analytic={analytic}, fd={fd}"
            );
        }
    }

    #[test]
    fn generic_binomial_m4_matches_analytic_cauchit_ground_truth() {
        // #947: at q=0.7, y=0.3, w=2 the right m4 is +2.1168155916; taking `μ⁗`
        // one order too high gave −10.3779706944. The dispatch is what chose wrongly.
        let link = InverseLink::Standard(StandardLink::Cauchit);
        let (jet, _) = cauchit_jet(0.7);
        let dispatched = binomial_neglog_q_derivative_stack(0.3, 2.0, 0.7, jet, &link, true)
            .expect("cauchit stack")[3];
        for analytic in [dispatched, stack_of(cauchit_jet, 0.3, 2.0, 0.7)[3]] {
            assert!(
                (analytic - 2.1168155916).abs() < 1e-7,
                "expected +2.1168155916, got {analytic}"
            );
        }
        let without = binomial_neglog_q_derivative_stack(0.3, 2.0, 0.7, jet, &link, false)
            .expect("cauchit stack");
        assert_eq!(without[3], 0.0, "the fourth derivative was not asked for");
    }

    /// Each entry of `stack` must be the derivative of the one before it, starting
    /// from `loss` itself. That pins every sign and coefficient a closed form
    /// assembles (#947, #948) without a second hand derivation.
    fn assert_fd_ladder(
        name: &str,
        loss: fn(f64, f64, f64) -> f64,
        stack: fn(f64, f64, f64) -> [f64; 4],
    ) {
        for (y, w, q) in [
            (0.3, 2.0, 0.7),
            (0.8, 1.0, -0.4),
            (0.0, 1.5, 1.3),
            (1.0, 0.5, -1.1),
            (0.42, 3.0, 0.0),
        ] {
            for order in 0..4 {
                let below = |x: f64| match order {
                    0 => loss(y, w, x),
                    _ => stack(y, w, x)[order - 1],
                };
                let fd = central_fd(below, q, 1.0e-3);
                let analytic = stack(y, w, q)[order];
                assert!(
                    analytic.abs() > 1.0e-9 || fd.abs() > 1.0e-9,
                    "{name}(y={y}, w={w}) derivative {} at q={q} is zero and proves nothing",
                    order + 1
                );
                assert!(
                    (analytic - fd).abs() < 2.0e-6 * (1.0 + analytic.abs()),
                    "{name}(y={y}, w={w}) derivative {} at q={q}: analytic={analytic} fd={fd}",
                    order + 1
                );
            }
        }
    }

    #[test]
    fn probit_closed_form_tower_is_finite_difference_consistent_from_its_loss_932() {
        // The value channel of `normal_logcdf_derivatives`, which `probit_stack`
        // never reads.
        let loss = |y: f64, weight: f64, q: f64| {
            let left = normal_logcdf_derivatives(q);
            let right = normal_logcdf_derivatives(-q);
            -weight * (y * left[0] + (1.0 - y) * right[0])
        };
        assert_fd_ladder("probit", loss, probit_stack);
    }

    #[test]
    fn cloglog_closed_form_tower_is_finite_difference_consistent_from_its_loss_932() {
        // `log(1 − μ) = −t` exactly, so the loss shares nothing with the closed form.
        let loss = |y: f64, weight: f64, q: f64| {
            let t = q.exp();
            let log_mu = (-(-t).exp_m1()).ln();
            -weight * (y * log_mu + (1.0 - y) * (-t))
        };
        assert_fd_ladder("cloglog", loss, cloglog_stack);
    }

    /// A closed form and the jet composition are independent computations of one
    /// stack, so where μ is well inside (0, 1) they agree to rounding (#948).
    #[test]
    fn closed_forms_agree_with_the_generic_jet_path_932() {
        type Closed = fn(f64, f64, f64) -> [f64; 4];
        type Jet = fn(f64) -> ([f64; 4], f64);
        let links: [(&str, Closed, Jet, f64); 2] = [
            ("logit", logit_stack, logit_jet, 2.0),
            ("cloglog", cloglog_stack, cloglog_jet, 0.9),
        ];
        for (name, closed, jet, high) in links {
            for (y, w, q) in [
                (0.3, 2.0, 0.5),
                (0.7, 1.0, -1.3),
                (0.0, 1.5, high),
                (1.0, 0.5, -0.8),
                (0.42, 3.0, 0.0),
            ] {
                let mu = jet(q).0[0];
                assert!(
                    mu > 1.0e-6 && mu < 1.0 - 1.0e-6,
                    "{name} q={q}: mu={mu} is not well inside (0, 1)"
                );
                let a = closed(y, w, q);
                let b = stack_of(jet, y, w, q);
                let tolerance = 1e-9 * (1.0 + a.iter().map(|m| m.abs()).sum::<f64>());
                for order in 0..4 {
                    assert!(
                        (a[order] - b[order]).abs() < tolerance,
                        "{name} q={q} derivative {}: closed={} jet={}",
                        order + 1,
                        a[order],
                        b[order]
                    );
                }
            }
        }
    }

    #[test]
    fn logit_curvature_exact_through_the_old_clamp_boundary() {
        // #948: past q ≈ 23 the variance used to be floored near 1e-10. It is
        // s = e^{-q}/(1+e^{-q})², and must come out as that.
        for q in [24.0_f64, 30.0, 40.0, 50.0] {
            let t = (-q).exp();
            let denom = 1.0 + t;
            let s_exact = t / (denom * denom);
            let [_, m2, _, m4] = logit_stack(1.0, 1.0, q);
            assert!(
                (m2 - s_exact).abs() <= 1e-12 * s_exact,
                "q={q}: m2={m2} != exact s={s_exact}"
            );
            assert!(m2 < 1e-10, "q={q}: m2={m2} looks floored");
            assert!(
                (m4 - s_exact * (1.0 - 6.0 * s_exact)).abs() <= 1e-12 * s_exact,
                "q={q}: m4={m4} not exact ws(1-6s)"
            );
        }
    }

    #[test]
    fn generic_jet_uses_raw_sub_min_prob_mu_not_floored() {
        // #948: μ = 1e-12 lies below the old floor of 1e-10. A unit jet leaves only
        // m1 = −wy/μ and m4 = 6wy/μ⁴.
        let mu = 1e-12_f64;
        let [m1, _, _, m4] = stack_from_jet(1.0, 1.0, [mu, 1.0, 0.0, 0.0], Some(0.0));
        let exact = 6.0 / mu.powi(4);
        assert!(
            (m4 - exact).abs() <= 1e-6 * exact,
            "m4 should be 6/μ⁴={exact}, got {m4}"
        );
        assert!(
            (m1 + 1.0 / mu).abs() <= 1e-6 / mu,
            "m1 should be −1/μ={}, got {m1}",
            -1.0 / mu
        );
    }

    #[test]
    fn generic_jet_saturated_boundary_collapses_to_zero() {
        for mu in [0.0_f64, 1.0, -0.0, f64::NAN, f64::INFINITY] {
            let stack = stack_from_jet(0.7, 2.0, [mu, 1.0, 0.5, 0.1], Some(0.2));
            assert_eq!(stack, [0.0; 4], "boundary μ={mu}");
        }
    }

    #[test]
    fn loglik_mu_derivatives_no_nan_at_compatible_boundary() {
        for (y, first) in [(0.0, -1.0), (1.0, 1.0)] {
            let l = loglik_mu_derivatives(y, y);
            assert!(l.iter().all(|v| v.is_finite()), "y=μ={y} gave {l:?}");
            assert_eq!(l[0], first, "ℓ′ at y=μ={y}");
        }
    }

    /// The dispatch prefers a closed form to the generic jet, so the closed form
    /// must be the faster one (#932).
    #[test]
    fn release_measure_binomial_q_closed_forms_vs_generic_jet_932() {
        use gam_math::paired_timing::{SpeedGate, batched, paired_interleaved};

        if cfg!(debug_assertions) {
            return;
        }
        let (y, w, q0) = (0.7_f64, 1.3_f64, -0.6_f64);
        let mut gate = SpeedGate::open("BINOMIAL-Q-DISPATCH-932");
        let timing = paired_interleaved(
            15,
            5_000,
            0x9320_D15B,
            batched(64, |nudge| logit_stack(y, w, q0 + nudge).iter().sum()),
            batched(64, |nudge| stack_of(logit_jet, y, w, q0 + nudge).iter().sum()),
        );
        gate.faster("link=logit", &timing, "production_closed", "generic_jet");
        gate.finish();
    }
}

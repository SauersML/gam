//! The derived expected-information rows of the binomial location-scale families
//! against the product-rule coefficients they replaced: agreement in every
//! build, speed in the release profile. The third directional derivative is
//! graded by differencing the second
//! (`..._third_directional_matches_difference_of_second_2677`).
use super::*;
use gam_math::paired_timing::{SpeedGate, paired_interleaved};

#[derive(Clone, Copy)]
struct NonWiggleQDerivs {
    q_t: f64,
    q_ls: f64,
    q_tl: f64,
    q_ll: f64,
    q_tl_ls: f64,
    q_ll_ls: f64,
}

/// The derivatives of `q = -eta_t / sigma` in `(eta_t, log sigma)`.
fn nonwiggle_q_derivs(eta_t: f64, sigma: f64) -> NonWiggleQDerivs {
    let inv_sigma = sigma.recip();
    let q_t = -inv_sigma;
    let q_ls = eta_t * inv_sigma;
    let q_tl = inv_sigma;
    let q_ll = -eta_t * inv_sigma;
    let q_tl_ls = -inv_sigma;
    let q_ll_ls = eta_t * inv_sigma;
    NonWiggleQDerivs {
        q_t,
        q_ls,
        q_tl,
        q_ll,
        q_tl_ls,
        q_ll_ls,
    }
}

#[derive(Clone, Copy)]
struct NonWiggleQDirectional {
    delta_q: f64,
    delta_q_t: f64,
    delta_q_ls: f64,
}

/// `q`, `q_t` and `q_ls` moved along `(d_eta_t, d_eta_ls)`.
fn nonwiggle_q_directional(
    q: NonWiggleQDerivs,
    d_eta_t: f64,
    d_eta_ls: f64,
) -> NonWiggleQDirectional {
    NonWiggleQDirectional {
        delta_q: q.q_t * d_eta_t + q.q_ls * d_eta_ls,
        delta_q_t: q.q_tl * d_eta_ls,
        delta_q_ls: q.q_tl * d_eta_t + q.q_ll * d_eta_ls,
    }
}

#[derive(Clone, Copy)]
struct Row {
    eta_t: f64,
    sigma: f64,
    stack: [f64; 4],
    u: [f64; 2],
    v: [f64; 2],
    /// `(w′, w″, w‴)` of the wiggle at the row's `q0`.
    warp: [f64; 3],
    /// The wiggle's value and first two derivatives along each direction.
    u_wiggle: [f64; 3],
    v_wiggle: [f64; 3],
}

/// Logistic threshold-scale rows with the information stack `w·(p, p′, p″, p‴)`,
/// `p = μ(1 − μ)`.
fn rows() -> Vec<Row> {
    (0..512)
        .map(|index| {
            let x = f64::from(index);
            let eta_t = 1.6 * (x * 0.17 + 0.3).sin() - 0.4 * (x * 0.09).cos();
            let sigma = (0.8 * (x * 0.11 + 0.2).sin() - 0.25 * (x * 0.07).cos()).exp();
            let weight = 0.55 + 0.45 * (x * 0.19 + 1.0).sin().abs();
            let mu = 1.0 / (1.0 + (eta_t / sigma).exp());
            let p = mu * (1.0 - mu);
            let slope = 1.0 - 2.0 * mu;
            Row {
                eta_t,
                sigma,
                stack: [1.0, slope, 1.0 - 6.0 * p, slope * (1.0 - 12.0 * p)]
                    .map(|factor| weight * p * factor),
                u: [0.7 * (x * 0.23 + 0.4).cos(), -0.6 * (x * 0.29 + 0.1).sin()],
                v: [-0.5 * (x * 0.21 + 0.9).sin(), 0.8 * (x * 0.27 + 0.5).cos()],
                warp: [0.3, 0.7, -0.4].map(|size| size * (x * 0.13 + size).sin()),
                u_wiggle: [0.5, -0.8, 0.6].map(|size| size * (x * 0.31 + size).cos()),
                v_wiggle: [-0.4, 0.9, 0.7].map(|size| size * (x * 0.37 + size).sin()),
            }
        })
        .collect()
}

fn information_row(row: &Row) -> BinomialLsInformationRow {
    BinomialLsInformationRow {
        q0: binomial_location_scale_q0(row.eta_t, row.sigma),
        inv_sigma: row.sigma.recip(),
        stack: row.stack,
    }
}

fn hand_first(row: &Row) -> [f64; 3] {
    let [f, f1, _, _] = row.stack;
    let q = nonwiggle_q_derivs(row.eta_t, row.sigma);
    let u = nonwiggle_q_directional(q, row.u[0], row.u[1]);
    [
        f1 * u.delta_q * q.q_t * q.q_t + 2.0 * f * q.q_t * u.delta_q_t,
        f1 * u.delta_q * q.q_t * q.q_ls + f * (u.delta_q_t * q.q_ls + q.q_t * u.delta_q_ls),
        f1 * u.delta_q * q.q_ls * q.q_ls + 2.0 * f * q.q_ls * u.delta_q_ls,
    ]
}

fn hand_second(row: &Row) -> [f64; 3] {
    let [f, f1, f2, _] = row.stack;
    let q = nonwiggle_q_derivs(row.eta_t, row.sigma);
    let ([u_t, u_ls], [v_t, v_ls]) = (row.u, row.v);
    let u = nonwiggle_q_directional(q, u_t, u_ls);
    let v = nonwiggle_q_directional(q, v_t, v_ls);
    let q_uv = q.q_tl * (u_t * v_ls + v_t * u_ls) + q.q_ll * u_ls * v_ls;
    let q_t_uv = q.q_tl_ls * u_ls * v_ls;
    let q_ls_uv = q.q_tl_ls * (u_ls * v_t + v_ls * u_t) + q.q_ll_ls * u_ls * v_ls;
    let scalar = f2 * u.delta_q * v.delta_q + f1 * q_uv;
    [
        scalar * q.q_t * q.q_t
            + 2.0 * f1 * u.delta_q * q.q_t * v.delta_q_t
            + 2.0 * f1 * v.delta_q * q.q_t * u.delta_q_t
            + 2.0 * f * (q.q_t * q_t_uv + u.delta_q_t * v.delta_q_t),
        scalar * q.q_t * q.q_ls
            + f1 * u.delta_q * (v.delta_q_t * q.q_ls + q.q_t * v.delta_q_ls)
            + f1 * v.delta_q * (u.delta_q_t * q.q_ls + q.q_t * u.delta_q_ls)
            + f * (q_t_uv * q.q_ls
                + q.q_t * q_ls_uv
                + u.delta_q_t * v.delta_q_ls
                + v.delta_q_t * u.delta_q_ls),
        scalar * q.q_ls * q.q_ls
            + 2.0 * f1 * u.delta_q * q.q_ls * v.delta_q_ls
            + 2.0 * f1 * v.delta_q * q.q_ls * u.delta_q_ls
            + 2.0 * f * (q.q_ls * q_ls_uv + u.delta_q_ls * v.delta_q_ls),
    ]
}

/// `[tt, tl, ll, tw_b, tw_d, tw_dd, lw_b, lw_d, lw_dd, ww_bb, ww_bd, ww_bdd, ww_dd]`.
fn wiggle_coefficients(h: [[f64; 5]; 5]) -> [f64; 13] {
    [
        h[0][0], h[0][1], h[1][1], h[0][2], h[0][3], h[0][4], h[1][2], h[1][3], h[1][4], h[2][2],
        h[2][3], h[2][4], h[3][3],
    ]
}

fn wiggle_first(row: &Row) -> [f64; 13] {
    let ([w1, w2, w3], [f, f1, f2, _]) = (row.warp, row.stack);
    let ([u_t, u_ls], [b, d, dd]) = (row.u, row.u_wiggle);
    wiggle_coefficients(binomial_ls_wiggle_information_third_contracted(
        row.eta_t,
        0.0,
        0.0,
        0.0,
        0.0,
        row.sigma.recip(),
        1.0 + w1,
        w2,
        w3,
        f,
        f1,
        f2,
        &[u_t, u_ls, b, d, dd],
    ))
}

fn wiggle_second(row: &Row) -> [f64; 13] {
    let ([w1, w2, w3], [f, f1, f2, _]) = (row.warp, row.stack);
    let ([u_t, u_ls], [ub, ud, udd]) = (row.u, row.u_wiggle);
    let ([v_t, v_ls], [vb, vd, vdd]) = (row.v, row.v_wiggle);
    wiggle_coefficients(binomial_ls_wiggle_information_fourth_contracted(
        row.eta_t,
        0.0,
        0.0,
        0.0,
        0.0,
        row.sigma.recip(),
        1.0 + w1,
        w2,
        w3,
        f,
        f1,
        f2,
        &[u_t, u_ls, ub, ud, udd],
        &[v_t, v_ls, vb, vd, vdd],
    ))
}

fn hand_wiggle_first(row: &Row) -> [f64; 13] {
    let ([w1, g2, _], [f, f1, _, _]) = (row.warp, row.stack);
    let ([u_t, u_ls], [s0_u, s1_u, _]) = (row.u, row.u_wiggle);
    let q0 = nonwiggle_q_derivs(row.eta_t, row.sigma);
    let u = nonwiggle_q_directional(q0, u_t, u_ls);
    let m = 1.0 + w1;
    let (q_t, q_ls) = (m * q0.q_t, m * q0.q_ls);
    let delta_q = q_t * u_t + q_ls * u_ls + s0_u;
    let delta_m = g2 * u.delta_q + s1_u;
    let delta_q_t = delta_m * q0.q_t + m * u.delta_q_t;
    let delta_q_ls = delta_m * q0.q_ls + m * u.delta_q_ls;
    [
        f1 * delta_q * q_t * q_t + 2.0 * f * q_t * delta_q_t,
        f1 * delta_q * q_t * q_ls + f * (delta_q_t * q_ls + q_t * delta_q_ls),
        f1 * delta_q * q_ls * q_ls + 2.0 * f * q_ls * delta_q_ls,
        f1 * delta_q * q_t + f * delta_q_t,
        f * q_t * u.delta_q,
        0.0,
        f1 * delta_q * q_ls + f * delta_q_ls,
        f * q_ls * u.delta_q,
        0.0,
        f1 * delta_q,
        f * u.delta_q,
        0.0,
        0.0,
    ]
}

fn hand_wiggle_second(row: &Row) -> [f64; 13] {
    let ([w1, g2, g3], [f, f1, f2, _]) = (row.warp, row.stack);
    let ([u_t, u_ls], [v_t, v_ls], du, dv) = (row.u, row.v, row.u_wiggle, row.v_wiggle);
    let q0 = nonwiggle_q_derivs(row.eta_t, row.sigma);
    let ud = nonwiggle_q_directional(q0, u_t, u_ls);
    let vd = nonwiggle_q_directional(q0, v_t, v_ls);
    let m = 1.0 + w1;
    let (q_t, q_ls) = (m * q0.q_t, m * q0.q_ls);
    let (dq0u, dq0v) = (ud.delta_q, vd.delta_q);
    let dq0uv = vd.delta_q_t * u_t + vd.delta_q_ls * u_ls;
    let dm_u = g2 * dq0u + du[1];
    let dm_v = g2 * dq0v + dv[1];
    let dqu = q_t * u_t + q_ls * u_ls + du[0];
    let dqv = q_t * v_t + q_ls * v_ls + dv[0];
    let dquv = dm_v * (q0.q_t * u_t + q0.q_ls * u_ls) + m * dq0uv + du[1] * dq0v;
    let gu_t = dm_u * q0.q_t + m * ud.delta_q_t;
    let gu_ls = dm_u * q0.q_ls + m * ud.delta_q_ls;
    let gv_t = dm_v * q0.q_t + m * vd.delta_q_t;
    let gv_ls = dm_v * q0.q_ls + m * vd.delta_q_ls;
    let dm_uv = g3 * dq0u * dq0v + g2 * dq0uv + du[2] * dq0v + dv[2] * dq0u;
    let dt_uv = q0.q_tl_ls * u_ls * v_ls;
    let dls_uv = q0.q_tl_ls * (u_t * v_ls + u_ls * v_t) + q0.q_ll_ls * u_ls * v_ls;
    let guv_t = dm_uv * q0.q_t + dm_u * vd.delta_q_t + dm_v * ud.delta_q_t + m * dt_uv;
    let guv_ls = dm_uv * q0.q_ls + dm_u * vd.delta_q_ls + dm_v * ud.delta_q_ls + m * dls_uv;
    let (fu, fv) = (f1 * dqu, f1 * dqv);
    let fuv = f2 * dqu * dqv + f1 * dquv;
    [
        fuv * q_t * q_t
            + 2.0 * fu * gv_t * q_t
            + 2.0 * fv * gu_t * q_t
            + f * (2.0 * guv_t * q_t + 2.0 * gu_t * gv_t),
        fuv * q_t * q_ls
            + fu * (gv_t * q_ls + q_t * gv_ls)
            + fv * (gu_t * q_ls + q_t * gu_ls)
            + f * (guv_t * q_ls + gu_t * gv_ls + gv_t * gu_ls + q_t * guv_ls),
        fuv * q_ls * q_ls
            + 2.0 * fu * gv_ls * q_ls
            + 2.0 * fv * gu_ls * q_ls
            + f * (2.0 * guv_ls * q_ls + 2.0 * gu_ls * gv_ls),
        fuv * q_t + fu * gv_t + fv * gu_t + f * guv_t,
        fu * q_t * dq0v + fv * q_t * dq0u + f * (gu_t * dq0v + gv_t * dq0u + q_t * dq0uv),
        f * q_t * dq0u * dq0v,
        fuv * q_ls + fu * gv_ls + fv * gu_ls + f * guv_ls,
        fu * q_ls * dq0v + fv * q_ls * dq0u + f * (gu_ls * dq0v + gv_ls * dq0u + q_ls * dq0uv),
        f * q_ls * dq0u * dq0v,
        fuv,
        fu * dq0v + fv * dq0u + f * dq0uv,
        f * dq0u * dq0v,
        2.0 * f * dq0u * dq0v,
    ]
}

fn assert_agree<const N: usize>(
    order: &str,
    rows: &[Row],
    derived: impl Fn(&Row) -> [f64; N],
    hand: impl Fn(&Row) -> [f64; N],
) {
    let (mut scale, mut worst) = (0.0_f64, 0.0_f64);
    for row in rows {
        for (got, want) in derived(row).into_iter().zip(hand(row)) {
            scale = scale.max(want.abs());
            worst = worst.max((got - want).abs());
        }
    }
    assert!(scale > 0.1, "{order}: the rows are too flat to grade ({scale:e})");
    assert!(
        worst <= 32.0 * f64::EPSILON * scale,
        "{order}: worst difference {worst:e} at scale {scale:e}"
    );
}

/// One pass over the rows, each moved by the nudge so none can be hoisted.
fn pass<const N: usize>(
    rows: &[Row],
    nudge: f64,
    coefficients: impl Fn(&Row) -> [f64; N],
) -> f64 {
    rows.iter()
        .map(|row| {
            let nudged = Row {
                eta_t: row.eta_t + nudge,
                ..*row
            };
            coefficients(&nudged).iter().sum::<f64>()
        })
        .sum()
}

#[test]
fn location_scale_information_matches_and_outruns_the_product_rule_932() {
    let rows = rows();
    let first = |row: &Row| information_row(row).first_directional(row.u);
    let second = |row: &Row| information_row(row).second_directional(row.u, row.v);
    assert_agree("first", &rows, first, hand_first);
    assert_agree("second", &rows, second, hand_second);
    if cfg!(debug_assertions) {
        return;
    }
    let mut gate = SpeedGate::open("BINOMIAL-LS-INFO-932");
    let timing = paired_interleaved(
        15,
        256,
        0x932_0_B1F1,
        |nudge| pass(&rows, nudge, first),
        |nudge| pass(&rows, nudge, hand_first),
    );
    gate.faster("order=first", &timing, "derived", "hand");
    let timing = paired_interleaved(
        15,
        256,
        0x932_0_B1F2,
        |nudge| pass(&rows, nudge, second),
        |nudge| pass(&rows, nudge, hand_second),
    );
    gate.faster("order=second", &timing, "derived", "hand");
    gate.finish();
}

#[test]
fn wiggle_information_matches_and_outruns_the_product_rule_932() {
    let rows = rows();
    assert_agree("first", &rows, wiggle_first, hand_wiggle_first);
    assert_agree("second", &rows, wiggle_second, hand_wiggle_second);
    if cfg!(debug_assertions) {
        return;
    }
    let mut gate = SpeedGate::open("BINOMIAL-LS-WIGGLE-INFO-932");
    let timing = paired_interleaved(
        15,
        256,
        0x932_0_B1F3,
        |nudge| pass(&rows, nudge, wiggle_first),
        |nudge| pass(&rows, nudge, hand_wiggle_first),
    );
    gate.faster("order=first", &timing, "derived", "hand");
    let timing = paired_interleaved(
        15,
        256,
        0x932_0_B1F4,
        |nudge| pass(&rows, nudge, wiggle_second),
        |nudge| pass(&rows, nudge, hand_wiggle_second),
    );
    gate.faster("order=second", &timing, "derived", "hand");
    gate.finish();
}

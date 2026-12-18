//! The survival location-scale row with a link wiggle, a time wiggle or both, written
//! once in Taylor channels; its gradient, Hessian and contracted third and fourth
//! derivatives are generated from the expression (#932).

use super::channel_rows::Tied;
use super::far_tail::End;
use super::*;
use crate::gamlss::channel_rows::ChannelRow;
use gam_row_macros::row_program;

/// Taylor coefficients of a wiggle that a row reads: `0..=4` at the exit index, whose
/// rate factor `1 + B′(x)·β` asks for one more, `0..=3` at entry.
pub(super) const EXIT_ORDERS: usize = 5;
pub(super) const ENTRY_ORDERS: usize = 4;
/// The nine primaries of a row ([`SLS_ROW_K`]) and those Taylor coefficients of both wiggles, in
/// the order of the coefficients that they read: the time transform and its wiggle, the
/// location, log σ, the link's wiggle.
pub(crate) const SLS_WIGGLE_K: usize = SLS_ROW_K + 2 * (EXIT_ORDERS + ENTRY_ORDERS);
/// The first channel of the time wiggle, of the location and of the link wiggle.
pub(super) const TIME_WIGGLE: usize = 3;
pub(super) const LOCATION: usize = TIME_WIGGLE + EXIT_ORDERS + ENTRY_ORDERS;
pub(super) const LINK_WIGGLE: usize = LOCATION + 6;

// A wiggle `β` bends an index `x` into `x + Σ_j β_j B_j(x)`, at entry and at exit, and
// multiplies the exit index's rate by the slope `1 + Σ_j β_j B_j′(x)`. The time wiggle does
// this to the time transform `h`, the link wiggle to `q = −η_t·e^{−η_ls}`. With `h` and `ḣ`
// bent:
//
//   u0 = h0·e^{−η_ls0} + bent(q0),    u1 = h1·e^{−η_ls1} + bent(q1),
//   g  = ḣ − h1·η̇_ls + slope(q1)·(η_t1·η̇_ls − η̇_t).
//
// At one row a change of `β` adds to the bend a function of `x` of which only the Taylor
// coefficients at the row's own index matter: `exit_d`, `entry_d`, `time_exit_d` and
// `time_entry_d` are the `d`th ones. They are zero at the row, and a direction `v` in `β`
// moves them by `B^{(d)}(x)·v`. The channels `h0` and `h1` are the plain transform's
// distance from the row too, `h0_at` and `h1_at` its bent values there. The parameters
// `time0_k`, `time1_k`, `link0_k` and `link1_k` are the derivatives of a bent index in the
// plain one, `u0_k`, `u1_k` and `g_k` those of the row's parts ([`SurvivalExactRowKernel`]).
row_program! {
    fn sls_wiggle_program(
        h0,
        h1,
        h_rate,
        time_exit_0,
        time_exit_1,
        time_exit_2,
        time_exit_3,
        time_exit_4,
        time_entry_0,
        time_entry_1,
        time_entry_2,
        time_entry_3,
        eta_t1,
        eta_t0,
        eta_t_rate,
        eta_ls1,
        eta_ls0,
        eta_ls_rate,
        exit_0,
        exit_1,
        exit_2,
        exit_3,
        exit_4,
        entry_0,
        entry_1,
        entry_2,
        entry_3;
        h0_at,
        h1_at,
        inv_sigma0,
        inv_sigma1,
        time0_1,
        time0_2,
        time0_3,
        time0_4,
        time1_1,
        time1_2,
        time1_3,
        time1_4,
        time1_5,
        link0_1,
        link0_2,
        link0_3,
        link0_4,
        link1_1,
        link1_2,
        link1_3,
        link1_4,
        link1_5,
        u0_1,
        u0_2,
        u0_3,
        u0_4,
        u1_1,
        u1_2,
        u1_3,
        u1_4,
        g_1,
        g_2,
        g_3,
        g_4,
        log_scale
    )
    emit [order2, third, fourth];
    leaves { taylor => supplied }
    witnesses [];
    {
        let te0 = compose(taylor, time_entry_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let te1 = compose(taylor, time_entry_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let te2 = compose(taylor, time_entry_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let te3 = compose(taylor, time_entry_3, 0.0, 1.0, 0.0, 0.0, 0.0);
        let h0_linear = compose(taylor, h0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let h0_quadratic = compose(taylor, h0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let h0_cubic = compose(taylor, h0, 0.0, 0.0, 0.0, 1.0, 0.0);
        let h0_held = compose(taylor, h0, h0_at, time0_1, time0_2, time0_3, time0_4);
        let h0_moved =
            add(add(te0, mul(te1, h0_linear)), add(mul(te2, h0_quadratic), mul(te3, h0_cubic)));
        let h_entry = add(h0_held, h0_moved);

        let log_inv_sigma0 = neg(eta_ls0);
        let inv0 = compose(
            taylor, log_inv_sigma0, inv_sigma0, inv_sigma0, inv_sigma0, inv_sigma0, inv_sigma0
        );
        let q0 = neg(mul(eta_t0, inv0));
        let e0 = compose(taylor, entry_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let e1 = compose(taylor, entry_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let e2 = compose(taylor, entry_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let e3 = compose(taylor, entry_3, 0.0, 1.0, 0.0, 0.0, 0.0);
        let q0_linear = compose(taylor, q0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let q0_quadratic = compose(taylor, q0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let q0_cubic = compose(taylor, q0, 0.0, 0.0, 0.0, 1.0, 0.0);
        let q0_held = compose(taylor, q0, 0.0, link0_1, link0_2, link0_3, link0_4);
        let q0_moved =
            add(add(e0, mul(e1, q0_linear)), add(mul(e2, q0_quadratic), mul(e3, q0_cubic)));
        let u0 = add(mul(h_entry, inv0), add(q0_held, q0_moved));

        let tx0 = compose(taylor, time_exit_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let tx1 = compose(taylor, time_exit_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let tx2 = compose(taylor, time_exit_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let tx3 = compose(taylor, time_exit_3, 0.0, 1.0, 0.0, 0.0, 0.0);
        let tx4 = compose(taylor, time_exit_4, 0.0, 1.0, 0.0, 0.0, 0.0);
        let h1_linear = compose(taylor, h1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let h1_quadratic = compose(taylor, h1, 0.0, 0.0, 1.0, 0.0, 0.0);
        let h1_cubic = compose(taylor, h1, 0.0, 0.0, 0.0, 1.0, 0.0);
        let h1_held = compose(taylor, h1, h1_at, time1_1, time1_2, time1_3, time1_4);
        let h1_moved =
            add(add(tx0, mul(tx1, h1_linear)), add(mul(tx2, h1_quadratic), mul(tx3, h1_cubic)));
        let h_exit = add(h1_held, h1_moved);
        // The slope of the same bend, whose Taylor coefficients come one order later.
        let h1_slope = compose(taylor, h1, time1_1, time1_2, time1_3, time1_4, time1_5);
        let h1_slope_moved =
            add(add(tx1, mul(tx2, h1_linear)), add(mul(tx3, h1_quadratic), mul(tx4, h1_cubic)));
        let h_exit_rate = mul(add(h1_slope, h1_slope_moved), h_rate);

        let log_inv_sigma1 = neg(eta_ls1);
        let inv1 = compose(
            taylor, log_inv_sigma1, inv_sigma1, inv_sigma1, inv_sigma1, inv_sigma1, inv_sigma1
        );
        let q1 = neg(mul(eta_t1, inv1));
        let x0 = compose(taylor, exit_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let x1 = compose(taylor, exit_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let x2 = compose(taylor, exit_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let x3 = compose(taylor, exit_3, 0.0, 1.0, 0.0, 0.0, 0.0);
        let x4 = compose(taylor, exit_4, 0.0, 1.0, 0.0, 0.0, 0.0);
        let q1_linear = compose(taylor, q1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let q1_quadratic = compose(taylor, q1, 0.0, 0.0, 1.0, 0.0, 0.0);
        let q1_cubic = compose(taylor, q1, 0.0, 0.0, 0.0, 1.0, 0.0);
        let q1_held = compose(taylor, q1, 0.0, link1_1, link1_2, link1_3, link1_4);
        let q1_moved =
            add(add(x0, mul(x1, q1_linear)), add(mul(x2, q1_quadratic), mul(x3, q1_cubic)));
        let u1 = add(mul(h_exit, inv1), add(q1_held, q1_moved));

        let q1_slope = compose(taylor, q1, link1_1, link1_2, link1_3, link1_4, link1_5);
        let q1_slope_moved =
            add(add(x1, mul(x2, q1_linear)), add(mul(x3, q1_quadratic), mul(x4, q1_cubic)));
        let q_rate = add(mul(eta_t1, eta_ls_rate), neg(eta_t_rate));
        let h_part = add(h_exit_rate, neg(mul(h_exit, eta_ls_rate)));
        let g = add(h_part, mul(add(q1_slope, q1_slope_moved), q_rate));

        let mut nll = zero();
        if (u0_1 != 0.0 || u0_2 != 0.0 || u0_3 != 0.0 || u0_4 != 0.0) {
            nll = compose(taylor, u0, 0.0, u0_1, u0_2, u0_3, u0_4);
        }
        if (u1_1 != 0.0 || u1_2 != 0.0 || u1_3 != 0.0 || u1_4 != 0.0) {
            nll = add(nll, compose(taylor, u1, 0.0, u1_1, u1_2, u1_3, u1_4));
        }
        if (g_1 != 0.0 || g_2 != 0.0 || g_3 != 0.0 || g_4 != 0.0) {
            nll = add(nll, compose(taylor, g, 0.0, g_1, g_2, g_3, g_4));
        }
        if (log_scale != 0.0) {
            nll = add(nll, scale(eta_ls1, log_scale));
        }
        return nll;
    }
}

/// The derivatives of a bent index in the plain one at one row, from the first on.
#[derive(Clone, Copy)]
pub(super) struct Bend {
    pub(super) exit: [f64; EXIT_ORDERS],
    pub(super) entry: [f64; ENTRY_ORDERS],
}

impl Bend {
    /// An index without a wiggle.
    pub(super) const NONE: Self =
        Self { exit: [1.0, 0.0, 0.0, 0.0, 0.0], entry: [1.0, 0.0, 0.0, 0.0] };
}

/// One row of a family with a wiggle; no likelihood at weight zero.
#[derive(Clone, Copy)]
pub(crate) struct SurvivalLsWiggleRow {
    /// The nine primaries, the time transform bent and its rate plain, and the row's parts.
    pub(super) likelihood: Option<([f64; SLS_ROW_K], SurvivalExactRowKernel)>,
    pub(super) time: Bend,
    pub(super) link: Bend,
    pub(super) tied: Tied,
}

/// Call a lowering of [`sls_wiggle_program`] with a row's primaries, its bends, its parts and
/// the directions it is contracted with.
macro_rules! at_wiggle_row {
    ($lowering:ident, $row:expr, $primary:expr, $kernel:expr $(, $direction:expr)*) => {{
        let [h0, h1, h_rate, t1, t0, t_rate, ls1, ls0, ls_rate] = *$primary;
        let Bend { exit: [b1, b2, b3, b4, b5], entry: [a1, a2, a3, a4] } = $row.time;
        let Bend { exit: [d1, d2, d3, d4, d5], entry: [c1, c2, c3, c4] } = $row.link;
        let SurvivalExactRowKernel { u0, u1, g, log_scale, .. } = $kernel;
        $lowering(
            0.0, 0.0, h_rate,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            t1, t0, t_rate, ls1, ls0, ls_rate,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            h0, h1, (-ls0).exp(), (-ls1).exp(),
            a1, a2, a3, a4, b1, b2, b3, b4, b5,
            c1, c2, c3, c4, d1, d2, d3, d4, d5,
            u0[1], u0[2], u0[3], u0[4], u1[1], u1[2], u1[3], u1[4], g[1], g[2], g[3], g[4],
            *log_scale,
            $($direction,)*
        )
    }};
}

const NO_CURVATURE: [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K] = [[0.0; SLS_WIGGLE_K]; SLS_WIGGLE_K];

impl ChannelRow<SLS_WIGGLE_K> for SurvivalLsWiggleRow {
    /// A bend's slope reads the exit coefficients one order later than the bend itself.
    const TAYLOR_ORDER: [i32; SLS_WIGGLE_K] = [
        -1, -1, 0, // the time transform
        0, 0, 1, 2, 3, 0, 1, 2, 3, // its wiggle
        -1, -1, 0, // the location
        -1, -1, 0, // log σ
        0, 0, 1, 2, 3, 0, 1, 2, 3, // the link's wiggle
    ];

    fn gradient_hessian(&self) -> ([f64; SLS_WIGGLE_K], [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K]) {
        let Some((primary, kernel)) = &self.likelihood else {
            return ([0.0; SLS_WIGGLE_K], NO_CURVATURE);
        };
        let at = |kernel: &SurvivalExactRowKernel| {
            let (_, gradient, hessian, []) =
                at_wiggle_row!(sls_wiggle_program_order2, self, primary, kernel);
            (self.tied.gather(gradient), self.tied.gather_both(hessian))
        };
        far_tail::added(kernel, self.tied, || End::both(primary, &self.link), at)
    }

    fn third(&self, z: &[f64; SLS_WIGGLE_K]) -> [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K] {
        let Some((primary, kernel)) = &self.likelihood else { return NO_CURVATURE };
        let z = self.tied.spread(z);
        self.tied.gather_both(at_wiggle_row!(
            sls_wiggle_program_third_contracted, self, primary, kernel, &z
        ))
    }

    fn fourth(
        &self,
        z: &[f64; SLS_WIGGLE_K],
        w: &[f64; SLS_WIGGLE_K],
    ) -> [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K] {
        let Some((primary, kernel)) = &self.likelihood else { return NO_CURVATURE };
        let [z, w] = [z, w].map(|direction| self.tied.spread(direction));
        self.tied.gather_both(at_wiggle_row!(
            sls_wiggle_program_fourth_contracted, self, primary, kernel, &z, &w
        ))
    }
}

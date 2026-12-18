//! The survival location-scale row with a link wiggle, written once in Taylor
//! channels; its gradient, Hessian and contracted third and fourth derivatives are
//! generated from the expression (#932).

use super::channel_rows::Tied;
use super::*;
use crate::gamlss::channel_rows::ChannelRow;
use gam_row_macros::row_program;

/// Taylor coefficients of the link wiggle that a row reads: `0..=4` at the exit
/// index, whose rate factor `1 + B′(q)·β_w` asks for one more, `0..=3` at entry.
pub(super) const EXIT_ORDERS: usize = 5;
pub(super) const ENTRY_ORDERS: usize = 4;
/// The nine primaries of [`sls_row_nll`] and those Taylor coefficients.
pub(crate) const SLS_WIGGLE_K: usize = SLS_ROW_K + EXIT_ORDERS + ENTRY_ORDERS;

// A link wiggle `β_w` bends the index `q = −η_t·e^{−η_ls}` into `q + Σ_j β_j B_j(q)`
// at entry and at exit, and multiplies the exit index's rate by the slope
// `m = 1 + Σ_j β_j B_j′(q)`:
//
//   u0 = h0·e^{−η_ls0} + bent(q0),    u1 = h1·e^{−η_ls1} + bent(q1),
//   g  = ḣ − h1·η̇_ls + m(q1)·(η_t1·η̇_ls − η̇_t).
//
// At one row a change of `β_w` adds to the bend a function of `q` of which only the
// Taylor coefficients at the row's own index matter: `exit_d` and `entry_d` are the
// `d`th ones. They are zero at the row, and a direction `v` in `β_w` moves them by
// `B^{(d)}(q)·v`. `slope` and `bend_d` are the derivatives of the bent index in `q`,
// `u0_k`, `u1_k` and `g_k` those of the row's parts ([`SurvivalExactRowKernel`]).
row_program! {
    fn sls_wiggle_program(
        h0,
        h1,
        h_rate,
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
        inv_sigma0,
        inv_sigma1,
        slope0,
        bend0_2,
        bend0_3,
        bend0_4,
        slope1,
        bend1_2,
        bend1_3,
        bend1_4,
        bend1_5,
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
        let log_inv_sigma0 = neg(eta_ls0);
        let inv0 = compose(
            taylor, log_inv_sigma0, inv_sigma0, inv_sigma0, inv_sigma0, inv_sigma0, inv_sigma0
        );
        let q0 = neg(mul(eta_t0, inv0));
        let e0 = compose(taylor, entry_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let e1 = compose(taylor, entry_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let e2 = compose(taylor, entry_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let e3 = compose(taylor, entry_3, 0.0, 1.0, 0.0, 0.0, 0.0);
        let linear0 = compose(taylor, q0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let quadratic0 = compose(taylor, q0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let cubic0 = compose(taylor, q0, 0.0, 0.0, 0.0, 1.0, 0.0);
        let bent0 = compose(taylor, q0, 0.0, slope0, bend0_2, bend0_3, bend0_4);
        let moved0 = add(add(e0, mul(e1, linear0)), add(mul(e2, quadratic0), mul(e3, cubic0)));
        let u0 = add(mul(h0, inv0), add(bent0, moved0));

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
        let linear1 = compose(taylor, q1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let quadratic1 = compose(taylor, q1, 0.0, 0.0, 1.0, 0.0, 0.0);
        let cubic1 = compose(taylor, q1, 0.0, 0.0, 0.0, 1.0, 0.0);
        let bent1 = compose(taylor, q1, 0.0, slope1, bend1_2, bend1_3, bend1_4);
        let moved1 = add(add(x0, mul(x1, linear1)), add(mul(x2, quadratic1), mul(x3, cubic1)));
        let u1 = add(mul(h1, inv1), add(bent1, moved1));

        // The slope of the same bend, whose Taylor coefficients come one order later.
        let slope = compose(taylor, q1, slope1, bend1_2, bend1_3, bend1_4, bend1_5);
        let moved_slope =
            add(add(x1, mul(x2, linear1)), add(mul(x3, quadratic1), mul(x4, cubic1)));
        let q_rate = add(mul(eta_t1, eta_ls_rate), neg(eta_t_rate));
        let h_part = add(h_rate, neg(mul(h1, eta_ls_rate)));
        let g = add(h_part, mul(add(slope, moved_slope), q_rate));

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

/// One row of a family with a link wiggle; no likelihood at weight zero.
#[derive(Clone, Copy)]
pub(crate) struct SurvivalLsWiggleRow {
    pub(super) likelihood: Option<([f64; SLS_ROW_K], SurvivalExactRowKernel)>,
    /// Derivatives of the bent index in the plain one, from the first on.
    pub(super) entry_bend: [f64; 4],
    pub(super) exit_bend: [f64; 5],
    pub(super) tied: Tied,
}

/// Call a lowering of [`sls_wiggle_program`] at a row and the directions it is
/// contracted with; `None` where the row has no likelihood.
macro_rules! at_wiggle_row {
    ($lowering:ident, $row:expr $(, $direction:expr)*) => {{
        let row = $row;
        row.likelihood.as_ref().map(|(primary, kernel)| {
            let [h0, h1, h_rate, t1, t0, t_rate, ls1, ls0, ls_rate] = *primary;
            let [slope0, a2, a3, a4] = row.entry_bend;
            let [slope1, b2, b3, b4, b5] = row.exit_bend;
            let SurvivalExactRowKernel { u0, u1, g, log_scale, .. } = kernel;
            $lowering(
                h0, h1, h_rate, t1, t0, t_rate, ls1, ls0, ls_rate,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                (-ls0).exp(), (-ls1).exp(),
                slope0, a2, a3, a4, slope1, b2, b3, b4, b5,
                u0[1], u0[2], u0[3], u0[4], u1[1], u1[2], u1[3], u1[4], g[1], g[2], g[3], g[4],
                *log_scale,
                $($direction,)*
            )
        })
    }};
}

const NO_CURVATURE: [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K] = [[0.0; SLS_WIGGLE_K]; SLS_WIGGLE_K];

impl ChannelRow<SLS_WIGGLE_K> for SurvivalLsWiggleRow {
    /// The slope of the bend reads the exit coefficients one order later than the
    /// bend itself.
    const TAYLOR_ORDER: [i32; SLS_WIGGLE_K] =
        [0, 0, 0, -1, -1, 0, -1, -1, 0, 0, 0, 1, 2, 3, 0, 1, 2, 3];

    fn gradient_hessian(&self) -> ([f64; SLS_WIGGLE_K], [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K]) {
        let Some((_, gradient, hessian, _)) = at_wiggle_row!(sls_wiggle_program_order2, self)
        else {
            return ([0.0; SLS_WIGGLE_K], NO_CURVATURE);
        };
        (self.tied.gather(gradient), self.tied.gather_both(hessian))
    }

    fn third(&self, z: &[f64; SLS_WIGGLE_K]) -> [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K] {
        let z = self.tied.spread(z);
        at_wiggle_row!(sls_wiggle_program_third_contracted, self, &z)
            .map_or(NO_CURVATURE, |third| self.tied.gather_both(third))
    }

    fn fourth(
        &self,
        z: &[f64; SLS_WIGGLE_K],
        w: &[f64; SLS_WIGGLE_K],
    ) -> [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K] {
        let [z, w] = [z, w].map(|direction| self.tied.spread(direction));
        at_wiggle_row!(sls_wiggle_program_fourth_contracted, self, &z, &w)
            .map_or(NO_CURVATURE, |fourth| self.tied.gather_both(fourth))
    }
}

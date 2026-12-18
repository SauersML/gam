use super::*;

use super::channel_rows::Tied;
use super::wiggle_row::{Bend, EXIT_ORDERS, LINK_WIGGLE, LOCATION, TIME_WIGGLE};
use crate::gamlss::channel_rows::ChannelRow;
use gam_row_macros::row_program;
use gam_solve::inference::alo::AloRowGeometry;

/// Render a shared barrier-step refusal into the location-scale error
/// vocabulary, preserving the distinction the shared rule draws: a width
/// disagreement is a dimension fault, everything else is a statement about the
/// constraint geometry at the current iterate.
fn map_barrier_step_error(
    block: &str,
    error: gam_problem::ContractFeasibleStepError,
) -> String {
    let reason = format!("survival location-scale {block} step: {error}");
    match error {
        gam_problem::ContractFeasibleStepError::Dimension { .. } => {
            SurvivalLocationScaleError::DimensionMismatch { reason }.into()
        }
        _ => SurvivalLocationScaleError::ConstraintViolation { reason }.into(),
    }
}

/// Build the row predictor state with possibly distinct entry/exit
/// evaluations of threshold and sigma.
///
/// `h0` and `h1` are the time transform's scaled shares of the residuals
/// (`hs_*` in [`SurvivalDynamicGeometry`]). `d_raw` and `qdot1` are the time
/// transform's and the location channel's shares of the unscaled event
/// Jacobian `ĝ` (`time_rate_exit` and `qdot_exit`), and `log_rate_scale` is
/// `−eta_ls` at exit. `entry_active` is false for a row entering at the origin,
/// which carries no `S(entry)` factor. For time-invariant blocks, the caller
/// passes the same value for both entry and exit.
#[inline]
pub(crate) fn survival_predictor_state(
    h0: f64,
    h1: f64,
    d_raw: f64,
    q0: f64,
    q1: f64,
    qdot1: f64,
    log_rate_scale: f64,
    entry_active: bool,
) -> SurvivalPredictorState {
    let g_diff = compensated_difference(d_raw, -qdot1);
    SurvivalPredictorState {
        h0,
        h1,
        g: g_diff.value,
        q0,
        q1,
        g_roundoff_slack: g_diff.roundoff_slack,
        g_operand_scale: g_diff.operand_scale,
        log_rate_scale,
        entry_active,
    }
}

/// Number of linear-predictor primary channels of a survival
/// location-scale row without a wiggle.
///
/// The row likelihood `ell = w[d(log f(u1)+log g) + (1-d)log S(u1) - log S(u0)]`
/// depends on three indices: the standardized residuals
/// `u = (h − eta_t)·exp(-eta_ls)` at entry and exit, and their time derivative
/// `du1/dt = exp(-eta_ls)·g` at exit, with `g = ḣ − eta_t' − (h − eta_t)·eta_ls'`
/// the event Jacobian with the scale factored out. The scale divides the whole
/// residual, time transform included, so `log(du1/dt) = log g − eta_ls` carries
/// the `−eta_ls` Jacobian that identifies σ(x) (#2695). That term is linear in a
/// primary, so the index `g` itself never sees the scale and its log stack stays
/// representable however extreme `exp(-eta_ls)` is. The model's linear predictors are the
/// primaries, so that the row's Jacobian in the coefficients is fixed, and the nonlinear
/// scale map belongs to the row. The nine channels are:
///
/// | idx | predictor       | design                              | feeds |
/// |-----|-----------------|-------------------------------------|-------|
/// | 0   | h0  (time entry)| `x_time_entry`                      | u0    |
/// | 1   | h1  (time exit) | `x_time_exit`                       | u1, g |
/// | 2   | d_raw (time dot)| `x_time_deriv`                      | g     |
/// | 3   | eta_t_exit      | `x_threshold`                       | u1, g |
/// | 4   | eta_t_entry     | `x_threshold_entry` (or threshold)  | u0    |
/// | 5   | eta_t_deriv     | `x_threshold_deriv` (or none)       | g     |
/// | 6   | eta_ls_exit     | `x_log_sigma`                       | u1, log-scale term |
/// | 7   | eta_ls_entry    | `x_log_sigma_entry` (or log_sigma)  | u0    |
/// | 8   | eta_ls_deriv    | `x_log_sigma_deriv` (or none)       | g     |
///
/// Where a block doesn't vary with time, its entry channel is tied to its exit channel
/// ([`Tied`]).
pub(crate) const SLS_ROW_K: usize = 9;

#[inline(always)]
fn sls_program_exp_stack(value: f64) -> [f64; 5] {
    let exp = value.exp();
    [exp; 5]
}

#[inline(always)]
fn sls_program_exp_stack_fifth(value: f64) -> [f64; 6] {
    let exp = value.exp();
    [exp; 6]
}

// The survival location-scale row's negative log-likelihood, written once. Its value, its
// gradient and Hessian and its contracted third, fourth and fifth derivatives are all
// emitted from this expression.
//
// The nine primary channels are `(h_entry, h_exit, hdot_exit, eta_t_exit,
// eta_t_entry, eta_t_deriv, eta_ls_exit, eta_ls_entry, eta_ls_deriv)` — see
// [`SurvivalDynamicGeometry::primaries`]. From them the survival index
// quantities are
//   `u0 = (h_entry − eta_t_entry)·e^{−eta_ls_entry}`  (entry / left-truncation),
//   `u1 = (h_exit  − eta_t_exit) ·e^{−eta_ls_exit}`   (exit),
//   `g  = hdot_exit − eta_t_deriv − (h_exit − eta_t_exit)·eta_ls_deriv`,
// where the event log-density's Jacobian `du1/dt` is `e^{−eta_ls_exit}·g`. The row's part
// in each index ([`SurvivalExactRowKernel`]) is composed with it.
row_program! {
    fn sls_row_program(
        h0,
        h1,
        hdot,
        eta_t_exit,
        eta_t_entry,
        eta_t_deriv,
        eta_ls_exit,
        eta_ls_entry,
        eta_ls_deriv;
        u0_value,
        u0_first,
        u0_second,
        u0_third,
        u0_fourth,
        u0_fifth,
        u1_value,
        u1_first,
        u1_second,
        u1_third,
        u1_fourth,
        u1_fifth,
        g_value,
        g_first,
        g_second,
        g_third,
        g_fourth,
        g_fifth,
        g_log_scale
    )
    emit [order2, third, fourth, fifth_contracted];
    leaves {
        exponential => sls_program_exp_stack => sls_program_exp_stack_fifth,
        // Each residual-distribution stack (`logS`, `logφ`, `log g`) is
        // supplied: the kernel builder evaluated it at the point the program
        // recomputes from the same parameters (`u0 = (h0 − η_t)·e^{−η_ls}`,
        // likewise `u1`, `g`), and an inactive slot never reaches the compose. The sixth
        // entry is read only by the fifth-order surface; every lower order
        // is called with it zero (#2677).
        outer => supplied,
    }
    witnesses [];
    {
        let neg_eta_ls_entry = neg(eta_ls_entry);
        let inv_sigma_entry = compose(exponential, neg_eta_ls_entry);
        let u0 = mul(add(h0, neg(eta_t_entry)), inv_sigma_entry);

        let neg_eta_ls_exit = neg(eta_ls_exit);
        let inv_sigma_exit = compose(exponential, neg_eta_ls_exit);
        let residual_exit = add(h1, neg(eta_t_exit));
        let u1 = mul(residual_exit, inv_sigma_exit);
        // `du1/dt = e^{−η_ls}·g`: the log stack is taken at `g`, and the scale's
        // `−η_ls` enters the event log-density as the linear `g_log_scale` term.
        let g = add(add(hdot, neg(eta_t_deriv)), neg(mul(residual_exit, eta_ls_deriv)));

        // A part that the row doesn't have is skipped and not composed: in the far tail an
        // index has derivatives that overflow, and `0·∞` would make a NaN of a term that
        // isn't there (#2342).
        let mut nll = zero();
        if (u0_value != 0.0 || u0_first != 0.0 || u0_second != 0.0 || u0_third != 0.0 || u0_fourth != 0.0 || u0_fifth != 0.0) {
            nll = compose(
                outer,
                u0,
                u0_value,
                u0_first,
                u0_second,
                u0_third,
                u0_fourth,
                u0_fifth
            );
        }
        if (u1_value != 0.0 || u1_first != 0.0 || u1_second != 0.0 || u1_third != 0.0 || u1_fourth != 0.0 || u1_fifth != 0.0) {
            nll = add(
                nll,
                compose(
                    outer,
                    u1,
                    u1_value,
                    u1_first,
                    u1_second,
                    u1_third,
                    u1_fourth,
                    u1_fifth
                )
            );
        }
        if (g_value != 0.0 || g_first != 0.0 || g_second != 0.0 || g_third != 0.0 || g_fourth != 0.0 || g_fifth != 0.0) {
            nll = add(
                nll,
                compose(
                    outer,
                    g,
                    g_value,
                    g_first,
                    g_second,
                    g_third,
                    g_fourth,
                    g_fifth
                )
            );
        }
        if (g_log_scale != 0.0) {
            nll = add(nll, scale(eta_ls_exit, g_log_scale));
        }
        return nll;
    }
}

/// Call a lowering of [`sls_row_program`] with a row's primaries, its parts through the
/// derivative that the lowering reads, and the directions it is contracted with. The parts'
/// higher entries go in as literal zeros, which the compiler folds out of the program's
/// tests for an absent part.
macro_rules! on_row {
    ($lowering:ident through 2, $($rest:tt)*) => {
        on_row!(@ $lowering, [0 1 2], [0.0 0.0 0.0], $($rest)*)
    };
    ($lowering:ident through 4, $($rest:tt)*) => {
        on_row!(@ $lowering, [0 1 2 3 4], [0.0], $($rest)*)
    };
    ($lowering:ident through 5, $($rest:tt)*) => {
        on_row!(@ $lowering, [0 1 2 3 4 5], [], $($rest)*)
    };
    (@ $lowering:ident, [$($order:tt)*], [$($unread:tt)*], $primary:expr, $kernel:expr
        $(, $direction:expr)*) => {{
        let [h0, h1, hdot, eta_t1, eta_t0, eta_td, eta_ls1, eta_ls0, eta_lsd] = $primary;
        let SurvivalExactRowKernel { u0, u1, g, log_scale, .. } = $kernel;
        $lowering(
            h0, h1, hdot, eta_t1, eta_t0, eta_td, eta_ls1, eta_ls0, eta_lsd,
            $(u0[$order],)* $($unread,)*
            $(u1[$order],)* $($unread,)*
            $(g[$order],)* $($unread,)*
            *log_scale,
            $($direction,)*
        )
    }};
}

#[inline(always)]
pub(crate) fn sls_row_vgh_generated(
    primary: &[f64; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
) -> (f64, [f64; SLS_ROW_K], [[f64; SLS_ROW_K]; SLS_ROW_K]) {
    let (value, gradient, hessian, []) =
        on_row!(sls_row_program_order2 through 2, *primary, kernel);
    (value, gradient, hessian)
}

/// `Σ_c ℓ_{abc} d_c`.
#[inline(always)]
pub(crate) fn sls_row_third_generated(
    primary: &[f64; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
    direction: &[f64; SLS_ROW_K],
) -> [[f64; SLS_ROW_K]; SLS_ROW_K] {
    on_row!(sls_row_program_third_contracted through 4, *primary, kernel, direction)
}

/// `Σ_{cd} ℓ_{abcd} u_c v_d`.
#[inline(always)]
pub(crate) fn sls_row_fourth_generated(
    primary: &[f64; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
    direction_u: &[f64; SLS_ROW_K],
    direction_v: &[f64; SLS_ROW_K],
) -> [[f64; SLS_ROW_K]; SLS_ROW_K] {
    on_row!(
        sls_row_program_fourth_contracted through 4,
        *primary, kernel, direction_u, direction_v
    )
}

/// `Σ_{cde} ℓ_{abcde} u_c v_d w_e` (#2677).
#[inline(always)]
pub(crate) fn sls_row_fifth_generated(
    primary: &[f64; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
    direction_u: &[f64; SLS_ROW_K],
    direction_v: &[f64; SLS_ROW_K],
    direction_w: &[f64; SLS_ROW_K],
) -> [[f64; SLS_ROW_K]; SLS_ROW_K] {
    on_row!(
        sls_row_program_fifth_contracted through 5,
        *primary, kernel, direction_u, direction_v, direction_w
    )
}

/// One saved monotone wiggle of a survival location-scale ALO row: its coefficients, and its
/// basis with three derivatives at the unwarped entry and exit index of that row.
///
/// The time wiggle bends the time transform, `h = h_base + B(h_base)·β` and
/// `ḣ = (1 + B′(h_base)·β)·ḣ_base`, the link wiggle the standardized residual. Both bend inside
/// the row program: the Jacobian after the bend alone omits the curvature that the bend has
/// itself. The factor `1 + B′·β` makes a Hessian read the third derivative at exit.
pub struct SurvivalLocationScaleAloWiggleInput<'a> {
    pub beta: &'a [f64],
    pub entry: [&'a [f64]; 4],
    pub exit: [&'a [f64]; 4],
}

impl SurvivalLocationScaleAloWiggleInput<'_> {
    /// Refuses a wiggle without coefficients, or with a basis row of another length.
    fn validate(&self, wiggle: &str) -> Result<(), String> {
        let dimension = self.beta.len();
        if dimension == 0 {
            return Err(format!("a survival location-scale ALO {wiggle} has no coefficients"));
        }
        for (end, basis) in [("entry", &self.entry), ("exit", &self.exit)] {
            for (order, basis) in basis.iter().enumerate() {
                if basis.len() != dimension {
                    return Err(format!(
                        "survival location-scale ALO {wiggle}: derivative {order} of the {end} \
                         basis has {} entries, the wiggle {dimension} coefficients",
                        basis.len()
                    ));
                }
            }
        }
        Ok(())
    }

    /// `B·β` and its first three derivatives, at entry and at exit.
    fn moves(&self) -> [[f64; 4]; 2] {
        [&self.entry, &self.exit].map(|basis| {
            basis.map(|basis| self.beta.iter().zip(basis).map(|(beta, value)| beta * value).sum())
        })
    }
}

/// Exact affine local coordinates consumed by the fitted survival
/// location-scale row likelihood.
///
/// The output coordinate order is
///
/// `[h_entry, h_exit, hdot_exit, eta_t_exit, eta_t_entry, eta_t_dot_exit,
///   eta_log_sigma_exit, eta_log_sigma_entry, eta_log_sigma_dot_exit,
///   time_wiggle_beta..., link_wiggle_beta...]`.
///
/// These are deliberately the affine predictor channels, not the post-warp
/// indices `(u_entry, u_exit, g)`: the latter have a nonlinear parameter map
/// whose second derivative contributes to observed curvature.
pub struct SurvivalLocationScaleAloRowInput<'a> {
    pub inverse_link: &'a InverseLink,
    pub prior_weight: f64,
    pub event: f64,
    pub derivative_guard: f64,
    pub h_entry: f64,
    pub h_exit: f64,
    pub hdot_exit: f64,
    pub eta_threshold_exit: f64,
    pub eta_threshold_entry: f64,
    pub eta_threshold_derivative_exit: f64,
    pub eta_log_sigma_exit: f64,
    pub eta_log_sigma_entry: f64,
    pub eta_log_sigma_derivative_exit: f64,
    /// Whether the row entered after the origin, so its likelihood conditions on
    /// surviving to its entry (`SurvivalLocationScaleFamily::entry_active`).
    pub entry_active: bool,
    pub time_wiggle: Option<SurvivalLocationScaleAloWiggleInput<'a>>,
    pub link_wiggle: Option<SurvivalLocationScaleAloWiggleInput<'a>>,
}

/// Replay one saved survival location-scale row through the exact fitting
/// program and return its NLL score and observed Hessian.
///
/// No coefficient-space numerical differentiation, Fisher substitution, or
/// simplified post-warp map is used. A zero-weight row returns exact zero
/// channels before evaluating predictors, matching the fitter's dropped-row
/// semantics.
pub fn survival_location_scale_alo_row_geometry(
    input: SurvivalLocationScaleAloRowInput<'_>,
) -> Result<AloRowGeometry, String> {
    if !input.prior_weight.is_finite() || input.prior_weight < 0.0 {
        return Err(format!(
            "survival location-scale ALO prior weight must be finite and non-negative, got {}",
            input.prior_weight
        ));
    }
    let wiggles = [
        ("time wiggle", TIME_WIGGLE, input.time_wiggle.as_ref()),
        ("link wiggle", LINK_WIGGLE, input.link_wiggle.as_ref()),
    ];
    let plain = [
        input.h_entry,
        input.h_exit,
        input.hdot_exit,
        input.eta_threshold_exit,
        input.eta_threshold_entry,
        input.eta_threshold_derivative_exit,
        input.eta_log_sigma_exit,
        input.eta_log_sigma_entry,
        input.eta_log_sigma_derivative_exit,
    ];
    let mut coordinate_values = plain.to_vec();
    for (name, _, wiggle) in &wiggles {
        if let Some(wiggle) = wiggle {
            wiggle.validate(name)?;
            coordinate_values.extend_from_slice(wiggle.beta);
        }
    }
    let coordinate_values = Array1::from_vec(coordinate_values);
    let dimension = coordinate_values.len();
    if input.prior_weight == 0.0 {
        return Ok(AloRowGeometry {
            nll_score: Array1::zeros(dimension),
            observed_hessian: Array2::zeros((dimension, dimension)),
            coordinate_values,
        });
    }
    if !input.event.is_finite() || !(0.0..=1.0).contains(&input.event) {
        return Err(format!(
            "survival location-scale ALO event target must lie in [0,1], got {}",
            input.event
        ));
    }

    let [time, link] = wiggles
        .map(|(_, _, wiggle)| wiggle.map_or([[0.0; 4]; 2], |wiggle| wiggle.moves()));
    let mut primary = plain;
    primary[0] += time[0][0];
    primary[1] += time[1][0];
    let [h_entry, h_exit, ..] = primary;
    let hdot_exit = (1.0 + time[1][1]) * input.hdot_exit;
    let inv_sigma_entry = exp_sigma_inverse_from_eta_scalar(input.eta_log_sigma_entry);
    let inv_sigma_exit = exp_sigma_inverse_from_eta_scalar(input.eta_log_sigma_exit);
    let qdot_base_exit = input.eta_threshold_exit * input.eta_log_sigma_derivative_exit
        - input.eta_threshold_derivative_exit;
    // The scale divides the time transform too (#2695): `u = h·e^{−η_ls} + q`
    // and `du1/dt = e^{−η_ls}·g` with `g = (hdot − h·η_ls') + qdot`.
    let state = survival_predictor_state(
        h_entry * inv_sigma_entry,
        h_exit * inv_sigma_exit,
        hdot_exit - h_exit * input.eta_log_sigma_derivative_exit,
        -input.eta_threshold_entry * inv_sigma_entry + link[0][0],
        -input.eta_threshold_exit * inv_sigma_exit + link[1][0],
        (1.0 + link[1][1]) * qdot_base_exit,
        -input.eta_log_sigma_exit,
        input.entry_active,
    );
    let kernel = SurvivalLocationScaleFamily::exact_row_kernel_from_parts(
        input.inverse_link,
        input.derivative_guard,
        input.prior_weight,
        input.event,
        0,
        state,
    )?
    .expect("positive-weight ALO row produces an exact kernel");

    // A Hessian reads a bend up to its third derivative.
    let bend = |[entry, exit]: [[f64; 4]; 2]| Bend {
        exit: [1.0 + exit[1], exit[2], exit[3], 0.0, 0.0],
        entry: [1.0 + entry[1], entry[2], entry[3], 0.0],
    };
    let row = SurvivalLsWiggleRow {
        likelihood: Some((primary, kernel)),
        time: bend(time),
        link: bend(link),
        tied: Tied::NONE,
    };
    let (gradient, hessian) = ChannelRow::<SLS_WIGGLE_K>::gradient_hessian(&row);

    // The channels in the coordinates: a primary is one, and a wiggle's coefficient moves the
    // Taylor coefficients by the derivatives of its basis.
    let mut jacobian = Array2::<f64>::zeros((SLS_WIGGLE_K, dimension));
    for primary in 0..SLS_ROW_K {
        let wiggles_before = if primary < TIME_WIGGLE { 0 } else { LOCATION - TIME_WIGGLE };
        jacobian[[primary + wiggles_before, primary]] = 1.0;
    }
    let mut column = SLS_ROW_K;
    for (_, first, wiggle) in wiggles {
        let Some(wiggle) = wiggle else { continue };
        let columns = column..column + wiggle.beta.len();
        for (start, basis) in [(first, wiggle.exit), (first + EXIT_ORDERS, wiggle.entry)] {
            for (order, basis) in basis.into_iter().enumerate() {
                let mut channel = jacobian.slice_mut(s![start + order, columns.clone()]);
                channel.assign(&ArrayView1::from(basis));
            }
        }
        column = columns.end;
    }
    let score = jacobian.t().dot(&ndarray::arr1(&gradient));
    let hessian = symmetrize(&jacobian.t().dot(&ndarray::arr2(&hessian).dot(&jacobian)));
    if score.iter().any(|value| !value.is_finite())
        || hessian.iter().any(|value| !value.is_finite())
        || coordinate_values.iter().any(|value| !value.is_finite())
    {
        return Err(
            "survival location-scale ALO row geometry contains a non-finite channel".to_string(),
        );
    }
    Ok(AloRowGeometry {
        nll_score: score,
        observed_hessian: hessian,
        coordinate_values,
    })
}

impl SurvivalLocationScaleFamily {
    pub(crate) const BLOCK_TIME: usize = 0;
    pub(crate) const BLOCK_THRESHOLD: usize = 1;
    pub(crate) const BLOCK_LOG_SIGMA: usize = 2;
    pub(crate) const BLOCK_LINK_WIGGLE: usize = 3;
    pub(crate) const EVALUATE_PARALLEL_ROW_THRESHOLD: usize = 1024;

    /// Whether a wiggle bends the time transform or the location's index. The rows are then
    /// [`SurvivalLsWiggleRow`]s, else [`SurvivalLsRow`](super::channel_rows::SurvivalLsRow)s.
    pub(crate) fn has_wiggle(&self) -> bool {
        self.x_link_wiggle.is_some() || self.time_wiggle_ncols > 0
    }

    #[inline]
    pub(crate) fn time_wiggle_range(&self) -> std::ops::Range<usize> {
        let p_total = self.x_time_exit.ncols();
        let p_w = self.time_wiggle_ncols.min(p_total);
        p_total - p_w..p_total
    }

    pub(crate) fn max_feasible_time_step(
        &self,
        beta: &Array1<f64>,
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        let Some(constraints) = self.time_linear_constraints.as_ref() else {
            // No time constraints. With the rank-1 unit-log-t warp pin (#892) the
            // time block has ZERO free coefficients and its monotone warp is a
            // fixed positive offset (X' z_norm = 1/t > 0), so there is no
            // derivative-guard half-space to cap against — the step is uncapped.
            // (Every constrained time block, reduced or flexible, carries ≥1
            // column and a guard, so this `None` arises only for the pinned
            // empty block.)
            return Ok(None);
        };
        crate::marginal_slope_shared::feasible_step_fraction(constraints, beta, delta)
            .map(Some)
            .map_err(|error| map_barrier_step_error("time block", error))
    }

    /// Largest feasible fraction of `delta` inside the link-wiggle block's
    /// `beta >= 0` cone.
    ///
    /// The cone is the block's DECLARED
    /// [`block_linear_constraints`](gam_problem::custom_family::CustomFamily::block_linear_constraints)
    /// — the very system the blockwise QP enforces — built from the one
    /// constructor so the barrier hook and the QP cannot disagree about which
    /// points are feasible. Until gam#2719 this was a hand-rolled coordinate
    /// loop that re-derived the cone with its own rule: it rejected the iterate
    /// at an ABSOLUTE `CONSTRAINT_NONNEGATIVITY_REL_TOL` (despite the `REL` in
    /// the name), and gave the step no tolerance at all. On the linkwiggle
    /// witness fit the seed sits at `beta ≡ 0`, exactly on every face, so a
    /// Newton drift of `-3.3e-18` produced `alpha = 0` — 379 refusals across
    /// six seeds, 314 of them of steps whose endpoint violated nothing at the
    /// solver's declared `1e-8`.
    pub(crate) fn max_feasible_link_wiggle_step(
        &self,
        beta: &Array1<f64>,
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        let Some(constraints) = crate::wiggle::monotone_wiggle_nonnegative_system(beta.len())
        else {
            // A zero-width link-wiggle block declares no constraints either, so
            // there is no cone to step inside.
            return Ok(None);
        };
        crate::marginal_slope_shared::feasible_step_fraction(&constraints, beta, delta)
            .map(Some)
            .map_err(|error| map_barrier_step_error("linkwiggle block", error))
    }

    #[inline]
    pub(crate) fn expected_blocks(&self) -> usize {
        if self.x_link_wiggle.is_some() { 4 } else { 3 }
    }

    #[inline]
    pub(crate) fn joint_block_dims(&self) -> Vec<usize> {
        let mut dims = vec![
            self.x_time_entry.ncols(),
            self.x_threshold.ncols(),
            self.x_log_sigma.ncols(),
        ];
        if let Some(xw) = self.x_link_wiggle.as_ref() {
            dims.push(xw.ncols());
        }
        dims
    }

    pub(crate) fn validate_joint_specs(
        &self,
        specs: &[ParameterBlockSpec],
        context: &str,
    ) -> Result<(), String> {
        let dims = self.joint_block_dims();
        if specs.len() != dims.len() {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "{context} expects {} specs, got {}",
                    dims.len(),
                    specs.len()
                ),
            }
            .into());
        }
        for (block_idx, (spec, expected_width)) in specs.iter().zip(dims.iter()).enumerate() {
            let width = spec.design.ncols();
            if width != *expected_width {
                return Err(SurvivalLocationScaleError::DimensionMismatch {
                    reason: format!(
                        "{context} spec {block_idx} width mismatch: got {width}, expected {expected_width}"
                    ),
                }
                .into());
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn joint_block_offsets(&self) -> Vec<usize> {
        let dims = self.joint_block_dims();
        let mut offsets = Vec::with_capacity(dims.len() + 1);
        offsets.push(0);
        let mut acc = 0usize;
        for dim in dims {
            acc += dim;
            offsets.push(acc);
        }
        offsets
    }

    /// The predictors of the blocks. The time block stacks `[entry; exit; rate at exit]`, as
    /// its design in `prepare.rs` does. The location and log σ stack `[exit; entry; rate at
    /// exit]` where they vary with time, since the solver's spec names the exit design first,
    /// and are one copy of the rows where they don't.
    ///
    /// Reading the time block in the other blocks' order once exchanged its two ends: the
    /// likelihood stayed consistent with itself, but each index met the other end's design, so
    /// the gradient disagreed with it wherever the two designs differ (gam#1396).
    pub(crate) fn validate_joint_states<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<JointStates<'a>, String> {
        crate::block_layout::block_count::validate_block_count::<SurvivalLocationScaleError>(
            "SurvivalLocationScaleFamily",
            self.expected_blocks(),
            block_states.len(),
        )?;
        let n = self.n;
        let predictor = |name: &str, block: usize, copies: usize| {
            let eta = &block_states[block].eta;
            if eta.len() == copies * n {
                return Ok(eta);
            }
            Err(String::from(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "survival location-scale {name} eta length mismatch: got {}, expected {}",
                    eta.len(),
                    copies * n
                ),
            }))
        };
        let copy = |eta: &'a Array1<f64>, copy: usize| eta.slice(s![copy * n..(copy + 1) * n]);
        let ends = |name: &str, block: usize, varies: bool| {
            let eta = predictor(name, block, if varies { 3 } else { 1 })?;
            Ok::<_, String>(BlockPredictor {
                ends: [copy(eta, 0), copy(eta, usize::from(varies))],
                rate: varies.then(|| copy(eta, 2)),
            })
        };
        let time = predictor("time", Self::BLOCK_TIME, 3)?;
        if self.x_link_wiggle.is_some() {
            predictor("link wiggle", Self::BLOCK_LINK_WIGGLE, 1)?;
        }
        Ok(JointStates {
            time: [copy(time, 0), copy(time, 1), copy(time, 2)],
            location: ends("threshold", Self::BLOCK_THRESHOLD, self.x_threshold_entry.is_some())?,
            log_sigma: ends("log-sigma", Self::BLOCK_LOG_SIGMA, self.x_log_sigma_entry.is_some())?,
        })
    }

    /// How many shape parameters the inverse link has, when `axis` can be a hyper axis of
    /// the joint fit; `None` when it has none.
    fn link_shape_axes(&self, axis: usize) -> Result<Option<usize>, String> {
        let axes = self.link_param_axis_count()?;
        if axes == 0 {
            return Ok(None);
        }
        if axis >= axes {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "inverse-link shape axis {axis} is out of range for a link with {axes} free \
                     parameters"
                ),
            }
            .into());
        }
        if self.x_link_wiggle.is_some() {
            return Err(SurvivalLocationScaleError::InvalidConfiguration {
                reason: "inverse-link shape hyper axes are not available with a link wiggle block"
                    .to_string(),
            }
            .into());
        }
        Ok(Some(axes))
    }

    /// Every row's partial along inverse-link shape axis `axis` of `axes`.
    fn link_shape_partials(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        axis: usize,
        axes: usize,
    ) -> Result<Vec<Option<SurvivalExactRowKernel>>, String> {
        self.each_row(|row| Ok(Some(self.link_shape_partial_rows(dynamic, row, axes)?[axis])))
    }

    /// First-order terms of inverse-link shape axis `axis` as a family-owned
    /// hyper axis (#2904): `objective_psi = ∂(−ℓ)/∂θ`, `score_psi = ∂θ ∇_β(−ℓ)`
    /// and `hessian_psi = ∂θ ∇²_β(−ℓ)`, at fixed β: the score and the Hessian of the row's
    /// partial ([`Self::link_shape_partial_rows`]). `None` when the link has no free
    /// parameters.
    pub(crate) fn link_param_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        axis: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        let Some(axes) = self.link_shape_axes(axis)? else {
            return Ok(None);
        };
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let partials = self.link_shape_partials(&dynamic, axis, axes)?;
        let objective_psi: f64 =
            partials.iter().flatten().map(|partial| partial.u0[0] + partial.u1[0]).sum();
        let moved = self.derivatives_of(&dynamic, partials)?;
        Ok(Some(ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi: moved.gradient()?,
            hessian_psi: moved.hessian()?,
            hessian_psi_operator: None,
        }))
    }

    /// Mixed coefficient drift `D_β H_θ[u]` of the observed information along
    /// inverse-link shape axis `axis` (#2904): the β-directional
    /// derivative of `link_param_joint_psi_terms`' `hessian_psi`, which the
    /// explicit-ψ Jeffreys score correction and curvature drift read along every
    /// coefficient axis. `None` when the link has no free parameters.
    pub(crate) fn link_param_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        axis: usize,
        d: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some(axes) = self.link_shape_axes(axis)? else {
            return Ok(None);
        };
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let partials = self.link_shape_partials(&dynamic, axis, axes)?;
        self.derivatives_of(&dynamic, partials)?.hessian_along(d).map(Some)
    }

    /// The predictor state of `row` in `dynamic`: the one construction every
    /// likelihood consumer shares, so the scaled time channels and the log
    /// rate scale cannot be paired with the wrong row or left out.
    #[inline]
    pub(crate) fn row_predictor_state_at(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        row: usize,
    ) -> SurvivalPredictorState {
        survival_predictor_state(
            dynamic.hs_entry[row],
            dynamic.hs_exit[row],
            dynamic.time_rate_exit[row],
            dynamic.q_entry[row],
            dynamic.q_exit[row],
            dynamic.qdot_exit[row],
            -dynamic.eta_ls_exit[row],
            self.entry_active[row],
        )
    }
}

/// The predictors of all blocks at every row.
pub(crate) struct JointStates<'a> {
    /// The time transform at entry and at exit, and its rate at exit.
    pub(crate) time: [ArrayView1<'a, f64>; 3],
    pub(crate) location: BlockPredictor<'a>,
    pub(crate) log_sigma: BlockPredictor<'a>,
}

/// The predictor of a block at exit and at entry, one for both where it doesn't vary with
/// time, and otherwise its rate at exit.
pub(crate) struct BlockPredictor<'a> {
    pub(crate) ends: [ArrayView1<'a, f64>; 2],
    pub(crate) rate: Option<ArrayView1<'a, f64>>,
}

#[cfg(test)]
mod fifth_order_lowering_tests {
    use super::*;

    // `log S(u) = −e^{A u}`, `log φ(u) = −e^{B u} − C u²`, `log g`: every stack
    // is closed-form at any index, so a kernel rebuilt at a moved primary point
    // is exact and a difference of the fourth order isolates the fifth.
    const A: f64 = 0.7;
    const B: f64 = 0.4;
    const C: f64 = 0.15;
    const W: f64 = 1.27;

    fn kernel_at(point: &[f64; SLS_ROW_K], d: f64) -> SurvivalExactRowKernel {
        let [h0, h1, hdot, eta_t_exit, eta_t_entry, eta_t_deriv, eta_ls_exit, eta_ls_entry, eta_ls_deriv] =
            *point;
        let u0 = (h0 - eta_t_entry) * (-eta_ls_entry).exp();
        let u1 = (h1 - eta_t_exit) * (-eta_ls_exit).exp();
        let g = hdot - eta_t_deriv - (h1 - eta_t_exit) * eta_ls_deriv;
        let exponential = |rate: f64, u: f64| -> [f64; 6] {
            std::array::from_fn(|order| rate.powi(order as i32) * (rate * u).exp())
        };
        let (entry, exit, density) = (exponential(A, u0), exponential(A, u1), exponential(B, u1));
        let square = [C * u1 * u1, 2.0 * C * u1, 2.0 * C, 0.0, 0.0, 0.0];
        SurvivalExactRowKernel {
            u0: entry.map(|value| -W * value),
            u1: std::array::from_fn(|order| {
                W * (1.0 - d) * exit[order] + W * d * (density[order] + square[order])
            }),
            g: guarded_log_jet(g, f64::MIN_POSITIVE).map(|value| -W * d * value),
            log_scale: W * d,
            far_tail: None,
            log_likelihood: 0.0,
        }
    }

    /// #2677: the generated fifth order is the directional derivative of the
    /// generated fourth. Along `w`, a five-point difference of
    /// `Σ ℓ_abcd u_c v_d` with the kernel rebuilt at each moved point reproduces
    /// `Σ ℓ_abcde u_c v_d w_e` on censored, event and fractional rows, and the
    /// lowering is symmetric in its three directions.
    #[test]
    fn sls_generated_fifth_is_the_directional_derivative_of_the_fourth_2677() {
        let point: [f64; SLS_ROW_K] = [-0.37, 0.41, 1.31, 0.23, -0.18, 0.12, 0.09, -0.06, 0.07];
        let dir_u: [f64; SLS_ROW_K] = [0.7, -1.3, 0.4, 0.6, -0.5, 0.9, -0.2, 0.3, -0.8];
        let dir_v: [f64; SLS_ROW_K] = [-0.4, 0.6, 1.1, -0.2, 0.8, -0.7, 0.5, -0.9, 0.1];
        let dir_w: [f64; SLS_ROW_K] = [0.3, 0.5, -0.6, -0.9, 0.2, 0.4, 0.8, -0.5, -0.3];
        for d in [0.0, 1.0, 0.37] {
            let kernel = kernel_at(&point, d);
            let exact = sls_row_fifth_generated(&point, &kernel, &dir_u, &dir_v, &dir_w);
            let fourth_at = |t: f64| {
                let moved: [f64; SLS_ROW_K] =
                    std::array::from_fn(|axis| point[axis] + t * dir_w[axis]);
                sls_row_fourth_generated(&moved, &kernel_at(&moved, d), &dir_u, &dir_v)
            };
            let h = 1.0e-3;
            let (plus2, plus, minus, minus2) =
                (fourth_at(2.0 * h), fourth_at(h), fourth_at(-h), fourth_at(-2.0 * h));
            let mut largest = 0.0_f64;
            for a in 0..SLS_ROW_K {
                for b in 0..SLS_ROW_K {
                    let difference = (-plus2[a][b] + 8.0 * plus[a][b] - 8.0 * minus[a][b]
                        + minus2[a][b])
                        / (12.0 * h);
                    largest = largest.max(exact[a][b].abs());
                    let band = 1.0e-6 * exact[a][b].abs().max(difference.abs()).max(1.0);
                    assert!(
                        (exact[a][b] - difference).abs() <= band,
                        "d={d} fifth[{a}][{b}]: generated {:+.15e}, difference {difference:+.15e}",
                        exact[a][b],
                    );
                }
            }
            assert!(
                largest > 1.0e-2,
                "d={d}: the fifth contraction is too small ({largest:.3e}) for the agreement \
                 to say anything"
            );
            let rotated = sls_row_fifth_generated(&point, &kernel, &dir_w, &dir_u, &dir_v);
            for a in 0..SLS_ROW_K {
                for b in 0..SLS_ROW_K {
                    let band = 1.0e-11 * exact[a][b].abs().max(1.0);
                    assert!(
                        (exact[a][b] - rotated[a][b]).abs() <= band,
                        "d={d} fifth[{a}][{b}] depends on the direction order: {:+.15e} vs {:+.15e}",
                        exact[a][b],
                        rotated[a][b],
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod row_lowering_tests {
    use super::*;
    use gam_math::paired_timing::{SpeedGate, batched, paired_interleaved};

    type Channels = (f64, [f64; SLS_ROW_K], [[f64; SLS_ROW_K]; SLS_ROW_K]);

    /// A row of weight 1.3 with made-up parts, for the event indicator `d`.
    fn fixture(d: f64) -> ([f64; SLS_ROW_K], SurvivalExactRowKernel) {
        let survival = [-1.1, -0.9, 0.4, -0.18, 0.08, -0.03];
        let density = [-1.4, -0.6, -1.0, 0.0, 0.0, 0.0];
        let kernel = SurvivalExactRowKernel {
            u0: [-0.8, -0.7, 0.3, -0.12, 0.05, -0.02].map(|value| 1.3 * value),
            u1: std::array::from_fn(|k| -1.3 * ((1.0 - d) * survival[k] + d * density[k])),
            g: [-0.2, 1.4, -1.96, 5.488, -23.0496, 129.07776].map(|value| -1.3 * d * value),
            log_scale: 1.3 * d,
            far_tail: None,
            log_likelihood: 0.0,
        };
        ([0.4, -0.7, 0.2, 0.8, -0.35, 0.11, -0.25, 0.31, -0.17], kernel)
    }

    fn assert_close(actual: f64, expected: f64, what: &str) {
        let band = 1e-12 * actual.abs().max(expected.abs()).max(1.0);
        assert!((actual - expected).abs() <= band, "{what}: {actual:+.16e} against {expected:+.16e}");
    }

    /// The generated value, gradient and Hessian at `p` against `expected`.
    fn assert_lowerings(
        p: &[f64; SLS_ROW_K],
        kernel: &SurvivalExactRowKernel,
        expected: &Channels,
        what: &str,
    ) {
        let (value, gradient, hessian) = sls_row_vgh_generated(p, kernel);
        assert_close(value, expected.0, &format!("{what}: value"));
        for i in 0..SLS_ROW_K {
            assert_close(gradient[i], expected.1[i], &format!("{what}: gradient[{i}]"));
            for j in 0..SLS_ROW_K {
                assert_close(hessian[i][j], expected.2[i][j], &format!("{what}: Hessian[{i},{j}]"));
            }
        }
    }

    /// The value, gradient and Hessian of `sls_row_program` as one would write them by hand.
    /// The time transform and the location enter every index with opposite signs, so one
    /// product serves both. A part that the row doesn't have is skipped, as in the program.
    #[inline(always)]
    fn by_hand(p: &[f64; SLS_ROW_K], kernel: &SurvivalExactRowKernel) -> Channels {
        let mut value = 0.0;
        let mut gradient = [0.0; SLS_ROW_K];
        let mut hessian = [[0.0; SLS_ROW_K]; SLS_ROW_K];
        let mut set = |i: usize, j: usize, entry: f64| {
            hessian[i][j] = entry;
            hessian[j][i] = entry;
        };
        let [part, first, second, ..] = kernel.u0;
        if part != 0.0 || first != 0.0 || second != 0.0 {
            let inv_sigma = (-p[7]).exp();
            let index = (p[0] - p[4]) * inv_sigma;
            let (slope, bend) = (first * inv_sigma, second * index + first);
            let (square, mixed) = (second * inv_sigma * inv_sigma, bend * inv_sigma);
            value += part;
            gradient[0] = slope;
            gradient[4] = -slope;
            gradient[7] = -first * index;
            set(0, 0, square);
            set(0, 4, -square);
            set(4, 4, square);
            set(0, 7, -mixed);
            set(4, 7, mixed);
            set(7, 7, bend * index);
        }
        let residual = p[1] - p[3];
        let (mut slope, mut square) = (0.0, 0.0);
        let [part, first, second, ..] = kernel.u1;
        if part != 0.0 || first != 0.0 || second != 0.0 {
            let inv_sigma = (-p[6]).exp();
            let index = residual * inv_sigma;
            let bend = second * index + first;
            let mixed = bend * inv_sigma;
            value += part;
            slope = first * inv_sigma;
            square = second * inv_sigma * inv_sigma;
            gradient[6] = -first * index;
            set(1, 6, -mixed);
            set(3, 6, mixed);
            set(6, 6, bend * index);
        }
        let [part, first, second, ..] = kernel.g;
        if part != 0.0 || first != 0.0 || second != 0.0 {
            let rate = p[8];
            let (by_rate, by_residual) = (second * rate, second * residual);
            let mixed = by_rate * residual - first;
            value += part;
            slope -= first * rate;
            square += by_rate * rate;
            gradient[2] = first;
            gradient[5] = -first;
            gradient[8] = -first * residual;
            set(1, 2, -by_rate);
            set(2, 3, by_rate);
            set(1, 5, by_rate);
            set(3, 5, -by_rate);
            set(1, 8, mixed);
            set(3, 8, -mixed);
            set(2, 2, second);
            set(2, 5, -second);
            set(5, 5, second);
            set(2, 8, -by_residual);
            set(5, 8, by_residual);
            set(8, 8, by_residual * residual);
        }
        gradient[1] = slope;
        gradient[3] = -slope;
        set(1, 1, square);
        set(1, 3, -square);
        set(3, 3, square);
        if kernel.log_scale != 0.0 {
            value += kernel.log_scale * p[6];
            gradient[6] += kernel.log_scale;
        }
        (value, gradient, hessian)
    }

    /// SPEC.md allows generated derivatives in the product where they are at least as fast
    /// as hand-written ones: this row against [`by_hand`], timed in a release build.
    ///
    /// Last timed 2026-12-18 on a Xeon 6975P-C, ns per 64 rows, generated / by hand:
    /// censored 1839 / 1545, event 1847 / 1597. Both lose.
    #[test]
    fn the_generated_row_is_as_fast_as_the_hand_written_one_932() {
        for d in [0.0, 0.37, 1.0] {
            let (p, kernel) = fixture(d);
            assert_lowerings(&p, &kernel, &by_hand(&p, &kernel), &format!("by hand, d={d}"));
        }
        if cfg!(debug_assertions) {
            return;
        }
        // Outlined, so that both sides are called in the same way.
        #[inline(never)]
        fn generated(p: &[f64; SLS_ROW_K], kernel: &SurvivalExactRowKernel) -> Channels {
            sls_row_vgh_generated(p, kernel)
        }
        #[inline(never)]
        fn written(p: &[f64; SLS_ROW_K], kernel: &SurvivalExactRowKernel) -> Channels {
            by_hand(p, kernel)
        }
        type Row = fn(&[f64; SLS_ROW_K], &SurvivalExactRowKernel) -> Channels;
        const ROWS_PER_CALL: usize = 64;
        let mut gate = SpeedGate::open("SLS-ROW-VGH-932");
        for (seed, d) in [(0x9320_5150, 0.0), (0x9320_5151, 1.0)] {
            let (p, kernel) = fixture(d);
            // Every row has an entry scale of its own, and the sum reads what depends on it.
            let rows = |row: Row| {
                batched(ROWS_PER_CALL, move |nudge: f64| {
                    let mut p = p;
                    p[7] += nudge;
                    let (value, gradient, hessian) = row(&p, &kernel);
                    value + gradient[4] + hessian[4][4] + hessian[4][7]
                })
            };
            let timing = paired_interleaved(15, 5_000, seed, rows(generated), rows(written));
            let what = format!("rows_per_call={ROWS_PER_CALL} event={d}");
            gate.not_slower(&what, &timing, "generated", "written by hand");
        }
        gate.finish();
    }

    /// A part that the row doesn't have must not meet its index, whose value and
    /// derivatives overflow in the far tail (#2342).
    #[test]
    fn every_inactive_sls_term_skips_overflowing_index_channels_932() {
        let (rest, whole) = fixture(1.0);
        let absent = [0.0; 6];
        let no_event = SurvivalExactRowKernel { g: absent, log_scale: 0.0, ..whole };
        let only_entry = SurvivalExactRowKernel { u1: absent, ..no_event };
        let no_entry = SurvivalExactRowKernel { u0: absent, ..whole };
        for (what, kernel, moved) in [
            ("no entry", no_entry, vec![(4, 2.0), (7, -1000.0)]),
            ("no exit", only_entry, vec![(6, -1000.0)]),
            ("no event", no_event, vec![(8, f64::INFINITY)]),
        ] {
            let mut p = rest;
            for (axis, value) in moved {
                p[axis] = value;
            }
            assert_lowerings(&p, &kernel, &by_hand(&rest, &kernel), what);
        }
    }
}

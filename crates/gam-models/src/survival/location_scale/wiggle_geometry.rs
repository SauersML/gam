use super::*;

/// Exact monotone time-wiggle basis stack at one set of unwarped time indices.
///
/// The derivatives are with respect to the affine base index `h_base`, not
/// clock time.  Keeping all four tables together prevents saved replay from
/// silently substituting a zero third derivative in the event-rate map
/// `h_dot = (1 + B'(h_base) beta_w) h_dot_base`.
#[derive(Clone, Debug)]
pub struct SurvivalLocationScaleTimeWiggleBasisStack {
    pub value: Array2<f64>,
    pub d1: Array2<f64>,
    pub d2: Array2<f64>,
    pub d3: Array2<f64>,
}

/// Row-aligned entry/exit basis authority for exact saved location-scale
/// replay.
#[derive(Clone, Debug)]
pub struct SurvivalLocationScaleTimeWiggleBasisAuthority {
    pub entry: SurvivalLocationScaleTimeWiggleBasisStack,
    pub exit: SurvivalLocationScaleTimeWiggleBasisStack,
}

pub(crate) fn build_survival_location_scale_time_wiggle_basis_stack(
    h_base: ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
    coefficient_width: usize,
    label: &str,
) -> Result<SurvivalLocationScaleTimeWiggleBasisStack, String> {
    if coefficient_width == 0 {
        return Err(format!(
            "survival location-scale {label} time-wiggle basis requires at least one coefficient"
        ));
    }
    if h_base.is_empty() || h_base.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "survival location-scale {label} time-wiggle base indices must be non-empty and finite"
        ));
    }
    if knots.is_empty() || knots.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "survival location-scale {label} time-wiggle knots must be non-empty and finite"
        ));
    }
    let [value, d1, d2, d3] = survival_wiggle_derivatives(h_base, knots, degree)?;
    for (channel, matrix) in [("B", &value), ("B'", &d1), ("B''", &d2), ("B'''", &d3)] {
        if matrix.ncols() != coefficient_width {
            return Err(format!(
                "survival location-scale {label} time-wiggle {channel} has {} columns; fitted beta tail has {coefficient_width}",
                matrix.ncols(),
            ));
        }
        if matrix.nrows() != h_base.len() || matrix.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "survival location-scale {label} time-wiggle {channel} is not a finite {}x{coefficient_width} table",
                h_base.len(),
            ));
        }
    }
    Ok(SurvivalLocationScaleTimeWiggleBasisStack { value, d1, d2, d3 })
}

/// Rebuild the exact fit-time monotone time-wiggle basis tables on saved rows.
///
/// This is basis authority only: callers must compose the affine base channels
/// and `beta_w` inside their order-two row program.  Returning a post-warp
/// Jacobian would omit the score-times-map-Hessian term from observed ALO
/// curvature.
pub fn survival_location_scale_time_wiggle_basis_authority(
    h_entry_base: ArrayView1<'_, f64>,
    h_exit_base: ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
    coefficient_width: usize,
) -> Result<SurvivalLocationScaleTimeWiggleBasisAuthority, String> {
    if h_entry_base.len() != h_exit_base.len() {
        return Err(format!(
            "survival location-scale saved time-wiggle entry/exit row mismatch: {}/{}",
            h_entry_base.len(),
            h_exit_base.len(),
        ));
    }
    Ok(SurvivalLocationScaleTimeWiggleBasisAuthority {
        entry: build_survival_location_scale_time_wiggle_basis_stack(
            h_entry_base,
            knots,
            degree,
            coefficient_width,
            "entry",
        )?,
        exit: build_survival_location_scale_time_wiggle_basis_stack(
            h_exit_base,
            knots,
            degree,
            coefficient_width,
            "exit",
        )?,
    })
}

/// The channels of every row at one set of block states: what its likelihood is evaluated at.
pub(crate) struct SurvivalDynamicGeometry {
    /// The time transform at exit and entry and its rate at exit, bent by the time wiggle.
    pub(crate) h_exit: Array1<f64>,
    pub(crate) h_entry: Array1<f64>,
    pub(crate) hdot_exit: Array1<f64>,
    /// The time transform's share of the standardized residual and of its time
    /// derivative (#2695): `hs = h·e^{-eta_ls}` at entry and exit, and
    /// `time_rate = hdot − h·eta_ls'` at exit. The scale divides the whole
    /// residual, so `u = hs + q` and `du1/dt = e^{-eta_ls}·g` with
    /// `g = time_rate + qdot`: the rate channels carry no scale, whose `−eta_ls`
    /// enters the event log-density linearly. The raw `h` fields above stay the
    /// primaries the time design maps coefficients to.
    pub(crate) hs_exit: Array1<f64>,
    pub(crate) hs_entry: Array1<f64>,
    pub(crate) time_rate_exit: Array1<f64>,
    /// The time transform and its rate before the time wiggle bends them. The rows of a
    /// family with a wiggle bend them themselves.
    pub(crate) h_base_exit: Array1<f64>,
    pub(crate) h_base_entry: Array1<f64>,
    pub(crate) time_base_derivative_exit: Array1<f64>,
    pub(crate) time_wiggle: Option<Wiggle>,
    /// The location and log σ at exit and entry, and their rates at exit.
    pub(crate) eta_t_exit: Array1<f64>,
    pub(crate) eta_t_entry: Array1<f64>,
    pub(crate) eta_t_deriv_exit: Array1<f64>,
    pub(crate) eta_ls_exit: Array1<f64>,
    pub(crate) eta_ls_entry: Array1<f64>,
    pub(crate) eta_ls_deriv_exit: Array1<f64>,
    /// The location's index `q0 = -eta_t exp(-eta_ls)` before the link wiggle bends it.
    pub(crate) q_base_exit: Array1<f64>,
    pub(crate) q_base_entry: Array1<f64>,
    pub(crate) link_wiggle: Option<Wiggle>,
    /// The bent index, and the location's share of the event rate at exit: the slope of the
    /// bend times `eta_t·eta_ls' − eta_t'`, so that `dq/dt = e^{−eta_ls}·qdot`. No rate
    /// carries the scale (#2695), and one fused multiply-add keeps the cancellation in that
    /// difference exact however extreme `eta_t` is.
    pub(crate) q_exit: Array1<f64>,
    pub(crate) q_entry: Array1<f64>,
    pub(crate) qdot_exit: Array1<f64>,
}

impl SurvivalDynamicGeometry {
    /// The nine primaries of a row, in the order of [`SLS_ROW_K`]'s table.
    pub(super) fn primaries(&self, row: usize) -> [f64; SLS_ROW_K] {
        [
            &self.h_entry,
            &self.h_exit,
            &self.hdot_exit,
            &self.eta_t_exit,
            &self.eta_t_entry,
            &self.eta_t_deriv_exit,
            &self.eta_ls_exit,
            &self.eta_ls_entry,
            &self.eta_ls_deriv_exit,
        ]
        .map(|channel| channel[row])
    }
}

/// A monotone wiggle with its coefficients `β`, which bends an index `x` into
/// `x + Σ_j β_j B_j(x)`.
pub(crate) struct Wiggle {
    beta: Array1<f64>,
    knots: Array1<f64>,
    degree: usize,
}

impl Wiggle {
    fn new(
        name: &str,
        beta: ArrayView1<'_, f64>,
        knots: &Option<Array1<f64>>,
        degree: Option<usize>,
    ) -> Result<Self, String> {
        let (Some(knots), Some(degree)) = (knots, degree) else {
            return Err(SurvivalLocationScaleError::InvalidConfiguration {
                reason: format!("a survival location-scale {name} needs its knots and its degree"),
            }
            .into());
        };
        Ok(Self { beta: beta.to_owned(), knots: knots.clone(), degree })
    }

    /// The basis at every row's `index` and its derivatives in order, and in the same order the
    /// bent index and its derivatives in the plain one.
    pub(super) fn bend<const ORDERS: usize>(
        &self,
        index: &Array1<f64>,
    ) -> Result<([Array2<f64>; ORDERS], [Array1<f64>; ORDERS]), String> {
        let basis: [Array2<f64>; ORDERS] =
            survival_wiggle_derivatives(index.view(), &self.knots, self.degree)?;
        if let Some(basis) = basis.iter().find(|basis| basis.ncols() != self.beta.len()) {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "a survival location-scale wiggle of {} columns has {} coefficients",
                    basis.ncols(),
                    self.beta.len()
                ),
            }
            .into());
        }
        let bent = std::array::from_fn(|order| {
            let moved = fast_av(&basis[order], &self.beta);
            match order {
                0 => moved + index,
                1 => moved + 1.0,
                _ => moved,
            }
        });
        Ok((basis, bent))
    }
}

/// The composed warp basis and its derivatives in order, from the value on. Each
/// is evaluated: a derivative above the degree is exactly zero, and
/// [`crate::wiggle::composed_warp_minimum_degree`] bounds the degree only from
/// below, so no order the row program reads may be taken for zero (gam#2695).
pub(crate) fn survival_wiggle_derivatives<const ORDERS: usize>(
    q0: ndarray::ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
) -> Result<[Array2<f64>; ORDERS], String> {
    let mut derivatives = [const { None::<Array2<f64>> }; ORDERS];
    for (order, derivative) in derivatives.iter_mut().enumerate() {
        *derivative = Some(monotone_wiggle_basis_with_derivative_order(q0, knots, degree, order)?);
    }
    Ok(derivatives.map(|derivative| derivative.expect("every order was evaluated")))
}

impl SurvivalLocationScaleFamily {
    pub(crate) fn build_dynamic_geometry(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<SurvivalDynamicGeometry, String> {
        let JointStates { time, location, log_sigma } = self.validate_joint_states(block_states)?;
        let [h_base_entry, h_base_exit, time_base_derivative_exit] =
            time.map(|channel| channel.to_owned());
        let stacked = |[exit, entry]: [ArrayView1<'_, f64>; 2],
                       rate: Option<ArrayView1<'_, f64>>| {
            let rate = rate.map_or_else(|| Array1::zeros(self.n), |rate| rate.to_owned());
            (exit.to_owned(), entry.to_owned(), rate)
        };
        let (mut eta_t_exit, mut eta_t_entry, mut eta_t_deriv_exit) =
            stacked(location.ends, location.rate);
        let (eta_ls_exit, eta_ls_entry, eta_ls_deriv_exit) =
            stacked(log_sigma.ends, log_sigma.rate);
        // σ-scaled log-t AFT location baseline (issue #892). In the rank-1 reduced
        // parametric-AFT regime the time warp is removed (`h ≡ 0`); the `log t`
        // baseline instead shifts the effective location predictor on the σ-scaled
        // `q` channel — `η_t → η_t − log t` (value) with derivative `−1/t` — so the
        // standardized residual is `u = inv_sigma·(log t − η_t) = (log t − μ)/σ`
        // and the unscaled event Jacobian gains `qdot = 1/t`, so
        // `log(du1/dt) = −η_ls − log t` carries the `−log σ` term that identifies σ
        // (that term is the event log-density's linear one, #2695).
        if let Some(log_time) = &self.location_log_time {
            eta_t_exit += &log_time.value_exit;
            eta_t_entry += &log_time.value_entry;
            eta_t_deriv_exit += &log_time.deriv_exit;
        }

        let index = |eta_t: &Array1<f64>, eta_ls: &Array1<f64>| -> Array1<f64> {
            let rows = eta_t.iter().zip(eta_ls);
            rows.map(|(&eta_t, &eta_ls)| survival_q0_from_eta(eta_t, eta_ls)).collect()
        };
        let q_base_exit = index(&eta_t_exit, &eta_ls_exit);
        let q_base_entry = index(&eta_t_entry, &eta_ls_entry);
        let mut qdot_exit = Array1::from_shape_fn(self.n, |i| {
            eta_t_exit[i].mul_add(eta_ls_deriv_exit[i], -eta_t_deriv_exit[i])
        });

        let time_wiggle = if self.time_wiggle_ncols > 0 {
            let beta = block_states[Self::BLOCK_TIME].beta.slice(s![self.time_wiggle_range()]);
            let (knots, degree) = (&self.time_wiggle_knots, self.time_wiggle_degree);
            Some(Wiggle::new("time wiggle", beta, knots, degree)?)
        } else {
            None
        };
        let (h_entry, h_exit, hdot_exit) = match &time_wiggle {
            Some(wiggle) => {
                let (_, [h_entry]) = wiggle.bend::<1>(&h_base_entry)?;
                let (_, [h_exit, slope]) = wiggle.bend::<2>(&h_base_exit)?;
                (h_entry, h_exit, slope * &time_base_derivative_exit)
            }
            None => {
                (h_base_entry.clone(), h_base_exit.clone(), time_base_derivative_exit.clone())
            }
        };
        let link_wiggle = if self.x_link_wiggle.is_some() {
            let beta = block_states[Self::BLOCK_LINK_WIGGLE].beta.view();
            Some(Wiggle::new("link wiggle", beta, &self.wiggle_knots, self.wiggle_degree)?)
        } else {
            None
        };
        let (q_entry, q_exit) = match &link_wiggle {
            Some(wiggle) => {
                let (_, [q_entry]) = wiggle.bend::<1>(&q_base_entry)?;
                let (_, [q_exit, slope]) = wiggle.bend::<2>(&q_base_exit)?;
                qdot_exit *= &slope;
                (q_entry, q_exit)
            }
            None => (q_base_entry.clone(), q_base_exit.clone()),
        };

        Ok(SurvivalDynamicGeometry {
            hs_exit: &h_exit * &eta_ls_exit.mapv(exp_sigma_inverse_from_eta_scalar),
            hs_entry: &h_entry * &eta_ls_entry.mapv(exp_sigma_inverse_from_eta_scalar),
            time_rate_exit: &hdot_exit - &(&h_exit * &eta_ls_deriv_exit),
            h_exit,
            h_entry,
            hdot_exit,
            h_base_exit,
            h_base_entry,
            time_base_derivative_exit,
            time_wiggle,
            eta_t_exit,
            eta_t_entry,
            eta_t_deriv_exit,
            eta_ls_exit,
            eta_ls_entry,
            eta_ls_deriv_exit,
            q_base_exit,
            q_base_entry,
            link_wiggle,
            q_exit,
            q_entry,
            qdot_exit,
        })
    }
}

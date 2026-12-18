//! One row's likelihood in its three indices.
//!
//! A row of weight `w` and event indicator `d`, with entry index `u0`, exit index `u1` and
//! event rate `g`, has the negative log-likelihood
//!
//! ```text
//!   w·log S(u0) − w(1−d)·log S(u1) − w·d·(log f(u1) + log g − eta_ls),
//! ```
//!
//! without its first term if it entered at the origin. Every term reads one index, so the
//! row is a function of each index alone: its values and derivatives there are the row's
//! [`SurvivalExactRowKernel`], and the row programs compose them with the indices.

use super::*;
use gam_solve::estimate::EstimationError;
use gam_solve::mixture_link::{
    BernoulliSide, InverseLinkKernel, LinkParamPartials, bernoulli_log_jet6_for_inverse_link,
    inverse_link_pdfthird_derivative_param_partials, log_density_jet_for_inverse_link,
};

/// A row's negative log-likelihood by index: the value and five derivatives of its part in
/// the entry index, in the exit index and in the event rate, the row's weight and event
/// indicator included. A part the row doesn't have is exactly zero.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SurvivalExactRowKernel {
    pub(crate) u0: [f64; 6],
    pub(crate) u1: [f64; 6],
    pub(crate) g: [f64; 6],
    /// The coefficient of `eta_ls` at exit: an event's `log(du1/dt)` is `log g − eta_ls`,
    /// with the rate `g` free of the scale (#2695).
    pub(crate) log_scale: f64,
    /// The first and the second derivative of the parts in the entry and in the exit index,
    /// added, for a row so far in the tail that their own sum would lose it ([`far_tail`]).
    pub(crate) far_tail: Option<[f64; 2]>,
    /// The row's log-likelihood. In the far tail the parts are astronomically large and
    /// nearly cancel, so it is not their sum but [`LinkLog::over_entry`]'s.
    pub(crate) log_likelihood: f64,
}

impl SurvivalExactRowKernel {
    /// A row without a likelihood.
    pub(crate) const NONE: Self = Self {
        u0: [0.0; 6],
        u1: [0.0; 6],
        g: [0.0; 6],
        log_scale: 0.0,
        far_tail: None,
        log_likelihood: 0.0,
    };

    /// The row with its parts multiplied by `factor`, as a Hessian that is factorized in
    /// another scale takes them.
    pub(crate) fn scaled(mut self, factor: f64) -> Self {
        for part in [&mut self.u0, &mut self.u1, &mut self.g] {
            for value in part {
                *value *= factor;
            }
        }
        self.log_scale *= factor;
        self.far_tail = self.far_tail.map(|sums| sums.map(|sum| factor * sum));
        self
    }
}

/// `total += weight·term`.
#[inline(always)]
fn accumulate(total: &mut [f64; 6], weight: f64, term: &[f64; 6]) {
    for (total, value) in total.iter_mut().zip(term) {
        *total += weight * value;
    }
}

/// How much of `log S(u0)`, of `log S(u1)` and of the event's log-density a row has.
#[inline]
fn row_weights(w: f64, d: f64, entry_active: bool) -> [f64; 3] {
    [if entry_active { w } else { 0.0 }, w * (1.0 - d), w * d]
}

/// `softplus(a) − softplus(b)`, cancellation-free for large same-sign
/// arguments where the naked difference of two ~|a| softplus values would
/// round away the O(a−b) result.
#[inline]
fn softplus_diff(a: f64, b: f64) -> f64 {
    if a >= 0.0 && b >= 0.0 {
        // softplus(x) = x + ln(1 + e^{−x}) on x ≥ 0; the log terms are ≤ ln 2.
        (a - b) + ((-a).exp().ln_1p() - (-b).exp().ln_1p())
    } else if a <= 0.0 && b <= 0.0 {
        // softplus(x) = ln(1 + e^{x}) on x ≤ 0; both values are ≤ ln 2.
        a.exp().ln_1p() - b.exp().ln_1p()
    } else {
        // Mixed signs: both magnitudes are bounded by max(|a|,|b|) + 1 and the
        // difference is at least min(|a|,|b|)-scale, so the naked form is fine.
        softplus(a) - softplus(b)
    }
}

/// The two logarithms a row takes of its residual law.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LinkLog {
    Survival,
    Density,
}

impl LinkLog {
    /// The logarithm at `eta` and its first five derivatives.
    pub(crate) fn jet(self, link: &InverseLink, eta: f64) -> Result<[f64; 6], String> {
        let failed =
            |error: EstimationError| format!("inverse link evaluation failed at eta={eta}: {error}");
        match self {
            Self::Density => log_density_jet_for_inverse_link(link, eta).map_err(failed),
            // The value and the derivatives of log Φ(−η) share one evaluation of the tail.
            Self::Survival if matches!(link, InverseLink::Standard(StandardLink::Probit)) => {
                let [value, d1, d2, d3, d4, d5] =
                    gam_math::probability::normal_logcdf_derivatives_through_fifth(-eta);
                Ok([value, -d1, d2, -d3, d4, -d5])
            }
            // ln(1 − η). The fit continues the uniform law below its support, where the link's
            // own probability is clamped to one.
            Self::Survival if matches!(link, InverseLink::Standard(StandardLink::Identity)) => {
                let survival = 1.0 - eta;
                let hazard = survival.recip();
                let power = |k: i32| hazard.powi(k);
                Ok([survival.ln(), -hazard, -power(2), -2.0 * power(3), -6.0 * power(4), -24.0 * power(5)])
            }
            Self::Survival => {
                let value = inverse_link_log_survival_checked(link, eta)?;
                let [d1, d2, d3, d4, d5, _] =
                    bernoulli_log_jet6_for_inverse_link(link, eta, BernoulliSide::Failure)
                        .map_err(failed)?;
                Ok([value, d1, d2, d3, d4, d5])
            }
        }
    }

    /// This logarithm at the exit less `log S` at the entry, from the jets of both.
    ///
    /// In the far tail the two values are each astronomically large while their difference
    /// is moderate: an event at its entry time has exactly `log(f/S)(u0)`, where the
    /// difference of the rounded values was noise of 1e285 at |log S| ~ 6.7e300 (#2335).
    /// With `log S = log f − log(f/S)` only the hazards and the growth of `log f` are left,
    /// which have closed forms, and the distance of the indices comes from their channels,
    /// so an event at its entry time has none. A hazard that underflows belongs to a
    /// `log S` next to zero, and a law without a closed form has moderate logarithms: those
    /// two are subtracted. The exit index is never below the entry index.
    fn over_entry(
        self,
        link: &InverseLink,
        state: &SurvivalPredictorState,
        entry: &[f64; 6],
        exit: &[f64; 6],
    ) -> f64 {
        let (u0, u1) = (state.h0 + state.q0, state.h1 + state.q1);
        let apart = (state.h1 - state.h0) + (state.q1 - state.q0);
        let log_density_growth = match link {
            InverseLink::Standard(StandardLink::CLogLog) => {
                // log S = −e^u and log f = u − e^u.
                let growth = if apart == 0.0 { 0.0 } else { u0.exp() * apart.exp_m1() };
                return match self {
                    Self::Survival => -growth,
                    Self::Density => u1 - growth,
                };
            }
            InverseLink::Standard(StandardLink::Probit) => {
                // −(u1² − u0²)/2; the sum u0 + u1 may round to ±∞.
                Some(if apart == 0.0 { 0.0 } else { -(0.5 * apart) * (u0 + u1) })
            }
            InverseLink::Standard(StandardLink::Logit) => {
                Some(softplus_diff(u0, u1) + softplus_diff(-u0, -u1))
            }
            InverseLink::Standard(StandardLink::Identity) => Some(0.0),
            _ => None,
        };
        let log_hazard = |log_survival: &[f64; 6]| {
            let hazard = -log_survival[1];
            (hazard.is_finite() && hazard >= f64::MIN_POSITIVE).then(|| hazard.ln())
        };
        let exit_log_hazard = match self {
            Self::Survival => log_hazard(exit),
            Self::Density => Some(0.0),
        };
        match (log_density_growth, log_hazard(entry), exit_log_hazard) {
            (Some(growth), Some(entry), Some(exit)) => (entry - exit) + growth,
            _ => exit[0] - entry[0],
        }
    }

    /// The partials of [`Self::jet`] along each shape parameter of the link (#2904),
    /// through the third derivative: what a gradient, a Hessian and the Hessian's
    /// derivative read. The survival is the stable complement the values take, which stays
    /// representable where `1 − μ` rounds to zero.
    fn shape_partials(self, link: &InverseLink, eta: f64) -> Result<Vec<[f64; 6]>, String> {
        let failed = |error: EstimationError| {
            format!("inverse-link shape partials failed at eta={eta}: {error}")
        };
        let moved = match link.param_partials(eta).map_err(failed)? {
            Some(LinkParamPartials::BetaLogistic(partials)) => {
                vec![partials.djet_depsilon, partials.djet_dlog_delta]
            }
            Some(LinkParamPartials::Mixture(partials)) => partials.djet_drho,
            None => return Ok(Vec::new()),
        };
        let jet = inverse_link_jet_for_inverse_link(link, eta).map_err(failed)?;
        let positive = |value: f64, what: &str| {
            if value.is_finite() && value > 0.0 {
                return Ok(value);
            }
            Err(String::from(SurvivalLocationScaleError::NumericalFailure {
                reason: format!("inverse-link {what} must be positive, got {value} at eta={eta}"),
            }))
        };
        match self {
            Self::Survival => {
                let survival = positive(inverse_link_survival_probvalue(link, eta), "survival")?;
                let values = [survival, -jet.d1, -jet.d2, -jet.d3];
                let partials = moved.iter().map(|partial| {
                    log_partial(values, [partial.mu, partial.d1, partial.d2, partial.d3].map(|v| -v))
                });
                Ok(partials.collect())
            }
            Self::Density => {
                let density = positive(jet.d1, "density")?;
                let third =
                    inverse_link_pdfthird_derivative_for_inverse_link(link, eta).map_err(failed)?;
                let moved_third = inverse_link_pdfthird_derivative_param_partials(link, eta)
                    .map_err(failed)?
                    .ok_or("an inverse link with shape parameters has no density partials")?;
                let values = [density, jet.d2, jet.d3, third];
                let partials = moved.iter().zip(moved_third).map(|(partial, third)| {
                    log_partial(values, [partial.d1, partial.d2, partial.d3, third])
                });
                Ok(partials.collect())
            }
        }
    }
}

/// The partial of `ln x` and of its first three derivatives, for `x` with the value and
/// derivatives `x` whose partials are `moved`. With `ρₖ = xₖ/x`: `(ln x)′ = ρ₁`,
/// `(ln x)″ = ρ₂ − ρ₁²`, `(ln x)‴ = ρ₃ − 3ρ₁ρ₂ + 2ρ₁³`.
fn log_partial(x: [f64; 4], moved: [f64; 4]) -> [f64; 6] {
    let [_, r1, r2, _] = x.map(|value| value / x[0]);
    let [m1, m2, m3] =
        std::array::from_fn(|k| (moved[k + 1] - x[k + 1] / x[0] * moved[0]) / x[0]);
    [
        moved[0] / x[0],
        m1,
        m2 - 2.0 * r1 * m1,
        m3 - 3.0 * (m1 * r2 + r1 * m2) + 6.0 * r1 * r1 * m1,
        0.0,
        0.0,
    ]
}

/// `log g` and its first five derivatives, continued below the modelling floor by its own
/// Taylor series.
///
/// The event Jacobian `g = dη/dt` must be positive for the model to be a
/// model at all, and `log g` is neither bounded nor resolved as `g → 0`:
/// `g` is reconstructed by a compensated difference `d_raw + qdot` whose
/// own resolution is `roundoff_slack`. `derivative_guard` is the declared
/// modelling floor for that quantity — the same constant
/// `build_time_derivative_guard_constraints` uses as the right-hand side of
/// the time block's linear feasibility cone — so it is the natural knot.
///
/// A floor on `g` itself would leave `log g` constant in the coefficients while its
/// derivatives report a slope of `1/guard`, and a trust-region model of that has no
/// `actual/(rhs·δ) → 1` at any step size (#2714, #2695). The continuation is
///
/// ```text
///     Λ(g) = ln g                                          for g ≥ guard
///     Λ(g) = ln(guard) + x − x²/2 + x³/3 − x⁴/4            for g < guard
///     x    = (g − guard)/guard   (so x ≤ 0 on that branch)
/// ```
///
/// with that polynomial's own derivatives. Four properties make it the right object here,
/// and none of them needs a tolerance:
///
/// * **Exact on the modelled feasible set.** `Λ ≡ ln` for `g ≥ guard`, so no fit that never
///   reaches the floor changes at all.
/// * **Continuous to fourth order at the knot.** The polynomial is the
///   degree-4 Taylor expansion of `ln` about `guard`.
/// * **Strictly increasing and strictly concave below it.**
///   `Λ' = (1/guard)(1 − x + x² − x³) ≥ 1/guard > 0` and
///   `Λ'' = (1/guard²)(−1 + 2x − 3x²) ≤ −1/guard² < 0` for every `x ≤ 0`
///   (the quadratic has no real roots), so the Newton model stays a
///   descent model on a concave branch.
/// * **It keeps pushing back.** A flat clamp makes the likelihood at
///   `g = 0` equal to its value at the guard, i.e. it PAYS the fit to sit
///   outside the feasible region; the continuation falls away from the knot
///   and the gradient there is the barrier's own.
pub(crate) fn guarded_log_jet(g: f64, guard: f64) -> [f64; 6] {
    if g >= guard {
        let inv = g.recip();
        let inv2 = inv * inv;
        return [
            g.ln(),
            inv,
            -inv2,
            2.0 * inv2 * inv,
            -6.0 * inv2 * inv2,
            24.0 * inv2 * inv2 * inv,
        ];
    }
    let inv = guard.recip();
    let x = (g - guard) * inv;
    let x2 = x * x;
    let x3 = x2 * x;
    let inv2 = inv * inv;
    [
        guard.ln() + x - 0.5 * x2 + x3 / 3.0 - 0.25 * x3 * x,
        inv * (1.0 - x + x2 - x3),
        inv2 * (-1.0 + 2.0 * x - 3.0 * x2),
        inv2 * inv * (2.0 - 6.0 * x),
        inv2 * inv2 * (-6.0),
        0.0,
    ]
}

/// The row's event rate, refused where time doesn't run forwards.
fn monotone_event_rate(
    state: &SurvivalPredictorState,
    guard: f64,
    row: usize,
) -> Result<f64, SurvivalLocationScaleError> {
    if !(guard.is_finite() && guard > 0.0) {
        return Err(SurvivalLocationScaleError::InvalidConfiguration {
            reason: format!(
                "survival location-scale derivative guard must be finite and positive, got {guard}"
            ),
        });
    }
    if state.g.is_nan() {
        return Err(SurvivalLocationScaleError::NumericalFailure {
            reason: format!(
                "survival location-scale time derivative is not a number at row {row}"
            ),
        });
    }
    // An infinite rate becomes the largest finite one, so that its logarithm is finite;
    // `-MAX` is refused below, the right verdict for an infinitely decreasing rate.
    let g = state.g.clamp(f64::MIN, f64::MAX);
    // `g` is a compensated subtraction of near-equal operands (the time transform's rate,
    // which is constrained, and the location's, which isn't), whose low part estimates its
    // rounding error; the size of the state is a floor for that. A `g` below zero by more
    // than the guard and this error is a non-monotone state. Anything inside is the
    // feasible boundary, and `guarded_log_jet`'s.
    let state_scale = [state.h0, state.h1, state.q0, state.q1]
        .into_iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let roundoff_slack =
        state.g_roundoff_slack.max(MONOTONICITY_GUARD_SLACK_REL * (1.0 + state_scale));
    if g < -(guard + roundoff_slack) {
        return Err(SurvivalLocationScaleError::ConstraintViolation {
            reason: format!(
                "survival location-scale monotonicity violated at row {row}: \
                 d_eta/dt={g:.3e} <= 0 (lower_bound={guard:.3e}) \
                 (operand_scale={:.3e}, roundoff_slack={roundoff_slack:.3e})",
                state.g_operand_scale
            ),
        });
    }
    Ok(g)
}

impl SurvivalLocationScaleFamily {
    pub(crate) fn exact_row_kernel(
        &self,
        row: usize,
        state: SurvivalPredictorState,
    ) -> Result<Option<SurvivalExactRowKernel>, String> {
        Self::exact_row_kernel_from_parts(
            &self.inverse_link,
            self.derivative_guard,
            self.w[row],
            self.y[row],
            row,
            state,
        )
    }

    /// The row's likelihood at `state`; `None` at a weight of zero. A positive-weight row
    /// whose derivatives aren't representable is an error: leaving it out would change
    /// both the fitted objective and the outer gradient.
    pub(crate) fn exact_row_kernel_from_parts(
        inverse_link: &InverseLink,
        derivative_guard: f64,
        w: f64,
        d: f64,
        row: usize,
        state: SurvivalPredictorState,
    ) -> Result<Option<SurvivalExactRowKernel>, String> {
        if w <= 0.0 {
            return Ok(None);
        }
        let d = validated_event_target(d, row)?;
        let (u0, u1) = (state.h0 + state.q0, state.h1 + state.q1);
        let unrepresentable = || {
            String::from(SurvivalLocationScaleError::NumericalFailure {
                reason: format!(
                    "survival location-scale derivatives are non-finite at positive-weight \
                     row {row} (weight={w}, u0={u0:.6e}, u1={u1:.6e}); exact row geometry \
                     is required"
                ),
            })
        };
        let jet = |log: LinkLog, index: f64| -> Result<[f64; 6], String> {
            let jet = log.jet(inverse_link, index).map_err(|e| format!("row {row}: {e}"))?;
            let representable = jet[1..].iter().all(|value| value.is_finite());
            if representable { Ok(jet) } else { Err(unrepresentable()) }
        };
        let [entry, survived, event] = row_weights(w, d, state.entry_active);
        let g = monotone_event_rate(&state, derivative_guard, row)?;

        let mut kernel = SurvivalExactRowKernel::NONE;
        let entry_jet = if entry != 0.0 {
            let entry_jet = jet(LinkLog::Survival, u0)?;
            accumulate(&mut kernel.u0, entry, &entry_jet);
            kernel.far_tail = far_tail::index_sums_at(inverse_link, &state, d)
                .map(|sums| sums.map(|sum| -w * sum));
            Some(entry_jet)
        } else {
            None
        };
        let over_entry = |log: LinkLog, exit: &[f64; 6]| match &entry_jet {
            Some(entry) => log.over_entry(inverse_link, &state, entry, exit),
            None => exit[0],
        };
        if survived != 0.0 {
            let exit = jet(LinkLog::Survival, u1)?;
            accumulate(&mut kernel.u1, -survived, &exit);
            kernel.log_likelihood += survived * over_entry(LinkLog::Survival, &exit);
        }
        if event != 0.0 {
            let exit = jet(LinkLog::Density, u1)?;
            let rate = guarded_log_jet(g, derivative_guard);
            accumulate(&mut kernel.u1, -event, &exit);
            accumulate(&mut kernel.g, -event, &rate);
            kernel.log_scale = event;
            kernel.log_likelihood += event * (over_entry(LinkLog::Density, &exit) + rate[0]);
            kernel.log_likelihood += event * state.log_rate_scale;
        }
        if kernel.log_likelihood.is_nan() {
            return Err(unrepresentable());
        }
        Ok(Some(kernel))
    }

    /// The partials of the row's likelihood along the `axes` shape parameters of the link
    /// (#2904), as rows of their own: the row programs are linear in a row's parts, so on
    /// these they return the partials of its gradient, Hessian and third derivative. The
    /// event rate and the scale don't read the link.
    pub(crate) fn link_shape_partial_rows(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        row: usize,
        axes: usize,
    ) -> Result<Vec<SurvivalExactRowKernel>, String> {
        let mut rows = vec![SurvivalExactRowKernel::NONE; axes];
        if self.w[row] <= 0.0 {
            return Ok(rows);
        }
        let d = validated_event_target(self.y[row], row)?;
        let state = self.row_predictor_state_at(dynamic, row);
        let [entry, survived, event] = row_weights(self.w[row], d, state.entry_active);
        if entry != 0.0 {
            let partials =
                LinkLog::Survival.shape_partials(&self.inverse_link, state.h0 + state.q0)?;
            for (kernel, partial) in rows.iter_mut().zip(&partials) {
                accumulate(&mut kernel.u0, entry, partial);
            }
        }
        for (log, weight) in [(LinkLog::Survival, survived), (LinkLog::Density, event)] {
            if weight != 0.0 {
                let partials = log.shape_partials(&self.inverse_link, state.h1 + state.q1)?;
                for (kernel, partial) in rows.iter_mut().zip(&partials) {
                    accumulate(&mut kernel.u1, -weight, partial);
                }
            }
        }
        Ok(rows)
    }
}

fn validated_event_target(d: f64, row: usize) -> Result<f64, SurvivalLocationScaleError> {
    if d.is_finite() && (0.0..=1.0).contains(&d) {
        return Ok(d);
    }
    Err(SurvivalLocationScaleError::ConstraintViolation {
        reason: format!(
            "survival location-scale event target must lie in [0,1] at row {row}, got {d}"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GUARD: f64 = 1.0e-6;

    /// The continuation differentiates itself: a floor on `g` had a constant value and the
    /// slope `1/guard`, so no step size brought the model and the likelihood together
    /// (#2695).
    #[test]
    fn each_entry_of_the_guarded_logarithm_is_the_slope_of_the_one_above_it_2695() {
        for g in [1.5, 0.9, 0.5, 0.1, 0.0, -0.5].map(|share| share * GUARD) {
            let h = 1.0e-4 * GUARD;
            let [plus, minus, here] = [g + h, g - h, g].map(|g| guarded_log_jet(g, GUARD));
            for k in 0..5 {
                let slope = (plus[k] - minus[k]) / (2.0 * h);
                assert!(
                    (slope - here[k + 1]).abs() <= 1.0e-6 * (1.0 + here[k + 1].abs()),
                    "g={g:.3e}, derivative {}: {:.9e} against {slope:.9e}",
                    k + 1,
                    here[k + 1]
                );
            }
        }
    }

    /// Below the guard the logarithm still rises and is still concave, so a step on it has
    /// a descent model.
    #[test]
    fn the_continued_logarithm_is_increasing_and_concave_2695() {
        let mut previous = f64::NEG_INFINITY;
        for step in (0..=40).rev() {
            let g = GUARD * (1.0 - 0.05 * f64::from(step));
            let [value, slope, curvature, ..] = guarded_log_jet(g, GUARD);
            assert!(value > previous && slope > 0.0 && curvature < 0.0, "g={g:.3e}");
            previous = value;
        }
    }

    /// Far out on either side the normal law's logarithms keep what they have left: the
    /// hazard `u` at a value of `−u²/2`, and a hazard below the smallest normal number.
    #[test]
    fn the_normal_log_survival_keeps_both_tails() {
        let jet = |u: f64| {
            let probit = InverseLink::Standard(StandardLink::Probit);
            LinkLog::Survival.jet(&probit, u).expect("a normal log jet")
        };
        let far = jet(1.0e100);
        assert_eq!(far[1..3], [-1.0e100, -1.0]);
        assert!(far.iter().all(|value| value.is_finite()), "{far:?}");
        let near_one = jet(-38.6);
        assert!(near_one[2..5].iter().all(|value| value.is_subnormal()), "{near_one:?}");
    }

    /// An event row whose rate is `g` at any time scale.
    fn event_row(link: StandardLink, [h0, h1]: [f64; 2], g: f64) -> SurvivalExactRowKernel {
        let state = survival_predictor_state(h0, h1, 0.0, 0.0, 0.0, g, 0.0, true);
        let link = InverseLink::Standard(link);
        SurvivalLocationScaleFamily::exact_row_kernel_from_parts(&link, GUARD, 1.0, 1.0, 0, state)
            .expect("a row at a finite state")
            .expect("a row with a weight")
    }

    /// The row's value and the derivative in its rate are one function below the guard too
    /// (#2695). The step is of the guard's own scale: the third derivative is `O(guard⁻³)`.
    #[test]
    fn the_row_gradient_differentiates_the_row_value_below_the_guard_2695() {
        let row = |g: f64| event_row(StandardLink::Probit, [-0.6, 0.45], g);
        let cbrt_eps = f64::EPSILON.cbrt();
        let (g, h) = (0.4 * GUARD, cbrt_eps * GUARD);
        let slope = (row(g + h).log_likelihood - row(g - h).log_likelihood) / (2.0 * h);
        let analytic = -row(g).g[1];
        let band = 64.0 * cbrt_eps * cbrt_eps * (1.0 + analytic.abs());
        assert!((slope - analytic).abs() <= band, "{analytic:.9e} against {slope:.9e}");
    }

    /// An event at its entry time has the log-likelihood `log(f/S)`, also where `log S` is
    /// of the order of 1e300 and the difference of the two values would be noise (#2335).
    #[test]
    fn an_event_at_its_entry_time_has_its_log_hazard_2335() {
        for (link, u, log_hazard) in [
            (StandardLink::Probit, 3.66e150_f64, 3.66e150_f64.ln()),
            (StandardLink::CLogLog, 690.0, 690.0),
            (StandardLink::Logit, 1.0e200, 0.0),
        ] {
            let value = event_row(link, [u, u], 1.0).log_likelihood;
            let band = 1.0e-12 * (1.0 + log_hazard.abs());
            assert!((value - log_hazard).abs() <= band, "{link:?}: {value} against {log_hazard}");
        }
    }
}

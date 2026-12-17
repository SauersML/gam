//! Where a fresh marginal-slope fit starts: the pooled baseline, without covariates and at the
//! baseline slope.
//!
//! The joint objective is not convex, because the slope scales the marginal index and a delayed
//! entry adds a concave term, so the inner solve has to start in the basin of the fitted mode. The
//! one-step pilot ([`survival_nonrigid_pilot_eta`]) leaves out the event rows' `-log q'`. Nothing
//! then holds its time trend up, and with delayed entry the trend ends on the cone's faces, where
//! the mode has an indefinite Hessian and the marginal likelihood has no value.
//!
//! The start is the marginal index `q(t) = level + trend * u(t)`, with `u` the time block's own fit
//! of `log t`: log-normal event times. Its two numbers minimise the right-censored negative log
//! likelihood, which is convex in them, because `log`, `log phi` and `log Phi` are concave. The
//! entry term would break that and is left out, so there is one answer. The marginal index is the
//! one of the population, whatever the slope, so the slope block starts at zero.

use super::*;
use gam_linalg::faer_ndarray::FaerCholesky;

/// The time and marginal coefficients of the pooled baseline. `None` when the marginal block has no
/// intercept, the baseline is parametric or warped (its offsets already hold a trend), the time
/// block's rates have a singular Gram matrix, or the data hold no minimum, as without an event. A
/// time block that fits `log t` poorly still gives a start, on the curve it fits.
pub(crate) fn pooled_baseline_start(
    spec: &SurvivalMarginalSlopeTermSpec,
    marginal_design: &TermCollectionDesign,
) -> Result<Option<[Array1<f64>; 2]>, String> {
    let time = &spec.time_block;
    let linear = matches!(
        spec.baseline_hyper,
        SurvivalMarginalSlopeBaselineHyperSpec::Linear { .. }
    );
    if !linear || spec.timewiggle_block.is_some() || marginal_design.intercept_range.is_empty() {
        return Ok(None);
    }
    let n = spec.age_exit.len();
    let on_weighted_rows = |value: &dyn Fn(f64) -> f64| {
        Array1::from_shape_fn(n, |i| {
            if spec.weights[i] > 0.0 { value(spec.age_exit[i]) } else { 0.0 }
        })
    };
    // Least squares of `t * D a = 1`, a unit slope in `log t`.
    let gram = time.design_derivative_exit.diag_xtw_x(&on_weighted_rows(&|t| t * t))?;
    let Ok(factor) = gram.cholesky(faer::Side::Lower) else {
        return Ok(None);
    };
    let rhs = time.design_derivative_exit.transpose_vector_multiply(&on_weighted_rows(&|t| t));
    let log_time = factor.solvevec(&rhs).mapv(|value| value.max(0.0));
    let offset = &time.offset_exit + &spec.marginal_offset;
    let Some((level, trend)) = log_normal_baseline(
        &offset,
        &time.design_exit.apply(&log_time),
        &time.derivative_offset_exit,
        &time.design_derivative_exit.apply(&log_time),
        &spec.event_target,
        &spec.weights,
    )?
    else {
        return Ok(None);
    };
    let mut marginal = Array1::<f64>::zeros(marginal_design.design.ncols());
    marginal[marginal_design.intercept_range.start] = level;
    Ok(Some([log_time * trend, marginal]))
}

/// The minimum in `(level, trend)` of the right-censored negative log likelihood with the index
/// `offset + level + trend * u` and its time derivative `offset_rate + trend * u_rate`.
fn log_normal_baseline(
    offset: &Array1<f64>,
    u: &Array1<f64>,
    offset_rate: &Array1<f64>,
    u_rate: &Array1<f64>,
    event: &Array1<f64>,
    weights: &Array1<f64>,
) -> Result<Option<(f64, f64)>, String> {
    let rows: Vec<usize> = (0..u.len()).filter(|&i| weights[i] > 0.0).collect();
    // The level falls without end when there is no event. The trend rises without end when all
    // events share one time and no censored row is later: the index is then zero at the events.
    let range = |of: f64| {
        rows.iter()
            .filter(|&&i| event[i] == of)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &i| (lo.min(u[i]), hi.max(u[i])))
    };
    let (first_event, last_event) = range(1.0);
    let no_event = first_event > last_event;
    let one_time_after_all = first_event == last_event && range(0.0).1 <= last_event;
    if no_event || one_time_after_all {
        return Ok(None);
    }
    let objective = |level: f64, trend: f64| -> f64 {
        rows.iter()
            .map(|&i| {
                let q = offset[i] + level + trend * u[i];
                let rate = offset_rate[i] + trend * u_rate[i];
                let event_term = if event[i] > 0.0 { 0.5 * q * q - rate.ln() } else { 0.0 };
                let censored = 1.0 - event[i];
                let censored_term =
                    if censored > 0.0 { -crate::probability::normal_logcdf(-q) } else { 0.0 };
                weights[i] * (event[i] * event_term + censored * censored_term)
            })
            .sum()
    };
    let total_weight: f64 = rows.iter().map(|&i| weights[i]).sum();
    let (mut level, mut trend) = (0.0_f64, 1.0_f64);
    let mut value = objective(level, trend);
    loop {
        let (mut g, mut h) = ([0.0_f64; 2], [0.0_f64; 3]);
        for &i in &rows {
            let q = offset[i] + level + trend * u[i];
            let (k1, k2, _, _) =
                signed_probit_neglog_derivatives_up_to_fourth(-q, weights[i] * (1.0 - event[i]))?;
            let event_weight = weights[i] * event[i];
            let (slope, curvature) = (event_weight * q - k1, event_weight + k2);
            let rate_share = u_rate[i] / (offset_rate[i] + trend * u_rate[i]);
            g[0] += slope;
            g[1] += slope * u[i] - event_weight * rate_share;
            h[0] += curvature;
            h[1] += curvature * u[i];
            h[2] += curvature * u[i] * u[i] + event_weight * rate_share * rate_share;
        }
        let determinant = h[0] * h[2] - h[1] * h[1];
        let step = [
            (h[1] * g[1] - h[2] * g[0]) / determinant,
            (h[1] * g[0] - h[0] * g[1]) / determinant,
        ];
        let decrease = -(step[0] * g[0] + step[1] * g[1]);
        if !(determinant > 0.0 && value.is_finite() && decrease.is_finite()) {
            return Ok(None);
        }
        // What the step can still win is below the rounding of the sum it is read from.
        if decrease <= f64::EPSILON * (value.abs() + total_weight) {
            return Ok(Some((level, trend)));
        }
        let mut length = 1.0_f64;
        loop {
            let trial = (level + length * step[0], trend + length * step[1]);
            if trial == (level, trend) {
                return Ok(Some(trial));
            }
            let reached = if trial.1 > 0.0 { objective(trial.0, trial.1) } else { f64::INFINITY };
            if reached <= value - opt::constants::ARMIJO_C1 * length * decrease {
                (level, trend) = trial;
                value = reached;
                break;
            }
            length *= opt::constants::BACKTRACK_CONTRACTION;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows of `log_normal_baseline` for exit times under a block that reproduces `log t`.
    fn baseline(times: &[f64], events: &[f64]) -> Option<(f64, f64)> {
        let t = Array1::from(times.to_vec());
        let zero = Array1::<f64>::zeros(t.len());
        let event = Array1::from(events.to_vec());
        let one = Array1::<f64>::ones(t.len());
        log_normal_baseline(&zero, &t.mapv(f64::ln), &zero, &t.mapv(f64::recip), &event, &one)
            .expect("finite rows")
    }

    /// Without censoring the minimum is the normal fit of the log times.
    #[test]
    fn the_uncensored_baseline_is_the_normal_fit_of_the_log_times() {
        let times = [42.0_f64, 55.0, 61.0, 63.0, 70.0, 88.0];
        let logs = times.map(f64::ln);
        let mean = logs.iter().sum::<f64>() / 6.0;
        let sd = (logs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 6.0).sqrt();
        let (level, trend) = baseline(&times, &[1.0; 6]).expect("a minimum");
        assert!((trend - 1.0 / sd).abs() < 1e-6 / sd, "{trend} against {}", 1.0 / sd);
        assert!((level + mean / sd).abs() < 1e-6 * mean / sd, "{level} against {}", -mean / sd);
    }

    /// A censored row lowers the hazard at every age, so it lowers the index at its own.
    #[test]
    fn a_censored_row_lowers_the_index_at_its_own_time() {
        let times = [42.0_f64, 55.0, 61.0, 63.0, 70.0, 88.0, 66.0];
        let at = |(level, trend): (f64, f64)| level + trend * 66.0_f64.ln();
        let all = at(baseline(&times[..6], &[1.0; 6]).expect("a minimum"));
        let with = at(baseline(&times, &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]).expect("a minimum"));
        assert!(with < all, "{with} against {all}");
    }

    /// No event leaves the level without a lower limit, and events at one time after every
    /// censoring leave the trend without an upper one.
    #[test]
    fn data_without_a_minimum_have_no_baseline() {
        assert_eq!(baseline(&[42.0, 55.0, 61.0], &[0.0; 3]), None);
        assert_eq!(baseline(&[42.0, 55.0, 61.0, 61.0], &[0.0, 0.0, 1.0, 1.0]), None);
    }
}

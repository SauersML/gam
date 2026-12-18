//! Whether a smoothing parameter has run out along a tail, measured (#2337, #2299).
//!
//! Some smoothing parameters have no interior optimum. A penalty on wiggles wants `λ → ∞` where
//! the data show none, and one on a null space wants `λ → 0` so as not to shrink a real signal.
//! The criterion keeps falling all the way there, so its slope passes no fixed bound, although the
//! fitted model stopped moving long ago.
//!
//! Towards either end the criterion follows an exponential law. For `ρ → +∞`
//!
//! ```text
//!     ∂V/∂ρ = −c·e^{−ρ},    c > 0,
//! ```
//!
//! and mirrored for `ρ → −∞`. Two things follow.
//!
//! * `ĉ = ∓e^{±ρ}·∂V/∂ρ` can be read off every probe. On the tail it is constant up to
//!   `O(e^{∓ρ})`, so its differences from probe to probe shrink geometrically towards the end. One
//!   probe never shows a tail; several whose constants settle do (`settle_tail_constant`).
//! * What is left of the criterion on the way to the end is the integral of the law,
//!   `c·e^{∓ρ} = |∂V/∂ρ|`. The caller compares it with what the criterion resolves.
//!
//! Every band is derived at its probe and none is chosen (#3565): a slope carries the rounding
//! bound `ε` of its own formation (`outer_coordinate_bands`), and `ĉ` carries `e^{±ρ}·ε`. A slope
//! within `ε` has no sign, which is the whole band of noise beside the end.
//!
//! The coefficients settle with the criterion. Their moves from probe to probe shrink by a ratio
//! `q < 1`, so what is left of their way is `‖Δβ_last‖·q/(1 − q)`, without a fit of the limit.

/// The fewest probes that can show a tail: three give two differences of the constant, and so how
/// fast they shrink.
pub(crate) const MIN_TAIL_SAMPLES: usize = 3;

/// Which rail a coordinate is approaching.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AsymptoteSide {
    /// `ρ → +∞` (e.g. a bending penalty driving `λ → ∞`). Descent direction
    /// `−∂V/∂ρ > 0`, so `∂V/∂ρ < 0`.
    Upper,
    /// `ρ → −∞` (e.g. a null-space shrinkage penalty driving `λ → 0`). Descent
    /// direction `−∂V/∂ρ < 0`, so `∂V/∂ρ > 0`.
    Lower,
}

impl AsymptoteSide {
    /// The pencil constant `ĉ = ∓ e^{±ρ} · grad` for this rail. Positive on a
    /// genuine tail (`grad = ∓c e^{∓ρ}` ⇒ `ĉ = c > 0`).
    pub fn tail_constant(self, rho: f64, grad: f64) -> f64 {
        match self {
            // ĉ = −e^{+ρ}·grad, grad = −c e^{−ρ} ⇒ ĉ = c.
            AsymptoteSide::Upper => -rho.exp() * grad,
            // ĉ = +e^{−ρ}·grad, grad = +c e^{+ρ} ⇒ ĉ = c.
            AsymptoteSide::Lower => (-rho).exp() * grad,
        }
    }

    /// The criterion improvement still available by running from `rho` to this
    /// rail on a tail with pencil constant `constant`: the tail-law integral
    /// `∫ |∂V/∂ρ| = constant·e^{∓ρ}`.
    pub(crate) fn value_gap(self, rho: f64, constant: f64) -> f64 {
        match self {
            AsymptoteSide::Upper => constant * (-rho).exp(),
            AsymptoteSide::Lower => constant * rho.exp(),
        }
    }
}

/// One probe of a coordinate's tail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AsymptoteSample {
    pub(crate) rho: f64,
    /// `∂V/∂ρ` there.
    pub(crate) grad: f64,
    /// The bound on the rounding of `grad`.
    pub(crate) grad_band: f64,
    /// The coefficients' move `‖β_k − β_{k−1}‖` since the probe before; `0.0` where none was seen.
    pub(crate) coef_step_norm: f64,
}

/// A tail that the probes show.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MeasuredTail {
    /// The constant `ĉ` of the probe nearest the end.
    pub(crate) tail_constant: f64,
    /// `|c − tail_constant|` is at most this for the tail's own constant `c`.
    pub(crate) extrapolation_radius: f64,
    /// The bound on the rounding of the slope nearest the end.
    pub(crate) gradient_band: f64,
    /// At most this is left of the criterion between the fit and the end,
    /// `(tail_constant + extrapolation_radius)·e^{∓ρ̂}`.
    pub(crate) value_gap: f64,
    /// At most this is left of the coefficients' way.
    pub(crate) estimand_travel_bound: f64,
}

/// A settled pencil constant: the tail's limit constant `c` lies within
/// `radius` of `limit`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TailSettlement {
    /// The rail-most observed constant.
    pub(crate) limit: f64,
    /// `|c − limit| ≤ radius` for the limit constant `c`.
    pub(crate) radius: f64,
}

/// Bound the limit of a sequence of pencil constants from its own differences.
///
/// `constants[i]` are equally spaced probes ordered from the interior toward
/// the rail, each resolved to `± bands[i]`. Past the leading term the tail law
/// is `ĉ(ρ) = c + a·e^{∓ρ} + …`, so on the tail the successive differences
/// `D_i = ĉ_{i+1} − ĉ_i` contract geometrically toward the rail. Each
/// difference is known to the interval `|D_i| ∈ [lo_i, hi_i]` with
/// `lo_i = max(|D_i| − (β_i + β_{i+1}), 0)` and `hi_i = |D_i| + β_i + β_{i+1}`.
///
/// * A difference that is resolvably LARGER than the one before it
///   (`lo_{i+1} ≥ hi_i > 0`) is growth toward the rail — the noise-dominated
///   band beside it or a curved region — and the window does not settle.
/// * When no difference is resolved at all, the constants agree within their
///   bands and `radius` is the widest observed disagreement plus the rail-most
///   band.
/// * Otherwise the contraction ratio is bounded above by
///   `r = max_i hi_{i+1}/lo_i` over the resolved differences that have a
///   successor. `r < 1` sums the remaining series:
///   `|c − ĉ_last| ≤ hi_last·r/(1 − r) + β_last`. `r ≥ 1` does not settle.
pub(crate) fn settle_tail_constant(
    constants: &[f64],
    bands: &[f64],
) -> Result<TailSettlement, String> {
    let m = constants.len();
    if m < MIN_TAIL_SAMPLES || bands.len() != m {
        return Err(format!(
            "settlement needs at least {MIN_TAIL_SAMPLES} banded constants, got {m} constants \
             and {} bands",
            bands.len()
        ));
    }
    if constants.iter().any(|c| !c.is_finite())
        || bands.iter().any(|b| !(b.is_finite() && *b >= 0.0))
    {
        return Err("pencil constant or its band is not finite".to_string());
    }
    let limit = constants[m - 1];
    let limit_band = bands[m - 1];
    let steps: Vec<(f64, f64)> = (0..m - 1)
        .map(|i| {
            let difference = (constants[i + 1] - constants[i]).abs();
            let band = bands[i] + bands[i + 1];
            ((difference - band).max(0.0), difference + band)
        })
        .collect();
    for (i, pair) in steps.windows(2).enumerate() {
        let (_, hi_here) = pair[0];
        let (lo_next, _) = pair[1];
        if lo_next > 0.0 && lo_next >= hi_here {
            return Err(format!(
                "pencil constant not settling: its step {} toward the rail is at least \
                 {lo_next:.3e}, after a step of at most {hi_here:.3e}",
                i + 1
            ));
        }
    }
    if steps.iter().all(|&(lo, _)| lo == 0.0) {
        let spread = constants
            .iter()
            .zip(bands)
            .map(|(&c, &b)| (c - limit).abs() + b)
            .fold(0.0_f64, f64::max);
        return Ok(TailSettlement {
            limit,
            radius: spread + limit_band,
        });
    }
    let ratio = steps
        .windows(2)
        .filter(|pair| pair[0].0 > 0.0)
        .map(|pair| pair[1].1 / pair[0].0)
        .fold(None, |acc: Option<f64>, r| Some(acc.map_or(r, |q| q.max(r))));
    let Some(ratio) = ratio else {
        return Err(
            "pencil constant not settling: only its rail-most step is resolved, so its \
             contraction is unobserved"
                .to_string(),
        );
    };
    if !(ratio < 1.0) {
        return Err(format!(
            "pencil constant not settling: its steps are not contracting (ratio bound \
             {ratio:.3e} ≥ 1)"
        ));
    }
    let (_, hi_last) = steps[m - 2];
    Ok(TailSettlement {
        limit,
        radius: hi_last * ratio / (1.0 - ratio) + limit_band,
    })
}

/// The tail that `samples` show, which run from the interior towards `side`'s end, for a fit at
/// `rho_hat`; or why they show none. Every slope has to be resolved and to fall towards the end,
/// the constant has to settle resolvably above zero, and the coefficients' moves have to shrink.
pub(crate) fn assess_coordinate(
    samples: &[AsymptoteSample],
    side: AsymptoteSide,
    rho_hat: f64,
) -> Result<MeasuredTail, String> {
    let Some(last) = samples.last().filter(|_| samples.len() >= MIN_TAIL_SAMPLES) else {
        return Err(format!(
            "too few samples to confirm a tail: {} < {MIN_TAIL_SAMPLES}",
            samples.len()
        ));
    };
    let mut constants = Vec::with_capacity(samples.len());
    let mut bands = Vec::with_capacity(samples.len());
    for s in samples {
        if !(s.grad.is_finite() && s.grad_band.is_finite() && s.grad_band >= 0.0)
            || s.grad.abs() <= s.grad_band
        {
            return Err(format!(
                "gradient {:.3e} at ρ={:.3} within its rounding band {:.3e}",
                s.grad, s.rho, s.grad_band
            ));
        }
        let constant = side.tail_constant(s.rho, s.grad);
        if !(constant > 0.0) {
            return Err(format!(
                "pencil constant ĉ={constant:.3e} at ρ={:.3} is not positive for the {side:?} \
                 rail (not a single tail)",
                s.rho
            ));
        }
        constants.push(constant);
        bands.push(side.tail_constant(s.rho, s.grad_band).abs());
    }
    let TailSettlement { limit, radius } = settle_tail_constant(&constants, &bands)?;
    if !(limit - radius > 0.0) {
        return Err(format!(
            "settled pencil constant ĉ={limit:.3e} ± {radius:.3e} is not resolvably positive"
        ));
    }
    let mut moves = samples.iter().rev().map(|s| s.coef_step_norm);
    let mut moved = || moves.find(|&step| step.is_finite() && step > 0.0);
    let (last_move, before) = (moved(), moved());
    let contracting = last_move.zip(before).map(|(last, before)| (last, last / before));
    let Some((last_move, q)) = contracting.filter(|&(_, q)| q < 1.0) else {
        return Err(
            "coefficient moves not geometrically contracting (estimand not settling)".to_string()
        );
    };
    Ok(MeasuredTail {
        tail_constant: limit,
        extrapolation_radius: radius,
        gradient_band: last.grad_band,
        value_gap: side.value_gap(rho_hat, limit + radius),
        estimand_travel_bound: last_move * q / (1.0 - q),
    })
}

#[cfg(test)]
mod asymptote_certificate_tests {
    use super::*;
    use AsymptoteSide::{Lower, Upper};

    /// Slopes at each `rho` on the way to `side` of a tail with the constant `constant(rho)`, each
    /// known to one part in 1e12. The coefficients settle with it.
    fn window(
        side: AsymptoteSide,
        rhos: &[f64],
        constant: impl Fn(f64) -> f64,
    ) -> Vec<AsymptoteSample> {
        let sample = |&rho: &f64| {
            let (left, sign) = match side {
                Upper => ((-rho).exp(), -1.0),
                Lower => (rho.exp(), 1.0),
            };
            let grad = sign * constant(rho) * left;
            let (grad_band, coef_step_norm) = (1.0e-12 * grad.abs(), 1.0e-3 * left);
            AsymptoteSample { rho, grad, grad_band, coef_step_norm }
        };
        rhos.iter().map(sample).collect()
    }

    /// What the slopes in `window` show for a fit at the last of them.
    fn tail(window: &[AsymptoteSample], side: AsymptoteSide) -> Result<MeasuredTail, String> {
        assess_coordinate(window, side, window.last().expect("a slope").rho)
    }

    /// Three steps and more show the constant of a tail at either end. What is left of the
    /// criterion is the last slope, and what is left of the coefficients' way the sum of a
    /// geometric series.
    #[test]
    fn a_tail_shows_its_constant_and_what_is_left() {
        for (side, start, step, constant) in [(Lower, -7.0, -0.5, 6723.0), (Upper, 8.0, 0.5, 42.0)]
        {
            let rhos: Vec<f64> = (0..8).map(|k| start + step * f64::from(k)).collect();
            let window = window(side, &rhos, |_| constant);
            let last = window[7];
            let MeasuredTail {
                tail_constant,
                extrapolation_radius,
                gradient_band,
                value_gap,
                estimand_travel_bound,
            } = tail(&window, side).expect("an exact tail is one");
            assert_eq!(gradient_band, last.grad_band);
            assert!((tail_constant / constant - 1.0).abs() < 1.0e-9, "{tail_constant}");
            assert!((tail_constant - constant).abs() <= extrapolation_radius);
            let slope = last.grad.abs();
            assert!((slope..=slope * (1.0 + 1.0e-9)).contains(&value_gap), "{value_gap}, {slope}");
            let shrinks = (-0.5_f64).exp();
            let travel = last.coef_step_norm * shrinks / (1.0 - shrinks);
            assert!((estimand_travel_bound / travel - 1.0).abs() < 1.0e-9);
        }
    }

    /// In other units of the criterion a tail is the same tail.
    #[test]
    fn a_tail_has_no_unit() {
        let rhos = [-7.0, -7.5, -8.0, -8.5];
        for unit in [1.0, 1.0e-9, 1.0e6] {
            let window = window(Lower, &rhos, |_| unit * 6723.0);
            let left = unit * 6723.0 * (-8.5_f64).exp();
            let found = tail(&window, Lower).expect("a tail");
            let constant = found.tail_constant;
            assert!((constant / unit / 6723.0 - 1.0).abs() < 1.0e-12, "{unit}: {constant}");
            assert!((found.value_gap / left - 1.0).abs() < 1.0e-9, "{unit}: {found:?}");
        }
    }

    #[test]
    fn what_shows_no_tail_says_why() {
        let drifts = window(Lower, &[-9.0, -9.5, -10.0, -10.5], |rho| match rho {
            -9.0 => 6723.0,
            -9.5 => 6731.0,
            -10.0 => 9111.0,
            _ => 4200.0,
        });
        let few = window(Lower, &[-7.0, -7.5], |_| 6723.0);
        // A slope smaller than its error has no sign.
        let unknown = [1.0, 1.1, 1.2, 1.3].map(|rho| {
            let (grad, grad_band, coef_step_norm) = (1.0e-12, 1.0e-10, 1.0e-9);
            AsymptoteSample { rho, grad, grad_band, coef_step_norm }
        });
        for (window, why) in
            [(drifts, "settling"), (few, "too few samples"), (unknown.to_vec(), "rounding band")]
        {
            let reason = tail(&window, Lower).expect_err("no tail");
            assert!(reason.contains(why), "{why}: {reason}");
        }
    }

    /// Slopes of a real fit from differences of its criterion, right to one part in 2,000. From 14
    /// to 24 they show the constant 6723. From 28 on they are noise.
    #[test]
    fn a_measured_tail_is_told_from_noise() {
        let measured = |slopes: &[(f64, f64, f64)]| {
            let sample = |&(rho, grad, coef_step_norm): &(f64, f64, f64)| {
                let grad_band = 5.0e-4 * grad.abs();
                AsymptoteSample { rho, grad, grad_band, coef_step_norm }
            };
            tail(&slopes.iter().map(sample).collect::<Vec<_>>(), Upper)
        };
        let found = measured(&[
            (14.0, -5.589576e-3, 6.196e-5),
            (16.0, -7.565987e-4, 8.398e-6),
            (18.0, -1.023966e-4, 1.137e-6),
            (20.0, -1.385843e-5, 1.539e-7),
            (22.0, -1.874980e-6, 2.082e-8),
            (24.0, -2.538059e-7, 2.818e-9),
        ])
        .expect("a tail");
        assert!((found.tail_constant - 6723.0).abs() <= found.extrapolation_radius, "{found:?}");
        let noise = measured(&[
            (28.0, -4.547474e-9, 1.0e-11),
            (30.0, -8.526513e-10, 1.0e-11),
            (32.0, 1.421085e-10, 1.0e-11),
        ]);
        assert!(noise.is_err(), "{noise:?}");
    }

    /// The next term of a tail, `d exp(-rho)` beside the constant, is within the stated distance
    /// from the limit, and that is no larger than it has to be.
    #[test]
    fn the_distance_from_the_limit_covers_the_next_term() {
        let next = |rho: f64| 400.0 * (-rho).exp();
        let constants = [7.0, 8.0, 9.0].map(|rho| 7.1 + next(rho));
        let settled = settle_tail_constant(&constants, &[1.0e-12; 3]).expect("it settles");
        assert_eq!(settled.limit, constants[2]);
        assert!((settled.limit - 7.1).abs() <= settled.radius, "{}", settled.radius);
        assert!(settled.radius <= next(9.0) * (1.0 + 1.0e-6), "{}", settled.radius);
    }
}

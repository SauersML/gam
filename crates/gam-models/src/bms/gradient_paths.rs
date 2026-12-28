use super::*;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_math::jet_scalar::SymmetricQuadraticCoefficients;
use gam_math::probability::{normal_logcdf_derivatives, normal_logcdf_derivatives_through_fifth};
use gam_row_macros::row_program;

/// `seed` with one more point beyond each end, half an interquartile range away and never closer than
/// `0.5`, so that the knots of a deviation reach past the points it is seeded at.
pub fn padded_deviation_seed(seed: &Array1<f64>) -> Array1<f64> {
    let mut sorted = seed.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let n = sorted.len();
    if n < 4 {
        return seed.clone();
    }
    let pad = 0.5 * (sorted[3 * n / 4] - sorted[n / 4]).max(1.0);

    let mut out = seed.to_vec();
    out.push(sorted[0] - pad);
    out.push(sorted[n - 1] + pad);
    Array1::from_vec(out)
}

/// A threshold on the latent score with every weighted success on one side and every weighted failure on
/// the other, ties at the threshold allowed (quasi-complete separation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PooledScoreSeparation {
    pub(super) threshold: f64,
    pub(super) positive_above_threshold: bool,
}

/// Why the pooled probit pilot has no pair to return.
#[derive(Clone, Debug)]
pub(super) enum PooledPilotRefusal {
    /// `z` separates the outcomes, so the unpenalized pooled likelihood has no
    /// finite mode (#3217).
    Separated(PooledScoreSeparation),
    /// The data or the solve refused, in the text of its contract.
    Refused(String),
}

impl std::fmt::Display for PooledPilotRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Separated(PooledScoreSeparation {
                threshold,
                positive_above_threshold,
            }) => {
                let side = if *positive_above_threshold { "above" } else { "below" };
                write!(
                    f,
                    "pooled bernoulli-marginal-slope pilot: the latent score z separates the \
                     outcomes, every success lying {side} {threshold:e}, so the pooled probit \
                     likelihood has no finite mode"
                )
            }
            Self::Refused(reason) => f.write_str(reason),
        }
    }
}

impl From<String> for PooledPilotRefusal {
    fn from(reason: String) -> Self {
        Self::Refused(reason)
    }
}

/// The threshold on `z` that separates the weighted outcomes, if one does.
///
/// `Σ −wᵢ log Φ(sᵢ(a + b·zᵢ))`, `sᵢ = 2yᵢ − 1`, has no finite mode exactly when some `(a, b) ≠ 0` has
/// `sᵢ(a + b·zᵢ) ≥ 0` on every weighted row and `> 0` on one: it falls along that ray for ever. With both
/// outcomes weighted, `b = 0` can't, and `b = ±1` does when the failures' largest `z` is at most the
/// successes' smallest (or the reverse) and `z` is not constant. The comparison is exact.
fn pooled_score_separation(
    y: &Array1<f64>,
    z: &Array1<f64>,
    weights: &Array1<f64>,
) -> Option<PooledScoreSeparation> {
    let mut success = (f64::INFINITY, f64::NEG_INFINITY);
    let mut failure = (f64::INFINITY, f64::NEG_INFINITY);
    for ((&yi, &zi), &wi) in y.iter().zip(z.iter()).zip(weights.iter()) {
        if wi == 0.0 {
            continue;
        }
        // The side the objective's sign `s = 2y − 1` puts the row on.
        let range = if 2.0 * yi - 1.0 > 0.0 {
            &mut success
        } else {
            &mut failure
        };
        range.0 = range.0.min(zi);
        range.1 = range.1.max(zi);
    }
    if success.0.min(failure.0) == success.1.max(failure.1) {
        return None;
    }
    let between = |low: f64, high: f64| low + 0.5 * (high - low);
    if failure.1 <= success.0 {
        Some(PooledScoreSeparation {
            threshold: between(failure.1, success.0),
            positive_above_threshold: true,
        })
    } else if success.1 <= failure.0 {
        Some(PooledScoreSeparation {
            threshold: between(success.1, failure.0),
            positive_above_threshold: false,
        })
    } else {
        None
    }
}

/// The pooled probit pilot (intercept, slope): the mode of the likelihood or, on a Jeffreys-armed fit, of
/// the posterior under the prior `|I(a, b)|^½` of the same model.
///
/// The prior's density vanishes along every ray, so the armed mode is finite also where `z` separates the
/// outcomes. The unarmed pilot refuses such a `z` with its threshold, and that is the evidence that arms
/// the fit (#3217).
///
/// No budget of steps: it ends when the gradient lies inside its rounding band, or when no step along the
/// descent direction lowers the objective by more than the bands of its two evaluations. The unarmed
/// direction is Newton's on the convex likelihood, whose information may have rank one (a Moore–Penrose
/// step then moves only where the data inform). The armed one is the scoring step of the expected
/// information, which is positive definite wherever the prior is proper.
pub(super) fn pooled_probit_baseline(
    y: &Array1<f64>,
    z: &Array1<f64>,
    weights: &Array1<f64>,
    jeffreys_armed: bool,
) -> Result<(f64, f64), PooledPilotRefusal> {
    if y.len() != z.len() || y.len() != weights.len() {
        return Err(format!(
            "pooled bernoulli-marginal-slope pilot length mismatch: y={}, z={}, weights={}",
            y.len(),
            z.len(),
            weights.len()
        )
        .into());
    }
    let weight_sum = weights.iter().copied().sum::<f64>();
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return Err(
            "pooled bernoulli-marginal-slope pilot requires positive finite total weight"
                .to_string()
                .into(),
        );
    }
    let prevalence = y
        .iter()
        .zip(weights.iter())
        .map(|(&yi, &wi)| yi * wi)
        .sum::<f64>()
        / weight_sum;
    // At a prevalence of 0 or 1 the likelihood has no finite mode, and a clamped one would seed a mode
    // that is not there.
    if !(prevalence > 0.0 && prevalence < 1.0) {
        return Err(format!(
            "pooled bernoulli-marginal-slope pilot requires both outcomes to carry weight; \
             the weighted prevalence is {prevalence}"
        )
        .into());
    }
    if !jeffreys_armed && let Some(separation) = pooled_score_separation(y, z, weights) {
        return Err(PooledPilotRefusal::Separated(separation));
    }
    let z_mean = z
        .iter()
        .zip(weights.iter())
        .map(|(&zi, &wi)| zi * wi)
        .sum::<f64>()
        / weight_sum;
    let z_var = z
        .iter()
        .zip(weights.iter())
        .map(|(&zi, &wi)| wi * (zi - z_mean) * (zi - z_mean))
        .sum::<f64>()
        / weight_sum;
    let yz_cov = y
        .iter()
        .zip(z.iter())
        .zip(weights.iter())
        .map(|((&yi, &zi), &wi)| wi * (yi - prevalence) * (zi - z_mean))
        .sum::<f64>()
        / weight_sum;
    let mut beta0 = standard_normal_quantile(prevalence).map_err(|e| {
        format!("failed to initialize pooled bernoulli-marginal-slope pilot intercept: {e}")
    })?;
    // A spread inside the rounding band `γ_{n+1}·max|z|` of the mean gives no slope to regress on.
    let z_magnitude = z.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let mut beta1 = if z_var.sqrt()
        > gam_linalg::roundoff::accumulation_growth(z.len() + 1) * z_magnitude
    {
        yz_cov / z_var
    } else {
        0.0
    };

    // `γ_{n+k}` for a sum over the `n` rows of terms formed by `k` rounded
    // operations after the log-CDF jet.
    let growth = |formation: usize| gam_linalg::roundoff::accumulation_growth(y.len() + formation);

    // The objective, its gradient and the descent metric at one iterate, with their rounding bands. The
    // metric is divided by its largest diagonal `scale`, which leaves the step as it is: along a separating
    // direction the raw entries decay until their products underflow. Every scaled entry is in [-1, 1].
    struct PooledProbitEval {
        obj: f64,
        obj_band: f64,
        g0: f64,
        g0_band: f64,
        g1: f64,
        g1_band: f64,
        scale: f64,
        m00: f64,
        m01: f64,
        m01_abs: f64,
        m11: f64,
    }
    // The determinant of a scaled 2×2 metric and its rounding band: from the sums behind the entries, their
    // division, the two products and the subtraction.
    let determinant = |m00: f64, m01: f64, m01_abs: f64, m11: f64| {
        let det = m00 * m11 - m01 * m01;
        let band = growth(4) * 2.0 * (m00 * m11 + m01.abs() * m01_abs)
            + gam_linalg::roundoff::accumulation_growth(3) * (m00 * m11 + m01 * m01);
        (det, band)
    };
    // Unarmed: the negative log-likelihood. Its terms and those of its information are not negative (`log Φ`
    // is concave), so they are their own absolute sums, except in the mixed entry, which follows `z`.
    let likelihood_eval = |intercept: f64, slope: f64| -> Option<PooledProbitEval> {
        let (mut obj, mut g0, mut g0_abs, mut g1, mut g1_abs) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut h00, mut h01, mut h01_abs, mut h11) = (0.0, 0.0, 0.0, 0.0);
        for ((&yi, &zi), &wi) in y.iter().zip(z.iter()).zip(weights.iter()) {
            if wi == 0.0 {
                continue;
            }
            let s = 2.0 * yi - 1.0;
            let probit = normal_logcdf_derivatives(s * (intercept + slope * zi));
            let g_eta = -wi * s * probit[1];
            let h_eta = -wi * probit[2];
            obj -= wi * probit[0];
            g0 += g_eta;
            g0_abs += g_eta.abs();
            g1 += g_eta * zi;
            g1_abs += (g_eta * zi).abs();
            h00 += h_eta;
            h01 += h_eta * zi;
            h01_abs += (h_eta * zi).abs();
            h11 += h_eta * zi * zi;
        }
        let scale = f64::max(h00, h11);
        Some(PooledProbitEval {
            obj,
            obj_band: growth(1) * obj,
            g0,
            g0_band: growth(2) * g0_abs,
            g1,
            g1_band: growth(3) * g1_abs,
            scale,
            m00: h00 / scale,
            m01: h01 / scale,
            m01_abs: h01_abs / scale,
            m11: h11 / scale,
        })
    };
    // Armed: less `½ log|I|`, with `I = Σ wᵢ ω(ηᵢ) xᵢxᵢᵀ`, `xᵢ = (1, zᵢ)`. `ω = φ²/(Φ(1−Φ)) = λ(η)·λ(−η)`
    // with `λ = (log Φ)'`, from the log-CDF jet at `±η`, so that no tail probability is formed, and
    // `∂_k ½ log|I| = ½ Σ wᵢ ω'(ηᵢ) x_ik hᵢ`, `hᵢ = xᵢᵀ I⁻¹ xᵢ`. `None` where `I` is singular to its
    // rounding band: the objective is `+∞` there.
    let jeffreys_eval = |intercept: f64, slope: f64| -> Option<PooledProbitEval> {
        let (mut nll, mut g0, mut g0_abs, mut g1, mut g1_abs) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut i00, mut i01, mut i01_abs, mut i11) = (0.0, 0.0, 0.0, 0.0);
        for ((&yi, &zi), &wi) in y.iter().zip(z.iter()).zip(weights.iter()) {
            if wi == 0.0 {
                continue;
            }
            let s = 2.0 * yi - 1.0;
            let eta = intercept + slope * zi;
            let probit = normal_logcdf_derivatives(s * eta);
            let g_eta = -wi * s * probit[1];
            nll -= wi * probit[0];
            g0 += g_eta;
            g0_abs += g_eta.abs();
            g1 += g_eta * zi;
            g1_abs += (g_eta * zi).abs();
            let omega = wi
                * normal_logcdf_derivatives(eta)[1]
                * normal_logcdf_derivatives(-eta)[1];
            i00 += omega;
            i01 += omega * zi;
            i01_abs += (omega * zi).abs();
            i11 += omega * zi * zi;
        }
        let scale = f64::max(i00, i11);
        if !(scale > 0.0) {
            return None;
        }
        let (m00, m01, m01_abs, m11) = (i00 / scale, i01 / scale, i01_abs / scale, i11 / scale);
        let (det, det_band) = determinant(m00, m01, m01_abs, m11);
        if !(det > det_band) {
            return None;
        }
        // `½ ∂_k log|I|`; each `hᵢ` also carries the relative band of the determinant.
        let (mut a0, mut a0_abs, mut a1, mut a1_abs) = (0.0, 0.0, 0.0, 0.0);
        for (&zi, &wi) in z.iter().zip(weights.iter()) {
            if wi == 0.0 {
                continue;
            }
            let eta = intercept + slope * zi;
            let plus = normal_logcdf_derivatives(eta);
            let minus = normal_logcdf_derivatives(-eta);
            let omega_prime = plus[2] * minus[1] - plus[1] * minus[2];
            let leverage = (m11 - 2.0 * m01 * zi + m00 * zi * zi) / (det * scale);
            let term = 0.5 * wi * omega_prime * leverage;
            a0 += term;
            a0_abs += term.abs();
            a1 += term * zi;
            a1_abs += (term * zi).abs();
        }
        let prior_band = det_band / det;
        let half_log_det = 0.5 * (det.ln() + 2.0 * scale.ln());
        Some(PooledProbitEval {
            obj: nll - half_log_det,
            obj_band: growth(1) * nll
                + 0.5 * prior_band
                + gam_linalg::roundoff::accumulation_growth(3) * half_log_det.abs(),
            g0: g0 - a0,
            g0_band: growth(2) * g0_abs + (growth(12) + prior_band) * a0_abs,
            g1: g1 - a1,
            g1_band: growth(3) * g1_abs + (growth(13) + prior_band) * a1_abs,
            scale,
            m00,
            m01,
            m01_abs,
            m11,
        })
    };
    let evaluate = |intercept: f64, slope: f64| {
        if jeffreys_armed {
            jeffreys_eval(intercept, slope)
        } else {
            likelihood_eval(intercept, slope)
        }
    };

    // The step `M⁻¹g` and its decrement `gᵀM⁻¹g ≥ 0`, both on the scaled metric. A metric whose determinant
    // lies inside its rounding band has rank one, `trace·vvᵀ` with `v` its dominant column normalised, and
    // gets its Moore–Penrose solve and no ridge. The armed one never does: its evaluation refused it.
    let descent_step = |e: &PooledProbitEval| -> Result<(f64, f64, f64), PooledPilotRefusal> {
        if e.scale == 0.0 {
            return Err(
                "pooled bernoulli-marginal-slope pilot: every row's probit density underflows, \
                 so the pooled information is zero and no Newton direction exists"
                    .to_string()
                    .into(),
            );
        }
        let (h00, h01, h11) = (e.m00, e.m01, e.m11);
        let (g0, g1) = (e.g0 / e.scale, e.g1 / e.scale);
        let (det, det_band) = determinant(h00, h01, e.m01_abs, h11);
        let (step0, step1) = if det > det_band {
            ((h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det)
        } else {
            let trace = h00 + h11;
            let (c0, c1) = if h00 >= h11 { (h00, h01) } else { (h01, h11) };
            let norm = c0.hypot(c1);
            let (v0, v1) = (c0 / norm, c1 / norm);
            let along = (v0 * g0 + v1 * g1) / trace;
            (along * v0, along * v1)
        };
        if !(step0.is_finite() && step1.is_finite()) {
            return Err("pooled bernoulli-marginal-slope pilot Newton step is not finite"
                .to_string()
                .into());
        }
        Ok((step0, step1, e.g0 * step0 + e.g1 * step1))
    };

    loop {
        let Some(e) = evaluate(beta0, beta1) else {
            return Err(format!(
                "pooled bernoulli-marginal-slope Jeffreys pilot: the pooled expected \
                 information is singular at (intercept {beta0:e}, slope {beta1:e}), so the \
                 Jeffreys prior is improper there"
            )
            .into());
        };
        if !(e.obj.is_finite() && e.g0.is_finite() && e.g1.is_finite()) {
            return Err(
                "pooled bernoulli-marginal-slope pilot produced non-finite objective or gradient"
                    .to_string()
                    .into(),
            );
        }
        if e.g0.abs() <= e.g0_band && e.g1.abs() <= e.g1_band {
            break;
        }
        let (step0, step1, decrement) = descent_step(&e)?;
        // Halve until a trial lowers the objective by more than the bands of the two evaluations, or, not
        // raising it, lowers the decrement `gᵀM⁻¹g`: near the mode the change of the objective is below its
        // resolution and that of the gradient is not. No iterate comes back, since the objective never rises
        // and a level run lowers the decrement at every step. One that no length improves is the minimum to
        // working precision.
        let mut length = 1.0_f64;
        let accepted = loop {
            let cand0 = beta0 - length * step0;
            let cand1 = beta1 - length * step1;
            if cand0.to_bits() == beta0.to_bits() && cand1.to_bits() == beta1.to_bits() {
                break None;
            }
            if let Some(cand) = evaluate(cand0, cand1)
                && cand.obj.is_finite()
                && cand.g0.is_finite()
                && cand.g1.is_finite()
            {
                let band = e.obj_band + cand.obj_band;
                if e.obj - cand.obj > band {
                    break Some((cand0, cand1));
                }
                if cand.obj <= e.obj
                    && let Ok((_, _, cand_decrement)) = descent_step(&cand)
                    && cand_decrement < decrement
                {
                    break Some((cand0, cand1));
                }
            }
            length *= 0.5;
        };
        match accepted {
            Some(next) => (beta0, beta1) = next,
            None => break,
        }
    }
    Ok((beta0 / (1.0 + beta1 * beta1).sqrt(), beta1))
}

/// The probit's row weights in the Hessian at `eta`: `sample_weights[i] · φ(η_i)² / (μ_i·(1−μ_i))`.
///
/// A flexible block has to be orthogonal to the parametric anchors in **this** metric, the one the joint
/// Hessian has. Orthogonal in the sample weights alone, it leaves a direction that is nearly null in the
/// Hessian; REML can shrink its eigenvalue by the smoothing parameter of the block, and β runs away along
/// it.
pub(super) fn pilot_irls_hessian_row_metric_at_eta(
    eta_pilot: &Array1<f64>,
    sample_weights: &Array1<f64>,
) -> Array1<f64> {
    let n = eta_pilot.len();
    let mut w = Array1::<f64>::zeros(n);
    for i in 0..n {
        let eta = eta_pilot[i];
        // `V = Φ(η)·Φ(−η)` from both tails has no cancellation `1 − μ`. Past |η| ≈ 38.6 `phi` underflows,
        // and `V` a little later: such a row has no curvature, and its weight is zero.
        let phi = normal_pdf(eta);
        let var = normal_cdf(eta) * normal_cdf(-eta);
        w[i] = if phi > 0.0 && var > 0.0 {
            sample_weights[i] * (phi * phi) / var
        } else {
            0.0
        };
    }
    w
}

/// The linear predictor of the rigid pooled-probit pilot, row by row, at which the metric for the score
/// warp's orthogonalisation is taken. The warp's basis stands at `z`, which no β moves.
pub(super) fn rigid_pooled_probit_pilot_eta(
    base_link: &InverseLink,
    z: &Array1<f64>,
    marginal_offset: &Array1<f64>,
    slope_offset: &Array1<f64>,
    baseline_marginal: f64,
    baseline_slope: f64,
    probit_scale: f64,
) -> Result<Array1<f64>, String> {
    let n = z.len();
    let mut out = Array1::<f64>::zeros(n);
    for i in 0..n {
        let a_pre = baseline_marginal + marginal_offset[i];
        let b_pre = baseline_slope + slope_offset[i];
        let q_marg = bernoulli_marginal_link_map(base_link, a_pre)
            .map_err(|e| format!("rigid_pooled_probit_pilot_eta marginal link map: {e}"))?
            .q;
        out[i] = rigid_observed_eta(q_marg, b_pre, z[i], probit_scale);
    }
    Ok(out)
}

/// The four derivatives of [`signed_probit_neglog_unary_stack`], for callers that must refuse a
/// margin outside the domain.
///
/// `+inf` is the saturated zero tail and is allowed. `-inf` and `NaN` on a row of nonzero weight are
/// refused, where the stack carries them on: a caller without a check of its own would erase
/// curvature or a domain error.
pub(crate) fn signed_probit_neglog_derivatives_up_to_fourth(
    signed_margin: f64,
    weight: f64,
) -> Result<(f64, f64, f64, f64), String> {
    if weight != 0.0 && !(signed_margin.is_finite() || signed_margin == f64::INFINITY) {
        return Err(format!(
            "non-finite signed margin in exact probit derivative helper: {signed_margin}"
        ));
    }
    let [_, k1, k2, k3, k4] = signed_probit_neglog_unary_stack(signed_margin, weight);
    Ok((k1, k2, k3, k4))
}

/// `[-w·logΦ(m), w·k1, w·k2, w·k3, w·k4]`, the negative log of the signed probit and its derivatives as
/// [`Tower4::compose_unary`] takes them, from one evaluation of the tail (`normal_logcdf_derivatives`).
///
/// `+∞` is the saturated zero tail. At `−∞` a positive weight has the exact limit `[+∞, −∞, +w, −0, −0]`,
/// and a negative one reverses the signs. `NaN` passes through unless `weight == 0`.
#[inline]
pub(crate) fn signed_probit_neglog_unary_stack(signed_margin: f64, weight: f64) -> [f64; 5] {
    if weight == 0.0 || signed_margin == f64::INFINITY {
        return [0.0; 5];
    }
    if signed_margin.is_nan() {
        return [f64::NAN; 5];
    }
    let d = normal_logcdf_derivatives(signed_margin);
    [
        -weight * d[0],
        -weight * d[1],
        -weight * d[2],
        -weight * d[3],
        -weight * d[4],
    ]
}

/// The OBSERVED slope `b = s·g`, linear in `g` as in the survival family: see
/// `survival::marginal_slope::row_math::rigid_observed_slope` for why it is no exponential (gam#2764).
/// Here the latent axis is `N(0,1)`, so there is no scale of `z` to be invariant to, and a penalty on
/// `log b` would only lose the sign.
#[inline]
pub(super) fn rigid_observed_slope(slope: f64, probit_scale: f64) -> f64 {
    probit_scale * slope
}

#[inline]
pub(super) fn rigid_observed_scale(slope: f64, probit_scale: f64) -> f64 {
    let observed_slope = rigid_observed_slope(slope, probit_scale);
    (1.0 + observed_slope * observed_slope).sqrt()
}

#[inline]
pub(super) fn rigid_intercept_from_marginal(
    marginal_eta: f64,
    slope: f64,
    probit_scale: f64,
) -> f64 {
    marginal_eta * rigid_observed_scale(slope, probit_scale)
}

#[inline]
pub(super) fn rigid_prescale_intercept_from_marginal(
    marginal_eta: f64,
    slope: f64,
    probit_scale: f64,
) -> f64 {
    rigid_intercept_from_marginal(marginal_eta, slope, probit_scale) / probit_scale
}

#[inline]
pub(super) fn rigid_prescale_intercept_derivative_abs(
    marginal_eta: f64,
    slope: f64,
    probit_scale: f64,
) -> f64 {
    let c = rigid_observed_scale(slope, probit_scale);
    let unit = crate::latent_anchor::CalibrationUnit::new(marginal_eta);
    probit_scale * unit.density(marginal_eta) / c
}

#[inline]
pub(super) fn rigid_observed_eta(marginal_eta: f64, slope: f64, z: f64, probit_scale: f64) -> f64 {
    marginal_slope_standard_normal_scalar_eta(marginal_eta, slope, z, probit_scale)
}

#[inline]
pub(super) fn marginal_slope_standard_normal_scalar_eta(
    q: f64,
    slope: f64,
    z: f64,
    probit_scale: f64,
) -> f64 {
    let observed_slope = rigid_observed_slope(slope, probit_scale);
    q * (1.0 + observed_slope * observed_slope).sqrt() + observed_slope * z
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarginalSlopeCovarianceShape {
    Diagonal,
    Full,
    LowRank,
}

#[derive(Clone, Debug, PartialEq)]
enum MarginalSlopeCovarianceStorage {
    Diagonal {
        covariance: Array1<f64>,
    },
    Full {
        covariance: Array2<f64>,
        /// Row-oriented factor `B` with `Σ = BᵀB`.
        square_root_factor: Array2<f64>,
    },
    /// Low-rank factor `L` with `Σ = LLᵀ`.
    LowRank {
        factor: Array2<f64>,
    },
}

/// The covariance of the scores, checked when it is made and never again.
///
/// A diagonal one is its entries. A full one keeps a square root from its eigenvalues, so that every
/// quadratic form is a sum of squares and needs no tolerance. `1ᵀΣ1`, for a slope that the scores share, is
/// kept too.
#[derive(Clone, Debug)]
pub struct MarginalSlopeCovariance {
    storage: MarginalSlopeCovarianceStorage,
    ones_quadratic_form: f64,
}

impl PartialEq for MarginalSlopeCovariance {
    fn eq(&self, other: &Self) -> bool {
        self.storage == other.storage
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MarginalSlopeCovarianceRef<'a> {
    Diagonal(&'a Array1<f64>),
    Full(&'a Array2<f64>),
    LowRank(&'a Array2<f64>),
}

impl MarginalSlopeCovariance {
    pub fn diagonal(covariance: Array1<f64>) -> Result<Self, String> {
        if covariance.is_empty() {
            return Err("marginal-slope diagonal covariance is empty".to_string());
        }
        let mut ones_quadratic_form = 0.0;
        for (axis, &value) in covariance.iter().enumerate() {
            if !(value.is_finite() && value >= 0.0) {
                return Err(format!(
                    "marginal-slope diagonal covariance entry {axis} must be finite and non-negative, got {value}"
                ));
            }
            ones_quadratic_form += value;
        }
        if !ones_quadratic_form.is_finite() {
            return Err("marginal-slope diagonal covariance geometry overflowed".to_string());
        }
        Ok(Self {
            storage: MarginalSlopeCovarianceStorage::Diagonal { covariance },
            ones_quadratic_form,
        })
    }

    pub fn full(covariance: Array2<f64>) -> Result<Self, String> {
        if covariance.nrows() == 0 || covariance.nrows() != covariance.ncols() {
            return Err(format!(
                "marginal-slope full covariance must be non-empty and square, got {}x{}",
                covariance.nrows(),
                covariance.ncols(),
            ));
        }
        for ((row, column), &value) in covariance.indexed_iter() {
            if !value.is_finite() {
                return Err(format!(
                    "marginal-slope full covariance entry ({row},{column}) is non-finite"
                ));
            }
        }
        for row in 0..covariance.nrows() {
            for column in (row + 1)..covariance.ncols() {
                if covariance[[row, column]] != covariance[[column, row]] {
                    return Err(format!(
                        "marginal-slope full covariance must be exactly symmetric at ({row},{column}): upper={}, lower={}",
                        covariance[[row, column]],
                        covariance[[column, row]],
                    ));
                }
            }
        }
        let (eigenvalues, eigenvectors) = covariance.eigh(faer::Side::Lower).map_err(|error| {
            format!("marginal-slope covariance eigendecomposition failed: {error}")
        })?;
        let dimension = covariance.nrows();
        // Collinear scores are an expected input, and their spectrum has EXACT ZEROS. An eigensolver
        // returns them with either sign, anywhere in `±p(k)·ε·max|λ̂|`; decided against zero, a valid
        // covariance would be refused depending on the host. So it is decided against a band,
        // `128·k·ε·max|λ̂|`. That is wider than `gam_linalg::roundoff::symmetric_spectrum_rounding_band`
        // (`k·ε·max|λ̂|`) only because `conditional_score_covariance` floors its innovation at the same
        // number (#4000).
        let spectral_magnitude = eigenvalues
            .iter()
            .fold(0.0_f64, |magnitude, &value| magnitude.max(value.abs()));
        let psd_roundoff = 128.0 * dimension as f64 * f64::EPSILON * spectral_magnitude;
        let mut square_root_factor = Array2::<f64>::zeros((dimension, dimension));
        for (eigen_axis, &eigenvalue) in eigenvalues.iter().enumerate() {
            if !eigenvalue.is_finite() || eigenvalue < -psd_roundoff {
                return Err(format!(
                    "marginal-slope full covariance must be positive semidefinite; eigenvalue {eigen_axis} is {eigenvalue} (admissible eigensolver band -{psd_roundoff:.3e})"
                ));
            }
            // Inside the band an eigenvalue is zero. The root of a tiny negative one is NaN.
            let scale = eigenvalue.max(0.0).sqrt();
            for axis in 0..dimension {
                square_root_factor[[eigen_axis, axis]] = scale * eigenvectors[[axis, eigen_axis]];
            }
        }
        let mut ones_quadratic_form = 0.0;
        for factor_row in square_root_factor.rows() {
            let projection = factor_row.sum();
            ones_quadratic_form += projection * projection;
        }
        if !ones_quadratic_form.is_finite() {
            return Err("marginal-slope full covariance geometry overflowed".to_string());
        }
        Ok(Self {
            storage: MarginalSlopeCovarianceStorage::Full {
                covariance,
                square_root_factor,
            },
            ones_quadratic_form,
        })
    }

    pub fn low_rank(factor: Array2<f64>) -> Result<Self, String> {
        if factor.nrows() == 0 {
            return Err("marginal-slope low-rank covariance factor has zero rows".to_string());
        }
        for ((row, column), &value) in factor.indexed_iter() {
            if !value.is_finite() {
                return Err(format!(
                    "marginal-slope low-rank covariance factor entry ({row},{column}) is non-finite"
                ));
            }
        }
        let mut ones_quadratic_form = 0.0;
        for factor_column in factor.columns() {
            let projection = factor_column.sum();
            ones_quadratic_form += projection * projection;
        }
        if !ones_quadratic_form.is_finite() {
            return Err("marginal-slope low-rank covariance geometry overflowed".to_string());
        }
        Ok(Self {
            storage: MarginalSlopeCovarianceStorage::LowRank { factor },
            ones_quadratic_form,
        })
    }

    pub fn to_dense(&self) -> Array2<f64> {
        match &self.storage {
            MarginalSlopeCovarianceStorage::Diagonal { covariance, .. } => {
                Array2::from_diag(covariance)
            }
            MarginalSlopeCovarianceStorage::Full { covariance, .. } => covariance.clone(),
            MarginalSlopeCovarianceStorage::LowRank { factor } => factor.dot(&factor.t()),
        }
    }

    pub fn shape(&self) -> MarginalSlopeCovarianceShape {
        match &self.storage {
            MarginalSlopeCovarianceStorage::Diagonal { .. } => {
                MarginalSlopeCovarianceShape::Diagonal
            }
            MarginalSlopeCovarianceStorage::Full { .. } => MarginalSlopeCovarianceShape::Full,
            MarginalSlopeCovarianceStorage::LowRank { .. } => MarginalSlopeCovarianceShape::LowRank,
        }
    }

    pub fn dim(&self) -> usize {
        match &self.storage {
            MarginalSlopeCovarianceStorage::Diagonal { covariance, .. } => covariance.len(),
            MarginalSlopeCovarianceStorage::Full { covariance, .. } => covariance.nrows(),
            MarginalSlopeCovarianceStorage::LowRank { factor } => factor.nrows(),
        }
    }

    pub fn ones_quadratic_form(&self) -> f64 {
        self.ones_quadratic_form
    }

    pub(crate) fn representation(&self) -> MarginalSlopeCovarianceRef<'_> {
        match &self.storage {
            MarginalSlopeCovarianceStorage::Diagonal { covariance, .. } => {
                MarginalSlopeCovarianceRef::Diagonal(covariance)
            }
            MarginalSlopeCovarianceStorage::Full { covariance, .. } => {
                MarginalSlopeCovarianceRef::Full(covariance)
            }
            MarginalSlopeCovarianceStorage::LowRank { factor } => {
                MarginalSlopeCovarianceRef::LowRank(factor)
            }
        }
    }

    #[inline(always)]
    pub(crate) fn quadratic_form_unchecked(&self, vector: &[f64]) -> f64 {
        <Self as SymmetricQuadraticCoefficients>::quadratic_value(self, vector, |value| *value)
    }

    pub fn quadratic_form(&self, vector: &[f64]) -> Result<f64, String> {
        if vector.len() != self.dim() {
            return Err(format!(
                "marginal-slope covariance dimension mismatch: vector={}, covariance={}",
                vector.len(),
                self.dim()
            ));
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err("marginal-slope covariance vector contains non-finite values".to_string());
        }
        let value = self.quadratic_form_unchecked(vector);
        if !value.is_finite() {
            return Err(format!(
                "marginal-slope covariance quadratic form is non-finite: {value}"
            ));
        }
        Ok(value)
    }
}

enum VectorSupport {
    Zero,
    Singleton { axis: usize, value: f64 },
    Multiple,
}

#[inline(always)]
fn vector_support(input: &[f64]) -> VectorSupport {
    let mut singleton = None;
    for (axis, &value) in input.iter().enumerate() {
        if value == 0.0 {
            continue;
        }
        if singleton.is_some() {
            return VectorSupport::Multiple;
        }
        singleton = Some((axis, value));
    }
    match singleton {
        None => VectorSupport::Zero,
        Some((axis, value)) => VectorSupport::Singleton { axis, value },
    }
}

impl SymmetricQuadraticCoefficients for MarginalSlopeCovariance {
    fn dimension(&self) -> usize {
        self.dim()
    }

    fn multiply(&self, input: &[f64], output: &mut [f64]) {
        assert_eq!(input.len(), self.dim());
        assert_eq!(output.len(), self.dim());
        match self.representation() {
            MarginalSlopeCovarianceRef::Diagonal(diagonal) => {
                for axis in 0..input.len() {
                    output[axis] = diagonal[axis] * input[axis];
                }
            }
            MarginalSlopeCovarianceRef::Full(matrix) => {
                match vector_support(input) {
                    VectorSupport::Zero => {
                        output.fill(0.0);
                        return;
                    }
                    VectorSupport::Singleton { axis, value } => {
                        for row in 0..input.len() {
                            output[row] = matrix[[row, axis]] * value;
                        }
                        return;
                    }
                    VectorSupport::Multiple => {}
                }
                for row in 0..input.len() {
                    let mut value = 0.0;
                    for column in 0..input.len() {
                        value += matrix[[row, column]] * input[column];
                    }
                    output[row] = value;
                }
            }
            MarginalSlopeCovarianceRef::LowRank(factor) => {
                output.fill(0.0);
                match vector_support(input) {
                    VectorSupport::Zero => return,
                    VectorSupport::Singleton { axis, value } => {
                        for rank in 0..factor.ncols() {
                            let projection = factor[[axis, rank]] * value;
                            for row in 0..input.len() {
                                output[row] += factor[[row, rank]] * projection;
                            }
                        }
                        return;
                    }
                    VectorSupport::Multiple => {}
                }
                for rank in 0..factor.ncols() {
                    let mut projection = 0.0;
                    for row in 0..input.len() {
                        projection += factor[[row, rank]] * input[row];
                    }
                    for row in 0..input.len() {
                        output[row] += factor[[row, rank]] * projection;
                    }
                }
            }
        }
    }

    fn coefficient(&self, row: usize, column: usize) -> f64 {
        match self.representation() {
            MarginalSlopeCovarianceRef::Diagonal(diagonal) => {
                if row == column {
                    diagonal[row]
                } else {
                    0.0
                }
            }
            MarginalSlopeCovarianceRef::Full(matrix) => matrix[[row, column]],
            MarginalSlopeCovarianceRef::LowRank(factor) => {
                let mut value = 0.0;
                for rank in 0..factor.ncols() {
                    value += factor[[row, rank]] * factor[[column, rank]];
                }
                value
            }
        }
    }

    fn quadratic_value<T, F>(&self, input: &[T], value: F) -> f64
    where
        F: Fn(&T) -> f64,
    {
        assert_eq!(input.len(), self.dim());
        match &self.storage {
            MarginalSlopeCovarianceStorage::Diagonal { covariance } => input
                .iter()
                .zip(covariance)
                .map(|(input, &covariance)| {
                    let input = value(input);
                    covariance * input * input
                })
                .sum(),
            MarginalSlopeCovarianceStorage::Full {
                square_root_factor, ..
            } => {
                let mut total = 0.0;
                for factor_row in square_root_factor.rows() {
                    let mut projection = 0.0;
                    for axis in 0..input.len() {
                        projection += factor_row[axis] * value(&input[axis]);
                    }
                    total += projection * projection;
                }
                total
            }
            MarginalSlopeCovarianceStorage::LowRank { factor } => {
                // x' Sigma x = ||L' x||^2, in O(KR) and without the matrix.
                let mut total = 0.0;
                for rank in 0..factor.ncols() {
                    let mut projection = 0.0;
                    for row in 0..input.len() {
                        projection += factor[[row, rank]] * value(&input[row]);
                    }
                    total += projection * projection;
                }
                total
            }
        }
    }
}

/// The weighted covariance of the scores, pooled over the rows.
///
/// It enters the marginal-slope identity. For `z | a ~ N(0, Σ(a))` and the index
/// `η = c(a) q(t, a) + r(a)' z`, the target is `E_z[Φ(−η) | a] = Φ(−q(t, a))`. `X = r' z` is `N(0, v)` with
/// `v = r' Σ r`, so for an independent `E ~ N(0, 1)`
///
/// ```text
///   E[Φ(−(c q + X))] = P(E + X ≤ −c q) = Φ(−c q / √(1 + v)),
/// ```
///
/// and the target holds for every `q` exactly when `c(a) = √(1 + r(a)' Σ(a) r(a))`. `probit_scale` takes
/// the slope surface to `r(a)`. One score of variance 1 gives `√(1 + r²)`.
pub fn marginal_slope_covariance_from_scores(
    scores: ArrayView2<'_, f64>,
    weights: &Array1<f64>,
) -> Result<MarginalSlopeCovariance, String> {
    let (n, k) = scores.dim();
    if k == 0 {
        return Err("marginal-slope score matrix must have at least one column".to_string());
    }
    if weights.len() != n {
        return Err(format!(
            "marginal-slope covariance weight length mismatch: weights={}, rows={n}",
            weights.len()
        ));
    }
    let total_weight = weights.iter().copied().sum::<f64>();
    if !(total_weight.is_finite() && total_weight > 0.0) {
        return Err("marginal-slope covariance needs positive finite total weight".to_string());
    }
    let mut mean = Array1::<f64>::zeros(k);
    for i in 0..n {
        let weight = weights[i];
        if !(weight.is_finite() && weight >= 0.0) {
            return Err(format!(
                "marginal-slope covariance weight {i} must be finite and non-negative, got {weight}"
            ));
        }
        for j in 0..k {
            let score = scores[[i, j]];
            if !score.is_finite() {
                return Err(format!(
                    "marginal-slope covariance score ({i},{j}) is non-finite"
                ));
            }
            mean[j] += weight * score;
        }
    }
    mean.mapv_inplace(|value| value / total_weight);

    let mut cov = Array2::<f64>::zeros((k, k));
    for i in 0..n {
        let weight = weights[i];
        for a in 0..k {
            let da = scores[[i, a]] - mean[a];
            for b in 0..=a {
                let value = weight * da * (scores[[i, b]] - mean[b]) / total_weight;
                cov[[a, b]] += value;
                if a != b {
                    cov[[b, a]] += value;
                }
            }
        }
    }

    // Only an exactly diagonal matrix may drop its other entries.
    let is_diagonal = (0..k).all(|row| ((row + 1)..k).all(|column| cov[[row, column]] == 0.0));
    if is_diagonal {
        MarginalSlopeCovariance::diagonal(cov.diag().to_owned())
    } else {
        MarginalSlopeCovariance::full(cov)
    }
}

/// The intercept `a(q, g)` under an empirical law: the root of `Σᵢ wᵢ Φ(a + s·g·zᵢ) = Φ(q)`.
///
/// [`crate::latent_anchor::solve_anchor`] solves `Σᵢ wᵢ Φ(−(a + s·g·zᵢ)) = Φ(−q)` on the log of the smaller
/// tail. It reads the index `q` and never a probability, so every finite `q` has a root (gam#2978).
pub(crate) fn empirical_intercept(
    q: f64,
    slope: f64,
    probit_scale: f64,
    nodes: &[f64],
    weights: &[f64],
) -> Result<f64, String> {
    let grid = crate::latent_anchor::AnchorGridOwned::new(nodes.to_vec(), weights.to_vec());
    crate::latent_anchor::solve_anchor(q, rigid_observed_slope(slope, probit_scale), grid.view())
}

#[inline]
pub(super) fn rigid_standard_normal_neglog_only(
    q: f64,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<f64, String> {
    let s = 2.0 * y - 1.0;
    let eta = marginal_slope_standard_normal_scalar_eta(q, g, z, probit_scale);
    let m = s * eta;
    let (logcdf, _) = signed_probit_logcdf_and_mills_ratio(m);
    if !logcdf.is_finite() {
        return Err(format!(
            "rigid probit neglog_only: non-finite log Φ at q={q}, g={g}, z={z}, y={y}"
        ));
    }
    Ok(-w * logcdf)
}

#[inline(always)]
fn rigid_observed_scale_stack(observed_slope: f64) -> [f64; 5] {
    let scale = (1.0 + observed_slope * observed_slope).sqrt();
    let inverse = scale.recip();
    let inverse_squared = inverse * inverse;
    let inverse_cubed = inverse_squared * inverse;
    let inverse_fifth = inverse_cubed * inverse_squared;
    let inverse_seventh = inverse_fifth * inverse_squared;
    [
        scale,
        observed_slope * inverse,
        inverse_cubed,
        -3.0 * observed_slope * inverse_fifth,
        (12.0 * observed_slope * observed_slope - 3.0) * inverse_seventh,
    ]
}

row_program! {
    fn rigid_standard_normal_program(
        marginal_eta,
        slope;
        marginal_q,
        marginal_q1,
        marginal_q2,
        marginal_q3,
        marginal_q4,
        probit_scale,
        latent_score,
        outcome_sign: sign,
        weight
    )
    emit [generic, order2, full];
    leaves {
        // `[q, q1, q2, q3, q4]`, which the map's constructor evaluated at this `eta`.
        supplied_link => supplied,
        observed_scale => rigid_observed_scale_stack,
        signed_probit => signed_probit_neglog_unary_stack,
    }
    // Reported, because a caller has to refuse a margin that is NaN or `-inf`.
    witnesses [signed_margin];
    {
        let q = compose(
            supplied_link,
            marginal_eta,
            marginal_q,
            marginal_q1,
            marginal_q2,
            marginal_q3,
            marginal_q4
        );
        let observed_slope = scale(slope, probit_scale);
        let observed_scale_value = compose(observed_scale, observed_slope);
        let latent_index = add(
            mul(q, observed_scale_value),
            scale(observed_slope, latent_score)
        );
        let signed_margin = scale(latent_index, outcome_sign);
        return compose(signed_probit, signed_margin, weight);
    }
}

/// The negative log-likelihood of a rigid standard-normal row, written ONCE over [`JetScalar`] (#932):
/// `ℓ = −w·logΦ((2y−1)·η)`, `η = q(η_marg)·√(1+(s·g)²) + (s·g)·z`, in the primaries
/// `p = [marginal η, slope g]`. The value and every derivative come from this expression:
///
/// * [`Order2`](super::super::jet_scalar::Order2) gives `(v, g, H)`
///   ([`rigid_standard_normal_row_kernel`], the inner Newton path);
/// * [`OneSeed`](super::super::jet_scalar::OneSeed) the contracted third `Σ_c ℓ_{abc} dir_c`;
/// * [`TwoSeed`](super::super::jet_scalar::TwoSeed) the contracted fourth `Σ_{cd} ℓ_{abcd} u_c v_d`;
/// * [`Tower4`] every channel (`rigid_standard_normal_tower`).
///
/// The link's stack `[q, q1, q2, q3, q4]` and [`signed_probit_neglog_unary_stack`] are composed as they
/// are: their numerical care is written by hand, the combinatorics is the algebra's.
///
/// A margin that is NaN or `-inf` on a row of nonzero weight is an error. The probit stack carries the
/// first as `NaN` and the second as `+inf`, so the guard reads the row's VALUE. Reading the program's
/// `signed_margin` instead kept it live across the probit call, which cost a spill and a reload per row
/// and all of the 2% by which the kernel lost to the hand-written one.
#[inline]
pub(crate) fn rigid_standard_normal_row_nll_generic<S: gam_math::jet_scalar::JetScalar<2>>(
    p: &[S; 2],
    marginal: BernoulliMarginalLinkMap,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<S, String> {
    let outcome_sign = 2.0 * y - 1.0;
    let (nll, [_signed_margin]) = rigid_standard_normal_program(
        &p[0],
        &p[1],
        marginal.q,
        marginal.q1,
        marginal.q2,
        marginal.q3,
        marginal.q4,
        probit_scale,
        z,
        outcome_sign,
        w,
    );
    // Finite for every margin in the domain, `+inf` among them.
    if !nll.value().is_finite() {
        return Err(non_finite_signed_margin(
            marginal,
            g_value(p),
            z,
            y,
            w,
            probit_scale,
        ));
    }
    Ok(nll)
}

/// The slope primary's value, for the error path only.
#[cold]
#[inline(never)]
fn g_value<S: gam_math::jet_scalar::JetScalar<2>>(p: &[S; 2]) -> f64 {
    p[1].value()
}

/// Value, gradient and Hessian of one rigid standard-normal row.
///
/// `#[inline(always)]`: the body is straight-line code and one compare, called in the row loops. The
/// compiler left it out of line for its `Result` and its error path, and copied seven channels through the
/// stack per row; that was the 6% by which it lost to the hand-written kernel (`median_ratio = 0.937`,
/// fifteen paired repetitions). The error is made out of line for the same reason.
#[inline(always)]
pub(super) fn rigid_standard_normal_row_kernel(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<(f64, [f64; 2], [[f64; 2]; 2]), String> {
    let outcome_sign = 2.0 * y - 1.0;
    let (value, gradient, hessian, [_signed_margin]) = rigid_standard_normal_program_order2(
        marginal.eta_value(),
        g,
        marginal.q,
        marginal.q1,
        marginal.q2,
        marginal.q3,
        marginal.q4,
        probit_scale,
        z,
        outcome_sign,
        w,
    );
    // The value and not the witness: see the generic kernel.
    if !value.is_finite() {
        return Err(non_finite_signed_margin(marginal, g, z, y, w, probit_scale));
    }
    Ok((value, gradient, hessian))
}

#[cold]
#[inline(never)]
fn non_finite_signed_margin(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> String {
    format!(
        "non-finite signed margin in rigid probit row NLL: marginal eta {} (q {}), slope {g}, \
         latent score {z}, outcome {y}, weight {w}, probit scale {probit_scale}",
        marginal.eta_value(),
        marginal.q
    )
}

/// `[∂²(log L)/∂q∂z, ∂²(log L)/∂g∂z]` of a rigid standard-normal row, in the primaries `q` (marginal η) and
/// `g` (slope), at the calibrated score `z = ζ`: the row's part in the Murphy–Topel correction (#1028).
/// The caller contracts it with the rows of the designs, `s_i = ∂score_β,i/∂ζ_i = J_iᵀ·(this)`.
///
/// SIGN (#1131). This is the mixed derivative of the LOG-LIKELIHOOD and not of `ℓ = −log L`, which the row
/// program evaluates. Then `G = Σ_i s_i·(∂ζ_i/∂θ₁)` and `Vb = H_β⁻¹` give
/// `∂β̂/∂θ₁ = −(∂²log L/∂β²)⁻¹·∂²(log L)/∂β∂θ₁ = +Vb·G`. The standard error `(Vb·G)V₁(Vb·G)ᵀ` does not see
/// the sign; whoever reads the sensitivity itself does.
///
/// `z` is a THIRD variable of the jet that gives value, gradient and Hessian, in
/// `η = q·c(g) + g·(s·z)`, `c(g) = √(1 + (s·g)²)`, and the two entries are read off its Hessian.
#[inline]
pub(super) fn rigid_standard_normal_mixed_z_sensitivity(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<[f64; 2], String> {
    // The axes are q (0), g (1) and z (2). Only `h[0][2]` and `h[1][2]` are read, so second order is enough
    // and the marginal link's third and fourth derivatives don't enter.
    use gam_math::jet_scalar::{JetField, JetScalar, Order2};
    let mut q = Order2::<3>::constant(marginal.q);
    q.g[0] = marginal.q1;
    q.h[0][0] = marginal.q2;
    let slope = Order2::<3>::variable(g, 1);
    let z_var = Order2::<3>::variable(z, 2);
    let observed_slope = slope * probit_scale;
    let c = (observed_slope * observed_slope + 1.0).sqrt();
    let eta = q * c + slope * (z_var * probit_scale);
    let signed = eta * (2.0 * y - 1.0);
    if !(signed.v.is_finite() || signed.v == f64::INFINITY) {
        return Err(format!(
            "rigid probit mixed-z sensitivity: non-finite signed margin {} at q={}, g={g}, z={z}, y={y}",
            signed.v, marginal.q
        ));
    }
    let stack = signed_probit_neglog_unary_stack(signed.v, w);
    if !stack[0].is_finite() {
        return Err(format!(
            "rigid probit mixed-z sensitivity: non-finite log Φ at q={}, g={g}, z={z}, y={y}",
            marginal.q
        ));
    }
    let tower = signed.compose_unary(stack);
    // From the negative log-likelihood to the log-likelihood (#1131, see above).
    let s_q = -tower.h[0][2];
    let s_g = -tower.h[1][2];
    if !(s_q.is_finite() && s_g.is_finite()) {
        return Err(format!(
            "rigid probit mixed-z sensitivity: non-finite ∂²(log L)/∂(q,g)∂z = [{s_q}, {s_g}] at q={}, g={g}, z={z}",
            marginal.q
        ));
    }
    Ok([s_q, s_g])
}

/// `S` (`n × p_β`) with the rows `s_i = ∂score_β,i/∂ζ_i` of the rigid standard-normal kernel, for the
/// Murphy–Topel correction (#1028):
///
/// ```text
///   s_i[marginal_range]  = (∂²(log L_i)/∂q∂ζ_i) · marginal_design.row(i)
///   s_i[slope_range]     = (∂²(log L_i)/∂g∂ζ_i) · slope_design.row(i)
/// ```
///
/// with the row's pair from [`rigid_standard_normal_mixed_z_sensitivity`], which also sets the sign.
///
/// `slope_design` MUST be the reduced design `G·T` that was fitted, and `p_beta` MUST be `p_marginal + r`.
/// A flexible model has further coordinates and its own channel (#2303).
pub(super) fn rigid_standard_normal_score_zeta_sensitivity(
    base_link: &InverseLink,
    marginal_eta: &Array1<f64>,
    slope_eta: &Array1<f64>,
    z: &Array1<f64>,
    y: &Array1<f64>,
    weights: &Array1<f64>,
    probit_scale: f64,
    marginal_design: ArrayView2<'_, f64>,
    slope_design: ArrayView2<'_, f64>,
    p_beta: usize,
) -> Result<Array2<f64>, String> {
    let n = marginal_eta.len();
    let p_m = marginal_design.ncols();
    let r = slope_design.ncols();
    if slope_eta.len() != n
        || z.len() != n
        || y.len() != n
        || weights.len() != n
        || marginal_design.nrows() != n
        || slope_design.nrows() != n
    {
        return Err(format!(
            "score_zeta_sensitivity row mismatch: marginal_eta={n}, slope_eta={}, z={}, y={}, \
             weights={}, marginal_design rows={}, slope_design rows={}",
            slope_eta.len(),
            z.len(),
            y.len(),
            weights.len(),
            marginal_design.nrows(),
            slope_design.nrows()
        ));
    }
    if p_m + r != p_beta {
        return Err(format!(
            "rigid score_zeta_sensitivity width mismatch: marginal({p_m}) + slope({r}) != p_beta({p_beta})"
        ));
    }
    let mut s = Array2::<f64>::zeros((n, p_beta));
    for i in 0..n {
        let marginal = bernoulli_marginal_link_map(base_link, marginal_eta[i])?;
        let [s_q, s_g] = rigid_standard_normal_mixed_z_sensitivity(
            marginal,
            slope_eta[i],
            z[i],
            y[i],
            weights[i],
            probit_scale,
        )?;
        if s_q != 0.0 {
            let m_row = marginal_design.row(i);
            for (j, &mij) in m_row.iter().enumerate() {
                s[[i, j]] = s_q * mij;
            }
        }
        if s_g != 0.0 {
            let g_row = slope_design.row(i);
            for (j, &gij) in g_row.iter().enumerate() {
                s[[i, p_m + j]] = s_g * gij;
            }
        }
    }
    Ok(s)
}

/// The full symmetric third derivatives of the row program, from its four distinct components.
#[inline]
pub(super) fn rigid_standard_normal_third_full(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<[[[f64; 2]; 2]; 2], String> {
    let outcome_sign = 2.0 * y - 1.0;
    let signed_margin =
        outcome_sign * marginal_slope_standard_normal_scalar_eta(marginal.q, g, z, probit_scale);
    // True for `+inf`, the certain outcome; false for `-inf` and for NaN.
    if !(signed_margin > f64::NEG_INFINITY) {
        return Err(format!(
            "non-finite signed margin in rigid probit row NLL: {signed_margin}"
        ));
    }
    Ok(rigid_standard_normal_program_third_full(
        marginal.eta_value(),
        g,
        marginal.q,
        marginal.q1,
        marginal.q2,
        marginal.q3,
        marginal.q4,
        probit_scale,
        z,
        outcome_sign,
        w,
    ))
}

/// `M[a][b] = Σ_c T[a][b][c] · d[c]` of a symmetric tensor, `d = (d_eta, d_g)`.
#[inline]
pub(super) fn contract_third_full(t: &[[[f64; 2]; 2]; 2], d_eta: f64, d_g: f64) -> [[f64; 2]; 2] {
    [
        [
            t[0][0][0] * d_eta + t[0][0][1] * d_g,
            t[0][1][0] * d_eta + t[0][1][1] * d_g,
        ],
        [
            t[1][0][0] * d_eta + t[1][0][1] * d_g,
            t[1][1][0] * d_eta + t[1][1][1] * d_g,
        ],
    ]
}

/// The full symmetric fourth derivatives of the row program, from its five distinct components.
#[inline]
pub(super) fn rigid_standard_normal_fourth_full(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<[[[[f64; 2]; 2]; 2]; 2], String> {
    let outcome_sign = 2.0 * y - 1.0;
    let signed_margin =
        outcome_sign * marginal_slope_standard_normal_scalar_eta(marginal.q, g, z, probit_scale);
    // True for `+inf`, the certain outcome; false for `-inf` and for NaN.
    if !(signed_margin > f64::NEG_INFINITY) {
        return Err(format!(
            "non-finite signed margin in rigid probit row NLL: {signed_margin}"
        ));
    }
    Ok(rigid_standard_normal_program_fourth_full(
        marginal.eta_value(),
        g,
        marginal.q,
        marginal.q1,
        marginal.q2,
        marginal.q3,
        marginal.q4,
        probit_scale,
        z,
        outcome_sign,
        w,
    ))
}

/// `M[a][b] = Σ_{c,d} T[a][b][c][d] · u[c] · v[d]` of a symmetric tensor.
#[inline]
pub(super) fn contract_fourth_full(
    t: &[[[[f64; 2]; 2]; 2]; 2],
    u_eta: f64,
    u_g: f64,
    v_eta: f64,
    v_g: f64,
) -> [[f64; 2]; 2] {
    let mut out = [[0.0; 2]; 2];
    for a in 0..2 {
        for b in 0..2 {
            let mut sum = 0.0;
            sum += t[a][b][0][0] * u_eta * v_eta;
            sum += t[a][b][0][1] * u_eta * v_g;
            sum += t[a][b][1][0] * u_g * v_eta;
            sum += t[a][b][1][1] * u_g * v_g;
            out[a][b] = sum;
        }
    }
    out
}

pub(crate) fn unary_derivatives_sqrt(x: f64) -> [f64; 5] {
    // One reciprocal `r = 1/√x`; every derivative is a power of it times a constant.
    let s = x.sqrt();
    let r = 1.0 / s;
    let r2 = r * r;
    let r3 = r2 * r;
    let r5 = r3 * r2;
    let r7 = r5 * r2;
    [s, 0.5 * r, -0.25 * r3, 0.375 * r5, -0.9375 * r7]
}

pub(crate) fn unary_derivatives_sqrt_through_fifth(x: f64) -> [f64; 6] {
    let [s, d1, d2, d3, d4] = unary_derivatives_sqrt(x);
    // For x^p, d5 = (p - 4) d4 / x. Both roots already carry r = 1/√x.
    let r = 2.0 * d1;
    [s, d1, d2, d3, d4, -3.5 * d4 * r * r]
}

/// `x^(-1/2)` and its derivatives through the 4th.
///
/// `c = √(1 + s²·V)` rescales the location index of the survival marginal slope so that the *marginal*
/// curve does not depend on the slope. `1/c` enters `dc/dt = s²·(dV/dt)/(2c)` when the slope moves along
/// follow-up (gam#2765, gam#2767). A leaf of its own, because `row_program!` has no division.
///
/// The argument is `1 + s²·V ≥ 1`, so there is no floor: a corrupted one gives a derivative that is not
/// finite, which the row program refuses.
pub(crate) fn unary_derivatives_inverse_sqrt(x: f64) -> [f64; 5] {
    // One reciprocal `r = 1/√x`; the stack is its odd powers.
    let s = x.sqrt();
    let r = 1.0 / s;
    let r2 = r * r;
    let r3 = r2 * r;
    let r5 = r3 * r2;
    let r7 = r5 * r2;
    let r9 = r7 * r2;
    [r, -0.5 * r3, 0.75 * r5, -1.875 * r7, 6.5625 * r9]
}

pub(crate) fn unary_derivatives_inverse_sqrt_through_fifth(x: f64) -> [f64; 6] {
    let [r, d1, d2, d3, d4] = unary_derivatives_inverse_sqrt(x);
    [r, d1, d2, d3, d4, -4.5 * d4 * r * r]
}

pub(crate) fn unary_derivatives_neglog_phi(x: f64, weight: f64) -> [f64; 5] {
    signed_probit_neglog_unary_stack(x, weight)
}

pub(crate) fn unary_derivatives_neglog_phi_through_fifth(x: f64, weight: f64) -> [f64; 6] {
    if weight == 0.0 || x == f64::INFINITY {
        return [0.0; 6];
    }
    if x.is_nan() {
        return [f64::NAN; 6];
    }
    normal_logcdf_derivatives_through_fifth(x).map(|d| -weight * d)
}

/// `log(x)` and its derivatives through the 4th, for `x > 0`.
///
/// No clamp: `x.max(1e-300)` would return the derivatives of no function, and hide a failure of the caller.
/// The survival kernels take the log of `q'(t)·√(1+b²)` only after `survival_derivative_guard`. For any
/// other `x` the result is `-inf` or `NaN`.
pub(crate) fn unary_derivatives_log(x: f64) -> [f64; 5] {
    // One reciprocal, then its powers.
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    [x.ln(), inv, -inv2, 2.0 * inv2 * inv, -6.0 * inv2 * inv2]
}

pub(crate) fn unary_derivatives_log_through_fifth(x: f64) -> [f64; 6] {
    let [value, d1, d2, d3, d4] = unary_derivatives_log(x);
    [value, d1, d2, d3, d4, -4.0 * d4 * d1]
}

/// Derivatives of log φ(x) = -½x² - ½ln(2π) through 4th order.
pub(crate) fn unary_derivatives_log_normal_pdf(x: f64) -> [f64; 5] {
    let c = 0.5 * (2.0 * std::f64::consts::PI).ln();
    [-0.5 * x * x - c, -x, -1.0, 0.0, 0.0]
}

pub(crate) fn unary_derivatives_log_normal_pdf_through_fifth(x: f64) -> [f64; 6] {
    let [value, d1, d2, d3, d4] = unary_derivatives_log_normal_pdf(x);
    [value, d1, d2, d3, d4, 0.0]
}

#[cfg(test)]
mod tests;

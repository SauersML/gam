use super::*;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_math::jet_scalar::SymmetricQuadraticCoefficients;
use gam_math::probability::normal_logcdf_derivatives;
use gam_row_macros::row_program;

pub fn padded_deviation_seed(seed: &Array1<f64>, min_iqr: f64, pad_fraction: f64) -> Array1<f64> {
    let mut sorted = seed.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    if sorted.len() < 4 {
        return seed.clone();
    }

    let n = sorted.len();
    let q1 = sorted[n / 4];
    let q3 = sorted[3 * n / 4];
    let iqr = (q3 - q1).max(min_iqr);
    let pad = pad_fraction * iqr;

    let mut out = seed.to_vec();
    out.push(sorted[0] - pad);
    out.push(sorted[n - 1] + pad);
    Array1::from_vec(out)
}

/// A threshold on the latent score that separates the binary outcomes: every
/// weighted success lies on one side of it and every weighted failure on the
/// other, ties at the threshold allowed (quasi-complete separation).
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
/// The pooled probit likelihood `Σ −wᵢ log Φ(sᵢ(a + b·zᵢ))`, `sᵢ = 2yᵢ − 1`,
/// has no finite mode exactly when some `(a, b) ≠ 0` has `sᵢ(a + b·zᵢ) ≥ 0` on
/// every weighted row and `> 0` on one: the objective then falls strictly along
/// that ray and never turns. With both outcomes weighted, `b = 0` admits no such
/// direction, and `b = ±1` does exactly when the failures' largest `z` is at most
/// the successes' smallest (or the reverse), with some row off the threshold,
/// i.e. `z` is not constant. The comparison is exact, so the certificate carries
/// no tolerance.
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

/// Pooled 2-parameter (intercept, slope) probit pilot, by descent on the
/// negative log-likelihood, or, on a Jeffreys-armed fit, on the negative log
/// posterior under the Jeffreys prior `|I(a, b)|^½` of the same pooled model.
///
/// The armed fit solves the Jeffreys-penalized objective, so its pilot is that
/// objective's pooled mode: the prior's density vanishes along every ray (the
/// expected information decays with the margins' probit densities), so the
/// mode is finite even where `z` separates the outcomes. The unarmed pilot
/// refuses such a `z` up front with its separating threshold, which is the
/// evidence that arms the fit (#3217).
///
/// Every exit is a statement of the arithmetic rather than a budget: the iterate
/// is stationary to its gradient's rounding band, or no representable step along
/// the descent direction lowers the objective by more than the rounding bands of
/// the two evaluations. The unarmed direction is Newton's on the convex
/// likelihood, whose information may be rank one (a Moore–Penrose step then
/// moves only along the direction the data inform); the armed direction is the
/// expected information's scoring step, a descent direction because that
/// information is positive definite wherever the prior is proper.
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
    // The pooled probit has a finite intercept only when both outcomes carry
    // weight the prevalence can resolve: at exactly 0 or 1 the likelihood has no
    // finite mode, and a clamped prevalence would seed a mode that is not there.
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
    // A `z` whose spread sits inside its mean's rounding band `γ_{n+1}·max|z|` has no
    // slope to regress on.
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

    // The objective, its gradient and the descent metric at one iterate, each
    // carried with the rounding band its exits compare against. The metric is
    // divided by its largest diagonal `scale`: the step is invariant to that
    // common scale, and along a separating direction the raw entries decay like
    // the margins' probit densities until their products are not representable.
    // PSD bounds `|m01|` by the largest diagonal, so every scaled entry is in [-1, 1].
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
    // The determinant of a scaled PSD 2×2 metric and its rounding band: what the
    // entries' accumulations and their division propagate into its two products,
    // plus their own rounding and the subtraction's.
    let determinant = |m00: f64, m01: f64, m01_abs: f64, m11: f64| {
        let det = m00 * m11 - m01 * m01;
        let band = growth(4) * 2.0 * (m00 * m11 + m01.abs() * m01_abs)
            + gam_linalg::roundoff::accumulation_growth(3) * (m00 * m11 + m01 * m01);
        (det, band)
    };
    // The unarmed evaluation: the negative log-likelihood, whose terms and whose
    // information's terms are non-negative (`−log Φ ≥ 0`, and `−∂² log Φ ≥ 0` by
    // log-concavity), so their absolute sums are their values, except the mixed
    // entry, whose sign follows `z`.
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
    // The armed evaluation: the negative log-likelihood less `½ log|I|`, with
    // `I = Σ wᵢ ω(ηᵢ) xᵢxᵢᵀ`, `xᵢ = (1, zᵢ)`, the pooled expected information.
    // `ω = φ²/(Φ(1−Φ)) = λ(η)·λ(−η)` with `λ = (log Φ)'`, formed from the log-CDF
    // jet at `±η` so no tail probability is formed, and `∂_k ½ log|I| =
    // ½ Σ wᵢ ω'(ηᵢ) x_ik hᵢ`, `hᵢ = xᵢᵀ I⁻¹ xᵢ`. `None` where `I` is singular
    // to its rounding band: the prior's density vanishes there, so the objective
    // is `+∞`, not a point the descent can stand on.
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
        // `½ ∂_k log|I|`, each term's `hᵢ` carrying the determinant's relative
        // band on top of its own formation.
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

    // The descent step `M⁻¹g` on the metric and its decrement `gᵀM⁻¹g ≥ 0`,
    // solved on the metric and the gradient divided by the metric's largest
    // diagonal (the step is invariant to that common scale; the raw products
    // are not representable). A metric whose determinant sits inside its
    // rounding band is rank one, `trace·vvᵀ` with `v` its dominant column
    // normalised, and the step is its Moore–Penrose solve rather than a ridged
    // one. The armed metric is never rank one here: its evaluation refused a
    // singular information.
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
        // Halve until a trial lowers the objective by more than the two evaluations'
        // rounding bands, or, not raising it, lowers the decrement `gᵀM⁻¹g`: near
        // the mode the objective's change is below its resolution while the
        // gradient's is not, so the gradient decides there. The objective never
        // rises, so no sequence of accepted steps returns to an iterate: one that
        // kept it level throughout would have lowered the decrement at every step.
        // An iterate no representable length improves by either is at its minimum
        // to working precision.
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

// Compute a non-degenerate pilot η for the link-deviation cross-block
// identifiability orthogonalisation.
//
// The rigid pooled probit pilot from `pooled_probit_baseline` is a scalar
// pair `(a₀, b₀)`, so the rigid observed-scale linear predictor
// `η_rigid[i] = a₀·√(1 + (s_f·b₀)²) + s_f·b₀·z[i]` is **exactly affine in z**
// when the per-row offsets are zero. A degree-3 I-spline of an affine
// function of `z` spans the same column space at training rows as a
// degree-3 I-spline of `z` directly, so evaluating the link-deviation basis
// at `η_rigid` and orthogonalising it against the score-warp basis (built
// on `z`) produces a structurally singular cross-Gram — the candidate is
// fully aliased even though at PIRLS time the link-deviation runtime is
// re-evaluated at the current β-dependent η which carries genuine PC / age
// structure that the score-warp cannot represent.
//
// One probit Gauss-Newton step from the rigid pilot, projected onto the
// full marginal design at the W-IRLS working response, picks up that PC /
// age structure cheaply (one `p_marg × p_marg` Cholesky plus a few matvecs
// — `<<1 s` at large scale because `p_marg` is `O(10²)` whereas the
// PIRLS dense Hessian build is `O(n·p²)` per cycle). The resulting
// `η_pilot[i]` has the same row-by-row variation pattern PIRLS will see at
// any non-degenerate β, so the orthogonalisation transform `T` drops only
// the directions that are aliased *across all* β, not those that are
// aliased only at the rigid (rank-1-in-z) pilot.
/// IRLS Hessian row metric for the probit-style data Hessian at a fixed
/// linear predictor `eta`: `w[i] = sample_weights[i] · φ(η_i)² / (μ_i·(1−μ_i))`.
///
/// This is the canonical row metric that the joint penalised Hessian sees
/// during PIRLS for a probit GLM (and the dominant term for
/// BernoulliMarginalSlope's data Hessian). Cross-block orthogonalisation
/// against parametric anchors must use **this** metric — not a uniform
/// W=spec.weights — for the joint Hessian to be block-orthogonal between
/// parametric and flex spans. With a uniform W the orthogonalisation only
/// kills the Euclidean alias; at PIRLS time `Aᵀ W_pirls C̃ ≠ 0` and the
/// joint Hessian carries a near-null direction along the W-metric alias,
/// which REML can drive to arbitrarily small eigenvalue by shrinking the
/// flex block's smoothing parameter — β then runs away along the alias
/// (the failure mode that manifests as `rho≈2.0`, constant `step_inf`,
/// and `beta_inf` growing without bound during PIRLS).
pub(super) fn pilot_irls_hessian_row_metric_at_eta(
    eta_pilot: &Array1<f64>,
    sample_weights: &Array1<f64>,
) -> Array1<f64> {
    let n = eta_pilot.len();
    let mut w = Array1::<f64>::zeros(n);
    for i in 0..n {
        let eta = eta_pilot[i];
        // `V = Φ(η)·Φ(−η)` is formed from both tails, so it has no `1 − μ`
        // cancellation. `phi` underflows to 0 for |η| > 38.6 and `V` a little
        // later. A row whose density or variance has underflowed carries no
        // curvature, so `w = 0` is its honest weight.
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

/// Per-row rigid pooled-probit pilot η used to seed the IRLS Hessian
/// metric for score-warp cross-block orthogonalisation. Score-warp's
/// basis is evaluated at `z` (β-independent) so there is no GN-stepped
/// pilot to share with the link-deviation path; the rigid pooled-probit
/// pilot is a sensible β-independent reference at which to evaluate
/// `W = p(1−p)·spec.weights` for the W-metric orthogonalisation.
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

#[inline]
pub(crate) fn signed_probit_neglog_derivatives_up_to_fourth_numeric(
    signed_margin: f64,
    weight: f64,
) -> (f64, f64, f64, f64) {
    if weight == 0.0 || signed_margin == f64::INFINITY {
        return (0.0, 0.0, 0.0, 0.0);
    }
    if signed_margin.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let d = normal_logcdf_derivatives(signed_margin);
    (
        -weight * d[1],
        -weight * d[2],
        -weight * d[3],
        -weight * d[4],
    )
}

/// Exact probit derivative helper used by analytic jet code paths.
///
/// `+inf` is the saturated zero tail and is allowed. `-inf` and `NaN` are
/// rejected instead of being silently collapsed, so exact callers fail fast
/// rather than erasing curvature or domain errors. Numeric boundary behavior
/// that needs to preserve `-inf` / `NaN` values lives in
/// `signed_probit_neglog_derivatives_up_to_fourth_numeric`.
pub(crate) fn signed_probit_neglog_derivatives_up_to_fourth(
    signed_margin: f64,
    weight: f64,
) -> Result<(f64, f64, f64, f64), String> {
    if weight == 0.0 || signed_margin == f64::INFINITY {
        return Ok((0.0, 0.0, 0.0, 0.0));
    }
    if !signed_margin.is_finite() {
        return Err(format!(
            "non-finite signed margin in exact probit derivative helper: {signed_margin}"
        ));
    }
    Ok(signed_probit_neglog_derivatives_up_to_fourth_numeric(
        signed_margin,
        weight,
    ))
}

/// Fused exact value+derivative stack for the signed-probit negative-log
/// kernel: returns `[-w·logΦ(m), w·k1, w·k2, w·k3, w·k4]` in the `[f64; 5]`
/// shape [`Tower4::compose_unary`] consumes.
///
/// This is the single-source replacement for the two-call pattern
///
/// ```text
/// let (logcdf, _) = signed_probit_logcdf_and_mills_ratio(m);
/// let (k1, k2, k3, k4) = signed_probit_neglog_derivatives_up_to_fourth(m, w)?;
/// // → [-w*logcdf, k1, k2, k3, k4]
/// ```
///
/// which evaluated the tail kernel twice on the same `m`. The centralized
/// derivative stack evaluates it once and owns the cancellation-free left-tail
/// continued fraction and right-tail log-magnitude recurrence shared by every
/// probit consumer.
///
/// `+∞` is the saturated zero tail. At `−∞`, a positive weight has the exact
/// limit `[+∞, −∞, +w, −0, −0]`; a negative signed contribution reverses the
/// infinite and zero signs through ordinary scalar multiplication. `NaN`
/// propagates unless the row is inactive (`weight == 0`).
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

/// The OBSERVED slope `b = s·g`. Identity in `g`, exactly as in the survival
/// family — see `survival::marginal_slope::row_math::rigid_observed_slope` for
/// why the block's former `logslope` name was the thing that was wrong here
/// and not the map (gam#2764).
///
/// One argument is even shorter on this side. The survival lane carries a score
/// covariance, so "rescale `z`" is a reparameterisation there and the invariance
/// has to be checked. This kernel is the STANDARD-NORMAL lowering: the
/// latent-measure gate pins the axis at `N(0,1)` before the kernel ever sees it,
/// so there is no rescaling to be invariant to, and the only thing a penalty on
/// `log b` would buy is the loss of the sign.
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

/// Immutable, validated covariance geometry for the physical slope vector.
///
/// Admission is the single validation boundary. Diagonal covariance entries
/// remain the sole authority for their quadratic forms. Full covariances cache
/// an eigensquare-root factor so subsequent quadratic forms are exact sums of
/// squares; runtime code never repeats an eigendecomposition or applies a
/// negative-value tolerance. The exact `1ᵀΣ1` shared-slope geometry is cached
/// at the same boundary.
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
        // A rank-deficient score geometry (collinear scores — a real, expected
        // input) is PSD with EXACT ZEROS in its spectrum, and a symmetric
        // eigensolver returns those zeros with either sign: its computed
        // eigenvalues are exact for `C + E` with `‖E‖₂ ≤ p(k)·ε·‖C‖₂`, so a true
        // zero lands anywhere in `±p(k)·ε·max|λ̂|`. Deciding definiteness against
        // an EXACT zero therefore refuses honest collinear scores whenever
        // roundoff happens to fall on the negative side — a host- and
        // BLAS-dependent refusal of a valid covariance, not a geometry defect.
        // Decide against the eigensolver's own band instead, in the
        // dimension-scaled form `128·k·ε·max|λ̂|`. The coefficient is not the
        // owner band `gam_linalg::roundoff::symmetric_spectrum_rounding_band`
        // (`k·ε·max|λ̂|`), which `rank_certified_psd_pseudoinverse` now reads;
        // it is kept here only because `conditional_score_covariance` floors its
        // innovation at the same number (#4000). Material
        // indefiniteness outside the band is still an error.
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
            // Clamp inside the band: a direction whose true eigenvalue is
            // indistinguishable from zero contributes no spread, and this keeps
            // the square-root factor real (`sqrt` of a tiny negative is NaN,
            // which would silently poison every downstream quadratic form).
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
                // Sigma = L L'. Evaluate x' Sigma x as ||L' x||^2 so the
                // primal runtime scalar remains matrix free and O(KR).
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

// Marginal-slope probit identity.
//
// For a row with latent scores z | a ~ N(0, Sigma(a)) and probit index
//
//     eta = c(a) q(t, a) + r(a)' z,
//
// the preservation target is
//
//     E_z[Phi(-eta) | a] = Phi(-q(t, a)).
//
// If X = r' z is N(0, v) with v = r' Sigma r, then for independent
// E ~ N(0, 1),
//
//     E[Phi(-(c q + X))]
//       = P(E <= -c q - X)
//       = P(E + X <= -c q)
//       = Phi(-c q / sqrt(1 + v)).
//
// Thus the target holds for every q exactly when
//
//     c(a) = sqrt(1 + r(a)' Sigma(a) r(a)).
//
// `probit_scale` maps the raw slope surface to the observed probit
// gradient r(a). K=1 with diagonal variance 1 gives the original scalar
// formula sqrt(1 + r^2); full and low-rank covariances differ only in the
// shape-specific evaluation of the same quadratic form.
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

    // Representation is geometry, not a statistical model-selection decision:
    // only an exactly diagonal matrix may discard its off-diagonal entries.
    // Every nonzero coupling is retained in the exact dense covariance.
    let is_diagonal = (0..k).all(|row| ((row + 1)..k).all(|column| cov[[row, column]] == 0.0));
    if is_diagonal {
        MarginalSlopeCovariance::diagonal(cov.diag().to_owned())
    } else {
        MarginalSlopeCovariance::full(cov)
    }
}

/// The empirical-law intercept `a(q, g)`: the root of
/// `Σᵢ wᵢ Φ(a + s·g·zᵢ) = Φ(q)` at the observed slope `s·g`.
///
/// Since the weights sum to one this is the anchoring equation
/// `Σᵢ wᵢ Φ(−(a + s·g·zᵢ)) = Φ(−q)`, solved by the anchor's bracketed Halley
/// iteration on the log of whichever marginal tail is the smaller
/// ([`crate::latent_anchor::solve_anchor`]). It is read from the marginal
/// index `q` alone, never from a probability, so every finite `q` has a
/// certified root however deep into a tail it sits (gam#2978).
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
        // The marginal-link stack `[q, q1, q2, q3, q4]` is supplied: the map's
        // constructor evaluated it at the same `eta` the program composes at.
        supplied_link => supplied,
        observed_scale => rigid_observed_scale_stack,
        signed_probit => signed_probit_neglog_unary_stack,
    }
    // The signed margin is the one intermediate a caller must inspect (a NaN or
    // `-inf` margin is a domain error, not a curvature to erase), so the program
    // reports the value it composed rather than making the caller recompute it.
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

/// The rigid standard-normal Bernoulli row negative log-likelihood, written
/// ONCE over the generic [`JetScalar`] interface (#932 scalar cutover).
///
/// Primaries `p = [q_eta = marginal η, g = slope]`. The body is exactly the
/// production likelihood — `ℓ = −w·logΦ((2y−1)·η)`, `η = q(η_marg)·√(1+(s·g)²)
/// + (s·g)·z` — composed with ONLY [`JetScalar`] ops, so it re-instantiates at
/// whatever order / representation a consumer needs:
///
/// * [`Order2`](super::super::jet_scalar::Order2) → `(v, g, H)`
///   ([`rigid_standard_normal_row_kernel`], the inner-Newton path);
/// * [`OneSeed`](super::super::jet_scalar::OneSeed) → contracted third
///   `Σ_c ℓ_{abc} dir_c` without materialising `t3` (the directional gate);
/// * [`TwoSeed`](super::super::jet_scalar::TwoSeed) → contracted fourth
///   `Σ_{cd} ℓ_{abcd} u_c v_d` without materialising `t4`;
/// * full [`Tower4`] → every uncontracted channel
///   (`rigid_standard_normal_tower`, feeding the `third_full` / `fourth_full`
///   caches).
///
/// Every consumer derives from THIS one expression, so the value channel and
/// every derivative channel cannot desync (the #736 / #948 bug genus).
///
/// The marginal index `q(η_marg)` enters by composing the hand-certified link
/// derivative stack `[q, q1, q2, q3, q4]` onto the η primary (slot 0); the
/// margin transcendental enters by composing the certified
/// [`signed_probit_neglog_unary_stack`] onto the assembled signed margin — the
/// stability discipline of #932 (humans own primitive stability, the algebra
/// owns combinatorics). A NaN or `-inf` signed margin on an active row is a
/// domain error and is reported as `Err`. The guard reads the VALUE channel
/// the program returns anyway: every leaf is total on non-finite input, and
/// the probit stack carries a `NaN` margin as `NaN` and a `-inf` margin as
/// its `+inf` limit, so a non-finite row value is exactly a non-finite margin
/// on a row of nonzero weight. Checking the program's `signed_margin` witness
/// instead cost one spill and one reload per row: the margin is consumed by
/// the probit leaf before the call and was kept live across it only for the
/// guard (measured on the release binary, and the whole 2% by which the
/// shipped kernel lost to the hand schedule). A row of zero weight is inactive
/// and its margin is not inspected, which is the leaf's own rule.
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
    // A finite value is a margin in the domain (finite or `+inf`, the certain
    // outcome); `NaN` or `+inf` here is a `NaN` or `-inf` margin on an active
    // row, one compare on a value that is live regardless.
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

/// The shipped value/gradient/Hessian kernel for one rigid standard-normal row.
///
/// `#[inline(always)]`: this is a per-row kernel whose whole body is the
/// generated straight-line program plus one compare, and it is called from the
/// per-row loops of every consumer. Left to the heuristics, the `Result`
/// return and the error path made it an out-of-line call — measured on the
/// release binary as a `call`, a discriminant test and a copy of all seven
/// channels through the stack per row, while the hand kernel it is raced
/// against inlined completely; that call boundary, not the arithmetic, was the
/// 6% by which production lost (`median_ratio = 0.937`, unanimous over
/// fifteen paired repetitions). The error constructor is out of line and cold
/// for the same reason: the hot path must be small enough to inline.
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
    // A finite value is a margin in the domain; see the generic kernel. The
    // witness is not read here: reading it after the probit call kept the
    // margin live across the call, one spill and one reload per row.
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

/// Mixed `(primary, z)` second derivative of the rigid standard-normal row
/// LOG-LIKELIHOOD score: the per-row 2-vector
/// `[∂²(log L)/∂q∂z, ∂²(log L)/∂g∂z]` in the primary coordinates `(q = marginal η,
/// g = slope)`, evaluated at this row's converged `(q, g)` and calibrated
/// latent score `z = ζ`.
///
/// SIGN CONVENTION (#1131). This returns the mixed partial of the
/// LOG-LIKELIHOOD score `score_β,i = ∂(log L_i)/∂β`, NOT of the negative
/// log-likelihood `ℓ = −log L`. Concretely the row jet evaluates the NLL
/// `ℓ = −w·log Φ(sign·η)` and we NEGATE its mixed `(primary, z)` Hessian entries,
/// so the returned 2-vector is `+∂²(log L_i)/∂(q,g)∂ζ_i = −∂²ℓ_i/∂(q,g)∂ζ_i`.
/// This is the convention under which the Murphy–Topel chain
/// `G = Σ_i s_i·(∂ζ_i/∂θ₁)` with `s_i = ∂score_β,i/∂ζ_i` and `Vb = H_β⁻¹`
/// (the NLL-Hessian inverse) gives the SIGNED sensitivity with the right sign:
/// the implicit-function theorem on the stationarity `∂(log L)/∂β = 0` yields
/// `∂β̂/∂θ₁ = −(∂²log L/∂β²)⁻¹·∂²(log L)/∂β∂θ₁ = +H_β⁻¹·G = +Vb·G`. (Had we
/// returned the NLL mixed partial instead, `Vb·G` would equal `−∂β̂/∂θ₁` — a
/// benign sign flip for the PSD quadratic SE `(Vb·G)V₁(Vb·G)ᵀ`, but wrong for
/// any signed consumer of the sensitivity.)
///
/// This is the #1028 Murphy–Topel generated-regressor channel: `score_β,i =
/// ∂(log L_i)/∂β = J_iᵀ·(∂(log L_i)/∂(q,g))`, so the per-row slope-score
/// sensitivity to the calibrated score is
/// `s_i = ∂score_β,i/∂ζ_i = J_iᵀ·(∂²(log L_i)/∂(q,g)∂ζ_i)`, and the primary
/// 2-vector returned here is exactly `∂²(log L_i)/∂(q,g)∂ζ_i`. The block-level
/// contraction `J_iᵀ` (marginal+slope design rows) is applied by the caller.
///
/// It is computed by seeding `z` as a THIRD jet variable (index 2) in the SAME
/// order-≤2 jet algebra the value/gradient/Hessian path uses, `Order2<3>`. The
/// rigid standard-normal observed index is `η = q·c(g) + g·(s·z)` with
/// `c(g) = √(1 + (s·g)²)`, `s = probit_scale`, and `ℓ = −w·log Φ(sign·η)`. The
/// converged-frame mixed partials of the NLL are the off-diagonal Hessian
/// entries `tower.h[q][z]` and `tower.h[g][z]`, read off in one composition and
/// NEGATED to the log-likelihood-score convention.
#[inline]
pub(super) fn rigid_standard_normal_mixed_z_sensitivity(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<[f64; 2], String> {
    // Three jet axes: q = marginal η (0), g = slope (1), z = latent score (2).
    //
    // Only `h[0][2]` and `h[1][2]` are read, so second order is enough, and the marginal
    // link's third and fourth derivatives don't enter.
    use gam_math::jet_scalar::{JetField, JetScalar, Order2};
    let mut q = Order2::<3>::constant(marginal.q);
    q.g[0] = marginal.q1;
    q.h[0][0] = marginal.q2;
    let slope = Order2::<3>::variable(g, 1);
    let z_var = Order2::<3>::variable(z, 2);
    let observed_slope = slope * probit_scale;
    let c = (observed_slope * observed_slope + 1.0).sqrt();
    // η = q·c + g·(s·z): z enters linearly through the slope×z product, so the
    // mixed (q,z)/(g,z) curvature is carried entirely by the unary NLL chain and
    // the η-bilinear, exactly as in the Tower4<2> production path.
    let eta = q * c + slope * (z_var * probit_scale);
    let signed = eta * (2.0 * y - 1.0);
    // ONE transcendental per row (see `rigid_standard_normal_tower`).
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
    // #1131: `tower` is the NLL `ℓ = −w·log Φ`, so `tower.h[·][z]` is the mixed
    // partial of the NLL. Negate to the LOG-LIKELIHOOD-score convention
    // `s = ∂²(log L)/∂(primary)∂z = −∂²ℓ/∂(primary)∂z`, under which the
    // downstream Murphy–Topel chain `Vb·G = +∂β̂/∂θ₁` carries the correct sign
    // (see the function doc). The SE is the PSD quadratic `(Vb·G)V₁(Vb·G)ᵀ` and
    // is invariant to this sign, so the reported standard errors are unchanged.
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

/// Assemble the #1028 Murphy–Topel slope-score sensitivity matrix
/// `score_zeta_sensitivity` (`n × p_β`, row `i` = `s_i = ∂score_β,i/∂ζ_i`) for
/// the rigid standard-normal BMS kernel — the kernel the conditional
/// location-scale gate ALWAYS selects (`LatentMeasureKind::StandardNormal`).
///
/// where `s_i = ∂score_β,i/∂ζ_i` is the LOG-LIKELIHOOD-score sensitivity (see
/// the sign convention in [`rigid_standard_normal_mixed_z_sensitivity`], #1131).
/// For each row `i` the primary 2-vector `∂²(log L_i)/∂(q,g)∂ζ_i` is read off the
/// z-augmented row jet ([`rigid_standard_normal_mixed_z_sensitivity`]) at the
/// converged marginal index `q_i` (`marginal_eta[i]`) and slope `g_i`
/// (`slope_eta[i]`) and calibrated score `ζ_i` (`z[i]`), then contracted through
/// the block Jacobian `J_iᵀ` (the same marginal+slope design-row scatter the
/// row kernel exposes via `jacobian_transpose_action`):
///
/// ```text
///   s_i[marginal_range]  = (∂²(log L_i)/∂q∂ζ_i) · marginal_design.row(i)
///   s_i[slope_range]  = (∂²(log L_i)/∂g∂ζ_i) · slope_design.row(i)
/// ```
///
/// `slope_design` MUST be the reduced-basis design `G·T` actually fitted and
/// `p_beta` MUST equal `p_marginal + r`. Flex models use the separate exact
/// cubic-jet channel that includes score_warp/link_dev coordinates; this rigid
/// helper never accepts or zero-pads a wider covariance frame (#2303).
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
        // J_iᵀ scatter into the reduced-frame coordinates: marginal block first,
        // then the reduced slope block.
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

/// Full symmetric third-order tensor emitted from the canonical row program.
///
/// The compiler evaluates only the four distinct two-primary components and
/// expands symmetry in the return value; no dense tower or directional replay
/// is present in production.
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
    // The domain is `signed_margin > -inf` (finite or `+inf`; `+inf` is the
    // certain outcome, `-inf` and NaN are not a margin), one compare that is
    // false for NaN because comparisons with NaN are.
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

/// Contract a symmetric 3-tensor on its third index with a primary-space
/// direction `d = (d_eta, d_g)`, producing the symmetric 2×2 contracted
/// matrix the outer-derivative pipeline consumes:
///   `M[a][b] = Σ_c T[a][b][c] · d[c]`.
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

/// Full symmetric fourth-order tensor emitted from the canonical row program.
///
/// Only the five distinct two-primary components are evaluated; the generated
/// return reconstructs tensor symmetry without a dense `Tower4` in production.
#[inline]
pub(super) fn rigid_standard_normal_fourth_full(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<[[[[f64; 2]; 2]; 2]; 2], String> {
    // The generated schedule evaluates the five distinct symmetric components
    // directly from the one row expression. The Tower4 path remains an
    // independent exact oracle in tests, not a production lowering.
    let outcome_sign = 2.0 * y - 1.0;
    let signed_margin =
        outcome_sign * marginal_slope_standard_normal_scalar_eta(marginal.q, g, z, probit_scale);
    // The domain is `signed_margin > -inf` (finite or `+inf`; `+inf` is the
    // certain outcome, `-inf` and NaN are not a margin), one compare that is
    // false for NaN because comparisons with NaN are.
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

/// Contract a symmetric 4-tensor on its last two indices with two
/// primary-space directions `u = (u_eta, u_g)` and `v = (v_eta, v_g)`,
/// producing the symmetric 2×2 matrix the outer-Hessian pipeline expects:
///   `M[a][b] = Σ_{c,d} T[a][b][c][d] · u[c] · v[d]`.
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
    // One reciprocal: with `s = √x`, `1/x = r²` for `r = 1/s`, so every
    // derivative is a power of `r` times a constant.
    let s = x.sqrt();
    let r = 1.0 / s;
    let r2 = r * r;
    let r3 = r2 * r;
    let r5 = r3 * r2;
    let r7 = r5 * r2;
    [s, 0.5 * r, -0.25 * r3, 0.375 * r5, -0.9375 * r7]
}
/// Derivatives of `x^(-1/2)` through 4th order.
///
/// The marginalization-preserving correction `c = √(1 + s²·V)` and its
/// reciprocal both appear in the survival marginal-slope row program: `c`
/// rescales the location index so the *marginal* survival curve is invariant to
/// the slope, and `1/c` appears in `dc/dt = s²·(dV/dt)/(2c)` once the slope is
/// allowed to move along the follow-up axis (gam#2765, gam#2767). Declaring it
/// as its own leaf keeps the row program division-free, which is what the
/// `row_program!` SSA vocabulary supports.
///
/// The argument is `1 + s²·V ≥ 1` on every reachable path (`V = gᵀΣg ≥ 0` by
/// the covariance admission check), so no floor is applied: a corrupted argument
/// surfaces as a non-finite derivative, which the row program's finiteness
/// checks refuse with provenance instead of receiving a fabricated finite value.
pub(crate) fn unary_derivatives_inverse_sqrt(x: f64) -> [f64; 5] {
    // One reciprocal: `1/x = r²` for `r = 1/√x`, so the stack is odd powers
    // of `r` (the previous body divided five times).
    let s = x.sqrt();
    let r = 1.0 / s;
    let r2 = r * r;
    let r3 = r2 * r;
    let r5 = r3 * r2;
    let r7 = r5 * r2;
    let r9 = r7 * r2;
    [r, -0.5 * r3, 0.75 * r5, -1.875 * r7, 6.5625 * r9]
}

pub(crate) fn unary_derivatives_neglog_phi(x: f64, weight: f64) -> [f64; 5] {
    // Single source of truth for the signed-probit value+derivative stack:
    // one Mills-ratio transcendental feeds both logΦ and k1..k4 (the prior
    // body evaluated `signed_probit_logcdf_and_mills_ratio` twice). The
    // ±∞/NaN/zero-weight boundary limits are handled identically inside.
    signed_probit_neglog_unary_stack(x, weight)
}

/// Derivatives of `log(x)` through 4th order.
///
/// # Contract
///
/// `x` must be strictly positive. `log` and its derivatives are undefined at
/// and below the boundary, so this function does NOT clamp: a previous version
/// silently replaced `x` by `x.max(1e-300)`, which fabricated enormous finite
/// derivatives (`1/1e-300` etc.) that are the derivatives of neither `log(x)`
/// nor `log(max(x, floor))`. Such a non-positive argument signals an upstream
/// domain failure (e.g. a monotonicity violation) that must surface, not be
/// masked. Every caller guarantees `x > 0` before invoking this:
/// the survival marginal-slope kernels evaluate `log` of the transformed time
/// derivative `q'(t)·√(1+b²)` only after passing `survival_derivative_guard`
/// (`q'(t) >= derivative_guard > 0`, `√(1+b²) > 0`). A non-positive `x`
/// therefore never reaches here on any supported path; were one to, the
/// function returns the honest IEEE result (`-inf`/`NaN`) — identical in debug
/// and release — rather than a finite fabrication.
pub(crate) fn unary_derivatives_log(x: f64) -> [f64; 5] {
    // One reciprocal, then powers: the form the hand time-derivative chain
    // always used (four divisions before #932's release measurement).
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    [x.ln(), inv, -inv2, 2.0 * inv2 * inv, -6.0 * inv2 * inv2]
}

/// Derivatives of log φ(x) = -½x² - ½ln(2π) through 4th order.
pub(crate) fn unary_derivatives_log_normal_pdf(x: f64) -> [f64; 5] {
    let c = 0.5 * (2.0 * std::f64::consts::PI).ln();
    [-0.5 * x * x - c, -x, -1.0, 0.0, 0.0]
}

#[cfg(test)]
mod tests;

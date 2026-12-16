//! Distribution-free conformal calibration of prediction intervals.
//!
//! Split-conformal (and its heteroscedastic generalization, conformalized
//! scale regression — Romano, Patterson & Candès 2019) turns any point
//! predictor into intervals with *finite-sample marginal coverage* on a
//! genuinely held-out calibration fold:
//!
//!   P(Y ∈ interval) ≥ 1 − α
//!
//! that holds regardless of model misspecification, given only that the
//! calibration scores are exchangeable with the test score.
//!
//! # The math
//!
//! Given held-out residuals `r_i` and nonnegative raw per-point scales
//! `s_i`, first apply the shared effective-scale map
//!
//!   s_eff(x) = max(s(x), f64::MIN_POSITIVE),
//!
//! after rejecting non-finite or negative scales. Then form nonconformity scores
//!
//!   e_i = |r_i| / s_eff_i.
//!
//! The conformal multiplier is the EXACT order statistic
//!
//!   q̂ = the ⌈(n+1)(1−α)⌉-th smallest of {e_i}        (1-based rank)
//!
//! and if `rank > n` we return `+∞` — the calibration set is too small to
//! certify coverage at the requested level, so the only honest interval is
//! the unbounded one (never a silently under-covering finite interval). The
//! calibrated interval for a test point with point prediction `μ̂(x)` and
//! raw scale `s(x)` is
//!
//!   μ̂(x) ± q̂ · s_eff(x).
//!
//! With `s_i ≡ 1` this is classic absolute-residual split conformal; with
//! heteroscedastic `s_i` it is conformalized scale regression.
//!
//! CRITICAL: this uses the EXACT k-th order statistic from
//! [`gam_math::quantile::order_statistic`]. It deliberately does NOT use
//! the interpolating [`gam_math::quantile::quantile_from_sorted`] — linear
//! interpolation between order statistics would void the finite-sample coverage
//! proof.
//!
//! # Where the calibration lives, and how it is wired
//!
//! Conformal calibration is a *post-fit* operation: a single scalar `q̂` is
//! derived once and then applied per prediction, from a held-out fold:
//!
//! * **Held-out fold (the predict-path default).** When the calibration data
//!   were NOT used to fit the model — a genuinely held-out, labeled fold — the
//!   fitted predictor is already independent of every calibration point, so no
//!   leave-one-out correction is needed. The score is the plain held-out
//!   residual `r_i = y_cal_i − μ̂(x_cal_i)` normalized by the effective scale
//!   derived from the model's predict-time response-scale SE `s(x_cal_i)`.
//!   This is
//!   `ConformalCalibrator::from_held_out_fold`, driven by
//!   `gam_predict::predict_full_uncertainty_conformal` over a
//!   `gam_predict::ConformalCalibrationFold`. The fold carries
//!   its own design and may be of ANY size, fully decoupled from the training
//!   rows.
//!
//! The predict path consumes `q̂` through the opt-in
//! `conformal_level` field on
//! `gam_predict::PredictUncertaintyOptions`, which calls
//! `ConformalCalibrator::calibrated_interval` to replace the model-based
//! response-scale bounds with the conformal ones.
//!
//! # Response scale vs. link scale
//!
//! The interval the caller consumes is on the *response* scale
//! (`μ̂ ± q̂·s_eff`), and the held-out split-conformal coverage guarantee is a
//! statement about `Y` on the response scale. We therefore build the
//! calibration scores on the response scale:
//!
//!   r_i = y_i − g⁻¹(η̃_i)
//!
//! where `η̃_i` is the leave-one-out linear predictor and `g⁻¹` the family
//! inverse link, and the per-point scale is the response-scale SE
//! `s_i = |dμ/dη|·se_bayes_i`. At predict time the matching raw scale `s(x)` is
//! the response-scale standard error the predict engine already produces
//! (`mean_standard_error`), passed through the same effective-scale map.
//! Calibration and prediction thus draw their scale from the *same* source and
//! transform it identically, which is exactly what conformalized scale
//! regression requires. For Gaussian-identity the response scale is exact; for
//! the monotone links gam fits (logit/probit/cloglog/log) the response map is
//! monotone so the symmetric `±q̂·s_eff(x)` interval is well defined, and it is
//! finally clamped to the family support — keeping the held-out split guarantee
//! about `Y` directly rather than relying on a delta-method linearization that
//! the coverage proof does not need.

use crate::interval_policy::ResponseBounds;
use gam_math::quantile::order_statistic;
use gam_models::inference::full_conformal::conformal_rank_threshold;
use gam_problem::EstimationError;
use ndarray::{Array1, ArrayView1};

fn effective_scale(scale: f64, idx: usize, role: &str) -> Result<f64, EstimationError> {
    if !(scale.is_finite() && scale >= 0.0) {
        return Err(EstimationError::InvalidInput(format!(
            "{role}[{idx}] must be finite and nonnegative, got {scale}"
        )));
    }
    Ok(scale.max(f64::MIN_POSITIVE))
}

/// The conformal nonconformity scores `e_i = |r_i| / s_eff_i` for held-out
/// residuals `r_i` and nonnegative per-point raw scales `s_i`.
///
/// Validates that the two slices have equal length, that every raw scale is
/// finite and nonnegative, and that every residual is finite. Zero raw scales
/// are mapped to `f64::MIN_POSITIVE` by the same effective-scale transform used
/// at prediction time, so a residual of 4 or more there overflows to an infinite
/// score: the row conforms worse than every finite one and ranks last. Returns an `EstimationError::InvalidInput` otherwise —
/// never a silently degenerate score vector.
pub(crate) fn nonconformity_scores(
    residuals: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
) -> Result<Array1<f64>, EstimationError> {
    if residuals.len() != scales.len() {
        return Err(EstimationError::InvalidInput(format!(
            "conformal calibration requires residuals and scales of equal length, \
             got {} residuals and {} scales",
            residuals.len(),
            scales.len()
        )));
    }
    if residuals.is_empty() {
        return Err(EstimationError::InvalidInput(
            "conformal calibration requires at least one held-out residual".to_string(),
        ));
    }
    let mut scores = Array1::<f64>::zeros(residuals.len());
    for (idx, (&r, &s)) in residuals.iter().zip(scales.iter()).enumerate() {
        if !r.is_finite() {
            return Err(EstimationError::InvalidInput(format!(
                "conformal residual[{idx}] must be finite, got {r}"
            )));
        }
        let s_eff = effective_scale(s, idx, "conformal scale")?;
        scores[idx] = r.abs() / s_eff;
    }
    Ok(scores)
}

/// The EXACT conformal multiplier `q̂` at miscoverage `α ∈ (0, 1)`.
///
/// `q̂` is the `⌈(n+1)(1−α)⌉`-th smallest score (1-based rank). When that rank
/// exceeds `n` the calibration set is too small to certify `1 − α` coverage,
/// and the only honest multiplier is `+∞` (the unbounded interval), as it is when
/// the score at that rank is itself infinite. Uses the exact order statistic — no interpolation — so the finite-sample coverage
/// guarantee is preserved.
pub(crate) fn conformal_multiplier(
    scores: ArrayView1<'_, f64>,
    alpha: f64,
) -> Result<f64, EstimationError> {
    if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return Err(EstimationError::InvalidInput(format!(
            "conformal miscoverage alpha must be in (0,1), got {alpha}"
        )));
    }
    let n = scores.len();
    if n == 0 {
        return Err(EstimationError::InvalidInput(
            "conformal multiplier requires at least one nonconformity score".to_string(),
        ));
    }
    for (idx, &e) in scores.iter().enumerate() {
        if e.is_nan() {
            return Err(EstimationError::InvalidInput(format!(
                "conformal score[{idx}] is not a number"
            )));
        }
    }
    // 1-based rank ⌈(n+1)(1−α)⌉ = (n+1) − ⌊α(n+1)⌋. The threshold α(n+1) goes
    // through the full-conformal snap: α arrives as `1 − level` from a decimal
    // level, and computing ⌈(n+1)(1−α)⌉ in floating point directly lands just
    // above an integer for some (level, n) (level 0.68 at n = 74 gives 51.000…01),
    // which takes one rank too many and over-covers by 1/(n+1).
    let tau = conformal_rank_threshold(alpha, n + 1);
    let rank = (n + 1 - tau.floor() as usize).max(1);
    if rank > n {
        // Too few calibration points to certify coverage at this level.
        return Ok(f64::INFINITY);
    }
    let values: Vec<f64> = scores.iter().copied().collect();
    Ok(order_statistic(&values, rank))
}

/// A fitted conformal calibrator: the single conformal multiplier `q̂`. Built
/// once from a held-out calibration fold, then applied per prediction.
#[derive(Clone, Copy, Debug)]
pub struct ConformalCalibrator {
    q_hat: f64,
}

impl ConformalCalibrator {
    /// Build a calibrator directly from held-out residuals and per-point
    /// raw scales. This is the pure core both
    /// `ConformalCalibrator::from_held_out_fold` and the e2e tests route through.
    pub(crate) fn from_residuals_and_scales(
        residuals: ArrayView1<'_, f64>,
        scales: ArrayView1<'_, f64>,
        alpha: f64,
    ) -> Result<Self, EstimationError> {
        let scores = nonconformity_scores(residuals, scales)?;
        let q_hat = conformal_multiplier(scores.view(), alpha)?;
        Ok(Self { q_hat })
    }

    /// Build a calibrator from a genuinely held-out calibration fold.
    ///
    /// This is the correct split-conformal path when the calibration data were
    /// NOT used to fit the model: a held-out fold needs no leave-one-out
    /// correction, because the fitted predictor is already independent of every
    /// calibration point. The honest nonconformity score is the *plain*
    /// held-out residual on the response scale,
    ///
    ///   r_i = y_cal_i − μ̂(x_cal_i),
    ///
    /// normalized (for conformalized scale regression) by the effective scale
    /// derived from the model's own predict-time response-scale standard error
    /// `s_i = s(x_cal_i)` — the SAME scale source and transform applied at test
    /// time by
    /// `Self::calibrated_interval`. With those scores the exact
    /// order-statistic multiplier `q̂` gives finite-sample marginal coverage
    /// `P(Y ∈ μ̂(x) ± q̂·s_eff(x)) ≥ 1 − α` (Vovk et al.; Romano, Patterson &
    /// Candès 2019), provided the calibration and test points are exchangeable
    /// — which they are for an i.i.d. held-out fold.
    ///
    /// `mu_cal` and `scale_cal` are the model's predict-time response mean and
    /// response-scale SE at the calibration design points (produced by exactly
    /// the same predict engine used for the test points), and `y_cal` is the
    /// held-out response. No fit geometry, no ALO, and no binding of the fold
    /// to the training rows is involved — so a calibration fold of any size is
    /// accepted.
    pub(crate) fn from_held_out_fold(
        y_cal: ArrayView1<'_, f64>,
        mu_cal: ArrayView1<'_, f64>,
        scale_cal: ArrayView1<'_, f64>,
        alpha: f64,
    ) -> Result<Self, EstimationError> {
        if y_cal.len() != mu_cal.len() || y_cal.len() != scale_cal.len() {
            return Err(EstimationError::InvalidInput(format!(
                "conformal held-out calibration requires y, mean, and scale of equal length, \
                 got {} responses, {} means, {} scales",
                y_cal.len(),
                mu_cal.len(),
                scale_cal.len()
            )));
        }
        let n = y_cal.len();
        let mut residuals = Array1::<f64>::zeros(n);
        let mut scales = Array1::<f64>::zeros(n);
        for i in 0..n {
            residuals[i] = y_cal[i] - mu_cal[i];
            scales[i] = effective_scale(scale_cal[i], i, "conformal calibration scale")?;
        }
        Self::from_residuals_and_scales(residuals.view(), scales.view(), alpha)
    }

    /// Calibrated response-scale interval `μ̂(x) ± q̂·s_eff(x)`, clamped to the
    /// family support `bounds`.
    ///
    /// `mean` is the point prediction `μ̂(x)` and `scale` the raw response-scale
    /// SE `s(x)` at each test point. Each raw scale must be finite and
    /// nonnegative; zero is mapped to `f64::MIN_POSITIVE`, exactly as in
    /// calibration. When `q̂ = +∞` the interval is unbounded (`(−∞, +∞)`, then
    /// clamped to the support) — the honest answer when the calibration set
    /// could not certify coverage.
    pub(crate) fn calibrated_interval(
        &self,
        mean: &Array1<f64>,
        scale: &Array1<f64>,
        bounds: ResponseBounds,
    ) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
        if mean.len() != scale.len() {
            return Err(EstimationError::InvalidInput(format!(
                "conformal interval requires mean and scale of equal length, \
                 got {} means and {} scales",
                mean.len(),
                scale.len()
            )));
        }
        let mut lower = Array1::<f64>::zeros(mean.len());
        let mut upper = Array1::<f64>::zeros(mean.len());
        for i in 0..mean.len() {
            let s_eff = effective_scale(scale[i], i, "conformal prediction scale")?;
            let half = self.q_hat * s_eff;
            // q̂·s_eff with q̂ = +∞ yields ±∞; bounds.clamp_value then maps that
            // onto the support (or leaves it unbounded).
            lower[i] = bounds.clamp_value(mean[i] - half);
            upper[i] = bounds.clamp_value(mean[i] + half);
        }
        Ok((lower, upper))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn scores_are_abs_residual_over_scale() {
        let r = array![2.0, -4.0, 1.0];
        let s = array![1.0, 2.0, 0.5];
        let e = nonconformity_scores(r.view(), s.view()).expect("valid scores");
        assert_eq!(e, array![2.0, 2.0, 2.0]);
    }

    #[test]
    fn floors_zero_scale_and_rejects_invalid_scale() {
        let r = array![1.0, 2.0];
        let s = array![1.0, 0.0];
        let e = nonconformity_scores(r.view(), s.view()).expect("zero scale is floored");
        assert_eq!(e[0], 1.0);
        assert_eq!(e[1], 2.0 / f64::MIN_POSITIVE);

        let negative = array![1.0, -1.0];
        assert!(nonconformity_scores(r.view(), negative.view()).is_err());
        let nonfinite = array![1.0, f64::NAN];
        assert!(nonconformity_scores(r.view(), nonfinite.view()).is_err());
    }

    #[test]
    fn a_zero_scale_calibration_row_ranks_last_instead_of_refusing_the_fold() {
        // Nine unit-scale rows and one with no scale and residual 5, whose score
        // overflows. The rank at level 0.8 is 9 of 10: the largest finite score.
        // At level 0.9 it is 10, the infinite score, so nothing is certified.
        let mut residuals: Vec<f64> = (1..=9).map(f64::from).collect();
        residuals.push(5.0);
        let mut scales = vec![1.0; 9];
        scales.push(0.0);
        let (residuals, scales) = (Array1::from(residuals), Array1::from(scales));
        let scores = nonconformity_scores(residuals.view(), scales.view()).expect("scores");
        assert_eq!(scores[9], f64::INFINITY);
        let interval = |level: f64| {
            ConformalCalibrator::from_residuals_and_scales(
                residuals.view(),
                scales.view(),
                1.0 - level,
            )
            .expect("the fold calibrates")
            .calibrated_interval(&array![2.0], &array![1.0], ResponseBounds::UNBOUNDED)
            .expect("interval")
        };
        assert_eq!(interval(0.8), (array![-7.0], array![11.0]));
        assert_eq!(interval(0.9), (array![f64::NEG_INFINITY], array![f64::INFINITY]));
        assert!(conformal_multiplier(array![1.0, f64::NAN].view(), 0.5).is_err());
    }

    #[test]
    fn rejects_nonfinite_residual() {
        let r = array![1.0, f64::NAN];
        let s = array![1.0, 1.0];
        assert!(nonconformity_scores(r.view(), s.view()).is_err());
    }

    #[test]
    fn multiplier_is_exact_order_statistic() {
        // n = 9 scores 1..=9. With alpha = 0.1, rank = ceil(10 * 0.9) = 9,
        // so q̂ is the 9th smallest = 9.
        let scores = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let q = conformal_multiplier(scores.view(), 0.1).expect("valid");
        assert_eq!(q, 9.0);

        // alpha = 0.25, rank = ceil(10 * 0.75) = 8 → 8th smallest = 8.
        let q2 = conformal_multiplier(scores.view(), 0.25).expect("valid");
        assert_eq!(q2, 8.0);
    }

    #[test]
    fn multiplier_rank_is_exact_for_decimal_levels() {
        // Level 0.68 at n = 74: the exact rank is ⌈75·0.68⌉ = 51, but
        // 75·(1 − (1 − 0.68)) evaluates to 51.000…01 in floating point.
        let scores: Array1<f64> = (1..=74).map(|k| k as f64).collect();
        let q = conformal_multiplier(scores.view(), 1.0 - 0.68).expect("valid");
        assert_eq!(q, 51.0);

        // α = 0.95 at n = 19: the exact rank is ⌈20·0.05⌉ = 1.
        let scores: Array1<f64> = (1..=19).map(|k| k as f64).collect();
        let q = conformal_multiplier(scores.view(), 0.95).expect("valid");
        assert_eq!(q, 1.0);

        // Nominal levels whose product is an exact integer keep their rank:
        // n = 99 at level 0.9 is rank 90, at level 0.95 is rank 95.
        let scores: Array1<f64> = (1..=99).map(|k| k as f64).collect();
        assert_eq!(
            conformal_multiplier(scores.view(), 1.0 - 0.9).expect("valid"),
            90.0
        );
        assert_eq!(
            conformal_multiplier(scores.view(), 1.0 - 0.95).expect("valid"),
            95.0
        );
    }

    #[test]
    fn multiplier_does_not_interpolate() {
        // Unequally spaced scores: the exact order statistic must be one of the
        // observed values, never an interpolated value between two of them.
        let scores = array![0.0, 10.0, 100.0, 1000.0];
        // n = 4, alpha = 0.4 → rank = ceil(5 * 0.6) = 3 → 3rd smallest = 100.
        let q = conformal_multiplier(scores.view(), 0.4).expect("valid");
        assert_eq!(q, 100.0);
    }

    #[test]
    fn rejects_alpha_out_of_range() {
        let scores = array![1.0, 2.0, 3.0];
        assert!(conformal_multiplier(scores.view(), 0.0).is_err());
        assert!(conformal_multiplier(scores.view(), 1.0).is_err());
        assert!(conformal_multiplier(scores.view(), -0.1).is_err());
    }

    #[test]
    fn calibrated_interval_rejects_negative_prediction_scale() {
        let calib = ConformalCalibrator::from_residuals_and_scales(
            array![1.0].view(),
            array![1.0].view(),
            0.5,
        )
        .expect("valid");
        let mean = array![0.0];
        let scale = array![-0.1];
        assert!(
            calib
                .calibrated_interval(&mean, &scale, ResponseBounds::UNBOUNDED)
                .is_err()
        );
    }

    #[test]
    fn conformal_is_honest_about_too_small_calibration_set() {
        // With n = 4 and α = 0.05, rank = ⌈5·0.95⌉ = 5 > 4, so the only honest
        // multiplier is +∞ → an unbounded interval, never a finite under-covering
        // one.
        let calib = ConformalCalibrator::from_residuals_and_scales(
            array![0.1, -0.4, 0.9, -0.2].view(),
            array![1.0, 1.0, 1.0, 1.0].view(),
            0.05,
        )
        .expect("valid");
        assert_eq!(calib.q_hat, f64::INFINITY, "q̂ must be +∞ for n=4, α=0.05");

        let mean = array![0.0, 5.0];
        let scale = array![1.0, 2.0];
        let (lower, upper) = calib
            .calibrated_interval(&mean, &scale, ResponseBounds::UNBOUNDED)
            .expect("interval");
        assert!(lower.iter().all(|&v| v == f64::NEG_INFINITY));
        assert!(upper.iter().all(|&v| v == f64::INFINITY));
    }

    #[test]
    fn decimal_conformal_ranks_match_integer_arithmetic_with_ties_and_permutations() {
        for n in [1usize, 2, 9, 19, 24, 49, 74, 99, 127] {
            let ordered: Array1<f64> = (0..n).map(|i| (i / 3) as f64).collect();
            let reversed: Array1<f64> = ordered.iter().rev().copied().collect();
            for percent in 1..100usize {
                let exact_rank = ((n + 1) * percent).div_ceil(100);
                let expected = if exact_rank > n { f64::INFINITY } else { ordered[exact_rank - 1] };
                let alpha = 1.0 - percent as f64 / 100.0;
                for scores in [&ordered, &reversed] {
                    assert_eq!(conformal_multiplier(scores.view(), alpha).unwrap(), expected,
                        "n={n}, nominal level={percent}/100");
                }
            }
        }
    }

    #[test]
    fn conformal_rank_resolves_both_sides_outside_the_rounding_band() {
        let scores: Array1<f64> = (1..=99).map(|i| i as f64).collect();
        assert_eq!(conformal_multiplier(scores.view(), 0.1 - 1e-12).unwrap(), 91.0);
        assert_eq!(conformal_multiplier(scores.view(), 0.1 + 1e-12).unwrap(), 90.0);
    }
}

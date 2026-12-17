//! Per-row survival intercept solve: the warm-started one-dimensional
//! Newton solve that pins the baseline intercept slot for a row.

use super::*;
use crate::monotone_root;

impl SurvivalMarginalSlopeFamily {
    pub(crate) fn solve_row_survival_intercept_with_slot(
        &self,
        q: f64,
        slope: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        slot: Option<(usize, SurvivalInterceptSlotKind)>,
    ) -> Result<(f64, f64), String> {
        // gam#2948: a family anchored on a declared finite law solves the identity on that law.
        let law = self.flex_law_grid(slot.map(|(row, _)| row))?;
        let measure = CalibrationLaw::declared(law);
        let index = self.flex_index(slope, beta_h, beta_w)?;
        // The identity `T(a) = Φ(∓q)` is solved on its SMALLER tail and in log
        // units (gam#2971): the residual is `log T(a) − log Φ(∓q)`, with `T` the
        // marginal survival `Σ Φ(−η)` when `q ≥ 0` and the marginal failure
        // `Σ Φ(η)` otherwise. The probability residual this replaces was held to
        // an absolute `1e-12`. Where the smaller tail is itself below that, every
        // `a` in a wide band met it, so the solve returned whatever seed it was
        // given, and the row likelihood followed the warm-start slot's history
        // rather than β. A relative residual pins the root however it is seeded.
        let sign = if q >= 0.0 { -1.0 } else { 1.0 };
        let log_target = crate::probability::normal_logcdf(-q.abs());
        let terms = index.summed_terms(measure);
        let rounding = crate::latent_anchor::anchor_residual_rounding(log_target, terms);
        let tolerance = crate::latent_anchor::ANCHOR_LOG_RESIDUAL_TOL.max(rounding);
        let eval = |a: f64| -> Result<(f64, f64, f64), String> {
            let (tail, tail_a, tail_aa) = index.tail(measure, a, sign)?;
            if !(tail.is_finite() && tail > 0.0) {
                return Err(SurvivalMarginalSlopeError::NumericalFailure {
                    reason: format!(
                        "survival marginal-slope intercept calibration tail T={tail:.3e} at \
                         a={a:.6} (q={q:.6}) has no finite logarithm"
                    ),
                }
                .into());
            }
            let ratio = tail_a / tail;
            Ok((tail.ln() - log_target, ratio, tail_aa / tail - ratio * ratio))
        };
        let probit_scale = self.probit_frailty_scale();
        // The rigid root, with no warp and no deviation, on the row's own law:
        // the closed form on the Gaussian law, the solved anchor on a finite one.
        let a_closed_form = match law {
            Some(grid) => solve_anchor(q, probit_scale * slope, grid)? / probit_scale,
            None => q * rigid_observed_scale(slope, probit_scale) / probit_scale,
        };

        // The seed is this row's cached root when the cache holds one for the
        // very same equation, and the rigid closed form otherwise. The key
        // covers every input the calibration reads (`q`, the slope, the probit
        // scale, the row's law and the deviation coefficients), so a hit is
        // already a certified root of this equation and the solve starts on
        // it. A seed that is a root of some other equation would need a
        // fallback when its Newton probes leave the tail's finite range; the
        // key rules that seed out instead. A rejected trust-region trial or a
        // subsampled probe keys under its own inputs and cannot poison another's.
        let beta_tag = hash_intercept_warm_start_key(q, slope, probit_scale, law, beta_h, beta_w);
        let cached_a = slot.and_then(|(row, kind)| {
            self.intercept_warm_starts
                .as_ref()
                .and_then(|cache| cache.load(row, kind, beta_tag))
        });
        let a_init = cached_a.unwrap_or(a_closed_form);
        let solution = monotone_root::solve_monotone_root(
            eval,
            a_init,
            "survival intercept",
            tolerance,
            64,
            64,
        )?;
        let a = solution.root;
        // The solver already evaluated `eval` at `solution.root` during the
        // refine loop and returned the resulting `residual` (best_f) and
        // `abs_deriv` (best_abs_deriv). Reusing them here saves one full
        // calibration evaluation per row × 2 (entry + exit) per joint-Newton
        // sweep — at large-scale n=320k this is 640k spared evaluations per pass.
        let residual = solution.residual;
        let abs_deriv = solution.abs_deriv;
        if !abs_deriv.is_finite() || abs_deriv == 0.0 {
            return Err(SurvivalMarginalSlopeError::NumericalFailure {
                reason: format!(
                    "survival marginal-slope intercept solve failed: \
                     zero or non-finite derivative at a={a:.6}"
                ),
            }
            .into());
        }

        // `residual` and `abs_deriv` are the log-tail residual and `|d log T/da|`
        // at the accepted root. A root is certified only where its residual sits
        // inside what the arithmetic resolves, the rule the rigid anchor solve
        // applies (gam#2928); anything else is refused by name.
        let resolution = crate::latent_anchor::anchor_residual_resolution(a, abs_deriv, rounding);
        if !(residual.abs() <= resolution) {
            return Err(SurvivalMarginalSlopeError::RootSolveFailed {
                reason: format!(
                    "survival marginal-slope intercept solve did not resolve its log-tail \
                     residual: residual={residual:.3e} against resolution={resolution:.3e} at \
                     a={a:.6} (q={q:.6}, log target={log_target:.6e}, |d log T/da|={abs_deriv:.3e})"
                ),
            }
            .into());
        }
        // Callers read the density normalisation `|T′(a)| = |d log T/da|·T(a)`,
        // with `T(a) = exp(residual + log target)` at the accepted root.
        let density = abs_deriv * (residual + log_target).exp();
        if !(density.is_finite() && density > 0.0) {
            return Err(SurvivalMarginalSlopeError::NumericalFailure {
                reason: format!(
                    "survival marginal-slope intercept density normalisation |T′(a)|={density:.3e} \
                     at a={a:.6} (q={q:.6}) is not finite and positive"
                ),
            }
            .into());
        }

        // Cache the certified intercept under this equation's key, if a slot
        // was provided (a no-op when `slot` is None). Only a later solve of
        // the same equation reads it back.
        if let Some((row, kind)) = slot
            && let Some(cache) = self.intercept_warm_starts.as_ref()
        {
            cache.store(row, kind, a, beta_tag);
        }

        Ok((a, density))
    }
}

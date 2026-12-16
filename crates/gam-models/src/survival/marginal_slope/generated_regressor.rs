//! The Murphy–Topel generated-regressor seam for the survival marginal-slope
//! family (gam#2768).
//!
//! When the automatic conditional location-scale gate fires, the fit consumes a
//! score `ζ = (z − m̂(C))/√v̂(C)` whose first stage `θ₁ = (mean_coeffs,
//! log_var_coeffs)` was *estimated from the same data*. The joint solve treats ζ as
//! KNOWN, so `covariance_conditional` is the naive second-stage covariance
//! `H_β⁻¹`. The honest two-stage covariance is
//!
//! ```text
//!     V_β = V_β^naive + (H_β⁻¹ G) V₁ (H_β⁻¹ G)ᵀ ,    G = ∂(score_β)/∂θ₁ ,
//! ```
//!
//! which is PSD, so the naive covariance is always too *narrow* — and per
//! gam#2718 publishing it uncorrected is inadmissible, because the intervals
//! come out too tight and are indistinguishable on the wire from corrected ones.
//!
//! [`LatentZConditionalCalibration::generated_regressor_correction`] owns every
//! family-independent piece (`V₁`, `∂ζ/∂θ₁`, the congruence). What a family owes
//! it is `d(score_β)/dζ_i`, and that is what this module supplies for the
//! survival rigid kernel: [`rigid_row_primary_mixed_in_z`] gives the mixed
//! derivative in PRIMARY coordinates, and the row composition of the production
//! gradient scatters it into the β frame — so the sensitivity cannot drift from
//! the score it is a derivative of.
//!
//! On a law compressed from ζ itself the score moves with ζ_i a second time,
//! through the nodes every row is anchored on (gam#2484):
//! [`AnchoredStaticSlopeGeometry::row_primary_mixed_in_law`] is that channel per
//! node, and the law's [`EmpiricalZGridBuild`] carries it back to the rows.

use super::*;

use crate::bms::LatentZConditionalCalibration;
use crate::bms::empirical_measure_sensitivity::{
    EmpiricalGeneratedRegressorChannel, EmpiricalZGridBuild,
    classify_empirical_generated_regressor_channel,
};

const CONTEXT: &str = "survival marginal-slope generated-regressor sensitivity";

impl SurvivalMarginalSlopeFamily {
    /// `s = d(score_β)/dζ` at the converged fit: an `n × p_β` matrix whose row
    /// `i` is the derivative of the β-score in that row's latent score. On a law
    /// compressed from ζ, which `law_build` records, also each row's share of the
    /// score's error from the law's own sampling (gam#3452).
    ///
    /// Rigid, scalar-score only. Both restrictions are refusals rather than
    /// silent zeroes:
    ///
    /// * with a score-warp or link-deviation block active, `ζ_i` reaches the row
    ///   likelihood a second time through the flex basis evaluated *at* `ζ_i`,
    ///   so the mixed derivative is not the rigid one and a rigid `s` would
    ///   understate the correction;
    /// * with `K > 1` the row kernel sees only `z_sum = Σ_k z_k`, so a
    ///   per-coordinate `∂/∂ζ_k` is not separable from the shared-slope
    ///   summary — and a `K > 1` conditional calibration is already refused at
    ///   persistence, for the same reason it cannot be replayed.
    pub(crate) fn rigid_score_zeta_sensitivity(
        &self,
        block_states: &[ParameterBlockState],
        p_beta: usize,
        law_build: Option<&EmpiricalZGridBuild>,
    ) -> Result<(Array2<f64>, Option<Array2<f64>>), String> {
        if self.score_warp.is_some() || self.link_dev.is_some() {
            return Err(
                "survival marginal-slope generated-regressor sensitivity is rigid-only: a \
                 score-warp / link-deviation block makes the row likelihood depend on the \
                 latent score a second time, through a basis evaluated at that score"
                    .to_string(),
            );
        }
        if self.score_dim() != 1 {
            return Err(format!(
                "survival marginal-slope generated-regressor sensitivity is scalar-score only; \
                 the shared-slope row kernel sees only z_sum = Σ_k z_k, so ∂/∂ζ_k is not \
                 separable at K={}",
                self.score_dim()
            ));
        }
        let law_build = match self.latent_law.as_ref() {
            None => None,
            Some(law) => {
                match classify_empirical_generated_regressor_channel(&law.kind, law_build, false) {
                    EmpiricalGeneratedRegressorChannel::ClosedForm => None,
                    EmpiricalGeneratedRegressorChannel::Empirical(build) => Some(build),
                    EmpiricalGeneratedRegressorChannel::Unavailable {
                        latent_measure,
                        unavailable_channel,
                    } => {
                        return Err(format!(
                            "{CONTEXT}: the row index is anchored on a {latent_measure} latent \
                             law, and {unavailable_channel}"
                        ));
                    }
                }
            }
        };
        let layout_width = block_slices(self, block_states).total;
        if layout_width != p_beta {
            return Err(format!(
                "survival marginal-slope generated-regressor frame mismatch: covariance width \
                 {p_beta} != block layout total {layout_width}"
            ));
        }
        let composition = self.row_composition(block_states)?;
        let rows = (0..self.n)
            .into_par_iter()
            .map(|row| -> Result<(usize, Array1<f64>), String> {
                let mut sensitivity = Array1::<f64>::zeros(p_beta);
                if self.weights[row] <= 0.0 {
                    // A zero-weight row contributes nothing to the score, so it
                    // contributes nothing to the score's derivative either.
                    return Ok((row, sensitivity));
                }
                let inputs = rigid_row_inputs(self, block_states, row, CONTEXT)?;
                let mixed = in_slope_frame!(self, P, Frame, {
                    let primaries =
                        rigid_row_kernel_primaries::<P, Frame>(self, block_states, row)?;
                    rigid_row_primary_mixed_in_z::<P, Frame>(&primaries, &inputs)
                        .map(|mixed| Array1::from_vec(mixed.to_vec()))
                })?;
                // The likelihood gradient is minus the row score, so its derivative in ζ is minus
                // the pullback of the mixed derivative.
                composition
                    .row(row, 1)?
                    .add_score(-1.0, &mixed, &mut sensitivity);
                Ok((row, sensitivity))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut out = Array2::<f64>::zeros((self.n, p_beta));
        for (row, sensitivity) in rows {
            out.row_mut(row).assign(&sensitivity);
        }
        let Some(build) = law_build else {
            return Ok((out, None));
        };
        let nodes = self.score_law_sensitivity(block_states, &composition, build.grid.nodes.len())?;
        out += &build.node_zeta_vjp(nodes.view())?;
        Ok((out, Some(build.node_sampling_influence(nodes.view())?)))
    }

    /// `∂(score_β)/∂u_k`, one row per node `u_k` of the law all rows are anchored on.
    fn score_law_sensitivity(
        &self,
        block_states: &[ParameterBlockState],
        composition: &RowComposition<'_>,
        nodes: usize,
    ) -> Result<Array2<f64>, String> {
        let p = block_slices(self, block_states).total;
        let zero = || vec![Array1::<f64>::zeros(p); nodes];
        let sum = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |range| -> Result<_, String> {
                let mut sum = zero();
                for row in range.filter(|&row| self.weights[row] > 0.0) {
                    let inputs = rigid_row_inputs(self, block_states, row, CONTEXT)?;
                    let primaries = rigid_row_kernel_primaries::<
                        STATIC_SLOPE_PRIMARIES,
                        AnchoredStaticSlopeGeometry,
                    >(self, block_states, row)?;
                    let zeta = composition.row(row, 1)?;
                    let mixed =
                        AnchoredStaticSlopeGeometry::row_primary_mixed_in_law(&primaries, &inputs)?;
                    for (mixed, node) in mixed.iter().zip(&mut sum) {
                        zeta.add_score(-1.0, &Array1::from_vec(mixed.to_vec()), node);
                    }
                }
                Ok(sum)
            },
            |mut left, right| {
                for (total, part) in left.iter_mut().zip(&right) {
                    *total += part;
                }
                Ok(left)
            },
        )?
        .unwrap_or_else(zero);
        Ok(Array2::from_shape_fn((nodes, p), |(node, a)| sum[node][a]))
    }
}

/// Apply the Murphy–Topel correction in place to a fitted survival
/// marginal-slope covariance, or declare why it was withheld.
///
/// `raw_z` is the score BEFORE the calibration (what the first stage regressed)
/// and `a_block` is the conditioning span the calibration was fit against — the
/// two inputs `generated_regressor_correction` needs beside `s` and the naive
/// covariance. `law_build` records the law compressed from the calibrated score,
/// where the fit is anchored on one.
pub(crate) fn apply_survival_generated_regressor_correction(
    family: &SurvivalMarginalSlopeFamily,
    calibration: &LatentZConditionalCalibration,
    fit: &mut UnifiedFitResult,
    law_build: Option<&EmpiricalZGridBuild>,
    raw_z: ArrayView1<'_, f64>,
    a_block: ArrayView2<'_, f64>,
) -> Result<(), String> {
    let Some(naive) = fit.covariance_conditional.as_ref() else {
        // No covariance was computed, so there is nothing to correct and
        // nothing to withhold. `Some` on the declined field must always mean "a
        // covariance existed and was taken away".
        return Ok(());
    };
    if naive.nrows() != naive.ncols() {
        return Err(format!(
            "survival marginal-slope generated-regressor: covariance_conditional must be \
             square, got {}×{}",
            naive.nrows(),
            naive.ncols()
        ));
    }
    let p_beta = naive.nrows();
    let (sensitivity, law_influence) =
        match family.rigid_score_zeta_sensitivity(&fit.block_states, p_beta, law_build) {
            Ok(channels) => channels,
            Err(reason) => {
                // The correction is unavailable for this fit's shape. Withhold
                // the covariance and SAY SO on the fit's own payload — the
                // uncorrected one omits exactly the first-stage uncertainty the
                // correction exists to add, so it would ship intervals that are
                // too narrow and indistinguishable from corrected ones
                // (gam#2718). The point estimates are unaffected and published.
                withhold_covariance(fit, reason);
                return Ok(());
            }
        };
    let correction = match law_influence.as_ref() {
        Some(influence) => calibration.generated_regressor_correction_with_measure_influence(
            sensitivity.view(),
            raw_z,
            a_block,
            family.weights.view(),
            naive.view(),
            influence.view(),
        ),
        None => calibration.generated_regressor_correction(
            sensitivity.view(),
            raw_z,
            a_block,
            naive.view(),
        ),
    }?;
    // gam#2943: the correction applies to the one published covariance store,
    // whose standard errors derive from it (#2955).
    fit.add_coefficient_covariance_correction(&correction)
        .map_err(|err| format!("survival marginal-slope generated-regressor: {err}"))?;
    log::debug!(
        "[survival-marginal-slope latent-z] Murphy–Topel generated-regressor SE correction \
         applied: p_beta={p_beta} theta1_dim={} max_diag_inflation={:.3e}",
        calibration.theta1_dim(),
        (0..p_beta)
            .map(|i| correction[[i, i]])
            .fold(0.0_f64, f64::max),
    );
    Ok(())
}

fn withhold_covariance(fit: &mut UnifiedFitResult, unavailable_channel: String) {
    let Some(given_first_stage) = fit.covariance_conditional.take() else {
        return;
    };
    fit.covariance_corrected = None;
    if let Some(inference) = fit.inference.as_mut() {
        inference.factorized_standard_errors = None;
        inference.smoothing_correction_factorized = None;
    }
    let declined = gam_solve::estimate::CovarianceDeclined::
        SurvivalMarginalSlopeGeneratedRegressorSensitivityUnavailable {
            unavailable_channel,
            given_first_stage,
        };
    log::debug!("[survival-marginal-slope latent-z] {}", declined.explain());
    fit.artifacts.covariance_declined = Some(declined);
}

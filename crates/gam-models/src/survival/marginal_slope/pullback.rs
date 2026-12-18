//! The block a design hyperparameter moves.

use super::*;

impl SurvivalMarginalSlopeFamily {
    /// Resolve psi block info: (block_idx, local_idx, p_block, label).
    pub(crate) fn psi_block_info(
        &self,
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
    ) -> Result<Option<(usize, usize, usize, &'static str)>, String> {
        let Some((block_idx, local_idx)) = psi_derivative_location(derivative_blocks, psi_index)
        else {
            return Ok(None);
        };
        match block_idx {
            1 => Ok(Some((
                block_idx,
                local_idx,
                self.marginal_design.ncols(),
                "SurvivalMarginalSlope marginal",
            ))),
            2 => {
                // A slope tensored against a follow-up margin differentiates its
                // covariate factor, and the family lifts each covariate row onto the
                // three channel designs itself (gam#2767).
                let coefficient_width = self.slope_layout.coefficient_design().ncols();
                let width = match self.slope_layout.time_margin() {
                    Some(margin) => coefficient_width / margin.width(),
                    None => coefficient_width,
                };
                Ok(Some((block_idx, local_idx, width, "SurvivalMarginalSlope slope")))
            }
            _ => Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "survival marginal-slope psi: only baseline/slope spatial blocks are supported, got block {block_idx}"
                ),
            }
            .into()),
        }
    }
}

//! Score-warp and slope-surface evaluation: querying score-basis
//! dimensions, evaluating the local-cubic score warp at a row, projecting
//! the observed/integration score onto the basis, and reading the per-row
//! slope surface values.

use super::*;

impl SurvivalMarginalSlopeFamily {
    #[inline]
    pub(crate) fn probit_frailty_scale(&self) -> f64 {
        probit_frailty_scale(self.gaussian_frailty_sd)
    }

    #[inline]
    pub(crate) fn score_dim(&self) -> usize {
        assert_eq!(self.score_covariance.dim(), self.z.ncols());
        self.z.ncols()
    }

    pub(crate) fn score_warp_beta_for_coord(
        &self,
        beta_h: &Array1<f64>,
        coord: usize,
    ) -> Result<Array1<f64>, String> {
        let runtime = self
            .score_warp
            .as_ref()
            .ok_or_else(|| "missing survival score-warp runtime".to_string())?;
        Ok(score_warp_component_beta(runtime, beta_h.view(), coord)?.to_owned())
    }

    pub(crate) fn observed_score_projection(&self, row: usize) -> f64 {
        if self.score_dim() == 1 {
            self.z[[row, 0]]
        } else {
            self.z.row(row).sum()
        }
    }

    pub(crate) fn per_z_slope_active(&self) -> bool {
        self.score_dim() > 1 && self.slope_layout.is_per_score()
    }

    pub(crate) fn slope_row_workspace(&self) -> Result<SlopeRowWorkspace, String> {
        self.slope_layout.row_workspace(self.score_dim())
    }

    pub(crate) fn fill_slope_values_for_row(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        workspace: &mut SlopeRowWorkspace,
    ) -> Result<(), String> {
        if self.per_z_slope_active() {
            return self.slope_layout.fill_per_score_row(
                row,
                block_states[2].beta.view(),
                workspace,
            );
        }
        if block_states[2].eta.len() != self.n {
            return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                reason: format!(
                    "shared survival marginal-slope slope eta length {} does not match n={}",
                    block_states[2].eta.len(),
                    self.n,
                ),
            }
            .into());
        }
        self.slope_layout
            .fill_shared_values(block_states[2].eta[row], workspace)
    }

    /// `1ᵀΣ(a_row)1`, the whole covariance dependence of the SHARED slope
    /// lane: with one slope `g` shared across all `K` scores the row's variance
    /// is `g²·1ᵀΣ1`, so the row program needs this scalar and nothing else.
    ///
    /// Row-indexed since gam#2766. It is the cached quadratic form of that row's
    /// own covariance, so a pooled field returns the same number for every row
    /// exactly as before.
    pub(crate) fn shared_slope_covariance_scale(&self, row: usize) -> f64 {
        self.score_covariance.at_row(row).ones_quadratic_form()
    }

    pub(crate) fn exact_shared_score_summary(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        context: &str,
    ) -> Result<(f64, f64), String> {
        let k = self.score_dim();
        let z_sum = if k == 1 {
            self.z[[row, 0]]
        } else {
            self.z.row(row).sum()
        };
        let slope_eta_len = block_states[2].eta.len();
        if k > 1 && slope_eta_len != self.n {
            return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                reason: format!(
                    "{context}: survival marginal-slope exact shared-slope calculus for K={k} requires one slope eta per row (n={}); got eta len {slope_eta_len}. Per-z slope derivatives require a {}-primary row kernel.",
                    self.n,
                    3 + k
                ),
            }
            .into());
        }
        Ok((z_sum, self.shared_slope_covariance_scale(row)))
    }
}

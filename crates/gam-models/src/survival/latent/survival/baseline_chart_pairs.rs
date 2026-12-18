//! A latent family's terms along its baseline-chart axes: first order (#2714), axis pairs
//! (#2677) and their coefficient motion (#4510).
//!
//! The chart moves the additive time offsets, by `d_a = ∂q_i/∂θ_a` and `d_ab = ∂²q_i/∂θ_a∂θ_b`, and
//! one axis of a loaded/unloaded chart is instead the log scale `ln m` of the background. Both are
//! seeds `s_a` of the row's log-likelihood `ℓ_i`, so every term is a derivative of `ℓ_i` along them.

use super::*;
use crate::survival::construction::SurvivalBaselineOffsetGeometry;

pub(super) trait LatentChartPasses: LatentRowFamily {
    /// Refuses a chart without one of `axes`, or one realized over other rows.
    fn require_chart_axes(
        &self,
        rows: &SurvivalBaselineOffsetGeometry,
        axes: &[usize],
    ) -> Result<(), String> {
        let (n, dim) = (self.row_weights().len(), rows.theta.len());
        if axes.iter().all(|&axis| axis < dim)
            && rows.offset_exit_theta_first.dim() == (n, dim)
            && rows.offset_exit_theta_second.dim() == (n, dim, dim)
        {
            return Ok(());
        }
        Err(format!(
            "latent {} baseline chart axes {axes:?} are outside a {dim}-coordinate chart with first partials {:?} and second partials {:?} for {n} observations",
            Self::LABEL,
            rows.offset_exit_theta_first.dim(),
            rows.offset_exit_theta_second.dim(),
        ))
    }

    /// `s_a`: the background's scale, or `d_a` over the primaries this family's time designs move.
    fn chart_seed(
        &self,
        rows: &SurvivalBaselineOffsetGeometry,
        row: usize,
        axis: usize,
    ) -> LatentSeed {
        if rows.unloaded.as_ref().is_some_and(|unloaded| unloaded.axis == axis) {
            return LatentSeed::Background;
        }
        let mut direction = [0.0; LATENT_SURVIVAL_PRIMARY_DIM];
        for (primary, _) in self.time_designs() {
            direction[primary] = match primary {
                LATENT_SURVIVAL_PRIMARY_Q_ENTRY => &rows.offset_entry_theta_first,
                LATENT_SURVIVAL_PRIMARY_Q_EXIT => &rows.offset_exit_theta_first,
                LATENT_SURVIVAL_PRIMARY_QDOT_EXIT => &rows.derivative_offset_exit_theta_first,
                _ => &rows.offset_right_theta_first,
            }[[row, axis]];
        }
        LatentSeed::Primaries(direction)
    }

    /// `d_ab`, over the same primaries. It is zero where one of the axes is the background's scale.
    fn chart_second_seed(
        &self,
        rows: &SurvivalBaselineOffsetGeometry,
        row: usize,
        axis_a: usize,
        axis_b: usize,
    ) -> LatentSeed {
        let mut direction = [0.0; LATENT_SURVIVAL_PRIMARY_DIM];
        for (primary, _) in self.time_designs() {
            direction[primary] = match primary {
                LATENT_SURVIVAL_PRIMARY_Q_ENTRY => &rows.offset_entry_theta_second,
                LATENT_SURVIVAL_PRIMARY_Q_EXIT => &rows.offset_exit_theta_second,
                LATENT_SURVIVAL_PRIMARY_QDOT_EXIT => &rows.derivative_offset_exit_theta_second,
                _ => &rows.offset_right_theta_second,
            }[[row, axis_a, axis_b]];
        }
        LatentSeed::Primaries(direction)
    }

    /// Fixed-β first-order terms of baseline-chart axis `axis` (#2714):
    ///
    /// ```text
    ///   V_θ = −Σ_i w_i ∂_s ℓ_i,
    ///   g_θ = −Σ_i w_i X_iᵀ ∇∂_s ℓ_i,
    ///   H_θ = −Σ_i w_i X_iᵀ (∇²∂_s ℓ_i) X_i.
    /// ```
    ///
    /// The Jeffreys information is the observed Hessian, so `H_θ` is also its explicit θ-derivative.
    fn baseline_theta_psi_terms_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis: usize,
    ) -> Result<gam_problem::ExactNewtonJointPsiTerms, String> {
        self.require_chart_axes(rows, &[axis])?;
        let (objective_psi, score_psi, hessian_psi) =
            self.sum_channels(block_states, "baseline psi terms", |at| {
                let (value, gradient, information) =
                    at.along(&[self.chart_seed(rows, at.row_idx, axis)])?;
                Ok((-value, -gradient, information))
            })?;
        Ok(gam_problem::ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi,
            hessian_psi_operator: None,
        })
    }

    /// `D_β H_θ[u] = −Σ_i w_i X_iᵀ (∇²∂_s∂_{X_i u} ℓ_i) X_i` for baseline-chart axis `axis` (#2714):
    /// the mixed information derivative the explicit Jeffreys score and curvature read along every
    /// coefficient axis.
    fn baseline_theta_hessian_directional_derivative_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        self.require_chart_axes(rows, &[axis])?;
        let slices = self.slices_for("baseline psi dH", &[d_beta_flat])?;
        self.sum_information(block_states, "baseline psi information derivative", |at| {
            at.information_along(&[
                self.chart_seed(rows, at.row_idx, axis),
                self.coefficient_seed(at.row_idx, &slices, d_beta_flat),
            ])
        })
    }

    /// Fixed-β second-order terms of baseline-chart axes `a` and `b` (#2677):
    ///
    /// ```text
    ///   V_ab = −Σ_i w_i ℓ_i,ab,   g_ab = −Σ_i w_i X_iᵀ ∇ℓ_i,ab,   H_ab = −Σ_i w_i X_iᵀ (∇²ℓ_i,ab) X_i,
    ///   ℓ_i,ab = ∂_{s_a}∂_{s_b} ℓ_i + ∂_{d_ab} ℓ_i.
    /// ```
    fn baseline_theta_psisecond_order_terms_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis_i: usize,
        axis_j: usize,
    ) -> Result<gam_problem::ExactNewtonJointPsiSecondOrderTerms, String> {
        self.require_chart_axes(rows, &[axis_i, axis_j])?;
        let (objective_psi_psi, score_psi_psi, hessian_psi_psi) =
            self.sum_channels(block_states, "baseline psi pair terms", |at| {
                let (value, gradient, information) = at.along(&[
                    self.chart_seed(rows, at.row_idx, axis_i),
                    self.chart_seed(rows, at.row_idx, axis_j),
                ])?;
                let (bent_value, bent_gradient, bent_information) =
                    at.along(&[self.chart_second_seed(rows, at.row_idx, axis_i, axis_j)])?;
                Ok((
                    -(value + bent_value),
                    -(gradient + bent_gradient),
                    information + bent_information,
                ))
            })?;
        Ok(gam_problem::ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi,
            score_psi_psi,
            hessian_psi_psi,
            hessian_psi_psi_operator: None,
        })
    }

    /// `{D_β ∂²_{ψ_iψ_j}H[e_a]}` over every coefficient axis (#4510): the
    /// coefficient motion of [`Self::baseline_theta_psisecond_order_terms_dense`]'s
    /// information derivative, which an armed Jeffreys curvature reads for every
    /// active chart pair. Differentiating that pair's row kernel once more in β
    /// adds one seed and nothing else.
    fn baseline_theta_psisecond_order_hessian_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis_i: usize,
        axis_j: usize,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.require_chart_axes(rows, &[axis_i, axis_j])?;
        self.joint_hessian_axes_from_primary_lifts(
            block_states,
            "baseline psi pair coefficient motion",
            |at, seed| {
                let along_both = at.information_along(&[
                    self.chart_seed(rows, at.row_idx, axis_i),
                    self.chart_seed(rows, at.row_idx, axis_j),
                    seed,
                ])?;
                let bent = self.chart_second_seed(rows, at.row_idx, axis_i, axis_j);
                Ok(along_both + at.information_along(&[bent, seed])?)
            },
        )
    }

    /// `{∂_ψ D²_βH[v, e_a]}` over every coefficient axis (#4510): the mixed third
    /// information derivative the ψ-moving Jeffreys completion reads. The chart axis is one more
    /// seed of the same row.
    fn baseline_theta_psihessian_second_directional_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.require_chart_axes(rows, &[axis])?;
        let slices = self.slices_for("baseline psi d2H", &[d_beta_flat])?;
        self.joint_hessian_axes_from_primary_lifts(
            block_states,
            "baseline psi second coefficient motion",
            |at, seed| {
                at.information_along(&[
                    self.chart_seed(rows, at.row_idx, axis),
                    self.coefficient_seed(at.row_idx, &slices, d_beta_flat),
                    seed,
                ])
            },
        )
    }
}

impl<F: LatentRowFamily> LatentChartPasses for F {}

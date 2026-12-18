//! A latent family's terms along its baseline-chart axes: first order (#2714), axis pairs
//! (#2677) and their coefficient motion (#4510).
//!
//! The chart moves the additive time offsets, by `d_a = ∂q_i/∂θ_a` and `d_ab = ∂²q_i/∂θ_a∂θ_b`, and
//! one axis of a loaded/unloaded chart is instead the log scale `ln m` of the background. Both are
//! seeds `s_a` of the row's log-likelihood `ℓ_i`, so every term is the loss of derivatives of `ℓ_i`
//! along them ([`LatentRowFamily::loss`]), or a derivative of that loss in the coefficients.

use super::*;
use crate::survival::construction::SurvivalBaselineOffsetGeometry;
use smallvec::smallvec;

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

    /// The primaries that a chart moves, those this family has a time design for.
    fn charted_primaries(&self) -> impl Iterator<Item = usize> {
        let designs = self.time_designs();
        (0..designs.len()).filter(move |&primary| designs[primary].is_some())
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
        for primary in self.charted_primaries() {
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
        for primary in self.charted_primaries() {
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
        let (objective_psi, score_psi, hessian_psi) = self
            .loss_to_second_order(block_states, |row| {
                smallvec![smallvec![self.chart_seed(rows, row, axis)]]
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
        self.loss(block_states, |row| smallvec![smallvec![self.chart_seed(rows, row, axis)]])?
            .hessian_along(d_beta_flat)
    }

    /// The seeds of `ℓ_i,ab = ∂_{s_a}∂_{s_b} ℓ_i + ∂_{d_ab} ℓ_i`.
    fn chart_pair_terms(
        &self,
        rows: &SurvivalBaselineOffsetGeometry,
        row: usize,
        axis_a: usize,
        axis_b: usize,
    ) -> LatentTerms {
        smallvec![
            smallvec![self.chart_seed(rows, row, axis_a), self.chart_seed(rows, row, axis_b)],
            smallvec![self.chart_second_seed(rows, row, axis_a, axis_b)],
        ]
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
        let (objective_psi_psi, score_psi_psi, hessian_psi_psi) = self
            .loss_to_second_order(block_states, |row| {
                self.chart_pair_terms(rows, row, axis_i, axis_j)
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
    /// active chart pair.
    fn baseline_theta_psisecond_order_hessian_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis_i: usize,
        axis_j: usize,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.require_chart_axes(rows, &[axis_i, axis_j])?;
        self.loss(block_states, |row| self.chart_pair_terms(rows, row, axis_i, axis_j))?
            .along_each(&[])
    }

    /// `{∂_ψ D²_βH[v, e_a]}` over every coefficient axis (#4510): the mixed third
    /// information derivative the ψ-moving Jeffreys completion reads.
    fn baseline_theta_psihessian_second_directional_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.require_chart_axes(rows, &[axis])?;
        self.loss(block_states, |row| smallvec![smallvec![self.chart_seed(rows, row, axis)]])?
            .along_each(&[d_beta_flat])
    }
}

impl<F: LatentRowFamily> LatentChartPasses for F {}

/// A latent family's motion along its ψ axes, all of them axes of its baseline chart.
pub(super) struct LatentChartMotion<F> {
    pub(super) family: F,
    pub(super) states: Vec<ParameterBlockState>,
    /// The chart and the axis in it that each ψ stands for.
    pub(super) axes: Vec<(Arc<SurvivalBaselineOffsetGeometry>, usize)>,
}

impl<F: LatentRowFamily + Send> gam_problem::ExactNewtonJointPsiWorkspace
    for LatentChartMotion<F>
{
    fn first_order_terms(
        &self,
        psi: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        let (chart, axis) = &self.axes[psi];
        self.family.baseline_theta_psi_terms_dense(&self.states, chart, *axis).map(Some)
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        let ((chart, i), (_, j)) = (&self.axes[psi_i], &self.axes[psi_j]);
        self.family
            .baseline_theta_psisecond_order_terms_dense(&self.states, chart, *i, *j)
            .map(Some)
    }

    fn hessian_directional_derivative(
        &self,
        psi: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<gam_problem::DriftDerivResult>, String> {
        let (chart, axis) = &self.axes[psi];
        self.family
            .baseline_theta_hessian_directional_derivative_dense(
                &self.states,
                chart,
                *axis,
                direction,
            )
            .map(|drift| Some(gam_problem::DriftDerivResult::Dense(drift)))
    }

    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let (chart, axis) = &self.axes[psi];
        self.family
            .baseline_theta_psihessian_second_directional_axes_dense(
                &self.states,
                chart,
                *axis,
                direction,
            )
            .map(Some)
    }

    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let ((chart, i), (_, j)) = (&self.axes[psi_i], &self.axes[psi_j]);
        self.family
            .baseline_theta_psisecond_order_hessian_axes_dense(&self.states, chart, *i, *j)
            .map(Some)
    }
}

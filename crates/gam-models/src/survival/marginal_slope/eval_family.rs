//! The motions of the location index along the baseline chart, and the trace-contracted ψ derivatives
//! a priced Jeffreys completion reads.

use super::*;

impl SurvivalMarginalSlopeFamily {
    pub(crate) fn rigid_baseline_geometry(
        &self,
    ) -> Result<&crate::survival::construction::SurvivalMarginalSlopeOffsetGeometry, String> {
        self.family_hyper.baseline_geometry.as_deref().ok_or_else(|| {
            "survival marginal-slope baseline family derivative requested without frozen baseline geometry"
                .to_string()
        })
    }

    /// The baseline chart moves the OFFSET channels of the location index only.
    /// It cannot move the slope, so every slope primary of the frame is exactly
    /// zero here whichever frame is in play.
    pub(crate) fn rigid_baseline_primary_first<const P: usize>(
        geometry: &crate::survival::construction::SurvivalMarginalSlopeOffsetGeometry,
        row: usize,
        axis: usize,
    ) -> Result<[f64; P], String> {
        if axis >= geometry.theta.len() {
            return Err(format!(
                "survival marginal-slope baseline axis {axis} is out of range for {} coordinates",
                geometry.theta.len(),
            ));
        }
        let mut direction = [0.0; P];
        direction[PRIMARY_Q0] = geometry.offset_entry_theta_first[[row, axis]];
        direction[PRIMARY_Q1] = geometry.offset_exit_theta_first[[row, axis]];
        direction[PRIMARY_QD1] = geometry.derivative_offset_exit_theta_first[[row, axis]];
        Ok(direction)
    }

    pub(crate) fn rigid_baseline_primary_second<const P: usize>(
        geometry: &crate::survival::construction::SurvivalMarginalSlopeOffsetGeometry,
        row: usize,
        axis: usize,
        other_axis: usize,
    ) -> Result<[f64; P], String> {
        if axis >= geometry.theta.len() || other_axis >= geometry.theta.len() {
            return Err(format!(
                "survival marginal-slope baseline pair ({axis}, {other_axis}) is out of range for {} coordinates",
                geometry.theta.len(),
            ));
        }
        let mut direction = [0.0; P];
        direction[PRIMARY_Q0] = geometry.offset_entry_theta_second[[row, axis, other_axis]];
        direction[PRIMARY_Q1] = geometry.offset_exit_theta_second[[row, axis, other_axis]];
        direction[PRIMARY_QD1] =
            geometry.derivative_offset_exit_theta_second[[row, axis, other_axis]];
        Ok(direction)
    }

    /// The primary motions of a pair of baseline-chart coordinates: the first
    /// motion of each and their second motion.
    pub(crate) fn rigid_baseline_pair_shifts<const P: usize>(
        geometry: &crate::survival::construction::SurvivalMarginalSlopeOffsetGeometry,
        row: usize,
        axis: usize,
        other_axis: usize,
    ) -> Result<RowDirections<P>, String> {
        let first = Self::rigid_baseline_primary_first(geometry, row, axis)?;
        let other = Self::rigid_baseline_primary_first(geometry, row, other_axis)?;
        let second = Self::rigid_baseline_primary_second(geometry, row, axis, other_axis)?;
        Ok(RowDirections { pair: Some((first, other)), single: Some(second) })
    }

    /// The outer row measure as one weight per row: a retained row carries its
    /// Horvitz–Thompson weight and a row the measure leaves out carries zero.
    pub(crate) fn rigid_third_row_weights(&self, options: &BlockwiseFitOptions) -> Vec<f64> {
        let mut weights = vec![0.0; self.n];
        for row in crate::marginal_slope_shared::outer_weighted_rows(options, self.n) {
            weights[row.index] = row.weight;
        }
        weights
    }

    /// Exact fifth likelihood derivatives exist for the rigid shared-slope row
    /// program only: no per-score slope, score warp, link deviation, influence
    /// absorber or time wiggle. A declared latent law has them too (gam#2945).
    pub(crate) fn rigid_third_information_available(&self) -> bool {
        !(self.per_z_slope_active() || self.flex_active() || self.flex_timewiggle_active())
    }

    /// Whether [`Self::baseline_contracted_trace_hessian_psi_with_options`] serves this frame: the
    /// rigid time-constant slope on the standard-normal law, the frame with closed-form fifth and
    /// sixth likelihood derivatives. A declared latent law prices no completion, whose
    /// contractions read sixth derivatives through the anchor root.
    pub(crate) fn baseline_contracted_trace_hessian_psi_available(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<bool, String> {
        Ok(self.rigid_third_information_available()
            && !self.anchored_law_active()
            && !self.slope_is_follow_up_varying()
            && !self.effective_flex_active(block_states)?)
    }

    /// `⟨W, ∂_θ H²[e_a, e_b]⟩` for a baseline-chart coordinate `θ` under the outer row measure, or
    /// `⟨W, ∂_θ H³[v, e_a, e_b]⟩` with a coefficient direction `v` (gam#2930). The chart moves the
    /// offsets of the location index and leaves the row Jacobian fixed. `None` on a frame
    /// [`Self::baseline_contracted_trace_hessian_psi_available`] declines.
    pub(crate) fn baseline_contracted_trace_hessian_psi_with_options(
        &self,
        block_states: &[ParameterBlockState],
        axis: usize,
        weight: &Array2<f64>,
        direction: Option<&Array1<f64>>,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Array2<f64>>, String> {
        if !self.baseline_contracted_trace_hessian_psi_available(block_states)? {
            return Ok(None);
        }
        let geometry = self.rigid_baseline_geometry()?;
        let direction =
            direction.map(|v| self.finite_flat_direction(block_states, v)).transpose()?;
        let row_weights = self.rigid_third_row_weights(options);
        let kernel =
            SurvivalMarginalSlopeRowKernel::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>::new(
                self.clone(),
                block_states.to_vec(),
            );
        kernel
            .contracted_trace_hessian_along(weight, &row_weights, |row| {
                let shift = Self::rigid_baseline_primary_first(geometry, row, axis)?;
                Ok(match direction {
                    Some(v) => RowDirections {
                        pair: Some((kernel.jacobian_action(row, v), shift)),
                        single: None,
                    },
                    None => RowDirections { pair: None, single: Some(shift) },
                })
            })
            .map(Some)
    }

    /// `⟨W, ∂²_θθ' H²[e_a, e_b]⟩` for a pair of baseline-chart coordinates under the outer row
    /// measure (gam#2930).
    pub(crate) fn baseline_contracted_trace_hessian_psi_pair_with_options(
        &self,
        block_states: &[ParameterBlockState],
        axis: usize,
        other_axis: usize,
        weight: &Array2<f64>,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Array2<f64>>, String> {
        if !self.baseline_contracted_trace_hessian_psi_available(block_states)? {
            return Ok(None);
        }
        let geometry = self.rigid_baseline_geometry()?;
        let row_weights = self.rigid_third_row_weights(options);
        SurvivalMarginalSlopeRowKernel::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>::new(
            self.clone(),
            block_states.to_vec(),
        )
        .contracted_trace_hessian_along(weight, &row_weights, |row| {
            Self::rigid_baseline_pair_shifts(geometry, row, axis, other_axis)
        })
        .map(Some)
    }

    /// Whether [`Self::design_contracted_trace_hessian_psi_with_options`] serves design axis
    /// `psi_index`: a ψ block on the frame [`Self::baseline_contracted_trace_hessian_psi_available`]
    /// serves (gam#2930).
    pub(crate) fn design_contracted_trace_hessian_psi_available(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
    ) -> Result<bool, String> {
        Ok(self.baseline_contracted_trace_hessian_psi_available(block_states)?
            && self.psi_block_info(derivative_blocks, psi_index)?.is_some())
    }

    /// `⟨W, ∂_ψ H²[e_a, e_b]⟩` for a design coordinate ψ under the outer row measure, or
    /// `⟨W, ∂_ψ H³[v, e_a, e_b]⟩` with a coefficient direction `v` (gam#2930). `None` on a frame or
    /// axis [`Self::design_contracted_trace_hessian_psi_available`] declines.
    pub(crate) fn design_contracted_trace_hessian_psi_with_options(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        weight: &Array2<f64>,
        direction: Option<&Array1<f64>>,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Array2<f64>>, String> {
        if !self.baseline_contracted_trace_hessian_psi_available(block_states)? {
            return Ok(None);
        }
        let direction =
            direction.map(|v| self.finite_flat_direction(block_states, v)).transpose()?;
        let row_weights = self.rigid_third_row_weights(options);
        SurvivalMarginalSlopeRowKernel::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>::new(
            self.clone(),
            block_states.to_vec(),
        )
        .design_contracted_trace_hessian_psi(
            derivative_blocks,
            psi_index,
            weight,
            &row_weights,
            direction,
        )
    }

    /// `⟨W, ∂²_ψψ' H²[e_a, e_b]⟩` for a pair of design coordinates under the outer row measure
    /// (gam#2930).
    pub(crate) fn design_contracted_trace_hessian_psi_pair_with_options(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
        weight: &Array2<f64>,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Array2<f64>>, String> {
        if !self.baseline_contracted_trace_hessian_psi_available(block_states)? {
            return Ok(None);
        }
        let row_weights = self.rigid_third_row_weights(options);
        SurvivalMarginalSlopeRowKernel::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>::new(
            self.clone(),
            block_states.to_vec(),
        )
        .design_contracted_trace_hessian_psi_pair(derivative_blocks, psi_i, psi_j, weight, &row_weights)
    }

    /// A flat coefficient direction as a finite contiguous slice of the joint width.
    pub(super) fn finite_flat_direction<'direction>(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &'direction Array1<f64>,
    ) -> Result<&'direction [f64], String> {
        let total = block_slices(self, block_states).total;
        d_beta_flat
            .as_slice()
            .filter(|direction| {
                direction.len() == total && direction.iter().all(|value| value.is_finite())
            })
            .ok_or_else(|| {
                format!(
                    "survival marginal-slope third information derivative needs a finite contiguous coefficient direction of length {total}"
                )
            })
    }
}

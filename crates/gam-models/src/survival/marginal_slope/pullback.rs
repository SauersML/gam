//! The pullback of a primary-space Hessian through a row's designs, and the block a design
//! hyperparameter moves.

use super::*;

impl SurvivalMarginalSlopeFamily {
    /// Accumulate the pullback of a primary-space Hessian into coefficient-space.
    ///
    /// Writes directly into `target` subslices via sparse-aware row primitives —
    /// no dense row buffers or temporary blocks are allocated.
    pub(crate) fn add_pullback_primary_hessian(
        &self,
        target: &mut Array2<f64>,
        row: usize,
        slices: &BlockSlices,
        primary_hessian: &Array2<f64>,
    ) {
        let h = primary_hessian;
        let time_designs = [
            &self.design_entry,
            &self.design_exit,
            &self.design_derivative_exit,
        ];

        // time-time block: Σ_{a,b} H[a,b] * time_a_row ⊗ time_b_row
        for a in 0..3 {
            for b in 0..3 {
                let alpha = h[[a, b]];
                if alpha == 0.0 {
                    continue;
                }
                time_designs[a]
                    .row_outer_into_view(
                        row,
                        time_designs[b],
                        alpha,
                        target.slice_mut(s![slices.time.clone(), slices.time.clone()]),
                    )
                    .expect("time block row_outer_into dimension mismatch");
            }
        }

        // marginal-marginal block: (H[0,0]+H[0,1]+H[1,0]+H[1,1]) * m_row ⊗ m_row
        self.marginal_design
            .syr_row_into_view(
                row,
                h[[0, 0]] + h[[0, 1]] + h[[1, 0]] + h[[1, 1]],
                target.slice_mut(s![slices.marginal.clone(), slices.marginal.clone()]),
            )
            .expect("marginal syr_row_into dimension mismatch");

        // Every slope contribution below runs once per follow-up CHANNEL —
        // exactly one for a time-constant slope, three (`g₀`, `g₁`, `ġ₁`) for a
        // follow-up-varying one, each against its own design (gam#2765).
        let slope_channels = self.slope_layout.primary_channels();
        let slope_designs = slope_channels.as_slice();

        // slope-slope block: Σ_{c,d} H[c,d] * g_c_row ⊗ g_d_row
        for &(left_primary, left_design) in slope_designs {
            for &(right_primary, right_design) in slope_designs {
                let alpha = h[[left_primary, right_primary]];
                if alpha == 0.0 {
                    continue;
                }
                let block =
                    target.slice_mut(s![slices.slope.clone(), slices.slope.clone()]);
                if left_primary == right_primary {
                    left_design
                        .syr_row_into_view(row, alpha, block)
                        .expect("slope syr_row_into dimension mismatch");
                } else {
                    left_design
                        .row_outer_into_view(row, right_design, alpha, block)
                        .expect("slope channel row_outer_into dimension mismatch");
                }
            }
        }

        // marginal-slope block: Σ_c (H[0,c]+H[1,c]) * m_row ⊗ g_c_row  (+ transpose)
        for &(slope_primary, slope_design) in slope_designs {
            let alpha_mg = h[[0, slope_primary]] + h[[1, slope_primary]];
            if alpha_mg == 0.0 {
                continue;
            }
            self.marginal_design
                .row_outer_into_view(
                    row,
                    slope_design,
                    alpha_mg,
                    target.slice_mut(s![slices.marginal.clone(), slices.slope.clone()]),
                )
                .expect("marginal-slope row_outer_into dimension mismatch");
            slope_design
                .row_outer_into_view(
                    row,
                    &self.marginal_design,
                    alpha_mg,
                    target.slice_mut(s![slices.slope.clone(), slices.marginal.clone()]),
                )
                .expect("slope-marginal row_outer_into dimension mismatch");
        }

        // time-slope block: Σ_c H[a,c] * time_a_row ⊗ g_c_row  (+ transpose)
        for &(slope_primary, slope_design) in slope_designs {
            for a in 0..3 {
                let alpha = h[[a, slope_primary]];
                if alpha == 0.0 {
                    continue;
                }
                time_designs[a]
                    .row_outer_into_view(
                        row,
                        slope_design,
                        alpha,
                        target.slice_mut(s![slices.time.clone(), slices.slope.clone()]),
                    )
                    .expect("time-slope row_outer_into dimension mismatch");
                slope_design
                    .row_outer_into_view(
                        row,
                        time_designs[a],
                        alpha,
                        target.slice_mut(s![slices.slope.clone(), slices.time.clone()]),
                    )
                    .expect("slope-time row_outer_into dimension mismatch");
            }
        }

        // time-marginal block: (H[a,0]+H[a,1]) * time_a_row ⊗ m_row  (+ transpose)
        for a in 0..3 {
            let alpha = h[[a, 0]] + h[[a, 1]];
            if alpha == 0.0 {
                continue;
            }
            time_designs[a]
                .row_outer_into_view(
                    row,
                    &self.marginal_design,
                    alpha,
                    target.slice_mut(s![slices.time.clone(), slices.marginal.clone()]),
                )
                .expect("time-marginal row_outer_into dimension mismatch");
            self.marginal_design
                .row_outer_into_view(
                    row,
                    time_designs[a],
                    alpha,
                    target.slice_mut(s![slices.marginal.clone(), slices.time.clone()]),
                )
                .expect("marginal-time row_outer_into dimension mismatch");
        }
    }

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

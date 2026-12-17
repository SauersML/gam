//! The row's location indices through the time wiggle.

use super::*;

impl SurvivalMarginalSlopeFamily {
    pub(crate) fn flex_timewiggle_active(&self) -> bool {
        self.time_wiggle_ncols > 0
    }

    pub(crate) fn time_wiggle_range(&self) -> std::ops::Range<usize> {
        let p_total = self.design_exit.ncols();
        let p_w = self.time_wiggle_ncols.min(p_total);
        (p_total - p_w)..p_total
    }

    /// The entry index `q₀`, the exit index `q₁` and the exit index's time derivative `q̇₁` of one row,
    /// through the time wiggle where one is active: `q = h + B(h)·γ` and `q̇₁ = (1 + B′(h₁)·γ)·ḣ₁`.
    pub(crate) fn row_dynamic_q_values(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
    ) -> Result<SurvivalMarginalSlopeDynamicRowValues, String> {
        let beta_time = &block_states[0].beta;
        let marginal = block_states[1].eta[row];
        let (Some(knots), Some(degree), true) = (
            self.time_wiggle_knots.as_ref(),
            self.time_wiggle_degree,
            self.flex_timewiggle_active(),
        ) else {
            return Ok(SurvivalMarginalSlopeDynamicRowValues {
                q0: self.design_entry.dot_row(row, beta_time) + self.offset_entry[row] + marginal,
                q1: self.design_exit.dot_row(row, beta_time) + self.offset_exit[row] + marginal,
                qd1: self.design_derivative_exit.dot_row(row, beta_time)
                    + self.derivative_offset_exit[row],
            });
        };
        let tail = self.time_wiggle_range();
        let base = beta_time.slice(s![..tail.start]);
        let gamma = beta_time.slice(s![tail.clone()]);
        let base_index = |design: &DesignMatrix| -> Result<f64, String> {
            let chunk = design
                .try_row_chunk(row..row + 1)
                .map_err(|error| format!("survival marginal-slope time design row {row}: {error}"))?;
            Ok(chunk.row(0).slice(s![..tail.start]).dot(&base))
        };
        let wiggle = |h: f64, order: usize| -> Result<f64, String> {
            let seed = Array1::from_elem(1, h);
            let basis =
                monotone_wiggle_basis_with_derivative_order(seed.view(), knots, degree, order)?;
            Ok(basis.row(0).dot(&gamma))
        };
        let h0 = base_index(&self.design_entry)? + self.offset_entry[row] + marginal;
        let h1 = base_index(&self.design_exit)? + self.offset_exit[row] + marginal;
        let rate = base_index(&self.design_derivative_exit)? + self.derivative_offset_exit[row];
        Ok(SurvivalMarginalSlopeDynamicRowValues {
            q0: h0 + wiggle(h0, 0)?,
            q1: h1 + wiggle(h1, 0)?,
            qd1: (1.0 + wiggle(h1, 1)?) * rate,
        })
    }
}

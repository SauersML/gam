//! Laws and joint-derivative entry points the survival marginal-slope tests share.

use super::*;
pub(crate) use crate::test_support::{gauss_hermite_probabilists, skewed_grid};

/// The crate's skewed grid as the declared latent law of `rows` rows.
pub(crate) fn skewed_latent_law(rows: usize) -> Arc<SurvivalLatentLaw> {
    let grid = skewed_grid();
    let grid = crate::bms::EmpiricalZGrid::new(grid.nodes, grid.weights, "skewed test law")
        .expect("a valid law");
    Arc::new(
        SurvivalLatentLaw::from_kind(&crate::bms::LatentMeasureKind::GlobalEmpirical { grid }, rows)
            .expect("materialise the law")
            .expect("an empirical law is a law"),
    )
}

impl SurvivalMarginalSlopeFamily {
    /// `∇³ℓ[u]` of a flexible row at its primaries.
    pub(crate) fn flex_row_third(
        &self,
        row: usize,
        states: &[ParameterBlockState],
        u: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        Ok(self.flex_row_at_states(row, states)?.third(u))
    }

    /// `∇⁴ℓ[u, v]` of a flexible row at its primaries.
    pub(crate) fn flex_row_fourth(
        &self,
        row: usize,
        states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        Ok(self.flex_row_at_states(row, states)?.fourth(u, v))
    }

    /// A flexible row at the block states.
    pub(crate) fn flex_row_at_states(
        &self,
        row: usize,
        states: &[ParameterBlockState],
    ) -> Result<FlexRow, String> {
        let q = self.row_dynamic_q_values(row, states)?;
        let flex = self.flex_rows_at(states)?.ok_or("a fit without a deviation")?;
        flex.at(row, [q.q0, q.q1, q.qd1], states[2].eta[row])
    }
}

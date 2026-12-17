//! Laws and joint-derivative entry points the survival marginal-slope tests share.

use super::*;
use crate::custom_family::{CustomFamilyBlockPsiDerivative, CustomFamilyHyperLayout};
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
    /// The ψ workspace at `states` over the design coordinates of `blocks` followed by the family's
    /// own coordinates.
    pub(crate) fn psi_workspace_at(
        &self,
        states: &[ParameterBlockState],
        blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        options: &BlockwiseFitOptions,
    ) -> SurvivalMarginalSlopePsiWorkspace {
        let mut values = vec![0.0; blocks.iter().map(Vec::len).sum()];
        values.extend(&self.family_hyper.family_values);
        let axes = (0..self.family_hyper.len()).collect();
        let layout = CustomFamilyHyperLayout::new(blocks.to_vec(), axes, values.into())
            .expect("ψ coordinates of the fixture");
        SurvivalMarginalSlopePsiWorkspace::new(self.clone(), states.to_vec(), layout, options.clone())
            .expect("the layout is the family's own")
    }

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
        let primary = flex_primary_slices(self);
        self.flex_row(row, states, &primary, [q.q0, q.q1, q.qd1])
    }
}

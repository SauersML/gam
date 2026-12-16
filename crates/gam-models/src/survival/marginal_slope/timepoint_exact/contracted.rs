//! The contracted third and fourth derivatives of a row's negative log-likelihood in its primaries,
//! from the flexible or the rigid row program, whichever the fit runs.

use super::*;

impl SurvivalMarginalSlopeFamily {
    pub(crate) fn row_primary_third_contracted_general(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        dir: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        if self.effective_flex_active(block_states)? {
            self.row_flex_primary_third_contracted_exact(row, block_states, dir)
        } else {
            self.row_primary_third_contracted(row, block_states, dir.view())
        }
    }

    pub(crate) fn row_primary_fourth_contracted(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        dir_u: ArrayView1<'_, f64>,
        dir_v: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        // Batched path delegating to the shared k=6 jet helper, in the family's
        // OWN slope frame. Pinning this to `STATIC_SLOPE_PRIMARIES` evaluated
        // the time-constant row program — a different model — whenever the slope
        // varies along follow-up, and truncated the six-primary directions it
        // was handed to four (#2765); dispatching on follow-up variation alone
        // evaluated the unanchored program under a declared latent law (#3123).
        // Mirrors `row_primary_third_contracted`.
        fn to_array<const P: usize>(r: [[f64; P]; P]) -> Array2<f64> {
            let mut out = Array2::<f64>::zeros((P, P));
            for a in 0..P {
                for b in 0..P {
                    out[[a, b]] = r[a][b];
                }
            }
            out
        }
        in_slope_frame!(self, P, Frame, {
            Ok(to_array(self.row_primary_fourth_contracted_tower::<P, Frame>(
                row,
                block_states,
                dir_u,
                dir_v,
            )?))
        })
    }

    pub(crate) fn row_primary_fourth_contracted_general(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        dir_u: &Array1<f64>,
        dir_v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        if self.effective_flex_active(block_states)? {
            self.row_flex_primary_fourth_contracted_exact(row, block_states, dir_u, dir_v)
        } else {
            self.row_primary_fourth_contracted(row, block_states, dir_u.view(), dir_v.view())
        }
    }
}

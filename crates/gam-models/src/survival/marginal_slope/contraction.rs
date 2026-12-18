//! Per-row primary derivatives of the rigid rows and the cache helpers that
//! assemble curvature from them.

use super::*;

impl SurvivalMarginalSlopeFamily {
    /// Evaluate one admitted rigid row's likelihood derivatives of total order
    /// `order` into `out`; read through [`rigid_row_derivative`].
    ///
    /// Out of line on purpose (gam#2967): inlined into a Rayon closure, the row
    /// program's frame would be reserved again at every split level.
    #[inline(never)]
    pub(crate) fn write_primary_tower<const P: usize, G: SlopeRowGeometry<P>>(
        order: usize,
        primaries: &[f64; P],
        inputs: &RigidRowInputs,
        out: &mut G::Derivative,
    ) -> Result<(), String> {
        let [neg_eta0, neg_eta1, rate] = rigid_row_admission_witnesses::<P, G>(primaries, inputs);
        validate_rigid_row_admission::<P, G>(
            primaries[PRIMARY_QD1],
            inputs,
            neg_eta0,
            neg_eta1,
            rate,
        )?;
        let neg_etas = [neg_eta0, neg_eta1];
        *out = match order {
            3 => G::row_derivative::<4>(primaries, inputs, neg_etas),
            4 => G::row_derivative::<5>(primaries, inputs, neg_etas),
            5 => G::row_derivative::<6>(primaries, inputs, neg_etas),
            6 => G::row_derivative::<7>(primaries, inputs, neg_etas),
            _ => Err(format!("a rigid row has no likelihood derivative list of order {order}")),
        }?;
        Ok(())
    }

    /// Compute per-row primary gradient and Hessian from the direct symbolic
    /// lowering of the single-source rigid row program. The hot inner
    /// computation uses stack arrays only; conversion to Array1/Array2 happens
    /// once at the boundary for API compatibility with outer-derivative paths.
    pub(crate) fn compute_row_primary_gradient_hessian_uncached(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        if self.per_z_slope_active() {
            // The shared-slope frames read `Σ_k z_k` against one slope; a
            // per-score family's row program is the per-score vector frame,
            // closed form or anchored on its joint latent law (gam#2929).
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "survival marginal-slope row {row}: the shared-slope primary frame does not \
                     serve a per-score slope over K={} scores",
                    self.score_dim()
                ),
            }
            .into());
        }
        in_slope_frame!(self, P, Frame, {
            self.row_primary_gradient_hessian_in_frame::<P, Frame>(row, block_states)
        })
    }

    fn row_primary_gradient_hessian_in_frame<const P: usize, G: SlopeRowGeometry<P>>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let inputs = rigid_row_inputs(
            self,
            block_states,
            row,
            "survival marginal-slope rigid row helper kernel",
        )?;
        let primaries = rigid_row_kernel_primaries::<P, G>(self, block_states, row)?;
        Self::rigid_gradient_hessian_at::<P, G>(&primaries, &inputs)
    }

    /// The rigid row program's value, primary gradient and Hessian at a resolved primary point.
    pub(crate) fn rigid_gradient_hessian_at<const P: usize, G: SlopeRowGeometry<P>>(
        primaries: &[f64; P],
        inputs: &RigidRowInputs,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let (nll, grad_arr, hess_arr) = rigid_row_order2::<P, G>(primaries, inputs)?;
        // Convert stack arrays to ndarray types at the boundary.
        let grad = Array1::from_vec(grad_arr.to_vec());
        let mut hess = Array2::zeros((P, P));
        for i in 0..P {
            for j in 0..P {
                hess[[i, j]] = hess_arr[i][j];
            }
        }
        Ok((nll, grad, hess))
    }
}

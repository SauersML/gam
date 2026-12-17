//! The outer objective's result carriers and the layout between physical and labeled
//! smoothing parameters.

use super::*;

// The outer problem is one Laplace surface over θ = [ρ, ψ] with one joint mode β(θ). With V_i,
// g_i and H_i the derivatives in θ_i, at fixed β, of the penalized objective, its gradient and
// its Hessian, and V_ij, g_ij and H_ij the second ones:
//
//   β_i  = −H⁻¹ g_i
//   β_ij = −H⁻¹ (g_ij + H_i β_j + H_j β_i + D_βH[β_i] β_j)
//   Ḣ_i  = H_i + D_βH[β_i]
//   Ḧ_ij = H_ij + D_βH_i[β_j] + D_βH_j[β_i] + D_βH[β_ij] + D²_βH[β_i, β_j]
//   J_i  = V_i + ½ tr(H⁻¹ Ḣ_i) − ½ ∂_i log|S|₊
//   J_ij = V_ij − g_iᵀ H⁻¹ g_j + ½ [tr(H⁻¹ Ḧ_ij) − tr(H⁻¹ Ḣ_j H⁻¹ Ḣ_i)] − ½ ∂²_ij log|S|₊
//
// ρ and ψ differ only in where the derivatives at fixed β come from. Both take the penalty's
// from S_i and S_ij, since a penalty may move with ψ; ψ takes the likelihood's from the
// family's joint ψ hooks. β_i needs the full joint solve even where g_i is sparse, so no
// derivative can be assembled block by block.

pub(crate) fn with_block_geometry<F: CustomFamily + ?Sized, T>(
    family: &F,
    block_states: &[ParameterBlockState],
    spec: &ParameterBlockSpec,
    block_idx: usize,
    f: impl FnOnce(&DesignMatrix, &Array1<f64>) -> Result<T, CustomFamilyError>,
) -> Result<T, CustomFamilyError> {
    if family.block_geometry_is_dynamic() {
        let (x_dyn, off_dyn) = family.block_geometry(block_states, spec)?;
        let expected_rows = spec.solver_design().nrows();
        if x_dyn.nrows() != expected_rows {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "block {block_idx} dynamic design row mismatch: got {}, expected {}",
                    x_dyn.nrows(),
                    expected_rows
                ),
            });
        }
        if x_dyn.ncols() != spec.design.ncols() {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "block {block_idx} dynamic design col mismatch: got {}, expected {}",
                    x_dyn.ncols(),
                    spec.design.ncols()
                ),
            });
        }
        if off_dyn.len() != expected_rows {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "block {block_idx} dynamic offset length mismatch: got {}, expected {}",
                    off_dyn.len(),
                    expected_rows
                ),
            });
        }
        f(&x_dyn, &off_dyn)
    } else {
        f(spec.solver_design(), spec.solver_offset())
    }
}

// Penalty-label layout + labeled log-λ (de)aggregation helpers moved to the
// sibling `penalty_labels` module (re-exported through the parent), keeping this
// file under the tracked-file line limit.

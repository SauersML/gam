//! The outer objective's result carriers and the layout between physical and labeled
//! smoothing parameters.

use super::*;

pub(crate) struct LabeledHessianOperator {
    pub(crate) base: Arc<dyn gam_problem::HessianOperator>,
    pub(crate) physical_to_outer: Vec<Option<usize>>,
    pub(crate) outer_dim: usize,
    /// Scratch buffers reused across `apply_into` calls to avoid
    /// per-call allocation of the permuted input and output vectors.
    /// `(physical_in, physical_out)`, each of length `physical_to_outer.len()`.
    pub(crate) scratch: std::sync::Mutex<(ndarray::Array1<f64>, ndarray::Array1<f64>)>,
}

impl LabeledHessianOperator {
    pub(crate) fn new(
        base: Arc<dyn gam_problem::HessianOperator>,
        layout: &PenaltyLabelLayout,
    ) -> Self {
        // gam#1587: the base operator spans the per-block physical coords followed
        // by the appended joint coords; both map into the outer ρ space (joint
        // coords always to a concrete outer slot).
        let physical_to_outer: Vec<Option<usize>> = layout
            .physical_to_outer
            .iter()
            .copied()
            .chain(layout.joint_to_outer.iter().map(|&o| Some(o)))
            .collect();
        let n_physical = physical_to_outer.len();
        Self {
            base,
            physical_to_outer,
            outer_dim: layout.initial_rho.len(),
            scratch: std::sync::Mutex::new((
                ndarray::Array1::zeros(n_physical),
                ndarray::Array1::zeros(n_physical),
            )),
        }
    }
}

impl gam_problem::HessianOperator for LabeledHessianOperator {
    fn dim(&self) -> usize {
        self.outer_dim
    }

    /// Zero-alloc override: reuses hoisted scratch buffers to avoid the
    /// per-call `physical` and `out` allocations in `matvec`.
    fn apply_into(
        &self,
        v: &ndarray::Array1<f64>,
        out: &mut ndarray::Array1<f64>,
    ) -> Result<(), opt::ObjectiveEvalError> {
        if v.len() != self.outer_dim {
            return Err(opt::ObjectiveEvalError::fatal(format!(
                "labeled outer Hessian apply_into input length mismatch: got {}, expected {}",
                v.len(),
                self.outer_dim
            )));
        }
        if out.len() != self.outer_dim {
            return Err(opt::ObjectiveEvalError::fatal(format!(
                "labeled outer Hessian apply_into output length mismatch: got {}, expected {}",
                out.len(),
                self.outer_dim
            )));
        }
        let mut guard = self.scratch.lock().map_err(|_| {
            opt::ObjectiveEvalError::fatal("labeled outer Hessian scratch lock poisoned")
        })?;
        let (physical_in, physical_out) = &mut *guard;
        for (physical_idx, outer_idx) in self.physical_to_outer.iter().enumerate() {
            physical_in[physical_idx] = outer_idx.map(|idx| v[idx]).unwrap_or(0.0);
        }
        self.base.apply_into(physical_in, physical_out)?;
        if physical_out.len() != self.physical_to_outer.len() {
            return Err(opt::ObjectiveEvalError::fatal(format!(
                "labeled outer Hessian physical apply_into length mismatch: got {}, expected {}",
                physical_out.len(),
                self.physical_to_outer.len()
            )));
        }
        out.fill(0.0);
        for (physical_idx, outer_idx) in self.physical_to_outer.iter().enumerate() {
            if let Some(outer_idx) = *outer_idx {
                out[outer_idx] += physical_out[physical_idx];
            }
        }
        Ok(())
    }

    fn apply_mat(
        &self,
        factor: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, opt::ObjectiveEvalError> {
        if factor.nrows() != self.outer_dim {
            return Err(opt::ObjectiveEvalError::fatal(format!(
                "labeled outer Hessian factor row mismatch: got {}, expected {}",
                factor.nrows(),
                self.outer_dim
            )));
        }
        let mut physical_factor =
            Array2::<f64>::zeros((self.physical_to_outer.len(), factor.ncols()));
        for (physical_idx, outer_idx) in self.physical_to_outer.iter().enumerate() {
            if let Some(outer_idx) = *outer_idx {
                physical_factor
                    .row_mut(physical_idx)
                    .assign(&factor.row(outer_idx));
            }
        }
        let physical_out = self.base.apply_mat(physical_factor.view())?;
        if physical_out.nrows() != self.physical_to_outer.len() {
            return Err(opt::ObjectiveEvalError::fatal(format!(
                "labeled outer Hessian physical output row mismatch: got {}, expected {}",
                physical_out.nrows(),
                self.physical_to_outer.len()
            )));
        }
        let mut out = Array2::<f64>::zeros((self.outer_dim, factor.ncols()));
        for (physical_idx, outer_idx) in self.physical_to_outer.iter().enumerate() {
            if let Some(outer_idx) = *outer_idx {
                let physical_row = physical_out.row(physical_idx);
                out.row_mut(outer_idx).scaled_add(1.0, &physical_row);
            }
        }
        Ok(out)
    }

    fn materialization(&self) -> gam_problem::HessianMaterialization {
        self.base.materialization()
    }
}

pub(crate) fn outer_efs_result_to_joint_hyper_efs_result(
    efs_eval: gam_problem::EfsEval,
    warm_start: ConstrainedWarmStart,
    inner_converged: bool,
    hyper_values: Array1<f64>,
) -> CustomFamilyJointHyperEfsResult {
    CustomFamilyJointHyperEfsResult {
        efs_eval,
        warm_start: CustomFamilyWarmStart { inner: warm_start },
        hyper_values,
        inner_converged,
    }
}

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

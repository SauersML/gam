use super::family::BernoulliMarginalSlopeFamily;
use super::*;
use gam_linalg::faer_ndarray::{fast_atb, fast_xt_diag_x, fast_xt_diag_y};

#[derive(Clone)]
pub(super) struct BlockSlices {
    pub(super) marginal: std::ops::Range<usize>,
    pub(super) slope: std::ops::Range<usize>,
    /// The residual repair block (gam#2924), immediately after the slope
    /// surface; mutually exclusive with the flex ranges below.
    pub(super) residual: Option<std::ops::Range<usize>>,
    pub(super) h: Option<std::ops::Range<usize>>,
    pub(super) w: Option<std::ops::Range<usize>>,
    pub(super) total: usize,
}

impl BlockSlices {
    /// The coefficients of the marginal surface (0) or of the slope surface (1).
    pub(super) fn surface(&self, block: usize) -> std::ops::Range<usize> {
        if block == 0 { self.marginal.clone() } else { self.slope.clone() }
    }

    /// The coefficients of the score warp and the link deviation, which come last.
    pub(super) fn deviations(&self) -> std::ops::Range<usize> {
        let start = self.h.as_ref().or(self.w.as_ref()).map_or(self.total, |block| block.start);
        start..self.total
    }
}

pub(super) fn block_slices(family: &BernoulliMarginalSlopeFamily) -> BlockSlices {
    let mut cursor = 0usize;
    let marginal = cursor..cursor + family.marginal_design.ncols();
    cursor = marginal.end;
    let slope = cursor..cursor + family.slope_design.ncols();
    cursor = slope.end;
    let residual = family.residual.as_ref().map(|runtime| {
        let range = cursor..cursor + runtime.width();
        cursor = range.end;
        range
    });
    let h = family.score_warp.as_ref().map(|runtime| {
        let range = cursor..cursor + runtime.basis_dim();
        cursor = range.end;
        range
    });
    let w = family.link_dev.as_ref().map(|runtime| {
        let range = cursor..cursor + runtime.basis_dim();
        cursor = range.end;
        range
    });
    BlockSlices {
        marginal,
        slope,
        residual,
        h,
        w,
        total: cursor,
    }
}

#[derive(Clone)]
pub(super) struct PrimarySlices {
    pub(super) q: usize,
    pub(super) slope: usize,
    pub(super) h: Option<std::ops::Range<usize>>,
    pub(super) w: Option<std::ops::Range<usize>>,
    pub(super) total: usize,
}

pub(super) fn primary_slices(slices: &BlockSlices) -> PrimarySlices {
    let q = 0usize;
    let slope = 1usize;
    let mut cursor = 2usize;
    let h = slices.h.as_ref().map(|range| {
        let out = cursor..cursor + range.len();
        cursor = out.end;
        out
    });
    let w = slices.w.as_ref().map(|range| {
        let out = cursor..cursor + range.len();
        cursor = out.end;
        out
    });
    PrimarySlices {
        q,
        slope,
        h,
        w,
        total: cursor,
    }
}

/// The listed design rows, without a copy when they are consecutive rows of a
/// materialized design.
pub(super) fn design_rows<'a>(
    design: &'a DesignMatrix,
    rows: &[usize],
) -> Result<ndarray::CowArray<'a, f64, ndarray::Ix2>, String> {
    let first = rows.first().copied().unwrap_or(0);
    let consecutive = rows.iter().enumerate().all(|(offset, &row)| row == first + offset);
    if consecutive && let Some(dense) = design.as_dense_ref() {
        return Ok(dense.slice(s![first..first + rows.len(), ..]).into());
    }
    design
        .try_row_gather(rows)
        .map(Into::into)
        .map_err(|error| format!("bernoulli marginal-slope design rows: {error}"))
}

/// Symmetric primary matrices of a block of rows, split into the weights that the
/// design rows of the block multiply.
pub(super) struct RowMatrices {
    marginal: Array1<f64>,
    cross: Array1<f64>,
    slope: Array1<f64>,
    marginal_deviations: Array2<f64>,
    slope_deviations: Array2<f64>,
    deviations: Array2<f64>,
}

impl RowMatrices {
    pub(super) fn new(rows: usize, primary: &PrimarySlices) -> Self {
        let deviations = primary.total - 2;
        Self {
            marginal: Array1::zeros(rows),
            cross: Array1::zeros(rows),
            slope: Array1::zeros(rows),
            marginal_deviations: Array2::zeros((rows, deviations)),
            slope_deviations: Array2::zeros((rows, deviations)),
            deviations: Array2::zeros((deviations, deviations)),
        }
    }

    /// Adds `weight·matrix` to the matrix of the block's row `local`.
    pub(super) fn add(&mut self, local: usize, weight: f64, matrix: ArrayView2<'_, f64>) {
        self.marginal[local] += weight * matrix[[0, 0]];
        self.cross[local] += weight * matrix[[0, 1]];
        self.slope[local] += weight * matrix[[1, 1]];
        self.marginal_deviations
            .row_mut(local)
            .scaled_add(weight, &matrix.slice(s![0, 2..]));
        self.slope_deviations
            .row_mut(local)
            .scaled_add(weight, &matrix.slice(s![1, 2..]));
        self.deviations.scaled_add(weight, &matrix.slice(s![2.., 2..]));
    }
}

/// The marginal and the slope design rows of a block of rows.
pub(super) type SurfaceRows<'a> = [ndarray::CowArray<'a, f64, ndarray::Ix2>; 2];

impl BernoulliMarginalSlopeFamily {
    pub(super) fn surface_rows(&self, rows: &[usize]) -> Result<SurfaceRows<'_>, String> {
        Ok([
            design_rows(&self.marginal_design, rows)?,
            design_rows(&self.slope_design, rows)?,
        ])
    }
}

/// A symmetric joint matrix as a sum of row pullbacks: its marginal, slope and
/// deviation blocks, and the blocks above the diagonal between them.
pub(super) struct BernoulliBlockHessianAccumulator {
    pub(super) h_mm: Array2<f64>,
    pub(super) h_gg: Array2<f64>,
    pub(super) h_mg: Array2<f64>,
    marginal_deviations: Array2<f64>,
    slope_deviations: Array2<f64>,
    deviations: Array2<f64>,
}

impl BernoulliBlockHessianAccumulator {
    pub(super) fn new(slices: &BlockSlices) -> Self {
        let (p_m, p_g) = (slices.marginal.len(), slices.slope.len());
        let deviations = slices.deviations().len();
        Self {
            h_mm: Array2::zeros((p_m, p_m)),
            h_gg: Array2::zeros((p_g, p_g)),
            h_mg: Array2::zeros((p_m, p_g)),
            marginal_deviations: Array2::zeros((p_m, deviations)),
            slope_deviations: Array2::zeros((p_g, deviations)),
            deviations: Array2::zeros((deviations, deviations)),
        }
    }

    /// Adds `Σ_i J_iᵀ·M_i·J_i` over a block of rows, given its design rows.
    pub(super) fn add_row_matrices(
        &mut self,
        surfaces: &SurfaceRows<'_>,
        matrices: &RowMatrices,
    ) {
        self.add_surface_grams(surfaces, [&matrices.marginal, &matrices.cross, &matrices.slope]);
        let [marginal, slope] = surfaces;
        if !self.deviations.is_empty() {
            self.marginal_deviations += &fast_atb(marginal, &matrices.marginal_deviations);
            self.slope_deviations += &fast_atb(slope, &matrices.slope_deviations);
            self.deviations += &matrices.deviations;
        }
    }

    /// Adds `Σ_i m_i·(J_iᵀ·v_i)ᵀ` and its transpose over a block of rows, for coefficient
    /// rows `m_i` of surface `block` and primary vectors `v_i`, the rows of `vectors`.
    pub(super) fn add_moved_rows(
        &mut self,
        surfaces: &SurfaceRows<'_>,
        block: usize,
        moved: ArrayView2<'_, f64>,
        vectors: &Array2<f64>,
    ) {
        for (other, surface) in surfaces.iter().enumerate() {
            self.add_moved_pairs((block, moved), (other, surface.view()), vectors.column(other));
        }
        if !self.deviations.is_empty() {
            let deviations = if block == 0 {
                &mut self.marginal_deviations
            } else {
                &mut self.slope_deviations
            };
            *deviations += &fast_atb(&moved, &vectors.slice(s![.., 2..]));
        }
    }

    /// Adds `Σ_i w_i·(m_i·n_iᵀ + n_i·m_iᵀ)` over a block of rows, for coefficient rows
    /// `m_i` and `n_i`, each of the surface it is paired with.
    pub(super) fn add_moved_pairs(
        &mut self,
        (block, moved): (usize, ArrayView2<'_, f64>),
        (other_block, other): (usize, ArrayView2<'_, f64>),
        weights: ArrayView1<'_, f64>,
    ) {
        match (block, other_block) {
            (0, 1) => self.h_mg += &fast_xt_diag_y(&moved, &weights, &other),
            (1, 0) => self.h_mg += &fast_xt_diag_y(&other, &weights, &moved),
            _ => {
                let half = fast_xt_diag_y(&moved, &weights, &other);
                let gram = if block == 0 { &mut self.h_mm } else { &mut self.h_gg };
                *gram += &half;
                *gram += &half.t();
            }
        }
    }

    /// Adds `Σ_i J_iᵀ·M_i·J_i` over a block of rows for matrices `M_i` of the surfaces
    /// alone, given as the weights `[M[0, 0], M[0, 1], M[1, 1]]`.
    pub(super) fn add_surface_grams(
        &mut self,
        [marginal, slope]: &SurfaceRows<'_>,
        [w_mm, w_mg, w_gg]: [&Array1<f64>; 3],
    ) {
        self.h_mm += &fast_xt_diag_x(marginal, w_mm);
        self.h_mg += &fast_xt_diag_y(marginal, w_mg, slope);
        self.h_gg += &fast_xt_diag_x(slope, w_gg);
    }

    pub(super) fn add(&mut self, other: &BernoulliBlockHessianAccumulator) {
        self.h_mm += &other.h_mm;
        self.h_gg += &other.h_gg;
        self.h_mg += &other.h_mg;
        self.marginal_deviations += &other.marginal_deviations;
        self.slope_deviations += &other.slope_deviations;
        self.deviations += &other.deviations;
    }

    pub(super) fn to_dense(&self, slices: &BlockSlices) -> Array2<f64> {
        let (marginal, slope, deviations) = (&slices.marginal, &slices.slope, &slices.deviations());
        let mut out = Array2::zeros((slices.total, slices.total));
        for (block, matrix) in
            [(marginal, &self.h_mm), (slope, &self.h_gg), (deviations, &self.deviations)]
        {
            out.slice_mut(s![block.clone(), block.clone()]).assign(matrix);
        }
        for (rows, columns, matrix) in [
            (marginal, slope, &self.h_mg),
            (marginal, deviations, &self.marginal_deviations),
            (slope, deviations, &self.slope_deviations),
        ] {
            out.slice_mut(s![rows.clone(), columns.clone()]).assign(matrix);
            out.slice_mut(s![columns.clone(), rows.clone()]).assign(&matrix.t());
        }
        out
    }

    pub(super) fn into_operator(self, slices: &BlockSlices) -> gam_problem::DenseMatrixHyperOperator {
        gam_problem::DenseMatrixHyperOperator {
            matrix: self.to_dense(slices),
        }
    }
}

#[derive(Clone)]
pub(super) struct CachedDenestedCellMoments {
    pub(super) partition_cell: exact_kernel::DenestedPartitionCell,
    /// Cell-moment state evaluated at this row's converged intercept for the
    /// current PIRLS/Newton cycle. Stored at whatever `max_degree` the cache
    /// was built with (degree 9 for the per-row lazy fallback; up to degree
    /// 21 for the pre-built `RowCellMomentsBundle`).
    pub(super) state: exact_kernel::CellDerivativeMomentState,
}

/// Pre-built per-row cell moments for the current β snapshot. Built once at
/// the top of the joint-Newton cycle (after row intercepts are solved) and
/// reused by every gradient/Hessian/Hv/diagonal/derivative-tensor pass at the
/// same β.
#[derive(Clone)]
pub(super) struct RowCellMomentsBundle {
    pub(super) max_degree: usize,
    pub(super) selected_rows: usize,
    pub(super) rows: Vec<Option<Vec<CachedDenestedCellMoments>>>,
}

impl RowCellMomentsBundle {
    /// Return the pre-built cell moments for `row` when the bundle was
    /// constructed at `>= required_degree`.  Returns `None` both when the
    /// row has no data (e.g. excluded by subsample mask) *and* when the
    /// bundle's `max_degree` is too low for this caller — the caller must
    /// fall back to per-row on-demand evaluation in either case.
    #[inline]
    pub(super) fn row(
        &self,
        row: usize,
        required_degree: usize,
    ) -> Option<&[CachedDenestedCellMoments]> {
        if self.max_degree < required_degree {
            return None;
        }
        self.rows
            .get(row)
            .and_then(Option::as_ref)
            .map(Vec::as_slice)
    }

    #[inline]
    pub(super) fn covers_all_rows(&self) -> bool {
        self.rows.iter().all(Option::is_some)
    }

    pub(super) fn estimated_resident_bytes(
        n_rows: usize,
        n_cells: usize,
        max_degree: usize,
    ) -> usize {
        let row_vecs =
            n_rows.saturating_mul(std::mem::size_of::<Option<Vec<CachedDenestedCellMoments>>>());
        let cell_records = n_cells.saturating_mul(std::mem::size_of::<CachedDenestedCellMoments>());
        let required_moments = max_degree.saturating_add(1);
        let moment_payload = if required_moments > exact_kernel::CELL_MOMENT_INLINE_CAPACITY {
            n_cells
                .saturating_mul(required_moments)
                .saturating_mul(std::mem::size_of::<f64>())
        } else {
            0
        };
        row_vecs
            .saturating_add(cell_records)
            .saturating_add(moment_payload)
    }
}

#[derive(Clone)]
pub(super) struct BernoulliMarginalSlopeRowExactContext {
    pub(super) intercept: f64,
    /// `P′(a)` at the root in the row's calibration unit: `P′/N` with
    /// `N = Φ(−|q|)` on a finite-law row (`latent_anchor::CalibrationUnit`,
    /// gam#3639), `P′` itself on the standard-normal cells route.
    pub(super) m_a: f64,
}

/// One flexible row's gradient and Hessian in its primaries.
pub(super) struct BernoulliMarginalSlopeFlexRowScratch {
    pub(super) grad: Array1<f64>,
    pub(super) hess: Array2<f64>,
}

impl BernoulliMarginalSlopeFlexRowScratch {
    pub(super) fn new(primary_dim: usize) -> Self {
        Self {
            grad: Array1::zeros(primary_dim),
            hess: Array2::zeros((primary_dim, primary_dim)),
        }
    }
}

/// Convert an admitted CUDA Gram result into the BMS fail-closed contract.
///
/// The caller invokes this only after a runtime and its size policy have
/// selected CUDA. The current `gam-gpu` BLAS API erases backend errors into
/// `Option::None`; at this boundary that value means the selected algorithm
/// failed, never that a different CPU algorithm may be substituted.
// Its production callers compile under `cfg(target_os = "linux")` (the CUDA
// path); off-Linux the lib target has no caller and `-D dead-code` rejects it,
// the break that has been failing the macOS and Windows wheel jobs. Gate to the
// platforms that own the callers rather than suppressing the lint; the fixtures
// that exercise it are gated to Linux alongside it.
#[cfg(target_os = "linux")]
pub(super) fn require_selected_cuda_gram_result<T>(
    operation: &str,
    rows: usize,
    lhs_cols: usize,
    rhs_cols: usize,
    result: Option<T>,
) -> Result<T, String> {
    result.ok_or_else(|| {
        format!(
            "BMS selected CUDA {operation} execution failed after policy admission \
             (rows={rows}, lhs_cols={lhs_cols}, rhs_cols={rhs_cols}): \
             gam-gpu BLAS returned no result"
        )
    })
}

// The whole module exercises the Linux-only selected-CUDA fail-closed helper,
// so it is gated with it; stacked attributes read as AND.
#[cfg(test)]
#[cfg(target_os = "linux")]
mod selected_cuda_gram_tests {
    use super::*;

    #[test]
    fn admitted_cuda_gram_without_a_result_is_fail_closed_932() {
        let error =
            require_selected_cuda_gram_result::<Array2<f64>>("sentinel Gram", 17, 5, 3, None)
                .expect_err("an admitted CUDA Gram may not select a CPU algorithm after failure");

        assert!(error.contains("BMS selected CUDA sentinel Gram execution failed"));
        assert!(error.contains("rows=17, lhs_cols=5, rhs_cols=3"));
        assert!(error.contains("gam-gpu BLAS returned no result"));
    }

    #[test]
    fn the_rigid_joint_hessian_rejects_a_missing_cuda_result_932() {
        let row_kernel_source = include_str!("row_kernel.rs");

        let rigid_start = row_kernel_source
            .find("fn rigid_joint_hessian_on_gpu(")
            .expect("rigid joint-Hessian CUDA boundary must exist");
        let rigid_end = row_kernel_source[rigid_start..]
            .find("\n}\n")
            .map(|offset| rigid_start + offset)
            .expect("rigid joint-Hessian CUDA boundary must be structurally bounded");
        let rigid_source = &row_kernel_source[rigid_start..rigid_end];
        let policy_gate = rigid_source
            .find("route_through_gpu(operation).is_none()")
            .expect("rigid joint Hessian must distinguish pre-execution policy decline");
        let fail_closed = rigid_source
            .find("require_selected_cuda_gram_result(")
            .expect("rigid joint Hessian must reject a missing selected CUDA result");
        assert!(policy_gate < fail_closed);
        assert!(rigid_source.contains("return Ok(None);"));
        assert!(rigid_source.contains("try_fast_joint_hessian_2x2("));
    }
}

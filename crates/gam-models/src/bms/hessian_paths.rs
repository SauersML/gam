use super::family::BernoulliMarginalSlopeFamily;
use super::*;
use ndarray::ShapeBuilder;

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

    /// Sets the matrix of the block's row `local`, once per row.
    pub(super) fn set(&mut self, local: usize, weight: f64, matrix: ArrayView2<'_, f64>) {
        self.marginal[local] = weight * matrix[[0, 0]];
        self.cross[local] = weight * matrix[[0, 1]];
        self.slope[local] = weight * matrix[[1, 1]];
        self.marginal_deviations
            .row_mut(local)
            .scaled_add(weight, &matrix.slice(s![0, 2..]));
        self.slope_deviations
            .row_mut(local)
            .scaled_add(weight, &matrix.slice(s![1, 2..]));
        self.deviations.scaled_add(weight, &matrix.slice(s![2.., 2..]));
    }
}

/// `target += scale·left·rightᵀ`.
fn add_outer(
    target: &mut Array2<f64>,
    scale: f64,
    left: ArrayView1<'_, f64>,
    right: ArrayView1<'_, f64>,
) {
    for (&value, mut row) in left.iter().zip(target.rows_mut()) {
        if value != 0.0 {
            row.scaled_add(scale * value, &right);
        }
    }
}

/// A symmetric joint matrix as a sum of row pullbacks: its marginal, slope and
/// deviation blocks, and the blocks above the diagonal between them.
pub(super) struct BernoulliBlockHessianAccumulator {
    pub(super) h_mm: Array2<f64>,
    pub(super) h_gg: Array2<f64>,
    pub(super) h_mg: Array2<f64>,
    /// Column-major, so that a design row adds into contiguous columns.
    marginal_deviations: Array2<f64>,
    slope_deviations: Array2<f64>,
    deviations: Array2<f64>,
    /// The two design rows [`Self::add_rank1_psi_cross`] reads. It runs for every
    /// row and axis pair, and a fresh copy of the rows there cost 7 % of a fit
    /// (gam#979).
    marginal_row: Array1<f64>,
    slope_row: Array1<f64>,
}

impl BernoulliBlockHessianAccumulator {
    pub(super) fn new(slices: &BlockSlices) -> Self {
        let (p_m, p_g) = (slices.marginal.len(), slices.slope.len());
        let deviations = slices.deviations().len();
        Self {
            h_mm: Array2::zeros((p_m, p_m)),
            h_gg: Array2::zeros((p_g, p_g)),
            h_mg: Array2::zeros((p_m, p_g)),
            marginal_deviations: Array2::zeros((p_m, deviations).f()),
            slope_deviations: Array2::zeros((p_g, deviations).f()),
            deviations: Array2::zeros((deviations, deviations)),
            marginal_row: Array1::zeros(p_m),
            slope_row: Array1::zeros(p_g),
        }
    }

    /// Adds `Jᵀ·matrix·J` for the symmetric primary matrix `matrix` of row `row`.
    pub(super) fn add_pullback(
        &mut self,
        family: &BernoulliMarginalSlopeFamily,
        row: usize,
        matrix: &Array2<f64>,
    ) {
        family
            .marginal_design
            .syr_row_into(row, matrix[[0, 0]], &mut self.h_mm)
            .expect("marginal syr_row_into dimension mismatch");
        family
            .slope_design
            .syr_row_into(row, matrix[[1, 1]], &mut self.h_gg)
            .expect("slope syr_row_into dimension mismatch");
        if matrix[[0, 1]] != 0.0 {
            family
                .marginal_design
                .row_outer_into_view(
                    row,
                    &family.slope_design,
                    matrix[[0, 1]],
                    self.h_mg.view_mut(),
                )
                .expect("marginal-slope row_outer_into dimension mismatch");
        }
        for (deviation, mut column) in self.marginal_deviations.columns_mut().into_iter().enumerate()
        {
            family
                .marginal_design
                .axpy_row_into(row, matrix[[0, 2 + deviation]], &mut column)
                .expect("marginal axpy_row_into dimension mismatch");
        }
        for (deviation, mut column) in self.slope_deviations.columns_mut().into_iter().enumerate() {
            family
                .slope_design
                .axpy_row_into(row, matrix[[1, 2 + deviation]], &mut column)
                .expect("slope axpy_row_into dimension mismatch");
        }
        self.deviations.scaled_add(1.0, &matrix.slice(s![2.., 2..]));
    }

    /// [`Self::add_pullback`] for a block of rows at once, given the block's design
    /// rows.
    pub(super) fn add_row_matrices(
        &mut self,
        marginal: &ndarray::CowArray<'_, f64, ndarray::Ix2>,
        slope: &ndarray::CowArray<'_, f64, ndarray::Ix2>,
        matrices: &RowMatrices,
    ) -> Result<(), String> {
        self.add_weighted_design_grams_from_chunks(
            marginal,
            slope,
            &matrices.marginal,
            &matrices.cross,
            &matrices.slope,
        )?;
        if !self.deviations.is_empty() {
            self.marginal_deviations +=
                &gam_linalg::faer_ndarray::fast_atb(marginal, &matrices.marginal_deviations);
            self.slope_deviations +=
                &gam_linalg::faer_ndarray::fast_atb(slope, &matrices.slope_deviations);
            self.deviations += &matrices.deviations;
        }
        Ok(())
    }

    pub(super) fn add_weighted_design_grams_from_chunks<
        SX: ndarray::Data<Elem = f64>,
        SG: ndarray::Data<Elem = f64>,
    >(
        &mut self,
        x: &ndarray::ArrayBase<SX, ndarray::Ix2>,
        g: &ndarray::ArrayBase<SG, ndarray::Ix2>,
        w_mm: &Array1<f64>,
        w_mg: &Array1<f64>,
        w_gg: &Array1<f64>,
    ) -> Result<(), String> {
        // Biobank-scale lever: the marginal (`h_mm`) and slope (`h_gg`)
        // weighted Gram blocks are the dominant `Xᵀ diag(w) X` reductions over
        // n ≈ 356k rows. Route each to the CUDA f64 GEMM when a device is
        // present and the chunk clears the device flop floor. CPU execution is
        // chosen only before CUDA admission (no runtime or below threshold);
        // after admission, a missing device result is an error. Both algorithms
        // use the same fp64 reduction over the same rows.
        match try_gpu_xt_diag_x(x, w_mm.view())? {
            Some(gpu_mm) => self.h_mm += &gpu_mm,
            None => self.h_mm += &gam_linalg::faer_ndarray::fast_xt_diag_x(x, w_mm),
        }
        if w_mg.iter().any(|value| *value != 0.0) {
            match try_gpu_xt_diag_y(x, w_mg.view(), g)? {
                Some(gpu_mg) => self.h_mg += &gpu_mg,
                None => self.h_mg += &gam_linalg::faer_ndarray::fast_xt_diag_y(x, w_mg, g),
            }
        }
        match try_gpu_xt_diag_x(g, w_gg.view())? {
            Some(gpu_gg) => self.h_gg += &gpu_gg,
            None => self.h_gg += &gam_linalg::faer_ndarray::fast_xt_diag_x(g, w_gg),
        }
        Ok(())
    }

    /// Adds `psi·(Jᵀ·right)ᵀ` and its transpose for a coefficient row `psi` of the
    /// marginal block (`psi_block` 0) or the slope block (1).
    pub(super) fn add_rank1_psi_cross(
        &mut self,
        family: &BernoulliMarginalSlopeFamily,
        row: usize,
        psi_block: usize,
        psi: ArrayView1<'_, f64>,
        right: ArrayView1<'_, f64>,
    ) -> Result<(), String> {
        if right[0] != 0.0 {
            family
                .marginal_design
                .row_chunk_into(
                    row..row + 1,
                    self.marginal_row.view_mut().insert_axis(ndarray::Axis(0)),
                )
                .map_err(|error| format!("bernoulli marginal design row {row}: {error}"))?;
            if psi_block == 0 {
                add_outer(&mut self.h_mm, right[0], psi, self.marginal_row.view());
                add_outer(&mut self.h_mm, right[0], self.marginal_row.view(), psi);
            } else {
                add_outer(&mut self.h_mg, right[0], self.marginal_row.view(), psi);
            }
        }
        if right[1] != 0.0 {
            family
                .slope_design
                .row_chunk_into(
                    row..row + 1,
                    self.slope_row.view_mut().insert_axis(ndarray::Axis(0)),
                )
                .map_err(|error| format!("bernoulli slope design row {row}: {error}"))?;
            if psi_block == 0 {
                add_outer(&mut self.h_mg, right[1], psi, self.slope_row.view());
            } else {
                add_outer(&mut self.h_gg, right[1], psi, self.slope_row.view());
                add_outer(&mut self.h_gg, right[1], self.slope_row.view(), psi);
            }
        }
        let cross = if psi_block == 0 {
            &mut self.marginal_deviations
        } else {
            &mut self.slope_deviations
        };
        for (&value, mut column) in right.slice(s![2..]).iter().zip(cross.columns_mut()) {
            column.scaled_add(value, &psi);
        }
        Ok(())
    }

    /// Adds `scale·(psi_i·psi_jᵀ + psi_j·psi_iᵀ)` for coefficient rows of blocks
    /// `block_i` and `block_j`, each the marginal block (0) or the slope block (1).
    pub(super) fn add_psi_psi_outer(
        &mut self,
        block_i: usize,
        psi_i: ArrayView1<'_, f64>,
        block_j: usize,
        psi_j: ArrayView1<'_, f64>,
        scale: f64,
    ) {
        match (block_i, block_j) {
            (0, 0) => {
                add_outer(&mut self.h_mm, scale, psi_i, psi_j);
                add_outer(&mut self.h_mm, scale, psi_j, psi_i);
            }
            (0, _) => add_outer(&mut self.h_mg, scale, psi_i, psi_j),
            (_, 0) => add_outer(&mut self.h_mg, scale, psi_j, psi_i),
            _ => {
                add_outer(&mut self.h_gg, scale, psi_i, psi_j);
                add_outer(&mut self.h_gg, scale, psi_j, psi_i);
            }
        }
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
    pub(super) intercept_fast_path: bool,
}

pub(super) struct BernoulliMarginalSlopeFlexRowScratch {
    pub(super) m_u: Array1<f64>,
    pub(super) m_au: Array1<f64>,
    pub(super) m_uv: Array2<f64>,
    pub(super) a_u: Array1<f64>,
    pub(super) a_uv: Array2<f64>,
    pub(super) rho: Array1<f64>,
    pub(super) tau: Array1<f64>,
    pub(super) grad: Array1<f64>,
    /// Per-primary derivative of the row LOG-LIKELIHOOD score with respect to
    /// the observed generated regressor z. This is the exact Murphy–Topel
    /// channel `d(score_primary)/dz`, populated by the same flex row calculus
    /// that fills `grad`.
    pub(super) score_zeta: Array1<f64>,
    pub(super) hess: Array2<f64>,
    // Per-row [f64; 4] coefficient buffers used by the flex analytic path. Owned
    // by the scratch so the hot path never allocates a fresh `Vec` per row.
    pub(super) coeff_u: Vec<[f64; 4]>,
    pub(super) coeff_au: Vec<[f64; 4]>,
    pub(super) coeff_bu: Vec<[f64; 4]>,
    pub(super) g_u_fixed: Vec<[f64; 4]>,
    pub(super) g_au_fixed: Vec<[f64; 4]>,
    pub(super) g_bu_fixed: Vec<[f64; 4]>,
    // Sparse primary schedule compiled for one empirical-grid cell. The
    // slope direction is always present; deviation directions are retained
    // only when at least one coefficient-jet channel is nonzero. Reusing this
    // buffer makes the moment compiler allocation-free in the warmed row path.
    pub(super) active_cell_primaries: Vec<usize>,
    // Constant zero coeff slice shared by every SparsePrimaryCoeffJetView call
    // that needs `aa_first..bbb_first`. Sized to `primary_dim` once and never
    // mutated thereafter.
    pub(super) zero_family: Vec<[f64; 4]>,
}

impl BernoulliMarginalSlopeFlexRowScratch {
    pub(super) fn new(primary_dim: usize) -> Self {
        Self {
            m_u: Array1::zeros(primary_dim),
            m_au: Array1::zeros(primary_dim),
            m_uv: Array2::zeros((primary_dim, primary_dim)),
            a_u: Array1::zeros(primary_dim),
            a_uv: Array2::zeros((primary_dim, primary_dim)),
            rho: Array1::zeros(primary_dim),
            tau: Array1::zeros(primary_dim),
            grad: Array1::zeros(primary_dim),
            score_zeta: Array1::zeros(primary_dim),
            hess: Array2::zeros((primary_dim, primary_dim)),
            coeff_u: vec![[0.0; 4]; primary_dim],
            coeff_au: vec![[0.0; 4]; primary_dim],
            coeff_bu: vec![[0.0; 4]; primary_dim],
            g_u_fixed: vec![[0.0; 4]; primary_dim],
            g_au_fixed: vec![[0.0; 4]; primary_dim],
            g_bu_fixed: vec![[0.0; 4]; primary_dim],
            active_cell_primaries: Vec::with_capacity(primary_dim),
            zero_family: vec![[0.0; 4]; primary_dim],
        }
    }

    pub(super) fn reset(&mut self, need_hessian: bool) {
        self.m_u.fill(0.0);
        self.a_u.fill(0.0);
        self.rho.fill(0.0);
        self.tau.fill(0.0);
        self.grad.fill(0.0);
        self.score_zeta.fill(0.0);
        if need_hessian {
            self.m_au.fill(0.0);
            self.m_uv.fill(0.0);
            self.a_uv.fill(0.0);
            self.hess.fill(0.0);
        }
    }
}

pub(super) const COEFF_SUPPORT_BHW: CoeffSupport = CoeffSupport {
    include_primary: true,
    include_h: true,
    include_w: true,
};
pub(super) const COEFF_SUPPORT_BW: CoeffSupport = CoeffSupport {
    include_primary: true,
    include_h: false,
    include_w: true,
};
pub(super) const COEFF_SUPPORT_W: CoeffSupport = CoeffSupport {
    include_primary: false,
    include_h: false,
    include_w: true,
};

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

/// GPU-routed `Xᵀ diag(w) X` for one materialized row chunk.
///
/// This is the biobank-scale lever: the BMS rigid fit's dominant work is the
/// repeated chunked `Xᵀ diag(w) X` Gram over `n ≈ 356k` rows. When a CUDA
/// device is enabled and present under the process-wide GPU policy, and
/// the per-chunk reduction work clears the device flop floor
/// (`xtwx_target_is_gpu`, keyed on `(rows, cols)`), the symmetric crossprod is
/// dispatched to cuBLAS f64 GEMM via [`gam_gpu::blas::xt_diag_x_cuda`].
/// Returns `Ok(None)` only when CPU was chosen before CUDA admission (no CUDA
/// runtime or below threshold), `Ok(Some(gram))` on success, and `Err` when an
/// admitted device execution returns no result.
#[cfg(target_os = "linux")]
fn try_gpu_xt_diag_x<S: ndarray::Data<Elem = f64>>(
    chunk: &ndarray::ArrayBase<S, ndarray::Ix2>,
    weights: ArrayView1<'_, f64>,
) -> Result<Option<Array2<f64>>, String> {
    let (rows, cols) = chunk.dim();
    if rows != weights.len() {
        return Err(format!(
            "BMS Xᵀ diag(w) X dimension mismatch: rows={rows}, weights={}",
            weights.len()
        ));
    }
    let Some(runtime) =
        gam_gpu::device_runtime::GpuRuntime::resolve(gam_gpu::global_policy())
            .map_err(String::from)?
    else {
        return Ok(None);
    };
    // The chunk is a materialized dense row block here (the caller already
    // resolved the design to dense views / owned chunks before calling), so
    // `materialized = true`.
    if !runtime.policy().xtwx_target_is_gpu(rows, cols, true) {
        return Ok(None);
    }
    require_selected_cuda_gram_result(
        "Xᵀ diag(w) X",
        rows,
        cols,
        cols,
        gam_gpu::blas::xt_diag_x_cuda(runtime, chunk.view(), weights),
    )
    .map(Some)
}

/// Off-Linux: no CUDA runtime exists, so the device crossprod is never
/// admitted. The shapes are validated for parity with the Linux gate so a
/// mis-sized chunk is rejected identically on both platforms.
#[cfg(not(target_os = "linux"))]
fn try_gpu_xt_diag_x<S: ndarray::Data<Elem = f64>>(
    chunk: &ndarray::ArrayBase<S, ndarray::Ix2>,
    weights: ArrayView1<'_, f64>,
) -> Result<Option<Array2<f64>>, String> {
    let rows = chunk.nrows();
    if rows != weights.len() {
        return Err(format!(
            "BMS Xᵀ diag(w) X dimension mismatch: rows={rows}, weights={}",
            weights.len()
        ));
    }
    Ok(None)
}

/// GPU-routed `Xᵀ diag(w) Y` cross-Gram for one materialized row chunk.
///
/// Companion to [`try_gpu_xt_diag_x`] for the marginal↔slope cross block
/// (`h_mg`). Gates on `xtwy_target_is_gpu` (keyed on `(rows, p_x, q)`) and
/// dispatches to [`gam_gpu::blas::xt_diag_y_cuda`]. CPU is chosen only before
/// admission; an admitted CUDA execution that returns no result is an error.
#[cfg(target_os = "linux")]
fn try_gpu_xt_diag_y<SX: ndarray::Data<Elem = f64>, SY: ndarray::Data<Elem = f64>>(
    x: &ndarray::ArrayBase<SX, ndarray::Ix2>,
    weights: ArrayView1<'_, f64>,
    y: &ndarray::ArrayBase<SY, ndarray::Ix2>,
) -> Result<Option<Array2<f64>>, String> {
    let (rows, p_x) = x.dim();
    let (rows_y, q) = y.dim();
    if rows != rows_y || rows != weights.len() {
        return Err(format!(
            "BMS Xᵀ diag(w) Y dimension mismatch: x_rows={rows}, y_rows={rows_y}, \
             weights={}",
            weights.len()
        ));
    }
    let Some(runtime) =
        gam_gpu::device_runtime::GpuRuntime::resolve(gam_gpu::global_policy())
            .map_err(String::from)?
    else {
        return Ok(None);
    };
    if !runtime.policy().xtwy_target_is_gpu(rows, p_x, q, true) {
        return Ok(None);
    }
    require_selected_cuda_gram_result(
        "Xᵀ diag(w) Y",
        rows,
        p_x,
        q,
        gam_gpu::blas::xt_diag_y_cuda(runtime, x.view(), weights, y.view()),
    )
    .map(Some)
}

/// Off-Linux companion to [`try_gpu_xt_diag_y`]: CUDA is never admitted.
#[cfg(not(target_os = "linux"))]
fn try_gpu_xt_diag_y<SX: ndarray::Data<Elem = f64>, SY: ndarray::Data<Elem = f64>>(
    x: &ndarray::ArrayBase<SX, ndarray::Ix2>,
    weights: ArrayView1<'_, f64>,
    y: &ndarray::ArrayBase<SY, ndarray::Ix2>,
) -> Result<Option<Array2<f64>>, String> {
    if x.nrows() != y.nrows() || x.nrows() != weights.len() {
        return Err(format!(
            "BMS Xᵀ diag(w) Y dimension mismatch: x_rows={}, y_rows={}, weights={}",
            x.nrows(),
            y.nrows(),
            weights.len()
        ));
    }
    Ok(None)
}

pub(super) fn new_cell_moment_lru_cache(
    policy: &gam_runtime::resource::ResourcePolicy,
) -> Arc<exact_kernel::CellMomentLruCache> {
    let budget = policy.max_single_materialization_bytes;
    // The cell-moment memo holds many small entries and is consulted by every
    // row of the parallel exact-cache build (one lookup per evaluated cubic
    // cell, many per row, across all `n` rows in `into_par_iter`). A single
    // lock therefore serializes the whole build — observed as ~1 busy core at
    // large-scale n. Partition the cache well past the worker count so concurrent
    // lookups on distinct cells rarely land in the same shard; entries are
    // small so splitting the byte budget is harmless.
    let shard_count = std::thread::available_parallelism()
        .map(|workers| workers.get().saturating_mul(8))
        .unwrap_or(32)
        .clamp(8, 256);
    Arc::new(exact_kernel::CellMomentLruCache::new_sharded(
        budget,
        shard_count,
    ))
}

pub(super) fn new_cell_moment_cache_stats() -> Arc<exact_kernel::CellMomentCacheStats> {
    Arc::new(exact_kernel::CellMomentCacheStats::default())
}

// Chunk-size and budget constants for row-primary Hessian caches live in
// `super::*` (see BMS_ROW_PRIMARY_HESSIAN_* in `mod.rs`). The trailing
// rationale comments below documented their derivation:
//   * Rows within a chunk are processed sequentially. Flexible exact-Newton
//     caches keep only the pre-solved row context; primary jets are recomputed
//     in chunk-local work to avoid retaining O(n * p_primary^2) Hessian
//     storage.
//   * A single new row-primary Hessian cache may consume up to a fraction of
//     currently-available RAM. The 4× safety margin guards against
//     fragmentation, other workspace allocations, and the rayon parallel
//     build's transient per-thread scratch.
//   * The summed bytes pinned across all live row-primary Hessian caches is
//     capped at a fraction of available RAM at construction time —
//     independent of the per-cache cap so that two co-resident workspaces
//     cannot together consume the whole budget.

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
        let hessian_source = include_str!("hessian_paths.rs");
        let row_kernel_source = include_str!("row_kernel.rs");

        assert!(!hessian_source.contains(concat!("and_then(|w| ", "try_gpu_xt_diag")));
        assert!(!hessian_source.contains(concat!("if let Some(gpu_gram) = ", "try_gpu_xt_diag_x")));
        let rigid_start = row_kernel_source
            .find("fn rigid_joint_hessian_on_gpu(")
            .expect("rigid joint-Hessian CUDA boundary must exist");
        let rigid_end = row_kernel_source[rigid_start..]
            .find("\n}\n\nimpl BernoulliRigidRowKernel")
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

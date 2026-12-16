use super::family::BernoulliMarginalSlopeFamily;
use super::*;

/// Which coefficient sub-block a psi row lives in.
///
/// `resolve_psi_axis_spec` admits only block 0 (marginal) and block 1
/// (slope) and rejects every other index before an axis exists, so the
/// Hessian scatter paths only ever see those two. Carrying that as a
/// two-variant type lets them match exhaustively — a third spatial block
/// forces each scatter site to be revisited rather than having its
/// contribution silently dropped by a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PsiBlock {
    Marginal,
    Slope,
}

impl PsiBlock {
    /// Convert a spatial block index as produced by `resolve_psi_axis_spec`.
    pub(super) fn from_index(block_idx: usize) -> Result<Self, String> {
        match block_idx {
            0 => Ok(Self::Marginal),
            1 => Ok(Self::Slope),
            other => Err(format!(
                "bernoulli marginal-slope psi Hessian: spatial block {other} has no psi \
                 coefficient sub-block (expected 0 = marginal or 1 = slope)"
            )),
        }
    }
}

/// Block-local psi derivative row: avoids allocating a full p-vector
/// when the psi derivative lives in a single channel (marginal or slope).
pub(super) struct BlockPsiRow {
    /// Which parameter block (0 = marginal, 1 = slope).
    pub(super) block_idx: usize,
    /// Coefficient range in global (flat) space for this block.
    pub(super) range: std::ops::Range<usize>,
    /// The p_block-length psi design derivative row.
    pub(super) local_vec: Array1<f64>,
}

pub(super) struct PsiAxisSpec {
    pub(super) block_idx: usize,
    pub(super) idx_primary: usize,
    pub(super) psi_map: gam_custom_family::PsiDesignMap,
}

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
// ── Block-local Hessian accumulator for Bernoulli marginal-slope ─────
//
// The two large blocks are marginal (p_m) and slope (p_g).
// Optional h/w blocks are tiny (1-5 params each), so their contributions
// go into a dense p_total x p_total correction matrix.  The main savings
// is avoiding O(n * (p_m^2 + p_g^2)) dense accumulation into a full p*p target.

pub(super) struct BernoulliBlockHessianAccumulator {
    pub(super) h_mm: Array2<f64>,
    pub(super) h_gg: Array2<f64>,
    pub(super) h_mg: Array2<f64>,
    pub(super) dense_correction: Option<Array2<f64>>,
    /// One-row scratch for [`Self::add_rank1_psi_cross`], which needs the
    /// row's VALUES rather than the row-indexed `syr` the other pullbacks use.
    ///
    /// `try_row_chunk(row..row + 1)` returns an owned `Array2`, so reading the
    /// two rows allocated and freed twice per call — and the ψ-hyper build
    /// calls this three times per `(i, j)` axis pair per row. On this issue's
    /// rigid marginal-slope arm a frame-pointer profile put 6.9 % of the whole
    /// fit in `_int_malloc`/`_int_free` under exactly that (gam#979). The
    /// buffers are owned by the accumulator, which is already per-worker.
    marginal_row: Array2<f64>,
    slope_row: Array2<f64>,
}

impl BernoulliBlockHessianAccumulator {
    pub(super) fn new(slices: &BlockSlices) -> Self {
        let p_m = slices.marginal.len();
        let p_g = slices.slope.len();
        let has_hw = slices.h.is_some() || slices.w.is_some();
        Self {
            h_mm: Array2::zeros((p_m, p_m)),
            h_gg: Array2::zeros((p_g, p_g)),
            h_mg: Array2::zeros((p_m, p_g)),
            dense_correction: if has_hw {
                Some(Array2::zeros((slices.total, slices.total)))
            } else {
                None
            },
            marginal_row: Array2::zeros((1, p_m)),
            slope_row: Array2::zeros((1, p_g)),
        }
    }

    /// Accumulate a primary-space Hessian into block-local matrices.
    /// The marginal block uses H[0,0], slope uses H[1,1],
    /// cross uses H[0,1].  All h/w cross-blocks go to dense_correction.
    pub(super) fn add_pullback(
        &mut self,
        family: &BernoulliMarginalSlopeFamily,
        row: usize,
        slices: &BlockSlices,
        primary: &PrimarySlices,
        primary_hessian: &Array2<f64>,
    ) {
        let h = primary_hessian;

        // marginal x marginal: H[0,0] * x_row outer x_row
        family
            .marginal_design
            .syr_row_into(row, h[[0, 0]], &mut self.h_mm)
            .expect("marginal syr_row_into dimension mismatch");

        // slope x slope: H[1,1] * g_row outer g_row
        family
            .slope_design
            .syr_row_into(row, h[[1, 1]], &mut self.h_gg)
            .expect("slope syr_row_into dimension mismatch");

        // marginal x slope: H[0,1] * x_row outer g_row
        if h[[0, 1]] != 0.0 {
            family
                .marginal_design
                .row_outer_into_view(
                    row,
                    &family.slope_design,
                    h[[0, 1]],
                    self.h_mg.view_mut(),
                )
                .expect("marginal-slope row_outer_into dimension mismatch");
        }

        // h/w cross-blocks -> dense_correction
        if let Some(ref mut dc) = self.dense_correction {
            family.add_pullback_primary_hessian_hw_only(dc, row, slices, primary, h.view());
        }
    }

    /// Fast-path pullback for the rigid (no flex / no h/w / no dense_correction)
    /// joint-Hessian directional-derivative path. Takes the 2x2 contracted
    /// Hessian as a stack `[[f64; 2]; 2]` plus a scalar weight, so the caller
    /// does not allocate an `Array2` per row.
    ///
    /// Equivalent to `add_pullback` with `h[i][j] = t[i][j] * w` but skips the
    /// `dense_correction` branch — which is `None` whenever this method is
    /// reached because the flex-inactive path constructs the accumulator from
    /// `BlockSlices` with no `h`/`w` ranges.
    pub(super) fn add_pullback_rigid_2x2(
        &mut self,
        family: &BernoulliMarginalSlopeFamily,
        row: usize,
        t: &[[f64; 2]; 2],
        w: f64,
    ) {
        assert!(
            self.dense_correction.is_none(),
            "add_pullback_rigid_2x2 called on accumulator with dense_correction"
        );
        let h00 = t[0][0] * w;
        let h11 = t[1][1] * w;
        let h01 = t[0][1] * w;

        family
            .marginal_design
            .syr_row_into(row, h00, &mut self.h_mm)
            .expect("marginal syr_row_into dimension mismatch");

        family
            .slope_design
            .syr_row_into(row, h11, &mut self.h_gg)
            .expect("slope syr_row_into dimension mismatch");

        if h01 != 0.0 {
            family
                .marginal_design
                .row_outer_into_view(row, &family.slope_design, h01, self.h_mg.view_mut())
                .expect("marginal-slope row_outer_into dimension mismatch");
        }
    }

    pub(super) fn add_hw_pullback_only(
        &mut self,
        family: &BernoulliMarginalSlopeFamily,
        row: usize,
        slices: &BlockSlices,
        primary: &PrimarySlices,
        primary_hessian: &Array2<f64>,
    ) {
        if let Some(ref mut dc) = self.dense_correction {
            family.add_pullback_primary_hessian_hw_only(
                dc,
                row,
                slices,
                primary,
                primary_hessian.view(),
            );
        }
    }

    pub(super) fn add_weighted_design_grams(
        &mut self,
        family: &BernoulliMarginalSlopeFamily,
        rows: std::ops::Range<usize>,
        w_mm: &Array1<f64>,
        w_mg: &Array1<f64>,
        w_gg: &Array1<f64>,
    ) -> Result<(), String> {
        // Zero-copy fast path: when BOTH designs are materialised dense the
        // weighted Gram products read the chunk rows straight from the stored
        // matrix as borrowed views. `try_row_chunk` would instead `.to_owned()`
        // a fresh `(rows × p)` `Array2` every chunk every cycle — the dominant
        // `OwnedRepr<f64>` alloc/`drop_in_place` churn the cold marginal-slope
        // fit pays across its repeated inner-Newton and outer-evaluation passes.
        // `fast_xt_diag_*` is generic over `Data<Elem = f64>`, so an
        // `ArrayView2` slice feeds the identical BLAS-3 kernels with identical
        // arithmetic — exact, just without the copy.
        if let (Some(x_full), Some(g_full)) = (
            family.marginal_design.as_dense_ref(),
            family.slope_design.as_dense_ref(),
        ) {
            let x = x_full.slice(s![rows.clone(), ..]);
            let g = g_full.slice(s![rows, ..]);
            self.add_weighted_design_grams_from_chunks(&x, &g, w_mm, w_mg, w_gg)?;
            return Ok(());
        }
        let x = family
            .marginal_design
            .try_row_chunk(rows.clone())
            .map_err(|e| format!("bernoulli marginal_design try_row_chunk: {e}"))?;
        let g = family
            .slope_design
            .try_row_chunk(rows)
            .map_err(|e| format!("bernoulli slope_design try_row_chunk: {e}"))?;
        self.add_weighted_design_grams_from_chunks(&x, &g, w_mm, w_mg, w_gg)?;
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

    /// Batch the exact h/w pullback terms for one row chunk.
    ///
    /// The large marginal/slope blocks are already accumulated as chunked
    /// weighted Gram products.  h/w used to be the remaining per-row dense
    /// path: for every sampled row and every h/w coordinate we performed two
    /// design-row AXPYs (column plus symmetric row).  At large-scale `n` that
    /// repeated row materialization dominates even though the h/w blocks are
    /// tiny.  This routine keeps the same exact Hessian entries, but turns the
    /// cross terms into `X_chunk^T weights` / `G_chunk^T weights` products and
    /// sums the tiny h/w self-blocks in registers.
    pub(super) fn add_weighted_hw_cross_terms(
        &mut self,
        family: &BernoulliMarginalSlopeFamily,
        rows: std::ops::Range<usize>,
        slices: &BlockSlices,
        h_q: Option<&Array2<f64>>,
        h_g: Option<&Array2<f64>>,
        h_h: Option<&Array2<f64>>,
        w_q: Option<&Array2<f64>>,
        w_g: Option<&Array2<f64>>,
        h_w: Option<&Array2<f64>>,
        w_w: Option<&Array2<f64>>,
    ) -> Result<(), String> {
        let Some(dc) = self.dense_correction.as_mut() else {
            return Ok(());
        };

        let need_marginal = h_q.is_some() || w_q.is_some();
        let need_slope = h_g.is_some() || w_g.is_some();
        // Zero-copy fast path: when a design is materialised dense, borrow the
        // chunk rows as an `ArrayView2` (wrapped in `CowArray`) instead of
        // `.to_owned()`-copying a fresh `Array2` per chunk per cycle. `fast_atb`
        // is generic over `Data<Elem = f64>`, so the borrowed view drives the
        // identical BLAS-3 kernel with identical arithmetic — exact, no copy.
        let x: Option<ndarray::CowArray<'_, f64, ndarray::Ix2>> = if need_marginal {
            Some(match family.marginal_design.as_dense_ref() {
                Some(x_full) => x_full.slice(s![rows.clone(), ..]).into(),
                None => family
                    .marginal_design
                    .try_row_chunk(rows.clone())
                    .map_err(|e| format!("bernoulli marginal_design try_row_chunk: {e}"))?
                    .into(),
            })
        } else {
            None
        };
        let g: Option<ndarray::CowArray<'_, f64, ndarray::Ix2>> = if need_slope {
            Some(match family.slope_design.as_dense_ref() {
                Some(g_full) => g_full.slice(s![rows.clone(), ..]).into(),
                None => family
                    .slope_design
                    .try_row_chunk(rows.clone())
                    .map_err(|e| format!("bernoulli slope_design try_row_chunk: {e}"))?
                    .into(),
            })
        } else {
            None
        };

        if let (Some(block_h), Some(hq)) = (slices.h.as_ref(), h_q) {
            let x = x.as_ref().expect("marginal chunk for h/q cross");
            let cross = gam_linalg::faer_ndarray::fast_atb(x, hq);
            for (local_idx, global_idx) in block_h.clone().enumerate() {
                let col = cross.column(local_idx);
                dc.slice_mut(s![slices.marginal.clone(), global_idx])
                    .scaled_add(1.0, &col);
                dc.slice_mut(s![global_idx, slices.marginal.clone()])
                    .scaled_add(1.0, &col);
            }
        }
        if let (Some(block_h), Some(hg)) = (slices.h.as_ref(), h_g) {
            let g = g.as_ref().expect("slope chunk for h/g cross");
            let cross = gam_linalg::faer_ndarray::fast_atb(g, hg);
            for (local_idx, global_idx) in block_h.clone().enumerate() {
                let col = cross.column(local_idx);
                dc.slice_mut(s![slices.slope.clone(), global_idx])
                    .scaled_add(1.0, &col);
                dc.slice_mut(s![global_idx, slices.slope.clone()])
                    .scaled_add(1.0, &col);
            }
        }
        if let (Some(block_h), Some(hh)) = (slices.h.as_ref(), h_h) {
            dc.slice_mut(s![block_h.clone(), block_h.clone()])
                .scaled_add(1.0, hh);
        }

        if let (Some(block_w), Some(wq)) = (slices.w.as_ref(), w_q) {
            let x = x.as_ref().expect("marginal chunk for w/q cross");
            let cross = gam_linalg::faer_ndarray::fast_atb(x, wq);
            for (local_idx, global_idx) in block_w.clone().enumerate() {
                let col = cross.column(local_idx);
                dc.slice_mut(s![slices.marginal.clone(), global_idx])
                    .scaled_add(1.0, &col);
                dc.slice_mut(s![global_idx, slices.marginal.clone()])
                    .scaled_add(1.0, &col);
            }
        }
        if let (Some(block_w), Some(wg)) = (slices.w.as_ref(), w_g) {
            let g = g.as_ref().expect("slope chunk for w/g cross");
            let cross = gam_linalg::faer_ndarray::fast_atb(g, wg);
            for (local_idx, global_idx) in block_w.clone().enumerate() {
                let col = cross.column(local_idx);
                dc.slice_mut(s![slices.slope.clone(), global_idx])
                    .scaled_add(1.0, &col);
                dc.slice_mut(s![global_idx, slices.slope.clone()])
                    .scaled_add(1.0, &col);
            }
        }
        if let (Some(block_h), Some(block_w), Some(hw)) =
            (slices.h.as_ref(), slices.w.as_ref(), h_w)
        {
            dc.slice_mut(s![block_h.clone(), block_w.clone()])
                .scaled_add(1.0, hw);
            dc.slice_mut(s![block_w.clone(), block_h.clone()])
                .scaled_add(1.0, &hw.t());
        }
        if let (Some(block_w), Some(ww)) = (slices.w.as_ref(), w_w) {
            dc.slice_mut(s![block_w.clone(), block_w.clone()])
                .scaled_add(1.0, ww);
        }

        Ok(())
    }

    /// Add a rank-1 update from psi_row (in the psi block) crossed with the
    /// pullback of a primary-space vector.  Adds both left outer right and right outer left.
    ///
    /// psi_row lives in block `psi_block_idx` (0=marginal, 1=slope).
    /// right_primary is a primary-space vector; its [0] component maps to marginal,
    /// [1] to slope, and the rest to h/w (dense correction).
    ///
    /// Design rows are materialized once via `try_row_chunk` and reused across
    /// the psi-index rank-1 sweeps.  Without that, `axpy_row_into` on a Lazy
    /// operator re-dispatches `row_chunk_into` for every nonzero psi index
    /// (psi_dim×rank-2 = 2*psi_dim row materializations per call), which is
    /// the dominant cost of joint-spatial Hessian builds at large scale.
    pub(super) fn add_rank1_psi_cross(
        &mut self,
        family: &BernoulliMarginalSlopeFamily,
        row: usize,
        slices: &BlockSlices,
        primary: &PrimarySlices,
        psi_block_idx: usize,
        psi_row: &Array1<f64>,
        right_primary: ArrayView1<'_, f64>,
    ) -> Result<(), String> {
        let psi_block = PsiBlock::from_index(psi_block_idx)?;
        let need_marg = right_primary[0] != 0.0;
        let need_log = right_primary[1] != 0.0;
        // Into the accumulator's own scratch, not a fresh allocation per call:
        // `row_chunk_into` writes the same values `try_row_chunk` would have
        // returned. See the buffers' documentation on the struct.
        if need_marg {
            family
                .marginal_design
                .row_chunk_into(row..row + 1, self.marginal_row.view_mut())
                .expect("marginal row_chunk_into in add_rank1_psi_cross");
        }
        if need_log {
            family
                .slope_design
                .row_chunk_into(row..row + 1, self.slope_row.view_mut())
                .expect("slope row_chunk_into in add_rank1_psi_cross");
        }
        // Moved out so the accumulator's own blocks can be borrowed mutably
        // below; returned to `self` at the end so the next call reuses them.
        // There is no early exit between here and that restore.
        let marginal_row = std::mem::take(&mut self.marginal_row);
        let slope_row = std::mem::take(&mut self.slope_row);
        let x_row = need_marg.then(|| marginal_row.row(0));
        let g_row = need_log.then(|| slope_row.row(0));

        // Marginal component of right_primary
        if let Some(x_row) = x_row {
            match psi_block {
                PsiBlock::Marginal => {
                    // psi=marginal, right=marginal -> h_mm, symmetric rank-2
                    // h_mm += s * (psi outer x_row + x_row outer psi)
                    let s = right_primary[0];
                    let p = x_row.len();
                    assert_eq!(psi_row.len(), p);
                    assert_eq!(self.h_mm.nrows(), p);
                    assert_eq!(self.h_mm.ncols(), p);
                    for i in 0..p {
                        let psi_i = psi_row[i];
                        if psi_i == 0.0 {
                            continue;
                        }
                        let coef = s * psi_i;
                        let mut row_i = self.h_mm.row_mut(i);
                        for j in 0..p {
                            row_i[j] += coef * x_row[j];
                        }
                        // Transpose half: h_mm.col(i) += coef * x_row
                        for j in 0..p {
                            self.h_mm[[j, i]] += coef * x_row[j];
                        }
                    }
                }
                PsiBlock::Slope => {
                    // psi=slope, right=marginal -> h_mg (marginal x slope)
                    // h_mg += right_primary[0] * outer(x_row, psi)
                    let s = right_primary[0];
                    let pm = x_row.len();
                    let pl = psi_row.len();
                    assert_eq!(self.h_mg.nrows(), pm);
                    assert_eq!(self.h_mg.ncols(), pl);
                    for j in 0..pl {
                        let psi_j = psi_row[j];
                        if psi_j == 0.0 {
                            continue;
                        }
                        let coef = s * psi_j;
                        for i in 0..pm {
                            self.h_mg[[i, j]] += coef * x_row[i];
                        }
                    }
                }
            }
        }

        // Slope component of right_primary
        if let Some(g_row) = g_row {
            match psi_block {
                PsiBlock::Marginal => {
                    // psi=marginal, right=slope -> h_mg (marginal x slope)
                    // h_mg += right_primary[1] * outer(psi, g_row)
                    let s = right_primary[1];
                    let pm = psi_row.len();
                    let pl = g_row.len();
                    assert_eq!(self.h_mg.nrows(), pm);
                    assert_eq!(self.h_mg.ncols(), pl);
                    for i in 0..pm {
                        let psi_i = psi_row[i];
                        if psi_i == 0.0 {
                            continue;
                        }
                        let coef = s * psi_i;
                        let mut row_i = self.h_mg.row_mut(i);
                        for j in 0..pl {
                            row_i[j] += coef * g_row[j];
                        }
                    }
                }
                PsiBlock::Slope => {
                    // psi=slope, right=slope -> h_gg, symmetric rank-2
                    // h_gg += s * (psi outer g_row + g_row outer psi)
                    let s = right_primary[1];
                    let p = g_row.len();
                    assert_eq!(psi_row.len(), p);
                    assert_eq!(self.h_gg.nrows(), p);
                    assert_eq!(self.h_gg.ncols(), p);
                    for i in 0..p {
                        let psi_i = psi_row[i];
                        if psi_i == 0.0 {
                            continue;
                        }
                        let coef = s * psi_i;
                        let mut row_i = self.h_gg.row_mut(i);
                        for j in 0..p {
                            row_i[j] += coef * g_row[j];
                        }
                        for j in 0..p {
                            self.h_gg[[j, i]] += coef * g_row[j];
                        }
                    }
                }
            }
        }

        // h/w components -> dense_correction
        if let Some(ref mut dc) = self.dense_correction {
            let psi_range = match psi_block {
                PsiBlock::Marginal => slices.marginal.clone(),
                PsiBlock::Slope => slices.slope.clone(),
            };
            if let (Some(ph), Some(bh)) = (primary.h.as_ref(), slices.h.as_ref()) {
                let h_part = right_primary.slice(ndarray::s![ph.start..ph.end]);
                for (li, gi) in psi_range.clone().enumerate() {
                    for (lj, gj) in bh.clone().enumerate() {
                        let val = psi_row[li] * h_part[lj];
                        dc[[gi, gj]] += val;
                        dc[[gj, gi]] += val;
                    }
                }
            }
            if let (Some(pw), Some(bw)) = (primary.w.as_ref(), slices.w.as_ref()) {
                let w_part = right_primary.slice(ndarray::s![pw.start..pw.end]);
                for (li, gi) in psi_range.enumerate() {
                    for (lj, gj) in bw.clone().enumerate() {
                        let val = psi_row[li] * w_part[lj];
                        dc[[gi, gj]] += val;
                        dc[[gj, gi]] += val;
                    }
                }
            }
        }
        self.marginal_row = marginal_row;
        self.slope_row = slope_row;
        Ok(())
    }

    /// Add outer product of two psi block-local rows (possibly in different blocks).
    /// Adds both alpha * (a outer b) and alpha * (b outer a) to maintain symmetry.
    pub(super) fn add_psi_psi_outer(
        &mut self,
        block_i: usize,
        psi_row_i: &Array1<f64>,
        block_j: usize,
        psi_row_j: &Array1<f64>,
        alpha: f64,
    ) {
        add_two_surface_psi_outer(
            block_i,
            psi_row_i,
            block_j,
            psi_row_j,
            alpha,
            0,
            1,
            &mut self.h_mm,
            &mut self.h_gg,
            &mut self.h_mg,
        );
    }

    /// Merge another accumulator into this one (for parallel reduce).
    pub(super) fn add(&mut self, other: &BernoulliBlockHessianAccumulator) {
        self.h_mm += &other.h_mm;
        self.h_gg += &other.h_gg;
        self.h_mg += &other.h_mg;
        if let (Some(ref mut dc), Some(odc)) = (
            self.dense_correction.as_mut(),
            other.dense_correction.as_ref(),
        ) {
            dc.scaled_add(1.0, odc);
        }
    }

    pub(super) fn to_dense(&self, slices: &BlockSlices) -> Array2<f64> {
        let mut out = Array2::zeros((slices.total, slices.total));
        out.slice_mut(s![slices.marginal.clone(), slices.marginal.clone()])
            .assign(&self.h_mm);
        out.slice_mut(s![slices.slope.clone(), slices.slope.clone()])
            .assign(&self.h_gg);
        out.slice_mut(s![slices.marginal.clone(), slices.slope.clone()])
            .assign(&self.h_mg);
        out.slice_mut(s![slices.slope.clone(), slices.marginal.clone()])
            .assign(&self.h_mg.t());
        if let Some(ref dc) = self.dense_correction {
            out += dc;
        }
        out
    }

    pub(super) fn into_operator(self, slices: &BlockSlices) -> BernoulliBlockHessianOperator {
        BernoulliBlockHessianOperator {
            h_mm: self.h_mm,
            h_gg: self.h_gg,
            h_mg: self.h_mg,
            dense_correction: self.dense_correction,
            marginal: slices.marginal.clone(),
            slope: slices.slope.clone(),
            total: slices.total,
        }
    }
}

/// Block-structured HyperOperator for Bernoulli marginal-slope psi Hessians.
/// Stores 3 block matrices (h_mm, h_gg, h_mg) plus an optional dense correction
/// for h/w cross-blocks.  Matvec is O(p_m^2 + p_g^2 + p_m*p_g) for the block part,
/// plus O(p_total^2) only if h/w blocks exist (which is rare and tiny).
pub(super) struct BernoulliBlockHessianOperator {
    pub(super) h_mm: Array2<f64>,
    pub(super) h_gg: Array2<f64>,
    pub(super) h_mg: Array2<f64>,
    pub(super) dense_correction: Option<Array2<f64>>,
    pub(super) marginal: std::ops::Range<usize>,
    pub(super) slope: std::ops::Range<usize>,
    pub(super) total: usize,
}

impl HyperOperator for BernoulliBlockHessianOperator {
    fn dim(&self) -> usize {
        self.total
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::zeros(self.total);
        self.mul_vec_into(v.view(), out.view_mut());
        out
    }

    fn mul_vec_view(&self, v: ArrayView1<'_, f64>) -> Array1<f64> {
        let mut out = Array1::zeros(self.total);
        self.mul_vec_into(v, out.view_mut());
        out
    }

    /// Write the block-structured matrix-vector product directly into caller-
    /// owned storage. Avoids the two intermediate `Array1` allocations that
    /// the default `mul_vec_into → mul_vec_view → to_owned + mul_vec` chain
    /// would incur. The psi-Hessian outer-eval path calls this once per
    /// ψ-direction per trace sweep; at large scale (rank ≈ 32) the saving
    /// is ~64 allocations per REML gradient step.
    fn mul_vec_into(&self, v: ArrayView1<'_, f64>, mut out: ArrayViewMut1<'_, f64>) {
        let v_m = v.slice(s![self.marginal.clone()]);
        let v_g = v.slice(s![self.slope.clone()]);
        out.fill(0.0);
        {
            let mut o_m = out.slice_mut(s![self.marginal.clone()]);
            o_m += &self.h_mm.dot(&v_m);
            o_m += &self.h_mg.dot(&v_g);
        }
        {
            let mut o_g = out.slice_mut(s![self.slope.clone()]);
            o_g += &self.h_mg.t().dot(&v_m);
            o_g += &self.h_gg.dot(&v_g);
        }
        if let Some(ref dc) = self.dense_correction {
            out += &dc.dot(&v.to_owned());
        }
    }

    fn bilinear(&self, v: &Array1<f64>, u: &Array1<f64>) -> f64 {
        let v_m = v.slice(s![self.marginal.clone()]);
        let v_g = v.slice(s![self.slope.clone()]);
        let u_m = u.slice(s![self.marginal.clone()]);
        let u_g = u.slice(s![self.slope.clone()]);
        // Diagonal blocks
        let mut total = v_m.dot(&self.h_mm.dot(&u_m));
        total += v_g.dot(&self.h_gg.dot(&u_g));
        // Off-diagonal blocks (symmetric)
        total += v_m.dot(&self.h_mg.dot(&u_g));
        total += v_g.dot(&self.h_mg.t().dot(&u_m));
        // Dense correction
        if let Some(ref dc) = self.dense_correction {
            total += v.dot(&dc.dot(u));
        }
        total
    }

    fn to_dense(&self) -> Array2<f64> {
        let mut out = Array2::zeros((self.total, self.total));
        out.slice_mut(s![self.marginal.clone(), self.marginal.clone()])
            .assign(&self.h_mm);
        out.slice_mut(s![self.slope.clone(), self.slope.clone()])
            .assign(&self.h_gg);
        out.slice_mut(s![self.marginal.clone(), self.slope.clone()])
            .assign(&self.h_mg);
        out.slice_mut(s![self.slope.clone(), self.marginal.clone()])
            .assign(&self.h_mg.t());
        if let Some(ref dc) = self.dense_correction {
            out += dc;
        }
        out
    }

    fn is_implicit(&self) -> bool {
        false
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

/// The kernel's derivative contractions over one cell, of coefficient polynomials in the
/// global `z`.
impl CachedDenestedCellMoments {
    pub(super) fn first(
        &self,
        r: &[f64],
    ) -> Result<f64, String> {
        exact_kernel::cell_first_derivative_from_moments(
            r,
            &self.state.moments,
        )
    }

    pub(super) fn second(
        &self,
        cell: exact_kernel::DenestedCubicCell,
        r: &[f64],
        s: &[f64],
        rs: &[f64],
    ) -> Result<f64, String> {
        exact_kernel::cell_second_derivative_from_moments(
            cell,
            r,
            s,
            rs,
            &self.state.moments,
        )
    }

    pub(super) fn third(
        &self,
        cell: exact_kernel::DenestedCubicCell,
        r: &[f64],
        s: &[f64],
        t: &[f64],
        rs: &[f64],
        rt: &[f64],
        st: &[f64],
        rst: &[f64],
    ) -> Result<f64, String> {
        exact_kernel::cell_third_derivative_from_moments(
            cell,
            r,
            s,
            t,
            rs,
            rt,
            st,
            rst,
            &self.state.moments,
        )
    }

    pub(super) fn fourth(
        &self,
        cell: exact_kernel::DenestedCubicCell,
        r: &[f64],
        s: &[f64],
        t: &[f64],
        u: &[f64],
        rs: &[f64],
        rt: &[f64],
        ru: &[f64],
        st: &[f64],
        su: &[f64],
        tu: &[f64],
        rst: &[f64],
        rsu: &[f64],
        rtu: &[f64],
        stu: &[f64],
        rstu: &[f64],
    ) -> Result<f64, String> {
        exact_kernel::cell_fourth_derivative_from_moments(
            cell,
            r,
            s,
            t,
            u,
            rs,
            rt,
            ru,
            st,
            su,
            tu,
            rst,
            rsu,
            rtu,
            stu,
            rstu,
            &self.state.moments,
        )
    }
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

/// Accumulate a flex-block (h or w) per-row gradient and Hessian
/// contribution from the primary-space scratch buffer into the
/// block-local accumulators.
///
/// The flex blocks (link wiggle h, time wiggle w) sit at
/// `primary_range = [start, start+len)` inside the per-row primary-space
/// gradient `scratch.grad` and Hessian `scratch.hess`. Their primary
/// scalars equal the block coefficients (no design pull-back), so the
/// block accumulators are simple sums of the per-row sub-vector and
/// symmetric sub-matrix.
///
/// Mathematical equivalence with the previous index-by-index loop:
/// * `grad[i] += -scratch.grad[start + i]` — applies the
///   `exact_newton_score_component_from_objective_gradient` sign
///   convention (which is just negation) elementwise.
/// * `hess[r, c] += scratch.hess[start + r, start + c]` — full square
///   block, identical to the prior nested for-loop.
///
/// Implementation uses ndarray slice arithmetic so the loop becomes
/// vectorisable contiguous memory traffic instead of a doubly-nested
/// scalar `Array2` `[[r, c]]` index, which was bounds-checked twice
/// per element.
#[inline]
fn accumulate_flex_block_grad_hess(
    primary_range: &std::ops::Range<usize>,
    scratch: &BernoulliMarginalSlopeFlexRowScratch,
    grad: &mut Array1<f64>,
    hess: &mut Array2<f64>,
) {
    let start = primary_range.start;
    let end = primary_range.end;
    let src_g = scratch.grad.slice(s![start..end]);
    // grad += -src_g  (negate to convert objective gradient to score component)
    grad.scaled_add(-1.0, &src_g);
    let src_h = scratch.hess.slice(s![start..end, start..end]);
    *hess += &src_h;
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

pub(super) struct BernoulliExactNewtonAccumulator {
    pub(super) ll: f64,
    pub(super) grad_marginal: Array1<f64>,
    pub(super) grad_slope: Array1<f64>,
    pub(super) hess_marginal: Array2<f64>,
    pub(super) hess_slope: Array2<f64>,
    pub(super) grad_h: Option<Array1<f64>>,
    pub(super) grad_w: Option<Array1<f64>>,
    pub(super) hess_h: Option<Array2<f64>>,
    pub(super) hess_w: Option<Array2<f64>>,
}

impl BernoulliExactNewtonAccumulator {
    pub(super) fn new(slices: &BlockSlices) -> Self {
        Self {
            ll: 0.0,
            grad_marginal: Array1::zeros(slices.marginal.len()),
            grad_slope: Array1::zeros(slices.slope.len()),
            hess_marginal: Array2::zeros((slices.marginal.len(), slices.marginal.len())),
            hess_slope: Array2::zeros((slices.slope.len(), slices.slope.len())),
            grad_h: slices.h.as_ref().map(|range| Array1::zeros(range.len())),
            grad_w: slices.w.as_ref().map(|range| Array1::zeros(range.len())),
            hess_h: slices
                .h
                .as_ref()
                .map(|range| Array2::zeros((range.len(), range.len()))),
            hess_w: slices
                .w
                .as_ref()
                .map(|range| Array2::zeros((range.len(), range.len()))),
        }
    }

    /// Pull one independent row's flexible primary derivatives back into the
    /// block-diagonal working sets. This method is intentionally row-local:
    /// callers invoke it only on Rayon thread-local accumulators, then merge
    /// whole accumulators after the row sweep completes.
    pub(super) fn add_pullback_block_diagonals(
        &mut self,
        family: &BernoulliMarginalSlopeFamily,
        row: usize,
        primary: &PrimarySlices,
        row_neglog: f64,
        scratch: &BernoulliMarginalSlopeFlexRowScratch,
    ) -> Result<(), String> {
        self.ll -= row_neglog;
        {
            let mut marginal = self.grad_marginal.view_mut();
            family.marginal_design.axpy_row_into(
                row,
                BernoulliMarginalSlopeFamily::exact_newton_score_component_from_objective_gradient(
                    scratch.grad[0],
                ),
                &mut marginal,
            )?;
        }
        {
            let mut slope = self.grad_slope.view_mut();
            family.slope_design.axpy_row_into(
                row,
                BernoulliMarginalSlopeFamily::exact_newton_score_component_from_objective_gradient(
                    scratch.grad[1],
                ),
                &mut slope,
            )?;
        }
        family
            .marginal_design
            .syr_row_into(row, scratch.hess[[0, 0]], &mut self.hess_marginal)?;
        family
            .slope_design
            .syr_row_into(row, scratch.hess[[1, 1]], &mut self.hess_slope)?;

        if let (Some(primary_h), Some(grad_h), Some(hess_h)) = (
            primary.h.as_ref(),
            self.grad_h.as_mut(),
            self.hess_h.as_mut(),
        ) {
            accumulate_flex_block_grad_hess(primary_h, scratch, grad_h, hess_h);
        }
        if let (Some(primary_w), Some(grad_w), Some(hess_w)) = (
            primary.w.as_ref(),
            self.grad_w.as_mut(),
            self.hess_w.as_mut(),
        ) {
            accumulate_flex_block_grad_hess(primary_w, scratch, grad_w, hess_w);
        }
        Ok(())
    }

    pub(super) fn add(&mut self, other: &Self) {
        self.ll += other.ll;
        self.grad_marginal += &other.grad_marginal;
        self.grad_slope += &other.grad_slope;
        self.hess_marginal += &other.hess_marginal;
        self.hess_slope += &other.hess_slope;
        add_optional_vector(&mut self.grad_h, &other.grad_h);
        add_optional_vector(&mut self.grad_w, &other.grad_w);
        add_optional_matrix(&mut self.hess_h, &other.hess_h);
        add_optional_matrix(&mut self.hess_w, &other.hess_w);
    }
}

pub(super) fn add_weighted_chunk_gradient<S: ndarray::Data<Elem = f64>>(
    chunk: &ndarray::ArrayBase<S, ndarray::Ix2>,
    weights: &[f64],
    target: &mut Array1<f64>,
) {
    let weights_view = ndarray::ArrayView1::from(weights);
    *target += &gam_linalg::faer_ndarray::fast_atv(chunk, &weights_view);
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

pub(super) fn add_weighted_chunk_gram<S: ndarray::Data<Elem = f64>>(
    chunk: &ndarray::ArrayBase<S, ndarray::Ix2>,
    weights: &[f64],
    target: &mut Array2<f64>,
) -> Result<(), String> {
    // Biobank-scale lever: route the chunked `Xᵀ diag(w) X` Gram to the CUDA
    // f64 GEMM when a device is present and the chunk clears the device flop
    // floor. CPU execution occurs only when policy declines CUDA before launch;
    // a selected device operation must return its Gram or surface an error.
    match try_gpu_xt_diag_x(chunk, ndarray::ArrayView1::from(weights))? {
        Some(gpu_gram) => *target += &gpu_gram,
        None => {
            let weights_view = ndarray::ArrayView1::from(weights);
            *target += &gam_linalg::faer_ndarray::fast_xt_diag_x(chunk, &weights_view);
        }
    }
    Ok(())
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

    fn assert_call_sites_propagate_result(source: &str, call: &str, expected: usize) {
        let sites = source.match_indices(call).collect::<Vec<_>>();
        assert_eq!(
            sites.len(),
            expected,
            "unexpected number of `{call}` call sites"
        );
        for (offset, _) in sites {
            let statement = source[offset..]
                .split_once(';')
                .map(|(statement, _)| statement)
                .expect("Gram call statement must end with a semicolon");
            assert!(
                statement.trim_end().ends_with('?'),
                "Gram call does not propagate its Result: {statement}"
            );
        }
    }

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
    fn every_bms_gram_caller_propagates_selected_cuda_errors_932() {
        let hessian_source = include_str!("hessian_paths.rs");
        let row_kernel_source = include_str!("row_kernel.rs");
        let axis_source = include_str!("axis_direction_search.rs");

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

        assert_call_sites_propagate_result(
            row_kernel_source,
            "add_weighted_design_grams_from_chunks(",
            4,
        );
        assert_call_sites_propagate_result(
            axis_source,
            "add_weighted_design_grams_from_chunks(",
            2,
        );
        assert_call_sites_propagate_result(axis_source, "add_weighted_chunk_gram(", 4);
    }
}

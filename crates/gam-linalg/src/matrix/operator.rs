//! The traits a design implements, and the penalized normal-equation solve.

use crate::faer_ndarray::{FaerArrayView, fast_ab, fast_av};
use crate::utils::PcgSolveInfo;
use super::gram::certify_signed_weights;
use super::materialize::{
    CHUNKED_DENSE_MATERIALIZATION_BYTES, dense_operator_to_dense_by_chunks,
    governed_dense_operator_to_dense_by_chunks, merge_operator_materialization_policies,
};
use super::sparse_factor::SparseFactor;
use super::symmetric::SymmetricMatrix;
use super::weights::{FiniteSignedWeightsView, PsdWeightsView};
use faer::Accum;
use faer::linalg::matmul::matmul;
use gam_runtime::resource::{Governed, MaterializationPolicy, MatrixMaterializationError};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2};
use std::ops::Range;
use std::sync::Arc;

/// Rows an operator streams through at a time.
pub(super) const OPERATOR_ROW_CHUNK_SIZE: usize = 256;

/// Products a matrix-free PCG normal-equation solve may take when the dense
/// `p × p` system exceeds the memory governor's materialization cap, so no
/// factorization can take over.
const MATRIX_FREE_PCG_MAX_ITER: usize = 2000;

/// `(XᵀWX + penalty + ridge·I)·vector`, streamed as `Xᵀ(W(X·vector))`.
pub(super) fn weighted_normal_product<O: LinearOperator + ?Sized>(
    op: &O,
    weights: FiniteSignedWeightsView<'_>,
    vector: &Array1<f64>,
    penalty: Option<&Array2<f64>>,
    ridge: f64,
) -> Array1<f64> {
    assert_eq!(weights.len(), op.nrows(), "weighted normal product weight length mismatch");
    assert_eq!(vector.len(), op.ncols(), "weighted normal product vector length mismatch");
    let mut weighted = op.apply(vector);
    weighted *= &weights.view();
    let mut out = op.apply_transpose(&weighted);
    if let Some(pen) = penalty {
        out += &fast_av(pen, vector);
    }
    if ridge > 0.0 {
        out.scaled_add(ridge, vector);
    }
    out
}

struct PenalizedWeightedNormalOperator<'a, O: LinearOperator + ?Sized> {
    operator: &'a O,
    weights: &'a Array1<f64>,
    finite_weights: FiniteSignedWeightsView<'a>,
    penalty: Option<&'a Array2<f64>>,
    ridge: f64,
}

impl<'a, O: LinearOperator + ?Sized> PenalizedWeightedNormalOperator<'a, O> {
    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.operator
            .apply_weighted_normal(self.finite_weights, vector, self.penalty, self.ridge)
    }

    fn jacobi_preconditioner(&self) -> Result<Array1<f64>, String> {
        let mut diag = self.operator.diag_gram(self.weights)?;
        if let Some(pen) = self.penalty {
            for i in 0..diag.len() {
                diag[i] += pen[[i, i]];
            }
        }
        if self.ridge > 0.0 {
            for i in 0..diag.len() {
                diag[i] += self.ridge;
            }
        }
        Ok(diag)
    }
}

/// `out = lhs · rhs` with one sequential faer GEMM: every entry is the same
/// k-ordered sum whatever the number of rows, so a row range's product equals
/// that range of the whole product.
pub(super) fn sequential_matmul_into(
    lhs: ArrayView2<'_, f64>,
    rhs: ArrayView2<'_, f64>,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), MatrixMaterializationError> {
    if lhs.ncols() != rhs.nrows() || out.dim() != (lhs.nrows(), rhs.ncols()) {
        return Err(MatrixMaterializationError::MissingRowChunk {
            context: "row_chunk_matmul_into shape mismatch",
        });
    }
    if lhs.ncols() == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let mut product = faer::Mat::<f64>::zeros(lhs.nrows(), rhs.ncols());
    let (left, right) = (FaerArrayView::new(&lhs), FaerArrayView::new(&rhs));
    matmul(
        product.as_mut(),
        Accum::Replace,
        left.as_ref(),
        right.as_ref(),
        1.0,
        faer::Par::Seq,
    );
    for ((i, j), value) in out.indexed_iter_mut() {
        *value = product[(i, j)];
    }
    Ok(())
}

/// `out = lhs · rhs` with every entry a compensated dot product (Ogita, Rump and
/// Oishi's Dot2): each product's rounding error is recovered with a fused
/// multiply-add and each partial sum's with TwoSum, so an entry is as accurate
/// as a dot product in twice the working precision, rounded once. The order is
/// fixed, so the result does not depend on the thread count.
pub(super) fn compensated_matmul_into(
    lhs: ArrayView2<'_, f64>,
    rhs: ArrayView2<'_, f64>,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), MatrixMaterializationError> {
    if lhs.ncols() != rhs.nrows() || out.dim() != (lhs.nrows(), rhs.ncols()) {
        return Err(MatrixMaterializationError::MissingRowChunk {
            context: "compensated row_chunk_matmul_into shape mismatch",
        });
    }
    for ((i, c), value) in out.indexed_iter_mut() {
        let (mut sum, mut error) = (0.0_f64, 0.0_f64);
        for (k, &a) in lhs.row(i).iter().enumerate() {
            let b = rhs[[k, c]];
            let product = a * b;
            let product_error = a.mul_add(b, -product);
            let next = sum + product;
            let product_part = next - sum;
            error += (sum - (next - product_part)) + (product - product_part) + product_error;
            sum = next;
        }
        *value = sum + error;
    }
    Ok(())
}

/// The finished `diag(X M Xᵀ)` of a [`DenseDesignOperator::quadratic_form_diag`]:
/// every entry is refused unless finite, then negative rounding drift is set to
/// zero.
///
/// The diagonal is a variance when `M` is a PSD covariance or precision, so a
/// negative entry can only be the rounding of the two products. A non-finite
/// entry can be neither: it means the design, `M` or a product overflowed. It
/// used to be clamped with `f64::max`, which returns its non-`NaN` operand, so a
/// `NaN` or `−∞` came back as an exact zero variance with no error (#4113). The
/// finiteness test runs first because the drift clamp would otherwise also map
/// `−∞` to zero. For finite entries the result is bit-for-bit the old clamp.
pub(super) fn certified_quadratic_form_diag(
    operator: &str,
    mut diagonal: Array1<f64>,
) -> Result<Array1<f64>, String> {
    if let Some((row, value)) = diagonal
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!(
            "{operator}::quadratic_form_diag: diag(X M Xᵀ) is {value} at row {row}; a \
             non-finite design, middle matrix or product has no variance"
        ));
    }
    for value in diagonal.iter_mut() {
        if *value < 0.0 {
            *value = 0.0;
        }
    }
    Ok(diagonal)
}

/// Trait for dense-backed design operators that avoid eager materialization.
///
/// Implement this trait for structured designs (multi-channel, rowwise-Kronecker,
/// etc.) that can perform matvecs and Gram-matrix assembly without forming the
/// full dense matrix. Wrap implementations in `DenseDesignMatrix::Lazy(Arc<..>)`
/// to integrate them with the rest of the codebase while keeping the top-level
/// `DesignMatrix` split strictly `Dense | Sparse`.
pub trait DenseDesignOperator: LinearOperator + Send + Sync {
    fn compute_xtwy(&self, weights: &Array1<f64>, y: &Array1<f64>) -> Result<Array1<f64>, String> {
        // Default: X'(w ⊙ y) via apply_transpose.
        let n = self.nrows();
        if weights.len() != n || y.len() != n {
            return Err(format!(
                "DenseDesignOperator::compute_xtwy dimension mismatch: weights={}, y={}, nrows={}",
                weights.len(),
                y.len(),
                n
            ));
        }
        certify_signed_weights("DenseDesignOperator::compute_xtwy", weights, n)?;
        // Signed-safe XᵀWy: linear in w, so observed-Hessian / non-canonical
        // working weights must flow through unclipped.
        let mut wy = Array1::<f64>::zeros(n);
        ndarray::Zip::from(&mut wy)
            .and(weights)
            .and(y)
            .par_for_each(|o, &w, &yi| *o = w * yi);
        Ok(self.apply_transpose(&wy))
    }

    fn quadratic_form_diag(&self, middle: &Array2<f64>) -> Result<Array1<f64>, String> {
        // Default: diag(X M X') computed in chunks via row_chunk — avoids
        // materializing the full n×p dense matrix at once.
        if middle.nrows() != self.ncols() || middle.ncols() != self.ncols() {
            return Err(format!(
                "DenseDesignOperator::quadratic_form_diag dimension mismatch: {}x{} vs expected {}x{}",
                middle.nrows(),
                middle.ncols(),
                self.ncols(),
                self.ncols()
            ));
        }
        let n = self.nrows();
        let mut out = Array1::<f64>::zeros(n);
        // Process in chunks to bound memory: ~8 MB working set.
        // Two live buffers per chunk (`x_chunk` and `xm_chunk`), so the byte
        // target is split in half. Uses this module's own constant rather
        // than re-typing the literal it already holds (#2704).
        let chunk_size = (CHUNKED_DENSE_MATERIALIZATION_BYTES / (self.ncols().max(1) * 8 * 2))
            .max(16)
            .min(n.max(1));
        let mut start = 0;
        while start < n {
            let end = (start + chunk_size).min(n);
            let x_chunk = self.try_row_chunk(start..end).map_err(|e| e.to_string())?;
            let xm_chunk = fast_ab(&x_chunk, middle);
            let mut chunk_out = out.slice_mut(ndarray::s![start..end]);
            ndarray::Zip::from(&mut chunk_out)
                .and(x_chunk.rows())
                .and(xm_chunk.rows())
                .par_for_each(|o, xr, xmr| *o = xr.dot(&xmr));
            start = end;
        }
        certified_quadratic_form_diag("DenseDesignOperator", out)
    }

    /// Fill a dense row chunk without materializing the full matrix.
    /// Required: every implementor must provide row-local access here.
    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError>;

    /// `rows · rhs` for a row range, written into `out` (`rows.len() × rhs.ncols()`),
    /// with one row of `rhs` per design column. The default reads the rows through
    /// [`Self::row_chunk_into`] and multiplies them with one sequential GEMM. An
    /// operator whose rows are a product of factors overrides it to contract `rhs`
    /// into its own factors first, keeping the association its `apply` uses
    /// rather than rounding each materialized row entry before the product.
    fn row_chunk_matmul_into(
        &self,
        rows: Range<usize>,
        rhs: ArrayView2<'_, f64>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        let mut chunk = Array2::<f64>::zeros((rows.end - rows.start, self.ncols()));
        self.row_chunk_into(rows, chunk.view_mut())?;
        sequential_matmul_into(chunk.view(), rhs, out)
    }

    /// This operator as `S·T`: the storage at its leaves, and one small
    /// coefficient transform for everything composed on top of it. `None` when
    /// some leaf computes its rows instead of storing them.
    fn sparse_factor(&self) -> Option<SparseFactor> {
        None
    }

    /// `‖(X·F)_i‖²` for every row, where the operator has a cheaper route to it
    /// than streaming its dense rows through `F`; `None` sends the caller to
    /// that stream.
    fn structured_row_energy(&self, factor: ArrayView2<'_, f64>) -> Option<Array1<f64>> {
        assert_eq!(factor.nrows(), self.ncols());
        None
    }

    /// Extract a dense row chunk without materializing the full matrix.
    /// Non-panicking owned-chunk API built on top of `row_chunk_into`.
    fn try_row_chunk(&self, rows: Range<usize>) -> Result<Array2<f64>, MatrixMaterializationError> {
        let mut out = Array2::<f64>::zeros((rows.end - rows.start, self.ncols()));
        self.row_chunk_into(rows, out.view_mut())?;
        Ok(out)
    }

    /// Borrow dense storage when this operator already owns it.
    fn as_dense_ref(&self) -> Option<&Array2<f64>> {
        None
    }

    /// Materialization contract captured when this operator-backed design was
    /// selected. Composite operators propagate the strictest contract of their
    /// inputs so a later caller using a more permissive default cannot reverse
    /// an upstream streamed-storage decision.
    fn materialization_policy(&self) -> Option<MaterializationPolicy> {
        None
    }

    /// Batched column extraction: returns an `nrows × cols.len()` dense block
    /// whose k-th column is `apply(e_{cols[k]})`.
    ///
    /// Default impl loops over columns and applies a unit vector per call. Operator
    /// types like `ReparamOperator` that can express the batch as a single GEMM
    /// (`X · Qs[:, cols]`) should override this — it avoids re-walking the inner
    /// matvec for every column.
    fn apply_columns(&self, cols: &[usize]) -> Array2<f64> {
        let n = self.nrows();
        let p = self.ncols();
        let mut out = Array2::<f64>::zeros((n, cols.len()));
        let mut e = Array1::<f64>::zeros(p);
        for (k, &j) in cols.iter().enumerate() {
            assert!(
                j < p,
                "DenseDesignOperator::apply_columns: column index {j} out of bounds (ncols={p})"
            );
            e[j] = 1.0;
            let col = self.apply(&e);
            e[j] = 0.0;
            out.column_mut(k).assign(&col);
        }
        out
    }

    /// Materialize the full dense matrix. Operators that exist precisely to
    /// avoid materialization should still support this for fallback paths,
    /// diagnostics, and prediction.
    fn to_dense(&self) -> Array2<f64>;

    fn estimated_dense_bytes(&self) -> usize {
        self.nrows()
            .saturating_mul(self.ncols())
            .saturating_mul(std::mem::size_of::<f64>())
    }

    fn try_to_dense_with_policy(
        &self,
        policy: &MaterializationPolicy,
        context: &'static str,
    ) -> Result<Arc<Array2<f64>>, MatrixMaterializationError> {
        let effective_policy = merge_operator_materialization_policies(
            Some(policy.clone()),
            self.materialization_policy(),
        )
        .expect("caller policy is always present");
        let bytes = self.estimated_dense_bytes();
        if !effective_policy.allow_operator_materialization {
            return Err(MatrixMaterializationError::Forbidden {
                context,
                mode: gam_runtime::resource::DerivativeStorageMode::AnalyticOperatorRequired,
            });
        }
        if bytes > effective_policy.max_single_dense_bytes {
            return Err(MatrixMaterializationError::TooLarge {
                context,
                nrows: self.nrows(),
                ncols: self.ncols(),
                bytes,
                limit_bytes: effective_policy.max_single_dense_bytes,
            });
        }
        dense_operator_to_dense_by_chunks(self).map(Arc::new)
    }

    /// Materialize through the process-wide governor and couple the returned
    /// matrix to its reservation. Unlike the older Arc-returning helper, this
    /// cannot release its ledger charge while the dense allocation is live.
    fn try_to_dense_governed_with_policy(
        &self,
        policy: &MaterializationPolicy,
        context: &'static str,
    ) -> Result<Governed<Array2<f64>>, MatrixMaterializationError> {
        governed_dense_operator_to_dense_by_chunks(self, policy, context)
    }

    /// Shared dense materialization via the required row-chunk API.
    ///
    /// This deliberately does not fall back through `to_dense()`: operator-backed
    /// designs can be large-scale, and their chunked row path is the bounded
    /// memory materialization contract. Implementations that already own an
    /// `Arc<Array2<_>>` should override this to return it directly.
    fn to_dense_arc(&self) -> Arc<Array2<f64>> {
        Arc::new(
            dense_operator_to_dense_by_chunks(self)
                .expect("DenseDesignOperator::to_dense_arc: row-chunk materialization failed"),
        )
    }
}

/// A generic abstraction over a factorized symmetric positive-definite (or regularized) system.
pub trait FactorizedSystem: Send + Sync {
    /// Solve $H x = b$ for a single right-hand side.
    fn solve(&self, rhs: &Array1<f64>) -> Result<Array1<f64>, String>;

    /// Solve $H X = B$ for multiple right-hand sides.
    fn solvemulti(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, String>;

    /// Return the log-determinant of the factorized matrix.
    fn logdet(&self) -> f64;
}

pub trait LinearOperator {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn apply(&self, vector: &Array1<f64>) -> Array1<f64>;
    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64>;
    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String>;

    /// Observed-Hessian / non-canonical-link Gram: `XᵀWX` with sign-honest
    /// weights. Returns a dense `Array2<f64>` because the result is symmetric
    /// but not guaranteed PSD (so consumers cannot assume the `SymmetricMatrix`
    /// PSD contract). Default impl delegates to `diag_xtw_x` for legacy
    /// operators; overriding impls may take a sign-aware fast path.
    fn xt_diag_x_signed_op(
        &self,
        weights: FiniteSignedWeightsView<'_>,
    ) -> Result<Array2<f64>, String> {
        self.diag_xtw_x(&weights.view().to_owned())
    }

    /// PSD-precondition Gram: `XᵀWX` with `w ≥ 0` discharged at the
    /// `PsdWeightsView` constructor. Returns a typed `SymmetricMatrix` so
    /// downstream consumers can route through PSD-only solvers (Cholesky).
    /// Default impl wraps the signed path's `Array2` in `SymmetricMatrix::Dense`.
    fn xt_diag_x_psd_op(&self, weights: PsdWeightsView<'_>) -> Result<SymmetricMatrix, String> {
        FiniteSignedWeightsView::try_new(weights.view())
            .map_err(|reason| format!("LinearOperator::xt_diag_x_psd_op: {reason}"))?;
        let xtwx = self.diag_xtw_x(&weights.view().to_owned())?;
        Ok(SymmetricMatrix::Dense(xtwx))
    }

    fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        let xtwx = self.diag_xtw_x(weights)?;
        Ok(Array1::from_iter((0..self.ncols()).map(|j| xtwx[[j, j]])))
    }
    fn apply_weighted_normal(
        &self,
        weights: FiniteSignedWeightsView<'_>,
        vector: &Array1<f64>,
        penalty: Option<&Array2<f64>>,
        ridge: f64,
    ) -> Array1<f64> {
        weighted_normal_product(self, weights, vector, penalty, ridge)
    }
    /// Matrix-free PCG solve of the penalized weighted normal equations
    /// `(XᵀWX + S + ridge·I) β = rhs` within at most `max_products` products.
    ///
    /// CG stops at the residual's own rounding band, `‖r‖ ≤ γ_p·‖rhs‖` (a zero
    /// relative tolerance is raised to it), which bounds the backward error
    /// `‖r‖ / (‖A‖·‖β‖ + ‖rhs‖)` by `γ_p`, so a returned solution answers the same
    /// question as the exact factorization. `Ok(None)` when CG does not reach it
    /// within the products, or breaks down; the caller decides what takes over.
    fn solve_system_matrix_free_pcg_within(
        &self,
        weights: &Array1<f64>,
        rhs: &Array1<f64>,
        penalty: Option<&Array2<f64>>,
        baseridge: f64,
        max_products: usize,
    ) -> Result<Option<(Array1<f64>, PcgSolveInfo)>, String> {
        if rhs.len() != self.ncols() {
            return Err(format!(
                "matrix-free PCG solve rhs dimension mismatch: rhs length {} != ncols {}",
                rhs.len(),
                self.ncols()
            ));
        }
        if let Some(pen) = penalty
            && (pen.nrows() != self.ncols() || pen.ncols() != self.ncols())
        {
            return Err(format!(
                "matrix-free PCG solve penalty shape mismatch: got {}x{}, expected {}x{}",
                pen.nrows(),
                pen.ncols(),
                self.ncols(),
                self.ncols()
            ));
        }
        let p = self.ncols();
        let finite_weights = certify_signed_weights(
            "solve_system_matrix_free_pcg_within",
            weights,
            self.nrows(),
        )?;
        if !(baseridge.is_finite() && baseridge >= 0.0) {
            return Err(format!(
                "matrix-free PCG ridge must be finite and non-negative, got {baseridge:?}"
            ));
        }
        let normal_op = PenalizedWeightedNormalOperator {
            operator: self,
            weights,
            finite_weights,
            penalty,
            ridge: baseridge,
        };
        let preconditioner = normal_op.jacobi_preconditioner()?;
        let attempt_started = std::time::Instant::now();
        let Some((solution, info)) = crate::utils::solve_spd_pcg_with_info(
            |v| normal_op.apply(v),
            rhs,
            &preconditioner,
            0.0,
            max_products,
        ) else {
            return Ok(None);
        };
        if !solution.iter().all(|value| value.is_finite()) {
            return Err("matrix-free PCG produced a non-finite solution".to_string());
        }
        log::trace!(
            "[matrix-free PCG] solved: p={p} ridge={baseridge:.3e} iters={} rel_resid={:.3e} elapsed={:.3}s",
            info.iterations,
            info.relative_residual_norm,
            attempt_started.elapsed().as_secs_f64(),
        );
        Ok(Some((solution, info)))
    }
    fn solve_system_with_ridge_floor(
        &self,
        weights: &Array1<f64>,
        rhs: &Array1<f64>,
        penalty: Option<&Array2<f64>>,
        ridge_floor: f64,
    ) -> Result<Array1<f64>, String> {
        if rhs.len() != self.ncols() {
            return Err(format!(
                "solve_system_with_ridge_floor rhs dimension mismatch: rhs length {} != ncols {}",
                rhs.len(),
                self.ncols()
            ));
        }
        if !(ridge_floor.is_finite() && ridge_floor >= 0.0) {
            return Err(format!(
                "solve_system_with_ridge_floor ridge floor must be finite and non-negative, got {ridge_floor:?}"
            ));
        }
        let ridge = ridge_floor;
        // `XᵀWX + S + ridge·I` is a row pullback plus a dense `p × p` penalty. The
        // dense route assembles `XᵀWX` (`n·p²`) and factors it (`p³/3`); one CG product
        // streams the rows forward and back (`2·n·p`) and applies the penalty (`p²`).
        // CG may spend what the dense route costs, and if it has not reached its
        // roundoff floor by then the exact factorization takes over, so both routes
        // answer the same question. Past the memory governor's materialization cap
        // there is no dense route and CG is the only solve (#2900).
        let p = self.ncols();
        let rows = self.nrows() as u64;
        let cols = p as u64;
        let penalty_product = if penalty.is_some() {
            cols.saturating_mul(cols)
        } else {
            0
        };
        let work = crate::pcg::DenseRouteWork {
            build: rows.saturating_mul(cols.saturating_mul(cols)),
            apply: rows
                .saturating_mul(cols)
                .saturating_mul(2)
                .saturating_add(penalty_product),
        };
        match work.pcg_attempt(p) {
            crate::pcg::PcgAttempt::Only => {
                let max_products = MATRIX_FREE_PCG_MAX_ITER.max(4 * p);
                return match self
                    .solve_system_matrix_free_pcg_within(weights, rhs, penalty, ridge, max_products)?
                {
                    Some((solution, _)) => Ok(solution),
                    None => Err(format!(
                        "matrix-free PCG did not reach its roundoff floor for p={p} within \
                         {max_products} products, and the dense system exceeds the \
                         materialization cap"
                    )),
                };
            }
            crate::pcg::PcgAttempt::Budgeted { products } => {
                if products > 0
                    && let Some((solution, info)) = self
                        .solve_system_matrix_free_pcg_within(weights, rhs, penalty, ridge, products)?
                {
                    log::trace!(
                        "[normal-equations] route=pcg p={p} cg_iterations={} budget={products}",
                        info.iterations
                    );
                    return Ok(solution);
                }
                log::trace!("[normal-equations] route=dense p={p} budget={products}");
            }
        }
        let mut system = self.diag_xtw_x(weights)?;
        if let Some(pen) = penalty {
            if pen.nrows() != system.nrows() || pen.ncols() != system.ncols() {
                return Err(format!(
                    "solve_system_with_ridge_floor penalty shape mismatch: got {}x{}, expected {}x{}",
                    pen.nrows(),
                    pen.ncols(),
                    system.nrows(),
                    system.ncols()
                ));
            }
            system += pen;
        }
        if ridge > 0.0 {
            for diagonal in 0..system.nrows() {
                system[[diagonal, diagonal]] += ridge;
            }
        }
        let factor = crate::utils::StableSolver::new()
            .factorize(&system)
            .map_err(|error| {
                format!(
                    "solve_system_with_ridge_floor exact factorization failed at ridge {ridge:.3e}: {error:?}"
                )
            })?;
        let mut solution = rhs.clone();
        let mut solution_matrix = crate::faer_ndarray::array1_to_col_matmut(&mut solution);
        factor.solve_in_place(solution_matrix.as_mut());
        if solution.iter().all(|value| value.is_finite()) {
            Ok(solution)
        } else {
            Err("solve_system_with_ridge_floor produced a non-finite solution".to_string())
        }
    }
}

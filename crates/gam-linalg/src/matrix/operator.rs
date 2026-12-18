//! The traits a design implements.

use crate::faer_ndarray::{FaerArrayView, array2_to_matmut, fast_ab};
use super::gram::certify_signed_weights;
use super::materialize::{
    CHUNKED_DENSE_MATERIALIZATION_BYTES, dense_operator_to_dense_by_chunks,
    governed_dense_operator_to_dense_by_chunks, merge_operator_materialization_policies,
};
use super::sparse_factor::SparseFactor;
use super::weights::FiniteSignedWeightsView;
use faer::Accum;
use faer::linalg::matmul::matmul;
use gam_runtime::resource::{Governed, MaterializationPolicy, MatrixMaterializationError};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2};
use std::ops::Range;
use std::sync::Arc;

/// Rows an operator streams through at a time.
pub(super) const OPERATOR_ROW_CHUNK_SIZE: usize = 256;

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
    let (left, right) = (FaerArrayView::new(&lhs), FaerArrayView::new(&rhs));
    matmul(
        array2_to_matmut(&mut out),
        Accum::Replace,
        left.as_ref(),
        right.as_ref(),
        1.0,
        faer::Par::Seq,
    );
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

    fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        let xtwx = self.diag_xtw_x(weights)?;
        Ok(Array1::from_iter((0..self.ncols()).map(|j| xtwx[[j, j]])))
    }
}

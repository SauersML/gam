//! A design times a coefficient-side transform.

use crate::faer_ndarray::{
    fast_ab, fast_atv, fast_av, fast_xt_diag_x_with_parallelism, pool_parallelism,
};
use crate::pairwise_reduce::par_deterministic_try_block_fold_by_work;
use crate::products::stream_weighted_crossprod_into;
use super::dense_design::DenseDesignMatrix;
use super::gram::certify_signed_weights;
use super::operator::{
    DenseDesignOperator, LinearOperator, OPERATOR_ROW_CHUNK_SIZE, compensated_matmul_into,
    sequential_matmul_into,
};
use super::sparse_factor::SparseFactor;
use faer::{Accum, Par};
use gam_runtime::resource::{MaterializationPolicy, MatrixMaterializationError};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, s};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// Coefficient-side transform operator: represents X_eff = X_inner * T without
/// materializing the product. Preserves the sparsity/operator structure of the
/// inner design by applying T on the coefficient side:
///   apply(v) = X_inner * (T * v)
///   apply_transpose(v) = T^T * (X_inner^T * v)
///   diag_xtw_x(w) = T^T * (X_inner^T W X_inner) * T
pub struct CoefficientTransformOperator {
    inner: DenseDesignMatrix,
    transform: Arc<Array2<f64>>,
    n: usize,
    p_out: usize,
    /// One-time-materialized X · T dense block for an already-materialized
    /// inner design. An operator-backed inner has already been routed to a
    /// bounded-memory representation, so it must never populate this cache.
    materialized: OnceLock<Option<Arc<Array2<f64>>>>,
}

impl CoefficientTransformOperator {
    /// Maximum bytes for the one-shot X · T materialization of an
    /// already-materialized inner design.
    const MATERIALIZE_MAX_BYTES: usize = 1024 * 1024 * 1024;

    pub fn new(inner: DenseDesignMatrix, transform: Array2<f64>) -> Result<Self, String> {
        let p_inner = inner.ncols();
        if transform.nrows() != p_inner {
            return Err(format!(
                "CoefficientTransformOperator: inner has {} cols but transform has {} rows",
                p_inner,
                transform.nrows(),
            ));
        }
        let n = inner.nrows();
        let p_out = transform.ncols();
        Ok(Self {
            inner,
            transform: Arc::new(transform),
            n,
            p_out,
            materialized: OnceLock::new(),
        })
    }

    /// Get-or-build the materialized X · T dense block. Operator-backed
    /// inputs return `None` unconditionally: a coefficient transform preserves
    /// the inner design's lazy storage decision instead of bypassing it through
    /// an unrelated local byte ceiling.
    fn materialized_combined(&self) -> Option<&Array2<f64>> {
        if let Some(slot) = self.materialized.get() {
            return slot.as_ref().map(|a| a.as_ref());
        }
        if self.inner.is_operator_backed() {
            if self.materialized.set(None).is_err() {
                return self
                    .materialized
                    .get()
                    .and_then(|opt| opt.as_ref().map(|a| a.as_ref()));
            }
            return None;
        }
        let bytes = self
            .n
            .checked_mul(self.p_out)
            .and_then(|cells| cells.checked_mul(std::mem::size_of::<f64>()));
        let computed = match bytes {
            Some(b) if b <= Self::MATERIALIZE_MAX_BYTES => self
                .inner
                .as_dense_ref()
                .map(|x| Arc::new(fast_ab(x, &self.transform))),
            _ => None,
        };
        if self.materialized.set(computed).is_err() {
            return self
                .materialized
                .get()
                .and_then(|opt| opt.as_ref().map(|a| a.as_ref()));
        }
        self.materialized
            .get()
            .and_then(|opt| opt.as_ref().map(|a| a.as_ref()))
    }
}

/// `X·T` for an `X` that computes its rows and has nearly collinear columns, where `T` makes them
/// less so.
///
/// `Tᵀ(XᵀWX)T` has lost the digits that `T` is there to keep, so every product that squares the
/// design is formed from the rows of `X·T`.
struct StreamedCoordinates {
    rows: DenseDesignMatrix,
    transform: Array2<f64>,
}

impl DenseDesignMatrix {
    /// This design in the coordinates `γ` of its coefficients `T·γ`, squared only after the change.
    pub(super) fn in_coordinates(&self, transform: &Array2<f64>) -> Self {
        match self.as_dense_ref() {
            Some(values) => Self::from(fast_ab(values, transform)),
            None => Self::from(Arc::new(StreamedCoordinates {
                rows: self.clone(),
                transform: transform.clone(),
            })),
        }
    }
}

impl LinearOperator for StreamedCoordinates {
    fn nrows(&self) -> usize {
        self.rows.nrows()
    }

    fn ncols(&self) -> usize {
        self.transform.ncols()
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.rows.apply(&fast_av(&self.transform, vector))
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        fast_atv(&self.transform, &self.rows.apply_transpose(vector))
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        certify_signed_weights("StreamedCoordinates::diag_xtw_x", weights, self.nrows())?;
        let (n, p) = (self.nrows(), self.ncols());
        let gram = par_deterministic_try_block_fold_by_work(
            n.div_ceil(OPERATOR_ROW_CHUNK_SIZE),
            OPERATOR_ROW_CHUNK_SIZE,
            |chunks: Range<usize>| {
                let mut sum = Array2::<f64>::zeros((p, p));
                for chunk in chunks {
                    let start = chunk * OPERATOR_ROW_CHUNK_SIZE;
                    let rows = start..(start + OPERATOR_ROW_CHUNK_SIZE).min(n);
                    let values = self.try_row_chunk(rows.clone())?;
                    let weights = weights.slice(s![rows]);
                    stream_weighted_crossprod_into(&values, &weights, &mut sum, Accum::Add, Par::Seq);
                }
                Ok::<_, MatrixMaterializationError>(sum)
            },
            |left, right| Ok(left + right),
        );
        Ok(gram.map_err(|error| error.to_string())?.unwrap_or_else(|| Array2::zeros((p, p))))
    }
}

impl DenseDesignOperator for StreamedCoordinates {
    fn to_dense(&self) -> Array2<f64> {
        fast_ab(&self.rows.to_dense(), &self.transform)
    }

    fn materialization_policy(&self) -> Option<MaterializationPolicy> {
        self.rows.materialization_policy()
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        let values = self.rows.try_row_chunk(rows)?;
        sequential_matmul_into(values.view(), self.transform.view(), out)
    }
}

impl LinearOperator for CoefficientTransformOperator {
    fn nrows(&self) -> usize {
        self.n
    }
    fn ncols(&self) -> usize {
        self.p_out
    }
    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        if let Some(combined) = self.materialized_combined() {
            return fast_av(combined, vector);
        }
        let tv = fast_av(&self.transform, vector);
        self.inner.apply(&tv)
    }
    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        if let Some(combined) = self.materialized_combined() {
            return fast_atv(combined, vector);
        }
        let xtv = self.inner.apply_transpose(vector);
        fast_atv(&self.transform, &xtv)
    }
    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        certify_signed_weights("CoefficientTransformOperator::diag_xtw_x", weights, self.n)?;
        if let Some(combined) = self.materialized_combined() {
            return Ok(fast_xt_diag_x_with_parallelism(combined, weights, pool_parallelism()));
        }
        let inner_xtwx = self.inner.diag_xtw_x(weights)?;
        // T^T * (X^T W X) * T
        let tmp = fast_ab(&self.transform.t().to_owned(), &inner_xtwx);
        Ok(fast_ab(&tmp, &self.transform))
    }
}

impl DenseDesignOperator for CoefficientTransformOperator {
    fn sparse_factor(&self) -> Option<SparseFactor> {
        Some(self.inner.sparse_factor()?.then(&self.transform))
    }

    /// Expose the cached X·T materialization when populated. This is what lets
    /// `BlockDesignOperator::cross_block` recognize a Dense × Dense pair and
    /// route to `weighted_crossprod_dense` (BLAS-3 GEMM) instead of the
    /// scalar `weighted_cross_chunked` triple loop. Without this override the
    /// default trait impl returns `None`, the fast path is skipped, and a
    /// 4-block large-scale fit (pgs + sex + smooth_age + duchon) pays a 24 s
    /// cross-block cost per PIRLS curvature build.
    fn as_dense_ref(&self) -> Option<&Array2<f64>> {
        self.materialized_combined()
    }

    fn materialization_policy(&self) -> Option<MaterializationPolicy> {
        self.inner.materialization_policy()
    }

    fn to_dense(&self) -> Array2<f64> {
        if let Some(combined) = self.materialized_combined() {
            return combined.clone();
        }
        let x = self.inner.to_dense();
        fast_ab(&x, &self.transform)
    }
    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.nrows() != rows.end - rows.start || out.ncols() != self.p_out {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "CoefficientTransformOperator::row_chunk_into shape mismatch",
            });
        }
        if let Some(combined) = self.materialized_combined() {
            out.assign(&combined.slice(s![rows, ..]));
            return Ok(());
        }
        let chunk = self.inner.try_row_chunk(rows)?;
        out.assign(&fast_ab(&chunk, &self.transform));
        Ok(())
    }

    /// `(X·T)·rhs` as `X·(T·rhs)`, the association [`LinearOperator::apply`]
    /// uses: the transform is contracted into `rhs` first, so its rounding lands
    /// on the few transformed columns rather than on every materialized entry of
    /// `X·T`. Both products are compensated dot products, so each entry carries
    /// about one rounding: a sequential GEMM chain over `X`'s and `Q`'s columns
    /// measured a 2.5-9% higher RMS error than `apply`'s gemv reductions on the
    /// gauged J·F fixtures (gnomon#2337). A materialized `X·T` is read directly,
    /// as the default would.
    ///
    /// The compensated products are deliberate; do not trade them back for a
    /// faster plain GEMM. The accuracy bar ruled for this path (gnomon#2337) is a
    /// gauged J·F RMS error no worse than the former per-column build's plus
    /// u/√N, and meeting it costs 2.7× the former build's task-clock (4.5× its
    /// instructions) here, on the path taken only when the design memo is
    /// refused.
    fn row_chunk_matmul_into(
        &self,
        rows: Range<usize>,
        rhs: ArrayView2<'_, f64>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if rhs.nrows() != self.p_out {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "CoefficientTransformOperator::row_chunk_matmul_into shape mismatch",
            });
        }
        if let Some(combined) = self.materialized_combined() {
            return sequential_matmul_into(combined.slice(s![rows, ..]), rhs, out);
        }
        let mut transformed = Array2::<f64>::zeros((self.transform.nrows(), rhs.ncols()));
        compensated_matmul_into(self.transform.view(), rhs, transformed.view_mut())?;
        let inner_rows = self.inner.try_row_chunk(rows)?;
        compensated_matmul_into(inner_rows.view(), transformed.view(), out)
    }
}

//! Dense designs: a materialized matrix or a lazy operator with a governed memo.

use crate::faer_ndarray::{
    fast_ab, fast_atv, fast_av, fast_xt_diag_x_with_parallelism, pool_parallelism,
};
use super::gram::{certify_signed_weights, dense_diag_gram};
use super::materialize::{charged_dense, required};
use super::operator::{
    DenseDesignOperator, LinearOperator, OPERATOR_ROW_CHUNK_SIZE, quadratic_form_diag_by_rows,
    sequential_matmul_into,
};
use super::sparse_design::SparseDesignMatrix;
use super::sparse_factor::{SparseFactor, SparseFactorDesign};
use gam_runtime::resource::{Governed, MatrixMaterializationError};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, s};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// An operator and the one dense copy that every clone of it shares.
///
/// The copy is written out at the first request, under a charge on the process-wide ledger that
/// lives as long as the copy does.
#[derive(Clone)]
pub struct LazyDense {
    pub(super) op: Arc<dyn DenseDesignOperator>,
    dense_memo: Arc<OnceLock<Governed<Arc<Array2<f64>>>>>,
}

impl LazyDense {
    fn new(op: Arc<dyn DenseDesignOperator>) -> Self {
        Self {
            op,
            dense_memo: Arc::new(OnceLock::new()),
        }
    }

    fn operator_arc_identity(&self) -> usize {
        Arc::as_ptr(&self.op) as *const () as usize
    }

    /// The shared dense copy. A refusal says that it does not fit beside what the process holds
    /// right now: the caller then works on chunks of rows or with products.
    fn try_dense(&self, context: &str) -> Result<Arc<Array2<f64>>, String> {
        if let Some(memo) = self.dense_memo.get() {
            return Ok(Arc::clone(memo.as_ref()));
        }
        let (charge, dense) = charged_dense(self.op.as_ref(), context)?;
        // The copy and the charge of the slower of two racing callers drop here.
        let memo = self.dense_memo.get_or_init(|| charge.bind(Arc::new(dense)));
        Ok(Arc::clone(memo.as_ref()))
    }
}

impl std::ops::Deref for LazyDense {
    type Target = Arc<dyn DenseDesignOperator>;

    fn deref(&self) -> &Self::Target {
        &self.op
    }
}

/// A dense matrix, with the row-sparse factorization it was multiplied out from
/// when it has one. Every dense consumer reads the matrix; only
/// [`DesignMatrix::with_sparse_factor`](super::DesignMatrix::with_sparse_factor)
/// looks at the factorization.
#[derive(Clone)]
pub struct MaterializedDense {
    values: Arc<Array2<f64>>,
    pub(super) factor: Option<Arc<SparseFactor>>,
}

impl std::ops::Deref for MaterializedDense {
    type Target = Arc<Array2<f64>>;

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

#[derive(Clone)]
pub enum DenseDesignMatrix {
    Materialized(MaterializedDense),
    Lazy(LazyDense),
}

impl std::fmt::Debug for DenseDesignMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Materialized(matrix) => {
                write!(
                    f,
                    "DenseDesignMatrix::Materialized({}x{})",
                    matrix.nrows(),
                    matrix.ncols()
                )
            }
            Self::Lazy(op) => write!(f, "DenseDesignMatrix::Lazy({}x{})", op.nrows(), op.ncols()),
        }
    }
}

impl From<Arc<Array2<f64>>> for DenseDesignMatrix {
    fn from(value: Arc<Array2<f64>>) -> Self {
        Self::Materialized(MaterializedDense {
            values: value,
            factor: None,
        })
    }
}

impl From<Array2<f64>> for DenseDesignMatrix {
    fn from(value: Array2<f64>) -> Self {
        Self::from(Arc::new(value))
    }
}

impl<T> From<Arc<T>> for DenseDesignMatrix
where
    T: DenseDesignOperator + 'static,
{
    fn from(value: Arc<T>) -> Self {
        Self::Lazy(LazyDense::new(value))
    }
}

impl DenseDesignMatrix {
    /// The dense `product = sparse · transform`, remembering its factors.
    pub fn from_sparse_product(
        product: Array2<f64>,
        sparse: &SparseDesignMatrix,
        transform: &Array2<f64>,
    ) -> Self {
        assert_eq!(product.dim(), (sparse.nrows(), transform.ncols()));
        assert_eq!(sparse.ncols(), transform.nrows());
        Self::Materialized(MaterializedDense {
            values: Arc::new(product),
            factor: Some(Arc::new(SparseFactor::sparse(sparse).then(transform))),
        })
    }

    /// `X − C·R`, a matrix again, where `X` is held as a matrix; `None` where it is not.
    ///
    /// As a product with `[I; −R]` it would multiply all its columns at every read of a row. A
    /// sparse factor of `X` becomes one of the difference.
    pub fn minus_product(
        &self,
        columns: ArrayView2<'_, f64>,
        coefficients: ArrayView2<'_, f64>,
    ) -> Option<Self> {
        let mut values = self.as_dense_ref()?.clone();
        let (n, p) = values.dim();
        let q = columns.ncols();
        assert_eq!((columns.nrows(), coefficients.dim()), (n, (q, p)));
        for start in (0..n).step_by(OPERATOR_ROW_CHUNK_SIZE) {
            let rows = start..(start + OPERATOR_ROW_CHUNK_SIZE).min(n);
            let product = fast_ab(&columns.slice(s![rows.clone(), ..]), &coefficients);
            let mut block = values.slice_mut(s![rows, ..]);
            block -= &product;
        }
        let factor = self.sparse_factor().filter(SparseFactor::has_sparse_rows).map(|factor| {
            let mut transform = Array2::<f64>::zeros((p + q, p));
            transform.slice_mut(s![..p, ..]).diag_mut().fill(1.0);
            transform.slice_mut(s![p.., ..]).assign(&coefficients.mapv(|value| -value));
            let columns = SparseFactor::dense(Arc::new(columns.to_owned()));
            Arc::new(SparseFactor::beside(vec![factor, columns]).then(&transform))
        });
        Some(Self::Materialized(MaterializedDense { values: Arc::new(values), factor }))
    }

    /// Stable identity for cache keying.
    ///
    /// Returns the address of the inner shared `Arc`, which `Clone` shares by
    /// reference. Two `DenseDesignMatrix` values produced by cloning the same
    /// origin (e.g. the drift operators of all outer coordinates, built from one
    /// converged design) report the same identity, so a `X·F`
    /// projection memoized under this id is reused across them within a single
    /// outer REML evaluation instead of being re-streamed once per coordinate.
    pub fn cache_identity(&self) -> usize {
        match self {
            Self::Materialized(matrix) => Arc::as_ptr(matrix) as *const () as usize,
            Self::Lazy(lazy) => lazy.operator_arc_identity(),
        }
    }

    pub fn nrows(&self) -> usize {
        match self {
            Self::Materialized(matrix) => matrix.nrows(),
            Self::Lazy(op) => op.nrows(),
        }
    }

    pub fn ncols(&self) -> usize {
        match self {
            Self::Materialized(matrix) => matrix.ncols(),
            Self::Lazy(op) => op.ncols(),
        }
    }

    pub fn as_dense_ref(&self) -> Option<&Array2<f64>> {
        match self {
            Self::Materialized(matrix) => Some(matrix.as_ref()),
            Self::Lazy(lazy) => lazy
                .dense_memo
                .get()
                .map(|governed| governed.as_ref().as_ref())
                .or_else(|| lazy.op.as_dense_ref()),
        }
    }

    pub(super) fn has_full_rows(&self) -> bool {
        match self {
            Self::Materialized(_) => true,
            Self::Lazy(lazy) => self.as_dense_ref().is_some() || lazy.op.has_full_rows(),
        }
    }

    pub const fn is_materialized_dense(&self) -> bool {
        matches!(self, Self::Materialized(_))
    }

    pub(crate) const fn is_operator_backed(&self) -> bool {
        matches!(self, Self::Lazy(_))
    }

    pub fn to_dense(&self) -> Array2<f64> {
        match self {
            Self::Materialized(matrix) => matrix.as_ref().clone(),
            Self::Lazy(lazy) => match lazy.dense_memo.get() {
                Some(memo) => memo.as_ref().as_ref().clone(),
                None => required(charged_dense(lazy.op.as_ref(), "DenseDesignMatrix::to_dense")).1,
            },
        }
    }

    pub fn to_dense_arc(&self) -> Arc<Array2<f64>> {
        required(self.try_to_dense_arc("DenseDesignMatrix::to_dense_arc"))
    }

    /// The dense copy, where its own size allows one. The size of the problem has no say: a
    /// design of 100,000 rows and four columns takes three megabytes.
    pub fn try_to_dense_arc(&self, context: &str) -> Result<Arc<Array2<f64>>, String> {
        match self {
            Self::Materialized(matrix) => Ok(Arc::clone(matrix)),
            Self::Lazy(lazy) => lazy.try_dense(context),
        }
    }

    pub fn try_row_chunk(
        &self,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, MatrixMaterializationError> {
        match self {
            Self::Materialized(matrix) => Ok(matrix.slice(s![rows, ..]).to_owned()),
            Self::Lazy(op) => op.try_row_chunk(rows),
        }
    }

    pub fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        match self {
            Self::Materialized(matrix) => {
                let mut out = out;
                out.assign(&matrix.slice(s![rows, ..]));
                Ok(())
            }
            Self::Lazy(op) => op.row_chunk_into(rows, out),
        }
    }
}

impl LinearOperator for DenseDesignMatrix {
    fn nrows(&self) -> usize {
        DenseDesignMatrix::nrows(self)
    }

    fn ncols(&self) -> usize {
        DenseDesignMatrix::ncols(self)
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Materialized(matrix) => fast_av(matrix, vector),
            Self::Lazy(op) => op.apply(vector),
        }
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Materialized(matrix) => fast_atv(matrix, vector),
            Self::Lazy(op) => op.apply_transpose(vector),
        }
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        certify_signed_weights("DenseDesignMatrix::diag_xtw_x", weights, self.nrows())?;
        match self {
            Self::Materialized(matrix) => {
                Ok(fast_xt_diag_x_with_parallelism(matrix, weights, pool_parallelism()))
            }
            Self::Lazy(op) => op.diag_xtw_x(weights),
        }
    }

    fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        // Exact diagonal of Xᵀdiag(w)X.  It may be signed for observed
        // curvature; solve-level stabilization owns positive-definiteness.
        certify_signed_weights("DenseDesignMatrix::diag_gram", weights, self.nrows())?;
        match self {
            Self::Materialized(matrix) => Ok(dense_diag_gram(matrix, weights.view())),
            Self::Lazy(op) => op.diag_gram(weights),
        }
    }
}

impl DenseDesignOperator for DenseDesignMatrix {
    fn has_full_rows(&self) -> bool {
        DenseDesignMatrix::has_full_rows(self)
    }

    fn sparse_factor(&self) -> Option<SparseFactor> {
        match self {
            Self::Materialized(matrix) => Some(match &matrix.factor {
                Some(factor) => factor.as_ref().clone(),
                None => SparseFactor::dense(Arc::clone(matrix)),
            }),
            Self::Lazy(lazy) => lazy.op.sparse_factor(),
        }
    }

    fn sparse_rows(&self) -> Option<SparseFactorDesign> {
        match self {
            Self::Materialized(_) => None,
            Self::Lazy(lazy) => lazy.op.sparse_rows(),
        }
    }

    fn quadratic_form_diag(&self, middle: &Array2<f64>) -> Result<Array1<f64>, String> {
        match self {
            Self::Materialized(_) => quadratic_form_diag_by_rows(self, middle),
            Self::Lazy(op) => op.quadratic_form_diag(middle),
        }
    }

    fn as_dense_ref(&self) -> Option<&Array2<f64>> {
        DenseDesignMatrix::as_dense_ref(self)
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.nrows() != rows.end - rows.start || out.ncols() != self.ncols() {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "DenseDesignMatrix::row_chunk_into shape mismatch",
            });
        }
        match self {
            Self::Materialized(matrix) => {
                out.assign(&matrix.slice(s![rows, ..]));
                Ok(())
            }
            Self::Lazy(op) => op.row_chunk_into(rows, out),
        }
    }

    fn row_chunk_matmul_into(
        &self,
        rows: Range<usize>,
        rhs: ArrayView2<'_, f64>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        // A materialized matrix, or an operator's governed dense memo, is read
        // directly: the same rows the dense GEMM paths read.
        if let Some(dense) = self.as_dense_ref() {
            return sequential_matmul_into(dense.slice(s![rows, ..]), rhs, out);
        }
        match self {
            Self::Lazy(op) => op.row_chunk_matmul_into(rows, rhs, out),
            // `as_dense_ref` already borrowed every materialized matrix above.
            Self::Materialized(matrix) => {
                sequential_matmul_into(matrix.slice(s![rows, ..]), rhs, out)
            }
        }
    }

    fn to_dense(&self) -> Array2<f64> {
        DenseDesignMatrix::to_dense(self)
    }
}

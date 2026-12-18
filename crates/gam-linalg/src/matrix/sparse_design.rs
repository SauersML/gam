//! Sparse column design with its cached row view.

use super::fingerprint::Fnv1a;
use super::gram::{sparse_column, sparse_row, sparse_xt_diag_y, subtract_sparse_product};
use super::materialize::{charge_dense, required};
use super::sparse_hessian::GramPattern;
use faer::sparse::{SparseColMat, SparseRowMat, SymbolicSparseColMat};
use gam_runtime::resource::{Governed, MatrixMaterializationError};
use ndarray::{Array1, Array2, ArrayViewMut2};
use std::ops::{Deref, Range};
use std::sync::{Arc, OnceLock};

#[derive(Clone)]
pub struct SparseDesignMatrix {
    /// Shared by every clone, like the caches below: a fit keeps its design in
    /// each inner solution it remembers.
    matrix: Arc<SparseColMat<usize, f64>>,
    dense_cache: Arc<OnceLock<Governed<Arc<Array2<f64>>>>>,
    csr_cache: Arc<OnceLock<SparseRowMat<usize, f64>>>,
    /// Built once and shared by every clone: the pattern depends on the design
    /// alone, and a fit forms the product again at every Newton step.
    gram_pattern: Arc<OnceLock<GramPattern>>,
}

impl SparseDesignMatrix {
    pub fn new(matrix: SparseColMat<usize, f64>) -> Self {
        Self {
            matrix: Arc::new(matrix),
            dense_cache: Arc::new(OnceLock::new()),
            csr_cache: Arc::new(OnceLock::new()),
            gram_pattern: Arc::new(OnceLock::new()),
        }
    }

    /// The same design with each `(column, _, divisor)` of `columns` divided.
    pub fn with_columns_divided(&self, columns: &[(usize, f64, f64)]) -> Self {
        let mut matrix = (*self.matrix).clone();
        let (symbolic, values) = matrix.parts_mut();
        for &(column, _, divisor) in columns {
            for value in &mut values[symbolic.col_range(column)] {
                *value /= divisor;
            }
        }
        Self::new(matrix)
    }

    /// The rows `rows` of this design, in increasing order.
    pub fn select_rows(&self, rows: &[usize]) -> Result<Self, String> {
        let mut place = vec![None; self.nrows()];
        for (new, &row) in rows.iter().enumerate() {
            *place
                .get_mut(row)
                .ok_or_else(|| format!("no row {row} in a design with {} rows", self.nrows()))? = Some(new);
        }
        let (symbolic, values) = self.matrix.parts();
        let (mut starts, mut kept_rows, mut kept) = (vec![0], Vec::new(), Vec::new());
        for column in 0..self.ncols() {
            for entry in symbolic.col_range(column) {
                if let Some(row) = place[symbolic.row_idx()[entry]] {
                    kept_rows.push(row);
                    kept.push(values[entry]);
                }
            }
            starts.push(kept.len());
        }
        let symbolic =
            SymbolicSparseColMat::new_unsorted_checked(rows.len(), self.ncols(), starts, None, kept_rows);
        Ok(Self::new(SparseColMat::new(symbolic, kept)))
    }

    /// `Xᵀ·diag(weights)·B`.
    pub fn xt_diag_y(&self, weights: &Array1<f64>, b: &Array2<f64>) -> Result<Array2<f64>, String> {
        if (weights.len(), b.nrows()) != (self.nrows(), self.nrows()) {
            return Err(format!(
                "sparse design has {} rows but {} weights and {} rows beside it",
                self.nrows(),
                weights.len(),
                b.nrows()
            ));
        }
        Ok(sparse_xt_diag_y(self.by_rows(), weights.view(), b.view()))
    }

    /// `target −= X·B`.
    pub fn subtract_product(&self, b: &Array2<f64>, target: &mut Array2<f64>) -> Result<(), String> {
        if (self.ncols(), target.dim()) != (b.nrows(), (self.nrows(), b.ncols())) {
            return Err(format!(
                "a product of {}x{} and {:?} has not the shape {:?}",
                self.nrows(),
                self.ncols(),
                b.dim(),
                target.dim()
            ));
        }
        subtract_sparse_product(target, self.by_rows(), b.view());
        Ok(())
    }

    /// This design by rows, converted once for every clone. Row-parallel kernels
    /// borrow it: cloning a shared pointer per row would write one counter from
    /// every thread.
    pub(super) fn by_rows(&self) -> &SparseRowMat<usize, f64> {
        self.csr_cache.get_or_init(|| {
            let by_rows = self.matrix.as_ref().as_ref().to_row_major();
            by_rows.expect("a stored sparse design has a row order that fits in memory")
        })
    }

    /// The ascending columns and the values stored in one row.
    pub fn stored_row(&self, row: usize) -> (&[usize], &[f64]) {
        sparse_row(self.by_rows(), row)
    }

    fn gram_pattern(&self) -> &GramPattern {
        self.gram_pattern.get_or_init(|| GramPattern::new(&self.matrix, self.by_rows()))
    }

    /// `Xᵀ·diag(weights)·X` as the upper triangle in CSC, on the pattern of
    /// [`Self::gram_symbolic`]. The weights may have either sign.
    pub fn xt_diag_x_upper(
        &self,
        weights: &Array1<f64>,
    ) -> Result<SparseColMat<usize, f64>, String> {
        if weights.len() != self.nrows() {
            return Err(format!(
                "sparse design has {} rows but {} weights",
                self.nrows(),
                weights.len()
            ));
        }
        Ok(self.gram_pattern().weighted_gram(self.by_rows(), weights))
    }

    /// The upper-triangle entries of `XᵀWX` that some row of the design reaches.
    pub fn gram_symbolic(&self) -> &SymbolicSparseColMat<usize> {
        self.gram_pattern().symbolic()
    }

    fn written_out(&self) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((self.nrows(), self.ncols()));
        for col in 0..self.ncols() {
            let (rows, values) = sparse_column(&self.matrix, col);
            for (&row, &value) in rows.iter().zip(values) {
                out[[row, col]] += value;
            }
        }
        out
    }

    /// The dense copy that every clone shares, written out at the first request under a charge on
    /// the process-wide ledger that lives as long as the copy does. A fit asks for it again at
    /// every Newton step (gh#2449). A refusal says that it does not fit beside what the process
    /// holds right now: the caller then stays with the stored entries.
    pub fn try_to_dense_arc(&self, context: &str) -> Result<Arc<Array2<f64>>, String> {
        if let Some(memo) = self.dense_cache.get() {
            return Ok(Arc::clone(memo.as_ref()));
        }
        let charge = charge_dense(self.nrows(), self.ncols(), context)?;
        let memo = self.dense_cache.get_or_init(|| charge.bind(Arc::new(self.written_out())));
        Ok(Arc::clone(memo.as_ref()))
    }

    pub fn to_dense_arc(&self) -> Arc<Array2<f64>> {
        required(self.try_to_dense_arc("SparseDesignMatrix::to_dense_arc"))
    }

    pub(super) fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.nrows() != rows.end - rows.start || out.ncols() != self.ncols() {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "SparseDesignMatrix::row_chunk_into shape mismatch",
            });
        }
        out.fill(0.0);
        for (row, mut out) in rows.zip(out.rows_mut()) {
            let (columns, values) = self.stored_row(row);
            for (&column, &value) in columns.iter().zip(values) {
                out[column] = value;
            }
        }
        Ok(())
    }
}

impl Deref for SparseDesignMatrix {
    type Target = SparseColMat<usize, f64>;
    fn deref(&self) -> &Self::Target {
        &self.matrix
    }
}

impl AsRef<SparseColMat<usize, f64>> for SparseDesignMatrix {
    fn as_ref(&self) -> &SparseColMat<usize, f64> {
        &self.matrix
    }
}

impl SparseDesignMatrix {
    /// A 64-bit fingerprint of this sparse design's VALUES: shape, column
    /// pointers, row indices and every stored value's bit pattern. The sparse
    /// analogue of `array2_bits_fingerprint`, for the same reason: a cache
    /// token that was this struct's address named an allocation, not a matrix
    /// (gam#2515).
    pub fn value_fingerprint(&self) -> u64 {
        let (symbolic, values) = self.matrix.parts();
        let mut hash = Fnv1a::new();
        hash.absorb(self.matrix.nrows() as u64);
        hash.absorb(self.matrix.ncols() as u64);
        for &offset in symbolic.col_ptr() {
            hash.absorb(offset as u64);
        }
        for &row in symbolic.row_idx() {
            hash.absorb(row as u64);
        }
        for value in values {
            hash.absorb(value.to_bits());
        }
        hash.finish()
    }
}

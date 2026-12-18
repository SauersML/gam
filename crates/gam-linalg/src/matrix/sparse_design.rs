//! Sparse column design with its cached row view.

use super::MatrixError;
use super::fingerprint::Fnv1a;
use super::gram::{sparse_xt_diag_y, subtract_sparse_product};
use super::sparse_hessian::GramPattern;
use faer::sparse::{SparseColMat, SparseRowMat, SymbolicSparseColMat};
use gam_runtime::resource::{
    Governed, MatrixMaterializationError, MemoryGovernor, MemoryReservation,
};
use ndarray::{Array1, Array2, ArrayViewMut2};
use std::ops::{Deref, Range};
use std::sync::{Arc, OnceLock};

#[derive(Clone)]
pub struct SparseDesignMatrix {
    /// Shared by every clone, like the caches below: a fit keeps its design in
    /// each inner solution it remembers.
    matrix: Arc<SparseColMat<usize, f64>>,
    /// Memoized dense copy plus the process-wide ledger reservation that keeps
    /// its bytes accounted for as long as the cache entry is alive.
    dense_cache: Arc<OnceLock<(Arc<Array2<f64>>, MemoryReservation)>>,
    csr_cache: Arc<OnceLock<Arc<SparseRowMat<usize, f64>>>>,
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
        Ok(sparse_xt_diag_y(self.by_rows()?, weights.view(), b.view()))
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
        subtract_sparse_product(target, self.by_rows()?, b.view());
        Ok(())
    }

    fn by_rows(&self) -> Result<&SparseRowMat<usize, f64>, String> {
        self.csr_ref().ok_or_else(|| "sparse design could not be converted to row storage".to_string())
    }

    fn gram_parts(&self) -> Result<(&GramPattern, &SparseRowMat<usize, f64>), String> {
        let rows = self.by_rows()?;
        let pattern = self
            .gram_pattern
            .get_or_init(|| GramPattern::new(&self.matrix, rows));
        Ok((pattern, rows))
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
        let (pattern, rows) = self.gram_parts()?;
        Ok(pattern.weighted_gram(rows, weights))
    }

    /// The upper-triangle entries of `XᵀWX` that some row of the design reaches.
    pub fn gram_symbolic(&self) -> Result<&SymbolicSparseColMat<usize>, String> {
        Ok(self.gram_parts()?.0.symbolic())
    }

    fn dense_nbytes(&self) -> Result<usize, String> {
        self.matrix
            .nrows()
            .checked_mul(self.matrix.ncols())
            .and_then(|cells| cells.checked_mul(std::mem::size_of::<f64>()))
            .ok_or_else(|| {
                format!(
                    "dense size overflow for sparse design {}x{}",
                    self.matrix.nrows(),
                    self.matrix.ncols()
                )
            })
    }

    fn materialize_dense_arc(&self) -> Arc<Array2<f64>> {
        let mut out = Array2::<f64>::zeros((self.matrix.nrows(), self.matrix.ncols()));
        let (symbolic, values) = self.matrix.parts();
        let col_ptr = symbolic.col_ptr();
        let row_idx = symbolic.row_idx();
        for col in 0..self.matrix.ncols() {
            let start = col_ptr[col];
            let end = col_ptr[col + 1];
            for idx in start..end {
                out[[row_idx[idx], col]] += values[idx];
            }
        }
        Arc::new(out)
    }

    pub fn try_to_dense_arc(&self, context: &str) -> Result<Arc<Array2<f64>>, String> {
        if let Some((cached, _)) = self.dense_cache.get() {
            return Ok(cached.clone());
        }
        let dense_bytes = self.dense_nbytes()?;
        let governor = MemoryGovernor::global();
        if dense_bytes > governor.single_materialization_cap_bytes() {
            let gib = dense_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            return Err(MatrixError::DensificationRefused {
                reason: format!(
                    "{context}: refusing to densify sparse design {}x{} (~{gib:.2} GiB, over the process memory budget); use sparse or matrix-free code",
                    self.matrix.nrows(),
                    self.matrix.ncols(),
                ),
            }
            .into());
        }
        // Memoization is governed: the cache entry holds its ledger charge for
        // the design's lifetime. Every dense materialization must be accounted
        // on the joint ledger for the buffer's lifetime — an unreserved
        // fallthrough here would let simultaneous sparse densifications that
        // each individually pass the cap jointly exceed the process budget
        // (the SPEC 10 failure mode). A refusal is typed evidence to route to
        // a sparse/matrix-free strategy, not permission to allocate anyway.
        let reservation = governor.try_reserve(dense_bytes, context).map_err(|err| {
            String::from(MatrixError::DensificationRefused {
                reason: format!(
                    "{context}: refusing to densify sparse design {}x{}: {err}",
                    self.matrix.nrows(),
                    self.matrix.ncols(),
                ),
            })
        })?;
        Ok(self
            .dense_cache
            .get_or_init(|| (self.materialize_dense_arc(), reservation))
            .0
            .clone())
    }

    /// An owner for a dense copy the cache already holds the ledger charge
    /// for. Both arms of [`Self::try_to_dense_governed`] end here, so nothing
    /// downstream can tell from its `Governed` whether it materialized the
    /// copy or found one.
    fn cached_dense_owner(context: &str) -> MemoryReservation {
        MemoryGovernor::global()
            .try_reserve(0, context)
            .expect("zero-byte reservation cannot exceed any budget")
    }

    /// Densify under the process-wide byte governor, coupling the returned
    /// dense copy to its RAII reservation. A refusal is typed evidence that
    /// the dense footprint does not fit the joint ledger right now — callers
    /// route to a streaming / sparse strategy instead of allocating.
    ///
    /// An admitted copy is memoized on `dense_cache` and the ledger charge
    /// lives exactly as long as that memo — the contract the operator-backed
    /// sibling already states on `LazyDense`. `matrix` is immutable after
    /// construction, so a memoized image can never go stale, and every clone
    /// of the design shares one dense copy. Materializing a fresh copy per
    /// call instead made the two dense-regime `XᵀWX` routes pay an O(n·p)
    /// allocate-and-scatter over an unchanging design on every IRLS/Newton
    /// reassembly, which is an n-proportional term in work the outer loop is
    /// contracted to keep n-free (gh#2449).
    pub fn try_to_dense_governed(
        &self,
        context: &str,
    ) -> Result<Governed<Arc<Array2<f64>>>, String> {
        let governor = MemoryGovernor::global();
        let (nrows, ncols) = (self.matrix.nrows(), self.matrix.ncols());
        if let Some((cached, _)) = self.dense_cache.get() {
            return Ok(Self::cached_dense_owner(context).bind(cached.clone()));
        }
        let dense_bytes = self.dense_nbytes()?;
        let reservation = match governor.try_reserve(dense_bytes, context) {
            Ok(reservation) => reservation,
            Err(err) => {
                return Err(String::from(MatrixError::DensificationRefused {
                    reason: format!(
                        "{context}: refusing to densify sparse design {nrows}x{ncols}: {err}"
                    ),
                }));
            }
        };
        // The admitted bytes are handed to the memo, which holds them for the
        // design's lifetime; a racing initializer's copy wins and this
        // reservation drops with the losing closure. Either way the owner
        // returned below charges nothing further, exactly as on a hit.
        let cached = self
            .dense_cache
            .get_or_init(|| (self.materialize_dense_arc(), reservation))
            .0
            .clone();
        Ok(Self::cached_dense_owner(context).bind(cached))
    }

    pub fn to_dense_arc(&self) -> Arc<Array2<f64>> {
        self.try_to_dense_arc("SparseDesignMatrix::to_dense_arc")
            .unwrap_or_else(|msg| {
                let bt = std::backtrace::Backtrace::force_capture();
                // SAFETY: infallible-style accessor used at sites where the
                // caller has already established that densifying this sparse
                // matrix is permitted (size below the densification guard); a
                // failure here means the caller broke that contract, which
                // warrants an immediate abort with backtrace for diagnosis.
                // SAFETY: infallible accessor; densification refusal here is a caller contract violation.
                std::panic::panic_any(format!("{msg}\nbacktrace:\n{bt}"))
            })
    }

    pub(crate) fn to_csr_arc(&self) -> Option<Arc<SparseRowMat<usize, f64>>> {
        if let Some(cached) = self.csr_cache.get() {
            return Some(cached.clone());
        }
        let columns: &SparseColMat<usize, f64> = &self.matrix;
        let csr = columns.as_ref().to_row_major().ok()?;
        let arc = Arc::new(csr);
        if self.csr_cache.set(arc.clone()).is_err() {
            // Another thread installed its CSR first. The cache is write-once, so
            // the winner is authoritative; hand back that one rather than a private
            // copy, so every caller observes the same cached matrix.
            return self.csr_cache.get().cloned();
        }
        Some(arc)
    }

    /// The cached CSR view, borrowed. Per-row callers read through this instead of
    /// [`Self::to_csr_arc`]: cloning the shared `Arc` writes its reference count, and
    /// under a row-parallel kernel every worker then contends on that one counter for
    /// every row. The cache is write-once, so the borrow is the same matrix.
    pub(crate) fn csr_ref(&self) -> Option<&SparseRowMat<usize, f64>> {
        if self.csr_cache.get().is_none() {
            self.to_csr_arc()?;
        }
        self.csr_cache.get().map(|arc| arc.as_ref())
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
        let csr = self
            .to_csr_arc()
            .ok_or(MatrixMaterializationError::MissingRowChunk {
                context: "SparseDesignMatrix::row_chunk_into: failed to obtain CSR view",
            })?;
        let symbolic = csr.symbolic();
        let row_ptr = symbolic.row_ptr();
        let col_idx = symbolic.col_idx();
        let values = csr.val();
        for (local_row, row) in rows.enumerate() {
            for ptr in row_ptr[row]..row_ptr[row + 1] {
                out[[local_row, col_idx[ptr]]] = values[ptr];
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

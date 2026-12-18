//! [`DesignMatrix`](super::DesignMatrix), the dense-or-sparse design a fit is given.

use crate::faer_ndarray::fast_atv;
use super::block_design::{BlockDesignOperator, DesignBlock};
use super::dense_design::DenseDesignMatrix;
use super::gram::{
    certify_signed_weights, dense_diag_gram, filled_sparse_gram, sparse_column, sparse_diag_gram,
    sparse_matvec, sparse_row, sparse_transpose_matvec, sparse_xt_diag_x,
};
use super::materialize::{
    dense_materialization_chunk_rows, governed_dense_operator_to_dense_by_chunks,
    panic_or_error_if_large_scale_mode_and_to_dense_called_with_policy,
};
use super::operator::{
    DenseDesignOperator, LinearOperator, certified_quadratic_form_diag, sequential_matmul_into,
};
use super::sparse_design::SparseDesignMatrix;
use super::sparse_factor::SparseFactor;
use super::weights::FiniteSignedWeightsView;
use faer::sparse::{SparseColMat, Triplet};
use gam_runtime::resource::{
    Governed, MaterializationPolicy, MatrixMaterializationError, MemoryGovernor, ResourcePolicy,
};
use ndarray::{
    Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, Axis, CowArray, Ix1, s,
};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

/// Unified design matrix representation for dense and sparse workflows.
///
/// Dense matrices are wrapped in Arc for O(1) cloning — at large scale
/// design matrices are 100-500MB and get cloned repeatedly during GAMLSS
/// family construction, warm-start caching, and prediction.
///
/// The `Dense` variant wraps both materialized dense matrices and lazy
/// dense-backed operators (`DenseDesignMatrix::Lazy`) that implement
/// `DenseDesignOperator` without reopening a third top-level storage state.
#[derive(Clone)]
pub enum DesignMatrix {
    Dense(DenseDesignMatrix),
    Sparse(SparseDesignMatrix),
}

impl std::fmt::Debug for DesignMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dense(m) => write!(f, "DesignMatrix::Dense({}x{})", m.nrows(), m.ncols()),
            Self::Sparse(s) => write!(f, "DesignMatrix::Sparse({}x{})", s.nrows(), s.ncols()),
        }
    }
}

impl LinearOperator for DesignMatrix {
    fn nrows(&self) -> usize {
        match self {
            Self::Dense(matrix) => matrix.nrows(),
            Self::Sparse(matrix) => matrix.nrows(),
        }
    }

    fn ncols(&self) -> usize {
        match self {
            Self::Dense(matrix) => matrix.ncols(),
            Self::Sparse(matrix) => matrix.ncols(),
        }
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Dense(matrix) => matrix.apply(vector),
            Self::Sparse(matrix) => sparse_matvec(matrix, vector.view()),
        }
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Dense(matrix) => matrix.apply_transpose(vector),
            Self::Sparse(matrix) => sparse_transpose_matvec(matrix, |row| vector[row]),
        }
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        certify_signed_weights("DesignMatrix::diag_xtw_x", weights, self.nrows())?;
        match self {
            Self::Dense(x) => x.diag_xtw_x(weights),
            Self::Sparse(xs) => Ok(filled_sparse_gram(xs, weights)
                .unwrap_or_else(|| sparse_xt_diag_x(xs.by_rows(), weights.view()))),
        }
    }

    fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        self.diag_gram_view(weights.view())
    }
}

impl DenseDesignOperator for DesignMatrix {
    fn sparse_factor(&self) -> Option<SparseFactor> {
        match self {
            Self::Dense(design) => design.sparse_factor(),
            Self::Sparse(design) => Some(SparseFactor::sparse(design)),
        }
    }

    fn structured_row_energy(&self, factor: ArrayView2<'_, f64>) -> Option<Array1<f64>> {
        match self {
            Self::Dense(design) => design.structured_row_energy(factor),
            Self::Sparse(_) => None,
        }
    }

    fn materialization_policy(&self) -> Option<MaterializationPolicy> {
        match self {
            Self::Dense(design) => design.materialization_policy(),
            Self::Sparse(_) => None,
        }
    }

    fn compute_xtwy(&self, weights: &Array1<f64>, y: &Array1<f64>) -> Result<Array1<f64>, String> {
        self.compute_xtwy_view(weights.view(), y.view())
    }

    fn quadratic_form_diag(&self, middle: &Array2<f64>) -> Result<Array1<f64>, String> {
        if middle.nrows() != self.ncols() || middle.ncols() != self.ncols() {
            return Err(format!(
                "quadratic_form_diag dimension mismatch: matrix is {}x{}, expected {}x{}",
                middle.nrows(),
                middle.ncols(),
                self.ncols(),
                self.ncols()
            ));
        }

        match self {
            Self::Dense(xd) => xd.quadratic_form_diag(middle),
            Self::Sparse(xs) => {
                let rows = xs.by_rows();
                let out = Array1::from_shape_fn(xs.nrows(), |row| {
                    let (columns, values) = sparse_row(rows, row);
                    let mut sum = 0.0;
                    for (&j, &left) in columns.iter().zip(values) {
                        for (&k, &right) in columns.iter().zip(values) {
                            sum += left * middle[[j, k]] * right;
                        }
                    }
                    sum
                });
                certified_quadratic_form_diag("SparseDesignMatrix", out)
            }
        }
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.nrows() != rows.end - rows.start || out.ncols() != self.ncols() {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "DesignMatrix::row_chunk_into shape mismatch",
            });
        }
        match self {
            Self::Dense(matrix) => matrix.row_chunk_into(rows, out),
            Self::Sparse(matrix) => matrix.row_chunk_into(rows, out),
        }
    }

    fn row_chunk_matmul_into(
        &self,
        rows: Range<usize>,
        rhs: ArrayView2<'_, f64>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        match self {
            Self::Dense(matrix) => {
                <DenseDesignMatrix as DenseDesignOperator>::row_chunk_matmul_into(
                    matrix, rows, rhs, out,
                )
            }
            Self::Sparse(matrix) => {
                let mut chunk = Array2::<f64>::zeros((rows.end - rows.start, matrix.ncols()));
                matrix.row_chunk_into(rows, chunk.view_mut())?;
                sequential_matmul_into(chunk.view(), rhs, out)
            }
        }
    }

    fn to_dense(&self) -> Array2<f64> {
        DesignMatrix::to_dense(self)
    }
}

/// One row of a design as it is stored: every entry, or the ascending columns and
/// the values of those that are not structurally zero.
enum DesignRow<'a> {
    Dense(CowArray<'a, f64, Ix1>),
    Sparse(&'a [usize], &'a [f64]),
}

impl DesignRow<'_> {
    /// `out[j] += term(x_j)` over the stored entries.
    fn add_to(&self, mut out: ArrayViewMut1<'_, f64>, term: impl Fn(f64) -> f64) {
        match self {
            Self::Dense(entries) => {
                for (out, &value) in out.iter_mut().zip(entries) {
                    *out += term(value);
                }
            }
            Self::Sparse(columns, values) => {
                for (&column, &value) in columns.iter().zip(*values) {
                    out[column] += term(value);
                }
            }
        }
    }

    /// `target += alpha · self · otherᵀ`.
    fn add_outer(&self, other: &DesignRow<'_>, alpha: f64, mut target: ArrayViewMut2<'_, f64>) {
        let mut add = |i: usize, value: f64| {
            if value != 0.0 {
                other.add_to(target.row_mut(i), |with| alpha * value * with);
            }
        };
        match self {
            Self::Dense(entries) => {
                entries.iter().enumerate().for_each(|(i, &value)| add(i, value));
            }
            Self::Sparse(columns, values) => {
                columns.iter().zip(*values).for_each(|(&i, &value)| add(i, value));
            }
        }
    }
}

fn unit_vector(len: usize, at: usize) -> Array1<f64> {
    let mut unit = Array1::<f64>::zeros(len);
    unit[at] = 1.0;
    unit
}

/// `out += X[:, column]`.
fn add_sparse_column(x: &SparseColMat<usize, f64>, column: usize, mut out: ArrayViewMut1<'_, f64>) {
    let (rows, values) = sparse_column(x, column);
    for (&row, &value) in rows.iter().zip(values) {
        out[row] += value;
    }
}

impl DesignMatrix {
    /// Horizontally concatenate design blocks without forcing eager densification.
    ///
    /// The returned matrix is a lazy `BlockDesignOperator` when more than one
    /// block is provided, so operator-backed inputs stay chunkable on the
    /// prediction path.
    pub fn hstack(blocks: Vec<DesignMatrix>) -> Result<Self, String> {
        if blocks.is_empty() {
            return Err("DesignMatrix::hstack requires at least one block".to_string());
        }
        if blocks.len() == 1 {
            return Ok(blocks.into_iter().next().expect("non-empty block list"));
        }
        let operator =
            BlockDesignOperator::new(blocks.into_iter().map(DesignBlock::from).collect())?;
        Ok(Self::Dense(DenseDesignMatrix::from(Arc::new(operator))))
    }

    pub fn nrows(&self) -> usize {
        <Self as LinearOperator>::nrows(self)
    }

    pub fn ncols(&self) -> usize {
        <Self as LinearOperator>::ncols(self)
    }

    /// Cache token naming this design's contents: the shared-`Arc` identity
    /// ([`DenseDesignMatrix::cache_identity`]) for a dense design, which every
    /// clone shares, and the value fingerprint for a sparse one, whose address
    /// is an allocation rather than a matrix (gam#2515).
    pub fn cache_token(&self) -> usize {
        match self {
            Self::Dense(dense) => dense.cache_identity(),
            Self::Sparse(sparse) => sparse.value_fingerprint() as usize,
        }
    }

    /// Extract a dense row chunk without materializing the full matrix.
    ///
    /// Returns a `(rows.len(), ncols())` dense `Array2` for the requested row
    /// range. For lazy dense designs this delegates to the operator-backed
    /// implementation, which should remain O(chunk).
    pub fn try_row_chunk(
        &self,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, MatrixMaterializationError> {
        match self {
            Self::Dense(matrix) => matrix.try_row_chunk(rows),
            Self::Sparse(matrix) => {
                let mut out = Array2::<f64>::zeros((rows.len(), matrix.ncols()));
                matrix.row_chunk_into(rows, out.view_mut())?;
                Ok(out)
            }
        }
    }

    /// Borrow-only row-chunk accessor: writes the requested rows into an
    /// existing `(rows.len(), ncols())` buffer instead of allocating a fresh
    /// `Array2<f64>` like [`Self::try_row_chunk`]. Used by hot per-row loops
    /// (e.g. latent-survival evaluate) that want to reuse a single 1-row
    /// scratch buffer across iterations.
    pub fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        <Self as DenseDesignOperator>::row_chunk_into(self, rows, out)
    }

    /// Gather the listed rows, in the listed order, into a dense
    /// `(rows.len(), ncols())` array. Each maximal run of consecutive indices
    /// is materialized with one [`Self::try_row_chunk`], so a contiguous list
    /// costs exactly one row-chunk read and an operator-backed design never
    /// materializes rows outside the list.
    pub fn try_row_gather(&self, rows: &[usize]) -> Result<Array2<f64>, MatrixMaterializationError> {
        let mut out = Array2::<f64>::zeros((rows.len(), self.ncols()));
        let mut run_start = 0;
        while run_start < rows.len() {
            let mut run_end = run_start + 1;
            while run_end < rows.len() && rows[run_end] == rows[run_end - 1] + 1 {
                run_end += 1;
            }
            let first = rows[run_start];
            let chunk = self.try_row_chunk(first..first + (run_end - run_start))?;
            out.slice_mut(s![run_start..run_end, ..]).assign(&chunk);
            run_start = run_end;
        }
        Ok(out)
    }

    /// `rows · rhs` for a row range, written into `out`; see
    /// [`DenseDesignOperator::row_chunk_matmul_into`]. An operator-backed
    /// design keeps its own association.
    pub fn row_chunk_matmul_into(
        &self,
        rows: Range<usize>,
        rhs: ArrayView2<'_, f64>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        <Self as DenseDesignOperator>::row_chunk_matmul_into(self, rows, rhs, out)
    }

    /// Fully materialize this design under the process-wide byte governor.
    ///
    /// The returned owner retains the RAII reservation for precisely the
    /// matrix lifetime. A refusal is typed, happens before allocation, and is
    /// the caller's signal to remain row-chunked or matrix-free.
    pub fn try_to_dense_governed(
        &self,
        context: &'static str,
    ) -> Result<Governed<Array2<f64>>, MatrixMaterializationError> {
        self.try_to_dense_governed_with_policy(
            &ResourcePolicy::default_library().material_policy(),
            context,
        )
    }

    /// Policy-aware form of [`Self::try_to_dense_governed`]. Structural
    /// operator-only policies refuse before consulting or charging the ledger.
    pub(crate) fn try_to_dense_governed_with_policy(
        &self,
        policy: &MaterializationPolicy,
        context: &'static str,
    ) -> Result<Governed<Array2<f64>>, MatrixMaterializationError> {
        governed_dense_operator_to_dense_by_chunks(self, policy, context)
    }

    pub fn try_to_dense_by_chunks(&self, context: &str) -> Result<Array2<f64>, String> {
        let n = self.nrows();
        let p = self.ncols();
        // Owned-return variant: the escaping buffer cannot carry an RAII charge,
        // so account at least the construction window on the joint ledger. A
        // design the process cannot hold is refused here, before allocation,
        // instead of exhausting memory (SPEC rule 10). Callers that can hold the
        // charge for the buffer's lifetime use `try_to_dense_governed`.
        let construction_charge = MemoryGovernor::global()
            .try_reserve_dense_f64(n, p, context)
            .map_err(|err| format!("refusing to densify {n}x{p} design: {err}"))?;
        let chunk_rows = dense_materialization_chunk_rows(n, p);
        let mut out = Array2::<f64>::zeros((n, p));
        for start in (0..n).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(n);
            let slice = out.slice_mut(s![start..end, ..]);
            self.row_chunk_into(start..end, slice)
                .map_err(|err| format!("{context}: failed to materialize row chunk: {err}"))?;
        }
        // The charge covers exactly the construction window (see above).
        drop(construction_charge);
        Ok(out)
    }

    /// Row `row` as it is stored. The rows of an operator are computed.
    fn stored_row(&self, row: usize) -> Result<DesignRow<'_>, String> {
        Ok(match self {
            Self::Dense(matrix) => DesignRow::Dense(match matrix.as_dense_ref() {
                Some(dense) => dense.row(row).into(),
                None => matrix
                    .try_row_chunk(row..row + 1)
                    .map_err(|error| format!("row {row} of a design: {error}"))?
                    .index_axis_move(Axis(0), 0)
                    .into(),
            }),
            Self::Sparse(matrix) => {
                let (columns, values) = sparse_row(matrix.by_rows(), row);
                DesignRow::Sparse(columns, values)
            }
        })
    }

    /// `X[row, :] · beta`.
    pub fn dot_row(&self, row: usize, beta: &Array1<f64>) -> f64 {
        self.dot_row_view(row, beta.view())
    }

    pub fn dot_row_view(&self, row: usize, beta: ArrayView1<'_, f64>) -> f64 {
        assert_eq!(beta.len(), self.ncols(), "one coefficient per column of the design");
        match self.stored_row(row).expect("a design can form each of its rows") {
            DesignRow::Dense(entries) => entries.dot(&beta),
            DesignRow::Sparse(columns, values) => columns
                .iter()
                .zip(values)
                .fold(0.0, |sum, (&column, &value)| sum + value * beta[column]),
        }
    }

    /// Add `alpha * X[row, :]` into `out`.
    pub fn axpy_row_into(
        &self,
        row: usize,
        alpha: f64,
        out: &mut ArrayViewMut1<'_, f64>,
    ) -> Result<(), String> {
        self.add_row(row, alpha, out, |value| alpha * value)
    }

    /// Add `alpha * X[row, :]^2` elementwise into `out`.
    pub fn squared_axpy_row_into(
        &self,
        row: usize,
        alpha: f64,
        out: &mut ArrayViewMut1<'_, f64>,
    ) -> Result<(), String> {
        self.add_row(row, alpha, out, |value| alpha * value * value)
    }

    fn add_row(
        &self,
        row: usize,
        alpha: f64,
        out: &mut ArrayViewMut1<'_, f64>,
        term: impl Fn(f64) -> f64,
    ) -> Result<(), String> {
        if out.len() != self.ncols() {
            return Err(format!(
                "a row of {} columns cannot be added to {} entries",
                self.ncols(),
                out.len()
            ));
        }
        if alpha != 0.0 {
            self.stored_row(row)?.add_to(out.view_mut(), term);
        }
        Ok(())
    }

    /// Add `alpha * self[row, :] * other[row, :]` elementwise into `out`. Both
    /// designs have as many columns as `out` has entries.
    pub fn crossdiag_axpy_row_into(
        &self,
        row: usize,
        other: &DesignMatrix,
        alpha: f64,
        out: &mut ArrayViewMut1<'_, f64>,
    ) -> Result<(), String> {
        assert_eq!(self.ncols(), other.ncols());
        assert_eq!(out.len(), self.ncols());
        if alpha == 0.0 {
            return Ok(());
        }
        match (self.stored_row(row)?, other.stored_row(row)?) {
            (DesignRow::Dense(left), DesignRow::Dense(right)) => {
                for (out, (&x, &y)) in out.iter_mut().zip(left.iter().zip(&right)) {
                    *out += alpha * x * y;
                }
            }
            (DesignRow::Sparse(columns, values), DesignRow::Dense(dense))
            | (DesignRow::Dense(dense), DesignRow::Sparse(columns, values)) => {
                for (&column, &value) in columns.iter().zip(values) {
                    out[column] += alpha * value * dense[column];
                }
            }
            (DesignRow::Sparse(columns, values), DesignRow::Sparse(others, with)) => {
                // Both lists of columns ascend.
                let mut right = others.iter().zip(with).peekable();
                for (&column, &value) in columns.iter().zip(values) {
                    while right.next_if(|&(&other, _)| other < column).is_some() {}
                    if let Some((_, &with)) = right.next_if(|&(&other, _)| other == column) {
                        out[column] += alpha * value * with;
                    }
                }
            }
        }
        Ok(())
    }

    /// Symmetric rank-1 update `target += alpha * x_row x_row^T` for one row.
    pub fn syr_row_into_view(
        &self,
        row: usize,
        alpha: f64,
        target: ArrayViewMut2<'_, f64>,
    ) -> Result<(), String> {
        if target.dim() != (self.ncols(), self.ncols()) {
            return Err(format!(
                "a row of {} columns has no square of shape {:?}",
                self.ncols(),
                target.dim()
            ));
        }
        if alpha != 0.0 {
            let entries = self.stored_row(row)?;
            entries.add_outer(&entries, alpha, target);
        }
        Ok(())
    }

    /// Asymmetric rank-1 update `target += alpha * self_row * other_row^T`, where
    /// `target` is `self.ncols() x other.ncols()`.
    pub fn row_outer_into_view(
        &self,
        row: usize,
        other: &DesignMatrix,
        alpha: f64,
        target: ArrayViewMut2<'_, f64>,
    ) -> Result<(), String> {
        if target.dim() != (self.ncols(), other.ncols()) {
            return Err(format!(
                "rows of {} and {} columns have no product of shape {:?}",
                self.ncols(),
                other.ncols(),
                target.dim()
            ));
        }
        if alpha != 0.0 {
            self.stored_row(row)?.add_outer(&other.stored_row(row)?, alpha, target);
        }
        Ok(())
    }

    /// `X · vector`, without a copy of the vector unless the design is an operator.
    pub fn apply_view(&self, vector: ArrayView1<'_, f64>) -> Array1<f64> {
        assert_eq!(self.ncols(), vector.len());
        match self {
            Self::Dense(DenseDesignMatrix::Materialized(matrix)) => {
                let mut output = Array1::<f64>::zeros(matrix.nrows());
                crate::dense::matvec_into(matrix.as_ref(), vector, output.view_mut());
                output
            }
            Self::Dense(DenseDesignMatrix::Lazy(operator)) => operator.apply(&vector.to_owned()),
            Self::Sparse(matrix) => sparse_matvec(matrix, vector),
        }
    }

    /// The value at row `i`, column `j`.
    ///
    /// An operator without a dense copy applies itself to a unit vector for every
    /// call, which costs a whole column. To sweep many cells, take
    /// [`Self::to_dense_cow`] once and index that.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        match self {
            Self::Dense(matrix) => match matrix.as_dense_ref() {
                Some(dense) => dense[[i, j]],
                None => matrix.apply(&unit_vector(matrix.ncols(), j))[i],
            },
            Self::Sparse(matrix) => {
                let (rows, values) = sparse_column(matrix, j);
                rows.binary_search(&i).map_or(0.0, |at| values[at])
            }
        }
    }

    /// One column as a dense vector. An operator applies itself to a unit vector.
    pub fn extract_column(&self, j: usize) -> Array1<f64> {
        match self {
            Self::Dense(DenseDesignMatrix::Materialized(matrix)) => matrix.column(j).to_owned(),
            Self::Dense(DenseDesignMatrix::Lazy(operator)) => {
                operator.apply(&unit_vector(operator.ncols(), j))
            }
            Self::Sparse(matrix) => {
                let mut column = Array1::<f64>::zeros(matrix.nrows());
                add_sparse_column(matrix, j, column.view_mut());
                column
            }
        }
    }

    /// Batched column extraction: returns an `nrows × cols.len()` dense block
    /// whose k-th column equals `extract_column(cols[k])`.
    ///
    /// For lazy operator-backed designs this routes through the operator's
    /// `apply_columns`, which `ReparamOperator` implements as a single GEMM
    /// (`X · Qs[:, cols]`) instead of one matvec dispatch per column.
    pub fn extract_columns(&self, cols: &[usize]) -> Array2<f64> {
        match self {
            Self::Dense(m) => match m {
                DenseDesignMatrix::Materialized(mat) => mat.select(Axis(1), cols),
                DenseDesignMatrix::Lazy(op) => op.apply_columns(cols),
            },
            Self::Sparse(matrix) => {
                let mut out = Array2::<f64>::zeros((matrix.nrows(), cols.len()));
                for (column, &j) in out.columns_mut().into_iter().zip(cols) {
                    add_sparse_column(matrix, j, column);
                }
                out
            }
        }
    }

    /// The design restricted to `cols` (in that order), as a design of the
    /// same storage class: a sparse design stays sparse — its kept columns'
    /// stored entries are copied verbatim — and a dense or operator-backed
    /// design yields the dense block [`Self::extract_columns`] returns.
    pub fn select_columns(&self, cols: &[usize]) -> Result<DesignMatrix, String> {
        match self {
            Self::Dense(_) => Ok(DesignMatrix::from(self.extract_columns(cols))),
            Self::Sparse(sp) => {
                let mut triplets = Vec::new();
                for (k, &j) in cols.iter().enumerate() {
                    let (rows, values) = sparse_column(sp, j);
                    triplets.extend(
                        rows.iter().zip(values).map(|(&row, &value)| Triplet::new(row, k, value)),
                    );
                }
                SparseColMat::try_new_from_triplets(sp.nrows(), cols.len(), &triplets)
                    .map(DesignMatrix::from)
                    .map_err(|error| format!("column-restricted sparse design: {error:?}"))
            }
        }
    }

    /// Returns a reference to the inner dense array if this is a `Dense` variant.
    pub fn as_dense_ref(&self) -> Option<&Array2<f64>> {
        match self {
            Self::Dense(matrix) => matrix.as_dense_ref(),
            Self::Sparse(_) => None,
        }
    }

    /// Whether this design is backed by a sparse (CSR/COO) representation
    /// rather than a dense or dense-operator backing. Used to gate the
    /// row-chunked `Xᵀ diag(w) X` BLAS-3 Gram path, which is structurally
    /// applicable only to dense / dense-operator designs (a sparse block must
    /// keep the generic sparse-aware per-row pullback).
    pub const fn is_sparse(&self) -> bool {
        matches!(self, Self::Sparse(_))
    }

    /// Borrow when already-materialized dense, otherwise materialize via
    /// chunks (or via the sparse conversion path) and return an owned `Cow`.
    ///
    /// Use this when a code path genuinely needs a contiguous `Array2<f64>`
    /// view of an operator-backed design (e.g. legacy dense linear-algebra
    /// helpers that the operator-aware code paths have not yet replaced).
    /// Prefer `try_row_chunk` / `matrixvectormultiply` when chunked or
    /// matrix-free access suffices.
    pub fn to_dense_cow(&self) -> Cow<'_, Array2<f64>> {
        match self {
            Self::Dense(DenseDesignMatrix::Materialized(matrix)) => Cow::Borrowed(matrix.as_ref()),
            Self::Dense(DenseDesignMatrix::Lazy(lazy)) => {
                if let Some(dense) = lazy.as_dense_ref() {
                    Cow::Borrowed(dense)
                } else {
                    let policy = ResourcePolicy::default_library();
                    panic_or_error_if_large_scale_mode_and_to_dense_called_with_policy(
                        "DesignMatrix::to_dense_cow",
                        lazy.nrows(),
                        lazy.ncols(),
                        &policy,
                    )
                    .unwrap_or_else(|reason| std::panic::panic_any(reason));
                    // Materialize (or reuse) the design's governed dense memo
                    // and borrow from it: zero-copy for repeat callers, and
                    // the bytes stay charged on the joint ledger for the
                    // memo's lifetime instead of escaping as an unaccounted
                    // owned buffer per call.
                    lazy.try_governed_dense_arc("DesignMatrix::to_dense_cow")
                        // SAFETY: dense-by-contract accessor; refusal means the joint ledger cannot fit this design's dense form.
                        .unwrap_or_else(|msg| std::panic::panic_any(msg));
                    Cow::Borrowed(
                        lazy.dense_memo
                            .get()
                            .expect("memo initialized by try_governed_dense_arc just above")
                            .as_ref()
                            .as_ref(),
                    )
                }
            }
            Self::Sparse(matrix) => Cow::Owned(
                matrix
                    .try_to_dense_arc("DesignMatrix::to_dense_cow")
                    // SAFETY: callers of `to_dense_cow` have committed to a
                    // dense `Array2<f64>` consumer; densification failure
                    // would mean the sparse matrix exceeds the conservative
                    // byte cap which this accessor's contract forbids.
                    // SAFETY: caller of to_dense_cow has accepted dense materialization budget.
                    .unwrap_or_else(|msg| std::panic::panic_any(msg))
                    .as_ref()
                    .clone(),
            ),
        }
    }

    /// Returns the design as a contiguous `Array2<f64>`.
    ///
    /// Operator-backed designs consult the available-memory-derived policy
    /// before allocating. Production code that can handle refusal must prefer
    /// [`Self::try_to_dense_governed`], which additionally holds the
    /// process-wide reservation for the returned matrix's whole lifetime.
    ///
    /// Sparse designs refuse to densify past the process memory budget
    /// (an n×p dense materialization that can never fit is a caller bug —
    /// the design should have stayed sparse).
    pub fn to_dense(&self) -> Array2<f64> {
        match self {
            Self::Dense(matrix) => matrix.to_dense(),
            Self::Sparse(matrix) => matrix
                .try_to_dense_arc("DesignMatrix::to_dense")
                // SAFETY: dense-by-contract accessor; failure means the dense footprint exceeds the whole process budget.
                .unwrap_or_else(|msg| std::panic::panic_any(msg))
                .as_ref()
                .clone(),
        }
    }

    /// Arc-shared variant of [`Self::to_dense`], with the same policy guard.
    pub fn to_dense_arc(&self) -> Arc<Array2<f64>> {
        match self {
            Self::Dense(matrix) => matrix.to_dense_arc(),
            Self::Sparse(matrix) => matrix
                .try_to_dense_arc("DesignMatrix::to_dense_arc")
                // SAFETY: dense-by-contract accessor; failure means the dense footprint exceeds the whole process budget.
                .unwrap_or_else(|msg| std::panic::panic_any(msg)),
        }
    }

    pub fn try_to_dense_arc(&self, context: &str) -> Result<Arc<Array2<f64>>, String> {
        match self {
            Self::Dense(matrix) => matrix.try_to_dense_arc(context),
            Self::Sparse(matrix) => matrix.try_to_dense_arc(context),
        }
    }

    /// Policy-aware densify: callers that own the consumer's dense budget can
    /// override the conservative default cap used by [`Self::try_to_dense_arc`].
    pub fn try_to_dense_arc_with_policy(
        &self,
        context: &str,
        policy: &ResourcePolicy,
    ) -> Result<Arc<Array2<f64>>, String> {
        match self {
            Self::Dense(matrix) => matrix.try_to_dense_arc_with_policy(context, policy),
            Self::Sparse(matrix) => matrix.try_to_dense_arc(context),
        }
    }

    pub fn as_sparse(&self) -> Option<&SparseDesignMatrix> {
        match self {
            Self::Sparse(matrix) => Some(matrix),
            Self::Dense(_) => None,
        }
    }

    pub fn as_dense(&self) -> Option<&Array2<f64>> {
        match self {
            Self::Dense(matrix) => matrix.as_dense_ref(),
            Self::Sparse(_) => None,
        }
    }

    pub(super) fn apply_transpose_view(&self, vector: ArrayView1<'_, f64>) -> Array1<f64> {
        match self {
            Self::Dense(DenseDesignMatrix::Materialized(matrix)) => fast_atv(matrix, &vector),
            Self::Dense(DenseDesignMatrix::Lazy(op)) => op.apply_transpose(&vector.to_owned()),
            Self::Sparse(matrix) => sparse_transpose_matvec(matrix, |row| vector[row]),
        }
    }

    pub(super) fn diag_gram_view(&self, weights: ArrayView1<'_, f64>) -> Result<Array1<f64>, String> {
        if weights.len() != self.nrows() {
            return Err(format!(
                "diag_gram dimension mismatch: weights length {} != nrows {}",
                weights.len(),
                self.nrows()
            ));
        }
        FiniteSignedWeightsView::try_new(weights)
            .map_err(|reason| format!("DesignMatrix::diag_gram_view: {reason}"))?;
        match self {
            Self::Dense(DenseDesignMatrix::Materialized(matrix)) => {
                Ok(dense_diag_gram(matrix, weights))
            }
            Self::Dense(DenseDesignMatrix::Lazy(op)) => op.diag_gram(&weights.to_owned()),
            Self::Sparse(xs) => Ok(sparse_diag_gram(xs.by_rows(), weights)),
        }
    }

    pub(super) fn compute_xtwy_view(
        &self,
        weights: ArrayView1<'_, f64>,
        y: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        if weights.len() != self.nrows() || y.len() != self.nrows() {
            return Err(format!(
                "compute_xtwy dimension mismatch: weights={}, y={}, nrows={}",
                weights.len(),
                y.len(),
                self.nrows()
            ));
        }
        FiniteSignedWeightsView::try_new(weights)
            .map_err(|reason| format!("DesignMatrix::compute_xtwy_view: {reason}"))?;
        match self {
            Self::Dense(DenseDesignMatrix::Materialized(matrix)) => {
                Ok(fast_atv(matrix, &(&weights * &y)))
            }
            Self::Dense(DenseDesignMatrix::Lazy(op)) => {
                op.compute_xtwy(&weights.to_owned(), &y.to_owned())
            }
            Self::Sparse(xs) => Ok(sparse_transpose_matvec(xs, |row| weights[row] * y[row])),
        }
    }

    pub fn dot(&self, vector: &Array1<f64>) -> Array1<f64> {
        <Self as LinearOperator>::apply(self, vector)
    }

    pub fn matrixvectormultiply(&self, vector: &Array1<f64>) -> Array1<f64> {
        <Self as LinearOperator>::apply(self, vector)
    }

    pub fn transpose_vector_multiply(&self, vector: &Array1<f64>) -> Array1<f64> {
        <Self as LinearOperator>::apply_transpose(self, vector)
    }

    pub fn compute_xtwy(
        &self,
        weights: &Array1<f64>,
        y: &Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        <Self as DenseDesignOperator>::compute_xtwy(self, weights, y)
    }

    pub fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        <Self as LinearOperator>::diag_gram(self, weights)
    }

    pub(crate) fn quadratic_form_diag(&self, middle: &Array2<f64>) -> Result<Array1<f64>, String> {
        <Self as DenseDesignOperator>::quadratic_form_diag(self, middle)
    }

    /// `β` with `(XᵀWX + penalty + ridge·I)·β = rhs`, the start of a fit.
    ///
    /// Unpenalized columns that repeat each other leave a direction the rows do not see. A start
    /// may take any value there, so such a system is solved like any other.
    pub fn solve_system_with_ridge_floor(
        &self,
        weights: &Array1<f64>,
        rhs: &Array1<f64>,
        penalty: Option<&Array2<f64>>,
        ridge: f64,
    ) -> Result<Array1<f64>, String> {
        let p = self.ncols();
        if rhs.len() != p || penalty.is_some_and(|penalty| penalty.dim() != (p, p)) {
            return Err(format!(
                "normal equations of {p} columns: the right-hand side has {} entries and the penalty is {:?}",
                rhs.len(),
                penalty.map(Array2::dim)
            ));
        }
        if !(ridge.is_finite() && ridge >= 0.0) {
            return Err(format!("the ridge must be finite and non-negative, got {ridge:?}"));
        }
        let mut system = self.diag_xtw_x(weights)?;
        if let Some(penalty) = penalty {
            system += penalty;
        }
        system.diag_mut().map_inplace(|entry| *entry += ridge);
        let factor = crate::faer_ndarray::factorize_signed_symmetric(&system)
            .map_err(|error| format!("normal equations with the ridge {ridge:.3e}: {error}"))?;
        let mut solution = rhs.clone();
        factor.solve_in_place(crate::faer_ndarray::array1_to_col_matmut(&mut solution).as_mut());
        if solution.iter().all(|value| value.is_finite()) {
            Ok(solution)
        } else {
            Err("the normal equations have no finite solution".to_string())
        }
    }
}

impl<'a> From<ArrayView2<'a, f64>> for DesignMatrix {
    fn from(value: ArrayView2<'a, f64>) -> Self {
        Self::Dense(DenseDesignMatrix::from(value.to_owned()))
    }
}

impl From<Array2<f64>> for DesignMatrix {
    fn from(value: Array2<f64>) -> Self {
        Self::Dense(DenseDesignMatrix::from(value))
    }
}

impl From<Arc<Array2<f64>>> for DesignMatrix {
    fn from(value: Arc<Array2<f64>>) -> Self {
        Self::Dense(DenseDesignMatrix::from(value))
    }
}

impl From<&Array2<f64>> for DesignMatrix {
    fn from(value: &Array2<f64>) -> Self {
        Self::Dense(DenseDesignMatrix::from(value.clone()))
    }
}

impl From<DenseDesignMatrix> for DesignMatrix {
    fn from(value: DenseDesignMatrix) -> Self {
        Self::Dense(value)
    }
}

impl From<SparseColMat<usize, f64>> for DesignMatrix {
    fn from(value: SparseColMat<usize, f64>) -> Self {
        Self::Sparse(SparseDesignMatrix::new(value))
    }
}

impl From<&SparseColMat<usize, f64>> for DesignMatrix {
    fn from(value: &SparseColMat<usize, f64>) -> Self {
        Self::Sparse(SparseDesignMatrix::new(value.clone()))
    }
}

impl From<&DesignMatrix> for DesignMatrix {
    fn from(value: &DesignMatrix) -> Self {
        value.clone()
    }
}

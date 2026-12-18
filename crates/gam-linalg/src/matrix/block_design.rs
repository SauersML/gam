//! Horizontal concatenation of design blocks.

use crate::faer_ndarray::{fast_ab, fast_xt_diag_y};
use super::dense_design::DenseDesignMatrix;
use super::design::DesignMatrix;
use super::gram::certify_signed_weights;
use super::materialize::dense_materialization_chunk_rows;
use super::operator::{
    DenseDesignOperator, LinearOperator, OPERATOR_ROW_CHUNK_SIZE, certified_quadratic_form_diag,
};
use super::random_effect::RandomEffectOperator;
use super::sparse_design::SparseDesignMatrix;
use super::sparse_factor::SparseFactor;
use gam_runtime::resource::MatrixMaterializationError;
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, Axis, CowArray, Ix2, s};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use std::ops::Range;
use std::sync::Arc;

/// A single block in a horizontally-composed design operator.
#[derive(Clone)]
pub enum DesignBlock {
    Dense(DenseDesignMatrix),
    Sparse(SparseDesignMatrix),
    RandomEffect(Arc<RandomEffectOperator>),
    /// Implicit all-ones intercept column: n rows, 1 column, zero storage.
    Intercept(usize),
}

impl DesignBlock {
    pub fn nrows(&self) -> usize {
        match self {
            Self::Dense(d) => d.nrows(),
            Self::Sparse(s) => s.nrows(),
            Self::RandomEffect(op) => op.nrows(),
            Self::Intercept(n) => *n,
        }
    }

    pub fn ncols(&self) -> usize {
        match self {
            Self::Dense(d) => d.ncols(),
            Self::Sparse(s) => s.ncols(),
            Self::RandomEffect(op) => op.ncols(),
            Self::Intercept(_) => 1,
        }
    }

    fn as_dense_ref(&self) -> Option<&Array2<f64>> {
        match self {
            Self::Dense(design) => design.as_dense_ref(),
            Self::Sparse(_) | Self::RandomEffect(_) | Self::Intercept(_) => None,
        }
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Dense(d) => d.apply(vector),
            Self::Sparse(s) => DesignMatrix::Sparse(s.clone()).apply(vector),
            Self::RandomEffect(op) => op.apply(vector),
            Self::Intercept(n) => Array1::from_elem(*n, vector[0]),
        }
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Dense(d) => d.apply_transpose(vector),
            Self::Sparse(s) => DesignMatrix::Sparse(s.clone()).apply_transpose(vector),
            Self::RandomEffect(op) => op.apply_transpose(vector),
            Self::Intercept(_) => {
                let sum: f64 = vector.iter().sum();
                Array1::from_vec(vec![sum])
            }
        }
    }

    fn try_row_chunk(&self, rows: Range<usize>) -> Result<Array2<f64>, MatrixMaterializationError> {
        match self {
            Self::Dense(d) => d.try_row_chunk(rows),
            Self::Sparse(s) => DesignMatrix::Sparse(s.clone()).try_row_chunk(rows),
            Self::RandomEffect(op) => op.try_row_chunk(rows),
            Self::Intercept(_) => Ok(Array2::ones((rows.end - rows.start, 1))),
        }
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.nrows() != rows.end - rows.start || out.ncols() != self.ncols() {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "DesignBlock::row_chunk_into shape mismatch",
            });
        }
        match self {
            Self::Dense(d) => d.row_chunk_into(rows, out),
            Self::Sparse(s) => s.row_chunk_into(rows, out),
            Self::RandomEffect(op) => op.row_chunk_into(rows, out),
            Self::Intercept(_) => {
                out.fill(1.0);
                Ok(())
            }
        }
    }

    /// The rows `rows` as a dense block, borrowed where the block is a dense array.
    fn rows(&self, rows: Range<usize>) -> Result<CowArray<'_, f64, Ix2>, String> {
        match self.as_dense_ref() {
            Some(dense) => Ok(dense.slice(s![rows, ..]).into()),
            None => Ok(self.try_row_chunk(rows).map_err(|error| error.to_string())?.into()),
        }
    }

    /// The entries of a row that a product of the block alone multiplies one by one.
    fn full_columns(&self) -> usize {
        match self {
            Self::Dense(design) if design.has_full_rows() => design.ncols(),
            Self::Dense(_) => 0,
            Self::Sparse(design) => design.val().len() / design.nrows().max(1),
            Self::RandomEffect(_) | Self::Intercept(_) => 1,
        }
    }

    /// `selfᵀ·diag(weights)·right` for two blocks of the same rows, neither of which is formed as
    /// a whole. The weights are finite and may be negative: the observed curvature of a
    /// non-canonical link is.
    pub(super) fn weighted_cross(
        &self,
        weights: &Array1<f64>,
        right: &Self,
    ) -> Result<Array2<f64>, String> {
        match (self, right) {
            (Self::Intercept(_), _) => {
                return Ok(right.apply_transpose(weights).insert_axis(Axis(0)));
            }
            (_, Self::Intercept(_)) => {
                return Ok(self.apply_transpose(weights).insert_axis(Axis(1)));
            }
            (Self::RandomEffect(a), Self::RandomEffect(b)) => {
                return Ok(a.weighted_cross_with_levels(b, weights));
            }
            (Self::RandomEffect(_), _) => {
                return Ok(right.weighted_cross(weights, self)?.reversed_axes());
            }
            _ => {}
        }
        if let (Some(x), Some(y)) = (self.as_dense_ref(), right.as_dense_ref()) {
            return Ok(fast_xt_diag_y(x, weights, y));
        }
        let n = weights.len();
        let written_out = match right {
            Self::RandomEffect(_) => self.ncols(),
            _ => self.ncols() + right.ncols(),
        };
        let chunk_rows = dense_materialization_chunk_rows(n, written_out);
        let mut cross = Array2::<f64>::zeros((self.ncols(), right.ncols()));
        for start in (0..n).step_by(chunk_rows) {
            let rows = start..(start + chunk_rows).min(n);
            let x = self.rows(rows.clone())?;
            let w = weights.slice(s![rows.clone()]);
            match right {
                Self::RandomEffect(levels) => levels.add_weighted_cross(rows, x.view(), w, &mut cross),
                _ => cross += &fast_xt_diag_y(&x, &w, &right.rows(rows)?),
            }
        }
        Ok(cross)
    }

    pub(super) fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        certify_signed_weights("DesignBlock::diag_xtw_x", weights, self.nrows())?;
        match self {
            Self::Dense(d) => d.diag_xtw_x(weights),
            Self::Sparse(s) => DesignMatrix::Sparse(s.clone()).diag_xtw_x(weights),
            Self::RandomEffect(op) => op.diag_xtw_x(weights),
            Self::Intercept(_) => {
                // Signed w: diag_xtw_x is the sign-honest XᵀWX assembler (see
                // the `LinearOperator::diag_xtw_x` contract), used for
                // observed-Hessian curvature on non-canonical links where
                // negative working weights are the normal case. Clamping here
                // would silently corrupt the intercept row/column whenever any
                // weight is negative.
                let sum: f64 = weights.iter().sum();
                Ok(Array2::from_elem((1, 1), sum))
            }
        }
    }

    pub(super) fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        certify_signed_weights("DesignBlock::diag_gram", weights, self.nrows())?;
        match self {
            Self::Dense(d) => d.diag_gram(weights),
            Self::Sparse(s) => DesignMatrix::Sparse(s.clone()).diag_gram(weights),
            Self::RandomEffect(op) => op.diag_gram(weights),
            Self::Intercept(_) => {
                // Signed w, matching diag_xtw_x above (the default
                // `LinearOperator::diag_gram` is literally `diag_xtw_x`'s
                // diagonal).
                let sum: f64 = weights.iter().sum();
                Ok(Array1::from_vec(vec![sum]))
            }
        }
    }
}

/// Horizontally-composed design operator: X = [B₀ | B₁ | … | Bₖ].
///
/// Each block can be dense or operator-based.  The coefficient vector β is
/// partitioned by block, and the forward product is the sum of per-block
/// contributions.  Cross-block terms in X'WX come from
/// `DesignBlock::weighted_cross`.
#[derive(Clone)]
pub struct BlockDesignOperator {
    pub blocks: Vec<DesignBlock>,
    /// Cumulative column offsets: block i owns columns col_offsets\[i\]..col_offsets[i+1].
    pub col_offsets: Vec<usize>,
    pub total_cols: usize,
    pub n: usize,
}

impl BlockDesignOperator {
    pub fn new(blocks: Vec<DesignBlock>) -> Result<Self, String> {
        if blocks.is_empty() {
            return Err("BlockDesignOperator: need at least one block".to_string());
        }
        let n = blocks[0].nrows();
        for (i, b) in blocks.iter().enumerate() {
            if b.nrows() != n {
                return Err(format!(
                    "BlockDesignOperator: block {i} has {} rows, expected {n}",
                    b.nrows()
                ));
            }
        }
        let mut col_offsets = Vec::with_capacity(blocks.len() + 1);
        col_offsets.push(0);
        // Carry the running width instead of re-reading the last offset, so the
        // prefix-sum has no partial state that could be empty.
        let mut total_cols = 0usize;
        for b in &blocks {
            total_cols += b.ncols();
            col_offsets.push(total_cols);
        }
        Ok(Self {
            blocks,
            col_offsets,
            total_cols,
            n,
        })
    }

    /// The columns of block `index`.
    fn columns(&self, index: usize) -> Range<usize> {
        self.col_offsets[index]..self.col_offsets[index + 1]
    }

    /// One value per row: `fill` writes those of the rows it is given.
    fn by_row_chunks(
        &self,
        fill: impl Fn(Range<usize>, &mut [f64]) -> Result<(), MatrixMaterializationError> + Sync,
    ) -> Result<Array1<f64>, String> {
        let mut out = vec![0.0; self.n];
        gam_runtime::parallel::fan_out(|| {
            out.par_chunks_mut(OPERATOR_ROW_CHUNK_SIZE).enumerate().try_for_each(|(chunk, out)| {
                let start = chunk * OPERATOR_ROW_CHUNK_SIZE;
                fill(start..start + out.len(), out)
            })
        })
        .map_err(|error| error.to_string())?;
        Ok(Array1::from(out))
    }

    /// `diag(X_a·M·X_bᵀ)`, where both may be the same block.
    fn quadratic_form_diag_pair(
        &self,
        a: &DesignBlock,
        b: &DesignBlock,
        middle: ArrayView2<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        match (a, b) {
            (DesignBlock::RandomEffect(a), DesignBlock::RandomEffect(b)) => {
                self.by_row_chunks(|rows, out| {
                    let levels = a.group_ids[rows.clone()].iter().zip(&b.group_ids[rows]);
                    for (value, levels) in out.iter_mut().zip(levels) {
                        if let (&Some(g), &Some(h)) = levels {
                            *value = middle[[g, h]];
                        }
                    }
                    Ok(())
                })
            }
            (DesignBlock::RandomEffect(_), _) => {
                self.quadratic_form_diag_pair(b, a, middle.reversed_axes())
            }
            (_, DesignBlock::RandomEffect(b)) => self.by_row_chunks(|rows, out| {
                let x = a.try_row_chunk(rows.clone())?;
                for ((value, x), level) in out.iter_mut().zip(x.rows()).zip(&b.group_ids[rows]) {
                    if let &Some(g) = level {
                        *value = x.dot(&middle.column(g));
                    }
                }
                Ok(())
            }),
            _ => self.by_row_chunks(|rows, out| {
                let xm = fast_ab(&a.try_row_chunk(rows.clone())?, &middle);
                let y = b.try_row_chunk(rows)?;
                for ((value, xm), y) in out.iter_mut().zip(xm.rows()).zip(y.rows()) {
                    *value = xm.dot(&y);
                }
                Ok(())
            }),
        }
    }
}

impl LinearOperator for BlockDesignOperator {
    fn nrows(&self) -> usize {
        self.n
    }

    fn ncols(&self) -> usize {
        self.total_cols
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.n);
        for (idx, block) in self.blocks.iter().enumerate() {
            let slice = vector.slice(s![self.columns(idx)]).to_owned();
            let contribution = block.apply(&slice);
            out += &contribution;
        }
        out
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.total_cols);
        for (idx, block) in self.blocks.iter().enumerate() {
            out.slice_mut(s![self.columns(idx)]).assign(&block.apply_transpose(vector));
        }
        out
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        certify_signed_weights("BlockDesignOperator::diag_xtw_x", weights, self.n)?;
        let mut result = Array2::<f64>::zeros((self.total_cols, self.total_cols));
        for (i, block) in self.blocks.iter().enumerate() {
            let rows = self.columns(i);
            result
                .slice_mut(s![rows.clone(), rows.clone()])
                .assign(&block.diag_xtw_x(weights)?);
            for j in i + 1..self.blocks.len() {
                let cross = block.weighted_cross(weights, &self.blocks[j])?;
                let columns = self.columns(j);
                result.slice_mut(s![columns.clone(), rows.clone()]).assign(&cross.t());
                result.slice_mut(s![rows.clone(), columns]).assign(&cross);
            }
        }
        Ok(result)
    }

    fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        certify_signed_weights("BlockDesignOperator::diag_gram", weights, self.n)?;
        let mut out = Array1::<f64>::zeros(self.total_cols);
        for (idx, block) in self.blocks.iter().enumerate() {
            out.slice_mut(s![self.columns(idx)]).assign(&block.diag_gram(weights)?);
        }
        Ok(out)
    }
}

impl DenseDesignOperator for BlockDesignOperator {
    /// One product over whole rows then takes less than twice the multiplications of the products
    /// of the blocks, and spares the work of a pass over the rows for each pair of them.
    fn has_full_rows(&self) -> bool {
        let full: usize = self.blocks.iter().map(DesignBlock::full_columns).sum();
        4 * full >= 3 * self.total_cols
    }

    fn sparse_factor(&self) -> Option<SparseFactor> {
        let parts = self.blocks.iter().map(|block| match block {
            DesignBlock::Dense(design) => design.sparse_factor(),
            DesignBlock::Sparse(design) => Some(SparseFactor::sparse(design)),
            DesignBlock::RandomEffect(levels) => Some(SparseFactor::levels(Arc::clone(levels))),
            DesignBlock::Intercept(n) => Some(SparseFactor::ones(*n)),
        });
        Some(SparseFactor::beside(parts.collect::<Option<Vec<_>>>()?))
    }

    fn quadratic_form_diag(&self, middle: &Array2<f64>) -> Result<Array1<f64>, String> {
        let mut out = Array1::<f64>::zeros(self.n);
        for (a, left) in self.blocks.iter().enumerate() {
            for (b, right) in self.blocks.iter().enumerate().skip(a) {
                let middle = middle.slice(s![self.columns(a), self.columns(b)]);
                let term = match left {
                    DesignBlock::Sparse(x) if a == b => {
                        DesignMatrix::Sparse(x.clone()).quadratic_form_diag(&middle.to_owned())?
                    }
                    _ => self.quadratic_form_diag_pair(left, right, middle)?,
                };
                out.scaled_add(if a == b { 1.0 } else { 2.0 }, &term);
            }
        }
        certified_quadratic_form_diag("BlockDesignOperator", out)
    }

    fn apply_columns(&self, cols: &[usize]) -> Array2<f64> {
        // Each requested column lives in exactly one block, so read it from that
        // block's own storage instead of one full matvec per unit vector.
        for &j in cols {
            assert!(
                j < self.total_cols,
                "BlockDesignOperator::apply_columns: column index {j} out of bounds (ncols={})",
                self.total_cols
            );
        }
        let mut out = Array2::<f64>::zeros((self.n, cols.len()));
        for (idx, block) in self.blocks.iter().enumerate() {
            let columns = self.columns(idx);
            let (targets, local): (Vec<usize>, Vec<usize>) = cols
                .iter()
                .enumerate()
                .filter(|&(_, j)| columns.contains(j))
                .map(|(k, &j)| (k, j - columns.start))
                .unzip();
            if local.is_empty() {
                continue;
            }
            let block_cols = match block {
                DesignBlock::Dense(DenseDesignMatrix::Materialized(mat)) => {
                    mat.select(Axis(1), &local)
                }
                DesignBlock::Dense(DenseDesignMatrix::Lazy(op)) => op.apply_columns(&local),
                DesignBlock::Sparse(s) => DesignMatrix::Sparse(s.clone()).extract_columns(&local),
                DesignBlock::RandomEffect(op) => op.apply_columns(&local),
                DesignBlock::Intercept(n) => Array2::ones((*n, local.len())),
            };
            for (src, &k) in targets.iter().enumerate() {
                out.column_mut(k).assign(&block_cols.column(src));
            }
        }
        out
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.nrows() != rows.end - rows.start || out.ncols() != self.total_cols {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "BlockDesignOperator::row_chunk_into shape mismatch",
            });
        }
        for (idx, block) in self.blocks.iter().enumerate() {
            block.row_chunk_into(rows.clone(), out.slice_mut(s![.., self.columns(idx)]))?;
        }
        Ok(())
    }
}

impl From<DesignMatrix> for DesignBlock {
    fn from(value: DesignMatrix) -> Self {
        match value {
            DesignMatrix::Dense(matrix) => Self::Dense(matrix),
            DesignMatrix::Sparse(matrix) => Self::Sparse(matrix),
        }
    }
}

impl From<&DesignMatrix> for DesignBlock {
    fn from(value: &DesignMatrix) -> Self {
        match value {
            DesignMatrix::Dense(matrix) => Self::Dense(matrix.clone()),
            DesignMatrix::Sparse(matrix) => Self::Sparse(matrix.clone()),
        }
    }
}

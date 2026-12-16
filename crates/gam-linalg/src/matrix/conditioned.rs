//! A design with columns replaced by conditioned ones.

use crate::faer_ndarray::{fast_atv, fast_xt_diag_x, fast_xt_diag_y};
use super::design::DesignMatrix;
use super::gram::{certify_signed_weights, dense_diag_gram};
use super::operator::{DenseDesignOperator, LinearOperator};
use super::sparse_factor::SparseFactor;
use gam_runtime::resource::{MaterializationPolicy, MatrixMaterializationError};
use ndarray::{Array1, Array2, ArrayViewMut2, Axis, Zip};
use std::ops::Range;

/// A design matrix wrapper that lazily applies per-column centering and scaling
/// without materializing a new dense matrix.
///
/// For each conditioned column `j`, the effective column is
/// `(X[:,j] - mean_j) / scale_j`.  All other columns pass through unchanged.
/// Algebraically this is `X·diag(a) - 1·d'` where `a[j] = 1/scale` for
/// conditioned columns (1 otherwise) and `d[j] = mean/scale` for conditioned
/// columns (0 otherwise).
pub struct ConditionedDesign {
    inner: DesignMatrix,
    /// Per-conditioned-column: (global_col_idx, mean, scale).
    columns: Vec<(usize, f64, f64)>,
}

impl ConditionedDesign {
    pub fn new(inner: DesignMatrix, columns: Vec<(usize, f64, f64)>) -> Self {
        Self { inner, columns }
    }

    /// The columns that must be centred before they are squared, and the scale and
    /// mean of the others, whose Gram entries are corrected afterwards.
    ///
    /// A raw column's `Σwx²` is about `1 + mean²/scale²` times its centred one, and
    /// the correction cancels that many digits. It costs one product with the
    /// weights, where centring a sparse design's columns costs a dense copy.
    fn split_columns(&self) -> (Vec<(usize, f64, f64)>, Array1<f64>, Array1<f64>) {
        let (centred, shifted): (Vec<_>, Vec<_>) =
            self.columns.iter().copied().partition(|&(_, mean, scale)| mean.abs() > scale);
        let mut scales = Array1::ones(self.ncols());
        let mut means = Array1::zeros(self.ncols());
        for (j, mean, scale) in shifted {
            scales[j] = scale;
            means[j] = mean;
        }
        (centred, scales, means)
    }

    /// The conditioned values of `columns`.
    fn centred_values(&self, columns: &[(usize, f64, f64)]) -> Array2<f64> {
        let Some(x) = self.inner.as_dense_ref() else {
            return self.apply_columns(&columns.iter().map(|column| column.0).collect::<Vec<_>>());
        };
        let mut centred = Array2::zeros((x.nrows(), columns.len()));
        Zip::from(centred.rows_mut()).and(x.rows()).par_for_each(|out, row| {
            for (value, &(j, mean, scale)) in out.into_iter().zip(columns) {
                *value = (row[j] - mean) / scale;
            }
        });
        centred
    }
}

impl LinearOperator for ConditionedDesign {
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    /// X_c v = X(a⊙v) - (d·v)·1
    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        let mut scaled = vector.clone();
        let mut shift = 0.0;
        for &(j, mean, scale) in &self.columns {
            scaled[j] /= scale;
            shift += mean * scaled[j];
        }
        let mut result = self.inner.apply(&scaled);
        if shift != 0.0 {
            result.mapv_inplace(|v| v - shift);
        }
        result
    }

    /// X_c'u = a⊙(X'u) - d·Σu
    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        let mut result = self.inner.apply_transpose(vector);
        let sum_u: f64 = vector.iter().sum();
        for &(j, mean, scale) in &self.columns {
            result[j] = (result[j] - mean * sum_u) / scale;
        }
        result
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        certify_signed_weights("ConditionedDesign::diag_xtw_x", weights, self.nrows())?;
        let mut gram = self.inner.diag_xtw_x(weights)?;
        if self.columns.is_empty() {
            return Ok(gram);
        }
        let (columns, scales, means) = self.split_columns();
        if columns.len() < self.columns.len() {
            let sums = self.inner.apply_transpose(weights);
            let total = weights.sum();
            for ((i, j), value) in gram.indexed_iter_mut() {
                let shift = means[i] * sums[j] + means[j] * sums[i];
                *value = (*value - shift + means[i] * means[j] * total) / (scales[i] * scales[j]);
            }
        }
        if columns.is_empty() {
            return Ok(gram);
        }
        let centred = self.centred_values(&columns);
        let corner = fast_xt_diag_x(&centred, weights);
        let mut cross = match self.inner.as_dense_ref() {
            Some(x) => fast_xt_diag_y(x, weights, &centred),
            None => {
                let mut cross = Array2::zeros((self.ncols(), columns.len()));
                for (mut cross, centred) in cross.columns_mut().into_iter().zip(centred.columns()) {
                    cross.assign(&self.inner.apply_transpose(&(&centred * weights)));
                }
                cross
            }
        };
        let centred_sums = fast_atv(&centred, weights);
        for ((i, k), value) in cross.indexed_iter_mut() {
            *value = (*value - means[i] * centred_sums[k]) / scales[i];
        }
        for (&(i, _, _), row) in columns.iter().zip(corner.rows()) {
            cross.row_mut(i).assign(&row);
        }
        for (&(j, _, _), column) in columns.iter().zip(cross.columns()) {
            gram.row_mut(j).assign(&column);
            gram.column_mut(j).assign(&column);
        }
        Ok(gram)
    }

    /// Diagonal of X_c'WX_c — only conditioned columns change.
    fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        certify_signed_weights("ConditionedDesign::diag_gram", weights, self.nrows())?;
        let mut result = self.inner.diag_gram(weights)?;
        let (columns, scales, means) = self.split_columns();
        if columns.len() < self.columns.len() {
            let sums = self.inner.apply_transpose(weights);
            let total = weights.sum();
            for (j, value) in result.iter_mut().enumerate() {
                let shift = means[j] * (2.0 * sums[j] - means[j] * total);
                *value = (*value - shift) / (scales[j] * scales[j]);
            }
        }
        if !columns.is_empty() {
            let conditioned = dense_diag_gram(&self.centred_values(&columns), weights.view());
            for (&(j, _, _), &value) in columns.iter().zip(&conditioned) {
                result[j] = value;
            }
        }
        Ok(result)
    }
}

impl DenseDesignOperator for ConditionedDesign {
    fn sparse_factor(&self) -> Option<SparseFactor> {
        let raw = |j| self.inner.extract_columns(&[j]).index_axis_move(Axis(1), 0);
        Some(self.inner.sparse_factor()?.conditioned(&self.columns, raw))
    }

    fn materialization_policy(&self) -> Option<MaterializationPolicy> {
        self.inner.materialization_policy()
    }

    fn apply_columns(&self, cols: &[usize]) -> Array2<f64> {
        let mut out = self.inner.extract_columns(cols);
        for (k, &j) in cols.iter().enumerate() {
            if let Some(&(_, mean, scale)) = self.columns.iter().find(|column| column.0 == j) {
                out.column_mut(k).mapv_inplace(|v| (v - mean) / scale);
            }
        }
        out
    }

    /// X_c'(w⊙y) = a⊙(X'(w⊙y)) - d·Σ(w⊙y)
    fn compute_xtwy(&self, weights: &Array1<f64>, y: &Array1<f64>) -> Result<Array1<f64>, String> {
        if y.len() != self.nrows() {
            return Err(format!(
                "ConditionedDesign::compute_xtwy response length mismatch: y={}, nrows={}",
                y.len(),
                self.nrows()
            ));
        }
        certify_signed_weights("ConditionedDesign::compute_xtwy", weights, self.nrows())?;
        let mut result = self.inner.compute_xtwy(weights, y)?;
        if self.columns.is_empty() {
            return Ok(result);
        }
        let sum_wy: f64 = weights.iter().zip(y.iter()).map(|(&w, &yi)| w * yi).sum();
        for &(j, mean, scale) in &self.columns {
            result[j] = (result[j] - mean * sum_wy) / scale;
        }
        Ok(result)
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.nrows() != rows.end - rows.start || out.ncols() != self.ncols() {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "ConditionedDesign::row_chunk_into shape mismatch",
            });
        }
        let mut chunk = self.inner.try_row_chunk(rows)?;
        for &(j, mean, scale) in &self.columns {
            chunk.column_mut(j).mapv_inplace(|v| (v - mean) / scale);
        }
        out.assign(&chunk);
        Ok(())
    }

    fn to_dense(&self) -> Array2<f64> {
        let mut dense = self.inner.to_dense();
        for &(j, mean, scale) in &self.columns {
            dense.column_mut(j).mapv_inplace(|v| (v - mean) / scale);
        }
        dense
    }
}

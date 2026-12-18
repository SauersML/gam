//! Row-wise (Khatri-Rao) Kronecker products of designs.

use super::dense_design::DenseDesignMatrix;
use super::design::DesignMatrix;
use super::gram::certify_signed_weights;
use super::operator::{DenseDesignOperator, LinearOperator};
use super::weights::FiniteSignedWeightsView;
use gam_runtime::resource::MatrixMaterializationError;
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, Axis, s};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use std::ops::Range;
use std::sync::Arc;

/// Rowwise-Kronecker design operator: represents the (n, p_cov × p_time) matrix
/// whose row i is the Kronecker product cov\[i,:\] ⊗ time\[i,:\].
///
/// This avoids materializing the full tensor product design, which at large-scale
/// scale can be tens of GB.
///
///   X[i, j*p_time + t] = cov[i, j] * time[i, t]
///
/// All matvec and Gram operations are performed in factored form.
#[derive(Clone)]
pub struct RowwiseKroneckerOperator {
    /// Covariate factor: (n, p_cov).
    pub cov: DesignMatrix,
    /// Time basis factor: (n, p_time).  Dense because B-spline bases are
    /// always dense (though banded — only ~4 nonzeros per row for degree 3).
    pub time_basis: Arc<Array2<f64>>,
    /// Cached dimensions.
    pub n: usize,
    pub p_cov: usize,
    pub p_time: usize,
}

pub fn upper_triangle_pair_from_index(pair_idx: usize, n: usize) -> (usize, usize) {
    let span = 2 * n + 1;
    let discriminant = span * span - 8 * pair_idx;
    let row = ((span as f64 - (discriminant as f64).sqrt()) * 0.5) as usize;
    let row_start = row * (2 * n - row + 1) / 2;
    (row, row + pair_idx - row_start)
}

/// `X[i, :] = B₁[i, :] ⊗ … ⊗ B_d[i, :]`, never written out: the product of the first margins is
/// the covariate factor of the next one.
pub fn tensor_product_design(margins: Vec<DesignMatrix>) -> Result<DesignMatrix, String> {
    let product = margins.into_iter().map(Ok).reduce(|product, margin| {
        let margin = margin?.try_to_dense_arc("a margin of a tensor product")?;
        let operator = RowwiseKroneckerOperator::new(product?, margin)?;
        Ok(DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(operator))))
    });
    product.unwrap_or_else(|| Err("a tensor product has at least one margin".to_string()))
}

/// `out[i, j·q + t] = a[i, j] · b[i, t]`. The zeros of `a`, which a spline or a factor mostly
/// consists of, cost no product.
fn rows_times_rows(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>, mut out: ArrayViewMut2<'_, f64>) {
    let q = b.ncols();
    out.fill(0.0);
    for ((mut out, a), b) in out.rows_mut().into_iter().zip(a.rows()).zip(b.rows()) {
        for (j, &left) in a.iter().enumerate().filter(|(_, left)| **left != 0.0) {
            for (out, &right) in out.slice_mut(s![j * q..(j + 1) * q]).iter_mut().zip(b.iter()) {
                *out = left * right;
            }
        }
    }
}

/// The row-wise (Khatri–Rao) Kronecker product of two matrices, written out:
/// `out[i, j·q + t] = a[i, j] · b[i, t]`. [`RowwiseKroneckerOperator`] is the same product kept
/// as its factors.
pub fn dense_rowwise_kronecker(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Array2<f64> {
    assert_eq!(
        a.nrows(),
        b.nrows(),
        "dense_rowwise_kronecker requires matching row counts: a={}, b={}",
        a.nrows(),
        b.nrows()
    );
    let mut out = Array2::<f64>::zeros((a.nrows(), a.ncols() * b.ncols()));
    if out.is_empty() {
        return out;
    }
    const CHUNK: usize = 1024;
    out.axis_chunks_iter_mut(Axis(0), CHUNK)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk, out)| {
            let rows = chunk * CHUNK..chunk * CHUNK + out.nrows();
            rows_times_rows(a.slice(s![rows.clone(), ..]), b.slice(s![rows, ..]), out);
        });
    out
}

impl RowwiseKroneckerOperator {
    pub fn new(cov: DesignMatrix, time_basis: Arc<Array2<f64>>) -> Result<Self, String> {
        let n = cov.nrows();
        if time_basis.nrows() != n {
            return Err(format!(
                "RowwiseKroneckerOperator: cov has {} rows but time_basis has {}",
                n,
                time_basis.nrows()
            ));
        }
        let p_cov = cov.ncols();
        let p_time = time_basis.ncols();
        Ok(Self {
            cov,
            time_basis,
            n,
            p_cov,
            p_time,
        })
    }
}

impl LinearOperator for RowwiseKroneckerOperator {
    fn nrows(&self) -> usize {
        self.n
    }

    fn ncols(&self) -> usize {
        self.p_cov * self.p_time
    }

    /// X β where β is reshaped as (p_cov, p_time):
    ///   result\[i\] = Σⱼ cov\[i,j\] * Σₜ time\[i,t\] * β[j*p_time + t]
    ///
    /// Computed via p_time calls to cov.apply() to stay sparse-native:
    ///   For each t: result += time\[:,t\] ⊙ cov · β\[:,t\]
    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        let p_cov = self.p_cov;
        let p_time = self.p_time;
        let n = self.n;
        let time = self.time_basis.as_ref();
        let mut out = Array1::<f64>::zeros(n);
        // For each time column t, extract β[:,t] = [β[0*pt+t], β[1*pt+t], ...],
        // compute cov · β[:,t], then weight by time[:,t].
        let mut beta_slice = Array1::<f64>::zeros(p_cov);
        for t in 0..p_time {
            for j in 0..p_cov {
                beta_slice[j] = vector[j * p_time + t];
            }
            let cov_beta_t = self.cov.matrixvectormultiply(&beta_slice);
            let time_col = time.column(t);
            ndarray::Zip::from(&mut out)
                .and(&cov_beta_t)
                .and(&time_col)
                .par_for_each(|o, &cb, &tt| *o += cb * tt);
        }
        out
    }

    /// X' v where the result is (p_cov * p_time):
    ///   result[j*p_time + t] = Σᵢ v\[i\] * cov\[i,j\] * time\[i,t\]
    ///
    /// Computed via p_time calls to cov.apply_transpose() to stay sparse-native:
    ///   For each t: result\[:,t\] = cov' · (v ⊙ time\[:,t\])
    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        let p_cov = self.p_cov;
        let p_time = self.p_time;
        let n = self.n;
        let time = self.time_basis.as_ref();
        let mut out = Array1::<f64>::zeros(p_cov * p_time);
        // For each time column t, form w_t = v ⊙ time[:,t], compute cov' · w_t.
        let mut w_t = Array1::<f64>::zeros(n);
        for t in 0..p_time {
            let time_col = time.column(t);
            ndarray::Zip::from(&mut w_t)
                .and(vector)
                .and(&time_col)
                .par_for_each(|o, &v, &tt| *o = v * tt);
            let col_t = self.cov.transpose_vector_multiply(&w_t);
            for j in 0..p_cov {
                out[j * p_time + t] = col_t[j];
            }
        }
        out
    }

    /// X'WX via factored Gram computation.
    ///
    /// (X'WX)[j1*pt+t1, j2*pt+t2]
    ///   = Σᵢ w\[i\] * cov\[i,j1\] * time\[i,t1\] * cov\[i,j2\] * time\[i,t2\]
    ///   = Σᵢ (w\[i\] * cov\[i,j1\] * cov\[i,j2\]) * (time\[i,t1\] * time\[i,t2\])
    ///
    /// For each (t1, t2) pair, we form the n-vector
    ///   γ_{t1,t2}\[i\] = w\[i\] * time\[i,t1\] * time\[i,t2\]
    /// and then the (p_cov, p_cov) block is cov' diag(γ_{t1,t2}) cov.
    ///
    /// Cost: O(n * p_time² * p_cov²) vs O(n * (p_cov*p_time)²) for the naive path.
    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        let n = self.n;
        let p_cov = self.p_cov;
        let p_time = self.p_time;
        let p_total = p_cov * p_time;
        certify_signed_weights("RowwiseKroneckerOperator::diag_xtw_x", weights, n)?;
        let mut xtwx = Array2::<f64>::zeros((p_total, p_total));
        let time = self.time_basis.as_ref();

        // For each time-basis pair (t1, t2), the (p_cov, p_cov) block is
        //   cov' diag(γ_{t1,t2}) cov
        // where γ[i] = w[i] * time[i,t1] * time[i,t2].  Blocks are computed
        // in rayon tasks with task-local gamma arrays, then scattered in
        // lexicographic pair order for deterministic reductions.
        let pair_count = p_time * (p_time + 1) / 2;
        let block_results: Vec<Result<(usize, usize, Array2<f64>), String>> = (0..pair_count)
            .into_par_iter()
            .map(|pair_idx| {
                let (t1, t2) = upper_triangle_pair_from_index(pair_idx, p_time);
                let time_t1 = time.column(t1);
                let time_t2 = time.column(t2);
                let mut gamma = Array1::<f64>::zeros(n);
                ndarray::Zip::from(&mut gamma)
                    .and(weights)
                    .and(&time_t1)
                    .and(&time_t2)
                    .for_each(|g, &w, &a, &b| *g = w * a * b);
                self.cov
                    .xt_diag_x_signed_op(FiniteSignedWeightsView::try_from_array(&gamma)?)
                    .map(|block| (t1, t2, block))
            })
            .collect();
        let blocks: Result<Vec<_>, _> = block_results.into_iter().collect();
        for (t1, t2, block) in blocks? {
            // Scatter block into xtwx for both (t1, t2) and (t2, t1).
            for j1 in 0..p_cov {
                for j2 in 0..p_cov {
                    xtwx[[j1 * p_time + t1, j2 * p_time + t2]] = block[[j1, j2]];
                    if t1 != t2 {
                        xtwx[[j1 * p_time + t2, j2 * p_time + t1]] = block[[j1, j2]];
                    }
                }
            }
        }
        Ok(xtwx)
    }

    fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        let n = self.n;
        let p_cov = self.p_cov;
        let p_time = self.p_time;
        certify_signed_weights("RowwiseKroneckerOperator::diag_gram", weights, n)?;
        let time = self.time_basis.as_ref();
        // diag(X'WX)[j*pt+t] = Σᵢ w[i] * cov[i,j]² * time[i,t]²
        // Use cov.diag_gram(w ⊙ time[:,t]²) which stays sparse-native.
        let mut out = Array1::<f64>::zeros(p_cov * p_time);
        let mut gamma = Array1::<f64>::zeros(n);
        for t in 0..p_time {
            let time_col = time.column(t);
            ndarray::Zip::from(&mut gamma)
                .and(weights)
                .and(&time_col)
                .par_for_each(|g, &w, &tt| *g = w * tt * tt);
            let cov_diag = <DesignMatrix as LinearOperator>::diag_gram(&self.cov, &gamma)?;
            for j in 0..p_cov {
                out[j * p_time + t] = cov_diag[j];
            }
        }
        Ok(out)
    }
}

impl DenseDesignOperator for RowwiseKroneckerOperator {
    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.dim() != (rows.len(), self.ncols()) {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "RowwiseKroneckerOperator::row_chunk_into shape mismatch",
            });
        }
        let covariates = self.cov.try_row_chunk(rows.clone())?;
        rows_times_rows(covariates.view(), self.time_basis.slice(s![rows, ..]), out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each pair of a triangle has one index, counted row by row.
    #[test]
    fn an_index_names_one_pair() {
        for n in 1..6 {
            let pairs: Vec<_> = (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect();
            for (index, &pair) in pairs.iter().enumerate() {
                assert_eq!(upper_triangle_pair_from_index(index, n), pair);
            }
        }
    }

    #[test]
    fn dense_rows_times_rows() {
        let a = ndarray::array![[1.0, 0.0, 2.0], [5.0, 6.0, -1.0]];
        let b = ndarray::array![[3.0, 4.0], [7.0, 8.0]];
        assert_eq!(
            dense_rowwise_kronecker(a.view(), b.view()),
            ndarray::array![[3.0, 4.0, 0.0, 0.0, 6.0, 8.0], [35.0, 40.0, 42.0, 48.0, -7.0, -8.0]]
        );
    }
}

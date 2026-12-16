//! Row kernels: `XᵀWX`, its diagonal and matrix-vector products over dense and
//! sparse rows. Weights may be signed. No result depends on the thread count.

use crate::faer_ndarray::{
    FaerArrayView, array2_to_matmut, fast_xt_diag_y, in_nested_parallel_region,
};
use crate::pairwise_reduce::{par_deterministic_block_fold, par_deterministic_block_fold_by_work};
use crate::parallel::{row_reduction_chunk_count, row_reduction_chunk_rows};
use super::MatrixError;
use super::materialize::dense_materialization_chunk_rows;
use super::weights::FiniteSignedWeightsView;
use faer::Accum;
use faer::linalg::matmul::matmul;
use faer::sparse::{SparseColMat, SparseRowMat};
use ndarray::{Array1, Array2, ArrayView1, ShapeBuilder, Zip, s};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use std::ops::Range;

/// Multiply-adds below which a pass over sparse rows stays on the calling thread.
pub(super) const SPARSE_ROW_PARALLEL_MIN_FLOPS: usize = 100_000;

/// Rows of `Xv` one task computes from a sparse design.
const SPARSE_MATVEC_CHUNK_ROWS: usize = 16_384;

/// Validate a row-weight diagonal before any output buffer is allocated or
/// mutated.  The linear weighted operators in this module are defined for all
/// finite signed weights; `NaN` and infinities have no linear-operator meaning
/// and are rejected at the smallest offending row.
#[inline]
pub(super) fn certify_signed_weights<'a>(
    context: &str,
    weights: &'a Array1<f64>,
    expected_len: usize,
) -> Result<FiniteSignedWeightsView<'a>, String> {
    if weights.len() != expected_len {
        return Err(MatrixError::DimensionMismatch {
            reason: format!(
                "{context} weight length mismatch: weights={}, nrows={expected_len}",
                weights.len()
            ),
        }
        .into());
    }
    FiniteSignedWeightsView::try_from_array(weights)
        .map_err(|reason| format!("{context}: {reason}"))
}

/// `leftᵀ·diag(weights)·right`.
pub(super) fn weighted_crossprod_dense(
    left: &Array2<f64>,
    weights: &Array1<f64>,
    right: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    if left.nrows() != weights.len() || right.nrows() != weights.len() {
        return Err(MatrixError::DimensionMismatch {
            reason: format!(
                "weighted_crossprod_dense row mismatch: left={}, weights={}, right={}",
                left.nrows(),
                weights.len(),
                right.nrows()
            ),
        }
        .into());
    }
    certify_signed_weights("weighted_crossprod_dense", weights, left.nrows())?;
    Ok(fast_xt_diag_y(left, weights, right))
}

/// The diagonal of `Xᵀ·diag(weights)·X`.
pub(super) fn dense_diag_gram(x: &Array2<f64>, weights: ArrayView1<'_, f64>) -> Array1<f64> {
    par_deterministic_block_fold(
        x.nrows(),
        |rows: Range<usize>| {
            let mut diag = Array1::<f64>::zeros(x.ncols());
            for i in rows {
                let w = weights[i];
                if w != 0.0 {
                    Zip::from(&mut diag)
                        .and(x.row(i))
                        .for_each(|d, &v| *d += w * v * v);
                }
            }
            diag
        },
        |mut left, right| {
            left += &right;
            left
        },
    )
    .unwrap_or_else(|| Array1::zeros(x.ncols()))
}

/// `Xᵀ·diag(weights)·X` over sparse rows whose columns ascend.
pub(super) fn sparse_xt_diag_x(
    x: &SparseRowMat<usize, f64>,
    weights: ArrayView1<'_, f64>,
) -> Array2<f64> {
    let p = x.ncols();
    let row_nnz = x.val().len() / x.nrows().max(1);
    let upper = sum_sparse_rows(x, weights, row_nnz * row_nnz, p * p, |acc, cols, vals, w| {
        for (k, (&a, &va)) in cols.iter().zip(vals).enumerate() {
            let wa = w * va;
            let row = &mut acc[a * p..(a + 1) * p];
            for (&b, &vb) in cols[k..].iter().zip(&vals[k..]) {
                row[b] += wa * vb;
            }
        }
    });
    let mut gram = Array2::from_shape_vec((p, p), upper).expect("the accumulator has p² cells");
    for i in 0..p {
        for j in 0..i {
            gram[[i, j]] = gram[[j, i]];
        }
    }
    gram
}

/// The diagonal of `Xᵀ·diag(weights)·X` over sparse rows.
pub(super) fn sparse_diag_gram(
    x: &SparseRowMat<usize, f64>,
    weights: ArrayView1<'_, f64>,
) -> Array1<f64> {
    let row_nnz = x.val().len() / x.nrows().max(1);
    sum_sparse_rows(x, weights, row_nnz, x.ncols(), |acc, cols, vals, w| {
        for (&j, &v) in cols.iter().zip(vals) {
            acc[j] += w * v * v;
        }
    })
    .into()
}

/// Sum `add_row(acc, columns, values, weight)` over the rows of nonzero weight
/// into `cells` accumulators. The chunks and the tree that combines them follow
/// from the shape alone.
fn sum_sparse_rows(
    x: &SparseRowMat<usize, f64>,
    weights: ArrayView1<'_, f64>,
    row_work: usize,
    cells: usize,
    add_row: impl Fn(&mut [f64], &[usize], &[f64], f64) + Sync,
) -> Vec<f64> {
    let n = x.nrows();
    let (row_ptr, col_idx, vals) = (x.symbolic().row_ptr(), x.symbolic().col_idx(), x.val());
    let sum_rows = |rows: Range<usize>| {
        let mut acc = vec![0.0_f64; cells];
        for i in rows {
            let entries = row_ptr[i]..row_ptr[i + 1];
            if weights[i] != 0.0 {
                add_row(&mut acc, &col_idx[entries.clone()], &vals[entries], weights[i]);
            }
        }
        acc
    };
    let Some(chunk_rows) =
        row_reduction_chunk_rows(n, row_work.max(1), cells, SPARSE_ROW_PARALLEL_MIN_FLOPS)
    else {
        return sum_rows(0..n);
    };
    par_deterministic_block_fold_by_work(
        row_reduction_chunk_count(n, chunk_rows),
        chunk_rows,
        |chunks: Range<usize>| sum_rows(chunks.start * chunk_rows..(chunks.end * chunk_rows).min(n)),
        |mut left: Vec<f64>, right| {
            for (l, r) in left.iter_mut().zip(right) {
                *l += r;
            }
            left
        },
    )
    .unwrap_or_else(|| vec![0.0; cells])
}

fn sparse_pass_is_parallel(x: &SparseColMat<usize, f64>) -> bool {
    x.val().len() >= SPARSE_ROW_PARALLEL_MIN_FLOPS && !in_nested_parallel_region()
}

/// `X·v`. Each task reads its rows out of every column, so no row-major copy of
/// the design is needed.
pub(super) fn sparse_matvec(x: &SparseColMat<usize, f64>, v: &Array1<f64>) -> Array1<f64> {
    let (col_ptr, row_idx, vals) = (x.symbolic().col_ptr(), x.symbolic().row_idx(), x.val());
    let mut out = vec![0.0_f64; x.nrows()];
    let fill = |start: usize, part: &mut [f64]| {
        for col in 0..x.ncols() {
            let first = col_ptr[col];
            let rows = &row_idx[first..col_ptr[col + 1]];
            let lo = rows.partition_point(|&row| row < start);
            let hi = rows.partition_point(|&row| row < start + part.len());
            for (&row, &value) in rows[lo..hi].iter().zip(&vals[first + lo..first + hi]) {
                part[row - start] += value * v[col];
            }
        }
    };
    if sparse_pass_is_parallel(x) {
        out.par_chunks_mut(SPARSE_MATVEC_CHUNK_ROWS)
            .enumerate()
            .for_each(|(chunk, part)| fill(chunk * SPARSE_MATVEC_CHUNK_ROWS, part));
    } else {
        fill(0, &mut out);
    }
    out.into()
}

/// `Xᵀ·r` for the row vector `r(i)`, one task per column.
pub(super) fn sparse_transpose_matvec(
    x: &SparseColMat<usize, f64>,
    r: impl Fn(usize) -> f64 + Sync,
) -> Array1<f64> {
    let (col_ptr, row_idx, vals) = (x.symbolic().col_ptr(), x.symbolic().row_idx(), x.val());
    let column = |col: usize| {
        let entries = col_ptr[col]..col_ptr[col + 1];
        row_idx[entries.clone()]
            .iter()
            .zip(&vals[entries])
            .fold(0.0_f64, |sum, (&row, &value)| sum + value * r(row))
    };
    let out: Vec<f64> = if sparse_pass_is_parallel(x) {
        (0..x.ncols()).into_par_iter().map(column).collect()
    } else {
        (0..x.ncols()).map(column).collect()
    };
    out.into()
}

pub(super) fn streaming_sparse_csc_xt_diag_x(
    col_ptr: &[usize],
    row_idx: &[usize],
    vals: &[f64],
    n: usize,
    p: usize,
    weights: ArrayView1<'_, f64>,
    out: &mut Array2<f64>,
) {
    if n == 0 || p == 0 {
        return;
    }

    let chunk_rows = dense_materialization_chunk_rows(n, p);
    let par = crate::faer_ndarray::matmul_parallelism(p, p, n);
    let mut x_chunk = Array2::<f64>::zeros((chunk_rows, p).f());
    let mut wx_chunk = Array2::<f64>::zeros((chunk_rows, p).f());

    {
        let mut out_view = array2_to_matmut(out);

        for start in (0..n).step_by(chunk_rows) {
            let rows = (n - start).min(chunk_rows);
            {
                let mut x_slice = x_chunk.slice_mut(s![0..rows, ..]);
                let mut wx_slice = wx_chunk.slice_mut(s![0..rows, ..]);
                x_slice.fill(0.0);
                wx_slice.fill(0.0);
                let end = start + rows;
                for col in 0..p {
                    let col_start = col_ptr[col];
                    let col_end = col_ptr[col + 1];
                    let rows_for_col = &row_idx[col_start..col_end];
                    let local_start = rows_for_col.partition_point(|&row| row < start);
                    let local_end = rows_for_col.partition_point(|&row| row < end);
                    for local_ptr in local_start..local_end {
                        let ptr = col_start + local_ptr;
                        let row = row_idx[ptr];
                        let local = row - start;
                        let wi = weights[row];
                        let value = vals[ptr];
                        x_slice[[local, col]] += value;
                        wx_slice[[local, col]] += wi * value;
                    }
                }
            }
            let x_slice = x_chunk.slice(s![0..rows, ..]);
            let wx_slice = wx_chunk.slice(s![0..rows, ..]);
            let x_view = FaerArrayView::new(&x_slice);
            let wx_view = FaerArrayView::new(&wx_slice);
            matmul(
                out_view.as_mut(),
                Accum::Add,
                x_view.as_ref().transpose(),
                wx_view.as_ref(),
                1.0,
                par,
            );
        }
    }
}

//! Row kernels: `XᵀWX`, its diagonal and matrix-vector products over dense and
//! sparse rows. Weights may be signed. No result depends on the thread count.

use crate::faer_ndarray::{
    fast_xt_diag_x_with_parallelism, fast_xt_diag_y, in_nested_parallel_region, pool_parallelism,
    stream_weighted_crossprod_into,
};
use crate::pairwise_reduce::{par_deterministic_block_fold, par_deterministic_block_fold_by_work};
use crate::parallel::{row_reduction_chunk_count, row_reduction_chunk_rows};
use super::MatrixError;
use super::materialize::dense_materialization_chunk_rows;
use super::sparse_design::SparseDesignMatrix;
use super::weights::FiniteSignedWeightsView;
use faer::Accum;
use faer::sparse::{SparseColMat, SparseRowMat};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis, Zip, s};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use std::ops::Range;

/// Multiply-adds below which a pass over sparse rows stays on the calling thread.
pub(super) const SPARSE_ROW_PARALLEL_MIN_FLOPS: usize = 100_000;

/// Rows of a matrix that one task takes a product over sparse rows from.
const SPARSE_PRODUCT_CHUNK_ROWS: usize = 512;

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
    let upper = sum_sparse_rows(x, row_nnz * row_nnz, p * p, |acc, i, cols, vals| {
        let w = weights[i];
        if w == 0.0 {
            return;
        }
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
    sum_sparse_rows(x, row_nnz, x.ncols(), |acc, i, cols, vals| {
        for (&j, &v) in cols.iter().zip(vals) {
            acc[j] += weights[i] * v * v;
        }
    })
    .into()
}

/// `Xᵀ·diag(weights)·B` over sparse rows.
pub(super) fn sparse_xt_diag_y(
    x: &SparseRowMat<usize, f64>,
    weights: ArrayView1<'_, f64>,
    b: ArrayView2<'_, f64>,
) -> Array2<f64> {
    let (p, m) = (x.ncols(), b.ncols());
    let row_nnz = x.val().len() / x.nrows().max(1);
    let cells = sum_sparse_rows(x, row_nnz * m, p * m, |acc, i, cols, vals| {
        for (&j, &v) in cols.iter().zip(vals) {
            ArrayViewMut1::from(&mut acc[j * m..(j + 1) * m]).scaled_add(weights[i] * v, &b.row(i));
        }
    });
    Array2::from_shape_vec((p, m), cells).expect("the accumulator has p·m cells")
}

/// `target −= X·B` over sparse rows.
pub(super) fn subtract_sparse_product(
    target: &mut Array2<f64>,
    x: &SparseRowMat<usize, f64>,
    b: ArrayView2<'_, f64>,
) {
    let (row_ptr, col_idx, vals) = (x.symbolic().row_ptr(), x.symbolic().col_idx(), x.val());
    target
        .axis_chunks_iter_mut(Axis(0), SPARSE_PRODUCT_CHUNK_ROWS)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk, mut rows)| {
            for (within, mut row) in rows.rows_mut().into_iter().enumerate() {
                let i = chunk * SPARSE_PRODUCT_CHUNK_ROWS + within;
                for entry in row_ptr[i]..row_ptr[i + 1] {
                    row.scaled_add(-vals[entry], &b.row(col_idx[entry]));
                }
            }
        });
}

/// Sum `add_row(acc, row, columns, values)` over the rows into `cells`
/// accumulators. The chunks and the tree that combines them follow from the
/// shape alone.
fn sum_sparse_rows(
    x: &SparseRowMat<usize, f64>,
    row_work: usize,
    cells: usize,
    add_row: impl Fn(&mut [f64], usize, &[usize], &[f64]) + Sync,
) -> Vec<f64> {
    let n = x.nrows();
    let (row_ptr, col_idx, vals) = (x.symbolic().row_ptr(), x.symbolic().col_idx(), x.val());
    let sum_rows = |rows: Range<usize>| {
        let mut acc = vec![0.0_f64; cells];
        for i in rows {
            let entries = row_ptr[i]..row_ptr[i + 1];
            add_row(&mut acc, i, &col_idx[entries.clone()], &vals[entries]);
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
    // Every task searches every column for its rows, which pays only while it
    // finds several entries there.
    let searches = x.nrows().div_ceil(SPARSE_MATVEC_CHUNK_ROWS) * x.ncols();
    if sparse_pass_is_parallel(x) && vals.len() >= 8 * searches {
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

/// `Xᵀ·diag(w)·X` of a sparse-stored design whose Gram matrix fills in, or `None`
/// for one that is worth accumulating entry by entry.
///
/// A radial basis stores a nonzero in nearly every column of every row, where
/// GEMM over dense rows wins. A B-spline or banded basis keeps four to six per
/// row, which costs about 25 times fewer multiply-adds than the dense product.
/// The dense copy is kept while the process-wide memory governor admits it;
/// otherwise its rows are formed a chunk at a time.
pub(super) fn filled_sparse_gram(
    x: &SparseDesignMatrix,
    weights: &Array1<f64>,
) -> Option<Array2<f64>> {
    let (n, p) = (x.nrows(), x.ncols());
    if n > 0 && 4 * (x.val().len() / n) < p {
        return None;
    }
    Some(match x.try_to_dense_governed("sparse design Gram") {
        Ok(dense) => fast_xt_diag_x_with_parallelism(&**dense, weights, pool_parallelism()),
        Err(_) => streamed_sparse_gram(x, weights),
    })
}

/// `Xᵀ·diag(w)·X` with one chunk of dense rows in memory at a time.
pub(super) fn streamed_sparse_gram(x: &SparseColMat<usize, f64>, weights: &Array1<f64>) -> Array2<f64> {
    let (n, p) = (x.nrows(), x.ncols());
    let (col_ptr, row_idx, vals) = (x.symbolic().col_ptr(), x.symbolic().row_idx(), x.val());
    let chunk_rows = dense_materialization_chunk_rows(n, p);
    let mut out = Array2::<f64>::zeros((p, p));
    let mut chunk = Array2::<f64>::zeros((chunk_rows, p));
    for start in (0..n).step_by(chunk_rows) {
        let end = (start + chunk_rows).min(n);
        chunk.fill(0.0);
        for col in 0..p {
            let entries = col_ptr[col]..col_ptr[col + 1];
            let rows = &row_idx[entries.clone()];
            let within = rows.partition_point(|&row| row < start)..rows.partition_point(|&row| row < end);
            for (&row, &value) in rows[within.clone()].iter().zip(&vals[entries][within]) {
                chunk[[row - start, col]] += value;
            }
        }
        stream_weighted_crossprod_into(
            &chunk.slice(s![..end - start, ..]),
            &weights.slice(s![start..end]),
            &mut out,
            Accum::Add,
            pool_parallelism(),
        );
    }
    out
}

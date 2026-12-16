//! `Xᵀ·diag(w)·X` of a sparse-stored design, kept as its upper triangle in CSC.

use super::gram::SPARSE_ROW_PARALLEL_MIN_FLOPS;
use crate::pairwise_reduce::par_deterministic_block_fold_by_work;
use crate::parallel::{row_reduction_chunk_count, row_reduction_chunk_rows};
use faer::sparse::{SparseColMat, SparseRowMat, SymbolicSparseColMat};
use ndarray::Array1;
use std::ops::Range;

/// Consecutive rows of one column, all stored, from `slot` on.
struct Run {
    rows: Range<usize>,
    slot: usize,
}

/// The entries of `XᵀWX` on and above the diagonal that some row of `X` reaches,
/// whatever the weights are.
///
/// A column is a few runs of consecutive rows: one for a banded basis, one or two
/// for a factor next to a dense block. An entry inside a run is found by a
/// subtraction.
pub(super) struct GramPattern {
    symbolic: SymbolicSparseColMat<usize>,
    /// Column `c` is `runs[run_ptr[c]..run_ptr[c + 1]]`.
    run_ptr: Vec<usize>,
    runs: Vec<Run>,
}

impl GramPattern {
    /// `rows` is `x` by rows.
    pub(super) fn new(x: &SparseColMat<usize, f64>, rows: &SparseRowMat<usize, f64>) -> Self {
        let p = x.ncols();
        let (x_col_ptr, x_row_idx) = (x.symbolic().col_ptr(), x.symbolic().row_idx());
        let (row_ptr, col_idx) = (rows.symbolic().row_ptr(), rows.symbolic().col_idx());
        let (mut col_ptr, mut run_ptr) = (vec![0], vec![0]);
        let (mut row_idx, mut runs) = (Vec::new(), Vec::<Run>::new());
        let mut last_seen_in = vec![usize::MAX; p];
        for col in 0..p {
            let start = row_idx.len();
            for &i in &x_row_idx[x_col_ptr[col]..x_col_ptr[col + 1]] {
                for &other in &col_idx[row_ptr[i]..row_ptr[i + 1]] {
                    if other > col {
                        break;
                    }
                    if last_seen_in[other] != col {
                        last_seen_in[other] = col;
                        row_idx.push(other);
                    }
                }
                if row_idx.len() - start == col + 1 {
                    break;
                }
            }
            row_idx[start..].sort_unstable();
            for slot in start..row_idx.len() {
                let row = row_idx[slot];
                match runs.last_mut() {
                    Some(run) if slot > start && run.rows.end == row => run.rows.end += 1,
                    _ => runs.push(Run { rows: row..row + 1, slot }),
                }
            }
            col_ptr.push(row_idx.len());
            run_ptr.push(runs.len());
        }
        Self {
            symbolic: SymbolicSparseColMat::new_checked(p, p, col_ptr, None, row_idx),
            run_ptr,
            runs,
        }
    }

    pub(super) fn symbolic(&self) -> &SymbolicSparseColMat<usize> {
        &self.symbolic
    }

    /// `Xᵀ·diag(weights)·X` for the design this pattern was made from.
    ///
    /// The row chunks follow from the shape alone and their sums combine over a
    /// fixed pairwise tree, so the bits are the same at every pool width.
    pub(super) fn weighted_gram(
        &self,
        rows: &SparseRowMat<usize, f64>,
        weights: &Array1<f64>,
    ) -> SparseColMat<usize, f64> {
        let (n, stored) = (rows.nrows(), self.symbolic.row_idx().len());
        let (row_ptr, col_idx) = (rows.symbolic().row_ptr(), rows.symbolic().col_idx());
        let sum_over = |chunk: Range<usize>| {
            let mut sums = vec![0.0; stored];
            for i in chunk {
                let weight = weights[i];
                if weight == 0.0 {
                    continue;
                }
                let entries = row_ptr[i]..row_ptr[i + 1];
                let (cols, values) = (&col_idx[entries.clone()], &rows.val()[entries]);
                for (last, (&col, &value)) in cols.iter().zip(values).enumerate() {
                    let mut runs = &self.runs[self.run_ptr[col]..self.run_ptr[col + 1]];
                    let mut run = &runs[0];
                    let scaled = weight * value;
                    for (&row, &other) in cols[..=last].iter().zip(values) {
                        if row >= run.rows.end {
                            runs = &runs[1..];
                            if row >= runs[0].rows.end {
                                runs = &runs[runs.partition_point(|run| run.rows.end <= row)..];
                            }
                            run = &runs[0];
                        }
                        sums[run.slot + (row - run.rows.start)] += scaled * other;
                    }
                }
            }
            sums
        };
        let per_row = rows.val().len().checked_div(n).unwrap_or(0);
        let sums = row_reduction_chunk_rows(
            n,
            per_row.saturating_mul(per_row),
            stored,
            SPARSE_ROW_PARALLEL_MIN_FLOPS,
        )
        .and_then(|chunk_rows| {
            par_deterministic_block_fold_by_work(
                row_reduction_chunk_count(n, chunk_rows),
                chunk_rows,
                |chunks| sum_over(chunks.start * chunk_rows..(chunks.end * chunk_rows).min(n)),
                |mut sums, part| {
                    for (sum, value) in sums.iter_mut().zip(part) {
                        *sum += value;
                    }
                    sums
                },
            )
        })
        .unwrap_or_else(|| sum_over(0..n));
        SparseColMat::new(self.symbolic.clone(), sums)
    }
}

#[cfg(test)]
mod tests {
    use crate::matrix::SparseDesignMatrix;
    use faer::sparse::{SparseColMat, Triplet};
    use ndarray::{Array1, Array2};

    /// The columns of row `i` in column orders that give a column one run, a run
    /// that ends it, a run behind a long gap and many short runs, and that leave
    /// some columns empty.
    const ROWS: [(&str, fn(usize) -> Vec<usize>); 5] = [
        ("banded", |i| (i * 7 % 37..i * 7 % 37 + 4).collect()),
        ("factor last", |i| vec![0, 1, 2, 3 + i * i % 37]),
        ("factor first", |i| vec![i * i % 37, 37, 38, 39]),
        ("crossed factors", |i| vec![i % 19, 19 + i / 19 * 5 % 21]),
        ("every other column", |i| vec![2 * (i % 10), 20 + 2 * (i % 7)]),
    ];

    /// The stored entries are the ones some row reaches, and each is the sum over
    /// the rows, with weights of both signs and zero, in one task and in several,
    /// to the bit at every pool width.
    #[test]
    fn weighted_gram_is_the_sum_over_the_rows_on_the_structural_pattern() {
        let p = 40;
        for (name, cols_of) in ROWS {
            for n in [1, 60, 40_000] {
                let value = |i: usize, col: usize| 0.25 * ((i * 13 + col * 7) % 11) as f64 - 1.1;
                let weights = Array1::from_shape_fn(n, |i| (i % 7) as f64 - 3.0);
                let triplets: Vec<_> = (0..n)
                    .flat_map(|i| cols_of(i).into_iter().map(move |col| (i, col)))
                    .map(|(i, col)| Triplet::new(i, col, value(i, col)))
                    .collect();
                let mut expected = Array2::<f64>::zeros((p, p));
                let mut magnitude = Array2::<f64>::zeros((p, p));
                let mut reached = Array2::from_elem((p, p), false);
                for i in 0..n {
                    for &col in &cols_of(i) {
                        for row in cols_of(i).into_iter().filter(|&row| row <= col) {
                            let term = weights[i] * value(i, col) * value(i, row);
                            expected[[row, col]] += term;
                            magnitude[[row, col]] += term.abs();
                            reached[[row, col]] = true;
                        }
                    }
                }
                let design = SparseDesignMatrix::new(
                    SparseColMat::try_new_from_triplets(n, p, &triplets).expect("design"),
                );
                let [gram, wide] = [1, 4].map(|width| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(width)
                        .build()
                        .expect("pool")
                        .install(|| design.xt_diag_x_upper(&weights).expect("Gram matrix"))
                });
                let bits = |gram: &SparseColMat<usize, f64>| -> Vec<u64> {
                    gram.val().iter().map(|value| value.to_bits()).collect()
                };
                assert_eq!(bits(&gram), bits(&wide), "{name}, n = {n}");

                let (symbolic, values) = gram.parts();
                for col in 0..p {
                    let stored = symbolic.col_ptr()[col]..symbolic.col_ptr()[col + 1];
                    let rows: Vec<usize> = (0..p).filter(|&row| reached[[row, col]]).collect();
                    assert_eq!(symbolic.row_idx()[stored.clone()], rows, "{name}, n = {n}, {col}");
                    for (&row, &value) in rows.iter().zip(&values[stored]) {
                        let band = 4.0 * n as f64 * f64::EPSILON * magnitude[[row, col]];
                        assert!(
                            (value - expected[[row, col]]).abs() <= band,
                            "{name}, n = {n}, [{row}, {col}]: {value} for {}",
                            expected[[row, col]]
                        );
                    }
                }
            }
        }
    }
}

//! The triangle of the weighted rows, which every factorization of `H = XᵀWX + S_λ` starts from.
//!
//! `H` is not formed for it. A sum is rounded at its largest entry, which moves `log|H|` by
//! `O(ε·κ(H))`, and the search drives `κ(H)` to whatever `λ_max/λ_min` it needs. On
//! `y ~ s(pc1, k=5) + s(pc2, k=5)` for a yes/no response the largest eigenvalue was 6.2e11 and the
//! smallest 0.163, so `log|H|` scattered by 6.6e-4 between evaluations at one point, 15 times the
//! decrease the line search had to see, and the fit was refused at its minimum (#2644). A rounding of
//! the rows moves it by `O(ε·√κ(H))`, 9e-10 there.
//!
//! Subtracting `S_λ` from `H` does not bring `XᵀWX` back, for its digits went when `H` was formed.

use gam_linalg::faer_ndarray::householder_r;
use gam_linalg::matrix::{DesignMatrix, SparseDesignMatrix};
use gam_linalg::pairwise_reduce::{
    deterministic_try_block_fold_by_work, par_deterministic_try_block_fold_by_work,
};
use gam_runtime::resource::MemoryGovernor;
use gam_terms::construction::CanonicalPenalty;
use ndarray::{Array1, Array2, ArrayView1, ArrayViewMut2, ShapeBuilder, s};
use std::collections::BTreeSet;

/// The rows of a design with `p` columns that `weighted_row_root` factors at a time.
fn row_block(p: usize) -> usize {
    (4 * p).max(1024)
}

/// How far the rounding of the root's data rows can move `log|H|`.
///
/// Each Householder QR of an `m × p` block moves column `j` by at most `γ_(mp)·‖b_j‖` (Higham,
/// Theorem 19.4), and the tree of `weighted_row_root` applies one to a block of rows and one to
/// `2p` rows on each level above, on `p` columns or fewer. To first order
/// `Δ log|H| = 2·tr(B⁺ΔB)`. Row `j` of `B⁺` has the length `(H⁻¹)_jj^½`, given as `spread`, so that
/// is at most `2γ·Σ_j ‖b_j‖·(H⁻¹)_jj^½`, whatever the columns' units.
pub(crate) fn rows_logdet_error(
    column_norms: &Array1<f64>,
    source_rows: usize,
    spread: &Array1<f64>,
) -> f64 {
    let p = column_norms.len();
    let block = row_block(p);
    let levels = source_rows.div_ceil(block).next_power_of_two().ilog2() as usize;
    let growth = gam_math::roundoff::accumulation_growth(
        source_rows.min(block).max(1) * p + levels * 2 * p * p,
    );
    2.0 * growth * column_norms.dot(spread)
}

fn ascending(columns: impl Iterator<Item = usize>) -> Vec<usize> {
    columns.collect::<BTreeSet<_>>().into_iter().collect()
}

/// The rows of a sparse design, those with the same rarest column together: they share most of
/// their other columns too, as the rows of one group or of one stretch of a spline do.
fn rows_by_rarest_column(design: &SparseDesignMatrix) -> Vec<usize> {
    let stored = |column: usize| design.symbolic().col_range(column).len();
    let mut rows: Vec<usize> = (0..design.nrows()).collect();
    rows.sort_by_cached_key(|&row| {
        design.stored_row(row).0.iter().copied().min_by_key(|&column| stored(column))
    });
    rows
}

/// The triangular factor of some rows on the columns they touch, and the squared lengths of all
/// columns.
struct RowFactor {
    columns: Vec<usize>,
    upper: Array2<f64>,
    column_sq: Array1<f64>,
}

impl RowFactor {
    /// Writes the factor into the zeros `out`, whose columns are `columns`.
    fn write_on(&self, columns: &[usize], mut out: ArrayViewMut2<'_, f64>) {
        for (&column, values) in self.columns.iter().zip(self.upper.columns()) {
            out.column_mut(columns.partition_point(|&other| other < column)).assign(&values);
        }
    }
}

/// The triangular factor of `√W·X`, or of `√W·[X z]` with a response `z`, and the squared lengths
/// of its columns.
///
/// Each block of rows is factored by itself, and the factors are combined in pairs
/// (`R ← qr([R_a; R_b])`) on a tree that depends on the number of rows alone. So the design is read
/// in pieces, the blocks run in parallel as far as `governor` has the memory for them, and the
/// triangle depends neither on the threads nor on the memory. The rows of a sparse design are taken
/// in the order of their rarest columns and factored on the columns they touch.
///
/// It is not a root of the formed `XᵀWX`, whose entries are rounded at `γ_n·‖x_i‖‖x_j‖`. A design with
/// nearly collinear columns, like a Matérn basis at a length scale beyond the data's range, has
/// curvature far below that. In one with 300 rows and 14 columns the six smallest eigenvalues were
/// rounding, and `½tr(H⁻¹∂H/∂ψ)` read 105.4 where the criterion's own difference was 20.7. Here
/// `R = Qᵀ(√W·X + ΔB)` with `‖Δb_j‖ ≤ γ·‖b_j‖`.
pub(crate) fn weighted_row_root(
    design: &DesignMatrix,
    weights: ArrayView1<'_, f64>,
    response: Option<ArrayView1<'_, f64>>,
    governor: &MemoryGovernor,
) -> Result<(Array2<f64>, Array1<f64>), String> {
    let n = design.nrows();
    let of_design = design.ncols();
    let p = of_design + usize::from(response.is_some());
    if weights.len() != n || response.is_some_and(|z| z.len() != n) {
        return Err(format!("{} weights against {n} design rows", weights.len()));
    }
    if weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
        return Err("the weights are not all finite and non-negative, so √W·X does not exist".to_string());
    }
    // The block's size is a memory choice, not a numerical one: every step of the tree is the
    // same backward-stable QR.
    let block_rows = row_block(p);
    let sparse = design.as_sparse().map(|sparse| (sparse, rows_by_rarest_column(sparse)));
    let factor_blocks = |blocks: std::ops::Range<usize>| -> Result<RowFactor, String> {
        let range = blocks.start * block_rows..(blocks.end * block_rows).min(n);
        let (rows, mut columns, mut block) = match &sparse {
            Some((design, order)) => {
                let rows = order[range].to_vec();
                let stored = rows.iter().flat_map(|&row| design.stored_row(row).0);
                let columns = ascending(stored.copied());
                let width = columns.len() + p - of_design;
                let mut block = Array2::zeros((rows.len(), width).f());
                for (mut out, &row) in block.rows_mut().into_iter().zip(&rows) {
                    let (stored, values) = design.stored_row(row);
                    for (&column, &value) in stored.iter().zip(values) {
                        out[columns.partition_point(|&other| other < column)] = value;
                    }
                }
                (rows, columns, block)
            }
            None => {
                let read = design.try_row_chunk(range.clone()).map_err(|e| {
                    format!("reading design rows {range:?} for the data root failed: {e}")
                })?;
                let mut block = Array2::zeros((read.nrows(), p).f());
                block.slice_mut(s![.., ..of_design]).assign(&read);
                (range.collect(), (0..of_design).collect(), block)
            }
        };
        if let Some(z) = response {
            block.column_mut(columns.len()).assign(&z.select(ndarray::Axis(0), &rows));
            columns.push(of_design);
        }
        let mut column_sq = Array1::<f64>::zeros(p);
        for (mut values, &row) in block.rows_mut().into_iter().zip(&rows) {
            values *= weights[row].sqrt();
            for (&column, v) in columns.iter().zip(&values) {
                column_sq[column] += v * v;
            }
        }
        Ok(RowFactor { columns, upper: householder_r(block), column_sq })
    };
    let combine = |first: RowFactor, second: RowFactor| {
        let columns = ascending(first.columns.iter().chain(&second.columns).copied());
        let above = first.upper.nrows();
        let mut stacked = Array2::zeros((above + second.upper.nrows(), columns.len()).f());
        first.write_on(&columns, stacked.slice_mut(s![..above, ..]));
        second.write_on(&columns, stacked.slice_mut(s![above.., ..]));
        let column_sq = first.column_sq + second.column_sq;
        Ok(RowFactor { columns, upper: householder_r(stacked), column_sq })
    };
    // A design is streamed because it may not fit, so the blocks that run side by side are
    // reserved. That happens once and before the fold: a leaf that waited for memory inside it
    // could hold up the very work it waits for. A running leaf holds its block twice while it
    // lays the rows out as columns, once after that. A finished root waits for its sibling: at
    // most one per block, and at most the tree's depth of them per running leaf. If the
    // reservation is refused, the same tree runs on this thread, one block at a time.
    let blocks = n.div_ceil(block_rows);
    let running = rayon::current_num_threads().min(blocks);
    let depth = blocks.next_power_of_two().ilog2() as usize + 1;
    let waiting = blocks.min(running * depth);
    let held_rows = 2 * running * block_rows + waiting * p;
    let reservation = (running > 1)
        .then(|| governor.try_reserve_dense_f64(held_rows, p, "data root row blocks"))
        .and_then(Result::ok);
    let folded = if reservation.is_some() {
        par_deterministic_try_block_fold_by_work(blocks, block_rows, factor_blocks, combine)
    } else {
        deterministic_try_block_fold_by_work(blocks, block_rows, factor_blocks, combine)
    }?;
    let Some(factor) = folded else {
        return Ok((Array2::zeros((0, p)), Array1::zeros(p)));
    };
    let every: Vec<usize> = (0..p).collect();
    let mut upper = Array2::zeros((factor.upper.nrows(), p));
    factor.write_on(&every, upper.view_mut());
    Ok((upper, factor.column_sq))
}

/// The upper triangular `T` with `TᵀT = XᵀWX + Σ_k λ_k S_k`, from the rows of the design and of
/// the penalties. The formed sum rounds away what the rows say about nearly collinear columns.
pub(crate) fn hessian_triangle(
    design: &DesignMatrix,
    weights: ArrayView1<'_, f64>,
    penalties: &[CanonicalPenalty],
    lambdas: &[f64],
) -> Result<Array2<f64>, String> {
    let (triangle, _) = weighted_row_root(design, weights, None, MemoryGovernor::global())?;
    let mut rows: Vec<Array1<f64>> = triangle.rows().into_iter().map(|row| row.to_owned()).collect();
    for (penalty, &lambda) in penalties.iter().zip(lambdas) {
        for penalized in penalty.root.rows() {
            let mut row = Array1::zeros(design.ncols());
            row.slice_mut(s![penalty.col_range.clone()]).assign(&(&penalized * lambda.sqrt()));
            rows.push(row);
        }
    }
    // A penalty at its limit is longer than the data by many digits. With the longest rows first,
    // the reflections don't mix its rounding into the data.
    rows.sort_by(|a, b| b.dot(b).total_cmp(&a.dot(a)));
    let mut stacked = Array2::zeros((rows.len(), design.ncols()).f());
    for (mut target, row) in stacked.rows_mut().into_iter().zip(&rows) {
        target.assign(row);
    }
    Ok(householder_r(stacked))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::faer_ndarray::FaerSvd;

    /// A design of many row blocks gets the same bits on one thread as on four, also when the
    /// memory for four blocks at once is refused. Its triangle carries every singular value to
    /// `ε·σ_max`: the curvature of the weak directions, 14 decades below the largest, is under
    /// the rounding of the formed product, so only the rows can show it.
    #[test]
    fn the_triangle_of_many_blocks_keeps_the_weak_directions_on_any_thread_count() {
        let (n, singular) = (9_000usize, [4.0_f64, 1.0, 3e-3, 2e-6, 4e-7]);
        let p = singular.len();
        // Cosines of distinct frequencies are orthogonal over the midpoints, of rows and of columns.
        let cosine = |i: usize, frequency: usize, count: usize| {
            let angle = std::f64::consts::PI * frequency as f64 * (i as f64 + 0.5) / count as f64;
            let size: f64 = if frequency == 0 { 1.0 } else { 2.0 };
            angle.cos() * (size / count as f64).sqrt()
        };
        let weights = Array1::from_shape_fn(n, |i| 0.25 + (i % 7) as f64);
        let rows = Array2::from_shape_fn((n, p), |(i, j)| {
            (0..p).map(|m| cosine(i, m + 1, n) * singular[m] * cosine(j, m, p)).sum::<f64>()
                / weights[i].sqrt()
        });
        let design = DesignMatrix::from(rows);
        let triangle_on = |threads: usize, governor: &MemoryGovernor| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a thread pool")
                .install(|| weighted_row_root(&design, weights.view(), None, governor))
                .expect("the triangle")
        };
        let (triangle, column_sq) = triangle_on(1, MemoryGovernor::global());
        assert_eq!(triangle.nrows(), p);
        let ample = MemoryGovernor::with_budget_bytes(1 << 30);
        for governor in [&ample, &MemoryGovernor::with_budget_bytes(1)] {
            let (other, other_sq) = triangle_on(4, governor);
            assert_eq!(triangle, other);
            assert_eq!(column_sq, other_sq);
        }

        let (_, got, _) = triangle.svd(false, false).expect("the singular values");
        for (got, expected) in got.iter().zip(singular) {
            assert!(
                (got - expected).abs() <= 64.0 * f64::EPSILON * singular[0],
                "singular value {got:e} against {expected:e}"
            );
        }
        for (j, square) in column_sq.iter().enumerate() {
            let expected = (0..p).map(|m| (singular[m] * cosine(j, m, p)).powi(2)).sum::<f64>();
            assert!((square - expected).abs() <= 2e-13 * expected, "column {j}: {square:e}");
        }
    }

    /// Groups with a line each beside a common line, a column that no row touches and a block of
    /// rows that touch no column: the factor has the products of the dense one.
    #[test]
    fn a_sparse_design_has_the_row_root_of_its_dense_twin() {
        let (n, untouched, groups) = (6_100usize, 1_100usize, 20usize);
        let p = 2 * groups + 3;
        let mut dense = Array2::<f64>::zeros((n, p));
        for i in untouched..n {
            let (group, x) = ((i * 7) % groups, (i as f64 * 0.618).fract() - 0.5);
            for (column, value) in [(0, 1.0), (1, x), (3 + 2 * group, 1.0), (4 + 2 * group, x)] {
                dense[[i, column]] = value;
            }
        }
        let triplets: Vec<_> = dense
            .indexed_iter()
            .filter(|(_, value)| **value != 0.0)
            .map(|((row, column), &value)| faer::sparse::Triplet::new(row, column, value))
            .collect();
        let sparse = faer::sparse::SparseColMat::try_new_from_triplets(n, p, &triplets)
            .expect("the sparse design");
        let weights = Array1::from_shape_fn(n, |i| 0.25 + (i % 7) as f64);
        let response = Array1::from_shape_fn(n, |i| (i as f64 * 0.37).sin());
        let sparse = DesignMatrix::Sparse(SparseDesignMatrix::new(sparse));
        let dense = DesignMatrix::from(dense);
        for response in [None, Some(response.view())] {
            let root = |design| {
                weighted_row_root(design, weights.view(), response, MemoryGovernor::global())
                    .expect("the row root")
            };
            let ((got, got_sq), (expected, expected_sq)) = (root(&sparse), root(&dense));
            for ((i, j), &value) in got.indexed_iter() {
                assert!(j >= i || value == 0.0, "({i}, {j}) below the diagonal: {value:e}");
            }
            let (products, twin) = (got.t().dot(&got), expected.t().dot(&expected));
            assert_eq!(products.dim(), twin.dim());
            for ((i, j), value) in products.indexed_iter() {
                let size = (expected_sq[i] * expected_sq[j]).sqrt();
                assert!((value - twin[[i, j]]).abs() <= 1e-13 * size, "({i}, {j}): {value:e}");
            }
            for (got, expected) in got_sq.iter().zip(&expected_sq) {
                assert!((got - expected).abs() <= 1e-13 * expected, "{got:e} against {expected:e}");
            }
        }
    }
}

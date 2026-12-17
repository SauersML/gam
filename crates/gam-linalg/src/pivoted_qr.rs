//! Column-pivoted Householder QR in blocks.
//!
//! A pivoted factorization that updates every remaining column after each reflection runs at the
//! speed of memory. Here the order of the pivots comes first, from a pivoted Cholesky factorization
//! of `AᵀA`, and the reflections are then formed and applied in blocks, as matrix products. The
//! order needs few digits; `Q` and `R` come from the columns of `A` itself.
//!
//! `AᵀA` tells columns apart only down to the root of the rounding. Where that is reached, it is
//! formed again from the rows and columns that are left.
//!
//! The words don't depend on the number of threads.

use crate::faer_ndarray::{
    FaerArrayView, array2_to_matmut, decomposition_parallelism, fast_ata, pool_parallelism,
    reflector_basis, scale_for_householder, upper_trapezoid,
};
use dyn_stack::{MemBuffer, MemStack};
use faer::linalg::matmul::matmul;
use faer::linalg::qr::no_pivoting::factor::{qr_in_place, qr_in_place_scratch};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::prelude::ReborrowMut;
use faer::{Accum, Mat, MatMut};
use ndarray::{Array2, Axis, s};

/// Columns that are factored before the rest is updated.
const BLOCK: usize = 64;

/// `A P = Q R`.
pub(crate) struct PivotedQr {
    rows: usize,
    blocks: Vec<Reflections>,
    /// Upper trapezoidal, `min(m, n) × n`.
    pub(crate) r: Mat<f64>,
    /// Column `j` of `A P` is column `order[j]` of `A`.
    pub(crate) order: Vec<usize>,
}

/// `H = I − V T⁻¹ Vᵀ` on the rows from `first` on.
struct Reflections {
    first: usize,
    v: Mat<f64>,
    t: Mat<f64>,
}

impl Reflections {
    /// `target ← H target`, or `Hᵀ target`, for the rows from `first` on.
    fn apply(&self, transposed: bool, mut target: MatMut<'_, f64>) {
        let par = pool_parallelism();
        let mut shares = Mat::<f64>::zeros(self.v.ncols(), target.ncols());
        matmul(shares.as_mut(), Accum::Replace, self.v.transpose(), target.as_ref(), 1.0, par);
        if transposed {
            solve_lower_triangular_in_place(
                self.t.transpose(),
                shares.as_mut(),
                decomposition_parallelism(),
            );
        } else {
            solve_upper_triangular_in_place(
                self.t.as_ref(),
                shares.as_mut(),
                decomposition_parallelism(),
            );
        }
        matmul(target.rb_mut(), Accum::Add, self.v.as_ref(), shares.as_ref(), -1.0, par);
    }
}

impl PivotedQr {
    /// Overwrites `a`; column-major storage is the fast one.
    pub(crate) fn new(mut a: Array2<f64>) -> Self {
        let (m, n) = a.dim();
        let exponent = scale_for_householder(array2_to_matmut(&mut a));
        let rounding = (m + n) as f64 * f64::EPSILON;
        let mut order: Vec<usize> = (0..n).collect();
        let mut blocks = Vec::new();
        let mut first = 0;
        while first < m.min(n) {
            let gram = fast_ata(&a.slice(s![first.., first..]));
            let picked = longest_first(gram, m.min(n) - first, rounding);
            if picked.is_empty() {
                break;
            }
            bring_forward(&mut a, &mut order, first, &picked);
            let end = first + picked.len();
            while first < end {
                let width = BLOCK.min(end - first);
                let (mut panel, right) = array2_to_matmut(&mut a)
                    .submatrix_mut(first, first, m - first, n - first)
                    .split_at_col_mut(width);
                let mut t = Mat::<f64>::zeros(width, width);
                let par = decomposition_parallelism();
                qr_in_place(
                    panel.rb_mut(),
                    t.as_mut(),
                    par,
                    MemStack::new(&mut MemBuffer::new(qr_in_place_scratch::<f64>(
                        m - first,
                        width,
                        width,
                        par,
                        Default::default(),
                    ))),
                    Default::default(),
                );
                let block = Reflections { first, v: reflector_basis(panel.as_ref()), t };
                block.apply(true, right);
                blocks.push(block);
                first += width;
            }
        }
        let r = upper_trapezoid(FaerArrayView::new(&a).as_ref(), exponent);
        Self { rows: m, blocks, r, order }
    }

    /// `target ← Qᵀ target`.
    pub(crate) fn apply_transpose(&self, mut target: MatMut<'_, f64>) {
        for block in &self.blocks {
            let below = self.rows - block.first;
            block.apply(true, target.rb_mut().subrows_mut(block.first, below));
        }
    }

    /// The first `rank` columns of `Q`.
    pub(crate) fn range(&self, rank: usize) -> Mat<f64> {
        let mut range = Mat::<f64>::identity(self.rows, rank);
        for block in self.blocks.iter().rev().filter(|block| block.first < rank) {
            let first = block.first;
            let below =
                range.as_mut().submatrix_mut(first, first, self.rows - first, rank - first);
            block.apply(false, below);
        }
        range
    }
}

/// Moves the columns `first + picked[..]` to `first..`, the others behind them.
fn bring_forward(a: &mut Array2<f64>, order: &mut [usize], first: usize, picked: &[usize]) {
    let mut waits = vec![true; order.len() - first];
    for &column in picked {
        waits[column] = false;
    }
    let mut columns = picked.to_vec();
    columns.extend((0..waits.len()).filter(|&column| waits[column]));
    let moved = a.slice(s![.., first..]).select(Axis(1), &columns);
    a.slice_mut(s![.., first..]).assign(&moved);
    let names: Vec<usize> = columns.iter().map(|&column| order[first + column]).collect();
    order[first..].copy_from_slice(&names);
}

/// The columns of `A` in the order in which each is the longest once the ones before it are
/// projected out, at most `limit`, from `gram = AᵀA`. `rounding` times the square of its length is
/// what `gram` and its factorization leave open about a column. The list ends where that could be
/// more than a quarter of what the longest one has left.
fn longest_first(mut gram: Array2<f64>, limit: usize, rounding: f64) -> Vec<usize> {
    let mut names: Vec<usize> = (0..gram.nrows()).collect();
    let mut whole = gram.diag().to_vec();
    let mut left = whole.clone();
    let mut order = Vec::new();
    while order.len() < limit {
        let mut factor: Vec<Vec<f64>> = Vec::new();
        let mut waiting: Vec<usize> = (0..names.len()).collect();
        while factor.len() < BLOCK && order.len() < limit {
            let open = rounding * waiting.iter().map(|&at| whole[at]).fold(0.0, f64::max);
            let longest = (0..waiting.len())
                .max_by(|&one, &other| left[waiting[one]].total_cmp(&left[waiting[other]]))
                .filter(|&place| left[waiting[place]] > 4.0 * open);
            let Some(place) = longest else {
                return order;
            };
            let next = waiting.swap_remove(place);
            let pivot = left[next].sqrt();
            let mut column = gram.row(next).to_vec();
            for earlier in &factor {
                let share = earlier[next];
                for (value, before) in column.iter_mut().zip(earlier) {
                    *value -= share * before;
                }
            }
            for (value, rest) in column.iter_mut().zip(&mut left) {
                *value /= pivot;
                *rest -= *value * *value;
            }
            order.push(names[next]);
            factor.push(column);
        }
        let factor = Array2::from_shape_fn((factor.len(), waiting.len()), |(row, at)| {
            factor[row][waiting[at]]
        });
        gram = Array2::from_shape_fn((waiting.len(), waiting.len()), |(one, other)| {
            gram[[waiting[one], waiting[other]]]
        });
        let factor = FaerArrayView::new(&factor);
        matmul(
            array2_to_matmut(&mut gram),
            Accum::Add,
            factor.as_ref().transpose(),
            factor.as_ref(),
            -1.0,
            pool_parallelism(),
        );
        names = waiting.iter().map(|&at| names[at]).collect();
        whole = waiting.iter().map(|&at| whole[at]).collect();
        left = waiting.iter().map(|&at| left[at]).collect();
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, ShapeBuilder};

    /// 400 rows of three weights, longest first, in 150 columns. The last column is the sum of the
    /// first two, and the heavy rows touch 60 columns and have rank 40.
    fn rows_of_three_weights() -> Array2<f64> {
        let mut state = 0x9E37_79B9_u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let mut a = Array2::from_shape_simple_fn((400, 150), &mut draw);
        a.slice_mut(s![..40, 60..]).fill(0.0);
        a.slice_mut(s![..40, ..]).mapv_inplace(|value| 1e9 * value);
        a.slice_mut(s![300.., ..]).mapv_inplace(|value| 1e-5 * value);
        let sum = &a.column(0) + &a.column(1);
        a.column_mut(149).assign(&sum);
        let lengths = a.map_axis(Axis(1), |row| row.dot(&row).sqrt());
        let mut order: Vec<usize> = (0..400).collect();
        order.sort_by(|&one, &other| lengths[other].total_cmp(&lengths[one]));
        Array2::from_shape_fn((400, 150).f(), |(i, j)| a[[order[i], j]])
    }

    /// Every row comes back to rounding of its own length, and no pivot is much shorter than the
    /// longest column left, although the heavy rows' squares bury the others in `AᵀA`.
    #[test]
    fn rows_of_every_weight_come_back_and_each_pivot_is_among_the_longest() {
        let a = rows_of_three_weights();
        let (m, n) = a.dim();
        let qr = PivotedQr::new(a.clone());
        let range = qr.range(n);
        let product = &range * &qr.r;
        for i in 0..m {
            let length = a.row(i).dot(&a.row(i)).sqrt();
            let miss: Array1<f64> =
                (0..n).map(|j| product[(i, j)] - a[[i, qr.order[j]]]).collect();
            let miss = miss.dot(&miss).sqrt();
            assert!(miss <= 1e-12 * length, "row {i} of length {length:e} is off by {miss:e}");
        }
        let gram = range.transpose() * &range;
        for i in 0..n {
            for j in 0..n {
                let wanted = f64::from(u8::from(i == j));
                assert!((gram[(i, j)] - wanted).abs() < 1e-13, "columns {i} and {j} of Q");
            }
        }
        for k in 0..n - 1 {
            let pivot = qr.r[(k, k)].powi(2);
            for j in k + 1..n {
                let left: f64 = (k..=j).map(|i| qr.r[(i, j)].powi(2)).sum();
                assert!(3.0 * left <= 5.0 * pivot, "pivot {k}: {pivot:e} beside {left:e}");
            }
        }
        let last = qr.r[(n - 1, n - 1)].abs() / qr.r[(n - 2, n - 2)].abs();
        assert!(last < 1e-9, "the dependent column is left with {last:e} of the last pivot");
    }

    /// `Qᵀ` takes the pivoted columns to `R`, and the words are the same on every pool.
    #[test]
    fn the_transpose_gives_r_and_the_words_are_the_same_on_every_pool() {
        let a = rows_of_three_weights();
        let n = a.ncols();
        let on_threads = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("pool");
            pool.install(|| {
                let qr = PivotedQr::new(a.clone());
                let mut turned = Mat::<f64>::from_fn(a.nrows(), n, |i, j| a[[i, qr.order[j]]]);
                qr.apply_transpose(turned.as_mut());
                (qr.range(n), qr.r, qr.order, turned)
            })
        };
        let one = on_threads(1);
        for j in 0..n {
            for i in 0..a.nrows() {
                let wanted = if i < n { one.1[(i, j)] } else { 0.0 };
                assert!((one.3[(i, j)] - wanted).abs() <= 1e-5, "entry {i}, {j} of R");
            }
        }
        for threads in [4, 24] {
            assert!(one == on_threads(threads), "other words on {threads} threads");
        }
    }
}

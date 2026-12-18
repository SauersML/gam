//! Grams of run-stored rows in two words, which keep what one word rounds away.
//!
//! The Gram of a spline design reads the few functions that are not zero in a row, where a QR
//! of its rows works on all columns. In one word it has lost every curvature below `u` times
//! the largest, and a QR keeps curvature down to `u²`. So does a Gram whose entries are
//! unevaluated sums `high + low`. Its Cholesky factor stands in for the triangle of the rows,
//! and its products with a soft direction are small because the curvature is.

use super::{
    RUN, Run, RunRows, SPARSE_ROW_PARALLEL_MIN_FLOPS, SparseFactorDesign, gram_row_work,
};
use crate::faer_ndarray::{fast_ab, householder_r};
use crate::pairwise_reduce::{par_deterministic_block_fold, par_deterministic_block_fold_by_work};
use crate::parallel::{row_reduction_chunk_count, row_reduction_chunk_rows};
use crate::products::two_sum;
use gam_math::roundoff::{UNIT_ROUNDOFF, accumulation_growth};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ShapeBuilder, s};
use rayon::prelude::*;
use std::ops::Range;

/// `high + low`, where `high` is the sum rounded to one word.
type Words = (f64, f64);

/// The operations of one step in two words, against the one fused multiply-add of a step in a
/// matrix product.
const STEP_WORK: usize = 16;

/// Rows of a product that are formed side by side, so that they share each row they read.
const PRODUCT_ROWS: usize = 16;

/// `high + low` as [`Words`], for `|low| ≤ |high|` or `high = 0`.
#[inline(always)]
fn renormalized(high: f64, low: f64) -> Words {
    let sum = high + low;
    (sum, low - (sum - high))
}

/// `sum + high + low`, within `5u²` of the sizes that go in, for `|low| ≤ u·|high|`.
#[inline(always)]
fn add(sum: Words, high: f64, low: f64) -> Words {
    let (next, lost) = two_sum(sum.0, high);
    renormalized(next, sum.1 + (lost + low))
}

/// `sum + a·b`.
#[inline(always)]
fn add_product(sum: Words, a: Words, b: Words) -> Words {
    let product = a.0 * b.0;
    let lost = a.0.mul_add(b.0, -product);
    add(sum, product, lost + (a.0 * b.1 + a.1 * b.0))
}

/// `sum + a·b` for factors of one word, whose product two words hold exactly.
#[inline(always)]
fn add_exact_product(sum: Words, a: f64, b: f64) -> Words {
    let product = a * b;
    add(sum, product, a.mul_add(b, -product))
}

/// `out += a·x` on one run.
#[inline(always)]
fn add_run(high: &mut [f64], low: &mut [f64], a: f64, x: &Run) {
    let (mut sum, mut rest) = ([0.0; RUN], [0.0; RUN]);
    sum.copy_from_slice(high);
    rest.copy_from_slice(low);
    for lane in 0..RUN {
        (sum[lane], rest[lane]) = add_exact_product((sum[lane], rest[lane]), a, x[lane]);
    }
    high.copy_from_slice(&sum);
    low.copy_from_slice(&rest);
}

/// `out += a·x`.
#[inline(always)]
fn add_multiple(high: &mut [f64], low: &mut [f64], a: Words, x: (&[f64], &[f64])) {
    let entries = high.iter_mut().zip(low.iter_mut());
    for ((high, low), (&x_high, &x_low)) in entries.zip(x.0.iter().zip(x.1)) {
        (*high, *low) = add_product((*high, *low), a, (x_high, x_low));
    }
}

/// A row-major matrix of [`Words`].
struct WordMatrix {
    columns: usize,
    high: Vec<f64>,
    low: Vec<f64>,
}

impl WordMatrix {
    fn zeros(rows: usize, columns: usize) -> Self {
        Self { columns, high: vec![0.0; rows * columns], low: vec![0.0; rows * columns] }
    }

    #[inline(always)]
    fn at(&self, row: usize, column: usize) -> Words {
        let index = row * self.columns + column;
        (self.high[index], self.low[index])
    }

    fn plus(mut self, other: &Self) -> Self {
        let entries = self.high.iter_mut().zip(&mut self.low);
        for ((high, low), (&other_high, &other_low)) in
            entries.zip(other.high.iter().zip(&other.low))
        {
            (*high, *low) = add((*high, *low), other_high, other_low);
        }
        self
    }

    fn transposed(&self) -> Self {
        let rows = self.high.len() / self.columns;
        let mut out = Self::zeros(self.columns, rows);
        for row in 0..rows {
            for column in 0..self.columns {
                let index = column * rows + row;
                (out.high[index], out.low[index]) = self.at(row, column);
            }
        }
        out
    }

    /// `Mᵀ·self`.
    fn under(&self, m: &Array2<f64>) -> Self {
        let mut out = Self::zeros(m.ncols(), self.columns);
        let tile = PRODUCT_ROWS * self.columns;
        out.high
            .par_chunks_mut(tile)
            .zip(out.low.par_chunks_mut(tile))
            .enumerate()
            .for_each(|(index, (high, low))| {
                self.add_under(m, index * PRODUCT_ROWS, high, low);
            });
        out
    }

    /// The rows of [`Self::under`] from `first` on.
    #[inline(always)]
    fn add_under_body(&self, m: &Array2<f64>, first: usize, high: &mut [f64], low: &mut [f64]) {
        let columns = self.columns;
        let read = self.high.chunks_exact(columns).zip(self.low.chunks_exact(columns));
        for (row, x) in read.enumerate() {
            let lines = high.chunks_exact_mut(columns).zip(low.chunks_exact_mut(columns));
            for (line, (high, low)) in lines.enumerate() {
                add_multiple(high, low, (m[[row, first + line]], 0.0), x);
            }
        }
    }

    /// `R` with `RᵀR = G` for this Gram `G`, by Cholesky steps on its first `pivots` columns, and
    /// what they leave of the last column's square.
    ///
    /// Each step takes the column that has kept the largest share of its square. The steps end
    /// where every share is at most `rounding`: what is left is a rounding of `G`, whose root
    /// would be a direction out of nothing. A column that is not zero has a square of one or more.
    #[inline(always)]
    fn root_body(&self, pivots: usize, rounding: f64) -> (Array2<f64>, f64) {
        let columns = self.columns;
        let mut order: Vec<usize> = (0..columns).collect();
        let mut left: Vec<Words> = order.iter().map(|&column| self.at(column, column)).collect();
        let mut upper = Self::zeros(pivots, columns);
        let mut rank = 0;
        while rank < pivots {
            let share = |place: usize| {
                let column = order[place];
                left[place].0 / self.at(column, column).0.max(1.0)
            };
            let largest = (rank..pivots).max_by(|&a, &b| share(a).total_cmp(&share(b)));
            let Some(next) = largest.filter(|&place| share(place) > rounding) else { break };
            order.swap(rank, next);
            left.swap(rank, next);
            let own = rank * columns;
            for row in (0..own).step_by(columns) {
                upper.high.swap(row + rank, row + next);
                upper.low.swap(row + rank, row + next);
            }
            let (above_high, high) = upper.high.split_at_mut(own);
            let (above_low, low) = upper.low.split_at_mut(own);
            let (high, low) = (&mut high[..columns], &mut low[..columns]);
            for place in rank + 1..columns {
                (high[place], low[place]) = self.at(order[rank], order[place]);
            }
            for row in (0..own).step_by(columns) {
                let factor = (-above_high[row + rank], -above_low[row + rank]);
                let rest = row + rank + 1..row + columns;
                let read = (&above_high[rest.clone()], &above_low[rest]);
                add_multiple(&mut high[rank + 1..], &mut low[rank + 1..], factor, read);
            }
            // One Newton step each takes the root and its inverse to two words.
            let root = left[rank].0.sqrt();
            let missing = add_exact_product(left[rank], -root, root).0;
            let root = renormalized(root, missing / (2.0 * root));
            let inverse = root.0.recip();
            let missing = add_product((1.0, 0.0), (-root.0, -root.1), (inverse, 0.0)).0;
            let inverse = renormalized(inverse, missing * inverse);
            (high[rank], low[rank]) = root;
            for place in rank + 1..columns {
                let entry = add_product((0.0, 0.0), (high[place], low[place]), inverse);
                (high[place], low[place]) = entry;
                left[place] = add_product(left[place], (-entry.0, -entry.1), entry);
            }
            rank += 1;
        }
        let mut root = Array2::<f64>::zeros((rank, columns));
        for (row, mut out) in root.rows_mut().into_iter().enumerate() {
            for place in row..columns {
                out[order[place]] = upper.high[row * columns + place];
            }
        }
        (root, left.last().map_or(0.0, |&(square, _)| square.max(0.0)))
    }

    row_kernel!(add_under, add_under_wide, add_under_body,
        (m: &Array2<f64>, first: usize, high: &mut [f64], low: &mut [f64]));
    row_kernel!(root, root_wide, root_body, (pivots: usize, rounding: f64) -> (Array2<f64>, f64));
}

impl RunRows {
    /// For every column of `√w·[S z]` the power of two that brings its largest entry into
    /// `[1, 2)`, so that no square leaves the range of a word.
    fn units(&self, weights: &[f64], response: Option<&[f64]>) -> Vec<f64> {
        const EXPONENT: u64 = f64::INFINITY.to_bits();
        let columns = self.q + usize::from(response.is_some());
        let largest = par_deterministic_block_fold(
            self.n,
            |rows| {
                let mut largest = vec![0.0_f64; columns];
                for row in rows.filter(|&row| weights[row] != 0.0) {
                    let root = weights[row].sqrt();
                    for (start, run) in self.row(row) {
                        for (largest, value) in largest[start..start + RUN].iter_mut().zip(run) {
                            *largest = largest.max((root * value).abs());
                        }
                    }
                    if let Some(z) = response {
                        largest[self.q] = largest[self.q].max((root * z[row]).abs());
                    }
                }
                largest
            },
            |mut largest, other| {
                for (largest, other) in largest.iter_mut().zip(other) {
                    *largest = largest.max(other);
                }
                largest
            },
        )
        .unwrap_or_else(|| vec![0.0; columns]);
        let unit = |largest: f64| {
            f64::from_bits(largest.max(f64::MIN_POSITIVE).to_bits() & EXPONENT).recip()
        };
        largest.into_iter().map(unit).collect()
    }

    /// Accumulate the half Gram `U` of `rows`, with `[S z]ᵀ·diag(w)·[S z] = U + Uᵀ` in the
    /// columns' `units`: each pair of distinct runs once, and each run with itself at half weight.
    #[inline(always)]
    fn word_gram_rows_body(
        &self,
        weights: &[f64],
        response: Option<&[f64]>,
        units: &[f64],
        rows: Range<usize>,
        half: &mut WordMatrix,
    ) {
        let (q, columns) = (self.q, half.columns);
        let mut scaled = vec![[0.0; RUN]; self.runs_per_row];
        for row in rows {
            let weight = weights[row];
            if weight == 0.0 {
                continue;
            }
            let (root, sign) = (weight.abs().sqrt(), 1.0_f64.copysign(weight));
            for ((start, run), scaled) in self.row(row).zip(&mut scaled) {
                for lane in 0..RUN {
                    scaled[lane] = root * run[lane] * units[start + lane];
                }
            }
            let z = response.map(|z| root * z[row] * units[q]);
            let starts = &self.starts[row * self.runs_per_row..][..self.runs_per_row];
            for (a, (&own, run)) in starts.iter().zip(&scaled).enumerate() {
                for (lane, &value) in run.iter().enumerate() {
                    if value == 0.0 {
                        continue;
                    }
                    let left = sign * value;
                    let line = (own as usize + lane) * columns;
                    let high = &mut half.high[line..line + columns];
                    let low = &mut half.low[line..line + columns];
                    let at = own as usize;
                    add_run(&mut high[at..at + RUN], &mut low[at..at + RUN], 0.5 * left, run);
                    for (&start, other) in starts.iter().zip(&scaled).skip(a + 1) {
                        let at = start as usize;
                        add_run(&mut high[at..at + RUN], &mut low[at..at + RUN], left, other);
                    }
                    if let Some(z) = z {
                        (high[q], low[q]) = add_exact_product((high[q], low[q]), left, z);
                    }
                }
            }
            if let Some(z) = z {
                let last = q * columns + q;
                let sum = (half.high[last], half.low[last]);
                (half.high[last], half.low[last]) = add_exact_product(sum, 0.5 * sign * z, z);
            }
        }
    }

    row_kernel!(word_gram_rows, word_gram_rows_wide, word_gram_rows_body,
        (weights: &[f64], response: Option<&[f64]>, units: &[f64], rows: Range<usize>,
            half: &mut WordMatrix));

    /// `[S z]ᵀ·diag(w)·[S z]` in the columns' `units`, and a bound on its rounding, relative to the
    /// lengths of the two columns of an entry when no weight is negative.
    fn word_gram(
        &self,
        weights: &[f64],
        response: Option<&[f64]>,
        units: &[f64],
    ) -> (WordMatrix, f64) {
        let columns = self.q + usize::from(response.is_some());
        let work = STEP_WORK * gram_row_work(self.runs_per_row);
        let cells = 2 * columns * columns;
        let block_rows =
            row_reduction_chunk_rows(self.n, work, cells, SPARSE_ROW_PARALLEL_MIN_FLOPS)
                .unwrap_or(self.n.max(1));
        let blocks = row_reduction_chunk_count(self.n, block_rows);
        let half = par_deterministic_block_fold_by_work(
            blocks,
            block_rows,
            |blocks| {
                let mut half = WordMatrix::zeros(columns, columns);
                let rows = blocks.start * block_rows..(blocks.end * block_rows).min(self.n);
                self.word_gram_rows(weights, response, units, rows, &mut half);
                half
            },
            |half, other| half.plus(&other),
        )
        .unwrap_or_else(|| WordMatrix::zeros(columns, columns));
        // An entry takes at most four steps from a row of its block, for runs can overlap, one
        // from each level of the tree above and one here. A pivot of the root takes one from each
        // column besides.
        let levels = blocks.next_power_of_two().ilog2() as usize;
        let steps = 4 * block_rows + levels + 1 + columns;
        let transposed = half.transposed();
        (half.plus(&transposed), accumulation_growth(8 * steps) * UNIT_ROUNDOFF)
    }
}

impl SparseFactorDesign {
    /// The triangle of `√W·X`, or of `√W·[X z]` with a response `z`, for weights that are not
    /// negative: what a QR of the rows gives, with a rounding relative to each column's length.
    /// Directions of `X` below that rounding are zero rows without a share of the response.
    pub fn weighted_row_root(
        &self,
        weights: ArrayView1<'_, f64>,
        response: Option<ArrayView1<'_, f64>>,
    ) -> Result<Array2<f64>, String> {
        let (q, p) = self.transform.dim();
        let (weights, response) = (weights.to_vec(), response.map(|z| z.to_vec()));
        let units = self.rows.units(&weights, response.as_deref());
        let (gram, rounding) = self.rows.word_gram(&weights, response.as_deref(), &units);
        if let Some(column) = (0..gram.columns).find(|&j| !gram.at(j, j).0.is_finite()) {
            return Err(format!("the weighted rows are not finite in stored column {column}"));
        }
        let (mut root, unreachable) = gram.root(q, rounding);
        for (mut column, unit) in root.columns_mut().into_iter().zip(&units) {
            column /= *unit;
        }
        let rank = root.nrows();
        let columns = p + gram.columns - q;
        let mut stacked = Array2::<f64>::zeros((rank.max(columns), columns).f());
        let of_design = fast_ab(&root.slice(s![.., ..q]), &self.transform);
        stacked.slice_mut(s![..rank, ..p]).assign(&of_design);
        if response.is_some() {
            stacked.slice_mut(s![..rank, p]).assign(&root.column(q));
        }
        let mut upper = householder_r(stacked);
        if response.is_some() {
            // Added after the QR, which may move it up into the row of a direction `X` lacks.
            upper[[p, p]] = upper[[p, p]].hypot(unreachable.sqrt() / units[q]);
        }
        Ok(upper)
    }

    /// `(XF)ᵀ·diag(w)·XF` for weights of either sign, or `None` where the product of the rows of
    /// `XF`, which are known, costs less.
    ///
    /// A direction of `F` in which `X` is small gets a curvature that is small: the Gram's terms
    /// cancel in two words.
    pub fn projected_gram(
        &self,
        weights: &Array1<f64>,
        factor: ArrayView2<'_, f64>,
    ) -> Option<Array2<f64>> {
        let (n, q, k) = (self.rows.n, self.rows.q, factor.ncols());
        let steps = n * gram_row_work(self.rows.runs_per_row) + q * k * (q + k);
        if 2 * STEP_WORK * steps >= n * k * k {
            return None;
        }
        let raw = self.transformed(factor);
        let (gram, _) = self.rows.word_gram(&weights.to_vec(), None, &vec![1.0; q]);
        let projected = gram.under(&raw).transposed().under(&raw);
        Some(Array2::from_shape_fn((k, k), |(i, j)| {
            0.5 * (projected.at(i, j).0 + projected.at(j, i).0)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{banded, collection, matrix, noise};
    use super::super::{DenseDesignMatrix, DenseDesignOperator, DesignMatrix, SparseFactor};
    use super::*;
    use crate::faer_ndarray::FaerSvd;
    use ndarray::{Axis, concatenate};
    use std::sync::Arc;

    fn on_threads<T: Send>(threads: usize, run: impl FnOnce() -> T + Send) -> T {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.expect("a thread pool").install(run)
    }

    fn singular_values(a: &Array2<f64>) -> Array1<f64> {
        a.svd(false, false).expect("the singular values").1
    }

    fn written_out(design: &SparseFactorDesign) -> Array2<f64> {
        DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(design.clone()))).to_dense()
    }

    /// `√w·[X z]`.
    fn weighted_rows(x: &Array2<f64>, w: &Array1<f64>, z: &Array1<f64>) -> Array2<f64> {
        let z = z.view().insert_axis(Axis(1));
        let rows = concatenate(Axis(1), &[x.view(), z]).expect("a column beside the design");
        rows * &w.mapv(f64::sqrt).insert_axis(Axis(1))
    }

    /// `X` whose last column is its first one but for a part of size `1e-9`: its smallest curvature
    /// is `1e-18` of the largest, below the rounding of a Gram in one word.
    fn nearly_dependent(n: usize) -> SparseFactorDesign {
        let (q, p) = (40, 39);
        let mut transform = matrix(q, p, 8);
        let last = &transform.column(0) + &(matrix(q, 1, 21).column(0).to_owned() * 1e-9);
        transform.column_mut(p - 1).assign(&last);
        let factor = SparseFactor::sparse(&banded(n, q, 6)).then(&transform);
        SparseFactorDesign::from_factor(factor).expect("a cheaper Gram")
    }

    /// Rows with weight zero may hold anything, and the units of the response do not matter.
    #[test]
    fn the_root_has_the_weak_directions_and_the_residual_of_a_qr_of_the_rows() {
        let n = 20_000;
        let design = nearly_dependent(n);
        let x = written_out(&design);
        let p = x.ncols();
        let mut weights = Array1::from_shape_fn(n, |i| noise(i + 3).abs());
        weights[7] = 0.0;
        let mut z = Array1::from_shape_fn(n, |i| noise(i + 11));
        let rows = weighted_rows(&x, &weights, &z);
        z[7] = f64::NAN;
        let root = |z: &Array1<f64>| {
            design.weighted_row_root(weights.view(), Some(z.view())).expect("a root")
        };
        let upper = on_threads(1, || root(&z));
        assert_eq!(upper, on_threads(4, || root(&z)));
        assert_eq!(upper.dim(), (p + 1, p + 1));

        let expected = householder_r(rows);
        let (got, wanted) = (upper.slice(s![.., ..p]), expected.slice(s![.., ..p]));
        let (got, wanted) = (singular_values(&got.to_owned()), singular_values(&wanted.to_owned()));
        assert!(wanted[p - 1] < 1e-7 * wanted[0], "{wanted}");
        for (got, wanted_one) in got.iter().zip(&wanted) {
            assert!((got - wanted_one).abs() <= 1e-13 * wanted[0], "{got:e}, not {wanted_one:e}");
        }
        // Each way rounds the rows once, which turns the weakest direction by this much.
        let turned = f64::EPSILON * wanted[0] / wanted[p - 1];
        let (rho, wanted) = (upper[[p, p]].abs(), expected[[p, p]].abs());
        assert!((rho - wanted).abs() <= turned * wanted, "{rho}, not {wanted}: {turned:e}");
        let far = root(&(&z * 1e200));
        assert!((far[[p, p]].abs() / 1e200 - rho).abs() <= 1e-12 * rho, "{:e}", far[[p, p]]);
    }

    /// Ones beside functions that add up to one: the root has a direction less than columns, as the
    /// triangle of a QR has, and the response keeps all of its residual.
    #[test]
    fn a_basis_with_dependent_columns_has_its_own_rank() {
        let (n, q) = (3_000, 30);
        let mut basis = DesignMatrix::Sparse(banded(n, q, 2)).to_dense().mapv(f64::abs);
        for mut row in basis.rows_mut() {
            let sum = row.sum();
            row /= sum;
        }
        let entries = basis.indexed_iter().filter(|(_, value)| **value != 0.0);
        let entries: Vec<_> = entries
            .map(|((row, column), &value)| faer::sparse::Triplet::new(row, column, value))
            .collect();
        let sparse = faer::sparse::SparseColMat::try_new_from_triplets(n, q, &entries)
            .expect("the basis by its nonzeros");
        let sparse = SparseFactor::sparse(&crate::matrix::SparseDesignMatrix::new(sparse));
        let factor = SparseFactor::beside(vec![SparseFactor::ones(n), sparse]);
        let factor = factor.then(&matrix(q + 1, q + 1, 8));
        let design = SparseFactorDesign::from_factor(factor).expect("a cheaper Gram");
        let x = written_out(&design);
        let weights = Array1::from_shape_fn(n, |i| noise(i + 3).abs());
        let z = Array1::from_shape_fn(n, |i| noise(i + 11));
        let p = x.ncols();
        let upper = design.weighted_row_root(weights.view(), Some(z.view())).expect("a root");
        let expected = householder_r(weighted_rows(&x, &weights, &z));
        for upper in [&upper, &expected] {
            let found = singular_values(&upper.slice(s![.., ..p]).to_owned());
            let rank = found.iter().filter(|&&value| value > 1e-12 * found[0]).count();
            assert_eq!(rank, p - 1, "{found}");
        }
        // The residual of a fit on the functions alone.
        let fitted = householder_r(weighted_rows(&basis, &weights, &z));
        let (rho, wanted) = (upper[[p, p]].abs(), fitted[[q, q]].abs());
        assert!((rho - wanted).abs() <= 1e-12 * wanted, "{rho}, not {wanted}");
    }

    #[test]
    fn products_with_weights_of_either_sign_match_the_dense_rows() {
        let n = 40_000;
        let design = nearly_dependent(n);
        let p = design.transform.ncols();
        let mut factor = matrix(p, p, 41);
        factor.column_mut(4).fill(0.0);
        (factor[[0, 4]], factor[[p - 1, 4]]) = (1.0, -1.0);
        let weights = Array1::from_shape_fn(n, |i| noise(i + 3));
        let x = written_out(&design);
        let xf = x.dot(&factor);
        let weighted = &xf * &weights.view().insert_axis(Axis(1));
        let wanted = xf.t().dot(&weighted);
        let length = |j: usize| xf.column(j).dot(&xf.column(j)).sqrt();
        let projected = || design.projected_gram(&weights, factor.view()).expect("a cheaper Gram");
        let got = on_threads(1, projected);
        assert_eq!(got, on_threads(4, projected));
        assert!(length(4) < 1e-7 * length(0), "{:e}", length(4));
        for ((i, j), value) in got.indexed_iter() {
            // The rows of the soft direction are themselves rounded, at `1e-16` against `1e-9`.
            let error = (value - wanted[[i, j]]).abs() / (length(i) * length(j));
            assert!(error <= 1e-5, "({i}, {j}): {value:e}, not {:e}", wanted[[i, j]]);
        }

        let few = matrix(p, 3, 5);
        let wanted = x.t().dot(&(x.dot(&few) * &weights.view().insert_axis(Axis(1))));
        for (got, wanted) in design.normal_product(&weights, few.view()).iter().zip(&wanted) {
            assert!((got - wanted).abs() <= 1e-10 * n as f64, "{got} instead of {wanted}");
        }
        assert!(design.projected_gram(&weights, few.view()).is_none());
    }

    /// The rows of `S` are reached through every operator that only turns the coefficients.
    #[test]
    fn a_turned_design_gives_its_rows_too() {
        let design = collection(900).with_sparse_factor();
        assert!(design.sparse_rows().is_some());
        let turn = Arc::new(matrix(design.ncols(), 9, 23));
        let x = design.to_dense().dot(&*turn);
        let turned = crate::matrix::ReparamOperator::new(design, turn);
        let rows = turned.sparse_rows().expect("the rows of the design it turns");
        let factor = matrix(9, 5, 2);
        let wanted = x.dot(&factor).map_axis(Axis(1), |row| row.dot(&row));
        for (got, wanted) in rows.row_energies(factor.view()).iter().zip(&wanted) {
            assert!((got - wanted).abs() <= 1e-10 * wanted.max(1.0), "{got} instead of {wanted}");
        }
        assert!(DesignMatrix::from(x).sparse_rows().is_none());
    }
}

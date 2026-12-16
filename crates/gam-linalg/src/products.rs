//! Dense products: `A·v`, `Aᵀ·v`, `A·B`, `A·Bᵀ`, `Aᵀ·B` and `Aᵀ·diag(w)·B`.
//!
//! A matrix-vector product of a row-major matrix runs on the row kernels below,
//! everything else on faer's GEMM. A product that sums over many rows is split
//! into row blocks that depend on its shape alone, so its words are the same at
//! every thread count.

use crate::faer_ndarray::{
    FaerArrayView, FaerColView, array1_to_col_matmut, array2_to_matmut, in_nested_parallel_region,
    pool_parallelism,
};
use crate::gpu_hook::gpu_dispatch;
use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use faer::{Accum, MatRef, Par};
use ndarray::{
    Array1, Array2, ArrayBase, ArrayView1, ArrayView2, ArrayViewMut1, Axis, Data, Ix1, Ix2, s,
};
use rayon::prelude::*;
use std::ops::Range;

/// Whether an `m×n` product over a common axis of `k` is worth faer's setup
/// cost; below this ndarray's own product is faster.
const fn should_use_faer_matmul(m: usize, n: usize, k: usize) -> bool {
    const MIN_DIM: usize = 32;
    const MIN_FLOP_SCALE: usize = 64 * 64;
    (m >= MIN_DIM || n >= MIN_DIM || k >= MIN_DIM)
        && m.saturating_mul(n).saturating_mul(k) >= MIN_FLOP_SCALE
}

/// Multiply-adds below which a product runs sequentially: the parallel split
/// costs more than it saves.
const PAR_MIN_FLOP_SCALE: usize = 2_000_000;

/// The degree for an `m×n` GEMM over a common axis of `k`, by total work, so a
/// tall and narrow product still runs in parallel. Sequential inside a parallel
/// row region ([`pool_parallelism`]).
#[inline]
pub fn matmul_parallelism(m: usize, n: usize, k: usize) -> Par {
    const PAR_MIN_LONG_DIM: usize = 256;
    let flop_scale = m.saturating_mul(n).saturating_mul(k);
    if flop_scale >= PAR_MIN_FLOP_SCALE && m.max(n).max(k) >= PAR_MIN_LONG_DIM {
        pool_parallelism()
    } else {
        Par::Seq
    }
}

// ── Row kernels ─────────────────────────────────────────────────────────────
//
// `f64::mul_add` is an instruction only in code compiled with the `fma` target
// feature. The portable x86_64 baseline has none, so a plain build called the
// runtime `fma` for every product: 28% of the cycles of a Gaussian fit with
// n = 50,000 and p = 93. Each kernel is therefore compiled twice, and the CPU
// picks. The two give the same words, because an FMA is an FMA either way and
// the lanes keep their order.

/// Independent accumulators of a dot product: enough to keep two 256-bit FMA
/// pipelines fed.
const FMA_LANES: usize = 8;

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn fma_avx2_available() -> bool {
    std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("avx2")
}

/// Defines `$name` as `$body` on the CPU-feature variant this machine supports.
macro_rules! compiled_for_fma {
    ($(#[$doc:meta])* $vis:vis $name:ident, $fma_avx2:ident = $body:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "fma,avx2")]
        fn $fma_avx2($($arg: $ty),*) $(-> $ret)? {
            $body($($arg),*)
        }

        $(#[$doc])*
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            if fma_avx2_available() {
                // SAFETY: the probe covers exactly the features this variant enables.
                return unsafe { $fma_avx2($($arg),*) };
            }
            $body($($arg),*)
        }
    };
}

/// `a + b` and its rounding error.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let total = a + b;
    let added = total - a;
    (total, (a - (total - added)) + (b - added))
}

#[inline(always)]
fn compensated_dot_body(a: &[f64], b: &[f64]) -> f64 {
    #[inline(always)]
    fn add_product(x: f64, y: f64, sum: &mut f64, compensation: &mut f64) {
        let product = x * y;
        let product_error = x.mul_add(y, -product);
        let (total, sum_error) = two_sum(*sum, product);
        *sum = total;
        *compensation += product_error + sum_error;
    }
    assert_eq!(a.len(), b.len(), "compensated_dot: operand length mismatch");
    let mut sum = [0.0_f64; FMA_LANES];
    let mut compensation = [0.0_f64; FMA_LANES];
    let (mut a_runs, mut b_runs) = (a.chunks_exact(FMA_LANES), b.chunks_exact(FMA_LANES));
    for (x, y) in a_runs.by_ref().zip(b_runs.by_ref()) {
        for lane in 0..FMA_LANES {
            add_product(x[lane], y[lane], &mut sum[lane], &mut compensation[lane]);
        }
    }
    let (mut total, mut error) = (0.0, 0.0);
    for (&x, &y) in a_runs.remainder().iter().zip(b_runs.remainder()) {
        add_product(x, y, &mut total, &mut error);
    }
    for lane in 0..FMA_LANES {
        let (joined, sum_error) = two_sum(total, sum[lane]);
        total = joined;
        error += compensation[lane] + sum_error;
    }
    total + error
}

#[inline(always)]
fn fused_dot_body(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "fused_dot: operand length mismatch");
    let mut sum = [0.0_f64; FMA_LANES];
    let (mut a_runs, mut b_runs) = (a.chunks_exact(FMA_LANES), b.chunks_exact(FMA_LANES));
    for (x, y) in a_runs.by_ref().zip(b_runs.by_ref()) {
        for lane in 0..FMA_LANES {
            sum[lane] = x[lane].mul_add(y[lane], sum[lane]);
        }
    }
    let mut tail = 0.0;
    for (&x, &y) in a_runs.remainder().iter().zip(b_runs.remainder()) {
        tail = x.mul_add(y, tail);
    }
    tail + ((sum[0] + sum[1]) + (sum[2] + sum[3])) + ((sum[4] + sum[5]) + (sum[6] + sum[7]))
}

#[inline(always)]
fn add_weighted_rows_body(rows: &[f64], v: &[f64], out: &mut [f64]) {
    for (&weight, row) in v.iter().zip(rows.chunks_exact(out.len())) {
        for (entry, &x) in out.iter_mut().zip(row) {
            *entry = x.mul_add(weight, *entry);
        }
    }
}

#[inline(always)]
fn fma_axpy_into_body(alpha: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "fma_axpy_into: operand length mismatch");
    for (entry, &x) in y.iter_mut().zip(x) {
        *entry = alpha.mul_add(x, *entry);
    }
}

// The dot products stay calls, one per row: inlined into a loop over rows, the
// eight lanes are no longer packed into vectors, and a product that fits in the
// cache takes two to three times as long.
compiled_for_fma!(
    /// Compensated dot product (Ogita, Rump and Oishi's Dot2): the exact error of
    /// every product and sum is carried in a second accumulator per lane, so the
    /// result is as accurate as one computed in twice the precision and rounded.
    /// The extra arithmetic hides under the memory traffic of the matrix.
    pub compensated_dot, compensated_dot_fma_avx2 = compensated_dot_body(a: &[f64], b: &[f64]) -> f64
);
compiled_for_fma!(
    /// Dot product with one FMA per term and no compensation, for iterations that
    /// certify their own residual: at 2,000 terms its error is still four orders of
    /// magnitude below a `1e-8` contract.
    pub(crate) fused_dot, fused_dot_fma_avx2 = fused_dot_body(a: &[f64], b: &[f64]) -> f64
);
compiled_for_fma!(
    /// `out += Σ_i v[i]·rows[i]`.
    pub(crate) add_weighted_rows, add_weighted_rows_fma_avx2 = add_weighted_rows_body(rows: &[f64], v: &[f64], out: &mut [f64])
);
compiled_for_fma!(
    /// `y += alpha·x`.
    pub(crate) fma_axpy_into, fma_axpy_into_fma_avx2 = fma_axpy_into_body(alpha: f64, x: &[f64], y: &mut [f64])
);

// ── Matrix times vector ─────────────────────────────────────────────────────

/// Multiply-adds from which a matrix-vector product is split over the pool, and
/// the work of one task.
const KERNEL_PAR_MIN_FLOP: usize = 1 << 18;

/// Rows per block of `Aᵀ·v`: each block sums into its own vector and the blocks
/// are added pairwise, so rounding grows with the block, not with the rows.
const ATV_BLOCK_ROWS: usize = 512;

fn kernel_should_parallelize(n: usize, p: usize) -> bool {
    !in_nested_parallel_region()
        && n.saturating_mul(p) >= KERNEL_PAR_MIN_FLOP
        && rayon::current_num_threads() > 1
}

/// One of the dot products above.
type Dot = fn(&[f64], &[f64]) -> f64;

/// `out[i] = rows[i]·v`.
fn dot_rows(rows: &[f64], v: &[f64], out: &mut [f64], dot: Dot) {
    for (entry, row) in out.iter_mut().zip(rows.chunks_exact(v.len())) {
        *entry = dot(row, v);
    }
}

/// `out = a·v`, by one `dot` per row when `a` is row-major and contiguous.
fn av_into(
    a: ArrayView2<'_, f64>,
    v: ArrayView1<'_, f64>,
    mut out: ArrayViewMut1<'_, f64>,
    dot: Dot,
) {
    let (n, p) = a.dim();
    assert_eq!(v.len(), p, "vector length must match A cols");
    assert_eq!(out.len(), n, "output length must match A rows");
    if n == 0 || p == 0 {
        out.fill(0.0);
        return;
    }
    if let (Some(a), Some(v), Some(out)) = (a.as_slice(), v.as_slice(), out.as_slice_mut()) {
        if kernel_should_parallelize(n, p) {
            let chunk_rows = KERNEL_PAR_MIN_FLOP.div_ceil(p).clamp(64, 1024);
            out.par_chunks_mut(chunk_rows)
                .zip(a.par_chunks(chunk_rows * p))
                .for_each(|(out, a)| dot_rows(a, v, out, dot));
        } else {
            dot_rows(a, v, out, dot);
        }
        return;
    }
    if !should_use_faer_matmul(n, 1, p) {
        out.assign(&a.dot(&v));
        return;
    }
    matmul(
        array1_to_col_matmut(&mut out),
        Accum::Replace,
        FaerArrayView::new(&a).as_ref(),
        FaerColView::new(&v).as_ref(),
        1.0,
        matmul_parallelism(n, 1, p),
    );
}

/// `out = Σ add_block(first row, rows)` over blocks of [`ATV_BLOCK_ROWS`] rows.
fn sum_row_blocks(
    a: &[f64],
    out: &mut [f64],
    add_block: impl Fn(usize, &[f64], &mut [f64]) + Sync,
) {
    let p = out.len();
    let block = |(k, rows): (usize, &[f64])| {
        let mut sum = vec![0.0; p];
        add_block(k * ATV_BLOCK_ROWS, rows, &mut sum);
        sum
    };
    let blocks: Vec<Vec<f64>> = if kernel_should_parallelize(a.len() / p, p) {
        a.par_chunks(ATV_BLOCK_ROWS * p).enumerate().map(block).collect()
    } else {
        a.chunks(ATV_BLOCK_ROWS * p).enumerate().map(block).collect()
    };
    pairwise_sum_into(&blocks, out);
}

/// Pairwise sum of equal-length vectors into `out`.
fn pairwise_sum_into(parts: &[Vec<f64>], out: &mut [f64]) {
    match parts {
        [] => out.fill(0.0),
        [part] => out.copy_from_slice(part),
        _ => {
            let (left, right) = parts.split_at(parts.len() / 2);
            let mut right_sum = vec![0.0; out.len()];
            pairwise_sum_into(left, out);
            pairwise_sum_into(right, &mut right_sum);
            for (entry, &x) in out.iter_mut().zip(&right_sum) {
                *entry += x;
            }
        }
    }
}

/// Compute `A·v`.
#[inline]
pub fn fast_av<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    v: &ArrayBase<S2, Ix1>,
) -> Array1<f64> {
    if let Some(out) = gpu_dispatch().and_then(|d| d.try_fast_av(a.view(), v.view())) {
        return out;
    }
    let mut out = Array1::zeros(a.nrows());
    fast_av_into(a, v, &mut out);
    out
}

/// Compute `A·v` into `out`.
#[inline]
pub fn fast_av_into<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    v: &ArrayBase<S2, Ix1>,
    out: &mut Array1<f64>,
) {
    fast_av_view_into(a, v, out.view_mut());
}

/// Compute `A·v` into part of a larger buffer.
#[inline]
pub fn fast_av_view_into<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    v: &ArrayBase<S2, Ix1>,
    out: ArrayViewMut1<'_, f64>,
) {
    av_into(a.view(), v.view(), out, compensated_dot);
}

/// Apply a symmetric matrix by [`fused_dot`], for iterations such as Lanczos
/// that certify the residual of what they return.
pub fn symmetric_matvec_into(
    matrix: &Array2<f64>,
    vector: &[f64],
    output: &mut [f64],
) -> Result<(), String> {
    let n = matrix.nrows();
    if matrix.ncols() != n || vector.len() != n || output.len() != n {
        return Err(format!(
            "symmetric matvec shape mismatch: matrix={:?}, vector={}, output={}",
            matrix.dim(),
            vector.len(),
            output.len()
        ));
    }
    av_into(matrix.view(), vector.into(), output.into(), fused_dot);
    Ok(())
}

/// Compute `Aᵀ·v`.
#[inline]
pub fn fast_atv<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    v: &ArrayBase<S2, Ix1>,
) -> Array1<f64> {
    if let Some(out) = gpu_dispatch().and_then(|d| d.try_fast_atv(a.view(), v.view())) {
        return out;
    }
    let mut out = Array1::zeros(a.ncols());
    fast_atv_into(a, v, &mut out);
    out
}

/// Compute `Aᵀ·v` into `out`.
pub(crate) fn fast_atv_into<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    v: &ArrayBase<S2, Ix1>,
    out: &mut Array1<f64>,
) {
    let (n, p) = a.dim();
    assert_eq!(v.len(), n, "vector length must match A rows");
    assert_eq!(out.len(), p, "output length must match A cols");
    if n == 0 || p == 0 {
        out.fill(0.0);
        return;
    }
    if let (Some(a), Some(v), Some(out)) = (a.as_slice(), v.as_slice(), out.as_slice_mut()) {
        sum_row_blocks(a, out, |start, rows, sum| {
            add_weighted_rows(rows, &v[start..start + rows.len() / p], sum);
        });
        return;
    }
    if !should_use_faer_matmul(p, 1, n) {
        out.assign(&a.t().dot(v));
        return;
    }
    matmul(
        array1_to_col_matmut(out),
        Accum::Replace,
        FaerArrayView::new(a).as_ref().transpose(),
        FaerColView::new(v).as_ref(),
        1.0,
        matmul_parallelism(p, 1, n),
    );
}

/// Compute `Aᵀ·diag(w)·A·v`, in one pass over a row-major `A`: the words of
/// [`fast_av`] followed by [`fast_atv`], without a vector as long as the rows.
pub(crate) fn fast_normal_av(
    a: &Array2<f64>,
    w: ArrayView1<'_, f64>,
    v: &Array1<f64>,
) -> Array1<f64> {
    assert_eq!(w.len(), a.nrows(), "one weight per row");
    assert_eq!(v.len(), a.ncols(), "vector length must match A cols");
    let (Some(rows), Some(w), Some(v_slice)) = (a.as_slice(), w.as_slice(), v.as_slice()) else {
        return fast_atv(a, &(fast_av(a, v) * w));
    };
    let mut out = Array1::zeros(v.len());
    if a.is_empty() {
        return out;
    }
    let out_slice = out.as_slice_mut().expect("a new vector is contiguous");
    sum_row_blocks(rows, out_slice, |start, rows, sum| {
        let mut products = [0.0; ATV_BLOCK_ROWS];
        let products = &mut products[..rows.len() / v_slice.len()];
        dot_rows(rows, v_slice, products, compensated_dot);
        for (product, &weight) in products.iter_mut().zip(&w[start..]) {
            *product *= weight;
        }
        add_weighted_rows(rows, products, sum);
    });
    out
}

// ── Matrix times matrix ─────────────────────────────────────────────────────

/// Compute `A·B`.
#[inline]
pub fn fast_ab<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    b: &ArrayBase<S2, Ix2>,
) -> Array2<f64> {
    if let Some(out) = gpu_dispatch().and_then(|d| d.try_fast_ab(a.view(), b.view())) {
        return out;
    }
    let mut out = Array2::zeros((a.nrows(), b.ncols()));
    fast_ab_into(a, b, &mut out);
    out
}

/// Compute `A·B` into `out`.
pub fn fast_ab_into<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    b: &ArrayBase<S2, Ix2>,
    out: &mut Array2<f64>,
) {
    let (m, k) = a.dim();
    let n = b.ncols();
    assert_eq!(b.nrows(), k, "A and B must have compatible inner dimensions");
    assert_eq!(out.dim(), (m, n), "output dimensions must match A*B result");
    if !should_use_faer_matmul(m, n, k) {
        out.assign(&a.dot(b));
        return;
    }
    matmul(
        array2_to_matmut(out),
        Accum::Replace,
        FaerArrayView::new(a).as_ref(),
        FaerArrayView::new(b).as_ref(),
        1.0,
        matmul_parallelism(m, n, k),
    );
}

/// Compute `A·Bᵀ`.
#[inline]
pub fn fast_abt<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    b: &ArrayBase<S2, Ix2>,
) -> Array2<f64> {
    let mut out = Array2::zeros((a.nrows(), b.nrows()));
    fast_ab_into(a, &b.t(), &mut out);
    out
}

/// `lhsᵀ·diag(weights)·rhs`, the product that sums over rows.
///
/// faer splits a GEMM over the tiles of its output, and the whole pool meets at
/// a barrier after every block of rows. A Gram matrix of a tall design has one or
/// two tiles, so the other workers spin at several hundred barriers per product,
/// and four concurrent fits with n = 1e5 took three times as long as on one
/// thread. Such a product is split by rows instead: each block is a sequential
/// GEMM into its own matrix, and the blocks are added over a fixed tree.
///
/// The weights scale `rhs`, not both factors by their root, so negative ones
/// keep their sign.
struct RowContraction<'a> {
    lhs: ArrayView2<'a, f64>,
    weights: Option<ArrayView1<'a, f64>>,
    rhs: ArrayView2<'a, f64>,
    /// `TriangularLower` for a symmetric product: half the work, then mirrored.
    structure: BlockStructure,
}

impl<'a> RowContraction<'a> {
    fn gram(x: ArrayView2<'a, f64>, weights: Option<ArrayView1<'a, f64>>) -> Self {
        Self { lhs: x, weights, rhs: x, structure: BlockStructure::TriangularLower }
    }

    fn cross(
        lhs: ArrayView2<'a, f64>,
        weights: Option<ArrayView1<'a, f64>>,
        rhs: ArrayView2<'a, f64>,
    ) -> Self {
        Self { lhs, weights, rhs, structure: BlockStructure::Rectangular }
    }

    fn compute(&self, par: Par) -> Array2<f64> {
        let mut out = Array2::zeros((self.lhs.ncols(), self.rhs.ncols()));
        self.write(&mut out, Accum::Replace, par);
        out
    }

    /// Replaces `out` with the product or adds it. `par` is the degree of a
    /// product too wide to split by rows; it never decides how the rows are
    /// split, and so never the words.
    fn write(&self, out: &mut Array2<f64>, accum: Accum, par: Par) {
        let (k, m) = self.lhs.dim();
        let n = self.rhs.ncols();
        assert_eq!(self.rhs.nrows(), k, "the factors of a row contraction must share their rows");
        assert!(self.weights.is_none_or(|w| w.len() == k), "a row contraction needs one weight per row");
        assert_eq!(out.dim(), (m, n), "row contraction output shape");
        let degree = matmul_parallelism(m, n, k);
        let block_rows = (m.saturating_mul(n).saturating_mul(k) >= PAR_MIN_FLOP_SCALE)
            .then(|| crate::parallel::row_contraction_block_rows(m * n))
            .flatten();
        let blocks = if k == 0 || !should_use_faer_matmul(m, n, k) {
            Some(match self.weights {
                Some(w) => self.lhs.t().dot(&(&self.rhs * &w.insert_axis(Axis(1)))),
                None => self.lhs.t().dot(&self.rhs),
            })
        } else if let Some(block_rows) = block_rows {
            // A run of rows stays in the second-level cache for its product.
            const RUN_BYTES: usize = 256 * 1024;
            let run_rows = (RUN_BYTES / (n * size_of::<f64>())).max(256);
            crate::pairwise_reduce::par_deterministic_block_fold_by_work(
                k.div_ceil(block_rows),
                block_rows,
                |blocks| {
                    let rows = blocks.start * block_rows..(blocks.end * block_rows).min(k);
                    let mut part = Array2::zeros((m, n));
                    self.write_rows(&mut part, Accum::Replace, rows, run_rows, Par::Seq);
                    part
                },
                |mut left, right| {
                    left += &right;
                    left
                },
            )
        } else {
            let run_rows = crate::utils::row_chunk_for_byte_budget(k, n);
            // A small product stays sequential whatever the caller asks for:
            // faer's split of it would change its words with the pool width.
            let par = if degree == Par::Seq { degree } else { par };
            self.write_rows(out, accum, 0..k, run_rows, par);
            None
        };
        if let Some(blocks) = blocks {
            match accum {
                Accum::Replace => out.assign(&blocks),
                Accum::Add => *out += &blocks,
            }
        }
        if matches!(self.structure, BlockStructure::TriangularLower) {
            for i in 0..m {
                for j in i + 1..m {
                    out[[i, j]] = out[[j, i]];
                }
            }
        }
    }

    /// [`Self::write`] for the rows `rows`, `run_rows` at a time.
    fn write_rows(
        &self,
        out: &mut Array2<f64>,
        mut accum: Accum,
        rows: Range<usize>,
        run_rows: usize,
        par: Par,
    ) {
        let (lhs, rhs) = (self.lhs.slice(s![rows.clone(), ..]), self.rhs.slice(s![rows.clone(), ..]));
        let lhs = FaerArrayView::new(&lhs);
        let mut product = |accum, start: usize, rhs: MatRef<'_, f64>| {
            triangular_matmul(
                array2_to_matmut(out),
                self.structure,
                accum,
                lhs.as_ref().subrows(start, rhs.nrows()).transpose(),
                BlockStructure::Rectangular,
                rhs,
                BlockStructure::Rectangular,
                1.0,
                par,
            );
        };
        let weights = self.weights.map(|weights| weights.slice_move(s![rows]));
        let scaled_rows = if weights.is_some() { run_rows.min(rhs.nrows()) } else { 0 };
        let mut scaled = Array2::<f64>::zeros((scaled_rows, rhs.ncols()));
        for (run, rhs) in rhs.axis_chunks_iter(Axis(0), run_rows).enumerate() {
            let start = run * run_rows;
            if let Some(weights) = weights {
                for ((mut target, source), &weight) in
                    scaled.rows_mut().into_iter().zip(rhs.rows()).zip(weights.slice(s![start..]))
                {
                    target.zip_mut_with(&source, |entry, &x| *entry = weight * x);
                }
                let filled = scaled.slice(s![..rhs.nrows(), ..]);
                product(accum, start, FaerArrayView::new(&filled).as_ref());
            } else {
                product(accum, start, FaerArrayView::new(&rhs).as_ref());
            }
            accum = Accum::Add;
        }
    }
}

/// Compute `AᵀA`, exactly symmetric.
#[inline]
pub fn fast_ata<S: Data<Elem = f64>>(a: &ArrayBase<S, Ix2>) -> Array2<f64> {
    RowContraction::gram(a.view(), None).compute(pool_parallelism())
}

/// Compute `AᵀA` into `out`.
#[inline]
pub fn fast_ata_into<S: Data<Elem = f64>>(a: &ArrayBase<S, Ix2>, out: &mut Array2<f64>) {
    RowContraction::gram(a.view(), None).write(out, Accum::Replace, pool_parallelism());
}

/// Compute `AᵀB`.
#[inline]
pub fn fast_atb<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    b: &ArrayBase<S2, Ix2>,
) -> Array2<f64> {
    if let Some(out) = gpu_dispatch().and_then(|d| d.try_fast_atb(a.view(), b.view())) {
        return out;
    }
    fast_atb_with_parallelism(a, b, pool_parallelism())
}

/// Compute `AᵀB` on the CPU at a given degree, for callers that run independent
/// products in parallel themselves.
#[inline]
pub fn fast_atb_with_parallelism<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    a: &ArrayBase<S1, Ix2>,
    b: &ArrayBase<S2, Ix2>,
    par: Par,
) -> Array2<f64> {
    RowContraction::cross(a.view(), None, b.view()).compute(par)
}

/// Compute `Xᵀ·diag(w)·X` for weights of either sign, exactly symmetric.
#[inline]
pub fn fast_xt_diag_x<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    x: &ArrayBase<S1, Ix2>,
    w: &ArrayBase<S2, Ix1>,
) -> Array2<f64> {
    if let Some(mut out) = gpu_dispatch().and_then(|d| d.try_fast_xt_diag_x(x.view(), w.view())) {
        // The device rounds the two triangles separately; callers rely on an
        // exactly symmetric result (`roundoff::SymmetricAssembly::Mirrored`).
        crate::matrix::symmetrize_in_place(&mut out);
        return out;
    }
    fast_xt_diag_x_with_parallelism(x, w, pool_parallelism())
}

/// Compute `Xᵀ·diag(w)·X` on the CPU at a given degree, for callers that run
/// independent products in parallel themselves.
#[inline]
pub fn fast_xt_diag_x_with_parallelism<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    x: &ArrayBase<S1, Ix2>,
    w: &ArrayBase<S2, Ix1>,
    par: Par,
) -> Array2<f64> {
    RowContraction::gram(x.view(), Some(w.view())).compute(par)
}

/// Replace `out` with `Xᵀ·diag(w)·X`, or add it to a symmetric `out`.
#[inline]
pub fn stream_weighted_crossprod_into<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    x: &ArrayBase<S1, Ix2>,
    w: &ArrayBase<S2, Ix1>,
    out: &mut Array2<f64>,
    accum: Accum,
    par: Par,
) {
    RowContraction::gram(x.view(), Some(w.view())).write(out, accum, par);
}

/// Compute `Xᵀ·diag(w)·Y`.
#[inline]
pub fn fast_xt_diag_y<S1: Data<Elem = f64>, S2: Data<Elem = f64>, S3: Data<Elem = f64>>(
    x: &ArrayBase<S1, Ix2>,
    w: &ArrayBase<S2, Ix1>,
    y: &ArrayBase<S3, Ix2>,
) -> Array2<f64> {
    if let Some(out) =
        gpu_dispatch().and_then(|d| d.try_fast_xt_diag_y(x.view(), w.view(), y.view()))
    {
        return out;
    }
    RowContraction::cross(x.view(), Some(w.view()), y.view()).compute(pool_parallelism())
}

/// Compute the joint Hessian of two blocks that share their rows:
///   [X_aᵀ diag(w_aa) X_a,   X_aᵀ diag(w_ab) X_b]
///   [X_bᵀ diag(w_ab) X_a,   X_bᵀ diag(w_bb) X_b]
pub fn fast_joint_hessian_2x2<
    S1: Data<Elem = f64>,
    S2: Data<Elem = f64>,
    S3: Data<Elem = f64>,
    S4: Data<Elem = f64>,
    S5: Data<Elem = f64>,
>(
    x_a: &ArrayBase<S1, Ix2>,
    x_b: &ArrayBase<S2, Ix2>,
    w_aa: &ArrayBase<S3, Ix1>,
    w_ab: &ArrayBase<S4, Ix1>,
    w_bb: &ArrayBase<S5, Ix1>,
) -> Array2<f64> {
    if let Some(out) = gpu_dispatch().and_then(|d| {
        d.try_fast_joint_hessian_2x2(x_a.view(), x_b.view(), w_aa.view(), w_ab.view(), w_bb.view())
    }) {
        return out;
    }
    let par = pool_parallelism();
    let a = x_a.ncols();
    let total = a + x_b.ncols();
    let cross = RowContraction::cross(x_a.view(), Some(w_ab.view()), x_b.view()).compute(par);
    let mut out = Array2::zeros((total, total));
    out.slice_mut(s![..a, ..a]).assign(&fast_xt_diag_x_with_parallelism(x_a, w_aa, par));
    out.slice_mut(s![..a, a..]).assign(&cross);
    out.slice_mut(s![a.., ..a]).assign(&cross.t());
    out.slice_mut(s![a.., a..]).assign(&fast_xt_diag_x_with_parallelism(x_b, w_bb, par));
    out
}

#[cfg(test)]
mod tests;

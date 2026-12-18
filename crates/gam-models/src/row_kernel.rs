//! Generic row-kernel operator framework.
//!
//! Every nonlinear family decomposes its coefficient-space Hessian as
//!
//! ```text
//! H_β = Σ_i  Jᵢᵀ Hᵢ Jᵢ
//! ```
//!
//! where Hᵢ is a small (K×K) row Hessian in "primary space" and Jᵢ is the
//! (sparse, linear) row Jacobian mapping coefficients → primary scalars.
//!
//! The [`RowKernel<K>`] trait captures the family-specific parts:
//!   - the analytic kernel (NLL, gradient, Hessian per row)
//!   - the Jacobian wiring (forward, adjoint, quadratic pullback, diagonal)
//!   - higher-order contracted derivatives (3rd, 4th) for REML outer
//!
//! All assembly — gradient, matvec, diagonal, dense Hessian, directional
//! derivatives — is then generic over any `RowKernel<K>`.

use crate::custom_family::{
    ExactNewtonJointGradientEvaluation, ExactNewtonJointHessianWorkspace, GradientAccumulation,
};
use gam_runtime::loop_progress::LoopProgress;
use gam_linalg::faer_ndarray::fast_ab;
use gam_linalg::matrix::DesignMatrix;
use gam_problem::row_reduction::{
    ARROW_ROW_CHUNK, arrow_row_chunk_count, par_reduce_rows, par_try_reduce_rows,
};
use gam_problem::{EvalMode, HyperOperator, ProjectedFactorCache, ProjectedFactorKey};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, s};
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

/// Minimum row count that justifies periodic loop-progress logging from
/// `build_row_kernel_cache`. Below this, the cache build finishes in
/// well under a second on large-scale hardware and the progress ticker
/// machinery is pure noise. Above this, a silent multi-minute build is
/// the documented failure mode this logging exists to expose.
const ROW_KERNEL_CACHE_PROGRESS_MIN_ROWS: usize = 100_000;

/// Row-block size for the parallel per-row **cache build** (`build_row_kernel_cache`).
///
/// Unlike the trace/Gram folds, the cache build writes per-row scalars into
/// index-keyed slots and performs NO cross-row summation, so its chunk size is
/// free of the deterministic-associativity contract that pins [`ARROW_ROW_CHUNK`]
/// (= 256) for the reduction paths. At biobank scale the 256-row tiling fans the
/// build into `n / 256` tasks (≈760 for n ≈ 195k) of light per-row jet work; on a
/// wide `Par::rayon(0)` pool that many tiny tasks pays the crossbeam-epoch /
/// rayon-scheduling overhead documented as the dominant fanning cost for this
/// workload (issue #1045), not the per-row arithmetic itself. We instead size the
/// build to roughly `OVERSUBSCRIBE × workers` blocks — full pool occupancy with
/// load-balancing headroom, but two orders of magnitude fewer task entries — and
/// clamp to a multiple of [`ARROW_ROW_CHUNK`] so the published-value scatter
/// offsets stay chunk-aligned. Bit-identical output: each cache slot is written by
/// its own absolute row index regardless of how the row range is partitioned.
fn cache_build_chunk_rows(n_rows: usize) -> usize {
    const OVERSUBSCRIBE: usize = 4;
    if n_rows == 0 {
        return ARROW_ROW_CHUNK;
    }
    let workers = rayon::current_num_threads().max(1);
    let target_blocks = (workers * OVERSUBSCRIBE).max(1);
    let by_target = n_rows.div_ceil(target_blocks).max(1);
    // Round UP to a whole number of `ARROW_ROW_CHUNK` rows so each block spans an
    // integer count of arrow tiles and the scatter offset `block_idx * chunk_rows`
    // stays tile-aligned; floor at one tile so a tiny `n` still makes progress.
    by_target.div_ceil(ARROW_ROW_CHUNK).max(1) * ARROW_ROW_CHUNK
}

#[inline]
fn deterministic_chunked_sum<F>(n_items: usize, map_chunk: F) -> f64
where
    F: Fn(usize) -> f64 + Send + Sync,
{
    let partials: Vec<f64> = (0..arrow_row_chunk_count(n_items))
        .into_par_iter()
        .map(map_chunk)
        .collect();
    let mut total = 0.0_f64;
    for partial in partials {
        total += partial;
    }
    total
}

// ── Trait ────────────────────────────────────────────────────────────

/// A row-decomposable likelihood kernel with K primary scalars per row.
///
/// Every kernel MUST implement [`gam_math::jet_tower::RowProgram`], which is
/// the one semantic row NLL. Value/gradient/Hessian and the contracted third /
/// fourth channels default to mechanical evaluations of that program. A family
/// may override a channel only with a structure-compiled performance schedule
/// pinned against the inherited program; it can no longer implement a kernel
/// without supplying the common source.
///
/// All coefficient-space assembly (gradient, matvec, diagonal, dense Hessian,
/// directional derivatives) is derived generically.
pub trait RowKernel<const K: usize>: gam_math::jet_tower::RowProgram<K> + Send + Sync {
    /// Total number of coefficients (flat β dimension).
    fn n_coefficients(&self) -> usize;

    /// Evaluate the row kernel at the current β.
    ///
    /// Returns `(nll_i, ∇_i[K], H_i[K×K])` — the negative log-likelihood,
    /// gradient, and Hessian in primary space for observation `row`.
    fn row_kernel(&self, row: usize) -> Result<(f64, [f64; K], [[f64; K]; K]), String> {
        gam_math::jet_tower::program_row_kernel(self, row)
    }

    /// Forward Jacobian action: Jᵢ · d_beta → K-dim primary direction.
    fn jacobian_action(&self, row: usize, d_beta: &[f64]) -> [f64; K];

    /// Adjoint Jacobian action: out += Jᵢᵀ · v.
    ///
    /// Accumulates into `out` (length = n_coefficients).
    fn jacobian_transpose_action(&self, row: usize, v: &[f64; K], out: &mut [f64]);

    /// Quadratic pullback: target += Jᵢᵀ · h · Jᵢ.
    ///
    /// Accumulates the K×K matrix `h` pulled back through the row Jacobian
    /// into the dense p×p matrix `target`. Implementations should use
    /// sparse-aware primitives (syr_row_into, row_outer_into, etc.) for
    /// efficiency.
    fn add_pullback_hessian(&self, row: usize, h: &[[f64; K]; K], target: &mut Array2<f64>);

    /// Diagonal of quadratic form: diag += diag(Jᵢᵀ · h · Jᵢ).
    ///
    /// Accumulates into `diag` (length = n_coefficients). Implementations
    /// should use squared_axpy_row_into / crossdiag_axpy_row_into for
    /// efficiency with sparse designs.
    fn add_diagonal_quadratic(&self, row: usize, h: &[[f64; K]; K], diag: &mut [f64]);

    /// Third-order contracted derivative: `∂³ℓ_i / (∂p_a ∂p_b ∂[dir])`.
    ///
    /// Returns the K×K matrix of third derivatives contracted with one
    /// primary-space direction. Used for first directional derivatives of
    /// the Hessian (REML outer gradient).
    fn row_third_contracted(&self, row: usize, dir: &[f64; K]) -> Result<[[f64; K]; K], String> {
        gam_math::jet_tower::program_third_contracted(self, row, dir)
    }

    /// Fourth-order contracted derivative: `∂⁴ℓ_i / (∂p_a ∂p_b ∂[dir_u] ∂[dir_v])`.
    ///
    /// Returns the K×K matrix of fourth derivatives contracted with two
    /// primary-space directions. Used for second directional derivatives of
    /// the Hessian (REML outer Hessian).
    fn row_fourth_contracted(
        &self,
        row: usize,
        dir_u: &[f64; K],
        dir_v: &[f64; K],
    ) -> Result<[[f64; K]; K], String> {
        gam_math::jet_tower::program_fourth_contracted(self, row, dir_u, dir_v)
    }

    /// Optional warm-up hook: triggers any per-row caches the kernel keeps for
    /// `row_third_contracted` / `row_fourth_contracted`. Called by
    /// [`RowKernelHessianWorkspace::new`] **before** the outer ext-coordinate
    /// `par_iter` enters, so the cache build runs at top-level rayon and
    /// fans out across all worker threads. If the build instead runs nested
    /// inside the outer `par_iter` (which holds 8 of 8 workers), the
    /// cache builder's own `par_iter` collapses to a single worker — the
    /// other seven threads are parked on the cache `OnceLock`. Default impl
    /// is a no-op for kernels with no per-row jet cache to prime.
    ///
    /// `eval_mode` bounds which caches are worth priming (gam#979): a
    /// [`EvalMode::ValueOnly`] eval reads neither directional cache, a
    /// [`EvalMode::ValueAndGradient`] eval reads only the third-derivative
    /// (`row_third_contracted`) cache, and only [`EvalMode::ValueGradientHessian`]
    /// reads the fourth-derivative (`row_fourth_contracted`) cache. Priming a
    /// cache the mode never touches is wasted O(n) work; under-priming is safe
    /// because each cache is a lazy `get_or_compute`.
    fn warm_up_directional_caches(&self, eval_mode: EvalMode) -> Result<(), String> {
        // Default: no per-row jet cache to prime, for any mode.
        match eval_mode {
            EvalMode::ValueOnly | EvalMode::ValueAndGradient | EvalMode::ValueGradientHessian => {
                Ok(())
            }
        }
    }

    /// Optional batched all-rows `(nll, grad, hess)` fast path for the row-kernel
    /// cache build. When a kernel can compute every
    /// row's primary-space `(v, g[K], H[K×K])` in one batched pass — e.g. an
    /// A100 NVRTC kernel that evaluates the transcendental per-row jet for all
    /// `n` rows in parallel — it returns the three parallel `n`-length vectors
    /// here; otherwise the default `None` keeps the per-row `row_kernel(row)`
    /// loop. `None` is exclusively an up-front policy/availability decline,
    /// before accelerator execution starts. Once an override selects the
    /// accelerator it must return `Some(Err(_))` on probe, compilation, launch,
    /// transfer, or validation failure; the dispatcher must not substitute the
    /// per-row CPU algorithm after that selection. The batched result MUST be
    /// bit-close (≤1e-9) to the per-row path because it runs the same unified
    /// row program on device. An override whose `auto` decision races an
    /// untimed shape (gam#3024) runs [`evaluate_every_row`] against its
    /// accelerator pass through `gam_gpu::race_row_kernel` and returns the
    /// per-row result as `Some(Ok(_))`.
    fn batched_value_grad_hess_all(
        &self,
    ) -> Option<Result<(Vec<f64>, Vec<[f64; K]>, Vec<[[f64; K]; K]>), String>> {
        None
    }

    /// `Jᵢ · F` for the half-open row range `[start, end)`, one row-major line of
    /// `K` segments per row. A caller walks the rows a tile at a time, so the
    /// product with all rows is never held. A kernel whose designs give their rows
    /// overrides this with one matrix product per design; the default forms every
    /// row by itself.
    fn jacobian_action_matrix_rows(
        &self,
        factor: ArrayView2<'_, f64>,
        start: usize,
        end: usize,
    ) -> Array2<f64> {
        row_kernel_jacobian_action_matrix_generic_rows(self, factor, start, end)
    }

    /// The first directional derivative of the dense Hessian,
    /// `∂H/∂β[d_beta] = Σ_i Jᵢᵀ T³ᵢ[J·d_beta] Jᵢ`, by the kernel's own route, or
    /// `None` where it declines and the caller runs the generic per-row path.
    ///
    /// The generic path scatters every row's contracted `K×K` third tensor through
    /// `add_pullback_hessian`, a rank-`K` update of the dense `p×p` accumulator.
    /// The Jeffreys/Firth term asks for this once for each column of its
    /// subspace, `k·n·p²` scalar work in all. A kernel whose pullback is a pure
    /// design-row Gram can gather the contraction weights of a row chunk instead
    /// and close it with one `Xᵀ diag(w) X` product.
    fn directional_derivative_dense_override(
        &self,
        d_beta: &[f64],
    ) -> Option<Result<Array2<f64>, String>> {
        Some(row_kernel_directional_derivative_generic(self, d_beta))
    }

    /// The first directional derivatives along every canonical axis at once, the `p`
    /// dense matrices
    ///
    /// ```text
    ///   Hdot[e_a] = Σ_i  Jᵢᵀ T³ᵢ[J·e_a] Jᵢ,
    /// ```
    ///
    /// or `None` where the kernel declines and the caller sweeps the axes one by one.
    ///
    /// The Jeffreys/Firth term reads all of them in every inner Newton cycle. The
    /// row's third tensor does not depend on the swept axis, so a kernel can build it
    /// once and close each axis with `Xᵀ diag(w) X` products over row chunks
    /// (gam#979).
    ///
    /// Matrix `a` must equal [`row_kernel_directional_derivative`] along `e_a` up to the
    /// order in which the rows are added.
    fn directional_derivative_all_axes_dense_override(
        &self,
        p: usize,
    ) -> Option<Result<Vec<Array2<f64>>, String>> {
        (p != self.n_coefficients()).then(|| {
            Err(format!(
                "directional_derivative_all_axes_dense_override: axis count {p} \
                 disagrees with n_coefficients() {}",
                self.n_coefficients(),
            ))
        })
    }

    /// The dense joint Hessian `H = Σ_i Jᵢᵀ Hᵢ Jᵢ` from the cached per-row `K×K`
    /// Hessians by the kernel's own route, or `None` where it declines and the
    /// caller runs the generic per-row pullback.
    ///
    /// The generic pullback is `n·p²` scalar work. A kernel whose pullback is a
    /// pure design-row Gram can gather the per-row contraction weights and close
    /// each row chunk with `Xᵀ diag(w) X` products. A route that was taken and
    /// then failed returns `Some(Err(_))`.
    fn hessian_dense_override(
        &self,
        row_hessians: &[[[f64; K]; K]],
    ) -> Option<Result<Array2<f64>, String>> {
        Some(Ok(row_kernel_hessian_dense_generic(self, row_hessians)))
    }

    /// The second directional derivatives along `d_beta_u` and every canonical axis at
    /// once, the `p` dense matrices
    ///
    /// ```text
    ///   H²dot[u, e_a] = Σ_i  Jᵢᵀ T⁴ᵢ[J·u, J·e_a] Jᵢ,
    /// ```
    ///
    /// or `None` where the kernel declines and the caller sweeps the axes one by one.
    ///
    /// This is most of the cost of the Jeffreys `H_Φ` drift in the outer search: the
    /// sweep is `O(p · n · p²)` scalar work. `J·u` and the fourth tensor contracted
    /// with it do not depend on the swept axis, so a kernel can form them once and
    /// close each axis with `Xᵀ diag(w) X` products over row chunks.
    ///
    /// Matrix `a` must equal [`row_kernel_second_directional_derivative`] along
    /// `d_beta_u` and `e_a` up to the order in which the rows are added.
    fn second_directional_derivative_all_axes_dense_override(
        &self,
        d_beta_u: &[f64],
    ) -> Option<Result<Vec<Array2<f64>>, String>> {
        (d_beta_u.len() != self.n_coefficients()).then(|| {
            Err(format!(
                "second_directional_derivative_all_axes_dense_override: fixed direction has \
                 {} entries, expected {}",
                d_beta_u.len(),
                self.n_coefficients(),
            ))
        })
    }
}

/// Generic per-row `Jᵢ · F` over the half-open row range `[start, end)`.
/// `jf_row[local]` corresponds to global row `start + local`.
pub(crate) fn row_kernel_jacobian_action_matrix_generic_rows<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    factor: ArrayView2<'_, f64>,
    start: usize,
    end: usize,
) -> Array2<f64> {
    assert_eq!(
        factor.nrows(),
        kern.n_coefficients(),
        "row-kernel JF factor row count must match coefficient dimension"
    );
    let rank = factor.ncols();
    let stride = K * rank;
    let b = end.saturating_sub(start);
    let mut jf = Array2::<f64>::zeros((b, stride));
    if b == 0 || rank == 0 {
        return jf;
    }
    let f_t: Array2<f64> = factor.t().as_standard_layout().into_owned();
    jf.as_slice_mut()
        .expect("row-major JF matrix must be contiguous")
        .par_chunks_mut(stride)
        .enumerate()
        .for_each(|(local, jf_row)| {
            let row = start + local;
            for k_col in 0..rank {
                let f_slice = f_t
                    .row(k_col)
                    .to_slice()
                    .expect("standard-layout row must be contiguous");
                let vec_k = kern.jacobian_action(row, f_slice);
                for k in 0..K {
                    jf_row[k * rank + k_col] = vec_k[k];
                }
            }
        });
    jf
}

/// One design's `(end-start) × rank` Jacobian-action block over rows `[start, end)`.
pub(crate) fn row_kernel_design_jf_rows(
    design: &DesignMatrix,
    factor_block: ArrayView2<'_, f64>,
    start: usize,
    end: usize,
) -> Array2<f64> {
    let b = end.saturating_sub(start);
    let rank = factor_block.ncols();
    if rank == 0 {
        return Array2::<f64>::zeros((b, 0));
    }
    let factor = factor_block.as_standard_layout().into_owned();
    if let Some(dense) = design.as_dense_ref() {
        return fast_ab(&dense.slice(s![start..end, ..]), &factor);
    }
    let mut out = Array2::<f64>::zeros((b, rank));
    match design {
        DesignMatrix::Sparse(_) => {
            for (i, row) in (start..end).enumerate() {
                for c in 0..rank {
                    out[[i, c]] = design.dot_row_view(row, factor.column(c));
                }
            }
        }
        // An operator forms its rows once for all columns of the factor.
        DesignMatrix::Dense(_) => design
            .row_chunk_matmul_into(start..end, factor.view(), out.view_mut())
            .expect("an operator-backed design forms its own rows"),
    }
    out
}

/// Pack per-primary-axis `J_axis · F_axis` blocks into the row-kernel standard
/// row-major layout: `[axis0 rank cols | axis1 rank cols | ...]`.
pub(crate) fn row_kernel_pack_jf_axes<const K: usize>(
    n_rows: usize,
    rank: usize,
    axes: impl IntoIterator<Item = (usize, Array2<f64>)>,
) -> Array2<f64> {
    let mut jf = Array2::<f64>::zeros((n_rows, K * rank));
    if rank == 0 {
        return jf;
    }
    for (axis, block) in axes {
        assert!(
            axis < K,
            "row-kernel JF axis index {axis} out of range for K={K}"
        );
        assert_eq!(
            block.dim(),
            (n_rows, rank),
            "row-kernel JF axis {axis} block shape must be ({n_rows}, {rank})"
        );
        jf.slice_mut(s![.., axis * rank..(axis + 1) * rank])
            .assign(&block);
    }
    jf
}

// ── Cache ────────────────────────────────────────────────────────────

/// Cached row-level kernel outputs (NLL + gradient + Hessian in primary space).
///
/// Built once per β update, reused for matvec / diagonal / dense assembly.
pub struct RowKernelCache<const K: usize> {
    pub n: usize,
    pub p: usize,
    pub nll: Vec<f64>,
    pub gradients: Vec<[f64; K]>,
    pub hessians: Vec<[[f64; K]; K]>,
}

/// Every row's `(nll, gradient, Hessian)` through the per-row `row_kernel(row)` loop.
/// This is the CPU executor of the cache build, and the one a batched accelerator
/// pass races against (gam#3024).
pub(crate) fn evaluate_every_row<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
) -> Result<(Vec<f64>, Vec<[f64; K]>, Vec<[[f64; K]; K]>), String> {
    let n = kern.n_rows();
    let mut nll = vec![0.0_f64; n];
    let mut gradients = vec![[0.0_f64; K]; n];
    let mut hessians = vec![[[0.0_f64; K]; K]; n];
    let progress_ticker =
        (n >= ROW_KERNEL_CACHE_PROGRESS_MIN_ROWS).then(LoopProgress::default_interval);
    // Pool-aware block size (issue #1045): a few-per-worker partition of
    // the row range instead of one task per 256-row arrow tile, so the
    // light per-row jet build does not pay `n/256` task entries of
    // crossbeam-epoch / rayon-scheduling overhead on a wide pool. Output
    // is bit-identical — every slot is written by its absolute row index.
    let block_rows = cache_build_chunk_rows(n);
    nll.par_chunks_mut(block_rows)
        .zip(gradients.par_chunks_mut(block_rows))
        .zip(hessians.par_chunks_mut(block_rows))
        .enumerate()
        .try_for_each(|(block, ((nll, gradients), hessians))| -> Result<(), String> {
            let mut block_progress = progress_ticker.as_ref().map(|ticker| {
                ticker.chunk(|progress, elapsed| {
                    log::debug!(
                        "[STAGE] row-kernel cache progress={}/{} ({:.1}%) elapsed={:.1}s threads={}",
                        progress.min(n),
                        n,
                        100.0 * progress.min(n) as f64 / n.max(1) as f64,
                        elapsed,
                        rayon::current_num_threads(),
                    );
                })
            });
            for (local, ((nll, gradient), hessian)) in
                nll.iter_mut().zip(gradients).zip(hessians).enumerate()
            {
                (*nll, *gradient, *hessian) = kern.row_kernel(block * block_rows + local)?;
                if let Some(block_progress) = block_progress.as_mut() {
                    block_progress.advance(1);
                }
            }
            Ok(())
        })?;
    Ok((nll, gradients, hessians))
}

/// Build the cache by evaluating all row kernels in parallel.
///
/// The first failing row's error is returned and the remaining work is dropped.
///
/// At large scale (n ≳ 3·10⁵) the per-row kernels for survival/GAMLSS
/// families dominate this build (multiple `exp`/`erf`/special calls per row).
pub fn build_row_kernel_cache<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
) -> Result<RowKernelCache<K>, String> {
    let n = kern.n_rows();
    // A kernel that evaluates every row in one batched device pass returns the
    // three channels of the same row program here. Once such a pass is selected,
    // an error or a malformed channel fails loudly; it never retries per row.
    let (nll, gradients, hessians) = match kern.batched_value_grad_hess_all() {
        Some(batched) => batched?,
        None => evaluate_every_row(kern)?,
    };
    if nll.len() != n || gradients.len() != n || hessians.len() != n {
        return Err(format!(
            "batched row-kernel channel lengths ({}, {}, {}) do not match n={n}",
            nll.len(),
            gradients.len(),
            hessians.len(),
        ));
    }
    Ok(RowKernelCache {
        n,
        p: kern.n_coefficients(),
        nll,
        gradients,
        hessians,
    })
}

// ── Generic assembly functions ───────────────────────────────────────

/// Hessian–vector product: H · v = Σ_i Jᵢᵀ Hᵢ Jᵢ v.
///
/// Uses cached row Hessians. No dense p×p matrix is formed.
pub(crate) fn row_kernel_hessian_matvec<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    cache: &RowKernelCache<K>,
    direction: &[f64],
) -> Array1<f64> {
    let p = cache.p;
    let out = par_reduce_rows(
        cache.n,
        || vec![0.0_f64; p],
        |mut acc, row| {
            // Project to K-dim primary space
            let dir_k = kern.jacobian_action(row, direction);
            // Apply K×K row Hessian
            let h = &cache.hessians[row];
            let mut action = [0.0_f64; K];
            for a in 0..K {
                let mut s = 0.0;
                for b in 0..K {
                    s += h[a][b] * dir_k[b];
                }
                action[a] = s;
            }
            // Pull back to coefficient space
            kern.jacobian_transpose_action(row, &action, &mut acc);
            acc
        },
        |mut a, b| {
            for i in 0..a.len() {
                a[i] += b[i];
            }
            a
        },
    );
    Array1::from_vec(out)
}

/// Diagonal of the Hessian: diag(H) = Σ_i diag(Jᵢᵀ Hᵢ Jᵢ).
///
/// Uses cached row Hessians and the family's sparse-aware diagonal
/// accumulation. No dense p×p matrix is formed.
pub(crate) fn row_kernel_hessian_diagonal<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    cache: &RowKernelCache<K>,
) -> Array1<f64> {
    let p = cache.p;
    let out = par_reduce_rows(
        cache.n,
        || vec![0.0_f64; p],
        |mut diag, row| {
            kern.add_diagonal_quadratic(row, &cache.hessians[row], &mut diag);
            diag
        },
        |mut a, b| {
            for i in 0..a.len() {
                a[i] += b[i];
            }
            a
        },
    );
    Array1::from_vec(out)
}

/// Gradient assembly: g = Σ_i Jᵢᵀ gᵢ.
///
/// Uses cached row gradients and the family's sparse-aware adjoint.
/// The returned gradient is the negative log-likelihood gradient
/// (same sign convention as the cached `gradients`).
pub fn row_kernel_gradient<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    cache: &RowKernelCache<K>,
) -> Array1<f64> {
    let p = cache.p;
    let out = par_reduce_rows(
        cache.n,
        || vec![0.0_f64; p],
        |mut acc, row| {
            kern.jacobian_transpose_action(row, &cache.gradients[row], &mut acc);
            acc
        },
        |mut a, b| {
            for i in 0..a.len() {
                a[i] += b[i];
            }
            a
        },
    );
    Array1::from_vec(out)
}

/// The absolute summands behind [`row_kernel_gradient`], and the depth of the
/// reduction that sums them (#2976).
///
/// `absolute_sums[j]` is `Σ_i Σ_a |(Jᵢᵀ e_a)_j · g_{i,a}|`: every product the
/// adjoint action adds into coordinate `j`, in absolute value, so cancellation
/// inside a row does not hide its rounding. The gradient's reduction folds each
/// `ARROW_ROW_CHUNK` tile sequentially, adding up to `K` products per row into a
/// coordinate, and then combines the tile partials in a fixed tree, so its sequential
/// depth is at most `K · min(rows, ARROW_ROW_CHUNK) + tiles`.
pub fn row_kernel_gradient_accumulation<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    cache: &RowKernelCache<K>,
) -> GradientAccumulation {
    let p = cache.p;
    let (absolute_sums, _scratch) = par_reduce_rows(
        cache.n,
        || (vec![0.0_f64; p], vec![0.0_f64; p]),
        |(mut acc, mut product), row| {
            let g = &cache.gradients[row];
            for a in 0..K {
                let mut axis = [0.0_f64; K];
                axis[a] = g[a];
                product.iter_mut().for_each(|value| *value = 0.0);
                kern.jacobian_transpose_action(row, &axis, &mut product);
                for (total, value) in acc.iter_mut().zip(&product) {
                    *total += value.abs();
                }
            }
            (acc, product)
        },
        |(mut a, scratch), (b, _)| {
            for (total, value) in a.iter_mut().zip(&b) {
                *total += value;
            }
            (a, scratch)
        },
    );
    GradientAccumulation {
        accumulation_depth: K * cache.n.min(ARROW_ROW_CHUNK) + arrow_row_chunk_count(cache.n),
        absolute_sums: Array1::from_vec(absolute_sums),
    }
}

/// Log-likelihood from cached row kernels: ℓ = -Σ_i nll_i.
pub fn row_kernel_log_likelihood<const K: usize>(cache: &RowKernelCache<K>) -> f64 {
    -par_reduce_rows(cache.n, || 0.0_f64, |acc, row| acc + cache.nll[row], |a, b| a + b)
}

/// Dense Hessian assembly: H = Σ_i Jᵢᵀ Hᵢ Jᵢ.
///
/// Uses cached row Hessians and the family's sparse-aware pullback.
/// Only needed for inference paths (ALO, posterior covariance) that
/// require a factored Hessian.
pub fn row_kernel_hessian_dense<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    cache: &RowKernelCache<K>,
) -> Result<Array2<f64>, String> {
    kern.hessian_dense_override(&cache.hessians)
        .unwrap_or_else(|| Ok(row_kernel_hessian_dense_generic(kern, &cache.hessians)))
}

/// Generic per-row dense joint-Hessian pullback `H = Σ_i Jᵢᵀ Hᵢ Jᵢ`: the default body
/// of [`RowKernel::hessian_dense_override`], and what runs where a kernel declines it.
pub(crate) fn row_kernel_hessian_dense_generic<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    row_hessians: &[[[f64; K]; K]],
) -> Array2<f64> {
    let p = kern.n_coefficients();
    let n = row_hessians.len();
    par_reduce_rows(
        n,
        || Array2::<f64>::zeros((p, p)),
        |mut acc, row| {
            kern.add_pullback_hessian(row, &row_hessians[row], &mut acc);
            acc
        },
        |a, b| a + b,
    )
}

/// First directional derivative of the Hessian: ∂H/∂β[d_beta].
///
/// For each row, computes the third-order contracted derivative in
/// primary space, then pulls back to coefficient space. Returns a
/// dense p×p matrix consumed by the REML outer gradient.
pub fn row_kernel_directional_derivative<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    d_beta: &[f64],
) -> Result<Array2<f64>, String> {
    kern.directional_derivative_dense_override(d_beta)
        .unwrap_or_else(|| row_kernel_directional_derivative_generic(kern, d_beta))
}

/// Generic per-row first directional derivative of the Hessian ∂H/∂β[d_beta].
/// Default body of [`RowKernel::directional_derivative_dense_override`], and what runs
/// where a kernel declines it.
pub(crate) fn row_kernel_directional_derivative_generic<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    d_beta: &[f64],
) -> Result<Array2<f64>, String> {
    let n = kern.n_rows();
    let p = kern.n_coefficients();
    // First directional derivative consumes only the third-derivative cache.
    kern.warm_up_directional_caches(EvalMode::ValueAndGradient)?;
    par_try_reduce_rows(
        n,
        || Array2::<f64>::zeros((p, p)),
        |mut acc, row| -> Result<_, String> {
            let dir_k = kern.jacobian_action(row, d_beta);
            let third = kern.row_third_contracted(row, &dir_k)?;
            kern.add_pullback_hessian(row, &third, &mut acc);
            Ok(acc)
        },
        |a, b| Ok(a + b),
    )
}

/// Batched all-axes FIRST directional derivative: with the direction sweeping
/// every canonical axis `e_a`, return the `p` dense matrices
/// `{Hdot[e_a]}_{a=0..p}`.
///
/// The kernel's own [`RowKernel::directional_derivative_all_axes_dense_override`], or,
/// where it declines, one [`row_kernel_directional_derivative`] per unit axis on the
/// Rayon pool.
pub fn row_kernel_directional_derivative_all_axes<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized + Sync),
) -> Result<Vec<Array2<f64>>, String> {
    let p = kern.n_coefficients();
    if let Some(result) = kern.directional_derivative_all_axes_dense_override(p) {
        return result;
    }
    // Each axis is one independent sweep over the rows. The nested-BLAS guard keeps
    // its products sequential, and the ordered collection keeps the output that of a
    // serial axis loop.
    (0..p)
        .into_par_iter()
        .map(|a| {
            let mut axis = vec![0.0_f64; p];
            axis[a] = 1.0;
            gam_problem::with_nested_parallel(|| row_kernel_directional_derivative(kern, &axis))
        })
        .collect::<Result<Vec<_>, _>>()
}

/// Second directional derivative of the Hessian: ∂²H/∂β²[d_u, d_v].
///
/// For each row, computes the fourth-order contracted derivative in
/// primary space, then pulls back to coefficient space. Returns a
/// dense p×p matrix consumed by the REML outer Hessian.
pub fn row_kernel_second_directional_derivative<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    d_beta_u: &[f64],
    d_beta_v: &[f64],
) -> Result<Array2<f64>, String> {
    let n = kern.n_rows();
    let p = kern.n_coefficients();
    // Second directional derivative consumes the fourth-derivative cache (and
    // its third-derivative prerequisite): full outer-Hessian priming.
    kern.warm_up_directional_caches(EvalMode::ValueGradientHessian)?;
    par_try_reduce_rows(
        n,
        || Array2::<f64>::zeros((p, p)),
        |mut acc, row| -> Result<_, String> {
            let dir_u = kern.jacobian_action(row, d_beta_u);
            let dir_v = kern.jacobian_action(row, d_beta_v);
            let fourth = kern.row_fourth_contracted(row, &dir_u, &dir_v)?;
            kern.add_pullback_hessian(row, &fourth, &mut acc);
            Ok(acc)
        },
        |a, b| Ok(a + b),
    )
}

/// Batched all-axes second directional derivative: with `d_beta_u` fixed and the
/// second direction sweeping every canonical axis `e_a`, return the `p` dense
/// matrices `{H²dot[d_beta_u, e_a]}_{a=0..p}`.
///
/// The kernel's own [`RowKernel::second_directional_derivative_all_axes_dense_override`],
/// or, where it declines, one [`row_kernel_second_directional_derivative`] per unit axis
/// on the Rayon pool.
pub fn row_kernel_second_directional_derivative_all_axes<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized + Sync),
    d_beta_u: &[f64],
) -> Result<Vec<Array2<f64>>, String> {
    if let Some(result) = kern.second_directional_derivative_all_axes_dense_override(d_beta_u) {
        return result;
    }
    let p = kern.n_coefficients();
    // Each axis is one independent sweep over the rows. The nested-BLAS guard keeps
    // its products sequential, and the ordered collection keeps the output that of a
    // serial axis loop.
    (0..p)
        .into_par_iter()
        .map(|a| {
            let mut axis = vec![0.0_f64; p];
            axis[a] = 1.0;
            gam_problem::with_nested_parallel(|| {
                row_kernel_second_directional_derivative(kern, d_beta_u, &axis)
            })
        })
        .collect::<Result<Vec<_>, _>>()
}

/// The lines of a row-major tile of `J·F`, one for each row and primary.
fn tile_lines(values: &[f64], columns: usize) -> ArrayView2<'_, f64> {
    ArrayView2::from_shape((values.len() / columns, columns), values)
        .expect("a tile holds whole lines")
}

/// `Lᵀ·B·R` for `B = Σ_r J_rᵀ·T_r·J_r`, where `matrix(r, steps)` is the symmetric
/// `T_r` at the steps `steps[d] = J_r·directions[d]`. Without `left`, `L` is `R`.
///
/// A chunk of rows stacks its `J_r L` and its `T_r·J_r R`, a line for each row and primary, and
/// adds one matrix product. The chunks run in parallel and are added over a fixed tree, so the
/// result does not depend on the thread count, and no product with the whole design is held.
fn row_kernel_projected_product<const K: usize, const D: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    left: Option<ArrayView2<'_, f64>>,
    right: ArrayView2<'_, f64>,
    directions: [&[f64]; D],
    matrix: impl Fn(usize, &[[f64; K]; D]) -> Result<[[f64; K]; K], String> + Sync,
) -> Result<Array2<f64>, String> {
    let width = right.ncols();
    let height = left.map_or(width, |left| left.ncols());
    if height == 0 || width == 0 {
        return Ok(Array2::zeros((height, width)));
    }
    let directions = directions.map(|direction| {
        ArrayView2::from_shape((direction.len(), 1), direction).expect("a direction is one column")
    });
    let n = kern.n_rows();
    let product = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold_by_work(
        arrow_row_chunk_count(n),
        ARROW_ROW_CHUNK,
        |chunks| {
            gam_problem::with_nested_parallel(|| -> Result<Array2<f64>, String> {
                let mut sum = Array2::<f64>::zeros((height, width));
                for chunk in chunks {
                    let start = chunk * ARROW_ROW_CHUNK;
                    let end = (start + ARROW_ROW_CHUNK).min(n);
                    let tile = |factor| kern.jacobian_action_matrix_rows(factor, start, end);
                    let right_tile = tile(right);
                    let images = right_tile.as_slice().expect("a J·F tile is row-major");
                    let step_tiles = directions.map(tile);
                    let mut applied = vec![0.0_f64; images.len()];
                    let row_lines = images.chunks_exact(K * width);
                    for (local, (image, applied)) in
                        row_lines.zip(applied.chunks_exact_mut(K * width)).enumerate()
                    {
                        let steps = std::array::from_fn(|d| {
                            std::array::from_fn(|primary| step_tiles[d][[local, primary]])
                        });
                        let row_matrix = matrix(start + local, &steps)?;
                        for (entries, target) in row_matrix.iter().zip(applied.chunks_exact_mut(width)) {
                            for (entry, line) in entries.iter().zip(image.chunks_exact(width)) {
                                for (value, x) in target.iter_mut().zip(line) {
                                    *value += entry * x;
                                }
                            }
                        }
                    }
                    let left_tile = left.map(tile);
                    let left_images = left_tile
                        .as_ref()
                        .map_or(images, |tile| tile.as_slice().expect("a J·F tile is row-major"));
                    sum += &gam_linalg::faer_ndarray::fast_atb(
                        &tile_lines(left_images, height),
                        &tile_lines(&applied, width),
                    );
                }
                Ok(sum)
            })
        },
        |mut left, right| {
            left += &right;
            Ok(left)
        },
    )?;
    Ok(product.unwrap_or_else(|| Array2::zeros((height, width))))
}

/// `½(M + Mᵀ)`: a product rounds its two triangles in different orders, and a reader of the
/// curvature needs them equal.
fn symmetrized(matrix: &Array2<f64>) -> Array2<f64> {
    let mut symmetric = matrix + &matrix.t();
    symmetric *= 0.5;
    symmetric
}

/// Why [`all_axes_symmetric_tensor_pullback`] refused its inputs.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum AllAxesPullbackError {
    /// `tensors` does not hold one tensor per kernel row.
    #[error("all-axes tensor pullback: {tensors} tensors for {rows} rows")]
    TensorRowCount { tensors: usize, rows: usize },
    /// A row tile's `J·I` block is not `(rows in the tile) × P·p`.
    #[error("all-axes tensor pullback: J·I tile shape {got:?}, expected {expected:?}")]
    TileShape {
        got: (usize, usize),
        expected: (usize, usize),
    },
}

/// Pull back a symmetric per-row primary third tensor along every coefficient
/// axis: `Hdot[e_a] = Σ_i J_iᵀ T_i[J_i e_a] J_i` for every canonical axis `e_a`,
/// with `J_i` the row's Jacobian from [`RowKernel::jacobian_action_matrix_rows`].
/// Higher information derivatives first contract their fixed directions into
/// `tensors`, one tensor per row, so every order shares this one assembly. The
/// result is bit-identical at every thread count.
///
/// Two contracts, which the assembly does not check:
/// - Each `tensors[i]` must be FULLY symmetric in `(α, β, γ)`. Only one
///   representative of each sorted index triple is formed and then mirrored, so
///   a tensor symmetric in one pair alone comes out wrong by more than roundoff.
/// - The identity is the whole derivative only when the primaries are affine in
///   the coefficients, so `J_i` does not depend on them and the Hessian is
///   exactly `Σ_i J_iᵀ H_i J_i`. Otherwise it is the pullback part alone, and the
///   caller adds the terms carrying the primaries' own second derivatives.
pub(crate) fn all_axes_symmetric_tensor_pullback<const P: usize, R: RowKernel<P> + ?Sized>(
    kern: &R,
    tensors: &[[[[f64; P]; P]; P]],
) -> Result<Vec<Array2<f64>>, AllAxesPullbackError> {
    use faer::Accum;
    use faer::linalg::matmul::matmul;
    use gam_linalg::faer_ndarray::{FaerArrayView, array2_to_matmut};

    // Rows per tile: a tile's Jacobian rows and contracted weights stay
    // cache-resident through its GEMM.
    const ALL_AXES_PULLBACK_ROW_TILE: usize = 64;
    // At most this many row groups, and at most this many bytes of group
    // accumulators alive at once.
    const ALL_AXES_PULLBACK_MAX_GROUPS: usize = 64;
    const ALL_AXES_PULLBACK_ACCUMULATOR_BYTES: usize = 256 << 20;

    let p = kern.n_coefficients();
    let n = gam_math::jet_tower::RowProgram::n_rows(kern);
    if tensors.len() != n {
        return Err(AllAxesPullbackError::TensorRowCount {
            tensors: tensors.len(),
            rows: n,
        });
    }
    // For a symmetric T_i the axis derivatives form one fully symmetric
    // coefficient tensor
    //
    //   Hdot[e_a]_{jk} = D_{ajk} = Σ_i Σ_{αβγ} T_i[α][β][γ] J_i[α,a] J_i[β,j] J_i[γ,k],
    //
    // so only the pairs a ≤ j of its first two indices are formed. Per row,
    // V[β][γ][a] = Σ_α T[α][β][γ] J[α,a], then W_γ[(a,j)] = Σ_β V[β][γ][a] J[β,j],
    // and one GEMM per row tile adds Σ_{i,γ} W_iγ[(a,j)] J_i[γ,k]: 4·n·p³ flops
    // against 20·n·p³ for ten weighted Grams per axis. Each tile's Jacobian rows
    // are built in place from the designs, so J is never materialized and the
    // data a GEMM reads stays in cache.
    //
    // Tiles fold in index order inside a group, and groups sum in group order.
    // The group count depends only on the problem shape, never on the pool
    // width, so the result is bit-identical at every thread count.
    let pairs = p * (p + 1) / 2;
    let pair_offset = |a: usize| a * (2 * p - a + 1) / 2;
    let tile = ALL_AXES_PULLBACK_ROW_TILE;
    let n_tiles = n.div_ceil(tile);
    let group_bytes = (pairs * p).max(1) * std::mem::size_of::<f64>();
    let n_groups = (ALL_AXES_PULLBACK_ACCUMULATOR_BYTES / group_bytes)
        .clamp(1, ALL_AXES_PULLBACK_MAX_GROUPS)
        .min(n_tiles.max(1));
    let identity = Array2::<f64>::eye(p);
    let group_totals: Vec<Result<Array2<f64>, AllAxesPullbackError>> = (0..n_groups)
        .into_par_iter()
        .map(|group| {
            let mut total = Array2::<f64>::zeros((pairs, p));
            let mut weights = Array2::<f64>::zeros((P * tile, pairs));
            let mut stacked = Array2::<f64>::zeros((P * tile, p));
            let mut contracted = vec![0.0_f64; P * P * p];
            for tile_index in group * n_tiles / n_groups..(group + 1) * n_tiles / n_groups {
                let start = tile_index * tile;
                let end = (start + tile).min(n);
                let jacobian = kern.jacobian_action_matrix_rows(identity.view(), start, end);
                if jacobian.dim() != (end - start, P * p) {
                    return Err(AllAxesPullbackError::TileShape {
                        got: jacobian.dim(),
                        expected: (end - start, P * p),
                    });
                }
                // Row-major slices and one pass per output entry: each sum runs over
                // its primaries in index order from zero, as a zero-filled target
                // accumulated one primary at a time would, with no per-segment view
                // set-up in the inner loops.
                let jacobian = jacobian.as_standard_layout();
                let jacobian_flat = jacobian
                    .as_slice()
                    .expect("a standard-layout J·I tile is contiguous");
                let weights_flat = weights
                    .as_slice_mut()
                    .expect("the owned weight buffer is contiguous");
                let stacked_flat = stacked
                    .as_slice_mut()
                    .expect("the owned stacked-row buffer is contiguous");
                for local in 0..end - start {
                    let row = &jacobian_flat[local * P * p..][..P * p];
                    let tensor = &tensors[start + local];
                    let primary_rows: [&[f64]; P] =
                        std::array::from_fn(|primary| &row[primary * p..][..p]);
                    for beta in 0..P {
                        for gamma in 0..P {
                            let target = &mut contracted[(beta * P + gamma) * p..][..p];
                            for (a, value) in target.iter_mut().enumerate() {
                                let mut sum = 0.0;
                                for alpha in 0..P {
                                    sum += tensor[alpha][beta][gamma] * primary_rows[alpha][a];
                                }
                                *value = sum;
                            }
                        }
                    }
                    for gamma in 0..P {
                        let stacked_row = local * P + gamma;
                        stacked_flat[stacked_row * p..][..p].copy_from_slice(primary_rows[gamma]);
                        let weight_row = &mut weights_flat[stacked_row * pairs..][..pairs];
                        for a in 0..p {
                            let len = p - a;
                            let v: [f64; P] =
                                std::array::from_fn(|beta| contracted[(beta * P + gamma) * p + a]);
                            let tails: [&[f64]; P] =
                                std::array::from_fn(|beta| &primary_rows[beta][a..][..len]);
                            for (offset, value) in
                                weight_row[pair_offset(a)..][..len].iter_mut().enumerate()
                            {
                                let mut sum = 0.0;
                                for beta in 0..P {
                                    sum += v[beta] * tails[beta][offset];
                                }
                                *value = sum;
                            }
                        }
                    }
                }
                let used = (end - start) * P;
                let weights_used = weights.slice(s![..used, ..]);
                let stacked_used = stacked.slice(s![..used, ..]);
                let weights_view = FaerArrayView::new(&weights_used);
                let stacked_view = FaerArrayView::new(&stacked_used);
                matmul(
                    array2_to_matmut(&mut total),
                    Accum::Add,
                    weights_view.as_ref().transpose(),
                    stacked_view.as_ref(),
                    1.0,
                    faer::Par::Seq,
                );
            }
            Ok(total)
        })
        .collect();
    let mut total = Array2::<f64>::zeros((pairs, p));
    for group_total in group_totals {
        total += &group_total?;
    }
    // Every permutation of (a, j, k) reads the one representative at sorted
    // indices, so each axis matrix is exactly symmetric.
    Ok((0..p)
        .map(|a| {
            Array2::from_shape_fn((p, p), |(j, k)| {
                let mut index = [a, j, k];
                index.sort_unstable();
                total[[pair_offset(index[0]) + index[1] - index[0], index[2]]]
            })
        })
        .collect())
}

/// Contracted second derivative of the Hessian against a fixed coefficient-space
/// weight: `∇²_β tr(W · H(β))`, whose `(c, d)` entry is `tr(W · H''[e_c, e_d])`.
///
/// [`row_kernel_second_directional_derivative`] builds
/// `H''[u, v] = Σᵢ Jᵢᵀ T4ᵢ[Jᵢu, Jᵢv] Jᵢ` from the row's fourth-order contraction
/// through the row Jacobian. Contracting with `W` gives
/// `tr(W · H''[e_c, e_d]) = Σᵢ ⟨wᵢ, T4ᵢ[Jᵢe_c, Jᵢe_d]⟩` with `wᵢ = Jᵢ W Jᵢᵀ`, and the
/// full symmetry of the fourth derivative turns every row into one pullback
/// `Jᵢᵀ Mᵢ Jᵢ` with `Mᵢ = Σ_{a,b} wᵢ[a][b] · T4ᵢ[e_a, e_b]`. The fold therefore
/// contracts `K(K+1)/2` unit primary pairs per row and pulls back ONE K×K matrix,
/// where assembling the same matrix from `H''[e_c, e_d]` costs `p(p+1)/2` full-data
/// passes with a pullback on every row of each. The result is linear in `W`, and
/// `W` is never factorized, so signed (and non-symmetric) weights are exact.
pub(crate) fn row_kernel_contracted_trace_hessian<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    weight: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    let n = kern.n_rows();
    let p = kern.n_coefficients();
    if weight.dim() != (p, p) {
        return Err(format!(
            "row_kernel_contracted_trace_hessian: weight shape {:?}, expected ({p}, {p})",
            weight.dim(),
        ));
    }
    // The contraction reads the fourth-derivative cache: full outer-Hessian priming.
    kern.warm_up_directional_caches(EvalMode::ValueGradientHessian)?;
    par_try_reduce_rows(
        n,
        || Array2::<f64>::zeros((p, p)),
        |mut acc, row| -> Result<_, String> {
            // The row Jacobian `J_i` (K × p), one transpose action per primary.
            let mut jacobian = vec![0.0_f64; K * p];
            let mut unit = [0.0_f64; K];
            for (primary, jacobian_row) in jacobian.chunks_exact_mut(p).enumerate() {
                unit[primary] = 1.0;
                kern.jacobian_transpose_action(row, &unit, jacobian_row);
                unit[primary] = 0.0;
            }
            let jacobian = Array2::from_shape_vec((K, p), jacobian)
                .map_err(|error| format!("row_kernel_contracted_trace_hessian: {error}"))?;
            let row_weight = jacobian.dot(weight).dot(&jacobian.t());
            let row_weight = std::array::from_fn(|a| std::array::from_fn(|b| row_weight[[a, b]]));
            let contracted = row_fourth_trace(kern, row, &row_weight)?;
            kern.add_pullback_hessian(row, &contracted, &mut acc);
            Ok(acc)
        },
        |a, b| Ok(a + b),
    )
}

/// `(J_r F)(J_r F)ᵀ` for the rows `[start, end)`.
fn row_chunk_grams<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    factor: ArrayView2<'_, f64>,
    start: usize,
    end: usize,
) -> Vec<[[f64; K]; K]> {
    let rank = factor.ncols();
    let tile = kern.jacobian_action_matrix_rows(factor, start, end);
    (0..end - start)
        .map(|local| {
            let image = tile.row(local);
            let image = image.to_slice().expect("a J·F tile is row-major");
            let axes: [&[f64]; K] = std::array::from_fn(|a| &image[a * rank..][..rank]);
            let mut gram = [[0.0_f64; K]; K];
            for a in 0..K {
                for b in 0..=a {
                    gram[a][b] = axes[a].iter().zip(axes[b]).map(|(x, y)| x * y).sum();
                    gram[b][a] = gram[a][b];
                }
            }
            gram
        })
        .collect()
}

/// `Σ_r J_rᵀ T3_r[(J_r F)(J_r F)ᵀ]`, as one column. The third derivative is symmetric, so
/// `tr(Fᵀ·D_β H[d]·F)` is the product of this vector with `d`: one pass over the rows answers every
/// direction. The rows are summed by chunk in index order.
fn row_kernel_third_trace_gradient<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    factor: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    let p = kern.n_coefficients();
    let n = kern.n_rows();
    let partials = (0..arrow_row_chunk_count(n))
        .into_par_iter()
        .map(|chunk| {
            let start = chunk * ARROW_ROW_CHUNK;
            let end = (start + ARROW_ROW_CHUNK).min(n);
            gam_problem::with_nested_parallel(|| -> Result<_, String> {
                let mut slope = vec![0.0_f64; p];
                for (local, gram) in row_chunk_grams(kern, factor, start, end).iter().enumerate() {
                    let row = start + local;
                    kern.jacobian_transpose_action(row, &row_third_trace(kern, row, gram)?, &mut slope);
                }
                Ok(slope)
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut gradient = Array2::<f64>::zeros((p, 1));
    for partial in &partials {
        for (total, value) in gradient.iter_mut().zip(partial) {
            *total += value;
        }
    }
    Ok(gradient)
}

/// `T3ᵢ[W]`: the row's third derivative contracted with a K×K weight on two of its slots,
/// `Σ_{a,b} W[a][b]·∂³ℓᵢ/(∂p_a ∂p_b ∂p_c)` for each primary `c`.
fn row_third_trace<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    row: usize,
    weight: &[[f64; K]; K],
) -> Result<[f64; K], String> {
    let mut trace = [0.0_f64; K];
    let mut unit = [0.0_f64; K];
    for (c, value) in trace.iter_mut().enumerate() {
        unit[c] = 1.0;
        let third = kern.row_third_contracted(row, &unit)?;
        unit[c] = 0.0;
        for (weight, third) in weight.as_flattened().iter().zip(third.as_flattened()) {
            *value += weight * third;
        }
    }
    Ok(trace)
}

/// `T4ᵢ[W]`: the row's fourth derivative contracted with a K×K weight on two of its slots,
/// `Σ_{a,b} W[a][b]·T4ᵢ[e_a, e_b]`, from one contraction per unordered pair of primaries.
fn row_fourth_trace<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    row: usize,
    weight: &[[f64; K]; K],
) -> Result<[[f64; K]; K], String> {
    let mut contracted = [[0.0_f64; K]; K];
    let mut direction_a = [0.0_f64; K];
    let mut direction_b = [0.0_f64; K];
    for a in 0..K {
        direction_a[a] = 1.0;
        for b in a..K {
            // `T4ᵢ[e_a, e_b] = T4ᵢ[e_b, e_a]`, so the off-diagonal pair carries both
            // entries of the weight.
            let pair_weight = if a == b { weight[a][a] } else { weight[a][b] + weight[b][a] };
            if pair_weight == 0.0 {
                continue;
            }
            direction_b[b] = 1.0;
            let fourth = kern.row_fourth_contracted(row, &direction_a, &direction_b)?;
            direction_b[b] = 0.0;
            for x in 0..K {
                for y in 0..K {
                    contracted[x][y] += pair_weight * fourth[x][y];
                }
            }
        }
        direction_a[a] = 0.0;
    }
    Ok(contracted)
}

/// `tr(Fᵀ·(D_β H[uᵢ] + D²_β H[d_a, d_b])·F)` for each `i`, with `uᵢ` the `i`-th column of
/// `second_modes`, `(a, b) = pairs[i]` and `d_a` the `a`-th column of `directions`.
///
/// With `G_r = (J_r F)(J_r F)ᵀ` this is `Σ_r (T3_r[G_r]·J_r uᵢ + J_r d_a · T4_r[G_r] · J_r d_b)`.
/// No contraction with `G_r` depends on the pair. One pass over the rows therefore leaves the
/// coefficient vector `Σ_r J_rᵀ T3_r[G_r]` and one matrix over the directions, and every pair
/// is read off those two; an operator for each pair takes a pass over the rows for each of them.
/// The rows are summed by chunk in index order, so the result does not depend on the thread count.
pub(crate) fn row_kernel_second_correction_traces<const K: usize>(
    kern: &(impl RowKernel<K> + ?Sized),
    factor: &Array2<f64>,
    second_modes: &Array2<f64>,
    directions: &Array2<f64>,
    pairs: &[(usize, usize)],
) -> Result<Array1<f64>, String> {
    let p = kern.n_coefficients();
    let width = directions.ncols();
    if factor.nrows() != p || second_modes.nrows() != p || directions.nrows() != p {
        return Err(format!(
            "row-kernel second correction traces: factor, modes and directions have {}, {} and {} \
             rows, expected {p}",
            factor.nrows(),
            second_modes.nrows(),
            directions.nrows(),
        ));
    }
    if second_modes.ncols() != pairs.len() || pairs.iter().any(|&(a, b)| a.max(b) >= width) {
        return Err(format!(
            "row-kernel second correction traces: {} modes and {width} directions do not match \
             {} pairs",
            second_modes.ncols(),
            pairs.len(),
        ));
    }
    kern.warm_up_directional_caches(EvalMode::ValueGradientHessian)?;
    let n = kern.n_rows();
    let partials = (0..arrow_row_chunk_count(n))
        .into_par_iter()
        .map(|chunk| {
            let start = chunk * ARROW_ROW_CHUNK;
            let end = (start + ARROW_ROW_CHUNK).min(n);
            gam_problem::with_nested_parallel(|| -> Result<_, String> {
                let grams = row_chunk_grams(kern, factor.view(), start, end);
                let moved = kern.jacobian_action_matrix_rows(directions.view(), start, end);
                let mut slope = vec![0.0_f64; p];
                let mut curvature = Array2::<f64>::zeros((width, width));
                for (local, gram) in grams.iter().enumerate() {
                    let row = start + local;
                    let third = row_third_trace(kern, row, gram)?;
                    kern.jacobian_transpose_action(row, &third, &mut slope);
                    let fourth = row_fourth_trace(kern, row, gram)?;
                    let step = moved.row(local);
                    for b in 0..width {
                        let applied: [f64; K] = std::array::from_fn(|x| {
                            (0..K).map(|y| fourth[x][y] * step[y * width + b]).sum()
                        });
                        for a in 0..=b {
                            curvature[[a, b]] +=
                                (0..K).map(|x| step[x * width + a] * applied[x]).sum::<f64>();
                        }
                    }
                }
                Ok((Array1::from_vec(slope), curvature))
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut slope = Array1::<f64>::zeros(p);
    let mut curvature = Array2::<f64>::zeros((width, width));
    for (slope_part, curvature_part) in &partials {
        slope += slope_part;
        curvature += curvature_part;
    }
    Ok(pairs
        .iter()
        .zip(second_modes.columns())
        .map(|(&(a, b), mode)| slope.dot(&mode) + curvature[[a.min(b), a.max(b)]])
        .collect())
}

/// A row kernel whose row program lowers the fifth order.
///
/// Only a family that declares the third information derivative available has
/// this channel. It is therefore a separate capability, not a declining default
/// on [`RowKernel`].
pub(crate) trait RowKernelFifth<const K: usize>: RowKernel<K> {
    /// Fifth-order contracted derivative along every primary axis:
    /// `∂⁵ℓ_i / (∂p_z ∂p_a ∂p_b ∂[dir_u] ∂[dir_v])`, indexed `[z][a][b]`.
    ///
    /// Returns the K×K×K tensor of fifth derivatives contracted with two
    /// primary-space directions. Used for the third directional derivative of
    /// the Hessian a Jeffreys-augmented REML outer Hessian reads.
    fn row_fifth_contracted_all_axes(
        &self,
        row: usize,
        dir_u: &[f64; K],
        dir_v: &[f64; K],
    ) -> Result<[[[f64; K]; K]; K], String>;
}

/// Batched all-axes third directional derivative of the Hessian: with
/// `d_beta_u` and `d_beta_v` fixed and the third direction sweeping every
/// canonical axis `e_a`, return the `p` dense matrices
/// `{H³dot[d_beta_u, d_beta_v, e_a]}_{a=0..p}`.
///
/// Each row's fifth-order derivative contracted with the fixed pair is built
/// once through [`RowKernelFifth::row_fifth_contracted_all_axes`]; every axis then
/// contracts that tensor with the row Jacobian's column `J_i e_a` and pulls the
/// K×K result back, so the row program runs once per row, not once per axis.
///
/// The rows are walked in order, one chunk at a time, and every axis adds a chunk
/// into its own output matrix. So the memory is the `p³` output and one chunk of
/// row data, whatever the row count, and the sum does not depend on the worker count.
pub(crate) fn row_kernel_third_directional_derivative_all_axes<const K: usize>(
    kern: &(impl RowKernelFifth<K> + ?Sized + Sync),
    d_beta_u: &[f64],
    d_beta_v: &[f64],
) -> Result<Vec<Array2<f64>>, String> {
    let n = kern.n_rows();
    let p = kern.n_coefficients();
    if d_beta_u.len() != p || d_beta_v.len() != p {
        return Err(format!(
            "row_kernel_third_directional_derivative_all_axes: directions have {} / {} \
             entries, expected {p}",
            d_beta_u.len(),
            d_beta_v.len(),
        ));
    }
    kern.warm_up_directional_caches(EvalMode::ValueGradientHessian)?;
    let mut axes = vec![Array2::<f64>::zeros((p, p)); p];
    for start in (0..n).step_by(ARROW_ROW_CHUNK) {
        let chunk = (start..(start + ARROW_ROW_CHUNK).min(n))
            .into_par_iter()
            .map(|row| {
                let dir_u = kern.jacobian_action(row, d_beta_u);
                let dir_v = kern.jacobian_action(row, d_beta_v);
                let fifth = kern.row_fifth_contracted_all_axes(row, &dir_u, &dir_v)?;
                // The row Jacobian `J_i` (K × p), one transpose action per primary.
                let mut jacobian = vec![0.0_f64; K * p];
                let mut unit = [0.0_f64; K];
                for (primary, jacobian_row) in jacobian.chunks_exact_mut(p).enumerate() {
                    unit[primary] = 1.0;
                    kern.jacobian_transpose_action(row, &unit, jacobian_row);
                    unit[primary] = 0.0;
                }
                Ok((row, fifth, jacobian))
            })
            .collect::<Result<Vec<_>, String>>()?;
        axes.par_iter_mut().enumerate().for_each(|(axis, target)| {
            for (row, fifth, jacobian) in &chunk {
                let mut contracted = [[0.0_f64; K]; K];
                let mut reached = false;
                for (primary, slab) in fifth.iter().enumerate() {
                    let weight = jacobian[primary * p + axis];
                    if weight == 0.0 {
                        continue;
                    }
                    reached = true;
                    for a in 0..K {
                        for b in 0..K {
                            contracted[a][b] += weight * slab[a][b];
                        }
                    }
                }
                if reached {
                    kern.add_pullback_hessian(*row, &contracted, target);
                }
            }
        });
    }
    Ok(axes)
}

struct RowKernelDirectionalDerivativeOperator<const K: usize, T: RowKernel<K>> {
    kern: Arc<T>,
    direction: Vec<f64>,
    p: usize,
}

impl<const K: usize, T: RowKernel<K>> HyperOperator
    for RowKernelDirectionalDerivativeOperator<K, T>
{
    fn dim(&self) -> usize {
        self.p
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        let direction = v
            .as_slice()
            .expect("row-kernel directional derivative operator requires contiguous input");
        let out = par_reduce_rows(
            self.kern.n_rows(),
            || vec![0.0_f64; self.p],
            |mut acc, row| {
                let dir_k = self.kern.jacobian_action(row, &self.direction);
                let vec_k = self.kern.jacobian_action(row, direction);
                let third = self
                    .kern
                    .row_third_contracted(row, &dir_k)
                    .expect("row-kernel third contraction should succeed for validated directions");
                let mut action = [0.0_f64; K];
                for a in 0..K {
                    let mut sum = 0.0;
                    for b in 0..K {
                        sum += third[a][b] * vec_k[b];
                    }
                    action[a] = sum;
                }
                self.kern.jacobian_transpose_action(row, &action, &mut acc);
                acc
            },
            |mut left, right| {
                for idx in 0..left.len() {
                    left[idx] += right[idx];
                }
                left
            },
        );
        Array1::from_vec(out)
    }

    /// `tr(Fᵀ·B·F)`, which is linear in the direction, see [`row_kernel_third_trace_gradient`].
    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        self.trace_along(&self.trace_gradient(factor))
    }

    /// The trace's gradient does not depend on the direction. The operators of one kernel
    /// therefore share it through the cache, and only the first of them walks the rows.
    fn trace_projected_factor_cached(
        &self,
        factor: &Array2<f64>,
        cache: &ProjectedFactorCache,
    ) -> f64 {
        let kernel = Arc::as_ptr(&self.kern) as *const () as usize;
        let key = ProjectedFactorKey::from_factor_view(kernel, factor.view());
        self.trace_along(&cache.get_or_insert_with(key, || self.trace_gradient(factor)))
    }

    fn mul_mat(&self, factor: &Array2<f64>) -> Array2<f64> {
        self.projected_product(Some(Array2::eye(self.p).view()), factor.view())
    }

    fn mul_basis_columns_into(&self, start: usize, mut out: ArrayViewMut2<'_, f64>) {
        let identity = Array2::<f64>::eye(self.p);
        let columns = identity.slice(s![.., start..start + out.ncols()]);
        out.assign(&self.projected_product(Some(identity.view()), columns));
    }

    fn projected_matrix(&self, factor: &Array2<f64>) -> Array2<f64> {
        symmetrized(&self.projected_product(None, factor.view()))
    }

    fn to_dense(&self) -> Array2<f64> {
        row_kernel_directional_derivative(&*self.kern, &self.direction)
            .expect("row-kernel directional derivative dense materialization should succeed")
    }

    fn is_implicit(&self) -> bool {
        true
    }
}

impl<const K: usize, T: RowKernel<K>> RowKernelDirectionalDerivativeOperator<K, T> {
    /// `Lᵀ·B·R` of this operator, see [`row_kernel_projected_product`].
    fn projected_product(
        &self,
        left: Option<ArrayView2<'_, f64>>,
        right: ArrayView2<'_, f64>,
    ) -> Array2<f64> {
        row_kernel_projected_product(
            &*self.kern,
            left,
            right,
            [self.direction.as_slice()],
            |row, [step]| self.kern.row_third_contracted(row, step),
        )
        .expect("row-kernel third contraction should succeed for validated directions")
    }

    fn trace_gradient(&self, factor: &Array2<f64>) -> Array2<f64> {
        row_kernel_third_trace_gradient(&*self.kern, factor.view())
            .expect("row-kernel third contraction should succeed for the unit directions")
    }

    fn trace_along(&self, gradient: &Array2<f64>) -> f64 {
        self.direction.iter().zip(gradient).map(|(step, slope)| step * slope).sum()
    }
}

struct RowKernelSecondDirectionalDerivativeOperator<const K: usize, T: RowKernel<K>> {
    kern: Arc<T>,
    direction_u: Vec<f64>,
    direction_v: Vec<f64>,
    p: usize,
}

impl<const K: usize, T: RowKernel<K>> HyperOperator
    for RowKernelSecondDirectionalDerivativeOperator<K, T>
{
    fn dim(&self) -> usize {
        self.p
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        let direction = v
            .as_slice()
            .expect("row-kernel second directional derivative operator requires contiguous input");
        let out = par_reduce_rows(
            self.kern.n_rows(),
            || vec![0.0_f64; self.p],
            |mut acc, row| {
                let dir_u = self.kern.jacobian_action(row, &self.direction_u);
                let dir_v = self.kern.jacobian_action(row, &self.direction_v);
                let vec_k = self.kern.jacobian_action(row, direction);
                let fourth = self.kern.row_fourth_contracted(row, &dir_u, &dir_v).expect(
                    "row-kernel fourth contraction should succeed for validated directions",
                );
                let mut action = [0.0_f64; K];
                for a in 0..K {
                    let mut sum = 0.0;
                    for b in 0..K {
                        sum += fourth[a][b] * vec_k[b];
                    }
                    action[a] = sum;
                }
                self.kern.jacobian_transpose_action(row, &action, &mut acc);
                acc
            },
            |mut left, right| {
                for idx in 0..left.len() {
                    left[idx] += right[idx];
                }
                left
            },
        );
        Array1::from_vec(out)
    }

    /// `tr(Fᵀ·B·F) = Σ_r ⟨T_r, (J_r F)(J_r F)ᵀ⟩`: one contraction of the row's fourth
    /// derivative for all columns of `F`.
    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        let kern = &*self.kern;
        let directions = Array2::from_shape_fn((self.p, 2), |(i, side)| {
            if side == 0 { self.direction_u[i] } else { self.direction_v[i] }
        });
        let n = kern.n_rows();
        deterministic_chunked_sum(n, |chunk| {
            let start = chunk * ARROW_ROW_CHUNK;
            let end = (start + ARROW_ROW_CHUNK).min(n);
            gam_problem::with_nested_parallel(|| {
                let grams = row_chunk_grams(kern, factor.view(), start, end);
                let moved = kern.jacobian_action_matrix_rows(directions.view(), start, end);
                let mut sum = 0.0_f64;
                for (local, gram) in grams.iter().enumerate() {
                    let step_u: [f64; K] = std::array::from_fn(|a| moved[[local, 2 * a]]);
                    let step_v: [f64; K] = std::array::from_fn(|a| moved[[local, 2 * a + 1]]);
                    let fourth = kern
                        .row_fourth_contracted(start + local, &step_u, &step_v)
                        .expect("row-kernel fourth contraction should succeed for validated directions");
                    for (entry, weight) in fourth.as_flattened().iter().zip(gram.as_flattened()) {
                        sum += entry * weight;
                    }
                }
                sum
            })
        })
    }

    fn mul_mat(&self, factor: &Array2<f64>) -> Array2<f64> {
        self.projected_product(Some(Array2::eye(self.p).view()), factor.view())
    }

    fn mul_basis_columns_into(&self, start: usize, mut out: ArrayViewMut2<'_, f64>) {
        let identity = Array2::<f64>::eye(self.p);
        let columns = identity.slice(s![.., start..start + out.ncols()]);
        out.assign(&self.projected_product(Some(identity.view()), columns));
    }

    fn projected_matrix(&self, factor: &Array2<f64>) -> Array2<f64> {
        symmetrized(&self.projected_product(None, factor.view()))
    }

    fn to_dense(&self) -> Array2<f64> {
        row_kernel_second_directional_derivative(&*self.kern, &self.direction_u, &self.direction_v)
            .expect("row-kernel second directional derivative dense materialization should succeed")
    }

    fn is_implicit(&self) -> bool {
        true
    }
}

impl<const K: usize, T: RowKernel<K>> RowKernelSecondDirectionalDerivativeOperator<K, T> {
    /// `Lᵀ·B·R` of this operator, see [`row_kernel_projected_product`].
    fn projected_product(
        &self,
        left: Option<ArrayView2<'_, f64>>,
        right: ArrayView2<'_, f64>,
    ) -> Array2<f64> {
        row_kernel_projected_product(
            &*self.kern,
            left,
            right,
            [self.direction_u.as_slice(), self.direction_v.as_slice()],
            |row, [step_u, step_v]| self.kern.row_fourth_contracted(row, step_u, step_v),
        )
        .expect("row-kernel fourth contraction should succeed for validated directions")
    }
}

// ── Workspace adapter ────────────────────────────────────────────────

/// Generic adapter: any `RowKernel<K>` + its cache → `ExactNewtonJointHessianWorkspace`.
///
/// Plugs into the existing solver without any solver-side changes.
pub struct RowKernelHessianWorkspace<const K: usize, T: RowKernel<K>> {
    kern: Arc<T>,
    cache: RowKernelCache<K>,
    /// One authoritative dense pullback for this workspace's fixed β. Several consumers in one Newton cycle need the identical H
    /// (solve source, Jeffreys value, accepted-mode certificate); rebuilding it
    /// from the same immutable row cache is pure duplicate work.
    dense_hessian: OnceLock<Result<Array2<f64>, String>>,
}

impl<const K: usize, T: RowKernel<K>> RowKernelHessianWorkspace<K, T> {
    /// Evaluate every row at the kernel's β.
    ///
    /// The caches of the contracted third and fourth derivatives are not primed here: the
    /// inner Newton iterations build this workspace for plain gradients and Hessians and
    /// never read them. The outer search asks for them once through
    /// `warm_up_outer_caches_for_mode`, before its parallel pass over the coordinates.
    pub fn new(kern: T) -> Result<Self, String> {
        let kern = Arc::new(kern);
        let cache = build_row_kernel_cache(&*kern)?;
        Ok(Self {
            kern,
            cache,
            dense_hessian: OnceLock::new(),
        })
    }
}

impl<const K: usize, T: RowKernel<K> + 'static> ExactNewtonJointHessianWorkspace
    for RowKernelHessianWorkspace<K, T>
{
    fn warm_up_outer_caches_for_mode(&self, eval_mode: EvalMode) -> Result<(), String> {
        // Forward to the kernel: any per-row third/fourth-contracted jet
        // cache it keeps gets primed here, at the top-level rayon site
        // where the outer-eval `compute_dh`/`compute_d2h` closures are
        // wired up. Called exactly once per outer iter, far outside the
        // ext-coord `par_iter`, so the cache build's `par_iter` enjoys
        // full 8-core parallelism instead of a single lock-holder worker.
        //
        // gam#979: forward `eval_mode` so a value-only probe (line search,
        // seed screen) primes nothing, and a
        // first-order (`ValueAndGradient`) eval primes only the third-
        // derivative cache its `coord_corrections` trace consumes — skipping
        // the fourth-derivative outer-Hessian cache that only `ValueGradientHessian`
        // reads. At biobank scale this is the dominant per-eval `O(n)` jet pass.
        self.kern.warm_up_directional_caches(eval_mode)
    }

    fn joint_log_likelihood_evaluation(&self) -> Result<Option<f64>, String> {
        Ok(Some(row_kernel_log_likelihood(&self.cache)))
    }

    fn joint_gradient_evaluation(
        &self,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: row_kernel_log_likelihood(&self.cache),
            gradient: -row_kernel_gradient(&*self.kern, &self.cache),
        }))
    }

    fn joint_gradient_accumulation(&self) -> Result<Option<GradientAccumulation>, String> {
        Ok(Some(row_kernel_gradient_accumulation(&*self.kern, &self.cache)))
    }

    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        // The cached row-kernel state already encodes everything needed to
        // accumulate the dense joint Hessian in one row pass via
        // `row_kernel_hessian_dense`. Without this override the trace path
        // calls `materialize_joint_hessian_source`, which
        // rebuilds the same dense matrix by applying the Hv operator to
        // every canonical basis vector: a `p * O(n*K^2)` redundant
        // re-stream of the row data. At large scale (n~320k, p~200) that
        // is hundreds of seconds of pure waste per outer-Hessian build.
        //
        // The workspace is immutable and belongs to one β,
        // so every dense consumer must see the same matrix. Cache both success
        // and failure: a structural assembly error is equally deterministic and
        // must not trigger repeated expensive retries inside one Newton cycle.
        self.dense_hessian
            .get_or_init(|| row_kernel_hessian_dense(&*self.kern, &self.cache))
            .clone()
            .map(Some)
    }

    fn hessian_matvec_available(&self) -> bool {
        true
    }

    fn hessian_matvec(&self, v: &Array1<f64>) -> Result<Option<Array1<f64>>, String> {
        let sl = v.as_slice().ok_or("hessian_matvec: non-contiguous input")?;
        Ok(Some(row_kernel_hessian_matvec(&*self.kern, &self.cache, sl)))
    }

    fn hessian_matvec_into(&self, v: &Array1<f64>, out: &mut Array1<f64>) -> Result<bool, String> {
        let result = self
            .hessian_matvec(v)?
            .ok_or_else(|| "row-kernel hessian_matvec unexpectedly unavailable".to_string())?;
        if result.len() != out.len() {
            return Err(format!(
                "row-kernel hessian_matvec_into: result length {} != out length {}",
                result.len(),
                out.len()
            ));
        }
        out.assign(&result);
        Ok(true)
    }

    fn hessian_diagonal(&self) -> Result<Option<Array1<f64>>, String> {
        Ok(Some(row_kernel_hessian_diagonal(&*self.kern, &self.cache)))
    }

    fn directional_derivative(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let sl = d_beta_flat
            .as_slice()
            .ok_or("directional_derivative: non-contiguous input")?;
        row_kernel_directional_derivative(&*self.kern, sl).map(Some)
    }

    fn directional_derivative_all_axes(
        &self,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        // The workspace already owns the row kernel and its current-beta cache.
        // Dispatch through the kernel's batched hook so rigid survival/BMS can
        // build direction-independent row towers once for the entire basis
        // sweep instead of reconstructing family state per axis.
        row_kernel_directional_derivative_all_axes(&*self.kern).map(Some)
    }

    fn directional_derivative_operator(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        let direction = d_beta_flat
            .as_slice()
            .ok_or("directional_derivative_operator: non-contiguous input")?
            .to_vec();
        Ok(Some(Arc::new(RowKernelDirectionalDerivativeOperator {
            kern: Arc::clone(&self.kern),
            direction,
            p: self.cache.p,
        })))
    }

    fn second_directional_derivative(
        &self,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let su = d_beta_u
            .as_slice()
            .ok_or("second_directional_derivative: non-contiguous u")?;
        let sv = d_beta_v
            .as_slice()
            .ok_or("second_directional_derivative: non-contiguous v")?;
        row_kernel_second_directional_derivative(&*self.kern, su, sv).map(Some)
    }

    fn second_directional_derivative_operator(
        &self,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        let direction_u = d_beta_u
            .as_slice()
            .ok_or("second_directional_derivative_operator: non-contiguous u")?
            .to_vec();
        let direction_v = d_beta_v
            .as_slice()
            .ok_or("second_directional_derivative_operator: non-contiguous v")?
            .to_vec();
        Ok(Some(Arc::new(
            RowKernelSecondDirectionalDerivativeOperator {
                kern: Arc::clone(&self.kern),
                direction_u,
                direction_v,
                p: self.cache.p,
            },
        )))
    }

    fn projected_second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Option<Array1<f64>>, String> {
        row_kernel_second_correction_traces(
            &*self.kern,
            factor,
            second_modes,
            directions,
            pairs,
        )
        .map(Some)
    }
}

#[cfg(test)]
mod gram_inner_contraction_tests {
    use super::*;
    use crate::custom_family::exact_newton_joint_hessian_from_workspace;
    use gam_problem::ProjectedFactorCache;
    use ndarray::Array2;

    #[test]
    fn pack_jf_axes_places_blocks_in_primary_axis_order() {
        let axis0 = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let axis2 = Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap();

        let packed = row_kernel_pack_jf_axes::<3>(2, 2, [(2, axis2), (0, axis0)]);

        assert_eq!(packed.dim(), (2, 6));
        assert_eq!(
            packed,
            Array2::from_shape_vec(
                (2, 6),
                vec![1.0, 2.0, 0.0, 0.0, 5.0, 6.0, 3.0, 4.0, 0.0, 0.0, 7.0, 8.0,],
            )
            .unwrap()
        );
    }

    /// Synthetic K=4 row kernel: dense `(n × p)` design `X` per primary scalar
    /// (so each row's Jacobian is a sparse-style stack of K row vectors) and one
    /// quartic [`gam_math::jet_tower::RowProgram`] supplying every calculus
    /// channel. The operators' traces are compared with an independent contraction
    /// loop over it.
    struct SyntheticKernel {
        n: usize,
        p: usize,
        // Designs[k]: n × p, contributes the k-th primary scalar.
        designs: [Array2<f64>; 4],
    }

    impl SyntheticKernel {
        fn new(n: usize, p: usize, seed: u64) -> Self {
            let mut s = seed;
            let mut next = || -> f64 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f64 / (u32::MAX as f64)) - 0.5
            };
            let mut mk = || -> Array2<f64> { Array2::from_shape_fn((n, p), |_| next()) };
            let d0 = mk();
            let d1 = mk();
            let d2 = mk();
            let d3 = mk();
            Self {
                n,
                p,
                designs: [d0, d1, d2, d3],
            }
        }
    }

    impl gam_math::jet_tower::RowProgram<4> for SyntheticKernel {
        fn n_rows(&self) -> usize {
            self.n
        }

        fn primaries(&self, row: usize) -> Result<[f64; 4], String> {
            if row >= self.n {
                return Err(format!("synthetic row {row} outside n={}", self.n));
            }
            let width = self.p.max(1) as f64;
            Ok(std::array::from_fn(|axis| {
                self.designs[axis].row(row).sum() / width
            }))
        }

        fn eval<S: gam_math::jet_scalar::JetScalar<4>>(
            &self,
            row: usize,
            p: &[S; 4],
        ) -> Result<S, String> {
            if row >= self.n {
                return Err(format!("synthetic row {row} outside n={}", self.n));
            }
            // A genuine quartic scalar program gives the workspace tests
            // nonzero, mutually consistent V/G/H/t3/t4 channels. The old test
            // fixture authored unrelated arbitrary tensors and therefore could
            // not satisfy the RowProgram-enforced production contract.
            let row_scale = 1.0 + row as f64 * 1.0e-3;
            let mut out = S::constant(0.0);
            for axis in 0..4 {
                let x = p[axis];
                let x2 = x.mul(&x);
                let x3 = x2.mul(&x);
                let x4 = x2.mul(&x2);
                out = out
                    .add(&x2.scale(0.5 * row_scale * (axis + 1) as f64))
                    .add(&x3.scale((0.07 + 0.01 * axis as f64) / 6.0))
                    .add(&x4.scale((0.03 + 0.005 * axis as f64) / 24.0));
            }
            for left in 0..4 {
                for right in (left + 1)..4 {
                    let left2 = p[left].mul(&p[left]);
                    let right2 = p[right].mul(&p[right]);
                    let cubic = left2.mul(&p[right]);
                    let quartic = left2.mul(&right2);
                    let pair_scale = 1.0 + (left + right) as f64 * 0.1;
                    out = out
                        .add(&cubic.scale(0.015 * pair_scale))
                        .add(&quartic.scale(0.004 * pair_scale));
                }
            }
            Ok(out)
        }
    }

    impl RowKernel<4> for SyntheticKernel {
        fn n_coefficients(&self) -> usize {
            self.p
        }
        fn jacobian_action(&self, row: usize, d_beta: &[f64]) -> [f64; 4] {
            let mut out = [0.0_f64; 4];
            for k in 0..4 {
                let design_row = self.designs[k].row(row);
                let mut s = 0.0_f64;
                for j in 0..self.p {
                    s += design_row[j] * d_beta[j];
                }
                out[k] = s;
            }
            out
        }
        fn jacobian_transpose_action(&self, row: usize, v: &[f64; 4], out: &mut [f64]) {
            for k in 0..4 {
                let design_row = self.designs[k].row(row);
                for j in 0..self.p {
                    out[j] += design_row[j] * v[k];
                }
            }
        }
        fn add_pullback_hessian(&self, row: usize, h: &[[f64; 4]; 4], target: &mut Array2<f64>) {
            for a in 0..4 {
                let row_a = self.designs[a].row(row);
                for b in 0..4 {
                    let scale = h[a][b];
                    if scale == 0.0 {
                        continue;
                    }
                    let row_b = self.designs[b].row(row);
                    for i in 0..self.p {
                        for j in 0..self.p {
                            target[[i, j]] += scale * row_a[i] * row_b[j];
                        }
                    }
                }
            }
        }
        fn add_diagonal_quadratic(&self, row: usize, h: &[[f64; 4]; 4], diag: &mut [f64]) {
            for j in 0..self.p {
                let mut acc = 0.0;
                for a in 0..4 {
                    let x_a = self.designs[a][[row, j]];
                    for b in 0..4 {
                        acc += h[a][b] * x_a * self.designs[b][[row, j]];
                    }
                }
                diag[j] += acc;
            }
        }
    }

    #[test]
    fn gradient_accumulation_sums_each_rows_formed_term_in_absolute_value_2976() {
        let (n, p) = (64, 8);
        // The synthetic designs draw every entry from [−0.5, 0), and on this kernel
        // every product then shares a sign within its coordinate: absolute and
        // signed sums agreed to rounding. Alternating the design's sign
        // across rows and columns gives each coordinate products of both signs.
        let mut kernel = SyntheticKernel::new(n, p, 0x2976);
        for design in kernel.designs.iter_mut() {
            for ((row, column), entry) in design.indexed_iter_mut() {
                if (row + column) % 2 == 0 {
                    *entry = -*entry;
                }
            }
        }
        let cache = build_row_kernel_cache(&kernel).expect("row-kernel cache");
        let gradient = row_kernel_gradient(&kernel, &cache);
        let accumulation = row_kernel_gradient_accumulation(&kernel, &cache);
        // Independent reference: every product through the four design rows, in
        // absolute value, summed serially.
        let mut reference = vec![0.0_f64; p];
        for row in 0..n {
            let g = cache.gradients[row];
            for (j, total) in reference.iter_mut().enumerate() {
                for (axis, design) in kernel.designs.iter().enumerate() {
                    *total += (design[[row, j]] * g[axis]).abs();
                }
            }
        }
        // 64 rows fit one tile: four products per row, then one tile partial.
        assert_eq!(accumulation.accumulation_depth, 4 * n + 1);
        for (j, &expected) in reference.iter().enumerate() {
            // Two orderings of the same non-negative products: each carries at most
            // its own accumulation band.
            let gap = (accumulation.absolute_sums[j] - expected).abs();
            assert!(
                gap <= 2.0 * gam_linalg::roundoff::accumulation_band(4 * n, expected),
                "coordinate {j}: accumulation {} against the serial reference {expected} \
                 (gap {gap:.3e})",
                accumulation.absolute_sums[j]
            );
        }
        // The rows cancel, so the absolute sum exceeds the assembled gradient's
        // magnitude: a signed sum would equal it.
        assert!(
            (0..p).any(|j| {
                accumulation.absolute_sums[j] - gradient[j].abs()
                    > gam_linalg::roundoff::accumulation_band(n, accumulation.absolute_sums[j])
            }),
            "no coordinate's absolute sum exceeds its assembled gradient"
        );
        let workspace = RowKernelHessianWorkspace::new(kernel).expect("workspace");
        let published = workspace
            .joint_gradient_accumulation()
            .expect("the row-kernel workspace measures its summands")
            .expect("the row-kernel workspace publishes an accumulation");
        assert_eq!(published.accumulation_depth, accumulation.accumulation_depth);
        assert_eq!(published.absolute_sums, accumulation.absolute_sums);
    }

    #[test]
    fn the_inner_solve_reads_the_matrix_whose_products_the_row_kernel_serves() {
        let p = 8;
        let kernel = SyntheticKernel::new(64, p, 0x979);
        let workspace: Arc<dyn ExactNewtonJointHessianWorkspace> =
            Arc::new(RowKernelHessianWorkspace::new(kernel).expect("workspace"));
        let hessian =
            exact_newton_joint_hessian_from_workspace(&workspace, p, "row-kernel inner Hessian")
                .expect("the Hessian builds")
                .expect("the workspace offers one");
        let v = Array1::from_shape_fn(p, |i| (i as f64 % 7.0 - 3.0) * 0.125);
        let own = workspace.hessian_matvec(&v).expect("matvec succeeds").expect("served");
        for (dense, streamed) in hessian.dot(&v).iter().zip(&own) {
            assert!((dense - streamed).abs() <= 1e-12 * (1.0 + streamed.abs()), "{dense} {streamed}");
        }
    }

    /// Independent reference: per-row, per-column bilinear-of-K-vector form,
    /// without a gram or a chunk. Locks the operators' traces to the plain contraction.
    fn reference_trace_first<const K: usize>(
        kern: &impl RowKernel<K>,
        direction: &[f64],
        factor: &Array2<f64>,
    ) -> f64 {
        let n_rows = kern.n_rows();
        let rank = factor.ncols();
        let p = factor.nrows();
        let mut total = 0.0_f64;
        for row in 0..n_rows {
            let dir_k_arr = kern.jacobian_action(row, direction);
            let third = kern.row_third_contracted(row, &dir_k_arr).expect("third");
            for k_col in 0..rank {
                // vec_k[k] = (J_r · F[:, k_col])[k]
                let mut col = vec![0.0_f64; p];
                for j in 0..p {
                    col[j] = factor[[j, k_col]];
                }
                let vec_k = kern.jacobian_action(row, &col);
                let mut quad = 0.0_f64;
                for a in 0..K {
                    let mut t_dot = 0.0_f64;
                    for b in 0..K {
                        t_dot += third[a][b] * vec_k[b];
                    }
                    quad += vec_k[a] * t_dot;
                }
                total += quad;
            }
        }
        total
    }

    fn reference_trace_second<const K: usize>(
        kern: &impl RowKernel<K>,
        direction_u: &[f64],
        direction_v: &[f64],
        factor: &Array2<f64>,
    ) -> f64 {
        let n_rows = kern.n_rows();
        let rank = factor.ncols();
        let p = factor.nrows();
        let mut total = 0.0_f64;
        for row in 0..n_rows {
            let dir_u = kern.jacobian_action(row, direction_u);
            let dir_v = kern.jacobian_action(row, direction_v);
            let fourth = kern
                .row_fourth_contracted(row, &dir_u, &dir_v)
                .expect("fourth");
            for k_col in 0..rank {
                let mut col = vec![0.0_f64; p];
                for j in 0..p {
                    col[j] = factor[[j, k_col]];
                }
                let vec_k = kern.jacobian_action(row, &col);
                let mut quad = 0.0_f64;
                for a in 0..K {
                    let mut t_dot = 0.0_f64;
                    for b in 0..K {
                        t_dot += fourth[a][b] * vec_k[b];
                    }
                    quad += vec_k[a] * t_dot;
                }
                total += quad;
            }
        }
        total
    }

    #[test]
    fn gram_inner_contraction_matches_reference() {
        let n = 32;
        let p = 11;
        let rank = 7;
        let kern = Arc::new(SyntheticKernel::new(n, p, 0xC0FFEE));

        // Build a random direction and factor.
        let mut s = 0xDEADBEEF_u64;
        let mut next = || -> f64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f64 / (u32::MAX as f64)) - 0.5
        };
        let direction: Vec<f64> = (0..p).map(|_| next()).collect();
        let direction_u: Vec<f64> = (0..p).map(|_| next()).collect();
        let direction_v: Vec<f64> = (0..p).map(|_| next()).collect();
        let factor = Array2::from_shape_fn((p, rank), |_| next());

        // First-derivative operator.
        let op1 = RowKernelDirectionalDerivativeOperator {
            kern: Arc::clone(&kern),
            direction: direction.clone(),
            p,
        };
        let cache = ProjectedFactorCache::default();
        let got1_uncached = HyperOperator::trace_projected_factor(&op1, &factor);
        let got1_cached = op1.trace_projected_factor_cached(&factor, &cache);
        let ref1 = reference_trace_first::<4>(&*kern, &direction, &factor);
        let rel1_uncached = (got1_uncached - ref1).abs() / ref1.abs().max(1e-12);
        let rel1_cached = (got1_cached - ref1).abs() / ref1.abs().max(1e-12);
        assert!(
            rel1_uncached < 1e-10,
            "first-derivative Gram path drifted: rel={rel1_uncached:.3e} got={got1_uncached} ref={ref1}",
        );
        assert!(
            rel1_cached < 1e-10,
            "first-derivative cached Gram path drifted: rel={rel1_cached:.3e} got={got1_cached} ref={ref1}",
        );

        // Second-derivative operator.
        let op2 = RowKernelSecondDirectionalDerivativeOperator {
            kern: Arc::clone(&kern),
            direction_u: direction_u.clone(),
            direction_v: direction_v.clone(),
            p,
        };
        let cache2 = ProjectedFactorCache::default();
        let got2_uncached = HyperOperator::trace_projected_factor(&op2, &factor);
        let got2_cached = op2.trace_projected_factor_cached(&factor, &cache2);
        let ref2 = reference_trace_second::<4>(&*kern, &direction_u, &direction_v, &factor);
        let rel2_uncached = (got2_uncached - ref2).abs() / ref2.abs().max(1e-12);
        let rel2_cached = (got2_cached - ref2).abs() / ref2.abs().max(1e-12);
        assert!(
            rel2_uncached < 1e-10,
            "second-derivative Gram path drifted: rel={rel2_uncached:.3e} got={got2_uncached} ref={ref2}",
        );
        assert!(
            rel2_cached < 1e-10,
            "second-derivative cached Gram path drifted: rel={rel2_cached:.3e} got={got2_cached} ref={ref2}",
        );
    }

    /// The operators of one kernel read their traces from one cached vector. Every direction gets
    /// its own trace from it.
    #[test]
    fn first_order_traces_share_one_vector_across_directions_4580() {
        let (n, p) = (300, 9);
        let kern = Arc::new(SyntheticKernel::new(n, p, 0x4582));
        let factor = Array2::from_shape_fn((p, 5), |(i, j)| ((i * 3 + j * 7 + 2) % 19) as f64 / 19.0 - 0.4);
        let cache = ProjectedFactorCache::default();
        for shift in 0..3 {
            let operator = RowKernelDirectionalDerivativeOperator {
                kern: Arc::clone(&kern),
                direction: (0..p).map(|i| ((i * 5 + shift) % 11) as f64 / 11.0 - 0.3).collect(),
                p,
            };
            let dense = HyperOperator::to_dense(&operator);
            let expected = factor.t().dot(&dense.dot(&factor)).diag().sum();
            let got = operator.trace_projected_factor_cached(&factor, &cache);
            assert!(expected.abs() > 1e-9, "an empty trace checks nothing");
            assert!(
                (got - expected).abs() <= 1e-10 * expected.abs(),
                "direction {shift}: {got} against the dense form's {expected}"
            );
        }
    }

    /// One pass over the rows answers every pair as the operators of the pairs do. The rows span
    /// two chunks.
    #[test]
    fn second_correction_traces_match_the_operators_of_each_pair_4580() {
        let (n, p, rank, width) = (300, 9, 6, 3);
        let kern = Arc::new(SyntheticKernel::new(n, p, 0x4580));
        let mut s = 0x0FACE_u64;
        let mut next = || -> f64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f64 / (u32::MAX as f64)) - 0.5
        };
        let factor = Array2::from_shape_fn((p, rank), |_| next());
        let directions = Array2::from_shape_fn((p, width), |_| next());
        let pairs = [(0, 0), (0, 1), (1, 1), (0, 2), (2, 1), (2, 2)];
        let second_modes = Array2::from_shape_fn((p, pairs.len()), |_| next());
        let traces = row_kernel_second_correction_traces(
            &*kern,
            &factor,
            &second_modes,
            &directions,
            &pairs,
        )
        .expect("one-pass traces");
        for (index, &(a, b)) in pairs.iter().enumerate() {
            let first = RowKernelDirectionalDerivativeOperator {
                kern: Arc::clone(&kern),
                direction: second_modes.column(index).to_vec(),
                p,
            };
            let second = RowKernelSecondDirectionalDerivativeOperator {
                kern: Arc::clone(&kern),
                direction_u: directions.column(a).to_vec(),
                direction_v: directions.column(b).to_vec(),
                p,
            };
            let parts = [
                HyperOperator::trace_projected_factor(&first, &factor),
                HyperOperator::trace_projected_factor(&second, &factor),
            ];
            let expected = parts[0] + parts[1];
            let scale = parts[0].abs() + parts[1].abs();
            assert!(parts.iter().all(|part| part.abs() > 1e-9), "an empty part checks nothing");
            assert!(
                (traces[index] - expected).abs() <= 1e-10 * scale,
                "pair ({a}, {b}): one pass {} against the operators {expected}",
                traces[index],
            );
        }
    }

    /// The operators' products with matrices equal their dense forms. The rows span two chunks.
    #[test]
    fn operator_products_with_matrices_match_the_dense_forms_4580() {
        fn check(label: &str, operator: &dyn HyperOperator, factor: &Array2<f64>) {
            let dense = operator.to_dense();
            let scale = dense.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
            assert!(scale > 1e-9, "{label}: an empty operator checks nothing");
            let mut columns = Array2::<f64>::zeros((dense.nrows(), 4));
            operator.mul_basis_columns_into(3, columns.view_mut());
            for (part, got, expected) in [
                ("product", operator.mul_mat(factor), dense.dot(factor)),
                ("projection", operator.projected_matrix(factor), factor.t().dot(&dense.dot(factor))),
                ("columns", columns, dense.slice(s![.., 3..7]).to_owned()),
            ] {
                assert_eq!(got.dim(), expected.dim(), "{label} {part}");
                for (got, expected) in got.iter().zip(&expected) {
                    assert!(
                        (got - expected).abs() <= 1e-10 * scale,
                        "{label} {part}: {got} against the dense form's {expected}"
                    );
                }
            }
        }
        let (n, p) = (300, 9);
        let kern = Arc::new(SyntheticKernel::new(n, p, 0x4581));
        let factor = Array2::from_shape_fn((p, 6), |(i, j)| ((i * 5 + j * 3 + 1) % 17) as f64 / 17.0 - 0.45);
        let direction = |shift: usize| -> Vec<f64> {
            (0..p).map(|i| ((i * 7 + shift) % 13) as f64 / 13.0 - 0.4).collect()
        };
        let first = RowKernelDirectionalDerivativeOperator {
            kern: Arc::clone(&kern),
            direction: direction(3),
            p,
        };
        check("first derivative", &first, &factor);
        let second = RowKernelSecondDirectionalDerivativeOperator {
            kern: Arc::clone(&kern),
            direction_u: direction(5),
            direction_v: direction(8),
            p,
        };
        check("second derivative", &second, &factor);
    }

    /// #2984 — above `ROW_KERNEL_CACHE_PROGRESS_MIN_ROWS` rows the cache build counts
    /// its rows through per-block progress chunks. The progress count must not touch
    /// the numerics: every cached slot holds its own row's kernel words, bit for bit.
    #[test]
    fn a_ticked_cache_build_stores_each_rows_own_kernel_words_2984() {
        let n = 2 * ROW_KERNEL_CACHE_PROGRESS_MIN_ROWS;
        let kern = SyntheticKernel::new(n, 3, 0x2984);
        let words = |value: f64, gradient: &[f64; 4], hessian: &[[f64; 4]; 4]| -> Vec<u64> {
            std::iter::once(value)
                .chain(gradient.iter().copied())
                .chain(hessian.iter().flatten().copied())
                .map(f64::to_bits)
                .collect()
        };
        let own_words = |row: usize| {
            let (value, gradient, hessian) = kern.row_kernel(row).expect("synthetic row kernel");
            words(value, &gradient, &hessian)
        };
        let cached_words = |cache: &RowKernelCache<4>, row: usize| {
            words(cache.nll[row], &cache.gradients[row], &cache.hessians[row])
        };

        let all = build_row_kernel_cache(&kern).expect("row cache");
        let all_mismatches = (0..n)
            .filter(|&row| cached_words(&all, row) != own_words(row))
            .count();
        assert_eq!(
            all_mismatches, 0,
            "{all_mismatches} of {n} cached rows differ from their own kernel's words"
        );
    }
}

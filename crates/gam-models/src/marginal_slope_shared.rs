//! Shared kernels and outer-evaluation infrastructure for the
//! marginal-slope family of GAMs (BMS, survival, latent survival).

use crate::custom_family::CustomFamilyBlockPsiDerivative;
use crate::survival::lognormal_kernel::probit_frailty_scale_components;
use ndarray::Array1;

pub fn probit_frailty_scale(gaussian_frailty_sd: Option<f64>) -> f64 {
    probit_frailty_scale_components(gaussian_frailty_sd.unwrap_or(0.0)).0
}

/// The first or the second derivative of a row in the log frailty scale `log σ`.
///
/// The frailty enters a marginal-slope row only as `s·g` on its slopes, so in `t = log s` the row is
/// `ℓ(q, eᵗg)` and `∂_t` is the scaling `E = Σ g·∂_g` over them. A derivative taken `m` times in a
/// slope carries `e^{mt}` as well: there `∂_t = m + E` and `∂_t² = m² + 2m·E + E²`. On any `f`,
/// `E²f = g·∇f + gᵀ∇²f·g`.
pub(crate) struct LogFrailtyDerivative {
    by_t: f64,
    by_tt: f64,
}

impl LogFrailtyDerivative {
    pub(crate) fn new(gaussian_frailty_sd: Option<f64>, second: bool) -> Result<Self, String> {
        let sigma = gaussian_frailty_sd
            .ok_or("a marginal-slope derivative in log sigma needs a Gaussian-shift frailty")?;
        let (scale, share) = probit_frailty_scale_components(sigma);
        // `d log s = −α·d log σ`, and `dα = 2α·s²·d log σ`.
        let bend = -2.0 * share * scale * scale;
        Ok(if second {
            Self { by_t: bend, by_tt: share * share }
        } else {
            Self { by_t: -share, by_tt: 0.0 }
        })
    }

    /// Of a derivative `f` of the row, taken `slopes` times in a slope, from `once = g·∇f` and
    /// `twice = gᵀ∇²f·g`, which only a second derivative reads.
    pub(crate) fn of(&self, slopes: usize, f: f64, once: f64, twice: f64) -> f64 {
        let m = slopes as f64;
        self.by_t * (m * f + once) + self.by_tt * (m * (m * f + 2.0 * once) + once + twice)
    }
}

pub(crate) fn psi_derivative_location(
    derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
    psi_index: usize,
) -> Option<(usize, usize)> {
    let mut cursor = 0usize;
    for (block_idx, block) in derivative_blocks.iter().enumerate() {
        if psi_index < cursor + block.len() {
            return Some((block_idx, psi_index - cursor));
        }
        cursor += block.len();
    }
    None
}

/// Process-stable worker-count estimate used for **chunk-boundary sizing only**.
///
/// Reproducibility contract (#1045): the boundaries of the row-reduction chunks
/// — and therefore the floating-point association of the per-chunk sums that
/// feed the marginal-slope REML optimum — must NOT depend on the size of the
/// rayon worker pool that happens to be executing the fit. Sizing chunks to the
/// live `rayon::current_num_threads()` broke that contract: installing a
/// narrower worker pool (exactly the #1045 perf lever — shrink the pool so the
/// per-fit `crossbeam_epoch` bookkeeping stops dominating small-`n` loops)
/// regrouped the per-chunk row sums and, through the iterative REML optimizer
/// near a flat optimum, steered the fit to a different `(ρ, λ)`. That is a
/// reproducibility defect, not a perf win.
///
/// This returns the machine parallelism captured once for the process — a fixed
/// deployment property, independent of how many workers a scoped
/// `ThreadPool::install` exposes — so shrinking (or widening) the executing
/// pool leaves the chunk boundaries, the reduction tree, and hence the fit
/// unchanged. rayon still fans the fixed chunks across whatever workers are
/// present, so parallelism is fully preserved. In production, where gam owns a
/// single global pool sized to the machine, this equals the previous
/// `current_num_threads()` value, so the fit's numerics are preserved.
pub(crate) fn reproducible_chunk_parallelism() -> usize {
    use std::sync::OnceLock;
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    })
}

/// Deterministic-order parallel reduction over the rows `0..n`.
///
/// Splits them into contiguous chunks sized to saturate the rayon pool
/// (several chunks per worker, floored so small `n` stays coarse), processes
/// each chunk sequentially in parallel via `process_row`, and combines the
/// per-chunk accumulators in chunk-index order via `combine` on the calling
/// thread. The chunk count is a pure function of `(n,
/// reproducible_chunk_parallelism())` — the latter a process constant, NOT the
/// live scoped-pool worker count — so the reduction tree is fixed across calls
/// and across pool sizes regardless of rayon's work-stealing decisions.
///
/// `try_fold/try_reduce` over `(0..n).into_par_iter()` does **not** have
/// this property: rayon's adaptive splitter sets chunk boundaries based
/// on `current_num_threads()` and runtime work-stealing, so two calls
/// with identical inputs can return ULP-different floating-point sums
/// when the rayon pool has different concurrent activity. Tests that
/// compare two reductions and rely on bit-for-bit equality flake under
/// load with that pattern. This primitive is the per-family deterministic
/// row-reduction that the bernoulli / survival sigma-ψ paths funnel
/// through; their per-row contributions are the dominant non-deterministic
/// source in the marginal-slope outer-loop score / Hessian sums.
pub(crate) fn chunked_row_reduction<Acc, Init, Process, Combine>(
    n: usize,
    init: Init,
    process_row: Process,
    combine: Combine,
) -> Result<Acc, String>
where
    Acc: Send,
    Init: Fn() -> Acc + Sync,
    Process: Fn(usize, &mut Acc) -> Result<(), String> + Sync,
    Combine: FnMut(&mut Acc, Acc),
{
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    if n == 0 {
        return Ok(combine_in_order(&init, Vec::new(), combine));
    }
    // The chunk count is sized so the heavy reduction phases actually saturate
    // the rayon pool: a fixed `32` left half of a 64-core box idle whenever the
    // pool had more than 32 workers, capping utilization at ~50% on the biobank
    // coord-corrections / row-stream phases. Targeting several chunks per worker
    // keeps load balanced across an uneven row-cost tail (work-stealing still
    // moves whole chunks, never partial sums) without flooding the sequential
    // `combine` with tiny partials. The count is a pure function of
    // `(n, reproducible_chunk_parallelism())`; the latter is the
    // process-stable machine parallelism (NOT the live scoped-pool worker
    // count), so chunk boundaries are invariant to the executing pool size and
    // the ordered `Vec` collect + sequential `combine` keep the reduction
    // bit-for-bit deterministic regardless of pool size or work-stealing.
    const CHUNKS_PER_WORKER: usize = 4;
    const MIN_CHUNK_COUNT: usize = 32;
    const MIN_ROWS_PER_CHUNK: usize = 64;
    let workers = reproducible_chunk_parallelism();
    let target_chunk_count = workers
        .saturating_mul(CHUNKS_PER_WORKER)
        .max(MIN_CHUNK_COUNT);
    // Never carve chunks below `MIN_ROWS_PER_CHUNK` rows: for small `n` the
    // scheduler/partial-accumulator overhead would dominate the row arithmetic.
    let chunk_count = target_chunk_count
        .min(n.div_ceil(MIN_ROWS_PER_CHUNK))
        .max(1);
    let chunk_size = n.div_ceil(chunk_count).max(1);
    let n_chunks = n.div_ceil(chunk_size);
    // `(0..n_chunks).into_par_iter()` is `IndexedParallelIterator`, so the
    // `.collect::<Vec<_>>()` below preserves chunk-index order regardless
    // of work-stealing. That ordered `Vec` is what makes the sequential
    // `combine` deterministic.
    let chunk_states: Vec<Acc> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| -> Result<Acc, String> {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(n);
            reduce_row_chunk(start..end, &init, &process_row)
        })
        .collect::<Result<Vec<Acc>, String>>()?;
    Ok(combine_in_order(&init, chunk_states, combine))
}

/// One chunk of [`chunked_row_reduction`]: a fresh accumulator folded over the
/// chunk's rows, in order.
///
/// Out of line on purpose (gam#2967). The chunk is mapped inside Rayon's split
/// frame, and a split frame stays live across every join below it, so a worker
/// that steals while it waits stacks one split frame per nesting level. With the
/// row program inlined into the map closure, its by-value locals (the survival
/// marginal-slope fifth- and sixth-order row tensors among them) became part of
/// every split frame: 77,824 to 98,304 bytes each in gnomon's release build,
/// which overflowed 2 MiB default workers. Here they sit in this leaf frame, which
/// is live at most once per stack whatever the inliner does, and the split frame
/// holds the chunk bounds and three references.
#[inline(never)]
fn reduce_row_chunk<Acc, Init, Process>(
    rows: std::ops::Range<usize>,
    init: &Init,
    process_row: &Process,
) -> Result<Acc, String>
where
    Init: Fn() -> Acc,
    Process: Fn(usize, &mut Acc) -> Result<(), String>,
{
    let mut acc = init();
    for row in rows {
        process_row(row, &mut acc)?;
    }
    Ok(acc)
}

/// The chunk accumulators of [`chunked_row_reduction`] merged in chunk-index
/// order into a fresh one. Out of line for the reason [`reduce_row_chunk`] gives:
/// the reduction's own frame is live across the collect's joins, and a caller that
/// runs inside a Rayon job is stacked once per nesting level.
#[inline(never)]
fn combine_in_order<Acc, Init, Combine>(init: &Init, chunks: Vec<Acc>, mut combine: Combine) -> Acc
where
    Init: Fn() -> Acc,
    Combine: FnMut(&mut Acc, Acc),
{
    let mut total = init();
    for chunk in chunks {
        combine(&mut total, chunk);
    }
    total
}

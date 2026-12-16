use dyn_stack::{MemBuffer, MemStack};
use faer::diag::{Diag, DiagRef};
use faer::linalg::solvers;
use faer::linalg::svd::{self, ComputeSvdVectors};
use faer::perm::{Perm, PermRef};
use faer::prelude::ReborrowMut;
use faer::{Conj, Mat, MatMut, MatRef, Par, Side, get_global_parallelism, unzip, zip};
use ndarray::{Array1, Array2, ArrayBase, Data, DataMut, Ix1, Ix2};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

pub use crate::products::{
    compensated_dot, fast_ab, fast_ab_into, fast_abt, fast_ata, fast_ata_into, fast_atb, fast_atb_with_parallelism,
    fast_atv, fast_av, fast_av_into, fast_av_view_into, fast_joint_hessian_2x2, fast_xt_diag_x,
    fast_xt_diag_x_with_parallelism, fast_xt_diag_y, matmul_parallelism,
    stream_weighted_crossprod_into, symmetric_matvec_into,
};

thread_local! {
    static NESTED_PARALLEL_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct NestedParallelGuard;

impl NestedParallelGuard {
    #[inline]
    fn enter() -> Self {
        NESTED_PARALLEL_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
        Self
    }
}

impl Drop for NestedParallelGuard {
    #[inline]
    fn drop(&mut self) {
        NESTED_PARALLEL_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

/// Run `body` with the current thread marked as inside a data-parallel row
/// region, so any faer GEMM it issues (directly or transitively) pins to
/// `Par::Seq` via `pool_parallelism` instead of re-fanning the
/// global Rayon pool. The guard is held for exactly the duration of `body` and
/// dropped on return — including early `?` returns from inside `body`, since the
/// guard lives in this function's frame.
///
/// Call this from the per-chunk/per-row closure of an `into_par_iter` whose body
/// performs GEMM, to prevent the Rayon-pool × faer-pool oversubscription.
#[inline]
pub fn with_nested_parallel<T>(body: impl FnOnce() -> T) -> T {
    let guard = NestedParallelGuard::enter();
    let out = body();
    drop(guard);
    out
}

/// `true` when the current thread is inside at least one `NestedParallelGuard`
/// scope, i.e. a parallel row reduction is already in flight on this thread.
#[inline]
pub fn in_nested_parallel_region() -> bool {
    NESTED_PARALLEL_DEPTH.with(|depth| depth.get() > 0)
}

/// #2267 — process-global census of self-adjoint eigendecompositions.
///
/// A per-call duration answers "was this call slow"; a running count and total
/// answer "was the step one slow call or many", which is the question that
/// separates #2267's two candidate explanations and which no single timing can
/// settle. `Relaxed` is right here: these are a diagnostic census with no
/// happens-before relationship to anything, and the values are only ever read
/// into a log line.
static EIGH_CALLS: AtomicU64 = AtomicU64::new(0);
static EIGH_NANOS: AtomicU64 = AtomicU64::new(0);

/// #2738 — the thread configuration actually in force, read INSIDE the running
/// process and carried as DATA a test can read.
///
/// A perf experiment that sweeps a thread count needs a manipulation check: proof
/// the treatment took effect. A sweep whose treatment silently failed produces a
/// perfectly flat curve, which is indistinguishable from saturation and points in
/// whichever direction the experimenter expected. So every field here is what the
/// process OBSERVES, never what was exported: an exported variable proves an
/// intention, not an effect. (Reading it is unavailable anyway — `env::var` is
/// banned tree-wide.)
///
/// The fields are separate because they can disagree, and the disagreement is
/// the finding:
///
/// * `rayon::current_num_threads()` — the pool width, the one quantity the
///   diagnostics already printed.
/// * [`faer::get_global_parallelism`] — faer's PROCESS-GLOBAL policy, which is
///   what every high-level faer factorization (`self_adjoint_eigen`, `Llt::new`,
///   `Solve::solve`, SVD, col-pivoted QR) reads internally. A live
///   [`FaerSequentialScope`] anywhere in the process pins this to `Par::Seq` for
///   EVERY thread, so a decomposition can be single-threaded while the rayon pool
///   reports 64. Reporting only the pool width would show a wide machine while
///   the numerics ran on one core, which is exactly the failure this exists to
///   make visible.
/// * the live [`FaerSequentialScope`] depth, which says whether that pin is a
///   scoped decision or a global left over from an earlier phase.
/// * the cores available to THIS PROCESS, which is not the machine's core count.
///
/// Deliberately NOT reported: `pool_parallelism`. That is
/// per call and only governs the codebase's own products and LLTs; it cannot
/// reach faer's high-level entry points, so printing it beside a factorization
/// would name a policy that did not apply to it.
///
/// There is no BLAS term because this workspace links no CPU BLAS — the numerics
/// are faer and `ndarray`, both parallelised through Rayon. `OPENBLAS_NUM_THREADS`
/// and `OMP_NUM_THREADS` are inert here (they do bind the Python lanes, where
/// numpy and torch link OpenBLAS), so a BLAS thread count printed here would
/// report a number that governs nothing — strictly worse than reporting none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelismSnapshot {
    /// Width of the Rayon pool this thread belongs to. Every parallel loop in the
    /// workspace, and faer's own `Par::Rayon` dispatch, fan out through it.
    pub rayon_current_num_threads: usize,
    /// `true` when faer's process-global policy is `Par::Seq`, i.e. every
    /// high-level faer factorization (`self_adjoint_eigen`, `Llt::new`,
    /// `Solve::solve`, SVD, col-pivoted QR) runs on ONE core regardless of how
    /// wide the Rayon pool above reports.
    pub faer_global_sequential: bool,
    /// Threads faer's global policy would ideally use ([`Par::degree`]). `1` for
    /// `Par::Seq`, and also `1` for a one-thread `Par::rayon(1)` — which is why
    /// `faer_global_sequential` is carried separately rather than inferred.
    pub faer_global_degree: usize,
    /// How many [`FaerSequentialScope`] guards are alive process-wide. Non-zero
    /// means the sequential pin above is deliberate and scoped, not a stale
    /// global left behind by an earlier phase — a distinction the degree alone
    /// cannot make.
    pub faer_sequential_scope_depth: usize,
    /// Cores available to THIS PROCESS, not cores present in the machine:
    /// `std::thread::available_parallelism` honours the CPU affinity mask and
    /// the cgroup quota, so a 4-CPU Slurm allocation on a 128-core node reports
    /// 4. `None` only when the platform refuses to answer; a fabricated fallback
    /// would be indistinguishable from a real reading.
    pub process_available_parallelism: Option<usize>,
}

impl ParallelismSnapshot {
    /// Read the live configuration.
    pub fn capture() -> Self {
        Self::from_parts(
            get_global_parallelism(),
            rayon::current_num_threads(),
            faer_sequential_scope_depth(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    }

    /// Assemble from explicit parts. Exists so the consistency rules below can be
    /// exercised against configurations this process is not currently in —
    /// including inconsistent ones, which is the only way to show
    /// [`Self::inconsistency`] is capable of returning `Some`.
    pub fn from_parts(
        faer_global: Par,
        rayon_current_num_threads: usize,
        faer_sequential_scope_depth: usize,
        process_available_parallelism: Option<usize>,
    ) -> Self {
        Self {
            rayon_current_num_threads,
            faer_global_sequential: faer_global == Par::Seq,
            faer_global_degree: faer_global.degree(),
            faer_sequential_scope_depth,
            process_available_parallelism,
        }
    }

    /// `None` when the fields agree with each other; otherwise the first
    /// disagreement, named.
    ///
    /// These are cross-checks between INDEPENDENTLY SOURCED quantities — faer's
    /// global policy, this crate's own scope-depth counter, Rayon's pool width —
    /// so a snapshot that passes has had its three sources agree rather than
    /// merely restated one of them three times.
    pub fn inconsistency(&self) -> Option<String> {
        if self.rayon_current_num_threads == 0 {
            return Some("rayon reports a pool of zero threads".to_string());
        }
        if self.faer_global_degree == 0 {
            return Some("faer's global parallelism has degree zero".to_string());
        }
        if self.faer_global_sequential && self.faer_global_degree != 1 {
            return Some(format!(
                "faer is sequential but reports degree {}",
                self.faer_global_degree
            ));
        }
        if self.faer_sequential_scope_depth > 0 && !self.faer_global_sequential {
            return Some(format!(
                "{} live FaerSequentialScope guard(s) but faer's global parallelism is not sequential",
                self.faer_sequential_scope_depth
            ));
        }
        if self.process_available_parallelism == Some(0) {
            return Some("this process reports zero available cores".to_string());
        }
        None
    }
}

impl std::fmt::Display for ParallelismSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "rayon_current_num_threads={} | faer_global_sequential={} | \
             faer_global_degree={} | faer_sequential_scope_depth={} | \
             process_available_parallelism={}",
            self.rayon_current_num_threads,
            self.faer_global_sequential,
            self.faer_global_degree,
            self.faer_sequential_scope_depth,
            match self.process_available_parallelism {
                Some(cores) => cores.to_string(),
                None => "unavailable".to_string(),
            },
        )
    }
}

/// #2627 — the degree a matrix product, a Gram, or an LLT factorization runs at,
/// passed to faer per call: the width of the pool the call runs in, or `Par::Seq`
/// once a `NestedParallelGuard` or a [`FaerSequentialScope`] is live, so a product
/// issued from inside a parallel fan-out does not multiply the live thread count
/// against the outer pool or wait on a `spindle` barrier the outer pool holds.
///
/// These kernels give identical bits at every degree and every pool width (GEMM
/// 2000, LLT 2000 and Gram 200k×100 at degrees Seq/4/8/16/24/48 on pools of
/// 1/4/24 threads; pool job 1120486), so the degree moves only the wall time.
#[inline]
pub fn pool_parallelism() -> Par {
    if in_nested_parallel_region() || faer_sequential_scope_depth() > 0 {
        Par::Seq
    } else {
        Par::rayon(0)
    }
}

/// #2627 — the degree every decomposition and triangular solve runs at, except
/// the self-adjoint EVD ([`evd_parallelism`]): sequential, passed to faer per
/// call.
///
/// A decomposition's arithmetic partition follows its degree — thin QR and SVD
/// split at `min(degree, K, 4)`, the self-adjoint EVD at every degree ≥ 2 (pool
/// jobs 1101442 and 1120486) — so a degree read from the pool made a fit a
/// function of `RAYON_NUM_THREADS`. On one core sequential is also the fastest
/// degree; at production sizes it costs 1.2× on QR (50k×200) and nothing on
/// the SVD.
#[inline]
pub fn decomposition_parallelism() -> Par {
    Par::Seq
}

/// #2627/#2267 — the degree every self-adjoint eigendecomposition is
/// partitioned at: the named deployment cap `EVD_DEPLOYMENT_DEGREE`, passed
/// to faer per call.
///
/// **Invariance.** faer's EVD words follow the degree its arithmetic is
/// partitioned at, not the number of threads that execute it, so the degree has
/// to be a constant of the call and never a runtime quantity such as the pool
/// width (`Par::rayon(0)`). At n = 7692 degree 24 gave identical words on pools
/// of width 24, 8 and 1 on EPYC 9534 (job 1161259), EPYC 7702 (job 1159471) and
/// EPYC 7763 (job 1180582), which also shows identical words across pools at
/// n = 1500 and 3000 for every fixed degree it measured.
///
/// Up to the size at which faer's tridiagonal reduction starts to split, a team
/// of threads only waits: sequential is 1.3× faster at n = 70, 1.15× at 100 and
/// 1.18× at 130, and equal from 200 on (EPYC 9534, 8 threads).
#[inline]
pub fn evd_parallelism(n: usize) -> Par {
    const FAER_TRIDIAGONAL_GRAIN: usize = 192 * 256;
    if n * n / 2 < FAER_TRIDIAGONAL_GRAIN {
        Par::Seq
    } else {
        Par::rayon(EVD_DEPLOYMENT_DEGREE)
    }
}

/// #2627/#2267 — the degree the self-adjoint EVD is partitioned at: a named
/// deployment choice, not a tolerance.
///
/// **Why it is a constant.** Eigen words must be identical across pool widths,
/// so the degree cannot depend on the pool. faer 0.24's tridiagonal reduction
/// (`linalg::evd::tridiag::tridiag_in_place`) splits the trailing symmetric
/// matvec into exactly `degree` column chunks of equal triangular area. It
/// falls back to sequential only once `rem²/2 < par_threshold = 192·256`. The
/// split count is the degree at every dimension, so no size saturates it. The
/// one pool-independent degree faer's structure offers is the one whose chunks
/// each carry faer's grain at the first reduction step,
/// `max(1, ⌊n²/(2·192·256)⌋)`. It loses to task-spawn overhead at production
/// size (job 1180582, EPYC 7763, faer 0.24.4, median wall time):
///
/// | n    | pool | degree 24 | grain degree        |
/// |------|------|-----------|---------------------|
/// | 3000 | 24   | 3.55 s    | 4.76 s (degree 91)  |
/// | 7692 | 8    | 42.7 s    | 76.1 s (degree 601) |
/// | 7692 | 24   | 27.8 s    | 79.6 s (degree 601) |
///
/// **Why 24.** Measured on EPYC 7763 with faer 0.24.4 (job 1180582), at n = 7692,
/// the dense exact-A dimension of the manifold-SAE criterion: 4.67× faster than
/// sequential on a pool of 24 threads, 3.03× on 8, and +0.3% on one thread
/// (129.9 s against 129.5 s). Earlier cells: +3.5% at n = 1024 and +2.6% at
/// n = 1500 on one thread (job 1161804), and 8.5× and 5.7× on 24 and 8 threads on
/// EPYC 9534 (job 1161259). A pool wider than 24 runs the EVD at 24.
///
/// **A deployment choice.** Nothing numerical depends on the value; the words
/// pin and `evd_deployment_degree_reaches_faer_as_its_chunk_count_2627` gate it.
/// Re-measure it whenever faer is bumped.
const EVD_DEPLOYMENT_DEGREE: usize = 24;

/// Process-global depth counter + saved parallelism for [`FaerSequentialScope`].
///
/// gam-linalg's own factorizations and products take their degree per call
/// ([`decomposition_parallelism`], [`pool_parallelism`]) and never read faer's
/// global policy. What this scope still reaches is faer's high-level
/// factorization/solve entry points called directly outside gam-linalg (`thin_svd`,
/// `self_adjoint_eigen`, `col_piv_qr().solve_lstsq`, the sparse LLT), which read
/// `faer::get_global_parallelism()` internally and have no per-call parallelism
/// argument, and [`pool_parallelism`], which it collapses to `Par::Seq`. When such a solver runs from inside a
/// Rayon worker (e.g. the topology race fans candidate fits into per-candidate
/// pools via `run_topology_race_parallel`), faer's default `Par::rayon(0)`
/// dispatches the factorization through its `spindle` barrier pool, which
/// `rayon::scope`-spawns as many tasks as the pool has threads and waits for all
/// of them at a barrier. Under thread oversubscription those worker slots are
/// already occupied by the outer fan-out, so the barrier never completes and the
/// fit parks at 0% CPU — the #2074 K=1 `sae_manifold_fit` deadlock.
///
/// [`FaerSequentialScope`] closes that hole by pinning faer's PROCESS-GLOBAL
/// parallelism to `Par::Seq` around the nested solve, so every faer solver it
/// reaches stays single-threaded and never spawns a nested barrier pool. The swap
/// is bit-for-bit neutral only for degree-invariant kernels (products, Grams,
/// LLT). A decomposition still called through faer's high-level solvers gives
/// different bits under it (#2627), which is why gam-linalg's decompositions run
/// at [`decomposition_parallelism`] per call instead.
static FAER_SEQ_STATE: std::sync::Mutex<FaerSeqState> = std::sync::Mutex::new(FaerSeqState {
    depth: 0,
    saved: None,
});

struct FaerSeqState {
    depth: usize,
    saved: Option<Par>,
}

/// RAII guard that pins faer's process-global parallelism to [`Par::Seq`] for its
/// lifetime and restores the previous setting when the LAST live guard drops.
///
/// The guard is depth-counted across threads: overlapping guards (e.g. several
/// topology-race candidates fitting concurrently) all observe `Par::Seq`, and the
/// prior policy is restored exactly once, when the outermost guard exits. Setting
/// and restoring happen under the state mutex so the `depth == 0` transition is
/// atomic with the `set_global_parallelism` call.
#[must_use = "the sequential scope only holds while the guard is alive"]
pub struct FaerSequentialScope {
    _private: (),
}

impl FaerSequentialScope {
    /// Enter the scope, forcing faer to `Par::Seq` on the `0 -> 1` transition.
    pub fn enter() -> Self {
        let mut state = FAER_SEQ_STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.depth == 0 {
            state.saved = Some(get_global_parallelism());
            faer::set_global_parallelism(Par::Seq);
        }
        state.depth += 1;
        Self { _private: () }
    }
}

impl Drop for FaerSequentialScope {
    fn drop(&mut self) {
        let mut state = FAER_SEQ_STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.depth -= 1;
        if state.depth == 0 {
            if let Some(par) = state.saved.take() {
                faer::set_global_parallelism(par);
            }
        }
    }
}

/// #2738 — how many [`FaerSequentialScope`] guards are alive process-wide.
///
/// The depth is what distinguishes "faer is sequential because a solve here
/// asked for it" from "faer is sequential and nobody knows who did it", and it
/// is readable without a logger, which `log::debug!` is not under `cargo test`.
pub(crate) fn faer_sequential_scope_depth() -> usize {
    FAER_SEQ_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .depth
}

/// Run `body` with faer pinned to `Par::Seq` (see [`FaerSequentialScope`]). Use
/// this to wrap a fit/solve that runs inside a Rayon worker so faer's high-level
/// solvers never fan a nested `spindle` barrier pool into an already-saturated
/// Rayon pool.
#[inline]
pub fn with_faer_sequential<T>(body: impl FnOnce() -> T) -> T {
    let faer_seq_guard = FaerSequentialScope::enter();
    let out = body();
    drop(faer_seq_guard);
    out
}

#[derive(Debug, Error)]
pub enum FaerLinalgError {
    #[error("Factorization failed in {context}")]
    FactorizationFailed { context: &'static str },
    #[error("SVD failed to converge in {context}")]
    SvdNoConvergence { context: &'static str },
    #[error("Self-adjoint eigendecomposition input contains non-finite values in {context}")]
    SelfAdjointEigenNonFiniteInput { context: &'static str },
    #[error("Strict self-adjoint eigendecomposition rejected its input: {reason}")]
    StrictSelfAdjointEigenInvalidInput { reason: String },
    #[error("Self-adjoint eigendecomposition failed: {0:?}")]
    SelfAdjointEigen(solvers::EvdError),
    #[error("General eigendecomposition failed: {0:?}")]
    GeneralEigen(solvers::EvdError),
    #[error(
        "General eigendecomposition certificate refused: {arm} at slot {slot} measured {measured:.3e} against band {band:.3e}"
    )]
    GeneralEigenCertificateRefused { arm: &'static str, slot: usize, measured: f64, band: f64 },
    #[error("Cholesky factorization failed: {0:?}")]
    Cholesky(solvers::LltError),
}

/// The lower triangle of the symmetric matrix `a` whose stored triangle `side`
/// names.
fn lower_triangle(a: MatRef<'_, f64>, side: Side) -> Mat<f64> {
    let n = a.nrows();
    let mut lower = Mat::<f64>::zeros(n, n);
    match side {
        Side::Lower => lower.copy_from_triangular_lower(a),
        Side::Upper => lower.copy_from_triangular_lower(a.transpose()),
    }
    lower
}

/// Zero everything above the diagonal of `a`.
fn zero_strict_upper(mut a: MatMut<'_, f64>) {
    for j in 0..a.ncols() {
        for i in 0..j.min(a.nrows()) {
            a[(i, j)] = 0.0;
        }
    }
}

/// #2627 — `A = L Lᵀ` of a symmetric positive-definite matrix, owned by gam
/// rather than borrowed from `faer::linalg::solvers`. faer's high-level solvers
/// read faer's PROCESS-GLOBAL parallelism, whose default under the `rayon` feature
/// is `Par::rayon(0)`: the width of whatever pool the call runs in. This type calls
/// faer's low-level entry points with the degree passed per call —
/// [`matmul_parallelism`] for the factorization, whose bits are degree-invariant, and
/// [`decomposition_parallelism`] for the triangular solves — so gam never reads or
/// sets faer's global policy, and never leaks one into another faer user.
#[derive(Clone)]
pub struct FaerLlt<T> {
    l: Mat<T>,
}

impl FaerLlt<f64> {
    /// Factor the symmetric matrix `a` from the triangle `side` names.
    pub fn new(a: MatRef<'_, f64>, side: Side) -> Result<Self, solvers::LltError> {
        let mut l = lower_triangle(a, side);
        let n = l.nrows();
        let par = matmul_parallelism(n, n, n / 3);
        let mut mem = MemBuffer::new(
            faer::linalg::cholesky::llt::factor::cholesky_in_place_scratch::<f64>(
                n,
                par,
                Default::default(),
            ),
        );
        faer::linalg::cholesky::llt::factor::cholesky_in_place(
            l.as_mut(),
            Default::default(),
            par,
            MemStack::new(&mut mem),
            Default::default(),
        )?;
        zero_strict_upper(l.as_mut());
        Ok(Self { l })
    }

    /// The lower-triangular factor `L`.
    pub fn lower(&self) -> MatRef<'_, f64> {
        self.l.as_ref()
    }

    /// The dimension of the factored matrix.
    pub fn nrows(&self) -> usize {
        self.l.nrows()
    }

    /// Overwrite `rhs` with `A⁻¹ rhs`.
    pub fn solve_in_place(&self, rhs: MatMut<'_, f64>) {
        let par = decomposition_parallelism();
        let mut mem = MemBuffer::new(
            faer::linalg::cholesky::llt::solve::solve_in_place_scratch::<f64>(
                self.l.nrows(),
                rhs.ncols(),
                par,
            ),
        );
        faer::linalg::cholesky::llt::solve::solve_in_place_with_conj(
            self.l.as_ref(),
            Conj::No,
            rhs,
            par,
            MemStack::new(&mut mem),
        );
    }

    /// `A⁻¹ rhs`.
    pub fn solve(&self, rhs: MatRef<'_, f64>) -> Mat<f64> {
        let mut out = rhs.to_owned();
        self.solve_in_place(out.as_mut());
        out
    }
}

/// `P A = L U` of a square matrix by partial pivoting at [`decomposition_parallelism`],
/// through faer's low-level entry points for the reason [`FaerLlt`] gives.
#[derive(Clone, Debug)]
pub struct FaerLu {
    lu: Mat<f64>,
    perm: Perm<usize>,
}

impl FaerLu {
    /// Factor the square matrix `a`, or name the first column whose pivot is zero or not
    /// finite: faer divides by every pivot it chooses, so a singular `a` is refused here
    /// rather than read back as infinite or NaN solves.
    pub fn new(a: MatRef<'_, f64>) -> Result<Self, usize> {
        assert_eq!(a.nrows(), a.ncols(), "LU of a non-square matrix");
        let mut lu = a.to_owned();
        let par = decomposition_parallelism();
        let n = lu.nrows();
        let mut forward = vec![0usize; n];
        let mut inverse = vec![0usize; n];
        let mut mem = MemBuffer::new(
            faer::linalg::lu::partial_pivoting::factor::lu_in_place_scratch::<usize, f64>(
                n,
                n,
                par,
                Default::default(),
            ),
        );
        faer::linalg::lu::partial_pivoting::factor::lu_in_place(
            lu.as_mut(),
            &mut forward,
            &mut inverse,
            par,
            MemStack::new(&mut mem),
            Default::default(),
        );
        if let Some(column) = (0..n).find(|&i| {
            let pivot = lu[(i, i)];
            !(pivot != 0.0 && pivot.is_finite())
        }) {
            return Err(column);
        }
        let perm = Perm::new_checked(forward.into_boxed_slice(), inverse.into_boxed_slice(), n);
        Ok(Self { lu, perm })
    }

    /// The dimension of the factored matrix.
    pub fn nrows(&self) -> usize {
        self.lu.nrows()
    }

    /// Overwrite `rhs` with `A⁻¹ rhs`.
    pub fn solve_in_place(&self, rhs: MatMut<'_, f64>) {
        let par = decomposition_parallelism();
        let n = self.lu.nrows();
        let mut mem = MemBuffer::new(
            faer::linalg::lu::partial_pivoting::solve::solve_in_place_scratch::<usize, f64>(
                n,
                rhs.ncols(),
                par,
            ),
        );
        // L is the strict lower triangle with a unit diagonal; U the upper triangle.
        faer::linalg::lu::partial_pivoting::solve::solve_in_place_with_conj(
            self.lu.as_ref(),
            self.lu.as_ref(),
            self.perm.as_ref(),
            Conj::No,
            rhs,
            par,
            MemStack::new(&mut mem),
        );
    }

    /// `A⁻¹ rhs`.
    pub fn solve(&self, rhs: MatRef<'_, f64>) -> Mat<f64> {
        let mut out = rhs.to_owned();
        self.solve_in_place(out.as_mut());
        out
    }
}

/// The inertia of a symmetric matrix read off its Bunch–Kaufman factor (#2901).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymmetricInertia {
    pub negative: usize,
    pub zero: usize,
    pub positive: usize,
    /// The smallest eigenvalue of the factor's 1×1 and 2×2 pivot blocks: NaN when any
    /// pivot is not finite, `+∞` for an empty matrix.
    pub smallest_pivot: f64,
    /// `‖L̂‖_F²·‖B̂‖_∞`, a bound on `‖ |L̂||B̂||L̂ᵀ| ‖₂`, the factors' term in the
    /// factorization's backward error.
    pub factor_magnitude: f64,
}

/// `P A Pᵀ = L B Lᵀ` (Bunch-Kaufman) of a symmetric matrix at
/// [`decomposition_parallelism`].
#[derive(Clone)]
pub struct FaerLblt {
    l: Mat<f64>,
    b_diag: Diag<f64>,
    b_subdiag: Diag<f64>,
    perm: Perm<usize>,
}

impl FaerLblt {
    /// Factor the symmetric matrix `a` from the triangle `side` names.
    pub fn new(a: MatRef<'_, f64>, side: Side) -> Self {
        let mut l = lower_triangle(a, side);
        let par = decomposition_parallelism();
        let n = l.nrows();
        let mut b_subdiag = Diag::<f64>::zeros(n);
        let mut forward = vec![0usize; n];
        let mut inverse = vec![0usize; n];
        let mut mem = MemBuffer::new(
            faer::linalg::cholesky::lblt::factor::cholesky_in_place_scratch::<usize, f64>(
                n,
                par,
                Default::default(),
            ),
        );
        faer::linalg::cholesky::lblt::factor::cholesky_in_place(
            l.as_mut(),
            b_subdiag.as_mut(),
            &mut forward,
            &mut inverse,
            par,
            MemStack::new(&mut mem),
            Default::default(),
        );
        let mut b_diag = Diag::<f64>::zeros(n);
        b_diag.copy_from(l.diagonal());
        l.diagonal_mut().fill(1.0);
        zero_strict_upper(l.as_mut());
        let perm = Perm::new_checked(forward.into_boxed_slice(), inverse.into_boxed_slice(), n);
        Self {
            l,
            b_diag,
            b_subdiag,
            perm,
        }
    }

    /// The inertia of the factored matrix, read off `B` (#2901).
    ///
    /// `P A Pᵀ = L B Lᵀ` with `L` unit lower triangular is a congruence, so by
    /// Sylvester's law of inertia `A` has as many negative, zero and positive
    /// eigenvalues as `B`. `B` is block diagonal: a nonzero subdiagonal entry at `k`
    /// opens a 2×2 block on `k, k + 1`, and every other index is a 1×1 block. The
    /// eigenvalues of `B` are those of its blocks.
    pub fn inertia(&self) -> SymmetricInertia {
        let n = self.l.nrows();
        let b_diag = self.b_diag.as_ref();
        let b_subdiag = self.b_subdiag.as_ref();
        let mut inertia = SymmetricInertia {
            negative: 0,
            zero: 0,
            positive: 0,
            smallest_pivot: f64::INFINITY,
            factor_magnitude: 0.0,
        };
        let mut finite = true;
        let mut block_norm = 0.0_f64;
        let mut count = |value: f64, inertia: &mut SymmetricInertia| {
            if !value.is_finite() {
                finite = false;
            } else if value < 0.0 {
                inertia.negative += 1;
            } else if value > 0.0 {
                inertia.positive += 1;
            } else {
                inertia.zero += 1;
            }
            inertia.smallest_pivot = inertia.smallest_pivot.min(value);
        };
        let mut k = 0;
        while k < n {
            let a = b_diag[k];
            if k + 1 < n && b_subdiag[k] != 0.0 {
                let c = b_subdiag[k];
                let d = b_diag[k + 1];
                let mean = 0.5 * (a + d);
                let radius = (0.5 * (a - d)).hypot(c);
                count(mean - radius, &mut inertia);
                count(mean + radius, &mut inertia);
                block_norm = block_norm.max((a.abs() + c.abs()).max(c.abs() + d.abs()));
                k += 2;
            } else {
                count(a, &mut inertia);
                block_norm = block_norm.max(a.abs());
                k += 1;
            }
        }
        if !finite {
            inertia.smallest_pivot = f64::NAN;
        }
        let mut lower_frobenius_sq = 0.0_f64;
        for j in 0..n {
            for i in j..n {
                lower_frobenius_sq += self.l[(i, j)] * self.l[(i, j)];
            }
        }
        inertia.factor_magnitude = lower_frobenius_sq * block_norm;
        inertia
    }

    /// The pivot blocks of `B`: `(start, size)` in factor order.
    fn pivot_blocks(&self) -> Vec<(usize, usize)> {
        let n = self.l.nrows();
        let b_subdiag = self.b_subdiag.as_ref();
        let mut blocks = Vec::with_capacity(n);
        let mut k = 0;
        while k < n {
            if k + 1 < n && b_subdiag[k] != 0.0 {
                blocks.push((k, 2));
                k += 2;
            } else {
                blocks.push((k, 1));
                k += 1;
            }
        }
        blocks
    }

    /// `max_i Σ_b ‖|B_b|‖₂·‖l_{i,b}‖₂²` over the pivot blocks `B_b` and the
    /// matching pieces `l_{i,b}` of row `i` of `L`, an upper bound on
    /// `‖ |L||B||Lᵀ| ‖_max` by Cauchy–Schwarz block by block (#4038). For a 2×2
    /// block `[[a, c], [c, d]]` the norm of its entrywise absolute value is its
    /// Perron root `(|a| + |d|)/2 + hypot((|a| − |d|)/2, |c|)`.
    pub fn factor_product_bound(&self) -> f64 {
        let n = self.l.nrows();
        let b_diag = self.b_diag.as_ref();
        let b_subdiag = self.b_subdiag.as_ref();
        let blocks = self.pivot_blocks();
        let mut bound = 0.0_f64;
        for i in 0..n {
            let mut row = 0.0_f64;
            for &(start, size) in &blocks {
                if start > i {
                    break;
                }
                if size == 1 {
                    let l = self.l[(i, start)];
                    row += b_diag[start].abs() * l * l;
                } else {
                    let a = b_diag[start].abs();
                    let d = b_diag[start + 1].abs();
                    let c = b_subdiag[start].abs();
                    let perron = 0.5 * (a + d) + (0.5 * (a - d)).hypot(c);
                    let l0 = self.l[(i, start)];
                    let l1 = if start + 1 <= i {
                        self.l[(i, start + 1)]
                    } else {
                        0.0
                    };
                    row += perron * (l0 * l0 + l1 * l1);
                }
            }
            bound = bound.max(row);
        }
        bound
    }

    /// The largest per-block rounding constant `c_B` of the pivot-block solves:
    /// the componentwise backward error `(B_b + ΔB_b)ŷ = x`, `|ΔB_b| ≤ c_B·u·|B_b|`,
    /// of the block formula faer applies (#4038).
    ///
    /// A 1×1 pivot is applied as a reciprocal and a product, `c_B = 2`. A 2×2 pivot
    /// `[[a, c], [c, d]]` is solved as `c⁻¹ → (a·c⁻¹, d·c⁻¹) → (a d/c² − 1)⁻¹ → y`,
    /// the scaled formula of LAPACK's `dsytrs` (Higham, *ASNA* 2nd ed., §11.1.1).
    /// Tracking its eleven roundings through the adjugate form
    /// `y = adj(B_b)·x / det(B_b)` — the determinant enters only through the
    /// rounded `a d/c² − 1`, whose relative error is amplified by
    /// `|ad|/|ad − c²|` — and back to the block by Oettli–Prager gives
    /// `c_B = 9 + (23|ad| + 12c²)/|ad − c²|`: bounded (≈ 46) under Bunch–Kaufman's
    /// `|ad| ≤ α²c²`, `α = (1 + √17)/8`, and honestly unbounded as the block
    /// approaches singularity. Checked in exact rational arithmetic against faer's
    /// formula over random Bunch–Kaufman blocks, including near-singular ones:
    /// the measured backward error stays below `0.2·c_B·u`.
    pub fn pivot_block_roundings(&self) -> f64 {
        let b_diag = self.b_diag.as_ref();
        let b_subdiag = self.b_subdiag.as_ref();
        let mut worst = 2.0_f64;
        for (start, size) in self.pivot_blocks() {
            if size == 2 {
                let a = b_diag[start];
                let d = b_diag[start + 1];
                let c = b_subdiag[start];
                let determinant = (a * d - c * c).abs();
                let constant = 9.0 + (23.0 * (a * d).abs() + 12.0 * c * c) / determinant;
                worst = worst.max(if constant.is_nan() {
                    f64::INFINITY
                } else {
                    constant
                });
            }
        }
        worst
    }

    /// The dimension of the factored matrix.
    pub fn nrows(&self) -> usize {
        self.l.nrows()
    }

    /// `ln det A` of a positive semidefinite `A`, read off `B`: `det A = det B`
    /// because `L` is unit lower triangular and `det P = ±1` enters squared, and
    /// `det B` is the product of its 1×1 pivots and 2×2 block determinants
    /// `a d − c²`. By Sylvester's law of inertia `A` is positive semidefinite
    /// exactly when every block is, so any block with a negative eigenvalue gives
    /// NaN (as the log of a negative pivot does) even when an even count of them
    /// would make `det A` positive; a zero eigenvalue gives `−∞`.
    pub fn logdet(&self) -> f64 {
        let n = self.l.nrows();
        let mut total = 0.0_f64;
        let mut k = 0;
        while k < n {
            let a = self.b_diag[k];
            if k + 1 < n && self.b_subdiag[k] != 0.0 {
                let c = self.b_subdiag[k];
                let d = self.b_diag[k + 1];
                let det = a * d - c * c;
                // A symmetric 2×2 block has both eigenvalues negative exactly
                // when its determinant is nonnegative and its trace negative.
                if det >= 0.0 && a + d < 0.0 {
                    return f64::NAN;
                }
                total += det.ln();
                k += 2;
            } else {
                total += a.ln();
                k += 1;
            }
        }
        total
    }

    /// Overwrite `rhs` with `A⁻¹ rhs`.
    pub fn solve_in_place(&self, rhs: MatMut<'_, f64>) {
        let par = decomposition_parallelism();
        let mut mem = MemBuffer::new(
            faer::linalg::cholesky::lblt::solve::solve_in_place_scratch::<usize, f64>(
                self.l.nrows(),
                rhs.ncols(),
                par,
            ),
        );
        faer::linalg::cholesky::lblt::solve::solve_in_place_with_conj(
            self.l.as_ref(),
            self.b_diag.as_ref(),
            self.b_subdiag.as_ref(),
            Conj::No,
            self.perm.as_ref(),
            rhs,
            par,
            MemStack::new(&mut mem),
        );
    }

    /// `A⁻¹ rhs`.
    pub fn solve(&self, rhs: MatRef<'_, f64>) -> Mat<f64> {
        let mut out = rhs.to_owned();
        self.solve_in_place(out.as_mut());
        out
    }
}

/// `⌊log₂ |x|⌋` of a finite nonzero `x`, subnormals included.
fn binary_exponent(x: f64) -> i32 {
    let significand_bits = f64::MANTISSA_DIGITS - 1;
    let exponent_bias = f64::MAX_EXP - 1;
    let bits = x.to_bits() & !(1u64 << 63);
    let biased = (bits >> significand_bits) as i32;
    if biased == 0 {
        // A subnormal is `significand · 2^(1 − bias − significand_bits)`.
        let leading_bit = 63 - bits.leading_zeros() as i32;
        leading_bit + 1 - exponent_bias - significand_bits as i32
    } else {
        biased - exponent_bias
    }
}

/// `target ← 2^exponent · target`, exactly: the factor is applied as normal
/// powers of two, so no entry rounds unless it leaves the normal range.
fn scale_by_power_of_two(mut target: MatMut<'_, f64>, mut exponent: i32) {
    let exponent_bias = f64::MAX_EXP - 1;
    let significand_bits = f64::MANTISSA_DIGITS - 1;
    while exponent != 0 {
        let step = exponent.clamp(f64::MIN_EXP - 1, exponent_bias);
        let factor = f64::from_bits(((step + exponent_bias) as u64) << significand_bits);
        zip!(target.rb_mut()).for_each(|unzip!(entry)| *entry *= factor);
        exponent -= step;
    }
}

/// Scale a matrix about to be Householder-factored so its largest entry lies
/// in `[2^k, 2^(k+1))`, `2^k ≤ √f64::MAX`, and return the exponent applied.
///
/// faer's column norm (`norm_l2`, once per reflector) accumulates
/// `Σ (x·√f64::MIN_POSITIVE)²` alongside `Σ x²`, and every product of the
/// first sum with `|x| < 1` is subnormal: on x86 each one costs a microcode
/// assist, measured at 7–38 ns per entry for columns of magnitude 0.3 to
/// 0.003 against 0.8 ns once the entries are at least one. A penalized
/// least-squares root with entries of order `√w ≤ 1/2` pays it on every
/// entry of every PIRLS step.
///
/// The scaling is exact, `Q` is scale-free (the reflector essentials and
/// block coefficients are ratios), and `R` scales with `A`, so the caller
/// unscales `R` and nothing else. No step overflows: orthogonal transforms
/// keep every entry within its column's norm, at most `√m · 2^(k+1)`,
/// reflector essentials are at most one in magnitude, and `norm_l2` switches
/// to its small-scaled accumulator whenever `Σ x²` could overflow.
fn scale_for_householder(target: MatMut<'_, f64>) -> i32 {
    let mut largest = 0.0_f64;
    zip!(target.as_ref()).for_each(|unzip!(entry)| largest = largest.max(entry.abs()));
    if largest == 0.0 || !largest.is_finite() {
        return 0;
    }
    let exponent = binary_exponent(f64::MAX.sqrt()) - binary_exponent(largest);
    scale_by_power_of_two(target, exponent);
    exponent
}

/// Householder QR `A = Q R` in place at [`decomposition_parallelism`]: `A`
/// becomes the reflectors below its diagonal and `2^exponent · R` on and above
/// it. Returns the block coefficients and the exponent.
fn factor_householder(mut a: MatMut<'_, f64>) -> (Mat<f64>, i32) {
    let (m, n) = a.shape();
    let par = decomposition_parallelism();
    let exponent = scale_for_householder(a.rb_mut());
    let block_size = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<f64>(m, n);
    let mut coeff = Mat::<f64>::zeros(block_size, m.min(n));
    let mut mem = MemBuffer::new(faer::linalg::qr::no_pivoting::factor::qr_in_place_scratch::<f64>(
        m,
        n,
        block_size,
        par,
        Default::default(),
    ));
    faer::linalg::qr::no_pivoting::factor::qr_in_place(
        a,
        coeff.as_mut(),
        par,
        MemStack::new(&mut mem),
        Default::default(),
    );
    (coeff, exponent)
}

/// Householder QR `A = Q R`: the unit lower trapezoidal reflector basis
/// (`m × min(m, n)`), its block coefficients, and `R`.
fn householder_qr(a: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let mut qr = a.to_owned();
    let (coeff, exponent) = factor_householder(qr.as_mut());
    let basis = reflector_basis(qr.as_ref());
    let r = upper_trapezoid(qr.as_ref(), exponent);
    (basis, coeff, r)
}

/// The upper trapezoidal `R` (`min(m, n) × n`) of `A = Q R`, for callers that
/// need no `Q`. The factorization overwrites `a`; column-major storage is the
/// fast one.
pub fn householder_r(mut a: Array2<f64>) -> Array2<f64> {
    let mut qr = array2_to_matmut(&mut a);
    let (_, exponent) = factor_householder(qr.rb_mut());
    mat_to_array(upper_trapezoid(qr.as_ref(), exponent).as_ref())
}

/// The unit lower trapezoidal reflector basis of a factored `QR` buffer.
fn reflector_basis(qr: MatRef<'_, f64>) -> Mat<f64> {
    let (m, n) = qr.shape();
    let mut basis = Mat::<f64>::zeros(m, m.min(n));
    for j in 0..basis.ncols() {
        basis[(j, j)] = 1.0;
        for i in j + 1..m {
            basis[(i, j)] = qr[(i, j)];
        }
    }
    basis
}

/// `R` of a factored `QR` buffer that holds it scaled by `2^exponent`.
fn upper_trapezoid(qr: MatRef<'_, f64>, exponent: i32) -> Mat<f64> {
    let (m, n) = qr.shape();
    let mut r = Mat::<f64>::zeros(m.min(n), n);
    for j in 0..n {
        for i in 0..r.nrows().min(j + 1) {
            r[(i, j)] = qr[(i, j)];
        }
    }
    scale_by_power_of_two(r.as_mut(), -exponent);
    r
}

/// Apply the reflector sequence `Q` of a Householder factorization to `target`
/// from the left at [`decomposition_parallelism`].
fn apply_householder_on_the_left(basis: MatRef<'_, f64>, coeff: MatRef<'_, f64>, target: MatMut<'_, f64>) {
    let columns = target.ncols();
    faer::linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
        basis,
        coeff,
        Conj::No,
        target,
        decomposition_parallelism(),
        MemStack::new(&mut MemBuffer::new(
            faer::linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
                basis.nrows(),
                coeff.nrows(),
                columns,
            ),
        )),
    );
}

/// Householder QR `A = Q R` at [`decomposition_parallelism`], keeping the
/// reflectors so `Qᵀ` applies to a right-hand side without `Q` being formed.
pub struct HouseholderQr {
    basis: Mat<f64>,
    coeff: Mat<f64>,
    r: Mat<f64>,
}

impl HouseholderQr {
    pub fn new(a: MatRef<'_, f64>) -> Self {
        let (basis, coeff, r) = householder_qr(a);
        Self { basis, coeff, r }
    }

    /// The upper trapezoidal `R`, `min(m, n) × n`.
    pub fn r(&self) -> MatRef<'_, f64> {
        self.r.as_ref()
    }

    /// `target ← Qᵀ target`, at [`decomposition_parallelism`].
    pub fn apply_transpose_on_the_left(&self, target: MatMut<'_, f64>) {
        let columns = target.ncols();
        faer::linalg::householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
            self.basis.as_ref(),
            self.coeff.as_ref(),
            Conj::No,
            target,
            decomposition_parallelism(),
            MemStack::new(&mut MemBuffer::new(
                faer::linalg::householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<f64>(
                    self.basis.nrows(),
                    self.coeff.nrows(),
                    columns,
                ),
            )),
        );
    }
}

/// Column-pivoted Householder QR `A P = Q R` at [`decomposition_parallelism`].
struct ColumnPivotedQr {
    basis: Mat<f64>,
    coeff: Mat<f64>,
    r: Mat<f64>,
    forward: Vec<usize>,
    inverse: Vec<usize>,
}

impl ColumnPivotedQr {
    fn new(a: MatRef<'_, f64>) -> Self {
        let (m, n) = a.shape();
        let size = m.min(n);
        let par = decomposition_parallelism();
        let mut qr = a.to_owned();
        let exponent = scale_for_householder(qr.as_mut());
        let block_size = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<f64>(m, n);
        let mut coeff = Mat::<f64>::zeros(block_size, size);
        // The zero matrix is exactly `I·0·I`: unit reflector columns with zero block
        // coefficients (`Q = I`), `R = 0`, no pivoting. Handed to the reflector
        // construction it has no column norm to divide by, and the factor came
        // back non-finite, so a kernel block that underflowed to exactly zero was
        // reported as a failed decomposition instead of as rank 0 (#1090).
        if (0..m).all(|i| (0..n).all(|j| a[(i, j)] == 0.0)) {
            let basis = Mat::<f64>::from_fn(m, size, |i, j| if i == j { 1.0 } else { 0.0 });
            return Self {
                basis,
                coeff,
                r: Mat::<f64>::zeros(size, n),
                forward: (0..n).collect(),
                inverse: (0..n).collect(),
            };
        }
        let mut forward = vec![0usize; n];
        let mut inverse = vec![0usize; n];
        let mut mem = MemBuffer::new(
            faer::linalg::qr::col_pivoting::factor::qr_in_place_scratch::<usize, f64>(
                m,
                n,
                block_size,
                par,
                Default::default(),
            ),
        );
        faer::linalg::qr::col_pivoting::factor::qr_in_place(
            qr.as_mut(),
            coeff.as_mut(),
            &mut forward,
            &mut inverse,
            par,
            MemStack::new(&mut mem),
            Default::default(),
        );
        Self {
            basis: reflector_basis(qr.as_ref()),
            coeff,
            r: upper_trapezoid(qr.as_ref(), exponent),
            forward,
            inverse,
        }
    }

    /// The upper trapezoidal `R`, `min(m, n) × n`.
    fn thin_r(&self) -> MatRef<'_, f64> {
        self.r.as_ref()
    }
}

/// #2627 — the least-squares solution `X = argmin ‖A X − B‖` of a tall `A`
/// (`nrows ≥ ncols`) by column-pivoted Householder QR at
/// [`decomposition_parallelism`], replacing `col_piv_qr().solve_lstsq`, which
/// reads faer's process-global parallelism.
pub fn col_piv_qr_solve_lstsq(a: MatRef<'_, f64>, rhs: MatRef<'_, f64>) -> Mat<f64> {
    let (m, n) = a.shape();
    let qr = ColumnPivotedQr::new(a);
    let par = decomposition_parallelism();
    let columns = rhs.ncols();
    let mut out = rhs.to_owned();
    faer::linalg::qr::col_pivoting::solve::solve_lstsq_in_place_with_conj(
        qr.basis.as_ref(),
        qr.coeff.as_ref(),
        qr.r.as_ref(),
        PermRef::new_checked(&qr.forward, &qr.inverse, n),
        Conj::No,
        out.as_mut(),
        par,
        MemStack::new(&mut MemBuffer::new(
            faer::linalg::qr::col_pivoting::solve::solve_lstsq_in_place_scratch::<usize, f64>(
                m,
                n,
                qr.coeff.nrows(),
                columns,
                par,
            ),
        )),
    );
    out.truncate(n, columns);
    out
}

pub enum FaerSymmetricFactor {
    Llt(FaerLlt<f64>),
    Lblt(FaerLblt),
}

#[inline]
pub fn cholesky_factor_logdet(factor: MatRef<'_, f64>) -> f64 {
    2.0 * diagonal_log_sum(factor.diagonal())
}

#[inline]
fn diagonal_log_sum(diagonal: DiagRef<'_, f64>) -> f64 {
    diagonal
        .column_vector()
        .iter()
        .map(|&x| x.ln())
        .sum::<f64>()
}

impl FaerSymmetricFactor {
    /// Returns the dimension of the factorized square matrix.
    #[inline]
    pub fn n(&self) -> usize {
        match self {
            FaerSymmetricFactor::Llt(f) => f.nrows(),
            FaerSymmetricFactor::Lblt(f) => f.nrows(),
        }
    }

    #[inline]
    pub fn solve(&self, rhs: MatRef<'_, f64>) -> Mat<f64> {
        match self {
            FaerSymmetricFactor::Llt(f) => f.solve(rhs),
            FaerSymmetricFactor::Lblt(f) => f.solve(rhs),
        }
    }

    #[inline]
    pub fn solve_in_place(&self, rhs: MatMut<'_, f64>) {
        match self {
            FaerSymmetricFactor::Llt(f) => f.solve_in_place(rhs),
            FaerSymmetricFactor::Lblt(f) => f.solve_in_place(rhs),
        }
    }

    /// The max-norm backward-error band of a solve by this factor of a matrix
    /// with max entry `matrix_max_abs` (#4038): the Cholesky band, which needs no
    /// growth factor, or the indefinite band at this factor's own measured
    /// `‖ |L||B||Lᵀ| ‖_max` and pivot-block constant.
    pub fn solve_backward_band(&self, matrix_max_abs: f64) -> f64 {
        match self {
            FaerSymmetricFactor::Llt(f) => {
                crate::roundoff::cholesky_solve_backward_band(f.nrows())
            }
            FaerSymmetricFactor::Lblt(f) => crate::roundoff::symmetric_factor_solve_backward_band(
                f.nrows(),
                f.pivot_block_roundings(),
                f.factor_product_bound(),
                matrix_max_abs,
            ),
        }
    }
}

impl crate::matrix::FactorizedSystem for FaerSymmetricFactor {
    fn solve(&self, rhs: &Array1<f64>) -> Result<Array1<f64>, String> {
        let mut out = rhs.clone();
        let mut out_mat = array1_to_col_matmut(&mut out);
        self.solve_in_place(out_mat.as_mut());
        if !out.iter().all(|v| v.is_finite()) {
            return Err("symmetric factor solve produced non-finite values".to_string());
        }
        Ok(out)
    }

    fn solvemulti(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, String> {
        let mut out = Array2::<f64>::zeros(rhs.raw_dim());
        for j in 0..rhs.ncols() {
            for i in 0..rhs.nrows() {
                out[[i, j]] = rhs[[i, j]];
            }
        }
        let mut out_mat = array2_to_matmut(&mut out);
        self.solve_in_place(out_mat.as_mut());
        if !out.iter().all(|v| v.is_finite()) {
            return Err("symmetric factor multi-solve produced non-finite values".to_string());
        }
        Ok(out)
    }

    fn logdet(&self) -> f64 {
        match self {
            FaerSymmetricFactor::Llt(f) => cholesky_factor_logdet(f.lower()),
            FaerSymmetricFactor::Lblt(f) => f.logdet(),
        }
    }
}

/// Factorize a symmetric system: Cholesky when the matrix is positive definite
/// to working precision, Bunch–Kaufman `P A Pᵀ = L B Lᵀ` otherwise.
///
/// There is no unpivoted `L D Lᵀ` rung between the two (#3519). Once Cholesky
/// has refused, the matrix is indefinite or not positive definite to working
/// precision, and unpivoted `L D Lᵀ` has unbounded element growth there: it
/// accepts any nonzero leading pivot, however tiny, and returns a solve that is
/// not backward stable (on `[[1e-17, 1], [1, 1]]`, `cond₂ ≈ 2.6`, it returns
/// `x₁ = 0` for the exact `x₁ ≈ 1`). Bunch–Kaufman's pivoting bounds the growth,
/// so it is the backward-stable factorization for exactly this class of input.
#[inline]
pub fn factorize_symmetricwith_fallback(
    matrix: MatRef<'_, f64>,
    side: Side,
) -> Result<FaerSymmetricFactor, FaerLinalgError> {
    if let Ok(llt) = FaerLlt::new(matrix, side) {
        return Ok(FaerSymmetricFactor::Llt(llt));
    }
    let lblt = catch_unwind(AssertUnwindSafe(|| FaerLblt::new(matrix, side))).map_err(|_| {
        FaerLinalgError::FactorizationFailed {
            context: "Bunch-Kaufman LBLT of a symmetric matrix Cholesky refused",
        }
    })?;
    Ok(FaerSymmetricFactor::Lblt(lblt))
}

#[inline]
pub fn array2_to_matmut<S: DataMut<Elem = f64>>(
    array: &mut ArrayBase<S, Ix2>,
) -> MatMut<'_, f64> {
    let (rows, cols) = array.dim();
    let (row_stride, col_stride) = (array.strides()[0], array.strides()[1]);
    // SAFETY: array.as_mut_ptr() is ndarray's logical (0, 0) pointer, and
    // ndarray's dimensions plus signed element strides describe every initialized
    // element of this uniquely borrowed matrix for the returned MatMut lifetime.
    unsafe {
        MatMut::from_raw_parts_mut(array.as_mut_ptr(), rows, cols, row_stride, col_stride)
    }
}

#[inline]
pub fn array1_to_col_matmut<S: DataMut<Elem = f64>>(
    array: &mut ArrayBase<S, Ix1>,
) -> MatMut<'_, f64> {
    let len = array.len();
    let stride = array.strides()[0];
    // SAFETY: array.as_mut_ptr() is ndarray's logical first-element pointer, and
    // len plus the signed element stride describe every initialized element of
    // this uniquely borrowed vector for the returned len×1 MatMut lifetime.
    unsafe {
        MatMut::from_raw_parts_mut(
            array.as_mut_ptr(),
            len,
            1,
            stride,
            0, // col stride irrelevant for 1 column
        )
    }
}

fn mat_to_array(mat: MatRef<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((mat.nrows(), mat.ncols()), |(i, j)| mat[(i, j)])
}

fn diag_to_array(diag: DiagRef<'_, f64>) -> Array1<f64> {
    let mat = diag.column_vector().as_mat();
    let mut out = Array1::<f64>::zeros(mat.nrows());
    for i in 0..mat.nrows() {
        out[i] = mat[(i, 0)];
    }
    out
}

pub struct FaerArrayView<'a> {
    ptr: *const f64,
    rows: usize,
    cols: usize,
    row_stride: isize,
    col_stride: isize,
    owned: Option<Array2<f64>>,
    marker: PhantomData<&'a f64>,
}

impl<'a> FaerArrayView<'a> {
    #[inline]
    pub fn new<S: Data<Elem = f64>>(array: &'a ArrayBase<S, Ix2>) -> Self {
        let (rows, cols) = array.dim();
        let strides = array.strides();
        // Guard against layouts that can alias or reverse memory traversal (e.g.
        // negative/zero strides). These can violate assumptions in faer kernels.
        // For such layouts we materialize a compact owned copy.
        if strides[0] <= 0 || strides[1] <= 0 {
            let owned = array.to_owned();
            let owned_strides = owned.strides();
            return Self {
                ptr: owned.as_ptr(),
                rows,
                cols,
                row_stride: owned_strides[0],
                col_stride: owned_strides[1],
                owned: Some(owned),
                marker: PhantomData,
            };
        }

        Self {
            ptr: array.as_ptr(),
            rows,
            cols,
            row_stride: strides[0],
            col_stride: strides[1],
            owned: None,
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn as_ref(&self) -> MatRef<'_, f64> {
        let (ptr, rows, cols, row_stride, col_stride) = if let Some(owned) = &self.owned {
            let strides = owned.strides();
            (
                owned.as_ptr(),
                owned.nrows(),
                owned.ncols(),
                strides[0],
                strides[1],
            )
        } else {
            (
                self.ptr,
                self.rows,
                self.cols,
                self.row_stride,
                self.col_stride,
            )
        };
        // SAFETY: ptr/shape/strides come from either a live ndarray view
        // (positive strides, validated bounds/alignment) or the owned
        // compact copy held inside this wrapper — no mutable aliasing.
        unsafe { MatRef::from_raw_parts(ptr, rows, cols, row_stride, col_stride) }
    }
}

pub(crate) struct FaerColView<'a> {
    ptr: *const f64,
    len: usize,
    stride: isize,
    owned: Option<Array1<f64>>,
    marker: PhantomData<&'a f64>,
}

impl<'a> FaerColView<'a> {
    #[inline]
    pub fn new<S: Data<Elem = f64>>(array: &'a ArrayBase<S, Ix1>) -> Self {
        let len = array.len();
        let stride = array.strides()[0];
        if stride <= 0 {
            let owned = array.to_owned();
            return Self {
                ptr: owned.as_ptr(),
                len,
                stride: 1,
                owned: Some(owned),
                marker: PhantomData,
            };
        }
        Self {
            ptr: array.as_ptr(),
            len,
            stride,
            owned: None,
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn as_ref(&self) -> MatRef<'_, f64> {
        let (ptr, len, stride) = if let Some(owned) = &self.owned {
            (owned.as_ptr(), owned.len(), 1)
        } else {
            (self.ptr, self.len, self.stride)
        };
        // SAFETY: ptr/len/stride come from either a live ndarray column
        // (positive stride, validated bounds/alignment) or the owned
        // compact copy; ncols=1 so the 0 col-stride is unused.
        unsafe { MatRef::from_raw_parts(ptr, len, 1, stride, 0) }
    }
}

pub trait FaerSvd {
    fn svd(
        &self,
        compute_u: bool,
        computevt: bool,
    ) -> Result<(Option<Array2<f64>>, Array1<f64>, Option<Array2<f64>>), FaerLinalgError>;
}

impl<S: Data<Elem = f64>> FaerSvd for ArrayBase<S, Ix2> {
    fn svd(
        &self,
        compute_u: bool,
        computevt: bool,
    ) -> Result<(Option<Array2<f64>>, Array1<f64>, Option<Array2<f64>>), FaerLinalgError> {
        let faerview = FaerArrayView::new(self);
        let faer_mat = faerview.as_ref();
        if !compute_u && !computevt {
            let (rows, cols) = faer_mat.shape();
            let mut singular = Diag::<f64>::zeros(rows.min(cols));
            let par = decomposition_parallelism();
            let mut mem = MemBuffer::new(svd::svd_scratch::<f64>(
                rows,
                cols,
                ComputeSvdVectors::No,
                ComputeSvdVectors::No,
                par,
                Default::default(),
            ));
            let stack = MemStack::new(&mut mem);
            svd::svd(
                faer_mat,
                singular.as_mut(),
                None,
                None,
                par,
                stack,
                Default::default(),
            )
            .map_err(|_| FaerLinalgError::SvdNoConvergence {
                context: "faer SVD singular values only",
            })?;
            let singularvalues = diag_to_array(singular.as_ref());
            return Ok((None, singularvalues, None));
        }

        let (rows, cols) = faer_mat.shape();
        let rank = rows.min(cols);
        let compute_u_flag = if compute_u {
            ComputeSvdVectors::Thin
        } else {
            ComputeSvdVectors::No
        };
        let computev_flag = if computevt {
            ComputeSvdVectors::Thin
        } else {
            ComputeSvdVectors::No
        };

        let mut singular = Diag::<f64>::zeros(rows.min(cols));
        let mut u_storage = compute_u.then(|| Mat::<f64>::zeros(rows, rank));
        let mut v_storage = computevt.then(|| Mat::<f64>::zeros(cols, rank));

        let par = decomposition_parallelism();
        let mut mem = MemBuffer::new(svd::svd_scratch::<f64>(
            rows,
            cols,
            compute_u_flag,
            computev_flag,
            par,
            Default::default(),
        ));
        let stack = MemStack::new(&mut mem);

        svd::svd(
            faer_mat.as_ref(),
            singular.as_mut(),
            u_storage.as_mut().map(|mat| mat.as_mut()),
            v_storage.as_mut().map(|mat| mat.as_mut()),
            par,
            stack,
            Default::default(),
        )
        .map_err(|_| FaerLinalgError::SvdNoConvergence {
            context: "faer SVD with vectors",
        })?;

        let singularvalues = diag_to_array(singular.as_ref());
        let u_opt = u_storage.map(|mat| mat_to_array(mat.as_ref()));
        let vt_opt = v_storage.map(|mat| {
            let mat_ref = mat.as_ref();
            let mut out = Array2::<f64>::zeros((mat_ref.ncols(), mat_ref.nrows()));
            for j in 0..mat_ref.nrows() {
                for i in 0..mat_ref.ncols() {
                    out[[i, j]] = mat_ref[(j, i)];
                }
            }
            out
        });

        Ok((u_opt, singularvalues, vt_opt))
    }
}

pub trait FaerEigh {
    fn eigh(&self, side: Side) -> Result<(Array1<f64>, Array2<f64>), FaerLinalgError>;
}

/// Self-adjoint eigendecomposition `A = U diag(S) Uᵀ` of the triangle `side`
/// names, at [`evd_parallelism`].
///
/// The decomposition's backward error is `O(n·ε·‖A‖)` only while its own
/// arithmetic stays in the normal range: its Householder reflectors are formed
/// from sums of squared entries, which underflow once the largest entry is
/// below `2⁻⁵¹¹` and overflow once `n·max|a|²` exceeds the largest double. On
/// `diag(3e-313, −2⁻¹⁰⁷⁴)` it returned `−3.96e−320` for the exact `−2⁻¹⁰⁷⁴`, and
/// a learned-κ Matérn penalty was refused for an eigenvalue of `−1.248e−308`
/// against a noise floor of `2.4e−315`. Such a matrix is
/// decomposed as `2^k·A`, with `k` taking its largest entry to `[½, 1)`: a
/// power-of-two scaling is exact wherever it lands in the normal range, so the
/// scaled matrix has `A`'s eigenvectors and `2^k` times its eigenvalues, which
/// are divided back. A matrix whose squares stay normal is decomposed as given,
/// bit for bit as before.
pub fn self_adjoint_evd(a: MatRef<'_, f64>, side: Side) -> Result<(Diag<f64>, Mat<f64>), solvers::EvdError> {
    let n = a.nrows();
    let max_abs = (0..n)
        .flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
        .fold(0.0_f64, |acc, (i, j)| acc.max(a[(i, j)].abs()));
    let square = max_abs * max_abs;
    let squares_stay_normal = square >= f64::MIN_POSITIVE && (square * n as f64).is_finite();
    if max_abs == 0.0 || !max_abs.is_finite() || squares_stay_normal {
        return self_adjoint_evd_as_given(a, side);
    }
    // `2^k` itself overflows for `k > 1023`, which a subnormal matrix needs, so
    // the power is applied as two representable halves; each product is exact.
    let exponent = (-max_abs.log2().floor() - 1.0) as i32;
    let (lead, tail) = (2.0_f64.powi(exponent / 2), 2.0_f64.powi(exponent - exponent / 2));
    let scaled = Mat::<f64>::from_fn(n, a.ncols(), |i, j| a[(i, j)] * lead * tail);
    let (mut s, vectors) = self_adjoint_evd_as_given(scaled.as_ref(), side)?;
    for k in 0..n {
        let value = s.as_ref().column_vector()[k];
        s.as_mut().column_vector_mut()[k] = value / lead / tail;
    }
    Ok((s, vectors))
}

/// [`self_adjoint_evd`] of `a` at its own scale.
fn self_adjoint_evd_as_given(
    a: MatRef<'_, f64>,
    side: Side,
) -> Result<(Diag<f64>, Mat<f64>), solvers::EvdError> {
    let n = a.nrows();
    let par = evd_parallelism(n);
    let lower = match side {
        Side::Lower => a,
        Side::Upper => a.transpose(),
    };
    let mut s = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(faer::linalg::evd::self_adjoint_evd_scratch::<f64>(
        n,
        faer::linalg::evd::ComputeEigenvectors::Yes,
        par,
        Default::default(),
    ));
    faer::linalg::evd::self_adjoint_evd(
        lower,
        s.as_mut(),
        Some(u.as_mut()),
        par,
        MemStack::new(&mut mem),
        Default::default(),
    )?;
    Ok((s, u))
}

/// Strict self-adjoint eigendecomposition of the exact supplied matrix.
///
/// This entrypoint performs finite/symmetry validation and one direct faer EVD
/// attempt. It never symmetrizes, jitters the diagonal, or subtracts a repair
/// afterward, and rescales only by an exact power of two ([`self_adjoint_evd`]).
/// Rank and pseudoinverse code must use this function so
/// its reported spectrum belongs to the matrix the caller supplied.
///
/// `assembly` declares how `matrix` was built, which fixes the symmetry band
/// [`crate::utils::validate_finite_symmetric_matrix`] enforces (#4350).
pub fn strict_symmetric_eigh<S: Data<Elem = f64>>(
    matrix: &ArrayBase<S, Ix2>,
    assembly: crate::roundoff::SymmetricAssembly,
    side: Side,
) -> Result<(Array1<f64>, Array2<f64>), FaerLinalgError> {
    let owned = matrix.to_owned();
    if owned.nrows() == 0 || owned.nrows() != owned.ncols() {
        return Err(FaerLinalgError::StrictSelfAdjointEigenInvalidInput {
            reason: format!(
                "expected non-empty square matrix, got {}x{}",
                owned.nrows(),
                owned.ncols()
            ),
        });
    }
    crate::utils::validate_finite_symmetric_matrix(
        &owned,
        assembly,
        "strict self-adjoint eigendecomposition",
    )
    .map_err(
        |error| FaerLinalgError::StrictSelfAdjointEigenInvalidInput {
            reason: error.to_string(),
        },
    )?;
    let view = FaerArrayView::new(&owned);
    let (s, u) = catch_unwind(AssertUnwindSafe(|| self_adjoint_evd(view.as_ref(), side)))
        .map_err(|_| FaerLinalgError::FactorizationFailed {
            context: "strict self-adjoint eigendecomposition panic boundary",
        })?
        .map_err(FaerLinalgError::SelfAdjointEigen)?;
    let values = diag_to_array(s.as_ref());
    let vectors = mat_to_array(u.as_ref());
    if values.iter().any(|value| !value.is_finite())
        || vectors.iter().any(|value| !value.is_finite())
    {
        return Err(FaerLinalgError::SelfAdjointEigenNonFiniteInput {
            context: "strict self-adjoint eigendecomposition output validation",
        });
    }
    Ok((values, vectors))
}

/// #2627 — the counted-worst-case relative backward error `η_A` of faer 0.24's
/// real Hessenberg–Schur reduction of an `n × n` matrix.
///
/// Applying `r` Householder or Givens transformations, each of which updates an
/// entry by an inner product over at most `n` terms, one product and one
/// subtraction, perturbs the matrix by at most `r·γ_{n+2}` relative to its
/// Frobenius norm (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd
/// ed., §19.3). The reduction applies at most:
/// - `2(n − 2)` reflectors for the Hessenberg form, one from each side;
/// - `2·itmax·(n − 1)` bulge-chasing transformations, under faer's iteration cap
///   `itmax = 30·max(10, n)` (`real_schur::lahqr` and `real_schur::multishift_qr`).
///
/// The count takes the iteration cap, not the iterations run, so the band is
/// loose by that ratio.
fn general_eigen_reduction_band(n: usize) -> f64 {
    let itmax = 30 * n.max(10);
    let applications = 2 * n.saturating_sub(2) + 2 * itmax * n.saturating_sub(1);
    applications as f64 * crate::roundoff::accumulation_growth(n + 2)
}

/// `(‖A‖_F², tr A, Σ|a_ii|)`.
fn frobenius_trace_and_diagonal_mass(a: MatRef<'_, f64>) -> (f64, f64, f64) {
    let n = a.nrows();
    let (mut frobenius_sq, mut trace, mut diagonal_mass) = (0.0_f64, 0.0_f64, 0.0_f64);
    for j in 0..n {
        trace += a[(j, j)];
        diagonal_mass += a[(j, j)].abs();
        for i in 0..n {
            frobenius_sq += a[(i, j)] * a[(i, j)];
        }
    }
    (frobenius_sq, trace, diagonal_mass)
}

/// The measured backward error `‖Av − λv‖₂ / ((‖A‖_F + |λ|)·‖v‖₂)` of every
/// slot's eigenpair, with a conjugate pair's two slots carrying the same value.
/// It bounds each eigenvalue's backward error from above. An exact zero residual
/// measures zero, whatever the denominator. `vectors` holds faer's right
/// eigenvectors: a real eigenvalue's in its own column, and for
/// `λ = re[i] + i·im[i]` of a conjugate pair, `col(i) + i·col(i + 1)`.
///
/// `Err((slot, gap))` when the pair starting at `slot` is not adjacent with equal
/// real parts and negated imaginary parts. `gap` is `|re[i+1] − re[i]| + |im[i+1] + im[i]|`,
/// or `|im[i]|` when the pair has no second slot.
fn general_eigenpair_backward_errors(
    a: MatRef<'_, f64>,
    re: &Array1<f64>,
    im: &Array1<f64>,
    vectors: MatRef<'_, f64>,
) -> Result<Array1<f64>, (usize, f64)> {
    let n = a.nrows();
    let (frobenius_sq, _, _) = frobenius_trace_and_diagonal_mass(a);
    let frobenius = frobenius_sq.sqrt();
    let mut av = Mat::<f64>::zeros(n, n);
    faer::linalg::matmul::matmul(av.as_mut(), faer::Accum::Replace, a, vectors, 1.0, matmul_parallelism(n, n, n));
    let column_sq = |j: usize| (0..n).map(|k| vectors[(k, j)] * vectors[(k, j)]).sum::<f64>();
    let relative = |residual: f64, scale: f64| if residual == 0.0 { 0.0 } else { residual / scale };
    let mut errors = Array1::<f64>::zeros(n);
    let mut i = 0;
    while i < n {
        if im[i] == 0.0 {
            let lambda = re[i];
            let residual_sq: f64 = (0..n).map(|k| (av[(k, i)] - lambda * vectors[(k, i)]).powi(2)).sum();
            errors[i] = relative(residual_sq.sqrt(), (frobenius + lambda.abs()) * column_sq(i).sqrt());
            i += 1;
        } else {
            if i + 1 >= n {
                return Err((i, im[i].abs()));
            }
            if re[i + 1] != re[i] || im[i + 1] != -im[i] {
                return Err((i, (re[i + 1] - re[i]).abs() + (im[i + 1] + im[i]).abs()));
            }
            // A(x + iy) = (a + ib)(x + iy) is Ax = a·x − b·y and Ay = b·x + a·y.
            let (real, imag) = (re[i], im[i]);
            let residual_sq: f64 = (0..n)
                .map(|k| {
                    let (x, y) = (vectors[(k, i)], vectors[(k, i + 1)]);
                    (av[(k, i)] - real * x + imag * y).powi(2) + (av[(k, i + 1)] - imag * x - real * y).powi(2)
                })
                .sum();
            let vector_norm = (column_sq(i) + column_sq(i + 1)).sqrt();
            let error = relative(residual_sq.sqrt(), (frobenius + real.hypot(imag)) * vector_norm);
            errors[i] = error;
            errors[i + 1] = error;
            i += 2;
        }
    }
    Ok(errors)
}

/// The exact backward error of the eigenvalue `λ = re + i·im` of `A`, as
/// `(σ_min(A − λI) / (‖A‖_F + |λ|), band)`, singular values only, at
/// [`decomposition_parallelism`].
///
/// `σ_min(A − λI)` is the norm of the smallest `E` for which `λ` is an eigenvalue
/// of `A + E`, so it does not depend on how well an eigenvector is determined.
/// faer's eigenvectors are not evidence at a semisimple repeated eigenvalue. Its
/// shifted 2×2 quasi-triangular solve computes `adj(M)·r / det(M)` with
/// `M = B₁ − λI` singular, so the second copy's vector is wrong by an O(1) factor
/// while the eigenvalue is exact (#2627/#2951, probe job 1209094).
///
/// The band charges three things:
/// - the reduction's backward error: `λ` is an eigenvalue of `A + E` with
///   `‖E‖₂ ≤ η_A·‖A‖_F` ([`general_eigen_reduction_band`]);
/// - the SVD's own backward stability ([`crate::roundoff::factor_singular_band`]);
/// - forming `A − λI`, one rounded subtraction per diagonal entry.
fn general_eigenvalue_singular_backward_error(
    a: MatRef<'_, f64>,
    re: f64,
    im: f64,
    reduction: f64,
) -> Result<(f64, f64), svd::SvdError> {
    let n = a.nrows();
    let par = decomposition_parallelism();
    let (frobenius_sq, _, _) = frobenius_trace_and_diagonal_mass(a);
    let magnitude = re.hypot(im);
    let scale = frobenius_sq.sqrt() + magnitude;
    let diagonal_max = (0..n).fold(0.0_f64, |largest, j| largest.max(a[(j, j)].abs()));
    let (sigma_min, sigma_max) = if im == 0.0 {
        let mut shifted = a.to_owned();
        for j in 0..n {
            shifted[(j, j)] -= re;
        }
        let mut s = Diag::<f64>::zeros(n);
        let mut mem = MemBuffer::new(svd::svd_scratch::<f64>(
            n,
            n,
            ComputeSvdVectors::No,
            ComputeSvdVectors::No,
            par,
            Default::default(),
        ));
        svd::svd(shifted.as_ref(), s.as_mut(), None, None, par, MemStack::new(&mut mem), Default::default())?;
        (s.as_ref().column_vector()[n - 1], s.as_ref().column_vector()[0])
    } else {
        let lambda = faer::c64::new(re, im);
        let shifted = Mat::<faer::c64>::from_fn(n, n, |i, j| {
            let value = faer::c64::new(a[(i, j)], 0.0);
            if i == j { value - lambda } else { value }
        });
        let mut s = Diag::<faer::c64>::zeros(n);
        let mut mem = MemBuffer::new(svd::svd_scratch::<faer::c64>(
            n,
            n,
            ComputeSvdVectors::No,
            ComputeSvdVectors::No,
            par,
            Default::default(),
        ));
        svd::svd(shifted.as_ref(), s.as_mut(), None, None, par, MemStack::new(&mut mem), Default::default())?;
        (s.as_ref().column_vector()[n - 1].re, s.as_ref().column_vector()[0].re)
    };
    if scale == 0.0 {
        return Ok((0.0, 0.0));
    }
    let absolute_band = reduction * frobenius_sq.sqrt()
        + crate::roundoff::factor_singular_band(n, n, sigma_max)
        + crate::roundoff::UNIT_ROUNDOFF * (diagonal_max + magnitude);
    let relative = if sigma_min == 0.0 { 0.0 } else { sigma_min / scale };
    Ok((relative, absolute_band / scale))
}

/// Certificate (i)'s band, `η = η_A + 2·γ_{n+1}`, over the reduction's counted
/// backward error `reduction` ([`general_eigen_reduction_band`]). The two
/// `γ_{n+1}` terms charge the eigenvectors' back-substitution and the residual's
/// formation.
fn general_eigen_pair_band(n: usize, reduction: f64) -> f64 {
    reduction + 2.0 * crate::roundoff::accumulation_growth(n + 1)
}

/// Whether certificate (ii)'s trace arm holds ([`general_spectrum_trace_measure`]).
fn general_spectrum_trace_consistent(a: MatRef<'_, f64>, re: &Array1<f64>, reduction: f64) -> bool {
    let (gap, band) = general_spectrum_trace_measure(a, re, reduction);
    gap <= band
}

/// Certificate (ii), the trace, of [`real_general_spectrum`], as
/// `(|Σ re − tr A|, band)`. The computed spectrum is exactly that of `A + E` with
/// `‖E‖_F ≤ η_A·‖A‖_F`, so `Σλ = tr A + tr E` with `|tr E| ≤ √n·‖E‖_F`. Both sums
/// are charged their accumulation bands.
fn general_spectrum_trace_measure(a: MatRef<'_, f64>, re: &Array1<f64>, reduction: f64) -> (f64, f64) {
    let n = a.nrows();
    let (frobenius_sq, trace, diagonal_mass) = frobenius_trace_and_diagonal_mass(a);
    let sum_re: f64 = re.iter().sum();
    let re_mass: f64 = re.iter().map(|value| value.abs()).sum();
    let band = (n as f64).sqrt() * reduction * frobenius_sq.sqrt()
        + crate::roundoff::accumulation_growth(n.saturating_sub(1)) * (diagonal_mass + re_mass);
    ((sum_re - trace).abs(), band)
}

/// Whether certificate (ii)'s Schur arm holds ([`general_spectrum_schur_measure`]).
fn general_spectrum_within_schur_bound(
    a: MatRef<'_, f64>,
    re: &Array1<f64>,
    im: &Array1<f64>,
    reduction: f64,
) -> bool {
    let (magnitude_sq, bound) = general_spectrum_schur_measure(a, re, im, reduction);
    magnitude_sq <= bound
}

/// Certificate (ii), Schur's inequality, of [`real_general_spectrum`], as
/// `(Σ|λ|², bound)`: `Σ|λ|² ≤ ‖A + E‖_F² ≤ (1 + η_A)²·‖A‖_F²`. `‖A‖_F²` is charged
/// the rounding of its `n²` squares and `Σ|λ|²` that of its `2n`. An unconverged
/// slot that inflates a magnitude breaks it.
fn general_spectrum_schur_measure(
    a: MatRef<'_, f64>,
    re: &Array1<f64>,
    im: &Array1<f64>,
    reduction: f64,
) -> (f64, f64) {
    use crate::roundoff::accumulation_growth;
    let n = a.nrows();
    let (frobenius_sq, _, _) = frobenius_trace_and_diagonal_mass(a);
    let magnitude_sq: f64 = re.iter().zip(im.iter()).map(|(r, j)| r * r + j * j).sum();
    let bound = (1.0 + reduction).powi(2) * frobenius_sq * (1.0 + accumulation_growth(n * n))
        + accumulation_growth(2 * n) * magnitude_sq;
    (magnitude_sq, bound)
}

/// #2627 — which measurement certified a slot's eigenvalue in
/// [`real_general_spectrum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EigenvalueBackwardErrorSource {
    /// The residual `‖Av − λv‖` of faer's right eigenvector, an upper bound on the
    /// eigenvalue's backward error.
    VectorResidual,
    /// The exact backward error `σ_min(A − λI)`. It is measured only where faer's
    /// eigenvector does not certify the eigenvalue, e.g. at a semisimple repeat.
    SingularValue,
}

/// #2627 — a real square matrix's certified spectrum ([`real_general_spectrum`])
/// with the measurements that certified it.
#[derive(Clone, Debug)]
pub struct CertifiedGeneralSpectrum {
    /// Real parts. Conjugate pairs are adjacent, the member with the positive
    /// imaginary part first.
    pub re: Array1<f64>,
    /// Imaginary parts, `0.0` exactly for a real eigenvalue.
    pub im: Array1<f64>,
    /// Per slot, the measured backward error of its eigenvalue relative to
    /// `‖A‖_F + |λ|`, from the source in `sources`. A conjugate pair's two slots carry
    /// the same value.
    pub backward_errors: Array1<f64>,
    /// Per slot, the band its backward error was certified against.
    /// - A `VectorResidual` slot's band is `η = η_A + 2·γ_{n+1}`
    ///   (`general_eigen_pair_band`).
    /// - A `SingularValue` slot's band is `η_A` plus the SVD's and the shift's rounding
    ///   (`general_eigenvalue_singular_backward_error`).
    ///
    /// `η_A` counts faer's iteration cap, not the iterations run, so it grows like
    /// `60·n³·u`. A decision that needs tighter evidence reads `backward_errors`.
    pub bands: Array1<f64>,
    /// Per slot, which measurement certified it.
    pub sources: Vec<EigenvalueBackwardErrorSource>,
}

/// #2627 — the eigenvalues of a real square matrix at [`evd_parallelism`],
/// certified after faer returns, with the backward errors that certified them.
///
/// Conjugate pairs are adjacent, the member with the positive imaginary part
/// first, and a real eigenvalue has `im == 0.0` exactly. Non-finite input is
/// refused before faer sees it.
///
/// **Why it certifies.** faer 0.24's `evd_real` discards the info return of its
/// Schur QR iteration (`linalg::evd::evd_imp`, mod.rs:1083-1094 in 0.24.0 and
/// 0.24.4). An iteration that exhausts its cap leaves shift estimates in the
/// undeflated slots and still returns `Ok(())`, and the iteration itself is
/// `pub(crate)` in faer. So the helper computes the right eigenvectors internally.
/// It refuses as `GeneralEigenCertificateRefused`, naming the arm, the slot, the
/// measured value and the band, unless all of these hold:
/// - (i) every eigenvalue's backward error is within its band. First the
///   residual of faer's eigenvector (`general_eigenpair_backward_errors`) is
///   compared with `η` (`general_eigen_pair_band`); it bounds the backward error
///   from above. Where it does not certify, faer's vector is not evidence either
///   way, so the exact backward error `σ_min(A − λI)` is measured instead
///   (`general_eigenvalue_singular_backward_error`), one singular-values-only SVD
///   per such eigenvalue.
/// - (ii) `Σ re` agrees with `tr A` (`general_spectrum_trace_measure`), and
///   Schur's inequality `Σ|λ|² ≤ ‖A‖_F²` holds
///   (`general_spectrum_schur_measure`), each within its band.
/// - Conjugate pairs are adjacent with equal real parts and negated imaginary parts.
///
/// faer's own failures stay `GeneralEigen(EvdError)` and `SvdNoConvergence`.
///
/// An undeflated slot has an O(1) relative backward error, far outside the band.
///
/// **Semisimple repeats.** At a repeated eigenvalue with a full eigenspace, faer's
/// second eigenvector is wrong by an O(1) factor while the eigenvalue is exact, so
/// that slot is certified by `σ_min`.
///
/// **What it does not refuse.** Eigenvalues of a defective or nearly defective
/// matrix, such as a Jordan block with or without a 1e-12 perturbation, are
/// backward-exact: each is an exact eigenvalue of a matrix within the band of `A`.
/// They certify, though their forward error can be far larger than the band. A
/// consumer that needs forward accuracy needs a condition estimate, which this
/// certificate is not.
///
/// **Known limit.** A multiplicity error with a correct eigenvalue sum passes
/// every arm: two slots on one eigenvalue while another is missing.
///
/// **faer dependency.** This reads faer's info-discarding `evd_imp`, its
/// iteration cap, and its conjugate-pair eigenvector convention. Like
/// `EVD_DEPLOYMENT_DEGREE`, re-read them whenever faer is bumped.
pub fn real_general_spectrum<S: Data<Elem = f64>>(
    matrix: &ArrayBase<S, Ix2>,
) -> Result<CertifiedGeneralSpectrum, FaerLinalgError> {
    let owned = matrix.to_owned();
    let n = owned.nrows();
    if n != owned.ncols() {
        return Err(FaerLinalgError::FactorizationFailed {
            context: "general eigenvalues: non-square input",
        });
    }
    if n == 0 {
        return Ok(CertifiedGeneralSpectrum {
            re: Array1::zeros(0),
            im: Array1::zeros(0),
            backward_errors: Array1::zeros(0),
            bands: Array1::zeros(0),
            sources: Vec::new(),
        });
    }
    if owned.iter().any(|value| !value.is_finite()) {
        return Err(FaerLinalgError::FactorizationFailed {
            context: "general eigenvalues: non-finite input",
        });
    }
    // A 1×1 matrix is its own eigenvalue, exactly; there is nothing to reduce.
    if n == 1 {
        return Ok(CertifiedGeneralSpectrum {
            re: Array1::from_elem(1, owned[[0, 0]]),
            im: Array1::zeros(1),
            backward_errors: Array1::zeros(1),
            bands: Array1::from_elem(1, general_eigen_pair_band(1, general_eigen_reduction_band(1))),
            sources: vec![EigenvalueBackwardErrorSource::VectorResidual],
        });
    }
    let view = FaerArrayView::new(&owned);
    let (re, im, vectors) = catch_unwind(AssertUnwindSafe(|| general_evd(view.as_ref())))
        .map_err(|_| FaerLinalgError::FactorizationFailed {
            context: "general eigendecomposition panic boundary",
        })?
        .map_err(FaerLinalgError::GeneralEigen)?;
    let reduction = general_eigen_reduction_band(n);
    let band = general_eigen_pair_band(n, reduction);
    let mut backward_errors = general_eigenpair_backward_errors(view.as_ref(), &re, &im, vectors.as_ref())
        .map_err(|(slot, gap)| FaerLinalgError::GeneralEigenCertificateRefused {
            arm: "conjugate pairing",
            slot,
            measured: gap,
            band: 0.0,
        })?;
    let mut bands = Array1::from_elem(n, band);
    let mut sources = vec![EigenvalueBackwardErrorSource::VectorResidual; n];
    // One SVD per distinct failing eigenvalue. For a real A, σ_min(A − λI) = σ_min(A − λ̄I), so a value and its
    // conjugate share one measurement, keyed on (re, |im|).
    let mut measured_shifts: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut i = 0;
    while i < n {
        let width = if im[i] == 0.0 { 1 } else { 2 };
        if !(backward_errors[i] <= band) {
            let key = (re[i], im[i].abs());
            let (measured, singular_band) = match measured_shifts
                .iter()
                .find(|(shift, _)| *shift == key)
            {
                Some(&(_, outcome)) => outcome,
                None => {
                    let outcome = catch_unwind(AssertUnwindSafe(|| {
                        general_eigenvalue_singular_backward_error(
                            view.as_ref(),
                            re[i],
                            im[i],
                            reduction,
                        )
                    }))
                    .map_err(|_| FaerLinalgError::FactorizationFailed {
                        context: "general eigenvalue backward-error SVD panic boundary",
                    })?
                    .map_err(|_| FaerLinalgError::SvdNoConvergence {
                        context: "general eigenvalue backward error sigma_min(A - lambda I)",
                    })?;
                    measured_shifts.push((key, outcome));
                    outcome
                }
            };
            if !(measured <= singular_band) {
                return Err(FaerLinalgError::GeneralEigenCertificateRefused {
                    arm: "eigenvalue backward error sigma_min(A - lambda I)",
                    slot: i,
                    measured,
                    band: singular_band,
                });
            }
            for k in i..i + width {
                backward_errors[k] = measured;
                bands[k] = singular_band;
                sources[k] = EigenvalueBackwardErrorSource::SingularValue;
            }
        }
        i += width;
    }
    if !general_spectrum_trace_consistent(view.as_ref(), &re, reduction) {
        let (gap, trace_band) = general_spectrum_trace_measure(view.as_ref(), &re, reduction);
        return Err(FaerLinalgError::GeneralEigenCertificateRefused {
            arm: "trace",
            slot: 0,
            measured: gap,
            band: trace_band,
        });
    }
    if !general_spectrum_within_schur_bound(view.as_ref(), &re, &im, reduction) {
        let (magnitude_sq, schur_bound) = general_spectrum_schur_measure(view.as_ref(), &re, &im, reduction);
        return Err(FaerLinalgError::GeneralEigenCertificateRefused {
            arm: "Schur inequality",
            slot: 0,
            measured: magnitude_sq,
            band: schur_bound,
        });
    }
    let mut im = im;
    let mut i = 0;
    while i < n {
        if im[i] < 0.0 {
            im[i] = -im[i];
            im[i + 1] = -im[i + 1];
        }
        i += if im[i] == 0.0 { 1 } else { 2 };
    }
    Ok(CertifiedGeneralSpectrum { re, im, backward_errors, bands, sources })
}

/// faer's real eigendecomposition with right eigenvectors, at [`evd_parallelism`].
fn general_evd(a: MatRef<'_, f64>) -> Result<(Array1<f64>, Array1<f64>, Mat<f64>), solvers::EvdError> {
    let n = a.nrows();
    let par = evd_parallelism(n);
    let mut re = Diag::<f64>::zeros(n);
    let mut im = Diag::<f64>::zeros(n);
    let mut vectors = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(faer::linalg::evd::evd_scratch::<f64>(
        n,
        faer::linalg::evd::ComputeEigenvectors::No,
        faer::linalg::evd::ComputeEigenvectors::Yes,
        par,
        Default::default(),
    ));
    faer::linalg::evd::evd_real(
        a,
        re.as_mut(),
        im.as_mut(),
        None,
        Some(vectors.as_mut()),
        par,
        MemStack::new(&mut mem),
        Default::default(),
    )?;
    Ok((diag_to_array(re.as_ref()), diag_to_array(im.as_ref()), vectors))
}

impl<S: Data<Elem = f64>> FaerEigh for ArrayBase<S, Ix2> {
    fn eigh(&self, side: Side) -> Result<(Array1<f64>, Array2<f64>), FaerLinalgError> {
        fn try_eigh(
            matrix: &Array2<f64>,
            side: Side,
        ) -> Result<(Array1<f64>, Array2<f64>), FaerLinalgError> {
            let faerview = FaerArrayView::new(matrix);
            // #2267/#2738 — time the decomposition and name the parallelism that
            // governed it: the degree passed to faer per call (#2627), never
            // faer's process-global policy.
            //
            // This is `O(dim^3)`, so at `dim` in the thousands the difference
            // between sequential and a wide pool is hours. #2267 lost two
            // three-hour jobs to a decomposition that was silent about both its
            // duration and its parallelism; the count makes "one slow call or
            // many?" answerable without a second run.
            let eigh_started = std::time::Instant::now();
            let eigh_par = evd_parallelism(matrix.nrows());
            let (s, u) = catch_unwind(AssertUnwindSafe(|| self_adjoint_evd(faerview.as_ref(), side)))
                .map_err(|_| FaerLinalgError::FactorizationFailed {
                    context: "self-adjoint eigendecomposition panic boundary",
                })?
                .map_err(FaerLinalgError::SelfAdjointEigen)?;
            let eigh_elapsed = eigh_started.elapsed();
            let eigh_calls = EIGH_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
            let eigh_nanos_total = EIGH_NANOS
                .fetch_add(eigh_elapsed.as_nanos() as u64, Ordering::Relaxed)
                + eigh_elapsed.as_nanos() as u64;
            log::trace!(
                "[eigh] dim={} elapsed={:.3}s faer_parallelism={:?} \
                 calls_so_far={eigh_calls} cumulative={:.3}s",
                matrix.nrows(),
                eigh_elapsed.as_secs_f64(),
                eigh_par,
                eigh_nanos_total as f64 / 1e9,
            );
            let values = diag_to_array(s.as_ref());
            let vectors = mat_to_array(u.as_ref());
            Ok((values, vectors))
        }

        let owned = self.to_owned();
        if owned.nrows() != owned.ncols() {
            return Err(FaerLinalgError::FactorizationFailed {
                context: "self-adjoint eigendecomposition non-square input",
            });
        }
        if owned.nrows() == 0 {
            return Ok((Array1::zeros(0), Array2::zeros((0, 0))));
        }
        if owned.iter().any(|value| !value.is_finite()) {
            return Err(FaerLinalgError::SelfAdjointEigenNonFiniteInput {
                context: "self-adjoint eigendecomposition input validation",
            });
        }
        if let Ok((evals, evecs)) = try_eigh(&owned, side)
            && evals.iter().all(|value| value.is_finite())
            && evecs.iter().all(|value| value.is_finite())
        {
            return Ok((evals, evecs));
        }

        let mut repaired = owned.clone();
        crate::matrix::symmetrize_in_place(&mut repaired);

        let scale = repaired
            .iter()
            .fold(0.0_f64, |acc, &value| acc.max(value.abs()));
        if scale == 0.0 {
            // The zero matrix has nothing to scale by; its eigenpairs are exactly
            // (0, I).
            let n = repaired.nrows();
            return Ok((Array1::zeros(n), Array2::eye(n)));
        }
        let scaled = repaired.mapv(|value| value / scale);
        // The repair is exact preconditioning and nothing else: the symmetrized
        // matrix divided by its own magnitude, decomposed once. A decomposition
        // that still fails or returns non-finite pairs is refused. It is never
        // retried on a diagonally shifted matrix until some shift happens to
        // succeed (SPEC rule 21, #2902).
        let (mut evals, evecs) = try_eigh(&scaled, side)?;
        if evals.iter().any(|value| !value.is_finite())
            || evecs.iter().any(|value| !value.is_finite())
        {
            return Err(FaerLinalgError::SelfAdjointEigenNonFiniteInput {
                context: "self-adjoint eigendecomposition repaired output validation",
            });
        }
        for value in &mut evals {
            *value *= scale;
        }
        Ok((evals, evecs))
    }
}

pub struct FaerCholeskyFactor {
    factor: FaerLlt<f64>,
}

impl FaerCholeskyFactor {
    pub fn solvevec(&self, rhs: &Array1<f64>) -> Array1<f64> {
        let mut rhs = rhs.to_owned();
        let mut rhsview = array1_to_col_matmut(&mut rhs);
        self.factor.solve_in_place(rhsview.as_mut());
        rhs
    }

    pub fn solve_mat_in_place(&self, rhs: &mut Array2<f64>) {
        let mut rhsview = array2_to_matmut(rhs);
        self.factor.solve_in_place(rhsview.as_mut());
    }

    pub(crate) fn solve_mat_into<S: Data<Elem = f64>>(
        &self,
        rhs: &ArrayBase<S, Ix2>,
        out: &mut Array2<f64>,
    ) {
        if out.dim() != rhs.dim() {
            *out = Array2::<f64>::zeros(rhs.dim());
        }
        out.assign(rhs);
        self.solve_mat_in_place(out);
    }

    pub fn solve_mat(&self, rhs: &Array2<f64>) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros(rhs.dim());
        self.solve_mat_into(rhs, &mut out);
        out
    }

    pub fn diag(&self) -> Array1<f64> {
        diag_to_array(self.factor.lower().diagonal())
    }

    pub fn lower_triangular(&self) -> Array2<f64> {
        mat_to_array(self.factor.lower())
    }
}

impl crate::matrix::FactorizedSystem for FaerCholeskyFactor {
    fn solve(&self, rhs: &Array1<f64>) -> Result<Array1<f64>, String> {
        let out = self.solvevec(rhs);
        if out.iter().all(|value| value.is_finite()) {
            Ok(out)
        } else {
            Err("strict Cholesky solve produced non-finite values".to_string())
        }
    }

    fn solvemulti(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, String> {
        let out = self.solve_mat(rhs);
        if out.iter().all(|value| value.is_finite()) {
            Ok(out)
        } else {
            Err("strict Cholesky multi-solve produced non-finite values".to_string())
        }
    }

    fn logdet(&self) -> f64 {
        cholesky_factor_logdet(self.factor.lower())
    }
}

pub trait FaerCholesky {
    fn cholesky(&self, side: Side) -> Result<FaerCholeskyFactor, FaerLinalgError>;
}

impl<S: Data<Elem = f64>> FaerCholesky for ArrayBase<S, Ix2> {
    fn cholesky(&self, side: Side) -> Result<FaerCholeskyFactor, FaerLinalgError> {
        let faerview = FaerArrayView::new(self);
        let factor = FaerLlt::new(faerview.as_ref(), side).map_err(FaerLinalgError::Cholesky)?;
        Ok(FaerCholeskyFactor { factor })
    }
}

pub trait FaerQr {
    fn qr(&self) -> Result<(Array2<f64>, Array2<f64>), FaerLinalgError>;
}

impl<S: Data<Elem = f64>> FaerQr for ArrayBase<S, Ix2> {
    fn qr(&self) -> Result<(Array2<f64>, Array2<f64>), FaerLinalgError> {
        let faerview = FaerArrayView::new(self);
        let (basis, coeff, r) = householder_qr(faerview.as_ref());
        let mut q = Mat::<f64>::identity(basis.nrows(), basis.ncols());
        apply_householder_on_the_left(basis.as_ref(), coeff.as_ref(), q.as_mut());
        Ok((mat_to_array(q.as_ref()), mat_to_array(r.as_ref())))
    }
}

/// Compute an orthonormal basis for `null(a^T)` using column-pivoted QR on `a`.
///
/// This is intended for tall/skinny matrices where `a ∈ R^{m×n}` with `m >= n`.
/// If `A P^T = Q R`, then the trailing `m-rank(A)` columns of `Q` span
/// `null(A^T)`.
///
/// The trailing columns of `Q` are reconstructed by applying the stored
/// Householder reflector sequence to canonical basis vectors. When `A` is
/// numerically rank zero (e.g. an entirely unpenalized block penalty in a
/// parametric-only GLM), *every* reflector is degenerate — the Householder
/// vector of a zero column has zero norm, so faer's coefficients become
/// non-finite and the reconstructed basis is filled with `NaN`. Mathematically
/// a rank-zero `m×n` matrix has `null(A^T) = R^m`, whose canonical orthonormal
/// basis is the identity, so we return `I_m` directly instead of routing through
/// the (undefined) reflectors. This keeps every downstream consumer — REML
/// null-space log-determinants, identifiability audits — finite and exact for
/// the fully-unpenalized case. For `rank >= 1` at least one well-defined
/// reflector seeds the block, and the reconstruction stays finite.
///
/// The rank is the factorization's rank at working precision
/// ([`PivotedQrRank`]).
pub fn rrqr_nullspace_basis<S: Data<Elem = f64>>(
    a: &ArrayBase<S, Ix2>,
) -> Result<(Array2<f64>, usize), FaerLinalgError> {
    rrqr_nullspace_basis_inner(a, RrqrRankCutoff::WorkingPrecision)
}

/// How [`rrqr_nullspace_basis_with_cutoff`] and [`rrqr_nullspace_basis`]
/// separate the rank from the null space.
#[derive(Debug, Clone, Copy)]
enum RrqrRankCutoff {
    /// The factorization's rank at working precision ([`PivotedQrRank`]). This
    /// asks "is this direction distinguishable from zero at all?".
    WorkingPrecision,
    /// A cutoff the caller supplies on the pivots `|R_ii|`, in the units of
    /// `a`'s singular values. Use this when an external convention fixes the
    /// null/range split (for example a penalty spectrum's
    /// `spectral_tolerance`) rather than float representability, so two
    /// consumers of the same object cannot disagree about which directions are
    /// unpenalized.
    Absolute(f64),
}

/// Numerical rank of a column-pivoted Householder QR at working precision
/// (#4045).
///
/// # Rule
///
/// The computed `R̂` is the exact factor of `(A + ΔA)Π = QR̂`, where `Q` is
/// orthogonal and `‖ΔA‖_F ≤ band`
/// ([`crate::roundoff::householder_qr_backward_band`]). Split `R̂` at `k`:
///
/// ```text
/// (A + ΔA)Π = Q·[R₁₁ R₁₂; 0 0] + Q·[0 0; 0 R₂₂]
/// ```
///
/// Dropping the trailing block moves the factored matrix by `‖R₂₂‖_F`. When
/// `‖R₂₂‖_F ≤ band`, that move is no larger than the error the factorization
/// has already committed. At working precision `A` is then indistinguishable
/// from a rank-`k` matrix.
///
/// The rank is the smallest such `k`. The trailing norm
/// `T_k = (Σ_{i≥k} ‖R̂_{i,i:}‖²)^{1/2}` does not increase with `k`, so the rank
/// is the number of `T_k` above the band.
///
/// # Units
///
/// Both sides are in `A`'s units. The rule charges the whole trailing block
/// against the whole backward error, rather than each pivot against a multiple
/// of the leading one. A dependent column therefore cannot hide behind other
/// small pivots.
pub struct PivotedQrRank {
    /// Number of leading pivots whose trailing block exceeds the band.
    pub rank: usize,
    /// The backward-error band `‖ΔA‖_F` the trailing blocks are compared to.
    pub band: f64,
    /// `T_k` for `k = 0..=min(m, n)`. `T_0 = ‖R̂‖_F` and `T_{min(m,n)} = 0`.
    pub trailing_norms: Vec<f64>,
}

impl PivotedQrRank {
    /// Rank of the thin `R̂` (`min(m, n) × n`) of a pivoted QR. `design_rows` is
    /// the number of rows of the matrix the factorization stands for. That is
    /// `R̂`'s own `m` for a tall QR, or the row count of the design behind a
    /// Gram.
    fn of(r: MatRef<'_, f64>, design_rows: usize) -> Result<Self, FaerLinalgError> {
        let diag_len = r.nrows().min(r.ncols());
        let mut scale = 0.0_f64;
        let mut finite = true;
        for i in 0..diag_len {
            for j in i..r.ncols() {
                let value = r[(i, j)];
                finite &= value.is_finite();
                scale = scale.max(value.abs());
            }
        }
        if !finite {
            return Err(FaerLinalgError::FactorizationFailed {
                context: "pivoted QR rank: the factor has non-finite entries",
            });
        }
        // Summed from the bottom, scaled by the largest entry so the squares
        // cannot overflow. The running sum only grows, so `T_k` is exactly
        // non-increasing in `k`.
        let mut trailing_norms = vec![0.0_f64; diag_len + 1];
        if scale > 0.0 {
            let mut sum = 0.0_f64;
            for i in (0..diag_len).rev() {
                for j in i..r.ncols() {
                    let value = r[(i, j)] / scale;
                    sum += value * value;
                }
                trailing_norms[i] = scale * sum.sqrt();
            }
        }
        let band = crate::roundoff::householder_qr_backward_band(
            design_rows,
            r.ncols(),
            trailing_norms[0],
        );
        let rank = trailing_norms.iter().filter(|&&norm| norm > band).count();
        Ok(Self {
            rank,
            band,
            trailing_norms,
        })
    }
}

/// [`rrqr_nullspace_basis`] with an explicit absolute cutoff on the pivoted
/// `|R_ii|` (in the units of `a`'s singular values) instead of the rank at
/// working precision.
///
/// A rank decision is a *convention*, not a fact about floats: the same matrix
/// has a different null space depending on the scale below which a direction
/// counts as unpenalized. When one consumer answers that question with
/// machine-epsilon and another with a penalty-spectrum tolerance five decades
/// looser, they silently describe different models of the same block (gam#2433:
/// a Duchon smooth's realized penalty topology changed between two builders for
/// exactly this reason). Callers that already own such a convention pass it
/// here rather than re-deriving one.
pub fn rrqr_nullspace_basis_with_cutoff<S: Data<Elem = f64>>(
    a: &ArrayBase<S, Ix2>,
    cutoff: f64,
) -> Result<(Array2<f64>, usize), FaerLinalgError> {
    rrqr_nullspace_basis_inner(a, RrqrRankCutoff::Absolute(cutoff))
}

fn rrqr_nullspace_basis_inner<S: Data<Elem = f64>>(
    a: &ArrayBase<S, Ix2>,
    cutoff: RrqrRankCutoff,
) -> Result<(Array2<f64>, usize), FaerLinalgError> {
    // A matrix with no nonzero entry has rank zero at any precision, and its
    // pivoted QR runs every Householder step on a zero column, whose reflector
    // is `0/0`: the factor it returns is not finite, so neither rank rule can
    // read it. The whole space is the null space.
    if a.iter().all(|&value| value == 0.0) {
        return Ok((Array2::<f64>::eye(a.nrows()), 0));
    }
    let faerview = FaerArrayView::new(a);
    let qr = ColumnPivotedQr::new(faerview.as_ref());
    let r = qr.thin_r();
    let rank = match cutoff {
        RrqrRankCutoff::WorkingPrecision => PivotedQrRank::of(r, a.nrows())?.rank,
        RrqrRankCutoff::Absolute(tol) => {
            let diag_len = r.nrows().min(r.ncols());
            (0..diag_len).filter(|&i| r[(i, i)].abs() > tol).count()
        }
    };
    let z = if rank >= a.nrows() {
        Array2::<f64>::zeros((a.nrows(), 0))
    } else if rank == 0 {
        // Numerically rank-zero input: the whole space is the null space.
        // Return the canonical orthonormal basis directly; the Householder
        // reflectors of a zero matrix are degenerate and would yield NaN.
        Array2::<f64>::eye(a.nrows())
    } else {
        let nullity = a.nrows() - rank;
        let mut selector = Mat::<f64>::zeros(a.nrows(), nullity);
        for j in 0..nullity {
            selector[(rank + j, j)] = 1.0;
        }
        apply_householder_on_the_left(qr.basis.as_ref(), qr.coeff.as_ref(), selector.as_mut());
        mat_to_array(selector.as_ref())
    };
    Ok((z, rank))
}

/// Result of a column-pivoted QR with rank detection and column permutation.
///
/// `A · P = Q · R` where the permutation `P` is exposed as the forward index
/// array: column `j` of `A · P` corresponds to original column
/// `column_permutation[j]` of `A`. With rank `r < min(m, n)`, the trailing
/// `min(m, n) - r` entries of `column_permutation` name the columns that the
/// pivoted QR demoted past the rank threshold — i.e., the columns identified
/// as redundant. Identifiability auditors (`identifiability::audit`)
/// use that suffix to attribute `DroppedColumn` entries to specific original
/// columns.
pub struct RrqrWithPermutation {
    pub rank: usize,
    pub column_permutation: Vec<usize>,
    /// The backward-error band [`PivotedQrRank::band`] the rank was read against.
    pub rank_tol: f64,
}

/// Column-pivoted rank-revealing QR returning the rank, the column permutation,
/// and the band the rank was read against. Use this when callers need to name
/// which columns the pivoted QR demoted.
///
/// The rank is the same one [`rrqr_nullspace_basis`] uses, the rank at working
/// precision ([`PivotedQrRank`]). Returns `Err` when `a` has zero rows or the
/// factor is not finite.
pub fn rrqr_with_permutation<S: Data<Elem = f64>>(
    a: &ArrayBase<S, Ix2>,
) -> Result<RrqrWithPermutation, FaerLinalgError> {
    if a.nrows() == 0 {
        return Err(FaerLinalgError::FactorizationFailed {
            context: "rrqr_with_permutation: input has zero rows",
        });
    }
    let faerview = FaerArrayView::new(a);
    let qr = ColumnPivotedQr::new(faerview.as_ref());
    let resolved = PivotedQrRank::of(qr.thin_r(), a.nrows())?;
    Ok(RrqrWithPermutation {
        rank: resolved.rank,
        column_permutation: qr.forward.clone(),
        rank_tol: resolved.band,
    })
}

/// Result of a Gram-driven column-pivoted RRQR (see
/// [`rrqr_from_gram_with_permutation`]). It carries the same rank, permutation
/// and band as [`RrqrWithPermutation`], plus a `verdict_margin` that measures
/// how unambiguous the rank cut is. A large margin means squaring the design
/// into a Gram could not have flipped any rank decision. A small margin means
/// the verdict sits near the cliff, and the caller should re-confirm it on the
/// full (un-squared) design.
pub struct RrqrFromGram {
    pub rank: usize,
    pub column_permutation: Vec<usize>,
    /// The backward-error band [`PivotedQrRank::band`] the rank was read
    /// against, priced for the tall `m_rows × p` design.
    pub rank_tol: f64,
    /// The smallest of three ratios, all `≥ 1` exactly when the verdict is
    /// clear of its cliff:
    ///
    /// - `T_{rank−1} / band`: how far the smallest kept trailing block is
    ///   above the band.
    /// - `band / T_rank`: how far the largest dropped trailing block is below
    ///   it.
    /// - `min kept |R_ii| / (√ε·|R_00|)`: how far the smallest kept pivot is
    ///   above the Gram-squaring precision floor.
    ///
    /// It is `∞` when no term applies, for example at rank 0 with a zero Gram.
    pub verdict_margin: f64,
}

/// Column-pivoted rank-revealing QR computed from the design's `p × p` Gram
/// `G = AᵀA` (or penalty-augmented `AᵀA + SᵀS`) instead of from the tall
/// `m × p` design itself.
///
/// # Why this is exact (in exact arithmetic)
///
/// At each step, column-pivoted QR selects the not-yet-pivoted column with the
/// largest residual norm, where the residual is the part orthogonal to the
/// columns already chosen. Those residual norms depend only on the column
/// *inner products*, i.e. on the Gram `G`. So do the resulting pivot sequence,
/// the rows of `R`, and hence the rank cut.
///
/// Take any square-root factor `F` with `FᵀF = G`. Running col-piv QR on `F`
/// reproduces the pivot order and the rows of `R` (up to sign) that col-piv QR
/// on the original `m × p` matrix would produce, because both see the same
/// column geometry. This lets the joint identifiability rank verdict run in
/// `O(p³)` instead of streaming all `m ≈ 2·10⁵` rows again.
///
/// # Band
///
/// The rank is read against the backward-error band of the *tall* QR that this
/// factorization stands in for, so the caller passes `m_rows`. That is the row
/// count of the original design, including any appended penalty rows.
/// `‖R‖_F = ‖F‖_F = ‖A‖_F`, so the band ([`PivotedQrRank`]) is the one the tall
/// [`rrqr_with_permutation`] computes, up to the rounding of `G`.
///
/// # Finite-precision guard
///
/// Forming `G = AᵀA` squares the condition number, so a rank decision that sits
/// right at the band could in principle flip. The returned `verdict_margin`
/// lets the caller detect that case and re-confirm on the tall design. In the
/// common well-separated case (full column rank, every trailing block orders of
/// magnitude above the band, every pivot far above the Gram floor) the margin
/// is large and the tall pass is not needed.
pub fn rrqr_from_gram_with_permutation<S: Data<Elem = f64>>(
    gram: &ArrayBase<S, Ix2>,
    m_rows: usize,
) -> Result<RrqrFromGram, FaerLinalgError> {
    let p = gram.ncols();
    if p == 0 {
        return Ok(RrqrFromGram {
            rank: 0,
            column_permutation: Vec::new(),
            rank_tol: 0.0,
            verdict_margin: 0.0,
        });
    }
    if gram.nrows() != p {
        return Err(FaerLinalgError::FactorizationFailed {
            context: "rrqr_from_gram_with_permutation: Gram is not square",
        });
    }
    // Symmetric square-root factor F (p×p) with FᵀF = G. The Gram is PSD by
    // construction (AᵀA), so its eigendecomposition G = V·diag(λ)·Vᵀ gives the
    // factor F = diag(√λ₊)·Vᵀ (rows indexed by eigenpair, columns by original
    // design column). Any factor with FᵀF = G reproduces the same column
    // geometry, which is all col-piv QR consumes. We use the eigen square root
    // rather than a bare Cholesky because Cholesky fails on the numerically
    // semidefinite Gram, which is exactly the rank-deficient case we must
    // classify. Tiny negative eigenvalues from finite precision are clamped to
    // zero.
    let (evals, evecs) = gram.eigh(Side::Lower)?;
    let mut f = Array2::<f64>::zeros((p, p));
    for k in 0..p {
        let scale = evals[k].max(0.0).sqrt();
        if scale == 0.0 {
            continue;
        }
        for i in 0..p {
            f[[k, i]] = scale * evecs[[i, k]];
        }
    }
    // A single col-piv QR on F. Its pivot order and the rows of R equal those
    // of col-piv QR on the original tall design (FᵀF = G), so the rank is read
    // against the tall design's band.
    let faer_f = FaerArrayView::new(&f);
    let qr = ColumnPivotedQr::new(faer_f.as_ref());
    let r = qr.thin_r();
    let resolved = PivotedQrRank::of(r, m_rows)?;
    let rank = resolved.rank;
    let band = resolved.band;
    let diag_len = r.nrows().min(r.ncols());
    let pivots: Vec<f64> = (0..diag_len).map(|i| r[(i, i)].abs()).collect();
    let leading_diag = pivots.first().copied().unwrap_or(0.0);
    let column_permutation = qr.forward.clone();
    // Margin: how far the verdict is from the cliff, on both sides.
    // `T_{rank−1} > band ≥ T_rank` by the rank rule.
    let kept_margin = if rank == 0 {
        f64::INFINITY
    } else {
        resolved.trailing_norms[rank - 1] / band
    };
    // An exactly zero trailing block sits infinitely far below any band.
    let dropped_tail = resolved.trailing_norms[rank];
    let dropped_margin = if dropped_tail == 0.0 {
        f64::INFINITY
    } else {
        band / dropped_tail
    };
    // Gram-squaring precision floor. Forming `G = XᵀX` collapses the bottom
    // half of the spectrum. A true singular value below `√ε · σ_max` is lost in
    // the rounding of `G`, because its squared value `σ² < ε·σ_max²` is below
    // the rounding of `G`'s largest entries. The eigen square root then
    // RESURRECTS it as a SPURIOUS pivot of magnitude `≈ √(ε·σ_max²) = √ε·σ_max`,
    // orders of magnitude ABOVE the true σ and above the band.
    //
    // That artefact makes col-piv QR on `F` KEEP a column the tall (un-squared)
    // QR would demote. An EXACTLY collinear alias (true σ = 0, so `σ² = 0`
    // rounded up to `≈ ε·σ_max²`) shows up as a kept pivot near `√ε·leading`.
    // That over-ranks the design and drops nothing. In gam#933, a
    // callback-owned column aliased with a higher-priority anchor was never
    // demoted, so the reduction never ran, and the MAP-uniqueness check then
    // fired on the raw collinear joint design.
    //
    // `T_{rank−1} / band` does NOT catch this. The spurious pivot sits
    // comfortably above the band, so that margin reports a falsely confident
    // verdict. The honest test is whether the smallest KEPT pivot is itself
    // near the Gram precision floor `√ε·leading`. If it is, the Gram path cannot
    // distinguish it from a true zero, and the verdict MUST be re-confirmed on
    // the full-precision tall design.
    //
    // Encode that as a third margin term `min_kept / (√ε·leading)`. A kept
    // pivot in the floor regime then shrinks `verdict_margin` below the
    // caller's threshold. For a genuinely full-rank design, every kept pivot is
    // `≫ √ε·leading`, so this term is large and the fast path stays intact. A
    // kept pivot implies a positive leading pivot, so this floor is positive
    // wherever it divides.
    let min_kept = pivots[..rank].iter().copied().fold(f64::INFINITY, f64::min);
    let gram_precision_floor = f64::EPSILON.sqrt() * leading_diag;
    let kept_floor_margin = if rank == 0 {
        f64::INFINITY
    } else {
        min_kept / gram_precision_floor
    };
    let verdict_margin = kept_margin.min(dropped_margin).min(kept_floor_margin);
    Ok(RrqrFromGram {
        rank,
        column_permutation,
        rank_tol: band,
        verdict_margin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, s};

    /// Local mirror of the audit's `JOINT_GRAM_RRQR_MIN_VERDICT_MARGIN` fallback
    /// threshold, used only by the regression tests below to assert the verdict
    /// margin lands on the correct side of the cliff. Kept in sync by value (1e3).
    const JOINT_GRAM_RRQR_TRUST_MARGIN_FOR_TEST: f64 = 1.0e3;

    fn sorted_spectrum(values: &Diag<f64>) -> Vec<f64> {
        let column = values.as_ref().column_vector();
        let mut spectrum: Vec<f64> = (0..column.nrows()).map(|k| column[k]).collect();
        spectrum.sort_by(f64::total_cmp);
        spectrum
    }

    /// A matrix whose squared entries underflow is decomposed at normal scale. On an exact
    /// diagonal the scaled decomposition returns the diagonal itself, to the quantum. Positive
    /// control: decomposed as given, the same matrix's `−2⁻¹⁰⁷⁴` came back as `−3.96e−320`.
    #[test]
    fn an_underflowing_matrix_is_decomposed_at_normal_scale() {
        let quantum = f64::from_bits(1);
        let a = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => 3.0e-313,
            (1, 1) => -quantum,
            _ => 0.0,
        });
        let (given, _) = self_adjoint_evd_as_given(a.as_ref(), Side::Lower).expect("decomposes as given");
        let (scaled, _) = self_adjoint_evd(a.as_ref(), Side::Lower).expect("decomposes at normal scale");
        let (given, scaled) = (sorted_spectrum(&given), sorted_spectrum(&scaled));
        eprintln!("as given {given:?}; at normal scale {scaled:?}");
        assert_eq!(scaled, vec![-quantum, 3.0e-313]);
        assert_ne!(given, scaled, "the positive control: as given, the spectrum is not the diagonal");
    }

    /// A second-difference penalty `DᵀD` of rank `n − 2`, at `1e−300`, where its squared entries
    /// underflow: its null pair lies within the spectrum's rounding band and the rest above it,
    /// exactly as at unit scale.
    #[test]
    fn a_near_underflow_penalty_keeps_its_rank_and_null_space() {
        let n = 12;
        let difference = Mat::<f64>::from_fn(n - 2, n, |i, j| match j as isize - i as isize {
            0 | 2 => 1.0,
            1 => -2.0,
            _ => 0.0,
        });
        let unit = difference.transpose() * difference.as_ref();
        for scale in [1.0, 1.0e-300] {
            let penalty = Mat::from_fn(n, n, |i, j| unit[(i, j)] * scale);
            let (values, _) = self_adjoint_evd(penalty.as_ref(), Side::Lower).expect("decomposes");
            let spectrum = sorted_spectrum(&values);
            let band = crate::roundoff::symmetric_spectrum_rounding_band(&spectrum);
            let null = spectrum.iter().filter(|value| value.abs() <= band).count();
            let penalized = spectrum.iter().filter(|&&value| value > band).count();
            assert_eq!(
                (null, penalized),
                (2, n - 2),
                "scale {scale:e}: spectrum {spectrum:?} against band {band:e}"
            );
        }
    }

    /// The zero matrix has rank 0 and a finite factor; a matrix with one exactly
    /// zero column among independent ones keeps the rank of the others (#1090).
    #[test]
    fn pivoted_qr_rank_reads_exact_zeros_as_rank_deficiency() {
        let zero = Array2::<f64>::zeros((5, 3));
        let rrqr = rrqr_with_permutation(&zero).expect("the zero matrix factors");
        assert_eq!(rrqr.rank, 0, "the zero matrix has rank 0");
        let with_zero_column = array![
            [1.0, 0.0, 2.0],
            [0.0, 0.0, 1.0],
            [3.0, 0.0, 0.5],
            [1.0, 0.0, -1.0]
        ];
        let rrqr = rrqr_with_permutation(&with_zero_column).expect("a zero column factors");
        assert_eq!(rrqr.rank, 2, "an exactly zero column adds no rank");
    }

    /// A zero leading entry forces a row exchange, and the solve meets LU's backward-error
    /// bound: `(A + ΔA)x̂ = b` with `|ΔA| ≤ γ_{3n}|L||U|`, where partial pivoting keeps
    /// `|l| ≤ 1` and `|u| ≤ 2^{n−1} max|a|`, so `|L||U| ≤ n·2^{n−1}·max|a|` entrywise.
    #[test]
    fn partial_pivot_lu_solves_within_its_backward_error_and_refuses_a_singular_matrix() {
        let a = Mat::from_fn(3, 3, |i, j| [[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]][i][j]);
        let b = Mat::from_fn(3, 1, |i, _| [-1.0, -1.0, 6.0][i]);
        let lu = FaerLu::new(a.as_ref()).expect("a nonsingular matrix factors");
        let x = lu.solve(b.as_ref());
        let n = 3;
        let gamma = (3 * n) as f64 * f64::EPSILON / (1.0 - (3 * n) as f64 * f64::EPSILON);
        let x_sum: f64 = (0..n).map(|k| x[(k, 0)].abs()).sum();
        let bound = gamma * (n as f64) * 2f64.powi(n as i32 - 1) * 3.0 * x_sum;
        for i in 0..n {
            let residual: f64 = (0..n).map(|k| a[(i, k)] * x[(k, 0)]).sum::<f64>() - b[(i, 0)];
            assert!(residual.abs() <= bound, "row {i}: residual {residual:e} against {bound:e}");
        }
        for (k, want) in [1.0, -2.0, 3.0].into_iter().enumerate() {
            assert!((x[(k, 0)] - want).abs() <= 1.0e-12, "x[{k}] = {}", x[(k, 0)]);
        }

        let singular = Mat::from_fn(2, 2, |i, j| [[1.0, 2.0], [2.0, 4.0]][i][j]);
        assert_eq!(FaerLu::new(singular.as_ref()).err(), Some(1));
    }

    #[test]
    fn rrqr_nullspace_basis_is_orthonormal_and_annihilates_transpose() {
        let a = array![[1.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, 0.0],];
        let (z, rank) =
            rrqr_nullspace_basis(&a).expect("RRQR should succeed");
        assert_eq!(rank, 2);
        assert_eq!(z.nrows(), 4);
        assert_eq!(z.ncols(), 2);

        let gram = z.t().dot(&z);
        let ident = Array2::<f64>::eye(z.ncols());
        let gram_err = (&gram - &ident)
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(gram_err < 1e-10, "Z is not orthonormal: {gram_err:e}");

        let residual = a.t().dot(&z);
        let resid_max = residual.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(resid_max < 1e-10, "A^T Z residual too large: {resid_max:e}");
    }

    #[test]
    fn rrqr_with_permutation_attributes_redundant_column() {
        // 3 columns, column 2 is a duplicate of column 0 → rank 2, column 2
        // is the redundant one that the pivoted QR should demote past the
        // rank threshold. (Column 1 contributes a different direction.)
        let a = array![
            [1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        let result =
            rrqr_with_permutation(&a).expect("RRQR should succeed");
        assert_eq!(result.rank, 2);
        assert_eq!(result.column_permutation.len(), 3);
        let demoted = result.column_permutation[result.rank..].to_vec();
        assert!(
            demoted.contains(&2) || demoted.contains(&0),
            "demoted suffix should include one of the aliased columns (0 or 2), got {demoted:?}"
        );
        let mut sorted = result.column_permutation.clone();
        sorted.sort();
        assert_eq!(
            sorted,
            vec![0, 1, 2],
            "permutation must be a valid bijection on 0..n"
        );
    }

    /// A column-pivoted QR orders columns by decreasing pivot norm, so on this
    /// fixture (`‖a_0‖ = 1`, `‖a_1‖ = 2`) the permutation is emphatically *not*
    /// identity: Businger–Golub pivoting takes column 1 first, and with only
    /// two columns a bijection whose first entry is 1 is fully determined as
    /// `[1, 0]`. The previous version sorted the permutation before comparing
    /// it to `[0, 1]` — true of *any* two-element permutation — which destroyed
    /// exactly the ordering information the test was named for, and the name
    /// ("identity-like") asserted the opposite of what a pivoted QR does here.
    #[test]
    fn rrqr_with_permutation_pivots_the_larger_norm_column_first() {
        let a = array![[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]];
        let result =
            rrqr_with_permutation(&a).expect("RRQR should succeed");
        assert_eq!(result.rank, 2);
        let perm = result.column_permutation.clone();

        let mut sorted = perm.clone();
        sorted.sort();
        assert_eq!(
            sorted,
            vec![0, 1],
            "permutation must be a bijection on 0..n, got {perm:?}"
        );

        // Unsorted pivot order: the load-bearing assertion.
        assert_eq!(
            perm,
            vec![1, 0],
            "column-pivoted QR must take the larger-norm column (1, norm 2) \
             before the smaller (0, norm 1), got {perm:?}"
        );

        // The property that order encodes, stated independently of the literal
        // above: original column norms are non-increasing in pivot order.
        let norms: Vec<f64> = perm
            .iter()
            .map(|&j| a.column(j).iter().map(|value| value * value).sum::<f64>().sqrt())
            .collect();
        for window in norms.windows(2) {
            assert!(
                window[0] >= window[1],
                "pivoted column norms must be non-increasing, got {norms:?}"
            );
        }
    }

    #[test]
    fn rrqr_with_permutation_rejects_zero_rows() {
        let a = Array2::<f64>::zeros((0, 3));
        assert!(rrqr_with_permutation(&a).is_err());
    }

    #[test]
    fn rrqr_nullspace_basis_square_zero_matrix_is_finite_identity() {
        // Square zero matrix (the parametric-only penalty case): null(A^T) is
        // the whole space, so the basis must be a finite orthonormal 3x3 set.
        let a = Array2::<f64>::zeros((3, 3));
        let (z, rank) =
            rrqr_nullspace_basis(&a).expect("RRQR should succeed");
        assert_eq!(rank, 0);
        assert_eq!(z.dim(), (3, 3));
        assert!(
            z.iter().all(|v| v.is_finite()),
            "square zero matrix produced a non-finite null basis: {z:?}"
        );
        let gram = z.t().dot(&z);
        let ident = Array2::<f64>::eye(3);
        let gram_err = (&gram - &ident)
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(gram_err < 1e-10, "Z is not orthonormal: {gram_err:e}");
    }

    #[test]
    fn rrqr_nullspace_basis_detectszero_rank_matrix() {
        let a = Array2::<f64>::zeros((5, 2));
        let (z, rank) =
            rrqr_nullspace_basis(&a).expect("RRQR should succeed");
        assert_eq!(rank, 0);
        assert_eq!(z.dim(), (5, 5));
        let ident = Array2::<f64>::eye(5);
        let max_err = (&z.slice(s![.., ..5]).to_owned() - &ident)
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(max_err < 1e-10, "zero matrix should yield identity basis");
    }

    //
    // Eigendecomposition NoConvergence on pathological matrices
    //
    // These tests lock down the hardened contract for FaerEigh::eigh:
    // non-finite input must be rejected explicitly, while finite symmetric
    // matrices still produce finite spectra.
    //

    #[test]
    fn eigh_on_nan_matrix_rejects_non_finite_input() {
        let mat = array![
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, f64::NAN],
            [0.0, 0.0, f64::NAN, 4.0]
        ];
        let err = mat
            .eigh(Side::Lower)
            .expect_err("non-finite symmetric input must be rejected");
        assert!(matches!(
            err,
            FaerLinalgError::SelfAdjointEigenNonFiniteInput { .. }
        ));
    }

    #[test]
    fn eigh_succeeds_on_same_structure_without_nan() {
        // Control: the same matrix with finite values produces finite eigenvalues.
        let mat = array![[1.0, 0.5, 0.1], [0.5, 2.0, 0.3], [0.1, 0.3, 1.5]];
        let (evals, _) = mat
            .eigh(Side::Lower)
            .expect("eigh should succeed on a well-conditioned finite matrix");
        assert!(
            evals.iter().all(|&v| v.is_finite()),
            "all eigenvalues should be finite"
        );
    }

    /// gam#933 regression: the Gram-squared RRQR must NOT silently over-rank an
    /// EXACTLY collinear design. The invariant is: either the Gram path finds the
    /// correct rank (3) by itself — because the precision-floor logic demotes the
    /// spurious near-zero pivot before it reaches the kept set — OR, if it
    /// over-ranks (reports 4), the `verdict_margin` must collapse below the
    /// caller's fallback threshold so the full-precision tall path is used
    /// instead. Both outcomes prevent the original gam#933 bug (silent rank=4
    /// with high-confidence margin that the caller trusts without verification).
    #[test]
    fn gram_rrqr_flags_low_margin_on_exact_collinearity_so_caller_falls_back() {
        // Joint design [1, x | x, x²] with x ∈ [-1, 1]: columns 1 and 2 are an
        // EXACT duplicate (the #933 callback-owned alias), so the true rank is 3.
        let n = 48usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -1.0 + 2.0 * (i as f64) / (n as f64 - 1.0))
            .collect();
        let mut a = Array2::<f64>::zeros((n, 4));
        for i in 0..n {
            a[[i, 0]] = 1.0;
            a[[i, 1]] = x[i];
            a[[i, 2]] = x[i];
            a[[i, 3]] = x[i] * x[i];
        }
        // The tall (un-squared) RRQR is the full-precision reference: it must see
        // rank 3 and demote one of the duplicate x columns.
        let tall = rrqr_with_permutation(&a).expect("tall RRQR should succeed");
        assert_eq!(tall.rank, 3, "tall RRQR must demote the exact alias");

        // The Gram-squared RRQR must satisfy the gam#933 invariant:
        //   rank == 3 (correct result)  OR  verdict_margin < threshold (force fallback)
        //
        // The precision-floor margin term was designed to catch the case where
        // squaring the spectrum resurrects a spurious kept pivot near √ε·σ_max.
        // When the eigen-square-root approach correctly demotes that pivot
        // (yielding rank=3 without spurious kept columns), the margin is
        // legitimately high — trusting the Gram result is then safe and correct.
        // When it over-ranks (rank=4), the floor margin must be low so the
        // caller falls back to the tall RRQR and gets the right answer.
        let unit = Array1::<f64>::ones(n);
        let gram = fast_xt_diag_x_with_parallelism(&a, &unit, faer::get_global_parallelism());
        let gram_rrqr =
            rrqr_from_gram_with_permutation(&gram, n).expect("Gram RRQR should succeed");
        let ok =
            gram_rrqr.rank == 3 || gram_rrqr.verdict_margin < JOINT_GRAM_RRQR_TRUST_MARGIN_FOR_TEST;
        assert!(
            ok,
            "gam#933: Gram RRQR must either find correct rank=3 OR signal low margin \
             (< {:.0e}) to force the tall fallback; got rank={} margin={:.3e}",
            JOINT_GRAM_RRQR_TRUST_MARGIN_FOR_TEST, gram_rrqr.rank, gram_rrqr.verdict_margin,
        );
    }

    /// Companion to the regression above: a genuinely full-rank, moderately
    /// conditioned design must keep a LARGE Gram verdict margin so the fast Gram
    /// path is retained (the precision-floor term must not trip on real, small-
    /// but-nonzero singular values).
    #[test]
    fn gram_rrqr_keeps_high_margin_on_full_rank_design() {
        let n = 200usize;
        let p = 5usize;
        let mut a = Array2::<f64>::zeros((n, p));
        // Deterministic, well-separated columns (distinct low-order polynomials).
        for i in 0..n {
            let t = (i as f64) / (n as f64 - 1.0);
            a[[i, 0]] = 1.0;
            a[[i, 1]] = t;
            a[[i, 2]] = t * t;
            a[[i, 3]] = t * t * t;
            a[[i, 4]] = (t * 6.0).sin();
        }
        let unit = Array1::<f64>::ones(n);
        let gram = fast_xt_diag_x_with_parallelism(&a, &unit, faer::get_global_parallelism());
        let gram_rrqr =
            rrqr_from_gram_with_permutation(&gram, n).expect("Gram RRQR should succeed");
        assert_eq!(gram_rrqr.rank, p, "full-rank design must keep all columns");
        assert!(
            gram_rrqr.verdict_margin >= JOINT_GRAM_RRQR_TRUST_MARGIN_FOR_TEST,
            "full-rank design must keep a high margin (fast Gram path); got {:.3e}",
            gram_rrqr.verdict_margin,
        );
    }

    /// gam#4045: the rank is the number of trailing blocks of `R̂` above the
    /// pivoted-QR backward-error band, and nothing else. `diag(1, s)` has
    /// `T_1 = s`, so the cut sits at `s = band`: a decade above it is kept, a
    /// decade below it is dropped.
    #[test]
    fn rrqr_rank_cut_sits_at_the_householder_backward_error_band_4045() {
        let rows = 6usize;
        let band_of = |s: f64| {
            crate::roundoff::householder_qr_backward_band(rows, 2, (1.0 + s * s).sqrt())
        };
        let unit_band = band_of(0.0);
        assert_eq!(
            unit_band,
            {
                let gamma = crate::roundoff::accumulation_growth(2 * (15 * rows + 76) + 3);
                gamma / (1.0 - gamma)
            },
            "band must be γ_K/(1−γ_K)·‖R‖_F with K = min(m,n)·(15m+76) + 3"
        );
        for (s, expected_rank) in [(10.0 * unit_band, 2usize), (0.1 * unit_band, 1usize)] {
            let mut a = Array2::<f64>::zeros((rows, 2));
            a[[0, 0]] = 1.0;
            a[[1, 1]] = s;
            let result = rrqr_with_permutation(&a).expect("RRQR should succeed");
            assert_eq!(
                result.rank, expected_rank,
                "s = {s:e} against band {:e}",
                result.rank_tol
            );
            assert_eq!(result.rank_tol, band_of(s));
        }
    }

    /// gam#4045: the band is the QR's own backward error, so a matrix that is
    /// full rank to working precision keeps every column however badly it is
    /// conditioned. The 8×8 Hilbert matrix has `κ₂ ≈ 1.5·10¹⁰`; its smallest
    /// trailing block is far above `γ_K·‖H‖_F`.
    #[test]
    fn rrqr_keeps_an_ill_conditioned_full_rank_matrix_4045() {
        let n = 8usize;
        let hilbert = Array2::from_shape_fn((n, n), |(i, j)| 1.0 / ((i + j + 1) as f64));
        let result = rrqr_with_permutation(&hilbert).expect("RRQR should succeed");
        assert_eq!(result.rank, n);
        let (z, rank) = rrqr_nullspace_basis(&hilbert).expect("RRQR should succeed");
        assert_eq!(rank, n);
        assert_eq!(z.ncols(), 0);
    }

    /// gam#4045: the band has a finite derivation only while `γ_K < 1`. Past
    /// that there is no backward-error bound, and the band is infinite rather
    /// than a meaningless finite threshold.
    #[test]
    fn householder_band_is_infinite_without_a_backward_error_bound_4045() {
        assert_eq!(crate::roundoff::householder_reflector_roundings(10), 226);
        assert!(crate::roundoff::householder_qr_backward_band(1 << 40, 1 << 20, 1.0).is_infinite());
        assert_eq!(crate::roundoff::householder_qr_backward_band(10, 3, 0.0), 0.0);
    }

    /// A non-finite factor has no rank; it is refused, not counted.
    #[test]
    fn rrqr_refuses_a_non_finite_matrix_4045() {
        let mut a = Array2::<f64>::eye(3);
        a[[1, 2]] = f64::NAN;
        assert!(rrqr_with_permutation(&a).is_err());
        assert!(rrqr_nullspace_basis(&a).is_err());
    }

    // ── FaerSequentialScope (#2074) ───────────────────────────────────────────
    //
    // The guard pins faer's process-global parallelism to `Par::Seq` for its
    // lifetime and restores the prior policy when the outermost guard drops.
    // This is the primitive that closes the K=1 `sae_manifold_fit` deadlock: a
    // faer high-level solver reached from inside a topology-race Rayon worker
    // would otherwise fan a nested `spindle` barrier pool and park at 0% CPU.
    //
    // These tests mutate the process-global faer setting, so they save/restore a
    // known baseline AND hold `test_support::with_global_parallelism_serialized`
    // for the whole body. Saving and restoring alone is not enough: another
    // `#[test]` in this binary writes the same cell from another thread, so an
    // unlocked reader observes a state no test created (#2738 caught exactly
    // that — a live sequential scope beside a `Par::rayon` global).

    #[test]
    fn faer_sequential_scope_sets_seq_inside_and_restores_after() {
        crate::test_support::with_global_parallelism_serialized(|| {
            let baseline = faer::get_global_parallelism();
            // Establish a definitely-parallel baseline so the "restores" assertion is
            // meaningful (not vacuously Seq already).
            faer::set_global_parallelism(Par::rayon(4));
            assert_eq!(
                faer::get_global_parallelism(),
                Par::rayon(4),
                "baseline must be the parallel policy we just set",
            );

            {
                let faer_seq_guard = FaerSequentialScope::enter();
                assert_eq!(
                    faer::get_global_parallelism(),
                    Par::Seq,
                    "faer must be pinned to Par::Seq inside the scope",
                );

                // Nested guard: still Seq, and the inner drop must NOT restore early.
                {
                    let faer_seq_inner_guard = FaerSequentialScope::enter();
                    assert_eq!(
                        faer::get_global_parallelism(),
                        Par::Seq,
                        "nested scope stays Par::Seq",
                    );
                    drop(faer_seq_inner_guard);
                }
                assert_eq!(
                    faer::get_global_parallelism(),
                    Par::Seq,
                    "inner drop must not restore while outer scope is still live",
                );
                drop(faer_seq_guard);
            }

            assert_eq!(
                faer::get_global_parallelism(),
                Par::rayon(4),
                "outermost drop must restore the pre-scope parallelism policy",
            );

            // The convenience wrapper behaves identically and returns the body value.
            let observed = with_faer_sequential(|| faer::get_global_parallelism());
            assert_eq!(
                observed,
                Par::Seq,
                "with_faer_sequential runs body under Seq"
            );
            assert_eq!(
                faer::get_global_parallelism(),
                Par::rayon(4),
                "with_faer_sequential restores after the body returns",
            );

            // Restore the binary-wide baseline.
            faer::set_global_parallelism(baseline);
        });
    }
}

/// #2738 — the thread configuration must be readable and self-consistent, not
/// merely printed. These tests never read a log line: no logger is installed
/// under `cargo test`, so a probe that only logs is byte-identical to one that
/// never ran.
#[cfg(test)]
mod evd_degree_2627_tests {
    use super::*;

    fn words(values: &Diag<f64>, vectors: &Mat<f64>) -> Vec<u64> {
        let mut out: Vec<u64> = values.as_ref().column_vector().iter().map(|v| v.to_bits()).collect();
        for j in 0..vectors.ncols() {
            for i in 0..vectors.nrows() {
                out.push(vectors[(i, j)].to_bits());
            }
        }
        out
    }

    fn sequential_words(a: MatRef<'_, f64>) -> Vec<u64> {
        let n = a.nrows();
        let mut s = Diag::<f64>::zeros(n);
        let mut u = Mat::<f64>::zeros(n, n);
        let mut mem = MemBuffer::new(faer::linalg::evd::self_adjoint_evd_scratch::<f64>(
            n,
            faer::linalg::evd::ComputeEigenvectors::Yes,
            Par::Seq,
            Default::default(),
        ));
        faer::linalg::evd::self_adjoint_evd(
            a,
            s.as_mut(),
            Some(u.as_mut()),
            Par::Seq,
            MemStack::new(&mut mem),
            Default::default(),
        )
        .expect("sequential EVD");
        words(&s, &u)
    }

    /// Every self-adjoint EVD carries the same words on pools of width 1, 4 and
    /// 24, because its degree is [`evd_parallelism`] rather than the pool's.
    /// The positive control shows that at this dimension a different degree
    /// gives different words, so the pin cannot pass below faer's parallel
    /// threshold.
    #[test]
    fn self_adjoint_evd_words_do_not_depend_on_the_pool_width_2627() {
        let n = 1500usize;
        let mut state = 0x2627_E7D0_u64;
        let mut a = Mat::<f64>::zeros(n, n);
        for j in 0..n {
            for i in j..n {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let value = (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
                a[(i, j)] = value;
                a[(j, i)] = value;
            }
        }
        let at_width = |width: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(width).build().expect("pool");
            pool.install(|| {
                let (values, vectors) = self_adjoint_evd(a.as_ref(), Side::Lower).expect("EVD");
                words(&values, &vectors)
            })
        };
        let single = at_width(1);
        assert_eq!(single, at_width(4));
        assert_eq!(single, at_width(24));
        assert_ne!(
            single,
            sequential_words(a.as_ref()),
            "at n={n} the degree must change the words, or this pin is vacuous"
        );
    }

    /// The deployment degree reaches faer as the chunk count of its tridiagonal
    /// reduction. At n = 1500, above faer's parallel grain, a neighbouring degree
    /// partitions the trailing matvec differently and gives different words (degree
    /// 22 against 24 in job 1180582). If a faer change stopped reading the degree,
    /// or capped its split count below it, these words would agree, and the words
    /// pin above could keep passing with the deployment degree inert.
    #[test]
    fn evd_deployment_degree_reaches_faer_as_its_chunk_count_2627() {
        let n = 1500usize;
        assert!(
            matches!(evd_parallelism(n), Par::Rayon(degree) if degree.get() == EVD_DEPLOYMENT_DEGREE),
            "the self-adjoint EVD must hand faer the deployment degree"
        );
        let mut state = 0x2627_E7D0_u64;
        let mut a = Mat::<f64>::zeros(n, n);
        for j in 0..n {
            for i in j..n {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let value = (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
                a[(i, j)] = value;
                a[(j, i)] = value;
            }
        }
        let words_at = |par: Par| {
            let mut s = Diag::<f64>::zeros(n);
            let mut u = Mat::<f64>::zeros(n, n);
            let mut mem = MemBuffer::new(faer::linalg::evd::self_adjoint_evd_scratch::<f64>(
                n,
                faer::linalg::evd::ComputeEigenvectors::Yes,
                par,
                Default::default(),
            ));
            faer::linalg::evd::self_adjoint_evd(
                a.as_ref(),
                s.as_mut(),
                Some(u.as_mut()),
                par,
                MemStack::new(&mut mem),
                Default::default(),
            )
            .expect("EVD at a fixed degree");
            words(&s, &u)
        };
        assert_ne!(
            words_at(Par::rayon(EVD_DEPLOYMENT_DEGREE)),
            words_at(Par::rayon(EVD_DEPLOYMENT_DEGREE - 2)),
            "at n={n} a neighbouring degree must change the words: the degree is faer's chunk count"
        );
    }
}

#[cfg(test)]
mod parallelism_snapshot_2738_tests {
    use super::*;

    #[test]
    fn captured_snapshot_is_self_consistent() {
        // Under the shared lock: another `#[test]` in this binary writes faer's
        // process-global cell, so an unlocked capture can observe a state no
        // test created — a live sequential scope beside a `Par::rayon` global.
        // That state is a genuine inconsistency (the checker was right to flag
        // it), it is simply not one this process is in when nobody is racing.
        let snapshot =
            crate::test_support::with_global_parallelism_serialized(ParallelismSnapshot::capture);
        assert!(
            snapshot.inconsistency().is_none(),
            "the live thread configuration disagrees with itself: {} ({snapshot})",
            snapshot.inconsistency().unwrap_or_default(),
        );
    }

    /// Positive control for the test above: the checker must be CAPABLE of
    /// returning `Some`. A consistency check that can only answer `None` is
    /// byte-identical to one that was never called. The consistent
    /// configurations at the end are the matching negative control, so the
    /// checker is not a constant `Some` either.
    #[test]
    fn inconsistent_configurations_are_reported() {
        // A live sequential scope alongside a parallel faer policy: the two
        // sources contradict each other, which is exactly the state that would
        // make a perf reading un-interpretable.
        let contradictory = ParallelismSnapshot::from_parts(Par::rayon(4), 4, 1, Some(4));
        assert!(
            contradictory.inconsistency().is_some(),
            "a live FaerSequentialScope with non-sequential faer must be flagged: \
             {contradictory}",
        );

        // A Rayon pool cannot be zero threads wide; nor can a process have zero
        // cores available to it. Both would silently denominate a throughput
        // number by zero.
        assert!(
            ParallelismSnapshot::from_parts(Par::Seq, 0, 0, Some(1))
                .inconsistency()
                .is_some(),
            "a zero-wide rayon pool must be flagged",
        );
        assert!(
            ParallelismSnapshot::from_parts(Par::Seq, 1, 0, Some(0))
                .inconsistency()
                .is_some(),
            "zero cores available to the process must be flagged",
        );

        // And the honest configurations must pass, or the checker is just a
        // constant `Some`.
        assert!(
            ParallelismSnapshot::from_parts(Par::rayon(4), 4, 0, Some(8))
                .inconsistency()
                .is_none(),
            "a wide pool with no sequential scope is consistent",
        );
        assert!(
            ParallelismSnapshot::from_parts(Par::Seq, 4, 2, None)
                .inconsistency()
                .is_none(),
            "a pinned scope on a wide pool is consistent, and an unavailable core \
             count is not itself an inconsistency",
        );
    }

    /// The half-serial run this issue is about must be DISTINGUISHABLE from the
    /// fully parallel one. Same rayon pool, opposite numerics parallelism.
    #[test]
    fn a_sequential_pin_changes_the_snapshot() {
        let pinned = crate::test_support::with_global_parallelism_serialized(|| {
            with_faer_sequential(ParallelismSnapshot::capture)
        });
        assert!(
            pinned.faer_global_sequential,
            "inside a FaerSequentialScope the snapshot must report faer sequential: \
             {pinned}",
        );
        assert_eq!(
            pinned.faer_global_degree, 1,
            "a sequential pin is one thread of numerics: {pinned}",
        );
        assert!(
            pinned.faer_sequential_scope_depth >= 1,
            "the scope that did the pinning must be visible in the depth: {pinned}",
        );
        assert!(
            pinned.inconsistency().is_none(),
            "a pinned snapshot must still be self-consistent: {pinned}",
        );
        // The pool width is untouched by the pin: this is the pair of numbers
        // whose disagreement the old single log line could not express.
        assert_eq!(
            pinned.rayon_current_num_threads,
            rayon::current_num_threads(),
            "the pin must not be mistaken for a narrower rayon pool",
        );
    }

    /// The rendered line and the struct cannot drift apart, because the line IS
    /// the struct. Asserting the values appear keeps a future edit from dropping
    /// a field from the log while leaving it in the data.
    #[test]
    fn rendering_carries_every_field() {
        let snapshot = ParallelismSnapshot::from_parts(Par::rayon(3), 5, 2, Some(7));
        let rendered = snapshot.to_string();
        for field in [
            "rayon_current_num_threads=5",
            "faer_global_sequential=false",
            "faer_global_degree=3",
            "faer_sequential_scope_depth=2",
            "process_available_parallelism=7",
        ] {
            assert!(
                rendered.contains(field),
                "the rendered snapshot dropped `{field}`: {rendered}",
            );
        }

        let unavailable = ParallelismSnapshot::from_parts(Par::Seq, 1, 0, None);
        assert!(
            unavailable.to_string().contains("unavailable"),
            "a missing core count must say so rather than render as a number: \
             {unavailable}",
        );
    }

}

#[cfg(test)]
mod eigh_ordering_contract_tests {
    use super::*;
    use ndarray::Array2;

    /// `FaerEigh::eigh` returns eigenvalues in ASCENDING order, and at least one
    /// consumer's correctness depends on it while nothing pinned it.
    ///
    /// `gam-sae`'s `canonicalize_exact_a_rank_clusters`
    /// (`crates/gam-sae/src/manifold/exact_stationarity_krylov.rs`) finds each
    /// numerically repeated cluster with
    ///
    /// ```text
    /// while end < values.len() && values[end] - values[start] <= envelope { end += 1; }
    /// ```
    ///
    /// — a scan for a RUN of equal values, which only enumerates a cluster when
    /// equal eigenvalues are ADJACENT. Adjacency is a consequence of sorting and
    /// of nothing else. If the underlying driver ever returned an unsorted
    /// spectrum, that loop would not error: it would silently see clusters of
    /// width 1 where a cluster exists, skip the within-cluster re-diagonalisation
    /// entirely, and return a basis that is not stable under the perturbation the
    /// function is named for. A silent wrong answer, from a dependency upgrade,
    /// with no test between it and the fit.
    ///
    /// Measured 2026-09-05 while attributing 1,383,210 `eigh` calls in one hung
    /// SAE test: the exact-A spectral block is one of the two callers the native
    /// stacks caught in the act, reached from `terminal_exact_newton_polish` ->
    /// `materialize_exact_stationarity_geometry` -> `exact_hessian_spectral_block`.
    /// The other is `gam_solve::arrow_schur::factorization::row_sub_floor_null_directions`.
    #[test]
    fn eigh_returns_eigenvalues_in_ascending_order() {
        fn hashed_unit(seed: u64) -> f64 {
            let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }

        // Dimensions bracketing the ones the SAE fit actually asks for (1, 2, 3,
        // 5, 6, 9, 36) plus a size where a driver could plausibly switch
        // algorithm, and scales spanning 18 decades so the check is not made on
        // one magnitude.
        for &n in &[1_usize, 2, 3, 5, 6, 9, 17, 36] {
            for seed in 0..8_u64 {
                for &scale in &[1.0_f64, 1.0e-9, 1.0e9] {
                    let mut m = Array2::<f64>::zeros((n, n));
                    let mut k = seed.wrapping_mul(1_000_003).wrapping_add(n as u64);
                    for i in 0..n {
                        for j in 0..=i {
                            k = k.wrapping_add(0x1234_5678);
                            let value = hashed_unit(k) * scale;
                            m[[i, j]] = value;
                            m[[j, i]] = value;
                        }
                    }
                    let (values, _) = m.eigh(Side::Lower).expect("eigendecomposition");
                    assert_eq!(values.len(), n, "n={n}: one eigenvalue per dimension");
                    for w in 1..n {
                        assert!(
                            values[w - 1] <= values[w],
                            "n={n} seed={seed} scale={scale:e}: eigenvalues are NOT ascending at \
                             index {w} ({:e} then {:e}). `canonicalize_exact_a_rank_clusters` scans for RUNS of \
                             equal eigenvalues and would silently stop finding degenerate clusters.",
                            values[w - 1],
                            values[w]
                        );
                    }
                }
            }
        }
    }

    /// The ordering claim above is only load-bearing because equal eigenvalues
    /// land ADJACENT. Assert that directly on a planted degeneracy rather than
    /// inferring it from sortedness, so the property the consumer actually uses
    /// is the property under test.
    #[test]
    fn equal_eigenvalues_are_returned_adjacent() {
        // diag(2, 7, 2, 7, 2) in a rotated basis: three eigenvalues at 2 and two
        // at 7, planted so the degeneracy is exact rather than incidental.
        let d = ndarray::arr1(&[2.0_f64, 7.0, 2.0, 7.0, 2.0]);
        let n = d.len();
        // A Householder reflector Q = I - 2vv^T/(v^Tv) is orthogonal and exact
        // enough here that Q diag(d) Q^T keeps the spectrum to round-off.
        let v = ndarray::arr1(&[1.0_f64, -2.0, 3.0, -4.0, 5.0]);
        let vtv: f64 = v.iter().map(|x| x * x).sum();
        let mut q = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            q[[i, i]] = 1.0;
        }
        for i in 0..n {
            for j in 0..n {
                q[[i, j]] -= 2.0 * v[i] * v[j] / vtv;
            }
        }
        let mut a = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for k in 0..n {
                    acc += q[[i, k]] * d[k] * q[[j, k]];
                }
                a[[i, j]] = acc;
            }
        }
        let (values, _) = a.eigh(Side::Lower).expect("eigendecomposition");
        // Three near-2 then two near-7, contiguously. A tolerance is needed
        // because the similarity transform is floating point; the ADJACENCY is
        // what is under test, not the digits.
        let low = values.iter().filter(|v| (**v - 2.0).abs() < 1.0e-9).count();
        let high = values.iter().filter(|v| (**v - 7.0).abs() < 1.0e-9).count();
        assert_eq!(low, 3, "planted multiplicity 3 at lambda=2, got {values:?}");
        assert_eq!(high, 2, "planted multiplicity 2 at lambda=7, got {values:?}");
        for w in 0..3 {
            assert!(
                (values[w] - 2.0).abs() < 1.0e-9,
                "the three lambda=2 eigenvalues must occupy indices 0..3 contiguously, \
                 or `canonicalize_exact_a_rank_clusters`'s run scan splits the cluster: {values:?}"
            );
        }
        for w in 3..5 {
            assert!(
                (values[w] - 7.0).abs() < 1.0e-9,
                "the two lambda=7 eigenvalues must occupy indices 3..5 contiguously: {values:?}"
            );
        }
    }
}

#[cfg(test)]
mod general_eigenvalues_2627_tests {
    use super::*;
    use crate::roundoff::accumulation_growth;
    use crate::utils::frobenius_norm;

    fn hashed_matrix(n: usize, seed: u64) -> Array2<f64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x2627_6E1A);
        Array2::from_shape_fn((n, n), |_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
    }

    /// A normal matrix with a planted spectrum (two rotation–scaling blocks and
    /// one real eigenvalue) turned by a Householder reflector `Q`. By Bauer–Fike
    /// on the exact normal `QBQᵀ`, every computed eigenvalue is within
    /// `‖E‖₂ + ‖F‖₂` of a planted one. `E` is the reduction's backward error, at
    /// most `η_A·‖A‖_F`. `F` is the rounding of forming `QBQᵀ`, two products of
    /// `n`-term inner products, at most `γ_{2n+2}·‖A‖_F`.
    #[test]
    fn real_general_spectrum_recovers_a_planted_rotation_spectrum_2627() {
        let n = 5;
        let (r1, t1, r2, t2, real) = (2.0_f64, 0.7_f64, 0.5_f64, 2.1_f64, -1.25_f64);
        let mut b = Array2::<f64>::zeros((n, n));
        for (offset, r, t) in [(0_usize, r1, t1), (3_usize, r2, t2)] {
            b[[offset, offset]] = r * t.cos();
            b[[offset, offset + 1]] = -r * t.sin();
            b[[offset + 1, offset]] = r * t.sin();
            b[[offset + 1, offset + 1]] = r * t.cos();
        }
        b[[2, 2]] = real;
        let v = ndarray::arr1(&[1.0_f64, -2.0, 3.0, -4.0, 5.0]);
        let vtv = v.dot(&v);
        let mut q = Array2::<f64>::eye(n);
        for i in 0..n {
            for j in 0..n {
                q[[i, j]] -= 2.0 * v[i] * v[j] / vtv;
            }
        }
        let a = q.dot(&b).dot(&q.t());
        let CertifiedGeneralSpectrum { re, im, .. } = real_general_spectrum(&a).expect("certified spectrum");
        let band = (general_eigen_reduction_band(n) + accumulation_growth(2 * n + 2)) * frobenius_norm(&a);
        let mut planted = vec![(r1 * t1.cos(), r1 * t1.sin()), (real, 0.0), (r2 * t2.cos(), r2 * t2.sin())];
        let mut i = 0;
        while i < n {
            let found = (re[i], im[i]);
            let position = planted
                .iter()
                .position(|&(pr, pi)| (pr - found.0).hypot(pi - found.1) <= band)
                .unwrap_or_else(|| panic!("eigenvalue {found:?} is within {band:.3e} of no planted one: {planted:?}"));
            planted.remove(position);
            i += if im[i] == 0.0 { 1 } else { 2 };
        }
        assert!(planted.is_empty(), "planted eigenvalues left unrecovered: {planted:?}");
    }

    /// The ordering contract on hashed matrices. A conjugate pair is adjacent,
    /// with equal real parts, negated imaginary parts and the positive member
    /// first. A real eigenvalue has `im == 0.0` exactly. At least one pair must
    /// appear across the sweep, or the contract was never exercised.
    #[test]
    fn real_general_spectrum_orders_conjugate_pairs_positive_first_2627() {
        let mut pairs = 0_usize;
        for &n in &[1_usize, 2, 3, 5, 17, 40] {
            for seed in 0..4_u64 {
                let a = hashed_matrix(n, seed);
                let CertifiedGeneralSpectrum { re, im, .. } = real_general_spectrum(&a).expect("certified spectrum");
                assert_eq!((re.len(), im.len()), (n, n));
                let mut i = 0;
                while i < n {
                    if im[i] == 0.0 {
                        i += 1;
                        continue;
                    }
                    assert!(im[i] > 0.0, "n={n} seed={seed}: the pair at {i} starts with im {}", im[i]);
                    assert!(i + 1 < n, "n={n} seed={seed}: a pair member at the last index");
                    assert_eq!(re[i + 1], re[i], "n={n} seed={seed}: the pair at {i} has unequal real parts");
                    assert_eq!(im[i + 1], -im[i], "n={n} seed={seed}: the pair at {i} is not conjugate");
                    pairs += 1;
                    i += 2;
                }
            }
        }
        assert!(pairs > 0, "no conjugate pair appeared, so the ordering contract was never exercised");
    }

    /// Non-finite input is refused before faer sees it, never as faer's
    /// `NoConvergence`, which would misname the cause.
    #[test]
    fn real_general_spectrum_refuses_non_finite_input_before_faer_2627() {
        for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut a = hashed_matrix(4, 7);
            a[[2, 1]] = poison;
            match real_general_spectrum(&a) {
                Err(FaerLinalgError::FactorizationFailed { context }) => {
                    assert!(context.contains("non-finite"), "refused for another reason: {context}")
                }
                other => panic!("{poison} input must be refused before faer: {other:?}"),
            }
        }
    }

    /// Each certificate arm refuses output it cannot vouch for, for its own
    /// reason. faer's converged output on a hashed matrix passes every arm; that
    /// is the negative control. Then:
    /// - arm (i): the leading eigenvalue (both members if it is a pair, so the pair
    ///   stays conjugate) moved by `10⁶·η·(‖A‖_F + |λ|)` fails the backward-error
    ///   arm. An unconverged slot must meet that refusal;
    /// - arm (i): a pair broken off conjugacy fails it;
    /// - arm (ii): `Σ re` moved by `‖A‖_F` fails the trace arm;
    /// - arm (ii): two real parts moved by `±s` with `s = 4‖A‖_F` keep the trace
    ///   and fail Schur's inequality. `(λ_k + s)² + (λ_j − s)² − λ_k² − λ_j²` is at
    ///   least `2s(s − |λ_k − λ_j|)`, which is at least `2s(s − 2‖A‖_F) = 16‖A‖_F²`.
    #[test]
    fn general_eigen_certificate_arms_refuse_corrupted_spectra_2627() {
        let n = 12;
        let a = hashed_matrix(n, 3);
        let view = FaerArrayView::new(&a);
        let (re, im, vectors) = general_evd(view.as_ref()).expect("faer eigendecomposition");
        let reduction = general_eigen_reduction_band(n);
        let eta = general_eigen_pair_band(n, reduction);
        let within_band = |re: &Array1<f64>, im: &Array1<f64>| {
            general_eigenpair_backward_errors(view.as_ref(), re, im, vectors.as_ref())
                .is_ok_and(|errors| errors.iter().all(|error| *error <= eta))
        };
        assert!(within_band(&re, &im));
        assert!(general_spectrum_trace_consistent(view.as_ref(), &re, reduction));
        assert!(general_spectrum_within_schur_bound(view.as_ref(), &re, &im, reduction));
        let scale = frobenius_norm(&a);

        let shift = 1.0e6 * eta * (scale + re[0].hypot(im[0]));
        let mut moved = re.clone();
        moved[0] += shift;
        if im[0] != 0.0 {
            moved[1] += shift;
        }
        assert!(
            !within_band(&moved, &im),
            "an eigenvalue moved by {shift:.3e} must fail the backward-error arm"
        );
        // The fallback must not rescue it: the exact backward error sigma_min(A - lambda I) of the moved
        // eigenvalue is outside its own band too.
        let (measured, singular_band) =
            general_eigenvalue_singular_backward_error(view.as_ref(), moved[0], im[0], reduction).expect("SVD");
        assert!(
            measured > singular_band,
            "a moved eigenvalue must fail sigma_min too: measured {measured:.3e} against band {singular_band:.3e}"
        );

        let mut first_pair = None;
        let mut i = 0;
        while i < n {
            if im[i] == 0.0 {
                i += 1;
            } else {
                first_pair = Some(i);
                break;
            }
        }
        let k = first_pair.expect("the hashed 12×12 matrix has a conjugate pair");
        let mut broken = im.clone();
        broken[k + 1] *= 0.5;
        assert!(
            !within_band(&re, &broken),
            "a pair broken off conjugacy must fail the backward-error arm"
        );

        let mut off_trace = re.clone();
        off_trace[0] += scale;
        assert!(
            !general_spectrum_trace_consistent(view.as_ref(), &off_trace, reduction),
            "a spectrum whose sum is off the trace by ‖A‖_F must fail the trace arm"
        );

        let s = 4.0 * scale;
        let mut inflated = re.clone();
        inflated[0] += s;
        inflated[1] -= s;
        assert!(
            general_spectrum_trace_consistent(view.as_ref(), &inflated, reduction),
            "the inflation keeps the trace, so only Schur's inequality may refuse it"
        );
        assert!(
            !general_spectrum_within_schur_bound(view.as_ref(), &inflated, &im, reduction),
            "real parts moved by ±{s:.3e} must fail Schur's inequality"
        );
    }

    /// The measured backward errors a consumer reads beside the spectrum. Each is
    /// finite and within its slot's band, and a conjugate pair's two slots carry one
    /// measurement, one band and one source. These well-separated hashed spectra are
    /// certified by faer's eigenvector residuals alone, with no SVD.
    #[test]
    fn real_general_spectrum_reports_measured_backward_errors_within_its_band_2627() {
        for &n in &[1_usize, 2, 5, 17, 40] {
            let a = hashed_matrix(n, 11);
            let spectrum = real_general_spectrum(&a).expect("certified spectrum");
            assert_eq!((spectrum.backward_errors.len(), spectrum.bands.len(), spectrum.sources.len()), (n, n, n));
            for k in 0..n {
                let (error, band) = (spectrum.backward_errors[k], spectrum.bands[k]);
                assert!(band.is_finite() && band > 0.0, "n={n}: slot {k} band {band}");
                assert!(error.is_finite() && error <= band, "n={n}: slot {k} backward error {error:e} against band {band:e}");
                assert_eq!(spectrum.sources[k], EigenvalueBackwardErrorSource::VectorResidual, "n={n}: slot {k}");
            }
            let mut i = 0;
            while i < n {
                if spectrum.im[i] == 0.0 {
                    i += 1;
                    continue;
                }
                assert_eq!(
                    (spectrum.backward_errors[i], spectrum.bands[i], spectrum.sources[i]),
                    (spectrum.backward_errors[i + 1], spectrum.bands[i + 1], spectrum.sources[i + 1]),
                    "n={n}: the pair at {i} carries two different measurements"
                );
                i += 2;
            }
        }
    }

    /// mpd-schur's exact-dyadic n = 8 fixture: T = G·B·G⁻¹ with G = I + N (ones on
    /// the first superdiagonal, minus ones on the second) and
    /// B = diag(R(0.5, 0.75), R(0.5, 0.75), 2, −1, R(−0.625, 0.25)),
    /// R(a, b) = [[a, −b], [b, a]]. T·G = G·B holds bitwise.
    fn semisimple_fixture() -> (Array2<f64>, Array2<f64>) {
        let n = 8;
        let mut g = Array2::<f64>::eye(n);
        for i in 0..n {
            if i + 1 < n {
                g[[i, i + 1]] = 1.0;
            }
            if i + 2 < n {
                g[[i, i + 2]] = -1.0;
            }
        }
        let mut g_inverse = Array2::<f64>::zeros((n, n));
        for j in 0..n {
            for i in (0..n).rev() {
                let mut s = if i == j { 1.0 } else { 0.0 };
                for k in i + 1..n {
                    s -= g[[i, k]] * g_inverse[[k, j]];
                }
                g_inverse[[i, j]] = s;
            }
        }
        let mut b = Array2::<f64>::zeros((n, n));
        for (o, re, im) in [(0_usize, 0.5_f64, 0.75_f64), (2, 0.5, 0.75), (6, -0.625, 0.25)] {
            b[[o, o]] = re;
            b[[o, o + 1]] = -im;
            b[[o + 1, o]] = im;
            b[[o + 1, o + 1]] = re;
        }
        b[[4, 4]] = 2.0;
        b[[5, 5]] = -1.0;
        assert_eq!(g.dot(&g_inverse), Array2::<f64>::eye(n), "G⁻¹ must be exact");
        let t = g.dot(&b).dot(&g_inverse);
        assert_eq!(t.dot(&g), g.dot(&b), "T·G = G·B must hold bitwise");
        (t, g)
    }

    /// A semisimple repeated pair certifies (#2627/#2951). faer's eigenvector for the
    /// repeat is wrong by an O(1) factor, so its residual refuses; that is the control
    /// showing the fixture exercises the fallback. The exact backward error
    /// `σ_min(T − λI)` certifies the exact eigenvalue instead. Every returned eigenvalue
    /// is within `κ₂(G)·‖E‖₂` of a planted one (Bauer–Fike for the diagonalizable
    /// `T = (G·W)·D·(G·W)⁻¹`, with `W` the unitary 2×2 block rotations). `‖E‖₂` is the
    /// slot's band times `‖T‖_F + |λ|`.
    #[test]
    fn real_general_spectrum_certifies_a_semisimple_repeated_pair_2627() {
        let (t, g) = semisimple_fixture();
        let n = t.nrows();
        let view = FaerArrayView::new(&t);
        let (re, im, vectors) = general_evd(view.as_ref()).expect("faer eigendecomposition");
        let vector_band = general_eigen_pair_band(n, general_eigen_reduction_band(n));
        let vector_errors = general_eigenpair_backward_errors(view.as_ref(), &re, &im, vectors.as_ref()).expect("pairing");
        assert!(
            vector_errors.iter().any(|error| *error > vector_band),
            "the fixture must defeat faer's eigenvector residual, or this pin does not reach sigma_min: {vector_errors:?}"
        );

        let spectrum = real_general_spectrum(&t).expect("a semisimple repeated pair certifies");
        let singular: Vec<usize> =
            (0..n).filter(|&k| spectrum.sources[k] == EigenvalueBackwardErrorSource::SingularValue).collect();
        assert!(!singular.is_empty(), "no slot was certified by sigma_min: {:?}", spectrum.sources);
        for k in 0..n {
            assert!(
                spectrum.backward_errors[k] <= spectrum.bands[k],
                "slot {k}: {:e} against band {:e} ({:?})",
                spectrum.backward_errors[k],
                spectrum.bands[k],
                spectrum.sources[k]
            );
        }

        let (_, g_singular, _) = g.svd(false, false).expect("G's singular values");
        let condition = g_singular.iter().fold(0.0_f64, |m, s| m.max(*s)) / g_singular.iter().fold(f64::INFINITY, |m, s| m.min(*s));
        let scale = frobenius_norm(&t);
        let mut planted = vec![(0.5, 0.75), (0.5, 0.75), (2.0, 0.0), (-1.0, 0.0), (-0.625, 0.25)];
        let mut i = 0;
        while i < n {
            let found = (spectrum.re[i], spectrum.im[i]);
            let bar = condition * spectrum.bands[i] * (scale + found.0.hypot(found.1));
            let position = planted
                .iter()
                .position(|&(pr, pi)| (pr - found.0).hypot(pi - found.1) <= bar)
                .unwrap_or_else(|| panic!("eigenvalue {found:?} is within {bar:.3e} of no planted one: {planted:?}"));
            planted.remove(position);
            i += if spectrum.im[i] == 0.0 { 1 } else { 2 };
        }
        assert!(planted.is_empty(), "planted eigenvalues left unrecovered: {planted:?}");
    }

    /// Jordan blocks certify. A 4×4 Jordan block, and the same block with 1e-12 added
    /// at (3, 0), have computed eigenvalues that are exact eigenvalues of a matrix
    /// within the band, so no backward-error certificate refuses them, whatever their
    /// forward error. The perturbed block's eigenvalues split by about 1e-3
    /// (probe job 1209094). A consumer that needs forward accuracy needs a condition
    /// estimate, not this certificate.
    #[test]
    fn real_general_spectrum_certifies_backward_exact_jordan_blocks_2627() {
        let mut jordan = Array2::<f64>::zeros((4, 4));
        for i in 0..4 {
            jordan[[i, i]] = 1.0;
            if i + 1 < 4 {
                jordan[[i, i + 1]] = 1.0;
            }
        }
        let mut perturbed = jordan.clone();
        perturbed[[3, 0]] = 1.0e-12;
        for (label, a) in [("jordan", &jordan), ("perturbed jordan", &perturbed)] {
            let spectrum = real_general_spectrum(a).unwrap_or_else(|error| panic!("{label}: {error}"));
            for k in 0..4 {
                assert!(spectrum.backward_errors[k] <= spectrum.bands[k], "{label}: slot {k}");
            }
        }
        let refusal = FaerLinalgError::GeneralEigenCertificateRefused {
            arm: "eigenvalue backward error sigma_min(A - lambda I)",
            slot: 2,
            measured: 4.5e-2,
            band: 4.7e-12,
        };
        let text = refusal.to_string();
        assert!(text.contains("sigma_min") && text.contains("slot 2"), "the refusal names its arm and slot: {text}");
    }
}

#[cfg(test)]
mod lblt_inertia_2901_tests {
    use super::*;

    /// #2901: the inertia counts a 2×2 pivot block by its eigenvalues. `[[0, 1], [1, 0]]`
    /// admits no 1×1 pivot and has eigenvalues ±1, and `diag(3, −2, 0)` has one
    /// eigenvalue of each sign.
    #[test]
    fn the_bunch_kaufman_inertia_counts_each_pivot_block_by_its_eigenvalues_2901() {
        let swap = Mat::<f64>::from_fn(2, 2, |i, j| if i == j { 0.0 } else { 1.0 });
        let inertia = FaerLblt::new(swap.as_ref(), Side::Lower).inertia();
        assert_eq!((inertia.negative, inertia.zero, inertia.positive), (1, 0, 1), "{inertia:?}");
        assert!((inertia.smallest_pivot + 1.0).abs() <= 4.0 * f64::EPSILON, "{inertia:?}");

        let diagonal = [3.0, -2.0, 0.0];
        let mixed = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { diagonal[i] } else { 0.0 });
        let inertia = FaerLblt::new(mixed.as_ref(), Side::Lower).inertia();
        assert_eq!((inertia.negative, inertia.zero, inertia.positive), (1, 1, 1), "{inertia:?}");
        assert_eq!(inertia.smallest_pivot, -2.0, "{inertia:?}");
    }
}

#[cfg(test)]
mod householder_scaling_tests {
    use super::*;

    /// A stacked penalized-IRLS root `[√w X; √λ D]` at a rare-event Bernoulli
    /// fit: `√w = √(μ(1 − μ))` with `μ` about 0.01, so every design row is of
    /// order 0.1 and every entry sits where faer's small-scaled norm
    /// accumulator is subnormal. Deterministic golden-ratio covariates.
    fn rare_event_root(rows: usize, cols: usize) -> Mat<f64> {
        let inv_phi = 2.0 / (1.0 + 5.0_f64.sqrt());
        let mut root = Mat::<f64>::zeros(rows + cols - 2, cols);
        for i in 0..rows {
            let x = (0.5 + i as f64 * inv_phi).fract();
            let eta = -4.6 + 1.5 * (2.0 * std::f64::consts::PI * x).sin();
            let mu = 1.0 / (1.0 + (-eta).exp());
            let sqrt_w = (mu * (1.0 - mu)).sqrt();
            for j in 0..cols {
                let centre = j as f64 / (cols - 1) as f64;
                let basis = (-((x - centre) * cols as f64).powi(2)).exp();
                root[(i, j)] = sqrt_w * if j == 0 { 1.0 } else { basis };
            }
        }
        let sqrt_lambda = 0.03;
        for k in 0..cols - 2 {
            root[(rows + k, k)] = sqrt_lambda;
            root[(rows + k, k + 1)] = -2.0 * sqrt_lambda;
            root[(rows + k, k + 2)] = sqrt_lambda;
        }
        root
    }

    fn words(m: MatRef<'_, f64>) -> Vec<u64> {
        (0..m.ncols())
            .flat_map(|j| (0..m.nrows()).map(move |i| m[(i, j)].to_bits()))
            .collect()
    }

    #[test]
    fn binary_exponent_is_the_floor_of_log2_through_the_subnormals() {
        let mut probes = vec![f64::MAX, f64::MIN_POSITIVE, 5e-324, 1.0, 0.75, -3.0];
        for e in -1074..=1023 {
            probes.push(2.0_f64.powi(e));
            probes.push(-1.5 * 2.0_f64.powi(e));
        }
        for x in probes.into_iter().filter(|x| x.is_finite() && *x != 0.0) {
            // Halving a value of at least two and doubling one below one are
            // exact, so counting them to reach `[1, 2)` is the exponent.
            let (mut mantissa, mut exponent) = (x.abs(), 0);
            while mantissa >= 2.0 {
                mantissa /= 2.0;
                exponent += 1;
            }
            while mantissa < 1.0 {
                mantissa *= 2.0;
                exponent -= 1;
            }
            assert_eq!(binary_exponent(x), exponent, "binary exponent of {x:e}");
        }
    }

    /// Every scale of the same matrix normalizes to the same words, whose
    /// largest entry shares the binade of `√f64::MAX`. On the unscaled
    /// rare-event root faer's small-scaled norm accumulator
    /// `(x·√f64::MIN_POSITIVE)²` is subnormal for every entry; once scaled,
    /// every column reaches the normal range.
    #[test]
    fn householder_scaling_normalizes_every_scale_to_one_binade() {
        let a = rare_event_root(300, 16);
        let small_accumulator_is_subnormal =
            |x: f64| x != 0.0 && (x * f64::MIN_POSITIVE.sqrt()).powi(2) < f64::MIN_POSITIVE;
        assert!(
            a.col_iter().all(|col| col.iter().all(|&x| x == 0.0 || small_accumulator_is_subnormal(x))),
            "the fixture must reproduce the subnormal accumulator it pins"
        );
        let mut reference = a.to_owned();
        let reference_exponent = scale_for_householder(reference.as_mut());
        let target = binary_exponent(f64::MAX.sqrt());
        let largest = reference.norm_max();
        assert_eq!(binary_exponent(largest), target);
        assert!(
            reference
                .col_iter()
                .all(|col| col.iter().any(|&x| x != 0.0 && !small_accumulator_is_subnormal(x))),
            "every column must reach the normal accumulator range once scaled"
        );
        for k in [-600, -40, -3, 3, 40, 600, 900] {
            let mut scaled = a.to_owned();
            scale_by_power_of_two(scaled.as_mut(), k);
            let exponent = scale_for_householder(scaled.as_mut());
            assert_eq!(exponent + k, reference_exponent, "exponent at 2^{k}");
            assert!(words(scaled.as_ref()) == words(reference.as_ref()), "words at 2^{k}");
        }
        for mut degenerate in [Mat::<f64>::zeros(4, 3), Mat::<f64>::full(4, 3, f64::NAN)] {
            assert_eq!(scale_for_householder(degenerate.as_mut()), 0);
        }
    }

    /// The factorization runs on the matrix normalized to one binade, so `R`
    /// of `2^k A` is `2^k` times `R` of `A` word for word at every `k`, from a
    /// subnormal-ranged `A` to one near overflow, and `Q R` reconstructs `A`.
    #[test]
    fn householder_r_is_exactly_scale_equivariant_on_a_rare_event_root() {
        let a = rare_event_root(600, 24);
        let base = HouseholderQr::new(a.as_ref());
        let mut reconstruction = Mat::<f64>::zeros(a.nrows(), a.ncols());
        reconstruction
            .as_mut()
            .submatrix_mut(0, 0, a.ncols(), a.ncols())
            .copy_from(base.r());
        apply_householder_on_the_left(base.basis.as_ref(), base.coeff.as_ref(), reconstruction.as_mut());
        let residual = (&reconstruction - &a).norm_max();
        assert!(
            residual <= 64.0 * f64::EPSILON * a.norm_l2(),
            "Q R misses A by {residual:e} (‖A‖ = {:e})",
            a.norm_l2()
        );
        // At `-600` the normalizing factor is past the largest normal power
        // of two, so it is applied in two exact steps.
        for k in [-600, -40, -3, 3, 40, 600, 900] {
            let mut scaled = a.to_owned();
            scale_by_power_of_two(scaled.as_mut(), k);
            let factored = HouseholderQr::new(scaled.as_ref());
            let mut expected = factored.r().to_owned();
            scale_by_power_of_two(expected.as_mut(), -k);
            assert!(
                words(expected.as_ref()) == words(base.r()),
                "R of 2^{k}·A is not 2^{k}·R(A) word for word"
            );
        }
    }

    #[test]
    fn column_pivoted_r_is_exactly_scale_equivariant_on_a_rare_event_root() {
        let a = rare_event_root(300, 16);
        let base = ColumnPivotedQr::new(a.as_ref());
        for k in [-600, -7, 7, 600] {
            let mut scaled = a.to_owned();
            scale_by_power_of_two(scaled.as_mut(), k);
            let factored = ColumnPivotedQr::new(scaled.as_ref());
            assert_eq!(factored.forward, base.forward, "pivots of 2^{k}·A");
            let mut expected = factored.thin_r().to_owned();
            scale_by_power_of_two(expected.as_mut(), -k);
            assert!(
                words(expected.as_ref()) == words(base.thin_r()),
                "pivoted R of 2^{k}·A is not 2^{k}·R(A) word for word"
            );
        }
    }
}

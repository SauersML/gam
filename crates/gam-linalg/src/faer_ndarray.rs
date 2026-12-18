use crate::roundoff::accumulation_growth;
use dyn_stack::{MemBuffer, MemStack};
use faer::diag::{Diag, DiagRef};
use faer::linalg::solvers;
use faer::linalg::svd::{self, ComputeSvdVectors};
use faer::perm::{Perm, PermRef};
use faer::prelude::ReborrowMut;
use faer::{ColRef, Conj, Mat, MatMut, MatRef, Par, Side, unzip, zip};
use ndarray::{Array1, Array2, ArrayBase, CowArray, Data, DataMut, Ix1, Ix2};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use thiserror::Error;

pub use crate::products::{
    compensated_dot, fast_ab, fast_ab_into, fast_abt, fast_ata, fast_atb, fast_atb_with_parallelism,
    fast_atv, fast_av, fast_av_into, fast_av_view_into, fast_joint_hessian_2x2, fast_xt_diag_x,
    fast_xt_diag_x_with_parallelism, fast_xt_diag_y, matmul_parallelism,
    stream_weighted_crossprod_into, transpose_product_depth,
};

thread_local! {
    static NESTED_PARALLEL_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Runs `body`, the closure of one chunk or row of a parallel loop, with this thread marked as
/// inside that loop, so a product it computes stays sequential ([`pool_parallelism`]) instead of
/// fanning out over the pool a second time.
#[inline]
pub fn with_nested_parallel<T>(body: impl FnOnce() -> T) -> T {
    struct Region;
    impl Drop for Region {
        fn drop(&mut self) {
            NESTED_PARALLEL_DEPTH.with(|depth| depth.set(depth.get() - 1));
        }
    }
    NESTED_PARALLEL_DEPTH.with(|depth| depth.set(depth.get() + 1));
    let region = Region;
    let out = body();
    drop(region);
    out
}

/// Whether this thread is inside a [`with_nested_parallel`] body.
#[inline]
pub fn in_nested_parallel_region() -> bool {
    NESTED_PARALLEL_DEPTH.with(|depth| depth.get() > 0)
}

/// The degree of a matrix product, a Gram matrix or a Cholesky factorization, passed to faer per
/// call: the width of the pool it runs in, or sequential inside a [`with_nested_parallel`] or
/// [`with_faer_sequential`] body, where a product that fans out would wait at faer's barrier for
/// threads the outer loop holds (#2074).
///
/// These kernels give identical bits at every degree and every pool width (GEMM
/// 2000, LLT 2000 and Gram 200k×100 at degrees Seq/4/8/16/24/48 on pools of
/// 1/4/24 threads), so the degree moves only the wall time.
#[inline]
pub fn pool_parallelism() -> Par {
    if in_nested_parallel_region() || SEQUENTIAL_BODIES.load(Ordering::Relaxed) > 0 {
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
/// split at `min(degree, K, 4)`, the self-adjoint EVD at every degree ≥ 2 (two
/// cluster runs) — so a degree read from the pool made a fit a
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
/// of width 24, 8 and 1 on EPYC 9534, EPYC 7702 and
/// EPYC 7763, which also shows identical words across pools at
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
/// size (EPYC 7763, faer 0.24.4, median wall time):
///
/// | n    | pool | degree 24 | grain degree        |
/// |------|------|-----------|---------------------|
/// | 3000 | 24   | 3.55 s    | 4.76 s (degree 91)  |
/// | 7692 | 8    | 42.7 s    | 76.1 s (degree 601) |
/// | 7692 | 24   | 27.8 s    | 79.6 s (degree 601) |
///
/// **Why 24.** Measured on EPYC 7763 with faer 0.24.4, at n = 7692,
/// the dense exact-A dimension of the manifold-SAE criterion: 4.67× faster than
/// sequential on a pool of 24 threads, 3.03× on 8, and +0.3% on one thread
/// (129.9 s against 129.5 s). Earlier cells: +3.5% at n = 1024 and +2.6% at
/// n = 1500 on one thread, and 8.5× and 5.7× on 24 and 8 threads on
/// EPYC 9534. A pool wider than 24 runs the EVD at 24.
///
/// **A deployment choice.** Nothing numerical depends on the value; the words
/// pin and `evd_deployment_degree_reaches_faer_as_its_chunk_count_2627` gate it.
/// Re-measure it whenever faer is bumped.
const EVD_DEPLOYMENT_DEGREE: usize = 24;

/// How many [`with_faer_sequential`] bodies are running.
static SEQUENTIAL_BODIES: AtomicUsize = AtomicUsize::new(0);

/// Runs `body`, one of several fits that fill the pool between them, with every product of the
/// process sequential ([`pool_parallelism`]). The mark is the process's and not the thread's,
/// because the tasks of a fit run on any thread.
pub fn with_faer_sequential<T>(body: impl FnOnce() -> T) -> T {
    struct Running;
    impl Drop for Running {
        fn drop(&mut self) {
            SEQUENTIAL_BODIES.fetch_sub(1, Ordering::Relaxed);
        }
    }
    SEQUENTIAL_BODIES.fetch_add(1, Ordering::Relaxed);
    let running = Running;
    let out = body();
    drop(running);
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

/// `A = L Lᵀ` of a symmetric positive-definite matrix.
///
/// It and the other factors here call faer's low-level entry points with the degree of each call.
/// faer's own solvers read a process-wide setting, by default the width of the pool, and the bits
/// of a decomposition follow its degree (#2627).
#[derive(Clone)]
pub struct FaerCholeskyFactor {
    l: Mat<f64>,
}

impl FaerCholeskyFactor {
    fn new(a: MatRef<'_, f64>, side: Side) -> Result<Self, solvers::LltError> {
        use faer::linalg::cholesky::llt::factor;
        let mut l = lower_triangle(a, side);
        let n = l.nrows();
        let par = matmul_parallelism(n, n, n / 3);
        let mut mem =
            MemBuffer::new(factor::cholesky_in_place_scratch::<f64>(n, par, Default::default()));
        factor::cholesky_in_place(
            l.as_mut(),
            Default::default(),
            par,
            MemStack::new(&mut mem),
            Default::default(),
        )?;
        zero_strict_upper(l.as_mut());
        Ok(Self { l })
    }

    pub fn nrows(&self) -> usize {
        self.l.nrows()
    }

    fn solve_in_place(&self, rhs: MatMut<'_, f64>) {
        use faer::linalg::cholesky::llt::solve;
        let par = decomposition_parallelism();
        let mut mem = MemBuffer::new(solve::solve_in_place_scratch::<f64>(
            self.l.nrows(),
            rhs.ncols(),
            par,
        ));
        solve::solve_in_place_with_conj(
            self.l.as_ref(),
            Conj::No,
            rhs,
            par,
            MemStack::new(&mut mem),
        );
    }

    pub fn solvevec(&self, rhs: &Array1<f64>) -> Array1<f64> {
        let mut out = rhs.to_owned();
        self.solve_in_place(array1_to_col_matmut(&mut out));
        out
    }

    pub fn solve_mat_in_place(&self, rhs: &mut Array2<f64>) {
        self.solve_in_place(array2_to_matmut(rhs));
    }

    pub fn solve_mat(&self, rhs: &Array2<f64>) -> Array2<f64> {
        let mut out = rhs.as_standard_layout().into_owned();
        self.solve_mat_in_place(&mut out);
        out
    }

    pub fn diag(&self) -> Array1<f64> {
        diag_to_array(self.l.as_ref().diagonal())
    }

    pub fn lower_triangular(&self) -> Array2<f64> {
        mat_to_array(self.l.as_ref())
    }
}

/// `P A = L U` of a square matrix by partial pivoting at [`decomposition_parallelism`],
/// through faer's low-level entry points for the reason [`FaerCholeskyFactor`] gives.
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

impl Default for SymmetricInertia {
    fn default() -> Self {
        Self {
            negative: 0,
            zero: 0,
            positive: 0,
            smallest_pivot: f64::INFINITY,
            factor_magnitude: 0.0,
        }
    }
}

impl SymmetricInertia {
    /// Adds an eigenvalue of a pivot block.
    pub(crate) fn count(&mut self, eigenvalue: f64) {
        if !eigenvalue.is_finite() {
            self.smallest_pivot = f64::NAN;
            return;
        }
        if eigenvalue < 0.0 {
            self.negative += 1;
        } else if eigenvalue > 0.0 {
            self.positive += 1;
        } else {
            self.zero += 1;
        }
        // `f64::min` would drop the NaN of an earlier pivot.
        if !self.smallest_pivot.is_nan() {
            self.smallest_pivot = self.smallest_pivot.min(eigenvalue);
        }
    }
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
        let mut inertia = SymmetricInertia::default();
        let mut block_norm = 0.0_f64;
        for (k, size) in self.pivot_blocks() {
            let a = b_diag[k];
            if size == 2 {
                let c = b_subdiag[k];
                let d = b_diag[k + 1];
                let mean = 0.5 * (a + d);
                let radius = (0.5 * (a - d)).hypot(c);
                inertia.count(mean - radius);
                inertia.count(mean + radius);
                block_norm = block_norm.max((a.abs() + c.abs()).max(c.abs() + d.abs()));
            } else {
                inertia.count(a);
                block_norm = block_norm.max(a.abs());
            }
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

    /// The max-norm backward-error band of a solve by this factor of a matrix with max entry
    /// `matrix_max_abs`, at the factor's own measured `‖ |L||B||Lᵀ| ‖_max` and pivot-block
    /// constant (#4038).
    pub fn solve_backward_band(&self, matrix_max_abs: f64) -> f64 {
        crate::roundoff::symmetric_factor_solve_backward_band(
            self.nrows(),
            self.pivot_block_roundings(),
            self.factor_product_bound(),
            matrix_max_abs,
        )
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

/// Factor a symmetric matrix whose eigenvalues may have either sign, from its lower triangle.
///
/// It solves `A x = b` for every nonsingular `A` and says nothing about definiteness. Where the
/// answer needs a positive definite `A`, as a minimum's Newton step does, take
/// [`FaerCholesky::cholesky`], which refuses any other.
pub fn factorize_signed_symmetric<S: Data<Elem = f64>>(
    matrix: &ArrayBase<S, Ix2>,
) -> Result<FaerLblt, FaerLinalgError> {
    if matrix.nrows() != matrix.ncols() || matrix.iter().any(|value| !value.is_finite()) {
        return Err(FaerLinalgError::FactorizationFailed {
            context: "Bunch-Kaufman of a matrix that is not square or not finite",
        });
    }
    Ok(FaerLblt::new(FaerArrayView::new(matrix).as_ref(), Side::Lower))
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

/// The binade that [`scale_for_householder`] moves a matrix to. Half the exponent range would keep
/// the most entries above one, but faer squares the norm of a column that is not contiguous, and
/// `(√m · 2^481)²` has to stay finite.
const HOUSEHOLDER_BINADE: i32 = 480;

/// Scale a matrix about to be Householder-factored so its largest entry lies
/// in [`HOUSEHOLDER_BINADE`], and return the exponent applied.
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
/// keep every entry within its column's norm, and reflector essentials are at
/// most one in magnitude.
fn scale_for_householder(target: MatMut<'_, f64>) -> i32 {
    let mut largest = 0.0_f64;
    zip!(target.as_ref()).for_each(|unzip!(entry)| largest = largest.max(entry.abs()));
    if largest == 0.0 || !largest.is_finite() {
        return 0;
    }
    let exponent = HOUSEHOLDER_BINADE - binary_exponent(largest);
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

/// `R⁻¹` of an upper triangular `R` without a zero on its diagonal.
pub fn inverse_of_upper(r: &Array2<f64>) -> Array2<f64> {
    let mut inverse = Mat::<f64>::identity(r.nrows(), r.nrows());
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(
        FaerArrayView::new(r).as_ref(),
        inverse.as_mut(),
        decomposition_parallelism(),
    );
    mat_to_array(inverse.as_ref())
}

/// `X` with `X·R = rows`, for an upper triangular `R` without a zero on its diagonal.
pub fn rows_over_upper(rows: &Array2<f64>, r: &Array2<f64>) -> Array2<f64> {
    let mut solved = FaerArrayView::new(rows).as_ref().transpose().to_owned();
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(
        FaerArrayView::new(r).as_ref().transpose(),
        solved.as_mut(),
        decomposition_parallelism(),
    );
    mat_to_array(solved.as_ref().transpose())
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

/// `target ← Qᵀ target` for the reflector sequence `Q` of a Householder factorization, at
/// [`decomposition_parallelism`].
fn apply_householder_transpose_on_the_left(basis: MatRef<'_, f64>, coeff: MatRef<'_, f64>, target: MatMut<'_, f64>) {
    let columns = target.ncols();
    faer::linalg::householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
        basis,
        coeff,
        Conj::No,
        target,
        decomposition_parallelism(),
        MemStack::new(&mut MemBuffer::new(
            faer::linalg::householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<f64>(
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
        apply_householder_transpose_on_the_left(self.basis.as_ref(), self.coeff.as_ref(), target);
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

/// The shortest `x` among those that minimize `‖A x − b‖`, and the factors of `A` it came from:
/// column `order[j]` of `A`, divided by its size, is `range · factor[.., j]`.
pub struct ShortestLeastSquares {
    pub solution: Array1<f64>,
    /// Orthonormal columns that span the range of `A`, one for each unit of its rank.
    pub range: Array2<f64>,
    /// Upper trapezoidal, one row for each unit of the rank.
    pub factor: Array2<f64>,
    /// The columns of `A` in the order of the pivots.
    pub order: Vec<usize>,
    /// Orthonormal columns that span the `x` with `A x = 0`.
    pub unseen: Array2<f64>,
}

/// What the entries of a matrix were rounded at: the one in row `i` and column `j` at
/// `hypot(by_column[i]·size[j], by_row[i])`, with the lengths `size` that the columns are measured by.
///
/// A row out of a factorization carries in each column the rounding of that column's size. Any other
/// carries that of its own length, however small a column is beside it. No entry is larger than what
/// it was rounded at.
pub struct RowRounding {
    pub by_column: Array1<f64>,
    pub by_row: Array1<f64>,
}

impl RowRounding {
    /// Every row at its own length.
    pub fn of_lengths(a: &Array2<f64>) -> Self {
        let by_row = a.map_axis(ndarray::Axis(1), |row| row.dot(&row).sqrt());
        Self { by_column: Array1::zeros(by_row.len()), by_row }
    }
}

/// `A P = Q R` on the directions that `A` sees, and `Qᵀb`.
struct RankedQr {
    range: Mat<f64>,
    factor: Mat<f64>,
    order: Vec<usize>,
    turned: Vec<f64>,
}

/// `√(a² + b²)` at any scale, like `f64::hypot`, but in operations that a loop does for several
/// numbers at once.
#[inline(always)]
fn length_of_both(a: f64, b: f64) -> f64 {
    let (a, b) = (a.abs(), b.abs());
    let (large, small) = if a > b { (a, b) } else { (b, a) };
    // Two zeros and two infinities have no quotient.
    let share = if small == large { 1.0 } else { small / large };
    large * (1.0 + share * share).sqrt()
}

impl RankedQr {
    /// The rows of `a` stand in the order of their length, and its columns are divided by `size`. The
    /// two columns of `rounded_at` are those of [`RowRounding`].
    ///
    /// A row that holds no more than `growth` times that is done. A pivot counts when it is above
    /// `growth` times the length of the rows that are left. But the rounding of the rows that are done
    /// is in it too, with its square beside the pivot's. Where that could show, the rows that are not
    /// done go on alone. So a direction counts however weak the only row is that sees it, and it
    /// counts for what that row holds. A reflector gives a row a share of the others and of their
    /// rounding, so what remains of a row is no direction where it is the rounding of another.
    ///
    /// The reflectors are the same in all units of the columns, and so is what they round a column at.
    /// A column that the data hardly touch has entries of any size here. They say nothing of the
    /// other entries in their row.
    fn new(
        a: MatRef<'_, f64>,
        b: &[f64],
        rounded_at: MatRef<'_, f64>,
        size: &[f64],
        growth: f64,
    ) -> Self {
        let (m, n) = a.shape();
        let qr = ColumnPivotedQr::new(a);
        let r = qr.thin_r();
        // What reflector `k` leaves the rows below it rounded at.
        let mut shares = vec![0.0_f64; m];
        let mut mix = |own: &mut Mat<f64>, k: usize| {
            let below = &qr.basis.col_as_slice(k)[k + 1..];
            let squares = below.iter().fold(1.0_f64, |squares, v| squares + v * v);
            for part in 0..2 {
                let own = &mut own.col_as_slice_mut(part)[k..];
                shares[k] = own[0];
                for ((share, v), own) in shares[k + 1..].iter_mut().zip(below).zip(&own[1..]) {
                    *share = v * own;
                }
                let turned = 2.0 / squares * ColRef::from_slice(&shares[k..]).norm_l2();
                for (own, v) in own[1..].iter_mut().zip(below) {
                    *own = length_of_both(*own, v * turned);
                }
            }
        };
        let at_pivot = |by_column: f64, by_row: f64, k: usize| {
            length_of_both(by_column, by_row / size[qr.forward[k]])
        };
        // How many pivots count, how many of them clearly, and what the rows are rounded at there.
        let mut own = rounded_at.to_owned();
        let mut at_clear = None;
        let mut counted = 0;
        while counted < m.min(n) {
            let left = |part: usize| own.col(part).subrows(counted, m - counted).norm_l2();
            let left = at_pivot(left(0), left(1), counted);
            let above = |share: f64| r[(counted, counted)].abs() > share * left;
            if at_clear.is_none() && !above(growth / f64::EPSILON.sqrt()) {
                at_clear = Some((counted, own.clone()));
            }
            if !above(growth) {
                break;
            }
            mix(&mut own, counted);
            counted += 1;
        }
        let (clear, at_clear) = at_clear.unwrap_or_else(|| (counted, own.clone()));
        let reflectors = |rank: usize| {
            let coeff = qr.coeff.as_ref();
            (qr.basis.as_ref().submatrix(0, 0, m, rank), coeff.submatrix(0, 0, coeff.nrows(), rank))
        };
        // What the first `rank` pivots leave of the other columns and of `b`, and the rows below the
        // pivots that are not done, where they are rounded at `own`.
        let after = |rank: usize, own: &Mat<f64>| {
            let free = n - rank;
            let mut rest = Mat::<f64>::from_fn(m, free + 1, |i, j| {
                if j < free { a[(i, qr.forward[rank + j])] } else { b[i] }
            });
            let (basis, coeff) = reflectors(rank);
            apply_householder_transpose_on_the_left(basis, coeff, rest.as_mut());
            // In units of its rounding.
            let holds = |i: usize| {
                let entries = (0..free).filter(|&j| rest[(i, j)] != 0.0);
                let shares =
                    entries.map(|j| rest[(i, j)] / at_pivot(own[(i, 0)], own[(i, 1)], rank + j));
                shares.fold(0.0_f64, length_of_both)
            };
            let weak: Vec<usize> = (rank..m).filter(|&i| holds(i) > growth).collect();
            (rest, weak)
        };
        let mut rank = clear;
        let (mut rest, mut weak) = after(rank, &at_clear);
        if clear < counted && weak.len() == m - clear {
            rank = counted;
            (rest, weak) = after(rank, &own);
        } else {
            own = at_clear;
        }
        let free = n - rank;
        if weak.len() == m {
            // No pivot counted and no row is done: together they hold no more than rounding.
            weak.clear();
        }
        let alone = (!weak.is_empty()).then(|| {
            let a = Mat::<f64>::from_fn(weak.len(), free, |i, j| rest[(weak[i], j)]);
            let b: Vec<f64> = weak.iter().map(|&i| rest[(i, free)]).collect();
            let own = Mat::<f64>::from_fn(weak.len(), 2, |i, part| own[(weak[i], part)]);
            let size: Vec<f64> = qr.forward[rank..].iter().map(|&column| size[column]).collect();
            Self::new(a.as_ref(), &b, own.as_ref(), &size, growth)
        });

        let mut order = qr.forward[..rank].to_vec();
        let mut turned: Vec<f64> = (0..rank).map(|i| rest[(i, free)]).collect();
        let mut behind: Vec<usize> = (0..free).collect();
        if let Some(alone) = &alone {
            turned.extend(&alone.turned);
            behind.clone_from(&alone.order);
        }
        order.extend(behind.iter().map(|&j| qr.forward[rank + j]));
        let mut range = Mat::<f64>::identity(m, turned.len());
        let mut factor = Mat::<f64>::zeros(turned.len(), n);
        for j in 0..n {
            let column = if j < rank { j } else { rank + behind[j - rank] };
            for i in 0..rank {
                factor[(i, j)] = r[(i, column)];
            }
        }
        if let Some(alone) = &alone {
            for j in 0..alone.turned.len() {
                range[(rank + j, rank + j)] = 0.0;
                for (i, &row) in weak.iter().enumerate() {
                    range[(row, rank + j)] = alone.range[(i, j)];
                }
            }
            for j in 0..free {
                for i in 0..alone.turned.len() {
                    factor[(rank + i, rank + j)] = alone.factor[(i, j)];
                }
            }
        }
        let (basis, coeff) = reflectors(rank);
        apply_householder_on_the_left(basis, coeff, range.as_mut());
        Self { range, factor, order, turned }
    }
}

/// [`ShortestLeastSquares`] by column-pivoted Householder QR of `A` itself. `size` is the length
/// each column is measured by.
///
/// The rows are taken in the order of their length. With the pivoting, each then carries rounding
/// of its own size (Cox and Higham, 1998): a row of weight `1e12` leaves one of weight one its
/// digits. The heavy rows are used up by the first pivots, so a later pivot is measured by
/// `max(m, n)·ε` times the length of the rows that are left, and a direction that only a weak row
/// sees counts at any weight.
///
/// `rounded_at` says what the rows carried when they came. The solution rounds them once more in the
/// same way.
pub fn shortest_least_squares(
    a: &Array2<f64>,
    b: &Array1<f64>,
    size: &Array1<f64>,
    rounded_at: &RowRounding,
) -> Result<ShortestLeastSquares, FaerLinalgError> {
    let (m, n) = a.dim();
    let RowRounding { by_column, by_row } = rounded_at;
    let given = || a.iter().chain(b).chain(size).chain(by_column).chain(by_row);
    if [b.len(), by_column.len(), by_row.len()] != [m; 3]
        || size.len() != n
        || size.iter().any(|&length| !(length > 0.0))
        || given().any(|value| !value.is_finite())
    {
        return Err(FaerLinalgError::FactorizationFailed {
            context: "shortest_least_squares: a non-finite input, or a row or column without its number",
        });
    }
    if a.iter().all(|&value| value == 0.0) {
        return Ok(ShortestLeastSquares {
            solution: Array1::zeros(n),
            range: Array2::zeros((m, 0)),
            factor: Array2::zeros((0, n)),
            order: (0..n).collect(),
            unseen: Array2::eye(n),
        });
    }
    let scaled = a / size;
    let lengths = scaled.map_axis(ndarray::Axis(1), |row| row.dot(&row).sqrt());
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&one, &other| lengths[other].total_cmp(&lengths[one]));

    let sorted = Mat::<f64>::from_fn(m, n, |i, j| scaled[[order[i], j]]);
    let right: Vec<f64> = order.iter().map(|&row| b[row]).collect();
    let own = Mat::<f64>::from_fn(m, 2, |i, part| [by_column, by_row][part][order[i]]);
    let growth = m.max(n) as f64 * f64::EPSILON;
    let qr = RankedQr::new(sorted.as_ref(), &right, own.as_ref(), &size.to_vec(), growth);
    let (r, rank) = (qr.factor.as_ref(), qr.turned.len());
    // `R = [T U]` over the kept rows. The first column of `T⁻¹[c U]` solves for the pivots with
    // the other columns at zero, the rest say what those columns are made of.
    let free = n - rank;
    let mut solved = Mat::<f64>::from_fn(rank, 1 + free, |i, j| {
        if j == 0 { qr.turned[i] } else { r[(i, rank + j - 1)] }
    });
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(
        r.submatrix(0, 0, rank, rank),
        solved.as_mut(),
        decomposition_parallelism(),
    );
    let mut solution = Array1::<f64>::zeros(n);
    let mut unseen = Array2::<f64>::zeros((n, free));
    for (i, &column) in qr.order[..rank].iter().enumerate() {
        solution[column] = solved[(i, 0)] / size[column];
        for j in 0..free {
            unseen[[column, j]] = -solved[(i, 1 + j)];
        }
    }
    for (j, &column) in qr.order[rank..].iter().enumerate() {
        unseen[[column, j]] = 1.0;
    }
    for mut direction in unseen.columns_mut() {
        let length = direction.dot(&direction).sqrt();
        direction /= length;
    }
    if free > 0 {
        (unseen, _) = (&unseen / &size.view().insert_axis(ndarray::Axis(1))).qr()?;
        solution -= &unseen.dot(&unseen.t().dot(&solution));
    }
    if solution.iter().any(|value| !value.is_finite()) {
        return Err(FaerLinalgError::FactorizationFailed {
            context: "shortest_least_squares: non-finite solution",
        });
    }

    let mut range = Array2::<f64>::zeros((m, rank));
    for (i, &row) in order.iter().enumerate() {
        for j in 0..rank {
            range[[row, j]] = qr.range[(i, j)];
        }
    }
    let factor = Array2::from_shape_fn((rank, n), |(i, j)| r[(i, j)]);
    Ok(ShortestLeastSquares { solution, range, factor, order: qr.order, unseen })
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

/// An ndarray matrix as faer reads it. faer's kernels assume positive strides, so a matrix with
/// another layout is copied.
pub struct FaerArrayView<'a>(CowArray<'a, f64, Ix2>);

impl<'a> FaerArrayView<'a> {
    #[inline]
    pub fn new<S: Data<Elem = f64>>(array: &'a ArrayBase<S, Ix2>) -> Self {
        Self(if array.strides().iter().all(|&stride| stride > 0) {
            CowArray::from(array.view())
        } else {
            CowArray::from(array.to_owned())
        })
    }

    #[inline]
    pub fn as_ref(&self) -> MatRef<'_, f64> {
        let (rows, cols) = self.0.dim();
        let strides = self.0.strides();
        // SAFETY: the pointer, shape and strides are those of the array this value borrows or
        // owns, which outlives the returned view.
        unsafe { MatRef::from_raw_parts(self.0.as_ptr(), rows, cols, strides[0], strides[1]) }
    }
}

/// `U`, the singular values in decreasing order, and `Vᵀ`: `min(m, n)` of each, and the vectors
/// only where they were asked for.
pub type ThinSvd = (Option<Array2<f64>>, Array1<f64>, Option<Array2<f64>>);

pub trait FaerSvd {
    fn svd(&self, compute_u: bool, computevt: bool) -> Result<ThinSvd, FaerLinalgError>;
}

impl<S: Data<Elem = f64>> FaerSvd for ArrayBase<S, Ix2> {
    fn svd(&self, compute_u: bool, computevt: bool) -> Result<ThinSvd, FaerLinalgError> {
        if let Some(read_off) = svd_of_single_entries(self.view(), compute_u, computevt) {
            return Ok(read_off);
        }
        faer_svd(self.view(), compute_u, computevt).or_else(|refused| {
            if self.iter().all(|value| value.is_finite()) {
                svd_through_qr(self.view(), compute_u, computevt)
            } else {
                Err(refused)
            }
        })
    }
}

/// The SVD of a matrix with no more than one entry in a row or a column, `None` for any other. The
/// singular values are the sizes of the entries, and the vectors are coordinate vectors.
///
/// The root of diagonal penalties is one, at every set of smoothing parameters.
fn svd_of_single_entries(
    a: ndarray::ArrayView2<'_, f64>,
    compute_u: bool,
    computevt: bool,
) -> Option<ThinSvd> {
    let (rows, cols) = a.dim();
    let rank = rows.min(cols);
    let (mut row_taken, mut column_taken) = (vec![false; rows], vec![false; cols]);
    let mut entries = Vec::with_capacity(rank);
    for (row, values) in a.rows().into_iter().enumerate() {
        let mut own = values.iter().enumerate().filter(|&(_, &value)| value != 0.0);
        let Some((column, &value)) = own.next() else { continue };
        if own.next().is_some() || column_taken[column] || !value.is_finite() {
            return None;
        }
        (row_taken[row], column_taken[column]) = (true, true);
        entries.push((row, column, value));
    }
    entries.sort_by(|left, right| right.2.abs().total_cmp(&left.2.abs()));
    let free = |taken: Vec<bool>| (0..taken.len()).filter(move |&index| !taken[index]);
    let empty = free(row_taken).zip(free(column_taken)).map(|(row, column)| (row, column, 0.0));
    entries.extend(empty.take(rank - entries.len()));
    let mut u = compute_u.then(|| Array2::<f64>::zeros((rows, rank)));
    let mut vt = computevt.then(|| Array2::<f64>::zeros((rank, cols)));
    for (index, &(row, column, value)) in entries.iter().enumerate() {
        if let Some(u) = &mut u {
            u[[row, index]] = if value < 0.0 { -1.0 } else { 1.0 };
        }
        if let Some(vt) = &mut vt {
            vt[[index, column]] = 1.0;
        }
    }
    Some((u, entries.iter().map(|entry| entry.2.abs()).collect(), vt))
}

/// The SVD of `A` from that of its triangular factor: with `A = QR` and `R = UΣVᵀ` it is
/// `(QU)ΣVᵀ`, as accurate as the direct one. faer's iteration can give up on a matrix and converge
/// on its `R`, as it did for an 11 × 11 stack of penalty roots of a cyclic smooth (#2581).
fn svd_through_qr(
    a: ndarray::ArrayView2<'_, f64>,
    compute_u: bool,
    computevt: bool,
) -> Result<ThinSvd, FaerLinalgError> {
    if a.nrows() < a.ncols() {
        let (v, singular, ut) = svd_through_qr(a.t(), computevt, compute_u)?;
        let transposed = |m: Array2<f64>| m.reversed_axes().as_standard_layout().into_owned();
        return Ok((ut.map(transposed), singular, v.map(transposed)));
    }
    let (q, r) = a.qr()?;
    let (u, singular, vt) = faer_svd(r.view(), compute_u, computevt)?;
    Ok((u.map(|u| q.dot(&u)), singular, vt))
}

fn faer_svd(
    a: ndarray::ArrayView2<'_, f64>,
    compute_u: bool,
    computevt: bool,
) -> Result<ThinSvd, FaerLinalgError> {
    let view = FaerArrayView::new(&a);
    let (rows, cols) = a.dim();
    let rank = rows.min(cols);
    let vectors = |wanted| if wanted { ComputeSvdVectors::Thin } else { ComputeSvdVectors::No };
    let mut singular = Diag::<f64>::zeros(rank);
    let mut u = compute_u.then(|| Mat::<f64>::zeros(rows, rank));
    let mut v = computevt.then(|| Mat::<f64>::zeros(cols, rank));
    let par = decomposition_parallelism();
    let mut memory = MemBuffer::new(svd::svd_scratch::<f64>(
        rows,
        cols,
        vectors(compute_u),
        vectors(computevt),
        par,
        Default::default(),
    ));
    svd::svd(
        view.as_ref(),
        singular.as_mut(),
        u.as_mut().map(|mat| mat.as_mut()),
        v.as_mut().map(|mat| mat.as_mut()),
        par,
        MemStack::new(&mut memory),
        Default::default(),
    )
    .map_err(|_| FaerLinalgError::SvdNoConvergence { context: "faer SVD" })?;
    Ok((
        u.map(|u| mat_to_array(u.as_ref())),
        diag_to_array(singular.as_ref()),
        v.map(|v| Array2::from_shape_fn((rank, cols), |(i, j)| v[(j, i)])),
    ))
}

pub trait FaerEigh {
    fn eigh(&self, side: Side) -> Result<(Array1<f64>, Array2<f64>), FaerLinalgError>;

    /// The eigenvalues of [`Self::eigh`] without the work for the vectors.
    fn eigenvalues(&self, side: Side) -> Result<Array1<f64>, FaerLinalgError>;
}

/// The eigenvalues of a diagonal matrix, ascending, and its coordinate vectors. `None` where the
/// triangle `side` has anything beside the diagonal.
fn eigh_of_diagonal(
    a: ndarray::ArrayView2<'_, f64>,
    side: Side,
) -> Option<(Array1<f64>, Array2<f64>)> {
    let n = a.nrows();
    let beside = |(row, values): (usize, ndarray::ArrayView1<'_, f64>)| {
        let named = match side {
            Side::Lower => values.slice_move(ndarray::s![..row]),
            Side::Upper => values.slice_move(ndarray::s![row + 1..]),
        };
        named.iter().any(|&value| value != 0.0)
    };
    if a.rows().into_iter().enumerate().any(beside) {
        return None;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&left, &right| a[[left, left]].total_cmp(&a[[right, right]]));
    let mut vectors = Array2::<f64>::zeros((n, n));
    for (index, &own) in order.iter().enumerate() {
        vectors[[own, index]] = 1.0;
    }
    Some((order.iter().map(|&own| a[[own, own]]).collect(), vectors))
}

/// Self-adjoint eigendecomposition `A = U diag(S) Uᵀ` of the triangle `side`
/// names, at [`evd_parallelism`].
///
/// It decomposes `2^k·A`, with `k` taking the largest entry to `[½, 1)`, and
/// divides the eigenvalues back, because faer's own error is not relative to a
/// small matrix: on a Matérn tension penalty of largest entry `3e-16` it returned
/// `−3.5e-4·‖A‖` for an eigenvalue of `8.5e-9·‖A‖`. A power of two is exact in
/// the normal range, so scaling `A` by one scales its eigenvalues and nothing
/// else.
pub fn self_adjoint_evd(a: MatRef<'_, f64>, side: Side) -> Result<(Diag<f64>, Mat<f64>), solvers::EvdError> {
    let mut vectors = Mat::<f64>::zeros(a.nrows(), a.nrows());
    let values = scaled_evd(a, side, Some(vectors.as_mut()))?;
    Ok((values, vectors))
}

/// [`self_adjoint_evd`], with the vectors where there is a place for them.
fn scaled_evd(
    a: MatRef<'_, f64>,
    side: Side,
    vectors: Option<MatMut<'_, f64>>,
) -> Result<Diag<f64>, solvers::EvdError> {
    let n = a.nrows();
    let lower = match side {
        Side::Lower => a,
        Side::Upper => a.transpose(),
    };
    let max_abs = (0..n)
        .flat_map(|j| (j..n).map(move |i| (i, j)))
        .fold(0.0_f64, |acc, (i, j)| acc.max(lower[(i, j)].abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return lower_triangle_evd(lower, vectors, evd_parallelism(n));
    }
    // `2^k` itself overflows for `k > 1023`, which a subnormal matrix needs, so
    // the power is applied as two representable halves; each product is exact.
    let exponent = (-max_abs.log2().floor() - 1.0) as i32;
    let (lead, tail) = (2.0_f64.powi(exponent / 2), 2.0_f64.powi(exponent - exponent / 2));
    let scaled = Mat::<f64>::from_fn(n, n, |i, j| {
        if i >= j { lower[(i, j)] * lead * tail } else { 0.0 }
    });
    let mut s = lower_triangle_evd(scaled.as_ref(), vectors, evd_parallelism(n))?;
    for k in 0..n {
        let value = s.as_ref().column_vector()[k];
        s.as_mut().column_vector_mut()[k] = value / lead / tail;
    }
    Ok(s)
}

/// [`scaled_evd`] of a lower triangle at its own scale and a given degree.
fn lower_triangle_evd(
    lower: MatRef<'_, f64>,
    vectors: Option<MatMut<'_, f64>>,
    par: Par,
) -> Result<Diag<f64>, solvers::EvdError> {
    use faer::linalg::evd::ComputeEigenvectors;
    let n = lower.nrows();
    let mut s = Diag::<f64>::zeros(n);
    let mut mem = MemBuffer::new(faer::linalg::evd::self_adjoint_evd_scratch::<f64>(
        n,
        if vectors.is_some() { ComputeEigenvectors::Yes } else { ComputeEigenvectors::No },
        par,
        Default::default(),
    ));
    faer::linalg::evd::self_adjoint_evd(
        lower,
        s.as_mut(),
        vectors,
        par,
        MemStack::new(&mut mem),
        Default::default(),
    )?;
    Ok(s)
}

/// Refuses what no eigensolver takes: a matrix that is not square or not finite.
fn check_eigen_input(a: ndarray::ArrayView2<'_, f64>) -> Result<(), FaerLinalgError> {
    if a.nrows() != a.ncols() {
        return Err(FaerLinalgError::FactorizationFailed {
            context: "self-adjoint eigendecomposition non-square input",
        });
    }
    if a.iter().any(|value| !value.is_finite()) {
        return Err(FaerLinalgError::SelfAdjointEigenNonFiniteInput {
            context: "self-adjoint eigendecomposition input validation",
        });
    }
    Ok(())
}

/// A solver's result, or an error where it panicked, failed or gave back numbers that are not
/// finite.
fn check_eigen_output<T>(
    solve: impl FnOnce() -> Result<T, solvers::EvdError>,
    finite: impl FnOnce(&T) -> bool,
) -> Result<T, FaerLinalgError> {
    let solved = catch_unwind(AssertUnwindSafe(solve))
        .map_err(|_| FaerLinalgError::FactorizationFailed {
            context: "self-adjoint eigendecomposition panic boundary",
        })?
        .map_err(FaerLinalgError::SelfAdjointEigen)?;
    if finite(&solved) {
        Ok(solved)
    } else {
        Err(FaerLinalgError::SelfAdjointEigenNonFiniteInput {
            context: "self-adjoint eigendecomposition output validation",
        })
    }
}

/// [`FaerEigh::eigh`] of a matrix that has to be symmetric up to the rounding of how it was built.
///
/// `assembly` declares how `matrix` was built, which fixes the symmetry band
/// [`crate::utils::validate_finite_symmetric_matrix`] enforces (#4350).
pub fn strict_symmetric_eigh<S: Data<Elem = f64>>(
    matrix: &ArrayBase<S, Ix2>,
    assembly: crate::roundoff::SymmetricAssembly,
    side: Side,
) -> Result<(Array1<f64>, Array2<f64>), FaerLinalgError> {
    let owned = matrix.to_owned();
    crate::utils::validate_finite_symmetric_matrix(
        &owned,
        assembly,
        "strict self-adjoint eigendecomposition",
    )
    .map_err(|error| FaerLinalgError::StrictSelfAdjointEigenInvalidInput {
        reason: error.to_string(),
    })?;
    owned.eigh(side)
}

impl<S: Data<Elem = f64>> FaerEigh for ArrayBase<S, Ix2> {
    fn eigh(&self, side: Side) -> Result<(Array1<f64>, Array2<f64>), FaerLinalgError> {
        check_eigen_input(self.view())?;
        if let Some(read_off) = eigh_of_diagonal(self.view(), side) {
            return Ok(read_off);
        }
        let view = FaerArrayView::new(self);
        let solve = || {
            let (values, vectors) = self_adjoint_evd(view.as_ref(), side)?;
            Ok((diag_to_array(values.as_ref()), mat_to_array(vectors.as_ref())))
        };
        check_eigen_output(solve, |(values, vectors): &(Array1<f64>, Array2<f64>)| {
            values.iter().chain(vectors).all(|value| value.is_finite())
        })
    }

    fn eigenvalues(&self, side: Side) -> Result<Array1<f64>, FaerLinalgError> {
        check_eigen_input(self.view())?;
        if let Some((values, _)) = eigh_of_diagonal(self.view(), side) {
            return Ok(values);
        }
        let view = FaerArrayView::new(self);
        let solve = || Ok(diag_to_array(scaled_evd(view.as_ref(), side, None)?.as_ref()));
        check_eigen_output(solve, |values: &Array1<f64>| {
            values.iter().all(|value| value.is_finite())
        })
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
        2.0 * self.diag().iter().map(|root| root.ln()).sum::<f64>()
    }
}

pub trait FaerCholesky {
    fn cholesky(&self, side: Side) -> Result<FaerCholeskyFactor, FaerLinalgError>;
}

impl<S: Data<Elem = f64>> FaerCholesky for ArrayBase<S, Ix2> {
    fn cholesky(&self, side: Side) -> Result<FaerCholeskyFactor, FaerLinalgError> {
        let faerview = FaerArrayView::new(self);
        FaerCholeskyFactor::new(faerview.as_ref(), side).map_err(FaerLinalgError::Cholesky)
    }
}

/// The Cholesky factor of a symmetric matrix that is positive definite beyond rounding, read from
/// its lower triangle.
///
/// A pivot `a_jj − Σ_{k<j} l_jk²` is one rounded square and one subtraction per term, so it is told
/// from zero only above `γ_{2j+1}·(a_jj + Σ_{k<j} l_jk²)`. That is a test of definiteness and not of
/// conditioning: `[[1e-16]]` and `diag(1, 1e-13)` have a factor, a singular matrix has none.
pub fn definite_cholesky(a: &Array2<f64>) -> Option<FaerCholeskyFactor> {
    let factor = a.cholesky(Side::Lower).ok()?;
    let resolved = factor.diag().iter().zip(a.diag()).enumerate().all(|(j, (root, diagonal))| {
        let pivot = root * root;
        pivot > accumulation_growth(2 * j + 1) * (2.0 * diagonal - pivot)
    });
    resolved.then_some(factor)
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
    pivoted_nullspace_basis(a, |r| Ok(PivotedQrRank::of(r, a.nrows())?.rank))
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
        // `T_k` for `k = 0..=min(m, n)`: `T_0 = ‖R̂‖_F` and `T_{min(m,n)} = 0`.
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
        Ok(Self { rank, band })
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
    pivoted_nullspace_basis(a, |r| {
        Ok((0..r.nrows().min(r.ncols())).filter(|&i| r[(i, i)].abs() > cutoff).count())
    })
}

/// [`rrqr_nullspace_basis`] with the rank that `rank_of` reads from the upper trapezoidal factor.
fn pivoted_nullspace_basis<S: Data<Elem = f64>>(
    a: &ArrayBase<S, Ix2>,
    rank_of: impl FnOnce(MatRef<'_, f64>) -> Result<usize, FaerLinalgError>,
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
    let rank = rank_of(qr.thin_r())?;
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

/// `Qᵀ` and `Qᵀ·Eᵀ` for an orthogonal `Q` in which the rows of `E` lie along the leading
/// coordinates, the longest first (the column-pivoted QR of `Eᵀ`).
///
/// `Qᵀ·Eᵀ` is exactly zero past its staircase. `EᵀE + C` rounds at `ε·‖E‖²` in every direction;
/// in these coordinates it does so only along those that the long rows reach.
pub(crate) fn graded_basis(rows: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let (count, width) = rows.dim();
    let mut turned = Array2::<f64>::zeros((width, count));
    if rows.iter().all(|value| *value == 0.0) {
        return (Array2::eye(width), turned);
    }
    let columns = rows.t();
    let qr = ColumnPivotedQr::new(FaerArrayView::new(&columns).as_ref());
    let mut turn = Mat::<f64>::from_fn(width, width, |i, j| if i == j { 1.0 } else { 0.0 });
    apply_householder_transpose_on_the_left(qr.basis.as_ref(), qr.coeff.as_ref(), turn.as_mut());
    for (column, &row) in qr.forward.iter().enumerate() {
        for line in 0..qr.r.nrows().min(column + 1) {
            turned[[line, row]] = qr.r[(line, column)];
        }
    }
    (mat_to_array(turn.as_ref()), turned)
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
/// column geometry. It costs `O(p³)` instead of another pass over all rows.
///
/// # Band
///
/// The rank is read against the backward-error band of the *tall* QR that this
/// factorization stands in for, so the caller passes `m_rows`. That is the row
/// count of the original design, including any appended penalty rows.
/// `‖R‖_F = ‖F‖_F = ‖A‖_F`, so the band ([`PivotedQrRank`]) is the one the tall
/// [`rrqr_with_permutation`] computes, up to the rounding of `G`.
///
/// # Finite precision
///
/// Forming `G = AᵀA` squares the condition number. A singular value below
/// `√ε·σ_max` is lost in the rounding of `G`, and the square root brings it back
/// as a pivot near `√ε·σ_max`, so an exactly dependent column can count towards
/// the rank (gam#933). Read the rank of a design from the design; the pivot
/// order, which still places such a column last, does not depend on that cut.
pub fn rrqr_from_gram_with_permutation<S: Data<Elem = f64>>(
    gram: &ArrayBase<S, Ix2>,
    m_rows: usize,
) -> Result<RrqrWithPermutation, FaerLinalgError> {
    let p = gram.ncols();
    if p == 0 {
        return Ok(RrqrWithPermutation {
            rank: 0,
            column_permutation: Vec::new(),
            rank_tol: 0.0,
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
    let resolved = PivotedQrRank::of(qr.thin_r(), m_rows)?;
    Ok(RrqrWithPermutation {
        rank: resolved.rank,
        column_permutation: qr.forward.clone(),
        rank_tol: resolved.band,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roundoff::{householder_qr_backward_band, symmetric_spectrum_rounding_band};
    use ndarray::{array, s};

    /// A symmetric matrix of independent entries between −½ and ½.
    fn symmetric(n: usize, seed: u64) -> Array2<f64> {
        let mut state = seed;
        let mut a = Array2::<f64>::zeros((n, n));
        for j in 0..n {
            for i in j..n {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                a[[i, j]] = (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
                a[[j, i]] = a[[i, j]];
            }
        }
        a
    }

    fn largest(a: &Array2<f64>) -> f64 {
        a.iter().fold(0.0, |largest, value| largest.max(value.abs()))
    }

    fn assert_orthonormal(columns: &Array2<f64>) {
        let gap = columns.t().dot(columns) - Array2::<f64>::eye(columns.ncols());
        assert!(largest(&gap) < 1e-13, "{gap}");
    }

    /// `svd` falls back on this factorization, so it has to be the same one.
    #[test]
    fn the_svd_through_the_triangular_factor_is_the_direct_one() {
        for (rows, cols) in [(11, 11), (17, 5), (5, 17)] {
            let a = Array2::from_shape_fn((rows, cols), |(i, j)| {
                ((3 * i + 7 * j + i * j) as f64).sin()
            });
            let (u, singular, vt) = svd_through_qr(a.view(), true, true).expect("through R");
            let (u, vt) = (u.expect("left vectors"), vt.expect("right vectors"));
            let (_, direct, _) = a.svd(false, false).expect("direct");
            assert!(largest(&((&u * &singular).dot(&vt) - &a)) < 1e-12, "{rows} x {cols}");
            assert_orthonormal(&u);
            assert_orthonormal(&vt.t().to_owned());
            assert!((&singular - &direct).iter().all(|gap| gap.abs() < 1e-12), "{singular} {direct}");
        }
    }

    /// What is read off is a decomposition, with complete vectors where rows or columns are empty.
    #[test]
    fn a_matrix_of_single_entries_is_its_own_decomposition() {
        let mut a = Array2::<f64>::zeros((5, 4));
        (a[[3, 0]], a[[0, 2]], a[[4, 1]]) = (-2.0, 0.5, 3.0);
        let even = -1.5 * Array2::<f64>::eye(3);
        for a in [a.clone(), a.reversed_axes(), Array2::zeros((3, 3)), even] {
            let (u, singular, vt) =
                svd_of_single_entries(a.view(), true, true).expect("single entries");
            let (u, vt) = (u.expect("left vectors"), vt.expect("right vectors"));
            assert_eq!((&u * &singular).dot(&vt), a);
            assert_orthonormal(&u);
            assert_orthonormal(&vt.t().to_owned());
            assert!(singular.windows(2).into_iter().all(|pair| pair[0] >= pair[1]), "{singular}");
        }
        for beside in [array![[1.0, 0.1], [0.0, 2.0]], array![[1.0, 0.0], [0.1, 0.0]]] {
            assert!(svd_of_single_entries(beside.view(), true, true).is_none());
        }
        let below = array![[2.0, 0.0], [0.1, 1.0]];
        assert!(eigh_of_diagonal(below.view(), Side::Lower).is_none());
        let (values, vectors) = eigh_of_diagonal(below.view(), Side::Upper).expect("a diagonal");
        assert_eq!((values, vectors), (array![1.0, 2.0], array![[0.0, 1.0], [1.0, 0.0]]));
    }

    /// `A = V·diag(λ)·Vᵀ` with the eigenvalues ascending, so equal ones stand together, which the
    /// callers that look for a repeated one rely on.
    #[test]
    fn an_eigendecomposition_gives_the_matrix_back_in_ascending_order() {
        for n in [0, 1, 2, 3, 9, 36] {
            let a = symmetric(n, 7);
            for side in [Side::Lower, Side::Upper] {
                let (values, vectors) = a.eigh(side).expect("finite");
                assert!(values.windows(2).into_iter().all(|pair| pair[0] <= pair[1]), "{values}");
                assert_orthonormal(&vectors);
                assert!(largest(&((&vectors * &values).dot(&vectors.t()) - &a)) < 1e-13);
                let alone = a.eigenvalues(side).expect("finite");
                assert!((&alone - &values).iter().all(|gap| gap.abs() < 1e-13), "{alone} {values}");
            }
        }
        let broken = array![[1.0, 0.0], [f64::NAN, 1.0]];
        assert!(matches!(
            broken.eigh(Side::Lower),
            Err(FaerLinalgError::SelfAdjointEigenNonFiniteInput { .. })
        ));
        assert!(Array2::<f64>::zeros((2, 3)).eigh(Side::Lower).is_err());
    }

    /// The spectrum of `2ᵏ·A` is `2ᵏ` times that of `A`, to the last bit, also where the squares of
    /// the entries underflow, and the triangle that is not named has no part in it. A penalty
    /// `DᵀD` of second differences keeps its null pair at every scale.
    #[test]
    fn a_spectrum_is_relative_to_the_size_of_its_matrix() {
        let n = 12;
        let difference = Array2::from_shape_fn((n - 2, n), |(i, j)| match j as isize - i as isize {
            0 | 2 => 1.0,
            1 => -2.0,
            _ => 0.0,
        });
        let penalty = difference.t().dot(&difference);
        let (reference, _) = penalty.eigh(Side::Lower).expect("penalty");
        let band = symmetric_spectrum_rounding_band(reference.as_slice().expect("contiguous"));
        assert_eq!(reference.iter().filter(|value| value.abs() <= band).count(), 2, "{reference}");
        for exponent in [-900, -52, 40] {
            let scale = 2.0_f64.powi(exponent);
            for (side, unread) in [(Side::Lower, [0, n - 1]), (Side::Upper, [n - 1, 0])] {
                let mut scaled = &penalty * scale;
                scaled[unread] = 1.0e10;
                let (values, _) = scaled.eigh(side).expect("scaled penalty");
                assert_eq!(values / scale, reference, "2^{exponent}");
            }
        }
        let quantum = f64::from_bits(1);
        let subnormal = array![[3.0e-313, 0.0], [0.0, -quantum]];
        assert_eq!(subnormal.eigh(Side::Lower).expect("subnormal").0, array![-quantum, 3.0e-313]);
    }

    /// The bits of an eigendecomposition follow the degree faer splits it at, which is therefore
    /// one constant for every pool (#2627). A neighbouring degree gives other bits, so faer does
    /// read it.
    #[test]
    fn the_bits_of_an_eigendecomposition_do_not_follow_the_pool() {
        let n = 1500;
        let mut a = symmetric(n, 0x2627);
        // With its largest entry in `[½, 1)`, the matrix is decomposed as it stands.
        a[[0, 0]] = 0.75;
        let by_rows = FaerArrayView::new(&a);
        let a = by_rows.as_ref().transpose();
        let bits = |(values, vectors): (Diag<f64>, Mat<f64>)| {
            (diag_to_array(values.as_ref()), mat_to_array(vectors.as_ref()))
        };
        let on_a_pool_of = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("pool");
            bits(pool.install(|| self_adjoint_evd(a, Side::Lower)).expect("EVD"))
        };
        let alone = on_a_pool_of(1);
        assert!(alone == on_a_pool_of(4) && alone == on_a_pool_of(24));
        for (degree, same) in [(EVD_DEPLOYMENT_DEGREE, true), (EVD_DEPLOYMENT_DEGREE - 2, false)] {
            let mut vectors = Mat::<f64>::zeros(n, n);
            let values = lower_triangle_evd(a, Some(vectors.as_mut()), Par::rayon(degree));
            assert_eq!(bits((values.expect("EVD"), vectors)) == alone, same, "degree {degree}");
        }
    }

    /// A factor exists at any scale of the matrix and of its pivots, and only where every pivot is
    /// told from zero.
    #[test]
    fn a_definite_matrix_has_a_factor_and_a_singular_one_has_none() {
        for definite in [
            array![[1.0e-16]],
            array![[1.0, 0.0], [0.0, 1.0e-13]],
            array![[4.0, 2.0], [2.0, 3.0]],
        ] {
            let lower = definite_cholesky(&definite).expect("definite").lower_triangular();
            let gap = lower.dot(&lower.t()) - &definite;
            assert!(largest(&gap) <= 1.0e-15 * definite[[0, 0]]);
        }
        // The points (i, 0.1·i) span one direction: the second pivot is rounding.
        let line = Array2::from_shape_fn((7, 2), |(i, j)| i as f64 * [1.0, 0.1][j]);
        for refused in [
            array![[0.0]],
            array![[1.0, 2.0], [2.0, 1.0]],
            array![[1.0, 0.0], [f64::NAN, 1.0]],
            line.t().dot(&line),
        ] {
            assert!(definite_cholesky(&refused).is_none(), "{refused}");
        }
    }

    /// `(A + ΔA)·x̂ = b` with `|ΔA| ≤ γ_{3n}·|L||U|`, where partial pivoting keeps `|l| ≤ 1` and
    /// `|u| ≤ 2^{n−1}·max|a|`. The zero in the first place forces an exchange of rows.
    #[test]
    fn an_lu_solve_stays_within_its_backward_error() {
        let a = array![[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]];
        let b = array![[-1.0], [-1.0], [6.0]];
        let lu = FaerLu::new(FaerArrayView::new(&a).as_ref()).expect("nonsingular");
        let x = mat_to_array(lu.solve(FaerArrayView::new(&b).as_ref()).as_ref());
        let size: f64 = x.iter().map(|x| x.abs()).sum();
        assert!(largest(&(a.dot(&x) - &b)) <= accumulation_growth(9) * 3.0 * 4.0 * 3.0 * size, "{x}");
        assert!(largest(&(&x - &array![[1.0], [-2.0], [3.0]])) <= 1e-12, "{x}");
        let singular = array![[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(FaerLu::new(FaerArrayView::new(&singular).as_ref()).err(), Some(1));
    }

    /// #2901: `[[0, 1], [1, 0]]` has no pivot on its diagonal and the eigenvalues ±1.
    #[test]
    fn the_inertia_counts_a_pivot_block_by_its_eigenvalues() {
        for (a, counts, smallest) in [
            (array![[0.0, 1.0], [1.0, 0.0]], (1, 0, 1), -1.0),
            (array![[3.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 0.0]], (1, 1, 1), -2.0),
        ] {
            let inertia = factorize_signed_symmetric(&a).expect("finite").inertia();
            assert_eq!((inertia.negative, inertia.zero, inertia.positive), counts, "{inertia:?}");
            assert!((inertia.smallest_pivot - smallest).abs() <= 4.0 * f64::EPSILON, "{inertia:?}");
        }
    }

    /// The rank counts the trailing blocks of `R` above the backward error of the factorization
    /// (#4045), so `diag(1, s)` loses its second column where `s` meets that error and the
    /// Hilbert matrix of condition 1.5e10 loses none. The null space of `Aᵀ` has the rest.
    #[test]
    fn a_pivoted_qr_tells_the_rank_from_rounding() {
        let band = householder_qr_backward_band(6, 2, 1.0);
        let diagonal = |small: f64| {
            let mut a = Array2::<f64>::zeros((6, 2));
            (a[[0, 0]], a[[1, 1]]) = (1.0, small);
            a
        };
        for (a, expected) in [
            (Array2::zeros((5, 3)), 0),
            (Array2::zeros((3, 3)), 0),
            (array![[1.0, 0.0, 2.0], [0.0, 0.0, 1.0], [3.0, 0.0, 0.5], [1.0, 0.0, -1.0]], 2),
            (diagonal(10.0 * band), 2),
            (diagonal(0.1 * band), 1),
            (Array2::from_shape_fn((8, 8), |(i, j)| 1.0 / (i + j + 1) as f64), 8),
        ] {
            assert_eq!(rrqr_with_permutation(&a).expect("finite").rank, expected, "{a}");
            let (null, rank) = rrqr_nullspace_basis(&a).expect("finite");
            assert_eq!((rank, null.dim()), (expected, (a.nrows(), a.nrows() - expected)));
            assert_orthonormal(&null);
            assert!(largest(&a.t().dot(&null)) < 1e-10, "{a}");
        }
        let (null, rank) = rrqr_nullspace_basis_with_cutoff(&diagonal(1e-3), 1e-2).expect("finite");
        assert_eq!((rank, null.ncols()), (1, 5));
        // Beyond `γ < 1` there is no bound on the error, and no rank is told from zero.
        assert!(householder_qr_backward_band(1 << 40, 1 << 20, 1.0).is_infinite());

        let broken = array![[1.0, 0.0], [0.0, f64::NAN]];
        assert!(rrqr_with_permutation(&broken).is_err() && rrqr_nullspace_basis(&broken).is_err());
        assert!(rrqr_with_permutation(&Array2::<f64>::zeros((0, 3))).is_err());
    }

    /// The pivots take the longest column first and a copy of an earlier one last, by which the
    /// callers name the redundant columns, also when they are read from the Gram matrix.
    #[test]
    fn a_pivoted_qr_puts_the_redundant_columns_last() {
        let by_length = array![[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]];
        let pivots = rrqr_with_permutation(&by_length).expect("finite");
        assert_eq!((pivots.rank, pivots.column_permutation), (2, vec![1, 0]));

        let design = |columns: &[fn(f64) -> f64]| {
            Array2::from_shape_fn((48, columns.len()), |(i, j)| columns[j](i as f64 / 23.5 - 1.0))
        };
        let aliased = design(&[|_| 1.0, |x| x, |x| x, |x| x * x]);
        let tall = rrqr_with_permutation(&aliased).expect("finite");
        let gram = rrqr_from_gram_with_permutation(&fast_ata(&aliased), 48).expect("finite");
        assert_eq!(tall.rank, 3);
        for order in [tall.column_permutation, gram.column_permutation] {
            assert!(order[3] == 1 || order[3] == 2, "{order:?}");
        }
        let full = design(&[|_| 1.0, |x| x, |x| x * x, |x| x * x * x, |x| (3.0 * x).sin()]);
        let gram = rrqr_from_gram_with_permutation(&fast_ata(&full), 48).expect("finite");
        assert_eq!(gram.rank, 5);
    }

    /// Two equal columns share their coefficient, and a row of weight `1e12` leaves the fit of the
    /// light rows its digits, wherever it stands.
    #[test]
    fn the_shortest_least_squares_solution_keeps_the_light_rows() {
        let light = array![
            [1.0, 1.0, 0.0, 2.0],
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, 2.0, 0.5],
            [1.0, 1.0, 3.0, 3.0],
        ];
        let expected = array![1.5, 1.5, -2.0, 0.25];
        for (at, tie) in [(1, 0), (0, 4)] {
            let mut a = Array2::<f64>::zeros((5, 4));
            let mut b = Array1::<f64>::zeros(5);
            a.slice_mut(s![at..at + 4, ..]).assign(&light);
            b.slice_mut(s![at..at + 4]).assign(&light.dot(&expected));
            // `x_2 + 8 x_3 = 0` holds for the expected solution, so its weight changes nothing.
            a[[tie, 2]] = 1e12;
            a[[tie, 3]] = 8e12;
            let fit = shortest_least_squares(&a, &b, &Array1::ones(4), &RowRounding::of_lengths(&a))
                .expect("a finite system");
            assert_eq!(fit.range.ncols(), 3, "heavy row {tie}");
            let gap = &fit.solution - &expected;
            assert!(gap.iter().all(|gap| gap.abs() < 1e-12), "{} {tie}", fit.solution);
            assert_orthonormal(&fit.range);
            for ((row, j), value) in fit.range.dot(&fit.factor).indexed_iter() {
                let wanted = a[[row, fit.order[j]]];
                let size = if row == tie { 1e13 } else { 1.0 };
                assert!((value - wanted).abs() < 1e-13 * size, "{value} for {wanted} in row {row}");
            }
        }
    }

    /// Three rows span a plane and leave rounding across it. The row that alone sees that direction is
    /// far shorter than the rounding, and decides about it all the same.
    #[test]
    fn a_direction_counts_however_weak_its_only_row_is() {
        let (one, two) = (array![1.0_f64, 2.0, -1.0], array![0.3_f64, -0.7, 0.2]);
        let both = &one * 0.6 - &two * 1.3;
        let across = array![
            one[1] * two[2] - one[2] * two[1],
            one[2] * two[0] - one[0] * two[2],
            one[0] * two[1] - one[1] * two[0]
        ];
        // `|det|` of the three rows in their plane, from the areas of the pairs.
        let plane = across.dot(&across).sqrt() * (1.0_f64 + 0.6 * 0.6 + 1.3 * 1.3).sqrt();
        let expected = array![1.5, -2.0, 0.25];
        for weight in [1e-10_f64, 1e-20, 1e-100] {
            let weak = array![0.2_f64, 0.5, 1.0] * weight;
            let mut a = Array2::<f64>::zeros((4, 3));
            for (mut row, of) in a.rows_mut().into_iter().zip([&weak, &one, &both, &two]) {
                row.assign(of);
            }
            let own = RowRounding::of_lengths(&a);
            let fit = shortest_least_squares(&a, &a.dot(&expected), &Array1::ones(3), &own)
                .expect("a finite system");
            assert_eq!(fit.range.ncols(), 3, "weight {weight:e}");
            assert_orthonormal(&fit.range);
            let gap = &fit.solution - &expected;
            assert!(gap.iter().all(|gap| gap.abs() < 1e-12), "{} at {weight:e}", fit.solution);
            let found = fit.factor.diag().product().abs();
            let exact = plane * weak.dot(&across).abs() / across.dot(&across).sqrt();
            assert!((found / exact - 1.0).abs() < 1e-9, "{found:e} for {exact:e}");
        }
    }

    #[test]
    fn a_binary_exponent_is_the_floor_of_the_logarithm() {
        for exponent in -1074..=1023 {
            let power = f64::from(exponent).exp2();
            assert_eq!(binary_exponent(power), exponent);
            if exponent > -1074 {
                assert_eq!(binary_exponent(-1.5 * power), exponent);
            }
        }
        assert_eq!(binary_exponent(f64::MAX), 1023);
    }

    /// `R` of `2ᵏ·A` is `2ᵏ` times that of `A` to the last bit, with and without pivoting, from
    /// where the squares of the entries underflow to where they overflow. At −600 the factor that
    /// brings the matrix to [`HOUSEHOLDER_BINADE`] is itself no double and goes on in two steps.
    #[test]
    fn a_triangular_factor_is_relative_to_the_size_of_its_matrix() {
        let a = Mat::<f64>::from_fn(300, 24, |i, j| {
            let x = i as f64 / 299.0 - j as f64 / 23.0;
            0.1 * (-(24.0 * x).powi(2)).exp() + 0.01 * ((i * (j + 2)) as f64).cos()
        });
        let scaled = |a: MatRef<'_, f64>, exponent| {
            let mut a = a.to_owned();
            scale_by_power_of_two(a.as_mut(), exponent);
            a
        };
        let (plain, pivoted) = (HouseholderQr::new(a.as_ref()), ColumnPivotedQr::new(a.as_ref()));
        for exponent in [-600, -40, 3, 40, 600, 900] {
            let of = scaled(a.as_ref(), exponent);
            let (r, turned) = (HouseholderQr::new(of.as_ref()), ColumnPivotedQr::new(of.as_ref()));
            assert!(scaled(r.r(), -exponent) == plain.r, "2^{exponent}");
            assert!(scaled(turned.thin_r(), -exponent) == pivoted.r, "2^{exponent}, pivoted");
            assert_eq!(turned.forward, pivoted.forward);
        }
        let rows = mat_to_array(a.as_ref());
        let (q, r) = rows.qr().expect("finite");
        assert_orthonormal(&q);
        assert!(largest(&(q.dot(&r) - &rows)) < 1e-14);
        // Stored by rows, a column is not contiguous and faer squares its norm, which is many times
        // the largest entry here and stays finite.
        let long = Array2::from_shape_fn((300, 40), |(i, j)| 1.0 + (0.7 * (i * (j + 1)) as f64).sin());
        let gram = long.t().dot(&long);
        let r = householder_r(long);
        assert!((r.t().dot(&r) - &gram).iter().all(|gap| gap.abs() <= 1e-12 * largest(&gram)));
        for mut without_a_size in [Mat::<f64>::zeros(4, 3), Mat::<f64>::full(4, 3, f64::NAN)] {
            assert_eq!(scale_for_householder(without_a_size.as_mut()), 0);
        }
    }

    /// While several fits share the pool, a product is sequential on every thread, and no longer
    /// once they are done, whether they return or panic (#2074).
    #[test]
    fn a_product_stays_sequential_beside_other_fits() {
        let elsewhere = || std::thread::spawn(pool_parallelism).join().expect("degree");
        with_faer_sequential(|| {
            with_faer_sequential(|| assert_eq!(elsewhere(), Par::Seq));
            assert_eq!(elsewhere(), Par::Seq);
        });
        assert!(catch_unwind(|| with_faer_sequential(|| -> () { panic!("a fit that fails") })).is_err());
        assert_ne!(elsewhere(), Par::Seq);

        assert_eq!(with_nested_parallel(pool_parallelism), Par::Seq);
        assert_ne!(pool_parallelism(), Par::Seq);
    }
}

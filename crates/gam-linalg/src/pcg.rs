//! The preconditioned conjugate-gradient (PCG) recurrence for one right-hand side.
//!
//! The callers of `pcg_core` are the CPU SPD solvers in `linalg::utils`, which
//! refresh the residual every [`PCG_RESIDUAL_REFRESH_PERIOD`] iterations and
//! record diagnostics: `solve_spd_pcg_with_info_into` rejects every stop other
//! than `Converged`, and `solve_spd_pcg_bounded_into` also returns the iterate an
//! iteration budget or a breakdown left.
//!
//! ## Numerics
//!
//! The inner products `rᵀz` and `pᵀAp` are accumulated **serially** (a plain
//! sequential fold). This is deliberate: it makes every iterate bit-identical
//! regardless of the host's thread count. The *elementwise* O(p) vector updates
//! (preconditioner apply and the fused `p`-axpy) are reduction-free and therefore
//! parallelized over the coefficient dimension without perturbing the result,
//! preserving the CPU solver's large-`p` parallelism.

use ndarray::{Array1, ArrayView1, ArrayViewMut1, Zip};
use rayon::prelude::*;

/// The smallest relative residual a `rows`-dimensional CG recurrence can resolve.
///
/// The residual is a `rows`-term accumulation, so two residuals that differ by
/// less than `γ_rows` relative to the right-hand side differ by arithmetic, not
/// by progress. A requested relative tolerance below this band is raised to it;
/// the band belongs to the arithmetic, never to the caller's problem.
fn attainable_relative_residual(rows: usize) -> f64 {
    crate::roundoff::accumulation_growth(rows)
}

/// Iterations between the SPD solve's residual refreshes `r ← rhs − A x`
/// (`linalg::utils::solve_spd_pcg_with_info_into`). Each refresh is one extra
/// operator product.
pub const PCG_RESIDUAL_REFRESH_PERIOD: usize = 32;

/// Operator products a refreshed SPD solve spends on `iterations` CG
/// iterations: one per iteration plus one per residual refresh.
pub fn pcg_products(iterations: usize) -> usize {
    iterations.saturating_add(iterations / PCG_RESIDUAL_REFRESH_PERIOD)
}

/// Iterations after which preconditioned CG from `x₀ = 0` has reached
/// `‖r_k‖₂ ≤ max(rel_tol, γ_rows)·‖rhs‖₂` in exact arithmetic, the stop test of
/// `pcg_core`.
///
/// `condition` bounds `κ = λ_max/λ_min` of the preconditioned operator
/// `P = M^{-½} A M^{-½}`, and `preconditioner_condition` is `max M / min M` of
/// the diagonal preconditioner. With `ρ = (√κ − 1)/(√κ + 1)` the Chebyshev bound
/// gives `‖e_k‖_P ≤ 2ρᵏ‖e₀‖_P` for the preconditioned error. The preconditioned
/// residual `r̂ = M^{-½} r = P ê` satisfies `λ_min‖ê‖²_P ≤ ‖r̂‖² ≤ λ_max‖ê‖²_P`,
/// so `‖r̂_k‖/‖r̂₀‖ ≤ 2√κ·ρᵏ`, and returning to the unpreconditioned residual
/// costs `√(max M / min M)` more. The target is therefore met once
/// `2√(κ·κ_M)·ρᵏ ≤ η`, at
/// `k = ⌈ln(2√(κ·κ_M)/η) / ln((√κ + 1)/(√κ − 1))⌉ ≤ ⌈½√κ·ln(2√(κ·κ_M)/η)⌉`.
///
/// Finite-precision CG can overrun this count at large `κ`, so a caller that
/// spends the bound as a budget must accept the iterate it reaches. `None` when
/// a condition number is not finite and at least one, or the tolerance is not
/// finite and positive.
pub fn pcg_iteration_bound(
    condition: f64,
    preconditioner_condition: f64,
    rel_tol: f64,
    rows: usize,
) -> Option<usize> {
    if !(condition.is_finite() && condition >= 1.0)
        || !(preconditioner_condition.is_finite() && preconditioner_condition >= 1.0)
        || !(rel_tol.is_finite() && rel_tol > 0.0)
    {
        return None;
    }
    let target = rel_tol.max(attainable_relative_residual(rows));
    let amplification = 2.0 * (condition * preconditioner_condition).sqrt();
    if amplification <= target {
        return Some(1);
    }
    // ln((√κ + 1)/(√κ − 1)) = ln(1 + 2/(√κ − 1)). It is infinite at κ = 1, where
    // `P` is a multiple of the identity and the first iteration is exact.
    let contraction = (2.0 / (condition.sqrt() - 1.0)).ln_1p();
    let iterations = ((amplification / target).ln() / contraction).ceil();
    if !iterations.is_finite() {
        return None;
    }
    Some((iterations as usize).max(1))
}

/// Work of the two routes for one symmetric positive-definite solve, in flops.
///
/// The dense route assembles the `p × p` matrix once (`build`) and factors it
/// (`p³/3`). The matrix-free route runs preconditioned CG, one operator product
/// (`apply`) per iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseRouteWork {
    /// Flops to assemble the dense matrix once.
    pub build: u64,
    /// Flops of one operator product.
    pub apply: u64,
}

impl DenseRouteWork {
    /// What preconditioned CG may spend against the dense route.
    ///
    /// A matrix whose dense storage exceeds the memory governor's
    /// single-materialization cap has no dense route, so CG is the only solve.
    /// Otherwise the dense route costs `(build + p³/3) / apply` operator
    /// products, and CG is worth taking only when it needs fewer.
    pub fn pcg_attempt(&self, p: usize) -> PcgAttempt {
        self.pcg_attempt_under_cap(
            p,
            gam_runtime::resource::MemoryGovernor::global().single_materialization_cap_bytes(),
        )
    }

    /// [`Self::pcg_attempt`] against an explicit materialization cap.
    pub fn pcg_attempt_under_cap(&self, p: usize, cap_bytes: usize) -> PcgAttempt {
        let p = p as u128;
        let dense_bytes = p
            .saturating_mul(p)
            .saturating_mul(std::mem::size_of::<f64>() as u128);
        if dense_bytes > cap_bytes as u128 {
            return PcgAttempt::Only;
        }
        let factor = p.saturating_mul(p).saturating_mul(p) / 3;
        let dense_work = (self.build as u128).saturating_add(factor);
        let products = dense_work.checked_div(self.apply as u128).unwrap_or(u128::MAX);
        PcgAttempt::Budgeted {
            products: usize::try_from(products).unwrap_or(usize::MAX),
        }
    }
}

/// How a solve may use preconditioned CG ([`DenseRouteWork::pcg_attempt`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcgAttempt {
    /// The dense matrix exceeds the materialization cap, so CG is the only solve.
    Only,
    /// A dense route exists and costs `products` operator products.
    Budgeted {
        /// `(build + p³/3) / apply`, the dense route's cost in products.
        products: usize,
    },
}

/// Per-iteration trace of the PCG recurrence, sufficient to reconstruct the
/// Lanczos tridiagonal and hence Ritz-based condition estimates. Populated only
/// when the caller requests diagnostics.
#[derive(Debug, Clone)]
pub struct PcgDiagnostics {
    pub residuals: Vec<f64>,
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
}

impl PcgDiagnostics {
    fn new(initial_residual_norm: f64) -> Self {
        Self {
            residuals: vec![initial_residual_norm],
            alpha: Vec::new(),
            beta: Vec::new(),
        }
    }

    fn push_iteration(&mut self, alpha: f64, beta: Option<f64>, residual_norm: f64) {
        self.alpha.push(alpha);
        if let Some(beta) = beta {
            self.beta.push(beta);
        }
        self.residuals.push(residual_norm);
    }
}

/// Why the core stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcgStop {
    /// `‖r‖ ≤ tol`; the recorded iterate is the converged solution.
    Converged,
    /// Hit `max_iters` without reaching tolerance.
    MaxIters,
    /// Lost SPD or hit a non-finite scalar (e.g. `pᵀAp ≤ 0`, non-finite
    /// `alpha`/`beta`, a non-positive `rᵀz`, or a mismatched matvec length).
    /// The iterate written so far is the last numerically valid one; the caller
    /// decides what a breakdown means for its solve.
    Breakdown,
    /// The preconditioner diagonal contained a non-positive or non-finite entry,
    /// violating the SPD-PCG contract (`M ≻ 0`). Detected before any iteration;
    /// the solution buffer is untouched (left at the zero initial guess).
    BadPreconditioner,
}

/// Result of a `pcg_core` run. The solution is written into the caller's
/// buffer; this carries the metadata about how the run terminated.
#[derive(Debug, Clone)]
pub struct PcgCoreResult {
    pub stop: PcgStop,
    pub iterations: usize,
    pub rhs_norm: f64,
    pub final_residual_norm: f64,
    pub diagnostics: Option<PcgDiagnostics>,
}

/// Strict sequential inner product. A plain left-to-right fold so the result is
/// independent of thread count and SIMD width — see the module-level numerics
/// note. This is the bit-reproducible reduction used by the main solve.
#[inline]
fn serial_dot(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// The shared preconditioned conjugate-gradient recurrence.
///
/// Solves `A x = rhs` for SPD `A`, accessed only through `apply(v, out)` which
/// must set `out <- A v`. The initial guess is `x = 0`. Convergence target is
/// `‖r‖ ≤ max(rel_tol, γ_p) · ‖rhs‖`: a textbook RELATIVE residual criterion,
/// with the relative target raised to the residual's own rounding band `γ_p`
/// (see `attainable_relative_residual`) so it never chases progress the
/// arithmetic cannot show. A zero rhs has the exact solution `x = 0`.
/// Inexact-Newton callers (e.g. Eisenstat–Walker forcing for the joint
/// PIRLS solver) rely on this relative contract: the historical
/// `max(‖rhs‖, 1)` factor silently inflated the threshold to an absolute
/// `rel_tol` whenever `‖rhs‖ < 1`, so a request like `η = 0.1` on a
/// sub-unit gradient produced an effective relative residual far above
/// `η` and trapped the outer Newton loop in a fixed-point oscillation.
///
/// * `precond_diag` — diagonal Jacobi preconditioner `M`; pass all-ones for an
///   unpreconditioned solve. A non-positive or non-finite entry, or one whose
///   reciprocal overflows, is a contract violation reported as
///   [`PcgStop::BadPreconditioner`].
/// * `refresh_period` — recompute `r ← rhs − A x` every `refresh_period`
///   iterations to shed accumulated round-off; `0` disables refresh entirely.
/// * `record_diagnostics` — when `true`, populate [`PcgCoreResult::diagnostics`]
///   with the per-iteration `alpha`/`beta`/residual trace.
///
/// The solution iterate is written into `solution` (which must have the same
/// length as `rhs`). On [`PcgStop::Converged`]/[`PcgStop::MaxIters`]/
/// [`PcgStop::Breakdown`] it holds the last valid iterate; on
/// [`PcgStop::BadPreconditioner`] it is left as the zero initial guess.
pub(crate) fn pcg_core<F>(
    mut apply: F,
    rhs: &ArrayView1<f64>,
    precond_diag: &ArrayView1<f64>,
    rel_tol: f64,
    max_iters: usize,
    refresh_period: usize,
    record_diagnostics: bool,
    solution: &mut ArrayViewMut1<f64>,
) -> PcgCoreResult
where
    F: FnMut(&Array1<f64>, &mut Array1<f64>),
{
    let p = rhs.len();
    let rhs_norm = serial_dot(rhs, rhs).sqrt();

    solution.fill(0.0);
    let mut diagnostics = record_diagnostics.then(|| PcgDiagnostics::new(rhs_norm));
    if precond_diag.len() != p || solution.len() != p {
        return PcgCoreResult {
            stop: PcgStop::Breakdown,
            iterations: 0,
            rhs_norm,
            final_residual_norm: rhs_norm,
            diagnostics,
        };
    }

    let mut x = Array1::<f64>::zeros(p);

    if !rhs_norm.is_finite() {
        return PcgCoreResult {
            stop: PcgStop::Breakdown,
            iterations: 0,
            rhs_norm,
            final_residual_norm: rhs_norm,
            diagnostics,
        };
    }
    if rhs_norm == 0.0 {
        return PcgCoreResult {
            stop: PcgStop::Converged,
            iterations: 0,
            rhs_norm: 0.0,
            final_residual_norm: 0.0,
            diagnostics,
        };
    }

    // Textbook PCG relative-residual criterion: ‖r‖ ≤ rel_tol · ‖rhs‖, with the
    // relative target no tighter than the residual's rounding band (the
    // early-exit above handles rhs_norm == 0).
    let tol = rel_tol.max(attainable_relative_residual(p)) * rhs_norm;

    // Precompute reciprocal preconditioner once: z = inv_m * r per iteration.
    // SPD-PCG requires M ≻ 0; a non-positive/non-finite entry is a contract
    // violation surfaced as BadPreconditioner rather than silently abs()-ed.
    let mut inv_m = Array1::<f64>::zeros(p);
    let mut bad_diag = false;
    for (slot, &m) in inv_m.iter_mut().zip(precond_diag.iter()) {
        if !m.is_finite() || m <= 0.0 {
            bad_diag = true;
            break;
        }
        *slot = 1.0 / m;
        if !slot.is_finite() {
            bad_diag = true;
            break;
        }
    }
    if bad_diag {
        return PcgCoreResult {
            stop: PcgStop::BadPreconditioner,
            iterations: 0,
            rhs_norm,
            final_residual_norm: rhs_norm,
            diagnostics,
        };
    }

    let mut r = rhs.to_owned();
    let mut z = Array1::<f64>::zeros(p);
    Zip::from(&mut z)
        .and(&r)
        .and(&inv_m)
        .par_for_each(|zi, &ri, &im| {
            *zi = ri * im;
        });
    let mut p_dir = z.clone();
    let mut rz_old = serial_dot(&r.view(), &z.view());
    if !rz_old.is_finite() || rz_old <= 0.0 {
        return PcgCoreResult {
            stop: PcgStop::Breakdown,
            iterations: 0,
            rhs_norm,
            final_residual_norm: rhs_norm,
            diagnostics,
        };
    }

    let mut ap = Array1::<f64>::zeros(p);
    let mut last_r_norm = rhs_norm;

    for iter in 0..max_iters {
        apply(&p_dir, &mut ap);
        if ap.len() != p {
            return PcgCoreResult {
                stop: PcgStop::Breakdown,
                iterations: iter,
                rhs_norm,
                final_residual_norm: last_r_norm,
                diagnostics,
            };
        }
        let denom = serial_dot(&p_dir.view(), &ap.view());
        if !denom.is_finite() || denom <= 0.0 {
            return PcgCoreResult {
                stop: PcgStop::Breakdown,
                iterations: iter,
                rhs_norm,
                final_residual_norm: last_r_norm,
                diagnostics,
            };
        }
        let alpha = rz_old / denom;
        if !alpha.is_finite() {
            return PcgCoreResult {
                stop: PcgStop::Breakdown,
                iterations: iter,
                rhs_norm,
                final_residual_norm: last_r_norm,
                diagnostics,
            };
        }
        x.scaled_add(alpha, &p_dir);
        solution.assign(&x);
        r.scaled_add(-alpha, &ap);
        if refresh_period != 0 && (iter + 1) % refresh_period == 0 {
            // Periodic residual refresh: r <- rhs - A x. Reuse `ap` as scratch
            // for A x to avoid an extra allocation.
            apply(&x, &mut ap);
            if ap.len() != p {
                return PcgCoreResult {
                    stop: PcgStop::Breakdown,
                    iterations: iter + 1,
                    rhs_norm,
                    final_residual_norm: last_r_norm,
                    diagnostics,
                };
            }
            r.assign(rhs);
            r.scaled_add(-1.0, &ap);
        }
        let r_norm = serial_dot(&r.view(), &r.view()).sqrt();
        last_r_norm = r_norm;
        if r_norm.is_finite() && r_norm <= tol {
            if let Some(d) = diagnostics.as_mut() {
                d.push_iteration(alpha, None, r_norm);
            }
            return PcgCoreResult {
                stop: PcgStop::Converged,
                iterations: iter + 1,
                rhs_norm,
                final_residual_norm: r_norm,
                diagnostics,
            };
        }
        Zip::from(&mut z)
            .and(&r)
            .and(&inv_m)
            .par_for_each(|zi, &ri, &im| {
                *zi = ri * im;
            });
        let rz_new = serial_dot(&r.view(), &z.view());
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return PcgCoreResult {
                stop: PcgStop::Breakdown,
                iterations: iter + 1,
                rhs_norm,
                final_residual_norm: r_norm,
                diagnostics,
            };
        }
        let beta = rz_new / rz_old;
        if !beta.is_finite() {
            return PcgCoreResult {
                stop: PcgStop::Breakdown,
                iterations: iter + 1,
                rhs_norm,
                final_residual_norm: r_norm,
                diagnostics,
            };
        }
        if let Some(d) = diagnostics.as_mut() {
            d.push_iteration(alpha, Some(beta), r_norm);
        }
        // p <- z + beta * p (fused, SIMD-friendly via ndarray::Zip; parallel
        // over the coefficient dimension at large-scale p).
        Zip::from(&mut p_dir).and(&z).par_for_each(|pi, &zi| {
            *pi = zi + beta * *pi;
        });
        rz_old = rz_new;
    }

    PcgCoreResult {
        stop: PcgStop::MaxIters,
        iterations: max_iters,
        rhs_norm,
        final_residual_norm: last_r_norm,
        diagnostics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// `serial_dot` is byte-for-byte a strict left-to-right fold. This pins the
    /// main-solve contract: the inner products must not perturb a single bit.
    #[test]
    fn dot_serial_is_bit_identical_to_plain_left_fold() {
        // Use values whose exact fold order is observable: a Kahan-sensitive mix
        // of a large term and many small ones.
        let mut av = vec![1e16, 1.0];
        let mut bv = vec![1.0, 1.0];
        for k in 0..4096 {
            av.push(1.0);
            bv.push(((k as f64).sin()).abs() + 1e-3);
        }
        let a = Array1::from(av);
        let b = Array1::from(bv);
        // Independent strict left-to-right reference.
        let mut reference = 0.0_f64;
        for (x, y) in a.iter().zip(b.iter()) {
            reference += x * y;
        }
        let got = serial_dot(&a.view(), &b.view());
        assert_eq!(
            got.to_bits(),
            reference.to_bits(),
            "serial_dot must be bit-identical to the plain left fold"
        );
    }

    #[test]
    fn pcg_core_matches_known_spd_solve() {
        // A x = b with SPD A; compare against the closed-form solution.
        let a = array![[4.0, 1.0], [1.0, 3.0]];
        let b = array![1.0, 2.0];
        // Exact: x = A^{-1} b = (1/11)[1, 7] = [0.0909..., 0.6363...].
        let precond = array![4.0, 3.0];
        let mut x = Array1::<f64>::zeros(2);
        let result = pcg_core(
            |v: &Array1<f64>, out: &mut Array1<f64>| {
                let prod = a.dot(v);
                out.assign(&prod);
            },
            &b.view(),
            &precond.view(),
            1e-12,
            20,
            32,
            true,
            &mut x.view_mut(),
        );
        assert_eq!(result.stop, PcgStop::Converged);
        assert!((x[0] - 0.0909090909).abs() < 1e-9, "x0={}", x[0]);
        assert!((x[1] - 0.6363636363).abs() < 1e-9, "x1={}", x[1]);
        let d = result.diagnostics.expect("diagnostics recorded");
        assert!(!d.alpha.is_empty());
    }

    #[test]
    fn pcg_core_unpreconditioned_diagonal_one_iteration() {
        // Unpreconditioned (precond=1) on diagonal A converges in one step.
        let p = 8;
        let diag: Vec<f64> = (0..p).map(|i| 1.0 + i as f64).collect();
        let b: Vec<f64> = (0..p).map(|i| (i as f64) + 0.5).collect();
        let b = Array1::from_vec(b);
        let ones = Array1::<f64>::ones(p);
        let diag_clone = diag.clone();
        let mut w = Array1::<f64>::zeros(p);
        let result = pcg_core(
            |v: &Array1<f64>, out: &mut Array1<f64>| {
                for i in 0..p {
                    out[i] = diag_clone[i] * v[i];
                }
            },
            &b.view(),
            &ones.view(),
            1e-12,
            p,
            0,
            false,
            &mut w.view_mut(),
        );
        assert_eq!(result.stop, PcgStop::Converged);
        assert!(result.diagnostics.is_none());
        for i in 0..p {
            let expected = b[i] / diag[i];
            assert!((w[i] - expected).abs() < 1e-10, "w[{i}]={}", w[i]);
        }
    }

    #[test]
    fn pcg_core_rejects_bad_preconditioner() {
        let a = array![[4.0, 1.0], [1.0, 3.0]];
        let b = array![1.0, 2.0];
        let precond = array![-4.0, 3.0];
        let mut x = Array1::<f64>::zeros(2);
        let result = pcg_core(
            |v: &Array1<f64>, out: &mut Array1<f64>| {
                out.assign(&a.dot(v));
            },
            &b.view(),
            &precond.view(),
            1e-12,
            20,
            32,
            false,
            &mut x.view_mut(),
        );
        assert_eq!(result.stop, PcgStop::BadPreconditioner);
        assert_eq!(x, Array1::<f64>::zeros(2));
    }

    #[test]
    fn pcg_core_rejects_zero_preconditioner_entry() {
        let a = array![[4.0, 1.0], [1.0, 3.0]];
        let b = array![1.0, 2.0];
        let precond = array![4.0, 0.0];
        let mut x = Array1::<f64>::zeros(2);
        let result = pcg_core(
            |v: &Array1<f64>, out: &mut Array1<f64>| {
                out.assign(&a.dot(v));
            },
            &b.view(),
            &precond.view(),
            1e-12,
            20,
            32,
            false,
            &mut x.view_mut(),
        );
        assert_eq!(result.stop, PcgStop::BadPreconditioner);
        assert_eq!(x, Array1::<f64>::zeros(2));
    }

    use ndarray::Array2;

    /// Deterministic sparse SPD test operator: diagonally dominant with a few
    /// off-diagonal couplings, applied per column in a FIXED summation order
    /// (diagonal first, then ascending neighbor index) so the single-RHS and
    /// block applications are bit-identical by construction.
    struct SparseSpd {
        n: usize,
        diag: Vec<f64>,
        neigh: Vec<Vec<(usize, f64)>>,
    }

    impl SparseSpd {
        fn seeded(n: usize, seed: u64) -> Self {
            let mut state = seed.max(1);
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state as f64 / u64::MAX as f64) - 0.5
            };
            let mut neigh: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            for i in 0..n {
                for j in (i + 1)..n {
                    if (i * 31 + j * 17 + (seed as usize)) % 7 == 0 {
                        let v = next();
                        neigh[i].push((j, v));
                        neigh[j].push((i, v));
                    }
                }
            }
            let diag: Vec<f64> = (0..n)
                .map(|i| {
                    let row_abs: f64 = neigh[i].iter().map(|&(_, v)| v.abs()).sum();
                    row_abs + 0.5 + next().abs()
                })
                .collect();
            Self { n, diag, neigh }
        }

        fn apply_column(&self, x: &[f64], out: &mut [f64]) {
            for i in 0..self.n {
                let mut acc = self.diag[i] * x[i];
                for &(j, v) in &self.neigh[i] {
                    acc += v * x[j];
                }
                out[i] = acc;
            }
        }

        fn apply_block(&self, p: &Array2<f64>, ap: &mut Array2<f64>) {
            let t = p.ncols();
            for i in 0..self.n {
                for c in 0..t {
                    let mut acc = self.diag[i] * p[[i, c]];
                    for &(j, v) in &self.neigh[i] {
                        acc += v * p[[j, c]];
                    }
                    ap[[i, c]] = acc;
                }
            }
        }
    }

    /// Convergence target is RELATIVE for sub-unit rhs.
    ///
    /// With the old `tol = rel_tol · max(‖rhs‖, 1)` rule, asking for
    /// `rel_tol = 0.1` on a rhs with `‖rhs‖ ≈ 0.06` accepted a relative
    /// residual of ~0.86 (one PCG iteration), which is the looseness that
    /// can trap an inexact-Newton outer loop in a fixed-point oscillation.
    /// The textbook criterion `‖r‖ ≤ rel_tol · ‖rhs‖` must hold instead.
    #[test]
    fn pcg_core_relative_residual_holds_for_sub_unit_rhs() {
        // Mildly anisotropic SPD operator, sub-unit rhs (‖b‖ ≈ 0.062).
        let a = array![
            [4.0, 1.0, 0.0, 0.0],
            [1.0, 3.0, 0.25, 0.0],
            [0.0, 0.25, 6.0, 0.5],
            [0.0, 0.0, 0.5, 5.0]
        ];
        let b = array![0.03, -0.02, 0.04, 0.02];
        let precond = array![4.0, 3.0, 6.0, 5.0];
        let rel_tol = 0.1_f64;
        let rhs_norm = (b.iter().map(|x| x * x).sum::<f64>()).sqrt();
        assert!(
            rhs_norm < 1.0,
            "test premise: rhs must be sub-unit; got {rhs_norm}"
        );

        let mut x = Array1::<f64>::zeros(4);
        let result = pcg_core(
            |v: &Array1<f64>, out: &mut Array1<f64>| {
                out.assign(&a.dot(v));
            },
            &b.view(),
            &precond.view(),
            rel_tol,
            64,
            32,
            false,
            &mut x.view_mut(),
        );
        assert_eq!(result.stop, PcgStop::Converged);

        // Independently recompute ‖r‖ = ‖b − A x‖ on the returned iterate;
        // the relative criterion must hold against ‖rhs‖, NOT against
        // `max(‖rhs‖, 1)`.
        let r: Array1<f64> = &b - &a.dot(&x);
        let r_norm = (r.iter().map(|v| v * v).sum::<f64>()).sqrt();
        assert!(
            r_norm <= rel_tol * rhs_norm + 1e-12,
            "expected ‖r‖={r_norm:.3e} ≤ rel_tol·‖rhs‖={:.3e}",
            rel_tol * rhs_norm
        );
    }
}

#[cfg(test)]
mod dense_route_work_tests {
    use super::*;

    #[test]
    fn pcg_attempt_spends_the_dense_route_cost_on_a_row_pullback() {
        // A row pullback at n = 195,000, p = 44 builds n·p², factors p³/3 and
        // streams 2·n·p per product, so the dense route costs
        // ⌊(n·p² + p³/3) / (2·n·p)⌋ = 22 products.
        let (n, p) = (195_000u64, 44u64);
        let work = DenseRouteWork {
            build: n * p * p,
            apply: 2 * n * p,
        };
        assert_eq!(
            work.pcg_attempt_under_cap(p as usize, usize::MAX),
            PcgAttempt::Budgeted { products: 22 }
        );
    }

    #[test]
    fn pcg_attempt_is_the_only_solve_past_the_materialization_cap() {
        let p = 64usize;
        let work = DenseRouteWork {
            build: 1_000_000 * 64 * 64,
            apply: 2 * 1_000_000 * 64,
        };
        let dense_bytes = p * p * std::mem::size_of::<f64>();
        assert_eq!(
            work.pcg_attempt_under_cap(p, dense_bytes),
            PcgAttempt::Budgeted { products: 32 }
        );
        assert_eq!(work.pcg_attempt_under_cap(p, dense_bytes - 1), PcgAttempt::Only);
    }
}

#[cfg(test)]
mod iteration_bound_tests {
    use super::*;
    use crate::utils::solve_spd_pcg_bounded_into;
    use ndarray::Array2;

    /// `A = M^{½} Q Λ Qᵀ M^{½}` with a Householder `Q`, so the operator the
    /// Jacobi preconditioner `M` sees, `M^{-½} A M^{-½} = Q Λ Qᵀ`, has exactly
    /// the planted spectrum `Λ`.
    fn planted_system(
        eigenvalues: &[f64],
        preconditioner: &[f64],
    ) -> (Array2<f64>, Array1<f64>, Array1<f64>) {
        let p = eigenvalues.len();
        let v = Array1::from_shape_fn(p, |i| 1.0 + (i as f64 * 0.7).sin());
        let vv = v.dot(&v);
        let q = Array2::from_shape_fn((p, p), |(i, j)| {
            f64::from(u8::from(i == j)) - 2.0 * v[i] * v[j] / vv
        });
        let lambda = Array2::from_diag(&Array1::from(eigenvalues.to_vec()));
        let root = Array2::from_diag(&Array1::from_iter(preconditioner.iter().map(|m| m.sqrt())));
        let a = root.dot(&q).dot(&lambda).dot(&q.t()).dot(&root);
        let rhs = Array1::from_shape_fn(p, |i| 1.0 + (i as f64 * 1.3).cos());
        (a, rhs, Array1::from(preconditioner.to_vec()))
    }

    fn geometric(p: usize, low: f64, high: f64) -> Vec<f64> {
        (0..p)
            .map(|i| low * (high / low).powf(i as f64 / (p - 1) as f64))
            .collect()
    }

    #[test]
    fn a_multiple_of_the_identity_needs_one_iteration() {
        assert_eq!(pcg_iteration_bound(1.0, 1.0, 1e-8, 10), Some(1));
        assert_eq!(pcg_iteration_bound(1.0, 1e6, 1e-12, 10), Some(1));
    }

    #[test]
    fn the_bound_is_the_chebyshev_count_and_sits_under_its_half_root_form() {
        // κ = 100, κ_M = 1, η = 1e-6: ρ = 9/11 and 2√κ = 20, so
        // k = ⌈ln(2e7) / ln(11/9)⌉ = ⌈16.81 / 0.2007⌉ = 84.
        assert_eq!(pcg_iteration_bound(100.0, 1.0, 1e-6, 10), Some(84));
        for &(kappa, kappa_m, eta) in &[(58.0, 1.0, 0.1), (5.2e3, 4.0, 4.9e-2), (8.7e6, 30.0, 1e-8)]
        {
            let k = pcg_iteration_bound(kappa, kappa_m, eta, 81).expect("finite inputs");
            let half_root = (0.5 * f64::sqrt(kappa) * (2.0 * f64::sqrt(kappa * kappa_m) / eta).ln())
                .ceil() as usize;
            assert!(k <= half_root, "κ={kappa}: {k} > {half_root}");
            assert!(
                k + 1 >= half_root / 2,
                "κ={kappa}: {k} far below {half_root}"
            );
        }
    }

    #[test]
    fn the_bound_is_monotone_and_rejects_non_condition_numbers() {
        let base = pcg_iteration_bound(1e3, 2.0, 1e-4, 50).unwrap();
        assert!(pcg_iteration_bound(1e4, 2.0, 1e-4, 50).unwrap() > base);
        assert!(pcg_iteration_bound(1e3, 2.0, 1e-6, 50).unwrap() > base);
        assert!(pcg_iteration_bound(1e3, 20.0, 1e-4, 50).unwrap() >= base);
        assert_eq!(pcg_iteration_bound(0.5, 1.0, 1e-4, 50), None);
        assert_eq!(pcg_iteration_bound(f64::INFINITY, 1.0, 1e-4, 50), None);
        assert_eq!(pcg_iteration_bound(10.0, f64::NAN, 1e-4, 50), None);
        assert_eq!(pcg_iteration_bound(10.0, 1.0, 0.0, 50), None);
    }

    #[test]
    fn products_count_the_residual_refreshes() {
        assert_eq!(pcg_products(0), 0);
        assert_eq!(pcg_products(31), 31);
        assert_eq!(pcg_products(32), 33);
        assert_eq!(pcg_products(100), 103);
    }

    #[test]
    fn planted_spectra_converge_within_the_bound() {
        let p = 60;
        let preconditioner = geometric(p, 0.5, 40.0);
        let kappa_m = 80.0;
        for &kappa in &[4.0, 1e2, 1e4] {
            for &eta in &[1e-1, 1e-4, 1e-8] {
                let (a, rhs, m) = planted_system(&geometric(p, 1.0, kappa), &preconditioner);
                let bound = pcg_iteration_bound(kappa * (1.0 + 1e-12), kappa_m, eta, p).unwrap();
                let (x, info, stop) = solve_spd_pcg_bounded_into(
                    |v, out| out.assign(&a.dot(v)),
                    &rhs,
                    &m,
                    eta,
                    bound,
                )
                .expect("SPD system with a positive preconditioner");
                assert_eq!(stop, PcgStop::Converged, "κ={kappa} η={eta} bound={bound}");
                assert!(info.iterations <= bound);
                let residual = &rhs - &a.dot(&x);
                let achieved = residual.dot(&residual).sqrt() / rhs.dot(&rhs).sqrt();
                assert!(achieved <= eta.max(attainable_relative_residual(p)) * 1.5);
            }
        }
    }

    #[test]
    fn a_spent_budget_returns_an_iterate_that_lowers_the_model() {
        let p = 60;
        let (a, rhs, m) = planted_system(&geometric(p, 1.0, 1e6), &vec![1.0; p]);
        let (x, info, stop) =
            solve_spd_pcg_bounded_into(|v, out| out.assign(&a.dot(v)), &rhs, &m, 1e-12, 3)
                .expect("SPD system with a positive preconditioner");
        assert_eq!(stop, PcgStop::MaxIters);
        assert_eq!(info.iterations, 3);
        assert!(!info.converged);
        let model = 0.5 * x.dot(&a.dot(&x)) - rhs.dot(&x);
        assert!(
            model < 0.0,
            "a CG iterate from zero lowers the model, got {model}"
        );
    }
}

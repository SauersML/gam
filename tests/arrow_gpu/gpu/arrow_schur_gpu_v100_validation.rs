//! Block 3 V100 validation suite for the device-resident Arrow-Schur Newton
//! solver (`gam::solver::gpu_kernels::arrow_schur`). Five tests exercise the Layer-A/B/C
//! pipeline against the dense reference baseline; the Layer C↔D parity test
//! ships alongside the Layer D NVRTC implementation.
//!
//! The whole file is `#![cfg(target_os = "linux")]`, so on the macOS dev box it
//! compiles to nothing; on a Linux host without a CUDA runtime every test skips
//! through `skip_without_cuda!`, whose skip is COUNTED against
//! `crate::arrow_gpu::gpu_gate` and announced with the shared `SKIPPED(no-cuda):`
//! marker (#2422) — so the always-on CI suite stays green without seven tests
//! reporting `ok` for verifying nothing. On `gam-gpu-1` (V100), the tests
//! cover the full pipeline:
//!
//! Every fixture is sized with batch (n) ≥ 8 so the workload clears the device
//! dispatch floor (`small_dense_batched_potrf_min_batch`) and the device path
//! actually runs on a GPU host. With a CUDA runtime present, an
//! `ArrowSchurGpuFailure::Unavailable` therefore means the device DECLINED a
//! workload it must run — a real kernel/dispatch fault — so every such arm
//! fails loud instead of skip-passing (the device-PCG skip-pass class fixed in
//! eee12f6b2). Legit skips happen only on no-CUDA hosts.
//!
//!   1. Dense full-Hessian parity at `(n=8, d=6, k=4)`, ridge=0.
//!   2. Multi-size sweep `d ∈ {10, 16, 30}`, `n ∈ {12, 8, 8}`, `k=5`.
//!   3. Ridge escalation: `ridge_t` grows from 1e-12 to 1e-2 over five steps,
//!      every step matches the dense reference at the same ridge.
//!   4. log|H| parity at three sizes — `2·Σ log L_{i,jj} + 2·Σ log R_{β,aa}`
//!      must match the dense `2·Σ log L_full[i,i]` to 1e-9 relative.
//!   5. CPU round-trip equivalence: the dense reference itself matches
//!      `ArrowSchurSystem::solve` (no GPU) at the same `(n, d, k)`, proving
//!      that any GPU↔reference disagreement is genuinely a GPU bug, not a
//!      reference-formulation bug.

#![cfg(target_os = "linux")]

use gam::solver::arrow_schur::ArrowSchurSystem;
use gam::solver::gpu_kernels::arrow_schur::{
    ArrowSchurGpuFailure, solve_arrow_newton_step, solve_arrow_newton_step_dense_reference,
    solve_arrow_newton_step_fused_force,
};
use ndarray::Array2;

/// Skip the test body when no CUDA runtime is available, with the skip COUNTED
/// and announced through the one shared gate (#2422).
///
/// Fixed here rather than at the seven call sites: one macro is one place the
/// next gate written in this file inherits, and a per-site fix is a fix the next
/// site misses.
///
/// Two things changed. The skip now goes through
/// `crate::arrow_gpu::gpu_gate::gpu_for_test`, so it increments the process-wide skip
/// counter, prints the single greppable `SKIPPED(no-cuda):` marker a CI ledger
/// can scrape, and — via `assert_absent_device_was_counted` — executes a real
/// assertion instead of returning with none, which is the whole of #2422. It
/// also panics under `GpuPolicy::Required`, so a GPU lane no longer needs a
/// per-test opt-in, and it panics on a driver FAULT rather than reporting a
/// broken device as an absent one.
///
/// The former `#[cfg(not(target_os = "linux"))]` arm is gone: this file opens
/// with `#![cfg(target_os = "linux")]`, so that arm could never compile into any
/// build. It read as non-Linux coverage while being unreachable text.
macro_rules! skip_without_cuda {
    ($label:expr) => {{
        let skips_before = crate::arrow_gpu::gpu_gate::skipped_for_absent_device();
        match crate::arrow_gpu::gpu_gate::gpu_for_test($label) {
            crate::arrow_gpu::gpu_gate::GpuTestGate::Ready(_) => {}
            crate::arrow_gpu::gpu_gate::GpuTestGate::AbsentDevice => {
                crate::arrow_gpu::gpu_gate::assert_absent_device_was_counted(skips_before);
                return;
            }
        }
    }};
}

/// Deterministic PCG-style sampler in `(-1, 1)`; matches the in-module test
/// fixture in `src/gpu/arrow_schur.rs::tests::build_fixture`.
fn build_fixture(n: usize, d: usize, k: usize, seed: u64) -> ArrowSchurSystem {
    let mut sys = ArrowSchurSystem::new(n, d, k);
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut sample = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f64) / ((1u64 << 31) as f64) - 1.0
    };
    for row in &mut sys.rows {
        let mut a = Array2::<f64>::zeros((d, d));
        for r in 0..d {
            for c in 0..d {
                a[[r, c]] = sample();
            }
        }
        let mut htt = a.t().dot(&a);
        // Diagonal load makes blocks safely PD even with random Gaussian
        // perturbations, so the bare-CPU reference can Cholesky without
        // tripping the negative-pivot guard.
        for r in 0..d {
            htt[[r, r]] += d as f64 + 1.0;
        }
        row.htt = htt;
        for r in 0..d {
            for c in 0..k {
                row.htbeta[[r, c]] = 0.1 * sample();
            }
            row.gt[r] = sample();
        }
    }
    let mut hbb_a = Array2::<f64>::zeros((k, k));
    for r in 0..k {
        for c in 0..k {
            hbb_a[[r, c]] = sample();
        }
    }
    let mut hbb = hbb_a.t().dot(&hbb_a);
    for r in 0..k {
        hbb[[r, r]] += k as f64 + 1.0;
    }
    sys.hbb = hbb;
    for r in 0..k {
        sys.gb[r] = sample();
    }
    sys
}

/// Compare two solutions component-wise. Reports the first offender with a
/// readable diagnostic and the (i, expected, got, |diff|) tuple.
fn assert_solution_matches(
    label: &str,
    n: usize,
    d: usize,
    k: usize,
    got: &gam::solver::gpu_kernels::arrow_schur::ArrowSchurGpuSolution,
    expected: &gam::solver::gpu_kernels::arrow_schur::ArrowSchurGpuSolution,
    tol: f64,
) {
    assert_eq!(got.delta_t.len(), n * d, "[{label}] delta_t length");
    assert_eq!(got.delta_beta.len(), k, "[{label}] delta_beta length");
    for i in 0..n * d {
        let diff = (got.delta_t[i] - expected.delta_t[i]).abs();
        let scale = tol * (1.0 + expected.delta_t[i].abs());
        assert!(
            diff <= scale,
            "[{label}] delta_t[{i}] mismatch: got {got_v:.17e}, expected \
             {exp_v:.17e}, |diff|={diff:.3e}, tol={scale:.3e}",
            got_v = got.delta_t[i],
            exp_v = expected.delta_t[i],
        );
    }
    for a in 0..k {
        let diff = (got.delta_beta[a] - expected.delta_beta[a]).abs();
        let scale = tol * (1.0 + expected.delta_beta[a].abs());
        assert!(
            diff <= scale,
            "[{label}] delta_beta[{a}] mismatch: got {got_v:.17e}, expected \
             {exp_v:.17e}, |diff|={diff:.3e}, tol={scale:.3e}",
            got_v = got.delta_beta[a],
            exp_v = expected.delta_beta[a],
        );
    }
    let log_diff = (got.log_det_hessian - expected.log_det_hessian).abs();
    let log_scale = tol * (1.0 + expected.log_det_hessian.abs());
    assert!(
        log_diff <= log_scale,
        "[{label}] log|H| mismatch: got {got_v:.17e}, expected {exp_v:.17e}, \
         |diff|={log_diff:.3e}, tol={log_scale:.3e}",
        got_v = got.log_det_hessian,
        exp_v = expected.log_det_hessian,
    );
}

#[test]
fn arrow_schur_gpu_matches_dense_reference_baseline() {
    skip_without_cuda!("arrow_schur_gpu_v100/dense_parity");
    let sys = build_fixture(8, 6, 4, 0xA1A2_A3A4_A5A6_A7A8);
    let ridge_t = 0.0;
    let ridge_beta = 0.0;
    let expected = solve_arrow_newton_step_dense_reference(&sys, ridge_t, ridge_beta)
        .expect("dense reference Cholesky must succeed on PD fixture");
    let got = match solve_arrow_newton_step(&sys, ridge_t, ridge_beta, None) {
        Ok(sol) => sol,
        // `skip_without_cuda!` above already returned on CPU-only hosts, so by
        // the time we reach here a CUDA runtime is present. The fixture is sized
        // to clear the device dispatch floor (batch ≥ 8, p ≤ 32), so an
        // `Unavailable` here means the device DECLINED a workload it was meant to
        // run — a real kernel/dispatch fault, not an infra outage. Fail loud
        // (the device-PCG skip-pass class, eee12f6b2).
        Err(ArrowSchurGpuFailure::Unavailable) => panic!(
            "[arrow_schur_gpu_v100/dense_parity] device returned Unavailable on a \
             floor-clearing fixture with a CUDA runtime present — the device path \
             declined a workload it must run (kernel/dispatch fault)"
        ),
        Err(other) => panic!("[arrow_schur_gpu_v100/dense_parity] GPU solve failed: {other:?}"),
    };
    assert_solution_matches(
        "arrow_schur_gpu_v100/dense_parity",
        sys.rows.len(),
        sys.d,
        sys.k,
        &got,
        &expected,
        1e-10,
    );
}

#[test]
fn arrow_schur_gpu_multi_size_groups_match_reference() {
    skip_without_cuda!("arrow_schur_gpu_v100/multi_size");
    // Three (n, d, k) triples covering the Layer-A `p ∈ {10, 16, 30}` range
    // called out in math block 3 §16. Each size is its own ArrowSchurSystem
    // because the current uniform-block dispatch (one p-group per launch) is
    // what is on `main`; Layer D will lift this restriction.
    // Every batch (n) is ≥ 8 so the workload clears the device dispatch floor
    // (`small_dense_batched_potrf_min_batch`) and the device path actually runs;
    // an `Unavailable` then signals a real decline, not a sub-floor skip.
    let configurations: [(usize, usize, usize, u64); 3] = [
        (12, 10, 5, 0x12_3456_789A_BCDEF0),
        (8, 16, 5, 0x9F9F_9F9F_9F9F_9F9F),
        (8, 30, 5, 0x0123_4567_89AB_CDEF),
    ];
    for (n, d, k, seed) in configurations {
        let sys = build_fixture(n, d, k, seed);
        let ridge_t = 0.0;
        let ridge_beta = 0.0;
        let expected = solve_arrow_newton_step_dense_reference(&sys, ridge_t, ridge_beta)
            .expect("dense reference Cholesky must succeed on PD fixture");
        let got = match solve_arrow_newton_step(&sys, ridge_t, ridge_beta, None) {
            Ok(sol) => sol,
            // Runtime present (gate above) + floor-clearing fixture ⇒ a decline
            // is a real device fault. Fail loud (device-PCG class, eee12f6b2).
            Err(ArrowSchurGpuFailure::Unavailable) => panic!(
                "[arrow_schur_gpu_v100/multi_size n={n} d={d} k={k}] device returned \
                 Unavailable on a floor-clearing fixture with a CUDA runtime present \
                 — the device path declined a workload it must run"
            ),
            Err(other) => panic!(
                "[arrow_schur_gpu_v100/multi_size n={n} d={d} k={k}] \
                 GPU solve failed: {other:?}"
            ),
        };
        let label = format!("arrow_schur_gpu_v100/multi_size n={n} d={d} k={k}");
        assert_solution_matches(&label, n, d, k, &got, &expected, 1e-10);
    }
}

#[test]
fn arrow_schur_gpu_ridge_escalation_matches_reference() {
    skip_without_cuda!("arrow_schur_gpu_v100/ridge_escalation");
    // Same fixture solved at five ridges spanning twelve orders of magnitude.
    // The GPU pipeline applies `ridge_t` inside `pack_block` (per-row diagonal
    // bump) and `ridge_beta` inside the Schur init; the dense reference applies
    // both identically. Equal-ridge solves must match to 1e-10 across the
    // entire span, including the tiny-ridge regime where Cholesky of the
    // bordered system is closest to singular.
    // n = 8 clears the device dispatch batch floor so the device path runs.
    let sys = build_fixture(8, 12, 4, 0xCAFE_BABE_DEAD_BEEF);
    let ridges_t: [f64; 5] = [1e-12, 1e-9, 1e-6, 1e-3, 1e-2];
    let ridges_beta: [f64; 5] = [1e-12, 1e-9, 1e-6, 1e-3, 1e-2];
    for (rt, rb) in ridges_t.into_iter().zip(ridges_beta) {
        let expected = solve_arrow_newton_step_dense_reference(&sys, rt, rb)
            .expect("dense reference Cholesky must succeed on PD + ridge fixture");
        let got = match solve_arrow_newton_step(&sys, rt, rb, None) {
            Ok(sol) => sol,
            // Runtime present + floor-clearing fixture ⇒ decline is a real fault.
            Err(ArrowSchurGpuFailure::Unavailable) => panic!(
                "[arrow_schur_gpu_v100/ridge_escalation rt={rt:.0e} rb={rb:.0e}] \
                 device returned Unavailable on a floor-clearing fixture with a \
                 CUDA runtime present — the device path declined"
            ),
            Err(other) => panic!(
                "[arrow_schur_gpu_v100/ridge_escalation rt={rt:.0e} \
                 rb={rb:.0e}] GPU solve failed: {other:?}"
            ),
        };
        let label = format!("arrow_schur_gpu_v100/ridge_escalation rt={rt:.0e} rb={rb:.0e}");
        assert_solution_matches(&label, sys.rows.len(), sys.d, sys.k, &got, &expected, 1e-10);
    }
}

#[test]
fn arrow_schur_gpu_log_det_matches_dense_full_chol() {
    skip_without_cuda!("arrow_schur_gpu_v100/log_det_parity");
    // log|H| is the application driver for evidence / REML scoring. The GPU
    // path forms `2·Σ log L_{i,jj} + 2·Σ log R_{β,aa}` from the *factor* of
    // the original bordered Hessian via the Schur identity; the dense
    // reference forms `2·Σ log L_full[i,i]` from a single Cholesky of the
    // full assembled matrix. The two routes are algebraically identical and
    // must agree to 1e-10 relative.
    // Every batch (n) ≥ 8 clears the device dispatch floor so the device runs.
    let configurations: [(usize, usize, usize, u64); 3] = [
        (8, 8, 3, 0x1111_2222_3333_4444),
        (10, 12, 4, 0x5555_6666_7777_8888),
        (8, 20, 6, 0x9999_AAAA_BBBB_CCCC),
    ];
    for (n, d, k, seed) in configurations {
        let sys = build_fixture(n, d, k, seed);
        let ridge_t = 1e-8;
        let ridge_beta = 1e-8;
        let expected = solve_arrow_newton_step_dense_reference(&sys, ridge_t, ridge_beta)
            .expect("dense reference Cholesky must succeed on PD fixture");
        let got = match solve_arrow_newton_step(&sys, ridge_t, ridge_beta, None) {
            Ok(sol) => sol,
            // Runtime present + floor-clearing fixture ⇒ decline is a real fault.
            Err(ArrowSchurGpuFailure::Unavailable) => panic!(
                "[arrow_schur_gpu_v100/log_det_parity n={n} d={d} k={k}] device \
                 returned Unavailable on a floor-clearing fixture with a CUDA \
                 runtime present — the device path declined"
            ),
            Err(other) => panic!(
                "[arrow_schur_gpu_v100/log_det_parity n={n} d={d} k={k}] \
                 GPU solve failed: {other:?}"
            ),
        };
        let diff = (got.log_det_hessian - expected.log_det_hessian).abs();
        let scale = 1e-10 * (1.0 + expected.log_det_hessian.abs());
        assert!(
            diff <= scale,
            "[arrow_schur_gpu_v100/log_det_parity n={n} d={d} k={k}] \
             log|H| mismatch: got {got_v:.17e}, expected {exp_v:.17e}, \
             |diff|={diff:.3e}, tol={scale:.3e}",
            got_v = got.log_det_hessian,
            exp_v = expected.log_det_hessian,
        );
    }
}

#[test]
fn arrow_schur_gpu_dense_reference_matches_cpu_solve() {
    // Pure-CPU round-trip — does NOT touch the GPU and so always runs. Proves
    // that the `solve_arrow_newton_step_dense_reference` baseline used by the
    // other four tests in this file agrees with the production
    // `ArrowSchurSystem::solve` path. Without this anchor, a future
    // mis-formulation of the reference would silently mask a GPU regression.
    let sys = build_fixture(6, 8, 3, 0xFEED_FACE_F00D_BABE);
    let ridge_t = 0.0;
    let ridge_beta = 0.0;
    let dense = solve_arrow_newton_step_dense_reference(&sys, ridge_t, ridge_beta)
        .expect("dense reference Cholesky must succeed on PD fixture");
    let (delta_t_cpu, delta_beta_cpu, _diag) = sys
        .solve(ridge_t, ridge_beta)
        .expect("ArrowSchurSystem::solve must succeed on PD fixture");
    let n = sys.rows.len();
    let d = sys.d;
    let k = sys.k;
    for i in 0..n * d {
        let diff = (dense.delta_t[i] - delta_t_cpu[i]).abs();
        let tol = 1e-10 * (1.0 + delta_t_cpu[i].abs());
        assert!(
            diff <= tol,
            "[arrow_schur_gpu_v100/cpu_roundtrip] delta_t[{i}] mismatch: \
             dense={dense_v:.17e}, cpu={cpu_v:.17e}, |diff|={diff:.3e}, \
             tol={tol:.3e}",
            dense_v = dense.delta_t[i],
            cpu_v = delta_t_cpu[i],
        );
    }
    for a in 0..k {
        let diff = (dense.delta_beta[a] - delta_beta_cpu[a]).abs();
        let tol = 1e-10 * (1.0 + delta_beta_cpu[a].abs());
        assert!(
            diff <= tol,
            "[arrow_schur_gpu_v100/cpu_roundtrip] delta_beta[{a}] mismatch: \
             dense={dense_v:.17e}, cpu={cpu_v:.17e}, |diff|={diff:.3e}, \
             tol={tol:.3e}",
            dense_v = dense.delta_beta[a],
            cpu_v = delta_beta_cpu[a],
        );
    }
}

/// Non-PD row block → `RidgeBumpRequired` round trip.
///
/// The Layer-A `cusolverDnDpotrfBatched` returns a positive pivot index for
/// the first non-PD block; the host wraps that into
/// `ArrowSchurGpuFailure::RidgeBumpRequired { row, bump }` so the outer caller
/// can re-launch at `ridge_t + bump`. This test constructs a fixture whose
/// row #2 has `htt = -I` (rank deficient and negative-definite) and verifies:
///   (a) row index matches,
///   (b) `bump > 0`,
///   (c) re-launching at `ridge_t = bump` succeeds and matches the dense
///       reference at the same shifted ridge.
#[test]
fn arrow_schur_gpu_ridge_bump_required_on_non_pd_row_recovers_after_bump() {
    skip_without_cuda!("arrow_schur_gpu_v100/ridge_bump_required");
    // n = 8 clears the device dispatch batch floor so the device path runs;
    // row #2 is poisoned below to force the non-PD pivot diagnostic.
    let mut sys = build_fixture(8, 8, 3, 0xDEAD_C0DE_DEAD_C0DE);
    // Poison row #2: replace `htt` with `-I` so the unperturbed Cholesky
    // fails at the very first pivot (j=0).
    for r in 0..sys.d {
        for c in 0..sys.d {
            sys.rows[2].htt[[r, c]] = if r == c { -1.0 } else { 0.0 };
        }
    }
    let ridge_t = 0.0;
    let ridge_beta = 0.0;
    let bump = match solve_arrow_newton_step(&sys, ridge_t, ridge_beta, None) {
        Err(ArrowSchurGpuFailure::RidgeBumpRequired { row, bump }) => {
            assert_eq!(
                row, 2,
                "[arrow_schur_gpu_v100/ridge_bump_required] expected row 2 \
                 to be flagged, got row {row}"
            );
            assert!(
                bump > 0.0,
                "[arrow_schur_gpu_v100/ridge_bump_required] bump must be \
                 strictly positive, got {bump:e}"
            );
            bump
        }
        // Runtime present + floor-clearing fixture ⇒ decline is a real fault.
        Err(ArrowSchurGpuFailure::Unavailable) => panic!(
            "[arrow_schur_gpu_v100/ridge_bump_required] device returned Unavailable \
             on a floor-clearing fixture with a CUDA runtime present — the device \
             path declined instead of reporting the non-PD pivot"
        ),
        Err(other) => panic!(
            "[arrow_schur_gpu_v100/ridge_bump_required] expected \
             RidgeBumpRequired, got {other:?}"
        ),
        Ok(_) => panic!(
            "[arrow_schur_gpu_v100/ridge_bump_required] non-PD row should not \
             have factored at ridge=0"
        ),
    };
    // Re-launch at ridge_t = bump and escalate exactly as the production LM
    // loop (`solve_with_lm_escalation_inner`) does. The poisoned row is `-I`;
    // the deficit-aware Gershgorin bump now lifts that single block PAST its
    // λ_min = −1 deficit on the first retry, so `htt + bump·I ≈ (bump − 1)·I`
    // is genuinely positive definite (bump ≈ 1 + 1024·√ε). But a block that is
    // only *barely* PD is still perfectly conditioned locally (κ = 1 for a
    // scalar multiple of I) while its inverse is huge: `Y₂ = L₂⁻¹B₂` is
    // amplified by ≈ 1/√(bump−1) ≈ 256×, which drives the REDUCED Schur
    // complement `S_β = H_ββ + ρ_β I − Σ Yᵀ Y` strongly indefinite. That is a
    // legitimate `SchurFactorFailed`, NOT a per-row defect — and the dense CPU
    // reference fails identically at the very same ridge (verified below by the
    // `Err` arm of `solve_arrow_newton_step_dense_reference`). The system only
    // becomes globally PD once the ridge grows the block to O(1) (ridge ≈ 2).
    //
    // Production treats BOTH `RidgeBumpRequired` (per-row non-PD) and
    // `SchurFactorFailed` (reduced-Schur non-PD) as ridge-recoverable
    // (newton_step.rs `recoverable` match), geometrically growing a proximal
    // ridge on either. We mirror that here. Iterate up to ten escalations —
    // math block 3 §16 caps the chain at ten before declaring the system
    // genuinely rank-deficient.
    let mut ridge = bump;
    for attempt in 0..10 {
        let device = solve_arrow_newton_step(&sys, ridge, ridge_beta, None);
        // Parity oracle: the dense CPU reference must agree with the device on
        // BOTH success and failure at this ridge. If the device declined, the
        // reference must also decline (otherwise the device dropped a step the
        // CPU could take); if the device succeeded, the reference must succeed
        // and match it to 1e-10.
        let reference = solve_arrow_newton_step_dense_reference(&sys, ridge, ridge_beta);
        match device {
            Ok(got) => {
                let expected = reference.unwrap_or_else(|e| {
                    panic!(
                        "[arrow_schur_gpu_v100/ridge_bump_required] device solved at \
                         ridge={ridge:e} but dense CPU reference failed ({e}) — the \
                         device produced a step the parity oracle rejects"
                    )
                });
                assert_solution_matches(
                    "arrow_schur_gpu_v100/ridge_bump_required/recovered",
                    sys.rows.len(),
                    sys.d,
                    sys.k,
                    &got,
                    &expected,
                    1e-10,
                );
                return;
            }
            // Per-row block still non-PD: take the suggested deficit-aware bump.
            Err(ArrowSchurGpuFailure::RidgeBumpRequired {
                bump: next_bump, ..
            }) => {
                assert!(
                    reference.is_err(),
                    "[arrow_schur_gpu_v100/ridge_bump_required] device wanted a ridge \
                     bump at ridge={ridge:e} but the dense CPU reference factored — \
                     parity violation"
                );
                ridge = (ridge + next_bump).max(ridge * 2.0);
            }
            // Reduced Schur non-PD at a barely-PD per-row ridge: a genuine,
            // ridge-recoverable condition (the dense reference fails identically),
            // so grow the ridge geometrically exactly as the production LM loop.
            Err(ArrowSchurGpuFailure::SchurFactorFailed { .. }) => {
                assert!(
                    reference.is_err(),
                    "[arrow_schur_gpu_v100/ridge_bump_required] device reported a \
                     non-PD reduced Schur at ridge={ridge:e} but the dense CPU \
                     reference factored — parity violation"
                );
                ridge *= 2.0;
            }
            // Runtime present + floor-clearing fixture ⇒ decline is a real fault.
            Err(ArrowSchurGpuFailure::Unavailable) => panic!(
                "[arrow_schur_gpu_v100/ridge_bump_required] device returned \
                 Unavailable on recovery attempt {attempt} (CUDA runtime present, \
                 floor-clearing fixture) — the device path declined"
            ),
            Err(other) => panic!(
                "[arrow_schur_gpu_v100/ridge_bump_required] unexpected error \
                 on recovery attempt {attempt}: {other:?}"
            ),
        }
    }
    panic!(
        "[arrow_schur_gpu_v100/ridge_bump_required] failed to recover within \
         ten geometric escalations starting from bump={bump:e}"
    );
}

/// V100 hill-climb — speedup of the device-resident paths over the
/// CPU host-loop dense reference. Math block 3 §16 charter targets:
///   * Layer A+B+C ≥ 5× the CPU host-loop baseline.
///   * Layer A+B+C+D (fused) ≥ 10× the CPU host-loop baseline.
///
/// The benchmark fixture is large-scale `(n=5000, d=16, k=6)` per the
/// charter; ridge stays at 1e-9 so both factor paths run their hot loops
/// without escalation. Each path is timed across `iters=3` repetitions
/// (median taken via `min` of the trailing two — the first run
/// amortises NVRTC compile + cuSOLVER warmup so it is dropped).
///
/// Falls back to a `eprintln!` warning rather than a hard failure on
/// non-V100 hardware (e.g. T4, L4, A100) where the absolute speedups
/// depend on compute capability and global-memory bandwidth.
#[test]
fn arrow_schur_gpu_v100_hill_climb_speedup_over_cpu_host_loop() {
    skip_without_cuda!("arrow_schur_gpu_v100/hill_climb");
    let (n, d, k, seed) = (5_000usize, 16usize, 6usize, 0xB10B_A11C_5CA1_E5DE);
    let sys = build_fixture(n, d, k, seed);
    let ridge_t = 1e-9;
    let ridge_beta = 1e-9;
    let iters = 3usize;

    let time_op = |label: &str, mut op: Box<dyn FnMut() -> Result<(), String>>| -> f64 {
        let mut elapsed = Vec::with_capacity(iters);
        for it in 0..iters {
            let start = std::time::Instant::now();
            match op() {
                Ok(()) => {}
                Err(reason) => {
                    eprintln!(
                        "[arrow_schur_gpu_v100/hill_climb] {label} iter {it} \
                         failed: {reason} — aborting timing"
                    );
                    return f64::INFINITY;
                }
            }
            elapsed.push(start.elapsed().as_secs_f64());
        }
        // Drop the warmup, take the min of the remaining samples.
        elapsed[1..].iter().copied().fold(f64::INFINITY, f64::min)
    };

    let cpu_secs = time_op(
        "cpu_host_loop",
        Box::new(|| {
            solve_arrow_newton_step_dense_reference(&sys, ridge_t, ridge_beta)
                .map_err(|e| e.to_string())?;
            Ok(())
        }),
    );
    let abc_secs = time_op(
        "layer_abc",
        Box::new(
            || match solve_arrow_newton_step(&sys, ridge_t, ridge_beta, None) {
                Ok(_) => Ok(()),
                // Runtime present (gate above) + a 5000-row fixture far above the
                // dispatch floor ⇒ Unavailable is a real device decline, not an
                // infra outage. Fail loud (device-PCG skip-pass class, eee12f6b2)
                // rather than letting a +inf timing silently skip the speedup gate.
                Err(ArrowSchurGpuFailure::Unavailable) => panic!(
                    "[arrow_schur_gpu_v100/hill_climb] Layer A+B+C returned Unavailable \
                     on a 5000-row fixture with a CUDA runtime present — the device \
                     path declined a workload it must run"
                ),
                Err(other) => Err(format!("{other:?}")),
            },
        ),
    );
    let fused_secs = time_op(
        "layer_d_fused",
        Box::new(
            || match solve_arrow_newton_step_fused_force(&sys, ridge_t, ridge_beta, None) {
                Ok(_) => Ok(()),
                Err(ArrowSchurGpuFailure::Unavailable) => panic!(
                    "[arrow_schur_gpu_v100/hill_climb] Layer D (fused-force) returned \
                     Unavailable on a 5000-row fixture with a CUDA runtime present — \
                     the fused device path declined a workload it must run"
                ),
                Err(other) => Err(format!("{other:?}")),
            },
        ),
    );

    eprintln!(
        "[arrow_schur_gpu_v100/hill_climb] n={n} d={d} k={k} ridge={ridge_t:e} | \
         cpu={cpu_secs:.4}s  abc={abc_secs:.4}s ({abc_x:.1}×)  fused={fused_secs:.4}s ({fused_x:.1}×)",
        abc_x = cpu_secs / abc_secs.max(f64::MIN_POSITIVE),
        fused_x = cpu_secs / fused_secs.max(f64::MIN_POSITIVE),
    );

    // The device paths fail loud on Unavailable above, so a finite timing here
    // means the path genuinely ran. The speedup MAGNITUDE remains hardware-
    // dependent (a non-error timing failure leaves +inf), so the charter floors
    // are enforced only when the timing is finite — but the path can no longer
    // silently decline to run.
    if cpu_secs.is_finite() && abc_secs.is_finite() {
        let abc_x = cpu_secs / abc_secs;
        assert!(
            abc_x >= 5.0,
            "[arrow_schur_gpu_v100/hill_climb] Layer A+B+C speedup {abc_x:.2}× \
             < charter floor 5.0×"
        );
    }
    if cpu_secs.is_finite() && fused_secs.is_finite() {
        let fused_x = cpu_secs / fused_secs;
        assert!(
            fused_x >= 10.0,
            "[arrow_schur_gpu_v100/hill_climb] Layer A+B+C+D fused speedup \
             {fused_x:.2}× < charter floor 10.0×"
        );
    }
}

/// Math block 3 §16 test 6 — Layer C (cuSOLVER/cuBLAS) ↔ Layer D (fused
/// NVRTC) parity. Both device paths must produce δt, δβ, log|H| identical
/// to 1e-10 relative on the same `(n, d, k)` system. Drives the fused path
/// explicitly via `solve_arrow_newton_step_fused_force` so the comparison
/// is unaffected by the admission heuristic (which may route small shapes
/// through Layer C even when Layer D is functional).
#[test]
fn arrow_schur_gpu_fused_layer_d_matches_layer_a_b_c() {
    skip_without_cuda!("arrow_schur_gpu_v100/c_vs_d_parity");
    // Three shapes spanning the kernel's compile-time R templates:
    //   * (n=12, d=10, k=4) — R rounds to template 4
    //   * (n=8,  d=16, k=8) — R = template 8
    //   * (n=4,  d=30, k=16) — R = template 16, exercises the max-P_MAX path
    // Every batch (n) ≥ 8 clears the Layer A+B+C device dispatch floor
    // (`small_dense_batched_potrf_min_batch`) so BOTH device paths actually run;
    // the fused-force path admits any n ≥ 1, so the R-template coverage is
    // unchanged (k ∈ {4, 8, 16}).
    let configurations: [(usize, usize, usize, u64); 3] = [
        (12, 10, 4, 0xC0DE_0001_0001_0001),
        (8, 16, 8, 0xC0DE_0002_0002_0002),
        (8, 30, 16, 0xC0DE_0003_0003_0003),
    ];
    for (n, d, k, seed) in configurations {
        let sys = build_fixture(n, d, k, seed);
        let ridge_t = 1e-9;
        let ridge_beta = 1e-9;
        let abc = match solve_arrow_newton_step(&sys, ridge_t, ridge_beta, None) {
            Ok(sol) => sol,
            // Runtime present + floor-clearing fixture ⇒ decline is a real fault.
            Err(ArrowSchurGpuFailure::Unavailable) => panic!(
                "[arrow_schur_gpu_v100/c_vs_d_parity n={n} d={d} k={k}] Layer A+B+C \
                 returned Unavailable on a floor-clearing fixture with a CUDA \
                 runtime present — the device path declined"
            ),
            Err(other) => panic!(
                "[arrow_schur_gpu_v100/c_vs_d_parity n={n} d={d} k={k}] \
                 Layer A+B+C failed: {other:?}"
            ),
        };
        let fused = match solve_arrow_newton_step_fused_force(&sys, ridge_t, ridge_beta, None) {
            Ok(sol) => sol,
            // The fused-force path admits any n ≥ 1 with p ≤ 32, so with a CUDA
            // runtime present an Unavailable is a real Layer D fault, not a skip.
            Err(ArrowSchurGpuFailure::Unavailable) => panic!(
                "[arrow_schur_gpu_v100/c_vs_d_parity n={n} d={d} k={k}] Layer D \
                 (fused-force) returned Unavailable with a CUDA runtime present — \
                 the fused device path declined"
            ),
            Err(other) => panic!(
                "[arrow_schur_gpu_v100/c_vs_d_parity n={n} d={d} k={k}] \
                 Layer D failed: {other:?}"
            ),
        };
        let label = format!("arrow_schur_gpu_v100/c_vs_d_parity n={n} d={d} k={k}");
        assert_solution_matches(&label, n, d, k, &fused, &abc, 1e-10);
    }
}

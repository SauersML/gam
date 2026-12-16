//! Self-compute correctness tests for the β-dependent BMS block Jacobians.
//!
//! The Bernoulli marginal-slope (BMS) blocks own every input their effective
//! Jacobian needs — both designs, both offsets, the latent z, and (via the
//! linearization state) β and the probit frailty scale s. Each block therefore
//! self-computes the per-row scalars q_i, g_i, c_i, z_i at the current β with
//! NO caller-supplied `family_scalars`. This is the fix for issue #367: the
//! previous "hard contract" rejected the self-compute path whenever any
//! g_i != 0, but g_i = offset_s[i] is generically nonzero at β = 0 because it
//! absorbs the fitted slope baseline, which made the pre-fit identifiability
//! audit (β = 0, family_scalars = None) reject every BMS model before fitting.
//!
//! Each block must now:
//!   1. Return `Ok` at `beta = zeros`, `family_scalars = None` — even when the
//!      offsets (and hence g_i) are nonzero, modelling the fitted baseline.
//!   2. Return `Ok` and FD-matching values at `beta = nonzero`,
//!      `family_scalars = None` (no scalars are ever required).
//!
//! Families covered:
//!   - BMS marginal block  (`BmsMarginalJacobian`)
//!   - BMS slope block  (`BmsSlopeJacobian`)

use gam::families::bms::{BmsSlopeJacobian, BmsMarginalJacobian};
use gam::families::custom_family::{BlockEffectiveJacobian, FamilyLinearizationState};
use ndarray::{Array1, Array2};
use std::sync::Arc;

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Simple LCG for deterministic pseudo-random numbers without an extra dep.
fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    // The top 32 bits of the 64-bit state: `>> 33` yields a 31-bit value, so
    // the affine map below covered only [-1, 0) and every "random" design
    // entry was negative (#1263; the same defect `large_scale_accuracy_sweep.rs`
    // already fixed).
    let bits = (*state >> 32) as u32;
    (bits as f64) / (u32::MAX as f64) * 2.0 - 1.0
}

/// Build a small (n × p) dense design matrix with random entries.
fn random_design(n: usize, p: usize, rng: &mut u64) -> Array2<f64> {
    let data: Vec<f64> = (0..n * p).map(|_| lcg_next(rng)).collect();
    Array2::from_shape_vec((n, p), data).expect("one value per entry")
}

/// Compute g_i = offset_s[i] + slope_design[i,:p_s_use] · beta_s[..p_s_use].
fn compute_g(slope_design: &Array2<f64>, offset_s: &Array1<f64>, beta_s: &[f64]) -> Vec<f64> {
    let n = slope_design.nrows();
    let p_s_use = slope_design.ncols().min(beta_s.len());
    (0..n)
        .map(|i| {
            offset_s[i]
                + slope_design
                    .row(i)
                    .iter()
                    .take(p_s_use)
                    .zip(beta_s.iter().take(p_s_use))
                    .map(|(&x, &b)| x * b)
                    .sum::<f64>()
        })
        .collect()
}

/// Compute q_i = offset_m[i] + marginal_design[i,:p_m_use] · beta_m[..p_m_use].
fn compute_q(marginal_design: &Array2<f64>, offset_m: &Array1<f64>, beta_m: &[f64]) -> Vec<f64> {
    let n = marginal_design.nrows();
    let p_m_use = marginal_design.ncols().min(beta_m.len());
    (0..n)
        .map(|i| {
            offset_m[i]
                + marginal_design
                    .row(i)
                    .iter()
                    .take(p_m_use)
                    .zip(beta_m.iter().take(p_m_use))
                    .map(|(&x, &b)| x * b)
                    .sum::<f64>()
        })
        .collect()
}

/// Finite-difference the marginal Jacobian: ∂η/∂β_m[j] ≈ (η(β+ε·e_j) − η(β−ε·e_j)) / (2ε).
/// η_i = q_i·c_i + s·g_i·z_i where q_i = M[i,:]·β_m + off_m[i], g_i = G[i,:]·β_s + off_s[i].
fn fd_marginal_jacobian(
    marginal_design: &Array2<f64>,
    slope_design: &Array2<f64>,
    offset_m: &Array1<f64>,
    offset_s: &Array1<f64>,
    z: &[f64],
    beta_m: &[f64],
    beta_s: &[f64],
    s: f64,
) -> Array2<f64> {
    let n = marginal_design.nrows();
    let p_m = marginal_design.ncols();
    let eps = 1e-6_f64;

    let eta = |bm: &[f64]| -> Vec<f64> {
        let q = compute_q(marginal_design, offset_m, bm);
        let g = compute_g(slope_design, offset_s, beta_s);
        (0..n)
            .map(|i| {
                let sg = s * g[i];
                let c = (1.0 + sg * sg).sqrt();
                q[i] * c + s * g[i] * z[i]
            })
            .collect()
    };

    let mut jac = Array2::<f64>::zeros((n, p_m));
    for j in 0..p_m {
        let mut bm_plus = beta_m.to_vec();
        let mut bm_minus = beta_m.to_vec();
        bm_plus[j] += eps;
        bm_minus[j] -= eps;
        let ep = eta(&bm_plus);
        let em = eta(&bm_minus);
        for i in 0..n {
            jac[[i, j]] = (ep[i] - em[i]) / (2.0 * eps);
        }
    }
    jac
}

/// Finite-difference the slope Jacobian: ∂η/∂β_s[j].
fn fd_slope_jacobian(
    marginal_design: &Array2<f64>,
    slope_design: &Array2<f64>,
    offset_m: &Array1<f64>,
    offset_s: &Array1<f64>,
    z: &[f64],
    beta_m: &[f64],
    beta_s: &[f64],
    s: f64,
) -> Array2<f64> {
    let n = slope_design.nrows();
    let p_s = slope_design.ncols();
    let eps = 1e-6_f64;

    let eta = |bs: &[f64]| -> Vec<f64> {
        let q = compute_q(marginal_design, offset_m, beta_m);
        let g = compute_g(slope_design, offset_s, bs);
        (0..n)
            .map(|i| {
                let sg = s * g[i];
                let c = (1.0 + sg * sg).sqrt();
                q[i] * c + s * g[i] * z[i]
            })
            .collect()
    };

    let mut jac = Array2::<f64>::zeros((n, p_s));
    for j in 0..p_s {
        let mut bs_plus = beta_s.to_vec();
        let mut bs_minus = beta_s.to_vec();
        bs_plus[j] += eps;
        bs_minus[j] -= eps;
        let ep = eta(&bs_plus);
        let em = eta(&bs_minus);
        for i in 0..n {
            jac[[i, j]] = (ep[i] - em[i]) / (2.0 * eps);
        }
    }
    jac
}

fn max_rel_error(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.iter()
        .zip(b.iter())
        .map(|(&av, &bv)| {
            let denom = av.abs().max(bv.abs()).max(1e-14);
            (av - bv).abs() / denom
        })
        .fold(0.0_f64, f64::max)
}

// ── BMS marginal block ────────────────────────────────────────────────────────

/// Issue #367 regression: a NONZERO slope offset (the fitted slope
/// baseline) makes g_i != 0 even at β = 0. The marginal block must still
/// return Ok at β = 0 with family_scalars = None — this is exactly the state
/// the pre-fit identifiability audit evaluates, and it used to error out.
#[test]
fn bms_marginal_block_beta_zero_nonzero_offset_self_computes_ok() {
    let mut rng = 0xC0FFEE_u64;
    let n = 15;
    let p_m = 3;
    let p_s = 4;
    let s = 0.9_f64;
    let marginal = Arc::new(random_design(n, p_m, &mut rng));
    let slope = Arc::new(random_design(n, p_s, &mut rng));
    let offset_m = Array1::zeros(n);
    // Nonzero slope offset == fitted slope baseline ⇒ g_i != 0 at β = 0.
    let offset_s = Array1::from_elem(n, 0.37_f64);
    let cb = BmsMarginalJacobian::new(
        Arc::clone(&marginal),
        Arc::clone(&slope),
        offset_m.clone(),
        offset_s.clone(),
        p_m,
    );
    let beta_zero = vec![0.0_f64; p_m + p_s];
    let state = FamilyLinearizationState {
        beta: &beta_zero,
        family_scalars: None,
        channel_hessian: None,
        probit_frailty_scale: s,
    };
    let jac = cb
        .effective_jacobian_at(&state)
        .expect("bms marginal: beta=0, nonzero offset, scalars=None must return Ok (issue #367)");
    assert_eq!(jac.shape(), &[n, p_m], "Jacobian must be n × p_m");

    // The self-computed value must equal the analytic c_i · M[i,:] with
    // c_i = sqrt(1 + (s·offset_s[i])²) at β = 0.
    for i in 0..n {
        let sg = s * offset_s[i];
        let c_i = (1.0 + sg * sg).sqrt();
        for j in 0..p_m {
            let expected = c_i * marginal[[i, j]];
            assert!(
                (jac[[i, j]] - expected).abs() < 1e-12,
                "marginal J[{i},{j}] = {} != c_i·M = {expected}",
                jac[[i, j]],
            );
        }
    }
}

#[test]
fn bms_marginal_block_beta_nonzero_scalars_none_fd_match() {
    let mut rng = 0xDEAD_u64;
    let n = 20;
    let p_m = 3;
    let p_s = 4;
    let s = 0.7_f64;
    let marginal = Arc::new(random_design(n, p_m, &mut rng));
    let slope = Arc::new(random_design(n, p_s, &mut rng));
    let offset_m = Array1::from_vec((0..n).map(|_| lcg_next(&mut rng) * 0.1).collect());
    let offset_s = Array1::from_vec((0..n).map(|_| lcg_next(&mut rng) * 0.1).collect());
    let z: Vec<f64> = (0..n).map(|_| lcg_next(&mut rng)).collect();
    let cb = BmsMarginalJacobian::new(
        Arc::clone(&marginal),
        Arc::clone(&slope),
        offset_m.clone(),
        offset_s.clone(),
        p_m,
    );

    let beta_m: Vec<f64> = (0..p_m).map(|_| lcg_next(&mut rng) * 0.5).collect();
    let beta_s: Vec<f64> = (0..p_s).map(|_| lcg_next(&mut rng) * 0.5).collect();
    let mut beta = beta_m.clone();
    beta.extend_from_slice(&beta_s);

    // No family_scalars: the block self-computes c_i from owned data.
    let state = FamilyLinearizationState {
        beta: &beta,
        family_scalars: None,
        channel_hessian: None,
        probit_frailty_scale: s,
    };
    let jac = cb
        .effective_jacobian_at(&state)
        .expect("bms marginal: beta nonzero, scalars=None must return Ok");

    assert_eq!(jac.shape(), &[n, p_m]);

    let fd = fd_marginal_jacobian(
        &marginal, &slope, &offset_m, &offset_s, &z, &beta_m, &beta_s, s,
    );
    let rel_err = max_rel_error(&jac, &fd);
    assert!(
        rel_err < 1e-5,
        "bms marginal Jacobian rel-error vs FD = {rel_err:.3e} (expected < 1e-5)"
    );
}

// ── BMS slope block ────────────────────────────────────────────────────────

/// Issue #367 regression for the slope block: nonzero slope offset at
/// β = 0 ⇒ g_i != 0, and the block must self-compute the full hyperbolic
/// factor (q_i·s²·g_i/c_i + s·z_i) with family_scalars = None rather than
/// erroring.
#[test]
fn bms_slope_block_beta_zero_nonzero_offset_self_computes_ok() {
    let mut rng = 0xABCD_u64;
    let n = 15;
    let p_m = 3;
    let p_s = 4;
    let s = 0.85_f64;
    let marginal = Arc::new(random_design(n, p_m, &mut rng));
    let slope = Arc::new(random_design(n, p_s, &mut rng));
    let offset_m = Array1::from_elem(n, 0.21_f64);
    let offset_s = Array1::from_elem(n, 0.41_f64);
    let z_vec: Vec<f64> = (0..n).map(|_| lcg_next(&mut rng)).collect();
    let z: Arc<Array1<f64>> = Arc::new(Array1::from(z_vec.clone()));
    let cb = BmsSlopeJacobian::new(
        Arc::clone(&marginal),
        Arc::clone(&slope),
        offset_m.clone(),
        offset_s.clone(),
        Arc::clone(&z),
        p_m,
    );
    let beta_zero = vec![0.0_f64; p_m + p_s];
    let state = FamilyLinearizationState {
        beta: &beta_zero,
        family_scalars: None,
        channel_hessian: None,
        probit_frailty_scale: s,
    };
    let jac = cb
        .effective_jacobian_at(&state)
        .expect("bms slope: beta=0, nonzero offset, scalars=None must return Ok (issue #367)");
    assert_eq!(jac.shape(), &[n, p_s], "Jacobian must be n × p_s");

    // Analytic check at β = 0: q_i = offset_m[i], g_i = offset_s[i].
    for i in 0..n {
        let q_i = offset_m[i];
        let g_i = offset_s[i];
        let sg = s * g_i;
        let c_i = (1.0 + sg * sg).sqrt();
        let factor = q_i * s * s * g_i / c_i + s * z_vec[i];
        for j in 0..p_s {
            let expected = factor * slope[[i, j]];
            assert!(
                (jac[[i, j]] - expected).abs() < 1e-12,
                "slope J[{i},{j}] = {} != factor·G = {expected}",
                jac[[i, j]],
            );
        }
    }
}

#[test]
fn bms_slope_block_beta_nonzero_scalars_none_fd_match() {
    let mut rng = 0xFACE_u64;
    let n = 20;
    let p_m = 3;
    let p_s = 4;
    let s = 0.8_f64;
    let marginal = Arc::new(random_design(n, p_m, &mut rng));
    let slope = Arc::new(random_design(n, p_s, &mut rng));
    let offset_m = Array1::from_vec((0..n).map(|_| lcg_next(&mut rng) * 0.1).collect());
    let offset_s = Array1::from_vec((0..n).map(|_| lcg_next(&mut rng) * 0.1).collect());
    let z_vec: Vec<f64> = (0..n).map(|_| lcg_next(&mut rng)).collect();
    let z_arc: Arc<Array1<f64>> = Arc::new(Array1::from(z_vec.clone()));
    let cb = BmsSlopeJacobian::new(
        Arc::clone(&marginal),
        Arc::clone(&slope),
        offset_m.clone(),
        offset_s.clone(),
        Arc::clone(&z_arc),
        p_m,
    );

    let beta_m: Vec<f64> = (0..p_m).map(|_| lcg_next(&mut rng) * 0.5).collect();
    let beta_s: Vec<f64> = (0..p_s).map(|_| lcg_next(&mut rng) * 0.5).collect();
    let mut beta = beta_m.clone();
    beta.extend_from_slice(&beta_s);

    // No family_scalars: the block self-computes q_i, g_i, c_i, z_i.
    let state = FamilyLinearizationState {
        beta: &beta,
        family_scalars: None,
        channel_hessian: None,
        probit_frailty_scale: s,
    };
    let jac = cb
        .effective_jacobian_at(&state)
        .expect("bms slope: beta nonzero, scalars=None must return Ok");

    assert_eq!(jac.shape(), &[n, p_s]);

    let fd = fd_slope_jacobian(
        &marginal, &slope, &offset_m, &offset_s, &z_vec, &beta_m, &beta_s, s,
    );
    let rel_err = max_rel_error(&jac, &fd);
    assert!(
        rel_err < 1e-5,
        "bms slope Jacobian rel-error vs FD = {rel_err:.3e} (expected < 1e-5)"
    );
}

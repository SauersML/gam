//! Unit tests for the REML outer engine.
//!
//! The single declaration of this module (`reml_outer_engine.rs`) is
//! `#[cfg(test)] mod tests;`, so the file is test-only. Declaring that scope
//! here with an inner attribute makes it a claim the compiler enforces rather
//! than a claim in a filename.
#![cfg(test)]

use super::*;

#[test]
fn firth_hard_pseudo_rank_is_invariant_to_competing_smoothing_strengths() {
    let design = array![[1.0, 0.0, 0.0]];
    let weak_penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let penalty_root = array![[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let structural_rank = super::super::outer_eval::objective::firth_penalized_structural_rank(
        &design.t().to_owned(),
        &penalty_root,
    )
    .expect("structural span rank");
    assert_eq!(structural_rank, 2, "a true structural alias must remain absent");

    for dominant_strength in [1.0, 1.0e8, 1.0e13] {
        let h = array![
            [dominant_strength, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0]
        ];
        let op = DenseSpectralOperator::from_symmetric_with_structural_rank(&h, structural_rank)
            .expect("hard-pseudo factorization");
        assert_eq!(op.active_rank(), 2);
        assert_relative_eq!(op.trace_hinv_product(&weak_penalty), 1.0, epsilon = 1e-12);
    }
}

use crate::estimate::smooth_floor_dp;
use approx::assert_relative_eq;
use gam_problem::{BlockLocalDrift, ContractedPsiSecondOrder, HessianOperator};
use ndarray::array;

#[test]
pub(crate) fn trace_matrix_product_iterator_matches_scalar_reference_bitwise() {
    let left = Array2::from_shape_fn((4, 4), |(i, j)| {
        ((i as f64 + 0.25) * 0.37 + (j as f64 + 0.5) * 0.19).sin()
    });
    let right = Array2::from_shape_fn((4, 4), |(i, j)| {
        ((i as f64 + 1.25) * 0.23 - (j as f64 + 0.75) * 0.41).cos()
    });
    let mut reference = 0.0_f64;
    for i in 0..left.nrows() {
        for j in 0..left.ncols() {
            reference += left[[i, j]] * right[[j, i]];
        }
    }

    assert_eq!(
        dense::trace_product(&left, &right).to_bits(),
        reference.to_bits()
    );
}

#[test]
pub(crate) fn block_local_bilinear_iterator_matches_scalar_reference_bitwise() {
    let local = Array2::from_shape_fn((4, 4), |(i, j)| {
        ((i as f64 + 0.1) * 0.29 - (j as f64 + 0.7) * 0.13).sin()
    });
    let op = BlockLocalDrift {
        local: local.clone(),
        start: 2,
        end: 6,
        total_dim: 8,
    };
    let v = Array1::from_shape_fn(8, |i| ((i as f64 + 0.4) * 0.31).cos());
    let u = Array1::from_shape_fn(8, |i| ((i as f64 + 0.8) * 0.17).sin());
    let mut reference = 0.0_f64;
    for row in 0..local.nrows() {
        let mut row_dot = 0.0;
        for col in 0..local.ncols() {
            row_dot += local[[row, col]] * v[op.start + col];
        }
        reference += u[op.start + row] * row_dot;
    }

    let got = op.bilinear_view(v.view(), u.view());
    assert_eq!(got.to_bits(), reference.to_bits());
}

#[test]
pub(crate) fn xt_logdet_kernel_diagonal_iterator_matches_scalar_reference() {
    struct FixedKernelHessian {
        pub(crate) kernel: Array2<f64>,
    }

    impl HessianFactorization for FixedKernelHessian {
        fn logdet(&self) -> f64 {
            0.0
        }

        fn trace_hinv_product(&self, a: &Array2<f64>) -> f64 {
            assert_eq!(a.raw_dim(), self.kernel.raw_dim());
            let mut trace = 0.0;
            for i in 0..a.nrows() {
                for j in 0..a.ncols() {
                    trace += self.kernel[[i, j]] * a[[j, i]];
                }
            }
            trace
        }

        fn solve(&self, rhs: &Array1<f64>) -> Array1<f64> {
            self.kernel.dot(rhs)
        }

        fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64> {
            self.kernel.dot(rhs)
        }

        fn active_rank(&self) -> usize {
            self.kernel.nrows()
        }

        fn dim(&self) -> usize {
            self.kernel.nrows()
        }
    }

    let x = Array2::from_shape_fn((5, 3), |(i, j)| {
        ((i as f64 + 0.5) * 0.21 + (j as f64 + 0.25) * 0.47).sin()
    });
    let kernel = array![[1.7, 0.2, -0.1], [0.2, 2.3, 0.4], [-0.1, 0.4, 1.9]];
    let op = FixedKernelHessian { kernel };
    let design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x.clone()));

    let got = HessianFactorization::xt_logdet_kernel_x_diagonal(&op, &design);
    let solved = op.solve_multi(&x.t().to_owned());
    for i in 0..x.nrows() {
        let mut reference = 0.0;
        for j in 0..x.ncols() {
            reference += x[[i, j]] * solved[[j, i]];
        }
        assert_eq!(got[i].to_bits(), reference.to_bits());
    }
}

#[test]
pub(crate) fn xt_projected_kernel_diagonal_iterator_matches_scalar_reference_bitwise() {
    let u_s = array![[0.8_f64, -0.2], [0.1, 0.9], [0.5, 0.3], [-0.4, 0.6]];
    let h_proj_inverse = array![[1.6_f64, -0.25], [-0.25, 2.1]];
    let subspace = PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((u_s.nrows(), 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: u_s.clone(),
        h_proj_inverse: h_proj_inverse.clone(),
        logdet_correction: 0.0,
    };
    let x = Array2::from_shape_fn((5, 4), |(i, j)| {
        ((i as f64 + 0.3) * 0.19 - (j as f64 + 0.6) * 0.37).sin()
    });
    let design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x.clone()));

    let got = subspace.xt_projected_kernel_x_diagonal(&design);
    let z = gam_linalg::faer_ndarray::fast_ab(&x, &u_s);
    for i in 0..x.nrows() {
        let row_z = z.row(i);
        let mut reference = 0.0;
        for a in 0..h_proj_inverse.nrows() {
            let mut inner = 0.0;
            for b in 0..h_proj_inverse.ncols() {
                inner += h_proj_inverse[[a, b]] * row_z[b];
            }
            reference += row_z[a] * inner;
        }
        assert_eq!(got[i].to_bits(), reference.to_bits());
    }
}

/// gam#2952: where the kernel drops a nonzero (here negative) eigenvalue, the cross term of the
/// exact second derivative of the kept-spectrum `log|M|₊` is `−tr(K E K G)` plus the kept–dropped
/// rotation. `M(s, t) = M₀ + s E + t G` has `M̈ = 0`, so the mixed derivative of `Σ_kept ln σ` is
/// that cross term alone, and a Richardson difference of the kept eigenvalues grades it.
#[test]
pub(crate) fn pseudo_logdet_cross_differentiates_the_kept_spectrum_logdet_2952() {
    let q0 = array![[0.8, -0.6, 0.0], [0.36, 0.48, -0.8], [0.48, 0.64, 0.6]];
    let m0 = q0.dot(&Array2::from_diag(&array![2.0, 0.9, -0.3])).dot(&q0.t());
    let e = array![[0.3, -0.2, 0.5], [-0.2, 0.1, 0.4], [0.5, 0.4, -0.6]];
    let g = array![[-0.1, 0.6, 0.2], [0.6, 0.3, -0.5], [0.2, -0.5, 0.4]];
    let kept_logdet = |s: f64, t: f64| {
        let m = &m0 + &(&e * s) + &(&g * t);
        let operator = DenseSpectralOperator::from_symmetric(&m).expect("symmetric fixture");
        let mut spectrum = operator.raw_spectrum().to_vec();
        spectrum.sort_by(|a, b| b.total_cmp(a));
        assert!(spectrum[2] < 0.0 && spectrum[1] > 0.0, "the kernel keeps the two positive pairs");
        spectrum[0].ln() + spectrum[1].ln()
    };
    let kernel = PenaltySubspaceTrace {
        u_s: q0.slice(ndarray::s![.., 0..2]).to_owned(),
        h_proj_inverse: array![[1.0 / 2.0, 0.0], [0.0, 1.0 / 0.9]],
        dropped_basis: q0.slice(ndarray::s![.., 2..3]).to_owned(),
        dropped_eigenvalues: array![-0.3],
        logdet_correction: 0.0,
    };
    let (reduced_e, reduced_g) = (kernel.reduce(&e), kernel.reduce(&g));
    let analytic = kernel
        .pseudo_logdet_cross(&reduced_e, &reduced_g, &kernel.couple_dropped(&e), &kernel.couple_dropped(&g))
        .expect("spectral kernel");
    let mixed = |h: f64| {
        (kept_logdet(h, h) - kept_logdet(h, -h) - kept_logdet(-h, h) + kept_logdet(-h, -h))
            / (4.0 * h * h)
    };
    let (coarse, fine) = (mixed(1.0e-3), mixed(5.0e-4));
    let difference = (4.0 * fine - coarse) / 3.0;
    let bar = (fine - coarse).abs() + 1.0e-8;
    assert!(
        (analytic - difference).abs() <= bar,
        "cross term {analytic} against the mixed difference {difference} (bar {bar})"
    );
    // Positive control: the kept–kept cross trace alone misses by far more than the bar.
    let kept_only = -kernel.trace_projected_logdet_cross_reduced(&reduced_e, &reduced_g);
    assert!(
        (kept_only - difference).abs() > 1.0e3 * bar,
        "positive control: −tr(K E K G) alone gives {kept_only} against {difference} (bar {bar})"
    );
}

#[test]
pub(crate) fn projected_logdet_cross_reduced_uses_trace_product_reference() {
    let kernel = PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((3, 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: Array2::<f64>::eye(3),
        h_proj_inverse: array![[1.4, 0.2, -0.1], [0.2, 1.9, 0.3], [-0.1, 0.3, 1.6]],
        logdet_correction: 0.0,
    };
    let ra = Array2::from_shape_fn((3, 3), |(i, j)| {
        ((i as f64 + 0.6) * 0.22 - (j as f64 + 0.3) * 0.35).sin()
    });
    let rb = Array2::from_shape_fn((3, 3), |(i, j)| {
        ((i as f64 + 0.1) * 0.41 + (j as f64 + 0.8) * 0.18).cos()
    });
    let left = kernel.h_proj_inverse.dot(&ra);
    let right = kernel.h_proj_inverse.dot(&rb);
    let mut reference = 0.0;
    for i in 0..left.nrows() {
        for j in 0..left.ncols() {
            reference += left[[i, j]] * right[[j, i]];
        }
    }

    let got = kernel.trace_projected_logdet_cross_reduced(&ra, &rb);
    assert_eq!(got.to_bits(), reference.to_bits());
}

#[test]
pub(crate) fn dense_spectral_rotated_cross_kernels_match_scalar_references_bitwise() {
    let h = array![[3.5, 0.4, -0.2], [0.4, 2.8, 0.3], [-0.2, 0.3, 2.2]];
    let op = DenseSpectralOperator::from_symmetric(&h).expect("spd fixture");
    let a_rot = Array2::from_shape_fn((3, 3), |(i, j)| {
        ((i as f64 + 0.2) * 0.31 + (j as f64 + 0.9) * 0.27).sin()
    });
    let b_rot = Array2::from_shape_fn((3, 3), |(i, j)| {
        ((i as f64 + 0.7) * 0.17 - (j as f64 + 0.4) * 0.43).cos()
    });

    let mut hinv_reference = 0.0;
    let mut logdet_reference = 0.0;
    let mut projected_reference = 0.0;
    for i in 0..op.n_dim {
        for j in 0..op.n_dim {
            hinv_reference += op.hinv_cross_kernel[[i, j]] * a_rot[[i, j]] * b_rot[[j, i]];
            logdet_reference += op.logdet_hessian_kernel[[i, j]] * a_rot[[i, j]] * b_rot[[j, i]];
            projected_reference += a_rot[[i, j]] * b_rot[[j, i]];
        }
    }

    assert_eq!(
        op.trace_hinv_product_cross_rotated(&a_rot, &b_rot)
            .to_bits(),
        hinv_reference.to_bits()
    );
    assert_eq!(
        op.trace_logdet_hessian_cross_rotated(&a_rot, &b_rot)
            .to_bits(),
        logdet_reference.to_bits()
    );
    assert_eq!(
        op.trace_projected_cross(&a_rot, &b_rot).to_bits(),
        projected_reference.to_bits()
    );
}

// ─── (a2) fused logdet-gradient is cancellation-free at the over-smoothing rail ───
//
// The ρ_k-gradient of the LAML `½·log|H|` cost carries
// `½·(tr(G_ε(H)·λ_k S_k) − rank(S_k))`. For a singleton penalty block at the
// over-smoothing rail (`λ_k → ∞`, `H ≈ λ_k S_k`) the trace approaches `rank`, so
// the NAIVE evaluation forms a ~rank-magnitude sum and subtracts the integer
// rank — the surviving O(1/λ_k) gradient is then decided by the last bits of a
// large accumulation and drifts with the host's summation order. The fused
// per-eigenpair reformulation
// (`fused_logdet_gradient_minus_rank_full_block`) never forms that large
// intermediate, so on IDENTICAL spectral inputs its result matches a
// compensated (Neumaier) reference to roundoff while the naive form's error is
// amplified by the cancellation ratio `rank/|gradient|`. Both errors are
// measured against the SAME eigendecomposition, so the eigensolver's own error
// is common-mode and cancels — the ratio isolates the summation cure alone.
#[test]
pub(crate) fn fused_rail_logdet_gradient_beats_naive_trace_minus_rank_on_identical_spectrum() {
    // Deep-rail 1×1 singleton block at coord 0: H[0,0] ≈ λ·s dominates a small,
    // well-conditioned data Hessian on the remaining coordinates.
    let p = 4usize;
    let s_scalar = 3.0_f64;
    let lambda = 1.0e6_f64;
    let mut h = array![
        [0.9_f64, 0.10, -0.05, 0.02],
        [0.10, 1.30, 0.08, -0.04],
        [-0.05, 0.08, 1.10, 0.06],
        [0.02, -0.04, 0.06, 0.80],
    ];
    h[[0, 0]] += lambda * s_scalar;
    let op = DenseSpectralOperator::from_symmetric(&h).expect("rail SPD fixture");
    assert_eq!(
        op.active_rank(),
        p,
        "smooth mode keeps the complete eigenbasis"
    );

    let s_block = array![[s_scalar]];

    // Naive production form: full trace, then subtract the integer rank.
    let naive = op.trace_logdet_block_local(&s_block, lambda, 0, 1) - 1.0;
    // Fused production form.
    let fused = op.fused_logdet_gradient_minus_rank_full_block(0, &s_block, 0, 1, lambda);

    // Compensated (Neumaier) reference over the SAME per-eigenpair terms the
    // fused method sums naively — the ground truth for the gradient value.
    let g_block = op.g_factor.slice(ndarray::s![0..1, ..]);
    let u_block = op.eigenvectors.slice(ndarray::s![0..1, ..]);
    let sg = s_block.dot(&g_block);
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for j in 0..op.n_dim {
        let s_term: f64 = sg
            .column(j)
            .iter()
            .zip(g_block.column(j).iter())
            .map(|(&a, &b)| a * b)
            .sum();
        let p_term: f64 = u_block.column(j).iter().map(|&u| u * u).sum();
        let d = lambda * s_term - p_term;
        let t = sum + d;
        if sum.abs() >= d.abs() {
            comp += (sum - t) + d;
        } else {
            comp += (d - t) + sum;
        }
        sum = t;
    }
    let reference = sum + comp;

    let err_naive = (naive - reference).abs();
    let err_fused = (fused - reference).abs();
    // Cancellation ratio of the naive form: |large canceling term| / |gradient|.
    let cancellation = op.trace_logdet_block_local(&s_block, lambda, 0, 1).abs()
        / reference.abs().max(f64::MIN_POSITIVE);
    eprintln!(
        "[FUSED-RAIL] reference={reference:.6e} naive={naive:.6e} fused={fused:.6e} \
         err_naive={err_naive:.3e} err_fused={err_fused:.3e} cancellation={cancellation:.3e}"
    );

    // Value identity: the reformulation must not move the derivative.
    assert!(
        (fused - naive).abs() <= 1.0e-6 * (1.0 + reference.abs()),
        "fused and naive rail gradient disagree beyond roundoff: fused={fused:.6e} naive={naive:.6e}"
    );
    // The fused form matches the compensated reference to roundoff.
    assert!(
        err_fused <= 1.0e-14 * (1.0 + reference.abs()),
        "fused rail gradient not accurate to roundoff vs compensated reference: err_fused={err_fused:.3e}"
    );
    // The naive form is genuinely in the cancellation regime here.
    assert!(
        cancellation >= 1.0e4,
        "fixture is not deep enough to exercise the cancellation: ratio={cancellation:.3e}"
    );
    // The witness: fusing the subtraction cuts the error by at least two orders
    // of magnitude (in practice ~cancellation×). This is the 2e4 → O(1)
    // effective-amplification drop that stabilizes cross-host |Pg| certification.
    assert!(
        err_naive >= 100.0 * err_fused.max(f64::MIN_POSITIVE),
        "fused reformulation did not reduce the summation error: err_naive={err_naive:.3e} err_fused={err_fused:.3e}"
    );
}

// ─── (#2348) fused logdet-HESSIAN diagonal is cancellation-free at the rail ───
//
// The ρ_k-DIAGONAL of the LAML `½·log|H|` Hessian carries
// `½·(tr(G_ε·λ_k S_k) + Γ-cross(λ_k S_k, λ_k S_k))`. At the over-smoothing rail
// the two aggregates approach +rank and −rank while their sum's true value is
// the O(1/λ_k) tail curvature `+c·e^{−ρ}` — the SECOND-order instance of the
// #2298 rail cancellation. The naive difference of two rank-sized sums loses
// the value (and routinely its SIGN: #2348's decline evidence measured
// `H_kk ≈ g` with the gradient's own sign, `hessian_psd=NO` at every deep-λ
// point). `fused_logdet_hessian_diagonal_block` pairs each diagonal eigenterm
// with its own cross share via the residual `b_a = σ_a − Ã_aa`, keeping every
// intermediate at the true scale.
#[test]
pub(crate) fn fused_rail_logdet_hessian_diagonal_beats_naive_and_restores_tail_sign() {
    // Deep-rail 1×1 singleton block at coord 0 (same fixture family as the
    // gradient witness): H[0,0] ≈ λ·s dominates a small SPD data Hessian.
    let s_scalar = 3.0_f64;
    let lambda = 1.0e6_f64;
    let mut h = array![
        [0.9_f64, 0.10, -0.05, 0.02],
        [0.10, 1.30, 0.08, -0.04],
        [-0.05, 0.08, 1.10, 0.06],
        [0.02, -0.04, 0.06, 0.80],
    ];
    h[[0, 0]] += lambda * s_scalar;
    let op = DenseSpectralOperator::from_symmetric(&h).expect("rail SPD fixture");
    let p = op.n_dim;
    assert_eq!(
        op.active_rank(),
        p,
        "smooth mode keeps the complete eigenbasis"
    );

    let s_block = array![[s_scalar]];
    // Full-space drift A = λ_k S_k for the naive cross contraction.
    let mut a_dense = Array2::<f64>::zeros((p, p));
    a_dense[[0, 0]] = lambda * s_scalar;

    // Naive production form: rank-sized base trace plus rank-sized cross trace.
    let base = op.trace_logdet_block_local(&s_block, lambda, 0, 1);
    let cross = op.trace_logdet_hessian_cross(&a_dense, &a_dense);
    let naive = base + cross;
    // Fused production form.
    let fused = op.fused_logdet_hessian_diagonal_block(&s_block, 0, 1, lambda);

    // Compensated (Neumaier) reference over the SAME per-eigenpair fused terms —
    // the ground truth for the diagonal value on this eigendecomposition.
    let u_block = op.eigenvectors.slice(ndarray::s![0..1, ..]);
    let su = s_block.dot(&u_block);
    let mut a_tilde = u_block.t().dot(&su);
    a_tilde.mapv_inplace(|v| v * lambda);
    let four_eps_sq = 4.0 * op.epsilon * op.epsilon;
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let add = |d: f64, sum: &mut f64, comp: &mut f64| {
        let t = *sum + d;
        if sum.abs() >= d.abs() {
            *comp += (*sum - t) + d;
        } else {
            *comp += (d - t) + *sum;
        }
        *sum = t;
    };
    for a in 0..p {
        let sigma = op.raw_eigenvalues[a];
        let disc = sigma * sigma + four_eps_sq;
        let phi_prime = 1.0 / disc.sqrt();
        let t_aa = a_tilde[[a, a]];
        let residual = sigma - t_aa;
        add(
            phi_prime * t_aa * (sigma * residual + four_eps_sq) / disc,
            &mut sum,
            &mut comp,
        );
        for b in 0..p {
            if b == a {
                continue;
            }
            let c = a_tilde[[a, b]];
            add(
                op.logdet_hessian_kernel[[a, b]] * c * c,
                &mut sum,
                &mut comp,
            );
        }
    }
    let reference = sum + comp;

    let err_naive = (naive - reference).abs();
    let err_fused = (fused - reference).abs();
    // Cancellation ratio: |large canceling aggregate| / |true curvature|.
    let cancellation = base.abs() / reference.abs().max(f64::MIN_POSITIVE);
    eprintln!(
        "[FUSED-RAIL-H] reference={reference:.6e} naive={naive:.6e} fused={fused:.6e} \
         err_naive={err_naive:.3e} err_fused={err_fused:.3e} cancellation={cancellation:.3e}"
    );

    // The tail curvature of ½log|H| at a deep rail over an SPD residual is
    // strictly POSITIVE (scalar model: λs·b/(λs+b)² > 0) — the sign the naive
    // aggregate surrenders on real fixtures.
    assert!(
        reference > 0.0 && fused > 0.0,
        "deep-rail logdet diagonal must be positive: reference={reference:.6e} fused={fused:.6e}"
    );
    // Value identity: the reassociation must not move the derivative.
    assert!(
        (fused - naive).abs() <= 1.0e-6 * (1.0 + reference.abs()),
        "fused and naive rail diagonals disagree beyond roundoff: fused={fused:.6e} naive={naive:.6e}"
    );
    // The fused form matches the compensated reference to roundoff.
    assert!(
        err_fused <= 1.0e-14 * (1.0 + reference.abs()),
        "fused rail diagonal not accurate to roundoff vs compensated reference: err_fused={err_fused:.3e}"
    );
    // The naive form is genuinely in the cancellation regime here.
    assert!(
        cancellation >= 1.0e4,
        "fixture is not deep enough to exercise the cancellation: ratio={cancellation:.3e}"
    );
    assert!(
        err_naive >= 100.0 * err_fused.max(f64::MIN_POSITIVE),
        "fused reformulation did not reduce the summation error: err_naive={err_naive:.3e} err_fused={err_fused:.3e}"
    );
}

// ─── Rank-deficient fused rail gradient (#2331) ─────────────────────
//
// The survival transformation / competing-risks lanes carry SINGLETON penalty
// blocks whose `S_k` is rank-deficient (a spline curvature / difference penalty
// with a structural null space, so `width > rank`). The det derivative is still
// the integer `rank(S_k)`, but the full-rank fusion subtracts the block WIDTH,
// so those coordinates were excluded from the fused branch (issue #2298) and
// took the naive `tr(G_ε λS) − rank` path — the exact over-smoothing-rail
// cancellation the fusion is designed to reduce. `fused_..._rank_deficient_block`
// distributes the `−rank` over the RANGE PROJECTOR `P_{S_k}` instead of the
// block identity, so `Σ_j p_term = rank` (not width) and the subtraction is
// matched eigenpair-by-eigenpair. This pins: (1) the projector-mass identity,
// (2) value identity with the naive trace − rank, (3) accuracy against a
// compensated reference within a scale-derived roundoff budget, and (4) the
// deterministic representable-resolution gap opened by the deep-rail
// cancellation. It deliberately does not order two realized errors once both
// lie at that roundoff floor.
#[test]
pub(crate) fn fused_rank_deficient_rail_gradient_preserves_value_and_projector_identities() {
    use faer::Side;
    // 3-wide second-difference penalty on block [0..3]: rank 2, null space is
    // the constant vector [1,1,1] — the canonical rank-deficient smooth penalty.
    let s_block = array![[1.0_f64, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0],];
    let range_root = array![[1.0_f64, -1.0, 0.0], [0.0, 1.0, -1.0]];
    let width = 3usize;
    let rank = 2usize;
    let p = 5usize;
    let lambda = 1.0e6_f64;

    // Well-conditioned data Hessian on all coordinates; the penalty drives the
    // block [0..3] deep into the over-smoothing rail.
    let mut h = array![
        [0.90_f64, 0.10, -0.05, 0.02, 0.01],
        [0.10, 1.30, 0.08, -0.04, 0.03],
        [-0.05, 0.08, 1.10, 0.06, -0.02],
        [0.02, -0.04, 0.06, 0.80, 0.05],
        [0.01, 0.03, -0.02, 0.05, 1.20],
    ];
    for i in 0..width {
        for j in 0..width {
            h[[i, j]] += lambda * s_block[[i, j]];
        }
    }
    let op = DenseSpectralOperator::from_symmetric(&h).expect("rail SPD fixture");
    assert_eq!(
        op.active_rank(),
        p,
        "smooth mode keeps the complete eigenbasis"
    );

    // Production naive form: full block trace, then subtract the integer rank.
    let trace = op.trace_logdet_block_local(&s_block, lambda, 0, width);
    let naive = trace - rank as f64;
    // Production fused (rank-deficient) form.
    let fused = op.fused_logdet_gradient_minus_rank_from_root_chart(
        0,
        &s_block,
        &range_root,
        0,
        width,
        lambda,
    );

    // Compensated (Neumaier) reference over mathematically equivalent
    // per-eigenpair terms, with an independently constructed range basis. The
    // `−rank` share is the range-projector mass `‖Qᵀ u_j^{blk}‖²`.
    let (evals, evecs) = s_block
        .eigh(Side::Lower)
        .expect("s_block eigendecomposition");
    let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
    let tol = (width as f64) * f64::EPSILON * max_ev.max(1e-12);
    let active: Vec<usize> = evals
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > tol)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        active.len(),
        rank,
        "second-difference penalty must be rank {rank}"
    );

    let g_block = op.g_factor.slice(ndarray::s![0..width, ..]);
    let u_block = op.eigenvectors.slice(ndarray::s![0..width, ..]);
    let sg = s_block.dot(&g_block);
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut proj_mass_total = 0.0_f64;
    for j in 0..op.n_dim {
        let s_term: f64 = sg
            .column(j)
            .iter()
            .zip(g_block.column(j).iter())
            .map(|(&a, &b)| a * b)
            .sum();
        // p_term = ‖Qᵀ u_j^{blk}‖² over the range basis Q.
        let mut p_term = 0.0_f64;
        for &idx in &active {
            let mut acc = 0.0_f64;
            for local in 0..width {
                acc += evecs[[local, idx]] * u_block[[local, j]];
            }
            p_term += acc * acc;
        }
        proj_mass_total += p_term;
        let d = lambda * s_term - p_term;
        let t = sum + d;
        if sum.abs() >= d.abs() {
            comp += (sum - t) + d;
        } else {
            comp += (d - t) + sum;
        }
        sum = t;
    }
    let reference = sum + comp;

    // The range-projector shares sum to the RANK (not the width): this is the
    // exact identity that makes the fused `−rank` correct for a deficient block.
    assert!(
        (proj_mass_total - rank as f64).abs() <= 1e-12 * (1.0 + rank as f64),
        "range-projector masses must sum to rank: got {proj_mass_total:.6e} vs {rank}"
    );

    let err_naive = (naive - reference).abs();
    let err_fused = (fused - reference).abs();
    let cancellation = trace.abs() / reference.abs().max(f64::MIN_POSITIVE);
    let ulp_above = |value: f64| {
        let magnitude = value.abs();
        assert!(
            magnitude.is_finite() && magnitude < f64::MAX,
            "ULP fixture requires a finite non-maximal value, got {value}"
        );
        f64::from_bits(magnitude.to_bits() + 1) - magnitude
    };
    // The naive form materializes two rank-sized operands. Their coarser local
    // lattice, not the answer's own ULP, is the honest accuracy currency for
    // comparing independently rounded eigenspace constructions. Allow one
    // such lattice step for each of the `p` eigenpair reductions.
    let aggregate_scale = trace.abs().max(rank as f64);
    let aggregate_resolution = ulp_above(aggregate_scale);
    let answer_resolution = ulp_above(reference);
    let resolution_gap = aggregate_resolution / answer_resolution;
    let roundoff_budget = (p as f64) * aggregate_resolution;
    eprintln!(
        "[FUSED-RANKDEF] reference={reference:.6e} naive={naive:.6e} fused={fused:.6e} \
         err_naive={err_naive:.3e} err_fused={err_fused:.3e} \
         cancellation={cancellation:.3e} aggregate_ulp={aggregate_resolution:.3e} \
         answer_ulp={answer_resolution:.3e} resolution_gap={resolution_gap:.3e} \
         roundoff_budget={roundoff_budget:.3e}"
    );

    // Value identity: the reformulation must not move the derivative.
    assert!(
        (fused - naive).abs() <= roundoff_budget,
        "fused and naive rank-deficient rail gradient disagree beyond the \
         scale-derived roundoff budget: fused={fused:.6e} naive={naive:.6e} \
         budget={roundoff_budget:.3e}"
    );
    // The fused form matches the independently constructed compensated
    // reference within the same scale-derived roundoff budget.
    assert!(
        err_fused <= roundoff_budget,
        "fused rank-deficient rail gradient exceeds its scale-derived roundoff \
         budget: err_fused={err_fused:.3e} budget={roundoff_budget:.3e}"
    );
    // The fixture is genuinely in the cancellation regime.
    assert!(
        cancellation >= 1.0e4,
        "fixture is not deep enough to exercise the cancellation: ratio={cancellation:.3e}"
    );
    // For normalized binary64 values, an ULP ratio follows the exponent ratio
    // while the significand ratio lies in [1/2, 2). Therefore the lattice gap
    // must be at least half the measured magnitude cancellation. Unlike an
    // ordering of two floor-sized realized errors, this statement is
    // deterministic across valid rounding outcomes.
    assert!(
        resolution_gap >= 0.5 * cancellation,
        "aggregate/answer resolution gap does not reflect the cancellation: \
         gap={resolution_gap:.3e} cancellation={cancellation:.3e}"
    );
}

// ─── The canonical root, not Gram roundoff, owns structural rank ────────────
#[test]
pub(crate) fn fused_rank_projector_uses_root_chart_when_gram_leaks_into_nullspace() {
    use gam_linalg::faer_ndarray::FaerEigh;

    let range_root = array![[1.0_f64, 1.0]];
    let mut s_block = range_root.t().dot(&range_root);
    // Emulate the null-direction leakage produced when a transformed root is
    // materialized as RᵀR. The Gram now looks numerically rank 2 even though
    // the canonical coordinate remains structurally rank 1.
    s_block[[0, 0]] += 1.0e-12;
    let (evals, _) = s_block
        .eigh(faer::Side::Lower)
        .expect("leaky Gram eigendecomposition");
    let old_tol = 2.0 * f64::EPSILON * evals[1].max(1.0e-12);
    assert!(
        evals[0] > old_tol,
        "fixture must promote the structural zero under Gram-based rank discovery"
    );

    let lambda = 10.0_f64;
    let mut h = Array2::<f64>::eye(2);
    h.scaled_add(lambda, &s_block);
    let op = DenseSpectralOperator::from_symmetric(&h).expect("leaky Gram Hessian");
    let naive = op.trace_logdet_block_local(&s_block, lambda, 0, 2) - 1.0;
    let fused =
        op.fused_logdet_gradient_minus_rank_from_root_chart(0, &s_block, &range_root, 0, 2, lambda);
    assert!(
        (fused - naive).abs() <= 1.0e-12 * (1.0 + naive.abs()),
        "root-chart fusion must subtract structural rank 1: fused={fused:.15e} naive={naive:.15e}"
    );
}

// ─── Fused rank-deficient reduces to the full-rank fusion on a full-rank block ─
//
// The rank-deficient method is the strict generalization of the full-rank one:
// when `S_k` is full rank the range projector `P_{S_k}` IS the block identity,
// so both must return the identical value. This guards against the two code
// paths drifting apart.
#[test]
pub(crate) fn fused_rank_deficient_matches_full_block_on_full_rank_penalty() {
    let s_block = array![[2.0_f64, 0.3], [0.3, 1.5]];
    let lambda = 4.0e3_f64;
    let mut h = array![
        [1.10_f64, 0.05, 0.02],
        [0.05, 0.90, -0.03],
        [0.02, -0.03, 1.25],
    ];
    for i in 0..2 {
        for j in 0..2 {
            h[[i, j]] += lambda * s_block[[i, j]];
        }
    }
    let op = DenseSpectralOperator::from_symmetric(&h).expect("full-rank fixture");
    let full = op.fused_logdet_gradient_minus_rank_full_block(0, &s_block, 0, 2, lambda);
    let deficient = op.fused_logdet_gradient_minus_rank_from_root_chart(
        0,
        &s_block,
        &Array2::<f64>::eye(2),
        0,
        2,
        lambda,
    );
    assert!(
        (full - deficient).abs() <= 1e-12 * (1.0 + full.abs()),
        "rank-deficient fusion diverged from full-rank fusion on a full-rank block: \
         full={full:.6e} deficient={deficient:.6e}"
    );
}

// ─── General weighted fused kernel for FRACTIONAL det derivatives (#2331) ───
//
// When penalty blocks overlap (a full-span stabilization ridge, coalesced
// same-span pairs, or any joint-normalizer coupling), the det derivative
// `det1[k] = λ_k·tr(S_λ⁺ S_k)` is FRACTIONAL — not the integer rank of `S_k` — so
// neither integer-`−rank` fusion applies. `fused_logdet_gradient_weighted_block`
// distributes `−det1[k]` over the joint range chart `W_S` (`W_S W_Sᵀ = S_λ⁺`) as
// `w_jk = λ_k·u_jᵀ S_λ⁺ S_k u_j`. This harness pins, for a railed target
// coordinate: (1) `Σ_j w_jk = det1[k]`, (2) value identity with the naive
// `tr(G_ε λS_k) − det1[k]`, (3) the fused value matches a compensated (Neumaier)
// reference to roundoff, and (4) the naive form's error is ≥100× larger (it is
// in the cancellation regime). Fixtures: rank-deficient target, full-span ridge
// overlap (the #2298 survival shape), and a coalesced same-span pair.
fn assert_weighted_fused_kernel_gate(
    h: &Array2<f64>,
    s_k_full: &[Array2<f64>],
    lambdas: &[f64],
    target: usize,
) {
    let p = h.nrows();
    let op = DenseSpectralOperator::from_symmetric(h).expect("SPD fixture");
    assert_eq!(
        op.active_rank(),
        p,
        "smooth mode keeps the complete eigenbasis"
    );

    // Joint penalty S_λ = Σ λ_l S_l and its whitening W_S (W_S W_Sᵀ = S_λ⁺),
    // sourced from the same PenaltyPseudologdet the cost path uses.
    let mut s_lambda = Array2::<f64>::zeros((p, p));
    for (l, s) in s_k_full.iter().enumerate() {
        s_lambda.scaled_add(lambdas[l], s);
    }
    let pld =
        super::super::penalty_logdet::PenaltyPseudologdet::from_assembled(s_lambda.clone(), None)
            .expect("joint penalty pseudologdet");
    let ws = &pld.w_factor;
    let (det1, _det2) = pld.rho_derivatives(s_k_full, lambdas);
    let det1_k = det1[target];
    // This gate is only meaningful when det1[k] is genuinely fractional.
    assert!(
        (det1_k - det1_k.round()).abs() > 1e-6,
        "fixture target det1[{target}]={det1_k:.6e} is (near) integer — not a joint/fractional case"
    );

    // Production naive: full block trace, then subtract the fractional det1.
    let naive = op.trace_logdet_block_local(&s_k_full[target], lambdas[target], 0, p) - det1_k;
    // Production weighted fused.
    let (fused, weight_sum) =
        op.fused_logdet_gradient_weighted_block(0, &s_k_full[target], 0, p, lambdas[target], ws);

    // (1) The per-direction weights sum to the cost's det derivative.
    assert!(
        (weight_sum - det1_k).abs() <= 1e-9 * (1.0 + det1_k.abs()),
        "Σ_j w_jk must equal det1[k]: got {weight_sum:.9e} vs {det1_k:.9e}"
    );

    // Compensated (Neumaier) reference over the SAME per-eigenpair terms the
    // fused method sums naively — ground truth for the gradient value.
    let g_block = op.g_factor.slice(ndarray::s![0..p, ..]);
    let sg = s_k_full[target].dot(&g_block);
    let s_k_u = s_k_full[target].dot(&op.eigenvectors);
    let wt_u = gam_linalg::faer_ndarray::fast_atb(ws, &op.eigenvectors);
    let wt_sku = gam_linalg::faer_ndarray::fast_atb(ws, &s_k_u);
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for j in 0..op.n_dim {
        let trace_j = lambdas[target]
            * sg.column(j)
                .iter()
                .zip(g_block.column(j).iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>();
        let w_j = lambdas[target]
            * wt_u
                .column(j)
                .iter()
                .zip(wt_sku.column(j).iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>();
        let d = trace_j - w_j;
        let t = sum + d;
        if sum.abs() >= d.abs() {
            comp += (sum - t) + d;
        } else {
            comp += (d - t) + sum;
        }
        sum = t;
    }
    let reference = sum + comp;

    let err_naive = (naive - reference).abs();
    let err_fused = (fused - reference).abs();
    let cancellation = op
        .trace_logdet_block_local(&s_k_full[target], lambdas[target], 0, p)
        .abs()
        / reference.abs().max(f64::MIN_POSITIVE);
    eprintln!(
        "[FUSED-WEIGHTED] det1={det1_k:.6e} reference={reference:.6e} naive={naive:.6e} \
         fused={fused:.6e} err_naive={err_naive:.3e} err_fused={err_fused:.3e} \
         cancellation={cancellation:.3e}"
    );

    // (2) Value identity: the reformulation must not move the derivative.
    assert!(
        (fused - naive).abs() <= 1.0e-6 * (1.0 + reference.abs()),
        "weighted fused and naive disagree beyond roundoff: fused={fused:.6e} naive={naive:.6e}"
    );
    // (3) Fused matches the compensated reference to roundoff.
    assert!(
        err_fused <= 1.0e-13 * (1.0 + reference.abs()),
        "weighted fused not accurate to roundoff: err_fused={err_fused:.3e}"
    );
    // Fixture is genuinely in the cancellation regime.
    assert!(
        cancellation >= 1.0e4,
        "fixture is not deep enough to exercise the cancellation: ratio={cancellation:.3e}"
    );
    // (4) The witness: fusing the subtraction cuts the summation error ≥100×.
    assert!(
        err_naive >= 100.0 * err_fused.max(f64::MIN_POSITIVE),
        "weighted fusion did not reduce the summation error: \
         err_naive={err_naive:.3e} err_fused={err_fused:.3e}"
    );
}

fn second_difference_root(p: usize) -> Array2<f64> {
    let mut d2 = Array2::<f64>::zeros((p.saturating_sub(2), p));
    for i in 0..p.saturating_sub(2) {
        d2[[i, i]] = 1.0;
        d2[[i, i + 1]] = -2.0;
        d2[[i, i + 2]] = 1.0;
    }
    d2
}

fn second_difference_penalty(p: usize) -> Array2<f64> {
    // S = D₂ᵀD₂ with structural root D₂: rank p-2 and null space
    // {constant, linear}. Keep D₂ available because its row chart is the
    // authoritative range representation; S must not be asked to rediscover it.
    let d2 = second_difference_root(p);
    d2.t().dot(&d2)
}

fn small_data_hessian(p: usize) -> Array2<f64> {
    // Fixed well-conditioned SPD data-curvature floor.
    Array2::from_shape_fn((p, p), |(i, j)| {
        if i == j {
            0.7 + 0.1 * (i as f64)
        } else {
            0.03 / (1.0 + (i as f64 - j as f64).abs())
        }
    })
}

#[test]
pub(crate) fn weighted_fused_kernel_rank_deficient_target_beats_naive() {
    let p = 6usize;
    let s0 = second_difference_penalty(p); // rank-deficient target
    let s1 = Array2::<f64>::eye(p); // full-span coupling ⇒ det1[0] fractional
    // The coupling must be strong enough for a genuinely fractional det1[0]:
    // `det1[0] = rank − Σᵢ λ₁/(λ₀μᵢ + λ₁)` over S₀'s nonzero eigenvalues μᵢ, so
    // the fractional part is ≈ (λ₁/λ₀)·Σ 1/μᵢ. It must clear the harness's
    // 1e-6 near-integer guard while keeping the cancellation ratio ≥ 1e4
    // (fraction ≲ rank/1e4) — a window the old λ₁ = 0.1 missed entirely
    // (fraction ≈ 3e-7, below the guard: the fixture never reached the joint
    // regime it exists to pin). λ₁ = 20 puts the fraction at ~7e-5, well
    // inside both bounds.
    let lambdas = [1.0e6_f64, 20.0];
    let mut h = small_data_hessian(p);
    h.scaled_add(lambdas[0], &s0);
    h.scaled_add(lambdas[1], &s1);
    assert_weighted_fused_kernel_gate(&h, &[s0, s1], &lambdas, 0);
}

#[test]
pub(crate) fn weighted_fused_kernel_full_span_ridge_overlap_beats_naive() {
    // The #2298 survival shape: a smoothing block on [0..4] plus a FULL-SPAN
    // identity stabilization ridge over [0..6].
    let p = 6usize;
    let mut s0 = Array2::<f64>::zeros((p, p));
    let block = second_difference_penalty(4);
    s0.slice_mut(ndarray::s![0..4, 0..4]).assign(&block);
    let ridge = Array2::<f64>::eye(p);
    // Same fractional-window arithmetic as the rank-deficient fixture above:
    // the old λ₁ = 1e-2 left det1[0]'s fractional part at ~1e-8 — far below the
    // 1e-6 near-integer guard, so the fixture self-refused from birth. λ₁ = 50
    // puts the fraction at ~3.5e-5 with a cancellation ratio ~6e4.
    let lambdas = [1.0e6_f64, 50.0];
    let mut h = small_data_hessian(p);
    h.scaled_add(lambdas[0], &s0);
    h.scaled_add(lambdas[1], &ridge);
    assert_weighted_fused_kernel_gate(&h, &[s0, ridge], &lambdas, 0);
}

#[test]
pub(crate) fn weighted_fused_kernel_coalesced_same_span_pair_beats_naive() {
    // Two DIFFERENT penalties on the SAME span [0..5] (coalesced): a curvature
    // penalty and a first-difference penalty.
    let p = 5usize;
    let s0 = second_difference_penalty(p);
    let mut d1 = Array2::<f64>::zeros((p - 1, p));
    for i in 0..p - 1 {
        d1[[i, i]] = 1.0;
        d1[[i, i + 1]] = -1.0;
    }
    let s1 = d1.t().dot(&d1);
    let lambdas = [1.0e6_f64, 3.0];
    let mut h = small_data_hessian(p);
    h.scaled_add(lambdas[0], &s0);
    h.scaled_add(lambdas[1], &s1);
    assert_weighted_fused_kernel_gate(&h, &[s0, s1], &lambdas, 0);
}

/// Three groups of modes: 20 under a penalty of 1e12, 279 under one of 8, and one that the second
/// penalty holds at 8e-4 only. The assembled `Σ λ_k S_k` rounds the last one away. The criterion's
/// `log|S|₊` counts it, so the gradient has to count it as well: it was ½ too high, and a search
/// could not end where the criterion is flat.
#[test]
fn a_mode_lost_in_the_assembled_penalty_stays_in_the_smoothing_gradient() {
    let p = 300usize;
    let rho = [12.0 * std::f64::consts::LN_10, 8.0_f64.ln()];
    let lambdas = rho.map(f64::exp);
    let direction = Array1::from_shape_fn(p, |i| (1.0 + i as f64).sqrt());
    let turn = Array2::<f64>::eye(p)
        - Array2::from_shape_fn((p, p), |(i, j)| {
            2.0 * direction[i] * direction[j] / direction.dot(&direction)
        });
    let first = turn.slice(ndarray::s![..20, ..]).to_owned();
    let mut second = turn.slice(ndarray::s![20.., ..]).to_owned();
    second.row_mut(279).mapv_inplace(|v| 1e-2 * v);
    let assembled = first.t().dot(&first) * lambdas[0] + second.t().dot(&second) * lambdas[1];
    let lossy = super::super::penalty_logdet::PenaltyPseudologdet::from_assembled(
        assembled.clone(),
        None,
    )
    .expect("the assembled penalty");
    assert_eq!(lossy.rank(), p - 1, "the assembled penalty has to lose the weak mode");

    let solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: -5.0,
        penalty_quadratic: 0.0,
        hessian_op: Arc::new(
            DenseSpectralOperator::from_symmetric(&(assembled + Array2::<f64>::eye(p)))
                .expect("a positive definite Hessian"),
        ),
        mode_response_op: None,
        beta: Array1::zeros(p),
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(first),
            PenaltyCoordinate::from_dense_root(second),
        ],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 20.0 * rho[0] + 280.0 * rho[1] + 1e-4_f64.ln(),
            first: array![20.0, 280.0],
            second: None,
        },
        deriv_provider: Box::new(GaussianDerivatives),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 1000,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::ProfiledGaussian,
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };
    let gradient = reml_laml_evaluate(&solution, &rho, EvalMode::ValueAndGradient, None)
        .expect("the criterion")
        .gradient
        .expect("its gradient");
    let share = |penalty: f64| penalty / (penalty + 1.0);
    let expected = [
        10.0 * (share(lambdas[0]) - 1.0),
        0.5 * (279.0 * share(lambdas[1]) + share(1e-4 * lambdas[1]) - 280.0),
    ];
    // The assembled Hessian itself moves the second one by a few thousandths.
    for (found, expected) in gradient.iter().zip(expected) {
        assert!(
            (found - expected).abs() < 0.05,
            "the smoothing gradient is {gradient:?}, not {expected}"
        );
    }
}

// ─── #2354: fused rank-deficient logdet-gradient matches a central difference
// of the HardPseudo cost across a masked null space ───
//
// A ρ-dependent fixture `H(ρ) = M + exp(ρ)·S` whose masked eigenpair is STABLE
// across ρ, so `log|H(ρ)|₊` is a smooth function of ρ and a valid
// central-difference target. `M = I − (1−τ)·v vᵀ` has curvature `τ = 1e-12 ≪ ε`
// along a single unit direction `v` and `1` elsewhere; `v = [1,1,1,0,0]/√3` is
// the constant-on-block null vector of the 3-wide second-difference penalty
// (`S v = 0`), so `H(ρ) v = M v = τ v` at EVERY ρ — the masked eigenpair never
// moves, the active set is stable, and `v` carries full mass on the block
// `[0..3]` (the masked/active completeness split is non-vacuous). This pins that
// the fused rank-deficient reduction equals BOTH the masked naive
// `trace_active − rank` AND the central difference of the actual HardPseudo cost
// `log|H(ρ)|₊ − rank·ρ` (the singleton det derivative `∂_ρ log|exp(ρ)S|₊ = rank`).
#[test]
pub(crate) fn fused_rank_deficient_logdet_gradient_masked_null_matches_central_difference() {
    let p = 5usize;
    let width = 3usize;
    // second_difference_penalty(3) = D2ᵀD2 with D2 = [1, -2, 1]: rank 1.
    let rank = 1usize;
    let mut s = Array2::<f64>::zeros((p, p));
    s.slice_mut(ndarray::s![0..width, 0..width])
        .assign(&second_difference_penalty(width));
    let mut v = Array1::<f64>::zeros(p);
    for value in v.iter_mut().take(width) {
        *value = 1.0;
    }
    v /= (width as f64).sqrt();
    let tau = 1.0e-12_f64;
    // M = I − (1−τ)·v vᵀ (SPD: eigenvalue τ along v, 1 on v^⊥).
    let mut m = Array2::<f64>::eye(p);
    for i in 0..p {
        for j in 0..p {
            m[[i, j]] -= (1.0 - tau) * v[i] * v[j];
        }
    }
    let h_at = |rho: f64| {
        let mut h = m.clone();
        h.scaled_add(rho.exp(), &s);
        h
    };
    let op_at = |rho: f64| {
        DenseSpectralOperator::from_symmetric_with_mode(&h_at(rho), PseudoLogdetMode::HardPseudo)
            .expect("HardPseudo fixture")
    };
    // Cost with the singleton det subtracted: log|exp(ρ)S|₊ = rank·ρ + const.
    let cost_at = |rho: f64| op_at(rho).logdet() - rank as f64 * rho;

    let rho0 = std::f64::consts::LN_10; // λ₀ = 10, moderate (no deep-rail cancellation)
    let lambda0 = rho0.exp();
    let op = op_at(rho0);
    assert_eq!(
        op.active_rank(),
        p - 1,
        "exactly the v-direction is masked: active_rank={} dim={}",
        op.active_rank(),
        op.dim()
    );
    let masked_block_mass: f64 = (0..op.n_dim)
        .filter(|&j| !op.active_mask[j])
        .map(|j| {
            (0..width)
                .map(|i| op.eigenvectors[[i, j]].powi(2))
                .sum::<f64>()
        })
        .sum();
    assert!(
        masked_block_mass > 0.5,
        "masked null direction must sit on the block: mass={masked_block_mass:.3e}"
    );

    let s_block = second_difference_penalty(width);
    let fused = op.fused_logdet_gradient_minus_rank_from_root_chart(
        0,
        &s_block,
        &second_difference_root(width),
        0,
        width,
        lambda0,
    );

    // (1) Value identity with the masked naive `trace_active − rank`.
    let naive = op.trace_logdet_block_local(&s_block, lambda0, 0, width) - rank as f64;
    assert!(
        (fused - naive).abs() <= 1e-10 * (1.0 + naive.abs()),
        "masked fused {fused:.15e} vs masked naive {naive:.15e}"
    );

    // (2) Central-difference of the actual HardPseudo cost. The active set must
    // stay stable across the stencil for the pseudo-logdet to be differentiable.
    let hh = 1.0e-4_f64;
    for probe in [rho0 - hh, rho0 + hh] {
        assert_eq!(
            op_at(probe).active_rank(),
            p - 1,
            "active set must stay stable across the FD stencil"
        );
    }
    let fd = (cost_at(rho0 + hh) - cost_at(rho0 - hh)) / (2.0 * hh);
    assert!(
        (fused - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
        "masked fused {fused:.12e} vs central difference {fd:.12e}"
    );

    // (3) BRANCH GUARD (#2366). A difference quotient is a derivative only if the
    // stencil stays on ONE branch. On this fixture the branch is not a
    // solver-selected mode — `H(ρ) = M + exp(ρ)S` is a closed-form function of ρ,
    // with no inner solve and no `θ̂(ρ)` — but the failure has the same shape: the
    // discrete choice is the HardPseudo ACTIVE MASK, and an eigenvalue crossing ε
    // makes `log|H(ρ)|₊` jump while both endpoints still decompose and certify
    // happily. Two guards, one direct and one indirect, because neither alone is
    // sufficient:
    //
    //   (a) the masked eigenPAIR is fixed across the stencil — not merely the same
    //       COUNT (which `active_rank()` above pins) but the same DIRECTION, so a
    //       mask that swaps which near-null pair it hides is caught. This is the
    //       "mode slides along a near-null direction" case.
    //   (b) Richardson consistency: for a `C⁴` target the central difference obeys
    //       `CD(h) − f′ = f‴·h²/6 + O(h⁴)`, so halving `h` must QUARTER the error.
    //       Any branch event inside the stencil degrades that to `O(h)` (kink) or
    //       `O(1)` (jump) — including a crossing that leaves and returns between
    //       sample points, which (a) cannot see. Predicted ratio 1/4; asserted
    //       ≤ 0.35, the headroom covering the roundoff floor `ε·|cost|/h ≈ 1e-13`
    //       against a truncation term `|f‴|·2.7e-6` at `h = 4e-3`.
    let masked_direction = |rho: f64| -> Array1<f64> {
        let op_probe = op_at(rho);
        let masked = (0..op_probe.n_dim)
            .find(|&j| !op_probe.active_mask[j])
            .expect("fixture masks exactly one eigenpair");
        op_probe.eigenvectors.column(masked).to_owned()
    };
    let h_coarse = 4.0e-3_f64;
    let h_fine = 0.5 * h_coarse;
    for probe in [
        rho0 - h_coarse,
        rho0 - h_fine,
        rho0 + h_fine,
        rho0 + h_coarse,
    ] {
        assert_eq!(
            op_at(probe).active_rank(),
            p - 1,
            "active set must stay stable across the Richardson stencil"
        );
        let overlap = masked_direction(probe).dot(&v).abs();
        assert!(
            overlap > 0.99,
            "the masked eigenpair must be the SAME branch across the stencil: \
             |⟨u_masked(ρ), v⟩| = {overlap:.6} at ρ = {probe:.6}"
        );
    }
    let central = |h: f64| (cost_at(rho0 + h) - cost_at(rho0 - h)) / (2.0 * h);
    let error_coarse = (central(h_coarse) - fused).abs();
    let error_fine = (central(h_fine) - fused).abs();
    // Only meaningful while truncation dominates; below the roundoff floor the
    // ratio measures rounding, not the branch.
    assert!(
        error_coarse > 1e-10,
        "the coarse stencil must sit in the truncation regime for the h² test to \
         mean anything: error {error_coarse:.3e}"
    );
    assert!(
        error_fine <= 0.35 * error_coarse,
        "central-difference error must fall as h² across a branch-stable stencil: \
         coarse(h={h_coarse:.1e}) {error_coarse:.6e}, fine(h={h_fine:.1e}) \
         {error_fine:.6e}, ratio {:.4} (predicted 0.25)",
        error_fine / error_coarse
    );
}

// ─── #2354: fused logdet-gradient reductions stay exact under a masked
// numerical null space (active_rank() < dim(), HardPseudo) ───
//
// Deferred completeness sub-gap of #2331: the fused ρ-gradient reductions were
// gated on `active_rank() == dim()`, routing every HardPseudo operator (a masked
// `σ_j ≤ ε`, e.g. delayed-entry / left-truncation survival) back to the naive
// `trace − det` backstop. They need no such gate. The `+` trace reads `g_factor`,
// which is zeroed on the masked eigenpairs, so it is the active-subspace trace;
// the `−det1[k]` share is distributed over the COMPLETE (unmasked) eigenbasis,
// whose completeness identity (`Σ_j Σ_{i∈blk} u_j[i]² = width = rank` full-block,
// `Σ_j ‖Qᵀ u_j^blk‖² = rank` deficient, `Σ_j w_jk = det1[k]` weighted) holds
// mask-or-no-mask — the rows of the full orthogonal `U` are unit-norm either way.
// So the fused value equals the active-subspace `trace_active − det1[k]` the
// masked naive path forms. This pins that identity for all three fusion kernels
// on a HardPseudo operator with a genuinely masked, block-supported null
// direction (moderate spectrum, so the naive reference is itself accurate).
#[test]
pub(crate) fn fused_logdet_gradient_reductions_exact_under_masked_null_space() {
    // Orthonormal eigenbasis U = Hadamard₄/2 (every column has full ±½ support,
    // so the masked null direction overlaps any coordinate block).
    let u = array![
        [0.5_f64, 0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];
    let p = 4usize;
    // One eigenvalue far below the mask floor ε = √eps·p ≈ 5.96e-8; the rest
    // moderate (no over-smoothing rail, so the naive `trace − det` stays accurate
    // and is a valid reference for the fused value).
    let eig = [1.0e-12_f64, 2.5, 4.0, 7.0];
    let mut ul = u.clone();
    for j in 0..p {
        for i in 0..p {
            ul[[i, j]] *= eig[j];
        }
    }
    let h = ul.dot(&u.t());
    let op = DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::HardPseudo)
        .expect("HardPseudo masked fixture");
    assert!(
        op.active_rank() < op.dim(),
        "fixture must mask a numerical null space: active_rank={} dim={}",
        op.active_rank(),
        op.dim()
    );
    // The masked eigenpair must carry real mass on the penalty block [0..2],
    // otherwise the completeness-vs-active split is vacuous.
    let masked_block_mass: f64 = (0..op.n_dim)
        .filter(|&j| !op.active_mask[j])
        .map(|j| (0..2).map(|i| op.eigenvectors[[i, j]].powi(2)).sum::<f64>())
        .sum();
    assert!(
        masked_block_mass > 1e-3,
        "masked null direction must overlap the block: mass={masked_block_mass:.3e}"
    );

    let tol = |reference: f64| 1e-10 * (1.0 + reference.abs());

    // (1) Full-rank square block: det derivative = integer rank = width.
    let s_full = array![[1.5_f64, 0.4], [0.4, 2.2]];
    let naive_full = op.trace_logdet_block_local(&s_full, 1.0, 0, 2) - 2.0;
    let fused_full = op.fused_logdet_gradient_minus_rank_full_block(0, &s_full, 0, 2, 1.0);
    assert!(
        (fused_full - naive_full).abs() <= tol(naive_full),
        "full-block fused {fused_full:.15e} vs masked naive {naive_full:.15e}"
    );

    // (2) Rank-deficient block: 3-wide second difference (rank 1), det = rank.
    let s_def = second_difference_penalty(3);
    let naive_def = op.trace_logdet_block_local(&s_def, 1.0, 0, 3) - 1.0;
    let fused_def = op.fused_logdet_gradient_minus_rank_from_root_chart(
        0,
        &s_def,
        &second_difference_root(3),
        0,
        3,
        1.0,
    );
    assert!(
        (fused_def - naive_def).abs() <= tol(naive_def),
        "deficient fused {fused_def:.15e} vs masked naive {naive_def:.15e}"
    );

    // (3) Weighted (fractional det1) block: full-span second difference coupled
    // with an identity ridge ⇒ det1[0] = λ₀·tr(S_λ⁺ S₀) is fractional.
    let s0 = second_difference_penalty(p);
    let s1 = Array2::<f64>::eye(p);
    let lambdas = [1.0_f64, 0.1];
    let mut s_lambda = Array2::<f64>::zeros((p, p));
    s_lambda.scaled_add(lambdas[0], &s0);
    s_lambda.scaled_add(lambdas[1], &s1);
    let pld = super::super::penalty_logdet::PenaltyPseudologdet::from_assembled(s_lambda, None)
        .expect("joint penalty pseudologdet");
    let ws = &pld.w_factor;
    let (det1, _det2) = pld.rho_derivatives(&[s0.clone(), s1], &lambdas);
    let det1_0 = det1[0];
    assert!(
        (det1_0 - det1_0.round()).abs() > 1e-6,
        "weighted fixture det1[0]={det1_0:.6e} must be fractional"
    );
    let naive_w = op.trace_logdet_block_local(&s0, lambdas[0], 0, p) - det1_0;
    let (fused_w, weight_sum) = op.fused_logdet_gradient_weighted_block(0, &s0, 0, p, lambdas[0], ws);
    // Completeness of the weight distribution survives the mask (Σ_j runs over
    // the full eigenbasis), so the self-consistency gate the call site trusts
    // still holds.
    assert!(
        (weight_sum - det1_0).abs() <= 1e-9 * (1.0 + det1_0.abs()),
        "masked Σ_j w_jk {weight_sum:.12e} must still equal det1[0] {det1_0:.12e}"
    );
    assert!(
        (fused_w - naive_w).abs() <= tol(naive_w),
        "weighted fused {fused_w:.15e} vs masked naive {naive_w:.15e}"
    );
}

// ─── R1: joint normalizer value differs from the per-block sum under overlap ──
//
// The #2331 cutover replaces the survival per-block `Σ_k log|λ_k S_k|₊` with the
// JOINT `log|Σ_k λ_k S_k|₊`. They coincide for disjoint blocks but DIFFER once a
// full-span ridge overlaps the smoothing block — a real objective-value shift
// (R1). This pins the joint value against an independent dense pseudo-logdet and
// asserts the shift is nonzero (so the delta is measured, not assumed away).
#[test]
pub(crate) fn joint_penalty_logdet_differs_from_per_block_under_ridge_overlap() {
    use gam_linalg::faer_ndarray::FaerEigh;
    let p = 5usize;
    let mut s0 = Array2::<f64>::zeros((p, p));
    s0.slice_mut(ndarray::s![0..4, 0..4])
        .assign(&second_difference_penalty(4));
    let ridge = Array2::<f64>::eye(p);
    let lambdas = [12.0_f64, 0.5];
    let s_k = [s0, ridge];

    // Joint value from the production machinery.
    let mut s_lambda = Array2::<f64>::zeros((p, p));
    for (l, s) in s_k.iter().enumerate() {
        s_lambda.scaled_add(lambdas[l], s);
    }
    let pld =
        super::super::penalty_logdet::PenaltyPseudologdet::from_assembled(s_lambda.clone(), None)
            .expect("joint pld");
    let joint_value = pld.value();

    // Independent reference: Σ log σ_i over the positive spectrum of S_λ.
    let (evals, _) = s_lambda.eigh(faer::Side::Lower).expect("eig S_lambda");
    let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
    let tol = (p as f64) * f64::EPSILON * max_ev.max(1e-12);
    let reference_value: f64 = evals.iter().filter(|&&e| e > tol).map(|&e| e.ln()).sum();
    assert!(
        (joint_value - reference_value).abs() <= 1e-9 * (1.0 + reference_value.abs()),
        "joint log|S_λ|₊ must match the independent spectrum sum: {joint_value:.6e} vs {reference_value:.6e}"
    );

    // Per-block Σ_k log|λ_k S_k|₊ (each block's own positive spectrum).
    let per_block: f64 = s_k
        .iter()
        .zip(lambdas.iter())
        .map(|(s, &lam)| {
            let scaled = lam * s;
            let (ev, _) = scaled.eigh(faer::Side::Lower).expect("eig block");
            let m = ev.iter().copied().fold(0.0_f64, f64::max);
            let t = (p as f64) * f64::EPSILON * m.max(1e-12);
            ev.iter().filter(|&&e| e > t).map(|&e| e.ln()).sum::<f64>()
        })
        .sum();

    // The overlap makes the two conventions genuinely disagree (the R1 shift).
    assert!(
        (joint_value - per_block).abs() > 1e-3,
        "ridge overlap must produce a measurable joint-vs-per-block value shift: \
         joint={joint_value:.6e} per_block={per_block:.6e}"
    );
}

// ─── Batched kernel-trace factor must reproduce the exact kernel ─────
//
// `penalty_subspace_trace_drifts_batched` evaluates `tr(K·A_i)` for the
// intrinsic pseudo-logdet kernel `K = U·M·Uᵀ` through a square-root
// factor `F` with `F·Fᵀ = K`. The per-coordinate path contracts `M`
// exactly, so the batched values must agree to roundoff — for ANY kernel
// spectrum. The regression this pins: a relative eigenvalue floor inside
// the factor (√ε·r·‖M‖) silently rewrote the kernel's stiffest-direction
// sensitivities once the Hessian condition number exceeded ~1/(√ε·r),
// biasing every ρ-trace whose drift `λ_k S_k` concentrates on those
// directions — the iso-κ Duchon probit/logit FD red-line. The spectrum
// below spans 12 decades, comfortably past the old floor.
#[test]
pub(crate) fn batched_penalty_subspace_traces_match_exact_kernel_on_ill_conditioned_spectrum() {
    let p = 6usize;
    let r = 4usize;
    // Orthonormal U (p × r): columns of a fixed Householder-style basis.
    let mut u_s = Array2::<f64>::zeros((p, r));
    for col in 0..r {
        for row in 0..p {
            let x = ((row * r + col) as f64 * 0.7311).sin();
            u_s[[row, col]] = x;
        }
    }
    // Gram-Schmidt to make the columns exactly orthonormal.
    for col in 0..r {
        for prev in 0..col {
            let dot = u_s.column(col).dot(&u_s.column(prev));
            let prev_col = u_s.column(prev).to_owned();
            let mut c = u_s.column_mut(col);
            c.scaled_add(-dot, &prev_col);
        }
        let norm = u_s.column(col).dot(&u_s.column(col)).sqrt();
        u_s.column_mut(col).mapv_inplace(|v| v / norm);
    }
    // Kernel reduced block M = diag(1/σ) over a 12-decade spectrum:
    // σ ∈ {1e-6, 1e-2, 1e2, 1e6} ⇒ kernel evals {1e6, 1e2, 1e-2, 1e-6}.
    let sigmas = [1.0e-6_f64, 1.0e-2, 1.0e2, 1.0e6];
    let mut m = Array2::<f64>::zeros((r, r));
    for (a, &s) in sigmas.iter().enumerate() {
        m[[a, a]] = 1.0 / s;
    }
    let kernel = PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((u_s.nrows(), 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: u_s.clone(),
        h_proj_inverse: m,
        logdet_correction: 0.0,
    };
    // Drift concentrated on the STIFFEST direction (kernel eval 1e-6):
    // A = σ_max · u₃u₃ᵀ + a mild symmetric background.
    let u3 = u_s.column(r - 1).to_owned();
    let mut a_drift = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        for j in 0..p {
            a_drift[[i, j]] = 1.0e6 * u3[i] * u3[j]
                + 0.5 * (((i + 2 * j) as f64) * 0.3719).cos()
                + 0.5 * (((j + 2 * i) as f64) * 0.3719).cos();
        }
    }
    let drifts = vec![DriftDerivResult::Dense(a_drift.clone())];
    let batched = penalty_subspace_trace_drifts_batched(&kernel, &drifts);
    let exact = kernel.trace_projected_logdet(&a_drift);
    assert!(
        (batched[0] - exact).abs() <= 1e-10 * (1.0 + exact.abs()),
        "batched kernel trace must reproduce the exact per-coordinate \
             contraction on an ill-conditioned spectrum: batched={} exact={}",
        batched[0],
        exact
    );
}

// ─── Regression for #376 ─────────────────────────────────────────────
//
// When a linear-inequality active set (from a `monotone_decreasing` /
// `convex` / `concave` shape constraint binding on the data) reduces the
// inner solve onto a free subspace `β = z β_f`, the penalty coordinates
// must be projected onto the SAME subspace. Otherwise `InnerSolutionBuilder::
// build` trips its `assert_eq!(coord.dim(), beta.len())` — the panic the
// released gamfit surfaced as `fit_table panicked inside Rust boundary`.
//
// This locks the core invariant directly: projecting a full-dimension
// penalty coordinate onto an orthonormal free basis `z` (p × m, m < p)
// yields a coordinate of dimension `m` (matching the reduced `β`), and the
// quadratic form is preserved exactly: `βᵀ S β = β_fᵀ (zᵀ S z) β_f`.
#[test]
pub(crate) fn penalty_coord_projection_reduces_dim_and_preserves_quadratic_form() {
    // Full-space penalty root R (rank-deficient, like a smoothing penalty):
    // S = Rᵀ R is 5×5 with a 1-dim nullspace.
    let root = array![
        [1.0, -1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, -1.0],
    ];
    let coord = PenaltyCoordinate::DenseRoot(root.clone());
    assert_eq!(coord.dim(), 5);

    // Orthonormal free basis z (5 × 2): two active constraints removed.
    // Columns are orthonormal so zᵀz = I.
    let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
    let z = array![
        [inv_sqrt2, 0.0],
        [-inv_sqrt2, 0.0],
        [0.0, inv_sqrt2],
        [0.0, -inv_sqrt2],
        [0.0, 0.0],
    ];

    // Quadratic-form preservation: with β = z·β_f, the full-space penalty
    // βᵀSβ must equal the reduced β_fᵀ (zᵀSz) β_f computed by the
    // projected coordinate. The face runs through the origin (`β_full` has
    // no off-face component), so the restriction carries no offset.
    let beta_f = array![0.7, -1.3];
    let beta_full = z.dot(&beta_f);

    let projected = coord.project_into_subspace(&z, beta_full.view());
    assert_eq!(
        projected.dim(),
        z.ncols(),
        "projected penalty coordinate dim must equal the reduced beta length"
    );

    let s_beta_full = coord.apply_penalty(&beta_full, 1.0);
    let full_quadratic = beta_full.dot(&s_beta_full);

    let s_beta_reduced = projected.apply_penalty(&beta_f, 1.0);
    let reduced_quadratic = beta_f.dot(&s_beta_reduced);

    assert_relative_eq!(reduced_quadratic, full_quadratic, max_relative = 1e-12);
}

// ─── Verification tests for the projected-pseudo-inverse IFT fix ─────
//
// The hypothesis: when the inner KKT residual `r` has spurious noise
// outside `range(S_+)` and H has a near-null eigenvalue in
// `null(S_+)`, the full-H solve `H⁻¹·r` amplifies that noise by
// `1/σ_min(H)`. Routing the IFT correction through
// `(U_S · H_proj⁻¹ · U_Sᵀ)` kills the noise without biasing the
// honest correction. The tests below verify this with synthetic H
// matrices whose eigenstructure we control directly.

/// Helper: build a 5×5 diagonal SPD H with one eigenvalue placed in a
/// chosen direction. `placement` selects whether the small eigenvalue
/// lives inside `range(S_+)` (col 0..4) or inside `null(S_+)` (col 4).
pub(crate) fn synthetic_h_with_small_eig(
    small_eig: f64,
    placement: SmallEigPlacement,
) -> (Array2<f64>, Array2<f64>) {
    let p = 5usize;
    let r = 4usize;
    let mut h_full = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        h_full[[i, i]] = 1.0;
    }
    let (small_idx, u_s_cols): (usize, Vec<usize>) = match placement {
        // Small direction is the unpenalized parametric column (e_4);
        // `U_S` spans e_0..e_3 — the projection excludes the near-null
        // direction entirely, so the projected pseudo-inverse never
        // touches the small eigenvalue.
        SmallEigPlacement::OutsideRangeSPlus => (4, vec![0, 1, 2, 3]),
        // Small direction lives inside `range(S_+)` (e_0); the
        // projection retains it and the projected pseudo-inverse must
        // still amplify by `1/σ_min` — this is the case where the fix
        // does *not* help and a different remediation (truncated SVD
        // / Tikhonov) would be required. The test makes that
        // explicit.
        SmallEigPlacement::InsideRangeSPlus => (0, vec![0, 1, 2, 3]),
    };
    h_full[[small_idx, small_idx]] = small_eig;
    // Every non-small direction keeps the unit diagonal set above. For the
    // OUTSIDE placement that already leaves the full-H block on `range(S_+)`
    // perfectly conditioned (condition number 1), so `small_eig` in e_4 is the
    // only degenerate direction and the whole contrast against the full-H
    // result is attributable to it.
    let mut u_s = Array2::<f64>::zeros((p, r));
    for (col_pos, &row) in u_s_cols.iter().enumerate() {
        u_s[[row, col_pos]] = 1.0;
    }
    (h_full, u_s)
}

#[derive(Clone, Copy)]
pub(crate) enum SmallEigPlacement {
    OutsideRangeSPlus,
    InsideRangeSPlus,
}

#[test]
pub(crate) fn active_projected_kkt_residual_drops_gauge_mass_of_any_magnitude() {
    // Post-#901 `U_S` is the orthonormal eigenbasis of the LAML Hessian `M`
    // over its identifiable range, so the dropped component `r_A − r_R` lives
    // in `ker(M)` and is annihilated by the IFT kernel `K = U_S H_proj⁻¹ U_Sᵀ`:
    // here `K·[0, 4] = U_S·0.25·(U_Sᵀ·[0, 4]) = U_S·0.25·0 = 0`. Dropping it
    // leaves the correction `−½ rᵀ K r` bit-identical, so a gauge-direction
    // residual of ANY magnitude (4.0 ≫ the 1e-6 KKT tolerance) is valid to
    // reduce — the previous magnitude gate rejected exactly this legitimate
    // gauge mass, which is precisely what the inner solver leaves unmoved on an
    // oversmoothed marginal-slope fit.
    let kernel = PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((2, 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: array![[1.0], [0.0]],
        h_proj_inverse: array![[0.25]],
        logdet_correction: 0.0,
    };
    let active =
        ProjectedKktResidual::from_active_projected(array![3.0, 4.0]).with_metadata(1.0e-6, 1);

    let reduced = active
        .projected_into_reduced_range(&kernel)
        .expect("gauge-only drop is annihilated by the kernel and must be accepted");

    assert_eq!(reduced.subspace(), KktResidualSubspace::ReducedRange);
    assert_relative_eq!(reduced.as_array()[0], 3.0, epsilon = 1e-12);
    assert_relative_eq!(reduced.as_array()[1], 0.0, epsilon = 1e-12);
    assert_eq!(reduced.residual_tol(), Some(1.0e-6));
}

#[test]
pub(crate) fn active_projected_kkt_residual_rejects_retained_range_leak() {
    // The guard's genuine job: catch a kernel whose `U_S` is NOT orthonormal,
    // so `project_onto_subspace` is non-idempotent and the "dropped" component
    // still carries retained-range mass. With `U_S = [2, 0]ᵀ` (column norm 2),
    // `r_R = U_S(U_Sᵀ r) = [12, 0]`, so `r_A − r_R = [−9, 4]` and
    // `U_Sᵀ(r_A − r_R) = −18 ≠ 0`: reducing this residual would CHANGE the IFT
    // correction rather than leave it invariant, so it must be rejected.
    let kernel = PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((2, 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: array![[2.0], [0.0]],
        h_proj_inverse: array![[0.25]],
        logdet_correction: 0.0,
    };
    let active =
        ProjectedKktResidual::from_active_projected(array![3.0, 4.0]).with_metadata(1.0e-6, 1);

    let err = active
        .projected_into_reduced_range(&kernel)
        .expect_err("a non-orthonormal / desynced kernel leaks retained-range mass");

    assert!(
        err.contains("leaks retained-range mass"),
        "unexpected error: {err}"
    );
}

/// Build a `PenaltySubspaceTrace` from a full H + U_S pair, using the
/// exact same formula the production code uses: `H_proj⁻¹ = (U_Sᵀ H
/// U_S)⁻¹`. Inverts the projected matrix analytically for the test.
pub(crate) fn build_subspace_kernel(
    h_full: &Array2<f64>,
    u_s: &Array2<f64>,
) -> PenaltySubspaceTrace {
    // Compute H_proj = U_Sᵀ H U_S, then invert via eigendecomposition —
    // exactly matching the production builder in
    // `joint_penalty_subspace_trace_parts`
    // (`src/families/custom_family.rs:13835`). Production uses the same
    // Moore-Penrose recipe: eigendecompose, threshold near-zero
    // eigenvalues, then build `Σ_i (1/σ_i) v_i v_iᵀ`. For our
    // well-conditioned `H_proj` (the small eigenvalue of H lives
    // OUTSIDE U_S so H_proj is full-rank by construction), every
    // eigenvalue passes the threshold and the result is the exact
    // inverse.
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    let h_proj = u_s.t().dot(h_full).dot(u_s);
    let (evals, evecs) = h_proj
        .eigh(Side::Lower)
        .expect("h_proj eigh in test fixture");
    let r = h_proj.nrows();
    let mut h_proj_inverse = Array2::<f64>::zeros((r, r));
    for k in 0..evals.len() {
        assert!(
            evals[k].abs() > 1e-10,
            "test fixture must keep H_proj non-singular; got eval[{k}] = {}",
            evals[k]
        );
        let inv = 1.0 / evals[k];
        for i in 0..r {
            for j in 0..r {
                h_proj_inverse[[i, j]] += inv * evecs[[i, k]] * evecs[[j, k]];
            }
        }
    }
    PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((u_s.nrows(), 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: u_s.clone(),
        h_proj_inverse,
        logdet_correction: 0.0,
    }
}

/// Direct ground-truth full-H inverse bilinear form `aᵀ H⁻¹ b`. The
/// test fixtures all use diagonal H so we invert componentwise.
pub(crate) fn full_h_inv_bilinear(h_full: &Array2<f64>, a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    let p = h_full.nrows();
    let mut acc = 0.0_f64;
    for i in 0..p {
        assert!(h_full[[i, i]].abs() > 0.0);
        acc += a[i] * b[i] / h_full[[i, i]];
    }
    acc
}

/// **Mechanism test, line of evidence 1**: when the near-null
/// eigenvalue of H sits in `null(S_+)` (the unpenalized parametric
/// direction — intercept/sex/prs_z for the failing large-scale survival
/// marginal-slope), the full-H `r ↦ H⁻¹ r` solve amplifies any
/// spurious noise component of `r` in that direction by
/// `1/σ_min(H)`, while the projected pseudo-inverse drops that
/// component entirely and recovers the honest correction.
#[test]
pub(crate) fn ift_projected_pseudo_inverse_kills_null_subspace_noise() {
    let small_eig = 1e-12_f64;
    let (h_full, u_s) = synthetic_h_with_small_eig(small_eig, SmallEigPlacement::OutsideRangeSPlus);
    let kernel = build_subspace_kernel(&h_full, &u_s);
    // r: honest signal in range(S_+) + tiny noise in null(S_+).
    let r_honest = array![1.0_f64, 0.0, 0.0, 0.0, 0.0];
    let r_noise = array![0.0_f64, 0.0, 0.0, 0.0, 1e-3];
    let r_total = &r_honest + &r_noise;
    // a_k = λ_k · S_k · β̂ lies in range(S_+) by construction (every
    // S_k has range ⊂ range(S_+)). Pick a non-trivial alignment with
    // r_honest so the IFT correction is non-zero in the well-
    // conditioned subspace.
    let a_k = array![0.0_f64, 1.0, 0.0, 0.0, 0.0];

    // Honest reference: pseudo-inverse evaluated on the noise-free r
    // (gives the correction we'd see at exact inner KKT).
    let corr_honest = r_honest.dot(&kernel.apply_pseudo_inverse(&a_k));
    let corr_proj = r_total.dot(&kernel.apply_pseudo_inverse(&a_k));
    let corr_full = full_h_inv_bilinear(&h_full, &r_total, &a_k);

    // Projected pseudo-inverse: matches the honest reference exactly
    // because the noise component lives in `null(U_S)` and dies under
    // the `U_Sᵀ` projection.
    assert_relative_eq!(corr_proj, corr_honest, max_relative = 1e-12);
    // Full-H bilinear form on this fixture happens to also match the
    // honest result *here* (a_k has no e_4 component, so the
    // amplified noise direction never sees a multiplier from a_k).
    // Switch to a configuration where a_k DOES have e_4 alignment
    // to expose the full-H pathology.
    assert_relative_eq!(corr_full, corr_honest, max_relative = 1e-12);
}

/// **Mechanism test, line of evidence 2** — the failure mode itself:
/// when `r` AND `a_k` both have spurious components in the near-null
/// direction (the realistic floating-point pattern at the failing
/// large-scale iterate), the full-H solve produces a `~ηξ/σ_min`-scale
/// blow-up while the projected pseudo-inverse stays bounded. With
/// `η = ξ = 1e-3` and `σ_min = 1e-12`, the full-H result is `1e6`
/// while the projection drops it to 0 — six orders of magnitude
/// reduction in noise, on the same input.
#[test]
pub(crate) fn ift_full_h_solve_amplifies_null_subspace_noise_by_inverse_small_eig() {
    let small_eig = 1e-12_f64;
    let (h_full, u_s) = synthetic_h_with_small_eig(small_eig, SmallEigPlacement::OutsideRangeSPlus);
    let kernel = build_subspace_kernel(&h_full, &u_s);

    let eta = 1e-3_f64; // noise scale on r in null(S_+)
    let xi = 1e-3_f64; // noise scale on a_k in null(S_+)
    let r = array![0.0_f64, 0.0, 0.0, 0.0, eta];
    let a_k = array![0.0_f64, 0.0, 0.0, 0.0, xi];

    let corr_proj = r.dot(&kernel.apply_pseudo_inverse(&a_k));
    let corr_full = full_h_inv_bilinear(&h_full, &r, &a_k);

    // Projection: U_Sᵀ kills both r and a_k entirely (they live in
    // `null(S_+) = span(e_4)` which is orthogonal to U_S's columns),
    // so the correction is exactly zero.
    assert!(
        corr_proj.abs() < 1e-15,
        "projected correction must drop pure-null-subspace contributions, got {corr_proj:.3e}"
    );
    // Full-H solve: `η · (1/σ_min) · ξ = 1e-3 · 1e12 · 1e-3 = 1e6`.
    // This is the noise-amplification mechanism behind the observed
    // |g|∞ ≈ 10¹³ on the failing large-scale iterate (scale it by the
    // tighter noise floor and the per-coord magnitude of a_k).
    let expected_full = eta * xi / small_eig;
    assert_relative_eq!(corr_full, expected_full, max_relative = 1e-12);
    // Quantitative ratio: the projected fix delivers `≥ ~6 orders of
    // magnitude` noise reduction on this synthetic fixture, and the
    // ratio grows linearly with `1/σ_min(H)` — i.e. the worse H is
    // conditioned, the more the projected approach saves.
    assert!(
        corr_full / 1.0 >= 1e5,
        "full-H solve must produce a large blow-up for this fixture"
    );
}

/// **Mechanism test, line of evidence 3** (honest counter-example):
/// when the near-null eigenvalue lives *inside* `range(S_+)`, the
/// projection cannot help — `H_proj` inherits the same small
/// eigenvalue and the bilinear form has the same amplification. This
/// test pins that limit so future readers know exactly where the fix
/// breaks down; if the failing-large-scale H matches this geometry the
/// fix is the wrong remediation and we need truncated-SVD /
/// Tikhonov regularization instead. The current production
/// experience (gradient drops by orders of magnitude after the fix)
/// is the empirical evidence that the failing geometry is the
/// outside-`range(S_+)` case in tests 1 and 2 above.
#[test]
pub(crate) fn ift_projected_pseudo_inverse_cannot_help_when_small_eig_lives_inside_range_s_plus() {
    let small_eig = 1e-8_f64;
    let (h_full, u_s) = synthetic_h_with_small_eig(small_eig, SmallEigPlacement::InsideRangeSPlus);
    let kernel = build_subspace_kernel(&h_full, &u_s);

    let eta = 1e-3_f64;
    let xi = 1e-3_f64;
    let r = array![eta, 0.0, 0.0, 0.0, 0.0]; // noise in e_0, which is in range(S_+)
    let a_k = array![xi, 0.0, 0.0, 0.0, 0.0];

    let corr_proj = r.dot(&kernel.apply_pseudo_inverse(&a_k));
    let corr_full = full_h_inv_bilinear(&h_full, &r, &a_k);

    // Both methods give the same blow-up `ηξ/σ_min = 1e2` because
    // the near-null eigenvalue is inside the projected subspace.
    let expected = eta * xi / small_eig;
    assert_relative_eq!(corr_proj, expected, max_relative = 1e-12);
    assert_relative_eq!(corr_full, expected, max_relative = 1e-12);
}

/// **Sanity test, line of evidence 4**: the projected pseudo-inverse
/// does NOT bias the well-conditioned case — when H is well-
/// conditioned and `r`, `a_k` are honest in-subspace signals, the
/// projection and the full-H solve agree to machine precision. This
/// keeps the fix from introducing a regression on Gaussian-identity
/// fixtures (where the subspace-projection-LAML fix is not active
/// and the existing code path is correct).
#[test]
pub(crate) fn ift_projected_pseudo_inverse_matches_full_h_on_well_conditioned_fixture() {
    // Well-conditioned H — every eigenvalue O(1).
    let p = 5usize;
    let r_subspace = 4usize;
    let mut h_full = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        h_full[[i, i]] = (i as f64 + 1.0) * 2.0;
    }
    let mut u_s = Array2::<f64>::zeros((p, r_subspace));
    for j in 0..r_subspace {
        u_s[[j, j]] = 1.0;
    }
    let kernel = build_subspace_kernel(&h_full, &u_s);

    let r = array![0.3_f64, -0.7, 1.2, 0.4, 0.0]; // honest in range(S_+)
    let a_k = array![0.5_f64, 0.1, -0.2, 0.8, 0.0]; // honest in range(S_+)

    let corr_proj = r.dot(&kernel.apply_pseudo_inverse(&a_k));
    let corr_full = full_h_inv_bilinear(&h_full, &r, &a_k);

    assert_relative_eq!(corr_proj, corr_full, max_relative = 1e-12);
}

/// Direct ground-truth full-H inverse bilinear form `aᵀ H⁻¹ b` for an
/// arbitrary SPD `H`, computed via an explicit eigendecomposition.
/// Diagonal `full_h_inv_bilinear` cannot exhibit the cross-coupling
/// pathology described in `0dc469bd` (the off-diagonal entries are
/// what propagate `r`'s null-space noise into the `a_k ∈ range(S_+)`
/// solve).
pub(crate) fn dense_h_inv_bilinear_via_eig(
    h_full: &Array2<f64>,
    a: &Array1<f64>,
    b: &Array1<f64>,
) -> f64 {
    use gam_linalg::faer_ndarray::FaerEigh;
    let (evals, evecs) = h_full
        .eigh(faer::Side::Lower)
        .expect("eigendecomp of test fixture H");
    // (Uᵀ a)_i · (1/λ_i) · (Uᵀ b)_i summed over i.
    let ua = evecs.t().dot(a);
    let ub = evecs.t().dot(b);
    let mut acc = 0.0_f64;
    for i in 0..evals.len() {
        assert!(
            evals[i].abs() > 0.0,
            "fixture eigenvalue must be nonzero for direct solve"
        );
        acc += ua[i] * ub[i] / evals[i];
    }
    acc
}

/// **Mechanism test, line of evidence 5 (production geometry)**: an
/// SPD `H` with a small eigenvalue whose eigenvector MIXES
/// `range(S_+)` and `null(S_+)`. This is the geometry the large-scale
/// survival marginal-slope hits at the failing iterate: the unpenalized
/// parametric columns (intercept, sex, prs_z) interact with the
/// penalized Duchon centers via `Xᵀ W X` off-diagonal coupling, so the
/// smallest eigendirection of `H` is NOT axis-aligned with the
/// `U_S = span(S_+)` block.
///
/// In this regime:
///   * `a_k = λ_k S_k β̂ ∈ range(S_+)` (by construction, exactly the
///     production input shape — purely in-subspace, NO null
///     contamination).
///   * `r = r_clean + ε · e_null` has small but nonzero null-space
///     contamination representative of floating-point KKT residual
///     noise at the inner exit certificate.
///   * The full-H inverse `H⁻¹ a_k` PICKS UP a null-direction
///     component via the Schur complement / cross-block coupling: the
///     small-eigenvalue eigenvector v_min has both a range(S_+) and
///     a null(S_+) leg, so `H⁻¹ a_k ∝ (a_kᵀ v_min) · v_min / σ_min`
///     has a null leg of magnitude `(a_k · v_min_S) · v_min_N /
///     σ_min ≈ 1 · 1 / 1e-12 = 1e12`. Dotting with `r`'s tiny null
///     noise `ε ≈ 1e-3` gives a `1e9` spurious contribution.
///   * The projected helper `aᵀ U_S H_proj⁻¹ U_Sᵀ b`:
///       - `U_Sᵀ a_k = a_k_S` (unchanged, since `a_k ∈ range(S_+)`)
///       - `U_Sᵀ r = r_S` (drops the `ε · e_null` contamination)
///       - `H_proj = U_Sᵀ H U_S` — the in-subspace block, which has
///         the well-conditioned `O(1)` eigenvalues only (the small
///         eigendirection's range(S_+) leg is `≪ 1`, so its
///         contribution to `H_proj` is `O(σ_min · (v_min_S)²) ≪`
///         the other eigenvalues; `H_proj⁻¹` stays `O(1)`).
///       - Result: `r_S · H_proj⁻¹ · a_k_S` is `O(1)`.
///
/// This test reproduces the FAILING-LARGE_SCALE geometry and asserts
/// FOUR INDEPENDENT properties:
///   (P1) helper matches an independent eigendecomposition-based
///        ground-truth bilinear to 1e-12 (validates the inversion
///        path on a NON-DIAGONAL h_proj, where the diagonal
///        shortcut would silently fail);
///   (P2) null pollution on r is invariant under the helper (1e-12);
///   (P3) the SAME null pollution corrupts full-H by the
///        analytically predicted `ε · (q_minᵀ a_k) · q_min_null /
///        σ_min` (matched within 5%);
///   (P4) on CLEAN r the projected helper and full-H still DISAGREE
///        by `O(σ_min⁻¹)` because the projected kernel pairs with
///        `½ log|U_Sᵀ H U_S|_+` while the full-H is the Schur
///        complement inverse — mathematically distinct, not just
///        less noisy.
/// Independent ground-truth bilinear form `aᵀ U_S (U_Sᵀ H U_S)⁻¹
/// U_Sᵀ b`. Recomputes the projected inverse via a fresh
/// eigendecomposition of `U_Sᵀ H U_S` — a separate code path from
/// `PenaltySubspaceTrace::apply_pseudo_inverse` (which applies a
/// PRECOMPUTED `h_proj_inverse`). Match between the two is non-
/// trivial verification of the helper's inversion.
pub(crate) fn projected_pseudo_inverse_truth(
    h_full: &Array2<f64>,
    u_s: &Array2<f64>,
    a: &Array1<f64>,
    b: &Array1<f64>,
) -> f64 {
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    let proj_a = u_s.t().dot(a);
    let proj_b = u_s.t().dot(b);
    let h_proj = u_s.t().dot(h_full).dot(u_s);
    let (evals, evecs) = h_proj.eigh(Side::Lower).expect("h_proj eigh");
    let ua = evecs.t().dot(&proj_a);
    let ub = evecs.t().dot(&proj_b);
    let mut acc = 0.0_f64;
    for i in 0..evals.len() {
        assert!(evals[i].abs() > 1e-10, "h_proj eigenvalue must be nonzero");
        acc += ua[i] * ub[i] / evals[i];
    }
    acc
}

#[test]
pub(crate) fn ift_projected_pseudo_inverse_saves_orders_of_magnitude_on_cross_coupled_h() {
    let small_eig = 1e-12_f64;
    let p = 5usize;
    let r_subspace = 4usize;

    // U_S spans the first 4 standard basis vectors (range of S_+).
    let mut u_s = Array2::<f64>::zeros((p, r_subspace));
    for j in 0..r_subspace {
        u_s[[j, j]] = 1.0;
    }

    // Build SPD H = Q diag(λ) Qᵀ where the smallest-eigenvalue
    // eigenvector v_min has LEGS ON ALL FOUR range(S_+) coordinates
    // (not just e_3 as in the earlier, weaker fixture). This forces
    // `h_proj = U_Sᵀ H U_S` to be genuinely non-diagonal, so the
    // helper's eigendecomposition-based inversion is actually
    // exercised (a diagonal shortcut would silently fail here).
    let v_min = {
        let leg_s = 0.15_f64;
        let leg_n = (1.0 - 4.0 * leg_s * leg_s).sqrt();
        array![leg_s, leg_s, leg_s, leg_s, leg_n]
    };
    // Four ambient vectors with MIXED support (not the standard
    // basis) so Gram-Schmidt against `v_min` produces dense Q
    // columns and a dense `h_proj`.
    let ambients = [
        array![1.0_f64, 0.3, -0.2, 0.5, 0.0],
        array![0.4_f64, 1.0, 0.6, -0.3, 0.0],
        array![-0.5_f64, 0.2, 1.0, 0.7, 0.0],
        array![0.6_f64, -0.4, 0.3, 1.0, 0.0],
    ];
    let mut q = Array2::<f64>::zeros((p, p));
    q.column_mut(p - 1).assign(&v_min);
    let mut col_idx = 0usize;
    for ambient in ambients.iter() {
        let mut v = ambient.clone();
        let dot = v.dot(&v_min);
        v.scaled_add(-dot, &v_min);
        for prev in 0..col_idx {
            let qprev = q.column(prev).to_owned();
            let d = v.dot(&qprev);
            v.scaled_add(-d, &qprev);
        }
        let norm = v.dot(&v).sqrt();
        assert!(
            norm > 1e-10,
            "Gram-Schmidt failed at col {col_idx}: norm = {norm}"
        );
        v /= norm;
        q.column_mut(col_idx).assign(&v);
        col_idx += 1;
    }
    assert_eq!(col_idx, p - 1);

    let eigvals = array![10.0_f64, 5.0, 2.0, 1.0, small_eig];
    let mut h_full = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        let qi = q.column(i).to_owned();
        for a in 0..p {
            for b in 0..p {
                h_full[[a, b]] += eigvals[i] * qi[a] * qi[b];
            }
        }
    }
    // Symmetrize to suppress 1e-16-scale asymmetry from
    // outer-product summation order.
    for a in 0..p {
        for b in (a + 1)..p {
            let avg = 0.5 * (h_full[[a, b]] + h_full[[b, a]]);
            h_full[[a, b]] = avg;
            h_full[[b, a]] = avg;
        }
    }

    // Verify `h_proj` is genuinely non-diagonal (the WHOLE POINT of
    // this fixture — earlier versions silently relied on it being
    // diagonal).
    let h_proj_check = u_s.t().dot(&h_full).dot(&u_s);
    let mut max_offdiag = 0.0_f64;
    let mut max_diag = 0.0_f64;
    for i in 0..r_subspace {
        max_diag = max_diag.max(h_proj_check[[i, i]].abs());
        for j in 0..r_subspace {
            if i != j {
                max_offdiag = max_offdiag.max(h_proj_check[[i, j]].abs());
            }
        }
    }
    assert!(
        max_offdiag > 0.1 * max_diag,
        "fixture must produce non-diagonal h_proj; max_offdiag = \
             {max_offdiag:.3e}, max_diag = {max_diag:.3e}"
    );

    let kernel = build_subspace_kernel(&h_full, &u_s);

    // `a_k` purely in range(S_+) — production geometry exactly:
    // `λ_k S_k β̂ ∈ col(S_k) ⊂ range(S_+)`.
    let a_k = array![0.5_f64, 0.7, -0.3, 0.9, 0.0];
    let eps_null = 1e-3_f64;
    let r_clean = array![0.4_f64, -0.6, 1.1, 0.3, 0.0];
    let r_total = &r_clean + &array![0.0_f64, 0.0, 0.0, 0.0, eps_null];

    // ── (P1) Helper matches independent ground-truth bilinear ──
    let truth_clean = projected_pseudo_inverse_truth(&h_full, &u_s, &r_clean, &a_k);
    let truth_total = projected_pseudo_inverse_truth(&h_full, &u_s, &r_total, &a_k);
    let corr_proj_clean = r_clean.dot(&kernel.apply_pseudo_inverse(&a_k));
    let corr_proj_total = r_total.dot(&kernel.apply_pseudo_inverse(&a_k));
    assert_relative_eq!(corr_proj_clean, truth_clean, max_relative = 1e-10);
    assert_relative_eq!(corr_proj_total, truth_total, max_relative = 1e-10);

    // ── (P2) Projection invariance under null pollution ──
    // The two helper outputs agree because `U_Sᵀ ε e_null = 0`,
    // AND this holds DESPITE the non-diagonal `h_proj` (i.e. the
    // full inversion path is exercised).
    assert_relative_eq!(corr_proj_total, corr_proj_clean, max_relative = 1e-12);
    assert_relative_eq!(truth_total, truth_clean, max_relative = 1e-12);

    // ── (P3) Full-H IS corrupted by the same pollution ──
    // Predicted scale: ε · (q_minᵀ a_k) · q_min[p-1] / σ_min.
    let corr_full_clean = dense_h_inv_bilinear_via_eig(&h_full, &r_clean, &a_k);
    let corr_full_total = dense_h_inv_bilinear_via_eig(&h_full, &r_total, &a_k);
    let full_noise_contrib = corr_full_total - corr_full_clean;
    let v_min_dot_a = v_min.dot(&a_k);
    let v_min_null = v_min[p - 1];
    let predicted_noise = eps_null * v_min_dot_a * v_min_null / small_eig;
    assert!(
        full_noise_contrib.abs() > 1e6,
        "full-H must show 10⁶+ noise amplification; got |Δ| = {:.3e}",
        full_noise_contrib.abs()
    );
    let ratio = full_noise_contrib / predicted_noise;
    assert!(
        (ratio - 1.0).abs() < 0.05,
        "full-H corruption must follow predicted scaling; \
             ratio = {ratio:.6}, predicted = {predicted_noise:.3e}, \
             actual = {full_noise_contrib:.3e}"
    );

    // ── (P4) Self-consistency: projected ≠ full-H even on CLEAN r ──
    // The fix is the kernel that pairs with `½ log|U_Sᵀ H U_S|_+`;
    // full-H pairs with `½ log|H|`. On a cross-coupled SPD H with a
    // small-eigenvalue mixed direction, the two bilinear forms
    // disagree by `O(σ_min⁻¹)`. NOT just a denoising effect.
    let clean_disagreement = corr_full_clean - corr_proj_clean;
    assert!(
        clean_disagreement.abs() > 1e5,
        "fix is self-consistency, NOT denoising: on CLEAN input \
             projected ({corr_proj_clean:.3e}) and full-H \
             ({corr_full_clean:.3e}) must differ by O(1/σ_min); \
             got disagreement = {clean_disagreement:.3e}"
    );

    eprintln!(
        "[ift-cross-coupled-airtight] h_proj non-diag ratio = \
             {:.3} (max_off / max_diag), clean: projected = \
             {corr_proj_clean:.6e}, full = {corr_full_clean:.6e}, \
             disagreement = {clean_disagreement:.3e}",
        max_offdiag / max_diag
    );
    eprintln!(
        "[ift-cross-coupled-airtight] pollute(ε={eps_null:.0e}): \
             projected = {corr_proj_total:.6e}, full = {corr_full_total:.6e}, \
             predicted_noise = {predicted_noise:.6e}, actual_noise = \
             {full_noise_contrib:.6e}, ratio = {ratio:.6}"
    );
}

pub(crate) fn make_factor_key(seed: u64) -> ProjectedFactorKey {
    // Build a unique-by-seed key without going through `from_factor_view` so the
    // test can inject fingerprints directly. The struct fields are private to
    // `gam-problem`; its `synthetic` constructor exposes exactly this affordance.
    ProjectedFactorKey::synthetic(seed)
}

#[test]
pub(crate) fn projected_factor_cache_lru_evicts_oldest_under_budget() {
    let entry_floats = 32usize;
    let entry_bytes = entry_floats * std::mem::size_of::<f64>();
    // Budget that fits exactly two entries — inserting a third must
    // evict the least-recently-used one.
    let cache = ProjectedFactorCache::with_budget(entry_bytes * 2);

    let make = |seed: u64| -> Array2<f64> { Array2::from_elem((4, 8), seed as f64) };

    cache.get_or_insert_with(make_factor_key(1), || make(1));
    cache.get_or_insert_with(make_factor_key(2), || make(2));
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.total_bytes(), entry_bytes * 2);

    // Bump `a`'s recency so it survives the next eviction.
    cache.get_or_insert_with(make_factor_key(1), || make(1));

    // Inserting `c` must evict `b` (oldest), not `a` (most recent).
    cache.get_or_insert_with(make_factor_key(3), || make(3));
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.total_bytes(), entry_bytes * 2);

    // `a` and `c` survive; `b` was evicted.
    let post_a = cache.get_or_insert_with(make_factor_key(1), || make(99));
    let post_c = cache.get_or_insert_with(make_factor_key(3), || make(99));
    assert_eq!(post_a[[0, 0]], 1.0, "a survived eviction");
    assert_eq!(post_c[[0, 0]], 3.0, "c is the freshly inserted entry");

    let post_b = cache.get_or_insert_with(make_factor_key(2), || make(99));
    assert_eq!(
        post_b[[0, 0]],
        99.0,
        "b was evicted; recompute closure runs"
    );
}

#[test]
pub(crate) fn projected_factor_cache_zero_budget_disables_eviction() {
    let cache = ProjectedFactorCache::with_budget(0);
    for seed in 0..16 {
        cache.get_or_insert_with(make_factor_key(seed), || {
            Array2::from_elem((8, 8), seed as f64)
        });
    }
    assert_eq!(cache.len(), 16);
}

#[test]
pub(crate) fn projected_factor_cache_oversize_entry_is_cached_unconditionally() {
    // An entry larger than the entire budget cannot be made to fit
    // by eviction; we still cache it (refusing to cache would force
    // a recompute on every query, defeating the cache's purpose).
    let cache = ProjectedFactorCache::with_budget(8);
    let huge = cache.get_or_insert_with(make_factor_key(1), || Array2::from_elem((4, 4), 1.0));
    assert_eq!(huge[[0, 0]], 1.0);
    assert_eq!(cache.len(), 1);
}

pub(crate) struct SentinelHessianOperator {
    pub(crate) matrix: Array2<f64>,
}

impl gam_problem::HessianOperator for SentinelHessianOperator {
    fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    fn apply_into(
        &self,
        v: &Array1<f64>,
        out: &mut Array1<f64>,
    ) -> Result<(), opt::ObjectiveEvalError> {
        out.assign(&self.matrix.dot(v));
        Ok(())
    }

    fn materialization(&self) -> opt::HessianMaterialization {
        opt::HessianMaterialization::Explicit
    }

    fn materialize_dense(&self) -> Result<Array2<f64>, opt::ObjectiveEvalError> {
        Ok(self.matrix.clone())
    }
}

pub(crate) struct FamilyOperatorOnlyDerivatives {
    pub(crate) op: Arc<dyn gam_problem::HessianOperator>,
}

impl HessianDerivativeProvider for FamilyOperatorOnlyDerivatives {
    fn hessian_derivative_correction(
        &self,
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert!(arr.iter().all(|v| !v.is_nan()));
        Ok(None)
    }

    fn has_corrections(&self) -> bool {
        false
    }

    fn outer_hessian_derivative_kernel(&self) -> Option<OuterHessianDerivativeKernel> {
        None
    }

    fn family_outer_hessian_operator(&self) -> Option<Arc<dyn gam_problem::HessianOperator>> {
        Some(Arc::clone(&self.op))
    }
}

/// Helper: the inflated-`penalty_logdet` sentinel `InnerSolution` shared by
/// the envelope-tripwire regression tests. They differ only in the
/// dispersion handling and whether a projected KKT residual is attached.
pub(crate) fn build_sentinel_tripwire_solution(
    dispersion: DispersionHandling,
    kkt_residual: Option<ProjectedKktResidual>,
) -> InnerSolution<'static> {
    let hop = Arc::new(DenseSpectralOperator::from_symmetric(&Array2::eye(2)).unwrap());
    let family_operator = Arc::new(SentinelHessianOperator {
        matrix: array![[42.0]],
    });
    let deriv_provider = FamilyOperatorOnlyDerivatives {
        op: family_operator,
    };

    InnerSolution {
        cone_normalizer: None,
        log_likelihood: -1.25,
        penalty_quadratic: 0.4,
        hessian_op: hop,
        mode_response_op: None,
        beta: array![0.5, -0.25],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(Array2::eye(2))],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![1.0e20],
            second: Some(array![[0.0]]),
        },
        deriv_provider: Box::new(deriv_provider),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 2,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion,
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual,
        active_constraints: None,
    }
}

/// Helper: assemble the analytic dense outer Hessian, the matrix-free
/// operator, and the materialised dense form of that operator for
/// `solution`. The operator-vs-dense equivalence tests all build this
/// identical `(dense, operator, materialized)` triple before comparing
/// entries and matvecs.
pub(crate) fn dense_and_materialized_outer_hessian(
    solution: &InnerSolution<'_>,
    rho: &[f64],
    lambdas: &[f64],
) -> (Array2<f64>, UnifiedHessianOperator, Array2<f64>) {
    let dense = compute_outer_hessian(
        solution,
        rho,
        lambdas,
        solution.hessian_op.as_ref(),
        solution.deriv_provider.as_ref(),
        None,
    )
    .unwrap();
    let kernel = solution
        .deriv_provider
        .outer_hessian_derivative_kernel()
        .unwrap();
    let operator = build_outer_hessian_operator(
        solution,
        lambdas,
        solution.deriv_provider.as_ref(),
        kernel,
        None,
        None,
    )
    .unwrap();
    let materialized =
        gam_problem::HessianOperator::apply_mat(&operator, Array2::eye(operator.dim()).view())
            .unwrap();
    (dense, operator, materialized)
}

#[test]
pub(crate) fn value_gradient_hessian_prefers_family_supplied_outer_operator() {
    let hop = Arc::new(DenseSpectralOperator::from_symmetric(&Array2::eye(2)).unwrap());
    let family_matrix = array![[42.0]];
    let family_operator = Arc::new(SentinelHessianOperator {
        matrix: family_matrix.clone(),
    });
    let deriv_provider = FamilyOperatorOnlyDerivatives {
        op: family_operator,
    };

    let solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: -1.25,
        penalty_quadratic: 0.4,
        hessian_op: hop,
        mode_response_op: None,
        beta: array![0.5, -0.25],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(Array2::eye(2))],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![0.0],
            second: Some(array![[0.0]]),
        },
        deriv_provider: Box::new(deriv_provider),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 2,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        // Profiled Gaussian does not satisfy the fixed-dispersion IFT
        // identity used by the projected KKT residual correction, so an
        // inconsistent envelope gradient remains a soft "unavailable
        // derivative" result rather than a missing-residual contract
        // violation.
        dispersion: DispersionHandling::ProfiledGaussian,
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };

    let result = reml_laml_evaluate(&solution, &[0.0], EvalMode::ValueGradientHessian, None)
        .expect("family outer operator evaluation");
    let gam_problem::HessianValue::Operator(op) = result.hessian else {
        panic!("expected family-supplied operator Hessian route");
    };
    let dense = op.materialize_dense().expect("sentinel materialization");
    assert_eq!(dense, family_matrix);
}

// ───────────────────────────────────────────────────────────────────────
// Replicates the large-scale large-scale marginal-slope failure mechanism in three
// tiers, each pinning a distinct code-level math issue observed in
// the failing log:
//
//   [PIRLS/joint-Newton convergence] cycle 303 | constrained-stationary
//     certificate: linear-solve neutralised 0.0% of g (... multiplier ...);
//     |Δobjective|=3.421e-1 ≤ obj_tol=3.479e-1
//   [reml_laml envelope-gradient consistency] |g|∞ = 9.669e16 ... |cost|
//     = 3.480e5  ratio 4.14e3  → gradient suppressed → seed rejected.
//
// BUG-1 (math, compute_kkt_residual_theta_corrections @ ~unified.rs:8500):
//   At cert exit, the projected KKT residual r_proj ≈ 0 (multiplier
//   captured by active set). Then q = H⁻¹·r_proj = 0, so the gradient
//   correction `-aᵀ_k q + ½ qᵀA_k q` is identically zero. The cert's
//   contract gives ZERO cancellation of the inflated envelope trace.
//
// BUG-2 (gate, envelope_inconsistent @ ~unified.rs:7466):
//   The old gate treated `Some(..) && Fixed` as proof that the inflated
//   gradient was repaired, even when the correction magnitude was zero.
//   At the cert's r_proj=0 contract that routed an inflated meaningless
//   gradient through the "applied" arm.
//
// BUG-3 (math, envelope ½ tr(H⁻¹·∂H/∂ρ) at near-singular H — FIXED):
//   Resolved by the tangent-space dispatch at the top of
//   `reml_laml_evaluate` (`try_tangent_projected_evaluate`): when
//   `solution.active_constraints` is non-empty the evaluator recurses
//   on the tangent-projected `(ZᵀHZ, ZᵀSZ)` so the trace stays
//   bounded by σ_min(ZᵀHZ)⁻¹ instead of σ_min(H)⁻¹.
//
// Each test below isolates one of these bugs.
// ───────────────────────────────────────────────────────────────────────

/// BUG-1: r_proj = 0 ⇒ IFT gradient correction is identically 0.
/// This is a pure math identity test that ANCHORS the failure mode.
#[test]
pub(crate) fn ift_gradient_correction_with_zero_projected_residual_is_zero() {
    let h = Array2::eye(3);
    let hop = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let solution = build_gaussian_solution_at_beta(&[0.0, 0.0], array![0.5, -0.25, 0.1], false);

    let lambdas = [1.0_f64, 1.0_f64];
    let penalty_a_k_betas = vec![array![0.3, -0.7, 0.0], array![0.0, 0.0, 0.5]];
    let zero_residual = Array1::<f64>::zeros(hop.dim());

    // ρ-only contract over the live full-θ correction: r_i = a_i = λ_i S_i β̂,
    // frozen drift A_i[v] = λ_i S_i v.
    let drift_apply = |idx: usize, v: &Array1<f64>| -> Array1<f64> {
        solution.penalty_coords[idx].scaled_matvec(v, lambdas[idx])
    };
    let corrections = compute_kkt_residual_theta_corrections(
        &ThetaModeResponseKernel::select(solution.penalty_subspace_trace.as_deref(), None, &hop),
        &penalty_a_k_betas,
        drift_apply,
        &zero_residual,
        true,
        &[false, false],
        &[true, true],
    )
    .expect("kkt correction must succeed at zero residual");

    for (i, &g) in corrections.gradient.iter().enumerate() {
        assert_eq!(
            g, 0.0,
            "BUG-1: IFT gradient correction at coord {} must be exactly 0.0 when \
                 r_proj = 0 (q = H⁻¹·0 = 0); got {:.3e}. The cert path's projected residual \
                 ≈ 0 contract therefore gives ZERO correction to the envelope gradient — \
                 inflated ½ tr(H⁻¹·∂H/∂ρ) is left uncancelled.",
            i, g
        );
    }
    let h_corr = corrections.hessian.expect("hessian requested");
    for ((i, j), &v) in h_corr.indexed_iter() {
        assert_eq!(
            v, 0.0,
            "BUG-1 hessian: entry ({}, {}) must be 0; got {:.3e}",
            i, j, v
        );
    }
}

#[test]
pub(crate) fn ift_rho_upper_bound_masks_residual_correction_direction() {
    let h = Array2::eye(3);
    let hop = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let solution = build_gaussian_solution_at_beta(&[0.0, 0.0], array![0.5, -0.25, 0.1], false);

    let lambdas = [1.0_f64, 1.0_f64];
    let penalty_a_k_betas = vec![array![0.3, -0.7, 0.0], array![0.0, 0.0, 0.5]];
    let residual = array![0.2, -0.3, 0.4];

    // ρ-only contract over the live full-θ correction (drift A_i[v] = λ_i S_i v).
    let drift_apply = |idx: usize, v: &Array1<f64>| -> Array1<f64> {
        solution.penalty_coords[idx].scaled_matvec(v, lambdas[idx])
    };
    let corrections = compute_kkt_residual_theta_corrections(
        &ThetaModeResponseKernel::select(solution.penalty_subspace_trace.as_deref(), None, &hop),
        &penalty_a_k_betas,
        drift_apply,
        &residual,
        true,
        &[false, true],
        &[true, true],
    )
    .expect("kkt correction must succeed with a masked upper-bound coordinate");

    assert_eq!(
        corrections.gradient[1], 0.0,
        "upper-bound rho direction must not receive IFT residual gradient correction"
    );
    let hessian = corrections.hessian.expect("hessian requested");
    for idx in 0..2 {
        assert_eq!(
            hessian[[1, idx]],
            0.0,
            "upper-bound rho row must be zeroed in IFT residual Hessian correction"
        );
        assert_eq!(
            hessian[[idx, 1]],
            0.0,
            "upper-bound rho column must be zeroed in IFT residual Hessian correction"
        );
    }
}

/// #740: the FULL-θ KKT-residual correction's gradient AND Hessian (the
/// cross-ρψ and ψψ blocks, not just ρρ) match a finite difference of the
/// corrected objective `C(θ) = −½ r(θ)ᵀ H(θ)⁻¹ r(θ)`.
///
/// This pins the gap the issue reopened on: the ψ outer gradient was patched
/// but the cross-ρψ/ψψ Hessian blocks were dropped. We build an explicit
/// `r(θ) = r0 + Σ θ_i s_i`, `H(θ) = H0 + Σ θ_i A_i` (so `∂r/∂θ_i = s_i =
/// score_derivs[i]`, `∂H/∂θ_i = A_i = drift_apply matrix`) over a MIXED
/// coordinate set (2 "ρ-like" + 1 "ψ-like", all unmasked), evaluate the
/// analytic correction at θ=0, and confirm:
///   * `correction.gradient[i] == ∂C/∂θ_i` (central FD), and
///   * `profile_hessian[i,j] + correction.hessian[i,j] == ∂²C/∂θ_i∂θ_j`,
/// where `profile_hessian[i,j] = −s_iᵀ H0⁻¹ s_j` is the `r=0` envelope term the
/// production outer Hessian already carries (so the correction is exactly what
/// turns the envelope Hessian into the corrected one). The cross-block entries
/// are nonzero here, so the test fails if the ψψ/cross-ρψ correction is dropped.
#[test]
pub(crate) fn kkt_theta_correction_cross_and_psi_hessian_matches_finite_difference() {
    let m = 3usize; // 3 mixed θ coords (2 ρ-like + 1 ψ-like); β dimension = 3.

    // Base curvature H0 (SPD) and per-coordinate frozen drifts A_i (symmetric).
    let h0 = array![[4.0_f64, 0.5, 0.2], [0.5, 3.0, -0.3], [0.2, -0.3, 2.5]];
    let drift_mats = [
        array![[1.0_f64, 0.1, 0.0], [0.1, 0.5, 0.0], [0.0, 0.0, 0.3]],
        array![[0.2_f64, 0.0, 0.4], [0.0, 0.7, 0.1], [0.4, 0.1, 0.6]],
        array![[0.0_f64, 0.3, 0.0], [0.3, 0.0, 0.2], [0.0, 0.2, 0.9]],
    ];
    // Score derivatives s_i = ∂r/∂θ_i and base residual r0 (nonzero ⇒ q≠0).
    let score_derivs = [
        array![0.6_f64, -0.2, 0.1],
        array![-0.3_f64, 0.5, 0.4],
        array![0.2_f64, 0.1, -0.5],
    ];
    let r0 = array![0.30_f64, -0.20, 0.15];

    // C(θ) = −½ r(θ)ᵀ H(θ)⁻¹ r(θ) for an explicit θ perturbation.
    let c_of = |theta: &[f64]| -> f64 {
        let mut h = h0.clone();
        let mut r = r0.clone();
        for i in 0..m {
            h = &h + &(&drift_mats[i] * theta[i]);
            r = &r + &(&score_derivs[i] * theta[i]);
        }
        let hinv = gam_linalg::faer_ndarray::FaerCholesky::cholesky(&h, faer::Side::Lower)
            .map(|c| c.solve_mat(&Array2::<f64>::eye(h.nrows())))
            .expect("H(θ) SPD");
        -0.5 * r.dot(&hinv.dot(&r))
    };

    // Analytic correction at θ = 0.
    let hop = DenseSpectralOperator::from_symmetric(&h0).unwrap();
    let drift_apply = |idx: usize, v: &Array1<f64>| -> Array1<f64> { drift_mats[idx].dot(v) };
    let corrections = compute_kkt_residual_theta_corrections(
        &ThetaModeResponseKernel::select(None, None, &hop),
        &score_derivs,
        drift_apply,
        &r0,
        true,
        &[false, false, false],
        // This fixture's r(θ)=r0+Σθ_i s_i and H(θ)=H0+Σθ_i A_i are AFFINE in θ,
        // so every coordinate's second self-derivative ∂²r=∂²H=0 — no
        // exponential self-coupling on any coordinate (unlike the production ρ
        // map λ=exp(ρ)). The FD ground truth is built from this same affine
        // model, so the correction must NOT add the δ_ij·C_i term here.
        &[false, false, false],
    )
    .expect("theta correction must succeed");

    // Gradient: central FD of C(θ) must equal correction.gradient (the
    // envelope gradient of the profile term is zero, so the correction IS
    // ∂C/∂θ).
    let step = 1e-6;
    for i in 0..m {
        let mut tp = vec![0.0; m];
        let mut tm = vec![0.0; m];
        tp[i] = step;
        tm[i] = -step;
        let fd = (c_of(&tp) - c_of(&tm)) / (2.0 * step);
        assert!(
            (fd - corrections.gradient[i]).abs() < 1e-6,
            "θ-correction gradient[{i}] {} vs FD {}",
            corrections.gradient[i],
            fd
        );
    }

    // Profile (envelope, r=0) Hessian: profile[i,j] = −s_iᵀ H0⁻¹ s_j — the term
    // the production outer Hessian already carries. profile + correction must
    // equal the FD Hessian of the FULL corrected objective, on EVERY block.
    // H0⁻¹s_j via the operator solve (no separate inverse dependency).
    let hinv0_s: Vec<Array1<f64>> = (0..m).map(|j| hop.solve(&score_derivs[j])).collect();
    let correction_h = corrections.hessian.expect("hessian requested");
    for i in 0..m {
        for j in 0..m {
            let mut tpp = vec![0.0; m];
            let mut tpm = vec![0.0; m];
            let mut tmp = vec![0.0; m];
            let mut tmm = vec![0.0; m];
            tpp[i] += step;
            tpp[j] += step;
            tpm[i] += step;
            tpm[j] -= step;
            tmp[i] -= step;
            tmp[j] += step;
            tmm[i] -= step;
            tmm[j] -= step;
            let fd_hess = (c_of(&tpp) - c_of(&tpm) - c_of(&tmp) + c_of(&tmm)) / (4.0 * step * step);
            let profile = -score_derivs[i].dot(&hinv0_s[j]);
            let analytic = profile + correction_h[[i, j]];
            assert!(
                (fd_hess - analytic).abs() < 1e-4,
                "θ-correction Hessian[{i},{j}]: profile {profile} + correction {} = {analytic} \
                 vs FD {fd_hess} (cross/ψψ blocks must be present)",
                correction_h[[i, j]]
            );
        }
    }

    // Sanity: at least one off-diagonal (cross) correction entry is nonzero,
    // so the test genuinely exercises the cross-block algebra.
    assert!(
        correction_h[[0, 2]].abs() + correction_h[[1, 2]].abs() > 1e-9,
        "cross-block correction must be nonzero in this fixture"
    );
}

/// BUG-2 regression: cert exit with r_proj = 0 must not pass an inflated
/// `|g|∞ = 1e20` gradient through the envelope tripwire. Contract under
/// test: either suppress (gradient=None) or produce a numerically honest
/// gradient (|g|∞·√ε ≤ 4·|cost|).
#[test]
pub(crate) fn cert_zero_residual_must_not_emit_unbounded_gradient_through_gate() {
    // Profiled Gaussian does not satisfy the fixed-dispersion IFT identity
    // used by the projected KKT residual correction, so an inconsistent
    // envelope gradient remains a soft "unavailable derivative" result
    // rather than a missing-residual contract violation.
    let solution = build_sentinel_tripwire_solution(
        DispersionHandling::ProfiledGaussian,
        Some(ProjectedKktResidual::from_active_projected(array![
            0.0, 0.0
        ])),
    );

    let result = reml_laml_evaluate(&solution, &[0.0], EvalMode::ValueGradientHessian, None)
        .expect("constrained-stationary cert evaluation");

    let cost_scale = result.cost.abs().max(1.0);
    let resolve_step = f64::EPSILON.sqrt();
    let max_abs = match result.gradient.as_ref() {
        Some(g) => g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max),
        None => 0.0, // suppressed is acceptable
    };
    let predicted_change = max_abs * resolve_step;
    let ratio = predicted_change / cost_scale;
    assert!(
        result.gradient.is_none() || (ratio <= 4.0 && max_abs.is_finite()),
        "BUG-2 REGRESSION: cert exit with r_proj = 0 passed an inflated gradient \
             through the tripwire. |grad|∞ = {:.3e}, predicted Δcost along √ε step = \
             {:.3e}, cost = {:.3e}, ratio = {:.3e} (must be ≤ 4 OR gradient = None). \
             At r_proj = 0 the projected-residual correction is identically zero \
             (see BUG-1 test), so the inflated envelope gradient must remain \
             unavailable to the outer optimizer.",
        max_abs,
        predicted_change,
        cost_scale,
        ratio,
    );
}

/// Regression test for the constraint-tangent LAML projection
/// (Wood 2011 §4; Wood–Pya–Säfken 2016 §3; Marra–Wood 2012 §2).
///
/// With an active linear inequality constraint pinning a parameter at
/// its bound, the principled REML/LAML outer cost lives on the
/// constraint tangent space `T = null(A_act)`:
///
///   cost   = … + ½ log|Zᵀ H Z|  − ½ log|Zᵀ S(λ) Z|_+
///   grad_k = … + ½ tr((Zᵀ H Z)⁻¹ Zᵀ (λ_k S_k) Z) − ½ ∂_k log|Zᵀ S Z|_+
///
/// #931 pass-2 bit-identity pin: `ThetaModeResponseKernel`'s emissions
/// equal the pre-port per-site assemblies EXACTLY (same factorization,
/// same solve shapes, bitwise-equal outputs) in both selection regimes.
///
/// The pre-port code at the four consumer sites is reproduced inline
/// here as the reference:
///   * unconstrained, per-vector  → `hop.solve(rhs)`         (dense
///     `compute_outer_hessian` ρ/ext fallbacks);
///   * unconstrained, stacked     → `hop.solve_multi(stack)` (gradient
///     site, `build_outer_hessian_operator` fallback);
///   * constrained (active A_act) → per-vector
///     `with_active_constraints(..).apply_pseudo_inverse(rhs)`;
///   * box-masked ρ coordinate    → exact zeros (old code skipped the
///     solve; the kernel maps the zero RHS column to exact zeros by
///     linearity).
/// Any future edit that lets one shape drift from its reference breaks
/// this test bit-for-bit, which is the point.
#[test]
pub(crate) fn theta_mode_response_kernel_matches_preport_assembly_bitwise() {
    use crate::model_types::ActiveLinearConstraintBlock;

    let h = array![[2.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 1.0]];
    let hop = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let rhs_a = array![0.7, -1.3, 0.4];
    let rhs_b = array![-0.2, 0.9, 2.1];

    // ── Unconstrained regime: full-Hessian solve, both shapes. ──
    let kernel_free = ThetaModeResponseKernel::select(None, None, &hop);
    let one_new = kernel_free.respond_one(&rhs_a);
    let one_ref = hop.solve(&rhs_a);
    for (n, r) in one_new.iter().zip(one_ref.iter()) {
        assert_eq!(n.to_bits(), r.to_bits(), "respond_one vs hop.solve");
    }
    let mut stack = Array2::<f64>::zeros((3, 3));
    stack.column_mut(0).assign(&rhs_a);
    // column 1 stays zero: a box-masked ρ coordinate's RHS.
    stack.column_mut(2).assign(&rhs_b);
    let stack_new = kernel_free.respond_stack(&stack);
    let stack_ref = hop.solve_multi(&stack);
    for (n, r) in stack_new.iter().zip(stack_ref.iter()) {
        assert_eq!(n.to_bits(), r.to_bits(), "respond_stack vs solve_multi");
    }
    assert!(
        stack_new.column(1).iter().all(|v| *v == 0.0),
        "masked zero RHS column must emit exact zeros"
    );

    // ── Constrained regime: lifted kernel K_T, selection + emission. ──
    let trace = PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((3, 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
        h_proj_inverse: array![[0.5, 0.1], [0.1, 0.8]],
        logdet_correction: 0.0,
    };
    let block = ActiveLinearConstraintBlock {
        a: array![[1.0, 1.0, 0.0]],
    };
    let kernel_con = ThetaModeResponseKernel::select(Some(&trace), Some(&block), &hop);
    // Pre-port reference: build the constrained kernel the way every
    // site did, apply per vector.
    let ck_ref = trace.with_active_constraints(block.a.view());
    assert!(ck_ref.has_active_constraints());
    for rhs in [&rhs_a, &rhs_b] {
        let v_new = kernel_con.respond_one(rhs);
        let v_ref = ck_ref.apply_pseudo_inverse(rhs);
        for (n, r) in v_new.iter().zip(v_ref.iter()) {
            assert_eq!(n.to_bits(), r.to_bits(), "constrained respond_one vs K_T");
        }
        // The pass-2 certify invariant: the emission lies in ker(A_act).
        let tangency = block.a.dot(&v_new);
        assert!(
            tangency[0].abs() <= 1e-12 * (1.0 + v_new.iter().map(|x| x.abs()).sum::<f64>()),
            "constrained mode response must satisfy A_act·v = 0, got {}",
            tangency[0]
        );
    }
    // Stacked constrained emission = per-column K_T applies in order,
    // masked column included (zero in, exact zero out).
    let con_stack_new = kernel_con.respond_stack(&stack);
    for (j, rhs) in [Some(&rhs_a), None, Some(&rhs_b)].iter().enumerate() {
        let v_ref = match rhs {
            Some(rhs) => ck_ref.apply_pseudo_inverse(rhs),
            None => Array1::<f64>::zeros(3),
        };
        for (n, r) in con_stack_new.column(j).iter().zip(v_ref.iter()) {
            assert_eq!(
                n.to_bits(),
                r.to_bits(),
                "constrained respond_stack column {j} vs per-vector K_T"
            );
        }
    }

    // ── Selection rule edge: subspace without active constraints must
    // still take the FULL solve (the near-separable null(S₊) rule). ──
    let kernel_subspace_only = ThetaModeResponseKernel::select(Some(&trace), None, &hop);
    let v_sub = kernel_subspace_only.respond_one(&rhs_a);
    for (n, r) in v_sub.iter().zip(one_ref.iter()) {
        assert_eq!(
            n.to_bits(),
            r.to_bits(),
            "subspace-without-constraints must route through the full H⁻¹"
        );
    }
}

/// The unified evaluator dispatches to `try_tangent_projected_evaluate`
/// at the top of `reml_laml_evaluate`, so this test verifies that under
/// an active constraint set the returned gradient stays bounded
/// independent of σ_min(H) — the unprojected full-space trace
/// `½ tr(H⁻¹·∂H/∂ρ_k)` would blow up as 1/σ_min(H) here while the
/// projected trace `½ tr((ZᵀHZ)⁻¹·Zᵀ·λ_k S_k·Z)` is O(1).
#[test]
pub(crate) fn envelope_gradient_uses_constraint_tangent_projection() {
    use crate::model_types::ActiveLinearConstraintBlock;

    // Three-parameter Gaussian REML. Choose data so the optimum places
    // β₂ at its lower bound β₂ ≥ 0.5 — the active constraint
    // a = [0, 0, 1], b = 0.5. Picking λ_k so that S_k has nonzero
    // mass along the constraint normal e = [0, 0, 1] makes
    // eᵀ S_k e > 0, which per codex is the condition under which the
    // unprojected trace tr(H⁻¹·λ_k S_k) inflates while the projected
    // trace tr((ZᵀHZ)⁻¹·Zᵀ λ_k S_k Z) stays O(1).
    let xtx = array![[2.0, 0.1, 0.0], [0.1, 2.0, 0.0], [0.0, 0.0, 1.0e-10]];
    let s1 = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let s2 = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let xty = array![1.0, 0.5, 0.0];

    let rho = vec![0.0_f64, 0.0_f64];
    let lambdas: Vec<f64> = rho.iter().map(|r| r.exp()).collect();
    let mut h_mat = xtx.clone();
    h_mat.scaled_add(lambdas[0], &s1);
    h_mat.scaled_add(lambdas[1], &s2);
    let op = DenseSpectralOperator::from_symmetric(&h_mat).unwrap();
    let beta_unconstrained = op.solve(&xty);
    // Force β₂ = 0.5 (active bound) and recover β₀, β₁ minimising the
    // remaining quadratic — i.e. β̂ is the *constrained* solution.
    assert!(beta_unconstrained[2] < 0.5);
    let beta_hat = array![xty[0] / h_mat[[0, 0]], xty[1] / h_mat[[1, 1]], 0.5];

    let a_act = array![[0.0, 0.0, 1.0]];
    let active = ActiveLinearConstraintBlock { a: a_act };

    let mut sol = build_gaussian_solution_at_beta(&rho, beta_hat.clone(), true);
    sol.dispersion = DispersionHandling::Fixed {
        phi: 1.0,
        include_logdet_h: true,
        include_logdet_s: true,
    };
    sol.active_constraints = Some(Arc::new(active));

    let result = reml_laml_evaluate(&sol, &rho, EvalMode::ValueAndGradient, None);

    // Under the active constraint set the projected gradient must be
    // bounded independent of σ_min(H). σ_min(ZᵀHZ) is O(1) by
    // construction here (the active normal e = [0,0,1] aligns with the
    // ill-conditioned direction in H), so the tangent-projected gradient
    // is finite and O(1).
    match result {
        Ok(r) => {
            let grad = r
                .gradient
                .expect("tangent dispatch must emit a finite projected gradient");
            let max_abs = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
            assert!(
                max_abs.is_finite() && max_abs < 1.0e6,
                "projected gradient must be bounded by σ_min(ZᵀHZ)⁻¹ (O(1) here); \
                     got |grad|∞ = {:.3e}",
                max_abs,
            );
        }
        Err(err) => {
            panic!("tangent-projected evaluator must succeed under active constraints, got: {err}")
        }
    }
}

/// Hard reproducer for the large-scale missing-residual path. In fixed-dispersion
/// LAML, an envelope-inconsistent derivative request with
/// `kkt_residual=None` is not a recoverable value-gradient result: the
/// evaluator cannot distinguish "exact KKT" from "convergent inner path
/// forgot to hand over the projected residual". The principled response is
/// a contract error naming `BlockwiseInnerResult::kkt_residual`, not
/// `gradient=None` that the outer seed validator later reports as
/// non-finite derivatives.
#[test]
pub(crate) fn aou_missing_projected_kkt_residual_is_contract_error() {
    let solution = build_sentinel_tripwire_solution(
        DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        None,
    );

    let err = match reml_laml_evaluate(&solution, &[0.0], EvalMode::ValueGradientHessian, None) {
        Ok(_) => panic!("missing projected KKT residual must be a hard contract error"),
        Err(err) => err.to_string(),
    };
    assert!(
        err.contains("fixed-dispersion derivative contract violated")
            && err.contains("BlockwiseInnerResult::kkt_residual"),
        "unexpected error for missing projected residual: {err}"
    );
}

#[test]
pub(crate) fn envelope_inconsistent_gradient_skips_outer_hessian_assembly() {
    // Profiled Gaussian does not satisfy the fixed-dispersion IFT identity
    // used by the projected KKT residual correction, so an inconsistent
    // envelope gradient remains a soft "unavailable derivative" result
    // rather than a missing-residual contract violation.
    let solution = build_sentinel_tripwire_solution(DispersionHandling::ProfiledGaussian, None);

    let result = reml_laml_evaluate(&solution, &[0.0], EvalMode::ValueGradientHessian, None)
        .expect("envelope tripwire evaluation");
    assert!(
        result.gradient.is_none(),
        "inconsistent envelope gradient should be suppressed"
    );
    assert!(
        matches!(result.hessian, gam_problem::HessianValue::Unavailable),
        "inconsistent envelope gradient should skip Hessian assembly"
    );
}

#[test]
fn a_suppressed_envelope_gradient_is_refused_never_zeroed_979() {
    // A caller that turned the suppressed gradient into zeros handed the outer optimizer a
    // stationary point: BFGS converged on ||g|| = 0 and the screening certificate called it
    // stationary (#979, job 1131465). Every derivative-bearing mode must refuse, and only a
    // value-only evaluation, whose gradient slot nobody reads, gets the zero placeholder.
    let solution = build_sentinel_tripwire_solution(DispersionHandling::ProfiledGaussian, None);
    for mode in [EvalMode::ValueAndGradient, EvalMode::ValueGradientHessian] {
        let mut suppressed = reml_laml_evaluate(&solution, &[0.0], mode, None)
            .expect("envelope tripwire evaluation");
        assert!(
            suppressed.gradient.is_none(),
            "the sentinel fixture must trip the envelope tripwire in {mode:?}"
        );
        let refusal = suppressed
            .gradient_for_mode(mode, 1)
            .expect_err("a suppressed gradient must be refused, never zeroed");
        assert!(
            refusal.contains("envelope-gradient tripwire"),
            "unexpected refusal in {mode:?}: {refusal}"
        );
    }

    let mut value_only = reml_laml_evaluate(&solution, &[0.0], EvalMode::ValueOnly, None)
        .expect("value-only evaluation");
    assert!(value_only.gradient.is_none(), "a value-only evaluation computes no gradient");
    let placeholder = value_only
        .gradient_for_mode(EvalMode::ValueOnly, 1)
        .expect("value-only placeholder");
    assert_eq!(placeholder.len(), 1);
    assert!(placeholder.iter().all(|value| *value == 0.0));
}

/// An outer objective over the sentinel tripwire fixture that takes its gradient the way
/// every production consumer does, through [`RemlLamlResult::gradient_for_mode`], and raises
/// the refusal as the same `TrialPointRefused`.
struct TripwireOuterObjective {
    solution: InnerSolution<'static>,
    derivative_refusals: usize,
}

impl TripwireOuterObjective {
    fn evaluate(
        &mut self,
        rho: &Array1<f64>,
        mode: EvalMode,
    ) -> Result<gam_problem::OuterEval, gam_problem::EstimationError> {
        let rho_slice = rho.as_slice().expect("the outer rho is contiguous");
        let mut result = reml_laml_evaluate(&self.solution, rho_slice, mode, None)
            .map_err(|error| gam_problem::EstimationError::InvalidInput(error.to_string()))?;
        let gradient = match result.gradient_for_mode(mode, rho.len()) {
            Ok(gradient) => gradient,
            Err(reason) => {
                self.derivative_refusals += 1;
                return Err(gam_problem::EstimationError::TrialPointRefused { reason });
            }
        };
        Ok(gam_problem::OuterEval {
            cost: result.cost,
            gradient,
            hessian: gam_problem::HessianValue::Unavailable,
            inner_beta_hint: None,
        })
    }
}

impl crate::rho_optimizer::OuterObjective for TripwireOuterObjective {
    fn capability(&self) -> crate::rho_optimizer::OuterCapability {
        crate::rho_optimizer::OuterCapability {
            gradient: gam_problem::Derivative::Analytic,
            hessian: gam_problem::DeclaredHessianForm::Unavailable,
            n_params: 1,
            psi_dim: 0,
            fixed_point_available: false,
            barrier_config: None,
            prefer_gradient_only: false,
            disable_fixed_point: true,
        }
    }
    fn eval_cost(&mut self, rho: &Array1<f64>) -> Result<f64, gam_problem::EstimationError> {
        self.evaluate(rho, EvalMode::ValueOnly).map(|evaluation| evaluation.cost)
    }
    fn eval(&mut self, rho: &Array1<f64>) -> Result<gam_problem::OuterEval, gam_problem::EstimationError> {
        self.evaluate(rho, EvalMode::ValueAndGradient)
    }
    fn eval_with_order(
        &mut self,
        rho: &Array1<f64>,
        order: crate::rho_optimizer::OuterEvalOrder,
    ) -> Result<gam_problem::OuterEval, gam_problem::EstimationError> {
        let mode = match order {
            crate::rho_optimizer::OuterEvalOrder::Value => EvalMode::ValueOnly,
            crate::rho_optimizer::OuterEvalOrder::ValueAndGradient => EvalMode::ValueAndGradient,
            crate::rho_optimizer::OuterEvalOrder::ValueGradientHessian => {
                EvalMode::ValueGradientHessian
            }
        };
        self.evaluate(rho, mode)
    }
    fn reset(&mut self) {
        // The sentinel inner solution is fixed, so there is no warm state to re-baseline.
    }
    fn seed_inner_state(
        &mut self,
        beta: &Array1<f64>,
    ) -> Result<crate::rho_optimizer::SeedOutcome, gam_problem::EstimationError> {
        if beta.iter().any(|value| !value.is_finite()) {
            return Err(gam_problem::EstimationError::RemlOptimizationFailed(
                "the tripwire objective was offered a non-finite inner seed".to_string(),
            ));
        }
        Ok(crate::rho_optimizer::SeedOutcome::NoSlot)
    }
}

#[test]
fn an_outer_search_refuses_where_the_envelope_tripwire_fires_979() {
    // Every derivative-bearing evaluation of this objective trips the envelope tripwire. A
    // search that took the suppressed gradient as zeros converged on its first gradient
    // evaluation and certified |g| = 0; the #979 160x6 survival repro did exactly that (job
    // 1131465). The search must instead meet the refusal and return no converged result.
    let mut objective = TripwireOuterObjective {
        solution: build_sentinel_tripwire_solution(DispersionHandling::ProfiledGaussian, None),
        derivative_refusals: 0,
    };
    let outcome = crate::rho_optimizer::run_outer(
        &mut objective,
        &crate::rho_optimizer::OuterConfig::default(),
        "envelope tripwire #979",
    );
    assert!(
        objective.derivative_refusals > 0,
        "the outer search never requested a derivative-bearing evaluation"
    );
    assert!(
        outcome.is_err(),
        "the outer search returned a result where every gradient was suppressed by the envelope \
         tripwire"
    );
}

#[test]
pub(crate) fn test_dense_spectral_operator_simple() {
    // 2×2 diagonal matrix: H = diag(2, 5)
    let h = Array2::from_diag(&array![2.0, 5.0]);
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();

    // logdet = ln(2) + ln(5)
    let expected_logdet = 2.0_f64.ln() + 5.0_f64.ln();
    assert!((op.logdet() - expected_logdet).abs() < 1e-12);

    // tr(H⁻¹ I) = 1/2 + 1/5 = 0.7
    let id = Array2::eye(2);
    let trace = op.trace_hinv_product(&id);
    assert!((trace - 0.7).abs() < 1e-12);

    // solve: H⁻¹ [1, 1] = [0.5, 0.2]
    let rhs = array![1.0, 1.0];
    let sol = op.solve(&rhs);
    assert!((sol[0] - 0.5).abs() < 1e-12);
    assert!((sol[1] - 0.2).abs() < 1e-12);

    assert_eq!(sol.len(), 2);
}

#[test]
fn structural_firth_rank_preserves_weaker_smooth_trace() {
    // An intercept, two independently penalized smooth directions, and an
    // actual structural alias. Increasing the first λ cannot remove the
    // second block from the Laplace integral or its mode response.
    let second_lambda = 1e4;
    for first_lambda in [1.0, 1e8, 1e13] {
        let h = Array2::from_diag(&array![3.0, 2.0 + first_lambda, 5.0 + second_lambda, 0.0]);
        let op = DenseSpectralOperator::from_symmetric_with_structural_rank(&h, 3).unwrap();
        let second_drift = Array2::from_diag(&array![0.0, 0.0, second_lambda, 0.0]);
        let expected = second_lambda / (5.0 + second_lambda);
        assert!((op.trace_logdet_gradient(&second_drift) - expected).abs() < 1e-12);
        assert!(
            (op.solve(&array![0.0, 0.0, 1.0, 0.0])[2] - 1.0 / (5.0 + second_lambda)).abs() < 1e-15
        );
        assert_eq!(op.solve(&array![0.0, 0.0, 0.0, 1.0])[3], 0.0);
        let expected_logdet =
            3.0_f64.ln() + (2.0_f64 + first_lambda).ln() + (5.0_f64 + second_lambda).ln();
        assert!((op.logdet() - expected_logdet).abs() < 1e-12);
    }
    let saddle_with_alias = Array2::from_diag(&array![-1.0, 1e-17, 2.0]);
    assert!(
        DenseSpectralOperator::from_symmetric_with_structural_rank(&saddle_with_alias, 2).is_err()
    );
}

#[test]
pub(crate) fn test_dense_spectral_operator_solve_multi_matches_column_solves() {
    let h = array![[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0],];
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let rhs = array![[1.0, -1.0], [0.5, 2.0], [3.0, 0.25],];

    let multi = op.solve_multi(&rhs);
    for col in 0..rhs.ncols() {
        let single = op.solve(&rhs.column(col).to_owned());
        for row in 0..rhs.nrows() {
            let err = (multi[[row, col]] - single[row]).abs();
            assert!(
                err < 1e-12,
                "solve_multi mismatch at ({row}, {col}): multi={}, single={}",
                multi[[row, col]],
                single[row]
            );
        }
    }
}

#[test]
pub(crate) fn test_dense_spectral_operator_cross_trace_matches_column_solves() {
    let h = array![[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0],];
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let a = array![[1.0, 0.2, -0.1], [0.2, 2.0, 0.3], [-0.1, 0.3, 0.5],];
    let b = array![[0.5, -0.4, 0.1], [-0.4, 1.5, 0.25], [0.1, 0.25, 0.75],];

    let expected = (&op.solve_multi(&a).t() * &op.solve_multi(&b)).sum();
    let exact = op.trace_hinv_product_cross(&a, &b);

    assert_relative_eq!(exact, expected, epsilon = 1e-12, max_relative = 1e-12);
}

#[test]
pub(crate) fn test_dense_spectral_operator_operator_cross_matches_dense_formula() {
    let h = array![[5.0, 0.5, 0.25], [0.5, 3.5, 0.2], [0.25, 0.2, 2.5],];
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let dense = array![[1.0, 0.1, -0.2], [0.1, 0.75, 0.3], [-0.2, 0.3, 1.25],];
    let other = array![[0.6, -0.3, 0.15], [-0.3, 1.1, 0.05], [0.15, 0.05, 0.9],];
    let other_op = DenseMatrixHyperOperator {
        matrix: other.clone(),
    };

    let expected = op.trace_hinv_product_cross(&dense, &other);
    let mixed = op.trace_hinv_matrix_operator_cross(&dense, &other_op);
    let operator = op.trace_hinv_operator_cross(&other_op, &other_op);
    let operator_expected = op.trace_hinv_product_cross(&other, &other);

    assert_relative_eq!(mixed, expected, epsilon = 1e-12, max_relative = 1e-12);
    assert_relative_eq!(
        operator,
        operator_expected,
        epsilon = 1e-12,
        max_relative = 1e-12
    );
}

#[test]
pub(crate) fn test_hyper_coord_total_drift_result_keeps_operator_and_dense_correction() {
    let h = array![[4.0, 0.25], [0.25, 3.0],];
    let hop = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let base = array![[1.0, 0.2], [0.2, 0.5],];
    let corr = array![[0.3, -0.1], [-0.1, 0.4],];
    let drift = HyperCoordDrift::from_operator(Arc::new(DenseMatrixHyperOperator {
        matrix: base.clone(),
    }));
    let correction = DriftDerivResult::Dense(corr.clone());

    let combined = hyper_coord_total_drift_result(&drift, Some(&correction), h.nrows());
    let expected = hop.trace_logdet_gradient(&(&base + &corr));

    assert_relative_eq!(
        combined.trace_logdet(&hop),
        expected,
        epsilon = 1e-12,
        max_relative = 1e-12
    );
}

#[test]
pub(crate) fn test_dense_spectral_operator_rotated_logdet_cross_matches_dense_path() {
    let h = array![[4.0, 0.5, 0.2], [0.5, 2.5, 0.3], [0.2, 0.3, 1.75],];
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let a = array![[0.8, 0.2, -0.1], [0.2, 1.4, 0.35], [-0.1, 0.35, 0.9],];
    let b = array![[1.2, -0.25, 0.05], [-0.25, 0.7, 0.15], [0.05, 0.15, 0.6],];

    let a_rot = op.rotate_to_eigenbasis(&a);
    let b_rot = op.rotate_to_eigenbasis(&b);

    let direct = op.trace_logdet_hessian_cross(&a, &b);
    let rotated = op.trace_logdet_hessian_cross_rotated(&a_rot, &b_rot);

    assert_relative_eq!(rotated, direct, epsilon = 1e-12, max_relative = 1e-12);
}

#[test]
pub(crate) fn test_dense_spectral_operator_batched_logdet_crosses_match_pairwise() {
    // The batched GEMM contraction regroups the same Σ_{a,b} sum the pairwise
    // kernel evaluates, so the two agree to rounding for every (i, j).
    let p = 7usize;
    let m = 5usize;
    let mut state = 0xC205_5EED_u64;
    let mut unit = || {
        let bits = gam_linalg::utils::splitmix64(&mut state) >> 11;
        (bits as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut root = Array2::<f64>::zeros((p, p));
    root.mapv_inplace(|_| unit());
    let mut h = root.t().dot(&root);
    for d in 0..p {
        h[[d, d]] += 0.5;
    }
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let rotated: Vec<Array2<f64>> = (0..m)
        .map(|_| {
            let mut drift = Array2::<f64>::zeros((p, p));
            drift.mapv_inplace(|_| unit());
            let drift = &drift + &drift.t();
            op.rotate_to_eigenbasis(&drift)
        })
        .collect();

    let batched = op.trace_logdet_hessian_crosses_rotated(&rotated);
    for i in 0..m {
        for j in 0..m {
            let pairwise = op.trace_logdet_hessian_cross_rotated(&rotated[i], &rotated[j]);
            assert_relative_eq!(
                batched[[i, j]],
                pairwise,
                epsilon = 1e-12,
                max_relative = 1e-12
            );
        }
    }
}

#[test]
pub(crate) fn test_dense_spectral_root_drift_crosses_match_pairwise_dense() {
    // Block-root drifts contract through the logdet kernel factor W (H⁺ = WWᵀ)
    // without forming p × p drifts; every (i, j) must match the pairwise kernel
    // on the materialized drifts, for root–root, root–rotated and
    // rotated–rotated pairs, with and without the factored exact spectrum.
    fn unit(state: &mut u64) -> f64 {
        let bits = gam_linalg::utils::splitmix64(state) >> 11;
        (bits as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }
    fn random(state: &mut u64, rows: usize, cols: usize) -> Array2<f64> {
        Array2::from_shape_fn((rows, cols), |_| unit(state))
    }
    let p = 13usize;
    let mut state = 0x2F0C_4A11_u64;
    let x = random(&mut state, p + 4, p);
    let mut h = x.t().dot(&x);
    for d in 0..p {
        h[[d, d]] += 0.25;
    }
    let x_short = random(&mut state, p - 2, p);
    let h_singular = x_short.t().dot(&x_short);
    let root_a = random(&mut state, 3, 4);
    let mut root_b = Array2::<f64>::zeros((2, 5));
    root_b[[0, 1]] = 1.5;
    root_b[[1, 4]] = -0.7;
    let root_c = random(&mut state, 6, 6);
    let roots = [
        BlockRootDrift {
            root: root_a.view(),
            start: 0,
            end: 4,
            scale: 2.3,
        },
        BlockRootDrift {
            root: root_b.view(),
            start: 6,
            end: 11,
            scale: 0.4,
        },
        BlockRootDrift {
            root: root_c.view(),
            start: 7,
            end: 13,
            scale: 1.1e3,
        },
    ];
    let dense: Vec<Array2<f64>> = (0..2)
        .map(|_| {
            let d = random(&mut state, p, p);
            &d + &d.t()
        })
        .collect();
    let operators = [
        (DenseSpectralOperator::from_symmetric(&h).unwrap(), false),
        (
            DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::PositiveDefinite)
                .unwrap(),
            true,
        ),
        (
            DenseSpectralOperator::from_symmetric_with_structural_rank(&h_singular, p - 2)
                .unwrap(),
            true,
        ),
    ];
    for (op, factored) in operators {
        assert_eq!(op.logdet_hessian_kernel_factor().is_some(), factored);
        assert!(op.contracts_block_root_drifts());
        let materialized: Vec<Array2<f64>> = roots
            .iter()
            .map(|root| root.to_dense(p))
            .chain(dense.iter().cloned())
            .collect();
        let drifts: Vec<EigenbasisDrift<'_>> = roots
            .iter()
            .map(|root| EigenbasisDrift::Root(*root))
            .chain(
                dense
                    .iter()
                    .map(|d| EigenbasisDrift::Rotated(op.rotate_to_eigenbasis(d))),
            )
            .collect();
        let batched = op.trace_logdet_hessian_crosses(drifts);
        for i in 0..materialized.len() {
            for j in 0..materialized.len() {
                let pairwise = op.trace_logdet_hessian_cross(&materialized[i], &materialized[j]);
                assert_relative_eq!(
                    batched[[i, j]],
                    pairwise,
                    epsilon = 1e-10 * pairwise.abs().max(1.0),
                    max_relative = 1e-10
                );
            }
        }
        let pair = op.trace_logdet_hessian_cross_block_roots(roots[0], roots[2]);
        let pairwise = op.trace_logdet_hessian_cross(&materialized[0], &materialized[2]);
        assert_relative_eq!(pair, pairwise, epsilon = 1e-10, max_relative = 1e-10);
    }
}

#[test]
pub(crate) fn test_compute_adjoint_z_c_streaming_matches_dense_reference() {
    // streaming and dense paths differ only by reordering the sum that builds v;
    // with n=64, p=8 the gap is bounded by O(εn) ≈ 1e-14.
    let n = 64usize;
    let p = 8usize;
    let mut state = 0x5EED_C0FFEE_u64;
    let unit = |state: &mut u64| {
        let bits = gam_linalg::utils::splitmix64(state) >> 11;
        (bits as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };

    let mut x_data = Array2::<f64>::zeros((n, p));
    for i in 0..n {
        for j in 0..p {
            x_data[[i, j]] = unit(&mut state);
        }
    }
    let mut c_array = Array1::<f64>::zeros(n);
    for i in 0..n {
        c_array[i] = unit(&mut state);
    }

    let mut m = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        for j in 0..p {
            m[[i, j]] = unit(&mut state);
        }
    }
    let mut h = m.t().dot(&m);
    for i in 0..p {
        h[[i, i]] += p as f64;
    }
    let hop = DenseSpectralOperator::from_symmetric(&h).unwrap();

    let x = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x_data.clone()));
    let ing = ScalarGlmIngredients {
        c_array: &c_array,
        d_array: None,
        x: &x,
    };
    // Construct h_dense = diag(X H⁻¹ Xᵀ) via solve_multi for the dense reference.
    let z_full = hop.solve_multi(&x_data.t().to_owned());
    let mut h_dense = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..p {
            acc += x_data[[i, j]] * z_full[[j, i]];
        }
        h_dense[i] = acc;
    }
    let streamed = compute_adjoint_z_c(
        &ing,
        &ThetaModeResponseKernel::select(None, None, &hop),
        &h_dense,
    ).expect("adjoint path");

    let mut t = h_dense.clone();
    Zip::from(&mut t)
        .and(&c_array)
        .for_each(|t_i, &c_i| *t_i *= c_i);
    let v = x_data.t().dot(&t);
    let reference = hop.solve(&v);

    for k in 0..p {
        assert_relative_eq!(
            streamed[k],
            reference[k],
            epsilon = 1e-12,
            max_relative = 1e-12
        );
    }
}

#[test]
pub(crate) fn fourth_derivative_trace_matrix_matches_scalar_pair_formula() {
    let n = 37usize;
    let p = 5usize;
    let t = 4usize;
    let mut state = 0xF047_ACE5_u64;
    let unit = |state: &mut u64| {
        let bits = gam_linalg::utils::splitmix64(state) >> 11;
        (bits as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };

    let mut x_data = Array2::<f64>::zeros((n, p));
    for i in 0..n {
        for j in 0..p {
            x_data[[i, j]] = unit(&mut state);
        }
    }
    let mut c_array = Array1::<f64>::zeros(n);
    let mut d_array = Array1::<f64>::zeros(n);
    let mut leverage = Array1::<f64>::zeros(n);
    for i in 0..n {
        c_array[i] = unit(&mut state);
        d_array[i] = unit(&mut state);
        leverage[i] = 0.25 + unit(&mut state).abs();
    }
    let x = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x_data));
    let ing = ScalarGlmIngredients {
        c_array: &c_array,
        d_array: Some(&d_array),
        x: &x,
    };

    let mut modes = Vec::with_capacity(t);
    for _ in 0..t {
        let mut mode = Array1::<f64>::zeros(p);
        for j in 0..p {
            mode[j] = unit(&mut state);
        }
        modes.push(mode);
    }
    let mode_refs = modes.iter().collect::<Vec<_>>();
    let gram = compute_fourth_derivative_trace_matrix(&ing, &mode_refs, &leverage)
        .expect("batched fourth trace")
        .expect("d-array is present");

    for i in 0..t {
        for j in 0..t {
            let scalar = compute_fourth_derivative_trace(&ing, &modes[i], &modes[j], &leverage)
                .expect("scalar fourth trace")
                .expect("d-array is present");
            assert_relative_eq!(gram[[i, j]], scalar, epsilon = 1e-10, max_relative = 1e-10);
        }
    }
}

#[test]
pub(crate) fn operator_hessian_matches_dense_with_operator_drifts_and_extended_glm_corrections() {
    let h = array![[1.0e-7, 0.0], [0.0, 2.7]];
    let hop = Arc::new(DenseSpectralOperator::from_symmetric(&h).unwrap());
    let beta = array![0.4, -0.7];
    let penalty_root = array![[1.2, 0.1], [0.0, 0.8]];
    let ext_drift = array![[0.45, -0.15], [-0.15, 0.35]];
    let x = array![[1.0, 0.2], [-0.4, 1.1], [0.7, -0.8]];
    let c_array = array![0.31, -0.27, 0.19];
    let d_array = array![0.17, -0.11, 0.23];
    let deriv_provider = SinglePredictorGlmDerivatives {
        c_array,
        d_array: Some(d_array),
        hessian_weights: Array1::ones(3),
        x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
    };

    let mut solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: -2.3,
        penalty_quadratic: 0.6,
        hessian_op: hop.clone(),
        mode_response_op: None,
        beta,
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root)],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![0.4],
            second: Some(array![[0.13]]),
        },
        deriv_provider: Box::new(deriv_provider),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 3,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ext_coords: vec![HyperCoord {
            a: -0.21,
            g: array![0.33, -0.42],
            drift: HyperCoordDrift::from_operator(Arc::new(DenseMatrixHyperOperator {
                matrix: ext_drift,
            })),
            ld_s: 0.07,
            b_depends_on_beta: false,
            is_penalty_like: false,
            firth_g: None,
            tk_eta_fixed: None,
            tk_x_fixed: None,
        }],
        ext_coord_pair_fn: Some(Arc::new(|_, _| {
            Ok(HyperCoordPair {
                a: 0.09,
                g: array![0.16, -0.12],
                b_mat: array![[0.08, 0.03], [0.03, -0.04]],
                b_operator: None,
                ld_s: -0.05,
            })
        })),
        rho_ext_pair_fn: Some(Arc::new(|_, _| {
            Ok(HyperCoordPair {
                a: -0.14,
                g: array![-0.18, 0.22],
                b_mat: array![[0.05, -0.02], [-0.02, 0.07]],
                b_operator: None,
                ld_s: 0.04,
            })
        })),
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };
    let rho: Vec<f64> = vec![0.2_f64];
    let lambdas: Vec<f64> = rho.iter().map(|value| value.exp()).collect();

    let (dense, operator, materialized) =
        dense_and_materialized_outer_hessian(&solution, &rho, &lambdas);

    for row in 0..dense.nrows() {
        for col in 0..dense.ncols() {
            let materialized_entry = materialized[[row, col]];
            let dense_entry = dense[[row, col]];
            let tolerance = 1e-10_f64.max(1e-10 * dense_entry.abs());
            assert!(
                (materialized_entry - dense_entry).abs() <= tolerance,
                "outer Hessian operator mismatch at ({row}, {col}): materialized={materialized_entry}, dense={dense_entry}"
            );
        }
    }

    let alpha = array![0.37, -0.58];
    let hvp = gam_problem::HessianOperator::apply(&operator, &alpha).expect("operator HVP");
    let dense_hvp = dense.dot(&alpha);
    for i in 0..hvp.len() {
        let tolerance = 1e-10_f64.max(1e-10 * dense_hvp[i].abs());
        assert!(
            (hvp[i] - dense_hvp[i]).abs() <= tolerance,
            "outer Hessian HVP mismatch at {i}: operator={}, dense={}",
            hvp[i],
            dense_hvp[i]
        );
    }

    // Pair construction is allowed to fail (for example, an immutable family
    // workspace can reject a malformed second-order row). Both Hessian
    // representations must return that evidence instead of panicking inside
    // an infallible callback.
    solution.ext_coord_pair_fn = Some(Arc::new(|ii, jj| {
        Err(format!("pair-workspace-refusal ({ii}, {jj})"))
    }));
    let dense_error = compute_outer_hessian(
        &solution,
        &rho,
        &lambdas,
        solution.hessian_op.as_ref(),
        solution.deriv_provider.as_ref(),
        None,
    )
    .expect_err("dense Hessian assembly must preserve pair callback failure");
    assert_eq!(dense_error, "pair-workspace-refusal (0, 0)");

    let kernel = solution
        .deriv_provider
        .outer_hessian_derivative_kernel()
        .expect("operator derivative kernel");
    let operator_error = build_outer_hessian_operator(
        &solution,
        &lambdas,
        solution.deriv_provider.as_ref(),
        kernel,
        None,
        None,
    )
    .err()
    .expect("operator Hessian assembly must preserve pair callback failure");
    assert_eq!(operator_error, "pair-workspace-refusal (0, 0)");
}

/// #740: the operator built with a direction-contracted ψψ hook (which
/// SKIPS the per-pair ψψ `base_h2`/`pair_a`/`pair_ld_s`/`pair_g` assembly and
/// applies the hook once per matvec) must materialize to the SAME dense outer
/// Hessian as the exact per-pair `compute_outer_hessian` path. The hook here
/// returns precisely the `α`-contraction of the same constant ψψ
/// `HyperCoordPair` the per-pair `ext_coord_pair_fn` produces, so any
/// divergence is a bug in the operator's hook injection (zeroed tables, the
/// `pair_a`/`ld_s`/`base_h2` adds, or the `-score` rhs replacement), not in
/// the contraction math. This is the solver-side half of the #740 exactness
/// gate (the family-side half — contracted kernel == per-pair — lives in
/// `bernoulli_contracted_psi_second_order_matches_per_pair_contraction`).
#[test]
pub(crate) fn operator_hessian_with_contracted_psi_hook_matches_per_pair_dense() {
    // WELL-CONDITIONED inner Hessian: both eigenvalues are O(1). A
    // near-singular H (e.g. a 1e-7 diagonal entry, as the sibling
    // spectral-regularization test deliberately uses) sends H⁻¹ ~1e7 and the
    // logdet-Hessian / IFT-correction terms to ~1e26, which drowns the O(1)
    // base_h2 ψψ contribution and makes the no-double-count guard see it as
    // ~0. With a sane H both ddot_H_ij terms are comparable, so the guard and
    // the equivalence both exercise a live base_h2 ψψ.
    let h = array![[1.3, 0.2], [0.2, 2.1]];
    let hop = Arc::new(DenseSpectralOperator::from_symmetric(&h).unwrap());
    let beta = array![0.4, -0.7];
    let penalty_root = array![[1.2, 0.1], [0.0, 0.8]];
    let ext_drift = array![[0.45, -0.15], [-0.15, 0.35]];
    let x = array![[1.0, 0.2], [-0.4, 1.1], [0.7, -0.8]];
    let c_array = array![0.31, -0.27, 0.19];
    let d_array = array![0.17, -0.11, 0.23];

    // The constant ψψ pair the per-pair `ext_coord_pair_fn` returns; the hook
    // must reproduce its `α`-contraction exactly (ext_dim = 1, so the only
    // ψψ pair is (0, 0)). `psi_pair_b` (the ψψ second drift = base_h2 source)
    // is sized O(1) so its trace is a meaningful fraction of the total ψ-row
    // diagonal once H is well-conditioned — the no-double-count guard then
    // sees a genuinely live base_h2 ψψ.
    let psi_pair_a = 0.09_f64;
    let psi_pair_g = array![0.16_f64, -0.12];
    let psi_pair_b = array![[0.85_f64, 0.30], [0.30, 0.62]];
    let psi_pair_ld_s = -0.05_f64;

    // Build the solution twice from a shared closure so the per-pair fixture
    // (used by the dense path) and the hook (used by the operator) draw from
    // the SAME constant ψψ pair.
    let build_solution = |with_hook: bool| {
        let deriv_provider = SinglePredictorGlmDerivatives {
            c_array: c_array.clone(),
            d_array: Some(d_array.clone()),
            hessian_weights: Array1::ones(3),
            x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                x.clone(),
            )),
        };
        let contracted_psi_second_order: Option<ContractedPsiSecondOrderFn> = if with_hook {
            let g = psi_pair_g.clone();
            let b = psi_pair_b.clone();
            Some(Arc::new(move |alpha_psi: &[f64]| {
                let a0 = alpha_psi[0];
                Ok(Some(ContractedPsiSecondOrder {
                    objective: array![a0 * psi_pair_a],
                    score: {
                        let mut s = Array2::<f64>::zeros((1, 2));
                        s.row_mut(0).assign(&g.mapv(|v| a0 * v));
                        s
                    },
                    hessian: vec![DriftDerivResult::Dense(b.mapv(|v| a0 * v))],
                    ld_s: array![a0 * psi_pair_ld_s],
                }))
            }) as ContractedPsiSecondOrderFn)
        } else {
            None
        };
        let pair_b_for_dense = psi_pair_b.clone();
        InnerSolution {
            cone_normalizer: None,
            log_likelihood: -2.3,
            penalty_quadratic: 0.6,
            hessian_op: hop.clone(),
            mode_response_op: None,
            beta: beta.clone(),
            penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root.clone())],
            penalty_logdet: PenaltyLogdetDerivs {
                value: 0.0,
                first: array![0.4],
                second: Some(array![[0.13]]),
            },
            deriv_provider: Box::new(deriv_provider),
            firth: None,
            hessian_logdet_correction: 0.0,
            penalty_subspace_trace: None,
            rho_curvature_scale: 1.0,
            rho_prior: gam_problem::RhoPrior::Flat,
            n_observations: 3,
            nullspace_dim: 0.0,
            gaussian_weight_log_sum_half: 0.0,
            dp_floor_scale: 1.0,
            dispersion: DispersionHandling::Fixed {
                phi: 1.0,
                include_logdet_h: true,
                include_logdet_s: true,
            },
            ext_coords: vec![HyperCoord {
                a: -0.21,
                g: array![0.33, -0.42],
                drift: HyperCoordDrift::from_operator(Arc::new(DenseMatrixHyperOperator {
                    matrix: ext_drift.clone(),
                })),
                ld_s: 0.07,
                b_depends_on_beta: false,
                is_penalty_like: false,
                firth_g: None,
                tk_eta_fixed: None,
                tk_x_fixed: None,
            }],
            ext_coord_pair_fn: Some(Arc::new(move |_, _| {
                Ok(HyperCoordPair {
                    a: psi_pair_a,
                    g: array![0.16, -0.12],
                    b_mat: pair_b_for_dense.clone(),
                    b_operator: None,
                    ld_s: psi_pair_ld_s,
                })
            })),
            rho_ext_pair_fn: Some(Arc::new(|_, _| {
                Ok(HyperCoordPair {
                    a: -0.14,
                    g: array![-0.18, 0.22],
                    b_mat: array![[0.05, -0.02], [-0.02, 0.07]],
                    b_operator: None,
                    ld_s: 0.04,
                })
            })),
            fixed_drift_deriv: None,
            contracted_psi_second_order,
            barrier_config: None,
            kkt_residual: None,
            active_constraints: None,
        }
    };

    let rho: Vec<f64> = vec![0.2_f64];
    let lambdas: Vec<f64> = rho.iter().map(|value| value.exp()).collect();

    // Per-pair dense path (no hook).
    let dense_solution = build_solution(false);
    let dense = compute_outer_hessian(
        &dense_solution,
        &rho,
        &lambdas,
        dense_solution.hessian_op.as_ref(),
        dense_solution.deriv_provider.as_ref(),
        None,
    )
    .unwrap();

    // Operator path WITH the contracted hook (ψψ tables skipped at build,
    // hook applied per matvec).
    let hook_solution = build_solution(true);
    let kernel = hook_solution
        .deriv_provider
        .outer_hessian_derivative_kernel()
        .unwrap();
    let operator = build_outer_hessian_operator(
        &hook_solution,
        &lambdas,
        hook_solution.deriv_provider.as_ref(),
        kernel,
        None,
        None,
    )
    .unwrap();

    // #740 pin: the operator must NOT advertise dense materialization, so the
    // outer solver consumes it matrix-free (m CG matvecs) instead of
    // re-paying K basis-column probes — the asymptotic win. A future edit
    // flipping this to a cheap-to-materialize capability would silently
    // re-introduce K-column densification and kill the win; this pin fails
    // if that happens.
    assert!(
        matches!(
            gam_problem::HessianOperator::materialization(&operator),
            gam_problem::HessianMaterialization::Unavailable
        ),
        "#740 operator must advertise Unavailable materialization to stay matrix-free"
    );

    let materialized =
        gam_problem::HessianOperator::apply_mat(&operator, Array2::eye(operator.dim()).view())
            .unwrap();

    // CONTROL: the SAME operator built WITHOUT the hook (ψψ block filled from
    // the per-pair ext_coord_pair_fn tables) must already match the dense
    // per-pair path — this is the pre-existing UnifiedHessianOperator
    // path, unrelated to #740. If this control matches dense but the
    // hook-operator above does not, the divergence is isolated to the #740
    // hook-injection arithmetic (psi_contracted_contrib / the ψψ-skip).
    let control_solution = build_solution(false);
    let control_kernel = control_solution
        .deriv_provider
        .outer_hessian_derivative_kernel()
        .unwrap();
    let control_operator = build_outer_hessian_operator(
        &control_solution,
        &lambdas,
        control_solution.deriv_provider.as_ref(),
        control_kernel,
        None,
        None,
    )
    .unwrap();
    let control_mat = gam_problem::HessianOperator::apply_mat(
        &control_operator,
        Array2::eye(control_operator.dim()).view(),
    )
    .unwrap();

    for row in 0..dense.nrows() {
        for col in 0..dense.ncols() {
            let c = control_mat[[row, col]];
            let d = dense[[row, col]];
            let tol = 1e-9_f64.max(1e-9 * d.abs());
            assert!(
                (c - d).abs() <= tol,
                "#740 CONTROL (no-hook operator) mismatch at ({row}, {col}): no-hook-op={c}, \
                     per-pair-dense={d} — pre-existing operator path differs from dense, so the \
                     #740 hook comparison below is not the right oracle; investigate the table fill"
            );
        }
    }

    for row in 0..dense.nrows() {
        for col in 0..dense.ncols() {
            let m = materialized[[row, col]];
            let d = dense[[row, col]];
            let c = control_mat[[row, col]];
            let tol = 1e-9_f64.max(1e-9 * d.abs());
            assert!(
                (m - d).abs() <= tol,
                "#740 contracted-hook operator mismatch at ({row}, {col}): \
                     hook-operator={m}, per-pair-dense={d}, no-hook-control={c} \
                     (control==dense ⇒ bug is in the #740 hook injection at this entry)"
            );
        }
    }

    // The ψ-row diagonal must carry BOTH second-order terms that legitimately
    // appear in ddot_H_ij, so the operator-vs-dense match above genuinely
    // rules out a DOUBLE-COUNT or a dropped term (a ρ-only comparison would
    // not):
    //   * base_h2 ψψ  = tr(K · D²_ψ H_L[ψ,ψ])  — the per-pair pair.b_mat /
    //     the hook's `hessian`; and
    //   * the callback `correction` (term2) = tr(K · D²_β H_L[β̇,·]) via the
    //     family compute_d2h on the ext mode response.
    // Both must be individually NONZERO at the ψ diagonal (coord index 1).
    // Recompute the dense ψ diagonal with each term suppressed and require a
    // measurable shift, so the equivalence test sits on a point where the
    // two distinct curvature terms both contribute.
    let psi_diag_full = dense[[1, 1]];
    // term2-only: zero the ψψ second drift (pair.b_mat) → removes base_h2 ψψ.
    let dense_no_base = {
        let mut sol = build_solution(false);
        sol.ext_coord_pair_fn = Some(Arc::new(move |_, _| {
            Ok(HyperCoordPair {
                a: psi_pair_a,
                g: array![0.16, -0.12],
                b_mat: Array2::zeros((2, 2)),
                b_operator: None,
                ld_s: psi_pair_ld_s,
            })
        }));
        compute_outer_hessian(
            &sol,
            &rho,
            &lambdas,
            sol.hessian_op.as_ref(),
            sol.deriv_provider.as_ref(),
            None,
        )
        .unwrap()[[1, 1]]
    };
    // base_h2-only: zero c/d so the family correction (term2) vanishes.
    let dense_no_term2 = {
        let mut sol = build_solution(false);
        sol.deriv_provider = Box::new(SinglePredictorGlmDerivatives {
            c_array: Array1::zeros(3),
            d_array: Some(Array1::zeros(3)),
            hessian_weights: Array1::ones(3),
            x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                x.clone(),
            )),
        });
        compute_outer_hessian(
            &sol,
            &rho,
            &lambdas,
            sol.hessian_op.as_ref(),
            sol.deriv_provider.as_ref(),
            None,
        )
        .unwrap()[[1, 1]]
    };
    assert!(
        (psi_diag_full - dense_no_base).abs() > 1e-6,
        "#740 test is vacuous: base_h2 ψψ contributes ~0 at the ψ diagonal \
             (full={psi_diag_full}, term2-only={dense_no_base}); pick a fixture where it is live"
    );
    assert!(
        (psi_diag_full - dense_no_term2).abs() > 1e-6,
        "#740 test is vacuous: the family correction (term2) contributes ~0 at the ψ \
             diagonal (full={psi_diag_full}, base_h2-only={dense_no_term2}); pick a fixture \
             where it is live"
    );

    // Mixed ρψ-direction HVP arm: a pure-ρ and a pure-ψ matvec can both be
    // green while a ρψ/ψψ block-split error (a double-count, or a ψψ table
    // entry zeroed at build but not re-added by the hook) hides in the
    // cross. Apply the operator to a direction with BOTH a ρ and a ψ
    // component nonzero and require operator·v == dense·v — the matvec mixes
    // the blocks, so this is what exposes such a split error. (This is the
    // matvec path, distinct from the materialize column-probes above, so it
    // also exercises the hook's per-matvec injection directly.)
    let mixed = array![0.6_f64, -1.1_f64]; // [ρ, ψ], both live
    let hvp = gam_problem::HessianOperator::apply(&operator, &mixed)
        .expect("mixed-direction operator HVP");
    let dense_hvp = dense.dot(&mixed);
    for i in 0..hvp.len() {
        let tol = 1e-10_f64.max(1e-10 * dense_hvp[i].abs());
        assert!(
            (hvp[i] - dense_hvp[i]).abs() <= tol,
            "#740 mixed-ρψ HVP mismatch at {i}: hook-operator={}, per-pair-dense={} \
                 — a ρψ/ψψ block-split error (double-count or dropped entry) in the cross",
            hvp[i],
            dense_hvp[i]
        );
    }

    // Regression guard for #1165 / #740: the ψψ score term (`pair_g`, exposed
    // by the contracted hook as `score`) must be a live part of the profiled
    // HVP correction. The contracted path skips the dense ψψ pair table at
    // build time; if the apply path forgets to inject `-score` into the
    // correction RHS / scalar adjoint trace, the HVP collapses to this
    // score-zeroed oracle instead of the true per-pair dense result.
    let dense_without_psi_score_hvp = {
        let mut sol = build_solution(false);
        let pair_b_for_zero_score = psi_pair_b.clone();
        sol.ext_coord_pair_fn = Some(Arc::new(move |_, _| {
            Ok(HyperCoordPair {
                a: psi_pair_a,
                g: Array1::zeros(2),
                b_mat: pair_b_for_zero_score.clone(),
                b_operator: None,
                ld_s: psi_pair_ld_s,
            })
        }));
        let dense_without_psi_score = compute_outer_hessian(
            &sol,
            &rho,
            &lambdas,
            sol.hessian_op.as_ref(),
            sol.deriv_provider.as_ref(),
            None,
        )
        .unwrap();
        dense_without_psi_score.dot(&mixed)
    };
    let max_psi_score_effect = dense_hvp
        .iter()
        .zip(dense_without_psi_score_hvp.iter())
        .map(|(with_score, without_score)| (with_score - without_score).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_psi_score_effect > 1e-6,
        "#1165/#740 test is vacuous: ψψ score correction has no measurable HVP \
             effect for the mixed direction (max effect={max_psi_score_effect:.3e}); \
             pick a fixture where dropping contracted `score` would fail"
    );
}

#[test]
pub(crate) fn subspace_projected_leverage_and_adjoint_shortcut_match_dense() {
    // Locks down both production identities used by the subspace
    // leverage shortcut in `build_outer_hessian_operator`:
    //
    //   (1) `xt_projected_kernel_x_diagonal(X)_i = Xᵢᵀ · K · Xᵢ` per row
    //   (2) `tr(K · C[u]) = uᵀ · Xᵀ(c ⊙ h^{G,proj})`
    //       with `K = U_S H_proj⁻¹ U_Sᵀ` and `C[u] = Xᵀ diag(c ⊙ Xu) X`.
    //
    // (1) is the per-row contract `xt_projected_kernel_x_diagonal`
    // promises (its docstring); (2) is the math identity that the
    // leverage / `adjoint_z_c` shortcut relies on for its `O(n·r)`
    // adjoint-trick replacement of the dense materialised correction.
    let u_s = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]];
    let det = 3.0_f64 * 5.0 - 0.1 * 0.1;
    let h_proj_inverse = array![[5.0 / det, -0.1 / det], [-0.1 / det, 3.0 / det]];
    let subspace = PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((u_s.nrows(), 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: u_s.clone(),
        h_proj_inverse: h_proj_inverse.clone(),
        logdet_correction: 0.0,
    };

    let x_data = array![
        [1.0, 0.2, 0.5, 0.3],
        [1.0, 1.1, -0.2, 0.4],
        [1.0, -0.8, 0.7, -0.1],
        [1.0, 0.5, 0.3, 0.6]
    ];
    let c = array![0.31_f64, -0.27, 0.19, -0.11];

    // Dense reference K = U_S · H_proj⁻¹ · U_Sᵀ.
    let k_dense = u_s.dot(&h_proj_inverse).dot(&u_s.t());
    let n = x_data.nrows();

    // (1) Production helper vs per-row dense reference.
    let x_design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x_data.clone()));
    let h_g_proj = subspace.xt_projected_kernel_x_diagonal(&x_design);
    assert_eq!(h_g_proj.len(), n);
    for i in 0..n {
        let row = x_data.row(i).to_owned();
        let kx = k_dense.dot(&row);
        assert_relative_eq!(h_g_proj[i], row.dot(&kx), epsilon = 1e-12);
    }

    // (2) Adjoint shortcut: tr(K · C[u]) = uᵀ · Xᵀ(c ⊙ h^{G,proj}).
    // Probe u directions including ones lifting into null(U_S).
    let probes = [
        array![0.6_f64, -0.4, 0.0, 0.0],
        array![0.0_f64, 0.0, 0.5, 0.7],
        array![0.3_f64, -0.1, 0.4, -0.2],
        array![1.0_f64, 1.0, 1.0, 1.0],
    ];
    for u in probes.iter() {
        let xu = x_data.dot(u);
        let mut weighted_x = x_data.clone();
        for i in 0..n {
            let w = c[i] * xu[i];
            for j in 0..weighted_x.ncols() {
                weighted_x[[i, j]] *= w;
            }
        }
        let c_u_dense = x_data.t().dot(&weighted_x);

        // LHS: tr(K · C[u]) via the production projected-logdet path.
        let lhs = subspace.trace_projected_logdet(&c_u_dense);

        // RHS: uᵀ · Xᵀ(c ⊙ h^{G,proj}) using the production helper's output.
        let mut weighted = Array1::<f64>::zeros(n);
        for i in 0..n {
            weighted[i] = c[i] * h_g_proj[i];
        }
        let rhs = u.dot(&x_data.t().dot(&weighted));

        assert_relative_eq!(lhs, rhs, epsilon = 1e-12, max_relative = 1e-12);
    }
}

#[test]
pub(crate) fn subspace_base_h2_traces_match_scalar_projected_kernel_path() {
    let h = array![[3.0, 0.1, 0.0], [0.1, 5.0, 0.2], [0.0, 0.2, 7.0]];
    let hop = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let u_s = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
    let det = 3.0_f64 * 5.0 - 0.1 * 0.1;
    let kernel = PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((u_s.nrows(), 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s,
        h_proj_inverse: array![[5.0 / det, -0.1 / det], [-0.1 / det, 3.0 / det]],
        logdet_correction: 0.0,
    };

    let dense_only = array![[0.4, 0.1, 0.0], [0.1, -0.2, 0.3], [0.0, 0.3, 0.6]];
    let op_a = array![[0.2, -0.1, 0.4], [-0.1, 0.7, 0.0], [0.4, 0.0, -0.3]];
    let op_b = array![[0.8, 0.2, -0.2], [0.2, 0.1, 0.5], [-0.2, 0.5, 0.9]];
    let composite_dense = array![[0.05, 0.02, 0.0], [0.02, 0.03, 0.01], [0.0, 0.01, 0.04]];

    let op_a_arc: Arc<dyn HyperOperator> = Arc::new(DenseMatrixHyperOperator {
        matrix: op_a.clone(),
    });
    let op_b_arc: Arc<dyn HyperOperator> = Arc::new(DenseMatrixHyperOperator {
        matrix: op_b.clone(),
    });
    let weighted: Arc<dyn HyperOperator> = Arc::new(WeightedHyperOperator {
        terms: vec![(0.25, op_b_arc.clone()), (-0.5, op_a_arc.clone())],
        dim_hint: 3,
    });

    let pairs = [
        HyperCoordPair {
            a: 0.0,
            g: Array1::zeros(3),
            b_mat: dense_only,
            b_operator: None,
            ld_s: 0.0,
        },
        HyperCoordPair {
            a: 0.0,
            g: Array1::zeros(3),
            b_mat: Array2::zeros((0, 0)),
            b_operator: Some(Arc::new(DenseMatrixHyperOperator { matrix: op_a })),
            ld_s: 0.0,
        },
        HyperCoordPair {
            a: 0.0,
            g: Array1::zeros(3),
            b_mat: Array2::zeros((0, 0)),
            b_operator: Some(Arc::new(CompositeHyperOperator {
                dense: Some(composite_dense),
                operators: vec![weighted, op_b_arc],
                dim_hint: 3,
            })),
            ld_s: 0.0,
        },
    ];
    let pair_refs: Vec<&HyperCoordPair> = pairs.iter().collect();

    let batched = compute_base_h2_traces(&hop, &pair_refs, Some(&kernel));
    let scalar: Vec<f64> = pair_refs
        .iter()
        .map(|pair| {
            compute_base_h2_trace(&hop, &pair.b_mat, pair.b_operator.as_deref(), Some(&kernel))
        })
        .collect();

    assert_eq!(batched.len(), scalar.len());
    for (idx, (got, expected)) in batched.iter().zip(scalar.iter()).enumerate() {
        assert!(
            (*got - *expected).abs() <= 1e-12_f64.max(1e-12 * expected.abs()),
            "projected base_h2 trace mismatch at pair {idx}: got={got}, expected={expected}"
        );
    }
}

#[test]
pub(crate) fn outer_hessian_operator_matvec_matches_dense_subspace_with_null_alpha() {
    // p=4, K=2, r=2 fixture — exercises the full projection K = U_S H_proj⁻¹ U_Sᵀ
    // (the existing r=1 case at projected_operator_hessian_matches_dense_subspace_trace
    // only verifies a trivial 1-D subspace).  Includes a small symmetric off-diagonal
    // so H_proj is non-diagonal.
    let h = array![
        [3.0, 0.1, 0.0, 0.0],
        [0.1, 5.0, 0.05, 0.0],
        [0.0, 0.05, 7.0, 0.15],
        [0.0, 0.0, 0.15, 11.0]
    ];
    let hop = Arc::new(DenseSpectralOperator::from_symmetric(&h).unwrap());

    // U_S spans the first two coordinates.  Null directions are dims 2,3.
    let u_s = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]];

    // H_proj = U_Sᵀ H U_S = top-left 2×2 of H = [[3.0, 0.1], [0.1, 5.0]].
    // Closed-form 2×2 inverse for the test fixture: 1/(3·5 − 0.1²) · [[5, −0.1], [−0.1, 3]].
    let det = 3.0_f64 * 5.0 - 0.1 * 0.1;
    let h_proj_inverse = array![[5.0 / det, -0.1 / det], [-0.1 / det, 3.0 / det]];

    // Penalty roots mix identified (rows 0,1) and null (rows 2,3) directions, so
    // the projection is non-trivial — `compute_outer_hessian` must collapse the
    // null components and the matvec must match.
    let penalty_root_0 = array![[0.7, 0.3, 0.6, 0.0]];
    let penalty_root_1 = array![[0.2, 0.5, 0.0, 0.4]];

    let x = array![
        [1.0, 0.2, 0.5, 0.3],
        [1.0, 1.1, -0.2, 0.4],
        [1.0, -0.8, 0.7, -0.1],
        [1.0, 0.5, 0.3, 0.6]
    ];
    let c_array = array![0.31, -0.27, 0.19, -0.11];
    let d_array = array![0.17, -0.11, 0.23, 0.07];
    let deriv_provider = SinglePredictorGlmDerivatives {
        c_array,
        d_array: Some(d_array),
        hessian_weights: Array1::ones(4),
        x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
    };

    // Pre-compute log|H_proj|_+ = ln(det(H_proj)) for the correction term.
    let logdet_h_proj = det.ln();

    let beta = array![0.4, -0.7, 0.2, 0.1];
    let solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: -2.3,
        penalty_quadratic: 0.6,
        hessian_op: hop.clone(),
        mode_response_op: None,
        beta,
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(penalty_root_0),
            PenaltyCoordinate::from_dense_root(penalty_root_1),
        ],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![0.4, -0.2],
            second: Some(array![[0.13, 0.02], [0.02, 0.09]]),
        },
        deriv_provider: Box::new(deriv_provider),
        firth: None,
        hessian_logdet_correction: logdet_h_proj - hop.logdet(),
        penalty_subspace_trace: Some(Arc::new(PenaltySubspaceTrace {
            dropped_basis: Array2::zeros((u_s.nrows(), 0)),
            dropped_eigenvalues: Array1::zeros(0),
            u_s,
            h_proj_inverse,
            logdet_correction: 0.0,
        })),
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 4,
        nullspace_dim: 2.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };
    let rho: Vec<f64> = vec![0.2_f64, -0.1];
    let lambdas: Vec<f64> = rho.iter().map(|value| value.exp()).collect();

    // (6) Materialised dense extension to r=2: every entry must match.
    let (dense, operator, materialized) =
        dense_and_materialized_outer_hessian(&solution, &rho, &lambdas);
    for row in 0..dense.nrows() {
        for col in 0..dense.ncols() {
            assert_relative_eq!(
                materialized[[row, col]],
                dense[[row, col]],
                epsilon = 1e-12,
                max_relative = 1e-12
            );
        }
    }

    // (3) HVP equivalence across a basis-and-mix set of α probes.
    // (4) The [1, -1] and [0.7, -0.3] probes lift through penalty roots whose
    //     columns 2,3 carry non-zero null components, so they exercise the
    //     projection rather than just the identified subspace.
    let alphas = [
        array![1.0, 0.0],
        array![0.0, 1.0],
        array![1.0, 1.0],
        array![1.0, -1.0],
        array![0.7, -0.3],
    ];
    for alpha in alphas.iter() {
        let hvp = gam_problem::HessianOperator::apply(&operator, alpha).expect("operator HVP");
        let dense_hvp = dense.dot(alpha);
        for i in 0..hvp.len() {
            assert_relative_eq!(hvp[i], dense_hvp[i], epsilon = 1e-12, max_relative = 1e-12);
        }
    }
}

#[test]
pub(crate) fn projected_operator_hessian_matches_dense_subspace_trace() {
    let h = array![[3.0, 0.2], [0.2, 5.0]];
    let hop = Arc::new(DenseSpectralOperator::from_symmetric(&h).unwrap());
    let beta = array![0.4, -0.7];
    let penalty_root = array![[0.0, 1.0]];
    let ext_drift = array![[0.45, -0.15], [-0.15, 0.35]];
    let x = array![[1.0, 0.2], [1.0, 1.1], [1.0, -0.8], [1.0, 0.5]];
    let c_array = array![0.31, -0.27, 0.19, -0.11];
    let d_array = array![0.17, -0.11, 0.23, 0.07];
    let deriv_provider = SinglePredictorGlmDerivatives {
        c_array,
        d_array: Some(d_array),
        hessian_weights: Array1::ones(4),
        x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
    };
    let h_proj = h[[1, 1]];

    let solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: -2.3,
        penalty_quadratic: 0.6,
        hessian_op: hop.clone(),
        mode_response_op: None,
        beta,
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root)],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![0.4],
            second: Some(array![[0.13]]),
        },
        deriv_provider: Box::new(deriv_provider),
        firth: None,
        hessian_logdet_correction: h_proj.ln() - hop.logdet(),
        penalty_subspace_trace: Some(Arc::new(PenaltySubspaceTrace {
            dropped_basis: Array2::zeros((2, 0)),
            dropped_eigenvalues: Array1::zeros(0),
            u_s: array![[0.0], [1.0]],
            h_proj_inverse: array![[1.0 / h_proj]],
            logdet_correction: 0.0,
        })),
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 4,
        nullspace_dim: 1.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ext_coords: vec![HyperCoord {
            a: -0.21,
            g: array![0.33, -0.42],
            drift: HyperCoordDrift::from_operator(Arc::new(DenseMatrixHyperOperator {
                matrix: ext_drift,
            })),
            ld_s: 0.07,
            b_depends_on_beta: false,
            is_penalty_like: false,
            firth_g: None,
            tk_eta_fixed: None,
            tk_x_fixed: None,
        }],
        ext_coord_pair_fn: Some(Arc::new(|_, _| {
            Ok(HyperCoordPair {
                a: 0.09,
                g: array![0.16, -0.12],
                b_mat: array![[0.08, 0.03], [0.03, -0.04]],
                b_operator: None,
                ld_s: -0.05,
            })
        })),
        rho_ext_pair_fn: Some(Arc::new(|_, _| {
            Ok(HyperCoordPair {
                a: -0.14,
                g: array![-0.18, 0.22],
                b_mat: array![[0.05, -0.02], [-0.02, 0.07]],
                b_operator: None,
                ld_s: 0.04,
            })
        })),
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };
    let rho: Vec<f64> = vec![0.2_f64];
    let lambdas: Vec<f64> = rho.iter().map(|value| value.exp()).collect();

    let (dense, _, materialized) = dense_and_materialized_outer_hessian(&solution, &rho, &lambdas);

    for row in 0..dense.nrows() {
        for col in 0..dense.ncols() {
            assert_relative_eq!(
                materialized[[row, col]],
                dense[[row, col]],
                epsilon = 1e-10,
                max_relative = 1e-10
            );
        }
    }
}

#[test]
pub(crate) fn penalty_subspace_batched_reduction_matches_serial_operator_reduction() {
    let kernel = PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((3, 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: array![[1.0, 0.0], [0.2, 0.8], [-0.1, 0.6]],
        h_proj_inverse: array![[0.8, 0.1], [0.1, 0.6]],
        logdet_correction: 0.0,
    };
    let dense = array![[0.4, 0.1, -0.2], [0.1, 0.7, 0.3], [-0.2, 0.3, 0.5]];
    let op_matrix = array![[0.3, -0.2, 0.1], [-0.2, 0.9, 0.4], [0.1, 0.4, 0.8]];
    let composite_dense = array![[0.05, 0.01, 0.0], [0.01, -0.02, 0.03], [0.0, 0.03, 0.04]];
    let drifts = vec![
        DriftDerivResult::Dense(dense.clone()),
        DriftDerivResult::Operator(Arc::new(DenseMatrixHyperOperator {
            matrix: op_matrix.clone(),
        })),
        DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
            dim_hint: 3,
            dense: Some(composite_dense.clone()),
            operators: vec![Arc::new(DenseMatrixHyperOperator {
                matrix: op_matrix.clone(),
            })],
        })),
    ];

    let batched = penalty_subspace_reduce_drifts_batched(&kernel, &drifts);
    let serial = [
        kernel.reduce(&dense),
        kernel.reduce_operator(&DenseMatrixHyperOperator {
            matrix: op_matrix.clone(),
        }),
        kernel.reduce_operator(&CompositeHyperOperator {
            dim_hint: 3,
            dense: Some(composite_dense),
            operators: vec![Arc::new(DenseMatrixHyperOperator { matrix: op_matrix })],
        }),
    ];

    for (batched_mat, serial_mat) in batched.iter().zip(serial.iter()) {
        for row in 0..batched_mat.nrows() {
            for col in 0..batched_mat.ncols() {
                assert_relative_eq!(
                    batched_mat[[row, col]],
                    serial_mat[[row, col]],
                    epsilon = 1e-12,
                    max_relative = 1e-12,
                );
            }
        }
    }
}

#[test]
pub(crate) fn test_dense_spectral_operator_singular() {
    // Rank-1 matrix: H = [1 1; 1 1] has eigenvalues {0, 2}.
    let h = array![[1.0, 1.0], [1.0, 1.0]];
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();

    // Under `Smooth` mode (the default used by `from_symmetric`), every
    // eigenpair stays active and singular directions are regularized
    // through `r_ε(σ)` rather than hard-masked. For H = [[1,1],[1,1]],
    // the expected logdet is therefore
    //   ln(r_ε(0)) + ln(r_ε(2)).
    let epsilon = spectral_epsilon(&[0.0, 2.0]);
    let r0 = spectral_regularize(0.0, epsilon);
    let r2 = spectral_regularize(2.0, epsilon);
    let expected_logdet = r0.ln() + r2.ln();
    assert!((op.logdet() - expected_logdet).abs() < 1e-10);
    // The regularized null direction must still yield a finite trace.
    let trace = op.trace_hinv_product(&Array2::eye(2));
    assert!(trace.is_finite());
}

#[test]
pub(crate) fn test_spectral_regularize_stays_finite_in_extreme_tails() {
    let epsilon = 1e-8;

    let large_negative = spectral_regularize(-1e16, epsilon);
    assert!(
        large_negative.is_finite() && large_negative > 0.0,
        "large negative sigma should regularize to a positive finite value, got {large_negative}"
    );

    let large_positive = spectral_regularize(1e308, epsilon);
    assert!(
        large_positive.is_finite() && large_positive > 0.0,
        "large positive sigma should stay finite, got {large_positive}"
    );
}

#[test]
pub(crate) fn test_smooth_floor_dp() {
    let unit = gam_linalg::roundoff::UNIT_ROUNDOFF;
    // A deviance its own rounding leaves resolved is returned as it is.
    let (value, slope, curvature) = smooth_floor_dp(1.0e-12, 1.0);
    assert!((value - 1.0e-12).abs() <= 1.0e-27, "{value:e}");
    assert_eq!((slope, curvature), (1.0, 0.0));
    // An exact fit keeps a finite logarithm, at the size of that rounding.
    let (value, slope, _) = smooth_floor_dp(0.0, 1.0);
    assert!((value / (unit * std::f64::consts::LN_2) - 1.0).abs() < 1.0e-15, "{value:e}");
    assert_eq!(slope, 0.5);

    // Exact scale-equivariance (issue #1127): with the floor reference scaled
    // by the same factor as the deviance, the floored value, its first
    // derivative w.r.t. dp, and its second derivative all transform as pure
    // powers of `a` — so `log φ̂` keeps tracking `2 log a + const` and the REML
    // λ̂ is unchanged. We sweep `dp` across (and through) the smoothing band so
    // the equivariance is exercised exactly where the absolute floor used to
    // break it. `dp_c → a²·dp_c`, `dp_cgrad → dp_cgrad` (dimensionless), and
    // `dp_cgrad2 → a⁻²·dp_cgrad2`.
    for &a in &[1.0e-9_f64, 1.0e-6, 1.0e-3, 1.0, 1.0e3, 1.0e6] {
        let a2 = a * a;
        let scale0 = 37.0;
        for &dp0 in &[
            0.0,
            unit * scale0,
            3.0 * unit * scale0,
            30.0 * unit * scale0,
            1.0e-3 * scale0,
            scale0,
        ] {
            let (v0, g0, h0) = smooth_floor_dp(dp0, scale0);
            let (va, ga, ha) = smooth_floor_dp(a2 * dp0, a2 * scale0);
            let tol_v = (a2 * v0).abs() * 1e-12 + 1e-300;
            assert!(
                (va - a2 * v0).abs() <= tol_v,
                "value not equivariant at a={a:e}, dp0={dp0:e}: {va:e} vs {:e}",
                a2 * v0
            );
            // First derivative is dimensionless (d dp_c / d dp), so invariant.
            assert!(
                (ga - g0).abs() <= g0.abs() * 1e-12 + 1e-15,
                "grad not equivariant at a={a:e}, dp0={dp0:e}: {ga:e} vs {g0:e}"
            );
            // Second derivative carries dimension a⁻².
            let tol_h = (h0 / a2).abs() * 1e-10 + 1e-300;
            assert!(
                (ha - h0 / a2).abs() <= tol_h,
                "curv not equivariant at a={a:e}, dp0={dp0:e}: {ha:e} vs {:e}",
                h0 / a2
            );
        }
    }
}

#[test]
pub(crate) fn test_gaussian_derivatives_has_no_corrections() {
    let g = GaussianDerivatives;
    assert!(!g.has_corrections());
    assert!(
        g.hessian_derivative_correction(&array![1.0, 2.0])
            .unwrap()
            .is_none()
    );
}

#[test]
pub(crate) fn gaussian_derivatives_advertise_exact_outer_hvp_kernel() {
    let g = GaussianDerivatives;
    assert!(matches!(
        g.outer_hessian_derivative_kernel(),
        Some(OuterHessianDerivativeKernel::Gaussian)
    ));
}

#[test]
pub(crate) fn outer_hessian_route_is_dense_whenever_the_workspace_fits() {
    // Shapes that crossed the removed cliffs: the Matern standard GAM (p = 42,
    // K = 6), the callback row-pair shape (p = 19, K = 23), the generic large-n
    // crossover (p = 33, K = 8), p = 512, K = 32, and #2817's p = 93, K = 13. The
    // operator build pays the dense assembly's work and its products on top, so
    // each stays dense while its workspace fits the materialization cap.
    for (p, k) in [(42usize, 6usize), (19, 23), (33, 8), (512, 8), (33, 32), (93, 13)] {
        assert!(dense_outer_hessian_workspace_fits(p, k), "p={p} k={k}");
        let plan = outer_hessian_route_plan(p, k, true, false);
        assert!(!plan.use_operator, "p={p} k={k}");
        assert_eq!(plan.choice(), "dense");
        assert_eq!(plan.reason, "dense_workspace_fits");
        assert!(!plan.scale_prefers_operator);
        assert!(!outer_hessian_route_plan(p, k, true, true).use_operator, "p={p} k={k} projected");
    }
}

#[test]
pub(crate) fn outer_hessian_route_respects_dense_workspace_budget() {
    // The budget comes from the host's resource policy (#2317: host
    // MemAvailable), so a FIXED p only exceeds it on small machines. Derive a
    // p just past THIS host's budget — the route decision is pure size
    // arithmetic, nothing is allocated — so the memory-budget arm fires on any
    // host.
    let k = 2usize;
    let per_matrix_bytes = 8usize * (2 * k + 3);
    let budget = outer_hessian_dense_workspace_budget_bytes();
    let p_over_budget = ((budget / per_matrix_bytes) as f64).sqrt() as usize + 2;
    let plan = outer_hessian_route_plan(p_over_budget, k, true, false);
    assert!(plan.use_operator);
    assert_eq!(plan.reason, "dense_memory_budget");
    assert!(plan.dense_workspace_bytes > outer_hessian_dense_workspace_budget_bytes());
    let projected = outer_hessian_route_plan(p_over_budget, k, true, true);
    assert!(projected.use_operator);
    assert_eq!(projected.reason, "subspace_projected_operator");
}

#[test]
pub(crate) fn outer_hessian_route_reports_kernel_absent_before_scale_model() {
    let plan = outer_hessian_route_plan(10_000, 64, false, false);
    assert!(!plan.use_operator);
    assert_eq!(plan.reason, "kernel_absent");
    assert!(!plan.scale_prefers_operator);
}

#[test]
pub(crate) fn gaussian_outer_hessian_operator_matches_dense_assembly() {
    let h = array![[2.4, 0.2], [0.2, 1.7]];
    let hop = Arc::new(DenseSpectralOperator::from_symmetric(&h).unwrap());
    let beta = array![0.35, -0.55];
    let penalty_root_0 = array![[1.0, 0.2], [0.0, 0.4]];
    let penalty_root_1 = array![[0.3, -0.1], [0.0, 0.9]];
    let solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: -8.0,
        penalty_quadratic: 0.9,
        hessian_op: hop.clone(),
        mode_response_op: None,
        beta,
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(penalty_root_0),
            PenaltyCoordinate::from_dense_root(penalty_root_1),
        ],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![0.8, 0.6],
            second: Some(array![[0.11, 0.03], [0.03, 0.17]]),
        },
        deriv_provider: Box::new(GaussianDerivatives),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 320_000,
        nullspace_dim: 1.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::ProfiledGaussian,
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };
    let rho: Vec<f64> = vec![0.2_f64, -0.4_f64];
    let lambdas: Vec<f64> = rho.iter().map(|value| value.exp()).collect();

    let (dense, _, materialized) = dense_and_materialized_outer_hessian(&solution, &rho, &lambdas);

    for row in 0..dense.nrows() {
        for col in 0..dense.ncols() {
            let expected = dense[[row, col]];
            let actual = materialized[[row, col]];
            let tolerance = 1e-10_f64.max(1e-10 * expected.abs());
            assert!(
                (actual - expected).abs() <= tolerance,
                "Gaussian outer Hessian operator mismatch at ({row}, {col}): materialized={actual}, dense={expected}"
            );
        }
    }
}

/// Scalar EFS counterexample: at z=2, λ=1/3 in a one-coefficient
/// Gaussian/Laplace surrogate, the REML/LAML gradient is exactly zero
/// (β̂² λ + λ/(1+λ) − 1 = 0.75 + 0.25 − 1 = 0). The Wood–Fasiolo
/// multiplicative EFS update must therefore return Δρ ≈ 0.
///
/// The previous Frobenius/Gram-norm formula returned `(2a − tr(H⁻¹B)) /
/// tr(H⁻¹BH⁻¹B) = 0.5 / 0.0625 = 8`, which then clamped to `+5` — a
/// huge spurious step at the exact optimum.
#[test]
pub(crate) fn efs_step_is_zero_at_scalar_optimum() {
    // β̂ = z / (1 + λ) = 2 / (4/3) = 1.5, H = 1 + λ = 4/3.
    let lambda = 1.0 / 3.0;
    let beta_hat = 1.5_f64;
    let h = Array2::from_shape_vec((1, 1), vec![1.0 + lambda]).unwrap();
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();

    // S = R^T R with R = [[1]] gives S = [[1]]. Pseudoinverse log-det
    // derivative tr(S⁺ · λS) = 1 (full-rank, scale cancels).
    let penalty_root = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();

    let solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: Arc::new(op),
        mode_response_op: None,
        beta: array![beta_hat],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root)],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![1.0],
            second: None,
        },
        deriv_provider: Box::new(GaussianDerivatives),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 10,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        // Use Fixed dispersion so the gradient is exactly the
        // Laplace/REML form `½(λβ̂²S β̂ + tr(H⁻¹λS) − tr(S⁺λS))`
        // without the smooth-floor / profiling factors the test
        // would otherwise have to track.
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };
    let rho = [lambda.ln()];

    // At the optimum the full outer gradient is identically 0; the
    // universal form `Δρ = log(1 − 2·g_full/q_eff)` collapses to
    // `log(1) = 0`.
    let gradient_at_optimum = [0.0_f64];
    let steps = compute_efs_update(&solution, &rho, &gradient_at_optimum).expect("valid EFS rho");
    assert_eq!(steps.len(), 1);
    assert!(
        steps[0].abs() < 1e-12,
        "EFS step at scalar optimum should be exactly 0, got {} (old buggy formula returned ~+5)",
        steps[0]
    );

    // Off-optimum: simulate `g_full = +0.1` with the same q_eff. The
    // multiplicative target `1 − 2·0.1/0.75 = 0.733` ⇒ Δρ = log(0.733).
    let q_eff = lambda * beta_hat * beta_hat; // 0.75
    let g_off = 0.1_f64;
    let steps_off = compute_efs_update(&solution, &rho, &[g_off]).expect("valid EFS rho");
    let expected = (1.0_f64 - 2.0 * g_off / q_eff).ln();
    assert!(
        (steps_off[0] - expected).abs() < 1e-12,
        "off-optimum EFS step {} != expected {}",
        steps_off[0],
        expected
    );
}

/// The pure-EFS stepper (`compute_efs_update`) and the hybrid stepper
/// (`compute_hybrid_efs_update`) must produce BIT-FOR-BIT identical ρ/τ steps
/// whenever there are no ψ (design-moving) coordinates — both now route the
/// penalty-like block through the single shared `efs_penalty_like_steps`
/// helper, so the two can never silently diverge again. This pins that
/// unification: re-inlining either loop with a subtly different `q_eff` or a
/// non-deterministic write-back would break the exact-bits assertion.
#[test]
pub(crate) fn efs_update_and_hybrid_agree_bit_for_bit_without_psi() {
    // Two-ρ Gaussian solution, no ext coords (no ψ): the hybrid path's ψ block
    // is empty, so its output is exactly the penalty-like block.
    let rho = [0.3_f64, -0.7_f64];
    let solution = build_gaussian_test_solution(&rho);
    assert!(
        solution.ext_coords.is_empty(),
        "fixture must have no ext coords so hybrid == pure EFS"
    );

    // An off-optimum gradient so the steps are non-trivial and the comparison
    // exercises the actual `log(1 − 2g/q_eff)` arithmetic, not just `log 1 = 0`.
    for gradient in [[0.11_f64, -0.04_f64], [0.0, 0.0], [-0.25, 0.18]] {
        let pure = compute_efs_update(&solution, &rho, &gradient).expect("pure EFS");
        let hybrid = compute_hybrid_efs_update(&solution, &rho, &gradient).expect("hybrid EFS");
        assert_eq!(pure.len(), hybrid.steps.len());
        assert!(
            hybrid.psi_indices.is_empty() && hybrid.psi_gradient.is_empty(),
            "no ψ coords ⇒ empty ψ metadata"
        );
        for (i, (&p, &h)) in pure.iter().zip(hybrid.steps.iter()).enumerate() {
            assert_eq!(
                p.to_bits(),
                h.to_bits(),
                "coord {i}: pure EFS step {p} != hybrid step {h} (gradient {gradient:?})"
            );
        }
    }
}

/// `efs_log_step_from_grad` recovers the canonical
/// `log((d − t)/q_eff)` Wood–Fasiolo step when the gradient is the
/// pure REML/LAML stationarity gradient `g_base = (q_eff + t − d)/2`,
/// and shifts by exactly the right amount when out-of-band terms
/// `g_extra` enter the gradient.
#[test]
pub(crate) fn efs_log_step_from_grad_recovers_canonical_form() {
    // Canonical agreement on stable cases: g_base = (q_eff − target)/2
    // ⇒ universal = log((d − t)/q_eff).
    let cases = [
        (1.0_f64, 0.5),
        (2.0, 1.5),
        (0.75, 0.75),
        (4.0, 0.1),
        (1.0, 0.999),
    ];
    for (q_eff, target) in cases {
        let g_base = (q_eff - target) / 2.0;
        let universal = efs_log_step_from_grad(q_eff, g_base).unwrap();
        let canonical = (target / q_eff).ln();
        assert!(
            (universal - canonical).abs() < 1e-12,
            "universal {universal} ≠ canonical {canonical} at q={q_eff}, t={target}"
        );
    }

    // Augmented stationarity: g_full = g_base + g_extra = 0 ⇒
    // q_eff = (d − t) − 2·g_extra. The universal form must return ≈ 0
    // *with the same q_eff value the iteration actually has*.
    let target = 0.6_f64;
    let g_extra = -0.7_f64;
    let augmented_q = target - 2.0 * g_extra;
    let g_full_at_aug_opt = (augmented_q - target) / 2.0 + g_extra;
    assert!(g_full_at_aug_opt.abs() < 1e-12);
    let s_at_opt = efs_log_step_from_grad(augmented_q, g_full_at_aug_opt).unwrap();
    assert!(
        s_at_opt.abs() < 1e-12,
        "Δρ at augmented optimum != 0: {s_at_opt}"
    );

    // Stable: log ratio.
    let s = efs_log_step_from_grad(2.0, 0.75).expect("stable regime");
    assert!((s - (0.25_f64).ln()).abs() < 1e-12);

    // Optimum: g_full = 0 ⇒ Δρ = 0.
    let s = efs_log_step_from_grad(0.75, 0.0).expect("zero gradient");
    assert!(s.abs() < 1e-12);

    // A far root is taken whole (#2902): d − t = 1000·q_eff puts the
    // root at log(1000) ≈ 6.91, which the removed ±5 box truncated.
    let s = efs_log_step_from_grad(1.0, -499.5).expect("far stable root");
    assert!((s - 1000.0_f64.ln()).abs() < 1e-12, "far root truncated: {s}");
    let s = efs_log_step_from_grad(1.0, 0.5 - 1e-9).expect("near-singular root");
    assert!((s - (2e-9_f64).ln()).abs() < 1e-6, "near-singular root: {s}");

    // Over-correction (2·g_full ≥ q_eff): the multiplicative model has no
    // root, so the step is its Newton step −2·g_full/q_eff.
    for &(q_eff, g) in &[(1.0_f64, 0.6), (2.0, 1.5), (0.5, 1e6), (1.0, 0.5)] {
        let s = efs_log_step_from_grad(q_eff, g).expect("over-correction");
        let newton = -2.0 * g / q_eff;
        assert!(
            (s - newton).abs() <= 1e-12 * newton.abs(),
            "over-correction step {s} ≠ Newton {newton} at q={q_eff}, g={g}"
        );
    }

    // Pathological: q_eff ≤ 0, non-finite inputs.
    assert!(efs_log_step_from_grad(0.0, 0.0).is_none());
    assert!(efs_log_step_from_grad(-1.0, 0.0).is_none());
    assert!(efs_log_step_from_grad(f64::NAN, 0.0).is_none());
    assert!(efs_log_step_from_grad(1.0, f64::NAN).is_none());
    assert!(efs_log_step_from_grad(1.0, f64::INFINITY).is_none());
}

#[test]
pub(crate) fn test_reml_laml_evaluate_gaussian_basic() {
    // Simple 2-param Gaussian model.
    let h = Array2::from_diag(&array![10.0, 8.0]);
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();

    let solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: -5.0, // −0.5 × deviance = −0.5 × 10
        penalty_quadratic: 2.0,
        hessian_op: Arc::new(op),
        mode_response_op: None,
        beta: array![1.0, 0.5],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(
            Array2::eye(2), // S₁ = I (penalty root for param 1)
        )],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![1.0],
            second: None,
        },
        deriv_provider: Box::new(GaussianDerivatives),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 100,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::ProfiledGaussian,
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };

    let rho = [0.0]; // λ = 1

    // Should produce finite cost
    let result = reml_laml_evaluate(&solution, &rho, EvalMode::ValueOnly, None).unwrap();
    assert!(result.cost.is_finite());
    assert!(result.gradient.is_none());

    // With gradient
    let result = reml_laml_evaluate(&solution, &rho, EvalMode::ValueAndGradient, None).unwrap();
    assert!(result.cost.is_finite());
    assert!(result.gradient.is_some());
    let grad = result.gradient.unwrap();
    assert_eq!(grad.len(), 1);
    assert!(grad[0].is_finite());
}

#[test]
pub(crate) fn fixed_dispersion_firth_cost_subtracts_jeffreys_term() {
    let x = array![[1.0, 0.0], [1.0, 1.0], [1.0, -1.0]];
    let eta = array![0.0, 0.4, -0.2];
    let firth_op = std::sync::Arc::new(
        super::super::RemlState::build_firth_dense_operator_for_link(
            &gam_problem::InverseLink::Standard(gam_problem::StandardLink::Logit),
            &x,
            &eta,
            ndarray::Array1::ones(x.nrows()).view(),
        )
        .expect("firth operator"),
    );
    let firth_value = firth_op.jeffreys_logdet();

    let solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: Arc::new(DenseSpectralOperator::from_symmetric(&Array2::eye(2)).unwrap()),
        mode_response_op: None,
        beta: Array1::zeros(2),
        penalty_coords: Vec::new(),
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: Array1::zeros(0),
            second: None,
        },
        deriv_provider: Box::new(GaussianDerivatives),
        firth: Some(ExactJeffreysTerm::new(firth_op)),
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: x.nrows(),
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: false,
        },
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };

    let result = reml_laml_evaluate(&solution, &[], EvalMode::ValueOnly, None).unwrap();
    assert_relative_eq!(result.cost, -firth_value, epsilon = 1e-12);
}

pub(crate) struct FixedHessianOperator {
    pub(crate) matrix: Array2<f64>,
}

impl gam_problem::HessianOperator for FixedHessianOperator {
    fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    fn apply_into(
        &self,
        v: &Array1<f64>,
        out: &mut Array1<f64>,
    ) -> Result<(), opt::ObjectiveEvalError> {
        if v.len() != self.dim() {
            return Err(opt::ObjectiveEvalError::fatal(format!(
                "fixed test outer Hessian dimension mismatch: got {}, expected {}",
                v.len(),
                self.dim()
            )));
        }
        out.assign(&self.matrix.dot(v));
        Ok(())
    }

    fn materialization(&self) -> opt::HessianMaterialization {
        opt::HessianMaterialization::Explicit
    }

    fn materialize_dense(&self) -> Result<Array2<f64>, opt::ObjectiveEvalError> {
        Ok(self.matrix.clone())
    }
}

pub(crate) struct FamilyOperatorDerivatives {
    pub(crate) op: Arc<dyn gam_problem::HessianOperator>,
}

impl HessianDerivativeProvider for FamilyOperatorDerivatives {
    fn hessian_derivative_correction(
        &self,
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert!(arr.iter().all(|v| !v.is_nan()));
        panic!("family operator dispatch should not request pairwise first derivatives")
    }

    fn hessian_second_derivative_correction(
        &self,
        arr: &Array1<f64>,
        arr2: &Array1<f64>,
        arr3: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert!(arr.iter().all(|v| !v.is_nan()));
        assert!(arr2.iter().all(|v| !v.is_nan()));
        assert!(arr3.iter().all(|v| !v.is_nan()));
        panic!("family operator dispatch should not request pairwise second derivatives")
    }

    fn has_corrections(&self) -> bool {
        false
    }

    fn family_outer_hessian_operator(&self) -> Option<Arc<dyn gam_problem::HessianOperator>> {
        Some(Arc::clone(&self.op))
    }
}

#[test]
pub(crate) fn family_outer_hessian_operator_short_circuits_dense_pairwise_assembly() {
    let supplied = array![[2.5]];
    let provider_op: Arc<dyn gam_problem::HessianOperator> = Arc::new(FixedHessianOperator {
        matrix: supplied.clone(),
    });
    let solution = InnerSolution {
        cone_normalizer: None,
        log_likelihood: 0.0,
        penalty_quadratic: 0.4,
        hessian_op: Arc::new(DenseSpectralOperator::from_symmetric(&array![[3.0]]).unwrap()),
        mode_response_op: None,
        beta: array![0.2],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(array![[1.0]])],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![1.0],
            second: Some(array![[0.0]]),
        },
        deriv_provider: Box::new(FamilyOperatorDerivatives { op: provider_op }),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 1,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    };

    let result =
        reml_laml_evaluate(&solution, &[0.0], EvalMode::ValueGradientHessian, None).unwrap();
    let gam_problem::HessianValue::Operator(op) = result.hessian else {
        panic!("expected family-supplied operator Hessian");
    };
    assert_eq!(op.dim(), 1);
    let hv = op.apply(&array![4.0]).unwrap();
    assert_relative_eq!(hv[0], 10.0, epsilon = 1e-12);
    let dense = op.materialize_dense().unwrap();
    assert_relative_eq!(dense[[0, 0]], supplied[[0, 0]], epsilon = 1e-12);
}

pub(crate) struct FixedCorrectionDerivatives {
    pub(crate) correction: Array2<f64>,
}

impl HessianDerivativeProvider for FixedCorrectionDerivatives {
    fn hessian_derivative_correction(
        &self,
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert!(arr.iter().all(|v| !v.is_nan()));
        Ok(Some(self.correction.clone()))
    }

    fn has_corrections(&self) -> bool {
        true
    }
}

pub(crate) fn build_projected_rho_gradient_solution(rho: f64) -> InnerSolution<'static> {
    let lambda = rho.exp();
    let h = array![[3.0 + 4.0 * rho, 0.0], [0.0, 5.0 + lambda],];
    let full_logdet = h[[0, 0]].ln() + h[[1, 1]].ln();
    let projected_logdet = h[[1, 1]].ln();

    InnerSolution {
        cone_normalizer: None,
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: Arc::new(
            DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::HardPseudo)
                .unwrap(),
        ),
        mode_response_op: None,
        beta: Array1::zeros(2),
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(array![[0.0, 1.0]])],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![0.0],
            second: None,
        },
        deriv_provider: Box::new(FixedCorrectionDerivatives {
            correction: array![[4.0, 0.0], [0.0, 0.0]],
        }),
        firth: None,
        hessian_logdet_correction: projected_logdet - full_logdet,
        penalty_subspace_trace: Some(Arc::new(PenaltySubspaceTrace {
            dropped_basis: Array2::zeros((2, 0)),
            dropped_eigenvalues: Array1::zeros(0),
            u_s: array![[0.0], [1.0]],
            h_proj_inverse: array![[1.0 / h[[1, 1]]]],
            logdet_correction: 0.0,
        })),
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 10,
        nullspace_dim: 1.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: false,
        },
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    }
}

#[test]
pub(crate) fn test_rho_gradient_uses_projected_logdet_kernel_when_available() {
    let rho = 0.0;
    let result = reml_laml_evaluate(
        &build_projected_rho_gradient_solution(rho),
        &[rho],
        EvalMode::ValueAndGradient,
        None,
    )
    .unwrap();
    let analytic = result.gradient.expect("gradient")[0];

    let eps = 1e-6;
    let rho_plus = rho + eps;
    let cost_plus = reml_laml_evaluate(
        &build_projected_rho_gradient_solution(rho_plus),
        &[rho_plus],
        EvalMode::ValueOnly,
        None,
    )
    .unwrap()
    .cost;

    let rho_minus = rho - eps;
    let cost_minus = reml_laml_evaluate(
        &build_projected_rho_gradient_solution(rho_minus),
        &[rho_minus],
        EvalMode::ValueOnly,
        None,
    )
    .unwrap()
    .cost;

    let fd = (cost_plus - cost_minus) / (2.0 * eps);
    assert_relative_eq!(analytic, fd, epsilon = 1e-8, max_relative = 1e-8);

    let full_space_trace = 4.0 / 3.0 + 1.0 / 6.0;
    assert!(
        (analytic - 0.5 * full_space_trace).abs() > 0.5,
        "projected rho trace should exclude the null-space leakage term"
    );
}

#[test]
pub(crate) fn test_rho_corrections_serial_large_work_case_stays_finite() {
    let rho = 0.0;
    let mut solution = build_projected_rho_gradient_solution(rho);
    solution.n_observations = 40_000_000;

    let result = reml_laml_evaluate(&solution, &[rho], EvalMode::ValueAndGradient, None)
        .expect("serial rho correction evaluation");
    assert!(result.cost.is_finite());
    let gradient = result.gradient.expect("gradient");
    assert_eq!(gradient.len(), 1);
    assert!(gradient[0].is_finite());
}

/// Helper: exact pseudo-logdet of S(λ) = Σ λₖ Sₖ together with its first
/// and second ρ-derivatives via central finite differences. Shared by the
/// Gaussian `InnerSolution` builders, which all carry the same two penalty
/// matrices `s1`, `s2` and dimension `p`.
pub(crate) fn gaussian_penalty_logdet_fd(
    p: usize,
    s1: &Array2<f64>,
    s2: &Array2<f64>,
    rho: &[f64],
) -> PenaltyLogdetDerivs {
    let mut s_total = Array2::zeros((p, p));
    s_total.scaled_add(rho[0].exp(), s1);
    s_total.scaled_add(rho[1].exp(), s2);
    let (s_eigs, _) = s_total.eigh(faer::Side::Lower).unwrap();
    let threshold = positive_eigenvalue_threshold(s_eigs.as_slice().unwrap());
    let log_det_s = exact_pseudo_logdet(s_eigs.as_slice().unwrap(), threshold);

    let log_det_s_at = |rho_eval: &[f64]| -> f64 {
        let lambdas_eval: Vec<f64> = rho_eval.iter().map(|&r| r.exp()).collect();
        let mut s_eval = Array2::zeros((p, p));
        s_eval.scaled_add(lambdas_eval[0], s1);
        s_eval.scaled_add(lambdas_eval[1], s2);
        let (s_eigs_eval, _) = s_eval.eigh(faer::Side::Lower).unwrap();
        let threshold_eval = positive_eigenvalue_threshold(s_eigs_eval.as_slice().unwrap());
        exact_pseudo_logdet(s_eigs_eval.as_slice().unwrap(), threshold_eval)
    };

    let mut det1 = Array1::zeros(rho.len());
    let eps = 1e-7;
    for k in 0..rho.len() {
        let mut rho_plus = rho.to_vec();
        rho_plus[k] += eps;
        let log_det_s_plus = log_det_s_at(&rho_plus);

        let mut rho_minus = rho.to_vec();
        rho_minus[k] -= eps;
        let log_det_s_minus = log_det_s_at(&rho_minus);

        det1[k] = (log_det_s_plus - log_det_s_minus) / (2.0 * eps);
    }
    let mut det2 = Array2::zeros((rho.len(), rho.len()));
    let eps2 = 1e-5;
    for i in 0..rho.len() {
        for j in i..rho.len() {
            let value = if i == j {
                let mut rho_plus = rho.to_vec();
                rho_plus[i] += eps2;
                let mut rho_minus = rho.to_vec();
                rho_minus[i] -= eps2;
                (log_det_s_at(&rho_plus) - 2.0 * log_det_s + log_det_s_at(&rho_minus))
                    / (eps2 * eps2)
            } else {
                let mut pp = rho.to_vec();
                pp[i] += eps2;
                pp[j] += eps2;
                let mut pm = rho.to_vec();
                pm[i] += eps2;
                pm[j] -= eps2;
                let mut mp = rho.to_vec();
                mp[i] -= eps2;
                mp[j] += eps2;
                let mut mm = rho.to_vec();
                mm[i] -= eps2;
                mm[j] -= eps2;
                (log_det_s_at(&pp) - log_det_s_at(&pm) - log_det_s_at(&mp) + log_det_s_at(&mm))
                    / (4.0 * eps2 * eps2)
            };
            det2[[i, j]] = value;
            if i != j {
                det2[[j, i]] = value;
            }
        }
    }

    PenaltyLogdetDerivs {
        value: log_det_s,
        first: det1,
        second: Some(det2),
    }
}

/// Helper: build an InnerSolution for a Gaussian model at a given rho.
/// The Hessian H = X'X + Σ λₖ Sₖ depends on rho through the penalty,
/// so we must rebuild InnerSolution for each rho evaluation.
pub(crate) fn build_gaussian_test_solution(rho: &[f64]) -> InnerSolution<'_> {
    let p = 3; // 3 coefficients
    let n = 50; // 50 observations

    // Fixed X'X (data-dependent, rho-independent)
    let xtx = array![[10.0, 2.0, 1.0], [2.0, 8.0, 0.5], [1.0, 0.5, 6.0],];

    // Two penalty matrices (one per smoothing parameter)
    let s1 = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 0.0],];
    let s2 = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0],];

    let lambdas: Vec<f64> = rho.iter().map(|&r| r.exp()).collect();

    // Build H = X'X + λ₁S₁ + λ₂S₂
    let mut h = xtx.clone();
    h.scaled_add(lambdas[0], &s1);
    h.scaled_add(lambdas[1], &s2);

    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();

    // Solve for β̂ = H⁻¹ X'y (simulate with a fixed X'y)
    let xty = array![5.0, 3.0, 2.0];
    let beta = op.solve(&xty);

    // Penalty roots via eigendecomposition: Sₖ = Rₖᵀ Rₖ (exact).
    let r1 = penalty_matrix_root(&s1).unwrap();
    let r2 = penalty_matrix_root(&s2).unwrap();

    // Penalty quadratic: Σ λₖ β'Sₖβ
    let penalty_quad =
        lambdas[0] * beta.dot(&s1.dot(&beta)) + lambdas[1] * beta.dot(&s2.dot(&beta));

    // Deviance at β̂: ||y − Xβ̂||² = y'y − 2β̂'X'y + β̂'X'Xβ̂.
    // y'y is a ρ-independent constant (the actual value doesn't matter).
    // Computing deviance at the mode is essential: the analytic gradient
    // relies on the envelope theorem (∂D_p/∂β = 0 at the mode), which
    // is violated if deviance is held constant as β̂ varies with ρ.
    let yty = 20.0;
    let deviance = yty - 2.0 * beta.dot(&xty) + beta.dot(&xtx.dot(&beta));
    let log_likelihood = -0.5 * deviance;

    // Penalty logdet (value + FD ρ-derivatives) on positive eigenspace.
    let penalty_logdet = gaussian_penalty_logdet_fd(p, &s1, &s2, rho);

    InnerSolution {
        cone_normalizer: None,
        log_likelihood,
        penalty_quadratic: penalty_quad,
        hessian_op: Arc::new(op),
        mode_response_op: None,
        beta,
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(r1),
            PenaltyCoordinate::from_dense_root(r2),
        ],
        penalty_logdet,
        deriv_provider: Box::new(GaussianDerivatives),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: n,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::ProfiledGaussian,
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    }
}

pub(crate) fn build_large_dense_spectral_gaussian_solution(rho: f64) -> InnerSolution<'static> {
    let p = 520usize;
    let n = 2 * p;
    let lambda = rho.exp();

    let xtx_diag = Array1::from_shape_fn(p, |i| 5.0 + 0.01 * (i as f64));
    let xtx = Array2::from_diag(&xtx_diag);
    let penalty = Array2::<f64>::eye(p);

    let mut h = xtx.clone();
    h.scaled_add(lambda, &penalty);

    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let xty = Array1::from_shape_fn(p, |i| 1.0 + 0.002 * (i as f64));
    let beta = op.solve(&xty);

    let penalty_quad = lambda * beta.dot(&beta);
    let yty = 10.0 * (p as f64);
    let deviance = yty - 2.0 * beta.dot(&xty) + beta.dot(&xtx.dot(&beta));
    let log_likelihood = -0.5 * deviance;

    InnerSolution {
        cone_normalizer: None,
        log_likelihood,
        penalty_quadratic: penalty_quad,
        hessian_op: Arc::new(op),
        mode_response_op: None,
        beta,
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(Array2::<f64>::eye(p))],
        penalty_logdet: PenaltyLogdetDerivs {
            value: (p as f64) * rho,
            first: array![p as f64],
            second: None,
        },
        deriv_provider: Box::new(GaussianDerivatives),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: n,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::ProfiledGaussian,
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    }
}

/// The structural test: finite-difference gradient matches analytic gradient.
///
/// Because the unified evaluator computes cost and gradient from the same
/// intermediates in the same function, drift is impossible. This test
/// verifies that the mathematical formulas are correct (which FD catches),
/// and serves as a regression gate.
#[test]
pub(crate) fn test_gaussian_reml_fd_vs_analytic_gradient() {
    let rho = vec![1.0, -0.5];
    let solution = build_gaussian_test_solution(&rho);

    let result = reml_laml_evaluate(&solution, &rho, EvalMode::ValueAndGradient, None).unwrap();
    let analytic_grad = result.gradient.unwrap();

    // Finite-difference gradient
    let eps = 1e-5;
    let mut fd_grad = Array1::zeros(rho.len());
    for k in 0..rho.len() {
        let mut rho_plus = rho.clone();
        rho_plus[k] += eps;
        let sol_plus = build_gaussian_test_solution(&rho_plus);
        let cost_plus = reml_laml_evaluate(&sol_plus, &rho_plus, EvalMode::ValueOnly, None)
            .unwrap()
            .cost;

        let mut rho_minus = rho.clone();
        rho_minus[k] -= eps;
        let sol_minus = build_gaussian_test_solution(&rho_minus);
        let cost_minus = reml_laml_evaluate(&sol_minus, &rho_minus, EvalMode::ValueOnly, None)
            .unwrap()
            .cost;

        fd_grad[k] = (cost_plus - cost_minus) / (2.0 * eps);
    }

    // Check agreement
    for k in 0..rho.len() {
        let abs_err = (analytic_grad[k] - fd_grad[k]).abs();
        let rel_err = abs_err / (1.0 + analytic_grad[k].abs());
        assert!(
            rel_err < 1e-4,
            "Gradient mismatch at k={}: analytic={:.8e}, fd={:.8e}, rel_err={:.3e}",
            k,
            analytic_grad[k],
            fd_grad[k],
            rel_err,
        );
    }
}

/// The saturated-ρ half of `test_gaussian_reml_fd_vs_analytic_gradient`: the
/// same analytic-vs-FD comparison swept up a ρ ladder to λ = 2.6e10 instead of
/// pinned at `‖ρ‖ ≤ 1`.
///
/// #2454 reports an analytic−FD gap on a production Matérn fixture that is
/// additive and **exactly proportional to λ** (`gap/λ` constant to three digits
/// over four e-folds, sign-indefinite per coordinate). Such a term is ~1e-8 at
/// `‖ρ‖ ≤ 1` and therefore invisible to every historical FD gate, all of which
/// probe near the origin — it only becomes visible once λ multiplies it up.
///
/// This fixture is a 3-coefficient Gaussian whose inner solve is EXACT
/// (`β̂ = H⁻¹X'y`, rebuilt at every ρ), so the envelope identity holds to
/// machine precision and central FD of the cost IS the true total derivative.
/// It isolates the unified ρ-gradient assembly from everything the spatial
/// drivers add. The measured gap stays at the FD floor (max 5.9e-10 absolute,
/// no λ scaling) across the whole ladder, so the generic assembly is clean and
/// #2454's λ-linear term needs something this fixture lacks.
///
/// The bound is ABSOLUTE, not relative, precisely because a λ-linear defect is
/// what is being excluded: the true gradient decays like 1/λ up the ladder, so
/// a relative bound would loosen exactly where the defect is loudest. It is the
/// difference's own measured error: central differences at `h` and `h/2`, their
/// Richardson combination, and a bar of the two estimates' disagreement plus the
/// cost's own value band at the four stencil points, amplified by the `1/h` the
/// difference divides it by. That band is `γ_{n+p²}` times the channels the cost is
/// summed from (fixed-β, `log|H|`, `log|S|₊`, KKT), the terms the certificate
/// charges; a single rounding of the cost, `ε·|V|`, understated it by an order of
/// magnitude and left 1e-9 gaps at every ρ outside a bar they sat inside. A fixed `1e-8` sat below the
/// truncation `h²f‴/6` of a single `h = 1e-4` difference where a coordinate's
/// penalty saturates and the cost bends (ρ = 12 and 15, a 1.19e-8 miss), while a
/// `c·λ` term with #2454's `c = 5e-8` is `2e-5` from ρ = 6 onward, orders above
/// this bar.
#[test]
pub(crate) fn gaussian_reml_outer_gradient_matches_fd_up_the_saturated_rho_ladder() {
    let mut violations: Vec<String> = Vec::new();
    for &r in &[0.0_f64, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0] {
        let rho = vec![r, r];
        let solution = build_gaussian_test_solution(&rho);
        let result = reml_laml_evaluate(&solution, &rho, EvalMode::ValueAndGradient, None).unwrap();
        let analytic = result.gradient.unwrap();
        let h = 1e-4;
        for k in 0..rho.len() {
            let growth = gam_linalg::roundoff::accumulation_growth(50 + 3 * 3);
            let cost_and_band = |step: f64| {
                let mut moved = rho.clone();
                moved[k] += step;
                let evaluated = reml_laml_evaluate(
                    &build_gaussian_test_solution(&moved),
                    &moved,
                    EvalMode::ValueOnly,
                    None,
                )
                .unwrap();
                let c = evaluated.criterion_components;
                let band = growth
                    * (c.fixed_beta.abs() + c.logdet_h.abs() + c.logdet_s.abs() + c.kkt.abs());
                (evaluated.cost, band)
            };
            let ((cp, bp), (cm, bm)) = (cost_and_band(h), cost_and_band(-h));
            let ((hp, bhp), (hm, bhm)) = (cost_and_band(0.5 * h), cost_and_band(-0.5 * h));
            let coarse = (cp - cm) / (2.0 * h);
            let fine = (hp - hm) / h;
            let fd = (4.0 * fine - coarse) / 3.0;
            let bar = (fine - coarse).abs() + 2.0 * (bp + bm + bhp + bhm) / h;
            let gap = analytic[k] - fd;
            if gap.abs() > bar {
                violations.push(format!(
                    "rho={r:.1} k={k}: analytic={:+.8e} fd={:+.8e} gap={gap:+.4e} bar={bar:.3e} \
                     gap/lambda={:+.4e}",
                    analytic[k],
                    fd,
                    gap / r.exp(),
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "outer ρ-gradient departs from FD by more than the difference's own error on the \
         saturated ladder — a gap that grows with λ is the #2454 signature:\n  {}",
        violations.join("\n  "),
    );
}

#[test]
pub(crate) fn dense_spectral_operator_cross_traces_agree_with_dense_products() {
    // A synthetic 200-dim SPD H and HVP-only operators (`is_implicit() = true`).
    // `DenseSpectralOperator` overrides every operator cross trace with its
    // projected route, so each one must agree with the dense cross-trace product
    // of the same matrices.
    let p = 200usize;
    let mut h = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        h[[i, i]] = 5.0 + (i as f64) * 0.01;
        if i + 1 < p {
            h[[i, i + 1]] = 0.2;
            h[[i + 1, i]] = 0.2;
        }
    }
    let mut a = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        a[[i, i]] = 1.0 + 0.005 * (i as f64);
        if i + 2 < p {
            a[[i, i + 2]] = 0.1;
            a[[i + 2, i]] = 0.1;
        }
    }
    let hop = DenseSpectralOperator::from_symmetric(&h).unwrap();

    // Wrapper that reports itself implicit, as an HVP-only drift does.
    struct ImplicitDense(Array2<f64>);
    impl HyperOperator for ImplicitDense {
        fn dim(&self) -> usize {
            self.0.nrows()
        }
        fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
            let mut out = Array1::<f64>::zeros(self.0.nrows());
            dense::matvec_into(&self.0, v.view(), out.view_mut());
            out
        }
        fn mul_vec_into(&self, v: ArrayView1<'_, f64>, out: ArrayViewMut1<'_, f64>) {
            dense::matvec_into(&self.0, v, out);
        }
        fn to_dense(&self) -> Array2<f64> {
            self.0.clone()
        }
        fn is_implicit(&self) -> bool {
            true
        }
    }

    let a_op = ImplicitDense(a.clone());
    let exact = hop.trace_hinv_product_cross(&a, &a);
    // The same operator on both sides.
    let est_same = hop.trace_hinv_operator_cross(&a_op, &a_op);
    assert!(est_same.is_finite(), "cross trace must be finite");
    let rel_err_same = (est_same - exact).abs() / exact.abs().max(1e-10);
    assert!(
        rel_err_same < 0.10,
        "same-operator cross trace est={est_same:.6} exact={exact:.6} rel_err={rel_err_same:.4}"
    );

    // Two distinct operators.
    let mut b = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        b[[i, i]] = 0.6 + 0.003 * (i as f64);
        if i + 1 < p {
            b[[i, i + 1]] = 0.05;
            b[[i + 1, i]] = 0.05;
        }
    }
    let b_op = ImplicitDense(b.clone());
    let exact_ab = hop.trace_hinv_product_cross(&a, &b);
    let est_ab = hop.trace_hinv_operator_cross(&a_op, &b_op);
    assert!(est_ab.is_finite(), "cross trace (a,b) must be finite");
    let rel_err_ab = (est_ab - exact_ab).abs() / exact_ab.abs().max(1e-10);
    assert!(
        rel_err_ab < 0.10,
        "distinct-operator cross trace est={est_ab:.6} exact={exact_ab:.6} rel_err={rel_err_ab:.4}"
    );

    // A dense matrix on the left and an operator on the right.
    let exact_ma = hop.trace_hinv_product_cross(&a, &b);
    let est_ma = hop.trace_hinv_matrix_operator_cross(&a, &b_op);
    assert!(est_ma.is_finite(), "matrix-op cross trace must be finite");
    let rel_err_ma = (est_ma - exact_ma).abs() / exact_ma.abs().max(1e-10);
    assert!(
        rel_err_ma < 0.10,
        "matrix-operator cross trace est={est_ma:.6} exact={exact_ma:.6} rel_err={rel_err_ma:.4}"
    );
}

#[test]
pub(crate) fn dense_spectral_large_p_outer_gradient_matches_finite_difference() {
    let rho = 0.2;
    let solution = build_large_dense_spectral_gaussian_solution(rho);
    let result = reml_laml_evaluate(&solution, &[rho], EvalMode::ValueAndGradient, None).unwrap();
    let analytic = result.gradient.expect("gradient")[0];

    let eps = 1e-5;
    let rho_plus = rho + eps;
    let solution_plus = build_large_dense_spectral_gaussian_solution(rho_plus);
    let cost_plus = reml_laml_evaluate(&solution_plus, &[rho_plus], EvalMode::ValueOnly, None)
        .unwrap()
        .cost;

    let rho_minus = rho - eps;
    let solution_minus = build_large_dense_spectral_gaussian_solution(rho_minus);
    let cost_minus = reml_laml_evaluate(&solution_minus, &[rho_minus], EvalMode::ValueOnly, None)
        .unwrap()
        .cost;

    let fd = (cost_plus - cost_minus) / (2.0 * eps);
    let rel_err = (analytic - fd).abs() / (1.0 + analytic.abs());
    assert!(
        rel_err < 2e-4,
        "large-p dense spectral gradient mismatch: analytic={analytic:.8e}, fd={fd:.8e}, rel_err={rel_err:.3e}"
    );
}

#[test]
pub(crate) fn dense_spectral_logdet_traces_do_not_claim_hinv_kernel_equivalence() {
    let h = array![[4.0, 1.0], [1.0, 3.0]];
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();
    assert!(!op.logdet_traces_match_hinv_kernel());

    let block =
        BlockCoupledOperator::from_joint_hessian_with_mode(&h, PseudoLogdetMode::Smooth).unwrap();
    assert!(!block.logdet_traces_match_hinv_kernel());
}

#[test]
pub(crate) fn dense_spectral_hinv_cross_matches_solve_contraction() {
    let h = array![[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0],];
    let a = array![[1.0, 0.2, 0.1], [0.2, 0.5, 0.0], [0.1, 0.0, 0.3],];
    let b = array![[0.3, 0.1, 0.0], [0.1, 0.8, 0.2], [0.0, 0.2, 0.6],];
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();

    let exact = op.trace_hinv_product_cross(&a, &b);
    let solved_a = op.solve_multi(&a);
    let solved_b = op.solve_multi(&b);
    let reference = (&solved_a.t() * &solved_b).sum();

    assert_relative_eq!(exact, reference, epsilon = 1e-10, max_relative = 1e-10);
}

#[test]
pub(crate) fn sparse_block_local_operator_cross_without_takahashi_matches_dense_reference() {
    let h = array![
        [5.0, 0.2, 0.0, 0.1],
        [0.2, 4.0, 0.3, 0.0],
        [0.0, 0.3, 3.0, 0.4],
        [0.1, 0.0, 0.4, 2.5],
    ];
    let h_sparse = gam_linalg_test_support::dense_to_upper_csc(&h);
    let factor =
        std::sync::Arc::new(gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap());
    let sparse = SparseCholeskyOperator::new(factor, 0.0, h.nrows());
    let dense = DenseSpectralOperator::from_symmetric(&h).unwrap();

    let local = array![[0.8, 0.15], [0.15, 0.45]];
    let start = 1;
    let end = 3;
    let op = BlockLocalDrift {
        local: local.clone(),
        start,
        end,
        total_dim: h.nrows(),
    };
    let mut full = Array2::<f64>::zeros(h.raw_dim());
    full.slice_mut(ndarray::s![start..end, start..end])
        .assign(&local);

    assert_relative_eq!(
        sparse.trace_hinv_operator_cross(&op, &op),
        dense.trace_hinv_product_cross(&full, &full),
        epsilon = 1e-10,
        max_relative = 1e-10
    );
}

#[test]
pub(crate) fn sparse_matrix_block_operator_cross_without_takahashi_matches_dense_reference() {
    let h = array![
        [5.0, 0.2, 0.0, 0.1],
        [0.2, 4.0, 0.3, 0.0],
        [0.0, 0.3, 3.0, 0.4],
        [0.1, 0.0, 0.4, 2.5],
    ];
    let h_sparse = gam_linalg_test_support::dense_to_upper_csc(&h);
    let factor =
        std::sync::Arc::new(gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap());
    let sparse = SparseCholeskyOperator::new(factor, 0.0, h.nrows());
    let dense = DenseSpectralOperator::from_symmetric(&h).unwrap();

    let matrix = array![
        [1.0, 0.2, -0.1, 0.3],
        [0.2, 0.7, 0.4, -0.2],
        [-0.1, 0.4, 1.2, 0.5],
        [0.3, -0.2, 0.5, 0.9],
    ];
    let local = array![[0.8, 0.15], [0.15, 0.45]];
    let start = 1;
    let end = 3;
    let op = BlockLocalDrift {
        local: local.clone(),
        start,
        end,
        total_dim: h.nrows(),
    };
    let mut full = Array2::<f64>::zeros(h.raw_dim());
    full.slice_mut(ndarray::s![start..end, start..end])
        .assign(&local);

    assert_relative_eq!(
        sparse.trace_hinv_matrix_operator_cross(&matrix, &op),
        dense.trace_hinv_product_cross(&matrix, &full),
        epsilon = 1e-10,
        max_relative = 1e-10
    );
}

#[test]
pub(crate) fn sparse_takahashi_trace_hinv_product_pairs_symmetric_lookups() {
    let h = array![[4.0, 0.2, 0.1], [0.2, 3.0, 0.4], [0.1, 0.4, 2.5],];
    let h_sparse = gam_linalg_test_support::dense_to_upper_csc(&h);
    let factor =
        std::sync::Arc::new(gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap());
    let sfactor = gam_linalg::sparse_exact::factorize_simplicial(&h_sparse).unwrap();
    let taka =
        std::sync::Arc::new(gam_linalg::sparse_exact::TakahashiInverse::compute(&sfactor).unwrap());
    let sparse = SparseCholeskyOperator::new(factor, 0.0, h.nrows()).with_takahashi(taka);
    let dense = DenseSpectralOperator::from_symmetric(&h).unwrap();

    let a = array![[1.0, 0.7, -0.2], [0.1, 0.5, 0.9], [0.4, -0.3, 0.2],];
    assert_relative_eq!(
        sparse.trace_hinv_product(&a),
        dense.trace_hinv_product(&a),
        epsilon = 1e-10,
        max_relative = 1e-10
    );
}

/// A random-effect-shaped Hessian: a structurally diagonal level block
/// `[0, 4)` coupled to two dense fixed-effect columns `[4, 6)`.
fn random_effect_shaped_hessian() -> Array2<f64> {
    array![
        [3.0, 0.0, 0.0, 0.0, 1.0, 0.4],
        [0.0, 2.5, 0.0, 0.0, 1.0, -0.3],
        [0.0, 0.0, 4.0, 0.0, 1.0, 0.7],
        [0.0, 0.0, 0.0, 1.5, 1.0, 0.1],
        [1.0, 1.0, 1.0, 1.0, 6.0, 0.9],
        [0.4, -0.3, 0.7, 0.1, 0.9, 3.0],
    ]
}

#[test]
pub(crate) fn sparse_takahashi_block_root_traces_match_dense_reference() {
    let h = random_effect_shaped_hessian();
    let h_sparse = gam_linalg_test_support::dense_to_upper_csc(&h);
    let factor =
        std::sync::Arc::new(gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap());
    let sfactor = gam_linalg::sparse_exact::factorize_simplicial(&h_sparse).unwrap();
    let taka =
        std::sync::Arc::new(gam_linalg::sparse_exact::TakahashiInverse::compute(&sfactor).unwrap());
    let sparse = SparseCholeskyOperator::new(factor, 0.0, h.nrows()).with_takahashi(taka);
    let dense = DenseSpectralOperator::from_symmetric(&h).unwrap();

    let embedded = |block: &Array2<f64>, start: usize| {
        let mut full = Array2::<f64>::zeros(h.raw_dim());
        let end = start + block.nrows();
        full.slice_mut(ndarray::s![start..end, start..end])
            .assign(block);
        full
    };

    // A random-effect ridge root (one nonzero per row) on the level block,
    // whose Gram is diagonal, and a coupling root on the fixed block.
    let ridge_root = array![
        [0.0, 1.3, 0.0, 0.0],
        [0.7, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.0],
        [0.0, 0.0, 0.9, 0.0],
    ];
    let ridge_gram = gam_problem::penalty_coordinate::penalty_root_gram(ridge_root.view());
    assert_eq!(ridge_gram, ridge_root.t().dot(&ridge_root));
    assert!(
        gam_problem::penalty_coordinate::penalty_root_gram_diagonal(ridge_root.view()).is_some()
    );
    let coupling_root = array![[0.6, -0.4], [0.2, 0.9], [1.1, 0.3]];
    assert!(
        gam_problem::penalty_coordinate::penalty_root_gram_diagonal(coupling_root.view())
            .is_none()
    );

    for (root, start) in [(&ridge_root, 0usize), (&coupling_root, 4usize)] {
        let end = start + root.ncols();
        let block = root.t().dot(root);
        let reference = dense.trace_hinv_product(&embedded(&block, start));
        assert_relative_eq!(
            sparse.trace_logdet_block_root(root.view(), start, end),
            reference,
            epsilon = 1e-12,
            max_relative = 1e-12
        );
        assert_relative_eq!(
            sparse.trace_logdet_block_local(&block, 1.7, start, end),
            1.7 * reference,
            epsilon = 1e-12,
            max_relative = 1e-12
        );
    }
}

/// #3294: the sparse Cholesky operator publishes the componentwise bound on its
/// `log|H|` forward error, `p·γ_(r+1)·Σ_i H_ii·(H⁻¹)_ii` with `r` the most
/// entries in a row of `L`, so the Newton-decrement verdict is taken on the
/// sparse exact path as it is on the dense one. It never exceeds the dense
/// Cholesky bound, which charges every inner product at the full `p`.
#[test]
pub(crate) fn sparse_cholesky_publishes_its_logdet_forward_error_3294() {
    let h = random_effect_shaped_hessian();
    let p = h.nrows();
    let h_sparse = gam_linalg_test_support::dense_to_upper_csc(&h);
    let factor =
        std::sync::Arc::new(gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap());
    let inverse = gam_linalg::sparse_exact::solve_sparse_spdmulti(&factor, &Array2::eye(p)).unwrap();
    let row_length = factor.factor_max_row_nnz();
    assert!((1..=p).contains(&row_length));
    let reference = p as f64
        * gam_linalg::roundoff::accumulation_growth(row_length + 1)
        * (0..p).map(|i| h[[i, i]] * inverse[[i, i]]).sum::<f64>();

    let bare = SparseCholeskyOperator::new(factor.clone(), 0.0, p);
    assert_eq!(
        bare.logdet_forward_error(),
        None,
        "without the factored H there is no diagonal to equilibrate by"
    );
    let with_hessian = bare.with_hessian(std::sync::Arc::new(h_sparse.clone()));
    let solved = with_hessian
        .logdet_forward_error()
        .expect("the factored H and its selected inverse give the bound");
    assert_relative_eq!(solved, reference, max_relative = 1e-12);

    let sfactor = gam_linalg::sparse_exact::factorize_simplicial(&h_sparse).unwrap();
    let taka =
        std::sync::Arc::new(gam_linalg::sparse_exact::TakahashiInverse::compute(&sfactor).unwrap());
    let cached = SparseCholeskyOperator::new(factor, 0.0, p)
        .with_hessian(std::sync::Arc::new(h_sparse))
        .with_takahashi(taka)
        .logdet_forward_error()
        .expect("the cached selected inverse gives the same bound");
    assert_relative_eq!(cached, reference, max_relative = 1e-12);

    let dense = DenseCholeskyOperator::from_positive_definite(&h)
        .unwrap()
        .logdet_forward_error()
        .expect("the dense Cholesky factor publishes its bound");
    assert!(
        solved <= dense * (1.0 + 1e-12),
        "sparse bound {solved:.6e} exceeds the dense bound {dense:.6e}"
    );
}

#[test]
pub(crate) fn sparse_block_root_logdet_cross_matches_dense_reference() {
    let embedded = |p: usize, root: &Array2<f64>, start: usize| {
        let mut full = Array2::<f64>::zeros((p, p));
        let end = start + root.ncols();
        full.slice_mut(ndarray::s![start..end, start..end])
            .assign(&root.t().dot(root));
        full
    };
    fn drift(root: &Array2<f64>, start: usize, scale: f64) -> BlockRootDrift<'_> {
        BlockRootDrift {
            root: root.view(),
            start,
            end: start + root.ncols(),
            scale,
        }
    }
    let sparse_operator = |h: &Array2<f64>, with_hessian: bool| {
        let h_sparse = gam_linalg_test_support::dense_to_upper_csc(h);
        let factor = std::sync::Arc::new(
            gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap(),
        );
        let op = SparseCholeskyOperator::new(factor, 0.0, h.nrows());
        if with_hessian {
            op.with_hessian(std::sync::Arc::new(h_sparse))
        } else {
            op
        }
    };

    // Levels [0, 4) carry a ridge root (one nonzero per row, diagonal Gram);
    // `level_subset` weights levels 1..3 unevenly; `coupling_root` spans the
    // two fixed columns and has a full Gram.
    let ridge_root = array![
        [0.0, 1.3, 0.0, 0.0],
        [0.7, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.0],
        [0.0, 0.0, 0.9, 0.0],
    ];
    let level_subset = array![[0.0, 1.9], [0.4, 0.0], [0.0, 0.5]];
    let coupling_root = array![[0.6, -0.4], [0.2, 0.9], [1.1, 0.3]];
    let last_level = array![[1.4]];

    // `H_GG` diagonal (the random-effect shape), `H_GG` with one level-level
    // coupling, and a last level that nothing couples to (`N = ∅`).
    let h = random_effect_shaped_hessian();
    let mut h_coupled_levels = h.clone();
    h_coupled_levels[[0, 1]] = 0.2;
    h_coupled_levels[[1, 0]] = 0.2;
    let mut h_isolated_level = h.clone();
    for col in 4..6 {
        h_isolated_level[[3, col]] = 0.0;
        h_isolated_level[[col, 3]] = 0.0;
    }

    let cases: [(&Array2<f64>, (&Array2<f64>, usize), (&Array2<f64>, usize), bool); 6] = [
        (&h, (&ridge_root, 0), (&ridge_root, 0), true),
        (&h, (&ridge_root, 0), (&level_subset, 1), true),
        (&h, (&level_subset, 1), (&level_subset, 1), true),
        (&h, (&ridge_root, 0), (&coupling_root, 4), false),
        (&h_coupled_levels, (&ridge_root, 0), (&level_subset, 1), false),
        (&h_isolated_level, (&last_level, 3), (&last_level, 3), true),
    ];
    for (hessian, (root_a, start_a), (root_b, start_b), schur_applies) in cases {
        let p = hessian.nrows();
        let dense = DenseSpectralOperator::from_symmetric(hessian).unwrap();
        let reference = dense.trace_hinv_product_cross(
            &embedded(p, root_a, start_a),
            &embedded(p, root_b, start_b),
        );
        let a = drift(root_a, start_a, 1.0);
        let b = drift(root_b, start_b, 1.0);
        let sparse = sparse_operator(hessian, true);

        let h_sparse = gam_linalg_test_support::dense_to_upper_csc(hessian);
        let schur = DiagonalBlockSchur::plan(&h_sparse, &a, &b);
        assert_eq!(schur.is_some(), schur_applies);
        if let Some(schur) = schur {
            assert_relative_eq!(
                schur.trace(&sparse),
                reference,
                epsilon = 1e-12,
                max_relative = 1e-12
            );
        }
        assert_relative_eq!(
            sparse.trace_hinv_block_root_cross_by_rows(&a, &b),
            reference,
            epsilon = 1e-12,
            max_relative = 1e-12
        );

        // The dispatched logdet cross carries both scales and the sign, with
        // and without the Hessian pattern, and agrees with the default that
        // materializes both drifts.
        let (scale_a, scale_b) = (1.7, 0.3);
        let a = drift(root_a, start_a, scale_a);
        let b = drift(root_b, start_b, scale_b);
        for op in [sparse, sparse_operator(hessian, false)] {
            assert_relative_eq!(
                op.trace_logdet_hessian_cross_block_roots(a, b),
                -scale_a * scale_b * reference,
                epsilon = 1e-12,
                max_relative = 1e-12
            );
        }
        let default_path = DenseCholeskyOperator::from_positive_definite(hessian).unwrap();
        assert!(!default_path.contracts_block_root_drifts());
        assert_relative_eq!(
            default_path.trace_logdet_hessian_cross_block_roots(a, b),
            -scale_a * scale_b * reference,
            epsilon = 1e-12,
            max_relative = 1e-12
        );
    }
}

#[test]
pub(crate) fn hyper_operator_bilinear_view_matches_owned_bilinear() {
    let dense = DenseMatrixHyperOperator {
        matrix: array![[2.0, 0.3, -0.1], [0.3, 1.5, 0.4], [-0.1, 0.4, 3.0],],
    };
    let block = BlockLocalDrift {
        local: array![[1.2, 0.2], [0.2, 0.7]],
        start: 1,
        end: 3,
        total_dim: 3,
    };
    let composite = CompositeHyperOperator {
        dense: Some(array![[0.4, 0.1, 0.0], [0.1, 0.8, -0.2], [0.0, -0.2, 0.6],]),
        operators: vec![Arc::new(block.clone())],
        dim_hint: 3,
    };
    let weighted = WeightedHyperOperator {
        terms: vec![
            (1.7, Arc::new(dense.clone()) as Arc<dyn HyperOperator>),
            (-0.4, Arc::new(block.clone()) as Arc<dyn HyperOperator>),
        ],
        dim_hint: 3,
    };

    let v_storage = array![9.0, 0.5, -1.2, 0.7, 8.0];
    let u_storage = array![7.0, -0.3, 1.1, 0.9, 6.0];
    let v_view = v_storage.slice(ndarray::s![1..4]);
    let u_view = u_storage.slice(ndarray::s![1..4]);
    let v_owned = v_view.to_owned();
    let u_owned = u_view.to_owned();

    let operators: [&dyn HyperOperator; 4] = [&dense, &block, &composite, &weighted];
    for op in operators {
        let op: &dyn HyperOperator = op;
        assert_relative_eq!(
            op.bilinear_view(v_view, u_view),
            op.bilinear(&v_owned, &u_owned),
            epsilon = 1e-12,
            max_relative = 1e-12
        );
    }
}

#[test]
pub(crate) fn hyper_operator_scaled_add_mul_vec_matches_owned_matvec() {
    let dense = DenseMatrixHyperOperator {
        matrix: array![[2.0, 0.3, -0.1], [0.3, 1.5, 0.4], [-0.1, 0.4, 3.0],],
    };
    let block = BlockLocalDrift {
        local: array![[1.2, 0.2], [0.2, 0.7]],
        start: 1,
        end: 3,
        total_dim: 3,
    };
    let composite = CompositeHyperOperator {
        dense: Some(array![[0.4, 0.1, 0.0], [0.1, 0.8, -0.2], [0.0, -0.2, 0.6],]),
        operators: vec![Arc::new(block.clone())],
        dim_hint: 3,
    };
    let weighted = WeightedHyperOperator {
        terms: vec![
            (1.7, Arc::new(dense.clone()) as Arc<dyn HyperOperator>),
            (-0.4, Arc::new(block.clone()) as Arc<dyn HyperOperator>),
            (0.0, Arc::new(composite.clone()) as Arc<dyn HyperOperator>),
        ],
        dim_hint: 3,
    };

    let v_storage = array![9.0, 0.5, -1.2, 0.7, 8.0];
    let v_view = v_storage.slice(ndarray::s![1..4]);
    let v_owned = v_view.to_owned();
    let base = array![0.25, -0.5, 1.5];
    let scale = -1.3;

    let operators: [&dyn HyperOperator; 4] = [&dense, &block, &composite, &weighted];
    for op in operators {
        let op: &dyn HyperOperator = op;
        let mut accumulated: Array1<f64> = base.clone();
        op.scaled_add_mul_vec(v_view, scale, accumulated.view_mut());

        let mut expected: Array1<f64> = base.clone();
        expected.scaled_add(scale, &op.mul_vec(&v_owned));
        for idx in 0..accumulated.len() {
            assert_relative_eq!(
                accumulated[idx],
                expected[idx],
                epsilon = 1e-12,
                max_relative = 1e-12
            );
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
//  Test 1: Spectral logdet gradient with r_epsilon regularization
// ═══════════════════════════════════════════════════════════════════

/// Verify that the analytic gradient of log|H(t)| computed through
/// `DenseSpectralOperator` (with smooth spectral regularization r_epsilon)
/// matches a central finite-difference estimate.
///
/// Setup: H(t) = diag(2 + t, 0.01 + 2t, 3 - t) — one eigenvalue near
/// zero so the regularization is exercised.
#[test]
pub(crate) fn test_spectral_logdet_gradient_fd() {
    let t0 = 0.0_f64;
    let h_step = 1e-6;

    // H(t) = diag(2+t, 0.01+2t, 3-t)
    // dH/dt = diag(1, 2, -1)
    let dh_dt = Array2::from_diag(&array![1.0, 2.0, -1.0]);

    // Build operator at t0
    let h0 = Array2::from_diag(&array![2.0 + t0, 0.01 + 2.0 * t0, 3.0 - t0]);
    let op0 = DenseSpectralOperator::from_symmetric(&h0).unwrap();

    // Analytic gradient: d/dt log|R_eps(H(t))| = tr(G_eps(H) dH/dt)
    let analytic = op0.trace_logdet_gradient(&dh_dt);

    // Finite difference: (logdet(t+h) - logdet(t-h)) / (2h)
    let h_plus = Array2::from_diag(&array![
        2.0 + t0 + h_step,
        0.01 + 2.0 * (t0 + h_step),
        3.0 - (t0 + h_step)
    ]);
    let h_minus = Array2::from_diag(&array![
        2.0 + t0 - h_step,
        0.01 + 2.0 * (t0 - h_step),
        3.0 - (t0 - h_step)
    ]);
    let op_plus = DenseSpectralOperator::from_symmetric(&h_plus).unwrap();
    let op_minus = DenseSpectralOperator::from_symmetric(&h_minus).unwrap();
    let fd = (op_plus.logdet() - op_minus.logdet()) / (2.0 * h_step);

    let rel_err = (analytic - fd).abs() / fd.abs().max(1e-12);
    assert!(
        rel_err < 1e-5,
        "Spectral logdet gradient mismatch: analytic={:.10e}, fd={:.10e}, rel_err={:.3e}",
        analytic,
        fd,
        rel_err,
    );
}

// ═══════════════════════════════════════════════════════════════════
//  Test 2: Moving nullspace correction for penalty pseudo-logdet
// ═══════════════════════════════════════════════════════════════════

/// Helper: build a 3x3 penalty matrix S(psi) whose nullspace rotates.
///
/// S(psi) = R(psi) diag(s1, s2, 0) R(psi)^T
/// where R(psi) is a rotation around the z-axis by angle psi.
/// The nullspace is spanned by R(psi) * e3, which rotates as psi changes.
pub(crate) fn rotating_nullspace_penalty(psi: f64, s1: f64, s2: f64) -> Array2<f64> {
    let c = psi.cos();
    let s = psi.sin();
    // R rotates in the (0,2) plane so the nullspace direction changes.
    let r = array![[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c],];
    let d = Array2::from_diag(&array![s1, s2, 0.0]);
    r.dot(&d).dot(&r.t())
}

/// Compute log|S|_+ (pseudo-logdeterminant over positive eigenvalues).
pub(crate) fn pseudo_logdet(s: &Array2<f64>, tol: f64) -> f64 {
    let (eigs, _) = s.eigh(faer::Side::Lower).unwrap();
    eigs.iter().filter(|&&v| v > tol).map(|v| v.ln()).sum()
}

/// Compute d/dpsi log|S(psi)|_+ by central finite difference.
pub(crate) fn pseudo_logdet_fd_first(psi: f64, h: f64, s1: f64, s2: f64, tol: f64) -> f64 {
    let sp = rotating_nullspace_penalty(psi + h, s1, s2);
    let sm = rotating_nullspace_penalty(psi - h, s1, s2);
    (pseudo_logdet(&sp, tol) - pseudo_logdet(&sm, tol)) / (2.0 * h)
}

/// Compute d^2/dpsi^2 log|S(psi)|_+ by central finite difference.
pub(crate) fn pseudo_logdet_fd_second(psi: f64, h: f64, s1: f64, s2: f64, tol: f64) -> f64 {
    let sp = pseudo_logdet(&rotating_nullspace_penalty(psi + h, s1, s2), tol);
    let s0 = pseudo_logdet(&rotating_nullspace_penalty(psi, s1, s2), tol);
    let sm = pseudo_logdet(&rotating_nullspace_penalty(psi - h, s1, s2), tol);
    (sp - 2.0 * s0 + sm) / (h * h)
}

/// Analytic second derivative of log|S(psi)|_+ WITH the moving-nullspace
/// correction, and WITHOUT it, so we can verify the correction is needed.
///
/// Returns (with_correction, without_correction).
pub(crate) fn analytic_pseudo_logdet_second(psi: f64, s1: f64, s2: f64, tol: f64) -> (f64, f64) {
    let s_mat = rotating_nullspace_penalty(psi, s1, s2);

    // Eigendecompose S
    let (eigs, vecs) = s_mat.eigh(faer::Side::Lower).unwrap();
    let p = eigs.len();

    let pos_idx: Vec<usize> = (0..p).filter(|&i| eigs[i] > tol).collect();
    let null_idx: Vec<usize> = (0..p).filter(|&i| eigs[i] <= tol).collect();

    // Build S_psi = dS/dpsi analytically.
    // S(psi) = R D R^T => dS/dpsi = R' D R^T + R D R'^T
    let c = psi.cos();
    let s = psi.sin();
    let r = array![[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c],];
    // R' = dR/dpsi
    let rp = array![[-s, 0.0, -c], [0.0, 0.0, 0.0], [c, 0.0, -s],];
    let d = Array2::from_diag(&array![s1, s2, 0.0]);
    let s_psi = rp.dot(&d).dot(&r.t()) + r.dot(&d).dot(&rp.t());

    // Build S_psi_psi = d^2S/dpsi^2 analytically.
    // R'' = d^2R/dpsi^2
    let rpp = array![[-c, 0.0, s], [0.0, 0.0, 0.0], [-s, 0.0, -c],];
    let s_psi_psi =
        rpp.dot(&d).dot(&r.t()) + 2.0 * &rp.dot(&d).dot(&rp.t()) + r.dot(&d).dot(&rpp.t());

    // Build S^+ (pseudoinverse): S^+ = V diag(1/sigma_i for pos, 0 for null) V^T
    let mut s_dag = Array2::<f64>::zeros((p, p));
    for &i in &pos_idx {
        let col = vecs.column(i);
        for r in 0..p {
            for c2 in 0..p {
                s_dag[[r, c2]] += col[r] * col[c2] / eigs[i];
            }
        }
    }

    // Fixed-nullspace formula:
    //   d^2/dpsi^2 log|S|_+ = tr(S^+ S_psi_psi) - tr(S^+ S_psi S^+ S_psi)
    let sdag_s_psi = s_dag.dot(&s_psi);
    let term_linear = trace_mat(&s_dag.dot(&s_psi_psi));
    let term_quad = trace_mat(&sdag_s_psi.dot(&sdag_s_psi));
    let without_correction = term_linear - term_quad;

    // Moving-nullspace correction:
    //   +2 * tr(S^{+2} S_psi P_0 S_psi)
    // where P_0 = U_0 U_0^T, S^{+2} = (S^+)^2
    //
    // Efficient: tr(Sigma^{+2} L L^T) where L = U_+^T S_psi U_0
    let mut correction = 0.0_f64;
    if !pos_idx.is_empty() && !null_idx.is_empty() {
        // Build U_+ and U_0
        let n_pos = pos_idx.len();
        let n_null = null_idx.len();
        let mut u_pos = Array2::<f64>::zeros((p, n_pos));
        let mut u_null = Array2::<f64>::zeros((p, n_null));
        for (out, &idx) in pos_idx.iter().enumerate() {
            u_pos.column_mut(out).assign(&vecs.column(idx));
        }
        for (out, &idx) in null_idx.iter().enumerate() {
            u_null.column_mut(out).assign(&vecs.column(idx));
        }

        // L = U_+^T S_psi U_0  (n_pos x n_null)
        let l_mat = u_pos.t().dot(&s_psi.dot(&u_null));

        // Sigma^{+2} = diag(1/sigma_i^2) for positive eigenvalues
        for a in 0..n_pos {
            let sigma_inv_sq = 1.0 / (eigs[pos_idx[a]] * eigs[pos_idx[a]]);
            correction += sigma_inv_sq * l_mat.row(a).dot(&l_mat.row(a));
        }
        // The full correction is 2 * tr(Sigma^{+2} L L^T)
        correction *= 2.0;
    }

    let with_correction = without_correction + correction;
    (with_correction, without_correction)
}

/// tr(A) for a square matrix.
pub(crate) fn trace_mat(a: &Array2<f64>) -> f64 {
    (0..a.nrows()).map(|i| a[[i, i]]).sum()
}

#[test]
pub(crate) fn test_moving_nullspace_correction_needed() {
    // S(psi) = R(psi) diag(4, 1, 0) R(psi)^T — rank-2, nullspace rotates.
    let s1 = 4.0;
    let s2 = 1.0;
    let psi = 0.3; // nonzero angle
    let tol = 1e-10;
    let h = 1e-5;

    // The pseudo-logdet depends only on the positive eigenvalues, so a pure
    // nullspace rotation leaves the first derivative exactly zero.
    let fd_first = pseudo_logdet_fd_first(psi, h, s1, s2, tol);
    assert!(
        fd_first.is_finite() && fd_first.abs() < 1e-8,
        "First derivative should vanish for rotating nullspace, got {fd_first}"
    );

    let fd_second = pseudo_logdet_fd_second(psi, h, s1, s2, tol);
    let (with_corr, without_corr) = analytic_pseudo_logdet_second(psi, s1, s2, tol);

    // WITH correction should match FD
    let rel_err_with = (with_corr - fd_second).abs() / fd_second.abs().max(1e-12);
    assert!(
        rel_err_with < 1e-4,
        "With correction: analytic={:.8e}, fd={:.8e}, rel_err={:.3e}",
        with_corr,
        fd_second,
        rel_err_with,
    );

    // WITHOUT correction should NOT match FD (error should be large)
    let rel_err_without = (without_corr - fd_second).abs() / fd_second.abs().max(1e-12);
    assert!(
        rel_err_without > 1e-2,
        "Without correction should disagree with FD: \
             without={:.8e}, fd={:.8e}, rel_err={:.3e} (expected > 1e-2)",
        without_corr,
        fd_second,
        rel_err_without,
    );
}

// ═══════════════════════════════════════════════════════════════════
//  Test 3: Correction vanishes when nullspace is fixed
// ═══════════════════════════════════════════════════════════════════

#[test]
pub(crate) fn test_fixed_nullspace_correction_vanishes() {
    // S(rho) = diag(exp(rho1), exp(rho2), 0) — the nullspace is always e3,
    // regardless of rho. The correction terms should vanish, so both
    // formulas (with and without correction) should agree with FD.
    let tol = 1e-10;
    let h = 1e-5;

    // Evaluate at a specific point
    let rho1 = 0.5_f64;
    let rho2 = -0.3_f64;

    // Pseudo-logdet: log(exp(rho1)) + log(exp(rho2)) = rho1 + rho2
    // d/drho1 = 1, d^2/drho1^2 = 0 (exact).
    // But let's verify via the analytic+FD machinery for consistency.

    // We parameterize by a single scalar t: rho1 = 0.5 + t, rho2 = -0.3 + 2t.
    // S(t) = diag(exp(0.5+t), exp(-0.3+2t), 0)
    // log|S|_+ = (0.5+t) + (-0.3+2t) = 0.2 + 3t
    // d/dt = 3, d^2/dt^2 = 0.

    let build_s = |t: f64| -> Array2<f64> {
        Array2::from_diag(&array![(rho1 + t).exp(), (rho2 + 2.0 * t).exp(), 0.0])
    };

    let t0 = 0.0_f64;

    // FD second derivative
    let ld_plus = pseudo_logdet(&build_s(t0 + h), tol);
    let ld_0 = pseudo_logdet(&build_s(t0), tol);
    let ld_minus = pseudo_logdet(&build_s(t0 - h), tol);
    let fd_second = (ld_plus - 2.0 * ld_0 + ld_minus) / (h * h);

    // Analytic: S_t = diag(exp(rho1+t), 2*exp(rho2+2t), 0)
    // S_tt = diag(exp(rho1+t), 4*exp(rho2+2t), 0)
    let s_mat = build_s(t0);
    let s_t = Array2::from_diag(&array![
        (rho1 + t0).exp(),
        2.0 * (rho2 + 2.0 * t0).exp(),
        0.0
    ]);
    let s_tt = Array2::from_diag(&array![
        (rho1 + t0).exp(),
        4.0 * (rho2 + 2.0 * t0).exp(),
        0.0
    ]);

    let (eigs, vecs) = s_mat.eigh(faer::Side::Lower).unwrap();
    let p = 3;
    let pos_idx: Vec<usize> = (0..p).filter(|&i| eigs[i] > tol).collect();
    let null_idx: Vec<usize> = (0..p).filter(|&i| eigs[i] <= tol).collect();

    // Build S^+
    let mut s_dag = Array2::<f64>::zeros((p, p));
    for &i in &pos_idx {
        let col = vecs.column(i);
        for r in 0..p {
            for c in 0..p {
                s_dag[[r, c]] += col[r] * col[c] / eigs[i];
            }
        }
    }

    // Fixed-nullspace formula
    let sdag_s_t = s_dag.dot(&s_t);
    let term_linear = trace_mat(&s_dag.dot(&s_tt));
    let term_quad = trace_mat(&sdag_s_t.dot(&sdag_s_t));
    let without_correction = term_linear - term_quad;

    // Compute the correction (should be ~0 since nullspace doesn't move)
    let mut correction = 0.0_f64;
    if !pos_idx.is_empty() && !null_idx.is_empty() {
        let n_pos = pos_idx.len();
        let n_null = null_idx.len();
        let mut u_pos = Array2::<f64>::zeros((p, n_pos));
        let mut u_null = Array2::<f64>::zeros((p, n_null));
        for (out, &idx) in pos_idx.iter().enumerate() {
            u_pos.column_mut(out).assign(&vecs.column(idx));
        }
        for (out, &idx) in null_idx.iter().enumerate() {
            u_null.column_mut(out).assign(&vecs.column(idx));
        }
        let l_mat = u_pos.t().dot(&s_t.dot(&u_null));
        for a in 0..n_pos {
            let sigma_inv_sq = 1.0 / (eigs[pos_idx[a]] * eigs[pos_idx[a]]);
            correction += sigma_inv_sq * l_mat.row(a).dot(&l_mat.row(a));
        }
        correction *= 2.0;
    }

    // The correction should be negligible (nullspace is fixed)
    assert!(
        correction.abs() < 1e-12,
        "Correction should vanish for fixed nullspace, got {:.3e}",
        correction,
    );

    // Both formulas should match FD
    let with_correction = without_correction + correction;

    // For diag(e^a, e^b, 0), d^2/dt^2 log|S|_+ = 0, so use absolute error
    // since fd_second ~ 0.
    let abs_err_with = (with_correction - fd_second).abs();
    let abs_err_without = (without_correction - fd_second).abs();
    assert!(
        abs_err_with < 1e-4,
        "With correction should match FD: with={:.8e}, fd={:.8e}, abs_err={:.3e}",
        with_correction,
        fd_second,
        abs_err_with,
    );
    assert!(
        abs_err_without < 1e-4,
        "Without correction should also match FD (fixed nullspace): \
             without={:.8e}, fd={:.8e}, abs_err={:.3e}",
        without_correction,
        fd_second,
        abs_err_without,
    );
}

#[test]
pub(crate) fn test_symmetric_eigen_identity() {
    let eye = Array2::<f64>::eye(3);
    let (evals, evecs) = symmetric_eigen(&eye).expect("symmetric eigendecomposition");
    for &e in &evals {
        assert!((e - 1.0).abs() < 1e-12, "eigenvalue should be 1.0, got {e}");
    }
    // Eigenvectors should be orthonormal.
    let prod = evecs.t().dot(&evecs);
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (prod[[i, j]] - expected).abs() < 1e-12,
                "Q^T Q should be identity"
            );
        }
    }
}

#[test]
pub(crate) fn test_symmetric_eigen_diagonal() {
    let mut d = Array2::<f64>::zeros((3, 3));
    d[[0, 0]] = 4.0;
    d[[1, 1]] = 2.0;
    d[[2, 2]] = 1.0;
    let (evals, _) = symmetric_eigen(&d).expect("symmetric eigendecomposition");
    let mut sorted = evals.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    assert!((sorted[0] - 1.0).abs() < 1e-12);
    assert!((sorted[1] - 2.0).abs() < 1e-12);
    assert!((sorted[2] - 4.0).abs() < 1e-12);
}

#[test]
pub(crate) fn test_pseudoinverse_times_vec_identity() {
    let eye = Array2::<f64>::eye(3);
    let v = Array1::from_vec(vec![1.0, 2.0, 3.0]);
    let result = pseudoinverse_times_vec(&eye, v.as_slice().expect("contiguous test vector"))
        .expect("pseudoinverse");
    for i in 0..3 {
        assert!((result[i] - v[i]).abs() < 1e-12, "G=I: G⁺v should equal v");
    }
}

#[test]
pub(crate) fn test_pseudoinverse_times_vec_singular() {
    // Rank-1 matrix: G = [1 1; 1 1]. Pseudoinverse G⁺ = [0.25 0.25; 0.25 0.25].
    let mut g = Array2::<f64>::zeros((2, 2));
    g[[0, 0]] = 1.0;
    g[[0, 1]] = 1.0;
    g[[1, 0]] = 1.0;
    g[[1, 1]] = 1.0;
    let v = Array1::from_vec(vec![2.0, 0.0]);
    let result = pseudoinverse_times_vec(&g, v.as_slice().expect("contiguous test vector"))
        .expect("pseudoinverse");
    // G⁺ v = [0.25*2 + 0.25*0; 0.25*2 + 0.25*0] = [0.5; 0.5]
    assert!((result[0] - 0.5).abs() < 1e-10);
    assert!((result[1] - 0.5).abs() < 1e-10);
}

#[test]
pub(crate) fn batched_implicit_trace_matches_per_operator_trace() {
    use gam_terms::basis::ImplicitDesignPsiDerivative;
    use std::sync::Arc;

    let n = 5usize;
    let p = 3usize;
    let n_axes = 2usize;
    let len = n * p;
    let phi_values = Array1::from_vec((0..len).map(|i| 0.2 + 0.03 * i as f64).collect());
    let q_values = Array1::from_vec((0..len).map(|i| -0.4 + 0.05 * i as f64).collect());
    let t_values = Array1::zeros(len);
    let axis_components = Array2::from_shape_vec(
        (len, n_axes),
        (0..len)
            .flat_map(|i| [0.1 + 0.02 * i as f64, -0.3 + 0.015 * i as f64])
            .collect(),
    )
    .unwrap();
    let implicit = Arc::new(ImplicitDesignPsiDerivative::new(
        phi_values,
        q_values,
        t_values,
        axis_components,
        None,
        None,
        n,
        p,
        0,
        n_axes,
    ));
    let x_data = array![
        [1.0, 0.4, -0.2],
        [0.5, 1.1, 0.3],
        [-0.3, 0.9, 0.6],
        [0.8, -0.5, 1.2],
        [0.2, 0.7, -0.4],
    ];
    let x_design = Arc::new(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(x_data),
    ));
    let w_diag = Arc::new(array![1.0, 0.7, 1.3, 0.9, 1.1]);
    let h = Array2::<f64>::eye(p);
    let ds = DenseSpectralOperator::from_symmetric(&h).unwrap();
    // The batched trace groups axes that share one coefficient map.
    let coefficient_map = Arc::new(Array2::<f64>::eye(p));
    let make_op = |axis: usize, scale: f64| -> Arc<dyn HyperOperator> {
        Arc::new(ImplicitHyperOperator {
            implicit_deriv: Arc::clone(&implicit),
            axis,
            x_design: Arc::clone(&x_design),
            w_diag: gam_linalg::matrix::SignedWeightsArc::from_arc(Arc::clone(&w_diag)),
            s_psi: Array2::<f64>::eye(p) * scale,
            p,
            coefficient_map: Arc::clone(&coefficient_map),
            c_x_psi_beta: Some(Arc::new(Array1::from_vec(
                (0..n).map(|i| scale * (i as f64 + 1.0)).collect(),
            ))),
        })
    };
    let ops = vec![make_op(0, 0.05), make_op(1, 0.07)];
    let cache = ProjectedFactorCache::default();
    let per_operator: Vec<f64> = ops
        .iter()
        .map(|op| op.trace_projected_factor_cached(&ds.g_factor, &cache))
        .collect();
    let batched = dense_spectral_trace_logdet_operators_batched(&ds, &ops);
    assert_eq!(batched.len(), per_operator.len());
    for (want, got) in per_operator.iter().zip(batched.iter()) {
        assert_relative_eq!(got, want, epsilon = 1.0e-10, max_relative = 1.0e-10);
    }
}

/// Contract: an `ImplicitHyperOperator` for a term spanning only some global
/// columns, in a reparametrized (`Qs`) and constrained (`Z`) active basis,
/// multiplies through its coefficient map. `mul_vec`, `mul_basis_columns_into`,
/// `bilinear` and `trace_projected_factor` equal the dense drift
/// `B = X_τᵀ W X + Xᵀ W X_τ + Xᵀ diag(c) X + S_ψ` with
/// `X_τ = embed(∂X_term/∂ψ_d) · Qs · Z` (#2735). Without the map the term's
/// operator received active-basis vectors of the wrong length and frame.
#[test]
pub(crate) fn implicit_hyper_operator_multiplies_through_the_active_basis_map_2735() {
    use gam_terms::basis::ImplicitDesignPsiDerivative;
    use std::sync::Arc;

    let n = 6usize;
    let n_knots = 3usize;
    let n_axes = 2usize;
    let axis = 1usize;
    let p_full = 5usize;
    let term = 1..4usize;
    let p = 4usize;

    let pairs = n * n_knots;
    let implicit = Arc::new(ImplicitDesignPsiDerivative::new(
        Array1::from_shape_fn(pairs, |k| 0.4 + 0.3 * (k as f64 * 0.7).cos()),
        Array1::from_shape_fn(pairs, |k| (k as f64 * 0.53).sin()),
        Array1::zeros(pairs),
        Array2::from_shape_fn((pairs, n_axes), |(k, a)| {
            0.2 + ((k + 3 * a) as f64 * 0.41).cos()
        }),
        None,
        None,
        n,
        n_knots,
        0,
        n_axes,
    ));
    let qs = Array2::from_shape_fn((p_full, p_full), |(i, j)| {
        if i == j {
            1.0
        } else {
            0.3 * ((i * p_full + j) as f64 * 0.37).sin()
        }
    });
    let z = Array2::from_shape_fn((p_full, p), |(i, j)| ((i + 2 * j) as f64 * 0.29).cos());
    let x_original =
        Array2::from_shape_fn((n, p_full), |(i, j)| ((i * p_full + j) as f64 * 0.61).sin());
    let dx_term = implicit
        .materialize_first(axis)
        .expect("materialize_first should succeed on the tiny fixture");
    let mut x_tau_original = Array2::<f64>::zeros((n, p_full));
    x_tau_original
        .slice_mut(ndarray::s![.., term.clone()])
        .assign(&dx_term);
    let qs_z = qs.dot(&z);
    let x_active = x_original.dot(&qs_z);
    let x_tau_active = x_tau_original.dot(&qs_z);
    let weights = Array1::from_shape_fn(n, |i| 0.7 + 0.1 * i as f64);
    let c_x_psi_beta = Array1::from_shape_fn(n, |i| 0.15 * (i as f64 * 0.83).sin());
    let s_psi = Array2::from_shape_fn((p, p), |(i, j)| if i == j { 0.25 } else { 0.04 });

    let op = ImplicitHyperOperator {
        implicit_deriv: Arc::clone(&implicit),
        axis,
        x_design: Arc::new(DesignMatrix::Dense(
            gam_linalg::matrix::DenseDesignMatrix::from(x_active.clone()),
        )),
        w_diag: gam_linalg::matrix::SignedWeightsArc::from_array(weights.clone()),
        s_psi: s_psi.clone(),
        p,
        coefficient_map: Arc::new(qs_z.slice(ndarray::s![term.clone(), ..]).to_owned()),
        c_x_psi_beta: Some(Arc::new(c_x_psi_beta.clone())),
    };

    let weighted_x = Array2::from_shape_fn((n, p), |(i, j)| weights[i] * x_active[[i, j]]);
    let weighted_x_tau =
        Array2::from_shape_fn((n, p), |(i, j)| weights[i] * x_tau_active[[i, j]]);
    let corrected_x = Array2::from_shape_fn((n, p), |(i, j)| c_x_psi_beta[i] * x_active[[i, j]]);
    let drift = x_tau_active.t().dot(&weighted_x)
        + x_active.t().dot(&weighted_x_tau)
        + x_active.t().dot(&corrected_x)
        + &s_psi;
    let magnitude = drift.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    // Each entry accumulates a few hundred rounded products along either route.
    let band = 1.0e3 * f64::EPSILON * magnitude.max(1.0);

    let mut columns = Array2::<f64>::zeros((p, p));
    op.mul_basis_columns_into(0, columns.view_mut());
    for j in 0..p {
        let mut e_j = Array1::<f64>::zeros(p);
        e_j[j] = 1.0;
        let column = op.mul_vec(&e_j);
        for i in 0..p {
            let want = drift[[i, j]];
            assert!(
                (column[i] - want).abs() <= band,
                "mul_vec B[{i},{j}] = {:.15e}, dense {want:.15e}",
                column[i]
            );
            assert!(
                (columns[[i, j]] - want).abs() <= band,
                "mul_basis_columns_into B[{i},{j}] = {:.15e}, dense {want:.15e}",
                columns[[i, j]]
            );
        }
    }

    let v = Array1::from_shape_fn(p, |i| (i as f64 * 0.9).sin() + 0.2);
    let u = Array1::from_shape_fn(p, |i| (i as f64 * 1.3).cos());
    let bilinear_want = v.dot(&drift.dot(&u));
    let bilinear_got = op.bilinear(&v, &u);
    assert!(
        (bilinear_got - bilinear_want).abs() <= band * p as f64,
        "bilinear {bilinear_got:.15e}, dense {bilinear_want:.15e}"
    );

    let rank = 2usize;
    let factor = Array2::from_shape_fn((p, rank), |(i, k)| ((i * rank + k) as f64 * 0.47).sin());
    let trace_want: f64 = (0..rank)
        .map(|k| {
            let f = factor.column(k);
            f.dot(&drift.dot(&f))
        })
        .sum();
    let trace_got = op.trace_projected_factor(&factor);
    assert!(
        (trace_got - trace_want).abs() <= band * (p * p) as f64,
        "trace_projected_factor {trace_got:.15e}, dense {trace_want:.15e}"
    );
}

/// Contract: `SparseDirectionalHyperOperator::trace_projected_factor`, which
/// contracts `X_τF` against `XF` row by row, equals `Σ_c f_cᵀ (B_τ f_c)` taken
/// through `mul_vec` one factor column at a time, with the non-Gaussian and
/// Firth summands present.
#[test]
pub(crate) fn sparse_directional_trace_projected_factor_matches_column_matvecs() {
    let n = 7usize;
    let p = 4usize;
    let rank = 3usize;
    let x_data = Array2::from_shape_fn((n, p), |(i, j)| {
        ((i * p + j) as f64 * 0.37).sin() + 0.1 * j as f64
    });
    let x_tau_data = Array2::from_shape_fn((n, p), |(i, j)| {
        ((i + 2 * j) as f64 * 0.23).cos() - 0.05 * i as f64
    });
    let weights = Array1::from_shape_fn(n, |i| 0.6 + 0.1 * i as f64);
    let c_x_tau_beta = Array1::from_shape_fn(n, |i| 0.2 * (i as f64 * 0.41).sin());
    let s_tau = Array2::from_shape_fn((p, p), |(i, j)| {
        if i == j { 0.3 + 0.05 * i as f64 } else { 0.02 }
    });
    let hphi = Array2::from_shape_fn((p, p), |(i, j)| 0.01 * (i + j + 1) as f64);
    let factor = Array2::from_shape_fn((p, rank), |(i, k)| ((i * rank + k) as f64 * 0.29).sin());
    let op = SparseDirectionalHyperOperator {
        x_tau: crate::estimate::reml::HyperDesignDerivative::from(x_tau_data),
        x_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x_data)),
        w_diag: gam_linalg::matrix::SignedWeightsArc::from_array(weights),
        s_tau,
        c_x_tau_beta: Some(c_x_tau_beta),
        firth_hphi_tau_partial: Some(hphi),
        p,
    };
    let column_products = op.mul_mat(&factor);
    let want: f64 = factor
        .iter()
        .zip(column_products.iter())
        .map(|(&f, &bf)| f * bf)
        .sum();
    let got = op.trace_projected_factor(&factor);
    // Both sides accumulate `n · p · rank` rounded products.
    let band = (n * p * rank) as f64 * f64::EPSILON * want.abs().max(1.0);
    assert!(
        (got - want).abs() <= band,
        "fused trace {got:.15e} vs column matvecs {want:.15e} (band {band:.3e})"
    );
}

/// Contract: an implicit `X_τ` for a term spanning global columns 1..4 of 5
/// contracts by row chunks in `SparseDirectionalHyperOperator::trace_projected_factor`,
/// and equals `Σ_c f_cᵀ (B_τ f_c)` taken through `mul_vec` (#2735).
#[test]
pub(crate) fn sparse_directional_trace_projected_factor_reads_implicit_rows_2735() {
    use gam_terms::basis::ImplicitDesignPsiDerivative;
    use std::sync::Arc;

    let n = 7usize;
    let n_knots = 3usize;
    let n_axes = 2usize;
    let p = 5usize;
    let rank = 3usize;
    let pairs = n * n_knots;
    let implicit = Arc::new(ImplicitDesignPsiDerivative::new(
        Array1::from_shape_fn(pairs, |k| 0.5 + 0.2 * (k as f64 * 0.9).sin()),
        Array1::from_shape_fn(pairs, |k| (k as f64 * 0.61).cos()),
        Array1::zeros(pairs),
        Array2::from_shape_fn((pairs, n_axes), |(k, a)| {
            0.3 + ((2 * k + a) as f64 * 0.37).sin()
        }),
        None,
        None,
        n,
        n_knots,
        0,
        n_axes,
    ));
    let x_data = Array2::from_shape_fn((n, p), |(i, j)| {
        ((i * p + j) as f64 * 0.43).cos() + 0.05 * j as f64
    });
    let op = SparseDirectionalHyperOperator {
        x_tau: crate::estimate::reml::HyperDesignDerivative::from_implicit(
            implicit,
            crate::estimate::reml::ImplicitDerivLevel::First(1),
            1..4,
            p,
        ),
        x_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x_data)),
        w_diag: gam_linalg::matrix::SignedWeightsArc::from_array(Array1::from_shape_fn(n, |i| {
            0.8 + 0.05 * i as f64
        })),
        s_tau: Array2::from_shape_fn((p, p), |(i, j)| if i == j { 0.2 } else { 0.03 }),
        c_x_tau_beta: Some(Array1::from_shape_fn(n, |i| 0.1 * (i as f64 * 0.7).cos())),
        firth_hphi_tau_partial: None,
        p,
    };
    let factor = Array2::from_shape_fn((p, rank), |(i, k)| ((i * rank + k) as f64 * 0.31).sin());
    let column_products = op.mul_mat(&factor);
    let want: f64 = factor
        .iter()
        .zip(column_products.iter())
        .map(|(&f, &bf)| f * bf)
        .sum();
    let got = op.trace_projected_factor(&factor);
    // Both sides accumulate `n · p · rank` rounded products.
    let band = (n * p * rank) as f64 * f64::EPSILON * want.abs().max(1.0);
    assert!(
        (got - want).abs() <= band,
        "row-chunk trace {got:.15e} vs column matvecs {want:.15e} (band {band:.3e})"
    );
}

/// Contract: `ImplicitHyperOperator::mul_vec(v)` reproduces the analytic
/// first-order spatial drift
///   `B_d v = (∂X/∂ψ_d)ᵀ W X v + Xᵀ W (∂X/∂ψ_d) v + Xᵀ diag(c·X_{ψ_d}β̂) X v + S_{ψ_d} v`.
///
/// The third (non-Gaussian) term is the part that landed under task #7 —
/// it must agree with the dense reference computed from
/// `materialize_first(axis)`. We build a tiny `ImplicitDesignPsiDerivative`
/// (n=4, n_knots=2, n_axes=1, no identifiability transform), assemble a
/// known X / W / S_ψ / c_x_psi_beta, and check `mul_vec(v)` against the
/// fully-dense formula above for several probe vectors v.
///
/// Also runs once with `c_x_psi_beta = None` to lock in the Gaussian
/// fast-path: the third term must drop out cleanly.
#[test]
pub(crate) fn implicit_hyper_operator_third_derivative_term_matches_dense_reference() {
    use gam_terms::basis::ImplicitDesignPsiDerivative;
    use std::sync::Arc;

    let n = 4usize;
    let n_knots = 2usize;
    let n_axes = 1usize;
    let p = n_knots; // no polynomial padding, no identifiability transform

    // Implicit operator: deliberately non-trivial radial scalars so the
    // resulting (∂X/∂ψ_0) is dense and not accidentally zero.
    // First-axis kernel value (no transform path) is `q_ij·s_b[axis] + c·phi_ij`
    // with `c = psi_scale_share = 0.0` — so the kernel is `q_ij · s_{0,ij}`.
    let phi_values = array![1.0, 0.5, 0.7, 0.9, 0.3, 0.4, 0.6, 0.8];
    let q_values = array![0.5, -0.2, 0.3, 0.1, -0.4, 0.2, 0.6, -0.1];
    let t_values = array![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    // axis_components is (n*n_knots, n_axes) row-major: rows = (i, j) pair.
    let axis_components = array![[0.7], [0.3], [-0.4], [0.5], [0.2], [-0.1], [0.6], [0.8]];
    let implicit = Arc::new(ImplicitDesignPsiDerivative::new(
        phi_values,
        q_values,
        t_values,
        axis_components,
        None,
        None,
        n,
        n_knots,
        0,
        n_axes,
    ));

    // Active-basis design X (n × p): chosen so Xᵀ X is well-conditioned.
    let x_data = array![[1.0, 0.30], [0.50, 1.20], [-0.20, 0.80], [0.90, -0.40],];
    let x_design = Arc::new(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(x_data.clone()),
    ));
    let w_diag = Arc::new(array![0.8, 1.2, 0.6, 1.5]);

    // S_psi (p × p): symmetric, dense.
    let s_psi = array![[0.40, 0.05], [0.05, 0.25]];

    // β̂ used to fold c · (∂X/∂ψ_0) β̂ into the per-row kernel.
    let beta_eval = array![0.30, -0.20];
    // c_array (length n) — the GLM third-derivative weight.
    let c_array = array![0.10, -0.05, 0.20, 0.15];

    // Reference dense (∂X/∂ψ_0).
    let dx_dpsi = implicit
        .materialize_first(0)
        .expect("materialize_first should succeed on tiny fixture");
    assert_eq!(dx_dpsi.shape(), &[n, p]);

    // c_x_psi_beta[i] = c[i] · (∂X/∂ψ_0 · β̂)[i].
    let dx_beta = dx_dpsi.dot(&beta_eval);
    let c_x_psi_beta_dense = &c_array * &dx_beta;
    let c_x_psi_beta = Some(Arc::new(c_x_psi_beta_dense.clone()));

    let op = ImplicitHyperOperator {
        implicit_deriv: Arc::clone(&implicit),
        axis: 0,
        x_design: Arc::clone(&x_design),
        w_diag: gam_linalg::matrix::SignedWeightsArc::from_arc(Arc::clone(&w_diag)),
        s_psi: s_psi.clone(),
        p,
        coefficient_map: Arc::new(Array2::<f64>::eye(p)),
        c_x_psi_beta,
    };

    let probes = [
        array![1.0, 0.0],
        array![0.0, 1.0],
        array![0.7, -0.4],
        array![-0.25, 1.10],
    ];
    for (k, v) in probes.iter().enumerate() {
        // Analytic dense reference.
        //   t1 = (∂X/∂ψ_0)ᵀ · diag(W) · X · v
        //   t2 = Xᵀ · diag(W) · (∂X/∂ψ_0) · v
        //   t3 = Xᵀ · diag(c_x_psi_beta) · X · v
        //   t4 = S_psi · v
        let xv = x_data.dot(v);
        let dxv = dx_dpsi.dot(v);
        let w_xv = &*w_diag * &xv;
        let w_dxv = &*w_diag * &dxv;
        let t1 = dx_dpsi.t().dot(&w_xv);
        let t2 = x_data.t().dot(&w_dxv);
        let weighted = &c_x_psi_beta_dense * &xv;
        let t3 = x_data.t().dot(&weighted);
        let t4 = s_psi.dot(v);
        let want = &t1 + &t2 + &t3 + &t4;

        let got = op.mul_vec(v);
        assert_eq!(got.len(), p);
        for i in 0..p {
            let tol = 1e-12 * want[i].abs().max(1.0) + 1e-12;
            assert!(
                (want[i] - got[i]).abs() <= tol,
                "B_d·v mismatch at probe {k}, comp {i}: want={:.6e}, got={:.6e}",
                want[i],
                got[i],
            );
        }
    }

    // Gaussian path: c_x_psi_beta = None must drop the third term cleanly.
    let op_gauss = ImplicitHyperOperator {
        implicit_deriv: Arc::clone(&implicit),
        axis: 0,
        x_design,
        w_diag: gam_linalg::matrix::SignedWeightsArc::from_arc(Arc::clone(&w_diag)),
        s_psi: s_psi.clone(),
        p,
        coefficient_map: Arc::new(Array2::<f64>::eye(p)),
        c_x_psi_beta: None,
    };
    let v = array![0.7, -0.4];
    let xv = x_data.dot(&v);
    let dxv = dx_dpsi.dot(&v);
    let w_xv = &*w_diag * &xv;
    let w_dxv = &*w_diag * &dxv;
    let want = &dx_dpsi.t().dot(&w_xv) + &x_data.t().dot(&w_dxv) + &s_psi.dot(&v);
    let got = op_gauss.mul_vec(&v);
    for i in 0..p {
        let tol = 1e-12 * want[i].abs().max(1.0) + 1e-12;
        assert!(
            (want[i] - got[i]).abs() <= tol,
            "Gaussian B_d·v mismatch at comp {i}: want={:.6e}, got={:.6e}",
            want[i],
            got[i],
        );
    }
}

/// Centered finite-difference check on the third-derivative term in
/// isolation: at fixed (X, W, S_ψ, β̂) the term `Xᵀ diag(c · X_ψ β̂) X v` is
/// linear in `v`, so the *correctness* check is a comparison against the
/// analytic action. To exercise the FD route the spec asks for, we
/// finite-difference along v using the operator's `mul_vec` and confirm
/// the operator is exactly the linear map encoded by its kernel — i.e. the
/// difference quotient `(op.mul_vec(v + ε e_j) − op.mul_vec(v − ε e_j))/(2ε)`
/// equals the j-th column of `Xᵀ diag(c_x_psi_beta) X` at any v.
#[test]
pub(crate) fn implicit_hyper_operator_third_derivative_term_centered_fd_matches_jacobian_column() {
    use gam_terms::basis::ImplicitDesignPsiDerivative;
    use std::sync::Arc;

    let n = 5usize;
    let n_knots = 3usize;
    let n_axes = 1usize;
    let p = n_knots;

    let phi_values = Array1::from_vec((0..n * n_knots).map(|k| 0.1 + 0.05 * (k as f64)).collect());
    let q_values = Array1::from_vec((0..n * n_knots).map(|k| -0.2 + 0.07 * (k as f64)).collect());
    let t_values = Array1::zeros(n * n_knots);
    let axis_components = Array2::from_shape_vec(
        (n * n_knots, n_axes),
        (0..n * n_knots).map(|k| 0.3 + 0.04 * (k as f64)).collect(),
    )
    .unwrap();
    let implicit = Arc::new(ImplicitDesignPsiDerivative::new(
        phi_values,
        q_values,
        t_values,
        axis_components,
        None,
        None,
        n,
        n_knots,
        0,
        n_axes,
    ));

    let x_data = array![
        [1.0, 0.4, -0.2],
        [0.5, 1.1, 0.3],
        [-0.3, 0.9, 0.6],
        [0.8, -0.5, 1.2],
        [0.2, 0.7, -0.4],
    ];
    let x_design = Arc::new(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(x_data.clone()),
    ));
    let w_diag = Arc::new(array![1.0, 0.7, 1.3, 0.9, 1.1]);
    let s_psi = Array2::<f64>::eye(p) * 0.05;

    let beta_eval = array![0.20, -0.10, 0.30];
    let c_array = array![0.15, -0.08, 0.22, 0.05, -0.12];
    let dx_dpsi = implicit.materialize_first(0).expect("materialize_first");
    let dx_beta = dx_dpsi.dot(&beta_eval);
    let c_x_psi_beta_dense = &c_array * &dx_beta;

    let op = ImplicitHyperOperator {
        implicit_deriv: Arc::clone(&implicit),
        axis: 0,
        x_design,
        w_diag: gam_linalg::matrix::SignedWeightsArc::from_arc(w_diag),
        s_psi,
        p,
        coefficient_map: Arc::new(Array2::<f64>::eye(p)),
        c_x_psi_beta: Some(Arc::new(c_x_psi_beta_dense.clone())),
    };

    // Dense Jacobian column j: B_d e_j.
    let v_base = array![0.10, -0.05, 0.20];
    let eps = 1e-6;
    for j in 0..p {
        let mut e_j = Array1::<f64>::zeros(p);
        e_j[j] = 1.0;
        // Centered FD on mul_vec along e_j gives B_d e_j (operator is linear in v).
        let mut v_plus = v_base.clone();
        v_plus[j] += eps;
        let mut v_minus = v_base.clone();
        v_minus[j] -= eps;
        let fd = (&op.mul_vec(&v_plus) - &op.mul_vec(&v_minus)).mapv(|x| x / (2.0 * eps));
        let analytic = op.mul_vec(&e_j);
        for i in 0..p {
            let tol = 1e-7 * analytic[i].abs().max(1.0) + 1e-7;
            assert!(
                (analytic[i] - fd[i]).abs() <= tol,
                "FD col {j} mismatch at row {i}: analytic={:.6e}, fd={:.6e}",
                analytic[i],
                fd[i],
            );
        }
    }
}

#[test]
pub(crate) fn test_pseudoinverse_scalar() {
    let mut g = Array2::<f64>::zeros((1, 1));
    g[[0, 0]] = 4.0;
    let v = Array1::from_vec(vec![8.0]);
    let result = pseudoinverse_times_vec(&g, v.as_slice().expect("contiguous test vector"))
        .expect("pseudoinverse");
    assert!((result[0] - 2.0).abs() < 1e-12);
}

// ------------------------------------------------------------------------
// Numerical proof of the outer-ρ projected-kernel REML gradient bug
// (runtime.rs:5465-5481).
//
// Hypothesis: when `hessian_logdet_correction ≠ 0` (cost uses projected
// logdet `log|U_S^T H U_S|_+`) but the gradient computation uses the
// full-space kernel `G_ε(H)` instead of `U_S (U_S^T H U_S)⁻¹ U_S^T`, the
// third-derivative correction `D_β H[v_k] = X' diag(c ⊙ X v_k) X` leaks
// onto null(S) and produces a spurious O(λ_k) outer-gradient term at
// large λ_k.
//
// Method: Option B (synthetic). Build a Gaussian fixture where β̂(ρ) is
// exact (so FD of `reml_laml_evaluate` returns the true gradient of the
// projected REML cost). Inject a non-zero `c_array` via
// `SinglePredictorGlmDerivatives` — this is a "lie" about the family
// (the cost is Gaussian so the actual `dH/dρ` has no third-deriv term),
// but it lets the analytic gradient path see a `D_β H[v_k]` that is
// structurally identical to the survival_location_scale leak. FD does
// NOT see the lie (cost only uses β/H/log-lik/penalty). Projected and
// unprojected analytic gradients DO see it; the projected kernel kills
// the null-space part exactly, so it matches FD.
// ------------------------------------------------------------------------
pub(crate) fn build_leak_proof_solution(
    rho: &[f64],
    x: &Array2<f64>,
    s1: &Array2<f64>,
    s2: &Array2<f64>,
    xty: &Array1<f64>,
    yty: f64,
    c_array: Array1<f64>,
    use_projected_kernel: bool,
) -> InnerSolution<'static> {
    let p = x.ncols();
    let n = x.nrows();
    assert_eq!(rho.len(), 2);
    let lambdas: Vec<f64> = rho.iter().map(|r| r.exp()).collect();

    let xtx = gam_linalg::faer_ndarray::fast_atb(x, x);
    let mut s_lambda = Array2::<f64>::zeros((p, p));
    s_lambda.scaled_add(lambdas[0], s1);
    s_lambda.scaled_add(lambdas[1], s2);

    let mut h = xtx.clone();
    h += &s_lambda;

    let hop = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let beta = hop.solve(xty);
    let deviance = yty - 2.0 * beta.dot(xty) + beta.dot(&xtx.dot(&beta));
    let log_lik = -0.5 * deviance;
    let penalty_quad = beta.dot(&s_lambda.dot(&beta));

    // Penalty logdet & first derivatives (rank = 2; both penalties have
    // rank-1 supports that don't overlap, so log|S_λ|_+ = ln λ₁ + ln λ₂).
    let (s_eigs, _) = s_lambda.eigh(faer::Side::Lower).unwrap();
    let threshold = positive_eigenvalue_threshold(s_eigs.as_slice().unwrap());
    let log_det_s = exact_pseudo_logdet(s_eigs.as_slice().unwrap(), threshold);

    let eps_det = 1e-7;
    let mut det1 = Array1::zeros(2);
    for k in 0..2 {
        let mut rp = rho.to_vec();
        rp[k] += eps_det;
        let lp: Vec<f64> = rp.iter().map(|r| r.exp()).collect();
        let mut sp = Array2::<f64>::zeros((p, p));
        sp.scaled_add(lp[0], s1);
        sp.scaled_add(lp[1], s2);
        let (ev_p, _) = sp.eigh(faer::Side::Lower).unwrap();
        let thp = positive_eigenvalue_threshold(ev_p.as_slice().unwrap());
        let ld_p = exact_pseudo_logdet(ev_p.as_slice().unwrap(), thp);

        let mut rm = rho.to_vec();
        rm[k] -= eps_det;
        let lm: Vec<f64> = rm.iter().map(|r| r.exp()).collect();
        let mut sm = Array2::<f64>::zeros((p, p));
        sm.scaled_add(lm[0], s1);
        sm.scaled_add(lm[1], s2);
        let (ev_m, _) = sm.eigh(faer::Side::Lower).unwrap();
        let thm = positive_eigenvalue_threshold(ev_m.as_slice().unwrap());
        let ld_m = exact_pseudo_logdet(ev_m.as_slice().unwrap(), thm);

        det1[k] = (ld_p - ld_m) / (2.0 * eps_det);
    }

    // Build projection U_S onto range(S_λ) (rank 2 here: cols 1 and 2 of X).
    // Use eigendecomposition of S_λ and keep eigenvectors with eigenvalue > tol.
    let (s_full_eigs, s_full_vecs) = s_lambda.eigh(faer::Side::Lower).unwrap();
    let s_thresh = positive_eigenvalue_threshold(s_full_eigs.as_slice().unwrap());
    let active: Vec<usize> = s_full_eigs
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > s_thresh)
        .map(|(i, _)| i)
        .collect();
    let r_rank = active.len();
    let mut u_s = Array2::<f64>::zeros((p, r_rank));
    for (j, &idx) in active.iter().enumerate() {
        for i in 0..p {
            u_s[[i, j]] = s_full_vecs[[i, idx]];
        }
    }
    // H_proj = U_Sᵀ H U_S; invert it.
    let h_proj = u_s.t().dot(&h).dot(&u_s);
    let (hp_eigs, hp_vecs) = h_proj.eigh(faer::Side::Lower).unwrap();
    let mut h_proj_inv = Array2::<f64>::zeros((r_rank, r_rank));
    for i in 0..r_rank {
        for j in 0..r_rank {
            let mut acc = 0.0;
            for k_idx in 0..r_rank {
                acc += hp_vecs[[i, k_idx]] * hp_vecs[[j, k_idx]] / hp_eigs[k_idx];
            }
            h_proj_inv[[i, j]] = acc;
        }
    }
    let log_det_h_proj: f64 = hp_eigs.iter().map(|v| v.ln()).sum();
    let log_det_h_full = hop.logdet();
    let hessian_logdet_correction = log_det_h_proj - log_det_h_full;

    let deriv_provider = SinglePredictorGlmDerivatives {
        c_array,
        d_array: None,
        hessian_weights: Array1::ones(n),
        x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x.clone())),
    };

    let r1 = penalty_matrix_root(s1).unwrap();
    let r2 = penalty_matrix_root(s2).unwrap();

    let penalty_subspace_trace = if use_projected_kernel {
        Some(Arc::new(PenaltySubspaceTrace {
            dropped_basis: Array2::zeros((u_s.nrows(), 0)),
            dropped_eigenvalues: Array1::zeros(0),
            u_s,
            h_proj_inverse: h_proj_inv,
            logdet_correction: 0.0,
        }))
    } else {
        None
    };

    InnerSolution {
        cone_normalizer: None,
        log_likelihood: log_lik,
        penalty_quadratic: penalty_quad,
        hessian_op: Arc::new(hop),
        mode_response_op: None,
        beta,
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(r1),
            PenaltyCoordinate::from_dense_root(r2),
        ],
        penalty_logdet: PenaltyLogdetDerivs {
            value: log_det_s,
            first: det1,
            second: None,
        },
        deriv_provider: Box::new(deriv_provider),
        firth: None,
        hessian_logdet_correction,
        penalty_subspace_trace,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: n,
        nullspace_dim: (p - r_rank) as f64,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    }
}

/// Numerical proof: at large λ_j, the unprojected-kernel REML gradient
/// disagrees with finite-difference of the projected-logdet cost by a
/// margin that grows with λ_j, while the projected-kernel gradient
/// matches FD to floating-point tolerance.
#[test]
pub(crate) fn proof_outer_rho_projected_kernel_fixes_leak() {
    let n = 100;
    let p = 3;
    // Design: intercept + two "spline-like" columns. Intercept is in null(S₁) ∩ null(S₂).
    let mut x = Array2::<f64>::zeros((n, p));
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        x[[i, 0]] = 1.0; // intercept
        x[[i, 1]] = (2.0 * std::f64::consts::PI * t).sin();
        x[[i, 2]] = (t - 0.5) * (t - 0.3);
    }
    // S₁ penalizes column 1, S₂ penalizes column 2. Both have null space ⊇ {e_0}.
    let mut s1 = Array2::<f64>::zeros((p, p));
    s1[[1, 1]] = 1.0;
    let mut s2 = Array2::<f64>::zeros((p, p));
    s2[[2, 2]] = 1.0;

    // Some synthetic response — y = X β_true + noise (deterministic).
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        y[i] = 0.7 + 0.4 * (2.0 * std::f64::consts::PI * t).sin() + 0.1 * ((i as f64) * 0.7).cos();
    }
    let xty = gam_linalg::faer_ndarray::fast_atb(&x, &y.clone().insert_axis(ndarray::Axis(1)))
        .column(0)
        .to_owned();
    let yty = y.dot(&y);

    // c_array: a non-trivial vector — the "third-derivative weight surface".
    // Chosen to have non-zero mean (so it projects onto the intercept direction),
    // making the leak large.
    let c_array = Array1::from_shape_fn(n, |i| {
        0.3 + 0.5 * ((i as f64) * 0.11).sin() + 0.2 * ((i as f64) * 0.27).cos()
    });

    // Runaway scenario: ρ = [0.0, 12.0] → λ ≈ [1, 1.6e5]. Big enough that
    // λ_2 dominates H and the leak is highly visible, but not so big that
    // FD on the projected-logdet cost (cost ~ ½ ln λ_2) loses precision —
    // at ρ_2 ≳ 17 the FD denominator gets within ~1e-8 of the cost itself
    // and catastrophic cancellation makes FD unreliable as a reference.
    let rho = vec![0.0_f64, 12.0_f64];

    // --- (a) FD of projected-logdet cost via reml_laml_evaluate value-only ---
    let delta = 1e-4;
    let mut fd_grad = [0.0_f64; 2];
    for j in 0..2 {
        let mut rp = rho.clone();
        rp[j] += delta;
        let sp = build_leak_proof_solution(&rp, &x, &s1, &s2, &xty, yty, c_array.clone(), true);
        let cost_p = reml_laml_evaluate(&sp, &rp, EvalMode::ValueOnly, None)
            .unwrap()
            .cost;

        let mut rm = rho.clone();
        rm[j] -= delta;
        let sm = build_leak_proof_solution(&rm, &x, &s1, &s2, &xty, yty, c_array.clone(), true);
        let cost_m = reml_laml_evaluate(&sm, &rm, EvalMode::ValueOnly, None)
            .unwrap()
            .cost;

        fd_grad[j] = (cost_p - cost_m) / (2.0 * delta);
    }

    // --- (b) Analytic gradient WITHOUT projected kernel (pre-v0.3.31 bug) ---
    let sol_unproj =
        build_leak_proof_solution(&rho, &x, &s1, &s2, &xty, yty, c_array.clone(), false);
    let g_unproj = reml_laml_evaluate(&sol_unproj, &rho, EvalMode::ValueAndGradient, None)
        .unwrap()
        .gradient
        .unwrap();

    // --- (c) Analytic gradient WITH projected kernel (v0.3.31 fix) ---
    let sol_proj = build_leak_proof_solution(&rho, &x, &s1, &s2, &xty, yty, c_array.clone(), true);
    let g_proj = reml_laml_evaluate(&sol_proj, &rho, EvalMode::ValueAndGradient, None)
        .unwrap()
        .gradient
        .unwrap();

    eprintln!(
        "=== Outer-ρ gradient at runaway ρ = {:?} (λ = {:?}) ===",
        rho,
        rho.iter().map(|r| r.exp()).collect::<Vec<_>>()
    );
    for j in 0..2 {
        eprintln!(
            "  coord {}: FD={:+.6e}   unprojected_analytic={:+.6e}   projected_analytic={:+.6e}",
            j, fd_grad[j], g_unproj[j], g_proj[j]
        );
        let rel_proj = (g_proj[j] - fd_grad[j]).abs() / fd_grad[j].abs().max(1e-12);
        let rel_unproj = (g_unproj[j] - fd_grad[j]).abs() / fd_grad[j].abs().max(1e-12);
        eprintln!(
            "           |projected − FD|/|FD| = {:.3e}   |unprojected − FD|/|FD| = {:.3e}",
            rel_proj, rel_unproj
        );
    }

    // --- Sweep λ_2 to check scaling ---
    eprintln!("=== Sweep λ_2 (coord 1) — unprojected analytic vs FD ===");
    for &rho2 in &[6.0_f64, 9.0, 12.0, 15.0, 18.0, 20.0] {
        let r = vec![0.0_f64, rho2];
        let fd1 = {
            let mut rp = r.clone();
            rp[1] += delta;
            let sp = build_leak_proof_solution(&rp, &x, &s1, &s2, &xty, yty, c_array.clone(), true);
            let cp = reml_laml_evaluate(&sp, &rp, EvalMode::ValueOnly, None)
                .unwrap()
                .cost;
            let mut rm = r.clone();
            rm[1] -= delta;
            let sm = build_leak_proof_solution(&rm, &x, &s1, &s2, &xty, yty, c_array.clone(), true);
            let cm = reml_laml_evaluate(&sm, &rm, EvalMode::ValueOnly, None)
                .unwrap()
                .cost;
            (cp - cm) / (2.0 * delta)
        };
        let su = build_leak_proof_solution(&r, &x, &s1, &s2, &xty, yty, c_array.clone(), false);
        let gu = reml_laml_evaluate(&su, &r, EvalMode::ValueAndGradient, None)
            .unwrap()
            .gradient
            .unwrap();
        let sp = build_leak_proof_solution(&r, &x, &s1, &s2, &xty, yty, c_array.clone(), true);
        let gp = reml_laml_evaluate(&sp, &r, EvalMode::ValueAndGradient, None)
            .unwrap()
            .gradient
            .unwrap();
        let leak = gu[1] - fd1;
        eprintln!(
            "  ρ_2={:5.1} λ_2={:+.3e}  FD={:+.6e}  unproj={:+.6e}  proj={:+.6e}  leak(unproj−FD)={:+.6e}",
            rho2,
            rho2.exp(),
            fd1,
            gu[1],
            gp[1],
            leak
        );
    }

    // --- Assertions (per task spec) ---
    // At the runaway coordinate (j = 1):
    let j = 1;
    let rel_proj = (g_proj[j] - fd_grad[j]).abs() / fd_grad[j].abs().max(1e-12);
    let rel_unproj = (g_unproj[j] - fd_grad[j]).abs() / fd_grad[j].abs().max(1e-12);
    assert!(
        rel_proj < 1e-2,
        "projected gradient should match FD at runaway coord: \
             FD={:+.6e}, projected={:+.6e}, rel={:.3e}",
        fd_grad[j],
        g_proj[j],
        rel_proj
    );
    assert!(
        rel_unproj > 0.5,
        "unprojected gradient should DISAGREE with FD at runaway coord: \
             FD={:+.6e}, unprojected={:+.6e}, rel={:.3e}",
        fd_grad[j],
        g_unproj[j],
        rel_unproj
    );
}

// ═══════════════════════════════════════════════════════════════════════
//  Implicit-function-theorem (IFT) correction: math validation
// ═══════════════════════════════════════════════════════════════════════
//
// Builds a Gaussian REML problem where the inner KKT condition can be
// solved in closed form, then deliberately perturbs β̂ away from β*.
// Verifies the math derived in `reml_laml_evaluate`:
//
//   r = 0  ⇒  IFT correction = 0  ⇒  cost+gradient unchanged.
//   r ≠ 0  ⇒  envelope formula mismatches FD by O(‖r‖·‖v_k‖);
//            IFT-corrected formula matches FD to higher order.

/// Build a Gaussian InnerSolution at an *arbitrary* β̂ (not necessarily
/// the inner optimum), recomputing log_likelihood, penalty_quadratic,
/// and the KKT residual r = S(λ)β̂ − ∇ℓ(β̂) consistently.
pub(crate) fn build_gaussian_solution_at_beta(
    rho: &[f64],
    beta_hat: Array1<f64>,
    attach_residual: bool,
) -> InnerSolution<'_> {
    let p = 3usize;
    let n = 50usize;
    let xtx = array![[10.0, 2.0, 1.0], [2.0, 8.0, 0.5], [1.0, 0.5, 6.0]];
    let s1 = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let s2 = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let xty = array![5.0, 3.0, 2.0];
    let yty = 20.0;
    let lambdas: Vec<f64> = rho.iter().map(|&r| r.exp()).collect();

    let mut h = xtx.clone();
    h.scaled_add(lambdas[0], &s1);
    h.scaled_add(lambdas[1], &s2);
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();

    let penalty_quad = lambdas[0] * beta_hat.dot(&s1.dot(&beta_hat))
        + lambdas[1] * beta_hat.dot(&s2.dot(&beta_hat));
    let deviance = yty - 2.0 * beta_hat.dot(&xty) + beta_hat.dot(&xtx.dot(&beta_hat));
    let log_likelihood = -0.5 * deviance;

    // KKT residual r = S(λ)β̂ − ∇ℓ(β̂).  For Gaussian:
    //   ℓ(β) = −½(yᵀy − 2 βᵀX'y + βᵀX'Xβ),   ∇ℓ(β) = X'y − X'Xβ.
    // ⇒ r = (λ₁S₁+λ₂S₂)β̂ − (X'y − X'Xβ̂) = Hβ̂ − X'y.
    // At β* = H⁻¹X'y this is identically zero.
    let kkt_residual = if attach_residual {
        Some(ProjectedKktResidual::from_active_projected(
            &h.dot(&beta_hat) - &xty,
        ))
    } else {
        None
    };

    let r1 = penalty_matrix_root(&s1).unwrap();
    let r2 = penalty_matrix_root(&s2).unwrap();

    let penalty_logdet = gaussian_penalty_logdet_fd(p, &s1, &s2, rho);

    InnerSolution {
        cone_normalizer: None,
        log_likelihood,
        penalty_quadratic: penalty_quad,
        hessian_op: Arc::new(op),
        mode_response_op: None,
        beta: beta_hat,
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(r1),
            PenaltyCoordinate::from_dense_root(r2),
        ],
        penalty_logdet,
        deriv_provider: Box::new(GaussianDerivatives),
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: n,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::ProfiledGaussian,
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual,
        active_constraints: None,
    }
}

#[test]
pub(crate) fn malformed_projected_kkt_residual_is_contract_error() {
    let rho: Vec<f64> = vec![1.0, -0.5];
    let beta_hat = array![0.1, -0.2, 0.3];
    let mut sol = build_gaussian_solution_at_beta(&rho, beta_hat, false);
    sol.dispersion = DispersionHandling::Fixed {
        phi: 1.0,
        include_logdet_h: true,
        include_logdet_s: true,
    };
    sol.kkt_residual = Some(ProjectedKktResidual::from_active_projected(array![
        0.0, 0.0
    ]));

    let err = match reml_laml_evaluate(&sol, &rho, EvalMode::ValueAndGradient, None) {
        Ok(_) => panic!("wrong-length projected KKT residual must be rejected"),
        Err(err) => err.to_string(),
    };
    assert!(
        err.contains("projected KKT residual length mismatch"),
        "unexpected error: {err}"
    );
}

/// At exact KKT (r = 0) the IFT correction is identically zero.
/// Attaching `Some(zeros)` must not perturb the envelope cost/gradient.
#[test]
pub(crate) fn ift_correction_vanishes_at_exact_kkt() {
    let rho: Vec<f64> = vec![1.0, -0.5];
    // Recompute exact β* = H⁻¹X'y at this ρ.
    let xtx = array![[10.0, 2.0, 1.0], [2.0, 8.0, 0.5], [1.0, 0.5, 6.0]];
    let s1 = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let s2 = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let xty = array![5.0, 3.0, 2.0];
    let lambdas: Vec<f64> = rho.iter().map(|&r| r.exp()).collect();
    let mut h = xtx.clone();
    h.scaled_add(lambdas[0], &s1);
    h.scaled_add(lambdas[1], &s2);
    let op_for_solve = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let beta_star = op_for_solve.solve(&xty);

    let sol_envelope = build_gaussian_solution_at_beta(&rho, beta_star.clone(), false);
    let grad_envelope = reml_laml_evaluate(&sol_envelope, &rho, EvalMode::ValueAndGradient, None)
        .unwrap()
        .gradient
        .unwrap();
    let cost_envelope = reml_laml_evaluate(&sol_envelope, &rho, EvalMode::ValueOnly, None)
        .unwrap()
        .cost;

    let sol_with_residual = build_gaussian_solution_at_beta(&rho, beta_star.clone(), true);
    let r_norm = sol_with_residual
        .kkt_residual
        .as_ref()
        .unwrap()
        .as_array()
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    assert!(
        r_norm < 1e-10,
        "residual at exact β* should be numerically zero, got ‖r‖∞ = {:.3e}",
        r_norm
    );

    let result_ift =
        reml_laml_evaluate(&sol_with_residual, &rho, EvalMode::ValueAndGradient, None).unwrap();
    let grad_ift = result_ift.gradient.unwrap();
    let cost_ift = result_ift.cost;

    assert_relative_eq!(
        cost_ift,
        cost_envelope,
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    for k in 0..rho.len() {
        assert_relative_eq!(
            grad_ift[k],
            grad_envelope[k],
            epsilon = 1e-10,
            max_relative = 1e-8
        );
    }
}

/// Regression test for issue #197, under the sign-aware projection #2615
/// corrected it to.
///
/// #197's defect is real and still guarded here: at a pinned ρ_k the envelope
/// block used to keep the trace term `½·tr(K·λ_k S_k)`, the penalty quadratic
/// `½·λ_k β'S_kβ` and `½·∂log|S|/∂ρ_k`, mixing a constrained `v_k = 0` with
/// unconstrained λ_k-active terms — so the envelope and IFT blocks disagreed
/// along a frozen axis.
///
/// What has changed is WHICH entries are projected. This test used to assert
/// that the component is `0.0` at an active upper bound regardless of sign.
/// That is not the KKT rule and #2615 measured what it costs: at an upper
/// bound the feasible directions are DECREASING ρ, so an entry with
/// `dV/dρ_k > 0` is feasible descent the search must be allowed to take, and
/// only a NEGATIVE entry (whose descent step `−g` leaves the box) is the
/// infeasible bound multiplier. Zeroing both made the box a one-way trap —
/// on the penguins multinomial all 24 coordinates pinned, `raw_g = 0.0` at
/// every one, the seed certified "stationary" at iteration 0, and the shipped
/// smoothing parameters equalled the effective-df-floor walls to the last bit,
/// i.e. the floor constant rather than REML was selecting λ.
///
/// So the contract is now two-sided, and BOTH sides are asserted:
///
///   * at an active upper bound, a NEGATIVE component is the infeasible
///     multiplier and must be projected to exactly `0.0`;
///   * at an active upper bound, a POSITIVE component is feasible descent and
///     must be PRESERVED — projecting it is the one-way trap.
///
/// Asserting only the first would pass under the very over-projection #2615
/// removed, which is why the second is here.
#[test]
pub(crate) fn rho_gradient_at_upper_bound_is_zero_envelope_and_ift_consistent_issue_197() {
    // Coord 0 pinned at the fixture's upper face, coord 1 free. The face is a
    // fixture choice: the projection rule under test holds at any recorded face.
    const FIXTURE_FACE: f64 = 30.0;
    let rho: Vec<f64> = vec![FIXTURE_FACE, -0.5];

    // Use a β perturbed away from β* so that the with-residual path
    // exercises a non-zero IFT correction on the free coordinate, but
    // the active coord must still come out exactly 0.
    let beta_hat = array![0.7, -0.4, 0.2];

    // The mask freezes only on a model upper face recorded for this θ
    // (#2902 row 8), so the fixture declares the face its pinned coordinate
    // sits on, as the outer engine does before every evaluation.
    crate::estimate::reml::outer_eval::record_current_outer_theta_for_ift(
        &ndarray::Array1::from_vec(rho.clone()),
    );
    crate::estimate::reml::outer_eval::record_current_outer_rho_model_upper_bounds_for_ift(
        &ndarray::Array1::from_elem(rho.len(), FIXTURE_FACE),
    );

    // Envelope path (no residual attached).
    let sol_envelope = build_gaussian_solution_at_beta(&rho, beta_hat.clone(), false);
    let result_env =
        reml_laml_evaluate(&sol_envelope, &rho, EvalMode::ValueAndGradient, None).unwrap();
    let grad_env = result_env.gradient.unwrap();
    // This fixture's component at the pinned coordinate is POSITIVE, so it is
    // feasible descent (decreasing ρ lowers the cost) and the projection must
    // leave it alone. Preserving it is the #2615 half of the contract.
    assert!(
        grad_env[0] > 0.0,
        "this fixture is built so the pinned coordinate carries FEASIBLE \
         descent (a positive component at an upper bound); if it is no longer \
         positive the fixture no longer exercises the rule it is here to \
         test: got {:+.6e}",
        grad_env[0]
    );

    // IFT path (with KKT residual at perturbed β̂).
    let sol_with_residual = build_gaussian_solution_at_beta(&rho, beta_hat, true);
    let result_ift =
        reml_laml_evaluate(&sol_with_residual, &rho, EvalMode::ValueAndGradient, None).unwrap();
    let grad_ift = result_ift.gradient.unwrap();
    // #197's own property, which survives the #2615 correction unchanged: the
    // envelope block and the IFT-correction block must report the SAME thing
    // along the pinned axis. It was their disagreement that #197 was filed
    // about, and it is testable without pinning either to a constant.
    assert_relative_eq!(
        grad_ift[0],
        grad_env[0],
        epsilon = 1e-10,
        max_relative = 1e-8
    );

    // Free coordinate must remain non-zero — otherwise the test would
    // trivially pass by zeroing everything. (Tolerance is loose; the
    // point is the active-mask doesn't accidentally freeze coord 1.)
    assert!(
        grad_env[1].abs() > 1e-8,
        "free-coord envelope gradient should be non-trivial: got {:+.6e}",
        grad_env[1]
    );
    assert!(
        grad_ift[1].abs() > 1e-8,
        "free-coord IFT-corrected gradient should be non-trivial: got {:+.6e}",
        grad_ift[1]
    );

    // The other half of the rule: at the LOWER bound the feasible directions
    // are INCREASING ρ, so a positive entry there is the infeasible multiplier
    // and must be projected to exactly 0.0. Pinning coordinate 0 at the lower
    // face −FIXTURE_FACE with the same fixture flips which sign is infeasible, so
    // this exercises the projection branch rather than the preservation branch.
    let rho_low: Vec<f64> = vec![-FIXTURE_FACE, -0.5];
    let sol_low = build_gaussian_solution_at_beta(&rho_low, array![0.7, -0.4, 0.2], false);
    let grad_low = reml_laml_evaluate(&sol_low, &rho_low, EvalMode::ValueAndGradient, None)
        .unwrap()
        .gradient
        .unwrap();
    assert!(
        grad_low[0] <= 0.0,
        "at an active LOWER bound the infeasible multiplier is the POSITIVE \
         entry and must be projected to 0.0, so no positive component may \
         survive there (#197 under the #2615 rule); got {:+.6e}",
        grad_low[0]
    );
}

/// With β̂ perturbed off β* and the matching r attached, the IFT-corrected
/// gradient must match a re-solved FD reference much better than the
/// uncorrected envelope formula evaluated at the perturbed β̂.
#[test]
pub(crate) fn ift_correction_recovers_fd_at_perturbed_beta() {
    let rho: Vec<f64> = vec![0.5, 0.3];

    // Re-solve for exact β* at ρ.
    let xtx = array![[10.0, 2.0, 1.0], [2.0, 8.0, 0.5], [1.0, 0.5, 6.0]];
    let s1 = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let s2 = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let xty = array![5.0, 3.0, 2.0];
    let lambdas: Vec<f64> = rho.iter().map(|&r| r.exp()).collect();
    let mut h = xtx.clone();
    h.scaled_add(lambdas[0], &s1);
    h.scaled_add(lambdas[1], &s2);
    let op_for_solve = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let beta_star = op_for_solve.solve(&xty);

    // Use Fixed-dispersion V = -ℓ + ½βᵀSβ + ½(log|H| − log|S|_+).
    // This is the parameterisation under which the IFT correction is
    // exact (∂V/∂β = r, no `denom/dp` chain factor as in the profiled
    // Gaussian path).  Matches the production survival-marginal-slope
    // path that the large-scale failure exercises.
    fn to_fixed<'a>(mut sol: InnerSolution<'a>) -> InnerSolution<'a> {
        sol.dispersion = DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        };
        sol
    }

    // FD reference: evaluate at re-solved β*(ρ±ε), which is what an
    // ideal inner solver would deliver.  Use ValueOnly to avoid the
    // recursive gradient path.
    let fd_eps = 1e-5;
    let mut fd_grad = Array1::<f64>::zeros(rho.len());
    for k in 0..rho.len() {
        let mut rho_plus = rho.clone();
        rho_plus[k] += fd_eps;
        let mut h_plus = xtx.clone();
        let lambdas_plus: Vec<f64> = rho_plus.iter().map(|&r| r.exp()).collect();
        h_plus.scaled_add(lambdas_plus[0], &s1);
        h_plus.scaled_add(lambdas_plus[1], &s2);
        let beta_star_plus = DenseSpectralOperator::from_symmetric(&h_plus)
            .unwrap()
            .solve(&xty);
        let sol_plus = to_fixed(build_gaussian_solution_at_beta(
            &rho_plus,
            beta_star_plus,
            false,
        ));
        let cost_plus = reml_laml_evaluate(&sol_plus, &rho_plus, EvalMode::ValueOnly, None)
            .unwrap()
            .cost;

        let mut rho_minus = rho.clone();
        rho_minus[k] -= fd_eps;
        let mut h_minus = xtx.clone();
        let lambdas_minus: Vec<f64> = rho_minus.iter().map(|&r| r.exp()).collect();
        h_minus.scaled_add(lambdas_minus[0], &s1);
        h_minus.scaled_add(lambdas_minus[1], &s2);
        let beta_star_minus = DenseSpectralOperator::from_symmetric(&h_minus)
            .unwrap()
            .solve(&xty);
        let sol_minus = to_fixed(build_gaussian_solution_at_beta(
            &rho_minus,
            beta_star_minus,
            false,
        ));
        let cost_minus = reml_laml_evaluate(&sol_minus, &rho_minus, EvalMode::ValueOnly, None)
            .unwrap()
            .cost;

        fd_grad[k] = (cost_plus - cost_minus) / (2.0 * fd_eps);
    }

    // Perturb β̂ off β* — small enough that linear IFT recovers cleanly.
    let perturb = Array1::from_vec(vec![0.02, -0.015, 0.025]);
    let beta_hat = &beta_star + &perturb;

    let sol_envelope = to_fixed(build_gaussian_solution_at_beta(
        &rho,
        beta_hat.clone(),
        false,
    ));
    let grad_envelope = reml_laml_evaluate(&sol_envelope, &rho, EvalMode::ValueAndGradient, None)
        .unwrap()
        .gradient
        .unwrap();

    let sol_ift = to_fixed(build_gaussian_solution_at_beta(
        &rho,
        beta_hat.clone(),
        true,
    ));
    let r_norm = sol_ift
        .kkt_residual
        .as_ref()
        .unwrap()
        .as_array()
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    assert!(
        r_norm > 1e-3,
        "perturbed β̂ should produce a non-trivial residual, got ‖r‖∞ = {:.3e}",
        r_norm
    );
    let grad_ift = reml_laml_evaluate(&sol_ift, &rho, EvalMode::ValueAndGradient, None)
        .unwrap()
        .gradient
        .unwrap();

    // IFT correction must shrink the gradient error meaningfully on at
    // least one coordinate, and never blow it up on any.
    let mut at_least_one_improved = false;
    for k in 0..rho.len() {
        let err_envelope = (grad_envelope[k] - fd_grad[k]).abs();
        let err_ift = (grad_ift[k] - fd_grad[k]).abs();
        assert!(
            err_ift <= err_envelope * 1.05 + 1e-9,
            "IFT correction must not enlarge gradient error: coord={} envelope_err={:.3e} \
                 ift_err={:.3e} FD={:.6e}",
            k,
            err_envelope,
            err_ift,
            fd_grad[k]
        );
        if err_ift < err_envelope * 0.5 && err_envelope > 1e-6 {
            at_least_one_improved = true;
        }
    }
    assert!(
        at_least_one_improved,
        "IFT correction should improve gradient accuracy on at least one coord: \
             envelope=[{:.3e}, {:.3e}] ift=[{:.3e}, {:.3e}] fd=[{:.3e}, {:.3e}]",
        (grad_envelope[0] - fd_grad[0]).abs(),
        (grad_envelope[1] - fd_grad[1]).abs(),
        (grad_ift[0] - fd_grad[0]).abs(),
        (grad_ift[1] - fd_grad[1]).abs(),
        fd_grad[0],
        fd_grad[1],
    );
}

/// The analytic rho Hessian must differentiate the same KKT-residual
/// correction used by the value and gradient. This is the minimized
/// reproduction of the large-scale failure mode: an off-KKT inner mode with a
/// finite residual made the envelope Hessian inconsistent, so ARC chased a
/// curvature model for the wrong objective.
#[test]
pub(crate) fn ift_correction_recovers_fd_hessian_at_perturbed_beta() {
    let rho: Vec<f64> = vec![0.5, 0.3];
    let xtx = array![[10.0, 2.0, 1.0], [2.0, 8.0, 0.5], [1.0, 0.5, 6.0]];
    let s1 = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let s2 = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let xty = array![5.0, 3.0, 2.0];

    fn to_fixed<'a>(mut sol: InnerSolution<'a>) -> InnerSolution<'a> {
        sol.dispersion = DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        };
        sol
    }

    let solve_beta_star = |rho_eval: &[f64]| -> Array1<f64> {
        let lambdas_eval: Vec<f64> = rho_eval.iter().map(|&r| r.exp()).collect();
        let mut h = xtx.clone();
        h.scaled_add(lambdas_eval[0], &s1);
        h.scaled_add(lambdas_eval[1], &s2);
        DenseSpectralOperator::from_symmetric(&h)
            .unwrap()
            .solve(&xty)
    };
    let exact_profile_cost = |rho_eval: &[f64]| -> f64 {
        let beta_star = solve_beta_star(rho_eval);
        let sol = to_fixed(build_gaussian_solution_at_beta(rho_eval, beta_star, false));
        reml_laml_evaluate(&sol, rho_eval, EvalMode::ValueOnly, None)
            .unwrap()
            .cost
    };

    let fd_eps = 2e-4;
    let mut fd_hessian = Array2::<f64>::zeros((rho.len(), rho.len()));
    let center_cost = exact_profile_cost(&rho);
    for i in 0..rho.len() {
        for j in i..rho.len() {
            let value = if i == j {
                let mut rho_plus = rho.clone();
                rho_plus[i] += fd_eps;
                let mut rho_minus = rho.clone();
                rho_minus[i] -= fd_eps;
                (exact_profile_cost(&rho_plus) - 2.0 * center_cost + exact_profile_cost(&rho_minus))
                    / (fd_eps * fd_eps)
            } else {
                let mut pp = rho.clone();
                pp[i] += fd_eps;
                pp[j] += fd_eps;
                let mut pm = rho.clone();
                pm[i] += fd_eps;
                pm[j] -= fd_eps;
                let mut mp = rho.clone();
                mp[i] -= fd_eps;
                mp[j] += fd_eps;
                let mut mm = rho.clone();
                mm[i] -= fd_eps;
                mm[j] -= fd_eps;
                (exact_profile_cost(&pp) - exact_profile_cost(&pm) - exact_profile_cost(&mp)
                    + exact_profile_cost(&mm))
                    / (4.0 * fd_eps * fd_eps)
            };
            fd_hessian[[i, j]] = value;
            if i != j {
                fd_hessian[[j, i]] = value;
            }
        }
    }

    let beta_star = solve_beta_star(&rho);
    let beta_hat = &beta_star + &Array1::from_vec(vec![0.02, -0.015, 0.025]);
    let sol_envelope = to_fixed(build_gaussian_solution_at_beta(
        &rho,
        beta_hat.clone(),
        false,
    ));
    let hessian_envelope =
        match reml_laml_evaluate(&sol_envelope, &rho, EvalMode::ValueGradientHessian, None)
            .unwrap()
            .hessian
        {
            gam_problem::HessianValue::Dense(hessian) => hessian,
            gam_problem::HessianValue::Operator(_) | gam_problem::HessianValue::Unavailable => {
                panic!("expected dense analytic Hessian")
            }
        };

    let sol_ift = to_fixed(build_gaussian_solution_at_beta(&rho, beta_hat, true));
    let hessian_ift = match reml_laml_evaluate(&sol_ift, &rho, EvalMode::ValueGradientHessian, None)
        .unwrap()
        .hessian
    {
        gam_problem::HessianValue::Dense(hessian) => hessian,
        gam_problem::HessianValue::Operator(_) | gam_problem::HessianValue::Unavailable => {
            panic!("expected dense analytic Hessian")
        }
    };

    let mut envelope_was_wrong = false;
    for i in 0..rho.len() {
        for j in 0..rho.len() {
            let envelope_err = (hessian_envelope[[i, j]] - fd_hessian[[i, j]]).abs();
            let ift_err = (hessian_ift[[i, j]] - fd_hessian[[i, j]]).abs();
            assert!(
                ift_err <= envelope_err * 0.25 + 2e-5,
                "IFT Hessian correction failed at ({}, {}): envelope={:.8e} ift={:.8e} \
                     fd={:.8e} envelope_err={:.3e} ift_err={:.3e}",
                i,
                j,
                hessian_envelope[[i, j]],
                hessian_ift[[i, j]],
                fd_hessian[[i, j]],
                envelope_err,
                ift_err
            );
            if envelope_err > 1e-4 && ift_err < envelope_err * 0.1 {
                envelope_was_wrong = true;
            }
        }
    }
    assert!(
        envelope_was_wrong,
        "test did not reproduce the Hessian bug: envelope={:?} ift={:?} fd={:?}",
        hessian_envelope, hessian_ift, fd_hessian
    );
}

#[test]
pub(crate) fn bug_hunt_penalty_matrix_root_reconstructs_with_effective_rank() {
    let s = ndarray::arr2(&[
        [2.0_f64, 1.0, 0.0, 0.0],
        [1.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 1e-14, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]);
    let l = penalty_matrix_root(&s)
        .expect("penalty matrix root should be computable for semidefinite inputs");
    // `penalty_matrix_root` returns the root `R` with shape `(rank, n)`
    // satisfying the codebase-wide convention `S = Rᵀ R` — this is the
    // identity that every downstream consumer relies on (e.g.
    // `PenaltyCoordinate::from_block_root` asserts `root.ncols() == n`
    // and `apply_root` computes `R β` to get the per-mode scores). The
    // previous test computed `R Rᵀ` instead, which for a non-full-rank
    // input is a `(rank × rank)` matrix that cannot even be subtracted
    // from the `(n × n)` `s` — so the test was failing on the shape
    // mismatch panic before it ever reached the assertion. Reconstruct
    // through the actual contract.
    let recon = l.t().dot(&l);
    let frob_s = s.iter().map(|x| x * x).sum::<f64>().sqrt();
    let frob_err = (&recon - &s).iter().map(|x| x * x).sum::<f64>().sqrt();
    let rel = frob_err / frob_s.max(1.0);
    assert!(
        rel < 1e-9,
        "Penalty root must reconstruct S_lambda (as RᵀR) to numerical tolerance, but relative Frobenius error was {rel:.3e}.",
    );
}

// ─── Issue #200 regression: cost and gradient agree under
// `rho_curvature_scale != 1` when the documented contract is met.
//
// The contract (see `InnerSolution::rho_curvature_scale`):
//   1. `hessian_op` is the rescaled curvature `H_op = s · (H_unp + Σ λ_k S_k)`.
//   2. `hessian_logdet_correction = −p · log(s)` so that
//      `hop.logdet() + correction = log|H_unp + Σ λ_k S_k|` (unscaled).
//   3. Gradient drift uses `curvature_lambdas = s · λ_k`, matching
//      `∂H_op/∂ρ_k = s · λ_k S_k`.
//
// With these three terms wired consistently, `dV/dρ_k` matches the
// finite-difference of the cost surface to 1e-6 — the test below
// checks this end-to-end at `s = 2.0` to pin the convention.
//
// Pre-fix (issue #200 head), this test passed too because all three
// sites were already aligned in the survival path; what the fix adds
// is the documented contract on the public field plus a runtime guard
// that refuses `rho_curvature_scale ≤ 0 / non-finite` (would silently
// corrupt both cost and gradient).  The test pins the contract so
// any future change that breaks the trio is caught immediately.
pub(crate) fn build_scaled_curvature_solution(rho: &[f64], s: f64) -> InnerSolution<'static> {
    // 2×2 unpenalized Hessian (SPD).
    let h_unp = array![[3.0_f64, 0.5], [0.5, 5.0]];
    // Single penalty S = I (2×2), so root = I.
    let s_root = Array2::<f64>::eye(2);
    let penalty_coord = PenaltyCoordinate::from_dense_root(s_root.clone());
    let s_mat = s_root.dot(&s_root.t());
    // Build H_op = s · (H_unp + λ · S) for the given ρ.
    assert_eq!(rho.len(), 1, "single-ρ scaled-curvature test");
    let lambda = rho[0].exp();
    let mut h_op_dense = &h_unp + &(&s_mat * lambda);
    h_op_dense.mapv_inplace(|v| s * v);
    let hop =
        Arc::new(DenseSpectralOperator::from_symmetric(&h_op_dense).expect("scaled H_op is SPD"));
    let p = h_op_dense.nrows() as f64;
    // Contract: subtract p·log(s) so cost evaluates log|H_unp + λS|.
    let hessian_logdet_correction = -p * s.ln();

    InnerSolution {
        cone_normalizer: None,
        // β = 0 isolates the log|H| term — penalty quadratic and its
        // ρ-derivative vanish independently of λ, leaving the gradient
        // entirely a `0.5 · tr(K · ∂H/∂ρ)` test.
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: hop,
        mode_response_op: None,
        beta: array![0.0_f64, 0.0],
        penalty_coords: vec![penalty_coord],
        penalty_logdet: PenaltyLogdetDerivs {
            // S = I has log|S|_+ = 0 with ρ-derivative `rank(S) = p = 2`,
            // independent of ρ.  We disable the log|S| term via
            // `include_logdet_s = false` below so neither value nor
            // first derivative enter the cost or gradient.
            value: 0.0,
            first: array![2.0],
            second: Some(array![[0.0]]),
        },
        deriv_provider: Box::new(GaussianDerivatives),
        firth: None,
        hessian_logdet_correction,
        penalty_subspace_trace: None,
        rho_curvature_scale: s,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 10,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        // Fixed-dispersion with logdet_h on, logdet_s off makes the
        // cost reduce to `0.5 · (hop.logdet() + correction)` plus
        // ρ-independent constants.  Pure log|H| derivative test.
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: false,
        },
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    }
}

#[test]
pub(crate) fn issue_200_cost_gradient_agree_under_rho_curvature_scale() {
    let s = 2.0_f64;
    let rho0 = vec![0.3_f64];

    // Analytic gradient at ρ₀ via the unified evaluator.
    let solution_center = build_scaled_curvature_solution(&rho0, s);
    let result = reml_laml_evaluate(&solution_center, &rho0, EvalMode::ValueAndGradient, None)
        .expect("center evaluation");
    let analytic = result
        .gradient
        .expect("gradient returned for fixed-dispersion path")[0];

    // Finite-difference the cost surface: rebuild H_op at ρ₀±ε so the
    // scaling convention is met at every probe point.
    let eps = 1e-6_f64;
    let mut rho_plus = rho0.clone();
    rho_plus[0] += eps;
    let mut rho_minus = rho0.clone();
    rho_minus[0] -= eps;
    let cost_plus = reml_laml_evaluate(
        &build_scaled_curvature_solution(&rho_plus, s),
        &rho_plus,
        EvalMode::ValueOnly,
        None,
    )
    .expect("forward evaluation")
    .cost;
    let cost_minus = reml_laml_evaluate(
        &build_scaled_curvature_solution(&rho_minus, s),
        &rho_minus,
        EvalMode::ValueOnly,
        None,
    )
    .expect("backward evaluation")
    .cost;
    let fd = (cost_plus - cost_minus) / (2.0 * eps);

    // 1e-6 tolerance per the issue.  At ρ=0.3, λ=exp(0.3)≈1.35; the
    // gradient is `0.5 · tr((H_unp + λS)⁻¹ · λ S)` on the order of 0.3,
    // so the absolute tolerance pins ≥6 matching decimals.
    assert!(
        (analytic - fd).abs() < 1e-6,
        "issue #200: cost/gradient must agree under rho_curvature_scale={s} \
             (analytic={analytic:.10e}, fd={fd:.10e}, |diff|={:.3e})",
        (analytic - fd).abs(),
    );
}

#[test]
pub(crate) fn issue_200_rejects_non_positive_rho_curvature_scale() {
    // Build a baseline solution then mutate `rho_curvature_scale` to an
    // invalid value.  The evaluator must reject rather than silently
    // emit a corrupt cost/gradient pair.
    let mut solution = build_scaled_curvature_solution(&[0.0_f64], 1.0);
    solution.rho_curvature_scale = 0.0;
    let err = reml_laml_evaluate(&solution, &[0.0_f64], EvalMode::ValueOnly, None)
        .expect_err("zero curvature scale must be rejected");
    assert!(
        format!("{err}").contains("rho_curvature_scale"),
        "error message must name the offending field, got: {err}",
    );

    let mut solution = build_scaled_curvature_solution(&[0.0_f64], 1.0);
    solution.rho_curvature_scale = -1.5;
    let err = reml_laml_evaluate(&solution, &[0.0_f64], EvalMode::ValueOnly, None)
        .expect_err("negative curvature scale must be rejected");
    assert!(
        format!("{err}").contains("rho_curvature_scale"),
        "error message must name the offending field, got: {err}",
    );

    let mut solution = build_scaled_curvature_solution(&[0.0_f64], 1.0);
    solution.rho_curvature_scale = f64::NAN;
    let err = reml_laml_evaluate(&solution, &[0.0_f64], EvalMode::ValueOnly, None)
        .expect_err("NaN curvature scale must be rejected");
    assert!(
        format!("{err}").contains("rho_curvature_scale"),
        "error message must name the offending field, got: {err}",
    );
}

/// The exact dense Cholesky backend must agree with positive-definite spectral
/// algebra on every value, derivative, and solve primitive.
///
/// This pins the #2612 contract: replacing a full eigendecomposition by LLT is
/// an implementation change, not an objective or derivative change.
#[test]
pub(crate) fn dense_cholesky_exact_algebra_matches_positive_definite_spectral() {
    use approx::assert_relative_eq;

    // 4×4 SPD matrix.
    let h = array![
        [6.0, 2.0, 1.0, 0.5],
        [2.0, 5.0, 1.5, 0.25],
        [1.0, 1.5, 4.0, 0.75],
        [0.5, 0.25, 0.75, 3.0],
    ];

    let spectral =
        DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::PositiveDefinite)
            .unwrap();
    let cholesky = DenseCholeskyOperator::from_positive_definite(&h).unwrap();

    // logdet must agree within floating-point tolerance.
    assert_relative_eq!(cholesky.logdet(), spectral.logdet(), epsilon = 1e-10);

    // dim and active_rank.
    assert_eq!(cholesky.dim(), 4);
    assert_eq!(cholesky.active_rank(), 4);

    // solve must agree.
    let rhs = array![1.0, 2.0, 3.0, 4.0];
    let sol_spec = HessianFactorization::solve(&spectral, &rhs);
    let sol_chol = HessianFactorization::solve(&cholesky, &rhs);
    for i in 0..4 {
        assert_relative_eq!(sol_chol[i], sol_spec[i], epsilon = 1e-10);
    }

    // trace_hinv_product must agree.
    let a = array![
        [2.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, 0.5, 0.0],
        [0.0, 0.5, 2.5, 1.0],
        [0.0, 0.0, 1.0, 1.5],
    ];
    assert_relative_eq!(
        cholesky.trace_hinv_product(&a),
        spectral.trace_hinv_product(&a),
        epsilon = 1e-10
    );

    let b = array![
        [1.5, 0.0, 0.25, 0.0],
        [0.0, 0.75, 0.0, 0.1],
        [0.25, 0.0, 1.25, 0.2],
        [0.0, 0.1, 0.2, 0.5],
    ];
    assert_relative_eq!(
        cholesky.trace_hinv_product_cross(&a, &b),
        spectral.trace_hinv_product_cross(&a, &b),
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    let a_operator = DenseMatrixHyperOperator { matrix: a.clone() };
    let b_operator = DenseMatrixHyperOperator { matrix: b.clone() };
    assert_relative_eq!(
        cholesky.trace_hinv_operator(&a_operator),
        spectral.trace_hinv_operator(&a_operator),
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    assert_relative_eq!(
        cholesky.trace_hinv_operator_cross(&a_operator, &b_operator),
        spectral.trace_hinv_operator_cross(&a_operator, &b_operator),
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    assert_relative_eq!(
        cholesky.trace_logdet_hessian_cross_operator(&a_operator, &b_operator),
        spectral.trace_logdet_hessian_cross_operator(&a_operator, &b_operator),
        epsilon = 1e-10,
        max_relative = 1e-10
    );

    let block =
        BlockCoupledOperator::from_joint_hessian_with_mode(&h, PseudoLogdetMode::PositiveDefinite)
            .unwrap();
    assert!(
        block.as_dense_spectral().is_none(),
        "positive-definite block systems must use their exact LLT backend"
    );
    assert!(block.logdet_traces_match_hinv_kernel());
    assert_relative_eq!(block.logdet(), cholesky.logdet(), epsilon = 1e-12);
    assert_relative_eq!(
        block.trace_hinv_product_cross(&a, &b),
        cholesky.trace_hinv_product_cross(&a, &b),
        epsilon = 1e-12
    );
    assert_relative_eq!(
        block.trace_hinv_operator_cross(&a_operator, &b_operator),
        cholesky.trace_hinv_operator_cross(&a_operator, &b_operator),
        epsilon = 1e-12
    );
    assert_relative_eq!(
        block.trace_logdet_hessian_cross_operator(&a_operator, &b_operator),
        cholesky.trace_logdet_hessian_cross_operator(&a_operator, &b_operator),
        epsilon = 1e-12
    );
}

#[test]
pub(crate) fn dense_cholesky_rejects_asymmetric_and_non_positive_definite_inputs() {
    let asymmetric = array![[2.0, 0.5], [0.1, 2.0]];
    let asymmetric_error = DenseCholeskyOperator::from_positive_definite(&asymmetric)
        .err()
        .expect("material asymmetry must be refused");
    assert!(asymmetric_error.contains("not symmetric"));

    let saddle = array![[1.0, 0.0], [0.0, -1.0]];
    let saddle_error = DenseCholeskyOperator::from_positive_definite(&saddle)
        .err()
        .expect("a saddle cannot define a positive-definite Laplace mode");
    assert!(saddle_error.contains("LLT failed"));
}

/// FD gate for the BARRIER first-order curvature drift (previously untested —
/// `BarrierDerivativeProvider` is live whenever a `barrier_config` is present but
/// no test instantiated it, so a sign/coefficient slip in `barrier_correction`
/// would have gone uncaught). The log-barrier `B(β) = −τ Σ_j log(slack_j)` with
/// `slack_j = s_j·β_{idx_j} − b_j` has the diagonal Hessian
/// `H_B[idx,idx] = τ / slack_j²`, so the ρ-mode drift `D_β H_B[−v_k]` returned by
/// `hessian_derivative_correction(v_k)` must equal a central difference of that
/// closed-form `H_B` along the mode direction `−v_k`. The FD reference is built
/// directly from `slack_j` (independent of the provider's third-derivative path).
#[test]
pub(crate) fn barrier_hessian_derivative_correction_matches_fd() {
    let tau = 0.5;
    let config = BarrierConfig {
        tau,
        constrained_indices: vec![0, 2],
        lower_bounds: vec![-1.0, -1.0],
        bound_signs: vec![1.0, -1.0],
    };
    // Feasible interior point: slack_0 = 0.3 − (−1) = 1.3 > 0, slack_2 = −0.2 − (−1) = 0.8 > 0.
    let beta = array![0.3, 0.5, 0.2];
    let inner = GaussianDerivatives;
    let provider = BarrierDerivativeProvider::new(&inner, &config, &beta)
        .expect("feasible interior point yields a barrier provider");

    let v_k = array![0.4, -0.1, 0.25];
    let analytic = provider
        .hessian_derivative_correction(&v_k)
        .expect("barrier correction evaluates")
        .expect("barrier provider always returns a correction");

    // Independent FD of the closed-form barrier Hessian along β̂_{ρk} = −v_k.
    let barrier_hess_diag = |b: &Array1<f64>| -> Array2<f64> {
        let mut h = Array2::<f64>::zeros((3, 3));
        for (ci, &idx) in config.constrained_indices.iter().enumerate() {
            let slack = config.bound_signs[ci] * b[idx] - config.lower_bounds[ci];
            h[[idx, idx]] = tau / (slack * slack);
        }
        h
    };
    let dir = v_k.mapv(|x| -x);
    let eps = 1e-6;
    let step = dir.mapv(|x| x * eps);
    let plus = barrier_hess_diag(&(&beta + &step));
    let minus = barrier_hess_diag(&(&beta - &step));
    let fd = (&plus - &minus).mapv(|v| v / (2.0 * eps));

    // Non-vacuity: a correct correction is materially nonzero on the constrained diagonal.
    let max_abs = analytic.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    assert!(
        max_abs > 1e-3,
        "barrier correction must be materially nonzero; got {max_abs:.3e}"
    );
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (analytic[[i, j]] - fd[[i, j]]).abs() <= 1e-5 * (1.0 + fd[[i, j]].abs()),
                "barrier D_βH[−v_k] mismatch at ({i},{j}): analytic={:.8e} fd={:.8e}",
                analytic[[i, j]],
                fd[[i, j]]
            );
        }
    }
}

/// FD gate for the base single-predictor GLM first-order curvature drift. The
/// existing coverage only checks dense-vs-operator self-consistency (a shared
/// mis-sign would pass); this pins the actual value against a finite difference
/// of the true GLM Hessian `H(β) = Xᵀ diag(W(η)) X` (logistic: `W = μ(1−μ)`,
/// `μ = σ(η)`, `η = Xβ`). The provider returns `D_β H[−v_k] = −Xᵀ diag(c ⊙ Xv_k) X`
/// with `c = dW/dη = W·(1−2μ)`; the FD reference is built from `W` directly, so a
/// dropped leading minus or a wrong `c` sign fails. This is also the term the
/// live `FirthAwareGlmDerivatives` wraps (Firth = base − Jeffreys drift), so it
/// covers the bulk of the Firth curvature path.
#[test]
pub(crate) fn single_predictor_glm_hessian_derivative_correction_matches_fd() {
    let x = array![[1.0, 0.2], [-0.4, 1.1], [0.7, -0.8]];
    let beta0 = array![0.35, -0.2];
    let sigmoid = |z: f64| 1.0 / (1.0 + (-z).exp());

    let eta = x.dot(&beta0);
    let w: Array1<f64> = eta.mapv(|e| {
        let m = sigmoid(e);
        m * (1.0 - m)
    });
    let c: Array1<f64> = eta.mapv(|e| {
        let m = sigmoid(e);
        m * (1.0 - m) * (1.0 - 2.0 * m)
    });

    let provider = SinglePredictorGlmDerivatives {
        c_array: c,
        d_array: None,
        hessian_weights: w,
        x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x.clone())),
    };

    let v_k = array![0.5, -0.3];
    let analytic = provider
        .hessian_derivative_correction(&v_k)
        .expect("glm correction evaluates")
        .expect("glm provider returns a correction");

    // Independent FD of H(β) = Xᵀ diag(W(Xβ)) X along β̂_{ρk} = −v_k, assembled
    // directly from W (no reuse of the provider's c-array path).
    let h_at = |b: &Array1<f64>| -> Array2<f64> {
        let eta_b = x.dot(b);
        let mut h = Array2::<f64>::zeros((2, 2));
        for r in 0..x.nrows() {
            let m = sigmoid(eta_b[r]);
            let wr = m * (1.0 - m);
            for a in 0..2 {
                for c2 in 0..2 {
                    h[[a, c2]] += wr * x[[r, a]] * x[[r, c2]];
                }
            }
        }
        h
    };
    let dir = v_k.mapv(|z| -z);
    let eps = 1e-6;
    let step = dir.mapv(|z| z * eps);
    let plus = h_at(&(&beta0 + &step));
    let minus = h_at(&(&beta0 - &step));
    let fd = (&plus - &minus).mapv(|z| z / (2.0 * eps));

    let max_abs = analytic.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    assert!(
        max_abs > 1e-4,
        "glm correction must be materially nonzero; got {max_abs:.3e}"
    );
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (analytic[[i, j]] - fd[[i, j]]).abs() <= 1e-5 * (1.0 + fd[[i, j]].abs()),
                "glm D_βH[−v_k] mismatch at ({i},{j}): analytic={:.8e} fd={:.8e}",
                analytic[[i, j]],
                fd[[i, j]]
            );
        }
    }
}

#[test]
pub(crate) fn tangent_projected_trace_logdet_operator_matches_densify_then_project() {
    // The matrix-free `TangentProjectedHessianOperator::trace_logdet_operator`
    // override must return exactly what the previous trait-default path
    // produced: densify the operator-backed drift `B`, then evaluate the
    // wrapper's `trace_logdet_gradient` (which forms `Zᵀ B Z` and applies the
    // wrapped spectral logdet kernel). The override instead projects `B` into
    // tangent space matrix-free via `op.projected_matrix(Z) = Zᵀ (B·Z)`; since
    // `Zᵀ B Z` has entry `z_iᵀ B z_j` in both computations, the two must agree
    // to machine precision.
    let p = 6usize;
    let m = 4usize;

    // Full-rank tall tangent basis Z (p × m). The projection identity holds for
    // any Z, so an orthonormal basis is not required — a deterministic
    // well-conditioned block suffices.
    let z = Array2::<f64>::from_shape_fn((p, m), |(i, j)| {
        ((i as f64 + 1.0) * 0.31 - (j as f64 + 1.0) * 0.17).sin() + if i == j { 1.5 } else { 0.0 }
    });

    // A symmetric positive-definite full-space Hessian H, projected to the
    // tangent operator H_T = ZᵀHZ and re-eigendecomposed exactly as the
    // production tangent-projection path does.
    let h_full = Array2::<f64>::from_shape_fn((p, p), |(i, j)| {
        let s = ((i as f64 + 0.7) * 0.29 + (j as f64 + 0.4) * 0.13).cos();
        if i == j { 4.0 + i as f64 } else { 0.2 * s }
    });
    let h_full = 0.5 * (&h_full + &h_full.t());
    let h_t = z.t().dot(&h_full).dot(&z);
    let h_t_op = DenseSpectralOperator::from_symmetric(&h_t).unwrap();
    let h_t_op_ref = DenseSpectralOperator::from_symmetric(&h_t).unwrap();

    let wrapper = TangentProjectedHessianOperator {
        z: z.clone(),
        h_t_op,
    };

    // Operator-backed symmetric drift B.
    let b = Array2::<f64>::from_shape_fn((p, p), |(i, j)| {
        ((i as f64 + 1.3) * 0.23 - (j as f64 + 0.9) * 0.19).sin() + if i == j { 0.8 } else { 0.0 }
    });
    let b = 0.5 * (&b + &b.t());
    let b_op = DenseMatrixHyperOperator { matrix: b.clone() };

    // Reference: the exact pre-override path — densify B, then project.
    let zbz_ref = z.t().dot(&b).dot(&z);
    let reference = h_t_op_ref.trace_logdet_gradient(&zbz_ref);

    let got = wrapper.trace_logdet_operator(&b_op);

    // The trace must be materially nonzero so the equality is not vacuous.
    assert!(
        reference.abs() > 1e-6,
        "reference tangent logdet trace must be nonzero; got {reference:.3e}"
    );
    assert_relative_eq!(got, reference, max_relative = 1e-10, epsilon = 1e-12);
}

/// #2644, gradient channel (B). `tr(G_ε(H)·λ_kS_k)` must be priced from the
/// penalty ROOT, not from the squared block.
///
/// The squared form evaluates `Σ_j g_jᵀ A g_j` with `g_j` scaled by
/// `σ_j(H)^{-1/2}`, so `A`'s roundoff on directions where it vanishes is
/// carried LINEARLY and divided by `σ_min(H)`: `O(ε·κ(H))` on a trace the
/// theory bounds by `rank(S_k)`. The Gram form `‖R_k G‖_F²` squares that
/// residual instead.
///
/// The fixture is the `s(pc1,k=5)+s(pc2,k=5)` Hessian spectrum this issue was
/// filed against — `σ(H)` from `6.2e11` down to `0.16`, `κ = 3.8e12` — with a
/// rank-3 penalty living on the STIFF directions, so `tr(H⁻¹λS) = 3` exactly
/// while `‖A‖/σ_min(H) = 3.9e12`. A dense rotation is what makes the two forms
/// differ: on an axis-aligned fixture the squared block is exact.
#[test]
fn trace_logdet_block_root_prices_channel_b_at_root_scale() {
    let p = 6usize;
    // Fixed Givens product — deterministic, no RNG, no axis-aligned column.
    let mut q = Array2::<f64>::eye(p);
    for i in 0..p {
        for j in (i + 1)..p {
            let theta = 0.41 + 0.13 * (i as f64) + 0.19 * (j as f64);
            let (sin, cos) = theta.sin_cos();
            for row in 0..p {
                let a = q[[row, i]];
                let b = q[[row, j]];
                q[[row, i]] = cos * a - sin * b;
                q[[row, j]] = sin * a + cos * b;
            }
        }
    }
    let rotate = |d: &[f64]| -> Array2<f64> {
        let mut m = Array2::<f64>::zeros((p, p));
        for (i, &di) in d.iter().enumerate() {
            if di == 0.0 {
                continue;
            }
            for r in 0..p {
                for c in 0..p {
                    m[[r, c]] += di * q[[r, i]] * q[[c, i]];
                }
            }
        }
        let mt = m.t().to_owned();
        m += &mt;
        m *= 0.5;
        m
    };

    // The penalty's own (λ-free) spectrum: rank 3 on the first three axes.
    let d_pen = [1.0, 0.7, 0.44, 0.0, 0.0, 0.0];
    let lambda = 6.193e11_f64;
    // H = λ·S + (data curvature on every direction). The stiff directions are
    // λ·S's, the soft ones are the data's — exactly the observed spectrum.
    let d_h = [
        lambda * 1.0 + 105.0,
        lambda * 0.7 + 15.5,
        lambda * 0.44 + 8.1,
        3.3,
        1.03,
        0.1627,
    ];
    let h = rotate(&d_h);
    let op = DenseSpectralOperator::from_symmetric(&h).expect("SPD fixture");

    // Exact: tr(H⁻¹ λS) = Σ_i λ d_pen[i] / d_h[i] over the penalized modes.
    let exact: f64 = (0..3).map(|i| lambda * d_pen[i] / d_h[i]).sum();

    let root = {
        let mut r = Array2::<f64>::zeros((3, p));
        for i in 0..3 {
            let scale = (lambda * d_pen[i]).sqrt();
            for c in 0..p {
                r[[i, c]] = scale * q[[c, i]];
            }
        }
        r
    };
    let from_root = op.trace_logdet_block_root(root.view(), 0, p);
    let squared = rotate(&[
        lambda * d_pen[0],
        lambda * d_pen[1],
        lambda * d_pen[2],
        0.0,
        0.0,
        0.0,
    ]);
    let from_squared = op.trace_logdet_block_local(&squared, 1.0, 0, p);

    // `1e-9` sits far below the squared form's `O(ε·κ(H)) ≈ 1e-3` and far above
    // the achievable floor, so it is a verdict on the ROUTE, not a tuned
    // constant. The assertion on the squared form is not a requirement that it
    // be wrong — it records the gap this test exists to close, and would fail
    // loudly if the two routes ever became the same arithmetic again.
    assert!(
        (from_root - exact).abs() <= 1.0e-9 * exact.abs().max(1.0),
        "root-scale channel (B) trace: got {from_root}, exact {exact}, \
         squared-block form {from_squared}"
    );
    assert!(
        (from_squared - exact).abs() > 10.0 * (from_root - exact).abs(),
        "the squared-block form is expected to be the LESS accurate route on \
         this conditioning (root {from_root}, squared {from_squared}, exact {exact}); \
         if it has become equally accurate this test no longer measures anything"
    );
}

// ── #2705: the barrier recognizer must survive column conditioning ──────────
//
// `BarrierConfig::from_constraints` is fed the INTERNAL constraint matrix
// (`estimate/optimizer.rs`, `fit_linear_constraints =
// conditioning.transform_linear_constraints_to_internal(...)`), not the one the
// formula layer assembled. The four tests below drive the real transform on a
// real box row rather than asserting on a hand-written matrix, because the
// defect WAS the gap between the two.

/// Build the box row `gam-terms/src/smooth/term_design.rs` assembles for
/// `linear(x, min=LO, max=HI)`: `+e_col ≥ LO` and `−e_col ≥ −HI`, entries
/// exactly `±1`, in ORIGINAL coefficient coordinates.
fn box_rows_as_assembled(
    p: usize,
    col: usize,
    lo: f64,
    hi: f64,
) -> crate::pirls::LinearInequalityConstraints {
    let mut a = ndarray::Array2::<f64>::zeros((2, p));
    a[[0, col]] = 1.0;
    a[[1, col]] = -1.0;
    crate::pirls::LinearInequalityConstraints::new(a, array![lo, -hi]).expect("row counts agree")
}

#[test]
fn barrier_recognizes_a_box_row_that_carries_a_unit_entry() {
    // Control for the two below: before conditioning the entries ARE ±1, and
    // this is the case the pre-#2705 recognizer handled. It must be unchanged,
    // and unchanged BIT-FOR-BIT — the normalization divides by |val| == 1.0.
    let raw = box_rows_as_assembled(3, 1, 0.25, 4.0);
    let cfg =
        BarrierConfig::from_constraints(Some(&raw)).expect("unit-entry box is a simple bound");
    assert_eq!(cfg.constrained_indices, vec![1, 1]);
    assert_eq!(cfg.bound_signs, vec![1.0, -1.0]);
    assert_eq!(cfg.lower_bounds, vec![0.25, -4.0]);
}

#[test]
fn barrier_recognizes_a_column_conditioned_box_row_2705() {
    // The production path: the SAME row, pushed through the SAME transform the
    // optimizer applies. `x` on an even grid over [-1, 1] has population mean 0
    // and std 1/sqrt(3).
    let scale = (1.0_f64 / 3.0).sqrt();
    let conditioning = crate::estimate::penalty::ParametricColumnConditioning {
        intercept_idx: Some(0),
        columns: vec![(1, 0.0, scale)],
    };
    let raw = box_rows_as_assembled(3, 1, 0.0, 1.0);
    let internal = conditioning
        .transform_linear_constraints_to_internal(Some(raw))
        .expect("Some in, Some out");

    // First, the premise this test exists to pin: the transform really does
    // move the entry off ±1. If it ever stops doing so, the assertions below
    // stop measuring the defect and this line says so.
    assert!(
        (internal.a[[0, 1]].abs() - 1.0).abs() > 1e-9,
        "premise lost: conditioned box entry is {} (expected 1/scale = {}); this \
         fixture no longer exercises #2705",
        internal.a[[0, 1]],
        1.0 / scale
    );

    let cfg = BarrierConfig::from_constraints(Some(&internal))
        .expect("#2705: a conditioned box row is still a simple coordinate bound");
    assert_eq!(cfg.constrained_indices, vec![1, 1]);
    assert_eq!(cfg.bound_signs, vec![1.0, -1.0]);
    // `(1/scale)·β ≥ 0` and `−(1/scale)·β ≥ −1` normalize to `β ≥ 0` and
    // `−β ≥ −scale`, i.e. the internal coefficient's own box. Both are exact
    // divisions by |entry|, so assert them as such.
    let entry = internal.a[[0, 1]].abs();
    assert_eq!(cfg.lower_bounds, vec![0.0 / entry, -1.0 / entry]);

    // The recognized half-space must be the SAME SET as the row's, not merely a
    // similar-looking pair of numbers. Check the boundary point and one point
    // on each side of it, through both descriptions.
    for (r, (sign, bound)) in cfg
        .bound_signs
        .iter()
        .zip(cfg.lower_bounds.iter())
        .enumerate()
    {
        for probe in [-2.0_f64, -0.5, 0.0, 0.5, 2.0] {
            let by_row = internal.a[[r, 1]] * probe >= internal.b[r];
            let by_cfg = sign * probe >= *bound;
            assert_eq!(
                by_row, by_cfg,
                "row {r} disagrees with its normalized form at beta={probe}"
            );
        }
    }
}

#[test]
fn barrier_refuses_a_genuine_multi_coefficient_row_2705() {
    // POSITIVE CONTROL for the loosened recognizer. Dropping the `±1` demand
    // must not turn every row into a "simple bound": a row touching two
    // coefficients is not a coordinate bound at any scaling, and a recognizer
    // that accepted it would be inert rather than repaired.
    let mut a = ndarray::Array2::<f64>::zeros((1, 3));
    a[[0, 1]] = 1.0 / (1.0_f64 / 3.0).sqrt();
    a[[0, 2]] = 0.5;
    let two_coef =
        crate::pirls::LinearInequalityConstraints::new(a, array![0.0]).expect("row counts agree");
    assert!(
        BarrierConfig::from_constraints(Some(&two_coef)).is_none(),
        "a two-coefficient row must NOT be recognized as a coordinate bound"
    );
}

#[test]
fn barrier_negligibility_is_relative_to_the_rows_own_scale_2705() {
    // The zero test is `|v| <= row_max·eps·p`, so it says the same thing about a
    // row and about that row multiplied by any positive constant. A fixed
    // absolute floor does not, which is the same disease as the ±1 demand.
    let mut a = ndarray::Array2::<f64>::zeros((1, 4));
    a[[0, 2]] = 1.0;
    a[[0, 3]] = 1.0e-30; // far below 4·eps relative to the row max
    let tiny = crate::pirls::LinearInequalityConstraints::new(a.clone(), array![2.0])
        .expect("row counts agree");
    let big = crate::pirls::LinearInequalityConstraints::new(&a * 1.0e6, array![2.0e6])
        .expect("row counts agree");

    let cfg_tiny = BarrierConfig::from_constraints(Some(&tiny)).expect("simple bound");
    let cfg_big = BarrierConfig::from_constraints(Some(&big)).expect("simple bound");
    assert_eq!(cfg_tiny.constrained_indices, cfg_big.constrained_indices);
    assert_eq!(cfg_tiny.bound_signs, cfg_big.bound_signs);
    assert_eq!(cfg_tiny.lower_bounds, cfg_big.lower_bounds);
    assert_eq!(cfg_tiny.lower_bounds, vec![2.0]);
}

// ───────────────────────────────────────────────────────────────────────────
// #2612: the IFT mode response reads `mode_response_op`, not `hessian_op`.
// ───────────────────────────────────────────────────────────────────────────

/// A drift provider whose correction is LINEAR in the mode response it is
/// handed: `D_β H[v] = diag(v)`.
///
/// Linearity is the whole point. The drift term enters the gradient as
/// `½ tr(H⁻¹ D_β H[v_k])`, so scaling the operator that produces `v_k` by `c`
/// scales that term by exactly `1/c` — which turns "is the mode-response
/// operator actually consulted?" into an exact arithmetic identity rather than
/// an inequality.
struct ModeResponseLinearDrift;

impl HessianDerivativeProvider for ModeResponseLinearDrift {
    fn hessian_derivative_correction(
        &self,
        mode_response: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(Array2::from_diag(mode_response)))
    }

    fn has_corrections(&self) -> bool {
        true
    }
}

/// The same shape with no drift at all, used to subtract everything that does
/// not depend on the mode response.
struct NoDrift;

impl HessianDerivativeProvider for NoDrift {
    fn hessian_derivative_correction(
        &self,
        mode_response: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        // Shape read off the mode response rather than hard-coded, so this
        // stays a "no drift" provider at any coefficient width.
        let width = mode_response.len();
        Ok(Some(Array2::zeros((width, width))))
    }

    fn has_corrections(&self) -> bool {
        true
    }
}

fn spd(diagonal: [f64; 2]) -> Arc<dyn HessianFactorization> {
    let matrix = array![[diagonal[0], 0.0], [0.0, diagonal[1]]];
    Arc::new(
        DenseSpectralOperator::from_symmetric_with_mode(
            &matrix,
            PseudoLogdetMode::PositiveDefinite,
        )
        .expect("SPD fixture factorizes"),
    )
}

/// `hessian_op` is always `diag(3, 5)`; only the mode-response operator and the
/// drift provider vary.
fn mode_response_solution(
    mode_response_op: Option<Arc<dyn HessianFactorization>>,
    deriv_provider: Box<dyn HessianDerivativeProvider + 'static>,
) -> InnerSolution<'static> {
    InnerSolution {
        cone_normalizer: None,
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: spd([3.0, 5.0]),
        mode_response_op,
        beta: array![0.7, -1.3],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(array![
            [1.0, 0.0],
            [0.0, 1.0]
        ])],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![0.0],
            second: None,
        },
        deriv_provider,
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 20,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: None,
        active_constraints: None,
    }
}

fn mode_response_gradient(
    mode_response_op: Option<Arc<dyn HessianFactorization>>,
    deriv_provider: Box<dyn HessianDerivativeProvider + 'static>,
) -> f64 {
    let solution = mode_response_solution(mode_response_op, deriv_provider);
    reml_laml_evaluate(&solution, &[0.0], EvalMode::ValueAndGradient, None)
        .expect("fixture evaluates")
        .gradient
        .expect("gradient requested")[0]
}

/// #2612 (structural, distinct from the criterion-level FD gate in
/// `gam-models`): the drift trace must be built from
/// [`InnerSolution::mode_response_op`] when one is installed.
///
/// The defect this pins is a lane that prices its `log|·|` on a curvature
/// surrogate and then silently differentiates `β̂(θ)` through that surrogate
/// instead of through the inner objective's own Hessian. It is invisible to a
/// value-only test — the criterion is unchanged — and shows up only as a
/// gradient that is not the criterion's.
///
/// Three readings, one identity:
///   * installing the SAME operator changes nothing (bitwise), so the field
///     cannot be leaking into the logdet;
///   * installing a `c`-scaled operator scales the mode response by `1/c`, and
///     with a drift LINEAR in that response the drift half of the gradient must
///     scale by exactly `1/c`;
///   * with the drift zeroed, the gradient is the same under every operator —
///     the mode response has nowhere else to enter.
#[test]
fn mode_response_operator_is_the_one_the_drift_trace_uses_2612() {
    let frozen = mode_response_gradient(None, Box::new(NoDrift));
    let frozen_installed = mode_response_gradient(Some(spd([6.0, 10.0])), Box::new(NoDrift));
    assert_eq!(
        frozen.to_bits(),
        frozen_installed.to_bits(),
        "with no mode-response-dependent drift, the mode-response operator cannot move the \
         gradient; it moved from {frozen} to {frozen_installed}"
    );

    let inherited = mode_response_gradient(None, Box::new(ModeResponseLinearDrift));
    let same_operator =
        mode_response_gradient(Some(spd([3.0, 5.0])), Box::new(ModeResponseLinearDrift));
    assert_eq!(
        inherited.to_bits(),
        same_operator.to_bits(),
        "installing the SAME operator as `hessian_op` must be a no-op; got {inherited} vs \
         {same_operator}"
    );

    let doubled = mode_response_gradient(Some(spd([6.0, 10.0])), Box::new(ModeResponseLinearDrift));
    let drift_inherited = inherited - frozen;
    let drift_doubled = doubled - frozen;
    assert!(
        drift_inherited.abs() > 1e-6,
        "the fixture's drift term is degenerate ({drift_inherited:.3e}); the scaling identity \
         below would hold vacuously"
    );
    assert_relative_eq!(drift_doubled, 0.5 * drift_inherited, max_relative = 1e-12);
}

#[test]
fn second_mode_response_uses_stationarity_inverse_and_logdet_trace_979() {
    struct Probe;
    impl HessianDerivativeProvider for Probe {
        fn hessian_derivative_correction(&self, v: &Array1<f64>) -> Result<Option<Array2<f64>>, String> {
            Ok(Some(Array2::zeros((v.len(), v.len()))))
        }
        fn hessian_second_derivative_correction(&self, v: &Array1<f64>, w: &Array1<f64>, u: &Array1<f64>) -> Result<Option<Array2<f64>>, String> {
            assert_eq!(v.len(), u.len());
            assert_eq!(w.len(), u.len());
            Ok(Some(Array2::from_diag(u)))
        }
        fn has_corrections(&self) -> bool { true }
    }
    let mut solution = mode_response_solution(Some(spd([6.0, 10.0])), Box::new(Probe));
    solution.penalty_logdet.second = Some(Array2::zeros((1, 1)));
    let rhs = array![2.0, 3.0];
    let v = Array1::zeros(2);
    // tr(diag(3,5)^-1 diag(diag(6,10)^-1 rhs)). Neither inverse
    // can replace the other, even though the two matrices commute.
    let expected = 2.0 / (6.0 * 3.0) + 3.0 / (10.0 * 5.0);
    let response = ThetaModeResponseKernel::select(None, None, solution.mode_response_operator());
    let dense = compute_ift_correction_trace(solution.hessian_op.as_ref(), &response,
        &rhs, &v, &v, solution.deriv_provider.as_ref(), None, None, None, None, None).unwrap();
    let kernel = OuterHessianDerivativeKernel::Callback {
        first: Arc::new(|u| Ok(Some(DriftDerivResult::Dense(Array2::from_diag(u))))),
        second: Arc::new(|u, _| Ok(Some(DriftDerivResult::Dense(Array2::zeros((u.len(), u.len())))))),
    };
    let operator = build_outer_hessian_operator(&solution, &[1.0], solution.deriv_provider.as_ref(), kernel, None, None).unwrap();
    let implicit = operator.callback_correction_trace(&rhs, &v, &v).unwrap();
    assert_relative_eq!(dense, expected, epsilon = 1e-13);
    assert_relative_eq!(implicit, expected, epsilon = 1e-13);
}

/// gam#2765: **a constraint that holds with equality and carries a zero
/// multiplier is a description of the mode, not a change of model — so the
/// outer criterion may not move when it is listed in the active set.**
///
/// Take β̂ at the exact unconstrained penalized optimum, so `∇F(β̂) = 0` and
/// every KKT multiplier is zero. Now list one linear row in the active set.
/// Nothing about the fitted model changed: the same β̂ maximizes the same
/// penalized likelihood under the same penalties, and the row it is being
/// told about is satisfied with slack-free equality and zero force. If the
/// criterion moves, then it is reading the ACTIVE SET rather than the fit,
/// and its value depends on a classification whose own inputs (a slack
/// against a tolerance, the QP's working set) are discontinuous functions of
/// θ. That is exactly what the #2765 acceptance fit measures at the scale of
/// the criterion itself: two outer trial points 3e-3 apart in θ, the same β̂
/// to four digits, and costs `3.585739e2` and `3.568383e2` — a `1.736` jump
/// that no line search can descend through, taken as the recorded active set
/// went from 5 rows to 6.
///
/// The invariant is stated on the criterion VALUE because that is what the
/// outer line search compares. `ActiveLinearConstraintBlock` carries only the
/// normals `A` — not the bounds, not the multipliers — so a criterion that
/// depends on it at all cannot tell a binding row from a non-binding one, and
/// the value it returns is a statement about a subspace rather than about a
/// model.
#[test]
pub(crate) fn criterion_value_is_invariant_to_listing_a_zero_multiplier_active_row_2765() {
    use crate::model_types::ActiveLinearConstraintBlock;

    let rho: Vec<f64> = vec![0.4, -0.3];
    // The exact unconstrained penalized optimum β̂ = H⁻¹X'y at this ρ, using
    // the same (X'X, S₁, S₂, X'y) `build_gaussian_solution_at_beta` carries.
    let xtx = array![[10.0, 2.0, 1.0], [2.0, 8.0, 0.5], [1.0, 0.5, 6.0]];
    let s1 = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let s2 = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let xty = array![5.0, 3.0, 2.0];
    let lambdas: Vec<f64> = rho.iter().map(|r| r.exp()).collect();
    let mut h = xtx.clone();
    h.scaled_add(lambdas[0], &s1);
    h.scaled_add(lambdas[1], &s2);
    let beta_hat = DenseSpectralOperator::from_symmetric(&h)
        .unwrap()
        .solve(&xty);
    // Certify the premise rather than assume it: at this β̂ the penalized
    // gradient is zero, so every multiplier of every row is zero and no row
    // can be "binding" in any sense the criterion is entitled to price.
    let gradient = &h.dot(&beta_hat) - &xty;
    let gradient_inf = gradient.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(
        gradient_inf <= 1.0e-12,
        "the premise of this test is an exact-KKT mode; |∇F(β̂)|∞ = {gradient_inf:.3e}"
    );

    let evaluate = |active: Option<Array2<f64>>| -> f64 {
        let mut sol = build_gaussian_solution_at_beta(&rho, beta_hat.clone(), false);
        sol.dispersion = DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        };
        sol.active_constraints =
            active.map(|a| std::sync::Arc::new(ActiveLinearConstraintBlock { a }));
        reml_laml_evaluate(&sol, &rho, EvalMode::ValueOnly, None)
            .expect("the criterion must evaluate in both descriptions")
            .cost
    };

    let free = evaluate(None);
    // Three different rows, so the assertion is about the RULE and not about
    // one lucky normal: a coordinate row, a row mixing two coefficients, and
    // a row aligned with the second penalty's only column.
    for (label, row) in [
        ("e₀", array![[1.0, 0.0, 0.0]]),
        ("e₀+e₁", array![[0.6, 0.8, 0.0]]),
        ("e₂", array![[0.0, 0.0, 1.0]]),
    ] {
        let listed = evaluate(Some(row));
        assert!(
            (listed - free).abs() <= 1.0e-9 * (1.0 + free.abs()),
            "listing the zero-multiplier row {label} in the active set moved the \
             criterion by {:.6e}: free={free:.9e} listed={listed:.9e}. The criterion \
             must be a function of the fit, not of which rows a solver recorded as \
             tight (gam#2765).",
            listed - free,
        );
    }
}

/// gam#2765: a tangent-projected mode-response operator names the span its `solve` inverts, so a
/// face mode is graded for a fold on the spectrum it was solved with.
#[test]
pub(crate) fn tangent_projected_operator_names_the_span_its_solve_inverts_2765() {
    let z = array![[1.0, 0.0], [0.0, 0.6], [0.0, 0.8]];
    let h_t = array![[2.0, 0.3], [0.3, 0.5]];
    let op = TangentProjectedHessianOperator {
        z,
        h_t_op: DenseSpectralOperator::from_symmetric(&h_t).expect("spd tangent fixture"),
    };
    let span = op.inverted_span().expect("a tangent operator names its span");
    assert_eq!(span.basis.dim(), (3, 2));
    let rhs = array![0.7, -1.1, 0.4];
    let solved = op.solve(&rhs);
    let projected = span.basis.t().dot(&rhs);
    let scaled = Array1::from_shape_fn(projected.len(), |i| projected[i] / span.eigenvalues[i]);
    let through_span = span.basis.dot(&scaled);
    for i in 0..3 {
        assert!(
            (solved[i] - through_span[i]).abs() <= 1.0e-12 * solved[i].abs().max(1.0),
            "component {i}: solve {} against the span's inverse {}",
            solved[i],
            through_span[i]
        );
    }
}

/// Two coefficients at an exact mode (zero projected residual) with a chosen curvature and drift
/// provider (gam#2765).
fn fold_fixture_solution(
    curvature: [f64; 2],
    deriv_provider: Box<dyn HessianDerivativeProvider + 'static>,
) -> InnerSolution<'static> {
    InnerSolution {
        cone_normalizer: None,
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: spd(curvature),
        mode_response_op: None,
        beta: array![0.7, -1.3],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(array![
            [1.0, 0.0],
            [0.0, 1.0]
        ])],
        penalty_logdet: PenaltyLogdetDerivs {
            value: 0.0,
            first: array![0.0],
            second: None,
        },
        deriv_provider,
        firth: None,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        n_observations: 20,
        nullspace_dim: 0.0,
        gaussian_weight_log_sum_half: 0.0,
        dp_floor_scale: 1.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
        barrier_config: None,
        kkt_residual: Some(ProjectedKktResidual::from_active_projected(array![0.0, 0.0])),
        active_constraints: None,
    }
}

/// gam#2765 / gam#979: the fold record refuses only a curvature at or below its span's rounding band,
/// and records the cubic share without refusing on it. A span whose softest eigenvalue is exactly
/// zero is refused before `t₃` is priced. A soft, well-resolved mode (curvature `1e-7` along `e₀`,
/// where `D_β H[e₀] = diag(1, 0)` puts `t₃ = 1` and the cubic share at `2.1e20`) is recorded and not
/// refused in either evaluation mode. A derivative-bearing evaluation hands its caller a gradient
/// at curvature `1e-3` (cubic share `2.1e8`, still eight orders past the withdrawn refusal at
/// `1.875`). It is not asked at `1e-7`: there the mode response `−H⁻¹Sβ` at `β = (0.7, −1.3)` puts
/// the drift term `½tr(H⁻¹ D_β H[·])` near `0.35/σ² = 3.5e13`, and the envelope tripwire withholds
/// a gradient predicting that √ε-step change whatever the record says.
#[test]
pub(crate) fn a_fold_record_refuses_only_an_unresolved_curvature_2765() {
    let identity = Array2::<f64>::eye(2);
    let unresolved = grade_inner_mode_fold(
        &InvertedSpan {
            basis: identity.clone(),
            eigenvalues: vec![0.0, 5.0],
        },
        1.0,
        Some(&|_| panic!("an unresolved curvature is refused before t3 is priced")),
    )
    .expect("the rounding band grades without pricing");
    assert!(!unresolved.is_valid(), "{unresolved}");
    assert_eq!(
        (unresolved.third_derivative, unresolved.cubic_correction, unresolved.completion),
        (None, None, None),
        "nothing is priced below the band: {unresolved}"
    );

    let soft = grade_inner_mode_fold(
        &InvertedSpan {
            basis: identity,
            eigenvalues: vec![1.0e-7, 5.0],
        },
        1.0,
        Some(&|direction| Ok((direction[0].powi(3), CompletionShare::Priced))),
    )
    .expect("a resolved curvature is graded");
    assert!(soft.is_valid(), "a large cubic share is recorded, not refused: {soft}");
    let correction = soft.cubic_correction.expect("the cubic share is priced with t3");
    assert_relative_eq!(correction, 5.0 / (24.0 * 1.0e-21), max_relative = 1e-12);
    assert_eq!(soft.completion, Some(CompletionShare::Priced));

    for mode in [EvalMode::ValueOnly, EvalMode::ValueAndGradient] {
        let recorded = reml_laml_evaluate(
            &fold_fixture_solution([1.0e-7, 5.0], Box::new(ModeResponseLinearDrift)),
            &[0.0],
            mode,
            None,
        )
        .unwrap_or_else(|error| {
            panic!("{mode:?}: a resolved soft mode is recorded, not refused, got {error}")
        });
        assert!(recorded.cost.is_finite(), "{mode:?}: the value is published, got {}", recorded.cost);
    }

    let mut graded = reml_laml_evaluate(
        &fold_fixture_solution([1.0e-3, 5.0], Box::new(ModeResponseLinearDrift)),
        &[0.0],
        EvalMode::ValueAndGradient,
        None,
    )
    .unwrap_or_else(|error| panic!("a resolved soft mode is recorded, not refused, got {error}"));
    let gradient = graded
        .gradient_for_mode(EvalMode::ValueAndGradient, 1)
        .unwrap_or_else(|reason| panic!("the evaluation hands its caller a gradient: {reason}"));
    assert!(
        gradient.iter().all(|entry| entry.is_finite()),
        "the published gradient is finite: {gradient}"
    );
}

/// gam#2765 / gam#979: a curvature that does not move with `β` (`t₃ ≡ 0`) never refuses above its
/// rounding band, however soft: the Laplace integral of a quadratic objective is exact.
#[test]
pub(crate) fn a_curvature_that_does_not_move_never_refuses_above_its_rounding_band_2765() {
    for weakest in [1.0e-3, 1.0e-7, 1.0e-10] {
        let result = reml_laml_evaluate(
            &fold_fixture_solution([weakest, 5.0], Box::new(NoDrift)),
            &[0.0],
            EvalMode::ValueOnly,
            None,
        )
        .unwrap_or_else(|error| {
            panic!("curvature {weakest:e}: a quadratic objective is not a fold, got {error}")
        });
        assert!(result.cost.is_finite(), "curvature {weakest:e}: cost {}", result.cost);
    }
}

/// The fixture both gam#2765 engine tests read.
///
/// A Gaussian quadratic in three coefficients with two correlated inequality rows `Aβ ≥ b`. The
/// first row's bound is the unconstrained mode's value at [`Self::switch`], so the constrained
/// mode is on that row's face on one side of the switch and interior on the other, and crossing
/// it changes the DIMENSION of the active face. The second row keeps half a posterior standard
/// deviation of slack there, so it never activates over the range either test walks.
struct ConeFaceSwitchFixture {
    xtx: Array2<f64>,
    s1: Array2<f64>,
    s2: Array2<f64>,
    xty: Array1<f64>,
    rows: Array2<f64>,
    bounds: Array1<f64>,
    switch: [f64; 2],
    /// Whether the criterion profiles the Gaussian scale out. At fixed dispersion the term
    /// truncates the objective's own posterior; at profiled dispersion it truncates `N(·, φ̂M⁻¹)`
    /// and `φ̂` moves with ρ (gam#3234).
    profiled: bool,
    /// `c` of the further summand `−½c(a₀ᵀβ − b₀)²` of the objective, on the first row.
    dent: f64,
}

impl ConeFaceSwitchFixture {
    fn new() -> Self {
        let xtx = array![[10.0, 2.0, 1.0], [2.0, 8.0, 0.5], [1.0, 0.5, 6.0]];
        let s1 = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 0.0]];
        let s2 = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let xty = array![5.0, 3.0, 2.0];
        let rows = array![[1.0, -0.4, 0.2], [0.3, 1.0, -0.5]];
        let switch = [0.5_f64, 0.3];
        let mut h = xtx.clone();
        h.scaled_add(switch[0].exp(), &s1);
        h.scaled_add(switch[1].exp(), &s2);
        let op = DenseSpectralOperator::from_symmetric(&h)
            .expect("the fixture precision is positive definite");
        let free = op.solve(&xty);
        let second = rows.row(1).to_owned();
        let second_sd = second.dot(&op.solve(&second)).sqrt();
        let bounds = array![rows.row(0).dot(&free), second.dot(&free) - 0.5 * second_sd];
        Self {
            xtx,
            s1,
            s2,
            xty,
            rows,
            bounds,
            switch,
            profiled: false,
            dent: 0.0,
        }
    }

    /// The first row binds, one posterior standard deviation from the free mode, and the
    /// objective curves down across it. The further summand and its slope vanish on the row's
    /// face, so the mode and its multiplier `μ = 1/sd` stay. The curvature across the row falls
    /// from `1/sd²` to `−2μ²`, which the term lifts (gam#3173).
    fn dented(profiled: bool) -> Self {
        let mut fixture = Self { profiled, ..Self::new() };
        let row = fixture.rows.row(0).to_owned();
        let variance = row.dot(&fixture.factor(&fixture.switch).solve(&row));
        fixture.bounds[0] += variance.sqrt();
        fixture.dent = 3.0 / variance;
        fixture
    }

    /// The same fixture with the Gaussian scale profiled out.
    fn profiled() -> Self {
        Self {
            profiled: true,
            ..Self::new()
        }
    }

    fn precision(&self, rho: &[f64]) -> Array2<f64> {
        let mut h = self.xtx.clone();
        h.scaled_add(rho[0].exp(), &self.s1);
        h.scaled_add(rho[1].exp(), &self.s2);
        h
    }

    fn factor(&self, rho: &[f64]) -> DenseSpectralOperator {
        DenseSpectralOperator::from_symmetric(&self.precision(rho))
            .expect("the fixture precision is positive definite")
    }

    /// The constrained mode: the one active set of the strictly convex quadratic whose multipliers
    /// are nonnegative and whose other rows are feasible.
    fn constrained_mode(&self, rho: &[f64]) -> (Array1<f64>, Vec<usize>) {
        let op = self.factor(rho);
        let free = op.solve(&self.xty);
        for active in [vec![], vec![0], vec![1], vec![0, 1]] {
            let beta = if active.is_empty() {
                free.clone()
            } else {
                let face = self.rows.select(ndarray::Axis(0), &active);
                let normals = op.solve_multi(&face.t().to_owned());
                let deficit = &self.bounds.select(ndarray::Axis(0), &active) - &face.dot(&free);
                let multipliers = DenseSpectralOperator::from_symmetric(&face.dot(&normals))
                    .expect("the fixture rows are independent")
                    .solve(&deficit);
                if multipliers.iter().any(|&multiplier| multiplier < 0.0) {
                    continue;
                }
                &free + &normals.dot(&multipliers)
            };
            let slack = &self.rows.dot(&beta) - &self.bounds;
            if (0..self.rows.nrows()).all(|row| active.contains(&row) || slack[row] > 0.0) {
                return (beta, active);
            }
        }
        panic!("a strictly convex quadratic has a KKT active set at {rho:?}")
    }

    /// The engine's evaluation at this ρ, with the constrained Laplace term priced or not.
    ///
    /// `priced` installs what `InnerAssembly::build` installs in production: the term at this
    /// mode, the criterion's log-determinant taken on the precision the term publishes, and `M`
    /// left as the system the mode response is differentiated through. `!priced` is the face
    /// criterion the term replaces, kept here as the control the bounds are shown to fail on.
    fn evaluate(&self, rho: &[f64], request: EvalMode, priced: bool) -> RemlLamlResult {
        use crate::model_types::ActiveLinearConstraintBlock;

        let (beta, active) = self.constrained_mode(rho);
        let gradient = self.precision(rho).dot(&beta) - &self.xty;
        let mut solution = build_gaussian_solution_at_beta(rho, beta, false);
        if !self.profiled {
            solution.dispersion = DispersionHandling::Fixed {
                phi: 1.0,
                include_logdet_h: true,
                include_logdet_s: true,
            };
        }
        // The builder differences `log|S|₊` numerically, and its second difference carries a
        // rounding error near 1e-6, the size of the disagreement graded here. `S₁` and `S₂` act on
        // disjoint coefficients, so `log|S|₊` is `Σ_k rank(S_k)·ρ_k` plus a constant: its first
        // derivatives are the ranks and its second derivatives vanish.
        solution.penalty_logdet = PenaltyLogdetDerivs {
            value: solution.penalty_logdet.value,
            first: solution
                .penalty_coords
                .iter()
                .map(|coordinate| coordinate.rank() as f64)
                .collect(),
            second: Some(Array2::zeros((rho.len(), rho.len()))),
        };
        if !active.is_empty() {
            solution.active_constraints = Some(Arc::new(ActiveLinearConstraintBlock {
                a: self.rows.select(ndarray::Axis(0), &active),
            }));
        }
        if priced {
            // The production producer reads `φ̂` from this same function, from the same four
            // quantities, so the posterior the term truncates and the one the criterion's
            // `½ν·log(2πφ̂)` prices are one posterior (gam#3234).
            let profiled_scale = self.profiled.then(|| {
                profiled_gaussian_scale(
                    solution.log_likelihood,
                    solution.penalty_quadratic,
                    solution.n_observations,
                    solution.nullspace_dim,
                    solution.dp_floor_scale,
                )
                .expect("the fixture leaves residual degrees of freedom")
                .scale
            });
            let input = ConeNormalizerInput {
                rows: self.rows.clone(),
                bounds: self.bounds.clone(),
                gradient,
                gradient_motion: ConeGradientMotion::Stationary,
                constraint_motion: None,
                profiled_scale,
            };
            let first = self.rows.slice(ndarray::s![0..1, ..]);
            let precision = self.precision(rho) - &(first.t().dot(&first) * self.dent);
            let (term, lambda) = ConeNormalizerTerm::price(&input, &solution.beta, &precision)
                .unwrap_or_else(|refusal| {
                    panic!("the fixture's constrained mode prices its term at {rho:?}: {refusal}")
                });
            assert_eq!(
                term.laplace.pair_loads().ncols() > 1,
                self.dent > 0.0,
                "the term lifts a curvature exactly where the objective curves down, at {rho:?}"
            );
            solution.mode_response_op = Some(Arc::new(
                DenseSpectralOperator::from_symmetric(&precision).expect("a finite precision"),
            ));
            solution.hessian_op = Arc::new(
                DenseSpectralOperator::from_symmetric_with_mode(
                    &lambda,
                    PseudoLogdetMode::PositiveDefinite,
                )
                .expect("Λ = M + AᵀT̃A is positive definite at a strict cone minimum"),
            );
            solution.cone_normalizer = Some(Arc::new(term));
        }
        reml_laml_evaluate(&solution, rho, request, None)
            .unwrap_or_else(|error| panic!("the fixture evaluates at {rho:?}: {error}"))
    }

    fn cost(&self, rho: &[f64], priced: bool) -> f64 {
        self.evaluate(rho, EvalMode::ValueOnly, priced).cost
    }

    fn gradient(&self, rho: &[f64], priced: bool) -> Array1<f64> {
        self.evaluate(rho, EvalMode::ValueAndGradient, priced)
            .gradient
            .expect("an exact quadratic mode publishes its gradient")
    }

    fn hessian(&self, rho: &[f64], priced: bool) -> Array2<f64> {
        let evaluated = self.evaluate(rho, EvalMode::ValueGradientHessian, priced);
        match evaluated.hessian {
            gam_problem::HessianValue::Dense(hessian) => hessian,
            gam_problem::HessianValue::Operator(_) | gam_problem::HessianValue::Unavailable => {
                panic!("the fixture assembles a dense outer Hessian at {rho:?}")
            }
        }
    }

    fn displaced(&self, rho: &[f64], coordinate: usize, step: f64) -> Vec<f64> {
        let mut moved = rho.to_vec();
        moved[coordinate] += step;
        moved
    }
}

/// The slope of `f` at zero from central differences at steps `h` and `h/2`, Richardson-combined,
/// with a bar of the two estimates' disagreement plus the rounding the coarse one amplifies.
fn richardson(f: &dyn Fn(f64) -> f64, h: f64) -> (f64, f64) {
    let (plus, minus) = (f(h), f(-h));
    let coarse = (plus - minus) / (2.0 * h);
    let fine = (f(0.5 * h) - f(-0.5 * h)) / h;
    let rounding = f64::EPSILON * (plus.abs() + minus.abs()) / h;
    ((4.0 * fine - coarse) / 3.0, (fine - coarse).abs() + 4.0 * rounding)
}

/// gam#2765: the constrained Laplace term through the engine, next to a switch of the active set.
///
/// For a quadratic the cone-integrated criterion is `F(β*) + L − ½log|S|₊` with `L = ½ln|M| + C`
/// the log-normalizer of the Laplace integral over the cone, which the engine prices as
/// `½log|Λ|` on the installed precision `Λ = M + AᵀT̃A` plus the term's own share. `L` is smooth
/// in ρ across the switch where the face criterion is not, so central differences of the engine's
/// cost may straddle it.
///
/// At two points closer to the switch than either difference step, one on each side, and at two
/// whose stencils stay on one side, the analytic gradient must match central differences of the
/// cost and the analytic Hessian central differences of the analytic gradient. Where a stencil
/// stays on one side, the term's share of the Hessian must also match central differences of its
/// share of the gradient, and the criterion without it must match its own. The term's share of
/// each gradient entry must exceed its agreement bar, so a wrong derivative of the term cannot
/// pass.
#[test]
pub(crate) fn the_cone_normalizer_outer_derivatives_match_central_differences_at_a_face_switch_2765() {
    assert_cone_outer_derivatives_match_central_differences(ConeFaceSwitchFixture::new());
}

/// gam#3234: the same central-difference check at PROFILED dispersion, where `φ̂` moves with ρ and
/// the term's Hessian carries the scale's second-order channel. The criterion used to declare no
/// Hessian here; it now publishes one, and it must be the derivative of its own gradient.
///
/// Only where a stencil stays on one face. `φ̂` is read off the face criterion's deviance, whose
/// second derivative jumps where the active set changes, and the Laplace term's smoothing of the
/// face kink does not reach it: across the switch the profiled criterion is `C¹`, so there its
/// gradient is differenced and its Hessian is not. Measured on this fixture: on the four
/// one-sided stencils every Hessian entry agrees with its differences to about 1e-11 relative,
/// while the two straddling stencils read the average of the two faces' Hessians, off each
/// face's own by an equal and opposite 4.7e-5 on `[0,0]`.
#[test]
pub(crate) fn the_profiled_cone_normalizer_outer_hessian_matches_central_differences_3234() {
    assert_cone_outer_derivatives_match_central_differences(ConeFaceSwitchFixture::profiled());
}

fn assert_cone_outer_derivatives_match_central_differences(fixture: ConeFaceSwitchFixture) {
    // The fixed-dispersion criterion is twice differentiable across the switch (the term
    // smooths the face kink); the profiled one is not (see the #3234 test).
    let hessian_crosses_the_switch = !fixture.profiled;
    let step = 1.0e-2;
    let offset = 0.25 * step;
    let switch = fixture.switch;
    // Two points closer to the switch than either difference step, so their stencils straddle it,
    // and two whose stencils stay on one side.
    let points = [
        ("below", [switch[0] - offset, switch[1]]),
        ("above", [switch[0] + offset, switch[1]]),
        ("far below", [switch[0] - 20.0 * step, switch[1]]),
        ("far above", [switch[0] + 20.0 * step, switch[1]]),
    ];
    let (below_active, above_active) = (
        fixture.constrained_mode(&points[0].1).1,
        fixture.constrained_mode(&points[1].1).1,
    );
    let mut failures = Vec::new();
    if below_active.contains(&0) == above_active.contains(&0) {
        failures.push(format!(
            "the near points do not sit on either side of the first row's switch: \
             {below_active:?} / {above_active:?}"
        ));
    }
    for (name, point) in points {
        let active = fixture.constrained_mode(&point).1;
        // The stencil stays on the point's face when every difference point keeps its active rows;
        // only then is the unpriced criterion, whose gradient kinks at the switch, differentiable
        // across the stencil.
        let one_sided = (0..point.len()).all(|coordinate| {
            [step, -step, 0.5 * step, -0.5 * step].iter().all(|&t| {
                fixture
                    .constrained_mode(&fixture.displaced(&point, coordinate, t))
                    .1
                    == active
            })
        });
        eprintln!(
            "[2765-ENGINE] {name} rho={point:?} active={active:?} one_sided_stencil={one_sided}"
        );
        let gradient = fixture.gradient(&point, true);
        let unpriced = fixture.gradient(&point, false);
        let hessian = fixture.hessian(&point, true);
        let unpriced_hessian = fixture.hessian(&point, false);
        for coordinate in 0..point.len() {
            let (fd, bar) = richardson(
                &|t| fixture.cost(&fixture.displaced(&point, coordinate, t), true),
                step,
            );
            let share = gradient[coordinate] - unpriced[coordinate];
            eprintln!(
                "[2765-ENGINE] {name} coordinate={coordinate} gradient={:.12e} fd={fd:.12e} \
                 bar={bar:.3e} term_share={share:.6e}",
                gradient[coordinate]
            );
            if (gradient[coordinate] - fd).abs() > bar {
                failures.push(format!(
                    "{name} gradient {coordinate}: {} against {fd} (bar {bar})",
                    gradient[coordinate]
                ));
            }
            if share.abs() <= bar {
                failures.push(format!(
                    "{name} term share {coordinate}: {share} within the bar {bar}"
                ));
            }
            for row in 0..point.len() {
                let (fd, bar) = richardson(
                    &|t| fixture.gradient(&fixture.displaced(&point, coordinate, t), true)[row],
                    step,
                );
                let (share_fd, share_bar) = richardson(
                    &|t| {
                        let moved = fixture.displaced(&point, coordinate, t);
                        fixture.gradient(&moved, true)[row] - fixture.gradient(&moved, false)[row]
                    },
                    step,
                );
                let (base_fd, base_bar) = richardson(
                    &|t| fixture.gradient(&fixture.displaced(&point, coordinate, t), false)[row],
                    step,
                );
                let share_hessian = hessian[[row, coordinate]] - unpriced_hessian[[row, coordinate]];
                eprintln!(
                    "[2765-ENGINE] {name} hessian[{row},{coordinate}]={:.12e} fd={fd:.12e} \
                     bar={bar:.3e} | term {share_hessian:.12e} fd={share_fd:.12e} \
                     bar={share_bar:.3e} | unpriced {:.12e} fd={base_fd:.12e} bar={base_bar:.3e}",
                    hessian[[row, coordinate]],
                    unpriced_hessian[[row, coordinate]]
                );
                if (one_sided || hessian_crosses_the_switch)
                    && (hessian[[row, coordinate]] - fd).abs() > bar
                {
                    failures.push(format!(
                        "{name} hessian [{row},{coordinate}]: {} against {fd} (bar {bar})",
                        hessian[[row, coordinate]]
                    ));
                }
                if one_sided && (share_hessian - share_fd).abs() > share_bar {
                    failures.push(format!(
                        "{name} term hessian [{row},{coordinate}]: {share_hessian} against \
                         {share_fd} (bar {share_bar})"
                    ));
                }
                if one_sided && (unpriced_hessian[[row, coordinate]] - base_fd).abs() > base_bar {
                    failures.push(format!(
                        "{name} unpriced hessian [{row},{coordinate}]: {} against {base_fd} \
                         (bar {base_bar})",
                        unpriced_hessian[[row, coordinate]]
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// gam#3173: a mode whose objective curves down across its binding row has a term of finite size,
/// and the criterion's derivatives there are those of its value. The lift adds the second drift
/// of the precision, read on loads of its own, to the outer Hessian.
#[test]
pub(crate) fn the_cone_normalizer_outer_derivatives_hold_where_a_normal_curvature_is_lifted_3173() {
    let step = 1.0e-2;
    for profiled in [false, true] {
        let fixture = ConeFaceSwitchFixture::dented(profiled);
        for point in [fixture.switch, [-0.4, 1.0]] {
            assert_eq!(fixture.constrained_mode(&point).1, vec![0], "the first row alone binds");
            let gradient = fixture.gradient(&point, true);
            let hessian = fixture.hessian(&point, true);
            for coordinate in 0..point.len() {
                let cost = |t| fixture.cost(&fixture.displaced(&point, coordinate, t), true);
                let (slope, bar) = richardson(&cost, step);
                assert!(
                    (gradient[coordinate] - slope).abs() <= bar,
                    "profiled {profiled}, {point:?}, gradient {coordinate}: {} against {slope} \
                     (bar {bar})",
                    gradient[coordinate]
                );
                for row in 0..point.len() {
                    let entry =
                        |t| fixture.gradient(&fixture.displaced(&point, coordinate, t), true)[row];
                    let (slope, bar) = richardson(&entry, step);
                    assert!(
                        (hessian[[row, coordinate]] - slope).abs() <= bar,
                        "profiled {profiled}, {point:?}, hessian [{row},{coordinate}]: {} against \
                         {slope} (bar {bar})",
                        hessian[[row, coordinate]]
                    );
                }
            }
        }
    }
}

/// gam#2765 / gam#3234: across a change of the active face's DIMENSION the constrained criterion
/// moves by what a continuous function can move over that gap, and the face determinant it
/// replaces cannot.
///
/// Over `[ρ_s − δ, ρ_s + δ]` a criterion differentiable on the closed interval satisfies
/// `|V(ρ_s+δ) − V(ρ_s−δ)| ≤ 2δ·max|V'| + 4δ²·max|V''|`: the mean value theorem bounds the
/// increment by `2δ` times the largest slope on the interval, and a second application bounds
/// that slope by the larger of the two ENDPOINT slopes plus `2δ` times the largest curvature.
/// Both factors are read from the engine's own analytic gradient and Hessian at the two
/// endpoints, the only points the criterion is evaluated at; nothing in the bound is a literal.
///
/// What it is measured against is exact. For a unit row `a` and `Z` an orthonormal basis of its
/// orthogonal complement, `det(M) = det(ZᵀMZ)/(aᵀM⁻¹a)`, so a criterion priced on the active
/// face's free subspace rises by `½log(aᵀM⁻¹a)` at the instant that row activates — a step that
/// does not shrink with `δ`, because it is not a rate. The test reports that step beside the
/// bound and requires the bound to be the smaller of the two at both gaps: a bound no criterion
/// can fail measures nothing.
#[test]
pub(crate) fn the_constrained_criterion_moves_continuously_across_a_face_dimension_change_2765() {
    let fixture = ConeFaceSwitchFixture::new();
    let switch = fixture.switch;
    // The step the face determinant takes when the first row activates, in closed form at the
    // switch: `½log(aᵀM⁻¹a)` on that row at unit scale.
    let row = fixture.rows.row(0).to_owned();
    let unit_row = &row / row.dot(&row).sqrt();
    let face_step = 0.5
        * fixture
            .factor(&switch)
            .solve(&unit_row)
            .dot(&unit_row)
            .ln()
            .abs();
    let mut failures = Vec::new();
    for delta in [1.0e-2, 2.5e-3] {
        let below = [switch[0] - delta, switch[1]];
        let above = [switch[0] + delta, switch[1]];
        let (below_active, above_active) = (
            fixture.constrained_mode(&below).1,
            fixture.constrained_mode(&above).1,
        );
        if below_active.len() == above_active.len() {
            failures.push(format!(
                "delta {delta:e}: the two points do not straddle a face-dimension change: \
                 {below_active:?} / {above_active:?}"
            ));
            continue;
        }
        let increment = fixture.cost(&above, true) - fixture.cost(&below, true);
        let slope = fixture.gradient(&below, true)[0]
            .abs()
            .max(fixture.gradient(&above, true)[0].abs());
        let curvature = fixture.hessian(&below, true)[[0, 0]]
            .abs()
            .max(fixture.hessian(&above, true)[[0, 0]].abs());
        let bound = 2.0 * delta * slope + 4.0 * delta * delta * curvature;
        eprintln!(
            "[3234-SWITCH] delta={delta:e} increment={increment:.9e} bound={bound:.9e} \
             face_step={face_step:.9e} slope={slope:.6e} curvature={curvature:.6e} \
             active={below_active:?}->{above_active:?}"
        );
        if increment.abs() > bound {
            failures.push(format!(
                "delta {delta:e}: the constrained criterion moved {increment:e} across the \
                 switch, above what a continuous criterion can move over that gap, {bound:e}"
            ));
        }
        if face_step <= bound {
            failures.push(format!(
                "delta {delta:e}: the face determinant's step {face_step:e} is within the bound \
                 {bound:e}, so this bound cannot detect the discontinuity it exists to detect"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// gam#3234: at profiled Gaussian dispersion the constrained criterion's gradient is still the
/// derivative of its value across a change of the active face's dimension, and the value still
/// moves by what a continuous function can move over that gap.
///
/// The term truncates the posterior the scale describes, `N(·, φ̂M⁻¹)`, and `φ̂ = D_p/ν` moves
/// with every outer coordinate. Two channels therefore reach the term: the family's own precision
/// drift, and the scale, which rescales the precision and the KKT gradient together. If the
/// second were dropped the gradient would be the derivative of a criterion evaluated at a frozen
/// scale — a different function of ρ — so the test differences the criterion's own COST, with
/// stencils that straddle the switch, and requires the analytic gradient to match.
///
/// The continuity bound is the gradient's own: over `[ρ_s − δ, ρ_s + δ]` the mean value theorem
/// gives `|ΔV| ≤ 2δ·max|V'|`, and a second application bounds the interior slope by the larger
/// endpoint slope plus `2δ` times the interior curvature, which the two endpoint gradients
/// measure as their own secant `|g₊ − g₋|/(2δ)`. Nothing in it is a literal. The face
/// determinant's step `½log(aᵀM⁻¹a)` must exceed it, so a bound that could not detect that step
/// is itself a failure.
#[test]
pub(crate) fn the_profiled_constrained_criterion_is_differentiable_across_a_face_switch_3234() {
    let fixture = ConeFaceSwitchFixture::profiled();
    let switch = fixture.switch;
    let row = fixture.rows.row(0).to_owned();
    let unit_row = &row / row.dot(&row).sqrt();
    let face_step = 0.5
        * fixture
            .factor(&switch)
            .solve(&unit_row)
            .dot(&unit_row)
            .ln()
            .abs();
    let step = 1.0e-2;
    let offset = 0.25 * step;
    let mut failures = Vec::new();
    for (name, point) in [
        ("below", [switch[0] - offset, switch[1]]),
        ("above", [switch[0] + offset, switch[1]]),
    ] {
        let gradient = fixture.gradient(&point, true);
        let unpriced = fixture.gradient(&point, false);
        for coordinate in 0..point.len() {
            let (fd, bar) = richardson(
                &|t| fixture.cost(&fixture.displaced(&point, coordinate, t), true),
                step,
            );
            let share = gradient[coordinate] - unpriced[coordinate];
            eprintln!(
                "[3234-PROFILED] {name} coordinate={coordinate} gradient={:.12e} fd={fd:.12e} \
                 bar={bar:.3e} term_share={share:.6e}",
                gradient[coordinate]
            );
            if (gradient[coordinate] - fd).abs() > bar {
                failures.push(format!(
                    "{name} gradient {coordinate}: {} against {fd} (bar {bar})",
                    gradient[coordinate]
                ));
            }
            if share.abs() <= bar {
                failures.push(format!(
                    "{name} term share {coordinate}: {share} within the bar {bar}"
                ));
            }
        }
    }
    for delta in [1.0e-2, 2.5e-3] {
        let below = [switch[0] - delta, switch[1]];
        let above = [switch[0] + delta, switch[1]];
        let (below_active, above_active) = (
            fixture.constrained_mode(&below).1,
            fixture.constrained_mode(&above).1,
        );
        if below_active.len() == above_active.len() {
            failures.push(format!(
                "delta {delta:e}: the two points do not straddle a face-dimension change: \
                 {below_active:?} / {above_active:?}"
            ));
            continue;
        }
        let increment = fixture.cost(&above, true) - fixture.cost(&below, true);
        let (slope_below, slope_above) = (
            fixture.gradient(&below, true)[0],
            fixture.gradient(&above, true)[0],
        );
        let bound = 2.0 * delta * slope_below.abs().max(slope_above.abs())
            + 2.0 * delta * (slope_above - slope_below).abs();
        eprintln!(
            "[3234-PROFILED] delta={delta:e} increment={increment:.9e} bound={bound:.9e} \
             face_step={face_step:.9e} slopes={slope_below:.6e},{slope_above:.6e} \
             active={below_active:?}->{above_active:?}"
        );
        if increment.abs() > bound {
            failures.push(format!(
                "delta {delta:e}: the profiled constrained criterion moved {increment:e} across \
                 the switch, above what a continuous criterion can move over that gap, {bound:e}"
            ));
        }
        if face_step <= bound {
            failures.push(format!(
                "delta {delta:e}: the face determinant's step {face_step:e} is within the bound \
                 {bound:e}, so this bound cannot detect the discontinuity it exists to detect"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}


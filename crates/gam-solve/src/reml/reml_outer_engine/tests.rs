//! Unit tests for the REML outer engine.
//!
//! The single declaration of this module (`reml_outer_engine.rs`) is
//! `#[cfg(test)] mod tests;`, so the file is test-only. Declaring that scope
//! here with an inner attribute makes it a claim the compiler enforces rather
//! than a claim in a filename.
#![cfg(test)]

use super::*;

use approx::assert_relative_eq;
use gam_problem::{BlockLocalDrift, ContractedPsiSecondOrder};
use ndarray::array;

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

/// `H(s, t) = L Lᵀ` with `L = L₀ + sE + tG` has a null space that rotates with `(s, t)` at a
/// fixed rank, and `log|H|₊ = log|LᵀL|` is an ordinary determinant, so its mixed second
/// derivative `tr(M⁻¹M̈) − tr(M⁻¹Ṁ_s M⁻¹Ṁ_t)`, `M = LᵀL`, is exact without a difference. The
/// operator's own `tr(G Ḧ) + Γ-cross(Ḣ_s, Ḣ_t)` must reproduce it, which it cannot while the
/// kernel prices nothing between a kept and a discarded eigenvector.
#[test]
pub(crate) fn rank_deficient_logdet_cross_prices_the_rotating_null_space() {
    let l = array![[1.3, 0.2], [-0.4, 0.9], [0.5, 0.7], [0.1, -0.6]];
    let e = array![[0.3, -0.5], [0.8, 0.1], [-0.2, 0.6], [0.7, 0.4]];
    let g = array![[-0.6, 0.2], [0.1, 0.5], [0.9, -0.3], [0.2, 0.8]];
    let sym = |a: &Array2<f64>, b: &Array2<f64>| {
        let ab = a.dot(&b.t());
        &ab + &ab.t()
    };
    let op = DenseSpectralOperator::from_symmetric_on_identified_subspace(&l.dot(&l.t()), 0)
        .expect("positive semidefinite fixture");
    assert_eq!(op.active_rank(), 2);
    let (h_s, h_t, h_st) = (sym(&e, &l), sym(&g, &l), sym(&e, &g));

    let gram = |a: &Array2<f64>, b: &Array2<f64>| {
        let ab = a.t().dot(b);
        &ab + &ab.t()
    };
    let m = l.t().dot(&l);
    let det = m[[0, 0]] * m[[1, 1]] - m[[0, 1]] * m[[1, 0]];
    let m_inv = array![[m[[1, 1]], -m[[0, 1]]], [-m[[1, 0]], m[[0, 0]]]] / det;
    let trace = |a: &Array2<f64>| a.diag().sum();
    let exact = trace(&m_inv.dot(&gram(&e, &g)))
        - trace(&m_inv.dot(&gram(&l, &e)).dot(&m_inv).dot(&gram(&l, &g)));

    let mean = op.trace_logdet_gradient(&h_st);
    let analytic = mean + op.trace_logdet_hessian_cross(&h_s, &h_t);
    assert_relative_eq!(analytic, exact, epsilon = 1e-12, max_relative = 1e-12);

    // Positive control: `−tr(H⁺Ḣ_s H⁺Ḣ_t)` alone is a different number.
    let kept_only = mean - op.trace_hinv_product_cross(&h_s, &h_t);
    assert!(
        (kept_only - exact).abs() > 1e-2,
        "the fixture must separate the two: kept-only {kept_only}, exact {exact}"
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
// (`fused_logdet_gradient_minus_rank`) never forms that large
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
    let root = array![[s_scalar.sqrt()]];
    let drift = BlockRootDrift { root: root.view(), start: 0, end: 1, scale: lambda };
    let fused = op.fused_logdet_gradient_minus_rank(0, &drift);

    // Compensated (Neumaier) reference over the SAME per-eigenpair terms the
    // fused method sums naively — the ground truth for the gradient value.
    let g_block = op.g_factor.slice(ndarray::s![0..1, ..]);
    let u_block = op.eigenvectors.slice(ndarray::s![0..1, ..]);
    let rg = root.dot(&g_block);
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for j in 0..op.n_dim {
        let s_term: f64 = rg.column(j).iter().map(|&v| v * v).sum();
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
    let root = array![[s_scalar.sqrt()]];
    let drift = BlockRootDrift { root: root.view(), start: 0, end: 1, scale: lambda };
    let fused = op.fused_logdet_hessian_diagonal_block(0, &drift);

    // Compensated (Neumaier) reference over the SAME per-eigenpair fused terms —
    // the ground truth for the diagonal value on this eigendecomposition.
    let u_block = op.eigenvectors.slice(ndarray::s![0..1, ..]);
    let ru = root.dot(&u_block);
    let a_tilde = ru.t().dot(&ru) * lambda;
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
// cancellation the fusion is designed to reduce. `fused_logdet_gradient_minus_rank`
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
    let drift = BlockRootDrift { root: range_root.view(), start: 0, end: width, scale: lambda };
    let fused = op.fused_logdet_gradient_minus_rank(0, &drift);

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
    let rg = range_root.dot(&g_block);
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut proj_mass_total = 0.0_f64;
    for j in 0..op.n_dim {
        let s_term: f64 = rg.column(j).iter().map(|&v| v * v).sum();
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
    let clean = range_root.t().dot(&range_root);
    let mut s_block = clean.clone();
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
    let naive = op.trace_logdet_block_local(&clean, lambda, 0, 2) - 1.0;
    let drift = BlockRootDrift { root: range_root.view(), start: 0, end: 2, scale: lambda };
    let fused = op.fused_logdet_gradient_minus_rank(0, &drift);
    assert!(
        (fused - naive).abs() <= 1.0e-12 * (1.0 + naive.abs()),
        "root-chart fusion must subtract structural rank 1: fused={fused:.15e} naive={naive:.15e}"
    );
}

/// The fused diagonal is `tr(G·A)` plus the cross trace of `A` with itself for a spectrum with a
/// dropped mode too, where that cross trace pairs the kept modes with the dropped one.
#[test]
fn fused_logdet_hessian_diagonal_keeps_the_dropped_mode_coupling() {
    let (c, s) = (0.8, 0.6);
    let rotation = array![[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    let h = (&rotation * &array![3.0, 0.0, 1.0]).dot(&rotation.t());
    let root = array![[1.0, 0.5, -0.3], [0.2, -0.7, 0.4]];
    let drift = BlockRootDrift { root: root.view(), start: 0, end: 3, scale: 0.7 };
    for op in [
        DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::HardPseudo),
        DenseSpectralOperator::from_symmetric_with_structural_rank(&h, 2),
    ] {
        let op = op.expect("a rank-two spectrum");
        assert_eq!(op.active_rank(), 2);
        let part = |root| EigenbasisDrift::Root { penalty: None, root };
        let cross = op.trace_logdet_hessian_crosses(vec![part(drift), part(drift)])[[0, 1]];
        let explicit = drift.scale * op.trace_logdet_block_root(root.view(), 0, 3);
        let fused = op.fused_logdet_hessian_diagonal_block(0, &drift);
        assert_relative_eq!(fused, explicit + cross, max_relative = 1e-12);
    }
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
/// `R` with `RᵀR = s` for a PSD `s`, one row per resolved eigenpair.
fn psd_root(s: &Array2<f64>) -> Array2<f64> {
    let (values, vectors) = s.eigh(faer::Side::Lower).expect("a symmetric matrix decomposes");
    let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&values.to_vec());
    let kept: Vec<usize> = (0..values.len()).filter(|&i| values[i] > band).collect();
    Array2::from_shape_fn((kept.len(), s.nrows()), |(row, col)| {
        values[kept[row]].sqrt() * vectors[[col, kept[row]]]
    })
}

fn assert_weighted_fused_kernel_gate(
    h: &Array2<f64>,
    s_k_full: &[Array2<f64>],
    lambdas: &[f64],
    target: usize,
    exact: f64,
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
    let (det1, _det2) = pld.rho_derivatives(s_k_full, lambdas).unwrap();
    let det1_k = det1[target];
    // This gate is only meaningful when det1[k] is genuinely fractional.
    assert!(
        (det1_k - det1_k.round()).abs() > 1e-6,
        "fixture target det1[{target}]={det1_k:.6e} is (near) integer — not a joint/fractional case"
    );

    // Production naive: full block trace, then subtract the fractional det1.
    let naive = op.trace_logdet_block_local(&s_k_full[target], lambdas[target], 0, p) - det1_k;
    // Production weighted fused.
    let root = psd_root(&s_k_full[target]);
    let drift = BlockRootDrift { root: root.view(), start: 0, end: p, scale: lambdas[target] };
    let (fused, weight_sum) = op.fused_logdet_gradient_weighted_block(0, &drift, ws, 0);

    // (1) The per-direction weights sum to the cost's det derivative.
    assert!(
        (weight_sum - det1_k).abs() <= 1e-9 * (1.0 + det1_k.abs()),
        "Σ_j w_jk must equal det1[k]: got {weight_sum:.9e} vs {det1_k:.9e}"
    );

    // Compensated (Neumaier) reference over the SAME per-eigenpair terms the
    // fused method sums naively — ground truth for the gradient value.
    let g_block = op.g_factor.slice(ndarray::s![0..p, ..]);
    let rg = root.dot(&g_block);
    let direct = root.dot(&op.eigenvectors);
    let through = root.dot(ws).dot(&ws.t().dot(&op.eigenvectors));
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for j in 0..op.n_dim {
        let trace_j = lambdas[target] * rg.column(j).dot(&rg.column(j));
        let w_j = lambdas[target] * through.column(j).dot(&direct.column(j));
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
    // The eigenpairs are common to both, so only the exact value sees an error in how the
    // terms themselves are read.
    assert!(
        (fused - exact).abs() <= 1.0e-12,
        "weighted fused={fused:.12e} but exactly {exact:.12e}"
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
    // The value in exact rational arithmetic.
    let exact = -1.349799629e-6;
    assert_weighted_fused_kernel_gate(&h, &[s0, s1], &lambdas, 0, exact);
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
        log_likelihood: -5.0,
        hessian_op: Arc::new(
            DenseSpectralOperator::from_symmetric(&(assembled + Array2::<f64>::eye(p)))
                .expect("a positive definite Hessian"),
        ),
        beta: Array1::zeros(p),
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(first),
            PenaltyCoordinate::from_dense_root(second),
        ],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 20.0 * rho[0] + 280.0 * rho[1] + 1e-4_f64.ln(),
            first: array![20.0, 280.0],
            second: None,
        },
        n_observations: 1000,
        ..plain_solution()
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
    let root = second_difference_root(width);
    let drift = BlockRootDrift { root: root.view(), start: 0, end: width, scale: lambda0 };
    let fused = op.fused_logdet_gradient_minus_rank(0, &drift);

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

/// Two penalties share one block, at strengths that put the weakest direction of
/// `S_λ` 1.6e16 below its strongest: under the assembled matrix's rounding band, and
/// 1.3e8 below at root scale, where it is resolved. `λ_k·‖R_k W‖²` is each penalty's
/// exact det derivative, its rank, because their ranges are orthogonal. The assembled
/// whitening is one short, which put the gradient ½ above the criterion's slope.
#[test]
fn an_overlapping_penalty_whitening_keeps_the_direction_the_assembled_matrix_loses() {
    let turn = |angle: f64, i: usize, j: usize| {
        let mut g = Array2::<f64>::eye(4);
        let (sin, cos) = angle.sin_cos();
        g[[i, i]] = cos;
        g[[j, j]] = cos;
        g[[i, j]] = -sin;
        g[[j, i]] = sin;
        g
    };
    let q = turn(0.7, 0, 1).dot(&turn(0.4, 1, 2)).dot(&turn(1.1, 2, 3));
    let root = |rows: &[(usize, f64)]| {
        Array2::from_shape_fn((rows.len(), 4), |(row, col)| {
            rows[row].1.sqrt() * q[[col, rows[row].0]]
        })
    };
    // Coefficients 2..6 of 7; the last mode is in neither range.
    let coords = [
        PenaltyCoordinate::from_block_root(root(&[(0, 1.0), (1, 2.7e-6)]), 2, 6, 7),
        PenaltyCoordinate::from_block_root(root(&[(2, 1.0)]), 2, 6, 7),
    ];
    let lambdas = [1.0, 4.3e10];
    let (whitening, first) = overlapping_penalty_whitening(&coords, &lambdas, &[0, 1])
        .expect("both penalties have roots");
    assert_eq!((first, whitening.dim()), (2, (4, 3)));
    let mut assembled = Array2::<f64>::zeros((4, 4));
    for (coord, lambda) in coords.iter().zip(lambdas) {
        assembled += &coord.scaled_block_local(lambda).0;
    }
    let lossy = super::super::penalty_logdet::PenaltyPseudologdet::from_assembled(assembled, None)
        .expect("a PSD penalty decomposes");
    let det1 = |k: usize, w: &Array2<f64>| {
        let through = coords[k].block_local_root().expect("a block root").0.dot(w);
        lambdas[k] * through.iter().map(|value| value * value).sum::<f64>()
    };
    for (k, rank) in [2.0, 1.0].into_iter().enumerate() {
        let got = det1(k, &whitening);
        assert!((got - rank).abs() <= 1.0e-6 * rank, "penalty {k}: {got} against {rank}");
    }
    let short = det1(0, &lossy.w_factor);
    assert!((short - 1.0).abs() < 1.0e-3, "the assembled whitening kept the direction: {short}");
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

// ─── Verification tests for the projected-pseudo-inverse IFT fix ─────
//
// The hypothesis: when the inner KKT residual `r` has spurious noise
// outside `range(S_+)` and H has a near-null eigenvalue in
// `null(S_+)`, the full-H solve `H⁻¹·r` amplifies that noise by
// `1/σ_min(H)`. Routing the IFT correction through
// `(U_S · H_proj⁻¹ · U_Sᵀ)` kills the noise without biasing the
// honest correction. The tests below verify this with synthetic H
// matrices whose eigenstructure we control directly.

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

/// Helper: the inflated-`penalty_logdet` sentinel `InnerSolution` shared by
/// the envelope-tripwire regression tests. They differ only in the
/// dispersion handling and whether a projected KKT residual is attached.
pub(crate) fn build_sentinel_tripwire_solution(
    dispersion: DispersionHandling,
    kkt_residual: Option<ProjectedKktResidual>,
) -> InnerSolution<'static> {
    let hop = Arc::new(DenseSpectralOperator::from_symmetric(&Array2::eye(2)).unwrap());

    InnerSolution {
        log_likelihood: -1.25,
        penalty_quadratic: 0.4,
        hessian_op: hop,
        beta: array![0.5, -0.25],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(Array2::eye(2))],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: array![1.0e20],
            second: Some(array![[0.0]]),
        },
        n_observations: 2,
        dispersion,
        kkt_residual,
        ..plain_solution()
    }
}

fn sparse_operator(h: &Array2<f64>, with_hessian: bool) -> SparseCholeskyOperator {
    let h_sparse = gam_linalg_test_support::dense_to_upper_csc(h);
    let factor = Arc::new(gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap());
    let op = SparseCholeskyOperator::new(factor, 0.0, h.nrows());
    if with_hessian {
        op.with_hessian(Arc::new(h_sparse))
    } else {
        op
    }
}

/// The outer Hessian of `solution`, assembled as the criterion assembles it.
fn assembled_outer_hessian(
    solution: &InnerSolution<'_>,
    lambdas: &[f64],
) -> Result<Array2<f64>, RemlLamlError> {
    let curvature_lambdas: Vec<f64> =
        lambdas.iter().map(|&lambda| rho_curvature_lambda(solution, lambda)).collect();
    let profiled = solution.profiled_scale()?;
    let first = OuterFirstOrder::new(solution, lambdas, &curvature_lambdas, profiled.as_ref())?;
    compute_outer_hessian(&first, None)
}

/// The outer Hessian by its definition: every drift a dense matrix, every trace and solve on its
/// own. The kernel of a penalty subspace must drop nothing the fixture's drifts reach.
fn outer_hessian_by_definition(solution: &InnerSolution<'_>, lambdas: &[f64]) -> Array2<f64> {
    let hop = &*solution.hessian_op;
    let response = solution.mode_response_operator();
    let correct = |drifts: Result<Vec<Option<DriftDerivResult>>, String>| {
        drifts.unwrap().pop().flatten().map_or_else(
            || Array2::zeros((hop.dim(), hop.dim())),
            |drift| drift.into_operator().to_dense(),
        )
    };
    let kernel = solution
        .penalty_subspace_trace
        .as_deref()
        .map(|kernel| kernel.u_s.dot(&kernel.h_proj_inverse).dot(&kernel.u_s.t()));
    let trace = |drift: &Array2<f64>| match &kernel {
        Some(kernel) => kernel.dot(drift).diag().sum(),
        None => hop.trace_logdet_gradient(drift),
    };
    let cross = |left: &Array2<f64>, right: &Array2<f64>| match &kernel {
        Some(kernel) => -kernel.dot(left).dot(&kernel.dot(right)).diag().sum(),
        None => hop.trace_logdet_hessian_cross(left, right),
    };

    let k = lambdas.len();
    let total = k + solution.ext_coords.len();
    let (mut a, mut g, mut frozen) = (Vec::new(), Vec::new(), Vec::new());
    for (penalty, &lambda) in solution.penalty_coords.iter().zip(lambdas) {
        let matrix = penalty.scaled_dense_matrix(lambda);
        g.push(matrix.dot(&solution.beta));
        a.push(0.5 * solution.beta.dot(&g[g.len() - 1]));
        frozen.push(matrix * solution.rho_curvature_scale);
    }
    for coord in &solution.ext_coords {
        a.push(coord.a);
        g.push(coord.g.clone());
        frozen.push(
            hyper_coord_total_drift_result(&coord.drift, None, hop.dim()).into_operator().to_dense(),
        );
    }
    let rho_scale = |index: usize| if index < k { solution.rho_curvature_scale } else { 1.0 };
    let v: Vec<Array1<f64>> =
        g.iter().enumerate().map(|(i, g)| response.solve(&(g * rho_scale(i)))).collect();
    let moving: Vec<Array2<f64>> = frozen
        .iter()
        .zip(&v)
        .map(|(frozen, v)| {
            frozen + &correct(solution.deriv_provider.first(std::slice::from_ref(v)))
        })
        .collect();

    let mut hessian = Array2::<f64>::zeros((total, total));
    for i in 0..total {
        for j in 0..total {
            let pair = match (i.min(j), i.max(j)) {
                (row, column) if column < k => HyperCoordPair {
                    a: if i == j { a[i] } else { 0.0 },
                    g: if i == j { &g[i] * rho_scale(i) } else { Array1::zeros(hop.dim()) },
                    b_mat: if i == j { frozen[i].clone() } else { Array2::zeros((0, 0)) },
                    b_operator: None,
                    ld_s: solution.penalty_logdet.second.as_ref().unwrap()[[row, column]],
                },
                (row, column) if row < k => {
                    solution.rho_ext_pair_fn.as_ref().unwrap()(row, column - k).unwrap()
                }
                (row, column) => {
                    solution.ext_coord_pair_fn.as_ref().unwrap()(row - k, column - k).unwrap()
                }
            };
            let rhs = moving[j].dot(&v[i]) + frozen[i].dot(&v[j]) - &pair.g;
            let second = correct(solution.deriv_provider.second(&[(
                v[i].clone(),
                v[j].clone(),
                response.solve(&rhs),
            )]));
            let second_drift = match (&pair.b_operator, pair.b_mat.nrows()) {
                (Some(operator), _) => second + operator.to_dense(),
                (None, 0) => second,
                (None, _) => second + &pair.b_mat,
            };
            let data_fit = match solution.dispersion {
                DispersionHandling::ProfiledGaussian => {
                    let profile = solution.profiled_scale().unwrap().unwrap();
                    profile.data_fit_second_rate(a[i], a[j], pair.a - g[i].dot(&v[j]))
                }
                DispersionHandling::Fixed { .. } => pair.a - g[i].dot(&v[j]),
            };
            hessian[[i, j]] = data_fit
                + 0.5 * (trace(&second_drift) + cross(&moving[i], &moving[j]) - pair.ld_s);
        }
    }
    hessian
}

fn assert_outer_hessian_matches_its_definition(
    solution: &InnerSolution<'_>,
    lambdas: &[f64],
    tolerance: f64,
) -> Array2<f64> {
    let assembled = assembled_outer_hessian(solution, lambdas).expect("outer Hessian");
    let expected = outer_hessian_by_definition(solution, lambdas);
    assert_eq!(assembled.dim(), expected.dim());
    for ((row, col), &want) in expected.indexed_iter() {
        assert_relative_eq!(
            assembled[[row, col]],
            want,
            epsilon = tolerance,
            max_relative = tolerance
        );
    }
    assembled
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
        &hop,
        &score_derivs,
        drift_apply,
        &r0,
        true,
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

/// The correction for an inner residual `r` carries a gradient taken beside the mode to the
/// gradient at the mode, up to third order in the distance. The coordinate here moves the design
/// of a logistic fit, so its drift of `H` has a family term.
#[test]
fn the_residual_correction_of_a_design_coordinate_is_exact_to_third_order() {
    let x = array![[1.0, 0.4], [1.0, -0.84], [1.0, 1.54], [1.0, 0.32], [1.0, -1.62], [1.0, 0.78]];
    // The coordinate moves the second column by `z`.
    let z = array![0.5, -0.2, 0.7, 1.1, 0.4, -0.6];
    let y = array![1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let ridge = Array2::from_diag(&array![0.4, 0.9]);
    let weighted_gram =
        |weight: &Array1<f64>| x.t().dot(&(&x * &weight.view().insert_axis(ndarray::Axis(1))));
    let mean = |beta: &Array1<f64>| x.dot(beta).mapv(|eta| 1.0 / (1.0 + (-eta).exp()));
    let rate = |beta: &Array1<f64>| (mean(beta) - &y).dot(&z) * beta[1];
    let inner = |beta: &Array1<f64>| {
        let mu = mean(beta);
        let hessian = weighted_gram(&mu.mapv(|m| m * (1.0 - m))) + &ridge;
        let gradient = x.t().dot(&(mu - &y)) + ridge.dot(beta);
        (gradient, Arc::new(DenseSpectralOperator::from_symmetric(&hessian).unwrap()))
    };
    let mut mode = Array1::<f64>::zeros(2);
    for _ in 0..50 {
        let (gradient, hessian) = inner(&mode);
        mode -= &hessian.solve(&gradient);
    }

    let error = |distance: f64| {
        let beta = &mode + &(array![1.0, -0.7] * distance);
        let (gradient, hessian) = inner(&beta);
        let mu = mean(&beta);
        let weight = mu.mapv(|m| m * (1.0 - m));
        let slope = mu.mapv(|m| m * (1.0 - m) * (1.0 - 2.0 * m));
        let moved = &z * beta[1];
        let cross = x.t().dot(&(&weight * &z));
        let mut drift = weighted_gram(&(&slope * &moved));
        for row in 0..2 {
            drift[[row, 1]] += cross[row];
            drift[[1, row]] += cross[row];
        }
        let mut solution = build_sentinel_tripwire_solution(
            DispersionHandling::Fixed {
                phi: 1.0,
                include_logdet_h: false,
                include_logdet_s: false,
            },
            Some(ProjectedKktResidual::from_active_projected(gradient)),
        );
        solution.hessian_op = hessian;
        solution.penalty_coords = Vec::new();
        solution.penalty_logdet =
            PenaltyLogdetDerivs { value_error: 0.0, value: 0.0, first: Array1::zeros(0), second: None };
        solution.deriv_provider = Arc::new(SinglePredictorGlmDerivatives {
            c_array: slope,
            d_array: None,
            x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                x.clone(),
            )),
            mode_response_rhs: None,
        });
        solution.ext_coords = vec![HyperCoord {
            a: rate(&beta),
            g: x.t().dot(&(&weight * &moved)) + array![0.0, (&mu - &y).dot(&z)],
            drift: HyperCoordDrift::from_dense(drift),
            ld_s: 0.0,
            b_depends_on_beta: true,
            is_penalty_like: false,
        }];
        solution.beta = beta;
        let corrected = reml_laml_evaluate(&solution, &[], EvalMode::ValueAndGradient, None)
            .expect("evaluation beside the mode")
            .gradient
            .expect("gradient");
        (corrected[0] - rate(&mode)).abs()
    };
    // A tenth of the distance leaves a thousandth of a third-order error, a hundredth of a second.
    let (far, near) = (error(0.1), error(0.01));
    assert!(near * 300.0 < far, "error {far:e} at 0.1 and {near:e} at 0.01");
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
    let active = ActiveLinearConstraintBlock { a: a_act, sources: None };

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

#[test]
fn a_suppressed_envelope_gradient_is_refused_never_zeroed_979() {
    // A caller that turned the suppressed gradient into zeros handed the outer optimizer a
    // stationary point: BFGS converged on ||g|| = 0 and the screening certificate called it
    // stationary (#979). Every derivative-bearing mode must refuse, and only a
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
    // evaluation and certified |g| = 0; the #979 160x6 survival repro did exactly that (cluster
    // run). The search must instead meet the refusal and return no converged result.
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
pub(crate) fn outer_hessian_with_operator_drifts_and_glm_corrections_matches_its_definition() {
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
        x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
        mode_response_rhs: None,
    };

    let mut solution = InnerSolution {
        log_likelihood: -2.3,
        penalty_quadratic: 0.6,
        hessian_op: hop.clone(),
        beta,
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root)],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: array![0.4],
            second: Some(array![[0.13]]),
        },
        deriv_provider: Arc::new(deriv_provider),
        n_observations: 3,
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
        ..plain_solution()
    };
    let lambdas = [0.2_f64.exp()];
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-10);
    let well_conditioned = array![[1.3, 0.2], [0.2, 2.1]];
    solution.hessian_op =
        factor_joint_hessian(&well_conditioned, PseudoLogdetMode::PositiveDefinite).unwrap();
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-10);

    // Pair construction is allowed to fail (for example, an immutable family
    // workspace can reject a malformed second-order row), and the assembly must
    // return that evidence.
    solution.ext_coord_pair_fn = Some(Arc::new(|ii, jj| {
        Err(format!("pair-workspace-refusal ({ii}, {jj})"))
    }));
    assert_eq!(
        assembled_outer_hessian(&solution, &lambdas).unwrap_err().to_string(),
        "pair-workspace-refusal (0, 0)"
    );
}

/// #740: ψψ pairs read from the direction-contracted hook must give the outer Hessian the pair
/// callback gives. The hook here is the `α`-contraction of the same constant ψψ pairs over two ψ
/// coordinates. The family side of the gate (contracted kernel == per-pair) lives in
/// `bernoulli_contracted_psi_second_order_matches_per_pair_contraction`.
#[test]
pub(crate) fn outer_hessian_from_the_contracted_psi_hook_matches_the_pair_callback() {
    // Both eigenvalues are O(1): a near-singular `H` would drown the ψψ second drift.
    let h = array![[1.3, 0.2], [0.2, 2.1]];
    let hop = Arc::new(DenseSpectralOperator::from_symmetric(&h).unwrap());
    let beta = array![0.4, -0.7];
    let penalty_root = array![[1.2, 0.1], [0.0, 0.8]];
    let ext_drift = array![[0.45, -0.15], [-0.15, 0.35]];
    let x = array![[1.0, 0.2], [-0.4, 1.1], [0.7, -0.8]];
    let c_array = array![0.31, -0.27, 0.19];
    let d_array = array![0.17, -0.11, 0.23];

    // The ψψ pair `(i, j)`, scaled apart per pair so a transposed or shifted column shows. The
    // second drift is O(1), a meaningful share of the ψ diagonal.
    let psi_pair = |i: usize, j: usize| {
        let scale = [1.0_f64, -0.6, 0.45][i + j];
        HyperCoordPair {
            a: 0.09 * scale,
            g: array![0.16, -0.12] * scale,
            b_mat: array![[0.85, 0.30], [0.30, 0.62]] * scale,
            b_operator: None,
            ld_s: -0.05 * scale,
        }
    };

    let build_solution = |with_hook: bool| {
        let deriv_provider = SinglePredictorGlmDerivatives {
            c_array: c_array.clone(),
            d_array: Some(d_array.clone()),
            x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                x.clone(),
            )),
            mode_response_rhs: None,
        };
        let contracted_psi_second_order = with_hook.then(|| {
            Arc::new(move |alpha: &[f64]| {
                let mut contracted = ContractedPsiSecondOrder {
                    objective: Array1::zeros(2),
                    score: Array2::zeros((2, 2)),
                    hessian: Vec::new(),
                    ld_s: Array1::zeros(2),
                };
                for i in 0..2 {
                    let mut drift = Array2::<f64>::zeros((2, 2));
                    for (j, &weight) in alpha.iter().enumerate() {
                        let pair = psi_pair(i, j);
                        contracted.objective[i] += weight * pair.a;
                        contracted.score.row_mut(i).scaled_add(weight, &pair.g);
                        contracted.ld_s[i] += weight * pair.ld_s;
                        drift.scaled_add(weight, &pair.b_mat);
                    }
                    contracted.hessian.push(DriftDerivResult::Dense(drift));
                }
                Ok(Some(contracted))
            }) as ContractedPsiSecondOrderFn
        });
        InnerSolution {
            log_likelihood: -2.3,
            penalty_quadratic: 0.6,
            hessian_op: hop.clone(),
            beta: beta.clone(),
            penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root.clone())],
            penalty_logdet: PenaltyLogdetDerivs {
                value_error: 0.0,
                value: 0.0,
                first: array![0.4],
                second: Some(array![[0.13]]),
            },
            deriv_provider: Arc::new(deriv_provider),
            n_observations: 3,
            dispersion: DispersionHandling::Fixed {
                phi: 1.0,
                include_logdet_h: true,
                include_logdet_s: true,
            },
            ext_coords: [1.0_f64, -0.7]
                .into_iter()
                .map(|scale| HyperCoord {
                    a: -0.21 * scale,
                    g: array![0.33, -0.42] * scale,
                    drift: HyperCoordDrift::from_operator(Arc::new(DenseMatrixHyperOperator {
                        matrix: &ext_drift * scale,
                    })),
                    ld_s: 0.07 * scale,
                    b_depends_on_beta: false,
                    is_penalty_like: false,
                })
                .collect(),
            ext_coord_pair_fn: Some(Arc::new(move |i, j| Ok(psi_pair(i, j)))),
            rho_ext_pair_fn: Some(Arc::new(|_, _| {
                Ok(HyperCoordPair {
                    a: -0.14,
                    g: array![-0.18, 0.22],
                    b_mat: array![[0.05, -0.02], [-0.02, 0.07]],
                    b_operator: None,
                    ld_s: 0.04,
                })
            })),
            contracted_psi_second_order,
            ..plain_solution()
        }
    };

    let rho = [0.2_f64];
    let lambdas = [rho[0].exp()];
    let by_pair = assert_outer_hessian_matches_its_definition(&build_solution(false), &lambdas, 1e-11);
    let mut hooked = build_solution(true);
    hooked.ext_coord_pair_fn = None;
    let by_hook = assembled_outer_hessian(&hooked, &lambdas).unwrap();
    for (hook, pair) in by_hook.iter().zip(&by_pair) {
        assert_relative_eq!(*hook, *pair, epsilon = 1e-12, max_relative = 1e-12);
    }

    // A ψψ block without a source is refused instead of left at zero.
    hooked.contracted_psi_second_order = None;
    let refusal = reml_laml_evaluate(&hooked, &rho, EvalMode::ValueGradientHessian, None)
        .err()
        .expect("a ψψ block without a source must be refused");
    assert!(refusal.to_string().contains("pair callbacks"), "{refusal}");

    // The second drift and the score of a ψψ pair each move the ψ diagonal, so the agreement above
    // covers both.
    let psi_diagonal_without = |zero: fn(&mut HyperCoordPair)| {
        let mut solution = build_solution(false);
        solution.ext_coord_pair_fn = Some(Arc::new(move |i, j| {
            let mut pair = psi_pair(i, j);
            zero(&mut pair);
            Ok(pair)
        }));
        assembled_outer_hessian(&solution, &lambdas).unwrap()[[1, 1]]
    };
    for without in [
        psi_diagonal_without(|pair| pair.b_mat.fill(0.0)),
        psi_diagonal_without(|pair| pair.g.fill(0.0)),
    ] {
        assert!((by_pair[[1, 1]] - without).abs() > 1e-6, "{} against {without}", by_pair[[1, 1]]);
    }
}

#[test]
pub(crate) fn outer_hessian_on_a_rank_two_penalty_subspace_matches_its_definition() {
    // p=4, K=2, r=2 fixture — exercises the full projection K = U_S H_proj⁻¹ U_Sᵀ
    // (the r=1 case below only verifies a trivial 1-D subspace).  Includes a small symmetric off-diagonal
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
    // null components.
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
        x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
        mode_response_rhs: None,
    };

    // Pre-compute log|H_proj|_+ = ln(det(H_proj)) for the correction term.
    let logdet_h_proj = det.ln();

    let beta = array![0.4, -0.7, 0.2, 0.1];
    let solution = InnerSolution {
        log_likelihood: -2.3,
        penalty_quadratic: 0.6,
        hessian_op: hop.clone(),
        beta,
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(penalty_root_0),
            PenaltyCoordinate::from_dense_root(penalty_root_1),
        ],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: array![0.4, -0.2],
            second: Some(array![[0.13, 0.02], [0.02, 0.09]]),
        },
        deriv_provider: Arc::new(deriv_provider),
        hessian_logdet_correction: logdet_h_proj - hop.logdet(),
        penalty_subspace_trace: Some(Arc::new(PenaltySubspaceTrace {
            dropped_basis: Array2::zeros((u_s.nrows(), 0)),
            dropped_eigenvalues: Array1::zeros(0),
            u_s,
            h_proj_inverse,
            logdet_correction: 0.0,
        })),
        n_observations: 4,
        nullspace_dim: 2.0,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ..plain_solution()
    };
    let lambdas = [0.2_f64.exp(), (-0.1_f64).exp()];
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-12);
}

#[test]
pub(crate) fn outer_hessian_on_a_penalty_subspace_with_an_extended_coordinate_matches_its_definition() {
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
        x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
        mode_response_rhs: None,
    };
    let h_proj = h[[1, 1]];

    let solution = InnerSolution {
        log_likelihood: -2.3,
        penalty_quadratic: 0.6,
        hessian_op: hop.clone(),
        beta,
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root)],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: array![0.4],
            second: Some(array![[0.13]]),
        },
        deriv_provider: Arc::new(deriv_provider),
        hessian_logdet_correction: h_proj.ln() - hop.logdet(),
        penalty_subspace_trace: Some(Arc::new(PenaltySubspaceTrace {
            dropped_basis: Array2::zeros((2, 0)),
            dropped_eigenvalues: Array1::zeros(0),
            u_s: array![[0.0], [1.0]],
            h_proj_inverse: array![[1.0 / h_proj]],
            logdet_correction: 0.0,
        })),
        n_observations: 4,
        nullspace_dim: 1.0,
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
        ..plain_solution()
    };
    assert_outer_hessian_matches_its_definition(&solution, &[0.2_f64.exp()], 1e-10);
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

/// A Gaussian penalty confined to a coefficient block stays its root wherever the backend
/// contracts roots, beside a full-width penalty and a narrow extended drift. The coefficients span
/// two column blocks of the factored backends, and the narrow drift lies across their border.
#[test]
pub(crate) fn profiled_gaussian_outer_hessian_matches_its_definition_on_every_backend() {
    let dim = SparseCholeskyOperator::OPERATOR_SOLVE_CHUNK + 6;
    let banded = move |diagonal: f64, slope: f64, off: f64| {
        Array2::from_shape_fn((dim, dim), |(row, col)| match row.abs_diff(col) {
            0 => diagonal + slope * row as f64,
            1 => off,
            _ => 0.0,
        })
    };
    let wave = move |scale: f64, rate: f64| {
        Array1::from_shape_fn(dim, |row| scale * (rate * row as f64 + 0.3).cos())
    };
    let h = banded(2.4, 0.03, 0.4);
    let beta = wave(0.35, 0.7);
    let penalty_root_0 =
        Array2::from_shape_fn((3, dim), |(row, col)| 0.3 * ((row + 1) as f64 * col as f64).sin());
    let mut solution = InnerSolution {
        log_likelihood: -8.0,
        penalty_quadratic: 0.9,
        hessian_op: Arc::new(DenseSpectralOperator::from_symmetric(&h).unwrap()),
        beta,
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(penalty_root_0),
            PenaltyCoordinate::from_block_root(Array2::eye(20) * 0.9, 50, 70, dim),
        ],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: array![0.8, 0.6],
            second: Some(array![[0.11, 0.03], [0.03, 0.17]]),
        },
        n_observations: 320_000,
        nullspace_dim: 1.0,
        dispersion: DispersionHandling::ProfiledGaussian,
        ext_coords: vec![HyperCoord {
            a: -0.21,
            g: wave(0.42, 1.1),
            drift: HyperCoordDrift::from_operator(Arc::new(BlockLocalDrift {
                local: banded(0.45, -0.01, -0.15).slice(ndarray::s![..8, ..8]).to_owned(),
                start: 60,
                end: 68,
                total_dim: dim,
            })),
            ld_s: 0.07,
            b_depends_on_beta: false,
            is_penalty_like: false,
        }],
        ext_coord_pair_fn: Some(Arc::new(move |_, _| {
            Ok(HyperCoordPair {
                a: 0.09,
                g: wave(0.16, 0.4),
                b_mat: banded(0.08, -0.002, 0.03),
                b_operator: None,
                ld_s: -0.05,
            })
        })),
        rho_ext_pair_fn: Some(Arc::new(move |rho, _| {
            let scale = 1.0 + rho as f64;
            Ok(HyperCoordPair {
                a: -0.14 * scale,
                g: wave(0.22, 0.9) * scale,
                b_mat: banded(0.05, 0.001, -0.02) * scale,
                b_operator: None,
                ld_s: 0.04,
            })
        })),
        ..plain_solution()
    };
    let lambdas = [0.2_f64.exp(), (-0.4_f64).exp()];
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-10);
    solution.hessian_op = factor_joint_hessian(&h, PseudoLogdetMode::PositiveDefinite).unwrap();
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-10);
    solution.hessian_op = Arc::new(sparse_operator(&h, true));
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-10);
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
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: Arc::new(op),
        beta: array![beta_hat],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root)],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: array![1.0],
            second: None,
        },
        n_observations: 10,
        // Use Fixed dispersion so the gradient is exactly the
        // Laplace/REML form `½(λβ̂²S β̂ + tr(H⁻¹λS) − tr(S⁺λS))`
        // without the smooth-floor / profiling factors the test
        // would otherwise have to track.
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ..plain_solution()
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
pub(crate) fn fixed_dispersion_firth_cost_subtracts_jeffreys_term() {
    let firth_value = -1.7;

    let solution = InnerSolution {
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: Arc::new(DenseSpectralOperator::from_symmetric(&Array2::eye(2)).unwrap()),
        beta: Array1::zeros(2),
        penalty_coords: Vec::new(),
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: Array1::zeros(0),
            second: None,
        },
        firth: Some(ExactJeffreysTerm::value_only(firth_value)),
        n_observations: 3,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: false,
        },
        ..plain_solution()
    };

    let result = reml_laml_evaluate(&solution, &[], EvalMode::ValueOnly, None).unwrap();
    assert_relative_eq!(result.cost, -firth_value, epsilon = 1e-12);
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
        value_error: 0.0,
        value: log_det_s,
        first: det1,
        second: Some(det2),
    }
}

/// A solution with nothing optional and no coefficients; a test replaces the parts it is about.
pub(crate) fn plain_solution<'dp>() -> InnerSolution<'dp> {
    InnerSolution::new(
        0.0,
        0.0,
        Array1::zeros(0),
        0,
        Arc::new(DenseSpectralOperator::from_symmetric(&Array2::eye(1)).unwrap()),
        Vec::new(),
        PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: Array1::zeros(0),
            second: None,
        },
        DispersionHandling::ProfiledGaussian,
    )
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
        log_likelihood,
        penalty_quadratic: penalty_quad,
        hessian_op: Arc::new(op),
        beta,
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(r1),
            PenaltyCoordinate::from_dense_root(r2),
        ],
        penalty_logdet,
        n_observations: n,
        dispersion: DispersionHandling::ProfiledGaussian,
        ..plain_solution()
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
        log_likelihood,
        penalty_quadratic: penalty_quad,
        hessian_op: Arc::new(op),
        beta,
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(Array2::<f64>::eye(p))],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: (p as f64) * rho,
            first: array![p as f64],
            second: None,
        },
        n_observations: n,
        dispersion: DispersionHandling::ProfiledGaussian,
        ..plain_solution()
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

fn moving_penalty(
    lambda: f64,
    derivative: impl Into<crate::estimate::reml::HyperPenaltyDerivative>,
) -> std::sync::Arc<crate::estimate::reml::PenaltyMotion> {
    let derivative = derivative.into();
    let p = derivative.nrows();
    let motion = crate::estimate::reml::PenaltyMotion::new([(lambda, derivative)], p);
    std::sync::Arc::new(motion.expect("one square derivative and its strength"))
}

/// `S = AᵀA` with `A = [[1, 1], [0, t]]` and `A' = A`, so `S' = 2S`. At `w = (1, −1)/t` the
/// products are `Aw = (0, −1)` and `wᵀS'w = 2`, while `1 + t²` rounds to one and the matrix `S'`
/// has a zero there.
#[test]
fn a_moving_penalty_is_read_off_its_factors_where_it_is_small() {
    let t = 2.0_f64.powi(-30);
    let factor = std::sync::Arc::new(array![[1.0, 1.0], [0.0, t]]);
    let local = gam_terms::basis::PenaltyPsiDerivative {
        matrix: factor.t().dot(&*factor) * 2.0,
        factors: vec![(factor.clone(), factor)],
    };
    let derivative = crate::estimate::reml::HyperPenaltyDerivative::from_embedded(local, 0..2, 2);
    let penalty = moving_penalty(3.0, derivative);
    let w = array![1.0 / t, -1.0 / t];
    assert_eq!(w.dot(&penalty.total.dot(&w)), 0.0);
    assert_eq!(penalty.at(&w), (3.0, array![0.0, -6.0 * t]));

    let design = gam_linalg::matrix::DenseDesignMatrix::from(Array2::<f64>::zeros((1, 2)));
    let drift = DesignDriftOperator {
        x: std::sync::Arc::new(gam_linalg::matrix::DesignMatrix::Dense(design)),
        moved: Vec::new(),
        cross: None,
        curvature: None,
        penalty: Some(penalty),
    };
    let w = w.insert_axis(ndarray::Axis(1));
    assert_eq!(drift.trace_projected_factor(&w), 6.0);
    assert_eq!(drift.projected_matrix(&w), array![[6.0]]);
}

/// `Fᵀ B_τ F` by row chunks, streamed and from the shared `XF`, against the
/// column products `B_τ F`; and the cached trace against the matrix's.
fn assert_design_drift_projections_agree(
    op: &DesignDriftOperator,
    factor: &Array2<f64>,
    column_products: &Array2<f64>,
    band: f64,
    cache: &ProjectedFactorCache,
) {
    let want = factor.t().dot(column_products);
    for got in [
        op.projected_matrix(factor),
        op.projected_matrix_cached(factor, cache),
    ] {
        for (index, &value) in got.indexed_iter() {
            assert!(
                (value - want[index]).abs() <= band,
                "projected entry {index:?}: {value:.15e} vs {:.15e} (band {band:.3e})",
                want[index]
            );
        }
    }
    for trace in [
        op.trace_projected_factor(factor),
        op.trace_projected_factor_cached(factor, cache),
    ] {
        assert!((trace - want.diag().sum()).abs() <= band);
    }
}

/// Contract: `DesignDriftOperator::trace_projected_factor`, which
/// contracts `X_τF` against `XF` row by row, equals `Σ_c f_cᵀ (B_τ f_c)` taken
/// through `mul_vec` one factor column at a time, with the non-Gaussian and
/// Firth summands present.
#[test]
pub(crate) fn design_drift_trace_projected_factor_matches_column_matvecs() {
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
    let op = DesignDriftOperator {
        x: Arc::new(DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x_data))),
        moved: vec![(
            Arc::new(crate::estimate::reml::HyperDesignDerivative::from(x_tau_data)),
            Some(gam_linalg::matrix::SignedWeightsArc::from_array(weights)),
        )],
        cross: None,
        curvature: Some(gam_linalg::matrix::SignedWeightsArc::from_array(c_x_tau_beta)),
        penalty: Some(moving_penalty(1.0, s_tau - hphi)),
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
    let cache = ProjectedFactorCache::default();
    assert_design_drift_projections_agree(&op, &factor, &column_products, band, &cache);
}

/// Contract: a drift through implicit derivatives of a term spanning global
/// columns 1..4 of 5 equals the matrix written out from their dense rows, both by
/// columns and by row chunks (#2735): the design alone, one moving derivative along
/// either axis, a pair with its mixed second derivative, a derivative paired with itself, and
/// coordinates of points, each of which moves one row: alone, two of one point, and two of
/// different points. The cases share a cache, so products kept for one must not reach another.
#[test]
pub(crate) fn design_drift_through_implicit_rows_matches_the_written_out_matrix_2735() {
    use crate::estimate::reml::{HyperDesignDerivative, ImplicitDerivLevel};
    use gam_linalg::matrix::{DenseDesignMatrix, SignedWeightsArc};
    use std::sync::Arc;

    let (n, n_knots, n_axes, p, rank) = (7usize, 3usize, 2usize, 5usize, 3usize);
    let pairs = n * n_knots;
    let wave = |len: usize, base: f64, size: f64, step: f64| {
        Array1::from_shape_fn(len, |k| base + size * (k as f64 * step).sin())
    };
    let implicit = Arc::new(gam_terms::basis::ImplicitDesignPsiDerivative::new(
        wave(pairs, 0.5, 0.2, 0.9),
        wave(pairs, 0.1, 0.8, 0.61),
        wave(pairs, -0.2, 0.5, 0.47),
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
    let derivative = |level: ImplicitDerivLevel| {
        Arc::new(HyperDesignDerivative::from_implicit(Arc::clone(&implicit), level, 1..4, p))
    };
    let weights = |base: f64, size: f64, step: f64| {
        SignedWeightsArc::from_array(wave(n, base, size, step))
    };
    let x = Array2::from_shape_fn((n, p), |(i, j)| {
        ((i * p + j) as f64 * 0.43).cos() + 0.05 * j as f64
    });
    let design = Arc::new(DesignMatrix::Dense(DenseDesignMatrix::from(x.clone())));
    let penalty = Array2::from_shape_fn((p, p), |(i, j)| if i == j { 0.2 } else { 0.03 });
    let factor = Array2::from_shape_fn((p, rank), |(i, k)| ((i * rank + k) as f64 * 0.31).sin());
    let curvature = weights(0.0, 0.3, 1.1);
    let cross_weights = weights(0.6, 0.2, 0.9);
    // `LᵀWR + RᵀWL`.
    let gram = |left: &Array2<f64>, w: &Array1<f64>, right: &Array2<f64>| {
        let half = left.t().dot(&(right * &w.view().insert_axis(ndarray::Axis(1))));
        &half + &half.t()
    };

    let one = |axis: usize| {
        vec![(derivative(ImplicitDerivLevel::First(axis)), Some(weights(0.8, 0.1, 0.5)))]
    };
    let mixed = vec![
        (derivative(ImplicitDerivLevel::First(0)), Some(weights(-0.1, 0.3, 0.7))),
        (derivative(ImplicitDerivLevel::First(1)), Some(weights(0.2, 0.4, 0.3))),
        (derivative(ImplicitDerivLevel::SecondCross(0, 1)), Some(weights(0.8, 0.1, 0.5))),
    ];
    let square = vec![
        (derivative(ImplicitDerivLevel::First(1)), None),
        (derivative(ImplicitDerivLevel::SecondDiag(1)), Some(weights(0.8, 0.1, 0.5))),
    ];
    let cache = ProjectedFactorCache::default();
    for (name, moved, cross) in [
        ("design alone", Vec::new(), None),
        ("first axis", one(0), None),
        ("second axis", one(1), None),
        ("mixed", mixed, Some((0, 1))),
        ("square", square, Some((0, 0))),
    ] {
        let mut want = &penalty + &(gram(&x, &curvature, &x) * 0.5);
        for (moving, w) in &moved {
            if let Some(w) = w {
                want += &gram(&moving.materialize(), w, &x);
            }
        }
        if let Some((a, b)) = cross {
            let (left, right) = (moved[a].0.materialize(), moved[b].0.materialize());
            want += &gram(&left, &cross_weights, &right);
        }
        let op = DesignDriftOperator {
            x: Arc::clone(&design),
            moved,
            cross: cross.map(|(a, b)| (a, b, cross_weights.clone())),
            curvature: Some(curvature.clone()),
            penalty: Some(moving_penalty(1.0, penalty.clone())),
        };
        // Both sides accumulate a few hundred rounded products.
        let scale = want.iter().fold(1.0_f64, |acc, value| acc.max(value.abs()));
        let band = 1.0e3 * f64::EPSILON * scale;
        for got in [op.mul_mat(&Array2::eye(p)), op.to_dense()] {
            for (index, &value) in got.indexed_iter() {
                assert!(
                    (value - want[index]).abs() <= band,
                    "{name}, entry {index:?}: {value:.15e} vs {:.15e} (band {band:.3e})",
                    want[index]
                );
            }
        }
        let columns = want.dot(&factor);
        assert_design_drift_projections_agree(&op, &factor, &columns, band, &cache);
    }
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
        log_likelihood,
        penalty_quadratic: penalty_quad,
        hessian_op: Arc::new(op),
        beta: beta_hat,
        penalty_coords: vec![
            PenaltyCoordinate::from_dense_root(r1),
            PenaltyCoordinate::from_dense_root(r2),
        ],
        penalty_logdet,
        n_observations: n,
        dispersion: DispersionHandling::ProfiledGaussian,
        kkt_residual,
        ..plain_solution()
    }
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
        // β = 0 isolates the log|H| term — penalty quadratic and its
        // ρ-derivative vanish independently of λ, leaving the gradient
        // entirely a `0.5 · tr(K · ∂H/∂ρ)` test.
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: hop,
        beta: array![0.0_f64, 0.0],
        penalty_coords: vec![penalty_coord],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            // S = I has log|S|_+ = 0 with ρ-derivative `rank(S) = p = 2`,
            // independent of ρ.  We disable the log|S| term via
            // `include_logdet_s = false` below so neither value nor
            // first derivative enter the cost or gradient.
            value: 0.0,
            first: array![2.0],
            second: Some(array![[0.0]]),
        },
        hessian_logdet_correction,
        rho_curvature_scale: s,
        n_observations: 10,
        // Fixed-dispersion with logdet_h on, logdet_s off makes the
        // cost reduce to `0.5 · (hop.logdet() + correction)` plus
        // ρ-independent constants.  Pure log|H| derivative test.
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: false,
        },
        ..plain_solution()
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

    let block =
        factor_joint_hessian(&h, PseudoLogdetMode::PositiveDefinite)
            .unwrap();
    assert!(
        block.as_exact_dense_spectral().is_none(),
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

/// FD gate for the base single-predictor GLM first-order curvature drift. The
/// existing coverage only checks dense-vs-operator self-consistency (a shared
/// mis-sign would pass); this pins the actual value against a finite difference
/// of the true GLM Hessian `H(β) = Xᵀ diag(W(η)) X` (logistic: `W = μ(1−μ)`,
/// `μ = σ(η)`, `η = Xβ`). The provider returns `D_β H[−v_k] = −Xᵀ diag(c ⊙ Xv_k) X`
/// with `c = dW/dη = W·(1−2μ)`; the FD reference is built from `W` directly, so a
/// dropped leading minus or a wrong `c` sign fails.
#[test]
pub(crate) fn single_predictor_glm_first_drift_matches_fd() {
    let x = array![[1.0, 0.2], [-0.4, 1.1], [0.7, -0.8]];
    let beta0 = array![0.35, -0.2];
    let sigmoid = |z: f64| 1.0 / (1.0 + (-z).exp());

    let eta = x.dot(&beta0);
    let c: Array1<f64> = eta.mapv(|e| {
        let m = sigmoid(e);
        m * (1.0 - m) * (1.0 - 2.0 * m)
    });

    let provider = SinglePredictorGlmDerivatives {
        c_array: c,
        d_array: None,
        x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x.clone())),
        mode_response_rhs: None,
    };

    let v_k = array![0.5, -0.3];
    let analytic = provider
        .first(std::slice::from_ref(&v_k))
        .expect("glm drift evaluates")
        .pop()
        .flatten()
        .expect("glm provider returns a drift")
        .into_operator()
        .to_dense();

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
    fn has_corrections(&self) -> bool {
        true
    }

    fn first(&self, responses: &[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        let drift = |v: &Array1<f64>| Some(DriftDerivResult::Dense(Array2::from_diag(v)));
        Ok(responses.iter().map(drift).collect())
    }

    fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        Err(format!("no second-order drift for {} pairs", pairs.len()))
    }
}

/// The same shape with no drift at all, used to subtract everything that does
/// not depend on the mode response.
struct NoDrift;

impl HessianDerivativeProvider for NoDrift {
    fn has_corrections(&self) -> bool {
        true
    }

    fn first(&self, responses: &[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        let zero = |v: &Array1<f64>| DriftDerivResult::Dense(Array2::zeros((v.len(), v.len())));
        Ok(responses.iter().map(|v| Some(zero(v))).collect())
    }

    fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        Err(format!("no second-order drift for {} pairs", pairs.len()))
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
    deriv_provider: Arc<dyn HessianDerivativeProvider>,
) -> InnerSolution<'static> {
    InnerSolution {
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
            value_error: 0.0,
            value: 0.0,
            first: array![0.0],
            second: None,
        },
        deriv_provider,
        n_observations: 20,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        ..plain_solution()
    }
}

/// A row kernel that contracts `F` answers every pair in one pass. It is handed the factor of a
/// Cholesky-priced Hessian as it is that of a spectrum, and no pair's drift is formed.
#[test]
fn a_cholesky_factor_reaches_the_row_kernel_that_contracts_it() {
    struct RowKernel;
    impl HessianDerivativeProvider for RowKernel {
        fn has_corrections(&self) -> bool {
            true
        }

        fn first(&self, responses: &[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, String> {
            let drift = |v: &Array1<f64>| Some(DriftDerivResult::Dense(Array2::from_diag(v)));
            Ok(responses.iter().map(drift).collect())
        }

        fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String> {
            Err(format!("the drifts of {} pairs were formed", pairs.len()))
        }

        fn second_traces(
            &self,
            factor: &Array2<f64>,
            pairs: &[PairResponse],
        ) -> Result<Option<Vec<f64>>, String> {
            let kernel = factor.dot(&factor.t());
            Ok(Some(pairs.iter().map(|(_, _, u)| kernel.diag().dot(u)).collect()))
        }
    }
    let hessian = array![[3.0, 1.0], [1.0, 5.0]];
    let entry = |operator: Arc<dyn HessianFactorization>| {
        let mut solution = mode_response_solution(None, Arc::new(RowKernel));
        solution.hessian_op = operator;
        solution.penalty_logdet.second = Some(Array2::zeros((1, 1)));
        assembled_outer_hessian(&solution, &[1.3]).unwrap()[[0, 0]]
    };
    let spectral = DenseSpectralOperator::from_symmetric_with_mode(&hessian, PseudoLogdetMode::PositiveDefinite).unwrap();
    let cholesky = DenseCholeskyOperator::from_positive_definite(&hessian).unwrap();
    assert_relative_eq!(entry(Arc::new(cholesky)), entry(Arc::new(spectral)), max_relative = 1e-13);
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
/// outer line search compares. `ActiveLinearConstraintBlock` names the rows and
/// their normals `A` — not the bounds, not the multipliers — so a criterion that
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
            active.map(|a| std::sync::Arc::new(ActiveLinearConstraintBlock { a, sources: None }));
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

/// gam#2765: a face mode's response is the exact inverse of its tangent curvature, and it names the
/// span it inverts, so the mode is graded for a fold on the spectrum it was solved with. The
/// second tangent eigenvalue is `1e-9`, below the `√ε·p` floor a smoothed spectrum divides by, so
/// a floored inverse misses the closed form by orders of magnitude.
#[test]
pub(crate) fn a_face_mode_response_inverts_the_exact_tangent_curvature_2765() {
    let z = array![[1.0, 0.0], [0.0, 0.6], [0.0, 0.8]];
    let (stiff, soft) = (2.0, 1.0e-9);
    let normal = array![0.0, 0.8, -0.6];
    let mut m_true = Array2::<f64>::zeros((3, 3));
    for i in 0..3 {
        for j in 0..3 {
            m_true[[i, j]] = stiff * z[[i, 0]] * z[[j, 0]]
                + soft * z[[i, 1]] * z[[j, 1]]
                + 5.0 * normal[i] * normal[j];
        }
    }
    let op = FaceModeResponse::on_tangent(&z, &m_true, 1.0).expect("a resolved tangent minimum");
    assert_eq!(op.active_rank(), 2);
    let rhs = array![0.7, -1.1, 0.4];
    let along = z.t().dot(&rhs);
    let exact = &z.column(0) * (along[0] / stiff) + &z.column(1) * (along[1] / soft);
    let solved = op.solve(&rhs);
    let stacked = op.solve_multi(&rhs.clone().insert_axis(ndarray::Axis(1)));
    let span = op.inverted_span().expect("a face with a tangent names its span");
    let coordinates = span.basis.t().dot(&rhs) / &Array1::from(span.eigenvalues.clone());
    let through_span = span.basis.dot(&coordinates);
    // `m_true` is assembled at scale 5, so its `1e-9` eigenvalue carries `5ε/1e-9` relative error.
    for i in 0..3 {
        assert_relative_eq!(solved[i], exact[i], max_relative = 1e-5);
        assert_relative_eq!(stacked[[i, 0]], solved[i], max_relative = 1e-12);
        assert_relative_eq!(through_span[i], exact[i], max_relative = 1e-5);
    }
}

/// One heavily smoothed direction of the face must not hide a soft one from the mode response, as
/// `p·ε·‖M‖ = 6.7e-4` does here: the tangent block has unit-scale condition number once its diagonal
/// is scaled away.
#[test]
fn stiffness_within_the_face_leaves_a_soft_tangent_resolved() {
    let z = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
    let (stiff, soft, coupling) = (1.0e12, 1.0e-6, 500.0);
    let m_true = array![[stiff, coupling, 3.0], [coupling, soft, 0.0], [3.0, 0.0, 4.0]];
    let response = FaceModeResponse::on_tangent(&z, &m_true, 1.0).expect("a tangent minimum");
    assert!(response.unresolved_tangent().is_none());
    let span = response.inverted_span().expect("a face with a tangent names its span");
    let fold = grade_inner_mode_fold(&span, 1.0, None).expect("a graded span");
    assert!(fold.is_valid(), "{fold}");
    let rhs = array![7.0e11, 0.3, 5.0];
    let determinant = stiff * soft - coupling * coupling;
    let exact = array![
        (soft * rhs[0] - coupling * rhs[1]) / determinant,
        (stiff * rhs[1] - coupling * rhs[0]) / determinant,
        0.0
    ];
    let solved = response.solve(&rhs);
    let stacked = response.solve_multi(&rhs.clone().insert_axis(ndarray::Axis(1)));
    for i in 0..3 {
        assert_relative_eq!(solved[i], exact[i], max_relative = 1e-12);
        assert_relative_eq!(stacked[[i, 0]], exact[i], max_relative = 1e-12);
    }
}

/// A stiff direction normal to the face rounds `ZᵀMZ` at its own scale. An exact
/// zero on the face then comes back as noise of either sign, which is neither a
/// saddle nor a curvature to divide by.
#[test]
fn stiffness_normal_to_the_face_leaves_a_tangent_zero_unresolved() {
    let p = 6;
    for seed in 1..40 {
        let v = Array1::from_shape_fn(p, |i| ((seed * 7 + i * 3) as f64 * 0.61).sin() + 0.1);
        let scale = 2.0 / v.dot(&v);
        let rotation =
            Array2::from_shape_fn((p, p), |(i, j)| f64::from(u8::from(i == j)) - scale * v[i] * v[j]);
        let spectrum = array![1e8, 0.0, 0.2, 0.5, 0.8, 1.0];
        let hessian = (&rotation * &spectrum).dot(&rotation.t());
        let tangent = rotation.slice(ndarray::s![.., 1..]).to_owned();
        let response = FaceModeResponse::on_tangent(&tangent, &hessian, 1.0)
            .expect("a tangent zero is not a saddle");
        let null_response = response.solve(&rotation.column(1).to_owned());
        assert!(
            null_response.iter().all(|value| value.abs() < 1e-5),
            "seed {seed}: the unresolved direction answered with {null_response:?}"
        );
        let unresolved = response.unresolved_tangent().expect("one direction is left out");
        let exposed = |rhs: &Array1<f64>| unresolved.exposed_by(rhs, &response.solve(rhs));
        let (flat, pull) = (hessian.dot(&v), rotation.column(1).to_owned());
        assert!(exposed(&flat).is_none(), "seed {seed}");
        // The stiff normal component of `flat` must not hide a unit pull along the zero.
        for rhs in [&flat + &pull, pull] {
            let fold = exposed(&rhs).expect("a right-hand side along the unresolved direction");
            assert!(!fold.is_valid(), "seed {seed}: {fold}");
        }
    }
}

/// A constrained point whose tangent curvature is resolved below zero is a saddle of its face, not
/// a mode, and is refused with the typed fold verdict. A smoothed spectrum reads the same direction
/// as a small positive curvature and lets it through.
#[test]
pub(crate) fn a_saddle_on_the_active_face_is_refused_as_a_fold_2765() {
    let z = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
    let saddle = Array2::from_diag(&array![1.0, -0.25, 3.0]);
    let refusal = FaceModeResponse::on_tangent(&z, &saddle, 1.0)
        .err()
        .expect("a negative tangent curvature has no Laplace mode");
    let RemlLamlError::InnerModeFold(fold) = refusal else {
        panic!("the refusal must be the typed fold, got: {refusal}");
    };
    assert_relative_eq!(fold.sigma, -0.25, max_relative = 1e-12);
    assert!(!fold.is_valid());

    // Curvature that is negative only off the face does not concern the constrained mode.
    let off_face = Array2::from_diag(&array![1.0, 0.25, -3.0]);
    assert!(FaceModeResponse::on_tangent(&z, &off_face, 1.0).is_ok());

    let smoothed = DenseSpectralOperator::from_symmetric(&array![[1.0, 0.0], [0.0, -0.25]])
        .expect("the smoothed spectrum accepts an indefinite matrix");
    let span = InvertedSpan::from_dense_spectral(&smoothed).expect("a full smoothed span");
    assert!(
        span.eigenvalues.iter().all(|&sigma| sigma > 0.0),
        "positive control: the floor turns the saddle direction positive"
    );
}

/// Two coefficients at an exact mode (zero projected residual) with a chosen curvature and drift
/// provider (gam#2765).
fn fold_fixture_solution(
    curvature: [f64; 2],
    deriv_provider: Arc<dyn HessianDerivativeProvider>,
) -> InnerSolution<'static> {
    InnerSolution {
        log_likelihood: 0.0,
        penalty_quadratic: 0.0,
        hessian_op: spd(curvature),
        beta: array![0.7, -1.3],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(array![
            [1.0, 0.0],
            [0.0, 1.0]
        ])],
        penalty_logdet: PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: array![0.0],
            second: None,
        },
        deriv_provider,
        n_observations: 20,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        kkt_residual: Some(ProjectedKktResidual::from_active_projected(array![0.0, 0.0])),
        ..plain_solution()
    }
}

/// A Cholesky-priced mode is graded by the factor's own error, which a change of a coefficient's
/// units does not move. In `D·A·D` with `D = diag(1e6, 1, 1e-4)` the softest curvature is
/// `1e-8·det A / det A₁₂ = 9.07e-9`, far below the eigensolver's band `3·ε·1e12 = 6.7e-4`.
#[test]
fn a_cholesky_priced_mode_is_graded_in_any_units() {
    let scale = [1.0e6, 1.0, 1.0e-4];
    let a = array![[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]];
    let h = Array2::from_shape_fn((3, 3), |(i, j)| scale[i] * a[[i, j]] * scale[j]);
    let operator = DenseCholeskyOperator::from_positive_definite(&h).expect("an SPD matrix factors");
    let span = operator.inverted_span().expect("a dense factor names its span");
    let fold = grade_inner_mode_fold(&span, 1.0, None).expect("a non-empty span is graded");
    assert!(fold.is_valid(), "{fold}");
    assert_relative_eq!(fold.sigma, 1.0e-8 * 0.68 / 0.75, max_relative = 1.0e-6);
    assert!(fold.rounding_band < 1.0e-12 * fold.sigma, "{fold}");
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
        &InvertedSpan::from_eigenpairs(identity.clone(), vec![0.0, 5.0]),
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
        &InvertedSpan::from_eigenpairs(identity, vec![1.0e-7, 5.0]),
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
            &fold_fixture_solution([1.0e-7, 5.0], Arc::new(ModeResponseLinearDrift)),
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
        &fold_fixture_solution([1.0e-3, 5.0], Arc::new(ModeResponseLinearDrift)),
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
            &fold_fixture_solution([weakest, 5.0], Arc::new(NoDrift)),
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

/// A face direction without resolved curvature is left out of the mode response while the
/// penalty does not pull along it. When it does, the mode moves there at a rate nothing resolves,
/// so the value and the gradient are refused instead of being published without that motion.
#[test]
fn a_penalty_pulling_along_an_unresolved_face_direction_is_refused() {
    let evaluate = |penalty_root: Array2<f64>, mode: EvalMode| {
        let mut solution = fold_fixture_solution([5.0, 1.0], Arc::new(ModeResponseLinearDrift));
        solution.hessian_op = Arc::new(
            DenseSpectralOperator::from_symmetric(&Array2::from_diag(&array![5.0, 0.0]))
                .expect("the smoothed spectrum accepts a zero"),
        );
        solution.penalty_coords = vec![PenaltyCoordinate::from_dense_root(penalty_root)];
        solution.active_constraints = Some(Arc::new(ActiveLinearConstraintBlock {
            a: array![[1.0, 0.0]],
            sources: None,
        }));
        reml_laml_evaluate(&solution, &[0.0], mode, None)
    };
    for mode in [EvalMode::ValueOnly, EvalMode::ValueAndGradient] {
        if let Err(error) = evaluate(array![[1.0, 0.0]], mode) {
            panic!("{mode:?}: the penalty is flat along the unresolved direction, got {error}");
        }
        let refusal = evaluate(array![[1.0, 0.0], [0.0, 1.0]], mode)
            .err()
            .expect("the penalty pulls along the unresolved direction");
        assert!(matches!(refusal, RemlLamlError::InnerModeFold(_)), "{mode:?}: {refusal}");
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
            value_error: 0.0,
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
                sources: None,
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
            let input = Arc::new(ConeNormalizerInput {
                rows: self.rows.clone(),
                bounds: self.bounds.clone(),
                gradient,
                constraint_motion: None,
                profiled_scale,
            });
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
            solution.hessian_op = factor_joint_hessian(&lambda, PseudoLogdetMode::PositiveDefinite)
                .expect("Λ = M + AᵀT̃A is positive definite at a strict cone minimum");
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
pub(super) fn richardson(f: &dyn Fn(f64) -> f64, h: f64) -> (f64, f64) {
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

/// The solution an engine caller hands over at the constrained mode `beta`, with its term priced.
fn priced_cone_solution(
    point: &[f64],
    beta: Array1<f64>,
    hessian_op: Arc<dyn HessianFactorization>,
    cone: ConeNormalizerInput,
) -> InnerSolution<'static> {
    let plain = build_gaussian_solution_at_beta(point, beta, false);
    crate::estimate::reml::assembly::InnerAssembly {
        log_likelihood: plain.log_likelihood,
        penalty_quadratic: plain.penalty_quadratic,
        beta: plain.beta,
        n_observations: plain.n_observations,
        hessian_op,
        mode_response_op: None,
        penalty_coords: plain.penalty_coords,
        penalty_logdet: plain.penalty_logdet,
        dispersion: DispersionHandling::Fixed {
            phi: 1.0,
            include_logdet_h: true,
            include_logdet_s: true,
        },
        rho_curvature_scale: 1.0,
        rho_prior: gam_problem::RhoPrior::Flat,
        hessian_logdet_correction: 0.0,
        penalty_subspace_trace: None,
        deriv_provider: None,
        firth: None,
        nullspace_dim: None,
        kkt_residual: None,
        active_constraints: None,
        cone_normalizer: Some(Arc::new(cone)),
        ext_coords: Vec::new(),
        ext_coord_pair_fn: None,
        rho_ext_pair_fn: None,
        fixed_drift_deriv: None,
        contracted_psi_second_order: None,
    }
    .build()
    .unwrap_or_else(|error| panic!("the constrained mode prices its term: {error}"))
}

/// gam#3209: a penalty of strength `e³¹` along no axis leaves the constrained term's log-determinant
/// exact. Its rounding in the sum `Λ` is larger than the resolution of the outer search, so the
/// installed operator is the one of the parts.
///
/// The penalty's row `u` is orthogonal to the mode, which therefore stays the mode with the same
/// gradient. With `N` everything in `Λ` but that penalty, `ln|Λ| = ln|N| + ln(1 + λ·uᵀN⁻¹u)`.
#[test]
fn a_constrained_log_determinant_is_exact_under_a_strong_penalty_3209() {
    let mut fixture = ConeFaceSwitchFixture::dented(false);
    fixture.dent = 0.0;
    let point = fixture.switch;
    let (beta, active) = fixture.constrained_mode(&point);
    assert_eq!(active, vec![0], "the first row alone binds");
    let precision = fixture.precision(&point);
    let gradient = precision.dot(&beta) - &fixture.xty;
    // `β × (1, 1, 1)`.
    let across = array![beta[1] - beta[2], beta[2] - beta[0], beta[0] - beta[1]];
    let across = &across / across.dot(&across).sqrt();
    let strength = 31.0_f64.exp();
    let root = (&across * strength.sqrt()).insert_axis(ndarray::Axis(0));
    let parts = PenalizedCurvature::new(precision.clone(), root);
    let solution = priced_cone_solution(
        &point,
        beta,
        factor_penalized_curvature(parts, PseudoLogdetMode::Smooth)
            .expect("a finite precision decomposes"),
        ConeNormalizerInput {
            rows: fixture.rows.clone(),
            bounds: fixture.bounds.clone(),
            gradient,
            constraint_motion: None,
            profiled_scale: None,
        },
    );
    let term = solution.cone_normalizer.as_ref().expect("the term is priced");
    let rest = DenseCholeskyOperator::from_positive_definite(&(precision + term.added_precision()))
        .expect("the rest is positive definite");
    let exact = rest.logdet() + (strength * across.dot(&rest.solve(&across))).ln_1p();
    let installed = solution.hessian_op.as_ref();
    let stated = installed.logdet_forward_error().expect("a factor states its error");
    assert!(stated < 1e-10, "stated {stated:.3e}");
    let bar = stated
        + rest.logdet_forward_error().expect("a factor states its error")
        + 64.0 * f64::EPSILON * exact.abs();
    let gap = (installed.logdet() - exact).abs();
    assert!(gap <= bar, "ln|Λ| is off by {gap:.3e}, stated {stated:.3e}");
    let summed = installed.assemble_h_dense_for_tangent_projection().expect("a dense operator");
    let summed = factor_joint_hessian(&summed, PseudoLogdetMode::PositiveDefinite)
        .expect("the sum still factors");
    let before = summed.logdet_forward_error().expect("an LLT states it");
    assert!(before > 1e6 * stated, "the sum states {before:.3e}, the parts {stated:.3e}");
}

/// gam#4567: recording one coefficient in units `2²⁰` times larger moves the constrained
/// criterion's `log|Λ|` by exactly `40·ln 2`, and neither its stated error nor its traces. An
/// eigensolver's error follows `‖Λ‖₂` instead: there it states a thousandth in place of `1e-14`.
#[test]
pub(crate) fn a_constrained_log_determinant_does_not_depend_on_coefficient_units_4567() {
    let mut fixture = ConeFaceSwitchFixture::dented(false);
    fixture.dent = 0.0;
    let point = fixture.switch;
    let (beta, active) = fixture.constrained_mode(&point);
    assert_eq!(active, vec![0], "the first row alone binds");
    let precision = fixture.precision(&point);
    let gradient = precision.dot(&beta) - &fixture.xty;
    let exponent = 20;
    let units = array![1.0, 2.0_f64.powi(exponent), 1.0];
    let congruent = |matrix: &Array2<f64>, units: &Array1<f64>| {
        &(matrix * units) * &units.view().insert_axis(ndarray::Axis(1))
    };

    // Both forms a family may hand over give back the very matrix they decomposed.
    let graded = congruent(&precision, &units);
    for mode in [PseudoLogdetMode::Smooth, PseudoLogdetMode::HardPseudo] {
        let kept = factor_joint_hessian(&graded, mode)
            .expect("a finite precision decomposes")
            .assemble_h_dense_for_tangent_projection()
            .expect("a dense operator has its matrix");
        assert_eq!(kept, graded, "{mode:?}");
    }

    let solution = priced_cone_solution(
        &point,
        &beta / &units,
        factor_joint_hessian(&graded, PseudoLogdetMode::Smooth)
            .expect("a finite precision decomposes"),
        ConeNormalizerInput {
            rows: &fixture.rows * &units,
            bounds: fixture.bounds.clone(),
            gradient: &gradient * &units,
            constraint_motion: None,
            profiled_scale: None,
        },
    );
    let installed = solution.hessian_op.as_ref();
    let lambda = installed
        .assemble_h_dense_for_tangent_projection()
        .expect("a dense operator has its matrix");
    // Powers of two: the same matrix in the coefficient's own units, with no rounding.
    let plain_units = factor_joint_hessian(
        &congruent(&lambda, &units.mapv(f64::recip)),
        PseudoLogdetMode::PositiveDefinite,
    )
    .expect("a congruent positive definite matrix factors");

    let error = |op: &dyn HessianFactorization| op.logdet_forward_error().expect("an LLT states it");
    let (graded_error, plain_error) = (error(installed), error(plain_units.as_ref()));
    assert!(
        graded_error <= 2.0 * plain_error,
        "the stated error moved with the units: {graded_error:.3e} against {plain_error:.3e}"
    );
    let shift = 2.0 * f64::from(exponent) * std::f64::consts::LN_2;
    let gap = installed.logdet() - shift - plain_units.logdet();
    let bar = graded_error + plain_error + f64::EPSILON * installed.logdet().abs();
    assert!(gap.abs() <= bar, "log|Λ| moved by {gap:.3e} beyond the units (bar {bar:.3e})");
    let graded_trace = installed.trace_hinv_product(&congruent(&fixture.s1, &units));
    let plain_trace = plain_units.trace_hinv_product(&fixture.s1);
    assert!(
        (graded_trace - plain_trace).abs() <= bar * plain_trace,
        "tr(Λ⁻¹S₁) is {graded_trace:.16e} in the larger units and {plain_trace:.16e} in its own"
    );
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

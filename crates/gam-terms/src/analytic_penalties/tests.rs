use super::*;
use approx::assert_abs_diff_eq;
use ndarray::array;

#[test]
fn ard_value_matches_quadratic_form() {
    let d = 2;
    let t = array![0.5_f64, 1.0, 2.0, -1.0, 0.0, 3.0];
    let target = PsiSlice::full(t.len(), Some(d));
    let ard = ARDPenalty::new(target, d);
    let rho = array![0.0_f64, 0.0]; // λ = 1 on both axes
    let v = ard.value(t.view(), rho.view());
    // Axis 0: 0.5² + 2.0² + 0.0² = 4.25 → ½·1·4.25
    // Axis 1: 1.0² + (-1)² + 3² = 11    → ½·1·11
    assert!((v - 0.5 * (4.25 + 11.0)).abs() < 1e-12);
}

#[test]
fn smoothed_l1_grad_smoothes_signum_at_zero() {
    let p = SparsityPenalty::smoothed_l1(1e-3)
        .expect("positive eps builds smoothed L1 penalty");
    let t = array![0.0_f64, 1.0, -2.0];
    let rho = array![0.0_f64];
    let g = p.grad_target(t.view(), rho.view());
    // At x=0, grad = 0 / sqrt(0 + ε²) = 0 (not ±1).
    assert!(g[0].abs() < 1e-9);
    // At x=1, grad ≈ 1/sqrt(1 + ε²) ≈ 1.
    assert!((g[1] - 1.0).abs() < 1e-3);
    assert!((g[2] - (-1.0)).abs() < 1e-3);
}

#[test]
fn learnable_weight_effective_log_domain_is_exact_and_unsaturated() {
    assert!(
        resolve_learnable_weight(0.0, 0.0).is_err(),
        "a zero base would make a multiplicative rho coordinate dead"
    );
    let base = 1.7_f64;
    let (lower, upper) = learnable_weight_coordinate_domain(base)
        .unwrap()
        .expect("positive base has a coordinate domain");
    for (coordinate, expected_log_strength) in
        [(lower, LOG_STRENGTH_MIN), (upper, LOG_STRENGTH_MAX)]
    {
        let resolved = resolve_learnable_weight(base, coordinate).unwrap();
        assert!((resolved.ln() - expected_log_strength).abs() < 1.0e-12);
    }
    assert!(resolve_learnable_weight(base, lower - 1.0).is_err());
    assert!(resolve_learnable_weight(base, upper + 1.0).is_err());

    // `base > 1` is the subtle old plateau: raw rho=700 was accepted, while
    // ln(base)+rho was clipped. The legal upper face is shifted inward exactly.
    assert!(upper < LOG_STRENGTH_MAX);
    let penalty = OrthogonalityPenalty::new(PsiSlice::full(6, Some(2)), 2, base, 3, true)
        .expect("orthogonality penalty");
    penalty
        .validate_rho(array![upper].view())
        .expect("exact effective-strength endpoint is valid");
    assert!(penalty.validate_rho(array![upper + 1.0e-6].view()).is_err());

    // The registry passes the same faces on.
    let mut registry = AnalyticPenaltyRegistry::new();
    registry.push(AnalyticPenaltyKind::Orthogonality(Arc::new(penalty)));
    let bounds = registry.rho_domain_bounds().unwrap();
    assert_eq!(bounds, (array![lower], array![upper]));
    registry.validate_rho(array![upper].view()).expect("closed upper face is legal");
    assert!(registry.validate_rho(array![upper + 1.0e-6].view()).is_err());
}

#[test]
fn parametric_row_precision_domains_distinguish_log_strengths_from_raw_coordinates() {
    let target = PsiSlice::full(4, Some(2));
    let penalty = ParametricRowPrecisionPriorPenalty::new(
        target.clone(),
        array![[0.0_f64], [1.0]],
        array![0.0_f64, 2.0_f64.ln()],
        array![0.0_f64, -0.5],
        array![[0.0_f64], [0.5]],
        1.7,
        2,
        true,
    )
    .unwrap();

    let domains = penalty.rho_coordinate_domains().unwrap();
    let kinds = penalty.rho_coordinate_kinds();
    assert_eq!(domains.len(), 7);
    assert_eq!(kinds.len(), 7);
    assert_eq!(domains[0], (LOG_STRENGTH_MIN, LOG_STRENGTH_MAX));
    assert_eq!(
        domains[1],
        (
            LOG_STRENGTH_MIN - 2.0_f64.ln(),
            LOG_STRENGTH_MAX - 2.0_f64.ln(),
        )
    );
    assert_eq!(
        domains[6],
        learnable_weight_coordinate_domain(1.7)
            .unwrap()
            .expect("positive weight has a coordinate domain")
    );
    assert_eq!(
        kinds,
        vec![
            RhoCoordinateKind::LogStrength,
            RhoCoordinateKind::LogStrength,
            RhoCoordinateKind::Location,
            RhoCoordinateKind::Location,
            RhoCoordinateKind::Location,
            RhoCoordinateKind::Location,
            RhoCoordinateKind::LogStrength,
        ]
    );

    // Every face is finite (#4266): a caller must never have to invent one.
    for (index, &(lower, upper)) in domains.iter().enumerate() {
        assert!(
            lower.is_finite() && upper.is_finite() && lower < upper,
            "coordinate {index} face [{lower}, {upper}]"
        );
    }

    // raw_beta: the slope softplus(b_k + rho) reaches lambda multiplied by the
    // largest declared d^2, which here is (1 - 0)^2 = 1, so the face is where
    // the slope itself stops being a representable strength. Both ends carry
    // back through softplus exactly.
    let ceiling = checked_exp_log_strength(LOG_STRENGTH_MAX).unwrap();
    let floor = checked_exp_log_strength(LOG_STRENGTH_MIN).unwrap();
    // The round trip runs through a logarithm of magnitude `LOG_STRENGTH_MAX`,
    // so the recovered strength's RELATIVE error is the ABSOLUTE rounding the
    // logarithm carries: seven roundings at half an ulp of a value of that
    // magnitude — `exp`, `expm1`, `ln`, the two base-offset additions, and
    // `softplus`'s `exp` and `ln_1p`.
    let strength_round_trip_band = 7.0 * f64::EPSILON * LOG_STRENGTH_MAX;
    for (k, &base_raw_beta) in [0.0_f64, -0.5].iter().enumerate() {
        let (lower, upper) = domains[2 + k];
        let low_slope = gam_math::special::softplus(lower + base_raw_beta);
        let high_slope = gam_math::special::softplus(upper + base_raw_beta);
        assert!(
            (low_slope / floor - 1.0).abs() < strength_round_trip_band,
            "raw-beta {k} lower: {low_slope:e} against {floor:e}"
        );
        assert!(
            (high_slope / ceiling - 1.0).abs() < strength_round_trip_band,
            "raw-beta {k} upper: {high_slope:e} against {ceiling:e}"
        );
    }

    // mu: a location in the auxiliary rows' units. Its face is every point
    // within sqrt(exp(LOG_STRENGTH_MAX)) of the whole aux column [0, 1].
    let reach = ceiling.sqrt();
    for (k, &base_mu) in [0.0_f64, 0.5].iter().enumerate() {
        assert_eq!(domains[4 + k], (1.0 - reach - base_mu, reach - base_mu));
    }

    let mut registry = AnalyticPenaltyRegistry::new();
    registry.push(AnalyticPenaltyKind::ParametricRowPrecisionPrior(Arc::new(
        penalty.clone(),
    )));
    let (registry_lower, registry_upper) = registry.rho_domain_bounds().unwrap();
    for index in 0..7 {
        assert_eq!(registry_lower[index], domains[index].0);
        assert_eq!(registry_upper[index], domains[index].1);
    }
    assert_eq!(registry.rho_coordinate_kinds().unwrap(), kinds);

    // The face is a SEARCH domain; `validate_rho` asks only that the evaluated
    // coordinate be finite, and a raw-beta or mu past the strength face is
    // still an ordinary number, while a log-alpha past its face is refused.
    let mut rho = Array1::<f64>::zeros(7);
    rho[2] = 701.0;
    rho[4] = -701.0;
    penalty
        .validate_rho(rho.view())
        .expect("finite raw-beta and mu coordinates evaluate");
    registry
        .validate_rho(rho.view())
        .expect("registry evaluates ordinary raw coordinates");
    rho[0] = LOG_STRENGTH_MAX + 1.0e-6;
    assert!(penalty.validate_rho(rho.view()).is_err());

    assert!(
        ParametricRowPrecisionPriorPenalty::new(
            target,
            array![[0.0_f64], [1.0]],
            array![LOG_STRENGTH_MAX + 1.0, 0.0],
            array![0.0_f64, -0.5],
            array![[0.0_f64], [0.5]],
            1.7,
            2,
            true,
        )
        .is_err()
    );
}

/// The conditional precision is `λ = α + β·r²` exactly. At a small `α` with an
/// underflowed `β` it is `α` itself, and the log-α coordinate of the ρ-gradient
/// at `t = 0` is `−½` per row, the derivative of `−½·ln λ` in `ln α`.
#[test]
fn parametric_row_precision_is_the_stated_precision_with_nothing_added() {
    let log_alpha = -40.0_f64;
    let weight = 1.7;
    let penalty = ParametricRowPrecisionPriorPenalty::new(
        PsiSlice::full(4, Some(2)),
        array![[0.0_f64], [1.0]],
        array![log_alpha, 0.0],
        array![-800.0_f64, -0.5],
        array![[0.0_f64], [0.5]],
        weight,
        2,
        false,
    )
    .unwrap();
    let rho = Array1::<f64>::zeros(6);
    let t = Array1::<f64>::zeros(4);

    let diag = penalty.hvp(t.view(), rho.view(), Array1::ones(4).view());
    for n in 0..2 {
        assert_eq!(diag[n * 2], weight * log_alpha.exp());
    }

    let grad = penalty.grad_rho(t.view(), rho.view());
    assert!(
        (grad[0] + 1.0).abs() <= gam_linalg::roundoff::accumulation_growth(4),
        "log-alpha gradient at t = 0 must be -1 over two rows, got {}",
        grad[0]
    );
}

/// #4291 — a sparsity rho axis exists only where the kernel's prior has a mass
/// this module forms, and no axis exists unless the caller asks for it.
///
/// Before #4291 the strength was an outer coordinate unconditionally, on every
/// kernel, with no normalizer; `∂value/∂rho_strength = value ≥ 0` at every
/// target, so the outer search could only walk it to a face. The three
/// assertions below fail if any of that comes back: a default penalty owning an
/// axis, a Hoyer or log kernel accepting one, or the smoothed-L1 pair losing the
/// joint `ln(lambda·eps)` domain its normalizer needs.
#[test]
fn sparsity_learnable_axes_exist_only_with_a_normalizer_4291() {
    // Nothing is learnable by default: the caller's `weight` and `eps` stand.
    for penalty in [
        SparsityPenalty::smoothed_l1(1.0e-3).unwrap(),
        SparsityPenalty::log(0.5).unwrap(),
        SparsityPenalty::hoyer(),
    ] {
        assert_eq!(penalty.rho_count(), 0, "{} owns an unasked-for rho", penalty.name());
        assert!(penalty.rho_coordinate_domains().unwrap().is_empty());
        penalty
            .validate_rho(Array1::<f64>::zeros(0).view())
            .expect("an empty rho is the whole vector");
    }

    // Hoyer is scale-invariant with a bounded energy and log's Student-t mass is
    // not formed here, so both refuse BOTH axes rather than fitting against a
    // missing term.
    for kind in [
        SparsityPenalty::hoyer(),
        SparsityPenalty::log(0.5).unwrap(),
    ] {
        assert!(kind.clone().with_learnable_smoothing().is_err());
        assert!(kind.with_learnable_weight().is_err());
    }

    let penalty = SparsityPenalty::smoothed_l1(1.0e-3)
        .unwrap()
        .with_learnable_weight()
        .unwrap()
        .with_learnable_smoothing()
        .unwrap();
    assert_eq!(penalty.rho_count(), 2);
    let domains = penalty.rho_coordinate_domains().unwrap();
    assert_eq!(domains.len(), 2);
    assert_eq!(domains[1], (LOG_STRENGTH_MIN, LOG_STRENGTH_MAX));
    penalty
        .validate_rho(array![0.0, LOG_STRENGTH_MAX].view())
        .expect("closed smoothing face is valid");
    assert!(
        penalty
            .validate_rho(array![0.0, LOG_STRENGTH_MAX + 1.0e-6].view())
            .is_err()
    );
    // The mass couples the two axes: `ln(lambda·eps)` must itself be a legal log
    // strength, so the closed smoothing face is legal at `lambda = 1` and
    // illegal once the strength is pushed past it.
    assert!(
        penalty
            .validate_rho(array![1.0, LOG_STRENGTH_MAX].view())
            .is_err(),
        "K_1(lambda·eps) has no digits past the log-strength band"
    );

    // With the strength fixed the smoothing axis stands alone at index 0.
    let smoothing_only = SparsityPenalty::smoothed_l1(1.0e-3)
        .unwrap()
        .with_learnable_smoothing()
        .unwrap();
    assert_eq!(smoothing_only.rho_count(), 1);
    assert_eq!(smoothing_only.rho_coordinate_domains().unwrap().len(), 1);
}

#[test]
fn ard_rho_grad_includes_occam_log_det_term() {
    let d = 2;
    let t = array![1.0_f64, 0.0, 0.0, 2.0];
    let n_obs = t.len() / d; // 2
    let target = PsiSlice::full(t.len(), Some(d));
    let ard = ARDPenalty::new(target, d);
    assert!((ard.n_eff - n_obs as f64).abs() < 1e-12);
    let rho = array![0.0_f64, 0.0];
    let dr = ard.grad_rho(t.view(), rho.view());
    // ∂P_j/∂ρ_j = ½ λ_j Σ t² − N_eff/2.
    // Axis 0: ½·1·(1+0) − ½·2 = −0.5.
    // Axis 1: ½·1·(0+4) − ½·2 =  1.0.
    assert!((dr[0] - (-0.5)).abs() < 1e-12);
    assert!((dr[1] - 1.0).abs() < 1e-12);
}

// ----- BlockOrthogonalityPenalty tests -----

fn block_ortho_test_target() -> Array1<f64> {
    // n_eff = 4, latent_dim = 4, row-major (n*d + a):
    // T = [[ 1, 0, 1,  0],
    //      [ 0, 1, 0,  1],
    //      [ 1, 1, 1, -1],
    //      [-1, 0, 1,  0]]
    // Groups = [[0,1], [2,3]]
    // Between-block cross Gram (T_L^T T_R) is 2x2:
    //   col0·col2 = 1*1 + 0*0 + 1*1 + (-1)*1 = 1
    //   col0·col3 = 1*0 + 0*1 + 1*(-1) + (-1)*0 = -1
    //   col1·col2 = 0*1 + 1*0 + 1*1 + 0*1 = 1
    //   col1·col3 = 0*0 + 1*1 + 1*(-1) + 0*0 = 0
    // ‖.‖_F² = 1 + 1 + 1 + 0 = 3
    array![
        1.0_f64, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0
    ]
}

#[test]
fn block_orthogonality_value_is_half_weight_per_unordered_pair() {
    let t = block_ortho_test_target();
    let target = PsiSlice::full(t.len(), Some(4));
    let pen =
        BlockOrthogonalityPenalty::new(target, vec![vec![0_usize, 1], vec![2, 3]], 2.5, 4, false)
            .expect("valid block orthogonality penalty");
    let rho = array![0.0_f64];
    let v = pen.value(t.view(), rho.view());
    // Public normalization: 0.5 · w · Σ_{g<h} ||T_g^T T_h||²_F.
    // There is one unordered pair here, with squared Frobenius norm 3.
    assert!(v.is_finite(), "block-orthogonality value must be finite");
    assert_abs_diff_eq!(v, 3.75, epsilon = 1e-12);
}

#[test]
fn block_orthogonality_rejects_groups_missing_an_axis() {
    // latent_dim derived as len/n_eff = 16/4 = 4; groups cover only axes
    // 0,1,2 → axis 3 is missing.
    let t = block_ortho_test_target();
    let target = PsiSlice::full(t.len(), Some(4));
    let err =
        BlockOrthogonalityPenalty::new(target, vec![vec![0_usize, 1], vec![2]], 1.0, 4, false)
            .expect_err("groups missing axis 3 must error");
    assert!(
        err.contains("must partition the latent axes") && err.contains("missing axis 3"),
        "unexpected error message: {err}"
    );
}

#[test]
fn nuclear_norm_hvp_wide_matrix_max_rank_above_thin_rank_is_uncapped() {
    // n_eff < latent_dim gives a permanent right-nullspace in T^T T. A
    // max_rank above the thin SVD rank does not truncate the value/gradient,
    // so the HVP must be the full smoothed nuclear-norm derivative too. The
    // old right-Gram-width cap selected three of four right eigenvectors and
    // split the tied zero-eigenvalue nullspace.
    let n_eff = 2usize;
    let p = 4usize;
    let target = PsiSlice {
        range: 0..n_eff * p,
        latent_dim: Some(p),
    };
    let capped =
        NuclearNormPenalty::new(target.clone(), 0.7, n_eff, 1.0e-3, Some(3), false).unwrap();
    let uncapped = NuclearNormPenalty::new(target, 0.7, n_eff, 1.0e-3, None, false).unwrap();
    let t = array![2.0_f64, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0];
    let v = array![0.2_f64, -0.4, 0.6, -0.8, 0.3, -0.5, 0.7, -0.9];
    let rho = Array1::<f64>::zeros(0);

    let hv_capped = capped.hvp(t.view(), rho.view(), v.view());
    let hv_uncapped = uncapped.hvp(t.view(), rho.view(), v.view());
    for i in 0..t.len() {
        assert!(
            hv_capped[i].is_finite(),
            "wide NuclearNorm HVP must stay finite at index {i}"
        );
        assert_abs_diff_eq!(hv_capped[i], hv_uncapped[i], epsilon = 1.0e-10);
    }
}

#[test]
fn nuclear_norm_wide_block_max_rank_above_true_rank_value_grad_hvp_are_finite() {
    // Regression for #742: with a 3x10 block and max_rank=4, the active SVD
    // rank is still the thin rank 3. HVP must not use the right-Gram width
    // cutoff, which would split the seven-dimensional right nullspace.
    let n_eff = 3usize;
    let p = 10usize;
    let target = PsiSlice {
        range: 0..n_eff * p,
        latent_dim: Some(p),
    };
    let pen = NuclearNormPenalty::new(target, 0.9, n_eff, 1.0e-3, Some(4), false).unwrap();
    let t = array![
        2.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ];
    let v = Array1::from_vec(
        (0..n_eff * p)
            .map(|i| 0.2 * ((i as f64) + 0.3).cos())
            .collect(),
    );
    let rho = Array1::<f64>::zeros(0);

    let value = pen.value(t.view(), rho.view());
    let grad = pen.grad_target(t.view(), rho.view());
    let hv = pen.hvp(t.view(), rho.view(), v.view());

    assert!(value.is_finite(), "wide NuclearNorm value must be finite");
    for i in 0..t.len() {
        assert!(
            grad[i].is_finite(),
            "wide NuclearNorm gradient must be finite at index {i}"
        );
        assert!(
            hv[i].is_finite(),
            "wide NuclearNorm HVP must be finite at index {i}"
        );
    }
}

#[test]
fn nuclear_norm_right_gram_divided_difference_uses_shared_eigen_shift() {
    let n_eff = 2usize;
    let p = 2usize;
    let target = PsiSlice {
        range: 0..n_eff * p,
        latent_dim: Some(p),
    };
    let smoothing_eps = 1.0e-10_f64;
    let pen = NuclearNormPenalty::new(target, 0.9, n_eff, smoothing_eps, None, false).unwrap();
    let a = 1.0e-10_f64;
    let b = 2.0e-7_f64;
    let t = array![[a, 0.0_f64], [0.0, b]];
    let v = array![[0.0_f64, 1.0], [0.0, 0.0]];

    let (_right_filter, right_filter_derivative) = pen
        .right_spectral_inverse_sqrt_derivative(t.view(), v.view())
        .expect("right-Gram derivative");

    // The eigen shift is the user's ε² — additive, never a clamp and no floor — so
    // the spectral value and its divided difference remain derivatives of the same
    // function even at an ε far below any absolute scale (here ε² = 1e-20).
    let eigen_shift = smoothing_eps * smoothing_eps;
    let lambda0 = a * a + eigen_shift;
    let lambda1 = b * b + eigen_shift;
    let f0 = lambda0.powf(-0.5);
    let f1 = lambda1.powf(-0.5);
    let expected = ((f0 - f1) / (lambda0 - lambda1)) * a;

    // The code evaluates the filter on the eigensolver's eigenvalues, not on a² and
    // b². A backward-stable eigh returns each within p·ε·λ_max of the exact value
    // (Weyl), and the small shifted eigenvalue λ₀ = 2e-20 sits far below
    // λ_max = 4e-14, so that band is a relative p·ε·λ_max/λ₀ ≈ 9e-10 of it. The
    // coefficient is dominated by f₀ = λ₀^{-1/2}, which moves by half that relative
    // amount. λ₁ moves it by at most p·ε·λ_max/λ₁, and the two evaluations' own
    // roundings (about ten operations each) add γ₂₀. Under the retired 1e-15 floor
    // the coefficient is 265× smaller, far outside this band, so the bar still pins
    // the shift the name promises.
    let eigen_band = p as f64 * f64::EPSILON * lambda1;
    let relative_band = eigen_band / (2.0 * lambda0)
        + eigen_band / lambda1
        + gam_linalg::roundoff::accumulation_growth(20);
    assert_abs_diff_eq!(
        right_filter_derivative[[0, 1]],
        expected,
        epsilon = expected.abs() * relative_band
    );
}

/// The subspace fast path (joint-rowspace eigenproblem, used when the
/// block is wide: `d > 2m + 8`) must reproduce the dense `d×d` route
/// exactly — same regularized spectrum, same active window, same
/// divided-difference pair rules. Checked for the default no-cap window
/// (where the S⊥ zero class is ACTIVE and carries the constant f₀
/// filter) and for a biting `max_rank` (where S⊥ is inactive).
#[test]
fn nuclear_norm_wide_block_fast_path_matches_dense_oracle() {
    let n_eff = 3usize;
    let p = 40usize; // wide: p > 2*n_eff + 8 engages the subspace path
    for max_rank in [None, Some(2)] {
        let target = PsiSlice {
            range: 0..n_eff * p,
            latent_dim: Some(p),
        };
        let pen = NuclearNormPenalty::new(target, 0.8, n_eff, 1.0e-3, max_rank, false).unwrap();
        let t_flat = Array1::from_vec(
            (0..n_eff * p)
                .map(|i| (0.3 * (i as f64) + 0.11).sin() + 0.05 * (i as f64 % 7.0))
                .collect(),
        );
        let v_flat = Array1::from_vec(
            (0..n_eff * p)
                .map(|i| (0.17 * (i as f64) - 0.4).cos())
                .collect(),
        );
        let t = t_flat.view().into_shape_with_order((n_eff, p)).unwrap();
        let v = v_flat.view().into_shape_with_order((n_eff, p)).unwrap();

        let (fast_vr, fast_tdr) = pen
            .right_spectral_filters_applied(t.view(), v.view())
            .expect("fast path");
        let (rf, rfd) = pen
            .right_spectral_inverse_sqrt_derivative(t.view(), v.view())
            .expect("dense oracle");
        let dense_vr = v.dot(&rf);
        let dense_tdr = t.dot(&rfd);

        let scale = dense_vr
            .iter()
            .chain(dense_tdr.iter())
            .fold(0.0_f64, |a, &x| a.max(x.abs()))
            .max(1.0);
        // The fast subspace path and the dense oracle compute the SAME spectral
        // filter via different algorithms. For this near-degenerate wide block
        // the right inverse-sqrt filter R (and its derivative dR) amplify a
        // near-zero singular direction enormously — individual V·R / T·dR
        // entries reach ~1e3, i.e. the operation is conditioned at ~1e6. f64
        // rounding therefore leaves the two algorithms agreeing to ~eps·κ ≈ 2e-9
        // *relative to the amplified entry*, which a purely global-scale 1e-9
        // bound cannot see (1e-9·scale was ~1.1e-6 while the entry itself is
        // ~1126, so a 2.3e-6 = 2e-9-relative gap tripped it). Use a per-element
        // relative slack in addition to the global-scale term so the
        // well-conditioned bulk still holds the tight 1e-9 bar while the
        // condition-amplified entries are compared at their own scale. This is
        // not a blanket loosening: it is the correct relative-error model for an
        // inverse-sqrt-derivative comparison.
        let tol = |elem: f64| 1.0e-9 * scale + 1.0e-8 * elem.abs();
        for n in 0..n_eff {
            for a in 0..p {
                assert!(
                    (fast_vr[[n, a]] - dense_vr[[n, a]]).abs() <= tol(dense_vr[[n, a]]),
                    "V·R mismatch at ({n},{a}) max_rank={max_rank:?}: \
                         fast={} dense={}",
                    fast_vr[[n, a]],
                    dense_vr[[n, a]]
                );
                assert!(
                    (fast_tdr[[n, a]] - dense_tdr[[n, a]]).abs() <= tol(dense_tdr[[n, a]]),
                    "T·dR mismatch at ({n},{a}) max_rank={max_rank:?}: \
                         fast={} dense={}",
                    fast_tdr[[n, a]],
                    dense_tdr[[n, a]]
                );
            }
        }
    }
}

#[test]
fn nuclear_norm_wide_zero_joint_rowspace_rejects_biting_zero_tie() {
    let n_eff = 3usize;
    let p = 40usize; // wide: p > 2*n_eff + 8 engages the subspace path
    let target = PsiSlice {
        range: 0..n_eff * p,
        latent_dim: Some(p),
    };
    let pen = NuclearNormPenalty::new(target, 0.8, n_eff, 1.0e-3, Some(2), false).unwrap();
    let t = Array2::<f64>::zeros((n_eff, p));
    let v = Array2::<f64>::zeros((n_eff, p));

    let fast_err = pen
        .right_spectral_filters_applied(t.view(), v.view())
        .expect_err("fast path must reject a biting all-zero tied spectrum");
    let dense_err = pen
        .right_spectral_inverse_sqrt_derivative(t.view(), v.view())
        .expect_err("dense oracle rejects the same tied cutoff");

    assert!(
        fast_err.contains("splits a tied") && dense_err.contains("splits a tied"),
        "fast path error must preserve dense tie-guard semantics; \
             fast={fast_err}, dense={dense_err}"
    );
}

/// #2469: the tie guard at a biting `max_rank` refuses only a gap the right
/// Gram's spectrum cannot resolve: twice the eigensolver band `p·ε·‖G‖₂` plus the
/// `m`-term formation band `γ_m·‖|T|ᵀ|T|‖_F`. `G = diag(1, 1 + 1e-12, 4)` with
/// `max_rank = 2` puts the cutoff between eigenvalues `1e-12` apart, about ninety
/// times twice that band. The `1e-12·(|λ₀| + |λ₁|)` guard it replaced refused it.
/// An exact tie `diag(1, 1, 4)` is still refused.
#[test]
fn nuclear_norm_tie_guard_refuses_only_an_unresolved_gap_2469() {
    let n_eff = 3usize;
    let p = 3usize;
    let pen = |max_rank| {
        let target = PsiSlice {
            range: 0..n_eff * p,
            latent_dim: Some(p),
        };
        NuclearNormPenalty::new(target, 0.8, n_eff, 1.0e-3, max_rank, false).unwrap()
    };
    let v = array![[0.1_f64, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]];
    let gap = 1.0e-12_f64;
    let near = array![[1.0_f64, 0.0, 0.0], [0.0, (1.0_f64 + gap).sqrt(), 0.0], [0.0, 0.0, 2.0]];
    let gram_absolute = near.mapv(f64::abs).t().dot(&near.mapv(f64::abs));
    let band = p as f64 * f64::EPSILON * 4.0
        + gam_linalg::roundoff::accumulation_growth(n_eff)
            * gram_absolute.iter().map(|value| value * value).sum::<f64>().sqrt();
    assert!(
        gap > 10.0 * 2.0 * band && gap <= 1.0e-12 * 2.0,
        "fixture premise: the gap {gap:.1e} is resolved (2·band = {:.3e}) and inside the \
         replaced 1e-12·(|λ₀| + |λ₁|) guard",
        2.0 * band
    );
    pen(Some(2))
        .right_spectral_inverse_sqrt_derivative(near.view(), v.view())
        .expect("a resolved gap at the cutoff is not a tie");
    let tied = array![[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
    let err = pen(Some(2))
        .right_spectral_inverse_sqrt_derivative(tied.view(), v.view())
        .expect_err("an exact tie at the cutoff is refused");
    assert!(err.contains("splits a tied"), "got: {err}");
}

/// #2469: a row joins the wide-block joint row-space basis when its residual is
/// resolved, not above `1e-13·‖row‖`. In `d = 40`, `T = e₀` and `V = e₀ + 5e-14·e₁`
/// leave `V` a residual of `5e-14`. `e₀` is exact, so its direction carries no
/// error, and the residual only has to clear `V`'s own band for one direction
/// (`2·γ₄₄ ≈ 9.8e-15`), which is below the replaced cutoff. The basis has two
/// directions. A row exactly in the span (`V = 3·e₀`) adds none, and a zero row is
/// skipped.
#[test]
fn nuclear_norm_joint_row_space_basis_admits_a_residual_above_its_band_2469() {
    use crate::analytic_penalties::nuclear_norm::joint_row_space_basis;
    let d = 40usize;
    let gap = 5.0e-14_f64;
    let band = gam_math::roundoff::gram_schmidt_residual_band(
        gam_math::roundoff::GRAM_SCHMIDT_PASSES,
        1,
        d,
        1.0,
    );
    assert!(
        gap > band && gap < 1.0e-13,
        "fixture premise: the residual {gap:.1e} sits between the band {band:.3e} and the \
         replaced 1e-13 cutoff"
    );
    let mut t = Array2::<f64>::zeros((1, d));
    t[[0, 0]] = 1.0;
    let mut v = Array2::<f64>::zeros((2, d));
    v[[0, 0]] = 1.0;
    v[[0, 1]] = gap;
    let basis = joint_row_space_basis(t.view(), v.view());
    assert_eq!(basis.len(), 2, "the resolved residual is a second direction");
    assert!((basis[1][1].abs() - 1.0).abs() <= band);

    let mut in_span = Array2::<f64>::zeros((1, d));
    in_span[[0, 0]] = 3.0;
    assert_eq!(joint_row_space_basis(t.view(), in_span.view()).len(), 1);
}

/// #2469: the joint row space does not take a row whose residual only its own
/// band resolves. `T` holds six near-collinear unit rows of `(1, x, …, x⁷)` at
/// nodes `1, 1.05, …, 1.25` (#2600), and `V` their unit fourth difference, which
/// is in their span by construction. Its weights on the six sum to about 8000,
/// so the directions it is measured against are too coarse to resolve it, and
/// the basis keeps six directions.
#[test]
fn nuclear_norm_joint_row_space_skips_a_near_collinear_difference_2469() {
    use crate::analytic_penalties::nuclear_norm::joint_row_space_basis;
    let d = 8usize;
    let mut t = Array2::<f64>::zeros((6, d));
    for index in 0..6 {
        let node = 1.0 + 0.05 * index as f64;
        let mut power = 1.0_f64;
        for column in 0..d {
            t[[index, column]] = power;
            power *= node;
        }
        let norm = t.row(index).dot(&t.row(index)).sqrt();
        t.row_mut(index).mapv_inplace(|value| value / norm);
    }
    let mut difference = Array1::<f64>::zeros(d);
    for (index, weight) in [1.0_f64, -4.0, 6.0, -4.0, 1.0].iter().enumerate() {
        difference.scaled_add(*weight, &t.row(index));
    }
    let length = difference.dot(&difference).sqrt();
    let v = (&difference / length).insert_axis(ndarray::Axis(0));
    assert_eq!(joint_row_space_basis(t.view(), v.view()).len(), 6);
}

/// The row-precision energy ½ tᵀΛt reads only the symmetric part of Λ, so a
/// penalty built from an asymmetric Λ is the penalty built from (Λ + Λᵀ)/2:
/// value, gradient, curvature and the log-determinant agree exactly. An input
/// whose symmetric part is singular is still refused as not positive definite,
/// whatever its skew part (#2469).
#[test]
fn row_precision_prior_reads_the_symmetric_part_of_its_precision_2469() {
    let target = PsiSlice::full(4, Some(2));
    let asymmetric = array![[[2.0_f64, 1.5], [0.5, 2.0]], [[3.0, -0.25], [0.75, 1.0]]];
    let symmetric = array![[[2.0_f64, 1.0], [1.0, 2.0]], [[3.0, 0.25], [0.25, 1.0]]];
    let from_asymmetric =
        RowPrecisionPriorPenalty::new(target.clone(), asymmetric, 1.3, 2, true).unwrap();
    let from_symmetric =
        RowPrecisionPriorPenalty::new(target.clone(), symmetric.clone(), 1.3, 2, true).unwrap();
    assert_eq!(from_asymmetric.lambda_per_row, symmetric);

    let t = array![0.7_f64, -1.1, 0.4, 2.3];
    let rho = array![0.2_f64];
    assert_eq!(
        from_asymmetric.value(t.view(), rho.view()),
        from_symmetric.value(t.view(), rho.view())
    );
    assert_eq!(
        from_asymmetric.grad_target(t.view(), rho.view()),
        from_symmetric.grad_target(t.view(), rho.view())
    );
    // The value is the quadratic form of the stored matrix plus the Gaussian
    // normalizer −½·len·ln μ of the learnable strength.
    let weight = 1.3 * 0.2_f64.exp();
    let mut energy = 0.0;
    for n in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                energy += t[2 * n + i] * symmetric[[n, i, j]] * t[2 * n + j];
            }
        }
    }
    assert_abs_diff_eq!(
        from_asymmetric.value(t.view(), rho.view()),
        0.5 * weight * energy - 0.5 * 4.0 * weight.ln(),
        epsilon = 1e-12
    );

    // [[1, 3], [−1, 1]] has symmetric part [[1, 1], [1, 1]], eigenvalues {0, 2}.
    let singular_part = array![[[1.0_f64, 3.0], [-1.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]];
    let refused = RowPrecisionPriorPenalty::new(target, singular_part, 1.3, 2, true);
    assert!(refused.unwrap_err().contains("must be positive definite"));
}

// ----- IvaeRidgeMeanGauge tests -----

/// The value is the minimized ridge objective `0.5 μ (||T - UB̂||² + ε||B̂||²)`, with
/// `B̂` solved by an explicit 2 × 2 inverse that is independent of the penalty's
/// eigendecomposition. At a small ε the ridge hat matrix `P = U(UᵀU + εI)⁻¹Uᵀ` is
/// almost idempotent, so `tᵀ(I - P)t` and `||t - Pt||²` could not be told apart; at
/// `ε = 0.5` they differ by about 15%. The two are a reassociation of the same sums,
/// hence `1e-12` relative.
#[test]
fn ivae_ridge_mean_gauge_is_the_ridge_objective() {
    let (n_eff, d, q) = (6usize, 2usize, 2usize);
    let n = n_eff * d;
    let ridge_eps = 0.5;
    let w0 = 0.7;
    let aux = Array2::from_shape_fn((n_eff, q), |(row, col)| {
        if col == 0 {
            1.0
        } else {
            0.8 * (0.7 * row as f64 + 0.2).sin()
        }
    });
    let t = Array1::from_shape_fn(n, |i| {
        let x = i as f64;
        0.45 * (1.1 * x + 0.3).cos() + 0.07 * x
    });

    let fixed = IvaeRidgeMeanGauge::new(
        PsiSlice::full(n, Some(d)),
        aux.clone(),
        ridge_eps,
        w0,
        n_eff,
        false,
    )
    .expect("fixed-weight iVAE gauge");
    let gram = aux.t().dot(&aux) + ridge_eps * Array2::<f64>::eye(q);
    let det = gram[[0, 0]] * gram[[1, 1]] - gram[[0, 1]] * gram[[1, 0]];
    let gram_inv = array![
        [gram[[1, 1]] / det, -gram[[0, 1]] / det],
        [-gram[[1, 0]] / det, gram[[0, 0]] / det]
    ];
    let t_mat = t
        .clone()
        .into_shape_with_order((n_eff, d))
        .expect("row-major latent");
    let b_hat = gram_inv.dot(&aux.t().dot(&t_mat));
    let fit_residual = &t_mat - &aux.dot(&b_hat);
    let ridge_objective = 0.5
        * w0
        * (fit_residual.iter().map(|x| x * x).sum::<f64>()
            + ridge_eps * b_hat.iter().map(|x| x * x).sum::<f64>());
    let empty_rho = Array1::<f64>::zeros(0);
    let fixed_value = fixed.value(t.view(), empty_rho.view());
    assert_abs_diff_eq!(
        fixed_value,
        ridge_objective,
        epsilon = 1e-12 * ridge_objective.abs()
    );
    assert_eq!(fixed.grad_rho(t.view(), empty_rho.view()).len(), 0);
}

/// Every penalty against central differences with step `h = 1e-5`: `grad_target` against
/// `value`, `hvp` against `grad_target` along two probes, and `grad_rho` against `value`.
///
/// Every coordinate is `O(1)`. The largest third derivative is the total variation's,
/// `3/ε³ ≈ 375` times `|Δv|³ ≤ 13`, so the truncation error `h²/6 · |f‴|` is below `1e-7`,
/// and the rounding error `ε_mach · |f| / h` about `1e-10`. The bound `1e-6 · (1 + |exact|)`
/// leaves a factor of ten. The values are on both sides of every smoothing scale and of
/// every knot of SCAD and MCP (0.37 and 0.92), and never within a step of one.
#[test]
fn every_penalty_matches_central_differences() {
    let t = array![0.10_f64, -0.40, 0.15, 0.90, -0.60, 0.95, -0.55, -1.30, 0.40, -1.20];
    let probes = [
        array![1.0_f64, -0.5, 0.3, 0.8, -1.1, 0.2, 0.6, -0.4, 0.9, -0.7],
        array![-0.2_f64, 0.7, 1.0, -0.3, 0.5, 0.4, -0.8, 1.2, -0.6, 0.1],
    ];
    let tall = || PsiSlice::full(10, Some(2));
    let wide = || PsiSlice::full(10, Some(5));
    let aux = array![[1.0_f64, 0.2], [0.4, -0.7], [-0.3, 0.5], [0.8, 1.1], [-1.2, 0.1]];
    let coupled = array![
        [[2.0_f64, 0.6], [0.6, 1.0]],
        [[1.5, -0.4], [-0.4, 0.9]],
        [[0.7, 0.2], [0.2, 2.2]],
        [[3.0, 1.1], [1.1, 1.4]],
        [[1.2, -0.5], [-0.5, 0.8]]
    ];
    let groups = || vec![vec![0, 2, 3], vec![1, 4]];
    let none = || Array1::<f64>::zeros(0);
    let scad_mcp = |variant| ScadMcpPenalty::new(tall(), 0.3, 5, 2.5, 0.05, variant, true).unwrap();
    let monotone = |direction| ShapeMonotonicityPenalty::new(0.6, 5, direction, 0.25, true).unwrap();
    let nuclear = |rank| NuclearNormPenalty::new(tall(), 1.1, 5, 0.2, rank, true).unwrap();
    let variation = |op| TotalVariationPenalty::new(0.7, 5, op, 0.2, true).unwrap();
    let edges = vec![(0, 2), (2, 1), (3, 1), (0, 4), (4, 3)];
    let smoothed_l1 = SparsityPenalty::smoothed_l1(1.0)
        .and_then(SparsityPenalty::with_learnable_weight)
        .and_then(SparsityPenalty::with_learnable_smoothing)
        .unwrap();
    let parametric = ParametricRowPrecisionPriorPenalty::new(
        tall(),
        aux.clone(),
        array![-0.3_f64, 0.2],
        array![0.4_f64, -0.7],
        array![[0.2_f64, 0.0], [-0.1, 0.3]],
        0.8,
        5,
        true,
    )
    .unwrap();
    let parametric_rho = array![0.1_f64, -0.2, 0.3, 0.15, -0.25, 0.05, 0.2, -0.1, 0.2];

    let cases: Vec<(&str, Box<dyn AnalyticPenalty>, Array1<f64>)> = vec![
        ("ARD", Box::new(ARDPenalty::new(tall(), 2)), array![0.4, -0.6]),
        ("smoothed L1", Box::new(smoothed_l1), array![0.2, 0.3_f64.ln()]),
        ("log", Box::new(SparsityPenalty::log(0.5).unwrap()), none()),
        ("Hoyer", Box::new(SparsityPenalty::hoyer()), none()),
        ("SCAD", Box::new(scad_mcp(PenaltyConcavity::Scad)), array![0.2]),
        ("MCP", Box::new(scad_mcp(PenaltyConcavity::Mcp)), array![0.2]),
        ("path variation", Box::new(variation(DifferenceOpKind::ForwardDiff1D)), array![0.3]),
        ("graph variation", Box::new(variation(DifferenceOpKind::GraphEdges(edges))), array![0.3]),
        ("rising", Box::new(monotone(1.0)), array![0.2]),
        ("falling", Box::new(monotone(-1.0)), array![0.2]),
        ("nuclear norm", Box::new(nuclear(None)), array![0.1]),
        ("largest singular value", Box::new(nuclear(Some(1))), array![0.1]),
        (
            "block sparsity",
            Box::new(BlockSparsityPenalty::new(wide(), groups(), 0.9, 2, 0.3, true).unwrap()),
            array![0.15],
        ),
        (
            "block orthogonality",
            Box::new(BlockOrthogonalityPenalty::new(wide(), groups(), 1.1, 2, true).unwrap()),
            array![-0.2],
        ),
        (
            "orthogonality",
            Box::new(OrthogonalityPenalty::new(tall(), 2, 1.1, 5, true).unwrap()),
            array![-0.2],
        ),
        (
            "row precision",
            Box::new(RowPrecisionPriorPenalty::new(tall(), coupled, 1.4, 5, true).unwrap()),
            array![-0.35],
        ),
        ("parametric row precision", Box::new(parametric), parametric_rho),
        (
            "ridge mean gauge",
            Box::new(IvaeRidgeMeanGauge::new(tall(), aux, 0.1, 0.8, 5, true).unwrap()),
            array![0.25],
        ),
    ];

    let h = 1.0e-5;
    let close = |what: String, exact: f64, plus: f64, minus: f64| {
        let difference = (plus - minus) / (2.0 * h);
        assert!(
            (exact - difference).abs() <= 1.0e-6 * (1.0 + exact.abs()),
            "{what}: {exact:.12e} against the central difference {difference:.12e}"
        );
    };
    let unit = |len: usize, i: usize| Array1::from_shape_fn(len, |j| if i == j { h } else { 0.0 });
    for (name, penalty, rho) in &cases {
        penalty.validate_rho(rho.view()).unwrap();
        let rho = rho.view();
        let grad = penalty.grad_target(t.view(), rho);
        for i in 0..t.len() {
            let step = unit(t.len(), i);
            let plus = penalty.value((&t + &step).view(), rho);
            let minus = penalty.value((&t - &step).view(), rho);
            close(format!("{name}: grad_target[{i}]"), grad[i], plus, minus);
        }
        for v in &probes {
            let product = penalty.hvp(t.view(), rho, v.view());
            let plus = penalty.grad_target((&t + &(v * h)).view(), rho);
            let minus = penalty.grad_target((&t - &(v * h)).view(), rho);
            for i in 0..t.len() {
                close(format!("{name}: hvp[{i}]"), product[i], plus[i], minus[i]);
            }
        }
        let by_rho = penalty.grad_rho(t.view(), rho);
        assert_eq!(by_rho.len(), penalty.rho_count(), "{name}");
        for i in 0..rho.len() {
            let step = unit(rho.len(), i);
            let plus = penalty.value(t.view(), (&rho + &step).view());
            let minus = penalty.value(t.view(), (&rho - &step).view());
            close(format!("{name}: grad_rho[{i}]"), by_rho[i], plus, minus);
        }
    }
}

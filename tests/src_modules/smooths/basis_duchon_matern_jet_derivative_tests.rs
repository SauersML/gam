#[test]
fn test_duchon_radial_jets_t_equals_q_r_over_r_fd() {
    // Finite-difference check: t = q' / r, so
    //   t ≈ (q(r+ε) - q(r-ε)) / (2ε·r).
    // Uses a 4-point Richardson-extrapolated central stencil so the
    // truncation error is O(h^4) rather than O(h^2), which keeps the
    // relative error below 1e-3 even at r = 0.1 where q''' is steep.
    let p_order = duchon_p_from_nullspace_order(DuchonNullspaceOrder::Linear);
    let s_order = 3usize;
    let k_dim = 4usize;
    let length_scale = 0.85;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);

    for &r in &[0.1, 0.5, 1.0, 2.0] {
        let eps = 1e-3 * r;
        let jets_2p = duchon_radial_jets(
            r + 2.0 * eps,
            length_scale,
            p_order,
            s_order,
            k_dim,
            &coeffs,
        )
        .expect("jets+2h");
        let jets_p = duchon_radial_jets(r + eps, length_scale, p_order, s_order, k_dim, &coeffs)
            .expect("jets+h");
        let jets_m = duchon_radial_jets(r - eps, length_scale, p_order, s_order, k_dim, &coeffs)
            .expect("jets-h");
        let jets_2m = duchon_radial_jets(
            r - 2.0 * eps,
            length_scale,
            p_order,
            s_order,
            k_dim,
            &coeffs,
        )
        .expect("jets-2h");
        let jets =
            duchon_radial_jets(r, length_scale, p_order, s_order, k_dim, &coeffs).expect("jets");
        // 5-point central difference: (-f(x+2h) + 8 f(x+h) - 8 f(x-h) + f(x-2h)) / (12h).
        let q_prime_fd = (-jets_2p.q + 8.0 * jets_p.q - 8.0 * jets_m.q + jets_2m.q) / (12.0 * eps);
        let t_fd = q_prime_fd / r;
        let rel = if jets.t.abs() > 1e-15 {
            ((jets.t - t_fd) / jets.t).abs()
        } else {
            (jets.t - t_fd).abs()
        };
        assert!(
            rel < 1e-3,
            "t FD mismatch at r={r}: jets.t={}, fd={t_fd}, rel_err={rel}",
            jets.t,
        );
    }
}

#[test]
fn test_duchon_radial_jets_t_derivatives_match_finite_difference() {
    // Uses a 5-point central stencil (O(h^4) truncation) for t_r. The
    // step must be large enough that partial-fraction cancellation in
    // the double-precision t values does not dominate the difference.
    let p_order = duchon_p_from_nullspace_order(DuchonNullspaceOrder::Linear);
    let s_order = 3usize;
    let k_dim = 4usize;
    let length_scale = 0.85;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);

    for &r in &[0.1_f64, 0.5, 1.0, 2.0] {
        let h = 1e-2 * r.max(1e-6);
        let jets_2p =
            duchon_radial_jets(r + 2.0 * h, length_scale, p_order, s_order, k_dim, &coeffs)
                .expect("jets+2h");
        let jets_p = duchon_radial_jets(r + h, length_scale, p_order, s_order, k_dim, &coeffs)
            .expect("jets+h");
        let jets_m = duchon_radial_jets(r - h, length_scale, p_order, s_order, k_dim, &coeffs)
            .expect("jets-h");
        let jets_2m =
            duchon_radial_jets(r - 2.0 * h, length_scale, p_order, s_order, k_dim, &coeffs)
                .expect("jets-2h");
        let jets =
            duchon_radial_jets(r, length_scale, p_order, s_order, k_dim, &coeffs).expect("jets");

        // 5-point central first derivative:
        //   f'(x) ≈ (-f(x+2h) + 8 f(x+h) - 8 f(x-h) + f(x-2h)) / (12h).
        let t_r_fd = (-jets_2p.t + 8.0 * jets_p.t - 8.0 * jets_m.t + jets_2m.t) / (12.0 * h);
        let rel_t_r = if jets.t_r.abs() > 1e-15 {
            ((jets.t_r - t_r_fd) / jets.t_r).abs()
        } else {
            (jets.t_r - t_r_fd).abs()
        };
        assert!(
            rel_t_r < 1e-2,
            "t_r FD mismatch at r={r}: jets.t_r={}, fd={t_r_fd}, rel_err={rel_t_r}",
            jets.t_r,
        );
        assert!(jets.t_rr.is_finite(), "expected finite t_rr at r={r}");
    }
}

#[test]
fn test_duchon_radial_jets_t_collision_matches_nearby() {
    // The collision limit t(0) should be close to t at small r.
    let p_order = duchon_p_from_nullspace_order(DuchonNullspaceOrder::Linear);
    let s_order = 4usize;
    let k_dim = 4usize;
    let length_scale = 0.85;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);

    let jets_0 = duchon_radial_jets(0.0, length_scale, p_order, s_order, k_dim, &coeffs)
        .expect("jets at origin");
    // Evaluate at a small radius
    let r_small = 1e-4 * length_scale;
    let jets_small = duchon_radial_jets(r_small, length_scale, p_order, s_order, k_dim, &coeffs)
        .expect("jets at small r");

    let rel = if jets_0.t.abs() > 1e-15 {
        ((jets_0.t - jets_small.t) / jets_0.t).abs()
    } else {
        (jets_0.t - jets_small.t).abs()
    };
    assert!(
        rel < 1e-2,
        "t collision limit should be close to nearby value: t(0)={}, t(r_small)={}, rel_err={rel}",
        jets_0.t,
        jets_small.t,
    );
}

#[test]
fn test_duchon_radial_jets_t_derivative_collision_limits_are_exact() {
    let p_order = duchon_p_from_nullspace_order(DuchonNullspaceOrder::Linear);
    let s_order = 5usize;
    let k_dim = 4usize;
    let length_scale = 0.85;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    let t_rr_collision =
        duchon_phi_rrrrrr_collision(length_scale, p_order, s_order, k_dim, &coeffs)
            .expect("collision phi''''''")
            / 15.0;

    let jets_0 = duchon_radial_jets(0.0, length_scale, p_order, s_order, k_dim, &coeffs)
        .expect("jets at origin");
    assert!(
        jets_0.t_r.abs() < 1e-12,
        "expected t_r(0)=0, got {}",
        jets_0.t_r
    );
    assert!(
        (jets_0.t_rr - t_rr_collision).abs() < 1e-12,
        "expected exact t_rr(0) collision limit, got {} vs {}",
        jets_0.t_rr,
        t_rr_collision
    );
}

#[test]
fn test_duchon_high_dim_single_matern_block_operator_jets_are_stable() {
    let p_order = 0usize;
    let s_order = 1usize;
    let k_dim = 16usize;
    let length_scale = 1.0;
    let kappa = 1.0 / length_scale;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, kappa);
    let r = 1e-5;

    let jets = duchon_radial_jets(r, length_scale, p_order, s_order, k_dim, &coeffs).expect("jets");

    // A single Matérn block with p=0, s=1, d=16 sits below the kernel-existence
    // threshold `2(p+s) > d` that `validate_duchon_collocation_orders` enforces
    // for every production design: its spectrum `(κ²+|ω|²)^{-1}` is not
    // integrable in 16 dimensions, the kernel is `~ r^{-14}` at the origin, and
    // its operator scalars at a near-collision radius are astronomically large
    // BECAUSE that is their value, not because an evaluator lost digits.
    //
    // The previous assertion here demanded `|q|, |t|, |φ''|, |lap| ≤ 1e6`. It
    // held only because the single-integral evaluator of the time carried a
    // `1/Γ(p)` prefactor, which is `1/Γ(0) = 0` for `p = 0`: every jet of this
    // block was returned as exactly `0.0`, and the test pinned that silent zero
    // as "regularization" (the same evaluator was 1 % off for half-integer `b`
    // and 100 % off at large `κr`, see `duchon_radial_profile`). The reduction
    // does not exist for `p = 0`, so the block now takes the bare partial-fraction
    // path — a single Matérn block, no cancellation — and what this test can
    // truthfully pin is that its jets are finite, non-zero, and satisfy the
    // operator identities, mirroring the sibling
    // `test_duchon_high_dim_*_remain_finite_and_consistent` tests.
    assert!(jets.q.is_finite(), "q must be finite, got {}", jets.q);
    assert!(jets.t.is_finite(), "t must be finite, got {}", jets.t);
    assert!(jets.t_r.is_finite(), "t_r must be finite, got {}", jets.t_r);
    assert!(
        jets.t_rr.is_finite(),
        "t_rr must be finite, got {}",
        jets.t_rr
    );
    assert!(
        jets.phi_rr.is_finite(),
        "phi_rr must be finite, got {}",
        jets.phi_rr
    );
    assert!(jets.lap.is_finite(), "lap must be finite, got {}", jets.lap);
    assert!(
        jets.phi != 0.0 && jets.q != 0.0 && jets.t != 0.0,
        "a p=0 block's jets are its own values, never the silent zero of 1/Γ(0): \
         phi={} q={} t={}",
        jets.phi,
        jets.q,
        jets.t
    );

    // Internal operator-consistency identities the production jets must satisfy
    // (φ'' = q + r²·t; Laplacian = d·q + r²·t), independent of the raw block.
    assert!(
        ((jets.phi_rr - (jets.q + r * r * jets.t)).abs()) <= 1e-10 * jets.phi_rr.abs().max(1.0)
    );
    assert!(
        ((jets.lap - (k_dim as f64 * jets.q + r * r * jets.t)).abs())
            <= 1e-10 * jets.lap.abs().max(1.0)
    );
}

#[test]
fn test_duchon_high_dim_single_matern_block_subfloor_jets_stay_stable() {
    let p_order = 0usize;
    let s_order = 1usize;
    let k_dim = 16usize;
    let length_scale = 1.0;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    let r_floor = DUCHON_DERIVATIVE_R_FLOOR_REL * length_scale;
    let r_small = 0.25 * r_floor;

    let jets_small = duchon_radial_jets(r_small, length_scale, p_order, s_order, k_dim, &coeffs)
        .expect("sub-floor jets");
    let jets_floor = duchon_radial_jets(r_floor, length_scale, p_order, s_order, k_dim, &coeffs)
        .expect("floor jets");

    assert!(jets_small.q.is_finite());
    assert!(jets_small.t.is_finite());
    assert!(jets_small.lap.is_finite());
    assert!((jets_small.q - jets_floor.q).abs() <= 1e-12 * jets_floor.q.abs().max(1.0));
    assert!((jets_small.t - jets_floor.t).abs() <= 1e-12 * jets_floor.t.abs().max(1.0));
    assert!((jets_small.lap - jets_floor.lap).abs() <= 1e-12 * jets_floor.lap.abs().max(1.0));
}

#[test]
fn test_duchon_high_dim_mixed_operator_jets_remain_finite_and_consistent() {
    let p_order = duchon_p_from_nullspace_order(DuchonNullspaceOrder::Linear);
    let s_order = 4usize;
    let k_dim = 16usize;
    let length_scale = 1.0;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    let r = 1e-5;

    let jets = duchon_radial_jets(r, length_scale, p_order, s_order, k_dim, &coeffs).expect("jets");

    assert!(jets.q.is_finite());
    assert!(jets.t.is_finite());
    assert!(jets.t_r.is_finite());
    assert!(jets.t_rr.is_finite());
    assert!(
        ((jets.phi_rr - (jets.q + r * r * jets.t)).abs()) <= 1e-10 * jets.phi_rr.abs().max(1.0)
    );
    assert!(
        ((jets.lap - (k_dim as f64 * jets.q + r * r * jets.t)).abs())
            <= 1e-10 * jets.lap.abs().max(1.0)
    );
}

#[test]
fn test_duchon_kernel_radial_triplet_uses_collisionphi_rr_at_origin() {
    let p_order = duchon_p_from_nullspace_order(DuchonNullspaceOrder::Linear);
    let s_order = 3usize;
    let k_dim = 4usize;
    let length_scale = 0.85;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    let (_, phi_r, phi_rr) = duchon_kernel_radial_triplet(
        0.0,
        Some(length_scale),
        p_order,
        s_order as f64,
        k_dim,
        Some(&coeffs),
    )
    .expect("radial triplet at origin");
    let (phi_rr_collision, _, _) =
        duchonphi_rr_collision_psi_triplet(length_scale, p_order, s_order, k_dim, &coeffs)
            .expect("collision phi_rr");

    assert!(phi_r.abs() < 1e-12);
    assert!((phi_rr - phi_rr_collision).abs() < 1e-12);
}

#[test]
fn test_matern_aniso_operator_penalties_use_cross_provider() {
    let data = array![
        [0.0, 0.0],
        [1.0, 0.2],
        [0.3, 1.1],
        [0.9, 0.8],
        [0.4, 0.5],
        [0.7, 0.1]
    ];
    let centers = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let spec = MaternBasisSpec {
        periodic: None,
        center_strategy: CenterStrategy::UserProvided(centers),
        length_scale: MaternLengthScale::fixed(0.9),
        nu: MaternNu::FiveHalves,
        include_intercept: false,
        double_penalty: false,
        identifiability: MaternIdentifiability::CenterSumToZero,
        aniso_log_scales: Some(vec![0.1, -0.1]),
    };

    let basis = build_matern_basis(data.view(), &spec).expect("aniso Matérn basis");
    let derivs = build_matern_basis_log_kappa_aniso_derivatives(data.view(), &spec)
        .expect("aniso Matérn derivatives");
    let expected_cols = basis.design.ncols();

    assert_eq!(derivs.penalties_cross_pairs, vec![(0, 1)]);
    let cross_penalties = derivs
        .penalties_cross_provider
        .as_ref()
        .expect("aniso Matérn cross penalties should be provider-backed")
        .evaluate(0, 1)
        .expect("aniso Matérn cross penalties");
    assert!(!cross_penalties.is_empty());
    for penalty in &cross_penalties {
        assert_eq!(penalty.nrows(), expected_cols);
        assert_eq!(penalty.ncols(), expected_cols);
    }
}

#[test]
fn test_pure_duchon_default_tuple_rejects_insufficient_nullspace() {
    let data = array![[0.0, 0.1], [0.2, 0.0], [0.4, 0.2], [0.6, 0.4], [0.8, 0.5]];
    let centers = data.slice(s![0..4, ..]).to_owned();
    let spec = DuchonBasisSpec {
        radial_reparam: None,
        periodic: None,
        center_strategy: CenterStrategy::UserProvided(centers),
        length_scale: None,
        power: 2.0,
        nullspace_order: DuchonNullspaceOrder::Zero,
        identifiability: SpatialIdentifiability::None,
        aniso_log_scales: None,
        operator_penalties: DuchonOperatorPenaltySpec::default(),
        boundary: OneDimensionalBoundary::Open,
    };
    let err = match build_duchon_basis(data.view(), &spec) {
        Ok(_) => panic!("pure Duchon default tuple violates the nullspace-order condition"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("power < dimension/2"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_pure_duchon_default_counterexample_is_rejected() {
    let centers = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let block_order = pure_duchon_block_order(
        duchon_p_from_nullspace_order(DuchonNullspaceOrder::Zero),
        2.0,
    );
    let k23 = polyharmonic_kernel(2.0_f64.sqrt(), (block_order) as f64, 2);
    let alpha = [-2.0, 1.0, 1.0];
    let qform = 2.0 * alpha[1] * alpha[2] * k23;
    assert!(
        qform < 0.0,
        "the raw pure Duchon default tuple is indefinite under the constant-only side condition"
    );

    let spec = DuchonBasisSpec {
        radial_reparam: None,
        periodic: None,
        center_strategy: CenterStrategy::UserProvided(centers.clone()),
        length_scale: None,
        power: 2.0,
        nullspace_order: DuchonNullspaceOrder::Zero,
        identifiability: SpatialIdentifiability::None,
        aniso_log_scales: None,
        operator_penalties: DuchonOperatorPenaltySpec::default(),
        boundary: OneDimensionalBoundary::Open,
    };
    let err = match build_duchon_basis(centers.view(), &spec) {
        Ok(_) => panic!("indefinite pure Duchon counterexample should be rejected"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("power < dimension/2"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_pure_duchon_10d_a2_diagonal_is_infinite_not_zero() {
    let value = polyharmonic_kernel(0.0, 2.0, 10);
    assert!(
        value.is_infinite() && value.is_sign_positive(),
        "d=10, a=2 pure polyharmonic diagonal should be +inf, got {value}"
    );

    let near_zero = polyharmonic_kernel(1.0e-3, 2.0, 10);
    let expected = 1.0 / (8.0 * std::f64::consts::PI.powi(5)) * 1.0e18;
    assert!(
        ((near_zero - expected) / expected).abs() < 1e-12,
        "unexpected d=10, a=2 near-origin value: got {near_zero}, expected {expected}"
    );
}

#[test]
fn test_matern_radial_triplet_matches_finite_difference() {
    let r = 0.37;
    let length_scale = 0.9;
    let nu = MaternNu::FiveHalves;
    let (phi, phi_r, phi_rr, _) =
        matern_kernel_radial_tripletwith_safe_ratio(r, length_scale, nu).expect("triplet");
    let h = 1e-6;
    let fp = matern_kernel_from_distance(r + h, length_scale, nu).expect("fp");
    let fm = matern_kernel_from_distance((r - h).max(0.0), length_scale, nu).expect("fm");
    let firstfd = (fp - fm) / (2.0 * h);
    let secondfd = (fp - 2.0 * phi + fm) / (h * h);
    assert_eq!(phi_r.signum(), firstfd.signum());
    assert_eq!(phi_rr.signum(), secondfd.signum());
    assert!((phi_r - firstfd).abs() < 5e-5);
    assert!((phi_rr - secondfd).abs() < 1e-3);
}

#[test]
fn test_matern_safe_ratio_matches_closed_form_limits_atzero() {
    let ls = 1.7;
    let kappa = 1.0 / ls;
    let (_, _, _, r32) =
        matern_kernel_radial_tripletwith_safe_ratio(0.0, ls, MaternNu::ThreeHalves)
            .expect("three-halves");
    let (_, _, _, r52) = matern_kernel_radial_tripletwith_safe_ratio(0.0, ls, MaternNu::FiveHalves)
        .expect("five-halves");
    let (_, _, _, r72) =
        matern_kernel_radial_tripletwith_safe_ratio(0.0, ls, MaternNu::SevenHalves)
            .expect("seven-halves");
    let (_, _, _, r92) = matern_kernel_radial_tripletwith_safe_ratio(0.0, ls, MaternNu::NineHalves)
        .expect("nine-halves");
    assert!((r32 - (-3.0 * kappa * kappa)).abs() < 1e-12);
    assert!((r52 - (-(5.0 / 3.0) * kappa * kappa)).abs() < 1e-12);
    assert!((r72 - (-(7.0 / 5.0) * kappa * kappa)).abs() < 1e-12);
    assert!((r92 - (-(9.0 / 7.0) * kappa * kappa)).abs() < 1e-12);
}

/// `φ(r) = exp(−r/ℓ)` has a cusp at a center, so `φ'(r)/r = −s·exp(−s r)/r` has
/// no limit as `r → 0⁺` (#2469). The ratio is exact at every positive `r`,
/// including below the retired `r.max(1e-12)` floor, and a collision refuses
/// instead of returning the floor's `−s·1e12`.
#[test]
fn test_matern_ratio_half_is_exact_at_small_r_and_refuses_at_collision() {
    let ls = 1.3;
    let s = 1.0 / ls;
    for r in [1.0e-3_f64, 1.0e-13, 1.0e-200] {
        let (_, _, _, ratio) = matern_kernel_radial_tripletwith_safe_ratio(r, ls, MaternNu::Half)
            .expect("nu=1/2 triplet at r > 0");
        let exact = -s * (-(s * r)).exp() / r;
        assert!(
            (ratio - exact).abs() <= 1e-12 * exact.abs(),
            "nu=1/2 ratio at r={r:e} must be -s exp(-s r)/r = {exact:e}, got {ratio:e}"
        );
    }
    assert!(
        matern_kernel_radial_tripletwith_safe_ratio(0.0, ls, MaternNu::Half).is_err(),
        "nu=1/2 has no radial ratio at a collision"
    );
    let center = ndarray::array![[0.4_f64, -0.2]];
    let refused =
        matern_input_location_hessian_nd(center.view(), center.view(), ls, MaternNu::Half, None);
    assert!(
        matches!(
            refused,
            Err(BasisError::DegenerateAtCollision { dim: 2, .. })
        ),
        "the nu=1/2 input-location Hessian at a center must refuse with DegenerateAtCollision"
    );
    let off_center = ndarray::array![[0.9_f64, 0.1]];
    let hessian = matern_input_location_hessian_nd(
        off_center.view(),
        center.view(),
        ls,
        MaternNu::Half,
        None,
    )
    .expect("nu=1/2 input-location Hessian off a center");
    assert!(hessian.iter().all(|value| value.is_finite()));
}

#[test]
fn test_duchon_radial_triplet_matches_finite_difference_away_fromzero() {
    let r = 0.42;
    let length_scale = 1.1;
    let p_order = duchon_p_from_nullspace_order(DuchonNullspaceOrder::Linear);
    let s_order = 3usize;
    let dim = 4usize;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    let (phi, phi_r, phi_rr) = duchon_kernel_radial_triplet(
        r,
        Some(length_scale),
        p_order,
        s_order as f64,
        dim,
        Some(&coeffs),
    )
    .expect("triplet");
    let h = 1e-5;
    let fp = duchon_matern_kernel_general_from_distance(
        r + h,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        Some(&coeffs),
    )
    .expect("fp");
    let fm = duchon_matern_kernel_general_from_distance(
        r - h,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        Some(&coeffs),
    )
    .expect("fm");
    let firstfd = (fp - fm) / (2.0 * h);
    let secondfd = (fp - 2.0 * phi + fm) / (h * h);
    assert_eq!(phi_r.signum(), firstfd.signum());
    assert_eq!(phi_rr.signum(), secondfd.signum());
    assert!((phi_r - firstfd).abs() < 1e-3);
    assert!((phi_rr - secondfd).abs() < 1e-1);
}

#[test]
fn test_duchon_radial_triplet_closed_form_branch_matches_finite_difference() {
    // p=1,s=4,k=10 uses the exact K0/K1 branch with analytic derivatives.
    let r = 2.0;
    let length_scale = 1.0;
    let p_order = 1usize;
    let s_order = 4usize;
    let dim = 10usize;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    let (phi, phi_r, phi_rr) = duchon_kernel_radial_triplet(
        r,
        Some(length_scale),
        p_order,
        s_order as f64,
        dim,
        Some(&coeffs),
    )
    .expect("triplet");
    let h = 1e-5;
    let fp = duchon_matern_kernel_general_from_distance(
        r + h,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        Some(&coeffs),
    )
    .expect("fp");
    let fm = duchon_matern_kernel_general_from_distance(
        r - h,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        Some(&coeffs),
    )
    .expect("fm");
    let firstfd = (fp - fm) / (2.0 * h);
    let secondfd = (fp - 2.0 * phi + fm) / (h * h);
    assert_eq!(phi_r.signum(), firstfd.signum());
    assert_eq!(phi_rr.signum(), secondfd.signum());
    assert!((phi_r - firstfd).abs() < 2e-3);
    assert!(phi_rr.is_finite());
    assert!(secondfd.is_finite());
}

#[test]
fn test_duchon_radial_triplet_pure_polyharmonic_matches_finite_difference() {
    let r = 0.73;
    let length_scale = 1.0;
    let p_order = 1usize;
    let s_order = 0usize;
    let dim = 3usize;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    let (phi, phi_r, phi_rr) = duchon_kernel_radial_triplet(
        r,
        Some(length_scale),
        p_order,
        s_order as f64,
        dim,
        Some(&coeffs),
    )
    .expect("triplet");
    let h = 1e-6;
    let fp = duchon_matern_kernel_general_from_distance(
        r + h,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        Some(&coeffs),
    )
    .expect("fp");
    let fm = duchon_matern_kernel_general_from_distance(
        r - h,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        Some(&coeffs),
    )
    .expect("fm");
    let firstfd = (fp - fm) / (2.0 * h);
    let secondfd = (fp - 2.0 * phi + fm) / (h * h);
    assert_eq!(phi_r.signum(), firstfd.signum());
    assert_eq!(phi_rr.signum(), secondfd.signum());
    assert!((phi_r - firstfd).abs() < 1e-6);
    assert!((phi_rr - secondfd).abs() < 1e-4);
}

#[test]
fn test_collocation_derivatives_are_finite_at_rzero() {
    let centers = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let m_ops = build_matern_collocation_operator_matrices(
        centers.view(),
        None,
        0.8,
        MaternNu::FiveHalves,
        false,
        None,
        None,
    )
    .expect("matern ops");
    assert!(m_ops.d1.iter().all(|v| v.is_finite()));
    assert!(m_ops.d2.iter().all(|v| v.is_finite()));

    let d_ops = build_duchon_collocation_operator_matriceswithworkspace(
        centers.view(),
        centers.view(),
        None,
        Some(0.8),
        3.0,
        DuchonNullspaceOrder::Linear,
        None,
        None,
        2,
        None,
        &mut BasisWorkspace::default(),
    )
    .expect("duchon ops");
    assert!(d_ops.d1.iter().all(|v| v.is_finite()));
    assert!(d_ops.d2.iter().all(|v| v.is_finite()));
}

#[test]
fn test_matern_collocationweights_scalerows_by_sqrtweight() {
    let centers = array![[0.0, 0.0], [1.0, 0.0]];
    let unit = build_matern_collocation_operator_matrices(
        centers.view(),
        None,
        0.9,
        MaternNu::FiveHalves,
        false,
        None,
        None, // aniso_log_scales
    )
    .expect("unit weights");
    let weights = array![4.0, 1.0];
    let weighted = build_matern_collocation_operator_matrices(
        centers.view(),
        Some(weights.view()),
        0.9,
        MaternNu::FiveHalves,
        false,
        None,
        None, // aniso_log_scales
    )
    .expect("weighted");
    // First collocation row should scale by sqrt(4)=2.
    for j in 0..unit.d0.ncols() {
        assert!((weighted.d0[[0, j]] - 2.0 * unit.d0[[0, j]]).abs() < 1e-12);
    }
    // Second row has weight 1 -> unchanged.
    for j in 0..unit.d0.ncols() {
        assert!((weighted.d0[[1, j]] - unit.d0[[1, j]]).abs() < 1e-12);
    }
}

#[test]
fn matern_closed_form_should_decay_to_zero_not_nan_at_huge_distance() {
    let r = 1.0e308;
    let value = matern_kernel_from_distance(r, 1.0, MaternNu::NineHalves).expect("kernel");
    assert!(
        value == 0.0,
        "the Matérn kernel should decay to 0 for enormous finite distances, not produce NaN/Inf; got {value}"
    );

    let dpsi = matern_kernel_log_kappa_derivative_from_distance(r, 1.0, MaternNu::NineHalves)
        .expect("kernel first hyper-derivative");
    assert!(
        dpsi == 0.0,
        "the log-kappa derivative should also decay to 0 for enormous finite distances; got {dpsi}"
    );
    let d2psi =
        matern_kernel_log_kappasecond_derivative_from_distance(r, 1.0, MaternNu::NineHalves)
            .expect("kernel second hyper-derivative");
    assert!(
        d2psi == 0.0,
        "the second log-kappa derivative should also decay to 0 for enormous finite distances; got {d2psi}"
    );
}

#[test]
fn maternvalue_psi_triplet_should_decay_to_zero_not_nan_at_huge_distance() {
    let r = 1.0e308;
    let (value, dpsi, d2psi) =
        maternvalue_psi_triplet(r, 1.0, MaternNu::NineHalves).expect("psi triplet");
    assert!(
        value == 0.0,
        "maternvalue_psi_triplet value should decay to 0 for enormous finite distances; got {value}"
    );
    assert!(
        dpsi == 0.0,
        "maternvalue_psi_triplet first psi derivative should decay to 0 for enormous finite distances; got {dpsi}"
    );
    assert!(
        d2psi == 0.0,
        "maternvalue_psi_triplet second psi derivative should decay to 0 for enormous finite distances; got {d2psi}"
    );
}

#[test]
fn matern_operator_psi_triplet_should_decay_to_zero_not_nan_at_huge_distance() {
    let r = 1.0e308;
    let triplet =
        matern_operator_psi_triplet(r, 1.0, MaternNu::NineHalves, 3).expect("operator psi triplet");
    for (idx, value) in [
        triplet.0, triplet.1, triplet.2, triplet.3, triplet.4, triplet.5, triplet.6, triplet.7,
        triplet.8,
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            value == 0.0,
            "matern_operator_psi_triplet component {idx} should decay to 0 for enormous finite distances; got {value}"
        );
    }
}

#[test]
fn matern_nine_halves_log_kappasecond_derivative_matches_closed_form() {
    let r = 1.0_f64;
    let length_scale = 1.0_f64;
    let a = 3.0 * r / length_scale;
    let expected = (-a).exp()
        * (-(2.0 / 7.0) * a * a - (2.0 / 7.0) * a.powi(3) - (3.0 / 35.0) * a.powi(4)
            + (1.0 / 105.0) * a.powi(5)
            + (1.0 / 105.0) * a.powi(6));
    let actual = matern_kernel_log_kappasecond_derivative_from_distance(
        r,
        length_scale,
        MaternNu::NineHalves,
    )
    .expect("9/2 second log-kappa derivative");
    assert!(
        (actual - expected).abs() < 1e-15,
        "nu=9/2 second log-kappa derivative should match the closed form at r={r}, length_scale={length_scale}; got {actual} vs {expected}"
    );
}

#[test]
fn matern_operator_psi_triplet_should_match_closed_form_polynomials() {
    let r = 1.0_f64;
    let length_scale = 1.0_f64;

    // Pre-baked closed-form `(nu, a, expected_ratio, expected_lap)`
    // tuples for the three supported smoothnesses; eliminates any
    // need to match the broader `MaternNu` enum (which has variants
    // — `Half`, `ThreeHalves` — that this closed-form test does not
    // cover).
    let a52 = 5.0_f64.sqrt() * r / length_scale;
    let a72 = 7.0_f64.sqrt() * r / length_scale;
    let a92 = 3.0 * r / length_scale;
    let cases: [(MaternNu, f64, f64, f64); 3] = [
        (
            MaternNu::FiveHalves,
            a52,
            -(5.0 / 3.0) * (-a52).exp() * (a52 + 1.0),
            (5.0 / 3.0) * (-a52).exp() * (a52 * a52 - a52 - 1.0),
        ),
        (
            MaternNu::SevenHalves,
            a72,
            -(7.0 / 15.0) * (-a72).exp() * (a72 * a72 + 3.0 * a72 + 3.0),
            (7.0 / 15.0) * (-a72).exp() * (a72.powi(3) - 3.0 * a72 - 3.0),
        ),
        (
            MaternNu::NineHalves,
            a92,
            -(3.0 / 35.0) * (-a92).exp() * (a92.powi(3) + 6.0 * a92 * a92 + 15.0 * a92 + 15.0),
            (3.0 / 35.0)
                * (-a92).exp()
                * (a92.powi(4) + 2.0 * a92.powi(3) - 3.0 * a92 * a92 - 15.0 * a92 - 15.0),
        ),
    ];
    for (nu, _a, expected_ratio, expected_lap) in cases {
        let triplet =
            matern_operator_psi_triplet(r, length_scale, nu, 1).expect("operator psi triplet");
        let ratio = triplet.3;
        let lap = triplet.6;
        assert!(
            (ratio - expected_ratio).abs() < 1e-14,
            "phi'(r)/r closed form mismatch for nu={nu:?}: got {ratio} vs {expected_ratio}"
        );
        assert!(
            (lap - expected_lap).abs() < 1e-14,
            "phi'' closed form mismatch for nu={nu:?}: got {lap} vs {expected_lap}"
        );
    }
}

#[test]
fn matern_collocation_operator_matrices_should_match_closed_forms_in_1d() {
    let centers = array![[0.0], [1.0]];
    let length_scale = 1.0_f64;

    // Pre-baked `(nu, expected_phi, expected_ratio, expected_second)`
    // tuples for the three supported smoothnesses; eliminates the
    // need to match the wider `MaternNu` enum (which has `Half` and
    // `ThreeHalves` variants this closed-form test does not cover).
    let r = 1.0_f64;
    let a52 = 5.0_f64.sqrt() * r / length_scale;
    let a72 = 7.0_f64.sqrt() * r / length_scale;
    let a92 = 3.0 * r / length_scale;
    let cases: [(MaternNu, f64, f64, f64); 3] = [
        (
            MaternNu::FiveHalves,
            (1.0 + a52 + a52 * a52 / 3.0) * (-a52).exp(),
            -(5.0 / 3.0) * (-a52).exp() * (a52 + 1.0),
            (5.0 / 3.0) * (-a52).exp() * (a52 * a52 - a52 - 1.0),
        ),
        (
            MaternNu::SevenHalves,
            (1.0 + a72 + (2.0 / 5.0) * a72 * a72 + (1.0 / 15.0) * a72.powi(3)) * (-a72).exp(),
            -(7.0 / 15.0) * (-a72).exp() * (a72 * a72 + 3.0 * a72 + 3.0),
            (7.0 / 15.0) * (-a72).exp() * (a72.powi(3) - 3.0 * a72 - 3.0),
        ),
        (
            MaternNu::NineHalves,
            (1.0 + a92
                + (3.0 / 7.0) * a92 * a92
                + (2.0 / 21.0) * a92.powi(3)
                + (1.0 / 105.0) * a92.powi(4))
                * (-a92).exp(),
            -(3.0 / 35.0) * (-a92).exp() * (a92.powi(3) + 6.0 * a92 * a92 + 15.0 * a92 + 15.0),
            (3.0 / 35.0)
                * (-a92).exp()
                * (a92.powi(4) + 2.0 * a92.powi(3) - 3.0 * a92 * a92 - 15.0 * a92 - 15.0),
        ),
    ];
    for (nu, expected_phi, expected_ratio, expected_second) in cases {
        let ops = build_matern_collocation_operator_matrices(
            centers.view(),
            None,
            length_scale,
            nu,
            false,
            None,
            None,
        )
        .expect("matern collocation operators");

        assert!(
            (ops.d0[[1, 0]] - expected_phi).abs() < 1e-14,
            "D0 off-diagonal mismatch for nu={nu:?}: got {} vs {expected_phi}",
            ops.d0[[1, 0]]
        );
        // `d1` leaves out the decay to the nearest center.
        let slope = ops.d1[[1, 0]] * (-ops.decay).exp();
        assert!(
            (slope - expected_ratio).abs() < 1e-14,
            "D1 off-diagonal mismatch for nu={nu:?}: got {slope} vs {expected_ratio}"
        );
        // 1D: D2 has p*d*d = 2 rows; the Hessian is a single phi''(r) entry.
        // Off-diagonal pair (k=1, j=0): row index (k*d + a)*d + b = (1*1+0)*1+0 = 1.
        assert!(
            (ops.d2[[1, 0]] - expected_second).abs() < 1e-14,
            "D2 off-diagonal mismatch for nu={nu:?}: got {} vs {expected_second}",
            ops.d2[[1, 0]]
        );
        assert_eq!(
            ops.d2.nrows(),
            centers.nrows() * centers.ncols() * centers.ncols(),
            "D2 must expose full p*d*d Hessian rows"
        );
    }
}

// ---- anisotropic distance helper tests ----

#[test]
fn aniso_distance_isotropic_when_eta_zero() {
    // When all η_a = 0, exp(2·0) = 1, so aniso distance == Euclidean distance.
    let x = [1.0, 2.0, 3.0];
    let c = [4.0, 5.0, 6.0];
    let eta = [0.0, 0.0, 0.0];
    let iso_r = {
        let mut d2 = 0.0;
        for a in 0..3 {
            let h = x[a] - c[a];
            d2 += h * h;
        }
        d2.sqrt()
    };
    let (r, s) = aniso_distance_and_components(&x, &c, &eta);
    assert_abs_diff_eq!(r, iso_r, epsilon = 1e-14);
    assert_abs_diff_eq!(aniso_distance(&x, &c, &eta), iso_r, epsilon = 1e-14);
    // s_a components should sum to r²
    let s_sum: f64 = s.iter().sum();
    assert_abs_diff_eq!(s_sum, r * r, epsilon = 1e-14);
}

#[test]
fn aniso_distance_weighted_correctly() {
    // Two axes, η = [ln2, -ln2] so exp(2η) = [4, 1/4].
    // h = [1, 2], so s = [4·1, 0.25·4] = [4, 1], r = √5.
    let x = [3.0, 5.0];
    let c = [2.0, 3.0];
    let eta = [2.0_f64.ln(), -(2.0_f64.ln())];
    let (r, s) = aniso_distance_and_components(&x, &c, &eta);
    assert_abs_diff_eq!(s[0], 4.0, epsilon = 1e-12);
    assert_abs_diff_eq!(s[1], 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(r, 5.0_f64.sqrt(), epsilon = 1e-12);
    assert_abs_diff_eq!(
        aniso_distance(&x, &c, &eta),
        5.0_f64.sqrt(),
        epsilon = 1e-12
    );
}

#[test]
fn aniso_distance_components_sum_to_r_squared() {
    let x = [1.5, -0.3, 2.7, 0.1];
    let c = [0.2, 1.1, -0.5, 3.3];
    let eta = [0.5, -0.2, 0.1, -0.4];
    let (r, s) = aniso_distance_and_components(&x, &c, &eta);
    let s_sum: f64 = s.iter().sum();
    assert_abs_diff_eq!(s_sum, r * r, epsilon = 1e-12);
}

#[test]
fn aniso_distance_zero_displacement_gives_zero_component() {
    // When h_a = 0 for some axis, that s_a must be exactly 0.
    let x = [1.0, 5.0, 3.0];
    let c = [1.0, 2.0, 3.0]; // axis 0 and 2 have h=0
    let eta = [10.0, -5.0, -5.0]; // large eta on axis 0 should not matter
    let (r, s) = aniso_distance_and_components(&x, &c, &eta);
    assert_eq!(s[0], 0.0, "s_a should be exactly 0 when h_a = 0");
    assert_eq!(s[2], 0.0, "s_a should be exactly 0 when h_a = 0");
    assert!(s[1] > 0.0);
    // r should equal sqrt(s[1])
    assert_abs_diff_eq!(r, s[1].sqrt(), epsilon = 1e-14);
}

// ── knot_cloud_axis_scales tests ─────────────────────────────────────

#[test]
fn test_knot_cloud_axis_scales_basic() {
    // 5x3 center matrix with known std devs per axis.
    // Axis 0: values 1,2,3,4,5 → std = sqrt(2.5) ≈ 1.5811
    // Axis 1: values 10,20,30,40,50 → std = sqrt(250) ≈ 15.811
    // Axis 2: values 0,0,0,0,1 → std = sqrt(0.2) ≈ 0.4472
    use ndarray::Array2;
    let centers = Array2::from_shape_vec(
        (5, 3),
        vec![
            1.0, 10.0, 0.0, 2.0, 20.0, 0.0, 3.0, 30.0, 0.0, 4.0, 40.0, 0.0, 5.0, 50.0, 1.0,
        ],
    )
    .unwrap();
    let scales = knot_cloud_axis_scales(centers.view());
    assert_eq!(scales.len(), 3);
    // Axis 0: sample std of [1,2,3,4,5]
    let expected_0 = (2.5_f64).sqrt(); // sqrt(10/4)
    assert_abs_diff_eq!(scales[0], expected_0, epsilon = 1e-10);
    // Axis 1: 10x axis 0
    assert_abs_diff_eq!(scales[1], expected_0 * 10.0, epsilon = 1e-10);
    // Axis 2: sample std of [0,0,0,0,1]
    let var2 = (4.0 * 0.04 + 0.64) / 4.0; // mean=0.2, var = sum((xi-0.2)^2)/4
    let expected_2 = var2.sqrt();
    // Re-derive: mean=0.2, deviations: -0.2,-0.2,-0.2,-0.2,0.8
    // sum of sq = 4*0.04 + 0.64 = 0.8, var = 0.8/4 = 0.2, std = sqrt(0.2)
    assert_abs_diff_eq!(scales[2], expected_2, epsilon = 1e-10);
}

#[test]
fn test_knot_cloud_axis_scales_zero_variance() {
    // One axis is constant: it carries no shape, so it takes the informative
    // axes' geometric mean σ (here axis 0's own σ) and its contrast is zero.
    use ndarray::Array2;
    let centers =
        Array2::from_shape_vec((4, 2), vec![1.0, 5.0, 2.0, 5.0, 3.0, 5.0, 4.0, 5.0]).unwrap();
    let scales = knot_cloud_axis_scales(centers.view());
    assert_eq!(scales.len(), 2);
    // Axis 0: sample std of [1, 2, 3, 4].
    assert_abs_diff_eq!(scales[0], (5.0_f64 / 3.0).sqrt(), epsilon = 1e-12);
    assert_abs_diff_eq!(scales[1], scales[0], epsilon = 1e-12 * scales[0]);
    let eta = initial_aniso_contrasts(centers.view());
    assert_abs_diff_eq!(eta[1], 0.0, epsilon = 1e-12);
    // No clamp: a common rescaling of the cloud rescales every σ and leaves the
    // contrasts where they were, however far from unit scale it goes.
    let tiny = centers.mapv(|v| v * 1.0e-9);
    let tiny_scales = knot_cloud_axis_scales(tiny.view());
    assert_abs_diff_eq!(
        tiny_scales[0],
        scales[0] * 1.0e-9,
        epsilon = 1e-12 * scales[0] * 1.0e-9
    );
    let tiny_eta = initial_aniso_contrasts(tiny.view());
    assert_abs_diff_eq!(tiny_eta[0], eta[0], epsilon = 1e-12);
}

#[test]
fn test_knot_cloud_axis_scales_single_center() {
    // Fewer than 2 centers → returns vec![1.0; d].
    use ndarray::Array2;
    let centers = Array2::from_shape_vec((1, 3), vec![1.0, 2.0, 3.0]).unwrap();
    let scales = knot_cloud_axis_scales(centers.view());
    assert_eq!(scales, vec![1.0, 1.0, 1.0]);
}

// ── initial_aniso_contrasts tests ────────────────────────────────────

#[test]
fn test_initial_aniso_contrasts_sum_to_zero() {
    // Create centers with different axis scales; verify sum of η ≈ 0.
    use ndarray::Array2;
    let centers = Array2::from_shape_vec(
        (5, 3),
        vec![
            1.0, 10.0, 100.0, 2.0, 20.0, 200.0, 3.0, 30.0, 300.0, 4.0, 40.0, 400.0, 5.0, 50.0,
            500.0,
        ],
    )
    .unwrap();
    let eta = initial_aniso_contrasts(centers.view());
    assert_eq!(eta.len(), 3);
    let sum: f64 = eta.iter().sum();
    assert_abs_diff_eq!(sum, 0.0, epsilon = 1e-12);
}

#[test]
fn test_initial_aniso_contrasts_1d_returns_empty() {
    // 1-D centers → empty vec (anisotropy meaningless).
    use ndarray::Array2;
    let centers = Array2::from_shape_vec((4, 1), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let eta = initial_aniso_contrasts(centers.view());
    assert!(eta.is_empty());
}

#[test]
fn test_initial_aniso_contrasts_equal_scales() {
    // All axes have same std dev → all η should be ~0.
    use ndarray::Array2;
    let centers = Array2::from_shape_vec(
        (4, 3),
        vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0],
    )
    .unwrap();
    let eta = initial_aniso_contrasts(centers.view());
    assert_eq!(eta.len(), 3);
    for &e in &eta {
        assert_abs_diff_eq!(e, 0.0, epsilon = 1e-12);
    }
}

#[test]
fn test_initial_aniso_contrasts_unequal_scales() {
    // Axis 0 has 10x the std dev of axis 1.
    // η_a = −ln(σ_a) + mean(−ln(σ_b))
    // Axis with larger σ → more negative −ln(σ) → η_a < 0
    // Axis with smaller σ → more positive −ln(σ) → η_a > 0
    use ndarray::Array2;
    let centers =
        Array2::from_shape_vec((4, 2), vec![10.0, 1.0, 20.0, 2.0, 30.0, 3.0, 40.0, 4.0]).unwrap();
    let eta = initial_aniso_contrasts(centers.view());
    assert_eq!(eta.len(), 2);
    // Axis 0 has 10x spread → negative η (larger scale → smaller κ)
    assert!(
        eta[0] < 0.0,
        "axis with larger spread should have negative η, got {}",
        eta[0]
    );
    // Axis 1 has smaller spread → positive η
    assert!(
        eta[1] > 0.0,
        "axis with smaller spread should have positive η, got {}",
        eta[1]
    );
    // Sum should be zero
    assert_abs_diff_eq!(eta[0] + eta[1], 0.0, epsilon = 1e-12);
    // |η| should be ln(10)/2 for d=2 zero-sum contrasts
    assert_abs_diff_eq!(eta[0].abs(), 10.0_f64.ln() / 2.0, epsilon = 1e-12);
}

// ── auto_seed_aniso_contrasts tests (Duchon scale_dims seeding) ──────

#[test]
fn test_auto_seed_replaces_zeros() {
    // Input: Some(&[0.0, 0.0, 0.0]) → the Duchon scale_dims seeding sentinel:
    // replaced with knot-derived geometry contrasts.
    use ndarray::Array2;
    let centers = Array2::from_shape_vec(
        (5, 3),
        vec![
            1.0, 10.0, 100.0, 2.0, 20.0, 200.0, 3.0, 30.0, 300.0, 4.0, 40.0, 400.0, 5.0, 50.0,
            500.0,
        ],
    )
    .unwrap();
    let zeros = vec![0.0, 0.0, 0.0];
    let result = auto_seed_aniso_contrasts(centers.view(), Some(&zeros));
    let eta = result.expect("should return Some");
    assert_eq!(eta.len(), 3);
    // Should NOT be all zeros any more — should match initial_aniso_contrasts
    let expected = initial_aniso_contrasts(centers.view());
    for (a, b) in eta.iter().zip(expected.iter()) {
        assert_abs_diff_eq!(a, b, epsilon = 1e-14);
    }
}

#[test]
fn test_auto_seed_preserves_nonzero() {
    // Input: Some(&[0.1, -0.05, -0.05]) → should be returned unchanged.
    use ndarray::Array2;
    let centers = Array2::from_shape_vec(
        (4, 3),
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    )
    .unwrap();
    let input = vec![0.1, -0.05, -0.05];
    let result = auto_seed_aniso_contrasts(centers.view(), Some(&input));
    let eta = result.expect("should return Some");
    assert_eq!(eta, input);
}

// ── centered_aniso_contrasts tests (pure Matérn forward transform) ───

#[test]
fn test_centered_aniso_honors_explicit_all_zero_as_isotropic() {
    // The pure forward transform must NOT reinterpret an explicit all-zero
    // vector as a geometry-seeding sentinel: [0,0,0] → [0,0,0] (isotropic),
    // independent of any center geometry. This is the unit-level guard for
    // the discontinuity-at-η=0 bug (#1042); the geometry-driven override is
    // exclusively the Duchon-only `auto_seed_aniso_contrasts` behavior.
    let zeros = vec![0.0, 0.0, 0.0];
    let eta = centered_aniso_contrasts(Some(&zeros)).expect("should return Some");
    assert_eq!(eta, vec![0.0, 0.0, 0.0]);
}

#[test]
fn test_centered_aniso_subtracts_mean() {
    // A non-zero vector is centered (Σ η = 0), zeroing tiny residuals.
    let input = vec![0.5, 0.5];
    let eta = centered_aniso_contrasts(Some(&input)).expect("should return Some");
    // mean is 0.5, so both center to 0 → isotropic, matching the all-zero case.
    assert_eq!(eta, vec![0.0, 0.0]);

    let input = vec![0.3, -0.1, -0.2];
    let eta = centered_aniso_contrasts(Some(&input)).expect("should return Some");
    assert_abs_diff_eq!(eta.iter().sum::<f64>(), 0.0, epsilon = 1e-15);
    // Already zero-sum, so returned essentially unchanged.
    for (a, b) in eta.iter().zip(input.iter()) {
        assert_abs_diff_eq!(a, b, epsilon = 1e-15);
    }
}

#[test]
fn test_centered_aniso_preserves_none() {
    assert!(centered_aniso_contrasts(None).is_none());
}

#[test]
fn test_centered_aniso_one_d_is_passthrough() {
    // A 1-D contrast is a no-op (anisotropy is meaningless for d=1).
    let input = vec![0.7];
    let eta = centered_aniso_contrasts(Some(&input)).expect("should return Some");
    assert_eq!(eta, vec![0.7]);
}

#[test]
fn test_auto_seed_preserves_none() {
    // Input: None → should remain None.
    use ndarray::Array2;
    let centers =
        Array2::from_shape_vec((4, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
    let result = auto_seed_aniso_contrasts(centers.view(), None);
    assert!(result.is_none());
}

#[test]
fn overlap_vs_no_overlap_diag_differs_by_2q_sum() {
    // Pin the streaming-overlap helper itself: for L = R = e_0 - e_last,
    // each l_a² ∈ {0, 1}, so overlap = Σ_a l_a² s_a = s_0 + s_last.
    let s = [1.3_f64, 0.7, 2.1];
    let q = -0.5;
    let l: &[(usize, f64)] = &[(0, 1.0), (2, -1.0)];

    let overlap = ImplicitDesignPsiDerivative::transformed_combo_overlap_streaming(l, l, &s);
    let expected_overlap = s[0] + s[2];
    assert!(
        (overlap - expected_overlap).abs() < 1e-14,
        "overlap helper mismatch: got={overlap} expected={expected_overlap}"
    );

    let overlap_contribution = 2.0 * q * overlap;
    let expected = 2.0 * q * (s[0] + s[2]);
    assert!(
        (overlap_contribution - expected).abs() < 1e-14,
        "overlap contribution mismatch: got={overlap_contribution} expected={expected}"
    );
}

/// Product rule for `∫_{ℝ³} f(x) dx` in spherical coordinates: Gauss–Legendre
/// in `u ∈ (0, 1)` under the radial map `r = ℓ·u/(1 − u)`, which carries the
/// whole half-line so no tail is truncated; Gauss–Legendre in `cos θ`; and the
/// trapezoid rule in the periodic azimuth `φ`. Returns the nodes (one per row)
/// and their volume weights `r² dr d(cos θ) dφ`.
fn spherical_quadrature_rule_3d(
    n_radial: usize,
    n_polar: usize,
    n_azimuth: usize,
    radial_scale: f64,
) -> (Array2<f64>, Array1<f64>) {
    let (u_nodes, u_weights) = gam_math::special::gauss_legendre(n_radial);
    let (cos_nodes, cos_weights) = gam_math::special::gauss_legendre(n_polar);
    let azimuth_weight = 2.0 * std::f64::consts::PI / n_azimuth as f64;
    let n = n_radial * n_polar * n_azimuth;
    let mut points = Array2::<f64>::zeros((n, 3));
    let mut weights = Array1::<f64>::zeros(n);
    let mut row = 0;
    for (&u_raw, &u_weight) in u_nodes.iter().zip(u_weights.iter()) {
        // Gauss–Legendre is on [−1, 1]; u = (u_raw + 1)/2 carries du = ½ du_raw.
        let u = 0.5 * (u_raw + 1.0);
        let r = radial_scale * u / (1.0 - u);
        let dr = radial_scale * 0.5 * u_weight / (1.0 - u).powi(2);
        for (&cos_theta, &cos_weight) in cos_nodes.iter().zip(cos_weights.iter()) {
            let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
            for step in 0..n_azimuth {
                let phi = azimuth_weight * step as f64;
                points[[row, 0]] = r * sin_theta * phi.cos();
                points[[row, 1]] = r * sin_theta * phi.sin();
                points[[row, 2]] = r * cos_theta;
                weights[row] = r * r * dr * cos_weight * azimuth_weight;
                row += 1;
            }
        }
    }
    (points, weights)
}

/// The tension Gram `D_1ᵀ W D_1` of the hybrid Duchon kernel collocated on the
/// spherical rule `(n_radial, n_polar, n_azimuth)`: a quadrature of the same
/// `∫_{ℝ³} ∇f·∇f` the closed form evaluates exactly.
fn quadrature_tension_gram(
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    power: f64,
    nullspace_order: DuchonNullspaceOrder,
    (n_radial, n_polar, n_azimuth): (usize, usize, usize),
) -> Array2<f64> {
    let (points, weights) =
        spherical_quadrature_rule_3d(n_radial, n_polar, n_azimuth, length_scale);
    let mut workspace = BasisWorkspace::default();
    let ops = build_duchon_collocation_operator_matriceswithworkspace(
        centers,
        points.view(),
        Some(weights.view()),
        Some(length_scale),
        power,
        nullspace_order,
        None,
        None,
        1,
        None,
        &mut workspace,
    )
    .expect("quadrature collocation operator matrices");
    symmetrize(&fast_ata(&ops.d1))
}

/// The tension penalty as the smooth ships it, before normalization.
fn shipped_tension_penalty(
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    power: f64,
    nullspace_order: DuchonNullspaceOrder,
) -> Array2<f64> {
    let candidates = duchon_operator_penalty_candidates(
        centers,
        centers,
        &DuchonOperatorPenaltySpec {
            mass: OperatorPenaltySpec::Disabled,
            tension: OperatorPenaltySpec::Active {
                initial_log_lambda: 0.0,
                prior: None,
            },
            stiffness: OperatorPenaltySpec::Disabled,
        },
        Some(length_scale),
        power,
        nullspace_order,
        false,
        None,
        None,
        &mut BasisWorkspace::default(),
    )
    .expect("tension penalty");
    assert_eq!(candidates.len(), 1);
    candidates[0].normalization_scale * candidates[0].matrix.dense()
}

fn frobenius_distance(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn test_analytic_vs_collocation_high_k_agreement() {
    // K=200 deterministic knots in d=3. For (d, m, s, q) = (3, 1, 2, 1) the
    // shipped tension penalty is the exact ∫_{ℝ^d} ∇f·∇f of `DuchonPairKernel`.
    let k = 200;
    let d = 3;
    let length_scale = 1.0; // kappa = 1
    let power = 2.0; // s_order = 2
    let nullspace = DuchonNullspaceOrder::Zero; // p_order = 1 (m=1)

    // Deterministic LCG for reproducibility (no rng dep needed).
    let mut state: u64 = 0xC0FFEE_BEEFu64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 32) as f64) / (u32::MAX as f64) - 0.5
    };
    let mut centers = Array2::<f64>::zeros((k, d));
    for i in 0..k {
        for c in 0..d {
            centers[[i, c]] = next();
        }
    }

    let analytic = shipped_tension_penalty(centers.view(), length_scale, power, nullspace);
    assert_eq!(analytic.dim(), (k, k), "closed-form penalty shape");
    let asym = analytic
        .iter()
        .zip(analytic.t().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        asym < 1e-9,
        "closed-form penalty not symmetric: max|a-aᵀ|={asym}"
    );
    assert!(
        analytic.iter().all(|v| v.is_finite()),
        "non-finite closed-form penalty"
    );

    // gam#3890: the collocation Gram on a rule that covers ℝ³ is a quadrature
    // of the same integral, so it converges to the closed form itself —
    // unnormalized, which also pins the chart amplitude both carry. (Collocating
    // at the K centers inside the unit cube converges to nothing, and a
    // unit-Frobenius comparison of two PSD matrices is bounded by √2 whatever
    // they are.) Two nested rules give the rule's own error estimate: when the
    // refinement at least halves the error, ‖Q_c − S‖ ≥ 2‖Q_f − S‖, the
    // triangle inequality gives ‖Q_f − S‖ ≤ ‖Q_f − Q_c‖.
    let coarse =
        quadrature_tension_gram(centers.view(), length_scale, power, nullspace, (16, 12, 24));
    let fine =
        quadrature_tension_gram(centers.view(), length_scale, power, nullspace, (24, 16, 32));
    let fine_norm = fine.iter().map(|v| v * v).sum::<f64>().sqrt();
    let estimate = frobenius_distance(&fine, &coarse);
    // An estimate as large as the Gram itself would admit S = 0; the rule has
    // to resolve the matrix for the comparison to decide anything.
    assert!(
        estimate < fine_norm,
        "quadrature does not resolve the tension Gram: ‖Q_f − Q_c‖={estimate:.3e}, ‖Q_f‖={fine_norm:.3e}"
    );
    let error = frobenius_distance(&fine, &analytic);
    assert!(
        error <= estimate,
        "closed-form tension penalty is not the limit of its quadrature at K={k}: \
         ‖Q_f − S‖={error:.3e} > ‖Q_f − Q_c‖={estimate:.3e} (‖Q_f‖={fine_norm:.3e})"
    );
}

/// #2315 Gap 3: DIRECT finite-difference gate on the even-ambient-dimension
/// Duchon collision derivative `phi^(2j)(0)`
/// (`duchon_phi_even_derivative_collision`).
///
/// The even-d regime is the interesting one: the polyharmonic block that lands
/// on radial order `r^{2j}` sits at `m = d/2 + j >= d/2`, so it is a `ln(r)`
/// block whose pure Taylor part is zero and whose log part must cancel exactly
/// against the Matérn-block log parts before the surviving pure coefficient
/// yields `phi^{(2j)}(0) = (2j)! * a_{2j}`. A wrong `r^{2j}` exponent, a dropped
/// `(2j)!` factor, or a broken log cancellation is exactly the silent-derivative
/// class #2315 targets, and each fails here.
///
/// The analytic collision derivative is gated against a central finite
/// difference of the *underlying* radial kernel value
/// `duchon_matern_kernel_general_from_distance`. The stencil is sampled strictly
/// OUTSIDE the near-collision Taylor radius (`r > DUCHON_COLLISION_TAYLOR_REL *
/// ell`), so the finite-difference reference is the independent direct
/// partial-fraction / single-integral kernel — never the
/// collision-derivative-based Taylor carrier that the near-collision branch uses
/// (which would make the gate circular). Every fixture carries a smoothness
/// margin of two extra orders (`2(p+s) > d + 2j + 2`) so the truncation term is
/// a bounded higher derivative, not a log-divergent borderline limit.
#[test]
fn test_even_d_duchon_collision_derivative_matches_finite_difference_2315() {
    use super::duchon_kernel_math::{
        DUCHON_COLLISION_TAYLOR_REL, duchon_matern_kernel_general_from_distance,
        duchon_partial_fraction_coeffs,
    };
    use super::duchon_psi_derivatives::{
        duchon_phi_even_derivative_collision, duchon_polyharmonic_block_taylor_r2j,
    };

    // (even d, p_order, s_order, j, fd step h, tol). Each fixture satisfies the
    // finite-collision smoothness bound with two orders of margin
    // (2(p+s) > d + 2j + 2) and places the r^{2j} polyharmonic block on the
    // even-d ln(r) branch at m = d/2 + j <= p, so the log-cancellation path is
    // genuinely live. j=1 uses the 3-point second-derivative stencil (tol 1e-5,
    // matching the Matern/Riesz radial ladders); j=2 uses Richardson
    // extrapolation between two 5-point fourth-derivative stencils.  The latter
    // deliberately uses a moderate base step: dividing an O(h^4) cancellation
    // residual by h^4 at h=3e-3 amplifies ordinary kernel-value roundoff by
    // roughly 1e10 and is not an independent numerical oracle.
    let cases: &[(usize, usize, usize, usize, f64, f64)] = &[
        (2, 2, 2, 1, 5e-3, 1e-5),
        (4, 3, 2, 1, 5e-3, 1e-5),
        (2, 3, 2, 2, 4e-2, 1e-3),
        (4, 4, 2, 2, 4e-2, 1e-3),
    ];

    let length_scale = 1.0_f64;
    let kappa = 1.0_f64 / length_scale;

    for &(d, p, s, j, h, tol) in cases {
        assert!(
            d.is_multiple_of(2),
            "d={d}: this gate targets even ambient dimension"
        );
        assert!(
            2 * (p + s) > d + 2 * j + 2,
            "d={d} p={p} s={s} j={j}: fixture must carry the two-order collision-smoothness margin"
        );

        // Prove the even-d ln(r) branch is genuinely exercised: the polyharmonic
        // block carrying radial order r^{2j} sits at m = d/2 + j and, for even d,
        // must be a log block (pure part zero, log part nonzero) whose
        // contribution has to cancel inside the collision sum.
        let m_log = d / 2 + j;
        assert!(
            m_log <= p,
            "d={d} j={j}: log-carrying block m={m_log} must be within p={p}"
        );
        let (poly_pure, poly_log) = duchon_polyharmonic_block_taylor_r2j(m_log, d, j);
        assert_eq!(
            poly_pure, 0.0,
            "d={d} j={j}: even-d block m={m_log} must be pure-free (ln(r) branch)"
        );
        assert!(
            poly_log != 0.0,
            "d={d} j={j}: even-d block m={m_log} must carry a nonzero log term that the sum cancels"
        );

        let coeffs = duchon_partial_fraction_coeffs(p, s, kappa);
        assert!(
            coeffs.a[m_log] != 0.0,
            "d={d} j={j}: log block m={m_log} must have a nonzero partial-fraction coefficient"
        );

        // Analytic even-order collision derivative phi^{(2j)}(0). `.expect`
        // panics if the internal log cancellation fails, so this also gates the
        // even-d cancellation itself.
        let analytic = duchon_phi_even_derivative_collision(length_scale, p, s, d, &coeffs, j)
            .expect("even-d collision derivative must take the finite analytic path");
        assert!(
            analytic.is_finite(),
            "d={d} j={j}: analytic collision derivative not finite"
        );

        // Central finite difference of the underlying kernel value, sampled
        // strictly outside the near-collision Taylor radius so the reference is
        // the independent direct kernel evaluation (not the collision-derivative
        // Taylor carrier).
        let taylor_radius = DUCHON_COLLISION_TAYLOR_REL * length_scale;
        let smallest_step = if j == 2 { 0.5 * h } else { h };
        assert!(
            smallest_step > taylor_radius,
            "d={d}: smallest FD step {smallest_step} must exceed the near-collision radius {taylor_radius:.3e} to stay on the independent kernel path"
        );
        let phi = |rr: f64| {
            duchon_matern_kernel_general_from_distance(
                rr,
                Some(length_scale),
                p,
                s,
                d,
                Some(&coeffs),
            )
            .expect("underlying Duchon kernel value must be finite across the FD stencil")
        };
        let phi0 = phi(0.0);
        // phi is an even radial function, so phi(-k h) = phi(k h). Central
        // even-order collision stencils (truncation O(h^2)):
        //   phi''(0)   = (2 phi(h) - 2 phi(0)) / h^2
        //   phi''''(0) = (2 phi(2h) - 8 phi(h) + 6 phi(0)) / h^4
        let fd = match j {
            1 => (2.0 * phi(h) - 2.0 * phi0) / (h * h),
            2 => {
                let fourth_difference = |step: f64| {
                    (2.0 * phi(2.0 * step) - 8.0 * phi(step) + 6.0 * phi0) / step.powi(4)
                };
                let coarse = fourth_difference(h);
                let fine = fourth_difference(0.5 * h);
                (4.0 * fine - coarse) / 3.0
            }
            other => unreachable!("only j in {{1, 2}} are gated here, got {other}"),
        };

        let scale = analytic.abs().max(phi0.abs()).max(1.0);
        assert!(
            (analytic - fd).abs() <= tol * scale,
            "even-d collision derivative FD mismatch: d={d} p={p} s={s} j={j} \
             analytic={analytic:.12e} fd={fd:.12e} diff={:.3e} tol={:.3e}",
            (analytic - fd).abs(),
            tol * scale
        );
    }
}

#[test]
fn test_periodic_bspline_wraps_design_at_cylinder_seam() {
    let x = array![0.0, 0.25, 0.5, 0.75, 1.0, 1.25];
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::PeriodicUniform {
            data_range: (0.0, 1.0),
            num_basis: 7,
            adaptive: false,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::None,
        boundary_conditions: Default::default(),
        boundary: OneDimensionalBoundary::Open,
    };
    let built = build_bspline_basis_1d(x.view(), &spec).expect("periodic basis");
    let design = built.design.to_dense();
    assert_eq!(design.nrows(), x.len());
    assert_eq!(design.ncols(), 7);
    for col in 0..design.ncols() {
        assert_abs_diff_eq!(design[[0, col]], design[[4, col]], epsilon = 1e-12);
        assert_abs_diff_eq!(design[[1, col]], design[[5, col]], epsilon = 1e-12);
    }
    assert_eq!(built.active_penalties.len(), 1);
    assert_eq!(built.active_penalties[0].matrix.nrows(), design.ncols());
    assert_eq!(built.active_penalties[0].matrix.ncols(), design.ncols());
}

#[test]
fn test_periodic_bspline_with_sum_to_zero_keeps_wrapped_rows_equal() {
    let x = array![0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::PeriodicUniform {
            data_range: (0.0, 1.0),
            num_basis: 6,
            adaptive: false,
        },
        double_penalty: true,
        identifiability: BSplineIdentifiability::WeightedSumToZero { weights: None },
        boundary_conditions: Default::default(),
        boundary: OneDimensionalBoundary::Open,
    };
    let built = build_bspline_basis_1d(x.view(), &spec).expect("periodic centered basis");
    let design = built.design.to_dense();
    for col in 0..design.ncols() {
        assert_abs_diff_eq!(design[[0, col]], design[[5, col]], epsilon = 1e-12);
    }
    let col_sums = design.sum_axis(Axis(0));
    for sum in col_sums.iter() {
        assert_abs_diff_eq!(*sum, 0.0, epsilon = 1e-10);
    }
    // A centered cyclic basis with `double_penalty=true` ships the harmonic
    // roughness and its null-function ridge. The sum-to-zero centering removes
    // the constant, but the fundamental harmonic survives in the constrained
    // chart, so the ridge keeps rank 2 and an identified smoothing parameter;
    // only a ridge with no surviving null direction is dropped (see #874 / the
    // comment in `build_bspline_basis_1d`'s cyclic arm).
    assert_eq!(built.active_penalties.len(), 2);
}

#[test]
fn wahba_sphere_kernel_simd_matches_scalar_within_documented_tolerance() {
    // SIMD-kind helper should match the scalar-kind helper across lanes.
    // Sweep the separation across the full closed domain (including both
    // degenerate endpoints) for every supported penalty order, and require
    // agreement to 1e-11 abs and rel — loose enough that ULP wiggle between a
    // lane and a scalar does not trip it, tight enough that a genuine routing
    // divergence does.
    //
    // The sweep is expressed in `cos γ` because that is the readable
    // coordinate; both kernels take the half-angle pair
    // `(u, v) = (sin²(γ/2), cos²(γ/2))` (#2489), so the abscissa is converted
    // once, identically for both paths.
    //
    // `cos γ = 1` at `m = 1` is the one point where the scalar path REFUSES:
    // the untruncated Sobolev `m = 1` kernel is `(−ln u − 1)/4π`, genuinely
    // `+∞` at coincidence, which is why `spherical_wahba_kernel_matrix` rejects
    // that combination outright (#2475). The requirement there is that the two
    // paths agree in refusing — a SIMD lane quietly producing a finite number
    // where the scalar path errors would be exactly the kind of divergence this
    // test exists to catch.
    let xs: [f64; 16] = [
        -1.0,
        -0.999_999_999,
        -0.9,
        -0.5,
        -0.123_456,
        -1.0e-6,
        0.0,
        1.0e-6,
        0.123_456,
        0.5,
        0.7,
        0.9,
        0.999_9,
        0.999_999_9,
        1.0 - 1.0e-12,
        1.0,
    ];
    use super::sphere_half_angle::HalfAngleSeparation;
    let sep_from_cos = |cos_gamma: f64| -> HalfAngleSeparation {
        let cos_g = cos_gamma.clamp(-1.0, 1.0);
        HalfAngleSeparation {
            u: (1.0 - cos_g) * 0.5,
            v: (1.0 + cos_g) * 0.5,
        }
    };
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut refusals = 0usize;
    for &m in &[1_usize, 2, 3, 4] {
        for chunk in xs.chunks(4) {
            let seps: Vec<HalfAngleSeparation> = chunk.iter().map(|&x| sep_from_cos(x)).collect();
            let u_lane = wide::f64x4::from([seps[0].u, seps[1].u, seps[2].u, seps[3].u]);
            let v_lane = wide::f64x4::from([seps[0].v, seps[1].v, seps[2].v, seps[3].v]);
            let simd = wahba_sphere_kernel_simd_kind(u_lane, v_lane, m, SphereWahbaKernel::Sobolev);
            let simd_arr: [f64; 4] = simd.into();
            for (i, &x) in chunk.iter().enumerate() {
                let scalar = match wahba_sphere_kernel_kind(seps[i], m, SphereWahbaKernel::Sobolev)
                {
                    Ok(value) => value,
                    Err(_) => {
                        refusals += 1;
                        assert!(
                            !simd_arr[i].is_finite(),
                            "scalar kernel refused at cos_gamma={x:.6e} penalty_order={m} \
                             but the SIMD lane returned the finite {s:.17e}; the two paths \
                             must agree on which separations have no kernel value",
                            s = simd_arr[i],
                        );
                        continue;
                    }
                };
                let abs = (simd_arr[i] - scalar).abs();
                let rel = abs / scalar.abs().max(1.0e-300);
                if abs.is_finite() {
                    max_abs = max_abs.max(abs);
                }
                if rel.is_finite() {
                    max_rel = max_rel.max(rel);
                }
                assert!(
                    abs < 1.0e-11,
                    "SIMD vs scalar abs diff {abs:.3e} > 1e-11 at \
                         cos_gamma={x:.6e} penalty_order={m}; \
                         simd={s:.17e} scalar={c:.17e}",
                    s = simd_arr[i],
                    c = scalar,
                );
                assert!(
                    rel < 1.0e-11,
                    "SIMD vs scalar rel diff {rel:.3e} > 1e-11 at \
                         cos_gamma={x:.6e} penalty_order={m}; \
                         simd={s:.17e} scalar={c:.17e}",
                    s = simd_arr[i],
                    c = scalar,
                );
            }
        }
    }
    // The log-singular m=1 coincident point is the only refusal in the sweep.
    assert_eq!(
        refusals, 1,
        "expected exactly one refusal (Sobolev m=1 at cos γ = 1, where the \
         kernel is log-singular); got {refusals}"
    );
    // Surface the measured maxima in cargo-test output for visibility
    // when the test is run with --nocapture.
    eprintln!(
        "wahba simd-vs-scalar: max abs diff = {max_abs:.3e}, \
             max rel diff = {max_rel:.3e}",
    );
}

#[test]
fn auto_streaming_skips_small_bspline_basis() {
    // Representative small B-spline workload: n = 100 rows, k = 10 basis
    // columns. Its 8000-byte dense buffer fits the governed materialization
    // ceiling of any process able to run this test, so streaming must not
    // engage and the helper must return None.
    let chunk = auto_streaming_chunk_size_for_dense(100, 10);
    assert!(
        chunk.is_none(),
        "auto-streaming engaged for tiny n=100 k=10 basis: {chunk:?}"
    );
}

#[test]
fn auto_streaming_engages_for_large_synthetic_basis() {
    // The switch is the governed single-materialization ceiling, not a fixed
    // byte count (SPEC rules 6 and 10): the largest 200-column design whose
    // dense buffer fits materializes, one more row streams, and the streamed
    // chunk is the library's one row-chunk rule.
    let cols = 200usize;
    let ceiling =
        gam_runtime::resource::ResourcePolicy::default_library().max_single_materialization_bytes;
    let fitting_rows = ceiling / (cols * std::mem::size_of::<f64>());
    assert!(
        fitting_rows > 0,
        "one 200-column row does not fit the governed ceiling {ceiling}"
    );
    assert_eq!(
        auto_streaming_chunk_size_for_dense(fitting_rows, cols),
        None,
        "a {fitting_rows}x{cols} design fits the ceiling {ceiling} and must materialize"
    );
    let streamed = auto_streaming_chunk_size_for_dense(fitting_rows + 1, cols)
        .expect("one row past the governed ceiling must stream");
    assert_eq!(
        streamed,
        gam_runtime::resource::byte_balanced_row_chunk(cols, fitting_rows + 1),
        "a streamed design must use the library row-chunk rule"
    );
}


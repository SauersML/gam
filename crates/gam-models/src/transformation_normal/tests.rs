#![cfg(test)]
use super::*;
use crate::custom_family::custom_family_outer_derivatives;
use gam_test_support::{assert_matrix_derivativefd, assert_matrix_derivativefd_rel};
use ndarray::array;

fn test_design_hyper_layout(
    derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
) -> CustomFamilyHyperLayout {
    let axis_count = derivative_blocks.iter().map(Vec::len).sum::<usize>();
    CustomFamilyHyperLayout::new(
        derivative_blocks.to_vec(),
        Vec::new(),
        Array1::zeros(axis_count),
    )
    .expect("test CTN hyper layout")
}

#[test]
pub(crate) fn exact_ctn_mode_branch_anchors_on_the_accepted_iterate_2765() {
    let warm = |value: f64| {
        CustomFamilyWarmStart::from_cached_beta(&[1], &array![value])
            .expect("one-coefficient CTN mode seed")
    };
    let anchor_beta = |candidates: &[Option<CustomFamilyWarmStart>]| {
        candidates
            .first()
            .and_then(Option::as_ref)
            .expect("a compatible anchor mode")
            .block_beta_view(0)
            .expect("one CTN coefficient")[0]
    };
    let rho = Array1::zeros(0);
    let theta = array![0.5];
    let value_only = gam_problem::EvalMode::ValueOnly;
    let with_gradient = gam_problem::EvalMode::ValueAndGradient;
    let signals = crate::exact_mode_branch::OuterWalkSignals::default();
    let accept_step = || {
        signals
            .accepted_steps
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    };

    // No mode exists yet: the only candidate is a cold solve.
    let mut state = ExactCoefficientModeBranch::new(signals.clone());
    let (first_iterate, candidates) = state.candidates(value_only, &theta, &rho);
    assert!(!first_iterate);
    assert_eq!(candidates.len(), 1);
    assert!(candidates[0].is_none());

    // Before any iterate is accepted, value-only seed probes carry their
    // converged mode forward; a probe that did not converge leaves no trace.
    state.record_value(value_only, &theta, warm(1.0), true);
    state.record_value(value_only, &theta, warm(9.0), false);
    let (_, candidates) = state.candidates(value_only, &theta, &rho);
    assert_eq!(
        candidates.len(),
        1,
        "the branch hands over one start, the incumbent's; the fit's fixed start is completed at \
         the evaluator (gam#3173)"
    );
    assert_eq!(anchor_beta(&candidates), 1.0);
    state.record_value(value_only, &theta, warm(2.0), true);

    // The first derivative-bearing evaluation is an accepted iterate: it is
    // solved from the carried mode and announces itself once.
    let (first_iterate, candidates) = state.candidates(with_gradient, &theta, &rho);
    assert!(first_iterate);
    assert_eq!(anchor_beta(&candidates), 2.0);
    state.record_value(with_gradient, &theta, warm(3.0), true);
    let (first_iterate, _) = state.candidates(with_gradient, &theta, &rho);
    assert!(!first_iterate, "the announcement is made exactly once");

    // Line-search probes start from the accepted iterate's mode and cannot
    // replace it, whether they converge or not, so the value at a trial θ is
    // a function of θ and the iterate — not of the probe order.
    state.record_value(value_only, &theta, warm(4.0), true);
    state.record_value(value_only, &theta, warm(5.0), false);
    let (_, candidates) = state.candidates(value_only, &theta, &rho);
    assert_eq!(
        anchor_beta(&candidates),
        3.0,
        "a value-only probe must not replace the accepted iterate's mode"
    );
    assert!(
        !state.install_seed(warm(6.0)),
        "an outer-cache seed must not displace the mode this walk certified"
    );

    // The next accepted iterate moves the anchor with the walk once the
    // optimizer reports its step accepted; a derivative-bearing evaluation that
    // did not converge never does.
    state.record_value(with_gradient, &theta, warm(7.0), false);
    let (_, candidates) = state.candidates(value_only, &theta, &rho);
    assert_eq!(anchor_beta(&candidates), 3.0);
    state.record_value(with_gradient, &theta, warm(8.0), true);
    accept_step();
    let (_, candidates) = state.candidates(value_only, &theta, &rho);
    assert_eq!(anchor_beta(&candidates), 8.0);

    // An evaluation at an iterate the walk already accepted starts from that
    // iterate's own certified mode, not from whichever later walk moved the
    // anchor: a multi-start's terminal certification re-evaluates its winner.
    let later_theta = array![-1.5];
    state.record_value(with_gradient, &later_theta, warm(10.0), true);
    accept_step();
    let (_, candidates) = state.candidates(with_gradient, &theta, &rho);
    assert_eq!(
        anchor_beta(&candidates),
        8.0,
        "the accepted iterate at θ keeps its own certified mode"
    );
    let (_, candidates) = state.candidates(value_only, &array![2.0], &rho);
    assert_eq!(anchor_beta(&candidates), 10.0, "a θ no iterate owns starts from the anchor");

    // A branch that has never seen a mode solves cold at its first iterate.
    let mut cold =
        ExactCoefficientModeBranch::new(crate::exact_mode_branch::OuterWalkSignals::default());
    let (first_iterate, candidates) = cold.candidates(with_gradient, &theta, &rho);
    assert!(first_iterate);
    assert_eq!(candidates.len(), 1);
    assert!(candidates[0].is_none());
}

/// #2973: the Strong-Wolfe line search evaluates the gradient at every trial that
/// clears Armijo (#2613), so a derivative-bearing evaluation is not an accepted
/// iterate. A trial the optimizer has not accepted must leave the anchor where the
/// walk's accepted iterate put it; otherwise it chooses the basin of every later
/// probe, and one outer point publishes two certified modes by probe order.
#[test]
pub(crate) fn a_gradient_bearing_trial_the_optimizer_did_not_accept_leaves_the_anchor_2973() {
    let warm = |value: f64| {
        CustomFamilyWarmStart::from_cached_beta(&[1], &array![value])
            .expect("one-coefficient mode seed")
    };
    let anchor_beta = |candidates: &[Option<CustomFamilyWarmStart>]| {
        candidates
            .first()
            .and_then(Option::as_ref)
            .expect("a compatible anchor mode")
            .block_beta_view(0)
            .expect("one coefficient")[0]
    };
    let rho = Array1::zeros(0);
    let with_gradient = gam_problem::EvalMode::ValueAndGradient;
    let value_only = gam_problem::EvalMode::ValueOnly;
    let signals = crate::exact_mode_branch::OuterWalkSignals::default();
    let accept_step = || {
        signals
            .accepted_steps
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    };
    let reset_walk = || {
        signals
            .walk_resets
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    };
    let mut state = ExactCoefficientModeBranch::new(signals.clone());

    // The walk's starting iterate anchors at once.
    state.record_value(with_gradient, &array![0.0], warm(1.0), true);
    let (_, candidates) = state.candidates(value_only, &array![0.1], &rho);
    assert_eq!(anchor_beta(&candidates), 1.0);

    // Two gradient-bearing trials land in another basin and the optimizer accepts
    // neither: every later probe still starts from the accepted iterate's mode.
    state.record_value(with_gradient, &array![0.2], warm(-1.0), true);
    let (_, candidates) = state.candidates(value_only, &array![0.3], &rho);
    assert_eq!(
        anchor_beta(&candidates),
        1.0,
        "an unaccepted gradient-bearing trial must not choose the next probe's basin"
    );
    state.record_value(with_gradient, &array![0.4], warm(-2.0), true);
    let (_, candidates) = state.candidates(with_gradient, &array![0.5], &rho);
    assert_eq!(anchor_beta(&candidates), 1.0);

    // A trial that did not converge leaves the pending trial in place, and the
    // accepted step promotes the latest converged trial, which is the accepted
    // iterate's own evaluation.
    state.record_value(with_gradient, &array![0.6], warm(-9.0), false);
    accept_step();
    let (_, candidates) = state.candidates(value_only, &array![0.7], &rho);
    assert_eq!(anchor_beta(&candidates), -2.0);
    let (_, candidates) = state.candidates(with_gradient, &array![0.4], &rho);
    assert_eq!(
        anchor_beta(&candidates),
        -2.0,
        "the accepted iterate is keyed at its own θ"
    );

    // A walk that ends on an accepted step keeps that iterate's mode across the
    // reset the driver fires before terminal certification, so the winning θ is
    // solved from its own mode, not from the iterate before it.
    state.record_value(with_gradient, &array![0.8], warm(5.0), true);
    accept_step();
    reset_walk();
    let (_, candidates) = state.candidates(with_gradient, &array![0.8], &rho);
    assert_eq!(
        anchor_beta(&candidates),
        5.0,
        "the terminal certification must start from the final accepted iterate's mode"
    );
    state.record_value(with_gradient, &array![0.8], warm(5.0), true);

    // A reset drops a trial its walk never accepted, and the next walk's starting
    // iterate anchors at once.
    state.record_value(with_gradient, &array![0.85], warm(6.0), true);
    reset_walk();
    let (_, candidates) = state.candidates(value_only, &array![0.9], &rho);
    assert_eq!(
        anchor_beta(&candidates),
        5.0,
        "a trial pending across a walk reset must not anchor"
    );
    state.record_value(with_gradient, &array![3.0], warm(7.0), true);
    let (_, candidates) = state.candidates(value_only, &array![3.1], &rho);
    assert_eq!(anchor_beta(&candidates), 7.0, "the new walk's starting iterate anchors at once");
}

#[test]
pub(crate) fn ctn_penalty_scale_seed_uses_likelihood_to_penalty_ratio() {
    let penalties = vec![
        PenaltyMatrix::Dense(array![[2.0, 0.0], [0.0, 2.0]]),
        PenaltyMatrix::Dense(array![[4.0, 0.0], [0.0, 4.0]]),
    ];
    let rho = ctn_penalty_scale_log_lambdas(&penalties, 8.0).unwrap();
    assert!((rho[0] - 4.0_f64.ln()).abs() < 1.0e-12);
    assert!((rho[1] - 2.0_f64.ln()).abs() < 1.0e-12);
}

#[test]
fn ctn_penalty_scale_seed_preserves_effective_strength_across_units() {
    for scale in [1e-30, 1.0, 1e30] {
        let penalties = vec![PenaltyMatrix::Dense(array![[scale, 0.0], [0.0, scale]])];
        let rho = ctn_penalty_scale_log_lambdas(&penalties, 8.0).unwrap();
        assert!((rho[0].exp() * scale / 8.0 - 1.0).abs() < 1e-12);
    }
    let zero = vec![PenaltyMatrix::Dense(Array2::zeros((2, 2)))];
    assert!(ctn_penalty_scale_log_lambdas(&zero, 8.0).is_err());
    let identity = vec![PenaltyMatrix::Dense(Array2::eye(2))];
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(ctn_penalty_scale_log_lambdas(&identity, scale).is_err());
    }
}

#[test]
pub(crate) fn prebuilt_ctn_family_uses_explicit_rho_without_reseeding() {
    let response = array![-1.0, -0.2, 0.6, 1.3];
    let config = toy_scop_ctn_config();
    let basis = build_response_basis(&response, &config).expect("toy response basis builds");
    let family = family_on(
        basis,
        &Array1::ones(response.len()),
        &Array1::zeros(response.len()),
        &Array2::ones((response.len(), 1)),
        vec![],
        &config,
    );

    let derived = family
        .penalty_scale_log_lambdas()
        .expect("data-scaled smoothing seed");
    let rho_dim = derived.len();
    assert!(rho_dim > 0, "fixture must carry a smoothing coordinate");
    let explicit = Array1::from_iter((0..rho_dim).map(|index| -0.75 + 0.125 * index as f64));
    let supplied = family
        .block_spec(&explicit)
        .expect("explicit-rho coefficient block");
    assert!(beta_bits_match(
        &supplied.initial_log_lambdas,
        &explicit,
    ));
    assert!(beta_bits_match(
        supplied.initial_beta.as_ref().expect("initial beta"),
        &family.initial_beta,
    ));

    let wrong_length = match family.block_spec(&Array1::zeros(rho_dim + 1)) {
        Ok(_) => panic!("wrong-length explicit rho must fail"),
        Err(error) => error,
    };
    assert!(wrong_length.contains("smoothing vector has length"));

    let mut non_finite = explicit;
    non_finite[0] = f64::NAN;
    let non_finite = match family.block_spec(&non_finite) {
        Ok(_) => panic!("non-finite explicit rho must fail"),
        Err(error) => error,
    };
    assert!(non_finite.contains("invalid transformation smoothing strength"));
}

#[test]
pub(crate) fn tensor_psi_penalty_derivatives_carry_response_mass_gram_layout() {
    let response = array![-1.0, -0.2, 0.6, 1.3];
    let basis = toy_response_basis(&response);
    let weights = Array1::from_elem(response.len(), 1.0);
    let offset = Array1::zeros(response.len());
    // The covariate-direction penalty is `G_y ⊗ S_{x,j}(κ)`, so every ψ/κ
    // derivative component lifts through the κ-independent response value-basis
    // mass Gram `G_y = Vᵀ W V` (gam#2306). Compute it from the same basis and
    // weights the family sees.
    let expected_g_resp =
        weighted_function_gram(basis.value.view(), weights.view(), basis.p_resp(), "response")
            .expect("response mass gram");
    let cov_design = array![[1.0, 0.2], [1.0, -0.1], [1.0, 0.4], [1.0, -0.3]];
    let config = toy_scop_ctn_config();
    let family = family_on(basis, &weights, &offset, &cov_design, vec![], &config);

    let ds0 = array![[1.0, 0.25], [0.25, 2.0]];
    let ds1 = array![[3.0, -0.5], [-0.5, 4.0]];
    let ds1_second = array![[5.0, 0.75], [0.75, 6.0]];
    let mut cov_deriv = CustomFamilyBlockPsiDerivative::new(
        None,
        Array2::zeros((response.len(), cov_design.ncols())),
        Array2::zeros((0, 0)),
        Some(vec![(0, ds0.clone()), (1, ds1.clone())]),
        None,
        None,
        Some(vec![vec![(1, ds1_second.clone())]]),
    );
    cov_deriv.s_psi_penalty_components = Some(vec![
        (0, PenaltyMatrix::Dense(ds0.clone())),
        (1, PenaltyMatrix::Dense(ds1.clone())),
    ]);
    cov_deriv.s_psi_psi_penalty_components =
        Some(vec![vec![(1, PenaltyMatrix::Dense(ds1_second.clone()))]]);

    let tensor_derivs =
        build_tensor_psi_derivatives(&family, &[cov_deriv]).expect("tensor derivatives");
    let first = tensor_derivs[0]
        .s_psi_penalty_components
        .as_ref()
        .expect("first derivatives");
    let got_indices: Vec<usize> = first.iter().map(|(idx, _)| *idx).collect();
    assert_eq!(got_indices, vec![0, 1]);
    assert_covariate_penalty_component(&first[0].1, &expected_g_resp, &ds0);
    assert_covariate_penalty_component(&first[1].1, &expected_g_resp, &ds1);

    let second = tensor_derivs[0]
        .s_psi_psi_penalty_components
        .as_ref()
        .expect("second derivatives");
    assert_eq!(second.len(), 1);
    let got_second_indices: Vec<usize> = second[0].iter().map(|(idx, _)| *idx).collect();
    assert_eq!(got_second_indices, vec![1]);
    assert_covariate_penalty_component(&second[0][0].1, &expected_g_resp, &ds1_second);
}

/// The CTN tensor penalty list is assembled as `[covariate.., response.., double]`
/// and the layout records that order load-bearingly (the psi-derivative channel
/// addresses the G_x-bearing response/double penalties by `n_cov+i`). This pins
/// the order so an innocent future reorder cannot silently desync the
/// κ-derivatives (gam#2306).
#[test]
pub(crate) fn ctn_tensor_penalty_layout_orders_covariate_response_double() {
    let response = array![-1.0, -0.2, 0.6, 1.3];
    let config = TransformationNormalConfig {
        double_penalty: true,
        response_degree: 1,
        response_num_internal_knots: 2,
        ..TransformationNormalConfig::default()
    };
    let basis = build_response_basis(&response, &config).expect("response basis builds");
    let n_response = basis.penalties.len();
    assert!(n_response >= 1, "toy config must carry a response roughness penalty");
    let p_shape = basis.p_resp() - 1;
    let affine = affine_shape_direction(basis.knots.view(), config.response_degree, p_shape)
        .expect("affine shape direction");
    let weights = Array1::from_elem(response.len(), 1.0);
    let offset = Array1::zeros(response.len());
    let cov_design = array![[1.0, 0.2], [1.0, -0.1], [1.0, 0.4], [1.0, -0.3]];
    let p_cov = cov_design.ncols();
    let s_cov = array![[2.0, -1.0], [-1.0, 2.0]];
    let g_cov = weighted_function_gram(cov_design.view(), weights.view(), p_cov, "covariate")
        .expect("covariate mass gram");

    let family = family_on(
        basis,
        &weights,
        &offset,
        &cov_design,
        vec![PenaltyMatrix::Dense(s_cov.clone())],
        &config,
    );

    let layout = family.tensor_penalty_layout;
    assert_eq!(layout.n_covariate, 1);
    assert_eq!(layout.n_response, n_response);
    assert!(layout.has_double);
    assert_eq!(layout.total(), family.tensor_penalties.len());
    assert_eq!(layout.response_indices(), 1..1 + n_response);
    let double_index = 1 + n_response;

    // Covariate penalty (index 0) carries S_x on the right.
    let PenaltyMatrix::KroneckerFactored { right, .. } = &family.tensor_penalties[0] else {
        panic!("covariate penalty must be Kronecker-factored");
    };
    assert_eq!(right, &s_cov);

    // Every response penalty carries the covariate mass Gram G_x on the right.
    for r in layout.response_indices() {
        let PenaltyMatrix::KroneckerFactored { right, .. } = &family.tensor_penalties[r] else {
            panic!("response penalty must be Kronecker-factored");
        };
        for ((i, j), &value) in right.indexed_iter() {
            assert!(
                (value - g_cov[[i, j]]).abs() <= 1e-12 * (1.0 + g_cov[[i, j]].abs()),
                "response penalty {r} right factor must be G_x"
            );
        }
    }

    // The double penalty is the full-rank shape-row ridge shape_resp ⊗ I_cov:
    // its covariate factor MUST be the identity (not the rank-deficient G_x), so
    // it pins weakly-identified shape×covariate directions (no rank_deficient_H_pen).
    let PenaltyMatrix::KroneckerFactored { left, right } =
        &family.tensor_penalties[double_index]
    else {
        panic!("double penalty must be Kronecker-factored");
    };
    for ((i, j), &value) in right.indexed_iter() {
        let want: f64 = if i == j { 1.0 } else { 0.0 };
        assert_eq!(value, want, "double penalty covariate factor must be identity");
    }
    // The shape-row ridge is the ORTHOGONAL PROJECTOR onto the shape rows minus
    // the affine direction, not the bare identity (gam#2600): a ridge that
    // reaches the affine direction cancels the order-2 roughness's own null and
    // makes `α = 0` — the constant transformation, where the likelihood is
    // undefined — the penalty's unique minimiser.
    let affine_norm_sq = affine.dot(&affine);
    for ((i, j), &value) in left.indexed_iter() {
        let identity: f64 = if i == j && i > 0 { 1.0 } else { 0.0 };
        let want = if i > 0 && j > 0 {
            identity - affine[i - 1] * affine[j - 1] / affine_norm_sq
        } else {
            identity
        };
        assert!(
            (value - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "double penalty left factor [{i},{j}] = {value} != shape-row projector {want}"
        );
    }
    let mut beta_affine = Array1::<f64>::zeros(left.nrows());
    beta_affine.slice_mut(s![1..]).assign(&affine);
    let ridge_at_affine = beta_affine.dot(&left.dot(&beta_affine));
    assert!(
        ridge_at_affine.abs() <= 1e-12 * affine_norm_sq,
        "the shape-row ridge must annihilate the affine transformation, got {ridge_at_affine:.6e}"
    );
}

/// First-order κ-derivative of the response-roughness penalty `S_y ⊗ G_x(κ)`
/// (assembled from the emitted `s_psi_penalty_components`) matches a central
/// finite difference of the assembled penalty, rebuilding Ψ(κ±h) per leg so the
/// covariate mass Gram `G_x` is re-evaluated each side (no frozen cache). This
/// is the desync guard for the moving-Ψ penalty channel (gam#2306).
#[test]
pub(crate) fn ctn_response_penalty_gx_first_order_kappa_derivative_matches_fd() {
    let psi = array![0.15, -0.10];
    let h = 1e-6;
    let (family, blocks, _state, _spec) =
        toy_family_and_derivatives_with_penalty_mode(&psi, true);
    let p_total = family.p_total();
    let n_pen = family.tensor_penalties.len();
    assert!(
        family.tensor_penalty_layout.n_response >= 1,
        "penalty-mode family must carry the G_x-bearing response penalty"
    );
    // Unit smoothing strengths: the penalty-derivative assembly scales each
    // component by lambda[idx]; matching lambdas on both sides isolates dG_x/dκ.
    let lambdas = Array1::<f64>::ones(n_pen);

    let analytic_first = |derivs: &[CustomFamilyBlockPsiDerivative], a: usize| -> Array2<f64> {
        let mut s = Array2::<f64>::zeros((p_total, p_total));
        if let Some(components) = derivs[a].s_psi_penalty_components.as_ref() {
            for (idx, component) in components {
                s.scaled_add(lambdas[*idx], &component.to_dense());
            }
        }
        s
    };
    let assembled = |psi_eval: &Array1<f64>| -> Array2<f64> {
        let (f, _, _, _) = toy_family_and_derivatives_with_penalty_mode(psi_eval, true);
        let mut s = Array2::<f64>::zeros((p_total, p_total));
        for (k, penalty) in f.tensor_penalties.iter().enumerate() {
            s.scaled_add(lambdas[k], &penalty.to_dense());
        }
        s
    };

    for a in 0..psi.len() {
        let mut psi_plus = psi.clone();
        psi_plus[a] += h;
        let mut psi_minus = psi.clone();
        psi_minus[a] -= h;
        let fd = (assembled(&psi_plus) - assembled(&psi_minus)) / (2.0 * h);
        let analytic = analytic_first(&blocks[0], a);
        assert_matrix_derivativefd(
            &fd,
            &analytic,
            2e-4,
            &format!("CTN response penalty dG_x/dkappa axis {a}"),
        );
    }
}

/// Second-order κ-derivative of `S_y ⊗ G_x(κ)` (assembled from
/// `s_psi_psi_penalty_components`) matches a central finite difference of the
/// first-order derivative, per-leg Ψ rebuild. Validates the `d²G_x/dκ²` channel
/// — including the `(∂Ψ/∂κ_a)ᵀW(∂Ψ/∂κ_j)` cross term — used by the outer
/// exact-Newton Hessian (gam#2306).
#[test]
pub(crate) fn ctn_response_penalty_gx_second_order_kappa_derivative_matches_fd() {
    let psi = array![0.15, -0.10];
    let h = 1e-5;
    let (family, _blocks, _state, _spec) =
        toy_family_and_derivatives_with_penalty_mode(&psi, true);
    let p_total = family.p_total();
    let n_pen = family.tensor_penalties.len();
    let lambdas = Array1::<f64>::ones(n_pen);

    let analytic_first_at = |psi_eval: &Array1<f64>, a: usize| -> Array2<f64> {
        let (_, blocks, _, _) = toy_family_and_derivatives_with_penalty_mode(psi_eval, true);
        let mut s = Array2::<f64>::zeros((p_total, p_total));
        if let Some(components) = blocks[0][a].s_psi_penalty_components.as_ref() {
            for (idx, component) in components {
                s.scaled_add(lambdas[*idx], &component.to_dense());
            }
        }
        s
    };
    let analytic_second = |a: usize, j: usize| -> Array2<f64> {
        let (_, blocks, _, _) = toy_family_and_derivatives_with_penalty_mode(&psi, true);
        let mut s = Array2::<f64>::zeros((p_total, p_total));
        if let Some(rows) = blocks[0][a].s_psi_psi_penalty_components.as_ref() {
            if let Some(pairs) = rows.get(j) {
                for (idx, component) in pairs {
                    s.scaled_add(lambdas[*idx], &component.to_dense());
                }
            }
        }
        s
    };

    for a in 0..psi.len() {
        for j in 0..psi.len() {
            let mut psi_plus = psi.clone();
            psi_plus[j] += h;
            let mut psi_minus = psi.clone();
            psi_minus[j] -= h;
            let fd =
                (analytic_first_at(&psi_plus, a) - analytic_first_at(&psi_minus, a)) / (2.0 * h);
            let analytic = analytic_second(a, j);
            assert_matrix_derivativefd(
                &fd,
                &analytic,
                3e-4,
                &format!("CTN response penalty d2G_x/dkappa axes ({a},{j})"),
            );
        }
    }
}

/// The tensor ψ operator's rows are the covariate derivative lifted by the
/// response basis, and its products are products with those rows.
#[test]
pub(crate) fn tensor_psi_operator_is_the_lifted_covariate_derivative() {
    let psi = array![0.15, -0.10];
    let (family, blocks, state, _) = toy_family_and_derivatives(&psi);
    let (_, covariate) = toy_covariate_design_and_derivs(&psi);
    let op = blocks[0][0]
        .implicit_operator
        .as_ref()
        .expect("tensor psi derivatives are operator-backed");
    let lift = |rows: &Array2<f64>| {
        dense_rowwise_kronecker(family.basis.value.view(), rows.view())
    };
    let seconds = covariate[0].x_psi_psi.as_ref().expect("toy second derivatives");
    let u = &state.beta;
    let v = array![0.6, -0.3, 0.5, 0.8];
    let n = op.n_data();
    let cases = [
        (
            lift(&covariate[0].x_psi),
            op.row_chunk_first(0, 0..n),
            op.row_chunk_first(0, 1..3),
            op.forward_mul(0, &u.view()),
            op.transpose_mul(0, &v.view()),
        ),
        (
            lift(&seconds[0]),
            op.row_chunk_second_diag(0, 0..n),
            op.row_chunk_second_diag(0, 1..3),
            op.forward_mul_second_diag(0, &u.view()),
            op.transpose_mul_second_diag(0, &v.view()),
        ),
        (
            lift(&seconds[1]),
            op.row_chunk_second_cross(0, 1, 0..n),
            op.row_chunk_second_cross(0, 1, 1..3),
            op.forward_mul_second_cross(0, 1, &u.view()),
            op.transpose_mul_second_cross(0, 1, &v.view()),
        ),
    ];
    for (want, rows, window, forward, transpose) in cases {
        assert_eq!(rows.expect("all rows"), want);
        assert_eq!(window.expect("a row window"), want.slice(s![1..3, ..]));
        let forward_gap = forward.expect("forward product") - want.dot(u);
        let transpose_gap = transpose.expect("transpose product") - want.t().dot(&v);
        for gap in forward_gap.iter().chain(&transpose_gap) {
            assert!(gap.abs() < 1.0e-13, "product differs from the rows' own by {gap:e}");
        }
    }
}

pub(crate) fn assert_covariate_penalty_component(
    penalty: &PenaltyMatrix,
    expected_left: &Array2<f64>,
    expected_right: &Array2<f64>,
) {
    let PenaltyMatrix::KroneckerFactored { left, right } = penalty else {
        panic!("expected KroneckerFactored penalty component");
    };
    assert_eq!(right, expected_right);
    assert_eq!(left.dim(), expected_left.dim());
    for ((r, c), &value) in left.indexed_iter() {
        let want = expected_left[[r, c]];
        assert!(
            (value - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "covariate penalty left factor [{r},{c}] = {value} != expected G_y {want}"
        );
    }
}

pub(crate) fn toy_covariate_design_and_derivs(
    psi: &Array1<f64>,
) -> (Array2<f64>, Vec<CustomFamilyBlockPsiDerivative>) {
    let x0 = array![[1.00, 0.40], [1.10, 0.35], [1.20, 0.45], [0.95, 0.50],];
    let x_a = array![[0.10, -0.02], [0.08, 0.01], [0.12, -0.01], [0.09, 0.03],];
    let x_b = array![[-0.04, 0.06], [-0.02, 0.05], [-0.03, 0.04], [-0.01, 0.07],];
    let x_aa = array![[0.02, 0.00], [0.01, 0.01], [0.02, -0.01], [0.01, 0.02],];
    let x_ab = array![[0.01, -0.01], [0.00, 0.02], [0.01, 0.01], [0.00, -0.01],];
    let x_bb = array![[-0.01, 0.02], [-0.02, 0.01], [-0.01, 0.00], [-0.02, 0.02],];
    let design = &x0
        + &(x_a.clone() * psi[0])
        + &(x_b.clone() * psi[1])
        + &(x_aa.clone() * (0.5 * psi[0] * psi[0]))
        + &(x_ab.clone() * (psi[0] * psi[1]))
        + &(x_bb.clone() * (0.5 * psi[1] * psi[1]));
    let d_a = &x_a + &(x_aa.clone() * psi[0]) + &(x_ab.clone() * psi[1]);
    let d_b = &x_b + &(x_ab.clone() * psi[0]) + &(x_bb.clone() * psi[1]);
    let deriv_a = CustomFamilyBlockPsiDerivative::new(
        None,
        d_a,
        Array2::zeros((0, 0)),
        None,
        Some(vec![x_aa.clone(), x_ab.clone()]),
        None,
        None,
    );
    let deriv_b = CustomFamilyBlockPsiDerivative::new(
        None,
        d_b,
        Array2::zeros((0, 0)),
        None,
        Some(vec![x_ab, x_bb]),
        None,
        None,
    );
    (design, vec![deriv_a, deriv_b])
}

/// Minimal SCOP-CTN config used by every toy fixture in this test module:
/// degree-1 I-splines on 2 internal knots produce the smallest valid
/// SCOP-CTN configuration (p_resp = 4 monotone basis columns).
pub(crate) fn toy_scop_ctn_config() -> TransformationNormalConfig {
    TransformationNormalConfig {
        double_penalty: false,
        response_degree: 1,
        response_num_internal_knots: 2,
        ..TransformationNormalConfig::default()
    }
}

/// The toy response basis without its roughness penalties, so that a family over
/// it carries only the penalties the test gives it.
fn toy_response_basis(response: &Array1<f64>) -> ResponseBasis {
    let mut basis = build_response_basis(response, &toy_scop_ctn_config())
        .expect("toy response basis builds");
    basis.penalties.clear();
    basis
}

fn family_on(
    basis: ResponseBasis,
    weights: &Array1<f64>,
    offset: &Array1<f64>,
    covariate: &Array2<f64>,
    covariate_penalties: Vec<PenaltyMatrix>,
    config: &TransformationNormalConfig,
) -> TransformationNormalFamily {
    TransformationNormalFamily::new(
        Arc::new(basis),
        weights,
        offset,
        &DesignMatrix::Dense(DenseDesignMatrix::from(covariate.clone())),
        covariate_penalties,
        config,
    )
    .expect("CTN family")
}

/// An intercept-only family with unit weights over the default response basis.
fn intercept_only_family(response: &Array1<f64>) -> TransformationNormalFamily {
    let n = response.len();
    let config = TransformationNormalConfig::default();
    let basis = build_response_basis(response, &config).expect("response basis builds");
    family_on(
        basis,
        &Array1::ones(n),
        &Array1::zeros(n),
        &Array2::ones((n, 1)),
        vec![],
        &config,
    )
}

/// Deterministic probe vector of length `p_total` used by tests that
/// previously hand-rolled p_total=4 arrays. Generated from a tiny PRNG so
/// each call with a different seed yields linearly-independent probes.
pub(crate) fn toy_probe_vector(p_total: usize, seed: u64) -> Array1<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    Array1::from_iter((0..p_total).map(|_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 / (1u64 << 53) as f64;
        (bits - 0.5) * 0.8
    }))
}

fn toy_family_and_derivatives_with_penalty_mode(
    psi: &Array1<f64>,
    include_response_penalties: bool,
) -> (
    TransformationNormalFamily,
    Vec<Vec<CustomFamilyBlockPsiDerivative>>,
    ParameterBlockState,
    ParameterBlockSpec,
) {
    let response = array![-1.0, -0.2, 0.6, 1.3];
    let config = toy_scop_ctn_config();
    let mut basis = build_response_basis(&response, &config).expect("toy response basis builds");
    if !include_response_penalties {
        basis.penalties.clear();
    }
    let (cov_design, cov_derivs) = toy_covariate_design_and_derivs(psi);
    let (p_resp, p_cov) = (basis.p_resp(), cov_design.ncols());
    let p_total = p_resp * p_cov;
    let family = family_on(
        basis,
        &array![0.7, 1.3, 0.4, 2.0],
        &array![0.70, -0.20, 0.40, -0.50],
        &cov_design,
        vec![],
        &config,
    );
    let derivative_blocks =
        vec![build_tensor_psi_derivatives(&family, &cov_derivs).expect("tensor psi derivs")];
    // Positive alpha across the response axis with mild covariate variation so
    // h' = (M ⊗_row B_cov)·β stays strictly positive on every row (M-splines
    // are non-negative; the toy covariate design is positive-valued).
    let mut beta_vec = Vec::with_capacity(p_total);
    for k in 0..p_resp {
        let base = 0.6 + 0.05 * k as f64;
        for j in 0..p_cov {
            if j == 0 {
                beta_vec.push(base);
            } else {
                beta_vec.push(0.05 + 0.02 * k as f64 * (j as f64));
            }
        }
    }
    let beta = Array1::from(beta_vec);
    assert_eq!(beta.len(), p_total);
    let h_prime = family
        .row_rates(&family.covariate_rows, &beta)
        .expect("toy row rates")
        .h_prime;
    assert!(
        h_prime.iter().all(|v| *v > 0.25),
        "toy beta must keep h' positive, got {h_prime:?}"
    );
    let state = ParameterBlockState {
        beta,
        eta: Array1::zeros(h_prime.len()),
    };
    let rho0 = family
        .penalty_scale_log_lambdas()
        .expect("toy smoothing seed");
    let spec = family.block_spec(&rho0).expect("toy coefficient block");
    (family, derivative_blocks, state, spec)
}

pub(crate) fn toy_family_and_derivatives(
    psi: &Array1<f64>,
) -> (
    TransformationNormalFamily,
    Vec<Vec<CustomFamilyBlockPsiDerivative>>,
    ParameterBlockState,
    ParameterBlockSpec,
) {
    toy_family_and_derivatives_with_penalty_mode(psi, false)
}

#[test]
pub(crate) fn direct_alpha_ctn_exposes_exact_factored_monotonicity_cone() {
    let (family, _, state, spec) = toy_family_and_derivatives(&array![0.15, -0.10]);
    let constraints = family
        .block_linear_constraints(std::slice::from_ref(&state), 0, &spec)
        .expect("CTN monotonicity constraints build")
        .expect("direct-alpha CTN must constrain its shape rows");
    let gam_problem::ConstraintSet::KhatriRaoCone(cone) = constraints else {
        panic!("direct-alpha CTN must keep the large cone factored");
    };

    let (p_resp, p_cov) = (family.p_resp(), family.p_cov());
    assert_eq!(cone.p_left(), p_resp);
    assert_eq!(cone.coupled_rows(), &(1..p_resp).collect::<Vec<_>>());
    assert_eq!(cone.ncols(), spec.design.ncols());
    assert_eq!(cone.nrows(), family.n_obs() * (p_resp - 1));
    assert_eq!(cone.factor().nrows(), family.n_obs());
    assert_eq!(cone.factor().ncols(), p_cov);
    assert!(
        cone.values(state.beta.view())
            .expect("feasible toy alpha values")
            .iter()
            .all(|value| *value > 0.0),
        "the production warm-start shape field must be strictly feasible"
    );

    let mut location_only = Array1::<f64>::zeros(spec.design.ncols());
    location_only[0] = -100.0;
    assert!(
        cone.values(location_only.view())
            .expect("unconstrained location values")
            .iter()
            .all(|value| *value == 0.0),
        "response row zero is the unconstrained location field"
    );

    let mut invalid_shape = Array1::<f64>::zeros(spec.design.ncols());
    invalid_shape[p_cov] = -1.0;
    assert!(
        cone.values(invalid_shape.view())
            .expect("invalid shape values")
            .iter()
            .any(|value| *value < 0.0),
        "a negative realized shape field must violate the cone"
    );
}

/// gam#4567: the CTN coefficient objective has one mode per ρ, so the fit selects it without the
/// #2366/#2661 branch-selection continuation, whose two refinements took most of the fixture's
/// wall before the outer search began. The declaration is checked against the objective itself:
/// along every chord between two feasible coefficient vectors the negative log-likelihood lies
/// on or below the chord (Jensen), to the rounding of the three evaluations.
#[test]
pub(crate) fn ctn_coefficient_objective_is_globally_convex_4567() {
    let (family, _, state, _) = toy_family_and_derivatives(&array![0.15, -0.10]);
    assert!(
        family.inner_coefficient_objective_is_globally_convex(),
        "the direct-alpha CTN objective is convex: h and h' are affine in beta"
    );
    let negative_ll = |beta: &Array1<f64>| -> f64 {
        -family
            .row_quantities(beta)
            .expect("feasible chord point")
            .log_likelihood
    };
    let p = state.beta.len();
    for seed in 0..8_u64 {
        // A second feasible point: scale the strictly feasible shape field and move the location.
        let direction = toy_probe_vector(p, seed + 1);
        let other = &state.beta * (1.0 + 0.5 * (seed as f64) / 8.0) + &(direction * 0.05);
        let rates = family.row_rates(&family.covariate_rows, &other).expect("row rates");
        if rates.h_prime.iter().any(|hp| *hp <= 0.0) {
            continue;
        }
        for t in [0.25_f64, 0.5, 0.75] {
            let mid = &state.beta * (1.0 - t) + &(&other * t);
            let (left, right, middle) = (negative_ll(&state.beta), negative_ll(&other), negative_ll(&mid));
            let chord = (1.0 - t) * left + t * right;
            let rounding = gam_math::roundoff::accumulation_growth(4 * p + 16)
                * (left.abs() + right.abs() + middle.abs());
            assert!(
                middle <= chord + rounding,
                "seed {seed}, t = {t}: -ll at the chord point {middle:.17e} exceeds the chord \
                 {chord:.17e} by more than the evaluations' rounding {rounding:.3e}"
            );
        }
    }
}

#[test]
pub(crate) fn ctn_row_quantity_cache_matches_direct_formulas() {
    let psi = array![0.15, -0.10];
    let (family, _, state, _) = toy_family_and_derivatives(&psi);
    let row = family
        .row_quantities(&state.beta)
        .expect("toy row quantities");
    // Direct-alpha SCOP-CTN is affine in the coefficient block.
    let tensor = |basis: &Array2<f64>| {
        dense_rowwise_kronecker(basis.view(), family.covariate_rows.view()).dot(&state.beta)
    };
    let direct_h =
        tensor(&family.basis.value) + family.offset.as_ref() + &family.basis.floor_offset;
    let direct_h_prime =
        tensor(&family.basis.slope).mapv(|hp| hp + TRANSFORMATION_MONOTONICITY_EPS);
    let weights = family.weights.as_ref();

    for i in 0..direct_h.len() {
        assert!(
            (row.h[i] - direct_h[i]).abs() <= 1.0e-14,
            "h[{i}] mismatch: cached={} direct={}",
            row.h[i],
            direct_h[i]
        );
        assert!(
            (row.h_prime[i] - direct_h_prime[i]).abs() <= 1.0e-14,
            "h_prime[{i}] mismatch: cached={} direct={}",
            row.h_prime[i],
            direct_h_prime[i]
        );
    }

    let mut expected_ll = 0.0;
    for i in 0..direct_h.len() {
        let hp = direct_h_prime[i];
        // gam#2600: the row density is the most-likely-transformation density
        // log φ(h) + log h', with NO renormalization by the endpoint mass. log φ
        // carries the −½ln(2π) constant, which `RowQuantities::new`
        // includes deliberately so the reported absolute log-likelihood (and AIC)
        // is comparable to mlt/tram; it is coefficient-independent.
        expected_ll += weights[i]
            * (-0.5 * direct_h[i] * direct_h[i] - 0.5 * (2.0 * std::f64::consts::PI).ln()
                + hp.ln());
    }

    assert!(
        (row.log_likelihood - expected_ll).abs() <= 1.0e-14 * (1.0 + expected_ll.abs()),
        "cached log-likelihood={} expected={expected_ll}",
        row.log_likelihood
    );
}

#[test]
pub(crate) fn transformation_normal_pit_score_is_the_model_cdf_2600() {
    // The fitted CDF is `F = Φ(h)`, so the PIT score is `Φ⁻¹(F) = h` — no
    // endpoints anywhere in it, and in particular no dependence on where the
    // fitted knot range happened to land.
    let center = transformation_normal_pit_score(0.0, 1.0e-12).expect("symmetric PIT score");
    assert_eq!(center, 0.0);
    for h in [-3.25, -0.5, 0.75, 2.5] {
        assert_eq!(transformation_normal_pit_score(h, 1.0e-12).unwrap(), h);
    }

    // A far-tail transform value used to be a typed `OutsideCertifiedDomain`
    // refusal whenever it left `[lower, upper]`, because the CONDITIONAL PIT
    // saturates to exactly 0/1 there and a clamped answer would have been
    // fabricated. Under `F = Φ(h)` it is an ordinary extreme probability, and
    // the clip window is the only thing that bounds the reported score.
    let clip = 1.0e-12;
    let lower = standard_normal_quantile(clip).expect("lower clip quantile");
    let upper = standard_normal_quantile(1.0 - clip).expect("upper clip quantile");
    for h in [37.5, -37.5, 1.0e5] {
        let score = transformation_normal_pit_score(h, clip)
            .expect("an out-of-range response is a probability, not a refusal");
        assert_eq!(score, h.clamp(lower, upper));
    }

    // Genuinely-malformed input (NaN h) is still rejected by the early
    // `is_finite()` guard.
    let nan_err =
        transformation_normal_pit_score(f64::NAN, 1.0e-12).expect_err("NaN h must be rejected");
    assert!(nan_err.contains("finite"));
}

#[test]
pub(crate) fn ctn_row_quantity_cache_is_exact_beta_keyed() {
    let psi = array![0.15, -0.10];
    let (family, _, state, _) = toy_family_and_derivatives(&psi);
    let row_a = family
        .row_quantities(&state.beta)
        .expect("first row quantity build");
    let row_a_again = family
        .row_quantities(&state.beta)
        .expect("same beta row quantity lookup");
    assert!(Arc::ptr_eq(&row_a.h, &row_a_again.h));
    assert!(Arc::ptr_eq(&row_a.h_prime, &row_a_again.h_prime));

    let mut beta_b = state.beta.clone();
    beta_b[0] += 0.125;
    let row_b = family
        .row_quantities(&beta_b)
        .expect("updated beta row quantity build");
    assert!(!Arc::ptr_eq(&row_a.h, &row_b.h));
    assert!(row_b.matches_beta(&beta_b));
    assert!(!row_b.matches_beta(&state.beta));
    assert!(
        row_a
            .h
            .iter()
            .zip(row_b.h.iter())
            .any(|(&left, &right)| left.to_bits() != right.to_bits())
    );

    let row_b_again = family
        .row_quantities(&beta_b)
        .expect("updated beta row quantity lookup");
    assert!(Arc::ptr_eq(&row_b.h, &row_b_again.h));
}

#[test]
pub(crate) fn ctn_row_quantities_reject_nonrepresentable_exact_derivatives() {
    let one = array![1.0];
    let refusal = RowQuantities::new(&one, array![0.0], array![1.0e-100], &one)
        .err()
        .expect("w/h'^4 overflows f64 and must not be clamped");
    assert!(
        refusal.contains("w/h'^4") && refusal.contains("outside the finite exact-derivative range"),
        "unexpected error: {refusal}"
    );
}

#[test]
pub(crate) fn max_feasible_step_size_delegates_to_the_factored_cone() {
    let psi = array![0.15, -0.10];
    let (family, _, state, _) = toy_family_and_derivatives(&psi);
    let p_total = state.beta.len();
    let mut delta = toy_probe_vector(p_total, 0xDE17A);
    delta[0] = -0.30;

    let block_states = vec![state.clone()];
    let alpha_prod = family
        .max_feasible_step_size(&block_states, 0, &delta)
        .expect("toy max_feasible_step_size returns Ok");
    assert_eq!(alpha_prod, None);

    let bad_delta = Array1::<f64>::zeros(p_total + 1);
    assert!(
        family
            .max_feasible_step_size(&block_states, 0, &bad_delta)
            .is_err(),
        "dimension mismatches should still be rejected before line search"
    );
}

/// gam#4567: the CTN warm start's shape seed has to lie inside the family's monotonicity cone at
/// EVERY covariate row, and where the design's first column cannot carry it, the design's own
/// constant field does.
///
/// Every shape row gets the same covariate vector `a`, so `α_k(x) = ψ(x)ᵀa` and the factored cone
/// asks `ψ(x_i)ᵀa ≥ 0` at every row. The rule this extends fixed `a = e_0` and checked only the
/// weighted mean of the induced `h'`, which stays positive whenever the positive rows outweigh the
/// negative ones.
///
/// The first arm is the no-drift pin: on a design whose first column is the intercept — the
/// standard `[intercept | linear | random | smooth]` layout — the seed is still exactly
/// `alpha_const · e_0`, coefficient for coefficient. The second arm is the extension, on a design
/// whose first column changes sign and whose constant lives in another column, which is what a
/// `ModelLevel::NoIntercept` collection hands this function. Its control is that `e_0` is outside
/// the cone there: an arm where both directions were feasible would assert nothing.
#[test]
pub(crate) fn the_warm_start_shape_seed_stays_inside_the_cone_off_the_first_column_4567() {
    let response = array![2.0, 3.0, 4.0, 5.0];
    let weights = Array1::from_elem(response.len(), 1.0);
    let offset = Array1::<f64>::zeros(response.len());
    let seed_for = |covariate: &Array2<f64>| -> (Array1<f64>, usize) {
        let family = family_on(
            toy_response_basis(&response),
            &weights,
            &offset,
            covariate,
            vec![],
            &toy_scop_ctn_config(),
        );
        let row = family
            .row_quantities(&family.initial_beta)
            .expect("the seed is monotone on every row, so the family's own gate accepts it");
        let min_h_prime = row.h_prime.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            min_h_prime > 0.0,
            "h' at the seed is positive on every row: min = {min_h_prime:e}"
        );
        (family.initial_beta.clone(), family.p_resp())
    };

    // Arm 1: column 0 is the intercept. The seed must be the one this function always produced.
    let with_intercept = array![[1.0, -1.0], [1.0, -0.5], [1.0, 0.5], [1.0, 1.0]];
    let (beta, p_resp) = seed_for(&with_intercept);
    let p_cov = with_intercept.ncols();
    let alpha_const = beta[p_cov];
    assert!(
        alpha_const > 0.0,
        "the intercept-design seed carries a positive shape scale: {alpha_const:e}"
    );
    for k in 1..p_resp {
        assert_eq!(
            beta[k * p_cov],
            alpha_const,
            "shape row {k} keeps the one shape scale on the intercept column"
        );
        for c in 1..p_cov {
            assert_eq!(
                beta[k * p_cov + c],
                0.0,
                "shape row {k} column {c} stays exactly zero, as `a = e_0` gave"
            );
        }
    }

    // Arm 2: column 0 changes sign; the constant lives in column 1.
    let without_intercept = array![[-1.0, 1.0], [-0.5, 1.0], [0.5, 1.0], [1.0, 1.0]];
    let leading_min = without_intercept
        .column(0)
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(
        leading_min < 0.0,
        "the control: `a = e_0` is outside the cone on this design, min = {leading_min:e}"
    );
    let (beta, p_resp) = seed_for(&without_intercept);
    let p_cov = without_intercept.ncols();
    let mut worst = f64::INFINITY;
    for k in 1..p_resp {
        let field = without_intercept.dot(&beta.slice(s![k * p_cov..(k + 1) * p_cov]));
        worst = worst.min(field.iter().copied().fold(f64::INFINITY, f64::min));
    }
    assert!(
        worst >= 0.0,
        "the seed's shape rows are inside the cone on every covariate row: worst alpha = {worst:e}"
    );
    assert!(
        beta[p_cov + 1] > 0.0,
        "the seed moved its shape mass onto the design's constant column: {:e}",
        beta[p_cov + 1]
    );
}

#[test]
pub(crate) fn warm_start_absorbs_offset_into_affine_seed() {
    // The direct-alpha warm start is built directly in coefficient space: choose a
    // positive constant shape seed for h', subtract its induced value
    // contribution, then solve the unconstrained location row. The fixed
    // monotonicity floor is part of h, so the value target includes
    // ε(y-median) and the derivative target includes ε.
    let response = array![2.0, 3.0, 4.0, 5.0];
    let weights = Array1::from_elem(response.len(), 1.0);
    let offset = Array1::from_elem(response.len(), 0.7);
    let covariate = Array2::<f64>::ones((response.len(), 1));
    let covariate_design = DesignMatrix::Dense(DenseDesignMatrix::from(covariate.clone()));
    // The family seeds from the default warm start. On an intercept-only design its
    // location and scale are the same at every row, so the affine seed below is
    // `(y − location)/scale` exactly.
    let warm_start =
        super::warm_start::estimate_default_warm_start(&response, &weights, &covariate_design, &[])
            .expect("default warm start on an intercept-only design");
    let location = warm_start.location[0];
    let scale = warm_start.scale[0];
    assert!(warm_start.location.iter().all(|&value| value == location));
    assert!(warm_start.scale.iter().all(|&value| value == scale));
    let family = family_on(
        toy_response_basis(&response),
        &weights,
        &offset,
        &covariate,
        vec![],
        &toy_scop_ctn_config(),
    );

    let row = family
        .row_quantities(&family.initial_beta)
        .expect("row quantities at initial beta");
    let h = row.h.as_ref();
    let h_prime = row.h_prime.as_ref();
    // expected_h[i] = (response[i] - location)/scale.
    let expected_h: Array1<f64> = response.mapv(|y| {
        (y - location) / scale + TRANSFORMATION_MONOTONICITY_EPS * (y - family.response_median())
    });
    let expected_h_prime =
        Array1::from_elem(response.len(), 1.0 / scale + TRANSFORMATION_MONOTONICITY_EPS);

    for i in 0..expected_h.len() {
        assert!(
            (h[i] - expected_h[i]).abs() < 1e-9,
            "h[{i}] mismatch: got {}, expected {}",
            h[i],
            expected_h[i]
        );
        assert!(
            (h_prime[i] - expected_h_prime[i]).abs() < 1e-9,
            "h_prime[{i}] mismatch: got {}, expected {}",
            h_prime[i],
            expected_h_prime[i]
        );
    }

    assert_eq!(response.len(), family.n_obs());
}

/// Strongly non-Gaussian (heavy right-skew, exponential-shaped) response so
/// the data-driven complexity cap in `effective_response_num_internal_knots`
/// is non-binding and the structural sample/tensor caps remain the gate.
pub(crate) fn skewed_response(n: usize) -> Array1<f64> {
    Array1::from_iter((0..n).map(|i| {
        let u = (i as f64 + 0.5) / n as f64;
        // Inverse-CDF of a unit exponential: skewness 2, excess kurtosis 6,
        // so the complexity budget saturates well above the structural caps.
        -(1.0 - u).ln()
    }))
}

#[test]
pub(crate) fn large_samples_allow_richer_response_basis_than_small_samples() {
    let config = TransformationNormalConfig::default();
    let small_resp = skewed_response(40);
    let large_resp = skewed_response(4000);
    let small = effective_response_num_internal_knots(&config, 40, 20, small_resp.view());
    let large = effective_response_num_internal_knots(&config, 4000, 20, large_resp.view());
    assert!(large >= small);
    assert!(
        large > small,
        "large-sample tensor cap should relax the small-sample response bottleneck"
    );
}

#[test]
pub(crate) fn near_gaussian_response_trims_response_basis_below_skewed_response() {
    // A clean location-scale Gaussian transformation cannot identify a heavy
    // shape block, so the data-driven complexity cap must collapse its knot
    // budget far below a strongly non-Gaussian response at the same n / p_cov.
    let config = TransformationNormalConfig::default();
    let n = 2000usize;
    // Gaussian-ish (symmetric, mesokurtic) response via a fine standard-normal
    // quantile grid: skewness ≈ 0, excess kurtosis ≈ 0 ⇒ minimal shape budget.
    let gaussian: Array1<f64> = Array1::from_iter((0..n).map(|i| {
        let u = (i as f64 + 0.5) / n as f64;
        standard_normal_quantile(u).expect("strictly interior normal quantile")
    }));
    let gaussian_knots = effective_response_num_internal_knots(&config, n, 8, gaussian.view());
    let skewed_knots =
        effective_response_num_internal_knots(&config, n, 8, skewed_response(n).view());
    assert!(
        gaussian_knots < skewed_knots,
        "near-Gaussian transformation should use a smaller response basis \
             than a strongly skewed one (gaussian={gaussian_knots}, skewed={skewed_knots})"
    );
    assert!(
        gaussian_knots <= 4,
        "near-Gaussian transformation knot budget should collapse to a handful \
             of internal knots, got {gaussian_knots}"
    );
}

#[test]
pub(crate) fn transformation_normal_joint_psi_second_order_terms_match_fd() {
    let psi = array![0.15, -0.10];
    let h = 1e-6;
    let first_at = |psi_eval: &Array1<f64>, axis: usize| {
        let (family, derivatives, state, spec) = toy_family_and_derivatives(psi_eval);
        family
            .exact_newton_joint_psi_terms(
                &[state],
                &[spec],
                &test_design_hyper_layout(&derivatives),
                axis,
            )
            .expect("first-order psi terms")
            .expect("first-order terms should be present")
    };
    let (family, derivatives, state, spec) = toy_family_and_derivatives(&psi);
    let layout = test_design_hyper_layout(&derivatives);
    let (states, specs) = ([state], [spec]);
    for i in 0..psi.len() {
        for j in 0..psi.len() {
            let analytic = family
                .exact_newton_joint_psisecond_order_terms(&states, &specs, &layout, i, j)
                .expect("analytic psi second-order terms")
                .expect("psi second-order terms should be present");
            let (mut plus, mut minus) = (psi.clone(), psi.clone());
            plus[j] += h;
            minus[j] -= h;
            let (plus, minus) = (first_at(&plus, i), first_at(&minus, i));

            let objective_fd = (plus.objective_psi - minus.objective_psi) / (2.0 * h);
            assert!(
                (analytic.objective_psi_psi - objective_fd).abs() < 1e-5,
                "objective psi second-order mismatch at ({i}, {j}): analytic={}, fd={objective_fd}",
                analytic.objective_psi_psi
            );
            let score_fd = (&plus.score_psi - &minus.score_psi) / (2.0 * h);
            for (idx, (&got, &want)) in analytic.score_psi_psi.iter().zip(&score_fd).enumerate() {
                assert!(
                    (got - want).abs() < 1e-5,
                    "score psi second-order mismatch at ({i}, {j})[{idx}]: analytic={got}, fd={want}"
                );
            }
            assert_matrix_derivativefd(
                &((plus.hessian_psi - minus.hessian_psi) / (2.0 * h)),
                &analytic.hessian_psi_psi,
                2e-4,
                &format!("transformation normal psi second-order Hessian ({i}, {j})"),
            );
        }
    }
}

#[test]
pub(crate) fn transformation_normal_joint_psi_first_order_matches_normalized_loglik_fd() {
    let psi = array![0.15, -0.10];
    let h = 1e-6;
    let (family, derivatives, state, spec) = toy_family_and_derivatives(&psi);
    let layout = test_design_hyper_layout(&derivatives);
    let (states, specs) = ([state], [spec]);
    let negative_loglik = |psi_eval: &Array1<f64>| {
        let (family, ..) = toy_family_and_derivatives(psi_eval);
        -family
            .log_likelihood_only(&states)
            .expect("log-likelihood at perturbed psi")
    };
    for axis in 0..psi.len() {
        let analytic = family
            .exact_newton_joint_psi_terms(&states, &specs, &layout, axis)
            .expect("analytic psi first-order terms")
            .expect("first-order terms should be present");
        let (mut plus, mut minus) = (psi.clone(), psi.clone());
        plus[axis] += h;
        minus[axis] -= h;
        let fd = (negative_loglik(&plus) - negative_loglik(&minus)) / (2.0 * h);
        assert!(
            (analytic.objective_psi - fd).abs() < 1e-6,
            "CTN psi objective mismatch on axis {axis}: analytic={}, fd={fd}",
            analytic.objective_psi
        );
    }
}

/// gam#979. `∂H/∂ψ` is the β-Jacobian of the ψ score, which is assembled by a
/// different contraction.
///
/// This differences the WHOLE Jacobian, not one direction: a wrong block
/// factor, a wrong power of `h'`, a `(k, l)` block placed at `(l, k)` when the
/// two differ, or a missing symmetrisation of the `cov`/`cψ` cross term all
/// move at least one column off its difference.
#[test]
pub(crate) fn ctn_psi_hessian_assembly_is_the_beta_jacobian_of_the_psi_score_979() {
    let psi = array![0.15, -0.10];
    let (family, derivative_blocks, state, spec) = toy_family_and_derivatives(&psi);
    let specs = vec![spec];
    let beta = state.beta.clone();
    let p_total = beta.len();
    let step = 1.0e-6;

    let terms = family
        .exact_newton_joint_psi_terms(
            std::slice::from_ref(&state),
            &specs,
            &test_design_hyper_layout(&derivative_blocks),
            0,
        )
        .expect("analytic psi first-order terms")
        .expect("first-order terms should be present");
    let analytic = terms.hessian_psi;
    assert_eq!(analytic.nrows(), p_total);
    assert_eq!(analytic.ncols(), p_total);

    let score_at = |beta_eval: &Array1<f64>| {
        let mut shifted = state.clone();
        shifted.beta = beta_eval.clone();
        family
            .exact_newton_joint_psi_terms(
                std::slice::from_ref(&shifted),
                &specs,
                &test_design_hyper_layout(&derivative_blocks),
                0,
            )
            .expect("first-order psi terms at shifted beta")
            .expect("shifted first-order terms should be present")
            .score_psi
    };

    let mut peak = 0.0_f64;
    for column in 0..p_total {
        let mut plus = beta.clone();
        let mut minus = beta.clone();
        plus[column] += step;
        minus[column] -= step;
        let fd = (score_at(&plus) - score_at(&minus)) / (2.0 * step);
        for row in 0..p_total {
            let want = fd[row];
            let got = analytic[[row, column]];
            peak = peak.max(want.abs());
            let tol = 2.0e-5 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tol,
                "psi Hessian assembly [{row}, {column}] = {got:.9e} against the score's own \
                 central difference {want:.9e} (tol {tol:.3e})"
            );
        }
    }

    // The matrix is a Hessian: symmetric to accumulation order.
    for row in 0..p_total {
        for column in row + 1..p_total {
            let (upper, lower) = (analytic[[row, column]], analytic[[column, row]]);
            let tol = 1.0e-11 * upper.abs().max(1.0) + 1.0e-11;
            assert!(
                (upper - lower).abs() <= tol,
                "psi Hessian assembly is not symmetric at ({row}, {column}): \
                 {upper:.9e} vs {lower:.9e}"
            );
        }
    }

    // The fixture has to move the Hessian at all, or every comparison above
    // passes on a pair of zero matrices.
    assert!(
        peak > 1.0e-4,
        "the fixture's psi axis produces no Hessian drift (peak |fd| = {peak:.3e}); \
         the comparison above would then be vacuous"
    );
}

#[test]
pub(crate) fn transformation_normal_joint_psihessian_directional_derivative_matches_fd() {
    let psi = array![0.15, -0.10];
    let h = 1e-6;
    let (family, derivative_blocks, state, spec) = toy_family_and_derivatives(&psi);
    let direction = toy_probe_vector(spec.design.ncols(), 701);
    let specs = vec![spec];

    let analytic = family
        .exact_newton_joint_psihessian_directional_derivative(
            std::slice::from_ref(&state),
            &specs,
            &test_design_hyper_layout(&derivative_blocks),
            0,
            &direction,
        )
        .expect("analytic psi hessian directional derivative")
        .expect("psi hessian directional derivative should be present");

    let eval_hess = |beta: &Array1<f64>| {
        let mut shifted_state = state.clone();
        shifted_state.beta = beta.clone();
        family
            .exact_newton_joint_psi_terms(
                std::slice::from_ref(&shifted_state),
                &specs,
                &test_design_hyper_layout(&derivative_blocks),
                0,
            )
            .expect("first-order psi terms at shifted beta")
            .expect("shifted first-order terms should be present")
            .hessian_psi
    };

    let beta_plus = &state.beta + &(direction.clone() * h);
    let beta_minus = &state.beta - &(direction.clone() * h);
    let fd = (eval_hess(&beta_plus) - eval_hess(&beta_minus)) / (2.0 * h);
    assert_matrix_derivativefd(
        &fd,
        &analytic,
        2e-4,
        "transformation normal psi hessian directional derivative",
    );
}

#[test]
pub(crate) fn ctn_inner_and_outer_hvp_capabilities_are_advertised() {
    let psi = array![0.15, -0.10];
    let (family, derivative_blocks, _, spec) = toy_family_and_derivatives(&psi);
    let specs = std::slice::from_ref(&spec);

    assert!(family.inner_coefficient_hessian_hvp_available(specs));
    assert!(family.outer_hyper_hessian_hvp_available(specs));
    assert!(family.outer_hyper_hessian_dense_available(specs));
    assert_eq!(
        family.exact_outer_derivative_order(specs, &BlockwiseFitOptions::default()),
        crate::custom_family::ExactOuterDerivativeOrder::Second
    );

    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        use_outer_hessian: true,
        ..BlockwiseFitOptions::default()
    };
    let (gradient, hessian) = custom_family_outer_derivatives(&family, specs, &options);
    assert_eq!(gradient, gam_problem::Derivative::Analytic);
    assert_eq!(hessian, gam_problem::DeclaredHessianForm::Either);

    let rho_dim = spec.initial_log_lambdas.len();
    let psi_dim = derivative_blocks[0].len();
    let outer_plan = gam_solve::rho_optimizer::plan(&gam_solve::rho_optimizer::OuterCapability {
        gradient,
        hessian,
        n_params: rho_dim + psi_dim,
        psi_dim,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: true,
    });
    assert_eq!(outer_plan.solver, gam_solve::rho_optimizer::Solver::Arc);
    assert_eq!(
        outer_plan.hessian_source,
        gam_solve::rho_optimizer::HessianSource::Analytic
    );
}

// ---------------------------------------------------------------------------
// SPEC-5 response-direction function-space penalty (#2306)
// ---------------------------------------------------------------------------

/// Deterministic well-spread response sample for the response-basis penalty
/// tests. A monotone spread over [-2, 2] gives well-separated I-spline knots.
fn spec5_penalty_response() -> Array1<f64> {
    Array1::from_iter((0..200).map(|i| (i as f64) / 199.0 * 4.0 - 2.0))
}

/// The realized response-direction penalty is the EXACT function-space
/// I-spline roughness Gram embedded with an unpenalized location row/column —
/// never a coefficient-difference operator. This is the concrete #2306
/// cutover: `build_response_basis` must emit `ispline_function_penalties`, not
/// a coefficient-difference Gram `DᵀD`.
#[test]
pub(crate) fn ctn_response_penalty_is_exact_ispline_function_roughness() {
    let config = TransformationNormalConfig::default();
    let response = spec5_penalty_response();
    let basis = build_response_basis(&response, &config).expect("response basis builds");
    let (penalties, knots) = (&basis.penalties, &basis.knots);
    assert!(
        !penalties.is_empty(),
        "response basis must carry at least the primary roughness penalty"
    );
    let p_resp = basis.p_resp();
    let p_shape = p_resp - 1;
    let order = config.response_penalty_order;

    let expected = ispline_function_penalties(knots.view(), config.response_degree, order, false)
        .expect("exact I-spline function roughness")
        .roughness;
    assert_eq!(expected.dim(), (p_shape, p_shape));

    let primary = &penalties[0];
    assert_eq!(primary.dim(), (p_resp, p_resp));
    // Location row/column is unpenalized.
    for j in 0..p_resp {
        assert!(
            primary[[0, j]].abs() < 1e-15 && primary[[j, 0]].abs() < 1e-15,
            "location row/column must be unpenalized at index {j}"
        );
    }
    // Shape block equals the exact function-space roughness bitwise-close.
    let block = primary.slice(s![1.., 1..]);
    for r in 0..p_shape {
        for c in 0..p_shape {
            assert!(
                (block[[r, c]] - expected[[r, c]]).abs()
                    <= 1e-12 * expected[[r, c]].abs().max(1.0),
                "shape block ({r},{c}) = {:.6e} but exact function roughness = {:.6e}",
                block[[r, c]],
                expected[[r, c]],
            );
        }
    }

    // Discriminator: the retired coefficient-difference operator is a DIFFERENT
    // matrix, so the cutover genuinely changed the penalized metric.
    let difference =
        gam_linalg_test_support::coefficient_difference_penalty(p_shape, order);
    let mut max_rel = 0.0_f64;
    for r in 0..p_shape {
        for c in 0..p_shape {
            let scale = expected[[r, c]].abs().max(difference[[r, c]].abs()).max(1e-9);
            max_rel = max_rel.max((expected[[r, c]] - difference[[r, c]]).abs() / scale);
        }
    }
    assert!(
        max_rel > 0.1,
        "function-space roughness must differ materially from the difference operator (max rel {max_rel:.3e})"
    );
}

/// The response-direction penalty is the roughness of the represented
/// I-spline value function: `βᵀ S β = ∫ (dᵐ/dyᵐ Σ_k β_k I_k(y))² dy`.
/// Matching this quadrature (and NOT the scale-free difference operator)
/// proves the penalty is a scale/knot-width-aware function-space metric.
#[test]
pub(crate) fn ctn_response_penalty_matches_direct_function_roughness_quadrature() {
    let config = TransformationNormalConfig::default();
    let response = spec5_penalty_response();
    let basis = build_response_basis(&response, &config).expect("response basis builds");
    let (penalties, knots) = (&basis.penalties, &basis.knots);
    let p_resp = basis.p_resp();
    let p_shape = p_resp - 1;
    let order = config.response_penalty_order;

    // Deterministic shape coefficients, location coefficient left at zero.
    let beta_shape = toy_probe_vector(p_shape, 0x5C0F_u64.wrapping_add(order as u64));
    let mut beta = Array1::<f64>::zeros(p_resp);
    beta.slice_mut(s![1..]).assign(&beta_shape);

    let quad_form = beta.dot(&penalties[0].dot(&beta));
    assert!(quad_form > 0.0, "roughness of a nontrivial shape must be positive");

    // Direct Simpson quadrature of the m-th derivative squared over the full
    // knot support.
    let lower = *knots.first().unwrap();
    let upper = *knots.last().unwrap();
    let panels = 40_000usize; // even -> composite Simpson
    let step = (upper - lower) / panels as f64;
    let grid = Array1::from_iter((0..=panels).map(|i| lower + step * i as f64));
    let deriv_basis = gam_terms::basis::create_ispline_derivative_dense(
        grid.view(),
        knots,
        config.response_degree,
        order,
    )
    .expect("m-th derivative basis on quadrature grid");
    assert_eq!(deriv_basis.dim(), (panels + 1, p_shape));
    let fm = deriv_basis.dot(&beta_shape);
    let mut integral = fm[0] * fm[0] + fm[panels] * fm[panels];
    for i in 1..panels {
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        integral += weight * fm[i] * fm[i];
    }
    integral *= step / 3.0;

    let rel = (quad_form - integral).abs() / quad_form.abs();
    assert!(
        rel < 2e-4,
        "penalty quadratic form {quad_form:.8e} must match direct function roughness {integral:.8e} (rel {rel:.3e})"
    );

    // The scale-free difference operator does NOT reproduce the function-space
    // roughness — this is exactly why the difference operator was wrong.
    let difference =
        gam_linalg_test_support::coefficient_difference_penalty(p_shape, order);
    let difference_form = beta_shape.dot(&difference.dot(&beta_shape));
    let diff_rel = (difference_form - integral).abs() / integral.abs();
    assert!(
        diff_rel > 0.1,
        "difference operator quadratic form {difference_form:.8e} must NOT match the function roughness {integral:.8e} (rel {diff_rel:.3e})"
    );
}

/// The assembled covariate-direction tensor penalty is the exact SPEC-5
/// function-measure roughness `½ βᵀ (G_y ⊗ S_x) β` with `G_y = Vᵀ W V` the
/// response value-basis mass Gram — NOT the retired identity shape-row factor
/// (`diag(0,1,…,1) ⊗ S_x`), which is coefficient geometry (gam#2306). This
/// pins three discriminating properties: the left factor equals `G_y`, a
/// centering field in `null(S_x)` stays exactly unpenalized (free intercept),
/// and a genuine covariate main-effect of the location field IS smoothed — the
/// behavior the identity shape-row factor dropped.
#[test]
pub(crate) fn ctn_covariate_penalty_is_response_mass_gram_function_roughness() {
    let response = array![-1.0, -0.2, 0.6, 1.3];
    let basis = toy_response_basis(&response);
    let p_resp = basis.p_resp();
    let weights = Array1::from_elem(response.len(), 1.0);
    let offset = Array1::zeros(response.len());
    let cov_design = array![[1.0, 0.2], [1.0, -0.1], [1.0, 0.4], [1.0, -0.3]];
    let p_cov = cov_design.ncols();

    // Rank-1 covariate roughness with a known null vector [1, 1]: `S_x v = 0`,
    // so any covariate coefficient row proportional to [1, 1] carries no
    // roughness while [1, 0] does.
    let s_cov = array![[1.0, -1.0], [-1.0, 1.0]];

    let expected_g_resp =
        weighted_function_gram(basis.value.view(), weights.view(), p_resp, "response")
            .expect("response mass gram");

    let family = family_on(
        basis,
        &weights,
        &offset,
        &cov_design,
        vec![PenaltyMatrix::Dense(s_cov.clone())],
        &toy_scop_ctn_config(),
    );

    // Covariate penalties are assembled first; index 0 is `G_y ⊗ S_x`.
    let PenaltyMatrix::KroneckerFactored { left, right } = &family.tensor_penalties[0] else {
        panic!("covariate-direction penalty must be Kronecker-factored");
    };
    assert_eq!(right, &s_cov, "right factor must be the covariate roughness Gram");
    assert_eq!(left.dim(), (p_resp, p_resp));
    for ((r, c), &value) in left.indexed_iter() {
        let want = expected_g_resp[[r, c]];
        assert!(
            (value - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "left factor [{r},{c}] = {value} must equal G_y {want}"
        );
    }

    // Discriminator: G_y is materially different from the retired identity
    // shape-row factor diag(0, 1, …, 1) — the cutover genuinely changed the
    // penalized metric.
    let mut max_gap = 0.0_f64;
    for r in 0..p_resp {
        for c in 0..p_resp {
            let old: f64 = if r == c && r > 0 { 1.0 } else { 0.0 };
            let scale = expected_g_resp[[r, c]].abs().max(old.abs()).max(1e-9);
            max_gap = max_gap.max((expected_g_resp[[r, c]] - old).abs() / scale);
        }
    }
    assert!(
        max_gap > 0.1,
        "G_y must differ materially from the identity shape-row factor (max rel {max_gap:.3e})"
    );

    let penalty_dense = family.tensor_penalties[0].to_dense();
    let quad_form = |a_rows: &[[f64; 2]]| -> f64 {
        let mut beta = Array1::<f64>::zeros(p_resp * p_cov);
        for (k, row) in a_rows.iter().enumerate() {
            for (a, &value) in row.iter().enumerate() {
                beta[k * p_cov + a] = value;
            }
        }
        beta.dot(&penalty_dense.dot(&beta))
    };

    // A location field whose covariate coefficients lie in null(S_x) (∝ [1,1])
    // is a null-roughness direction: the free intercept stays unpenalized.
    let mut null_location = vec![[0.0, 0.0]; p_resp];
    null_location[0] = [1.0, 1.0];
    assert!(
        quad_form(&null_location).abs() < 1e-12,
        "a centering field in null(S_x) must carry zero covariate roughness"
    );

    // A genuine covariate main-effect of the location field (∉ null(S_x)) IS
    // penalized now — exactly the term the identity shape-row factor dropped.
    let mut main_effect = vec![[0.0, 0.0]; p_resp];
    main_effect[0] = [1.0, 0.0];
    let expected_main = expected_g_resp[[0, 0]] * 1.0; // [1,0] S_x [1,0]ᵀ = 1
    let got_main = quad_form(&main_effect);
    assert!(
        (got_main - expected_main).abs() <= 1e-12 * (1.0 + expected_main.abs()),
        "location main-effect roughness {got_main} must equal G_y[0,0]·(vᵀS_x v) {expected_main}"
    );
    assert!(
        got_main > 1e-6,
        "location main-effect must be smoothed (was dropped by the identity shape-row factor)"
    );
}

/// SPEC-5 basis-change invariance of the covariate-direction penalty: the
/// penalized roughness of a fixed transformation `h` is invariant to the choice
/// of covariate design basis. Under a reparameterization `Ψ' = Ψ T` (T
/// invertible), the same function has covariate coefficients `A' = A T⁻ᵀ` and
/// the roughness Gram transforms covariantly to `S_x' = Tᵀ S_x T`, so the
/// assembled `βᵀ (G_y ⊗ S_x) β` is unchanged. An identity coefficient factor
/// would NOT be basis-covariant — this pins the penalty as a genuine
/// function-space quantity (gam#2306).
#[test]
pub(crate) fn ctn_covariate_penalty_is_basis_change_invariant() {
    let response = array![-1.0, -0.2, 0.6, 1.3];
    let weights = Array1::from_elem(response.len(), 1.0);
    let offset = Array1::zeros(response.len());

    // Base covariate design Ψ and an invertible reparameterization T (det 1).
    let psi_design = array![[1.0, 0.2], [1.0, -0.1], [1.0, 0.4], [1.0, -0.3]];
    let p_cov = psi_design.ncols();
    let t = array![[1.0, 0.5], [0.0, 1.0]];
    // T⁻ᵀ for T = [[1, 0.5], [0, 1]] is [[1, 0], [-0.5, 1]].
    let t_inv_t = array![[1.0, 0.0], [-0.5, 1.0]];
    let psi_reparam = psi_design.dot(&t);
    let s_cov = array![[2.0, -1.0], [-1.0, 2.0]];
    let s_cov_reparam = t.t().dot(&s_cov).dot(&t);

    let build = |cov: Array2<f64>, pen: Array2<f64>| -> (PenaltyMatrix, usize) {
        let basis = toy_response_basis(&response);
        let p_resp = basis.p_resp();
        let family = family_on(
            basis,
            &weights,
            &offset,
            &cov,
            vec![PenaltyMatrix::Dense(pen)],
            &toy_scop_ctn_config(),
        );
        (family.tensor_penalties[0].clone(), p_resp)
    };

    let (penalty_base, p_resp) = build(psi_design.clone(), s_cov.clone());
    let (penalty_reparam, p_resp_b) = build(psi_reparam, s_cov_reparam);
    assert_eq!(p_resp, p_resp_b);

    // A fixed transformation as a coefficient matrix A (p_resp × p_cov) in the
    // base basis, and its reparameterized coefficients A' = A T⁻ᵀ.
    let a_flat = toy_probe_vector(p_resp * p_cov, 0xB6C1_u64);
    let a = a_flat
        .clone()
        .into_shape_with_order((p_resp, p_cov))
        .expect("reshape A");
    let a_reparam = a.dot(&t_inv_t);

    let beta_base = a_flat;
    let beta_reparam = a_reparam
        .into_shape_with_order(p_resp * p_cov)
        .expect("flatten A'");

    let base_dense = penalty_base.to_dense();
    let reparam_dense = penalty_reparam.to_dense();
    let roughness_base = beta_base.dot(&base_dense.dot(&beta_base));
    let roughness_reparam = beta_reparam.dot(&reparam_dense.dot(&beta_reparam));

    assert!(
        roughness_base > 1e-6,
        "probe transformation must carry nontrivial covariate roughness"
    );
    let rel = (roughness_base - roughness_reparam).abs() / roughness_base.abs();
    assert!(
        rel <= 1e-10,
        "covariate roughness must be basis-change invariant: base {roughness_base:.8e} vs reparam {roughness_reparam:.8e} (rel {rel:.3e})"
    );
}

/// Unsupported response-direction derivative orders are hard errors, not
/// silently skipped no-ops (the retired `if order==0 || order>=p {return Ok}`
/// path). Order 0 is the value function; an order above the I-spline value
/// degree has an identically-zero derivative and carries no roughness.
#[test]
pub(crate) fn ctn_response_penalty_rejects_unsupported_derivative_order() {
    let response = spec5_penalty_response();

    // response_degree = 1 -> value_degree = 2; order 3 is unsupported.
    let too_high = TransformationNormalConfig {
        response_degree: 1,
        response_penalty_order: 3,
        response_extra_penalty_orders: vec![],
        ..TransformationNormalConfig::default()
    };
    let err = build_response_basis(&response, &too_high)
        .expect_err("derivative order above the value degree must be rejected");
    assert!(
        err.contains("exceeds the I-spline value degree"),
        "unexpected too-high-order error: {err}"
    );

    // Order 0 is not a roughness penalty.
    let zero_order = TransformationNormalConfig {
        response_penalty_order: 0,
        response_extra_penalty_orders: vec![],
        ..TransformationNormalConfig::default()
    };
    let err0 = build_response_basis(&response, &zero_order)
        .expect_err("derivative order 0 must be rejected");
    assert!(
        err0.contains("derivative order must be >= 1"),
        "unexpected zero-order error: {err0}"
    );

    // An unsupported order supplied only through the EXTRA orders list is also
    // rejected (no silent skip on the secondary path).
    let extra_bad = TransformationNormalConfig {
        response_degree: 1,
        response_penalty_order: 1,
        response_extra_penalty_orders: vec![3],
        ..TransformationNormalConfig::default()
    };
    let err_extra = build_response_basis(&response, &extra_bad)
        .expect_err("unsupported extra derivative order must be rejected");
    assert!(
        err_extra.contains("exceeds the I-spline value degree"),
        "unexpected extra-order error: {err_extra}"
    );
}

/// gam#2600: every CTN shape-block penalty must vanish on the AFFINE
/// transformation.
///
/// The response-shape block exists to bend `h` away from the affine
/// `(y − μ)/σ` map, so `h' ≡ const > 0` is the null this penalty family is
/// supposed to recover as `λ → ∞`. Before the fix two of the three assembled
/// penalties reached that direction — the extra order-1 roughness (anchored
/// I-splines give order-`m` structural nullity `m − 1`, so order 1 is positive
/// definite) and the double-penalty shape ridge — which put the penalty's
/// unique minimiser at `α = 0`, i.e. `h' ≡ 0`: a CONSTANT transformation that
/// maps every response to one score and at which the likelihood is undefined.
/// At `λ ≈ 1370` on the wine arm that collapse was measured to be objectively
/// better by `Δobj = +9.987e5`, buying ≈1e6 of penalty for ≈50 of likelihood at
/// `ρ = 1.000`, and every downstream symptom followed from it.
#[test]
pub(crate) fn ctn_shape_penalties_annihilate_the_affine_transformation_2600() {
    let response = skewed_response(64);
    let config = TransformationNormalConfig::default();
    assert!(
        config.response_extra_penalty_orders.contains(&1) && config.double_penalty,
        "this pin is only meaningful while the default carries the two penalties that \
         reached the affine direction: extra orders {:?}, double_penalty {}",
        config.response_extra_penalty_orders,
        config.double_penalty
    );
    let family = intercept_only_family(&response);
    let p_resp = family.p_resp();
    let p_shape = p_resp - 1;
    let affine = affine_shape_direction(family.basis.knots.view(), config.response_degree, p_shape)
        .expect("affine shape direction");

    // (1) The direction is the affine transformation itself: unit slope at every
    // observation, to floating point. This is what makes the null-space claim
    // below a statement about the MODEL and not about an arbitrary vector.
    for i in 0..response.len() {
        let slope: f64 = (0..p_shape)
            .map(|k| affine[k] * family.basis.slope[[i, k + 1]])
            .sum();
        assert!(
            (slope - 1.0).abs() < 1.0e-10,
            "affine direction must give h' = 1 at row {i}, got {slope:.17e}"
        );
    }

    let mut beta_affine = Array1::<f64>::zeros(p_resp);
    beta_affine.slice_mut(s![1..]).assign(&affine);
    let affine_norm_sq = beta_affine.dot(&beta_affine);

    // (2) Every response-direction penalty is zero there — and still bites on a
    // bent shape, so the assertion cannot be satisfied by a zero matrix.
    for (index, penalty) in family.basis.penalties.iter().enumerate() {
        let quad = beta_affine.dot(&penalty.dot(&beta_affine));
        let scale = affine_norm_sq * penalty.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        assert!(
            quad.abs() <= 1.0e-12 * scale,
            "response penalty {index} does not annihilate the affine transformation: \
             quadratic form {quad:.6e} against scale {scale:.6e}"
        );
        let bent = toy_probe_vector(p_resp, 101 + index as u64);
        let bent_quad = bent.dot(&penalty.dot(&bent));
        assert!(
            bent_quad > 0.0,
            "response penalty {index} is inert on a bent shape ({bent_quad:.6e}); the \
             null-space assertion above would then be vacuous"
        );
    }

    // (3) The same for the ASSEMBLED tensor penalties, which is what the
    // optimizer actually sees. This is where the double-penalty ridge lives, and
    // it is the sum over these that decides whether collapse is preferred.
    assert_eq!(
        family.tensor_penalties.len(),
        3,
        "intercept-only default config assembles order-2 roughness, order-1 roughness, \
         and the double-penalty ridge"
    );
    for (index, penalty) in family.tensor_penalties.iter().enumerate() {
        let dense = penalty.to_dense();
        let quad = beta_affine.dot(&dense.dot(&beta_affine));
        let scale = affine_norm_sq * dense.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        assert!(
            quad.abs() <= 1.0e-12 * scale,
            "tensor penalty {index} does not annihilate the affine transformation: \
             quadratic form {quad:.6e} against scale {scale:.6e}"
        );
        let bent = toy_probe_vector(p_resp, 211 + index as u64);
        let bent_quad = bent.dot(&dense.dot(&bent));
        assert!(
            bent_quad > 0.0,
            "tensor penalty {index} is inert on a bent shape ({bent_quad:.6e})"
        );
    }
}

/// #932. Every β derivative the family and its Hessian workspace publish, against
/// exact derivatives of the one expression they all differentiate: the
/// most-likely-transformation negative log-likelihood
/// `f(β) = Σ_i w_i (½ h_i² − log h'_i)` on the chart
/// `h_i = Σ_k val_ik α_ik + offset_i + floor_i`,
/// `h'_i = Σ_k slope_ik α_ik + TRANSFORMATION_MONOTONICITY_EPS`,
/// `α_ik = Σ_j cov_ij β_{k·p_cov + j}`. num-dual supplies the derivatives, so
/// nothing is compared with a lowering of itself, and the bar is rounding.
#[test]
pub(crate) fn ctn_scop_curvature_producers_match_exact_derivatives_of_the_likelihood_932() {
    use num_dual::{Dual2, DualNum, HyperDual, second_derivative, second_partial_derivative};

    fn scop_negative_log_likelihood<D: DualNum<f64> + Copy>(
        family: &TransformationNormalFamily,
        cov: &Array2<f64>,
        coefficients: &[D],
    ) -> D {
        let p_resp = family.p_resp();
        let p_cov = cov.ncols();
        let half = D::from(0.5);
        let mut total = D::zero();
        for i in 0..cov.nrows() {
            let mut h = D::from(family.offset[i] + family.basis.floor_offset[i]);
            let mut h_prime = D::from(TRANSFORMATION_MONOTONICITY_EPS);
            for k in 0..p_resp {
                let mut alpha = D::zero();
                for j in 0..p_cov {
                    alpha += D::from(cov[[i, j]]) * coefficients[k * p_cov + j];
                }
                h += D::from(family.basis.value[[i, k]]) * alpha;
                h_prime += D::from(family.basis.slope[[i, k]]) * alpha;
            }
            total += D::from(family.weights[i]) * (half * h * h - h_prime.ln());
        }
        total
    }

    let psi = array![0.15, -0.10];
    let (family, _, state, spec) = toy_family_and_derivatives(&psi);
    let beta = state.beta.clone();
    let p_total = beta.len();
    let cov = family.covariate_rows.as_ref();
    let u = toy_probe_vector(p_total, 9_321);
    let v = toy_probe_vector(p_total, 9_322);

    // The exact score, Hessian, and the Hessian's first and second directional
    // derivatives. The outer mixed partial in `(s, t)` evaluates each Hessian
    // entry at `β + s·u + t·v`, so one nested evaluation returns
    // `(H_ab, D H[u]_ab, D H[v]_ab, D² H[u, v]_ab)` at `s = t = 0`.
    let lift = |value: f64| HyperDual::<f64, f64>::from(value);
    let mut score = Array1::<f64>::zeros(p_total);
    let mut hessian = Array2::<f64>::zeros((p_total, p_total));
    let mut hessian_u = Array2::<f64>::zeros((p_total, p_total));
    let mut hessian_v = Array2::<f64>::zeros((p_total, p_total));
    let mut hessian_uv = Array2::<f64>::zeros((p_total, p_total));
    for a in 0..p_total {
        score[a] = second_derivative(
            |x: Dual2<f64, f64>| {
                let mut coefficients: Vec<Dual2<f64, f64>> =
                    beta.iter().map(|&value| Dual2::from_re(value)).collect();
                coefficients[a] = x;
                scop_negative_log_likelihood(&family, cov, &coefficients)
            },
            beta[a],
        )
        .1;
        for b in a..p_total {
            let (entry, entry_u, entry_v, entry_uv) = second_partial_derivative(
                |(s, t): (HyperDual<f64, f64>, HyperDual<f64, f64>)| {
                    let point: Vec<HyperDual<f64, f64>> = (0..p_total)
                        .map(|k| lift(beta[k]) + s * lift(u[k]) + t * lift(v[k]))
                        .collect();
                    if a == b {
                        second_derivative(
                            |x: Dual2<HyperDual<f64, f64>, f64>| {
                                let mut coefficients: Vec<Dual2<HyperDual<f64, f64>, f64>> =
                                    point.iter().map(|&value| Dual2::from_re(value)).collect();
                                coefficients[a] = x;
                                scop_negative_log_likelihood(&family, cov, &coefficients)
                            },
                            point[a],
                        )
                        .2
                    } else {
                        second_partial_derivative(
                            |(x, y): (
                                HyperDual<HyperDual<f64, f64>, f64>,
                                HyperDual<HyperDual<f64, f64>, f64>,
                            )| {
                                let mut coefficients: Vec<HyperDual<HyperDual<f64, f64>, f64>> =
                                    point.iter().map(|&value| HyperDual::from_re(value)).collect();
                                coefficients[a] = x;
                                coefficients[b] = y;
                                scop_negative_log_likelihood(&family, cov, &coefficients)
                            },
                            (point[a], point[b]),
                        )
                        .3
                    }
                },
                (0.0, 0.0),
            );
            for (matrix, value) in [
                (&mut hessian, entry),
                (&mut hessian_u, entry_u),
                (&mut hessian_v, entry_v),
                (&mut hessian_uv, entry_uv),
            ] {
                matrix[[a, b]] = value;
                matrix[[b, a]] = value;
            }
        }
    }

    let (states, specs) = ([state], [spec]);
    let evaluation = family.evaluate(&states).expect("family evaluation");
    let [BlockWorkingSet::ExactNewton { gradient, hessian: information }] =
        &evaluation.blockworking_sets[..]
    else {
        panic!("CTN publishes one exact-Newton block");
    };
    let joint = family
        .exact_newton_joint_gradient_evaluation(&states, &specs)
        .expect("joint gradient evaluation")
        .expect("joint gradient present");
    let workspace = family
        .exact_newton_joint_hessian_workspace(&states, &specs)
        .expect("Hessian workspace")
        .expect("Hessian workspace present");

    let assert_close = |label: &str, got: f64, want: f64| {
        let tolerance = 1.0e-11 * got.abs().max(want.abs()).max(1.0);
        assert!(
            (got - want).abs() <= tolerance,
            "{label}: {got:+.17e} against the exact {want:+.17e}"
        );
    };
    let assert_vector = |label: &str, got: &Array1<f64>, want: &Array1<f64>| {
        assert_eq!(got.len(), want.len(), "{label}");
        for (a, (&got, &want)) in got.iter().zip(want).enumerate() {
            assert_close(&format!("{label}[{a}]"), got, want);
        }
    };
    let assert_matrix = |label: &str, got: &Array2<f64>, want: &Array2<f64>| {
        assert_eq!(got.dim(), want.dim(), "{label}");
        for ((index, &got), &want) in got.indexed_iter().zip(want) {
            assert_close(&format!("{label}{index:?}"), got, want);
        }
    };

    let normal_constant =
        0.5 * (2.0 * std::f64::consts::PI).ln() * family.weights.iter().sum::<f64>();
    let coefficients: Vec<f64> = beta.to_vec();
    let value = -scop_negative_log_likelihood(&family, cov, &coefficients) - normal_constant;
    for (label, got) in [
        ("evaluate", evaluation.log_likelihood),
        ("joint gradient", joint.log_likelihood),
        (
            "log-likelihood only",
            family.log_likelihood_only(&states).expect("log-likelihood"),
        ),
        (
            "workspace",
            workspace
                .joint_log_likelihood_evaluation()
                .expect("workspace log-likelihood")
                .expect("workspace log-likelihood present"),
        ),
    ] {
        assert_close(label, got, value);
    }
    // The published gradient is the log-likelihood's, `−∇f`.
    assert_vector("gradient", gradient, &-&score);
    assert_vector("joint gradient", &joint.gradient, &-&score);
    assert_matrix("information", &information.to_dense(), &hessian);

    let present = |result: Result<Option<Array2<f64>>, String>| {
        result.expect("workspace matrix").expect("workspace matrix present")
    };
    assert_matrix("H", &present(workspace.hessian_dense()), &hessian);
    assert_matrix("dH[u]", &present(workspace.directional_derivative(&u)), &hessian_u);
    assert_matrix(
        "d2H[u,v]",
        &present(workspace.second_directional_derivative(&u, &v)),
        &hessian_uv,
    );
    let present = |result: Result<Option<Array1<f64>>, String>| {
        result.expect("workspace vector").expect("workspace vector present")
    };
    assert_vector("H v", &present(workspace.hessian_matvec(&v)), &hessian.dot(&v));
    assert_vector(
        "diag H",
        &present(workspace.hessian_diagonal()),
        &hessian.diag().to_owned(),
    );

    // The outer engine's projected traces, `tr(Fᵀ M F)`.
    let columns = |vectors: &[&Array1<f64>]| {
        Array2::from_shape_fn((p_total, vectors.len()), |(i, j)| vectors[j][i])
    };
    let probes: Vec<Array1<f64>> = (0..3).map(|k| toy_probe_vector(p_total, 7_100 + k)).collect();
    let factor = columns(&probes.iter().collect::<Vec<_>>());
    let trace = |matrix: &Array2<f64>| (&factor * &matrix.dot(&factor)).sum();
    assert_vector(
        "tr F'dH F",
        &present(workspace.projected_directional_derivative_traces(&factor, &columns(&[&u, &v]))),
        &array![trace(&hessian_u), trace(&hessian_v)],
    );
    assert_vector(
        "tr F'(dH[u] + d2H[u,v]) F",
        &present(workspace.projected_second_correction_traces(
            &factor,
            &columns(&[&u]),
            &columns(&[&u, &v]),
            &[(0, 1)],
        )),
        &array![trace(&hessian_u) + trace(&hessian_uv)],
    );
    // Every compared channel has to carry curvature, or the comparison is vacuous.
    let peak = |matrix: &Array2<f64>| matrix.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
    for (label, matrix) in [
        ("information", &hessian),
        ("dH[u]", &hessian_u),
        ("d2H[u,v]", &hessian_uv),
    ] {
        assert!(
            peak(matrix) > 1.0e-4,
            "the exact {label} carries no curvature ({:.3e})",
            peak(matrix)
        );
    }
    assert!(
        score.iter().any(|value| value.abs() > 1.0e-4),
        "the exact score is flat: {score:?}"
    );
}

/// gam#2600, the defect this issue turned out to be: the CTN inner objective
/// must be COERCIVE — it must go to `+∞` in every direction of `β`, so that a
/// minimizer exists at all.
///
/// The direction that failed is the escape ray: raise the unpenalized location
/// column to `κ·c` and contract the shape to `α/κ`. Under the old
/// endpoint-renormalized density `φ(h)h' / [Φ(h_hi) − Φ(h_lo)]` the three
/// transformed quantities `h`, `h_lo`, `h_hi` move together, the conditional law
/// converges to a truncated exponential in the normalized shape coordinate, and
/// the objective converges to a FINITE limit from above — measured on the wine
/// fixture as `141.0858 → 141.0604164` over `c ∈ [1, ∞)`, monotone and never
/// stationary. Every solver-side hypothesis on that issue was a symptom of an
/// inner problem whose infimum was simply not attained.
///
/// Under the most-likely-transformation density `φ(h)h'` the same ray costs
/// `½Σh² ~ ½nκ²c²` from the Gaussian kernel AND `n log κ` from the `−log h'`
/// barrier, so it diverges quadratically. The assertion carries no tuned
/// constant: it is monotonicity plus divergence past an arbitrary large bound.
#[test]
pub(crate) fn ctn_penalized_objective_is_coercive_in_the_location_column_2600() {
    let response = skewed_response(64);
    let n = response.len();
    let family = intercept_only_family(&response);
    let p_resp = family.p_resp();
    let p_shape = p_resp - 1;
    let affine = affine_shape_direction(
        family.basis.knots.view(),
        family.response_degree(),
        p_shape,
    )
    .expect("affine shape direction");
    let rho = family
        .penalty_scale_log_lambdas()
        .expect("data-scaled smoothing seed");
    let dense: Vec<Array2<f64>> = family
        .tensor_penalties
        .iter()
        .map(|penalty| penalty.to_dense())
        .collect();

    // The ray. `c` and the shape scale are read off the fixture rather than
    // chosen: `c` is one response standard deviation on the latent scale and the
    // shape is the affine transformation that standardizes the response, which
    // is where an honest fit sits.
    let mean = response.sum() / n as f64;
    let variance = response.iter().map(|y| (y - mean) * (y - mean)).sum::<f64>() / n as f64;
    let base_slope = 1.0 / variance.sqrt();
    let penalized_objective = |kappa: f64| -> f64 {
        let mut beta = Array1::<f64>::zeros(p_resp);
        for k in 0..p_shape {
            beta[k + 1] = (base_slope / kappa) * affine[k];
        }
        beta[0] = kappa;
        let quantities = family
            .row_quantities(&beta)
            .expect("row quantities on the escape ray");
        let penalty: f64 = dense
            .iter()
            .enumerate()
            .map(|(index, matrix)| 0.5 * rho[index].exp() * beta.dot(&matrix.dot(&beta)))
            .sum();
        -quantities.log_likelihood + penalty
    };

    let mut previous = penalized_objective(1.0);
    let base = previous;
    let mut kappa = 2.0;
    // 2^1 … 2^20: `h` reaches ~1e6, which is the family's own
    // `TRANSFORMATION_NORMAL_H_ABS_MAX` domain bound, so this walks the ray as
    // far as the model admits it.
    for _ in 0..19 {
        let objective = penalized_objective(kappa);
        assert!(
            objective > previous,
            "the objective must rise along the escape ray, but at κ={kappa} it fell \
             {previous:.9} → {objective:.9}; under the endpoint-renormalized density it \
             FELL monotonically to a finite limit, which is why the inner solve had no mode"
        );
        previous = objective;
        kappa *= 2.0;
    }
    // Divergence, not merely monotonicity: a monotone sequence can still be
    // bounded, and a bounded one is exactly the defect. `1e6` is an arbitrary
    // large bound, not a threshold — the true growth here is ~½n κ² ≈ 3e13.
    assert!(
        previous > base + 1.0e6,
        "the objective is bounded along the escape ray: {base:.6e} → {previous:.6e}. \
         A bounded ray means the infimum is not attained and no inner mode exists."
    );
}

/// gam#2600: the CTN negative log-likelihood is CONVEX in the coefficients, so
/// its observed information is positive semidefinite everywhere on the feasible
/// set — the property that makes a most-likely-transformation model well posed
/// (Hothorn–Möst–Bühlmann 2018). `−log φ(h) = ½h²` is a convex quadratic in `β`
/// because `h` is linear in `β`, and `−log h'` is convex because `h'` is linear
/// in `β`; the exact Hessian is `Σ w (∇h ∇hᵀ + ∇h' ∇h'ᵀ / h'²)`, a sum of two
/// Gram matrices.
///
/// The endpoint renormalizer broke exactly this: `log Z = log[Φ(u) − Φ(l)]` is
/// CONCAVE in `(l, u)` by Prékopa, so `−log Z` contributed a concave term and
/// the assembled information was indefinite. `resolvable_negative_curvature=true`
/// on every terminal cycle of every refusal recorded on that issue was that
/// indefiniteness.
#[test]
pub(crate) fn ctn_observed_information_is_positive_semidefinite_2600() {
    let psi = array![0.15, -0.10];
    let (family, _, state, _) = toy_family_and_derivatives(&psi);
    let p_total = state.beta.len();
    // The base point, plus perturbations along the escape ray and along random
    // feasible directions — the ray first, because that is the direction whose
    // curvature the renormalizer flipped.
    let mut points = vec![state.beta.clone()];
    for kappa in [4.0_f64, 64.0] {
        let mut beta = state.beta.clone();
        for (index, value) in beta.iter_mut().enumerate() {
            if index < family.p_cov() {
                *value *= kappa;
            } else {
                *value /= kappa;
            }
        }
        points.push(beta);
    }
    for seed in 0..6_u64 {
        let mut beta = state.beta.clone();
        let probe = toy_probe_vector(p_total, 4_000 + seed);
        for (value, step) in beta.iter_mut().zip(probe.iter()) {
            *value += 0.15 * step;
        }
        points.push(beta);
    }

    let mut checked = 0usize;
    for beta in points {
        let Ok(quantities) = family.row_quantities(&beta) else {
            // A perturbation that leaves the monotonicity cone is not a
            // counter-example to convexity ON the feasible set; skip it.
            continue;
        };
        let hessian = family.hessian(&quantities);
        let (eigenvalues, _) =
            gam_linalg::faer_ndarray::strict_symmetric_eigh(&hessian, gam_linalg::roundoff::SymmetricAssembly::Mirrored, faer::Side::Lower)
                .expect("symmetric eigendecomposition of the observed information");
        let largest = eigenvalues.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        // The only admissible negative eigenvalue is backward error of the
        // eigensolver itself, which is `O(ε·‖H‖)`.
        assert!(
            smallest >= -1.0e-9 * largest.max(1.0),
            "the observed information is indefinite: λ_min={smallest:.6e} against \
             λ_max={largest:.6e}. The CTN negative log-likelihood is a sum of two Gram \
             matrices and cannot have negative curvature; a concave term has been \
             reintroduced into it."
        );
        checked += 1;
    }
    assert!(
        checked >= 5,
        "only {checked} of the probe points were feasible; the assertion above is then \
         close to vacuous"
    );
}

/// gam#2600 null recovery: at ANY smoothing strength the CTN penalized objective
/// must prefer a non-degenerate transformation to the constant map.
///
/// This is the behavioural half of
/// [`ctn_shape_penalties_annihilate_the_affine_transformation_2600`], and it is
/// the property that actually failed. Because every shape penalty now vanishes
/// on the affine direction, the penalized objective restricted to the affine ray
/// `α = t · v` is the pure likelihood, and the likelihood diverges as `t → 0`
/// (`log h' → −∞`), so no smoothing strength can buy the collapse. Before the
/// fix the order-1 roughness and the shape ridge both grew like `t²` on that
/// ray, so at `λ ≈ 1370` on the wine arm collapsing was better by
/// `Δobj = +9.987e5` and the fit walked to a constant transformation.
///
/// The assertion is comparative and carries no tuned threshold: the collapsed
/// point must simply score worse than the standardizing affine transformation
/// under a smoothing strength `e^10 ≈ 2.2e4` times the data-scaled seed.
#[test]
pub(crate) fn ctn_penalized_objective_never_prefers_the_constant_transformation_2600() {
    let response = skewed_response(64);
    let n = response.len();
    let family = intercept_only_family(&response);
    let p_resp = family.p_resp();
    let p_shape = p_resp - 1;
    let affine = affine_shape_direction(
        family.basis.knots.view(),
        family.response_degree(),
        p_shape,
    )
    .expect("affine shape direction");
    // Ten e-folds above the data-scaled seed: far past the strength at which the
    // wine arm collapsed.
    let rho = family
        .penalty_scale_log_lambdas()
        .expect("data-scaled smoothing seed")
        .mapv(|value| value + 10.0);
    let dense: Vec<Array2<f64>> = family
        .tensor_penalties
        .iter()
        .map(|penalty| penalty.to_dense())
        .collect();

    // The standardizing affine transformation `h ≈ (y − ȳ)/sd(y)`, and the same
    // transformation scaled down by a millionfold, which is the collapse.
    let mean = response.sum() / n as f64;
    let variance = response.iter().map(|y| (y - mean) * (y - mean)).sum::<f64>() / n as f64;
    let reference_slope = 1.0 / variance.sqrt();
    let penalized_objective = |slope: f64| -> (f64, f64) {
        let mut beta = Array1::<f64>::zeros(p_resp);
        for k in 0..p_shape {
            beta[k + 1] = slope * affine[k];
        }
        let mut shape_mean = 0.0;
        for i in 0..n {
            for k in 0..p_shape {
                shape_mean += beta[k + 1] * family.basis.value[[i, k + 1]];
            }
        }
        beta[0] = -shape_mean / n as f64;
        let quantities = family
            .row_quantities(&beta)
            .expect("row quantities on the affine ray");
        let penalty: f64 = dense
            .iter()
            .enumerate()
            .map(|(index, matrix)| 0.5 * rho[index].exp() * beta.dot(&matrix.dot(&beta)))
            .sum();
        (-quantities.log_likelihood + penalty, penalty)
    };

    let (reference_objective, reference_penalty) = penalized_objective(reference_slope);
    let (collapsed_objective, collapsed_penalty) = penalized_objective(reference_slope * 1.0e-6);
    assert!(
        collapsed_objective > reference_objective,
        "the penalized objective prefers the collapsed transformation: \
         collapsed {collapsed_objective:.6e} <= affine {reference_objective:.6e} \
         (penalties {collapsed_penalty:.6e} vs {reference_penalty:.6e})"
    );
    // Both points sit on the affine ray, so the penalty must not be what decides
    // the comparison above. It is zero there in exact arithmetic, but it is
    // EVALUATED as a cancelling quadratic form at coefficient scale
    // `λ‖β‖²` — with `λ ≈ 3e7` here that carries an `ε/|Δ|` floor of order
    // `1e-7`, so requiring it below machine epsilon of the objective would be
    // asserting against the arithmetic rather than against the model. Assert the
    // property that actually matters: the residual cannot flip the verdict.
    let margin = collapsed_objective - reference_objective;
    assert!(
        reference_penalty.abs() + collapsed_penalty.abs() < 0.5 * margin,
        "residual penalty on the affine ray ({reference_penalty:.6e} and \
         {collapsed_penalty:.6e}) is not negligible against the margin it must not \
         overturn ({margin:.6e})"
    );
}

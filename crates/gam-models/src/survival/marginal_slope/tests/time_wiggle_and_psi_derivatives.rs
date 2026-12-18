//! Time-wiggle and flex ψ-derivative tests for the survival marginal-slope family,
//! split out of `tests.rs` along that seam to keep it under the 10k-line gate.

use super::*;
use crate::survival::marginal_slope::test_support::skewed_latent_law;

#[test]
fn timewiggle_scorewarp_family_supports_second_order_exact_outer_path() {
    let score_runtime = test_deviation_runtime();
    let (time_wiggle_knots, time_wiggle_degree, time_wiggle_ncols) = standard_test_time_wiggle();
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![0.0]),
        weights: Arc::new(array![1.0]),
        z: Arc::new(array![0.0].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(Array2::zeros((1, 5))),
        design_exit: DesignMatrix::from(Array2::zeros((1, 5))),
        design_derivative_exit: DesignMatrix::from(Array2::ones((1, 5))),
        offset_entry: Arc::new(Array1::zeros(1)),
        offset_exit: Arc::new(Array1::zeros(1)),
        derivative_offset_exit: Arc::new(Array1::ones(1)),
        marginal_design: DesignMatrix::from(Array2::zeros((1, 0))),
        slope_layout: (DesignMatrix::from(Array2::zeros((1, 0)))).into(),
        score_warp: Some(score_runtime.clone()),
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: Some(time_wiggle_knots),
        time_wiggle_degree: Some(time_wiggle_degree),
        time_wiggle_ncols,
        intercept_warm_starts: None,
    };
    let specs = vec![
        dummy_blockspec(5),
        dummy_blockspec(0),
        dummy_blockspec(score_runtime.basis_dim()),
    ];
    assert_eq!(
        family.exact_outer_derivative_order(&specs, &BlockwiseFitOptions::default()),
        ExactOuterDerivativeOrder::Second
    );
}

#[test]
fn timewiggle_time_jacobian_nonzero_at_zero_beta_linearization() {
    // Regression: when `timewiggle(...)` disables the base time basis the
    // time block's coefficient slots are zero placeholder columns. The
    // identifiability canonicaliser linearises every block at β=0 by
    // calling `effective_jacobian_at` with `beta = &[]`. Previously the
    // timewiggle callback inferred block existence from the (empty)
    // coefficient slice, drove `beta_tw` empty, and returned an all-zero
    // time Jacobian — so the compiler reported "block 0 fully aliased:
    // structural residual Gram has no positive eigenspace". The true
    // derivative ∂q/∂β_tw[j] = B_j(h) at β=0 is the wiggle basis value and
    // is nonzero.
    let (knots, degree, p_tw) = standard_test_time_wiggle();
    assert!(p_tw > 0);
    let n = 3usize;
    // Base time basis disabled: p_base = 0, every column is a wiggle slot,
    // densified as zeros (the placeholder tail the workflow appends).
    let zeros = Array2::<f64>::zeros((n, p_tw));
    // Pilot coordinates in the interior of the knot span [0, 1].
    let offset_entry = array![0.2, 0.4, 0.6];
    let offset_exit = array![0.5, 0.7, 0.9];
    let jac_cb = TimeBlockJacobian::new(
        zeros.clone(),
        zeros.clone(),
        zeros,
        Some(TimeWiggleOrigin {
            knots: knots.clone(),
            degree,
            entry: offset_entry.clone(),
            exit: offset_exit.clone(),
            exit_rate: array![1.0, 0.5, 2.0],
        }),
    );
    let empty: Vec<f64> = Vec::new();
    let state = crate::custom_family::FamilyLinearizationState {
        beta: &empty,
        family_scalars: None,
        probit_frailty_scale: 1.0,
    };
    let jac = crate::custom_family::BlockEffectiveJacobian::effective_jacobian_at(&jac_cb, &state)
        .expect("timewiggle time jacobian at beta=0");
    assert_eq!(jac.dim(), (3 * n, p_tw));

    // The q0 and q1 rows are the wiggle basis at the pilot coordinates and the
    // rate rows its derivative times the coordinate's rate (c_i = 1 at β_g = 0),
    // not the broken all-zero placeholder.
    let basis = |at: &Array1<f64>, order: usize| {
        monotone_wiggle_basis_with_derivative_order(at.view(), &knots, degree, order)
            .expect("wiggle basis")
    };
    let entry = basis(&offset_entry, 0);
    let exit = basis(&offset_exit, 0);
    let slope = basis(&offset_exit, 1);
    for i in 0..n {
        for j in 0..p_tw {
            for (channel, expected) in
                [entry[[i, j]], exit[[i, j]], slope[[i, j]] * [1.0, 0.5, 2.0][i]].into_iter().enumerate()
            {
                assert_close(
                    jac[[channel * n + i, j]],
                    expected,
                    1e-12,
                    &format!("channel {channel} wiggle col ({i},{j})"),
                );
            }
        }
    }
    // Away from β = 0 the rows belong to the family's composition; the block
    // does not guess them from its own coefficients.
    let moved = vec![0.1; p_tw];
    let state = crate::custom_family::FamilyLinearizationState { beta: &moved, ..state };
    assert!(
        crate::custom_family::BlockEffectiveJacobian::effective_jacobian_at(&jac_cb, &state).is_err(),
        "a moved wiggle needs the family's own rows"
    );
    // The time block must carry a positive structural eigenspace: its Gram
    // Jᵀ J is not the zero matrix.
    let gram = jac.t().dot(&jac);
    let trace: f64 = (0..p_tw).map(|j| gram[[j, j]]).sum();
    assert!(
        trace > 1e-6,
        "time block Gram is structurally zero (fully-aliased artifact): trace={trace}"
    );
}

#[test]
fn survival_marginal_slope_advertises_outer_hvp_at_large_psi_dim() {
    // `dummy_penalized_blockspec` materializes single-row designs, so the
    // family row count must be 1 to satisfy the HVP availability row guard
    // (`parameter_block_specs_match_rows`, added in 28a1c035f). The
    // "large psi dim" under test is the 32-column block below, not `n`.
    let n = 1usize;
    let family = make_block_psi_test_family(n);
    let specs = vec![
        dummy_penalized_blockspec(0, 0),
        dummy_penalized_blockspec(1, 31),
        dummy_penalized_blockspec(1, 1),
    ];
    let options = BlockwiseFitOptions {
        use_outer_hessian: true,
        ..BlockwiseFitOptions::default()
    };

    let (gradient, hessian) = custom_family_outer_derivatives(&family, &specs, &options);

    assert!(family.inner_coefficient_hessian_hvp_available(&specs));
    assert!(family.outer_hyper_hessian_hvp_available(&specs));
    assert_eq!(
        family.exact_outer_derivative_order(&specs, &options),
        ExactOuterDerivativeOrder::Second
    );
    assert_eq!(gradient, gam_problem::Derivative::Analytic);
    assert_eq!(hessian, gam_problem::DeclaredHessianForm::Either);
}

#[test]
fn exact_outer_row_work_gate_keeps_large_timewiggle_link_models_under_linear_flex_budget() {
    let link_runtime = test_link_deviation_runtime();
    let (time_wiggle_knots, time_wiggle_degree, time_wiggle_ncols) = standard_test_time_wiggle();
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 80,
        entry_at_origin: Arc::new(Array1::from_elem(80, false)),
        event: Arc::new(array![0.0]),
        weights: Arc::new(array![1.0]),
        z: Arc::new(array![0.0].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(Array2::zeros((1, 12))),
        design_exit: DesignMatrix::from(Array2::zeros((1, 12))),
        design_derivative_exit: DesignMatrix::from(Array2::ones((1, 12))),
        offset_entry: Arc::new(Array1::zeros(1)),
        offset_exit: Arc::new(Array1::zeros(1)),
        derivative_offset_exit: Arc::new(Array1::ones(1)),
        marginal_design: DesignMatrix::from(Array2::zeros((1, 20))),
        slope_layout: (DesignMatrix::from(Array2::zeros((1, 20)))).into(),
        score_warp: None,
        link_dev: Some(link_runtime.clone()),
        time_linear_constraints: None,
        time_wiggle_knots: Some(time_wiggle_knots),
        time_wiggle_degree: Some(time_wiggle_degree),
        time_wiggle_ncols,
        intercept_warm_starts: None,
    };
    let specs = vec![
        dummy_penalized_blockspec(12, 2),
        dummy_penalized_blockspec(20, 2),
        dummy_penalized_blockspec(link_runtime.basis_dim(), 2),
    ];
    assert_eq!(
        family.exact_outer_derivative_order(&specs, &BlockwiseFitOptions::default()),
        ExactOuterDerivativeOrder::Second
    );
}

#[test]
fn timewiggle_scorewarp_beta_hessian_directional_derivative_returns_finite_matrix() {
    let score_runtime = test_deviation_runtime();
    let marginal_design = array![[0.7, -0.2]];
    let marginal_beta = array![0.35, -0.1];
    let (time_wiggle_knots, time_wiggle_degree, time_wiggle_ncols) = standard_test_time_wiggle();
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![1.0]),
        weights: Arc::new(array![1.0]),
        z: Arc::new(array![0.15].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(array![[0.0, 0.0, 0.0, 0.0, 0.0]]),
        design_exit: DesignMatrix::from(array![[0.0, 0.0, 0.0, 0.0, 0.0]]),
        design_derivative_exit: DesignMatrix::from(array![[1.0, 0.0, 0.0, 0.0, 0.0]]),
        offset_entry: Arc::new(array![0.05]),
        offset_exit: Arc::new(array![0.15]),
        derivative_offset_exit: Arc::new(array![0.9]),
        marginal_design: DesignMatrix::from(marginal_design.clone()),
        slope_layout: (DesignMatrix::from(array![[1.0]])).into(),
        score_warp: Some(score_runtime.clone()),
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: Some(time_wiggle_knots),
        time_wiggle_degree: Some(time_wiggle_degree),
        time_wiggle_ncols,
        intercept_warm_starts: None,
    };
    let block_states = vec![
        ParameterBlockState {
            beta: array![0.0, 0.08, -0.03, 0.02, -0.01],
            eta: array![0.0],
        },
        ParameterBlockState {
            beta: marginal_beta.clone(),
            eta: marginal_design.dot(&marginal_beta),
        },
        ParameterBlockState {
            beta: array![0.2],
            eta: array![0.2],
        },
        ParameterBlockState {
            beta: Array1::zeros(score_runtime.basis_dim()),
            eta: Array1::zeros(1),
        },
    ];
    let slices = block_slices(&family, &block_states);
    let mut d_beta_flat = Array1::zeros(slices.total);
    d_beta_flat[slices.time.start] = 0.07;
    d_beta_flat[slices.time.start + 1] = -0.03;
    d_beta_flat[slices.marginal.start] = 0.05;
    d_beta_flat[slices.slope.start] = -0.04;
    if let Some(h_range) = slices.score_warp.as_ref() {
        d_beta_flat[h_range.start] = 0.02;
    }

    let directional = family
        .exact_newton_joint_hessian_directional_derivative(&block_states, &d_beta_flat)
        .expect("timewiggle flex beta-Hessian directional derivative should evaluate")
        .expect("directional derivative should exist");
    assert_eq!(directional.nrows(), slices.total);
    assert_eq!(directional.ncols(), slices.total);
    assert!(directional.iter().all(|value| value.is_finite()));
}

#[test]
fn timewiggle_scorewarp_beta_hessian_second_directional_derivative_returns_finite_matrix() {
    let score_runtime = test_deviation_runtime();
    let marginal_design = array![[0.7, -0.2]];
    let marginal_beta = array![0.35, -0.1];
    let (time_wiggle_knots, time_wiggle_degree, time_wiggle_ncols) = standard_test_time_wiggle();
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![1.0]),
        weights: Arc::new(array![1.0]),
        z: Arc::new(array![0.15].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(array![[0.0, 0.0, 0.0, 0.0, 0.0]]),
        design_exit: DesignMatrix::from(array![[0.0, 0.0, 0.0, 0.0, 0.0]]),
        design_derivative_exit: DesignMatrix::from(array![[1.0, 0.0, 0.0, 0.0, 0.0]]),
        offset_entry: Arc::new(array![0.05]),
        offset_exit: Arc::new(array![0.15]),
        derivative_offset_exit: Arc::new(array![0.9]),
        marginal_design: DesignMatrix::from(marginal_design.clone()),
        slope_layout: (DesignMatrix::from(array![[1.0]])).into(),
        score_warp: Some(score_runtime.clone()),
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: Some(time_wiggle_knots),
        time_wiggle_degree: Some(time_wiggle_degree),
        time_wiggle_ncols,
        intercept_warm_starts: None,
    };
    let block_states = vec![
        ParameterBlockState {
            beta: array![0.0, 0.08, -0.03, 0.02, -0.01],
            eta: array![0.0],
        },
        ParameterBlockState {
            beta: marginal_beta.clone(),
            eta: marginal_design.dot(&marginal_beta),
        },
        ParameterBlockState {
            beta: array![0.2],
            eta: array![0.2],
        },
        ParameterBlockState {
            beta: Array1::zeros(score_runtime.basis_dim()),
            eta: Array1::zeros(1),
        },
    ];
    let slices = block_slices(&family, &block_states);
    let mut d_beta_u = Array1::zeros(slices.total);
    let mut d_beta_v = Array1::zeros(slices.total);
    d_beta_u[slices.time.start] = 0.07;
    d_beta_u[slices.time.start + 1] = -0.03;
    d_beta_u[slices.marginal.start] = 0.05;
    d_beta_u[slices.slope.start] = -0.04;
    d_beta_v[slices.time.start + 2] = 0.06;
    d_beta_v[slices.marginal.start + 1] = -0.02;
    d_beta_v[slices.slope.start] = 0.03;
    if let Some(h_range) = slices.score_warp.as_ref() {
        d_beta_u[h_range.start] = 0.02;
        d_beta_v[h_range.start] = -0.01;
    }

    let second = family
        .exact_newton_joint_hessiansecond_directional_derivative(
            &block_states,
            &d_beta_u,
            &d_beta_v,
        )
        .expect("timewiggle flex beta-Hessian second directional derivative should evaluate")
        .expect("second directional derivative should exist");
    assert_eq!(second.nrows(), slices.total);
    assert_eq!(second.ncols(), slices.total);
    assert!(second.iter().all(|value| value.is_finite()));
}

/// The single-row time-wiggle fixture of the #2893 gates, with an optional score warp.
fn timewiggle_marginal_slope_family(score_warp: Option<DeviationRuntime>) -> SurvivalMarginalSlopeFamily {
    let (time_wiggle_knots, time_wiggle_degree, time_wiggle_ncols) = standard_test_time_wiggle();
    SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![1.0]),
        weights: Arc::new(array![1.0]),
        z: Arc::new(array![0.15].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(array![[0.4, 0.0, 0.0, 0.0, 0.0]]),
        design_exit: DesignMatrix::from(array![[0.7, 0.0, 0.0, 0.0, 0.0]]),
        design_derivative_exit: DesignMatrix::from(array![[1.0, 0.0, 0.0, 0.0, 0.0]]),
        offset_entry: Arc::new(array![0.05]),
        offset_exit: Arc::new(array![0.15]),
        derivative_offset_exit: Arc::new(array![0.9]),
        marginal_design: DesignMatrix::from(array![[0.7, -0.2]]),
        slope_layout: (DesignMatrix::from(array![[1.0]])).into(),
        score_warp,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: Some(time_wiggle_knots),
        time_wiggle_degree: Some(time_wiggle_degree),
        time_wiggle_ncols,
        intercept_warm_starts: None,
    }
}

/// Block states of a composition frame at a flat β: time (5), marginal (2), slope (1), then the
/// flexible blocks the family carries, with every `η` rebuilt from β.
fn composition_states(
    family: &SurvivalMarginalSlopeFamily,
    beta: &Array1<f64>,
) -> Vec<ParameterBlockState> {
    let marginal_beta = beta.slice(s![5..7]).to_owned();
    let mut states = vec![
        ParameterBlockState {
            beta: beta.slice(s![..5]).to_owned(),
            eta: array![0.0],
        },
        ParameterBlockState {
            eta: family.marginal_design.to_dense().dot(&marginal_beta),
            beta: marginal_beta,
        },
        ParameterBlockState {
            beta: beta.slice(s![7..8]).to_owned(),
            eta: array![beta[7]],
        },
    ];
    let mut start = 8;
    for width in flex_block_widths(family) {
        states.push(ParameterBlockState {
            beta: beta.slice(s![start..start + width]).to_owned(),
            eta: Array1::zeros(1),
        });
        start += width;
    }
    states
}

/// The widths of the score-warp and link-deviation blocks the family carries.
fn flex_block_widths(family: &SurvivalMarginalSlopeFamily) -> impl Iterator<Item = usize> + '_ {
    let deviation = |runtime: &DeviationRuntime| runtime.basis_dim();
    [
        family.score_warp.as_ref().map(deviation),
        family.link_dev.as_ref().map(deviation),
    ]
    .into_iter()
    .flatten()
}

/// A flat β for a composition frame, with small alternating coefficients in its flexible blocks.
fn composition_beta(family: &SurvivalMarginalSlopeFamily) -> Array1<f64> {
    let base = [0.0, 0.08, -0.03, 0.02, -0.01, 0.35, -0.1, 0.2];
    let total = base.len() + flex_block_widths(family).sum::<usize>();
    let flexible = (base.len()..total).map(|i| if i % 2 == 0 { 0.02 } else { -0.02 });
    base.into_iter().chain(flexible).collect()
}

/// `timewiggle_marginal_slope_family` with its slope varying along follow-up: the exit
/// channel keeps the family's own slope design, and the entry and exit-rate channels get
/// their own rows (gam#2767).
fn timewiggle_follow_up_slope_family() -> SurvivalMarginalSlopeFamily {
    let mut family = timewiggle_marginal_slope_family(None);
    let layout: SlopeLayout = DesignMatrix::from(array![[1.0]]).into();
    family.slope_layout = layout
        .with_follow_up(
            DesignMatrix::from(array![[0.6]]),
            DesignMatrix::from(array![[0.45]]),
        )
        .expect("a shared slope layout accepts a follow-up margin");
    family
}

/// On every composition frame, the joint gradient, the joint Hessian, `D_β H[v]` and
/// `D²_β H[u, v]` match Ridders differences of the object one order below (gam#2767, gam#2893), and
/// the all-axes sweeps and the blockwise working sets are the same derivatives.
#[test]
fn every_frame_beta_calculus_matches_finite_differences_2893() {
    let options = BlockwiseFitOptions::default();
    for frame in CompositionFrame::ALL {
        let family = frame.family();
        let row_kernel_frame = matches!(frame, CompositionFrame::RigidWithoutWiggle);
        assert_ne!(family.composed(), row_kernel_frame);
        let beta = composition_beta(&family);
        let states = composition_states(&family, &beta);
        let specs: Vec<_> = states
            .iter()
            .map(|state| dummy_blockspec(state.beta.len()))
            .collect();
        let u = Array1::from_shape_fn(beta.len(), |i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.45);
        let v = Array1::from_shape_fn(beta.len(), |i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5);
        let displaced =
            |direction: &Array1<f64>, t: f64| composition_states(&family, &(&beta + &(direction * t)));
        let gradient_at = |states: &[ParameterBlockState]| {
            family
                .exact_newton_joint_gradient_evaluation(states, &specs)
                .expect("joint gradient evaluation")
                .expect("survival marginal-slope publishes a joint gradient evaluation")
        };
        let hessian_at = |states: &[ParameterBlockState]| {
            family
                .exact_newton_joint_hessian(states)
                .expect("joint Hessian")
                .expect("survival marginal-slope publishes an explicit joint Hessian")
        };
        let drift_at = |states: &[ParameterBlockState]| {
            family
                .exact_newton_joint_hessian_directional_derivative(states, &v)
                .expect("D_beta H[v]")
                .expect("a composed frame publishes D_beta H")
        };
        let gate = |what: &str, analytic: &Array2<f64>, at: &dyn Fn(f64) -> Array2<f64>| {
            assert_matches_ridders_2893(&format!("{frame:?} {what}"), analytic, at);
        };
        let evaluation = gradient_at(&states);
        assert!(
            evaluation.log_likelihood.is_finite(),
            "{frame:?}: the fixture must sit inside the follow-up domain"
        );
        gate("g . v", &array![[evaluation.gradient.dot(&v)]], &|t| {
            array![[gradient_at(&displaced(&v, t)).log_likelihood]]
        });
        let hessian = hessian_at(&states);
        gate("H v", &hessian.dot(&v).insert_axis(Axis(1)), &|t| {
            (-gradient_at(&displaced(&v, t)).gradient).insert_axis(Axis(1))
        });
        let first = drift_at(&states);
        gate("D_beta H[v]", &first, &|t| hessian_at(&displaced(&v, t)));
        let second = family
            .exact_newton_joint_hessiansecond_directional_derivative(&states, &u, &v)
            .expect("D2_beta H[u, v]")
            .expect("a composed frame publishes D2_beta H");
        gate("D2_beta H[u, v]", &second, &|t| drift_at(&displaced(&u, t)));

        let composition = family.row_composition(&states).expect("row composition");
        let sweeps = [
            ("D_beta H", composition.sweep(&[], &options), &first),
            (
                "D2_beta H[u]",
                composition.sweep(&[JointAxis::Coefficients(&u)], &options),
                &second,
            ),
        ];
        for (what, swept, single) in sweeps {
            assert!(
                single.row(7).iter().any(|value| value.abs() > 1e-8),
                "{frame:?}: {what} must carry a slope row for this gate to grade the slope crosses"
            );
            let along_v = swept
                .expect("sweep")
                .expect("a sweep over the coefficient axes")
                .iter()
                .zip(&v)
                .fold(Array2::zeros(single.dim()), |sum, (axis, &weight)| sum + axis * weight);
            let gap = rel_diff_array2_survival(&along_v, single);
            assert!(gap < 1e-10, "{frame:?}: {what} sweep vs its value along v: gap {gap:e}");
        }
        assert_blockwise_matches_joint_principal_blocks(&family, &states);
    }
}

/// gam#2893: the joint third information derivative `D³H[u, v, e_a]`, served by the
/// Jeffreys hook through the row composition, matches a Ridders-certified central difference of the ζ
/// sweep `{D²H[v, e_a]}` along `u` on every coefficient axis, and it is symmetric under swapping its
/// third axis with a free axis. Every ζ frame is graded: the rigid program's closed-form fifth derivatives beside a
/// time-constant and a follow-up-varying slope, and the FLEX base with a score warp, alone and beside
/// a link deviation.
#[test]
fn timewiggle_joint_third_information_matches_differenced_second_directional_2893() {
    for frame in CompositionFrame::ALL {
        let family = frame.family();
        let beta = composition_beta(&family);
        let states = composition_states(&family, &beta);
        let specs: Vec<_> = states
            .iter()
            .map(|state| dummy_blockspec(state.beta.len()))
            .collect();
        let u = Array1::from_shape_fn(beta.len(), |i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.45);
        let v = Array1::from_shape_fn(beta.len(), |i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5);
        let axes = family
            .jeffreys_third_information_derivative()
            .expect("every composition frame exposes its third information derivative")
            .third_directional_all_axes(&states, &specs, &u, &v)
            .expect("third information derivative")
            .expect("a composed frame publishes the third information derivative");
        assert_eq!(axes.len(), beta.len());
        let scale = axes
            .iter()
            .flat_map(|matrix| matrix.iter())
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            scale > 1e-8,
            "{frame:?}: the joint third information derivative must be nonzero on this fixture"
        );
        for c in 0..beta.len() {
            for a in 0..beta.len() {
                for b in 0..beta.len() {
                    let gap = (axes[c][[a, b]] - axes[a][[c, b]]).abs();
                    assert!(
                        gap <= 1e-9 * scale,
                        "{frame:?}: D3H[u, v, e_{c}][{a}, {b}] vs D3H[u, v, e_{a}][{c}, {b}]: gap \
                         {gap:e}, scale {scale:e}"
                    );
                }
            }
        }
        // Mixed partials commute: `D³H[u, v, e_a] = D_u D²H[v, e_a]`. One Ridders ladder along u of
        // the ζ `{D²H[v, e_a]}` sweep grades every axis in four displaced passes instead of four per
        // axis; timewiggle_all_axes_second_directional_derivative_matches_single_axis_2893 grades
        // that sweep against the single-direction routine.
        assert_all_match_ridders_2893(&format!("{frame:?} D3H[u, v, e_a]"), &axes, &|t| {
            family
                .row_composition(&composition_states(&family, &(&beta + &(&u * t))))
                .and_then(|composition| composition.sweep(&[JointAxis::Coefficients(&v)], &BlockwiseFitOptions::default()))
                .expect("displaced D2_beta H[v, e_a] sweep")
                .expect("a sweep over the coefficient axes")
        });
    }
}

/// The outer Hessian's correction traces, read off one fixed matrix per row, are the traces of the
/// matrices `D_βH[uᵢ] + D²_βH[d_a, d_b]` they stand for, on every composition frame and for more
/// pairs than one pass carries.
#[test]
fn second_correction_traces_match_the_formed_matrices() {
    let options = BlockwiseFitOptions::default();
    for frame in CompositionFrame::ALL {
        let family = frame.family();
        let beta = composition_beta(&family);
        let states = composition_states(&family, &beta);
        let composition = family.row_composition(&states).expect("row composition");
        let p = beta.len();
        let wave = |scale: f64, i: usize, j: usize| (scale * (3 * i + 5 * j + 1) as f64).sin();
        let factor = Array2::from_shape_fn((p, 3), |(i, j)| wave(0.7, i, j));
        let directions = Array2::from_shape_fn((p, 4), |(i, j)| 0.5 * wave(1.1, i, j));
        let pairs: Vec<(usize, usize)> = (0..4).flat_map(|b| (0..=b).map(move |a| (a, b))).collect();
        let modes = Array2::from_shape_fn((p, pairs.len()), |(i, j)| 0.3 * wave(1.9, i, j));
        let traces = composition
            .second_correction_traces(&factor, &modes, &directions, &pairs, &options)
            .expect("second correction traces");
        for (i, &(a, b)) in pairs.iter().enumerate() {
            let [mode, x, y] =
                [modes.column(i), directions.column(a), directions.column(b)].map(|v| v.to_owned());
            let first = composition
                .axis_terms(JointAxis::Coefficients(&mode), &options)
                .expect("D_beta H")
                .expect("a coefficient axis moves the rows");
            let second = composition
                .pair_terms([&x, &y].map(JointAxis::Coefficients), &options)
                .expect("D2_beta H")
                .expect("a pair of coefficient axes moves the rows");
            let formed = [&first.2, &second.2].map(|h| factor.t().dot(h).dot(&factor).diag().sum());
            let scale = formed[0].abs() + formed[1].abs();
            let gap = (traces[i] - formed[0] - formed[1]).abs();
            assert!(
                gap <= 1e-10 * scale,
                "{frame:?}, pair ({a}, {b}): trace {}, formed {formed:?}, gap {gap:e}",
                traces[i]
            );
        }
    }
}

/// The frames the row composition serves, one row each: the rigid program beside a time wiggle,
/// with a time-constant slope, a follow-up-varying slope and a declared latent law, and without a
/// wiggle; and the flexible program with a score warp, and with a score warp and a link deviation,
/// beside a time wiggle and without one.
#[derive(Clone, Copy, Debug)]
enum CompositionFrame {
    Rigid,
    RigidWithoutWiggle,
    RigidFollowUpSlope,
    RigidAnchored,
    ScoreWarp,
    EveryFlexBlock,
    EveryFlexBlockWithoutWiggle,
}

impl CompositionFrame {
    const ALL: [Self; 7] = [
        Self::Rigid,
        Self::RigidWithoutWiggle,
        Self::RigidFollowUpSlope,
        Self::RigidAnchored,
        Self::ScoreWarp,
        Self::EveryFlexBlock,
        Self::EveryFlexBlockWithoutWiggle,
    ];

    /// The frame's family.
    fn family(self) -> SurvivalMarginalSlopeFamily {
        let warp = match self {
            Self::Rigid
            | Self::RigidWithoutWiggle
            | Self::RigidFollowUpSlope
            | Self::RigidAnchored => None,
            _ => Some(test_deviation_runtime()),
        };
        let mut family = timewiggle_marginal_slope_family(warp);
        match self {
            Self::Rigid | Self::RigidWithoutWiggle | Self::ScoreWarp => {}
            Self::RigidFollowUpSlope => family = timewiggle_follow_up_slope_family(),
            Self::RigidAnchored => family.latent_law = Some(skewed_latent_law(family.n)),
            Self::EveryFlexBlock | Self::EveryFlexBlockWithoutWiggle => {
                family.link_dev = Some(test_link_deviation_runtime());
            }
        }
        if matches!(self, Self::RigidWithoutWiggle | Self::EveryFlexBlockWithoutWiggle) {
            family.time_wiggle_knots = None;
            family.time_wiggle_degree = None;
            family.time_wiggle_ncols = 0;
        }
        family
    }

    /// The design ψ axes of `timewiggle_design_psi_blocks` this frame serves. The follow-up-varying
    /// slope records no time margin, so its slope ψ is refused and only the marginal ψ is graded.
    fn psi_axes(self) -> std::ops::Range<usize> {
        match self {
            Self::RigidFollowUpSlope => 0..1,
            _ => 0..2,
        }
    }

    /// The design ψ pairs this frame serves.
    fn psi_pairs(self) -> &'static [(usize, usize)] {
        match self {
            Self::RigidFollowUpSlope => &[(0, 0)],
            _ => &[(0, 0), (0, 1), (1, 1)],
        }
    }
}

/// Two design ψ axes for `timewiggle_marginal_slope_family`: a marginal length scale, then a
/// slope length scale, each with its diagonal second design derivative.
fn timewiggle_design_psi_blocks() -> Vec<Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>>
{
    timewiggle_design_psi_blocks_at([0.0, 0.0])
}

/// The first and second design derivatives `(X_ψ, X_ψψ)` of the marginal and the slope design ψ
/// axis of the #2893 gates.
fn timewiggle_design_psi_rows() -> [(Array2<f64>, Array2<f64>); 2] {
    [
        (array![[0.3, -0.25]], array![[0.12, 0.07]]),
        (array![[0.4]], array![[-0.15]]),
    ]
}

/// `timewiggle_design_psi_blocks` at the design ψ `t = [marginal, slope]`: each axis's first
/// design derivative moves to `X_ψ + ψ·X_ψψ`.
fn timewiggle_design_psi_blocks_at(
    t: [f64; 2],
) -> Vec<Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>> {
    let axis = |(x_psi, x_psi_psi): (Array2<f64>, Array2<f64>), t: f64| {
        let width = x_psi.ncols();
        crate::custom_family::CustomFamilyBlockPsiDerivative::new(
            None,
            &x_psi + &(&x_psi_psi * t),
            Array2::zeros((width, width)),
            None,
            Some(vec![x_psi_psi]),
            None,
            None,
        )
    };
    let [marginal, slope] = timewiggle_design_psi_rows();
    vec![
        Vec::new(),
        vec![axis(marginal, t[0])],
        vec![axis(slope, t[1])],
        Vec::new(),
    ]
}

/// The family of `frame` with its marginal and slope designs moved to the design ψ
/// `t = [marginal, slope]` of `timewiggle_design_psi_blocks_at`, `X(ψ) = X + ψ·X_ψ + ½ψ²·X_ψψ`, and
/// its block states at `beta` with every `η` rebuilt from the moved designs. Only a nonzero slope ψ
/// replaces the slope layout, so a follow-up-varying layout keeps its channels.
fn timewiggle_design_psi_displaced(
    frame: CompositionFrame,
    t: [f64; 2],
    beta: &Array1<f64>,
) -> (SurvivalMarginalSlopeFamily, Vec<ParameterBlockState>) {
    let moved = |design: Array2<f64>, (x_psi, x_psi_psi): (Array2<f64>, Array2<f64>), t: f64| {
        design + &(&x_psi * t) + &(&x_psi_psi * (0.5 * t * t))
    };
    let [marginal_rows, slope_rows] = timewiggle_design_psi_rows();
    let mut family = frame.family();
    let marginal = moved(family.marginal_design.to_dense(), marginal_rows, t[0]);
    family.marginal_design = DesignMatrix::from(marginal);
    if t[1] != 0.0 {
        let slope = moved(
            family.slope_layout.coefficient_design().to_dense(),
            slope_rows,
            t[1],
        );
        family.slope_layout = DesignMatrix::from(slope).into();
    }
    let mut states = composition_states(&family, beta);
    states[2].eta = family
        .slope_layout
        .coefficient_design()
        .to_dense()
        .dot(&states[2].beta);
    (family, states)
}

/// The family of `frame` on the Gompertz–Makeham chart of the #3061 gates with baseline
/// coordinate `axis` displaced by `t`: the chart is re-derived from the displaced coordinate and
/// the entry, exit and exit-derivative offsets are the displaced chart's own, so `t` moves exactly
/// what the coordinate owns.
fn timewiggle_baseline_family_at(
    frame: CompositionFrame,
    axis: usize,
    t: f64,
) -> SurvivalMarginalSlopeFamily {
    let config = crate::survival::construction::SurvivalBaselineConfig {
        target: crate::survival::construction::SurvivalBaselineTarget::GompertzMakeham,
        scale: None,
        shape: Some(0.08),
        rate: Some(0.22),
        makeham: Some(0.04),
    };
    let mut theta = crate::survival::construction::survival_baseline_theta_from_config(&config)
        .expect("baseline theta")
        .expect("Gompertz-Makeham carries a baseline chart");
    theta[axis] += t;
    let config =
        crate::survival::construction::survival_baseline_config_from_theta(config.target, &theta)
            .expect("the displaced baseline coordinate stays in the chart's domain");
    let geometry = Arc::new(
        crate::survival::construction::build_survival_marginal_slope_baseline_geometry(
            &array![0.25],
            &array![1.0],
            &config,
        )
        .expect("build baseline geometry")
        .expect("Gompertz-Makeham has a nonlinear baseline chart"),
    );
    let mut family = frame.family();
    family.offset_entry = Arc::new(geometry.offset_entry.clone());
    family.offset_exit = Arc::new(geometry.offset_exit.clone());
    family.derivative_offset_exit = Arc::new(geometry.derivative_offset_exit.clone());
    family.family_hyper = SurvivalMarginalSlopeFamilyHyperState::new(Some(geometry), None)
        .expect("install baseline family coordinates");
    family
}

/// gam#3061: on every composition frame, the baseline-chart terms `∂_θ ℓ̄`, `∂_θ ∇_β ℓ̄` and
/// `∂_θ H`, served through the row composition, and the `{D_β_a ∂_θ H}` sweep match Ridders
/// differences of the joint objective, gradient, Hessian and `D_β H[e_a]` along every coordinate
/// of a Gompertz–Makeham chart. The chart moves `h₀`, `h₁` and `∂h₁` under the wiggle, so the
/// warp's own response to the moved offsets is part of every graded object.
#[test]
fn timewiggle_baseline_psi_terms_match_finite_difference_3061() {
    let options = BlockwiseFitOptions::default();
    for frame in CompositionFrame::ALL {
        let base = timewiggle_baseline_family_at(frame, 0, 0.0);
        let beta = composition_beta(&base);
        let states = composition_states(&base, &beta);
        let total = beta.len();
        let specs: Vec<_> = states
            .iter()
            .map(|state| dummy_blockspec(state.beta.len()))
            .collect();
        let theta_len = base
            .rigid_baseline_geometry()
            .expect("the fixture installs a baseline chart")
            .theta
            .len();
        for axis in 0..theta_len {
            let label = format!("{frame:?} θ {axis}");
            let joint_at = |t: f64| {
                let family = timewiggle_baseline_family_at(frame, axis, t);
                let displaced = composition_states(&family, &beta);
                let evaluation = family
                    .exact_newton_joint_gradient_evaluation(&displaced, &specs)
                    .expect("joint gradient evaluation")
                    .expect("survival marginal-slope publishes a joint gradient evaluation");
                let hessian = family
                    .exact_newton_joint_hessian(&displaced)
                    .expect("joint hessian")
                    .expect("survival marginal-slope publishes an explicit joint hessian");
                (-evaluation.log_likelihood, -evaluation.gradient, hessian)
            };
            let terms = base
                .psi_workspace_at(&states, &[], &options)
                .first_order_terms(axis)
                .expect("baseline θ terms")
                .expect("a nonlinear baseline chart publishes θ terms");
            assert_matches_ridders_2893(
                &format!("{label} objective"),
                &Array2::from_elem((1, 1), terms.objective_psi),
                &|t| Array2::from_elem((1, 1), joint_at(t).0),
            );
            assert_matches_ridders_2893(
                &format!("{label} score"),
                &terms.score_psi.clone().insert_axis(Axis(1)),
                &|t| joint_at(t).1.insert_axis(Axis(1)),
            );
            assert_matches_ridders_2893(&format!("{label} Hessian"), &terms.hessian_psi, &|t| {
                joint_at(t).2
            });
            let swept = base
                .psi_workspace_at(&states, &[], &options)
                .hessian_drifts(axis)
                .expect("baseline Hessian sweep")
                .expect("a composed frame publishes the baseline Hessian sweep");
            assert_all_match_ridders_2893(&format!("{label} sweep"), &swept, &|t| {
                let family = timewiggle_baseline_family_at(frame, axis, t);
                let displaced = composition_states(&family, &beta);
                (0..total)
                    .map(|index| {
                        let mut direction = Array1::<f64>::zeros(total);
                        direction[index] = 1.0;
                        family
                            .exact_newton_joint_hessian_directional_derivative(
                                &displaced, &direction,
                            )
                            .expect("displaced D_beta H[e_a]")
                            .expect("a composed frame publishes D_beta H")
                    })
                    .collect()
            });
        }
    }
}

/// gam#3061: on every composition frame, the baseline-chart third information derivatives an
/// armed Jeffreys outer Hessian reads, `{D_β_a D_β ∂_θ H[v]}` and `{D_β_a ∂²_θθ' H}`, served
/// through the row composition, match Ridders differences of the ζ `D²_β H[v, e_a]` sweep and the
/// `{D_β_a ∂_θ H}` sweep along every coordinate of a Gompertz–Makeham chart.
#[test]
fn timewiggle_baseline_psi_third_information_matches_finite_difference_3061() {
    let options = BlockwiseFitOptions::default();
    for frame in CompositionFrame::ALL {
        let base = timewiggle_baseline_family_at(frame, 0, 0.0);
        let beta = composition_beta(&base);
        let states = composition_states(&base, &beta);
        let v = Array1::from_shape_fn(beta.len(), |i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5);
        let theta_len = base
            .rigid_baseline_geometry()
            .expect("the fixture installs a baseline chart")
            .theta
            .len();
        for axis in 0..theta_len {
            let by_beta = base
                .psi_workspace_at(&states, &[], &options)
                .hessian_second_directional_derivative_all_beta_axes(axis, &v)
                .expect("baseline-by-coefficient third information derivative")
                .expect("a chart axis publishes its third information derivative");
            assert_eq!(by_beta.len(), beta.len());
            assert_all_match_ridders_2893(&format!("{frame:?} θ {axis} by β"), &by_beta, &|t| {
                let family = timewiggle_baseline_family_at(frame, axis, t);
                family
                    .row_composition(&composition_states(&family, &beta))
                    .and_then(|composition| composition.sweep(&[JointAxis::Coefficients(&v)], &BlockwiseFitOptions::default()))
                    .expect("displaced D²_β H[v, e_a] sweep")
                    .expect("a sweep over the coefficient axes")
            });
            for other_axis in 0..theta_len {
                let pair = base
                    .psi_workspace_at(&states, &[], &options)
                    .second_order_hessian_directional_derivative_all_beta_axes(axis, other_axis)
                    .expect("baseline-pair third information derivative")
                    .expect("a chart pair publishes its third information derivative");
                assert_eq!(pair.len(), beta.len());
                assert_all_match_ridders_2893(
                    &format!("{frame:?} θ pair ({axis},{other_axis})"),
                    &pair,
                    &|t| {
                        let family = timewiggle_baseline_family_at(frame, other_axis, t);
                        family
                            .psi_workspace_at(&composition_states(&family, &beta), &[], &options)
                            .hessian_drifts(axis)
                            .expect("displaced baseline Hessian sweep")
                            .expect("a composed frame publishes the baseline Hessian sweep")
                    },
                );
            }
        }
    }
}

/// gam#3304: on every composition frame, the baseline-chart objects the outer Hessian reads
/// beside `∂_θ H`, served through the row composition, match Ridders differences along the chart:
/// the drift `D_β ∂_θ H[v]` against the displaced `D_β H[v]`, the chart pair terms
/// `∂²_θθ' {ℓ̄, ∇_β ℓ̄, H}` against the displaced `∂_θ` terms, and the chart-by-design pair
/// terms `∂²_θψ {ℓ̄, ∇_β ℓ̄, H}` and `{D_β_a ∂²_θψ H}` against the displaced design ψ terms and
/// sweep, for every coordinate of a Gompertz–Makeham chart and every design ψ the frame serves.
/// These are the pairs `psi_curvature_served` declares (gam#2765, gam#3201).
#[test]
fn timewiggle_baseline_psi_drift_and_pair_terms_match_finite_difference_3304() {
    let options = BlockwiseFitOptions::default();
    let blocks = timewiggle_design_psi_blocks();
    for frame in CompositionFrame::ALL {
        let base = timewiggle_baseline_family_at(frame, 0, 0.0);
        let beta = composition_beta(&base);
        let states = composition_states(&base, &beta);
        let total = beta.len();
        let v = Array1::from_shape_fn(total, |i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5);
        let design_axes = frame.psi_axes().len();
        let priced = matches!(frame, CompositionFrame::RigidWithoutWiggle);
        assert!(base.psi_curvature_served(design_axes, false));
        assert_ne!(base.psi_curvature_served(design_axes, true), priced);
        let theta_len = base
            .rigid_baseline_geometry()
            .expect("the fixture installs a baseline chart")
            .theta
            .len();
        for axis in 0..theta_len {
            let label = format!("{frame:?} θ {axis}");
            let drift = base
                .psi_workspace_at(&states, &[], &options)
                .hessian_drift(axis, &v)
                .expect("baseline Hessian drift")
                .expect("a baseline axis publishes its Hessian drift");
            assert_matches_ridders_2893(&format!("{label} drift"), &drift, &|t| {
                let family = timewiggle_baseline_family_at(frame, axis, t);
                family
                    .exact_newton_joint_hessian_directional_derivative(
                        &composition_states(&family, &beta),
                        &v,
                    )
                    .expect("displaced D_beta H[v]")
                    .expect("a composed frame publishes D_beta H")
            });
            for other_axis in 0..theta_len {
                let pair_label = format!("{frame:?} θ pair ({axis},{other_axis})");
                let pair = base
                    .psi_workspace_at(&states, &[], &options)
                    .second_order_terms(axis, other_axis)
                    .expect("baseline pair terms")
                    .expect("a baseline pair publishes its terms");
                let pair_hessian =
                    pair.hessian_psi_psi;
                let first_at = |t: f64| {
                    let family = timewiggle_baseline_family_at(frame, other_axis, t);
                    family
                        .psi_workspace_at(&composition_states(&family, &beta), &[], &options)
                        .first_order_terms(axis)
                        .expect("displaced baseline θ terms")
                        .expect("a nonlinear baseline chart publishes θ terms")
                };
                assert_matches_ridders_2893(
                    &format!("{pair_label} objective"),
                    &Array2::from_elem((1, 1), pair.objective_psi_psi),
                    &|t| Array2::from_elem((1, 1), first_at(t).objective_psi),
                );
                assert_matches_ridders_2893(
                    &format!("{pair_label} score"),
                    &pair.score_psi_psi.clone().insert_axis(Axis(1)),
                    &|t| first_at(t).score_psi.insert_axis(Axis(1)),
                );
                assert_matches_ridders_2893(&format!("{pair_label} Hessian"), &pair_hessian, &|t| {
                    let first = first_at(t);
                    first.hessian_psi
                });
            }
            for psi in frame.psi_axes() {
                let mixed_label = format!("{frame:?} θ {axis} × ψ {psi}");
                let mixed = base
                    .psi_workspace_at(&states, &blocks, &options)
                    .second_order_terms(blocks.iter().map(Vec::len).sum::<usize>() + axis, psi)
                    .expect("baseline-by-design pair terms")
                    .expect("a baseline-by-design pair publishes its terms");
                let mixed_hessian =
                    mixed.hessian_psi_psi;
                let design_at = |t: f64| {
                    let family = timewiggle_baseline_family_at(frame, axis, t);
                    family
                        .psi_workspace_at(&composition_states(&family, &beta), &blocks, &BlockwiseFitOptions::default())
                        .first_order_terms(psi)
                        .expect("displaced design ψ terms")
                        .expect("a design ψ publishes its terms")
                };
                assert_matches_ridders_2893(
                    &format!("{mixed_label} objective"),
                    &Array2::from_elem((1, 1), mixed.objective_psi_psi),
                    &|t| Array2::from_elem((1, 1), design_at(t).objective_psi),
                );
                assert_matches_ridders_2893(
                    &format!("{mixed_label} score"),
                    &mixed.score_psi_psi.clone().insert_axis(Axis(1)),
                    &|t| design_at(t).score_psi.insert_axis(Axis(1)),
                );
                assert_matches_ridders_2893(&format!("{mixed_label} Hessian"), &mixed_hessian, &|t| {
                    let first = design_at(t);
                    first.hessian_psi
                });
                let mixed_third = base
                    .psi_workspace_at(&states, &blocks, &options)
                    .second_order_hessian_directional_derivative_all_beta_axes(
                        blocks.iter().map(Vec::len).sum::<usize>() + axis,
                        psi,
                    )
                    .expect("baseline-by-design third information derivative")
                    .expect("a baseline-by-design pair publishes its third information derivative");
                assert_all_match_ridders_2893(&format!("{mixed_label} third"), &mixed_third, &|t| {
                    let family = timewiggle_baseline_family_at(frame, axis, t);
                    family
                        .psi_workspace_at(&composition_states(&family, &beta), &blocks, &options)
                        .hessian_drifts(psi)
                        .expect("displaced design ψ Hessian sweep")
                        .expect("a composed frame publishes the ψ Hessian sweep")
                });
            }
        }
    }
}

/// gam#2893: on every composition frame, the ψ Hessian sweep `{D_β_a ∂_ψ H}` served through the row
/// composition matches a Ridders difference of the joint `D_β H[e_a]` along the design motion of
/// a marginal and a slope design ψ. Mixed partials commute, so this grades the ζ sweep from the
/// joint Hessian calculus alone, without the ψ calculus of `psi_terms`.
#[test]
fn timewiggle_design_psi_hessian_sweep_matches_design_difference_2893() {
    for frame in CompositionFrame::ALL {
        let family = frame.family();
        let beta = composition_beta(&family);
        let states = composition_states(&family, &beta);
        let blocks = timewiggle_design_psi_blocks();
        let options = BlockwiseFitOptions::default();
        for psi in frame.psi_axes() {
            let swept = family
                .psi_workspace_at(&states, &blocks, &options)
                .hessian_drifts(psi)
                .expect("design ψ Hessian sweep")
                .expect("a composed frame publishes the ψ Hessian sweep");
            assert_eq!(swept.len(), beta.len());
            assert_all_match_ridders_2893(&format!("{frame:?} ψ {psi}"), &swept, &|t| {
                let mut moved_t = [0.0; 2];
                moved_t[psi] = t;
                let (moved, moved_states) = timewiggle_design_psi_displaced(frame, moved_t, &beta);
                moved
                    .row_composition(&moved_states)
                    .and_then(|composition| composition.sweep(&[], &options))
                    .expect("displaced D_β H[e_a]")
                    .expect("a sweep over the coefficient axes")
            });
        }
    }
}

/// gam#2893: on every composition frame, the `{D_β_a D_β ∂_ψ H[v]}` served through the row composition
/// matches a Ridders difference of the ζ `D²_β H[v, e_a]` sweep along the design motion of a
/// marginal and a slope design ψ, without the ψ calculus of `psi_terms`.
#[test]
fn timewiggle_design_psi_by_beta_third_matches_design_difference_2893() {
    for frame in CompositionFrame::ALL {
        let family = frame.family();
        let beta = composition_beta(&family);
        let states = composition_states(&family, &beta);
        let blocks = timewiggle_design_psi_blocks();
        let options = BlockwiseFitOptions::default();
        let v = Array1::from_shape_fn(beta.len(), |i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5);
        for psi in frame.psi_axes() {
            let analytic = family
                .psi_workspace_at(&states, &blocks, &options)
                .hessian_second_directional_derivative_all_beta_axes(psi, &v)
                .expect("design-by-coefficient third information derivative")
                .expect("a design ψ axis publishes its third information derivative");
            assert_eq!(analytic.len(), beta.len());
            assert_all_match_ridders_2893(&format!("{frame:?} ψ {psi}"), &analytic, &|t| {
                let mut moved_t = [0.0; 2];
                moved_t[psi] = t;
                let (moved, moved_states) = timewiggle_design_psi_displaced(frame, moved_t, &beta);
                moved
                    .row_composition(&moved_states)
                    .and_then(|composition| composition.sweep(&[JointAxis::Coefficients(&v)], &BlockwiseFitOptions::default()))
                    .expect("displaced D²_β H[v, e_a] sweep")
                    .expect("a sweep over the coefficient axes")
            });
        }
    }
}

/// gam#2893: on every composition frame, the `{D_β_a ∂²_ψiψj H}` served through the row composition matches
/// a Ridders difference of the ζ ψ Hessian sweep `{D_β_a ∂_ψi H}` along the design motion of ψ_j,
/// for the marginal diagonal, the cross-block and the slope diagonal pairs. On a diagonal pair the
/// ψ_i design derivative itself moves to `X_ψ + ψ·X_ψψ`.
#[test]
fn timewiggle_design_psi_pair_third_matches_design_difference_2893() {
    for frame in CompositionFrame::ALL {
        let family = frame.family();
        let beta = composition_beta(&family);
        let states = composition_states(&family, &beta);
        let blocks = timewiggle_design_psi_blocks();
        let options = BlockwiseFitOptions::default();
        for &(psi_i, psi_j) in frame.psi_pairs() {
            let analytic = family
                .psi_workspace_at(&states, &blocks, &options)
                .second_order_hessian_directional_derivative_all_beta_axes(psi_i, psi_j)
                .expect("design-pair third information derivative")
                .expect("a design pair publishes its third information derivative");
            assert_eq!(analytic.len(), beta.len());
            assert_all_match_ridders_2893(
                &format!("{frame:?} ψ pair ({psi_i},{psi_j})"),
                &analytic,
                &|t| {
                    let mut moved_t = [0.0; 2];
                    moved_t[psi_j] = t;
                    let (moved, moved_states) = timewiggle_design_psi_displaced(frame, moved_t, &beta);
                    moved
                        .psi_workspace_at(&moved_states, &timewiggle_design_psi_blocks_at(moved_t), &options)
                        .hessian_drifts(psi_i)
                        .expect("displaced design ψ Hessian sweep")
                        .expect("a composed frame publishes the ψ Hessian sweep")
                },
            );
        }
    }
}

/// gam#2893: the design ψ terms `∂_ψ ℓ̄`, `∂_ψ ∇_β ℓ̄` and `∂_ψ H` and the ψ Hessian
/// drift `D_β ∂_ψ H[v]`, served through the row composition, match Ridders differences of the joint
/// objective, gradient, Hessian and `D_β H[v]` along the design motion of a marginal and a slope
/// design ψ a frame serves. They are the outer ψ gradient and Hessian inputs. Every
/// composition frame is graded.
#[test]
fn timewiggle_design_psi_terms_and_drift_match_design_difference_2893() {
    let blocks = timewiggle_design_psi_blocks();
    let options = BlockwiseFitOptions::default();
    for frame in CompositionFrame::ALL {
        let base = frame.family();
        let beta = composition_beta(&base);
        let states = composition_states(&base, &beta);
        let total = beta.len();
        let specs: Vec<_> = states
            .iter()
            .map(|state| dummy_blockspec(state.beta.len()))
            .collect();
        let v = Array1::from_shape_fn(total, |i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5);
        for psi in frame.psi_axes() {
            let label = format!("{frame:?} ψ {psi}");
            let displaced_at = |t: f64| {
                let mut motion = [0.0; 2];
                motion[psi] = t;
                timewiggle_design_psi_displaced(frame, motion, &beta)
            };
            let joint_at = |t: f64| {
                let (family, displaced) = displaced_at(t);
                let evaluation = family
                    .exact_newton_joint_gradient_evaluation(&displaced, &specs)
                    .expect("joint gradient evaluation")
                    .expect("survival marginal-slope publishes a joint gradient evaluation");
                let hessian = family
                    .exact_newton_joint_hessian(&displaced)
                    .expect("joint hessian")
                    .expect("survival marginal-slope publishes an explicit joint hessian");
                (-evaluation.log_likelihood, -evaluation.gradient, hessian)
            };
            let terms = base
                .psi_workspace_at(&states, &blocks, &BlockwiseFitOptions::default())
                .first_order_terms(psi)
                .expect("design ψ terms")
                .expect("a design ψ publishes its terms");
            let hessian_psi = terms.hessian_psi;
            assert_matches_ridders_2893(
                &format!("{label} objective"),
                &Array2::from_elem((1, 1), terms.objective_psi),
                &|t| Array2::from_elem((1, 1), joint_at(t).0),
            );
            assert_matches_ridders_2893(
                &format!("{label} score"),
                &terms.score_psi.clone().insert_axis(Axis(1)),
                &|t| joint_at(t).1.insert_axis(Axis(1)),
            );
            assert_matches_ridders_2893(&format!("{label} Hessian"), &hessian_psi, &|t| {
                joint_at(t).2
            });
            let drift = base
                .psi_workspace_at(&states, &blocks, &options)
                .hessian_drift(psi, &v)
                .expect("design ψ Hessian drift")
                .expect("a design ψ publishes its Hessian drift");
            assert_matches_ridders_2893(&format!("{label} drift"), &drift, &|t| {
                let (family, displaced) = displaced_at(t);
                family
                    .exact_newton_joint_hessian_directional_derivative(&displaced, &v)
                    .expect("displaced D_beta H[v]")
                    .expect("a composed frame publishes D_beta H")
            });
        }
    }
}

/// gam#2893: the design ψ pair terms `∂²_ψiψj ℓ̄`, `∂²_ψiψj ∇_β ℓ̄` and `∂²_ψiψj H`,
/// served through the row composition, match Ridders differences of the ψ_i terms along the design
/// motion of ψ_j, for the marginal diagonal, the cross-block pair and the slope diagonal on every ζ
/// frame that serves them. On a diagonal pair the ψ_i design derivative itself moves to
/// `X_ψ + ψ·X_ψψ`.
#[test]
fn timewiggle_design_psi_pair_terms_match_design_difference_2893() {
    let blocks = timewiggle_design_psi_blocks();
    let options = BlockwiseFitOptions::default();
    for frame in CompositionFrame::ALL {
        let base = frame.family();
        let beta = composition_beta(&base);
        let states = composition_states(&base, &beta);
        for &(psi_i, psi_j) in frame.psi_pairs() {
            let label = format!("{frame:?} ψ pair ({psi_i},{psi_j})");
            let terms = base
                .psi_workspace_at(&states, &blocks, &options)
                .second_order_terms(psi_i, psi_j)
                .expect("design pair terms")
                .expect("a design pair publishes its terms");
            let hessian_psi_psi = terms.hessian_psi_psi;
            let first_at = |t: f64| {
                let mut motion = [0.0; 2];
                motion[psi_j] = t;
                let (family, displaced) = timewiggle_design_psi_displaced(frame, motion, &beta);
                let first = family
                    .psi_workspace_at(&displaced, &timewiggle_design_psi_blocks_at(motion), &BlockwiseFitOptions::default())
                    .first_order_terms(psi_i)
                    .expect("displaced design ψ terms")
                    .expect("a design ψ publishes its terms");
                let hessian = first.hessian_psi;
                (first.objective_psi, first.score_psi, hessian)
            };
            assert_matches_ridders_2893(
                &format!("{label} objective"),
                &Array2::from_elem((1, 1), terms.objective_psi_psi),
                &|t| Array2::from_elem((1, 1), first_at(t).0),
            );
            assert_matches_ridders_2893(
                &format!("{label} score"),
                &terms.score_psi_psi.clone().insert_axis(Axis(1)),
                &|t| first_at(t).1.insert_axis(Axis(1)),
            );
            assert_matches_ridders_2893(&format!("{label} Hessian"), &hessian_psi_psi, &|t| {
                first_at(t).2
            });
        }
    }
}

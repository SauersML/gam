//! What the inner solver certifies as a mode, and what it walks past or refuses.

use super::*;

/// A mode is certified where its residual is within the target and after the step that its Newton
/// decrement still promises (#2627).
///
/// A family that overstates its curvature gets a decrement as much too small: below what the
/// objective resolves, or with a step at the smallest length, far from the mode. A family that
/// reverses its score has every step refused, and a point it can't leave is no mode either. Each
/// case runs without a bound, with one far away, and with the second coefficient on its bound.
#[test]
fn a_mode_is_certified_on_its_residual_and_after_its_step_2627() {
    let faces =
        [(None, [0.4, -0.3]), (Some(-10.0), [0.4, -0.3]), (Some(-0.2), [0.375, -0.2])];
    for (name, [model, score], off, inner_max_cycles, certified) in [
        ("the budget ends before the residual", [4.0, 1.0], 1e-2, 12, false),
        ("steps at the smallest length", [1e8, 1.0], 1e-2, 6, false),
        ("a decrement below rounding", [1e12, 1.0], 1e-2, 6, false),
        ("every step refused", [1.0, -1.0], 5e-7, 30, false),
        ("one step from the mode", [1.0, 1.0], 5e-7, 40, true),
        ("at the mode", [1.0, 1.0], 0.0, 40, true),
    ] {
        for (lower, mode) in faces {
            let name = format!("{name}, bound {lower:?}");
            let family = Quadratic {
                lower,
                score,
                model,
                ..Quadratic::new(array![0.4, -0.3], array![[1.0, 0.25], [0.25, 1.0]])
            };
            let specs =
                [free_block("first", array![mode[0] + off]), free_block("second", array![mode[1]])];
            let strengths = [Array1::zeros(0), Array1::zeros(0)];
            let options =
                BlockwiseFitOptions { inner_max_cycles, inner_tol: 1e-6, ..Default::default() };
            let outcome = inner_blockwise_fit(&family, &specs, &strengths, &options, None);
            if !certified {
                assert!(!outcome.is_ok_and(|result| result.converged), "{name}: certified");
                continue;
            }
            let result = outcome.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(result.converged && result.cycles < inner_max_cycles, "{name}: not certified");
            for (state, mode) in result.block_states.iter().zip(mode) {
                assert!((state.beta[0] - mode).abs() <= 2.5e-7, "{name}: {}", state.beta);
            }
        }
    }
}

/// A start may lie beyond a bound by the feasibility tolerance. The way back to the bound costs its
/// multiplier 1e-8 here, and the step to the mode gains 1.5e-12.
#[test]
fn a_start_just_beyond_its_bound_reaches_the_mode() {
    let family = Quadratic {
        lower: Some(0.0),
        ..Quadratic::new(array![-1.0, 0.3], array![[2.0, 0.1], [0.1, 3.0]])
    };
    let mode = 0.3 - 0.1 / 3.0;
    let options = BlockwiseFitOptions { inner_tol: 1e-11, ..Default::default() };
    for beyond in [0.0, 5e-9] {
        let specs = [free_block("bounded", array![-beyond, mode + 1e-6])];
        let result = inner_blockwise_fit(&family, &specs, &[Array1::zeros(0)], &options, None)
            .unwrap_or_else(|error| panic!("{beyond:e} beyond the bound: {error}"));
        let beta = &result.block_states[0].beta;
        assert!(result.converged, "{beyond:e} beyond the bound: not certified");
        assert_eq!(beta[0], 0.0, "{beyond:e} beyond the bound");
        assert!((beta[1] - mode).abs() < 1e-10, "{beyond:e} beyond the bound: {beta}");
    }
}

/// With cycles left, the solve leaves a saddle along its negative curvature. Out of cycles it says
/// what the point is and takes no step past its budget, with a bound far away too (#2627).
#[test]
fn a_saddle_is_left_or_refused_and_never_certified_2627() {
    let solve = |lower: Option<f64>, inner_max_cycles: usize| {
        let options = BlockwiseFitOptions { inner_max_cycles, ..Default::default() };
        let strengths = [Array1::zeros(0), Array1::zeros(0)];
        let family = SaddleOnTheWay { t: 0.125, lower };
        let result =
            inner_blockwise_fit(&family, &SaddleOnTheWay::specs(), &strengths, &options, None)
                .expect("the point it stopped at");
        let x = result.block_states[0].beta[0];
        assert!((x - 0.125).abs() <= 1e-12, "x = {x}");
        (result.block_states[1].beta[0], result)
    };
    for lower in [None, Some(-10.0)] {
        let (y, stopped) = solve(lower, 1);
        assert!(!stopped.converged);
        assert_eq!(y, 0.0);
        let state = &stopped.terminal_convergence_state;
        assert!(
            matches!(
                state,
                Some(gam_problem::InnerConvergenceTerminalState::JointNewton {
                    resolvable_negative_curvature: true,
                    ..
                })
            ),
            "{state:?}"
        );
    }
    let (y, mode) = solve(None, DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES);
    assert!(mode.converged && mode.cycles > 1);
    assert!((y.abs() - std::f64::consts::FRAC_1_SQRT_2).abs() <= 1e-8, "y = {y}");
}

/// A solve whose residual never moves returns its last iterate as not converged and without a
/// certificate, so that the search refuses the strengths and goes on. It uses up a small budget
/// and leaves long before the end of a large one, although the objective falls in every cycle
/// (#979, #1794).
#[test]
fn a_residual_that_never_moves_ends_the_solve_979() {
    /// `ℓ = β₁ + β₂` with a curvature that it doesn't have.
    #[derive(Clone)]
    struct Slope;
    impl CustomFamily for Slope {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            let block = || exact_newton_block(array![1.0], array![[1.0]]);
            Ok(FamilyEvaluation {
                log_likelihood: states.iter().map(|state| state.beta[0]).sum(),
                blockworking_sets: states.iter().map(|_| block()).collect(),
            })
        }

        fn exact_newton_joint_hessian(
            &self,
            states: &[ParameterBlockState],
        ) -> Result<Option<Array2<f64>>, String> {
            assert_joint_dim(states, 2, "the slope's curvature");
            Ok(Some(array![[1.0, 0.25], [0.25, 1.0]]))
        }
    }
    let specs = ["first", "second"].map(|name| free_block(name, array![0.0]));
    let strengths = [Array1::zeros(0), Array1::zeros(0)];
    let large = DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES;
    for (inner_max_cycles, most) in [(1, 1), (large, large / 10)] {
        let options =
            BlockwiseFitOptions { inner_max_cycles, inner_tol: 1e-12, ..Default::default() };
        let inner = inner_blockwise_fit(&Slope, &specs, &strengths, &options, None)
            .expect("the last iterate and no error");
        assert!(!inner.converged);
        assert!((1..=most).contains(&inner.cycles), "{} of {inner_max_cycles}", inner.cycles);
        assert!(inner.kkt_residual.is_none());
    }
}

/// A solve that no step leaves says what the family found wrong with the last one.
#[test]
fn a_solve_that_no_step_leaves_names_the_last_refusal() {
    #[derive(Clone)]
    struct OnlyAtItsStart;
    impl CustomFamily for OnlyAtItsStart {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            if states[0].beta[0] != 0.0 {
                return Err("row 7 has a negative rate".to_string());
            }
            Ok(FamilyEvaluation {
                log_likelihood: 0.0,
                blockworking_sets: vec![exact_newton_block(array![1.0], array![[1.0]])],
            })
        }
    }
    let inner = inner_blockwise_fit(
        &OnlyAtItsStart,
        &[free_block("x", array![0.0])],
        &[Array1::zeros(0)],
        &BlockwiseFitOptions::default(),
        None,
    )
    .expect("the last iterate and no error");
    assert!(!inner.converged);
    let said = inner.terminal_convergence_state.expect("a reason").to_string();
    assert!(said.contains("row 7 has a negative rate"), "{said}");
}

/// `x + y ≥ 1` over two blocks of one coefficient each holds the mode as a row of one block does,
/// also beside one. The start breaks it.
#[test]
fn a_row_over_two_blocks_holds_the_mode() {
    for (lower, mode, face) in
        [(None, [0.25, 0.75], vec![0]), (Some(0.4), [0.4, 0.6], vec![0, 2])]
    {
        let family = Quadratic {
            lower,
            total: Some(1.0),
            ..Quadratic::new(array![0.0, 0.0], array![[2.0, 0.5], [0.5, 1.0]])
        };
        let specs = ["first", "second"].map(|name| free_block(name, array![0.0]));
        let strengths = [Array1::zeros(0), Array1::zeros(0)];
        let options = BlockwiseFitOptions { inner_tol: 1e-11, ..Default::default() };
        let inner =
            inner_blockwise_fit(&family, &specs, &strengths, &options, None).expect("a mode");
        assert!(inner.converged, "{lower:?}: {:?}", inner.terminal_convergence_state);
        for (state, expected) in inner.block_states.iter().zip(mode) {
            assert!((state.beta[0] - expected).abs() < 1e-9, "{lower:?}: {}", state.beta);
        }
        let active = inner.active_constraints.expect("the mode is on its rows");
        assert_eq!(active.sources, Some(face), "{lower:?}");
    }
}

/// `¼(x² − 1)²` from its saddle at zero, where every trial farther than `1e-9` is refused until
/// one near step is accepted. The radius those refusals leave is too small for an escape to show
/// in the objective, and it says nothing about the point reached, which is no mode.
#[test]
fn a_radius_left_by_refusals_does_not_certify_a_saddle() {
    #[derive(Clone)]
    struct DoubleWell {
        near_step_taken: Arc<std::sync::atomic::AtomicBool>,
    }

    impl CustomFamily for DoubleWell {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            let x = states[0].beta[0];
            if x.abs() > 1.0e-9 && !self.near_step_taken.load(Ordering::Relaxed) {
                return Err("too far from the start".to_string());
            }
            if x != 0.0 {
                self.near_step_taken.store(true, Ordering::Relaxed);
            }
            Ok(FamilyEvaluation {
                log_likelihood: -0.25 * (x * x - 1.0).powi(2),
                blockworking_sets: vec![exact_newton_block(
                    array![x - x.powi(3)],
                    array![[3.0 * x * x - 1.0]],
                )],
            })
        }
    }

    let result = inner_blockwise_fit(
        &DoubleWell { near_step_taken: Arc::default() },
        &[spec_from_dense("x", array![[1.0]])],
        &[Array1::zeros(0)],
        &BlockwiseFitOptions::default(),
        None,
    )
    .expect("the solve returns the point it stopped at");
    let x = result.block_states[0].beta[0];
    assert!(result.converged, "x={x}: {:?}", result.terminal_convergence_state);
    assert!((x.abs() - 1.0).abs() <= 1.0e-4, "the solve ended at x={x}");
}

/// `F' = −gap − x²/2 + x³/(6a)` had a mode at 0 until the gap opened, and has its only one near
/// `3a`. From -1 the residual first contracts toward the vanished mode for a dozen cycles, then
/// the walk crosses negative curvature up to `2a` and arrives in the basin of the mode with a
/// residual far above the first ones. That is no stall: the mode is a few Newton steps away.
#[test]
fn a_walk_past_a_vanished_mode_reaches_the_other_one_4592() {
    #[derive(Clone)]
    struct VanishedMode {
        gap: f64,
        a: f64,
    }

    impl CustomFamily for VanishedMode {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            let Self { gap, a } = *self;
            let x = states[0].beta[0];
            Ok(FamilyEvaluation {
                log_likelihood: gap * x + x.powi(3) / 6.0 - x.powi(4) / (24.0 * a),
                blockworking_sets: vec![exact_newton_block(
                    array![gap + x * x / 2.0 - x.powi(3) / (6.0 * a)],
                    array![[x * x / (2.0 * a) - x]],
                )],
            })
        }

        fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
            true
        }
    }

    for (gap, a) in [(1.0e-6, 10.0), (1.0e-8, 10.0), (1.0e-6, 100.0), (1.0e-8, 100.0)] {
        let result = inner_blockwise_fit(
            &VanishedMode { gap, a },
            &[ParameterBlockSpec {
                initial_beta: Some(array![-1.0]),
                ..spec_from_dense("x", array![[1.0]])
            }],
            &[Array1::zeros(0)],
            &BlockwiseFitOptions::default(),
            None,
        )
        .expect("the solve returns the point it stopped at");
        let x = result.block_states[0].beta[0];
        assert!(
            result.converged,
            "gap {gap:e}, a {a}: stopped at x={x}: {:?}",
            result.terminal_convergence_state
        );
        assert!((x - 3.0 * a).abs() <= 1.0e-5 * a, "gap {gap:e}, a {a}: the mode is at x={x}");
        assert!(result.cycles > 16, "the walk must outlast one window of the rate");
    }
}

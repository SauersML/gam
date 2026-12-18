//! The solver on small problems with a known answer: the step, the faces, the refusals and the
//! rounding of the objective.

use super::*;
use gam_solve::active_set::solve_quadratic_with_linear_constraints;

/// `ℓ(β) = −½(β − c)ᵀH(β − c)` over blocks of any widths, with every coefficient at or above
/// `lower` where there is one.
#[derive(Clone)]
struct Quadratic {
    center: Array1<f64>,
    curvature: Array2<f64>,
    lower: Option<f64>,
}

impl CustomFamily for Quadratic {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta: Array1<f64> = states.iter().flat_map(|state| state.beta.to_vec()).collect();
        let gap = &self.center - &beta;
        let score = self.curvature.dot(&gap);
        let mut end = 0;
        let blockworking_sets = states
            .iter()
            .map(|state| {
                let start = end;
                end += state.beta.len();
                exact_newton_block(
                    score.slice(s![start..end]).to_owned(),
                    self.curvature.slice(s![start..end, start..end]).to_owned(),
                )
            })
            .collect();
        Ok(FamilyEvaluation { log_likelihood: -0.5 * gap.dot(&score), blockworking_sets })
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_dim(states, self.center.len(), "the quadratic's Hessian");
        Ok(Some(self.curvature.clone()))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_direction(states, direction, "the quadratic's drift");
        Ok(Some(Array2::zeros(self.curvature.dim())))
    }

    fn block_linear_constraints(
        &self,
        states: &[ParameterBlockState],
        block: usize,
        spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        let Some(lower) = self.lower else {
            return Ok(None);
        };
        let width = spec.design.ncols();
        block_face(states, block, spec, Array2::eye(width), Array1::from_elem(width, lower))
    }
}

/// A block of `start.len()` coefficients with an identity design and no penalty.
fn free_block(name: &str, start: Array1<f64>) -> ParameterBlockSpec {
    let design = Array2::eye(start.len());
    ParameterBlockSpec { initial_beta: Some(start), ..spec_from_dense(name, design) }
}

fn fit<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    spec: ParameterBlockSpec,
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    fit_custom_family(family, &[spec], &BlockwiseFitOptions::default())
}

/// A strong penalty moves the coefficient away from the likelihood's optimum. A solver that judged
/// a step by the likelihood alone would refuse it.
#[test]
fn a_step_is_judged_by_the_penalized_objective() {
    let spec = ParameterBlockSpec {
        initial_beta: Some(array![1.0]),
        ..penalized_coefficient("shrunk")
    };
    let inner = inner_blockwise_fit(
        &OneBlockGaussianFamily { y: array![1.0] },
        &[spec],
        &[array![10.0_f64.ln()]],
        &BlockwiseFitOptions::default(),
        None,
    )
    .expect("a mode");
    assert!((inner.block_states[0].beta[0] - 1.0 / 11.0).abs() < 1e-8);
    assert!(inner.log_likelihood < -0.4, "{}", inner.log_likelihood);
}

/// Compares the outer gradient with central differences of the outer objective.
fn assert_outer_gradient<F: CustomFamily + Clone + Send + Sync + 'static>(
    name: &str,
    family: &F,
    specs: &[ParameterBlockSpec],
    rho: Array1<f64>,
) {
    let counts: Vec<usize> = specs.iter().map(|spec| spec.penalties.len()).collect();
    let options = BlockwiseFitOptions::default();
    let at = |rho: &Array1<f64>| {
        outerobjective_andgradient(family, specs, &options, &counts, rho, None)
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    };
    let (_, gradient, _) = at(&rho);
    assert_eq!(gradient.len(), rho.len(), "{name}");
    for (strength, &slope) in gradient.iter().enumerate() {
        let value = |step: f64| {
            let mut moved = rho.clone();
            moved[strength] += step;
            at(&moved).0
        };
        let difference = (value(1e-5) - value(-1e-5)) / 2e-5;
        assert!(
            (slope - difference).abs() < 5e-3 * difference.abs().max(1e-8),
            "{name}, strength {strength}: {slope}, by differences {difference}"
        );
    }
}

/// The outer gradient is the derivative of the outer objective, also where the mode sits on a face.
///
/// Both cases on a face pin the second coefficient at zero with a positive multiplier, while the
/// first moves with the strengths. The mode then moves only along the face. A response through the
/// full Hessian also moves the pinned coefficient, through the penalty in one case and through the
/// likelihood in the other, and adds a slope that the objective doesn't have (#2366).
#[test]
fn the_outer_gradient_is_the_objectives_derivative_also_on_a_face_2366() {
    let y = array![0.4, -0.2, 0.8, 1.0, -0.5, 0.3, 0.1, -0.7];
    let gaussian = ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        initial_log_lambdas: array![0.2],
        ..spec_from_dense("mean", Array2::ones((y.len(), 1)))
    };
    assert_outer_gradient("rows", &OneBlockGaussianFamily { y }, &[gaussian], array![0.1]);

    let on_a_face = |curvature: Array2<f64>| Quadratic {
        center: array![1.0, -0.5],
        curvature,
        lower: Some(0.0),
    };
    let coupling = ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(array![[2.0, -1.0], [-1.0, 2.0]])],
        initial_log_lambdas: array![0.2],
        ..free_block("both", array![0.0, 0.0])
    };
    let family = on_a_face(Array2::eye(2));
    assert_outer_gradient("coupled by the penalty", &family, &[coupling], array![0.2]);

    let blocks = ["first", "second"].map(penalized_coefficient);
    let family = on_a_face(array![[1.0, 0.4], [0.4, 1.0]]);
    assert_outer_gradient("coupled by the likelihood", &family, &blocks, array![0.2, -0.1]);
}

/// Coupled blocks are solved together: a quadratic takes one step, where block by block it would
/// take many. Its optimum 0.8 lies inside the bounds, so no row holds it.
#[test]
fn a_coupled_quadratic_takes_one_step() {
    let family = Quadratic {
        center: array![0.8, 0.8],
        curvature: array![[1.0, 0.25], [0.25, 1.0]],
        lower: Some(0.0),
    };
    let specs = ["first", "second"].map(|name| free_block(name, array![0.0]));
    let options = BlockwiseFitOptions { inner_max_cycles: 1, ..Default::default() };
    let strengths = [Array1::zeros(0), Array1::zeros(0)];
    let inner = inner_blockwise_fit(&family, &specs, &strengths, &options, None).expect("a mode");
    assert!(inner.converged);
    assert_eq!(inner.cycles, 1);
    for state in &inner.block_states {
        assert!((state.beta[0] - 0.8).abs() < 1e-8, "{}", state.beta);
    }
    assert!(inner.active_constraints.is_none());
}

/// A solve whose residual never moves returns its last iterate as not converged and without a
/// certificate, so that the search refuses the strengths and goes on. It uses up a small budget
/// and leaves long before the end of a large one, although the objective falls in every cycle
/// (#979, #1794).
#[test]
fn a_residual_that_never_moves_ends_the_solve_979() {
    let specs = ["first", "second"].map(|name| free_block(name, array![0.0]));
    let strengths = [Array1::zeros(0), Array1::zeros(0)];
    let large = DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES;
    for (inner_max_cycles, most) in [(1, 1), (large, large / 10)] {
        let options =
            BlockwiseFitOptions { inner_max_cycles, inner_tol: 1e-12, ..Default::default() };
        let family = TwoBlockPersistentGradientFamily;
        let inner = inner_blockwise_fit(&family, &specs, &strengths, &options, None)
            .expect("the last iterate and no error");
        assert!(!inner.converged);
        assert!((1..=most).contains(&inner.cycles), "{} of {inner_max_cycles}", inner.cycles);
        assert!(inner.kkt_residual.is_none());
    }
}

/// Blocks may differ in length, as a survival model's stacked time block and its scale block do.
#[test]
fn blocks_of_different_length_each_reach_their_optimum() {
    let block = |name: &str, rows: usize| ParameterBlockSpec {
        initial_beta: Some(array![1.0, 1.0]),
        ..spec_from_dense(name, Array2::ones((rows, 2)))
    };
    let family =
        Quadratic { center: Array1::from_elem(4, 0.1), curvature: Array2::eye(4), lower: None };
    let specs = [block("long", 30), block("short", 10)];
    let strengths = [Array1::zeros(0), Array1::zeros(0)];
    let options = BlockwiseFitOptions::default();
    let inner = inner_blockwise_fit(&family, &specs, &strengths, &options, None).expect("a mode");
    for (state, rows) in inner.block_states.iter().zip([30, 10]) {
        assert_eq!(state.eta.len(), rows);
        assert!(state.beta.iter().all(|beta| (beta - 0.1).abs() <= 1e-9), "{}", state.beta);
    }
}

/// gam#1088. A NaN in an exact-Newton block Hessian breaks the family's own contract. The
/// solve refuses it by name before it takes a step on it.
#[test]
fn a_constrained_block_refuses_a_non_finite_hessian_by_name_1088() {
    let spec = ParameterBlockSpec {
        initial_beta: Some(array![0.0]),
        ..spec_from_dense("exact_block", array![[1.0]])
    };
    let refusal = inner_blockwise_fit(
        &OneBlockConstrainedNaNHessianFamily,
        &[spec],
        &[Array1::zeros(0)],
        &BlockwiseFitOptions::default(),
        None,
    )
    .err()
    .expect("a NaN Hessian has no Newton step");
    assert!(
        refusal.to_string().contains("smooth-regularized logdet Hessian contains non-finite entry"),
        "{refusal}"
    );
}

/// A tight row that the step points out of gives the fraction zero, which is an answer and no error
/// (#2719). No shorter step changes it, since the slack is exactly zero, until the drift itself is
/// within the contract's 1e-8: `4^-k ≤ 1e-8` from `k = 14` on.
#[test]
fn a_blocked_face_is_an_answer_and_no_error_2719() {
    #[derive(Clone)]
    struct Cone(LinearInequalityConstraints);
    impl CustomFamily for Cone {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            Ok(flat_evaluation(states))
        }

        fn max_feasible_step_size(
            &self,
            states: &[ParameterBlockState],
            block: usize,
            delta: &Array1<f64>,
        ) -> Result<Option<f64>, String> {
            self.0
                .max_contract_feasible_step(states[block].beta.view(), delta.view())
                .map(|limit| Some(limit.fraction))
                .map_err(|error| error.to_string())
        }
    }
    let cone = LinearInequalityConstraints::new(Array2::eye(2), Array1::zeros(2)).expect("a cone");
    let family = Cone(cone);
    let fraction = |beta: [f64; 2], step: [f64; 2]| {
        let beta = Array1::from(beta.to_vec());
        let states = [ParameterBlockState { eta: beta.clone(), beta }];
        let step = Array1::from(step.to_vec());
        compute_joint_feasibility_alpha(&family, &states, &[(0, 2)], &step).expect("an answer")
    };
    for k in 0..24 {
        let scale = 0.25_f64.powi(k);
        let expected = if k < 14 { (0.0, Some(0)) } else { (1.0, None) };
        assert_eq!(fraction([0.0, 1.0], [-scale, 5.0 * scale]), expected, "after {k} shrinks");
    }
    assert_eq!(fraction([0.25, 1.0], [-1.0, 0.0]), (0.25, Some(0)), "from inside");
}

/// Without a penalty the criterion of a quadratic is half the log-determinant of its Hessian. An
/// asymmetric Hessian counts as its symmetric part: `[[2, 0.1], [3, 2]]` has the off-diagonal 1.55.
#[test]
fn an_unpenalized_criterion_is_half_the_log_determinant() {
    for (center, curvature, determinant) in [
        (array![1.5], array![[2.0]], 2.0_f64),
        (array![0.0, 0.0], array![[2.0, 0.1], [3.0, 2.0]], 4.0 - 1.55 * 1.55),
    ] {
        let start = Array1::zeros(center.len());
        let family = Quadratic { center, curvature, lower: None };
        let fit = fit(&family, free_block("free", start)).expect("a fit");
        let criterion = fit.penalized_objective().expect("the fit has a criterion");
        assert!((criterion - 0.5 * determinant.ln()).abs() < 1e-8, "{determinant}: {criterion}");
    }
}

/// `H = −1` is no minimum. A log-determinant of `H + δ` would price it while the gradient still
/// differentiates `H`, so it is refused (#748).
#[test]
fn an_indefinite_hessian_is_refused_748() {
    let family = Quadratic { center: array![0.0], curvature: array![[-1.0]], lower: None };
    let refusal = fit(&family, free_block("saddle", array![0.0])).expect_err("no minimum");
    assert!(refusal.to_string().contains("resolvable_negative_curvature=true"), "{refusal}");
}

/// A family may give the terms of a hyperparameter itself. The criterion takes them as they are.
#[test]
fn a_family_supplies_the_terms_of_its_hyperparameter() {
    #[derive(Clone)]
    struct WithParameter(Quadratic);
    impl CustomFamily for WithParameter {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            self.0.evaluate(states)
        }

        fn exact_newton_joint_hessian(
            &self,
            states: &[ParameterBlockState],
        ) -> Result<Option<Array2<f64>>, String> {
            self.0.exact_newton_joint_hessian(states)
        }

        fn exact_newton_joint_hessian_directional_derivative(
            &self,
            states: &[ParameterBlockState],
            direction: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            self.0.exact_newton_joint_hessian_directional_derivative(states, direction)
        }

        fn exact_newton_joint_psi_terms(
            &self,
            states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            layout: &CustomFamilyHyperLayout,
            psi_index: usize,
        ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
            assert_eq!((states.len(), specs.len(), layout.len(), psi_index), (1, 1, 1, 0));
            Ok(Some(ExactNewtonJointPsiTerms {
                objective_psi: 3.5,
                score_psi: array![0.0],
                hessian_psi: array![[0.0]],
                hessian_psi_operator: None,
            }))
        }
    }
    let still = || Array2::zeros((1, 1));
    let parameter =
        CustomFamilyBlockPsiDerivative::new(None, still(), still(), None, None, None, None);
    let family = Quadratic { center: array![0.0], curvature: array![[1.0]], lower: None };
    let result = evaluate_custom_family_joint_hyper(
        &WithParameter(family),
        &[free_block("moved", array![0.0])],
        &BlockwiseFitOptions::default(),
        &Array1::zeros(0),
        &test_design_hyper_layout(vec![vec![parameter]]),
        None,
        EvalMode::ValueAndGradient,
    )
    .expect("an evaluation");
    assert_eq!(result.gradient.len(), 1);
    assert!((result.gradient[0] - 3.5).abs() < 1e-12, "{}", result.gradient[0]);
}

/// A constrained fit reports the mean of its truncated posterior, and keeps the mode on the bound
/// beside it. A standard normal cut off at one has the mean `φ(1)/(1 − Φ(1))`.
#[test]
fn a_constrained_fit_reports_the_mean_of_its_truncated_posterior() {
    let family = Quadratic { center: array![0.0], curvature: array![[1.0]], lower: Some(1.0) };
    let fit = fit(&family, free_block("bounded", array![1.5])).expect("a fit");
    let beta = &fit.block_states[0].beta;
    assert!((beta[0] - 1.525_135_276_160_981_2).abs() < 1e-9, "{beta}");
    let posterior = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .expect("a constrained fit keeps its posterior");
    assert!((posterior.mode[0] - 1.0).abs() < 1e-8, "{}", posterior.mode);
    let center = posterior.unconstrained_center().expect("its center");
    assert!(center[0].abs() < 1e-8, "{center}");
    assert_eq!(*beta, posterior.posterior_mean().expect("its mean"));
}

/// The minimizer of `½β'Hβ − r'β` on `Aβ ≥ b` and the rows it sits on, from a start that names some
/// of them: a named row that the minimizer leaves is released, a row given twice is one face, and a
/// row that is tangential to rounding blocks nothing.
#[test]
fn a_small_constrained_quadratic_ends_on_its_face() {
    type Face = fn(&[usize]) -> bool;
    let line = |rows: &[f64]| Array2::from_shape_vec((rows.len(), 1), rows.to_vec()).unwrap();
    let interval = (line(&[1.0, -1.0]), array![0.0, -0.1]);
    let twice = (line(&[1.0, 2.0, -1.0]), array![0.0, 0.0, -0.1]);
    let near_copies = line(&[1.0, 1.0 + 1e-13, 2.0, 3.0]);
    let near_sum = array![[1.0, 0.0], [0.0, 1.0], [1.0 + 1e-14, 1.0]];
    let cases: [(f64, _, _, _, &[usize], _, f64, Face); 7] = [
        (1.0, array![1.0], array![0.0], interval, &[], array![0.1], 1e-10, |on| on == [1]),
        (1.0, array![1.0], array![0.0], twice.clone(), &[0, 1], array![0.1], 1e-10, |on| on == [2]),
        (1.0, array![1.0], array![0.0], twice, &[2, 0, 1], array![0.1], 1e-10, |on| on == [2]),
        (2.0, array![0.0], array![1e-9], (line(&[1.0]), array![0.0]), &[0],
            array![0.0], 1e-14, |on| on == [0]),
        (2.0, array![0.0], array![1e-9], (near_copies, Array1::zeros(4)), &[0, 1, 2, 3],
            array![0.0], 1e-14, |on| on.len() <= 1),
        (1.0, array![-1.0, -1.0], array![0.0, 0.0], (near_sum, Array1::zeros(3)), &[0, 1, 2],
            array![0.0, 0.0], 1e-10, |on| on.len() <= 2),
        (1.0, array![1.0, 0.0], array![0.0, 0.0], (array![[-1e-16, 1.0]], array![-1.0]), &[],
            array![1.0, 0.0], 1e-12, |on| on.is_empty()),
    ];
    for (case, (curvature, rhs, start, (a, b), named, minimizer, within, face)) in
        cases.into_iter().enumerate()
    {
        let hessian = Array2::eye(rhs.len()) * curvature;
        let constraints = LinearInequalityConstraints { a, b };
        let named = (!named.is_empty()).then_some(named);
        let (beta, active) =
            solve_quadratic_with_linear_constraints(&hessian, &rhs, &start, &constraints, named)
                .unwrap_or_else(|error| panic!("case {case}: {error}"));
        let off = (&beta - &minimizer).iter().fold(0.0_f64, |most, gap| most.max(gap.abs()));
        assert!(off <= within, "case {case}: {beta} instead of {minimizer}");
        assert!(face(&active), "case {case}: on rows {active:?}");
    }
}

/// Without curvature every feasible point is a minimizer and none is the minimizer, so the problem
/// is refused instead of being given one of them (#2432, #2589). With curvature the face holds.
#[test]
fn a_quadratic_without_a_unique_minimizer_is_refused_2589() {
    let face = LinearInequalityConstraints { a: array![[1.0, 1.0]], b: array![0.0] };
    let origin = array![0.0, 0.0];
    let solve = |hessian: Array2<f64>| {
        solve_quadratic_with_linear_constraints(&hessian, &origin, &origin, &face, Some(&[0]))
    };
    let refusal = solve(Array2::zeros((2, 2))).expect_err("no unique minimizer").to_string();
    assert!(refusal.contains("strictly positive-definite Hessian"), "{refusal}");
    let (beta, active) = solve(Array2::eye(2)).expect("one minimizer");
    assert!(beta.iter().all(|value| value.abs() < 1e-14), "{beta}");
    assert_eq!(active, [0]);
}

/// A family's own error reaches the caller of the fit, with the refusal of the trial point named
/// once and not once per boundary that it crossed (#2667).
#[test]
fn a_familys_error_reaches_the_caller_2667() {
    #[derive(Clone)]
    struct Failing;
    impl CustomFamily for Failing {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            Err(format!("the likelihood of {} blocks has no value", states.len()))
        }
    }
    let error = fit(&Failing, penalized_coefficient("failing")).expect_err("no value").to_string();
    assert!(error.contains("the likelihood of 1 blocks has no value"), "{error}");
    let refused = "inner solve refused this trial point: ";
    assert!(!error.contains(&refused.repeat(2)), "{error}");
}

/// A covariance that was asked for and can't be computed fails the fit.
#[test]
fn a_covariance_that_fails_fails_the_fit() {
    #[derive(Clone)]
    struct WithoutHessian;
    impl CustomFamily for WithoutHessian {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            Ok(flat_evaluation(states))
        }

        fn exact_newton_joint_hessian_with_specs(
            &self,
            states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
        ) -> Result<Option<Array2<f64>>, String> {
            Err(format!("no Hessian for {} of {} blocks", states.len(), specs.len()))
        }
    }
    let options = BlockwiseFitOptions { compute_covariance: true, ..Default::default() };
    let specs = [free_block("flat", array![0.0])];
    let error = fit_custom_family(&WithoutHessian, &specs, &options).expect_err("no covariance");
    assert!(error.to_string().contains("no Hessian for 1 of 1 blocks"), "{error}");
}

/// Two blocks that may share a term are not fitted as if they were separate.
#[test]
fn coupled_blocks_without_a_joint_hessian_are_refused() {
    #[derive(Clone)]
    struct WithoutJointHessian;
    impl CustomFamily for WithoutJointHessian {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            Ok(flat_evaluation(states))
        }
    }
    let error = super::test_support::outerobjectivegradienthessian(
        &WithoutJointHessian,
        &["first", "second"].map(|name| free_block(name, array![0.0])),
        &BlockwiseFitOptions::default(),
        &[0, 0],
        &Array1::zeros(0),
        None,
        EvalMode::ValueGradientHessian,
    )
    .err()
    .expect("a refusal")
    .to_string();
    assert!(error.contains("must supply its joint Hessian"), "{error}");
}

#[test]
fn a_non_finite_objective_is_refused() {
    let error = checked_penalizedobjective(-1.0, 0.5, f64::NAN, "test objective").expect_err("NaN");
    assert!(error.to_string().contains("non-finite penalized objective"), "{error}");
}

#[test]
fn a_non_finite_hessian_drift_is_refused() {
    #[derive(Clone)]
    struct BrokenDrift;
    impl CustomFamily for BrokenDrift {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            Ok(flat_evaluation(states))
        }

        fn exact_newton_joint_hessian(
            &self,
            states: &[ParameterBlockState],
        ) -> Result<Option<Array2<f64>>, String> {
            Ok(Some(Array2::eye(states.len())))
        }

        fn exact_newton_joint_hessian_directional_derivative(
            &self,
            states: &[ParameterBlockState],
            direction: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            assert_joint_direction(states, direction, "a broken drift");
            Ok(Some(array![[f64::NAN]]))
        }
    }
    let specs = [free_block("broken", array![0.0])];
    let states = vec![ParameterBlockState { beta: array![0.0], eta: array![0.0] }];
    let drifts = joint_curvature_drifts(&BrokenDrift, &Arc::new(states), &specs, 1, None);
    let error = (drifts.compute_dh)(&array![1.0]).expect_err("NaN");
    assert!(error.to_string().contains("non-finite"), "{error}");
}

/// The certificate removes exactly the nonnegative multipliers of the rows tight at `β`. A
/// slack row (#3513), a multiplier of the wrong sign (#979) and a free coordinate keep
/// their residual, and so does a block without constraints beside it.
#[test]
fn the_stationarity_certificate_removes_only_the_multipliers_of_tight_rows() {
    let rows = |a, b| ConstraintSet::Dense(LinearInequalityConstraints { a, b });
    let bound = || rows(array![[1.0, 0.0]], array![0.0]);
    let sum = || rows(array![[1.0, 1.0]], array![1.0]);
    let mut repeated = Array2::<f64>::zeros((4096, 2));
    repeated.column_mut(0).fill(1.0);
    for (constraints, beta, residual, expected) in [
        (bound(), [0.0, 2.0], [0.5, -0.1], [0.0, -0.1]),
        (bound(), [0.0, 2.0], [-0.2, 0.0], [-0.2, 0.0]),
        (bound(), [1.5, 2.0], [0.4, 0.0], [0.4, 0.0]),
        (bound(), [0.004, 2.0], [2.0, 0.0], [2.0, 0.0]),
        (rows(Array2::eye(2), array![0.0, -f64::INFINITY]), [0.0, 2.0], [0.5, -0.1], [0.0, -0.1]),
        (rows(Array2::eye(2), Array1::zeros(2)), [0.0, 0.0], [626.0, -5.0], [0.0, -5.0]),
        (rows(repeated, Array1::zeros(4096)), [0.0, 0.0], [2.0, -3.0], [0.0, -3.0]),
        (sum(), [0.25, 0.75], [3.0, 3.0], [0.0, 0.0]),
        (sum(), [0.25, 0.75], [-3.0, -3.0], [-3.0, -3.0]),
        (sum(), [0.75, 0.75], [3.0, 3.0], [3.0, 3.0]),
    ] {
        let states = [array![9.0], Array1::from(beta.to_vec())].map(|beta| ParameterBlockState {
            eta: beta.clone(),
            beta,
        });
        let constraints = [None, Some(constraints)];
        let residual = array![7.0, residual[0], residual[1]];
        let projected = projected_stationarity(residual.clone(), &states, &constraints);
        for (&value, expected) in projected.iter().zip([7.0, expected[0], expected[1]]) {
            assert_relative_eq!(value, expected, epsilon = 1e-10);
        }
        let for_ift = exact_newton_joint_kkt_residual_for_ift(residual, &states, &constraints)
            .expect("a finite residual");
        assert_eq!(for_ift.as_array(), &projected);
    }
}

/// The penalty's gradient reads every block penalty and the full-width joint one.
#[test]
fn the_penalty_gradient_sums_block_and_joint_penalties() {
    let bundle = gam_problem::JointPenaltyBundle::new(
        Arc::new(vec![gam_problem::JointPenaltySpec {
            label: None,
            matrix: array![[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]],
            initial_log_lambda: 0.0,
            nullspace_dim: 2,
            group: None,
        }]),
        vec![2.0_f64.ln()],
        3,
    )
    .expect("a rank-one difference penalty");
    let blocks = [array![[2.0]], array![[3.0, 1.0], [1.0, 4.0]]];
    let beta = array![10.0, -4.0, 1.0];
    let ranges = [(0, 1), (1, 3)];
    let block = joint_penalty_gradient(&ranges, &blocks, &beta, None);
    assert_eq!(block, array![20.0, -11.0, 0.0]);
    let both = joint_penalty_gradient(&ranges, &blocks, &beta, Some(&bundle));
    for (&value, expected) in both.iter().zip([38.0, -11.0, -18.0]) {
        assert_relative_eq!(value, expected, epsilon = 1e-12);
    }
}

/// A coordinate that moves no design has an empty `x_psi` and no operator. It resolves to the
/// zero map without an `n × p` array of zeros, 0.24 GiB at this size.
#[test]
fn an_empty_psi_design_is_the_zero_map_without_an_allocation() {
    let (n, p) = (320_000, 101);
    let empty = || Array2::<f64>::zeros((0, 0));
    let deriv = CustomFamilyBlockPsiDerivative::new(None, empty(), empty(), None, None, None, None);
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let map = resolve_custom_family_x_psi_map(&deriv, n, p, 0..n, "empty", &policy)
        .expect("an empty design derivative");
    assert!(matches!(map, PsiDesignMap::Zero { nrows, ncols } if (nrows, ncols) == (n, p)));
}

/// A smooth with one length scale carries no group and numbers its axis 0. Two of them in one
/// block are still two coordinates: each has its own second derivative and none across the pair.
#[test]
fn two_isotropic_smooths_have_no_design_derivative_across_the_pair() {
    let (n, p) = (3, 4);
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let empty = || Array2::<f64>::zeros((0, 0));
    let smooth = |second: &Array2<f64>, columns: std::ops::Range<usize>| {
        let mut deriv =
            CustomFamilyBlockPsiDerivative::new(None, empty(), empty(), None, None, None, None);
        deriv.implicit_operator = Some(
            build_embedded_dense_psi_operator(&(second * 2.0), second, None, columns, p, 0)
                .expect("dense operator"),
        );
        deriv
    };
    let second_a = array![[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]];
    let second_b = array![[-1.0, 0.25], [-1.5, 0.5], [-2.0, 0.75]];
    let block = [smooth(&second_a, 0..2), smooth(&second_b, 2..4)];
    let second = |i: usize, j: usize| {
        resolve_custom_family_x_psi_psi_map(&block[i], &block[j], j, n, p, 0..n, "pair", &policy)
            .and_then(|map| map.row_chunk(0..n))
            .expect("second design derivative")
    };

    assert_eq!(second(0, 0).slice(ndarray::s![.., 0..2]), second_a);
    assert_eq!(second(1, 1).slice(ndarray::s![.., 2..4]), second_b);
    assert_eq!(second(0, 1), Array2::<f64>::zeros((n, p)));
    assert_eq!(second(1, 0), Array2::<f64>::zeros((n, p)));

    let u = array![1.0, -2.0, 3.0, -4.0];
    for (deriv, local, columns) in [(&block[0], &second_a, 0..2), (&block[1], &second_b, 2..4)] {
        let first = resolve_custom_family_x_psi_map(deriv, n, p, 0..n, "first", &policy)
            .expect("first design derivative");
        let mut design = Array2::<f64>::zeros((n, p));
        design.slice_mut(ndarray::s![.., columns]).assign(&(local * 2.0));
        assert_eq!(first.row_chunk(0..n).expect("its rows"), design);
        assert_eq!(first.forward_mul(u.view()).expect("its product"), design.dot(&u));
    }

    // Two axes of one anisotropic group have one, whichever operator object serves each.
    let cross = array![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]];
    let axis = |axis: usize, other: usize, group: usize| {
        let mut deriv = smooth(&second_a, 0..2);
        deriv.implicit_operator = Some(
            build_embedded_dense_psi_operator(
                &second_b, &second_a, Some(&vec![(other, cross.clone())]), 0..2, p, axis,
            )
            .expect("dense operator"),
        );
        deriv.implicit_axis = axis;
        deriv.implicit_group_id = Some(group);
        deriv
    };
    let first = axis(0, 1, 0);
    let across = |other: &CustomFamilyBlockPsiDerivative| {
        resolve_custom_family_x_psi_psi_map(&first, other, 1, n, p, 0..n, "group", &policy)
            .and_then(|map| map.row_chunk(0..n))
            .expect("second design derivative")
    };
    assert_eq!(across(&axis(1, 0, 0)).slice(ndarray::s![.., 0..2]), cross);
    assert_eq!(across(&axis(1, 0, 1)), Array2::<f64>::zeros((n, p)));

    let narrow = resolve_custom_family_x_psi_psi_map(
        &block[0], &block[0], 0, n, p + 1, 0..n, "narrow", &policy,
    );
    assert!(narrow.is_err(), "an operator of another width is not a design that stands still");
}

#[test]
fn rowwise_kronecker_psi_row_chunks_are_window_consistent() {
    let first = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let second_diag = array![[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]];
    let second_cross = array![[-1.0, 0.25], [-1.5, 0.5], [-2.0, 0.75]];
    let base = build_embedded_dense_psi_operator(
        &first,
        &second_diag,
        Some(&vec![(1, second_cross.clone())]),
        0..2,
        2,
        0,
    )
    .expect("embedded dense base");
    let time_a = Arc::new(array![[1.0, 0.0], [0.5, 1.0], [1.5, -0.5]]);
    let time_b = Arc::new(array![[0.25, 2.0], [-1.0, 0.75], [0.0, 1.25]]);
    let op = build_rowwise_kronecker_psi_operator(base, vec![time_a, time_b])
        .expect("rowwise kronecker psi operator");
    let mat = op
        .as_materializable()
        .expect("rowwise operator dense reference");
    let rows = 1..5;

    let first_dense = mat.materialize_first(0).expect("dense first");
    let first_chunk = op.row_chunk_first(0, rows.clone()).expect("chunk first");
    assert_eq!(
        first_chunk,
        first_dense.slice(ndarray::s![rows.clone(), ..]).to_owned()
    );

    let diag_full = op
        .row_chunk_second_diag(0, 0..op.n_data())
        .expect("full row-chunk diag");
    let diag_chunk = op
        .row_chunk_second_diag(0, rows.clone())
        .expect("chunk diag");
    assert_eq!(
        diag_chunk,
        diag_full.slice(ndarray::s![rows.clone(), ..]).to_owned()
    );

    let cross_full = op
        .row_chunk_second_cross(0, 1, 0..op.n_data())
        .expect("full row-chunk cross");
    let cross_chunk = op
        .row_chunk_second_cross(0, 1, rows.clone())
        .expect("chunk cross");
    assert_eq!(
        cross_chunk,
        cross_full.slice(ndarray::s![rows, ..]).to_owned()
    );
}

/// Every row is `(radius, ‖δ‖, actual, predicted, ε_f)` and what must follow.
#[test]
fn the_trust_radius_follows_the_noise_tolerant_ratio() {
    use opt::TrustRegionDecision::{
        GrowAtBoundary, HoldInside, ShrinkOnMarginalAccept, ShrinkOnRejection,
    };
    // One evaluation of an objective near 1.66e5.
    let band = 1.66e-9;
    // Half of what a Gaussian location-scale evaluation was measured to round by.
    let small_band = 1.322231e-11;
    let small = 4.64e-10;
    for (name, [radius, norm, actual, predicted, band], decision, next) in [
        ("boundary", [1.0, 1.0, 2.0, 2.0, 0.0], GrowAtBoundary, 2.0),
        ("interior", [1.0, 0.5, 2.0, 2.0, 0.0], HoldInside, 1.0),
        ("one block of two on the boundary", [1.0, 0.7071, 1.0, 1.0, 0.0], HoldInside, 1.0),
        ("increase", [1.0, 0.5, -0.1, 2.0, 0.0], ShrinkOnRejection, 0.25),
        ("short increase", [1.0, 1e-3, -0.1, 2.0, 0.0], ShrinkOnRejection, 5e-4),
        ("rho 0.15", [1.0, 0.5, 0.15, 1.0, 0.0], ShrinkOnMarginalAccept, 0.25),
        ("rho 0.05", [1.0, 0.5, 0.05, 1.0, 0.0], ShrinkOnRejection, 0.25),
        // A decrease the model did not foresee is still a decrease.
        ("#2637", [1.0, 1.4e-6, 2.090e-9, 2.944e-13, 0.0], HoldInside, 1.0),
        ("#2637 with its band", [1.0, 1.4e-6, 2.090e-9, 2.944e-13, 4.156e-13], HoldInside, 1.0),
        ("predicted ascent", [1.0, 0.5, 2.090e-9, -1.0, 4.156e-13], ShrinkOnRejection, 0.25),
        // Rounding moves the objective either way without shrinking the region, and
        // a region that binds an unreadable objective grows.
        ("#2977 down", [small, small, 2.33e-11, 2e-22, small_band], GrowAtBoundary, 2.0 * small),
        ("#2977 up", [small, small, -2.33e-11, 2e-22, small_band], GrowAtBoundary, 2.0 * small),
        ("#2977", [small, small, -1.06e-10, 2e-22, small_band], ShrinkOnRejection, 0.25 * small),
        ("#2748", [789.9, 837.6, -8.049e8, 1.609e8, 0.0], ShrinkOnRejection, 197.475),
        ("#2612", [1.0, 1.0, 10.0 * band, 0.1 * band, band], GrowAtBoundary, 2.0),
        ("#3240 sign flip", [1.0, 0.05, -0.5 * band, 0.1 * band, band], HoldInside, 1.0),
        ("#3240 increase", [1.0, 0.5, -1.0, 0.1 * band, band], ShrinkOnRejection, 0.25),
        ("#3240 predicted ascent", [1.0, 0.5, -1.0, -9.0 * band, band], ShrinkOnRejection, 0.25),
    ] {
        let step = update_joint_trust_region_radius(radius, norm, actual, predicted, band);
        assert_eq!(step.decision, decision, "{name}: {step:?}");
        assert_eq!(step.accepted, decision != ShrinkOnRejection, "{name}: {step:?}");
        assert!((step.new_radius - next).abs() <= 1e-12 * next, "{name}: {step:?}");
    }
}

/// A refused step is never proposed again: the next radius excludes it whether it
/// sat on the boundary or far inside the ball.
#[test]
fn a_refused_step_is_excluded_from_the_next_radius() {
    for (radius, step) in [(1.562e-2, 1.562e-2), (1.0, 1.0e-3), (20.0, 19.0)] {
        let next = shrunk_trust_radius(radius, step);
        assert!(next < step && next <= 0.25 * radius, "radius {radius}, step {step}: {next}");
    }
    assert_eq!(shrunk_trust_radius(1.0, f64::NAN), 0.25);
    assert_eq!(
        shrunk_trust_radius(JOINT_TRUST_RADIUS_FLOOR, JOINT_TRUST_RADIUS_FLOOR),
        JOINT_TRUST_RADIUS_FLOOR
    );
}

/// The realized reduction is a difference of two evaluations, so each carries half
/// of the ceiling; an evaluation of unknown rounding carries what was measured.
#[test]
fn the_evaluation_band_is_half_the_ceiling_or_the_larger_measurement() {
    assert_eq!(joint_objective_evaluation_band(0.0, 2.0), 1.0);
    assert_eq!(joint_objective_evaluation_band(3.0, 2.0), 3.0);
    assert_eq!(joint_objective_evaluation_band(0.0, f64::INFINITY), 0.0);
}

/// A change of the objective that a finer step doesn't shrink is rounding, but only up to what the
/// sums behind the objective can round by (#2612, #2718, #2748, #2959).
///
/// The ladders are measured ones, as `(‖δ‖, actual change, predicted change)`. Beyond its sums a
/// claim is something else: the error of a quadratic model far outside its range, or two
/// evaluators that disagree by a constant.
#[test]
fn a_ladder_measures_rounding_up_to_what_its_sums_can_carry() {
    let sums = |summed_terms, magnitude, logdet_roundoff| ObjectiveAccumulation {
        summed_terms,
        magnitude,
        logdet_roundoff,
    };
    let penalty: &[_] =
        &[(1.0e-1, -2.6e-10, 6.7e-11), (1.0e-4, -2.1e-10, 5.9e-13), (1.0e-7, -1.9e-10, 5.9e-16)];
    let cancelling: &[_] = &[
        (1.034222e-5, -6.883027e-11, 5.176451e-16),
        (2.309286e-6, -1.837535e-10, 2.053588e-16),
        (3.608260e-8, -6.112799e-11, 3.605685e-18),
    ];
    let floored: &[_] = &[(1.0e-4, -3.0e-7, 1.0e-8), (1.0e-7, -6.0e-8, 1.0e-14)];
    let far: &[_] = &[(2.144e5, -2.063e11, 2.064e10), (8.376e2, -8.049e8, 1.609e8)];
    let two_evaluators: &[_] = &[
        (2.074986e-4, -2.482921e-10, 2.031140e-13),
        (1.037493e-4, -3.444886e-4, 1.523355e-13),
        (1.621083e-6, -3.444896e-4, 3.161259e-15),
        (1.036508e-12, -3.444889e-4, 2.029211e-21),
    ];
    // 3,000 rows and 432 penalty entries, with what the penalty summed at both ends.
    let summed = ObjectiveAccumulation::between_endpoints(
        3000,
        432,
        [2.837656175870e3, 2.837656520358e3],
        [0.5 * 1.352930e8, 0.5 * 1.352930e8],
        [0.0, 0.0],
    );
    for (name, sums, ladder, claim, admitted) in [
        ("a penalty that cancels", sums(344, 2.0e8, 0.0), penalty, 2.1e-10, true),
        ("a sum of unknown size", sums(1, f64::NAN, 0.0), penalty, 2.1e-10, true),
        ("1,664 penalty entries", sums(180 + 1664, 6.005779e6, 0.0), cancelling, 6.11e-11, true),
        ("a prior at its floor", sums(160, 2.2e2, 1.34e-4), floored, 6.0e-8, true),
        ("a prior of unknown rounding", sums(160, 2.2e2, f64::NAN), floored, 6.0e-8, true),
        ("the same without the prior", sums(160, 2.2e2, 0.0), floored, 6.0e-8, false),
        ("a step far too long", sums(6000, 1.0e12, 0.0), far, 9.658e8, false),
        ("two evaluators", summed, two_evaluators, 3.444896e-4, false),
    ] {
        let mut witness = ObjectiveResolutionWitness::default();
        witness.start_ladder();
        for &(step, actual, predicted) in ladder {
            witness.observe(step, actual, predicted, sums);
        }
        let (found, other) = if admitted {
            (witness.measured(), witness.refused().is_none())
        } else {
            let (found, ceiling) = witness.refused().expect(name);
            (found, witness.measured() == 0.0 && ceiling == sums.roundoff_ceiling())
        };
        assert!((found - claim).abs() <= 0.01 * claim && other, "{name}: {witness:?}");
    }
}

/// Two evaluations of an objective near 1.2e5 differed by 2.2e-10 at one point. That is no reason
/// to refuse a step.
#[test]
fn rounding_at_a_large_objective_refuses_no_step() {
    let objective = 1.218530e5;
    assert!(joint_objective_roundoff_slack(objective, objective + 2.183e-10, 0.0) > 2.183e-10);
}

/// The generalized eigenvalues `γ` of a design's Gram matrix `G` against a penalty `S` give the
/// effective degrees of freedom: `tr G(G + λS)⁻¹` is `Σ γ/(γ + λ)` and one for each direction that
/// the penalty doesn't reach.
///
/// Neither pair commutes. In the second the free direction shares curvature with a penalized one,
/// which leaves that one 0.01 of its own, so the penalized part of `G` alone gives too much.
#[test]
fn the_design_relative_spectrum_gives_the_effective_degrees_of_freedom() {
    use gam_linalg::faer_ndarray::FaerCholesky;
    let penalties = [array![1.0, 4.0], array![0.0, 1.0, 1.0]].map(|d| Array2::from_diag(&d));
    let roots = [
        array![[1.0, 0.8], [0.0, 0.6]],
        array![[1.0, 1.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
    ];
    for ((root, penalty), free) in roots.into_iter().zip(penalties).zip([0.0, 1.0]) {
        let gram = root.t().dot(&root);
        let gammas = penalty_range_gammas_from_gram(&gram, &penalty).expect("a spectrum");
        assert_eq!(gammas.len(), 2);
        for lambda in [0.25, 1.0, 7.5] {
            let factor = (&gram + &(&penalty * lambda))
                .cholesky(faer::Side::Lower)
                .expect("a positive definite matrix");
            let mut inverse = Array2::eye(gram.nrows());
            factor.solve_mat_in_place(&mut inverse);
            let trace = gram.dot(&inverse).diag().sum();
            let degrees = free + gammas.iter().map(|gamma| gamma / (gamma + lambda)).sum::<f64>();
            assert!((degrees - trace).abs() < 1e-9, "λ = {lambda}: {degrees}, not {trace}");
        }
    }
}

/// The degrees of freedom of a penalty are its rank less `λ·tr(H⁻¹S)`, in the order of the
/// penalties across the blocks. The rank is that of the penalty itself and not its block's width,
/// also where the block doesn't state its null spaces (#2288).
#[test]
fn a_penaltys_degrees_of_freedom_use_its_own_rank_2288() {
    let block = |name: &str, first: f64, second: [f64; 2], strengths: [f64; 2]| {
        let penalties = [array![first, 0.0, 0.0], array![0.0, second[0], second[1]]];
        ParameterBlockSpec {
            penalties: penalties
                .map(|diagonal| PenaltyMatrix::Dense(Array2::from_diag(&diagonal)))
                .into(),
            initial_log_lambdas: array![strengths[0].ln(), strengths[1].ln()],
            ..spec_from_dense(name, Array2::zeros((2, 3)))
        }
    };
    let specs = [
        block("one", 1.0, [2.0, 3.0], [1.0, 0.5]),
        block("two", 4.0, [1.0, 2.0], [0.25, 2.0]),
    ];
    let hessian = Array2::from_diag(&array![4.0, 5.0, 10.0, 8.0, 10.0, 20.0]);
    let strengths = array![1.0, 0.5, 0.25, 2.0];
    let edf = custom_family_blockwise_edf(&hessian, &specs, &strengths.view(), None, None)
        .expect("degrees of freedom");
    let certified = gam_solve::estimate::EdfRankBound::is_certified;
    assert!(edf.rank_bound.iter().all(certified), "{:?}", edf.rank_bound);
    // `λ·tr(H⁻¹S)` is 1/4, (2/5 + 3/10)/2, (4/8)/4 and 2·(1/10 + 2/20).
    let expected = [
        (edf.penalty_trace.to_vec(), vec![0.25, 0.35, 0.125, 0.4]),
        (edf.by_penalty.to_vec(), vec![0.75, 1.65, 0.875, 1.6]),
        (edf.by_block.to_vec(), vec![2.4, 2.475]),
        (vec![edf.total], vec![4.875]),
    ];
    for (found, exact) in expected {
        assert_eq!(found.len(), exact.len());
        for (&found, exact) in found.iter().zip(exact) {
            assert_relative_eq!(found, exact, epsilon = 1e-12);
        }
    }
}

/// A strength is searched from `ln(√ε·γ)`, below which its term is free to rounding, to `ln(γ/√ε)`,
/// above which it is switched off. A family's own floor raises only the lower end, and a floor
/// above the upper end leaves nothing to search (#2370, #2812).
#[test]
fn a_strength_is_searched_where_its_term_can_change_2812() {
    let gamma = 2.0e-5_f64;
    let specs = [ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(2))],
        initial_log_lambdas: array![0.0],
        ..spec_from_dense("small", Array2::eye(2) * gamma.sqrt())
    }];
    let layout = label_layout(&specs);
    let domain = |floor| resolvability_rho_domain(&specs, &layout, 1, floor);
    let (lower, upper) = domain(None).expect("a domain");
    let half_width = -0.5 * f64::EPSILON.ln();
    assert!((lower[0] - (gamma.ln() - half_width)).abs() < 1e-9, "{lower}");
    assert!((upper[0] - (gamma.ln() + half_width)).abs() < 1e-9, "{upper}");
    let (floored, same) = domain(Some(-10.0)).expect("a domain above the floor");
    assert!((floored[0] + 10.0).abs() < 1e-12, "{floored}");
    assert_eq!(same, upper);
    assert!(domain(Some(upper[0] + 1.0)).is_err());
}

/// `−ℓ(β) = w·s²·(√(1 + (β/s)²) − 1) − c·β` under the Jeffreys prior. The information
/// `w·(1 + (β/s)²)^(−3/2)` is 40 observations at zero, where the prior is nearly silent, and
/// falls below one within a few `s`.
#[derive(Clone)]
struct FadingInformationFamily;

impl FadingInformationFamily {
    const WEIGHT: f64 = 40.0;
    const SCALE: f64 = 0.02;
    const TILT: f64 = 5.0;

    /// `t = β/s` and `1 + t²`.
    fn point(block_states: &[ParameterBlockState]) -> (f64, f64) {
        let t = block_states[0].beta[0] / Self::SCALE;
        (t, 1.0 + t * t)
    }
}

impl CustomFamily for FadingInformationFamily {
    /// The coefficient is penalized, and the prior is what the test reads.
    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(array![[1.0]]))
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let (t, u) = Self::point(block_states);
        let slope = Self::WEIGHT * Self::SCALE;
        Ok(FamilyEvaluation {
            log_likelihood: Self::TILT * Self::SCALE * t - slope * Self::SCALE * (u.sqrt() - 1.0),
            blockworking_sets: vec![exact_newton_block(
                array![Self::TILT - slope * t / u.sqrt()],
                array![[Self::WEIGHT * u.powf(-1.5)]],
            )],
        })
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let (_, u) = Self::point(block_states);
        Ok(Some(array![[Self::WEIGHT * u.powf(-1.5)]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let (t, u) = Self::point(block_states);
        let third = -3.0 * Self::WEIGHT / Self::SCALE * t * u.powf(-2.5);
        Ok(Some(array![[third * direction[0]]]))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        left: &Array1<f64>,
        right: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let (t, u) = Self::point(block_states);
        let fourth = Self::WEIGHT / (Self::SCALE * Self::SCALE)
            * (15.0 * t * t * u.powf(-3.5) - 3.0 * u.powf(-2.5));
        Ok(Some(array![[fourth * left[0] * right[0]]]))
    }
}

/// From `β = 0` the Newton step lands at 0.122, where the information is 0.17. Without the
/// prior the objective falls there by 0.52, with it the objective rises by 1.07. The solver must
/// judge the step by the objective it minimizes, although the prior is nearly silent where the
/// step begins. A solve with a budget of `k` returns the `k`-th iterate.
#[test]
fn a_step_to_where_the_prior_acts_is_judged_with_the_prior() {
    let spec = penalized_coefficient("fading");
    // The prior costs 2.3e-5 at `β = 0`, and nothing else costs anything there.
    let mut objective = 1e-4;
    let mut converged = false;
    for budget in 1..=12 {
        let options = BlockwiseFitOptions { inner_max_cycles: budget, ..Default::default() };
        let result = inner_blockwise_fit(
            &FadingInformationFamily,
            std::slice::from_ref(&spec),
            &[array![0.0]],
            &options,
            None,
        )
        .expect("the solve returns its last iterate");
        assert!(
            result.objective.value <= objective + 1e-12,
            "cycle {budget} raised the objective from {objective} to {}",
            result.objective.value
        );
        objective = result.objective.value;
        converged = result.converged;
    }
    assert!(converged, "the walk ends at a certified mode");
}

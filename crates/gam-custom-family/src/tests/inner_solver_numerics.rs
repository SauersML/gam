//! The inner solve and what it publishes: steps, constraints, certificates, refusals, degrees of
//! freedom and the rounding of the objective.

use super::*;
use gam_solve::active_set::solve_quadratic_with_linear_constraints;
use ndarray::{Array1, Array2};

/// One coefficient with design 1 and no penalty, started at `start`.
fn free_coefficient(name: &str, start: f64) -> ParameterBlockSpec {
    ParameterBlockSpec {
        initial_beta: Some(array![start]),
        ..spec_from_dense(name, array![[1.0]])
    }
}

/// The inner solve of blocks without penalties.
fn unpenalized_solve<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    inner_blockwise_fit(family, specs, &vec![Array1::zeros(0); specs.len()], options, None)
}

/// The outer gradient is the derivative of the criterion, on an active inequality face too: a
/// coefficient held by its bound does not answer to the strengths, although the penalty or the
/// likelihood ties it to a free one (#2366).
#[test]
fn the_outer_gradient_is_the_derivative_of_the_criterion_2366() {
    fn check<F: CustomFamily + Clone + Send + Sync + 'static>(
        family: &F,
        specs: &[ParameterBlockSpec],
        rho: Array1<f64>,
    ) {
        let options = BlockwiseFitOptions::default();
        let counts: Vec<usize> = specs.iter().map(|spec| spec.penalties.len()).collect();
        let at = |rho: &Array1<f64>| {
            let (value, gradient, _) =
                outerobjective_andgradient(family, specs, &options, &counts, rho, None)
                    .expect("the criterion and its gradient");
            (value, gradient)
        };
        let gradient = at(&rho).1;
        assert_eq!(gradient.len(), rho.len());
        for (k, &slope) in gradient.iter().enumerate() {
            let moved = |step: f64| {
                let mut point = rho.clone();
                point[k] += step;
                at(&point).0
            };
            let difference = (moved(1e-5) - moved(-1e-5)) / 2e-5;
            let error = (slope - difference).abs() / difference.abs().max(1e-8);
            assert!(
                error < 5e-3,
                "{}, strength {k}: {slope} against the difference {difference}",
                specs[0].name
            );
        }
    }
    let block = |name: &str, design: Array2<f64>, penalty: Array2<f64>| ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(penalty)],
        initial_log_lambdas: array![0.2],
        ..spec_from_dense(name, design)
    };
    check(
        &OneBlockGaussianFamily { y: array![0.4, -0.2, 0.8, 1.0, -0.5, 0.3, 0.1, -0.7] },
        &[block("working_weights", Array2::ones((8, 1)), Array2::eye(1))],
        array![0.1],
    );
    check(
        &TwoCoefConstrainedExactFamily { target: array![1.0, -0.5] },
        &[block("face_in_block", Array2::eye(2), array![[2.0, -1.0], [-1.0, 2.0]])],
        array![0.2],
    );
    check(
        &TwoBlockJointActiveFaceFamily { coupling: 0.4, target: array![1.0, -0.5] },
        &[
            block("face_across_blocks", Array2::eye(1), Array2::eye(1)),
            block("held", Array2::eye(1), Array2::eye(1)),
        ],
        array![0.2, -0.1],
    );
}

/// Coupled blocks are solved together. With `H = [[1, ¼], [¼, 1]]` and both bounds slack one
/// Newton step ends at `1/(1 + ¼)`.
#[test]
fn coupled_constrained_blocks_are_solved_in_one_newton_step() {
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        inner_tol: 1e-10,
        ..BlockwiseFitOptions::default()
    };
    let result = unpenalized_solve(
        &TwoBlockJointConstrainedFamily { coupling: 0.25 },
        &[free_coefficient("block0", 0.0), free_coefficient("block1", 0.0)],
        &options,
    )
    .expect("a joint constrained solve");
    assert!(result.converged);
    assert_eq!(result.cycles, 1);
    for state in &result.block_states {
        assert!((state.beta[0] - 0.8).abs() < 1e-8, "{}", state.beta);
    }
    assert!(result.active_constraints.is_none());
}

/// A residual that never moves ends the solve without a certificate and without an error, so that
/// the outer search can leave this strength. It ends long before a production budget is spent,
/// however steadily the objective falls (#979, #1794).
#[test]
fn a_residual_that_never_moves_ends_the_solve_unconverged_979_1794() {
    for (budget, cycles) in [
        (1, 1..2),
        (DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES, 1..DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES / 10),
    ] {
        let options = BlockwiseFitOptions {
            inner_max_cycles: budget,
            inner_tol: 1e-12,
            ..BlockwiseFitOptions::default()
        };
        let result = unpenalized_solve(
            &TwoBlockPersistentGradientFamily,
            &[free_coefficient("block0", 0.0), free_coefficient("block1", 0.0)],
            &options,
        )
        .expect("a stalled solve returns its last iterate");
        assert!(!result.converged);
        assert!(cycles.contains(&result.cycles), "{} cycles of {budget}", result.cycles);
        assert!(result.kkt_residual.is_none(), "no certificate for the outer correction");
    }
}

/// `β₀ + β₁` with a NaN in the joint Hessian, as a collapsed row weight leaves it.
#[derive(Clone)]
struct CoupledNonFiniteHessianFamily;

impl CustomFamily for CoupledNonFiniteHessianFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let block = || exact_newton_block(array![1.0], array![[1.0]]);
        Ok(FamilyEvaluation {
            log_likelihood: block_states[0].beta[0] + block_states[1].beta[0],
            blockworking_sets: vec![block(), block()],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_dim(block_states, 2, "non-finite joint Hessian");
        Ok(Some(array![[f64::NAN, 0.25], [0.25, 1.0]]))
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }
}

/// A curvature with a NaN has no spectrum, so no certificate could ever be met. The solve names it
/// before its first step instead of spending its budget (#1088).
#[test]
fn a_non_finite_hessian_is_refused_by_name_1088() {
    let options = BlockwiseFitOptions::default();
    let coupled = [free_coefficient("block0", 0.0), free_coefficient("block1", 0.0)];
    let constrained = [free_coefficient("bounded", 0.0)];
    for refusal in [
        unpenalized_solve(&CoupledNonFiniteHessianFamily, &coupled, &options).err(),
        unpenalized_solve(&OneBlockConstrainedNaNHessianFamily, &constrained, &options).err(),
    ] {
        let refusal = refusal.expect("a NaN Hessian has no Newton step").to_string();
        assert!(
            refusal.contains("smooth-regularized logdet Hessian contains non-finite entry"),
            "{refusal}"
        );
    }
}

/// A row that is tight at the iterate stops a step out of it at any length: the fraction is 0,
/// which is an answer about the face and no error (#2719). A drift within the feasibility contract
/// passes whole, and from inside the cone the step ends at the boundary.
#[test]
fn a_blocked_active_face_is_an_answer_not_a_solver_error_2719() {
    /// Two coefficients in the cone `β ≥ 0`.
    #[derive(Clone)]
    struct FaceFamily(LinearInequalityConstraints);
    impl CustomFamily for FaceFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            Ok(flat_evaluation(block_states))
        }
        fn max_feasible_step_size(
            &self,
            block_states: &[ParameterBlockState],
            idx: usize,
            delta: &Array1<f64>,
        ) -> Result<Option<f64>, String> {
            self.0
                .max_contract_feasible_step(block_states[idx].beta.view(), delta.view())
                .map(|limit| Some(limit.fraction))
                .map_err(|error| error.to_string())
        }
    }
    let family = FaceFamily(
        LinearInequalityConstraints::new(Array2::eye(2), Array1::zeros(2)).expect("the cone"),
    );
    for (beta, step, fraction) in [
        ([0.0, 1.0], [-1.0, 5.0], (0.0, Some(0))),
        ([0.0, 1.0], [-(0.25_f64.powi(13)), 5.0 * 0.25_f64.powi(13)], (0.0, Some(0))),
        ([0.0, 1.0], [-(0.25_f64.powi(14)), 5.0 * 0.25_f64.powi(14)], (1.0, None)),
        ([0.25, 1.0], [-1.0, 0.0], (0.25, Some(0))),
    ] {
        let states = [ParameterBlockState { beta: Array1::from(beta.to_vec()), eta: array![0.0] }];
        let step = Array1::from(step.to_vec());
        let answer = compute_joint_feasibility_alpha(&family, &states, &[(0, 2)], &step)
            .expect("a tight row is no error");
        assert_eq!(answer, fraction, "from {beta:?} along {step}");
    }
}

/// `−½βᵀHβ` for a matrix `H`, which need not be symmetric.
#[derive(Clone)]
struct QuadraticFormFamily(Array2<f64>);

impl CustomFamily for QuadraticFormFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = &block_states[0].beta;
        let slope = self.0.dot(beta);
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * beta.dot(&slope),
            blockworking_sets: vec![exact_newton_block(-slope, self.0.clone())],
        })
    }
}

/// Without penalties the criterion of a quadratic at its mode is `½ log|H|`, and an asymmetric
/// Hessian counts by its symmetric part: that of `[[2, 0.1], [3, 2]]` has the off-diagonal 1.55.
#[test]
fn an_unpenalized_objective_is_half_the_log_determinant_of_the_symmetric_hessian() {
    for (hessian, determinant) in [
        (array![[2.0]], 2.0_f64),
        (array![[2.0, 0.1], [3.0, 2.0]], 4.0 - 1.55 * 1.55),
    ] {
        let width = hessian.nrows();
        let spec = ParameterBlockSpec {
            initial_beta: Some(Array1::zeros(width)),
            ..spec_from_dense("unpenalized", Array2::eye(width))
        };
        let options = BlockwiseFitOptions::default();
        let fit = fit_custom_family(&QuadraticFormFamily(hessian), &[spec], &options)
            .expect("an unpenalized exact-Newton fit");
        let objective = fit.penalized_objective().expect("objective present");
        let expected = 0.5 * determinant.ln();
        assert!((objective - expected).abs() < 1e-12, "got {objective}, expected {expected}");
    }
}

/// `H = [[−1]]` is no minimum. A log-determinant of `H + δI` would price it while the gradient
/// still differentiates `H`, so the trial is refused.
#[test]
fn an_indefinite_hessian_is_rejected_748() {
    #[derive(Clone)]
    struct IndefiniteFamily;
    impl CustomFamily for IndefiniteFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            assert_states_finite(block_states, "indefinite Hessian");
            Ok(FamilyEvaluation {
                log_likelihood: 0.0,
                blockworking_sets: vec![exact_newton_block(array![0.0], array![[-1.0]])],
            })
        }
    }
    let spec = free_coefficient("indefinite", 0.0);
    let refusal = fit_custom_family(&IndefiniteFamily, &[spec], &BlockwiseFitOptions::default())
        .expect_err("an indefinite Hessian is no minimum")
        .to_string();
    assert!(refusal.contains("resolvable_negative_curvature=true"), "{refusal}");
}

/// A constrained fit reports the mean of its truncated posterior and keeps the mode on the bound.
/// The posterior is a standard normal cut at one standard deviation, with the mean
/// `φ(1)/(1 − Φ(1))`.
#[test]
fn a_constrained_fit_reports_the_mean_of_its_truncated_posterior() {
    let family = OneBlockConstrainedExactFamily { target: 0.0, lower: 1.0 };
    let spec = free_coefficient("bounded", 1.5);
    let fit = fit_custom_family(&family, &[spec], &BlockwiseFitOptions::default())
        .expect("a constrained exact-Newton fit");
    let mean = fit.block_states[0].beta[0];
    assert!((mean - 1.525_135_276_160_981_2).abs() < 1e-9, "{mean}");
    let posterior = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .expect("a constrained fit keeps its posterior");
    assert!((posterior.mode[0] - 1.0).abs() < 1e-8, "{}", posterior.mode);
}

/// The minimizer and the face of degenerate quadratic programs in one and two coefficients:
/// a row nearly tangential to the step, a warm face that the start has left, nearly dependent rows,
/// and a warm face of parallel rows, given out of order, that has to be released whole.
#[test]
fn degenerate_quadratic_programs_end_at_their_minimizer() {
    let tiny = 1e-14;
    for (name, hessian, rhs, start, a, b, warm, expected, tolerance, face, most) in [
        (
            "nearly tangential",
            Array2::eye(2),
            array![1.0, 0.0],
            array![0.0, 0.0],
            array![[-1e-16, 1.0]],
            array![-1.0],
            None,
            array![1.0, 0.0],
            1e-12,
            Some(vec![]),
            0,
        ),
        (
            "off a warm face",
            array![[2.0]],
            array![0.0],
            array![1e-9],
            array![[1.0]],
            array![0.0],
            Some(vec![0]),
            array![0.0],
            1e-14,
            Some(vec![0]),
            1,
        ),
        (
            "tight on a warm face",
            Array2::eye(2),
            array![0.0, 0.0],
            array![0.0, 0.0],
            array![[1.0, 1.0]],
            array![0.0],
            Some(vec![0]),
            array![0.0, 0.0],
            1e-14,
            Some(vec![0]),
            1,
        ),
        (
            "nearly dependent rows",
            Array2::eye(2),
            array![-1.0, -1.0],
            array![0.0, 0.0],
            array![[1.0, 0.0], [0.0, 1.0], [1.0 + tiny, 1.0]],
            array![0.0, 0.0, 0.0],
            Some(vec![0, 1, 2]),
            array![0.0, 0.0],
            1e-10,
            None,
            2,
        ),
        (
            "parallel rows at the boundary",
            array![[2.0]],
            array![0.0],
            array![1e-9],
            array![[1.0], [1.0 + 1e-13], [2.0], [3.0]],
            array![0.0, 0.0, 0.0, 0.0],
            Some(vec![0, 1, 2, 3]),
            array![0.0],
            1e-14,
            None,
            1,
        ),
        (
            "release of parallel rows",
            array![[1.0]],
            array![1.0],
            array![0.0],
            array![[1.0], [2.0], [-1.0]],
            array![0.0, 0.0, -0.1],
            Some(vec![2, 0, 1]),
            array![0.1],
            1e-10,
            Some(vec![2]),
            1,
        ),
    ] {
        let rows = LinearInequalityConstraints { a, b };
        let (beta, active) =
            solve_quadratic_with_linear_constraints(&hessian, &rhs, &start, &rows, warm.as_deref())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
        for (found, exact) in beta.iter().zip(&expected) {
            assert!((found - exact).abs() <= tolerance, "{name}: {beta} against {expected}");
        }
        assert!(active.len() <= most, "{name}: {active:?}");
        assert!(face.is_none_or(|face| face == active), "{name}: {active:?}");
    }
}

/// Without curvature every feasible point is a minimizer and none of them is the minimizer, so the
/// solve is refused and names the missing premise (#2589).
#[test]
fn a_quadratic_program_without_a_unique_minimizer_is_refused_2589() {
    let rows = LinearInequalityConstraints { a: array![[1.0, 1.0]], b: array![0.0] };
    let zero = array![0.0, 0.0];
    let refusal = solve_quadratic_with_linear_constraints(
        &Array2::zeros((2, 2)),
        &zero,
        &zero,
        &rows,
        Some(&[0]),
    )
    .expect_err("no unique minimizer")
    .to_string();
    assert!(refusal.contains("strictly positive-definite Hessian"), "{refusal}");
}

/// Fails wherever it is asked for the likelihood, or in the joint Hessian alone.
#[derive(Clone)]
struct FailingFamily {
    in_hessian: bool,
}

impl FailingFamily {
    fn failure(&self) -> String {
        let part = if self.in_hessian { "joint Hessian" } else { "likelihood" };
        format!("synthetic failure of the {part}")
    }
}

impl CustomFamily for FailingFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        if self.in_hessian {
            return Ok(flat_evaluation(block_states));
        }
        Err(self.failure())
    }

    fn exact_newton_joint_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        assert_states_finite(block_states, "failing joint Hessian");
        assert_specs_consistent(specs, "failing joint Hessian");
        Err(self.failure())
    }
}

/// A family's own error reaches the caller of the fit in its words, through the startup of an outer
/// search and from a fit without one. The startup calls it a refused trial point once (#2667).
#[test]
fn an_error_of_the_family_reaches_the_caller_in_its_words_2667() {
    let free = ParameterBlockSpec {
        initial_beta: Some(array![0.0]),
        ..spec_from_dense("failing", array![[1.0], [1.0]])
    };
    let penalized = ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        initial_log_lambdas: array![0.0],
        ..free.clone()
    };
    for (in_hessian, spec) in [(false, penalized), (true, free)] {
        let family = FailingFamily { in_hessian };
        let options = BlockwiseFitOptions {
            outer_max_iter: 3,
            compute_covariance: in_hessian,
            ..BlockwiseFitOptions::default()
        };
        let error = fit_custom_family(&family, &[spec], &options)
            .expect_err("a failing family has no fit")
            .to_string();
        assert!(error.contains(&family.failure()), "{error}");
        let refused = "inner solve refused this trial point:";
        assert!(in_hessian || !error.contains(&format!("{refused} {refused}")), "{error}");
    }
}

#[test]
fn a_non_finite_penalized_objective_is_refused() {
    let err = checked_penalizedobjective(-1.0, 0.5, f64::NAN, "test objective")
        .expect_err("a non-finite objective is no value");
    assert!(err.to_string().contains("non-finite penalized objective"), "{err}");
}

#[test]
fn a_non_finite_hessian_drift_is_refused() {
    #[derive(Clone)]
    struct NonFiniteDriftFamily;
    impl CustomFamily for NonFiniteDriftFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            Ok(flat_evaluation(block_states))
        }
        fn exact_newton_joint_hessian_directional_derivative(
            &self,
            block_states: &[ParameterBlockState],
            direction: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            assert_joint_direction(block_states, direction, "non-finite Hessian drift");
            Ok(Some(array![[f64::NAN]]))
        }
    }
    let states = vec![ParameterBlockState { beta: array![0.0], eta: array![0.0] }];
    let specs = [free_coefficient("beta", 0.0)];
    let drifts = joint_curvature_drifts(&NonFiniteDriftFamily, &Arc::new(states), &specs, 1, None);
    let err = (drifts.compute_dh)(&array![1.0]).expect_err("a NaN drift is no derivative");
    assert!(err.to_string().contains("non-finite"), "{err}");
}

/// `0.1·Σβ − ½‖β‖²` over two blocks, the first with three times the rows of the second, as the time
/// block of a survival model has.
#[derive(Clone)]
struct UnequalRowsFamily {
    rows: usize,
    declared_uncoupled: bool,
}

impl UnequalRowsFamily {
    fn specs(&self) -> [ParameterBlockSpec; 2] {
        [("stacked", 3 * self.rows), ("plain", self.rows)].map(|(name, rows)| ParameterBlockSpec {
            initial_beta: Some(array![1.0, 1.0]),
            ..spec_from_dense(name, Array2::ones((rows, 2)))
        })
    }
}

impl CustomFamily for UnequalRowsFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        assert_eq!(block_states[0].eta.len(), 3 * self.rows);
        assert_eq!(block_states[1].eta.len(), self.rows);
        let betas = || block_states.iter().map(|state| &state.beta);
        Ok(FamilyEvaluation {
            log_likelihood: betas().map(|beta| 0.1 * beta.sum() - 0.5 * beta.dot(beta)).sum(),
            blockworking_sets: betas()
                .map(|beta| exact_newton_block(beta.mapv(|value| 0.1 - value), Array2::eye(2)))
                .collect(),
        })
    }

    fn likelihood_blocks_uncoupled(&self) -> bool {
        self.declared_uncoupled
    }
}

#[test]
fn blocks_with_unequal_numbers_of_rows_are_solved() {
    let family = UnequalRowsFamily { rows: 10, declared_uncoupled: true };
    let result = unpenalized_solve(&family, &family.specs(), &BlockwiseFitOptions::default())
        .expect("a solve over blocks of 30 and 10 rows");
    assert!(result.converged);
    for state in &result.block_states {
        assert!(state.beta.iter().all(|value| (value - 0.1).abs() < 1e-6), "{}", state.beta);
    }
}

/// Blocks that may be coupled are not fitted as if they were separate.
#[test]
fn coupled_blocks_without_a_joint_hessian_are_refused() {
    let family = UnequalRowsFamily { rows: 4, declared_uncoupled: false };
    let err = super::test_support::outerobjectivegradienthessian(
        &family,
        &family.specs(),
        &BlockwiseFitOptions::default(),
        &[0, 0],
        &Array1::zeros(0),
        None,
        EvalMode::ValueGradientHessian,
    )
    .err()
    .expect("no joint Hessian, no fit");
    assert!(err.contains("must supply its joint Hessian"), "{err}");
}

/// The certificate removes exactly the nonnegative multipliers of the rows tight at `β`. A
/// slack row (#3513), a multiplier of the wrong sign (#979) and a free coordinate keep
/// their residual, and so does a block without constraints beside it.
#[test]
fn the_stationarity_certificate_removes_only_the_multipliers_of_tight_rows() {
    let rows = |a: Array2<f64>, b: Array1<f64>| ConstraintSet::Dense(LinearInequalityConstraints { a, b });
    let bound = || rows(array![[1.0, 0.0]], array![0.0]);
    let sum = || rows(array![[1.0, 1.0]], array![1.0]);
    let mut repeated = Array2::<f64>::zeros((4096, 2));
    repeated.column_mut(0).fill(1.0);
    for (constraints, beta, residual, expected) in [
        (bound(), [0.0, 2.0], [0.5, -0.1], [0.0, -0.1]),
        (bound(), [0.0, 2.0], [-0.2, 0.0], [-0.2, 0.0]),
        (bound(), [1.5, 2.0], [0.4, 0.0], [0.4, 0.0]),
        (bound(), [0.004, 2.0], [2.0, 0.0], [2.0, 0.0]),
        (rows(Array2::eye(2), array![0.0, f64::NEG_INFINITY]), [0.0, 2.0], [0.5, -0.1], [0.0, -0.1]),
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

/// The rows 1..5 of a rowwise Kronecker derivative, across the seam of its two time blocks, are
/// those rows of the whole.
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
    let window = |whole: Array2<f64>| whole.slice(ndarray::s![1..5, ..]).to_owned();

    let whole = op.as_materializable().expect("a dense reference").materialize_first(0);
    let chunk = op.row_chunk_first(0, 1..5).expect("rows of the first derivative");
    assert_eq!(chunk, window(whole.expect("the first derivative")));
    let diag = |rows| op.row_chunk_second_diag(0, rows).expect("rows of the second derivative");
    assert_eq!(diag(1..5), window(diag(0..op.n_data())));
    let cross = |rows| op.row_chunk_second_cross(0, 1, rows).expect("rows of the cross derivative");
    assert_eq!(cross(1..5), window(cross(0..op.n_data())));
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
        ("short increase leaves the step outside", [1.0, 1e-3, -0.1, 2.0, 0.0], ShrinkOnRejection, 5e-4),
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
        ("#2977 beyond rounding", [small, small, -1.06e-10, 2e-22, small_band], ShrinkOnRejection, 0.25 * small),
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

/// The realized reduction is a difference of two evaluations, so each carries half
/// of the ceiling; an evaluation of unknown rounding carries what was measured.
#[test]
fn the_evaluation_band_is_half_the_ceiling_or_the_larger_measurement() {
    assert_eq!(joint_objective_evaluation_band(0.0, 2.0), 1.0);
    assert_eq!(joint_objective_evaluation_band(3.0, 2.0), 3.0);
    assert_eq!(joint_objective_evaluation_band(0.0, f64::INFINITY), 0.0);
}

/// An objective near 1.2e5 moves by 2e-10 from one evaluation to the next, which is no increase.
#[test]
fn the_roundoff_slack_covers_the_wobble_of_a_large_objective() {
    let (from, to) = (1.218530e5, 1.218530e5 + 2.183e-10);
    assert!(to <= from + joint_objective_roundoff_slack(from, to, 0.0));
}

/// A backtracking ladder whose discrepancy `actual − predicted` does not fall with the step has
/// measured the rounding of the objective, unless it claims more than its sums can round by. An
/// accumulation that is no number bounds nothing. The ladders are those of real fits: in #2612 the
/// penalty cancels at 2e8, in #2748 the model is far from valid, in #2718 the log-determinant of the
/// prior rounds, and in #2959 two evaluators of the likelihood differ by 3.4e-4.
#[test]
fn a_ladder_measures_rounding_no_larger_than_its_sums_allow_2612_2718_2748_2959() {
    let summed = |summed_terms, magnitude, logdet_roundoff| ObjectiveAccumulation {
        summed_terms,
        magnitude,
        logdet_roundoff,
    };
    let gap = ObjectiveAccumulation::between_endpoints(
        3000,
        432,
        [2.837656175870e3, 2.837656520358e3],
        [0.5 * 1.352930e8, 0.5 * 1.352930e8],
        [0.0, 0.0],
    );
    let banded = ObjectiveAccumulation::between_endpoints(
        180,
        1664,
        [1.612317740935e1, 1.612317740942e1],
        [0.5 * 6.005779e6, 0.5 * 6.005779e6],
        [0.0, 0.0],
    );
    let prior = [(1.0e-4, -3.0e-7, 1.0e-8), (1.0e-7, -6.0e-8, 1.0e-14)];
    let flat = [(1.0e-1, -2.6e-10, 6.7e-11), (1.0e-7, -1.9e-10, 5.9e-16)];
    // Each rung is `(‖δ‖, actual, predicted)`, and the last two columns say whether the claim is
    // admitted and what it is.
    for (name, accumulation, rungs, admitted, claim) in [
        ("#2612", summed(344, 2.0e8, 0.0), &flat[..], true, 1.8e-10..2.0e-10),
        (
            "#2612, cycle 5",
            banded,
            &[(1.034222e-5, -6.883027e-11, 5.176451e-16), (3.608260e-8, -6.112799e-11, 3.605685e-18)][..],
            true,
            6.0e-11..6.2e-11,
        ),
        (
            "#2748",
            summed(6000, 2.0e3 + 8.1e8 + 1.0e12, 0.0),
            &[(2.144e5, -2.063e11, 2.064e10), (8.376e2, -8.049e8, 1.609e8)][..],
            false,
            1.0e8..1.0e9,
        ),
        ("no magnitude", summed(1, f64::NAN, 0.0), &flat[..], true, 1.8e-10..2.0e-10),
        ("#2718, sums alone", summed(160, 2.2e2, 0.0), &prior[..], false, 5.9e-8..6.1e-8),
        ("#2718", summed(160, 2.2e2, 2.0 * 6.7e-5), &prior[..], true, 5.9e-8..6.1e-8),
        ("no log-determinant", summed(160, 2.2e2, f64::NAN), &prior[..], true, 5.9e-8..6.1e-8),
        (
            "#2959",
            gap,
            &[
                (2.074986e-4, -2.482921e-10, 2.031140e-13),
                (1.621083e-6, -3.444896e-4, 3.161259e-15),
                (1.036508e-12, -3.444889e-4, 2.029211e-21),
            ][..],
            false,
            3.444895e-4..3.444897e-4,
        ),
    ] {
        let mut witness = ObjectiveResolutionWitness::default();
        witness.start_ladder();
        for &(step_norm, actual, predicted) in rungs {
            witness.observe(step_norm, actual, predicted, accumulation);
        }
        let ceiling = accumulation.roundoff_ceiling();
        if admitted {
            assert!(witness.refused().is_none(), "{name}: {witness:?}");
            assert!(claim.contains(&witness.measured()), "{name}: {witness:?}");
            assert!(witness.measured() <= ceiling, "{name}: {witness:?}");
        } else {
            assert_eq!(witness.measured(), 0.0, "{name}: {witness:?}");
            let (refused, against) = witness.refused().expect("the ladder makes a claim");
            assert!(claim.contains(&refused), "{name}: {witness:?}");
            assert!(against == ceiling && ceiling < refused, "{name}: {witness:?}");
        }
    }
}

/// `Σ_j γ_j/(γ_j + λ)` over the generalized eigenvalues of a Gram matrix and its penalty is
/// `tr(G(G + λS)⁻¹)`, less the directions the penalty leaves free. The first pair does not commute.
/// In the second the free direction shares curvature with a penalized one, which keeps `ε` of its
/// `1 + ε`.
#[test]
fn the_spectrum_of_a_term_gives_its_degrees_of_freedom() {
    use gam_linalg::faer_ndarray::FaerCholesky;
    let eps = 0.01_f64;
    let split = 0.300625_f64.sqrt();
    for (gram, penalty, free, spectrum) in [
        (
            array![[1.0, 0.8], [0.8, 1.0]],
            array![[1.0, 0.0], [0.0, 4.0]],
            0.0,
            [0.625 - split, 0.625 + split],
        ),
        (
            array![[1.0, 1.0, 0.0], [1.0, 1.0 + eps, 0.0], [0.0, 0.0, 1.0]],
            array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            1.0,
            [eps, 1.0],
        ),
    ] {
        let mut gammas = penalty_range_gammas_from_gram(&gram, &penalty).expect("a penalized range");
        gammas.sort_by(f64::total_cmp);
        assert_eq!(gammas.len(), 2);
        for (gamma, exact) in gammas.iter().zip(spectrum) {
            assert!((gamma - exact).abs() < 1e-9, "{gammas:?} against {spectrum:?}");
        }
        for lambda in [0.25_f64, 1.0, 7.5] {
            let mut inverse = Array2::<f64>::eye(gram.nrows());
            (&gram + &(&penalty * lambda))
                .cholesky(faer::Side::Lower)
                .expect("a positive definite sum")
                .solve_mat_in_place(&mut inverse);
            let trace = gram.dot(&inverse).diag().sum();
            let edf = free + gammas.iter().map(|gamma| gamma / (gamma + lambda)).sum::<f64>();
            assert!((edf - trace).abs() < 1e-9, "{edf} against {trace} at λ={lambda}");
        }
    }
}

/// Each penalty spends the rank of its own matrix, whatever the width of its block or its place in
/// it (#2288). The traces are `λ_k·tr(H⁻¹S_k)` over diagonal matrices.
#[test]
fn per_penalty_edf_uses_realized_penalty_rank_2288() {
    let block = |name: &str, diagonals: [Array1<f64>; 2], strengths: Array1<f64>| {
        let penalties = diagonals.iter().map(|diagonal| PenaltyMatrix::Dense(Array2::from_diag(diagonal)));
        ParameterBlockSpec {
            penalties: penalties.collect(),
            initial_log_lambdas: strengths.mapv(f64::ln),
            ..spec_from_dense(name, Array2::<f64>::zeros((2, 3)))
        }
    };
    let specs = [
        block("first", [array![1.0, 0.0, 0.0], array![0.0, 2.0, 3.0]], array![1.0, 0.5]),
        block("second", [array![4.0, 0.0, 0.0], array![0.0, 1.0, 2.0]], array![0.25, 2.0]),
    ];
    let h = Array2::from_diag(&array![4.0, 5.0, 10.0, 8.0, 10.0, 20.0]);
    let strengths = array![1.0, 0.5, 0.25, 2.0];
    let edf = custom_family_blockwise_edf(&h, &specs, &strengths.view(), None, None)
        .expect("the traces publish");
    assert!(
        edf.rank_bound.iter().all(gam_solve::estimate::EdfRankBound::is_certified),
        "{:?}",
        edf.rank_bound
    );
    for (found, exact) in [
        (&edf.penalty_trace, &[0.25, 0.35, 0.125, 0.4][..]),
        (&edf.by_penalty, &[0.75, 1.65, 0.875, 1.6][..]),
        (&edf.by_block, &[2.4, 2.475][..]),
        (&vec![edf.total], &[4.875][..]),
    ] {
        assert_eq!(found.len(), exact.len());
        for (&found, &exact) in found.iter().zip(exact) {
            assert_relative_eq!(found, exact, epsilon = 1e-12);
        }
    }
}

/// Near separation the Jeffreys curvature reaches 1e10, and reductions in another order leave the
/// two triangles of the joint Hessian apart by far more than an ulp. The eigensolver reads one
/// triangle, so the log-determinant is priced from their mean (#1854). From the lower one alone it
/// would be off by `ln 4` here.
#[test]
fn a_joint_hessian_with_unequal_triangles_is_priced_by_their_mean_1854() {
    let mode = PseudoLogdetMode::Smooth;
    let raw = array![[1.0e10, 0.0, 0.0], [2.0e5, 5.0, 0.0], [0.0, 0.0, 2.0]];
    let mut symmetric = raw.clone();
    symmetrize_dense_in_place(&mut symmetric);
    let reference = DenseSpectralOperator::from_symmetric_with_mode(&symmetric, mode)
        .expect("the spectrum of the mean");
    let assembled =
        factor_penalized_curvature(PenalizedCurvature::new(raw, Array2::zeros((0, 3))), mode)
            .expect("the factorization of the joint Hessian");
    let error = |operator: &dyn HessianFactorization| {
        operator.logdet_forward_error().expect("a positive definite spectrum states its error")
    };
    let gap = (assembled.logdet() - reference.logdet()).abs();
    let bar = error(assembled.as_ref()) + error(&reference);
    assert!(gap <= bar, "the route prices another matrix: off by {gap:.3e}, stated {bar:.3e}");
    assert!(bar < 1e-3, "the stated errors {bar:.3e} would hide a shift of ln 4");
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

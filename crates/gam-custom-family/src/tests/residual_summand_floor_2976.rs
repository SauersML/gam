//! A score that cannot reach its target because it rounds settles at that rounding: at the one of its
//! row sum where the family measures the summands (#2976), and at the one of its predictors (#4592).
use super::*;

const ROWS: usize = 20_000;
const INNER_TOL: f64 = 1.0e-11;

/// One coefficient with `ℓ = −½Σᵢ(yᵢ − β)²` over responses near `±1e6`. At the mode every row's
/// term is of order 1e6 while their sum cancels, so the score stays at the rounding of that sum, far
/// above an absolute target of 1e-11.
#[derive(Clone)]
struct CancellingRowSumFamily {
    responses: Arc<Vec<f64>>,
    /// The Newton model's curvature as a multiple of the objective's own.
    model_scale: f64,
    /// Whether the workspace reports the absolute row summands.
    measures_summands: bool,
}

struct RowSum {
    log_likelihood: f64,
    gradient: f64,
    absolute_sum: f64,
}

impl CancellingRowSumFamily {
    fn new(model_scale: f64, measures_summands: bool) -> Self {
        let responses = (0..ROWS)
            .map(|row| {
                let sign = if row % 2 == 0 { 1.0 } else { -1.0 };
                sign * 1.0e6 + 0.1 * (row % 7) as f64
            })
            .collect();
        Self {
            responses: Arc::new(responses),
            model_scale,
            measures_summands,
        }
    }

    fn mode(&self) -> f64 {
        self.responses.iter().sum::<f64>() / ROWS as f64
    }

    fn row_sum(&self, beta: f64) -> RowSum {
        let mut sum = RowSum {
            log_likelihood: 0.0,
            gradient: 0.0,
            absolute_sum: 0.0,
        };
        for &response in self.responses.iter() {
            let term = response - beta;
            sum.log_likelihood -= 0.5 * term * term;
            sum.gradient += term;
            sum.absolute_sum += term.abs();
        }
        sum
    }

    fn model_curvature(&self) -> f64 {
        self.model_scale * ROWS as f64
    }

    /// The accumulation band of the row sum at `beta`: `γ_ROWS · Σᵢ |yᵢ − β|`.
    fn summand_band(&self, beta: f64) -> f64 {
        gam_linalg::roundoff::accumulation_growth(ROWS) * self.row_sum(beta).absolute_sum
    }
}

struct CancellingRowSumWorkspace {
    sum: RowSum,
    curvature: f64,
    measures_summands: bool,
}

impl ExactNewtonJointHessianWorkspace for CancellingRowSumWorkspace {
    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(array![[self.curvature]]))
    }

    fn directional_derivative(
        &self,
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_direction_finite(direction, "cancelling row-sum workspace directional derivative");
        Ok(None)
    }

    fn joint_gradient_evaluation(
        &self,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: self.sum.log_likelihood,
            gradient: array![self.sum.gradient],
        }))
    }

    fn joint_gradient_accumulation(&self) -> Result<Option<GradientAccumulation>, String> {
        // The row loop is one sequential sum of `ROWS` terms.
        Ok(self.measures_summands.then(|| GradientAccumulation {
            accumulation_depth: ROWS,
            absolute_sums: array![self.sum.absolute_sum],
        }))
    }
}

impl CustomFamily for CancellingRowSumFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        assert_states_finite(block_states, "cancelling row-sum evaluation");
        let sum = self.row_sum(block_states[0].beta[0]);
        Ok(FamilyEvaluation {
            log_likelihood: sum.log_likelihood,
            blockworking_sets: vec![exact_newton_block(
                array![sum.gradient],
                array![[self.model_curvature()]],
            )],
        })
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        assert_specs_consistent(specs, "cancelling row-sum workspace");
        assert_states_finite(block_states, "cancelling row-sum workspace");
        Ok(Some(Arc::new(CancellingRowSumWorkspace {
            sum: self.row_sum(block_states[0].beta[0]),
            curvature: self.model_curvature(),
            measures_summands: self.measures_summands,
        })))
    }
}

/// A score at the rounding of its row sum settles where the workspace measures the summands. A score
/// above that rounding does not: the model with four times the curvature removes a quarter of the
/// error per cycle and is still far off after twelve. Without a measurement the solve ends before its
/// budget, with a reason and the block that carries the residual (#2976, #2977, #2943).
#[test]
fn a_mode_settles_on_the_measured_rounding_of_its_row_sum_2976_2977() {
    let production = BlockwiseFitOptions::default().inner_max_cycles;
    for (model_scale, measures_summands, start, budget, settles) in [
        (1.0, true, 0.5, 40, true),
        (4.0, true, 0.05, 12, false),
        (1.0, false, 0.5, production, false),
    ] {
        let family = CancellingRowSumFamily::new(model_scale, measures_summands);
        let spec = ParameterBlockSpec {
            initial_beta: Some(array![family.mode() + start]),
            ..spec_from_dense("location", array![[1.0]])
        };
        let options = BlockwiseFitOptions {
            inner_max_cycles: budget,
            inner_tol: INNER_TOL,
            ..BlockwiseFitOptions::default()
        };
        let result = inner_blockwise_fit(&family, &[spec], &[Array1::zeros(0)], &options, None)
            .expect("the solve ends with an inner result");
        let beta = result.block_states[0].beta[0];
        let residual = family.row_sum(beta).gradient.abs();
        let band = family.summand_band(beta);
        let case = format!(
            "model {model_scale}, measured {measures_summands}: residual {residual:.3e}, band \
             {band:.3e}, {} cycles of {budget}, {:?}",
            result.cycles, result.terminal_convergence_state
        );
        assert!(residual > INNER_TOL * (1.0 + residual), "the score reached its target: {case}");
        assert_eq!(result.converged, settles, "{case}");
        if measures_summands {
            assert_eq!(residual <= band, settles, "{case}");
        } else {
            assert!(result.cycles < budget, "{case}");
            let Some(gam_problem::InnerConvergenceTerminalState::JointNewton {
                termination_reason, ..
            }) = &result.terminal_convergence_state
            else {
                panic!("no terminal state: {case}");
            };
            let spent = gam_problem::JointNewtonTerminalReason::CycleBudget;
            assert!(*termination_reason != spent, "{case}");
            assert_eq!(result.terminal_carrying_block.as_deref(), Some("location"), "{case}");
        }
    }
}

/// Weights of 1e12 on nine responses within 1e-3 of a line. At the mode the score is the rounding
/// of the predictors times the weight, and the family reports no rounding of its own.
#[derive(Clone)]
struct SteepLineFamily;

impl SteepLineFamily {
    const WEIGHT: f64 = 1.0e12;

    fn design() -> Array2<f64> {
        Array2::from_shape_fn((9, 2), |(row, column)| [1.0, (row as f64 + 0.3).sqrt()][column])
    }

    fn misfit(beta: &Array1<f64>) -> Array1<f64> {
        let design = Self::design();
        let responses = Array1::from_shape_fn(design.nrows(), |row| {
            12.3 - 7.1 * design[[row, 1]] + 1.0e-3 * (row as f64).cos()
        });
        responses - design.dot(beta)
    }

    fn score(beta: &Array1<f64>) -> Array1<f64> {
        Self::design().t().dot(&(Self::misfit(beta) * Self::WEIGHT))
    }
}

impl CustomFamily for SteepLineFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let design = Self::design();
        let beta = &block_states[0].beta;
        let misfit = Self::misfit(beta);
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * Self::WEIGHT * misfit.dot(&misfit),
            blockworking_sets: vec![exact_newton_block(
                Self::score(beta),
                design.t().dot(&design) * Self::WEIGHT,
            )],
        })
    }
}

/// The Newton steps end at 1e-15 with a score near 1e-2, and no further step lowers it (#4592).
#[test]
fn a_score_at_the_rounding_of_its_predictors_settles_4592() {
    let spec = ParameterBlockSpec {
        initial_beta: Some(array![11.0, -6.0]),
        ..spec_from_dense("line", SteepLineFamily::design())
    };
    let options = BlockwiseFitOptions { inner_tol: INNER_TOL, ..BlockwiseFitOptions::default() };
    let result =
        inner_blockwise_fit(&SteepLineFamily, &[spec], &[Array1::zeros(0)], &options, None)
            .expect("the solve ends with an inner result");
    let score = SteepLineFamily::score(&result.block_states[0].beta);
    let largest = score.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
    assert!(largest > INNER_TOL * (1.0 + largest), "the score must stand above its target: {score}");
    assert!(result.converged, "score {score} after {} cycles", result.cycles);
}

/// `F = eᵘ − u − 100` at `u = β − 1`. Within 1e-6 of the mode its values read up to 1e-9 too high,
/// as they do where large terms cancel within a row.
#[derive(Clone)]
struct RoundedValueFamily;

impl CustomFamily for RoundedValueFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let u = block_states[0].beta[0] - 1.0;
        let too_high = 1.0e-9 * (1.0 - u.abs() / 1.0e-6).max(0.0);
        Ok(FamilyEvaluation {
            log_likelihood: 100.0 + u - u.exp() - too_high,
            blockworking_sets: vec![exact_newton_block(
                array![1.0 - u.exp()],
                array![[u.exp()]],
            )],
        })
    }
}

/// Near the mode every step raises the value of `F`, by a rounding that the sum of its rows does
/// not show. The slopes at both ends of a step still tell that `F` falls.
#[test]
fn the_last_steps_are_judged_by_their_slopes() {
    let spec = ParameterBlockSpec {
        initial_beta: Some(array![1.5]),
        ..spec_from_dense("location", array![[1.0]])
    };
    let options = BlockwiseFitOptions { inner_tol: INNER_TOL, ..BlockwiseFitOptions::default() };
    let result =
        inner_blockwise_fit(&RoundedValueFamily, &[spec], &[Array1::zeros(0)], &options, None)
            .expect("the solve ends with an inner result");
    let beta = result.block_states[0].beta[0];
    assert!(result.converged, "{beta} after {} cycles", result.cycles);
    assert!((beta - 1.0).abs() < 1.0e-9, "{beta}");
}

/// `½(β₀ + β₁ − 1)²` and Huber's loss of `β₀ − β₁`, which beyond 1 has a slope and no curvature.
#[derive(Clone)]
struct LinearTailFamily;

impl CustomFamily for LinearTailFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = &block_states[0].beta;
        let (sum, difference) = (beta[0] + beta[1] - 1.0, beta[0] - beta[1]);
        let (loss, slope, bend) = if difference.abs() <= 1.0 {
            (0.5 * difference * difference, difference, 1.0)
        } else {
            (difference.abs() - 0.5, difference.signum(), 0.0)
        };
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * sum * sum - loss,
            blockworking_sets: vec![exact_newton_block(
                array![-sum - slope, slope - sum],
                array![[1.0 + bend, 1.0 - bend], [1.0 - bend, 1.0 + bend]],
            )],
        })
    }
}

/// From the linear part the Hessian is singular, and only the slope says where the mode is (#4592).
#[test]
fn a_solve_that_starts_on_a_linear_tail_finds_its_mode_4592() {
    let spec = ParameterBlockSpec {
        initial_beta: Some(array![25.5, -24.5]),
        ..spec_from_dense("tail", Array2::eye(2))
    };
    let options = BlockwiseFitOptions { inner_tol: INNER_TOL, ..BlockwiseFitOptions::default() };
    let result =
        inner_blockwise_fit(&LinearTailFamily, &[spec], &[Array1::zeros(0)], &options, None)
            .expect("the solve ends with an inner result");
    let beta = &result.block_states[0].beta;
    assert!(result.converged, "{beta} after {} cycles", result.cycles);
    assert!(beta.iter().all(|value| (value - 0.5).abs() < 1e-6), "{beta}");
}

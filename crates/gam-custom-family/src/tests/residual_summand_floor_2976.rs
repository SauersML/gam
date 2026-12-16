#![cfg(test)]
//! #2976 — a returned mode settles on the accumulation band of its row sum.
//!
//! One coefficient over `ROWS` rows with `ℓ = −½ Σᵢ (yᵢ − β)²`. The responses
//! alternate `±1e6` about a small pattern, so near the mode every row's term is
//! `O(1e6)` while their sum cancels. The computed residual then floors on that
//! sum's rounding: far above an absolute target of `1e-11`, and far below the band
//! the summands accumulate. The workspace serves the gradient, as the survival
//! marginal-slope workspace does, and reports the absolute summands when
//! `measures_summands` is set.
use super::*;

const ROWS: usize = 20_000;
const INNER_TOL: f64 = 1.0e-11;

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

    fn inner_coefficient_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        assert_specs_consistent(specs, "cancelling row-sum HVP availability");
        true
    }

    fn inner_joint_workspace_gradient_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        assert_specs_consistent(specs, "cancelling row-sum workspace gradient availability");
        true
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

/// Fit from `start` under a cycle budget, returning `(converged, β̂)`.
fn fit(family: &CancellingRowSumFamily, start: f64, inner_max_cycles: usize) -> (bool, f64) {
    let result = fit_result(family, start, inner_max_cycles);
    (result.converged, result.block_states[0].beta[0])
}

/// Fit from `start` under a cycle budget, returning the whole inner result.
fn fit_result(
    family: &CancellingRowSumFamily,
    start: f64,
    inner_max_cycles: usize,
) -> BlockwiseInnerResult {
    let spec = ParameterBlockSpec {
        initial_beta: Some(array![start]),
        ..spec_from_dense("location", array![[1.0]])
    };
    let options = BlockwiseFitOptions {
        inner_max_cycles,
        inner_tol: INNER_TOL,
        ..BlockwiseFitOptions::default()
    };
    inner_blockwise_fit(family, &[spec], &[Array1::zeros(0)], &options, None)
        .expect("a cancelling row-sum solve ends with an inner result, not a refusal")
}

/// (a) The stalled mode settles. Its residual is above the caller's target and
/// within the band its summands accumulate, and the workspace measures them.
#[test]
fn a_returned_mode_at_its_row_sum_floor_settles_on_the_summand_band_2976() {
    let family = CancellingRowSumFamily::new(1.0, true);
    let (converged, beta) = fit(&family, family.mode() + 0.5, 40);
    let residual = family.row_sum(beta).gradient.abs();
    let caller_target = INNER_TOL * (1.0 + residual);
    let band = family.summand_band(beta);
    println!(
        "[2976] measured summands: converged={converged} residual={residual:.3e} \
         caller_target={caller_target:.3e} summand_band={band:.3e}"
    );
    assert!(
        residual > caller_target,
        "the fixture must floor above the caller's target: residual {residual:.3e} against \
         {caller_target:.3e}"
    );
    assert!(
        converged && residual <= band,
        "a decrement-certified mode within its summand band must settle: converged={converged}, \
         residual {residual:.3e}, band {band:.3e}"
    );
}

/// (b) Negative control: a mark whose residual is well above the summand band is
/// still revoked. The model carries four times the objective's curvature, so each
/// cycle removes a quarter of the error and twelve cycles leave the residual far
/// above the band.
#[test]
fn a_mark_above_the_summand_band_is_still_revoked_2976() {
    let family = CancellingRowSumFamily::new(4.0, true);
    let (converged, beta) = fit(&family, family.mode() + 0.05, 12);
    let residual = family.row_sum(beta).gradient.abs();
    let band = family.summand_band(beta);
    println!(
        "[2976] above the band: converged={converged} residual={residual:.3e} \
         summand_band={band:.3e}"
    );
    assert!(
        residual > band,
        "the control must end above the summand band: residual {residual:.3e} against {band:.3e}"
    );
    assert!(
        !converged,
        "a residual above the summand band must not settle: residual {residual:.3e}, band \
         {band:.3e}"
    );
}

/// (c) Positive control: the same stalled mode from a workspace that measures no
/// summands keeps the assembled-gradient band, and no mark settles it.
#[test]
fn a_workspace_that_measures_no_summands_keeps_revoking_the_stalled_mode_2976() {
    let family = CancellingRowSumFamily::new(1.0, false);
    let (converged, beta) = fit(&family, family.mode() + 0.5, 40);
    let residual = family.row_sum(beta).gradient.abs();
    let caller_target = INNER_TOL * (1.0 + residual);
    println!(
        "[2976] no summands measured: converged={converged} residual={residual:.3e} \
         caller_target={caller_target:.3e}"
    );
    assert!(
        residual > caller_target,
        "the control must floor above the caller's target: residual {residual:.3e} against \
         {caller_target:.3e}"
    );
    assert!(
        !converged,
        "without a summand measurement the stalled mode must not settle: residual \
         {residual:.3e} against {caller_target:.3e}"
    );
}

/// #2977 — pin (c)'s stalled mode under the production cycle budget refuses by
/// name, well inside the budget.
///
/// The residual floors above its target at a roundoff step, so no mark can
/// settle. Before #2977 each cycle marked the state anyway, the next head revoked
/// it, and the marked cycle never reached the stall accounting, so the solve
/// cycled until the budget ended it (`termination=cycle budget`). A mark now asks
/// the settlement's residual arm first, the declined certificate lets the stall
/// accounting run, and the solve leaves on a typed stall or refusal reason.
#[test]
fn a_mode_parked_above_its_target_refuses_by_name_before_the_cycle_budget_2977() {
    let family = CancellingRowSumFamily::new(1.0, false);
    let budget = BlockwiseFitOptions::default().inner_max_cycles;
    let result = fit_result(&family, family.mode() + 0.5, budget);
    let beta = result.block_states[0].beta[0];
    let residual = family.row_sum(beta).gradient.abs();
    let caller_target = INNER_TOL * (1.0 + residual);
    let reason = match result.terminal_convergence_state.as_ref() {
        Some(gam_problem::InnerConvergenceTerminalState::JointNewton {
            termination_reason, ..
        }) => termination_reason.clone(),
        other => panic!("the joint-Newton solve must record its terminal state, got {other:?}"),
    };
    println!(
        "[2977] parked above its target: converged={} cycles={}/{budget} residual={residual:.3e} \
         caller_target={caller_target:.3e} reason={reason:?}",
        result.converged, result.cycles
    );
    assert!(
        residual > caller_target,
        "the fixture must park above the caller's target: residual {residual:.3e} against \
         {caller_target:.3e}"
    );
    assert!(!result.converged, "a mode above its target must not settle");
    assert!(
        !matches!(reason, gam_problem::JointNewtonTerminalReason::CycleBudget),
        "a solve parked above its target must refuse by a named stall or refusal, not by \
         spending its budget: cycles {}/{budget}, reason {reason:?}",
        result.cycles
    );
    assert!(
        result.cycles < budget,
        "the named refusal must come before the budget: cycles {}/{budget}",
        result.cycles
    );
}

/// An unconverged solve names the block carrying its residual (gam#2943, #2977).
#[test]
fn an_unconverged_solve_names_the_block_carrying_its_residual_2977() {
    let family = CancellingRowSumFamily::new(1.0, false);
    let budget = BlockwiseFitOptions::default().inner_max_cycles;
    let result = fit_result(&family, family.mode() + 0.5, budget);
    assert!(!result.converged, "a mode above its target must not settle");
    assert_eq!(
        result.terminal_carrying_block.as_deref(),
        Some("location"),
        "an unconverged solve must name the block carrying its residual"
    );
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

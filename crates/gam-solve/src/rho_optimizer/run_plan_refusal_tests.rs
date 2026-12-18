// A child of `run_plan_tests`: what a search does with a point its objective refuses, and what it
// says when its solver fails.

use super::*;
use gam_problem::estimation_error::OuterObjectiveErrorSource;
use gam_problem::{
    CustomFamilyError, InnerConvergenceTerminalState, JointNewtonTerminalReason, RayRestoration,
};
use ndarray::array;

/// The refusal of a custom family whose inner solve ran out of cycles, or ended as `terminal` says.
fn unsolved(terminal: Option<InnerConvergenceTerminalState>) -> EstimationError {
    EstimationError::CustomFamily(CustomFamilyError::InnerSolveNotConverged {
        cycles: 8,
        terminal,
        kkt_residual: Some(7.443),
        kkt_tol: Some(2.791e-3),
        theta_dim: 1,
        rho_dim: 1,
        psi_dim: 0,
        cycle_budget: Some(8),
        carrying_block: Some("slope_surface".to_string()),
    })
}

/// A point without an inner solution is one to step back from, not the end of the fit (#2943). The
/// curvature of `ln cosh(ρ − 1)` is largest at the minimum, so a line search from −2 goes past it,
/// to where every point is refused.
#[test]
fn a_search_steps_back_from_a_point_without_an_inner_solution_2943() {
    let problem = analytic(1, Derivative::Unavailable).with_initial_rho(array![-2.0]);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| {
        if rho[0] > 1.5 {
            return Err(unsolved(None));
        }
        let off = rho[0] - 1.0;
        Ok(evaluation(off.cosh().ln(), array![off.tanh()], None))
    });
    let end = problem.run(&mut objective, "a wall").expect("the minimum is before the wall");
    assert!((end.rho[0] - 1.0).abs() < 1.0e-3, "{}", end.rho);
    assert!(objective.asked.iter().any(|(_, rho)| rho[0] > 1.5), "no trial was refused");
}

/// A line search halves its step along a slope of 1, from a start whose value is known to `2⁻⁴⁰`.
/// A refused step stalls when it promises less than that, and the second stall ends the search at
/// the start, which isn't called an optimum. How many were refused before says nothing: a count of
/// 25 once ended the fit. Only the stalled ones are evidence of a wall (#3219, #3400).
#[test]
fn a_start_no_step_leads_away_from_ends_the_search_at_the_resolution_of_its_value_3219() {
    let halved = |times: i32| 0.5_f64.powi(times);
    for (usable, probes, last, walls) in [
        (0.0, 42, Err(COST_STALL_CONVERGED_SENTINEL.to_string()), 2),
        (halved(30), 31, Ok(10.0 - halved(30)), 0),
    ] {
        let mut objective =
            analytic(1, Derivative::Unavailable).closed_form(|rho: &Array1<f64>| {
                if rho[0] > usable {
                    let reason = "no inner solution".to_string();
                    return Err(EstimationError::TrialPointRefused { reason });
                }
                Ok(evaluation(10.0 - rho[0], array![-1.0], None))
            });
        let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::default();
        let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), Arc::clone(&exit));
        guard.observe_seed(&array![0.0], 10.0, halved(40), 1.0);
        let start = OuterIncumbent { rho: array![0.0], cost: 10.0, gradient: array![-1.0] };
        let mut bridge = OuterFirstOrderBridge {
            cost_stall: Some(guard),
            cost_stall_bounds: Some((array![-30.0], array![30.0])),
            incumbent: Some(start),
            ..first_order_bridge(&mut objective, 1)
        };
        let mut told = Vec::new();
        for times in 0..100 {
            let outcome = ZerothOrderObjective::eval_cost(&mut bridge, &array![halved(times)]);
            let goes_on = matches!(&outcome, Err(refusal) if refusal.is_recoverable());
            told.push(outcome.map_err(ObjectiveEvalError::into_message));
            if !goes_on {
                break;
            }
        }
        assert_eq!((told.len(), told.last()), (probes, Some(&last)));
        let kept = exit.lock().expect("the exit").take().expect("the start is kept");
        assert_eq!((kept.rho[0], kept.value, kept.wall_refusals), (0.0, 10.0, walls));
        assert!(!kept.claim.converged(), "{kept:?}");
    }
}

/// A solver that fails hands on the error its last evaluation published. Where there is none, or
/// another one, it says so; it once ended the program (#1561).
#[test]
fn a_solver_that_fails_says_what_its_last_evaluation_said_1561() {
    let said = "no inner solution";
    for (published, told) in [
        (Some(ObjectiveEvalError::fatal(said)), None),
        (None, Some("no published objective evaluation")),
        (Some(ObjectiveEvalError::fatal("a wrong shape")), Some("a fatal error `a wrong shape`")),
        (Some(ObjectiveEvalError::recoverable(said)), Some("a recoverable")),
    ] {
        let slot = Mutex::new(published);
        let error = objective_failure_from_publication("a search", said.to_string(), &slot);
        let EstimationError::OuterObjectiveEvaluationFailed { context, source } = &error else {
            panic!("{error}");
        };
        assert_eq!(context, "a search");
        let handed_on = matches!(source, OuterObjectiveErrorSource::Objective(_));
        assert_eq!(handed_on, told.is_none(), "{error}");
        let text = error.to_string();
        assert!(text.contains(said) && text.contains(told.unwrap_or_default()), "{text}");
    }
}

/// An inner solve that stalls while it still descends along a ray says which penalty would close
/// the ray, whatever ended it. The search starts again from there instead of cold (#2695).
#[test]
fn a_stalled_inner_solve_names_the_penalty_that_would_hold_it_2695() {
    let ended = |termination_reason: JointNewtonTerminalReason| {
        unsolved(Some(InnerConvergenceTerminalState::JointNewton {
            cycle: 51,
            stationarity_residual: 7.443,
            residual_tol: 2.791e-3,
            stationarity_scale: 7.3e9,
            step_inf: 9.31,
            step_tol: 1.0e-6,
            resolvable_negative_curvature: false,
            best_stationarity_residual: 7.443,
            cycles_since_best_residual: 4,
            termination_reason,
        }))
    };
    let stalled = ended(JointNewtonTerminalReason::StalledOnDescendingRay {
        residual: 7.443,
        residual_tol: 2.791e-3,
        cycles: 51,
        ray: RayRestoration {
            block: 2,
            rho_indices: vec![3],
            log_strength_ratio: 5.75,
            likelihood_slope: -4.473e-3,
            penalty_slope: 1.317e-5,
            block_step_inf: 7.5e-2,
            direction: Arc::from(vec![0.0, 0.0, 0.0, 7.5e-2]),
        },
    });
    let ray = ray_restoration_in(&stalled).expect("its ray");
    assert_eq!((ray.block, ray.log_strength_ratio), (2, 5.75));
    assert_eq!(ray.rho_indices, [3]);
    assert!(stalled.to_string().contains("under-penalized"), "{stalled}");
    assert!(ray_restoration_in(&ended(JointNewtonTerminalReason::CycleBudget)).is_none());
}

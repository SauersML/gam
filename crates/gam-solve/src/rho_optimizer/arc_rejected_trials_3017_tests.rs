// A child of `run_plan_tests`: what the trust region's trials do to its search, those it rejects,
// those the objective refuses, and one that is an optimum above the point it left.

use super::*;
use ndarray::array;

/// `100·e^ρ − 10⁵·ρ`, the shape an informative gamma prior on a precision gives to its logarithm.
/// The curvature grows with `e^ρ`, so a Newton step from below overshoots, and the trust region
/// has to shrink it through several rejected trials.
fn growing(rho: f64) -> OuterEval {
    let bend = 100.0 * rho.exp();
    evaluation(bend - 1.0e5 * rho, array![bend - 1.0e5], Some(array![[bend]]))
}

const OPTIMUM: f64 = 6.907_755_278_982_137;

/// The Newton step from here lands at 8.78, where the criterion is twice as high as here.
const START: f64 = 5.4388;

fn on_curvature() -> OuterProblem {
    analytic(1, Derivative::Analytic).with_initial_rho(array![START])
}

/// Rejected trials are no steps that gained nothing. Counted as such, they stopped the search at
/// its start after six of them. The first walk, up to the first point outside of what the start
/// and its first trial span, has to reach the optimum itself.
///
/// The Newton step from this start is 21 long. A half and a quarter of it still end above the
/// start, and the search goes at most half as far after each refusal.
#[test]
fn a_walk_goes_on_through_its_rejected_trials_3017() {
    let start = 3.8;
    let problem = on_curvature()
        .with_initial_rho(array![start])
        .with_bounds(array![-30.0], array![30.0])
        .with_problem_size(100_000, 1);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(growing(rho[0])));
    let end = run_outer(&mut objective, &problem.config(), "rejected trials")
        .expect("the optimum is inside the box");
    assert!(end.converged() && (end.rho[0] - OPTIMUM).abs() < 1.0e-3, "{}", end.rho);

    let derived = objective.asked.iter().filter(|(order, _)| *order != OuterEvalOrder::Value);
    let points: Vec<f64> = derived.map(|(_, rho)| rho[0]).collect();
    let span = start..=points[1];
    let walk: Vec<f64> = points.into_iter().take_while(|rho| span.contains(rho)).collect();
    assert!(walk.iter().any(|rho| (rho - OPTIMUM).abs() < 1.0e-3), "{walk:?}");
    let above = walk.iter().filter(|&&rho| growing(rho).cost > growing(start).cost);
    assert!(above.count() >= 2, "two stalls end a search, so two have to be rejected: {walk:?}");
}

/// Close to the optimum the point a step lands on is off that step by its rounding, and the model's
/// slope there is larger than the solver once asked of a step. It refused every trial unseen, and
/// the search ended at a slope of 0.04 (#3286).
#[test]
fn a_step_is_judged_at_the_point_it_lands_on_3286() {
    let problem = on_curvature().with_tolerance(1.0e-3);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(growing(rho[0])));
    let end = problem.run(&mut objective, "a rounded step").expect("the optimum");
    let slope = growing(end.rho[0]).gradient[0];
    assert!(end.converged() && slope.abs() <= 1.0e-3, "{slope:e} at {}", end.rho);
}

/// A search that can't leave its start says what the objective had against every trial, not only
/// that its steps became too short.
#[test]
fn a_search_stopped_by_refused_trials_names_the_refusal() {
    let reason = "the inner mode beyond the start is a saddle";
    let problem = on_curvature()
        .with_bounds(array![START - 1.0], array![30.0])
        .with_problem_size(100_000, 1)
        .with_fallback_policy(FallbackPolicy::Disabled);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| {
        if rho[0] > START {
            return Err(EstimationError::TrialPointRefused { reason: reason.to_string() });
        }
        Ok(growing(rho[0]))
    });
    let error = problem
        .run(&mut objective, "refused trials")
        .expect_err("the criterion falls at the start")
        .to_string();
    assert!(error.contains("refused by the objective") && error.contains(reason), "{error}");
}

#[test]
fn an_accepted_step_forgets_the_refusals_before_it() {
    let ledger = AcceptedStepLedger::default();
    assert_eq!(ledger.refused_since_accepted(), None);
    ledger.note_refusal("no mode");
    ledger.note_refusal("a saddle");
    let last_reason = "a saddle".to_string();
    assert_eq!(ledger.refused_since_accepted(), Some(RefusedTrials { count: 2, last_reason }));
    report_accepted_trial_3017(&ledger, 0);
    assert_eq!(ledger.refused_since_accepted(), None);
}

/// A well at 1 and a step up to a plateau at 6, `10⁸` high. At −0.5 the slope leads towards the
/// step and the curvature is negative, so the first trial goes as far as the box lets it. There
/// the criterion is level, and the solver claims an optimum before it compares the two values.
/// The search doesn't end above its start (#3279).
#[test]
fn a_level_trial_above_the_start_is_not_where_a_search_ends_3279() {
    let start = array![-0.5];
    let shelf = |rho: &Array1<f64>| {
        let off = rho[0] - 1.0;
        let well = (-0.5 * off * off).exp();
        let step = (rho[0] - 6.0).tanh();
        let rise = 1.0 - step * step;
        let gradient = array![1.0e8 * (off * well + rise)];
        let bend = array![[1.0e8 * ((1.0 - off * off) * well - 2.0 * step * rise)]];
        evaluation(1.0e8 * (1.0 + step - well), gradient, Some(bend))
    };
    let problem = analytic(1, Derivative::Analytic)
        .with_bounds(array![-5.0], array![60.0])
        .with_initial_rho(start.clone());
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(shelf(rho)));
    let capability = objective.capability();
    let outcome = run_outer_with_plan(
        &mut objective,
        &problem.config(),
        "a plateau",
        &capability,
        &plan(&capability),
        false,
    );
    let end = match outcome.expect("an end") {
        PlanRunOutcome::DominatedPlateau(declined) => declined.incumbent,
        PlanRunOutcome::Converged(end) | PlanRunOutcome::Exhausted(end) => end,
    };
    assert!(objective.asked.iter().any(|(_, rho)| rho[0] > 30.0), "the plateau was never tried");
    assert!(end.final_value <= shelf(&start).cost, "ended at {}, {}", end.rho, end.final_value);
}

/// A walk that stops without a claim leaves the lowest point it knows: its last one, or the stall
/// guard's where that is lower. The fit once lost it and returned a point 7·10⁴ higher (#2953).
/// What the guard knows of a wall is about its own point and goes with that one only (#3400).
#[test]
fn a_stopped_walk_leaves_its_lowest_point_2953() {
    let last = (6.907748424675003, -5.907172032664134e5);
    for (best, left, walls) in [
        (None, last, 0),
        (Some((6.5, -5.95e5, 3)), (6.5, -5.95e5), 3),
        (Some((6.0, -5.0e5, 5)), last, 0),
        (Some((last.0, last.1, 4)), last, 4),
    ] {
        let stopped = Solution {
            final_point: array![last.0],
            final_value: last.1,
            final_gradient: Some(array![8.259e-2]),
            final_hessian: None,
            final_gradient_norm: Some(8.259e-2),
            final_step_norm: None,
            stationarity_kind: opt::StationarityKind::ProjectedGradient,
            iterations: 7,
            func_evals: 48,
            grad_evals: 48,
            hess_evals: 48,
            termination: TerminationReason::TrustRegionRejectFloor {
                radius: 1.0e-12,
                floor: 1.0e-12,
                consecutive_rejections: 40,
                grad_norm: 8.259e-2,
            },
        };
        let guard = best.map(|(point, value, wall_refusals)| CostStallExit {
            rho: array![point],
            value,
            grad_norm: 0.3,
            iterations: 5,
            claim: StationarityClaim::None,
            probe_scale: None,
            rank_boundary: None,
            wall_refusals,
        });
        let plan = plan(&on_curvature().capability());
        let result = stopped_run_checkpoint("a walk", "its floor", stopped, guard, plan);
        assert_eq!((result.rho[0], result.final_value), left);
        assert_eq!((result.iterations, result.domain_wall_refusals), (7, walls));
        assert!(!result.solver_claimed_convergence());
        let own = matches!(result.origin, OuterResultOrigin::Solver);
        assert_eq!(own, left == last, "{:?}", result.origin);
        assert!(!own || result.solver_termination.is_some());
    }
}

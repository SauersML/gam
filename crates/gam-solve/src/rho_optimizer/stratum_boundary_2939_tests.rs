//! A criterion that prices `½·ln μ` for every eigenvalue its rank rule keeps is another function
//! on each side of the point where the rule drops one. A search started on one side refuses the
//! trials on the other. When it can go no further it ends there, the seed loop takes it across if
//! the criterion is lower there, and otherwise the refusal says what it was pinned by (#2939).

use super::*;
use ndarray::array;

/// Where the rule drops the eigenvalue.
const EDGE: f64 = 2.0;

/// `½(ρ₀ − 4)² + ½(ρ₁ − 1)²`, and before the edge `½·ln μ` for an eigenvalue `μ = 2.05 − ρ₀` that
/// is kept down to 0.05. Beyond the edge the criterion is `above` higher. The kept side falls
/// towards the edge and has no stationary point.
fn split(rho: &Array1<f64>, above: f64) -> OuterEval {
    let away = rho - &array![4.0, 1.0];
    let smooth = 3.0e4 + 0.5 * away.dot(&away);
    if rho[0] >= EDGE {
        return evaluation(smooth + above, away, None);
    }
    let kept = EDGE - rho[0] + 0.05;
    evaluation(smooth + 0.5 * kept.ln(), away - &array![0.5 / kept, 0.0], None)
}

fn by_count(rho: &Array1<f64>) -> CriterionRank {
    CriterionRank::single(if rho[0] < EDGE { 56 } else { 55 })
}

/// Two decisions, whose sum is the same on both sides (#3436).
fn by_atom(rho: &Array1<f64>) -> CriterionRank {
    CriterionRank::per_component(if rho[0] < EDGE { vec![28, 28] } else { vec![29, 27] })
}

/// The size of the fit that was pinned: 195,780 rows.
fn problem() -> OuterProblem {
    analytic(2, Derivative::Unavailable)
        .with_prefer_gradient_only(true)
        .with_problem_size(195_780, 56)
        .with_tolerance(OuterConfig::default().tolerance)
        .with_bounds(Array1::from_elem(2, -20.0), Array1::from_elem(2, 20.0))
        .with_initial_rho(array![0.0, 0.0])
}

/// A search from the kept side, and of every request whether it was beyond the edge and whether
/// it asked for a derivative.
fn searched(
    rank: fn(&Array1<f64>) -> CriterionRank,
    above: f64,
) -> (Result<OuterResult, EstimationError>, Vec<(bool, bool)>) {
    let problem = problem();
    let formula = |rho: &Array1<f64>| Ok(split(rho, above));
    let mut objective = problem.closed_form(formula).ranked(rank);
    let outcome = problem.run(&mut objective, "a rank that drops");
    let asked = objective.asked.iter();
    (outcome, asked.map(|(order, rho)| (rho[0] >= EDGE, *order != OuterEvalOrder::Value)).collect())
}

/// Beyond the edge the criterion is 3 higher, more than what the search has when it first tries
/// there and less than what it would have at the bottom of the other side. It stops at its first
/// run of refused trials, none of which was asked for a derivative, and the optimum on the other
/// side is certified. The same holds where the rank moves from one term to another.
#[test]
fn a_pinned_search_crosses_after_one_run_of_refused_trials_2939() {
    let ranks: [fn(&Array1<f64>) -> CriterionRank; 2] = [by_count, by_atom];
    for rank in ranks {
        let (outcome, asked) = searched(rank, 3.0);
        let found = outcome.expect("the optimum on the other side");
        let certificate = found.criterion_certificate.as_ref().expect("its certificate");
        assert!(certificate.certifies() && found.rho[0] >= EDGE, "{}", found.rho);

        let crossing = asked.iter().position(|request| *request == (true, true));
        let before = &asked[..crossing.expect("the seed loop crosses")];
        let refused = before.iter().position(|(beyond, _)| *beyond).expect("a refused trial");
        assert!(before[refused..].iter().all(|request| *request == (true, false)), "{asked:?}");
    }
}

/// Beyond the edge the criterion is 12 higher, above all the search has seen: nothing crosses,
/// and nothing is certified.
#[test]
fn a_search_pinned_below_the_other_side_says_so_2939() {
    let (outcome, asked) = searched(by_count, 12.0);
    assert!(!asked.contains(&(true, true)), "{asked:?}");
    let runs = asked.split(|(beyond, _)| !beyond);
    let refused = runs.map(<[_]>::len).filter(|length| *length > 0).last();
    let refusal = outcome.expect_err("a slope").to_string();
    let said = format!("rank_boundary=[kept_rank=56, refused_trials={}, ", refused.expect("some"));
    assert!(refusal.contains(&said), "{said}: {refusal}");
    assert!(refusal.contains("claimed_converged=false"), "{refusal}");
}

/// The point just before the edge where a search is pinned with a large slope, and a trial beyond.
fn pinned() -> (Array1<f64>, Array1<f64>) {
    (array![1.99965, 0.4549], array![2.011981138, 0.457077141])
}

fn guard_at(incumbent: &Array1<f64>) -> (CostStallGuard, Arc<Mutex<Option<CostStallExit>>>) {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::default();
    let mut guard = CostStallGuard::new(&problem().config(), Arc::clone(&exit));
    let told = split(incumbent, 3.0);
    let slope = told.gradient.dot(&told.gradient).sqrt();
    guard.observe_seed(incumbent, told.cost, 1.0e-6, slope);
    (guard, exit)
}

/// What becomes of a trial: refused for its rank, with a value that much above the incumbent's;
/// not evaluated; or answered, and not taken.
enum Trial {
    OtherRank(f64),
    Failed,
    Answered,
}

/// A run of trials refused for their rank ends the search at its incumbent once a model promises
/// nothing more (#3018), and at once when the criterion is lower there. A trial that failed for
/// another reason may be mended by another step, so a run that holds one goes on (#1426). An
/// answered trial starts the count again. None of them moves the incumbent.
#[test]
fn a_run_of_trials_of_another_rank_ends_the_search_2939() {
    use Trial::{Answered, Failed, OtherRank};
    let (incumbent, beyond) = pinned();
    for (trials, promised, counted) in [
        (vec![OtherRank(1.0), OtherRank(1.0), OtherRank(1.0)], NO_MODEL_DECREASE, Some(3)),
        (vec![OtherRank(-1.0)], ADAPTING_DECREASE, Some(1)),
        (vec![OtherRank(1.0), Answered, OtherRank(1.0)], NO_MODEL_DECREASE, Some(1)),
        (vec![Failed, OtherRank(1.0), OtherRank(1.0)], NO_MODEL_DECREASE, None),
    ] {
        let (mut guard, exit) = guard_at(&incumbent);
        let (best, accepted) = (guard.best_value(), guard.accepted_iters());
        let mut verdict = CostStallVerdict::Continue;
        for (index, trial) in trials.iter().enumerate() {
            assert!(matches!(verdict, CostStallVerdict::Continue), "{index} of {counted:?}");
            let last = index + 1 == trials.len();
            let promised = if last { promised } else { ADAPTING_DECREASE };
            match trial {
                OtherRank(above) => {
                    let (rank, value) = (CriterionRank::single(56), best + above);
                    let resolution = guard.value_resolution(value, &Default::default());
                    verdict =
                        guard.observe_off_stratum(&beyond, rank, value, resolution, promised);
                }
                Failed => verdict = guard.observe_infeasible(&beyond, promised),
                Answered => guard.observe_feasible_probe(),
            }
        }
        assert_eq!((guard.best_value(), guard.accepted_iters()), (best, accepted));
        let published = exit.lock().expect("no panic").clone();
        match counted {
            Some(refused) => {
                assert!(matches!(verdict, CostStallVerdict::FlatValleyStall { .. }), "{refused}");
                assert_eq!(guard.stuck_escapes(), 0);
                let published = published.expect("the incumbent");
                assert_eq!((&published.rho, published.value), (&incumbent, best));
                assert!(!published.claim.converged(), "{published:?}");
                let told = published.rank_boundary.expect("what pinned the search");
                assert_eq!(told.kept_rank, CriterionRank::single(56));
                assert_eq!(told.refused_trials, refused);
                assert!(published.grad_norm > told.band, "{told:?}");
            }
            None => {
                assert!(matches!(verdict, CostStallVerdict::StuckKeepDescending { .. }));
                assert_eq!(guard.stuck_escapes(), 1);
                assert!(published.is_none_or(|published| published.rank_boundary.is_none()));
            }
        }
    }
}

/// A line search that gives up at its incumbent was pinned by the rank if every trial since the
/// last answered one was refused for it. The value of a trial already asked for counts as an
/// answer too.
#[test]
fn a_line_search_that_gives_up_names_the_rank_that_pinned_it_2939() {
    let (incumbent, beyond) = pinned();
    let told = split(&incumbent, 12.0);
    let mut objective =
        problem().closed_form(|rho: &Array1<f64>| Ok(split(rho, 12.0))).ranked(by_count);
    let (guard, _) = guard_at(&incumbent);
    let start = OuterIncumbent { rho: incumbent.clone(), cost: told.cost, gradient: told.gradient };
    let mut bridge = OuterFirstOrderBridge {
        cost_stall: Some(guard),
        incumbent: Some(start),
        stratum_rank: Some(by_count(&incumbent)),
        stratum_probe: Some(Arc::default()),
        ..first_order_bridge(&mut objective, 2)
    };
    let before = array![1.998, 0.455];
    let pinned_by = |bridge: &OuterFirstOrderBridge<'_>, point: &Array1<f64>| {
        bridge.terminal_rank_boundary(point).map(|told| told.refused_trials)
    };
    assert_eq!(pinned_by(&bridge, &incumbent), None);

    let refusal = bridge.eval_cost(&beyond).expect_err("another rank");
    assert!(refusal.is_recoverable());
    assert_eq!(pinned_by(&bridge, &incumbent), Some(1));
    assert_eq!(pinned_by(&bridge, &array![0.0, 0.0]), None);

    let guard = bridge.cost_stall.as_mut().expect("the guard");
    guard.observe_infeasible(&beyond, ADAPTING_DECREASE);
    for (trial, answered, counted) in [
        (array![2.012, 0.458], false, None),
        (before.clone(), true, None),
        (array![2.013, 0.459], false, Some(1)),
        (before, true, None),
    ] {
        assert_eq!(bridge.eval_cost(&trial).is_ok(), answered, "{trial}");
        assert_eq!(pinned_by(&bridge, &incumbent), counted, "{trial}");
    }
}

// Child module of `run::multistart` (see the `#[path]` declaration there).
#![cfg(test)]

use super::*;
use gam_runtime::resource::MemoryGovernor;
use ndarray::array;
use std::time::{Duration, Instant};

type Certified = Result<CertifiedOuterResult, EstimationError>;

/// One outer coordinate in `[−8, 8]`, searched from `start`.
fn starting_at(start: f64, curvature: Derivative) -> OuterProblem {
    OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(curvature)
        .with_initial_rho(array![start])
        .with_bounds(array![-8.0], array![8.0])
}

/// `1 + ½(1 + s·tanh(ρ + 2s)) − 2·exp(−(ρ − c)²/2)`: about 1 at the edge that `−s` points to, where
/// it certifies with its slope out of the box, and about 0 in the well at `c`.
fn railed_and_well(rho: f64, side: f64, centre: f64) -> OuterEval {
    let well = (-(rho - centre).powi(2) / 2.0).exp();
    let sech = 1.0 / (rho + side * 2.0).cosh();
    let value = 1.0 + 0.5 * (1.0 + side * (rho + side * 2.0).tanh()) - 2.0 * well;
    let slope = 0.5 * side * sech * sech + 2.0 * (rho - centre) * well;
    evaluation(value, array![slope], None)
}

/// From 0 a search ends at the lower edge; from 3.5 or 4, in the well at 6.
fn railed(rho: f64) -> OuterEval {
    railed_and_well(rho, 1.0, 6.0)
}

/// `3 + ½(ρ − 2)²`: every start certifies the one optimum.
fn convex(rho: f64) -> OuterEval {
    evaluation(3.0 + 0.5 * (rho - 2.0).powi(2), array![rho - 2.0], Some(array![[1.0]]))
}

/// The search of `formula` that `problem` describes, and how many evaluations it asked for.
fn searched(problem: &OuterProblem, formula: impl Fn(f64) -> OuterEval) -> (Certified, usize) {
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(formula(rho[0])));
    let found = problem.run_certified(&mut objective, "one start");
    (found, objective.asked.len())
}

/// The start of `problem` and one at every level of `levels`, each searched by `run`.
fn multistart<R: Send>(
    problem: &OuterProblem,
    levels: &[f64],
    run: impl Fn(usize, OuterProblem) -> (Certified, R) + Sync,
) -> MultistartOutcome<R> {
    problem
        .run_certified_multistart(levels, "several starts", 0, 1, |index, start, _| {
            run(index, start)
        })
        .expect("every start has an outcome")
}

fn published<R>(outcome: &MultistartOutcome<R>) -> &CertifiedOuterResult {
    let winner = outcome.winner.expect("a start certifies");
    outcome.outcomes[winner].as_ref().expect("the winner is certified")
}

fn not_certified(index: usize) -> EstimationError {
    EstimationError::RemlOptimizationFailed(format!("planted: {index} did not certify"))
}

/// The value at a start bounds nothing: the one that begins above the edge's value is the one that
/// reaches the well. So every start is searched, on a worker of the pool: a lane outside it would
/// be served only after the workers' own jobs (#3466).
#[test]
fn every_start_is_searched_and_the_lowest_optimum_is_published_2359() {
    for (side, centre, level) in [(1.0, 6.0, 4.0), (-1.0, -5.0, -2.0)] {
        let problem = starting_at(0.0, Derivative::Unavailable);
        let outcome = multistart(&problem, &[level], |index, start| {
            assert!(rayon::current_thread_index().is_some(), "start {index} is on no worker");
            let (found, asked) = searched(&start, |rho| railed_and_well(rho, side, centre));
            assert!(asked > 0, "start {index} was not searched");
            (found, ())
        });
        assert!(outcome.outcomes.iter().all(Result::is_ok));
        assert_eq!((outcome.seeds.len(), outcome.winner), (2, Some(1)));
        let (rho, value) = (published(&outcome).rho()[0], published(&outcome).final_value());
        assert!((rho - centre).abs() < 0.1 && value < 1.0e-3, "{value} at {rho}");
    }
}

/// The problem's own start comes first, then the levels in their order, each within the box and
/// none twice; and each run searches from its own alone. Where none certifies, nothing is
/// published, and the refusal names every start with the reason it ended on.
#[test]
fn each_multistart_run_searches_its_own_seed_alone_2359() {
    let problem = starting_at(0.0, Derivative::Unavailable);
    assert_eq!(problem.multistart_seeds(None, &[]).expect("its start"), [array![0.0]]);
    let starts = [array![0.0], array![4.0], array![8.0]];
    let outcome = multistart(&problem, &[4.0, 0.0, f64::INFINITY], |index, start| {
        let alone = start.multistart_seeds(None, &[]).expect("its start");
        assert_eq!(alone, [starts[index].clone()]);
        (Err(not_certified(index)), ())
    });
    assert_eq!(outcome.seeds, starts);
    assert_eq!(outcome.winner, None);
    let refusal = outcome.refusal("several starts").to_string();
    let places = starts.iter().enumerate().map(|(index, start)| {
        let verdict = "not certified [EstimationError::RemlOptimizationFailed]";
        let entry = format!("seed {index} rho={:?}: {verdict}", start.to_vec());
        assert!(refusal.contains(&format!("planted: {index} did not certify")), "{refusal}");
        refusal.find(&entry).unwrap_or_else(|| panic!("no {entry} in {refusal}"))
    });
    assert!(places.is_sorted(), "{refusal}");
}

#[test]
fn a_search_that_does_not_certify_never_wins_2359() {
    let problem = starting_at(0.0, Derivative::Unavailable);
    let outcome = multistart(&problem, &[4.0], |index, start| match index {
        1 => (Err(not_certified(index)), ()),
        _ => (searched(&start, railed).0, ()),
    });
    assert_eq!(outcome.winner, Some(0));
    assert!(published(&outcome).final_value() > 0.99, "{}", published(&outcome).final_value());
}

/// What is published is a function of the runs' results alone, bit for bit: not of the order they
/// end in, of the pool, or of how many searches the memory budget admits at once. A search is
/// granted its whole working set, or, where nothing runs beside it, starts without a grant; it
/// never takes less. All of them read the memory that was available before the first one started.
#[test]
fn the_published_start_depends_on_no_schedule_2359() {
    let problem = starting_at(0.0, Derivative::Unavailable);
    let levels = [3.5, 4.0];
    let (whole, available) = (1_000, 123_456_789);
    let read = |outcome: &MultistartOutcome<()>| {
        let found = published(outcome);
        (outcome.winner, found.rho()[0].to_bits(), found.final_value().to_bits())
    };
    let outside = read(&multistart(&problem, &levels, |_, start| (searched(&start, railed).0, ())));
    for (budget, width, reversed) in [
        (16 * whole, 3, false),
        (16 * whole, 3, true),
        (16 * whole, 1, false),
        (16 * whole, 12, false),
        (whole + whole / 2, 3, false),
        (10, 3, false),
    ] {
        let governor = MemoryGovernor::with_budget_bytes(budget);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(width).build().expect("a pool");
        let grants = Mutex::new(Vec::new());
        let outcome = pool.install(|| {
            problem.run_certified_multistart_on(
                &governor,
                &levels,
                "a schedule",
                available,
                whole,
                &|index, start, lane| {
                    assert_eq!(lane.serial_available_bytes(), available);
                    grants.lock().expect("grants").push(lane.granted_bytes());
                    let turn = if reversed { 3 - index } else { index + 1 };
                    std::thread::sleep(Duration::from_millis(30 * turn as u64));
                    (searched(&start, railed).0, ())
                },
            )
        });
        let outcome = outcome.expect("every start has an outcome");
        assert_eq!(read(&outcome), outside, "budget {budget}, width {width}");
        assert!(outcome.lanes <= width);
        let together = budget == 16 * whole && width > 1;
        assert_eq!(outcome.most_live > 1, together, "budget {budget}, width {width}");
        let grants = grants.into_inner().expect("grants");
        assert_eq!(grants[0], if budget < whole { 0 } else { whole });
        assert!(grants.iter().all(|&grant| grant == whole || grant == 0), "{grants:?}");
        assert!(!together || !grants.contains(&0), "{grants:?}");
    }
}

/// What a search makes of an earlier fit's point (#3002). On the same inputs, and where the
/// criterion has the value the earlier fit recorded, the point stands without an iteration. With
/// another value it belongs to another criterion, and the search runs as if it had not been told.
/// On other inputs a single search keeps its start, and a multistart takes the point as one more:
/// here one that leads to the edge, which doesn't raise what is published.
#[test]
fn an_earlier_fit_is_resumed_joined_or_passed_over_3002() {
    use gam_problem::custom_family::{WarmStart, WarmStartOutcome};
    let read = |found: &CertifiedOuterResult| {
        (found.rho()[0], found.final_value(), found.iterations())
    };
    let alone = |problem: &OuterProblem| {
        read(&searched(problem, railed).0.unwrap_or_else(|refusal| panic!("{refusal}")))
    };
    let among = |problem: &OuterProblem| {
        let outcome = multistart(problem, &[4.0], |_, start| (searched(&start, railed).0, ()));
        (read(published(&outcome)), outcome.seeds)
    };
    let problem = starting_at(0.0, Derivative::Unavailable);
    let (edge, (well, starts)) = (alone(&problem), among(&problem));
    let (rho, value, _) = alone(&starting_at(4.0, Derivative::Unavailable));
    assert!(edge.1 > value + 0.5, "a single search ends at {edge:?}");

    let earlier = |rho: f64, value: f64, same_inputs: bool| WarmStart {
        theta: array![rho],
        beta: array![0.0],
        value,
        same_inputs,
        outcome: Default::default(),
    };
    let told = |earlier: &WarmStart| problem.clone().with_warm_start(earlier);
    let passed_over = |earlier: &WarmStart| {
        matches!(earlier.recorded(), Some(WarmStartOutcome::NotUsed(_)))
    };

    let same = earlier(rho, value, true);
    assert_eq!(alone(&told(&same)), (rho, value, 0));
    assert_eq!(same.recorded(), Some(WarmStartOutcome::Resumed));
    assert_eq!(among(&told(&same)), ((rho, value, 0), vec![array![rho]]));

    let another_criterion = earlier(rho, value + 0.25, true);
    assert_eq!(alone(&told(&another_criterion)), edge);
    assert!(passed_over(&another_criterion));
    assert_eq!(among(&told(&another_criterion)), (well, starts.clone()));

    let other_inputs = earlier(rho, value, false);
    assert_eq!(alone(&told(&other_inputs)), edge);
    assert!(passed_over(&other_inputs));

    let at_the_edge = earlier(-6.0, 1.0, false);
    let (warm, joined) = among(&told(&at_the_edge));
    assert_eq!(joined, [starts, vec![array![-6.0]]].concat());
    assert!(warm.1 <= well.1 + outer_value_agreement_bound(well.1, warm.1), "{warm:?}, {well:?}");
    assert_eq!(at_the_edge.recorded(), Some(WarmStartOutcome::JoinedMultistart));
}

/// Four starts on one lane: each begins beside the one finished payload that can still be
/// published, and the ledger carries that payload's grant beside the search's own.
#[test]
fn a_serial_multistart_holds_one_finished_payload_and_charges_it_3238() {
    let (whole, budget) = (1_000, 16_000);
    let governor = MemoryGovernor::with_budget_bytes(budget);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool");
    let payloads = Arc::new(());
    let problem = starting_at(0.0, Derivative::Unavailable);
    let outcome = pool.install(|| {
        problem.run_certified_multistart_on(
            &governor,
            &[3.5, 4.0, -2.0],
            "one lane",
            0,
            whole,
            &|index, start, _| {
                let held = Arc::strong_count(&payloads) - 1;
                assert_eq!(held, usize::from(index > 0), "start {index}");
                let reserved = budget - governor.remaining_bytes();
                assert_eq!(reserved, whole * (1 + held), "start {index}");
                (searched(&start, railed).0, (index, Arc::clone(&payloads)))
            },
        )
    });
    let outcome = outcome.expect("every start has an outcome");
    assert_eq!((outcome.seeds.len(), outcome.lanes), (4, 1));
    assert_eq!(outcome.winner, Some(outcome.payload.0), "the payload is the winner's");
    assert_eq!(Arc::strong_count(&payloads), 2, "no other payload is left");
    assert_eq!(governor.remaining_bytes(), budget, "nor any grant");
}

/// Every order in which `runs` runs can end.
fn every_order(runs: usize) -> Vec<Vec<usize>> {
    (0..runs).fold(vec![Vec::new()], |orders, last| {
        let with_the_last = |order: &Vec<usize>| {
            let inserted = |at: usize| [&order[..at], &[last], &order[at..]].concat();
            (0..=order.len()).map(inserted).collect::<Vec<_>>()
        };
        orders.iter().flat_map(with_the_last).collect()
    })
}

/// Over every outcome of four starts and every order they can end in, with and without a
/// statistical resolution: where a start that would end at or above the floor of its time is
/// released instead, the winner stays the same, and its payload (the first start's where none
/// certifies) is never dropped on the way (#3238). In the order of the starts at most one finished
/// payload is held. A tie goes to the earlier start.
#[test]
fn the_published_run_depends_on_no_finishing_order_and_keeps_its_payload() {
    let tau = 0.1;
    let tie = 1.0 + outer_value_agreement_bound(1.0, 1.0) / 2.0;
    // Not certified, a better optimum, one optimum at three values a search may stop at, a worse
    // one.
    let values = [None, Some(0.0), Some(1.0 - tau / 2.0), Some(1.0), Some(tie), Some(2.0)];
    let (rho, hessian) = (array![0.0], array![[1.0]]);
    let run = |value: Option<f64>| {
        value.map(|value| CertifiedRun { value, rho: &rho, hessian: Some(&hessian) })
    };
    let first_of = |values: [f64; 2]| {
        KeepBest::over(None, values.map(|value| run(Some(value)))).winner()
    };
    assert_eq!([[1.0, tie], [tie, 1.0], [1.0, 0.0]].map(first_of), [Some(0), Some(0), Some(1)]);

    let orders = every_order(4);
    let mut releases = 0;
    for (tau, choice) in [None, Some(tau)]
        .into_iter()
        .flat_map(|tau| (0..values.len().pow(4)).map(move |choice| (tau, choice)))
    {
        let outcome: Vec<Option<f64>> = (0..4)
            .map(|start| values[choice / values.len().pow(start) % values.len()])
            .collect();
        let winner = KeepBest::over(tau, outcome.iter().map(|&value| run(value))).winner();
        for order in &orders {
            let mut state: Vec<Option<Option<CertifiedRun<'_>>>> = vec![None; outcome.len()];
            for (ended, &start) in order.iter().enumerate() {
                let floor = KeepBest::of_finished(tau, &state).floor;
                let ends_above = |(floor, value)| value >= floor;
                let released = floor.zip(outcome[start]).is_some_and(ends_above);
                releases += usize::from(released);
                state[start] = Some(run(outcome[start].filter(|_| !released)));
                let kept = KeepBest::of_finished(tau, &state).publishable_payloads(&state);
                let so_far = &order[..=ended];
                let case = || format!("{outcome:?} in the order {so_far:?}, tau {tau:?}");
                assert!(kept[winner.unwrap_or(0)], "{}: {winner:?} is dropped", case());
                if so_far.iter().copied().eq(0..=ended) {
                    let ended = state.iter().zip(&kept).filter(|(run, _)| run.is_some());
                    assert!(ended.filter(|(_, kept)| **kept).count() <= 1, "{}", case());
                }
            }
            let last = KeepBest::of_finished(tau, &state).winner();
            assert_eq!(last, winner, "{outcome:?} in the order {order:?}, tau {tau:?}");
        }
    }
    assert!(releases > 0, "some order releases a start");
}

/// Two starts have certified one optimum. A third, which waits for that with every evaluation,
/// can't reach below it and is released at the next one, as a refusal and not as a run of its own.
#[test]
fn a_certified_quorum_releases_a_seed_that_cannot_beat_it_3325() {
    let problem = starting_at(0.0, Derivative::Analytic).with_problem_size(200, 1);
    let evaluations = Mutex::new([0; 3]);
    let outcome = multistart(&problem, &[1.0, 5.0], |index, start| {
        let quorum = &start.seed_release.as_ref().expect("what may release it").quorum;
        let (found, asked) = searched(&start, |rho| {
            let patience = Instant::now() + Duration::from_secs(120);
            while index == 2 && quorum.floor().is_none() {
                assert!(Instant::now() < patience, "the two others confirm no optimum");
                std::thread::sleep(Duration::from_millis(1));
            }
            convex(rho)
        });
        evaluations.lock().expect("counts")[index] = asked;
        (found, ())
    });
    let (rho, value) = (published(&outcome).rho()[0], published(&outcome).final_value());
    assert!((rho - 2.0).abs() < 1.0e-3 && (value - 3.0).abs() < 1.0e-6, "{value} at {rho}");
    assert!(outcome.outcomes[..2].iter().all(Result::is_ok));
    let released = outcome.outcomes[2].as_ref().err().expect("a released start is not certified");
    assert!(released.is_fatal_outer_evaluation(), "{released}");
    assert!(released.to_string().contains("released"), "{released}");
    let [first, second, third] = evaluations.into_inner().expect("counts");
    assert!(third < first.min(second), "{third} evaluations beside {first} and {second}");
}

/// Without a number of observations there is no resolution at which two ends are one optimum, so
/// no start can be released and each of them certifies. A winner with a minimum in its one
/// coordinate is not followed any further.
#[test]
fn a_start_is_released_only_at_a_known_resolution_3325() {
    for resolved in [false, true] {
        let mut problem = starting_at(0.0, Derivative::Analytic);
        if resolved {
            problem = problem.with_problem_size(200, 1);
        }
        let runs = AtomicUsize::new(0);
        let outcome = multistart(&problem, &[1.0, 5.0], |_, start| {
            runs.fetch_add(1, Ordering::SeqCst);
            assert_eq!(start.seed_release.is_some(), resolved);
            (searched(&start, convex).0, ())
        });
        assert!(outcome.winner.is_some());
        assert!(resolved || outcome.outcomes.iter().all(Result::is_ok));
        assert!(!resolved || runs.into_inner() == 3);
    }
}

/// The criterion of one penalized contrast whose data contradict the penalty, `½[4/t + ln t]` with
/// `t = 10⁻³ + e^{−ρ}`: level towards the infinite penalty, and about 2000 lower at its minimum
/// `ρ = −ln(4 − 10⁻³)`.
fn contradicted_penalty(rho: f64) -> OuterEval {
    let prior = (-rho).exp();
    let total = 1.0e-3 + prior;
    let slope = 0.5 * (1.0 / total - 4.0 / (total * total));
    let bend = 0.5 * (8.0 / total.powi(3) - 1.0 / (total * total));
    let hessian = array![[prior * slope + prior * prior * bend]];
    evaluation(0.5 * (4.0 / total + total.ln()), array![-prior * slope], Some(hessian))
}

/// Three starts certify on one level tail. None of them follows the criterion from its own end:
/// one more run does, from the winner, and its optimum and payload are published. The winner stands
/// with its own where the criterion has no derivatives below `wall`, so that this run certifies
/// nothing lower, and where the run fails before it walks.
#[test]
fn a_multistart_follows_the_criterion_once_from_its_winner() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(Derivative::Analytic)
        .with_problem_size(100_000, 1)
        .with_initial_rho(array![28.0])
        .with_bounds(array![-30.0], array![30.0]);
    let nowhere = f64::NEG_INFINITY;
    for (wall, fails, followed) in
        [(nowhere, false, true), (2.0, false, false), (nowhere, true, false)]
    {
        let ends = Mutex::new(Vec::new());
        let outcome = multistart(&problem, &[29.0, 27.5], |_, start| {
            let mut objective = start.build_objective(
                (),
                |_: &mut (), rho: &Array1<f64>| Ok(contradicted_penalty(rho[0]).cost),
                move |_: &mut (), rho: &Array1<f64>| {
                    let told = contradicted_penalty(rho[0]);
                    Ok(if rho[0] < wall { OuterEval::infeasible(1) } else { told })
                },
                None::<fn(&mut ())>,
            );
            let last = ends.lock().expect("ends").len() == 3;
            let found = if fails && last {
                Err(not_certified(3))
            } else {
                start.run_certified(&mut objective, "a level tail")
            };
            let end = found.as_ref().ok().map(|found| found.rho()[0]);
            ends.lock().expect("ends").push(end);
            (found, end)
        });
        let ends = ends.into_inner().expect("ends");
        assert_eq!(ends.len(), 4, "three starts and one run from the winner: {ends:?}");
        assert!(ends[..3].iter().flatten().all(|&end| end > 27.0), "{ends:?}");
        let rho = published(&outcome).rho()[0];
        assert_eq!(outcome.payload, Some(rho), "the payload is the published run's");
        if followed {
            assert!((rho + (4.0_f64 - 1.0e-3).ln()).abs() < 1.0e-2, "{rho}");
        } else {
            assert!(rho > 27.0 && ends[3].is_none(), "{rho}, {ends:?}");
        }
    }
}

/// A start is released when its lowest value and the least value of its own quadratic models over
/// the box `[−8, 8]` all stay above the floor. Each row is a floor, the evaluations at `ρ = 0`
/// before the one in question, each as value, slope and curvature, and whether that one is let
/// through.
#[test]
fn a_seed_is_released_only_when_its_own_evidence_stays_above_the_quorum_3325() {
    let near = (1.5, 0.1, Some(1.0));
    for (floor, told, admitted) in [
        // The model's least value is 1.495.
        (Some(1.0), vec![near], false),
        (None, vec![near], true),
        (Some(1.0), vec![], true),
        // The model falls to −0.5.
        (Some(1.0), vec![(1.5, 2.0, Some(1.0))], true),
        // An earlier value, or the model at the lowest value, is below the floor.
        (Some(1.0), vec![(0.5, 0.0, Some(1.0)), near], true),
        (Some(1.0), vec![(1.2, 1.0, Some(1.0)), near], true),
        // A negative curvature falls to −31.3 at the edge, a slight one to 1.388.
        (Some(1.0), vec![(1.5, 0.1, Some(-1.0))], true),
        (Some(1.0), vec![(1.5, 0.01, Some(-1.0e-3))], false),
        // Without a curvature the model bounds nothing.
        (Some(1.0), vec![(1.5, 0.1, None)], true),
    ] {
        let quorum = Arc::new(SeedQuorum::new());
        if let Some(floor) = floor {
            quorum.set_floor(floor, "a start");
        }
        let handle = SeedReleaseHandle { quorum, seed: 7 };
        let mut script = told.iter().chain(std::iter::repeat(&near));
        let mut inner =
            starting_at(0.0, Derivative::Analytic).closed_form(|_: &Array1<f64>| {
                let &(value, slope, bend) = script.next().expect("it repeats");
                let hessian = bend.map(|bend: f64| array![[bend]]);
                Ok(evaluation(value, array![slope], hessian))
            });
        let mut guarded = handle.guard(&mut inner, (array![-8.0], array![8.0]), "a start");
        let origin = array![0.0];
        for _ in &told {
            assert!(guarded.eval(&origin).is_ok(), "{floor:?}, {told:?}");
        }
        let next = guarded.eval(&origin);
        assert_eq!(next.is_ok(), admitted, "{floor:?}, {told:?}");
        if let Err(released) = next {
            assert!(released.is_fatal_outer_evaluation(), "{released}");
            assert!(guarded.eval_cost(&origin).is_err(), "a released start stays released");
        }
    }
}

/// Two certified runs are one optimum when their values and both Hessians' `½|δᵀHδ|` lie within the
/// certificate's tolerance. Equal values in two wells are not, nor is a run without a Hessian.
#[test]
fn a_quorum_needs_one_optimum_not_one_value_3325() {
    let tau = 1.0 / 400.0;
    let (at, curvature) = (array![2.0], array![[1.0]]);
    let optimum = CertifiedRun { value: 3.0, rho: &at, hessian: Some(&curvature) };
    let beside = |value: f64, rho: f64, hessian: Option<&Array2<f64>>| {
        same_optimum(&optimum, &CertifiedRun { value, rho: &array![rho], hessian }, tau)
    };
    let tolerance = beside(3.0 + 1.0e-4, 2.05, Some(&curvature)).expect("one optimum");
    assert!((tolerance - tau).abs() < 1.0e-6, "{tolerance}");
    assert_eq!(beside(3.0, 4.0, Some(&curvature)), None);
    assert_eq!(beside(3.01, 2.0, Some(&curvature)), None);
    assert_eq!(beside(3.0, 2.0, None), None);
}

/// A worker that waits at a join inside a live search can steal a lane. If that lane waited for the
/// search's grant, it would hold up the very worker the search needs. So a lane that is refused
/// beside a live search retires at once, and the search's end starts it again.
#[test]
fn a_lane_refused_beside_a_live_search_retires_at_once_2359() {
    let governor = MemoryGovernor::with_budget_bytes(1_500);
    let admission = LaneAdmission {
        governor: &governor,
        working_set_bytes: 1_000,
        serial_available_bytes: 0,
        lanes: Mutex::default(),
        most_live: AtomicUsize::new(0),
    };
    let live = admission.admit("the first").expect("nothing runs beside it");
    assert!(admission.admit("a second").is_none());
    assert_eq!(admission.release(vec![(None::<()>, live)]), 1);
    let again = admission.admit("the second").expect("the budget is free");
    assert_eq!(again.granted_bytes(), 1_000);
    assert_eq!(admission.release(vec![(None::<()>, again)]), 0);
}

/// `−exp(−(ρ − 3)²/2) − 2·exp(−(ρ + 5)²/2)`.
fn two_wells(rho: f64) -> OuterEval {
    let (mut value, mut slope, mut bend) = (0.0, 0.0, 0.0);
    for (depth, centre) in [(1.0, 3.0), (2.0, -5.0)] {
        let at: f64 = rho - centre;
        let well = depth * (-at * at / 2.0).exp();
        value -= well;
        slope += at * well;
        bend += (1.0 - at * at) * well;
    }
    evaluation(value, array![slope], Some(array![[bend]]))
}

/// A face below a certified minimum proves a lower basin, and the optimum of the search from there
/// is published. A face above it starts no search.
#[test]
fn a_face_below_a_certified_minimum_publishes_the_basin_it_leads_to_1561() {
    use crate::model_types::FaceSearch;
    let search = |start: f64| {
        let problem = starting_at(start, Derivative::Analytic).with_problem_size(300, 1);
        let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(two_wells(rho[0])));
        problem.run(&mut objective, "two wells")
    };
    for (face, optimum, lower) in [(-6.0, -5.0, true), (0.0, 3.0, false)] {
        let first = search(2.5).expect("the upper well");
        assert!((first.rho[0] - 3.0).abs() < 0.01, "{}", first.rho);
        let (published, probe) = probe_face_for_a_lower_basin(
            &mut (),
            first,
            array![face],
            |_, rho| Ok(two_wells(rho[0]).cost),
            |_, start| search(start[0]),
        )
        .expect("the probe");
        let second = probe.expect("a certified search is probed").second_search;
        let certified = matches!(second, FaceSearch::Certified { published: true, .. });
        assert_eq!(certified, lower, "from {face}: {second:?}");
        assert_eq!(second == FaceSearch::NotRun, !lower, "from {face}: {second:?}");
        assert!((published.rho[0] - optimum).abs() < 0.01, "from {face}: {}", published.rho);
    }
}

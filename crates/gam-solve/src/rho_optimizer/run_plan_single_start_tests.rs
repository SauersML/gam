// A child of `run_plan_tests`: where a search starts. It is one point, what the caller gives, else
// what the data suggest, else zero, moved into the box; and the search is one walk from it.

use super::*;
use gam_problem::custom_family::WarmStart;
use ndarray::array;

/// `½|ρ − center|²`.
fn bowl(center: &Array1<f64>, rho: &Array1<f64>) -> OuterEval {
    let away = rho - center;
    evaluation(0.5 * away.dot(&away), away, Some(Array2::eye(rho.len())))
}

/// The first request is for a derivative at the start itself, with either solver.
#[test]
fn a_search_starts_at_a_point_of_its_box() {
    let unit = |curvature: Derivative| analytic(1, curvature).with_bounds(array![0.0], array![1.0]);
    let suggested = analytic(2, Derivative::Analytic)
        .with_bounds(array![-2.0, -2.0], array![2.0, 2.0])
        .with_heuristic_log_lambdas(vec![1.5, 9.0]);
    for (problem, start) in [
        (suggested, array![1.5, 2.0]),
        (unit(Derivative::Analytic).with_initial_rho(array![2.0]), array![1.0]),
        (unit(Derivative::Unavailable).with_initial_rho(array![2.0]), array![1.0]),
    ] {
        let center = Array1::from_elem(start.len(), 0.25);
        let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(bowl(&center, rho)));
        problem.run(&mut objective, "a bowl").expect("its minimum is in the box");
        let (order, first) = &objective.asked[0];
        assert!(*order != OuterEvalOrder::Value && *first == start, "{order:?} at {first}");
    }
}

/// Once a search has been at the optimum it asks about nothing far from it. Searches from a grid of
/// starts, all of which ended at one optimum, once took most of the time.
#[test]
fn a_search_is_one_walk() {
    let (center, start) = (array![1.0, -1.0, 0.5], array![4.0, 4.0, -4.0]);
    let off = |rho: &Array1<f64>| (2.0 * bowl(&center, rho).cost).sqrt();
    let problem = analytic(3, Derivative::Analytic).with_initial_rho(start.clone());
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(bowl(&center, rho)));
    let end = problem.run(&mut objective, "a bowl").expect("one minimum");
    assert!(off(&end.rho) < 1.0e-4, "{}", end.rho);
    let walk: Vec<f64> = objective.asked.iter().map(|(_, rho)| off(rho)).collect();
    let arrived = walk.iter().position(|&off| off < 1.0e-3).expect("the optimum is reached");
    assert!(walk[arrived..].iter().all(|&later| later < 0.5 * off(&start)), "{walk:?}");
}

#[test]
fn a_search_of_fewer_coordinates_than_the_kernels_own_is_refused() {
    let problem = analytic(1, Derivative::Unavailable).with_psi_dim(2);
    let mut objective =
        problem.closed_form(|rho: &Array1<f64>| Ok(bowl(&Array1::zeros(rho.len()), rho)));
    let refusal = problem.run(&mut objective, "two of one").expect_err("no layout").to_string();
    assert!(refusal.contains("invalid outer theta layout"), "{refusal}");
}

/// The coefficients of an earlier fit are installed at the point they were found at, to the last
/// bit, and nowhere else. A search that starts there has them before its first evaluation.
#[test]
fn an_earlier_fit_gives_its_coefficients_to_its_own_point() {
    let (theta, beta) = (array![1.0, 2.0], array![7.5, 8.5, 9.5]);
    let problem = analytic(2, Derivative::Analytic);
    let formula = |rho: &Array1<f64>| Ok(bowl(&Array1::zeros(2), rho));
    let config = OuterConfig {
        initial_inner_seed: Some(BoundInnerSeed { theta: theta.clone(), beta: beta.clone() }),
        ..OuterConfig::default()
    };
    for (point, own) in [
        (array![1.0_f64.next_up(), 2.0], false),
        (theta.clone(), true),
        (array![-1.0, 2.0], false),
    ] {
        let mut objective = problem.closed_form(formula);
        install_matching_initial_inner_seed(&mut objective, &config, &point, "an earlier fit")
            .expect("installed or left out");
        assert_eq!(objective.mode, own.then(|| beta.clone()), "at {point}");
    }

    let value = formula(&theta).map(|told| told.cost).expect("a value");
    let outcome = Default::default();
    let earlier = WarmStart { theta, beta: beta.clone(), value, same_inputs: true, outcome };
    let mut objective = problem.closed_form(formula);
    let outcome = problem.with_warm_start(&earlier).run(&mut objective, "an earlier fit");
    assert_eq!(objective.began_from, Some(beta), "{:?}", outcome.err());
}

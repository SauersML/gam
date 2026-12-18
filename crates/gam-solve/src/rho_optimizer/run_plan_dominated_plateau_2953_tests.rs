//! A certified optimum that an evaluated state beats is not published (#2596, #2627). The search
//! goes on from that state, and where nothing certifies in the optimum's place, the refusal
//! reports it (#2953).
//!
//! Every criterion here is flat at 0, where a search certifies at once, and falls away from it. A
//! search from below that stops short leaves a lower state, which the search from 0 then carries,
//! as a later attempt carries what the ones before it have seen.

use super::*;
use gam_math::special::{logistic, softplus};
use gam_problem::DominanceRefusalKind;
use ndarray::array;

/// `−10·exp(−2u²)` with `u = ρ₀ + 3.5`.
fn well(rho: &Array1<f64>) -> OuterEval {
    let off = rho[0] + 3.5;
    let value = -10.0 * (-2.0 * off * off).exp();
    let hessian = array![[-value * (4.0 - 16.0 * off * off)]];
    evaluation(value, array![-4.0 * value * off], Some(hessian))
}

/// The well under a shallow bowl, so that the flat top is a minimum with a curvature of its own.
fn well_in_a_bowl(rho: &Array1<f64>) -> OuterEval {
    let OuterEval { cost, gradient, hessian, .. } = well(rho);
    let cost = cost + 0.5e-3 * rho[0] * rho[0];
    evaluation(cost, gradient + 1.0e-3 * rho, hessian.map(|hessian| hessian + 1.0e-3))
}

/// The well on a ridge: no gradient leads off `ρ₁ = 0`, and the criterion falls to both sides.
fn well_on_a_ridge(rho: &Array1<f64>) -> OuterEval {
    let along = well(rho);
    let bend = along.hessian.expect("the well has one")[[0, 0]];
    let hessian = array![[bend, 0.0], [0.0, -4.0]];
    let gradient = array![along.gradient[0], -4.0 * rho[1]];
    evaluation(along.cost - 2.0 * rho[1] * rho[1], gradient, Some(hessian))
}

/// `−q + 0.005q²` with `q ≈ max(0, −1 − ρ)`: below a knee it falls at an almost even slope.
fn slope(rho: &Array1<f64>) -> OuterEval {
    let depth = 0.05 * softplus(-(rho[0] + 1.0) / 0.05);
    let fall = logistic(-(rho[0] + 1.0) / 0.05) * (1.0 - 0.01 * depth);
    evaluation(-depth + 0.005 * depth * depth, array![fall], None)
}

/// A search from `start`, by gradients unless `second_order`, over a criterion that has a Hessian.
fn from(start: Array1<f64>, second_order: bool) -> OuterProblem {
    let face = Array1::from_elem(start.len(), 6.0);
    analytic(start.len(), Derivative::Analytic)
        .with_prefer_gradient_only(!second_order)
        .with_fallback_policy(FallbackPolicy::Disabled)
        .with_bounds(-&face, face)
        .with_initial_rho(start)
}

/// How many iterations the search of `problem` takes to certify when no budget binds it.
fn unbounded(problem: &OuterProblem, formula: fn(&Array1<f64>) -> OuterEval) -> usize {
    let problem = problem.clone().with_max_iter(200);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(formula(rho)));
    let found = problem.run(&mut objective, "no budget").expect("the bottom of the well");
    assert!((found.rho[0] + 3.5).abs() < 0.01, "{}", found.rho);
    found.iterations
}

/// The configuration of a search from 0 that carries the state where the search of `problem` stops
/// short.
fn above_the_stop(problem: &OuterProblem, objective: &mut dyn OuterObjective) -> OuterConfig {
    let config = problem.config();
    let capability = primary_capability_for_config(objective.capability(), &config, "a well");
    let the_plan = plan(&capability);
    let stopped =
        run_outer_with_plan(objective, &config, "a well", &capability, &the_plan, false);
    let PlanRunOutcome::Exhausted(stop) = stopped.expect("the search runs") else {
        panic!("the budget doesn't bind");
    };
    OuterConfig {
        initial_rho: Some(Array1::zeros(stop.rho.len())),
        carried_checkpoint: Some(carried_checkpoint_of(&stop)),
        ..config
    }
}

fn search_from_the_top(
    problem: &OuterProblem,
    objective: &mut dyn OuterObjective,
) -> Result<OuterResult, EstimationError> {
    let config = above_the_stop(problem, objective);
    run_outer(objective, &config, "a well")
}

/// A criterion that may refuse a request, by its order, its point, and the points answered before
/// the last reset, whose inner state a solve from scratch may not find again.
struct Refusing<F, R> {
    criterion: ClosedForm<F>,
    refuse: R,
    earlier: Vec<Array1<f64>>,
    since_reset: Vec<Array1<f64>>,
}

impl<F, R> Refusing<F, R>
where
    F: FnMut(&Array1<f64>) -> Result<OuterEval, EstimationError>,
    R: FnMut(OuterEvalOrder, &Array1<f64>, &[Array1<f64>]) -> Option<EstimationError>,
{
    fn new(criterion: ClosedForm<F>, refuse: R) -> Self {
        Self { criterion, refuse, earlier: Vec::new(), since_reset: Vec::new() }
    }
}

impl<F, R> OuterObjective for Refusing<F, R>
where
    F: FnMut(&Array1<f64>) -> Result<OuterEval, EstimationError>,
    R: FnMut(OuterEvalOrder, &Array1<f64>, &[Array1<f64>]) -> Option<EstimationError>,
{
    fn capability(&self) -> OuterCapability {
        self.criterion.capability()
    }

    fn eval_cost(&mut self, rho: &Array1<f64>) -> Result<f64, EstimationError> {
        self.eval_with_order(rho, OuterEvalOrder::Value).map(|told| told.cost)
    }

    fn eval(&mut self, rho: &Array1<f64>) -> Result<OuterEval, EstimationError> {
        self.eval_with_order(rho, OuterEvalOrder::ValueGradientHessian)
    }

    fn eval_with_order(
        &mut self,
        rho: &Array1<f64>,
        order: OuterEvalOrder,
    ) -> Result<OuterEval, EstimationError> {
        if let Some(refusal) = (self.refuse)(order, rho, &self.earlier) {
            return Err(refusal);
        }
        self.since_reset.push(rho.clone());
        self.criterion.eval_with_order(rho, order)
    }

    fn reset(&mut self) {
        self.earlier.append(&mut self.since_reset);
    }

    fn seed_inner_state(&mut self, beta: &Array1<f64>) -> Result<SeedOutcome, EstimationError> {
        self.criterion.seed_inner_state(beta)
    }
}

fn no_way_back() -> EstimationError {
    EstimationError::TrialPointRefused { reason: "no way back to this mode".to_string() }
}

/// Below the knee the slope is the same everywhere and the minimum is beyond the box, so nothing
/// certifies there within one iteration. The refusal names both states, their gap, how the search
/// from the lower one ended, and what its certificate said.
#[test]
fn a_beaten_optimum_is_reported_where_nothing_certifies_in_its_place_2953() {
    let problem = analytic(1, Derivative::Unavailable)
        .with_bounds(array![-50.0], array![6.0])
        .with_initial_rho(array![-2.0])
        .with_max_iter(1);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(slope(rho)));
    let refusal = search_from_the_top(&problem, &mut objective).expect_err("nothing certifies");
    let EstimationError::DominatedCertifiedPlateau {
        kind,
        plateau_rho,
        plateau_value,
        incumbent_rho,
        incumbent_value,
        gap,
        band,
        continuation,
        terminal_refusal,
        ..
    } = refusal
    else {
        panic!("another refusal: {refusal}");
    };
    assert_eq!(kind, DominanceRefusalKind::DominanceUnresolved);
    assert_eq!((plateau_rho, plateau_value), (vec![0.0], slope(&array![0.0]).cost));
    assert!((-49.0..-1.5).contains(&incumbent_rho[0]), "{incumbent_rho:?}");
    assert!(incumbent_value < plateau_value - 0.5, "{incumbent_value}, {plateau_value}");
    assert!(band > 0.0 && gap > 0.5 && gap > band, "{gap} against {band}");
    let ended = ["exhausted at objective", "declined another certified optimum at objective"];
    assert!(ended.iter().any(|end| continuation.starts_with(end)), "{continuation}");
    let of_its_own = matches!(*terminal_refusal, EstimationError::RemlDidNotConverge { .. });
    assert!(of_its_own, "{terminal_refusal}");
}

/// A budget one iteration short of the bottom of the well leaves the search from the stop enough
/// to certify it. The iterations are that search's own: the top certified in none.
#[test]
fn the_search_from_the_lower_state_certifies_and_is_published_2953() {
    let problem = analytic(1, Derivative::Unavailable)
        .with_bounds(array![-6.0], array![6.0])
        .with_initial_rho(array![-3.9]);
    let problem = problem.clone().with_max_iter(unbounded(&problem, well) - 1);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(well(rho)));
    let found = search_from_the_top(&problem, &mut objective)
        .unwrap_or_else(|refusal| panic!("{refusal}"));
    assert!((found.rho[0] + 3.5).abs() < 1.0e-3 && found.iterations > 0, "{}", found.rho);
}

/// On the ridge the search from the lower state certifies the bottom of the well by its gradient,
/// and the certificate with the Hessian refuses it as a saddle. When the search from the point
/// below the saddle can't even start, that is the reason given; a failure of the evaluation itself
/// ends the fit as what it is.
#[test]
fn a_saddle_that_cannot_be_left_is_reported_as_one_2953() {
    let problem = from(array![-3.9, 0.0], false).with_max_iter(200);
    let mut calm = problem.closed_form(|rho: &Array1<f64>| Ok(well_on_a_ridge(rho)));
    let capability = calm.capability();
    let screened = run_outer_with_plan(
        &mut calm,
        &problem.config(),
        "a ridge",
        &capability,
        &plan(&capability),
        false,
    );
    let PlanRunOutcome::Converged(saddle) = screened.expect("the search runs") else {
        panic!("the gradient vanishes at the bottom of the well");
    };
    assert!((saddle.rho[0] + 3.5).abs() < 1.0e-3 && saddle.rho[1] == 0.0, "{}", saddle.rho);
    assert!(saddle.iterations >= 2);
    let problem = problem.with_max_iter(saddle.iterations - 1);

    for fatal in [false, true] {
        let mut refusals = 0;
        let criterion = problem.closed_form(|rho: &Array1<f64>| Ok(well_on_a_ridge(rho)));
        // The first reset after a step off the ridge is that of the search from below the saddle.
        let refuse = |_: OuterEvalOrder, _: &Array1<f64>, earlier: &[Array1<f64>]| {
            if earlier.iter().all(|rho| rho[1] == 0.0) {
                return None;
            }
            refusals += 1;
            Some(if fatal {
                EstimationError::fatal_outer_evaluation("a ridge", no_way_back())
            } else {
                no_way_back()
            })
        };
        let mut objective = Refusing::new(criterion, refuse);
        let refusal = search_from_the_top(&problem, &mut objective).expect_err("a saddle");
        assert!(refusals > 0);
        if fatal {
            assert!(refusal.is_fatal_outer_evaluation(), "{refusal}");
            assert!(refusal.to_string().contains("no way back"), "{refusal}");
            continue;
        }
        let EstimationError::DominatedCertifiedPlateau {
            kind,
            plateau_rho,
            incumbent_rho,
            gap,
            band,
            continuation,
            terminal_refusal,
            ..
        } = refusal
        else {
            panic!("another refusal: {refusal}");
        };
        assert_eq!(kind, DominanceRefusalKind::IncumbentUnescapableSaddle);
        assert_eq!(plateau_rho, [0.0, 0.0]);
        assert!((incumbent_rho[0] + 3.5).abs() < 1.0e-3 && incumbent_rho[1] == 0.0);
        assert!(band > 0.0 && gap > 5.0 && gap > band, "{gap} against {band}");
        assert!(continuation.starts_with("certified at objective"), "{continuation}");
        let reason = terminal_refusal.to_string();
        assert!(reason.contains("SaddleEscape reseed could not run"), "{reason}");
    }
}

/// The lower state beats the optimum by the value it was stored with, also where it can't be
/// evaluated again. A fit that has no other way to search is refused, with both reasons; one that
/// goes on with the declared Hessian certifies the bottom of the well, and the beaten optimum is
/// on its record.
#[test]
fn a_lower_state_that_cannot_be_evaluated_again_still_counts_2953() {
    let first_order = from(array![-3.7], false).with_problem_size(1_000, 1);
    let second_order = from(array![-3.7], true).with_problem_size(1_000, 1);
    let by_gradients = unbounded(&first_order, well);
    let by_hessian = unbounded(&second_order, well);
    assert!(by_hessian < by_gradients, "one budget stops only the first: {by_hessian}");

    let searched = |problem: &OuterProblem, limit: usize| {
        let mut refusals = 0;
        let refuse = |_: OuterEvalOrder, rho: &Array1<f64>, earlier: &[Array1<f64>]| {
            let refused = refusals < limit && earlier.contains(rho);
            refusals += usize::from(refused);
            refused.then(no_way_back)
        };
        let criterion = problem.closed_form(|rho: &Array1<f64>| Ok(well(rho)));
        let mut objective = Refusing::new(criterion, refuse);
        let outcome = search_from_the_top(problem, &mut objective);
        (outcome, refusals)
    };

    let alone = first_order.clone().with_max_iter(by_gradients - 1);
    let (outcome, refusals) = searched(&alone, usize::MAX);
    let refusal = outcome.expect_err("the top is beaten");
    let EstimationError::DominatedCertifiedPlateau {
        kind,
        plateau_rho,
        plateau_value,
        incumbent_rho,
        incumbent_value,
        gap,
        band,
        continuation,
        terminal_refusal,
        ..
    } = refusal
    else {
        panic!("another refusal: {refusal}");
    };
    assert_eq!(kind, DominanceRefusalKind::DominanceUnresolved);
    assert_eq!((plateau_rho, plateau_value), (vec![0.0], well(&array![0.0]).cost));
    assert!((incumbent_rho[0] + 3.5).abs() < 0.5, "{incumbent_rho:?}");
    assert_eq!(incumbent_value, well(&Array1::from_vec(incumbent_rho)).cost);
    assert_eq!(gap, plateau_value - incumbent_value);
    assert!(band > 0.0 && gap > 5.0 && gap > band, "{gap} against {band}");
    let asked_again = "re-evaluating the checkpoint at its own rho was refused";
    assert!(continuation.contains(asked_again), "{continuation}");
    assert!(continuation.contains("no way back"), "{continuation}");
    assert!(terminal_refusal.is_trial_point_infeasible(), "{terminal_refusal}");
    assert!(refusals >= 2, "by the comparison and by the certificate: {refusals}");

    let followed = first_order
        .with_fallback_policy(FallbackPolicy::Automatic)
        .with_max_iter(by_hessian);
    let (outcome, refusals) = searched(&followed, 1);
    let found = outcome.unwrap_or_else(|refusal| panic!("{refusal}"));
    assert!((found.rho[0] + 3.5).abs() < 1.0e-3, "{}", found.rho);
    assert_eq!(refusals, 1);
    let beaten = found.dominated_plateau.expect("the record of the top");
    assert!(beaten.plateau_rho[0].abs() < 0.5 && beaten.gap > 5.0, "{beaten:?}");
    assert_eq!(beaten.plateau_value, well(&array![beaten.plateau_rho[0]]).cost);
}

/// Where the search from the lower state can't start, it ends at that state, and the optimum it was
/// to replace is not taken in its place: not by that search, nor by the next attempt, whose
/// Hessian is refused in the well (#2980).
#[test]
fn a_beaten_optimum_is_not_published_by_a_later_search_2953() {
    let problem = from(array![-3.7], false).with_problem_size(1_000, 1);
    let budget = unbounded(&problem, well_in_a_bowl) - 1;
    for fallback in [FallbackPolicy::Disabled, FallbackPolicy::Automatic] {
        let next_attempt = matches!(fallback, FallbackPolicy::Automatic);
        let problem = problem.clone().with_fallback_policy(fallback).with_max_iter(budget);
        let (mut returns, mut hessians) = (0, 0);
        let refuse = |order: OuterEvalOrder, rho: &Array1<f64>, earlier: &[Array1<f64>]| {
            let in_the_well = order == OuterEvalOrder::ValueGradientHessian && rho[0] < -1.0;
            let back = order != OuterEvalOrder::Value && returns == 0 && earlier.contains(rho);
            hessians += usize::from(in_the_well);
            returns += usize::from(back && !in_the_well);
            (in_the_well || back).then(no_way_back)
        };
        let criterion = problem.closed_form(|rho: &Array1<f64>| Ok(well_in_a_bowl(rho)));
        let mut objective = Refusing::new(criterion, refuse);
        let refusal = search_from_the_top(&problem, &mut objective).expect_err("the top is beaten");
        let EstimationError::DominatedCertifiedPlateau {
            plateau_rho,
            incumbent_rho,
            incumbent_value,
            gap,
            band,
            continuation,
            ..
        } = refusal
        else {
            panic!("another refusal: {refusal}");
        };
        assert!(plateau_rho[0] > -1.0, "{plateau_rho:?}");
        assert!((incumbent_rho[0] + 3.5).abs() < 0.5, "{incumbent_rho:?}");
        assert!(band > 0.0 && gap > 5.0 && gap > band, "{gap} against {band}");
        assert_eq!(returns, 1);
        if next_attempt {
            assert!(hessians > 0, "the next attempt asks for the Hessian in the well");
        } else {
            let stop = DominanceContinuationStop::Exhausted { final_value: incumbent_value };
            assert_eq!(continuation, stop.to_string());
        }
    }
}

/// A state carried from another criterion is compared by the value this one gives it, asked for
/// once: the top is recorded at −20 and beats nothing.
#[test]
fn a_carried_state_is_priced_by_the_criterion_that_judges_it_2953() {
    let problem = from(array![-3.7], false).with_problem_size(1_000, 1).with_max_iter(200);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(well(rho)));
    let capability = objective.capability();
    let the_plan = plan(&capability);
    let carried = OuterResult::new(array![0.0], -20.0, 0, false, the_plan);
    let config = OuterConfig { carried_checkpoint: Some(carried), ..problem.config() };
    let outcome =
        run_outer_with_plan(&mut objective, &config, "a well", &capability, &the_plan, true);
    let PlanRunOutcome::Converged(found) = outcome.expect("the search runs") else {
        panic!("the bottom of the well is below the top");
    };
    assert!((found.rho[0] + 3.5).abs() < 1.0e-3, "{}", found.rho);
    assert_eq!(objective.asked.iter().filter(|(_, rho)| rho[0] == 0.0).count(), 1);
}

/// A gradient is a measurement at a point. The search from the lower state moves it, and the state
/// takes its value and its gradient from where it is then: a gradient of the place before would
/// have let a slope pass for the difference of two measurements.
#[test]
fn a_lower_state_is_measured_where_it_stands_2953() {
    let problem = analytic(1, Derivative::Unavailable)
        .with_bounds(array![-6.0], array![6.0])
        .with_initial_rho(array![-3.9])
        .with_max_iter(1);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(well(rho)));
    let capability = objective.capability();
    let mut lowest = |searched_on: bool| {
        let config = above_the_stop(&problem, &mut objective);
        let the_plan = plan(&capability);
        let context = "a well";
        let outcome = run_outer_with_plan(
            &mut objective,
            &config,
            context,
            &capability,
            &the_plan,
            searched_on,
        );
        let PlanRunOutcome::DominatedPlateau(beaten) = outcome.expect("the search runs") else {
            panic!("one iteration doesn't reach the bottom of the well");
        };
        beaten.incumbent
    };
    let (stop, mut lower) = (lowest(false), lowest(true));
    assert!(lower.final_value < stop.final_value, "{} from {}", lower.rho, stop.rho);
    let here = well(&lower.rho);
    let measured = lower.final_measurement.as_ref().expect("a gradient-based search");
    assert!(measured.is_at(&lower.rho), "{} for {}", measured.rho(), lower.rho);
    assert_eq!((measured.value(), measured.gradient()[0]), (here.cost, here.gradient[0]));

    assert!(here.gradient[0].abs() > 0.1, "{}", here.gradient);
    let refusal =
        certify_outer_optimality(&mut objective, &problem.config(), "a well", &mut lower)
            .expect_err("a slope");
    assert!(refusal.to_string().contains("NOT STATIONARY"), "{refusal}");
}

/// Two gradients at one point, 3 from the certificate's own evaluation and 0.5 from a search whose
/// inner solve was cut short, are not a measure of their noise: the 2.5 between them widens no
/// bound.
#[test]
fn a_second_gradient_at_the_same_point_widens_no_bound_3531() {
    let problem = analytic(1, Derivative::Unavailable);
    let mut objective =
        problem.closed_form(|_: &Array1<f64>| Ok(evaluation(1.0, array![3.0], None)));
    let mut claim = OuterResult::new(array![0.5], 1.0, 1, true, plan(&objective.capability()));
    claim.final_measurement =
        Some(OuterFirstOrderMeasurement::new(array![0.5], 1.0, array![0.5]));
    for fidelity in [CertificationFidelity::Screening, CertificationFidelity::Mint] {
        let refusal = certify_outer_optimality_with_fidelity(
            &mut objective,
            &problem.config(),
            "two gradients",
            &mut claim,
            fidelity,
        )
        .expect_err("a slope of 3");
        assert!(refusal.to_string().contains("NOT STATIONARY"), "{fidelity:?}: {refusal}");
    }
}

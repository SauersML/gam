// Child module of `rho_optimizer::flat_tail` (see the `#[path]` declaration there).
#![cfg(test)]

use super::super::run::own_certified_point_again;
use super::{FlatTail, nothing_ahead, slope_size, walk_tails};
use crate::estimate::EstimationError;
use crate::estimate::outer_eval_capture::{
    InnerResidualCharge, InnerResidualSource, RhoGradientParts, record_certificate_inner_residual,
    record_certificate_parts,
};
use crate::rho_optimizer::bridges::evaluate_with_certificate_evidence;
use crate::rho_optimizer::{
    CertifiedOuterResult, DeclaredHessianForm, Derivative, EfsEval, HessianValue, OuterEval,
    OuterEvalOrder, OuterObjective, OuterProblem, OuterResult, plan,
};
use ndarray::{Array1, array};

/// The REML criterion of one penalized contrast `θ` with estimate `θ̂` and sampling variance
/// `s²`, under the penalty `λθ²`: `½[θ̂²/(s² + 1/λ) + ln(s² + 1/λ)]`. It levels off as
/// `λ → ∞`, where the penalty holds `θ` at zero, and has its minimum at
/// `1/λ = θ̂² − s²` when `θ̂² > s²`, at `λ = ∞` otherwise.
fn contrast(rho: f64, estimate_sq: f64, variance: f64) -> (f64, f64, f64) {
    let prior = (-rho).exp();
    let total = variance + prior;
    let value = 0.5 * (estimate_sq / total + total.ln());
    let slope = 0.5 * (1.0 / total - estimate_sq / (total * total));
    let bend = 0.5 * (2.0 * estimate_sq / total.powi(3) - 1.0 / (total * total));
    (value, -prior * slope, prior * slope + prior * prior * bend)
}

/// Hand `run` the sum of `contrasts` (`θ̂²` and `s²` of each) on `rows` observations, started
/// from `start`, and return its answer with the number of derivative evaluations. The
/// criterion refuses the points where `refuses` holds, and none without it. A refusal leaves
/// the inner problem in a mode whose values are 3000 higher, until a reset.
fn on_contrasts<R>(
    contrasts: Vec<(f64, f64)>,
    rows: usize,
    start: Array1<f64>,
    refuses: Option<fn(&Array1<f64>) -> bool>,
    run: impl FnOnce(&OuterProblem, &mut dyn OuterObjective) -> R,
) -> (R, usize) {
    let dim = contrasts.len();
    let problem = OuterProblem::new(dim)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_problem_size(rows, dim)
        .with_initial_rho(start)
        .with_bounds(Array1::from_elem(dim, -30.0), Array1::from_elem(dim, 30.0));
    let terms = move |rho: &Array1<f64>| -> Vec<(f64, f64, f64)> {
        rho.iter()
            .zip(&contrasts)
            .map(|(&rho, &(estimate_sq, variance))| contrast(rho, estimate_sq, variance))
            .collect()
    };
    let value_terms = terms.clone();
    let mut obj = problem.build_objective(
        (0usize, 0.0_f64),
        move |state: &mut (usize, f64), rho: &Array1<f64>| {
            Ok(state.1 + value_terms(rho).iter().map(|term| term.0).sum::<f64>())
        },
        move |state: &mut (usize, f64), rho: &Array1<f64>| {
            state.0 += 1;
            if refuses.is_some_and(|refuses| refuses(rho)) {
                state.1 = 3000.0;
                return Ok(OuterEval::infeasible(rho.len()));
            }
            let terms = terms(rho);
            Ok(OuterEval {
                cost: state.1 + terms.iter().map(|term| term.0).sum::<f64>(),
                gradient: terms.iter().map(|term| term.1).collect(),
                hessian: HessianValue::Dense(ndarray::Array2::from_diag(
                    &terms.iter().map(|term| term.2).collect::<Array1<f64>>(),
                )),
                inner_beta_hint: None,
            })
        },
        Some(|state: &mut (usize, f64)| state.1 = 0.0),
        None::<fn(&mut (usize, f64), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    if refuses.is_some() {
        obj = obj.with_terminal_eval_order(OuterEvalOrder::ValueAndGradient);
    }
    let answer = run(&problem, &mut obj);
    (answer, obj.state.0)
}

/// Search the same criterion from `start` to a certified point.
fn search(
    contrasts: Vec<(f64, f64)>,
    rows: usize,
    start: Array1<f64>,
) -> (Result<CertifiedOuterResult, EstimationError>, usize) {
    on_contrasts(contrasts, rows, start, None, |problem, obj| {
        problem.run_certified(obj, "penalized contrast")
    })
}

/// One look at the tails of `start`, on 100,000 rows: the lower state the walk ends at and how
/// far it lies below `start`, or `None` where the walk finds no lower one.
fn one_look(
    contrasts: Vec<(f64, f64)>,
    start: Array1<f64>,
    refuses: Option<fn(&Array1<f64>) -> bool>,
) -> Option<(Array1<f64>, f64)> {
    one_look_counted(contrasts, start, refuses).0
}

/// [`one_look`] with the number of its evaluations, the one at `start` included.
fn one_look_counted(
    contrasts: Vec<(f64, f64)>,
    start: Array1<f64>,
    refuses: Option<fn(&Array1<f64>) -> bool>,
) -> (Option<(Array1<f64>, f64)>, usize) {
    on_contrasts(contrasts, 100_000, start.clone(), refuses, |problem, obj| {
        let (at_start, evidence) = evaluate_with_certificate_evidence(true, || {
            obj.eval_with_order(&start, OuterEvalOrder::ValueGradientHessian)
        });
        let at_start = at_start.expect("the start evaluates");
        let plan = plan(&obj.capability());
        let mut point = OuterResult::new(start.clone(), at_start.cost, 0, true, plan);
        point.final_hessian = at_start.hessian.materialize_dense().expect("a dense Hessian");
        point.final_parts = evidence.parts;
        point.record_measurement_at_rho(at_start.cost, at_start.gradient);
        match walk_tails(obj, &problem.config(), "tails", &point, None) {
            FlatTail::Falls { rho, value } => Some((rho, at_start.cost - value)),
            FlatTail::Settled | FlatTail::Minimum => None,
        }
    })
}

/// From a reset state this criterion prices no derivatives before its value, like an inner solve
/// that reaches their tighter tolerance only from the mode the value left. The certificate asks
/// in that order, so the return to its point must too.
#[test]
fn the_certified_point_is_taken_again_in_the_certificates_order() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_problem_size(100, 1);
    let mut obj = problem
        .build_objective(
            true,
            |fresh: &mut bool, rho: &Array1<f64>| {
                *fresh = false;
                Ok(contrast(rho[0], 4.0, 1.0).0)
            },
            |fresh: &mut bool, rho: &Array1<f64>| {
                if *fresh {
                    return Err(EstimationError::RemlOptimizationFailed("too far".to_string()));
                }
                let (cost, slope, bend) = contrast(rho[0], 4.0, 1.0);
                Ok(OuterEval {
                    cost,
                    gradient: array![slope],
                    hessian: HessianValue::Dense(array![[bend]]),
                    inner_beta_hint: None,
                })
            },
            Some(|fresh: &mut bool| *fresh = true),
            None::<fn(&mut bool, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        )
        .with_terminal_eval_order(OuterEvalOrder::ValueAndGradient);
    let plan = plan(&obj.capability());
    let mut point = OuterResult::new(array![-3.0_f64.ln()], 0.0, 0, true, plan);
    own_certified_point_again(&mut obj, &problem.config(), "tails", &mut point)
        .expect("the certificate evaluated this point");
    assert_eq!(point.final_value, contrast(point.rho[0], 4.0, 1.0).0);
}

/// The data contradict the penalty (`θ̂²/s² = 4000`), and the search starts where the penalty
/// is a constraint: slope and curvature are about `10⁻⁶`, so the start passed both tests and
/// was published, with a criterion 2000 above its minimum.
#[test]
fn a_level_tail_the_criterion_falls_from_is_not_an_optimum() {
    let (value, slope, bend) = contrast(28.0, 4.0, 1.0e-3);
    assert!(
        slope > 0.0 && slope < 1.0e-5 && bend.abs() < 1.0e-5,
        "fixture precondition: the start looks level, slope {slope:e} curvature {bend:e}"
    );
    let (outcome, _) = search(vec![(4.0, 1.0e-3)], 100_000, array![28.0]);
    let found = outcome.expect("the search certifies the minimum");
    let minimum = -(4.0_f64 - 1.0e-3).ln();
    assert!(
        (found.rho()[0] - minimum).abs() < 1.0e-2 && found.final_value() < value - 1000.0,
        "found rho={} value={}, minimum at {minimum}",
        found.rho()[0],
        found.final_value(),
    );
}

/// The start lies on the tail, in the lower half of the interval, and the way down leads to
/// the nearer end. `duchon(x, k = 30)` on 300 rows starts its trend penalty like this:
/// slope 2.4·10⁻³ against a curvature of the same size below zero, and the criterion 37
/// above its minimum. One e-fold gains less than the criterion resolves (`1/(2n)`), so the
/// start was certified.
#[test]
fn a_shelf_next_to_the_nearer_end_is_not_an_optimum() {
    let (estimate_sq, variance) = (80.0 * 8.0_f64.exp(), 8.0_f64.exp());
    let (value, slope, bend) = contrast(1.7, estimate_sq, variance);
    assert!(
        slope > 2.0e-3 && slope < 3.0e-3 && bend < 0.0 && slope + 0.5 * bend < 1.0 / 600.0,
        "fixture precondition: slope {slope:e} curvature {bend:e}"
    );
    let (outcome, _) = search(vec![(estimate_sq, variance)], 300, array![1.7]);
    let found = outcome.expect("the search certifies the minimum");
    let lowest = contrast(-(estimate_sq - variance).ln(), estimate_sq, variance).0;
    assert!(
        value - lowest > 35.0 && found.final_value() - lowest < 1.0 / 600.0,
        "found rho={} value={}, start {value}, minimum {lowest}",
        found.rho()[0],
        found.final_value(),
    );
}

/// The criterion falls by about 2000 from the start, but it refuses every point beyond `ρ = 2`,
/// before its minimum at −1.4. The search from the lower state ends at that wall with a slope
/// left, so it certifies nothing. The start passed every local test and has to stay published:
/// a fit that can be certified must not be lost to a look elsewhere.
#[test]
fn a_certified_point_stands_when_nothing_lower_can_be_certified() {
    let (value, ..) = contrast(28.0, 4.0, 1.0e-3);
    let (outcome, _) = on_contrasts(
        vec![(4.0, 1.0e-3)],
        100_000,
        array![28.0],
        Some(|rho| rho[0] < 2.0),
        |problem, obj| problem.run_certified(obj, "penalized contrast"),
    );
    let found = outcome.expect("the certified start stands");
    assert!(
        found.rho()[0] > 27.0 && (found.final_value() - value).abs() < 1.0e-3,
        "found rho={} value={}, the start has {value}",
        found.rho()[0],
        found.final_value(),
    );
}

/// The contrast is within its noise (`θ̂² = s²/2`), so the infinite penalty is the optimum
/// and stays published; beside it, a contradicted one still comes in. A level coordinate
/// that is right costs a few evaluations, not a walk across the box.
#[test]
fn a_level_tail_the_criterion_rises_from_stays_an_optimum() {
    let (outcome, evaluations) = search(vec![(5.0e-4, 1.0e-3)], 100_000, array![28.0]);
    let kept = outcome.expect("the infinite penalty certifies");
    assert!(kept.rho()[0] >= 28.0 - 1.0e-9, "kept at rho={}", kept.rho()[0]);
    assert!(evaluations <= 16, "{evaluations} evaluations");

    let (outcome, _) = search(vec![(5.0e-4, 1.0e-3), (4.0, 1.0e-3)], 100_000, array![28.0, 28.0]);
    let found = outcome.expect("the search certifies");
    let minimum = -(4.0_f64 - 1.0e-3).ln();
    assert!(
        found.rho()[0] > 15.0 && (found.rho()[1] - minimum).abs() < 1.0e-2,
        "found rho={:?}, the second minimum at {minimum}",
        found.rho()
    );
}

/// Two coordinates on their tails at once. The first gains `6·10⁻⁵` by going on outwards (its
/// contrast is within its noise), more than the criterion resolves (`4·10⁻⁵`), and all of it
/// in the first trial. The second falls by 2000, but shows nothing for the first fifteen
/// e-folds. One look has to go on to where the second one's slope shows, and the search from
/// there has to reach its minimum: the small gain must end neither.
#[test]
fn a_small_gain_on_one_tail_does_not_hide_a_large_one_on_another() {
    let contrasts = vec![(5.0e-4, 1.0e-3), (4.0e5, 100.0)];
    let start = array![15.3, 28.0];
    let (rho, _) = one_look(contrasts.clone(), start.clone(), None).expect("a fall");
    let slope = contrast(rho[1], 4.0e5, 100.0).1;
    assert!(slope > 4.0e-5, "the walk ended at rho={rho:?}, where the second slope is {slope:e}");
    let (outcome, _) = search(contrasts, 100_000, start);
    let found = outcome.expect("the search certifies");
    let minimum = -(4.0e5_f64 - 100.0).ln();
    assert!(
        (found.rho()[1] - minimum).abs() < 1.0e-2,
        "found rho={:?}, the second minimum is at {minimum}",
        found.rho()
    );
}

/// The criterion refuses every point where one coordinate has left its place, so it refuses
/// every trial that moves both, and leaves the inner problem 3000 higher. The other one's fall
/// of 2000 still has to be found, whichever of the two walks first.
#[test]
fn a_refused_trial_does_not_hide_the_fall_along_another_coordinate() {
    let (within, falls) = ((5.0e-4, 1.0e-3), (4.0, 1.0e-3));
    let start = array![28.0, 28.0];
    let first = one_look(vec![within, falls], start.clone(), Some(|rho| rho[0] != 28.0));
    let second = one_look(vec![falls, within], start, Some(|rho| rho[1] != 28.0));
    for (stays, look) in [(0, first), (1, second)] {
        let (rho, fall) = look.expect("a fall");
        let slope = contrast(rho[1 - stays], 4.0, 1.0e-3).1;
        assert!(slope > 1.0e-4 && rho[stays] == 28.0, "rho={rho:?}, {fall} below the start");
    }
}

/// The criterion refuses every point where both coordinates have gone more than eleven e-folds,
/// before the slope of the second shows. Both got through two trials together, so each goes on
/// alone from there: the start, the two trials, the refused one and the one that shows the
/// slope are five evaluations, and walking from the start again would add two.
#[test]
fn the_halves_of_a_refused_group_go_on_from_where_it_got_to() {
    let (look, evaluations) = one_look_counted(
        vec![(5.0e-4, 1.0e-3), (4.0e5, 100.0)],
        array![15.3, 28.0],
        Some(|rho| rho[0] > 26.3 && rho[1] < 17.0),
    );
    let (rho, _) = look.expect("a fall");
    let slope = contrast(rho[1], 4.0e5, 100.0).1;
    assert!(slope > 4.0e-5 && rho[0] == 15.3, "ended at rho={rho:?}, second slope {slope:e}");
    assert_eq!(evaluations, 5);
}

/// The terms of a slope on a penalty of rank one that holds `share` of it.
fn terms(index: usize, share: f64, energy: f64, determinants: f64) -> RhoGradientParts {
    RhoGradientParts {
        index,
        lambda: 1.0,
        block_quadratic: 0.0,
        rank: 1,
        penalty_share: Some(share),
        dim: 1,
        fixed_beta: energy,
        logdet_h: determinants,
        frozen_logdet_h: 0.0,
        mode_response_logdet_h: 0.0,
        logdet_s: 0.0,
        total: energy + determinants,
    }
}

/// Near the heavy end an evaluation that publishes the terms of its slope shows how far inwards no
/// slope can show, and that nothing is left outwards. Within its noise a contrast then takes one
/// trial, where the slope and the rounding of the criterion alone take one each way. A
/// contradicted one takes one trial instead of three to where it falls.
#[test]
fn the_terms_of_a_slope_spare_the_trials_that_cannot_show_one() {
    const WITHIN: (f64, f64) = (5.0e-4, 1.0e-3);
    const FALLS: (f64, f64) = (4.0e5, 100.0);
    fn publish((estimate_sq, variance): (f64, f64), rho: f64) -> bool {
        let (prior, total) = ((-rho).exp(), variance + (-rho).exp());
        let energy = 0.5 * estimate_sq * prior / (total * total);
        record_certificate_parts(&[terms(0, 1.0, energy, -0.5 * prior / total)]);
        false
    }
    let look = |case, publishes| one_look_counted(vec![case], array![28.0], publishes);
    let (within, published) = look(WITHIN, Some(|rho| publish(WITHIN, rho[0])));
    let (within_silent, silent) = look(WITHIN, None);
    assert!(within.is_none() && within_silent.is_none(), "{within:?} {within_silent:?}");
    assert_eq!((published, silent), (2, 3), "evaluations, the start included");

    let (falls, published) = look(FALLS, Some(|rho| publish(FALLS, rho[0])));
    let (falls_silent, silent) = look(FALLS, None);
    for found in [falls, falls_silent] {
        let (rho, _) = found.expect("a fall");
        assert!(contrast(rho[0], FALLS.0, FALLS.1).1 > 4.0e-5, "no slope at {rho:?}");
    }
    assert_eq!((published, silent), (2, 4), "evaluations, the start included");
}

/// Only what cannot show anything is left out: the way out of an end whose terms are small, and
/// neither way where another penalty holds half of the rank, where terms of 0.1 cancel to a slope
/// of zero, also inside the log determinant, or where the criterion falls outwards by more than
/// the band.
#[test]
fn a_way_is_left_out_only_where_nothing_can_show() {
    let (level, room) = (1.0e-4, 20.0);
    let left_out = |part: RhoGradientParts| {
        [-1.0, 1.0].map(|way| nothing_ahead(&part, part.total, way, room, level))
    };
    assert_eq!(left_out(terms(0, 1.0, 1.0e-6, -2.0e-6)), [false, true]);
    assert_eq!(left_out(terms(0, 0.0, 1.0e-6, -2.0e-6)), [true, false]);
    assert_eq!(left_out(terms(0, 0.5, 1.0e-6, -2.0e-6)), [false, false]);
    assert_eq!(left_out(terms(0, 1.0, 1.0e-3, -3.0e-3)), [false, false]);
    let cancelling = terms(0, 1.0, 0.1, -0.1);
    assert_eq!(left_out(cancelling), [false, false]);
    assert_eq!(slope_size(&cancelling, 0.0), 0.2);
    let moving = RhoGradientParts { mode_response_logdet_h: 0.1, ..terms(0, 1.0, 0.0, 0.0) };
    assert_eq!(left_out(moving), [false, false]);
    assert_eq!(slope_size(&moving, 0.0), 0.2);
    assert_eq!(left_out(terms(0, 0.5, 1.0e-14, -2.0e-14)), [true, true]);
}

/// Every value on the way states an error. The criterion falls by 2000: a fall as soon as it is
/// larger than both errors when the values are known to 10 each, and nothing the walk may act
/// on when they are known to 5000.
#[test]
fn a_fall_within_the_error_of_its_values_is_not_a_fall() {
    fn known_to(energy: f64) {
        let source = InnerResidualSource::InnerGradient;
        record_certificate_inner_residual(InnerResidualCharge { energy, source });
    }
    let look = |errs: fn(&Array1<f64>) -> bool| {
        one_look(vec![(4.0, 1.0e-3)], array![28.0], Some(errs))
    };
    let sharp = look(|_| {
        known_to(10.0);
        false
    });
    let blurred = look(|_| {
        known_to(5.0e3);
        false
    });
    assert!(sharp.is_some_and(|(_, fall)| fall > 20.0), "a fall of 2000 was lost");
    assert!(blurred.is_none(), "followed a fall inside the error: {blurred:?}");
}

/// The start is certified, and the criterion falls by about 2000 further along. A search whose
/// answer only starts another one stays there, while the same search on its own goes to the
/// minimum at −1.4.
#[test]
fn a_preliminary_search_stays_at_its_first_certified_point() {
    let end = |preliminary: bool| {
        let (outcome, _) = on_contrasts(
            vec![(4.0, 1.0e-3)],
            100_000,
            array![28.0],
            None,
            |problem, obj| {
                let problem = problem.clone().with_preliminary(preliminary);
                problem.run_certified(obj, "penalized contrast")
            },
        );
        outcome.expect("a certified point").rho()[0]
    };
    let (first, last) = (end(true), end(false));
    assert!(first > 27.0, "the preliminary search left its certified start for rho={first}");
    assert!((last + 1.386).abs() < 0.1, "the final search ended at rho={last}");
}

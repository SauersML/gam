// Child module of `rho_optimizer::smoothing_scan` (see the `#[path]` declaration there).
#![cfg(test)]

use super::{OuterObjective, OuterResult, SmoothingScan, scan_smoothing};
use crate::estimate::EstimationError;
use crate::rho_optimizer::{
    CertifiedOuterResult, DeclaredHessianForm, Derivative, EfsEval, HessianSource, HessianValue,
    OuterEval, OuterPlan, OuterProblem, Solver,
};
use ndarray::{Array1, Array2, array};

/// The sampling variance `s²` of every contrast.
const VARIANCE: f64 = 1.0e-3;

/// The REML criterion of one penalized contrast `θ` with estimate `θ̂` and sampling
/// variance `s²`, under the penalty `λθ²`: `½[θ̂²/(s² + 1/λ) + ln(s² + 1/λ)]`, with its
/// slope and curvature in `ρ = ln λ`. It levels off as `λ → ∞`, where the penalty holds `θ` at zero,
/// and has its minimum at `1/λ = θ̂² − s²` when `θ̂² > s²`, at `λ = ∞` otherwise.
fn contrast(rho: f64, estimate_sq: f64) -> (f64, f64, f64) {
    let prior = (-rho).exp();
    let total = VARIANCE + prior;
    let value = 0.5 * (estimate_sq / total + total.ln());
    let slope = 0.5 * (1.0 / total - estimate_sq / (total * total));
    let bend = 0.5 * (2.0 * estimate_sq / total.powi(3) - 1.0 / (total * total));
    (value, -prior * slope, prior * slope + prior * prior * bend)
}

fn minimum(estimate_sq: f64) -> f64 {
    -(estimate_sq - VARIANCE).ln()
}

/// Run `act` on the sum of `contrasts` (`θ̂²` of each) over `rows` observations, with `start`
/// as the first point, and return its result with the number of evaluations, of the value
/// alone and with derivatives.
fn with_criterion<T>(
    contrasts: Vec<f64>,
    rows: usize,
    start: Array1<f64>,
    act: impl FnOnce(&OuterProblem, &mut dyn OuterObjective) -> T,
) -> (T, usize) {
    let dim = contrasts.len();
    let problem = OuterProblem::new(dim)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_problem_size(rows, dim)
        .with_initial_rho(start)
        .with_bounds(Array1::from_elem(dim, -30.0), Array1::from_elem(dim, 30.0));
    let terms = move |rho: &Array1<f64>| -> Vec<(f64, f64, f64)> {
        rho.iter().zip(&contrasts).map(|(&rho, &square)| contrast(rho, square)).collect()
    };
    let value_terms = terms.clone();
    let mut obj = problem.build_objective(
        0usize,
        move |evaluations: &mut usize, rho: &Array1<f64>| {
            *evaluations += 1;
            Ok(value_terms(rho).iter().map(|term| term.0).sum::<f64>())
        },
        move |evaluations: &mut usize, rho: &Array1<f64>| {
            *evaluations += 1;
            let terms = terms(rho);
            Ok(OuterEval {
                cost: terms.iter().map(|term| term.0).sum::<f64>(),
                gradient: terms.iter().map(|term| term.1).collect(),
                hessian: HessianValue::Dense(Array2::from_diag(
                    &terms.iter().map(|term| term.2).collect::<Array1<f64>>(),
                )),
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut usize)>,
        None::<fn(&mut usize, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let outcome = act(&problem, &mut obj);
    (outcome, obj.state)
}

fn search(
    contrasts: Vec<f64>,
    rows: usize,
    start: Array1<f64>,
) -> (Result<CertifiedOuterResult, EstimationError>, usize) {
    with_criterion(contrasts, rows, start, |problem, obj| {
        problem.run_certified(obj, "penalized contrast")
    })
}

/// A minimum with resolved curvature costs no evaluation. A tail does, on the side it falls
/// from as on the side it levels off to, and so does any point without a Hessian.
#[test]
fn only_a_point_that_shows_no_minimum_is_scanned() {
    for (rows, start, square, minimal) in [
        (300, minimum(4.0), 4.0, true),
        (100_000, minimum(4.0), 4.0, true),
        (100_000, 28.0, 4.0, false),
        (300, 21.2, 4.0, false),
        (100_000, 20.0, 5.0e-4, false),
    ] {
        let (value, slope, bend) = contrast(start, square);
        for measured in [true, false] {
            let (scan, evaluations) =
                with_criterion(vec![square], rows, array![start], |problem, obj| {
                    let plan = OuterPlan {
                        solver: Solver::Arc,
                        hessian_source: HessianSource::Analytic,
                    };
                    let mut point = OuterResult::new(array![start], value, 0, true, plan);
                    point.record_measurement_at_rho(value, array![slope]);
                    point.final_hessian = measured.then(|| array![[bend]]);
                    scan_smoothing(obj, &problem.config(), &point)
                });
            let falls = matches!(
                scan.expect("the criterion is finite everywhere"),
                SmoothingScan::Falls { .. }
            );
            assert_eq!(falls, !minimal && square > VARIANCE, "from {start}, {rows} rows");
            assert_eq!(
                evaluations == 0,
                minimal && measured,
                "from {start}, {rows} rows, Hessian {measured}: {evaluations} evaluations"
            );
        }
    }
}

/// The data contradict the penalty (`θ̂²/s² = 4000`), and the search starts where the penalty
/// is a constraint, with the criterion 2000 above its minimum. From 28 slope and curvature
/// are far below what 100,000 rows resolve. From 21.2 on 300 rows they are just at it: the
/// quadratic model of the point promises more than the resolution over one e-fold, so no
/// test for a level criterion applies either.
#[test]
fn a_point_the_criterion_falls_from_is_not_an_optimum() {
    for (rows, start) in [(100_000, 28.0), (300, 21.2)] {
        let resolution = 0.5 / rows as f64;
        let (value, slope, bend) = contrast(start, 4.0);
        assert!(
            slope > 0.0 && slope < resolution && 0.5 * bend.abs() < resolution,
            "fixture precondition at {start}: slope {slope:e} curvature {bend:e}"
        );
        let (outcome, _) = search(vec![4.0], rows, array![start]);
        let found = outcome.expect("the search certifies the minimum");
        assert!(
            (found.rho()[0] - minimum(4.0)).abs() < 0.1 && found.final_value() < value - 1000.0,
            "from {start}: found rho={} value={}, minimum at {}",
            found.rho()[0],
            found.final_value(),
            minimum(4.0),
        );
        assert!(found.criterion_certificate().lambdas_at_infinity.is_empty());
    }
}

/// The contrast is within its noise (`θ̂² = s²/2`), so the infinite penalty is the optimum:
/// it stays published, and the certificate says that it is infinite. Beside it, a
/// contradicted penalty still comes in.
#[test]
fn a_criterion_that_only_levels_off_is_an_optimum_at_infinity() {
    let (outcome, evaluations) = search(vec![5.0e-4], 100_000, array![20.0]);
    let kept = outcome.expect("the infinite penalty certifies");
    assert!(kept.rho()[0] >= 20.0 - 1.0e-9, "kept at rho={}", kept.rho()[0]);
    assert_eq!(kept.criterion_certificate().lambdas_at_infinity, vec![0]);
    assert!(evaluations <= 24, "{evaluations} evaluations");

    let (outcome, _) = search(vec![5.0e-4, 4.0], 100_000, array![20.0, 28.0]);
    let found = outcome.expect("the search certifies");
    assert!(
        found.rho()[0] > 15.0 && (found.rho()[1] - minimum(4.0)).abs() < 0.1,
        "found rho={:?}, the second minimum at {}",
        found.rho(),
        minimum(4.0)
    );
    assert_eq!(found.criterion_certificate().lambdas_at_infinity, vec![0]);
}

/// Two contradicted penalties on their tails are both found by one scan.
#[test]
fn one_scan_leaves_every_tail() {
    let (outcome, _) = search(vec![4.0, 0.5], 300, array![21.2, 19.2]);
    let found = outcome.expect("the search certifies");
    for (k, square) in [4.0, 0.5].into_iter().enumerate() {
        assert!((found.rho()[k] - minimum(square)).abs() < 0.1, "found rho={:?}", found.rho());
    }
}

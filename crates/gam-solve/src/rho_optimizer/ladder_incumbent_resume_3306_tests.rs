//! #3306 — a degraded plan resumes the lowest state an earlier attempt of the
//! same ladder ended at.
//!
//! The gradient-only BFGS search of the #2898 lifecycle stops under its
//! iteration budget without a claim. The ladder then retries with exact
//! curvature. That retry used to start again at the configured seed and
//! receive BFGS's incumbent only as a comparator, so every accepted BFGS step
//! was discarded: on a binary Bernoulli marginal-slope fit BFGS had reached the
//! certified value to seven digits in ~380 s, and ARC re-searched from the seed.
//!
//! The pin is a curved valley `u = ρ₀ − ρ₁²`,
//! `f = ½·wall·u² + ½·(ρ₁ − 1)²`, whose BFGS walk does not finish in two
//! iterations from `(3, −1)`.

use super::*;
use crate::estimate::outer_eval_capture::{
    InnerResidualCharge, InnerResidualSource, record_certificate_inner_residual,
};
use ndarray::array;

const WALL: f64 = 1.0e2;
const TARGET: f64 = 1.0;

fn valley_eval(rho: &Array1<f64>) -> OuterEval {
    let r1 = rho[1];
    let u = rho[0] - r1 * r1;
    let cross = -2.0 * WALL * r1;
    OuterEval {
        cost: 0.5 * WALL * u * u + 0.5 * (r1 - TARGET) * (r1 - TARGET),
        gradient: array![WALL * u, cross * u + (r1 - TARGET)],
        hessian: HessianValue::Dense(array![
            [WALL, cross],
            [cross, WALL * (4.0 * r1 * r1 - 2.0 * u) + 1.0],
        ]),
        inner_beta_hint: None,
    }
}

/// Every evaluation the search requested, tagged with the plan attempt that
/// requested it. `reset` runs once at the start of each attempt.
#[derive(Default)]
struct Trace {
    attempt: usize,
    evaluations: Vec<(usize, Array1<f64>, f64)>,
}

impl Trace {
    fn record(&mut self, rho: &Array1<f64>) -> OuterEval {
        let eval = valley_eval(rho);
        self.evaluations.push((self.attempt, rho.clone(), eval.cost));
        eval
    }
}

#[test]
fn the_exact_curvature_retry_resumes_the_gradient_only_incumbent_3306() {
    let seed = array![3.0, -1.0];
    let problem = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_prefer_gradient_only(true)
        .with_bounds(Array1::from_elem(2, -20.0), Array1::from_elem(2, 20.0))
        .with_initial_rho(seed.clone())
        .with_max_iter(2);
    let mut obj = problem.build_objective(
        Trace::default(),
        |trace: &mut Trace, rho: &Array1<f64>| Ok(trace.record(rho).cost),
        |trace: &mut Trace, rho: &Array1<f64>| Ok(trace.record(rho)),
        Some(|trace: &mut Trace| trace.attempt += 1),
        None::<fn(&mut Trace, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    // The run's own result is not what this pins: under a two-iteration budget the
    // retry may still refuse. What it must not do is start over at the seed.
    let outcome = problem.run(&mut obj, "gradient-only incumbent resume #3306");
    let trace = &obj.state;
    let attempts: Vec<usize> = {
        let mut seen: Vec<usize> = trace.evaluations.iter().map(|(a, _, _)| *a).collect();
        seen.dedup();
        seen
    };
    assert!(
        attempts.len() >= 2,
        "the gradient-only attempt must stop unclaimed under a two-iteration budget and hand \
         over to the exact-curvature retry; attempts seen: {attempts:?}, outcome: {:?}",
        outcome.as_ref().map(|result| result.plan_used.solver)
    );
    let (first_attempt, retry_attempt) = (attempts[0], attempts[1]);
    let seed_cost = valley_eval(&seed).cost;
    let first_attempt_lowest = trace
        .evaluations
        .iter()
        .filter(|(a, _, _)| *a == first_attempt)
        .map(|(_, _, cost)| *cost)
        .fold(f64::INFINITY, f64::min);
    assert!(
        first_attempt_lowest < seed_cost,
        "the gradient-only attempt must descend from the seed ({seed_cost:e}) before it stops; \
         lowest {first_attempt_lowest:e}"
    );
    let (_, retry_start, retry_start_cost) = trace
        .evaluations
        .iter()
        .find(|(a, _, _)| *a == retry_attempt)
        .expect("the retry attempt evaluated");
    assert_ne!(
        retry_start, &seed,
        "the exact-curvature retry restarted at the configured seed and discarded the \
         gradient-only attempt's incumbent"
    );
    assert!(
        trace
            .evaluations
            .iter()
            .any(|(a, rho, _)| *a == first_attempt && rho == retry_start),
        "the retry must start at a state the gradient-only attempt evaluated; started at \
         {retry_start:?}"
    );
    assert!(
        *retry_start_cost < seed_cost,
        "the retry must start at the gradient-only attempt's descended incumbent \
         (cost {retry_start_cost:e} against seed cost {seed_cost:e})"
    );
}

/// `f = ¼·(ρ − 1)²`.
fn bowl_eval(rho: &Array1<f64>) -> OuterEval {
    let gap = rho[0] - 1.0;
    OuterEval {
        cost: 0.25 * gap * gap,
        gradient: array![0.5 * gap],
        hessian: HessianValue::Dense(array![[0.5]]),
        inner_beta_hint: None,
    }
}

/// The error every value of the walled bowl states. A refused trial counts as a wall once
/// its step's model promises no more than this, and a line search that halves its step gets
/// there in a few trials.
const VALUE_ERROR: f64 = 0.1;

/// A search whose first two runs each meet a wall: the first once it has descended from
/// the seed, the second at the seed. The third meets none.
fn walled_bowl(trace: &mut Trace, rho: &Array1<f64>) -> Result<OuterEval, EstimationError> {
    let mut runs: Vec<usize> = trace.evaluations.iter().map(|(a, _, _)| *a).collect();
    runs.push(trace.attempt);
    runs.dedup();
    let mut own = trace.evaluations.iter().filter(|(a, _, _)| *a == trace.attempt);
    let known = own.clone().any(|(_, seen, _)| seen == rho);
    let start = own.next().map(|(_, _, cost)| *cost);
    let descended = start.is_some_and(|start| own.any(|(_, _, cost)| *cost < start));
    let refused = !known
        && match runs.len() {
            1 => descended,
            2 => start.is_some(),
            _ => false,
        };
    if refused {
        return Err(EstimationError::TrialPointRefused {
            reason: "planted wall of the criterion's domain".to_string(),
        });
    }
    let eval = bowl_eval(rho);
    trace.evaluations.push((trace.attempt, rho.clone(), eval.cost));
    record_certificate_inner_residual(InnerResidualCharge {
        energy: VALUE_ERROR,
        source: InnerResidualSource::InnerGradient,
    });
    Ok(eval)
}

/// A refused trial ends the descent along its own direction only (#3400). The exact-curvature
/// retry searches from the derived start first; when that certifies nothing, it runs once more
/// from the state the gradient-only run reached.
#[test]
fn a_walled_incumbent_is_resumed_when_the_derived_start_certifies_nothing_3400() {
    let seed = array![-3.0];
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_prefer_gradient_only(true)
        .with_bounds(Array1::from_elem(1, -20.0), Array1::from_elem(1, 20.0))
        .with_initial_rho(seed.clone());
    let mut obj = problem.build_objective(
        Trace::default(),
        |trace: &mut Trace, rho: &Array1<f64>| walled_bowl(trace, rho).map(|eval| eval.cost),
        walled_bowl,
        Some(|trace: &mut Trace| trace.attempt += 1),
        None::<fn(&mut Trace, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let outcome = problem.run(&mut obj, "walled incumbent resume #3400");
    let trace = &obj.state;
    let mut starts: Vec<(usize, Array1<f64>)> = Vec::new();
    for (attempt, rho, _) in &trace.evaluations {
        if starts.last().is_none_or(|(last, _)| last != attempt) {
            starts.push((*attempt, rho.clone()));
        }
    }
    let first_run_lowest = trace
        .evaluations
        .iter()
        .filter(|(attempt, _, _)| *attempt == starts[0].0)
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(_, rho, _)| rho.clone())
        .expect("the first run evaluated its seed");
    assert_eq!(first_run_lowest, array![-2.0], "the first run descends before it meets its wall");
    assert_eq!(
        starts.iter().map(|(_, rho)| rho.clone()).take(3).collect::<Vec<_>>(),
        vec![seed.clone(), seed, first_run_lowest],
        "seed, derived start, walled state; evaluations: {:?}",
        trace.evaluations
    );
    let result = outcome.expect("the resumed run certifies an optimum");
    let walled = bowl_eval(&array![-2.0]).cost;
    assert!(
        result.final_value < walled - 2.0 * VALUE_ERROR,
        "ended at {:?}, {}, not resolvably below the walled state's {walled}",
        result.rho,
        result.final_value
    );
}

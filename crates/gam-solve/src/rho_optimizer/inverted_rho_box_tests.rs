//! The box of an outer search (#2370). A limit on the effective degrees of freedom once put an
//! upper bound below its lower one, and `f64::clamp` panics at that as it does at a bound that is
//! not a number.

use super::*;
use ndarray::array;

fn bowl(problem: &OuterProblem) -> Result<OuterResult, EstimationError> {
    let mut objective = problem.closed_form(|rho: &Array1<f64>| {
        Ok(evaluation(0.5 * rho[0] * rho[0], rho.clone(), Some(array![[1.0]])))
    });
    problem.run(&mut objective, "a bowl")
}

fn problem(start: f64, curvature: Derivative) -> OuterProblem {
    OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(curvature)
        .with_initial_rho(array![start])
}

#[test]
fn a_box_without_an_inside_is_refused_with_both_its_bounds_2370() {
    for (upper, told) in [(-11.855421824787882, "-11.855"), (f64::NAN, "NaN")] {
        let boxed = problem(0.0, Derivative::Analytic).with_bounds(array![-10.0], array![upper]);
        let refusal = bowl(&boxed).expect_err("no point is inside");
        let EstimationError::InvalidInput(message) = refusal else {
            panic!("{refusal}");
        };
        assert!(message.contains("-10") && message.contains(told), "{message}");
    }
}

#[test]
fn a_box_with_an_inside_is_searched_and_one_point_is_a_box_2370() {
    for (bounds, curvature, start, end) in [
        (Some((-10.0, 12.0)), Derivative::Analytic, 1.0, 0.0),
        (None, Derivative::Analytic, 1.0, 0.0),
        (Some((2.0, 2.0)), Derivative::Unavailable, 2.0, 2.0),
    ] {
        let started = problem(start, curvature);
        let boxed = match bounds {
            Some((lower, upper)) => started.with_bounds(array![lower], array![upper]),
            None => started,
        };
        let found = bowl(&boxed).unwrap_or_else(|error| panic!("{bounds:?}: {error}"));
        assert!((found.rho[0] - end).abs() < 1.0e-3, "{bounds:?} ended at {}", found.rho);
    }
}

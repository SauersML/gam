use gam::solver::estimate::EstimationError;
use gam::solver::rho_optimizer::{Derivative, EfsEval, HessianValue, OuterEval, OuterProblem};
use ndarray::{Array1, array};

/// The gradient asks for a step, and every step leads to an infinite value. The search may
/// refuse or stay; it may not return another point.
#[test]
fn a_search_does_not_leave_the_only_finite_point() {
    let cost = |rho: &Array1<f64>| if rho.dot(rho) <= 1e-24 { 833.4 } else { f64::INFINITY };
    let problem = OuterProblem::new(3)
        .with_gradient(Derivative::Analytic)
        .with_tolerance(1e-5)
        .with_max_iter(60)
        .with_initial_rho(Array1::zeros(3));
    let mut objective = problem.build_objective(
        (),
        |_: &mut (), rho: &Array1<f64>| Ok(cost(rho)),
        |_: &mut (), rho: &Array1<f64>| {
            Ok(OuterEval {
                cost: cost(rho),
                gradient: array![if cost(rho).is_finite() { 1.175 } else { 0.0 }, 0.0, 0.0],
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    if let Ok(found) = problem.run(&mut objective, "finite at the start only") {
        assert!(found.rho.iter().all(|rho| rho.abs() <= 1e-6), "it returned {}", found.rho);
    }
}

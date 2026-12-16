//! A failure local to a trial point shortens the step on every route (#2273,
//! #2627, #2685). The same error stays fatal at a seed and at the terminal
//! certificate, where it can describe the problem itself.
#![cfg(test)]

use super::*;
use ndarray::array;

fn trial_local_failures() -> [EstimationError; 2] {
    [
        EstimationError::HessianNotPositiveDefinite {
            min_eigenvalue: -3.055_337_809_473_694_1e-4,
        },
        EstimationError::PirlsRowGeometryUnrepresentable {
            row: 0,
            quantity: "saturated Bernoulli row inconsistent with response",
            eta: 745.133_219_101_941_2,
            value: 0.0,
        },
    ]
}

#[test]
fn a_trial_local_failure_is_recoverable_only_at_a_trial() {
    for failure in trial_local_failures() {
        assert!(!failure.is_trial_point_infeasible());
        let terminal = into_objective_error("terminal outer evaluation failed", failure);
        assert!(terminal.is_fatal(), "{terminal}");
    }
    for failure in trial_local_failures() {
        let trial = into_trial_error("outer eval failed", failure);
        assert!(trial.is_recoverable(), "{trial}");
        assert!(
            trial.downcast_ref::<EstimationError>().is_some(),
            "the producer's error must survive the classification: {trial}"
        );
    }
    let structural = into_trial_error(
        "outer eval failed",
        EstimationError::InvalidInput("independent of rho".to_string()),
    );
    assert!(structural.is_fatal(), "{structural}");
}

/// A BFGS gradient and a matrix-free trial used to end the fit at a point where the
/// dense ARC route shortened its step.
#[test]
fn bfgs_gradients_and_matrix_free_trials_shorten_the_step() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), _: &Array1<f64>| Ok(1.0),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run".to_string(),
            ))
        },
        |_: &mut (), _: &Array1<f64>, _: OuterEvalOrder| {
            Err(EstimationError::HessianNotPositiveDefinite {
                min_eigenvalue: -1.0e-4,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    {
        let mut bridge = OuterFirstOrderBridge {
            obj: &mut obj,
            layout: OuterThetaLayout::new(1, 0),
            inner_progress: None,
            first_order_evals: 0,
            last_value_grad_rho: None,
            value_probe_cache: Vec::new(),
            cost_stall: None,
            cost_stall_bounds: None,
            accepted_steps: Arc::default(),
            pending_first_order: Vec::new(),
            incumbent: None,
            stratum_rank: None,
            stratum_probe: None,
        };
        let Err(refusal) = FirstOrderObjective::eval_grad(&mut bridge, &array![0.5]) else {
            panic!("a trial whose Hessian cannot be factored has no gradient sample");
        };
        assert!(refusal.is_recoverable(), "{refusal}");
    }
    let mut bridge = OuterOperatorBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        inner_progress: None,
        eval_count: 0,
        last_value_grad_rho: None,
        cost_stall: None,
        cost_stall_bounds: None,
        unprogressing_stop: Arc::new(Mutex::new(None)),
        accepted_trials: AcceptedTrialGate::new(Arc::default()),
    };
    let Err(refusal) = OperatorObjective::eval_value_grad_op(&mut bridge, &array![0.5]) else {
        panic!("a trial whose Hessian cannot be factored has no operator sample");
    };
    assert!(refusal.is_recoverable(), "{refusal}");
}

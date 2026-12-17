//! gam#2982: a refused value-and-gradient evaluation leaves its reason in the log.
//!
//! `opt`'s line searches evaluate the gradient at every trial that clears Armijo. On a
//! recoverable failure they shorten the step and keep no cause, so the record the bridge
//! writes is the only place the reason survives. This test owns its process, and so the
//! `log` backend it installs.

use gam_problem::{
    DeclaredHessianForm, Derivative, EfsEval, EstimationError, HessianValue, OuterEval,
};
use gam_solve::rho_optimizer::OuterProblem;
use ndarray::{Array1, array};
use std::sync::Mutex;

const START: f64 = -2.0;
const PLANTED_REASON: &str = "planted derivative-assembly refusal";

static CAPTURED: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct CapturingLogger;

impl log::Log for CapturingLogger {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        CAPTURED
            .lock()
            .expect("no holder of the log panics")
            .push(record.args().to_string());
    }

    fn flush(&self) {}
}

/// The search minimizes `log cosh(theta - 1)` and is refused the first gradient it asks for
/// away from its start.
#[test]
fn a_refused_gradient_names_its_reason_and_the_search_goes_on_2982() {
    log::set_logger(&CapturingLogger).expect("this test owns its process");
    log::set_max_level(log::LevelFilter::Debug);

    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(array![START])
        .with_max_iter(60);
    let mut objective = problem.build_objective(
        false,
        |_: &mut bool, theta: &Array1<f64>| Ok((theta[0] - 1.0).cosh().ln()),
        |refused: &mut bool, theta: &Array1<f64>| {
            if theta[0] != START && !*refused {
                *refused = true;
                return Err(EstimationError::TrialPointRefused {
                    reason: PLANTED_REASON.to_string(),
                });
            }
            Ok(OuterEval {
                cost: (theta[0] - 1.0).cosh().ln(),
                gradient: array![(theta[0] - 1.0).tanh()],
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut bool)>,
        None::<fn(&mut bool, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let result = problem
        .run(&mut objective, "refused gradient #2982")
        .expect("a refused gradient shortens the step and the search goes on");
    assert!((result.rho[0] - 1.0).abs() < 1.0e-3, "optimum at 1, got {}", result.rho);

    let captured = CAPTURED.lock().expect("no holder of the log panics");
    let records: Vec<_> = captured
        .iter()
        .filter(|line| line.contains("outer eval end") && line.contains(PLANTED_REASON))
        .collect();
    assert_eq!(records.len(), 1, "one refusal, one record: {records:?}");
    for field in ["order=ValueAndGradient", "outcome=recoverable", "theta=["] {
        assert!(records[0].contains(field), "the record names its {field}: {}", records[0]);
    }
}

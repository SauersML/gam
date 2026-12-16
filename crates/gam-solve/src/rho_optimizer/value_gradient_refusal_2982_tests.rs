use super::*;
use ndarray::array;

/// The planted refusal.
const PLANTED_REASON: &str = "planted gam#2982 derivative-assembly refusal";

/// gam#2982: a value+gradient evaluation the first-order bridge refuses must
/// hand `opt` the refusal's own reason and write that reason to the log.
///
/// `opt`'s backtracking and Strong-Wolfe searches evaluate the gradient at every
/// trial that clears Armijo. On a recoverable failure they halve the step and
/// keep only a `nonfinite_seen` flag, so the refusal's reason survives only in
/// the record this bridge writes. On gnomon's 300-row survival calibrate fixture
/// 408 of 839 such evaluations failed with no record at all. The line search
/// discarded steps up to 4.36 below the incumbent and ended "Line search failed
/// (nonfinite seen)" with no cause named.
#[test]
fn refused_value_gradient_evaluation_names_its_reason_2982() {
    let problem = OuterProblem::new(1).with_gradient(Derivative::Analytic);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), _: &Array1<f64>| Ok(1.0),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run".to_string(),
            ))
        },
        |_: &mut (), _: &Array1<f64>, _: OuterEvalOrder| {
            Err(EstimationError::TrialPointRefused {
                reason: PLANTED_REASON.to_string(),
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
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

    let refusal = match FirstOrderObjective::eval_grad(&mut bridge, &array![0.5]) {
        Ok(_) => panic!("a refused value+gradient evaluation must not return a sample"),
        Err(err) => err,
    };
    assert!(
        refusal.is_recoverable(),
        "a trial-point refusal stays recoverable, so the line search shortens the step: {refusal}"
    );
    assert!(
        refusal.to_string().contains(PLANTED_REASON),
        "the error handed to opt must carry the refusal's own reason, got: {refusal}"
    );

    let captured = REFUSED_EVALS.with_borrow(Vec::clone);
    assert!(
        captured.iter().any(|record| {
            record.contains("outer eval end order=ValueAndGradient")
                && record.contains("outcome=recoverable")
                && record.contains("theta=[+0.5000]")
                && record.contains(PLANTED_REASON)
        }),
        "the bridge must write the refused evaluation's order, outcome, point and reason; \
         records written: {captured:?}"
    );
}

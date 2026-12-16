use super::*;

#[test]
fn caller_boolean_and_zero_gradient_cannot_mint_outer_authority() {
    let mut fabricated = OuterResult::new(
        Array1::from_vec(vec![0.0]),
        1.0,
        3,
        true,
        OuterPlan {
            solver: Solver::Bfgs,
            hessian_source: HessianSource::BfgsApprox,
        },
    );
    fabricated.final_grad_norm = Some(0.0);
    fabricated.final_measurement = Some(OuterFirstOrderMeasurement::new(
        Array1::from_vec(vec![0.0]),
        1.0,
        Array1::from_vec(vec![0.0]),
    ));
    fabricated.termination = OuterTermination::Certified(OuterConvergedVia::GradientStationary);

    let reason = CertifiedOuterResult::from_optimizer_result(fabricated)
        .expect_err("caller-written status and gradient must not mint a certificate");
    assert!(reason.contains("no analytic certificate"), "{reason}");
}

/// A certificate is judged on one evaluation. When the same point gives another value after
/// probes elsewhere, the certificate does not describe the state that is published.
#[test]
fn a_certified_point_that_changes_its_value_is_refused() {
    let problem = OuterProblem::new(1).with_gradient(Derivative::Analytic);
    let mut obj = problem.build_objective(
        (),
        |_: &mut (), _: &Array1<f64>| Ok(1.0),
        |_: &mut (), _: &Array1<f64>| {
            Ok(OuterEval {
                cost: 1.0,
                gradient: Array1::zeros(1),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    for (certified, stands) in [(1.0 + 1.0e-9, true), (1.0 + 1.0e-6, false)] {
        let plan = OuterPlan {
            solver: Solver::Arc,
            hessian_source: HessianSource::Analytic,
        };
        let mut result = OuterResult::new(Array1::zeros(1), certified, 3, true, plan);
        let outcome =
            own_certified_point_again(&mut obj, &problem.config(), "a probed point", &mut result);
        assert_eq!(outcome.is_ok(), stands, "certified at {certified}: {outcome:?}");
    }
}

/// An inner solve that starts from the last point's coefficients ends elsewhere within its
/// tolerance. An objective whose terminal state is a reset one is reset before the certified
/// point is evaluated again, so probes elsewhere do not cost it the certificate.
#[test]
fn a_certified_point_is_evaluated_again_from_its_own_baseline() {
    let warm_started = |last: &mut Option<f64>, rho: &Array1<f64>| {
        let distance = last.replace(rho[0]).map_or(0.0, |last| (last - rho[0]).abs());
        1.0 + 1.0e-6 * distance
    };
    let problem = OuterProblem::new(1).with_gradient(Derivative::Analytic);
    for (resettable, stands) in [(true, true), (false, false)] {
        let mut obj = problem.build_objective(
            None::<f64>,
            move |last: &mut Option<f64>, rho: &Array1<f64>| Ok(warm_started(last, rho)),
            move |last: &mut Option<f64>, rho: &Array1<f64>| {
                Ok(OuterEval {
                    cost: warm_started(last, rho),
                    gradient: Array1::zeros(1),
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                })
            },
            Some(|last: &mut Option<f64>| *last = None),
            None::<fn(&mut Option<f64>, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        );
        if resettable {
            obj = obj.with_terminal_eval_order(OuterEvalOrder::ValueAndGradient);
        }
        let certified = Array1::zeros(1);
        let value = obj.eval_cost(&certified).expect("the certified value");
        obj.eval_cost(&Array1::from_elem(1, 8.0)).expect("a probe");
        let plan = OuterPlan {
            solver: Solver::Arc,
            hessian_source: HessianSource::Analytic,
        };
        let mut result = OuterResult::new(certified, value, 3, true, plan);
        let outcome =
            own_certified_point_again(&mut obj, &problem.config(), "a probed point", &mut result);
        assert_eq!(outcome.is_ok(), stands, "resettable {resettable}: {outcome:?}");
    }
}

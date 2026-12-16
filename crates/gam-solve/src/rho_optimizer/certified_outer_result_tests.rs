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

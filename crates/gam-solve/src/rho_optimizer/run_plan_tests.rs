use super::*;
use ::opt::FixedPointObjective;
use ndarray::array;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Report the trial just evaluated as accepted, as `OuterAcceptObserver` does
/// when `opt`'s ratio test accepts it (#3017). The gate reads only whether a
/// report arrived, and the guard reads the step's predicted decrease (#3018):
/// these fixtures model a step whose model predicted none.
fn report_accepted_trial_3017(ledger: &AcceptedStepLedger, iter: usize) {
    ledger.push(AcceptedOuterStep {
        iter,
        step_norm: 0.0,
        actual_decrease: 0.0,
        predicted_decrease: 0.0,
    });
}

/// Report that the objective refused the trial just evaluated, as
/// `OuterAcceptObserver` does when `opt` calls `on_trial_refused`, with the
/// decrease the refused step's model predicted (#3018).
fn report_refused_trial_3018(ledger: &AcceptedStepLedger, predicted_decrease: f64) {
    ledger.push_refused(predicted_decrease);
}

/// Evaluate `x` through the dense ARC bridge and settle it as an accepted
/// iterate, the sequence `opt::Arc` drives for a trial its ratio test accepts
/// (#3017): the evaluation, the observer's report, then the next evaluation's
/// settle, whose stop (if any) is returned in place of the sample.
fn eval_accepted_hessian_3017(
    bridge: &mut OuterSecondOrderBridge<'_>,
    ledger: &AcceptedStepLedger,
    x: &Array1<f64>,
    iter: usize,
) -> Result<SecondOrderSample, ObjectiveEvalError> {
    let sample = SecondOrderObjective::eval_hessian(bridge, x)?;
    report_accepted_trial_3017(ledger, iter);
    bridge.settle_pending_trial().map_or(Ok(sample), Err)
}

// ─── #934 first-order optimality certificate ──────────────────────

/// Quadratic ½‖ρ − c‖² with value and gradient from the SAME center:
/// the certificate must attest consistency at the optimum.
#[test]
fn certificate_attests_consistent_quadratic() {
    let center = array![0.3, -0.7];
    let cost_center = center.clone();
    let grad_center = center.clone();
    let problem = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(array![2.0, 2.0]);
    let mut obj = problem.build_objective(
        (),
        move |_: &mut (), rho: &Array1<f64>| {
            let d = rho - &cost_center;
            Ok(0.5 * d.dot(&d))
        },
        move |_: &mut (), rho: &Array1<f64>| {
            let d = rho - &grad_center;
            Ok(OuterEval {
                cost: 0.5 * d.dot(&d),
                gradient: d,
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let result = problem
        .run(&mut obj, "certificate consistent quadratic")
        .expect("consistent quadratic must optimize");
    let cert = result
        .criterion_certificate
        .as_ref()
        .expect("gradient-based solve must ship a certificate");
    assert!(
        cert.certifies(),
        "consistent quadratic optimum failed certification: {}",
        cert.summary(),
    );
    assert!(
        cert.lambdas_railed.is_empty(),
        "interior optimum reported railed λ: {}",
        cert.summary(),
    );
    assert!(cert.stationarity.bound() > 0.0 && cert.stationarity.projected_norm().is_finite());
}

#[test]
fn closure_objective_default_order_dispatch_preserves_value_lane() {
    let value_calls = Arc::new(AtomicUsize::new(0));
    let derivative_calls = Arc::new(AtomicUsize::new(0));
    let problem = OuterProblem::new(2).with_gradient(Derivative::Analytic);
    let mut objective = problem.build_objective(
        (),
        {
            let value_calls = Arc::clone(&value_calls);
            move |_: &mut (), _: &Array1<f64>| {
                value_calls.fetch_add(1, Ordering::Relaxed);
                Ok(7.0)
            }
        },
        {
            let derivative_calls = Arc::clone(&derivative_calls);
            move |_: &mut (), rho: &Array1<f64>| {
                derivative_calls.fetch_add(1, Ordering::Relaxed);
                Ok(OuterEval {
                    cost: 11.0,
                    gradient: Array1::ones(rho.len()),
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                })
            }
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let rho = array![0.0, 0.0];

    let value = objective
        .eval_with_order(&rho, OuterEvalOrder::Value)
        .expect("value-only closure dispatch");
    assert_eq!(value.cost, 7.0);
    assert_eq!(value_calls.load(Ordering::Relaxed), 1);
    assert_eq!(derivative_calls.load(Ordering::Relaxed), 0);

    let derivative = objective
        .eval_with_order(&rho, OuterEvalOrder::ValueAndGradient)
        .expect("derivative-bearing closure dispatch");
    assert_eq!(derivative.cost, 11.0);
    assert_eq!(value_calls.load(Ordering::Relaxed), 1);
    assert_eq!(derivative_calls.load(Ordering::Relaxed), 1);
}

/// #2414: multi-start screening deliberately stops at first order even when
/// the objective can supply analytic curvature.  The screening certificate
/// must therefore require exactly the order it requested, while the eventual
/// mint remains the sole order-four consumer.
#[test]
fn analytic_hessian_candidate_screening_requires_only_first_order_evidence_2414() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense);
    let mut objective = problem.build_objective_with_eval_order(
        Vec::<OuterEvalOrder>::new(),
        |_, _: &Array1<f64>| Ok(0.0),
        |_, _: &Array1<f64>| {
            panic!("screening must use the order-aware evaluator")
        },
        |orders: &mut Vec<OuterEvalOrder>, _: &Array1<f64>, order: OuterEvalOrder| {
            orders.push(order);
            Ok(match order {
                OuterEvalOrder::Value => OuterEval::value_only(0.0, 1, None),
                OuterEvalOrder::ValueAndGradient => OuterEval {
                    cost: 0.0,
                    gradient: array![0.0],
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                },
                OuterEvalOrder::ValueGradientHessian => OuterEval {
                    cost: 0.0,
                    gradient: array![0.0],
                    hessian: HessianValue::Dense(array![[1.0]]),
                    inner_beta_hint: None,
                },
            })
        },
        None::<fn(&mut Vec<OuterEvalOrder>)>,
        None::<fn(&mut Vec<OuterEvalOrder>, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let candidate = OuterResult::new(
        array![0.0],
        0.0,
        1,
        true,
        OuterPlan {
            solver: Solver::Arc,
            hessian_source: HessianSource::Analytic,
        },
    );

    let certified = match CertifiedOuterCandidate::from_solver_claim(
        &mut objective,
        &OuterConfig::default(),
        "analytic-Hessian screening #2414",
        candidate,
    ) {
        Ok(candidate) => candidate,
        Err((_, error)) => panic!("first-order screening evidence must certify: {error}"),
    };

    assert!(
        certified
            .0
            .criterion_certificate
            .as_ref()
            .is_some_and(OuterCriterionCertificate::certifies),
        "the stationary screened candidate must retain its certificate",
    );
    assert_eq!(
        objective.state,
        vec![
            OuterEvalOrder::Value,
            OuterEvalOrder::ValueAndGradient
        ],
        "screening must audit the scalar value and first-order evidence without \
         spending the mint-only analytic Hessian",
    );
}

/// #979: a solver may finish before a family's nominal sampled-derivative
/// budget. The sampled optimum is useful as a checkpoint, but the runner must
/// then optimize the exact objective rather than merely re-evaluating and
/// rejecting that checkpoint during certification.
#[test]
fn sampled_outer_pilot_is_followed_by_exact_polish_before_certification_979() {
    #[derive(Default)]
    struct PilotState {
        exact: bool,
        pilot_derivative_evals: usize,
        exact_derivative_evals: usize,
        transitions: usize,
    }

    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_initial_rho(array![0.0]);
    let mut obj = problem
        .build_objective(
            PilotState::default(),
            |state: &mut PilotState, rho: &Array1<f64>| {
                let center = if state.exact { 1.0 } else { 2.0 };
                let delta = rho[0] - center;
                Ok(0.5 * delta * delta)
            },
            |state: &mut PilotState, rho: &Array1<f64>| {
                if state.exact {
                    state.exact_derivative_evals += 1;
                } else {
                    state.pilot_derivative_evals += 1;
                }
                let center = if state.exact { 1.0 } else { 2.0 };
                let delta = rho[0] - center;
                Ok(OuterEval {
                    cost: 0.5 * delta * delta,
                    gradient: array![delta],
                    hessian: HessianValue::Dense(array![[1.0]]),
                    inner_beta_hint: None,
                })
            },
            None::<fn(&mut PilotState)>,
            None::<fn(&mut PilotState, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        )
        .with_exact_polish(|state: &mut PilotState| {
            if state.exact || state.pilot_derivative_evals == 0 {
                return false;
            }
            state.exact = true;
            state.transitions += 1;
            true
        });

    let result = problem
        .run(&mut obj, "sampled-pilot exact-polish regression #979")
        .expect("the exact polish must converge and certify");
    // The exact objective is `½(ρ − 1)²` with unit curvature, so a certified
    // point sits within its own certified gradient bound of the optimum,
    // `|ρ − 1| = |g| ≤ bound`. The sampled optimum (ρ = 2) is a full unit away,
    // far outside any bound the exact certificate could grant.
    let bound = result
        .criterion_certificate
        .as_ref()
        .map(|certificate| certificate.stationarity.bound())
        .expect("the exact-polished result carries its certificate");
    assert!(
        (result.rho[0] - 1.0).abs() <= bound && bound < 0.5,
        "returned sampled optimum instead of exact optimum: rho={:?}, certified bound {bound:e}",
        result.rho,
    );
    assert_eq!(
        obj.state.transitions, 1,
        "exact transition must be single-shot"
    );
    assert!(obj.state.pilot_derivative_evals > 0);
    assert!(obj.state.exact_derivative_evals > 0);
    assert!(
        result
            .criterion_certificate
            .as_ref()
            .is_some_and(OuterCriterionCertificate::certifies),
        "exact-polished result must carry the mandatory certificate",
    );
}

#[test]
fn terminal_certification_does_not_change_outer_solution() {
    let center = array![0.25];
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either)
        .with_initial_rho(array![1.5])
        .with_problem_size(8, 3);
    let config = problem.config();

    let mut uncertified = problem.build_objective(
        (),
        {
            let center = center.clone();
            move |_: &mut (), rho: &Array1<f64>| {
                let d = rho - &center;
                Ok(0.5 * d.dot(&d))
            }
        },
        {
            let center = center.clone();
            move |_: &mut (), rho: &Array1<f64>| {
                let d = rho - &center;
                Ok(OuterEval {
                    cost: 0.5 * d.dot(&d),
                    gradient: d,
                    hessian: HessianValue::Dense(array![[1.0]]),
                    inner_beta_hint: None,
                })
            }
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let mut certified = problem.build_objective(
        (),
        {
            let center = center.clone();
            move |_: &mut (), rho: &Array1<f64>| {
                let d = rho - &center;
                Ok(0.5 * d.dot(&d))
            }
        },
        {
            let center = center.clone();
            move |_: &mut (), rho: &Array1<f64>| {
                let d = rho - &center;
                Ok(OuterEval {
                    cost: 0.5 * d.dot(&d),
                    gradient: d,
                    hessian: HessianValue::Dense(array![[1.0]]),
                    inner_beta_hint: None,
                })
            }
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );

    let baseline = run_outer_uncertified(&mut uncertified, &config, "certification-baseline")
        .expect("baseline outer run");
    let certified_result =
        run_outer(&mut certified, &config, "certification-run").expect("certified outer run");

    assert_eq!(baseline.rho, certified_result.rho);
    assert_eq!(
        baseline.final_value.to_bits(),
        certified_result.final_value.to_bits()
    );
    assert_eq!(baseline.iterations, certified_result.iterations);
    assert_eq!(baseline.final_grad_norm, certified_result.final_grad_norm);
}

/// The desync bug genus (#748/#752/#901): the gradient path optimizes a
/// criterion whose center is silently shifted from the value path's.
/// The optimizer happily converges where the WRONG gradient vanishes; the
/// analytic certificate must reject the two objective values measured at the
/// identical returned point when they disagree beyond roundoff.
#[test]
fn certificate_flags_value_gradient_desync() {
    let value_center = array![0.0, 0.0];
    let wrong_center = array![3.0, -2.0];
    let wrong_center_for_eval = wrong_center.clone();
    let problem = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(array![1.0, 1.0]);
    // eval(): a self-consistent but WRONG world (shifted center) so the
    // line search accepts steps and BFGS converges to wrong_center.
    // eval_cost(): the TRUE criterion value — the path the audit probes.
    let mut obj = problem.build_objective(
        (),
        move |_: &mut (), rho: &Array1<f64>| {
            let d = rho - &value_center;
            Ok(0.5 * d.dot(&d))
        },
        move |_: &mut (), rho: &Array1<f64>| {
            let d = rho - &wrong_center_for_eval;
            Ok(OuterEval {
                cost: 0.5 * d.dot(&d),
                gradient: d,
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let error = problem
        .run(&mut obj, "certificate desynced quadratic")
        .expect_err("desynchronised value/gradient paths must not mint a result");
    assert!(
        matches!(error, EstimationError::RemlDidNotConverge { .. }),
        "desynchronisation must be typed outer non-convergence, got {error}"
    );
}

#[test]
fn certificate_hessian_psd_probe_classifies_definiteness() {
    assert_eq!(
        certificate_hessian_is_psd_at_resolution(&Array2::<f64>::eye(3), 0.0),
        Some(true)
    );
    let indefinite = array![[1.0, 2.0], [2.0, 1.0]];
    assert_eq!(certificate_hessian_is_psd_at_resolution(&indefinite, 0.0), Some(false));
    assert_eq!(
        certificate_hessian_is_psd_at_resolution(&Array2::<f64>::zeros((0, 0)), 0.0),
        None
    );
    let non_finite = array![[f64::NAN]];
    assert_eq!(certificate_hessian_is_psd_at_resolution(&non_finite, 0.0), None);
}

#[test]
fn newton_predicted_decrease_is_curvature_scaled() {
    // Diagonal PD Hessian: predicted decrease = ½ Σ gᵢ²/Hᵢᵢ (Newton decrement/2).
    let hessian = array![[4.0, 0.0], [0.0, 100.0]];
    let grad = array![2.0, 20.0];
    let got = newton_predicted_decrease(&hessian, &grad).expect("PD Hessian decrement");
    // ½·(2²/4 + 20²/100) = ½·(1 + 4) = 2.5 (shift ~√ε·100 ≈ 1.5e-6 is negligible).
    assert!((got - 2.5).abs() < 1.0e-4, "got {got}");

    // A residual concentrated on a STIFF (high-curvature) direction maps to a
    // NEGLIGIBLE predicted decrease — the curvature-scaled certificate certifies
    // it even though its raw magnitude is not tiny. This is the #2253 flat-valley
    // case: |g| above the crude score-relative band, ½gᵀH⁻¹g below tolerance.
    let stiff_h = array![[1.0e6, 0.0], [0.0, 1.0e6]];
    let stiff_g = array![0.0717, 0.0];
    let stiff = newton_predicted_decrease(&stiff_h, &stiff_g).expect("stiff decrement");
    assert!(
        stiff < 1.0e-8,
        "stiff residual should predict tiny decrease, got {stiff}"
    );

    // A residual along a NEAR-FLAT direction (a linear ramp with real descent)
    // inflates gᵀH⁻¹g and is NOT certified as negligible — the routine must never
    // waive a genuine descent direction.
    let flat_h = array![[1.0e-9, 0.0], [0.0, 1.0]];
    let flat_g = array![0.05, 0.0];
    let flat = newton_predicted_decrease(&flat_h, &flat_g).expect("flat decrement");
    assert!(
        flat > 1.0,
        "flat-direction residual should predict large decrease, got {flat}"
    );

    // Malformed / mismatched shapes yield `None`.
    assert!(newton_predicted_decrease(&array![[1.0, 0.0], [0.0, 1.0]], &array![1.0]).is_none());
    assert!(newton_predicted_decrease(&array![[f64::NAN]], &array![1.0]).is_none());
}

#[test]
fn certificate_rail_detection_uses_outer_box() {
    let config = OuterConfig {
        model_domain_bounds: Some((array![-30.0, -30.0, -30.0], array![30.0, 30.0, 30.0])),
        ..OuterConfig::default()
    };
    let rho = array![29.8, 0.0, -29.6];
    assert_eq!(certificate_railed_lambdas(&rho, 3, &config), vec![0, 2]);
    // Only the leading rho_dim coordinates are λ axes.
    assert_eq!(certificate_railed_lambdas(&rho, 1, &config), vec![0]);
    let bounded = OuterConfig {
        model_domain_bounds: Some((array![-5.0, -5.0, -5.0], array![5.0, 5.0, 5.0])),
        ..OuterConfig::default()
    };
    let pinned = array![4.9, -4.7, 0.0];
    assert_eq!(certificate_railed_lambdas(&pinned, 3, &bounded), vec![0, 1]);
    // With no declared domain the faces are the supported log-strength domain.
    let at_faces = array![gam_problem::LOG_STRENGTH_MAX, 0.0, gam_problem::LOG_STRENGTH_MIN];
    assert_eq!(
        certificate_railed_lambdas(&at_faces, 3, &OuterConfig::default()),
        vec![0, 2]
    );
}

/// Helper: build an objective `0.5·ρ₀² + slope·ρ₁` (analytic gradient
/// `[ρ₀, slope]`) and run the post-FD-purge certificate audit
/// (`certify_outer_optimality`, which re-evaluates the analytic gradient at
/// the point and returns `Err` on non-certification) at a constructed point
/// where ρ₁ sits on the upper box bound.
fn audit_at_railed_optimum(
    config: &OuterConfig,
    theta_hat: Array1<f64>,
    value_slope_railed: f64,
) -> Result<OuterCriterionCertificate, EstimationError> {
    let slope = value_slope_railed;
    let mut obj = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .build_objective(
            (),
            move |_: &mut (), rho: &Array1<f64>| {
                // True criterion VALUE: free coord 0 is a consistent
                // quadratic; railed coord 1 has slope `slope`.
                Ok(0.5 * rho[0] * rho[0] + slope * rho[1])
            },
            move |_: &mut (), rho: &Array1<f64>| {
                Ok(OuterEval {
                    cost: 0.5 * rho[0] * rho[0] + slope * rho[1],
                    gradient: array![rho[0], slope],
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                })
            },
            None::<fn(&mut ())>,
            None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        );
    let mut result = OuterResult::new(
        theta_hat,
        0.0,
        1,
        true,
        OuterPlan {
            solver: Solver::Bfgs,
            hessian_source: HessianSource::BfgsApprox,
        },
    );
    certify_outer_optimality(&mut obj, config, "railed-audit-unit", &mut result)
}

/// KKT projection: at an optimum whose ONLY nonzero gradient component pulls
/// INTO an active box bound, the bound multiplier balances it, so the
/// projected gradient drops it and the certificate certifies with the
/// coordinate reported railed — a legitimately bound-pinned optimum is not a
/// false alarm.
#[test]
fn certificate_certifies_kkt_stationary_railed_optimum() {
    let bounded = OuterConfig {
        model_domain_bounds: Some((array![-5.0, -5.0], array![5.0, 5.0])),
        ..OuterConfig::default()
    };
    // ρ₁ railed at the upper bound (5.0); ρ₀ interior at its quadratic min.
    // The objective slope on ρ₁ is −7: descent pushes ρ₁ UP into the active
    // upper bound, so the component is KKT-balanced and must be projected out.
    let cert = audit_at_railed_optimum(&bounded, array![0.0, 5.0], -7.0)
        .expect("KKT-stationary railed optimum must certify");
    assert_eq!(
        cert.lambdas_railed,
        vec![1],
        "coord 1 must be detected as railed: {}",
        cert.summary(),
    );
    assert!(
        cert.certifies(),
        "bound-pinned KKT-stationary optimum was rejected: {}",
        cert.summary(),
    );
    assert!(
        cert.stationarity.projected_norm() <= cert.stationarity.bound(),
        "projected gradient must drop the railed component: {}",
        cert.summary(),
    );
    assert!(
        cert.stationarity.raw_norm() > cert.stationarity.bound(),
        "raw gradient norm must still see the railed slope (the projection, \
         not the raw norm, carries the KKT verdict): {}",
        cert.summary(),
    );
}

/// A certificate at an edge states the rounding of its criterion value, as one
/// inside does. Whoever compares two fits needs it at both.
#[test]
fn a_certificate_at_an_edge_states_its_values_rounding() {
    let edge = 6.0_f64;
    let config = OuterConfig {
        model_domain_bounds: Some((array![-30.0, -30.0], array![edge, 30.0])),
        problem_size: crate::rho_optimizer::OuterProblemSize {
            n_obs: Some(100),
            p_coefficients: Some(5),
            information_count: None,
        },
        ..OuterConfig::default()
    };
    // Coordinate 0 follows the tail e^{-rho} up to its edge: what is left there,
    // 2.5e-3, is below the resolution 1/(2n) = 5e-3. Coordinate 1 is at its minimum.
    let cost = |rho: &Array1<f64>| 1.0 + (-rho[0]).exp() + 0.5 * rho[1] * rho[1];
    let mut obj = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .build_objective(
            (),
            move |_: &mut (), rho: &Array1<f64>| Ok(cost(rho)),
            move |_: &mut (), rho: &Array1<f64>| {
                let tail = (-rho[0]).exp();
                Ok(OuterEval {
                    cost: cost(rho),
                    gradient: array![-tail, rho[1]],
                    hessian: HessianValue::Dense(array![[tail, 0.0], [0.0, 1.0]]),
                    inner_beta_hint: Some(array![tail, 0.0]),
                })
            },
            None::<fn(&mut ())>,
            None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        );
    let mut result = OuterResult::new(
        array![edge, 0.0],
        0.0,
        1,
        true,
        OuterPlan {
            solver: Solver::Bfgs,
            hessian_source: HessianSource::BfgsApprox,
        },
    );
    let certificate = certify_outer_optimality(&mut obj, &config, "edge-band", &mut result)
        .expect("a settled tail at its edge certifies");
    assert_eq!(
        certificate.stationarity.rails().len(),
        1,
        "the tail itself must be certified: {}",
        certificate.summary(),
    );
    let band = certificate.value_band.expect("the value's rounding is stated");
    assert!(band > 0.0 && band < 1.0e-12, "rounding of a value near 1: {band:e}");
}

/// Two evaluations of one criterion may differ by the error they state, as long as that is below
/// what the certificate resolves, here 1/600. `√ε·|V|` is 4.0e-6. The numbers are those of a
/// location-scale fit with one penalty at its upper limit, which was refused (#3020).
#[test]
fn the_value_audit_charges_the_error_an_evaluation_states_3020() {
    use crate::estimate::outer_eval_capture::{
        InnerResidualCharge, InnerResidualSource, record_certificate_inner_residual,
    };
    let config = OuterConfig {
        problem_size: crate::rho_optimizer::OuterProblemSize {
            n_obs: Some(300),
            p_coefficients: Some(18),
            information_count: None,
        },
        ..OuterConfig::default()
    };
    let certify = |gap: f64, stated: f64| {
        let cost = |rho: &Array1<f64>| 267.93 + 0.5 * rho[0] * rho[0];
        let mut obj = OuterProblem::new(1)
            .with_gradient(Derivative::Analytic)
            .with_hessian(DeclaredHessianForm::Dense)
            .build_objective(
                (),
                move |_: &mut (), rho: &Array1<f64>| Ok(cost(rho) + gap),
                move |_: &mut (), rho: &Array1<f64>| {
                    record_certificate_inner_residual(InnerResidualCharge {
                        energy: stated,
                        source: InnerResidualSource::InnerGradient,
                    });
                    Ok(OuterEval {
                        cost: cost(rho),
                        gradient: array![rho[0]],
                        hessian: HessianValue::Dense(array![[1.0]]),
                        inner_beta_hint: None,
                    })
                },
                None::<fn(&mut ())>,
                None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
            );
        let plan = OuterPlan { solver: Solver::Arc, hessian_source: HessianSource::Analytic };
        let mut result = OuterResult::new(array![0.0], 0.0, 1, true, plan);
        certify_outer_optimality(&mut obj, &config, "value-audit", &mut result)
            .map(|_| ())
            .map_err(|refusal| refusal.to_string())
    };
    certify(3.3e-5, 1.0e-4).expect("the difference is within the stated error");
    for (gap, stated) in [(3.3e-5, 0.0), (3.3e-5, 1.0e-6), (1.0e-2, 1.0)] {
        let refusal = certify(gap, stated).expect_err("the two values contradict each other");
        assert!(refusal.contains("cost-only value disagrees"), "{gap:e}, {stated:e}: {refusal}");
    }
}

/// #2392 active-set reduction: when a coordinate is railed at the ρ box with a
/// genuine (KKT-pinned) tail but the INTERIOR is not stationary, the refused
/// certificate publishes an `active_set_reseed` that FREEZES the railed
/// coordinate at its bound so the optimizer can polish the interior in the
/// reduced box. The genuine rail (`ĉ>0`) must NOT be pulled back — only frozen.
#[test]
fn active_set_reduction_freezes_a_railed_coordinate_when_the_interior_is_unpolished_2392() {
    let bounded = OuterConfig {
        model_domain_bounds: Some((array![-30.0, -30.0], array![30.0, 30.0])),
        ..OuterConfig::default()
    };
    // Coord 0: genuine upper-rail tail `a·e^{−ρ₀}` (∂V/∂ρ₀ = −a·e^{−ρ₀} < 0 ⇒
    // ĉ>0, KKT-pinned at +30). Coord 1: quadratic `½ρ₁²` left UNCONVERGED at
    // ρ₁=5 (g₁ = 5 ≫ the stationarity bound), so the interior is not stationary.
    let a = 1.0_f64;
    let mut obj = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .build_objective(
            (),
            move |_: &mut (), rho: &Array1<f64>| Ok(a * (-rho[0]).exp() + 0.5 * rho[1] * rho[1]),
            move |_: &mut (), rho: &Array1<f64>| {
                let e0 = (-rho[0]).exp();
                Ok(OuterEval {
                    cost: a * e0 + 0.5 * rho[1] * rho[1],
                    gradient: array![-a * e0, rho[1]],
                    hessian: HessianValue::Dense(array![[a * e0, 0.0], [0.0, 1.0]]),
                    inner_beta_hint: Some(array![e0, 0.0]),
                })
            },
            None::<fn(&mut ())>,
            None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        );
    let mut result = OuterResult::new(
        array![30.0, 5.0],
        0.0,
        1,
        true,
        OuterPlan {
            solver: Solver::Bfgs,
            hessian_source: HessianSource::BfgsApprox,
        },
    );
    let outcome = certify_outer_optimality(&mut obj, &bounded, "active-set-2392", &mut result);
    assert!(
        outcome.is_err(),
        "an unpolished interior beside a rail must refuse certification"
    );
    let reseed = result
        .active_set_reseed
        .as_ref()
        .expect("an unpolished interior beside a genuine rail must mint an active-set reseed");
    assert_eq!(reseed.rho[0], 30.0, "the frozen coordinate is pinned at its rail");
    assert_eq!(
        (reseed.bounds.0[0], reseed.bounds.1[0]),
        (30.0, 30.0),
        "the frozen box must pin lower == upper == the rail"
    );
    assert_eq!(
        (reseed.bounds.0[1], reseed.bounds.1[1]),
        (-30.0, 30.0),
        "the interior coordinate's box must be untouched"
    );
    assert!(
        result.wrong_rail_reseed.is_none(),
        "a genuine λ→∞ rail must be frozen, never pulled off its bound"
    );
}

/// #2454: the active set is the PROJECTOR's verdict, not a distance to a bound.
///
/// `certificate_railed_coordinates` is a proximity test — "within
/// `CERTIFICATE_RAIL_MARGIN` of a bound". Proximity is not activity: at an upper
/// bound the KKT projector keeps only the non-negative (feasible-descent) half,
/// so a coordinate sitting on the bound with a POSITIVE gradient still has a
/// feasible inward step and its projected component survives. Freezing it pins
/// exactly the descent the reduction was invoked to resolve, and the reduced
/// solve then converges everything else around a coordinate that was never on an
/// active constraint.
///
/// Three coordinates, all three cases at once:
///   0 — upper rail with a genuine `−a·e^{−ρ}` tail: projected component 0, so
///       KKT-active, so frozen (the #2392 contract, unchanged);
///   1 — upper rail with `+4`: projected component +4, feasible descent remains,
///       so INTERIOR and left free;
///   2 — strictly interior and unpolished, which is what makes the reduction
///       fire at all.
#[test]
fn active_set_reduction_leaves_an_inward_railed_coordinate_free_2454() {
    let bounded = OuterConfig {
        model_domain_bounds: Some((array![-30.0, -30.0, -30.0], array![30.0, 30.0, 30.0])),
        ..OuterConfig::default()
    };
    // V(ρ) = a·e^{−ρ₀} + ½(ρ₁ − 26)² + ½ρ₂², evaluated at ρ = [30, 30, 5].
    //   g₀ = −a·e^{−30} < 0 at an UPPER bound → the projector drops it → active.
    //   g₁ = +4        > 0 at an UPPER bound → the projector keeps it → interior.
    //   g₂ = 5                                → interior, unpolished.
    let a = 1.0_f64;
    let cost = move |rho: &Array1<f64>| {
        a * (-rho[0]).exp() + 0.5 * (rho[1] - 26.0).powi(2) + 0.5 * rho[2] * rho[2]
    };
    let mut obj = OuterProblem::new(3)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .build_objective(
            (),
            move |_: &mut (), rho: &Array1<f64>| Ok(cost(rho)),
            move |_: &mut (), rho: &Array1<f64>| {
                let e0 = (-rho[0]).exp();
                Ok(OuterEval {
                    cost: cost(rho),
                    gradient: array![-a * e0, rho[1] - 26.0, rho[2]],
                    hessian: HessianValue::Dense(array![
                        [a * e0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]),
                    inner_beta_hint: Some(array![e0, 0.0, 0.0]),
                })
            },
            None::<fn(&mut ())>,
            None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        );
    let mut result = OuterResult::new(
        array![30.0, 30.0, 5.0],
        0.0,
        1,
        true,
        OuterPlan {
            solver: Solver::Bfgs,
            hessian_source: HessianSource::BfgsApprox,
        },
    );
    let outcome = certify_outer_optimality(&mut obj, &bounded, "active-set-2454", &mut result);
    assert!(
        outcome.is_err(),
        "an unpolished interior beside a rail must refuse certification"
    );
    let reseed = result
        .active_set_reseed
        .as_ref()
        .expect("the genuinely active rail must still mint an active-set reseed");
    assert_eq!(
        (reseed.bounds.0[0], reseed.bounds.1[0]),
        (30.0, 30.0),
        "coordinate 0 is KKT-active (its outward pull is projected away) and must \
         still be frozen at its rail"
    );
    assert_eq!(
        (reseed.bounds.0[1], reseed.bounds.1[1]),
        (-30.0, 30.0),
        "coordinate 1 sits ON its bound but its projected gradient is +4, i.e. \
         feasible descent remains — it is INTERIOR and its box must be untouched. \
         Freezing it pins the descent the reduction exists to resolve (#2454)."
    );
    assert_eq!(
        reseed.rho[1], 30.0,
        "an unfrozen coordinate keeps its current value as the reseed point"
    );
    assert_eq!(
        (reseed.bounds.0[2], reseed.bounds.1[2]),
        (-30.0, 30.0),
        "the strictly interior coordinate's box must be untouched"
    );
}

/// #2392 end-to-end recovery contract for the first-order path.
///
/// `V(ρ) = A(-q + q²/2)`, `q = exp(ρ★ − ρ)`, has its unique minimum at
/// `ρ★ = 12`. At the upper rail its clean exponential band has positive
/// gradient, so descent points inward and the upper rail is provably wrong.
/// The evidence must not need a Hessian: a gradient-only BFGS objective can rail
/// on the wrong side too.
#[test]
fn wrong_rail_pullback_recovers_gradient_only_objective_2392() {
    const AMPLITUDE: f64 = 1.0e4;
    const RHO_STAR: f64 = 12.0;
    // The face the audited point rails on. An undeclared outer domain is the
    // supported log-strength domain (04726d916), where 29.9 is interior, so the
    // fixture states its face and hands it to the audit and the recovery alike.
    const WRONG_RAIL_FACE: f64 = 30.0;

    let cost = |rho: &Array1<f64>| {
        let q = (RHO_STAR - rho[0]).exp();
        AMPLITUDE * (-q + 0.5 * q * q)
    };
    let eval = |rho: &Array1<f64>| {
        let q = (RHO_STAR - rho[0]).exp();
        OuterEval {
            cost: AMPLITUDE * (-q + 0.5 * q * q),
            gradient: array![AMPLITUDE * (q - q * q)],
            hessian: HessianValue::Unavailable,
            inner_beta_hint: Some(array![q]),
        }
    };

    let audit_problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_bounds(
            Array1::from_elem(1, -WRONG_RAIL_FACE),
            Array1::from_elem(1, WRONG_RAIL_FACE),
        );
    let mut audit_obj = audit_problem.build_objective(
        (),
        move |_: &mut (), rho: &Array1<f64>| Ok(cost(rho)),
        move |_: &mut (), rho: &Array1<f64>| Ok(eval(rho)),
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let refusal = audit_stationary_point_in(
        &mut audit_obj,
        audit_problem.config(),
        array![29.9],
        "gradient-only wrong-rail audit #2392",
    )
    .expect_err("the inward-descent upper rail must not certify");
    let reseed = refusal
        .result
        .wrong_rail_reseed
        .expect("first-order clean-tail evidence must publish an inward pull-back");
    // The reseed is the first state of the walk inward that is lower and has a slope a search
    // can follow. The recovery below goes on from there to the minimum.
    assert!(
        reseed[0] < 29.9
            && cost(&reseed) < cost(&array![29.9])
            && eval(&reseed).gradient[0] > 1.0e-3,
        "the reseed must leave the rail for a lower state with a slope: {reseed:?}",
    );

    // Exercise the actual outer optimizer from the published checkpoint. This
    // is the recovery continuation the certify/resume loop consumes: it must
    // reach and certify the known interior minimum, not merely mint a vector.
    let recovery_problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_bounds(
            Array1::from_elem(1, -WRONG_RAIL_FACE),
            Array1::from_elem(1, WRONG_RAIL_FACE),
        )
        .with_initial_rho(reseed);
    let mut recovery_obj = recovery_problem.build_objective(
        (),
        move |_: &mut (), rho: &Array1<f64>| Ok(cost(rho)),
        move |_: &mut (), rho: &Array1<f64>| Ok(eval(rho)),
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let recovered = recovery_problem
        .run(&mut recovery_obj, "gradient-only wrong-rail recovery #2392")
        .expect("the wrong-rail checkpoint must descend to the interior optimum");
    assert!(
        (recovered.rho[0] - RHO_STAR).abs() < 1.0e-3,
        "recovery must reach the known optimum ρ★={RHO_STAR}, got {:?}",
        recovered.rho,
    );
    assert!(
        recovered
            .criterion_certificate
            .as_ref()
            .is_some_and(OuterCriterionCertificate::certifies),
        "the recovered interior optimum must carry the mandatory certificate",
    );
}

/// Build an interior 1-coordinate objective `½·ρ₀²` (analytic gradient `[ρ₀]`,
/// analytic Dense Hessian `[[1]]`) and certify at `theta_hat` with NO
/// `operator_stop_reason` set — i.e. the non-flat-valley exit path a fit takes
/// when it is already stationary at iteration 0. The route publishes no gradient
/// parts, so the raw band is the `1e-12` tolerance. It declares `n = 5000`
/// observations, so the criterion resolution is `τ_stat = 1/(2n) = 1e-4`.
fn audit_interior_with_dense_curvature(
    theta_hat: Array1<f64>,
) -> Result<OuterCriterionCertificate, EstimationError> {
    let config = OuterConfig {
        tolerance: 1.0e-12,
        problem_size: crate::rho_optimizer::OuterProblemSize {
            n_obs: Some(5_000),
            p_coefficients: Some(1),
            information_count: None,
        },
        ..OuterConfig::default()
    };
    let mut obj = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .build_objective(
            (),
            move |_: &mut (), rho: &Array1<f64>| Ok(0.5 * rho[0] * rho[0]),
            move |_: &mut (), rho: &Array1<f64>| {
                Ok(OuterEval {
                    cost: 0.5 * rho[0] * rho[0],
                    gradient: array![rho[0]],
                    hessian: HessianValue::Dense(array![[1.0]]),
                    inner_beta_hint: None,
                })
            },
            None::<fn(&mut ())>,
            None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        );
    let mut result = OuterResult::new(
        theta_hat,
        0.0,
        1,
        true,
        OuterPlan {
            solver: Solver::Bfgs,
            hessian_source: HessianSource::BfgsApprox,
        },
    );
    // `operator_stop_reason` is left None: this exercises the NON-flat-valley
    // exit, proving the curvature-scaled widening is not gated to a specific
    // stop reason (#2091/#2011).
    certify_outer_optimality(&mut obj, &config, "curvature-widen-unit", &mut result)
}

/// The curvature-scaled widening is NOT gated to a `CostStallFlatValley` exit:
/// a fit already stationary at iteration 0 (a 2-parameter Gaussian-linear REML
/// with λ→0) reaches certification with `operator_stop_reason = None`, a
/// projected gradient above the raw band, and a
/// NEGLIGIBLE Newton decrement. The Newton decrement — not the exit reason — is
/// the stationarity certificate, so the point must certify.
#[test]
fn curvature_widening_certifies_stationary_point_on_any_exit_reason() {
    let raw_band = 1.0e-12;
    // |Pg| = 2e-6 > 1e-12, but ½·gᵀH⁻¹g = ½·(2e-6)² = 2e-12,
    // orders of magnitude below any outer objective tolerance: stationary to
    // second order, must certify DESPITE operator_stop_reason = None.
    let cert = audit_interior_with_dense_curvature(array![2.0e-6])
        .expect("second-order-stationary point must certify via the curvature bound");
    assert!(
        cert.certifies(),
        "curvature-stationary interior point was rejected: {}",
        cert.summary(),
    );
    assert!(
        cert.stationarity.projected_norm() > raw_band,
        "the test must exercise the ABOVE-solver-bound regime (else it proves \
         nothing about the widening): {}",
        cert.summary(),
    );
}

/// The widening is direction/curvature-aware, not a blanket loosening: a
/// genuinely non-stationary interior point (large Newton decrement) must still
/// be rejected even though the same broadened gate is reached.
#[test]
fn curvature_widening_still_rejects_genuine_nonstationarity() {
    // |Pg| = 1.0 with a unit Hessian → ½·gᵀH⁻¹g = 0.5 ≫ objective_tol, so the
    // curvature bound ‖Pg‖·√(tol/Δpred) stays FAR below ‖Pg‖ and cannot rescue
    // the point.
    let outcome = audit_interior_with_dense_curvature(array![1.0]);
    assert!(
        outcome.is_err(),
        "a genuinely non-stationary point must not be certified by the curvature bound",
    );
}

/// One settled trial of a scripted search asks for cold inner solves exactly where a
/// stuck stall lets the search go on (gam#3005). The terminal certificate reads the same
/// switch, so one raised by the stall that ends the search has the accepted point judged
/// from another inner start than it was found from. Clears the switch, as an evaluation does.
///
/// The guard counts an escape from a saddle as it counts one from a stuck stall, and only the
/// latter asks for cold solves. A script with a saddle therefore passes `saddle`, and is held
/// to the half that says when the switch may not be on.
fn assert_cold_solves_follow_the_search_3005(
    feedback: &InnerProgressFeedback,
    guard: Option<&CostStallGuard>,
    escapes_before: usize,
    went_on: bool,
    saddle: bool,
) {
    let stuck = guard.map_or(0, CostStallGuard::stuck_escapes) > escapes_before;
    let cold = feedback.force_cold.swap(false, Ordering::Relaxed);
    let due = stuck && went_on;
    assert!(
        cold == due || (saddle && !cold),
        "cold solves: {cold}, stuck stall: {stuck}, the search went on: {went_on}"
    );
}

fn terminal_fidelity_feedback() -> InnerProgressFeedback {
    InnerProgressFeedback {
        accepted_iter: Arc::new(AtomicUsize::new(0)),
        last_iters: Arc::new(AtomicUsize::new(3)),
        last_converged: Arc::new(AtomicBool::new(false)),
        force_cold: Arc::new(AtomicBool::new(false)),
    }
}

/// Standard REML regression for #2309.  The search cache contains a
/// trajectory-produced sample whose moderate gradient is paired with
/// artificial stiff curvature; the old certificate reused it and widened its
/// bound enough to certify.  Terminal certification must clear that cache,
/// evaluate once afresh, and reject the genuinely non-stationary gradient.
#[test]
fn standard_reml_certificate_uses_fresh_inner_state_2309() {
    struct StandardState {
        feedback: InnerProgressFeedback,
        coarse_cache_present: bool,
        reset_count: usize,
        fresh_evaluations: usize,
    }

    let feedback = terminal_fidelity_feedback();
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_tolerance(1.0e-6)
        .with_inner_progress_feedback(feedback.clone());
    let config = problem.config();
    let state = StandardState {
        feedback,
        coarse_cache_present: true,
        reset_count: 0,
        fresh_evaluations: 0,
    };
    let mut obj = problem.build_objective(
        state,
        |_: &mut StandardState, _: &Array1<f64>| Ok(10.0),
        |state: &mut StandardState, _: &Array1<f64>| {
            if state.coarse_cache_present {
                return Ok(OuterEval {
                    cost: 10.0,
                    gradient: array![0.5],
                    hessian: HessianValue::Dense(array![[1.25e8]]),
                    inner_beta_hint: None,
                });
            }
            state.fresh_evaluations += 1;
            state.feedback.last_iters.store(12, Ordering::Relaxed);
            state
                .feedback
                .last_converged
                .store(true, Ordering::Relaxed);
            Ok(OuterEval {
                cost: 10.0,
                gradient: array![37.0],
                hessian: HessianValue::Dense(array![[1.0]]),
                inner_beta_hint: None,
            })
        },
        Some(|state: &mut StandardState| {
            state.reset_count += 1;
            state.coarse_cache_present = false;
            state.feedback.last_iters.store(0, Ordering::Relaxed);
            state
                .feedback
                .last_converged
                .store(false, Ordering::Relaxed);
        }),
        None::<fn(&mut StandardState, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let mut result = OuterResult::new(
        array![0.0],
        10.0,
        1,
        true,
        OuterPlan {
            solver: Solver::Arc,
            hessian_source: HessianSource::Analytic,
        },
    );

    assert!(
        certify_outer_optimality(&mut obj, &config, "standard REML #2309", &mut result).is_err(),
        "the fresh gradient has real descent and must not inherit the stale widened bound",
    );
    assert_eq!(obj.state.reset_count, 1);
    assert_eq!(obj.state.fresh_evaluations, 1);
    assert_eq!(result.final_gradient(), Some(&array![37.0]));
}

/// Mixture/SAS regression for the augmented `[rho | link]` layout.  It proves
/// that terminal reset happens before the final link state is evaluated and
/// that a stale rho-only artifact cannot donate its curvature-scaled bound to
/// the fresh link-coordinate gradient.
#[test]
fn mixture_reml_certificate_recomputes_augmented_theta_fresh_2309() {
    struct MixtureState {
        feedback: InnerProgressFeedback,
        coarse_rho_cache_present: bool,
        reset_count: usize,
        fresh_evaluations: usize,
        last_theta: Option<Array1<f64>>,
    }

    let feedback = terminal_fidelity_feedback();
    let problem = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_psi_dim(1)
        .with_tolerance(1.0e-6)
        .with_inner_progress_feedback(feedback.clone());
    let config = problem.config();
    let state = MixtureState {
        feedback,
        coarse_rho_cache_present: true,
        reset_count: 0,
        fresh_evaluations: 0,
        last_theta: None,
    };
    let mut obj = problem.build_objective(
        state,
        |_: &mut MixtureState, _: &Array1<f64>| Ok(10.0),
        |state: &mut MixtureState, theta: &Array1<f64>| {
            state.last_theta = Some(theta.clone());
            if state.coarse_rho_cache_present {
                return Ok(OuterEval {
                    cost: 10.0,
                    gradient: array![0.0, 0.5],
                    hessian: HessianValue::Dense(array![[1.0, 0.0], [0.0, 1.25e8]]),
                    inner_beta_hint: None,
                });
            }
            state.fresh_evaluations += 1;
            state.feedback.last_iters.store(14, Ordering::Relaxed);
            state
                .feedback
                .last_converged
                .store(true, Ordering::Relaxed);
            Ok(OuterEval {
                cost: 10.0,
                gradient: array![0.0, 37.0],
                hessian: HessianValue::Dense(array![[1.0, 0.0], [0.0, 1.0]]),
                inner_beta_hint: None,
            })
        },
        Some(|state: &mut MixtureState| {
            state.reset_count += 1;
            state.coarse_rho_cache_present = false;
            state.last_theta = None;
            state.feedback.last_iters.store(0, Ordering::Relaxed);
            state
                .feedback
                .last_converged
                .store(false, Ordering::Relaxed);
        }),
        None::<fn(&mut MixtureState, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let theta_hat = array![0.2, -0.8];
    let mut result = OuterResult::new(
        theta_hat.clone(),
        10.0,
        1,
        true,
        OuterPlan {
            solver: Solver::Arc,
            hessian_source: HessianSource::Analytic,
        },
    );

    assert!(
        certify_outer_optimality(&mut obj, &config, "mixture REML #2309", &mut result).is_err(),
        "the fresh link gradient has real descent and must not inherit the stale widened bound",
    );
    assert_eq!(obj.state.reset_count, 1);
    assert_eq!(obj.state.fresh_evaluations, 1);
    assert_eq!(obj.state.last_theta.as_ref(), Some(&theta_hat));
    assert_eq!(result.final_gradient(), Some(&array![0.0, 37.0]));
}

/// The #2269 fixture's REML criterion: exactly flat in `ρ`, with an analytic
/// score formed from two channels of magnitude 80 that cancel, `½λ tr(H⁻¹S) =
/// ½rank = 80` against `logdet_s = −½rank`. `residual` is the forward-error
/// remainder of that sum, all of which lands in the KKT channel.
const SCORE_CHANNEL_2269: f64 = 80.0;

fn problem_size_2269() -> crate::rho_optimizer::OuterProblemSize {
    crate::rho_optimizer::OuterProblemSize {
        n_obs: Some(1_000),
        p_coefficients: Some(10),
        information_count: None,
    }
}

fn score_parts_2269(residual: f64) -> crate::estimate::outer_eval_capture::RhoGradientParts {
    crate::estimate::outer_eval_capture::RhoGradientParts {
        index: 0,
        lambda: 1.0,
        block_quadratic: 0.0,
        rank: 160,
        penalty_share: None,
        dim: 160,
        fixed_beta: 0.0,
        logdet_h: SCORE_CHANNEL_2269,
        frozen_logdet_h: SCORE_CHANNEL_2269,
        mode_response_logdet_h: 0.0,
        logdet_s: -SCORE_CHANNEL_2269,
        total: residual,
    }
}

/// The caller's tolerance is far below what the score's own arithmetic can
/// resolve: `τ = 1e-14·(1 + 80)` against a rounding band of `γ_m·160`.
fn config_2269() -> OuterConfig {
    OuterConfig {
        tolerance: 1.0e-14,
        problem_size: problem_size_2269(),
        ..OuterConfig::default()
    }
}

/// The score's rounding band `ε` (Theorem 9) at a sub-resolution residual.
fn score_rounding_band_2269() -> f64 {
    let evidence = crate::estimate::outer_eval_capture::CertificateEvidence {
        quadrature: None,
        parts: vec![score_parts_2269(0.0)],
        ..Default::default()
    };
    let band = outer_coordinate_bands(&config_2269(), 1, &evidence)
        .expect("the fixture declares its problem size")[0]
        .expect("the fixture publishes the score's parts");
    assert!(band.is_arithmetic_limited(), "the fixture must sit below the score's resolution");
    band.epsilon
}

fn audit_gradient_only_roundoff_residual_2269(
    residual: f64,
) -> Result<OuterCriterionCertificate, EstimationError> {
    let config = config_2269();
    // The value oracle is exactly flat. `residual` represents the forward-error
    // remainder of its analytic matrix-factorization score: this is the
    // gradient-only case, so no Hessian/decrement or trajectory-noise rescue is
    // available to the final certificate.
    let mut obj = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .build_objective(
            (),
            move |_: &mut (), _: &Array1<f64>| Ok(SCORE_CHANNEL_2269),
            move |_: &mut (), _: &Array1<f64>| {
                crate::estimate::outer_eval_capture::record_certificate_parts(&[
                    score_parts_2269(residual),
                ]);
                Ok(OuterEval {
                    cost: SCORE_CHANNEL_2269,
                    gradient: array![residual],
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                })
            },
            None::<fn(&mut ())>,
            None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        );
    let mut result = OuterResult::new(
        array![0.0],
        SCORE_CHANNEL_2269,
        1,
        true,
        OuterPlan {
            solver: Solver::Bfgs,
            hessian_source: HessianSource::BfgsApprox,
        },
    );
    certify_outer_optimality(
        &mut obj,
        &config,
        "gradient-only-roundoff-audit-2269",
        &mut result,
    )
}

/// #2269 / #2954 — a gradient-only certificate judges a score at the rounding
/// resolution of the channels that score was summed from, not at a floor
/// anchored to the criterion's value (the deleted `|V|·√ε`). The verdict is
/// labelled arithmetic-limited because the caller asked for less than that
/// resolution can prove.
#[test]
fn gradient_only_certificate_uses_the_scores_own_rounding_resolution_2269() {
    let epsilon = score_rounding_band_2269();
    let residual = 0.5 * epsilon;

    let certificate = audit_gradient_only_roundoff_residual_2269(residual)
        .expect("a flat score's sub-rounding residual must certify without curvature or probes");
    assert!(certificate.certifies());
    // The residual itself enters the KKT channel, so the judged band exceeds
    // the residual-free `ε` by `γ_m·residual`, below `ε·1e-12`.
    let bound = certificate.stationarity.bound();
    assert!(bound >= epsilon && bound - epsilon <= 1.0e-12 * epsilon);
    assert_eq!(certificate.stationarity.rung().label, "arithmetic-limited");
    assert!(!certificate.stationarity.rung().derived_standard);
    assert!(certificate.stationarity.projected_norm() <= certificate.stationarity.bound());
}

#[test]
fn gradient_only_certificate_rejects_residual_above_the_scores_rounding_2269() {
    assert!(audit_gradient_only_roundoff_residual_2269(3.0 * score_rounding_band_2269()).is_err());
}

/// Slope reported on the saturated coordinate's gradient (#2299). In the bias
/// case it is deterministic logdet-cancellation noise inconsistent with the flat
/// value; in the slope case it is the true ramp slope the value actually carries.
const SATURATED_FLAT_SLOPE_2299: f64 = 3.2e-2;

/// Criterion for a two-coordinate outer surface at ρ̂ = 0. Coordinate 0 is
/// genuinely curved (½ρ₀²); coordinate 1 is a fully-saturated smooth's log-λ.
/// With `real_slope == false` the criterion is EXACTLY flat in ρ₁ (its reported
/// gradient is pure numerical bias); with `real_slope == true` it carries a real
/// `SATURATED_FLAT_SLOPE_2299` ramp whose value moves under a unit log-λ step.
fn saturated_flat_cost_2299(real_slope: bool, rho: &Array1<f64>) -> f64 {
    let base = 0.5 * rho[0] * rho[0] + 1.0;
    if real_slope {
        base + SATURATED_FLAT_SLOPE_2299 * rho[1]
    } else {
        base
    }
}

/// Drive the terminal certifier at ρ̂ = 0 on the #2299 saturated-coordinate
/// surface. The measured projected gradient is `[0, 3.2e-2]` and the outer
/// Hessian is `diag(1, 0)` (ρ₁'s curvature collapsed to zero, edf saturated) in
/// BOTH cases — they differ only in whether the objective VALUE moves along ρ₁
/// under the large-step probe, which is exactly what the flatness certificate
/// arbitrates.
fn certify_saturated_flat_coordinate_2299(
    real_slope: bool,
) -> Result<OuterCriterionCertificate, EstimationError> {
    let problem = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_tolerance(1.0e-6);
    let config = problem.config();
    let mut obj = problem.build_objective(
        (),
        move |_: &mut (), rho: &Array1<f64>| Ok(saturated_flat_cost_2299(real_slope, rho)),
        move |_: &mut (), rho: &Array1<f64>| {
            Ok(OuterEval {
                cost: saturated_flat_cost_2299(real_slope, rho),
                gradient: array![rho[0], SATURATED_FLAT_SLOPE_2299],
                hessian: HessianValue::Dense(array![[1.0, 0.0], [0.0, 0.0]]),
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let mut result = OuterResult::new(
        array![0.0, 0.0],
        saturated_flat_cost_2299(real_slope, &array![0.0, 0.0]),
        1,
        true,
        OuterPlan {
            solver: Solver::Arc,
            hessian_source: HessianSource::Analytic,
        },
    );
    certify_outer_optimality(&mut obj, &config, "large-step-flatness-2299", &mut result)
}

/// A coordinate whose curvature has collapsed and whose VALUE is flat under a
/// full e-fold λ move must certify even though its analytic gradient carries a
/// deterministic 3.2e-2 cancellation bias (the reproducibility floor cannot see
/// a deterministic bias, and the Newton decrement anti-rescues on the near-null
/// direction). The large-step probe proves the coordinate is flat and projects
/// its biased component out of |Pg|.
#[test]
fn large_step_flatness_certifies_saturated_coordinate_bias_2299() {
    let cert = certify_saturated_flat_coordinate_2299(false)
        .expect("a coordinate flat under a full e-fold λ move must certify despite its biased gradient");
    assert!(cert.certifies(), "{}", cert.summary());
    assert!(
        cert.stationarity.projected_norm() <= cert.stationarity.bound(),
        "certified residual {:.3e} exceeds bound {:.3e}",
        cert.stationarity.projected_norm(),
        cert.stationarity.bound(),
    );
    // The bias was PROJECTED OUT — not merely absorbed by a widened bound: the
    // certified residual is the (vanishing) gradient of the genuinely-curved
    // coordinate, well below the biased 3.2e-2 the raw gradient reported.
    assert!(
        cert.stationarity.projected_norm() < 0.5 * SATURATED_FLAT_SLOPE_2299,
        "the saturated coordinate's biased gradient was not removed: {}",
        cert.summary(),
    );
}

/// The SAME surface with a REAL slope on the saturated coordinate — its value
/// moves under the large-step probe — must still refuse: a genuine pseudologdet
/// ramp is not flat, so its gradient component stays in |Pg| and the point is
/// non-stationary.
#[test]
fn large_step_flatness_rejects_real_slope_coordinate_2299() {
    let err = certify_saturated_flat_coordinate_2299(true)
        .expect_err("a coordinate whose value MOVES under a full e-fold λ step is not flat and must refuse");
    let msg = format!("{err}");
    assert!(
        msg.contains("stationary") || msg.contains("converge"),
        "rejection must be a typed stationarity failure, got: {msg}"
    );
}

/// The projection must NOT blunt the certificate's real job: genuine
/// non-stationarity on a FREE (interior) coordinate must still reject the
/// point even when a different coordinate is railed.
#[test]
fn certificate_rejects_genuine_interior_nonstationarity() {
    let bounded = OuterConfig {
        model_domain_bounds: Some((array![-5.0, -5.0], array![5.0, 5.0])),
        ..OuterConfig::default()
    };
    // ρ₁ railed at the upper bound (KKT-balanced slope −7), but ρ₀ = 2.5 is
    // interior with analytic slope 2.5 — real feasible descent remains, so
    // certification must fail with typed non-convergence.
    let err = audit_at_railed_optimum(&bounded, array![2.5, 5.0], -7.0)
        .expect_err("interior non-stationarity must reject certification");
    let msg = format!("{err}");
    assert!(
        msg.contains("stationary") || msg.contains("converge"),
        "rejection must be a typed stationarity failure, got: {msg}"
    );
}

/// With nothing railed, the projection is the identity: an interior
/// stationary point certifies with an empty railed list.
#[test]
fn certificate_full_space_unchanged_when_nothing_railed() {
    let bounded = OuterConfig {
        model_domain_bounds: Some((array![-30.0, -30.0], array![30.0, 30.0])),
        ..OuterConfig::default()
    };
    // Interior optimum far from both bounds; slope 0 on ρ₁ and ρ₀ at its
    // quadratic minimum, so the analytic gradient vanishes identically.
    let cert = audit_at_railed_optimum(&bounded, array![0.0, 1.0], 0.0)
        .expect("interior stationary point must certify");
    assert!(
        cert.lambdas_railed.is_empty(),
        "no coordinate is near a bound: {}",
        cert.summary(),
    );
    assert!(
        cert.certifies(),
        "consistent interior optimum flagged: {}",
        cert.summary(),
    );
}

// The two `outer_scaled_tolerance_*` tests that lived here have
// been removed: the helper is gone in favor of opt 0.5.0's
// `GradientTolerance::relative_to_cost(τ)`. Equivalent threshold
// coverage now lives upstream as
// `opt::tests::gradient_tolerance_relative_to_cost_matches_textbook_form`.

struct FailingSeedMaterializationOperator {
    dim: usize,
}

impl HessianOperator for FailingSeedMaterializationOperator {
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_into(&self, v: &Array1<f64>, out: &mut Array1<f64>) -> Result<(), ObjectiveEvalError> {
        out.assign(v);
        Ok(())
    }

    fn materialization(&self) -> HessianMaterialization {
        HessianMaterialization::Explicit
    }

    fn materialize_dense(&self) -> Result<Array2<f64>, ObjectiveEvalError> {
        Err(ObjectiveEvalError::fatal("seed materialization failed"))
    }
}

#[test]
fn materialize_dense_uses_single_batched_apply_mat() {
    struct BatchedOnlyHessian {
        matrix: Array2<f64>,
        apply_calls: Arc<AtomicUsize>,
        apply_mat_calls: Arc<AtomicUsize>,
        rhs_columns: Arc<AtomicUsize>,
    }

    impl HessianOperator for BatchedOnlyHessian {
        fn dim(&self) -> usize {
            self.matrix.nrows()
        }

        fn apply_into(
            &self,
            v: &Array1<f64>,
            out: &mut Array1<f64>,
        ) -> Result<(), ObjectiveEvalError> {
            self.apply_calls.fetch_add(1, Ordering::Relaxed);
            out.assign(&self.matrix.dot(v));
            Ok(())
        }

        fn apply_mat(
            &self,
            factor: ArrayView2<'_, f64>,
        ) -> Result<Array2<f64>, ObjectiveEvalError> {
            self.apply_mat_calls.fetch_add(1, Ordering::Relaxed);
            self.rhs_columns
                .fetch_add(factor.ncols(), Ordering::Relaxed);
            Ok(self.matrix.dot(&factor))
        }

        fn materialization(&self) -> HessianMaterialization {
            HessianMaterialization::BatchedHvp
        }
    }

    let apply_calls = Arc::new(AtomicUsize::new(0));
    let apply_mat_calls = Arc::new(AtomicUsize::new(0));
    let rhs_columns = Arc::new(AtomicUsize::new(0));
    let op = BatchedOnlyHessian {
        matrix: array![[2.0, 0.25, -0.5], [0.5, 3.0, 1.0], [-0.25, 2.0, 4.0]],
        apply_calls: Arc::clone(&apply_calls),
        apply_mat_calls: Arc::clone(&apply_mat_calls),
        rhs_columns: Arc::clone(&rhs_columns),
    };

    let dense = op
        .materialize_dense()
        .expect("batched dense materialization");
    let expected = array![[2.0, 0.375, -0.375], [0.375, 3.0, 1.5], [-0.375, 1.5, 4.0]];
    assert_eq!(dense, expected);
    assert_eq!(
        apply_mat_calls.load(Ordering::Relaxed),
        1,
        "dense materialization must batch all identity columns into one apply_mat call"
    );
    assert_eq!(
        rhs_columns.load(Ordering::Relaxed),
        3,
        "the single batched materialization call must include every identity RHS"
    );
    assert_eq!(
        apply_calls.load(Ordering::Relaxed),
        0,
        "operators with batched apply_mat must not be probed column-by-column"
    );
}

#[test]
fn plan_analytic_hessian_selects_arc() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 3,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Arc);
    assert_eq!(p.hessian_source, HessianSource::Analytic);
}

#[test]
fn plan_reserves_analytic_hessian_for_terminal_certificate_2359() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 3,
        psi_dim: 1,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: true,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn plan_no_hessian_few_params_selects_bfgs() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 3,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn plan_no_hessian_many_params_selects_bfgs() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 12,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn plan_cost_only_few_params_fails_loudly_with_bfgs() {
    // No analytic gradient, no analytic Hessian, few params, no
    // fixed-point lane: a genuinely cost-only objective, which is a
    // programming error since every outer objective now supplies an
    // analytic gradient. The planner emits Bfgs, which the runner rejects
    // loudly for needing a gradient the objective cannot supply — by
    // design, a cost-only objective has no working primary.
    let cap = OuterCapability {
        gradient: Derivative::Unavailable,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 5,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
}

#[test]
fn plan_cost_only_many_params_with_fixed_point_still_efs() {
    // With the fixed-point lane eligible (many params,
    // fixed_point_available), a no-gradient/no-Hessian objective still
    // gets Efs.
    let cap = OuterCapability {
        gradient: Derivative::Unavailable,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 20,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Efs);
    assert_eq!(p.hessian_source, HessianSource::EfsFixedPoint);
}

#[test]
fn plan_cost_only_few_params_with_fixed_point_uses_only_valid_solver() {
    let cap = OuterCapability {
        gradient: Derivative::Unavailable,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 2,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let selected = plan(&cap);
    assert_eq!(selected.solver, Solver::Efs);
    assert_eq!(selected.hessian_source, HessianSource::EfsFixedPoint);
}

#[test]
fn plan_no_gradient_with_declared_hessian_stays_bfgs() {
    // Contradictory capability (Hessian declared but no gradient) keeps the
    // Bfgs reject-with-context path.
    let cap = OuterCapability {
        gradient: Derivative::Unavailable,
        hessian: DeclaredHessianForm::Either,
        n_params: 4,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn plan_efs_selected_single_param_when_penalty_like() {
    // No coordinate count gates the fixed-point lane: even a one-coordinate,
    // analytic-gradient, penalty-like objective with a fixed-point hook plans
    // EFS rather than BFGS.
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 1,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Efs);
    assert_eq!(p.hessian_source, HessianSource::EfsFixedPoint);
}

#[test]
fn plan_efs_selected_for_penalty_like_many_params() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 15,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Efs);
    assert_eq!(p.hessian_source, HessianSource::EfsFixedPoint);
}

#[test]
fn plan_penalty_like_without_fixed_point_stays_bfgs() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 15,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn plan_efs_selected_few_params_when_penalty_like() {
    // The former ≤8-coordinate BFGS crossover routed exactly the failing
    // small fits (2–7 ρ coords) into the fragile Wolfe/probe lane while large
    // fits got the robust trace-based fixed point. A fixed-point-capable,
    // all-penalty-like objective now routes to EFS at every dimension (see
    // `OuterCapability::efs_plan_eligible`).
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 5,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Efs);
    assert_eq!(p.hessian_source, HessianSource::EfsFixedPoint);
}

#[test]
fn plan_efs_not_selected_with_analytic_hessian() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 20,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    // Arc is always preferred when analytic Hessian is available.
    assert_eq!(p.solver, Solver::Arc);
}

#[test]
fn plan_efs_allowed_with_barrier_config() {
    // When barrier_config is present (monotonicity constraints), EFS is
    // still selected at plan time. The runtime barrier-curvature guard
    // in the EFS loop handles safety.
    let barrier = BarrierConfig {
        tau: 1e-6,
        constrained_indices: vec![0, 1],
        lower_bounds: vec![0.0, 0.0],
        bound_signs: vec![1.0, 1.0],
    };
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 15,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: Some(barrier),
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Efs);
    assert_eq!(p.hessian_source, HessianSource::EfsFixedPoint);
}

#[test]
fn plan_efs_allowed_with_barrier_config_no_gradient() {
    // Even without analytic gradient, EFS is selected when all coords
    // are penalty-like and the problem is above the small-problem
    // BFGS cutoff, regardless of barrier presence.
    let barrier = BarrierConfig {
        tau: 1e-6,
        constrained_indices: vec![0],
        lower_bounds: vec![0.0],
        bound_signs: vec![1.0],
    };
    let cap = OuterCapability {
        gradient: Derivative::Unavailable,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 20,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: Some(barrier),
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Efs);
    assert_eq!(p.hessian_source, HessianSource::EfsFixedPoint);
}

#[test]
fn barrier_curvature_significant_blocks_efs_at_runtime() {
    // Verify that barrier_curvature_is_significant correctly detects
    // when coefficients are near their bounds.
    let barrier = BarrierConfig {
        tau: 1e-6,
        constrained_indices: vec![0],
        lower_bounds: vec![0.0],
        bound_signs: vec![1.0],
    };
    // β very close to bound → curvature is large
    let beta_near = Array1::from_vec(vec![0.001]);
    assert!(barrier.barrier_curvature_is_significant(&beta_near, 1.0, 0.01));

    // β far from bound → curvature is negligible
    let beta_far = Array1::from_vec(vec![10.0]);
    assert!(!barrier.barrier_curvature_is_significant(&beta_far, 1.0, 0.01));
}

#[test]
fn barrier_curvature_locally_concentrated_covers_both_failure_modes() {
    // τ = 1e-6 (BarrierConfig default).
    // For the dimensional check τ/Δ² ≥ saturation_threshold:
    //   • Δ = 1e-3 ⇒ τ/Δ² = 1.0 (right at saturation = 1.0)
    //   • Δ = 1e-2 ⇒ τ/Δ² = 1e-2 (well below)
    //   • Δ = 1e-4 ⇒ τ/Δ² = 100 (well above)
    let barrier = BarrierConfig {
        tau: 1e-6,
        constrained_indices: vec![0, 1],
        lower_bounds: vec![0.0, 0.0],
        bound_signs: vec![1.0, 1.0],
    };

    // Mode (b) symmetric near-boundary: slacks uniform & both small.
    // With saturation = 1.0, Δ = 1e-2 stays under the saturation
    // wall and ratio is healthy → not concentrated. Δ = 1e-4
    // saturates absolutely → concentrated.
    let mild_uniform = Array1::from_vec(vec![1.0e-2, 1.0e-2]);
    assert!(!barrier.barrier_curvature_locally_concentrated(&mild_uniform, 0.1, 1.0));
    let tight_uniform = Array1::from_vec(vec![1.0e-4, 1.0e-4]);
    assert!(barrier.barrier_curvature_locally_concentrated(&tight_uniform, 0.1, 1.0));

    // Mode (b) is gated by saturation_threshold: with a very large
    // threshold (effectively disabling (b)), tight uniform stops
    // tripping until you also relax (a) — the asymmetric ratio
    // check — which on uniform slacks is necessarily false.
    assert!(!barrier.barrier_curvature_locally_concentrated(&tight_uniform, 0.1, 1.0e9));

    // Large uniform slacks: neither mode trips.
    let large_uniform = Array1::from_vec(vec![10.0, 10.0]);
    assert!(!barrier.barrier_curvature_locally_concentrated(&large_uniform, 0.1, 1.0));

    // Mode (a) asymmetric concentration: one slack 100× tighter
    // than the other, all in a regime where mode (b) DOESN'T fire.
    // Δ_min = 1e-2 ⇒ τ/Δ² = 1e-2 ≪ 1.0 saturation. So only the
    // ratio check is doing work here.
    let imbalanced = Array1::from_vec(vec![1.0e-2, 1.0]);
    assert!(barrier.barrier_curvature_locally_concentrated(&imbalanced, 0.1, 1.0));
    // With a permissive ratio (1e-3) and mode (b) effectively off
    // (huge threshold), neither check trips.
    assert!(!barrier.barrier_curvature_locally_concentrated(&imbalanced, 1.0e-3, 1.0e9));

    // Infeasible (β ≤ l) → conservatively concentrated.
    let infeasible = Array1::from_vec(vec![-0.5, 1.0]);
    assert!(barrier.barrier_curvature_locally_concentrated(&infeasible, 0.1, 1.0));
}

#[test]
fn hessian_result_reports_analytic_variant() {
    let h = Array2::<f64>::eye(3);
    let result = HessianValue::Dense(h.clone());
    assert!(result.is_analytic());
    match result {
        HessianValue::Dense(extracted) => assert_eq!(extracted, h),
        HessianValue::Operator(_) | HessianValue::Unavailable => {
            panic!("expected dense analytic Hessian")
        }
    }
}

#[test]
fn zero_params_selects_arc() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 0,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Arc);
    assert_eq!(p.hessian_source, HessianSource::Analytic);
}

#[test]
fn closure_objective_delegates() {
    let mut obj = ClosureObjective {
        state: 42_i32,
        cap: OuterCapability {
            gradient: Derivative::Analytic,
            hessian: DeclaredHessianForm::Unavailable,
            n_params: 1,
            psi_dim: 0,
            fixed_point_available: false,
            barrier_config: None,
            prefer_gradient_only: false,
            disable_fixed_point: false,
        },
        cost_fn: |_: &mut i32, _: &Array1<f64>| Ok(1.0),
        eval_fn: |_: &mut i32, _: &Array1<f64>| {
            Ok(OuterEval {
                cost: 1.0,
                gradient: Array1::zeros(1),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        eval_order_fn: None::<
            fn(&mut i32, &Array1<f64>, OuterEvalOrder) -> Result<OuterEval, EstimationError>,
        >,
        reset_fn: Some(|st: &mut i32| {
            *st = 42;
        }),
        efs_fn: None::<fn(&mut i32, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        fixed_point_certificate_fn: None,
        exact_polish_fn: None,
        rail_face_limit_fn: None,
        zero_smoothing_face_fn: None,
        criterion_invariance_fn: None,
        criterion_rank_fn: None,
        incumbent_mode_excess_fn: None,
        seed_fn: None::<fn(&mut i32, &Array1<f64>) -> Result<SeedOutcome, EstimationError>>,
        terminal_eval_order: None,
    };
    assert_eq!(obj.capability().n_params, 1);
    assert_eq!(obj.eval_cost(&Array1::zeros(1)).unwrap(), 1.0);
}

#[test]
fn closure_terminal_order_overrides_efs_finalization() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable);
    let mut obj = problem
        .build_objective_with_eval_order(
            (Vec::<OuterEvalOrder>::new(), 0usize),
            |_, _: &Array1<f64>| Ok(0.0),
            |_, _: &Array1<f64>| {
                Ok(OuterEval {
                    cost: 0.0,
                    gradient: array![0.0],
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                })
            },
            |state: &mut (Vec<OuterEvalOrder>, usize),
             _: &Array1<f64>,
             order: OuterEvalOrder| {
                state.0.push(order);
                Ok(OuterEval {
                    cost: 0.0,
                    gradient: array![0.0],
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                })
            },
            None::<fn(&mut (Vec<OuterEvalOrder>, usize))>,
            Some(
                |state: &mut (Vec<OuterEvalOrder>, usize), _: &Array1<f64>| {
                    state.1 += 1;
                    Ok(EfsEval {
                        cost: 0.0,
                        steps: vec![0.0],
                        beta: None,
                        psi_gradient: None,
                        psi_indices: None,
                        inner_hessian_scale: None,
                        consecutive_restored_incumbents: None,
                    })
                },
            ),
        )
        .with_terminal_eval_order(OuterEvalOrder::ValueAndGradient);
    let efs_plan = OuterPlan {
        solver: Solver::Efs,
        hessian_source: HessianSource::EfsFixedPoint,
    };

    obj.finalize_outer_result(&array![0.0], &efs_plan)
        .expect("terminal analytic installation");

    assert_eq!(obj.state.0, vec![OuterEvalOrder::ValueAndGradient]);
    assert_eq!(
        obj.state.1, 0,
        "the EFS search evaluator must not overwrite analytic terminal ownership",
    );
}

#[test]
fn closure_objective_seed_inner_state_delegates_when_hook_present() {
    let mut obj = ClosureObjective {
        state: Vec::<f64>::new(),
        cap: OuterCapability {
            gradient: Derivative::Analytic,
            hessian: DeclaredHessianForm::Unavailable,
            n_params: 1,
            psi_dim: 0,
            fixed_point_available: false,
            barrier_config: None,
            prefer_gradient_only: false,
            disable_fixed_point: false,
        },
        cost_fn: |_: &mut Vec<f64>, _: &Array1<f64>| Ok(0.0),
        eval_fn: |_: &mut Vec<f64>, _: &Array1<f64>| {
            Ok(OuterEval {
                cost: 0.0,
                gradient: Array1::zeros(1),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        eval_order_fn: None::<
            fn(&mut Vec<f64>, &Array1<f64>, OuterEvalOrder) -> Result<OuterEval, EstimationError>,
        >,
        reset_fn: None::<fn(&mut Vec<f64>)>,
        efs_fn: None::<fn(&mut Vec<f64>, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        fixed_point_certificate_fn: None,
        exact_polish_fn: None,
        rail_face_limit_fn: None,
        zero_smoothing_face_fn: None,
        criterion_invariance_fn: None,
        criterion_rank_fn: None,
        incumbent_mode_excess_fn: None,
        seed_fn: None::<fn(&mut Vec<f64>, &Array1<f64>) -> Result<SeedOutcome, EstimationError>>,
        terminal_eval_order: None,
    }
    .with_seed_inner_state(|state: &mut Vec<f64>, beta: &Array1<f64>| {
        state.extend(beta.iter().copied());
        Ok(SeedOutcome::Installed)
    });

    let outcome = obj.seed_inner_state(&array![1.5, -2.0]).unwrap();
    assert_eq!(outcome, SeedOutcome::Installed);
    assert_eq!(obj.state, vec![1.5, -2.0]);
}

#[test]
fn writable_inner_seed_hook_does_not_authorize_off_target_evaluations() {
    #[derive(Default)]
    struct State {
        seen: Vec<Array1<f64>>,
        seed_calls: usize,
    }

    let literal_seed = array![0.375];
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(literal_seed.clone())
        .with_bounds(array![-8.0], array![8.0])
        .with_max_iter(1);
    let literal_for_cost = literal_seed.clone();
    let literal_for_eval = literal_seed.clone();
    let mut obj = problem
        .build_objective(
            State::default(),
            move |state: &mut State, theta: &Array1<f64>| {
                state.seen.push(theta.clone());
                let delta = theta[0] - literal_for_cost[0];
                Ok(0.5 * delta * delta)
            },
            move |state: &mut State, theta: &Array1<f64>| {
                state.seen.push(theta.clone());
                let delta = theta[0] - literal_for_eval[0];
                Ok(OuterEval {
                    cost: 0.5 * delta * delta,
                    gradient: array![delta],
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: Some(array![11.0]),
                })
            },
            None::<fn(&mut State)>,
            None::<fn(&mut State, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        )
        .with_seed_inner_state(|state: &mut State, _: &Array1<f64>| {
            state.seed_calls += 1;
            Ok(SeedOutcome::Installed)
        });
    let config = problem.config();
    let cap = obj.capability();
    let the_plan = plan(&cap);
    let outcome = run_outer_with_plan(
        &mut obj,
        &config,
        "writable seed hook phase authority",
        &cap,
        &the_plan,
        true,
    )
    .expect("literal stationary seed must be accepted");
    assert!(matches!(outcome, PlanRunOutcome::Converged(_)));
    assert!(!obj.state.seen.is_empty());
    assert!(obj.state.seen.iter().all(|theta| {
        theta.len() == literal_seed.len()
            && theta
                .iter()
                .zip(literal_seed.iter())
                .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
    }));
    assert_eq!(
        obj.state.seed_calls, 0,
        "a writable hook is cache replay capability, not permission to invent a continuation phase",
    );
}

#[test]
fn auxiliary_psi_is_never_synthetically_oversmoothed() {
    #[derive(Default)]
    struct State {
        seen: Vec<Array1<f64>>,
    }

    let literal_seed = array![0.25, -1.75];
    let problem = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_psi_dim(1)
        .with_initial_rho(literal_seed.clone())
        .with_bounds(array![-8.0, -8.0], array![8.0, 8.0])
        .with_max_iter(1);
    let literal_for_cost = literal_seed.clone();
    let literal_for_eval = literal_seed.clone();
    let mut obj = problem
        .build_objective(
            State::default(),
            move |state: &mut State, theta: &Array1<f64>| {
                state.seen.push(theta.clone());
                let delta = theta - &literal_for_cost;
                Ok(0.5 * delta.dot(&delta))
            },
            move |state: &mut State, theta: &Array1<f64>| {
                state.seen.push(theta.clone());
                let delta = theta - &literal_for_eval;
                Ok(OuterEval {
                    cost: 0.5 * delta.dot(&delta),
                    gradient: delta,
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: Some(array![7.0]),
                })
            },
            None::<fn(&mut State)>,
            None::<fn(&mut State, &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        )
        .with_seed_inner_state(|_: &mut State, _: &Array1<f64>| Ok(SeedOutcome::Installed));
    let config = problem.config();
    let cap = obj.capability();
    let the_plan = plan(&cap);
    let outcome = run_outer_with_plan(
        &mut obj,
        &config,
        "psi phase authority",
        &cap,
        &the_plan,
        true,
    )
    .expect("literal stationary joint seed must be accepted");
    assert!(matches!(outcome, PlanRunOutcome::Converged(_)));
    assert!(!obj.state.seen.is_empty());
    assert!(obj
        .state
        .seen
        .iter()
        .all(|theta| theta[1].to_bits() == literal_seed[1].to_bits()));
}

#[test]
fn hybrid_efs_backtracking_uses_half_step_after_first_rejection() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 12,
        psi_dim: 1,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let mut obj = ClosureObjective {
        state: (),
        cap: cap.clone(),
        cost_fn: |_: &mut (), theta: &Array1<f64>| {
            let psi = theta[11];
            let cost = if (psi - 0.0).abs() < 1e-12 {
                1.0
            } else if (psi - 0.5).abs() < 1e-12 {
                0.5
            } else {
                2.0
            };
            Ok(cost)
        },
        eval_fn: |_: &mut (), theta: &Array1<f64>| {
            Ok(OuterEval {
                cost: theta[11].abs(),
                gradient: Array1::zeros(theta.len()),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        eval_order_fn: None::<
            fn(&mut (), &Array1<f64>, OuterEvalOrder) -> Result<OuterEval, EstimationError>,
        >,
        reset_fn: None::<fn(&mut ())>,
        efs_fn: Some(|_: &mut (), theta: &Array1<f64>| {
            let mut steps = vec![0.0; theta.len()];
            steps[11] = 1.0;
            Ok(EfsEval {
                cost: 1.0,
                steps,
                beta: None,
                psi_gradient: Some(array![1.0]),
                psi_indices: Some(vec![11]),
                inner_hessian_scale: None,
                consecutive_restored_incumbents: None,
            })
        }),
        fixed_point_certificate_fn: None,
        exact_polish_fn: None,
        rail_face_limit_fn: None,
        zero_smoothing_face_fn: None,
        criterion_invariance_fn: None,
        criterion_rank_fn: None,
        incumbent_mode_excess_fn: None,
        seed_fn: None::<fn(&mut (), &Array1<f64>) -> Result<SeedOutcome, EstimationError>>,
        terminal_eval_order: None,
    };
    let config = OuterConfig::default();
    let mut bridge = OuterFixedPointBridge {
        obj: &mut obj,
        layout: cap.theta_layout(),
        barrier_config: None,
        config: &config,
        evaluated_inner_seed: Arc::new(Mutex::new(None)),
        last_restored_incumbent_streak: None,
        recurrent_incumbent_exit: Arc::new(Mutex::new(None)),
        progress: FixedPointProgress::new(),
        unprogressing_exit: Arc::new(Mutex::new(None)),
    };

    let sample = bridge
        .eval_step(&Array1::zeros(cap.n_params))
        .expect("hybrid EFS step should backtrack cleanly");

    assert_eq!(sample.status, FixedPointStatus::Continue);
    assert_eq!(sample.step.len(), cap.n_params);
    assert_eq!(sample.step[11], 0.5);
    assert!(
        sample
            .step
            .iter()
            .enumerate()
            .all(|(idx, &value)| idx == 11 || value == 0.0)
    );
}

#[test]
fn hybrid_efs_backtracking_propagates_fatal_cost_failure() {
    const SENTINEL: &str = "#2481 fatal value-probe artifact";
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 1,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let mut obj = ClosureObjective {
        state: (),
        cap: cap.clone(),
        cost_fn: |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(SENTINEL.to_string()))
        },
        eval_fn: |_: &mut (), theta: &Array1<f64>| {
            Ok(OuterEval {
                cost: 1.0,
                gradient: Array1::zeros(theta.len()),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        eval_order_fn: None::<
            fn(&mut (), &Array1<f64>, OuterEvalOrder) -> Result<OuterEval, EstimationError>,
        >,
        reset_fn: None::<fn(&mut ())>,
        efs_fn: Some(|_: &mut (), _: &Array1<f64>| {
            Ok(EfsEval {
                cost: 1.0,
                steps: vec![1.0],
                beta: None,
                psi_gradient: None,
                psi_indices: None,
                inner_hessian_scale: None,
                consecutive_restored_incumbents: None,
            })
        }),
        fixed_point_certificate_fn: None,
        exact_polish_fn: None,
        rail_face_limit_fn: None,
        zero_smoothing_face_fn: None,
        criterion_invariance_fn: None,
        criterion_rank_fn: None,
        incumbent_mode_excess_fn: None,
        seed_fn: None::<fn(&mut (), &Array1<f64>) -> Result<SeedOutcome, EstimationError>>,
        terminal_eval_order: None,
    };
    let config = OuterConfig::default();
    let mut bridge = OuterFixedPointBridge {
        obj: &mut obj,
        layout: cap.theta_layout(),
        barrier_config: None,
        config: &config,
        evaluated_inner_seed: Arc::new(Mutex::new(None)),
        last_restored_incumbent_streak: None,
        recurrent_incumbent_exit: Arc::new(Mutex::new(None)),
        progress: FixedPointProgress::new(),
        unprogressing_exit: Arc::new(Mutex::new(None)),
    };

    let error = bridge
        .eval_step(&array![0.0])
        .expect_err("a typed value-probe failure must leave EFS backtracking");
    assert!(
        error.is_fatal(),
        "typed value-probe failure was downgraded to recoverable: {}",
        error.message()
    );
    let message = error.into_message();
    assert!(message.contains(SENTINEL));
}

/// #2735: a trial the objective refuses is an infeasible point, not a broken
/// evaluation. It arrives as a typed refusal (`is_trial_point_infeasible`), never
/// as a +∞ cost, so EFS backtracking must contract past it and accept the half
/// step, exactly as it contracts past a trial whose cost does not descend.
#[test]
fn hybrid_efs_backtracking_halves_past_a_refused_trial_2735() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 12,
        psi_dim: 1,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let mut obj = ClosureObjective {
        state: 0usize,
        cap: cap.clone(),
        cost_fn: |refused: &mut usize, theta: &Array1<f64>| {
            let psi = theta[11];
            if (psi - 0.0).abs() < 1e-12 {
                Ok(1.0)
            } else if (psi - 0.5).abs() < 1e-12 {
                Ok(0.5)
            } else {
                *refused += 1;
                Err(EstimationError::TrialPointRefused {
                    reason: "planted refusal at the full EFS step".to_string(),
                })
            }
        },
        eval_fn: |_: &mut usize, theta: &Array1<f64>| {
            Ok(OuterEval {
                cost: theta[11].abs(),
                gradient: Array1::zeros(theta.len()),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        eval_order_fn: None::<
            fn(&mut usize, &Array1<f64>, OuterEvalOrder) -> Result<OuterEval, EstimationError>,
        >,
        reset_fn: None::<fn(&mut usize)>,
        efs_fn: Some(|_: &mut usize, theta: &Array1<f64>| {
            let mut steps = vec![0.0; theta.len()];
            steps[11] = 1.0;
            Ok(EfsEval {
                cost: 1.0,
                steps,
                beta: None,
                psi_gradient: Some(array![1.0]),
                psi_indices: Some(vec![11]),
                inner_hessian_scale: None,
                consecutive_restored_incumbents: None,
            })
        }),
        fixed_point_certificate_fn: None,
        exact_polish_fn: None,
        rail_face_limit_fn: None,
        zero_smoothing_face_fn: None,
        criterion_invariance_fn: None,
        criterion_rank_fn: None,
        incumbent_mode_excess_fn: None,
        seed_fn: None::<fn(&mut usize, &Array1<f64>) -> Result<SeedOutcome, EstimationError>>,
        terminal_eval_order: None,
    };
    let config = OuterConfig::default();
    let mut bridge = OuterFixedPointBridge {
        obj: &mut obj,
        layout: cap.theta_layout(),
        barrier_config: None,
        config: &config,
        evaluated_inner_seed: Arc::new(Mutex::new(None)),
        last_restored_incumbent_streak: None,
        recurrent_incumbent_exit: Arc::new(Mutex::new(None)),
        progress: FixedPointProgress::new(),
        unprogressing_exit: Arc::new(Mutex::new(None)),
    };

    let sample = bridge
        .eval_step(&Array1::zeros(cap.n_params))
        .expect("a refused trial must contract the EFS step, not end the search");
    drop(bridge);

    assert_eq!(obj.state, 1, "the full step must have been refused exactly once");
    assert_eq!(sample.status, FixedPointStatus::Continue);
    assert_eq!(sample.step[11], 0.5);
}

/// A pure-ρ EFS bridge whose map always proposes `step` and whose cost is
/// `cost_at(ρ)`, for the #3539 step-control tests.
fn efs_step_control_bridge_sample(
    config: &OuterConfig,
    step: f64,
    current_cost: f64,
    cost_at: fn(f64) -> f64,
) -> (Result<FixedPointSample, ObjectiveEvalError>, usize) {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 1,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let mut obj = ClosureObjective {
        state: (0usize, cost_at),
        cap: cap.clone(),
        cost_fn: |state: &mut (usize, fn(f64) -> f64), theta: &Array1<f64>| {
            state.0 += 1;
            Ok((state.1)(theta[0]))
        },
        eval_fn: |state: &mut (usize, fn(f64) -> f64), theta: &Array1<f64>| {
            Ok(OuterEval {
                cost: (state.1)(theta[0]),
                gradient: Array1::zeros(theta.len()),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        eval_order_fn: None::<
            fn(
                &mut (usize, fn(f64) -> f64),
                &Array1<f64>,
                OuterEvalOrder,
            ) -> Result<OuterEval, EstimationError>,
        >,
        reset_fn: None::<fn(&mut (usize, fn(f64) -> f64))>,
        efs_fn: Some(move |_: &mut (usize, fn(f64) -> f64), _: &Array1<f64>| {
            Ok(EfsEval {
                cost: current_cost,
                steps: vec![step],
                beta: None,
                psi_gradient: None,
                psi_indices: None,
                inner_hessian_scale: None,
                consecutive_restored_incumbents: None,
            })
        }),
        fixed_point_certificate_fn: None,
        exact_polish_fn: None,
        rail_face_limit_fn: None,
        zero_smoothing_face_fn: None,
        criterion_invariance_fn: None,
        criterion_rank_fn: None,
        incumbent_mode_excess_fn: None,
        seed_fn: None::<
            fn(&mut (usize, fn(f64) -> f64), &Array1<f64>) -> Result<SeedOutcome, EstimationError>,
        >,
        terminal_eval_order: None,
    };
    let mut bridge = OuterFixedPointBridge {
        obj: &mut obj,
        layout: cap.theta_layout(),
        barrier_config: None,
        config,
        evaluated_inner_seed: Arc::new(Mutex::new(None)),
        last_restored_incumbent_streak: None,
        recurrent_incumbent_exit: Arc::new(Mutex::new(None)),
        progress: FixedPointProgress::new(),
        unprogressing_exit: Arc::new(Mutex::new(None)),
    };
    let sample = bridge.eval_step(&array![0.0]);
    drop(bridge);
    (sample, obj.state.0)
}

/// #3539: a small EFS step (‖Δθ‖∞ = 0.25, inside the old 0.5 log-λ exemption)
/// that increases the cost is shortened, not applied untested.
#[test]
fn efs_small_uphill_step_is_contracted_3539() {
    let (sample, probes) = efs_step_control_bridge_sample(
        &OuterConfig::default(),
        0.25,
        1.0,
        |rho| {
            if rho == 0.25 {
                1.5
            } else if rho == 0.125 {
                0.9
            } else {
                2.0
            }
        },
    );
    let sample = sample.expect("the half step descends and must be accepted");
    assert_eq!(probes, 2, "the full step must be probed, then halved once");
    assert_eq!(sample.status, FixedPointStatus::Continue);
    assert_eq!(sample.step[0], 0.125);
}

/// #3539: a trial whose cost exceeds the current value by less than the
/// criterion resolution `τ = 1/(2n)` is not resolvably uphill and is accepted.
/// The old relative `1e-12·|c|` floor rejected it (and every halving here).
#[test]
fn efs_trial_within_criterion_resolution_is_accepted_3539() {
    let config = OuterConfig {
        problem_size: crate::rho_optimizer::OuterProblemSize {
            n_obs: Some(5_000),
            p_coefficients: Some(1),
            information_count: None,
        },
        ..OuterConfig::default()
    };
    let tau = crate::rho_optimizer::run::outer_criterion_resolution(&config);
    assert_eq!(tau, 1.0e-4);
    let (sample, probes) = efs_step_control_bridge_sample(&config, 1.0, 1_000.0, |rho| {
        if rho == 1.0 { 1_000.0 + 5.0e-5 } else { 2_000.0 }
    });
    let sample = sample.expect("a trial within τ of the current cost must be accepted");
    assert_eq!(probes, 1);
    assert_eq!(sample.step[0], 1.0);
}

/// #3539: an EFS direction no resolvable contraction of which descends ends the
/// line search at the map's arithmetic resolution — `√ε·(1 + |x|)` per
/// coordinate — not after a fixed count of halvings, and routes to the joint
/// gradient solver.
#[test]
fn efs_uphill_direction_backtracks_to_step_resolution_then_falls_back_3539() {
    let (sample, probes) =
        efs_step_control_bridge_sample(&OuterConfig::default(), 1.0, 1.0, |rho| {
            if rho == 0.0 { 1.0 } else { 2.0 }
        });
    let error = sample.expect_err("an uphill EFS direction must not be accepted");
    assert!(
        first_order_fallback_request(&error).is_some(),
        "exhausted EFS backtracking must request the joint gradient solver: {}",
        error.message()
    );
    // Trials 2⁻ᵏ for k = 0, 1, … while 2⁻ᵏ > √ε = 2⁻²⁶ at x = 0: the 26 trials
    // k = 0..=25; the contraction 2⁻²⁶ is at the map's resolution.
    let sqrt_eps = f64::EPSILON.sqrt();
    let expected = (0..)
        .take_while(|&k: &i32| 0.5_f64.powi(k) > sqrt_eps)
        .count();
    assert_eq!(probes, expected);
    assert!(probes > 8, "the old fixed budget stopped after 9 trials");
}

#[test]
fn fixed_point_stops_on_second_consecutive_restored_incumbent_2241() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 1,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let mut obj = ClosureObjective {
        // Start at one so the first outer evaluation reports two inner restore
        // events. They happened inside one rho evaluation and must not, by
        // themselves, count as an outer recurrence.
        state: 1_usize,
        cap: cap.clone(),
        cost_fn: |_: &mut usize, rho: &Array1<f64>| Ok(10.0 - 1.0e-4 * rho[0]),
        eval_fn: |_: &mut usize, rho: &Array1<f64>| {
            Ok(OuterEval {
                cost: 10.0 - 1.0e-4 * rho[0],
                gradient: array![-1.0],
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        eval_order_fn: None::<
            fn(&mut usize, &Array1<f64>, OuterEvalOrder) -> Result<OuterEval, EstimationError>,
        >,
        reset_fn: None::<fn(&mut usize)>,
        efs_fn: Some(|restores: &mut usize, rho: &Array1<f64>| {
            *restores += 1;
            Ok(EfsEval {
                // The criterion is still improving and the fixed-point step is
                // deliberately far above tolerance: only the model-state
                // certificate may stop this walk.
                cost: 10.0 - 1.0e-4 * rho[0],
                steps: vec![0.25],
                beta: None,
                psi_gradient: None,
                psi_indices: None,
                inner_hessian_scale: None,
                consecutive_restored_incumbents: Some(*restores),
            })
        }),
        fixed_point_certificate_fn: None,
        exact_polish_fn: None,
        rail_face_limit_fn: None,
        zero_smoothing_face_fn: None,
        criterion_invariance_fn: None,
        criterion_rank_fn: None,
        incumbent_mode_excess_fn: None,
        seed_fn: None::<fn(&mut usize, &Array1<f64>) -> Result<SeedOutcome, EstimationError>>,
        terminal_eval_order: None,
    };
    let config = OuterConfig::default();
    let mut bridge = OuterFixedPointBridge {
        obj: &mut obj,
        layout: cap.theta_layout(),
        barrier_config: None,
        config: &config,
        evaluated_inner_seed: Arc::new(Mutex::new(None)),
        last_restored_incumbent_streak: None,
        recurrent_incumbent_exit: Arc::new(Mutex::new(None)),
        progress: FixedPointProgress::new(),
        unprogressing_exit: Arc::new(Mutex::new(None)),
    };

    let first = bridge
        .eval_step(&array![0.0])
        .expect("same-rho inner refinements are not an outer recurrence");
    assert_eq!(first.status, FixedPointStatus::Continue);

    let second = bridge
        .eval_step(&array![0.25])
        .expect("recurrent restored incumbent is a valid stop certificate");
    assert_eq!(second.status, FixedPointStatus::Stop);
    assert_eq!(
        second.value,
        10.0 - 1.0e-4 * 0.25,
        "retain the lower-cost restored point"
    );
}

#[test]
fn run_bfgs_mode_aware_eval_skips_hessian_work() {
    let seen_orders = Arc::new(Mutex::new(Vec::new()));
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(array![1.0])
        .with_max_iter(1);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(theta[0] * theta[0]),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run on BFGS".to_string(),
            ))
        },
        {
            let seen_orders = Arc::clone(&seen_orders);
            move |_: &mut (), theta: &Array1<f64>, order: OuterEvalOrder| {
                seen_orders.lock().unwrap().push(order);
                Ok(OuterEval {
                    cost: theta[0] * theta[0],
                    gradient: array![2.0 * theta[0]],
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                })
            }
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let result = problem
        .run(&mut obj, "mode-aware bfgs first order")
        .expect("BFGS should use the order-aware first-order bridge");
    assert_eq!(result.plan_used.solver, Solver::Bfgs);
    let seen_orders = seen_orders.lock().unwrap();
    assert!(
        !seen_orders.is_empty(),
        "mode-aware eval hook should have been used"
    );
    assert!(
        seen_orders
            .iter()
            .all(|order| *order != OuterEvalOrder::ValueGradientHessian),
        "BFGS must not request Hessian work, saw {seen_orders:?}"
    );
    assert!(
        seen_orders.contains(&OuterEvalOrder::ValueAndGradient),
        "BFGS should request value+gradient at accepted points, saw {seen_orders:?}"
    );
}

/// #2359: a generic objective may DECLARE exact curvature without allowing
/// order-four family work into the search. BFGS must consume only the
/// value/gradient lane, and the selected point must receive exactly one
/// fourth-order evaluation from the terminal mint certificate.
#[test]
fn optimize_three_certify_four_exactly_once_at_mint_2359() {
    let seen_orders = Arc::new(Mutex::new(Vec::new()));
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_prefer_gradient_only(true)
        .with_initial_rho(array![0.0])
        .with_max_iter(1);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(1.0 + theta[0] * theta[0]),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval must not bypass the derivative-order seam".to_string(),
            ))
        },
        {
            let seen_orders = Arc::clone(&seen_orders);
            move |_: &mut (), theta: &Array1<f64>, order: OuterEvalOrder| {
                seen_orders.lock().unwrap().push(order);
                Ok(OuterEval {
                    cost: 1.0 + theta[0] * theta[0],
                    gradient: array![2.0 * theta[0]],
                    hessian: match order {
                        OuterEvalOrder::ValueGradientHessian => {
                            HessianValue::Dense(array![[2.0]])
                        }
                        OuterEvalOrder::Value | OuterEvalOrder::ValueAndGradient => {
                            HessianValue::Unavailable
                        }
                    },
                    inner_beta_hint: None,
                })
            }
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );

    let result = problem
        .run(&mut obj, "optimize-3 certify-4")
        .expect("the positive-curvature mint audit must certify");
    assert_eq!(result.plan_used.solver, Solver::Bfgs);
    let seen_orders = seen_orders.lock().unwrap();
    let fourth_order_calls = seen_orders
        .iter()
        .filter(|&&order| order == OuterEvalOrder::ValueGradientHessian)
        .count();
    assert_eq!(
        fourth_order_calls, 1,
        "order four belongs exclusively to the one-shot mint audit: {seen_orders:?}"
    );
    assert_eq!(
        seen_orders.last(),
        Some(&OuterEvalOrder::ValueGradientHessian),
        "the mint audit must be the final derivative-bearing objective owner: {seen_orders:?}"
    );
}

/// Order four is spent once per TERMINAL CERTIFICATION (#2359) — and the
/// curvature it reports is priced against the criterion, not believed (#2612,
/// #2748).
///
/// # What this test used to assert, and why that expectation was wrong
///
/// It asserted that the run REFUSES with `hessian_psd=NO`. Its mock reports
/// `cost = 1 + theta^2`, whose second derivative is exactly `+2`, while
/// declaring a Hessian of `[[-1.0]]` at order four. That Hessian is not the
/// Hessian of that criterion, and #2612 made the certificate check: it steps
/// the criterion along the reported negative eigenvector, finds no descent, and
/// WITHDRAWS the curvature verdict. The test went red when that landed and
/// stayed red, because the fixture's premise — "negative terminal curvature" —
/// was never true of its own criterion.
///
/// #2748 turns that from an argument into a number. The adjudication's ladder
/// measures the criterion's own curvature along the disputed direction:
///
/// ```text
///     c_criterion = +2.000000e0     (exactly d²/dtheta² of `1 + theta^2`)
///     analytic    = -1.000000e0
///     ||dH||_2    =  3.000000e0     measured, not asserted
/// ```
///
/// So the assertions below are the ones the fixture can actually support: the
/// #2359 order-four economics, the #2641 provenance labelling (asserted on the
/// PRODUCER rather than on a substring of a refusal that no longer happens),
/// and the measurement that says why the curvature verdict was withdrawn.
#[test]
fn certify_four_spends_order_four_once_and_prices_the_curvature_against_the_criterion_2359() {
    let fourth_order_calls = Arc::new(AtomicUsize::new(0));
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_prefer_gradient_only(true)
        .with_initial_rho(array![0.0])
        .with_max_iter(1);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(1.0 + theta[0] * theta[0]),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval must not bypass the derivative-order seam".to_string(),
            ))
        },
        {
            let fourth_order_calls = Arc::clone(&fourth_order_calls);
            move |_: &mut (), theta: &Array1<f64>, order: OuterEvalOrder| {
                let hessian = if order == OuterEvalOrder::ValueGradientHessian {
                    fourth_order_calls.fetch_add(1, Ordering::Relaxed);
                    HessianValue::Dense(array![[-1.0]])
                } else {
                    HessianValue::Unavailable
                };
                Ok(OuterEval {
                    cost: 1.0 + theta[0] * theta[0],
                    gradient: array![2.0 * theta[0]],
                    hessian,
                    inner_beta_hint: None,
                })
            }
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );

    let result = problem
        .run(&mut obj, "certify-4 negative curvature")
        .expect(
            "the declared negative curvature is not the criterion's, so the verdict is \
             withdrawn rather than minted through (#2612)",
        );

    // #2641: the plan's provenance labels BFGS as SEARCH geometry, never as the
    // terminal certificate's curvature source. Asserted on the producer, which
    // is stronger than the substring of a refusal message the old form matched
    // — and is reachable whether or not the fit refuses.
    let provenance = format!("{}", result.plan_used);
    assert!(
        provenance.contains("solver=Bfgs") && provenance.contains("search_hessian_source"),
        "search provenance must label BfgsApprox as search geometry: {provenance}"
    );
    assert!(
        !provenance.contains("solver=Bfgs, hessian_source="),
        "the ambiguous legacy label falsely made an exact terminal Hessian verdict \
         look like a BFGS-approximation verdict (#2641): {provenance}"
    );

    // #2612: the declared `-1` is not the curvature of `1 + theta^2` (exactly
    // `+2`), so the value search along its eigenvector finds no descent and the
    // curvature verdict is withdrawn.
    let certificate = result
        .criterion_certificate
        .as_ref()
        .expect("a certified run carries its certificate");
    assert!(
        matches!(
            certificate.curvature,
            crate::model_types::CurvatureEvidence::CriterionContradicted
        ),
        "a Hessian that disagrees with its own criterion must have its curvature verdict \
         WITHDRAWN, not believed: {:?}",
        certificate.curvature
    );
    // Order four is spent once per TERMINAL CERTIFICATION, not once per
    // multistart candidate — that is the economics #2359 exists to protect, and
    // it is what the assertion below pins.
    //
    // This run takes one terminal certification: the declared curvature is not
    // the criterion's, so the adjudication withdraws the verdict and the run mints
    // there. The mint evaluates order four once. Screening escalates to order four
    // only when its first-order band would refuse (#2596), and the initial
    // `theta = 0` is the exact stationary point of `1 + theta^2`.
    //
    // A regression that re-introduced per-candidate order four would scale with
    // the seed budget; a regression that dropped the mint entirely would read 0.
    let fourth_order_calls = fourth_order_calls.load(Ordering::Relaxed);
    assert_eq!(
        fourth_order_calls, 1,
        "order four is paid once, at the one terminal certification this fit takes; got \
         {fourth_order_calls}"
    );
}

#[test]
fn first_order_bridge_keeps_true_gradient_on_repeated_flat_cost() {
    let eval_calls = Arc::new(AtomicUsize::new(0));
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable);
    let mut obj = problem.build_objective(
        (),
        |_: &mut (), _: &Array1<f64>| Ok(1000.0),
        {
            let eval_calls = Arc::clone(&eval_calls);
            move |_: &mut (), _: &Array1<f64>| {
                let call = eval_calls.fetch_add(1, Ordering::Relaxed);
                let cost = match call {
                    0 => 999.9995,
                    1 => 999.9990,
                    _ => 999.9987,
                };
                Ok(OuterEval {
                    cost,
                    gradient: array![4.0],
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                })
            }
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

    let first = FirstOrderObjective::eval_grad(&mut bridge, &array![0.0])
        .expect("first flat-cost eval should expose the true gradient");
    let second = FirstOrderObjective::eval_grad(&mut bridge, &array![0.0])
        .expect("second flat-cost eval should expose the true gradient");
    let third = FirstOrderObjective::eval_grad(&mut bridge, &array![0.0])
        .expect("third flat-cost eval should expose the true gradient");
    let fourth = FirstOrderObjective::eval_grad(&mut bridge, &array![0.0])
        .expect("fourth flat-cost eval should expose the true gradient");

    assert_eq!(first.gradient[0], 4.0);
    assert_eq!(second.gradient[0], 4.0);
    assert_eq!(third.gradient[0], 4.0);
    assert_eq!(fourth.gradient[0], 4.0);
    assert_eq!(eval_calls.load(Ordering::Relaxed), 4);
}

#[test]
fn outer_second_order_bridge_separates_first_and_second_order_requests() {
    let seen_orders = Arc::new(Mutex::new(Vec::new()));
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(theta[0] * theta[0]),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run".to_string(),
            ))
        },
        {
            let seen_orders = Arc::clone(&seen_orders);
            move |_: &mut (), theta: &Array1<f64>, order: OuterEvalOrder| {
                seen_orders.lock().unwrap().push(order);
                Ok(OuterEval {
                    cost: theta[0] * theta[0],
                    gradient: array![2.0 * theta[0]],
                    hessian: match order {
                        OuterEvalOrder::Value => HessianValue::Unavailable,
                        OuterEvalOrder::ValueAndGradient => HessianValue::Unavailable,
                        OuterEvalOrder::ValueGradientHessian => HessianValue::Dense(array![[2.0]]),
                    },
                    inner_beta_hint: None,
                })
            }
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: None,
        cost_stall_bounds: None,
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::default()),
        decrement_verdict_config: None,
    };
    let grad_sample = FirstOrderObjective::eval_grad(&mut bridge, &array![1.0]).expect("grad eval");
    assert_eq!(grad_sample.value, 1.0);
    assert_eq!(grad_sample.gradient, array![2.0]);
    let hess_sample =
        SecondOrderObjective::eval_hessian(&mut bridge, &array![1.0]).expect("hessian eval");
    assert_eq!(hess_sample.value, 1.0);
    assert_eq!(hess_sample.gradient, array![2.0]);
    assert_eq!(hess_sample.hessian, Some(array![[2.0]]));
    let seen_orders = seen_orders.lock().unwrap();
    assert!(
        *seen_orders
            == vec![
                OuterEvalOrder::ValueAndGradient,
                OuterEvalOrder::ValueGradientHessian
            ],
        "second-order bridge should split first-order and second-order requests, saw {seen_orders:?}"
    );
}

/// #2627: on the dense ARC route every bridge call is a probe at a candidate
/// ARC has not accepted, because `run_plan` precomputes the seed and hands it
/// over through `with_initial_sample`. A saturated Bernoulli row at that
/// candidate — the payload both SAS-link CLI fits abort with, `eta=-10240.0` —
/// is a statement about the candidate's own linear predictor, so the bridge
/// must give ARC a recoverable error (shorten the step), not a fatal one (end
/// the fit). Pinned at all three request orders, with the payload preserved.
#[test]
fn outer_second_order_bridge_rejects_a_candidate_whose_row_geometry_refuses_2627() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(theta[0] * theta[0]),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run".to_string(),
            ))
        },
        |_: &mut (), _: &Array1<f64>, _: OuterEvalOrder| {
            Err(EstimationError::PirlsRowGeometryUnrepresentable {
                row: 0,
                quantity: "saturated Bernoulli row inconsistent with response",
                eta: -10240.0,
                value: 0.0,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: None,
        cost_stall_bounds: None,
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::default()),
        decrement_verdict_config: None,
    };
    let Err(cost_error) = ::opt::ZerothOrderObjective::eval_cost(&mut bridge, &array![1.0]) else {
        panic!("a candidate whose row geometry refuses must not produce a cost");
    };
    assert!(
        cost_error.is_recoverable(),
        "ARC value probe at a refused candidate must shorten the step: {}",
        cost_error.message()
    );
    let Err(grad_error) = FirstOrderObjective::eval_grad(&mut bridge, &array![1.0]) else {
        panic!("a candidate whose row geometry refuses must not produce a gradient");
    };
    assert!(
        grad_error.is_recoverable(),
        "ARC gradient probe at a refused candidate must shorten the step: {}",
        grad_error.message()
    );
    let Err(hess_error) = SecondOrderObjective::eval_hessian(&mut bridge, &array![1.0]) else {
        panic!("a candidate whose row geometry refuses must not produce a Hessian sample");
    };
    assert!(
        hess_error.is_recoverable(),
        "ARC trial sample at a refused candidate must shorten the step: {}",
        hess_error.message()
    );
    assert!(
        matches!(
            hess_error.downcast_ref::<EstimationError>(),
            Some(EstimationError::PirlsRowGeometryUnrepresentable { eta, .. })
                if eta.to_bits() == (-10240.0_f64).to_bits()
        ),
        "the recoverable error must carry the producer's payload unchanged: {}",
        hess_error.message()
    );
}

/// Control for the pin above: the dense ARC bridge does not turn every inner
/// failure into a rejected step. A refusal no step can repair stays fatal at
/// the same three request orders.
#[test]
fn outer_second_order_bridge_keeps_structural_refusals_fatal_2627() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(theta[0] * theta[0]),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run".to_string(),
            ))
        },
        |_: &mut (), _: &Array1<f64>, _: OuterEvalOrder| {
            Err(EstimationError::InvalidInput(
                "structural refusal independent of theta".to_string(),
            ))
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: None,
        cost_stall_bounds: None,
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::default()),
        decrement_verdict_config: None,
    };
    let Err(cost_error) = ::opt::ZerothOrderObjective::eval_cost(&mut bridge, &array![1.0]) else {
        panic!("a structural refusal must not produce a cost");
    };
    assert!(cost_error.is_fatal(), "structural refusal must stay fatal: {}", cost_error.message());
    let Err(grad_error) = FirstOrderObjective::eval_grad(&mut bridge, &array![1.0]) else {
        panic!("a structural refusal must not produce a gradient");
    };
    assert!(grad_error.is_fatal(), "structural refusal must stay fatal: {}", grad_error.message());
    let Err(hess_error) = SecondOrderObjective::eval_hessian(&mut bridge, &array![1.0]) else {
        panic!("a structural refusal must not produce a Hessian sample");
    };
    assert!(hess_error.is_fatal(), "structural refusal must stay fatal: {}", hess_error.message());
}

/// Phase 1.1 — On `HessianSource::Analytic` the bridge MUST surface a
/// fatal error rather than producing `SecondOrderSample { hessian: None }`
/// when the runtime returns `HessianValue::Unavailable`, so the seed loop
/// retries, demotes, or fails loudly with the route's own diagnosis instead
/// of opt's generic missing-Hessian refusal.
#[test]
fn analytic_route_unavailable_hessian_is_fatal() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(theta[0] * theta[0]),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run".to_string(),
            ))
        },
        move |_: &mut (), theta: &Array1<f64>, _: OuterEvalOrder| {
            Ok(OuterEval {
                cost: theta[0] * theta[0],
                gradient: array![2.0 * theta[0]],
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: None,
        cost_stall_bounds: None,
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::default()),
        decrement_verdict_config: None,
    };
    let err = SecondOrderObjective::eval_hessian(&mut bridge, &array![1.0])
        .expect_err("Analytic route must reject Unavailable Hessian, not pass None to opt");
    assert!(
        err.is_fatal(),
        "Analytic-route Hessian violations must be Fatal (FD estimation is forbidden); \
         got Recoverable: {}",
        err.message()
    );
    assert!(
        err.message().contains("HessianSource::Analytic") && err.message().contains("Unavailable"),
        "fatal message should explain the analytic-route mismatch, saw: {}",
        err.message()
    );
}

/// #2357 — the finite cost-stall window must not certify a strict-saddle
/// incumbent. Cold periodic-te() trace: the window fills on three oscillating
/// evals near ρ₂≈10.7 while the recorded BEST is an earlier, lower-cost
/// pass-through point (ρ₂≈5.4) whose reduced Hessian is NOT PSD; the guard
/// certified that saddle `Converged`, the downstream analytic certificate then
/// refused with INDEFINITE CURVATURE AT INTERIOR OPTIMUM, and the fit died —
/// even though warm-resuming from the very same checkpoint converges in a few
/// more iterations. The guard already refuses a strict-saddle incumbent on the
/// INFEASIBLE-run path; this pins the same refusal on the finite path: the
/// window filling at a `hessian_psd = Some(false)` best yields `Continue`
/// (escape granted, streak reset) so cubic regularization keeps exploiting the
/// negative curvature, and once a PSD improving iterate replaces the saddle as
/// best, the next filled window certifies THAT point.
/// A configuration whose certificate band is exactly `band` at every criterion
/// value: the absolute tolerance. The guard judges a stall's claim by the certificate's band
/// (#2817), so a guard fixture that means "stationary below `band`" builds this.
fn claim_band_config(band: f64) -> OuterConfig {
    OuterConfig {
        tolerance: band,
        ..OuterConfig::default()
    }
}

/// The relative resolution these guard fixtures give each value: a computed
/// `V` is within `GUARD_REL_RESOLUTION·(1 + |V|)` of the exact one, so a step
/// buys resolved progress only when it lowers the incumbent by more than twice
/// that (#3018). It is the improvement floor the fixtures used to hand the guard.
const GUARD_REL_RESOLUTION: f64 = 1.0e-6;

/// A step whose model predicted no decrease: with no resolvable measured
/// decrease either, it is a stalled step (#3018). A refused trial proposed by
/// such a step stalls too, since it could not have shown resolved progress.
const NO_MODEL_DECREASE: f64 = 0.0;

/// A step whose model still promised a decrease far past every resolution these
/// fixtures use: the solver adapting its step. A refused trial proposed by it
/// reaches no verdict (#3018).
const ADAPTING_DECREASE: f64 = 1.0;

/// A trusted sample for a guard fixture at [`GUARD_REL_RESOLUTION`].
fn guard_sample(
    rho: &Array1<f64>,
    value: f64,
    grad_norm: f64,
    curvature_psd: Option<bool>,
) -> StallSample<'_> {
    StallSample {
        point: rho,
        value,
        resolution: GUARD_REL_RESOLUTION * (1.0 + value.abs()),
        grad_norm,
        trusted: true,
        curvature_psd,
    }
}


#[test]
fn finite_cost_stall_refuses_to_certify_strict_saddle_incumbent_2357() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());

    // Best-so-far: low cost, gradient inside the certification band, but a
    // certified strict saddle (the #2357 eval#5 analogue at ρ₂≈5.4).
    let saddle_rho = array![5.4];
    let verdict = guard.observe(guard_sample(&saddle_rho, 100.0, 5.0e-4, Some(false)), NO_MODEL_DECREASE);
    assert!(matches!(verdict, CostStallVerdict::Continue));

    // Three no-improvement evals (the ρ₂≈10.7 oscillation), each a stalled step
    // on a point the search had not visited. Pre-fix this certified the SADDLE as
    // Converged; the strict-saddle refusal must instead grant an escape at every
    // stall and keep descending.
    for (k, osc) in [10.7, 10.8, 10.9].into_iter().enumerate() {
        let osc_rho = array![osc];
        let verdict = guard.observe(guard_sample(&osc_rho, 100.5, 5.0e-4, Some(true)), NO_MODEL_DECREASE);
        assert!(
            matches!(verdict, CostStallVerdict::Continue),
            "stall #{k} at a strict-saddle incumbent must refuse to stop there, \
             not certify the saddle"
        );
    }
    // The saddle may be published as a best-so-far SNAPSHOT for budget-recovery
    // (#1371), but it must never be stamped `converged = true`: a strict-saddle
    // incumbent is exactly what #2357 forbids certifying.
    if let Some(snapshot) = exit.lock().unwrap().as_ref() {
        assert!(
            !snapshot.claim.converged(),
            "a strict-saddle incumbent may be a recovery snapshot but must never \
             be published as a converged optimum"
        );
    }

    // The continued descent finds a better, PSD iterate (the warm-resume
    // outcome): it becomes best, and its projected gradient 4e-4 is inside the
    // certification band 1e-3 at its value, so the step is stalled whatever its
    // decrease (#3018: drift inside the band is not feasible descent) and the PSD
    // incumbent certifies at once, where a window used to wait for two more.
    let settled_rho = array![6.1];
    let last = guard.observe(guard_sample(&settled_rho, 99.0, 4.0e-4, Some(true)), 1.0);
    assert!(
        matches!(last, CostStallVerdict::Converged),
        "a PSD best inside the certification band must certify at its own stall"
    );
    let published = exit
        .lock()
        .unwrap()
        .take()
        .expect("converged stall must publish the best checkpoint");
    assert!(published.claim.converged());
    assert_eq!(
        published.rho, settled_rho,
        "the certified checkpoint must be the PSD best, not the saddle or the oscillation point"
    );
}

/// F4 (pyGAM audit, SAS link): ARC rejecting trials from a strict-saddle
/// incumbent is not a replay while the trials move.
///
/// Each rejection leaves the incumbent bit-identical and raises ARC's
/// regularization weight, so the next trial is a shorter step to a new point.
/// The SAS-link probe (seed 1) did exactly this from `V = 935.29` with
/// `λ_min(H) = −1.5e-3`: six rejected trials whose steps shrank from 3.77 to
/// 0.58. The replay cut keyed on the incumbent alone and stopped the run after
/// the second window, so the certificate judged a saddle at `|g| = 0.297` and
/// the fit failed with `RemlDidNotConverge`. A window proves a replay only when
/// it revisits the previous window's trials from the same incumbent.
#[test]
fn rejected_trials_that_move_do_not_prove_a_replay_at_a_strict_saddle() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let incumbent = array![-2.6, 4.8];
    guard.observe_second_order_seed(
        &incumbent,
        935.29,
        GUARD_REL_RESOLUTION * (1.0 + 935.29),
        0.297,
        Some(false),
    );

    // Shrinking trials toward the incumbent, each one above it, and each a
    // stalled step on a point the search had not visited.
    let mut step = 3.77;
    for trial in 0..12 {
        let point = array![-2.6 - step, 4.8];
        let verdict = guard.observe(guard_sample(&point, 937.3, 8.0, Some(false)), NO_MODEL_DECREASE);
        assert!(
            matches!(verdict, CostStallVerdict::Continue),
            "trial {trial}: a stall on a trial that moved is not a replay, so the strict-saddle \
             escape must be granted again"
        );
        assert!(
            guard.unprogressing_stop().is_none(),
            "trial {trial}: an unreplayed stall at a strict saddle is licensed"
        );
        step *= 0.7;
    }
    assert_eq!(guard.stuck_escapes(), 12, "each stall on a moving trial earns its escape");

    // A stall that revisits the previous stall's trial from the same incumbent is
    // a proven replay and is cut.
    let revisited = array![-2.6 - 0.1, 4.8];
    assert!(
        matches!(
            guard.observe(guard_sample(&revisited, 937.3, 8.0, Some(false)), NO_MODEL_DECREASE),
            CostStallVerdict::Continue
        ),
        "the first stall on a fresh trial is not yet a replay"
    );
    let last = guard.observe(guard_sample(&revisited, 937.3, 8.0, Some(false)), NO_MODEL_DECREASE);
    assert!(
        matches!(last, CostStallVerdict::FlatValleyStall { .. }),
        "a stall on the same trial from the same incumbent replays the last one and must halt"
    );
    assert!(
        guard.unprogressing_stop().is_some(),
        "no licence reopens a proven replay"
    );
    let published = exit.lock().unwrap().take().expect("halt publishes the incumbent");
    assert!(!published.claim.converged(), "a strict saddle is never converged");
    assert_eq!(published.rho, incumbent);
}

/// #1237 — On a near-separable multinomial fit the outer REML criterion
/// decreases monotonically as λ→0, so several log-λ directions slam to the
/// lower box bound and the ARC outer loop cycles to `max_iter` without ever
/// certifying a stationary point (the #1082 multinomial timeout). The
/// `OuterSecondOrderBridge` now carries the same cost-stall guard the BFGS
/// bridge does: once an accepted step buys no resolvable decrease and its model
/// predicted none (#3018), the bridge returns the `Fatal` cost-stall
/// sentinel so the runner halts ARC at the published best iterate. The guard
/// fires from `eval_hessian` — `opt::Arc`'s per-iterate oracle evaluates the
/// (value, grad, Hessian) triple there and NEVER calls `eval_grad` on the ARC
/// route, so the guard must live where ARC actually steps. The converged
/// verdict rides on the BOUND-PROJECTED gradient: a direction pinned at the
/// bound with a persistent out-of-bounds ∂V/∂ρ is KKT-stationary even though
/// its raw gradient never vanishes. This drives the ARC bridge directly (no
/// 380s end-to-end fit) and asserts the stall is reached and certified.
#[test]
fn arc_bridge_finite_cost_stall_defers_at_bound_separation() {
    // A flat objective at the lower bound `rho = -10` whose raw gradient is a
    // constant `g = +1`: its descent step `-g = -1` points further DOWN, out of
    // the feasible box, so under the corrected KKT projection (#1074, a14b71220)
    // it is the infeasible bound-multiplier pull and projects to 0. The projected
    // KKT residual there is 0, so a stall is a CONVERGED optimum — exactly the
    // separation signature (the REML score has bottomed out but the unprojected
    // gradient keeps pushing λ→0 forever). NOTE: a NEGATIVE gradient at a lower
    // bound is FEASIBLE interior descent (step `-g = +1` points back into the
    // box) and is retained by the projection — it would (correctly) report
    // NON-converged, which is why the fixture uses `+1`.
    let lo = array![-10.0];
    let hi = array![10.0];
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
        move |_: &mut (), _: &Array1<f64>, order: OuterEvalOrder| {
            Ok(OuterEval {
                // Constant cost: the score has flat-lined (separation valley).
                cost: 1.0,
                // Gradient's descent step points out of the lower bound; raw norm
                // = 1 forever, but the bound-projected residual at rho=-10 is 0.
                gradient: array![1.0],
                hessian: match order {
                    OuterEvalOrder::ValueGradientHessian => HessianValue::Dense(array![[1.0]]),
                    _ => HessianValue::Unavailable,
                },
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    // Threshold the projected residual (0 here) must clear; any positive value
    // certifies the at-bound stall as converged.
    let guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let ledger: Arc<AcceptedStepLedger> = Arc::default();
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: Some(guard),
        cost_stall_bounds: Some((lo.clone(), hi.clone())),
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::clone(&ledger)),
        decrement_verdict_config: None,
    };
    // Hammer eval_hessian at the lower bound — the ARC per-iterate oracle path.
    // Every finite sample, including the one the stall is judged at, must retain
    // its Hessian so ARC owns the convergence verdict. The schedule spans one
    // stall (the incumbent, then the stalled step), so the #2817 progress licence
    // is spent only once here.
    for iter in 0..2 {
        let sample = eval_accepted_hessian_3017(&mut bridge, &ledger, &lo, iter)
            .expect("finite ARC stall sample must reach the second-order solver");
        assert_eq!(sample.hessian, Some(array![[1.0]]));
    }
    let published = exit.lock().unwrap().take().expect("best iterate published");
    assert!(
        !published.claim.converged(),
        "the bridge may retain a recovery checkpoint but cannot certify finite \
         second-order convergence before ARC checks reduced curvature"
    );
    assert_eq!(published.rho, lo, "best iterate is the bound-pinned ρ");
    assert_eq!(published.value, 1.0);
}

/// Two smoothing parameters held at their lower bound while a third still descends: every
/// accepted step lowers the criterion, so the checkpoint a later stop falls back to is the
/// last one, not the point the search started from.
#[test]
fn the_checkpoint_follows_accepted_steps_beside_bound_pinned_coordinates() {
    let cost = |rho: &Array1<f64>| 0.5 * rho[2] * rho[2];
    let problem = OuterProblem::new(3)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either);
    let mut obj = problem.build_objective(
        (),
        move |_: &mut (), rho: &Array1<f64>| Ok(cost(rho)),
        move |_: &mut (), rho: &Array1<f64>| {
            Ok(OuterEval {
                cost: cost(rho),
                gradient: array![1.0, 1.0, rho[2]],
                hessian: HessianValue::Dense(Array2::eye(3)),
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let ledger: Arc<AcceptedStepLedger> = Arc::default();
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(3, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: Some(CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone())),
        cost_stall_bounds: Some((Array1::from_elem(3, -10.0), Array1::from_elem(3, 10.0))),
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::clone(&ledger)),
        decrement_verdict_config: None,
    };
    for (iter, last) in [4.0, 2.0, 1.0].into_iter().enumerate() {
        let point = array![-10.0, -10.0, last];
        eval_accepted_hessian_3017(&mut bridge, &ledger, &point, iter)
            .expect("an accepted step reaches the solver");
        let published = exit.lock().unwrap().clone().expect("a published checkpoint");
        assert_eq!((published.rho, published.value), (point.clone(), cost(&point)));
    }
}

/// #979: a finite cost/gradient stall at an interior strict saddle must never
/// intercept the analytic Hessian. ARC needs the negative eigenvalue to take its
/// cubic hard-case step; a first-order bridge sentinel would strand the search at
/// the same indefinite point later rejected by final certification.
#[test]
fn arc_bridge_finite_stall_delivers_interior_negative_curvature() {
    let point = array![0.0];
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
        |_: &mut (), _: &Array1<f64>, order: OuterEvalOrder| {
            Ok(OuterEval {
                cost: 1.0,
                gradient: array![0.0],
                hessian: match order {
                    OuterEvalOrder::ValueGradientHessian => HessianValue::Dense(array![[-1.0]]),
                    _ => HessianValue::Unavailable,
                },
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let ledger: Arc<AcceptedStepLedger> = Arc::default();
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: Some(guard),
        cost_stall_bounds: Some((array![-10.0], array![10.0])),
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::clone(&ledger)),
        decrement_verdict_config: None,
    };

    // The incumbent, then the stalled step at it.
    for iter in 0..2 {
        let sample = eval_accepted_hessian_3017(&mut bridge, &ledger, &point, iter)
            .expect("strict-saddle Hessian must reach ARC through the stall");
        assert_eq!(sample.hessian, Some(array![[-1.0]]));
    }
    let published = exit.lock().unwrap().take().expect("best checkpoint published");
    assert!(!published.claim.converged());
}

/// Near-separable multinomial timeout (#1082/#1237), FEASIBLE bound-pinned arm.
/// Here every trial is feasible and the raw cost keeps DECREASING (λ→0 lowers
/// the REML criterion monotonically), but the bound-PROJECTED gradient is
/// already zero — the iterate is KKT-stationary at the box bound and the
/// remaining descent is pure bound-pinned drift. A naive cost-improvement test
/// resets the no-improvement streak on every step (the cost really is dropping)
/// and the loop never certifies; `opt::Arc`'s own gradient-tolerance check never
/// trips either, because it tests the RAW gradient, which points out of the box
/// forever. The guard now calls a KKT-stationary-at-bound step stalled whatever
/// its decrease (drift pinned at a bound is not feasible descent, #3018), so ARC
/// halts at the best feasible iterate. This drives the ARC bridge directly and asserts the halt.
#[test]
fn arc_bridge_finite_stall_defers_kkt_stationary_bound_descent() {
    let lo = array![-10.0];
    let hi = array![10.0];
    // Strictly-decreasing cost so the cost-improvement test alone would NEVER
    // fire; the gradient's descent step points out of the lower bound (`g = +1`,
    // step `-g = -1` exits the box), so under the corrected KKT projection
    // (#1074, a14b71220) it projects to 0 (raw |g|=1, projected KKT residual at
    // rho=-10 is 0) and the halt rides on stationarity.
    let step = std::cell::Cell::new(0u32);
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
        move |_: &mut (), _: &Array1<f64>, order: OuterEvalOrder| {
            let k = step.get();
            step.set(k + 1);
            Ok(OuterEval {
                // Monotonically decreasing by far more than the rel-tol floor:
                // a pure cost-stall test would never call these steps stalled.
                cost: 1.0 - (k as f64),
                // Gradient whose descent step exits the lower bound: raw norm = 1
                // forever, bound-projected residual = 0 (KKT-stationary).
                gradient: array![1.0],
                hessian: match order {
                    OuterEvalOrder::ValueGradientHessian => HessianValue::Dense(array![[1.0]]),
                    _ => HessianValue::Unavailable,
                },
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let ledger: Arc<AcceptedStepLedger> = Arc::default();
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: Some(guard),
        cost_stall_bounds: Some((lo.clone(), hi.clone())),
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::clone(&ledger)),
        decrement_verdict_config: None,
    };
    // Every step is inside the band, so every accepted step is a stall however
    // much raw cost it buys; each is deferred to ARC, and each is licensed by the
    // unit of resolved descent it bought since the last.
    for iter in 0..8 {
        let sample = eval_accepted_hessian_3017(&mut bridge, &ledger, &lo, iter)
            .expect("finite bound sample must reach ARC with curvature");
        assert_eq!(sample.hessian, Some(array![[1.0]]));
    }
    let published = exit.lock().unwrap().take().expect("best iterate published");
    assert!(
        !published.claim.converged(),
        "ARC, not the finite bridge stall, must certify a PSD bound optimum"
    );
    assert_eq!(published.rho, lo, "best iterate is the bound-pinned ρ");
}

/// Near-separable multinomial timeout (#1082/#1237), infeasible-trial arm. ARC
/// finds one feasible iterate, then keeps probing the unbounded λ→0 separating
/// region where the inner softmax solve does not converge and every trial comes
/// back INFEASIBLE (cost = +∞). Those infeasible trials are rejected by the
/// finite-eval validator BEFORE the finite cost-stall guard sees them, so the
/// no-improvement window can never fill — and the outer loop used to grind to
/// `max_iter` (the timeout). The bridge now holds each infeasible trial until
/// `opt` reports the decrease its step's cubic model predicted, and the guard
/// judges it by that alone (#3018): a refusal whose model still promised a
/// resolvable decrease is ARC raising σ and reaches no verdict however many come,
/// and one whose model promised no more than the feasible best's resolution halts
/// ARC at that best feasible iterate. This drives the ARC bridge directly.
#[test]
fn arc_bridge_cost_stall_halts_on_infeasible_separation_run() {
    let lo = array![-10.0];
    let hi = array![10.0];
    // The single feasible point: a small projected gradient so the eventual
    // halt certifies CONVERGED (a clean stationary optimum on the feasible side).
    let feasible_rho = array![0.0];
    let eval_idx = std::cell::Cell::new(0usize);
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either);
    let feasible_for_obj = feasible_rho.clone();
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), _: &Array1<f64>| Ok(1.0),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run".to_string(),
            ))
        },
        move |_: &mut (), x: &Array1<f64>, order: OuterEvalOrder| {
            let n = eval_idx.get();
            eval_idx.set(n + 1);
            // First call: the lone feasible iterate (finite cost, tiny gradient).
            // Every later call: an infeasible λ→0 probe (cost = +∞).
            if n == 0 && x == &feasible_for_obj {
                Ok(OuterEval {
                    cost: 1.0,
                    gradient: array![1.0e-9],
                    hessian: match order {
                        OuterEvalOrder::ValueGradientHessian => HessianValue::Dense(array![[1.0]]),
                        _ => HessianValue::Unavailable,
                    },
                    inner_beta_hint: None,
                })
            } else {
                Ok(OuterEval::infeasible(1))
            }
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let ledger: Arc<AcceptedStepLedger> = Arc::default();
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: Some(guard),
        cost_stall_bounds: Some((lo.clone(), hi.clone())),
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::clone(&ledger)),
        decrement_verdict_config: None,
    };
    // First: the feasible iterate.
    // ARC accepts it; the next evaluation folds it as the incumbent (#3017).
    SecondOrderObjective::eval_hessian(&mut bridge, &feasible_rho)
        .expect("feasible iterate must evaluate cleanly");
    report_accepted_trial_3017(&ledger, 0);
    let separating = array![-10.0];
    // Refused trials whose cubic model still promised a resolvable decrease: more
    // of them than any count the guard used to stop on, and none reaches a verdict.
    for trial in 0..8 {
        match SecondOrderObjective::eval_hessian(&mut bridge, &separating) {
            Ok(_) => panic!("an infeasible (cost=∞) trial must not return a finite sample"),
            // An adapting refusal surfaces as the normal recoverable non-finite-cost
            // error (the optimizer shrinks + retries).
            Err(err) => assert!(
                err.is_recoverable(),
                "refusal {trial} promised a resolvable decrease and must not stop ARC: {}",
                err.message()
            ),
        }
        report_refused_trial_3018(&ledger, ADAPTING_DECREASE);
    }
    // One refusal whose model promised nothing: the next evaluation settles it and
    // halts at the feasible best before evaluating anything.
    let err = SecondOrderObjective::eval_hessian(&mut bridge, &separating)
        .expect_err("an infeasible (cost=∞) trial must not return a finite sample");
    assert!(err.is_recoverable(), "the adapting run's last refusal: {}", err.message());
    report_refused_trial_3018(&ledger, NO_MODEL_DECREASE);
    let halt = SecondOrderObjective::eval_hessian(&mut bridge, &separating)
        .expect_err("a refusal whose model promised no resolvable decrease must halt ARC");
    assert_eq!(
        halt.into_message(),
        ARC_INFEASIBLE_STALL_SENTINEL,
        "infeasible-run halt must use the non-converged ARC checkpoint sentinel"
    );
    let published = exit.lock().unwrap().take().expect("best iterate published");
    assert!(
        !published.claim.converged(),
        "an infeasible current probe has no synchronized Hessian, so its stored \
         best can only be a non-converged checkpoint"
    );
    assert_eq!(
        published.rho, feasible_rho,
        "the published best must be the lone FEASIBLE iterate, not a separating λ→0 probe"
    );
    assert_eq!(published.value, 1.0, "published cost is the feasible cost");
}

/// #2735: the same infeasible run, with each trial REFUSED as a typed error rather
/// than priced at +∞. A refusal is an infeasible trial exactly like a non-finite
/// cost, so it must reach the ARC bridge's refused-trial test and halt at the
/// feasible best once a refusal's model promised no resolvable decrease (#3018).
/// Before the typed channel the bridge returned a recoverable error ahead of the
/// refusal bookkeeping, so no refusal was ever judged.
#[test]
fn arc_bridge_cost_stall_halts_on_a_run_of_typed_refusals_2735() {
    let lo = array![-10.0];
    let hi = array![10.0];
    let feasible_rho = array![0.0];
    let eval_idx = std::cell::Cell::new(0usize);
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either);
    let feasible_for_obj = feasible_rho.clone();
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), _: &Array1<f64>| Ok(1.0),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run".to_string(),
            ))
        },
        move |_: &mut (), x: &Array1<f64>, order: OuterEvalOrder| {
            let n = eval_idx.get();
            eval_idx.set(n + 1);
            if n == 0 && x == &feasible_for_obj {
                Ok(OuterEval {
                    cost: 1.0,
                    gradient: array![1.0e-9],
                    hessian: match order {
                        OuterEvalOrder::ValueGradientHessian => HessianValue::Dense(array![[1.0]]),
                        _ => HessianValue::Unavailable,
                    },
                    inner_beta_hint: None,
                })
            } else {
                Err(EstimationError::TrialPointRefused {
                    reason: "planted refusal at a separating trial".to_string(),
                })
            }
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let ledger: Arc<AcceptedStepLedger> = Arc::default();
    let mut bridge = OuterSecondOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: Some(guard),
        cost_stall_bounds: Some((lo.clone(), hi.clone())),
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::clone(&ledger)),
        decrement_verdict_config: None,
    };
    // ARC accepts it; the next evaluation folds it as the incumbent (#3017).
    SecondOrderObjective::eval_hessian(&mut bridge, &feasible_rho)
        .expect("feasible iterate must evaluate cleanly");
    report_accepted_trial_3017(&ledger, 0);
    let separating = array![-10.0];
    // Each refusal surfaces as a recoverable error that still names its reason.
    // The last is proposed by a step whose model promised nothing.
    for predicted_decrease in [ADAPTING_DECREASE, ADAPTING_DECREASE, NO_MODEL_DECREASE] {
        let err = SecondOrderObjective::eval_hessian(&mut bridge, &separating)
            .expect_err("a refused trial must not return a finite sample");
        assert!(
            err.is_recoverable() && err.message().contains("planted refusal at a separating trial"),
            "the refusal's reason must reach the optimizer: {}",
            err.message()
        );
        report_refused_trial_3018(&ledger, predicted_decrease);
    }
    assert_eq!(
        SecondOrderObjective::eval_hessian(&mut bridge, &separating)
            .expect_err("the stalled refusal must halt ARC")
            .into_message(),
        ARC_INFEASIBLE_STALL_SENTINEL,
        "a stalled refusal must halt through the infeasible checkpoint"
    );
    let published = exit.lock().unwrap().take().expect("best iterate published");
    assert_eq!(published.rho, feasible_rho);
    assert_eq!(published.value, 1.0);
}

/// #2735: a value probe the objective REFUSES must carry the refusal's reason into
/// the error the outer optimizer receives, including on a cached re-hit of the
/// same trial. The second arm is the control: the same trial priced at +∞ reaches
/// the optimizer as "non-finite cost" and names nothing, which is exactly what made
/// three walls unnameable. The assertion that separates the arms is the one the
/// typed channel exists to satisfy.
#[test]
fn bfgs_bridge_value_probe_carries_the_refusal_reason_where_plus_inf_names_nothing_2735() {
    const PLANTED: &str = "planted refusal at this value trial";
    let probe_error = |refuse: bool, trial: &Array1<f64>| -> ObjectiveEvalError {
        let problem = OuterProblem::new(1).with_gradient(Derivative::Analytic);
        let mut obj = problem.build_objective_with_eval_order(
            (),
            |_: &mut (), _: &Array1<f64>| Ok(1.0),
            |_: &mut (), _: &Array1<f64>| {
                Err(EstimationError::InvalidInput(
                    "legacy eager eval should not run".to_string(),
                ))
            },
            move |_: &mut (), _: &Array1<f64>, _: OuterEvalOrder| {
                if refuse {
                    Err(EstimationError::TrialPointRefused {
                        reason: PLANTED.to_string(),
                    })
                } else {
                    Ok(OuterEval::value_only(f64::INFINITY, 1, None))
                }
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
        let first = ZerothOrderObjective::eval_cost(&mut bridge, trial)
            .expect_err("an infeasible value trial must not return a cost");
        let cached = ZerothOrderObjective::eval_cost(&mut bridge, trial)
            .expect_err("a cached infeasible value trial must not return a cost");
        assert!(first.is_recoverable() && cached.is_recoverable());
        assert_eq!(
            first.message(),
            cached.message(),
            "a cached re-hit must answer with the same error it cached"
        );
        first
    };
    let trial = array![0.5];

    let refused = probe_error(true, &trial);
    assert!(
        refused.message().contains(PLANTED),
        "a typed refusal must reach the optimizer with its reason, got {}",
        refused.message()
    );

    let priced_at_infinity = probe_error(false, &trial);
    assert!(
        !priced_at_infinity.message().contains(PLANTED)
            && priced_at_infinity.message().contains("non-finite cost"),
        "the +∞ control must name no reason, got {}",
        priced_at_infinity.message()
    );
}

/// Regression for the `with_initial_sample` ARC route: opt serves the seed
/// sample from its internal cache, so the bridge never sees an `eval_hessian`
/// call at that feasible point. The cost-stall guard must still know about the
/// seed before infeasible λ→0 trial probes arrive; otherwise
/// `observe_infeasible` has no best finite iterate to publish and ARC can grind
/// to `max_iter`.
#[test]
fn arc_cost_stall_guard_uses_cached_initial_sample_as_feasible_best() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let seed = array![0.0, 0.0];
    guard.observe_seed(&seed, 10.0, GUARD_REL_RESOLUTION * (1.0 + f64::abs(10.0)), 5.0e-4);

    let separating_probe = array![-10.0, -10.0];
    assert!(
        matches!(
            guard.observe_infeasible(&separating_probe, ADAPTING_DECREASE),
            CostStallVerdict::Continue
        ),
        "a refusal whose model promised a resolvable decrease reaches no verdict"
    );
    assert!(
        matches!(
            guard.observe_infeasible(&separating_probe, ADAPTING_DECREASE),
            CostStallVerdict::Continue
        ),
        "nor does a second one"
    );
    assert!(
        matches!(
            guard.observe_infeasible(&separating_probe, NO_MODEL_DECREASE),
            CostStallVerdict::Converged
        ),
        "a refusal whose model promised nothing halts back to the cached seed"
    );

    let published = exit.lock().unwrap().take().expect("seed best published");
    assert_eq!(published.rho, seed);
    assert_eq!(published.value, 10.0);
    assert_eq!(published.grad_norm, 5.0e-4);
    assert!(published.claim.converged());
}

/// A run of infeasible cubic trials cannot justify halting at an incumbent
/// whose synchronized reduced Hessian proves negative curvature. That pattern
/// is a domain-wall encounter during saddle escape, not a separating optimum;
/// ARC must retain control so increasing sigma can shrink the escape step.
#[test]
fn arc_infeasible_stall_refuses_cached_strict_saddle_2316() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit);
    let seed = array![0.0, 0.0];
    guard.observe_second_order_seed(&seed, 10.0, GUARD_REL_RESOLUTION * 11.0, 5.0e-2, Some(false));

    let infeasible = array![-8.0, -8.0];
    for probe in 0..9 {
        assert!(
            matches!(
                guard.observe_infeasible(&infeasible, NO_MODEL_DECREASE),
                CostStallVerdict::Continue
            ),
            "strict-saddle infeasible probe {probe} must return control to ARC"
        );
    }
}

#[test]
fn reduced_hessian_psd_keeps_weak_bound_direction_in_critical_cone_2316() {
    let lower = array![0.0, -2.0];
    let upper = array![2.0, 2.0];
    let point = array![0.0, 0.0];
    let hessian = array![[-1.0, 0.0], [0.0, 2.0]];

    assert_eq!(
        reduced_hessian_psd_at_point(&point, &array![0.0, 0.0], &hessian, Some((&lower, &upper)), 0.0),
        Some(false),
        "a zero-multiplier lower-bound axis remains in the critical cone"
    );
    assert_eq!(
        reduced_hessian_psd_at_point(&point, &array![1.0, 0.0], &hessian, Some((&lower, &upper)), 0.0),
        Some(true),
        "strict complementarity removes the bound-normal direction"
    );
}

/// A BFGS line search probing into an infeasible region halts back at the cached
/// seed once a probe's linear model promises no more than the seed's resolution
/// (#3018). The seed's gradient descends toward `+ρ`, so a probe at `ρ` promises
/// `5e-4·ρ`: the long probes promise far more than the resolution `1.1e-5` and
/// reach no verdict, and the probe the search shrinks to `ρ = 1e-3` promises
/// `5e-7` and stalls.
#[test]
fn bfgs_bridge_halts_infeasible_probe_run_back_to_cached_seed() {
    let seed = array![0.0];
    let seed_gradient = array![-5.0e-4];
    let problem = OuterProblem::new(1).with_gradient(Derivative::Analytic);
    let mut obj = problem.build_objective_with_eval_order(
        (),
        |_: &mut (), _: &Array1<f64>| Ok(1.0),
        |_: &mut (), _: &Array1<f64>| {
            Err(EstimationError::InvalidInput(
                "legacy eager eval should not run".to_string(),
            ))
        },
        |_: &mut (), _: &Array1<f64>, _: OuterEvalOrder| Ok(OuterEval::infeasible(1)),
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    guard.observe_seed(&seed, 10.0, GUARD_REL_RESOLUTION * (1.0 + f64::abs(10.0)), 5.0e-4);
    let lo = array![-10.0];
    let hi = array![10.0];
    let mut bridge = OuterFirstOrderBridge {
        obj: &mut obj,
        layout: OuterThetaLayout::new(1, 0),
        inner_progress: None,
        first_order_evals: 0,
        last_value_grad_rho: None,
        value_probe_cache: Vec::new(),
        cost_stall: Some(guard),
        cost_stall_bounds: Some((lo, hi)),
        accepted_steps: Arc::default(),
        pending_first_order: Vec::new(),
        incumbent: Some(OuterIncumbent {
            rho: seed.clone(),
            cost: 10.0,
            gradient: seed_gradient,
        }),
        stratum_rank: None,
        stratum_probe: None,
    };

    // A real BFGS line search probes a *sequence of distinct* trial ρ along its
    // search direction, not one point repeated. The bridge caches each probed ρ
    // bit-exactly (`value_probe_cache`/`same_outer_point`) and short-circuits an
    // exact repeat WITHOUT re-entering the cost-stall guard, so walk distinct
    // points, exactly as the line search does.
    for i in 0..8 {
        let trial = array![1.0 + i as f64];
        let err = ZerothOrderObjective::eval_cost(&mut bridge, &trial)
            .expect_err("an infeasible probe must not return a finite cost");
        assert!(
            err.is_recoverable(),
            "probe at ρ = {} promised a resolvable decrease and must not stop BFGS: {}",
            trial[0],
            err.message()
        );
    }
    let halt = ZerothOrderObjective::eval_cost(&mut bridge, &array![1.0e-3])
        .expect_err("an infeasible probe must not return a finite cost");
    assert_eq!(
        halt.into_message(),
        COST_STALL_CONVERGED_SENTINEL,
        "BFGS infeasible-probe halt must use the shared cost-stall sentinel"
    );
    let published = exit.lock().unwrap().take().expect("seed best published");
    assert_eq!(published.rho, seed);
    assert_eq!(published.value, 10.0);
    assert_eq!(published.grad_norm, 5.0e-4);
    assert!(published.claim.converged());
}

#[test]
fn constrained_stationary_probe_replaces_stale_nonstationary_best() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let stale_seed = array![0.0, 0.0];
    guard.observe_seed(&stale_seed, 1.0, GUARD_REL_RESOLUTION * (1.0 + f64::abs(1.0)), 2.0);

    // Genuine near-separable case: the REML criterion decreases monotonically
    // toward the λ→0 lower bound, so the bound probe carries a cost AT OR BELOW
    // the seed. It is the certificate-bearing optimum and must be published with
    // a converged verdict — superseding the (non-stationary, higher raw-cost)
    // seed.
    let boundary_probe = array![-10.0, -10.0];
    let verdict = guard.observe(guard_sample(&boundary_probe, 0.5, 0.0, None), NO_MODEL_DECREASE);
    assert!(
        matches!(verdict, CostStallVerdict::Converged),
        "a finite constrained-stationary separation probe should halt immediately"
    );

    let published = exit
        .lock()
        .unwrap()
        .take()
        .expect("stationary probe published");
    assert_eq!(
        published.rho, boundary_probe,
        "publish the KKT-certified boundary probe, not the older raw-cost best"
    );
    assert_eq!(published.value, 0.5);
    assert_eq!(published.grad_norm, 0.0);
    assert!(published.claim.converged());
}

/// #1355 regression: a constrained-stationary (lower-bound separation) probe
/// that REGRESSES materially on the best feasible iterate must NOT be adopted.
///
/// For a multi-penalty RKHS smooth (duchon/matern) an over-smoothing collapse
/// corner — some operator penalties railed at the λ→0 lower bound, OTHERS railed
/// at the λ→∞ upper bound shrinking the fit to a bare constant — has no
/// feasible descent left yet has a REML cost far
/// worse than the interior optimum the optimizer already found (typically the
/// grid-prepass seed). Adopting it published a degenerate EDF≈1 constant fit.
/// The guard must keep the strictly-better incumbent instead.
#[test]
fn constrained_stationary_probe_keeps_better_incumbent() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    // A good interior fit (the prepass seed): low cost on a flat valley floor,
    // with a residual outer gradient above the claim band, so it is not certified
    // stationary but it is the incumbent every later publish must keep.
    let good_seed = array![3.0, 30.0, 3.0, 3.0];
    let good_seed_grad = 2.5;
    guard.observe_seed(&good_seed, -231.86, GUARD_REL_RESOLUTION * (1.0 + f64::abs(-231.86)), good_seed_grad);

    // The collapse corner: two axes pinned at the λ→0 lower bound (looks like a
    // separation probe) while two more rail at λ→∞; its cost is hundreds of
    // units WORSE than the incumbent.
    let collapse_corner = array![30.0, 29.95, -30.0, -30.0];
    let verdict =
        guard.observe(guard_sample(&collapse_corner, 587.84, 0.0, None), NO_MODEL_DECREASE);

    // The probe regresses, so the guard must NOT halt-and-publish it as the
    // optimum; it folds in as an ordinary stalled step, judged at the GOOD
    // incumbent. That incumbent's residual is above the band, so the verdict is
    // an escape (#3018: one stalled step reaches a verdict).
    assert!(
        matches!(verdict, CostStallVerdict::StuckKeepDescending { .. }),
        "a constrained-stationary probe that regresses the incumbent must not be \
         adopted as the optimum; the stall it makes is judged at the incumbent"
    );
    // `observe_seed` seeds the shared exit cell with the feasible best (#1371),
    // so the cell tracks the GOOD incumbent — never the regressing corner.
    {
        let cell = exit.lock().unwrap();
        let best = cell.as_ref().expect("seed best tracked in exit cell");
        assert_eq!(
            best.rho, good_seed,
            "the exit cell must track the good incumbent, not the regressing corner"
        );
    }

    // The same corner again is a replay of that escape, which halts, on the GOOD
    // incumbent, never on the collapse corner.
    let final_verdict =
        guard.observe(guard_sample(&collapse_corner, 587.84, 0.0, None), NO_MODEL_DECREASE);
    assert!(
        matches!(final_verdict, CostStallVerdict::FlatValleyStall { .. }),
        "a replayed stall at a non-stationary incumbent halts"
    );
    let published = exit
        .lock()
        .unwrap()
        .take()
        .expect("incumbent best tracked on stall");
    assert_eq!(
        published.rho, good_seed,
        "halt back to the good interior incumbent, not the collapse corner"
    );
    assert_eq!(published.value, -231.86);
}

/// #1426 regression: a cost stall whose best-iterate projected gradient is FAR
/// above the outer tolerance is NOT a flat-valley floor and must NOT be halted
/// as one. On ~7% of gamma/log datasets at default k the inner PIRLS hit its
/// iteration cap, leaving the outer objective and analytic gradient
/// inconsistent: the cost flatlined while the projected gradient stayed at
/// |g|≈11. The old guard classified that as a `FlatValleyStall`, halted, and
/// shipped a silent near-unpenalized full-basis overfit. The fixed guard must
/// instead return `StuckKeepDescending` (no halt) so the optimizer keeps
/// descending toward the well-penalized optimum, for a bounded number of escapes
/// before it falls back to a halt so a genuinely pathological surface still
/// terminates.
#[test]
fn cost_stall_far_above_tolerance_keeps_descending_not_flat_valley() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let seed = array![0.0, 0.0];
    // Best iterate has a HUGE residual gradient (the #1426 |g|≈11 signature),
    // orders of magnitude above the claim band — the inner solve did not converge.
    let stuck_grad = 10.9;
    assert!(
        stuck_grad > guard.stationarity_band(),
        "test premise: the stuck residual must exceed the certificate band the guard judges by"
    );
    guard.observe_seed(&seed, 10.0, GUARD_REL_RESOLUTION * (1.0 + f64::abs(10.0)), stuck_grad);

    // Drive the guard to the stall via infeasible λ→0 probes, exactly as the
    // outer loop does when ARC/BFGS keep probing the unpenalized ridge: two
    // refusals whose model still promised descent reach no verdict, and one whose
    // model promised nothing stalls (#3018).
    let probe = array![-10.0, -10.0];
    assert!(matches!(
        guard.observe_infeasible(&probe, ADAPTING_DECREASE),
        CostStallVerdict::Continue
    ));
    assert!(matches!(
        guard.observe_infeasible(&probe, ADAPTING_DECREASE),
        CostStallVerdict::Continue
    ));
    let verdict = guard.observe_infeasible(&probe, NO_MODEL_DECREASE);
    assert!(
        matches!(verdict, CostStallVerdict::StuckKeepDescending { .. }),
        "a cost stall with |g|≈11 ≫ band must NOT be classified as a \
         flat-valley floor and halted (#1426); it must keep descending. Got {:?}",
        std::mem::discriminant(&verdict)
    );
    // Crucially: no halt was shipped — the optimizer is allowed to continue.
    // (The exit cell still tracks the running best the stall monitor publishes,
    // but the verdict did not request a halt.)

    // The escapes are finite: an infeasible probe leaves the incumbent
    // BIT-IDENTICAL, so the second escape would replay the first and is cut,
    // falling back to a FlatValleyStall halt so the loop still terminates.
    // This loop deliberately allows more rounds than that: the assertion is
    // that a halt arrives, not when.
    let mut last = verdict;
    for _ in 0..8 {
        // The same three refusals each round, at the same incumbent.
        guard.observe_infeasible(&probe, ADAPTING_DECREASE);
        guard.observe_infeasible(&probe, ADAPTING_DECREASE);
        last = guard.observe_infeasible(&probe, NO_MODEL_DECREASE);
        if matches!(last, CostStallVerdict::FlatValleyStall { .. }) {
            break;
        }
    }
    assert!(
        matches!(last, CostStallVerdict::FlatValleyStall { .. }),
        "once an escape would replay a bit-identical incumbent the guard must \
         halt (reported non-converged) so the loop terminates"
    );
    assert_eq!(
        guard.stuck_escapes(), 1,
        "infeasible probes leave the incumbent bit-identical, so exactly ONE \
         escape is informative and the rest are provable replays"
    );
    let published = exit
        .lock()
        .unwrap()
        .take()
        .expect("best published on eventual halt");
    assert!(
        !published.claim.converged(),
        "a stuck halt above tolerance must report converged=false (never claim \
         a converged result with |g| far above tolerance)"
    );
}

/// #2253 regression: a multi-shelf descent is granted an escape per shelf, and
/// a genuine super-floor improvement ends the fruitless streak. The Qwen K=1
/// circle replay consumed a fitted lifetime budget of 8 even though a late
/// escape restored a large objective decrease, which killed the seed at the
/// next shelf while the trajectory was still descending. There is no longer a
/// count to exhaust -- each shelf moves the incumbent, so no escape is a
/// replay -- and this test now walks MORE shelves than that budget had.
#[test]
fn cost_stall_productive_descent_replenishes_escape_budget_2253() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let seed = array![0.0, 0.0];
    let stuck_grad = 10.9;
    guard.observe_seed(&seed, 10.0, GUARD_REL_RESOLUTION * (1.0 + f64::abs(10.0)), stuck_grad);

    // Walk a MULTI-SHELF descent past the fitted budget of 8 that used to cap
    // it: each trial improves the incumbent, but by less than the two values'
    // resolutions, so each is a stalled step and is granted an escape (#3018).
    // That is the trajectory #2253 is about — the Qwen K=1 circle replay whose
    // 7th escape bought a 36-point drop.
    //
    // The improvement per trial must sit strictly between two thresholds, and
    // the whole budget mechanism lives in that gap:
    //   * above `f64::EPSILON·(1+|best|)`, so the incumbent really moves and no
    //     escape replays a bit-identical one (the geo_latlon pathology: eight
    //     escapes fired back to back at a bit-identical incumbent);
    //   * at or below the resolution, above which an improvement counts as
    //     genuine descent and REPLENISHES the budget, which is the second half
    //     of this test.
    // Driving the shelves with infeasible probes instead leaves the incumbent
    // bit-identical, which is precisely the case the guard must cut at escape
    // one; it would measure the pathology, not the subject.
    let infeasible_probe = array![-10.0, -10.0];
    let mut shelf_value = 10.0_f64;
    const SUBFLOOR_STEP: f64 = 1.0e-9;
    const SHELVES: usize = 12;
    for escape_idx in 0..SHELVES {
        let floor = 1.0e-6 * (1.0 + shelf_value.abs());
        let roundoff = f64::EPSILON * (1.0 + shelf_value.abs());
        assert!(
            SUBFLOOR_STEP > roundoff && SUBFLOOR_STEP <= floor,
            "test premise: the per-trial step must be resolvable ({roundoff:.3e}) \
             yet under the no-improvement floor ({floor:.3e})",
        );
        let mut verdict = CostStallVerdict::Continue;
        for trial in 0..3 {
            shelf_value -= SUBFLOOR_STEP;
            let rho = array![escape_idx as f64, trial as f64];
            verdict = guard.observe(guard_sample(&rho, shelf_value, stuck_grad, None), NO_MODEL_DECREASE);
        }
        assert!(
            matches!(verdict, CostStallVerdict::StuckKeepDescending { .. }),
            "escape {} of {} must still keep descending",
            escape_idx + 1,
            SHELVES,
        );
    }

    // A trusted, super-floor accepted improvement proves the escapes were
    // productive. This must replenish the consecutive-fruitless budget.
    let descended = array![1.0, -1.0];
    let descent = guard.observe(guard_sample(&descended, -20.0, stuck_grad, None), NO_MODEL_DECREASE);
    assert!(
        matches!(descent, CostStallVerdict::Continue),
        "genuine descent must resume the trajectory rather than halt"
    );

    // At the next shelf the guard must grant a fresh escape. Without c28e6f9f7
    // the lifetime counter remains exhausted and this is FlatValleyStall.
    assert!(matches!(
        guard.observe_infeasible(&infeasible_probe, ADAPTING_DECREASE),
        CostStallVerdict::Continue
    ));
    assert!(matches!(
        guard.observe_infeasible(&infeasible_probe, ADAPTING_DECREASE),
        CostStallVerdict::Continue
    ));
    let verdict = guard.observe_infeasible(&infeasible_probe, NO_MODEL_DECREASE);
    assert!(
        matches!(verdict, CostStallVerdict::StuckKeepDescending { .. }),
        "a productive descent must replenish the stuck-stall escape budget (#2253)"
    );

    let published = exit.lock().unwrap();
    let best = published.as_ref().expect("running best remains published");
    assert_eq!(best.rho, descended);
    assert_eq!(best.value, -20.0);
    assert!(!best.claim.converged());
}

/// #2817: a stall only modestly above the certificate's band has no "close enough"
/// halt. The guard used to halt it directly as a `FlatValleyStall` when its
/// residual sat within 1.5× of the score-relative term, capped at 5.0; neither
/// number had a derivation, and the halt ended non-stationary searches. Now the
/// first stall grants an escape, exactly as for any residual above the band, and
/// termination comes from the bit-identity replay cut: the incumbent did not
/// move and the same trials follow it, so the next stall provably replays the
/// first, the guard halts non-converged, and no continuation licence reopens a proven replay.
#[test]
fn a_stall_modestly_above_the_band_escapes_then_halts_on_the_replay_cut_2817() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let seed = array![0.0, 0.0];
    let score = -1.0e3;
    // Just above the band the certificate applies (1e-3 here, at every value).
    let valley_grad = 1.2e-3;
    assert!(
        valley_grad > guard.stationarity_band(),
        "test premise: the residual sits above the certificate's band"
    );
    guard.observe_seed(&seed, score, GUARD_REL_RESOLUTION * (1.0 + f64::abs(score)), valley_grad);

    let probe = array![-10.0, -10.0];
    guard.observe_infeasible(&probe, ADAPTING_DECREASE);
    guard.observe_infeasible(&probe, ADAPTING_DECREASE);
    let first = guard.observe_infeasible(&probe, NO_MODEL_DECREASE);
    assert!(
        matches!(first, CostStallVerdict::StuckKeepDescending { .. }),
        "a residual above the band is non-stationary and must be granted an escape, \
         not halted on a margin. Got {:?}",
        std::mem::discriminant(&first)
    );
    guard.observe_infeasible(&probe, ADAPTING_DECREASE);
    guard.observe_infeasible(&probe, ADAPTING_DECREASE);
    let second = guard.observe_infeasible(&probe, NO_MODEL_DECREASE);
    assert!(
        matches!(second, CostStallVerdict::FlatValleyStall { .. }),
        "the bit-identical incumbent makes the next stall a proven replay, which must \
         halt. Got {:?}",
        std::mem::discriminant(&second)
    );
    assert!(
        guard.unprogressing_stop().is_some(),
        "no continuation licence may reopen a proven replay"
    );
    let published = exit.lock().unwrap().take().expect("best published");
    assert!(!published.claim.converged());
}

/// #509 regression: a cost stall at an INTERIOR ρ whose projected gradient is
/// well clear of the certificate's band still has a genuine feasible descent
/// direction and must NOT be halted as a flat valley — it must keep descending.
/// A shape-constrained (box-reparam β=Tγ) smooth whose inequality is non-binding
/// stalls this way near the integer seed: the cumulative-sum coordinate change
/// makes per-step cost progress fall below the relative floor for a window even
/// though the projected gradient (|g| ≈ 2 on a score ≈ 600) still descends
/// strongly toward the well-penalized REML optimum. A fixed ceiling of 5.0 once
/// halted it (2 < 5) and parked the fit at its seed; since #2817 every residual
/// above the band is granted an escape.
#[test]
fn cost_stall_above_score_relative_band_keeps_descending() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), exit.clone());
    let seed = array![3.0, -3.0];
    let score = -6.0e2;
    // Far above the band the certificate applies, and below the fixed 5.0 ceiling
    // that used to halt exactly this stall.
    let descending_grad = 2.0;
    assert!(
        descending_grad > guard.stationarity_band(),
        "test premise: the residual sits above the certificate's band"
    );
    guard.observe_seed(&seed, score, GUARD_REL_RESOLUTION * (1.0 + f64::abs(score)), descending_grad);

    let probe = array![-10.0, -10.0];
    guard.observe_infeasible(&probe, ADAPTING_DECREASE);
    guard.observe_infeasible(&probe, ADAPTING_DECREASE);
    let verdict = guard.observe_infeasible(&probe, NO_MODEL_DECREASE);
    assert!(
        matches!(verdict, CostStallVerdict::StuckKeepDescending { .. }),
        "an interior stall well clear of the certificate's band has feasible \
         descent left and must keep descending, not halt (#509). Got {:?}",
        std::mem::discriminant(&verdict)
    );
}

/// #2241, restated by #2817: a stalled walk whose residual projected gradient is
/// below σ̂/Δ (the evaluation-noise scale of the samples since the last resolved
/// progress, over the radius its accepted steps probed) is NOT claimed at the guard. The guard used to certify it
/// through a probe-noise-floor rung. The terminal certificate never applied that
/// rung, so each such claim was either refused or certified by a band the stall
/// had not met. σ̂/Δ says how finely the criterion resolves a gradient at this
/// step scale; it is a fact about the instrument, not about the point. A stall
/// above the certificate's band has feasible descent left and is granted an
/// escape.
#[test]
fn a_stall_inside_its_probe_noise_floor_is_not_claimed_2241() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-9), exit.clone());
    let residual_grad = 0.5;
    let score = 10.0;
    assert!(
        residual_grad > guard.stationarity_band(),
        "test premise: the residual sits above the certificate's band"
    );
    guard.observe_seed(&array![0.0, 0.0], score, GUARD_REL_RESOLUTION * (1.0 + f64::abs(score)), residual_grad);
    // Three accepted, trusted iterates with O(1e-3) probe steps whose values
    // scatter by O(1e-3) around the incumbent: no improvement beyond the
    // resolution, so each is a stalled step, and σ̂ = median{8e-4, 4e-4, 6e-4} =
    // 6e-4 over Δ = 1e-3 gives σ̂/Δ = 0.6 > 0.5 = |g|, the regime the deleted
    // rung certified.
    guard.observe(guard_sample(&array![1.0e-3, 0.0], score + 8.0e-4, residual_grad, None), NO_MODEL_DECREASE);
    guard.observe(guard_sample(&array![2.0e-3, 0.0], score + 4.0e-4, residual_grad, None), NO_MODEL_DECREASE);
    let verdict = guard.observe(guard_sample(&array![3.0e-3, 0.0], score + 1.0e-3, residual_grad, None), NO_MODEL_DECREASE);
    assert!(
        matches!(verdict, CostStallVerdict::StuckKeepDescending { .. }),
        "a residual inside its samples' noise scale but above the certificate's band \
         must be granted an escape, not claimed (#2817). Got {:?}",
        std::mem::discriminant(&verdict)
    );
    assert!(
        exit.lock().unwrap().as_ref().is_none_or(|published| !published.claim.converged()),
        "no converged exit may be published for a point above the band"
    );
}

/// #2456, restated by #2817: the same fixture as
/// `a_stall_inside_its_probe_noise_floor_is_not_claimed_2241` with the probed
/// radius collapsed from `1e-3` to `1e-4`. The defect was that under
/// `(σ̂/Δ).min(CAP)` the band the guard claimed by ROSE as the search stopped
/// making progress, from `0.6` to the `1.0` ceiling, and then covered
/// `|g| = 0.5`. With the claim read off the certificate's band at the incumbent's
/// value, nothing the stall measured about its steps can move that band, so the
/// verdict at both radii is the same escape.
#[test]
fn collapsed_probe_radius_leaves_the_claim_band_unchanged_2456() {
    let residual_grad = 0.5;
    let score = 10.0;
    let verdict_at_radius = |radius: f64| {
        let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
        let mut guard =
            CostStallGuard::new(&claim_band_config(1.0e-9), exit.clone());
        guard.observe_seed(&array![0.0, 0.0], score, GUARD_REL_RESOLUTION * (1.0 + f64::abs(score)), residual_grad);
        // σ̂ = median{8e-4, 4e-4, 6e-4} = 6e-4 over a probed radius Δ = radius.
        guard.observe(guard_sample(&array![radius, 0.0], score + 8.0e-4, residual_grad, None), NO_MODEL_DECREASE);
        guard.observe(guard_sample(&array![2.0 * radius, 0.0], score + 4.0e-4, residual_grad, None), NO_MODEL_DECREASE);
        let verdict = guard.observe(guard_sample(&array![3.0 * radius, 0.0], score + 1.0e-3, residual_grad, None), NO_MODEL_DECREASE);
        let band = guard.stationarity_band();
        let claimed = exit.lock().unwrap().as_ref().is_some_and(|published| published.claim.converged());
        (std::mem::discriminant(&verdict), band, claimed)
    };
    let (wide_verdict, wide_band, wide_claimed) = verdict_at_radius(1.0e-3);
    let (collapsed_verdict, collapsed_band, collapsed_claimed) = verdict_at_radius(1.0e-4);
    assert!(
        residual_grad > wide_band,
        "test premise: the residual sits above the certificate's band"
    );
    assert_eq!(
        wide_band.to_bits(),
        collapsed_band.to_bits(),
        "the claim band is a function of the incumbent's value, never of the probed radius"
    );
    assert_eq!(
        wide_verdict,
        std::mem::discriminant(&CostStallVerdict::StuckKeepDescending {
            residual_grad_norm: residual_grad,
            escape_threshold: wide_band,
        }),
        "the wide-radius stall above the band must be granted an escape"
    );
    assert_eq!(
        collapsed_verdict, wide_verdict,
        "collapsing the probed radius must not change the verdict (#2456)"
    );
    assert!(
        !wide_claimed && !collapsed_claimed,
        "neither radius may publish a converged exit above the band"
    );
}

/// #2458 — a criterion-flat ARC halt must NOT be rescued by a constant.
///
/// This fixture was written for #1689, when the certificate opened with a rung
/// gated on `operator_stop_reason == CostStallFlatValley` that installed
/// `flat_valley_converged_grad_bound(cost)`. `9dd9b0842` deleted that rung
/// (`run.rs`, the #2458 block): the gate was an EXIT REASON selecting a bound
/// that is a pure function of the criterion value, and the constant overruled
/// the probe-noise MEASUREMENT taken in the same regime exactly where that
/// measurement had declined.
///
/// The fixture survives the contract that was removed, inverted, because it is
/// a sharp witness for the contract that replaced it: a LINEAR objective —
/// constant gradient, identically zero Hessian, stationary nowhere by
/// construction — carrying `CostStallFlatValley`. Under the old rung this was
/// certified. It must now be refused, and refused by the ladder rather than by
/// the constant.
///
/// #2817 deleted the constant's function together with the guard's copy of the
/// rung, so no production item can install it again. The fixture's residual sat
/// inside that deleted band, and the test asserts the band the ladder applies
/// instead, read from the helper (#2519: never a restated literal).
#[test]
fn criterion_flat_halt_is_refused_by_the_ladder_not_rescued_by_a_constant_2458() {
    let score = -982.0_f64;
    let residual = 0.042_f64;
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either)
        .with_tolerance(1.0e-10)
        .with_problem_size(1_000, 1);
    let config = problem.config();
    let mut obj = problem.build_objective_with_eval_order(
        (),
        move |_: &mut (), rho: &Array1<f64>| Ok(score + residual * rho[0]),
        move |_: &mut (), rho: &Array1<f64>| {
            Ok(OuterEval {
                cost: score + residual * rho[0],
                gradient: array![residual],
                hessian: HessianValue::Dense(array![[0.0]]),
                inner_beta_hint: None,
            })
        },
        move |_: &mut (), rho: &Array1<f64>, _: OuterEvalOrder| {
            Ok(OuterEval {
                cost: score + residual * rho[0],
                gradient: array![residual],
                hessian: HessianValue::Dense(array![[0.0]]),
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let mut result = outer_result_with_gradient_norm(
        array![0.0],
        score,
        10,
        Some(residual),
        true,
        OuterPlan {
            solver: Solver::Arc,
            hessian_source: HessianSource::Analytic,
        },
    );
    result.operator_stop_reason = Some(OperatorTrustRegionStopReason::CostStallFlatValley);

    // The first-order band the ladder starts from, and the rung that produced
    // it. Read from the helper rather than from the refusal string so this
    // asserts a value and not a message format.
    let band = outer_stationarity_band_and_rung(&config);
    assert!(
        matches!(band.source, StationarityBoundSource::SolverBand),
        "the ladder, not the flat-valley constant, must decide this point; got rung {}",
        band.source.label()
    );
    // The applied band sits below the residual, so the refusal is the band's.
    assert!(
        band.bound < residual,
        "fixture no longer discriminates: the applied band {:.6e} covers the residual \
         {residual:.6e}, so a refusal here would not come from the ladder",
        band.bound
    );
    // A linear objective is stationary nowhere, so the refusal is the correct
    // answer and the pre-#2458 certification was the defect.
    let refusal = certify_outer_optimality(
        &mut obj,
        &config,
        "#2458 criterion-flat must not be rescued by a constant",
        &mut result,
    )
    .expect_err(
        "a constant-gradient objective carrying CostStallFlatValley must be refused, \
         not certified through a score-relative constant",
    );
    // The declared exact curvature (`H = 0`) lets the ladder widen the solver
    // band to its curvature-resolvability rung; the residual clears neither, and
    // the refusal names the derived rung that decided it.
    let message = refusal.to_string();
    assert!(
        message.contains("rung=curvature-resolvability derived_standard=true")
            && message.contains("NOT STATIONARY"),
        "the refusal must name the rung that decided it (#2688); got: {message}"
    );
}

/// #2241 companion — collapsed step sizes cannot game a claim: Δ → 0 inflates
/// the raw σ̂/Δ arbitrarily, so a genuinely steep point (|g| = 2) is never
/// claimed; it keeps descending exactly as the escape gate (#509) demands.
///
/// SCOPE, so this is not read as covering more than it does: `|g| = 2` sat above
/// the deleted 1.0 ceiling, where clamping the ratio and declining it gave the
/// same answer, so this fixture could not have caught #2456.
/// `collapsed_probe_radius_leaves_the_claim_band_unchanged_2456` is the half
/// that lives below that ceiling.
#[test]
fn probe_noise_floor_capped_never_certifies_steep_point_2241() {
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::new(Mutex::new(None));
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-9), exit.clone());
    let steep_grad = 2.0;
    guard.observe_seed(&array![0.0, 0.0], 10.0, GUARD_REL_RESOLUTION * (1.0 + f64::abs(10.0)), steep_grad);
    // Degenerate 1e-9 probe steps with O(1e-3) value scatter: raw σ̂/Δ ≈ 1e6,
    // which without the cap would "certify" a steep stuck point.
    guard.observe(guard_sample(&array![1.0e-9, 0.0], 10.0 + 8.0e-4, steep_grad, None), NO_MODEL_DECREASE);
    guard.observe(guard_sample(&array![2.0e-9, 0.0], 10.0 + 4.0e-4, steep_grad, None), NO_MODEL_DECREASE);
    let verdict = guard.observe(guard_sample(&array![3.0e-9, 0.0], 10.0 + 1.0e-3, steep_grad, None), NO_MODEL_DECREASE);
    assert!(
        !matches!(verdict, CostStallVerdict::Converged),
        "collapsed probe steps must never manufacture a convergence claim at a \
         genuinely steep point (#2241)"
    );
}

// Phase 5 (Cargo dep at opt 0.3) replaces the gam-side bridge
// seed cache with `opt::{Bfgs, Arc, NewtonTrustRegion}::with_initial_sample`.
// The two cache tests that lived here have been removed;
// equivalent integration coverage now lives upstream as
// `opt::tests::with_initial_sample_serves_first_call_from_cache`
// and `opt::tests::bfgs_with_initial_sample_serves_first_call_from_cache`.
// The fatal-on-Analytic-route contract (Phase 1.1) is still tested
// here since it lives in gam's `build_bridge_hessian_for_source`.

#[test]
fn outer_config_default() {
    let cfg = OuterConfig::default();
    assert_eq!(cfg.tolerance, 1e-5);
    assert_eq!(cfg.max_iter, UNBOUNDED_OUTER_ITERATIONS);
    assert!(cfg.model_domain_bounds.is_none());
}

#[test]
fn plan_hybrid_efs_selected_for_psi_coords_many_params() {
    // When ψ (design-moving) coords are present and the problem is above
    // the small-problem BFGS cutoff, the planner should select HybridEfs
    // instead of falling back to BFGS.
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 15,
        psi_dim: 1,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::HybridEfs);
    assert_eq!(p.hessian_source, HessianSource::HybridEfsFixedPoint);
}

#[test]
fn plan_psi_without_fixed_point_stays_bfgs() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 15,
        psi_dim: 1,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn plan_hybrid_efs_no_gradient_selected_for_psi_coords() {
    // Even without analytic gradient, hybrid EFS works because the
    // gradient is computed internally by the unified evaluator.
    let cap = OuterCapability {
        gradient: Derivative::Unavailable,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 15,
        psi_dim: 1,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::HybridEfs);
    assert_eq!(p.hessian_source, HessianSource::HybridEfsFixedPoint);
}

// ----------------------------------------------------------------------
// Routing regression tests (spec section 12).
//
// Post-#1 (compute-budget failure paths removed) and #2 (Hessian
// cost-gating in custom_family.rs removed), the planner no longer
// downgrades `(Analytic, Analytic)` to BFGS at any problem size. The
// contract is:
//
//   high dense work + analytic+analytic     → ARC + Analytic
//                                             (runtime then chooses
//                                              operator HVP per family)
//   high dense work + analytic + Unavailable → BFGS + BfgsApprox
//                                             (matrix-free not advertised
//                                              by the family — BFGS is
//                                              still the right choice)
//
// `routing_log_line()` exposes a stable token that large-scale log
// regressions in tests/bench_large_scale_runner_test.py pin against.
// ----------------------------------------------------------------------

fn cap_for_routing(
    gradient: Derivative,
    hessian: DeclaredHessianForm,
    n_params: usize,
) -> OuterCapability {
    OuterCapability {
        gradient,
        hessian,
        n_params,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    }
}

#[test]
fn routing_analytic_analytic_stays_arc_at_large_scale() {
    // Large-scale standard GAM (n=320K, p=65, k=6) used to trigger the
    // aggregate `k·n·p²` cost-driven downgrade. Post-#1 the planner has
    // no scale-driven downgrade, so `(Analytic, Analytic)` must stay on
    // ARC + Analytic regardless of the problem dimensions.
    let cap = cap_for_routing(Derivative::Analytic, DeclaredHessianForm::Either, 6);
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Arc);
    assert_eq!(p.hessian_source, HessianSource::Analytic);
}

#[test]
fn routing_analytic_analytic_stays_arc_at_dense_work_scale() {
    // n=3·10⁵, p=300 used to trigger the per-inner-solve `n·p²` downgrade
    // (`2.7·10¹⁰ ≫ 5·10⁹`). Post-#1, no work-hint API exists; ARC stays.
    let cap = cap_for_routing(Derivative::Analytic, DeclaredHessianForm::Either, 3);
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Arc);
    assert_eq!(p.hessian_source, HessianSource::Analytic);
}

#[test]
fn routing_unavailable_hessian_routes_to_bfgs() {
    // Spec section 12: when the family cannot provide a second derivative
    // (matrix-free or otherwise), BFGS is the correct route.
    let cap = cap_for_routing(Derivative::Analytic, DeclaredHessianForm::Unavailable, 8);
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn routing_explicit_prefer_gradient_only_reserves_exact_hessian_for_mint_2359() {
    // The objective continues to declare exact curvature so terminal
    // certification can audit the selected point. The explicit lifecycle
    // policy keeps that expensive derivative order out of search.
    let mut cap = cap_for_routing(Derivative::Analytic, DeclaredHessianForm::Either, 6);
    cap.prefer_gradient_only = true;
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn routing_log_line_arc_analytic_does_not_advertise_matrix_free() {
    // Token pinned by tests/bench_large_scale_runner_test.py. Renaming
    // any of these substrings is a log-regression and breaks downstream
    // grep patterns.
    let p = OuterPlan {
        solver: Solver::Arc,
        hessian_source: HessianSource::Analytic,
    };
    let line = p.routing_log_line();
    assert!(line.contains("solver=Arc"), "got {line}");
    assert!(line.contains("hessian=Analytic"), "got {line}");
    assert!(line.contains("matrix-free=false"), "got {line}");
}

#[test]
fn routing_log_line_bfgs_reports_no_matrix_free() {
    let p = OuterPlan {
        solver: Solver::Bfgs,
        hessian_source: HessianSource::BfgsApprox,
    };
    let line = p.routing_log_line();
    assert!(line.contains("solver=Bfgs"), "got {line}");
    assert!(line.contains("hessian=BfgsApprox"), "got {line}");
    assert!(line.contains("matrix-free=false"), "got {line}");
}

#[test]
fn routing_log_line_efs_reports_no_matrix_free() {
    // EFS variants don't expose a Hessian operator either, so the
    // matrix-free token is `false`.
    for source in [
        HessianSource::EfsFixedPoint,
        HessianSource::HybridEfsFixedPoint,
    ] {
        let p = OuterPlan {
            solver: Solver::Efs,
            hessian_source: source,
        };
        assert!(
            p.routing_log_line().contains("matrix-free=false"),
            "{:?} should not advertise matrix-free",
            source
        );
    }
}

// ----------------------------------------------------------------------
// Per-family routing regression tests.
//
// Each family that gains matrix-free Hessian operators must, at the
// OuterProblem build site, declare both derivatives `Analytic` so the
// planner stays on ARC + Analytic. These tests pin that contract from
// the planner side. The runtime's choice between dense-Hessian-assembly
// and operator-HVPs is independent of the planner; a separate per-family
// test (in the family's own module) should pin that.
//
// ----------------------------------------------------------------------

#[test]
fn routing_custom_family_gamlss_stays_on_arc_when_both_derivs_analytic() {
    // Post-#5/#12, GAMLSS advertises matrix-free directional operators
    // for the joint Hessian; the OuterProblem build site must declare
    // both derivatives Analytic so ARC + Analytic stays in effect.
    let cap = cap_for_routing(Derivative::Analytic, DeclaredHessianForm::Either, 4);
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Arc);
    assert_eq!(p.hessian_source, HessianSource::Analytic);
}

#[test]
fn routing_matern_iso_kappa_stays_on_arc_when_both_derivs_analytic() {
    // Post-#7, Matern/TPS spatial κ/τ derivative drifts ship as
    // HyperOperators; planner contract: (Analytic, Analytic) → ARC.
    let cap = cap_for_routing(Derivative::Analytic, DeclaredHessianForm::Either, 5);
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Arc);
    assert_eq!(p.hessian_source, HessianSource::Analytic);
}

#[test]
fn routing_matern_iso_large_kappa_dim_stays_on_arc_with_analytic_hessian() {
    // Spatial isotropic κ no longer declares Hessian unavailable when
    // kappa_dim > 30.  Large κ blocks are represented by exact HVP
    // operators at evaluation time, so the planner must keep second-order
    // ARC instead of selecting HybridEFS.
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 37,
        psi_dim: 31,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Arc);
    assert_eq!(p.hessian_source, HessianSource::Analytic);
}

#[test]
fn plan_hybrid_efs_selected_few_params() {
    // ψ-carrying fixed-point objectives route to HybridEfs at every
    // dimension: the former ≤8-coordinate BFGS crossover sent exactly the
    // failing small fits into the fragile Wolfe/probe lane (see
    // `OuterCapability::hybrid_efs_plan_eligible`).
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 5,
        psi_dim: 1,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::HybridEfs);
    assert_eq!(p.hessian_source, HessianSource::HybridEfsFixedPoint);
}

#[test]
fn declared_second_order_capability_outranks_an_available_fixed_point() {
    // Large spatial/custom-family problems may also expose EFS/HybridEFS
    // fixed-point traces, but an explicit dense Hessian or exact HVP operator
    // is stronger geometry: `fixed_point_available` must never demote a
    // declared second-order capability to the fixed-point solver.
    //
    // #2359 (`28502ae9f`) split WHERE that geometry is spent, and this test
    // states the invariant on both sides of that split. The generic REML/LAML
    // Hessian consumes the row-family derivative ladder through order four
    // while its analytic gradient stops at order three, so an evaluator that
    // sets `prefer_gradient_only` is declaring "reserve order four for the one
    // terminal mint certificate" — search then runs analytic-gradient BFGS.
    // That is a choice between second-order SEARCH and second-order MINT. It is
    // never a demotion to `Efs`/`HybridEfs`, which is what an available fixed
    // point would otherwise pull the plan toward.
    let second_order_search = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 64,
        psi_dim: 16,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&second_order_search);
    assert_eq!(
        p.solver,
        Solver::Arc,
        "an exact HVP/dense Hessian outranks the fixed-point trace during search"
    );
    assert_eq!(p.hessian_source, HessianSource::Analytic);

    let order_four_reserved = OuterCapability {
        prefer_gradient_only: true,
        ..second_order_search
    };
    let p = plan(&order_four_reserved);
    assert_eq!(
        p.solver,
        Solver::Bfgs,
        "reserving order four for mint searches with the analytic gradient (#2359), \
         and still does not fall back to the fixed point"
    );
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn plan_hybrid_efs_not_selected_with_analytic_hessian() {
    // Arc is always preferred when analytic Hessian is available,
    // even with ψ coordinates.
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 20,
        psi_dim: 1,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Arc);
}

#[test]
fn automatic_fallbacks_preserve_analytic_hessian_for_arc_primary() {
    // For an (Analytic, Analytic) capability the planner emits ARC. The
    // cascade MUST NOT add a BFGS+BfgsApprox demotion: doing so discards
    // the analytic outer Hessian ARC was using, replaces it with a
    // strictly weaker rank-2 approximation, and silently masks ARC's
    // actual failure mode (budget exhaustion, indefinite curvature)
    // under a BFGS Strong-Wolfe plateau. An exhausted ARC budget is a
    // refusal the caller sees as the genuine analytic-Hessian
    // non-convergence, verbatim (#2817).
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 12,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    assert_eq!(plan(&cap).solver, Solver::Arc);
    let attempts = automatic_fallback_attempts(&cap);
    assert!(
        attempts.is_empty(),
        "ARC primary must not lateral-demote to BFGS+BfgsApprox; \
             ARC budget retries live in the runner",
    );
}

#[test]
fn automatic_fallbacks_escalate_a_gradient_only_primary_to_the_declared_curvature_2898() {
    // A capability that declares the exact outer Hessian but prefers
    // gradient-only search plans BFGS (#2359). A search that exhausts without
    // claiming convergence must get the declared exact-curvature plan once
    // before the refusal surfaces: BFGS's positive-definite secant model cannot
    // follow negative curvature, and the Firth-armed multinomial refit stalled
    // there once custom families searched gradient-only (#2627).
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 12,
        psi_dim: 0,
        fixed_point_available: false,
        barrier_config: None,
        prefer_gradient_only: true,
        disable_fixed_point: false,
    };
    assert_eq!(plan(&cap).solver, Solver::Bfgs);
    let attempts = automatic_fallback_attempts(&cap);
    assert_eq!(
        attempts.len(),
        1,
        "a gradient-only primary over a declared Hessian gets exactly one exact-curvature attempt"
    );
    assert!(!attempts[0].prefer_gradient_only);
    assert_eq!(attempts[0].gradient, Derivative::Analytic);
    assert_eq!(attempts[0].hessian, DeclaredHessianForm::Either);
    assert_eq!(plan(&attempts[0]).solver, Solver::Arc);

    // Without a declared analytic Hessian there is no curvature to escalate to.
    let undeclared = OuterCapability {
        hessian: DeclaredHessianForm::Unavailable,
        ..cap.clone()
    };
    assert_eq!(plan(&undeclared).solver, Solver::Bfgs);
    assert!(automatic_fallback_attempts(&undeclared).is_empty());
}

#[test]
fn automatic_fallbacks_from_efs_prefer_analytic_bfgs_over_fd() {
    // When the primary plan is EFS, the first fallback must keep the
    // analytic gradient and just disable the fixed-point path so the
    // planner picks gradient-based BFGS. Silently downgrading to finite
    // differences here was the long-standing production bug we are
    // guarding against.
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 15,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    assert_eq!(plan(&cap).solver, Solver::Efs);

    let attempts = automatic_fallback_attempts(&cap);
    assert!(!attempts.is_empty(), "EFS failure must have a fallback");
    assert_eq!(attempts[0].gradient, Derivative::Analytic);
    assert_eq!(attempts[0].hessian, DeclaredHessianForm::Unavailable);
    assert!(attempts[0].disable_fixed_point);
    assert_eq!(plan(&attempts[0]).solver, Solver::Bfgs);

    assert!(
        attempts.iter().all(|c| c.gradient == Derivative::Analytic),
        "fallback cascade must stay on analytic-gradient attempts",
    );
}

#[test]
fn automatic_fallbacks_from_hybrid_efs_prefer_analytic_bfgs_over_fd() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 15,
        psi_dim: 2,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    assert_eq!(plan(&cap).solver, Solver::HybridEfs);

    let attempts = automatic_fallback_attempts(&cap);
    assert!(!attempts.is_empty());
    assert_eq!(attempts[0].gradient, Derivative::Analytic);
    assert!(attempts[0].disable_fixed_point);
    assert_eq!(plan(&attempts[0]).solver, Solver::Bfgs);
}

#[test]
fn disabled_fallback_hybrid_efs_capability_routes_to_bfgs_primary() {
    // Production Matérn60 exact adaptive regularization at large scale:
    // rho_dim=3 retained quadratic penalties, psi_dim=6 adaptive λ/ε
    // coordinates, n_params=9, analytic gradient, and exact outer Hessian
    // cost-gated unavailable. Structurally this is HybridEFS-shaped, but
    // HybridEFS with ψ coordinates is not a standalone primary solver: its
    // ψ backtracking path can legitimately request the first-order escape
    // ladder. If that ladder is disabled, the runner must route the primary
    // attempt directly to BFGS instead of relying on call sites to remember
    // `.with_disable_fixed_point(true)`.
    let trapped_cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 9,
        psi_dim: 6,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    assert_eq!(plan(&trapped_cap).solver, Solver::HybridEfs);

    let disabled_config = OuterConfig {
        fallback_policy: FallbackPolicy::Disabled,
        ..OuterConfig::default()
    };
    let primary_cap = primary_capability_for_config(
        trapped_cap.clone(),
        &disabled_config,
        "large-scale exact adaptive",
    );
    assert!(primary_cap.disable_fixed_point);
    assert_eq!(plan(&primary_cap).solver, Solver::Bfgs);

    let pure_efs_cap = OuterCapability {
        psi_dim: 0,
        ..trapped_cap.clone()
    };
    assert_eq!(plan(&pure_efs_cap).solver, Solver::Efs);
    let pure_primary_cap =
        primary_capability_for_config(pure_efs_cap.clone(), &disabled_config, "pure EFS");
    assert!(!pure_primary_cap.disable_fixed_point);
    assert_eq!(plan(&pure_primary_cap).solver, Solver::Efs);

    let no_gradient_cap = OuterCapability {
        gradient: Derivative::Unavailable,
        ..trapped_cap.clone()
    };
    assert_eq!(plan(&no_gradient_cap).solver, Solver::HybridEfs);
    let no_gradient_primary_cap = primary_capability_for_config(
        no_gradient_cap.clone(),
        &disabled_config,
        "gradient-unavailable hybrid EFS",
    );
    assert!(!no_gradient_primary_cap.disable_fixed_point);
    assert_eq!(plan(&no_gradient_primary_cap).solver, Solver::HybridEfs);

    let automatic_config = OuterConfig::default();
    let automatic_cap = primary_capability_for_config(
        trapped_cap.clone(),
        &automatic_config,
        "large-scale exact adaptive",
    );
    assert!(!automatic_cap.disable_fixed_point);
    assert_eq!(plan(&automatic_cap).solver, Solver::HybridEfs);

    let automatic_attempts = automatic_fallback_attempts(&trapped_cap);
    assert!(!automatic_attempts.is_empty());
    assert!(automatic_attempts[0].disable_fixed_point);
    assert_eq!(plan(&automatic_attempts[0]).solver, Solver::Bfgs);
}

#[test]
fn disabled_fallback_hybrid_efs_problem_uses_bfgs_without_calling_efs() {
    let efs_calls = Arc::new(AtomicUsize::new(0));
    let problem = OuterProblem::new(9)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_psi_dim(6)
        .with_fallback_policy(FallbackPolicy::Disabled)
        .with_initial_rho(Array1::zeros(9))
        .with_max_iter(5);
    let mut obj = problem.build_objective(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(0.5 * theta.dot(theta)),
        |_: &mut (), theta: &Array1<f64>| {
            Ok(OuterEval {
                cost: 0.5 * theta.dot(theta),
                gradient: theta.clone(),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        {
            let efs_calls = Arc::clone(&efs_calls);
            Some(move |_: &mut (), _: &Array1<f64>| {
                efs_calls.fetch_add(1, Ordering::Relaxed);
                Err(EstimationError::GradientUnavailable {
                    context: "synthetic large-scale adaptive HybridEFS escape",
                    mode: "typed first-order fallback request",
                })
            })
        },
    );

    let result = problem
        .run(&mut obj, "disabled fallback request")
        .expect("disabled-fallback HybridEFS-shaped problem should route directly to BFGS");
    assert_eq!(result.plan_used.solver, Solver::Bfgs);
    assert_eq!(
        efs_calls.load(Ordering::Relaxed),
        0,
        "central primary-capability canonicalization should avoid the EFS hook entirely"
    );
}

#[test]
fn automatic_fallbacks_without_gradient_stop_at_fixed_point_status() {
    for (psi_dim, expected_solver) in [(0, Solver::Efs), (2, Solver::HybridEfs)] {
        let cap = OuterCapability {
            gradient: Derivative::Unavailable,
            hessian: DeclaredHessianForm::Unavailable,
            n_params: 15,
            psi_dim,
            fixed_point_available: true,
            barrier_config: None,
            prefer_gradient_only: false,
            disable_fixed_point: false,
        };
        assert_eq!(plan(&cap).solver, expected_solver);
        assert!(
            automatic_fallback_attempts(&cap).is_empty(),
            "gradient-unavailable fixed-point capabilities must not fabricate a BFGS fallback",
        );
    }
}

#[test]
fn automatic_fallbacks_do_not_repeat_arc_when_fixed_point_is_irrelevant() {
    // The contract here is that the cascade does not lateral-hop ARC
    // through the EFS planner arm when `fixed_point_available=true` is
    // incidentally set on an (Analytic, Analytic) capability that the
    // planner already chose ARC for. Combined with the
    // analytic-Hessian-preservation contract enforced by
    // `automatic_fallbacks_preserve_analytic_hessian_for_arc_primary`,
    // the ARC primary now has zero degraded fallbacks, and an exhausted
    // budget refuses rather than retrying (#2817).
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Either,
        n_params: 15,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: false,
    };
    assert_eq!(plan(&cap).solver, Solver::Arc);

    let attempts = automatic_fallback_attempts(&cap);
    assert!(
        attempts.is_empty(),
        "ARC primary with incidental fixed_point_available must not \
             cascade through the EFS arm or lateral-demote to BFGS",
    );
}

#[test]
fn plan_disable_fixed_point_forces_bfgs_even_when_efs_eligible() {
    let cap = OuterCapability {
        gradient: Derivative::Analytic,
        hessian: DeclaredHessianForm::Unavailable,
        n_params: 15,
        psi_dim: 0,
        fixed_point_available: true,
        barrier_config: None,
        prefer_gradient_only: false,
        disable_fixed_point: true,
    };
    let p = plan(&cap);
    assert_eq!(p.solver, Solver::Bfgs);
    assert_eq!(p.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn run_malformed_gradient_seed_surfaces_as_error() {
    // A capability that declares Analytic gradient but returns a malformed
    // one must fail loudly. The previous numerical-gradient fallback masked
    // the underlying bug by silently spinning a cost-only BFGS; that path is
    // disabled in production.
    let problem = OuterProblem::new(2)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(Array1::zeros(2))
        .with_max_iter(1);
    let mut obj = problem.build_objective(
        (),
        |_: &mut (), _: &Array1<f64>| Ok(0.0),
        |_: &mut (), _: &Array1<f64>| {
            Ok(OuterEval {
                cost: 0.0,
                gradient: Array1::zeros(1),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let err = problem
        .run(&mut obj, "test gradient mismatch")
        .expect_err("malformed analytic gradient must surface as error");
    // Assert the CONTRACT, not a variant. What this test exists to prevent is a
    // silent numerical-gradient fallback that masks the bug by spinning a
    // cost-only BFGS; what matters is therefore that the failure surfaces AND
    // that it names the malformation, so a reader is sent to the real cause.
    //
    // It previously matched `EstimationError::RemlOptimizationFailed(_)`. The
    // refusal is now wrapped by the fatal outer-evaluation path and arrives as a
    // different variant carrying the SAME diagnosis, so the old assertion failed
    // while the behaviour it guards was intact -- an equality assertion on an enum
    // variant survives every refactor of the wrapping and none of the meaning.
    let rendered = err.to_string();
    assert!(
        rendered.contains("gradient length mismatch"),
        "the error must NAME the malformed gradient rather than mask it behind a \
         fallback; got: {rendered}"
    );
    assert!(
        rendered.contains("got 1") && rendered.contains("expected 2"),
        "the error must carry the observed and expected lengths so the reader does \
         not have to re-derive them; got: {rendered}"
    );
}

#[test]
fn run_bfgs_ignores_malformed_hessian_payload() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(array![0.0])
        .with_max_iter(1);
    let mut obj = problem.build_objective(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(theta[0] * theta[0]),
        |_: &mut (), theta: &Array1<f64>| {
            Ok(OuterEval {
                cost: theta[0] * theta[0],
                gradient: array![2.0 * theta[0]],
                // First-order paths must ignore Hessian payload quality.
                hessian: HessianValue::Dense(array![[f64::NAN, 0.0], [0.0, 1.0]]),
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let result = problem
        .run(&mut obj, "bfgs should ignore malformed hessian payload")
        .expect("valid first-order data should be enough for BFGS");
    assert_eq!(result.plan_used.solver, Solver::Bfgs);
    assert_eq!(result.plan_used.hessian_source, HessianSource::BfgsApprox);
}

#[test]
fn finite_outer_eval_reports_gradient_length_mismatch() {
    let err = finite_outer_eval_or_error(
        "test gradient mismatch",
        OuterThetaLayout::new(2, 0),
        OuterEval {
            cost: 0.0,
            gradient: Array1::zeros(1),
            hessian: HessianValue::Unavailable,
            inner_beta_hint: None,
        },
    )
    .expect_err("gradient mismatch should be rejected");
    let message = err.into_message();
    assert!(
        message.contains("outer gradient length mismatch"),
        "unexpected error: {message}"
    );
}

#[derive(Clone, Copy)]
enum ReactiveDomainMode {
    FiniteAtColdSeed,
    OpensFromHeavySide,
    NeverOpens,
}

/// Analytic one-dimensional objective used to pin the reactive domain-entry
/// contract. Its real optimum is the literal seed. In the repair fixture the
/// exact seed starts outside the domain, while installation of the objective's
/// smoother scalar entry opens a connected finite branch that remains defined
/// when the coupled path returns to its literal scalar target.
struct ReactiveDomainObjective {
    seed: f64,
    mode: ReactiveDomainMode,
    domain_open: bool,
    exact_seed_value_evals: usize,
    off_seed_value_evals: usize,
    rho_value_evals: Vec<f64>,
    derivative_evals: usize,
    installed_scalar_states: Vec<crate::continuation_path::ContinuationScalarState>,
    checkpoint_domain_open: Option<bool>,
}

impl ReactiveDomainObjective {
    fn new(seed: f64, mode: ReactiveDomainMode) -> Self {
        Self {
            seed,
            mode,
            domain_open: matches!(mode, ReactiveDomainMode::FiniteAtColdSeed),
            exact_seed_value_evals: 0,
            off_seed_value_evals: 0,
            rho_value_evals: Vec::new(),
            derivative_evals: 0,
            installed_scalar_states: Vec::new(),
            checkpoint_domain_open: None,
        }
    }

    fn is_exact_seed(&self, rho: &Array1<f64>) -> bool {
        rho.len() == 1 && rho[0].to_bits() == self.seed.to_bits()
    }

    fn finite_cost(&self, rho: &Array1<f64>) -> f64 {
        let delta = rho[0] - self.seed;
        0.5 * delta * delta
    }

    fn scalar_contract() -> crate::continuation_path::ContinuationScalarContract {
        crate::continuation_path::ContinuationScalarContract::new(
            crate::continuation_path::ContinuationScalarState::new(4.0, vec![0.0])
                .expect("valid reactive entry"),
            crate::continuation_path::ContinuationScalarState::new(0.75, vec![2.0])
                .expect("valid literal target"),
        )
        .expect("matching scalar dimensions")
    }
}

impl OuterObjective for ReactiveDomainObjective {
    fn capability(&self) -> OuterCapability {
        OuterCapability {
            gradient: Derivative::Analytic,
            hessian: DeclaredHessianForm::Unavailable,
            n_params: 1,
            psi_dim: 0,
            fixed_point_available: false,
            barrier_config: None,
            prefer_gradient_only: false,
            disable_fixed_point: false,
        }
    }

    fn eval_cost(&mut self, rho: &Array1<f64>) -> Result<f64, EstimationError> {
        self.rho_value_evals.push(rho[0]);
        if self.is_exact_seed(rho) {
            self.exact_seed_value_evals += 1;
        } else {
            self.off_seed_value_evals += 1;
        }
        if self.domain_open {
            Ok(self.finite_cost(rho))
        } else {
            Ok(f64::INFINITY)
        }
    }

    fn eval(&mut self, rho: &Array1<f64>) -> Result<OuterEval, EstimationError> {
        self.derivative_evals += 1;
        if !self.domain_open {
            return Ok(OuterEval::infeasible(rho.len()));
        }
        let delta = rho[0] - self.seed;
        Ok(OuterEval {
            cost: 0.5 * delta * delta,
            gradient: array![delta],
            hessian: HessianValue::Unavailable,
            inner_beta_hint: None,
        })
    }

    fn reset(&mut self) {
        self.domain_open = matches!(self.mode, ReactiveDomainMode::FiniteAtColdSeed);
    }

    fn seed_inner_state(&mut self, beta: &Array1<f64>) -> Result<SeedOutcome, EstimationError> {
        // No inner slot to fill, but the driver must still only ever offer a
        // finite seed; a non-finite one is a driver defect this double would
        // otherwise swallow behind `NoSlot`.
        if beta.iter().any(|value| !value.is_finite()) {
            return Err(EstimationError::RemlOptimizationFailed(format!(
                "reactive test objective was offered a non-finite inner seed of length {}",
                beta.len()
            )));
        }
        Ok(SeedOutcome::NoSlot)
    }

    fn outer_domain_upper_bound(&self) -> Result<Option<Array1<f64>>, EstimationError> {
        Ok(Some(array![2.5]))
    }

    fn outer_domain_lower_bound(&self) -> Result<Option<Array1<f64>>, EstimationError> {
        Ok(Some(array![-2.5]))
    }

    fn reactive_domain_scalar_contract(
        &self,
    ) -> Result<Option<crate::continuation_path::ContinuationScalarContract>, EstimationError> {
        Ok(Some(Self::scalar_contract()))
    }

    fn install_reactive_domain_scalar_state(
        &mut self,
        state: &crate::continuation_path::ContinuationScalarState,
    ) -> Result<(), EstimationError> {
        self.installed_scalar_states.push(state.clone());
        if matches!(self.mode, ReactiveDomainMode::OpensFromHeavySide)
            && !state.bitwise_eq(Self::scalar_contract().target())
        {
            self.domain_open = true;
        }
        Ok(())
    }

    fn begin_reactive_domain_waypoint(&mut self) -> Result<(), EstimationError> {
        if self.checkpoint_domain_open.is_some() {
            return Err(EstimationError::RemlOptimizationFailed(
                "nested reactive test waypoint".to_string(),
            ));
        }
        self.checkpoint_domain_open = Some(self.domain_open);
        Ok(())
    }

    fn commit_reactive_domain_waypoint(
        &mut self,
        rho: &Array1<f64>,
    ) -> Result<(), EstimationError> {
        // The committed waypoint is the state produced by the value evaluation
        // AT `rho`, and this objective declares `n_params = 1`, so any other
        // shape — or a non-finite coordinate — is a driver defect.
        if rho.len() != 1 || !rho[0].is_finite() {
            return Err(EstimationError::RemlOptimizationFailed(format!(
                "reactive test commit at a malformed rho of length {} (n_params = 1)",
                rho.len()
            )));
        }
        self.checkpoint_domain_open.take().ok_or_else(|| {
            EstimationError::RemlOptimizationFailed(
                "reactive test commit without checkpoint".to_string(),
            )
        })?;
        Ok(())
    }

    fn rollback_reactive_domain_waypoint(&mut self) -> Result<(), EstimationError> {
        self.domain_open = self.checkpoint_domain_open.take().ok_or_else(|| {
            EstimationError::RemlOptimizationFailed(
                "reactive test rollback without checkpoint".to_string(),
            )
        })?;
        Ok(())
    }
}

fn run_reactive_domain_fixture(
    mode: ReactiveDomainMode,
) -> (
    Result<OuterResult, EstimationError>,
    ReactiveDomainObjective,
) {
    const SEED: f64 = 0.125;
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(array![SEED])
        .with_max_iter(4);
    let mut objective = ReactiveDomainObjective::new(SEED, mode);
    let result = problem.run(&mut objective, "reactive-domain-entry fixture");
    (result, objective)
}

fn reactive_arrival_state(
    rho: Array1<f64>,
    cost: f64,
) -> crate::estimate::reml::continuation::ContinuationState {
    crate::estimate::reml::continuation::ContinuationState {
        last_rho: rho,
        last_eval: OuterEval {
            cost,
            gradient: Array1::zeros(0),
            hessian: HessianValue::Unavailable,
            inner_beta_hint: None,
        },
        last_beta: Array1::zeros(0),
        steps_accepted: 1,
    }
}

#[test]
fn reactive_domain_arrival_accepts_exact_finite_literal_seed() {
    let seed = array![0.125, -0.75];
    let state = reactive_arrival_state(seed.clone(), 3.5);
    assert!(
        reactive_arrival_postcondition(&state, &seed).is_ok(),
        "an exact finite literal-seed state must authorize arrival"
    );
}

#[test]
fn active_outer_domain_refuses_singleton_search_interval() {
    let mut config = OuterConfig::default();
    config.model_domain_bounds = Some((array![-1_000.0], array![1_000.0]));
    let error = install_objective_domain(&mut config, 1, Some(array![700.0]), Some(array![700.0]))
        .expect_err("an active optimizer coordinate needs a nonzero-width interval");
    let message = error.to_string();
    assert!(
        message.contains("objective-domain intersection is empty or non-finite")
            && message.contains("coordinate 0")
            && message.contains("lower=700")
            && message.contains("upper=700"),
        "unexpected singleton-domain refusal: {message}"
    );
}

#[test]
fn active_set_search_box_never_redefines_the_model_kkt_face_2514() {
    let config = OuterConfig {
        model_domain_bounds: Some((array![-5.0], array![5.0])),
        search_bounds_override: Some((array![1.0], array![1.0])),
        ..OuterConfig::default()
    };
    let model_domain = outer_model_domain_bounds_template(&config, 1);
    let search_domain = outer_search_bounds_template(&config, 1);
    assert_eq!(model_domain, (array![-5.0], array![5.0]));
    assert_eq!(search_domain, (array![1.0], array![1.0]));

    let rho = array![1.0];
    let inward_gradient = array![26.0];
    assert_eq!(
        rail_projected_gradient_norm(&rho, &inward_gradient, Some(&search_domain)),
        0.0,
        "the frozen algorithmic coordinate is absent from the reduced search subspace"
    );
    assert_eq!(
        rail_projected_gradient_norm(&rho, &inward_gradient, Some(&model_domain)),
        26.0,
        "the same coordinate remains a feasible inward direction in the model domain"
    );
    assert!(
        certificate_railed_coordinates(&rho, &config).is_empty(),
        "certificate rail membership must ignore the active-set search override"
    );
}

#[derive(Clone, Copy, Debug)]
struct ModelUpperMaskAuditCall {
    order: OuterEvalOrder,
    theta: f64,
    active_model_upper: bool,
    derivative: f64,
}

#[derive(Default)]
struct ModelUpperMaskAudit {
    calls: Vec<ModelUpperMaskAuditCall>,
}

fn model_upper_mask_audit_cost(
    state: &mut ModelUpperMaskAudit,
    theta: &Array1<f64>,
) -> Result<f64, EstimationError> {
    // A value-only cost call carries no mask decision, so it must produce
    // exactly the scalar the ordered evaluator's value-only lane produces and
    // record nothing. Routing through that lane (which returns before touching
    // `state.calls`) is what keeps the two from drifting apart.
    Ok(model_upper_mask_audit_ordered_eval(state, theta, OuterEvalOrder::Value)?.cost)
}

fn model_upper_mask_audit_ordered_eval(
    state: &mut ModelUpperMaskAudit,
    theta: &Array1<f64>,
    order: OuterEvalOrder,
) -> Result<OuterEval, EstimationError> {
    let cost = -theta[0];
    if order == OuterEvalOrder::Value {
        return Ok(OuterEval::value_only(cost, theta.len(), None));
    }
    let active_model_upper =
        crate::estimate::reml::reml_outer_engine::active_upper_rho_mask(
            theta
                .as_slice()
                .expect("the one-coordinate audit point must be contiguous"),
        )[0];
    // Isolate the KKT-residual/IFT derivative channel controlled by the mask.
    // The underlying analytic derivative is nonzero; only a genuine active
    // MODEL upper face may freeze its mode response.
    let derivative = if active_model_upper { 0.0 } else { -4.0 };
    state.calls.push(ModelUpperMaskAuditCall {
        order,
        theta: theta[0],
        active_model_upper,
        derivative,
    });
    Ok(OuterEval {
        cost,
        gradient: array![derivative],
        hessian: match order {
            OuterEvalOrder::ValueGradientHessian => HessianValue::Dense(array![[1.0]]),
            OuterEvalOrder::Value | OuterEvalOrder::ValueAndGradient => {
                HessianValue::Unavailable
            }
        },
        inner_beta_hint: None,
    })
}

fn model_upper_mask_audit_eager_eval(
    state: &mut ModelUpperMaskAudit,
    theta: &Array1<f64>,
) -> Result<OuterEval, EstimationError> {
    model_upper_mask_audit_ordered_eval(
        state,
        theta,
        OuterEvalOrder::ValueGradientHessian,
    )
}

fn record_other_model_upper_bound(upper: f64) {
    let other_model = OuterConfig {
        model_domain_bounds: Some((array![-10.0], array![upper])),
        ..OuterConfig::default()
    };
    let other_model_bounds = outer_model_domain_bounds_template(&other_model, 1);
    crate::estimate::reml::outer_eval::record_current_outer_rho_model_upper_bounds_for_ift(
        &other_model_bounds.1,
    );
}

#[test]
fn lower_model_rail_singleton_search_preserves_derivative_in_screening_and_mint_2514() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_bounds(array![-5.0], array![5.0])
        .with_initial_rho(array![-5.0]);
    let mut objective = problem.build_objective_with_eval_order(
        ModelUpperMaskAudit::default(),
        model_upper_mask_audit_cost,
        model_upper_mask_audit_eager_eval,
        model_upper_mask_audit_ordered_eval,
        None::<fn(&mut ModelUpperMaskAudit)>,
        None::<
            fn(
                &mut ModelUpperMaskAudit,
                &Array1<f64>,
            ) -> Result<EfsEval, EstimationError>,
        >,
    );
    let mut config = problem.config();
    config.search_bounds_override = Some((array![-5.0], array![-5.0]));
    let capability = objective.capability();
    let the_plan = plan(&capability);

    let mut checkpoint = match run_outer_with_plan(
        &mut objective,
        &config,
        "lower-model-rail singleton search #2514",
        &capability,
        &the_plan,
        false,
    )
    .expect("the singleton solve must return its honestly refused checkpoint")
    {
        PlanRunOutcome::Exhausted(checkpoint) => checkpoint,
        PlanRunOutcome::Converged(_) => {
            panic!("model-feasible inward descent must not pass candidate screening")
        }
        PlanRunOutcome::FirstOrderFallbackRequested(request) => {
            panic!(
                "ARC singleton unexpectedly requested first-order fallback: {}",
                request.reason()
            )
        }
        PlanRunOutcome::FixedPointContinuationRequested(request) => {
            panic!(
                "ARC singleton unexpectedly requested fixed-point continuation: {}",
                request.refusal
            )
        }
        PlanRunOutcome::DominatedPlateau(dominated) => {
            panic!(
                "ARC singleton unexpectedly declined a dominated certified winner at cost {:.6e}",
                dominated.plateau.final_value
            )
        }
    };
    assert!(
        objective.state.calls.iter().any(|call| {
            call.order == OuterEvalOrder::ValueAndGradient
                && call.theta.to_bits() == (-5.0_f64).to_bits()
                && !call.active_model_upper
                && call.derivative.to_bits() == (-4.0_f64).to_bits()
        }),
        "real candidate screening must retain the lower-rail inward derivative: {:?}",
        objective.state.calls,
    );

    // Simulate unrelated model-domain state left on this worker thread. Mint
    // owns its model and must reinstall upper=+5 before its derivative eval;
    // if it merely inherits this legitimate prior model's upper=-5, the lower
    // rail is again misclassified as an active upper face.
    record_other_model_upper_bound(-5.0);
    let calls_before_mint = objective.state.calls.len();
    certify_outer_optimality_with_fidelity(
        &mut objective,
        &config,
        "lower-model-rail terminal mint #2514",
        &mut checkpoint,
        CertificationFidelity::Mint,
    )
    .expect_err("terminal mint must refuse the same model-feasible inward derivative");
    let refused_certificate = checkpoint
        .criterion_certificate
        .as_ref()
        .expect("the mint refusal must retain its measured certificate");
    assert_eq!(
        refused_certificate.stationarity.raw_norm().to_bits(),
        4.0_f64.to_bits()
    );
    assert_eq!(
        refused_certificate
            .stationarity
            .projected_norm()
            .to_bits(),
        4.0_f64.to_bits()
    );
    let mint_calls = &objective.state.calls[calls_before_mint..];
    assert!(
        mint_calls.iter().any(|call| {
            call.order == OuterEvalOrder::ValueGradientHessian
                && call.theta.to_bits() == (-5.0_f64).to_bits()
                && !call.active_model_upper
                && call.derivative.to_bits() == (-4.0_f64).to_bits()
        }),
        "terminal mint must reinstall the current model upper face and retain \
         the same inward derivative seen by screening: {mint_calls:?}",
    );
}

#[test]
fn model_upper_rail_masks_derivative_in_screening_and_mint_2514() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .with_bounds(array![-5.0], array![5.0])
        .with_initial_rho(array![5.0]);
    let mut objective = problem.build_objective_with_eval_order(
        ModelUpperMaskAudit::default(),
        model_upper_mask_audit_cost,
        model_upper_mask_audit_eager_eval,
        model_upper_mask_audit_ordered_eval,
        None::<fn(&mut ModelUpperMaskAudit)>,
        None::<
            fn(
                &mut ModelUpperMaskAudit,
                &Array1<f64>,
            ) -> Result<EfsEval, EstimationError>,
        >,
    );
    let mut config = problem.config();
    config.search_bounds_override = Some((array![5.0], array![5.0]));
    let capability = objective.capability();
    let the_plan = plan(&capability);

    let mut result = match run_outer_with_plan(
        &mut objective,
        &config,
        "model-upper-rail singleton search #2514",
        &capability,
        &the_plan,
        false,
    )
    .expect("the genuine model-upper face must screen")
    {
        PlanRunOutcome::Converged(result) => result,
        PlanRunOutcome::Exhausted(_) => {
            panic!("a derivative frozen on the genuine model upper face must screen")
        }
        PlanRunOutcome::FirstOrderFallbackRequested(request) => {
            panic!(
                "ARC singleton unexpectedly requested first-order fallback: {}",
                request.reason()
            )
        }
        PlanRunOutcome::FixedPointContinuationRequested(request) => {
            panic!(
                "ARC singleton unexpectedly requested fixed-point continuation: {}",
                request.refusal
            )
        }
        PlanRunOutcome::DominatedPlateau(dominated) => {
            panic!(
                "ARC singleton unexpectedly declined a dominated certified winner at cost {:.6e}",
                dominated.plateau.final_value
            )
        }
    };
    assert!(
        objective.state.calls.iter().any(|call| {
            call.order == OuterEvalOrder::ValueAndGradient
                && call.theta.to_bits() == 5.0_f64.to_bits()
                && call.active_model_upper
                && call.derivative.to_bits() == 0.0_f64.to_bits()
        }),
        "screening must still mask a derivative on the genuine model upper face: {:?}",
        objective.state.calls,
    );

    // The inverse stale-state discriminator: a prior model with upper=+10
    // would leave theta=+5 interior. Terminal mint must reinstall this model's
    // upper=+5 and preserve the legitimate active-upper mask.
    record_other_model_upper_bound(10.0);
    let calls_before_mint = objective.state.calls.len();
    let certificate = certify_outer_optimality_with_fidelity(
        &mut objective,
        &config,
        "model-upper-rail terminal mint #2514",
        &mut result,
        CertificationFidelity::Mint,
    )
    .expect("terminal mint must retain the genuine model-upper mask");
    assert!(certificate.certifies());
    assert_eq!(
        certificate.stationarity.raw_norm().to_bits(),
        0.0_f64.to_bits()
    );
    let mint_calls = &objective.state.calls[calls_before_mint..];
    assert!(
        mint_calls.iter().any(|call| {
            call.order == OuterEvalOrder::ValueGradientHessian
                && call.theta.to_bits() == 5.0_f64.to_bits()
                && call.active_model_upper
                && call.derivative.to_bits() == 0.0_f64.to_bits()
        }),
        "terminal mint must reinstall the current model upper face before its \
         order-four derivative evaluation: {mint_calls:?}",
    );
}

#[test]
fn custom_box_and_seed_are_intersected_with_both_objective_faces() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_bounds(array![-1_000.0], array![1_000.0])
        .with_initial_rho(array![-900.0])
        .with_max_iter(1);
    let mut objective = ReactiveDomainObjective::new(0.125, ReactiveDomainMode::FiniteAtColdSeed);
    drop(problem.run(&mut objective, "two-sided objective-domain intersection"));
    assert!(!objective.rho_value_evals.is_empty());
    assert!(
        objective
            .rho_value_evals
            .iter()
            .all(|&rho| (-2.5..=2.5).contains(&rho)),
        "configured box or seed leaked past objective domain: {:?}",
        objective.rho_value_evals
    );
    assert!(
        objective
            .rho_value_evals
            .iter()
            .any(|rho| rho.to_bits() == (-2.5_f64).to_bits()),
        "the out-of-domain initial seed must project onto the exact lower face"
    );
}

#[test]
fn reactive_domain_arrival_rejects_an_earlier_waypoint() {
    let seed = array![0.125, -0.75];
    let state = reactive_arrival_state(array![0.25, -0.75], 3.5);
    let error = reactive_arrival_postcondition(&state, &seed)
        .expect_err("an earlier continuation waypoint must not authorize arrival");
    assert!(
        error.contains("not the literal seed"),
        "unexpected error: {error}"
    );
}

#[test]
fn reactive_domain_arrival_rejects_nonfinite_literal_seed_evidence() {
    let seed = array![0.125, -0.75];
    let state = reactive_arrival_state(seed.clone(), f64::INFINITY);
    let error = reactive_arrival_postcondition(&state, &seed)
        .expect_err("undefined exact-seed evidence must not authorize arrival");
    assert!(
        error.contains("retained non-finite evidence"),
        "unexpected error: {error}"
    );
}

#[test]
fn reactive_domain_entry_leaves_finite_seed_on_zero_heavy_work_path() {
    let (result, objective) = run_reactive_domain_fixture(ReactiveDomainMode::FiniteAtColdSeed);
    let result = result.expect("a finite exact seed must optimize and certify directly");
    assert_eq!(result.rho, array![0.125]);
    assert!(
        objective.installed_scalar_states.is_empty(),
        "a finite literal seed must install no continuation scalar state"
    );
    assert_eq!(
        objective.off_seed_value_evals, 0,
        "a finite literal seed must not evaluate a heavy continuation waypoint"
    );
    assert!(objective.exact_seed_value_evals > 0);
    assert!(objective.derivative_evals > 0);
    assert!(
        objective.checkpoint_domain_open.is_none(),
        "successful path must close every waypoint transaction"
    );
}

#[test]
fn reactive_domain_entry_repairs_nonfinite_seed_from_heavy_side() {
    let (result, objective) = run_reactive_domain_fixture(ReactiveDomainMode::OpensFromHeavySide);
    let result = result.expect("the connected heavy-side branch must reach a finite exact seed");
    assert_eq!(result.rho, array![0.125]);
    assert!(
        objective
            .installed_scalar_states
            .first()
            .expect("scalar entry installation")
            .bitwise_eq(ReactiveDomainObjective::scalar_contract().entry()),
        "the first installed waypoint must be the objective-owned literal entry"
    );
    assert!(
        objective
            .installed_scalar_states
            .last()
            .expect("scalar target installation")
            .bitwise_eq(ReactiveDomainObjective::scalar_contract().target()),
        "successful arrival must install the literal scalar target"
    );
    assert!(
        objective.off_seed_value_evals > 0,
        "the initially undefined seed must activate heavy continuation work"
    );
    assert!(
        objective
            .rho_value_evals
            .iter()
            .any(|rho| rho.to_bits() == 2.5_f64.to_bits()),
        "reactive entry must evaluate the objective-owned legal upper face"
    );
    assert!(
        objective
            .rho_value_evals
            .iter()
            .all(|rho| rho.to_bits() != 30.0_f64.to_bits()),
        "the generic +30 box must not leak past an objective-domain contract"
    );
    assert!(
        objective.exact_seed_value_evals >= 2,
        "the exact seed must be probed before entry and verified after arrival"
    );
    assert!(objective.derivative_evals > 0);
    assert!(
        objective.checkpoint_domain_open.is_none(),
        "successful repaired path must close every waypoint transaction"
    );
}

#[test]
fn reactive_domain_entry_keeps_unrepairable_seed_as_typed_refusal() {
    let (result, objective) = run_reactive_domain_fixture(ReactiveDomainMode::NeverOpens);
    let error = result.expect_err("a path that never establishes finite evidence must refuse");
    assert!(
        error.to_string().contains("reactive domain entry refused"),
        "unexpected refusal: {error}"
    );
    assert!(
        !objective.installed_scalar_states.is_empty(),
        "an undefined capable seed must install the certified scalar entry"
    );
    assert_eq!(
        objective.derivative_evals, 0,
        "the outer solver must not start without finite exact-seed evidence"
    );
    assert!(
        !objective.domain_open,
        "failed entry must roll back full state"
    );
    assert!(
        objective.checkpoint_domain_open.is_none(),
        "typed refusal must not leak an active waypoint transaction"
    );
}

/// #979: the generic gradient-residue floor and a caller's strict local-minimum
/// requirement answer different questions. A floor-cleared raw negative Hessian
/// may mint for a generic objective, but must not satisfy a mode selector that
/// explicitly requires measured PSD curvature.
#[test]
fn strict_curvature_requirement_does_not_reinterpret_floor_clearance_as_psd() {
    let stationary = OuterStationarityCertificate::AnalyticGradient {
        grad_norm: 0.1,
        projected_grad_norm: 0.1,
        bound: 0.25,
        rung: CertifiedRung {
            label: "solver-band".to_string(),
            derived_standard: false,
        },
    };
    let floor_cleared = OuterCriterionCertificate {
        stationarity: stationary.clone(),
        curvature: CurvatureEvidence::Measured { psd: false },
        lambdas_railed: Vec::new(),
        railed_facts: Vec::new(),
        newton_polish: None,
        curvature_floor: Some(CurvatureFloorClearance {
            interior_min_eigenvalue: -0.05,
            gradient_floor: 0.1,
            // `-0.05 + 0.1` if every gradient component were `0.1`; the point
            // of the fixture is `cleared: true`, so the deciding eigenvalue is
            // non-negative.
            floored_min_eigenvalue: 0.05,
            measured_resolution: 0.0,
            // With no measured identity the arithmetic shift decides; the
            // fixture's deciding eigenvalue is well clear of it either way.
            decided_at_resolution: f64::EPSILON.sqrt(),
            cleared: true,
        }),
        criterion_error: None,
        value_band: None,
    };
    assert!(
        floor_cleared.certifies(),
        "control: the generic certificate deliberately admits unresolved negative curvature"
    );
    assert!(
        certificate_meets_curvature_requirement(
            &floor_cleared,
            true,
            CertificationFidelity::Screening,
        ),
        "first-order screening must retain the candidate because curvature is deliberately not spent"
    );
    assert!(
        !certificate_meets_curvature_requirement(
            &floor_cleared,
            true,
            CertificationFidelity::Mint,
        ),
        "a declared local-minimum consumer requires the raw measured PSD fact"
    );
    assert!(
        certificate_meets_curvature_requirement(
            &floor_cleared,
            false,
            CertificationFidelity::Mint,
        ),
        "generic objectives retain the gradient-floor admissibility contract"
    );

    let measured_psd = OuterCriterionCertificate {
        curvature: CurvatureEvidence::Measured { psd: true },
        newton_polish: None,
        curvature_floor: None,
        ..floor_cleared
    };
    assert!(certificate_meets_curvature_requirement(
        &measured_psd,
        true,
        CertificationFidelity::Mint,
    ));

    let unmeasured = OuterCriterionCertificate {
        stationarity: stationary,
        curvature: CurvatureEvidence::NotAvailable,
        lambdas_railed: Vec::new(),
        railed_facts: Vec::new(),
        newton_polish: None,
        curvature_floor: None,
        criterion_error: None,
        value_band: None,
    };
    assert!(
        !certificate_meets_curvature_requirement(
            &unmeasured,
            true,
            CertificationFidelity::Mint,
        ),
        "absence of a measurement is not a measured local-minimum certificate"
    );
}

#[test]
fn run_indefinite_analytic_seed_stays_on_arc_and_its_declared_curvature_is_measured() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either)
        .with_initial_rho(array![0.0])
        .with_max_iter(1);
    let mut obj = problem.build_objective(
        (),
        // Both lanes must price the SAME function. The derivative-bearing lane
        // below reports a flat criterion (cost 0, gradient 0) so that every
        // point is stationary and the refusal under test is unambiguously a
        // CURVATURE verdict; the value lane therefore has to report that same
        // flat criterion. It previously returned `theta²`, which no evaluation
        // ever consulted — until the terminal same-ρ value-agreement audit
        // started sampling the value lane, at which point the run refused for
        // `cost-only value disagrees with analytic-sample value` and this test's
        // curvature assertion could never be reached. A mock whose two lanes
        // disagree is exactly the desync the audit exists to catch, so the mock
        // is what has to give.
        |_: &mut (), _: &Array1<f64>| Ok(0.0),
        |_: &mut (), _: &Array1<f64>| {
            Ok(OuterEval {
                cost: 0.0,
                gradient: array![0.0],
                hessian: HessianValue::Dense(array![[-1.0]]),
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    // The seed is stationary (|g| = 0) and the objective DECLARES indefinite
    // analytic curvature `[[-1.0]]` — but its criterion is `cost = 0` at every
    // theta, whose second derivative is exactly ZERO. The declared Hessian is
    // therefore not the Hessian of this criterion, and since #2612 the
    // certificate checks rather than believes: it steps the criterion along the
    // reported negative eigenvector, finds no descent anywhere in the claim's
    // falsifiable range, and WITHDRAWS the curvature verdict.
    //
    // There is no saddle here; there is a mock whose two lanes describe different functions,
    // which is the same class of fixture defect the sibling bimodal objective
    // documents at length.
    //
    // What this test still pins, and what it was named for, is the PLAN: the
    // capability planner selects ARC/Analytic for a declared dense Hessian and
    // its fallback ladder has no BFGS demotion. That is now asserted directly on
    // `plan_used` rather than inferred from a refusal string (#2641: the
    // provenance field is `search_hessian_source`, i.e. SEARCH geometry, and
    // must never be read as the terminal certificate's curvature source).
    let result = problem
        .run(&mut obj, "indefinite seed geometry")
        .expect(
            "the declared curvature is not this criterion's, so the verdict is withdrawn \
             rather than minted through (#2612)",
        );
    assert_eq!(
        result.plan_used.solver,
        Solver::Arc,
        "a declared dense analytic Hessian must stay on ARC, with no lateral demote to BFGS"
    );
    assert_eq!(
        result.plan_used.hessian_source,
        HessianSource::Analytic,
        "the ARC plan must consume the analytic Hessian it was planned for"
    );
    let certificate = result
        .criterion_certificate
        .as_ref()
        .expect("a certified run carries its certificate");
    assert!(
        matches!(
            certificate.curvature,
            crate::model_types::CurvatureEvidence::CriterionContradicted
        ),
        "the criterion contradicts the declared curvature, so the verdict is withdrawn: {:?}",
        certificate.curvature
    );
    assert!(
        result
            .final_grad_norm
            .is_some_and(|value| value.abs() <= 1.0e-9),
        "the point really is stationary, which is what makes this a CURVATURE question \
         at all: {:?}",
        result.final_grad_norm
    );
}

#[test]
fn run_seed_materialization_failure_surfaces_arc_error_verbatim() {
    // An ARC primary with `(Analytic, Analytic)` capability has zero
    // degraded fallbacks. A seed-materialization failure surfaces as `Err`
    // verbatim — there is no lateral demote to BFGS+BfgsApprox that would
    // silently discard the analytic outer Hessian, and no budget retry
    // (#2817). Hence the runner returns the original Err.
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either)
        .with_initial_rho(array![0.0])
        .with_max_iter(1);
    let mut obj = problem.build_objective(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(theta[0] * theta[0]),
        |_: &mut (), _: &Array1<f64>| {
            Ok(OuterEval {
                cost: 0.0,
                gradient: array![0.0],
                hessian: HessianValue::Operator(Arc::new(FailingSeedMaterializationOperator {
                    dim: 1,
                })),
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let err = problem
        .run(&mut obj, "seed materialization failure")
        .expect_err(
            "ARC primary must surface the materialization failure verbatim — \
                 no lateral demote to BFGS+BfgsApprox",
        );
    let msg = err.to_string();
    assert!(
        msg.contains("seed materialization failed"),
        "error must propagate the underlying materialization message; got: {msg}"
    );
}

#[test]
fn run_nonconverged_arc_returns_typed_checkpoint_without_a_budget_retry() {
    // When an ARC primary exhausts its iteration budget, the runner refuses:
    // it hands the best finite checkpoint to the certificate, which returns
    // typed non-convergence carrying that rho rather than an `OuterResult` that
    // could reach fitted-model assembly. There is no budget retry (#2817), and
    // the analytic outer Hessian is kept: no lateral demote to BFGS+BfgsApprox.
    //
    // We use a quartic `cost = SCALE·(x − OFFSET)^4` from `initial_rho = [5.0]`
    // with `max_iter = 1`, which no seed can finish.
    //
    // The search runs from its one start `[5.0]`; there is no further seed to
    // fall back on. OFFSET puts the optimum at ½ so no integer start (including
    // the neutral baseline `[0.0]` a derived start would pick) is the exact
    // minimum and certifies at iteration 0; the single budgeted iteration must
    // exhaust and the runner must produce the typed checkpoint. SCALE keeps the
    // residual gradient far above the stationarity band after that iteration,
    // so the verdict cannot turn on how close the step happened to land.
    const OFFSET: f64 = 0.5;
    const SCALE: f64 = 1.0e6;
    let (_d, session) = tmp_cache_session("nonconverged-arc-cache");
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either)
        .with_initial_rho(array![5.0])
        .with_max_iter(1)
        .with_cache_session(Arc::clone(&session));
    let mut obj = problem.build_objective(
        (),
        |_: &mut (), theta: &Array1<f64>| Ok(SCALE * (theta[0] - OFFSET).powi(4)),
        |_: &mut (), theta: &Array1<f64>| {
            let d = theta[0] - OFFSET;
            Ok(OuterEval {
                cost: SCALE * d.powi(4),
                gradient: array![SCALE * 4.0 * d.powi(3)],
                hessian: HessianValue::Dense(array![[SCALE * 12.0 * d.powi(2)]]),
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let error = problem
        .run(&mut obj, "nonconverged arc should stay on arc")
        .expect_err("an exhausted ARC budget must return typed non-convergence");
    let EstimationError::RemlDidNotConverge { rho_checkpoint, .. } = error else {
        panic!("expected typed REML non-convergence, got {error}");
    };
    // The refusal must have neither reached the optimum (ρ = OFFSET, where the
    // quartic is stationary) nor stalled at a seed: ARC contracts toward OFFSET
    // but cannot arrive within the single-iter budget, so the reported ρ is
    // strictly inside the box and off the optimum.
    assert!(
        (rho_checkpoint[0] - OFFSET).abs() > 1.0e-6 && rho_checkpoint[0].abs() < 5.0,
        "the exhausted budget must have made partial progress toward the quartic \
         optimum at {OFFSET} without reaching it; got rho={:?}",
        rho_checkpoint
    );
}

// The one derived outer start: a single trajectory, the start's provenance, and
// seed projection before validation. Split out for the source-file length budget.
#[path = "run_plan_single_start_tests.rs"]
mod run_plan_single_start_tests;

// #2953: the typed refusal that reports a declined certified optimum, and the continuation
// that publishes in its place.
#[path = "run_plan_dominated_plateau_2953_tests.rs"]
mod run_plan_dominated_plateau_2953_tests;

// #2980: a plan change continues from the lowest state the attempt before it ended on.
#[path = "run_plan_ladder_continuation_2980_tests.rs"]
mod run_plan_ladder_continuation_2980_tests;

fn tmp_cache_session(label: &str) -> (tempfile::TempDir, Arc<CacheSession>) {
    let dir = tempfile::tempdir().expect("the test environment provides a writable temp dir");
    let store = gam_runtime::warm_start::WarmStartStore::open(
        dir.path().to_path_buf(),
        gam_runtime::warm_start::StoreOptions {
            size_budget_bytes: 1024 * 1024,
            ttl: std::time::Duration::from_secs(60),
        },
    )
    .expect("a fresh temp dir opens as an empty warm-start store");
    let mut fp = gam_runtime::warm_start::Fingerprinter::new();
    fp.absorb_str(b"outer-test", label);
    let key = fp.finalize();
    (dir, Arc::new(CacheSession::open(store, key)))
}

// The warm-start cache lane: checkpointing objective, iterate payload
// round-trips, cached-beta binding/seeding, cache-entry classification, and
// cached-rho resume. Split out for the source-file length budget.
#[path = "run_plan_warm_start_cache_tests.rs"]
mod run_plan_warm_start_cache_tests;

// #2334 terminal-coefficient-mode reset, and the #2357/#2155 interior and
// railed strict-saddle escape. Split out for the source-file length budget.
#[path = "run_plan_saddle_escape_tests.rs"]
mod run_plan_saddle_escape_tests;

#[path = "stratum_boundary_2939_tests.rs"]
mod stratum_boundary_2939_tests;

// #2953: an outer result's gradient is a measurement at a point; #3531: a
// second same-ρ measurement never widens the stationarity bound.
#[path = "run_plan_measurement_point_2953_tests.rs"]
mod run_plan_measurement_point_2953_tests;

// #2953: a trust-region run that stops without a convergence claim keeps the iterate it
// stopped at as a checkpoint, whichever stop it was.
#[path = "run_plan_stopped_run_2953_tests.rs"]
mod run_plan_stopped_run_2953_tests;

/// #2370: an inverted per-coordinate ρ-box (lower > upper) must surface as a
/// typed `EstimationError::InvalidInput` from the outer runner. The
/// custom-family effective-df ceiling once emitted an upper bound below
/// `rho_lower_bound`, inverting the box, and `f64::clamp(min, max)` with
/// `min > max` then panicked inside `project_to_bounds` and escaped as an opaque
/// "panicked inside Rust boundary" `GamfitError` across the FFI. The projection no
/// longer panics, so an inverted box would instead place seeds outside it; the
/// runner rejects any such box up front, before a seed is projected against it.
#[test]
fn inverted_rho_box_is_a_typed_error_not_a_clamp_panic_2370() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(array![0.0])
        // lower (-10) strictly ABOVE upper (-11.855…): the exact inversion the
        // effective-df ceiling produced for a binomial flexible_link fit.
        .with_bounds(array![-10.0], array![-11.855421824787882]);
    let mut obj = problem.build_objective(
        (),
        move |_: &mut (), rho: &Array1<f64>| Ok(0.5 * rho[0] * rho[0]),
        move |_: &mut (), rho: &Array1<f64>| {
            Ok(OuterEval {
                cost: 0.5 * rho[0] * rho[0],
                gradient: array![rho[0]],
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let err = problem
        .run(&mut obj, "inverted rho box 2370")
        .expect_err("inverted ρ-box must be rejected as a typed error, not panic");
    match err {
        EstimationError::InvalidInput(msg) => {
            assert!(
                msg.to_lowercase().contains("bound"),
                "InvalidInput should name the bound problem, got: {msg}",
            );
        }
        other => panic!("expected EstimationError::InvalidInput for an inverted box, got {other:?}"),
    }
}

/// #2370 companion: a NON-inverted but touching box (lower == upper, a pinned
/// coordinate) is legitimate and must NOT be rejected — the guard keys on strict
/// inversion only, so a genuinely pinned λ still optimizes.
#[test]
fn pinned_equal_rho_bounds_are_accepted_2370() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(array![2.0])
        .with_bounds(array![2.0], array![2.0]);
    let mut obj = problem.build_objective(
        (),
        move |_: &mut (), rho: &Array1<f64>| Ok(0.5 * rho[0] * rho[0]),
        move |_: &mut (), rho: &Array1<f64>| {
            Ok(OuterEval {
                cost: 0.5 * rho[0] * rho[0],
                gradient: array![rho[0]],
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
    );
    let result = problem
        .run(&mut obj, "pinned rho box 2370")
        .expect("a pinned (lower == upper) coordinate is a valid box");
    assert!(
        (result.rho[0] - 2.0).abs() < 1e-9,
        "pinned coordinate must stay at its bound, got {:?}",
        result.rho,
    );
}

// #2425 the certificate face is the whole theta box, and #2596 one
// stationarity standard for screening and mint. Split out for the length budget.
#[path = "run_plan_certificate_face_tests.rs"]
mod run_plan_certificate_face_tests;

// #2676: the certificate must not decide on a direction along which the
// criterion is exactly constant. Split out for the length budget.
#[path = "criterion_invariance_certificate_tests_2676.rs"]
mod criterion_invariance_certificate_tests_2676;

// The outer stationarity band: the #2613 stiff-ridge replay, the cost-stall
// window, the band anchor, and the #2458 derived standard without declared
// curvature. Split out for the source-file length budget.
#[path = "run_plan_stationarity_band_tests.rs"]
mod run_plan_stationarity_band_tests;

// The Newton-decrement standard on rounding bands where curvature is in hand,
// at 2,000 to 200,000 rows (#2954).
#[path = "newton_decrement_certificate_2954_tests.rs"]
mod newton_decrement_certificate_2954_tests;

// The dense-ARC route's online stop on the test its own certificate applies:
// the Newton decrement against the criterion's resolution, not an absolute
// gradient band 29x tighter (#2817). Split out for the source-file length
// budget.
#[path = "arc_curvature_stationary_2817_tests.rs"]
mod arc_curvature_stationary_2817_tests;

// An outer solver's `ObjectiveFailed` read against the objective error its bridge
// published: typed propagation instead of a panicking invariant (#1561). Split out
// for the source-file length budget.
#[path = "typed_objective_failure_propagation_1561_tests.rs"]
mod typed_objective_failure_propagation_1561_tests;

// The trust-region routes' cost-stall guard counts accepted iterates, not
// evaluated trials (#3017).
#[path = "arc_rejected_trials_3017_tests.rs"]
mod arc_rejected_trials_3017_tests;

// The cost-stall guard judges a decrease against the objective bands of the
// two evaluations it compares, not a relative floor (#3018).
#[path = "cost_stall_objective_band_3018_tests.rs"]
mod cost_stall_objective_band_3018_tests;

// An ARC claim on a trial above the iterate it left is declined as a
// dominated plateau (#3279).
#[path = "arc_uphill_trial_claim_3279_tests.rs"]
mod arc_uphill_trial_claim_3279_tests;

// A run whose probes are refused ends on the refused step's own linear model,
// not on a count of refusals (#3219).
#[path = "probe_refusal_derived_bound_3219_tests.rs"]
mod probe_refusal_derived_bound_3219_tests;

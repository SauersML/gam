//! #3036: a negative curvature the criterion cannot resolve at any adjudication step cannot
//! refuse the point, whatever its probes would have done.
//!
//! At a stationary point a claim `vᵀHv = λ_min < 0` predicts `V(ρ ± αv) − V(ρ) ≈ ½λ_min α²`
//! for every step `α ≤ α_max = 1` the adjudication may take. When `½|λ_min|·α_max²` does not
//! exceed the criterion's resolution, no allowed step can produce a decrease the criterion
//! represents: the claim's falsifiable range is empty. The adjudication used to probe `α_max`
//! anyway, so its verdict depended on whether two noise-level evaluations happened to succeed
//! — it "contradicted" the claim when they evaluated and declined when they failed, and the
//! declined exit refused the point on the matrix's word.
//!
//! No point is stationary to the last bit: a slope `s` left along `v` adds `s·α` to the
//! prediction, and both shares together are what the resolution is compared with.
//!
//! The criterion here is `V(θ) = ½|θ|²` and refuses to evaluate every trial off the
//! checkpoint `θ = 0`, the failure the issue measured at the probes' inner solve.

use super::*;
use ndarray::{Array1, Array2, array};

/// The issue's instance (gnomon calibrate's Gaussian location-scale unit test at 40b5044e4f):
/// `λ_min(H) = −1.294787e-6` against `objective_resolution = 1.228631e-5`, so the largest
/// step predicts `6.47e-7`, 19x under the resolution.
const UNRESOLVABLE_CURVATURE: f64 = -1.294787e-6;
const RESOLUTION: f64 = 1.228631e-5;
/// A claim the same resolution does resolve: `½·1e-4 = 5e-5 > 1.228631e-5`.
const RESOLVABLE_CURVATURE: f64 = -1.0e-4;
/// A slope that predicts less than the resolution over the largest step, one e-fold in
/// log-λ, and still does with the unresolvable curvature's `6.47e-7` added.
const UNRESOLVABLE_SLOPE: f64 = 1.0e-5;
/// A slope that is under the resolution alone, and over it with that `6.47e-7`.
const RESOLVABLE_SLOPE: f64 = 1.2e-5;

/// `V(θ) = ½|θ|²`, refusing every evaluation off the checkpoint and counting every
/// evaluation it was asked for. Along the first axis its Hessian claims `claimed` and
/// its gradient has `slope` left at the checkpoint.
#[derive(Default)]
struct RefusingCriterion {
    claimed: Option<f64>,
    slope: f64,
    evaluations: usize,
    refused_trials: usize,
}

impl RefusingCriterion {
    fn value(&mut self, theta: &Array1<f64>) -> Result<f64, EstimationError> {
        self.evaluations += 1;
        if theta.iter().any(|coordinate| *coordinate != 0.0) {
            self.refused_trials += 1;
            return Err(EstimationError::TrialPointRefused {
                reason: "the #3036 fixture's inner solve stalls at every trial".to_string(),
            });
        }
        Ok(0.5 * theta.dot(theta))
    }
}

impl OuterObjective for RefusingCriterion {
    fn capability(&self) -> OuterCapability {
        OuterCapability {
            gradient: Derivative::Analytic,
            hessian: DeclaredHessianForm::Dense,
            n_params: 2,
            psi_dim: 0,
            fixed_point_available: false,
            barrier_config: None,
            prefer_gradient_only: false,
            disable_fixed_point: true,
        }
    }
    fn eval_cost(&mut self, theta: &Array1<f64>) -> Result<f64, EstimationError> {
        self.value(theta)
    }
    fn eval(&mut self, theta: &Array1<f64>) -> Result<OuterEval, EstimationError> {
        Ok(OuterEval {
            cost: self.value(theta)?,
            gradient: array![theta[0] + self.slope, theta[1]],
            hessian: self.claimed.map_or(HessianValue::Unavailable, |claimed| {
                HessianValue::Dense(array![[claimed, 0.0], [0.0, 1.0]])
            }),
            inner_beta_hint: None,
        })
    }
    fn eval_with_order(
        &mut self,
        theta: &Array1<f64>,
        order: OuterEvalOrder,
    ) -> Result<OuterEval, EstimationError> {
        let full = self.eval(theta)?;
        Ok(match order {
            OuterEvalOrder::Value => OuterEval {
                cost: full.cost,
                gradient: Array1::<f64>::zeros(theta.len()),
                hessian: HessianValue::Unavailable,
                inner_beta_hint: None,
            },
            OuterEvalOrder::ValueAndGradient | OuterEvalOrder::ValueGradientHessian => full,
        })
    }
    fn reset(&mut self) {
        // A pure function of theta: no warm state to re-baseline.
    }
    fn seed_inner_state(&mut self, beta: &Array1<f64>) -> Result<SeedOutcome, EstimationError> {
        if beta.iter().any(|value| !value.is_finite()) {
            return Err(EstimationError::RemlOptimizationFailed(
                "the #3036 fixture was offered a non-finite inner seed".to_string(),
            ));
        }
        Ok(SeedOutcome::NoSlot)
    }
}

/// Adjudicate a claimed curvature `lambda_min` along the first axis at the checkpoint
/// `θ = 0`, with the objective's slope along it.
fn adjudicate(objective: &mut RefusingCriterion, lambda_min: f64) -> SaddleAdjudication {
    let theta = Array1::<f64>::zeros(2);
    let gradient = array![objective.slope, 0.0];
    let claimed: Array2<f64> = array![[lambda_min, 0.0], [0.0, 1.0]];
    let bounds = (array![-30.0, -30.0], array![30.0, 30.0]);
    adjudicate_negative_curvature(
        objective,
        &theta,
        &gradient,
        &claimed,
        &[],
        None,
        0.0,
        RESOLUTION,
        &bounds,
        "#3036 refusing criterion",
    )
}

/// The issue's instance: the claim is unresolvable, so the adjudication says so before any
/// trial. Before the repair it probed `α = 1` in both signs, both evaluations failed, and it
/// declined, which left the refusal standing on the matrix's word.
#[test]
fn an_unresolvable_claim_is_decided_with_no_trial_evaluated_3036() {
    let mut objective = RefusingCriterion::default();
    let verdict = adjudicate(&mut objective, UNRESOLVABLE_CURVATURE);
    let SaddleAdjudication::Unresolvable {
        lambda_min,
        predicted_at_largest,
        objective_resolution,
    } = verdict
    else {
        panic!(
            "a claim whose largest step predicts 6.47e-7 against a resolution of 1.23e-5 is \
             unresolvable whatever its probes do: {verdict:?} after {} refused trial(s)",
            objective.refused_trials
        );
    };
    // λ_min comes back from the symmetric eigensolve, within its normwise backward error
    // `p·ε·‖H‖₂` (Weyl) of the claimed entry; here `p = 2` and `‖H‖₂ = 1`.
    assert!(
        (lambda_min - UNRESOLVABLE_CURVATURE).abs() <= 2.0 * f64::EPSILON,
        "λ_min {lambda_min:e} must be the claimed {UNRESOLVABLE_CURVATURE:e}"
    );
    assert_eq!(objective_resolution, RESOLUTION);
    assert!(predicted_at_largest < objective_resolution);
    assert_eq!(
        objective.evaluations, 0,
        "resolvability is decided before any trial, so nothing may be evaluated"
    );
}

/// Nothing is tried for such a claim, so nothing has to be restored either: the certificate
/// takes as many evaluations as at the same point without a negative curvature.
#[test]
fn an_unresolvable_claim_costs_the_certificate_no_evaluation_3036() {
    let evaluations = |claimed: f64| {
        let mut objective = RefusingCriterion {
            claimed: Some(claimed),
            ..RefusingCriterion::default()
        };
        let audited = audit_stationary_point(&mut objective, Array1::zeros(2), 1000, 10, "#3036")
            .expect("the point is stationary and the claim cannot refuse it");
        let certificate = audited.criterion_certificate.expect("a certified point has one");
        (certificate.curvature, objective.evaluations)
    };
    let (withdrawn, with_claim) = evaluations(UNRESOLVABLE_CURVATURE);
    assert_eq!(withdrawn, CurvatureEvidence::CriterionUnresolvable);
    let (measured, without_claim) = evaluations(-UNRESOLVABLE_CURVATURE);
    assert_eq!(measured, CurvatureEvidence::Measured { psd: true });
    assert_eq!(with_claim, without_claim);
}

/// What is left of the gradient counts towards the claim's prediction. Neither the slope nor
/// the curvature alone predicts a decrease the criterion resolves; together they can, and
/// then the claim has to be tried.
#[test]
fn the_slope_along_a_claim_counts_towards_its_prediction_3036() {
    let verdict_at = |slope: f64| {
        let mut objective = RefusingCriterion { slope, ..RefusingCriterion::default() };
        let verdict = adjudicate(&mut objective, UNRESOLVABLE_CURVATURE);
        (verdict, objective.refused_trials)
    };
    let by_curvature = 0.5 * UNRESOLVABLE_CURVATURE.abs();
    // Either sign of the slope falls to one side.
    for slope in [UNRESOLVABLE_SLOPE, -UNRESOLVABLE_SLOPE] {
        let (verdict, trials) = verdict_at(slope);
        let SaddleAdjudication::Unresolvable { predicted_at_largest, .. } = verdict else {
            panic!("1.06e-5 is under the resolution of 1.23e-5: {verdict:?}");
        };
        assert_eq!(trials, 0);
        assert!(
            (predicted_at_largest - (slope.abs() + by_curvature)).abs() <= 2.0 * f64::EPSILON,
            "the prediction {predicted_at_largest:e} must hold both shares"
        );
    }
    assert!(RESOLVABLE_SLOPE < RESOLUTION && by_curvature < RESOLUTION);
    let (verdict, trials) = verdict_at(RESOLVABLE_SLOPE);
    assert!(trials > 0, "a prediction of 1.26e-5 must be tried: {verdict:?}");
    assert!(matches!(verdict, SaddleAdjudication::Declined(_)), "{verdict:?}");
}

/// The error a certificate states after it withdrew a claim covers the whole decrease the
/// model predicts along it, not only the curvature's share.
#[test]
fn the_stated_error_of_a_withdrawn_claim_covers_its_slope_3036() {
    let slope = 0.1 * UNRESOLVABLE_SLOPE;
    let mut objective = RefusingCriterion {
        claimed: Some(UNRESOLVABLE_CURVATURE),
        slope,
        ..RefusingCriterion::default()
    };
    let audited = audit_stationary_point(&mut objective, Array1::zeros(2), 1000, 10, "#3036")
        .expect("the slope is under the gradient's tolerance and the claim cannot refuse");
    let certificate = audited.criterion_certificate.expect("a certified point has one");
    assert_eq!(certificate.curvature, CurvatureEvidence::CriterionUnresolvable);
    let stated = certificate.criterion_error.expect("the withdrawal bounds it").decrease_left;
    let predicted = slope + 0.5 * UNRESOLVABLE_CURVATURE.abs();
    assert!(
        stated + 2.0 * f64::EPSILON >= predicted,
        "the certificate states {stated:e} where the model predicts {predicted:e}"
    );
}

/// The rule decides only resolvability. A resolvable claim whose trials cannot be evaluated
/// has not been adjudicated, and it still declines.
#[test]
fn a_resolvable_claim_whose_trials_all_fail_still_declines_3036() {
    let mut objective = RefusingCriterion::default();
    let verdict = adjudicate(&mut objective, RESOLVABLE_CURVATURE);
    let refused = objective.refused_trials;
    assert!(refused > 0, "the resolvable claim must have been probed");
    let SaddleAdjudication::Declined(reason) = verdict else {
        panic!("a resolvable claim with no evaluable trial must decline: {verdict:?}");
    };
    assert!(
        reason.contains(&format!("eval_failed={refused}, non_finite=0")),
        "the declined exit must count every refused trial: {reason}"
    );
}

/// The certificate records an unresolvable claim as admissible evidence that publishes as
/// `null`, meets a caller's measured-PSD requirement as a contradicted claim does, and never
/// presents as a measured verdict.
#[test]
fn an_unresolvable_certificate_is_admissible_and_publishes_null_3036() {
    let certificate = crate::model_types::OuterCriterionCertificate {
        stationarity: crate::model_types::OuterStationarityCertificate::AnalyticGradient {
            grad_norm: 6.902e-5,
            projected_grad_norm: 6.902e-5,
            bound: 1.229e-3,
            rung: crate::model_types::CertifiedRung {
                label: "solver-band".to_string(),
                derived_standard: false,
            },
        },
        curvature: CurvatureEvidence::CriterionUnresolvable,
        lambdas_railed: Vec::new(),
        railed_facts: Vec::new(),
        newton_polish: None,
        curvature_floor: None,
        criterion_error: None,
        value_band: None,
    };
    assert_eq!(certificate.hessian_psd(), None);
    assert_eq!(
        certificate.curvature_verdict(),
        crate::model_types::CurvatureAdmissibility::Admissible
    );
    assert!(certificate.curvature_not_refused());
    assert!(certificate.certifies(), "{:?}", certificate.refusal());
    assert!(certificate_meets_curvature_requirement(
        &certificate,
        true,
        CertificationFidelity::Mint,
    ));
    assert!(CurvatureEvidence::CriterionUnresolvable.withdrawn_by_criterion());
    assert!(CurvatureEvidence::CriterionContradicted.withdrawn_by_criterion());
    assert!(!CurvatureEvidence::Measured { psd: false }.withdrawn_by_criterion());
    let published = serde_json::to_value(&certificate).expect("certificate serializes");
    assert_eq!(
        published.get("hessian_psd"),
        Some(&serde_json::Value::Null),
        "the payload's `hessian_psd` domain is unchanged: {published}"
    );
}

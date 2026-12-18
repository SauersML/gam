#![cfg(test)]
//! The Jeffreys prior is armed on evidence only (gam#979, gam#2994, gam#2995): a clean fit is the
//! unarmed one, and a refusal with typed evidence refits once under the prior.

use super::*;
use crate::test_support::{
    exact_newton_block, label_layout, outerobjectivegradienthessian_labeled,
};
use gam_solve::model_types::UnifiedFitResult;
use ndarray::array;

/// A one-coefficient quartic likelihood with an arming switch.
#[derive(Clone)]
struct ArmableQuarticFamily {
    linear: f64,
    curvature: f64,
    armed: bool,
    /// Whether the family refuses the modes it is asked about as not identified, and those modes.
    refuses: bool,
    asked: std::sync::Arc<std::sync::Mutex<Vec<f64>>>,
}

impl JeffreysArming for ArmableQuarticFamily {
    fn with_jeffreys_armed(
        &self,
        evidence: Option<&gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    ) -> Self {
        Self {
            armed: evidence.is_some(),
            ..self.clone()
        }
    }
}

impl CustomFamily for ArmableQuarticFamily {
    /// The fixture's blocks are penalized, and the prior is what the test reads.
    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(Array2::eye(1)))
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        self.armed
    }

    fn coefficient_mode_refusal(
        &self,
        specs: &[ParameterBlockSpec],
        states: &[ParameterBlockState],
        log_likelihood: f64,
        block_penalties: Option<&[f64]>,
        s_lambdas: &[Array2<f64>],
    ) -> Result<Option<CoefficientModeRefusal>, String> {
        assert_eq!((specs.len(), s_lambdas.len()), (1, 1), "the quartic family has one block");
        assert!(log_likelihood.is_finite());
        assert!(matches!(block_penalties, Some([share]) if *share > 0.0));
        self.asked.lock().expect("the list of modes").push(states[0].beta[0]);
        Ok(self.refuses.then(|| CoefficientModeRefusal::NotIdentified {
            reason: "a lower limit at infinity".to_string(),
        }))
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = block_states[0].beta[0];
        Ok(FamilyEvaluation {
            log_likelihood: self.linear * beta
                - 0.5 * beta * beta
                - self.curvature * beta.powi(4) / 12.0,
            blockworking_sets: vec![exact_newton_block(
                array![self.linear - beta - self.curvature * beta.powi(3) / 3.0],
                array![[1.0 + self.curvature * beta * beta]],
            )],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let beta = block_states[0].beta[0];
        Ok(Some(array![[1.0 + self.curvature * beta * beta]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let beta = block_states[0].beta[0];
        Ok(Some(array![[2.0 * self.curvature * beta * d_beta_flat[0]]]))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert!(
            block_states[0].beta.iter().all(|value| value.is_finite()),
            "the quartic second directional derivative owes a finite mode"
        );
        Ok(Some(array![[2.0 * self.curvature * u[0] * v[0]]]))
    }
}

fn quartic_family() -> ArmableQuarticFamily {
    ArmableQuarticFamily {
        linear: 3.0,
        curvature: 0.5,
        armed: true,
        refuses: false,
        asked: Default::default(),
    }
}

fn quartic_specs() -> Vec<ParameterBlockSpec> {
    vec![ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(array![[1.0]])],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.75]),
        ..gam_problem::test_support::spec_from_dense("quartic", array![[1.0]])
    }]
}

fn quartic_options() -> BlockwiseFitOptions {
    BlockwiseFitOptions {
        inner_tol: 1e-11,
        ..BlockwiseFitOptions::default()
    }
}

fn saddle_evidence() -> gam_problem::jeffreys_arming::JeffreysArmingEvidence {
    gam_problem::jeffreys_arming::JeffreysArmingEvidence::StrictSaddle {
        stationarity_residual: 0.0,
    }
}

#[test]
fn a_clean_fit_through_the_arming_lifecycle_is_the_unarmed_fit_979() {
    let family = quartic_family();
    let specs = quartic_specs();
    let options = quartic_options();

    let lifecycle = fit_custom_family_arming_on_evidence(&family, &specs, &options)
        .expect("the clean quartic fit must certify through the arming lifecycle");
    let plain = fit_custom_family(&family.with_jeffreys_armed(None), &specs, &options)
        .expect("the unarmed quartic fit must certify");

    let layout = label_layout(&specs);
    let value_at = |member: &ArmableQuarticFamily| {
        outerobjectivegradienthessian_labeled(
            member,
            &specs,
            &options,
            &layout,
            &array![0.0],
            None,
            &gam_problem::RhoPrior::Flat,
            EvalMode::ValueOnly,
        )
        .expect("the quartic outer value must evaluate")
        .objective
    };
    let unarmed_value = value_at(&family.with_jeffreys_armed(None));
    let armed_value = value_at(&family.with_jeffreys_armed(Some(&saddle_evidence())));
    assert!(
        lifecycle.artifacts.jeffreys_arming_evidence.is_none(),
        "a clean fit must publish no arming evidence"
    );
    assert_eq!(
        lifecycle.blocks[0].beta[0].to_bits(),
        plain.blocks[0].beta[0].to_bits(),
        "a clean fit through the lifecycle must be the unarmed member's fit, bit for bit"
    );
    assert_eq!(
        lifecycle.penalized_objective().map(f64::to_bits),
        plain.penalized_objective().map(f64::to_bits),
        "a clean fit through the lifecycle must price the unarmed objective, bit for bit"
    );
    // An armed fit could not pass the equalities above by accident.
    assert!(
        (armed_value - unarmed_value).abs() > 1e-6 * (1.0 + unarmed_value.abs()),
        "the armed member must price a measurably different objective: armed {armed_value:e}, \
         unarmed {unarmed_value:e}"
    );
}

/// gam#3003: the not-identified certificate judges the mode the fit publishes and no mode the
/// search passes on its way there, and its refusal ends the fit with its own type.
#[test]
fn only_the_fitted_mode_is_judged_not_identified_3003() {
    let member = quartic_family().with_jeffreys_armed(None);
    let fit = fit_custom_family(&member, &quartic_specs(), &quartic_options())
        .expect("the unarmed quartic fit must certify");
    assert!(fit.outer_iterations > 0, "the search has to move for this test to say anything");
    assert_eq!(*member.asked.lock().expect("the list of modes"), [fit.blocks[0].beta[0]]);

    let refusing = ArmableQuarticFamily {
        refuses: true,
        ..quartic_family().with_jeffreys_armed(None)
    };
    let refusal = fit_custom_family(&refusing, &quartic_specs(), &quartic_options())
        .expect_err("a fitted mode that is not identified must not be published");
    assert!(matches!(refusal, CustomFamilyError::ModeNotIdentified { .. }), "{refusal}");
}

/// A refusal with evidence refits the armed member once, from no certified mode, and the refit
/// publishes the evidence. A refusal without evidence and a refusal of the armed refit reach the
/// caller unchanged (gam#2995).
#[test]
fn a_refusal_arms_one_refit_on_its_evidence_2995() {
    let refused = || Err::<UnifiedFitResult, String>("the unarmed route refused".to_string());
    let family = quartic_family();
    let specs = quartic_specs();
    let options = quartic_options();
    let unarmed = fit_custom_family(&family.with_jeffreys_armed(None), &specs, &options)
        .expect("the unarmed quartic fit must certify");
    let refit = arm_on_evidence(
        refused(),
        |fit| fit,
        |_| Some(saddle_evidence()),
        |evidence, certified| {
            assert_eq!(evidence, &saddle_evidence(), "the refit must receive the evidence");
            assert!(certified.is_none(), "a refusal leaves no certified mode to start from");
            fit_custom_family(&family.with_jeffreys_armed(Some(evidence)), &specs, &options)
                .map_err(|error| error.to_string())
        },
    )
    .expect("the armed quartic refit must certify");
    assert_eq!(refit.artifacts.jeffreys_arming_evidence, Some(saddle_evidence()));
    let (armed, unarmed) = (refit.blocks[0].beta[0], unarmed.blocks[0].beta[0]);
    assert!(
        (armed - unarmed).abs() > 1e-8,
        "the refit must solve the armed objective: armed {armed}, unarmed {unarmed}"
    );

    for (evidence, reaches_the_caller) in [
        (None, "the unarmed route refused"),
        (Some(saddle_evidence()), "the armed route refused"),
    ] {
        let outcome = arm_on_evidence(
            refused(),
            |fit| fit,
            |_| evidence,
            |_, _| Err("the armed route refused".to_string()),
        );
        assert_eq!(outcome.err().as_deref(), Some(reaches_the_caller));
    }
}

/// A fit that stopped on a likelihood ray has no mode for its refit to start from.
#[test]
fn a_point_on_a_likelihood_ray_starts_no_refit() {
    let member = quartic_family().with_jeffreys_armed(None);
    let mut unarmed = fit_custom_family(&member, &quartic_specs(), &quartic_options())
        .expect("the unarmed quartic fit must certify");
    unarmed.artifacts.improper_penalty_null_posterior = Some(
        gam_problem::jeffreys_arming::JeffreysArmingEvidence::ImproperPenaltyNullPosterior {
            unreached_dim: 1,
            information_min: 0.0,
            information_floor: 1e-12,
        },
    );
    let outcome = arm_on_evidence(
        Ok(unarmed),
        |fit| fit,
        |_: &String| None,
        |_, certified| {
            assert!(certified.is_none(), "the refit was given a point on the ray");
            Err("the armed route was asked".to_string())
        },
    );
    assert_eq!(outcome.err().as_deref(), Some("the armed route was asked"));
}

/// Two coupled quartic coefficients, one block each, so the solve takes the joint path. The
/// family has no contracted-trace completion hook: its armed Jeffreys completion is assembled
/// from the second directional information derivative.
#[derive(Clone)]
struct CoupledQuarticPairFamily {
    linear: [f64; 2],
    curvature: f64,
    coupling: f64,
}

impl CoupledQuarticPairFamily {
    fn beta(block_states: &[ParameterBlockState]) -> [f64; 2] {
        [block_states[0].beta[0], block_states[1].beta[0]]
    }

    fn joint_hessian(&self, beta: [f64; 2]) -> Array2<f64> {
        array![
            [1.0 + self.curvature * beta[0] * beta[0], -self.coupling],
            [-self.coupling, 1.0 + self.curvature * beta[1] * beta[1]],
        ]
    }
}

impl CustomFamily for CoupledQuarticPairFamily {
    /// The fixture's blocks are penalized, and the prior is what the test reads.
    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(Array2::eye(2)))
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = Self::beta(block_states);
        let quartic = |j: usize| {
            self.linear[j] * beta[j] - 0.5 * beta[j] * beta[j] - self.curvature * beta[j].powi(4) / 12.0
        };
        let working_set = |j: usize| exact_newton_block(
            array![
                self.linear[j] - beta[j] - self.curvature * beta[j].powi(3) / 3.0
                    + self.coupling * beta[1 - j]
            ],
            array![[1.0 + self.curvature * beta[j] * beta[j]]],
        );
        Ok(FamilyEvaluation {
            log_likelihood: quartic(0) + quartic(1) + self.coupling * beta[0] * beta[1],
            blockworking_sets: vec![working_set(0), working_set(1)],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.joint_hessian(Self::beta(block_states))))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let beta = Self::beta(block_states);
        let c = 2.0 * self.curvature;
        Ok(Some(array![
            [c * beta[0] * d_beta_flat[0], 0.0],
            [0.0, c * beta[1] * d_beta_flat[1]],
        ]))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_betav_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert!(
            Self::beta(block_states).iter().all(|value| value.is_finite()),
            "the coupled quartic second directional derivative owes a finite mode"
        );
        let c = 2.0 * self.curvature;
        Ok(Some(array![
            [c * d_beta_u_flat[0] * d_betav_flat[0], 0.0],
            [0.0, c * d_beta_u_flat[1] * d_betav_flat[1]],
        ]))
    }
}

/// #3444: the armed outer gradient of a family without a contracted-trace completion is the
/// derivative of its value. The mode is stationary for the objective with `Φ` in it, so its
/// response is solved on `H + S_λ + H_Φ + completion`. Without the completion the gap is 1e-3 to
/// 6e-3. The central difference itself is good to about 1e-7.
#[test]
fn armed_outer_gradient_without_a_contracted_completion_is_the_value_derivative_3444() {
    let family = CoupledQuarticPairFamily {
        linear: [3.0, 2.0],
        curvature: 0.5,
        coupling: 0.3,
    };
    let block = |name: &str| ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(array![[1.0]])],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.75]),
        ..gam_problem::test_support::spec_from_dense(name, array![[1.0]])
    };
    let specs = vec![block("first"), block("second")];
    let options = quartic_options();
    let layout = label_layout(&specs);
    let evaluate = |rho: &Array1<f64>, mode: EvalMode| {
        outerobjectivegradienthessian_labeled(
            &family,
            &specs,
            &options,
            &layout,
            rho,
            None,
            &gam_problem::RhoPrior::Flat,
            mode,
        )
        .expect("the armed coupled quartic outer criterion must evaluate")
    };
    let h = 1e-4;
    for point in [[0.0, 0.0], [1.0, 1.0], [-1.2, 0.0], [0.0, -1.2]] {
        let rho = array![point[0], point[1]];
        let analytic = evaluate(&rho, EvalMode::ValueAndGradient).gradient;
        for axis in 0..2 {
            let mut plus = rho.clone();
            plus[axis] += h;
            let mut minus = rho.clone();
            minus[axis] -= h;
            let central = (evaluate(&plus, EvalMode::ValueOnly).objective
                - evaluate(&minus, EvalMode::ValueOnly).objective)
                / (2.0 * h);
            let gap = (analytic[axis] - central).abs();
            assert!(
                gap <= 1e-6 * (1.0 + central.abs()),
                "armed outer gradient at rho={point:?}, axis {axis}: analytic {} vs central \
                 difference {central} (gap {gap:e})",
                analytic[axis]
            );
        }
    }
}

/// `y = 1(x > 0)` under a logit, for rows one unit apart around zero, with the prior armed.
#[derive(Clone)]
struct SeparatedLogit {
    design: Array2<f64>,
}

impl SeparatedLogit {
    fn of(rows: usize) -> Self {
        let first = 0.5 - rows as f64 / 2.0;
        let entry = |(row, column)| if column == 0 { 1.0 } else { first + row as f64 };
        Self { design: Array2::from_shape_fn((rows, 2), entry) }
    }

    /// `Σ_i w(η_i)·Π_d (x_iᵀd)·x_i x_iᵀ`.
    fn weighted(
        &self,
        states: &[ParameterBlockState],
        directions: &[&Array1<f64>],
        weight: fn(f64) -> f64,
    ) -> Result<Option<Array2<f64>>, String> {
        let mut rows = self.design.clone();
        for (mut row, &eta) in rows.rows_mut().into_iter().zip(&states[0].eta) {
            let along: f64 = directions.iter().map(|direction| row.dot(*direction)).product();
            row *= weight(eta) * along;
        }
        Ok(Some(self.design.t().dot(&rows)))
    }
}

/// `p(1 − p)` at the predictor `eta`.
fn logit_weight(eta: f64) -> f64 {
    let odds = (-eta.abs()).exp();
    odds / (1.0 + odds).powi(2)
}

impl CustomFamily for SeparatedLogit {
    fn joint_jeffreys_term_required(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let mut log_likelihood = 0.0;
        let mut score = Array1::<f64>::zeros(2);
        for (row, &eta) in self.design.rows().into_iter().zip(&states[0].eta) {
            let side = row[1].signum();
            let miss = -side * eta;
            log_likelihood -= miss.max(0.0) + (-miss.abs()).exp().ln_1p();
            score.scaled_add(side / (1.0 + (-miss).exp()), &row);
        }
        let hessian = self.weighted(states, &[], logit_weight)?.expect("a Hessian");
        Ok(FamilyEvaluation {
            log_likelihood,
            blockworking_sets: vec![exact_newton_block(score, hessian)],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        self.weighted(states, &[], logit_weight)
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.weighted(states, &[direction], |eta| -logit_weight(eta) * (0.5 * eta).tanh())
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        left: &Array1<f64>,
        right: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.weighted(states, &[left, right], |eta| {
            let weight = logit_weight(eta);
            weight * (1.0 - 6.0 * weight)
        })
    }
}

/// Only the rows beside the threshold say how steep the slope is, so more rows farther out don't
/// change it. In a continuum of rows the loss is `π²/(6b)` and the prior costs `2·ln b`, less a
/// little as the intercept keeps 1.2 observations: `b = 0.85`. With a prior that levels off above
/// the slope's information `39/n²` the mode runs on, up to 3.3.
#[test]
fn the_slope_of_separated_rows_does_not_depend_on_their_number() {
    let slope = |rows: usize| {
        let family = SeparatedLogit::of(rows);
        let spec =
            gam_problem::test_support::spec_from_dense("logit", family.design.clone());
        let options = quartic_options();
        let mode = inner_blockwise_fit(&family, &[spec], &[Array1::zeros(0)], &options, None)
            .expect("a solve");
        assert!(mode.converged, "{rows} rows: {:?}", mode.terminal_convergence_state);
        mode.block_states[0].beta[1]
    };
    let slopes = [100, 1_000, 10_000].map(slope);
    assert!((0.8..0.95).contains(&slopes[2]), "{slopes:?}");
    for slope in slopes {
        assert!((slope / slopes[2] - 1.0).abs() < 1e-3, "{slopes:?}");
    }
}

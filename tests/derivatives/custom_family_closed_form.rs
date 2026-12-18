//! The custom-family outer objective `−ℓ + ½βᵀSβ + ½(log|H| − log|S|₊)` and its gradient against
//! a closed form, at one coefficient and at 512.
//!
//! In gam#1395 the term `½ log|H|` had collapsed: at `ψ = −2` without a penalty the objective came
//! out as 1.0044, where `¼ψ² + ½ ln 2 = 1.3466`.

use gam::custom_family::{
    BlockWorkingSet, BlockwiseFitOptions, CustomFamily, FamilyEvaluation, ParameterBlockSpec,
    ParameterBlockState, PenaltyMatrix,
};
use gam::families::custom_family::{
    CustomFamilyBlockPsiDerivative, CustomFamilyHyperLayout, EvalMode,
    evaluate_custom_family_joint_hyper,
};
use gam::matrix::SymmetricMatrix;
use gam_problem::{
    DriftDerivResult, ExactNewtonJointPsiSecondOrderTerms, ExactNewtonJointPsiTerms,
    ExactNewtonJointPsiWorkspace,
};
use gam_problem::test_support::spec_from_dense;
use ndarray::{Array1, Array2, array};
use num_dual::{DualNum, first_derivative};
use std::sync::Arc;

/// `−ℓ = Σᵢ (βᵢ − tᵢ − ψ)² + ¼ψ²`, whose Hessian is `2·I`.
#[derive(Clone)]
struct Quadratic {
    targets: Array1<f64>,
    psi: f64,
}

impl Quadratic {
    fn residual(&self, states: &[ParameterBlockState]) -> Array1<f64> {
        &states[0].beta - &self.targets - self.psi
    }
}

impl CustomFamily for Quadratic {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let residual = self.residual(states);
        Ok(FamilyEvaluation {
            log_likelihood: -residual.dot(&residual) - 0.25 * self.psi * self.psi,
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: -2.0 * &residual,
                hessian: SymmetricMatrix::Dense(2.0 * Array2::<f64>::eye(residual.len())),
            }],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(2.0 * Array2::<f64>::eye(states[0].beta.len())))
    }

    fn exact_newton_joint_psi_workspace(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        layout: &CustomFamilyHyperLayout,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        assert_eq!((specs.len(), layout.len()), (1, 1));
        let residual = self.residual(states);
        Ok(Some(Arc::new(Shift {
            slope: -2.0 * residual.sum() + 0.5 * self.psi,
            width: residual.len(),
        })))
    }
}

/// `ψ` moves every residual by minus itself.
struct Shift {
    slope: f64,
    width: usize,
}

impl ExactNewtonJointPsiWorkspace for Shift {
    fn first_order_terms(&self, psi: usize) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        assert_eq!(psi, 0);
        Ok(Some(ExactNewtonJointPsiTerms {
            objective_psi: self.slope,
            score_psi: Array1::from_elem(self.width, -2.0),
            ..ExactNewtonJointPsiTerms::zeros(self.width)
        }))
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        Err(format!("the gradient asked for the pair ({psi_i}, {psi_j})"))
    }

    fn hessian_directional_derivative(
        &self,
        psi: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        Err(format!("the gradient asked for the drift of {psi} along {direction}"))
    }
}

/// With `λ = eᵖ` and `S = λI` the mode is `β̂ᵢ = 2aᵢ/(2 + λ)` for `aᵢ = tᵢ + ψ`, where the
/// penalized deviance is `aᵢ²·λ/(2 + λ)`.
fn penalized_criterion<D: DualNum<f64> + Copy>(rho: D, psi: D, targets: &Array1<f64>) -> D {
    let lambda = rho.exp();
    let squares = targets.iter().fold(D::from(0.0), |sum, &target| {
        let centre = psi + target;
        sum + centre * centre
    });
    squares * lambda / (lambda + 2.0)
        + psi * psi * 0.25
        + ((lambda + 2.0).ln() - rho) * (0.5 * targets.len() as f64)
}

/// The objective and its gradient in `(ρ, ψ)`, or in `ψ` alone without a penalty.
fn evaluated(family: &Quadratic, rho: Option<f64>) -> (f64, Array1<f64>) {
    let width = family.targets.len();
    let mut spec = spec_from_dense("quadratic", Array2::eye(width));
    if rho.is_some() {
        spec.penalties = vec![PenaltyMatrix::Dense(Array2::eye(width))];
        spec.nullspace_dims = vec![0];
        spec.initial_log_lambdas = array![0.0];
    }
    let still = CustomFamilyBlockPsiDerivative::default();
    let layout = CustomFamilyHyperLayout::new(vec![vec![still]], Vec::new(), array![family.psi])
        .expect("one design axis");
    let result = evaluate_custom_family_joint_hyper(
        family,
        &[spec],
        &BlockwiseFitOptions { compute_covariance: false, ..BlockwiseFitOptions::default() },
        &rho.into_iter().collect(),
        &layout,
        None,
        EvalMode::ValueAndGradient,
    )
    .expect("the criterion is priced");
    assert!(result.inner_converged);
    (result.objective, result.gradient)
}

fn assert_close(what: &str, value: f64, expected: f64) {
    // Rounding of a sum over 512 coefficients; a lost log-determinant moves it by `½ ln 2` each.
    let tolerance = 1e-10 * (1.0 + expected.abs());
    assert!((value - expected).abs() < tolerance, "{what}: {value} against {expected}");
}

#[test]
fn a_penalized_criterion_and_its_gradient_match_the_closed_form_1395() {
    for width in [1, 512] {
        let targets = Array1::from_shape_fn(width, |i| 1.4 + 0.013 * i as f64);
        for (rho, psi) in [(-1.7, 0.0), (-0.8, -2.0), (0.0, 0.5), (0.9, -0.7), (1.8, 1.6)] {
            let family = Quadratic { targets: targets.clone(), psi };
            let (objective, gradient) = evaluated(&family, Some(rho));
            let (value, by_rho) =
                first_derivative(|rho| penalized_criterion(rho, psi.into(), &targets), rho);
            let (_, by_psi) =
                first_derivative(|psi| penalized_criterion(rho.into(), psi, &targets), psi);
            let at = format!("p={width}, rho={rho}, psi={psi}");
            assert_close(&format!("{at}, objective"), objective, value);
            assert_eq!(gradient.len(), 2);
            assert_close(&format!("{at}, d/drho"), gradient[0], by_rho);
            assert_close(&format!("{at}, d/dpsi"), gradient[1], by_psi);
        }
    }
}

#[test]
fn an_unpenalized_criterion_keeps_the_whole_log_determinant_1395() {
    for psi in [-2.0, -0.7, 0.0, 0.5, 1.6] {
        let family = Quadratic { targets: array![0.0], psi };
        let (objective, gradient) = evaluated(&family, None);
        let expected = 0.25 * psi * psi + 0.5 * std::f64::consts::LN_2;
        assert_close(&format!("psi={psi}, objective"), objective, expected);
        assert_eq!(gradient.len(), 1);
        assert_close(&format!("psi={psi}, d/dpsi"), gradient[0], 0.5 * psi);
    }
}

//! The outer criterion of small custom families, with its gradient and Hessian,
//! against closed forms differentiated exactly with dual numbers.

use gam::custom_family::{
    BlockWorkingSet, BlockwiseFitOptions, CustomFamily, FamilyEvaluation, ParameterBlockSpec,
    ParameterBlockState, PenaltyMatrix,
};
use gam::families::custom_family::{
    CustomFamilyBlockPsiDerivative, CustomFamilyHyperLayout, CustomFamilyJointHyperResult,
    EvalMode, ExactNewtonOuterObjective, evaluate_custom_family_joint_hyper,
};
use gam::matrix::SymmetricMatrix;
use gam::pirls::{ConstraintSet, LinearInequalityConstraints};
use gam_problem::ExactNewtonJointPsiTerms;
use ndarray::{Array1, Array2, array};
use num_dual::{DualNum, first_derivative, second_derivative};

type Matrix = Result<Option<Array2<f64>>, String>;

const GRADIENT: EvalMode = EvalMode::ValueAndGradient;

/// A block with an identity design, and an identity penalty if `penalized`.
fn block(name: &str, width: usize, penalized: bool, start: f64) -> ParameterBlockSpec {
    let identity = Array2::<f64>::eye(width);
    let penalties = usize::from(penalized);
    ParameterBlockSpec {
        name: name.to_string(),
        design: identity.clone().into(),
        offset: Array1::zeros(width),
        penalties: vec![PenaltyMatrix::Dense(identity); penalties],
        nullspace_dims: vec![0; penalties],
        initial_log_lambdas: Array1::zeros(penalties),
        initial_beta: Some(Array1::from_elem(width, start)),
        ..ParameterBlockSpec::defaults()
    }
}

fn evaluate<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    rho: &[f64],
    psi_axis: Option<(CustomFamilyBlockPsiDerivative, f64)>,
    inner_tol: f64,
    mode: EvalMode,
) -> CustomFamilyJointHyperResult {
    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        compute_covariance: false,
        ridge_floor: 1e-12,
        inner_tol,
        ..BlockwiseFitOptions::default()
    };
    let (axes, values) = match psi_axis {
        Some((derivative, value)) => (vec![vec![derivative]], array![value]),
        None => (vec![Vec::new(); specs.len()], Array1::zeros(0)),
    };
    let layout = CustomFamilyHyperLayout::new(axes, Vec::new(), values).expect("hyper layout");
    let rho = Array1::from(rho.to_vec());
    let result =
        evaluate_custom_family_joint_hyper(family, specs, &options, &rho, &layout, None, mode)
            .expect("outer evaluation");
    assert!(result.inner_converged, "the gradient is only defined at a converged mode");
    result
}

/// Hold the value and the single gradient entry to `exact`, relative to its size
/// or absolutely below one.
fn assert_value_and_gradient(
    result: &CustomFamilyJointHyperResult,
    exact: (f64, f64),
    tolerance: (f64, f64),
    case: &str,
) {
    assert_eq!(result.gradient.len(), 1);
    for (what, actual, exact, tolerance) in [
        ("value", result.objective, exact.0, tolerance.0),
        ("gradient", result.gradient[0], exact.1, tolerance.1),
    ] {
        assert!(
            (actual - exact).abs() <= tolerance * exact.abs().max(1.0),
            "{case}: outer {what} {actual:.16e}, exact {exact:.16e}"
        );
    }
}

/// `½(η - c)² + ¼aη⁴ + ½dβ₂²` with `η = β₁ + β₂`: two blocks with a coupled,
/// moving Hessian. The ridge penalty is on `β₁`.
#[derive(Clone)]
struct CoupledQuartic {
    center: f64,
    quartic: f64,
    ridge: f64,
}

const COUPLED: CoupledQuartic = CoupledQuartic { center: 0.7, quartic: 0.18, ridge: 1.4 };

impl CoupledQuartic {
    fn blocks() -> [ParameterBlockSpec; 2] {
        [block("shape", 1, true, 0.0), block("aux", 1, false, 0.0)]
    }

    fn curvature(&self, states: &[ParameterBlockState]) -> f64 {
        1.0 + 3.0 * self.quartic * (states[0].beta[0] + states[1].beta[0]).powi(2)
    }

    /// The Laplace criterion at `λ = exp(rho)`, with the mode solved by Newton.
    fn criterion<D: DualNum<f64> + Copy>(&self, rho: D) -> D {
        let (c, a, d) = (self.center, self.quartic, self.ridge);
        let lambda = rho.exp();
        let coupling = lambda * d / (lambda + d);
        let mut eta = (coupling + 1.0).recip() * c;
        for _ in 0..20 {
            let slope = eta - c + eta * eta * eta * a + coupling * eta;
            eta -= slope / (eta * eta * (3.0 * a) + coupling + 1.0);
        }
        let beta1 = eta * d / (lambda + d);
        let beta2 = eta * lambda / (lambda + d);
        let loss = (eta - c) * (eta - c) * 0.5
            + eta * eta * eta * eta * (0.25 * a)
            + beta2 * beta2 * (0.5 * d);
        let curvature = eta * eta * (3.0 * a) + 1.0;
        let determinant = (curvature + lambda) * (curvature + d) - curvature * curvature;
        loss + lambda * beta1 * beta1 * 0.5 + determinant.ln() * 0.5 - rho * 0.5
    }
}

impl CustomFamily for CoupledQuartic {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta2 = states[1].beta[0];
        let eta = states[0].beta[0] + beta2;
        let common = (eta - self.center) + self.quartic * eta.powi(3);
        let curvature = self.curvature(states);
        let working_set = |slope: f64, curvature: f64| BlockWorkingSet::ExactNewton {
            gradient: array![-slope],
            hessian: SymmetricMatrix::Dense(array![[curvature]]),
        };
        Ok(FamilyEvaluation {
            log_likelihood: -(0.5 * (eta - self.center).powi(2)
                + 0.25 * self.quartic * eta.powi(4)
                + 0.5 * self.ridge * beta2.powi(2)),
            blockworking_sets: vec![
                working_set(common, curvature),
                working_set(common + self.ridge * beta2, curvature + self.ridge),
            ],
        })
    }

    fn exact_newton_joint_hessian(&self, states: &[ParameterBlockState]) -> Matrix {
        let curvature = self.curvature(states);
        Ok(Some(array![[curvature, curvature], [curvature, curvature + self.ridge]]))
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        block: usize,
        direction: &Array1<f64>,
    ) -> Matrix {
        assert!(block < 2);
        let eta = states[0].beta[0] + states[1].beta[0];
        Ok(Some(array![[6.0 * self.quartic * eta * direction[0]]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Matrix {
        let eta = states[0].beta[0] + states[1].beta[0];
        Ok(Some(Array2::from_elem((2, 2), 6.0 * self.quartic * eta * direction.sum())))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        first: &Array1<f64>,
        second: &Array1<f64>,
    ) -> Matrix {
        assert_eq!(states.len(), 2);
        Ok(Some(Array2::from_elem((2, 2), 6.0 * self.quartic * first.sum() * second.sum())))
    }
}

/// A loose inner tolerance must not leak into the outer gradient: the formula
/// holds only where both blocks are stationary together.
#[test]
fn coupled_blocks_gradient_matches_autodiff_at_any_inner_tolerance() {
    for inner_tol in [1e-6, 1e-3] {
        for rho in [-1.2, -0.4, 0.0, 0.6, 1.1] {
            let specs = CoupledQuartic::blocks();
            let result = evaluate(&COUPLED, &specs, &[rho], None, inner_tol, GRADIENT);
            let exact = first_derivative(|rho| COUPLED.criterion(rho), rho);
            let case = format!("rho={rho} inner_tol={inner_tol}");
            assert_value_and_gradient(&result, exact, (5e-10, 5e-10), &case);
        }
    }
}

#[test]
fn coupled_blocks_hessian_matches_autodiff() {
    for rho in [-0.9, -0.15, 0.75] {
        let mode = EvalMode::ValueGradientHessian;
        let result = evaluate(&COUPLED, &CoupledQuartic::blocks(), &[rho], None, 1e-6, mode);
        let hessian = result.outer_hessian.materialize_dense().expect("dense outer Hessian");
        let actual = hessian.expect("analytic outer Hessian")[[0, 0]];
        let (_, _, exact) = second_derivative(|rho| COUPLED.criterion(rho), rho);
        assert!(
            (actual - exact).abs() <= 1e-7,
            "rho={rho}: outer Hessian {actual:.12e}, exact {exact:.12e}"
        );
    }
}

/// `½|β - target|²` with a diagonal penalty of the given strengths.
#[derive(Clone)]
struct PenalizedQuadratic {
    target: [f64; 4],
    strengths: [f64; 4],
}

impl PenalizedQuadratic {
    fn criterion<D: DualNum<f64> + Copy>(&self, rho: D) -> D {
        let mut total = D::from(0.0);
        for (target, strength) in self.target.into_iter().zip(self.strengths) {
            let pull = rho.exp() * strength;
            let curvature = pull + 1.0;
            total += pull / curvature * (0.5 * target * target);
            total += (curvature.ln() - pull.ln()) * 0.5;
        }
        total
    }
}

impl CustomFamily for PenalizedQuadratic {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let residual = &states[0].beta - &Array1::from(self.target.to_vec());
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * residual.dot(&residual),
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: -residual,
                hessian: SymmetricMatrix::Dense(Array2::eye(4)),
            }],
        })
    }

    fn exact_newton_joint_hessian(&self, states: &[ParameterBlockState]) -> Matrix {
        Ok(Some(Array2::eye(states[0].beta.len())))
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        block: usize,
        direction: &Array1<f64>,
    ) -> Matrix {
        assert_eq!(states[block].beta.len(), direction.len());
        Ok(Some(Array2::zeros((4, 4))))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Matrix {
        self.exact_newton_hessian_directional_derivative(states, 0, direction)
    }
}

/// Well separated and near-equal penalty eigenvalues, from a small `λ` to one that
/// dominates the likelihood.
#[test]
fn penalized_quadratic_gradient_matches_autodiff() {
    for strengths in [[1.0, 2.0, 3.0, 4.0], [2.0, 2.0 + 1e-7, 5.0, 6.0]] {
        let family = PenalizedQuadratic { target: [0.5, -0.3, 0.8, 0.1], strengths };
        let diagonal = Array2::from_diag(&Array1::from(strengths.to_vec()));
        let mut spec = block("quadratic", 4, true, 0.0);
        spec.penalties = vec![PenaltyMatrix::Dense(diagonal)];
        for rho in [-0.8, 0.0, 0.4, 0.7, 1.5, 4.0, 6.0, 8.0] {
            let specs = std::slice::from_ref(&spec);
            let result = evaluate(&family, specs, &[rho], None, 1e-10, GRADIENT);
            let exact = first_derivative(|rho| family.criterion(rho), rho);
            let case = format!("rho={rho} strengths={strengths:?}");
            assert_value_and_gradient(&result, exact, (5e-10, 5e-10), &case);
        }
    }
}

/// `½(β - target)²` with `β >= lower`, where the bound is active at the mode.
#[derive(Clone)]
struct LowerBounded {
    target: f64,
    lower: f64,
}

impl LowerBounded {
    /// The criterion with the mode at the bound (#2765). There the penalized loss
    /// has slope `g` and curvature `H`, so the feasible Laplace mass is the full
    /// one times `exp(g²/2H) Φ(-g/√H)`.
    fn criterion<D: DualNum<f64> + Copy>(&self, rho: D) -> D {
        let (beta, residual) = (self.lower, self.lower - self.target);
        let lambda = rho.exp();
        let slope = lambda * beta + residual;
        let curvature = lambda + 1.0;
        // erf by its Maclaurin series. The argument stays below 1.2, where forty
        // terms leave less than 1e-41.
        let x = slope / (curvature * 2.0).sqrt();
        let (mut erf, mut power) = (D::from(0.0), x * std::f64::consts::FRAC_2_SQRT_PI);
        for n in 0..40_i32 {
            erf += power / f64::from(2 * n + 1);
            power *= x * x / -f64::from(n + 1);
        }
        let mass = slope * slope / (curvature * 2.0) + ((-erf + 1.0) * 0.5).ln();
        lambda * (0.5 * beta * beta) + 0.5 * residual * residual + curvature.ln() * 0.5
            - rho * 0.5
            - mass
    }
}

impl CustomFamily for LowerBounded {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let residual = states[0].beta[0] - self.target;
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * residual * residual,
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: array![-residual],
                hessian: SymmetricMatrix::Dense(array![[1.0]]),
            }],
        })
    }

    fn exact_newton_joint_hessian(&self, states: &[ParameterBlockState]) -> Matrix {
        Ok(Some(Array2::eye(states[0].beta.len())))
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        block: usize,
        direction: &Array1<f64>,
    ) -> Matrix {
        assert_eq!(states[block].beta.len(), direction.len());
        Ok(Some(array![[0.0]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Matrix {
        self.exact_newton_hessian_directional_derivative(states, 0, direction)
    }

    fn block_linear_constraints(
        &self,
        states: &[ParameterBlockState],
        block: usize,
        spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        assert_eq!((states.len(), block, spec.name.as_str()), (1, 0, "bounded"));
        Ok(Some(ConstraintSet::Dense(LinearInequalityConstraints {
            a: array![[1.0]],
            b: array![self.lower],
        })))
    }
}

#[test]
fn active_bound_gradient_matches_autodiff() {
    let family = LowerBounded { target: -0.4, lower: 0.6 };
    for rho in [-1.4, -0.5, 0.0, 0.8, 1.6] {
        let specs = [block("bounded", 1, true, family.lower)];
        let result = evaluate(&family, &specs, &[rho], None, 1e-6, GRADIENT);
        let exact = first_derivative(|rho| family.criterion(rho), rho);
        assert_value_and_gradient(&result, exact, (5e-10, 5e-10), &format!("rho={rho}"));
    }
}

/// `|β - targets|² + ¼ψ²` under the strict pseudo-Laplace criterion. Its Hessian
/// is `2I`, so `½ log|H|` is known exactly. That term once collapsed from
/// `½ ln 2` to 0.0044 (#1395).
#[derive(Clone)]
struct PseudoLaplace {
    targets: Array1<f64>,
    psi: f64,
}

impl PseudoLaplace {
    fn criterion<D: DualNum<f64> + Copy>(&self, rho: D) -> D {
        let lambda = rho.exp();
        let curvature = lambda + 2.0;
        let mut total = curvature.ln() * (0.5 * self.targets.len() as f64);
        for &target in &self.targets {
            let beta = curvature.recip() * (2.0 * target);
            total += (beta - target) * (beta - target) + lambda * beta * beta * 0.5;
        }
        total
    }
}

impl CustomFamily for PseudoLaplace {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let residual = &states[0].beta - &self.targets;
        Ok(FamilyEvaluation {
            log_likelihood: -residual.dot(&residual) - 0.25 * self.psi * self.psi,
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                hessian: SymmetricMatrix::Dense(Array2::eye(residual.len()) * 2.0),
                gradient: residual * -2.0,
            }],
        })
    }

    fn exact_newton_outerobjective(&self) -> ExactNewtonOuterObjective {
        ExactNewtonOuterObjective::StrictPseudoLaplace
    }

    fn exact_newton_joint_hessian(&self, states: &[ParameterBlockState]) -> Matrix {
        Ok(Some(Array2::eye(states[0].beta.len()) * 2.0))
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        block: usize,
        direction: &Array1<f64>,
    ) -> Matrix {
        assert_eq!(states[block].beta.len(), direction.len());
        Ok(Some(Array2::zeros((direction.len(), direction.len()))))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Matrix {
        self.exact_newton_hessian_directional_derivative(states, 0, direction)
    }

    /// `ψ` is also the target of the single coefficient.
    fn exact_newton_joint_psi_terms(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        layout: &CustomFamilyHyperLayout,
        axis: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        assert_eq!((states.len(), specs.len(), layout.block_count(), axis), (1, 1, 1, 0));
        Ok(Some(ExactNewtonJointPsiTerms {
            objective_psi: -2.0 * (states[0].beta[0] - self.psi) + 0.5 * self.psi,
            score_psi: array![0.0],
            hessian_psi: array![[0.0]],
            hessian_psi_operator: None,
        }))
    }
}

/// The wide case takes the dense route, where the trace term is O(p).
#[test]
fn pseudo_laplace_rho_gradient_matches_autodiff_1395() {
    let wide = Array1::from_shape_fn(512, |i| 0.5 + 0.013 * i as f64);
    for (targets, tolerance) in [(array![1.4], (2e-12, 5e-10)), (wide, (1e-9, 1e-9))] {
        let specs = [block("ridge", targets.len(), true, 0.0)];
        let family = PseudoLaplace { targets, psi: 0.0 };
        for rho in [-1.7, -0.8, 0.0, 0.9, 1.8] {
            let result = evaluate(&family, &specs, &[rho], None, 1e-6, GRADIENT);
            let exact = first_derivative(|rho| family.criterion(rho), rho);
            let case = format!("rho={rho} width={}", family.targets.len());
            assert_value_and_gradient(&result, exact, tolerance, &case);
        }
    }
}

/// Without a penalty the criterion is `¼ψ² + ½ ln 2`.
#[test]
fn pseudo_laplace_psi_gradient_matches_closed_form_1395() {
    for psi in [-2.0, -0.7, 0.0, 0.5, 1.6] {
        let family = PseudoLaplace { targets: array![psi], psi };
        let still = Array2::zeros((1, 1));
        let axis = CustomFamilyBlockPsiDerivative::new(
            Some(0),
            still.clone(),
            still,
            Some(Vec::new()),
            None,
            None,
            None,
        );
        let specs = [block("free", 1, false, 0.0)];
        let result = evaluate(&family, &specs, &[], Some((axis, psi)), 1e-6, GRADIENT);
        let exact = (0.25 * psi * psi + 0.5 * std::f64::consts::LN_2, 0.5 * psi);
        assert_value_and_gradient(&result, exact, (2e-12, 5e-10), &format!("psi={psi}"));
    }
}

#![cfg(test)]
//! Unit tests for the custom-family blockwise carrier. Declared from `mod.rs`
//! as `#[cfg(test)] mod tests;`; reaches the FD helper via `super::test_support`.

use super::*;
use crate::test_support::{
    certified_mode, exact_newton_block, label_layout, outerobjectivegradienthessian_labeled,
    penalized_coefficient,
};
use gam_linalg::matrix::{FiniteSignedWeightsView, SymmetricMatrix};
use gam_problem::test_support::spec_from_dense;

/// The ψ coordinates of `family` on the workspace given, with its Jeffreys term where it has
/// one, and their callbacks with `second_order`.
fn psi_coordinates<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    layout: CustomFamilyHyperLayout,
    likelihood: Arc<dyn ExactNewtonJointPsiWorkspace>,
    second_order: bool,
) -> Result<ExtCoordBundle, CustomFamilyError> {
    let jeffreys = OuterJeffreys::at(family, states, specs)?
        .map(|jeffreys| jeffreys.calculus);
    let unpenalized =
        BlockPenaltyRoots::new(specs, &vec![Array1::zeros(0); specs.len()], None)?;
    PsiCalculus::with_workspace(
        family,
        states,
        specs,
        &Arc::new(layout),
        &unpenalized,
        Some(likelihood),
        jeffreys.as_ref(),
        false,
        second_order,
    )
}

pub(crate) fn test_design_hyper_layout(
    design_derivative_blocks: Vec<Vec<CustomFamilyBlockPsiDerivative>>,
) -> CustomFamilyHyperLayout {
    let axis_count: usize = design_derivative_blocks.iter().map(Vec::len).sum();
    CustomFamilyHyperLayout::new(
        design_derivative_blocks,
        Vec::new(),
        Array1::zeros(axis_count),
    )
    .expect("test design-hyper layout must satisfy the typed axis contract")
}

// Precondition guards shared by the mock `CustomFamily` /
// `ExactNewtonJoint*Workspace` implementations below.
//
// A mock hook usually returns a canned answer that does not depend on the
// geometry it is handed. It still owes the caller the trait's stated
// precondition: the solver must pass self-consistent specs, finite block
// states, and probe directions that span the space the answer claims to
// describe. Checking that at the hook boundary is what turns a canned answer
// into a contract observation -- if a solver change starts feeding these hooks
// malformed geometry, the failure surfaces here instead of being absorbed by a
// constant.

/// The specs a family hook receives must be mutually consistent (unique block
/// names, matching offset/design dimensions, paired stacked design/offset).
pub(crate) fn assert_specs_consistent(specs: &[ParameterBlockSpec], context: &str) {
    if let Err(reason) = validate_blockspec_consistency(specs) {
        panic!("{context}: inconsistent parameter block specs: {reason}");
    }
}

/// The block states a family hook receives must carry a finite coefficient
/// vector and a finite linear predictor for every block.
pub(crate) fn assert_states_finite(block_states: &[ParameterBlockState], context: &str) {
    for (block_idx, state) in block_states.iter().enumerate() {
        assert!(
            state.beta.iter().all(|value| value.is_finite()),
            "{context}: block {block_idx} coefficients must be finite"
        );
        assert!(
            state.eta.iter().all(|value| value.is_finite()),
            "{context}: block {block_idx} linear predictor must be finite"
        );
    }
}

/// Both of the above, for a hook that receives states and specs.
pub(crate) fn assert_hook_inputs(
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    context: &str,
) {
    assert_states_finite(block_states, context);
    assert_specs_consistent(specs, context);
}

/// The evaluation of a constant likelihood, for a fixture that pins another hook.
pub(crate) fn flat_evaluation(block_states: &[ParameterBlockState]) -> FamilyEvaluation {
    FamilyEvaluation {
        log_likelihood: 0.0,
        blockworking_sets: block_states
            .iter()
            .map(|state| BlockWorkingSet::Diagonal {
                working_response: Array1::zeros(state.eta.len()),
                working_weights: Array1::ones(state.eta.len()),
            })
            .collect(),
    }
}

/// A directional-derivative probe must be a finite direction; a NaN direction
/// would make any curvature answer built from it vacuously "correct".
pub(crate) fn assert_direction_finite(direction: &Array1<f64>, context: &str) {
    assert!(
        direction.iter().all(|value| value.is_finite()),
        "{context}: probe direction must be finite"
    );
}

/// A joint coefficient curvature spans every block's coefficients, so its
/// order must equal the total coefficient count of the states it is evaluated
/// at.
pub(crate) fn assert_joint_dim(block_states: &[ParameterBlockState], order: usize, context: &str) {
    assert_states_finite(block_states, context);
    let total: usize = block_states.iter().map(|state| state.beta.len()).sum();
    assert_eq!(
        total, order,
        "{context}: joint curvature of order {order} does not span the {total} coefficients it \
         was evaluated at"
    );
}

/// A joint directional derivative is contracted against a direction in the
/// same flat coefficient space as the joint curvature itself.
pub(crate) fn assert_joint_direction(
    block_states: &[ParameterBlockState],
    d_beta_flat: &Array1<f64>,
    context: &str,
) {
    assert_direction_finite(d_beta_flat, context);
    assert_joint_dim(block_states, d_beta_flat.len(), context);
}

/// A psi index handed to a hyper-derivative hook must name an axis of the
/// layout the same call carries.
pub(crate) fn assert_psi_axis_in_layout(
    hyper_layout: &CustomFamilyHyperLayout,
    psi_index: usize,
    context: &str,
) {
    assert!(
        hyper_layout.axis(psi_index).is_some(),
        "{context}: psi index {psi_index} is outside the {}-axis hyper layout",
        hyper_layout.len()
    );
}

/// The inequality face `aβ ≥ b` a family returns for `block_idx`. It lives in that
/// block's coefficient coordinates: it must be as wide as the block's design, as tall
/// as its own right-hand side, and it describes the face at the current mode,
/// which must therefore be finite.
pub(crate) fn block_face(
    block_states: &[ParameterBlockState],
    block_idx: usize,
    block_spec: &ParameterBlockSpec,
    a: Array2<f64>,
    b: Array1<f64>,
) -> Result<Option<ConstraintSet>, String> {
    assert!(
        !block_spec.name.is_empty(),
        "block {block_idx} constraint face: the block must be named"
    );
    assert_states_finite(block_states, "block linear constraints");
    assert_eq!(
        a.nrows(),
        b.len(),
        "block {block_idx} constraint rows and bound length must agree"
    );
    assert_eq!(
        a.ncols(),
        block_spec.design.ncols(),
        "block {block_idx} constraint face must live in that block's coefficient coordinates"
    );
    Ok(Some(ConstraintSet::Dense(LinearInequalityConstraints { a, b })))
}

use approx::assert_relative_eq;
use gam_linalg::matrix::DesignMatrix;
use ndarray::{Array1, Array2, array};

/// Intercept and slope at six points of [-1, 1] under one ridge, at log strength and start 0.
fn penalized_line(name: &str) -> ParameterBlockSpec {
    let design = Array2::from_shape_fn((6, 2), |(row, column)| {
        if column == 0 { 1.0 } else { 0.4 * row as f64 - 1.0 }
    });
    ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(2))],
        nullspace_dims: vec![0],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(Array1::zeros(2)),
        ..spec_from_dense(name, design)
    }
}

/// `ℓ(β) = −½(β − c)ᵀH(β − c)` over blocks of any widths, with every coefficient at or above
/// `lower` where there is one. The family may be wrong about itself: it reports `score` times its
/// score and `model` times its curvature.
#[derive(Clone)]
struct Quadratic {
    center: Array1<f64>,
    curvature: Array2<f64>,
    lower: Option<f64>,
    score: f64,
    model: f64,
}

impl Quadratic {
    fn new(center: Array1<f64>, curvature: Array2<f64>) -> Self {
        Self { center, curvature, lower: None, score: 1.0, model: 1.0 }
    }
}

impl CustomFamily for Quadratic {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta: Array1<f64> = states.iter().flat_map(|state| state.beta.to_vec()).collect();
        let gap = &self.center - &beta;
        let score = self.curvature.dot(&gap);
        let mut end = 0;
        let blockworking_sets = states
            .iter()
            .map(|state| {
                let start = end;
                end += state.beta.len();
                exact_newton_block(
                    &score.slice(s![start..end]) * self.score,
                    &self.curvature.slice(s![start..end, start..end]) * self.model,
                )
            })
            .collect();
        Ok(FamilyEvaluation { log_likelihood: -0.5 * gap.dot(&score), blockworking_sets })
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_dim(states, self.center.len(), "the quadratic's Hessian");
        Ok(Some(&self.curvature * self.model))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_direction(states, direction, "the quadratic's drift");
        Ok(Some(Array2::zeros(self.curvature.dim())))
    }

    fn block_linear_constraints(
        &self,
        states: &[ParameterBlockState],
        block: usize,
        spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        let Some(lower) = self.lower else {
            return Ok(None);
        };
        let width = spec.design.ncols();
        block_face(states, block, spec, Array2::eye(width), Array1::from_elem(width, lower))
    }
}

/// A block of `start.len()` coefficients with an identity design and no penalty.
fn free_block(name: &str, start: Array1<f64>) -> ParameterBlockSpec {
    let design = Array2::eye(start.len());
    ParameterBlockSpec { initial_beta: Some(start), ..spec_from_dense(name, design) }
}

/// `F = ½d² + ½(2d²/t² − 1)y² + ½y⁴` with `d = x − t`. From the origin one Newton step lands on the
/// saddle `(t, 0)`, between the modes at `y = ±1/√2`.
#[derive(Clone)]
struct SaddleOnTheWay {
    t: f64,
    lower: Option<f64>,
}

impl SaddleOnTheWay {
    fn specs() -> Vec<ParameterBlockSpec> {
        ["x", "y"].map(|name| free_block(name, array![0.0])).into()
    }

    /// `d`, `y` and `2/t²`.
    fn at(&self, states: &[ParameterBlockState]) -> [f64; 3] {
        assert_joint_dim(states, 2, "the saddle");
        [states[0].beta[0] - self.t, states[1].beta[0], 2.0 / (self.t * self.t)]
    }
}

impl CustomFamily for SaddleOnTheWay {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let [d, y, c] = self.at(states);
        let shape = c * d * d - 1.0;
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * (d * d + shape * y * y + y.powi(4)),
            blockworking_sets: vec![
                exact_newton_block(array![-d * (1.0 + c * y * y)], array![[1.0 + c * y * y]]),
                exact_newton_block(
                    array![-(shape * y + 2.0 * y.powi(3))],
                    array![[shape + 6.0 * y * y]],
                ),
            ],
        })
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let [d, y, c] = self.at(states);
        let across = 2.0 * c * d * y;
        let corner = c * d * d - 1.0 + 6.0 * y * y;
        Ok(Some(array![[1.0 + c * y * y, across], [across, corner]]))
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_direction(states, direction, "the saddle's drift");
        let ([d, y, c], dx, dy) = (self.at(states), direction[0], direction[1]);
        let across = 2.0 * c * (dx * y + d * dy);
        let corner = 2.0 * c * d * dx + 12.0 * y * dy;
        Ok(Some(array![[2.0 * c * y * dy, across], [across, corner]]))
    }

    fn block_linear_constraints(
        &self,
        states: &[ParameterBlockState],
        block: usize,
        spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        match self.lower {
            Some(lower) => block_face(states, block, spec, array![[1.0]], array![lower]),
            None => Ok(None),
        }
    }
}

/// The derivatives of a likelihood whose curvature does not move with `β`, as a provider that
/// supplies none.
fn curvature_without_drift() -> JointDerivProvider {
    JointDerivProvider {
        compute_dh: Arc::new(|_: &Array1<f64>| Ok(None)),
        compute_dh_many: None,
        compute_d2h: Arc::new(|_: &Array1<f64>, _: &Array1<f64>| Ok(None)),
        compute_d2h_many: None,
        second_correction_traces: None,
        stationarity: None,
    }
}

/// `H + S_λ` as its parts, for a diagonal `S_λ`.
fn penalized(h: &Array2<f64>, penalty: &Array2<f64>) -> PenalizedCurvature {
    assert_eq!(Array2::from_diag(&penalty.diag()), *penalty, "a diagonal penalty");
    PenalizedCurvature::new(h.clone(), Array2::from_diag(&penalty.diag().mapv(f64::sqrt)))
}

#[test]
pub(crate) fn joint_penalty_subspace_trace_matches_projected_logdet_derivative() {
    let penalty = array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    let h = array![[4.0, 0.2, 7.0], [0.2, 9.0, -3.0], [7.0, -3.0, 30.0]];
    // `∂Sλ/∂ρ` is supported on range(Sλ) (here the leading 2×2 block, the
    // positive-eigenvalue subspace of `S`). Since #901 the kernel is the
    // full spectral `M⁺`, whose trace differentiates `log|H+Sλ|₊` exactly
    // for EVERY drift; a range(Sλ)-supported drift exercises the same
    // contract the production `∂Sλ/∂ρ` does (and is where the old
    // range(Sλ)-block kernel and `M⁺` agree, so this pin is stable
    // across the kernel generalization).
    let drift = array![[0.7, -0.4, 0.0], [-0.4, 1.3, 0.0], [0.0, 0.0, 0.0]];

    let determinant = |h: Array2<f64>| {
        projected_log_determinant(&penalized(&h, &penalty), &penalty, None)
            .expect("projection builds")
            .expect("rank-deficient penalty still has an identified subspace")
    };
    let (logdet, kernel) = determinant(h.clone());
    // Kernel basis = kept eigenvectors of M = H + Sλ (full rank 3 here),
    // NOT the rank-2 range(Sλ) basis of the pre-#901 reduced kernel.
    assert_eq!(kernel.u_s.ncols(), 3);
    // logdet is the FULL identifiable-subspace `log|H + Sλ|₊`. Here H + Sλ
    // is full rank (3), so this is the ordinary log-det of
    //   M = [[5, 0.2, 7], [0.2, 11, -3], [7, -3, 30]],  det(M) = 1056.4.
    let m = array![[5.0, 0.2, 7.0], [0.2, 11.0, -3.0], [7.0, -3.0, 30.0]];
    let (m_evals, _) = m.eigh(faer::Side::Lower).expect("M eigendecomposition");
    let expected_logdet: f64 = m_evals.iter().map(|&v| v.ln()).sum();
    assert_relative_eq!(logdet, expected_logdet, epsilon = 1e-10);

    let analytic = kernel.trace_projected_logdet(&drift);
    let eps = 1.0e-6;
    let (logdet_plus, _) = determinant(&h + &(&drift * eps));
    let (logdet_minus, _) = determinant(&h - &(&drift * eps));
    let finite_difference = (logdet_plus - logdet_minus) / (2.0 * eps);

    assert_relative_eq!(
        analytic,
        finite_difference,
        epsilon = 1e-8,
        max_relative = 1e-8
    );
}

#[test]
pub(crate) fn joint_penalty_subspace_refuses_an_indefinite_laplace_precision_3303() {
    // #3303: at the survival location-scale link-wiggle modes `M = H + S_λ` had
    // exactly `rank(S_λ)` positive eigenvalues beside `−4.577` and `−2.217`, and
    // the penalty floor kept the positive ones and dropped the negative ones
    // without a word, pricing `log|M₊|` in place of `log|M|`. Here `S_λ` has rank
    // 3 and `M = diag(4, 3, −4.577, 0)`: two resolved positive eigenvalues, one
    // material negative one, one structural zero. No Laplace approximation exists
    // at this saddle, so the criterion refuses the trial point by name.
    let penalty = array![
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0]
    ];
    let h = array![
        [3.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, -5.577, 0.0],
        [0.0, 0.0, 0.0, 0.0]
    ];
    let err = projected_log_determinant(&penalized(&h, &penalty), &penalty, None)
        .expect_err("an indefinite Laplace precision has no Laplace criterion");
    assert!(
        err.is_trial_point_infeasible(),
        "a saddle at one trial point is rho-local, got {err}"
    );
    let message = err.to_string();
    assert!(
        message.contains("indefinite") && message.contains("-4.577"),
        "the refusal must name the material negative eigenvalue, got {message}"
    );

    // A negative eigenvalue inside the rounding band `p·ε·‖M‖₂` is not resolved
    // from zero, so its sign is no measurement and the kept set stands.
    let band = 4.0 * f64::EPSILON * 4.0;
    let kept = laplace_precision_kept_eigenpairs(&[4.0, 3.0, 2.0, -0.5 * band], 3)
        .expect("a within-band negative eigenvalue is roundoff, not a saddle");
    assert_eq!(kept, vec![0, 1, 2]);
    assert!(laplace_precision_kept_eigenpairs(&[4.0, 3.0, 2.0, -2.0 * band], 3).is_err());
}

#[test]
pub(crate) fn joint_penalty_subspace_logdet_keeps_the_identified_rank_2901() {
    // #2901 V22: the criterion keeps standard REML's identified rank. The stiff
    // curvature `1e17` puts the rounding band `p·ε·‖M‖₂` at `88.8`, so `1e3` is
    // resolved and `0.5` and `0.25` are not. `S_λ` has rank 3 and `M ⪰ S_λ`, so
    // `M`'s top three eigenvalues count: `0.5` is kept and `0.25` is not. The band
    // alone keeps two; the rules this replaced keep four (a Cholesky-certified
    // positive-definite `M`) or one (the cutoff `100·p·ε·max σ = 8.9e3`).
    let penalty = array![
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.0]
    ];
    let h = array![
        [1.0e17, 0.0, 0.0, 0.0],
        [0.0, 999.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.25]
    ];
    let precision = &h + &penalty;
    let (eigenvalues, _) = precision.eigh(faer::Side::Lower).expect("M eigendecomposition");
    let eigenvalues = eigenvalues.as_slice().expect("contiguous eigenvalues");
    assert_eq!(DenseSpectralOperator::identified_rank(eigenvalues, 0), 2);
    assert_eq!(
        penalty_rank_at_rounding_band(&penalty).expect("penalty rank"),
        3
    );
    assert_eq!(
        laplace_precision_kept_eigenpairs(eigenvalues, 3)
            .expect("a positive semidefinite precision has a Laplace kept set")
            .len(),
        3
    );
    // That band is the rounding of the sum. The stiff curvature lies along a coefficient of its
    // own, so the factor of the parts resolves all four directions and none is dropped.
    let (logdet, kernel) = projected_log_determinant(&penalized(&h, &penalty), &penalty, None)
        .expect("projection builds")
        .expect("a penalized precision has a kernel");
    assert_eq!(kernel.u_s.ncols(), 4);
    let expected = 1.0e17_f64.ln() + 1.0e3_f64.ln() + 0.5_f64.ln() + 0.25_f64.ln();
    assert_relative_eq!(logdet, expected, epsilon = 1e-10);
    // A direction neither the data nor the penalty reach has no factor and is dropped.
    let h = array![[2.0, 0.0, 2.0], [0.0, 3.0, 0.0], [2.0, 0.0, 2.0]];
    let penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let (logdet, kernel) = projected_log_determinant(&penalized(&h, &penalty), &penalty, None)
        .expect("projection builds")
        .expect("a penalized precision has a kernel");
    assert_eq!((kernel.u_s.ncols(), kernel.dropped_basis.ncols()), (2, 1));
    assert_relative_eq!(logdet, 2.0 * 4.0_f64.ln(), epsilon = 1e-13);
}

/// A penalty of strength `e³¹` along no axis leaves the projected determinant exact, in the full
/// space and on a face: `|C + λvvᵀ| = 5 + 1.4·λ` for `C = [2 1; 1 3]` and `v = (0.6, 0.8)`. The
/// sum loses 3e-3 of the soft direction there, which moved `log|H|` by as much (#3209).
#[test]
fn a_projected_log_determinant_is_exact_under_a_strong_penalty_3209() {
    let strength = 31.0_f64.exp();
    let determinant = 5.0 + 1.4 * strength;
    let root = array![[0.6, 0.8]] * strength.sqrt();
    let full = (PenalizedCurvature::new(array![[2.0, 1.0], [1.0, 3.0]], root.clone()), None);
    let mut wide = Array2::zeros((1, 3));
    wide.slice_mut(s![.., ..2]).assign(&root);
    let pinned = array![[2.0, 1.0, 0.5], [1.0, 3.0, -0.5], [0.5, -0.5, -7.0]];
    let tangent = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
    let face = (PenalizedCurvature::new(pinned, wide), Some(tangent));
    for (parts, tangent) in [full, face] {
        let penalty = parts.sum();
        let (logdet, kernel) = projected_log_determinant(&parts, &penalty, tangent.as_ref())
            .expect("projection builds")
            .expect("a positive definite precision has a kernel");
        assert_relative_eq!(logdet, determinant.ln(), epsilon = 1e-12);
        // `∂log|C + λvvᵀ|/∂C₁₁ = (3 + 0.64·λ)/|C + λvvᵀ|`.
        let mut drift = Array2::zeros(penalty.dim());
        drift[[0, 0]] = 1.0;
        let exact = (3.0 + 0.64 * strength) / determinant;
        assert_relative_eq!(kernel.trace_projected_logdet(&drift), exact, max_relative = 1e-12);
    }
}

/// gam#2894: on an active face the criterion prices `log|Zᵀ M Z|` and the kernel
/// differentiates it. `M` is indefinite (one eigenvalue near `−1.02`) and positive definite
/// on the face tangent. The face normal `e₃` is not an eigenvector of `M`, so the
/// full-space geometry meets the negative eigenvalue and refuses the point (gam#3303)
/// where the face prices `log 4.75 ≈ 1.56`. That refusal is the control that this
/// fixture discriminates the two geometries.
#[test]
pub(crate) fn face_tangent_kernel_prices_and_differentiates_the_face_determinant_2894() {
    let penalty = array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.5]];
    let h = array![[4.0, 0.5, 0.0], [0.5, -1.0, 2.0], [0.0, 2.0, 0.5]];
    let active = array![[0.0, 0.0, 1.0]];
    let ActiveConstraintTangentGeometry::Tangent(z) =
        active_constraint_tangent_geometry(&active).expect("one active row has a face tangent")
    else {
        panic!("one active row cannot pin a three-coefficient face");
    };
    let try_parts = |h: &Array2<f64>, tangent: Option<&Array2<f64>>| {
        projected_log_determinant(&penalized(h, &penalty), &penalty, tangent)
    };
    let parts = |h: &Array2<f64>, tangent: Option<&Array2<f64>>| {
        try_parts(h, tangent)
            .expect("projection builds")
            .expect("a positive-definite face precision has a kernel")
    };
    let (logdet, kernel) = parts(&h, Some(&z));
    assert_eq!(kernel.u_s.ncols(), 2);
    // `M = H + S = [[5, 0.5, 0], [0.5, 1, 2], [0, 2, 1]]`; the face is `span(e₁, e₂)`, so
    // `Zᵀ M Z ≅ [[5, 0.5], [0.5, 1]]` with determinant `5 − 0.25`.
    assert_relative_eq!(logdet, 4.75_f64.ln(), epsilon = 1e-12);
    // The full space sees `M`'s eigenvalue near `−1.02`: there the mode is a saddle and has no
    // Laplace approximation, so the full-space geometry refuses the point (gam#3303) where the
    // face prices it.
    let full = try_parts(&h, None).expect_err("the full-space precision is indefinite");
    assert!(
        full.is_trial_point_infeasible() && full.to_string().contains("indefinite"),
        "the full-space geometry must refuse the indefinite precision: {full}"
    );
    let drift = array![[0.7, -0.4, 0.2], [-0.4, 1.3, 0.5], [0.2, 0.5, 2.0]];
    let analytic = kernel.trace_projected_logdet(&drift);
    let step = 1e-6;
    let finite_difference = (parts(&(&h + &(&drift * step)), Some(&z)).0
        - parts(&(&h - &(&drift * step)), Some(&z)).0)
        / (2.0 * step);
    assert_relative_eq!(analytic, finite_difference, epsilon = 1e-8, max_relative = 1e-8);
}

/// The outer criterion at a mode `beta` of a likelihood whose curvature `h` does not move with the
/// coefficients. `blocks` holds each block's penalties and their common nullity, `rho` one log
/// strength per penalty in block order.
fn quadratic_outer(
    h: &Array2<f64>,
    blocks: &[(Vec<Array2<f64>>, usize)],
    rho: &Array1<f64>,
    beta: &Array1<f64>,
    pseudo_logdet_mode: PseudoLogdetMode,
) -> OuterObjectiveEvalResult {
    let (mut specs, mut states, mut per_block) = (Vec::new(), Vec::new(), Vec::new());
    let (mut start, mut first) = (0, 0);
    for (penalties, nullity) in blocks {
        let width = penalties[0].nrows();
        let strengths = rho.slice(s![first..first + penalties.len()]).to_owned();
        let coefficients = beta.slice(s![start..start + width]).to_owned();
        specs.push(ParameterBlockSpec {
            penalties: penalties.iter().cloned().map(PenaltyMatrix::Dense).collect(),
            nullspace_dims: vec![*nullity; penalties.len()],
            initial_log_lambdas: strengths.clone(),
            initial_beta: Some(coefficients.clone()),
            ..spec_from_dense(&format!("surface {start}"), Array2::zeros((1, width)))
        });
        states.push(ParameterBlockState { beta: coefficients, eta: Array1::zeros(1) });
        first += penalties.len();
        per_block.push(strengths);
        start += width;
    }
    let options = BlockwiseFitOptions {
        use_outer_hessian: false,
        ..BlockwiseFitOptions::default()
    };
    let roots = BlockPenaltyRoots::new(&specs, &per_block, None).expect("penalty roots");
    joint_outer_evaluate(
        &certified_mode(states, roots, h.clone(), Array1::zeros(h.nrows())),
        &per_block,
        rho,
        beta,
        LikelihoodCurvature::unscaled(h.clone()),
        curvature_without_drift(),
        &specs,
        EvalMode::ValueAndGradient,
        &options,
        gam_problem::RhoPrior::Flat,
        pseudo_logdet_mode,
        None,
        None,
    )
    .expect("the outer criterion of a quadratic likelihood")
}

/// A mode refused for its softest curvature says which block has to resolve it, and whether a
/// penalty could (#4592).
#[test]
fn an_unresolved_direction_names_its_block_and_its_penalty_curvature_4592() {
    let specs = [("time", 2), ("slope", 1)]
        .map(|(name, width)| spec_from_dense(name, Array2::zeros((1, width))));
    let penalty = Array2::from_diag(&array![2.0, 0.0, 0.0]);
    let reading = |direction| unresolved_direction(&direction, &penalty, &specs);
    let mixed = reading(array![0.6, 0.0, 0.8]);
    assert!(mixed.contains("64 % in block `slope`") && mixed.ends_with("of 7.200e-1"), "{mixed}");
    let alone = reading(array![0.0, 0.0, 2.0]);
    assert!(alone.contains("100 % in block `slope`") && alone.ends_with("of 0.000e0"), "{alone}");
}

/// `½λ_k βᵀS_kβ + ½λ_k tr((H + S_λ)⁻¹S_k) − ½ ∂log|S_λ|₊/∂ρ_k` for a nonsingular `H + S_λ`, with
/// the derivatives of the penalty determinant given.
fn quadratic_outer_gradient(
    h: &Array2<f64>,
    blocks: &[(Vec<Array2<f64>>, usize)],
    rho: &Array1<f64>,
    beta: &Array1<f64>,
    penalty_logdet: &[f64],
) -> Vec<f64> {
    let mut terms = Vec::new();
    let mut start = 0;
    for (penalties, _) in blocks {
        let end = start + penalties[0].nrows();
        for penalty in penalties {
            let mut term = Array2::<f64>::zeros(h.dim());
            term.slice_mut(s![start..end, start..end]).scaled_add(rho[terms.len()].exp(), penalty);
            terms.push(term);
        }
        start = end;
    }
    let precision = terms.iter().fold(h.clone(), |sum, term| sum + term);
    let (values, vectors) = precision.eigh(Side::Lower).expect("spectrum of the precision");
    let quadratic = |term: &Array2<f64>, at: ndarray::ArrayView1<'_, f64>| at.dot(&term.dot(&at));
    terms
        .iter()
        .zip(penalty_logdet)
        .map(|(term, logdet)| {
            let trace: f64 = vectors
                .columns()
                .into_iter()
                .zip(&values)
                .map(|(vector, value)| quadratic(term, vector) / value)
                .sum();
            0.5 * (quadratic(term, beta.view()) + trace - logdet)
        })
        .collect()
}

/// Where `H + S_λ` is nonsingular the projection of its determinant changes nothing, neither at
/// unit scale nor at the curvature of a fit with 200,000 rows and large strengths (gam#752).
#[test]
pub(crate) fn joint_outer_gradient_uses_projected_trace_for_rank_deficient_penalty() {
    let beta = array![1.0, -1.0, 3.0];
    let blocks = [(vec![array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]], 1)];
    let curvature = array![[4.0, 0.2, 7.0], [0.2, 9.0, -3.0], [7.0, -3.0, 30.0]];
    for scale in [1.0, 2.0e5] {
        let h = &curvature * scale;
        for strength in [0.0, 2.0, 4.0, 6.0, 8.0, 10.0] {
            let rho = array![strength];
            let exact = quadratic_outer_gradient(&h, &blocks, &rho, &beta, &[2.0])[0];
            for (mode, tolerance) in
                [(PseudoLogdetMode::Smooth, 1e-12), (PseudoLogdetMode::HardPseudo, 1e-8)]
            {
                assert_relative_eq!(
                    quadratic_outer(&h, &blocks, &rho, &beta, mode).gradient[0],
                    exact,
                    epsilon = tolerance,
                    max_relative = tolerance
                );
            }
        }
    }
}

/// The unpenalized direction carries no curvature either, so `M = H + S` is singular. The
/// projected route drops it from the determinant and from the trace; `M⁻¹` does not exist. On the
/// other two directions `M = [[5, 0.2], [0.2, 11]]` and `tr(M⁻¹S) = (11·1 + 5·2) / (5·11 - 0.2²)`,
/// with `βᵀSβ = 1² + 2(-1)² = 3` and `rank(S) = 2`.
#[test]
pub(crate) fn joint_outer_gradient_projected_trace_drops_joint_null() {
    let blocks = [(vec![array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]], 1)];
    let h = array![[4.0, 0.2, 0.0], [0.2, 9.0, 0.0], [0.0, 0.0, 0.0]];
    let beta = array![1.0, -1.0, 3.0];
    let evaluated = quadratic_outer(&h, &blocks, &array![0.0], &beta, PseudoLogdetMode::Smooth);
    assert!(evaluated.objective.is_finite());
    assert_relative_eq!(
        evaluated.gradient[0],
        0.5 * (3.0 + 21.0 / 54.96 - 2.0),
        epsilon = 1e-10,
        max_relative = 1e-10
    );
}

/// Three blocks at the point where a fit with 200,000 rows once reported a gradient of 4e13: three
/// strengths at the edge of their range, penalties with wide null spaces, and one block with two
/// penalties on the same directions.
#[test]
pub(crate) fn large_scale_multiblock_outer_gradient_is_the_closed_form() {
    // Eigenvalues `scale·2⁻ⁱ` on the discrete cosine basis, zero on its last `nullity` vectors.
    let surface = |width: usize, nullity: usize, scale: f64| {
        let root = Array2::from_shape_fn((width, width - nullity), |(i, j)| {
            let angle = std::f64::consts::PI * (i as f64 + 0.5) * j as f64 / width as f64;
            let norm = if j == 0 { 1.0 } else { 2.0 } / width as f64;
            (norm * scale * 0.5_f64.powi(j as i32)).sqrt() * angle.cos()
        });
        root.dot(&root.t())
    };
    let blocks = [
        (vec![surface(10, 2, 1.0)], 2),
        (vec![surface(14, 4, 1.0), surface(14, 4, 0.7)], 4),
        (vec![surface(14, 4, 1.0)], 4),
    ];
    let h = Array2::from_shape_fn((38, 38), |(i, j)| {
        2.0e5 * if i == j { 1.0 } else { 0.05 * (-(i.abs_diff(j) as f64) / 38.0).exp() }
    });
    let rho = array![10.0, 10.0, 10.0, 4.5];
    let beta = Array1::from_shape_fn(38, |i| (i as f64 * 0.13).sin());
    // The two penalties of one block share its rank of 10 in the ratio of their scales.
    let exact =
        quadratic_outer_gradient(&h, &blocks, &rho, &beta, &[8.0, 10.0 / 1.7, 7.0 / 1.7, 10.0]);
    let gradient = quadratic_outer(&h, &blocks, &rho, &beta, PseudoLogdetMode::Smooth).gradient;
    assert_eq!(gradient.len(), exact.len());
    for (evaluated, exact) in gradient.iter().zip(&exact) {
        assert_relative_eq!(evaluated, exact, epsilon = 1e-10, max_relative = 1e-10);
    }
}

pub(crate) fn outerobjective_andgradient<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho: &Array1<f64>,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<(f64, Array1<f64>, ConstrainedWarmStart), String> {
    let (objective, gradient, _, warm_start) = super::test_support::outerobjectivegradienthessian(
        family,
        specs,
        options,
        penalty_counts,
        rho,
        warm_start,
        EvalMode::ValueAndGradient,
    )?;
    Ok((objective, gradient, warm_start))
}

/// One Gaussian block with every response at `1`: `ℓ(η) = −½Σ(1 − η)²`, whose IRLS working set is
/// response `1` at weight `1` on every row.
///
/// The log-likelihood is the one its working set is the quadratic model of. It was once the
/// constant `0` beside that working set, so the IRLS step toward `η = 1` raised the penalized
/// objective by `½λβ²` with nothing to gain: an inner solve that scores its steps against the
/// objective accepts none of them, and `failed_terminal_probe_clears_stale_owned_mode` was refused
/// with `InnerSolveNotConverged { max_accepted_step: 0.0, max_proposed_step: 0.5, .. }` before it
/// reached the transaction boundary it tests.
#[derive(Clone)]
pub(crate) struct OneBlockIdentityFamily;

/// The quartic's joint curvature served through a workspace AND declared as a
/// dense p×p, counting every materialization of the declaration (#979, gam#1088).
/// `consumed_non_finite` puts a NaN in the curvature the inner solve reads off the workspace.
#[derive(Clone)]
struct DeclaredDenseQuarticWorkspaceFamily {
    inner: OneBlockQuarticExactFamily,
    consumed_non_finite: bool,
    dense_declarations: Arc<AtomicUsize>,
    workspace_builds: Arc<AtomicUsize>,
}

struct DeclaredDenseQuarticWorkspace {
    curvature: f64,
    drift_scale: f64,
    non_finite: bool,
}

impl DeclaredDenseQuarticWorkspace {
    fn served_curvature(&self) -> f64 {
        if self.non_finite { f64::NAN } else { self.curvature }
    }
}

impl ExactNewtonJointHessianWorkspace for DeclaredDenseQuarticWorkspace {
    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(array![[self.served_curvature()]]))
    }

    fn directional_derivative(&self, direction: &Array1<f64>) -> Result<Option<Array2<f64>>, String> {
        assert_direction_finite(direction, "declared-dense quartic workspace directional derivative");
        Ok(Some(array![[self.drift_scale * direction[0]]]))
    }
}

impl CustomFamily for DeclaredDenseQuarticWorkspaceFamily {
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        self.inner.exact_newton_joint_hessian_beta_dependent()
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        self.inner.evaluate(block_states)
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.inner
            .exact_newton_hessian_directional_derivative(block_states, block_idx, direction)
    }

    fn exact_newton_hessian_second_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.inner
            .exact_newton_hessian_second_directional_derivative(block_states, block_idx, u, v)
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_dim(block_states, 1, "declared-dense quartic joint Hessian");
        self.dense_declarations.fetch_add(1, Ordering::Relaxed);
        let beta = block_states[0].beta[0];
        let curvature = 1.0 + self.inner.curvature * beta * beta;
        Ok(Some(array![[curvature]]))
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        assert_states_finite(states, "declared-dense quartic workspace construction");
        assert_specs_consistent(specs, "declared-dense quartic workspace construction");
        self.workspace_builds.fetch_add(1, Ordering::Relaxed);
        let beta = states[0].beta[0];
        Ok(Some(Arc::new(DeclaredDenseQuarticWorkspace {
            curvature: 1.0 + self.inner.curvature * beta * beta,
            drift_scale: 2.0 * self.inner.curvature * beta,
            non_finite: self.consumed_non_finite,
        })))
    }

    fn inner_coefficient_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        assert_specs_consistent(specs, "declared-dense quartic coefficient HVP availability");
        true
    }
}

fn declared_dense_quartic_family(consumed_non_finite: bool) -> DeclaredDenseQuarticWorkspaceFamily {
    DeclaredDenseQuarticWorkspaceFamily {
        inner: OneBlockQuarticExactFamily {
            linear: 3.0,
            curvature: 0.5,
            second_scale: 1.0,
        },
        consumed_non_finite,
        dense_declarations: Arc::new(AtomicUsize::new(0)),
        workspace_builds: Arc::new(AtomicUsize::new(0)),
    }
}

fn declared_dense_quartic_specs() -> Vec<ParameterBlockSpec> {
    vec![ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(array![[1.0]])],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.75]),
        ..spec_from_dense("declared_dense_quartic", array![[1.0]])
    }]
}

fn declared_dense_quartic_options() -> BlockwiseFitOptions {
    BlockwiseFitOptions {
        inner_tol: 1e-11,
        ..BlockwiseFitOptions::default()
    }
}


/// #979: a fit of a workspace-source family reads its curvature off the workspace alone, and
/// never materializes the dense one the family declares beside it.
#[test]
pub(crate) fn a_workspace_family_never_materializes_its_declared_curvature_979() {
    let family = declared_dense_quartic_family(false);
    let specs = declared_dense_quartic_specs();
    let options = declared_dense_quartic_options();
    fit_custom_family_fixed_log_lambdas(&family, &specs, &options)
        .expect("the fixed-lambda quartic fit assembles");
    fit_custom_family(&family, &specs, &options).expect("the quartic REML fit must certify");
    assert_eq!(family.dense_declarations.load(Ordering::Relaxed), 0);
    assert!(
        family.workspace_builds.load(Ordering::Relaxed) > 2,
        "both fits must have run through the workspace for the zero above to mean anything",
    );
}

/// #979, gam#1088: an inner solve of a workspace-source family whose consumed source
/// carries a NaN is refused where its prevalidation forms that source from the workspace,
/// as a `NumericalFailure` naming the inner-solve boundary, without materializing the
/// declaration. The same boundary refuses it inside an owned joint-hyper evaluation, the
/// one a spatial exact-joint search (BMS flex) runs, before that search reaches its
/// owned-mode finish.
#[test]
pub(crate) fn the_inner_prevalidation_refuses_a_non_finite_consumed_source_in_a_direct_and_an_owned_search_979() {
    let specs = declared_dense_quartic_specs();
    let options = declared_dense_quartic_options();
    let refusal = "joint Newton Hessian source: matrix contains non-finite values";
    let family = declared_dense_quartic_family(true);

    let direct = inner_blockwise_fit(&family, &specs, &[array![0.0]], &options, None)
        .expect_err("a non-finite consumed source must refuse the inner solve");
    assert!(
        matches!(&direct, CustomFamilyError::NumericalFailure { reason } if reason.as_str() == refusal),
        "unexpected direct inner refusal: {direct:?}",
    );

    let owned = evaluate_custom_family_joint_hyper_owned(
        &family,
        &specs,
        &options,
        &array![0.0],
        &test_design_hyper_layout(vec![vec![]]),
        None,
        EvalMode::ValueOnly,
    )
    .err()
    .expect("a non-finite consumed source must refuse the owned joint-hyper evaluation");
    assert!(
        owned.to_string().contains(refusal),
        "unexpected owned-search refusal: {owned:?}",
    );
    assert_eq!(
        family.dense_declarations.load(Ordering::Relaxed),
        0,
        "neither solve materializes the declaration; the prevalidation reads the consumed source",
    );
    assert!(
        family.workspace_builds.load(Ordering::Relaxed) >= 2,
        "both solves must reach the workspace, so each refusal is the consumed source's",
    );
}

/// The Jeffreys term on an information that is linear in β, with `drift(a) = ∂H/∂β_a`. The mixed
/// ψβ derivatives come from the exact ψ workspace, so the direct hook refuses.
#[derive(Clone)]
struct LinearInformationFamily {
    information: Array2<f64>,
    drift: fn(usize) -> Array2<f64>,
}

impl CustomFamily for LinearInformationFamily {
    /// The information is written down and not that of the blocks' designs.
    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(Array2::eye(self.information.nrows())))
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        assert_states_finite(block_states, "linear-information family evaluate");
        Ok(FamilyEvaluation {
            log_likelihood: 0.0,
            blockworking_sets: Vec::new(),
        })
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        true
    }

    fn joint_jeffreys_information_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        assert_hook_inputs(block_states, specs, "linear information");
        Ok(Some(self.information.clone()))
    }

    fn joint_jeffreys_information_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_hook_inputs(block_states, specs, "linear information drift");
        assert_eq!(direction.len(), self.information.nrows());
        let mut derivative = Array2::<f64>::zeros(self.information.dim());
        for (axis, &weight) in direction.iter().enumerate() {
            derivative.scaled_add(weight, &(self.drift)(axis));
        }
        Ok(Some(derivative))
    }

    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_hook_inputs(block_states, specs, "linear information trace Hessian");
        Ok(Some(Array2::zeros(weight.dim())))
    }

    fn exact_newton_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Err(format!(
            "a present exact-psi workspace must not be crossed with the direct mixed hook \
             ({} blocks, {} specs, axis {psi_index} of {}, length-{} direction)",
            block_states.len(),
            specs.len(),
            hyper_layout.len(),
            d_beta_flat.len()
        ))
    }
}

/// A symmetric 3 x 3 matrix that no other seed repeats.
fn seeded_symmetric(seed: f64) -> Array2<f64> {
    let raw = Array2::from_shape_fn((3, 3), |(i, j)| {
        (seed + 0.37 * i as f64 - 0.19 * j as f64).sin() + 0.5 * ((i + j) as f64 * seed).cos()
    });
    (&raw + &raw.t()).mapv(|value| 0.5 * value)
}

/// `∂_ψ D_βH[e_a]` of the two tests below.
fn mixed_axis_tensor(psi: usize, axis: usize) -> Array2<f64> {
    seeded_symmetric(20.0 + 3.0 * psi as f64 + 1.7 * axis as f64)
}

/// A family whose smallest information is half an observation, where both explicit-psi Jeffreys
/// terms are active.
fn soft_information_family() -> LinearInformationFamily {
    LinearInformationFamily {
        information: array![[30.0, 1.0, 0.2], [1.0, 12.0, 0.1], [0.2, 0.1, 0.5]],
        drift: |axis| seeded_symmetric(1.0 + axis as f64),
    }
}

/// gam#979: a psi workspace that answers `all_beta_axes_contractions` serves the
/// explicit-psi Jeffreys score correction and curvature drift from contractions of
/// `{∂_ψ Hdot[e_a]}`, without materializing them. Both routes must build the same
/// coordinates, and the contracted route must never call the per-direction
/// derivative that the materializing route reads.
#[test]
pub(crate) fn contracted_explicit_jeffreys_psi_route_matches_materialized_route_979() {
    const P: usize = 3;
    const PSI: usize = 2;

    struct ContractionJeffreysPsi {
        answers_contractions: bool,
        derivative_calls: Arc<AtomicUsize>,
        contraction_calls: Arc<AtomicUsize>,
    }

    impl ExactNewtonJointPsiWorkspace for ContractionJeffreysPsi {
        fn first_order_terms_all(&self) -> Result<Option<Vec<ExactNewtonJointPsiTerms>>, String> {
            Ok(Some(
                (0..PSI)
                    .map(|psi| {
                        let mut terms = ExactNewtonJointPsiTerms::zeros(P);
                        terms.hessian_psi = seeded_symmetric(7.0 + 2.0 * psi as f64);
                        terms
                    })
                    .collect(),
            ))
        }

        fn second_order_terms(
            &self,
            psi_i: usize,
            psi_j: usize,
        ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
            assert!(
                psi_i < PSI && psi_j < PSI,
                "psi pair ({psi_i}, {psi_j}) outside the fixture's two axes"
            );
            Ok(None)
        }

        fn hessian_directional_derivative(
            &self,
            psi_index: usize,
            direction: &Array1<f64>,
        ) -> Result<Option<DriftDerivResult>, String> {
            assert!(psi_index < PSI, "psi axis {psi_index} outside the fixture");
            assert_eq!(direction.len(), P);
            self.derivative_calls.fetch_add(1, Ordering::Relaxed);
            let mut derivative = Array2::<f64>::zeros((P, P));
            for (axis, &weight) in direction.iter().enumerate() {
                derivative.scaled_add(weight, &mixed_axis_tensor(psi_index, axis));
            }
            Ok(Some(DriftDerivResult::Dense(derivative)))
        }

        fn all_beta_axes_contractions(
            &self,
        ) -> Option<&dyn gam_problem::ExactNewtonJointPsiAxisContractions> {
            if self.answers_contractions {
                Some(self)
            } else {
                None
            }
        }
    }

    impl gam_problem::ExactNewtonJointPsiAxisContractions for ContractionJeffreysPsi {
        fn hessian_all_beta_axes_contractions(
            &self,
            kernels: &dyn Fn() -> Vec<Array2<f64>>,
            mixed_weights: &[Array2<f64>],
        ) -> Result<Option<Vec<(Array2<f64>, Array1<f64>)>>, String> {
            self.contraction_calls.fetch_add(1, Ordering::Relaxed);
            let kernels = kernels();
            assert_eq!(kernels.len(), P);
            assert_eq!(mixed_weights.len(), PSI);
            let frobenius = |left: &Array2<f64>, right: &Array2<f64>| -> f64 {
                left.iter().zip(right.iter()).map(|(&l, &r)| l * r).sum()
            };
            Ok(Some(
                (0..PSI)
                    .map(|psi| {
                        let kernel_contractions = Array2::from_shape_fn((P, P), |(a, b)| {
                            frobenius(&mixed_axis_tensor(psi, a), &kernels[b])
                        });
                        let mixed_contractions = Array1::from_shape_fn(P, |a| {
                            frobenius(&mixed_axis_tensor(psi, a), &mixed_weights[psi])
                        });
                        (kernel_contractions, mixed_contractions)
                    })
                    .collect(),
            ))
        }
    }

    let build = |answers_contractions: bool| {
        let derivative_calls = Arc::new(AtomicUsize::new(0));
        let contraction_calls = Arc::new(AtomicUsize::new(0));
        let spec = spec_from_dense("contraction-jeffreys", array![[1.0, 0.5, -0.25]]);
        let beta = array![0.2, -0.1, 0.3];
        let state = ParameterBlockState {
            eta: array![0.075],
            beta: beta.clone(),
        };
        let layout = CustomFamilyHyperLayout::new(vec![Vec::new()], vec![0, 1], array![0.0, 0.0])
            .expect("two explicit family axes");
        let workspace = ContractionJeffreysPsi {
            answers_contractions,
            derivative_calls: Arc::clone(&derivative_calls),
            contraction_calls: Arc::clone(&contraction_calls),
        };
        let coords = psi_coordinates(
            &soft_information_family(),
            &[state],
            &[spec],
            layout,
            Arc::new(workspace),
            false,
        )
        .expect("explicit-psi Jeffreys coordinates")
        .coords;
        (
            coords,
            derivative_calls.load(Ordering::Relaxed),
            contraction_calls.load(Ordering::Relaxed),
        )
    };

    let (materialized, materialized_derivative_calls, materialized_contraction_calls) =
        build(false);
    let (contracted, contracted_derivative_calls, contracted_contraction_calls) = build(true);
    assert_eq!(
        (materialized_contraction_calls, contracted_contraction_calls),
        (0, 1),
        "only the answering workspace is asked for contractions, once per evaluation"
    );
    assert!(
        materialized_derivative_calls > 0,
        "the materializing route must read the per-direction derivative"
    );
    assert_eq!(
        contracted_derivative_calls, 0,
        "the contracted route must not materialize any axis tensor"
    );
    assert_eq!(materialized.len(), PSI);
    assert_eq!(contracted.len(), PSI);
    let max_abs = |values: &mut dyn Iterator<Item = f64>| {
        values.fold(0.0_f64, |acc, value| acc.max(value.abs()))
    };
    for psi in 0..PSI {
        let (reference, candidate) = (&materialized[psi], &contracted[psi]);
        assert!(
            (reference.a - candidate.a).abs() <= 1e-12 * reference.a.abs().max(1.0),
            "psi axis {psi}: value derivative {} against {}",
            candidate.a,
            reference.a
        );
        let score_scale = max_abs(&mut reference.g.iter().copied());
        let score_gap = max_abs(&mut (&reference.g - &candidate.g).iter().copied());
        assert!(
            score_scale > 1e-8,
            "psi axis {psi}: the explicit Jeffreys score correction is not exercised \
             (max {score_scale:e})"
        );
        assert!(
            score_gap <= 1e-10 * score_scale,
            "psi axis {psi}: contracted score differs by {score_gap:e} (max {score_scale:e})"
        );
        let reference_drift = reference
            .drift
            .dense
            .as_ref()
            .expect("materialized dense drift");
        let candidate_drift = candidate
            .drift
            .dense
            .as_ref()
            .expect("contracted dense drift");
        let explicit_scale = max_abs(
            &mut (reference_drift - &seeded_symmetric(7.0 + 2.0 * psi as f64))
                .iter()
                .copied(),
        );
        let drift_scale = max_abs(&mut reference_drift.iter().copied());
        let drift_gap = max_abs(&mut (reference_drift - candidate_drift).iter().copied());
        assert!(
            explicit_scale > 1e-8,
            "psi axis {psi}: the explicit Jeffreys curvature drift is not exercised \
             (max {explicit_scale:e})"
        );
        assert!(
            drift_gap <= 1e-10 * drift_scale,
            "psi axis {psi}: contracted drift differs by {drift_gap:e} (max {drift_scale:e})"
        );
    }
}

/// The explicit ψ derivatives of `−Φ`, `Φ = ½ log|Z_Jᵀ H Z_J|₊`, are the central differences of
/// `Φ` along the information's own ψ motion, for one axis and for a pair (gam#4313).
#[test]
pub(crate) fn jeffreys_psi_motion_is_the_derivative_of_its_log_determinant_4313() {
    const P: usize = 3;
    const PSI: usize = 2;

    // `∂_ψH` and `∂_ψ∂_ψH`.
    fn first(psi: usize) -> Array2<f64> {
        seeded_symmetric(7.0 + 2.0 * psi as f64)
    }
    fn second(psi_i: usize, psi_j: usize) -> Array2<f64> {
        seeded_symmetric(40.0 + (psi_i + psi_j) as f64).mapv(|value| 0.5 * value)
    }

    /// A likelihood whose value and score do not move, so the coordinates hold `Φ`'s motion alone.
    struct MovingInformation;

    impl ExactNewtonJointPsiWorkspace for MovingInformation {
        fn first_order_terms_all(&self) -> Result<Option<Vec<ExactNewtonJointPsiTerms>>, String> {
            Ok(Some(
                (0..PSI)
                    .map(|psi| {
                        let mut terms = ExactNewtonJointPsiTerms::zeros(P);
                        terms.hessian_psi = first(psi);
                        terms
                    })
                    .collect(),
            ))
        }

        fn second_order_terms(
            &self,
            psi_i: usize,
            psi_j: usize,
        ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
            assert!(psi_i < PSI && psi_j < PSI);
            Ok(Some(ExactNewtonJointPsiSecondOrderTerms {
                objective_psi_psi: 0.0,
                score_psi_psi: Array1::zeros(P),
                hessian_psi_psi: second(psi_i, psi_j),
                hessian_psi_psi_operator: None,
            }))
        }

        fn hessian_directional_derivative(
            &self,
            psi_index: usize,
            direction: &Array1<f64>,
        ) -> Result<Option<DriftDerivResult>, String> {
            assert!(psi_index < PSI);
            let mut derivative = Array2::<f64>::zeros((P, P));
            for (axis, &weight) in direction.iter().enumerate() {
                derivative.scaled_add(weight, &mixed_axis_tensor(psi_index, axis));
            }
            Ok(Some(DriftDerivResult::Dense(derivative)))
        }

        fn second_order_hessian_directional_derivative_all_beta_axes(
            &self,
            psi_i: usize,
            psi_j: usize,
        ) -> Result<Option<Vec<Array2<f64>>>, String> {
            Ok(Some(
                (0..P)
                    .map(|axis| seeded_symmetric(60.0 + (psi_i + psi_j) as f64 + 1.3 * axis as f64))
                    .collect(),
            ))
        }
    }

    let family = soft_information_family();
    let information = &family.information;
    let specs = vec![spec_from_dense("moving-information", array![[1.0, 0.5, -0.25]])];
    let states = vec![ParameterBlockState {
        eta: array![0.075],
        beta: array![0.2, -0.1, 0.3],
    }];
    let layout = CustomFamilyHyperLayout::new(vec![Vec::new()], vec![0, 1], array![0.0, 0.0])
        .expect("two explicit family axes");
    let bundle = psi_coordinates(&family, &states, &specs, layout, Arc::new(MovingInformation), true)
        .expect("explicit-psi Jeffreys coordinates");
    let pairs = bundle.ext_ext_fn.expect("psi pairs");

    let z = build_joint_jeffreys_subspace(&family, &specs)
        .expect("Jeffreys span")
        .expect("Jeffreys span present");
    let phi = |psi: [f64; PSI]| {
        let mut h = information.clone();
        for k in 0..PSI {
            h.scaled_add(psi[k], &first(k));
            for l in 0..PSI {
                h.scaled_add(0.5 * psi[k] * psi[l], &second(k, l));
            }
        }
        gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(h.view(), z.view())
            .expect("Jeffreys plan")
            .value()
    };
    let step = 1e-4;
    for psi_i in 0..PSI {
        let at = |s: f64| {
            let mut psi = [0.0; PSI];
            psi[psi_i] = s * step;
            phi(psi)
        };
        let fd = -(at(1.0) - at(-1.0)) / (2.0 * step);
        let value = bundle.coords[psi_i].a;
        assert!(
            (value - fd).abs() <= 1e-6 * fd.abs().max(1.0),
            "psi axis {psi_i}: -dPhi/dpsi {value} against central difference {fd}"
        );
        for psi_j in 0..PSI {
            let at = |si: f64, sj: f64| {
                let mut psi = [0.0; PSI];
                psi[psi_i] += si * step;
                psi[psi_j] += sj * step;
                phi(psi)
            };
            let fd = -(at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0))
                / (4.0 * step * step);
            let value = pairs(psi_i, psi_j).expect("psi pair").a;
            assert!(
                (value - fd).abs() <= 1e-4 * fd.abs().max(1.0),
                "psi pair ({psi_i}, {psi_j}): -d2Phi {value} against central difference {fd}"
            );
        }
    }
}

#[derive(Clone)]
pub(crate) struct DefaultDiagonalExactHookFamily;

impl CustomFamily for DefaultDiagonalExactHookFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let eta = block_states[0].eta.clone();
        let weights = eta.mapv(|value| 2.0 + value * value);
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * eta.dot(&eta),
            blockworking_sets: vec![BlockWorkingSet::Diagonal {
                working_response: Array1::zeros(eta.len()),
                working_weights: weights,
            }],
        })
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn diagonalworking_weights_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        d_eta: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        // Single-block fixture: the weight derivative below reads block 0's
        // predictor, so any other block index would silently answer for the
        // wrong block.
        assert_eq!(block_idx, 0);
        Ok(Some((&block_states[0].eta * d_eta) * 2.0))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let spec = default_diagonal_exact_hook_spec();
        let u_eta = spec.design.apply(u);
        let v_eta = spec.design.apply(v);
        assert_eq!(block_states[0].eta.len(), u_eta.len());
        spec.design
            .xt_diag_x_signed_op(
                FiniteSignedWeightsView::try_from_array(&((&u_eta * &v_eta) * 2.0)).unwrap(),
            )
            .map(Some)
    }
}

pub(crate) fn default_diagonal_exact_hook_spec() -> ParameterBlockSpec {
    ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(2))],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.2, -0.1]),
        ..spec_from_dense("default_exact", array![[1.0, 0.5], [0.0, 1.0], [2.0, -1.0]])
    }
}

#[test]
pub(crate) fn default_custom_family_exact_hessian_hooks_drive_profiled_outer_hessian() {
    let mut spec = default_diagonal_exact_hook_spec();
    spec.initial_beta = Some(Array1::zeros(2));
    let specs = [spec];
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        ..BlockwiseFitOptions::default()
    };
    let hyper_layout = test_design_hyper_layout(vec![vec![]]);
    let rho = array![0.0];
    let result = evaluate_custom_family_joint_hyper(
        &DefaultDiagonalExactHookFamily,
        &specs,
        &options,
        &rho,
        &hyper_layout,
        None,
        EvalMode::ValueGradientHessian,
    )
    .expect("profiled outer Hessian should use default exact Hessian hooks");

    assert_eq!(result.gradient.len(), 1);
    let analytic = match &result.outer_hessian {
        Some(hessian) => {
            assert_eq!(hessian.dim(), (1, 1));
            hessian[[0, 0]]
        }
        _ => panic!("outer Hessian should be analytic"),
    };

    let h = 1e-5;
    let gradient_at = |rho_value: f64| {
        evaluate_custom_family_joint_hyper(
            &DefaultDiagonalExactHookFamily,
            &specs,
            &options,
            &array![rho_value],
            &hyper_layout,
            None,
            EvalMode::ValueAndGradient,
        )
        .expect("profiled outer gradient")
        .gradient[0]
    };
    let finite_difference = (gradient_at(h) - gradient_at(-h)) / (2.0 * h);
    assert!(
        (analytic - finite_difference).abs() <= 2e-3 * finite_difference.abs().max(1.0),
        "default-hook outer Hessian: analytic={analytic}, finite_difference={finite_difference}"
    );
}

#[test]
pub(crate) fn nonconverged_inner_refuses_profile_derivatives() {
    // One Newton step cannot reach the mode of a quartic.
    let family = declared_dense_quartic_family(false);
    let hyper_layout = test_design_hyper_layout(vec![vec![]]);
    let result = evaluate_custom_family_joint_hyper(
        &family,
        &declared_dense_quartic_specs(),
        &BlockwiseFitOptions {
            inner_max_cycles: 1,
            ..BlockwiseFitOptions::default()
        },
        &array![0.0],
        &hyper_layout,
        None,
        EvalMode::ValueGradientHessian,
    );

    let err = match result {
        Ok(_) => panic!("non-converged inner solve must not expose derivatives"),
        Err(e) => e,
    };
    let msg = err.to_string();
    assert!(
        msg.contains("inner solve did not converge") && msg.contains("refusing to expose"),
        "unexpected error: {msg}"
    );
}

#[derive(Clone)]
struct OneBlockQuarticExactFamily {
    linear: f64,
    curvature: f64,
    second_scale: f64,
}

impl CustomFamily for OneBlockQuarticExactFamily {
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        // h(β) = 1 + curvature·β² genuinely depends on β; the default
        // (false) would short-circuit the joint
        // d²H aggregator to zeros and drop the per-block override below
        // before it ever reaches the outer Hessian's drift contribution.
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = block_states[0].beta[0];
        let log_likelihood =
            self.linear * beta - 0.5 * beta * beta - self.curvature * beta.powi(4) / 12.0;
        let gradient = self.linear - beta - self.curvature * beta.powi(3) / 3.0;
        let hessian = 1.0 + self.curvature * beta * beta;
        Ok(FamilyEvaluation {
            log_likelihood,
            blockworking_sets: vec![exact_newton_block(array![gradient], array![[hessian]])],
        })
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!(block_idx, 0);
        let beta = block_states[0].beta[0];
        Ok(Some(array![[2.0 * self.curvature * beta * direction[0]]]))
    }

    fn exact_newton_hessian_second_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!(block_idx, 0);
        // The quartic's fourth derivative is constant in beta, so the value
        // below does not read the mode -- but the caller still owes a finite
        // one, and a non-finite mode would make the returned constant a lie.
        assert_states_finite(
            block_states,
            "quartic exact-Newton second directional derivative",
        );
        let value = 2.0 * self.curvature * self.second_scale * u[0] * v[0];
        Ok(Some(array![[value]]))
    }
}

#[test]
pub(crate) fn generic_single_block_fallback_includes_nonzero_d2h_drift() {
    let spec = ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(array![[1.0]])],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.75]),
        ..spec_from_dense("quartic", array![[1.0]])
    };
    let options = BlockwiseFitOptions {
        inner_tol: 1e-11,
        ..BlockwiseFitOptions::default()
    };
    let penalty_counts = vec![1];
    let rho = array![0.0];
    let hyper_layout = test_design_hyper_layout(vec![vec![]]);

    let with_d2 = evaluate_custom_family_hyper_internal(
        &OneBlockQuarticExactFamily {
            linear: 3.0,
            curvature: 0.5,
            second_scale: 1.0,
        },
        std::slice::from_ref(&spec),
        &options,
        &penalty_counts,
        &rho,
        &hyper_layout,
        None,
        gam_problem::RhoPrior::Flat,
        EvalMode::ValueGradientHessian,
    )
    .expect("single-block fallback with exact d2H should evaluate");
    let without_d2_contribution = evaluate_custom_family_hyper_internal(
        &OneBlockQuarticExactFamily {
            linear: 3.0,
            curvature: 0.5,
            second_scale: 0.0,
        },
        &[spec],
        &options,
        &penalty_counts,
        &rho,
        &hyper_layout,
        None,
        gam_problem::RhoPrior::Flat,
        EvalMode::ValueGradientHessian,
    )
    .expect("single-block fallback with zero d2H should evaluate");

    let h_with = match with_d2.outer_hessian {
        Some(hessian) => hessian,
        None => {
            panic!("expected dense analytic Hessian")
        }
    };
    let h_without = match without_d2_contribution.outer_hessian {
        Some(hessian) => hessian,
        None => {
            panic!("expected dense analytic Hessian")
        }
    };
    let d2h_delta = h_with[[0, 0]] - h_without[[0, 0]];
    assert!(
        d2h_delta.abs() > 1e-8,
        "expected nonzero outer Hessian contribution from d2H; with={:?}, without={:?}",
        h_with,
        h_without
    );
}

#[test]
fn cached_mode_is_corrected_when_the_requested_accuracy_tightens_979() {
    let family = OneBlockQuarticExactFamily {
        linear: 3.0,
        curvature: 0.5,
        second_scale: 1.0,
    };
    let specs = vec![ParameterBlockSpec {
        initial_beta: Some(array![0.75]),
        ..penalized_coefficient("quartic cache accuracy")
    }];
    let loose_options = BlockwiseFitOptions {
        inner_tol: 1e-2,
        ..BlockwiseFitOptions::default()
    };
    let rho = array![0.0];
    let loose = inner_blockwise_fit(&family, &specs, &[rho.clone()], &loose_options, None)
        .expect("coarse quartic mode");
    assert!(loose.converged);
    let residual = |inner: &BlockwiseInnerResult| {
        let beta = inner.block_states[0].beta[0];
        (3.0 - 2.0 * beta - beta.powi(3) / 6.0).abs()
    };
    assert!(residual(&loose) > 1e-9, "fixture must require a correction");
    let warm = constrained_warm_start_from_inner(&rho, &loose);
    let tight_options = BlockwiseFitOptions {
        inner_tol: 1e-11,
        ..loose_options.clone()
    };
    let tight = inner_blockwise_fit(&family, &specs, &[rho.clone()], &tight_options, Some(&warm))
        .expect("cached coarse mode must be corrected");
    assert!(tight.converged);
    assert!(residual(&tight) < 1e-10, "residual={}", residual(&tight));
    let tight_warm = constrained_warm_start_from_inner(&rho, &tight);
    let restarted = inner_blockwise_fit(&family, &specs, &[rho], &tight_options, Some(&tight_warm))
        .expect("a solve started at its own mode");
    assert_eq!(restarted.cycles, 0, "the first cycle certifies the mode it starts at");
    assert_eq!(restarted.block_states[0].beta, tight.block_states[0].beta);
}

pub(crate) fn jeffreys_seam_spec(p: usize) -> ParameterBlockSpec {
    spec_from_dense("jeffreys-seam", Array2::eye(p))
}

pub(crate) fn jeffreys_seam_state(beta: Array1<f64>) -> ParameterBlockState {
    let eta = beta.clone();
    ParameterBlockState { beta, eta }
}

/// The completion at one information matrix, over the full span.
fn completion_of<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    information: &Array2<f64>,
) -> Array2<f64> {
    let basis = Array2::<f64>::eye(information.nrows());
    let plan = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(
        information.view(),
        basis.view(),
    )
    .expect("the information's spectrum");
    assert!(plan.is_active());
    jeffreys_completion(family, states, specs, &plan).expect("completion")
}

/// gam#2893: `H''[u, v] = 2(u·v)·I + 2(uvᵀ + vuᵀ)` is the second directional derivative of the
/// Hessian of `¼‖β‖⁴`, a fully symmetric fourth derivative, so exact assembly contracts it along
/// the span directions and must reproduce the pairwise form.
#[derive(Clone)]
struct ObservedHessianJeffreysSeamFamily;

impl CustomFamily for ObservedHessianJeffreysSeamFamily {
    fn joint_jeffreys_term_required(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        Ok(flat_evaluation(block_states))
    }

    fn joint_jeffreys_information_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_betav_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!(block_states.len(), specs.len());
        let p = d_beta_u_flat.len();
        let mut second = Array2::<f64>::eye(p) * (2.0 * d_beta_u_flat.dot(d_betav_flat));
        for a in 0..p {
            for b in 0..p {
                second[[a, b]] +=
                    2.0 * (d_beta_u_flat[a] * d_betav_flat[b] + d_betav_flat[a] * d_beta_u_flat[b]);
            }
        }
        Ok(Some(second))
    }
}

#[test]
pub(crate) fn jeffreys_second_order_completion_exact_contracts_span_directions_2893() {
    let family = ObservedHessianJeffreysSeamFamily;
    let specs = vec![jeffreys_seam_spec(2)];
    let states = vec![jeffreys_seam_state(Array1::zeros(2))];
    let h_joint = array![[1.0e-4, 0.0], [0.0, 1.0]];
    let z_joint = Array2::<f64>::eye(2);

    let completion = completion_of(&family, &states, &specs, &h_joint);
    let pairwise =
        gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(
            h_joint.view(),
            z_joint.view(),
        )
        .expect("the information's spectrum")
        .pairwise_completion(|u, v| {
            family.joint_jeffreys_information_second_directional_derivative_with_specs(
                &states, &specs, u, v,
            )
        })
        .expect("direct pairwise completion")
        .expect("direct pairwise completion present");
    let scale = pairwise.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let gap = (&completion - &pairwise).iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(scale > 0.0, "pairwise completion should be nonzero on this gated fixture");
    assert!(
        gap <= 1e-12 * scale,
        "span-direction completion must equal the pairwise completion: gap {gap:e}, scale {scale:e}"
    );
}

impl CustomFamily for OneBlockIdentityFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let eta = &block_states[0].eta;
        let n = eta.len();
        let residual = eta.mapv(|value| 1.0 - value);
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * residual.dot(&residual),
            blockworking_sets: vec![BlockWorkingSet::Diagonal {
                working_response: Array1::ones(n),
                working_weights: Array1::ones(n),
            }],
        })
    }
}

#[derive(Clone)]
pub(crate) struct OneBlockGaussianFamily {
    pub(crate) y: Array1<f64>,
}

impl CustomFamily for OneBlockGaussianFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let eta = &block_states[0].eta;
        let resid = eta - &self.y;
        let ll = -0.5 * resid.dot(&resid);
        Ok(FamilyEvaluation {
            log_likelihood: ll,
            blockworking_sets: vec![BlockWorkingSet::Diagonal {
                working_response: self.y.clone(),
                working_weights: Array1::ones(self.y.len()),
            }],
        })
    }

    fn diagonalworking_weights_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        d_eta: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        // Gaussian IRLS weights are the constant 1, so every directional
        // derivative is zero -- but only for the single block this fixture
        // owns, and only at a finite mode.
        assert_eq!(block_idx, 0);
        assert_states_finite(block_states, "Gaussian diagonal weight drift");
        Ok(Some(Array1::zeros(d_eta.len())))
    }
}

/// A Gaussian whose log dispersion the outer search chooses.
#[derive(Clone)]
struct GaussianOfUnknownDispersion {
    x: Array2<f64>,
    y: Array1<f64>,
    log_dispersion: f64,
}

impl GaussianOfUnknownDispersion {
    /// `RSS / 2φ` with its gradient and Hessian.
    fn misfit(&self, states: &[ParameterBlockState]) -> (f64, Array1<f64>, Array2<f64>) {
        let precision = (-self.log_dispersion).exp();
        let residual = self.x.dot(&states[0].beta) - &self.y;
        (
            0.5 * precision * residual.dot(&residual),
            self.x.t().dot(&residual) * precision,
            self.x.t().dot(&self.x) * precision,
        )
    }
}

impl OuterParameters<GaussianOfUnknownDispersion> for GaussianOfUnknownDispersion {
    fn domain(&self) -> OuterParameterDomain {
        OuterParameterDomain {
            start: array![self.log_dispersion],
            lower: array![self.log_dispersion - 20.0],
            upper: array![self.log_dispersion + 20.0],
            lower_is_limit: vec![false],
            log_curvature: (-self.log_dispersion - 20.0, -self.log_dispersion + 20.0),
        }
    }

    fn at(&self, values: ArrayView1<'_, f64>) -> Result<Self, String> {
        Ok(Self { log_dispersion: values[0], ..self.clone() })
    }
}

impl CustomFamily for GaussianOfUnknownDispersion {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let (misfit, gradient, hessian) = self.misfit(states);
        Ok(FamilyEvaluation {
            log_likelihood: -misfit - 0.5 * self.y.len() as f64 * self.log_dispersion,
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: -gradient,
                hessian: SymmetricMatrix::Dense(hessian),
            }],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.misfit(states).2))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!(direction.len(), states[0].beta.len());
        Ok(Some(Array2::zeros((direction.len(), direction.len()))))
    }

    fn outer_parameters(&self) -> Option<&(dyn OuterParameters<Self> + Sync)> {
        Some(self)
    }

    fn exact_newton_joint_psi_terms(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        layout: &CustomFamilyHyperLayout,
        psi: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        assert_eq!((specs.len(), layout.len(), psi), (1, 1, 0));
        let (misfit, gradient, hessian) = self.misfit(states);
        Ok(Some(ExactNewtonJointPsiTerms {
            objective_psi: 0.5 * self.y.len() as f64 - misfit,
            score_psi: -gradient,
            hessian_psi: -hessian,
            hessian_psi_operator: None,
        }))
    }

    fn exact_newton_joint_psisecond_order_terms(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        layout: &CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        assert_eq!((specs.len(), layout.len(), psi_i, psi_j), (1, 1, 0, 0));
        let (misfit, gradient, hessian) = self.misfit(states);
        Ok(Some(ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi: misfit,
            score_psi_psi: gradient,
            hessian_psi_psi: hessian,
            hessian_psi_psi_operator: None,
        }))
    }
}

/// With orthonormal columns the criterion is the exact marginal likelihood of the coefficients
/// `c = Hᵀy` of a full orthonormal basis: `N(0, φ + 1/λ)` for the four penalized ones and
/// `N(0, φ)` for the rest. It is least where `φ` is the mean square of the rest and `φ + 1/λ` that
/// of the four. The search ends once no step promises more than `1/(2n)`, so the point it returns
/// is that close to the least value; a dispersion left at its start of one lies 4.0 above it.
#[test]
fn a_family_s_own_parameter_is_chosen_with_the_strengths() {
    let basis = Array2::from_shape_fn((8, 8), |(row, column): (usize, usize)| {
        let sign = if (row & column).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
        sign / 8.0_f64.sqrt()
    });
    let coefficients = array![2.0, -1.5, 1.0, -2.5, 0.3, -0.2, 0.25, -0.1];
    let x = basis.slice(s![.., ..4]).to_owned();
    let mean_square = |range: std::ops::Range<usize>| {
        let part = coefficients.slice(s![range]);
        part.dot(&part) / 4.0
    };
    let variances: [f64; 2] = [mean_square(0..4), mean_square(4..8)];
    // Four coefficients of each kind, less the least value: `2·(ln v + s/v) − 2·(ln s + 1)`.
    let excess = |at: [f64; 2]| -> f64 {
        let ratio = |k: usize| variances[k] / at[k];
        (0..2).map(|k| 2.0 * (ratio(k) - 1.0 - ratio(k).ln())).sum()
    };
    assert!(excess([variances[0], 1.0]) > 4.0, "a dispersion that is not searched is seen");

    for unit in [1.0, 1.0e6] {
        let family = GaussianOfUnknownDispersion {
            x: x.clone(),
            y: basis.dot(&coefficients) * unit,
            log_dispersion: 2.0 * f64::ln(unit),
        };
        let spec = ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(Array2::<f64>::eye(4))],
            nullspace_dims: vec![0],
            initial_log_lambdas: array![-2.0 * f64::ln(unit)],
            ..spec_from_dense("eta", x.clone())
        };
        let options = BlockwiseFitOptions { outer_tol: 1e-10, ..BlockwiseFitOptions::default() };
        let fit = fit_custom_family(&family, &[spec], &options).expect("strength and dispersion");
        let point = fit.artifacts.outer_warm_start.expect("the certified outer point").theta;
        let square = unit * unit;
        let dispersion = point[1].exp() / square;
        let excess = excess([dispersion + (-point[0]).exp() / square, dispersion]);
        assert!(excess <= 0.5 / 8.0, "{point:?} at unit {unit}: {excess} above the least value");
    }
}

/// One coefficient under `β ≥ lower`, whose likelihood `2 ln x − x` with
/// `x = β − lower` exists only strictly inside that set. It refuses any β on or
/// below the bound, as the latent survival family refuses a non-positive hazard
/// derivative, and its update hook refuses one below it, as the survival
/// marginal-slope family's does. Every β the solver evaluates is recorded.
#[derive(Clone)]
struct OneBlockBarrierDomainFamily {
    lower: f64,
    evaluated: Arc<std::sync::Mutex<Vec<f64>>>,
}

impl CustomFamily for OneBlockBarrierDomainFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = block_states
            .first()
            .and_then(|state| state.beta.first().copied())
            .ok_or_else(|| "missing coefficient".to_string())?;
        self.evaluated
            .lock()
            .map_err(|error| format!("evaluation record poisoned: {error}"))?
            .push(beta);
        let x = beta - self.lower;
        if !(x > 0.0) {
            return Err(format!(
                "barrier domain requires beta > {}, got {beta}",
                self.lower
            ));
        }
        Ok(FamilyEvaluation {
            log_likelihood: 2.0 * x.ln() - x,
            blockworking_sets: vec![exact_newton_block(
                array![2.0 / x - 1.0],
                array![[2.0 / (x * x)]],
            )],
        })
    }

    fn post_update_block_beta(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
        beta: Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        assert_eq!(beta.len(), block_states[block_idx].beta.len(), "{}", block_spec.name);
        if beta[0] < self.lower {
            return Err(format!("proposed beta {} is below {}", beta[0], self.lower));
        }
        Ok(beta)
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        if block_idx != 0 {
            return Ok(None);
        }
        block_face(block_states, block_idx, block_spec, array![[1.0]], array![self.lower])
    }
}

/// #2714: a warm seed solved under another evaluation's constraints must not get
/// a trial point refused when the point has a nonempty feasible set.
///
/// The latent survival chart moves its derivative guard with θ, so a mode
/// carried from one probe can violate the next probe's guard. The family then
/// refused the start before any inner cycle. The seed must be seated
/// inside the declared set before the family sees it. A seed that is already
/// feasible must reach the family bit for bit.
#[test]
fn infeasible_warm_seed_is_seated_inside_this_evaluations_constraints_2714() {
    let lower = 1.5;
    let cold_start = lower + 1.0;
    let spec = || ParameterBlockSpec {
        initial_beta: Some(array![cold_start]),
        ..spec_from_dense("barrier domain", array![[1.0]])
    };
    let options = BlockwiseFitOptions {
        inner_tol: 1e-10,
        ..BlockwiseFitOptions::default()
    };
    let seed_at = |beta: f64| ConstrainedWarmStart {
        rho: Array1::zeros(0),
        block_beta: vec![array![beta]],
        agreement: None,
    };

    // A seed three units outside the set: the solve must start inside it and
    // reach the interior mode x = 2 without ever handing the family a refused β.
    let infeasible = OneBlockBarrierDomainFamily {
        lower,
        evaluated: Arc::new(std::sync::Mutex::new(Vec::new())),
    };
    let seated = inner_blockwise_fit(
        &infeasible,
        &[spec()],
        &[Array1::zeros(0)],
        &options,
        Some(&seed_at(lower - 3.0)),
    )
    .expect("#2714: a feasible trial point must not be refused for where its warm seed came from");
    assert!(seated.converged, "the seated solve must converge");
    let mode = seated.block_states[0].beta[0];
    assert!(
        (mode - (lower + 2.0)).abs() < 1e-6,
        "the seated solve must reach the barrier mode {}, got {mode}",
        lower + 2.0
    );
    let seen = infeasible.evaluated.lock().expect("evaluation record").clone();
    println!(
        "[2714] infeasible-seed arm: cold start {cold_start}, seed {}, evaluations {seen:?}",
        lower - 3.0
    );
    assert!(!seen.is_empty(), "the family must have been evaluated");
    assert!(
        seen.iter().all(|&beta| beta > lower),
        "the family must never be evaluated outside its constraints: {seen:?}"
    );

    // A seed already inside the set is untouched. Before any seed is installed,
    // the solver probes the declared joint curvature at the spec's cold start
    // (`exact_newton_joint_hessian_with_specs`), and that probe evaluates the
    // family. So the seed is the first β the family sees past the cold start,
    // and it must arrive bit for bit (one run read the probe's 2.5 here).
    let feasible_seed = lower + 2.5;
    let feasible = OneBlockBarrierDomainFamily {
        lower,
        evaluated: Arc::new(std::sync::Mutex::new(Vec::new())),
    };
    let untouched = inner_blockwise_fit(
        &feasible,
        &[spec()],
        &[Array1::zeros(0)],
        &options,
        Some(&seed_at(feasible_seed)),
    )
    .expect("a feasible warm seed must solve");
    assert!(untouched.converged, "the feasible-seed solve must converge");
    let seen = feasible.evaluated.lock().expect("evaluation record").clone();
    println!(
        "[2714] feasible-seed arm: cold start {cold_start}, seed {feasible_seed}, evaluations {seen:?}"
    );
    let first_seeded = seen
        .iter()
        .copied()
        .find(|beta| beta.to_bits() != cold_start.to_bits())
        .expect("the family must have been evaluated past the cold start");
    assert_eq!(
        first_seeded.to_bits(),
        feasible_seed.to_bits(),
        "a feasible seed must reach the family bit for bit, got {first_seeded}"
    );
}

pub(crate) fn certified_test_outer(
    theta: Array1<f64>,
    objective: f64,
) -> gam_solve::rho_optimizer::CertifiedOuterResult {
    assert!(
        !theta.is_empty(),
        "certificate fixture requires one real outer coordinate"
    );
    let dimension = theta.len();
    let cost_center = theta.clone();
    let gradient_center = theta.clone();
    let problem = gam_solve::rho_optimizer::OuterProblem::new(dimension)
        .with_gradient(gam_problem::Derivative::Analytic)
        .with_hessian(gam_problem::Derivative::Analytic)
        .with_disable_fixed_point(true)
        .with_fallback_policy(gam_solve::rho_optimizer::FallbackPolicy::Disabled)
        .with_initial_rho(theta);
    let mut outer_objective = problem.build_objective(
        (),
        move |_: &mut (), point: &Array1<f64>| {
            let displacement = point - &cost_center;
            Ok(objective + displacement.dot(&displacement))
        },
        move |_: &mut (), point: &Array1<f64>| {
            let displacement = point - &gradient_center;
            Ok(gam_problem::OuterEval {
                cost: objective + displacement.dot(&displacement),
                gradient: displacement.mapv(|value| 2.0 * value),
                hessian: Some(Array2::from_shape_fn(
                    (dimension, dimension),
                    |(row, column)| if row == column { 2.0 } else { 0.0 },
                )),
                inner_beta_hint: None,
            })
        },
        None::<fn(&mut ())>,
        None::<
            fn(&mut (), &Array1<f64>) -> Result<gam_problem::EfsEval, gam_problem::EstimationError>,
        >,
    );
    problem
        .run_certified(&mut outer_objective, "custom-family certificate fixture")
        .expect("a real convex outer solve should issue the test certificate")
}

#[test]
pub(crate) fn owned_mode_outer_finalizer_rejects_certified_objective_mismatch() {
    let specs = vec![penalized_coefficient("certified_fixed_rho")];
    let options = BlockwiseFitOptions::default();
    let selected_theta = array![0.0];
    let hyper_layout = test_design_hyper_layout(vec![vec![]]);
    let owned = evaluate_custom_family_joint_hyper_owned(
        &OneBlockIdentityFamily,
        &specs,
        &options,
        &selected_theta,
        &hyper_layout,
        None,
        EvalMode::ValueOnly,
    )
    .expect("the coefficient mode should evaluate before certificate binding");
    let certified_outer = certified_test_outer(selected_theta.clone(), 123.0);

    let error = fit_custom_family_fixed_log_lambdas_from_owned_mode(
        &OneBlockIdentityFamily,
        &specs,
        &options,
        owned.mode,
        &selected_theta,
        &certified_outer,
    )
    .expect_err("a different coefficient objective cannot inherit the outer certificate");

    assert!(
        error
            .to_string()
            .contains("does not belong to the certified outer optimum"),
        "unexpected error: {error}",
    );
}

/// A certified owned-mode fit carries a smoothing correction (#2677). One Gaussian row `y = 1` with
/// noise 1 under one penalty `S = [1]` at `ρ = 0` (`λ = 1`), so the mode is `β̂ = y / (1 + λ) = 1/2`.
///
/// The first-order part is `(V U) V_θ (V U)ᵀ` with `U = λ S β̂ = β̂`. The certificate fixture makes up
/// an outer Hessian of `2`, so `V_θ = 1/2` and the part is `(V β̂)² / 2`.
///
/// The published variance is the average over `λ`, which does not read that Hessian. Every
/// `u = 1/(1 + λ)`, the degrees of freedom, is equally likely. Given `u` the coefficient is
/// `N(u, u)` and the row has variance `1/(1 − u)`, so `w = 1 − u` has the density
/// `√w·exp(−w/2)` on `(0, 1)`, up to a constant. The mean square distance from the mode,
/// `E[u + (u − ½)²]`, is `41/4 − 8·exp(−½)/I` by parts, with `I = ∫₀¹ √w·exp(−w/2) dw`.
#[test]
pub(crate) fn owned_mode_certified_fit_mints_the_smoothing_correction_2677() {
    let specs = vec![penalized_coefficient("owned_mode_correction")];
    let family = OneBlockGaussianFamily { y: array![1.0] };
    let options = BlockwiseFitOptions {
        compute_covariance: true,
        ..BlockwiseFitOptions::default()
    };
    let selected_theta = array![0.0];
    let hyper_layout = test_design_hyper_layout(vec![vec![]]);
    let owned = evaluate_custom_family_joint_hyper_owned(
        &family,
        &specs,
        &options,
        &selected_theta,
        &hyper_layout,
        None,
        EvalMode::ValueOnly,
    )
    .expect("the coefficient mode should evaluate before certificate binding");
    let certified_outer = certified_test_outer(selected_theta.clone(), owned.mode.objective);
    assert_eq!(
        certified_outer.final_hessian(),
        Some(&array![[2.0]]),
        "the certificate fixture publishes its analytic outer Hessian"
    );

    let fit = fit_custom_family_fixed_log_lambdas_from_owned_mode(
        &family,
        &specs,
        &options,
        owned.mode,
        &selected_theta,
        &certified_outer,
    )
    .expect("a certified owned mode assembles a fit");

    assert!(
        fit.smoothing_correction_absence().is_none(),
        "unexpected absence: {:?}",
        fit.smoothing_correction_absence()
    );
    let conditional = fit.beta_covariance().expect("requested covariance")[[0, 0]];
    let beta = fit.beta[0];
    // The inner certificate bounds the stationarity residual `|(1 + λ)β − y|`
    // by `inner_tol`, and the curvature is `1 + λ = 2`.
    assert!(
        (beta - 0.5).abs() <= 0.5 * options.inner_tol,
        "the fixture's mode is y / (1 + lambda) = 1/2, got {beta:.17e}"
    );
    let expected = 0.5 * (conditional * beta).powi(2);
    let first_order = fit
        .smoothing_correction_first_order()
        .expect("a certified owned mode keeps the first-order part")[[0, 0]];
    assert!(
        (first_order - expected).abs() <= 1.0e-12 * expected,
        "first_order={first_order:.17e}, expected={expected:.17e}"
    );

    // `I` as the series of its exponential, integrated term by term.
    let mut coefficient = 1.0;
    let mut integral = 0.0;
    for k in 0..20 {
        integral += coefficient / (f64::from(k) + 1.5);
        coefficient *= -0.5 / f64::from(k + 1);
    }
    let averaged = 10.25 - 8.0 * (-0.5_f64).exp() / integral;
    let corrected = fit
        .beta_covariance_corrected()
        .expect("a certified owned mode publishes the corrected covariance")[[0, 0]];
    assert!(
        (corrected - averaged).abs() <= 1.0e-4 * averaged,
        "corrected={corrected:.17e}, the integral gives {averaged:.17e}"
    );
}

#[test]
pub(crate) fn terminal_mode_binding_rejects_gradient_substitution() {
    let specs = vec![penalized_coefficient("terminal_gradient_identity")];
    let options = BlockwiseFitOptions::default();
    let theta = array![0.0];
    let hyper_layout = test_design_hyper_layout(vec![vec![]]);
    let owned = evaluate_custom_family_joint_hyper_owned(
        &OneBlockIdentityFamily,
        &specs,
        &options,
        &theta,
        &hyper_layout,
        None,
        EvalMode::ValueOnly,
    )
    .expect("terminal coefficient mode fixture");
    let objective = owned.result.objective;
    let certified_outer = certified_test_outer(theta.clone(), objective);
    let substituted = CustomFamilyTerminalMode {
        // The certified gradient is exactly zero, and everything else is the certified mode's.
        gradient: array![1.0],
        mode: owned.mode,
    };

    let error = match bind_certified_custom_family_terminal_mode(substituted, &certified_outer) {
        Ok(_) => panic!("a different terminal gradient cannot inherit the outer certificate"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("gradient does not bitwise match"),
        "unexpected error: {error}",
    );
}

/// #2668 row 30: only an accepted outer iterate seeds the search. A trial the
/// optimizer rejects must not leave its inner mode as the next trial's seed.
/// That made the profiled objective depend on search history, and on row 30 two
/// converged inner modes at one ρ (348.108 and 351.557) alternated under the line
/// search for 360 s. Re-evaluating the incumbent after a rejected trial must
/// reproduce the incumbent's cost bit for bit.
#[test]
pub(crate) fn rejected_outer_trial_never_displaces_the_incumbent_mode_2668() {
    let family = OneBlockGaussianFamily {
        y: array![0.3, -1.1, 0.8, 2.0, -0.4, 1.5],
    };
    let specs = vec![penalized_line("incumbent_seed")];
    let options = BlockwiseFitOptions::default();
    let layout = label_layout(&specs);
    let accepted_steps = Arc::new(AtomicUsize::new(0));
    let mut state = CustomOuterState::with_accepted_steps(None, Arc::clone(&accepted_steps));
    let evaluate = |state: &CustomOuterState, theta: &Array1<f64>| {
        outerobjectivegradienthessian_labeled(
            &family,
            &specs,
            &options,
            &layout,
            theta,
            screened_outer_warm_start(state.warm_cache.as_ref(), theta),
            &gam_problem::RhoPrior::Flat,
            EvalMode::ValueAndGradient,
        )
        .expect("incumbent-seed outer evaluation")
    };

    let incumbent_theta = array![0.5];
    let incumbent = evaluate(&state, &incumbent_theta);
    state.adopt_accepted_steps();
    state.record_first_order_mode(incumbent.warm_start.clone());

    // A trial evaluated with its gradient (a Strong-Wolfe trial or an ARC trial)
    // that the optimizer then rejects: no accepted step is reported.
    let trial_theta = array![3.0];
    let trial = evaluate(&state, &trial_theta);
    state.record_first_order_mode(trial.warm_start.clone());
    state.adopt_accepted_steps();
    assert_eq!(
        state.warm_cache.as_ref().map(|seed| seed.rho.clone()),
        Some(incumbent_theta.clone()),
        "a rejected trial's inner mode must not seed the search",
    );
    let reevaluated = evaluate(&state, &incumbent_theta);
    assert_eq!(
        reevaluated.objective.to_bits(),
        incumbent.objective.to_bits(),
        "re-evaluating the incumbent after a rejected trial must reproduce its cost bit for \
         bit: {:.17e} against {:.17e}",
        reevaluated.objective,
        incumbent.objective,
    );

    // Once the optimizer accepts a trial's step, that trial's mode seeds the search.
    state.record_first_order_mode(trial.warm_start.clone());
    accepted_steps.fetch_add(1, Ordering::Relaxed);
    state.adopt_accepted_steps();
    assert_eq!(
        state.warm_cache.as_ref().map(|seed| seed.rho.clone()),
        Some(trial_theta),
        "an accepted trial's inner mode seeds the search",
    );
}

#[test]
pub(crate) fn returned_mode_finalizer_rejects_another_certificate() {
    let family = SaddleOnTheWay { t: 0.125, lower: None };
    let specs = SaddleOnTheWay::specs();
    let options = BlockwiseFitOptions { compute_covariance: true, ..Default::default() };
    let refusal = |theta: Array1<f64>, certified_theta: Array1<f64>, objective_shift: f64| {
        let selection = evaluate_custom_family_joint_hyper_best_mode_shared(
            &family,
            &specs,
            &options,
            &Array1::zeros(0),
            Arc::new(test_design_hyper_layout(vec![Vec::new(); specs.len()])),
            &[None],
            EvalMode::ValueOnly,
        )
        .expect("the bounded hard case should select a mode");
        let certified_outer =
            certified_test_outer(certified_theta, selection.result.objective + objective_shift);
        fit_custom_family_fixed_log_lambdas_from_mode_selection(
            &family,
            &specs,
            &options,
            selection,
            &theta,
            &certified_outer,
        )
        .expect_err("another optimum's certificate cannot mint the fit")
        .to_string()
    };
    let theta = refusal(array![1.0], array![2.0], 0.0);
    assert!(theta.contains("full hyperparameter vector"), "unexpected error: {theta}");
    let objective = refusal(array![0.0], array![0.0], 1.0);
    assert!(
        objective.contains("does not belong to the certified outer optimum"),
        "unexpected error: {objective}",
    );
}

mod certified_modes;
mod inner_solver_numerics;

mod resolvability_rho_domain_2812;

mod anchored_continuation_2366;

mod joint_hessian_drift_fd_979;

mod residual_summand_floor_2976;
mod walk_endpoint_mode_2627;

mod completion_psi_partials_2945;

// ── `D_β H_Φ`: the Jeffreys curvature's own β-drift (#2765) ─────────────────
//
// The outer criterion folds `H_Φ` into `½ log|H + S_λ + H_Φ|`, so its analytic
// gradient carries `½ tr[(·)⁻¹ D_β H_Φ[v_k]]` beside the likelihood drift
// `D_β H[v_k]`. That term is built by `JeffreysCalculus`, and nothing differenced it
// against the object it claims to differentiate: the shipped coverage is
// laziness/call-count and per-direction-vs-batched agreement, both of which a
// consistently wrong drift passes. This gate closes that, in the same shape as
// the survival lane's `D_β H` gates: difference the family's OWN `H_Φ` along the
// direction.

/// A one-block family whose Jeffreys information genuinely depends on `β`, with
/// exact first and second directional derivatives written out.
///
/// ```text
///   H(β) = [[a + c·β₀²,      e·β₀β₁     ],
///           [   e·β₀β₁,   b + c·β₁²    ]]
/// ```
///
/// `a` and `b` are small so the term acts (the same reason
/// `OuterJeffreysModeCountingFamily` uses `0.5`); under a large information the
/// comparison would be between two zeros.
#[derive(Clone)]
struct BetaDependentJeffreysInformationFamily;

impl BetaDependentJeffreysInformationFamily {
    const A: f64 = 0.5;
    const B: f64 = 0.4;
    const C: f64 = 0.1;
    const E: f64 = 0.02;

    fn beta_of(block_states: &[ParameterBlockState]) -> (f64, f64) {
        let beta = &block_states[0].beta;
        (beta[0], beta[1])
    }

    fn information(b0: f64, b1: f64) -> Array2<f64> {
        array![
            [Self::A + Self::C * b0 * b0, Self::E * b0 * b1],
            [Self::E * b0 * b1, Self::B + Self::C * b1 * b1],
        ]
    }

    /// `∂H/∂β₀` and `∂H/∂β₁`.
    fn information_axes(b0: f64, b1: f64) -> [Array2<f64>; 2] {
        [
            array![[2.0 * Self::C * b0, Self::E * b1], [Self::E * b1, 0.0]],
            array![[0.0, Self::E * b0], [Self::E * b0, 2.0 * Self::C * b1]],
        ]
    }

    /// `∂²H/∂β_a∂β` contracted with `u`, i.e. `D²H[u, e_a]`. Constant in `β`
    /// because `H` is quadratic.
    fn information_second_axes(u: &Array1<f64>) -> [Array2<f64>; 2] {
        [
            array![
                [2.0 * Self::C * u[0], Self::E * u[1]],
                [Self::E * u[1], 0.0]
            ],
            array![
                [0.0, Self::E * u[0]],
                [Self::E * u[0], 2.0 * Self::C * u[1]]
            ],
        ]
    }
}

impl JeffreysThirdInformationDerivative for BetaDependentJeffreysInformationFamily {
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        assert_hook_inputs(block_states, specs, "beta-dependent Jeffreys third drift");
        assert!(
            d_beta_u_flat
                .iter()
                .chain(d_beta_v_flat.iter())
                .all(|value| value.is_finite()),
            "beta-dependent Jeffreys third drift: directions must be finite"
        );
        // `H` is quadratic in beta, so every third derivative vanishes.
        Ok(Some(vec![Array2::zeros((2, 2)); 2]))
    }
}

impl CustomFamily for BetaDependentJeffreysInformationFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        Ok(flat_evaluation(block_states))
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        true
    }

    fn joint_jeffreys_information_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        assert_specs_consistent(specs, "beta-dependent Jeffreys information");
        let (b0, b1) = Self::beta_of(block_states);
        Ok(Some(Self::information(b0, b1)))
    }

    fn joint_jeffreys_information_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_specs_consistent(specs, "beta-dependent Jeffreys drift");
        let (b0, b1) = Self::beta_of(block_states);
        let [axis0, axis1] = Self::information_axes(b0, b1);
        Ok(Some(&axis0 * d_beta_flat[0] + &axis1 * d_beta_flat[1]))
    }

    fn joint_jeffreys_information_directional_derivative_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        assert_specs_consistent(specs, "beta-dependent Jeffreys all-axes drift");
        let (b0, b1) = Self::beta_of(block_states);
        Ok(Some(Self::information_axes(b0, b1).to_vec()))
    }

    fn joint_jeffreys_information_second_directional_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        assert_hook_inputs(block_states, specs, "beta-dependent Jeffreys second drift");
        // `H` is quadratic in beta, so its SECOND directional derivative is
        // constant in beta -- which is a statement about this fixture, not a
        // licence to ignore the state: the assertion above is what says the
        // caller handed a well-formed one.
        Ok(Some(Self::information_second_axes(d_beta_u_flat).to_vec()))
    }

    fn joint_jeffreys_information_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_hook_inputs(block_states, specs, "beta-dependent Jeffreys mixed drift");
        let [axis0, axis1] = Self::information_second_axes(d_beta_u_flat);
        Ok(Some(&axis0 * d_beta_v_flat[0] + &axis1 * d_beta_v_flat[1]))
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn JeffreysThirdInformationDerivative> {
        Some(self)
    }
}

/// A trial point where the family cannot form its Jeffreys information is a
/// refusal of that point, not a Jeffreys value of zero: the #2765 replays fired
/// the zero arm thousands of times per solve at rows whose transformed time
/// derivative was not positive, and every such trial was scored on an objective
/// off from the incumbent's by `|Φ|`.
#[test]
fn the_jeffreys_value_refuses_a_point_whose_information_is_unavailable_2765() {
    #[derive(Clone)]
    struct RefusingJeffreysInformationFamily;
    impl CustomFamily for RefusingJeffreysInformationFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            BetaDependentJeffreysInformationFamily.evaluate(block_states)
        }

        fn joint_jeffreys_term_required(&self) -> bool {
            true
        }

        fn joint_jeffreys_information_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
        ) -> Result<Option<Array2<f64>>, String> {
            let (b0, _) = BetaDependentJeffreysInformationFamily::beta_of(block_states);
            if b0 < 0.0 {
                return Err(format!(
                    "transformed time derivative must be positive: beta[0]={b0}"
                ));
            }
            BetaDependentJeffreysInformationFamily
                .joint_jeffreys_information_with_specs(block_states, specs)
        }
    }

    let family = RefusingJeffreysInformationFamily;
    let specs = vec![jeffreys_seam_spec(2)];
    let z_joint = Array2::<f64>::eye(2);

    let feasible = vec![jeffreys_seam_state(array![0.7, -0.4])];
    let value = JeffreysInformation::at(&family, &feasible, &specs, &z_joint)
        .expect("a feasible point has a Jeffreys value")
        .expect("the family states its information")
        .value();
    assert!(
        value.phi.is_finite() && value.phi != 0.0,
        "phi={}",
        value.phi
    );
    assert!(value.roundoff > 0.0, "roundoff={}", value.roundoff);

    let infeasible = vec![jeffreys_seam_state(array![-0.7, -0.4])];
    let error = JeffreysInformation::at(&family, &infeasible, &specs, &z_joint)
        .err()
        .expect("an unavailable information is a refusal of the point, not Φ = 0");
    assert!(
        error
            .to_string()
            .contains("transformed time derivative must be positive"),
        "{error}"
    );
}

fn active_jeffreys_calculus<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
) -> Arc<JeffreysCalculus<F>> {
    OuterJeffreys::at(family, states, specs)
        .expect("Jeffreys term")
        .expect("an active Jeffreys term")
        .calculus
}

/// `D_β H_Φ[δ]` must match a Richardson-certified central difference of the
/// `H_Φ` the same helper pair produces.
#[test]
fn outer_jeffreys_hphi_drift_matches_a_central_difference_of_hphi_2765() {
    let family = BetaDependentJeffreysInformationFamily;
    let specs = vec![jeffreys_seam_spec(2)];
    let beta = array![0.7, -0.4];
    let direction = array![0.35, 0.22];

    let hphi_at = |t: f64| -> Array2<f64> {
        let states = vec![jeffreys_seam_state(&beta + &(&direction * t))];
        // The drift is `D_β H_Φ`; the mode-response completion does not enter it.
        OuterJeffreys::at(&family, &states, &specs)
            .expect("Jeffreys term")
            .expect("the prior acts under a small information")
            .curvature
    };

    let states = vec![jeffreys_seam_state(beta.clone())];
    let analytic = active_jeffreys_calculus(&family, &states, &specs)
        .first(std::slice::from_ref(&direction), false)
        .expect("drift evaluation")
        .pop()
        .expect("the drift is defined along this direction");

    let h = 1e-3;
    let (coarse_plus, coarse_minus) = (hphi_at(h), hphi_at(-h));
    let (fine_plus, fine_minus) = (hphi_at(0.5 * h), hphi_at(-0.5 * h));
    let scale = analytic
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()))
        .max(1e-12);
    for row in 0..2 {
        for column in 0..2 {
            let coarse = (coarse_plus[[row, column]] - coarse_minus[[row, column]]) / (2.0 * h);
            let fine = (fine_plus[[row, column]] - fine_minus[[row, column]]) / h;
            // Central differences are `O(h²)`: the `h/2` estimate carries a
            // quarter of the coarse remainder, so `(4·fine − coarse)/3` cancels
            // it and `|fine − coarse|/3` bounds what is left.
            let value = (4.0 * fine - coarse) / 3.0;
            let uncertainty = (fine - coarse).abs() / 3.0;
            assert!(
                uncertainty <= 1e-3 * scale,
                "D_beta H_Phi[{row},{column}]: the finite-difference oracle did not \
                 resolve this entry (value={value:.6e} uncertainty={uncertainty:.3e})"
            );
            let gap = (analytic[[row, column]] - value).abs();
            assert!(
                gap <= 1e-6 * scale + 4.0 * uncertainty,
                "D_beta H_Phi[{row},{column}]: analytic={:.9e} fd={value:.9e} \
                 gap={gap:.3e} oracle_uncertainty={uncertainty:.3e}",
                analytic[[row, column]],
            );
        }
    }
}

// ── gam#2905: the complete Jeffreys completion in the outer Hessian ─────────────────────────

/// `DefaultDiagonalExactHookFamily` with its observed Hessian armed as the Jeffreys information
/// and priced in the criterion. `H(β) = Xᵀ·diag(2 + η²)·X`, so `H''[u, v] =
/// Xᵀ·diag(2·(Xu)⊙(Xv))·X` is constant in `β`: every third information derivative and every
/// directional contracted trace vanishes. Near `β = 0` the smallest eigenvalue is a few
/// observations' information, where the prior fades fastest.
#[derive(Clone)]
struct MovingCompletionFamily;

impl MovingCompletionFamily {
    fn design() -> Array2<f64> {
        array![[1.0, 0.5], [0.0, 1.0], [2.0, -1.0]]
    }
}

impl JeffreysThirdInformationDerivative for MovingCompletionFamily {
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        assert_hook_inputs(block_states, specs, "moving completion third drift");
        assert!(
            d_beta_u_flat.iter().chain(d_beta_v_flat.iter()).all(|value| value.is_finite()),
            "moving completion third drift: directions must be finite"
        );
        // The working weight `2 + η²` has no third derivative.
        Ok(Some(vec![Array2::zeros((2, 2)); 2]))
    }
}

impl JeffreysCompletionOuterDerivatives for MovingCompletionFamily {
    fn contracted_trace_hessian_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_hook_inputs(block_states, specs, "moving completion directional contracted trace");
        assert!(
            weight.iter().chain(d_beta_u_flat.iter()).all(|value| value.is_finite()),
            "moving completion directional contracted trace: inputs must be finite"
        );
        Ok(Some(Array2::zeros((2, 2))))
    }

    fn contracted_trace_hessian_second_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
        d_beta_w_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_hook_inputs(block_states, specs, "moving completion second contracted trace");
        assert!(
            weight
                .iter()
                .chain(d_beta_u_flat.iter())
                .chain(d_beta_w_flat.iter())
                .all(|value| value.is_finite()),
            "moving completion second contracted trace: inputs must be finite"
        );
        Ok(Some(Array2::zeros((2, 2))))
    }
}

impl CustomFamily for MovingCompletionFamily {
    /// The fixture's one block is penalized, and the prior is what the test reads.
    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(Array2::eye(2)))
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        DefaultDiagonalExactHookFamily.evaluate(block_states)
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn diagonalworking_weights_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        d_eta: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        DefaultDiagonalExactHookFamily.diagonalworking_weights_directional_derivative(
            block_states,
            block_idx,
            d_eta,
        )
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        DefaultDiagonalExactHookFamily
            .exact_newton_joint_hessiansecond_directional_derivative(block_states, u, v)
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        true
    }

    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_hook_inputs(block_states, specs, "moving completion contracted trace");
        // `⟨W, H''[e_a, e_b]⟩ = Σ_r 2·x_ra·x_rb·(x_rᵀ W x_r)`.
        let design = Self::design();
        let mut out = Array2::<f64>::zeros((2, 2));
        for row in design.rows() {
            let quadratic = row.dot(&weight.dot(&row));
            for a in 0..2 {
                for b in 0..2 {
                    out[[a, b]] += 2.0 * row[a] * row[b] * quadratic;
                }
            }
        }
        Ok(Some(out))
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn JeffreysThirdInformationDerivative> {
        Some(self)
    }

    fn jeffreys_completion_outer_derivatives(
        &self,
    ) -> Option<&dyn JeffreysCompletionOuterDerivatives> {
        Some(self)
    }
}

/// gam#2905 criterion pin. The outer criterion priced on the complete Jeffreys curvature has an
/// analytic outer Hessian that matches central differences of its analytic gradient, and a
/// gradient that matches central differences of its value.
#[test]
pub(crate) fn completion_priced_outer_hessian_matches_central_differences_2905() {
    let mut spec = default_diagonal_exact_hook_spec();
    spec.initial_beta = Some(Array1::zeros(2));
    let specs = [spec];
    let options = BlockwiseFitOptions::default();
    let hyper_layout = test_design_hyper_layout(vec![vec![]]);
    let family = MovingCompletionFamily;
    let evaluate = |rho: f64, mode: EvalMode| {
        evaluate_custom_family_joint_hyper(
            &family,
            &specs,
            &options,
            &array![rho],
            &hyper_layout,
            None,
            mode,
        )
        .expect("completion-priced outer evaluation")
    };
    let rho = 0.3;
    let at = evaluate(rho, EvalMode::ValueGradientHessian);
    assert!(at.inner_converged, "the inner mode must converge");
    let beta = at
        .warm_start
        .block_beta_view(0)
        .expect("block 0 coefficients at the mode")
        .to_owned();
    let eta = specs[0].design.apply(&beta);
    let states = vec![ParameterBlockState { beta, eta }];
    let information = family
        .exact_newton_joint_hessian_with_specs(&states, &specs)
        .expect("information at the mode")
        .expect("diagonal working sets assemble the information");
    let plan = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(
        information.view(),
        Array2::<f64>::eye(2).view(),
    )
    .expect("Jeffreys plan at the mode");
    assert!(plan.is_active(), "the Jeffreys term must act at the mode");
    let analytic_hessian = match &at.outer_hessian {
        Some(hessian) => {
            assert_eq!(hessian.dim(), (1, 1));
            hessian[[0, 0]]
        }
        _ => panic!("the completion-priced criterion must expose an analytic outer Hessian"),
    };
    // Central differences at h, 2h and 4h. The reference is their Richardson extrapolation, and
    // its measured error bar is four times its disagreement with the extrapolation one octave
    // coarser, plus 1e-9 of the reference for a coincidentally small disagreement.
    let step = 1e-4;
    let central = |width: f64| {
        let plus = evaluate(rho + width, EvalMode::ValueAndGradient);
        let minus = evaluate(rho - width, EvalMode::ValueAndGradient);
        (
            (plus.objective - minus.objective) / (2.0 * width),
            (plus.gradient[0] - minus.gradient[0]) / (2.0 * width),
        )
    };
    let (fine, middle, wide) = (central(step), central(2.0 * step), central(4.0 * step));
    let richardson = |fine: f64, middle: f64, wide: f64| {
        let reference = (4.0 * fine - middle) / 3.0;
        let coarse = (4.0 * middle - wide) / 3.0;
        (reference, 4.0 * (reference - coarse).abs() + 1e-9 * reference.abs())
    };
    let (gradient_reference, gradient_bar) = richardson(fine.0, middle.0, wide.0);
    let (hessian_reference, hessian_bar) = richardson(fine.1, middle.1, wide.1);
    eprintln!(
        "[#2905 criterion] gradient analytic={:+.10e} reference={gradient_reference:+.10e} \
         bar={gradient_bar:.3e}; hessian analytic={analytic_hessian:+.10e} \
         reference={hessian_reference:+.10e} bar={hessian_bar:.3e}",
        at.gradient[0]
    );
    assert!(
        hessian_reference.abs() > hessian_bar,
        "the differences do not resolve the outer Hessian (|reference| {:.3e} <= bar \
         {hessian_bar:.3e}), so the pin decides nothing",
        hessian_reference.abs()
    );
    assert!(
        (at.gradient[0] - gradient_reference).abs() <= gradient_bar,
        "completion-priced outer gradient: analytic={} reference={gradient_reference} \
         (gap above the measured bar {gradient_bar:.3e})",
        at.gradient[0]
    );
    assert!(
        (analytic_hessian - hessian_reference).abs() <= hessian_bar,
        "completion-priced outer Hessian: analytic={analytic_hessian} \
         reference={hessian_reference} (gap above the measured bar {hessian_bar:.3e})"
    );
}

/// A Richardson central difference of `along` at `t = 0`, and its measured error bar (gam#2765).
/// Central differences at h, 2h and 4h are extrapolated, and the bar is four times the
/// extrapolation's disagreement with the one an octave coarser, plus 1e-9 of the reference for a
/// coincidentally small disagreement. The step is the cube root of the curvature's relative
/// rounding band, where a central difference's roundoff (band / h) meets its truncation (h²).
fn richardson_derivative_at_zero(along: &dyn Fn(f64) -> f64, spectrum: &[f64]) -> (f64, f64) {
    let largest = spectrum
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let step = (gam_linalg::roundoff::symmetric_spectrum_rounding_band(spectrum) / largest).cbrt();
    let central = |width: f64| (along(width) - along(-width)) / (2.0 * width);
    let (fine, middle, wide) = (central(step), central(2.0 * step), central(4.0 * step));
    let reference = (4.0 * fine - middle) / 3.0;
    let coarse = (4.0 * middle - wide) / 3.0;
    (reference, 4.0 * (reference - coarse).abs() + 1e-9 * reference.abs())
}

/// gam#2765 / gam#979: the fold record's `t₃ = vᵀ D_β M[v] v` on a curvature that moves with `β` and
/// carries no completion. `OneBlockQuarticExactFamily` has `h(β) = 1 + c·β²`, so at `β = 0.75` the
/// production third derivative through the joint provider matches a Richardson central difference
/// of the family's own curvature `h(β + t)`, and the record says the complete operator was priced.
#[test]
pub(crate) fn fold_third_derivative_prices_a_moving_curvature_drift_2765() {
    let family = OneBlockQuarticExactFamily {
        linear: 3.0,
        curvature: 0.5,
        second_scale: 1.0,
    };
    let specs = [ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(array![[1.0]])],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.75]),
        ..spec_from_dense("quartic", array![[1.0]])
    }];
    let states_at = |t: f64| {
        let beta = array![0.75 + t];
        let eta = specs[0].design.apply(&beta);
        vec![ParameterBlockState { beta, eta }]
    };
    let curvature = |t: f64| -> f64 {
        let evaluation = family.evaluate(&states_at(t)).expect("the quartic evaluates");
        match &evaluation.blockworking_sets[0] {
            BlockWorkingSet::ExactNewton {
                hessian: SymmetricMatrix::Dense(hessian),
                ..
            } => hessian[[0, 0]],
            _ => panic!("the quartic publishes a dense exact-Newton curvature"),
        }
    };
    let (reference, bar) = richardson_derivative_at_zero(&curvature, &[curvature(0.0)]);
    assert!(
        reference.abs() > bar,
        "the differences do not resolve t3 (|reference| {:.3e} <= bar {bar:.3e})",
        reference.abs()
    );

    let states = states_at(0.0);
    let synced = Arc::new(states.clone());
    let provider = joint_curvature_drifts(&family, &synced, &specs, 1, None);
    let (third, completion) =
        gam_solve::estimate::reml::reml_outer_engine::inner_mode_third_derivative(&provider, &array![1.0])
            .expect("t3 along the curvature's direction");
    eprintln!("[2765 t3] quartic production={third:+.10e} reference={reference:+.10e} bar={bar:.3e}");
    assert_eq!(
        completion,
        gam_solve::estimate::reml::reml_outer_engine::CompletionShare::Priced,
        "a curvature with no completion prices the complete operator"
    );
    assert!(
        (third - reference).abs() <= bar,
        "t3={third} reference={reference} (gap above the measured bar {bar:.3e})"
    );
}

/// [`MovingCompletionFamily`] with its contracted-trace completion and no declared third
/// information derivative.
#[derive(Clone)]
struct MovingCompletionWithoutThirdFamily;

impl JeffreysCompletionOuterDerivatives for MovingCompletionWithoutThirdFamily {
    fn contracted_trace_hessian_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        MovingCompletionFamily.contracted_trace_hessian_directional(
            block_states,
            specs,
            weight,
            d_beta_u_flat,
        )
    }

    fn contracted_trace_hessian_second_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
        d_beta_w_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        MovingCompletionFamily.contracted_trace_hessian_second_directional(
            block_states,
            specs,
            weight,
            d_beta_u_flat,
            d_beta_w_flat,
        )
    }
}

impl CustomFamily for MovingCompletionWithoutThirdFamily {
    /// The fixture's one block is penalized, and the prior is what the test reads.
    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(Array2::eye(2)))
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        MovingCompletionFamily.evaluate(block_states)
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn diagonalworking_weights_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        d_eta: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        MovingCompletionFamily.diagonalworking_weights_directional_derivative(
            block_states,
            block_idx,
            d_eta,
        )
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        MovingCompletionFamily
            .exact_newton_joint_hessiansecond_directional_derivative(block_states, u, v)
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        true
    }

    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        MovingCompletionFamily
            .joint_jeffreys_information_contracted_trace_hessian_with_specs(block_states, specs, weight)
    }

    fn jeffreys_completion_outer_derivatives(
        &self,
    ) -> Option<&dyn JeffreysCompletionOuterDerivatives> {
        Some(self)
    }
}

/// gam#2765 / gam#979: the fold record's `t₃` on a live, moving Jeffreys completion. The
/// `MovingCompletionFamily` mode sits at `β = 0`, where nothing moves along `v`, so the pin searches
/// coefficient states for one where the prior acts and `vᵀ M(β + t·v) v`,
/// `M = H + H_Φ + completion`, is resolved by its central difference along the softest eigenvector.
/// There the production third derivative through the Jeffreys-aware provider matches the difference
/// with the completion priced in the log-determinant drift, and with it carried by the
/// right-hand-side correction. The same family without a declared third information derivative
/// records `NotSupplied` and misses the difference by more than its bar: the positive control that
/// the right-hand-side term is seen. The penalty does not move with `β`, so it drops out.
#[test]
pub(crate) fn fold_third_derivative_prices_the_moving_jeffreys_completion_2765() {
    use gam_solve::estimate::reml::reml_outer_engine::{CompletionShare, inner_mode_third_derivative};
    let mut spec = default_diagonal_exact_hook_spec();
    spec.initial_beta = Some(Array1::zeros(2));
    let specs = [spec];
    let family = MovingCompletionFamily;
    let states_at = |beta: &Array1<f64>| {
        let eta = specs[0].design.apply(beta);
        vec![ParameterBlockState {
            beta: beta.clone(),
            eta,
        }]
    };
    let curvature = |states: &[ParameterBlockState]| -> Option<Array2<f64>> {
        let information = family
            .exact_newton_joint_hessian_with_specs(states, &specs)
            .ok()??;
        let jeffreys = OuterJeffreys::at(&family, states, &specs).ok()??;
        Some(&information + &jeffreys.curvature + &jeffreys.completion)
    };
    let candidates = [
        array![0.4, -0.3],
        array![0.8, 0.5],
        array![-0.6, 0.9],
        array![1.2, -0.7],
        array![0.25, 0.25],
    ];
    let found = candidates.iter().find_map(|beta| {
        let states = states_at(beta);
        let information = family
            .exact_newton_joint_hessian_with_specs(&states, &specs)
            .ok()??;
        let plan = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(
            information.view(),
            Array2::<f64>::eye(2).view(),
        )
        .ok()?;
        if !plan.is_active() {
            return None;
        }
        let (values, vectors) = curvature(&states)?.eigh(faer::Side::Lower).ok()?;
        let softest = (0..values.len()).min_by(|&left, &right| values[left].total_cmp(&values[right]))?;
        let direction = vectors.column(softest).to_owned();
        let along = |t: f64| {
            let m = curvature(&states_at(&(beta + &(&direction * t))))
                .expect("the completion stays present next to the searched state");
            direction.dot(&m.dot(&direction))
        };
        let (reference, bar) = richardson_derivative_at_zero(&along, values.as_slice()?);
        (reference.abs() > bar).then(|| (beta.clone(), direction, reference, bar))
    });
    let Some((beta, direction, reference, bar)) = found else {
        panic!("no searched state has a resolved t3 under the prior, so the pin decides nothing");
    };

    let states = states_at(&beta);
    let total = 2;
    let synced = Arc::new(states.clone());
    let supplied = active_jeffreys_calculus(&family, &states, &specs);
    let declined = active_jeffreys_calculus(&MovingCompletionWithoutThirdFamily, &states, &specs);
    let arms: [(&str, Arc<dyn JeffreysDrifts>, bool); 3] = [
        ("priced in the drift", supplied.clone(), true),
        ("carried by the right-hand side", supplied, false),
        ("not supplied", declined, false),
    ];
    for (arm, drifts, completion_priced) in arms {
        let base = joint_curvature_drifts(&family, &synced, &specs, total, None);
        let provider = JeffreysAwareJointDerivatives {
            inner: Box::new(base),
            jeffreys: CriterionJeffreysDrifts {
                drifts,
                completion_priced,
                scale: 1.0,
            },
            p: total,
        };
        let (third, completion) =
            inner_mode_third_derivative(&provider, &direction).expect("t3 along the softest direction");
        eprintln!(
            "[2765 t3] completion arm={arm} beta={beta} status={completion:?} production={third:+.10e} \
             reference={reference:+.10e} bar={bar:.3e}"
        );
        if arm == "not supplied" {
            assert_eq!(completion, CompletionShare::NotSupplied, "{arm}");
            assert!(
                (third - reference).abs() > bar,
                "positive control: without the completion's motion t3={third} stays within the bar \
                 {bar:.3e} of the reference {reference}, so the pin cannot see the right-hand-side term"
            );
        } else {
            assert_eq!(completion, CompletionShare::Priced, "{arm}");
            assert!(
                (third - reference).abs() <= bar,
                "{arm}: t3={third} reference={reference} (gap above the measured bar {bar:.3e})"
            );
        }
    }
}

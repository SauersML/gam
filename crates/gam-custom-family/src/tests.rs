#![cfg(test)]
//! Unit tests for the custom-family blockwise carrier, and the fixtures its submodules share.

use super::*;
use crate::test_support::{
    certified_mode, exact_newton_block, label_layout, outerobjectivegradienthessian_labeled,
    penalized_coefficient,
};
use approx::assert_relative_eq;
use gam_linalg::matrix::SymmetricMatrix;
use gam_problem::test_support::spec_from_dense;
use ndarray::array;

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

// What a mock family or workspace checks of the geometry the solver hands it: a canned answer
// would hide a malformed call.

/// Unique block names, and offsets that match their designs.
pub(crate) fn assert_specs_consistent(specs: &[ParameterBlockSpec], context: &str) {
    if let Err(reason) = validate_blockspec_consistency(specs) {
        panic!("{context}: inconsistent parameter block specs: {reason}");
    }
}

/// Finite coefficients and a finite linear predictor in every block.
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

pub(crate) fn assert_direction_finite(direction: &Array1<f64>, context: &str) {
    assert!(
        direction.iter().all(|value| value.is_finite()),
        "{context}: probe direction must be finite"
    );
}

/// A joint curvature spans every block's coefficients.
pub(crate) fn assert_joint_dim(block_states: &[ParameterBlockState], order: usize, context: &str) {
    assert_states_finite(block_states, context);
    let total: usize = block_states.iter().map(|state| state.beta.len()).sum();
    assert_eq!(
        total, order,
        "{context}: joint curvature of order {order} does not span the {total} coefficients it \
         was evaluated at"
    );
}

/// So does the direction of its derivative.
pub(crate) fn assert_joint_direction(
    block_states: &[ParameterBlockState],
    d_beta_flat: &Array1<f64>,
    context: &str,
) {
    assert_direction_finite(d_beta_flat, context);
    assert_joint_dim(block_states, d_beta_flat.len(), context);
}

/// A ψ index names an axis of the layout that comes with it.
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

/// The inequality face `aβ ≥ b` that a family returns for `block_idx`, in that block's coefficients.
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
pub(crate) fn joint_penalty_subspace_refuses_an_indefinite_laplace_precision_3303() {
    // `M = diag(4, 3, −4.577, 0)`. Its negative eigenvalue is material, so there is no Laplace
    // approximation at this saddle, and `log|M₊|` in its place would hide that (#3303).
    let penalty = Array2::from_diag(&array![1.0, 1.0, 1.0, 0.0]);
    let h = Array2::from_diag(&array![3.0, 2.0, -5.577, 0.0]);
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
    // The stiff curvature `1e17` puts the rounding band `p·ε·‖M‖₂` at `88.8`, so of the sum's
    // eigenvalues `1e3` is resolved and `0.5` and `0.25` are not. `S_λ` has rank 3 and `M ⪰ S_λ`,
    // so the top three count (#2901).
    let penalty = Array2::from_diag(&array![1.0, 1.0, 0.5, 0.0]);
    let h = Array2::from_diag(&array![1.0e17, 999.0, 0.0, 0.25]);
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

/// gam#2894: on an active face the criterion prices `log|Zᵀ M Z|` and the kernel differentiates
/// it. `M` is positive definite on the face and has an eigenvalue near `−1.02` off it, where the
/// face normal is no eigenvector, so the full space has to refuse the same point (gam#3303).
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

/// A quartic whose workspace serves a NaN curvature. The dense curvature it declares beside the
/// workspace is not to be formed, so asking for it is an error.
#[derive(Clone)]
struct NonFiniteWorkspaceFamily;

struct NonFiniteWorkspace;

impl ExactNewtonJointHessianWorkspace for NonFiniteWorkspace {
    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(array![[f64::NAN]]))
    }

    fn directional_derivative(&self, direction: &Array1<f64>) -> Result<Option<Array2<f64>>, String> {
        assert_direction_finite(direction, "non-finite workspace drift");
        Ok(None)
    }
}

impl CustomFamily for NonFiniteWorkspaceFamily {
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        OneBlockQuarticExactFamily { second_scale: 1.0 }.evaluate(block_states)
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_dim(block_states, 1, "declared curvature");
        Err("the declared curvature is not to be formed beside a workspace".to_string())
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        assert_hook_inputs(states, specs, "non-finite workspace construction");
        Ok(Some(Arc::new(NonFiniteWorkspace)))
    }

    fn inner_coefficient_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        assert_specs_consistent(specs, "non-finite workspace availability");
        true
    }
}

/// #979, gam#1088: a NaN in the curvature that an inner solve reads off a workspace is refused
/// where the solve reads it, in a direct solve and inside an owned joint-hyper evaluation.
#[test]
pub(crate) fn the_inner_prevalidation_refuses_a_non_finite_consumed_source_in_a_direct_and_an_owned_search_979() {
    let specs = [quartic_spec()];
    let options = quartic_options();
    let refusal = "joint Newton Hessian source: matrix contains non-finite values";
    let family = NonFiniteWorkspaceFamily;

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
}

/// The Jeffreys term on an information that is linear in β, with `drift(a) = ∂H/∂β_a`. The mixed
/// ψβ derivatives come from the exact ψ workspace alone.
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

/// `∂_ψH` of [`MovingInformation`].
fn moved_information(psi: usize) -> Array2<f64> {
    seeded_symmetric(7.0 + 2.0 * psi as f64)
}

/// `∂_ψ∂_ψH` of [`MovingInformation`].
fn twice_moved_information(psi_i: usize, psi_j: usize) -> Array2<f64> {
    seeded_symmetric(40.0 + (psi_i + psi_j) as f64).mapv(|value| 0.5 * value)
}

/// The ψ workspace of a likelihood whose value and score do not move along its two ψ axes, so the
/// coordinates hold the Jeffreys term's motion alone. With `contracts` it contracts the tensors
/// `{∂_ψ D_βH[e_a]}` itself and must not be asked for them.
struct MovingInformation {
    contracts: bool,
}

impl ExactNewtonJointPsiWorkspace for MovingInformation {
    fn first_order_terms_all(&self) -> Result<Option<Vec<ExactNewtonJointPsiTerms>>, String> {
        let terms = |psi| ExactNewtonJointPsiTerms {
            hessian_psi: moved_information(psi),
            ..ExactNewtonJointPsiTerms::zeros(3)
        };
        Ok(Some(vec![terms(0), terms(1)]))
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        Ok(Some(ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi: 0.0,
            score_psi_psi: Array1::zeros(3),
            hessian_psi_psi: twice_moved_information(psi_i, psi_j),
            hessian_psi_psi_operator: None,
        }))
    }

    fn hessian_directional_derivative(
        &self,
        psi_index: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        assert!(!self.contracts, "a workspace that contracts the axis tensors forms none");
        let mut derivative = Array2::<f64>::zeros((3, 3));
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
            (0..3)
                .map(|axis| seeded_symmetric(60.0 + (psi_i + psi_j) as f64 + 1.3 * axis as f64))
                .collect(),
        ))
    }

    fn all_beta_axes_contractions(
        &self,
    ) -> Option<&dyn gam_problem::ExactNewtonJointPsiAxisContractions> {
        if self.contracts { Some(self) } else { None }
    }
}

impl gam_problem::ExactNewtonJointPsiAxisContractions for MovingInformation {
    fn hessian_all_beta_axes_contractions(
        &self,
        kernels: &dyn Fn() -> Vec<Array2<f64>>,
        mixed_weights: &[Array2<f64>],
    ) -> Result<Option<Vec<(Array2<f64>, Array1<f64>)>>, String> {
        let kernels = kernels();
        let contracted = mixed_weights.iter().enumerate().map(|(psi, weight)| {
            let along = |axis, matrix: &Array2<f64>| (mixed_axis_tensor(psi, axis) * matrix).sum();
            (
                Array2::from_shape_fn((3, 3), |(a, b)| along(a, &kernels[b])),
                Array1::from_shape_fn(3, |a| along(a, weight)),
            )
        });
        Ok(Some(contracted.collect()))
    }
}

/// The point at which the two tests below read [`MovingInformation`], and its two ψ axes.
fn moving_information_point()
-> (Vec<ParameterBlockSpec>, Vec<ParameterBlockState>, CustomFamilyHyperLayout) {
    let specs = vec![spec_from_dense("moving-information", array![[1.0, 0.5, -0.25]])];
    let states = vec![ParameterBlockState {
        eta: array![0.075],
        beta: array![0.2, -0.1, 0.3],
    }];
    let layout = CustomFamilyHyperLayout::new(vec![Vec::new()], vec![0, 1], array![0.0, 0.0])
        .expect("two explicit family axes");
    (specs, states, layout)
}

/// gam#979: a workspace that contracts `{∂_ψ D_βH[e_a]}` itself gives the explicit ψ motion of the
/// Jeffreys score and curvature that the formed tensors give, and nobody forms them.
#[test]
pub(crate) fn contracted_explicit_jeffreys_psi_route_matches_materialized_route_979() {
    fn largest<'v>(values: impl IntoIterator<Item = &'v f64>) -> f64 {
        values.into_iter().fold(0.0_f64, |most, value| most.max(value.abs()))
    }
    let coordinates = |contracts: bool| {
        let (specs, states, layout) = moving_information_point();
        let workspace = Arc::new(MovingInformation { contracts });
        psi_coordinates(&soft_information_family(), &states, &specs, layout, workspace, false)
            .expect("explicit-psi Jeffreys coordinates")
            .coords
    };
    let (formed, contracted) = (coordinates(false), coordinates(true));
    assert_eq!((formed.len(), contracted.len()), (2, 2));
    for (psi, (formed, contracted)) in formed.iter().zip(&contracted).enumerate() {
        assert!(
            (formed.a - contracted.a).abs() <= 1e-12 * formed.a.abs().max(1.0),
            "psi axis {psi}: value {} against {}",
            contracted.a,
            formed.a
        );
        let (scale, gap) = (largest(&formed.g), largest(&(&formed.g - &contracted.g)));
        assert!(scale > 1e-8, "psi axis {psi}: the score has no explicit motion");
        assert!(gap <= 1e-10 * scale, "psi axis {psi}: the scores differ by {gap:e} of {scale:e}");
        let [formed, contracted] = [formed, contracted]
            .map(|coordinate| coordinate.drift.dense.as_ref().expect("a dense drift"));
        let explicit = largest(&(formed - &moved_information(psi)));
        assert!(explicit > 1e-8, "psi axis {psi}: the curvature has no explicit motion");
        let (scale, gap) = (largest(formed), largest(&(formed - contracted)));
        assert!(gap <= 1e-10 * scale, "psi axis {psi}: the drifts differ by {gap:e} of {scale:e}");
    }
}

/// The explicit ψ derivatives of `−Φ`, `Φ = ½ log|Z_Jᵀ H Z_J|₊`, are the central differences of
/// `Φ` along the information's own ψ motion, for one axis and for a pair (gam#4313).
#[test]
pub(crate) fn jeffreys_psi_motion_is_the_derivative_of_its_log_determinant_4313() {
    const PSI: usize = 2;
    let family = soft_information_family();
    let information = &family.information;
    let (specs, states, layout) = moving_information_point();
    let workspace = Arc::new(MovingInformation { contracts: false });
    let bundle = psi_coordinates(&family, &states, &specs, layout, workspace, true)
        .expect("explicit-psi Jeffreys coordinates");
    let pairs = bundle.ext_ext_fn.expect("psi pairs");

    let z = build_joint_jeffreys_subspace(&family, &specs)
        .expect("Jeffreys span")
        .expect("Jeffreys span present");
    let phi = |psi: [f64; PSI]| {
        let mut h = information.clone();
        for k in 0..PSI {
            h.scaled_add(psi[k], &moved_information(k));
            for l in 0..PSI {
                h.scaled_add(0.5 * psi[k] * psi[l], &twice_moved_information(k, l));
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

pub(crate) fn default_diagonal_exact_hook_spec() -> ParameterBlockSpec {
    ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(2))],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.2, -0.1]),
        ..spec_from_dense("default_exact", MovingCompletionFamily::design())
    }
}

#[test]
pub(crate) fn nonconverged_inner_refuses_profile_derivatives() {
    // One Newton step cannot reach the mode of a quartic.
    let result = evaluate_custom_family_joint_hyper(
        &OneBlockQuarticExactFamily { second_scale: 1.0 },
        &[quartic_spec()],
        &BlockwiseFitOptions {
            inner_max_cycles: 1,
            ..BlockwiseFitOptions::default()
        },
        &array![0.0],
        &test_design_hyper_layout(vec![vec![]]),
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

/// `ℓ(β) = 3β − β²/2 − β⁴/24`, whose curvature `h(β) = 1 + β²/2` moves with `β`. It reports
/// `second_scale` times the second derivative of `h`.
#[derive(Clone)]
struct OneBlockQuarticExactFamily {
    second_scale: f64,
}

fn quartic_spec() -> ParameterBlockSpec {
    ParameterBlockSpec {
        initial_beta: Some(array![0.75]),
        ..penalized_coefficient("quartic")
    }
}

fn quartic_options() -> BlockwiseFitOptions {
    BlockwiseFitOptions {
        inner_tol: 1e-11,
        ..BlockwiseFitOptions::default()
    }
}

impl CustomFamily for OneBlockQuarticExactFamily {
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = block_states[0].beta[0];
        Ok(FamilyEvaluation {
            log_likelihood: 3.0 * beta - 0.5 * beta * beta - beta.powi(4) / 24.0,
            blockworking_sets: vec![exact_newton_block(
                array![3.0 - beta - beta.powi(3) / 6.0],
                array![[1.0 + 0.5 * beta * beta]],
            )],
        })
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!(block_idx, 0);
        Ok(Some(array![[block_states[0].beta[0] * direction[0]]]))
    }

    fn exact_newton_hessian_second_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!(block_idx, 0);
        assert_states_finite(block_states, "quartic second directional derivative");
        Ok(Some(array![[self.second_scale * u[0] * v[0]]]))
    }
}

/// The second derivative that a block gives of its own curvature reaches the outer Hessian through
/// the default joint hooks. With it the outer Hessian is the derivative of the outer gradient at a
/// mode that moves with the strength, and a family that reports zero misses that by 0.037.
#[test]
pub(crate) fn generic_single_block_fallback_includes_nonzero_d2h_drift() {
    let evaluate = |second_scale: f64, rho: f64, mode: EvalMode| {
        evaluate_custom_family_joint_hyper(
            &OneBlockQuarticExactFamily { second_scale },
            &[quartic_spec()],
            &quartic_options(),
            &array![rho],
            &test_design_hyper_layout(vec![vec![]]),
            None,
            mode,
        )
        .expect("the quartic's outer criterion")
    };
    let hessian = |second_scale: f64| {
        outer_curvature(&evaluate(second_scale, 0.0, EvalMode::ValueGradientHessian))
    };
    let gradient = |rho: f64| evaluate(1.0, rho, EvalMode::ValueAndGradient).gradient[0];
    let (difference, _) = richardson(gradient, 1e-4);
    let (with, without) = (hessian(1.0), hessian(0.0));
    assert!((with - difference).abs() <= 1e-5, "{with} against the difference {difference}");
    assert!((without - difference).abs() > 1e-2, "{without} against the difference {difference}");
}

#[test]
fn cached_mode_is_corrected_when_the_requested_accuracy_tightens_979() {
    let family = OneBlockQuarticExactFamily { second_scale: 1.0 };
    let specs = [quartic_spec()];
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
    let tight_options = quartic_options();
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

/// One coefficient under `β ≥ lower` with the likelihood `2 ln x − x`, `x = β − lower`, which exists
/// only strictly inside that set. The family refuses every other β, as the survival families do,
/// and records the ones it is asked about.
#[derive(Clone)]
struct OneBlockBarrierDomainFamily {
    lower: f64,
    evaluated: Arc<Mutex<Vec<f64>>>,
}

impl CustomFamily for OneBlockBarrierDomainFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = block_states[0].beta[0];
        self.evaluated.lock().expect("evaluation record").push(beta);
        let x = beta - self.lower;
        if !(x > 0.0) {
            return Err(format!("barrier domain requires beta > {}, got {beta}", self.lower));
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

/// #2714: a constraint can move with θ, so a mode carried from one probe can violate the next
/// probe's. Such a seed is seated inside the declared set before the family sees it, and a
/// feasible seed arrives bit for bit.
#[test]
fn infeasible_warm_seed_is_seated_inside_this_evaluations_constraints_2714() {
    let lower = 1.5;
    let cold_start = lower + 1.0;
    let solve = |seed: f64| {
        let evaluated = Arc::new(Mutex::new(Vec::new()));
        let family = OneBlockBarrierDomainFamily { lower, evaluated: Arc::clone(&evaluated) };
        let spec = ParameterBlockSpec {
            initial_beta: Some(array![cold_start]),
            ..spec_from_dense("barrier domain", array![[1.0]])
        };
        let options = BlockwiseFitOptions {
            inner_tol: 1e-10,
            ..BlockwiseFitOptions::default()
        };
        let warm = ConstrainedWarmStart {
            rho: Array1::zeros(0),
            block_beta: vec![array![seed]],
            agreement: None,
        };
        let solved =
            inner_blockwise_fit(&family, &[spec], &[Array1::zeros(0)], &options, Some(&warm))
                .expect("a feasible point must not be refused for where its warm seed came from");
        assert!(solved.converged, "the solve seeded at {seed} must converge");
        let seen = evaluated.lock().expect("evaluation record").clone();
        (solved.block_states[0].beta[0], seen)
    };

    let (mode, seen) = solve(lower - 3.0);
    assert!((mode - (lower + 2.0)).abs() < 1e-6, "the barrier's mode is {}, got {mode}", lower + 2.0);
    assert!(!seen.is_empty(), "the family must have been evaluated");
    assert!(
        seen.iter().all(|&beta| beta > lower),
        "the family must never be evaluated outside its constraints: {seen:?}"
    );

    // The solver evaluates the family at the cold start first; the seed comes next.
    let feasible = lower + 2.5;
    let (_, seen) = solve(feasible);
    let first_seeded = seen.iter().copied().find(|beta| beta.to_bits() != cold_start.to_bits());
    assert_eq!(first_seeded.map(f64::to_bits), Some(feasible.to_bits()), "{seen:?}");
}

#[derive(Clone)]
pub(crate) struct OneBlockConstrainedExactFamily {
    pub(crate) target: f64,
    pub(crate) lower: f64,
}

impl CustomFamily for OneBlockConstrainedExactFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let residual = self.target - block_states[0].beta[0];
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * residual * residual,
            blockworking_sets: vec![exact_newton_block(array![residual], array![[1.0]])],
        })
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

/// A quadratic likelihood centred at −1 under `β ≥ 0`: the fit publishes the mean and the variance
/// of the truncated posterior and keeps the mode on its bound. With or without an outer search, the
/// log-likelihood it reports is that of the published mean, and the mode's stands beside the mode
/// (gam#2921).
#[test]
pub(crate) fn fixed_constrained_fit_reports_truncated_mean_and_retains_boundary_mode() {
    let family = OneBlockConstrainedExactFamily {
        target: -1.0,
        lower: 0.0,
    };
    let specs = [ParameterBlockSpec {
        initial_beta: Some(array![0.0]),
        ..spec_from_dense("lower_bounded_quadratic", array![[1.0]])
    }];
    let options = BlockwiseFitOptions {
        compute_covariance: true,
        ..BlockwiseFitOptions::default()
    };
    let fixed = fit_custom_family_fixed_log_lambdas(&family, &specs, &options)
        .expect("certified lower-truncated quadratic fit");
    let searched = fit_custom_family(&family, &specs, &options)
        .expect("certified lower-truncated quadratic fit without smoothing parameters");
    for (route, fit) in [("fixed", &fixed), ("searched", &searched)] {
        let posterior = fit
            .geometry
            .as_ref()
            .and_then(|geometry| geometry.constrained_posterior.as_ref())
            .unwrap_or_else(|| panic!("{route}: no constrained-posterior geometry"));
        let at_returned = family
            .log_likelihood_only(&fit.block_states)
            .expect("log-likelihood at the returned states");
        let mode_state = ParameterBlockState {
            beta: posterior.mode.clone(),
            eta: posterior.mode.clone(),
        };
        let at_mode = family
            .log_likelihood_only(&[mode_state])
            .expect("log-likelihood at the mode");
        assert_eq!(fit.log_likelihood.to_bits(), at_returned.to_bits(), "{route}: reported");
        assert_eq!(
            posterior.mode_log_likelihood.map(f64::to_bits),
            Some(at_mode.to_bits()),
            "{route}: kept beside the mode"
        );
        assert_eq!(fit.log_likelihood_at_mode().to_bits(), at_mode.to_bits(), "{route}: at the mode");
        assert!(at_returned < at_mode, "{route}: {at_returned} at the mean, {at_mode} at the mode");
    }

    let posterior = fixed
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .expect("saved exact constrained-posterior geometry");
    assert_eq!(posterior.mode, array![0.0]);
    let center = posterior.unconstrained_center().expect("available constrained posterior centre");
    assert_eq!(center, array![-1.0]);
    let mean = posterior.posterior_mean().expect("available constrained posterior mean");
    assert_eq!(fixed.blocks[0].beta, mean, "the saved coefficient is the posterior mean");
    assert!(mean[0] > 0.0, "the posterior mean is interior, got {}", mean[0]);
    let variance = fixed
        .covariance_conditional
        .as_ref()
        .expect("requested truncated covariance")[[0, 0]];
    assert!(variance > 0.0 && variance < 1.0, "the bound narrows the posterior, got {variance}");
}

/// Two coefficients with the likelihood `−½‖β − target‖²` under `β ≥ 0`. With
/// `target = (1.0, −0.5)` the mode pins `β₂ = 0` and leaves `β₁` free, so a coupling penalty pushes
/// the mode response of the full Hessian off the active face (#2366).
#[derive(Clone)]
pub(crate) struct TwoCoefConstrainedExactFamily {
    pub(crate) target: Array1<f64>,
}

impl CustomFamily for TwoCoefConstrainedExactFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let residual = &self.target - &block_states[0].beta;
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * residual.dot(&residual),
            blockworking_sets: vec![exact_newton_block(residual, Array2::eye(2))],
        })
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
        block_face(block_states, block_idx, block_spec, Array2::eye(2), Array1::zeros(2))
    }
}

#[derive(Clone)]
pub(crate) struct OneBlockConstrainedNaNHessianFamily;

impl CustomFamily for OneBlockConstrainedNaNHessianFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        assert_states_finite(block_states, "NaN-Hessian family evaluate");
        Ok(FamilyEvaluation {
            log_likelihood: 0.0,
            blockworking_sets: vec![exact_newton_block(array![0.0], array![[f64::NAN]])],
        })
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
        block_face(block_states, block_idx, block_spec, array![[1.0]], array![0.0])
    }
}

#[derive(Clone)]
pub(crate) struct TwoBlockJointConstrainedFamily {
    pub(crate) coupling: f64,
}

impl CustomFamily for TwoBlockJointConstrainedFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta0 = block_states[0].beta[0];
        let beta1 = block_states[1].beta[0];
        let g0 = 1.0 - beta0 - self.coupling * beta1;
        let g1 = 1.0 - beta1 - self.coupling * beta0;
        Ok(FamilyEvaluation {
            log_likelihood: -0.5
                * (beta0 * beta0 + beta1 * beta1 + 2.0 * self.coupling * beta0 * beta1)
                + beta0
                + beta1,
            blockworking_sets: vec![
                exact_newton_block(array![g0], array![[1.0]]),
                exact_newton_block(array![g1], array![[1.0]]),
            ],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let hessian = array![[1.0, self.coupling], [self.coupling, 1.0]];
        assert_joint_dim(block_states, hessian.nrows(), "two-block joint Hessian");
        Ok(Some(hessian))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_direction(block_states, d_beta_flat, "two-block joint Hessian drift");
        Ok(Some(Array2::zeros((2, 2))))
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        if block_idx >= 2 {
            return Ok(None);
        }
        block_face(block_states, block_idx, block_spec, array![[1.0]], array![0.0])
    }
}

#[derive(Clone)]
pub(crate) struct TwoBlockJointActiveFaceFamily {
    pub(crate) coupling: f64,
    pub(crate) target: Array1<f64>,
}

impl CustomFamily for TwoBlockJointActiveFaceFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = array![block_states[0].beta[0], block_states[1].beta[0]];
        let c = self.coupling;
        let resid = &self.target - &beta;
        let h_resid = array![resid[0] + c * resid[1], c * resid[0] + resid[1]];
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * resid.dot(&h_resid),
            blockworking_sets: vec![
                exact_newton_block(array![h_resid[0]], array![[1.0]]),
                exact_newton_block(array![h_resid[1]], array![[1.0]]),
            ],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let hessian = array![[1.0, self.coupling], [self.coupling, 1.0]];
        assert_joint_dim(block_states, hessian.nrows(), "active-face joint Hessian");
        Ok(Some(hessian))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_direction(block_states, d_beta_flat, "active-face joint Hessian drift");
        Ok(Some(Array2::zeros((2, 2))))
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        if block_idx >= 2 {
            return Ok(None);
        }
        block_face(block_states, block_idx, block_spec, array![[1.0]], array![0.0])
    }
}

#[derive(Clone)]
pub(crate) struct TwoBlockPersistentGradientFamily;

impl CustomFamily for TwoBlockPersistentGradientFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta0 = block_states[0].beta[0];
        let beta1 = block_states[1].beta[0];
        Ok(FamilyEvaluation {
            log_likelihood: beta0 + beta1,
            blockworking_sets: vec![
                exact_newton_block(array![1.0], array![[1.0]]),
                exact_newton_block(array![1.0], array![[1.0]]),
            ],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let hessian = array![[1.0, 0.25], [0.25, 1.0]];
        assert_joint_dim(
            block_states,
            hessian.nrows(),
            "persistent-gradient joint Hessian",
        );
        Ok(Some(hessian))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_direction(
            block_states,
            d_beta_flat,
            "persistent-gradient joint Hessian drift",
        );
        Ok(Some(Array2::zeros((2, 2))))
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }
}

/// Two coupled coefficients whose Newton model carries `model_scale` times the objective's
/// curvature. The step and the Newton decrement shrink with that scale while the stationarity
/// residual does not, so the decrement can look converged far from the mode (#2627).
#[derive(Clone)]
struct TwoBlockInexactNewtonModelFamily {
    target: [f64; 2],
    /// The Newton model's curvature as a multiple of the objective's own.
    model_scale: f64,
    /// A lower bound on the second coefficient, which routes every tentative
    /// convergence through the constrained settlement.
    lower_bound: Option<f64>,
    /// The sign the family reports its score with. `-1.0` reports the score
    /// reversed, so every Newton correction climbs the objective and the line
    /// search rejects it.
    score_sign: f64,
}

impl TwoBlockInexactNewtonModelFamily {
    const CURVATURE: [[f64; 2]; 2] = [[1.0, 0.25], [0.25, 1.0]];

    fn curvature_times_error(&self, block_states: &[ParameterBlockState]) -> [f64; 2] {
        let e = [
            block_states[0].beta[0] - self.target[0],
            block_states[1].beta[0] - self.target[1],
        ];
        let c = Self::CURVATURE;
        [
            c[0][0] * e[0] + c[0][1] * e[1],
            c[1][0] * e[0] + c[1][1] * e[1],
        ]
    }
}

impl CustomFamily for TwoBlockInexactNewtonModelFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let e = [
            block_states[0].beta[0] - self.target[0],
            block_states[1].beta[0] - self.target[1],
        ];
        let ce = self.curvature_times_error(block_states);
        let c = Self::CURVATURE;
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * (e[0] * ce[0] + e[1] * ce[1]),
            blockworking_sets: vec![
                exact_newton_block(
                    array![-self.score_sign * ce[0]],
                    array![[self.model_scale * c[0][0]]],
                ),
                exact_newton_block(
                    array![-self.score_sign * ce[1]],
                    array![[self.model_scale * c[1][1]]],
                ),
            ],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let c = Self::CURVATURE;
        let hessian = array![
            [self.model_scale * c[0][0], self.model_scale * c[0][1]],
            [self.model_scale * c[1][0], self.model_scale * c[1][1]]
        ];
        assert_joint_dim(block_states, hessian.nrows(), "inexact-model joint Hessian");
        Ok(Some(hessian))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_direction(block_states, d_beta_flat, "inexact-model joint Hessian drift");
        Ok(Some(Array2::zeros((2, 2))))
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        let Some(bound) = self.lower_bound else {
            return Ok(None);
        };
        if block_idx != 1 {
            return Ok(None);
        }
        block_face(block_states, block_idx, block_spec, array![[1.0]], array![bound])
    }
}

/// What a solve of [`TwoBlockInexactNewtonModelFamily`] has to report.
#[derive(Clone, Copy, PartialEq)]
enum Verdict {
    /// Convergence at no more than twice the residual's tolerance, or none.
    Honest,
    /// Convergence within `cycles`, at no more than half the residual the correction starts from.
    Certified { cycles: usize },
    /// No convergence, or an error.
    Refused,
}

/// #2627: an inner solve certifies a mode on its stationarity residual. The end of the budget and a
/// small Newton decrement certify nothing, a promised correction is taken, and a good point is
/// settled at once instead of being revoked until the budget ends.
#[test]
fn an_inner_solve_certifies_on_its_residual_alone_2627() {
    let near = [0.41, -0.29];
    // Inside the residual's target, with a decrement of nine times the objective's rounding.
    let off = 5e-7;
    let inside = [0.4 + off, -0.3];
    let mode = [0.4, -0.3];
    // Under `y ≥ −0.2` the mode sits on the bound at `x = 0.375`.
    let bound = Some(-0.2);
    let inactive = Some(-10.0);
    let corrected = Verdict::Certified { cycles: 40 };
    let at_once = Verdict::Certified { cycles: 39 };
    for (case, model_scale, score_sign, lower_bound, start, inner_max_cycles, verdict) in [
        ("budget", 4.0, 1.0, None, near, 12, Verdict::Honest),
        ("budget", 4.0, 1.0, inactive, near, 12, Verdict::Honest),
        ("budget", 4.0, 1.0, bound, [0.385, -0.2], 12, Verdict::Honest),
        // The proposal is at the step floor.
        ("step floor", 1e8, 1.0, None, near, 6, Verdict::Honest),
        // The decrement is below the objective's rounding.
        ("decrement resolution", 1e12, 1.0, None, near, 6, Verdict::Honest),
        ("decrement resolution", 1e12, 1.0, inactive, near, 6, Verdict::Honest),
        ("promised correction", 1.0, 1.0, None, inside, 40, corrected),
        ("promised correction", 1.0, 1.0, inactive, inside, 40, corrected),
        ("promised correction", 1.0, 1.0, bound, [0.375 + off, -0.2], 40, corrected),
        // With its score reversed every correction climbs, and the line search rejects it.
        ("rejected correction", 1.0, -1.0, None, inside, 30, Verdict::Refused),
        ("start at the mode", 1.0, 1.0, None, mode, 40, at_once),
        ("start at the mode", 1.0, 1.0, inactive, mode, 40, at_once),
    ] {
        let family = TwoBlockInexactNewtonModelFamily {
            target: mode,
            model_scale,
            lower_bound,
            score_sign,
        };
        let spec = |name: &str, beta: f64| ParameterBlockSpec {
            initial_beta: Some(array![beta]),
            ..spec_from_dense(name, array![[1.0]])
        };
        let options = BlockwiseFitOptions {
            inner_max_cycles,
            inner_tol: 1e-6,
            ..BlockwiseFitOptions::default()
        };
        let outcome = inner_blockwise_fit(
            &family,
            &[spec("first", start[0]), spec("second", start[1])],
            &[Array1::zeros(0), Array1::zeros(0)],
            &options,
            None,
        );
        let result = match outcome {
            Err(_) if verdict == Verdict::Refused => continue,
            Err(error) => panic!("{case}, bound {lower_bound:?}: {error}"),
            Ok(result) => result,
        };
        // On the bound only the free coordinate's stationarity is a residual; the bound's
        // multiplier carries the other one.
        let error = family.curvature_times_error(&result.block_states);
        let pinned = if lower_bound == bound { 0.0 } else { error[1].abs() };
        let residual = error[0].abs().max(pinned);
        let (converged, cycles) = (result.converged, result.cycles);
        let holds = match verdict {
            Verdict::Honest => !converged || residual <= 2e-6,
            Verdict::Certified { cycles: most } => {
                converged && cycles <= most && residual <= 0.5 * off
            }
            Verdict::Refused => !converged,
        };
        assert!(
            holds,
            "{case}, bound {lower_bound:?}: converged={converged} after {cycles} cycles at \
             residual {residual:e}"
        );
    }
}

/// `½(x − t)² + ½(2(x − t)²/t² − 1)·y² + ½y⁴`, whose first Newton step from the origin lands on the
/// strict saddle `(t, 0)` between its two modes `(t, ±1/√2)`.
#[derive(Clone)]
pub(crate) struct OneStepReturnedSaddleFamily {
    pub(crate) target: f64,
    /// An inactive bound `y ≥ bound`, which sends a tentative convergence through the constrained
    /// settlement.
    pub(crate) lower_bound_on_y: Option<f64>,
}

impl OneStepReturnedSaddleFamily {
    pub(crate) fn new(target: f64) -> Self {
        Self { target, lower_bound_on_y: None }
    }

    fn coordinates(states: &[ParameterBlockState]) -> (f64, f64) {
        (states[0].beta[0], states[1].beta[0])
    }

    fn hessian(&self, x: f64, y: f64) -> Array2<f64> {
        let displacement = x - self.target;
        let target_squared = self.target * self.target;
        let shape = -1.0 + 2.0 * displacement * displacement / target_squared;
        array![
            [
                1.0 + 2.0 * y * y / target_squared,
                4.0 * displacement * y / target_squared
            ],
            [4.0 * displacement * y / target_squared, shape + 6.0 * y * y],
        ]
    }
}

impl CustomFamily for OneStepReturnedSaddleFamily {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let (x, y) = Self::coordinates(states);
        let displacement = x - self.target;
        let target_squared = self.target * self.target;
        let shape = -1.0 + 2.0 * displacement * displacement / target_squared;
        let score_x = -displacement * (1.0 + 2.0 * y * y / target_squared);
        let score_y = -(shape * y + 2.0 * y.powi(3));
        let negative_log_likelihood =
            0.5 * displacement * displacement + 0.5 * shape * y * y + 0.5 * y.powi(4);
        let hessian = self.hessian(x, y);
        Ok(FamilyEvaluation {
            log_likelihood: -negative_log_likelihood,
            blockworking_sets: vec![
                exact_newton_block(array![score_x], array![[hessian[(0, 0)]]]),
                exact_newton_block(array![score_y], array![[hessian[(1, 1)]]]),
            ],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let (x, y) = Self::coordinates(states);
        Ok(Some(self.hessian(x, y)))
    }

    /// The value of a β-dependent criterion reads this too, for the response of its
    /// log-determinant (gam#1395).
    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let (x, y) = Self::coordinates(states);
        assert_joint_direction(states, d_beta_flat, "returned-saddle Hessian drift");
        let (dx, dy) = (d_beta_flat[0], d_beta_flat[1]);
        let displacement = x - self.target;
        let target_squared = self.target * self.target;
        let off_diagonal = 4.0 * (dx * y + dy * displacement) / target_squared;
        Ok(Some(array![
            [4.0 * dy * y / target_squared, off_diagonal],
            [
                off_diagonal,
                4.0 * dx * displacement / target_squared + 12.0 * dy * y
            ],
        ]))
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        let Some(bound) = self.lower_bound_on_y else {
            return Ok(None);
        };
        if block_idx != 1 {
            return Ok(None);
        }
        block_face(block_states, block_idx, block_spec, array![[1.0]], array![bound])
    }
}

pub(crate) fn one_step_returned_saddle_specs() -> Vec<ParameterBlockSpec> {
    ["x", "y"]
        .into_iter()
        .map(|name| ParameterBlockSpec {
            initial_beta: Some(array![0.0]),
            ..spec_from_dense(name, array![[1.0]])
        })
        .collect()
}

/// A solve whose budget ends on a strict saddle says so, does not call it a mode, and takes no
/// escape past the budget, also where the constrained certificate finds the saddle (#2627).
#[test]
pub(crate) fn joint_newton_rejects_one_step_stationary_strict_saddle_at_returned_beta() {
    for lower_bound_on_y in [None, Some(-10.0)] {
        let family = OneStepReturnedSaddleFamily { target: 0.125, lower_bound_on_y };
        let result = inner_blockwise_fit(
            &family,
            &one_step_returned_saddle_specs(),
            &[Array1::zeros(0), Array1::zeros(0)],
            &BlockwiseFitOptions {
                inner_max_cycles: 1,
                ..BlockwiseFitOptions::default()
            },
            None,
        )
        .expect("a capped solve reports the point it stopped at");
        assert!(!result.converged, "a strict saddle is not a coefficient mode");
        assert!(
            matches!(
                result.terminal_convergence_state,
                Some(gam_problem::InnerConvergenceTerminalState::JointNewton {
                    resolvable_negative_curvature: true,
                    ..
                })
            ),
            "the refusal must name the negative curvature: {:?}",
            result.terminal_convergence_state,
        );
        let (x, y) = OneStepReturnedSaddleFamily::coordinates(&result.block_states);
        assert!((x - family.target).abs() <= 1.0e-12, "x={x}");
        assert_eq!(y, 0.0, "no escape is applied past the budget");
    }
}

/// `¼(x² − 1)²` from its saddle at zero, where every trial farther than `1e-9` is refused until
/// one near step is accepted. The radius those refusals leave is too small for an escape to show
/// in the objective, and it says nothing about the point reached, which is no mode.
#[test]
pub(crate) fn a_radius_left_by_refusals_does_not_certify_a_saddle() {
    #[derive(Clone)]
    struct DoubleWell {
        near_step_taken: Arc<std::sync::atomic::AtomicBool>,
    }

    impl CustomFamily for DoubleWell {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            let x = states[0].beta[0];
            if x.abs() > 1.0e-9 && !self.near_step_taken.load(Ordering::Relaxed) {
                return Err("too far from the start".to_string());
            }
            if x != 0.0 {
                self.near_step_taken.store(true, Ordering::Relaxed);
            }
            Ok(FamilyEvaluation {
                log_likelihood: -0.25 * (x * x - 1.0).powi(2),
                blockworking_sets: vec![exact_newton_block(
                    array![x - x.powi(3)],
                    array![[3.0 * x * x - 1.0]],
                )],
            })
        }
    }

    let result = inner_blockwise_fit(
        &DoubleWell { near_step_taken: Arc::default() },
        &[spec_from_dense("x", array![[1.0]])],
        &[Array1::zeros(0)],
        &BlockwiseFitOptions::default(),
        None,
    )
    .expect("the solve returns the point it stopped at");
    let x = result.block_states[0].beta[0];
    assert!(result.converged, "x={x}: {:?}", result.terminal_convergence_state);
    assert!((x.abs() - 1.0).abs() <= 1.0e-4, "the solve ended at x={x}");
}

/// `F' = −gap − x²/2 + x³/(6a)` had a mode at 0 until the gap opened, and has its only one near
/// `3a`. From -1 the residual first contracts toward the vanished mode for a dozen cycles, then
/// the walk crosses negative curvature up to `2a` and arrives in the basin of the mode with a
/// residual far above the first ones. That is no stall: the mode is a few Newton steps away.
#[test]
fn a_walk_past_a_vanished_mode_reaches_the_other_one_4592() {
    #[derive(Clone)]
    struct VanishedMode {
        gap: f64,
        a: f64,
    }

    impl CustomFamily for VanishedMode {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            let Self { gap, a } = *self;
            let x = states[0].beta[0];
            Ok(FamilyEvaluation {
                log_likelihood: gap * x + x.powi(3) / 6.0 - x.powi(4) / (24.0 * a),
                blockworking_sets: vec![exact_newton_block(
                    array![gap + x * x / 2.0 - x.powi(3) / (6.0 * a)],
                    array![[x * x / (2.0 * a) - x]],
                )],
            })
        }

        fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
            true
        }
    }

    for (gap, a) in [(1.0e-6, 10.0), (1.0e-8, 10.0), (1.0e-6, 100.0), (1.0e-8, 100.0)] {
        let result = inner_blockwise_fit(
            &VanishedMode { gap, a },
            &[ParameterBlockSpec {
                initial_beta: Some(array![-1.0]),
                ..spec_from_dense("x", array![[1.0]])
            }],
            &[Array1::zeros(0)],
            &BlockwiseFitOptions::default(),
            None,
        )
        .expect("the solve returns the point it stopped at");
        let x = result.block_states[0].beta[0];
        assert!(
            result.converged,
            "gap {gap:e}, a {a}: stopped at x={x}: {:?}",
            result.terminal_convergence_state
        );
        assert!((x - 3.0 * a).abs() <= 1.0e-5 * a, "gap {gap:e}, a {a}: the mode is at x={x}");
        assert!(result.cycles > 16, "the walk must outlast one window of the rate");
    }
}

#[test]
pub(crate) fn joint_newton_recovers_from_returned_strict_saddle_with_remaining_cycles() {
    let family = OneStepReturnedSaddleFamily::new(0.125);
    let specs = one_step_returned_saddle_specs();
    let options = BlockwiseFitOptions::default();
    let result = inner_blockwise_fit(
        &family,
        &specs,
        &[Array1::zeros(0), Array1::zeros(0)],
        &options,
        None,
    )
    .expect("negative curvature at a stationary point gives an escape step");

    assert!(result.converged);
    assert!(result.cycles > 1, "the first step lands on the saddle");
    let (x, y) = OneStepReturnedSaddleFamily::coordinates(&result.block_states);
    assert!((x - family.target).abs() <= 1.0e-12, "x={x}");
    assert!(
        (y.abs() - std::f64::consts::FRAC_1_SQRT_2).abs() <= 1.0e-8,
        "y={y}",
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
        .with_hessian(gam_problem::DeclaredHessianForm::Dense)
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
                hessian: gam_problem::HessianValue::Dense(Array2::from_shape_fn(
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
        &OneBlockGaussianFamily { y: array![1.0] },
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

/// #2668: only an accepted outer iterate seeds the search. Seeded by a trial that the optimizer
/// rejected, the profiled objective depends on the search's history, and two converged modes at one
/// ρ (348.108 and 351.557) alternated under the line search.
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
    let family = OneStepReturnedSaddleFamily::new(0.125);
    let specs = one_step_returned_saddle_specs();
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

mod inner_solver_numerics;

mod resolvability_rho_domain_2812;

mod anchored_continuation_2366;

mod residual_summand_floor_2976;
mod walk_endpoint_mode_2627;

mod completion_psi_partials_2945;

/// A trial point where the family cannot form its Jeffreys information is a refusal of that point.
/// A Jeffreys value of zero there would score the trial on an objective off from the incumbent's by
/// `|Φ|` (#2765).
#[test]
fn the_jeffreys_value_refuses_a_point_whose_information_is_unavailable_2765() {
    #[derive(Clone)]
    struct RefusingJeffreysInformationFamily;
    impl CustomFamily for RefusingJeffreysInformationFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            Ok(flat_evaluation(block_states))
        }

        fn joint_jeffreys_information_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
        ) -> Result<Option<Array2<f64>>, String> {
            assert_hook_inputs(block_states, specs, "refusing Jeffreys information");
            let rate = block_states[0].beta[0];
            if rate < 0.0 {
                return Err(format!("transformed time derivative must be positive: beta[0]={rate}"));
            }
            Ok(Some(array![[0.5, 0.02], [0.02, 0.4]]))
        }
    }

    let specs = [spec_from_dense("information", Array2::eye(2))];
    let at = |beta: Array1<f64>| {
        let states = [ParameterBlockState { eta: beta.clone(), beta }];
        JeffreysInformation::at(&RefusingJeffreysInformationFamily, &states, &specs, &Array2::eye(2))
    };
    let value = at(array![0.7, -0.4])
        .expect("a feasible point has a Jeffreys value")
        .expect("the family states its information")
        .value();
    assert!(value.phi.is_finite() && value.phi != 0.0, "phi={}", value.phi);
    assert!(value.roundoff > 0.0, "roundoff={}", value.roundoff);

    let error = at(array![-0.7, -0.4])
        .err()
        .expect("an unavailable information is a refusal of the point, not Φ = 0");
    assert!(error.to_string().contains("transformed time derivative must be positive"), "{error}");
}

/// A family whose observed Hessian `H(β) = Xᵀ·diag(2 + η²)·X` is its Jeffreys information and is
/// priced in the criterion. `H''[u, v] = Xᵀ·diag(2·(Xu)⊙(Xv))·X` is constant in `β`, so every third
/// information derivative and every directional contracted trace vanishes. Its mode is `β = 0`.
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
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        assert_hook_inputs(block_states, specs, "moving completion third drift");
        assert_direction_finite(u, "moving completion third drift");
        assert_direction_finite(v, "moving completion third drift");
        Ok(Some(vec![Array2::zeros((2, 2)); 2]))
    }
}

impl JeffreysCompletionOuterDerivatives for MovingCompletionFamily {
    fn contracted_trace_hessian_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        u: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_hook_inputs(block_states, specs, "moving completion directional trace");
        assert_direction_finite(u, "moving completion directional trace");
        Ok(Some(Array2::zeros(weight.dim())))
    }

    fn contracted_trace_hessian_second_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        u: &Array1<f64>,
        w: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_hook_inputs(block_states, specs, "moving completion second trace");
        assert_direction_finite(u, "moving completion second trace");
        assert_direction_finite(w, "moving completion second trace");
        Ok(Some(Array2::zeros(weight.dim())))
    }
}

impl CustomFamily for MovingCompletionFamily {
    /// The fixture's one block is penalized, and the prior is what the tests read.
    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(Array2::eye(2)))
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let eta = &block_states[0].eta;
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * eta.dot(eta),
            blockworking_sets: vec![BlockWorkingSet::Diagonal {
                working_response: Array1::zeros(eta.len()),
                working_weights: eta.mapv(|value| 2.0 + value * value),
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
        assert_eq!(block_idx, 0);
        Ok(Some((&block_states[0].eta * d_eta) * 2.0))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_direction(block_states, u, "moving completion second Hessian drift");
        let design = Self::design();
        let weights = design.dot(u) * design.dot(v) * 2.0;
        Ok(Some(design.t().dot(&(&design * &weights.insert_axis(ndarray::Axis(1))))))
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

/// The states of [`default_diagonal_exact_hook_spec`]'s block at `beta`.
fn hook_states(beta: &Array1<f64>) -> Vec<ParameterBlockState> {
    vec![ParameterBlockState {
        eta: MovingCompletionFamily::design().dot(beta),
        beta: beta.clone(),
    }]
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

/// The outer Hessian of a criterion of one strength.
fn outer_curvature(result: &CustomFamilyJointHyperResult) -> f64 {
    let gam_problem::HessianValue::Dense(hessian) = &result.outer_hessian else {
        panic!("the criterion exposes an analytic outer Hessian");
    };
    assert_eq!(hessian.dim(), (1, 1));
    hessian[[0, 0]]
}

/// The derivative of `along` at zero and its error bar. Central differences over `step`, twice and
/// four times that are extrapolated, and the bar is four times the extrapolation's distance to the
/// one an octave coarser, plus 1e-9 of the value for a coincidentally small distance.
fn richardson(along: impl Fn(f64) -> f64, step: f64) -> (f64, f64) {
    let central = |width: f64| (along(width) - along(-width)) / (2.0 * width);
    let (fine, middle, wide) = (central(step), central(2.0 * step), central(4.0 * step));
    let reference = (4.0 * fine - middle) / 3.0;
    let coarse = (4.0 * middle - wide) / 3.0;
    (reference, 4.0 * (reference - coarse).abs() + 1e-9 * reference.abs())
}

/// `D_βH_Φ[δ]`, which the outer gradient carries beside the likelihood's `D_βH[δ]`, is entry by
/// entry the derivative of the `H_Φ` that the criterion prices (#2765).
#[test]
fn outer_jeffreys_hphi_drift_matches_a_central_difference_of_hphi_2765() {
    let family = MovingCompletionFamily;
    let specs = [default_diagonal_exact_hook_spec()];
    let (beta, direction) = (array![0.7, -0.4], array![0.35, 0.22]);
    let curvature = |t: f64| {
        OuterJeffreys::at(&family, &hook_states(&(&beta + &(&direction * t))), &specs)
            .expect("Jeffreys term")
            .expect("the prior acts")
            .curvature
    };
    let analytic = active_jeffreys_calculus(&family, &hook_states(&beta), &specs)
        .first(std::slice::from_ref(&direction), false)
        .expect("drift evaluation")
        .pop()
        .expect("the drift is defined along this direction");
    let scale = analytic.iter().fold(1e-12_f64, |most, value| most.max(value.abs()));
    for ((row, column), &analytic) in analytic.indexed_iter() {
        let (reference, bar) = richardson(|t| curvature(t)[[row, column]], 5e-4);
        assert!(bar <= 1e-3 * scale, "[{row},{column}]: the bar {bar:e} resolves nothing");
        assert!(
            (analytic - reference).abs() <= 1e-6 * scale + bar,
            "D_beta H_Phi[{row},{column}]: {analytic} against the difference {reference} ± {bar:e}"
        );
    }
}

/// gam#2905: where the outer criterion prices the complete Jeffreys curvature, its gradient is the
/// derivative of its value and its outer Hessian that of its gradient.
#[test]
pub(crate) fn completion_priced_outer_hessian_matches_central_differences_2905() {
    let mut spec = default_diagonal_exact_hook_spec();
    spec.initial_beta = Some(Array1::zeros(2));
    let specs = [spec];
    let evaluate = |shift: f64, mode: EvalMode| {
        evaluate_custom_family_joint_hyper(
            &MovingCompletionFamily,
            &specs,
            &BlockwiseFitOptions::default(),
            &array![0.3 + shift],
            &test_design_hyper_layout(vec![vec![]]),
            None,
            mode,
        )
        .expect("completion-priced outer evaluation")
    };
    let at = evaluate(0.0, EvalMode::ValueGradientHessian);
    assert!(at.inner_converged, "the inner mode must converge");
    let beta = at.warm_start.block_beta_view(0).expect("coefficients at the mode").to_owned();
    // Panics where the prior does not act at the mode.
    active_jeffreys_calculus(&MovingCompletionFamily, &hook_states(&beta), &specs);

    let gradient = at.gradient[0];
    let (reference, bar) =
        richardson(|shift| evaluate(shift, EvalMode::ValueAndGradient).objective, 1e-4);
    assert!(
        (gradient - reference).abs() <= bar,
        "outer gradient {gradient} against the difference {reference} ± {bar:e}"
    );
    let hessian = outer_curvature(&at);
    let (reference, bar) =
        richardson(|shift| evaluate(shift, EvalMode::ValueAndGradient).gradient[0], 1e-4);
    assert!(reference.abs() > bar, "the differences do not resolve the outer Hessian");
    assert!(
        (hessian - reference).abs() <= bar,
        "outer Hessian {hessian} against the difference {reference} ± {bar:e}"
    );
}

/// gam#2765, gam#979: the fold record's `t₃ = vᵀ D_βM[v] v`, `M = H + H_Φ + completion`, along the
/// softest eigenvector of `M`, with the completion priced in the log-determinant's drift and with
/// it carried by the right-hand-side correction. Nothing moves along `v` at the family's mode, so
/// the test searches for a state where the central difference resolves `t₃`. The penalty does not
/// move with `β`.
#[test]
pub(crate) fn fold_third_derivative_prices_the_moving_jeffreys_completion_2765() {
    use gam_solve::estimate::reml::reml_outer_engine::{CompletionShare, inner_mode_third_derivative};
    let specs = [default_diagonal_exact_hook_spec()];
    let family = MovingCompletionFamily;
    let curvature = |beta: &Array1<f64>| -> Option<Array2<f64>> {
        let states = hook_states(beta);
        let information = family
            .exact_newton_joint_hessian_with_specs(&states, &specs)
            .ok()??;
        let jeffreys = OuterJeffreys::at(&family, &states, &specs).ok()??;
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
        let (values, vectors) = curvature(beta)?.eigh(Side::Lower).ok()?;
        let softest = (0..values.len()).min_by(|&left, &right| values[left].total_cmp(&values[right]))?;
        let direction = vectors.column(softest).to_owned();
        let along = |t: f64| {
            let moved = curvature(&(beta + &(&direction * t)))
                .expect("the completion stays present next to the searched state");
            direction.dot(&moved.dot(&direction))
        };
        // A central difference's roundoff `band / h` meets its truncation `h²` at this step.
        let spectrum = values.as_slice()?;
        let largest = spectrum.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(spectrum);
        let (reference, bar) = richardson(along, (band / largest).cbrt());
        (reference.abs() > bar).then(|| (beta.clone(), direction, reference, bar))
    });
    let Some((beta, direction, reference, bar)) = found else {
        panic!("no searched state has a resolved t3 under the prior, so the pin decides nothing");
    };

    let states = Arc::new(hook_states(&beta));
    let calculus = active_jeffreys_calculus(&family, &states, &specs);
    for completion_priced in [true, false] {
        let provider = JeffreysAwareJointDerivatives {
            inner: Box::new(joint_curvature_drifts(&family, &states, &specs, 2, None)),
            jeffreys: CriterionJeffreysDrifts {
                drifts: calculus.clone(),
                completion_priced,
                scale: 1.0,
            },
            p: 2,
        };
        let (third, completion) =
            inner_mode_third_derivative(&provider, &direction).expect("t3 along the softest direction");
        assert_eq!(completion, CompletionShare::Priced, "completion_priced={completion_priced}");
        assert!(
            (third - reference).abs() <= bar,
            "completion_priced={completion_priced}: t3={third} against the difference {reference} \
             ± {bar:e}"
        );
    }
}

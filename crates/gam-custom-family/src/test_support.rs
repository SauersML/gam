//! Test-only helpers: the internal outer objective evaluator from one seed, as a
//! dense (objective, gradient, Hessian, warm-start) tuple for finite-difference
//! checks. Kept as a sibling `#[cfg(test)] mod test_support` so the test module
//! reaches it via `super::test_support::...` exactly as before.

use super::*;
use ndarray::{Array1, Array2, array};

pub(crate) fn outerobjectivegradienthessian<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho: &Array1<f64>,
    warm_start: Option<&ConstrainedWarmStart>,
    eval_mode: EvalMode,
) -> Result<(f64, Array1<f64>, Option<Array2<f64>>, ConstrainedWarmStart), String> {
    let result = outerobjectivegradienthessian_internal(
        family,
        specs,
        options,
        penalty_counts,
        rho,
        warm_start,
        eval_mode,
    )
    .map_err(|error| error.to_string())?;
    Ok((
        result.objective,
        result.gradient,
        result.outer_hessian,
        result.warm_start,
    ))
}

/// One outer evaluation solved from one seed and priced in `eval_mode`. Production evaluations
/// publish the lowest mode among several starts ([`evaluate_lowest_mode`], gam#3173); tests that
/// price the criterion at a mode they chose use this.
pub(crate) fn outerobjectivegradienthessian_internal<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho: &Array1<f64>,
    warm_start: Option<&ConstrainedWarmStart>,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let layout = CustomFamilyHyperLayout::of_the_family(specs.len(), Array1::zeros(0))?;
    assert_eq!(penalty_counts, validate_blockspecs(specs)?);
    JointPoint::new(family, specs, options, rho, Arc::new(layout))?
        .evaluated_from(warm_start, eval_mode)
}

/// [`outerobjectivegradienthessian_internal`] at a labeled `rho`: the joint penalty bundle built
/// from the outer ρ, and the evaluation pulled back to the labeled coordinates.
pub(crate) fn outerobjectivegradienthessian_labeled<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
    warm_start: Option<&ConstrainedWarmStart>,
    rho_prior: &gam_problem::RhoPrior,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    OuterCriterion { specs, options, layout, rho_prior, hessian_declared: true }
        .at(family, rho)?
        .evaluated_from(warm_start, eval_mode)
}

/// The outer coordinates of `specs` without joint penalties.
pub(crate) fn label_layout(specs: &[ParameterBlockSpec]) -> PenaltyLabelLayout {
    let counts = validate_blockspecs(specs).expect("valid blocks");
    penalty_label_layout_with_joint(specs, counts, Vec::new()).expect("a valid layout")
}

/// One coefficient with design and penalty 1, at log strength and start 0.
pub(crate) fn penalized_coefficient(name: &str) -> ParameterBlockSpec {
    ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(array![[1.0]])],
        nullspace_dims: vec![0],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.0]),
        ..gam_problem::test_support::spec_from_dense(name, array![[1.0]])
    }
}

/// One block's exact score and observed information.
pub(crate) fn exact_newton_block(gradient: Array1<f64>, hessian: Array2<f64>) -> BlockWorkingSet {
    BlockWorkingSet::ExactNewton {
        gradient,
        hessian: gam_linalg::matrix::SymmetricMatrix::Dense(hessian),
    }
}

/// A certified mode at `block_states` under `penalties`, with `gradient = ∇F`.
pub(crate) fn certified_mode(
    block_states: Vec<ParameterBlockState>,
    penalties: BlockPenaltyRoots,
    likelihood: Array2<f64>,
    gradient: Array1<f64>,
) -> BlockwiseInnerResult {
    let penalty_value = penalties.value(&block_states).value;
    BlockwiseInnerResult {
        block_states,
        gradient,
        curvature: Some(CertifiedCurvature { likelihood, jeffreys: None }),
        jeffreys: None,
        log_likelihood: 0.0,
        penalty_value,
        objective: PenalizedObjective::default(),
        cycles: 1,
        converged: true,
        terminal_convergence_state: None,
        terminal_carrying_block: None,
        penalties,
        joint_workspace: None,
        kkt_residual: None,
        active_constraints: None,
        is_average: false,
        cone_normalizer: None,
    }
}

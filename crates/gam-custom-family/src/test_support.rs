//! Test-only helpers: the internal outer objective evaluator from one seed, as a
//! dense (objective, gradient, Hessian, warm-start) tuple for finite-difference
//! checks. Kept as a sibling `#[cfg(test)] mod test_support` so the test module
//! reaches it via `super::test_support::...` exactly as before.

use super::*;
use ndarray::{Array1, Array2};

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
        gam_problem::RhoPrior::Flat,
        eval_mode,
    )
    .map_err(|error| error.to_string())?;
    Ok((
        result.objective,
        result.gradient,
        result
            .outer_hessian
            .materialize_dense()
            .map_err(|error| error.to_string())?,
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
    rho_prior: gam_problem::RhoPrior,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let hyper_layout = CustomFamilyHyperLayout::new(
        vec![Vec::<CustomFamilyBlockPsiDerivative>::new(); specs.len()],
        Vec::new(),
        Array1::zeros(0),
    )?;
    evaluate_custom_family_hyper_internal(
        family,
        specs,
        options,
        penalty_counts,
        rho,
        &hyper_layout,
        warm_start,
        rho_prior,
        eval_mode,
    )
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
    let physical_rho = expand_labeled_log_lambdas(rho, layout)?;
    // gam#1587: build the per-eval joint penalty bundle from the current outer ρ
    // (each joint spec's λ pulled from its tied outer coordinate) and attach it
    // to the inner-solve options so BOTH the inner β̂ AND the outer evaluator
    // (penalty coords / logdet / operator) see the full-width centered penalty.
    // No joint specs ⇒ `options` is passed through untouched (byte-identical).
    let labeled_options = labeled_options_for_rho(options, specs, layout, rho)?;
    let options = labeled_options.as_ref();
    let base = outerobjectivegradienthessian_internal(
        family,
        specs,
        options,
        &layout.penalty_counts,
        &physical_rho,
        warm_start,
        gam_problem::RhoPrior::Flat,
        eval_mode,
    )?;
    pullback_labeled_outer_eval(base, rho, layout, rho_prior, eval_mode)
        .map_err(CustomFamilyError::from)
}

/// A certified mode at `block_states` under the penalties `s_lambdas`, with `gradient = ∇F`.
pub(crate) fn certified_mode(
    block_states: Vec<ParameterBlockState>,
    s_lambdas: Vec<Array2<f64>>,
    likelihood: Array2<f64>,
    gradient: Array1<f64>,
) -> BlockwiseInnerResult {
    let penalty_value = block_states
        .iter()
        .zip(&s_lambdas)
        .map(|(state, penalty)| 0.5 * state.beta.dot(&penalty.dot(&state.beta)))
        .sum();
    BlockwiseInnerResult {
        solved_inner_tol: 1e-6,
        block_states,
        working: None,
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
        s_lambdas,
        joint_workspace: None,
        kkt_residual: None,
        active_constraints: None,
        cone_normalizer: None,
    }
}

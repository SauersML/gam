use super::*;

pub(crate) fn link_outer_hessian(
    hessian: Option<Array2<f64>>,
    theta_dim: usize,
) -> Result<Array2<f64>, EstimationError> {
    let Some(h) = hessian else {
        crate::bail_invalid_estim!(
            "unified evaluator returned no analytic Hessian in ValueGradientHessian mode"
        );
    };
    if h.dim() != (theta_dim, theta_dim) {
        crate::bail_invalid_estim!(
            "unified evaluator Hessian shape {}x{} != theta_dim {}",
            h.nrows(),
            h.ncols(),
            theta_dim
        );
    }
    Ok(h)
}

/// Evaluate the analytic gradient of the external REML objective.
pub fn evaluate_externalgradient<X>(
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    x: X,
    offset: ArrayView1<'_, f64>,
    s_list: &[BlockwisePenalty],
    opts: &ExternalOptimOptions,
    rho: &Array1<f64>,
) -> Result<Array1<f64>, EstimationError>
where
    X: Into<DesignMatrix>,
{
    with_external_reml_state(
        y,
        w,
        x,
        offset,
        s_list,
        opts,
        rho,
        "evaluate_externalgradient",
        |state, _| state.compute_gradient(rho),
    )
}

/// Evaluate the external outer REML/LAML cost at `rho`.
pub fn evaluate_externalcost<X>(
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    x: X,
    offset: ArrayView1<'_, f64>,
    s_list: &[BlockwisePenalty],
    opts: &ExternalOptimOptions,
    rho: &Array1<f64>,
) -> Result<f64, EstimationError>
where
    X: Into<DesignMatrix>,
{
    with_external_reml_state(
        y,
        w,
        x,
        offset,
        s_list,
        opts,
        rho,
        "evaluate_externalcost",
        |state, conditioning| Ok(state.compute_cost(rho)? + conditioning.criterion_shift()),
    )
}

/// The outer criterion of one fit, for values that have to belong together.
///
/// A fit's criterion is one function of ρ once it has fixed the directions of a block
/// correction (#784). Every `evaluate_external…` call is a criterion of its own, so the
/// difference of two of them is no difference of one function. Two values from here are.
pub struct ExternalCriterion<'c, 'a> {
    state: &'c RemlState<'a>,
    conditioning: &'c ParametricColumnConditioning,
}

impl ExternalCriterion<'_, '_> {
    pub fn cost(&self, rho: &Array1<f64>) -> Result<f64, EstimationError> {
        Ok(self.state.compute_cost(rho)? + self.conditioning.criterion_shift())
    }

    pub fn gradient(&self, rho: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        self.state.compute_gradient(rho)
    }

    pub fn hessian(&self, rho: &Array1<f64>) -> Result<Array2<f64>, EstimationError> {
        self.state.compute_lamlhessian(rho)
    }
}

/// Run `evaluate` on one [`ExternalCriterion`], which fixes what it carries at `first`.
pub fn with_external_criterion<X, R>(
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    x: X,
    offset: ArrayView1<'_, f64>,
    s_list: &[BlockwisePenalty],
    opts: &ExternalOptimOptions,
    first: &Array1<f64>,
    evaluate: impl FnOnce(&ExternalCriterion<'_, '_>) -> Result<R, EstimationError>,
) -> Result<R, EstimationError>
where
    X: Into<DesignMatrix>,
{
    with_external_reml_state(
        y,
        w,
        x,
        offset,
        s_list,
        opts,
        first,
        "with_external_criterion",
        |state, conditioning| {
            state.compute_cost(first)?;
            evaluate(&ExternalCriterion { state, conditioning })
        },
    )
}

/// Build the external REML state exactly as the fitting entry does and run
/// `evaluate` on it at `rho`.
pub(super) fn with_external_reml_state<X, R>(
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    x: X,
    offset: ArrayView1<'_, f64>,
    s_list: &[BlockwisePenalty],
    opts: &ExternalOptimOptions,
    rho: &Array1<f64>,
    context: &str,
    evaluate: impl FnOnce(
        &RemlState<'_>,
        &ParametricColumnConditioning,
    ) -> Result<R, EstimationError>,
) -> Result<R, EstimationError>
where
    X: Into<DesignMatrix>,
{
    let mut specs: Vec<PenaltySpec> = s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
    let x = x.into();
    if let Some(message) = row_mismatch_message(y.len(), w.len(), x.nrows(), offset.len()) {
        crate::bail_invalid_estim!("{}", message);
    }

    let p = x.ncols();
    validate_penalty_specs(&specs, p, context)?;
    let conditioning = ParametricColumnConditioning::for_fit(&x, &mut specs);
    let (canonical, active_nullspace_dims) = gam_terms::construction::canonicalize_penalty_specs(
        &specs,
        &opts.fit.nullspace_dims,
        p,
        context,
    )?;
    if rho.len() != active_nullspace_dims.len() {
        crate::bail_invalid_estim!(
            "rho dimension mismatch: rho_dim={}, active_penalties={}",
            rho.len(),
            active_nullspace_dims.len()
        );
    }

    let (mut cfg, _) = resolved_external_config(opts)?;

    let x_fit = conditioning.apply_to_design(&x);

    // Decide the binomial prior before any inner solve, as the fitting entry
    // does: a separated unpenalized design has no finite flat-prior mode
    // (#2469), so the objective evaluated here is the Jeffreys-prior one the
    // fit optimizes on that design (#3129).
    crate::estimate::prefit::arm_jeffreys_on_prefit_binomial_separation(
        &mut cfg, opts, y, w, &x_fit, &canonical,
    )?;
    let mut reml_state = RemlState::newwith_offset(
        y,
        x_fit,
        w,
        offset,
        canonical,
        p,
        &cfg,
        Some(active_nullspace_dims),
        conditioning.transform_linear_constraints_to_internal(opts.fit.linear_constraints.clone()),
    )?;
    reml_state.set_rho_prior(opts.fit.rho_prior.clone());
    reml_state.set_link_states(
        cfg.link_kind.mixture_state().cloned(),
        cfg.link_kind.beta_logistic_state().copied(),
    );
    // An estimated scale is the one that the search of a fit holds. Taken from the first solve
    // here, it would hold from the second evaluation on, and a gradient evaluated first would not
    // be the slope of the values after it.
    let scale = cfg
        .likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    reml_state.defer_block_correction_admission();
    super::optimizer::freeze_lambda_search_nuisance_at_canonical_anchor(
        &reml_state,
        &scale,
        rho.len(),
        0,
    )?;
    reml_state.admit_block_correction_at_first_evaluation();

    evaluate(&reml_state, &conditioning)
}

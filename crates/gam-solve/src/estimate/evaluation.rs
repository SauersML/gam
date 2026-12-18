use super::*;

/// The gradient at `rho` of the criterion that a fit with these inputs minimizes.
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
    with_external_criterion(y, w, x, offset, s_list, opts, rho, |criterion| criterion.gradient(rho))
}

/// The criterion at `rho` that a fit with these inputs minimizes.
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
    with_external_criterion(y, w, x, offset, s_list, opts, rho, |criterion| criterion.cost(rho))
}

/// The outer criterion of one fit, for values that have to belong together.
///
/// A fit's criterion is one function of ρ once it has fixed what it carries: a frozen
/// dispersion, the directions of a block correction (#784). It fixes them at the first ρ it is
/// evaluated at. Every `evaluate_external…` call is a criterion of its own, so the
/// difference of two of them is no difference of one function. Two values from here are.
pub struct ExternalCriterion<'c, 'a> {
    pub(crate) state: &'c RemlState<'a>,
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

/// Build the state of the criterion as a fit does and run `evaluate` on it, whose first evaluation
/// is to be at `first`.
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
    const CONTEXT: &str = "the external criterion";
    let mut specs: Vec<PenaltySpec> = s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
    let x = x.into();
    if let Some(message) = row_mismatch_message(y.len(), w.len(), x.nrows(), offset.len()) {
        crate::bail_invalid_estim!("{}", message);
    }

    let p = x.ncols();
    validate_penalty_specs(&specs, p, CONTEXT)?;
    let conditioning = ParametricColumnConditioning::for_fit(&x, &mut specs);
    let (canonical, active_nullspace_dims) = gam_terms::construction::canonicalize_penalty_specs(
        &specs,
        &opts.fit.nullspace_dims,
        p,
        CONTEXT,
    )?;
    if first.len() != active_nullspace_dims.len() {
        crate::bail_invalid_estim!(
            "rho dimension mismatch: rho_dim={}, active_penalties={}",
            first.len(),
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

    evaluate(&ExternalCriterion { state: &reml_state, conditioning: &conditioning })
}

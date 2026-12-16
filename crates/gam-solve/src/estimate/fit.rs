use super::external_options::{resolve_external_family, resolved_external_inverse_link};
use super::optimizer::optimize_external_design_with_specs;
use super::*;

/// Fit a design with one smoothing parameter for each block of `s_list`, the
/// search starting at `heuristic_log_lambdas` when it has one value for each.
pub fn fit_gamwith_heuristic_log_lambdas<X>(
    x: X,
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    s_list: &[BlockwisePenalty],
    heuristic_log_lambdas: Option<&[f64]>,
    family: LikelihoodSpec,
    opts: &FitOptions,
) -> Result<UnifiedFitResult, EstimationError>
where
    X: Into<DesignMatrix>,
{
    fit_penalized_design(
        x.into(),
        y,
        weights,
        offset,
        s_list.iter().map(PenaltySpec::from_blockwise_ref).collect(),
        opts.nullspace_dims.clone(),
        heuristic_log_lambdas,
        family,
        opts,
    )
}

/// Fit a design with one smoothing parameter for each penalty in
/// `penalty_specs`, whose null spaces have the dimensions `nullspace_dims`.
pub fn fit_gam_with_penalty_specs<X>(
    x: X,
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    penalty_specs: Vec<PenaltySpec>,
    nullspace_dims: Vec<usize>,
    family: LikelihoodSpec,
    opts: &FitOptions,
) -> Result<UnifiedFitResult, EstimationError>
where
    X: Into<DesignMatrix>,
{
    fit_penalized_design(
        x.into(),
        y,
        weights,
        offset,
        penalty_specs,
        nullspace_dims,
        None,
        family,
        opts,
    )
}

fn fit_penalized_design(
    x: DesignMatrix,
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    specs: Vec<PenaltySpec>,
    nullspace_dims: Vec<usize>,
    heuristic_log_lambdas: Option<&[f64]>,
    family: LikelihoodSpec,
    opts: &FitOptions,
) -> Result<UnifiedFitResult, EstimationError> {
    if x.nrows() == 0 || x.ncols() == 0 {
        crate::bail_invalid_estim!(
            "empty design matrix: cannot fit a model with {} rows and {} columns",
            x.nrows(),
            x.ncols(),
        );
    }
    if let Some(message) = row_mismatch_message(y.len(), weights.len(), x.nrows(), offset.len()) {
        crate::bail_invalid_estim!("{}", message);
    }
    let family = with_link_state(family, opts)?;
    // Judged before the response, so that an unsupported family is reported as
    // one and not as a response outside its support.
    resolve_external_family(&family, Some(opts.firth_bias_reduction))?;
    if let Err(violation) = family
        .response
        .validate_response_support(y.view(), weights.view())
    {
        crate::bail_invalid_estim!(
            "{}; external-design GLM routing accepted the family/link, but the response values are outside that GLM family's support",
            violation
        );
    }
    let result = optimize_external_design_with_specs(
        y,
        weights,
        x,
        offset,
        specs,
        heuristic_log_lambdas,
        &ExternalOptimOptions {
            sas_link: effective_sas_link_for_family(&family, opts.sas_link),
            family,
            latent_cloglog: opts.latent_cloglog,
            mixture_link: opts.mixture_link.clone(),
            optimize_mixture: opts.optimize_mixture,
            optimize_sas: opts.optimize_sas,
            compute_inference: opts.compute_inference,
            skip_rho_posterior_inference: opts.skip_rho_posterior_inference,
            max_iter: opts.max_iter,
            tol: opts.tol,
            nullspace_dims,
            linear_constraints: opts.linear_constraints.clone(),
            firth_bias_reduction: Some(opts.firth_bias_reduction),
            rho_prior: opts.rho_prior.clone(),
            persistent_warm_start_store: opts.persistent_warm_start_store.clone(),
        },
    )?;
    let mut fit = UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
        blocks: vec![FittedBlock {
            beta: result.beta,
            role: BlockRole::Mean,
            edf: result.inference.as_ref().map_or(0.0, |inf| inf.edf_total),
            lambdas: result.lambdas.clone(),
        }],
        training_sample_size: crate::model_types::weighted_row_count(weights),
        training_response_fingerprint: Some(crate::model_types::training_response_fingerprint(&[
            y, weights,
        ])),
        log_lambdas: result.log_lambdas,
        lambdas: result.lambdas,
        likelihood_family: Some(result.likelihood_family),
        likelihood_scale: result.likelihood_scale,
        log_likelihood_normalization: result.log_likelihood_normalization,
        log_likelihood: result.log_likelihood,
        deviance: result.deviance,
        reml_score: result.reml_score,
        stable_penalty_term: result.stable_penalty_term,
        penalized_objective: result.reml_score,
        used_device: result.used_device,
        outer_iterations: result.iterations,
        outer_converged: result.outer_converged,
        outer_gradient_norm: Some(result.finalgrad_norm),
        standard_deviation: result.standard_deviation,
        covariance_conditional: result.covariance_conditional,
        covariance_corrected: result.covariance_corrected,
        inference: result.inference,
        fitted_link: result.fitted_link,
        geometry: result.geometry,
        block_states: Vec::new(),
        pirls_status: result.pirls_status,
        max_abs_eta: result.max_abs_eta,
        constraint_kkt: result.constraint_kkt,
        // The accept fit is the inner solve the result reports.
        inner_cycles: result
            .artifacts
            .pirls
            .as_ref()
            .map_or(0, |pirls| pirls.iteration),
        artifacts: result.artifacts,
    })?;
    fit.outer_cost_evals = result.outer_cost_evals;
    fit.inner_pirls_solves = result.inner_pirls_solves;
    Ok(fit)
}

/// `family` with the state of the parameterized link `opts` supplies, so that it
/// travels with the fit to prediction, storage and summaries.
///
/// A link option on a family that declares another link is refused: it would
/// change the model the caller asked for.
fn with_link_state(
    family: LikelihoodSpec,
    opts: &FitOptions,
) -> Result<LikelihoodSpec, EstimationError> {
    use InverseLink::{BetaLogistic, LatentCLogLog, Mixture, Sas, Standard};
    if opts.mixture_link.is_some() && opts.sas_link.is_some() {
        crate::bail_invalid_estim!("mixture_link and sas_link cannot both be set");
    }
    let sas_link = effective_sas_link_for_family(&family, opts.sas_link);
    let (option, applies) = if opts.mixture_link.is_some() {
        (
            "mixture_link",
            matches!(
                family.link,
                Standard(StandardLink::Logit | StandardLink::Probit | StandardLink::CLogLog)
                    | Mixture(_)
            ),
        )
    } else if opts.latent_cloglog.is_some() {
        (
            "latent_cloglog",
            matches!(
                family.link,
                Standard(StandardLink::CLogLog) | LatentCLogLog(_)
            ),
        )
    } else if sas_link.is_some() {
        ("sas_link", matches!(family.link, Sas(_) | BetaLogistic(_)))
    } else {
        return Ok(family);
    };
    if !(applies && family.is_binomial()) {
        crate::bail_invalid_estim!(
            "{option} does not apply to the {} family",
            family.pretty_name()
        );
    }
    let link = resolved_external_inverse_link(
        family.link_function(),
        opts.latent_cloglog,
        opts.mixture_link.as_ref(),
        sas_link,
    )?;
    Ok(LikelihoodSpec::new(ResponseFamily::Binomial, link))
}

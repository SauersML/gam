//! The standard fit: one design, one likelihood, its smoothing parameters and
//! link shape selected by REML/LAML.
//!
//! The stages run in this order, each in its own module:
//!
//! 1. the response's units for a Gaussian search ([`response_units`]);
//! 2. the outer search over ρ and any link shape ([`search`]), alternating with a
//!    Negative-Binomial `θ` where that is estimated ([`negbin_theta`]);
//! 3. the accept fit at the certified point;
//! 4. its inference ([`inference`], [`identified_rank`], [`smoothing_mixture`]),
//!    from the certified factors in [`inference_factor`].

use super::*;
use crate::estimate::prefit::{
    arm_jeffreys_on_prefit_binomial_separation, reject_prefit_unidentifiable_unpenalized_space,
    reject_prefit_unpenalized_rank_deficiency,
};
use crate::rho_optimizer::{OuterFirstOrderMeasurement, certified_optimum};
use gam_problem::rho_posterior::{RhoPosteriorNotComputed, RhoPosteriorOutcome};
use gam_terms::inference::smooth_score_test::WorkingResidual;
use std::sync::atomic::Ordering;

mod identified_rank;
mod inference;
mod inference_factor;
mod negbin_theta;
mod response_units;
mod search;
mod smoothing_mixture;

#[cfg(test)]
pub(crate) use inference::{
    certificate_contradicted_curvature_error, certificate_curvature_verdict_resolution,
};
pub(super) use inference_factor::InferenceHessianFactor;
pub(crate) use response_units::ResponseUnits;
pub(crate) use search::freeze_lambda_search_nuisance_at_canonical_anchor;

use inference::{
    AcceptedFit, CoefficientCovariance, FittedDispersion, ModeFactors, reserve_inference_memory,
};
use negbin_theta::{NegbinAlternation, NegbinRound};
use search::{Restart, SearchProblem, ShapeSearch, install_shape};

/// Fit an external design. `heuristic_log_lambdas` is where the smoothing search
/// starts, when it has one value for each penalty.
pub fn optimize_external_designwith_heuristic_log_lambdas<X>(
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    x: X,
    offset: ArrayView1<'_, f64>,
    s_list: Vec<BlockwisePenalty>,
    heuristic_log_lambdas: Option<&[f64]>,
    opts: &ExternalOptimOptions,
) -> Result<ExternalOptimResult, EstimationError>
where
    X: Into<DesignMatrix>,
{
    let specs = s_list.into_iter().map(PenaltySpec::from_blockwise).collect();
    optimize_external_design_with_specs(y, w, x.into(), offset, specs, heuristic_log_lambdas, opts)
}

pub(crate) fn optimize_external_design_with_specs(
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    x: DesignMatrix,
    offset: ArrayView1<'_, f64>,
    s_list: Vec<PenaltySpec>,
    heuristic_log_lambdas: Option<&[f64]>,
    opts: &ExternalOptimOptions,
) -> Result<ExternalOptimResult, EstimationError> {
    const ROUTE: &str = "external-design fit";
    if opts.family.is_binomial_mixture() && opts.mixture_link.is_none() {
        crate::bail_invalid_estim!("BinomialMixture requires mixture_link specification");
    }
    if let Some(message) = row_mismatch_message(y.len(), w.len(), x.nrows(), offset.len()) {
        crate::bail_invalid_estim!("{}", message);
    }
    let p = x.ncols();
    validate_penalty_specs(&s_list, p, ROUTE)?;
    let (canonical, nullspace_dims) = gam_terms::construction::canonicalize_penalty_specs(
        &s_list,
        &opts.nullspace_dims,
        p,
        ROUTE,
    )?;
    let k = canonical.len();
    let conditioning = ParametricColumnConditioning::infer_from_penalty_specs(&x, &s_list);
    let x_fit = conditioning.apply_to_design(&x);
    let constraints =
        conditioning.transform_linear_constraints_to_internal(opts.linear_constraints.clone());
    let (mut cfg, sas_link) = resolved_external_config(opts)?;
    reject_prefit_unidentifiable_unpenalized_space(w, p, &canonical)?;
    let shape = ShapeSearch::of(opts, sas_link, &cfg, y, offset, w)?;
    if let Some(shape) = &shape {
        cfg = shape.config_at(&cfg, ArrayView1::from(&shape.start()))?;
    }
    let jeffreys_arming_evidence =
        arm_jeffreys_on_prefit_binomial_separation(&mut cfg, opts, y, w, &x_fit, &canonical)?;
    log::debug!(
        "[GAM fit] n={} p={p} k={k} fam={:?} link={:?} reml_iter={} firth={}",
        y.len(),
        opts.family,
        cfg.link_function(),
        opts.max_iter,
        cfg.firth_bias_reduction
    );

    let cfg = Arc::new(cfg);
    let canonical = Arc::new(canonical);
    let units = ResponseUnits::of(&cfg, &conditioning, constraints.is_some(), y, w, offset);
    let conditioned_response = units.map(|units| units.condition(y));
    let mut state = RemlState::newwith_offset_shared(
        conditioned_response
            .as_ref()
            .map_or(y, |response| response.view()),
        x_fit,
        w,
        offset,
        Arc::clone(&canonical),
        p,
        Arc::clone(&cfg),
        Some(nullspace_dims),
        None,
        constraints.clone(),
    )?;
    reject_prefit_unpenalized_rank_deficiency(
        w,
        state.x(),
        state
            .gaussian_fixed_cache_if_eligible()
            .as_ref()
            .map(|cache| &cache.xtwx_orig),
        state.canonical_penalties(),
    )?;
    state.set_rho_prior(opts.rho_prior.clone());
    // The #784 correction's admission is decided once, at the certified Laplace
    // optimum, so no evaluation before that can latch it (#1082).
    state.defer_block_correction_admission();
    let scale = cfg
        .likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let mut negbin = None;
    if let gam_problem::ResolvedLikelihoodScale::NegativeBinomial {
        theta,
        estimated: true,
    } = scale
    {
        // The estimated family's `θ` is where the alternation starts, so a
        // checkpoint of an exhausted one can be resumed.
        state
            .frozen_negbin_theta
            .store(theta.value().to_bits(), Ordering::Relaxed);
        negbin = Some(NegbinAlternation::new(opts.max_iter));
    }
    // Before any warm start can reach the state (#2363).
    freeze_lambda_search_nuisance_at_canonical_anchor(&state, &scale, k, heuristic_log_lambdas, 0)?;
    // `W` is the working weight at the cold P-IRLS start under the frozen
    // nuisance, so the domain follows the response's units (#2812, #2902). It
    // needs no inner solve.
    let start_curvature = if k == 0 {
        None
    } else {
        Some(state.start_curvature()?)
    };
    let domain = crate::estimate::rho_domain::resolvability_domain_and_limit_faces(
        start_curvature.as_ref(),
        &canonical,
    );
    if let Some(store) = opts.persistent_warm_start_store.clone() {
        state.attach_persistent_warm_start_store(store);
    }
    // The anchor's mode is not where the search starts.
    state.setwarm_start_original_beta(None);
    let search = SearchProblem {
        cfg: Arc::clone(&cfg),
        weights: w,
        columns: p,
        constraints: constraints.as_ref(),
        scale,
        heuristic: heuristic_log_lambdas
            .filter(|given| given.len() == k)
            .map(ArrayView1::from),
        start_curvature,
        domain,
    };

    let mut restart: Option<Restart> = None;
    let mut lower_face_probe = None;
    let (mut outer, joint_fit) = loop {
        let mut outer = if let Some(shape) = &shape {
            search.over_rho_and_shape(&mut state, shape)?
        } else {
            let (outer, probe) = search.over_rho(&mut state, restart.as_ref())?;
            lower_face_probe = probe.or(lower_face_probe);
            outer
        };
        let mut joint_fit = None;
        if let Some(alternation) = &mut negbin {
            match alternation.judge(&state, y, w, &search.domain, &mut outer)? {
                NegbinRound::Certified(fit) => joint_fit = Some(fit),
                NegbinRound::ThetaMoved => {
                    restart = Some(Restart {
                        rho: outer.rho,
                        ..restart.unwrap_or_default()
                    });
                    continue;
                }
            }
        }
        // An admitted correction changes the criterion, so the search goes on
        // under it from this optimum (#1082). The band the certificate judged
        // the criterion in is what the correction is resolved to (#3004).
        if shape.is_none()
            && certified_optimum(&outer)
            && state.block_correction_admission_deferred()
            && state.decide_block_correction_admission(
                &outer.rho,
                outer
                    .criterion_certificate
                    .as_ref()
                    .and_then(|certificate| certificate.criterion_error)
                    .map(|error| error.value_band),
            )?
        {
            restart = Some(Restart {
                rho: outer.rho,
                corrected: true,
                curvature: outer.final_hessian,
            });
            continue;
        }
        break (outer, joint_fit);
    };
    if !outer.rho.is_empty() && !certified_optimum(&outer) {
        return Err(EstimationError::RemlDidNotConverge {
            context: "standard REML".to_string(),
            reason: format!(
                "the outer search ended without a certified optimum (converged={}, \
                 certificate={})",
                outer.converged(),
                outer.criterion_certificate.is_some(),
            ),
            iterations: outer.iterations,
            final_value: outer.final_value,
            projected_grad_norm: outer.final_grad_norm.filter(|norm| norm.is_finite()),
            stationarity_standard: gam_problem::StationarityStandard::NoComparison,
            rho_checkpoint: outer.rho.to_vec(),
        });
    }

    // The rest reads the criterion and its inner state at the certified point
    // itself: a search's last evaluation can be a refused trial.
    let rho = outer.rho.slice(s![..k]).to_owned();
    let cfg = match &shape {
        Some(shape) => Arc::new(shape.config_at(&cfg, outer.rho.slice(s![k..]))?),
        None => cfg,
    };
    install_shape(&mut state, &cfg);
    let mut finalgrad_norm = 0.0;
    if k > 0 {
        let (value, gradient) = state.compute_cost_and_gradient(&rho)?;
        // In the certificate's rail-relaxed box (#2412).
        finalgrad_norm = crate::rho_optimizer::rail_projected_gradient_norm(
            &rho,
            &gradient,
            Some(&(search.domain.lower.clone(), search.domain.upper.clone())),
        );
        outer.final_value = value;
        outer.final_measurement = Some(OuterFirstOrderMeasurement::new(rho.clone(), value, gradient));
        outer.final_grad_norm = Some(finalgrad_norm);
    }

    let accepted = match joint_fit {
        Some(fit) => fit,
        None => accept_fit(&state, &cfg, units, constraints.as_ref(), y, w, offset, &rho)?,
    };
    // A row of zero weight is an absent row, so it is not counted (#584).
    let rows = w.iter().filter(|&&weight| weight > 0.0).count();
    let gaussian = cfg.likelihood.spec.is_gaussian_identity();
    // The Gaussian deviance is the weighted residual sum of squares, so both are
    // exactly zero together.
    let deviance = if gaussian {
        identity_residual_sum_of_squares(y, w, &accepted.final_eta, p + 1)
    } else {
        accepted.deviance
    };

    let lambdas = LogSmoothingParamsView::new(rho.view())?.exact_exp();
    let needs_factors = opts.compute_inference || constraints.is_some();
    let penalized_hessian = if needs_factors {
        map_hessian_to_original_basis(&accepted)?
    } else {
        Array2::zeros((0, 0))
    };
    let (dense, memory) = if opts.compute_inference {
        reserve_inference_memory(p)
    } else {
        (false, None)
    };
    let railed: Vec<usize> = outer
        .criterion_certificate
        .iter()
        .flat_map(|certificate| {
            let rails = certificate.stationarity.rails().iter();
            certificate
                .lambdas_railed
                .iter()
                .copied()
                .chain(rails.map(|rail| rail.index))
        })
        .filter(|&index| index < k)
        .collect();
    let fit = AcceptedFit {
        state: &state,
        conditioning: &conditioning,
        outer: &outer,
        rho: &rho,
        lambdas: &lambdas,
        pirls: &accepted,
        hessian: &penalized_hessian,
        railed: &railed,
    };
    let factors = needs_factors
        .then(|| ModeFactors::at(&fit, y.len(), dense))
        .transpose()?;
    // Without inference or constraints no EDF is formed, and `σ̂²` is the
    // maximum-likelihood `RSS/n`.
    let edf = factors.as_ref().map_or(0.0, |factors| factors.edf.edf_total);
    let dispersion = FittedDispersion::of(&accepted.likelihood, deviance, rows as f64 - edf)?;
    // A fit under inequality constraints reports the mean of its truncated
    // Laplace posterior, not the boundary mode, whether or not inference is
    // asked for.
    let mut constrained_posterior = match (&constraints, &factors) {
        (Some(constraints), Some(factors)) => Some(inference::constrained_posterior(
            &accepted,
            &factors.transformed,
            dispersion.covariance_scale,
            constraints,
        )?),
        _ => None,
    };
    let beta = match &constrained_posterior {
        Some(posterior) => posterior.posterior_mean().map_err(|reason| {
            EstimationError::RemlOptimizationFailed(format!(
                "constrained posterior mean is unavailable: {reason}"
            ))
        })?,
        None => accepted
            .reparam_result
            .qs
            .dot(accepted.beta_transformed.as_ref()),
    };
    let identified_subspace = identified_rank::identified_subspace(&fit, &search.domain)?;

    let mut covariance = CoefficientCovariance::default();
    let mut rho_posterior =
        RhoPosteriorOutcome::NotComputed(RhoPosteriorNotComputed::InferenceNotRequested);
    let mut rho_posterior_escalation = None;
    let mut inference = None;
    if let Some(factors) = factors.filter(|_| opts.compute_inference) {
        covariance =
            CoefficientCovariance::of(&fit, &factors, &dispersion, constrained_posterior.as_mut())?;
        // The PSIS grade of the plug-in ρ and the tier it escalates to (#938)
        // cost thousands of inner solves, so they run only on request, uncharged
        // to the search (#3010). A draw past a saturated face takes the
        // criterion's exact limit there, not the box edge (#2812).
        if !opts.skip_rho_posterior_inference {
            (rho_posterior, rho_posterior_escalation) =
                state.arena.without_charging_the_search(|| {
                    state.rho_posterior_inference(&rho, &search.domain.continuation(), &railed)
                });
        }
        // At the accepted step the score is `u = W_F(z − η)` with `W_F` the
        // Fisher weight, and the norm is `Σ u²/W_F`, each row of null mean `φ`
        // (gam#3832).
        let working_residual = if gaussian {
            Some(WorkingResidual {
                weighted_norm: deviance,
                rows,
            })
        } else {
            let scores = &accepted.solveweights
                * &(&accepted.solveworking_response - &accepted.final_eta);
            WorkingResidual::of(accepted.solveweights.view(), scores.view())
        };
        // The primary correction is the first-order one, which the corrected EDF
        // and AIC read under its own name (#946).
        let smoothing_correction_method_first_order = covariance
            .correction
            .as_ref()
            .and(covariance.correction_method.clone());
        inference = Some(FitInference {
            edf_by_block: factors.edf.edf_by_block,
            penalty_block_trace: factors.edf.penalty_block_trace,
            edf_rank_bound: factors.edf.rank_bound,
            edf_total: edf,
            smoothing_correction_first_order: covariance.correction.clone(),
            smoothing_correction_method_first_order,
            smoothing_correction: covariance.correction,
            smoothing_correction_method: covariance.correction_method,
            smoothing_correction_absence: covariance.correction_absence,
            penalized_hessian: penalized_hessian.clone().into(),
            reparam_qs: Some(accepted.reparam_result.qs.clone()),
            dispersion: dispersion.response,
            factorized_standard_errors: covariance.standard_errors,
            smoothing_correction_factorized: covariance.factorized_correction,
            beta_covariance_frequentist: covariance.frequentist,
            coefficient_influence: covariance.influence,
            weighted_gram: covariance.weighted_gram,
            identified_subspace,
            working_residual,
        });
    }
    drop(memory);

    let standard_deviation = dispersion.response.phi().sqrt();
    let likelihood = &accepted.likelihood;
    // At `σ̂² = 0` there is no normalized density, and the profiled criterion's
    // `½ν·log(D_p/ν)` diverges: the fit declines both, and so does everything
    // that ranks fits by them (#2595).
    let (log_likelihood, log_likelihood_normalization) = if dispersion.is_zero {
        (0.0, LogLikelihoodNormalization::UserProvided)
    } else {
        // The kernel reads a concrete `φ`, which a profiled Gaussian's metadata
        // does not carry (#2096). The fit still publishes it as profiled.
        let mut reporting = likelihood.clone();
        if matches!(reporting.scale, LikelihoodScaleMetadata::ProfiledGaussian) {
            reporting.scale = LikelihoodScaleMetadata::FixedDispersion {
                phi: standard_deviation * standard_deviation,
            };
        }
        let value = pirls::evaluate_full_log_likelihood_from_eta(
            y,
            accepted.final_eta.view(),
            &reporting,
            w,
        )?;
        (value.total(), LogLikelihoodNormalization::Full)
    };
    let fitted_link = match cfg.link_kind.clone() {
        InverseLink::Mixture(state) => FittedLinkState::Mixture {
            state,
            covariance: None,
        },
        InverseLink::LatentCLogLog(state) => FittedLinkState::LatentCLogLog { state },
        InverseLink::Sas(state) => FittedLinkState::Sas {
            state,
            covariance: None,
        },
        InverseLink::BetaLogistic(state) => FittedLinkState::BetaLogistic {
            state,
            covariance: None,
        },
        InverseLink::Standard(_) => FittedLinkState::Standard(None),
    };
    let result = ExternalOptimResult {
        log_lambdas: rho,
        lambdas,
        // The accepted fit's own family, which carries the fitted `θ`, `φ` or
        // `(σ, ν)` where its kernel reads them (#802, #1608).
        likelihood_family: likelihood.spec.clone(),
        likelihood_scale: likelihood.scale,
        log_likelihood_normalization,
        log_likelihood,
        standard_deviation,
        // A resumed certificate that still holds is accepted without a step, so
        // zero is a measured count (#2622).
        iterations: outer.iterations,
        finalgrad_norm,
        outer_converged: true,
        pirls_status: accepted.status,
        deviance,
        stable_penalty_term: accepted.stable_penalty_term,
        used_device: accepted.used_device,
        max_abs_eta: accepted.max_abs_eta,
        constraint_kkt: accepted.constraint_kkt.clone(),
        geometry: needs_factors.then(|| FitGeometry {
            coefficient_gauge: gam_problem::Gauge::identity(&[beta.len()]),
            penalized_hessian: penalized_hessian.into(),
            constrained_posterior,
            working: Some(WorkingGeometry {
                weights: accepted.solveweights.to_owned(),
                response: accepted.solveworking_response.to_owned(),
            }),
        }),
        beta,
        inference,
        covariance_conditional: covariance.conditional,
        covariance_corrected: covariance.corrected,
        reml_score: (!dispersion.is_zero).then(|| {
            let criterion = outer.final_value + conditioning.criterion_shift();
            let unpenalized = p - accepted.reparam_result.e_transformed.nrows();
            units.map_or(criterion, |units| {
                units.criterion(criterion, (rows - unpenalized) as f64)
            })
        }),
        artifacts: FitArtifacts {
            pirls: Some(accepted),
            criterion_certificate: outer.criterion_certificate,
            lower_face_probe,
            rho_posterior,
            rho_posterior_escalation,
            rho_covariance: covariance.rho_covariance,
            // A saved model samples the posterior it was fitted to (#2245).
            firth_bias_reduction: cfg.firth_bias_reduction,
            jeffreys_arming_evidence,
            ..Default::default()
        },
        outer_cost_evals: usize::try_from(
            *state
                .arena
                .cost_eval_count
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
        .unwrap_or(usize::MAX),
        inner_pirls_solves: usize::try_from(
            state.arena.inner_pirls_solve_count.load(Ordering::Relaxed),
        )
        .unwrap_or(usize::MAX),
        fitted_link,
    };
    conditioning.backtransform_external_result(result)
}

/// The reported fit: the response as given at the certified ρ, with the family's
/// own dispersion refined at the converged predictor (#678, #769). λ is fixed, so
/// the two cannot chase each other.
///
/// A Gaussian fit solves from the search's own sufficient statistics.
fn accept_fit(
    state: &RemlState<'_>,
    cfg: &RemlConfig,
    units: Option<ResponseUnits>,
    constraints: Option<&pirls::LinearInequalityConstraints>,
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    rho: &Array1<f64>,
) -> Result<PirlsResult, EstimationError> {
    let statistics = state
        .gaussian_fixed_cache_if_eligible()
        .map(|cache| match units {
            Some(units) => Arc::new(units.restore(&cache)),
            None => cache,
        });
    let config = cfg.as_pirls_config();
    let rho = LogSmoothingParamsView::new(rho.view())?;
    let solve = |start: Option<&Coefficients>| {
        pirls::fit_model_for_fixed_rho_configured(
            rho,
            pirls::PirlsProblem {
                x: state.x(),
                offset,
                y,
                priorweights: w,
                gaussian_fixed_cache: statistics.as_deref(),
                glm_first_step_gram: None,
            },
            pirls::PenaltyConfig {
                canonical_penalties: state.canonical_penalties(),
                reparam_invariant: None,
                p: state.x().ncols(),
                coefficient_lower_bounds: None,
                linear_constraints_original: constraints,
            },
            &config,
            start,
            true,
            None,
        )
    };
    // The search's last mode is at this ρ, in the units the search read.
    if units.is_none() {
        let mode = state
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .clone();
        if let Some(mode) = mode
            && let Ok((fit, _)) = solve(Some(&mode))
            && fit.status.is_converged()
        {
            return Ok(fit);
        }
    }
    Ok(solve(None)?.0)
}

/// `Σ w(y − η)²`, exactly zero where every residual is the rounding of the `terms`
/// products that formed it.
///
/// Such a fit has reproduced its response and not estimated a small variance: the
/// number left over changes by orders of magnitude when the rows are permuted
/// (#2595). `|y| + |η|` is a lower bound on the operands' size, so a fit that
/// misses is never taken for an exact one.
fn identity_residual_sum_of_squares(
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    eta: &Array1<f64>,
    terms: usize,
) -> f64 {
    let sum: f64 = y
        .iter()
        .zip(eta)
        .zip(w)
        .map(|((&yi, &fitted), &weight)| weight * (yi - fitted) * (yi - fitted))
        .sum();
    let scales = y
        .iter()
        .zip(eta)
        .map(|(&yi, &fitted)| yi.abs() + fitted.abs());
    if gam_problem::weighted_residual_is_at_roundoff_floor(sum, w.iter().copied(), scales, terms) {
        0.0
    } else {
        sum
    }
}

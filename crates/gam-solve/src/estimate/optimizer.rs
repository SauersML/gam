//! The standard fit: one design, one likelihood, its smoothing parameters and
//! link shape selected by REML/LAML.
//!
//! The stages run in this order, each in its own module:
//!
//! 1. the units a Gaussian fit is solved in ([`response_units`]);
//! 2. the outer search over ρ and any parameter of the link or the likelihood
//!    ([`search`]);
//! 3. the accept fit at the certified point;
//! 4. its inference ([`inference`], [`identified_rank`]), from the certified factors
//!    in [`inference_factor`].
//!
//! Inequality constraints on the coefficients enter at the third stage. The search and
//! the dispersion are those of the fit without them, and the reported posterior is a
//! Gaussian conditioned on them ([`crate::constrained_posterior`]). For a Gaussian
//! response it is the one of that fit. The curvature of any other likelihood moves with
//! the coefficients, so there it is the one the score and the Hessian give at the
//! constrained mode. The coefficients are the mean, and the likelihood is read there.

use super::*;
use crate::estimate::prefit::{
    arm_jeffreys_on_prefit_binomial_separation, reject_prefit_unidentifiable_unpenalized_space,
    reject_prefit_unpenalized_rank_deficiency,
};
use crate::model_types::PosteriorCenter;
use crate::rho_optimizer::{OuterFirstOrderMeasurement, certified_optimum};
use gam_linalg::utils::inf_norm;
use gam_problem::EtaFeasibility;
use gam_terms::inference::smooth_score_test::WorkingResidual;
use std::sync::atomic::Ordering;

mod identified_rank;
pub(super) mod inference;
mod inference_factor;
mod posterior_center;
mod response_units;
mod search;

pub(super) use inference_factor::InferenceHessianFactor;
pub(crate) use response_units::ResponseUnits;
pub(crate) use search::freeze_lambda_search_nuisance_at_canonical_anchor;

use inference::{
    AcceptedFit, CoefficientCovariance, FittedDispersion, ModeFactors, NearestFeasible,
    reserve_inference_memory,
};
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
    let start = heuristic_log_lambdas;
    optimize_external_design_with_specs(y, w, x.into(), offset, specs, start, false, opts)
}

pub(crate) fn optimize_external_design_with_specs(
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    x: DesignMatrix,
    offset: ArrayView1<'_, f64>,
    s_list: Vec<PenaltySpec>,
    heuristic_log_lambdas: Option<&[f64]>,
    preliminary: bool,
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
    let mut constraints =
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
    let units = ResponseUnits::of(&cfg, &conditioning, constraints.as_ref(), y, w, offset);
    let conditioned = units.map(|units| units.condition(y, offset, constraints.as_mut()));
    let (y, offset) = conditioned
        .as_ref()
        .map_or((y, offset), |(y, offset)| (y.view(), offset.view()));
    let mut state = RemlState::newwith_offset_shared(
        y,
        x_fit,
        w,
        offset,
        Arc::clone(&canonical),
        p,
        Arc::clone(&cfg),
        Some(nullspace_dims),
        None,
        None,
    )?;
    install_shape(&mut state, &cfg);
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
    let mut domain = crate::estimate::rho_domain::resolvability_domain_and_limit_faces(
        start_curvature.as_ref(),
        &canonical,
    );
    let least_penalized = domain.lower.clone();
    if let Some((variance, energies)) = state.least_squares_energies() {
        domain.lower_past_energies(variance, &energies);
    }
    // The anchor's mode is not where the search starts.
    state.setwarm_start_original_beta(None);
    let search = SearchProblem {
        cfg: Arc::clone(&cfg),
        weights: w,
        columns: p,
        scale,
        heuristic: heuristic_log_lambdas
            .filter(|given| given.len() == k)
            .map(ArrayView1::from),
        start_curvature,
        domain,
        least_penalized,
        preliminary,
    };

    let mut cfg = cfg;
    let mut restart: Option<Restart> = None;
    let mut lower_face_probe = None;
    let mut outer = loop {
        let outer = match &shape {
            Some(shape) if restart.is_none() => {
                let (mut outer, probe) = search.over_rho_and_shape(&mut state, shape)?;
                lower_face_probe = probe;
                cfg = Arc::new(shape.config_at(&cfg, outer.rho.slice(s![k..]))?);
                install_shape(&mut state, &cfg);
                // What follows reads the certified derivatives in ρ at this shape.
                outer.final_hessian = outer
                    .final_hessian
                    .map(|hessian| hessian.slice(s![..k, ..k]).to_owned());
                outer.final_measurement = outer.final_measurement.map(|measured| {
                    OuterFirstOrderMeasurement::new(
                        measured.rho().slice(s![..k]).to_owned(),
                        measured.value(),
                        measured.gradient().slice(s![..k]).to_owned(),
                    )
                });
                outer
            }
            _ => {
                let (outer, probe) = search.over_rho(&mut state, restart.as_ref())?;
                lower_face_probe = probe.or(lower_face_probe);
                outer
            }
        };
        // An admitted correction changes the criterion, so the search goes on
        // under it from this optimum (#1082). The band the certificate judged
        // the criterion in is what the correction is resolved to (#3004).
        let rho = outer.rho.slice(s![..k]).to_owned();
        if shape.as_ref().is_none_or(ShapeSearch::takes_block_correction)
            && certified_optimum(&outer)
            && state.block_correction_admission_deferred()
            && state.decide_block_correction_admission(&rho, &outer)?
        {
            restart = Some(Restart {
                rho,
                curvature: outer.final_hessian,
            });
            continue;
        }
        break outer;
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
        outer.final_grad_norm = Some(finalgrad_norm);
    }
    // A correction too small to search under is added to the published criterion.
    if let Some(correction) = state.negligible_block_correction() {
        outer.final_value += correction.cost;
        if let Some(certificate) = outer.criterion_certificate.as_mut() {
            if let Some(band) = certificate.value_band.as_mut() {
                *band += correction.error;
            }
            if let Some(error) = certificate.criterion_error.as_mut() {
                error.value_band += correction.error;
                error.decrease_left += correction.decrease_left;
            }
        }
    }

    let gaussian = cfg.likelihood.spec.is_gaussian_identity();
    let free = accept_fit(&state, &cfg, None, y, w, offset, &rho)?;
    let constrained = constraints
        .as_ref()
        .filter(|_| !gaussian)
        .map(|constraints| {
            let constrained = Some((constraints, &free.likelihood));
            accept_fit(&state, &cfg, constrained, y, w, offset, &rho)
        })
        .transpose()?;
    let accepted = constrained.as_ref().unwrap_or(&free);
    let rows = crate::model_types::weighted_row_count(w);
    // The Gaussian deviance is the weighted residual sum of squares, so both are
    // exactly zero together.
    let residual_sum_of_squares = |eta: ArrayView1<'_, f64>| {
        let shift = units.map_or(0.0, |units| units.shift());
        identity_residual_sum_of_squares(y, w, eta, shift, p + 1)
    };
    let accepted_deviance = if gaussian {
        residual_sum_of_squares(accepted.final_eta.view())
    } else {
        accepted.deviance
    };

    let lambdas = LogSmoothingParamsView::new(rho.view())?.exact_exp();
    let keeps_geometry = opts.compute_inference || constraints.is_some();
    let penalized_hessian = if keeps_geometry {
        map_hessian_to_original_basis(accepted)?
    } else {
        Array2::zeros((0, 0))
    };
    let nearest = constraints
        .as_ref()
        .map(|constraints| NearestFeasible::to(accepted, &penalized_hessian, constraints))
        .transpose()?;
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
        pirls: accepted,
        free: &free,
        nearest: nearest.as_ref(),
        hessian: &penalized_hessian,
        railed: &railed,
    };
    let factors = ModeFactors::at(&fit, y.len(), dense)?;
    let edf = factors.edf.edf_total;
    // What the constraints take out of the fit is not noise, so a profiled `σ̂²` is
    // that of the fit without them.
    let free_edf = if gaussian && nearest.is_some() {
        let free = AcceptedFit { nearest: None, ..fit };
        ModeFactors::at(&free, y.len(), false)?.edf.edf_total
    } else {
        edf
    };
    let dispersion = FittedDispersion::of(
        &accepted.likelihood,
        accepted_deviance,
        rows as f64 - free_edf,
    )?;
    let constrained_posterior = match (&constraints, &nearest) {
        (Some(constraints), Some(nearest)) => {
            Some(inference::constrained_posterior(
                accepted,
                nearest,
                &factors.transformed,
                &dispersion,
                constraints,
            )?)
        }
        _ => None,
    };
    let qs = &accepted.reparam_result.qs;
    let (beta, eta, deviance, penalty) = match &constrained_posterior {
        Some(posterior) => {
            let beta = posterior.posterior_mean().map_err(|reason| {
                EstimationError::RemlOptimizationFailed(format!(
                    "constrained posterior mean is unavailable: {reason}"
                ))
            })?;
            let eta = state.x().dot(&beta) + &offset;
            let deviance = if gaussian {
                residual_sum_of_squares(eta.view())
            } else {
                pirls::calculate_deviance_from_eta(
                    y,
                    &eta,
                    &accepted.likelihood,
                    &cfg.link_kind,
                    w,
                )?
            };
            let transformed = qs.t().dot(&beta);
            let penalty =
                transformed.dot(&accepted.reparam_result.s_transformed.dot(&transformed));
            (beta, eta, deviance, penalty)
        }
        None => (
            qs.dot(accepted.beta_transformed.as_ref()),
            accepted.final_eta.to_owned(),
            accepted_deviance,
            accepted.stable_penalty_term,
        ),
    };
    let identified_subspace = identified_rank::identified_subspace(&fit, &search.domain)?;

    let mut covariance = CoefficientCovariance::default();
    let mut posterior_center = PosteriorCenter::default();
    let mut inference = None;
    if opts.compute_inference {
        covariance =
            CoefficientCovariance::of(&fit, &factors, &dispersion, constrained_posterior.as_ref())?;
        // Beside the wall of a link's domain a prediction averages over a law that ends
        // there, and a Firth fit's score has one more term. Both still average around
        // the mode.
        let spec = &accepted.likelihood.spec;
        if spec.link_function() != LinkFunction::Identity
            && spec.eta_feasibility() == EtaFeasibility::Unrestricted
            && constraints.is_none()
            && !cfg.firth_bias_reduction
            && !dispersion.is_zero
        {
            posterior_center = posterior_center::FitAtMode {
                state: &state,
                pirls: accepted,
                factor: &factors.transformed,
                covariance: covariance.conditional.as_ref(),
                covariance_scale: dispersion.covariance_scale,
            }
            .posterior_center();
        }
        // At the accepted step the score is `u = W_F(z − η)` with `W_F` the
        // Fisher weight, and the norm is `Σ u²/W_F`, each row of null mean `φ`
        // (gam#3832).
        let working_residual = if gaussian {
            Some(WorkingResidual {
                weighted_norm: accepted_deviance,
                rows,
            })
        } else {
            let scores = &accepted.solveweights
                * &(&accepted.solveworking_response - &accepted.final_eta);
            WorkingResidual::of(accepted.solveweights.view(), scores.view())
        };
        inference = Some(FitInference {
            edf_by_block: factors.edf.edf_by_block,
            penalty_block_trace: factors.edf.penalty_block_trace,
            edf_rank_bound: factors.edf.rank_bound,
            edf_total: edf,
            smoothing_correction: covariance.correction,
            smoothing_correction_method: covariance.correction_method,
            smoothing_correction_first_order: covariance.first_order_correction,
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
    // The shape of a blended, SAS or beta-logistic link is fitted too, and the likelihood belongs
    // to the fitted one.
    let mut likelihood = accepted.likelihood.clone();
    likelihood.spec.link = cfg.link_kind.clone();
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
            eta.view(),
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
    let mut result = ExternalOptimResult {
        log_lambdas: rho,
        lambdas,
        // The accepted fit's own family, which carries the fitted `θ`, `φ` or
        // `(σ, ν)` where its kernel reads them (#802, #1608).
        likelihood_family: likelihood.spec,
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
        stable_penalty_term: penalty,
        max_abs_eta: inf_norm(eta.iter().copied()),
        geometry: keeps_geometry.then(|| FitGeometry {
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
        reml_score: (!dispersion.is_zero)
            .then(|| outer.final_value + conditioning.criterion_shift()),
        artifacts: FitArtifacts {
            pirls: Some(constrained.unwrap_or(free)),
            criterion_certificate: outer.criterion_certificate,
            lower_face_probe,
            rho_covariance: covariance.rho_covariance,
            // A saved model samples the posterior it was fitted to (#2245).
            firth_bias_reduction: cfg.firth_bias_reduction,
            jeffreys_arming_evidence,
            posterior_center,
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
    if let Some(units) = units {
        units.restore(&mut result, eta.view(), rows)?;
    }
    conditioning.backtransform_external_result(result)
}

/// The reported fit: the solve at the certified ρ, with the family's own dispersion
/// refined at the converged predictor (#678, #769). λ is fixed, so the two cannot
/// chase each other. A Gaussian fit solves from the search's own sufficient statistics.
///
/// Constraints come with the likelihood of the fit without them, whose dispersion the
/// solve holds: what they take out of the fit is not noise.
fn accept_fit(
    state: &RemlState<'_>,
    cfg: &RemlConfig,
    constrained: Option<(&pirls::LinearInequalityConstraints, &GlmLikelihoodSpec)>,
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    rho: &Array1<f64>,
) -> Result<PirlsResult, EstimationError> {
    let statistics = state.gaussian_fixed_cache_if_eligible();
    let (constraints, estimated) = constrained.unzip();
    let likelihood = estimated.unwrap_or(&cfg.likelihood);
    // The outer search estimated `θ`, so every solve holds it.
    let held = constrained.is_some()
        || matches!(likelihood.scale, LikelihoodScaleMetadata::EstimatedNegBinTheta { .. });
    let mut config = cfg.as_pirls_config();
    if held {
        config.likelihood = with_given_dispersion(likelihood);
    }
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
            !held,
            None,
        )
        .map(|(mut fit, _)| {
            if held {
                fit.likelihood = likelihood.clone();
            }
            fit
        })
    };
    // The search's last mode is at this ρ.
    let mode = state
        .warm_start_beta
        .read()
        .expect("warm-start beta lock poisoned")
        .clone();
    if let Some(mode) = mode
        && let Ok(fit) = solve(Some(&mode))
        && fit.status.is_converged()
    {
        return Ok(fit);
    }
    solve(None)
}

/// `likelihood` with the dispersion it carries given instead of estimated.
fn with_given_dispersion(likelihood: &GlmLikelihoodSpec) -> GlmLikelihoodSpec {
    use LikelihoodScaleMetadata as Scale;
    let given = likelihood.clone();
    match likelihood.scale {
        Scale::EstimatedGammaShape { shape } => given.with_gamma_shape_frozen_for_search(shape),
        Scale::EstimatedBetaPhi { phi } => given.with_beta_phi_frozen_for_search(phi),
        Scale::EstimatedTweediePhi { phi } => given.with_tweedie_phi_frozen_for_search(phi),
        Scale::EstimatedDispersion { phi } => given.with_dispersion_phi_frozen_for_search(phi),
        Scale::EstimatedNegBinTheta { theta } => given.with_negbin_theta_frozen_for_search(theta),
        _ => given,
    }
}

/// `Σ w(y − η)²`, exactly zero where every residual is the rounding of the `terms`
/// products that formed it.
///
/// Such a fit has reproduced its response and not estimated a small variance: the
/// number left over changes by orders of magnitude when the rows are permuted
/// (#2595). `|y| + |η|`, with the `shift` the units took off both, is a lower bound
/// on the operands' size, so a fit that misses is never taken for an exact one.
fn identity_residual_sum_of_squares(
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    eta: ArrayView1<'_, f64>,
    shift: f64,
    terms: usize,
) -> f64 {
    let sum: f64 = y
        .iter()
        .zip(&eta)
        .zip(w)
        .map(|((&yi, &fitted), &weight)| weight * (yi - fitted) * (yi - fitted))
        .sum();
    let scales = y
        .iter()
        .zip(&eta)
        .map(|(&yi, &fitted)| (yi + shift).abs() + (fitted + shift).abs());
    if gam_problem::weighted_residual_is_at_roundoff_floor(sum, w.iter().copied(), scales, terms) {
        0.0
    } else {
        sum
    }
}

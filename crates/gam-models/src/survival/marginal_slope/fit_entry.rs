//! The public fitting entry point `fit_survival_marginal_slope_terms`.

use super::fit_certificates::{
    SurvivalReSolve, certify_closed_form, certify_compression, certify_moving_law,
    conditioning_is_reproducible,
};
use super::fit_problem::SurvivalFitProblem;
use super::fit_search::SurvivalFitSearch;
use super::*;
use crate::fit_orchestration::FitFailure;
use crate::latent_law_compression::{DesignPoint, default_design};

/// Refinements of a declared law's compression a fit may run before it refuses
/// (gam#2928).
const DECLARED_LAW_COMPRESSION_REFINEMENTS: usize = 3;

/// The terminal hyperparameter vector, from the optimizer that owned each
/// coordinate. Without a certified joint search `fit_custom_family` owned ρ and any
/// κ stays at the setup value; that is valid only on the driver's fast path, never
/// for a joint solve that came back without its certificate.
pub(crate) fn terminal_survival_hyper_theta(
    setup: &ExactJointHyperSetup,
    kappa_enabled: bool,
    fitted_log_lambdas: &Array1<f64>,
    certified_outer: Option<&gam_solve::rho_optimizer::CertifiedOuterResult>,
) -> Result<Array1<f64>, String> {
    let expected_theta_len = setup.theta0().len();
    if let Some(outer) = certified_outer {
        if outer.rho().len() != expected_theta_len {
            return Err(format!(
                "survival marginal-slope certified joint hyperparameter vector has {} coordinates, expected {expected_theta_len}",
                outer.rho().len(),
            ));
        }
        return Ok(outer.rho().clone());
    }

    let no_spatial_outer =
        setup.auxiliary_dim() == 0 && (!kappa_enabled || setup.log_kappa_dim() == 0);
    if !no_spatial_outer {
        return Err(
            "survival marginal-slope joint hyperparameter optimization required an outer certificate but returned none"
                .to_string(),
        );
    }
    if fitted_log_lambdas.len() != setup.rho_dim() {
        return Err(format!(
            "survival marginal-slope certified inner fit has {} smoothing coordinates, expected {}",
            fitted_log_lambdas.len(),
            setup.rho_dim(),
        ));
    }

    let mut theta = setup.theta0();
    theta
        .slice_mut(s![..setup.rho_dim()])
        .assign(fitted_log_lambdas);
    Ok(theta)
}

/// One solve's outcome.
enum SolvedFit {
    /// The fit, and the converged anchors its declared law's compression missed.
    Fitted(Box<SurvivalMarginalSlopeFitResult>, Vec<DesignPoint>),
    /// The latent-law certificate prefers another law (gam#2926).
    ReSolve(SurvivalReSolve),
}

/// Fits a survival marginal-slope model.
///
/// A fit whose latent-law certificate prefers another law is re-solved once on that
/// law, which carries the certificate (gam#2926). A declared law with many atoms is
/// fitted on its certified compression, which is refined at the converged anchors
/// that miss their target, a bounded number of times (gam#2928). The search is
/// bounded by deterministic work, never by elapsed time (gam#2055).
pub(crate) fn fit_survival_marginal_slope_terms(
    data: ArrayView2<'_, f64>,
    spec: SurvivalMarginalSlopeTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<SurvivalMarginalSlopeFitResult, FitFailure> {
    let mut design = default_design();
    let mut re_solve = None;
    let mut refinements = 0usize;
    loop {
        let re_solving = re_solve.is_some();
        let (result, missed) =
            match solve_once(data, spec.clone(), options, kappa_options, &design, re_solve.take())? {
                SolvedFit::Fitted(result, missed) => (*result, missed),
                SolvedFit::ReSolve(_) if re_solving => {
                    return Err(FitFailure::invariant(
                        "survival marginal-slope: a re-solve on the law its certificate chose \
                         asked to be re-solved again, but it carries that certificate",
                    ));
                }
                SolvedFit::ReSolve(chosen) => {
                    re_solve = Some(chosen);
                    continue;
                }
            };
        let Some(record) = result
            .latent_law_compression
            .as_ref()
            .filter(|_| !missed.is_empty())
        else {
            return Ok(result);
        };
        if refinements == DECLARED_LAW_COMPRESSION_REFINEMENTS {
            return Err(FitFailure::integration(format!(
                "survival marginal-slope declared latent law of {} atoms: after {refinements} \
                 refinements its certified compression ({} bins, {} nodes) still misses \
                 10⁻³ of the anchor's sampling standard error at {} of {} converged anchors \
                 (largest certified error {:e} standard errors) (gam#2928)",
                record.atoms,
                record.bins,
                record.nodes,
                record.anchors_checked - record.anchors_meeting_target,
                record.anchors_checked,
                record.max_delta_over_standard_error,
            )));
        }
        refinements += 1;
        log::debug!(
            "[survival-marginal-slope latent-z] declared law compression refinement {refinements} \
             at {} missed anchors (gam#2928)",
            missed.len(),
        );
        design.extend(missed);
    }
}

fn solve_once(
    data: ArrayView2<'_, f64>,
    spec: SurvivalMarginalSlopeTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
    compression_design: &[DesignPoint],
    re_solve: Option<SurvivalReSolve>,
) -> Result<SolvedFit, FitFailure> {
    let started = std::time::Instant::now();
    let (chosen_law, hints) = match re_solve {
        Some(SurvivalReSolve { law, hints }) => (Some(law), Some(hints)),
        None => (None, None),
    };
    let (problem, pilot) =
        SurvivalFitProblem::new(data, spec, kappa_options, compression_design, chosen_law)?;
    // A fresh fit starts at the pooled baseline where the data have one, else at the pilot.
    let start = match pooled_baseline_start(&problem.spec, &problem.marginal_design)
        .map_err(FitFailure::numerical)?
    {
        Some([time, marginal]) => [time, marginal, Array1::zeros(pilot[2].len())],
        None => pilot,
    };
    let solved =
        SurvivalFitSearch::new(&problem, data, options, kappa_options, hints, start).solve();
    let n = problem.spec.age_entry.len();
    let elapsed = started.elapsed().as_secs_f64();
    let mut solved = solved.inspect_err(|error| {
        log::debug!(
            "[survival-marginal-slope/outer] solve FAILED n={n} elapsed={elapsed:.3}s reason={error}"
        );
    })?;
    log::debug!(
        "[survival-marginal-slope/outer] solve end n={n} elapsed={elapsed:.3}s outer_iters={} inner_cycles={} certified",
        solved.fit.outer_iterations,
        solved.fit.inner_cycles,
    );
    if let Some(law) = problem.latent.law.as_ref() {
        log::debug!("[survival-marginal-slope anchor] root slots over the fit: {}", law.counts());
    }

    // Everything below re-reads the converged fit the driver certified, on the family
    // of the member that was solved.
    let theta = terminal_survival_hyper_theta(
        &problem.setup,
        kappa_options.enabled,
        &solved.fit.log_lambdas,
        solved.certified_outer.as_ref(),
    )
    .map_err(FitFailure::invariant)?;
    let family = problem
        .family(
            &solved.designs[0],
            &solved.designs[1],
            &theta,
            FlexActivation::On,
            solved.fit.artifacts.jeffreys_arming_evidence.is_some(),
        )
        .map_err(FitFailure::invariant)?;
    let block_states = &solved.fit.block_states;
    let latent = &problem.latent;
    let mut consumed = latent.calibration.consumed.clone();
    if let Some(chosen) = certify_closed_form(&problem, &family, block_states, &mut consumed)? {
        return Ok(SolvedFit::ReSolve(chosen));
    }
    if let Some(chosen) = certify_moving_law(&problem, &family, block_states, &mut consumed)? {
        return Ok(SolvedFit::ReSolve(chosen));
    }
    let (latent_law_compression, missed_anchors) = match problem.compression.as_ref() {
        Some(compressed) => {
            let (record, missed) = certify_compression(&problem, compressed, &family, block_states)?;
            (Some(record), missed)
        }
        None => (None, Vec::new()),
    };
    let (baseline_offset_residuals, baseline_offset_curvatures) = family
        .offset_channel_geometry(block_states)
        .map_err(FitFailure::invariant)?;
    let fitted_exit_index = (0..n)
        .map(|row| family.row_dynamic_q_values(row, block_states).map(|q| q.q1))
        .collect::<Result<Vec<f64>, String>>()
        .map_err(FitFailure::invariant)?;
    let baseline_config = match (
        &problem.spec.baseline_hyper,
        family.family_hyper.baseline_geometry.as_ref(),
    ) {
        (_, Some(geometry)) => geometry.baseline_config.clone(),
        (SurvivalMarginalSlopeBaselineHyperSpec::Linear { config }, None) => config.clone(),
        (SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { .. }, None) => {
            return Err(FitFailure::invariant(
                "learned nonlinear survival marginal-slope baseline lost its certified geometry",
            ));
        }
    };
    let latent_conditioning_reproducible =
        conditioning_is_reproducible(&problem, &solved.designs[0])?;
    // The solve read the calibrated score as known, so its covariance leaves out the
    // first stage's estimation error and is too narrow until corrected (gam#2768).
    if let Some(calibration) = latent.calibration.primary_conditional() {
        let conditioning = latent.calibration.conditioning.as_ref().ok_or_else(|| {
            FitFailure::invariant(
                "survival marginal-slope conditional latent calibration without its conditioning \
                 block",
            )
        })?;
        apply_survival_generated_regressor_correction(
            &family,
            calibration,
            &mut solved.fit,
            latent.calibration.primary_build.as_ref(),
            latent.calibration.raw_scores.column(0),
            conditioning.view(),
        )
        .map_err(FitFailure::invariant)?;
    }
    let (slope_design, _) = problem
        .slope_layout(&solved.designs[1])
        .map_err(FitFailure::invariant)?;
    let gaussian_frailty_sd = family.gaussian_frailty_sd;
    let SurvivalFitProblem {
        spec,
        slope_surface_specs,
        baseline_slope,
        latent,
        declared_latent_law,
        extra,
        time_wiggle_ncols,
        ..
    } = problem;
    let mut resolved_specs = solved.resolved_specs;
    let result = SurvivalMarginalSlopeFitResult {
        fit: solved.fit,
        marginalspec_resolved: resolved_specs.remove(0),
        slopespec_resolved: resolved_specs.remove(0),
        slope_surface_specs,
        marginal_design: solved.designs.swap_remove(0),
        slope_design,
        slope_time_basis: spec.slope_template.resolved_time_basis().cloned(),
        gaussian_frailty_sd,
        baseline_config,
        baseline_slope,
        baseline_offset_residuals,
        baseline_offset_curvatures,
        fitted_exit_index: Array1::from_vec(fitted_exit_index),
        z_normalization: latent.score_maps[0],
        latent_measure: latent.calibration.primary_measure().clone(),
        latent_law_compression,
        declared_latent_law,
        latent_law_consumed: consumed,
        latent_z_calibrations: latent.calibration.per_score,
        latent_conditioning_reproducible,
        score_covariance: latent.covariance.pooled_covariance().to_dense(),
        conditional_score_covariance: latent.covariance.model().cloned(),
        joint_latent_law: latent.joint,
        time_block_penalties_len: spec.time_block.penalties.len(),
        time_wiggle_degree: spec.timewiggle_block.as_ref().map(|wiggle| wiggle.degree),
        time_wiggle_knots: spec.timewiggle_block.map(|wiggle| wiggle.knots),
        time_wiggle_ncols,
        score_warp_runtime: extra.score_warp.map(|warp| warp.runtime),
        link_dev_runtime: extra.link_dev.map(|deviation| deviation.runtime),
        influence_absorber_width: extra.influence.as_ref().map(|columns| columns.ncols()),
        influence_absorber_design: extra.influence,
    };
    Ok(SolvedFit::Fitted(Box::new(result), missed_anchors))
}

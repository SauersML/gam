//! The public fitting entry point `fit_survival_marginal_slope_terms`.

use super::*;
use crate::fit_orchestration::FitFailure;
use crate::inference::predict_io::FittedLatentScoreMap;
use std::cell::Cell;
use crate::latent_law_compression::{CompressedLaw, DesignPoint, default_design};

/// Recover the terminal hyperparameter vector from the optimizer that owned
/// each coordinate.
///
/// The spatial-joint driver deliberately has no outer certificate on its fast
/// path: ordinary smoothing selection is then owned by `fit_custom_family`,
/// while any disabled spatial coordinates remain fixed at the setup value. A
/// missing spatial certificate is therefore valid only under the driver's
/// exact fast-path predicate; it is never permission to accept an uncertified
/// joint solve.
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

    // `fit_custom_family` owns and certifies rho on this path. Preserve the
    // setup tail verbatim: it is either empty or a disabled, fixed kappa chart.
    let mut theta = setup.theta0();
    theta
        .slice_mut(s![..setup.rho_dim()])
        .assign(fitted_log_lambdas);
    Ok(theta)
}

pub(crate) fn fit_survival_marginal_slope_terms(
    data: ArrayView2<'_, f64>,
    spec: SurvivalMarginalSlopeTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<SurvivalMarginalSlopeFitResult, FitFailure> {
    // The outer search is bounded by deterministic work (iteration/cycle caps
    // and the seed-screening cascade budget), not by wall-clock time (#2055):
    // clipping a fit by elapsed time is non-deterministic and machine-dependent,
    // so a slow-to-converge fit is fixed or bounded by work, never by a timer.
    //
    // gam#2926: a closed form the adequacy screen chose, and the arm a moving law
    // was fitted on, are certified at the converged fit; where the certificate
    // prefers another law, the same spec is re-solved on it from the converged
    // coefficients, and the re-solve carries that certificate.
    //
    // A declared law with many atoms is fit on its certified compression
    // (gam#2928), designed first over the default operating range. Where a
    // converged row's anchor misses the target, the compression is refined at
    // that row's inputs and the fit is repeated on the refined law, a bounded
    // number of times.
    // Only a declared law can be compressed; whether it is, is the certified
    // compression's own decision (`CompressedLaw::compress`).
    if spec.declared_latent_law.is_none() {
        let (outcome, _) =
            fit_survival_marginal_slope_terms_impl(data, spec.clone(), options, kappa_options, &[], None)?;
        return match outcome {
            SurvivalCertifiedFit::Fitted(result) => Ok(*result),
            SurvivalCertifiedFit::ReSolve(fallback) => {
                match fit_survival_marginal_slope_terms_impl(
                    data,
                    spec,
                    options,
                    kappa_options,
                    &[],
                    Some(fallback),
                )?
                .0
                {
                    SurvivalCertifiedFit::Fitted(result) => Ok(*result),
                    SurvivalCertifiedFit::ReSolve(_) => Err(FitFailure::invariant(
                        "survival marginal-slope: a re-solve on the law its certificate chose \
                         asked to be re-solved again, but it carries that certificate",
                    )),
                }
            }
        };
    }
    let mut design = default_design();
    let mut refinements = 0usize;
    loop {
        let (outcome, missed) = fit_survival_marginal_slope_terms_impl(
            data,
            spec.clone(),
            options,
            kappa_options,
            &design,
            None,
        )?;
        // A declared law is the caller's statement about the score: nothing is
        // estimated, so no certificate asks for a re-solve.
        let SurvivalCertifiedFit::Fitted(result) = outcome else {
            return Err(FitFailure::invariant(
                "survival marginal-slope: a fit on a declared latent law asked to be re-solved \
                 on another law, but a declared law carries no certificate",
            ));
        };
        let result = *result;
        if missed.is_empty() {
            return Ok(result);
        }
        let record = result.latent_law_compression.as_ref().ok_or_else(|| {
            FitFailure::invariant(
                "survival marginal-slope declared law compression reported missed anchors \
                 without its record",
            )
        })?;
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
            "[survival-marginal-slope latent-z] declared law compression refinement {refinements}: \
             {} of {} converged anchors missed 10⁻³·SE (largest {:e}); refining at {} of their \
             inputs and refitting (gam#2928)",
            record.anchors_checked - record.anchors_meeting_target,
            record.anchors_checked,
            record.max_delta_over_standard_error,
            missed.len(),
        );
        design.extend(missed);
    }
}

/// What a converged survival fit whose certificate prefers another law hands the
/// re-solve on that law (gam#2926): each score's calibration and law, the label the
/// re-solved fit records, which carries the certificate that chose it, and the
/// coefficients it starts from.
pub(crate) struct SurvivalClosedFormFallback {
    calibrations: Vec<crate::bms::LatentMeasureCalibration>,
    measures: Vec<crate::bms::LatentMeasureKind>,
    consumed: crate::bms::LatentLawConsumed,
    hints: ThetaHints,
}

/// Seeds the one-step non-rigid pilot's `[time, marginal, slope]` coefficients
/// (#808, #2627) into each of those blocks `hints` does not already carry, and
/// returns which it seeded. A re-solve's hints carry its converged fit's mode
/// (gam#2926), which is the nearby problem's operating point, so a carried block
/// keeps it; the pilot seeds a block the re-solve drops and every block of a
/// fresh fit. A seed that is not finite, or whose width is not its current
/// design's (#374), is not installed.
pub(crate) fn seed_uncarried_blocks(
    hints: &mut ThetaHints,
    pilot: [&Array1<f64>; 3],
    widths: [usize; 3],
) -> [bool; 3] {
    let slots = [
        &mut hints.time_beta,
        &mut hints.marginal_beta,
        &mut hints.slope_beta,
    ];
    let mut seeded = [false; 3];
    for (block, slot) in slots.into_iter().enumerate() {
        let seed = pilot[block];
        if slot.is_none() && seed.len() == widths[block] && seed.iter().all(|v| v.is_finite()) {
            *slot = Some(seed.clone());
            seeded[block] = true;
        }
    }
    seeded
}

/// One survival fit's outcome under its latent-law certificate.
pub(crate) enum SurvivalCertifiedFit {
    Fitted(Box<SurvivalMarginalSlopeFitResult>),
    ReSolve(SurvivalClosedFormFallback),
}

/// Refinements of a declared law's compression a fit may run before it
/// refuses (gam#2928).
const DECLARED_LAW_COMPRESSION_REFINEMENTS: usize = 3;

/// The converged slope coefficients a re-solve starts from when it reads the
/// score on the axis `to` and the converged fit read it on `from`, each `(m, s)`
/// with the score `(z − m)/s`, or `None` for the row-varying calibrated `ζ` axis
/// (gam#3477). The slope is `s` times the slope on the score as given, so it
/// carries over scaled by `s_to/s_from` between two fixed axes (a shift is
/// absorbed by the row intercept) and not at all to or from `ζ`.
fn slope_hint_across_score_axes(
    from: Option<(f64, f64)>,
    to: Option<(f64, f64)>,
    beta: &Array1<f64>,
) -> Option<Array1<f64>> {
    match (from, to) {
        _ if from == to => Some(beta.clone()),
        (Some((_, sd_from)), Some((_, sd_to))) => Some(beta.mapv(|b| b * (sd_to / sd_from))),
        _ => None,
    }
}

/// The converged slope coefficients of a closed form, which reads every score as
/// given, carried onto a re-solve that reads score `j` on its standard units
/// `(z_j − m_j)/s_j` (gam#4331). A per-score channel's slope on the standardised
/// score is `s_j` times its slope on the score as given, so the raw coefficients
/// of channel `j` (in the identity coordinates the layout is materialised in)
/// scale by their own `s_j`; a shift is absorbed by the row intercept. A shared
/// channel over several scores reads one slope on the drive, which a different
/// factor per score cannot carry, so it starts afresh.
fn slope_hint_onto_score_units(
    topology: &SlopeTopology,
    score_units: &[(f64, f64)],
    beta: &Array1<f64>,
) -> Option<Array1<f64>> {
    match topology {
        SlopeTopology::Shared if score_units.len() == 1 => {
            slope_hint_across_score_axes(Some((0.0, 1.0)), Some(score_units[0]), beta)
        }
        SlopeTopology::Shared => None,
        SlopeTopology::PerScore { raw_ranges } => {
            let covers = raw_ranges.len() == score_units.len()
                && raw_ranges.last().is_some_and(|range| range.end == beta.len());
            covers.then(|| {
                let mut carried = beta.clone();
                for (range, &(_, sd)) in raw_ranges.iter().zip(score_units) {
                    carried
                        .slice_mut(ndarray::s![range.clone()])
                        .mapv_inplace(|coefficient| coefficient * sd);
                }
                carried
            })
        }
    }
}

/// The converged score-warp and link-deviation coefficients of a solve, read off
/// its block states.
///
/// `build_blocks` pushes `[time, marginal, slope]`, then the score warp when the
/// spec carries one, then the link deviation, so the flex surfaces sit at 3 and
/// 4 (or 3 alone). This is the ONE place that position rule is read, so the
/// outer loop's carry and a re-solve's starting point cannot drift apart.
///
/// A re-solve on another latent law rebuilds the same blocks, and since gam#2948
/// the flex row program anchors on whichever law the family carries, so a warp
/// or deviation coefficient means the same thing under the new law's anchor and
/// the re-solve starts from it.
fn flex_block_hints(
    block_states: &[ParameterBlockState],
    score_warp_present: bool,
    link_dev_present: bool,
) -> (Option<Array1<f64>>, Option<Array1<f64>>) {
    let score_warp_beta = score_warp_present
        .then(|| block_states.get(3).map(|block| block.beta.clone()))
        .flatten();
    let link_dev_beta = link_dev_present
        .then(|| {
            let index = if score_warp_present { 4 } else { 3 };
            block_states.get(index).map(|block| block.beta.clone())
        })
        .flatten();
    (score_warp_beta, link_dev_beta)
}

/// The fit itself, on `compression_design` for a declared law with many atoms
/// (gam#2928). Returns the anchors of the converged fit whose certified error
/// missed its target, which the caller refines at.
pub(crate) fn fit_survival_marginal_slope_terms_impl(
    data: ArrayView2<'_, f64>,
    spec: SurvivalMarginalSlopeTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
    compression_design: &[DesignPoint],
    fallback: Option<SurvivalClosedFormFallback>,
) -> Result<(SurvivalCertifiedFit, Vec<DesignPoint>), FitFailure> {
    let fit_started = std::time::Instant::now();
    let (fallback_law, fallback_hints) = match fallback {
        Some(SurvivalClosedFormFallback {
            calibrations,
            measures,
            consumed,
            hints,
        }) => (Some((calibrations, measures, consumed)), Some(hints)),
        None => (None, None),
    };
    let mut spec = spec;
    // The spec validator checks only what the caller supplied (#2937).
    validate_spec(&spec).map_err(FitFailure::input)?;
    if spec.base_link != InverseLink::Standard(StandardLink::Probit) {
        return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
            reason: format!(
                "survival-marginal-slope currently supports only probit base_link, got {:?}",
                spec.base_link
            ),
        }
        .into());
    }
    let entry_at_origin = Arc::new(
        spec.age_entry
            .mapv(|entry| entry <= crate::survival::base::ENTRY_AT_ORIGIN_THRESHOLD),
    );
    let (z_standardized, policy_normalizations) = standardize_latent_z_matrix_with_policy(
        &spec.z,
        &spec.weights,
        "survival-marginal-slope",
        &spec.latent_z_policy,
    )
    .map_err(FitFailure::input)?;
    spec.z = z_standardized;
    let n = spec.age_entry.len();
    let (initial_sigma, learned_sigma_initial, learned_log_sigma_coordinate) = match &spec.frailty {
        FrailtySpec::GaussianShift {
            scale: FrailtyScale::Fixed { sigma },
        } => (Some(*sigma), None, None),
        FrailtySpec::GaussianShift {
            scale: scale @ FrailtyScale::Learned { initial_sigma },
        } => (
            Some(*initial_sigma),
            Some(*initial_sigma),
            scale.learned_log_sigma_coordinate(),
        ),
        FrailtySpec::None => (None, None, None),
        FrailtySpec::HazardMultiplier { .. } => {
            return Err(SurvivalMarginalSlopeError::InvalidInput {
                reason:
                    "internal: validate_spec should have rejected unsupported marginal-slope frailty"
                        .to_string(),
            }
            .into());
        }
    };
    let (baseline_initial_theta, baseline_lower_theta, baseline_upper_theta) =
        match &spec.baseline_hyper {
            SurvivalMarginalSlopeBaselineHyperSpec::Linear { .. } => {
                (Vec::new(), Vec::new(), Vec::new())
            }
            SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { chart } => {
                let (lower, upper) = chart.theta_bounds();
                (chart.initial_theta().to_vec(), lower.to_vec(), upper.to_vec())
            }
        };
    let probit_scale = probit_frailty_scale(initial_sigma);

    let slope_specs_input = spec
        .slopespecs
        .clone()
        .unwrap_or_else(|| vec![spec.slopespec.clone()]);
    if slope_specs_input.len() != spec.z.ncols() && slope_specs_input.len() != 1 {
        return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
            reason: format!(
                "survival marginal-slope expected either one shared slope spec or one spec per z coordinate (K={}); got {}",
                spec.z.ncols(),
                slope_specs_input.len()
            ),
        }
        .into());
    }
    let mut design_specs = Vec::with_capacity(1 + slope_specs_input.len());
    design_specs.push(spec.marginalspec.clone());
    design_specs.extend(slope_specs_input.iter().cloned());
    // gam#979: give the marginal + slope smooth surfaces the Marra & Wood
    // double penalty so their polynomial-trend null space is identified rather
    // than left flat. Without it that trend direction is a large-signal /
    // tiny-curvature mode that deadlocks the inner joint-Newton (the spectral
    // step drops it #1082 while the certificate requires it #1449) — the
    // survival marginal-slope hang. Applied before the build so the flag is
    // frozen into `joint_specs` and honoured by every subsequent probe / frozen
    // / kappa rebuild. Applied via the ordinary builder so the layered penalty
    // representation stays self-consistent. The time block's affine null space
    // is deliberately left unpenalized (gam#3003): it is the baseline's level
    // and log-time slope, identified by `O(n_events)` curvature (gam#1076).
    for surface_spec in design_specs.iter_mut() {
        enable_surface_identifiability_double_penalty(surface_spec);
    }
    let (_raw_joint_designs, mut joint_specs) =
        build_term_collection_designs_and_freeze_joint(data, &design_specs)?;
    // Rebuild the probe designs from the frozen `joint_specs` so the probe's
    // penalty topology matches the topology produced by every other build path
    // in this optimization. The spatial optimizer's own bootstrap inside
    // `optimize_spatial_length_scale_exact_joint_typed` and every subsequent
    // kappa-driven rebuild feed the basis builder the captured
    // `FrozenTransform` identifiability. Applying that captured transform
    // changes the coefficient chart in which every penalty is represented.
    // Without this rebuild, the probe's
    // penalty count overshoots every subsequent evaluator's measurement of
    // the frozen build, and `evaluate_custom_family_joint_hyper` refuses with
    // a "joint hyper rho dimension mismatch". Mirrors the CTN- and BMS-side
    // fixes in `fit_transformation_normal` and `fit_bernoulli_marginal_slope_terms`.
    let (mut joint_designs, _) = build_term_collection_designs_and_freeze_joint(data, &joint_specs)
        .map_err(|e| FitFailure::from(e).context("failed to rebuild frozen probe SMGS joint designs"))?;
    let marginal_design = joint_designs.remove(0);
    let marginalspec_boot = joint_specs.remove(0);
    // gam#2938: a learned frailty is identified only where the slope's fixed offset
    // leaves a slope surface's span, decided below once that offset is complete; the
    // surfaces' covariate designs are kept for it.
    let slope_surface_designs: Option<Vec<Array2<f64>>> =
        learned_sigma_initial.is_some().then(|| {
            joint_designs
                .iter()
                .map(|surface| surface.design.to_dense())
                .collect()
        });
    let (slope_design, slopespec_boot, slope_topology) =
        combine_slope_surface_designs(joint_designs, &joint_specs).map_err(FitFailure::invariant)?;
    // gam#2765 / gam#2767: if the request asked for a follow-up-varying slope,
    // the block's coefficient design is the covariate design tensored against a
    // time margin, and the layout carries the other two follow-up channels. The
    // `Static` template returns the design untouched, so every model built
    // before this existed takes exactly the same path it did.
    // The COVARIATE factor stays available under its own name: `build_blocks`
    // and `make_family` apply the time margin themselves (the outer spatial
    // search hands them a freshly rebuilt covariate design on every probe), so
    // handing them the already-tensored design would tensor it twice.
    let slope_cov_design = slope_design;
    // Per-score slope surfaces are combined above from their own specs, one
    // intercept per surface. The joint optimizer rebuilds each block from ONE
    // spec, and the concatenation of the surface specs builds a single intercept
    // where the surfaces own K, so the design it hands back is not the one the
    // per-score coefficients live against. With no spatial term on the surfaces
    // (refused below otherwise) the combined design never moves, so every
    // consumer reads it instead of the rebuilt one (gam#2929). The surface specs
    // travel with the fit so a saved model can rebuild each surface.
    let per_score_slope_design: Option<TermCollectionDesign> = slope_topology
        .is_per_score()
        .then(|| slope_cov_design.clone());
    let slope_surface_specs: Option<Vec<TermCollectionSpec>> =
        slope_topology.is_per_score().then(|| joint_specs.clone());
    if slope_topology.is_per_score() {
        if spec.timewiggle_block.is_some() {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "a time wiggle beside a per-score slope over K={} scores is refused: the \
                     per-score likelihood differentiates a baseline that is linear in its \
                     coefficients, so the wiggle would get no gradient and be left out of the fit",
                    spec.z.ncols()
                ),
            }
            .into());
        }
        // The design-ψ terms are formed on the shared-slope row program, so a
        // per-score slope refuses a spatial marginal term rather than
        // differentiate a likelihood other than the one it fits, before the
        // pilot solve. A learned frailty is checked once the slope offset is
        // composed, below.
        if !spatial_length_scale_term_indices(&marginalspec_boot).is_empty() {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "a spatial length-scale term in the marginal formula of a per-score slope \
                     over K={} scores is refused: its length-scale derivatives are formed on the \
                     shared-slope row program, not on the per-score likelihood this fit \
                     optimises (gam#2938)",
                    spec.z.ncols()
                ),
            }
            .into());
        }
    }
    let (slope_design, slope_follow_up) = tensorize_slope_design_over_time(
        slope_cov_design.clone(),
        &spec.slope_template,
    )
    .map_err(FitFailure::invariant)?;
    if slope_follow_up.is_some() {
        // The flex surfaces evaluate the row program through the four-primary
        // frame. Each is a real combination to support, and each is a separate
        // piece of chain rule; refusing by name is honest, whereas running them
        // would silently differentiate a model that is not the one being fitted.
        // A spatial term on the slope surface is supported: the ψ calculus lifts
        // the covariate derivative onto the three channel designs from the stored
        // margin (gam#2767). So is a Gaussian-shift frailty, fixed or learned: its
        // scale reaches the row program as the probit-scale input the follow-up
        // frame applies to all three slope features, and the log-σ hyperparameter
        // calculus differentiates that same frame. So is a time-wiggle baseline:
        // the wiggle deforms only the three location primaries, and its coefficient
        // calculus pulls every slope channel back through its own design row. Its
        // baseline-chart calculus runs the FLEX family program instead, which is
        // why a learned baseline chart stays refused beside it.
        if spec.score_warp.is_some() || spec.link_dev.is_some() {
            return Err(SurvivalMarginalSlopeError::InvalidInput {
                reason: "a follow-up-varying slope is not yet supported together with a \
                         score-warp or link-deviation flex block: those surfaces add their own \
                         primaries on top of the time-constant frame"
                    .to_string(),
            }
            .into());
        }
        if spec.score_influence_jacobian.is_some() {
            return Err(SurvivalMarginalSlopeError::InvalidInput {
                reason: "a follow-up-varying slope is not yet supported together with a CTN \
                         Stage-1 influence absorber: the absorber adds a trailing primary that \
                         the time-constant frame's cross-block assembly indexes by position"
                    .to_string(),
            }
            .into());
        }
        if spec.timewiggle_block.is_some()
            && matches!(
                spec.baseline_hyper,
                SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { .. }
            )
        {
            return Err(SurvivalMarginalSlopeError::InvalidInput {
                reason: "a follow-up-varying slope is not yet supported together with a \
                         time-wiggle baseline whose baseline chart is learned: that chart's \
                         hyperparameter calculus runs the FLEX family program, which carries \
                         the time-constant slope frame"
                    .to_string(),
            }
            .into());
        }
    }
    // A spatial term on the slope surface differentiates the covariate factor the
    // follow-up margin is tensored against, so its penalty derivatives carry the
    // metric the block's penalties do (`time_margin_metric`).
    let slope_psi_template = spec.slope_template.clone();
    let slope_template = spec.slope_template.clone();
    // The outer spatial/kappa search rebuilds the block designs from their term
    // specs on every probe, so the time margin has to be applied where the
    // design is CONSUMED, not once up front. This is that map, applied
    // identically at every consumption site.
    let tensorize_slope = move |design: &TermCollectionDesign| {
        tensorize_slope_design_over_time(design.clone(), &slope_template)
    };
    spec.marginal_offset = marginal_design.compose_offset(
        spec.marginal_offset.view(),
        "survival marginal-slope marginal block",
    )?;
    spec.slope_offset = slope_design.compose_offset(
        spec.slope_offset.view(),
        "survival marginal-slope slope block",
    )?;
    // gam#2768: the automatic latent-measure gate, on the same marginal-index
    // span a(C) BMS conditions on. This has to sit HERE and not beside
    // `standardize_latent_z_matrix_with_policy` above: the conditioning block is
    // the frozen marginal design, which does not exist until the joint build
    // just above. Everything that reads the latent score — the pooled baseline
    // seed, the score covariance Σ, the score-warp seed basis, every design and
    // every kernel evaluation — is therefore sequenced after it, so no consumer
    // can see the uncalibrated axis.
    // gam#2928: a declared law with many atoms is anchored on its certified
    // compression, designed over `compression_design`. The compressed law is
    // what the gate below persists as the fit's latent measure, and every
    // converged anchor is certified against the declared atoms after the solve.
    let declared_law_compression = match spec.declared_latent_law.as_ref() {
        // The declared law is the caller's; compressing it refuses its nodes,
        // weights or tails (#2937).
        Some(law) => CompressedLaw::compress(&law.nodes, &law.weights, compression_design)
            .map_err(FitFailure::input)?,
        None => None,
    };
    // The declared atoms, kept for the saved model beside the compressed law.
    let declared_latent_law = if declared_law_compression.is_some() {
        spec.declared_latent_law.clone()
    } else {
        None
    };
    if let Some(compressed) = declared_law_compression.as_ref() {
        let grid = compressed.grid();
        log::debug!(
            "[survival-marginal-slope latent-z] declared latent law of {} atoms compressed to {} \
             nodes in {} bins for the anchor (gam#2928)",
            compressed.atoms(),
            grid.nodes.len(),
            compressed.bins(),
        );
        spec.declared_latent_law = Some(
            crate::bms::EmpiricalZGrid::new(
                grid.nodes.clone(),
                grid.weights.clone(),
                "survival marginal-slope compressed declared latent law",
            )
            .map_err(FitFailure::invariant)?,
        );
    }
    let mut latent_calibration = match fallback_law {
        // gam#2926: the re-solve of a closed form whose certificate preferred the
        // estimated law anchors on that law, and records why.
        // With several scores it anchors on their joint law, transported on the
        // same conditioning span the gate used, and persists each score's own law.
        Some((calibrations, measures, consumed)) => {
            let k = spec.z.ncols();
            if measures.len() != k || calibrations.len() != k {
                return Err(FitFailure::invariant(format!(
                    "survival marginal-slope re-solve carried {} laws and {} calibrations for \
                     K={k} scores",
                    measures.len(),
                    calibrations.len()
                )));
            }
            let absorber_active = spec
                .score_influence_jacobian
                .as_ref()
                .is_some_and(|jacobian| jacobian.ncols() > 0);
            let conditioning = if absorber_active {
                None
            } else {
                Some(
                    marginal_design
                        .design
                        .try_to_dense_arc("survival marginal-slope re-solve conditioning span")
                        .map_err(FitFailure::input)?,
                )
            };
            let raw_scores = spec.z.clone();
            // A location-scale law the certificate chose replaces the score before
            // any consumer sees it, as the gate's own decision would have.
            for (col, calibration) in calibrations.iter().enumerate() {
                if let crate::bms::LatentMeasureCalibration::ConditionalLocationScale(cal) =
                    calibration
                {
                    let a_block = conditioning.as_ref().ok_or_else(|| {
                        FitFailure::invariant(
                            "survival marginal-slope re-solve on a location-scale law requires \
                             the marginal conditioning block",
                        )
                    })?;
                    let calibrated = FittedLatentScoreMap::conditional_only(cal)
                        .calibrate(raw_scores.column(col), Some(a_block.view()))
                        .map_err(FitFailure::invariant)?;
                    spec.z.column_mut(col).assign(&calibrated);
                }
            }
            SurvivalLatentScoreCalibration {
                per_score: calibrations,
                per_score_measure: measures,
                consumed,
                certificate_laws: vec![None; k],
                moving_law: None,
                raw_scores,
                conditioning,
            }
        }
        // The latent-measure gate reads the caller's scores and declared law.
        None => resolve_survival_latent_score_calibration(&mut spec, &marginal_design, data)
            .map_err(FitFailure::input)?,
    };
    // gam#3477: on a finite law `{u_k, w_k}` the anchor `Σ_k w_k Φ(a + b·u_k) =
    // Φ(q)` with `η = q·c(g) + g·z` is unchanged under `z → (z − m)/s`,
    // `u_k → (u_k − m)/s`, `g → g·s` (the row intercept absorbs the shift), so the
    // score's units are a coordinate choice there, and a fit on an uncalibrated
    // finite law solves in the score's weighted standard units, whatever units it
    // was recorded in (as gam#3231 does for the Bernoulli family). The Gaussian
    // closed form states the score is `N(0, 1)` as given and a calibrated law
    // reads the scale-free `ζ` axis, so both keep the score's own axis.
    //
    // gam#4331: with `K ≥ 2` scores the anchor reads the drive
    // `Σ_j g_j z_j = Σ_j (g_j s_j)·(z_j − m_j)/s_j + Σ_j g_j m_j` on the joint law of
    // the score vector, the empirical joint law of all K columns, so each
    // coordinate's units are a coordinate choice on its own: every uncalibrated
    // coordinate of a fit that anchors on the joint law solves in its own weighted
    // standard units — even one whose own gate kept the Gaussian label, since the
    // joint law replaces the per-score labels — and the persisted law records the
    // K maps. A `K ≥ 2` closed form keeps every score as given.
    let score_count = spec.z.ncols();
    let score_units = (0..score_count)
        .map(|col| {
            crate::bms::weighted_location_scale(
                &spec.z.column(col).to_owned(),
                &spec.weights,
                "survival marginal-slope",
            )
            .map(|units| (units.mean, units.sd))
        })
        .collect::<Result<Vec<(f64, f64)>, String>>()
        .map_err(FitFailure::input)?;
    let joint_law_requested = score_count >= 2
        && latent_calibration
            .per_score_measure
            .iter()
            .any(|measure| !matches!(measure, crate::bms::LatentMeasureKind::StandardNormal));
    let mut fit_units = vec![(0.0, 1.0); score_count];
    if score_count == 1 || joint_law_requested {
        if score_count == 1
            && let Some(candidates) = latent_calibration.moving_law.as_mut()
        {
            candidates.set_standard_units(score_units[0].0, score_units[0].1);
        }
        for col in 0..score_count {
            let measure = std::mem::replace(
                &mut latent_calibration.per_score_measure[col],
                crate::bms::LatentMeasureKind::StandardNormal,
            );
            let (measure, law_units) = crate::bms::finite_law_in_standard_units(
                measure,
                &latent_calibration.per_score[col],
                score_units[col],
            )
            .map_err(FitFailure::invariant)?;
            latent_calibration.per_score_measure[col] = measure;
            let uncalibrated = matches!(
                latent_calibration.per_score[col],
                crate::bms::LatentMeasureCalibration::None
            );
            fit_units[col] = if joint_law_requested && uncalibrated {
                score_units[col]
            } else {
                law_units
            };
        }
    }
    for (col, &units) in fit_units.iter().enumerate() {
        if units != (0.0, 1.0) {
            spec.z
                .column_mut(col)
                .mapv_inplace(|score| (score - units.0) / units.1);
        }
    }
    // Score `j` in the fit is `(z_j − m_j)/s_j` in the policy's units, so each
    // saved map composes the policy's normalisation of that score with it.
    let score_maps: Vec<LatentZNormalization> = policy_normalizations
        .iter()
        .zip(fit_units.iter())
        .map(|(policy, &(mean, sd))| LatentZNormalization {
            mean: policy.mean + policy.sd * mean,
            sd: policy.sd * sd,
        })
        .collect();
    let z_normalization = score_maps[0];
    // The slope offset is a slope on each score as given; on the fit's score
    // `(z_j − m_j)/s_j` the same slope is `s_j` times it (prediction applies the
    // identical factor). The shared channel and the single-score consumers read
    // score 0's factor; per-score channels read their own below.
    let raw_slope_offset = spec.slope_offset.clone();
    spec.slope_offset *= z_normalization.sd;
    // gam#2766: `Σ` in this family's defining identity is `Var(z | a)`, so the
    // pooled matrix above is only the right object when that conditional
    // covariance does not move. One robust Rao score test per score PAIR, on the
    // SAME conditioning span the gam#2768 gate just used and at the same level,
    // decides that; when it fires the fit consumes a materialised `Σ(a_i)` per
    // row instead. It is sequenced here, after the latent-measure gate, because
    // it must see the calibrated score the kernel will see.
    let score_covariance = resolve_score_covariance_field(
        spec.z.view(),
        spec.weights.view(),
        latent_calibration
            .conditioning
            .as_ref()
            .map(|design| design.view()),
    )
    .map_err(FitFailure::unclassified)?;
    // gam#2923: the measure the gate settled on. An empirical measure means the
    // fit runs the anchored frame — the marginal identity solved on that law per
    // row — instead of the Gaussian closed form; the law is materialised once
    // here and every family the search builds shares it.
    //
    // gam#2929: with K ≥ 2 scores the anchor reads the law of the drive `rᵀz`,
    // so what the fit declares is the joint law of the score vector, transported
    // to each context by the covariance field resolved just above. Sequenced
    // after that field because its conditional model IS the transport.
    let mut joint_latent_law: Option<SurvivalJointLatentLaw> = None;
    let latent_law: Option<Arc<SurvivalLatentLaw>> = if spec.z.ncols() >= 2 {
        if latent_calibration
            .per_score_measure
            .iter()
            .any(|measure| !matches!(measure, crate::bms::LatentMeasureKind::StandardNormal))
        {
            if let Some(reason) = joint_latent_law_measure_refusal(
                spec.z.ncols(),
                &latent_calibration.per_score_measure,
            ) {
                return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration { reason }.into());
            }
            let (persisted, runtime) = build_joint_latent_law(
                spec.z.view(),
                spec.weights.view(),
                &score_covariance,
                latent_calibration
                    .conditioning
                    .as_ref()
                    .map(|design| design.view()),
                &score_maps,
                &latent_calibration.per_score,
                DEFAULT_JOINT_LATENT_NODES,
            )
            .map_err(FitFailure::unclassified)?;
            joint_latent_law = Some(persisted);
            Some(Arc::new(SurvivalLatentLaw::from_joint(
                latent_calibration.primary_measure().clone(),
                runtime,
            )))
        } else {
            None
        }
    } else {
        SurvivalLatentLaw::from_kind(latent_calibration.primary_measure(), n)
            .map_err(FitFailure::invariant)?
            .map(Arc::new)
    };
    if let Some(law) = latent_law.as_ref()
        && let Some(reason) = anchored_kernel_unavailable_reason(&spec)
    {
        return Err(FitFailure::input(format!(
            "survival marginal-slope latent-measure gate produced a {} latent law, but {reason}",
            if law.joint().is_some() {
                "joint"
            } else {
                match &law.kind {
                    crate::bms::LatentMeasureKind::GlobalEmpirical { .. } => "global-empirical",
                    crate::bms::LatentMeasureKind::LocalEmpirical { .. } => "local-empirical",
                    crate::bms::LatentMeasureKind::StandardNormal => "standard-normal",
                }
            }
        )));
    }
    let z_primary = spec.z.column(0).to_owned();
    // The pilot reads score 0, so its variance is that score's conditional
    // variance `Σ(a_i)₀₀` from the field the fitted likelihood reads (gam#2952).
    let z_primary_variance = Array1::from_shape_fn(z_primary.len(), |row| {
        score_covariance.at_row(row).to_dense()[[0, 0]]
    });
    let baseline_started = std::time::Instant::now();
    let baseline_slope = pooled_survival_baseline(
        &spec.event_target,
        &spec.weights,
        &entry_at_origin,
        &z_primary,
        &z_primary_variance,
        &spec.time_block.offset_entry,
        &spec.time_block.offset_exit,
        &spec.time_block.derivative_offset_exit,
        probit_scale,
    )?;
    log::debug!(
        "[survival-marginal-slope] baseline seed slope={:.6e} elapsed={:.3}s",
        baseline_slope,
        baseline_started.elapsed().as_secs_f64(),
    );
    let common_slope_offset = &spec.slope_offset + baseline_slope;
    // gam#4331: per-score channel `j` carries the raw slope offset in score `j`'s
    // own fit units, `s_j·o + b₀`.
    let per_score_slope_offsets = slope_topology.is_per_score().then(|| {
        let mut offsets = Array2::<f64>::zeros((n, score_count));
        for (col, map) in score_maps.iter().enumerate() {
            offsets
                .column_mut(col)
                .assign(&raw_slope_offset.mapv(|offset| map.sd * offset + baseline_slope));
        }
        offsets
    });
    if let Some(surfaces) = slope_surface_designs.as_ref() {
        // gam#2938: the offset every slope surface carries is now complete. Where it
        // lies in each surface's span nothing in the likelihood identifies σ, so the
        // fit is refused before the pilot solve. On a follow-up-varying slope the
        // time margin is a partition of unity, so a covariate design's span sits
        // inside its channels' span at every follow-up time.
        use crate::survival::lognormal_kernel::{FrailtyIdentification, frailty_identification};
        let views: Vec<_> = surfaces.iter().map(|surface| surface.view()).collect();
        match frailty_identification(&views, common_slope_offset.view())
            .map_err(FitFailure::invariant)?
        {
            FrailtyIdentification::NotIdentified { .. } => {
                return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                    reason: LEARNED_FRAILTY_NOT_IDENTIFIED.to_string(),
                }
                .into());
            }
            FrailtyIdentification::Undecided { surface } => {
                return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                    reason: format!(
                        "a learned Gaussian-shift frailty σ is refused: slope surface {surface}'s \
                         column space is not separated from rounding at its rank boundary, so \
                         whether the slope offset identifies σ cannot be decided (gam#2938)"
                    ),
                }
                .into());
            }
            // Where the offset identifies σ, the log σ terms are formed on the
            // shared-slope row program, so a per-score slope refuses rather than
            // differentiate a likelihood other than the one it fits.
            FrailtyIdentification::IdentifiedByOffset { .. } if slope_topology.is_per_score() => {
                return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                    reason: format!(
                        "a learned Gaussian frailty on a per-score slope over K={} scores, \
                         identified only by the slope's fixed offset, is refused: its log-σ \
                         derivatives are formed on the shared-slope row program, not on the \
                         per-score likelihood this fit optimises (gam#2938)",
                        spec.z.ncols()
                    ),
                }
                .into());
            }
            FrailtyIdentification::IdentifiedByOffset { .. } => {}
        }
    }
    if slope_topology.is_per_score() && slope_topology.score_count() != spec.z.ncols() {
        return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
            reason: format!(
                "survival marginal-slope has {} per-score slope channels but latent score dimension K={}",
                slope_topology.score_count(),
                spec.z.ncols(),
            ),
        }
        .into());
    }
    let time_penalties_len = spec.time_block.penalties.len();
    let mut cross_block_warnings: Vec<CrossBlockIdentifiabilityWarning> = Vec::new();
    // Cross-block W metric: build the survival rigid pooled-probit pilot η
    // ONCE and use the survival row neg-log Hessian diagonal wrt η₁ at the
    // pilot for both flex anchor orthogonalisations below
    // (`survival_pilot_irls_row_metric_at_eta` — see its doc for the exact
    // formula; matches `u2_eta1` in `row_primary_closed_form`). Using
    // `&spec.weights` (uniform sample weights) instead would make A and C̃
    // merely Euclidean-orthogonal — at PIRLS time `Aᵀ W_pirls C̃ ≠ 0`, the
    // joint Hessian carries a near-null direction along the W-metric alias,
    // and REML can drive the flex block's λ small enough that the alias
    // direction's joint Hessian eigenvalue collapses (the `rho≈2.0`,
    // constant `step_inf`, growing `beta_inf` runaway documented for BMS).
    // The earlier copy of BMS's `w · φ(η)² / (Φ(η)(1−Φ(η)))` was a probit-
    // shaped proxy, not the survival row curvature; using the actual
    // survival curvature here matches the inner product PIRLS sees on this
    // family. Analog of bernoulli_marginal_slope.rs:19213-19214 + :19355-19356.
    // Build the location anchor design once, ahead of both the cross-block
    // W-metric pilot and the cross-block residualisation calls below. The
    // pilot needs it to compute a one-step IRLS refinement of η₁ that
    // varies per row; reusing it for the residualisation calls keeps the
    // anchor matmul width consistent between fit time and predict time
    // (`predict.rs` ~1158 enforces `[time_exit | marginal]` width on the
    // saved `anchor_correction_matrix`).
    let location_anchor_design = DesignMatrix::hstack(vec![
        spec.time_block.design_exit.clone(),
        marginal_design.design.clone(),
    ])
    .map_err(|e| {
        FitFailure::invariant(format!(
            "survival marginal-slope cross-block anchor stack failed to concatenate time + marginal design at training rows: {e}"
        ))
    })?;
    // Non-rigid pilot η₁ via one IRLS step on the rigid joint design
    // `[T_exit | M | G]`. The offset-only `survival_rigid_pilot_eta` was a
    // near-constant scalar when training offsets are uniform (the typical
    // large-scale case), which collapses the cross-block W metric onto a
    // single direction and lets `link_dev` alias `score_warp_dev` along
    // the scalar PRS-axis path documented in the original audit (item #3
    // of the principled fix: link_dev seed must reflect actual fitted
    // exit-location and slope surfaces, not just data offsets). One
    // Newton step is sufficient for the cross-block residualisation: we
    // need a per-row-varying η₁ that respects event/weight structure, not
    // a converged β.
    let pilot = survival_nonrigid_pilot_eta(
        n,
        &location_anchor_design,
        &slope_design.design,
        &z_primary,
        &spec.time_block.offset_exit,
        &spec.marginal_offset,
        &spec.slope_offset,
        baseline_slope,
        &spec.weights,
        &spec.event_target,
        probit_scale,
    )
    .map_err(FitFailure::numerical)?;
    // Split the location half of the pilot's joint Newton step back into the
    // two blocks it was stacked from at line ~193. `location_anchor_design`
    // is `hstack([time_block.design_exit, marginal_design.design])`, so the
    // split point is the time design's column count and the widths below are
    // exact by construction — a mismatch is a structural bug in this function,
    // not a recoverable condition, so it is an error rather than a silent skip.
    let pilot_time_width = spec.time_block.design_exit.ncols();
    let pilot_marginal_width = marginal_design.design.ncols();
    if pilot.location_beta.len() != pilot_time_width + pilot_marginal_width {
        return Err(FitFailure::invariant(format!(
            "survival marginal-slope non-rigid pilot returned a location-block coefficient \
             vector of length {} but the anchor design it was solved against stacks \
             time_exit({}) + marginal({}) = {} columns; the pilot warm start cannot be \
             attributed to its blocks",
            pilot.location_beta.len(),
            pilot_time_width,
            pilot_marginal_width,
            pilot_time_width + pilot_marginal_width,
        )));
    }
    let pilot_time_beta = pilot
        .location_beta
        .slice(s![..pilot_time_width])
        .to_owned();
    let pilot_marginal_beta = pilot
        .location_beta
        .slice(s![pilot_time_width..])
        .to_owned();
    let pilot_slope_beta = pilot.slope_beta;
    let cross_block_pilot_eta = pilot.eta1;
    let cross_block_pilot_w = survival_pilot_irls_row_metric_at_eta(
        &cross_block_pilot_eta,
        &spec.weights,
        &spec.event_target,
    )
    .map_err(|e| FitFailure::numerical(format!("survival cross-block W metric construction: {e}")))?;
    // Absorbed Stage-1 influence columns `Z̃_infl` (#461, design §3). When the
    // workflow chained a CTN Stage-1 into this marginal-slope fit,
    // `spec.score_influence_jacobian` carries the out-of-fold `J = ∂z/∂θ₁`. The
    // realized leakage directions `Z_infl = diag(s_f·β̂₀)·J` are residualized
    // against the marginal location span in the rigid-pilot row metric
    // (`cross_block_pilot_w`) — keeping the slope-aligned component — and
    // hosted as a dedicated additive absorber block whose coefficient `γ` shifts
    // the de-nested observed index `η₁` by `+Z̃_infl·γ`. β̂₀(x_i) is the
    // rigid-pilot slope `baseline_slope + slope_offset[i]`; `s_f =
    // probit_scale`. The math (residualize against the protected span +
    // REML-learned ridge absorber) is the single source of truth shared with the
    // BMS family via `marginal_slope_orthogonal`; survival differs in the
    // protected span (marginal only, retaining slope, where BMS protects
    // marginal + slope) and in the host structure — a dedicated `η₁` channel
    // rather than BMS's widened marginal index, because the survival marginal
    // block feeds the time-quantile
    // location `q·c(g)` (scaled), not a flat additive index. `None` ⇒ raw `z`,
    // and the free `score_warp` spline below is the x-free-column fallback.
    let influence_absorber_residualized: Option<Array2<f64>> = if let Some(jac) = spec
        .score_influence_jacobian
        .as_ref()
        .filter(|jac| jac.ncols() > 0)
    {
        // A zero-column Jacobian carries no leakage directions ⇒ no absorber.
        use crate::marginal_slope_orthogonal::residualized_influence_block;
        let marginal_dense = marginal_design
            .design
            .try_to_dense_by_chunks("survival marginal-slope influence-absorber marginal span")
            .map_err(FitFailure::input)?;
        // `β̂₀(x_i)` is the rigid-pilot slope; `s_f = probit_scale`.
        let rigid_slope_at_rows = &spec.slope_offset + baseline_slope;
        // Z̃_infl = residualize(diag(s_f·β̂₀)·J, marginal, W) — the combined core
        // builder (single source of truth shared with the BMS absorber site). It
        // takes the raw n×p₁ J and encapsulates the full §3 sequence: build
        // Z_infl, project out the marginal span through the rank-certified
        // pseudo-inverse of the weighted marginal Gram, and finite-check (Err on
        // non-finite), so this caller passes no tolerance and propagates the error.
        let residualized = residualized_influence_block(
            jac,
            &rigid_slope_at_rows,
            probit_scale,
            marginal_dense.view(),
            &cross_block_pilot_w,
        )
        .map_err(|reason| SurvivalMarginalSlopeError::NumericalFailure { reason })?;
        Some(residualized)
    } else {
        None
    };
    // `location_anchor_design` was built above (alongside the non-rigid
    // pilot η) and is reused here for the cross-block residualisation
    // calls. Keeping the construction at one site means the
    // predict-time `anchor_correction_matrix` width contract — survival
    // prediction routes through `BernoulliMarginalSlopePredictor`
    // (`survival_predict.rs:2458`) which passes
    // `[time_block.design_exit | timewiggle_exit | cov_design]` and
    // `predict.rs:1158` treats AS-IS as the parametric anchor — is
    // satisfied by a single source of truth.
    // Score-warp: build the scalar base DeviationPrepared, apply cross-
    // block identifiability reparameterisation against the parametric
    // anchor union (marginal + slope) on the underlying runtime, then
    // re-stripe across z coordinates. Reparameterising on the scalar base
    // BEFORE the direct-sum striping is the principled order: the per-z
    // stripes share a single runtime, so installing the W-metric residual
    // (`anchor_residual` + cached `anchor_rows_at_training`) once means
    // every stripe inherits the same orthogonal-complement basis when
    // `design_at_training_with_residual` is called. Without this, the
    // score-warp block carries its own constant / low-order η-polynomial
    // direction on every z stripe, producing the alias pencil
    //   score_warp_dev[k] ≡ marginal_surface[m] ≡ slope_surface[ℓ]
    // and (against the already-reparameterised link-dev) the
    //   score_warp_dev[k] ≡ link_dev[k]
    // overlap chain documented by the identifiability audit.
    let score_warp_prepared = if let Some(cfg) = spec.score_warp.as_ref() {
        let score_dim = spec.z.ncols();
        if score_dim == 0 {
            return Err(SurvivalMarginalSlopeError::InvalidInput {
                reason: "survival score-warp requires at least one z coordinate".to_string(),
            }
            .into());
        }
        let mut base = build_score_warp_deviation_block_from_seed(&z_primary, cfg)
            .map_err(crate::gamlss::wiggle_basis_failure)?;
        let parametric_anchors: [(&DesignMatrix, ParametricAnchorBlock); 2] = [
            (&location_anchor_design, ParametricAnchorBlock::Marginal),
            (&slope_design.design, ParametricAnchorBlock::Slope),
        ];
        let outcome = install_compiled_flex_block_into_runtime(
            &mut base,
            &z_primary,
            cfg,
            &parametric_anchors,
            &[],
            &cross_block_pilot_w,
        )
        .map_err(FitFailure::unclassified)?;
        match outcome {
            FlexCompileOutcome::Reparameterised => Some(
                stripe_score_warp_across_z_coords(base.block, base.runtime, &spec.z)
                    .map_err(FitFailure::invariant)?,
            ),
            FlexCompileOutcome::FullyAliased { reason } => {
                // Record via the structured channel. The block is still
                // included with its original (non-compiled) design so the
                // unified audit's canonicalize_for_identifiability_with_operating_scalars sees it
                // and attributes the drop to score_warp_dev via
                // dropped_columns (gauge_priority=80 is below marginal=150
                // and slope=120 so RRQR correctly demotes score_warp_dev).
                // No family-side log.warn — the audit's DroppedColumn record
                // IS the authoritative structured report.
                cross_block_warnings.push(CrossBlockIdentifiabilityWarning {
                    candidate_label: "score_warp",
                    anchor_summary: "marginal+slope".to_string(),
                    reason,
                });
                Some(
                    stripe_score_warp_across_z_coords(base.block, base.runtime, &spec.z)
                        .map_err(FitFailure::invariant)?,
                )
            }
        }
    } else {
        None
    };
    let link_dev_prepared = if let Some(cfg) = spec.link_dev.as_ref() {
        // q0_seed and the cross-block W-metric pilot η are intentionally the
        // same vector: the link-deviation basis is anchored at this η, and
        // the orthogonalisation metric uses the IRLS Hessian row weight at
        // the same η so `Aᵀ W C̃ = 0` holds in the inner product the joint
        // Hessian sees during PIRLS.
        let q0_seed = cross_block_pilot_eta.clone();
        let padded_seed = padded_deviation_seed(&q0_seed, 1.0, 0.5);
        let mut prepared = build_link_deviation_block_from_knots_design_seed_and_weights(
            &padded_seed,
            &q0_seed,
            cfg,
        )
        .map_err(crate::gamlss::wiggle_basis_failure)?;
        // Cross-block identifiability: residualise the link-deviation
        // basis against the parametric anchor union (marginal + slope
        // designs) at training rows so its column span is orthogonal
        // to span(X_marginal, X_slope). Without this, the link-dev
        // basis's constant / low-order η-polynomial directions are
        // exactly the constant columns carried by marginal_surface and
        // slope_surface, producing the alias pencil
        //   link_dev[k] ≡ marginal_surface[m] ≡ slope_surface[ℓ]
        // documented by the identifiability audit (joint rank collapse
        // from 51 → 38 on the large-scale binary-outcome fit). After
        // the W-metric eigendecomposition installs `T_lw` on the
        // DeviationRuntime, the joint design has full numerical column
        // rank with respect to (marginal, slope) and the joint
        // penalised Hessian satisfies `σ_min(joint H + S) ≥ λ_min(S) > 0`
        // for every β. This mirrors the BMS construction site at
        // bernoulli_marginal_slope.rs:18236, transplanted here because
        // SMGS had no cross-block reparam call. The W metric routed in
        // here is the survival row neg-log Hessian diagonal wrt η₁ at the
        // rigid pooled-probit pilot η (see `cross_block_pilot_w` above —
        // matches `u2_eta1` in `row_primary_closed_form`); this is the
        // inner product the joint penalised Hessian sees during PIRLS, so
        // `Aᵀ W C̃ = 0` after the reparam survives into PIRLS rather than
        // holding only under uniform `spec.weights`.
        // Thread the now-reparameterised score-warp basis at training rows
        // as a flex-evaluation anchor so the link-deviation basis is jointly
        // orthogonal to span(marginal, slope, score_warp). Mirrors BMS at
        // bernoulli_marginal_slope.rs:18291-18307. For the per-z striped
        // score-warp, only the primary-coordinate basis is needed as a flex
        // anchor (score-warp's per-z stripes share a single underlying
        // basis, all in the same orthogonal complement of the parametric
        // anchors after the score-warp reparam above), so we evaluate the
        // reparameterised runtime at z_primary.
        let score_warp_anchor_design = score_warp_prepared
            .as_ref()
            .map(|sw| sw.runtime.design_at_training_with_residual(&z_primary))
            .transpose()
            .map_err(FitFailure::invariant)?;
        let parametric_anchors: [(&DesignMatrix, ParametricAnchorBlock); 2] = [
            (&location_anchor_design, ParametricAnchorBlock::Marginal),
            (&slope_design.design, ParametricAnchorBlock::Slope),
        ];
        let flex_anchor_slot: Option<&Array2<f64>> = score_warp_anchor_design.as_ref();
        let flex_anchors: Vec<&Array2<f64>> = flex_anchor_slot.into_iter().collect();
        let outcome = install_compiled_flex_block_into_runtime(
            &mut prepared,
            &q0_seed,
            cfg,
            &parametric_anchors,
            &flex_anchors,
            &cross_block_pilot_w,
        )
        .map_err(FitFailure::unclassified)?;
        match outcome {
            FlexCompileOutcome::Reparameterised => Some(prepared),
            FlexCompileOutcome::FullyAliased { reason } => {
                // Record via the structured channel. Keep the original
                // (non-compiled) design so the unified audit sees link_dev
                // with its original columns and attributes the alias drop
                // via dropped_columns (gauge_priority=60 < marginal=150 /
                // slope=120 so RRQR correctly demotes link_dev).
                cross_block_warnings.push(CrossBlockIdentifiabilityWarning {
                    candidate_label: "link_deviation",
                    anchor_summary: "marginal+slope".to_string(),
                    reason,
                });
                Some(prepared)
            }
        }
    } else {
        None
    };
    // Penalty seeds for the flex/aux blocks beyond the core (time/marginal/
    // slope). The absorbed influence block (#461) contributes ONE trailing
    // REML-learned identity penalty on γ: the outer optimizer selects the
    // absorber precision like any other random-effect variance, seeded at the
    // ln(n) leakage scale (SPEC: shrinkage is explicit or REML-selected, never
    // a pinned magic constant). The absorber columns are residualized against
    // the marginal span, so a small learned λ cannot absorb genuine β(x)
    // signal; a large learned λ recovers the null correction.
    let extra_rho0 = {
        let mut out = Vec::new();
        if let Some(ref prepared) = score_warp_prepared {
            out.extend(std::iter::repeat_n(0.0, prepared.block.penalties.len()));
        }
        if let Some(ref prepared) = link_dev_prepared {
            out.extend(std::iter::repeat_n(0.0, prepared.block.penalties.len()));
        }
        if influence_absorber_residualized.is_some() {
            // The absorber's single learned ridge sits at the trailing extra
            // slot; its natural scale centres its resolution-derived outer domain.
            out.push(crate::marginal_slope_orthogonal::influence_absorber_log_lambda(n));
        }
        out
    };
    // The time penalties act on the base columns and, with a time wiggle, on the
    // warp's Jacobian at the baseline predictor, not on the design's zero
    // placeholder tail. Seeds and the ρ domain are both read against that acting
    // design (#3061).
    let time_acting_exit = time_block_acting_exit_design(
        &spec.time_block.design_exit,
        spec.time_block.offset_exit.view(),
        spec.timewiggle_block.as_ref(),
    )
    .map_err(FitFailure::input)?;
    let core_rho0_seed: Vec<f64> = {
        let mut seeds = Vec::with_capacity(
            time_penalties_len + marginal_design.penalties.len() + slope_design.penalties.len(),
        );
        // A seed refuses a design or penalty with no usable Gram scale, a
        // degenerate block the caller's data produced (#2937).
        seeds.extend(
            time_block_log_lambda_seeds(
                &time_acting_exit,
                &spec.time_block.penalties,
                spec.timewiggle_block.as_ref().map_or(0, |wiggle| wiggle.ncols),
            )
            .map_err(FitFailure::input)?,
        );
        seeds.extend(block_log_lambda_seeds(
            &marginal_design.design,
            marginal_design.penalties.iter().map(|bp| &bp.local),
        )
        .map_err(FitFailure::input)?);
        seeds.extend(block_log_lambda_seeds(
            &slope_design.design,
            slope_design.penalties.iter().map(|bp| &bp.local),
        )
        .map_err(FitFailure::input)?);
        seeds
    };
    // The ρ domain per coordinate, in the layout the seeds above use: the time
    // block's penalties against its acting exit design, the marginal and slope blocks
    // against their own designs, the prepared extra blocks against theirs, and
    // the absorber's identity ridge against the residualized influence columns
    // it penalizes (#2812, #2902 item 15).
    let (rho_lower, rho_upper) = {
        let mut lower = Vec::with_capacity(core_rho0_seed.len() + extra_rho0.len());
        let mut upper = Vec::with_capacity(core_rho0_seed.len() + extra_rho0.len());
        let (lo, hi) = crate::fit_orchestration::drivers::penalized_block_rho_domain(
            &time_acting_exit,
            spec.time_block.penalties.iter(),
        );
        lower.extend(lo);
        upper.extend(hi);
        for design in [&marginal_design, &slope_design] {
            let (lo, hi) = crate::fit_orchestration::drivers::joint_rho_resolvability_domain(
                &design.design,
                &design.penalties,
                design.penalties.len(),
            );
            lower.extend(lo.iter().copied());
            upper.extend(hi.iter().copied());
        }
        let mut extra_blocks: Vec<(&DesignMatrix, Vec<Array2<f64>>)> = Vec::new();
        if let Some(prepared) = score_warp_prepared.as_ref() {
            extra_blocks.push((
                &prepared.block.design,
                prepared.block.penalties.iter().map(|p| p.to_dense()).collect(),
            ));
        }
        if let Some(prepared) = link_dev_prepared.as_ref() {
            extra_blocks.push((
                &prepared.block.design,
                prepared.block.penalties.iter().map(|p| p.to_dense()).collect(),
            ));
        }
        for (design, dense) in &extra_blocks {
            let (lo, hi) =
                crate::fit_orchestration::drivers::penalized_block_rho_domain(design, dense.iter());
            lower.extend(lo);
            upper.extend(hi);
        }
        if let Some(absorber) = influence_absorber_residualized.as_ref() {
            let (lo, hi) = crate::fit_orchestration::drivers::penalized_block_rho_domain(
                &DesignMatrix::from(absorber.clone()),
                [&Array2::<f64>::eye(absorber.ncols())],
            );
            lower.extend(lo);
            upper.extend(hi);
        }
        (Array1::from_vec(lower), Array1::from_vec(upper))
    };
    let setup = joint_setup(
        data,
        time_penalties_len,
        &marginalspec_boot,
        marginal_design.penalties.len(),
        &slopespec_boot,
        slope_design.penalties.len(),
        &core_rho0_seed,
        &extra_rho0,
        rho_lower,
        rho_upper,
        &baseline_initial_theta,
        &baseline_lower_theta,
        &baseline_upper_theta,
        learned_log_sigma_coordinate,
        kappa_options,
    )?;

    // A re-solve on another law starts from its converged fit's coefficients
    // (gam#2926). That fit's mode is the nearby problem's operating point, so a
    // block it carries is never reseeded: the one-step pilot below seeds only
    // the blocks it drops, and the rigid pilot does not run.
    let re_solve = fallback_hints.is_some();
    let hints = RefCell::new(fallback_hints.unwrap_or_default());
    // #808 operating-point warm start for the slope block. The inner
    // joint-Newton seeds each block at `spec.initial_beta` (→ `hints.slope_beta`
    // via `build_slope_blockspec`). At the default `g = 0` seed the slope
    // block is W-null (the slope-channel IRLS weight vanishes at the null slope),
    // so the inner cannot take its first step and freezes (the #808 stall). Seed
    // it instead at the one-step non-rigid pilot's slope coefficients, which
    // put `g` at the operating point (`g ≈ 0.3`) where the slope channel carries
    // information and the block is full-rank — breaking the chicken-and-egg so the
    // inner moves and converges to the true data optimum. It is only a warm start,
    // so the converged β is the data optimum (zero bias; the slope estimand is
    // recovered, NOT dropped or pinned to zero). Width-guarded against any
    // slope design rebuild.
    //
    // #2627 operating-point warm start for the time and marginal blocks — the
    // other half of the very same one-step joint Newton solve that produced
    // the slope seed above. Until now that half was computed, used to form
    // the pilot's per-row `q_delta`, and then discarded, so both blocks
    // cold-started at β = 0: the time surface pinned to the guard-linear
    // baseline `q'(t) ≡ derivative_guard` and the covariate location surface
    // flat. The joint objective is not concave in β (the effective row weight
    // `c(g) = √(1 + s(g)²)` couples slope with location multiplicatively;
    // `custom_family_impl.rs` opts into `levenberg_on_ill_conditioning` and
    // `exact_newton_joint_hessian_beta_dependent` for exactly that reason), so
    // an out-of-basin start is not recoverable by the inner solver: every ρ
    // seed's validation fit refuses with a stationarity residual that never
    // improves, and the outer ρ-search reports `solver_started = 0` without
    // ever starting. Seeding the two blocks at the pilot's operating point is
    // the #1108 repair applied here — only the starting point moves; the exact
    // objective, gradient and Hessian are unchanged, so the converged fit is
    // still the data optimum.
    //
    // The time seed is NOT feasibility-checked here on purpose: `build_blocks`
    // already routes every time hint through `project_onto_linear_constraints`
    // against the live derivative-guard constraint set, which is the single
    // source of truth for `γ ≥ 0` / `Aβ ≥ b`. Duplicating that projection here
    // would fork it.
    //
    // Both widths are re-checked against the CURRENT designs rather than
    // asserted: the pilot solves on the raw designs, and `build_blocks` may
    // hand back identifiability-reduced ones (#374). A width mismatch is a
    // real, non-buggy state, so it falls back to the cold seed — but it is
    // logged, because a silently dropped warm start is indistinguishable from
    // a warm start that did not help.
    {
        let mut hints_mut = hints.borrow_mut();
        let carried = [
            hints_mut.time_beta.is_some(),
            hints_mut.marginal_beta.is_some(),
            hints_mut.slope_beta.is_some(),
        ];
        let [time_installed, marginal_installed, slope_installed] = seed_uncarried_blocks(
            &mut hints_mut,
            [&pilot_time_beta, &pilot_marginal_beta, &pilot_slope_beta],
            [
                spec.time_block.design_exit.ncols(),
                marginal_design.design.ncols(),
                slope_design.design.ncols(),
            ],
        );
        log::debug!(
            "[survival-marginal-slope/pilot] #2627 location warm start: \
             time_installed={time_installed} (len={} vs design_exit={}), \
             marginal_installed={marginal_installed} (len={} vs marginal={}), \
             slope_installed={slope_installed}, \
             re-solve carries [time, marginal, slope]={carried:?}, \
             |time_beta|_inf={:.6e}, |marginal_beta|_inf={:.6e}",
            pilot_time_beta.len(),
            spec.time_block.design_exit.ncols(),
            pilot_marginal_beta.len(),
            marginal_design.design.ncols(),
            pilot_time_beta.iter().fold(0.0_f64, |a, v| a.max(v.abs())),
            pilot_marginal_beta
                .iter()
                .fold(0.0_f64, |a, v| a.max(v.abs())),
        );
    }
    // Whether the member being solved is the Jeffreys/Firth-armed one. Every
    // family `make_family` builds reads it, so the pilot, the capability
    // probe, the outer search, the final fit and the post-fit certificates of
    // one member all evaluate one objective (gam#2994, gam#2995).
    let route_armed = Cell::new(false);

    let event = Arc::new(spec.event_target.clone());
    let weights = Arc::new(spec.weights.clone());
    let z = Arc::new(spec.z.clone());
    let derivative_guard = spec.derivative_guard;

    let design_entry = spec.time_block.design_entry.clone();
    let design_exit = spec.time_block.design_exit.clone();
    let design_derivative_exit = spec.time_block.design_derivative_exit.clone();
    let offset_entry = Arc::new(spec.time_block.offset_entry.clone());
    let offset_exit = Arc::new(spec.time_block.offset_exit.clone());
    let derivative_offset_exit = Arc::new(spec.time_block.derivative_offset_exit.clone());
    let time_block_ref = spec.time_block.clone();
    let score_warp_runtime = score_warp_prepared.as_ref().map(|p| p.runtime.clone());
    let link_dev_runtime = link_dev_prepared.as_ref().map(|p| p.runtime.clone());
    let derived_time_wiggle_ncols = spec
        .timewiggle_block
        .as_ref()
        .map(|timewiggle| time_wiggle_basis_ncols(&timewiggle.knots, timewiggle.degree))
        .transpose()
        .map_err(FitFailure::input)?;
    // The time block is a coordinate cone: validation proved D >= 0 (up to the
    // builder's accumulation roundoff) and offsets >= guard (under the shared
    // guard feasibility band), so β >= 0 implies `D β + o >= guard` at every
    // row within that same band.
    // A single identity cone lets the custom-family solver recognize the
    // simple lower-bound problem instead of hundreds of dense row constraints.
    let time_linear_constraints = LinearInequalityConstraints::from_per_coordinate_lower_bounds(
        &Array1::<f64>::zeros(design_exit.ncols()),
    );

    let intercept_warm_starts = new_intercept_warm_start_cache(n);
    let flex_jet_arenas = new_flex_jet_arena_pool();
    let initial_hyper_theta = setup.theta0();
    let family_coordinate_start = setup.rho_dim() + setup.log_kappa_dim();
    let baseline_axis_count = baseline_initial_theta.len();
    let sigma_coordinate = learned_sigma_initial
        .is_some()
        .then_some(family_coordinate_start + baseline_axis_count);
    let sigma_from_theta = |theta: &Array1<f64>| -> Result<Option<f64>, String> {
        match sigma_coordinate {
            Some(axis) => theta
                .get(axis)
                .copied()
                .ok_or_else(|| {
                    format!(
                        "survival marginal-slope theta has {} coordinates, missing learned log-sigma axis {axis}",
                        theta.len()
                    )
                })
                .map(|log_sigma| Some(log_sigma.exp())),
            None => Ok(initial_sigma),
        }
    };
    let family_hyper_from_theta =
        |theta: &Array1<f64>| -> Result<SurvivalMarginalSlopeFamilyHyperState, String> {
            let baseline_end = family_coordinate_start + baseline_axis_count;
            if theta.len() < baseline_end {
                return Err(format!(
                    "survival marginal-slope theta has {} coordinates, expected at least {baseline_end} to realize the baseline chart",
                    theta.len()
                ));
            }
            let baseline_geometry = match &spec.baseline_hyper {
                SurvivalMarginalSlopeBaselineHyperSpec::Linear { .. } => None,
                SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { chart } => {
                    let baseline_theta = theta
                        .slice(s![family_coordinate_start..baseline_end])
                        .to_owned();
                    Some(Arc::new(chart.evaluate(&baseline_theta)?))
                }
            };
            let learned_log_sigma = sigma_coordinate
                .map(|axis| {
                    theta.get(axis).copied().ok_or_else(|| {
                        format!(
                            "survival marginal-slope theta has {} coordinates, missing learned log-sigma axis {axis}",
                            theta.len()
                        )
                    })
                })
                .transpose()?;
            SurvivalMarginalSlopeFamilyHyperState::new(
                baseline_geometry,
                learned_log_sigma,
            )
        };
    // FlexActivation::OffForRigidPilot forces the rigid warm-start to construct
    // a family with no score_warp / link_dev runtimes and no flex blocks. That
    // is the only way to guarantee the pilot does not enter the survival flex
    // exact-Joint-Newton path. A boolean here would be too easy to flip
    // accidentally; the named enum makes the intent and audit obvious at every
    // call site.
    let make_family = |marginal_design: &TermCollectionDesign,
                       slope_design: &TermCollectionDesign,
                       theta: &Array1<f64>,
                       flex: FlexActivation|
     -> Result<SurvivalMarginalSlopeFamily, String> {
        let slope_design = per_score_slope_design.as_ref().unwrap_or(slope_design);
        let family_hyper = family_hyper_from_theta(theta)?;
        let sigma = sigma_from_theta(theta)?;
        let (family_offset_entry, family_offset_exit, family_derivative_offset_exit) =
            match family_hyper.baseline_geometry.as_ref() {
                Some(geometry) => (
                    Arc::new(geometry.offset_entry.clone()),
                    Arc::new(geometry.offset_exit.clone()),
                    Arc::new(geometry.derivative_offset_exit.clone()),
                ),
                None => (
                    Arc::clone(&offset_entry),
                    Arc::clone(&offset_exit),
                    Arc::clone(&derivative_offset_exit),
                ),
            };
        let (score_warp_active, link_dev_active) = match flex {
            FlexActivation::OffForRigidPilot => (None, None),
            FlexActivation::On => (score_warp_runtime.clone(), link_dev_runtime.clone()),
        };
        // The absorber is suppressed during the rigid-pilot pass: its pilot
        // slope β̂₀ and the residualization W metric are *derived from* that
        // pilot, so it can only enter the full (non-rigid) fit (mirror of the
        // score_warp/link_dev `FlexActivation` gating above).
        let influence_absorber_active = match flex {
            FlexActivation::OffForRigidPilot => None,
            FlexActivation::On => influence_absorber_residualized.clone(),
        };
        let (slope_design, slope_follow_up) = tensorize_slope(slope_design)?;
        let slope_layout = attach_slope_follow_up(
            match per_score_slope_offsets.as_ref() {
                Some(offsets) => slope_topology.materialize_identity_with_channel_offsets(
                    slope_design.design.clone(),
                    offsets.clone(),
                )?,
                None => slope_topology
                    .materialize_identity(slope_design.design.clone(), &common_slope_offset)?,
            },
            slope_follow_up.as_ref(),
        )?;
        slope_layout.validate_for(spec.z.ncols())?;
        let family = SurvivalMarginalSlopeFamily {
            jeffreys_armed: route_armed.get(),
            latent_law: latent_law.clone(),
            n,
            event: Arc::clone(&event),
            weights: Arc::clone(&weights),
            z: Arc::clone(&z),
            score_covariance: score_covariance.clone(),
            gaussian_frailty_sd: sigma,
            family_hyper,
            derivative_guard,
            design_entry: design_entry.clone(),
            design_exit: design_exit.clone(),
            design_derivative_exit: design_derivative_exit.clone(),
            offset_entry: family_offset_entry,
            offset_exit: family_offset_exit,
            derivative_offset_exit: family_derivative_offset_exit,
            entry_at_origin: Arc::clone(&entry_at_origin),
            marginal_design: marginal_design.design.clone(),
            slope_layout,
            score_warp: score_warp_active,
            link_dev: link_dev_active,
            influence_absorber: influence_absorber_active,
            time_linear_constraints: time_linear_constraints.clone(),
            time_wiggle_knots: spec.timewiggle_block.as_ref().map(|w| w.knots.clone()),
            time_wiggle_degree: spec.timewiggle_block.as_ref().map(|w| w.degree),
            time_wiggle_ncols: derived_time_wiggle_ncols.unwrap_or(0),
            intercept_warm_starts: Some(Arc::clone(&intercept_warm_starts)),
            flex_jet_arenas: Arc::clone(&flex_jet_arenas),
        };
        family.memoize_operator_backed_designs();
        Ok(family)
    };

    let build_blocks = |rho: &Array1<f64>,
                        marginal_design: &TermCollectionDesign,
                        slope_design: &TermCollectionDesign,
                        flex: FlexActivation|
     -> Result<Vec<ParameterBlockSpec>, String> {
        let hints = hints.borrow();
        let slope_design = per_score_slope_design.as_ref().unwrap_or(slope_design);
        let (owned_slope_design, slope_follow_up) = tensorize_slope(slope_design)?;
        let slope_design = &owned_slope_design;
        let block_slope_layout = attach_slope_follow_up(
            match per_score_slope_offsets.as_ref() {
                Some(offsets) => slope_topology.materialize_identity_with_channel_offsets(
                    slope_design.design.clone(),
                    offsets.clone(),
                )?,
                None => slope_topology
                    .materialize_identity(slope_design.design.clone(), &common_slope_offset)?,
            },
            slope_follow_up.as_ref(),
        )?;
        block_slope_layout.validate_for(spec.z.ncols())?;
        let mut cursor = 0usize;
        let rho_time = rho
            .slice(s![cursor..cursor + time_penalties_len])
            .to_owned();
        cursor += time_penalties_len;
        let rho_marginal = rho
            .slice(s![cursor..cursor + marginal_design.penalties.len()])
            .to_owned();
        cursor += marginal_design.penalties.len();
        let rho_slope = rho
            .slice(s![cursor..cursor + slope_design.penalties.len()])
            .to_owned();
        cursor += slope_design.penalties.len();
        let score_warp_active = match flex {
            FlexActivation::On => score_warp_prepared.as_ref(),
            FlexActivation::OffForRigidPilot => None,
        };
        let link_dev_active = match flex {
            FlexActivation::On => link_dev_prepared.as_ref(),
            FlexActivation::OffForRigidPilot => None,
        };
        // The absorbed influence block (#461) is suppressed during the rigid
        // pilot (its residualization derives FROM that pilot); active otherwise.
        let influence_active = match flex {
            FlexActivation::On => influence_absorber_residualized.as_ref(),
            FlexActivation::OffForRigidPilot => None,
        };
        // The warm-start hint `hints.time_beta` is seeded from the rigid
        // pilot's time block (line ~21559). After the pilot's identifiability
        // reduction the stored β can have a *lower* dimension than the raw
        // `design_exit.ncols()` used to build `time_linear_constraints` here
        // (issue #374: with `slope_formula="1"` the rigid pilot fires,
        // seeds a reduced-width `time_beta`, and feeding it straight into the
        // raw-width projection panicked on an ndarray shape mismatch). Only a
        // hint whose length matches the projection dimension is geometrically
        // meaningful; otherwise fall back to the spec's `initial_beta`, then to
        // the origin inside the projection.
        let time_dim = design_exit.ncols();
        let time_beta_seed = hints
            .time_beta
            .as_ref()
            .filter(|beta| beta.len() == time_dim)
            .or_else(|| {
                time_block_ref
                    .initial_beta
                    .as_ref()
                    .filter(|beta| beta.len() == time_dim)
            });
        let time_beta_hint = if let Some(constraints) = time_linear_constraints.as_ref() {
            Some(project_onto_linear_constraints(
                time_dim,
                constraints,
                time_beta_seed,
            )?)
        } else {
            time_beta_seed.cloned()
        };
        // Same width-guard pattern as `time_beta_seed` above: the cached
        // β-hint is meaningful only when its length matches the current
        // block design width. The hint can outlive a design rebuild (e.g.
        // pilot-time identifiability reduction vs the real fit's reduction,
        // or a κ-probe rematerializing raw-width designs into a slot whose
        // hint was captured at the compiled width); feeding a stale length
        // through to `ParameterBlockSpec` would trip the p_b validation
        // contract with a noisy mid-fit error instead of a clean fall-back
        // to the design's natural cold start.
        let marginal_beta_hint = hints
            .marginal_beta
            .as_ref()
            .filter(|beta| beta.len() == marginal_design.design.ncols())
            .cloned();
        let slope_beta_hint = hints
            .slope_beta
            .as_ref()
            .filter(|beta| beta.len() == block_slope_layout.coefficient_design().ncols())
            .cloned();
        let mut blocks = vec![
            build_time_blockspec(&time_block_ref, &design_exit, rho_time, time_beta_hint),
            build_marginal_blockspec(
                marginal_design,
                &spec.marginal_offset,
                rho_marginal,
                marginal_beta_hint,
            ),
            build_slope_blockspec(
                slope_design,
                &block_slope_layout,
                baseline_slope,
                &spec.slope_offset,
                rho_slope,
                slope_beta_hint,
                Arc::clone(&z),
                score_covariance.clone(),
            )?,
        ];
        if let Some(prepared) = score_warp_active {
            let rho_h = rho
                .slice(s![cursor..cursor + prepared.block.penalties.len()])
                .to_owned();
            cursor += prepared.block.penalties.len();
            blocks.push(build_per_z_score_warp_aux_blockspec(
                prepared,
                rho_h,
                hints.score_warp_beta.clone(),
            )?);
        }
        push_deviation_aux_blockspecs(
            &mut blocks,
            rho,
            &mut cursor,
            None,
            link_dev_active,
            None,
            hints.link_dev_beta.clone(),
        )?;
        // Absorbed Stage-1 influence block (#461): a trailing additive block whose
        // design is the residualized leakage columns `Z̃_infl` and whose single
        // identity penalty `½·λ·‖γ‖²` is REML-learned from the trailing rho slot
        // (seeded at `influence_absorber_log_lambda(n)`). Its
        // gauge priority (130) sits strictly between marginal (150) and slope
        // (120): the residualization already removes the marginal-aligned
        // component, and the 130 tier makes the canonical-gauge RRQR demote the
        // *slope* direction (not the absorber) on any shared leakage axis — the
        // discrete realization of `ψ − Π_η[ψ]`. Dropped at predict.
        if let Some(z_tilde) = influence_active {
            let p_i = z_tilde.ncols();
            // The absorber's single learned ridge is the trailing rho slot.
            // It is the last block, so `cursor` is not advanced past it (nothing
            // downstream consumes a further slice).
            let rho_i = rho.slice(s![cursor..cursor + 1]).to_owned();
            let beta_i = hints
                .influence_beta
                .clone()
                .filter(|beta| beta.len() == p_i)
                .unwrap_or_else(|| Array1::<f64>::zeros(p_i));
            blocks.push(ParameterBlockSpec {
                name: "influence_absorber".to_string(),
                design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                    z_tilde.clone(),
                )),
                offset: Array1::zeros(z_tilde.nrows()),
                penalties: vec![PenaltyMatrix::Dense(Array2::<f64>::eye(p_i))],
                nullspace_dims: vec![0],
                initial_log_lambdas: rho_i,
                initial_beta: Some(beta_i),
                gauge_priority: 130,
                jacobian_callback: None,
                stacked_design: None,
                stacked_offset: None,
            });
        }
        // When timewiggle is active, replace the rigid time and marginal
        // Jacobians with the timewiggle-aware versions.  These compute
        // the full (∂q_r/∂β_t, ∂q_r/∂β_m) chain-rule corrections from
        // the embedded designs + β, without needing a family reference.
        let p_tw = derived_time_wiggle_ncols.unwrap_or(0);
        if p_tw > 0 {
            if let Some(timewiggle) = spec.timewiggle_block.as_ref() {
                let p_m = marginal_design.design.ncols();
                // The callbacks share the designs in the storage they already
                // have and read them one row chunk at a time.
                let knots = timewiggle.knots.clone();
                let degree = timewiggle.degree;
                let marginal_offset = Arc::new(spec.marginal_offset.clone());
                blocks[0].jacobian_callback = Some(Arc::new(SmsTimewiggleTimeJacobian::new(
                    &design_entry,
                    &design_exit,
                    &design_derivative_exit,
                    &marginal_design.design,
                    Arc::clone(&offset_entry),
                    Arc::clone(&offset_exit),
                    Arc::clone(&derivative_offset_exit),
                    Arc::clone(&marginal_offset),
                    knots.clone(),
                    degree,
                    p_tw,
                    p_m,
                )));
                blocks[1].jacobian_callback = Some(Arc::new(SmsTimewiggleMarginalJacobian::new(
                    &design_entry,
                    &design_exit,
                    &design_derivative_exit,
                    &marginal_design.design,
                    Arc::clone(&offset_entry),
                    Arc::clone(&offset_exit),
                    Arc::clone(&derivative_offset_exit),
                    marginal_offset,
                    knots,
                    degree,
                    design_exit.ncols(),
                    p_tw,
                )));
            }
        }
        Ok(blocks)
    };

    // ── Pilot fit: rigid (zero-penalty) to seed coefficients ────────────
    //
    // The pilot is only a cold-start coefficient initializer. If the caller
    // supplied a warm-start cache session, the outer optimizer will consume
    // that ρ seed and the first real inner solve will immediately overwrite
    // these hints at the cached smoothing point.
    // Running the rigid pilot in that regime is pure latency at large scale
    // (the log shows ~15s for n≈196k), and worse, it seeds β at ρ=0 while the
    // cached outer seed may be far from ρ=0. Loading is read-only, so this
    // check leaves the entry for the outer optimizer's own `Session::load`.
    //
    // The check must use the same validity criterion as the outer optimizer's
    // cache loader. A poisoned all-boundary checkpoint is not a usable seed:
    // skipping the pilot for such an entry leaves the subsequent cold seed
    // validation without coefficient hints, which is exactly the failure mode
    // this pilot exists to prevent. Sample size is not a substitute for this
    // evidence: the coupled objective remains non-concave at small n, and the
    // n=800 outer-gradient audit demonstrates that its one-step operating-point
    // hint can still lie outside every startup seed's basin.
    //
    // A re-solve is not a cold start either (gam#2926). It starts from its
    // converged fit's mode, which the pilot would replace with the optimum of
    // another problem (ρ = 0, no flex blocks), at the pilot's full cost (19.6 s
    // at n = 10000). A block the re-solve drops (the slope, when the chosen arm
    // reads another axis) keeps the one-step pilot's seed above, the #808
    // device for exactly that block.
    let outer_cache_seed_available = options
        .cache_session
        .as_ref()
        .and_then(|session| session.load())
        .is_some_and(|entry| {
            gam_solve::rho_optimizer::cache_entry_would_help_outer(&entry, setup.rho_dim())
        });
    let kappa_options_ref: &SpatialLengthScaleOptimizationOptions = kappa_options;
    // gam#2994, gam#2995: one objective per model, whatever route the driver
    // takes. The route below (pilot, capability probe, outer search, final fit)
    // runs on the unarmed member first and once more on the armed member only
    // on the unarmed member's own typed evidence (#979 ruling (b)): the final
    // fit's refusal, else the outer search's last evaluation's refusal, or a
    // certified fit whose cone-truncated posterior is proved improper. On the
    // fast path the route is one inner fit and this is the lifecycle
    // `fit_custom_family_arming_on_evidence` runs; on the exact-joint route it
    // is the whole length-scale and auxiliary search.
    //
    // Coefficient hints carry across members. The armed member runs its own
    // pilot only when no converged solve of the unarmed member left hints.
    let hints_from_converged_solve = Cell::new(false);
    let outer_refusal_evidence = RefCell::new(None::<gam_problem::jeffreys_arming::JeffreysArmingEvidence>);
    let route = |armed: bool| -> Result<
        SpatialLengthScaleOptimizationResult<UnifiedFitResult>,
        FitFailure,
    > {
        route_armed.set(armed);
        outer_refusal_evidence.replace(None);
        let walk_signals = crate::exact_mode_branch::OuterWalkSignals::default();
        let exact_mode_branch = RefCell::new(
            crate::exact_mode_branch::ExactCoefficientModeBranch::new(walk_signals.clone()),
        );
        // Outer ρ-cache β-seed staging slot. The spatial-joint optimizer fires
        // `seed_inner_beta_fn` on a cache hit before any eval has run at the
        // restored ρ. Per-block widths are only known once `build_blocks(rho,…)`
        // runs, so we stash the flat β here and the eval closures promote it
        // into the deterministic coefficient-mode branch on the first invocation.
        let pending_beta_seed = RefCell::new(None::<Array1<f64>>);
        if outer_cache_seed_available {
            log::debug!(
                "[survival-marginal-slope/pilot] skip reason=outer-cache-seed-present n={} rho_dim={}",
                n,
                setup.rho_dim(),
            );
        } else if hints_from_converged_solve.get() {
            log::debug!(
                "[survival-marginal-slope/pilot] skip reason=unarmed-member-seeded n={n}: the \
                 coefficient hints hold the unarmed member's converged solve",
            );
        } else if re_solve {
            log::debug!(
                "[survival-marginal-slope/pilot] skip reason=re-solve-from-converged-fit n={n} \
                 (gam#2926)",
            );
        } else {
            let pilot_started = std::time::Instant::now();
            log::debug!(
                "[survival-marginal-slope/pilot] start n={} time_p={} marginal_p={} slope_p={}",
                n,
                design_exit.ncols(),
                marginal_design.design.ncols(),
                slope_design.design.ncols(),
            );
            // Pilot ρ has exactly the parametric block sizes — score_warp and
            // link_dev are excluded via FlexActivation::OffForRigidPilot below.
            // Sizing must match build_blocks(... OffForRigidPilot) or the cursor
            // walk inside the closure would slice past the end of the array.
            let rigid_rho = Array1::<f64>::zeros(
                time_penalties_len + marginal_design.penalties.len() + slope_design.penalties.len(),
            );
            // Blocks and families are built from the designs above (#2937).
            let rigid_blocks = build_blocks(
                &rigid_rho,
                &marginal_design,
                &slope_cov_design,
                FlexActivation::OffForRigidPilot,
            )
            .map_err(FitFailure::invariant)?;
            let rigid_family = make_family(
                &marginal_design,
                &slope_cov_design,
                &initial_hyper_theta,
                FlexActivation::OffForRigidPilot,
            )
            .map_err(FitFailure::invariant)?;
            let mut pilot_options = options.clone();
            // The pilot is only a warm start, so it skips production covariance
            // assembly. Its inner solve runs at the family's cycle budget and stops on
            // its own KKT certificate or the joint-Newton loop's typed stall exits,
            // the rule every custom-family trial follows since 67fb2fd4c. A picked
            // cycle cap is a wall-clock budget under another name.
            pilot_options.compute_covariance = false;
            match fit_custom_family_fixed_log_lambda_warm_start(
                &rigid_family,
                &rigid_blocks,
                &pilot_options,
            ) {
                Ok((block_beta, converged, cycles)) => {
                    // Only install the pilot's β as warm-start hints if the pilot
                    // actually reached a KKT certificate. The blockwise inner
                    // logger at custom_family.rs:12136 emits the warning
                    //   "returning non-converged warm-start iterate and rejecting
                    //    this outer REML/LAML evaluation"
                    // when its cycle budget is exhausted without convergence; the
                    // matching outer-side contract is `nonconverged_outer_eval_result`
                    // (custom_family.rs:5993), which surfaces zero gradient and
                    // HessianValue::Unavailable so the optimizer backs off. A
                    // partial pilot β can still be far from the cold-start optimum
                    // (the warning literally exists to signal that), so seeding
                    // the real outer optimizer with it can drag the first true
                    // inner solve to a degenerate region of (ρ, β)-space from
                    // which the analytic envelope gradient is no longer reliable.
                    // Discarding the partial β reverts the first real inner solve
                    // to a clean cold start at whatever ρ the outer optimizer
                    // picks (cached seed or initial_theta), which is the
                    // behaviour the warning text already promises.
                    if converged {
                        hints_from_converged_solve.set(true);
                        // Pilot only seeds the three parametric blocks. Flex
                        // (score_warp / link_dev) blocks are intentionally absent
                        // under FlexActivation::OffForRigidPilot — there is no
                        // pilot β for them to seed.
                        let mut hints_mut = hints.borrow_mut();
                        if let Some(beta) = block_beta.first() {
                            hints_mut.time_beta = Some(beta.clone());
                        }
                        if let Some(beta) = block_beta.get(1) {
                            hints_mut.marginal_beta = Some(beta.clone());
                        }
                        if let Some(beta) = block_beta.get(2) {
                            hints_mut.slope_beta = Some(beta.clone());
                        }
                    }
                    log::debug!(
                        "[survival-marginal-slope/pilot] end status={} cycles={} elapsed={:.3}s hints_installed={}",
                        if converged { "converged" } else { "partial" },
                        cycles,
                        pilot_started.elapsed().as_secs_f64(),
                        converged,
                    );
                }
                Err(err) => {
                    // Pilot audit policy: warn-and-proceed (exploratory).
                    //
                    // The pilot is a pure warm-start coefficient initialiser — it
                    // runs at ρ=0 (no smoothing penalty) with a capped inner-cycle
                    // budget solely to seed β hints for the first real inner solve.
                    // Rank-deficiency at the pilot stage is a known hazard: the
                    // zero-penalty rigid design can expose directions that become
                    // identifiable once the outer optimizer selects a non-zero ρ.
                    // Raising here would abort the entire fit for a transient
                    // structural artifact of the exploration point, not a property
                    // of the actual penalised model.
                    //
                    // Contrast with the outer-inner-fit audit policy (fail-fatal):
                    // `fit_custom_family` routes through
                    // `canonicalize_for_identifiability_with_operating_scalars`, which returns
                    // `CustomFamilyError::IdentifiabilityFailure` on a fatal audit.
                    // At the outer fit the full penalty is in play; rank-deficiency
                    // there is a genuine model-specification problem that must be
                    // surfaced to the caller rather than silently absorbed.
                    //
                    // In short: pilot tolerates rank-deficiency because it is
                    // exploring ρ=0 (a singularity the outer optimizer will never
                    // actually accept); outer-inner-fit does not because it operates
                    // at the penalised optimum where identifiability is a hard
                    // contract.
                    log::debug!(
                        "[survival-marginal-slope/pilot] end status=ignored-error elapsed={:.3}s error={}",
                        pilot_started.elapsed().as_secs_f64(),
                        err,
                    );
                }
            }
        }

        let marginal_terms = spatial_length_scale_term_indices(&marginalspec_boot);
        let slope_terms = spatial_length_scale_term_indices(&slopespec_boot);
        let marginal_has_spatial = !marginal_terms.is_empty();
        let slope_has_spatial = !slope_terms.is_empty();
        if slope_has_spatial && per_score_slope_design.is_some() {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: "a spatial length-scale term on a per-score slope surface is refused: the \
                         length-scale search rebuilds the slope block from one concatenated spec, \
                         which cannot rebuild one surface per score"
                    .to_string(),
            }
            .into());
        }
        let analytic_joint_derivatives_available =
            marginal_has_spatial || slope_has_spatial || setup.log_kappa_dim() == 0;

        if setup.log_kappa_dim() > 0 && !analytic_joint_derivatives_available {
            return Err(FitFailure::invariant(
                "exact survival marginal-slope spatial optimization requires analytic joint psi derivatives",
            ));
        }

        let derivative_probe_started = std::time::Instant::now();
        log::debug!(
            "[survival-marginal-slope] initial derivative probe start rho_dim={} log_kappa_dim={}",
            setup.rho_dim(),
            setup.log_kappa_dim(),
        );
        let initial_rho = setup.theta0().slice(s![..setup.rho_dim()]).to_owned();
        let initial_blocks = build_blocks(
            &initial_rho,
            &marginal_design,
            &slope_cov_design,
            FlexActivation::On,
        )
        .map_err(FitFailure::invariant)?;
        // Validate the assembled block specs at the construction boundary so any
        // design/penalty width inconsistency surfaces here as a clean typed error
        // string. Without this, the inconsistency would only be
        // caught by the internal `assert_valid_blockspecs` invariant guards inside
        // the capability-query hooks (`outer_hyper_hessian_dense_available`, …)
        // reached from `custom_family_outer_derivatives` below, firing a bare
        // `assert!` panic that PyO3 re-raises as an opaque "panicked inside Rust
        // boundary" GamfitError instead of an actionable message.
        crate::custom_family::validate_blockspecs(&initial_blocks).map_err(|reason| {
            FitFailure::invariant(format!(
                "[survival-marginal-slope] assembled block specs invalid: {reason}"
            ))
        })?;
        let initial_family = make_family(
            &marginal_design,
            &slope_cov_design,
            &initial_hyper_theta,
            FlexActivation::On,
        )
        .map_err(FitFailure::invariant)?;
        // The row-jet decision every rigid cache build reads, made once before
        // the search: `gpu=required` for a frame the device row jet does not
        // compute is refused here, naming the missing capability, instead of at
        // every trial point (gam#3000). Flexible, time-wiggle and per-score fits
        // never build a rigid row-kernel cache.
        if !(initial_family.flex_active()
            || initial_family.flex_timewiggle_active()
            || initial_family.per_z_slope_active())
        {
            in_slope_frame!(initial_family, P, Frame, {
                rigid_row_jet_decision::<P, Frame>(initial_family.n).map_err(FitFailure::input)?;
            });
        }
        let (joint_gradient, joint_hessian) =
            custom_family_outer_derivatives(&initial_family, &initial_blocks, options);
        let analytic_joint_gradient_available = analytic_joint_derivatives_available
            && matches!(joint_gradient, gam_problem::Derivative::Analytic);
        // Survival marginal-slope now exposes exact coefficient-space and ψ-space
        // Hessian directional derivatives as HyperOperators (see the workspace
        // overrides below). Keep analytic curvature advertised at large scale;
        // the unified REML/LAML planner chooses the matrix-free outer-HVP route for
        // large `(n, p, K)` shapes instead of falling back to first-order BFGS.
        //
        // An exact outer Hessian over ψ reads `second_order_terms` for every ψ pair and, while the
        // Jeffreys objective is armed, the ψ-mixed third information derivatives
        // (`prepare_explicit_jeffreys_curvature_drifts`). The pairs are installed among design,
        // baseline-chart and learned log-σ axes, and between a chart and a design axis only through
        // the FLEX family program. The third derivatives have closed forms on the rigid frame for
        // design and chart axes but not for a learned log σ (gam#2765), and through the ζ
        // composition of `timewiggle_third` for every time-wiggle frame it serves, on design axes
        // (gam#2893) and baseline-chart axes (gam#3061). Any other θ keeps the analytic
        // gradient without declared curvature: declaring it would refuse every trial point that
        // asks for curvature.
        //
        // gam#2930: an armed Jeffreys objective prices its second-order completion wherever the
        // family serves the completion's outer derivatives, and a ψ coordinate that reshapes the
        // Jeffreys information moves that completion. The completion's explicit ψ derivative joins
        // the gradient everywhere. Its ψψ and ρψ curvature is served where the rigid frame contracts
        // every ψ-moved trace Hessian in one pass, which covers baseline-chart and design axes on a
        // time-constant slope; any other such θ declares no curvature.
        let completion_moves_with_psi = initial_family.jeffreys_completion_outer_derivatives().is_some()
            && initial_family.joint_jeffreys_information_depends_on_psi();
        let psi_moves_priced_completion =
            initial_family.joint_jeffreys_term_required() && completion_moves_with_psi;
        // gam#2945: a learned log σ moves the priced completion too, and the completion's explicit σ
        // derivative `∂C/∂σ|_β` needs the σ-mixed third information derivative, which has no closed
        // form here. An armed member with such a θ has neither an exact outer gradient nor a
        // curvature certificate. Either member refuses it, by name, before its smoothing search: the
        // unarmed member refits armed on typed evidence (#979), which is known only after the unarmed
        // search, so refusing on the armed member alone would make the same configuration fit or
        // refuse depending on the data, after a full unarmed search. Without this rule every armed value+gradient evaluation refuses at
        // the completion's σ column action; before the completion was priced in every eval mode, the
        // search ran and the curvature guard refused its point as unevaluated (219 s on the #2930
        // minimal fixture with a learned σ). Where the likelihood does not identify σ at all
        // (gam#2938) that refusal comes first.
        if completion_moves_with_psi && learned_sigma_initial.is_some() {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: "a learned Gaussian frailty σ with the armed Jeffreys completion is refused: the \
                         fit refits armed on typed evidence (#979), and the armed completion's explicit \
                         σ derivative needs the σ-mixed third information derivative, which is not \
                         derived, so the armed fit would have neither an exact outer gradient nor a \
                         curvature certificate; it is refused before the unarmed fit as well (gam#2945)"
                    .to_string(),
            }
            .into());
        }
        let completion_psi_curvature_served = initial_family.rigid_psi_jeffreys_third_served()
            && !initial_family.slope_is_follow_up_varying();
        let psi_curvature_exact = setup.theta0().len() == setup.rho_dim()
            || ((!psi_moves_priced_completion || completion_psi_curvature_served)
                && initial_family.psi_second_order_pairs_served(setup.log_kappa_dim())
                && (!initial_family.joint_jeffreys_term_required()
                    || initial_family.rigid_psi_jeffreys_third_served()
                    || initial_family.timewiggle_psi_jeffreys_third_served()));
        let analytic_joint_hessian_available = analytic_joint_derivatives_available
            && joint_hessian.is_analytic()
            && psi_curvature_exact;
        log::debug!(
            "[survival-marginal-slope] initial derivative probe end gradient_analytic={} hessian_analytic={} elapsed={:.3}s",
            analytic_joint_gradient_available,
            analytic_joint_hessian_available,
            derivative_probe_started.elapsed().as_secs_f64(),
        );
        let hyper_layout_cache = RefCell::new(
            None::<(
                Array1<f64>,
                crate::custom_family::SharedCustomFamilyHyperLayout,
            )>,
        );
        let theta_matches = |left: &Array1<f64>, right: &Array1<f64>| -> bool {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right.iter())
                    .all(|(lhs, rhs)| lhs.to_bits() == rhs.to_bits())
        };
        let get_hyper_layout = |theta: &Array1<f64>,
                                specs: &[TermCollectionSpec],
                                designs: &[TermCollectionDesign]|
         -> Result<
            crate::custom_family::SharedCustomFamilyHyperLayout,
            String,
        > {
            if let Some((cached_theta, cached_layout)) = hyper_layout_cache.borrow().as_ref()
                && theta_matches(cached_theta, theta)
            {
                return Ok(Arc::clone(cached_layout));
            }

            let mut derivative_blocks = vec![
                Vec::new(),
                if marginal_has_spatial {
                    build_block_spatial_psi_derivatives(data, &specs[0], &designs[0])?.ok_or_else(
                        || {
                            "survival marginal-slope: marginal block has spatial terms but spatial psi derivatives are unavailable"
                                .to_string()
                        },
                    )?
                } else {
                    Vec::new()
                },
                if slope_has_spatial {
                    match crate::survival::time_margin_metric::TimeMarginPenaltyMetric::from_template(
                        &slope_psi_template,
                        &designs[1].design,
                        designs[1].penalties.len(),
                        "slope",
                    )? {
                        Some(metric) => {
                            crate::spatial_psi_bridge::build_block_spatial_psi_derivatives_with_transform(
                                data,
                                &specs[1],
                                &designs[1],
                                &metric,
                            )?
                        }
                        None => build_block_spatial_psi_derivatives(data, &specs[1], &designs[1])?,
                    }
                    .ok_or_else(|| {
                        "survival marginal-slope: slope block has spatial terms but spatial psi derivatives are unavailable"
                            .to_string()
                    })?
                } else {
                    Vec::new()
                },
            ];
            if score_warp_runtime.is_some() {
                derivative_blocks.push(Vec::new());
            }
            if link_dev_runtime.is_some() {
                derivative_blocks.push(Vec::new());
            }
            let family_axis_count =
                baseline_axis_count + usize::from(learned_sigma_initial.is_some());
            let family_axes = (0..family_axis_count).collect();
            let hyper_values = theta.slice(s![setup.rho_dim()..]).to_owned();
            let layout = Arc::new(crate::custom_family::CustomFamilyHyperLayout::new(
                derivative_blocks,
                family_axes,
                hyper_values,
            )?);
            hyper_layout_cache.replace(Some((theta.clone(), Arc::clone(&layout))));
            Ok(layout)
        };

        log::debug!(
            "[survival-marginal-slope/outer] solve start rho_dim={} log_kappa_dim={} aux_dim={}",
            setup.rho_dim(),
            setup.log_kappa_dim(),
            setup.auxiliary_dim(),
        );

        // Survival marginal-slope is a multi-block family with β-dependent
        // joint Hessian (hazard multipliers depend on current β); the
        // Wood-Fasiolo PSD invariant that justifies EFS fails here, so
        // disable fixed-point at plan time.
        let outer_policy = initial_family.outer_derivative_policy(&initial_blocks, options);
        let exact_spatial_outer_tol = kappa_options_ref.rel_tol;
        // `warm_start_from` resumes the outer search that `fit_custom_family` owns on
        // the driver's fast path. A fit that also searches length-scale or auxiliary
        // coordinates runs the driver's own search, which a saved model's certified
        // point does not describe, so it is refused before any fitting.
        if options.warm_start.is_some()
            && !(setup.auxiliary_dim() == 0
                && (!kappa_options_ref.enabled || setup.log_kappa_dim() == 0))
        {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "warm_start_from resumes a fit whose only outer coordinates are smoothing \
                     parameters; this fit also searches {} length-scale and {} auxiliary coordinates",
                    setup.log_kappa_dim(),
                    setup.auxiliary_dim(),
                ),
            }
            .into());
        }
        // The final fit's error reaches the caller typed (#2937): blocks and the
        // family are built from the designs above, and the solver's
        // `CustomFamilyError` is carried whole.
        optimize_spatial_length_scale_exact_joint_typed(
            data,
            &[marginalspec_boot.clone(), slopespec_boot.clone()],
            &[marginal_terms.clone(), slope_terms.clone()],
            kappa_options_ref,
            &setup,
            analytic_joint_gradient_available,
            analytic_joint_hessian_available,
            true,
            Some(walk_signals.clone()),
            outer_policy,
            |theta, specs: &[TermCollectionSpec], designs: &[TermCollectionDesign], provenance| {
                assert_eq!(
                    specs.len(),
                    designs.len(),
                    "survival-marginal-slope outer-inner-fit: specs/designs length mismatch",
                );
                let eval_started = std::time::Instant::now();
                log::debug!(
                    "[survival-marginal-slope/outer-inner-fit] start theta_dim={}",
                    theta.len(),
                );
                let rho = theta.slice(s![..setup.rho_dim()]).to_owned();
                let mut blocks = build_blocks(
                    &rho,
                    &designs[0],
                    &designs[1],
                    FlexActivation::On,
                )
                .map_err(FitFailure::invariant)?;
                let family = make_family(
                    &designs[0],
                    &designs[1],
                    theta,
                    FlexActivation::On,
                )
                .map_err(FitFailure::invariant)?;
                // A warm start carried across an outer step can sit outside the
                // follow-up-varying likelihood domain at the NEW baseline chart
                // (gam#2765). Restore it here, the same way the time block's seed is
                // projected onto its own guard inside `build_blocks`; no-op on the
                // time-constant frame and no-op when the seed is already interior.
                family
                    .retreat_seed_into_follow_up_domain(&mut blocks)
                    .map_err(FitFailure::numerical)?;
                let blocks = blocks;
                let fit = match provenance {
                    SpatialFitProvenance::NoOuterOptimization => inner_fit(&family, &blocks, options)?,
                    SpatialFitProvenance::Certified { outer, mode } => {
                        inner_fit_from_certified_outer(&family, &blocks, options, mode, theta, outer)?
                    }
                };
                hints_from_converged_solve.set(true);
                let mut hints_mut = hints.borrow_mut();
                if let Some(block) = fit.block_states.first() {
                    hints_mut.time_beta = Some(block.beta.clone());
                }
                if let Some(block) = fit.block_states.get(1) {
                    hints_mut.marginal_beta = Some(block.beta.clone());
                }
                if let Some(block) = fit.block_states.get(2) {
                    hints_mut.slope_beta = Some(block.beta.clone());
                }
                let (score_warp_beta, link_dev_beta) = flex_block_hints(
                    &fit.block_states,
                    score_warp_prepared.is_some(),
                    link_dev_prepared.is_some(),
                );
                if score_warp_beta.is_some() {
                    hints_mut.score_warp_beta = score_warp_beta;
                }
                if link_dev_beta.is_some() {
                    hints_mut.link_dev_beta = link_dev_beta;
                }
                log::debug!(
                    "[survival-marginal-slope/outer-inner-fit] end elapsed={:.3}s inner_cycles={} pirls_status={:?}",
                    eval_started.elapsed().as_secs_f64(),
                    fit.inner_cycles,
                    fit.convergence_evidence().inner_status(),
                );
                Ok(fit)
            },
            |theta,
             specs: &[TermCollectionSpec],
             designs: &[TermCollectionDesign],
             eval_mode,
             owned_value_mode| {
                use gam_problem::EvalMode;
                let eval_started = std::time::Instant::now();
                log::debug!(
                    "[survival-marginal-slope/outer-eval] start mode={:?} theta_dim={} rows={}",
                    eval_mode,
                    theta.len(),
                    n,
                );
                let rho = theta.slice(s![..setup.rho_dim()]).to_owned();
                let mut blocks = build_blocks(
                    &rho,
                    &designs[0],
                    &designs[1],
                    FlexActivation::On,
                )?;
                if let Some(beta_seed) = pending_beta_seed.borrow_mut().take() {
                    let widths: Vec<usize> = blocks.iter().map(|b| b.design.ncols()).collect();
                    match CustomFamilyWarmStart::from_cached_beta(&widths, &beta_seed) {
                        Ok(ws) => {
                            if !exact_mode_branch.borrow_mut().install_seed(ws) {
                                log::trace!(
                                    "[SMS] ignored a late outer-cache coefficient seed: an accepted outer iterate already owns the coefficient-mode anchor"
                                );
                            }
                        }
                        Err(e) => {
                            log::debug!(
                                "[SMS] outer ρ-cache β-warm-start rejected: {e}; falling back to cold β"
                            );
                        }
                    }
                }
                // Preserve ValueOnly probes and request the Hessian exactly when
                // this realized family advertised analytic joint second-order
                // support.
                let effective_mode = match eval_mode {
                    EvalMode::ValueGradientHessian if !analytic_joint_hessian_available => {
                        EvalMode::ValueAndGradient
                    }
                    other => other,
                };
                let family = make_family(
                    &designs[0],
                    &designs[1],
                    theta,
                    FlexActivation::On,
                )?;
                // Same contract as the inner-fit closure: an outer trial point must
                // be graded from a coefficient the model admits, and restoring that
                // is this evaluation's job. Without it the criterion refuses instead
                // of returning a value, and a refusal carries no descent
                // information for the outer line search (gam#2765).
                family.retreat_seed_into_follow_up_domain(&mut blocks)?;
                let blocks = blocks;
                let hyper_layout = get_hyper_layout(theta, specs, designs)?;
                let tolerance_options =
                    joint_hyper_options_for_outer_tolerance(options, exact_spatial_outer_tol);
                let outer_options = crate::outer_subsample::exact_outer_options(&tolerance_options);
                // The solver's refusal travels typed: its certificate (a ray a
                // block's penalty closes, #2695) is what the outer startup
                // restores the seed from, and what the arming lifecycle reads
                // (#979). A message would carry neither (#3467).
                let refuse = |error: gam_problem::CustomFamilyError| {
                    log::debug!(
                        "[survival-marginal-slope/outer-eval] refused at inner cycle budget {}: {error}",
                        outer_options.inner_max_cycles,
                    );
                    outer_refusal_evidence.replace(error.jeffreys_arming_evidence());
                    ExactJointRefusal::from(error)
                };
                let selection = if let Some(value_selection) = owned_value_mode {
                    log::debug!(
                        "[SMS] upgrading the exact owned ValueOnly coefficient mode at identical theta; skipping coefficient re-solve"
                    );
                    upgrade_custom_family_joint_hyper_mode_shared(
                        &family,
                        &blocks,
                        &outer_options,
                        &rho,
                        hyper_layout,
                        value_selection,
                        effective_mode,
                    )
                    .map_err(refuse)?
                } else {
                    let (first_iterate, candidates) = exact_mode_branch
                        .borrow_mut()
                        .candidates(effective_mode, theta, &rho);
                    if first_iterate {
                        log::debug!(
                            "[SMS] first derivative-bearing outer evaluation: its certified mode becomes the coefficient-mode anchor every later probe starts from"
                        );
                    }
                    evaluate_custom_family_joint_hyper_best_mode_shared(
                        &family,
                        &blocks,
                        &outer_options,
                        &rho,
                        hyper_layout,
                        &candidates,
                        effective_mode,
                    )
                    .map_err(refuse)?
                };
                outer_refusal_evidence.replace(None);
                exact_mode_branch.borrow_mut().record_value(
                    eval_mode,
                    theta,
                    selection.result.warm_start.clone(),
                    selection.result.inner_converged,
                );
                if !selection.result.inner_converged {
                    return Err(
                        "exact survival marginal-slope inner solve did not converge"
                            .to_string()
                            .into(),
                    );
                }
                log::debug!(
                    "[survival-marginal-slope/outer-eval] end objective={:.6e} mode={:?} elapsed={:.3}s",
                    selection.result.objective,
                    eval_mode,
                    eval_started.elapsed().as_secs_f64(),
                );
                if matches!(eval_mode, EvalMode::ValueGradientHessian)
                    && analytic_joint_hessian_available
                    && !selection.result.outer_hessian.is_analytic()
                {
                    // The outer objective was requested WITH its Hessian on the STRICT
                    // analytic route (no finite-difference fallback permitted), and the
                    // family can supply one at a well-conditioned mode — but at THIS
                    // ρ/κ it could not (gam#979). The load-bearing reason is a
                    // genuinely-indefinite constrained inner mode: it is not a Laplace
                    // mode, so no SPD outer-Hessian curvature exists there. That is a
                    // property of the surface, NOT an implementation fault, so it must
                    // not abort the whole fit (the former fatal "did not return an
                    // outer Hessian" stranded the whole fit the first time an ARC
                    // re-seed probe landed on a saddle ρ — the measured survival-
                    // marginal-slope n=2500 centers=12 failure, AFTER ARC had already
                    // descended 1086.6 → 1081.5). An indefinite mode is infeasible for
                    // the Laplace approximation, so report the profiled objective as
                    // +∞: the outer optimizer's infeasible-on-non-finite-cost guard
                    // then REJECTS this ρ and steps back toward the feasible region it
                    // was descending, keeping its best-so-far incumbent — instead of
                    // aborting, and without violating the analytic-route contract
                    // (an infeasible eval owes no Hessian). A genuinely feasible mode
                    // (analytic Hessian present) is byte-identical.
                    log::debug!(
                        "[survival-marginal-slope/outer-eval] no analytic outer Hessian at this ρ \
                         (pseudo-objective={:.6e}, mode={:?}) — the constrained inner mode is \
                         indefinite (not a Laplace mode); reporting the profiled objective as +∞ so \
                         the outer solver rejects this infeasible ρ and steps back toward the feasible \
                         region rather than aborting.",
                        selection.result.objective,
                        eval_mode,
                    );
                    return Ok(ExactJointEvaluation {
                        objective: f64::INFINITY,
                        gradient: selection.result.gradient.clone(),
                        hessian: selection.result.outer_hessian.clone(),
                        mode: selection,
                    });
                }
                Ok(ExactJointEvaluation {
                    objective: selection.result.objective,
                    gradient: selection.result.gradient.clone(),
                    hessian: selection.result.outer_hessian.clone(),
                    mode: selection,
                })
            },
            |_, _, _| {
                Err::<ExactJointEfsEvaluation<CustomFamilyJointHyperModeSelection>, _>(
                    ExactJointRefusal::Reason(
                        "survival marginal-slope EFS callback invoked even though fixed-point optimization is disabled for beta-dependent exact curvature".to_string(),
                    ),
                )
            },
            crate::marginal_slope_shared::make_beta_seed_validator(&pending_beta_seed),
        )
    };
    let solved = crate::custom_family::arm_on_evidence(
        route(false),
        |solved| &mut solved.fit,
        |refusal| {
            refusal
                .jeffreys_arming_evidence()
                .or_else(|| outer_refusal_evidence.take())
        },
        |_, _| route(true),
    );
    // The post-fit families (final, certificates, correction) are the solved
    // member's.
    route_armed.set(
        solved
            .as_ref()
            .is_ok_and(|solved| solved.fit.artifacts.jeffreys_arming_evidence.is_some()),
    );
    // Log the outer-solve outcome on BOTH paths: the inner-solve non-convergence
    // abort (#979/#1040) returns Err before the success log below, so without
    // this the failure stage would be invisible to a `log` backend.
    let solved = match solved {
        Ok(s) => s,
        Err(e) => {
            log::debug!(
                "[survival-marginal-slope/outer] solve FAILED n={n} elapsed={:.3}s reason={e}",
                fit_started.elapsed().as_secs_f64(),
            );
            return Err(e);
        }
    };
    log::debug!(
        "[survival-marginal-slope/outer] solve end n={n} elapsed={:.3}s outer_iters={} inner_cycles={} certified",
        fit_started.elapsed().as_secs_f64(),
        solved.fit.outer_iterations,
        solved.fit.inner_cycles,
    );
    let certified_theta = terminal_survival_hyper_theta(
        &setup,
        kappa_options_ref.enabled,
        &solved.fit.log_lambdas,
        solved.certified_outer.as_ref(),
    )
    .map_err(FitFailure::invariant)?;
    // Everything below re-reads the converged fit the driver certified: failing
    // to rebuild its family or re-evaluate its rows is an engine defect.
    let final_sigma = sigma_from_theta(&certified_theta).map_err(FitFailure::invariant)?;
    let mut compression_outcome = None;
    let (baseline_offset_residuals, baseline_offset_curvatures, final_baseline_config, fitted_exit_index) = {
        let final_family = make_family(
            &solved.designs[0],
            &solved.designs[1],
            &certified_theta,
            FlexActivation::On,
        )
        .map_err(FitFailure::invariant)?;
        let selected_baseline = match (
            &spec.baseline_hyper,
            final_family.family_hyper.baseline_geometry.as_ref(),
        ) {
            (SurvivalMarginalSlopeBaselineHyperSpec::Linear { config }, None) => config.clone(),
            (
                SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { .. },
                Some(geometry),
            ) => geometry.baseline_config.clone(),
            (SurvivalMarginalSlopeBaselineHyperSpec::Linear { .. }, Some(_)) => {
                return Err(FitFailure::invariant(
                    "fixed linear survival marginal-slope baseline unexpectedly realized family coordinates",
                ));
            }
            (SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { .. }, None) => {
                return Err(FitFailure::invariant(
                    "learned nonlinear survival marginal-slope baseline lost its certified geometry",
                ));
            }
        };
        let (residuals, curvatures) = final_family
            .offset_channel_geometry(&solved.fit.block_states)
            .map_err(FitFailure::invariant)?;
        // The fitted marginal survival index at every training row's exit time
        // (gam#2923): the quantity the anchoring identity makes the marginal
        // survival index, read exactly as the row program reads it.
        let fitted_exit_index = (0..n)
            .map(|row| {
                final_family
                    .row_dynamic_q_values(row, &solved.fit.block_states)
                    .map(|values| values.q1)
            })
            .collect::<Result<Vec<f64>, String>>()
            .map_err(FitFailure::invariant)?;
        // gam#2928: certify every anchor the converged fit solves on a
        // compressed declared law against the declared atoms — each row's entry
        // and exit anchor at its converged `(q, b)`. The anchored frame's slope
        // is time-constant, so both anchors read the exit slope channel.
        if let Some(compressed) = declared_law_compression.as_ref() {
            let probit_scale = final_family.probit_frailty_scale();
            let mut anchors = Vec::with_capacity(2 * n);
            for row in 0..n {
                let q = final_family
                    .row_dynamic_q_values(row, &solved.fit.block_states)
                    .map_err(FitFailure::invariant)?;
                let slope = final_family
                    .row_slope_channels(row, &solved.fit.block_states)
                    .map_err(FitFailure::invariant)?;
                // The declared atoms are on the score as given, where the fit's
                // slope on its standard-units score `(z − m)/s` is `1/s` times it.
                let observed_slope = probit_scale * slope.exit / fit_units[0].1;
                anchors.push((q.q0, observed_slope));
                anchors.push((q.q1, observed_slope));
            }
            anchors.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            anchors.dedup();
            // Certifying solves each anchor's root on both laws.
            let (record, missed) =
                compressed.certify_anchors(&anchors).map_err(FitFailure::numerical)?;
            log::debug!(
                "[survival-marginal-slope latent-z] declared law compression ledger: {} atoms, {} \
                 bins, {} nodes; {} of {} converged anchors certified within 10⁻³ of their \
                 sampling standard error; largest certified error {:e} ({:e} standard errors); \
                 certified error / target min {:e} median {:e} max {:e}; measured / certified \
                 on {} audited anchors min {:e} median {:e} max {:e} (gam#2928)",
                record.atoms,
                record.bins,
                record.nodes,
                record.anchors_meeting_target,
                record.anchors_checked,
                record.max_delta,
                record.max_delta_over_standard_error,
                record.bound_over_target[0],
                record.bound_over_target[1],
                record.bound_over_target[2],
                record.anchors_audited,
                record.measured_over_bound[0],
                record.measured_over_bound[1],
                record.measured_over_bound[2],
            );
            compression_outcome = Some((record, missed));
        }
        (
            residuals,
            curvatures,
            selected_baseline,
            Array1::from_vec(fitted_exit_index),
        )
    };

    // gam#2926: certify a closed form the adequacy screen chose, by the error it
    // controls: at every training row's exit, and at its entry where the entry
    // survival probability is below one, the anchoring residual under the
    // estimated law at the closed-form anchor of the converged fit, and its
    // sampling error. When their excess-KL estimate prefers that law, the fit is
    // re-solved on it from these coefficients.
    //
    // With several scores the law is their joint law, transported to each row's
    // context by the covariance field the closed form lowered on (gam#2929), and
    // the residual is the closed form's under it.
    //
    // A declared Gaussian law whose score failed the screen is measured the same
    // way: refused when its excess anchoring loss is beyond that measurement's
    // sampling noise at its least-favourable null law (gam#2968), and kept
    // otherwise.
    let mut latent_law_consumed = latent_calibration.consumed.clone();
    let certificate_pending = matches!(
        &latent_law_consumed,
        crate::bms::LatentLawConsumed::EstimatedGaussianAdequate { residual: None, .. }
            | crate::bms::LatentLawConsumed::DeclaredGaussian {
                adequacy: Some(_),
                residual: None,
                ..
            }
    );
    if certificate_pending {
        let laws = latent_calibration
            .certificate_laws
            .iter()
            .cloned()
            .collect::<Option<Vec<_>>>();
        let frame_unavailable = anchored_kernel_unavailable_reason(&spec);
        let certificate_family = make_family(
            &solved.designs[0],
            &solved.designs[1],
            &certified_theta,
            FlexActivation::On,
        )
        .map_err(FitFailure::invariant)?;
        let block_states = &solved.fit.block_states;
        // The estimated law was compressed from these weighted scores, so its
        // sampling error scales with their Kish effective size.
        let weight_sum = spec.weights.iter().sum::<f64>();
        let weight_sq_sum = spec.weights.iter().map(|w| w * w).sum::<f64>();
        let sqrt_effective_n = weight_sum / weight_sq_sum.sqrt();
        let row_weights = spec.weights.as_slice().ok_or_else(|| {
            FitFailure::invariant("survival marginal-slope: the row weights are not contiguous")
        })?;
        let effective_n = sqrt_effective_n * sqrt_effective_n;
        let (rows, noise, nodes) = if spec.z.ncols() == 1 {
            let law = laws
                .as_ref()
                .and_then(|laws| laws.first())
                .ok_or_else(|| {
                    FitFailure::invariant(
                        "survival marginal-slope: a provisional closed form carried no \
                         estimated law to certify it against",
                    )
                })?;
            let (rows, noise) = crate::bms::closed_form_certificate_pass(
                n,
                row_weights,
                &law.weights,
                effective_n,
                || Ok(()),
                |_, row| certificate_family.closed_form_certificate_anchors(row, block_states, law),
            )
            .map_err(FitFailure::numerical)?;
            (rows, noise, law.nodes.len())
        } else {
            let (_, joint_law) = build_joint_latent_law(
                spec.z.view(),
                spec.weights.view(),
                &score_covariance,
                latent_calibration
                    .conditioning
                    .as_ref()
                    .map(|design| design.view()),
                &score_maps,
                &latent_calibration.per_score,
                DEFAULT_JOINT_LATENT_NODES,
            )
            .map_err(FitFailure::unclassified)?;
            let (rows, noise) = crate::bms::closed_form_certificate_pass(
                n,
                row_weights,
                joint_law.weights(),
                effective_n,
                || {
                    super::calibration::JointCertificateWorkspace::new(
                        &certificate_family,
                        &joint_law,
                    )
                },
                |workspace, row| {
                    certificate_family.closed_form_joint_certificate_anchors(
                        row,
                        block_states,
                        &joint_law,
                        workspace,
                    )
                },
            )
            .map_err(FitFailure::numerical)?;
            (rows, noise, joint_law.node_count())
        };
        let certificate = crate::bms::ClosedFormAnchorResidual::from_rows(
            &rows,
            &noise,
            nodes,
            effective_n,
        )
        .map_err(FitFailure::numerical)?;
        let mut uncertified = None;
        if let crate::bms::LatentLawConsumed::DeclaredGaussian {
            adequacy: Some(adequacy),
            residual,
            ..
        } = &mut latent_law_consumed
        {
            let test = noise
                .declared_gaussian_loss_test(certificate.residual_energy)
                .map_err(FitFailure::numerical)?;
            if test.refused {
                return Err(FitFailure::input(
                    crate::bms::LatentLawRefusal::DeclaredGaussianAnchoringLoss {
                        context: "survival marginal-slope".to_string(),
                        certificate,
                        test,
                        adequacy: adequacy.ledger(),
                    }
                    .to_string(),
                ));
            }
            log::debug!(
                "[survival-marginal-slope latent-z] the declared Gaussian law is fitted although \
                 the score fails the standard-normal adequacy screen (adequacy ledger, x = \
                 statistic / bound, x<=1 passed: {}); the declaration's estimated excess \
                 anchoring loss at the converged fit: {}; {} (gam#2926, gam#2968)",
                adequacy.ledger(),
                certificate.summary(),
                test.summary()
            );
            *residual = Some(certificate);
        } else if let crate::bms::LatentLawConsumed::EstimatedGaussianAdequate {
            evidence,
            adequacy,
            residual,
        } = &mut latent_law_consumed
        {
            if certificate.closed_form_chosen {
                log::debug!(
                    "[survival-marginal-slope latent-z] the closed form is certified at the \
                     converged fit: {} (gam#2926)",
                    certificate.summary()
                );
                *residual = Some(certificate);
            } else if let Some(reason) = frame_unavailable {
                // The fit the closed form converged to is kept, as the Bernoulli
                // frailty σ keeps its own, with the certificate that prefers the
                // estimated law recorded beside why nothing here re-solves on it.
                let missing = format!(
                    "at the converged closed-form fit the estimated law is expected to be the more \
                     accurate anchor ({}), and nothing on this configuration can re-solve on it: \
                     {reason}",
                    certificate.summary()
                );
                log::debug!(
                    "[survival-marginal-slope latent-z] the closed form stays uncertified: {missing} \
                     (gam#2926)"
                );
                uncertified = Some(crate::bms::LatentLawConsumed::GaussianUncertified {
                    evidence: evidence.clone(),
                    adequacy: Some(adequacy.clone()),
                    certificate: Some(certificate),
                    missing,
                });
            } else {
                log::debug!(
                    "[survival-marginal-slope latent-z] at the converged closed-form fit the \
                     estimated law is expected to be the more accurate anchor ({}); re-solving on \
                     it from the closed-form coefficients (gam#2926)",
                    certificate.summary()
                );
                let laws = laws.ok_or_else(|| {
                    FitFailure::invariant(
                        "survival marginal-slope: a re-solve on the estimated law needs every \
                         score's own law, and a provisional closed form carried none for some \
                         score",
                    )
                })?;
                let (score_warp_beta, link_dev_beta) = flex_block_hints(
                    block_states,
                    score_warp_prepared.is_some(),
                    link_dev_prepared.is_some(),
                );
                return Ok((
                    SurvivalCertifiedFit::ReSolve(SurvivalClosedFormFallback {
                        calibrations: vec![
                            crate::bms::LatentMeasureCalibration::None;
                            laws.len()
                        ],
                        measures: laws
                            .into_iter()
                            .map(|grid| crate::bms::LatentMeasureKind::GlobalEmpirical { grid })
                            .collect(),
                        consumed: crate::bms::LatentLawConsumed::EstimatedGlobalByResidual {
                            evidence: evidence.clone(),
                            adequacy: adequacy.clone(),
                            residual: certificate,
                        },
                        // The closed form reads every score as given; the finite
                        // law is solved in each score's standard units. A flex
                        // surface reads its own coefficients under either law
                        // (gam#2948), so it starts from the converged ones.
                        hints: ThetaHints {
                            time_beta: Some(block_states[0].beta.clone()),
                            marginal_beta: Some(block_states[1].beta.clone()),
                            slope_beta: slope_hint_onto_score_units(
                                &slope_topology,
                                &score_units,
                                &block_states[2].beta,
                            ),
                            score_warp_beta,
                            link_dev_beta,
                            influence_beta: None,
                        },
                    }),
                    Vec::new(),
                ));
            }
        }
        if let Some(record) = uncertified {
            latent_law_consumed = record;
        }
    }
    // gam#2926: certify the arm a moving law was fitted on against the other arms,
    // by their cross-fitted cross-entropy at the converged fit, over each row's exit
    // and entry anchors, both read at its partner's times (the row's own times are an
    // outcome of its score). An entry anchor whose survival is one to rounding
    // weighs its arms' tails by the row's own vanishing event probability, so it
    // costs nothing it does not observe. When the rule prefers another arm, the fit
    // is re-solved on it from these coefficients.
    if let Some(candidates) = latent_calibration.moving_law.as_ref() {
        let certificate_family = make_family(
            &solved.designs[0],
            &solved.designs[1],
            &certified_theta,
            FlexActivation::On,
        )
        .map_err(FitFailure::invariant)?;
        let block_states = &solved.fit.block_states;
        let losses = (0..n)
            .into_par_iter()
            .map(|row| -> Result<Option<Vec<f64>>, crate::bms::moving_law_rule::MovingLawError> {
                if !(spec.weights[row] > 0.0) {
                    return Ok(None);
                }
                let partner = candidates.partner(row);
                // The row's own score as a one-point law: its survival
                // probabilities at the anchors are what each arm's are scored on.
                let own = certificate_family.moving_law_certificate_anchors(
                    row,
                    partner,
                    block_states,
                    &crate::bms::moving_law_rule::MovingLawRowLaw::Finite(crate::bms::EmpiricalZGrid {
                        nodes: vec![candidates.own_score(row)],
                        weights: vec![1.0],
                    }),
                )?;
                let arms = candidates
                    .row_laws(row)?
                    .iter()
                    .map(|law| {
                        certificate_family.moving_law_certificate_anchors(row, partner, block_states, law)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let anchors: Vec<crate::bms::moving_law_rule::MovingLawAnchor> = (0..2)
                    .map(|anchor| crate::bms::moving_law_rule::MovingLawAnchor {
                        arms: arms.iter().map(|arm| arm[anchor]).collect(),
                        own: own[anchor],
                    })
                    .collect();
                crate::bms::moving_law_rule::moving_law_row_losses(&anchors)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let certificate = candidates.certify(&spec.weights, &losses)?;
        if certificate.chosen == certificate.fitted {
            log::debug!(
                "[survival-marginal-slope latent-z] the {} law is certified at the converged fit: \
                 {} (gam#2926)",
                certificate.fitted.label(),
                certificate.summary()
            );
            if let crate::bms::LatentLawConsumed::EstimatedMovingLaw {
                certificate: slot, ..
            } = &mut latent_law_consumed
            {
                *slot = Some(certificate);
            }
        } else {
            log::debug!(
                "[survival-marginal-slope latent-z] at the converged {} fit the moving-law \
                 certificate chooses the {} law ({}); re-solving on it from these coefficients \
                 (gam#2926)",
                certificate.fitted.label(),
                certificate.chosen.label(),
                certificate.summary()
            );
            let fitted_axis = candidates.score_axis(certificate.fitted);
            let chosen_axis = candidates.score_axis(certificate.chosen);
            let slope_beta =
                slope_hint_across_score_axes(fitted_axis, chosen_axis, &block_states[2].beta);
            // The warp and deviation bases are read AT the score on the fitted
            // axis, so an arm on another axis evaluates every basis function at
            // a different point and no rescaling of the coefficients carries
            // them. They carry exactly when the axis is unchanged and start
            // afresh otherwise (gam#2948).
            let (score_warp_beta, link_dev_beta) = if fitted_axis == chosen_axis {
                flex_block_hints(
                    block_states,
                    score_warp_prepared.is_some(),
                    link_dev_prepared.is_some(),
                )
            } else {
                (None, None)
            };
            let chosen = certificate.chosen;
            let decision = candidates.decision_for(chosen, Some(certificate))?;
            return Ok((
                SurvivalCertifiedFit::ReSolve(SurvivalClosedFormFallback {
                calibrations: vec![decision.calibration],
                measures: vec![decision.kind],
                consumed: decision.consumed,
                hints: ThetaHints {
                    time_beta: Some(block_states[0].beta.clone()),
                    marginal_beta: Some(block_states[1].beta.clone()),
                    slope_beta,
                    score_warp_beta,
                    link_dev_beta,
                    influence_beta: None,
                },
                }),
                Vec::new(),
            ));
        }
    }
    let mut resolved_specs = solved.resolved_specs;
    let designs = solved.designs;
    let mut solved_fit = solved.fit;
    // gam#2768 GENERATED-REGRESSOR SEAM. When the conditional location-scale
    // gate fired, the joint solve above treated the calibrated score
    // `ζ = (z − m̂(C))/√v̂(C)` as KNOWN, so `covariance_conditional` is the naive
    // second-stage covariance that ignores the first stage's estimation error.
    // The correction is PSD, so the naive one is always too narrow; publishing
    // it uncorrected is what gam#2718 rules inadmissible.
    //
    // Two reproducibility facts are settled here, both about the conditioning
    // span `a(C)`. First, the correction differentiates the FIRST stage, so it
    // needs the raw score and the span that stage regressed it on — not the
    // calibrated score the fit consumed. Second, prediction rebuilds `a(C)` from
    // the *resolved* marginal spec, while the gate ran against the design frozen
    // before the spatial length-scale search: if that search moved the design,
    // the map at predict is not the map at fit, and the model must not be saved
    // claiming otherwise.
    // A joint latent law with a conditional transport evaluates `L(a)` on the
    // same span (gam#2929), so it is the same reproducibility question.
    let joint_law_conditions = joint_latent_law
        .as_ref()
        .is_some_and(|law| law.conditional.is_some());
    let latent_conditioning_reproducible = match latent_calibration.conditioning.as_ref() {
        Some(conditioning)
            if latent_calibration.primary_conditional().is_some() || joint_law_conditions =>
        {
            let resolved = designs[0]
                .design
                .try_to_dense_arc("survival marginal-slope resolved conditioning check")
                .map_err(FitFailure::input)?;
            // Two densifications of ONE conditioning map. A design the
            // length-scale search did not move is rebuilt by the same
            // deterministic basis evaluation on the same inputs, so its entries
            // agree bitwise; one that passed through a reparameterizing rotation
            // of its `q` columns can differ by that rotation's accumulation,
            // `γ_q·Σ|row|`, read per row at the row's own magnitude rather than
            // at an assumed unit scale. A design the search DID move differs by
            // a relative O(1) on the rows whose basis values changed, which no
            // rounding band covers.
            conditioning.shape() == resolved.shape()
                && conditioning
                    .rows()
                    .into_iter()
                    .zip(resolved.rows())
                    .all(|(gate_row, resolved_row)| {
                        let magnitude: f64 =
                            resolved_row.iter().map(|value| value.abs()).sum();
                        let band = gam_linalg::roundoff::accumulation_band(
                            resolved_row.len(),
                            magnitude,
                        );
                        gate_row
                            .iter()
                            .zip(resolved_row.iter())
                            .all(|(gate, value)| (gate - value).abs() <= band)
                    })
        }
        // No conditional calibration ⇒ nothing to reproduce.
        _ => true,
    };
    if let Some(calibration) = latent_calibration.primary_conditional() {
        let conditioning = latent_calibration.conditioning.as_ref().ok_or_else(|| {
            FitFailure::invariant(
                "survival marginal-slope conditional latent calibration without its \
                 conditioning block",
            )
        })?;
        let correction_family = make_family(
            &designs[0],
            &designs[1],
            &certified_theta,
            FlexActivation::On,
        )
        .map_err(FitFailure::invariant)?;
        // The correction rewrites the converged fit's own covariance store.
        apply_survival_generated_regressor_correction(
            &correction_family,
            calibration,
            &mut solved_fit,
            latent_calibration.raw_scores.column(0),
            conditioning.view(),
        )
        .map_err(FitFailure::invariant)?;
    }
    let (latent_law_compression, missed_anchors) = match compression_outcome {
        Some((record, missed)) => (Some(record), missed),
        None => (None, Vec::new()),
    };
    Ok((SurvivalCertifiedFit::Fitted(Box::new(SurvivalMarginalSlopeFitResult {
        fit: solved_fit,
        marginalspec_resolved: resolved_specs.remove(0),
        slopespec_resolved: resolved_specs.remove(0),
        slope_surface_specs,
        marginal_design: designs[0].clone(),
        // The tensor product, not the covariate factor: this is the design the
        // fitted coefficients live against.
        slope_design: tensorize_slope(per_score_slope_design.as_ref().unwrap_or(&designs[1]))
            .map_err(FitFailure::invariant)?
            .0,
        slope_time_basis: spec
            .slope_template
            .resolved_time_basis()
            .cloned(),
        gaussian_frailty_sd: final_sigma,
        baseline_config: final_baseline_config,
        baseline_slope,
        baseline_offset_residuals,
        baseline_offset_curvatures,
        fitted_exit_index,
        z_normalization,
        latent_measure: latent_calibration.primary_measure().clone(),
        latent_law_compression,
        declared_latent_law,
        latent_law_consumed,
        latent_z_calibrations: latent_calibration.per_score,
        latent_conditioning_reproducible,
        score_covariance: score_covariance.pooled_covariance().to_dense(),
        conditional_score_covariance: score_covariance.model().cloned(),
        joint_latent_law,
        time_block_penalties_len: time_penalties_len,
        time_wiggle_knots: spec
            .timewiggle_block
            .as_ref()
            .map(|wiggle| wiggle.knots.clone()),
        time_wiggle_degree: spec.timewiggle_block.as_ref().map(|wiggle| wiggle.degree),
        time_wiggle_ncols: derived_time_wiggle_ncols.unwrap_or(0),
        score_warp_runtime,
        link_dev_runtime,
        influence_absorber_width: influence_absorber_residualized
            .as_ref()
            .map(|z_tilde| z_tilde.ncols()),
        influence_absorber_design: influence_absorber_residualized,
    })), missed_anchors))
}

//! What is checked at the converged survival marginal-slope fit: the declared law's
//! compression, the latent law the fit was anchored on, and whether prediction can
//! rebuild the conditioning span.

use super::fit_problem::{ChosenLatentLaw, SurvivalFitProblem};
use super::*;
use crate::bms::moving_law_rule::{
    MovingLawAnchor, MovingLawError, MovingLawRowLaw, moving_law_row_losses,
};
use crate::bms::{
    ClosedFormAnchorResidual, EmpiricalZGrid, LatentLawConsumed, LatentMeasureCalibration,
    LatentMeasureKind, closed_form_certificate_pass,
};
use crate::fit_orchestration::FitFailure;
use crate::latent_law_compression::{CompressedLaw, DeclaredLawCompressionRecord, DesignPoint};

/// The re-solve a certificate asks for: the law it chose and the coefficients of the
/// converged fit to start from (gam#2926).
pub(super) struct SurvivalReSolve {
    pub(super) law: ChosenLatentLaw,
    pub(super) hints: ThetaHints,
}

/// The converged slope coefficients on a re-solve's score axis `to`, from the axis
/// `from` the fit read, each `(m, s)` with the score `(z − m)/s`, or `None` for the
/// row-varying calibrated ζ axis (gam#3477). The slope is `s` times the slope on the
/// score as given and the row intercept absorbs a shift, so it carries over between
/// two fixed axes and not to or from ζ.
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

/// A closed form's slope coefficients carried onto each score's standard units
/// (gam#4331): channel `j` scales by `s_j`. One shared slope over several scores has
/// no single factor, so it starts afresh.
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
            let mut carried = beta.clone();
            for (range, &(_, sd)) in raw_ranges.iter().zip(score_units) {
                carried
                    .slice_mut(s![range.clone()])
                    .mapv_inplace(|coefficient| coefficient * sd);
            }
            Some(carried)
        }
    }
}

/// Certifies every entry and exit anchor of the converged fit against the declared
/// atoms, and returns the anchors that miss their target (gam#2928).
pub(super) fn certify_compression(
    problem: &SurvivalFitProblem,
    compressed: &CompressedLaw,
    family: &SurvivalMarginalSlopeFamily,
    block_states: &[ParameterBlockState],
) -> Result<(DeclaredLawCompressionRecord, Vec<DesignPoint>), FitFailure> {
    let probit_scale = family.probit_frailty_scale();
    let mut anchors = Vec::with_capacity(2 * family.n);
    for row in 0..family.n {
        let q = family
            .row_dynamic_q_values(row, block_states)
            .map_err(FitFailure::invariant)?;
        let slope = family
            .row_slope_channels(row, block_states)
            .map_err(FitFailure::invariant)?;
        // The declared atoms are on the score as given, where the fit's slope is `1/s`
        // times its slope in standard units.
        let slope = probit_scale * slope.exit / problem.latent.fit_units[0].1;
        anchors.extend([(q.q0, slope), (q.q1, slope)]);
    }
    anchors.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    anchors.dedup();
    let (record, missed) = compressed
        .certify_anchors(&anchors)
        .map_err(FitFailure::numerical)?;
    log::debug!(
        "[survival-marginal-slope latent-z] declared law compression ledger: {} atoms, {} bins, \
         {} nodes; {} of {} converged anchors certified within 10⁻³ of their sampling standard \
         error; largest certified error {:e} ({:e} standard errors); certified error / target \
         [min, median, max] {:?}; measured / certified on {} audited anchors {:?} (gam#2928)",
        record.atoms,
        record.bins,
        record.nodes,
        record.anchors_meeting_target,
        record.anchors_checked,
        record.max_delta,
        record.max_delta_over_standard_error,
        record.bound_over_target,
        record.anchors_audited,
        record.measured_over_bound,
    );
    Ok((record, missed))
}

/// Certifies a closed form the adequacy screen chose, or a declared Gaussian law
/// whose score failed the screen, by the error it controls: the anchoring residual
/// under the estimated law at every row's exit, and at its entry where that survival
/// is below one, against its sampling error (gam#2926).
///
/// The certificate is recorded in `consumed`. A declaration is refused when its loss is
/// beyond the noise at its least-favourable null law (gam#2968); an estimated closed
/// form is re-solved on the law that beats it.
pub(super) fn certify_closed_form(
    problem: &SurvivalFitProblem,
    family: &SurvivalMarginalSlopeFamily,
    block_states: &[ParameterBlockState],
    consumed: &mut LatentLawConsumed,
) -> Result<Option<SurvivalReSolve>, FitFailure> {
    if !matches!(
        consumed,
        LatentLawConsumed::EstimatedGaussianAdequate { residual: None, .. }
            | LatentLawConsumed::DeclaredGaussian {
                adequacy: Some(_),
                residual: None,
                ..
            }
    ) {
        return Ok(None);
    }
    let spec = &problem.spec;
    let laws = problem
        .latent
        .calibration
        .certificate_laws
        .iter()
        .cloned()
        .collect::<Option<Vec<_>>>();
    let no_law = || {
        FitFailure::invariant(
            "survival marginal-slope: a provisional closed form carried no estimated law of a \
             score to certify or re-solve it on",
        )
    };
    let weights = spec.weights.as_slice().ok_or_else(|| {
        FitFailure::invariant("survival marginal-slope: the row weights are not contiguous")
    })?;
    // The estimated law was compressed from these weighted scores, so its sampling
    // error scales with their Kish effective size.
    let sqrt_effective_n =
        weights.iter().sum::<f64>() / weights.iter().map(|w| w * w).sum::<f64>().sqrt();
    let effective_n = sqrt_effective_n * sqrt_effective_n;
    let (rows, noise, nodes) = if spec.z.ncols() == 1 {
        let law = laws.as_ref().and_then(|laws| laws.first()).ok_or_else(no_law)?;
        let (rows, noise) = closed_form_certificate_pass(
            family.n,
            weights,
            &law.weights,
            effective_n,
            || Ok(()),
            |_, row| family.closed_form_certificate_anchors(row, block_states, law),
        )
        .map_err(FitFailure::numerical)?;
        (rows, noise, law.nodes.len())
    } else {
        let (_, joint_law) = problem.latent.joint_law(spec)?;
        let (rows, noise) = closed_form_certificate_pass(
            family.n,
            weights,
            joint_law.weights(),
            effective_n,
            || super::calibration::JointCertificateWorkspace::new(family, &joint_law),
            |workspace, row| {
                family.closed_form_joint_certificate_anchors(row, block_states, &joint_law, workspace)
            },
        )
        .map_err(FitFailure::numerical)?;
        (rows, noise, joint_law.node_count())
    };
    let certificate = ClosedFormAnchorResidual::from_rows(&rows, &noise, nodes, effective_n)
        .map_err(FitFailure::numerical)?;
    match consumed {
        LatentLawConsumed::DeclaredGaussian {
            adequacy: Some(adequacy),
            residual,
            ..
        } => {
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
            Ok(None)
        }
        LatentLawConsumed::EstimatedGaussianAdequate {
            evidence,
            adequacy,
            residual,
        } => {
            log::debug!(
                "[survival-marginal-slope latent-z] the closed form at the converged fit: {} \
                 (gam#2926)",
                certificate.summary()
            );
            if certificate.closed_form_chosen {
                *residual = Some(certificate);
                return Ok(None);
            }
            if let Some(reason) = anchored_kernel_unavailable_reason(spec) {
                let missing = format!(
                    "at the converged closed-form fit the estimated law is expected to be the more \
                     accurate anchor ({}), and nothing on this configuration can re-solve on it: \
                     {reason}",
                    certificate.summary()
                );
                let uncertified = LatentLawConsumed::GaussianUncertified {
                    evidence: evidence.clone(),
                    adequacy: Some(adequacy.clone()),
                    certificate: Some(certificate),
                    missing,
                };
                *consumed = uncertified;
                return Ok(None);
            }
            let laws = laws.ok_or_else(no_law)?;
            Ok(Some(SurvivalReSolve {
                law: ChosenLatentLaw {
                    calibrations: vec![LatentMeasureCalibration::None; laws.len()],
                    measures: laws
                        .into_iter()
                        .map(|grid| LatentMeasureKind::GlobalEmpirical { grid })
                        .collect(),
                    primary_build: None,
                    consumed: LatentLawConsumed::EstimatedGlobalByResidual {
                        evidence: evidence.clone(),
                        adequacy: adequacy.clone(),
                        residual: certificate,
                    },
                },
                // The closed form reads every score as given and the finite law reads
                // its standard units. A flex surface's coefficients mean the same under
                // either law's anchor (gam#2948).
                hints: ThetaHints {
                    slope_beta: slope_hint_onto_score_units(
                        &problem.slope_topology,
                        &problem.latent.score_units,
                        &block_states[2].beta,
                    ),
                    ..problem.extra.converged_hints(block_states)
                },
            }))
        }
        _ => Ok(None),
    }
}

/// Certifies the arm a moving law was fitted on against the other arms by their
/// cross-fitted cross-entropy at the converged fit, over each row's exit and entry
/// anchors read at its partner's times (the row's own times are an outcome of its
/// score), and re-solves on the arm the rule prefers (gam#2926).
pub(super) fn certify_moving_law(
    problem: &SurvivalFitProblem,
    family: &SurvivalMarginalSlopeFamily,
    block_states: &[ParameterBlockState],
    consumed: &mut LatentLawConsumed,
) -> Result<Option<SurvivalReSolve>, FitFailure> {
    let Some(candidates) = problem.latent.calibration.moving_law.as_ref() else {
        return Ok(None);
    };
    let weights = &problem.spec.weights;
    let losses = (0..family.n)
        .into_par_iter()
        .map(|row| -> Result<Option<Vec<f64>>, MovingLawError> {
            if !(weights[row] > 0.0) {
                return Ok(None);
            }
            let anchors_on = |law: &MovingLawRowLaw| {
                family.moving_law_certificate_anchors(
                    row,
                    candidates.partner(row),
                    block_states,
                    law,
                )
            };
            // The row's own score as a one-point law gives the survival probabilities
            // each arm's are scored on.
            let own = anchors_on(&MovingLawRowLaw::Finite(EmpiricalZGrid {
                nodes: vec![candidates.own_score(row)],
                weights: vec![1.0],
            }))?;
            let arms = candidates
                .row_laws(row)?
                .iter()
                .map(anchors_on)
                .collect::<Result<Vec<_>, _>>()?;
            let anchors: Vec<MovingLawAnchor> = (0..2)
                .map(|anchor| MovingLawAnchor {
                    arms: arms.iter().map(|arm| arm[anchor]).collect(),
                    own: own[anchor],
                })
                .collect();
            moving_law_row_losses(&anchors)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let certificate = candidates.certify(weights, &losses)?;
    log::debug!(
        "[survival-marginal-slope latent-z] at the converged {} fit the moving-law certificate \
         chooses the {} law ({}) (gam#2926)",
        certificate.fitted.label(),
        certificate.chosen.label(),
        certificate.summary()
    );
    if certificate.chosen == certificate.fitted {
        if let LatentLawConsumed::EstimatedMovingLaw {
            certificate: slot, ..
        } = consumed
        {
            *slot = Some(certificate);
        }
        return Ok(None);
    }
    let fitted_axis = candidates.score_axis(certificate.fitted);
    let chosen_axis = candidates.score_axis(certificate.chosen);
    let mut hints = problem.extra.converged_hints(block_states);
    hints.slope_beta =
        slope_hint_across_score_axes(fitted_axis, chosen_axis, &block_states[2].beta);
    // The flex bases are read at the score on the fitted axis; on another axis no
    // rescaling carries their coefficients (gam#2948).
    if fitted_axis != chosen_axis {
        hints.score_warp_beta = None;
        hints.link_dev_beta = None;
    }
    let decision = candidates.decision_for(certificate.chosen, Some(certificate))?;
    Ok(Some(SurvivalReSolve {
        law: ChosenLatentLaw {
            calibrations: vec![decision.calibration],
            measures: vec![decision.kind],
            primary_build: decision.empirical_build,
            consumed: decision.consumed,
        },
        hints,
    }))
}

/// Whether prediction, which rebuilds the conditioning span `a(C)` from the resolved
/// marginal spec, gets the span the latent law was conditioned on; a length-scale
/// search can move that design after the gate ran (gam#2768, gam#2929).
pub(super) fn conditioning_is_reproducible(
    problem: &SurvivalFitProblem,
    resolved_marginal: &TermCollectionDesign,
) -> Result<bool, FitFailure> {
    let latent = &problem.latent;
    let joint_law_conditions = latent
        .joint
        .as_ref()
        .is_some_and(|law| law.conditional.is_some());
    let Some(gate) = latent.calibration.conditioning.as_ref() else {
        return Ok(true);
    };
    if latent.calibration.primary_conditional().is_none() && !joint_law_conditions {
        return Ok(true);
    }
    let resolved = resolved_marginal
        .design
        .try_to_dense_arc("survival marginal-slope resolved conditioning check")
        .map_err(FitFailure::input)?;
    // An unmoved design is rebuilt to within the rounding of the rotation of its
    // columns, `γ_q·Σ|row|`; a moved one differs far beyond that.
    Ok(gate.shape() == resolved.shape()
        && gate.rows().into_iter().zip(resolved.rows()).all(|(gate, resolved)| {
            let magnitude: f64 = resolved.iter().map(|value| value.abs()).sum();
            let band = gam_linalg::roundoff::accumulation_band(resolved.len(), magnitude);
            gate.iter()
                .zip(resolved.iter())
                .all(|(gate, value)| (gate - value).abs() <= band)
        }))
}

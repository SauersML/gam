//! What is checked at the converged survival marginal-slope fit: the declared law's
//! compression and the latent law the fit was anchored on.

use super::fit_problem::SurvivalFitProblem;
use super::*;
use crate::bms::{
    LatentLawConsumed, LatentMeasureCalibration, LatentMeasureKind, closed_form_certificate,
};
use crate::fit_orchestration::FitFailure;
use crate::latent_law_compression::{CompressedLaw, DeclaredLawCompressionRecord, DesignPoint};

/// The re-solve a certificate asks for: the law it chose and the coefficients of the
/// converged fit to start from (gam#2926).
pub(super) struct SurvivalReSolve {
    pub(super) law: LatentLawChoice,
    pub(super) hints: ThetaHints,
}

/// The converged slope coefficients on a re-solve's score axes `to`, from the axes `from`
/// the fit read, each `(m, s)` with the score `(z − m)/s`, or `None` for the row-varying
/// calibrated ζ axis (gam#3477, gam#4331). A slope is `s` times the slope on the score as
/// given and the row intercept absorbs a shift, so it carries over between two fixed axes
/// and not to or from ζ; per-score channel `j` scales by its own factor. One shared slope
/// over several scores has no single factor, so it starts afresh.
fn slope_hint_across_score_axes(
    topology: &SlopeTopology,
    from: &[Option<(f64, f64)>],
    to: &[Option<(f64, f64)>],
    beta: &Array1<f64>,
) -> Option<Array1<f64>> {
    if from == to {
        return Some(beta.clone());
    }
    let factors = from
        .iter()
        .zip(to)
        .map(|(from, to)| match (from, to) {
            (Some((_, sd_from)), Some((_, sd_to))) => Some(sd_to / sd_from),
            _ => (from == to).then_some(1.0),
        })
        .collect::<Option<Vec<f64>>>()?;
    match (topology, &factors[..]) {
        (SlopeTopology::Shared, &[factor]) => Some(beta * factor),
        (SlopeTopology::Shared, _) => None,
        (SlopeTopology::PerScore { raw_ranges }, _) => {
            let mut carried = beta.clone();
            for (range, &factor) in raw_ranges.iter().zip(&factors) {
                carried
                    .slice_mut(s![range.clone()])
                    .mapv_inplace(|coefficient| coefficient * factor);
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
        let slope = probit_scale * slope.exit / problem.latent.score_maps[0].sd;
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

/// Measures the closed form of the converged fit, where that is due, by the anchoring residual under
/// the estimated law at every row's exit, and at its entry where that survival is below one, and
/// settles it (gam#2926). `Some` is that law, with these coefficients to start from.
pub(super) fn certify_closed_form(
    problem: &SurvivalFitProblem,
    family: &SurvivalMarginalSlopeFamily,
    block_states: &[ParameterBlockState],
    consumed: &mut LatentLawConsumed,
) -> Result<Option<SurvivalReSolve>, FitFailure> {
    if !consumed.awaits_closed_form_certificate() {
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
    let measured = if spec.z.ncols() == 1 {
        let law = laws.as_ref().and_then(|laws| laws.first()).ok_or_else(no_law)?;
        closed_form_certificate(
            spec.weights.view(),
            &law.weights,
            || Ok(()),
            |_, row| family.closed_form_certificate_anchors(row, block_states, law),
        )
    } else {
        let (_, joint_law) = problem.latent.joint_law(spec)?;
        closed_form_certificate(
            spec.weights.view(),
            joint_law.weights(),
            || super::calibration::JointCertificateWorkspace::new(family, &joint_law),
            |workspace, row| {
                family.closed_form_joint_certificate_anchors(row, block_states, &joint_law, workspace)
            },
        )
    }
    .map_err(FitFailure::numerical)?;
    let Some(consumed) = consumed.settle_closed_form(
        "survival marginal-slope",
        measured,
        anchored_kernel_unavailable_reason(spec),
    )?
    else {
        return Ok(None);
    };
    let laws = laws.ok_or_else(no_law)?;
    Ok(Some(SurvivalReSolve {
        law: LatentLawChoice {
            calibrations: vec![LatentMeasureCalibration::None; laws.len()],
            measures: laws
                .into_iter()
                .map(|grid| LatentMeasureKind::GlobalEmpirical { grid })
                .collect(),
            primary_build: None,
            consumed,
        },
        // The closed form reads every score as given and the finite law reads its standard units. A
        // flex surface's coefficients mean the same under either law's anchor (gam#2948).
        hints: ThetaHints {
            slope_beta: slope_hint_across_score_axes(
                &problem.slope_topology,
                &vec![Some((0.0, 1.0)); problem.latent.score_units.len()],
                &problem.latent.score_units.iter().copied().map(Some).collect::<Vec<_>>(),
                &block_states[2].beta,
            ),
            ..problem.extra.converged_hints(block_states)
        },
    }))
}

/// Certifies the arm a moving law was fitted on against the other arms by their
/// cross-fitted cross-entropy at the converged fit, and re-solves on the arm the rule
/// prefers (gam#2926).
pub(super) fn certify_moving_law(
    problem: &SurvivalFitProblem,
    family: &SurvivalMarginalSlopeFamily,
    block_states: &[ParameterBlockState],
    consumed: &mut LatentLawConsumed,
) -> Result<Option<SurvivalReSolve>, FitFailure> {
    let Some(arms) = problem.latent.calibration.moving_law.as_ref() else {
        return Ok(None);
    };
    let weights = &problem.spec.weights;
    let losses = (0..family.n)
        .into_par_iter()
        .map(|row| {
            if weights[row] > 0.0 {
                arms.row_losses(family, block_states, row)
            } else {
                Ok(None)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let certificate = arms.certify(weights, &losses)?;
    log::debug!(
        "[survival-marginal-slope latent-z] at the converged {} fit the moving-law certificate \
         chooses the {} law ({}) (gam#2926)",
        certificate.fitted.label(),
        certificate.chosen.label(),
        certificate.summary()
    );
    if certificate.chosen == certificate.fitted {
        *consumed = arms.choice(certificate)?.consumed;
        return Ok(None);
    }
    let fitted_axes = arms.score_axes(certificate.fitted);
    let chosen_axes = arms.score_axes(certificate.chosen);
    let mut hints = problem.extra.converged_hints(block_states);
    hints.slope_beta = slope_hint_across_score_axes(
        &problem.slope_topology,
        &fitted_axes,
        &chosen_axes,
        &block_states[2].beta,
    );
    // The flex bases are read at the score on the fitted axis; on another axis no
    // rescaling carries their coefficients (gam#2948).
    if fitted_axes != chosen_axes {
        hints.score_warp_beta = None;
        hints.link_dev_beta = None;
    }
    Ok(Some(SurvivalReSolve { law: arms.choice(certificate)?, hints }))
}

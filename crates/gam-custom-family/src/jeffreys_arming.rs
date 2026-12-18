//! The Jeffreys/Firth arming lifecycle (#979, Jeffreys ruling (b)): fit a
//! family's unarmed objective first, and arm its prior once, only on typed
//! evidence from that fit.

use super::*;

use gam_problem::jeffreys_arming::JeffreysArmingEvidence;
use gam_solve::constrained_posterior::ConePropernessEvidence;
use gam_solve::model_types::UnifiedFitResult;

/// A family whose Jeffreys/Firth prior arms on evidence rather than by
/// declaration.
///
/// [`CustomFamily::joint_jeffreys_term_required`] reports whether THIS instance
/// is armed. A family with a separation or under-identification regime
/// implements this trait so the lifecycle can build both members, and routes its
/// fit through [`fit_custom_family_arming_on_evidence`].
pub trait JeffreysArming: CustomFamily + Clone {
    /// This family with its Jeffreys/Firth prior disarmed (`None`), or armed on
    /// the typed evidence the unarmed fit refused or declined with. A family whose
    /// measured span depends on why it armed, such as the ray it was descending,
    /// reads that evidence here.
    fn with_jeffreys_armed(&self, evidence: Option<&JeffreysArmingEvidence>) -> Self;
}

/// Fit `family` unarmed, and refit it armed once, only when that fit's own
/// evidence says the unarmed objective has no finite stationary point with
/// positive-definite information on the identified span.
///
/// - An unarmed fit that certifies with no evidence is returned as it is, so a
///   clean fit IS the unarmed objective's fit.
/// - A refusal carrying [`CustomFamilyError::jeffreys_arming_evidence`] arms the
///   refit from the caller's specs. There is no certified mode to start from. A
///   refusal without evidence is returned unchanged.
/// - A certified fit whose own posterior is proved improper arms the refit. Where
///   the cone-truncated posterior is, the constrained mode is finite, and the refit
///   starts from its coefficients and smoothing strengths. Where the information is
///   singular along a direction no penalty reaches, there is no mode, and the refit
///   starts from the caller's specs.
///
/// The armed fit publishes its evidence on
/// `FitArtifacts::jeffreys_arming_evidence`.
pub fn fit_custom_family_arming_on_evidence<F: JeffreysArming + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> Result<UnifiedFitResult, CustomFamilyError> {
    fit_custom_family_arming_on_evidence_with_rho_prior(
        family,
        specs,
        options,
        gam_problem::RhoPrior::Flat,
    )
}

/// [`fit_custom_family_arming_on_evidence`] under a prior on the log smoothing
/// strengths. The unarmed fit and the armed refit select their strengths under
/// the same prior.
pub fn fit_custom_family_arming_on_evidence_with_rho_prior<
    F: JeffreysArming + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
) -> Result<UnifiedFitResult, CustomFamilyError> {
    arm_on_evidence(
        fit_custom_family_with_rho_prior(
            &family.with_jeffreys_armed(None),
            specs,
            options,
            rho_prior.clone(),
        ),
        |fit| fit,
        CustomFamilyError::jeffreys_arming_evidence,
        |evidence, certified| {
            let warm_specs = certified
                .map(|fit| warm_started_specs(specs, &fit))
                .transpose()?;
            fit_custom_family_with_rho_prior(
                &family.with_jeffreys_armed(Some(evidence)),
                warm_specs.as_deref().unwrap_or(specs),
                options,
                rho_prior,
            )
        },
    )
}

/// The arming lifecycle over any solve that ends in a fit: the rule
/// [`fit_custom_family_arming_on_evidence`] applies to one inner fit, applied
/// to a caller whose unarmed and armed members each run a whole route, such
/// as an outer search over length-scale or auxiliary coordinates.
///
/// - `unarmed` is the unarmed member's outcome. A certified fit (`fit_of`)
///   whose posterior is not proved improper (neither its cone-truncated
///   posterior nor its unconstrained posterior on `ker(S_λ)`, #3164) is
///   returned as it is; a refusal whose `refusal_evidence` is `None` is
///   returned unchanged.
/// - Otherwise `armed` solves the armed member once, given the evidence and,
///   when the unarmed member certified a finite mode, its outcome to warm-start from.
///
/// The armed fit publishes its evidence on
/// `FitArtifacts::jeffreys_arming_evidence`.
pub fn arm_on_evidence<T, E>(
    unarmed: Result<T, E>,
    fit_of: impl Fn(&mut T) -> &mut UnifiedFitResult,
    refusal_evidence: impl FnOnce(&E) -> Option<JeffreysArmingEvidence>,
    armed: impl FnOnce(&JeffreysArmingEvidence, Option<T>) -> Result<T, E>,
) -> Result<T, E> {
    let (evidence, certified) = match unarmed {
        Ok(mut outcome) => match certified_fit_evidence(fit_of(&mut outcome)) {
            None => return Ok(outcome),
            // The fit stopped somewhere on a likelihood ray. The armed prior is level that far
            // out, and a refit from there would stop where it starts.
            Some(evidence @ JeffreysArmingEvidence::ImproperPenaltyNullPosterior { .. }) => {
                (evidence, None)
            }
            Some(evidence) => (evidence, Some(outcome)),
        },
        Err(refusal) => match refusal_evidence(&refusal) {
            None => return Err(refusal),
            Some(evidence) => (evidence, None),
        },
    };
    log::debug!(
        "[custom-family] arming the Jeffreys/Firth prior on the unarmed fit's evidence: \
         {evidence:?}; warm start from the unarmed mode: {}",
        certified.is_some(),
    );
    let mut refit = armed(&evidence, certified)?;
    fit_of(&mut refit).artifacts.jeffreys_arming_evidence = Some(evidence);
    Ok(refit)
}

/// The evidence a certified fit carries that its own posterior is improper:
/// the unconstrained posterior's singular information on the penalty null space
/// (#3164), recorded by the terminal posterior assembly, or the constrained
/// mode's cone-truncated posterior (#979).
fn certified_fit_evidence(fit: &UnifiedFitResult) -> Option<JeffreysArmingEvidence> {
    fit.artifacts
        .improper_penalty_null_posterior
        .clone()
        .or_else(|| improper_cone_posterior_evidence(fit))
}

/// The face evidence a certified fit carries: its constrained mode's
/// cone-truncated posterior proved improper (#979). A posterior whose curvature was
/// raised keeps that evidence like a declined one, so both arm.
fn improper_cone_posterior_evidence(fit: &UnifiedFitResult) -> Option<JeffreysArmingEvidence> {
    let geometry = fit.geometry.as_ref()?.constrained_posterior.as_ref()?;
    let ConePropernessEvidence::Certificate(certificate) = &geometry.moment_evidence()?.properness else {
        return None;
    };
    (certificate.is_proper() == Some(false)).then(|| {
        JeffreysArmingEvidence::ImproperConePosterior {
            ambient_negative: certificate.ambient_inertia().negative,
            reduced_negative: certificate.reduced_inertia.negative,
            lineality_negative: certificate.lineality_inertia.negative,
            copositive_minimum: certificate.copositive_minimum,
        }
    })
}

/// The caller's specs, seeded with a certified fit's raw-coordinate coefficients
/// and per-penalty smoothing strengths.
fn warm_started_specs(
    specs: &[ParameterBlockSpec],
    fit: &UnifiedFitResult,
) -> Result<Vec<ParameterBlockSpec>, CustomFamilyError> {
    if fit.blocks.len() != specs.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "Jeffreys arming warm start: the unarmed fit has {} blocks, the specs {}",
                fit.blocks.len(),
                specs.len()
            ),
        });
    }
    specs
        .iter()
        .zip(&fit.blocks)
        .map(|(spec, block)| {
            if block.beta.len() != spec.design.ncols() || block.lambdas.len() != spec.penalties.len()
            {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "Jeffreys arming warm start: block '{}' fitted {} coefficients and {} \
                         strengths, its spec has {} columns and {} penalties",
                        spec.name,
                        block.beta.len(),
                        block.lambdas.len(),
                        spec.design.ncols(),
                        spec.penalties.len()
                    ),
                });
            }
            let mut warm = spec.clone();
            warm.initial_beta = Some(block.beta.clone());
            warm.initial_log_lambdas = block.lambdas.mapv(f64::ln);
            Ok(warm)
        })
        .collect()
}

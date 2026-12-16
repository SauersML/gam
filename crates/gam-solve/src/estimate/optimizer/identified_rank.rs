//! Whether the rank the criterion priced holds over the certificate's own step.

use super::inference::AcceptedFit;
use super::*;
use crate::estimate::identified_hessian::{
    FittedHessianSpectrum, OuterCertificatePoint, certify_fitted_identified_rank,
};
use crate::estimate::reml::{CriterionFrame, CriterionRankPredicate};
use crate::estimate::rho_domain::ResolvabilityDomain;
use crate::model_types::{
    IdentifiedCoefficientSubspace, IdentifiedRankConstancy, RankConstancyNotEvaluated,
};
use gam_linalg::matrix::SymmetricMatrix;

/// The identified subspace of the accepted Hessian, and whether its rank is
/// constant over the outer certificate's Newton step (#2901).
///
/// The criterion priced `½log|H|₊` on that subspace, and the term jumps by
/// `½ln σ` where a direction crosses the rounding band, so the derivative
/// certificate at `ρ̂` describes a smooth criterion only if the rank holds over
/// its step. The rank judged is the one the criterion's builder published, on the
/// eigenpairs it priced (#2959): a rank taken again from the assembled matrix can
/// be another one.
///
/// `None` for a Firth fit, which prices a structural rank, and for a sparse
/// Hessian, which prices a strict factorization: neither has a band to cross.
pub(super) fn identified_subspace(
    fit: &AcceptedFit<'_, '_>,
    domain: &ResolvabilityDomain,
) -> Result<Option<IdentifiedCoefficientSubspace>, EstimationError> {
    let state = fit.state;
    let SymmetricMatrix::Dense(assembled) = &fit.pirls.stabilizedhessian_transformed else {
        return Ok(None);
    };
    if state.config.firth_bias_reduction {
        return Ok(None);
    }
    let qs = &fit.pirls.reparam_result.qs;
    let criterion = if fit.rho.is_empty() {
        None
    } else {
        Some(state.criterion_rank_decision_at(fit.rho)?)
    };
    let published = criterion
        .as_ref()
        .and_then(|(bundle, decision)| Some((bundle, decision.as_ref()?)));
    let mut root_priced = false;
    let (spectrum, priced) = match published {
        Some((bundle, decision)) => {
            root_priced = match decision.predicate {
                CriterionRankPredicate::IdentifiedSubspace => false,
                CriterionRankPredicate::RootScale => true,
                CriterionRankPredicate::StructuralRank => return Ok(None),
            };
            let (hessian, eigenvectors) = match decision.frame {
                CriterionFrame::Transformed => (
                    decision.hessian.as_ref().clone(),
                    decision.operator.eigenvectors.clone(),
                ),
                CriterionFrame::Original => (
                    qs.t().dot(decision.hessian.as_ref()).dot(qs),
                    qs.t().dot(&decision.operator.eigenvectors),
                ),
            };
            (
                FittedHessianSpectrum::from_eigensystem(
                    hessian,
                    decision.operator.raw_eigenvalues.clone(),
                    eigenvectors,
                    decision.penalty_rank,
                    decision.priced_rank(),
                ),
                bundle.pirls_result.as_ref(),
            )
        }
        None => (
            FittedHessianSpectrum::of(assembled, fit.pirls.reparam_result.e_transformed.nrows())?,
            fit.pirls,
        ),
    };
    let rows = state.x().nrows();
    let not_evaluated = if fit.rho.is_empty() {
        Some(RankConstancyNotEvaluated::NoSmoothingParameters)
    } else if fit.outer.rho.len() > fit.rho.len() {
        Some(RankConstancyNotEvaluated::LinkCoordinates)
    } else if state.active_constraint_free_basis(priced)?.is_some() {
        Some(RankConstancyNotEvaluated::ActiveConstraintFace)
    } else if priced.finalweights.len() != rows
        || (priced.solve_c_nontrivial
            && (priced.derivatives_unsupported || priced.solve_c_array.len() != rows))
    {
        Some(RankConstancyNotEvaluated::NoRowCurvatureDerivative)
    } else if published.is_none() {
        Some(RankConstancyNotEvaluated::NoPublishedRankDecision)
    } else {
        None
    };
    let rank_constancy = match (
        not_evaluated,
        fit.outer.final_hessian.as_ref(),
        fit.outer.final_gradient(),
    ) {
        (None, Some(hessian_rho), Some(gradient))
            if hessian_rho.dim() == (gradient.len(), gradient.len()) =>
        {
            match certify_fitted_identified_rank(
                priced,
                &spectrum,
                fit.lambdas,
                state.x(),
                |eta| {
                    pirls::working_rows(
                        state.y,
                        eta,
                        state.weights,
                        &priced.likelihood,
                        &state.runtime_inverse_link(),
                    )
                    .map(|(weights, _)| weights)
                },
                OuterCertificatePoint {
                    hessian_rho,
                    gradient,
                    railed: fit.railed,
                    rho: fit.rho,
                    lower: &domain.lower,
                    upper: &domain.upper,
                },
            ) {
                Ok((certificate, step_radius)) => IdentifiedRankConstancy::Certified {
                    step_radius,
                    smallest_identified: certificate.smallest_identified,
                    largest_unidentified: certificate.largest_unidentified,
                    band: certificate.band,
                },
                // The step bounds are taken on the assembled matrix, whose
                // eigensolve stops at its own rounding band. The penalized root
                // can price a mode below that, so a refusal here is no evidence
                // that such a rank moves; a certificate still is one.
                Err(EstimationError::IdentifiedRankNotLocallyConstant { .. }) if root_priced => {
                    IdentifiedRankConstancy::NotEvaluated {
                        reason: RankConstancyNotEvaluated::RootScalePricedRank,
                    }
                }
                Err(error) => return Err(error),
            }
        }
        (reason, ..) => IdentifiedRankConstancy::NotEvaluated {
            reason: reason.unwrap_or(RankConstancyNotEvaluated::NoOuterHessian),
        },
    };
    log::debug!(
        "[OUTER] identified rank {} of {} over the certificate's step: {rank_constancy:?}",
        spectrum.rank(),
        assembled.nrows(),
    );
    Ok(Some(IdentifiedCoefficientSubspace {
        rank: spectrum.rank(),
        unidentified_basis: qs.dot(&spectrum.unidentified_basis()),
        rank_constancy,
    }))
}

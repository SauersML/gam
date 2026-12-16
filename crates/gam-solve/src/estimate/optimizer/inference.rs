//! What a fit reports beyond its mode: degrees of freedom, dispersion, the
//! constrained posterior, the coefficient covariances and the smoothing
//! correction.

use super::inference_factor::{OriginalBasisHessianFactor, penalty_block_traces};
use super::smoothing_mixture::{
    dense_mixture_with_covariance, factorized_mixture_standard_errors,
    standard_route_smoothing_mixture,
};
use super::*;
use crate::constrained_posterior::ConstrainedPosteriorGeometry;
use crate::estimate::active_face::ActiveFace;
use crate::estimate::penalty::{
    factorized_published_inverse_diagonal, factorized_standard_errors, scaled_covariance,
};
use crate::estimate::reml::eval::SmoothingCorrectionOutcome;
use crate::estimate::smoothing_correction::{
    smoothing_correction_gram, unavailable_correction_refuses_fit,
};
use crate::model_types::{
    FactorizedSmoothingCorrection, OuterCriterionCertificate, SmoothingCorrectionAbsence,
    SmoothingCorrectionMethod,
};
use crate::rho_optimizer::OuterResult;
use gam_linalg::curvature_resolution::MeasuredHessianError;
use gam_linalg::matrix::SymmetricMatrix;
use gam_problem::dispersion_cov::se_from_covariance;
use gam_runtime::resource::{MemoryGovernor, MemoryReservation, ProblemHints, ResourcePolicy};

fn failed(reason: String) -> EstimationError {
    EstimationError::RemlOptimizationFailed(reason)
}

/// The square matrices the first-order smoothing correction's assembly holds
/// live. The dense bundle charges them inside its own peak, and a factorized fit
/// charges them on their own (#3283).
const SMOOTHING_WORKSPACES: usize = 8;

/// Whether every square matrix of the dense covariance bundle fits, and the
/// memory held for this fit's inference. Where it does not fit, standard errors
/// are solved column by column, and what is held is the Hessian surfaces and
/// factors alone, if even they were admitted.
///
/// The whole peak is charged at once: matrices that fit one at a time may not fit
/// together. Ten can survive into the fit, six are factorization and product
/// workspaces, and four belong to a truncated covariance assembled as a sum of
/// Grams (#2705, #2724).
pub(super) fn reserve_inference_memory(p: usize) -> (bool, Option<MemoryReservation>) {
    const DENSE_BUNDLE: usize = 10 + 6 + 4 + SMOOTHING_WORKSPACES;
    // Two PIRLS Hessians, the reparameterization and its copy, the factor, the
    // exported precision and the transformed penalty.
    const FACTORIZED_STATE: usize = 7;
    let policy = ResourcePolicy::for_problem(ProblemHints::default());
    if !policy.material_policy().allow_operator_materialization {
        return (false, None);
    }
    let reserve = |copies, label| {
        MemoryGovernor::global()
            .try_reserve_dense_f64_copies(p, p, copies, label)
            .inspect_err(|error| log::debug!("{label} not reserved: {error}"))
            .ok()
    };
    match reserve(DENSE_BUNDLE, "standard GAM dense covariance/influence bundle") {
        Some(bundle) => (true, Some(bundle)),
        None => (
            false,
            reserve(FACTORIZED_STATE, "standard GAM factorized inference state"),
        ),
    }
}

/// The accepted fit at `ρ̂`, as every inference stage reads it.
pub(super) struct AcceptedFit<'a, 'data> {
    pub(super) state: &'a RemlState<'data>,
    pub(super) conditioning: &'a ParametricColumnConditioning,
    pub(super) outer: &'a OuterResult,
    pub(super) rho: &'a Array1<f64>,
    pub(super) lambdas: &'a Array1<f64>,
    pub(super) pirls: &'a PirlsResult,
    /// `H` in the conditioned original basis.
    pub(super) hessian: &'a Array2<f64>,
    /// The ρ coordinates the outer certificate holds at a rail.
    pub(super) railed: &'a [usize],
}

/// The factors of the accepted Hessian and the degrees of freedom read off them.
pub(super) struct ModeFactors<'h> {
    pub(super) transformed: InferenceHessianFactor,
    /// Where the dense bundle fits, one factor of the original-basis Hessian
    /// serves the block traces, `H⁻¹`, `F` and `Ve`.
    original: Option<OriginalBasisHessianFactor<'h>>,
    face: Option<ActiveFace>,
    pub(super) edf: EdfBundle,
}

impl<'h> ModeFactors<'h> {
    pub(super) fn at(
        fit: &AcceptedFit<'h, '_>,
        observations: usize,
        dense: bool,
    ) -> Result<Self, EstimationError> {
        let pirls = fit.pirls;
        let h = &pirls.stabilizedhessian_transformed;
        let p = h.nrows();
        let joint_root = &pirls.reparam_result.e_transformed;
        let transformed = InferenceHessianFactor::new(h, observations, joint_root.nrows())?;
        let penalties = applied_penalties(pirls)?;
        // `tr_k ≤ rank_k` needs `H ⪰ λ_k S̃_k` (#2901). Nonnegative working weights
        // and no Firth term give it for every block. An observed-information
        // weight can be negative and the Firth curvature has no sign, so each
        // block is then certified from the inertia of `H − λ_k S̃_k`.
        let structural = !fit.state.config.firth_bias_reduction
            && pirls
                .finalweights
                .iter()
                .all(|weight| weight.is_finite() && *weight >= 0.0);
        let qs = &pirls.reparam_result.qs;
        let original = if dense {
            Some(
                OriginalBasisHessianFactor::new(
                    fit.hessian,
                    Some(&transformed),
                    qs,
                    "posterior covariance",
                )
                .map_err(uncertified)?,
            )
        } else {
            None
        };
        let face = ActiveFace::at_mode(pirls, observations)?;
        let edf = if let Some(face) = &face {
            face.edf_bundle(&penalties, joint_root, fit.lambdas, structural)?
        } else {
            let rank_bounds = penalties
                .iter()
                .zip(fit.lambdas)
                .map(|(penalty, &lambda)| {
                    if structural {
                        return Ok(EdfRankBound::Certified(EdfRankCertificate::Structural));
                    }
                    let block = penalty.root.t().dot(&penalty.root) * lambda;
                    let start = penalty.col_range.start;
                    let governor = MemoryGovernor::global();
                    match h {
                        SymmetricMatrix::Dense(h) => {
                            numerical_rank_bound(h.view(), block.view(), start, governor)
                        }
                        SymmetricMatrix::Sparse(h) => {
                            sparse_numerical_rank_bound(h, block.view(), start, governor)
                        }
                    }
                })
                .collect::<Result<Vec<_>, EstimationError>>()?;
            // `S̃_k = R_k·R_kᵀ` with `R_k` in the transformed basis.
            let roots = penalties.iter().map(|penalty| {
                let mut root = Array2::<f64>::zeros((p, penalty.rank()));
                root.slice_mut(s![penalty.col_range.clone(), ..])
                    .assign(&penalty.root.t());
                root
            });
            // `p − Σ tr_k` must equal the trace of `F`, so where `F` is formed the
            // traces come from its own factor.
            let (traces, bands) = match &original {
                Some(factor) => penalty_block_traces(
                    roots.map(|root| qs.dot(&root)),
                    fit.lambdas,
                    fit.hessian.iter().fold(0.0_f64, |acc, value| acc.max(value.abs())),
                    factor
                        .inverse_one_norm_estimate(fit.hessian.nrows())
                        .map_err(uncertified)?,
                    |root| {
                        let solution = factor.solve_matrix(root).map_err(uncertified)?;
                        let solved = factor.solved_rhs(root);
                        let residual = fit.hessian.dot(&solution) - &solved;
                        Ok((solution, solved, residual))
                    },
                )?,
                None => transformed.penalty_block_traces(h, roots, fit.lambdas)?,
            };
            let ranks: Vec<usize> = penalties.iter().map(|penalty| penalty.rank()).collect();
            let nullity = p.saturating_sub(joint_root.nrows()) as f64;
            let (coefficients, nullity) = transformed.edf_dimensions(p, nullity);
            // A rotation by `Qs` keeps the spectrum of `H − λ_k S̃_k`, so the rank
            // bounds hold in either basis.
            penalized_edf_bundle_within_bands(
                &traces,
                &bands,
                &rank_bounds,
                &ranks,
                coefficients,
                nullity,
            )?
        };
        Ok(Self {
            transformed,
            original,
            face,
            edf,
        })
    }

    /// The mode's answer to a right-hand side of its normal equations: `H⁻¹`, or
    /// the active face's inverse where constraints bind.
    fn influence_solve(
        &self,
        factor: &OriginalBasisHessianFactor<'_>,
        qs: &Array2<f64>,
        rhs: &Array2<f64>,
        label: &str,
    ) -> Result<Array2<f64>, EstimationError> {
        match &self.face {
            Some(face) => Ok(qs.dot(&face.solve(&qs.t().dot(rhs), label)?)),
            None => factor
                .solve_matrix(rhs)
                .map_err(|error| failed(format!("{label} did not certify: {error}"))),
        }
    }
}

fn uncertified(error: gam_linalg::utils::CertifiedSymmetricSolveError) -> EstimationError {
    failed(format!(
        "posterior covariance requires an exact SPD Hessian factorization: {error}"
    ))
}

/// The penalties `H` carries, `S̃_k = Π S_k Π` (#2454, #2901). The raw rotated
/// roots leak onto the structural null coordinates, which moved the EDF of
/// `y ~ s(x) + s(x, g, bs='fs')` from 9.309 to 7.322.
fn applied_penalties(pirls: &PirlsResult) -> Result<Vec<CanonicalPenalty>, EstimationError> {
    pirls.reparam_result.applied_penalties().map_err(|error| {
        EstimationError::LayoutError(format!(
            "projecting the penalties onto the reparameterization's penalized subspace failed: \
             {error}"
        ))
    })
}

/// The dispersion of the accepted fit and the scale its covariances carry.
pub(super) struct FittedDispersion {
    pub(super) response: Dispersion,
    /// `s` of `Vb = s·H⁻¹`, `H = XᵀWX + S_λ`. It restores only what `W` leaves
    /// out: a profiled Gaussian keeps `W` scale-free and takes `σ̂²`, and every
    /// other family folds its dispersion into `W` and takes one (#679).
    pub(super) covariance_scale: f64,
    /// `σ̂² = 0`: the fit reproduces its response, and has no density there.
    pub(super) is_zero: bool,
}

impl FittedDispersion {
    /// `σ̂² = RSS/df` for a profiled Gaussian, else the likelihood's own.
    pub(super) fn of(
        likelihood: &GlmLikelihoodSpec,
        weighted_rss: f64,
        residual_df: f64,
    ) -> Result<Self, EstimationError> {
        let scale = likelihood
            .resolved_scale()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        let profiled = matches!(scale, gam_problem::ResolvedLikelihoodScale::ProfiledGaussian);
        let deviation = if profiled {
            let variance = weighted_rss / residual_df;
            if !(residual_df > 0.0 && variance.is_finite() && variance >= 0.0) {
                crate::bail_invalid_estim!(
                    "profiled Gaussian variance needs a finite residual sum of squares and \
                     positive residual degrees of freedom, got {weighted_rss:?}/{residual_df:?}"
                );
            }
            Some(variance.sqrt())
        } else {
            None
        };
        let response = dispersion_from_likelihood(likelihood, deviation)?;
        let deviation = response.phi().sqrt();
        let covariance_scale = likelihood
            .coefficient_covariance_scale(deviation * deviation)
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        let is_zero = profiled && response.is_zero_estimate();
        if !covariance_scale.is_finite() || (covariance_scale > 0.0) == is_zero {
            crate::bail_invalid_estim!(
                "coefficient covariance scale {covariance_scale:?} is inconsistent with \
                 dispersion {response:?}"
            );
        }
        Ok(Self {
            response,
            covariance_scale,
            is_zero,
        })
    }
}

/// The truncated Laplace posterior of a fit under inequality constraints.
///
/// Its moments are taken in the transformed PIRLS frame, where the factor, the
/// rows, the score and the mode are aligned, and lifted through `Qs` together.
/// They take one solve a row, not a dense inverse.
pub(super) fn constrained_posterior(
    pirls: &PirlsResult,
    factor: &InferenceHessianFactor,
    covariance_scale: f64,
    constraints: &pirls::LinearInequalityConstraints,
) -> Result<ConstrainedPosteriorGeometry, EstimationError> {
    let transformed = pirls.linear_constraints_transformed.as_ref().ok_or_else(|| {
        failed(
            "fit accepted linear inequalities but PIRLS did not export their transformed geometry"
                .to_string(),
        )
    })?;
    let h = &pirls.stabilizedhessian_transformed;
    let sigma_at = factor.certified_solve(
        h,
        &transformed.a.t().to_owned(),
        "constrained posterior normal geometry",
    )? * covariance_scale;
    // The score and `H` share the solver's scale, so `H⁻¹g` carries no `φ`.
    let center = pirls.beta_transformed.as_ref()
        - &factor.certified_vector_solve(
            h,
            &pirls.penalized_gradient_transformed,
            "constrained posterior unconstrained centre",
        )?;
    let mut correction = crate::constrained_posterior::constrained_posterior_correction(
        sigma_at.view(),
        &center,
        transformed,
    )
    .map_err(|reason| failed(format!("constrained posterior moments failed: {reason}")))?;
    let qs = &pirls.reparam_result.qs;
    if let Some(correction) = correction.as_mut() {
        correction.lift = qs.dot(&correction.lift);
    }
    Ok(ConstrainedPosteriorGeometry::with_moments(
        constraints.clone(),
        qs.dot(pirls.beta_transformed.as_ref()),
        qs.dot(&center),
        correction,
    ))
}

/// The coefficient covariances and the smoothing correction of one fit.
#[derive(Default)]
pub(super) struct CoefficientCovariance {
    /// `Vb = s·H⁻¹`, truncated to the feasible set under constraints.
    pub(super) conditional: Option<Array2<f64>>,
    /// `Vp = Vb + J·V_ρ·Jᵀ`, or the mixture of truncated laws over ρ.
    pub(super) corrected: Option<Array2<f64>>,
    pub(super) frequentist: Option<Array2<f64>>,
    pub(super) influence: Option<Array2<f64>>,
    pub(super) weighted_gram: Option<Array2<f64>>,
    /// The conditional standard errors of a fit that forms no covariance.
    pub(super) standard_errors: Option<Array1<f64>>,
    pub(super) correction: Option<Array2<f64>>,
    pub(super) correction_method: Option<SmoothingCorrectionMethod>,
    pub(super) factorized_correction: Option<FactorizedSmoothingCorrection>,
    pub(super) correction_absence: Option<SmoothingCorrectionAbsence>,
    pub(super) rho_covariance: Option<Array2<f64>>,
}

impl CoefficientCovariance {
    pub(super) fn of(
        fit: &AcceptedFit<'_, '_>,
        factors: &ModeFactors<'_>,
        dispersion: &FittedDispersion,
        posterior: Option<&mut ConstrainedPosteriorGeometry>,
    ) -> Result<Self, EstimationError> {
        let mut covariance = Self::default();
        if let Some(factor) = &factors.original {
            covariance.form_conditional(fit, factors, factor, dispersion, posterior.as_deref())?;
            let correction = covariance.smoothing_correction(fit)?;
            covariance.correction = correction.as_ref().map(smoothing_correction_gram);
            covariance.form_corrected(fit, dispersion, posterior)?;
            return Ok(covariance);
        }
        let workspace = MemoryGovernor::global().try_reserve_dense_f64_copies(
            fit.hessian.nrows(),
            fit.hessian.nrows(),
            SMOOTHING_WORKSPACES,
            "factorized-branch first-order smoothing correction workspace",
        );
        let correction = match workspace {
            Ok(_held) => covariance.smoothing_correction(fit)?,
            Err(error) => {
                covariance.correction_absence = (!fit.rho.is_empty()).then(|| {
                    SmoothingCorrectionAbsence::CorrectionWorkspaceRefused {
                        detail: error.to_string(),
                    }
                });
                None
            }
        };
        covariance.solve_standard_errors(fit, factors, dispersion, posterior, correction)?;
        Ok(covariance)
    }

    /// `Vb`, and `F`, `Ve` and `XᵀWX` beside it.
    ///
    /// `H⁻¹` is formed because it is the estimand. `F` and `Ve` are solved for:
    /// a product with `H⁻¹` carries `cond(H)` times its backward error, which put
    /// `H·F` 3.9% away from `XᵀWX` at `cond(H) = 2.1e8` (#2668).
    fn form_conditional(
        &mut self,
        fit: &AcceptedFit<'_, '_>,
        factors: &ModeFactors<'_>,
        factor: &OriginalBasisHessianFactor<'_>,
        dispersion: &FittedDispersion,
        posterior: Option<&ConstrainedPosteriorGeometry>,
    ) -> Result<(), EstimationError> {
        let scale = dispersion.covariance_scale;
        let mut conditional = scaled_covariance(factor.inverse().map_err(uncertified)?, scale);
        let truncation = posterior
            .map(ConstrainedPosteriorGeometry::correction)
            .transpose()
            .map_err(failed)?
            .flatten();
        if let (Some(truncation), Some(posterior)) = (truncation, posterior) {
            // As a sum of Grams, so a pinned coordinate's variance is a sum of
            // squares and not a cancellation (#2705).
            conditional = truncation
                .truncated_covariance_psd(&conditional, &posterior.constraints)
                .map_err(|reason| {
                    failed(format!(
                        "constrained posterior covariance could not be assembled in its \
                         positive-semidefinite form: {reason}"
                    ))
                })?;
        }
        // `H` is positive definite, so a zero variance is a defect, unless the
        // dispersion is zero or a constraint removed the coordinate's variance.
        for (index, &variance) in conditional.diag().iter().enumerate() {
            let valid = if dispersion.is_zero {
                variance == 0.0
            } else {
                variance.is_finite() && (variance > 0.0 || truncation.is_some() && variance == 0.0)
            };
            if !valid {
                return Err(failed(format!(
                    "posterior covariance diagonal {index} is not positive and representable: \
                     {variance:?}"
                )));
            }
        }
        self.conditional = Some(conditional);

        // `S(λ)` from the penalties `H` carries, through the congruence that
        // carried `H` (gam#1027).
        let qs = &fit.pirls.reparam_result.qs;
        let mut penalty = Array2::<f64>::zeros((qs.ncols(), qs.ncols()));
        for (block, &lambda) in applied_penalties(fit.pirls)?.iter().zip(fit.lambdas) {
            let range = block.col_range.clone();
            penalty
                .slice_mut(s![range.clone(), range])
                .scaled_add(lambda, &block.local_ref());
        }
        let mut gram = fit.hessian - &qs.dot(&penalty).dot(&qs.t());
        gam_linalg::matrix::symmetrize_in_place(&mut gram);
        // `F = H⁻¹XᵀWX` is not symmetric and must stay so: `Ve = φ·H⁻¹Fᵀ` and the
        // reference degrees of freedom `tr(F²)` read it (gam#1027).
        let influence =
            factors.influence_solve(factor, qs, &gram, "influence matrix solve H·F = X'WX")?;
        let mut frequentist = factors.influence_solve(
            factor,
            qs,
            &influence.t().to_owned(),
            "frequentist covariance solve H·Ve/φ = Fᵀ",
        )? * scale;
        gam_linalg::matrix::symmetrize_in_place(&mut frequentist);
        self.weighted_gram = Some(gram);
        self.influence = Some(influence);
        self.frequentist = Some(frequentist);
        Ok(())
    }

    /// The square root `B` (`p × r`) of `J·V_ρ·Jᵀ` (Wood, Pya and Säfken 2016).
    fn smoothing_correction(
        &mut self,
        fit: &AcceptedFit<'_, '_>,
    ) -> Result<Option<Array2<f64>>, EstimationError> {
        let outer = fit.outer;
        let certificate = outer.criterion_certificate.as_ref();
        // The correction judges the same ρ-Hessian at the same point as the
        // certificate, so it is given the resolution the certificate used
        // (#2428, #2612, #2748, #1561).
        let contradicted = certificate
            .filter(|held| held.curvature.withdrawn_by_criterion())
            .and_then(|held| {
                certificate_contradicted_curvature_error(
                    Some(held),
                    outer.final_hessian.as_ref(),
                    fit.state.criterion_invariant_directions(fit.rho).as_ref(),
                )
            });
        let measured_error: Vec<MeasuredHessianError> = [
            (
                "outer-certificate curvature-verdict shift",
                certificate_curvature_verdict_resolution(certificate),
            ),
            (
                "criterion-contradicted negative curvature of the certificate's rho-Hessian",
                contradicted,
            ),
        ]
        .into_iter()
        .filter_map(|(source, value)| Some(MeasuredHessianError::new(source, value?)))
        .collect();
        let no_gradient = Array1::<f64>::zeros(0);
        let outcome = fit.state.compute_smoothing_correction_outcome(
            fit.rho,
            fit.lambdas,
            fit.pirls,
            outer.final_gradient().unwrap_or(&no_gradient),
            outer.final_hessian.as_ref(),
            &measured_error,
            // `∂β̂/∂ρ_k = 0` at a rail, so those axes carry no variance.
            fit.railed,
        );
        if let SmoothingCorrectionOutcome::Unavailable { reason, .. } = &outcome {
            if unavailable_correction_refuses_fit(reason) {
                crate::bail_invalid_estim!(
                    "exact smoothing-corrected covariance unavailable: {reason:?}"
                );
            }
            // The criterion declares no ρ-Hessian, so nothing is missing
            // (gam#3234).
            return Ok(None);
        }
        self.rho_covariance = outcome.rho_covariance().cloned();
        let (factor, method) = outcome.into_correction_with_method();
        self.correction_method = method;
        Ok(factor)
    }

    /// `Vp` where `Vb` is a matrix.
    ///
    /// `J` and `V_ρ` already carry the response's units, so `J·V_ρ·Jᵀ` is on the
    /// variance scale as `Vb` is and takes no `φ` (#582).
    ///
    /// Under constraints β given ρ is a truncated law, so its marginal is the
    /// mixture of those laws over ρ (gam#3229), neither the truncated `Vb` plus
    /// the correction, whose variances can be negative (#2705), nor a truncation
    /// of the sum. Where that mixture cannot be formed the fit says so.
    fn form_corrected(
        &mut self,
        fit: &AcceptedFit<'_, '_>,
        dispersion: &FittedDispersion,
        posterior: Option<&mut ConstrainedPosteriorGeometry>,
    ) -> Result<(), EstimationError> {
        let (Some(conditional), Some(correction)) = (&self.conditional, &self.correction) else {
            return Ok(());
        };
        let corrected = if let Some(geometry) = posterior {
            let mixture = standard_route_smoothing_mixture(
                geometry,
                fit.hessian,
                dispersion.covariance_scale,
                fit.pirls,
                fit.lambdas,
                self.rho_covariance.as_ref(),
                true,
            )?;
            match mixture.and_then(dense_mixture_with_covariance) {
                Ok((mixture, covariance)) => {
                    geometry.set_smoothing_mixture(mixture).map_err(failed)?;
                    covariance
                }
                Err(detail) => {
                    self.correction_absence = Some(
                        SmoothingCorrectionAbsence::ConstrainedTruncationRefused { detail },
                    );
                    return Ok(());
                }
            }
        } else {
            let mut corrected = conditional + correction;
            gam_linalg::matrix::symmetrize_in_place(&mut corrected);
            corrected
        };
        se_from_covariance(&corrected).map_err(|error| {
            failed(format!(
                "corrected coefficient covariance is not a valid standard-error source: {error}"
            ))
        })?;
        self.corrected = Some(corrected);
        Ok(())
    }

    /// Both sets of standard errors where no covariance is formed: the diagonal
    /// of `M·Qs·H_t⁻¹·Qsᵀ·Mᵀ`, one solve a published coefficient (#2960), and
    /// the correction's `B` beside it (#3283).
    fn solve_standard_errors(
        &mut self,
        fit: &AcceptedFit<'_, '_>,
        factors: &ModeFactors<'_>,
        dispersion: &FittedDispersion,
        posterior: Option<&mut ConstrainedPosteriorGeometry>,
        correction: Option<Array2<f64>>,
    ) -> Result<(), EstimationError> {
        let qs = &fit.pirls.reparam_result.qs;
        let scale = dispersion.covariance_scale;
        // A chunk holds its right-hand side and its solution at once.
        let chunk = gam_runtime::resource::rows_for_target_bytes(
            ResourcePolicy::for_problem(ProblemHints::default())
                .row_chunk_target_bytes
                .min(MemoryGovernor::global().remaining_bytes()),
            qs.ncols().saturating_mul(2),
        );
        let inverse_diagonal =
            factorized_published_inverse_diagonal(fit.conditioning, qs, chunk, |rhs, rows| {
                factors.transformed.certified_solve(
                    &fit.pirls.stabilizedhessian_transformed,
                    rhs,
                    &format!(
                        "factorized coefficient standard errors at rows {}..{}",
                        rows.start, rows.end
                    ),
                )
            })?;
        let truncation = posterior
            .as_deref()
            .map(ConstrainedPosteriorGeometry::correction)
            .transpose()
            .map_err(failed)?
            .flatten();
        self.standard_errors = Some(factorized_standard_errors(
            fit.conditioning,
            &inverse_diagonal,
            scale,
            None,
            truncation,
            dispersion.is_zero,
        )?);
        let Some(factor) = correction else {
            return Ok(());
        };
        let standard_errors = if let Some(geometry) = posterior {
            let mixture = standard_route_smoothing_mixture(
                geometry,
                fit.hessian,
                scale,
                fit.pirls,
                fit.lambdas,
                self.rho_covariance.as_ref(),
                false,
            )?;
            let published = match mixture {
                Ok(mixture) => factorized_mixture_standard_errors(
                    &mixture,
                    geometry,
                    fit.hessian,
                    fit.conditioning,
                    qs,
                    chunk,
                )?
                .map(|standard_errors| (mixture, standard_errors)),
                Err(detail) => Err(detail),
            };
            match published {
                Ok((mixture, standard_errors)) => {
                    geometry.set_smoothing_mixture(mixture).map_err(failed)?;
                    standard_errors
                }
                Err(detail) => {
                    self.correction_method = None;
                    self.correction_absence = Some(
                        SmoothingCorrectionAbsence::ConstrainedTruncationRefused { detail },
                    );
                    return Ok(());
                }
            }
        } else {
            factorized_standard_errors(
                fit.conditioning,
                &inverse_diagonal,
                scale,
                Some(&factor),
                None,
                false,
            )?
        };
        self.factorized_correction = Some(FactorizedSmoothingCorrection {
            factor,
            standard_errors,
        });
        Ok(())
    }
}

/// The resolution the outer certificate's curvature verdict was decided at,
/// when that verdict admitted the point (#2748, #1561).
///
/// The certificate's definiteness tests add a shift before they factor: the
/// larger of the measured `‖δH‖₂` and `√ε·max(max|H_ii|, 1)`. A `psd = true`
/// verdict and a `psd = false` verdict cleared by the gradient-residue floor
/// therefore both admit every direction inside that shift. The smoothing
/// correction re-judges the same ρ-Hessian at the same point and has to judge
/// it at the standard the verdict was taken at, or the fit dies between two
/// layers that disagree only about resolution. Only a floor that cleared
/// publishes its shift: a refusal admits nothing, and unmeasured curvature has
/// no verdict to honour.
pub(crate) fn certificate_curvature_verdict_resolution(
    certificate: Option<&OuterCriterionCertificate>,
) -> Option<f64> {
    certificate
        .filter(|certificate| {
            matches!(
                certificate.curvature,
                crate::rho_optimizer::CurvatureEvidence::Measured { .. }
            )
        })
        .and_then(|certificate| certificate.curvature_floor)
        .filter(|clearance| clearance.cleared)
        .map(|clearance| clearance.decided_at_resolution)
        .filter(|value| value.is_finite() && *value > 0.0)
}

/// The measured error of a ρ-Hessian whose negative direction the criterion
/// contradicted (#2612, #1561).
///
/// Standard REML certifies on stationarity. A measured negative direction the
/// gradient floor does not clear is adjudicated against the criterion: the
/// escape steps `ρ ± αv` along the judged block's most negative eigenvector,
/// from one e-fold down to the step at which `½|λ_min|α²` reaches the
/// criterion's resolution. When the objective never falls, the verdict is
/// withdrawn as `CriterionContradicted` together with its floor clearance, and
/// the point ships. Along `v` the matrix predicted a decrease the criterion does
/// not have, so the matrix is wrong there by at least `|λ_min|`. That is a
/// MEASURED lower bound on `‖δH‖₂`, the currency the smoothing correction's
/// definiteness gate spends.
///
/// `hessian` is the matrix the certificate judged and `invariance` the
/// criterion's exact invariance at the same ρ. The block is taken by the owners
/// the adjudication used, off the certificate's railed face. A verdict withdrawn
/// as `CriterionUnresolvable` (#3036) publishes the same `|λ_min|`: its claim
/// predicts no decrease the criterion resolves at any step the adjudication may
/// take, so the matrix is unconfirmed along `v` by that much. Every other
/// verdict publishes nothing here.
pub(crate) fn certificate_contradicted_curvature_error(
    certificate: Option<&OuterCriterionCertificate>,
    hessian: Option<&Array2<f64>>,
    invariance: Option<&Array2<f64>>,
) -> Option<f64> {
    let certificate =
        certificate.filter(|certificate| certificate.curvature.withdrawn_by_criterion())?;
    let hessian = hessian?;
    let n = hessian.nrows();
    if n == 0 || hessian.ncols() != n || hessian.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let railed: Vec<usize> = certificate
        .railed_facts
        .iter()
        .map(|fact| fact.index)
        .collect();
    let deflate = invariance.filter(|basis| basis.nrows() == n && basis.ncols() > 0);
    let judged = crate::penalty_invariance::judged_subspace_basis(n, &railed, deflate)?;
    let block = crate::penalty_invariance::compress_to_judged_subspace(hessian, &judged);
    let (eigenvalues, _) = block.eigh(faer::Side::Lower).ok()?;
    let lambda_min = eigenvalues
        .iter()
        .fold(f64::INFINITY, |smallest, value| smallest.min(*value));
    (lambda_min.is_finite() && lambda_min < 0.0).then_some(-lambda_min)
}

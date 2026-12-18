//! What a fit reports beyond its mode: degrees of freedom, dispersion, the
//! constrained posterior, the coefficient covariances and the smoothing
//! correction.

use super::averaged_law::{AveragedLaw, averaged_law};
use super::inference_factor::{OriginalBasisHessianFactor, penalty_block_traces};
use super::*;
use crate::constrained_posterior::{
    ConstrainedPosteriorGeometry, ShapedCurves, constrained_posterior_correction,
};
use crate::estimate::active_face::ActiveFace;
use crate::estimate::penalty::{
    factorized_published_inverse_diagonal, factorized_standard_errors, scaled_covariance,
};
use crate::estimate::smoothing_correction::{
    data_curvature, eigenpair_residual_bounds, first_order_correction, smoothing_correction_gram,
    with_parabola,
};
use crate::model_types::{
    CovarianceRoots, FactorizedSmoothingCorrection, OuterCriterionCertificate,
    SmoothingCorrectionAbsence, SmoothingCorrectionMethod, SmoothingFactors,
};
use crate::rho_optimizer::OuterResult;
use crate::strength_average::{AveragedCorrection, Walls, root_of_the_sum};
use gam_linalg::curvature_resolution::MeasuredHessianError;
use gam_linalg::faer_ndarray::{fast_ab, fast_abt, fast_ata, fast_atb, inverse_of_upper};
use gam_linalg::matrix::SymmetricMatrix;
use gam_problem::dispersion_cov::se_from_covariance;
use gam_runtime::resource::{MemoryGovernor, MemoryReservation, ResourcePolicy};

fn failed(reason: String) -> EstimationError {
    EstimationError::RemlOptimizationFailed(reason)
}

/// The square matrices the first-order smoothing correction's assembly holds
/// live, which the dense bundle charges inside its own peak.
const SMOOTHING_WORKSPACES: usize = 8;

/// The square matrices alive in the average over the strengths of a fit without a
/// dense covariance (#3283): the Gram matrix, the penalties, `M` with its solutions and `B`, and for
/// one strength its Hessian, the factor and the directions.
const AVERAGE_WORKSPACES: usize = 13;

/// `H + M·Mᵀ`, its factor and the product it is assembled from. The averaged
/// standard errors are solved with them.
const NARROWED_HESSIAN: usize = 3;

/// Whether every square matrix of the dense covariance bundle fits, and the
/// memory held for this fit's inference. Where it does not fit, standard errors
/// are solved column by column, and what is held is the Hessian surfaces and
/// factors alone, if even they were admitted.
///
/// The whole peak is charged at once: matrices that fit one at a time may not fit
/// together. Twelve can survive into the fit, six are factorization and product
/// workspaces, and four belong to a truncated covariance assembled as a sum of
/// Grams (#2705, #2724).
pub(super) fn reserve_inference_memory(p: usize) -> (bool, Option<MemoryReservation>) {
    const DENSE_BUNDLE: usize = 12 + 6 + 4 + SMOOTHING_WORKSPACES;
    // Two PIRLS Hessians, the reparameterization and its copy, the factor, the
    // exported precision and the transformed penalty.
    const FACTORIZED_STATE: usize = 7;
    let policy = ResourcePolicy::default_library();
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
#[derive(Clone, Copy)]
pub(super) struct AcceptedFit<'a, 'data> {
    pub(super) state: &'a RemlState<'data>,
    pub(super) config: &'a RemlConfig,
    pub(super) conditioning: &'a ParametricColumnConditioning,
    pub(super) outer: &'a OuterResult,
    pub(super) rho: &'a Array1<f64>,
    pub(super) lambdas: &'a Array1<f64>,
    /// The fit whose score and Hessian give the reported Gaussian.
    pub(super) pirls: &'a PirlsResult,
    /// The fit at `ρ̂` without the inequality constraints. Its coefficients follow `ρ` smoothly.
    pub(super) free: &'a PirlsResult,
    /// Where the constraints move the centre of that Gaussian, if there are any.
    pub(super) nearest: Option<&'a NearestFeasible>,
    /// `H` in the conditioned original basis.
    pub(super) hessian: &'a Array2<f64>,
    /// The ρ coordinates the outer certificate holds at a rail.
    pub(super) railed: &'a [usize],
}

/// The feasible point nearest to `β − H⁻¹g`, with `g` the penalized score of a fit at its
/// `β` and `H` its penalized Hessian the metric. It is the mode of a fit that solved under
/// the constraints.
pub(super) struct NearestFeasible {
    /// In the conditioned original basis.
    pub(super) mode: Array1<f64>,
    /// The constraint rows that hold it, each of norm one, in the transformed basis.
    active: Array2<f64>,
}

impl NearestFeasible {
    /// `hessian` is `H` in the conditioned original basis, as the constraints are.
    pub(super) fn to(
        fit: &PirlsResult,
        hessian: &Array2<f64>,
        constraints: &pirls::LinearInequalityConstraints,
    ) -> Result<Self, EstimationError> {
        let qs = &fit.reparam_result.qs;
        let units = coefficient_units(fit, hessian);
        let scaled = Array2::from_shape_fn(hessian.dim(), |(row, column)| {
            units[row] * hessian[[row, column]] * units[column]
        });
        let start: &Array1<f64> = fit.beta_transformed.as_ref();
        let start = qs.dot(start) / &units;
        let gradient = qs.dot(&fit.penalized_gradient_transformed) * &units;
        let (mode, rows) = crate::active_set::solve_quadratic_with_linear_constraints(
            &scaled,
            &(scaled.dot(&start) - gradient),
            &start,
            &pirls::LinearInequalityConstraints::new(&constraints.a * &units, constraints.b.clone())
                .map_err(EstimationError::InvalidInput)?,
            None,
        )?;
        let mut active = constraints.a.select(Axis(0), &rows).dot(qs);
        for mut row in active.rows_mut() {
            let norm = row.dot(&row).sqrt();
            row /= norm;
        }
        Ok(Self { mode: mode * units, active })
    }
}

/// The change of each coefficient that moves the linear predictor by a root mean square of one,
/// and at most one. The solver's tolerance is absolute, and the coefficient of a base-pair
/// position may lie many standard errors from its bound at a distance of 1e-9.
fn coefficient_units(fit: &PirlsResult, hessian: &Array2<f64>) -> Array1<f64> {
    let qs = &fit.reparam_result.qs;
    let penalty = (fast_ab(qs, &fit.reparam_result.s_transformed) * qs).sum_axis(Axis(1));
    let weight = fit.finalweights.sum();
    Array1::from_shape_fn(penalty.len(), |j| {
        ((hessian[[j, j]] - penalty[j]) / weight).max(1.0).sqrt().recip()
    })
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
        let face = match fit.nearest {
            Some(nearest) => crate::active_set::free_basis_of_rows(&nearest.active)?
                .map(|free| ActiveFace::along(free, h, joint_root.nrows(), observations))
                .transpose()?,
            None => None,
        };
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
                    roots.map(|root| fast_ab(qs, &root)),
                    fit.lambdas,
                    fit.hessian.iter().fold(0.0_f64, |acc, value| acc.max(value.abs())),
                    factor
                        .inverse_one_norm_estimate(fit.hessian.nrows())
                        .map_err(uncertified)?,
                    |root| {
                        let solution = factor.solve_matrix(root).map_err(uncertified)?;
                        let solved = factor.solved_rhs(root);
                        let residual = fast_ab(fit.hessian, &solution) - &solved;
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
            Some(face) => Ok(fast_ab(qs, &face.solve(&fast_atb(qs, rhs), label)?)),
            None => factor
                .solve_matrix(rhs)
                .map_err(|error| failed(format!("{label} did not certify: {error}"))),
        }
    }
}

/// `Z` with `Z·Zᵀ = H⁻¹`.
///
/// The rounding of `H` changes the variance of a row by up to `p·ε·‖H‖·‖H⁻¹‖` of itself. Beyond
/// `√ε` the root comes from the rows of the design and of the penalties, whose squares sum to `H`:
/// their condition number is the square root of `H`'s. With a negative weight or a Firth term `H`
/// is no such sum, and an `H` that is singular has no triangle.
pub(super) fn inverse_root(
    fit: &AcceptedFit<'_, '_>,
    factor: &OriginalBasisHessianFactor<'_>,
) -> Result<Array2<f64>, EstimationError> {
    let weights = &fit.pirls.finalweights;
    let p = fit.hessian.nrows();
    let size = fit.hessian.columns().into_iter().map(|column| column.mapv(f64::abs).sum());
    let condition = size.fold(0.0, f64::max) * factor.inverse_one_norm_estimate(p).map_err(uncertified)?;
    if p as f64 * f64::EPSILON * condition <= f64::EPSILON.sqrt()
        || fit.state.config.firth_bias_reduction
        || weights.iter().any(|&weight| !(weight >= 0.0))
        || matches!(factor, OriginalBasisHessianFactor::Identified { .. })
    {
        return Ok(factor.inverse_root());
    }
    let penalties = crate::estimate::reml::applied_canonical_penalties_for(
        &fit.pirls.reparam_result,
        &fit.state.canonical_penalties,
    )?;
    let lambdas = fit.lambdas.to_vec();
    let triangle = crate::estimate::reml::laml_logdet::hessian_triangle(
        fit.state.x(),
        weights.view(),
        &penalties,
        &lambdas,
    )
    .map_err(failed)?;
    if triangle.nrows() < triangle.ncols() || triangle.diag().iter().any(|&pivot| pivot == 0.0) {
        return Ok(factor.inverse_root());
    }
    Ok(inverse_of_upper(&triangle))
}

/// `E` with `EᵀE = Σ_k λ_k S̃_k`, in the conditioned original basis.
fn penalty_rows(fit: &AcceptedFit<'_, '_>) -> Result<Array2<f64>, EstimationError> {
    let penalties = crate::estimate::reml::applied_canonical_penalties_for(
        &fit.pirls.reparam_result,
        &fit.state.canonical_penalties,
    )?;
    let count = penalties.iter().map(|penalty| penalty.root.nrows()).sum();
    let mut rows = Array2::zeros((count, fit.hessian.nrows()));
    let mut start = 0;
    for (penalty, &lambda) in penalties.iter().zip(fit.lambdas) {
        let end = start + penalty.root.nrows();
        let block = s![start..end, penalty.col_range.clone()];
        rows.slice_mut(block).assign(&(&penalty.root * lambda.sqrt()));
        start = end;
    }
    Ok(rows)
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

/// The posterior of a fit under inequality constraints: the Gaussian its score and its
/// Hessian give, conditioned on them, or for `curves` the curves of the shape nearest to it.
///
/// Its moments are taken in the original basis, from one solve a row and no dense
/// inverse. Where the dispersion is zero, the constrained mode is the whole law.
pub(super) fn constrained_posterior(
    fit: &AcceptedFit<'_, '_>,
    nearest: &NearestFeasible,
    factor: &InferenceHessianFactor,
    dispersion: &FittedDispersion,
    constraints: &pirls::LinearInequalityConstraints,
    curves: Option<&ShapedCurves>,
) -> Result<ConstrainedPosteriorGeometry, EstimationError> {
    let pirls = fit.pirls;
    let qs = &pirls.reparam_result.qs;
    let mode = nearest.mode.clone();
    let center = if dispersion.is_zero {
        mode.clone()
    } else {
        // The score and `H` share the solver's scale, so `H⁻¹g` carries no `φ`.
        let gradient = pirls.penalized_gradient_transformed.view().insert_axis(Axis(1));
        let step = factor.certified_solve(
            &pirls.stabilizedhessian_transformed,
            &gradient.to_owned(),
            "constrained posterior unconstrained centre",
        )?;
        qs.dot(&(pirls.beta_transformed.as_ref() - &step.column(0)))
    };
    let correction = match curves.filter(|_| !dispersion.is_zero) {
        None => {
            let normals = constraint_normals(pirls, factor, dispersion, &constraints.a)?;
            constrained_posterior_correction(normals.view(), &center, constraints)
        }
        Some(curves) => {
            let data = data_curvature(fit.state, pirls, fit.lambdas, fit.hessian)?;
            let (rows, law) = curves
                .law(constraints, fit.hessian, &data, &penalty(fit)?, dispersion.covariance_scale)
                .map_err(failed)?;
            let normals = constraint_normals(pirls, factor, dispersion, &rows)?;
            law.correction(&rows, normals.view(), &rows.dot(&center)).map(Some)
        }
    };
    let correction = correction
        .map_err(|reason| failed(format!("constrained posterior moments failed: {reason}")))?;
    Ok(ConstrainedPosteriorGeometry::with_moments(constraints.clone(), mode, center, correction))
}

/// `S(λ)` in the original basis.
fn penalty(fit: &AcceptedFit<'_, '_>) -> Result<Array2<f64>, EstimationError> {
    let mut penalty = Array2::<f64>::zeros(fit.hessian.dim());
    let applied = crate::estimate::reml::applied_canonical_penalties_for(
        &fit.pirls.reparam_result,
        &fit.state.canonical_penalties,
    )?;
    for (block, &strength) in applied.iter().zip(fit.lambdas) {
        let columns = block.col_range.clone();
        penalty.slice_mut(s![columns.clone(), columns]).scaled_add(strength, &block.local);
    }
    Ok(penalty)
}

/// `Vb·Aᵀ` in the original basis, `rows` being `A`.
fn constraint_normals(
    pirls: &PirlsResult,
    factor: &InferenceHessianFactor,
    dispersion: &FittedDispersion,
    rows: &Array2<f64>,
) -> Result<Array2<f64>, EstimationError> {
    let qs = &pirls.reparam_result.qs;
    let solved = factor.certified_solve(
        &pirls.stabilizedhessian_transformed,
        &qs.t().dot(&rows.t()),
        "constrained posterior normal geometry",
    )?;
    Ok(qs.dot(&solved) * dispersion.covariance_scale)
}

/// The coefficient covariances and the smoothing correction of one fit.
#[derive(Default)]
pub(super) struct CoefficientCovariance {
    /// `Vb = s·H⁻¹`, or that of the law the constraints leave of it.
    pub(super) conditional: Option<Array2<f64>>,
    /// `Vp = Vb + C`, truncated to the feasible set under constraints.
    pub(super) corrected: Option<Array2<f64>>,
    /// Of both, where no constraint truncates them.
    pub(super) roots: CovarianceRoots,
    pub(super) frequentist: Option<Array2<f64>>,
    pub(super) influence: Option<Array2<f64>>,
    pub(super) weighted_gram: Option<Array2<f64>>,
    /// The conditional standard errors of a fit that forms no covariance.
    pub(super) standard_errors: Option<Array1<f64>>,
    pub(super) correction: Option<Array2<f64>>,
    /// The average behind the correction, where the likelihood is no parabola.
    pub(super) averaged: Option<AveragedLaw>,
    pub(super) correction_method: Option<SmoothingCorrectionMethod>,
    pub(super) first_order_correction: Option<Array2<f64>>,
    pub(super) factorized_correction: Option<FactorizedSmoothingCorrection>,
    pub(super) correction_absence: Option<SmoothingCorrectionAbsence>,
    pub(super) rho_covariance: Option<Array2<f64>>,
    /// How the coefficients follow the smoothing parameters, up to the sign.
    slopes: Option<Array2<f64>>,
}

impl CoefficientCovariance {
    pub(super) fn of(
        fit: &AcceptedFit<'_, '_>,
        factors: &ModeFactors<'_>,
        dispersion: &FittedDispersion,
        posterior: Option<&ConstrainedPosteriorGeometry>,
    ) -> Result<Self, EstimationError> {
        let mut covariance = Self::default();
        if let Some(factor) = &factors.original {
            let inverse_root = inverse_root(fit, factor)?;
            let untruncated = covariance.form_conditional(
                fit,
                factors,
                factor,
                &inverse_root,
                dispersion,
                posterior,
            )?;
            let correction = covariance.smoothing_correction(fit)?;
            covariance.correction = correction.as_ref().map(smoothing_correction_gram);
            let averaged = covariance.average_over_strengths(
                fit,
                dispersion,
                &inverse_root,
                posterior.zip(untruncated.as_ref()),
            )?;
            if posterior.is_none() {
                let conditional = &inverse_root * dispersion.covariance_scale.sqrt();
                covariance.roots.corrected = averaged.or_else(|| {
                    correction.map(|factor| root_of_the_sum(conditional.clone(), &factor))
                });
                covariance.roots.conditional = Some(conditional);
            }
            let slope = posterior
                .map(|law| law.slope_at_mode(fit.hessian, dispersion.covariance_scale))
                .transpose()
                .map_err(failed)?;
            covariance.form_corrected(posterior.zip(untruncated.as_ref()).zip(slope))?;
            return Ok(covariance);
        }
        let diagonal = covariance.solve_standard_errors(fit, factors, dispersion, posterior)?;
        if fit.rho.is_empty() {
            return Ok(covariance);
        }
        let reserve = |copies| {
            let p = fit.hessian.nrows();
            let label = "factorized-branch smoothing correction workspace";
            MemoryGovernor::global().try_reserve_dense_f64_copies(p, p, copies, label)
        };
        let workspaces = reserve(NARROWED_HESSIAN)
            .and_then(|narrowed| Ok((narrowed, reserve(AVERAGE_WORKSPACES)?)));
        match workspaces {
            Ok((narrowed, average)) => {
                let law = covariance.corrected_law(fit, factors, dispersion, posterior)?;
                drop(average);
                if let Some(law) = law {
                    covariance.solve_corrected_errors(fit, law, posterior, diagonal)?;
                }
                drop(narrowed);
            }
            Err(error) => {
                covariance.correction_absence =
                    Some(SmoothingCorrectionAbsence::CorrectionWorkspaceRefused {
                        detail: error.to_string(),
                    });
            }
        }
        Ok(covariance)
    }

    /// `Vb`, and `F`, `Ve` and `XᵀWX` beside it. Returns `s·H⁻¹` where constraints
    /// truncate `Vb`.
    ///
    /// `H⁻¹` is formed because it is the estimand. `F` comes from its root `Z`: with the rows `E` of the
    /// penalties, `F = I − H⁻¹EᵀE = I − Z·(E·Z)ᵀ·E`, and no direction of `E·Z` is longer than one. The
    /// error grows with the root of `cond(H)`. A product with `H⁻¹` put `H·F` 3.9% away from `XᵀWX` at
    /// `cond(H) = 2.1e8` (#2668), and a solve for it loses every digit of a column that nearly repeats
    /// others.
    fn form_conditional(
        &mut self,
        fit: &AcceptedFit<'_, '_>,
        factors: &ModeFactors<'_>,
        factor: &OriginalBasisHessianFactor<'_>,
        inverse_root: &Array2<f64>,
        dispersion: &FittedDispersion,
        posterior: Option<&ConstrainedPosteriorGeometry>,
    ) -> Result<Option<Array2<f64>>, EstimationError> {
        let scale = dispersion.covariance_scale;
        let mut conditional = scaled_covariance(factor.inverse().map_err(uncertified)?, scale);
        let truncation = posterior
            .map(ConstrainedPosteriorGeometry::correction)
            .transpose()
            .map_err(failed)?
            .flatten();
        let mut untruncated = None;
        if let Some(posterior) = posterior {
            let truncated = posterior.covariance(&conditional).map_err(failed)?;
            untruncated = Some(std::mem::replace(&mut conditional, truncated));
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

        let qs = &fit.pirls.reparam_result.qs;
        let mut gram = data_curvature(fit.state, fit.pirls, fit.lambdas, fit.hessian)?;
        gam_linalg::matrix::symmetrize_in_place(&mut gram);
        // `F = H⁻¹XᵀWX` is not symmetric and must stay so: `Ve = φ·H⁻¹Fᵀ` and the
        // reference degrees of freedom `tr(F²)` read it (gam#1027).
        let whole = factors.face.is_none()
            && !matches!(factor, OriginalBasisHessianFactor::Identified { .. });
        let (influence, frequentist) = if whole {
            let penalty = penalty_rows(fit)?;
            let bent = fast_ab(&penalty, inverse_root);
            let mut influence = -fast_ab(inverse_root, &fast_atb(&bent, &penalty));
            influence.diag_mut().mapv_inplace(|penalized| 1.0 + penalized);
            let frequentist = fast_abt(&fast_ab(&influence, inverse_root), inverse_root);
            (influence, frequentist)
        } else {
            // On a face, and where `H` leaves a direction open, `H⁻¹H` is no identity.
            let influence =
                factors.influence_solve(factor, qs, &gram, "influence matrix solve H·F = X'WX")?;
            let turned = influence.t().to_owned();
            let label = "frequentist covariance solve H·Ve/φ = Fᵀ";
            let frequentist = factors.influence_solve(factor, qs, &turned, label)?;
            (influence, frequentist)
        };
        let mut frequentist = frequentist * scale;
        gam_linalg::matrix::symmetrize_in_place(&mut frequentist);
        self.weighted_gram = Some(gram);
        self.influence = Some(influence);
        self.frequentist = Some(frequentist);
        Ok(untruncated)
    }

    /// The square root `B` (`p × r`) of `J·V_ρ·Jᵀ` (Wood, Pya and Säfken 2016).
    fn smoothing_correction(
        &mut self,
        fit: &AcceptedFit<'_, '_>,
    ) -> Result<Option<Array2<f64>>, EstimationError> {
        if fit.rho.is_empty() {
            return Ok(None);
        }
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
        let correction = first_order_correction(
            fit.state,
            fit.rho,
            fit.lambdas,
            fit.free,
            outer.final_gradient().unwrap_or(&no_gradient),
            outer.final_hessian.as_ref(),
            &measured_error,
            // `∂β̂/∂ρ_k = 0` at a rail, so those axes carry no variance.
            fit.railed,
        )
        .map_err(|reason| {
            EstimationError::InvalidInput(format!(
                "exact smoothing-corrected covariance unavailable: {reason}"
            ))
        })?;
        self.rho_covariance = Some(correction.rho_covariance);
        self.slopes = Some(correction.slopes);
        self.correction_method = Some(SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
            active_rank: correction.factor.ncols(),
            rho_dimension: fit.rho.len(),
        });
        Ok(Some(correction.factor))
    }

    /// Exchanges each smoothing parameter's own part of the correction for the average over it
    /// ([`crate::strength_average`]). A fit without noise has no density to average with and keeps
    /// the first-order correction. `inverse_root` is a `Z` with `Z·Zᵀ = H⁻¹`.
    ///
    /// `constrained` is the conditional posterior and the `s·H⁻¹` it truncates. Where its draws meet
    /// a constraint, the parameters of the constrained coefficients keep their part
    /// ([`ConstrainedPosteriorGeometry::averaged_correction`]).
    ///
    /// Returns a root of the averaged covariance about the coefficients, where no constraint cuts it.
    fn average_over_strengths(
        &mut self,
        fit: &AcceptedFit<'_, '_>,
        dispersion: &FittedDispersion,
        inverse_root: &Array2<f64>,
        constrained: Option<(&ConstrainedPosteriorGeometry, &Array2<f64>)>,
    ) -> Result<Option<Array2<f64>>, EstimationError> {
        let (Some(rho_covariance), Some(slopes), false) =
            (&self.rho_covariance, &self.slopes, dispersion.is_zero)
        else {
            return Ok(None);
        };
        let spec = &fit.config.likelihood.spec;
        let curved = !spec.is_gaussian_identity() && !fit.config.firth_bias_reduction;
        let (correction, method, root) = match (constrained, &self.conditional) {
            (None, Some(conditional)) if curved => {
                let scale = dispersion.covariance_scale;
                let law = averaged_law(fit, scale, inverse_root, rho_covariance, slopes)?;
                let root = law.root_about_the_mode(fit);
                let correction = fast_ata(&root.t()) - conditional;
                (correction, self.averaged.insert(law).method, Some(root))
            }
            _ => {
                let averaged = self.average_at_fit(fit, dispersion, inverse_root, constrained)?;
                let Some(averaged) = averaged else {
                    return Ok(None);
                };
                let root = constrained.is_none().then(|| averaged.covariance_root(inverse_root));
                (averaged.matrix, averaged.method, root)
            }
        };
        self.first_order_correction = self.correction.replace(correction);
        self.correction_method = Some(method);
        Ok(root)
    }

    /// The average with the likelihood's parabola at the fit. It is the likelihood for a Gaussian. A Firth
    /// term keeps the weights of separated rows, and constraints are where the fit meets them.
    fn average_at_fit(
        &self,
        fit: &AcceptedFit<'_, '_>,
        dispersion: &FittedDispersion,
        inverse_root: &Array2<f64>,
        constrained: Option<(&ConstrainedPosteriorGeometry, &Array2<f64>)>,
    ) -> Result<Option<AveragedCorrection>, EstimationError> {
        let (Some(rho_covariance), Some(slopes)) = (&self.rho_covariance, &self.slopes) else {
            return Ok(None);
        };
        let qs = &fit.pirls.reparam_result.qs;
        let gradient = qs.dot(&fit.pirls.penalized_gradient_transformed);
        let step = inverse_root.dot(&inverse_root.t().dot(&gradient));
        let average = |walls: Option<&Walls>| {
            with_parabola(
                fit.state,
                fit.pirls,
                fit.lambdas,
                dispersion.covariance_scale,
                fit.hessian,
                &step,
                walls,
                |quadratic| {
                    quadratic.averaged_correction(inverse_root, rho_covariance, slopes, walls)
                },
            )
            .map_err(|error| error.to_string())
        };
        match constrained {
            Some((posterior, untruncated)) => posterior.averaged_correction(untruncated, average),
            None => average(None),
        }
        .map_err(failed)
    }

    /// `Vp` where `Vb` is a matrix.
    ///
    /// The correction already carries the response's units, so it is on the variance
    /// scale as `Vb` is and takes no `φ` (#582).
    ///
    /// `constrained` is the conditional posterior with its `s·H⁻¹` and the slope at the
    /// mode. Its corrected law is the Gaussian of covariance `s·H⁻¹ + C` and
    /// that slope, truncated once: adding the correction to the truncated `Vb` can
    /// leave a variance negative (#2705).
    fn form_corrected(
        &mut self,
        constrained: Option<((&ConstrainedPosteriorGeometry, &Array2<f64>), Array1<f64>)>,
    ) -> Result<(), EstimationError> {
        let (Some(conditional), Some(correction)) = (&self.conditional, &self.correction) else {
            return Ok(());
        };
        let corrected = if let Some(((posterior, untruncated), slope)) = constrained {
            let law = posterior
                .smoothing_corrected(untruncated, correction, &slope)
                .and_then(|(ambient, law)| law.covariance(&ambient));
            match law {
                Ok(covariance) => covariance,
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

    /// [`Self::average_over_strengths`] where no covariance is formed: the correction as factors
    /// beside the Hessian, first-order where there is nothing to average (#3283).
    fn corrected_law<'f>(
        &mut self,
        fit: &AcceptedFit<'f, '_>,
        factors: &'f ModeFactors<'_>,
        dispersion: &FittedDispersion,
        posterior: Option<&ConstrainedPosteriorGeometry>,
    ) -> Result<Option<CorrectedLaw<'f>>, EstimationError> {
        let Some(first_order) = self.smoothing_correction(fit)? else {
            return Ok(None);
        };
        let scale = dispersion.covariance_scale;
        let law = |smoothing| CorrectedLaw::of(fit, factors, scale, smoothing);
        let (Some(rho_covariance), Some(slopes), false) =
            (&self.rho_covariance, &self.slopes, dispersion.is_zero)
        else {
            return law(SmoothingFactors::first_order(first_order)).map(Some);
        };
        let gradient = fit.pirls.penalized_gradient_transformed.view().insert_axis(Axis(1));
        let step = factors.transformed.certified_solve(
            &fit.pirls.stabilizedhessian_transformed,
            &gradient.to_owned(),
            "the step to the minimum of the penalized deviance",
        )?;
        let step = fit.pirls.reparam_result.qs.dot(&step.column(0));
        let average = |walls: Option<&Walls>| {
            let averaged = with_parabola(
                fit.state,
                fit.pirls,
                fit.lambdas,
                scale,
                fit.hessian,
                &step,
                walls,
                |quadratic| quadratic.averaged_law(rho_covariance, slopes, walls),
            );
            let Some(averaged) = averaged.map_err(|error| error.to_string())? else {
                return Ok(None);
            };
            let method = averaged.method;
            law(averaged.factors(fit.hessian, walls))
                .map(|law| Some((method, law)))
                .map_err(|error| error.to_string())
        };
        let averaged = match posterior {
            Some(posterior) => posterior.averaged(average, |(_, law)| {
                law.applied(&posterior.constraints.a.t().to_owned())
                    .map_err(|error| error.to_string())
            }),
            None => average(None),
        }
        .map_err(failed)?;
        let Some((method, averaged)) = averaged else {
            return law(SmoothingFactors::first_order(first_order)).map(Some);
        };
        self.correction_method = Some(method);
        Ok(Some(averaged))
    }

    /// The conditional standard errors where no covariance is formed, from the diagonal
    /// of `M·Qs·H_t⁻¹·Qsᵀ·Mᵀ`, one solve a published coefficient (#2960). Returns that diagonal.
    fn solve_standard_errors(
        &mut self,
        fit: &AcceptedFit<'_, '_>,
        factors: &ModeFactors<'_>,
        dispersion: &FittedDispersion,
        posterior: Option<&ConstrainedPosteriorGeometry>,
    ) -> Result<Array1<f64>, EstimationError> {
        let diagonal = published_inverse_diagonal(fit, |rhs, label| {
            factors.transformed.certified_solve(
                &fit.pirls.stabilizedhessian_transformed,
                rhs,
                label,
            )
        })?;
        let truncation = posterior
            .map(ConstrainedPosteriorGeometry::correction)
            .transpose()
            .map_err(failed)?
            .flatten();
        self.standard_errors = Some(factorized_standard_errors(
            fit.conditioning,
            &diagonal,
            dispersion.covariance_scale,
            None,
            truncation,
            dispersion.is_zero,
        )?);
        Ok(diagonal)
    }

    /// The standard errors of `law` beside the conditional ones (#3283). `diagonal` is that of
    /// [`Self::solve_standard_errors`].
    fn solve_corrected_errors(
        &mut self,
        fit: &AcceptedFit<'_, '_>,
        law: CorrectedLaw<'_>,
        posterior: Option<&ConstrainedPosteriorGeometry>,
        diagonal: Array1<f64>,
    ) -> Result<(), EstimationError> {
        let truncated = posterior
            .map(|posterior| -> Result<_, EstimationError> {
                let normals = law.applied(&posterior.normal_rows().map_err(failed)?.reversed_axes())?;
                let slope = posterior.slope_at_mode(fit.hessian, law.scale).map_err(failed)?;
                let moved = posterior.unconstrained_center().map_err(failed)? - &posterior.mode;
                let shift =
                    law.smoothing.along(&slope, &moved, law.scale, |rhs| law.narrowed(rhs))?;
                Ok(posterior.under(normals.view(), &shift))
            })
            .transpose()?
            .transpose();
        let truncation = truncated
            .as_ref()
            .map_err(String::clone)
            .and_then(|law| law.as_ref().map_or(Ok(None), |law| law.correction()));
        let truncation = match truncation {
            Ok(truncation) => truncation,
            Err(detail) => {
                self.correction_method = None;
                self.correction_absence =
                    Some(SmoothingCorrectionAbsence::ConstrainedTruncationRefused { detail });
                return Ok(());
            }
        };
        let diagonal = match &law.grown {
            Some(_) => published_inverse_diagonal(fit, |rhs, label| law.solve(rhs, label))?,
            None => diagonal,
        };
        let standard_errors = factorized_standard_errors(
            fit.conditioning,
            &diagonal,
            law.scale * law.smoothing.noise,
            Some(&law.smoothing.spread),
            truncation,
            false,
        )?;
        self.factorized_correction =
            Some(FactorizedSmoothingCorrection { factors: law.smoothing, standard_errors });
        Ok(())
    }
}

/// The Gaussian of covariance `s·noise·(H + M·Mᵀ)⁻¹ + B·Bᵀ`, by its products. The coefficients are
/// those of the conditioned original basis.
struct CorrectedLaw<'f> {
    pirls: &'f PirlsResult,
    conditional: &'f InferenceHessianFactor,
    scale: f64,
    smoothing: SmoothingFactors,
    /// `H + M·Mᵀ` in the transformed basis, where any direction is narrowed.
    grown: Option<(SymmetricMatrix, InferenceHessianFactor)>,
}

impl<'f> CorrectedLaw<'f> {
    fn of(
        fit: &AcceptedFit<'f, '_>,
        factors: &'f ModeFactors<'_>,
        scale: f64,
        smoothing: SmoothingFactors,
    ) -> Result<Self, EstimationError> {
        let pirls = fit.pirls;
        let grown = if smoothing.narrowing.is_empty() {
            None
        } else {
            let turned = fast_atb(&pirls.reparam_result.qs, &smoothing.narrowing);
            let mut grown = pirls.dense_stabilizedhessian_transformed("the averaged covariance")?;
            grown += &fast_ata(&turned.t());
            let grown = SymmetricMatrix::Dense(grown);
            let penalized = pirls.reparam_result.e_transformed.nrows();
            let factor = InferenceHessianFactor::new(&grown, fit.state.x().nrows(), penalized)?;
            Some((grown, factor))
        };
        Ok(Self { pirls, conditional: &factors.transformed, scale, smoothing, grown })
    }

    /// `(H + M·Mᵀ)⁻¹·rhs` in the transformed basis.
    fn solve(&self, rhs: &Array2<f64>, label: &str) -> Result<Array2<f64>, EstimationError> {
        match &self.grown {
            Some((hessian, factor)) => factor.certified_solve(hessian, rhs, label),
            None => {
                self.conditional.certified_solve(&self.pirls.stabilizedhessian_transformed, rhs, label)
            }
        }
    }

    /// The covariance without `B·Bᵀ`, times `rhs`.
    fn narrowed(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, EstimationError> {
        let qs = &self.pirls.reparam_result.qs;
        let solved = self.solve(&qs.t().dot(rhs), "smoothing-corrected posterior geometry")?;
        Ok(qs.dot(&solved) * (self.scale * self.smoothing.noise))
    }

    /// The covariance times `rhs`.
    fn applied(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, EstimationError> {
        let spread = &self.smoothing.spread;
        Ok(self.narrowed(rhs)? + spread.dot(&spread.t().dot(rhs)))
    }
}

/// [`factorized_published_inverse_diagonal`] in chunks that fit into what is left of the memory.
fn published_inverse_diagonal(
    fit: &AcceptedFit<'_, '_>,
    solve: impl Fn(&Array2<f64>, &str) -> Result<Array2<f64>, EstimationError>,
) -> Result<Array1<f64>, EstimationError> {
    let qs = &fit.pirls.reparam_result.qs;
    // A chunk holds its right-hand side and its solution at once.
    let chunk = gam_runtime::resource::rows_for_target_bytes(
        ResourcePolicy::default_library()
            .row_chunk_target_bytes
            .min(MemoryGovernor::global().remaining_bytes()),
        qs.ncols().saturating_mul(2),
    );
    factorized_published_inverse_diagonal(fit.conditioning, qs, chunk, |rhs, rows| {
        let label =
            format!("factorized coefficient standard errors at rows {}..{}", rows.start, rows.end);
        solve(rhs, &label)
    })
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
/// definiteness gate spends. The eigenpair's own residual is added, so that the
/// value is not below the exact `|λ_min|`.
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
    let (eigenvalues, vectors) = block.eigh(faer::Side::Lower).ok()?;
    let residuals = eigenpair_residual_bounds(&block, &eigenvalues, &vectors).ok()?;
    let (&lambda_min, residual) = eigenvalues
        .iter()
        .zip(&residuals)
        .min_by(|left, right| left.0.total_cmp(right.0))?;
    (lambda_min < 0.0).then_some(residual - lambda_min)
}

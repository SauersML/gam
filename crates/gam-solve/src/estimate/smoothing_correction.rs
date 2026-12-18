use super::*;

/// Default inner P-IRLS tolerance floor.
///
/// The inner Newton iteration certifies the coefficient mode against this (scale-aware)
/// tolerance independently of the outer REML tolerance. The outer derivatives read the inner
/// solution as the true mode, so an outer tolerance of 1e-3 must not leave betas with a
/// stationarity residual of 1e-3·scale.
pub(crate) const PIRLS_INNER_TOLERANCE_FLOOR: f64 = 1e-6;

#[derive(Clone)]
pub(crate) struct RemlConfig {
    pub(crate) likelihood: GlmLikelihoodSpec,
    pub(crate) link_kind: InverseLink,
    pub(crate) pirls_convergence_tolerance: f64,
    pub(crate) max_iterations: usize,
    pub(crate) reml_convergence_tolerance: f64,
    pub(crate) firth_bias_reduction: bool,
}

impl RemlConfig {
    pub(crate) fn external(
        likelihood: GlmLikelihoodSpec,
        reml_tol: f64,
        firth_bias_reduction: bool,
    ) -> Self {
        // The inner tolerance is at most the outer tolerance, so tightening the outer also
        // tightens the inner, and never coarser than the floor.
        let pirls_tol = reml_tol.min(PIRLS_INNER_TOLERANCE_FLOOR);
        let link_kind = likelihood.spec.link.clone();
        Self {
            likelihood,
            link_kind,
            pirls_convergence_tolerance: pirls_tol,
            max_iterations: 0,
            reml_convergence_tolerance: reml_tol,
            firth_bias_reduction,
        }
        .with_max_iterations(300)
    }

    pub(crate) fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    pub(crate) fn link_function(&self) -> LinkFunction {
        self.link_kind.link_function()
    }

    pub(crate) fn as_pirls_config(&self) -> pirls::PirlsConfig {
        pirls::PirlsConfig {
            likelihood: self.likelihood.clone(),
            link_kind: self.link_kind.clone(),
            max_iterations: self.max_iterations,
            convergence_tolerance: self.pirls_convergence_tolerance,
            firth_bias_reduction: self.firth_bias_reduction,
            // Caller (the REML runtime) populates this hint just before
            // each `execute_pirls_if_needed` call from the cached final
            // λ of the previous successful PIRLS solve.
            initial_lm_lambda: None,
        }
    }
}

/// The profiled Gaussian deviance kept strictly positive, `τ·ln(1 + e^{D_p/τ})`, with its first and
/// second derivatives in `D_p`.
///
/// The criterion reads `log D_p`, which has no value at an exact fit. `scale` is the magnitude
/// `D_p` is accumulated from, so `τ = u·scale` is the rounding `D_p` carries. A wider `τ` flattens
/// `log D_p` where the residual is still resolved, and the fit is oversmoothed. `scale` is
/// quadratic in the response, as `D_p` is, so the selected `λ̂` does not depend on the response's
/// unit (#1127).
pub(crate) fn smooth_floor_dp(dp: f64, scale: f64) -> (f64, f64, f64) {
    let tau = (gam_linalg::roundoff::UNIT_ROUNDOFF * scale).max(f64::MIN_POSITIVE);
    let scaled = dp / tau;
    let decay = (-scaled.abs()).exp();
    let floored = tau * (scaled.max(0.0) + decay.ln_1p());
    let slope = 1.0 / (1.0 + (-scaled).exp());
    (floored, slope, decay / ((1.0 + decay) * (1.0 + decay) * tau))
}

/// The uncertainty that the smoothing parameters leave in the coefficients, to first order (Wood,
/// Pya and Säfken 2016), in the ORIGINAL coefficient basis: `V_c = V_β + J·V_ρ·Jᵀ` with
/// `J = ∂β̂/∂ρ` and `V_ρ` the inverse of the outer Hessian.
///
/// With `ρ ~ N(ρ̂, V_ρ)` the exact variance is `E[H_ρ⁻¹] + Var(β̂_ρ)`; the first-order terms are
/// `E[H_ρ⁻¹] ≈ H⁻¹` and `Var(β̂_ρ) ≈ J·V_ρ·Jᵀ`.
pub(crate) struct FirstOrderCorrection {
    /// `B`, `p × r`, with `J·V_ρ·Jᵀ = B·Bᵀ` and `r` the number of resolved directions of `ρ`. A
    /// fit that can't hold a `p × p` matrix keeps the correction in this form (#3283).
    pub factor: Array2<f64>,
    pub rho_covariance: Array2<f64>,
    /// `−J`.
    pub slopes: Array2<f64>,
}

/// The inverse `V_ρ = R·Rᵀ` of the outer Hessian on the directions whose curvature it resolves.
#[derive(Debug)]
pub struct InvertedRhoHessian {
    /// `R`: the eigenvectors `v_i/√σ_i` of the resolved directions, one per column.
    pub root: Array2<f64>,
    /// Every direction of `ρ`: the deflated ones, the railed axes, the judged ones.
    pub(crate) classifications: Vec<EigenClassification>,
}

impl InvertedRhoHessian {
    pub fn inverse(&self) -> Array2<f64> {
        smoothing_correction_gram(&self.root)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EigenClassification {
    /// Resolved positive curvature: the only class in the inverse.
    Active,
    /// The penalty map certifies that the criterion is exactly flat here (#2676).
    StructuralZero,
    /// The curvature is below the chain-rule term `Σ_k |g_k|v_k²` of the residual outer gradient,
    /// as at a saturated smoothing parameter, where `∂β̂/∂ρ → 0` (#2428).
    BelowGradientFloor,
    /// The curvature is below the measured error `‖δH‖₂` of the matrix that reports it (#2748).
    UnresolvableCurvature,
    /// An axis `e_k` with `ρ̂_k` at a rail: a boundary estimate, not an interior mode. The term's
    /// degrees of freedom sit at their limit there, so `J·e_k = 0` and no variance along `e_k`
    /// changes `J·V_ρ·Jᵀ`.
    Railed,
}

/// `B·Bᵀ`, each variance summed as `‖b_i‖²`, so that none rounds below zero (#2490).
pub(crate) fn smoothing_correction_gram(factor: &Array2<f64>) -> Array2<f64> {
    let mut correction = factor.dot(&factor.t());
    gam_linalg::matrix::symmetrize_in_place(&mut correction);
    for (index, row) in factor.rows().into_iter().enumerate() {
        correction[[index, index]] = row.dot(&row);
    }
    correction
}

/// Per eigenpair, a certified bound on the exact residual `‖H v_i − σ_i v_i‖₂`:
/// the computed residual norm plus the norm of its own evaluation error.
///
/// The residual is computed in floating point, so where it rounds to zero (a
/// diagonal input, say) it certifies only down to that evaluation error.
/// Component `j` is the `n`-term inner product `Σ_k H_jk v_k`, one product
/// `σ_i v_j` and one subtraction, so Higham's model (`gam_linalg::roundoff`)
/// puts the exact component within `γ_{n+1}·(Σ_k |H_jk||v_k| + |σ_i||v_j|)` of
/// the computed one. No coefficient is chosen.
pub(crate) fn eigenpair_residual_bounds(
    matrix: &Array2<f64>,
    eigenvalues: &Array1<f64>,
    eigenvectors: &Array2<f64>,
) -> Result<Array1<f64>, String> {
    let n = matrix.nrows();
    if matrix.ncols() != n || eigenvalues.len() != n || eigenvectors.dim() != (n, n) {
        return Err("eigendecomposition dimensions do not match the symmetric matrix".into());
    }
    if !matrix.iter().all(|value| value.is_finite())
        || !eigenvalues.iter().all(|value| value.is_finite())
        || !eigenvectors.iter().all(|value| value.is_finite())
    {
        return Err("eigendecomposition contains a non-finite value".into());
    }
    let magnitudes = matrix.mapv(f64::abs);
    let evaluation_growth = gam_linalg::roundoff::accumulation_growth(n + 1);
    let mut bounds = Array1::<f64>::zeros(n);
    for column in 0..n {
        let vector = eigenvectors.column(column);
        let eigenvalue = eigenvalues[column];
        let residual = matrix.dot(&vector) - &vector.mapv(|value| value * eigenvalue);
        let evaluation_scale = magnitudes.dot(&vector.mapv(f64::abs))
            + &vector.mapv(|value| (value * eigenvalue).abs());
        bounds[column] = residual.dot(&residual).sqrt()
            + evaluation_growth * evaluation_scale.dot(&evaluation_scale).sqrt();
    }
    Ok(bounds)
}

/// `V_ρ` on the directions whose curvature the outer Hessian resolves, judged by the standard the
/// outer certificate accepted `ρ̂` with (#2428).
///
/// `outer_gradient` is the residual gradient at the certified point, empty where there is none.
/// `ρ = log λ` gives `H_ρ = diag(λ)·H_λ·diag(λ) + diag(g_ρ)` exactly, so along a direction `v` the
/// gradient alone contributes up to `Σ_k |g_k|v_k²` to the curvature. A further error up to
/// `‖δH‖₂` comes from the evaluation (Weyl), taken as the largest of its measured components:
/// the eigensolver's residual, the difference of the two triangles, which accumulate the same
/// mixed partials separately, `T'(H_ρ − diag(g_ρ))T` on the certified invariance `T`, which is
/// zero in exact arithmetic (#2748), and what the caller measured (`measured_error`).
///
/// A curvature counts where it exceeds both. One below minus their sum contradicts the
/// certificate, which tests `H + diag(|g|) ⪰ −r`, and refuses. Everything between is dropped.
///
/// `invariance` holds the directions along which the penalty map certifies a constant criterion.
/// Their curvature is `Σ_k g_k t_k²` and nothing else, so they are set aside before the test
/// (#2676), and so are the `railed` coordinates, as the certificate did. `certified_nullity`
/// counts the flat directions the penalty map certifies; fewer are a contradiction, more are
/// saturated parameters.
pub fn invert_identified_rho_hessian(
    hessian_rho: &Array2<f64>,
    certified_nullity: usize,
    outer_gradient: &Array1<f64>,
    invariance: Option<&Array2<f64>>,
    railed: &[usize],
    measured_error: &[gam_linalg::curvature_resolution::MeasuredHessianError],
) -> Result<InvertedRhoHessian, String> {
    use gam_linalg::curvature_resolution::{CurvatureResolution, MeasuredHessianError};

    if hessian_rho.iter().any(|value| !value.is_finite()) {
        return Err("the rho Hessian has a non-finite entry".to_string());
    }
    let n = hessian_rho.nrows();
    if !outer_gradient.is_empty() && outer_gradient.len() != n {
        return Err(format!(
            "the outer gradient has {} coordinates and the rho Hessian {n}",
            outer_gradient.len()
        ));
    }
    let judged = crate::penalty_invariance::judged_subspace_basis(n, railed, invariance)
        .unwrap_or_else(|| Array2::zeros((n, 0)));
    let railed: Vec<usize> = (0..n).filter(|index| railed.contains(index)).collect();
    let mut not_deflated = Array2::<f64>::zeros((n, judged.ncols() + railed.len()));
    not_deflated.slice_mut(s![.., ..judged.ncols()]).assign(&judged);
    for (column, &index) in (judged.ncols()..).zip(&railed) {
        not_deflated[[index, column]] = 1.0;
    }
    let deflated = crate::penalty_invariance::deflated_directions(n, &not_deflated);

    let mut block = judged.t().dot(hessian_rho).dot(&judged);
    let symmetrization_defect = gam_linalg::matrix::symmetrization_defect_2norm(&block);
    gam_linalg::matrix::symmetrize_in_place(&mut block);
    let (curvatures, vectors) = if block.is_empty() {
        (Array1::zeros(0), Array2::zeros((0, 0)))
    } else {
        block
            .eigh(faer::Side::Lower)
            .map_err(|error| format!("rho-Hessian eigendecomposition failed: {error}"))?
    };
    let solver_error = eigenpair_residual_bounds(&block, &curvatures, &vectors)?;
    let mut errors = vec![
        MeasuredHessianError::new(
            "eigensolver backward error",
            solver_error.iter().fold(0.0_f64, |largest, &bound| largest.max(bound)),
        ),
        MeasuredHessianError::new("symmetrization defect |(H - H')/2|_2", symmetrization_defect),
    ];
    errors.extend_from_slice(measured_error);
    errors.extend(
        deflated
            .as_ref()
            .and_then(|directions| {
                crate::penalty_invariance::invariance_residual_2norm(
                    hessian_rho,
                    outer_gradient,
                    directions,
                )
            })
            .map(|value| {
                MeasuredHessianError::new(
                    "penalty-map invariance residual |T'(H - diag(g))T|_2",
                    value,
                )
            }),
    );
    let resolution = CurvatureResolution::analytic_weyl_from_components(&errors)
        .map_err(|error| error.to_string())?;

    let directions = judged.dot(&vectors);
    let mut classifications =
        vec![EigenClassification::StructuralZero; deflated.map_or(0, |basis| basis.ncols())];
    classifications.extend(railed.iter().map(|_| EigenClassification::Railed));
    let mut active = Vec::with_capacity(curvatures.len());
    for (index, &curvature) in curvatures.iter().enumerate() {
        let chain_rule: f64 = outer_gradient
            .iter()
            .zip(directions.column(index))
            .map(|(slope, component)| slope.abs() * component * component)
            .sum();
        // A measured component can be this same curvature from another eigendecomposition.
        if curvature + solver_error[index] < -(chain_rule + resolution.resolution()) {
            let measured: Vec<String> = errors.iter().map(ToString::to_string).collect();
            return Err(format!(
                "the rho Hessian has negative curvature {curvature:.3e} at a point that the outer \
                 search certified as a minimum: more than the gradient's own {chain_rule:.3e} and \
                 the measured error {resolution} from [{}] can explain",
                measured.join(", ")
            ));
        }
        classifications.push(if curvature > chain_rule.max(resolution.resolution()) {
            active.push(index);
            EigenClassification::Active
        } else if curvature.abs() <= resolution.resolution() {
            EigenClassification::UnresolvableCurvature
        } else {
            EigenClassification::BelowGradientFloor
        });
    }
    if n - active.len() < certified_nullity {
        return Err(format!(
            "the rho Hessian has {} flat direction(s) of {n}, but the penalty map certifies \
             {certified_nullity}: {classifications:?}, curvatures {curvatures}",
            n - active.len()
        ));
    }
    let mut root = directions.select(ndarray::Axis(1), &active);
    for (mut column, &index) in root.columns_mut().into_iter().zip(&active) {
        column /= curvatures[index].sqrt();
    }
    Ok(InvertedRhoHessian { root, classifications })
}

/// The correction at the certified optimum `rho`.
///
/// `outer_hessian` is the matrix the outer certificate judged. A second assembly at the same `ρ`
/// differs from it by rounding, and could refuse a point accepted at the edge of the
/// certificate's resolution (#2748), so one is formed only where there is none.
pub(crate) fn first_order_correction(
    reml_state: &RemlState<'_>,
    rho: &Array1<f64>,
    lambdas: &Array1<f64>,
    fit: &pirls::PirlsResult,
    outer_gradient: &Array1<f64>,
    outer_hessian: Option<&Array2<f64>>,
    measured_error: &[gam_linalg::curvature_resolution::MeasuredHessianError],
    railed: &[usize],
) -> Result<FirstOrderCorrection, String> {
    use gam_linalg::faer_ndarray::FaerCholesky;

    let outer_hessian = match outer_hessian {
        Some(judged) => judged.clone(),
        None => reml_state.compute_lamlhessian(rho).map_err(|error| error.to_string())?,
    };

    // The mode response and the penalty map's invariance read the penalties `H` carries,
    // `S̃_k = Π·S_k·Π` (#2454, #2901). On `y ~ s(x) + s(x, g, bs='fs')` the raw roots moved the
    // fs coordinate's response by 1.79e4 against a response of 1.09e-6. The invariance is the
    // same in either basis; the original one keeps the penalties block-local.
    let penalties = fit.reparam_result.applied_penalties().map_err(|error| error.to_string())?;
    let original = crate::estimate::reml::applied_canonical_penalties_for(
        &fit.reparam_result,
        &reml_state.canonical_penalties,
    )
    .map_err(|error| error.to_string())?;
    let invariance = crate::penalty_invariance::PenaltyMapInvariance::from_canonical_penalties(
        &original,
        reml_state.p,
    )?;
    let inverted = invert_identified_rho_hessian(
        &outer_hessian,
        invariance.dimension(),
        outer_gradient,
        invariance.theta_directions(lambdas, rho.len()).as_ref(),
        railed,
        measured_error,
    )?;
    if inverted.root.ncols() < rho.len() {
        log::debug!(
            "smoothing correction: {} of {} directions of rho resolved: {:?}",
            inverted.root.ncols(),
            rho.len(),
            inverted.classifications
        );
    }

    // `∂β̂/∂ρ_k = −H⁻¹·λ_k S̃_k β̂` through the stationarity system the fit solved: `H` is
    // `XᵀWX + S`, less the curvature of the Jeffreys term under Firth.
    let hessian = reml_state.objective_innerhessian(rho).map_err(|error| error.to_string())?;
    let beta = fit.beta_transformed.as_ref();
    let p = beta.len();
    let (cholesky, identified);
    let sensitivity = match hessian.cholesky(faer::Side::Lower) {
        Ok(factor) => {
            cholesky = factor;
            crate::sensitivity::FitSensitivity::from_faer_cholesky(&cholesky)
        }
        // Each right-hand side lies in `range(S_k)`, orthogonal to `null(H)`, where the
        // minimum-norm solve is exact (#2901).
        Err(refusal) => {
            identified = super::identified_hessian::IdentifiedHessianInverse::from_dense(
                &hessian,
                fit.reparam_result.e_transformed.nrows(),
            )
            .map_err(|error| {
                format!(
                    "the inner Hessian is not positive definite ({refusal:?}), nor on its \
                     identified subspace ({error})"
                )
            })?;
            identified.sensitivity()
        }
    };
    let mut slopes = Array2::<f64>::zeros((p, rho.len()));
    for (index, penalty) in penalties.iter().enumerate() {
        let block = penalty.col_range.clone();
        let image = penalty.root.dot(&beta.slice(s![block.clone()]));
        slopes
            .slice_mut(s![block, index])
            .assign(&(penalty.root.t().dot(&image) * lambdas[index]));
    }
    let response = sensitivity
        .mode_response(slopes.view())
        .ok_or("the response of the mode to the smoothing parameters has no finite solution")?;
    let slopes = fit.reparam_result.qs.dot(&response);
    Ok(FirstOrderCorrection {
        factor: slopes.dot(&inverted.root),
        rho_covariance: inverted.inverse(),
        slopes,
    })
}

/// `XᵀWX` at a fit, in the basis of its `hessian` `H`.
///
/// It is assembled and not read off as `H − S`: a penalty at its limit is larger than the data by more
/// than the digits of the difference. What is left there is rounding of either sign, and along columns
/// that repeat each other nothing else is left at all.
pub(crate) fn data_curvature(
    reml_state: &RemlState<'_>,
    fit: &pirls::PirlsResult,
    strengths: &Array1<f64>,
    hessian: &Array2<f64>,
) -> Result<Array2<f64>, EstimationError> {
    if let Some(data) = reml_state.gaussian_fixed_cache_if_eligible() {
        return Ok(data.xtwx_orig.clone());
    }
    if matches!(fit.firth, pirls::FirthDiagnostics::Inactive) {
        return gam_linalg::matrix::FiniteSignedWeightsView::try_new(fit.finalweights.view())
            .and_then(|weights| {
                gam_linalg::matrix::LinearOperator::xt_diag_x_signed_op(reml_state.x(), weights)
            })
            .map_err(EstimationError::InvalidInput);
    }
    // The curvature of the Firth term is not in the row weights, so the difference stays, and with it
    // the digits it loses at a limit.
    let penalties = crate::estimate::reml::applied_canonical_penalties_for(
        &fit.reparam_result,
        &reml_state.canonical_penalties,
    )?;
    let mut gram = hessian.clone();
    for (penalty, &strength) in penalties.iter().zip(strengths) {
        let columns = penalty.col_range.clone();
        gram.slice_mut(s![columns.clone(), columns]).scaled_add(-strength, &penalty.local);
    }
    Ok(gram)
}

/// What `average` makes of a fit whose likelihood is replaced by its parabola at the mode
/// ([`crate::strength_average`]). `scale` is the coefficients' covariance scale, and `step` is `H⁻¹`
/// times the penalized gradient: the parabola has its minimum at the mode less it.
pub(crate) fn with_parabola<T>(
    reml_state: &RemlState<'_>,
    fit: &pirls::PirlsResult,
    strengths: &Array1<f64>,
    scale: f64,
    hessian: &Array2<f64>,
    step: &Array1<f64>,
    walls: Option<&crate::strength_average::Walls>,
    average: impl FnOnce(&crate::strength_average::QuadraticFit<'_>) -> Result<T, String>,
) -> Result<T, EstimationError> {
    use crate::strength_average::{NoiseVariance, QuadraticFit};
    let failed = |reason: String| {
        EstimationError::RemlOptimizationFailed(format!(
            "the average over the smoothing parameters failed: {reason}"
        ))
    };
    let penalties = crate::estimate::reml::applied_canonical_penalties_for(
        &fit.reparam_result,
        &reml_state.canonical_penalties,
    )?;
    let qs = &fit.reparam_result.qs;
    let beta = qs.dot(fit.beta_transformed.as_ref());
    let gradient = qs.dot(&fit.penalized_gradient_transformed);
    let gram = data_curvature(reml_state, fit, strengths, hessian)?;
    let response = match (reml_state.gaussian_fixed_cache_if_eligible(), &fit.firth) {
        (Some(data), _) => data.xtwy_orig.clone(),
        (None, pirls::FirthDiagnostics::Inactive) => {
            gram.dot(&beta) + reml_state.x().transpose_vector_multiply(&fit.likelihood_score())
        }
        (None, pirls::FirthDiagnostics::Active { .. }) => hessian.dot(&beta) - &gradient,
    };
    let noise = if matches!(fit.likelihood.scale, LikelihoodScaleMetadata::ProfiledGaussian) {
        let nullity = reml_state.p - fit.reparam_result.e_transformed.nrows();
        let rows = crate::model_types::weighted_row_count(reml_state.weights);
        // The penalized deviance is a parabola around the coefficients without the constraints. It
        // is read at the constrained mode, where the lines meet.
        let above = walls.map_or(0.0, |walls| {
            let away = &walls.mode - &beta + step;
            away.dot(&hessian.dot(&away))
        });
        NoiseVariance::Profiled {
            estimate: scale,
            deviance: fit.deviance + fit.stable_penalty_term - gradient.dot(step) + above,
            degrees: rows as f64 - nullity as f64,
            floor: reml_state.gaussian_dp_floor_scale(),
        }
    } else {
        NoiseVariance::Known(scale)
    };
    average(&QuadraticFit {
        gram: &gram,
        response: &response,
        penalties: &penalties,
        strengths,
        noise,
    })
    .map_err(failed)
}

#[cfg(test)]
mod smoothing_correction_gram_tests {
    use super::*;
    use ndarray::array;

    /// The product `(J·V_ρ)·Jᵀ` can round to a negative variance; the Gram of a factor can't.
    #[test]
    fn the_gram_of_the_factor_is_the_congruence_with_nonnegative_variances_2490() {
        // Curvature 1/4 along (1, 1) and 4 along (1, -1).
        let hessian = array![[2.125_f64, -1.875], [-1.875, 2.125]];
        let inverse = array![[2.125_f64, 1.875], [1.875, 2.125]];
        let inverted =
            invert_identified_rho_hessian(&hessian, 0, &Array1::zeros(0), None, &[], &[])
                .expect("both curvatures are positive");
        let jacobian = array![[1.0_f64, -2.0], [3.0, 4.0], [-5.0, 6.0]];
        let correction = smoothing_correction_gram(&jacobian.dot(&inverted.root));
        let expected = jacobian.dot(&inverse).dot(&jacobian.t());
        let scale = expected.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        for (&actual, &want) in correction.iter().zip(&expected) {
            assert!((actual - want).abs() <= 1e-13 * scale, "{correction:?} against {expected:?}");
        }
        let still = smoothing_correction_gram(&Array2::<f64>::zeros((3, 2)).dot(&inverted.root));
        assert!(still.iter().all(|&value| value == 0.0), "no response, no variance: {still:?}");
    }
}

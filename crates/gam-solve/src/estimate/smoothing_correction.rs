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

/// The smoothing-parameter uncertainty correction `V_corr = J V_ρ Jᵀ` (Wood et al. 2016), in
/// the ORIGINAL coefficient basis. The corrected covariance is `V*_β = V_β + V_corr` with
///
/// * `V_β = H⁻¹`, the conditional covariance at fixed `λ`;
/// * `J[:,k] = ∂β̂/∂ρ_k = −H⁻¹(A_k β̂)`, `A_k = exp(ρ_k) S_k`;
/// * `V_ρ = (∂²V/∂ρ²)⁻¹` at the outer optimum.
///
/// With `ρ ~ N(ρ̂, V_ρ)`, `A(ρ) = H_ρ⁻¹` and `b(ρ) = β̂_ρ`, the exact mixture identity is
/// `Var(β) = E[A(ρ)] + Var(b(ρ))`, and this keeps the first-order terms `E[A(ρ)] ≈ H⁻¹` and
/// `Var(b(ρ)) ≈ J V_ρ Jᵀ`.
///
/// `V_ρ⁻¹` is the analytic ρ-Hessian selected by `compute_lamlhessian_consistent`, inverted on
/// its explicitly identified subspace without perturbing the matrix. If exact geometry is
/// unavailable, the typed status records why; no substitute Hessian is used.
pub(crate) struct SmoothingCorrectionComputation {
    /// The correction's square-root factor `B` in the original coefficient
    /// frame, `C = J·V_ρ·Jᵀ = B·Bᵀ` ([`smoothing_correction_factor`]). A route
    /// that publishes a dense covariance forms `C` from it with
    /// [`smoothing_correction_gram`]; the factorized route keeps `B` (#3283).
    pub factor: Option<Array2<f64>>,
    /// Regularized inverse outer Hessian `Cov(rho_hat)` in the same rho ordering
    /// as the fitted smoothing-parameter vector. This exposes the #740 quantity
    /// to LR Bartlett inference without changing the production algebra that
    /// computes it.
    pub rho_covariance: Option<Array2<f64>>,
    /// Identified-subspace rank of the rho-Hessian inverse used to build
    /// `correction`. `Some(n)` if the matrix was SPD and fully inverted;
    /// `Some(r)` with `r < n` if the pseudo-inverse dropped non-identified
    /// directions; `None` when no inversion was attempted or it failed before
    /// producing a usable V_ρ.
    pub active_rank: Option<usize>,
    pub status: SmoothingCorrectionStatus,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum SmoothingCorrectionStatus {
    Computed,
    NotApplicableNoSmoothingParameters,
    ZeroNoIdentifiedOuterDirections,
    Unavailable(SmoothingCorrectionUnavailable),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum SmoothingCorrectionUnavailable {
    ObjectiveInnerHessian {
        error: String,
    },
    InnerHessianDimension {
        rows: usize,
        cols: usize,
        coefficients: usize,
    },
    InnerHessianNotPositiveDefinite,
    SensitivitySolve,
    OuterHessian {
        error: String,
    },
    /// The criterion DECLARES it has no outer rho-Hessian, so there is no second-order
    /// refinement of the covariance to compute and none is missing. The one variant a caller
    /// must not refuse on: a term priced on a profiled posterior raises it, and the fit
    /// publishes its uncorrected covariance, as mgcv does with `unconditional = FALSE`
    /// (gam#3234, gam#1561).
    OuterHessianDeclaredAbsent,
    OuterHessianInverse { error: String },
    PenaltyDimension {
        rho: usize,
        lambdas: usize,
        canonical_penalties: usize,
    },
    PenaltyStructure { error: String },
    NonFiniteCorrection,
}

/// Whether an unavailable smoothing correction REFUSES the fit.
///
/// Only [`SmoothingCorrectionUnavailable::OuterHessianDeclaredAbsent`] does not: it is a
/// property of the model, not a failure (gam#3234, gam#1561). Every other reason is a failure
/// to produce a matrix that DOES exist, the Firth cases included, since each Firth link carries
/// its analytic outer rho-Hessian (#3203). Railed coordinates are not a reason: the correction
/// excludes them exactly as the certificate did.
pub(crate) fn unavailable_correction_refuses_fit(
    reason: &SmoothingCorrectionUnavailable,
) -> bool {
    !matches!(
        reason,
        SmoothingCorrectionUnavailable::OuterHessianDeclaredAbsent
    )
}

/// Certified inverse of the rho-space LAML Hessian. A pseudoinverse is admitted
/// only for zero directions whose count is independently certified by the
/// structural penalty map; positive curvature is never truncated and negative
/// curvature is never salvaged as covariance.
#[derive(Debug)]
pub struct InvertedRhoHessian {
    pub inverse: Array2<f64>,
    pub active_rank: usize,
    pub structural_zero: usize,
    /// Directions dropped because their curvature sits under the outer loop's
    /// own gradient noise floor (#2428). Distinct from `structural_zero`.
    pub below_gradient_floor: usize,
    /// Directions dropped because their curvature is smaller than the MEASURED
    /// `‖δH‖₂` of the matrix that reported it (#2748). Distinct from both of
    /// the above: not certified flat, not a chain-rule term — just not
    /// resolved.
    pub unresolvable_curvature: usize,
    /// Coordinate axes the outer certificate railed and therefore never judged
    /// (see [`EigenClassification::Railed`]). Zero whenever no rail is passed.
    pub railed: usize,
    pub used_structural_pseudoinverse: bool,
    /// The MEASURED curvature resolution the classification above was taken at: `‖δH‖₂` under
    /// Weyl, as the largest of this site's measured components (#2690, #2748).
    pub curvature_resolution: f64,
    pub eigenvalues: Array1<f64>,
    pub eigenvectors: Array2<f64>,
    pub classifications: Vec<EigenClassification>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EigenClassification {
    Active,
    StructuralZero,
    /// Curvature indistinguishable from zero at the accuracy the OUTER LOOP itself demonstrated
    /// when it accepted this ρ̂ (#2428).
    ///
    /// Not a structural zero of the penalty map: a smoothing parameter at its saturation limit
    /// pins the term to its own null space, and the REML profile goes flat in that coordinate.
    /// The count is not knowable a priori and is excluded from the structural-nullity identity
    /// below.
    BelowGradientFloor,
    /// Curvature indistinguishable from zero at the MEASURED accuracy of the Hessian itself,
    /// `‖δH‖₂` under Weyl (#2748).
    ///
    /// `StructuralZero` is excused by STRUCTURE: the penalty map certifies that the criterion
    /// is exactly flat there. `BelowGradientFloor` is excused by the chain rule: the
    /// ρ-curvature there is `Σ_k g_k v_k²`. This one is excused by RESOLUTION: the curvature
    /// may be real, but the matrix that reports it is not accurate enough for its magnitude, or
    /// its sign, to be a measurement.
    UnresolvableCurvature,
    /// A coordinate axis `e_k` the outer certificate RAILED: `ρ̂_k` sits on a box face, so it
    /// is a boundary estimate, not an interior mode, and neither the certificate nor this site
    /// judges definiteness on it.
    ///
    /// It carries exactly zero variance. On a rail face the term's effective degrees of freedom
    /// sit at their `λ → ∞` or `λ → 0` limit to within the gradient's resolution, so
    /// `∂β̂/∂ρ_k = −H⁻¹ λ_k S_k β̂` vanishes: `J e_k = 0`, and no value of `V_ρ` along `e_k`
    /// changes `J V_ρ Jᵀ`. The curvature `H_kk` is reported, never judged.
    Railed,
}

/// The rectangular square-root factor of `Q J Vρ Jᵀ Qᵀ`.
///
/// `invert_identified_rho_hessian` has already classified every retained eigendirection as
/// strictly positive and resolved. Therefore
///
/// ```text
/// Vρ = U_active diag(1 / σ_active) U_activeᵀ
/// Q J Vρ Jᵀ Qᵀ = B Bᵀ,
/// B = Q J U_active diag(1 / sqrt(σ_active)).
/// ```
///
/// The Gram matrix `B Bᵀ` is positive semidefinite in floating-point arithmetic too: each
/// diagonal is a sum of squares, where the products `(J Vρ) Jᵀ` and `Q (…) Qᵀ` could cancel to
/// a negative one ([`smoothing_correction_gram`]).
///
/// `B` is `p × r`, `r` the number of active directions, so a route that cannot hold a `p × p`
/// matrix carries the correction as `B` itself (#3283).
fn smoothing_correction_factor(
    jacobian_trans: &Array2<f64>,
    qs: &Array2<f64>,
    eigenvalues: &Array1<f64>,
    eigenvectors: &Array2<f64>,
    classifications: &[EigenClassification],
) -> Array2<f64> {
    let rho_dimension = jacobian_trans.ncols();
    assert_eq!(eigenvalues.len(), rho_dimension);
    assert_eq!(eigenvectors.dim(), (rho_dimension, rho_dimension));
    assert_eq!(classifications.len(), rho_dimension);
    assert_eq!(qs.ncols(), jacobian_trans.nrows());

    let active_directions: Vec<usize> = classifications
        .iter()
        .enumerate()
        .filter_map(|(index, class)| {
            matches!(class, EigenClassification::Active).then_some(index)
        })
        .collect();
    let mut factor_trans =
        Array2::<f64>::zeros((jacobian_trans.nrows(), active_directions.len()));
    for (factor_column, &eigen_index) in active_directions.iter().enumerate() {
        let eigenvalue = eigenvalues[eigen_index];
        assert!(
            eigenvalue.is_finite() && eigenvalue > 0.0,
            "an active rho-Hessian eigendirection must have finite positive curvature"
        );
        let scale = eigenvalue.sqrt().recip();
        let direction = jacobian_trans.dot(&eigenvectors.column(eigen_index));
        factor_trans
            .column_mut(factor_column)
            .assign(&direction.mapv(|value| value * scale));
    }

    qs.dot(&factor_trans)
}

/// `C = B Bᵀ` from the factor [`smoothing_correction_factor`] returns, with
/// every diagonal entry accumulated as the sum of squares `‖b_i‖²`.
pub(crate) fn smoothing_correction_gram(factor: &Array2<f64>) -> Array2<f64> {
    let mut correction = factor.dot(&factor.t());
    gam_linalg::matrix::symmetrize_in_place(&mut correction);
    // Make the Gram diagonal's non-negativity explicit rather than relying on
    // a backend-specific GEMM diagonal accumulation path.
    for index in 0..factor.nrows() {
        let row = factor.row(index);
        correction[[index, index]] = row.dot(&row);
    }
    correction
}

/// The eigensolver's own backward error, expressed as a **curvature resolution** under Weyl's
/// law (#2690).
///
/// `matrix` is an analytically formed symmetric matrix, so the resolution of an eigenvalue
/// is `‖δH‖₂`, the perturbation the returned eigenpairs are exact for.
///
/// The measured quantity is `max_i ‖H v_i − σ_i v_i‖₂`, with each pair's residual certified
/// against its own evaluation error by [`eigenpair_residual_bounds`].
///
/// This bounds how wrong `σ` is for the given matrix. It says nothing about the assembly error
/// of `H` itself, which can be many orders larger.
pub(crate) fn eigenpair_backward_error_bound(
    matrix: &Array2<f64>,
    eigenvalues: &Array1<f64>,
    eigenvectors: &Array2<f64>,
) -> Result<gam_linalg::curvature_resolution::CurvatureResolution, String> {
    let resolution = eigenpair_residual_bounds(matrix, eigenvalues, eigenvectors)?
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    gam_linalg::curvature_resolution::CurvatureResolution::analytic_weyl(resolution)
        .map_err(|error| error.to_string())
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

/// The η band of the structural pseudo-inverse `Σ_{a ∈ active} v_a v_aᵀ/σ_a`
/// of `matrix`, certified against its projector (#4038):
/// [`gam_linalg::roundoff::psd_pseudo_inverse_backward_band`] at the active
/// eigenvectors' own measured orthonormality defect and eigen-residual.
///
/// The residual is taken against `Σ̃ = diag(1/s_a)`, `s_a = fl(1/σ_a)`, the
/// eigenvalues the accumulated inverse actually carries. Per pair,
/// [`eigenpair_residual_bounds`] bounds `‖H v_a − σ_a v_a‖₂`; with
/// `|σ_a − 1/s_a| ≤ γ_1·σ_a` and rows of `V_a` of norm at most `√(1 + ω)`,
/// `‖H V_a − V_a Σ̃‖₂ ≤ √(Σ_a b_a²) + √(1 + ω)·γ_1·max σ_a`.
fn structural_pseudo_inverse_band(
    matrix: &Array2<f64>,
    matrix_max_abs: f64,
    eigenvalues: &Array1<f64>,
    eigenvectors: &Array2<f64>,
    active_columns: &[usize],
) -> Result<f64, String> {
    let dimension = matrix.nrows();
    let rank = active_columns.len();
    if rank == 0 {
        return Ok(gam_linalg::roundoff::psd_pseudo_inverse_backward_band(
            dimension,
            0,
            matrix_max_abs,
            0.0,
            0.0,
        ));
    }
    let pair_bounds = eigenpair_residual_bounds(matrix, eigenvalues, eigenvectors)?;
    let mut active = Array2::<f64>::zeros((dimension, rank));
    let mut squared_residual = 0.0_f64;
    let mut max_eigenvalue = 0.0_f64;
    for (slot, &column) in active_columns.iter().enumerate() {
        active.column_mut(slot).assign(&eigenvectors.column(column));
        squared_residual += pair_bounds[column] * pair_bounds[column];
        max_eigenvalue = max_eigenvalue.max(eigenvalues[column]);
    }
    let orthonormality_defect = gam_linalg::roundoff::basis_orthonormality_defect(active.view());
    let reciprocal_shift = (1.0 + orthonormality_defect).sqrt()
        * gam_linalg::roundoff::accumulation_growth(1)
        * max_eigenvalue;
    let eigen_residual = gam_math::roundoff::inflated(squared_residual.sqrt(), rank)
        + gam_math::roundoff::inflated(reciprocal_shift, 2);
    Ok(gam_linalg::roundoff::psd_pseudo_inverse_backward_band(
        dimension,
        rank,
        matrix_max_abs,
        eigen_residual,
        orthonormality_defect,
    ))
}

/// Invert the ρ-Hessian on the subspace where its curvature is resolvable, judged by the
/// standard the outer certificate used to accept this ρ̂ (#2428).
///
/// `outer_gradient` is the outer loop's residual gradient at the certified point, per ρ
/// coordinate; pass an empty array when it is unavailable. The outer certificate admits a point
/// as a minimum by testing that `H + diag(|g|)` is PSD off the railed coordinates
/// (`certificate_hessian_is_psd_off_railed_above_gradient_floor`). Along an eigenvector `v` of
/// `H` that reads `σ + Σ_k |g_k| v_k² ≥ 0`, so the per-direction floor is `Σ_k |g_k| v_k²`. A
/// weaker standard here would let the two reach opposite verdicts on one matrix at one point.
///
/// Directions under that floor are dropped from the inverse rather than regularized. They arise
/// when a smoothing parameter saturates, and there `∂β̂/∂ρ → 0`, so the direction contributes
/// nothing to `J·V_ρ·Jᵀ`.
///
/// # The floor is an exact identity on these directions (#2676)
///
/// `ρ = log λ` is a nonlinear reparameterisation, so for any smooth criterion
///
/// ```text
/// H_ρ = diag(λ)·H_λ·diag(λ) + diag(g_ρ)
/// ```
///
/// holds exactly. For any direction `t` on which the λ-space curvature vanishes, a saturated
/// rail or a structural null of the penalty map (`S_i ∝ S_j` ⟹ `H_λ·diag(λ)t = 0`), the
/// ρ-curvature is
///
/// ```text
/// t'H_ρ t = Σ_k g_k t_k²        EXACTLY
/// ```
///
/// and `Σ_k |g_k| t_k²` is `direction_floor`. Such a direction sits ON the boundary of the
/// tests below, and which side it lands on is decided by the disagreement between the
/// gradient's and the Hessian's evaluation. Therefore `invariance`, the penalty map's certified
/// null subspace lifted to ρ by `diag(λ)⁻¹` ([`crate::penalty_invariance`]), is DEFLATED before
/// any of the tests run: those directions are accounted as structural zeros, and only the
/// orthogonal complement is judged. `None` deflates nothing.
///
/// # Relation to the certificate
///
/// `σ_i + Σ_k|g_k|v_k² ≥ 0` on `H`'s own eigenvectors is the Rayleigh quotient of
/// `H + diag(|g|)` at particular vectors: it is IMPLIED by that matrix being PSD, not
/// equivalent to it. Given the SAME `H` and `g` and no exclusion, this test cannot fail in
/// exact arithmetic on a point the certificate passed.
///
/// Both sites deflate the same invariance through
/// `crate::penalty_invariance::judged_subspace_basis` (#2676). This entry point excludes no
/// coordinate; [`invert_identified_rho_hessian_off_railed`] takes the certificate's railed set
/// and excludes it through that same call.
///
/// The ρ-Hessian must be exactly symmetric (`RHO_HESSIAN_ASSEMBLY`): its two triangles are
/// separate accumulations of the same mixed partial, so their difference is assembly error, and
/// the caller symmetrizes and forwards that measured defect through
/// `caller_measured_hessian_error`.
pub fn invert_identified_rho_hessian(
    hessian_rho: &Array2<f64>,
    expected_structural_nullity: usize,
    outer_gradient: &Array1<f64>,
    invariance: Option<&Array2<f64>>,
    caller_measured_hessian_error: &[gam_linalg::curvature_resolution::MeasuredHessianError],
) -> Result<InvertedRhoHessian, String> {
    invert_identified_rho_hessian_off_railed(
        hessian_rho,
        expected_structural_nullity,
        outer_gradient,
        invariance,
        &[],
        caller_measured_hessian_error,
    )
}

/// Assembly provenance of the ρ-Hessian both entry points take: symmetrized
/// by the caller (Clairaut), whose skew part is forwarded as a measured
/// `‖δH‖₂` component (#2748), so the matrix handed in is exactly mirrored.
pub const RHO_HESSIAN_ASSEMBLY: gam_linalg::roundoff::SymmetricAssembly =
    gam_linalg::roundoff::SymmetricAssembly::Mirrored;

/// [`invert_identified_rho_hessian`] judged off the coordinates the outer certificate railed,
/// the face the certificate itself judged on: `judged_subspace_basis(n, railed, invariance)`.
///
/// A railed `ρ̂_k` is a boundary estimate, and a roundoff-negative `H_kk` on a coordinate
/// saturated at `λ → ∞` must not refuse the correction for every other direction. Each railed
/// axis is accounted as [`EigenClassification::Railed`] with zero variance, which is exact
/// because `J e_k = 0` on a rail face; every other direction is judged by the rule below.
pub fn invert_identified_rho_hessian_off_railed(
    hessian_rho: &Array2<f64>,
    expected_structural_nullity: usize,
    outer_gradient: &Array1<f64>,
    invariance: Option<&Array2<f64>>,
    railed: &[usize],
    caller_measured_hessian_error: &[gam_linalg::curvature_resolution::MeasuredHessianError],
) -> Result<InvertedRhoHessian, String> {
    let n = hessian_rho.nrows();
    if expected_structural_nullity > n {
        return Err(format!(
            "structural nullity {expected_structural_nullity} exceeds rho dimension {n}"
        ));
    }
    if !outer_gradient.is_empty() && outer_gradient.len() != n {
        return Err(format!(
            "outer gradient has {} coordinate(s) but the rho Hessian is {n}x{n}",
            outer_gradient.len()
        ));
    }
    // Reject a non-finite Hessian before the eigensolver sees it: a NaN spectrum
    // would otherwise classify as "unresolvable" rather than as the hard input
    // defect it is.
    gam_linalg::utils::validate_finite_symmetric_matrix(
        hessian_rho,
        RHO_HESSIAN_ASSEMBLY,
        "rho Hessian",
    )
    .map_err(|error| error.to_string())?;

    // #2676: the criterion is EXACTLY constant along `diag(lambda)^{-1} null(G)`, so the
    // curvature there is `sum_k g_k t_k^2`, the chain-rule term, not a measurement. Judge its
    // orthogonal complement and account those directions as the structural zeros the penalty
    // map certifies. With no invariance (`deflation = None`) every line below runs on
    // `hessian_rho` itself.
    let railed: Vec<usize> = railed
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<usize>>()
        .into_iter()
        .collect();
    if let Some(&index) = railed.iter().find(|&&index| index >= n) {
        return Err(format!(
            "railed coordinate {index} is outside the {n}-dimensional rho Hessian"
        ));
    }
    let railed_dimension = railed.len();

    let deflation = invariance.filter(|basis| basis.nrows() == n && basis.ncols() > 0);
    let judged = if railed.is_empty() {
        deflation
            .and_then(|basis| crate::penalty_invariance::judged_subspace_basis(n, &[], Some(basis)))
            // A basis that spans everything deflates nothing, and compressing
            // against it would only re-symmetrize `hessian_rho` in the last
            // bits. Drop back to the untouched path instead.
            .filter(|basis| basis.ncols() < n)
    } else {
        // `None` here means nothing is left to judge: every coordinate is
        // railed, or the invariance spans the whole interior face.
        Some(
            crate::penalty_invariance::judged_subspace_basis(n, &railed, deflation)
                .unwrap_or_else(|| Array2::<f64>::zeros((n, 0))),
        )
    };
    let compressed = judged
        .as_ref()
        .map(|basis| crate::penalty_invariance::compress_to_judged_subspace(hessian_rho, basis));
    let work = compressed.as_ref().unwrap_or(hessian_rho);
    let judged_dimension = work.nrows();

    let (judged_eigenvalues, judged_eigenvectors) = if judged_dimension == 0 {
        (Array1::<f64>::zeros(0), Array2::<f64>::zeros((0, 0)))
    } else {
        work.eigh(faer::Side::Lower)
            .map_err(|error| format!("rho-Hessian eigendecomposition failed: {error}"))?
    };

    // Every direction, in ρ coordinates and in one order: the deflated invariance first (its
    // Rayleigh quotient reported, never judged), then the railed axes (likewise), then the
    // judged complement.
    //
    // The deflated block is read back OUT of the judged basis rather than taken from
    // `deflation`'s own columns, because `judged_subspace_basis` can shrink the deflation (the
    // railed-face restriction, the dependence drop). With rails it is the complement of the
    // judged basis AND the railed axes, which stack to an orthonormal set, so the invariance
    // residual below is measured on invariance directions only: its identity
    // `T'H_ρT = T'diag(g_ρ)T` does not hold on a railed axis.
    let railed_axes = {
        let mut axes = Array2::<f64>::zeros((n, railed_dimension));
        for (column, &index) in railed.iter().enumerate() {
            axes[[index, column]] = 1.0;
        }
        axes
    };
    let removed = judged.as_ref().and_then(|basis| {
        let mut kept = Array2::<f64>::zeros((n, basis.ncols() + railed_dimension));
        kept.slice_mut(ndarray::s![.., ..basis.ncols()]).assign(basis);
        kept.slice_mut(ndarray::s![.., basis.ncols()..])
            .assign(&railed_axes);
        crate::penalty_invariance::deflated_directions(n, &kept)
    });
    let deflated_dimension = removed.as_ref().map_or(0, |directions| directions.ncols());
    if deflated_dimension + railed_dimension + judged_dimension != n {
        return Err(format!(
            "rho-space split does not partition R^{n}: {deflated_dimension} deflated + \
             {railed_dimension} railed + {judged_dimension} judged"
        ));
    }
    let unjudged_dimension = deflated_dimension + railed_dimension;

    // `hessian_rho` is an ANALYTIC Hessian, so the applicable curvature law is Weyl's `‖δH‖₂`
    // (#2690). It is MEASURED, and this site has two measurements that answer different
    // questions (#2748):
    //
    // * the eigensolver's residual: how wrong is σ, given this matrix;
    // * the penalty map's invariance residual: how wrong is this matrix. On the certified
    //   invariance `T` the identity `T'H_ρT = T'diag(g_ρ)T` holds EXACTLY, so its residual is
    //   error and only error, on this (H_ρ, g_ρ) pair and in the currency the tests below
    //   spend.
    //
    // The second can exceed the first by eleven orders of magnitude.
    let assembly_inconsistency = removed.as_ref().and_then(|directions| {
        crate::penalty_invariance::invariance_residual_2norm(
            hessian_rho,
            outer_gradient,
            directions,
        )
    });
    // Nothing judged, nothing decomposed: the eigensolver made no error.
    let eigensolver_backward_error = if judged_dimension == 0 {
        0.0
    } else {
        eigenpair_backward_error_bound(work, &judged_eigenvalues, &judged_eigenvectors)?
            .resolution()
    };
    let mut measured_hessian_error = vec![gam_linalg::curvature_resolution::MeasuredHessianError::new(
        "eigensolver backward error",
        eigensolver_backward_error,
    )];
    // Whatever the caller measured on the SAME matrix at the same point. The
    // assembly's own error is not visible from inside this function -- it only
    // ever sees the finished matrix -- so a caller that holds an exactly-zero
    // identity about the assembly (the symmetrization defect, say) hands it in
    // here rather than throwing it away.
    measured_hessian_error.extend_from_slice(caller_measured_hessian_error);
    if let Some(value) = assembly_inconsistency {
        measured_hessian_error.push(
            gam_linalg::curvature_resolution::MeasuredHessianError::new(
                "penalty-map invariance residual |T'(H_rho - diag(g_rho))T|_2",
                value,
            ),
        );
    }
    let curvature_resolution =
        gam_linalg::curvature_resolution::CurvatureResolution::analytic_weyl_from_components(
            &measured_hessian_error,
        )
        .map_err(|error| error.to_string())?;
    let zero_bound = curvature_resolution.resolution();

    let mut eigenvalues = Array1::<f64>::zeros(n);
    let mut eigenvectors = Array2::<f64>::zeros((n, n));
    for column in 0..deflated_dimension {
        let direction = removed
            .as_ref()
            .expect("a deflated dimension implies a removed subspace")
            .column(column)
            .to_owned();
        eigenvalues[column] = direction.dot(&hessian_rho.dot(&direction));
        eigenvectors.column_mut(column).assign(&direction);
    }
    for (offset, &index) in railed.iter().enumerate() {
        let column = deflated_dimension + offset;
        eigenvalues[column] = hessian_rho[[index, index]];
        eigenvectors[[index, column]] = 1.0;
    }
    for index in 0..judged_dimension {
        let target = unjudged_dimension + index;
        eigenvalues[target] = judged_eigenvalues[index];
        match judged.as_ref() {
            Some(basis) => eigenvectors
                .column_mut(target)
                .assign(&basis.dot(&judged_eigenvectors.column(index))),
            None => eigenvectors
                .column_mut(target)
                .assign(&judged_eigenvectors.column(index)),
        }
    }

    // The outer certificate's EXACT chain-rule term along eigenvector `v`:
    // `Σ_k |g_k| v_k²`, the magnitude of `diag(g_rho)`'s Rayleigh quotient
    // there. Not a resolution — one of the two exact terms of
    // `H_rho = diag(lambda) H_lambda diag(lambda) + diag(g_rho)`.
    let chain_rule_term = |i: usize| -> f64 {
        if outer_gradient.is_empty() {
            return 0.0;
        }
        let v = eigenvectors.column(i);
        let mut term = 0.0_f64;
        for k in 0..n {
            term += outer_gradient[k].abs() * v[k] * v[k];
        }
        if term.is_finite() { term } else { 0.0 }
    };

    // Identification floor: a direction counts as ACTIVE only if its curvature
    // clears BOTH the chain-rule scale and the resolution, so `max` is the
    // right combination here — this asks "is this positive curvature a
    // measurement?", and either bar failing means it is not.
    let direction_floor = |i: usize| -> f64 {
        let term = chain_rule_term(i);
        if term > zero_bound { term } else { zero_bound }
    };

    // Refusal bar: the SUM, not the max (#2748). The certificate accepts rho-hat by testing
    // that `H + diag(|g|)` is PSD to its own curvature resolution `r`, i.e.
    // `λ_min(H + diag|g|) ≥ −r`. Along an eigenvector of `H` that reads
    //
    //     σ  ≥  −( Σ_k |g_k| v_k²  +  r )
    //
    // The two are ADDED because they are different mechanisms: the chain rule contributes
    // exactly `Σ_k g_k v_k²` and the assembly error up to `‖δH‖₂`. Their maximum would refuse
    // points the certificate accepts.
    let refusal_bar = |i: usize| -> f64 { chain_rule_term(i) + zero_bound };

    for i in unjudged_dimension..n {
        let sigma = eigenvalues[i];
        let floor = refusal_bar(i);
        if sigma < -floor {
            let components = measured_hessian_error
                .iter()
                .map(|component| component.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "rho Hessian has negative curvature {sigma:.3e} below the outer certificate's own \
                 bar {floor:.3e} on that direction -- the sum of the EXACT chain-rule term \
                 {:.3e} of `H_rho = diag(lambda) H_lambda diag(lambda) + diag(g_rho)` (not a \
                 resolution: one of the two exact terms) and the curvature resolution of an \
                 analytically-formed eigenvalue, which is Weyl's ||dH||_2, measured here as \
                 {curvature_resolution} from [{components}] \
                 -- #2690, #2748); the penalty map certified {expected_structural_nullity} null \
                 direction(s) and {deflated_dimension} were deflated and {railed_dimension} \
                 railed axis/axes excluded before judging, so the direction above was judged; \
                 the outer loop certified this point as a minimum, \
                 and the curvature is larger than everything this assembly's own exactly-zero \
                 identities say it could have got wrong, so this is a genuine contradiction \
                 rather than an unresolvable direction",
                chain_rule_term(i),
            ));
        }
    }

    // The pseudo-inverse and its projector are accumulated in the coordinates
    // the spectrum was taken in (`work`), where they are certified below, and
    // lifted to ρ afterwards.
    let mut work_inverse = Array2::<f64>::zeros((judged_dimension, judged_dimension));
    let mut work_projector = Array2::<f64>::zeros((judged_dimension, judged_dimension));
    let mut active_columns = Vec::with_capacity(judged_dimension);
    let mut classifications = Vec::with_capacity(n);
    let mut active_rank = 0usize;
    let mut structural_zero = 0usize;
    let mut below_gradient_floor = 0usize;
    let mut unresolvable_curvature = 0usize;
    let mut railed_count = 0usize;

    for i in 0..n {
        let sigma = eigenvalues[i];
        let floor = direction_floor(i);
        let class = if i < deflated_dimension {
            // #2676: this direction is not judged at all. Its curvature is
            // `sum_k g_k t_k^2` by the chain rule and by nothing else, so
            // `sigma > floor`, `|sigma| <= zero_bound` and `sigma < -floor`
            // are three readings of one rounding residual. It IS the penalty
            // map's certified null, so it is accounted as one.
            EigenClassification::StructuralZero
        } else if i < unjudged_dimension {
            // A railed axis: a boundary estimate with `J e_k = 0`, excluded
            // from the verdict exactly as the certificate excluded it.
            EigenClassification::Railed
        } else if sigma > floor {
            EigenClassification::Active
        } else if sigma.abs() <= zero_bound {
            // Under the MEASURED resolution of this matrix, which can carry an assembly error
            // (#2748). A direction excused by resolution is not one the penalty map certified.
            EigenClassification::UnresolvableCurvature
        } else {
            EigenClassification::BelowGradientFloor
        };
        classifications.push(class);
        match class {
            EigenClassification::Active => {
                active_rank += 1;
                let inv_lambda = 1.0 / sigma;
                if !inv_lambda.is_finite() {
                    return Err(format!(
                        "positive rho curvature {sigma:.3e} has an unrepresentable reciprocal"
                    ));
                }
                // Active implies judged: `i ≥ unjudged_dimension`.
                let judged_column = i - unjudged_dimension;
                active_columns.push(judged_column);
                let v = judged_eigenvectors.column(judged_column);
                for row in 0..judged_dimension {
                    for col in 0..judged_dimension {
                        work_inverse[[row, col]] += inv_lambda * v[row] * v[col];
                        work_projector[[row, col]] += v[row] * v[col];
                    }
                }
            }
            EigenClassification::StructuralZero => structural_zero += 1,
            EigenClassification::BelowGradientFloor => below_gradient_floor += 1,
            EigenClassification::UnresolvableCurvature => unresolvable_curvature += 1,
            EigenClassification::Railed => railed_count += 1,
        }
    }
    // The penalty map certifies HOW MANY directions must be null; it cannot say which eigenpair
    // each one lands on, and once a rail saturates, a structural zero and a saturation null are
    // indistinguishable by magnitude. So the identity to enforce is that the Hessian exhibits
    // AT LEAST the certified number of null directions: fewer contradicts the penalty map, more
    // is a saturated rail, a property of this ρ̂. Every non-active direction, whatever excused
    // it, is a candidate for the certified null, a railed axis included.
    let identified_null =
        structural_zero + below_gradient_floor + unresolvable_curvature + railed_count;
    if identified_null < expected_structural_nullity {
        return Err(format!(
            "rho Hessian has only {identified_null} null direction(s) ({structural_zero} certified by the penalty map, {unresolvable_curvature} under the measured curvature resolution {curvature_resolution}, {below_gradient_floor} under the outer gradient floor, {railed_count} railed), but the penalty map certifies {expected_structural_nullity}"
        ));
    }

    // Every direction is resolvable: the Cholesky-certified inverse of a strictly positive
    // definite ρ-Hessian.
    if active_rank == n {
        let certified = gam_linalg::utils::certified_spd_inverse(
            hessian_rho,
            RHO_HESSIAN_ASSEMBLY,
            "unperturbed rho Hessian",
        )
        .map_err(|error| error.to_string())?;
        return Ok(InvertedRhoHessian {
            inverse: certified.into_inverse(),
            active_rank: n,
            structural_zero: 0,
            below_gradient_floor: 0,
            unresolvable_curvature: 0,
            railed: 0,
            used_structural_pseudoinverse: false,
            curvature_resolution: zero_bound,
            eigenvalues,
            eigenvectors,
            classifications,
        });
    }

    // Nothing was judged, so nothing was inverted: `V_ρ = 0` exactly and there
    // is no product to certify.
    if judged_dimension == 0 {
        return Ok(InvertedRhoHessian {
            inverse: Array2::<f64>::zeros((n, n)),
            active_rank,
            structural_zero,
            below_gradient_floor,
            unresolvable_curvature,
            railed: railed_count,
            used_structural_pseudoinverse: true,
            curvature_resolution: zero_bound,
            eigenvalues,
            eigenvectors,
            classifications,
        });
    }
    // Certify `H V = P` in the coordinates the spectrum was taken in: the ρ coordinates without
    // a deflation, the judged complement with one. The lifted eigenvectors satisfy
    // `(Z'HZ)u = σu`, so `H(Zu)` retains an invariance-block component of size
    // `‖Q'HZ‖ = ‖Q' diag(g) Z‖`, the chain-rule term again, since `Q'·diag(λ)H_λ = 0` on the
    // certified null. Certifying the ρ-space product would re-test the gradient.
    let matrix_max_abs = gam_linalg::utils::validate_finite_symmetric_matrix(
        work,
        // Either the caller's mirrored ρ-Hessian or its judged-subspace
        // compression, which `compress_to_judged_subspace` symmetrizes.
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        "structurally singular rho Hessian",
    )
    .map_err(|error| error.to_string())?;
    let certificate_band = structural_pseudo_inverse_band(
        work,
        matrix_max_abs,
        &judged_eigenvalues,
        &judged_eigenvectors,
        &active_columns,
    )?;
    let residual = work.dot(&work_inverse) - &work_projector;
    gam_linalg::utils::certify_linear_system_residual(
        judged_dimension,
        matrix_max_abs,
        &work_projector,
        &work_inverse,
        &residual,
        certificate_band,
        "rho-Hessian structural pseudoinverse",
    )
    .map_err(|error| error.to_string())?;
    // Certified first, then lifted and projected onto the symmetric matrices:
    // the pseudo-inverse is symmetric, so the projected error `(E + Eᵀ)/2` is
    // no larger than `E`.
    let mut inverse = match judged.as_ref() {
        Some(basis) => basis.dot(&work_inverse).dot(&basis.t()),
        None => work_inverse,
    };
    gam_linalg::matrix::symmetrize_in_place(&mut inverse);

    Ok(InvertedRhoHessian {
        inverse,
        active_rank,
        structural_zero,
        below_gradient_floor,
        unresolvable_curvature,
        railed: railed_count,
        used_structural_pseudoinverse: true,
        curvature_resolution: zero_bound,
        eigenvalues,
        eigenvectors,
        classifications,
    })
}

/// Relative-defect ceiling under which a pair is reported as a NEAR degeneracy in
/// `[INDEF-HESS]` diagnostics, the `near_degenerate_not_an_invariance` line (#2676). Purely a
/// reporting bound: no verdict is taken on it. The EXACT case is decided at the residual norm's
/// own arithmetic floor `sqrt(block_dim^2) * EPSILON`.
const INDEF_HESS_NEAR_DEGENERACY_DEFECT: f64 = 1e-1;

/// How much of the dominant-negative eigenvector must lie on a pair's
/// antisymmetric direction before the pair is named as its cause. `1/sqrt(2)`
/// is the value that direction takes when the eigenvector IS the pair's
/// antisymmetric direction and nothing else, so this admits any eigenvector at
/// least half-aligned with it in energy.
const INDEF_HESS_ANTISYMMETRIC_ALIGNMENT: f64 = 0.5;

/// Penalty-count crossover at which the [INDEF-HESS] pair dump switches from
/// the full O(k²) grid to top-3 pairs only. Bounds log volume on large-scale
/// rho_dim while keeping the per-pair detail useful for small models.
const INDEF_HESS_PAIR_DUMP_GRID_MAX_K: usize = 16;

/// Number of smallest-defect pairs to dump when
/// `n_pen > INDEF_HESS_PAIR_DUMP_GRID_MAX_K`.
const INDEF_HESS_PAIR_DUMP_TOP_N: usize = 3;

/// Diagnostic emitted whenever the post-fit rho-Hessian has at least one non-identified
/// direction (active_rank < n). Reports the eigendecomposition, the dominant-negative
/// eigenvector, per-eigenpair classification, and the pairwise proportionality DEFECT
/// `delta_ij = min_c ||S_j - c S_i||_F / ||S_i||_F`. The cosine would hide it:
/// `1 - cos = delta^2 / 2` loses every digit of a defect under `sqrt(EPSILON)` (#2676).
///
/// * `structural_redundancy_detected`: `delta` at the residual norm's own arithmetic floor
///   `sqrt(block_dim^2) * EPSILON`. The criterion IS exactly constant along the pair's
///   antisymmetric direction and the certificate deflates it.
/// * `near_degenerate_not_an_invariance`: `delta` measurably above that floor. The criterion
///   carries genuine curvature of order `delta^2` there, the penalty map certifies nothing, and
///   a negative curvature is a question of resolution.
///
/// When the penalty count exceeds 16, only the three smallest-defect pairs are dumped instead
/// of the full O(k²) grid.
///
/// `outer_gradient` (empty when unavailable) splits each `sigma_i` into
/// `reparam_i = sum_k g_k v_k^2`, the chain-rule term of `rho = log(lambda)` (see
/// [`invert_identified_rho_hessian`]), and `intrinsic_i = sigma_i - reparam_i`, the Rayleigh
/// quotient of `diag(lambda) H_lambda diag(lambda)`, the only part whose sign is a statement
/// about the criterion.
fn dump_indefinite_rho_hessian_diagnostic(
    hessian_rho: &Array2<f64>,
    final_rho: &Array1<f64>,
    canonical: &[gam_terms::construction::CanonicalPenalty],
    inverted: Option<&InvertedRhoHessian>,
    outer_gradient: &Array1<f64>,
) {
    // Everything below exists only to be logged at debug level: an
    // eigendecomposition and `O(K² block²)` pair traces nobody reads otherwise.
    let k = hessian_rho.nrows();
    if k == 0 || !log::log_enabled!(log::Level::Debug) {
        return;
    }

    // Reuse the eigendecomposition already computed by the inverter when present
    // (the slow path always populates it). Only recompute on the rare paths
    // where the diagnostic is called without an `InvertedRhoHessian` (e.g. the
    // eigendecomposition-failed bail in `compute_smoothing_correction`).
    let (eigenvalues_owned, eigenvectors_owned);
    let (eigenvalues_ref, eigenvectors_ref) = match inverted {
        Some(inv) if !inv.eigenvalues.is_empty() && !inv.eigenvectors.is_empty() => {
            (&inv.eigenvalues, &inv.eigenvectors)
        }
        _ => match hessian_rho.eigh(faer::Side::Lower) {
            Ok((evals, evecs)) => {
                eigenvalues_owned = evals;
                eigenvectors_owned = evecs;
                (&eigenvalues_owned, &eigenvectors_owned)
            }
            Err(err) => {
                log::debug!("[INDEF-HESS] eigendecomposition failed: {err}");
                return;
            }
        },
    };

    log::debug!("[INDEF-HESS] rho={:?}", final_rho.as_slice().unwrap_or(&[]),);
    if let Some(inv) = inverted {
        let deflated = inv
            .classifications
            .iter()
            .take_while(|class| matches!(class, EigenClassification::StructuralZero))
            .count();
        if deflated > 0 {
            log::debug!(
                "[INDEF-HESS] the leading {deflated} direction(s) below may be the penalty map's \
                 certified invariance, DEFLATED before any test (#2676): for those, the reported \
                 value is the Rayleigh quotient `t' H t = sum_k g_k t_k^2` -- a chain-rule term, \
                 not a curvature measurement"
            );
        }
    }
    log::debug!(
        "[INDEF-HESS] eigenvalues={:?}",
        eigenvalues_ref.as_slice().unwrap_or(&[]),
    );
    if let Some(inv) = inverted {
        log::debug!(
            "[INDEF-HESS] active_rank={}/{} structural_zero={} unresolvable_curvature={} below_gradient_floor={} curvature_resolution={:.3e}",
            inv.active_rank,
            k,
            inv.structural_zero,
            inv.unresolvable_curvature,
            inv.below_gradient_floor,
            inv.curvature_resolution,
        );
        if !inv.classifications.is_empty() {
            let labels: Vec<&'static str> = inv
                .classifications
                .iter()
                .map(|c| match c {
                    EigenClassification::Active => "A",
                    EigenClassification::UnresolvableCurvature => "R",
                    EigenClassification::StructuralZero => "Z",
                    EigenClassification::BelowGradientFloor => "G",
                    EigenClassification::Railed => "B",
                })
                .collect();
            log::debug!(
                "[INDEF-HESS] classifications={:?} (A=active; Z=certified null of the penalty \
                 map, excused by STRUCTURE; R=under the measured curvature resolution ||dH||_2, \
                 excused by RESOLUTION; G=under the outer loop's own gradient floor, i.e. a \
                 saturation null, excused by the CHAIN RULE; B=a railed coordinate axis, a \
                 boundary estimate the certificate did not judge)",
                labels,
            );
        }
    }

    let mut neg_idx = 0usize;
    let mut min_eig = f64::INFINITY;
    for (i, &v) in eigenvalues_ref.iter().enumerate() {
        if v < min_eig {
            min_eig = v;
            neg_idx = i;
        }
    }
    let v_neg = eigenvectors_ref.column(neg_idx);
    // `.to_vec()`, not `.as_slice()`: an eigenvector is a COLUMN of a row-major `Array2`, so it
    // is not contiguous for k > 1. The minimum eigenvalue may be positive.
    log::debug!(
        "[INDEF-HESS] min_eigenvalue={:.4e} min_eigenvector={:?}",
        min_eig,
        v_neg.to_vec(),
    );

    // Split each eigenvalue into the chain-rule term and the intrinsic
    // curvature (see this function's doc, #2676). Without the gradient the
    // split cannot be formed, and the gate's decision boundary is invisible.
    if outer_gradient.len() == k {
        let mut sigma = Vec::with_capacity(k);
        let mut reparam = Vec::with_capacity(k);
        let mut intrinsic = Vec::with_capacity(k);
        let mut floor = Vec::with_capacity(k);
        for i in 0..k {
            let v = eigenvectors_ref.column(i);
            let mut signed = 0.0_f64;
            let mut absolute = 0.0_f64;
            for c in 0..k {
                let w = v[c] * v[c];
                signed += outer_gradient[c] * w;
                absolute += outer_gradient[c].abs() * w;
            }
            sigma.push(eigenvalues_ref[i]);
            reparam.push(signed);
            intrinsic.push(eigenvalues_ref[i] - signed);
            floor.push(absolute);
        }
        log::debug!(
            "[INDEF-HESS] outer_gradient={:?}",
            outer_gradient.to_vec(),
        );
        log::debug!(
            "[INDEF-HESS] reparam_split sigma={sigma:?} reparam=sum_k g_k v_k^2={reparam:?} \
             intrinsic=sigma-reparam={intrinsic:?} gradient_floor=sum_k |g_k| v_k^2={floor:?} \
             (a certified-null direction has intrinsic == 0 EXACTLY, so |sigma| == floor and \
             the gate's boundary runs through it; see #2676)"
        );
    } else {
        log::debug!(
            "[INDEF-HESS] outer_gradient unavailable ({} of {k} coordinate(s)); the \
             reparameterisation split sigma = intrinsic + sum_k g_k v_k^2 cannot be formed, \
             and every per-direction floor collapsed to the eigensolver backward error (#2676)",
            outer_gradient.len(),
        );
    }

    let n_pen = canonical.len();
    let mut tr_aa = vec![0.0_f64; n_pen];
    for i in 0..n_pen {
        let local = &canonical[i].local;
        let mut s = 0.0;
        for r in 0..local.nrows() {
            for c in 0..local.ncols() {
                s += local[[r, c]] * local[[r, c]];
            }
        }
        tr_aa[i] = s;
    }
    log::debug!(
        "[INDEF-HESS] penalty_count={} ranges={:?} ranks={:?}",
        n_pen,
        (0..n_pen)
            .map(|i| (canonical[i].col_range.start, canonical[i].col_range.end))
            .collect::<Vec<_>>(),
        (0..n_pen).map(|i| canonical[i].rank()).collect::<Vec<_>>(),
    );

    // Collect compatible pairs with their proportionality DEFECT (#2676), formed directly from
    // the residual, never through `1 - cos`.
    struct PairDefect {
        i: usize,
        j: usize,
        defect: f64,
        scale: f64,
        antisym_proj: f64,
    }
    let mut pairs: Vec<PairDefect> = Vec::new();
    for i in 0..n_pen {
        for j in (i + 1)..n_pen {
            let ci = &canonical[i];
            let cj = &canonical[j];
            if ci.col_range != cj.col_range {
                continue;
            }
            let local_i = &ci.local;
            let local_j = &cj.local;
            let mut dot = 0.0;
            for r in 0..local_i.nrows() {
                for c in 0..local_i.ncols() {
                    dot += local_i[[r, c]] * local_j[[r, c]];
                }
            }
            let (defect, scale) = if tr_aa[i] > 0.0 && tr_aa[j] > 0.0 {
                let scale = dot / tr_aa[i];
                let mut residual_sq = 0.0;
                for r in 0..local_i.nrows() {
                    for c in 0..local_i.ncols() {
                        let residual = local_j[[r, c]] - scale * local_i[[r, c]];
                        residual_sq += residual * residual;
                    }
                }
                ((residual_sq / tr_aa[i]).sqrt(), scale)
            } else {
                (f64::NAN, f64::NAN)
            };
            let antisym_proj = if v_neg.len() == n_pen {
                (v_neg[i] - v_neg[j]) / std::f64::consts::SQRT_2
            } else {
                f64::NAN
            };
            pairs.push(PairDefect {
                i,
                j,
                defect,
                scale,
                antisym_proj,
            });
        }
    }

    // Headline: structural redundancy detection. Pair defect at the residual
    // norm's own arithmetic floor AND the dominant-negative eigenvector's
    // top-2 absolute components on indices (i, j) with opposite signs.
    if min_eig < 0.0 && v_neg.len() == n_pen {
        for p in &pairs {
            let entries = canonical[p.i].local.len() as f64;
            if !(p.defect <= entries.sqrt() * f64::EPSILON) {
                continue;
            }
            let mut indexed: Vec<(usize, f64)> = v_neg
                .iter()
                .enumerate()
                .map(|(idx, &val)| (idx, val))
                .collect();
            indexed.sort_by(|a, b| {
                b.1.abs()
                    .partial_cmp(&a.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if indexed.len() < 2 {
                continue;
            }
            let top0 = indexed[0].0;
            let top1 = indexed[1].0;
            let (a, b) = if top0 == p.i && top1 == p.j {
                (indexed[0].1, indexed[1].1)
            } else if top0 == p.j && top1 == p.i {
                (indexed[1].1, indexed[0].1)
            } else {
                continue;
            };
            if a * b >= 0.0 {
                continue;
            }
            log::debug!(
                "[INDEF-HESS] structural_redundancy_detected pair=({},{}) relative_defect={:.6e} \
                 best_scale={:.6e} antisym_proj={:.4e} (proportional to the arithmetic that \
                 formed them, so the criterion IS exactly constant along this direction)",
                p.i,
                p.j,
                p.defect,
                p.scale,
                p.antisym_proj,
            );
            break;
        }
    }

    // A near-degenerate pair that is NOT an invariance (#2676): its defect is small enough to
    // make the outer Hessian near-singular along the antisymmetric direction, and large enough
    // that the criterion carries genuine curvature there and nothing is deflated.
    if min_eig < 0.0 && v_neg.len() == n_pen {
        for p in &pairs {
            let entries = canonical[p.i].local.len() as f64;
            let arithmetic_floor = entries.sqrt() * f64::EPSILON;
            if !(p.defect > arithmetic_floor)
                || !(p.defect <= INDEF_HESS_NEAR_DEGENERACY_DEFECT)
                || p.antisym_proj.abs() < INDEF_HESS_ANTISYMMETRIC_ALIGNMENT
            {
                continue;
            }
            log::debug!(
                "[INDEF-HESS] near_degenerate_not_an_invariance pair=({},{}) \
                 relative_defect={:.6e} arithmetic_floor={arithmetic_floor:.6e} \
                 antisym_proj={:.4e} — this pair is MEASURABLY distinct ({:.3e}x the floor), so \
                 the criterion is NOT constant along their antisymmetric direction, the penalty \
                 map certifies NOTHING here, and no direction is deflated. A negative curvature \
                 on this direction is a resolution question, not a structure one (#2676)",
                p.i,
                p.j,
                p.defect,
                p.antisym_proj,
                p.defect / arithmetic_floor,
            );
            break;
        }
    }

    // Cap output: dump the full grid when small, otherwise only the N smallest
    // defects — the near-proportional end is the informative one.
    if n_pen <= INDEF_HESS_PAIR_DUMP_GRID_MAX_K {
        for p in &pairs {
            log::debug!(
                "[INDEF-HESS] pair=({},{}) relative_defect={:.6e} best_scale={:.6e} tr_ii={:.4e} tr_jj={:.4e} v_neg[i]-v_neg[j]/sqrt2={:.4e}",
                p.i,
                p.j,
                p.defect,
                p.scale,
                tr_aa[p.i],
                tr_aa[p.j],
                p.antisym_proj,
            );
        }
        // Pairs of different ranges are not logged, which keeps the diagnostic O(k).
    } else {
        let mut top: Vec<&PairDefect> = pairs.iter().filter(|p| p.defect.is_finite()).collect();
        top.sort_by(|a, b| {
            a.defect
                .partial_cmp(&b.defect)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for p in top.iter().take(INDEF_HESS_PAIR_DUMP_TOP_N) {
            log::debug!(
                "[INDEF-HESS] top_pair=({},{}) relative_defect={:.6e} best_scale={:.6e} tr_ii={:.4e} tr_jj={:.4e} v_neg[i]-v_neg[j]/sqrt2={:.4e}",
                p.i,
                p.j,
                p.defect,
                p.scale,
                tr_aa[p.i],
                tr_aa[p.j],
                p.antisym_proj,
            );
        }
    }
}

/// The smoothing correction of a covariance that is averaged over every smoothing parameter, on the
/// variance scale ([`crate::strength_average`]). `scale` is the coefficients' covariance scale, and
/// `profiled` holds the degrees of freedom of a scale that was estimated from the penalized deviance.
pub(crate) fn averaged_smoothing_correction(
    reml_state: &RemlState<'_>,
    fit: &pirls::PirlsResult,
    strengths: &Array1<f64>,
    scale: f64,
    profiled: Option<f64>,
    hessian: &Array2<f64>,
    inverse: &Array2<f64>,
    rho_covariance: &Array2<f64>,
) -> Result<Array2<f64>, EstimationError> {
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
    // The data's part is assembled and not read off as `H − S`: a penalty at its limit is larger
    // than the data by more than the digits of the difference.
    let (gram, response) = match (reml_state.gaussian_fixed_cache_if_eligible(), &fit.firth) {
        (Some(data), _) => (data.xtwx_orig.clone(), data.xtwy_orig.clone()),
        (None, pirls::FirthDiagnostics::Inactive) => {
            let design = reml_state.x();
            let weights =
                gam_linalg::matrix::FiniteSignedWeightsView::try_new(fit.finalweights.view())
                    .map_err(failed)?;
            let gram = gam_linalg::matrix::LinearOperator::xt_diag_x_signed_op(design, weights)
                .map_err(failed)?;
            let response =
                gram.dot(&beta) + design.transpose_vector_multiply(&fit.likelihood_score());
            (gram, response)
        }
        // The curvature of the Firth term is not in the row weights, so the difference stays, and
        // with it the digits it loses at a limit.
        (None, pirls::FirthDiagnostics::Active { .. }) => {
            let mut gram = hessian.clone();
            for (penalty, &strength) in penalties.iter().zip(strengths) {
                let columns = penalty.col_range.clone();
                gram.slice_mut(s![columns.clone(), columns]).scaled_add(-strength, &penalty.local);
            }
            (gram, hessian.dot(&beta) - &gradient)
        }
    };
    let noise = match profiled {
        Some(degrees) => NoiseVariance::Profiled {
            estimate: scale,
            // At the coefficients the constraints leave out, where the gradient is zero.
            deviance: fit.deviance + fit.stable_penalty_term
                - gradient.dot(&inverse.dot(&gradient)),
            degrees,
            floor: reml_state.gaussian_dp_floor_scale(),
        },
        None => NoiseVariance::Known(scale),
    };
    QuadraticFit {
        gram: &gram,
        response: &response,
        penalties: &penalties,
        strengths,
        noise,
    }
    .smoothing_correction(inverse, rho_covariance)
    .map_err(failed)
}

/// `outer_gradient` is the outer loop's residual gradient at the certified ρ̂,
/// per coordinate (empty when unavailable). It is the resolution floor the
/// ρ-Hessian's definiteness must be judged against — see
/// [`invert_identified_rho_hessian`] and #2428.
///
/// `railed` names the ρ coordinates the outer certificate railed (empty when
/// none): they are boundary estimates with `∂β̂/∂ρ_k = 0`, excluded from the
/// ρ-Hessian's verdict exactly as the certificate excluded them — see
/// [`invert_identified_rho_hessian_off_railed`].
pub(crate) fn compute_smoothing_correction(
    reml_state: &RemlState<'_>,
    final_rho: &Array1<f64>,
    lambdas: &Array1<f64>,
    final_fit: &pirls::PirlsResult,
    outer_gradient: &Array1<f64>,
    railed: &[usize],
    outer_hessian: Option<&Array2<f64>>,
    caller_measured_hessian_error: &[gam_linalg::curvature_resolution::MeasuredHessianError],
) -> SmoothingCorrectionComputation {
    use gam_linalg::faer_ndarray::FaerCholesky;

    let n_rho = final_rho.len();
    if n_rho == 0 {
        return SmoothingCorrectionComputation {
            factor: None,
            rho_covariance: None,
            active_rank: None,
            status: SmoothingCorrectionStatus::NotApplicableNoSmoothingParameters,
        };
    }

    let n_coeffs_trans = final_fit.beta_transformed.len();
    // The mode response `dβ̂/dρ_k = −H⁻¹λ_k S̃_k β̂` and the penalty map's
    // invariance read the penalties `H` carries, `S̃_k = Π S_k Π` (#2454, #2901).
    // On `y ~ s(x) + s(x, g, bs='fs')` (seed 0) the raw roots moved the fs
    // coordinate's response by 1.79e4 against a response of 1.09e-6.
    let applied_penalties = match final_fit.reparam_result.applied_penalties() {
        Ok(penalties) => penalties,
        Err(error) => {
            return SmoothingCorrectionComputation {
                factor: None,
                rho_covariance: None,
                active_rank: None,
                status: SmoothingCorrectionStatus::Unavailable(
                    SmoothingCorrectionUnavailable::PenaltyStructure {
                        error: error.to_string(),
                    },
                ),
            };
        }
    };
    let ct = &applied_penalties;
    if lambdas.len() != n_rho || ct.len() != n_rho {
        return SmoothingCorrectionComputation {
            factor: None,
            rho_covariance: None,
            active_rank: None,
            status: SmoothingCorrectionStatus::Unavailable(
                SmoothingCorrectionUnavailable::PenaltyDimension {
                    rho: n_rho,
                    lambdas: lambdas.len(),
                    canonical_penalties: ct.len(),
                },
            ),
        };
    }
    // #2676: the SAME object supplies the certified nullity COUNT and the subspace itself.
    //
    // The invariance is read in the ORIGINAL frame, from the block-local `S̃_k = Π S_k Π` the
    // criterion applies there. `null(w ↦ Σ w_k A_k)` and the Gram `⟨A_i, A_j⟩` are invariant
    // under the orthogonal congruence by `Qs` (`S_k ↦ QsᵀS_kQs`), so this is the same subspace,
    // but the rotated penalties are dense, and their double-double Gram costs `O(K² p²)`
    // against `O(Σ_overlapping block²)`.
    let original_applied = match crate::estimate::reml::applied_canonical_penalties_for(
        &final_fit.reparam_result,
        &reml_state.canonical_penalties,
    ) {
        Ok(penalties) => penalties,
        Err(error) => {
            return SmoothingCorrectionComputation {
                factor: None,
                rho_covariance: None,
                active_rank: None,
                status: SmoothingCorrectionStatus::Unavailable(
                    SmoothingCorrectionUnavailable::PenaltyStructure {
                        error: error.to_string(),
                    },
                ),
            };
        }
    };
    if original_applied.len() != n_rho {
        return SmoothingCorrectionComputation {
            factor: None,
            rho_covariance: None,
            active_rank: None,
            status: SmoothingCorrectionStatus::Unavailable(
                SmoothingCorrectionUnavailable::PenaltyDimension {
                    rho: n_rho,
                    lambdas: lambdas.len(),
                    canonical_penalties: original_applied.len(),
                },
            ),
        };
    }
    let invariance =
        match crate::penalty_invariance::PenaltyMapInvariance::from_canonical_penalties(
            &original_applied,
            reml_state.p,
        ) {
            Ok(invariance) => invariance,
            Err(error) => {
                return SmoothingCorrectionComputation {
                    factor: None,
                    rho_covariance: None,
                    active_rank: None,
                    status: SmoothingCorrectionStatus::Unavailable(
                        SmoothingCorrectionUnavailable::PenaltyStructure { error },
                    ),
                };
            }
        };
    let structural_nullity = invariance.dimension();
    let lifted_invariance = invariance.theta_directions(lambdas, n_rho);

    // Step 1: Compute the Jacobian J = d(beta)/d(rho) in transformed space.
    //
    // Exact implicit-function identity at the inner optimum:
    //   dβ̂/dρ_k = -H^{-1}(S_k^ρ β̂),   S_k^ρ = λ_k S_k,
    //   λ_k = exp(ρ_k).
    //
    // In transformed coordinates with root penalties S_k = R_kᵀR_k:
    //   S_k β̂ = R_kᵀ(R_k β̂),
    // so each Jacobian column is one linear solve with H.

    // `J[:,k] = dβ̂/dρ_k` uses the Jacobian of the stationarity system the fit solved:
    // `H = X'W_HX + S` without Firth, `H_total = H - d²Phi/dβ²` with it.
    let h_trans = match reml_state.objective_innerhessian(final_rho) {
        Ok(hessian) => hessian,
        Err(error) => {
            return SmoothingCorrectionComputation {
                factor: None,
                rho_covariance: None,
                active_rank: None,
                status: SmoothingCorrectionStatus::Unavailable(
                    SmoothingCorrectionUnavailable::ObjectiveInnerHessian {
                        error: error.to_string(),
                    },
                ),
            };
        }
    };

    // The IFT solve below feeds length-`n_coeffs_trans` right-hand sides into
    // the Cholesky factor of `h_trans`, and faer asserts `rhs.len() == factor.n()`.
    // A Hessian that does not match the coefficient dimension (e.g. a degenerate
    // 0×0 placeholder from a geometry backend that failed to materialize a real
    // dense inner Hessian) would otherwise abort the whole fit inside the solve.
    if h_trans.nrows() != n_coeffs_trans || h_trans.ncols() != n_coeffs_trans {
        log::debug!(
            "smoothing-correction inner Hessian shape {}x{} does not match coefficient dimension {}; skipping.",
            h_trans.nrows(),
            h_trans.ncols(),
            n_coeffs_trans
        );
        return SmoothingCorrectionComputation {
            factor: None,
            rho_covariance: None,
            active_rank: None,
            status: SmoothingCorrectionStatus::Unavailable(
                SmoothingCorrectionUnavailable::InnerHessianDimension {
                    rows: h_trans.nrows(),
                    cols: h_trans.ncols(),
                    coefficients: n_coeffs_trans,
                },
            ),
        };
    }

    // Factor the Hessian for solving. When its strict Cholesky refuses, the IFT
    // solve is taken on the identified subspace post-fit inference uses: each
    // column of G_ρ is λ_k·S_k β, which lies in range(S_k) and so is
    // orthogonal to null(H), where the min-norm solve is exact (#2901 V22).
    let h_chol;
    let identified_inverse;
    let sensitivity = match h_trans.cholesky(faer::Side::Lower) {
        Ok(factor) => {
            h_chol = factor;
            crate::sensitivity::FitSensitivity::from_faer_cholesky(&h_chol)
        }
        Err(cholesky_error) => {
            match super::identified_hessian::IdentifiedHessianInverse::from_dense(
                &h_trans,
                final_fit.reparam_result.e_transformed.nrows(),
            ) {
                Ok(inverse) => {
                    identified_inverse = inverse;
                    identified_inverse.sensitivity()
                }
                Err(identified_error) => {
                    log::debug!(
                        "smoothing-correction inner Hessian refused its strict Cholesky \
                         ({cholesky_error:?}) and its identified subspace ({identified_error}); \
                         skipping."
                    );
                    return SmoothingCorrectionComputation {
                        factor: None,
                        rho_covariance: None,
                        active_rank: None,
                        status: SmoothingCorrectionStatus::Unavailable(
                            SmoothingCorrectionUnavailable::InnerHessianNotPositiveDefinite,
                        ),
                    };
                }
            }
        }
    };

    let beta_trans = final_fit.beta_transformed.as_ref();
    // Build the stationarity-gradient derivative matrix G_ρ where column k is
    // ∂g(β,ρ)/∂ρ_k = λ_k S_k β, then delegate the IFT solve
    // dβ/dρ = -H⁻¹G_ρ to the canonical evidence helper.
    let mut dg_drho_trans = Array2::<f64>::zeros((n_coeffs_trans, n_rho));
    for k in 0..n_rho {
        let cp = &ct[k];
        if cp.rank() == 0 {
            continue;
        }
        // S_k β — block-local: R^T (R β[block]), embedded into p-vector.
        let r = &cp.col_range;
        let beta_block = beta_trans.slice(s![r.start..r.end]);
        let r_beta = cp.root.dot(&beta_block);
        for a in 0..cp.block_dim() {
            dg_drho_trans[[r.start + a, k]] = lambdas[k]
                * (0..cp.rank())
                    .map(|row| cp.root[[row, a]] * r_beta[row])
                    .sum::<f64>();
        }
    }
    let Some(jacobian_trans) = sensitivity.mode_response(dg_drho_trans.view()) else {
        log::debug!("IFT beta-rho sensitivity solve failed for smoothing correction; skipping.");
        return SmoothingCorrectionComputation {
            factor: None,
            rho_covariance: None,
            active_rank: None,
            status: SmoothingCorrectionStatus::Unavailable(
                SmoothingCorrectionUnavailable::SensitivitySolve,
            ),
        };
    };

    // Step 2: `V_ρ`, the inverse of the outer Hessian. Where the certificate judged one, it is
    // that matrix: a second assembly at the same ρ differs from it by rounding, and could
    // refuse a point accepted at the edge of the certificate's resolution (#2748).
    let judged = outer_hessian.filter(|judged| judged.dim() == (n_rho, n_rho));
    let mut hessian_rho = match judged.map_or_else(
        || reml_state.compute_lamlhessian_consistent_or_declared_absent(final_rho),
        |judged| Ok(Some(judged.clone())),
    ) {
        Ok(Some(h)) => h,
        Ok(None) => {
            // The criterion declares it has no outer rho-Hessian: a model property, not a
            // defect. The uncorrected covariance stands (gam#3234, gam#1561).
            log::debug!(
                "the outer criterion declares no rho-Hessian; publishing the uncorrected \
                 covariance with no smoothing correction."
            );
            return SmoothingCorrectionComputation {
                factor: None,
                rho_covariance: None,
                active_rank: None,
                status: SmoothingCorrectionStatus::Unavailable(
                    SmoothingCorrectionUnavailable::OuterHessianDeclaredAbsent,
                ),
            };
        }
        Err(err) => {
            log::debug!(
                "LAML Hessian unavailable ({}); skipping smoothing correction.",
                err
            );
            let reason = SmoothingCorrectionUnavailable::OuterHessian {
                error: err.to_string(),
            };
            return SmoothingCorrectionComputation {
                factor: None,
                rho_covariance: None,
                active_rank: None,
                status: SmoothingCorrectionStatus::Unavailable(reason),
            };
        }
    };

    // The skew part this symmetrization discards is EXACTLY zero in exact arithmetic, and
    // `H[i,j]` and `H[j,i]` are separate accumulations of the same mixed partial. What survives
    // is that assembly's error, measured on this very matrix: a certified `‖δH‖₂` component by
    // Weyl (#2748).
    let symmetrization_defect = gam_linalg::matrix::symmetrization_defect_2norm(&hessian_rho);
    gam_linalg::matrix::symmetrize_in_place(&mut hessian_rho);

    // Step 3: invert the exact, unperturbed Hessian on its explicitly
    // identified spectral subspace. A diagonal ridge would change V_rho and
    // therefore the covariance estimand while being invisible in the result.
    let inverted = match invert_identified_rho_hessian_off_railed(
        &hessian_rho,
        structural_nullity,
        outer_gradient,
        lifted_invariance.as_ref(),
        railed,
        &{
            let mut components =
                vec![gam_linalg::curvature_resolution::MeasuredHessianError::new(
                    "rho-Hessian symmetrization defect |(H - H')/2|_2",
                    symmetrization_defect,
                )];
            // #2748: whatever standard the OUTER certificate judged this same
            // matrix at this same point against, so this gate does not re-decide
            // a direction the certificate already cleared at a coarser
            // resolution.
            components.extend_from_slice(caller_measured_hessian_error);
            components
        },
    ) {
        Ok(inverse) => inverse,
        Err(error) => {
            log::debug!("Exact LAML rho-Hessian inversion failed: {error}");
            dump_indefinite_rho_hessian_diagnostic(
                &hessian_rho,
                final_rho,
                ct,
                None,
                outer_gradient,
            );
            return SmoothingCorrectionComputation {
                factor: None,
                rho_covariance: None,
                active_rank: None,
                status: SmoothingCorrectionStatus::Unavailable(
                    SmoothingCorrectionUnavailable::OuterHessianInverse { error },
                ),
            };
        }
    };

    let n_rho_total = hessian_rho.nrows();
    if inverted.active_rank == 0 {
        // Every direction is a structural zero of the penalty map, a railed
        // axis (`J e_k = 0`), or carries no resolvable curvature, so
        // J·V_ρ·Jᵀ is zero.
        log::debug!(
            "LAML rho Hessian has no identified directions (active_rank=0/{}, structural_zero={}, railed={}, curvature_resolution={:.3e}); smoothing correction is exactly zero.",
            n_rho_total,
            inverted.structural_zero,
            inverted.railed,
            inverted.curvature_resolution,
        );
        dump_indefinite_rho_hessian_diagnostic(
            &hessian_rho,
            final_rho,
            ct,
            Some(&inverted),
            outer_gradient,
        );
        // Publish that zero, not an absence: `V_c = V_b` exactly at identified rank 0, the same
        // identity the custom-family lane mints when every outer coordinate is railed (#2677).
        let p_original = final_fit.reparam_result.qs.nrows();
        return SmoothingCorrectionComputation {
            factor: Some(Array2::<f64>::zeros((p_original, 0))),
            rho_covariance: Some(inverted.inverse),
            active_rank: Some(0),
            status: SmoothingCorrectionStatus::ZeroNoIdentifiedOuterDirections,
        };
    }

    if inverted.active_rank < n_rho_total {
        log::debug!(
            "LAML rho Hessian is not fully identified (active_rank={}/{}, structural_zero={}, below_gradient_floor={}, unresolvable_curvature={}, railed={}, curvature_resolution={:.3e}); using its certified structural pseudoinverse. `below_gradient_floor` counts saturation nulls: directions whose curvature is under the outer loop\'s own residual gradient, so they carry no resolvable rho-variance (#2428).",
            inverted.active_rank,
            n_rho_total,
            inverted.structural_zero,
            inverted.below_gradient_floor,
            inverted.unresolvable_curvature,
            inverted.railed,
            inverted.curvature_resolution,
        );
        dump_indefinite_rho_hessian_diagnostic(
            &hessian_rho,
            final_rho,
            ct,
            Some(&inverted),
            outer_gradient,
        );
    }

    let used_structural_pseudoinverse = inverted.used_structural_pseudoinverse;
    let active_rank_used = inverted.active_rank;
    if used_structural_pseudoinverse {
        log::trace!(
            "Applied rank-deficient pseudo-inverse on identified rho-Hessian subspace before smoothing correction."
        );
    }

    // Step 4: V_corr through the identified square-root factor of V_rho.
    let qs = &final_fit.reparam_result.qs;
    let factor_orig = smoothing_correction_factor(
        &jacobian_trans,
        qs,
        &inverted.eigenvalues,
        &inverted.eigenvectors,
        &inverted.classifications,
    );
    let rho_covariance = inverted.inverse;

    // Validate the result: every diagonal entry `‖b_i‖²` of `C = B Bᵀ` finite,
    // which bounds every off-diagonal entry `|b_iᵀ b_j| ≤ ‖b_i‖‖b_j‖` as well.
    if !factor_orig.rows().into_iter().all(|row| row.dot(&row).is_finite()) {
        log::debug!("Non-finite values in smoothing correction matrix; skipping.");
        return SmoothingCorrectionComputation {
            factor: None,
            rho_covariance: Some(rho_covariance),
            active_rank: Some(active_rank_used),
            status: SmoothingCorrectionStatus::Unavailable(
                SmoothingCorrectionUnavailable::NonFiniteCorrection,
            ),
        };
    }
    SmoothingCorrectionComputation {
        factor: Some(factor_orig),
        rho_covariance: Some(rho_covariance),
        active_rank: Some(active_rank_used),
        status: SmoothingCorrectionStatus::Computed,
    }
}

#[cfg(test)]
mod smoothing_correction_gram_tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn zero_mode_response_produces_bit_exact_zero_covariance_2490() {
        let jacobian = Array2::<f64>::zeros((3, 2));
        let qs = array![
            [1.0_f64, 0.25, -0.5],
            [0.0, 0.75, 0.125],
            [0.5, -0.25, 1.0],
        ];
        let eigenvalues = array![0.5_f64, 2.0];
        let eigenvectors = Array2::<f64>::eye(2);
        let classifications = vec![
            EigenClassification::Active,
            EigenClassification::Active,
        ];

        let correction = smoothing_correction_gram(&smoothing_correction_factor(
            &jacobian,
            &qs,
            &eigenvalues,
            &eigenvectors,
            &classifications,
        ));

        assert!(
            correction.iter().all(|&value| value == 0.0),
            "a zero coefficient response to rho must produce an exact zero covariance, got {correction:?}"
        );
        assert_eq!(
            gam_problem::se_from_covariance(&correction).unwrap(),
            Array1::<f64>::zeros(3),
        );
    }

    #[test]
    fn factor_gram_matches_dense_congruence_with_nonnegative_diagonal_2490() {
        let jacobian = array![
            [1.0_f64, -2.0],
            [3.0, 4.0],
            [-5.0, 6.0],
        ];
        let qs = array![
            [1.0_f64, 0.0, 0.0],
            [0.0, 0.8, -0.6],
            [0.0, 0.6, 0.8],
        ];
        let inv_sqrt_two = 2.0_f64.sqrt().recip();
        let eigenvectors = array![
            [inv_sqrt_two, -inv_sqrt_two],
            [inv_sqrt_two, inv_sqrt_two],
        ];
        let eigenvalues = array![0.25_f64, 4.0];
        let classifications = vec![
            EigenClassification::Active,
            EigenClassification::Active,
        ];

        let correction = smoothing_correction_gram(&smoothing_correction_factor(
            &jacobian,
            &qs,
            &eigenvalues,
            &eigenvectors,
            &classifications,
        ));
        let inverse = eigenvectors
            .dot(&Array2::from_diag(&eigenvalues.mapv(f64::recip)))
            .dot(&eigenvectors.t());
        let expected = qs
            .dot(&jacobian)
            .dot(&inverse)
            .dot(&jacobian.t())
            .dot(&qs.t());

        let covariance_scale = expected
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        let arithmetic_bound =
            64.0 * correction.nrows().max(1) as f64 * f64::EPSILON * covariance_scale;
        for (&actual, &reference) in correction.iter().zip(expected.iter()) {
            assert!((actual - reference).abs() <= arithmetic_bound);
        }
        assert!(correction.diag().iter().all(|&value| value >= 0.0));
    }
}

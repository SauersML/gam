use super::*;

/// Relative native-penalty ridge kept on Duchon's affine trend directions.
///
/// The affine block is also exposed as a `DoublePenaltyNullspace` component so
/// REML can shrink unused slopes.  Letting that component be driven all the way
/// to zero, however, can make the realized unpenalized design rank-deficient
/// after `OrthogonalToParametric` has projected constants/trends against the
/// constrained kernel block: the slopes then count as unpenalized columns even
/// when they are aliased by the realized design.  A machine-scale ridge in the
/// always-present native penalty keeps those slope directions structurally
/// penalized without changing the Duchon Hilbert scale at statistical scale.
///
/// This is a RELATIVE coefficient (`√ε ≈ 2⁻²⁶`): the ridge placed on each affine
/// slope column is this fraction of the curvature block's mean diagonal, NOT an
/// absolute constant. An absolute floor over-penalizes a low-magnitude curvature
/// Gram (few centers / small support): once the whole penalty is Frobenius-
/// normalized the absolute ridge no longer sits below the curvature scale, so the
/// affine slopes leave the penalty's null space and the smooth loses the affine
/// trend it is supposed to leave free at statistical scale (gam#880). Scaling by
/// the curvature magnitude keeps the ridge machine-scale relative to the penalty
/// in every configuration, so the affine trend stays in the effective null space
/// while the slopes remain structurally (non-zero) penalized.
pub(crate) const DUCHON_AFFINE_NATIVE_RIDGE_REL: f64 = 1.490_116_119_384_765_6e-8;

/// The magic *request-layer* default `(nullspace_order, power)` for a
/// non-periodic Euclidean Duchon basis of dimension `d`: the cubic polyharmonic
/// kernel in every dimension.
///
/// Returns an affine (`Linear`, `d+1` polynomial columns) null space and the
/// fractional spectral power `s = (d − 1)/2`. With `m = p + s = 2 + (d−1)/2` the
/// pure kernel exponent `2m − d = 3`, i.e. `φ(r) = r³` for every `d` — no order
/// escalation, no even/odd-`d` log special case. The smoothing structure is the
/// analytic native reproducing-norm Gram (`PenaltySource::Primary`) plus a
/// null-space ridge; only the global mean is left free.
///
/// This is applied by the FRONT-ENDS (formula / CLI / pyffi) when the user gives
/// no explicit `power`. The basis builder itself treats `spec.power` literally,
/// so an explicit `power = 0` is honored as `s = 0` — the integer-order Duchon
/// kernel `r²·log r` (≡ the thin-plate kernel) in even `d` — rather than being
/// upgraded to the cubic default.
pub fn duchon_cubic_default(dim: usize) -> (DuchonNullspaceOrder, f64) {
    (DuchonNullspaceOrder::Linear, (dim as f64 - 1.0) / 2.0)
}

/// Build the **analytic** Duchon penalty for a non-periodic Euclidean Duchon
/// basis: the native reproducing-norm Gram `ω = α²·Zᵀ K_CC Z` (the kernel
/// evaluated at center pairs, projected through the polynomial-constraint null
/// space `Z`) plus an analytic null-space shrinkage ridge. This is the exact
/// `(m+s)`-order Duchon seminorm — pure closed form, no quadrature — the same
/// object mgcv `bs="ds"` uses, mirroring the Matérn `double_penalty` path. The
/// design scales its kernel columns by the underflow amplification `α`, so the
/// coefficient-space penalty scales by `α²`. The null-space ridge penalizes the
/// affine trend's slope (mean-free: the constant is absorbed by the model
/// intercept) so the trend is not left fully unpenalized.
/// The constrained native bending penalty `Ω_c = α² · Zᵀ K_CC Z` (m×m, in the
/// kernel-coefficient frame, pre-identifiability). This is exactly the `omega`
/// block that `duchon_native_penalty_candidates` builds; it is exposed so the
/// data-metric radial reparameterization (#1355) can solve the generalized
/// eigenproblem `Ω_c v = μ G_c v` against the realized design Gram `G_c`.
pub(crate) fn duchon_constrained_bending_penalty(
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    power: f64,
    nullspace_order: DuchonNullspaceOrder,
    aniso_log_scales: Option<&[f64]>,
    kernel_transform: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    let (center_kernel, kernel_amp) = duchon_center_kernel_matrix(
        centers,
        length_scale,
        power,
        nullspace_order,
        aniso_log_scales,
        DuchonCenterKernelForm::NullspaceReduced,
    )?;
    duchon_constrained_bending_penalty_from_kernel(&center_kernel, kernel_amp, kernel_transform)
}

/// Which form of the center-pair kernel a consumer needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DuchonCenterKernelForm {
    /// The kernel's value, `K_CC[i][j] = φ(r_ij)`: what a Nyström chart of the
    /// kernel OPERATOR reads, and what the forward design multiplies by `α`.
    Value,
    /// The value with the polynomial head the Duchon constraint null space
    /// annihilates removed in closed form: what `Ω_c = α² Zᵀ K_CC Z` reads.
    /// The two forms are identical under `Zᵀ · Z` in exact arithmetic, and the
    /// reduced one is the only one that survives the projection in binary64 at
    /// a long length scale — see
    /// [`duchon_hybrid_kernel_nullspace_reduced`] (gam#4558).
    NullspaceReduced,
}

/// Exact center-pair kernel values and the chart amplification applied by the
/// Duchon design. Keeping this assembly in one place guarantees that native
/// roughness and function-metric penalties see precisely the same center chart.
pub(crate) fn duchon_center_kernel_value_matrix(
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    power: f64,
    nullspace_order: DuchonNullspaceOrder,
    aniso_log_scales: Option<&[f64]>,
) -> Result<(Array2<f64>, f64), BasisError> {
    duchon_center_kernel_matrix(
        centers,
        length_scale,
        power,
        nullspace_order,
        aniso_log_scales,
        DuchonCenterKernelForm::Value,
    )
}

/// [`duchon_center_kernel_value_matrix`] in the caller's choice of form. The
/// chart amplification `α` is the same object in both: it is the forward
/// design's amplitude, read from the kernel's VALUE at the frozen reference
/// pair, and the penalty lives in the coefficient frame that amplitude defines.
pub(crate) fn duchon_center_kernel_matrix(
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    power: f64,
    nullspace_order: DuchonNullspaceOrder,
    aniso_log_scales: Option<&[f64]>,
    form: DuchonCenterKernelForm,
) -> Result<(Array2<f64>, f64), BasisError> {
    let dim = centers.ncols();
    if dim == 0 {
        crate::bail_invalid_basis!(
            "Duchon center kernel requires centers with at least one column"
        );
    }
    let k = centers.nrows();
    let p_order = duchon_p_from_nullspace_order(nullspace_order);
    let s_int = match length_scale {
        Some(_) => duchon_hybrid_s_order(power)?,
        None => duchon_power_to_usize(power),
    };
    let pure = length_scale.is_none();
    let pure_poly_coeff = if pure {
        Some(PolyharmonicBlockCoeff::new(
            pure_duchon_block_order(p_order, power),
            dim,
        ))
    } else {
        None
    };
    let coeffs = length_scale
        .map(|ls| {
            duchon_inverse_length_scale(ls, "periodic Duchon center kernel")
                .map(|kappa| duchon_partial_fraction_coeffs(p_order, s_int, kappa))
        })
        .transpose()?;
    let kernel_amp = duchon_kernel_amplification(
        centers,
        length_scale,
        p_order,
        s_int,
        dim,
        aniso_log_scales,
        coeffs.as_ref(),
        pure_poly_coeff.as_ref(),
    );
    let axis_scales = aniso_log_scales.map(aniso_axis_scales);
    // The reduction is defined on the partial-fraction blocks. The
    // `duchon_hybrid_stable_integral_applies` orders evaluate the kernel
    // through the radial profile instead, and keep the value — see the closing
    // note on [`duchon_hybrid_kernel_nullspace_reduced`].
    let reduce_hybrid_head = form == DuchonCenterKernelForm::NullspaceReduced
        && !pure
        && !duchon_hybrid_stable_integral_applies(p_order, s_int, dim);

    // K_CC: kernel value at every center pair (anisotropic distance when set).
    let mut center_kernel = Array2::<f64>::zeros((k, k));
    fill_symmetric_from_row_kernel(&mut center_kernel, |i, j| {
        let r = if let Some(scales) = axis_scales.as_deref() {
            aniso_distance_rows_with_scales(centers, i, centers, j, scales)
        } else {
            euclidean_distance_rows(centers, i, centers, j)
        };
        if let Some(ppc) = pure_poly_coeff.as_ref() {
            // The pure polyharmonic kernel is a single monomial `c·r^{2m−d}`
            // (times `ln r` in the log case). It carries no origin constant to
            // lose, so the projection reads it at full relative precision and
            // there is nothing for the reduction to remove.
            Ok(ppc.eval(r))
        } else if reduce_hybrid_head {
            let length_scale = length_scale.ok_or_else(|| {
                BasisError::InvalidInput(
                    "Duchon null-space-reduced center kernel requires a hybrid length scale"
                        .to_string(),
                )
            })?;
            let coeffs = coeffs.as_ref().ok_or_else(|| {
                BasisError::InvalidInput(
                    "Duchon null-space-reduced center kernel requires partial-fraction \
                     coefficients"
                        .to_string(),
                )
            })?;
            duchon_hybrid_kernel_nullspace_reduced(r, length_scale, p_order, s_int, dim, coeffs)
        } else {
            duchon_matern_kernel_general_from_distance(
                r,
                length_scale,
                p_order,
                s_int,
                dim,
                coeffs.as_ref(),
            )
        }
    })?;

    Ok((center_kernel, kernel_amp))
}

fn duchon_constrained_bending_penalty_from_kernel(
    center_kernel: &Array2<f64>,
    kernel_amp: f64,
    kernel_transform: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    let amp2 = kernel_amp * kernel_amp;
    let zt_k = fast_atb(kernel_transform, center_kernel);
    let omega = fast_ab(&zt_k, kernel_transform).mapv(|value| value * amp2);

    // gam#1424 — the hybrid (Duchon–Matérn) kernel's exact spectral density
    // `ρ^{-2p}(κ²+ρ²)^{-s}` is nonnegative, so the constrained bending Gram
    // `Ω_c = α²·Zᵀ K_CC Z` is positive semidefinite in exact arithmetic. The
    // historical failure was numerical: `duchon_matern_kernel_general_from_distance`
    // assembled the kernel from an ALTERNATING partial-fraction expansion
    // (polyharmonic `r^{2m−d}` minus Matérn `r^ν K_ν(κr)` blocks) whose
    // individually-enormous terms cancel to the float noise floor at high
    // dimension / spectral power (d=16, s=7: largest block ~1e3, true value
    // ~1e-13), pushing λ_min to ≈ −0.26 after normalization. That kernel
    // evaluation now routes through the cancellation-free single-integral form
    // (`duchon_hybrid_kernel_stable_integral`), so the constrained spectrum is
    // genuinely nonnegative to machine precision. Rather than silently
    // projecting (which would mask a true loss of positive-definiteness), we
    // REJECT a materially-negative spectrum and only clamp float-noise
    // negatives — per gam#1424's required PSD check before normalization.
    reject_nonpsd_then_clamp_noise(&symmetrize_penalty(&omega))
}

/// Enforce the PSD contract on a constrained Duchon bending penalty before
/// normalization (gam#1424).
///
/// The kernel's spectral density is nonnegative, so the constrained Gram must
/// be PSD in exact arithmetic. A genuinely PSD matrix only ever carries
/// negative eigenvalues at the float noise floor; those are clamped to zero. A
/// *materially* negative eigenvalue means the numerical kernel has stopped
/// representing the stated kernel — that is rejected with a clear, actionable
/// error rather than masked, because clamping a −0.26 mode silently fabricates
/// a different penalty.
fn reject_nonpsd_then_clamp_noise(matrix: &Array2<f64>) -> Result<Array2<f64>, BasisError> {
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    let sym = symmetrize_penalty(matrix);
    let n = sym.nrows();
    if n == 0 || n != sym.ncols() {
        return Ok(sym);
    }
    let (evals, _) = FaerEigh::eigh(&sym, Side::Lower)
        .map_err(|e| BasisError::InvalidInput(format!("Duchon penalty PSD check failed: {e}")))?;
    if evals.is_empty() {
        return Ok(sym);
    }
    let max_abs_ev = evals
        .iter()
        .copied()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let min_ev = evals.iter().copied().fold(f64::INFINITY, f64::min);
    // Noise-floor tolerance in eigenvalue units, so uniform scaling of the
    // penalty does not change the PSD decision. Read from the canonical NOISE
    // cutoff, which is the question this site asks: is `λ_min < 0` roundoff, or
    // real negative curvature worth refusing on? It used to read the RANK
    // cutoff, on the argument that a PSD verdict taken against a private copy of
    // the rank formula could disagree with the rank later assigned. That
    // argument does not survive gam#4057: the rank cutoff is now the
    // eigensolver's own band `p·ε·max|λ|`, four decades tighter, and gam#1619
    // measured this kernel's assembly roundoff at about `1e-11` relative — so
    // moving with the rank cutoff would turn ordinary assembly noise into an
    // `IndefinitePenalty` refusal on PSD penalties. The two never had to agree:
    // a direction inside the rank band and outside the noise band is not a
    // disagreement, it is two questions with different answers.
    let tol = spectral_noise_tolerance(&evals);
    if min_ev < -tol {
        // Typed like the Matérn kernel penalty's refusal. The incremental κ realizer
        // retreats from `IndefinitePenalty` at a trial ψ and aborts the fit on any other
        // basis error, so an `InvalidInput` here killed a joint ψ search at a trial
        // point it had merely proposed (gam#2735).
        return Err(BasisError::IndefinitePenalty {
            context: "Duchon constrained bending penalty".to_string(),
            min_eigenvalue: min_ev,
            tolerance: tol,
            guidance: format!(
                "λ_max={max_abs_ev:.6e}. The hybrid kernel's spectral density is nonnegative, so a \
                 materially-negative mode indicates the kernel evaluation lost \
                 positive-definiteness numerically (see gam#1424)."
            ),
        });
    }
    // λ_min is at the noise floor: clamp the harmless negative residue to zero.
    project_penalty_to_psd_cone(&sym, "Duchon constrained bending penalty")
}

/// The STRUCTURAL null frame of the Duchon curvature seminorm, in the chart
/// the emitted penalties live in (#2445).
///
/// The seminorm annihilates every polynomial-block direction — a theorem of
/// the RKHS construction, not a property of the shipped matrix, which
/// deliberately carries a `√ε`-relative conditioning ridge on the affine
/// slope columns (gam#880/#1816). In the raw `(kernel | poly)` frame the null
/// space is therefore exactly the `poly_cols` trailing coordinate axes. Under
/// an outer identifiability transform `T` it becomes
/// `{γ : Tγ ∈ span(poly axes)} = null(T[..kernel_cols, :])` — the null space
/// of the KERNEL-block rows of the chart, a rank decision on an orthonormal
/// matrix whose gaps are principal-angle-sized, never the Gram's conditioning.
///
/// The full polynomial block (constant AND slopes) is what must be carried:
/// intersecting the chart with the trend (slope-only) subspace is generically
/// `{0}`, while the chart itself is what removes the constant when an
/// intercept constraint is present.
pub(crate) fn duchon_structural_trend_null_frame(
    kernel_cols: usize,
    total_cols: usize,
    outer_identifiability: Option<&Array2<f64>>,
) -> Result<Array2<f64>, BasisError> {
    let poly_cols = total_cols.saturating_sub(kernel_cols);
    match outer_identifiability {
        None => {
            let mut frame = Array2::<f64>::zeros((total_cols, poly_cols));
            for column in 0..poly_cols {
                frame[[kernel_cols + column, column]] = 1.0;
            }
            Ok(frame)
        }
        Some(transform) => {
            if transform.nrows() != total_cols {
                crate::bail_dim_basis!(
                    "Duchon structural null frame: identifiability transform has {} rows \
                     but the pre-identifiability frame has {total_cols} columns",
                    transform.nrows()
                );
            }
            let kernel_rows_t = transform.slice(s![..kernel_cols, ..]).t().to_owned();
            let (frame, _rank) =
                gam_linalg::faer_ndarray::rrqr_nullspace_basis(&kernel_rows_t)
                    .map_err(BasisError::LinalgError)?;
            Ok(frame)
        }
    }
}

/// How the kernel at the centers becomes the native penalties. The penalties and their derivatives
/// go through the same steps, because every one of them is linear in the kernel or in a Gram.
struct NativePenaltyChart<'a> {
    /// Spans the kernel coefficients orthogonal to the polynomials at the centers.
    z: &'a Array2<f64>,
    /// The polynomials at the centers, around the mean of the centers.
    polynomials: Array2<f64>,
    identifiability: Option<&'a Array2<f64>>,
}

impl<'a> NativePenaltyChart<'a> {
    fn new(
        centers: ArrayView2<'_, f64>,
        nullspace_order: DuchonNullspaceOrder,
        z: &'a Array2<f64>,
        identifiability: Option<&'a Array2<f64>>,
    ) -> Self {
        let mut centered = centers.to_owned();
        for (axis, mut column) in centered.columns_mut().into_iter().enumerate() {
            let mean = centers.column(axis).sum() / centers.nrows().max(1) as f64;
            column.mapv_inplace(|value| value - mean);
        }
        let polynomials = polynomial_block_from_order(centered.view(), nullspace_order);
        Self { z, polynomials, identifiability }
    }

    /// Kernel columns and polynomials, before the identifiability transform.
    fn columns(&self) -> usize {
        self.z.ncols() + self.polynomials.ncols()
    }

    /// The penalty with this curvature on the kernel columns and `ridge` on the polynomials other
    /// than the constant, which stays free.
    fn primary(&self, curvature: &Array2<f64>, ridge: f64) -> Array2<f64> {
        let (kernel, columns) = (self.z.ncols(), self.columns());
        let mut penalty = Array2::<f64>::zeros((columns, columns));
        penalty.slice_mut(s![..kernel, ..kernel]).assign(curvature);
        for slope in kernel + 1..columns {
            penalty[[slope, slope]] = ridge;
        }
        project_penalty_matrix(&penalty, self.identifiability)
    }

    /// The kernel columns at the centers, and zeros in place of the polynomials.
    fn kernel_design(&self, kernel: &Array2<f64>, amplification: f64) -> Array2<f64> {
        let mut design = Array2::<f64>::zeros((kernel.nrows(), self.columns()));
        design
            .slice_mut(s![.., ..self.z.ncols()])
            .assign(&fast_ab(kernel, self.z).mapv(|value| value * amplification));
        design
    }

    /// All columns at the centers. Their Gram is the metric of the functions, whatever number of
    /// rows the data has at a place.
    fn design(&self, kernel: &Array2<f64>, amplification: f64) -> Array2<f64> {
        let mut design = self.kernel_design(kernel, amplification);
        design.slice_mut(s![.., self.z.ncols()..]).assign(&self.polynomials);
        design
    }

    /// `N(NᵀGN)Nᵀ` for a Gram `G` of the columns, where `N` spans the polynomials other than the
    /// constant. The projector `GN(NᵀGN)⁻¹NᵀG` would penalize the constant too (gam#2372).
    ///
    /// The identifiability transform comes last. A frame chosen after it is another functional and
    /// can keep a penalty that the collection of all terms eliminates (#2433).
    fn trend(&self, gram: &Array2<f64>) -> Result<Array2<f64>, BasisError> {
        let slopes = self.polynomials.ncols().saturating_sub(1);
        let mut frame = Array2::<f64>::zeros((self.columns(), slopes));
        for slope in 0..slopes {
            frame[[self.z.ncols() + 1 + slope, slope]] = 1.0;
        }
        let ridge = function_space_subspace_trend_ridge(&frame, &symmetrize(gram))?;
        Ok(project_penalty_matrix(&ridge, self.identifiability))
    }
}

fn mean_diagonal(matrix: &Array2<f64>) -> f64 {
    let count = matrix.nrows();
    if count == 0 {
        return 0.0;
    }
    (0..count).map(|i| matrix[[i, i]]).sum::<f64>() / count as f64
}

/// [`DUCHON_AFFINE_NATIVE_RIDGE_REL`] relative to the mean diagonal of the curvature. A curvature
/// of zero has no size, and the slopes still need a positive ridge.
fn affine_ridge(curvature: &Array2<f64>) -> f64 {
    let scale = mean_diagonal(curvature);
    DUCHON_AFFINE_NATIVE_RIDGE_REL * if scale > 0.0 { scale } else { 1.0 }
}

pub(crate) fn duchon_native_penalty_candidates(
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    power: f64,
    nullspace_order: DuchonNullspaceOrder,
    aniso_log_scales: Option<&[f64]>,
    kernel_transform: &Array2<f64>,
    outer_identifiability: Option<&Array2<f64>>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    duchon_native_penalty_candidates_with_curvature(
        centers,
        length_scale,
        power,
        nullspace_order,
        aniso_log_scales,
        kernel_transform,
        outer_identifiability,
        None,
    )
}

pub(crate) fn duchon_native_penalty_candidates_with_curvature(
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    power: f64,
    nullspace_order: DuchonNullspaceOrder,
    aniso_log_scales: Option<&[f64]>,
    kernel_transform: &Array2<f64>,
    outer_identifiability: Option<&Array2<f64>>,
    reduced_curvature: Option<&Array2<f64>>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    if centers.ncols() == 0 {
        crate::bail_invalid_basis!(
            "duchon_native_penalty_candidates: centers must have at least one column"
        );
    }
    let z = kernel_transform;
    let n_kernel = z.ncols();

    // ω = α² · Zᵀ K_CC Z, embedded in the kernel block of the
    // (n_kernel + poly) pre-identifiability frame (polynomial columns carry no
    // native roughness), then mapped through the outer identifiability `T`.
    // `Z` annihilates the kernel's polynomial head exactly, so the penalty is
    // assembled from the reduced form, which is the same object and the only
    // one that keeps its digits through the projection (gam#4558).
    let (center_kernel, kernel_amp) = duchon_center_kernel_matrix(
        centers,
        length_scale,
        power,
        nullspace_order,
        aniso_log_scales,
        DuchonCenterKernelForm::NullspaceReduced,
    )?;
    let omega = match reduced_curvature {
        Some(curvature) => {
            if curvature.dim() != (n_kernel, n_kernel) {
                crate::bail_dim_basis!(
                    "Duchon reduced spectral curvature has shape {:?}; expected ({n_kernel}, {n_kernel})",
                    curvature.dim()
                );
            }
            reject_nonpsd_then_clamp_noise(&symmetrize_penalty(curvature))?
        }
        None => duchon_constrained_bending_penalty_from_kernel(&center_kernel, kernel_amp, z)?,
    };
    let chart = NativePenaltyChart::new(centers, nullspace_order, z, outer_identifiability);
    // Range-floor the ill-conditioned curvature spectrum so its numerical null
    // space is exactly the polynomial null space (#1815): without this, the
    // Duchon Gram's low-curvature tail sits below `analyze_penalty_block`'s
    // rank cutoff and those retained kernel modes are classed
    // UNPENALIZED, so no `λ` collapses them and the smooth cannot reach the null
    // on an irrelevant covariate. The chart's columns are the penalty dimension the
    // assembled block is later scored against.
    //
    // That cutoff was `nrows·1e-10·λmax` when this was written and is now the
    // eigensolver's own band `dim·ε·λmax` (`0f72c1e70e`, #2901), five decades
    // tighter, so the tail this floor exists to lift has five decades less room
    // to fall into. The floor is NOT removed on that reading alone: whether the
    // #1815 modes still land under the band is a measurement nobody has taken
    // (#1561).
    let omega = duchon_range_floor_curvature(&omega, chart.columns())?;
    let primary = chart.primary(&omega, affine_ridge(&omega));
    let mut out = Vec::new();
    let mut primary_candidate = normalize_penalty_candidate(primary, PenaltySource::Primary)?;
    // Declare the seminorm's structural null frame on the shipped Primary
    // (#2445): the polynomial block is null by theorem, and the `√ε` affine
    // conditioning ridge deliberately present in the matrix must not be able
    // to move that decision. The frame is what the metric-consistent
    // double-penalty rebuild consumes instead of a rank test, both in the
    // frozen-chart replay below and at the term-collection chokepoint.
    let structural_frame =
        duchon_structural_trend_null_frame(n_kernel, chart.columns(), outer_identifiability)?;
    primary_candidate.matrix = primary_candidate.matrix.with_structural_null_frame(
        structural_frame,
        "Duchon primary structural null declaration",
    )?;
    out.push(primary_candidate);
    if chart.polynomials.ncols() > 1 {
        let design = chart.design(&center_kernel, kernel_amp);
        out.push(normalize_penalty_candidate(
            chart.trend(&fast_ata(&design))?,
            PenaltySource::DoublePenaltyNullspace,
        )?);
    }
    // A frozen chart can have taken the last free direction of the primary penalty. The ridge
    // then goes here as it did in the fit (#2433).
    if outer_identifiability.is_some() {
        rebuild_null_ridges(&mut out)?;
    }
    Ok(out)
}

/// The sources of some penalties, with their first and their second derivatives.
pub(crate) type PenaltyDerivatives = (Vec<PenaltySource>, Vec<Array2<f64>>, Vec<Array2<f64>>);

/// The derivatives of the penalties that [`duchon_native_penalty_candidates`] makes and the filter
/// keeps, for each of `directions`.
///
/// All directions share the radial jets between the centers, which cost the most.
pub(crate) fn build_duchon_native_penalty_psi_derivatives_in_directions(
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
    directions: &[DuchonPsiDirection],
) -> Result<Vec<PenaltyDerivatives>, BasisError> {
    let length_scale = spec.hybrid_length_scale()?.ok_or_else(|| {
        BasisError::InvalidInput(
            "exact Duchon native penalty log-kappa derivatives require hybrid Duchon with \
             length_scale"
                .to_string(),
        )
    })?;
    let p_order = duchon_p_from_nullspace_order(spec.nullspace_order);
    let s_order = spec.hybrid_s_order()?;
    let (count, dim) = centers.dim();
    // The kernel columns of the design are rotated, so those of the penalty are too (#1355).
    let z = duchon_frozen_radial_chart(
        kernel_constraint_nullspace(centers, spec.nullspace_order, &mut workspace.cache)?,
        spec,
        "native penalty",
    )?;
    let kappa = duchon_inverse_length_scale(length_scale, "Duchon native penalty")?;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, kappa);
    let aniso = spec.aniso_log_scales.as_deref();
    let amplification = duchon_kernel_amplification(
        centers,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        aniso,
        Some(&coeffs),
        None,
    );

    let scales = aniso.map(aniso_axis_scales);
    let zero = Array2::<f64>::zeros((count, count));
    let mut kernel = zero.clone();
    let mut kernel_derivatives = vec![[zero.clone(), zero]; directions.len()];
    for i in 0..count {
        for j in i..count {
            let r = match &scales {
                Some(scales) => aniso_distance_rows_with_scales(centers, i, centers, j, scales),
                None => euclidean_distance_rows(centers, i, centers, j),
            };
            let squares: Vec<f64> = (0..dim)
                .map(|axis| {
                    let scale = scales.as_ref().map_or(1.0, |scales| scales[axis]);
                    let step = scale * (centers[[i, axis]] - centers[[j, axis]]);
                    step * step
                })
                .collect();
            let shares = duchon_axis_shares(&squares, r);
            let core =
                duchon_radial_core_value_jet(r, length_scale, p_order, s_order, dim, &coeffs)?;
            kernel[[i, j]] = core.value;
            kernel[[j, i]] = core.value;
            for (&direction, [first, second]) in directions.iter().zip(&mut kernel_derivatives) {
                let (slope, bend) = duchon_direction_derivatives(
                    direction, core.value, core.first, core.second, core.exponent, r, dim, &shares,
                );
                first[[i, j]] = slope;
                first[[j, i]] = slope;
                second[[i, j]] = bend;
                second[[j, i]] = bend;
            }
        }
    }

    let kept = filter_penalty_candidates(duchon_native_penalty_candidates(
        centers,
        Some(length_scale),
        spec.power,
        spec.nullspace_order,
        aniso,
        &z,
        identifiability_transform,
    )?)?
    .active;
    let chart =
        NativePenaltyChart::new(centers, spec.nullspace_order, &z, identifiability_transform);
    let kernel_gauge = gam_problem::Gauge::from_block_transforms(&[z.clone()]);
    let squared_amplification = amplification * amplification;
    let curvature = |kernel: &Array2<f64>| {
        kernel_gauge.restrict_penalty(kernel).mapv(|value| value * squared_amplification)
    };
    // The penalty of the trend is rebuilt on the null space that the primary penalty declares. That
    // space stays where it is as the kernel moves, so the derivatives go through the same frame. A
    // null space found by a rank test would turn with the ridge on the slopes (#2445).
    let frame = duchon_structural_trend_null_frame(
        z.ncols(),
        chart.columns(),
        identifiability_transform,
    )?;
    let trend = |gram: Array2<f64>| -> Result<Array2<f64>, BasisError> {
        let trend = chart.trend(&gram)?;
        if frame.ncols() == 0 {
            return Ok(Array2::<f64>::zeros(trend.raw_dim()));
        }
        let on_frame = frame.t().dot(&trend).dot(&frame);
        Ok(symmetrize(&frame.dot(&on_frame).dot(&frame.t())))
    };
    let kernel_curvature = curvature(&kernel);
    let design = chart.design(&kernel, amplification);
    let trend_value = trend(fast_ata(&design))?;

    kernel_derivatives
        .iter()
        .map(|[first, second]| {
            // The smallest eigenvalues are lifted to a multiple of the largest one (#1815), so they
            // move with that one. Their own derivatives would overstate the slope by about 60%.
            let floored = duchon_range_floor_curvature_psi_jet(
                &kernel_curvature,
                &curvature(first),
                &curvature(second),
                chart.columns(),
            )?;
            let has_size = mean_diagonal(&floored.value) > 0.0;
            let moved_ridge = |curvature: &Array2<f64>| {
                if has_size {
                    DUCHON_AFFINE_NATIVE_RIDGE_REL * mean_diagonal(curvature)
                } else {
                    0.0
                }
            };
            let (_, primary_first, primary_second, _) = normalize_penaltywith_psi_derivatives(
                &chart.primary(&floored.value, affine_ridge(&floored.value)),
                &chart.primary(&floored.first, moved_ridge(&floored.first)),
                &chart.primary(&floored.second, moved_ridge(&floored.second)),
            );

            let design_first = chart.kernel_design(first, amplification);
            let design_second = chart.kernel_design(second, amplification);
            let gram_first = fast_atb(&design_first, &design) + fast_atb(&design, &design_first);
            let gram_second = fast_atb(&design_second, &design)
                + fast_atb(&design_first, &design_first).mapv(|value| 2.0 * value)
                + fast_atb(&design, &design_second);
            let (_, trend_first, trend_second, _) = normalize_penaltywith_psi_derivatives(
                &trend_value,
                &trend(gram_first)?,
                &trend(gram_second)?,
            );

            let mut derivatives = PenaltyDerivatives::default();
            for penalty in &kept {
                let source = &penalty.info.source;
                let (first, second) = match source {
                    PenaltySource::Primary => (&primary_first, &primary_second),
                    PenaltySource::DoublePenaltyNullspace => (&trend_first, &trend_second),
                    other => crate::bail_invalid_basis!(
                        "unexpected Duchon native penalty source in derivative path: {other:?}"
                    ),
                };
                derivatives.0.push(source.clone());
                derivatives.1.push(first.clone());
                derivatives.2.push(second.clone());
            }
            Ok(derivatives)
        })
        .collect()
}

/// Farthest-point collocation points per basis center for the lower-order
/// (mass / tension) operator penalties. The sample is space-filling over the
/// data SUPPORT (density-blind — sparse and dense regions weighted alike, which
/// is the regularization you want), `m = OVERSAMPLE·k` capped at `n`: dense
/// enough to resolve the `k`-bump basis, independent of `n`.
pub(crate) const DUCHON_COLLOCATION_OVERSAMPLE: usize = 3;

/// The lower two rungs of the Hilbert scale for a Duchon smooth, as FUNCTION
/// penalties collocated on a density-blind `O(k)` farthest-point sample of the
/// data support:
///   * `mass    = Σ(f−f̄)²` — centered value-design Gram (amplitude / distance
///     from the mean; kernel block only — the affine trend's slope is governed
///     by the null-space ridge, so only the global mean stays free).
///   * `tension = Σ‖∇f‖²`  — gradient-design Gram (first-order roughness).
///
/// Curvature is intentionally NOT here: it is the EXACT RKHS reproducing-norm
/// `Primary` Gram (`duchon_native_penalty_candidates`). Without a length scale
/// these orders have no convergent integral over `R^d`, so the quadrature on the
/// data support *is* their definition. Its size does not grow with `n`. Each
/// penalty has its own REML λ, which drives an unhelpful one to zero. Stiffness
/// `Σ‖∇²f‖²` is off by default for the same reason as above.
///
/// Tension and stiffness are the exact integrals over `R^d` where
/// `DuchonPairKernel` admits the order, and the `D_qᵀ D_q` quadrature otherwise.
/// That quadrature is collocated on a density-blind, space-filling `O(k)`
/// farthest-point sample of the DATA SUPPORT (`select_thin_plate_knots(data,
/// 3k)`) — never the `k` sparse centers (which under-resolve a `k`-bump basis
/// and made these penalties explode), and never all `n` (which would scale with
/// the data). `D_q` is built up to the highest order that uses it, so an exact or
/// disabled one never allocates its `O(d)`-row gradient or `O(d²)`-row Hessian.
///
/// The operators use the ISOTROPIC metric (`aniso = None`): the anisotropy
/// lives entirely in the curvature (`Primary`) RKHS Gram, which carries its own
/// exact `η`-derivative. Keeping these low-order stabilizers isotropic makes
/// their `η`-gradient identically zero, so the REML anisotropy optimization
/// stays consistent without per-axis operator derivatives.
pub(crate) fn duchon_operator_penalty_candidates(
    collocation_points: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    operator_penalties: &DuchonOperatorPenaltySpec,
    length_scale: Option<f64>,
    power: f64,
    nullspace_order: DuchonNullspaceOrder,
    per_axis_relevance: bool,
    identifiability_transform: Option<&Array2<f64>>,
    radial_reparam: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let want_mass = matches!(operator_penalties.mass, OperatorPenaltySpec::Active { .. });
    let mut want_tension = matches!(
        operator_penalties.tension,
        OperatorPenaltySpec::Active { .. }
    );
    let mut want_stiffness = matches!(
        operator_penalties.stiffness,
        OperatorPenaltySpec::Active { .. }
    );
    // Collocation validity: the gradient (D1) and Hessian (D2) operator
    // quadratures are defined only when `2(p+s) > d+1` / `> d+2` respectively
    // (mass/D0 needs only kernel existence, `2(p+s) > d`, guaranteed upstream).
    // Outside that regime the operator's radial limit is undefined, so the
    // order is SKIPPED — the higher Hilbert rungs (Primary curvature, mass,
    // trend) still regularize — rather than failing the whole basis build. E.g.
    // order=0, d=3, s=1 gives `2(p+s)=4`, so tension and stiffness drop out
    // cleanly and the smooth is curvature + mass + trend.
    let p_order = duchon_p_from_nullspace_order(nullspace_order);
    let dim = centers.ncols();
    let two_pps = 2.0 * (p_order as f64 + power);
    want_tension = want_tension && two_pps > dim as f64 + 1.0;
    want_stiffness = want_stiffness && two_pps > dim as f64 + 2.0;
    if !want_mass && !want_tension && !want_stiffness {
        return Ok(Vec::new());
    }
    // When per-axis relevance is requested (`scale_dims`) and tension is a
    // collocation-valid active order, the single isotropic gradient penalty
    // `Σ‖∇f‖²` is REPLACED by `dim` per-axis penalties `Σ(∂f/∂x_a)²`, each its
    // own REML λ_a (ARD: REML shrinks an axis's contribution toward flat only
    // when it does not earn its keep).
    let split_tension = per_axis_relevance && want_tension;
    // Tension and stiffness are the exact integrals over `R^d` where the kernel
    // has a length scale and `DuchonPairKernel` admits the order. The gradient or
    // Hessian at the collocation points, `D_qᵀD_q`, covers the rest, and every
    // smooth without a length scale: its kernel `r^β`, `β = 4(p + s) − 2q − d`,
    // is positive on `Z` only if `β < 2p`, while the margin above gives `β > d`
    // and convergence at long distances `d > 4p − 2q`, so `p < q`, which `2p > q`
    // excludes for `q ≤ 2`.
    let hybrid = match length_scale {
        Some(length_scale) => Some((
            duchon_hybrid_s_order(power)?,
            duchon_inverse_length_scale(length_scale, "Duchon operator penalties")?,
        )),
        None => None,
    };
    let exact = |q: usize, wanted: bool| {
        let (s_order, kappa) = hybrid.filter(|_| wanted)?;
        DuchonPairKernel::new(q, dim, p_order, s_order, kappa)
    };
    let tension = exact(1, want_tension && !split_tension);
    let stiffness = exact(2, want_stiffness);
    let max_op = if want_stiffness && stiffness.is_none() {
        2
    } else {
        usize::from(want_tension && tension.is_none())
    };
    let ops = build_duchon_collocation_operator_matriceswithworkspace(
        centers,
        collocation_points,
        None,
        length_scale,
        power,
        nullspace_order,
        None,
        identifiability_transform.map(|t| t.view()),
        max_op,
        radial_reparam.map(|v| v.view()),
        workspace,
    )?;
    // `D_q` already carries `Z`, the polynomial columns, the identifiability
    // transform and the chart amplitude; the exact penalty is given the same.
    let kernel_nullspace = ops.kernel_nullspace_transform.as_ref().ok_or_else(|| {
        BasisError::InvalidInput("Duchon collocation operators carry no constraint basis".into())
    })?;
    let amplification = ops.kernel_amplification * ops.kernel_amplification;
    let roughness = |kernel: Option<DuchonPairKernel>, design: &Array2<f64>| match kernel {
        Some(kernel) => {
            let [gram] = kernel.penalties(
                centers,
                kernel_nullspace,
                ops.polynomial_block_cols,
                identifiability_transform,
            );
            amplification * gram
        }
        None => symmetrize(&fast_ata(design)),
    };
    let mut candidates = Vec::new();
    if want_mass {
        // Centered over the collocation points, so constants are not penalized.
        candidates.push(normalize_penalty_candidate(
            symmetrize(&centered_design_gram(&ops.d0)),
            PenaltySource::OperatorMass,
        )?);
    }
    if want_tension && !split_tension {
        candidates.push(normalize_penalty_candidate(
            roughness(tension, &ops.d1),
            PenaltySource::OperatorTension,
        )?);
    }
    if want_stiffness {
        candidates.push(normalize_penalty_candidate(
            roughness(stiffness, &ops.d2),
            PenaltySource::OperatorStiffness,
        )?);
    }
    if split_tension {
        for axis in 0..dim {
            candidates.push(duchon_axis_relevance_candidate(&ops.d1, dim, axis)?);
        }
    }
    Ok(candidates)
}

/// Axis `a`'s relevance penalty `Σ(∂f/∂x_a)²`, emitted from its collocation
/// factor.
///
/// `D1` rows are indexed `collocation_i · dim + axis`, so axis `a` owns the
/// strided row set `a, a+dim, a+2·dim, …`. That slice `D_a` is the
/// density-blind support quadrature factor of `∫(∂f/∂x_a)²` in the final
/// β-basis, so the block is `D_aᵀD_a` by construction and its rank is the
/// factor's.
///
/// Forming the Gram first and passing it through
/// `ConstructiveQuadratic::try_from_dense_psd` dropped every mode below that
/// bridge's `dim·1e-10·λ_max` cutoff, which is a topology decision relative to
/// the spectrum. On the #2735 stress term each axis's factor
/// resolved 494 modes, and so did its Gram, but the bridge kept 488 or 483
/// (axis 1: 484). The kept count then flipped 484 ↔ 483 as ℓ moved by 0.4%,
/// because λ₄₈₃/λ_max went 5.057e-8 → 4.958e-8 across the 5.000e-8 cutoff, and
/// every trial on the short side was refused at the frozen rank.
fn duchon_axis_relevance_candidate(
    d1: &Array2<f64>,
    dim: usize,
    axis: usize,
) -> Result<PenaltyCandidate, BasisError> {
    let d1_axis = d1.slice(s![axis..; dim, ..]).to_owned();
    normalize_constructive_penalty_candidate(
        ConstructiveQuadratic::from_energy_factor(
            d1_axis,
            "Duchon operator per-axis relevance penalty",
        )?,
        PenaltySource::OperatorRelevance { axis },
    )
}

#[cfg(test)]
mod axis_relevance_factor_rank_2735_tests {
    use super::*;
    use ndarray::Array2;

    /// The rank flip #2735's seed 0 hit, rebuilt on a factor whose
    /// spectrum is set instead of searched for. On the stress term's 500-column
    /// relevance Gram of axis 1, `λ₄₈₃/λ_max` was 5.057e-8, 5.013e-8 and
    /// 4.958e-8 at ℓ = 1.0004, 0.9970 and 0.9929 (builds 1, 6 and 7). The dense
    /// bridge then cut at `500·1e-10·λ_max = 5.000e-8`, so it kept 484, 484 and
    /// then 483 modes, and every trial on the short side was refused at the
    /// frozen rank.
    ///
    /// Here `D = U·Σ·Vᵀ` has 500 columns and eight modes, and the eighth mode's
    /// `σ²/σ²_max` takes the three measured ratios. The shipped block is emitted
    /// from its collocation factor, and its rank is classified at the spectrum's
    /// own rounding band `dim·ε·λ_max = 1.1e-13` (`0f72c1e70e`, #2901). All
    /// three ratios sit five decades above that band, so the shipped rank must
    /// be eight at every ℓ, equal to the factor's.
    ///
    /// The control is the rule that failed. A spectrum count at the incident's
    /// relative cutoff `500·1e-10` must split the three builds 8, 8, 7, or this
    /// fixture could not have caught the flip.
    ///
    /// An earlier sibling placed a mode between the factor's band and the dense
    /// band to separate the factor route from the dense bridge. After #2901 both
    /// cut at the dense rounding band, and every consumer of the shipped block
    /// (`nullspace_dims`, `log|S|₊`) reads that dense spectrum. A mode below the
    /// band is not resolved by any of them, so no route exists that could keep
    /// it, and that fixture measured nothing. Its normalization check is kept
    /// here.
    #[test]
    fn axis_relevance_rank_is_continuous_across_the_seed0_length_scales_2735() {
        let rows_per_axis = 12usize;
        let columns = 500usize;
        let steady_ratios: [f64; 7] = [1.0, 0.25, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6];
        let crossing: [(f64, f64); 3] =
            [(1.0004, 5.057e-8), (0.9970, 5.013e-8), (0.9929, 4.958e-8)];
        // The incident's cutoff, relative to λ_max: `dim · 1e-10`.
        let incident_cutoff = columns as f64 * 1e-10;
        // Householder reflections, so neither the factor nor its Gram is
        // diagonal: U acts on the rows and V on the columns.
        let householder = |n: usize, slope: f64| {
            let v: Vec<f64> = (0..n).map(|i| 1.0 + slope * i as f64).collect();
            let v_norm_sq: f64 = v.iter().map(|x| x * x).sum();
            Array2::from_shape_fn((n, n), |(i, j)| {
                let identity = if i == j { 1.0 } else { 0.0 };
                identity - 2.0 * v[i] * v[j] / v_norm_sq
            })
        };
        let u = householder(rows_per_axis, 0.37);
        let v = householder(columns, 0.011);

        let mut shipped_ranks = Vec::new();
        let mut incident_ranks = Vec::new();
        for (length_scale, ratio) in crossing {
            let mut sigma_sq = steady_ratios.to_vec();
            sigma_sq.push(ratio);
            let mut factor = Array2::<f64>::zeros((rows_per_axis, columns));
            for (mode, &s2) in sigma_sq.iter().enumerate() {
                let sigma = s2.sqrt();
                for row in 0..rows_per_axis {
                    for col in 0..columns {
                        factor[[row, col]] += u[[row, mode]] * sigma * v[[col, mode]];
                    }
                }
            }
            // Axis 1 of a 2-axis D1 owns the odd rows.
            let mut d1 = Array2::<f64>::zeros((2 * rows_per_axis, columns));
            for row in 0..rows_per_axis {
                d1[[2 * row, row]] = 1.0;
                d1.row_mut(2 * row + 1).assign(&factor.row(row));
            }

            let factor_rank = gam_linalg::roundoff::factor_rank_partition(&factor, 0.0)
                .expect("factor SVD")
                .rank;
            assert_eq!(
                factor_rank,
                sigma_sq.len(),
                "ℓ = {length_scale}: the fixture's factor must resolve every mode"
            );
            let candidate =
                duchon_axis_relevance_candidate(&d1, 2, 1).expect("relevance candidate");
            assert_eq!(candidate.source, PenaltySource::OperatorRelevance { axis: 1 });
            let shipped = analyze_penalty_block(candidate.matrix.dense())
                .expect("shipped block spectrum")
                .eigenvalues
                .to_vec();
            let shipped_rank = gam_linalg::roundoff::resolved_eigenvalue_count(&shipped, 0.0);
            assert_eq!(
                shipped_rank, factor_rank,
                "ℓ = {length_scale}, axis 1: the shipped relevance block resolves \
                 {shipped_rank} modes but its collocation factor resolves {factor_rank}"
            );
            let gram_frobenius = stable_euclidean_norm(fast_ata(&factor).iter().copied());
            assert!(
                (candidate.normalization_scale - gram_frobenius).abs()
                    <= gam_linalg::roundoff::accumulation_band(columns * columns, gram_frobenius),
                "ℓ = {length_scale}: the block is normalized by its own Gram's Frobenius norm: \
                 {} vs {gram_frobenius}",
                candidate.normalization_scale
            );
            let gram_spectrum = analyze_penalty_block(&symmetrize(&fast_ata(&factor)))
                .expect("Gram spectrum")
                .eigenvalues
                .to_vec();
            let top = gram_spectrum.iter().copied().fold(0.0_f64, f64::max);
            incident_ranks.push(
                gram_spectrum
                    .iter()
                    .filter(|&&value| value > incident_cutoff * top)
                    .count(),
            );
            shipped_ranks.push(shipped_rank);
        }
        assert_eq!(
            incident_ranks,
            vec![8, 8, 7],
            "control: the incident's `dim·1e-10` cutoff must split the three builds, or this \
             fixture could not have caught the flip"
        );
        assert!(
            shipped_ranks.windows(2).all(|pair| pair[0] == pair[1]),
            "the axis-1 relevance rank must be the same at ℓ = 1.0004, 0.9970 and 0.9929: \
             {shipped_ranks:?}"
        );
    }
}

#[cfg(test)]
mod native_penalty_tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn native_primary_keeps_affine_trend_structurally_penalized_gam1816() {
        // gam#1816: REML may deselect the explicit DoublePenaltyNullspace slope
        // ridge.  The Primary Duchon component must therefore retain a tiny
        // native ridge on affine trend columns so those columns never become
        // realized-unpenalized aliases of the constrained kernel block.
        let centers = array![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.2],
            [0.2, 0.7],
        ];
        let order = DuchonNullspaceOrder::Linear;
        let poly_cols = polynomial_block_from_order(centers.view(), order).ncols();
        let mut workspace = BasisWorkspace::default();
        let z = kernel_constraint_nullspace(centers.view(), order, &mut workspace.cache)
            .expect("kernel constraint nullspace must build");
        let n_kernel = z.ncols();
        let candidates =
            duchon_native_penalty_candidates(centers.view(), None, 0.0, order, None, &z, None)
                .expect("native Duchon penalties must build");
        let primary = candidates
            .iter()
            .find(|candidate| matches!(candidate.source, PenaltySource::Primary))
            .expect("Primary candidate must be present");
        for col in (n_kernel + 1)..(n_kernel + poly_cols) {
            assert!(
                primary.matrix[[col, col]] > 0.0,
                "affine trend column {col} must carry the native ridge floor"
            );
        }
    }

    /// gam#2372: the Duchon trend block is the COMPLEMENTARY metric ridge
    /// `R = N(NᵀGN)Nᵀ`, not the metric projector `GN(NᵀGN)⁻¹NᵀG`. The two agree
    /// on how they weight the trend directions (both carry `NᵀGN`, the center
    /// FUNCTION metric restricted to the structural trends — this is what makes
    /// the block covariant under a center-chart reparameterization rather than a
    /// Euclidean coefficient shrinkage `NNᵀ`), but only the ridge has range
    /// exactly `span(N)`, so it annihilates the constant and the kernel block
    /// and keeps `null(Σ λ_k S_k) = span{1}`. The projector's range `span(GN)`
    /// leaks onto the constant. This test pins the ridge identity and the
    /// constant-annihilation property, and still discriminates against a
    /// Euclidean selector (for which `NᵀGN` would be the identity).
    #[test]
    fn native_trend_ridge_acts_as_center_function_metric_on_structural_trends() {
        let centers = array![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.2],
            [0.2, 0.7],
        ];
        let order = DuchonNullspaceOrder::Linear;
        let mut workspace = BasisWorkspace::default();
        let z = kernel_constraint_nullspace(centers.view(), order, &mut workspace.cache)
            .expect("kernel constraint nullspace");
        let n_kernel = z.ncols();
        let candidates =
            duchon_native_penalty_candidates(centers.view(), None, 0.0, order, None, &z, None)
                .expect("native Duchon penalties");
        let ridge = candidates
            .iter()
            .find(|candidate| matches!(candidate.source, PenaltySource::DoublePenaltyNullspace))
            .expect("affine Duchon basis must emit a trend ridge");
        let ridge = ridge.matrix.dense() * ridge.normalization_scale;

        let (center_kernel, amplification) =
            duchon_center_kernel_value_matrix(centers.view(), None, 0.0, order, None)
                .expect("center kernel");
        let center_kernel_design = fast_ab(&center_kernel, &z).mapv(|value| value * amplification);
        let center_mean: Vec<f64> = (0..centers.ncols())
            .map(|axis| centers.column(axis).sum() / centers.nrows() as f64)
            .collect();
        let mut centered = centers.clone();
        for axis in 0..centers.ncols() {
            let mean = center_mean[axis];
            centered.column_mut(axis).mapv_inplace(|value| value - mean);
        }
        let poly = polynomial_block_from_order(centered.view(), order);
        let mut center_design = Array2::<f64>::zeros((centers.nrows(), n_kernel + poly.ncols()));
        center_design
            .slice_mut(s![.., 0..n_kernel])
            .assign(&center_kernel_design);
        center_design.slice_mut(s![.., n_kernel..]).assign(&poly);
        let gram = symmetrize_penalty(&fast_ata(&center_design));
        let mut trend_frame = Array2::<f64>::zeros((center_design.ncols(), poly.ncols() - 1));
        for column in 1..poly.ncols() {
            trend_frame[[n_kernel + column, column - 1]] = 1.0;
        }

        // (1) The shipped block is exactly the complementary metric ridge
        // `R = N(NᵀGN)Nᵀ`.
        let trend_metric = trend_frame.t().dot(&gram).dot(&trend_frame);
        let reference = symmetrize_penalty(&fast_abt(
            &fast_ab(&trend_frame, &trend_metric),
            &trend_frame,
        ));
        let ridge_scale = reference
            .iter()
            .map(|value| value.abs())
            .fold(1.0_f64, f64::max);
        let ridge_err = (&ridge - &reference)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            ridge_err <= 2.0e-11 * ridge_scale,
            "Duchon trend ridge must equal N(NᵀGN)Nᵀ; error={ridge_err:.3e}, scale={ridge_scale:.3e}"
        );

        // (2) The ridge annihilates the constant (n_kernel is the constant poly
        // column) and the entire kernel block — range = span(trend frame), so
        // `null(Σ λ_k S_k) = span{1}` holds (gam#2372).
        for probe_col in 0..=n_kernel {
            let mut v = Array1::<f64>::zeros(center_design.ncols());
            v[probe_col] = 1.0;
            let rv_norm = ridge.dot(&v).iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!(
                rv_norm <= 2.0e-11 * ridge_scale,
                "trend ridge must annihilate column {probe_col} (constant/kernel); ||Rv||={rv_norm:.3e}"
            );
        }

        // (3) The metric is the genuine center FUNCTION metric on trends, not a
        // Euclidean coefficient selector: `NᵀGN` is materially off-identity.
        let identity = Array2::<f64>::eye(trend_metric.nrows());
        let metric_gap = (&trend_metric - &identity)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            metric_gap > 1e-3,
            "trend metric NᵀGN must be non-Euclidean (guards against coefficient shrinkage); gap={metric_gap:.3e}"
        );
    }
}

#[cfg(test)]
mod hybrid_high_dim_psd_tests {
    //! Regression tests for gam#1424: the high-dimensional hybrid
    //! (Duchon–Matérn) constrained bending penalty must be positive
    //! semidefinite. Before the fix, the kernel was assembled from an
    //! alternating partial-fraction sum whose individually-huge polyharmonic /
    //! Matérn blocks cancelled to the float noise floor; for d=16, p=2, s=7 the
    //! constrained spectrum was λ_min ≈ −0.264 after normalization. The
    //! cancellation-free single-integral kernel evaluation
    //! (`duchon_hybrid_kernel_stable_integral`) restores genuine PSD-ness.
    use super::*;
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    use ndarray::Array2;

    /// Deterministic pseudo-random centers in `[-1, 1]^d` (no RNG dependency in
    /// the core crate). A 64-bit SplitMix-style generator seeded from `(d, k)`.
    fn deterministic_centers(d: usize, k: usize) -> Array2<f64> {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15u64
            .wrapping_mul(d as u64 + 1)
            .wrapping_add(k as u64);
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            // Map to (−1, 1).
            (z as f64 / u64::MAX as f64) * 2.0 - 1.0
        };
        let mut c = Array2::<f64>::zeros((k, d));
        for i in 0..k {
            for j in 0..d {
                c[[i, j]] = next();
            }
        }
        c
    }

    /// Constrained bending-penalty spectrum λ_min for a hybrid Duchon smooth at
    /// the resolved (p, s) for the given dimension. Mirrors the construction in
    /// `duchon_native_penalty_candidates` (Z = null(Pᵀ), Ω = α²·ZᵀK_CC Z) but
    /// stops at the eigenvalues so the test can assert PSD-ness directly.
    fn hybrid_constrained_lambda_min(d: usize, s_order: usize) -> f64 {
        let centers = deterministic_centers(d, 4 * d);
        let nullspace = DuchonNullspaceOrder::Linear; // m = 2 ⇒ p = 2.
        let poly_block = polynomial_block_from_order(centers.view(), nullspace);
        let z = kernel_constraint_nullspace_from_matrix(poly_block.view())
            .expect("kernel null-space basis must build");
        let omega = duchon_constrained_bending_penalty(
            centers.view(),
            Some(1.0),
            s_order as f64,
            nullspace,
            None,
            &z,
        )
        .expect("hybrid constrained bending penalty must build and pass the PSD check");
        let sym = symmetrize(&omega);
        let (evals, _) = FaerEigh::eigh(&sym, Side::Lower).expect("eigh");
        let max_abs = evals.iter().copied().fold(0.0_f64, |a, v| a.max(v.abs()));
        let lambda_min = evals.iter().copied().fold(f64::INFINITY, f64::min);
        // Report in spectral (scale-relative) units so the assertion is
        // invariant to the penalty's overall magnitude.
        lambda_min / max_abs.max(f64::MIN_POSITIVE)
    }

    #[test]
    fn hybrid_d16_m2_s7_constrained_spectrum_is_psd_gam1424() {
        // The exact spectral density ρ^{-2p}(κ²+ρ²)^{-s} is nonnegative, so the
        // constrained Gram is PSD in exact arithmetic. Before gam#1424 the
        // partial-fraction kernel evaluation lost every significant digit here
        // and the normalized λ_min was ≈ −0.264. The stable single-integral
        // kernel keeps λ_min at the float noise floor. The bar is the noise
        // convention — "is this negative eigenvalue roundoff?" — read through
        // its own predicate at a unit spectrum, since `lambda_min_rel` is
        // already scale-relative. It used to restate the RANK constant's
        // arithmetic, which is a different question with the opposite safety
        // direction and would have dragged this refusal along with any move of
        // the rank cutoff (gam#4057); the two constants are equal today, so the
        // bar itself is unchanged. Do NOT weaken it.
        let d = 16;
        let n = 4 * d; // penalty dimension upper bound (kernel coeff frame).
        let tol = spectral_noise_tolerance(&Array1::from_elem(n, 1.0));
        let lambda_min_rel = hybrid_constrained_lambda_min(d, 7);
        assert!(
            lambda_min_rel >= -tol,
            "d=16, m=2, s=7 hybrid constrained spectrum not PSD: \
             λ_min/λ_max = {lambda_min_rel:.6e} (tol = −{tol:.6e}) (gam#1424)"
        );
    }

    #[test]
    fn hybrid_other_high_dims_constrained_spectrum_is_psd_gam1424() {
        // A spread of high-d hybrid orders that also lost positive-definiteness
        // through partial-fraction cancellation (d=8: ~7 digits lost; d=12: ~13;
        // d=10). Each must now be PSD to the float noise floor.
        for (d, s) in [(8usize, 3usize), (10, 4), (12, 5)] {
            let n = 4 * d;
            // The noise convention at a unit spectrum, as in the `d = 16` case
            // above and for the same reason (gam#4057).
            let tol = spectral_noise_tolerance(&Array1::from_elem(n, 1.0));
            let lambda_min_rel = hybrid_constrained_lambda_min(d, s);
            assert!(
                lambda_min_rel >= -tol,
                "d={d}, m=2, s={s} hybrid constrained spectrum not PSD: \
                 λ_min/λ_max = {lambda_min_rel:.6e} (tol = −{tol:.6e}) (gam#1424)"
            );
        }
    }

    #[test]
    fn a_materially_negative_constrained_spectrum_is_refused_as_an_indefinite_penalty_2735() {
        // The incremental κ realizer retreats from `IndefinitePenalty` and aborts the
        // fit on any other basis error, so the variant is the contract this refusal owes.
        let indefinite = Array2::from_diag(&ndarray::arr1(&[1.0, 0.5, -0.25]));
        let refused = reject_nonpsd_then_clamp_noise(&indefinite);
        assert!(
            matches!(refused, Err(BasisError::IndefinitePenalty { .. })),
            "a materially-negative mode must be refused as IndefinitePenalty, got {refused:?}"
        );
        // Control: a negative mode inside the noise floor dim·1e-10·λ_max is clamped.
        let noise = Array2::from_diag(&ndarray::arr1(&[1.0, 0.5, -1e-12]));
        let clamped = reject_nonpsd_then_clamp_noise(&noise)
            .expect("a noise-floor negative mode is clamped, not refused");
        let (evals, _) = FaerEigh::eigh(&clamped, Side::Lower).expect("eigh");
        assert!(
            evals.iter().all(|&v| v >= -3.0 * f64::EPSILON),
            "clamped spectrum {evals:?}"
        );
    }

    /// gam#2735: at the stress fixture's order (`d = 6`, `Linear` so `p = 2`,
    /// `s = 2`) the constrained bending penalty stays PSD at long length scales
    /// because the hybrid kernel is formed without its origin constant
    /// `φ(0) = pref · κ^{-2b} · G(0)`, which grows like `ℓ²` and which `Z`
    /// annihilates. On 500 deterministic centres along the fixture's ψ̄ ladder:
    /// 1. `Zᵀ K Z` is PSD to the penalty pipeline's own spectral cutoff at every rung;
    /// 2. `max|K_CC|` stays within `1 + |ψ̄|` of the pure κ → 0 kernel's, because the
    ///    only divergent term left is the `r² ln κ` null-space piece;
    /// 3. restoring the constant (today's representative) moves `Zᵀ K Z` only by
    ///    the roundoff of annihilating it, where today's build is well conditioned;
    /// 4. the restored constant reproduces materially negative modes at the trial.
    #[test]
    fn the_long_length_scale_constrained_penalty_is_psd_without_the_origin_constant_2735() {
        let d = 6;
        let s_order = 2usize;
        let centers = deterministic_centers(d, 500);
        let linear = DuchonNullspaceOrder::Linear;
        let p_order = duchon_p_from_nullspace_order(linear);
        let poly_block = polynomial_block_from_order(centers.view(), linear);
        let z = kernel_constraint_nullspace_from_matrix(poly_block.view())
            .expect("kernel null-space basis must build");
        let column_l1 = (0..z.ncols())
            .map(|col| z.column(col).iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
        let profile = duchon_radial_profile(p_order, s_order, d).expect("profile builds");
        let g0 = profile.origin_value().expect("b > 0 has an origin value");
        let max_abs = |m: &Array2<f64>| m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let project = |m: &Array2<f64>| fast_ab(&fast_atb(&z, m), &z);
        let min_eigenvalue_and_cutoff = |m: &Array2<f64>| {
            let (evals, _) = FaerEigh::eigh(&symmetrize(m), Side::Lower).expect("eigh");
            let min = evals.iter().copied().fold(f64::INFINITY, f64::min);
            (min, spectral_tolerance(&evals))
        };
        let (pure_kernel, pure_amp) = duchon_center_kernel_value_matrix(
            centers.view(),
            None,
            s_order as f64,
            linear,
            None,
        )
        .expect("pure centre kernel must build");
        let pure_magnitude = pure_amp * max_abs(&pure_kernel);
        let incumbent_psi_bar = -11.5135_f64;
        let trial_psi_bar = -16.8665_f64;
        let mut restored_at_trial = None;
        for psi_bar in [0.0_f64, -4.0, -8.0, incumbent_psi_bar, -14.19, -15.52825, trial_psi_bar] {
            let length_scale = (-psi_bar).exp();
            let (raw_kernel, amp) = duchon_center_kernel_value_matrix(
                centers.view(),
                Some(length_scale),
                s_order as f64,
                linear,
                None,
            )
            .expect("hybrid centre kernel must build");
            let kernel = raw_kernel.mapv(|v| v * amp);
            let omega = project(&kernel);
            let (min_ev, cutoff) = min_eigenvalue_and_cutoff(&omega);
            assert!(
                min_ev >= -cutoff,
                "(1) ψ̄={psi_bar}: λ_min(ZᵀKZ) = {min_ev:.3e} is below the cutoff −{cutoff:.3e}"
            );
            let magnitude = max_abs(&kernel);
            // The amplitude is `1/|φ|` at the reference pair, where both kernels are
            // largest. At ψ̄ = 0 this is therefore an equality of two products
            // `φ·(1/φ)`, each within ε of one.
            let rounding = 1.0 + 2.0 * f64::EPSILON;
            assert!(
                magnitude <= (1.0 + psi_bar.abs()) * pure_magnitude * rounding,
                "(2) ψ̄={psi_bar}: max|K_CC| = {magnitude:.3e} exceeds (1 + |ψ̄|) × the pure limit's \
                 {pure_magnitude:.3e}"
            );
            let origin = amp * profile.kappa_scale(1.0 / length_scale) * g0;
            let restored = kernel.mapv(|v| v + origin);
            let restored_omega = project(&restored);
            if psi_bar >= incumbent_psi_bar {
                let gap = max_abs(&(&restored_omega - &omega));
                let annihilation_roundoff =
                    2.0 * z.nrows() as f64 * f64::EPSILON * origin.abs() * column_l1 * column_l1;
                assert!(
                    gap <= annihilation_roundoff,
                    "(3) ψ̄={psi_bar}: restoring φ(0) = {origin:.3e} moves ZᵀKZ by {gap:.3e}, more \
                     than the roundoff of annihilating it ({annihilation_roundoff:.3e})"
                );
            }
            if psi_bar == trial_psi_bar {
                restored_at_trial = Some(restored_omega);
            }
        }
        let restored_omega = restored_at_trial.expect("the ladder ends at the trial");
        let (restored_min, restored_cutoff) = min_eigenvalue_and_cutoff(&restored_omega);
        assert!(
            restored_min < -restored_cutoff,
            "(4) restoring φ(0) at the trial ψ̄ must reproduce the refused spectrum: λ_min = \
             {restored_min:.3e} against the cutoff −{restored_cutoff:.3e}"
        );
    }
}

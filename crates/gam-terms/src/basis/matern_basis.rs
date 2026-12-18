//! Matérn smooths: the design, its penalties' derivatives and the derivatives in the length scales.

use super::*;

pub fn build_matern_basis(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    build_matern_basis_seeded(data, spec, AnisoSeedMode::AutoSeedFromGeometry, true)
}

/// `k(|A(x − c)|)` for one data row and one center, `A = diag(e^{η_a})` when
/// contrasts `η` are given.
fn matern_row_kernel(
    length_scale: f64,
    nu: MaternNu,
    aniso_log_scales: Option<&[f64]>,
) -> impl Fn(&[f64], &[f64]) -> f64 + Send + Sync + 'static {
    let axis_scales = aniso_log_scales.map(aniso_axis_scales);
    move |x, center| {
        let r = match &axis_scales {
            Some(scales) => stable_euclidean_norm(
                x.iter().zip(center).zip(scales).map(|((x, c), scale)| scale * (x - c)),
            ),
            None => stable_euclidean_norm(x.iter().zip(center).map(|(x, c)| x - c)),
        };
        matern_kernel_from_distance(r, length_scale, nu)
            .expect("validated Matérn inputs should not fail")
    }
}

/// What a Matérn build settles before it evaluates a row: the centers after the rank reduction
/// (#755), the periodic copies, the transform and the anisotropy. The values and both kinds of
/// ψ-derivatives take it from here, so their columns agree.
struct MaternGeometry {
    length_scale: f64,
    /// The surviving centers without their periodic copies, as the metadata keeps them.
    base_centers: Array2<f64>,
    centers: Array2<f64>,
    aniso: Option<Vec<f64>>,
    transform: Option<Array2<f64>>,
}

fn matern_geometry(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
    aniso_seed_mode: AnisoSeedMode,
) -> Result<MaternGeometry, BasisError> {
    let length_scale = spec.length_scale.resolved().ok_or_else(|| {
        BasisError::InvalidInput(
            "Matérn Auto length_scale must be resolved before basis construction".to_string(),
        )
    })?;
    validate_matern_length_scale(length_scale)?;
    let selected_centers = select_centers_by_strategy(data, &spec.center_strategy)?;
    // Leave out the centers that the kernel can't tell apart on these data (#755), before the
    // periodic copies are made, so that all that follows is built from the same centers.
    //
    // This happens once, in the fit. A `FrozenTransform` belongs to the centers of the fit, which
    // are reduced already. On the rows of a prediction the rank can be another one, and the
    // transform would no longer fit the columns (#1090).
    let base_centers = if matches!(
        spec.identifiability,
        MaternIdentifiability::FrozenTransform { .. }
    ) {
        selected_centers
    } else {
        matern_realized_centers(
            data,
            &selected_centers,
            length_scale,
            spec.nu,
            aniso_seed_mode,
            spec.aniso_log_scales.as_deref(),
        )?
    };
    let centers = expand_periodic_centers(&base_centers, spec.periodic.as_deref())?;
    // `Literal` takes contrasts of zero as they stand, an isotropic metric (#1042).
    // `AutoSeedFromGeometry` reads them as a request to start from the shape of the centers
    // ([`AnisoSeedMode`]).
    let aniso = resolve_matern_forward_aniso(
        aniso_seed_mode,
        centers.view(),
        spec.aniso_log_scales.as_deref(),
    );
    let transform = matern_identifiability_transform(centers.view(), &spec.identifiability)?;
    Ok(MaternGeometry {
        length_scale,
        base_centers,
        centers,
        aniso,
        transform,
    })
}

/// The penalties cost O(d²k³) and never touch the design or the metadata: a caller that reads
/// only those passes `realize_penalties = false` and gets empty penalty lists.
pub(crate) fn build_matern_basis_seeded(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
    aniso_seed_mode: AnisoSeedMode,
    realize_penalties: bool,
) -> Result<BasisBuildResult, BasisError> {
    let MaternGeometry {
        length_scale,
        base_centers,
        centers,
        aniso,
        transform: z_opt,
    } = matern_geometry(data, spec, aniso_seed_mode)?;
    let identifiability_transform = z_opt.clone();
    let design_cols =
        z_opt.as_ref().map_or(centers.nrows(), Array2::ncols) + usize::from(spec.include_intercept);
    let dense_bytes = dense_design_bytes(data.nrows(), design_cols);
    if data.ncols() == 0 || centers.nrows() == 0 {
        crate::bail_invalid_basis!(
            "Matérn basis requires at least one covariate dimension and one center"
        );
    }
    if data.iter().chain(centers.iter()).any(|value| !value.is_finite()) {
        crate::bail_invalid_basis!("Matérn basis requires finite data and center values");
    }
    if let Some(eta) = aniso.as_ref() {
        if eta.len() != data.ncols() {
            crate::bail_dim_basis!(
                "aniso_log_scales length {} does not match data dimension {}",
                eta.len(),
                data.ncols()
            );
        }
        if eta.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("aniso_log_scales must contain finite values");
        }
    }
    let kernel = matern_row_kernel(length_scale, spec.nu, aniso.as_deref());
    let operator = ChunkedKernelDesignOperator::new(
        Arc::new(data.to_owned()),
        Arc::new(centers.clone()),
        kernel,
        z_opt
            .as_ref()
            .map(|z| Arc::new(gam_problem::Gauge::from_block_transforms(&[z.clone()]))),
        spec.include_intercept
            .then(|| Arc::new(Array2::<f64>::ones((data.nrows(), 1)))),
    )
    .map_err(BasisError::InvalidInput)?;
    let design = if exceeds_memory_budget(data.nrows(), design_cols) {
        // log::debug! — deliberate memory-saving choice, not an anomaly.
        log::debug!(
            "Matérn basis switching to lazy chunked design: n={} p={} ({:.1} MiB dense)",
            data.nrows(),
            design_cols,
            dense_bytes as f64 / (1024.0 * 1024.0),
        );
        gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(operator))
    } else {
        gam_linalg::matrix::DenseDesignMatrix::from(operator.to_dense())
    };
    let design = DesignMatrix::Dense(design);
    // At another length than the design's the penalties would charge functions the design does not
    // hold (#706).
    let penalties = if realize_penalties {
        matern_operator_penalty_triplet_at_length_scale(
            base_centers.view(),
            spec.periodic.as_deref(),
            identifiability_transform.as_ref(),
            spec.nu,
            spec.include_intercept,
            aniso.as_deref(),
            length_scale,
        )?
    } else {
        FilteredPenalties { active: Vec::new(), dropped: Vec::new() }
    };
    let metadata = BasisMetadata::Matern {
        centers: base_centers,
        // `input_scale: ONE` below; see the Duchon builder in
        // `duchon_thinplate.rs` for why that makes this original units.
        length_scale: crate::OriginalUnits::new(length_scale),
        periodic: spec.periodic.clone(),
        nu: spec.nu,
        include_intercept: spec.include_intercept,
        identifiability_transform,
        input_scale: crate::IsotropicScale::ONE,
        aniso_log_scales: aniso,
    };
    Ok(BasisBuildResult {
        design,
        affine_offset: None,
        active_penalties: penalties.active,
        dropped_penalties: penalties.dropped,
        metadata,
    })
}

pub(crate) fn build_matern_design_psi_derivatives(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    z_opt: Option<&Array2<f64>>,
    aniso_log_scales: Option<&[f64]>,
) -> Result<ImplicitDesignPsiDerivative, BasisError> {
    build_design_psi_derivatives(
        data,
        centers,
        aniso_log_scales,
        false,
        z_opt.cloned(),
        None,
        usize::from(include_intercept),
        &RadialScalarKind::Matern { length_scale, nu },
        DesignKernelChart::IDENTITY,
    )
}

pub fn build_matern_basis_log_kappa_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
) -> Result<BasisPsiDerivativeBundle, BasisError> {
    let MaternGeometry {
        length_scale,
        centers,
        aniso,
        transform: z_opt,
        ..
    } = matern_geometry(data, spec, AnisoSeedMode::AutoSeedFromGeometry)?;
    let aniso = aniso.as_deref();
    let design_operator = build_matern_design_psi_derivatives(
        data,
        centers.view(),
        length_scale,
        spec.nu,
        spec.include_intercept,
        z_opt.as_ref(),
        aniso,
    )?;
    let (penalties_derivative, penaltiessecond_derivative) =
        MaternOperators::new(
            centers.view(),
            length_scale,
            spec.nu,
            spec.include_intercept,
            z_opt.as_ref(),
            aniso,
        )?
        .scale_derivatives()?;

    Ok(BasisPsiDerivativeBundle::operator_backed(
        design_operator,
        penalties_derivative,
        penaltiessecond_derivative,
    ))
}

/// The derivatives of the design in the log scale `psi_a` of each axis. These are the raw scales,
/// so moving all of them together is one of the directions. A Matérn kernel has no other factor
/// that depends on them.
pub(crate) fn build_matern_design_psi_aniso_derivatives(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    eta: &[f64],
    include_intercept: bool,
    z_opt: Option<&Array2<f64>>,
) -> Result<AnisoBasisPsiDerivatives, BasisError> {
    build_aniso_design_psi_derivatives(
        data,
        centers,
        eta,
        z_opt.cloned(),
        None,
        usize::from(include_intercept),
        &RadialScalarKind::Matern { length_scale, nu },
        DesignKernelChart::IDENTITY,
    )
}

/// Build per-axis ψ_a derivatives for anisotropic Matérn terms, including
/// both design-matrix and penalty derivatives.
///
/// For each axis a (0..d), produces exact first and second derivatives.
pub fn build_matern_basis_log_kappa_aniso_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
) -> Result<AnisoBasisPsiDerivatives, BasisError> {
    if spec.aniso_log_scales.is_none() {
        return Err(BasisError::InvalidInput(
            "aniso derivatives require aniso_log_scales to be set".to_string(),
        ));
    }
    let dim = data.ncols();

    let MaternGeometry {
        length_scale,
        centers,
        aniso,
        transform: z_opt,
        ..
    } = matern_geometry(data, spec, AnisoSeedMode::Literal)?;
    let eta = aniso.as_deref().ok_or_else(|| {
        BasisError::InvalidInput(
            "aniso derivatives require resolved aniso_log_scales from the value build".to_string(),
        )
    })?;
    if eta.len() != dim {
        crate::bail_dim_basis!(
            "resolved aniso_log_scales length {} != data dimension {dim}",
            eta.len()
        );
    }

    let mut result = build_matern_design_psi_aniso_derivatives(
        data,
        centers.view(),
        length_scale,
        spec.nu,
        eta,
        spec.include_intercept,
        z_opt.as_ref(),
    )?;

    let (per_axis, cross_pairs, cross_provider) = MaternOperators::new(
        centers.view(),
        length_scale,
        spec.nu,
        spec.include_intercept,
        z_opt.as_ref(),
        Some(eta),
    )?
    .axis_derivatives()?;
    (result.penalties_first, result.penalties_second_diag) = per_axis.into_iter().unzip();
    result.penalties_cross_pairs = cross_pairs;
    result.penalties_cross_provider = Some(cross_provider);

    // The derivatives in `psi_a` are not centered over the axes (gam#1376).
    //
    // `spatial_term_psi_to_length_scale_and_aniso` makes both the length scale
    // `ℓ = exp(−mean(psi))` and the contrasts `eta_a = psi_a − mean(psi)` from the raw `psi`. In
    // the argument of the kernel the mean cancels:
    //
    // x² = r²/ℓ² = Σ_a exp(2·(psi_a − mean(psi)))·exp(2·mean(psi))·h_a² = Σ_a exp(2·psi_a)·h_a².
    //
    // So the derivative is `∂φ/∂psi_a = q·s_a`, which the builders give. Moving all `psi` together
    // changes `ℓ`. The projection `I − 11ᵀ/d` would take that direction out of the gradient, and it
    // would no longer be the slope of the criterion.

    Ok(result)
}

/// The centers without those that the kernel can't tell apart on `data` (#755).
///
/// With a fixed length scale, many centers in a small cloud give columns that are nearly the same,
/// and the check of the fit's columns refuses a design whose columns depend on each other. The rank
/// is that of the kernel's columns on the data, by a QR with pivoting at the tolerance of that
/// check, so centers go exactly where it would refuse. The first `rank` pivots stay, in their old
/// order.
pub(crate) fn matern_rank_reduce_centers(
    data: ArrayView2<'_, f64>,
    centers: &Array2<f64>,
    length_scale: f64,
    nu: MaternNu,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Array2<f64>, BasisError> {
    let k = centers.nrows();
    let n = data.nrows();
    // One column can't depend on others. With more centers than rows the rank is at most the number
    // of rows, so that case is checked like any other.
    if k <= 1 {
        return Ok(centers.clone());
    }
    let mut kernel_block = Array2::<f64>::zeros((n, k));
    let axis_scales = aniso_log_scales.map(aniso_axis_scales);
    let centers_view = centers.view();
    kernel_block
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .try_for_each(|(i, mut row)| {
            for j in 0..k {
                let r = if let Some(scales) = axis_scales.as_deref() {
                    aniso_distance_rows_with_scales(data, i, centers_view, j, scales)
                } else {
                    euclidean_distance_rows(data, i, centers_view, j)
                };
                row[j] = matern_kernel_from_distance(r, length_scale, nu)?;
            }
            Ok::<(), BasisError>(())
        })?;
    let rrqr = rrqr_with_permutation(&kernel_block).map_err(BasisError::LinalgError)?;
    if rrqr.rank >= k {
        return Ok(centers.clone());
    }
    // Every center gives the same values on these data, so there is nothing to fit. A smooth
    // without columns would not fit its own transform (#1090). The length scale is far too large
    // for the data, or the points nearly coincide, and the user has to know.
    if rrqr.rank == 0 {
        crate::bail_invalid_basis!(
            "Matérn smooth has data-supported numerical rank 0: all {k} center(s) are \
             numerically collinear at length_scale={length_scale} on this data cloud, so the \
             kernel basis is degenerate (no independent columns). Reduce length_scale, spread \
             the coordinate cloud, or drop this term (#1090/#755)."
        );
    }
    let mut keep = rrqr.column_permutation[..rrqr.rank].to_vec();
    keep.sort_unstable();
    log::debug!(
        "Matérn centers reduced from {k} to {} (data-supported numerical rank): \
         requested centers exceed the kernel's rank at length_scale={length_scale}, so \
         {} collinear basis column(s) were dropped to keep the basis full-rank (#755).",
        rrqr.rank,
        k - rrqr.rank,
    );
    let mut reduced = Array2::<f64>::zeros((keep.len(), centers.ncols()));
    for (new_row, &old_row) in keep.iter().enumerate() {
        reduced.row_mut(new_row).assign(&centers.row(old_row));
    }
    Ok(reduced)
}

/// The centers that a fit on `data` uses: the chosen ones after the rank reduction (#755), in the
/// metric that the design has for `aniso_seed_mode`.
pub(crate) fn matern_realized_centers(
    data: ArrayView2<'_, f64>,
    selected_centers: &Array2<f64>,
    length_scale: f64,
    nu: MaternNu,
    aniso_seed_mode: AnisoSeedMode,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Array2<f64>, BasisError> {
    let reduce_aniso =
        resolve_matern_forward_aniso(aniso_seed_mode, selected_centers.view(), aniso_log_scales);
    matern_rank_reduce_centers(
        data,
        selected_centers,
        length_scale,
        nu,
        reduce_aniso.as_deref(),
    )
}

#[cfg(test)]
mod matern_rough_kernel_log_kappa_alignment_tests {
    use super::*;
    use ndarray::Array2;

    fn centers_1d() -> Array2<f64> {
        Array2::from_shape_vec((6, 1), vec![0.0, 0.15, 0.4, 0.55, 0.8, 1.0]).expect("6x1 centers")
    }

    fn rough_spec(centers: &Array2<f64>, log_kappa: f64) -> MaternBasisSpec {
        MaternBasisSpec {
            center_strategy: CenterStrategy::UserProvided(centers.clone()),
            periodic: None,
            length_scale: MaternLengthScale::fixed((-log_kappa).exp()),
            nu: MaternNu::Half,
            include_intercept: false,
            identifiability: Default::default(),
            aniso_log_scales: None,
        }
    }

    fn forward_penalties(centers: &Array2<f64>, log_kappa: f64) -> Vec<Array2<f64>> {
        build_matern_basis(centers.view(), &rough_spec(centers, log_kappa))
            .expect("ν = 1/2 Matérn basis in 1-D")
            .active_penalties
            .into_iter()
            .map(|penalty| penalty.matrix)
            .collect()
    }

    fn max_abs(a: &Array2<f64>) -> f64 {
        a.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
    }

    /// ν = 1/2 keeps only the mass operator (#707), so the non-double-penalty
    /// κ-derivative bundle must carry exactly the forward active blocks — not the
    /// canonical tension/stiffness blocks the forward build never has, which the
    /// positional `penalty_start + j` numbering downstream would attach to other
    /// penalties — and the surviving block must be the derivative of the forward
    /// penalty.
    #[test]
    fn rough_matern_log_kappa_derivatives_align_with_forward_penalties() {
        let centers = centers_1d();
        let log_kappa: f64 = 0.4;
        let bundle = build_matern_basis_log_kappa_derivatives(
            centers.view(),
            &rough_spec(&centers, log_kappa),
        )
        .expect("ν = 1/2 κ-derivative bundle");
        let first = bundle.first.penalties_derivative;
        let second = bundle.second.penaltiessecond_derivative;
        let center = forward_penalties(&centers, log_kappa);
        assert_eq!(center.len(), 1, "ν = 1/2 keeps the mass operator alone");
        assert_eq!(
            first.len(),
            center.len(),
            "first-derivative blocks must match the forward list"
        );
        assert_eq!(
            second.len(),
            center.len(),
            "second-derivative blocks must match the forward list"
        );

        let h = 1e-4;
        let plus = forward_penalties(&centers, log_kappa + h);
        let minus = forward_penalties(&centers, log_kappa - h);
        let fd_first = (&plus[0] - &minus[0]) / (2.0 * h);
        let fd_second = (&plus[0] - &(&center[0] * 2.0) + &minus[0]) / (h * h);
        let first_gap = max_abs(&(&first[0].matrix - &fd_first));
        let second_gap = max_abs(&(&second[0].matrix - &fd_second));
        let first_scale = max_abs(&fd_first).max(1.0);
        let second_scale = max_abs(&fd_second).max(1.0);
        assert!(first_gap < 1e-5 * first_scale, "∂S₀/∂ψ gap {first_gap:.3e}");
        assert!(
            second_gap < 1e-3 * second_scale,
            "∂²S₀/∂ψ² gap {second_gap:.3e}"
        );
    }

    /// A sweep of any size evaluates the Matérn jets pair by pair, so every entry of
    /// the design derivatives carries its own rounding, not that of an interpolation
    /// over all radii.
    #[test]
    fn matern_log_kappa_design_derivatives_are_exact_in_a_large_sweep() {
        let (n, k, length_scale, nu) = (400, 50, 0.2, MaternNu::FiveHalves);
        assert!(n * k >= RADIAL_PROFILE_MIN_PAIRS);
        let data = Array2::from_shape_fn((n, 1), |(i, _)| 1e-3 + i as f64 / (n - 1) as f64);
        let centers = Array2::from_shape_fn((k, 1), |(j, _)| j as f64 / (k - 1) as f64);
        let spec = MaternBasisSpec {
            nu,
            length_scale: MaternLengthScale::fixed(length_scale),
            identifiability: MaternIdentifiability::FrozenTransform {
                transform: Array2::eye(k),
            },
            ..rough_spec(&centers, 0.0)
        };
        let operator = build_matern_basis_log_kappa_derivatives(data.view(), &spec)
            .expect("Matérn κ-derivative bundle")
            .implicit_operator
            .expect("design derivative operator");
        let first = operator.matrix(PsiDerivative::First(0)).expect("first derivative");
        let second = operator
            .matrix(PsiDerivative::Second(0, 0))
            .expect("second derivative");
        for i in 0..n {
            for j in 0..k {
                let r = (data[[i, 0]] - centers[[j, 0]]).abs();
                // The kernel is (1 + a + a²/3) e^{-a}, and κ ∂a/∂κ = a.
                let a = 5.0_f64.sqrt() * r / length_scale;
                let exact_first = -a * a * (1.0 + a) / 3.0 * (-a).exp();
                let exact_second = a * a * (a * a - 2.0 * a - 2.0) / 3.0 * (-a).exp();
                for (got, exact) in [
                    (first[[i, j]], exact_first),
                    (second[[i, j]], exact_second),
                ] {
                    assert!(
                        (got - exact).abs() <= 1e-14,
                        "pair ({i}, {j}) at r={r}: {got:e} against {exact:e}"
                    );
                }
            }
        }
    }

    /// A contrast past ±50 was once pinned there, which gave another metric's derivatives (#3779).
    #[test]
    fn axis_derivatives_are_exact_for_contrasts_beyond_fifty_3779() {
        // Every scaled step is of order 1, so the kernel and its derivatives are too.
        let steps = [0.9_f64, 0.3, -0.4];
        let centers = Array2::<f64>::zeros((1, 3));
        let r2: f64 = steps.iter().map(|step| step * step).sum();
        let decay = (-(3.0 * r2).sqrt()).exp();
        for eta in [[80.0_f64, 0.0, 0.0], [80.0, -80.0, 0.0]] {
            let mean = eta.iter().sum::<f64>() / 3.0;
            let data = Array2::from_shape_fn((1, 3), |(_, a)| steps[a] * (mean - eta[a]).exp());
            let operator = build_matern_design_psi_aniso_derivatives(
                data.view(),
                centers.view(),
                1.0,
                MaternNu::ThreeHalves,
                &eta,
                false,
                None,
            )
            .expect("Matérn axis derivatives")
            .implicit_operator
            .expect("design derivative operator");
            for a in 0..3 {
                // The kernel is (1 + x) e^{-x} with x² = 3 Σ_a s_a and ∂s_a/∂ψ_a = 2 s_a.
                let first = -3.0 * steps[a].powi(2) * decay;
                let got = operator.matrix(PsiDerivative::First(a)).expect("first derivative")[[0, 0]];
                assert!((got - first).abs() < 1e-12, "{eta:?}, axis {a}: {got} against {first}");
                for b in 0..3 {
                    let both = 9.0 * (steps[a] * steps[b]).powi(2) / (3.0 * r2).sqrt() * decay;
                    let second = if a == b { both + 2.0 * first } else { both };
                    let got = operator
                        .matrix(PsiDerivative::Second(a, b))
                        .expect("second derivative")[[0, 0]];
                    assert!(
                        (got - second).abs() < 1e-12,
                        "{eta:?}, axes {a} and {b}: {got} against {second}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod matern_basis_size_tests {
    use super::*;

    /// Deterministic n×2 standardized-style cloud, matching the issue's setup
    /// (standardized inputs, default length_scale ≈ 1.0). A low-discrepancy
    /// additive-recurrence sequence in [0,1)² is pushed through the inverse
    /// standard-normal CDF so the marginals are ~N(0,1): most mass sits in a
    /// tight ±2 core where centers pack densely. No RNG seeds. This is the cloud
    /// on which the FIXED-length-scale kernel goes numerically collinear as `k`
    /// grows (the #1731 cap), exactly as it does on real standardized data.
    fn standardized_2d_cloud(n: usize) -> Array2<f64> {
        // Acklam's rational approximation to the inverse standard-normal CDF.
        // Accurate to ~1e-9 over (0,1); plenty for generating a test cloud.
        fn inv_norm_cdf(p: f64) -> f64 {
            let a = [
                -3.969_683_028_665_376e1,
                2.209_460_984_245_205e2,
                -2.759_285_104_469_687e2,
                1.383_577_518_672_690e2,
                -3.066_479_806_614_716e1,
                2.506_628_277_459_239e0,
            ];
            let b = [
                -5.447_609_879_822_406e1,
                1.615_858_368_580_409e2,
                -1.556_989_798_598_866e2,
                6.680_131_188_771_972e1,
                -1.328_068_155_288_572e1,
            ];
            let c = [
                -7.784_894_002_430_293e-3,
                -3.223_964_580_411_365e-1,
                -2.400_758_277_161_838e0,
                -2.549_732_539_343_734e0,
                4.374_664_141_464_968e0,
                2.938_163_982_698_783e0,
            ];
            let d = [
                7.784_695_709_041_462e-3,
                3.224_671_290_700_398e-1,
                2.445_134_137_142_996e0,
                3.754_408_661_907_416e0,
            ];
            let plow = 0.024_25;
            let phigh = 1.0 - plow;
            if p < plow {
                let q = (-2.0 * p.ln()).sqrt();
                (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                    / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
            } else if p <= phigh {
                let q = p - 0.5;
                let r = q * q;
                (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
                    / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
            } else {
                let q = (-2.0 * (1.0 - p).ln()).sqrt();
                -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                    / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
            }
        }
        let mut data = Array2::<f64>::zeros((n, 2));
        let g1 = 0.754_877_666_246_692_8_f64;
        let g2 = 0.569_840_290_998_021_2_f64;
        for i in 0..n {
            let t = (i + 1) as f64;
            let u1 = (t * g1).fract().clamp(1e-6, 1.0 - 1e-6);
            let u2 = (t * g2).fract().clamp(1e-6, 1.0 - 1e-6);
            data[[i, 0]] = inv_norm_cdf(u1);
            data[[i, 1]] = inv_norm_cdf(u2);
        }
        data
    }

    /// A `k`-point quasi-uniform grid of centers over the standardized core
    /// `[-2.5, 2.5]²`. Using an explicit center grid (rather than
    /// `FarthestPoint`, which can never select more centers than data rows) lets
    /// us request center counts that genuinely stress the kernel's numerical
    /// rank at a fixed length scale — the exact regime of #1731.
    fn center_grid(k: usize) -> Array2<f64> {
        let side = (k as f64).sqrt().ceil() as usize;
        let mut pts = Vec::with_capacity(k);
        let lo = -2.5_f64;
        let hi = 2.5_f64;
        'outer: for i in 0..side {
            for j in 0..side {
                if pts.len() == k {
                    break 'outer;
                }
                let fx = if side <= 1 {
                    0.5
                } else {
                    i as f64 / (side - 1) as f64
                };
                let fy = if side <= 1 {
                    0.5
                } else {
                    j as f64 / (side - 1) as f64
                };
                pts.push([lo + fx * (hi - lo), lo + fy * (hi - lo)]);
            }
        }
        let mut out = Array2::<f64>::zeros((pts.len(), 2));
        for (r, p) in pts.iter().enumerate() {
            out[[r, 0]] = p[0];
            out[[r, 1]] = p[1];
        }
        out
    }

    /// Centers surviving `matern_rank_reduce_centers` for a dense `k`-center
    /// grid over the data cloud `data`, evaluated at `length_scale`. This is the
    /// realized basis width before identifiability (the column count the design
    /// carries), so it is the quantity #1731 reports as "basis_cols".
    fn surviving_centers(data: ArrayView2<'_, f64>, k: usize, length_scale: f64) -> usize {
        let centers = center_grid(k);
        matern_rank_reduce_centers(data, &centers, length_scale, MaternNu::FiveHalves, None)
            .map(|reduced| reduced.nrows())
            .expect("rank reduce succeeds")
    }

    /// Regression for #1731: requesting more Matérn centers must realize more
    /// (numerically independent) basis columns.
    ///
    /// At a FIXED length scale the realized basis saturates in numerical rank and
    /// then *decreases* as `k` grows (the centers pack denser than the kernel can
    /// resolve, so `matern_rank_reduce_centers` drops them) — `k` becomes a
    /// no-op or even anti-helpful. The density-adaptive auto length scale
    /// (`auto_initial_length_scale_for_centers`) shrinks with the center spacing,
    /// so a richer `k` keeps producing more independent columns.
    ///
    /// This test FAILS before the fix (fixed-scale cap) and PASSES after
    /// (density-adaptive seed grows monotonically with `k`).
    #[test]
    fn matern_basis_grows_with_requested_k() {
        let n = 500;
        let data = standardized_2d_cloud(n);
        let ks = [20usize, 40, 60, 100, 150];

        // Fixed-length-scale baseline (the bug): a scale several times the
        // standardized data extent — the over-smoothed regime #1731 describes. At
        // this fixed scale the realized basis SATURATES in numerical rank and
        // then DECREASES as k grows (k becomes a no-op / anti-helpful).
        let fixed_ls = 40.0;
        let fixed: Vec<usize> = ks
            .iter()
            .map(|&k| surviving_centers(data.view(), k, fixed_ls))
            .collect();

        // Sanity: the fixed scale really does exhibit the bug on this cloud —
        // the realized basis caps well below the requested k (so a test that
        // relied on the fixed scale would FAIL the "grows with k" contract
        // below). This is the pre-fix behavior the density-adaptive seed fixes.
        let fixed_last_dbg = *fixed.last().unwrap();
        assert!(
            fixed_last_dbg < *ks.last().unwrap(),
            "expected the FIXED length scale to cap the basis below k (the #1731 bug); \
             got fixed={fixed:?} for ks={ks:?}"
        );

        // Density-adaptive auto length scale: this is the fix. It is derived from
        // the center grid's own range/density, exactly as `matern(.., k=K)` now
        // seeds the kernel through the planner's auto-init.
        let adaptive: Vec<usize> = ks
            .iter()
            .map(|&k| {
                let centers = center_grid(k);
                let ls = crate::smooth::auto_initial_length_scale_for_centers(
                    centers.view(),
                    &[0, 1],
                    k,
                );
                surviving_centers(data.view(), k, ls)
            })
            .collect();

        eprintln!(
            "MATERN_BASIS_COLS ks={ks:?} FIXED_LS={fixed_ls} fixed={fixed:?} adaptive={adaptive:?}"
        );

        // The discriminating contract: the adaptive basis grows monotonically.
        for w in adaptive.windows(2) {
            assert!(
                w[1] >= w[0],
                "adaptive Matérn basis must not shrink as k grows: {ks:?} -> {adaptive:?}"
            );
        }

        // Each adaptive width must reach ≥ 0.9·min(k, n_limit): up to the data
        // cloud's own support the density-adaptive seed realizes nearly the full
        // requested center count instead of the fixed-scale cap.
        for (&k, &c) in ks.iter().zip(adaptive.iter()) {
            let ceiling = k.min(n);
            let target = (ceiling as f64 * 0.9).floor() as usize;
            assert!(
                c >= target,
                "adaptive Matérn basis for k={k} realized only {c} centers, expected ≥ {target} \
                 (adaptive={adaptive:?} for ks={ks:?})"
            );
        }

        // The fix must strictly beat the fixed-scale cap in the over-specified
        // band. At k=150 the fixed scale has saturated/decreased well below k,
        // while the adaptive scale keeps (nearly) all requested centers.
        let k_last = *ks.last().unwrap();
        let fixed_last = *fixed.last().unwrap();
        let adaptive_last = *adaptive.last().unwrap();
        assert!(
            adaptive_last > fixed_last,
            "density-adaptive seed must realize MORE centers than the fixed-scale cap at \
             k={k_last}: fixed={fixed_last} adaptive={adaptive_last}"
        );
    }
}

/// The mass, tension, stiffness and, from ν = 5/2 on, third-order energies of a Matérn smooth
/// at its centers, each normalized and with a strength of its own.
///
/// They stand in place of the kernel norm `β'K_CCβ` of mgcv's `bs="gp"`. With the kernel norm
/// the error for ν = 3/2 was the same (0.0554), and `matern(x, nu=5/2)` on sin(2π·8·x) was
/// flattened (error 0.70), because one strength cannot let a high frequency through (#1074).
///
/// `effective_length_scale` is in the frame of the centers. The builder and the search over
/// the length scale both come here. Which energies there are follows from the smoothness of
/// the kernel and not from its length scale, and `operator_chart_scale` keeps that true in f64.
pub fn matern_operator_penalty_triplet_at_length_scale(
    centers: ArrayView2<'_, f64>,
    periodic: Option<&[Option<f64>]>,
    identifiability_transform: Option<&Array2<f64>>,
    nu: MaternNu,
    include_intercept: bool,
    aniso_log_scales: Option<&[f64]>,
    effective_length_scale: f64,
) -> Result<FilteredPenalties, BasisError> {
    let centers = expand_periodic_centers(&centers.to_owned(), periodic)?;
    let operators = MaternOperators::new(
        centers.view(),
        effective_length_scale,
        nu,
        include_intercept,
        identifiability_transform,
        aniso_log_scales,
    )?;
    filter_penalty_candidates(operators.candidates()?)
}

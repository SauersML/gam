//! Matérn smooths: the design, its penalties' derivatives and the derivatives in the length scales.

use super::*;

pub fn build_matern_basis(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    let mut workspace = BasisWorkspace::default();
    build_matern_basiswithworkspace(data, spec, &mut workspace)
}

pub fn build_matern_basiswithworkspace(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
    workspace: &mut BasisWorkspace,
) -> Result<BasisBuildResult, BasisError> {
    build_matern_basis_seeded(data, spec, workspace, AnisoSeedMode::AutoSeedFromGeometry, true)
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

/// What a Matérn build settles before it evaluates a row. The value build and both
/// ψ-derivative builds take it from here, so their columns agree by construction:
/// the rank reduction (#755) and the periodic copies decide the column count, and
/// the transform and the anisotropy are resolved over the surviving centers.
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
    // Drop redundant centers when an over-specified `centers=K` exceeds the
    // Matérn kernel's numerical rank on the data cloud (#755). Reducing the base
    // (pre-periodic-expansion) center set keeps the stored metadata, the
    // periodic replication, the identifiability transform, and the penalty all
    // built from the same full-rank center subset. The contrasts used for the
    // rank Gram come from the selected centers so anisotropy is honored.
    //
    // The reduction depends on the realized kernel rank over *this* data cloud,
    // so it must run exactly once — at the cold (train-time) build that also
    // builds the identifiability transform over the surviving centers. A
    // `FrozenTransform` build replays a fit whose centers (pinned `UserProvided`)
    // and transform were already reduced and frozen mutually consistently; the
    // prediction/replay data cloud is different (and often smaller or degenerate)
    // and re-running RRQR here would prune to a *different* count (e.g. 16→0),
    // leaving a stale N-row transform over a reduced-column basis and a hard
    // "centers vs transform rows" dimension mismatch at predict time (#1090).
    // When frozen, keep the pinned centers verbatim.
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
    // Resolve the anisotropy contrasts for the forward design (see
    // `resolve_matern_forward_aniso` / [`AnisoSeedMode`]): `Literal` honors an
    // explicit all-zero η as the isotropic metric (#1042), while
    // `AutoSeedFromGeometry` (the default for internal/fit builds) seeds η from
    // the knot cloud — the κ-optimizer's seeding sentinel.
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
    workspace: &mut BasisWorkspace,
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
        shared_owned_data_matrix(data, &workspace.cache),
        Arc::new(centers.clone()),
        kernel,
        z_opt
            .as_ref()
            .map(|z| Arc::new(gam_problem::Gauge::from_block_transforms(&[z.clone()]))),
        spec.include_intercept
            .then(|| Arc::new(Array2::<f64>::ones((data.nrows(), 1)))),
        workspace.policy().material_policy(),
    )
    .map_err(BasisError::InvalidInput)?;
    let design = if should_use_lazy_spatial_design(data.nrows(), design_cols, workspace.policy()) {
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

pub(crate) fn gram_and_psi_derivatives_from_operator(
    d: &Array2<f64>,
    d_psi: &Array2<f64>,
    d_psi_psi: &Array2<f64>,
) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    //   S = DᵀD,  S' = DᵀD' + (DᵀD')ᵀ,  S'' = P + Pᵀ with P = DᵀD'' + D'ᵀD'.
    let first = fast_atb(d, d_psi);
    let second = fast_atb(d, d_psi_psi) + fast_ata(d_psi);
    (fast_ata(d), &first + &first.t(), &second + &second.t())
}

/// `∂²(S/‖S‖_F)/∂ψ_a∂ψ_b` from the raw penalty `S` and its raw derivatives.
///
/// With `c = ‖S‖_F`, `u = S/c`, `u_a = S_a/c`, `u_b = S_b/c` and `u_ab = S_ab/c`:
///
///   u_ab − ⟨u,u_a⟩·u_b − ⟨u,u_b⟩·u_a + (3⟨u,u_a⟩⟨u,u_b⟩ − ⟨u_a,u_b⟩ − ⟨u,u_ab⟩)·u.
///
/// Only ratios to `c` enter. The Gram of a derivative operator decays like
/// `exp(−2κr)`, and the powers of `c` in the expanded quotient rule leave the range of
/// `f64` long before `S` does. An exactly zero penalty has no direction to follow.
pub(crate) fn normalize_penalty_cross_psi_derivative(
    s: &Array2<f64>,
    s_a: &Array2<f64>,
    s_b: &Array2<f64>,
    s_ab: &Array2<f64>,
) -> Array2<f64> {
    let c = stable_euclidean_norm(s.iter().copied());
    if c == 0.0 {
        return Array2::<f64>::zeros(s.raw_dim());
    }
    let [u, u_a, u_b, u_ab] = [s, s_a, s_b, s_ab].map(|m| m.mapv(|v| v / c));
    let (along_a, along_b) = ((&u * &u_a).sum(), (&u * &u_b).sum());
    let along = 3.0 * along_a * along_b - (&u_a * &u_b).sum() - (&u * &u_ab).sum();
    u_ab - u_b * along_a - u_a * along_b + u * along
}

/// The Frobenius-normalized penalty `S/c`, its first and second ψ-derivative, and `c`.
///
/// The value follows [`normalize_penalty`], so an exactly zero penalty keeps scale 1. Its
/// derivatives are zero.
pub(crate) fn normalize_penaltywith_psi_derivatives(
    s: &Array2<f64>,
    s_psi: &Array2<f64>,
    s_psi_psi: &Array2<f64>,
) -> (Array2<f64>, Array2<f64>, Array2<f64>, f64) {
    let (u, c) = normalize_penalty(s);
    if u.iter().all(|&v| v == 0.0) {
        let zero = Array2::<f64>::zeros(s.raw_dim());
        return (u, zero.clone(), zero, c);
    }
    let u_psi = s_psi.mapv(|v| v / c);
    let along = (&u * &u_psi).sum();
    let first = u_psi - &u * along;
    let second = normalize_penalty_cross_psi_derivative(s, s_psi, s_psi, s_psi_psi);
    (u, first, second, c)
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

/// Build per-axis ψ_a design-matrix derivatives for anisotropic Matérn terms.
///
/// The optimized coordinates are the raw per-axis log-scales `psi_a`, so the
/// isotropic all-ones direction is part of this coordinate system. For Matérn
/// kernels there is no extra isotropic prefactor, so the raw-`psi` derivatives
/// are exactly the familiar shape-only terms.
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

    // gam#1376 — NO cross-axis centering of the per-axis ψ derivatives.
    //
    // The κ-optimizer's per-axis coordinate is the RAW `psi_a`, decoded by
    // `spatial_term_psi_to_length_scale_and_aniso` into BOTH halves of the
    // metric at once: the global length scale `ℓ = exp(−mean(psi))` AND the
    // centered contrast `eta_a = psi_a − mean(psi)` (which is then passed as
    // `aniso_log_scales`, already mean-zero). In the kernel argument these two
    // recombine. The Matérn design uses `x = r/ℓ` with the centered-contrast
    // distance `r = √(Σ_a exp(2·eta_a)·h_a²)` (`aniso_distance_and_components`,
    // `centered_aniso_metric_weights`), so
    //
    //   x² = r²/ℓ² = Σ_a exp(2·(psi_a − mean(psi)))·exp(2·mean(psi))·h_a²
    //              = Σ_a exp(2·psi_a)·h_a²,
    //
    // i.e. the `mean(psi)` cancels EXACTLY and the effective per-axis exponent
    // is the raw `psi_a`. Therefore the criterion derivative w.r.t. the
    // optimizer coordinate `psi_a` is the NATIVE, un-centered per-axis ψ
    // derivative `∂φ/∂psi_a = q·s_a` that the per-axis builders already produce
    // (`design_first`, `penalties_first`, `penalties_second_diag`, and the cross
    // provider).
    //
    // An earlier #1376 change installed the centering projection
    // `P = I − 11ᵀ/d` (∂F/∂η_a = ∂F/∂ψ_a − (1/d)Σ_b ∂F/∂ψ_b) on the reasoning
    // that a uniform η-shift is a no-op of the centered metric. That reasoning
    // omits the length-scale half of the coordinate map: a uniform shift of the
    // optimizer coordinate `psi` is NOT a no-op — it rescales `ℓ`. P annihilated
    // the all-ones (global-scale) direction, making the analytic outer gradient
    // sum-zero / antisymmetric while the FD of the full criterion (which moves
    // raw `psi`, hence both `ℓ` and the contrast) is not, yielding the rel≈0.85
    // FD gap. Removing the projection restores agreement; the per-axis contrast
    // `g_signal − g_noise` (an FD-visible descent direction) is unchanged by the
    // removal, since centering only subtracts a common mean from every axis.

    Ok(result)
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
        let first = operator.materialize_first(0).expect("first derivative");
        let second = operator
            .materialize_second_diag(0)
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
}

#[cfg(test)]
mod penalty_normalization_tests {
    use super::*;
    use ndarray::array;

    /// The normalized penalty does not depend on the scale of the raw one, so neither do
    /// its derivatives, down to scales whose square and cube are not representable.
    #[test]
    fn normalized_penalty_derivatives_do_not_depend_on_the_raw_scale() {
        let s = array![[2.0, 0.3, 0.1], [0.3, 1.5, -0.4], [0.1, -0.4, 0.7]];
        let s_a = array![[-1.0, 0.2, 0.5], [0.2, 0.9, 0.3], [0.5, 0.3, -0.6]];
        let s_b = array![[0.4, -0.7, 0.2], [-0.7, 0.1, 0.8], [0.2, 0.8, 1.3]];
        let s_ab = array![[0.6, 0.1, -0.9], [0.1, -1.1, 0.2], [-0.9, 0.2, 0.5]];
        let jets = |scale: f64| {
            let [s, s_a, s_b, s_ab] = [&s, &s_a, &s_b, &s_ab].map(|m| m * scale);
            let (value, first, second, _) = normalize_penaltywith_psi_derivatives(&s, &s_a, &s_ab);
            let cross = normalize_penalty_cross_psi_derivative(&s, &s_a, &s_b, &s_ab);
            [value, first, second, cross]
        };
        let unit = jets(1.0);
        for scale in [1e-90, 1e-110, 1e-150, 1e-160, 1e-200, 1e150] {
            for (order, (scaled, unit)) in jets(scale).iter().zip(&unit).enumerate() {
                for (got, want) in scaled.iter().zip(unit) {
                    assert!(
                        (got - want).abs() <= 1e-12,
                        "scale {scale:e}, jet {order}: {got:e} against {want:e}"
                    );
                }
            }
        }
        let zero = Array2::<f64>::zeros((3, 3));
        let (_, first, second, scale) = normalize_penaltywith_psi_derivatives(&zero, &s_a, &s_ab);
        assert_eq!((first, second, scale), (zero.clone(), zero, 1.0));
    }
}

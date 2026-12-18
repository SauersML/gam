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

#[inline(always)]
pub(crate) fn eval_polywith_derivatives(coeffs: &[f64], a: f64) -> (f64, f64, f64) {
    let mut p = 0.0;
    let mut p1 = 0.0;
    let mut p2 = 0.0;
    for (i, &c) in coeffs.iter().enumerate() {
        p += c * a.powi(i as i32);
        if i >= 1 {
            p1 += (i as f64) * c * a.powi((i - 1) as i32);
        }
        if i >= 2 {
            p2 += (i as f64) * ((i - 1) as f64) * c * a.powi((i - 2) as i32);
        }
    }
    (p, p1, p2)
}

#[inline(always)]
pub(crate) fn maternvalue_psi_triplet(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
) -> Result<(f64, f64, f64), BasisError> {
    // `φ(r) = P(a)·e^{−a}` with `a = s·r` and `s = √(2ν)·κ`, differentiated in `ψ = ln κ`.
    validate_matern_inputs(r, length_scale)?;

    let kappa = 1.0 / length_scale;
    let (s, p): (f64, &[f64]) = match nu {
        MaternNu::Half => (kappa, &[1.0]),
        MaternNu::ThreeHalves => (3.0_f64.sqrt() * kappa, &[1.0, 1.0]),
        MaternNu::FiveHalves => (5.0_f64.sqrt() * kappa, &[1.0, 1.0, 1.0 / 3.0]),
        MaternNu::SevenHalves => (7.0_f64.sqrt() * kappa, &[1.0, 1.0, 2.0 / 5.0, 1.0 / 15.0]),
        MaternNu::NineHalves => (
            9.0_f64.sqrt() * kappa,
            &[1.0, 1.0, 3.0 / 7.0, 2.0 / 21.0, 1.0 / 105.0],
        ),
    };
    let a = s * r;
    Ok(exp_poly_scaled_power_psi_triplet(s, a, p, 1.0, 0, 0.0))
}

/// `y(ψ) = scalar·s(ψ)^m·e^{−a}·P(a)` with its first two derivatives in `ψ = ln κ`. Here
/// `a = s·r`, so `ds/dψ = s` and `da/dψ = a`:
///   y'   = scalar·s^m e^{−a}[mP + a(P' − P)],
///   y''  = scalar·s^m e^{−a}[m²P + (2m+1)a(P' − P) + a²(P'' − 2P' + P)].
///
/// Half of the exponential is multiplied before the polynomial and half behind it, so a result
/// is zero only when it is too small for `f64` itself. A cutoff on `a` would take away the
/// derivatives of a kernel value that is still there. All three are multiplied by `exp(decay)`,
/// a constant here ([`nearest_decay`]).
#[inline(always)]
pub(crate) fn exp_poly_scaled_power_psi_triplet(
    s: f64,
    a: f64,
    coeffs: &[f64],
    scalar: f64,
    power: i32,
    decay: f64,
) -> (f64, f64, f64) {
    let half = (0.5 * (decay - a)).exp();
    if half == 0.0 {
        // The polynomial can be infinite here.
        return (0.0, 0.0, 0.0);
    }
    let (p0, p1, p2) = eval_polywith_derivatives(coeffs, a);
    let d = p1 - p0;
    let m = f64::from(power);
    let scale = scalar * s.powi(power) * half;
    (
        scale * p0 * half,
        scale * (m * p0 + a * d) * half,
        scale * (m * m * p0 + (2.0 * m + 1.0) * a * d + a * a * (p2 - 2.0 * p1 + p0)) * half,
    )
}

/// Third-order radial scalars of a Matérn kernel that admits the third-order
/// operator, with their ψ-derivatives at fixed `r` (ψ = log κ):
///   t(r)  = (φ''(r) − φ'(r)/r)/r² = s⁴e^{−a}T(a),
///   t'(r) = s⁵e^{−a}(T' − T)(a),
/// returned as `((t, t_ψ, t_ψψ), (t', t'_ψ, t'_ψψ))`, each times `exp(decay)`, or `None` for a
/// kernel without the operator.
pub(crate) fn matern_third_order_psi_scalars(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
    decay: f64,
) -> Option<((f64, f64, f64), (f64, f64, f64))> {
    let kappa = 1.0 / length_scale;
    let (s, t_poly, t_r_poly): (f64, &[f64], &[f64]) = match nu {
        MaternNu::Half | MaternNu::ThreeHalves => return None,
        MaternNu::FiveHalves => (5.0_f64.sqrt() * kappa, &[1.0 / 3.0], &[-1.0 / 3.0]),
        MaternNu::SevenHalves => (
            7.0_f64.sqrt() * kappa,
            &[1.0 / 15.0, 1.0 / 15.0],
            &[0.0, -1.0 / 15.0],
        ),
        MaternNu::NineHalves => (
            3.0 * kappa,
            &[1.0 / 35.0, 1.0 / 35.0, 1.0 / 105.0],
            &[0.0, -1.0 / 105.0, -1.0 / 105.0],
        ),
    };
    let a = s * r;
    Some((
        exp_poly_scaled_power_psi_triplet(s, a, t_poly, 1.0, 4, decay),
        exp_poly_scaled_power_psi_triplet(s, a, t_r_poly, 1.0, 5, decay),
    ))
}

/// `s = √(2ν)/ℓ` and the coefficients of `Q` in `φ'(r)/r = −s²·e^{−a}·Q(a)`, `a = s·r`. For
/// ν = 1/2 it is `φ'(r)/r = −(s/r)·e^{−a}`.
fn matern_ratio_polynomial(length_scale: f64, nu: MaternNu) -> (f64, &'static [f64]) {
    let kappa = 1.0 / length_scale;
    match nu {
        MaternNu::Half => (kappa, &[1.0]),
        MaternNu::ThreeHalves => (3.0_f64.sqrt() * kappa, &[1.0]),
        MaternNu::FiveHalves => (5.0_f64.sqrt() * kappa, &[1.0 / 3.0, 1.0 / 3.0]),
        MaternNu::SevenHalves => (7.0_f64.sqrt() * kappa, &[1.0 / 5.0, 1.0 / 5.0, 1.0 / 15.0]),
        MaternNu::NineHalves => (
            9.0_f64.sqrt() * kappa,
            &[1.0 / 7.0, 1.0 / 7.0, 2.0 / 35.0, 1.0 / 105.0],
        ),
    }
}

/// `φ'(r)/r` and its first two derivatives in `ψ = ln κ` at a fixed `r`, each times `exp(decay)`.
/// For ν = 1/2 or a `decay` other than zero, `r` must be positive.
fn matern_ratio_psi_triplet(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
    decay: f64,
) -> (f64, f64, f64) {
    let (s, q) = matern_ratio_polynomial(length_scale, nu);
    let (scalar, power) = if matches!(nu, MaternNu::Half) { (-1.0 / r, 1) } else { (-1.0, 2) };
    exp_poly_scaled_power_psi_triplet(s, s * r, q, scalar, power, decay)
}

#[inline(always)]
pub(crate) fn matern_operator_psi_triplet(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
    dimension: usize,
) -> Result<
    (
        f64, // phi
        f64, // phi_psi
        f64, // phi_psi_psi
        f64, // phi_r_over_r
        f64, // derivative of phi_r_over_r with respect to psi
        f64, // second derivative of phi_r_over_r with respect to psi
        f64, // lap
        f64, // lap_psi
        f64, // lap_psi_psi
    ),
    BasisError,
> {
    // Operator-level analytic identities used by Thread-1 penalties:
    //   D0 uses phi,
    //   D1 uses phi'(r)/r,
    //   D2 uses full Hessian rows:
    //       ∂²φ/∂x_b∂x_c = δ_bc w_b q + (w_b h_b)(w_c h_c)t.
    //
    // For each half-integer nu, we use closed forms:
    //   phi''(r)      = s^2 * e^{-a} * R_nu(a),
    //   phi'(r)/r     = -s^2 * e^{-a} * Q_nu(a),  (nu>=3/2),
    // where Q_nu, R_nu are low-degree polynomials.
    // `matern_ratio_polynomial` and the `rr` arrays below are the literal
    // coefficients of Q_nu(a) and R_nu(a), including the normalization factors
    // such as 1/3, 1/15, and 1/105.
    //
    // Then psi-derivatives are obtained exactly through
    // exp_poly_scaled_power_psi_triplet.
    let (phi, phi_psi, phi_psi_psi) = maternvalue_psi_triplet(r, length_scale, nu)?;
    let d = dimension as f64;
    let (s, _) = matern_ratio_polynomial(length_scale, nu);
    let rr: &[f64] = match nu {
        MaternNu::Half => &[1.0],
        MaternNu::ThreeHalves => &[-1.0, 1.0],
        MaternNu::FiveHalves => &[-1.0 / 3.0, -1.0 / 3.0, 1.0 / 3.0],
        MaternNu::SevenHalves => &[-1.0 / 5.0, -1.0 / 5.0, 0.0, 1.0 / 15.0],
        MaternNu::NineHalves => &[
            -1.0 / 7.0,
            -1.0 / 7.0,
            -1.0 / 35.0,
            2.0 / 105.0,
            1.0 / 105.0,
        ],
    };
    let a = s * r;
    let (phi_rr, phi_rr_psi, phi_rr_psi_psi) =
        exp_poly_scaled_power_psi_triplet(s, a, rr, 1.0, 2, 0.0);

    // nu=1/2: phi'(r)/r = -(s/r)·e^{-a} diverges at a center collision. The
    // value path (`build_matern_collocation_operator_matrices`) defines it
    // there by the exact 1-D convention phi'/r = 0 (the 1-D Laplacian is
    // phi'' alone) and refuses d > 1, so the ψ-derivatives follow that same
    // convention instead of evaluating the divergent ratio at a floored r.
    let (ratio, ratio_psi, ratio_psi_psi) = if matches!(nu, MaternNu::Half) && r == 0.0 {
        if dimension > 1 {
            crate::bail_invalid_basis!(
                "Matérn nu=1/2 has singular Laplacian at center collisions for d>1; choose nu>=3/2 or avoid collocation at centers"
            );
        }
        (0.0, 0.0, 0.0)
    } else {
        matern_ratio_psi_triplet(r, length_scale, nu, 0.0)
    };

    let lap = phi_rr + (d - 1.0) * ratio;
    let lap_psi = phi_rr_psi + (d - 1.0) * ratio_psi;
    let lap_psi_psi = phi_rr_psi_psi + (d - 1.0) * ratio_psi_psi;

    if !phi.is_finite()
        || !phi_psi.is_finite()
        || !phi_psi_psi.is_finite()
        || !ratio.is_finite()
        || !ratio_psi.is_finite()
        || !ratio_psi_psi.is_finite()
        || !lap.is_finite()
        || !lap_psi.is_finite()
        || !lap_psi_psi.is_finite()
    {
        crate::bail_invalid_basis!(
            "non-finite Matérn psi-derivative operator values at r={r}, length_scale={length_scale}, nu={nu:?}"
        );
    }
    Ok((
        phi,
        phi_psi,
        phi_psi_psi,
        ratio,
        ratio_psi,
        ratio_psi_psi,
        lap,
        lap_psi,
        lap_psi_psi,
    ))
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

pub fn build_matern_operator_penalty_psi_derivatives(
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    z_opt: Option<&Array2<f64>>,
    aniso_log_scales: Option<&[f64]>,
) -> Result<(Vec<PenaltyPsiDerivative>, Vec<PenaltyPsiDerivative>), BasisError> {
    let (p, d) = centers.dim();
    if d == 0 {
        crate::bail_invalid_basis!("a Matérn smooth needs at least one covariate");
    }
    let metric_weights = aniso_log_scales
        .map(centered_aniso_metric_weights)
        .unwrap_or_else(|| vec![1.0; d]);
    let decay = nearest_decay(centers, aniso_log_scales, length_scale, nu);

    // The operators of order 0, 1 and 2 have 1, `d` and `d²` rows a center. Each row holds the
    // operator and its first and second ψ-derivative side by side.
    let [mut mass, mut tension, mut stiffness] =
        [1, d, d * d].map(|rows| Array2::<f64>::zeros((p * rows, 3 * p)));
    mass.axis_chunks_iter_mut(Axis(0), 1)
        .into_par_iter()
        .zip(tension.axis_chunks_iter_mut(Axis(0), d))
        .zip(stiffness.axis_chunks_iter_mut(Axis(0), d * d))
        .enumerate()
        .try_for_each(|(k, ((mut mass, mut tension), mut stiffness))| -> Result<(), BasisError> {
            for j in 0..p {
                let r = center_distance(centers, k, j, aniso_log_scales);
                let (phi, phi_psi, phi_psi_psi, q, q_psi, q_psi_psi, _, lap_psi, lap_psi_psi) =
                    matern_operator_psi_triplet(r, length_scale, nu, d)?;
                let (_, _, t, _, _) =
                    matern_aniso_extended_radial_scalars(r, length_scale, nu, 0.0)?;
                // `t = (Δφ − d·q)/r²`, and `r` stays where it is as ψ moves. At a coincidence the
                // displacements that `t` is multiplied with are zero.
                let mixed = |lap: f64, q: f64| if r == 0.0 { 0.0 } else { (lap - d as f64 * q) / (r * r) };
                // Zero at a coincidence, and without the decay that all other entries share.
                let slope = if r > 0.0 {
                    matern_ratio_psi_triplet(r, length_scale, nu, decay)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let sides = [
                    (phi, slope.0, q, t),
                    (phi_psi, slope.1, q_psi, mixed(lap_psi, q_psi)),
                    (phi_psi_psi, slope.2, q_psi_psi, mixed(lap_psi_psi, q_psi_psi)),
                ];
                for (side, (value, slope, q, t)) in sides.into_iter().enumerate() {
                    let column = side * p + j;
                    mass[[0, column]] = value;
                    for b in 0..d {
                        let h_b = centers[[k, b]] - centers[[j, b]];
                        let w_b = metric_weights[b];
                        tension[[b, column]] = slope * w_b * h_b;
                        for c in 0..d {
                            let h_c = centers[[k, c]] - centers[[j, c]];
                            let w_c = metric_weights[c];
                            stiffness[[b * d + c, column]] =
                                hessian_operator_entry(q, t, h_b, h_c, w_b, w_c, b, c);
                        }
                    }
                }
            }
            Ok(())
        })?;

    // `Zᵀ(DᵀD)Z = (DZ)ᵀ(DZ)`, and `Z` does not move with ψ.
    let coefficient_gauge = z_opt.map(|z| gam_problem::Gauge::from_block_transforms(&[z.clone()]));
    let kernel_cols = z_opt.map_or(p, |z| z.ncols());
    let in_chart = |rows: &Array2<f64>, side: usize, intercept: f64| -> Array2<f64> {
        let raw = rows.slice(s![.., side * p..(side + 1) * p]);
        let kernel = match &coefficient_gauge {
            Some(gauge) => gauge.restrict_design(&raw),
            None => raw.to_owned(),
        };
        if !include_intercept {
            return kernel;
        }
        let mut padded = Array2::<f64>::from_elem((kernel.nrows(), kernel_cols + 1), intercept);
        padded.slice_mut(s![.., ..kernel_cols]).assign(&kernel);
        padded
    };

    // The operators of the forward builder, in its order (`build_matern_operator_penalty_candidates`).
    let gate = DuchonOperatorPenaltySpec::matern_for_smoothness(nu, d);
    let mut operators = Vec::with_capacity(4);
    for (dial, rows, intercept) in
        [(gate.mass, mass, 1.0), (gate.tension, tension, 0.0), (gate.stiffness, stiffness, 0.0)]
    {
        if matches!(dial, OperatorPenaltySpec::Active { .. }) {
            operators.push([(0, intercept), (1, 0.0), (2, 0.0)].map(|(side, end)| in_chart(&rows, side, end)));
        }
    }
    if nu.admits_third_order_operator() {
        let radial = |_: usize, r: f64| -> Result<[(f64, f64); 3], BasisError> {
            let ((t, t_psi, t_psi_psi), (t_r, t_r_psi, t_r_psi_psi)) =
                matern_third_order_psi_scalars(r, length_scale, nu, decay).ok_or_else(|| {
                    BasisError::InvalidInput(format!(
                        "Matérn nu={nu:?} admits no third-order operator"
                    ))
                })?;
            Ok([(t, t_r), (t_psi, t_r_psi), (t_psi_psi, t_r_psi_psi)])
        };
        let columns = kernel_cols + usize::from(include_intercept);
        let mut rows = Array2::<f64>::zeros((0, 3 * columns));
        third_order_operator_blocks(centers, aniso_log_scales, radial, |block| {
            let kept = rows.nrows();
            let mut stacked = Array2::<f64>::zeros((kept + block.nrows(), 3 * columns));
            stacked.slice_mut(s![..kept, ..]).assign(&rows);
            for side in 0..3 {
                stacked
                    .slice_mut(s![kept.., side * columns..(side + 1) * columns])
                    .assign(&in_chart(&block, side, 0.0));
            }
            // The operator has `C(d+2, 3)` rows a center. The triangle of its QR factorization
            // stands for all rows it has had so far: every product of two sides is the same.
            rows = if stacked.nrows() > 12 * columns { householder_r(stacked) } else { stacked };
        })?;
        operators.push([0, 1, 2].map(|side| {
            rows.slice(s![.., side * columns..(side + 1) * columns]).to_owned()
        }));
    }

    let mut first = Vec::with_capacity(operators.len());
    let mut second = Vec::with_capacity(operators.len());
    for [operator, slope, bend] in operators {
        // An operator that is zero throughout makes no penalty (`filter_penalty_candidates`).
        let Some(operator) = NormalizedOperator::new(&operator) else { continue };
        let slope = operator.slope(slope);
        second.push(operator.second(&slope, &slope, bend));
        first.push(operator.derivative(&slope));
    }
    Ok((first, second))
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
        build_matern_operator_penalty_psi_derivatives(
            centers.view(),
            length_scale,
            spec.nu,
            spec.include_intercept,
            z_opt.as_ref(),
            aniso,
        )?;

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

    let (per_axis, cross_pairs, cross_provider) = build_matern_operator_penalty_aniso_derivatives(
        centers.view(),
        length_scale,
        spec.nu,
        spec.include_intercept,
        z_opt.as_ref(),
        eta,
    )?;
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

    /// At a center collision the ν = 1/2 ratio φ'/r takes the value path's exact
    /// 1-D convention (0, constant in ψ), and d > 1 is refused as the forward
    /// collocation builder refuses it — no finite r-floor stands in for either.
    #[test]
    fn rough_matern_collision_ratio_follows_the_value_path_convention() {
        let (_, _, _, ratio, ratio_psi, ratio_psi_psi, _, _, _) =
            matern_operator_psi_triplet(0.0, 0.7, MaternNu::Half, 1)
                .expect("1-D ν = 1/2 collision is defined");
        assert_eq!((ratio, ratio_psi, ratio_psi_psi), (0.0, 0.0, 0.0));
        assert!(matern_operator_psi_triplet(0.0, 0.7, MaternNu::Half, 2).is_err());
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

    /// At a kernel range far below the centre spacing the tension Gram is tiny, and its
    /// normalized form still moves with the range.
    #[test]
    fn short_range_matern_penalty_derivatives_match_central_differences() {
        let centers = array![[0.0], [0.15], [0.4], [0.5505], [0.8], [1.0]];
        let blocks = |psi: f64| {
            build_matern_operator_penalty_psi_derivatives(
                centers.view(),
                (-psi).exp(),
                MaternNu::FiveHalves,
                false,
                None,
                None,
            )
            .expect("Matérn operator penalty derivatives")
        };
        let h = 1e-5;
        for scaled_spacing in [20.0, 120.0, 180.0, 300.0, 730.0] {
            let psi = (scaled_spacing / (5.0_f64.sqrt() * 0.15)).ln();
            let (_, second) = blocks(psi);
            let (plus, _) = blocks(psi + h);
            let (minus, _) = blocks(psi - h);
            assert_eq!(second.len(), 4, "all four penalties are active");
            for (block, second) in second.iter().enumerate() {
                let difference = (&plus[block].matrix - &minus[block].matrix) / (2.0 * h);
                // The difference itself is good to about 1e-8 here.
                let scale = difference.iter().fold(1e-3_f64, |m, v| m.max(v.abs()));
                for (got, want) in second.matrix.iter().zip(&difference) {
                    assert!(
                        (got - want).abs() <= 1e-4 * scale,
                        "κr = {scaled_spacing}, block {block}: {got:e} against {want:e}"
                    );
                }
            }
        }
    }
}

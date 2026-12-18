//! Matérn smooths: the design, its penalties' derivatives and the derivatives in the length scales.

use super::*;

pub fn build_matern_basis(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
) -> Result<BasisBuildResult<MaternBasisSpec>, BasisError> {
    build_matern_basis_seeded(data, spec, AnisoSeedMode::AutoSeedFromGeometry, true)
}

/// `value` at `|A(x − c)|` for one data row and one center, `A = diag(e^{η_a})` when contrasts `η`
/// are given.
fn matern_row_kernel(
    value: MaternValue,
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
        value(r, length_scale, nu).expect("validated Matérn inputs should not fail")
    }
}

/// What a Matérn build settles before it evaluates a row: the centers after the rank reduction
/// (#755), the periodic copies, the transform and the anisotropy. The values and both kinds of
/// ψ-derivatives take it from here, so their columns agree.
struct MaternGeometry {
    length_scale: f64,
    /// The surviving centers without their periodic copies, as the built spec keeps them.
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

/// The penalties cost O(d²k³) and never touch the design or the spec: a caller that reads only
/// those passes `realize_penalties = false` and gets empty penalty lists.
pub(crate) fn build_matern_basis_seeded(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
    aniso_seed_mode: AnisoSeedMode,
    realize_penalties: bool,
) -> Result<BasisBuildResult<MaternBasisSpec>, BasisError> {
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
    let (value, _) = matern_value(z_opt.as_ref().map(|z| z.view()));
    let kernel = matern_row_kernel(value, length_scale, spec.nu, aniso.as_deref());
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
    Ok(BasisBuildResult {
        design,
        affine_offset: None,
        active_penalties: penalties.active,
        dropped_penalties: penalties.dropped,
        spec: MaternBasisSpec {
            center_strategy: CenterStrategy::UserProvided(base_centers),
            identifiability: identifiability_transform.into(),
            aniso_log_scales: aniso,
            ..spec.clone()
        },
    })
}

/// The derivatives of a Matérn smooth in the logarithm of its inverse length scale, or `per_axis` in
/// the `ψ_a` of each axis.
///
/// The `ψ_a` are not centered over the axes (gam#1376).
/// `spatial_term_psi_to_length_scale_and_aniso` makes both the length scale `ℓ = exp(−mean(ψ))` and
/// the contrasts `η_a = ψ_a − mean(ψ)` from the raw `ψ`. In the argument of the kernel the mean
/// cancels:
///
/// x² = r²/ℓ² = Σ_a exp(2·(ψ_a − mean(ψ)))·exp(2·mean(ψ))·h_a² = Σ_a exp(2·ψ_a)·h_a².
///
/// So the derivative is `∂φ/∂ψ_a = q·s_a`. Moving all `ψ` together changes `ℓ`. The projection
/// `I − 11ᵀ/d` would take that direction out of the gradient, and it would no longer be the slope of
/// the criterion.
pub fn build_matern_basis_log_kappa_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
    per_axis: bool,
) -> Result<BasisPsiDerivatives, BasisError> {
    let seed = if per_axis { AnisoSeedMode::Literal } else { AnisoSeedMode::AutoSeedFromGeometry };
    let MaternGeometry { length_scale, centers, aniso, transform, .. } =
        matern_geometry(data, spec, seed)?;
    let aniso = aniso.as_deref();
    if per_axis && aniso.map(<[f64]>::len) != Some(data.ncols()) {
        crate::bail_dim_basis!(
            "derivatives in the scale of each axis need one for each of the {} axes, not {aniso:?}",
            data.ncols()
        );
    }
    let design = build_design_psi_derivatives(
        data,
        centers.view(),
        aniso,
        per_axis,
        transform.clone(),
        None,
        usize::from(spec.include_intercept),
        &RadialScalarKind::Matern { length_scale, nu: spec.nu },
        DesignKernelChart::IDENTITY,
    )?;
    let operators = MaternOperators::new(
        centers.view(),
        length_scale,
        spec.nu,
        spec.include_intercept,
        transform.as_ref(),
        aniso,
    )?;
    let (penalties, mixed_penalties) = if per_axis {
        let (penalties, mixed) = operators.axis_derivatives()?;
        (penalties, Some(mixed))
    } else {
        (vec![operators.scale_derivatives()?], None)
    };
    Ok(BasisPsiDerivatives {
        design: DesignPsiDerivatives::Scales(design),
        penalties,
        mixed_penalties,
    })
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

    /// ν = 1/2 keeps the mass operator alone (#707), so there is one derivative and it is that of
    /// the one penalty. With derivatives of tension and stiffness as well, a caller would give them
    /// to other penalties.
    #[test]
    fn rough_matern_log_kappa_derivatives_align_with_forward_penalties() {
        let centers = centers_1d();
        let log_kappa: f64 = 0.4;
        let spec = rough_spec(&centers, log_kappa);
        let mut moved = build_matern_basis_log_kappa_derivatives(centers.view(), &spec, false)
            .expect("ν = 1/2 κ-derivatives");
        let [first, second] = moved.penalties.remove(0);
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
        let DesignPsiDerivatives::Scales(operator) =
            build_matern_basis_log_kappa_derivatives(data.view(), &spec, false)
                .expect("Matérn κ-derivatives")
                .design
        else {
            panic!("a radial kernel has its derivatives as an operator");
        };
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
            let operator = build_design_psi_derivatives(
                data.view(),
                centers.view(),
                Some(&eta),
                true,
                None,
                None,
                0,
                &RadialScalarKind::Matern { length_scale: 1.0, nu: MaternNu::ThreeHalves },
                DesignKernelChart::IDENTITY,
            )
            .expect("Matérn axis derivatives");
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
    use gam_math::probability::standard_normal_quantile;

    /// More centers give more functions, because the length scale that the search starts from
    /// follows their spacing. At one that is several times as long as the data, the kernel makes
    /// neighbours equal, and most of 150 centers are dropped (#1731).
    #[test]
    fn more_centers_give_more_matern_functions_1731() {
        // Two normal covariates, from a sequence that fills the unit square evenly.
        let data = Array2::from_shape_fn((500, 2), |(row, axis)| {
            let step = [0.754_877_666_246_692_8, 0.569_840_290_998_021_2][axis];
            let even = ((row + 1) as f64 * step).fract().clamp(1e-6, 1.0 - 1e-6);
            standard_normal_quantile(even).expect("a probability")
        });
        let kept = |count: usize, length_scale: Option<f64>| {
            let side = (count as f64).sqrt().ceil() as usize;
            let centers = Array2::from_shape_fn((count, 2), |(center, axis)| {
                let place = [center / side, center % side][axis];
                -2.5 + 5.0 * place as f64 / (side - 1) as f64
            });
            let length_scale = length_scale.unwrap_or_else(|| {
                crate::smooth::auto_initial_length_scale_for_centers(centers.view(), &[0, 1], count)
            });
            matern_rank_reduce_centers(data.view(), &centers, length_scale, MaternNu::FiveHalves, None)
                .expect("the centers that are left")
                .nrows()
        };
        let counts = [20, 40, 60, 100, 150];
        let own = counts.map(|count| kept(count, None));
        assert!(own.windows(2).all(|pair| pair[0] <= pair[1]), "{own:?} of {counts:?}");
        for (left, count) in own.into_iter().zip(counts) {
            assert!(10 * left >= 9 * count, "{left} of {count} centers are left");
        }
        let long = kept(150, Some(40.0));
        assert!(long < own[4], "{long} are left at a long scale, {} at their own", own[4]);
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

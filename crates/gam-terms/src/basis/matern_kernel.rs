use super::*;

/// Refuse a cold thin-plate basis that cannot bend across the bulk of its data.
///
/// The polyharmonic kernel is global: its realized columns carry
/// the whole covariate span `D`, while structure inside the bulk of the rows
/// varies at the bulk's own width `w`. The reparameterization keeps a bending
/// direction only above the numerical-rank floor `K·ε` of the metric it
/// diagonalizes, so a direction varying at scale `h` survives only when
/// `(h/D)^p > K·ε`, with `p` the kernel's exponent for the knot-Gram metric and twice it
/// for the realized data metric `(KZ)ᵀ(KZ)`, which squares it. Losing the finest
/// directions of a dense basis is ordinary; losing directions while an axis's
/// interquartile width is itself at or below that resolvable scale means no
/// retained direction can bend inside the middle half of the rows, and the
/// "fit" is a straight line across the bulk set by a few outlying rows. That is
/// refused, not fit. An axis whose middle half has no width has nothing there
/// to resolve and is not a failure.
fn ensure_thin_plate_bulk_resolvable(
    data: ArrayView2<'_, f64>,
    available: usize,
    retained: usize,
    metric_power: f64,
) -> Result<(), BasisError> {
    if retained >= available || data.nrows() < 2 {
        return Ok(());
    }
    let diameter = data
        .axis_iter(Axis(1))
        .map(|column| {
            let (lo, hi) = column
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                });
            (hi - lo) * (hi - lo)
        })
        .sum::<f64>()
        .sqrt();
    let resolvable = diameter * ((available as f64) * f64::EPSILON).powf(1.0 / metric_power);
    for (axis, column) in data.axis_iter(Axis(1)).enumerate() {
        let mut values = column.to_vec();
        values.sort_by(f64::total_cmp);
        let quantile = |p: f64| {
            let pos = p * (values.len() - 1) as f64;
            let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
            values[lo] + (pos - lo as f64) * (values[hi] - values[lo])
        };
        let bulk_width = quantile(0.75) - quantile(0.25);
        if bulk_width > 0.0 && bulk_width <= resolvable {
            return Err(BasisError::ThinPlateBulkUnresolvable {
                term: None,
                axis,
                bulk_fraction: bulk_width / diameter,
                resolvable_fraction: resolvable / diameter,
                retained,
                available,
                spans: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Generic thin-plate builder returning design + penalty list.
pub fn build_thin_plate_basis(
    data: ArrayView2<'_, f64>,
    spec: &ThinPlateBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    let mut workspace = BasisWorkspace::default();
    build_thin_plate_basiswithworkspace(data, spec, &mut workspace)
}

pub(crate) fn build_thin_plate_basiswithworkspace(
    data: ArrayView2<'_, f64>,
    spec: &ThinPlateBasisSpec,
    workspace: &mut BasisWorkspace,
) -> Result<BasisBuildResult, BasisError> {
    let original_centers = select_centers_by_strategy(data, &spec.center_strategy)?;
    let centers = expand_periodic_centers(&original_centers, spec.periodic.as_deref())?;
    let (order, internal_kernel_transform) =
        thin_plate_side_conditions(centers.view(), &mut workspace.cache)?;
    let kernel = order.kernel();
    let poly_cols = order.polynomials();
    let radial_reparam = if let Some(v) = spec.radial_reparam.as_ref() {
        if v.nrows() != internal_kernel_transform.ncols() {
            crate::bail_dim_basis!(
                "thin-plate radial reparam shape {:?} does not match constrained radial dimension {}",
                v.dim(),
                internal_kernel_transform.ncols()
            );
        }
        v.clone()
    } else {
        thin_plate_radial_reparam_from_centers(
            centers.view(),
            spec.length_scale,
            kernel,
            &internal_kernel_transform,
        )?
        .0
    };
    let reduced_kernel_transform = fast_ab(&internal_kernel_transform, &radial_reparam);
    let base_cols = reduced_kernel_transform.ncols() + poly_cols;
    let dense_bytes = dense_design_bytes(data.nrows(), base_cols);
    let use_lazy = should_use_lazy_spatial_design(data.nrows(), base_cols, workspace.policy());
    if use_lazy {
        // log::debug! — deliberate memory-saving choice, not an anomaly.
        log::debug!(
            "thin-plate basis switching to lazy chunked design: n={} p={} ({:.1} MiB dense)",
            data.nrows(),
            base_cols,
            dense_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    let bending_order = kernel.exponent_and_log().0;
    let (design, identifiability_transform, mut candidates, radial_reparam_meta) = if use_lazy {
        if spec.radial_reparam.is_none() {
            // Knot-Gram metric `Zᵀ K_CC Z`.
            ensure_thin_plate_bulk_resolvable(
                data,
                internal_kernel_transform.ncols(),
                radial_reparam.ncols(),
                bending_order,
            )?;
        }
        // Same knot-mean-centered polynomial chart `{1, x − x̄_C, …}` the dense
        // builder emits (#1269), so a fit and its replay agree column for
        // column whichever side of the materialization cap each lands on. The
        // kernel block reads only `data − centers` and needs no shift.
        let poly_block = {
            let k_centers = centers.nrows().max(1) as f64;
            let mut data_centered = data.to_owned();
            for axis in 0..data.ncols() {
                let mu = centers.column(axis).sum() / k_centers;
                data_centered.column_mut(axis).mapv_inplace(|v| v - mu);
            }
            order.polynomial_block(data_centered.view())
        };
        let d = data.ncols();
        let length_scale_sq = spec.length_scale * spec.length_scale;
        let shared_data = shared_owned_data_matrix(data, &workspace.cache);
        let kernel_fn = move |data_row: &[f64], center_row: &[f64]| -> f64 {
            let mut dist2 = 0.0;
            for axis in 0..d {
                let delta = data_row[axis] - center_row[axis];
                dist2 += delta * delta;
            }
            kernel
                .eval(dist2 / length_scale_sq)
                .expect("validated thin-plate inputs should not fail")
        };
        let base_op = ChunkedKernelDesignOperator::new(
            shared_data,
            Arc::new(centers.clone()),
            kernel_fn,
            Some(Arc::new(gam_problem::Gauge::from_block_transforms(&[
                reduced_kernel_transform.clone(),
            ]))),
            Some(Arc::new(poly_block)),
            workspace.policy().material_policy(),
        )
        .map_err(BasisError::InvalidInput)?;
        let base_design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Arc::new(base_op),
        ));
        let identifiability_transform = thin_plate_identifiability_transform_from_design_matrix(
            &base_design,
            reduced_kernel_transform.ncols(),
            poly_cols,
            &spec.identifiability,
        )?;
        let design = if let Some(transform) = identifiability_transform.as_ref() {
            wrap_dense_design_with_transform(base_design, transform, "ThinPlate")?
        } else {
            base_design
        };
        let (penalty_bending, penalty_ridge) = build_thin_plate_penalty_matrices(
            centers.view(),
            spec.length_scale,
            order,
            &reduced_kernel_transform,
            spec.double_penalty,
        )?;
        let (penalty_bending_norm, c_bending) = normalize_penalty(&penalty_bending);
        let mut candidates = vec![PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                penalty_bending_norm,
                "thin-plate bending penalty",
            )?,
            source: PenaltySource::Primary,
            normalization_scale: c_bending,
        }];
        if let Some(penalty_ridge) = penalty_ridge {
            let (penalty_ridge_norm, c_ridge) = normalize_penalty(&penalty_ridge);
            candidates.push(PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    penalty_ridge_norm,
                    "thin-plate null-function ridge",
                )?,
                source: PenaltySource::DoublePenaltyNullspace,
                normalization_scale: c_ridge,
            });
        }
        (
            design,
            identifiability_transform,
            candidates,
            Some(radial_reparam.clone()),
        )
    } else {
        let tps = create_thin_plate_spline_basis_scaledwithworkspace(
            data,
            centers.view(),
            spec.length_scale,
            spec.radial_reparam.as_ref(),
            workspace,
        )?;
        if spec.radial_reparam.is_none() {
            // Realized data metric `(KZ)ᵀ(KZ)`, which squares the kernel's range.
            ensure_thin_plate_bulk_resolvable(
                data,
                internal_kernel_transform.ncols(),
                tps.num_kernel_basis,
                2.0 * bending_order,
            )?;
        }
        let identifiability_transform = thin_plate_identifiability_transform_from_design(
            tps.basis.view(),
            tps.num_kernel_basis,
            tps.num_polynomial_basis,
            &spec.identifiability,
        )?;
        let design = if let Some(z) = identifiability_transform.as_ref() {
            transform_leading_columns(tps.basis, z)?
        } else {
            tps.basis
        };
        let design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design));
        let (penalty_bending_norm, c_bending) = normalize_penalty(&tps.penalty_bending);
        let mut candidates = vec![PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                penalty_bending_norm,
                "thin-plate bending penalty",
            )?,
            source: PenaltySource::Primary,
            normalization_scale: c_bending,
        }];
        if spec.double_penalty {
            let (penalty_ridge_norm, c_ridge) = normalize_penalty(&tps.penalty_ridge);
            candidates.push(PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    penalty_ridge_norm,
                    "thin-plate null-function ridge",
                )?,
                source: PenaltySource::DoublePenaltyNullspace,
                normalization_scale: c_ridge,
            });
        }
        let radial_reparam_meta = Some(tps.radial_reparam.clone());
        (
            design,
            identifiability_transform,
            candidates,
            radial_reparam_meta,
        )
    };
    if let Some(gauge) = identifiability_transform
        .as_ref()
        .map(|z| gam_problem::Gauge::from_block_transforms(&[z.clone()]))
    {
        candidates = candidates
            .into_iter()
            .map(|candidate| -> Result<PenaltyCandidate, BasisError> {
                let matrix = candidate
                    .matrix
                    .restricted(&gauge, "thin-plate identifiability restriction")?;
                Ok(PenaltyCandidate {
                    matrix,
                    source: candidate.source,
                    normalization_scale: candidate.normalization_scale,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        rebuild_null_ridges(&mut candidates)?;
    }
    let filtered = filter_penalty_candidates(candidates)?;
    Ok(BasisBuildResult {
        design,
        affine_offset: None,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        metadata: BasisMetadata::ThinPlate {
            centers: original_centers,
            // `input_scale: ONE` below: the builder standardizes nothing, so
            // the range it was handed is this metadata's original-units
            // range.  See the Duchon builder for the full contract.
            length_scale: crate::OriginalUnits::new(spec.length_scale),
            periodic: spec.periodic.clone(),
            identifiability_transform,
            input_scale: crate::IsotropicScale::ONE,
            radial_reparam: radial_reparam_meta,
        },
    })
}

/// Canonical domain guard for Matérn kernel evaluations: distance `r` must be
/// finite and non-negative, length scale must be finite and positive. Single
/// source of truth for the `(r, length_scale)` validity check shared by every
/// Matérn kernel/derivative function below.
#[inline(always)]
pub(crate) fn validate_matern_inputs(r: f64, length_scale: f64) -> Result<(), BasisError> {
    if !r.is_finite() || r < 0.0 {
        crate::bail_invalid_basis!("Matérn kernel distance must be finite and non-negative");
    }
    validate_matern_length_scale(length_scale)
}

/// Canonical guard for the length-scale-only Matérn sites: length scale must be
/// finite and positive. Shared by `validate_matern_inputs` and by callers that
/// validate the distance separately (or have no distance argument).
#[inline(always)]
pub(crate) fn validate_matern_length_scale(length_scale: f64) -> Result<(), BasisError> {
    if !length_scale.is_finite() || length_scale <= 0.0 {
        crate::bail_invalid_basis!("Matérn length_scale must be finite and positive");
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn matern_kernel_from_distance(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
) -> Result<f64, BasisError> {
    validate_matern_inputs(r, length_scale)?;
    // `φ = P(a)·e^{−a}` with `a = √(2ν)·r/ℓ`.
    let (root, polynomial): (f64, &[f64]) = match nu {
        MaternNu::Half => (1.0, &[1.0]),
        MaternNu::ThreeHalves => (3.0_f64.sqrt(), &[1.0, 1.0]),
        MaternNu::FiveHalves => (5.0_f64.sqrt(), &[1.0, 1.0, 1.0 / 3.0]),
        MaternNu::SevenHalves => (7.0_f64.sqrt(), &[1.0, 1.0, 2.0 / 5.0, 1.0 / 15.0]),
        MaternNu::NineHalves => (3.0, &[1.0, 1.0, 3.0 / 7.0, 2.0 / 21.0, 1.0 / 105.0]),
    };
    let a = root * (r / length_scale);
    Ok(stable_nonnegative_poly_times_exp_neg(a, polynomial))
}

pub(crate) fn duchon_kernel_radial_triplet(
    r: f64,
    length_scale: Option<f64>,
    p_order: usize,
    s_order: f64,
    k_dim: usize,
    coeffs: Option<&DuchonPartialFractionCoeffs>,
) -> Result<(f64, f64, f64), BasisError> {
    // Public Duchon (φ, φ_r, φ_rr) triplet.
    //
    // The Duchon spectral kernel is F(ρ) = 1 / [ρ^(2p)·(κ²+ρ²)^s]. The pure
    // case (κ=0) is the κ→0 limit and collapses to a single polyharmonic of
    // order m = p+s — value and both radial derivatives all come from one
    // normalization in `PolyharmonicBlockCoeff`. The hybrid case (κ>0) is the
    // partial-fraction sum; we route it through `duchon_radial_jets` so the
    // public triplet shares the same Taylor / collision tiering used by the
    // operator scalars (q, lap, t) in the penalty code.
    let triplet = match length_scale {
        None => {
            // Keep the block order in `f64`: fractional `s_order` rides
            // through `pure_duchon_block_order` → `polyharmonic_kernel_triplet`
            // → `PolyharmonicBlockCoeff` end-to-end. Truncating to
            // `usize` here was the bug — for `s=1.5, p=2, d=4` it
            // collapsed `m=3.5` to `m=3` and tripped the integer-only
            // log-case branch at `m=d/2`, producing NaN at `r=0`.
            let m = pure_duchon_block_order(p_order, s_order);
            polyharmonic_kernel_triplet(r, m, k_dim)?
        }
        Some(length_scale) => {
            let kappa = duchon_inverse_length_scale(length_scale, "Duchon kernel radial triplet")?;
            let coeffs_local;
            let coeffs_ref = match coeffs {
                Some(c) => c,
                None => {
                    coeffs_local = duchon_partial_fraction_coeffs(p_order, s_order as usize, kappa);
                    &coeffs_local
                }
            };
            let jets = duchon_radial_jets(
                r,
                length_scale,
                p_order,
                s_order as usize,
                k_dim,
                coeffs_ref,
            )?;
            (jets.phi, jets.phi_r, jets.phi_rr)
        }
    };

    if !triplet.0.is_finite() || !triplet.1.is_finite() || !triplet.2.is_finite() {
        crate::bail_invalid_basis!(
            "non-finite Duchon radial triplet at r={r}, length_scale={length_scale:?}, p={p_order}, s={s_order}, dim={k_dim}"
        );
    }
    Ok(triplet)
}

pub(crate) fn symmetrize(matrix: &Array2<f64>) -> Array2<f64> {
    gam_linalg::matrix::symmetrize(matrix)
}

/// Centered design Gram: `(D − 1 μ')^T (D − 1 μ')` where `μ_j` is the
/// column mean of `D` across rows. The constant direction (intercept basis
/// = column of ones) sits in the exact null space because its centered
/// column is identically zero. Used as the spring-measure mass penalty on
/// the scale-free Duchon path so the magnitude term penalizes deviations
/// from the function's row-mean rather than absolute level — the intercept
/// is genuinely unpenalized regardless of what the row-mean is.
pub(crate) fn centered_design_gram(d: &Array2<f64>) -> Array2<f64> {
    let n_rows = d.nrows();
    let n_cols = d.ncols();
    if n_rows == 0 || n_cols == 0 {
        return Array2::<f64>::zeros((n_cols, n_cols));
    }
    // (D − 1μ')'(D − 1μ') = D'D − N μ μ' holds in exact arithmetic, and the
    // right-hand form used to be what this function computed. That form is the
    // textbook unstable one: its cancellation error is `ε·‖D'D‖`, set by the
    // UNcentered energy and independent of how small the centered energy is.
    // A design whose columns are nearly constant therefore loses
    // `log10(‖D'D‖ / ‖D_c'D_c‖)` significant digits, and what survives is no
    // longer PSD — which the `try_from_dense_psd` bridge downstream reports as
    // `IndefinitePenalty`, blaming the penalty for an arithmetic choice made
    // here. Read off the #2627 16-D order-0 power-9 24-center CTN bootstrap
    // design: the reported cutoff `4.819e-26 = n_cols·10⁻¹⁰·max|λ|` pins
    // `max|λ| ≈ 2.0e-17` against a minimum eigenvalue of `-2.99e-20`, i.e.
    // -1.5e-3 RELATIVE — twelve of sixteen digits gone, exactly the ratio
    // `‖D'D‖ / ‖D_c'D_c‖ ≈ 7e12` that this subtraction cancels away.
    //
    // Centering FIRST and forming `D_c' D_c` is PSD BY CONSTRUCTION: it is a
    // genuine Gram of the *computed* factor, so its spectrum is non-negative to
    // the rounding of that one product no matter how much accuracy the
    // subtraction `D − 1μ'` itself lost. The value is the same quantity; only
    // the arithmetic order changes. `centered_operator_gram_and_psi_derivatives`
    // directly below has always centered first — this site was the drifted copy.
    let inv_n = 1.0 / n_rows as f64;
    let means = d.sum_axis(Axis(0)).mapv(|v| v * inv_n);
    let mut centered = d.clone();
    for mut row in centered.rows_mut() {
        row -= &means;
    }
    fast_ata(&centered)
}

pub(crate) fn centered_operator_gram_and_psi_derivatives(
    d: &Array2<f64>,
    d_psi: &Array2<f64>,
    d_psi_psi: &Array2<f64>,
) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let center_columns = |mat: &Array2<f64>| {
        let n_rows = mat.nrows();
        if n_rows == 0 || mat.ncols() == 0 {
            return mat.clone();
        }
        let means = mat.sum_axis(Axis(0)).mapv(|v| v / n_rows as f64);
        let mut centered = mat.clone();
        for mut row in centered.rows_mut() {
            row -= &means;
        }
        centered
    };
    let d_centered = center_columns(d);
    let d_psi_centered = center_columns(d_psi);
    let d_psi_psi_centered = center_columns(d_psi_psi);
    gram_and_psi_derivatives_from_operator(&d_centered, &d_psi_centered, &d_psi_psi_centered)
}

/// Frobenius-normalize a penalty and return it with its norm as the scale.
///
/// An exactly zero penalty has no scale, so it is returned as it is with scale
/// `1`. Any other finite penalty has a positive stable norm, and dividing each
/// entry by a norm at least as large as the entry cannot overflow.
pub(crate) fn normalize_penalty(matrix: &Array2<f64>) -> (Array2<f64>, f64) {
    let norm = stable_euclidean_norm(matrix.iter().copied());
    if norm == 0.0 {
        (matrix.clone(), 1.0)
    } else {
        (matrix.mapv(|v| v / norm), norm)
    }
}

/// The power of two that brings the largest of `entries` into `[1, 2)`, or `1` when none of
/// them is positive and finite.
///
/// The derivative operator `D` of a decaying kernel has entries like `exp(−κr)`. Its Gram
/// sums products of two of them and the Gram's norm products of four, so at a short length
/// scale both leave the range of `f64` long before `D` does. The penalty was then taken for a
/// zero matrix, or kept without its normalization (#3430, #979). `DᵀD/‖DᵀD‖_F` is the same
/// for `D` and for `s·D`, and a power of two multiplies exactly, so a penalty is formed from
/// `s·D` and its derivatives from `s·D`, `s·D'` and `s·D''`. Where the plain products are
/// representable, no bit of the result depends on `s`.
pub(crate) fn operator_chart_scale(entries: impl Iterator<Item = f64>) -> f64 {
    let largest = entries.fold(0.0_f64, |held, value| held.max(value.abs()));
    if !(largest > 0.0 && largest.is_finite()) {
        return 1.0;
    }
    // Both the power and its reciprocal stay normal.
    let exponent = (-largest.log2().floor()).clamp(-1022.0, 1022.0) as i64;
    f64::from_bits(((1023 + exponent) as u64) << 52)
}

/// A collocation operator penalty `S = DᵀD / c`, with `c = ‖DᵀD‖_F` the
/// normalization scale, built from its exact energy factor `D / √c`.
///
/// The quadratic keeps every direction `D` resolves, so the block's rank is the
/// operator's and not a cut on the rounded dense Gram's spectrum. Re-deriving a
/// factor from the eigenvalues above `dim·1e-10·max|ev|` made the rank a
/// function of κ: on the #3236 Gamma surface the mass block lost a direction
/// between ψ = 1.4398 and ψ − 1e-3, the frozen-rank canonicalization refused
/// that trial, and the outer search stalled against a descent direction it
/// could not take.
///
/// `D` is the operator times `exp(decay)`. The recorded scale is that of the operator itself, and
/// zero where `f64` cannot hold it.
pub(crate) fn collocation_operator_penalty_candidate(
    d: &Array2<f64>,
    source: PenaltySource,
    decay: f64,
    context: &str,
) -> Result<PenaltyCandidate, BasisError> {
    let chart = operator_chart_scale(d.iter().copied());
    let charted = d * chart;
    let (_, norm) = normalize_penalty(&symmetrize(&fast_ata(&charted)));
    let root = norm.sqrt();
    Ok(PenaltyCandidate {
        matrix: ConstructiveQuadratic::from_energy_factor(charted.mapv(|v| v / root), context)?,
        source,
        normalization_scale: norm / chart / chart * (-2.0 * decay).exp(),
    })
}

pub(crate) fn frozen_spatial_identifiability_transform(
    identifiability: &SpatialIdentifiability,
    expectedrows: usize,
    label: &str,
) -> Result<Option<Array2<f64>>, BasisError> {
    match identifiability {
        SpatialIdentifiability::None | SpatialIdentifiability::OrthogonalToParametric => Ok(None),
        SpatialIdentifiability::FrozenTransform { transform } => {
            if transform.nrows() != expectedrows {
                crate::bail_dim_basis!(
                    "frozen {label} identifiability transform mismatch: rows={}, expected {expectedrows}",
                    transform.nrows()
                );
            }
            Ok(Some(transform.clone()))
        }
    }
}

/// Returns the parametric-constraint columns used by the standalone
/// `OrthogonalToParametric` spatial identifiability transform.
///
/// **What it contains:** a single all-ones column (the global intercept).
///
/// **What it consumes vs. what it does not:**
///
/// - *Consumes* (orthogonalises the smooth against): the intercept direction
///   only.  After this transform the smooth columns have zero unweighted mean,
///   so they cannot absorb a global additive constant that belongs to the
///   intercept parameter.
///
/// - *Does not consume*: the full polynomial null space of the Duchon kernel
///   (constants + linear + higher-order monomials).  The linear and higher
///   monomial directions in `[1, x₁, …, x_d]` are already handled by the
///   kernel side-condition projection inside `kernel_constraint_nullspace` —
///   that step compresses the radial kernel block from `k` columns down to
///   `k − C(d+r, r)` columns, so those directions never appear as free
///   smooth columns in the first place.  The spatial identifiability transform
///   only needs to remove the global-intercept residual left over after that
///   projection.
///
/// - *Does not consume*: cross-block aliases that arise when the same Duchon
///   smooth appears in multiple formula channels (e.g. marginal and slope).
///   Two channels with identical raw bases have cosine-similarity 1.0 between
///   the corresponding columns; that aliasing is detected and resolved by the
///   joint cross-block identifiability audit (`audit_identifiability`), not here.
pub(crate) fn spatial_parametric_constraint_block(data: ArrayView2<'_, f64>) -> Array2<f64> {
    let n = data.nrows();
    Array2::<f64>::ones((n, 1))
}

pub(crate) fn build_thin_plate_penalty_matrices(
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    order: ThinPlateOrder,
    kernel_transform: &Array2<f64>,
    double_penalty: bool,
) -> Result<(Array2<f64>, Option<Array2<f64>>), BasisError> {
    let k = centers.nrows();
    let d = centers.ncols();
    let kernel_cols = kernel_transform.ncols();
    let poly_cols = order.polynomials();
    let total_cols = kernel_cols + poly_cols;
    let omega = order.kernel().center_matrix(centers, length_scale)?;
    let omega_constrained = {
        let kernel_gauge = gam_problem::Gauge::from_block_transforms(&[kernel_transform.clone()]);
        // `kernel_transform` spans the side-constraint nullspace, so the
        // congruence transform preserves the thin-plate PSD construction.
        // Symmetrize to remove roundoff asymmetry without paying for a full EVD
        // on the large lazy-path penalty.
        symmetrize_penalty(&kernel_gauge.restrict_penalty(&omega))
    };
    let mut penalty_bending = Array2::<f64>::zeros((total_cols, total_cols));
    penalty_bending
        .slice_mut(s![0..kernel_cols, 0..kernel_cols])
        .assign(&omega_constrained);
    let penalty_ridge = if double_penalty {
        // The frozen centers are the compact quadrature support of this
        // regression-spline representation. Evaluate the FINAL raw chart
        // `[K_CC Z | P(C)]` there and use its Gram as the function metric. This
        // is O(k²), independent of the training row count, and remains available
        // to the n-free length-scale re-key.
        let center_kernel_design = fast_ab(&omega, kernel_transform);
        let center_mean: Vec<f64> = (0..d)
            .map(|axis| centers.column(axis).sum() / k.max(1) as f64)
            .collect();
        let mut centered = centers.to_owned();
        for axis in 0..d {
            let mean = center_mean[axis];
            centered.column_mut(axis).mapv_inplace(|value| value - mean);
        }
        let center_poly = order.polynomial_block(centered.view());
        let mut center_design = Array2::<f64>::zeros((k, total_cols));
        center_design
            .slice_mut(s![.., 0..kernel_cols])
            .assign(&center_kernel_design);
        center_design
            .slice_mut(s![.., kernel_cols..])
            .assign(&center_poly);
        let function_gram = symmetrize_penalty(&fast_ata(&center_design));
        function_space_nullspace_shrinkage(&penalty_bending, &function_gram)?
    } else {
        None
    };
    Ok((penalty_bending, penalty_ridge))
}

#[cfg(test)]
mod thin_plate_function_metric_tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn canonical_thin_plate_null_ridge_equals_center_metric_on_polynomials() {
        let centers = array![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.3, 0.6],
            [0.8, 0.25],
        ];
        let mut workspace = BasisWorkspace::default();
        let (order, kernel_transform) =
            thin_plate_side_conditions(centers.view(), &mut workspace.cache)
                .expect("thin-plate constraint frame");
        assert_eq!(order, ThinPlateOrder::full(2));
        let (_primary, ridge) =
            build_thin_plate_penalty_matrices(centers.view(), 1.0, order, &kernel_transform, true)
                .expect("thin-plate penalties");
        let ridge = ridge.expect("canonical thin plate has a polynomial null space");

        let k = centers.nrows();
        let d = centers.ncols();
        let kernel_cols = kernel_transform.ncols();
        let poly_cols = order.polynomials();
        let mut omega = Array2::<f64>::zeros((k, k));
        fill_symmetric_from_row_kernel(&mut omega, |i, j| {
            let dist2 = (0..d)
                .map(|axis| {
                    let delta = centers[[i, axis]] - centers[[j, axis]];
                    delta * delta
                })
                .sum();
            order.kernel().eval(dist2)
        })
        .expect("thin-plate center kernel");
        let center_kernel = fast_ab(&omega, &kernel_transform);
        let center_mean: Vec<f64> = (0..d)
            .map(|axis| centers.column(axis).sum() / k as f64)
            .collect();
        let mut centered = centers.clone();
        for axis in 0..d {
            let mean = center_mean[axis];
            centered.column_mut(axis).mapv_inplace(|value| value - mean);
        }
        let poly = order.polynomial_block(centered.view());
        let mut center_design = Array2::<f64>::zeros((k, kernel_cols + poly_cols));
        center_design
            .slice_mut(s![.., 0..kernel_cols])
            .assign(&center_kernel);
        center_design.slice_mut(s![.., kernel_cols..]).assign(&poly);
        let gram = symmetrize_penalty(&fast_ata(&center_design));
        let mut polynomial_frame = Array2::<f64>::zeros((center_design.ncols(), poly_cols));
        for column in 0..poly_cols {
            polynomial_frame[[kernel_cols + column, column]] = 1.0;
        }

        let error = (&ridge.dot(&polynomial_frame) - &gram.dot(&polynomial_frame))
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let scale = gram
            .dot(&polynomial_frame)
            .iter()
            .map(|value| value.abs())
            .fold(1.0_f64, f64::max);
        assert!(
            error <= 2.0e-11 * scale,
            "thin-plate null ridge must equal the center function metric on polynomial functions; error={error:.3e}, scale={scale:.3e}"
        );
    }
}

/// Drop redundant Matérn centers when an over-specified `centers=K` exceeds the
/// kernel's numerical rank on the data cloud (#755).
///
/// The Matérn kernel has a fixed `length_scale` (default 1.0 on standardized
/// inputs), so packing too many centers into a tight data cloud produces
/// overlapping, near-identical radial basis functions. The realized kernel
/// design `K(data, centers)` then carries exactly linearly-dependent columns,
/// which the downstream identifiability audit hard-FATALs as intra-block rank
/// deficiency. (Duchon is scale-free and never hits this.)
///
/// We detect the deficiency on the *realized* kernel design block (the same
/// matrix the audit RRQRs, before the identifiability transform) via a
/// column-pivoted rank-revealing QR at the crate-standard rank tolerance, so
/// the reduction fires exactly when — and only when — the audit would have
/// FATAL'd. When `rank < K`, we keep the leading `rank` pivoted centers
/// (restored to ascending original order so the basis layout stays
/// deterministic) and drop the redundant remainder. Returning a full-rank
/// center subset keeps the design, penalty, and identifiability machinery
/// mutually consistent because they are all rebuilt from the same centers.
pub(crate) fn matern_rank_reduce_centers(
    data: ArrayView2<'_, f64>,
    centers: &Array2<f64>,
    length_scale: f64,
    nu: MaternNu,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Array2<f64>, BasisError> {
    let k = centers.nrows();
    let n = data.nrows();
    // A 0/1-center basis can never be internally deficient.  Otherwise always
    // inspect the realized n × K kernel block, including the low-n / K > n
    // case: its column rank is at most n, and leaving all K centers in place
    // simply defers the inevitable rank-deficiency to the fit audit.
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
    // Rank 0 means the realized kernel design has no numerically independent
    // columns at all: every center collapses to the same (near-constant) radial
    // response on this data cloud at the chosen `length_scale`, so the Matérn
    // term carries no usable signal. Emitting a 0-center basis here would leave a
    // degenerate term whose 0-column design desyncs against its identifiability
    // transform and silently corrupts the fit (#1090). Fail loudly with an
    // actionable message instead — a length_scale this large relative to the data
    // spread (or a near-degenerate coordinate cloud) needs the user to widen the
    // domain, shrink the length scale, or drop the term.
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

/// The Matérn centers a cold forward build realizes over `data`: the selected
/// centers reduced to the kernel's data-supported numerical rank (#755), with
/// the rank Gram under the anisotropy contrasts the forward design resolves for
/// `aniso_seed_mode`.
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

/// Compute the spatial identifiability transform for a dense design matrix.
///
/// For the `OrthogonalToParametric` policy the transform orthogonalises `design`
/// against the **intercept only** (a column of ones built from `data`).  This
/// removes one direction from the smooth's column space, so a basis with
/// pre-transform width `p` yields a post-transform width of `p − 1`.
///
/// The polynomial null space of the Duchon kernel is consumed *upstream* by
/// `kernel_constraint_nullspace`, not here.  See
/// [`spatial_parametric_constraint_block`] for a precise description of what
/// this step does and does not consume.
pub(crate) fn spatial_identifiability_transform_from_design(
    data: ArrayView2<'_, f64>,
    design: ArrayView2<'_, f64>,
    identifiability: &SpatialIdentifiability,
    label: &str,
) -> Result<Option<Array2<f64>>, BasisError> {
    match identifiability {
        SpatialIdentifiability::None => Ok(None),
        SpatialIdentifiability::OrthogonalToParametric => {
            let c = spatial_parametric_constraint_block(data);
            let cross = design.t().dot(&c);
            let z = orthogonality_transform_from_cross_and_gram(&cross, &fast_ata(&design))?;
            Ok(Some(z))
        }
        SpatialIdentifiability::FrozenTransform { .. } => {
            frozen_spatial_identifiability_transform(identifiability, design.ncols(), label)
        }
    }
}

pub(crate) fn spatial_identifiability_transform_from_design_matrix(
    data: ArrayView2<'_, f64>,
    design: &DesignMatrix,
    identifiability: &SpatialIdentifiability,
    label: &str,
) -> Result<Option<Array2<f64>>, BasisError> {
    match identifiability {
        SpatialIdentifiability::None => Ok(None),
        SpatialIdentifiability::OrthogonalToParametric => {
            let c = spatial_parametric_constraint_block(data);
            let z = orthogonality_transform_for_design(design, c.view())?;
            Ok(Some(z))
        }
        SpatialIdentifiability::FrozenTransform { .. } => {
            frozen_spatial_identifiability_transform(identifiability, design.ncols(), label)
        }
    }
}

pub(crate) fn thin_plate_intercept_transform_from_column_means(
    column_means: &Array1<f64>,
    kernel_cols: usize,
    poly_cols: usize,
) -> Result<Array2<f64>, BasisError> {
    let total_cols = kernel_cols + poly_cols;
    if column_means.len() != total_cols {
        crate::bail_dim_basis!(
            "thin-plate column-mean length mismatch: got {}, expected {total_cols}",
            column_means.len()
        );
    }
    if poly_cols == 0 {
        return Ok(Array2::<f64>::eye(total_cols));
    }
    let out_cols = total_cols
        .checked_sub(1)
        .ok_or_else(|| BasisError::InvalidInput("thin-plate basis has no columns".to_string()))?;
    let mut transform = Array2::<f64>::zeros((total_cols, out_cols));

    for j in 0..kernel_cols {
        transform[[j, j]] = 1.0;
        transform[[kernel_cols, j]] = -column_means[j];
    }
    for poly_j in 1..poly_cols {
        let src = kernel_cols + poly_j;
        let dst = kernel_cols + poly_j - 1;
        transform[[src, dst]] = 1.0;
        transform[[kernel_cols, dst]] = -column_means[src];
    }
    Ok(transform)
}

pub(crate) fn thin_plate_identifiability_transform_from_design(
    design: ArrayView2<'_, f64>,
    kernel_cols: usize,
    poly_cols: usize,
    identifiability: &SpatialIdentifiability,
) -> Result<Option<Array2<f64>>, BasisError> {
    match identifiability {
        SpatialIdentifiability::None => Ok(None),
        SpatialIdentifiability::OrthogonalToParametric => {
            let n = design.nrows();
            if n == 0 {
                crate::bail_invalid_basis!("thin-plate identifiability requires at least one row");
            }
            let means = design.sum_axis(Axis(0)).mapv(|v| v / n as f64);
            Ok(Some(thin_plate_intercept_transform_from_column_means(
                &means,
                kernel_cols,
                poly_cols,
            )?))
        }
        SpatialIdentifiability::FrozenTransform { .. } => {
            frozen_spatial_identifiability_transform(identifiability, design.ncols(), "ThinPlate")
        }
    }
}

pub(crate) fn thin_plate_identifiability_transform_from_design_matrix(
    design: &DesignMatrix,
    kernel_cols: usize,
    poly_cols: usize,
    identifiability: &SpatialIdentifiability,
) -> Result<Option<Array2<f64>>, BasisError> {
    match identifiability {
        SpatialIdentifiability::None => Ok(None),
        SpatialIdentifiability::OrthogonalToParametric => {
            let n = design.nrows();
            if n == 0 {
                crate::bail_invalid_basis!("thin-plate identifiability requires at least one row");
            }
            let ones = Array1::<f64>::ones(n);
            let means = design.apply_transpose(&ones).mapv(|v| v / n as f64);
            Ok(Some(thin_plate_intercept_transform_from_column_means(
                &means,
                kernel_cols,
                poly_cols,
            )?))
        }
        SpatialIdentifiability::FrozenTransform { .. } => {
            frozen_spatial_identifiability_transform(identifiability, design.ncols(), "ThinPlate")
        }
    }
}

pub(crate) fn project_penalty_matrix(
    matrix: &Array2<f64>,
    transform: Option<&Array2<f64>>,
) -> Array2<f64> {
    let projected = if let Some(z) = transform {
        gam_problem::Gauge::from_block_transforms(&[z.clone()]).restrict_penalty(matrix)
    } else {
        matrix.clone()
    };
    symmetrize(&projected)
}

pub(crate) fn normalize_penalty_candidate(
    matrix: Array2<f64>,
    source: PenaltySource,
) -> Result<PenaltyCandidate, BasisError> {
    let matrix = ConstructiveQuadratic::try_from_dense_psd(
        matrix,
        "function penalty candidate before normalization",
    )?;
    normalize_constructive_penalty_candidate(matrix, source)
}

/// Normalize a witnessed PSD quadratic without discarding its energy factor.
///
/// In particular, callers that have already restricted `A` as `A M` must not
/// materialize and re-factor `MᵀAᵀAM`: that would recreate the rounded dense
/// congruence boundary that caused #2318.
pub(crate) fn normalize_constructive_penalty_candidate(
    matrix: ConstructiveQuadratic,
    source: PenaltySource,
) -> Result<PenaltyCandidate, BasisError> {
    let (matrix, normalization_scale) = matrix.normalized();
    Ok(PenaltyCandidate {
        matrix,
        source,
        normalization_scale,
    })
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

#[cfg(test)]
mod thin_plate_constraint_frame_tests;
#[cfg(test)]
mod thin_plate_workspace_equivalence_regression_tests;
#[cfg(test)]
mod thin_plate_outlier_span_tests;

#[cfg(test)]
mod operator_chart_tests {
    use super::*;

    /// The penalty of `D` and of `2^k·D` is one penalty, bit for bit, also where the Gram of
    /// the smaller one is zero in `f64`. The recorded scale is the one of the operator given.
    #[test]
    fn a_penalty_does_not_depend_on_the_size_of_its_operator() {
        let operator = Array2::from_shape_fn((5, 3), |(row, col)| {
            ((row + 1) as f64).sqrt() - 0.25 * col as f64
        });
        let candidate = |d: &Array2<f64>| {
            collocation_operator_penalty_candidate(d, PenaltySource::OperatorTension, 0.0, "test")
                .expect("a penalty")
        };
        let reference = candidate(&operator);
        for shift in [-1000, -600, -520, -300, -200, 0, 3, 200] {
            let scaled = &operator * 2.0_f64.powi(shift);
            let penalty = candidate(&scaled);
            assert!(
                penalty.matrix.dense() == reference.matrix.dense(),
                "2^{shift}: the penalty changed"
            );
            let expected = reference.normalization_scale * 2.0_f64.powi(shift) * 2.0_f64.powi(shift);
            assert_eq!(penalty.normalization_scale, expected, "2^{shift}: the recorded scale");
        }
        assert_eq!(operator_chart_scale([0.0, -0.0].into_iter()), 1.0);
        assert_eq!(operator_chart_scale([f64::INFINITY].into_iter()), 1.0);
        assert_eq!(operator_chart_scale([-3.0, 0.5].into_iter()), 0.5);
    }
}

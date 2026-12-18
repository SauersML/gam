//! Thin-plate smooths: the design, the penalties and what is free.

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

#[cfg(test)]
mod thin_plate_constraint_frame_tests;

#[cfg(test)]
mod thin_plate_workspace_equivalence_regression_tests;

#[cfg(test)]
mod thin_plate_outlier_span_tests;

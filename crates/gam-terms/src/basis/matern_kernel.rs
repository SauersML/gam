use super::*;

/// Raise a requested center count to the canonical-TPS feasibility floor.
///
/// Canonical thin-plate needs `num_centers >= M(d) = poly_cols`: the
/// polynomial-nullspace constraint `T_c^T α = 0` (with `T_c` the `k×M`
/// polynomial evaluated at the `k` centers) leaves a well-posed RKHS solution
/// space only when there are at least `M` centers. That is a FLOOR, so the
/// correct guarantee is `max(k, M)` — NOT `k + M`. Adding `M` unconditionally
/// inflated every request past what the user asked for (violating the
/// documented "num_centers is the exact number of centers" contract on
/// [`CenterStrategy`]) and, in high dimension where `M(d)` explodes (M(16) =
/// 735_471), ballooned the request far past the sample size. A request that
/// already meets the floor (`k >= M`) is returned unchanged, so the selected
/// center set is exactly the `k` the caller asked for.
fn thin_plate_augmented_center_strategy(
    strategy: &CenterStrategy,
    poly_cols: usize,
) -> CenterStrategy {
    match strategy {
        CenterStrategy::Auto(inner) => CenterStrategy::Auto(Box::new(
            thin_plate_augmented_center_strategy(inner.as_ref(), poly_cols),
        )),
        CenterStrategy::DuchonSpectral { knots, basis } => CenterStrategy::DuchonSpectral {
            knots: Box::new(thin_plate_augmented_center_strategy(knots, poly_cols)),
            basis: basis.clone(),
        },
        CenterStrategy::EqualMass { num_centers } => CenterStrategy::EqualMass {
            num_centers: (*num_centers).max(poly_cols),
        },
        CenterStrategy::EqualMassCovarRepresentative { num_centers } => {
            CenterStrategy::EqualMassCovarRepresentative {
                num_centers: (*num_centers).max(poly_cols),
            }
        }
        CenterStrategy::FarthestPoint { num_centers } => CenterStrategy::FarthestPoint {
            num_centers: (*num_centers).max(poly_cols),
        },
        CenterStrategy::KMeans {
            num_centers,
            max_iter,
        } => CenterStrategy::KMeans {
            num_centers: (*num_centers).max(poly_cols),
            max_iter: *max_iter,
        },
        CenterStrategy::UniformGrid { points_per_dim } => CenterStrategy::UniformGrid {
            points_per_dim: *points_per_dim,
        },
        CenterStrategy::UserProvided(centers) => CenterStrategy::UserProvided(centers.clone()),
    }
}

/// Refuse a cold thin-plate basis that cannot bend across the bulk of its data.
///
/// The polyharmonic kernel `r^(2m−d)` is global: its realized columns carry
/// the whole covariate span `D`, while structure inside the bulk of the rows
/// varies at the bulk's own width `w`. The reparameterization keeps a bending
/// direction only above the numerical-rank floor `K·ε` of the metric it
/// diagonalizes, so a direction varying at scale `h` survives only when
/// `(h/D)^p > K·ε`, with `p = 2m−d` for the knot-Gram metric and `p = 2(2m−d)`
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
    metric_power: usize,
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
    let resolvable = diameter * ((available as f64) * f64::EPSILON).powf(1.0 / metric_power as f64);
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
    let poly_cols = thin_plate_polynomial_basis_dimension(data.ncols());
    // Canonical TPS needs at least `poly_cols = M(d)` centers for the
    // polynomial-nullspace constraint to stay well-posed. `thin_plate_augmented_
    // center_strategy` raises the request to that FLOOR (`max(k, M(d))`), so a
    // caller who already asked for `k >= M(d)` centers gets exactly `k` — the
    // count the metadata is contracted to report. In high dimension M(d)
    // explodes (M(16) = 735_471) and the floor alone dwarfs the sample size, so
    // asking `select_centers_by_strategy` for that many centers hard-errors
    // ("requested N centers but data has n rows") and would fail the whole fit
    // before the hybrid-Duchon fallback below could engage. Decide up front
    // whether the floored canonical request even fits in the data: if it does,
    // build canonical TPS at that resolution; if not, canonical TPS is
    // infeasible here, so select the UN-floored knots (the fit stays at the
    // user's requested resolution rather than ballooning to `n` centers) and let
    // the infeasibility gate below delegate to the hybrid Duchon generalization.
    let augmented_strategy = thin_plate_augmented_center_strategy(&spec.center_strategy, poly_cols);
    let augmented_fits_in_data = center_strategy_num_centers(&augmented_strategy)
        .map(|augmented_count| augmented_count <= data.nrows())
        .unwrap_or(true);
    // When the caller EXPLICITLY asks for fewer centers than the canonical-TPS
    // polynomial floor `M(d)` but at least enough for the Duchon generalization
    // (`duchon_thin_plate_fallback_params` admissible at that count), honor the
    // exact request and let the count-short infeasibility gate below promote to
    // Duchon at that resolution. Augmenting to `M(d)` in this case is exactly
    // wrong: it inflates past the request AND lands on `k ≥ M(d)` centers that
    // are generically full-rank, so `thin_plate_canonical_infeasible_at_centers`
    // reports feasible and the promotion never fires — the requested-low-k fit
    // silently becomes a canonical TPS at `M(d)` centers instead of the intended
    // Duchon spline (gam#1813 freeze-promotion arm: e.g. d=5, k=10 < M(5)=21
    // must promote to a 10-center Duchon, not inflate to 21-center canonical TPS).
    let requested_below_canonical_but_duchon_feasible =
        center_strategy_num_centers(&spec.center_strategy)
            .map(|requested| {
                requested < poly_cols
                    && duchon_thin_plate_fallback_params(data.ncols(), requested).is_some()
            })
            .unwrap_or(false);
    let center_strategy = if requested_below_canonical_but_duchon_feasible {
        spec.center_strategy.clone()
    } else if augmented_fits_in_data {
        augmented_strategy
    } else {
        spec.center_strategy.clone()
    };
    let original_centers = select_centers_by_strategy(data, &center_strategy)?;
    let centers = expand_periodic_centers(&original_centers, spec.periodic.as_deref())?;
    // Canonical TPS in dimension d uses penalty order m = ⌊d/2⌋+1 and a
    // polynomial nullspace of size M(d) = C(d+m-1, d). For d=16 this is
    // 735_471, well above any practical knot count. When the requested
    // knot count is below M(d), canonical TPS is mathematically infeasible
    // (the constraint P(C)^T α = 0 is overdetermined). Rather than reject,
    // delegate to a hybrid Matern-Duchon spline — TPS's proper generalization
    // with an additional Riesz fractional smoothness s and a Matern-blended
    // spectrum — using parameters that satisfy Duchon's collocation gates:
    //   2(p + s) > d + max_op   pointwise kernel + collocation existence
    // We pick p = 2 (Linear nullspace, M' = d+1, well below typical k) and
    // the smallest s satisfying the gate. Hybrid (length_scale=Some) is used
    // rather than pure Duchon so the spatial-scale optimizer's log-κ
    // derivatives have a tunable kernel parameter (pure Duchon has none).
    // Rank — not just count — is the feasibility test: `k ≥ M(d)` centers that
    // are geometrically DEGENERATE (affinely dependent → `rank P(C) < M(d)`,
    // e.g. coplanar points in 3-D) also make canonical TPS infeasible, and must
    // promote to Duchon rather than hard-error downstream in
    // `thin_plate_kernel_constraint_nullspace`.
    if thin_plate_canonical_infeasible_at_centers(centers.view())
        && let Some((nullspace_order, s)) =
            duchon_thin_plate_fallback_params(data.ncols(), centers.nrows())
    {
        let d = data.ncols();
        // The hybrid-Duchon partial-fraction kernel coefficients scale as
        // `kappa^(-2(p+s-n)) = length_scale^(2(p+s-n))` (see
        // `duchon_partial_fraction_coeffs`). With the high spectral order `s`
        // this auto-promotion selects (s ≥ 3 for d ≥ 6) and the Matern-style
        // auto-init length_scale (`max_range / sqrt(n)`, which is far below the
        // center spacing for moderate n), kappa·r runs large at every center
        // pair, every kernel block underflows toward machine epsilon, and the
        // constrained radial Gram collapses to floating-point noise
        // (`positive_spectral_frame_from_gram` then rejects a rank-0 smooth —
        // gam#1091). The natural operating scale of a radial kernel is the
        // typical center separation, where kappa·r ≈ O(1) keeps every block
        // O(1); promote at that scale rather than inheriting the (possibly
        // tiny) Matern init. The outer optimizer still tunes psi = log kappa
        // from here, but it now starts from a non-degenerate basis.
        let promotion_length_scale =
            hybrid_duchon_promotion_length_scale(centers.view(), spec.length_scale);
        let duchon_spec = DuchonBasisSpec {
            center_strategy: CenterStrategy::UserProvided(original_centers.clone()),
            periodic: spec.periodic.clone(),
            // Engine-derived (center-spacing) scale, never the user's.
            length_scale: Some(MaternLengthScale::auto_resolved(promotion_length_scale)),
            power: s as f64,
            nullspace_order,
            identifiability: spec.identifiability.clone(),
            aniso_log_scales: None,
            operator_penalties: DuchonOperatorPenaltySpec::default(),
            boundary: OneDimensionalBoundary::Open,
            radial_reparam: None,
        };
        log::debug!(
            "thin-plate basis auto-promoted to hybrid Duchon ({:?}, s={}) in d={}: \
             canonical TPS would need {} centers but got {} — using Duchon's \
             Riesz-fractional generalization with finite kernel at r=0 \
             (length_scale={:.4e} from center spacing, was {:.4e})",
            nullspace_order,
            s,
            d,
            thin_plate_polynomial_basis_dimension(d),
            centers.nrows(),
            promotion_length_scale,
            spec.length_scale,
        );
        return build_duchon_basiswithworkspace(data, &duchon_spec, workspace);
    }
    let internal_kernel_transform =
        thin_plate_kernel_constraint_nullspace(centers.view(), &mut workspace.cache)?;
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
    let bending_order = 2 * thin_plate_penalty_order(data.ncols()) - data.ncols();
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
            thin_plate_polynomial_block(data_centered.view())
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
            thin_plate_kernel_from_dist2(dist2 / length_scale_sq, d)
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
            kronecker_factors: None,
            op: None,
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
                kronecker_factors: None,
                op: None,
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
                2 * bending_order,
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
            kronecker_factors: None,
            op: None,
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
                kronecker_factors: None,
                op: None,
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
                    kronecker_factors: None,
                    op: None,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Rebuild the function-metric ridge after the non-square
        // identifiability chart. A congruence of the raw ridge carries the
        // correct metric action on surviving null vectors; rebuilding from that
        // action restricts it to null(S_c) without manufacturing a Euclidean
        // coefficient projector.
        if candidates
            .iter()
            .any(|c| matches!(c.source, PenaltySource::DoublePenaltyNullspace))
        {
            let constrained_bend = candidates
                .iter()
                .find(|c| matches!(c.source, PenaltySource::Primary))
                .map(|c| c.matrix.clone());
            let constrained_ridge = candidates
                .iter()
                .find(|c| matches!(c.source, PenaltySource::DoublePenaltyNullspace))
                .map(|c| c.matrix.clone());
            if let (Some(s_c), Some(r_c)) = (constrained_bend, constrained_ridge) {
                let rebuilt = crate::basis::rebuild_metric_consistent_ridge(&s_c, &r_c)?;
                let p = s_c.nrows();
                for candidate in &mut candidates {
                    if matches!(candidate.source, PenaltySource::DoublePenaltyNullspace) {
                        match &rebuilt {
                            Some(ridge) => {
                                let (_, scale) = normalize_penalty(ridge.dense());
                                candidate.matrix = ridge
                                    .scaled(1.0 / scale, "normalized thin-plate null ridge")?;
                                candidate.normalization_scale = scale;
                                candidate.kronecker_factors = None;
                                candidate.op = None;
                            }
                            // Constrained bending penalty is full rank: no null
                            // space to shrink. Zero the block; the filter drops it.
                            None => {
                                candidate.matrix = ConstructiveQuadratic::zero(p);
                                candidate.normalization_scale = 1.0;
                                candidate.kronecker_factors = None;
                                candidate.op = None;
                            }
                        }
                    }
                }
            }
        }
    }
    let filtered = filter_penalty_candidates(candidates)?;
    Ok(BasisBuildResult {
        design,
        affine_offset: None,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        joint_null_rotation: None,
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

/// Rebuild the thin-plate (Matérn-blended) penalty list at a NEW `length_scale`
/// from FROZEN basis geometry — no data rows touched (#1033, n-free per-ψ
/// penalty re-key). Mirrors the cold penalty assembly in
/// `build_thin_plate_basiswithworkspace` (the bending + optional ridge built by
/// `build_thin_plate_penalty_matrices`, normalized, gauge-restricted through
/// the frozen identifiability transform, then filtered), but every input is the
/// already-frozen `BasisMetadata::ThinPlate` (centers, identifiability
/// transform); only `length_scale` moves.
///
/// Returns the per-block penalty matrices (term-local frame, same order/count
/// the cold build emits) and the active per-block nullspace dims.
pub fn thin_plate_penalties_at_length_scale(
    centers: ArrayView2<'_, f64>,
    identifiability_transform: Option<&Array2<f64>>,
    radial_reparam: Option<&Array2<f64>>,
    length_scale: f64,
    double_penalty: bool,
    workspace: &mut BasisWorkspace,
) -> Result<(Vec<Array2<f64>>, Vec<usize>), BasisError> {
    let internal_kernel_transform =
        thin_plate_kernel_constraint_nullspace(centers, &mut workspace.cache)?;
    let reduced_kernel_transform = if let Some(v) = radial_reparam {
        if v.nrows() != internal_kernel_transform.ncols() {
            crate::bail_dim_basis!(
                "thin-plate radial reparam shape {:?} does not match constrained radial dimension {}",
                v.dim(),
                internal_kernel_transform.ncols()
            );
        }
        fast_ab(&internal_kernel_transform, v)
    } else {
        let (v, _) = thin_plate_radial_reparam_from_centers(
            centers,
            length_scale,
            &internal_kernel_transform,
        )?;
        fast_ab(&internal_kernel_transform, &v)
    };
    let (penalty_bending, penalty_ridge) = build_thin_plate_penalty_matrices(
        centers,
        length_scale,
        &reduced_kernel_transform,
        double_penalty,
    )?;
    let (penalty_bending_norm, c_bending) = normalize_penalty(&penalty_bending);
    let mut candidates = vec![PenaltyCandidate {
        matrix: ConstructiveQuadratic::try_from_dense_psd(
            penalty_bending_norm,
            "re-keyed thin-plate bending penalty",
        )?,
        source: PenaltySource::Primary,
        normalization_scale: c_bending,
        kronecker_factors: None,
        op: None,
    }];
    if let Some(penalty_ridge) = penalty_ridge {
        let (penalty_ridge_norm, c_ridge) = normalize_penalty(&penalty_ridge);
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                penalty_ridge_norm,
                "re-keyed thin-plate null-function ridge",
            )?,
            source: PenaltySource::DoublePenaltyNullspace,
            normalization_scale: c_ridge,
            kronecker_factors: None,
            op: None,
        });
    }
    if let Some(gauge) =
        identifiability_transform.map(|z| gam_problem::Gauge::from_block_transforms(&[z.clone()]))
    {
        candidates = candidates
            .into_iter()
            .map(|candidate| -> Result<PenaltyCandidate, BasisError> {
                let matrix = candidate
                    .matrix
                    .restricted(&gauge, "re-keyed thin-plate identifiability")?;
                Ok(PenaltyCandidate {
                    matrix,
                    source: candidate.source,
                    normalization_scale: candidate.normalization_scale,
                    kronecker_factors: None,
                    op: None,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Preserve the compact function metric through the frozen non-square
        // identifiability chart. This mirrors the cold build so the n-free
        // length-scale re-key produces the identical ridge.
        if candidates
            .iter()
            .any(|c| matches!(c.source, PenaltySource::DoublePenaltyNullspace))
        {
            let constrained_bend = candidates
                .iter()
                .find(|c| matches!(c.source, PenaltySource::Primary))
                .map(|c| c.matrix.clone());
            let constrained_ridge = candidates
                .iter()
                .find(|c| matches!(c.source, PenaltySource::DoublePenaltyNullspace))
                .map(|c| c.matrix.clone());
            if let (Some(s_c), Some(r_c)) = (constrained_bend, constrained_ridge) {
                let rebuilt = crate::basis::rebuild_metric_consistent_ridge(&s_c, &r_c)?;
                let p = s_c.nrows();
                for candidate in &mut candidates {
                    if matches!(candidate.source, PenaltySource::DoublePenaltyNullspace) {
                        match &rebuilt {
                            Some(ridge) => {
                                let (_, scale) = normalize_penalty(ridge.dense());
                                candidate.matrix = ridge.scaled(
                                    1.0 / scale,
                                    "normalized re-keyed thin-plate null ridge",
                                )?;
                                candidate.normalization_scale = scale;
                                candidate.kronecker_factors = None;
                                candidate.op = None;
                            }
                            None => {
                                candidate.matrix = ConstructiveQuadratic::zero(p);
                                candidate.normalization_scale = 1.0;
                                candidate.kronecker_factors = None;
                                candidate.op = None;
                            }
                        }
                    }
                }
            }
        }
    }
    let filtered = filter_penalty_candidates(candidates)?;
    Ok((
        filtered
            .active
            .iter()
            .map(|penalty| penalty.matrix.clone())
            .collect(),
        filtered
            .active
            .iter()
            .map(|penalty| penalty.nullity)
            .collect(),
    ))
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

    // Parameterization used here:
    //   x = r / length_scale
    //   a = sqrt(2ν) * x
    // and the half-integer Matérn closed forms are in terms of `a`:
    //   ν=1/2: exp(-a)
    //   ν=3/2: (1+a) exp(-a)
    //   ν=5/2: (1+a+a^2/3) exp(-a)
    // (for ν=1/2, a=x since sqrt(2ν)=1).
    let x = r / length_scale;
    let k = match nu {
        MaternNu::Half => stable_nonnegative_poly_times_exp_neg(x, &[1.0]),
        MaternNu::ThreeHalves => {
            let a = 3.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(a, &[1.0, 1.0])
        }
        MaternNu::FiveHalves => {
            let a = 5.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(a, &[1.0, 1.0, 1.0 / 3.0])
        }
        MaternNu::SevenHalves => {
            let a = 7.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(a, &[1.0, 1.0, 2.0 / 5.0, 1.0 / 15.0])
        }
        MaternNu::NineHalves => {
            let a = 9.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(
                a,
                &[1.0, 1.0, 3.0 / 7.0, 2.0 / 21.0, 1.0 / 105.0],
            )
        }
    };
    Ok(k)
}

#[inline(always)]
pub(crate) fn matern_kernel_log_kappa_derivative_from_distance(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
) -> Result<f64, BasisError> {
    validate_matern_inputs(r, length_scale)?;

    let x = r / length_scale;
    let deriv = match nu {
        MaternNu::Half => stable_nonnegative_poly_times_exp_neg(x, &[0.0, -1.0]),
        MaternNu::ThreeHalves => {
            let a = 3.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(a, &[0.0, 0.0, -1.0])
        }
        MaternNu::FiveHalves => {
            let a = 5.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(a, &[0.0, 0.0, -1.0 / 3.0, -1.0 / 3.0])
        }
        MaternNu::SevenHalves => {
            let a = 7.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(
                a,
                &[0.0, 0.0, -1.0 / 5.0, -1.0 / 5.0, -1.0 / 15.0],
            )
        }
        MaternNu::NineHalves => {
            let a = 9.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(
                a,
                &[0.0, 0.0, -1.0 / 7.0, -1.0 / 7.0, -2.0 / 35.0, -1.0 / 105.0],
            )
        }
    };
    Ok(deriv)
}

#[inline(always)]
pub(crate) fn matern_kernel_log_kappasecond_derivative_from_distance(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
) -> Result<f64, BasisError> {
    validate_matern_inputs(r, length_scale)?;

    let x = r / length_scale;
    let second = match nu {
        MaternNu::Half => stable_nonnegative_poly_times_exp_neg(x, &[0.0, -1.0, 1.0]),
        MaternNu::ThreeHalves => {
            let a = 3.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(a, &[0.0, 0.0, -2.0, 1.0])
        }
        MaternNu::FiveHalves => {
            let a = 5.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(a, &[0.0, 0.0, -2.0 / 3.0, -2.0 / 3.0, 1.0 / 3.0])
        }
        MaternNu::SevenHalves => {
            let a = 7.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(
                a,
                &[0.0, 0.0, -2.0 / 5.0, -2.0 / 5.0, -1.0 / 15.0, 1.0 / 15.0],
            )
        }
        MaternNu::NineHalves => {
            let a = 9.0_f64.sqrt() * x;
            stable_nonnegative_poly_times_exp_neg(
                a,
                &[
                    0.0,
                    0.0,
                    -2.0 / 7.0,
                    -2.0 / 7.0,
                    -3.0 / 35.0,
                    1.0 / 105.0,
                    1.0 / 105.0,
                ],
            )
        }
    };
    Ok(second)
}

#[inline(always)]
pub(crate) fn matern_kernel_radial_tripletwith_safe_ratio(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
) -> Result<(f64, f64, f64, f64), BasisError> {
    validate_matern_inputs(r, length_scale)?;

    // Full derivation used by collocation operators:
    //   phi(r) = P_nu(a) exp(-a), a=sr, s=sqrt(2nu)/length_scale.
    // For nu>=3/2 we use closed-form phi'(r)/r polynomials with finite r->0 limit.
    // For nu=1/2:
    //   phi'(r)/r = -kappa exp(-kappa r)/r,
    // which is genuinely singular at r=0 and must not be regularized here.
    // Closed forms used below (a = s r, E = exp(-a)):
    // nu=1/2:
    //   phi'    = -s E
    //   phi''   =  s^2 E
    //   phi'/r  = -s E / r for r > 0, with no limit at r = 0: a caller at a
    //             collision refuses, or takes its own exact branch, first.
    // nu=3/2:
    //   phi'    = -s E a
    //   phi''   =  s^2 E (a-1)
    //   phi'/r  = -s^2 E.
    // nu=5/2:
    //   phi'    = -(s/3) E a(a+1)
    //   phi''   =  (s^2/3) E (a^2-a-1)
    //   phi'/r  = -(s^2/3) E (a+1).
    // nu=7/2:
    //   phi'    = -(s/15) E a(a^2+3a+3)
    //   phi''   =  (s^2/15) E (a^3-3a-3)
    //   phi'/r  = -(s^2/15) E (a^2+3a+3).
    // nu=9/2:
    //   phi'    = -(s/105) E a(a^3+6a^2+15a+15)
    //   phi''   =  (s^2/105) E (a^4+2a^3-3a^2-15a-15)
    //   phi'/r  = -(s^2/105) E (a^3+6a^2+15a+15).
    let (phi, phi_r, phi_rr, phi_r_over_r) = match nu {
        MaternNu::Half => {
            if r == 0.0 {
                crate::bail_invalid_basis!(
                    "Matérn nu=1/2 has no radial ratio phi'(r)/r at a center collision: \
                     phi(r) = exp(-r/length_scale) has a cusp at r = 0"
                );
            }
            let s = 1.0 / length_scale;
            let e = (-(s * r)).exp();
            (e, -s * e, s * s * e, -s * e / r)
        }
        MaternNu::ThreeHalves => {
            let s = 3.0_f64.sqrt() / length_scale;
            let a = s * r;
            let e = (-a).exp();
            let phi = (1.0 + a) * e;
            let phi_r = -s * e * a;
            let phi_rr = s * s * e * (a - 1.0);
            let ratio = -s * s * e;
            (phi, phi_r, phi_rr, ratio)
        }
        MaternNu::FiveHalves => {
            let s = 5.0_f64.sqrt() / length_scale;
            let a = s * r;
            let e = (-a).exp();
            let phi = (1.0 + a + (a * a) / 3.0) * e;
            let phi_r = -(s / 3.0) * e * a * (a + 1.0);
            let phi_rr = (s * s / 3.0) * e * (a * a - a - 1.0);
            let ratio = -(s * s / 3.0) * e * (a + 1.0);
            (phi, phi_r, phi_rr, ratio)
        }
        MaternNu::SevenHalves => {
            let s = 7.0_f64.sqrt() / length_scale;
            let a = s * r;
            let e = (-a).exp();
            let phi = (1.0 + a + (2.0 / 5.0) * a * a + (1.0 / 15.0) * a * a * a) * e;
            let phi_r = -(s / 15.0) * e * a * (a * a + 3.0 * a + 3.0);
            let phi_rr = (s * s / 15.0) * e * (a * a * a - 3.0 * a - 3.0);
            let ratio = -(s * s / 15.0) * e * (a * a + 3.0 * a + 3.0);
            (phi, phi_r, phi_rr, ratio)
        }
        MaternNu::NineHalves => {
            let s = 9.0_f64.sqrt() / length_scale;
            let a = s * r;
            let e = (-a).exp();
            let phi = (1.0
                + a
                + (3.0 / 7.0) * a * a
                + (2.0 / 21.0) * a * a * a
                + (1.0 / 105.0) * a * a * a * a)
                * e;
            let phi_r = -(s / 105.0) * e * a * (a * a * a + 6.0 * a * a + 15.0 * a + 15.0);
            let phi_rr = (s * s / 105.0)
                * e
                * (a * a * a * a + 2.0 * a * a * a - 3.0 * a * a - 15.0 * a - 15.0);
            let ratio = -(s * s / 105.0) * e * (a * a * a + 6.0 * a * a + 15.0 * a + 15.0);
            (phi, phi_r, phi_rr, ratio)
        }
    };

    if !phi.is_finite() || !phi_r.is_finite() || !phi_rr.is_finite() || !phi_r_over_r.is_finite() {
        crate::bail_invalid_basis!(
            "non-finite Matérn radial derivatives at r={r}, length_scale={length_scale}, nu={nu:?}"
        );
    }
    Ok((phi, phi_r, phi_rr, phi_r_over_r))
}

/// Extended radial scalars for exact per-axis eta_a derivatives of the Matérn
/// operator collocation matrices D1 (gradient) and D2 (full Hessian).
///
/// Returns `(phi, q, t, dt_dr, d2t_dr2)` where:
///   - phi   = φ(r)                  (kernel value)
///   - q     = φ'(r)/r               (used in D₁)
///   - t     = (phi''(r) - q) / r^2  (Hessian mixed-curvature scalar)
///   - dt_dr = dt/dr                 (needed for second eta-derivatives)
///   - d2t_dr2 = d2t/dr2             (needed for second eta-derivatives)
///
/// At r = 0 (center collision), the function returns zeros for all quantities
/// that would be multiplied by s_a (which also vanishes at collision).
///
/// For ν = 1/2 and ν = 3/2 where t and/or dt_dr diverge at r = 0, the
/// collision entries are safe because D₁ and D₂ derivatives at coincident
/// centers vanish via s_a = 0.
///
/// Every value is multiplied by `exp(decay)`; see [`nearest_decay`]. With a `decay` other than
/// zero, `r` must be positive.
pub(crate) fn matern_aniso_extended_radial_scalars(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
    decay: f64,
) -> Result<(f64, f64, f64, f64, f64), BasisError> {
    if !r.is_finite() || r < 0.0 {
        crate::bail_invalid_basis!(
            "Matérn extended radial scalar distance must be finite and non-negative"
        );
    }
    validate_matern_length_scale(length_scale)?;

    match nu {
        // ----------------------------------------------------------------
        // ν = 1/2:  φ = exp(-a), a = r / ℓ, s = 1/ℓ
        //   q = -s·E/r  (diverges at r=0)
        //   t = (s²E - q) / r²  (diverges at r=0)
        //   At r=0 all products with s_a vanish, so return 0 for dt_dr, d2t_dr2.
        // ----------------------------------------------------------------
        MaternNu::Half => {
            let s = 1.0 / length_scale;
            let a = s * r;
            let e = (decay - a).exp();
            let phi = e;
            if r == 0.0 {
                // Center collision. φ(r) = exp(−s r) has a cusp at r = 0, so
                // the radial scalars q = φ'/r and t = (φ'' − q)/r² diverge.
                // But every consumer multiplies them by displacement factors
                // that vanish identically at a coincident center:
                //   * the design-matrix η-derivatives are q·s_a and t·s_a·s_b
                //     (true value 0 — φ ≡ 1 there, independent of length scale);
                //   * the operator-collocation gradient row is q·h_b (h_b = 0);
                //   * the only term not pre-multiplied by a vanishing factor is
                //     the D₂ operator diagonal q·w_b, which the *value* path
                //     defines via the same convention — `phi_r_over_r = 0` for
                //     ν = 1/2 in 1D (the 1D Laplacian Δφ = φ'' carries no φ'/r
                //     term; see the base assembly below), and bails for d ≥ 2
                //     (already rejected at term construction).
                // Returning the convention-consistent zeros keeps the analytic
                // κ-gradient in lockstep with its own value surface — mirroring
                // the ν = 3/2 branch — rather than hard-erroring on a quantity
                // that is multiplied away.
                return Ok((phi, 0.0, 0.0, 0.0, 0.0));
            }
            let q = -s * e / r;
            let phi_rr = s * s * e;
            let t = (phi_rr - q) / (r * r);
            // t' from: t = f/r² where f = φ'' - q.
            //   f'  = φ''' - q' = -s³E - t·r   (since q' = t·r)
            //   t'  = (f' - 2t·r) / r²  = (-s³E - 3t·r) / r²
            let dt_dr = (-s * s * s * e - 3.0 * t * r) / (r * r);
            // t'' from: t' = g/r² where g = -s³E - 3tr.
            //   g' = s⁴E - 3(t'r + t)
            //   t'' = (g' - 2t'r) / r² = (s⁴E - 3t'r - 3t - 2t'r) / r²
            //        = (s⁴E - 5t'r - 3t) / r²
            let d2t_dr2 = (s.powi(4) * e - 5.0 * dt_dr * r - 3.0 * t) / (r * r);
            Ok((phi, q, t, dt_dr, d2t_dr2))
        }
        // ----------------------------------------------------------------
        // ν = 3/2:  φ = (1 + a)E, a = √3·r/ℓ, s = √3/ℓ
        //   q  = -s²E         (finite at r=0)
        //   t  = s³E/r        (diverges at r=0)
        //   dt/dr = s³E(-sr - 1)/r²  (diverges at r=0)
        //   At r=0, s_a = 0 so all products vanish.
        // ----------------------------------------------------------------
        MaternNu::ThreeHalves => {
            let s = 3.0_f64.sqrt() / length_scale;
            let a = s * r;
            let e = (decay - a).exp();
            let phi = (1.0 + a) * e;
            let q = -s * s * e;
            if r == 0.0 {
                return Ok((phi, q, 0.0, 0.0, 0.0));
            }
            let t = s * s * s * e / r;
            // dt/dr: d/dr [s³ E / r] = s³ [-s E r - E] / r² = -s³ E (sr + 1) / r²
            let dt_dr = -s * s * s * e * (a + 1.0) / (r * r);
            // d²t/dr²: d/dr [-s³ E (a+1) / r²]
            //   = -s³ [(-s E)(a+1)r² + s E r² - 2r E(a+1)] / r⁴ ... expand
            // Let g(r) = -s³ E (a+1) / r²
            // g'(r) = -s³ [E'(a+1) + E·s] / r² + 2s³ E(a+1) / r³
            //       = -s³ [-sE(a+1) + sE] / r² + 2s³ E(a+1) / r³
            //       = -s³ · sE[-a-1+1] / r² + 2s³ E(a+1) / r³
            //       = s⁴ a E / r² + 2s³ E(a+1) / r³
            //       = s³ E [s a r + 2(a+1)] / r³
            let d2t_dr2 = s * s * s * e * (s * a * r + 2.0 * (a + 1.0)) / (r * r * r);
            Ok((phi, q, t, dt_dr, d2t_dr2))
        }
        // ----------------------------------------------------------------
        // ν = 5/2:  φ = (1 + a + a²/3)E, a = √5·r/ℓ, s = √5/ℓ
        //   q = -(s²/3)(a+1)E
        //   t = (s⁴/3)E
        //   dt/dr = -(s⁵/3)E
        //   d²t/dr² = (s⁶/3)E
        // ----------------------------------------------------------------
        MaternNu::FiveHalves => {
            let s = 5.0_f64.sqrt() / length_scale;
            let a = s * r;
            let e = (decay - a).exp();
            let phi = (1.0 + a + (a * a) / 3.0) * e;
            let q = -(s * s / 3.0) * (a + 1.0) * e;
            let t = (s * s * s * s / 3.0) * e;
            let dt_dr = -(s * s * s * s * s / 3.0) * e;
            let d2t_dr2 = (s.powi(6) / 3.0) * e;
            Ok((phi, q, t, dt_dr, d2t_dr2))
        }
        // ----------------------------------------------------------------
        // ν = 7/2:  φ = (1 + a + (2/5)a² + (1/15)a³)E
        //   q = -(s²/15)(a² + 3a + 3)E
        //   t = (s⁴/15)(a + 1)E
        //   dt/dr = -(s⁵/15)aE
        //   d²t/dr² = (s⁶/15)(a - 1)E
        // ----------------------------------------------------------------
        MaternNu::SevenHalves => {
            let s = 7.0_f64.sqrt() / length_scale;
            let a = s * r;
            let e = (decay - a).exp();
            let phi = (1.0 + a + (2.0 / 5.0) * a * a + (1.0 / 15.0) * a * a * a) * e;
            let q = -(s * s / 15.0) * (a * a + 3.0 * a + 3.0) * e;
            let t = (s * s * s * s / 15.0) * (a + 1.0) * e;
            let dt_dr = -(s.powi(5) / 15.0) * a * e;
            let d2t_dr2 = (s.powi(6) / 15.0) * (a - 1.0) * e;
            Ok((phi, q, t, dt_dr, d2t_dr2))
        }
        // ----------------------------------------------------------------
        // ν = 9/2:  φ = (1 + a + (3/7)a² + (2/21)a³ + (1/105)a⁴)E
        //   q = -(s²/105)(a³ + 6a² + 15a + 15)E
        //   t = (s⁴/105)(a² + 3a + 3)E
        //   dt/dr = -(s⁵/105)a(a + 1)E
        //   d²t/dr² = (s⁶/105)(a² - a - 1)E
        // ----------------------------------------------------------------
        MaternNu::NineHalves => {
            let s = 9.0_f64.sqrt() / length_scale;
            let a = s * r;
            let e = (decay - a).exp();
            let phi = (1.0
                + a
                + (3.0 / 7.0) * a * a
                + (2.0 / 21.0) * a * a * a
                + (1.0 / 105.0) * a * a * a * a)
                * e;
            let q = -(s * s / 105.0) * (a * a * a + 6.0 * a * a + 15.0 * a + 15.0) * e;
            let t = (s * s * s * s / 105.0) * (a * a + 3.0 * a + 3.0) * e;
            let dt_dr = -(s.powi(5) / 105.0) * a * (a + 1.0) * e;
            let d2t_dr2 = (s.powi(6) / 105.0) * (a * a - a - 1.0) * e;
            Ok((phi, q, t, dt_dr, d2t_dr2))
        }
    }
}

/// `d³t/dr³` of the third-order scalar `t` of
/// [`matern_aniso_extended_radial_scalars`], for a kernel that admits the
/// third-order operator, else `None`. The second η-derivative of the
/// third-order tensor's `t'/r` factor needs it. It is multiplied by `exp(decay)` as well.
///
/// With `a = s r`, `t = s⁴ e^{−a} T(a)`, and `d/dr [s^m e^{−a} P(a)] =
/// s^{m+1} e^{−a} (P' − P)(a)`, so `t''' = s⁷ e^{−a} ((D − 1)³ T)(a)`:
///   ν = 5/2: T = 1/3,               (D − 1)³T = −1/3;
///   ν = 7/2: T = (a + 1)/15,        (D − 1)³T = (2 − a)/15;
///   ν = 9/2: T = (a² + 3a + 3)/105, (D − 1)³T = a(3 − a)/105.
pub(crate) fn matern_third_order_t_rrr(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
    decay: f64,
) -> Option<f64> {
    // Coefficients of (D − 1)³T in powers of `a`.
    let (s, [c0, c1, c2]) = match nu {
        MaternNu::Half | MaternNu::ThreeHalves => return None,
        MaternNu::FiveHalves => (5.0_f64.sqrt() / length_scale, [-1.0 / 3.0, 0.0, 0.0]),
        MaternNu::SevenHalves => (7.0_f64.sqrt() / length_scale, [2.0 / 15.0, -1.0 / 15.0, 0.0]),
        MaternNu::NineHalves => (3.0 / length_scale, [0.0, 3.0 / 105.0, -1.0 / 105.0]),
    };
    let a = s * r;
    Some(s.powi(7) * (decay - a).exp() * (c0 + a * (c1 + a * c2)))
}

#[inline(always)]
pub(crate) fn hessian_operator_entry(
    q: f64,
    t: f64,
    h_b: f64,
    h_c: f64,
    w_b: f64,
    w_c: f64,
    axis_b: usize,
    axis_c: usize,
) -> f64 {
    let diagonal = if axis_b == axis_c { w_b * q } else { 0.0 };
    diagonal + (w_b * h_b) * (w_c * h_c) * t
}

/// The distance between two centers in the metric the collocation operators use.
pub(crate) fn center_distance(
    centers: ArrayView2<'_, f64>,
    k: usize,
    j: usize,
    aniso_log_scales: Option<&[f64]>,
) -> f64 {
    let Some(eta) = aniso_log_scales else {
        return euclidean_distance_rows(centers, k, centers, j);
    };
    let row = |index: usize| {
        let row = centers.row(index).to_slice();
        row.expect("centers is standard-layout, so every row is contiguous")
    };
    aniso_distance(row(k), row(j), eta)
}

/// `√(2ν)·r/ℓ` at the smallest positive distance `r` between two centers: the exponent that the
/// tension and the third-order operator leave out.
///
/// Neither operator has an entry at a coincidence, so all their entries decay at least like
/// `exp(−√(2ν)·r/ℓ)`. Beyond an exponent of 708 that factor loses digits in `f64`, and beyond 745
/// it is zero, although the penalty `S/‖S‖_F` does not depend on it. The two operators are
/// therefore built without it, at every length scale. Mass and stiffness have an entry of ordinary
/// size at a coincidence and need nothing.
pub(crate) fn nearest_decay(
    centers: ArrayView2<'_, f64>,
    aniso_log_scales: Option<&[f64]>,
    length_scale: f64,
    nu: MaternNu,
) -> f64 {
    let p = centers.nrows();
    let nearest = (0..p)
        .into_par_iter()
        .map(|k| {
            (k + 1..p)
                .map(|j| center_distance(centers, k, j, aniso_log_scales))
                .filter(|&r| r > 0.0)
                .fold(f64::INFINITY, f64::min)
        })
        .reduce(|| f64::INFINITY, f64::min);
    if nearest.is_finite() {
        (2.0 * nu.half_integer_value()).sqrt() / length_scale * nearest
    } else {
        0.0
    }
}

/// Pass over the collocated third-derivative operator of a radial kernel, for each of the `N`
/// pairs `(t, t')` that `radial` returns for a collocation point and a distance. `visit` gets
/// one block of collocation points at a time, its `N` operators side by side.
///
/// Here `t = q'(r)/r` with `q = φ'(r)/r`. Under the metric `w`, `r² = Σ w_a h_a²` and
/// `∂r/∂x_a = w_a h_a / r`, so with `g = w∘h` the third derivative of `φ(r)` is
///   `T_abc = t·(δ_ab w_a g_c + δ_ac w_a g_b + δ_bc w_b g_a) + (t'/r)·g_a g_b g_c`.
/// A constant linear change of variables keeps every derivative order and only rescales it, so
/// the operator exists wherever the isotropic one does. Every term carries its displacement, so
/// a coincident center contributes 0.
///
/// The operator has `C(d+2, 3)` rows per point ([`third_order_symmetric_rows`]). A block has
/// about as many rows as there are centers, so a pass holds `O(p²)` numbers in any dimension.
pub(crate) fn third_order_operator_blocks<const N: usize>(
    centers: ArrayView2<'_, f64>,
    aniso_log_scales: Option<&[f64]>,
    radial: impl Fn(usize, f64) -> Result<[(f64, f64); N], BasisError> + Sync,
    mut visit: impl FnMut(Array2<f64>),
) -> Result<(), BasisError> {
    let (p, d) = centers.dim();
    let rows = third_order_symmetric_rows(d);
    let weights = aniso_log_scales.map_or_else(|| vec![1.0; d], centered_aniso_metric_weights);
    let block_points = p.div_ceil(rows.len()).max(1);
    for start in (0..p).step_by(block_points) {
        let points = block_points.min(p - start);
        let mut block = Array2::<f64>::zeros((points * rows.len(), N * p));
        block
            .axis_chunks_iter_mut(Axis(0), rows.len())
            .into_par_iter()
            .enumerate()
            .try_for_each(|(point, mut operator)| -> Result<(), BasisError> {
                let k = start + point;
                for j in 0..p {
                    let r = center_distance(centers, k, j, aniso_log_scales);
                    if r <= 0.0 {
                        continue;
                    }
                    let scalars = radial(k, r)?;
                    let h: Vec<f64> =
                        (0..d).map(|axis| centers[[k, axis]] - centers[[j, axis]]).collect();
                    for (row, (axes, multiplicity)) in rows.iter().enumerate() {
                        let entry = ThirdOrderMetricEntry::new(*axes, &h, &weights);
                        let linear = multiplicity * entry.kronecker_sum(None, None);
                        let cubic = multiplicity * (entry.cubic / r);
                        for (side, (t, t_r)) in scalars.iter().enumerate() {
                            operator[[row, side * p + j]] = t * linear + t_r * cubic;
                        }
                    }
                }
                Ok(())
            })?;
        visit(block);
    }
    Ok(())
}

/// The energy factor of a Matérn kernel's third-order operator `D₃` in the coefficient chart of
/// the other collocation operators: the triangular `R` with `RᵀR = (D₃Z)ᵀ(D₃Z)`, for `D₃` times
/// `exp(decay)` ([`nearest_decay`]).
///
/// The transform `Z` acts on the operator, before anything is squared. `Zᵀ(D₃ᵀD₃)Z` formed
/// from the Gram is a difference of its entries wherever `Z` removes most of the operator, as at
/// a long length scale. Its rounding then exceeds its own small eigenvalues, and the penalty
/// was refused as indefinite.
pub(crate) fn matern_third_order_operator(
    centers: ArrayView2<'_, f64>,
    row_scales: &[f64],
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    z_opt: Option<ArrayView2<'_, f64>>,
    aniso_log_scales: Option<&[f64]>,
    decay: f64,
) -> Result<Array2<f64>, BasisError> {
    let kernel_cols = z_opt.map_or(centers.nrows(), |z| z.ncols());
    let mut factor = Array2::<f64>::zeros((0, kernel_cols));
    let radial = |k: usize, r: f64| -> Result<[(f64, f64); 1], BasisError> {
        let (_, _, t, t_r, _) = matern_aniso_extended_radial_scalars(r, length_scale, nu, decay)?;
        Ok([(row_scales[k] * t, row_scales[k] * t_r)])
    };
    third_order_operator_blocks(centers, aniso_log_scales, radial, |block| {
        let block = match z_opt {
            Some(z) => fast_ab(&block, &z),
            None => block,
        };
        let kept = factor.nrows();
        let mut stacked = Array2::<f64>::zeros((kept + block.nrows(), kernel_cols).f());
        stacked.slice_mut(s![..kept, ..]).assign(&factor);
        stacked.slice_mut(s![kept.., ..]).assign(&block);
        factor = householder_r(stacked);
    })?;
    if factor.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_basis!(
            "non-finite Matérn third-order collocation operator entry (nu={nu:?})"
        );
    }
    let mut padded =
        Array2::<f64>::zeros((factor.nrows(), kernel_cols + usize::from(include_intercept)));
    padded.slice_mut(s![.., ..kernel_cols]).assign(&factor);
    Ok(padded)
}

/// The rows of a symmetric third-order tensor in `d` axes: each index triple
/// `a ≤ b ≤ c` once, weighted by the square root of its permutation count, so
/// the Gram of the compressed rows equals the full `Σ_abc` contraction with
/// `C(d+2, 3)` rows per point instead of `d³`.
pub(crate) fn third_order_symmetric_rows(d: usize) -> Vec<([usize; 3], f64)> {
    let mut rows = Vec::new();
    for a in 0..d {
        for b in a..d {
            for c in b..d {
                let permutations: f64 = if a == c {
                    1.0
                } else if a == b || b == c {
                    3.0
                } else {
                    6.0
                };
                rows.push(([a, b, c], permutations.sqrt()));
            }
        }
    }
    rows
}

/// One entry `T_abc` of the metric third-derivative tensor
/// ([`third_order_operator_blocks`]) at displacement `h`, with its η-derivatives.
///
/// Each monomial of `T_abc` is a product of axis weights and displacements
/// whose weights carry `e^{2η}` factors: `δ_ab w_a g_c` scales as
/// `e^{2η_a + 2η_c}`, and `g_a g_b g_c` as `e^{2η_a + 2η_b + 2η_c}`. So
/// `∂/∂η_e` multiplies a monomial by twice the number of its exponent axes equal
/// to `e`. The radial factors move through `r`, with `∂r/∂η_e = s_e/r` and
/// `s_e = w_e h_e²`, the convention the mass, tension and stiffness η-rows use.
struct ThirdOrderMetricEntry {
    /// The three Kronecker monomials, each with its two exponent axes.
    kronecker: [(f64, [usize; 2]); 3],
    cubic: f64,
    axes: [usize; 3],
}

impl ThirdOrderMetricEntry {
    fn new(axes: [usize; 3], h: &[f64], weights: &[f64]) -> Self {
        let [a, b, c] = axes;
        let g = |axis: usize| weights[axis] * h[axis];
        let monomial = |equal: bool, weight_axis: usize, g_axis: usize| {
            if equal {
                weights[weight_axis] * g(g_axis)
            } else {
                0.0
            }
        };
        Self {
            kronecker: [
                (monomial(a == b, a, c), [a, c]),
                (monomial(a == c, a, b), [a, b]),
                (monomial(b == c, b, a), [b, a]),
            ],
            cubic: g(a) * g(b) * g(c),
            axes,
        }
    }

    /// `Σ` over the Kronecker monomials of `m(e)·m(f)·monomial`, where `m(axis)`
    /// is twice the count of the monomial's exponent axes equal to it and
    /// `m(None) = 1`.
    fn kronecker_sum(&self, e: Option<usize>, f: Option<usize>) -> f64 {
        self.kronecker
            .iter()
            .map(|(value, exponent_axes)| {
                exponent_multiplier(exponent_axes, e) * exponent_multiplier(exponent_axes, f) * value
            })
            .sum()
    }

    fn cubic_term(&self, e: Option<usize>, f: Option<usize>) -> f64 {
        exponent_multiplier(&self.axes, e) * exponent_multiplier(&self.axes, f) * self.cubic
    }
}

fn exponent_multiplier(exponent_axes: &[usize], axis: Option<usize>) -> f64 {
    match axis {
        None => 1.0,
        Some(axis) => 2.0 * exponent_axes.iter().filter(|&&exponent| exponent == axis).count() as f64,
    }
}

/// The radial factors of [`ThirdOrderMetricEntry`] at one metric distance:
/// `t` and `σ = t'/r`, and the radial derivatives the η-chain rule needs.
struct ThirdOrderMetricRadial {
    r: f64,
    t: f64,
    t_r: f64,
    t_rr: f64,
    sigma: f64,
    sigma_r: f64,
    sigma_rr: f64,
}

impl ThirdOrderMetricRadial {
    fn new(r: f64, t: f64, t_r: f64, t_rr: f64, t_rrr: f64) -> Self {
        let (sigma, sigma_r, sigma_rr) = if r > 0.0 {
            (
                t_r / r,
                (t_rr * r - t_r) / (r * r),
                (t_rrr * r * r - 2.0 * t_rr * r + 2.0 * t_r) / (r * r * r),
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        Self {
            r,
            t,
            t_r,
            t_rr,
            sigma,
            sigma_r,
            sigma_rr,
        }
    }

    /// `∂f/∂η_e` of a radial `f` with radial derivative `f_r`.
    fn first(&self, f_r: f64, s: &[f64], e: usize) -> f64 {
        f_r * s[e] / self.r
    }

    /// `∂²f/∂η_e∂η_f = (f_rr r − f_r) s_e s_f / r³ + 2 δ_ef f_r s_e / r`.
    fn second(&self, f_r: f64, f_rr: f64, s: &[f64], e: usize, f: usize) -> f64 {
        let r = self.r;
        let diagonal = if e == f { 2.0 * f_r * s[e] / r } else { 0.0 };
        (f_rr * r - f_r) * s[e] * s[f] / (r * r * r) + diagonal
    }

    fn value_of(&self, entry: &ThirdOrderMetricEntry) -> f64 {
        if self.r <= 0.0 {
            return 0.0;
        }
        self.t * entry.kronecker_sum(None, None) + self.sigma * entry.cubic_term(None, None)
    }

    fn eta_first_of(&self, entry: &ThirdOrderMetricEntry, s: &[f64], e: usize) -> f64 {
        if self.r <= 0.0 {
            return 0.0;
        }
        let t_e = self.first(self.t_r, s, e);
        let sigma_e = self.first(self.sigma_r, s, e);
        t_e * entry.kronecker_sum(None, None)
            + self.t * entry.kronecker_sum(Some(e), None)
            + sigma_e * entry.cubic_term(None, None)
            + self.sigma * entry.cubic_term(Some(e), None)
    }

    fn eta_second_of(&self, entry: &ThirdOrderMetricEntry, s: &[f64], e: usize, f: usize) -> f64 {
        if self.r <= 0.0 {
            return 0.0;
        }
        let t_e = self.first(self.t_r, s, e);
        let t_f = self.first(self.t_r, s, f);
        let t_ef = self.second(self.t_r, self.t_rr, s, e, f);
        let sigma_e = self.first(self.sigma_r, s, e);
        let sigma_f = self.first(self.sigma_r, s, f);
        let sigma_ef = self.second(self.sigma_r, self.sigma_rr, s, e, f);
        t_ef * entry.kronecker_sum(None, None)
            + t_e * entry.kronecker_sum(Some(f), None)
            + t_f * entry.kronecker_sum(Some(e), None)
            + self.t * entry.kronecker_sum(Some(e), Some(f))
            + sigma_ef * entry.cubic_term(None, None)
            + sigma_e * entry.cubic_term(Some(f), None)
            + sigma_f * entry.cubic_term(Some(e), None)
            + self.sigma * entry.cubic_term(Some(e), Some(f))
    }
}

#[inline(always)]
pub(crate) fn hessian_operator_eta_entry(
    q: f64,
    t: f64,
    t_r: f64,
    r: f64,
    s_a: f64,
    h_b: f64,
    h_c: f64,
    w_b: f64,
    w_c: f64,
    axis_a: usize,
    axis_b: usize,
    axis_c: usize,
) -> f64 {
    let a_is_b = usize::from(axis_a == axis_b) as f64;
    let a_is_c = usize::from(axis_a == axis_c) as f64;
    let q_a = t * s_a;
    let t_a = if r > 0.0 { t_r * s_a / r } else { 0.0 };
    let diagonal = if axis_b == axis_c {
        w_b * (2.0 * a_is_b * q + q_a)
    } else {
        0.0
    };
    let mixed_multiplier = 2.0 * a_is_b + 2.0 * a_is_c;
    diagonal + (w_b * h_b) * (w_c * h_c) * (mixed_multiplier * t + t_a)
}

#[inline(always)]
pub(crate) fn hessian_operator_eta2_entry(
    q: f64,
    t: f64,
    t_r: f64,
    t_rr: f64,
    r: f64,
    s_a: f64,
    h_b: f64,
    h_c: f64,
    w_b: f64,
    w_c: f64,
    axis_a: usize,
    axis_b: usize,
    axis_c: usize,
) -> f64 {
    let a_is_b = usize::from(axis_a == axis_b) as f64;
    let a_is_c = usize::from(axis_a == axis_c) as f64;
    let q_a = t * s_a;
    let q_aa = if r > 0.0 {
        t_r * s_a * s_a / r + 2.0 * t * s_a
    } else {
        0.0
    };
    let t_a = if r > 0.0 { t_r * s_a / r } else { 0.0 };
    let t_aa = if r > 0.0 {
        ((t_rr * r - t_r) / (r * r * r)) * s_a * s_a + 2.0 * t_r * s_a / r
    } else {
        0.0
    };
    let diagonal = if axis_b == axis_c {
        w_b * (4.0 * a_is_b * q + 4.0 * a_is_b * q_a + q_aa)
    } else {
        0.0
    };
    let mixed_multiplier = 2.0 * a_is_b + 2.0 * a_is_c;
    diagonal
        + (w_b * h_b)
            * (w_c * h_c)
            * (mixed_multiplier * mixed_multiplier * t + 2.0 * mixed_multiplier * t_a + t_aa)
}

#[inline(always)]
pub(crate) fn hessian_operator_eta_cross_entry(
    t: f64,
    t_r: f64,
    t_rr: f64,
    r: f64,
    s_i: f64,
    s_j: f64,
    h_b: f64,
    h_c: f64,
    w_b: f64,
    w_c: f64,
    axis_i: usize,
    axis_j: usize,
    axis_b: usize,
    axis_c: usize,
) -> f64 {
    assert_ne!(axis_i, axis_j);
    let i_is_b = usize::from(axis_i == axis_b) as f64;
    let i_is_c = usize::from(axis_i == axis_c) as f64;
    let j_is_b = usize::from(axis_j == axis_b) as f64;
    let j_is_c = usize::from(axis_j == axis_c) as f64;
    let q_i = t * s_i;
    let q_j = t * s_j;
    let q_ij = if r > 0.0 { t_r * s_i * s_j / r } else { 0.0 };
    let t_i = if r > 0.0 { t_r * s_i / r } else { 0.0 };
    let t_j = if r > 0.0 { t_r * s_j / r } else { 0.0 };
    let t_ij = if r > 0.0 {
        ((t_rr * r - t_r) / (r * r * r)) * s_i * s_j
    } else {
        0.0
    };
    let diagonal = if axis_b == axis_c {
        w_b * (2.0 * i_is_b * q_j + 2.0 * j_is_b * q_i + q_ij)
    } else {
        0.0
    };
    let m_i = 2.0 * i_is_b + 2.0 * i_is_c;
    let m_j = 2.0 * j_is_b + 2.0 * j_is_c;
    diagonal + (w_b * h_b) * (w_c * h_c) * (m_i * m_j * t + m_i * t_j + m_j * t_i + t_ij)
}

/// Build exact per-axis η_a derivatives of operator penalty matrices for
/// anisotropic Matérn terms.
///
/// Instead of the fractional approximation `dS_op/dη_a ≈ f_a · dS_op/dψ`,
/// this computes exact first and second η_a derivatives of each operator
/// collocation matrix (D₀, D₁, D₂) and assembles the Gram product-rule
/// derivatives:
///   S_{m,a}  = D_{m,a}ᵀ D_m + D_mᵀ D_{m,a}
///   S_{m,aa} = D_{m,aa}ᵀ D_m + 2 D_{m,a}ᵀ D_{m,a} + D_mᵀ D_{m,aa}
///
/// ## Per-axis derivative formulas (y-space operators)
///
/// With r = √(Σ exp(2η_a) h_a²) and s_a = exp(2η_a) h_a²:
///
/// **D₀[k,j] = φ(r):**
///   ∂φ/∂η_a = q · s_a
///   ∂²φ/∂η_a² = t · s_a² + 2q · s_a
///
/// **D₁[(k,b),j] = q(r) · h_b** (y-space gradient):
///   ∂D₁/∂η_a = t · s_a · h_b
///   ∂²D₁/∂η_a² = (dt/dr · s_a²/r + 2t · s_a) · h_b
///
/// **D₂[k,j] = φ''(r) + (d-1)·q(r)** (y-space Laplacian):
///   ∂D₂/∂η_a = [(d+2)·t + dt/dr · r] · s_a
///   ∂²D₂/∂η_a² = [(d+3)·dt/dr/r + d²t/dr²] · s_a² + 2·[(d+2)·t + dt/dr·r] · s_a
pub(crate) struct MaternCrossPenaltyContext {
    pub(crate) centers: Array2<f64>,
    pub(crate) aniso_log_scales: Vec<f64>,
    pub(crate) length_scale: f64,
    pub(crate) nu: MaternNu,
    pub(crate) coefficient_gauge: Option<gam_problem::Gauge>,
    pub(crate) active_penalties: Vec<ActivePenalty>,
    /// Mass, tension, stiffness and, when the kernel carries it, the third order.
    pub(crate) operators: Vec<MaternCrossOperator>,
    /// The third-order operator's symmetric rows ([`third_order_symmetric_rows`]); empty for
    /// a kernel without it.
    pub(crate) third_rows: Vec<([usize; 3], f64)>,
    /// What the tension and the third-order operator leave out ([`nearest_decay`]).
    pub(crate) decay: f64,
}

/// One penalty operator `D` with its η-rows, and its raw Gram `S = DᵀD` with the Gram's
/// first derivatives. All carry the same power of two ([`operator_chart_scale`]), which the
/// derivatives of `S/‖S‖_F` do not depend on.
pub(crate) struct MaternCrossOperator {
    chart: f64,
    d: Array2<f64>,
    d_eta: Vec<Array2<f64>>,
    s: Array2<f64>,
    s_eta: Vec<Array2<f64>>,
}

impl MaternCrossOperator {
    /// `∂²(S/‖S‖_F)/∂η_a∂η_b` from the operator's own cross derivative.
    fn cross_derivative(&self, a: usize, b: usize, d_cross: Array2<f64>) -> Array2<f64> {
        normalize_penalty_cross_psi_derivative(
            &self.s,
            &self.s_eta[a],
            &self.s_eta[b],
            &gram_cross_psi_derivative_from_operator(
                &self.d,
                &self.d_eta[a],
                &self.d_eta[b],
                &(d_cross * self.chart),
            ),
        )
    }
}

impl MaternCrossPenaltyContext {
    pub(crate) fn project_operator(&self, mat: &Array2<f64>, row_dim: usize) -> Array2<f64> {
        let kernel = if let Some(gauge) = self.coefficient_gauge.as_ref() {
            gauge.restrict_design(mat)
        } else {
            mat.clone()
        };
        let mut padded = Array2::<f64>::zeros((row_dim, self.operators[0].d.ncols()));
        padded.slice_mut(s![.., 0..kernel.ncols()]).assign(&kernel);
        padded
    }

    pub(crate) fn compute_pair(
        &self,
        axis_a: usize,
        axis_b: usize,
    ) -> Result<Vec<Array2<f64>>, BasisError> {
        let p = self.centers.nrows();
        let d = self.centers.ncols();
        let mut d0_cross_raw = Array2::<f64>::zeros((p, p));
        let mut d1_cross_raw = Array2::<f64>::zeros((p * d, p));
        let mut d2_cross_raw = Array2::<f64>::zeros((p * d * d, p));
        let n3 = self.third_rows.len();
        let mut d3_cross_raw = Array2::<f64>::zeros((p * n3, p));
        let metric_weights = centered_aniso_metric_weights(&self.aniso_log_scales);

        for k in 0..p {
            for j in 0..p {
                let ci: Vec<f64> = (0..d).map(|axis| self.centers[[k, axis]]).collect();
                let cj: Vec<f64> = (0..d).map(|axis| self.centers[[j, axis]]).collect();
                let (r, s_vec) = aniso_distance_and_components(&ci, &cj, &self.aniso_log_scales);
                let (_, _, t, dt_dr, d2t_dr2) =
                    matern_aniso_extended_radial_scalars(r, self.length_scale, self.nu, 0.0)?;
                // The tension and the third-order rows are zero at a coincidence.
                let (_, _, far_t, far_dt_dr, far_d2t_dr2) = if r > 0.0 {
                    matern_aniso_extended_radial_scalars(r, self.length_scale, self.nu, self.decay)?
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                };
                if n3 > 0 && r > 0.0 {
                    let t_rrr = matern_third_order_t_rrr(r, self.length_scale, self.nu, self.decay)
                        .ok_or_else(|| {
                            BasisError::InvalidInput(format!(
                                "Matérn nu={:?} admits no third-order operator",
                                self.nu
                            ))
                        })?;
                    let radial =
                        ThirdOrderMetricRadial::new(r, far_t, far_dt_dr, far_d2t_dr2, t_rrr);
                    let h: Vec<f64> = (0..d).map(|axis| ci[axis] - cj[axis]).collect();
                    for (row, (axes, multiplicity)) in self.third_rows.iter().enumerate() {
                        let entry = ThirdOrderMetricEntry::new(*axes, &h, &metric_weights);
                        d3_cross_raw[[k * n3 + row, j]] =
                            multiplicity * radial.eta_second_of(&entry, &s_vec, axis_a, axis_b);
                    }
                }
                let s_a = s_vec[axis_a];
                let s_b = s_vec[axis_b];
                let sa_sb = s_a * s_b;

                d0_cross_raw[[k, j]] = t * sa_sb;
                for axis in 0..d {
                    let h_axis = ci[axis] - cj[axis];
                    let w_axis = metric_weights[axis];
                    let row = k * d + axis;
                    d1_cross_raw[[row, j]] = if r > 0.0 {
                        far_dt_dr * sa_sb / r * h_axis
                            + if axis == axis_a {
                                2.0 * far_t * s_b * h_axis
                            } else {
                                0.0
                            }
                            + if axis == axis_b {
                                2.0 * far_t * s_a * h_axis
                            } else {
                                0.0
                            }
                    } else {
                        0.0
                    } * w_axis;
                }
                for b in 0..d {
                    let h_b = ci[b] - cj[b];
                    let w_b = metric_weights[b];
                    for c in 0..d {
                        let h_c = ci[c] - cj[c];
                        let w_c = metric_weights[c];
                        let row = (k * d + b) * d + c;
                        d2_cross_raw[[row, j]] = hessian_operator_eta_cross_entry(
                            t, dt_dr, d2t_dr2, r, s_a, s_b, h_b, h_c, w_b, w_c, axis_a, axis_b, b,
                            c,
                        );
                    }
                }
            }
        }

        let raw = [
            (d0_cross_raw, p),
            (d1_cross_raw, p * d),
            (d2_cross_raw, p * d * d),
            (d3_cross_raw, p * n3),
        ];
        let crosses: Vec<Array2<f64>> = self
            .operators
            .iter()
            .zip(&raw)
            .map(|(operator, (d_cross, rows))| {
                operator.cross_derivative(axis_a, axis_b, self.project_operator(d_cross, *rows))
            })
            .collect();

        active_operator_penalty_derivatives(&self.active_penalties, &crosses, "Matérn-aniso-cross")
    }
}

pub(crate) fn build_matern_operator_penalty_aniso_derivatives(
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    z_opt: Option<&Array2<f64>>,
    eta: &[f64],
) -> Result<
    (
        Vec<(Vec<Array2<f64>>, Vec<Array2<f64>>)>,
        Vec<(usize, usize)>,
        AnisoPenaltyCrossProvider,
    ),
    BasisError,
> {
    let p = centers.nrows();
    let d = centers.ncols();
    let dim = eta.len();
    assert_eq!(dim, d);

    // Per-axis: build raw D0, D1, full-Hessian D2 and, for a kernel that admits
    // it, the third-derivative D3, plus their eta_a first/second derivatives.
    let mut d0_raw = Array2::<f64>::zeros((p, p));
    let mut d1_raw = Array2::<f64>::zeros((p * d, p));
    let mut d2_raw = Array2::<f64>::zeros((p * d * d, p));
    let mut d0_raw_eta: Vec<Array2<f64>> = (0..dim).map(|_| Array2::zeros((p, p))).collect();
    let mut d1_raw_eta: Vec<Array2<f64>> = (0..dim).map(|_| Array2::zeros((p * d, p))).collect();
    let mut d2_raw_eta: Vec<Array2<f64>> =
        (0..dim).map(|_| Array2::zeros((p * d * d, p))).collect();
    let mut d0_raw_eta2: Vec<Array2<f64>> = (0..dim).map(|_| Array2::zeros((p, p))).collect();
    let mut d1_raw_eta2: Vec<Array2<f64>> = (0..dim).map(|_| Array2::zeros((p * d, p))).collect();
    let mut d2_raw_eta2: Vec<Array2<f64>> =
        (0..dim).map(|_| Array2::zeros((p * d * d, p))).collect();
    let num_cross = dim * (dim - 1) / 2;
    let mut cross_pairs: Vec<(usize, usize)> = Vec::with_capacity(num_cross);
    for a in 0..dim {
        for b in (a + 1)..dim {
            cross_pairs.push((a, b));
        }
    }
    let metric_weights = centered_aniso_metric_weights(eta);
    let decay = nearest_decay(centers, Some(eta), length_scale, nu);
    // The third-order operator's rows, compressed over the symmetric index
    // triples, under the same (ν, d) gate as the forward collocation builder, so
    // both carry the block at every η. Empty for a kernel without it.
    let third_rows: Vec<([usize; 3], f64)> = if nu.admits_third_order_operator() && d > 0 {
        third_order_symmetric_rows(d)
    } else {
        Vec::new()
    };
    let n3 = third_rows.len();
    let mut d3_raw = Array2::<f64>::zeros((p * n3, p));
    let mut d3_raw_eta: Vec<Array2<f64>> =
        (0..dim).map(|_| Array2::zeros((p * n3, p))).collect();
    let mut d3_raw_eta2: Vec<Array2<f64>> =
        (0..dim).map(|_| Array2::zeros((p * n3, p))).collect();

    struct CenterRowAccumulator {
        pub(crate) k: usize,
        pub(crate) d0: Array1<f64>,
        pub(crate) d1: Array2<f64>,
        pub(crate) d2: Array2<f64>,
        pub(crate) d3: Array2<f64>,
        pub(crate) d0_eta: Vec<Array1<f64>>,
        pub(crate) d1_eta: Vec<Array2<f64>>,
        pub(crate) d2_eta: Vec<Array2<f64>>,
        pub(crate) d3_eta: Vec<Array2<f64>>,
        pub(crate) d0_eta2: Vec<Array1<f64>>,
        pub(crate) d1_eta2: Vec<Array2<f64>>,
        pub(crate) d2_eta2: Vec<Array2<f64>>,
        pub(crate) d3_eta2: Vec<Array2<f64>>,
    }

    let row_accumulators: Vec<CenterRowAccumulator> = (0..p)
        .into_par_iter()
        .map(|k| -> Result<CenterRowAccumulator, BasisError> {
            let ci: Vec<f64> = (0..d).map(|a| centers[[k, a]]).collect();
            let mut d0 = Array1::<f64>::zeros(p);
            let mut d1 = Array2::<f64>::zeros((d, p));
            let mut d2 = Array2::<f64>::zeros((d * d, p));
            let mut d0_eta: Vec<Array1<f64>> = (0..dim).map(|_| Array1::zeros(p)).collect();
            let mut d1_eta: Vec<Array2<f64>> = (0..dim).map(|_| Array2::zeros((d, p))).collect();
            let mut d2_eta: Vec<Array2<f64>> =
                (0..dim).map(|_| Array2::zeros((d * d, p))).collect();
            let mut d0_eta2: Vec<Array1<f64>> = (0..dim).map(|_| Array1::zeros(p)).collect();
            let mut d1_eta2: Vec<Array2<f64>> = (0..dim).map(|_| Array2::zeros((d, p))).collect();
            let mut d2_eta2: Vec<Array2<f64>> =
                (0..dim).map(|_| Array2::zeros((d * d, p))).collect();
            let mut d3 = Array2::<f64>::zeros((n3, p));
            let mut d3_eta: Vec<Array2<f64>> = (0..dim).map(|_| Array2::zeros((n3, p))).collect();
            let mut d3_eta2: Vec<Array2<f64>> =
                (0..dim).map(|_| Array2::zeros((n3, p))).collect();

            for j in 0..p {
                let cj: Vec<f64> = (0..d).map(|a| centers[[j, a]]).collect();
                let (r, s_vec) = aniso_distance_and_components(&ci, &cj, eta);

                let (phi, q, t, dt_dr, d2t_dr2) =
                    matern_aniso_extended_radial_scalars(r, length_scale, nu, 0.0)?;
                // The tension and the third-order rows are zero at a coincidence.
                let (_, far_q, far_t, far_dt_dr, far_d2t_dr2) = if r > 0.0 {
                    matern_aniso_extended_radial_scalars(r, length_scale, nu, decay)?
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                };

                // --- D₃ (third derivatives, symmetric rows) and its η-rows ---
                if n3 > 0 && r > 0.0 {
                    let t_rrr = matern_third_order_t_rrr(r, length_scale, nu, decay).ok_or_else(|| {
                        BasisError::InvalidInput(format!(
                            "Matérn nu={nu:?} admits no third-order operator"
                        ))
                    })?;
                    let radial =
                        ThirdOrderMetricRadial::new(r, far_t, far_dt_dr, far_d2t_dr2, t_rrr);
                    let h: Vec<f64> = (0..d).map(|axis| ci[axis] - cj[axis]).collect();
                    for (row, (axes, multiplicity)) in third_rows.iter().enumerate() {
                        let entry = ThirdOrderMetricEntry::new(*axes, &h, &metric_weights);
                        d3[[row, j]] = multiplicity * radial.value_of(&entry);
                        for a in 0..dim {
                            d3_eta[a][[row, j]] =
                                multiplicity * radial.eta_first_of(&entry, &s_vec, a);
                            d3_eta2[a][[row, j]] =
                                multiplicity * radial.eta_second_of(&entry, &s_vec, a, a);
                        }
                    }
                }

                // --- D₀ ---
                d0[j] = phi;

                // --- D₁ (gradient) ---
                for axis in 0..d {
                    let h_b = ci[axis] - cj[axis];
                    let w_b = metric_weights[axis];
                    d1[[axis, j]] = far_q * w_b * h_b;
                }

                // --- D₂ (full Hessian, row layout point × axis × axis) ---
                for b in 0..d {
                    let h_b = ci[b] - cj[b];
                    let w_b = metric_weights[b];
                    for c in 0..d {
                        let h_c = ci[c] - cj[c];
                        let w_c = metric_weights[c];
                        let row = b * d + c;
                        d2[[row, j]] = hessian_operator_entry(q, t, h_b, h_c, w_b, w_c, b, c);
                    }
                }

                // --- Per-axis η_a derivatives ---
                for a in 0..dim {
                    let s_a = s_vec[a];

                    // ∂D₀/∂η_a = q · s_a
                    d0_eta[a][j] = q * s_a;
                    // ∂²D₀/∂η_a² = t · s_a² + 2q · s_a
                    d0_eta2[a][j] = t * s_a * s_a + 2.0 * q * s_a;

                    // ∂D₁/∂η_a: for each axis b, ∂(q · h_b)/∂η_a = (dq/dη_a) · h_b = t · s_a · h_b
                    for b in 0..d {
                        let h_b = ci[b] - cj[b];
                        let w_b = metric_weights[b];
                        d1_eta[a][[b, j]] = if a == b {
                            w_b * h_b * (far_t * s_a + 2.0 * far_q)
                        } else {
                            w_b * h_b * far_t * s_a
                        };
                        d1_eta2[a][[b, j]] = if a == b && r > 0.0 {
                            w_b * h_b
                                * (far_dt_dr * s_a * s_a / r + 6.0 * far_t * s_a + 4.0 * far_q)
                        } else if a == b {
                            0.0
                        } else if r > 0.0 {
                            w_b * h_b * (far_dt_dr * s_a * s_a / r + 2.0 * far_t * s_a)
                        } else {
                            0.0
                        };
                    }

                    for b in 0..d {
                        let h_b = ci[b] - cj[b];
                        let w_b = metric_weights[b];
                        for c in 0..d {
                            let h_c = ci[c] - cj[c];
                            let w_c = metric_weights[c];
                            let row = b * d + c;
                            d2_eta[a][[row, j]] = hessian_operator_eta_entry(
                                q, t, dt_dr, r, s_a, h_b, h_c, w_b, w_c, a, b, c,
                            );
                            d2_eta2[a][[row, j]] = hessian_operator_eta2_entry(
                                q, t, dt_dr, d2t_dr2, r, s_a, h_b, h_c, w_b, w_c, a, b, c,
                            );
                        }
                    }
                }
            }

            Ok(CenterRowAccumulator {
                k,
                d0,
                d1,
                d2,
                d3,
                d0_eta,
                d1_eta,
                d2_eta,
                d3_eta,
                d0_eta2,
                d1_eta2,
                d2_eta2,
                d3_eta2,
            })
        })
        .collect::<Result<Vec<_>, BasisError>>()?;

    for row in row_accumulators {
        let k = row.k;
        d0_raw.row_mut(k).assign(&row.d0);
        d1_raw.slice_mut(s![k * d..(k + 1) * d, ..]).assign(&row.d1);
        d2_raw
            .slice_mut(s![k * d * d..(k + 1) * d * d, ..])
            .assign(&row.d2);
        d3_raw
            .slice_mut(s![k * n3..(k + 1) * n3, ..])
            .assign(&row.d3);
        for a in 0..dim {
            d3_raw_eta[a]
                .slice_mut(s![k * n3..(k + 1) * n3, ..])
                .assign(&row.d3_eta[a]);
            d3_raw_eta2[a]
                .slice_mut(s![k * n3..(k + 1) * n3, ..])
                .assign(&row.d3_eta2[a]);
        }

        for a in 0..dim {
            d0_raw_eta[a].row_mut(k).assign(&row.d0_eta[a]);
            d1_raw_eta[a]
                .slice_mut(s![k * d..(k + 1) * d, ..])
                .assign(&row.d1_eta[a]);
            d2_raw_eta[a]
                .slice_mut(s![k * d * d..(k + 1) * d * d, ..])
                .assign(&row.d2_eta[a]);
            d0_raw_eta2[a].row_mut(k).assign(&row.d0_eta2[a]);
            d1_raw_eta2[a]
                .slice_mut(s![k * d..(k + 1) * d, ..])
                .assign(&row.d1_eta2[a]);
            d2_raw_eta2[a]
                .slice_mut(s![k * d * d..(k + 1) * d * d, ..])
                .assign(&row.d2_eta2[a]);
        }
    }

    // Project through the ψ-independent coefficient section. Gauge owns the
    // coordinate restriction; these raw operator derivatives are kernel math
    // evaluated before the same section is applied.
    let coefficient_gauge = z_opt.map(|z| gam_problem::Gauge::from_block_transforms(&[z.clone()]));
    let project = |mat: Array2<f64>| -> Array2<f64> {
        if let Some(gauge) = coefficient_gauge.as_ref() {
            gauge.restrict_design(&mat)
        } else {
            mat
        }
    };

    let kernel_cols = z_opt.map_or(p, |z| z.ncols());
    let pad = |raw: Array2<f64>, intercept: f64| -> Array2<f64> {
        let kernel = project(raw);
        let mut out =
            Array2::<f64>::zeros((kernel.nrows(), kernel_cols + usize::from(include_intercept)));
        out.slice_mut(s![.., 0..kernel_cols]).assign(&kernel);
        if include_intercept {
            out.column_mut(kernel_cols).fill(intercept);
        }
        out
    };

    let mut raw = vec![
        (PenaltySource::OperatorMass, 1.0, 0.0, d0_raw, d0_raw_eta, d0_raw_eta2),
        (PenaltySource::OperatorTension, 0.0, decay, d1_raw, d1_raw_eta, d1_raw_eta2),
        (PenaltySource::OperatorStiffness, 0.0, 0.0, d2_raw, d2_raw_eta, d2_raw_eta2),
    ];
    if n3 > 0 {
        raw.push((PenaltySource::OperatorThirdOrder, 0.0, decay, d3_raw, d3_raw_eta, d3_raw_eta2));
    }
    // Per operator, and in each per axis: the first and second derivatives of `S/‖S‖_F`.
    let mut derivatives: Vec<Vec<(Array2<f64>, Array2<f64>)>> = Vec::with_capacity(raw.len());
    let mut operators = Vec::with_capacity(raw.len());
    let mut candidates = Vec::with_capacity(raw.len());
    for (source, intercept, left_out, d_raw, d_raw_eta, d_raw_eta2) in raw {
        let d = pad(d_raw, intercept);
        candidates.push(collocation_operator_penalty_candidate(
            &d,
            source,
            left_out,
            "Matérn anisotropic operator penalty",
        )?);
        let chart = operator_chart_scale(d.iter().copied());
        let d = d * chart;
        // The raw Gram is the same for all axes.
        let s = symmetrize(&fast_ata(&d));
        let (mut d_eta, mut s_eta) = (Vec::with_capacity(dim), Vec::with_capacity(dim));
        let mut per_axis = Vec::with_capacity(dim);
        for (first_raw, second_raw) in d_raw_eta.into_iter().zip(d_raw_eta2) {
            let first = pad(first_raw, 0.0) * chart;
            let second = pad(second_raw, 0.0) * chart;
            let (_, s_first, s_second) = gram_and_psi_derivatives_from_operator(&d, &first, &second);
            let (_, normalized_first, normalized_second, _) =
                normalize_penaltywith_psi_derivatives(&s, &s_first, &s_second);
            per_axis.push((normalized_first, normalized_second));
            d_eta.push(first);
            s_eta.push(s_first);
        }
        derivatives.push(per_axis);
        operators.push(MaternCrossOperator {
            chart,
            d,
            d_eta,
            s,
            s_eta,
        });
    }
    let filtered = filter_penalty_candidates(candidates)?;

    let mut per_axis_results = Vec::with_capacity(dim);
    for a in 0..dim {
        let (first_blocks, second_blocks): (Vec<_>, Vec<_>) =
            derivatives.iter().map(|per_axis| per_axis[a].clone()).unzip();
        let pen_first =
            active_operator_penalty_derivatives(&filtered.active, &first_blocks, "Matérn-aniso")?;
        let pen_second =
            active_operator_penalty_derivatives(&filtered.active, &second_blocks, "Matérn-aniso")?;
        per_axis_results.push((pen_first, pen_second));
    }

    let cross_ctx = std::sync::Arc::new(MaternCrossPenaltyContext {
        centers: centers.to_owned(),
        aniso_log_scales: eta.to_vec(),
        length_scale,
        nu,
        coefficient_gauge,
        active_penalties: filtered.active,
        operators,
        third_rows,
        decay,
    });
    let cross_provider = AnisoPenaltyCrossProvider::new(move |a: usize, b: usize| {
        let (axis_a, axis_b) = if a < b { (a, b) } else { (b, a) };
        if axis_a == axis_b || axis_b >= cross_ctx.operators[0].d_eta.len() {
            return Ok(Vec::new());
        }
        cross_ctx.compute_pair(axis_a, axis_b)
    });

    Ok((per_axis_results, cross_pairs, cross_provider))
}

/// Build exact per-axis η_a derivatives of operator penalty matrices for
/// anisotropic hybrid Duchon terms.
///
/// Analogous to [`build_matern_operator_penalty_aniso_derivatives`] but for
/// the Duchon kernel. Uses `duchon_radial_jets` for the full radial jet
/// `(φ, q, t, t_r, t_rr)`.
///
/// The local y-space operator shape derivatives start from the same formulas as
/// Matérn, but the raw per-axis `psi_a` coordinates also inherit the Duchon
/// isotropic scaling law. After assembling the shape-only pieces, this routine
/// adds the exact raw-`psi` isotropic-share correction implied by
/// `phi(r; kappa) = kappa^delta H(kappa r)`.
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
    // normalization in `polyharmonic_block_jet4`. The hybrid case (κ>0) is the
    // partial-fraction sum; we route it through `duchon_radial_jets` so the
    // public triplet shares the same Taylor / collision tiering used by the
    // operator scalars (q, lap, t) in the penalty code.
    let triplet = match length_scale {
        None => {
            // Keep the block order in `f64`: fractional `s_order` rides
            // through `pure_duchon_block_order` → `polyharmonic_kernel_triplet`
            // → `polyharmonic_block_jet4` end-to-end. Truncating to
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

#[inline(always)]
pub(crate) fn lower_triangular_offset(row: usize) -> usize {
    if row & 1 == 0 {
        (row / 2)
            .checked_mul(row + 1)
            .expect("lower-triangular row offset overflow")
    } else {
        row.checked_mul(row / 2 + 1)
            .expect("lower-triangular row offset overflow")
    }
}

pub(crate) fn lower_triangular_len(k: usize) -> usize {
    if k & 1 == 0 {
        (k / 2)
            .checked_mul(k.checked_add(1).expect("lower-triangular length overflow"))
            .expect("lower-triangular length overflow")
    } else {
        k.checked_mul(k / 2 + 1)
            .expect("lower-triangular length overflow")
    }
}

pub(crate) fn symmetric_matrix_from_lower_values(k: usize, values: &[f64]) -> Array2<f64> {
    assert_eq!(values.len(), lower_triangular_len(k));
    let mut g = Array2::<f64>::zeros((k, k));
    let mut idx = 0usize;
    for i in 0..k {
        for j in 0..=i {
            let v = values[idx];
            g[[i, j]] = v;
            if i != j {
                g[[j, i]] = v;
            }
            idx += 1;
        }
    }
    g
}

pub(crate) fn transform_closed_form_raw_block(
    raw: &Array2<f64>,
    kernel_nullspace: Option<&Array2<f64>>,
    polynomial_block_cols: usize,
    outer_identifiability: Option<&Array2<f64>>,
) -> Array2<f64> {
    let kernel_block = if let Some(z) = kernel_nullspace {
        gam_problem::Gauge::from_block_transforms(&[z.clone()]).restrict_penalty(raw)
    } else {
        raw.clone()
    };
    let kernel_cols = kernel_block.nrows();
    let total_pre = kernel_cols + polynomial_block_cols;
    let padded = if polynomial_block_cols == 0 {
        kernel_block
    } else {
        let mut padded = Array2::<f64>::zeros((total_pre, total_pre));
        padded
            .slice_mut(s![0..kernel_cols, 0..kernel_cols])
            .assign(&kernel_block);
        padded
    };
    let total = if let Some(t) = outer_identifiability {
        gam_problem::Gauge::from_block_transforms(&[t.clone()]).restrict_penalty(&padded)
    } else {
        padded
    };
    symmetrize(&total)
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

pub(crate) fn closed_form_anisotropic_pair_value_with_powers(
    q: usize,
    m: usize,
    s: usize,
    kappa: f64,
    eta_raw: &[f64],
    powers: &closed_form_penalty::AnisoMetricPowers,
    r: &[f64],
    diagonal_epsilon: f64,
    origin: closed_form_penalty::PairOrigin,
) -> f64 {
    assert_eq!(
        eta_raw.len(),
        r.len(),
        "closed_form_anisotropic_pair_value_with_powers: eta/r dimension mismatch"
    );
    let j_prefactor = eta_raw.iter().sum::<f64>().exp();
    if r.iter().all(|&value| value == 0.0) {
        // Exact distributional diagonal first. In the convergent spectral
        // strip the radial pointwise chain is singular at R=0, but the
        // self-pair integral is finite and has a Gamma/Beta closed form.
        // Outside that strip, odd-d hybrid Taylor covers the smooth pointwise
        // diagonal; epsilon regularization is only the final non-convergent
        // diagonal convention.
        if let Some(bundle) =
            closed_form_penalty::self_pair_bundle(q, m, s, kappa, eta_raw, origin)
        {
            return bundle.value;
        }
        let mut r_eps_buf = vec![0.0_f64; r.len()];
        if !r_eps_buf.is_empty() {
            r_eps_buf[0] = diagonal_epsilon * eta_raw[0].exp();
        }
        return j_prefactor
            * closed_form_penalty::duchon_pair_kernel_with_powers(
                q, m, s as f64, kappa, eta_raw, powers, &r_eps_buf, origin,
            );
    }

    j_prefactor
        * closed_form_penalty::duchon_pair_kernel_with_powers(
            q, m, s as f64, kappa, eta_raw, powers, r, origin,
        )
}

pub fn closed_form_anisotropic_pair_block(
    centers: ArrayView2<'_, f64>,
    q: usize,
    m: usize,
    s: usize,
    kappa: f64,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Array2<f64>, BasisError> {
    let diagonal_epsilon =
        closed_form_diagonal_lag(centers, q, m, s, kappa, aniso_log_scales)?;
    Ok(closed_form_anisotropic_pair_block_with_origin(
        centers,
        q,
        m,
        s,
        kappa,
        aniso_log_scales,
        closed_form_penalty::PairOrigin::Full,
        diagonal_epsilon,
    ))
}

/// [`closed_form_anisotropic_pair_block`] for a named kernel representative.
/// [`closed_form_penalty::PairOrigin::Reduced`] subtracts the kernel's origin
/// value from every entry, which only a kernel-constraint transform Z annihilates.
///
/// `diagonal_epsilon` is the lag the self-pair is read at, from
/// [`closed_form_diagonal_lag`]. It is an ARGUMENT rather than a decision made
/// here, so a caller holding an operator that already validated its centre set
/// hands the same lag back instead of re-deriving it, and this routine stays
/// infallible for the matrix-free paths that cannot carry a refusal.
pub(crate) fn closed_form_anisotropic_pair_block_with_origin(
    centers: ArrayView2<'_, f64>,
    q: usize,
    m: usize,
    s: usize,
    kappa: f64,
    aniso_log_scales: Option<&[f64]>,
    origin: closed_form_penalty::PairOrigin,
    diagonal_epsilon: f64,
) -> Array2<f64> {
    // Math team Letter A §9: G_q(η_raw, κ) ≠ G_q(η_centered, κ) in general;
    // the relation involves an exp((2d-4m-4s)μ) prefactor and a κ rescaling
    // that don't reduce to a uniform Jacobian. Use raw η directly so the
    // pair-block matches the closed-form Lebesgue penalty's natural raw-η
    // parameterization, and so its η-derivatives (computed elsewhere via
    // `pair_block_radial_with_j_second_derivatives` with raw η) are already
    // ∂G_q/∂η_raw without any chain-rule conversion.
    let k = centers.nrows();
    let d = centers.ncols();
    let zeros: Vec<f64>;
    let eta_raw: &[f64] = match aniso_log_scales {
        Some(eta) => eta,
        None => {
            zeros = vec![0.0_f64; d];
            &zeros
        }
    };
    let powers = closed_form_penalty::AnisoMetricPowers::new(eta_raw);

    // Parallelize by independent lower-triangular rows. This keeps one lag
    // scratch buffer per worker row, avoids the sqrt-based flat-index decode
    // in the hot loop, and still evaluates each symmetric pair only once.
    let n_pairs = lower_triangular_len(k);
    let mut values = vec![0.0_f64; n_pairs];
    let values_ptr = SendPtr(values.as_mut_ptr());
    (0..k).into_par_iter().for_each(|i| {
        let row_ptr = values_ptr.add(lower_triangular_offset(i));
        let mut r_buf: SmallVec<[f64; 16]> = SmallVec::with_capacity(d);
        r_buf.resize(d, 0.0);
        for j in 0..=i {
            for axis in 0..d {
                r_buf[axis] = centers[[i, axis]] - centers[[j, axis]];
            }
            let value = closed_form_anisotropic_pair_value_with_powers(
                q, m, s, kappa, eta_raw, &powers, &r_buf, diagonal_epsilon, origin,
            );
            // SAFETY: values has k(k+1)/2 slots; for i in 0..k and j ∈ 0..=i,
            // lower_triangular_offset(i)+j is in bounds. Each rayon iteration
            // owns a distinct lower-triangular row, so writes are disjoint.
            unsafe {
                *row_ptr.add(j) = value;
            }
        }
    });

    symmetric_matrix_from_lower_values(k, &values)
}

/// Pure-Duchon (κ=0) variant of [`closed_form_anisotropic_pair_block`].
///
/// Uses the analytic radial-derivative path
/// `closed_form_penalty::anisotropic_duchon_penalty_radial_with_powers`, which handles
/// κ=0 cleanly by delegating to pure-Riesz radial derivatives. The
/// Schoenberg path is undefined at κ=0 in low dimensions, so this variant
/// must be used in place of [`closed_form_anisotropic_pair_block`] for
/// `length_scale = None` (pure-Duchon) penalty assembly.
///
/// Self-pairs (R=0) take the exact `R → 0⁺` limit
/// `closed_form_penalty::pure_duchon_self_pair_value` (integer or fractional
/// `s`): `0` whenever the UV clause `4(m+s) > d + 2q` of
/// `duchon_closed_form_operator_penalty_converges` holds. Outside that regime
/// the self-pair diverges and no closed-form block exists, so calling this
/// without the convergence gate is a contract violation and panics.
pub fn closed_form_anisotropic_pair_block_pure(
    centers: ArrayView2<'_, f64>,
    q: usize,
    m: usize,
    s: f64,
    aniso_log_scales: Option<&[f64]>,
) -> Array2<f64> {
    let k = centers.nrows();
    let d = centers.ncols();
    let eta_centered: Vec<f64> = if let Some(eta) = aniso_log_scales {
        let mean = centered_aniso_log_scale_mean(eta);
        eta.iter()
            .map(|&v| centered_aniso_log_scale(v, mean))
            .collect()
    } else {
        vec![0.0_f64; d]
    };
    let j_prefactor = eta_centered.iter().sum::<f64>().exp();

    // The exact self-pair limit `g_q(0)`, shared by every diagonal entry.
    let self_pair = j_prefactor
        * closed_form_penalty::pure_duchon_self_pair_value(q, d, m, s, &eta_centered)
            .unwrap_or_else(|| {
                // SAFETY: outside the UV clause `4(m+s) > d + 2q` the self-pair diverges
                // and no closed-form block exists; callers gate on
                // `duchon_closed_form_operator_penalty_converges`, so reaching this is a
                // broken contract, and no finite value may stand in for the limit.
                panic!(
                    "closed_form_anisotropic_pair_block_pure: q={q} d={d} m={m} s={s} violates \
                     the UV clause 4(m+s) > d + 2q, so the self-pair diverges; callers must gate \
                     on duchon_closed_form_operator_penalty_converges"
                )
            });
    let powers = closed_form_penalty::AnisoMetricPowers::new(&eta_centered);

    // Parallelize by independent lower-triangular rows and evaluate each
    // symmetric pair once while reusing a single lag scratch buffer per row.
    let n_pairs = lower_triangular_len(k);
    let eta_slice: &[f64] = eta_centered.as_slice();
    let mut values = vec![0.0_f64; n_pairs];
    let values_ptr = SendPtr(values.as_mut_ptr());
    (0..k).into_par_iter().for_each(|i| {
        let row_ptr = values_ptr.add(lower_triangular_offset(i));
        let mut r_buf: SmallVec<[f64; 16]> = SmallVec::with_capacity(d);
        r_buf.resize(d, 0.0);
        for j in 0..=i {
            for axis in 0..d {
                r_buf[axis] = centers[[i, axis]] - centers[[j, axis]];
            }
            let value = if i == j {
                self_pair
            } else {
                j_prefactor
                    * closed_form_penalty::anisotropic_duchon_penalty_radial_with_powers(
                        q, m, s, 0.0, eta_slice, &powers, &r_buf,
                    )
            };
            // SAFETY: values has k(k+1)/2 slots; for i in 0..k and j ∈ 0..=i,
            // lower_triangular_offset(i)+j is in bounds. Each rayon iteration
            // owns a distinct lower-triangular row, so writes are disjoint.
            unsafe {
                *row_ptr.add(j) = value;
            }
        }
    });

    symmetric_matrix_from_lower_values(k, &values)
}

/// The lag at which a pure-Duchon (κ = 0) self-pair is read when its zero-lag
/// integral has no closed form.
///
/// `closed_form_penalty::self_pair_bundle` supplies the exact diagonal wherever
/// the self-pair integral converges, and
/// `closed_form_anisotropic_pair_value_with_powers` reads it there. Where it does
/// not converge, the pointwise radial chain is singular at `R = 0` and the
/// diagonal is a CONVENTION — but the convention is fixed by the arithmetic
/// rather than chosen. Every lag in the block is formed by one expression,
/// `R² = Σ_a b_a·δ_a²` with `b_a = exp(−2η_a)`, a `d`-term accumulation whose
/// forward error is `γ_d·Σ_a b_a·δ_a²` (Higham, *ASNA* 2nd ed., §3.1). At the
/// block's widest separation that error is
/// `gam_linalg::roundoff::accumulation_band(d, R²_max)`, and its square root is
/// the smallest `R` the formula that produced every off-diagonal entry still
/// resolves from zero. Reading the diagonal there places it as close to the
/// singularity as binary64 can place a lag that is still a lag, and it is
/// scale-covariant: rescaling the centres moves the diagonal's lag by the same
/// factor as every off-diagonal lag.
///
/// A centre set with no separation at all (`k <= 1`, `d == 0`, or every centre
/// identical) has no lag scale, and this regime has no zero-lag value either, so
/// there is no radius at which the self-pair can be read. That is refused here,
/// where the cause is visible, rather than left to surface downstream as a
/// non-representable Gram.
pub(crate) fn pure_duchon_diagonal_epsilon(
    centers: ArrayView2<'_, f64>,
    eta_log_scales: &[f64],
) -> Result<f64, BasisError> {
    let k = centers.nrows();
    let d = centers.ncols();
    let mut widest_squared_lag = 0.0_f64;
    if k > 1 && d > 0 {
        for i in 0..k {
            for j in 0..i {
                let mut acc = 0.0_f64;
                for axis in 0..d {
                    let delta = centers[[i, axis]] - centers[[j, axis]];
                    let b = (-2.0 * eta_log_scales[axis]).exp();
                    acc += b * delta * delta;
                }
                widest_squared_lag = widest_squared_lag.max(acc);
            }
        }
    }
    if !(widest_squared_lag > 0.0) {
        crate::bail_invalid_basis!(
            "pure-Duchon closed-form penalty: {k} centre(s) in {d} dimension(s) carry no \
             separation the lag formula `R² = Σ_a exp(−2η_a)·δ_a²` resolves, and this \
             (q, m, s, κ) has no analytic zero-lag self-pair value, so there is no radius at \
             which the diagonal can be read. Supply centres that differ, or a smoothness and \
             curvature order whose self-pair integral converges"
        );
    }
    Ok(gam_linalg::roundoff::accumulation_band(d, widest_squared_lag).sqrt())
}

/// The lag a closed-form pair block reads its diagonal at.
///
/// Exactly `0` wherever `closed_form_penalty::self_pair_bundle` has the
/// analytic zero-lag value (the pair routine reads it there and never touches
/// the lag), and otherwise the smallest separation the centre set resolves,
/// which refuses when there is none. This is the ONE place that decides between
/// the two; the pair block, its ψ-derivative sibling and the operator all take
/// the answer as an argument, so no route can form a diagonal on a different
/// rule than the one that validated it.
pub fn closed_form_diagonal_lag(
    centers: ArrayView2<'_, f64>,
    q: usize,
    m: usize,
    s: usize,
    kappa: f64,
    aniso_log_scales: Option<&[f64]>,
) -> Result<f64, BasisError> {
    let d = centers.ncols();
    let zeros: Vec<f64>;
    let eta_raw: &[f64] = match aniso_log_scales {
        Some(eta) => eta,
        None => {
            zeros = vec![0.0_f64; d];
            &zeros
        }
    };
    if closed_form_penalty::analytic_self_pair_bundle(q, m, s, kappa, eta_raw).is_some() {
        return Ok(0.0);
    }
    pure_duchon_diagonal_epsilon(centers, eta_raw)
}

/// The pair-kernel representative a Gram restricted by `kernel_nullspace` may use.
///
/// The kernel constraint makes every column of Z orthogonal to the constant. The
/// origin-reduced kernel changes every pair entry by the same constant
/// `J·g_q(0)`, so Z^T G Z is unchanged. Without Z the full kernel is required.
pub(crate) fn closed_form_pair_origin(
    kernel_nullspace: Option<&Array2<f64>>,
) -> closed_form_penalty::PairOrigin {
    if kernel_nullspace.is_some() {
        closed_form_penalty::PairOrigin::Reduced
    } else {
        closed_form_penalty::PairOrigin::Full
    }
}

pub(crate) fn closed_form_operator_penalty_in_total_basis(
    centers: ArrayView2<'_, f64>,
    q: usize,
    p_order: usize,
    s_order: usize,
    kappa: f64,
    aniso_log_scales: Option<&[f64]>,
    kernel_nullspace: Option<&Array2<f64>>,
    polynomial_block_cols: usize,
    outer_identifiability: Option<&Array2<f64>>,
    diagonal_epsilon: f64,
) -> Array2<f64> {
    // 1. Closed-form penalty in raw kernel basis (K×K). Z annihilates the
    //    constant, so a constrained Gram is read on the origin-reduced kernel.
    let origin = closed_form_pair_origin(kernel_nullspace);
    let g_raw = closed_form_anisotropic_pair_block_with_origin(
        centers,
        q,
        p_order,
        s_order,
        kappa,
        aniso_log_scales,
        origin,
        diagonal_epsilon,
    );
    // 2. Apply kernel-constraint nullspace transform Z (K×kernel_cols).
    let g_kernel = if let Some(z) = kernel_nullspace {
        gam_problem::Gauge::from_block_transforms(&[z.clone()]).restrict_penalty(&g_raw)
    } else {
        g_raw
    };
    // 3. Block-diag pad polynomial nullspace (zero penalty in continuous form).
    let kernel_cols = g_kernel.nrows();
    let total_pre_cols = kernel_cols + polynomial_block_cols;
    let g_padded = if polynomial_block_cols == 0 {
        g_kernel
    } else {
        let mut padded = Array2::<f64>::zeros((total_pre_cols, total_pre_cols));
        padded
            .slice_mut(s![0..kernel_cols, 0..kernel_cols])
            .assign(&g_kernel);
        padded
    };
    // 4. Apply outer spatial identifiability transform if any.
    let g_total = if let Some(t) = outer_identifiability {
        gam_problem::Gauge::from_block_transforms(&[t.clone()]).restrict_penalty(&g_padded)
    } else {
        g_padded
    };
    symmetrize(&g_total)
}

/// Closed-form penalty value `S_q` and its log-κ derivatives `S_q_psi`,
/// `S_q_psi_psi` in the final (post-transform) basis space, computed via
/// `pair_block_radial_with_j_second_derivatives` from the closed_form_penalty
/// module. Bundle's `d_kappa` and `d2_kappa` are κ-derivatives; chain rule
/// converts to log-κ: `∂/∂ψ = κ·∂/∂κ`,
/// `∂²/∂ψ² = κ²·∂²/∂κ² + κ·∂/∂κ`.
///
/// All three matrices share the same Z + poly-pad + outer-T transform pipeline
/// as `closed_form_operator_penalty_in_total_basis` (the transforms are
/// linear and commute with parameter differentiation).
pub(crate) fn closed_form_psi_derivatives_in_total_basis(
    centers: ArrayView2<'_, f64>,
    q: usize,
    p_order: usize,
    s_order: usize,
    kappa: f64,
    aniso_log_scales: Option<&[f64]>,
    kernel_nullspace: Option<&Array2<f64>>,
    polynomial_block_cols: usize,
    outer_identifiability: Option<&Array2<f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>), BasisError> {
    let k = centers.nrows();
    let d = centers.ncols();
    let zeros: Vec<f64>;
    let eta_raw: &[f64] = match aniso_log_scales {
        Some(eta) => eta,
        None => {
            zeros = vec![0.0_f64; d];
            &zeros
        }
    };
    let r_eps = closed_form_diagonal_lag(centers, q, p_order, s_order, kappa, aniso_log_scales)?;
    let powers = closed_form_penalty::AnisoMetricPowers::new(eta_raw);
    let origin = closed_form_pair_origin(kernel_nullspace);

    let n_pairs = lower_triangular_len(k);
    let mut g_values = vec![0.0_f64; n_pairs];
    let mut g_psi_values = vec![0.0_f64; n_pairs];
    let mut g_psi_psi_values = vec![0.0_f64; n_pairs];
    let g_ptr = SendPtr(g_values.as_mut_ptr());
    let g_psi_ptr = SendPtr(g_psi_values.as_mut_ptr());
    let g_psi_psi_ptr = SendPtr(g_psi_psi_values.as_mut_ptr());
    (0..k).into_par_iter().for_each(|i| {
        let row_offset = lower_triangular_offset(i);
        let g_row = g_ptr.add(row_offset);
        let g_psi_row = g_psi_ptr.add(row_offset);
        let g_psi_psi_row = g_psi_psi_ptr.add(row_offset);
        let mut r_buf: SmallVec<[f64; 16]> = SmallVec::with_capacity(d);
        r_buf.resize(d, 0.0);
        let mut r_eps_buf: SmallVec<[f64; 16]> = SmallVec::with_capacity(d);
        r_eps_buf.resize(d, 0.0);
        if d > 0 {
            r_eps_buf[0] = r_eps * eta_raw[0].exp();
        }
        for j in 0..=i {
            for axis in 0..d {
                r_buf[axis] = centers[[i, axis]] - centers[[j, axis]];
            }
            let bundle = if i == j {
                closed_form_penalty::self_pair_bundle(q, p_order, s_order, kappa, eta_raw, origin)
                    .unwrap_or_else(|| {
                        closed_form_penalty::pair_block_radial_with_j_second_derivatives_with_powers(
                            q, p_order, s_order, kappa, eta_raw, &powers, &r_eps_buf, origin,
                        )
                    })
            } else {
                closed_form_penalty::pair_block_radial_with_j_second_derivatives_with_powers(
                    q, p_order, s_order, kappa, eta_raw, &powers, &r_buf, origin,
                )
            };
            // SAFETY: each output has k(k+1)/2 slots; for i in 0..k and j ∈ 0..=i,
            // lower_triangular_offset(i)+j is in bounds. Each rayon iteration
            // owns that lower-triangular row in every output, so writes are disjoint.
            unsafe {
                *g_row.add(j) = bundle.value;
                *g_psi_row.add(j) = kappa * bundle.d_kappa;
                *g_psi_psi_row.add(j) = kappa * kappa * bundle.d2_kappa + kappa * bundle.d_kappa;
            }
        }
    });
    let g = symmetric_matrix_from_lower_values(k, &g_values);
    let g_psi = symmetric_matrix_from_lower_values(k, &g_psi_values);
    let g_psi_psi = symmetric_matrix_from_lower_values(k, &g_psi_psi_values);

    // Apply Z + poly-pad + T to each of g, g_psi, g_psi_psi identically.
    Ok((
        transform_closed_form_raw_block(
            &g,
            kernel_nullspace,
            polynomial_block_cols,
            outer_identifiability,
        ),
        transform_closed_form_raw_block(
            &g_psi,
            kernel_nullspace,
            polynomial_block_cols,
            outer_identifiability,
        ),
        transform_closed_form_raw_block(
            &g_psi_psi,
            kernel_nullspace,
            polynomial_block_cols,
            outer_identifiability,
        ),
    ))
}

#[inline(always)]
pub(crate) fn duchon_closed_form_operator_penalty_converges(
    q: usize,
    p_order: usize,
    s_order: f64,
    dimension: usize,
) -> bool {
    // Real-valued conditions so fractional `s_order` falls inside the
    // convergent regime when admissible. Integer values reduce to the
    // original strict inequalities exactly.
    let four_ms = 4.0 * (p_order as f64 + s_order);
    let dp2q = (dimension + 2 * q) as f64;
    let four_m = (4 * p_order) as f64;
    four_ms > dp2q && dp2q > four_m && 2 * p_order >= q + 1
}

/// CPD-adequacy gate for the *scale-free* (`length_scale = None`) Duchon
/// closed-form pair block. The pure-polyharmonic pair block is
/// `S_q[i, j] ∝ R_J^d(|c_i − c_j|)` with `J = 2(p+s) − q`, which is only
/// *conditionally* positive-definite — its projection onto the
/// polynomial-orthogonal complement is PSD iff the spec's polynomial
/// null-space order is at least the kernel's CPD order
/// (Wendland Thm 8.17 / 8.18).
///
/// For the *hybrid* Matérn-blended path (`length_scale = Some`) the kernel
/// is strictly positive definite (Matérn regularization at low
/// frequencies), so no CPD restriction is needed — the UV/IR convergence
/// check is sufficient. This function is therefore only consulted from
/// the pure-Duchon candidate factory.
///
/// Concrete tripwire: at `d=8, p_order=2, s_order=3.5` with the Linear
/// null space, the closed-form pair block for q ∈ {1, 2} has CPD order
/// `(2J − d)/2 + 1 ∈ {7, 6}` (log case fires because `2s = 7` makes
/// `2J − d` an even integer at even `d`). Without this gate the
/// closed-form matrix at centers was non-PSD (15 / 30 negative
/// eigenvalues); with this gate, both q's route to collocation
/// `D_qᵀD_q` (PSD by construction). TPS sanity: `d=2, p=2, s=0, q=2`
/// gives `2J − d = 2`, log case, CPD order = 2, matched exactly by
/// the Linear null space.
pub(crate) fn duchon_pure_closed_form_pair_block_cpd_adequate(
    q: usize,
    p_order: usize,
    s_order: f64,
    dimension: usize,
) -> bool {
    // β = 2J − d where J = 2(p+s) − q. Equivalently β = 4(p+s) − 2q − d.
    let beta = 4.0 * (p_order as f64 + s_order) - 2.0 * q as f64 - dimension as f64;
    if beta < 0.0 {
        return false;
    }
    // Non-log case: kernel `c · r^β` is CPD of order ⌈(β+1)/2⌉ (Wendland
    // Thm 8.17); for odd β this is `(β+1)/2`, and fractional β rounds up. Log
    // case: kernel `c · r^{2n}(ln r + A_n)` at `β = 2n` is CPD of order `n + 1`
    // (Thm 8.18), which is the same `⌈(2n+1)/2⌉`. One expression therefore
    // decides both, with no test of whether `β` is an even integer.
    let cpd_required = ((beta + 1.0) / 2.0).ceil() as usize;
    p_order >= cpd_required
}

pub(crate) fn operator_penalty_candidates_closed_form(
    centers: ArrayView2<'_, f64>,
    d0: &Array2<f64>,
    d1: &Array2<f64>,
    d2: &Array2<f64>,
    // The chart amplitude the collocation blocks already carry (gam#979);
    // a closed-form Gram that replaces a quadrature is scaled by its square
    // so both branches agree.
    kernel_amplification: f64,
    spec: &DuchonOperatorPenaltySpec,
    p_order: usize,
    s_order: usize,
    length_scale: f64,
    aniso_log_scales: Option<&[f64]>,
    kernel_nullspace: Option<&Array2<f64>>,
    polynomial_block_cols: usize,
    outer_identifiability: Option<&Array2<f64>>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let kappa = duchon_inverse_length_scale(length_scale, "Duchon operator penalty candidates")?;
    let amp2 = kernel_amplification * kernel_amplification;

    // Per-q Duchon convergence regime: closed-form Lebesgue kernel matrix is
    // PSD only when both UV `4(m+s) > d + 2q` and IR `d + 2q > 4m` hold,
    // and the partial-fraction expansion in `isotropic_duchon_penalty`
    // requires `2m - q ≥ 1`. Even-dimensional log-Riesz terms are handled
    // analytically by the canonical finite-part shift in `riesz_kernel_value`.
    // Outside this convergence regime the continuous Lebesgue Gram does not
    // define the desired PSD operator block, so the finite-K collocation
    // `D_q^T D_q` Gram remains the mathematically different object.
    let d = centers.ncols();

    // Threshold for emitting an operator-form handle alongside the dense
    // matrix. Above this raw kernel size, the closed-form factory attaches
    // a `ClosedFormPenaltyOperator` so downstream consumers (PCG-against-
    // implicit-H, Hutchinson EDF) can reuse the operator's matvec without
    // rebuilding the dense Gram. Below threshold, dense-only is preserved
    // (Cholesky on the small materialized H is faster).
    let emit_operator = centers.nrows() > CLOSED_FORM_OPERATOR_THRESHOLD;

    use crate::analytic_penalties::{PenaltyOp, ScaledPenaltyOp};

    // `diagonal_lag` is read ONCE per order, by the caller below, and handed to
    // both the dense Gram and the operator handle, so the two cannot form a
    // diagonal on different rules. The read is what refuses a centre set with no
    // separation, and it happens before either of them is built on it.
    let make_op = |q: usize, c: f64, diagonal_lag: f64| -> Option<std::sync::Arc<dyn PenaltyOp>> {
        if !emit_operator {
            return None;
        }
        if !duchon_closed_form_operator_penalty_converges(q, p_order, s_order as f64, d) {
            return None;
        }
        let raw_op = std::sync::Arc::new(
            crate::basis::closed_form_operator::ClosedFormPenaltyOperator::new(
                centers,
                q,
                p_order,
                s_order,
                kappa,
                aniso_log_scales,
                kernel_nullspace,
                polynomial_block_cols,
                outer_identifiability,
                diagonal_lag,
            ),
        );
        // The candidate's `matrix` is the closed-form Gram divided by its
        // Frobenius norm `c`. Wrap in `ScaledPenaltyOp` with factor `1/c`
        // so `op.as_dense()` matches the candidate's dense matrix.
        // The raw operator is the un-amplified closed form; the dense matrix
        // it stands in for is `amp2 · raw / c`.
        let scale = if c.is_finite() && c > 0.0 { amp2 / c } else { amp2 };
        let scaled: std::sync::Arc<dyn PenaltyOp> =
            std::sync::Arc::new(ScaledPenaltyOp::new(raw_op, scale));
        Some(scaled)
    };

    // Each order is materialized ONLY when its spec is active, so a disabled
    // order never touches its `d_q` operand (lets the caller build `D_q` with
    // `max_op = max active order` and skip the `O(d²)`-row Hessian — the
    // `D2`-skip). Mass is the *centered* collocation Gram `Σ(f−f̄)²`, identical
    // to the pure path, so the constant direction is genuinely unpenalized.
    let mut out = Vec::new();
    if matches!(spec.mass, OperatorPenaltySpec::Active { .. }) {
        let (s0, c0) = normalize_penalty(&symmetrize(&centered_design_gram(d0)));
        out.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s0,
                "closed-form operator mass penalty",
            )?,
            source: PenaltySource::OperatorMass,
            normalization_scale: c0,
            kronecker_factors: None,
            op: None,
        });
    }
    if matches!(spec.tension, OperatorPenaltySpec::Active { .. }) {
        let tension_closed_form =
            duchon_closed_form_operator_penalty_converges(1, p_order, s_order as f64, d);
        // Read the diagonal lag before anything is built on it. Outside the
        // closed-form regime nothing reads it, and `make_op` refuses the handle
        // on the same predicate, so no lag is derived for a route that has none.
        let tension_lag = if tension_closed_form {
            closed_form_diagonal_lag(centers, 1, p_order, s_order, kappa, aniso_log_scales)?
        } else {
            0.0
        };
        let s1_raw = if tension_closed_form {
            amp2 * closed_form_operator_penalty_in_total_basis(
                centers,
                1,
                p_order,
                s_order,
                kappa,
                aniso_log_scales,
                kernel_nullspace,
                polynomial_block_cols,
                outer_identifiability,
                tension_lag,
            )
        } else {
            symmetrize(&fast_ata(d1))
        };
        let (s1, c1) = normalize_penalty(&s1_raw);
        let op = make_op(1, c1, tension_lag);
        out.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s1,
                "closed-form operator tension penalty",
            )?,
            source: PenaltySource::OperatorTension,
            normalization_scale: c1,
            kronecker_factors: None,
            op,
        });
    }
    if matches!(spec.stiffness, OperatorPenaltySpec::Active { .. }) {
        let stiffness_closed_form =
            duchon_closed_form_operator_penalty_converges(2, p_order, s_order as f64, d);
        // Read the diagonal lag before anything is built on it. Outside the
        // closed-form regime nothing reads it, and `make_op` refuses the handle
        // on the same predicate, so no lag is derived for a route that has none.
        let stiffness_lag = if stiffness_closed_form {
            closed_form_diagonal_lag(centers, 2, p_order, s_order, kappa, aniso_log_scales)?
        } else {
            0.0
        };
        let s2_raw = if stiffness_closed_form {
            amp2 * closed_form_operator_penalty_in_total_basis(
                centers,
                2,
                p_order,
                s_order,
                kappa,
                aniso_log_scales,
                kernel_nullspace,
                polynomial_block_cols,
                outer_identifiability,
                stiffness_lag,
            )
        } else {
            symmetrize(&fast_ata(d2))
        };
        let (s2, c2) = normalize_penalty(&s2_raw);
        let op = make_op(2, c2, stiffness_lag);
        out.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s2,
                "closed-form operator stiffness penalty",
            )?,
            source: PenaltySource::OperatorStiffness,
            normalization_scale: c2,
            kronecker_factors: None,
            op,
        });
    }
    Ok(out)
}

/// Threshold above which the closed-form factory emits an operator-form `op`
/// handle alongside the dense matrix. Above 1500 raw kernel rows, downstream
/// consumers (PCG-against-implicit-H, Hutchinson EDF) reuse the operator's
/// matvec without rebuilding the dense Gram. Below it, only the dense form is
/// emitted — direct Cholesky on the small materialized H is faster than
/// PCG-against-implicit-H.
pub(crate) const CLOSED_FORM_OPERATOR_THRESHOLD: usize = 1500;

/// Pure-Duchon (κ=0 / `length_scale = None`) counterpart of
/// [`closed_form_operator_penalty_in_total_basis`]. Uses
/// [`closed_form_anisotropic_pair_block_pure`] to evaluate the closed-form
/// penalty via analytic radial derivatives of the pure-Riesz kernel, which
/// is finite for R > 0 in any (m, s, d, q) regime where
/// `radial_derivatives_of_isotropic_duchon` is defined. The self-pair (R=0)
/// takes its exact limit inside the pair-block routine.
pub(crate) fn closed_form_operator_penalty_in_total_basis_pure(
    centers: ArrayView2<'_, f64>,
    q: usize,
    p_order: usize,
    s_order: f64,
    aniso_log_scales: Option<&[f64]>,
    kernel_nullspace: Option<&Array2<f64>>,
    polynomial_block_cols: usize,
    outer_identifiability: Option<&Array2<f64>>,
) -> Array2<f64> {
    // The whole scale-free Duchon chain — pair block, anisotropic radial,
    // uniform-metric branch, isotropic radial derivatives, Riesz kernel, and
    // the exact self-pair limit — is `f64`-threaded for `kappa = 0`.
    assert!(
        s_order.is_finite() && s_order >= 0.0,
        "closed_form_operator_penalty_in_total_basis_pure: s_order must be finite and ≥ 0, got {s_order}"
    );
    let g_raw =
        closed_form_anisotropic_pair_block_pure(centers, q, p_order, s_order, aniso_log_scales);
    let g_kernel = if let Some(z) = kernel_nullspace {
        gam_problem::Gauge::from_block_transforms(&[z.clone()]).restrict_penalty(&g_raw)
    } else {
        g_raw
    };
    let kernel_cols = g_kernel.nrows();
    let total_pre_cols = kernel_cols + polynomial_block_cols;
    let g_padded = if polynomial_block_cols == 0 {
        g_kernel
    } else {
        let mut padded = Array2::<f64>::zeros((total_pre_cols, total_pre_cols));
        padded
            .slice_mut(s![0..kernel_cols, 0..kernel_cols])
            .assign(&g_kernel);
        padded
    };
    let g_total = if let Some(t) = outer_identifiability {
        gam_problem::Gauge::from_block_transforms(&[t.clone()]).restrict_penalty(&g_padded)
    } else {
        g_padded
    };
    symmetrize(&g_total)
}

/// Pure-Duchon (κ=0 / `length_scale = None`) counterpart of
/// `operator_penalty_candidates_closed_form`.
///
/// Builds the three operator penalty candidates (mass, tension, stiffness)
/// from the pure-Duchon closed-form path, which is a polyharmonic of order
/// `m + s = p_order + s_order` with no Matérn factor. `q ∈ {0,1,2}` rolls
/// the penalty differential order — same as the hybrid path.
///
/// The closed-form Lebesgue penalty is finite only when the Duchon
/// convergence conditions hold:
///   - UV (smoothness at origin): `4(m+s) > d + 2q`
///   - IR (decay at infinity):    `d + 2q > 4m`
/// When either condition fails for a given `q`, the closed-form integrand
/// diverges (UV) or vanishes identically (IR — kernel is a finite-degree
/// polynomial that drops out of `Δ_B^q`); in those regimes we fall back to
/// the collocation Gram `D_q^T D_q`, which is the same regularization the
/// pre-closed-form path used.
pub(crate) fn operator_penalty_candidates_closed_form_pure(
    centers: ArrayView2<'_, f64>,
    d0: &Array2<f64>,
    d1: &Array2<f64>,
    d2: &Array2<f64>,
    // See `operator_penalty_candidates_closed_form` (gam#979).
    kernel_amplification: f64,
    spec: &DuchonOperatorPenaltySpec,
    p_order: usize,
    s_order: f64,
    aniso_log_scales: Option<&[f64]>,
    kernel_nullspace: Option<&Array2<f64>>,
    polynomial_block_cols: usize,
    outer_identifiability: Option<&Array2<f64>>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    // q=0 mass is the *centered* collocation Gram — the data-density-weighted
    // spring penalty on deviations from the function's mean over the
    // collocation sites. Centering each design column by its mean across rows
    // before forming the Gram puts the constant direction exactly into the
    // penalty's null space (intercept genuinely unpenalized): for the
    // constant basis column (all-ones), the column mean is one and the
    // centered column is identically zero, so the resulting Gram row/column
    // for that direction is zero. Algebraically this is
    // `(D_0 - 1 μ')^T (D_0 - 1 μ')` where `μ_j = (1/N) Σ_i D_0[i, j]`. This
    // expresses the "springs to a floating flat sheet" semantics — the level
    // is free and only deviations get the spring force — while staying inside
    // the standard quadratic-penalty machinery.
    let d = centers.ncols();
    let amp2 = kernel_amplification * kernel_amplification;
    // Convergence predicate also requires `isotropic_duchon_penalty`'s
    // partial-fraction precondition `2m ≥ q + 1`; without it, closed-form
    // panics on configs like m=1, q=2. Even-dimensional log-Riesz branches are
    // admitted because `riesz_kernel_value` now uses the canonical finite part.
    // Closed-form pair block is admitted only when both the UV/IR
    // convergence predicate AND Wendland's CPD-adequacy condition hold;
    // the second guards against silently-non-PSD pair blocks when the
    // polynomial null space is too small to absorb the kernel's CPD
    // order (e.g. d=8, p_order=2, s_order=3.5 log-case). Failing
    // either test routes to collocation `D_qᵀD_q`, which is PSD by
    // construction.
    let closed_form_ok = |q: usize| -> bool {
        duchon_closed_form_operator_penalty_converges(q, p_order, s_order, d)
            && duchon_pure_closed_form_pair_block_cpd_adequate(q, p_order, s_order, d)
    };
    // Each order is materialized ONLY when its spec is active: a disabled order
    // never touches its `d_q` operand, so the caller can build `D_q` with
    // `max_op = max active order` and leave the higher-order designs empty (the
    // `D2`-skip — decisive in high `d`, where the Hessian has `O(d²)` rows).
    let mut out = Vec::new();
    if matches!(spec.mass, OperatorPenaltySpec::Active { .. }) {
        // q=0 mass is the *centered* collocation Gram — the data-density-weighted
        // spring penalty on deviations from the function's mean over the
        // collocation sites; centering puts the constant direction exactly into
        // the penalty null space (intercept genuinely unpenalized).
        let (s0, c0) = normalize_penalty(&symmetrize(&centered_design_gram(d0)));
        out.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s0,
                "pure-Duchon operator mass penalty",
            )?,
            source: PenaltySource::OperatorMass,
            normalization_scale: c0,
            kronecker_factors: None,
            op: None,
        });
    }
    if matches!(spec.tension, OperatorPenaltySpec::Active { .. }) {
        let s1_raw = if closed_form_ok(1) {
            amp2 * closed_form_operator_penalty_in_total_basis_pure(
                centers,
                1,
                p_order,
                s_order,
                aniso_log_scales,
                kernel_nullspace,
                polynomial_block_cols,
                outer_identifiability,
            )
        } else {
            symmetrize(&fast_ata(d1))
        };
        let (s1, c1) = normalize_penalty(&s1_raw);
        out.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s1,
                "pure-Duchon operator tension penalty",
            )?,
            source: PenaltySource::OperatorTension,
            normalization_scale: c1,
            kronecker_factors: None,
            op: None,
        });
    }
    if matches!(spec.stiffness, OperatorPenaltySpec::Active { .. }) {
        let s2_raw = if closed_form_ok(2) {
            amp2 * closed_form_operator_penalty_in_total_basis_pure(
                centers,
                2,
                p_order,
                s_order,
                aniso_log_scales,
                kernel_nullspace,
                polynomial_block_cols,
                outer_identifiability,
            )
        } else {
            symmetrize(&fast_ata(d2))
        };
        let (s2, c2) = normalize_penalty(&s2_raw);
        out.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s2,
                "pure-Duchon operator stiffness penalty",
            )?,
            source: PenaltySource::OperatorStiffness,
            normalization_scale: c2,
            kronecker_factors: None,
            op: None,
        });
    }
    Ok(out)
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
        kronecker_factors: None,
        op: None,
    })
}

/// Mass, tension and stiffness candidates gated by `spec`, followed by the
/// third-order candidate whenever `d3` is present (its presence is
/// the gate: the collocation builder emits it exactly when the kernel admits the
/// operator).
pub(crate) fn operator_penalty_candidates_from_collocation(
    d0: &Array2<f64>,
    d1: &Array2<f64>,
    d2: &Array2<f64>,
    d3: Option<&Array2<f64>>,
    decay: f64,
    spec: &DuchonOperatorPenaltySpec,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let mut out = Vec::new();
    if matches!(spec.mass, OperatorPenaltySpec::Active { .. }) {
        out.push(collocation_operator_penalty_candidate(
            d0,
            PenaltySource::OperatorMass,
            0.0,
            "collocation operator mass penalty",
        )?);
    }
    if matches!(spec.tension, OperatorPenaltySpec::Active { .. }) {
        out.push(collocation_operator_penalty_candidate(
            d1,
            PenaltySource::OperatorTension,
            decay,
            "collocation operator tension penalty",
        )?);
    }
    if matches!(spec.stiffness, OperatorPenaltySpec::Active { .. }) {
        out.push(collocation_operator_penalty_candidate(
            d2,
            PenaltySource::OperatorStiffness,
            0.0,
            "collocation operator stiffness penalty",
        )?);
    }
    if let Some(d3) = d3 {
        out.push(collocation_operator_penalty_candidate(
            d3,
            PenaltySource::OperatorThirdOrder,
            decay,
            "collocation operator third-order penalty",
        )?);
    }
    Ok(out)
}

/// Select, for each surviving operator penalty, its derivative block out of the
/// canonical `[mass, tension, stiffness]` blocks plus the third-order block when
/// the kernel carries one.
pub(crate) fn active_operator_penalty_derivatives(
    penalties: &[ActivePenalty],
    operator_derivatives: &[Array2<f64>],
    label: &str,
) -> Result<Vec<Array2<f64>>, BasisError> {
    if !(3..=4).contains(&operator_derivatives.len()) {
        crate::bail_invalid_basis!(
            "{label} operator derivative path requires the 3 canonical penalties and at most \
             a third-order one; found {}",
            operator_derivatives.len()
        );
    }

    penalties
        .iter()
        .map(|penalty| match &penalty.info.source {
            PenaltySource::OperatorMass => Ok(operator_derivatives[0].clone()),
            PenaltySource::OperatorTension => Ok(operator_derivatives[1].clone()),
            PenaltySource::OperatorStiffness => Ok(operator_derivatives[2].clone()),
            PenaltySource::OperatorThirdOrder => {
                operator_derivatives.get(3).cloned().ok_or_else(|| {
                    BasisError::InvalidInput(format!(
                        "{label} third-order operator penalty has no derivative block"
                    ))
                })
            }
            other => Err(BasisError::InvalidInput(format!(
                "unexpected {label} penalty source in canonical operator path: {other:?}"
            ))),
        })
        .collect()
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
///   joint cross-block identifiability audit (`audit_identifiability` /
///   `audit_identifiability_channel_aware`), not here.
pub(crate) fn spatial_parametric_constraint_block(data: ArrayView2<'_, f64>) -> Array2<f64> {
    let n = data.nrows();
    Array2::<f64>::ones((n, 1))
}

pub(crate) fn build_thin_plate_penalty_matrices(
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    kernel_transform: &Array2<f64>,
    double_penalty: bool,
) -> Result<(Array2<f64>, Option<Array2<f64>>), BasisError> {
    let k = centers.nrows();
    let d = centers.ncols();
    let kernel_cols = kernel_transform.ncols();
    let poly_cols = thin_plate_polynomial_basis_dimension(d);
    let total_cols = kernel_cols + poly_cols;
    let mut omega = Array2::<f64>::zeros((k, k));
    let length_scale_sq = length_scale * length_scale;
    fill_symmetric_from_row_kernel(&mut omega, |i, j| {
        let mut dist2 = 0.0;
        for c in 0..d {
            let delta = centers[[i, c]] - centers[[j, c]];
            dist2 += delta * delta;
        }
        thin_plate_kernel_from_dist2(dist2 / length_scale_sq, d)
    })?;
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
        let center_poly = thin_plate_polynomial_block(centered.view());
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
        let kernel_transform =
            thin_plate_kernel_constraint_nullspace(centers.view(), &mut workspace.cache)
                .expect("thin-plate constraint frame");
        let (_primary, ridge) =
            build_thin_plate_penalty_matrices(centers.view(), 1.0, &kernel_transform, true)
                .expect("thin-plate penalties");
        let ridge = ridge.expect("canonical thin plate has a polynomial null space");

        let k = centers.nrows();
        let d = centers.ncols();
        let kernel_cols = kernel_transform.ncols();
        let poly_cols = thin_plate_polynomial_basis_dimension(d);
        let mut omega = Array2::<f64>::zeros((k, k));
        fill_symmetric_from_row_kernel(&mut omega, |i, j| {
            let dist2 = (0..d)
                .map(|axis| {
                    let delta = centers[[i, axis]] - centers[[j, axis]];
                    delta * delta
                })
                .sum();
            thin_plate_kernel_from_dist2(dist2, d)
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
        let poly = thin_plate_polynomial_block(centered.view());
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

pub(crate) fn build_matern_kernel_penalty(
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Array2<f64>, BasisError> {
    let k = centers.nrows();
    let total_cols = k + usize::from(include_intercept);
    let mut center_kernel = Array2::<f64>::zeros((k, k));
    let axis_scales = aniso_log_scales.map(aniso_axis_scales);
    fill_symmetric_from_row_kernel(&mut center_kernel, |i, j| {
        let r = if let Some(scales) = axis_scales.as_deref() {
            aniso_distance_rows_with_scales(centers, i, centers, j, scales)
        } else {
            euclidean_distance_rows(centers, i, centers, j)
        };
        matern_kernel_from_distance(r, length_scale, nu)
    })?;
    let mut penalty_kernel = Array2::<f64>::zeros((total_cols, total_cols));
    penalty_kernel
        .slice_mut(s![0..k, 0..k])
        .assign(&center_kernel);
    Ok(penalty_kernel)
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
            let z = orthogonality_transform_for_design(design, c.view(), None)?;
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

pub(crate) fn append_intercept_to_transform(transform: &Array2<f64>) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((transform.nrows() + 1, transform.ncols() + 1));
    out.slice_mut(s![0..transform.nrows(), 0..transform.ncols()])
        .assign(transform);
    out[[transform.nrows(), transform.ncols()]] = 1.0;
    out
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
    // Same convention as `normalize_penalty`: only an exactly zero quadratic is
    // left unnormalized with scale 1.
    let norm = stable_euclidean_norm(matrix.dense().iter().copied());
    let (matrix, normalization_scale) = if norm == 0.0 {
        (matrix, 1.0)
    } else {
        (
            matrix.scaled(1.0 / norm, "normalized constructive function penalty")?,
            norm,
        )
    };
    Ok(PenaltyCandidate {
        matrix,
        source,
        normalization_scale,
        kronecker_factors: None,
        op: None,
    })
}

pub(crate) fn build_matern_collocation_operator_matrices(
    centers: ArrayView2<'_, f64>,
    collocationweights: Option<ArrayView1<'_, f64>>,
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    identifiability_transform: Option<ArrayView2<'_, f64>>,
    aniso_log_scales: Option<&[f64]>,
) -> Result<CollocationOperatorMatrices, BasisError> {
    // Specialized Matérn operator assembly using explicit half-integer formulas:
    // - one exp(-a) and small polynomials per pair,
    // - NaN-safe phi'(r)/r without dividing by r for nu>=3/2,
    // - exact Hessian rows for the stiffness operator, not just the Laplacian,
    // - the triangular factor of the third-derivative rows when the kernel
    //   admits that operator (nu>=5/2, under either metric).
    let p = centers.nrows();
    let d = centers.ncols();
    let row_scales = if let Some(w) = collocationweights {
        if w.len() != p {
            crate::bail_dim_basis!(
                "collocation weight length mismatch: got {}, expected {p}",
                w.len()
            );
        }
        let mut out = Vec::with_capacity(p);
        for &wk in w {
            if !wk.is_finite() || wk < 0.0 {
                crate::bail_invalid_basis!(
                    "collocation weights must be finite and non-negative; got {wk}"
                );
            }
            out.push(wk.sqrt());
        }
        out
    } else {
        vec![1.0; p]
    };
    let mut d0_raw = Array2::<f64>::zeros((p, p));
    let mut d1_raw = Array2::<f64>::zeros((p * d, p));
    let mut d2_raw = Array2::<f64>::zeros((p * d * d, p));
    let metric_weights = aniso_log_scales.map(centered_aniso_metric_weights);
    let decay = nearest_decay(centers, aniso_log_scales, length_scale, nu);
    // Row blocks are independent: output rows [k] in d0, [k*d..(k+1)*d] in d1,
    // and [k*d*d..(k+1)*d*d] in d2 are disjoint for each collocation row k.
    // Keep small assemblies serial to avoid Rayon scheduling overhead.
    const MATERN_COLLOCATION_PAR_WORK_THRESHOLD: usize = 32_768;
    const MATERN_COLLOCATION_ROW_BLOCK: usize = 32;
    let assembly_work = p
        .saturating_mul(p)
        .saturating_mul(d.max(1))
        .saturating_mul(d.max(1));
    let row_block_size = MATERN_COLLOCATION_ROW_BLOCK.min(p.max(1));
    let assemble_chunk = |ci: usize,
                          mut d0_chunk: ArrayViewMut2<'_, f64>,
                          mut d1_chunk: ArrayViewMut2<'_, f64>,
                          mut d2_chunk: ArrayViewMut2<'_, f64>|
     -> Result<(), BasisError> {
        let chunk_start = ci * row_block_size;
        for local_k in 0..d0_chunk.nrows() {
            let k = chunk_start + local_k;
            let scale_k = row_scales[k];
            for j in 0..p {
                // Distance: anisotropic r = |Ah| when eta present, isotropic |h| otherwise.
                let r = center_distance(centers, k, j, aniso_log_scales);
                if matches!(nu, MaternNu::Half) && r == 0.0 && d > 1 {
                    crate::bail_invalid_basis!(
                        "Matérn nu=1/2 has singular Laplacian at center collisions for d>1; choose nu>=3/2 or avoid collocation at centers"
                    );
                }
                let (phi, _, phi_rr, phi_r_over_r) =
                    if matches!(nu, MaternNu::Half) && r == 0.0 && d == 1 {
                        // In 1D: Delta phi = phi'' and the singular phi'/r term is absent.
                        let s = 1.0 / length_scale;
                        let e = 1.0;
                        (e, -s * e, s * s * e, 0.0)
                    } else {
                        matern_kernel_radial_tripletwith_safe_ratio(r, length_scale, nu)?
                    };
                d0_chunk[[local_k, j]] = scale_k * phi;
                // Zero at a coincidence, and without the decay that all other entries share.
                if r > 0.0 {
                    let (_, ratio, _, _, _) =
                        matern_aniso_extended_radial_scalars(r, length_scale, nu, decay)?;
                    for c in 0..d {
                        let delta = centers[[k, c]] - centers[[j, c]];
                        let axis_scale = metric_weights.as_ref().map(|w| w[c]).unwrap_or(1.0);
                        d1_chunk[[local_k * d + c, j]] = scale_k * ratio * axis_scale * delta;
                    }
                }
                // The mixed Hessian term `(φ'' − φ'/r)·(w_a h_a/r)(w_b h_b/r)` is formed
                // from unit-vector components, never through `1/r²`: its limit at a
                // coincidence is zero, and `r²` underflows long before `r` does.
                let curvature = phi_rr - phi_r_over_r;
                let inverse_r = if r > 0.0 { 1.0 / r } else { 0.0 };
                for a in 0..d {
                    let h_a = centers[[k, a]] - centers[[j, a]];
                    let w_a = metric_weights.as_ref().map(|w| w[a]).unwrap_or(1.0);
                    for b in 0..d {
                        let h_b = centers[[k, b]] - centers[[j, b]];
                        let w_b = metric_weights.as_ref().map(|w| w[b]).unwrap_or(1.0);
                        let diagonal = if a == b { phi_r_over_r * w_a } else { 0.0 };
                        let mixed =
                            curvature * (w_a * h_a * inverse_r) * (w_b * h_b * inverse_r);
                        let row = (local_k * d + a) * d + b;
                        d2_chunk[[row, j]] = scale_k * (diagonal + mixed);
                    }
                }
                if !d0_chunk[[local_k, j]].is_finite()
                    || ((local_k * d * d)..((local_k + 1) * d * d))
                        .any(|row| !d2_chunk[[row, j]].is_finite())
                {
                    crate::bail_invalid_basis!(
                        "non-finite Matérn collocation operator entry at row={k}, col={j}, r={r}, nu={nu:?}"
                    );
                }
            }
        }
        Ok(())
    };
    if d == 0 && p > 0 {
        for k in 0..p {
            let scale_k = row_scales[k];
            for j in 0..p {
                let phi = matern_kernel_from_distance(0.0, length_scale, nu)?;
                d0_raw[[k, j]] = scale_k * phi;
                if !d0_raw[[k, j]].is_finite() {
                    crate::bail_invalid_basis!(
                        "non-finite Matérn collocation operator entry at row={k}, col={j}, r=0, nu={nu:?}"
                    );
                }
            }
        }
    } else if assembly_work >= MATERN_COLLOCATION_PAR_WORK_THRESHOLD && p > 1 {
        d0_raw
            .axis_chunks_iter_mut(Axis(0), row_block_size)
            .into_par_iter()
            .zip(
                d1_raw
                    .axis_chunks_iter_mut(Axis(0), row_block_size * d)
                    .into_par_iter(),
            )
            .zip(
                d2_raw
                    .axis_chunks_iter_mut(Axis(0), row_block_size * d * d)
                    .into_par_iter(),
            )
            .enumerate()
            .try_for_each(|(ci, ((d0_chunk, d1_chunk), d2_chunk))| {
                assemble_chunk(ci, d0_chunk, d1_chunk, d2_chunk)
            })?;
    } else if p > 0 {
        d0_raw
            .axis_chunks_iter_mut(Axis(0), row_block_size)
            .zip(d1_raw.axis_chunks_iter_mut(Axis(0), row_block_size * d))
            .zip(d2_raw.axis_chunks_iter_mut(Axis(0), row_block_size * d * d))
            .enumerate()
            .try_for_each(|(ci, ((d0_chunk, d1_chunk), d2_chunk))| {
                assemble_chunk(ci, d0_chunk, d1_chunk, d2_chunk)
            })?;
    }
    // Admission of the third-order operator depends on ν alone: the anisotropic metric
    // only rescales it, and the η-derivative path
    // (`build_matern_operator_penalty_aniso_derivatives`) carries the same block, so the
    // penalty topology is one function of (ν, d) at every η (#2953).
    let d3 = (nu.admits_third_order_operator() && d > 0)
        .then(|| {
            matern_third_order_operator(
                centers,
                &row_scales,
                length_scale,
                nu,
                include_intercept,
                identifiability_transform,
                aniso_log_scales,
                decay,
            )
        })
        .transpose()?;
    let (d0_kernel, d1_kernel, d2_kernel) = if let Some(z) = identifiability_transform {
        (fast_ab(&d0_raw, &z), fast_ab(&d1_raw, &z), fast_ab(&d2_raw, &z))
    } else {
        (d0_raw, d1_raw, d2_raw)
    };
    let p_colloc = centers.nrows();
    let dim = centers.ncols();
    let kernel_cols = d0_kernel.ncols();
    let total_cols = kernel_cols + usize::from(include_intercept);
    let mut d0 = Array2::<f64>::zeros((p_colloc, total_cols));
    let mut d1 = Array2::<f64>::zeros((p_colloc * dim, total_cols));
    let mut d2 = Array2::<f64>::zeros((p_colloc * dim * dim, total_cols));
    d0.slice_mut(s![.., 0..kernel_cols]).assign(&d0_kernel);
    d1.slice_mut(s![.., 0..kernel_cols]).assign(&d1_kernel);
    d2.slice_mut(s![.., 0..kernel_cols]).assign(&d2_kernel);
    if include_intercept {
        for (k, &scale_k) in row_scales.iter().enumerate() {
            d0[[k, kernel_cols]] = scale_k;
        }
    }
    Ok(CollocationOperatorMatrices {
        d0,
        d1,
        d2,
        d3,
        collocation_points: centers.to_owned(),
        kernel_nullspace_transform: None,
        polynomial_block_cols: usize::from(include_intercept),
        kernel_amplification: 1.0,
        decay,
    })
}

#[cfg(test)]
mod third_order_operator_tests {
    use super::*;

    /// Entry `∂³φ/∂x_a∂x_b∂x_c` of the collocated third-derivative operator of an
    /// isotropic radial kernel `φ(r)`, `r = |h|`, `h = x − c`. With `q = φ'(r)/r`
    /// and `t = q'(r)/r = (φ'' − q)/r²`, the Hessian is `δ_bc q + h_b h_c t`, so
    ///   ∂³φ/∂x_a∂x_b∂x_c = t·(δ_ab h_c + δ_ac h_b + δ_bc h_a) + (t'(r)/r)·h_a h_b h_c.
    /// Every term carries a displacement factor and `|h_a h_b h_c|/r ≤ r²`, so the
    /// entry is 0 at a coincident center. Production folds the operator's symmetric
    /// rows into a triangular factor; this entry is its oracle.
    fn third_derivative_operator_entry(
        t: f64,
        t_r: f64,
        r: f64,
        h: &[f64],
        axis_a: usize,
        axis_b: usize,
        axis_c: usize,
    ) -> f64 {
        if r <= 0.0 {
            return 0.0;
        }
        let kron = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
        t * (kron(axis_a, axis_b) * h[axis_c]
            + kron(axis_a, axis_c) * h[axis_b]
            + kron(axis_b, axis_c) * h[axis_a])
            + (t_r / r) * h[axis_a] * h[axis_b] * h[axis_c]
    }

    fn centers_2d() -> Array2<f64> {
        ndarray::array![
            [0.0, 0.0],
            [0.7, 0.1],
            [0.2, 0.9],
            [1.1, 0.8],
            [0.5, 0.45]
        ]
    }

    /// The collocated third-derivative rows are the axis derivatives of the
    /// collocated Hessian rows: central differences of `∂²φ/∂x_b∂x_c` in the
    /// collocation point along `x_a` reproduce `∂³φ/∂x_a∂x_b∂x_c`.
    #[test]
    fn third_order_rows_differentiate_the_hessian_rows() {
        let length_scale = 0.8;
        let centers = centers_2d();
        let d = centers.ncols();
        for nu in [
            MaternNu::FiveHalves,
            MaternNu::SevenHalves,
            MaternNu::NineHalves,
        ] {
            let hessian = |x: &[f64; 2], col: usize, b: usize, c: usize| -> f64 {
                let h: Vec<f64> = (0..d).map(|axis| x[axis] - centers[[col, axis]]).collect();
                let r = stable_euclidean_norm(h.iter().copied());
                let (_, q, t, _, _) = matern_aniso_extended_radial_scalars(r, length_scale, nu, 0.0)
                    .expect("Matérn radial scalars");
                hessian_operator_entry(q, t, h[b], h[c], 1.0, 1.0, b, c)
            };
            let x0 = [0.35, 0.6];
            let step = 1e-5;
            for col in 0..centers.nrows() {
                let h: Vec<f64> = (0..d).map(|axis| x0[axis] - centers[[col, axis]]).collect();
                let r = stable_euclidean_norm(h.iter().copied());
                let (_, _, t, t_r, _) =
                    matern_aniso_extended_radial_scalars(r, length_scale, nu, 0.0)
                        .expect("Matérn radial scalars");
                for a in 0..d {
                    for b in 0..d {
                        for c in 0..d {
                            let mut xp = x0;
                            xp[a] += step;
                            let mut xm = x0;
                            xm[a] -= step;
                            let fd = (hessian(&xp, col, b, c) - hessian(&xm, col, b, c))
                                / (2.0 * step);
                            let analytic = third_derivative_operator_entry(t, t_r, r, &h, a, b, c);
                            assert!(
                                (fd - analytic).abs() <= 1e-5 * (1.0 + analytic.abs()),
                                "nu={nu:?} center={col} axes=({a},{b},{c}): \
                                 fd={fd:.9e} analytic={analytic:.9e}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The factor's Gram equals `D₃ᵀD₃` of the materialized third-derivative
    /// operator built entry by entry.
    #[test]
    fn third_order_gram_matches_the_materialized_operator() {
        let centers = centers_2d();
        let (p, d) = centers.dim();
        let length_scale = 0.8;
        for nu in [
            MaternNu::FiveHalves,
            MaternNu::SevenHalves,
            MaternNu::NineHalves,
        ] {
            let mut operator = Array2::<f64>::zeros((p * d * d * d, p));
            for k in 0..p {
                for j in 0..p {
                    let h: Vec<f64> = (0..d).map(|c| centers[[k, c]] - centers[[j, c]]).collect();
                    let r = stable_euclidean_norm(h.iter().copied());
                    let (_, _, t, t_r, _) =
                        matern_aniso_extended_radial_scalars(r, length_scale, nu, 0.0)
                            .expect("Matérn radial scalars");
                    for a in 0..d {
                        for b in 0..d {
                            for c in 0..d {
                                operator[[((k * d + a) * d + b) * d + c, j]] =
                                    third_derivative_operator_entry(t, t_r, r, &h, a, b, c);
                            }
                        }
                    }
                }
            }
            let materialized = operator.t().dot(&operator);
            let ops = build_matern_collocation_operator_matrices(
                centers.view(),
                None,
                length_scale,
                nu,
                false,
                None,
                None,
            )
            .expect("Matérn collocation operators");
            let whole = (-2.0 * ops.decay).exp();
            let gram = fast_ata(&ops.d3.expect("ν ≥ 5/2 admits the third-order operator")) * whole;
            let gap = (&gram - &materialized).iter().map(|v| v * v).sum::<f64>().sqrt();
            let scale = materialized.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(
                gap <= 1e-12 * scale,
                "nu={nu:?}: the factor's Gram differs from D₃ᵀD₃ by {gap:.3e} (scale {scale:.3e})"
            );
        }
    }

    /// The third-order penalty holds at every length scale. A transform that removes the
    /// linear functions removes the operator's leading part at a long one, and the penalty, a
    /// small difference of the Gram's entries when it was formed from the Gram, was refused as
    /// indefinite. At a very short one all entries of the operator are too small for `f64`, and
    /// between the two they lose digits; the penalty has a limit there, which keeps the nearest
    /// pairs of centers alone.
    #[test]
    fn the_third_order_penalty_holds_at_any_length_scale() {
        let centers = Array2::from_shape_fn((25, 2), |(i, axis)| {
            let (row, col) = (i / 5, i % 5);
            [row as f64 + 0.1 * (col as f64).sin(), col as f64 + 0.2 * (row as f64).cos()][axis]
        });
        let (p, d) = centers.dim();
        let linear = polynomial_block_from_order(centers.view(), DuchonNullspaceOrder::Linear);
        let z = kernel_constraint_nullspace_from_matrix(linear.view()).expect("a transform");
        for nu in [
            MaternNu::FiveHalves,
            MaternNu::SevenHalves,
            MaternNu::NineHalves,
        ] {
            let losing_digits = nearest_decay(centers.view(), None, 1.0, nu) / 720.0;
            for length_scale in [1e-4, losing_digits, 0.3, 3.0, 100.0, 1000.0] {
                let decay = nearest_decay(centers.view(), None, length_scale, nu);
                let candidates = build_matern_operator_penalty_candidates(
                    centers.view(),
                    length_scale,
                    nu,
                    true,
                    Some(&z),
                    None,
                )
                .expect("Matérn operator penalties");
                let penalty = candidates.last().expect("the third-order penalty");
                assert_eq!(penalty.source, PenaltySource::OperatorThirdOrder);
                let mut operator = Array2::<f64>::zeros((p * d * d * d, p));
                for ((row, j), value) in operator.indexed_iter_mut() {
                    let k = row / (d * d * d);
                    let h: Vec<f64> = (0..d).map(|c| centers[[k, c]] - centers[[j, c]]).collect();
                    let r = stable_euclidean_norm(h.iter().copied());
                    if r == 0.0 {
                        continue;
                    }
                    let (_, _, t, t_r, _) =
                        matern_aniso_extended_radial_scalars(r, length_scale, nu, decay)
                            .expect("Matérn radial scalars");
                    *value = third_derivative_operator_entry(
                        t, t_r, r, &h, row / (d * d) % d, row / d % d, row % d,
                    );
                }
                let built = penalty.matrix.dense();
                let gap_to = |operator: &Array2<f64>| {
                    let kernel = operator.dot(&z);
                    let expected = normalize_penalty(&symmetrize(&kernel.t().dot(&kernel))).0;
                    (&built.slice(s![..z.ncols(), ..z.ncols()]) - &expected)
                        .iter()
                        .fold(0.0_f64, |held, value| held.max(value.abs()))
                };
                let gap = gap_to(&operator);
                assert!(gap <= 1e-9, "nu={nu:?}, length scale {length_scale}: gap {gap:.3e}");
                assert!(built.column(z.ncols()).iter().all(|&value| value == 0.0));
                if length_scale == 1e-4 {
                    // The nearest pairs are the second and third center of each row of the grid.
                    let nearest = Array2::from_shape_fn((p, p), |(i, j)| {
                        if i == j && matches!(i % 5, 1 | 2) { 1.0 } else { 0.0 }
                    });
                    let gap = gap_to(&nearest);
                    assert!(gap <= 1e-9, "nu={nu:?}: gap to the limit {gap:.3e}");
                }
            }
        }
    }

    /// The κ-derivative builder carries the third-order block last, and its
    /// ψ-derivatives match central differences of the forward third-order
    /// penalty in ψ = −log ℓ, under the isotropic metric and an anisotropic one
    /// (#2953).
    #[test]
    fn third_order_penalty_psi_derivatives_match_the_forward_penalty() {
        let centers = centers_2d();
        let length_scale: f64 = 0.8;
        let nu = MaternNu::FiveHalves;
        let eta = [0.3, -0.3];
        for aniso in [None, Some(&eta[..])] {
            let third_order_penalty = |ell: f64| -> Array2<f64> {
                let ops = build_matern_collocation_operator_matrices(
                    centers.view(),
                    None,
                    ell,
                    nu,
                    false,
                    None,
                    aniso,
                )
                .expect("Matérn collocation operators");
                let gram = fast_ata(&ops.d3.expect("ν = 5/2 admits the third-order operator"));
                normalize_penalty(&symmetrize(&gram)).0
            };
            let (first, second) = build_matern_operator_penalty_psi_derivatives(
                centers.view(),
                length_scale,
                nu,
                false,
                None,
                aniso,
            )
            .expect("Matérn ψ-derivatives");
            assert_eq!(first.len(), 4, "{aniso:?}: mass, tension, stiffness and third-order blocks");
            assert_eq!(second.len(), 4, "{aniso:?}: mass, tension, stiffness and third-order blocks");
            let psi0 = -length_scale.ln();
            let step = 1e-4;
            let plus = third_order_penalty((-(psi0 + step)).exp());
            let minus = third_order_penalty((-(psi0 - step)).exp());
            let center = third_order_penalty(length_scale);
            let fd_first = (&plus - &minus) / (2.0 * step);
            let fd_second = (&plus - &(&center * 2.0) + &minus) / (step * step);
            let relative = |analytic: &Array2<f64>, reference: &Array2<f64>| -> f64 {
                let gap = (analytic - reference).iter().map(|v| v * v).sum::<f64>().sqrt();
                let scale = reference.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
                gap / scale
            };
            let first_gap = relative(&first[3], &fd_first);
            let second_gap = relative(&second[3], &fd_second);
            assert!(first_gap < 1e-5, "{aniso:?} ∂S₃/∂ψ mismatch: relative gap {first_gap:.3e}");
            assert!(second_gap < 1e-3, "{aniso:?} ∂²S₃/∂ψ² mismatch: relative gap {second_gap:.3e}");
        }
    }

    /// Only smooth kernels (ν ≥ 5/2) carry the third-order operator, and the
    /// penalty topology is one function of (ν, d): an anisotropic metric
    /// rescales the operator but never removes it (#2953). The η-derivative
    /// builder carries the same four blocks.
    #[test]
    fn the_penalty_topology_does_not_depend_on_the_metric_2953() {
        let centers = centers_2d();
        let eta = [0.2, -0.2];
        let sources = |nu: MaternNu, aniso: Option<&[f64]>| -> Vec<PenaltySource> {
            build_matern_operator_penalty_candidates(centers.view(), 0.8, nu, false, None, aniso)
                .expect("Matérn operator candidates")
                .into_iter()
                .map(|candidate| candidate.source)
                .collect()
        };
        assert!(!sources(MaternNu::ThreeHalves, None).contains(&PenaltySource::OperatorThirdOrder));
        assert_eq!(
            sources(MaternNu::ThreeHalves, None),
            sources(MaternNu::ThreeHalves, Some(&eta)),
            "nu=3/2: the metric must not change the topology"
        );
        for nu in [
            MaternNu::FiveHalves,
            MaternNu::SevenHalves,
            MaternNu::NineHalves,
        ] {
            assert_eq!(
                sources(nu, None).last(),
                Some(&PenaltySource::OperatorThirdOrder),
                "nu={nu:?}"
            );
            assert_eq!(
                sources(nu, None),
                sources(nu, Some(&eta)),
                "nu={nu:?}: the metric must not change the topology"
            );
            let (per_axis, _, _) =
                build_matern_operator_penalty_aniso_derivatives(centers.view(), 0.8, nu, false, None, &eta)
                    .expect("Matérn η-derivatives");
            for (axis, (first, second)) in per_axis.iter().enumerate() {
                assert_eq!(first.len(), 4, "nu={nu:?} axis {axis}: four first-derivative blocks");
                assert_eq!(second.len(), 4, "nu={nu:?} axis {axis}: four second-derivative blocks");
            }
        }
    }

    /// The metric third-derivative entry is the isotropic one in the warped
    /// coordinates: with `y = A h`, `A = diag(√w)`, `∂/∂x_a = A_aa ∂/∂y_a`, so
    /// `T_abc(h; w) = √(w_a w_b w_c)·T^iso_abc(y)` at `r = |y|`.
    fn metric_entry_oracle(
        t: f64,
        t_r: f64,
        h: &[f64],
        weights: &[f64],
        axes: [usize; 3],
    ) -> f64 {
        let y: Vec<f64> = h.iter().zip(weights).map(|(h, w)| w.sqrt() * h).collect();
        let r = stable_euclidean_norm(y.iter().copied());
        let [a, b, c] = axes;
        (weights[a] * weights[b] * weights[c]).sqrt()
            * third_derivative_operator_entry(t, t_r, r, &y, a, b, c)
    }

    /// Production's metric entry (`ThirdOrderMetricEntry`) and the forward
    /// builder's metric factor both equal the change-of-variables
    /// oracle, entry by entry and as `D₃ᵀD₃` of the materialized operator.
    #[test]
    fn the_metric_third_order_operator_is_the_rescaled_isotropic_one_2953() {
        let centers = centers_2d();
        let (p, d) = centers.dim();
        let length_scale = 0.8;
        let eta = [0.3, -0.3];
        let weights = centered_aniso_metric_weights(&eta);
        for nu in [
            MaternNu::FiveHalves,
            MaternNu::SevenHalves,
            MaternNu::NineHalves,
        ] {
            let mut operator = Array2::<f64>::zeros((p * d * d * d, p));
            for k in 0..p {
                for j in 0..p {
                    let h: Vec<f64> = (0..d).map(|c| centers[[k, c]] - centers[[j, c]]).collect();
                    let r = aniso_distance_and_components(
                        centers.row(k).as_slice().expect("contiguous row"),
                        centers.row(j).as_slice().expect("contiguous row"),
                        &eta,
                    )
                    .0;
                    let (_, _, t, t_r, t_rr) =
                        matern_aniso_extended_radial_scalars(r, length_scale, nu, 0.0)
                            .expect("Matérn radial scalars");
                    let t_rrr =
                        matern_third_order_t_rrr(r, length_scale, nu, 0.0).expect("ν ≥ 5/2");
                    let radial = ThirdOrderMetricRadial::new(r, t, t_r, t_rr, t_rrr);
                    for a in 0..d {
                        for b in 0..d {
                            for c in 0..d {
                                let oracle = metric_entry_oracle(t, t_r, &h, &weights, [a, b, c]);
                                let entry = radial
                                    .value_of(&ThirdOrderMetricEntry::new([a, b, c], &h, &weights));
                                assert!(
                                    (entry - oracle).abs() <= 1e-12 * (1.0 + oracle.abs()),
                                    "nu={nu:?} ({k},{j}) axes=({a},{b},{c}): entry={entry:.12e} \
                                     oracle={oracle:.12e}"
                                );
                                operator[[((k * d + a) * d + b) * d + c, j]] = oracle;
                            }
                        }
                    }
                }
            }
            let materialized = operator.t().dot(&operator);
            let ops = build_matern_collocation_operator_matrices(
                centers.view(),
                None,
                length_scale,
                nu,
                false,
                None,
                Some(&eta),
            )
            .expect("Matérn collocation operators");
            let whole = (-2.0 * ops.decay).exp();
            let gram =
                fast_ata(&ops.d3.expect("the metric keeps the third-order operator")) * whole;
            let gap = (&gram - &materialized).iter().map(|v| v * v).sum::<f64>().sqrt();
            let scale = materialized.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(
                gap <= 1e-12 * scale,
                "nu={nu:?}: the metric factor's Gram differs from D₃ᵀD₃ by {gap:.3e} (scale {scale:.3e})"
            );
        }
    }

    /// At η = 0 the anisotropic term is the isotropic one, so its third-order
    /// Gram must be too.
    #[test]
    fn the_third_order_gram_is_continuous_at_the_isotropic_metric_2953() {
        let centers = centers_2d();
        for nu in [
            MaternNu::FiveHalves,
            MaternNu::SevenHalves,
            MaternNu::NineHalves,
        ] {
            let gram = |aniso: Option<&[f64]>| {
                fast_ata(
                    &build_matern_collocation_operator_matrices(
                        centers.view(),
                        None,
                        0.8,
                        nu,
                        false,
                        None,
                        aniso,
                    )
                    .expect("Matérn collocation operators")
                    .d3
                    .expect("ν ≥ 5/2 admits the third-order operator"),
                )
            };
            let isotropic = gram(None);
            let unit_metric = gram(Some(&[0.0, 0.0]));
            let gap = (&unit_metric - &isotropic).iter().map(|v| v * v).sum::<f64>().sqrt();
            let scale = isotropic.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(
                gap <= 1e-13 * scale,
                "nu={nu:?}: unit-metric Gram differs from the isotropic one by {gap:.3e} (scale {scale:.3e})"
            );
        }
    }

    /// Moving the weights of all axes together is moving the length scale. The per-axis
    /// derivatives therefore sum to those in `ψ = ln κ`, also where the decay to the nearest
    /// center is too small for `f64`.
    #[test]
    fn the_metric_derivatives_sum_to_those_of_the_length_scale() {
        let centers = centers_2d();
        let eta = [0.25, -0.25];
        for nu in [
            MaternNu::FiveHalves,
            MaternNu::SevenHalves,
            MaternNu::NineHalves,
        ] {
            for decay in [2.0, 200.0, 720.0, 5000.0] {
                let length_scale = nearest_decay(centers.view(), Some(&eta), 1.0, nu) / decay;
                let (first, second) = build_matern_operator_penalty_psi_derivatives(
                    centers.view(),
                    length_scale,
                    nu,
                    false,
                    None,
                    Some(&eta),
                )
                .expect("Matérn ψ-derivatives");
                let (per_axis, _, cross) = build_matern_operator_penalty_aniso_derivatives(
                    centers.view(),
                    length_scale,
                    nu,
                    false,
                    None,
                    &eta,
                )
                .expect("Matérn η-derivatives");
                let cross = cross.evaluate(0, 1).expect("Matérn cross η-derivatives");
                assert_eq!([first.len(), per_axis[0].0.len(), cross.len()], [4; 3]);
                for block in 0..4 {
                    let first_sum = &per_axis[0].0[block] + &per_axis[1].0[block];
                    let second_sum =
                        &per_axis[0].1[block] + &per_axis[1].1[block] + &cross[block] * 2.0;
                    // Each derivative brings the exponent down once, and its rounding with it.
                    for (order, sum, whole) in
                        [(1, first_sum, &first[block]), (2, second_sum, &second[block])]
                    {
                        let gap = (&sum - whole).iter().fold(0.0_f64, |held, v| held.max(v.abs()));
                        assert!(
                            gap <= 1e-12 * (1.0 + decay).powi(order),
                            "nu={nu:?}, decay {decay}, block {block}, order {order}: {gap:.3e}"
                        );
                    }
                }
            }
        }
    }

    /// The η-derivative builder's blocks (per-axis first and second, and the
    /// cross pair) match central differences of the normalized forward
    /// penalties in the metric's log weights, for every operator the builder
    /// carries: mass `D₀ = φ`, tension `D₁ = ∂φ/∂x_b = q w_b h_b`, stiffness
    /// `D₂ = ∂²φ/∂x_b∂x_c` and the third-order block. The reference penalties
    /// take the weights `e^{2η}` as given, which is the builder's derivative
    /// convention (`s_a = w_a h_a²`, the raw optimizer coordinate of gam#1376);
    /// at the centred base point they are the forward builder's weights.
    #[test]
    fn the_third_order_eta_derivatives_match_central_differences_2953() {
        let centers = centers_2d();
        let (p, d) = centers.dim();
        let length_scale = 0.8;
        let eta0 = [0.25, -0.25];
        let block_names = ["S₀ (mass)", "S₁ (tension)", "S₂ (stiffness)", "S₃ (third order)"];
        for nu in [MaternNu::FiveHalves, MaternNu::SevenHalves] {
            let penalty = |eta: [f64; 2]| -> Vec<Array2<f64>> {
                let weights: Vec<f64> = eta.iter().map(|value| (2.0 * value).exp()).collect();
                let mut mass = Array2::<f64>::zeros((p, p));
                let mut tension = Array2::<f64>::zeros((p * d, p));
                let mut stiffness = Array2::<f64>::zeros((p * d * d, p));
                let mut third_order = Array2::<f64>::zeros((p * d * d * d, p));
                for k in 0..p {
                    for j in 0..p {
                        let h: Vec<f64> =
                            (0..d).map(|c| centers[[k, c]] - centers[[j, c]]).collect();
                        let r =
                            stable_euclidean_norm((0..d).map(|c| weights[c].sqrt() * h[c]));
                        let (phi, q, t, t_r, _) =
                            matern_aniso_extended_radial_scalars(r, length_scale, nu, 0.0)
                                .expect("Matérn radial scalars");
                        mass[[k, j]] = phi;
                        for b in 0..d {
                            tension[[k * d + b, j]] = q * weights[b] * h[b];
                            for c in 0..d {
                                let row = (k * d + b) * d + c;
                                stiffness[[row, j]] = hessian_operator_entry(
                                    q, t, h[b], h[c], weights[b], weights[c], b, c,
                                );
                                for a in 0..d {
                                    third_order[[row * d + a, j]] =
                                        metric_entry_oracle(t, t_r, &h, &weights, [a, b, c]);
                                }
                            }
                        }
                    }
                }
                let operator_penalty = |operator: &Array2<f64>| {
                    normalize_penalty(&symmetrize(&operator.t().dot(operator))).0
                };
                [mass, tension, stiffness, third_order].iter().map(operator_penalty).collect()
            };
            let (per_axis, _, cross) = build_matern_operator_penalty_aniso_derivatives(
                centers.view(),
                length_scale,
                nu,
                false,
                None,
                &eta0,
            )
            .expect("Matérn η-derivatives");
            let relative = |analytic: &Array2<f64>, reference: &Array2<f64>| -> f64 {
                let gap = (analytic - reference).iter().map(|v| v * v).sum::<f64>().sqrt();
                let scale = reference.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
                gap / scale
            };
            let step = 1e-4;
            let shifted = |moves: &[(usize, f64)]| {
                let mut eta = eta0;
                for &(axis, delta) in moves {
                    eta[axis] += delta;
                }
                penalty(eta)
            };
            let center = penalty(eta0);
            for axis in 0..d {
                let plus = shifted(&[(axis, step)]);
                let minus = shifted(&[(axis, -step)]);
                let (first, second) = &per_axis[axis];
                assert_eq!(first.len(), 4, "nu={nu:?}: mass, tension, stiffness and third order");
                for (block, name) in block_names.iter().enumerate() {
                    let fd_first = (&plus[block] - &minus[block]) / (2.0 * step);
                    let fd_second = (&plus[block] - &(&center[block] * 2.0) + &minus[block])
                        / (step * step);
                    let first_gap = relative(&first[block], &fd_first);
                    let second_gap = relative(&second[block], &fd_second);
                    assert!(
                        first_gap < 1e-5,
                        "nu={nu:?} ∂{name}/∂η_{axis} mismatch: relative gap {first_gap:.3e}"
                    );
                    assert!(
                        second_gap < 1e-3,
                        "nu={nu:?} ∂²{name}/∂η_{axis}² mismatch: relative gap {second_gap:.3e}"
                    );
                }
            }
            let corners = [
                shifted(&[(0, step), (1, step)]),
                shifted(&[(0, step), (1, -step)]),
                shifted(&[(0, -step), (1, step)]),
                shifted(&[(0, -step), (1, -step)]),
            ];
            let analytic_cross = cross.evaluate(0, 1).expect("Matérn cross η-derivatives");
            assert_eq!(analytic_cross.len(), 4, "nu={nu:?}: four cross blocks");
            for (block, name) in block_names.iter().enumerate() {
                let fd_cross = (&corners[0][block] - &corners[1][block] - &corners[2][block]
                    + &corners[3][block])
                    / (4.0 * step * step);
                let cross_gap = relative(&analytic_cross[block], &fd_cross);
                assert!(
                    cross_gap < 1e-3,
                    "nu={nu:?} ∂²{name}/∂η₀∂η₁ mismatch: relative gap {cross_gap:.3e}"
                );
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

    fn norm(matrix: &Array2<f64>) -> f64 {
        stable_euclidean_norm(matrix.iter().copied())
    }

    /// `√(2ν)/ℓ` times the distance of the nearest centers. The entries of `D` are about `exp(−x)`:
    /// the norm of its Gram leaves the range of `f64` from about 186 on, the Gram from about
    /// 354, `D` itself at 745.
    const DECAYS: [f64; 9] = [40.0, 120.0, 185.0, 190.0, 250.0, 352.0, 357.0, 500.0, 700.0];

    /// Every penalty of a Matérn smooth has norm 1 and the derivatives its value has, at every
    /// length scale a search can visit (#979). The gaps between the centers differ by little,
    /// so their ratios still move at the shortest length scale.
    #[test]
    fn a_matern_penalty_and_its_derivatives_hold_at_every_length_scale_979() {
        let centers = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 2.003, 3.001]).expect("shape");
        let nu = MaternNu::FiveHalves;
        for decay in DECAYS {
            let psi = (decay / 5.0_f64.sqrt()).ln();
            let value = |psi: f64| -> Vec<Array2<f64>> {
                build_matern_operator_penalty_candidates(centers.view(), (-psi).exp(), nu, false, None, None)
                    .expect("penalties")
                    .iter()
                    .map(|candidate| candidate.matrix.dense().to_owned())
                    .collect()
            };
            let derivatives = |psi: f64| {
                build_matern_operator_penalty_psi_derivatives(centers.view(), (-psi).exp(), nu, false, None, None)
                    .expect("derivatives")
            };
            let step = 1e-4;
            let (low, middle, high) = (value(psi - step), value(psi), value(psi + step));
            let (first, second) = derivatives(psi);
            let (first_low, first_high) = (derivatives(psi - step).0, derivatives(psi + step).0);
            assert_eq!((middle.len(), first.len(), second.len()), (4, 4, 4), "decay {decay}");
            for block in 0..4 {
                let size = norm(&middle[block]);
                assert!((size - 1.0).abs() < 1e-12, "decay {decay}, block {block}: norm {size}");
                for (name, exact, difference) in [
                    ("first", &first[block], (&high[block] - &low[block]) / (2.0 * step)),
                    ("second", &second[block], (&first_high[block] - &first_low[block]) / (2.0 * step)),
                ] {
                    let gap = norm(&(exact - &difference));
                    assert!(
                        gap < 1e-5 * (1.0 + norm(&difference)),
                        "decay {decay}, block {block}: the {name} derivative is off by {gap:.3e} of {:.3e}",
                        norm(&difference)
                    );
                }
            }
            // Not a comparison of zeros: the tension penalty and the third-order one move.
            assert!(decay < 100.0 || (norm(&first[1]) > 1e-3 && norm(&first[3]) > 1e-3), "decay {decay}");
        }
    }

    /// Stretching all axes alike is a change of the length scale. So the sums of the anisotropic
    /// derivatives over the axes are the isotropic ones, at every length scale.
    #[test]
    fn the_anisotropic_derivatives_add_up_to_the_isotropic_ones_979() {
        let centers = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.001, 0.002, 1.003, 1.001, 0.998, 2.002, 0.003],
        )
        .expect("shape");
        let nu = MaternNu::FiveHalves;
        for decay in DECAYS {
            let length_scale = 5.0_f64.sqrt() / decay;
            let (first, second) =
                build_matern_operator_penalty_psi_derivatives(centers.view(), length_scale, nu, false, None, None)
                    .expect("isotropic derivatives");
            let (per_axis, pairs, cross) =
                build_matern_operator_penalty_aniso_derivatives(centers.view(), length_scale, nu, false, None, &[0.0, 0.0])
                    .expect("anisotropic derivatives");
            assert_eq!(pairs, vec![(0, 1)]);
            let cross = cross.evaluate(0, 1).expect("cross derivatives");
            assert_eq!((first.len(), cross.len()), (4, 4), "decay {decay}");
            for block in 0..4 {
                let sum = &per_axis[0].0[block] + &per_axis[1].0[block];
                let gap = norm(&(&sum - &first[block]));
                assert!(gap < 1e-8, "decay {decay}, block {block}: first derivatives differ by {gap:.3e}");
                let sum = &per_axis[0].1[block] + &per_axis[1].1[block] + 2.0 * &cross[block];
                let gap = norm(&(&sum - &second[block]));
                assert!(gap < 1e-5, "decay {decay}, block {block}: second derivatives differ by {gap:.3e}");
            }
        }
    }
}

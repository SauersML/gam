use super::*;

use gam_linalg::faer_ndarray::FaerSvd;

/// Generate a B-spline knot vector spanning a 1-D seed sample.
///
/// Family-agnostic knot-generation helper relocated DOWN into `gam-terms`
/// under #1521 (was `gam_models::wiggle::initializewiggle_knots_from_seed`): it
/// only drives the basis builder's `KnotSource::Generate` path and carries no
/// model-family type, so the wiggle-bearing families (gamlss / bms /
/// transformation-normal) consume it from the basis layer instead of reaching
/// across the family stack. A degenerate (near-constant) seed is widened to a
/// fixed half-range so the generated knots stay well-conditioned.
pub fn initializewiggle_knots_from_seed(
    seed: ArrayView1<'_, f64>,
    degree: usize,
    num_internal_knots: usize,
) -> Result<Array1<f64>, String> {
    let (seed_min, seed_max) = seed_knot_range(seed)
        .ok_or_else(|| "non-finite seed for wiggle knot initialization".to_string())?;
    let (_, knots) = create_basis::<Dense>(
        seed,
        KnotSource::Generate {
            data_range: (seed_min, seed_max),
            num_internal_knots,
        },
        degree,
        BasisOptions::value(),
    )
    .map_err(|e| e.to_string())?;
    Ok(knots)
}

/// The knot domain a 1-D seed sample spans: `[min, max]`, widened to a fixed
/// half-range about its midpoint when the sample is (nearly) constant so the
/// generated spans stay well-conditioned. `None` when the sample holds a
/// non-finite value or is empty.
///
/// Shared by the clamped wiggle generator
/// ([`initializewiggle_knots_from_seed`]) and the monotone warp generator
/// ([`monotone_warp_knots_from_seed`]) so both place knots over one domain.
pub fn seed_knot_range(seed: ArrayView1<'_, f64>) -> Option<(f64, f64)> {
    const MIN_SEED_SPAN: f64 = 1e-8;
    const DEGENERATE_SEED_HALF_RANGE: f64 = 3.0;

    let low = seed.iter().copied().fold(f64::INFINITY, f64::min);
    let high = seed.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !low.is_finite() || !high.is_finite() {
        return None;
    }
    if (high - low).abs() < MIN_SEED_SPAN {
        let center = 0.5 * (low + high);
        return Some((
            center - DEGENERATE_SEED_HALF_RANGE,
            center + DEGENERATE_SEED_HALF_RANGE,
        ));
    }
    Some((low, high))
}

pub fn select_centers_by_strategy(
    data: ArrayView2<'_, f64>,
    strategy: &CenterStrategy,
) -> Result<Array2<f64>, BasisError> {
    match strategy {
        CenterStrategy::Auto(inner) => select_centers_by_strategy(data, inner.as_ref()),
        CenterStrategy::DuchonSpectral { knots, .. } => select_centers_by_strategy(data, knots),
        CenterStrategy::UserProvided(centers) => {
            if centers.ncols() != data.ncols() {
                crate::bail_dim_basis!(
                    "user centers have {} columns but data has {}",
                    centers.ncols(),
                    data.ncols()
                );
            }
            if centers.nrows() == 0 {
                crate::bail_invalid_basis!("user-provided center list cannot be empty");
            }
            Ok(centers.clone())
        }
        CenterStrategy::EqualMass { num_centers } => select_equal_mass_centers(data, *num_centers),
        CenterStrategy::EqualMassCovarRepresentative { num_centers } => {
            select_equal_mass_covar_representative_centers(data, *num_centers)
        }
        CenterStrategy::FarthestPoint { num_centers } => {
            select_thin_plate_knots(data, *num_centers)
        }
        CenterStrategy::KMeans {
            num_centers,
            max_iter,
        } => select_kmeans_centers(data, *num_centers, *max_iter),
        CenterStrategy::UniformGrid { points_per_dim } => {
            select_uniform_grid_centers(data, *points_per_dim)
        }
    }
}

/// Generic 1D B-spline builder returning design + penalty list.
pub fn build_bspline_basis_1d(
    data: ArrayView1<'_, f64>,
    spec: &BSplineBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    build_bspline_basis_1d_realizing(data, spec, true)
}

/// [`build_bspline_basis_1d`] with the penalty set optional.
///
/// The design, affine offset and metadata never read the penalties, so a
/// caller that only evaluates the design (a prediction rebuild) passes
/// `realize_penalties = false` and gets empty active and dropped penalty lists
/// without paying for the roughness factor, the null-space ridge or the
/// penalty rank analysis.
pub(crate) fn build_bspline_basis_1d_realizing(
    data: ArrayView1<'_, f64>,
    spec: &BSplineBasisSpec,
    realize_penalties: bool,
) -> Result<BasisBuildResult, BasisError> {
    // Natural cubic regression spline (bs="cr", #1074): a dense
    // value-at-knot basis with its own roughness penalty, not a B-spline
    // derivative penalty. Route to the dedicated builder BEFORE the B-spline-only
    // auto-shrink and periodic logic so neither touches a cr spec.
    if let BSplineKnotSpec::NaturalCubicRegression { knots } = &spec.knotspec {
        return build_cubic_regression_basis_1d(data, spec, knots, realize_penalties);
    }

    if let OneDimensionalBoundary::Cyclic { start, end } = spec.boundary
        && end <= start
    {
        return Err(BasisError::InvalidRange(start, end));
    }

    // Issue #340: auto-shrink the requested (degree, num_internal_knots) when
    // `n = data.len()` is too small for the user's request. The shrink only
    // touches the auto/data-driven knot specs — when the caller provides an
    // explicit clamped knot vector or periodic geometry, we respect it
    // verbatim (their knots already encode a deliberate degree choice).
    let (spec_owned, auto_shrink_note) = maybe_auto_shrink_bspline_spec(spec, data.len());
    let spec = &spec_owned;

    let periodic_build = match &spec.knotspec {
        BSplineKnotSpec::PeriodicUniform {
            data_range,
            num_basis, ..
        } => {
            if let Some((boundary_start, boundary_end, _)) = spec.boundary.period() {
                let scale = (boundary_end - boundary_start).abs().max(1.0);
                let tol = 1e-12 * scale;
                if (data_range.0 - boundary_start).abs() > tol
                    || (data_range.1 - boundary_end).abs() > tol
                {
                    crate::bail_invalid_basis!(
                        "periodic B-spline knot range ({}, {}) conflicts with cyclic boundary ({}, {})",
                        data_range.0,
                        data_range.1,
                        boundary_start,
                        boundary_end
                    );
                }
            }
            Some((data_range.0, data_range.1, *num_basis))
        }
        BSplineKnotSpec::Generate {
            num_internal_knots, ..
        } => spec
            .boundary
            .period()
            .map(|(start, end, _)| (start, end, num_internal_knots + spec.degree + 1)),
        BSplineKnotSpec::Automatic {
            num_internal_knots, ..
        } => spec
            .boundary
            .period()
            .map(|(start, end, _)| (start, end, num_internal_knots + spec.degree + 1)),
        BSplineKnotSpec::Provided(knots) => spec
            .boundary
            .period()
            .map(|(start, end, _)| (start, end, knots.len().saturating_sub(spec.degree + 1))),
        // cr is routed away by the early dispatch; its basis dimension
        // equals the knot count (no degree offset).
        BSplineKnotSpec::NaturalCubicRegression { knots } => {
            spec.boundary.period().map(|(start, end, _)| (start, end, knots.len()))
        }
    };

    if let Some((start, end, num_basis)) = periodic_build {
        if spec.degree < 1 {
            crate::bail_invalid_basis!(
                "cyclic P-splines require degree >= 1, got degree={}",
                spec.degree
            );
        }
        if !spec.boundary_conditions.is_free() {
            crate::bail_invalid_basis!(
                "periodic B-splines cannot also declare endpoint boundary conditions"
            );
        }
        let knots = cyclic_uniform_knot_vector(start, end, spec.degree, num_basis);
        // A periodic function has no linear trend: the smoothest periodic
        // functions are the constant and the fundamental harmonic. Roughness of
        // order `m ≥ 2` is therefore the HARMONIC cyclic roughness
        // `∮(f^{(m)} + ω²(f − f̄)^{(m−2)})²` (see
        // `cyclic_bspline_harmonic_penalty_factor`), which leaves exactly
        // `{1, sin ωθ, cos ωθ}` unpenalized, the way `∫(f'')²` leaves `{1, x}`
        // unpenalized on an open interval. The plain derivative roughness
        // `∮(f^{(m)})²` charges the fundamental, so a single λ cannot keep a
        // strong low-frequency cycle without also admitting its higher
        // harmonics. Order `m = 1` has no real harmonic analogue and keeps
        // `∮(f')²`, whose only null direction is the constant.
        //
        // The harmonic null space is DECLARED as a structural frame rather than
        // measured: the fundamental's representer on the spline chart carries
        // alias energy at frequencies `1 ± K, 1 ± 2K, …`, small but above any
        // rank cutoff, and the double-penalty rebuild must not read that alias
        // energy as curvature (#2445).
        let penalties_raw = if realize_penalties {
            let harmonic_null_frame = (spec.penalty_order >= 2)
                .then(|| cyclic_harmonic_null_frame(num_basis))
                .transpose()?;
            let s_bend_raw = match &harmonic_null_frame {
                Some(frame) => ConstructiveQuadratic::from_energy_factor(
                    cyclic_bspline_harmonic_penalty_factor(
                        spec.degree,
                        num_basis,
                        end - start,
                        spec.penalty_order,
                    )?,
                    "cyclic B-spline harmonic roughness",
                )?
                .with_structural_null_frame(
                    frame.clone(),
                    "cyclic harmonic roughness structural null declaration",
                )?,
                None => ConstructiveQuadratic::from_energy_factor(
                    cyclic_bspline_derivative_penalty_factor(
                        spec.degree,
                        num_basis,
                        end - start,
                        spec.penalty_order,
                    )?,
                    "cyclic B-spline roughness",
                )?,
            };
            // The null-space-shrinkage ("double") ridge charges the null component
            // its own smoothing parameter, so REML can still recover the null. The
            // candidate set is assembled exactly like every other 1-D basis, and
            // `rebuild_double_penalty_nullspace_in_constrained_chart` rebuilds the
            // ridge on the null directions that survive the identifiability chart.
            // Under the periodic sum-to-zero constraint (the default) the centering
            // removes one direction: the fundamental survives for the harmonic
            // roughness, so the ridge keeps rank 2 and an identified λ; for `m = 1`
            // nothing survives, the ridge collapses to `ConstructiveQuadratic::zero`,
            // and `filter_penalty_candidates` drops it as
            // `PenaltyDropReason::ZeroMatrix`. A zero block contributes nothing to
            // the REML cost or penalty log-determinant, so its log-λ coordinate would
            // be completely unidentified and the outer loop could not certify a step
            // (#874).
            //
            // Under `identifiability='none'` the constant direction SURVIVES into the
            // design, is exactly aliased with the global intercept, and — with no
            // ridge to penalize it — the pre-fit rank audit refused the model
            // ("rank 1 < 2 unpenalized columns"). With the ridge the constant is a
            // penalized direction, the unpenalized block is the intercept alone, and
            // an uncentered cyclic smooth fits the same way an uncentered open one
            // does (#2783).
            //
            // Frobenius-normalize the cyclic wiggliness penalty (recording the norm
            // in `normalization_scale`) so its smoothing parameter `λ` is on the same
            // unit-Frobenius scale as every other basis (cr / duchon / tensor / the
            // open-knot ps path, #1365). The shipped design penalty is `β'(S/c)β`; a
            // raw `S` (scale 1.0) put `λ` on a basis-dependent scale and the outer
            // λ-search heuristics under-smoothed exactly as for the open ps single
            // penalty. Fit-invariant at the REML optimum (only `λ̂` rescales by `c`).
            let (_, s_bend_scale) = normalize_penalty(s_bend_raw.dense());
            let mut penalties_raw = vec![PenaltyCandidate {
                matrix: s_bend_raw
                    .scaled(1.0 / s_bend_scale, "normalized cyclic B-spline roughness")?,
                source: PenaltySource::Primary,
                normalization_scale: s_bend_scale,
                kronecker_factors: None,
                op: None,
            }];
            if spec.double_penalty {
                // Same function-space ridge the open path builds (SPEC rule 5): the
                // metric is the exact L² Gram of the *periodic* cardinal basis over
                // one period, so the penalized quantity is `∫(null component of f)²`
                // and is invariant to how the cyclic basis happens to be scaled.
                let gram = periodic_bspline_function_gram(start, end, spec.degree, num_basis)?;
                let shrinkage = match &harmonic_null_frame {
                    // The declared frame IS the null space; a rank test on the
                    // harmonic roughness would keep only the constant.
                    Some(frame) => Some(function_space_subspace_trend_ridge(frame, &gram)?),
                    None => function_space_nullspace_shrinkage(s_bend_raw.dense(), &gram)?,
                };
                if let Some(shrinkage) = shrinkage {
                    let (ridge_norm, ridge_scale) = normalize_penalty(&shrinkage);
                    penalties_raw.push(PenaltyCandidate {
                        matrix: ConstructiveQuadratic::try_from_dense_psd(
                            ridge_norm,
                            "cyclic B-spline null-function ridge",
                        )?,
                        source: PenaltySource::DoublePenaltyNullspace,
                        normalization_scale: ridge_scale,
                        kronecker_factors: None,
                        op: None,
                    });
                }
            }
            penalties_raw
        } else {
            Vec::new()
        };
        let auto_chunk = auto_streaming_chunk_size_for_dense(data.len(), num_basis);
        let (design, transformed_candidates, identifiability_transform) =
            if let Some(chunk) = auto_chunk {
                log::debug!(
                    "B-spline basis auto-streaming evaluator: n={} p={} chunk_size={}",
                    data.len(),
                    num_basis,
                    chunk,
                );
                build_streaming_bspline_design_and_candidates(
                    data,
                    &knots,
                    spec.degree,
                    Some((start, end - start, num_basis)),
                    &spec.identifiability,
                    penalties_raw,
                    Some(chunk),
                )?
            } else {
                let (basis, _) =
                    create_cyclic_bspline_basis_dense(data, start, end, spec.degree, num_basis)?;
                let (design_c, identifiability_transform) = apply_bspline_identifiability_policy(
                    basis,
                    &knots,
                    spec.degree,
                    &spec.identifiability,
                )?;
                // The fit candidates follow the same transform through their
                // energy factors, preserving PSD/null provenance.
                let transformed_candidates = restrict_penalty_candidates(
                    penalties_raw,
                    identifiability_transform.as_ref(),
                    "cyclic B-spline identifiability",
                )?;
                (
                    DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design_c)),
                    transformed_candidates,
                    identifiability_transform,
                )
            };
        let transformed_candidates =
            rebuild_double_penalty_nullspace_in_constrained_chart(transformed_candidates)?;
        let filtered = filter_penalty_candidates(renormalize_constrained_penalty_candidates(
            transformed_candidates,
        )?)?;
        return Ok(BasisBuildResult {
            design,
            affine_offset: None,
            active_penalties: filtered.active,
            dropped_penalties: filtered.dropped,
            metadata: BasisMetadata::BSpline1D {
                knots,
                identifiability_transform,
                periodic: Some((start, end - start, num_basis)),
                degree: Some(spec.degree),
                auto_shrink_note: auto_shrink_note.clone(),
                // Periodic B-splines wrap and carry no endpoint anchor.
                anchor_offset_coeffs: None,
            },
            joint_null_rotation: None,
        });
    }
    // Auto-streaming decision for non-periodic B-spline: we need `p_raw` to
    // size the dense buffer estimate, which requires materializing the knot
    // vector first. We build it here (cheap relative to a full N×P design)
    // and check the auto threshold; if streaming activates we use the same
    // knots/penalties downstream, otherwise we fall through to the regular
    // dense/sparse path below (which will build its own knots — that path is
    // shared with several knot-spec shapes and is not worth refactoring).
    let auto_chunk_streaming = if spec.boundary_conditions.is_free() {
        let knots_for_estimate = match &spec.knotspec {
            BSplineKnotSpec::Generate {
                data_range,
                num_internal_knots,
            } => Some(internal::generate_full_knot_vector(
                *data_range,
                *num_internal_knots,
                spec.degree,
            )?),
            BSplineKnotSpec::Provided(knots) => Some(knots.clone()),
            // cr is routed away by the early dispatch; the knots index the basis
            // directly, so they are the estimate set verbatim.
            BSplineKnotSpec::NaturalCubicRegression { knots } => Some(knots.clone()),
            BSplineKnotSpec::Automatic {
                num_internal_knots,
                placement,
                ..
            } => {
                Some(automatic_knot_vector(
                    data,
                    *num_internal_knots,
                    *placement,
                    spec.degree,
                )?)
            }
            BSplineKnotSpec::PeriodicUniform { .. } => None,
        };
        match knots_for_estimate {
            Some(knots_est) => {
                let p_raw_est = knots_est
                    .len()
                    .checked_sub(spec.degree + 1)
                    .ok_or_else(|| {
                        BasisError::InvalidInput(
                            "invalid B-spline knot/degree combination".to_string(),
                        )
                    })?;
                auto_streaming_chunk_size_for_dense(data.len(), p_raw_est)
                    .map(|chunk| (knots_est, p_raw_est, chunk))
            }
            None => None,
        }
    } else {
        None
    };
    if let Some((knots, p_raw, chunk)) = auto_chunk_streaming {
        let penalties_raw = if realize_penalties {
            let s_bend_raw = ConstructiveQuadratic::from_energy_factor(
                bspline_derivative_penalty_factor(knots.view(), spec.degree, spec.penalty_order)?,
                "streaming B-spline roughness",
            )?;
            bspline_penalty_candidates(&s_bend_raw, spec, &knots)?
        } else {
            Vec::new()
        };
        log::debug!(
            "B-spline basis auto-streaming evaluator: n={} p={} chunk_size={}",
            data.len(),
            p_raw,
            chunk,
        );
        let mean_slope = if realize_penalties && uses_mean_slope_ridge(spec) {
            Some(bspline_mean_slope_row(&knots, spec.degree)?)
        } else {
            None
        };
        let (design, transformed_candidates, identifiability_transform) =
            build_streaming_bspline_design_and_candidates(
                data,
                &knots,
                spec.degree,
                None,
                &spec.identifiability,
                penalties_raw,
                Some(chunk),
            )?;
        let transformed_candidates = charge_null_ridge_along_mean_slope(
            rebuild_double_penalty_nullspace_in_constrained_chart(transformed_candidates)?,
            identifiability_transform.as_ref(),
            mean_slope.as_ref(),
        )?;
        let filtered = filter_penalty_candidates(renormalize_constrained_penalty_candidates(
            transformed_candidates,
        )?)?;
        return Ok(BasisBuildResult {
            design,
            affine_offset: None,
            active_penalties: filtered.active,
            dropped_penalties: filtered.dropped,
            metadata: BasisMetadata::BSpline1D {
                knots,
                identifiability_transform,
                periodic: None,
                degree: Some(spec.degree),
                auto_shrink_note: auto_shrink_note.clone(),
                // The auto-streaming path only activates for free boundary
                // conditions (see the `is_free()` gate above), so no anchor.
                anchor_offset_coeffs: None,
            },
            joint_null_rotation: None,
        });
    }
    // Non-free endpoint boundary conditions are structural: they must be baked
    // into the raw B-spline coefficient chart before identifiability handling.
    // The sparse path is reserved for free endpoints; non-free endpoints take
    // the dense path below, where the boundary nullspace transform is composed
    // into the stored raw-basis identifiability transform.
    let prefer_sparse_design = spec.boundary_conditions.is_free()
        && matches!(
            spec.identifiability,
            BSplineIdentifiability::None | BSplineIdentifiability::WeightedSumToZero { .. }
        );
    let (design_sparse_opt, design_dense_opt, knots) = if prefer_sparse_design {
        match &spec.knotspec {
            BSplineKnotSpec::Generate {
                data_range,
                num_internal_knots,
            } => {
                let (basis, knots) = create_basis::<Sparse>(
                    data,
                    KnotSource::Generate {
                        data_range: *data_range,
                        num_internal_knots: *num_internal_knots,
                    },
                    spec.degree,
                    BasisOptions::value(),
                )?;
                (Some(basis), None, knots)
            }
            BSplineKnotSpec::NaturalCubicRegression { knots } => {
                // Unreachable in practice (the early dispatch returns the cr
                // basis), but keeps this match exhaustive and self-consistent.
                return build_cubic_regression_basis_1d(data, spec, knots, realize_penalties);
            }
            BSplineKnotSpec::Provided(knots) => {
                let (basis, knots) = create_basis::<Sparse>(
                    data,
                    KnotSource::Provided(knots.view()),
                    spec.degree,
                    BasisOptions::value(),
                )?;
                (Some(basis), None, knots)
            }
            BSplineKnotSpec::PeriodicUniform { .. } => {
                crate::bail_invalid_basis!(
                    "periodic B-spline must be handled before storage selection; \
                     this branch is reserved for non-periodic knot specs"
                        .to_string(),
                );
            }
            BSplineKnotSpec::Automatic {
                num_internal_knots,
                placement,
                ..
            } => {
                let knots =
                    automatic_knot_vector(data, *num_internal_knots, *placement, spec.degree)?;
                let (basis, knots) = create_basis::<Sparse>(
                    data,
                    KnotSource::Provided(knots.view()),
                    spec.degree,
                    BasisOptions::value(),
                )?;
                (Some(basis), None, knots)
            }
        }
    } else {
        match &spec.knotspec {
            BSplineKnotSpec::Generate {
                data_range,
                num_internal_knots,
            } => {
                let (basis, knots) = create_basis::<Dense>(
                    data,
                    KnotSource::Generate {
                        data_range: *data_range,
                        num_internal_knots: *num_internal_knots,
                    },
                    spec.degree,
                    BasisOptions::value(),
                )?;
                (None, Some(std::sync::Arc::unwrap_or_clone(basis)), knots)
            }
            BSplineKnotSpec::NaturalCubicRegression { knots } => {
                // Unreachable in practice (the early dispatch returns the cr
                // basis), but keeps this match exhaustive and self-consistent.
                return build_cubic_regression_basis_1d(data, spec, knots, realize_penalties);
            }
            BSplineKnotSpec::Provided(knots) => {
                let (basis, knots) = create_basis::<Dense>(
                    data,
                    KnotSource::Provided(knots.view()),
                    spec.degree,
                    BasisOptions::value(),
                )?;
                (None, Some(std::sync::Arc::unwrap_or_clone(basis)), knots)
            }
            BSplineKnotSpec::PeriodicUniform { .. } => {
                crate::bail_invalid_basis!(
                    "periodic B-spline must be handled before storage selection; \
                     this branch is reserved for non-periodic knot specs"
                        .to_string(),
                );
            }
            BSplineKnotSpec::Automatic {
                num_internal_knots,
                placement,
                ..
            } => {
                let knots =
                    automatic_knot_vector(data, *num_internal_knots, *placement, spec.degree)?;
                let (basis, knots) = create_basis::<Dense>(
                    data,
                    KnotSource::Provided(knots.view()),
                    spec.degree,
                    BasisOptions::value(),
                )?;
                (None, Some(std::sync::Arc::unwrap_or_clone(basis)), knots)
            }
        }
    };
    let anchor_offset_coeffs =
        bspline_anchor_offset_coeffs(&knots, spec.degree, spec.boundary_conditions)?;
    let affine_offset = match anchor_offset_coeffs.as_ref() {
        Some(beta_p) => {
            let raw_design = design_dense_opt.as_ref().ok_or_else(|| {
                BasisError::InvalidInput(
                    "anchored B-spline affine offset requires the dense raw basis".to_string(),
                )
            })?;
            if raw_design.ncols() != beta_p.len() {
                crate::bail_dim_basis!(
                    "anchored B-spline affine offset coefficient length {} does not match raw basis width {}",
                    beta_p.len(),
                    raw_design.ncols()
                );
            }
            let offset = raw_design.dot(beta_p);
            if offset.iter().any(|value| !value.is_finite()) {
                crate::bail_invalid_basis!(
                    "anchored B-spline affine offset produced a non-finite row value"
                );
            }
            Some(offset)
        }
        None => None,
    };
    let penalties_raw = if realize_penalties {
        let s_bend_raw = ConstructiveQuadratic::from_energy_factor(
            bspline_derivative_penalty_factor(knots.view(), spec.degree, spec.penalty_order)?,
            "B-spline roughness",
        )?;
        bspline_penalty_candidates(&s_bend_raw, spec, &knots)?
    } else {
        Vec::new()
    };
    let mean_slope = if realize_penalties && uses_mean_slope_ridge(spec) {
        Some(bspline_mean_slope_row(&knots, spec.degree)?)
    } else {
        None
    };
    let (design, transformed_candidates, identifiability_transform) =
        if let Some(sparse_basis) = design_sparse_opt {
            match &spec.identifiability {
                BSplineIdentifiability::None => (
                    DesignMatrix::Sparse(gam_linalg::matrix::SparseDesignMatrix::new(sparse_basis)),
                    penalties_raw,
                    None,
                ),
                BSplineIdentifiability::WeightedSumToZero { weights } => {
                    let (constrained_basis, z) = apply_sum_to_zero_constraint_sparse(
                        &sparse_basis,
                        weights.as_ref().map(|w| w.view()),
                    )?;
                    let gauge = gam_problem::Gauge::sum_to_zero(z);
                    let z = gauge.block_transform(0);
                    let transformed_candidates = penalties_raw
                        .into_iter()
                        .map(|candidate| -> Result<PenaltyCandidate, BasisError> {
                            let matrix = candidate
                                .matrix
                                .restricted(&gauge, "sparse B-spline sum-to-zero restriction")?;
                            Ok(PenaltyCandidate {
                                matrix,
                                source: candidate.source,
                                normalization_scale: candidate.normalization_scale,
                                kronecker_factors: None,
                                op: None,
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    // `apply_sum_to_zero_constraint_sparse` now returns a dense
                    // constrained basis `B_c = B Z` with orthonormal `Z`. The
                    // densification is the honest cost of using an orthonormal
                    // null-space basis (so that `ZZᵀ` is a true projector); the
                    // post-constraint matrix has `k-1` columns, which is the
                    // smooth's typical working dimension, so this stays small.
                    (
                        DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(
                            constrained_basis,
                        ))),
                        transformed_candidates,
                        Some(z),
                    )
                }
                BSplineIdentifiability::RemoveLinearTrend
                | BSplineIdentifiability::OrthogonalToDesignColumns { .. }
                | BSplineIdentifiability::FrozenTransform { .. } => {
                    crate::bail_invalid_basis!(
                        "sparse B-spline identifiability only supports None or \
                     WeightedSumToZero; RemoveLinearTrend, \
                     OrthogonalToDesignColumns, and FrozenTransform require \
                     the dense path"
                            .to_string(),
                    );
                }
            }
        } else {
            let raw_design = design_dense_opt.expect("dense B-spline basis should be present");
            // A `FrozenTransform` already maps from the RAW knot basis with the
            // endpoint boundary projection baked in (it was composed as
            // `boundary ∘ identifiability` at fit time). Re-deriving and re-applying
            // the boundary nullspace transform here would project the raw basis a
            // second time and shrink its width before the frozen transform replays,
            // so a frozen anchored/clamped spec must NOT re-run the boundary step.
            // Skipping it lets the frozen spec keep its original
            // `boundary_conditions` (the single source of truth the intercept-
            // suppression decision reads, #1238/#1265) without double-projecting.
            let boundary_transform = if matches!(
                spec.identifiability,
                BSplineIdentifiability::FrozenTransform { .. }
            ) {
                None
            } else {
                bspline_boundary_nullspace_transform(&knots, spec.degree, spec.boundary_conditions)?
            };
            let boundary_design = match boundary_transform.as_ref() {
                Some(z_bc) => fast_ab(&raw_design, z_bc),
                None => raw_design,
            };
            let (design, identifiability_local) = apply_bspline_identifiability_policy_in_chart(
                boundary_design,
                &knots,
                spec.degree,
                &spec.identifiability,
                boundary_transform.as_ref(),
            )?;
            let identifiability_transform =
                compose_optional_bspline_transform(boundary_transform, identifiability_local)?;
            let transformed_candidates = restrict_penalty_candidates(
                penalties_raw,
                identifiability_transform.as_ref(),
                "B-spline boundary and identifiability restriction",
            )?;
            (
                DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design)),
                transformed_candidates,
                identifiability_transform,
            )
        };
    let transformed_candidates = charge_null_ridge_along_mean_slope(
        rebuild_double_penalty_nullspace_in_constrained_chart(transformed_candidates)?,
        identifiability_transform.as_ref(),
        mean_slope.as_ref(),
    )?;
    let filtered = filter_penalty_candidates(renormalize_constrained_penalty_candidates(
        transformed_candidates,
    )?)?;
    // Non-zero endpoint anchor (#2297): the constrained design above spans the
    // zero-anchor nullspace `Z`; the anchor value is carried by the raw-basis
    // particular solution `β_p` as an affine offset function `B_raw · β_p`. This
    // is recomputed identically on the FrozenTransform predict rebuild (the
    // frozen spec retains `boundary_conditions`), so `save → load → predict`
    // replays the same offset. `None` for free / clamped / zero-anchor specs.
    Ok(BasisBuildResult {
        design,
        affine_offset,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        metadata: BasisMetadata::BSpline1D {
            knots,
            identifiability_transform,
            periodic: None,
            degree: Some(spec.degree),
            auto_shrink_note,
            anchor_offset_coeffs,
        },
        joint_null_rotation: None,
    })
}

/// Build a natural cubic regression spline (`bs="cr"`, #1074) basis
/// from a fixed Lancaster–Salkauskas knot set.
///
/// Mirrors the dense-penalty tail of the other dense bases (design + penalty
/// formed, then identifiability congruence → double-penalty nullspace rebuild →
/// filter), but with the cr design ([`CubicRegressionBasis::design`]) and cr
/// roughness penalty ([`CubicRegressionBasis::penalty`], null space `{const,
/// linear}`, dim 2) instead of the B-spline design + derivative penalty, and
/// emits [`BasisMetadata::CubicRegression1D`]. The stored
/// `identifiability_transform` is the SAME raw→constrained transform a
/// `BSpline1D` stores, so predict-time replay reconstructs the fit-time design.
///
/// `cs` (shrinkage) differs from `cr` only via `spec.double_penalty`: when set,
/// the Marra & Wood (2011) null-space ridge is emitted as a separate REML
/// coordinate, then rebuilt in the constrained chart.
pub(crate) fn build_cubic_regression_basis_1d(
    data: ArrayView1<'_, f64>,
    spec: &BSplineBasisSpec,
    knots: &Array1<f64>,
    realize_penalties: bool,
) -> Result<BasisBuildResult, BasisError> {
    // cr has no B-spline knot/degree geometry: a `RemoveLinearTrend`
    // identifiability would mis-apply Greville-based linear removal to the
    // value-at-knot parameterization. Reject it explicitly; every other
    // `BSplineIdentifiability` variant is a pure design+penalty congruence and
    // is delegated to the shared dense policy below.
    if matches!(
        spec.identifiability,
        BSplineIdentifiability::RemoveLinearTrend
    ) {
        crate::bail_invalid_basis!(
            "natural cubic regression spline (bs=\"cr\"/\"cs\") does not support \
             RemoveLinearTrend identifiability; use the default sum-to-zero centering"
        );
    }
    if !spec.boundary_conditions.is_free() {
        crate::bail_invalid_basis!(
            "natural cubic regression splines do not support additional endpoint boundary conditions; their natural second-derivative conditions are structural"
        );
    }

    let cr = CubicRegressionBasis::new(knots.clone())?;
    let raw_design = cr.design(data);
    let penalties_raw = if realize_penalties {
        let s_bend_raw = cr.penalty();

        // Raw (pre-identifiability) candidates: Frobenius-normalized bending penalty
        // plus, for `cs`/double-penalty, the null-space shrinkage ridge — exactly as
        // `bspline_penalty_candidates` assembles them.
        let want_nullspace = spec.double_penalty;
        let (bend_norm, bend_scale) = normalize_penalty(&s_bend_raw);
        let mut penalties_raw = vec![PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                bend_norm,
                "cubic-regression roughness",
            )?,
            source: PenaltySource::Primary,
            normalization_scale: bend_scale,
            kronecker_factors: None,
            op: None,
        }];
        // The cr basis is piecewise cubic between its knots, so its exact L² Gram
        // supplies the function metric for the null-component shrinkage (SPEC 5).
        let cr_shrinkage = if want_nullspace {
            let gram = cubic_regression_function_gram(knots)?;
            function_space_nullspace_shrinkage(&s_bend_raw, &gram)?
        } else {
            None
        };
        if let Some(shrinkage) = cr_shrinkage {
            let (ridge_norm, ridge_scale) = normalize_penalty(&shrinkage);
            penalties_raw.push(PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    ridge_norm,
                    "cubic-regression null-function ridge",
                )?,
                source: PenaltySource::DoublePenaltyNullspace,
                normalization_scale: ridge_scale,
                kronecker_factors: None,
                op: None,
            });
        }
        penalties_raw
    } else {
        Vec::new()
    };

    // Apply the identifiability constraint to the dense design.
    // `apply_bspline_identifiability_policy` is design-generic for every variant
    // except RemoveLinearTrend (rejected above); the `knots`/`degree` arguments
    // it takes are only consumed by that rejected branch, so passing the cr
    // knots and `spec.degree` here is inert. The returned transform is the raw→
    // constrained map stored in metadata for predict-time replay.
    let (design_c, identifiability_transform) =
        apply_bspline_identifiability_policy(raw_design, knots, spec.degree, &spec.identifiability)?;
    let transformed_candidates = restrict_penalty_candidates(
        penalties_raw,
        identifiability_transform.as_ref(),
        "cubic-regression identifiability restriction",
    )?;

    // Rebuild the double-penalty ridge in the constrained chart (no-op when no
    // ridge candidate is present) and renormalize every constrained block to
    // unit Frobenius norm, exactly as the 1-D B-spline path does.
    let transformed_candidates =
        rebuild_double_penalty_nullspace_in_constrained_chart(transformed_candidates)?;
    let filtered = filter_penalty_candidates(renormalize_constrained_penalty_candidates(
        transformed_candidates,
    )?)?;

    Ok(BasisBuildResult {
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design_c)),
        affine_offset: None,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        metadata: BasisMetadata::CubicRegression1D {
            knots: knots.clone(),
            identifiability_transform,
        },
        joint_null_rotation: None,
    })
}

pub(crate) fn compose_bspline_transform(
    existing: Option<Array2<f64>>,
    next: Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    match existing {
        Some(prev) => {
            if prev.ncols() != next.nrows() {
                crate::bail_dim_basis!(
                    "B-spline streaming transform composition mismatch: previous is {}x{}, next is {}x{}",
                    prev.nrows(),
                    prev.ncols(),
                    next.nrows(),
                    next.ncols()
                );
            }
            Ok(fast_ab(&prev, &next))
        }
        None => Ok(next),
    }
}

fn compose_optional_bspline_transform(
    existing: Option<Array2<f64>>,
    next: Option<Array2<f64>>,
) -> Result<Option<Array2<f64>>, BasisError> {
    match (existing, next) {
        (Some(prev), Some(next)) => Ok(Some(compose_bspline_transform(Some(prev), next)?)),
        (Some(prev), None) => Ok(Some(prev)),
        (None, Some(next)) => Ok(Some(next)),
        (None, None) => Ok(None),
    }
}

fn bspline_boundary_endpoint(
    knots: &Array1<f64>,
    degree: usize,
    right: bool,
) -> Result<f64, BasisError> {
    if knots.len() <= degree + 1 {
        crate::bail_invalid_basis!("B-spline boundary condition requires a valid knot vector");
    }
    let n_basis = knots.len() - degree - 1;
    Ok(if right { knots[n_basis] } else { knots[degree] })
}

fn bspline_endpoint_value_row(
    knots: &Array1<f64>,
    degree: usize,
    endpoint: f64,
) -> Result<Array1<f64>, BasisError> {
    let point = Array1::from_vec(vec![endpoint]);
    let (raw, _) = create_basis::<Dense>(
        point.view(),
        KnotSource::Provided(knots.view()),
        degree,
        BasisOptions::value(),
    )?;
    Ok(raw.row(0).to_owned())
}

fn bspline_endpoint_derivative_row(
    knots: &Array1<f64>,
    degree: usize,
    endpoint: f64,
) -> Result<Array1<f64>, BasisError> {
    let n_basis = knots
        .len()
        .checked_sub(degree + 1)
        .ok_or_else(|| BasisError::InvalidInput("invalid B-spline knot vector".to_string()))?;
    let mut row = vec![0.0; n_basis];
    evaluate_bspline_derivative_scalar(endpoint, knots.view(), degree, &mut row)?;
    Ok(Array1::from_vec(row))
}

/// The double-penalty ridge is charged along the mean slope for an open smooth
/// whose order-2 roughness is centered by the weighted sum-to-zero constraint,
/// and for its frozen replay: the constrained null space is the single centered
/// linear function, on which the mean slope is nondegenerate.
fn uses_mean_slope_ridge(spec: &BSplineBasisSpec) -> bool {
    frozen_replay_uses_mean_slope_ridge(spec)
        && matches!(
            spec.identifiability,
            BSplineIdentifiability::WeightedSumToZero { .. }
                | BSplineIdentifiability::FrozenTransform { .. }
        )
}

/// Whether the frozen replay of `spec` charges its ridge along the mean slope.
/// A freeze turns every applied chart into `FrozenTransform`, so the replay's
/// predicate is the smooth's own shape.
fn frozen_replay_uses_mean_slope_ridge(spec: &BSplineBasisSpec) -> bool {
    spec.double_penalty && spec.penalty_order == 2 && spec.boundary_conditions.is_free()
}

/// Charge the double-penalty ridge of a B-spline term along the mean slope in
/// the chart a collection gauge placed it in.
///
/// A gauge (the level centering of a factor `by=` smooth, a residualization
/// against owner terms) restricts the term's penalties and rebuilds the ridge on
/// the null space of the restricted wiggliness penalty, as `m n̂n̂ᵀ`. The freeze
/// stores the composed raw-to-collection chart as `FrozenTransform`, and the
/// frozen replay charges that same null function along the mean slope
/// (`charge_null_ridge_along_mean_slope`). Without the same charge here the fit
/// and every rebuild of the saved model (prediction, summary) carry different
/// penalties: on `s(x, by=g)` the replayed ridge direction makes cosine 0.11 to
/// 0.40 with the fitted one. Charging here makes the fit use the ridge the
/// replay rebuilds, which is the one `s(x)` already uses.
///
/// `metadata` is the placed metadata, whose transform maps the raw basis into
/// the collection chart the candidates live in. The charged ridge is
/// renormalized as the local build normalizes its own.
pub(crate) fn charge_placed_bspline_null_ridge_along_mean_slope(
    candidates: Vec<PenaltyCandidate>,
    spec: &BSplineBasisSpec,
    metadata: &BasisMetadata,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let BasisMetadata::BSpline1D {
        knots,
        identifiability_transform: Some(transform),
        periodic: None,
        degree,
        ..
    } = metadata
    else {
        return Ok(candidates);
    };
    if !frozen_replay_uses_mean_slope_ridge(spec) {
        return Ok(candidates);
    }
    let raw_mean_slope = bspline_mean_slope_row(knots, degree.unwrap_or(spec.degree))?;
    let mut charged = Vec::with_capacity(candidates.len());
    for candidate in
        charge_null_ridge_along_mean_slope(candidates, Some(transform), Some(&raw_mean_slope))?
    {
        if matches!(candidate.source, PenaltySource::DoublePenaltyNullspace) {
            charged.extend(renormalize_constrained_penalty_candidates(vec![candidate])?);
        } else {
            charged.push(candidate);
        }
    }
    Ok(charged)
}

/// Mean slope `(f(b) − f(a))/(b − a)`, the interval mean of `f'`, of
/// `f = Σ βᵢ Bᵢ` as a row over the raw basis, with `[a, b]` the modeling
/// interval.
fn bspline_mean_slope_row(
    knots: &Array1<f64>,
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    let left_end = bspline_boundary_endpoint(knots, degree, false)?;
    let right_end = bspline_boundary_endpoint(knots, degree, true)?;
    let width = right_end - left_end;
    if !width.is_finite() || width <= 0.0 {
        crate::bail_invalid_basis!(
            "mean-slope ridge: the modeling interval [{left_end}, {right_end}] has no width"
        );
    }
    let left = bspline_endpoint_value_row(knots, degree, left_end)?;
    let right = bspline_endpoint_value_row(knots, degree, right_end)?;
    Ok((&right - &left) / width)
}

/// Charge the double-penalty ridge along the mean slope (#1561, #2668 row 23,
/// #1266).
///
/// `rebuild_double_penalty_nullspace_in_constrained_chart` ships `R = m n̂n̂ᵀ`
/// (#2372), with `n̂` the unit null vector of `S_c` and `m` the null function's
/// `L²` energy. It penalizes `(n̂ᵀβ)²`, so what it leaves unpenalized is
/// `{β : n̂ᵀβ = 0}`: the Euclidean complement of `n̂` in whatever coefficient
/// chart the basis happens to use, not a property of `f` (SPEC rule 5). A rank-one
/// ridge on a one-dimensional null space charges one functional `ℓ` of `f` and
/// leaves `{f : ℓ(f) = 0}` unpenalized. With `φ` the row of `ℓ` over the
/// constrained coefficients this ships `m vvᵀ` with `v = φ/(φᵀn̂)`. `vᵀn̂ = 1`, so
/// the null function keeps its charge `m`.
///
/// `ℓ(f) = (f(b) − f(a))/(b − a)` leaves unpenalized every `f` whose ends agree,
/// which includes every periodic function on `[a, b]` and the even quadratic, so
/// the ridge charges only a trend that makes the ends differ. It is the order-2
/// case of the averaged-derivative boundary functionals `∫ₐᵇ f^{(ν)}`, `ν < m`, of
/// the Sobolev space the roughness penalizes. The alternatives charge the sine
/// modes of `[a, b]`: the `L²` slope `⟨f, n⟩/⟨n, n⟩`, and the mean end slope
/// `½(f'(a) + f'(b))` of `8bee1c631` and `c886bb1fb`, which charges the steep ends
/// of any curve. On the #1266 `s(z)` basis the end-slope row makes cosine 0.031
/// with `n̂`, so its `‖v‖ ≈ 32` against `vᵀn̂ = 1`.
///
/// Measured with mgcv REML on this basis rebuilt in R (clamped uniform knots,
/// exact `∫f''²`, QR centering), which reproduces gam's per-seed `s(z)` EDF under
/// the complementary and end-slope ridges to 1e-4 (MSI jobs 1101238, 1102073):
/// - pyGAM logistic panel (truth `1.2 sin(πx/50)`, 25 draws, `s(x, k=10)`):
///   err_to_truth 0.2006 against pyGAM 0.2078, 17 of 25 wins. End slope 0.2578,
///   `L²` slope 0.2284, no ridge 0.2287.
/// - #1266 null (`y ~ s(x) + s(z)`, seeds 200..240): `s(z)` EDF below 0.01 on 16 of
///   41 seeds, mean EDF 0.514, z RMSE 0.00613. End slope 26, 0.312, 0.00343; `L²`
///   slope 14, 0.592, 0.00698; complementary 14, 0.582, 0.00708.
/// - 120 Gaussian and 120 binomial truths drawn from a squared-exponential GP
///   (length scales 0.1, 0.2, 0.4): mean RMSE within 1.5% of the end slope and of
///   no ridge.
///
/// `R` has rank one on a one-dimensional null space, so `log|λ₁S_c + λ₂R|` stays
/// `(p − 1)ρ₁ + ρ₂ + const`. It is not spectrally complementary to `S_c`: a
/// curvature mode whose ends differ is charged.
fn charge_null_ridge_along_mean_slope(
    mut candidates: Vec<PenaltyCandidate>,
    transform: Option<&Array2<f64>>,
    raw_mean_slope: Option<&Array1<f64>>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let (Some(transform), Some(raw_mean_slope)) = (transform, raw_mean_slope) else {
        return Ok(candidates);
    };
    if transform.nrows() != raw_mean_slope.len() {
        crate::bail_dim_basis!(
            "mean-slope ridge: transform is {}x{} but the mean-slope row has length {}",
            transform.nrows(),
            transform.ncols(),
            raw_mean_slope.len()
        );
    }
    let slope = transform.t().dot(raw_mean_slope);
    for candidate in &mut candidates {
        // The rebuilt ridge's energy factor is the single row `±√m n̂ᵀ`. A frozen
        // transform that removed the linear function leaves no row to charge.
        if !matches!(candidate.source, PenaltySource::DoublePenaltyNullspace)
            || candidate.matrix.factor().nrows() != 1
        {
            continue;
        }
        let null_row = candidate.matrix.factor().row(0).to_owned();
        let null_energy = null_row.dot(&null_row);
        let slope_on_null = slope.dot(&null_row);
        let cosine = slope_on_null / (slope.dot(&slope) * null_energy).sqrt();
        if !cosine.is_finite() || cosine.abs() <= slope.len() as f64 * f64::EPSILON {
            return Err(BasisError::InvalidInput(format!(
                "mean-slope ridge: the mean slope vanishes on the constrained null function (cosine {cosine:e})"
            )));
        }
        // `√m vᵀ = (‖row‖² / φᵀrow) φᵀ`, whichever sign the row carries.
        let scale = null_energy / slope_on_null;
        candidate.matrix = ConstructiveQuadratic::from_energy_factor(
            slope.mapv(|value| scale * value).insert_axis(Axis(0)),
            "mean-slope null ridge",
        )?;
    }
    Ok(candidates)
}

fn push_bspline_boundary_rows_for_endpoint(
    rows: &mut Vec<Array1<f64>>,
    rhs: &mut Vec<f64>,
    knots: &Array1<f64>,
    degree: usize,
    condition: BSplineEndpointBoundaryCondition,
    right: bool,
) -> Result<(), BasisError> {
    let endpoint = bspline_boundary_endpoint(knots, degree, right)?;
    match condition {
        BSplineEndpointBoundaryCondition::Free => {}
        BSplineEndpointBoundaryCondition::Clamped => {
            rows.push(bspline_endpoint_derivative_row(knots, degree, endpoint)?);
            rhs.push(0.0);
        }
        BSplineEndpointBoundaryCondition::Anchored { value } => {
            if !value.is_finite() {
                crate::bail_invalid_basis!(
                    "anchored B-spline boundary value must be finite; got {value}"
                );
            }
            // The *homogeneous* constraint rows (value + derivative at the
            // endpoint) are independent of the anchor value — a non-zero anchor
            // shares the same nullspace transform `Z` as the zero anchor. The
            // value only enters the RHS: `f(endpoint) = value`, with the first
            // derivative still structurally pinned to zero (the Hermite pin).
            // A non-zero RHS is realized by the caller as an affine offset
            // function `B_raw · β_p` (see `bspline_anchor_offset_coeffs`).
            rows.push(bspline_endpoint_value_row(knots, degree, endpoint)?);
            rhs.push(value);
            rows.push(bspline_endpoint_derivative_row(knots, degree, endpoint)?);
            rhs.push(0.0);
        }
    }
    Ok(())
}

fn bspline_boundary_constraint_rows(
    knots: &Array1<f64>,
    degree: usize,
    boundary_conditions: BSplineBoundaryConditions,
) -> Result<Option<(Array2<f64>, Array1<f64>)>, BasisError> {
    if boundary_conditions.is_free() {
        return Ok(None);
    }
    let p_raw = knots
        .len()
        .checked_sub(degree + 1)
        .ok_or_else(|| BasisError::InvalidInput("invalid B-spline knot vector".to_string()))?;
    let mut rows = Vec::<Array1<f64>>::new();
    let mut rhs_vals = Vec::<f64>::new();
    push_bspline_boundary_rows_for_endpoint(
        &mut rows,
        &mut rhs_vals,
        knots,
        degree,
        boundary_conditions.left,
        false,
    )?;
    push_bspline_boundary_rows_for_endpoint(
        &mut rows,
        &mut rhs_vals,
        knots,
        degree,
        boundary_conditions.right,
        true,
    )?;
    if rows.is_empty() {
        return Ok(None);
    }
    let mut c = Array2::<f64>::zeros((rows.len(), p_raw));
    for (i, row) in rows.into_iter().enumerate() {
        if row.len() != p_raw {
            crate::bail_dim_basis!(
                "B-spline boundary row has {} columns but raw basis has {}",
                row.len(),
                p_raw
            );
        }
        c.row_mut(i).assign(&row);
    }
    Ok(Some((c, Array1::from_vec(rhs_vals))))
}

/// Raw-basis particular solution `β_p` of the (possibly inhomogeneous) endpoint
/// boundary constraint `C · β = rhs`, or `None` when every anchor is zero
/// (`rhs = 0`, i.e. free/clamped/zero-anchor bases).
///
/// The full anchored coefficient vector decomposes as `β = β_p + Z · γ`, where
/// `Z` spans `null(C)` — the *same* nullspace the zero-anchor case uses for its
/// constrained design — and `γ` is the free fitted coefficient. The term's
/// contribution to the linear predictor is therefore
///
/// ```text
///   B_raw · β = B_raw · β_p  +  (B_raw · Z) · γ,
/// ```
///
/// a fixed affine **offset function** `B_raw · β_p` plus the ordinary
/// constrained design `B_raw · Z`. `β_p` is the minimum-norm solution
/// `Cᵀ (C Cᵀ)⁻¹ rhs`, so it is orthogonal to `range(Z)` and contributes nothing
/// the fitted `γ` could also represent. At the anchored endpoint the offset
/// reproduces the pin exactly: value = anchor, first derivative = 0.
pub(crate) fn bspline_anchor_offset_coeffs(
    knots: &Array1<f64>,
    degree: usize,
    boundary_conditions: BSplineBoundaryConditions,
) -> Result<Option<Array1<f64>>, BasisError> {
    let Some((c, rhs)) = bspline_boundary_constraint_rows(knots, degree, boundary_conditions)?
    else {
        return Ok(None);
    };
    if rhs.iter().all(|value| *value == 0.0) {
        return Ok(None);
    }
    // `C Cᵀ` is the small (r × r) Gram of the endpoint rows (r ≤ 4). The value
    // and derivative rows at each active endpoint are linearly independent for
    // degree ≥ 1, so it is strictly positive definite; a rank drop (degenerate
    // knot geometry) surfaces as a `strict_metric_inverse` error rather than a
    // silently wrong offset.
    let gram = fast_abt(&c, &c);
    let gram_inv = strict_metric_inverse(&gram)?;
    let alpha = gram_inv.dot(&rhs);
    let beta_p = c.t().dot(&alpha);
    Ok(Some(beta_p))
}

fn bspline_boundary_nullspace_transform(
    knots: &Array1<f64>,
    degree: usize,
    boundary_conditions: BSplineBoundaryConditions,
) -> Result<Option<Array2<f64>>, BasisError> {
    let Some((c, _rhs)) = bspline_boundary_constraint_rows(knots, degree, boundary_conditions)?
    else {
        return Ok(None);
    };
    let p_raw = c.ncols();
    let frob = c.iter().map(|v| v * v).sum::<f64>().sqrt();
    let (z, rank) = rrqr_nullspace_basis(&c.t()).map_err(BasisError::LinalgError)?;
    if rank >= p_raw || z.ncols() == 0 {
        return Err(BasisError::ConstraintNullspaceCollapsed {
            site: "bspline_boundary_nullspace_transform",
            cross_rank: rank,
            coeff_dim: p_raw,
            cross_frobenius: frob,
            gram_spectrum: "not computed (structural rank collapse before Gram eigendecomposition)"
                .to_string(),
        });
    }
    if rank == 0 { Ok(None) } else { Ok(Some(z)) }
}

fn bspline_geometric_constraint_rows(
    knots: &Array1<f64>,
    degree: usize,
) -> Result<Array2<f64>, BasisError> {
    let g = compute_greville_abscissae(knots, degree)?;
    let k = g.len();
    if k < 3 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: k });
    }
    let mut c_geom = Array2::<f64>::zeros((2, k));
    for j in 0..k {
        c_geom[[0, j]] = 1.0;
        c_geom[[1, j]] = g[j];
    }
    let g_mean = g.mean().unwrap_or(0.0);
    let gvar = g.iter().map(|&x| (x - g_mean).powi(2)).sum::<f64>() / (k as f64);
    let g_std = gvar.sqrt();
    // Coincident abscissae leave a centred row of zeros, which the rank-revealing QR
    // downstream already reads as rank-deficient; only a genuine spread rescales.
    for j in 0..k {
        c_geom[[1, j]] -= g_mean;
        if g_std > 0.0 {
            c_geom[[1, j]] /= g_std;
        }
    }
    Ok(c_geom)
}

fn compute_geometric_constraint_transform_in_chart(
    knots: &Array1<f64>,
    degree: usize,
    raw_to_current: Option<&Array2<f64>>,
) -> Result<Array2<f64>, BasisError> {
    if let Some(t) = raw_to_current {
        let c_geom_raw = bspline_geometric_constraint_rows(knots, degree)?;
        if c_geom_raw.ncols() != t.nrows() {
            crate::bail_dim_basis!(
                "B-spline geometric constraint transform mismatch: raw constraint has {} columns but transform has {} rows",
                c_geom_raw.ncols(),
                t.nrows()
            );
        }
        let c_geom = fast_ab(&c_geom_raw, t);
        let k = c_geom.ncols();
        let frob = c_geom.iter().map(|v| v * v).sum::<f64>().sqrt();
        let (z, rank) = rrqr_nullspace_basis(&c_geom.t()).map_err(BasisError::LinalgError)?;
        if rank >= k || z.ncols() == 0 {
            return Err(BasisError::ConstraintNullspaceCollapsed {
                site: "compute_geometric_constraint_transform_in_chart",
                cross_rank: rank,
                coeff_dim: k,
                cross_frobenius: frob,
                gram_spectrum: "not computed (structural rank collapse before Gram \
                                eigendecomposition)"
                    .to_string(),
            });
        }
        Ok(z)
    } else {
        compute_geometric_constraint_transform(knots, degree)
    }
}

pub(crate) fn bspline_sum_to_zero_transform_from_cross(
    c: &Array1<f64>,
) -> Result<Array2<f64>, BasisError> {
    let k = c.len();
    if k < 2 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: k });
    }
    let pivot_abs = c.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if pivot_abs == 0.0 {
        return Ok(Array2::eye(k));
    }
    let mut c_mat = Array2::<f64>::zeros((k, 1));
    c_mat.column_mut(0).assign(c);
    let (z, rank) = rrqr_nullspace_basis(&c_mat).map_err(BasisError::LinalgError)?;
    if rank >= k {
        return Err(BasisError::ConstraintNullspaceCollapsed {
            site: "bspline_sum_to_zero_transform_from_cross",
            cross_rank: rank,
            coeff_dim: k,
            cross_frobenius: c.iter().map(|v| v * v).sum::<f64>().sqrt(),
            gram_spectrum: "not computed (structural rank collapse before Gram eigendecomposition)"
                .to_string(),
        });
    }
    Ok(z)
}

pub(crate) fn streaming_bspline_current_chunk(
    data: ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
    periodic: Option<(f64, f64, usize)>,
    transform: Option<&Array2<f64>>,
    start: usize,
    end: usize,
) -> Result<Array2<f64>, BasisError> {
    let raw = bspline_raw_row_chunk(data, knots.view(), degree, periodic, start, end)?;
    Ok(match transform {
        Some(z) => fast_ab(&raw, z),
        None => raw,
    })
}

pub(crate) fn streaming_bspline_sum_cross(
    data: ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
    periodic: Option<(f64, f64, usize)>,
    transform: Option<&Array2<f64>>,
    weights: Option<ArrayView1<'_, f64>>,
    chunk_size: usize,
) -> Result<Array1<f64>, BasisError> {
    if let Some(w) = weights.as_ref()
        && w.len() != data.len()
    {
        return Err(BasisError::WeightsDimensionMismatch {
            expected: data.len(),
            found: w.len(),
        });
    }
    let cols = transform.map(Array2::ncols).unwrap_or(
        bspline_raw_column_count(knots, degree, periodic).map_err(BasisError::InvalidInput)?,
    );
    let mut out = Array1::<f64>::zeros(cols);
    for start in (0..data.len()).step_by(chunk_size.max(1)) {
        let end = (start + chunk_size.max(1)).min(data.len());
        let current =
            streaming_bspline_current_chunk(data, knots, degree, periodic, transform, start, end)?;
        let w_chunk = match weights.as_ref() {
            Some(w) => w.slice(s![start..end]).to_owned(),
            None => Array1::<f64>::ones(end - start),
        };
        out += &current.t().dot(&w_chunk);
    }
    Ok(out)
}

pub(crate) fn streaming_bspline_orthogonality_transform(
    data: ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
    periodic: Option<(f64, f64, usize)>,
    transform: Option<&Array2<f64>>,
    columns: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    chunk_size: usize,
) -> Result<Array2<f64>, BasisError> {
    if columns.nrows() != data.len() {
        return Err(BasisError::ConstraintMatrixRowMismatch {
            basisrows: data.len(),
            constraintrows: columns.nrows(),
        });
    }
    if let Some(w) = weights.as_ref()
        && w.len() != data.len()
    {
        return Err(BasisError::WeightsDimensionMismatch {
            expected: data.len(),
            found: w.len(),
        });
    }
    let cols = transform.map(Array2::ncols).unwrap_or(
        bspline_raw_column_count(knots, degree, periodic).map_err(BasisError::InvalidInput)?,
    );
    if columns.ncols() == 0 {
        return Ok(Array2::eye(cols));
    }
    let mut cross = Array2::<f64>::zeros((cols, columns.ncols()));
    let mut gram = Array2::<f64>::zeros((cols, cols));
    for start in (0..data.len()).step_by(chunk_size.max(1)) {
        let end = (start + chunk_size.max(1)).min(data.len());
        let current =
            streaming_bspline_current_chunk(data, knots, degree, periodic, transform, start, end)?;
        let mut weighted_constraints = columns.slice(s![start..end, ..]).to_owned();
        if let Some(w) = weights.as_ref() {
            for (mut row, &weight) in weighted_constraints
                .axis_iter_mut(Axis(0))
                .zip(w.slice(s![start..end]).iter())
            {
                row *= weight;
            }
        }
        cross += &current.t().dot(&weighted_constraints);
        gram += &fast_ata(&current);
    }
    orthogonality_transform_from_cross_and_gram(&cross, &gram)
}

pub(crate) fn build_streaming_bspline_design_and_candidates(
    data: ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
    periodic: Option<(f64, f64, usize)>,
    identifiability: &BSplineIdentifiability,
    penalties_raw: Vec<PenaltyCandidate>,
    chunk_size: Option<usize>,
) -> Result<(DesignMatrix, Vec<PenaltyCandidate>, Option<Array2<f64>>), BasisError> {
    let chunk = chunk_size.unwrap_or(DEFAULT_STREAMING_CHUNK_ROWS).max(1);
    // Streaming is selected only for free endpoint boundary conditions. Non-free
    // endpoints route through the dense structural boundary transform first.
    let mut transform_opt: Option<Array2<f64>> = None;

    match identifiability {
        BSplineIdentifiability::None => {}
        BSplineIdentifiability::WeightedSumToZero { weights } => {
            let cross = streaming_bspline_sum_cross(
                data,
                knots,
                degree,
                periodic,
                transform_opt.as_ref(),
                weights.as_ref().map(|w| w.view()),
                chunk,
            )?;
            let z = bspline_sum_to_zero_transform_from_cross(&cross)?;
            let z = gam_problem::Gauge::sum_to_zero(z).block_transform(0);
            transform_opt = Some(compose_bspline_transform(transform_opt, z)?);
        }
        BSplineIdentifiability::RemoveLinearTrend => {
            let z = compute_geometric_constraint_transform(knots, degree)?;
            transform_opt = Some(compose_bspline_transform(transform_opt, z)?);
        }
        BSplineIdentifiability::OrthogonalToDesignColumns { columns, weights } => {
            let z = streaming_bspline_orthogonality_transform(
                data,
                knots,
                degree,
                periodic,
                transform_opt.as_ref(),
                columns.view(),
                weights.as_ref().map(|w| w.view()),
                chunk,
            )?;
            transform_opt = Some(compose_bspline_transform(transform_opt, z)?);
        }
        BSplineIdentifiability::FrozenTransform { transform } => {
            let raw_cols = transform_opt.as_ref().map(Array2::ncols).unwrap_or(
                bspline_raw_column_count(knots, degree, periodic)
                    .map_err(BasisError::InvalidInput)?,
            );
            if raw_cols != transform.nrows() {
                crate::bail_dim_basis!(
                    "frozen identifiability transform mismatch: design has {} columns but transform has {} rows",
                    raw_cols,
                    transform.nrows()
                );
            }
            transform_opt = Some(compose_bspline_transform(transform_opt, transform.clone())?);
        }
    }

    // Candidates are restricted through their energy factors exactly once by the
    // composed raw-to-final transform.
    let transformed_candidates = restrict_penalty_candidates(
        penalties_raw,
        transform_opt.as_ref(),
        "streaming B-spline identifiability restriction",
    )?;
    let op = StreamingBSplineEvaluator::new(
        Arc::new(data.to_owned()),
        Arc::new(knots.clone()),
        degree,
        periodic,
        transform_opt.as_ref().map(|z| Arc::new(z.clone())),
        chunk_size,
    )
    .map_err(BasisError::InvalidInput)?;
    Ok((
        DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(op))),
        transformed_candidates,
        transform_opt,
    ))
}

pub(crate) fn apply_bspline_identifiability_policy(
    design: Array2<f64>,
    knots: &Array1<f64>,
    degree: usize,
    identifiability: &BSplineIdentifiability,
) -> Result<(Array2<f64>, Option<Array2<f64>>), BasisError> {
    apply_bspline_identifiability_policy_in_chart(design, knots, degree, identifiability, None)
}

/// Constrain a raw dense design by the identifiability policy and return the
/// constrained design with the raw-to-constrained transform. Penalty candidates
/// are restricted through their energy factors by `restrict_penalty_candidates`,
/// never as dense matrices here.
fn apply_bspline_identifiability_policy_in_chart(
    design: Array2<f64>,
    knots: &Array1<f64>,
    degree: usize,
    identifiability: &BSplineIdentifiability,
    raw_to_current: Option<&Array2<f64>>,
) -> Result<(Array2<f64>, Option<Array2<f64>>), BasisError> {
    let (design_c, z_opt): (Array2<f64>, Option<Array2<f64>>) = match identifiability {
        BSplineIdentifiability::None => (design, None),
        BSplineIdentifiability::WeightedSumToZero { weights } => {
            let (_, z) =
                apply_sum_to_zero_constraint(design.view(), weights.as_ref().map(|w| w.view()))?;
            let gauge = gam_problem::Gauge::sum_to_zero(z);
            let b_c = gauge.restrict_design(&design);
            let z = gauge.block_transform(0);
            (b_c, Some(z))
        }
        BSplineIdentifiability::RemoveLinearTrend => {
            let z = compute_geometric_constraint_transform_in_chart(knots, degree, raw_to_current)?;
            (fast_ab(&design, &z), Some(z))
        }
        BSplineIdentifiability::OrthogonalToDesignColumns { columns, weights } => {
            let (b_c, z) = applyweighted_orthogonality_constraint(
                design.view(),
                columns.view(),
                weights.as_ref().map(|w| w.view()),
            )?;
            (b_c, Some(z))
        }
        BSplineIdentifiability::FrozenTransform { transform } => {
            let z = transform.clone();
            if design.ncols() != z.nrows() {
                if let Some(t) = raw_to_current {
                    if t.nrows() == z.nrows() {
                        crate::bail_dim_basis!(
                            "frozen B-spline transform already maps from the raw basis; clear boundary_conditions before replaying FrozenTransform"
                        );
                    }
                }
                crate::bail_dim_basis!(
                    "frozen identifiability transform mismatch: design has {} columns but transform has {} rows",
                    design.ncols(),
                    z.nrows()
                );
            }
            (fast_ab(&design, &z), Some(z))
        }
    };

    Ok((design_c, z_opt))
}

pub fn estimate_penalty_nullity(penalty: &Array2<f64>) -> Result<usize, BasisError> {
    if penalty.nrows() != penalty.ncols() {
        crate::bail_dim_basis!("penalty matrix must be square when estimating nullspace");
    }
    if penalty.nrows() == 0 {
        return Ok(0);
    }

    let (_, evals, _) = spectral_summary(penalty)?;
    let tol = spectral_tolerance(&evals);
    Ok(SpectralClassification::new(&evals, tol, spectral_noise_tolerance(&evals)).nullity())
}

#[derive(Debug, Clone)]
pub(crate) struct PsdSpectralSummary {
    pub(crate) min_eigenvalue: f64,
    pub(crate) max_abs_eigenvalue: f64,
    /// The bound [`validate_psd_penalty`] refused a negative eigenvalue beyond:
    /// the NOISE cutoff [`spectral_noise_tolerance`], not the rank cutoff
    /// `effective_rank` was counted at. The two were one number until
    /// `0f72c1e70e` (#2901) moved the rank cutoff to `dim·ε·max|λ|`, and this
    /// field kept reporting the rank cutoff while the check applied the noise
    /// cutoff, 4.5e5 times wider. A caller asserting `min_eigenvalue ≥
    /// −tolerance` on a summary the check had just accepted could then fail on
    /// roundoff the check deliberately admits.
    pub(crate) tolerance: f64,
    pub(crate) effective_rank: usize,
}

pub(crate) fn symmetrize_penalty(penalty: &Array2<f64>) -> Array2<f64> {
    gam_linalg::matrix::symmetrize(penalty)
}

/// Project a (nearly-)symmetric PSD matrix to the PSD cone by clamping its
/// roundoff-level negative eigenvalues to zero. A PenaltyMatrix is by
/// definition PSD; this enforces that contract against the f64 noise floor so
/// callers downstream (PIRLS, REML/LAML, outer-Hessian assembly) never see a
/// quadratic form that goes negative on legitimate β.
///
/// Only the noise floor is clamped. A negative eigenvalue below
/// `−spectral_noise_tolerance` is genuine negative curvature — the matrix is
/// not the roughness functional it claims to be — and is refused as
/// [`BasisError::IndefinitePenalty`] rather than silently replaced by a
/// different PSD penalty (which would also make every later
/// `try_from_dense_psd` refusal unreachable). An eigensolver failure is
/// propagated, never answered with the unprojected matrix.
pub(crate) fn project_penalty_to_psd_cone(
    matrix: &Array2<f64>,
    context: &str,
) -> Result<Array2<f64>, BasisError> {
    let sym = symmetrize_penalty(matrix);
    let n = sym.nrows();
    if n != sym.ncols() {
        crate::bail_dim_basis!(
            "{context}: penalty must be square for the PSD projection, got {}x{}",
            n,
            sym.ncols()
        );
    }
    if n == 0 {
        return Ok(sym);
    }
    let (evals, evecs) = FaerEigh::eigh(&sym, Side::Lower).map_err(BasisError::LinalgError)?;
    let min_ev = evals.iter().copied().fold(f64::INFINITY, f64::min);
    if min_ev >= 0.0 {
        return Ok(sym);
    }
    let noise = spectral_noise_tolerance(&evals);
    if min_ev < -noise {
        return Err(BasisError::IndefinitePenalty {
            context: context.to_string(),
            min_eigenvalue: min_ev,
            tolerance: noise,
            guidance: "a PSD roughness penalty has no negative curvature beyond the \
                       eigensolver's noise floor; the assembled matrix is not the \
                       functional it claims to be"
                .to_string(),
        });
    }
    // `Σ_{λ_k > 0} λ_k v_k v_kᵀ` as one GEMM over the kept eigenvectors.
    let kept: Vec<usize> = (0..evals.len()).filter(|&k| evals[k] > 0.0).collect();
    let kept_vecs = evecs.select(ndarray::Axis(1), &kept);
    let mut weighted = kept_vecs.clone();
    for (mut column, &k) in weighted.columns_mut().into_iter().zip(&kept) {
        column *= evals[k];
    }
    let mut clamped = gam_linalg::faer_ndarray::fast_ab(&weighted, &kept_vecs.t());
    // Final symmetrize to wipe any reconstruction asymmetry at the noise floor.
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (clamped[[i, j]] + clamped[[j, i]]);
            clamped[[i, j]] = v;
            clamped[[j, i]] = v;
        }
    }
    Ok(clamped)
}

/// The relative width of the penalty-spectrum cutoff below which a NEGATIVE
/// eigenvalue is read as roundoff rather than as genuine negative curvature.
///
/// This is a different question from the rank cutoff, and it has the opposite
/// safety direction. The rank cutoff decides how many directions are penalized:
/// too loose and genuinely penalized low-curvature modes are misreported as
/// unpenalized null (measured: a 4th-difference penalty at `m = 300` loses 20
/// degrees of freedom). The noise cutoff decides whether `λ_min < 0` is a
/// numerical artifact or a real indefiniteness worth refusing on: too tight and
/// PSD penalties start being rejected for roundoff.
///
/// They were one constant, so no value could be right for both. Equal today, so
/// this split changes no decision; separating them is what makes the rank cutoff
/// movable without arming every PSD refusal in the crate (#2469).
pub(crate) const SPECTRAL_NOISE_RELATIVE_TOLERANCE: f64 = 1e-10;

/// The canonical penalty-spectrum rank cutoff at a caller-stated dimension:
/// the eigensolver's own backward-error band `dim·ε·max|λ|`.
///
/// This is the SAME predicate the frozen ρ+ψ ranks, the balanced structural
/// rank and `response_geometry` already count with — `gam_linalg::roundoff`'s
/// resolved-eigenvalue band at an exactly-formed operator — so "how many
/// directions does this penalty penalize?" now has one answer on every path
/// (gam#4057, gam#2469). It used to be `dim·1e-10·max|λ|`, four to five decades
/// looser, and that width is not a property of any decomposition: by Weyl a
/// backward-stable symmetric eigensolver resolves an eigenvalue exactly down to
/// `p·ε·‖H‖₂`, and everything above that is a measurement the rank rule has no
/// licence to discard. The measured cost of discarding it was recorded on the
/// old constant itself: a 4th-difference penalty at `m = 300` lost 20 degrees of
/// freedom to an unpenalized null space no `λ` could shrink.
///
/// The dimension is an explicit argument because the consumers do not all score
/// the spectrum they hold: a block's rank is decided at its own dimension,
/// while a floor that must survive a later congruence and renormalization is
/// scored at the EMBEDDED dimension of the assembled block. Making the caller
/// state which one it means is what keeps the two from silently reaching for
/// whichever count is in scope.
///
/// The band is in eigenvalue units, so uniform penalty scaling does not change
/// a rank decision for the same spectrum shape. It is NOT the cutoff below
/// which a negative eigenvalue is read as roundoff — that is
/// [`spectral_noise_tolerance`], a different question with the opposite safety
/// direction, and it does not move with this one.
///
/// Below this band a genuine eigenvalue is indistinguishable from the
/// decomposition's own error, so no spectral threshold can recover it: an
/// `m`-th order difference or Duchon penalty whose smallest genuine relative
/// eigenvalue is `(π/p)^{2m}` reaches `8.8e-16` at `m = 4, p = 400`, under
/// `p·ε = 8.8e-14`. Those nullities must be DECLARED by the basis that knows
/// its polynomial null space (gam#3023), not read off a spectrum.
pub(crate) fn spectral_tolerance_for_dim(dim: usize, evals: &Array1<f64>) -> f64 {
    gam_linalg::roundoff::symmetric_spectrum_rounding_band_at_dim(
        dim,
        evals
            .as_slice()
            .expect("a penalty spectrum is an owned contiguous Array1 from a symmetric eigensolve"),
    )
}

/// The canonical penalty-spectrum rank cutoff for a spectrum scored at its own
/// dimension — a symmetric eigendecomposition returns one eigenvalue per
/// dimension, so `evals.len()` IS the matrix order.
///
/// Takes the spectrum alone. The matrix it came from is deliberately not a
/// parameter: it was only ever read for `.nrows()`, and demanding it locked out
/// every caller holding a spectrum without its Gram, which is why the formula
/// ended up hand-inlined at the sites that could not call this.
pub(crate) fn spectral_tolerance(evals: &Array1<f64>) -> f64 {
    spectral_tolerance_for_dim(evals.len(), evals)
}

/// The canonical cutoff for deciding whether a negative eigenvalue is roundoff.
///
/// Same shape as [`spectral_tolerance`], and a DIFFERENT VALUE since
/// `0f72c1e70e` (#2901): the rank cutoff moved to the eigensolver's own band
/// `dim·ε·max|λ|` and this one kept `SPECTRAL_NOISE_RELATIVE_TOLERANCE = 1e-10`,
/// so the two now differ by about five decades. They were equal when this note
/// was written, and the note said they would not move together; they did not,
/// and it is the note that went stale. `analyze_penalty_block` states the live
/// split correctly: "the rank convention is the eigensolver's own relative
/// band, `ε` per dimension; the noise convention is its own constant and is
/// unrelated to it" (#1561).
pub(crate) fn spectral_noise_tolerance(evals: &Array1<f64>) -> f64 {
    let max_abs_ev = evals
        .iter()
        .copied()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    // The `η = 2⁻¹⁰⁷⁴` term is the arithmetic's absolute error under gradual
    // underflow (see `symmetric_spectrum_rounding_band`): without it a spectrum
    // at subnormal scale has a noise cutoff of exactly zero and a `−η`
    // eigenvalue reads as negative curvature.
    (evals.len().max(1) as f64)
        * (SPECTRAL_NOISE_RELATIVE_TOLERANCE * max_abs_ev + f64::from_bits(1))
}

/// Where a single eigenvalue of a symmetric penalty sits relative to the
/// spectral tolerance — the *only* place the three-way convention is defined.
///
/// A symmetric penalty's spectrum has exactly three structural classes, and
/// conflating any two of them is the #1425 defect class:
///
/// * [`Range`](EigenClass::Range) — `ev > tol`: a direction the penalty
///   genuinely penalizes (positive curvature). Spans `range(S)`; its square
///   root enters the penalty root `R` (so `RᵀR = S` on this subspace).
/// * [`Null`](EigenClass::Null) — `|ev| <= tol`: an *unpenalized* direction
///   (`Sβ = 0`). Spans `null(S)`; this is what gets absorbed into the
///   parametric block so the inner solve sees no flat penalty direction.
/// * [`Negative`](EigenClass::Negative) — `ev < -tol`: a direction of genuine
///   *negative* curvature — the penalty is non-PSD there. This is NEITHER
///   range nor null: it must never be square-rooted into `R` (its sqrt is
///   imaginary) and must never be counted toward `nullity` (it is not
///   unpenalized). The old binary `ev <= tol` split had no name for this
///   class, so it silently mislabeled negative curvature as null space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EigenClass {
    Range,
    Null,
    Negative,
}

impl EigenClass {
    /// Classify a single eigenvalue against a (non-negative) spectral
    /// tolerance. This is the canonical, single-definition partition every
    /// penalty-spectrum consumer routes through.
    #[inline]
    /// Classify one eigenvalue against the two cutoffs the three classes
    /// actually answer to.
    ///
    /// `rank_tol` separates Range from Null — how much curvature counts as
    /// penalized. `noise_tol` separates Null from Negative — how negative a
    /// value must be before it is indefiniteness rather than roundoff. The Null
    /// band is therefore `[-noise_tol, rank_tol]` and is asymmetric whenever the
    /// two differ, which is correct: nothing requires the answer to "is this
    /// direction penalized?" and the answer to "is this negative value real?"
    /// to be the same number, and they have opposite safety directions.
    pub(crate) fn of(eigenvalue: f64, rank_tol: f64, noise_tol: f64) -> EigenClass {
        if eigenvalue > rank_tol {
            EigenClass::Range
        } else if eigenvalue < -noise_tol {
            EigenClass::Negative
        } else {
            EigenClass::Null
        }
    }
}

/// The complete three-way structural partition of a symmetric penalty's
/// spectrum: which eigen-indices are range, null, and negative-curvature.
///
/// This is the single source of truth for `rank` / `nullity` /
/// `negative_dim` and for every subspace basis (`null_basis`, the joint
/// absorption ordering). Building it once from `(evals, tol)` and deriving
/// all answers from it is what makes the range/null/negative convention
/// impossible to apply inconsistently across call sites (#1425).
#[derive(Debug, Clone)]
pub(crate) struct SpectralClassification {
    /// Indices (into the eigenvalue array) with `ev > tol`.
    pub(crate) range_idx: Vec<usize>,
    /// Indices with `|ev| <= tol` — the genuine null space.
    pub(crate) null_idx: Vec<usize>,
    /// Indices with `ev < -tol` — genuine negative curvature (non-PSD).
    pub(crate) negative_idx: Vec<usize>,
    /// The rank cutoff the Range/Null split was computed against.
    pub(crate) rank_tol: f64,
    /// The noise cutoff the Null/Negative split was computed against. Carried
    /// separately because a single stored tolerance cannot reproduce a
    /// two-tolerance partition — a reconstruction from one value would silently
    /// re-merge the two decisions this split exists to separate.
    pub(crate) noise_tol: f64,
}

impl SpectralClassification {
    /// Partition `evals` against `tol` into range / null / negative classes.
    pub(crate) fn new(
        evals: &Array1<f64>,
        rank_tol: f64,
        noise_tol: f64,
    ) -> SpectralClassification {
        let mut range_idx = Vec::new();
        let mut null_idx = Vec::new();
        let mut negative_idx = Vec::new();
        for (i, &ev) in evals.iter().enumerate() {
            match EigenClass::of(ev, rank_tol, noise_tol) {
                EigenClass::Range => range_idx.push(i),
                EigenClass::Null => null_idx.push(i),
                EigenClass::Negative => negative_idx.push(i),
            }
        }
        SpectralClassification {
            range_idx,
            null_idx,
            negative_idx,
            rank_tol,
            noise_tol,
        }
    }

    /// Number of positively-penalized directions, `dim(range(S))`.
    #[inline]
    pub(crate) fn rank(&self) -> usize {
        self.range_idx.len()
    }

    /// Number of genuinely unpenalized directions, `dim(null(S))`. Excludes
    /// negative-curvature directions, which are not unpenalized.
    #[inline]
    pub(crate) fn nullity(&self) -> usize {
        self.null_idx.len()
    }

    /// Number of negative-curvature directions. `> 0` iff the penalty is
    /// non-PSD beyond the noise floor.
    #[inline]
    pub(crate) fn negative_dim(&self) -> usize {
        self.negative_idx.len()
    }

    /// True iff the penalty carries genuine negative curvature (non-PSD).
    #[inline]
    pub(crate) fn is_indefinite(&self) -> bool {
        !self.negative_idx.is_empty()
    }

    /// True iff every eigenvalue is within tolerance of zero (the whole
    /// block is numerically the zero matrix).
    #[inline]
    pub(crate) fn iszero(&self) -> bool {
        self.range_idx.is_empty() && self.negative_idx.is_empty()
    }

    /// Eigenvector columns spanning `null(S)`, or `None` when full-rank.
    pub(crate) fn null_basis(&self, evecs: &Array2<f64>) -> Option<Array2<f64>> {
        if self.null_idx.is_empty() {
            return None;
        }
        Some(evecs.select(Axis(1), &self.null_idx))
    }

    /// Column order for the absorption rotation `Q = [U_range | U_neg | U_null]`:
    /// genuinely-penalized directions first (range, then any non-PSD negative
    /// directions — penalized in the sense of *not unpenalized*), with the
    /// `nullity()` genuine null columns LAST so the absorption stage can take
    /// the trailing block. Within range, descending by eigenvalue for a stable,
    /// well-conditioned leading block.
    pub(crate) fn absorption_order(&self, evals: &Array1<f64>) -> Vec<usize> {
        let mut order: Vec<usize> = (0..evals.len()).collect();
        order.sort_by(|&a, &b| {
            let null_a =
                EigenClass::of(evals[a], self.rank_tol, self.noise_tol) == EigenClass::Null;
            let null_b =
                EigenClass::of(evals[b], self.rank_tol, self.noise_tol) == EigenClass::Null;
            match (null_a, null_b) {
                (false, true) => std::cmp::Ordering::Less,
                (true, false) => std::cmp::Ordering::Greater,
                // Both genuinely null (or both non-null): descending by
                // eigenvalue. NaN/sign ties are unlikely on a symmetric
                // penalty but handled safely.
                _ => evals[b]
                    .partial_cmp(&evals[a])
                    .unwrap_or(std::cmp::Ordering::Equal),
            }
        });
        order
    }
}

pub(crate) fn spectral_summary(
    penalty: &Array2<f64>,
) -> Result<(Array2<f64>, Array1<f64>, Array2<f64>), BasisError> {
    let sym = symmetrize_penalty(penalty);
    if crate::construction::is_diagonal(sym.view()) {
        // A diagonal matrix is its own eigendecomposition: the spectrum is the
        // diagonal and the eigenvectors are the coordinate axes, returned in the
        // ascending order `eigh` uses. A random-effect block is `levels × levels`
        // and diagonal, so this keeps its analysis out of the O(levels³) solver.
        let n = sym.nrows();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| sym[[a, a]].total_cmp(&sym[[b, b]]));
        let evals = order.iter().map(|&j| sym[[j, j]]).collect::<Array1<f64>>();
        let mut evecs = Array2::<f64>::zeros((n, n));
        for (col, &j) in order.iter().enumerate() {
            evecs[[j, col]] = 1.0;
        }
        return Ok((sym, evals, evecs));
    }
    let (evals, evecs) = FaerEigh::eigh(&sym, Side::Lower).map_err(BasisError::LinalgError)?;
    Ok((sym, evals, evecs))
}

pub(crate) fn validate_psd_penalty(
    penalty: &Array2<f64>,
    context: &str,
    guidance: &str,
) -> Result<PsdSpectralSummary, BasisError> {
    if penalty.nrows() != penalty.ncols() {
        crate::bail_dim_basis!("{context}: penalty matrix must be square for PSD validation");
    }
    if penalty.nrows() == 0 {
        return Ok(PsdSpectralSummary {
            min_eigenvalue: 0.0,
            max_abs_eigenvalue: 0.0,
            // An empty block has no spectrum to scale against; carry the noise
            // convention itself, as `analyze_penalty_block_with_op` does.
            tolerance: SPECTRAL_NOISE_RELATIVE_TOLERANCE,
            effective_rank: 0,
        });
    }

    let (_, evals, _) = spectral_summary(penalty)?;
    let tolerance = spectral_noise_tolerance(&evals);
    let classes = SpectralClassification::new(&evals, spectral_tolerance(&evals), tolerance);
    let min_eigenvalue = evals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_abs_eigenvalue = evals
        .iter()
        .copied()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let effective_rank = classes.rank();

    // A PSD penalty has no negative-curvature class. Surface any genuine
    // negative eigendirection as an indefinite-penalty error rather than
    // letting it masquerade as range or null downstream (#1425).
    if classes.is_indefinite() {
        return Err(BasisError::IndefinitePenalty {
            context: context.to_string(),
            min_eigenvalue,
            tolerance,
            guidance: guidance.to_string(),
        });
    }

    Ok(PsdSpectralSummary {
        min_eigenvalue,
        max_abs_eigenvalue,
        tolerance,
        effective_rank,
    })
}

pub fn analyze_penalty_block(penalty: &Array2<f64>) -> Result<CanonicalPenaltyBlock, BasisError> {
    analyze_penalty_block_with_op(penalty, None)
}

pub(crate) fn analyze_penalty_block_with_op(
    penalty: &Array2<f64>,
    op: Option<std::sync::Arc<dyn crate::analytic_penalties::PenaltyOp>>,
) -> Result<CanonicalPenaltyBlock, BasisError> {
    if penalty.nrows() != penalty.ncols() {
        crate::bail_dim_basis!("penalty matrix must be square when analyzing penalty");
    }
    if penalty.nrows() == 0 {
        return Ok(CanonicalPenaltyBlock {
            sym_penalty: Array2::<f64>::zeros((0, 0)),
            eigenvalues: Array1::<f64>::zeros(0),
            eigenvectors: Array2::<f64>::zeros((0, 0)),
            rank: 0,
            nullity: 0,
            negative_dim: 0,
            // An empty block has no spectrum to scale against; carry the
            // conventions themselves rather than a literal standing in for them.
            // The rank convention is the eigensolver's own relative band, `ε`
            // per dimension (gam#4057); the noise convention is its own
            // constant and is unrelated to it.
            rank_tol: f64::EPSILON,
            noise_tol: SPECTRAL_NOISE_RELATIVE_TOLERANCE,
            iszero: true,
            op,
        });
    }

    let (sym, evals, evecs) = spectral_summary(penalty)?;
    let tol = spectral_tolerance(&evals);
    // Route the entire range / null / negative-curvature partition through the
    // single canonical classifier so this block can never disagree with any
    // other penalty-spectrum consumer about which directions are unpenalized
    // (the #1425 defect class). `nullity` is the genuine null space
    // (`|ev| <= tol`); negative-curvature directions are tracked separately in
    // `negative_dim` and are neither range nor null.
    let noise_tol = spectral_noise_tolerance(&evals);
    let classes = SpectralClassification::new(&evals, tol, noise_tol);
    Ok(CanonicalPenaltyBlock {
        sym_penalty: sym,
        eigenvalues: evals,
        eigenvectors: evecs,
        rank: classes.rank(),
        nullity: classes.nullity(),
        negative_dim: classes.negative_dim(),
        rank_tol: tol,
        noise_tol,
        iszero: classes.iszero(),
        op,
    })
}

/// Extract the orthonormal basis of `null(S)` from a `CanonicalPenaltyBlock`.
///
/// Returns `Some(U_null)` with `U_null.ncols() == block.nullity` when the
/// block has a non-trivial null space; `None` when the block is full-rank
/// (`block.nullity == 0`). The columns of `U_null` are the eigenvectors of
/// `block.sym_penalty` at eigenvalues `|ev| ≤ block.rank_tol` (genuine null
/// directions only — never the negative-curvature class) — exactly the
/// directions along which `Sβ = 0` and on which `H_pen = H_loglik + S` carries no
/// curvature from the penalty. These are the directions that must be
/// absorbed into the parametric block at construction time so that the
/// smooth's design is orthogonal to its own null space and the inner Newton
/// solve does not get stuck refusing a non-existent stationary point.
pub(crate) fn nullspace_basis_from_block(block: &CanonicalPenaltyBlock) -> Option<Array2<f64>> {
    if block.nullity == 0 {
        return None;
    }
    // Derive the null basis from the canonical classifier so the columns it
    // selects are exactly the directions counted in `block.nullity`
    // (`|ev| <= tol`), never the negative-curvature directions (#1425).
    SpectralClassification::new(&block.eigenvalues, block.rank_tol, block.noise_tol)
        .null_basis(&block.eigenvectors)
}

/// Compute the joint-null absorption rotation for a smooth with one or more
/// active penalty blocks.
///
/// Given the smooth's active penalties `S_1, ..., S_K` (all `p × p`,
/// symmetric PSD, in the same local coordinate system), return `Q` such
/// that `Q = [U_range | U_null]` with `U_null` spanning the *joint* null
/// space `null(Σ_k S_k)` — i.e., the directions annihilated by every
/// active penalty.
///
/// Why the joint and not the per-block null: a per-block null
/// `null(S_k)` may be penalized by some other `S_j` (`j ≠ k`), so
/// absorbing it would lose smoothing the data is paying for. Only
/// directions in the joint null are *genuinely* unpenalized and qualify
/// for absorption into the parametric block.
///
/// Returns `None` when there is no penalty (`penalties.is_empty()`),
/// when the local dimension is zero, or when the joint penalty is
/// full-rank (joint nullity = 0). A non-trivial `joint_nullity` is the
/// only state encoded as `Some`.
pub(crate) fn compute_joint_null_rotation(
    penalties: &[ActivePenalty],
) -> Result<Option<JointNullRotation>, BasisError> {
    if penalties.is_empty() {
        return Ok(None);
    }
    let p = penalties[0].matrix.nrows();
    if p == 0 {
        return Ok(None);
    }
    for (k, penalty) in penalties.iter().enumerate() {
        let s = &penalty.matrix;
        if s.nrows() != p || s.ncols() != p {
            crate::bail_dim_basis!(
                "compute_joint_null_rotation: penalty[{}] is {}×{}, expected {}×{}",
                k,
                s.nrows(),
                s.ncols(),
                p,
                p
            );
        }
    }
    let mut s_sum = Array2::<f64>::zeros((p, p));
    for penalty in penalties {
        s_sum += &penalty.matrix;
    }
    let (_, evals, evecs) = spectral_summary(&s_sum)?;
    let tol = spectral_tolerance(&evals);
    let noise_tol = spectral_noise_tolerance(&evals);
    // Classify the joint penalty `Σ_k S_k` through the single canonical
    // partition. Only the genuine joint null (`|ev| <= tol`) is absorbed; a
    // negative joint eigenvalue (`ev < -tol`) is negative curvature, NOT an
    // unpenalized direction, and stays in the leading (non-absorbed) block
    // (#1425).
    let classes = SpectralClassification::new(&evals, tol, noise_tol);
    let joint_nullity = classes.nullity();
    if joint_nullity == 0 {
        return Ok(None);
    }
    // Order columns of Q as [U_range | U_neg | U_null]: the absorption stage
    // takes the trailing `joint_nullity` columns as the absorbed parametric
    // block, so the genuine null columns must come last and negative-curvature
    // columns must NOT be among them.
    let order = classes.absorption_order(&evals);
    let rotation = evecs.select(Axis(1), &order);
    Ok(Some(JointNullRotation {
        rotation,
        joint_nullity,
    }))
}

/// Canonicalize candidate matrices and partition them into active penalty
/// identities and separately typed dropped diagnostics.
///
/// A retained candidate is emitted as one [`ActivePenalty`], so its matrix,
/// nullity, null basis, operator, semantic source, and normalization can never
/// acquire different positional offsets. Rank-zero candidates exist only in
/// `FilteredPenalties::dropped` and therefore cannot be indexed as matrices.
pub fn filter_penalty_candidates(
    candidates: Vec<PenaltyCandidate>,
) -> Result<FilteredPenalties, BasisError> {
    let mut active = Vec::with_capacity(candidates.len());
    let mut dropped = Vec::new();

    for (original_index, candidate) in candidates.into_iter().enumerate() {
        let PenaltyCandidate {
            matrix,
            source,
            normalization_scale,
            kronecker_factors,
            op,
        } = candidate;
        let structural_null_frame = matrix.structural_null_frame().cloned();
        let energy_factor = matrix.factor().clone();
        let analysis = analyze_penalty_block_with_op(&matrix, op)?;
        // A declared frame as wide as the chart says the seminorm vanishes on
        // EVERY representable function: the cyclic harmonic roughness on three
        // translates, whose discrete frequency-zero and frequency-one modes
        // `{1, sin, cos}` are all of `R³`. Its spectrum then holds nothing but
        // the fundamental's spline alias energy, the same energy the
        // declaration exists to keep from being read as curvature (#2445), so
        // the block is structurally zero on this chart and is dropped like
        // one. Because an orthonormal frame never has more columns than rows,
        // this is also exactly the case in which honouring a declaration would
        // remove every penalized direction the spectrum resolved.
        let declared_whole_chart = structural_null_frame.as_ref().is_some_and(|frame| {
            frame.nrows() == analysis.sym_penalty.nrows()
                && frame.ncols() >= analysis.sym_penalty.nrows()
        });
        let dropped_reason = if analysis.rank == 0 {
            Some(if analysis.iszero {
                PenaltyDropReason::ZeroMatrix
            } else {
                PenaltyDropReason::NumericalRankZero
            })
        } else if declared_whole_chart {
            Some(PenaltyDropReason::DeclaredNullOnWholeChart)
        } else {
            None
        };
        let kronecker_factors =
            validated_kronecker_factors(kronecker_factors, &analysis.sym_penalty);
        if let Some(reason) = dropped_reason {
            log::trace!(
                "Dropped inactive penalty block source={:?} original_index={} reason={:?}",
                source,
                original_index,
                reason
            );
            dropped.push(DroppedPenaltyInfo {
                source,
                original_index,
                reason,
                normalization_scale,
            });
        } else {
            // A builder that carried a structural null frame has DECLARED its
            // seminorm's null space as a theorem, and that declaration outranks
            // a rank test on a matrix the same builder deliberately conditioned
            // (gam#1561). The Duchon builder places a `√ε`-relative ridge on
            // its affine slope columns so the affine trend "stays in the
            // EFFECTIVE NULL SPACE while the slopes remain structurally
            // (non-zero) penalized"; `√ε` is seven orders above the band
            // `analysis.nullity` was counted at, so without this the record
            // leaves here saying the direction is penalized and every
            // consumer of `nullity` -- `nullspace_dims`, and through it
            // `canonicalize_penalty_spec_declared` and `log|S|₊` -- believes
            // it. `spectral_tolerance_for_dim`'s own doc reaches the same
            // conclusion from the other side: a nullity the decomposition's
            // error swallows "must be DECLARED by the basis that knows its
            // polynomial null space (gam#3023), not read off a spectrum".
            //
            // A declaration only ever REMOVES directions, the direction
            // `gam_problem::structural_penalty_root` already resolves the same
            // way on the custom-family route: a block that resolves MORE null
            // space than it declares keeps the spectrum's answer, because
            // losing rank beyond a structural declaration is something the
            // DATA can do and telling that apart from a formation error needs
            // a band no producer carries yet.
            let declared_null_dim = structural_null_frame
                .as_ref()
                .filter(|frame| frame.nrows() == analysis.sym_penalty.nrows())
                .map_or(analysis.nullity, |frame| frame.ncols());
            // `declared_null_dim < nrows` here (the whole-chart declaration was
            // dropped above), so `removed < analysis.rank` and a penalized
            // direction always survives the declaration.
            let removed = declared_null_dim.saturating_sub(analysis.nullity);
            let rank = analysis.rank - removed;
            let nullity = analysis.nullity + removed;
            // The declared frame IS the null basis when the declaration is what
            // was honoured: it is orthonormal by `with_structural_null_frame`'s
            // own check and spans exactly the `nullity` directions now counted.
            let null_basis = if removed == 0 {
                nullspace_basis_from_block(&analysis)
            } else {
                structural_null_frame.clone()
            };
            log::trace!(
                "Retained penalty block source={:?} original_index={} rank={} \
                 nullity={} declared={} has_op={} has_null_basis={}",
                source,
                original_index,
                rank,
                nullity,
                declared_null_dim,
                analysis.op.is_some(),
                null_basis.is_some(),
            );
            active.push(ActivePenalty {
                matrix: analysis.sym_penalty,
                nullity,
                null_eigenvectors: null_basis,
                op: analysis.op,
                info: ActivePenaltyInfo {
                    source,
                    original_index,
                    effective_rank: rank,
                    normalization_scale,
                    kronecker_factors,
                    structural_null_frame,
                    // The candidate's own factor, carried rather than
                    // re-derived. `ConstructiveQuadratic` documents it as the
                    // authoritative representation and says rank logic must use
                    // it; this is the point where the record stops being a
                    // candidate and the factor would otherwise be dropped.
                    //
                    // `try_from_dense_psd` reconstructs a factor from the dense
                    // Gram's spectrum, so for a bridged factory the factor is a
                    // function of the matrix and carries nothing the matrix does
                    // not. It is carried anyway: `AᵀA` is the matrix either way,
                    // and a reader gains nothing by having to know which
                    // constructor a factory used. `matrix` here is the SYMMETRIZED
                    // Gram, so the two agree to that symmetrization's rounding.
                    energy_factor: Some(energy_factor),
                },
            });
        }
    }

    Ok(FilteredPenalties { active, dropped })
}

#[cfg(test)]
mod atomic_penalty_record_tests {
    use std::sync::Arc;

    use ndarray::array;

    use crate::analytic_penalties::PenaltyOp;

    use super::*;

    fn assert_matrix_roundoff_equal(actual: &Array2<f64>, expected: &Array2<f64>) {
        assert_eq!(actual.dim(), expected.dim());
        let scale = expected
            .iter()
            .fold(1.0_f64, |current, value| current.max(value.abs()));
        let tolerance = 32.0 * f64::EPSILON * scale;
        let max_error = actual
            .iter()
            .zip(expected.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_error <= tolerance,
            "canonical PSD reconstruction changed a penalty beyond roundoff: max error {max_error:e}, tolerance {tolerance:e}"
        );
    }

    #[test]
    fn diagonal_spectral_summary_matches_dense_eigh() {
        // Unsorted, with a repeated eigenvalue and a two-dimensional null space.
        let diag = array![3.0, 0.0, 1.5, 3.0, 0.0, 0.25];
        let penalty = Array2::from_diag(&diag);
        let (sym, evals, evecs) = spectral_summary(&penalty).expect("diagonal spectrum");
        let (dense_evals, dense_evecs) =
            FaerEigh::eigh(&sym, Side::Lower).expect("dense eigendecomposition");
        for (closed, dense) in evals.iter().zip(dense_evals.iter()) {
            assert!((closed - dense).abs() <= 32.0 * f64::EPSILON * 3.0, "{evals} vs {dense_evals}");
        }
        assert_matrix_roundoff_equal(&evecs.t().dot(&evecs), &Array2::eye(diag.len()));
        // Eigenvectors inside a repeated eigenvalue are only defined up to a
        // rotation, so compare the spectral projector of each distinct value.
        for value in [0.0, 0.25, 1.5, 3.0] {
            let projector = |values: &Array1<f64>, vectors: &Array2<f64>| {
                let cols: Vec<usize> = (0..values.len())
                    .filter(|&j| (values[j] - value).abs() <= 1e-12)
                    .collect();
                let basis = vectors.select(Axis(1), &cols);
                basis.dot(&basis.t())
            };
            assert_matrix_roundoff_equal(
                &projector(&evals, &evecs),
                &projector(&dense_evals, &dense_evecs),
            );
        }
        let block = analyze_penalty_block(&penalty).expect("diagonal block");
        assert_eq!((block.rank, block.nullity, block.negative_dim), (4, 2, 0));
    }

    /// The cyclic harmonic roughness declares `{1, sin, cos}` null. On three
    /// translates that frame IS the chart, so the block is structurally zero
    /// and is dropped rather than refused; the spectrum still resolves two
    /// alias-energy directions there, which is what the declaration outranks.
    /// On five translates the same declaration leaves two penalized
    /// directions and the block stays active with nullity three.
    #[test]
    fn cyclic_harmonic_roughness_on_three_translates_is_structurally_zero() {
        let candidate = |num_basis: usize| PenaltyCandidate {
            matrix: ConstructiveQuadratic::from_energy_factor(
                cyclic_bspline_harmonic_penalty_factor(2, num_basis, 1.0, 2)
                    .expect("harmonic factor"),
                "test cyclic harmonic roughness",
            )
            .expect("constructive harmonic roughness")
            .with_structural_null_frame(
                cyclic_harmonic_null_frame(num_basis).expect("harmonic frame"),
                "test cyclic harmonic frame",
            )
            .expect("declared frame"),
            source: PenaltySource::Primary,
            normalization_scale: 1.0,
            kronecker_factors: None,
            op: None,
        };

        let three = filter_penalty_candidates(vec![candidate(3)]).expect("three translates");
        assert!(three.active.is_empty());
        assert_eq!(three.dropped.len(), 1);
        assert_eq!(three.dropped[0].reason, PenaltyDropReason::DeclaredNullOnWholeChart);
        // Positive control on the premise: the spectrum alone would have
        // called this block penalized.
        let spectrum = analyze_penalty_block(candidate(3).matrix.dense()).expect("spectrum");
        assert!(spectrum.rank > 0, "the alias energy must be visible to the rank test");

        let five = filter_penalty_candidates(vec![candidate(5)]).expect("five translates");
        assert!(five.dropped.is_empty());
        assert_eq!(five.active.len(), 1);
        assert_eq!(five.active[0].nullity, 3);
        assert_eq!(five.active[0].info.effective_rank, 2);
    }

    #[test]
    fn dropped_candidate_cannot_shift_atomic_active_penalty_identity_2315() {
        let primary_matrix = array![[4.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let primary_op: Arc<dyn PenaltyOp> = Arc::new(primary_matrix.clone());
        let secondary_matrix = array![[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.0]];

        let filtered = filter_penalty_candidates(vec![
            PenaltyCandidate {
                matrix: ConstructiveQuadratic::zero(3),
                source: PenaltySource::Other("dropped-before-active".to_string()),
                normalization_scale: 11.0,
                kronecker_factors: None,
                op: None,
            },
            PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    primary_matrix.clone(),
                    "atomic primary test penalty",
                )
                .expect("constructive primary"),
                source: PenaltySource::Primary,
                normalization_scale: 13.0,
                kronecker_factors: None,
                op: Some(Arc::clone(&primary_op)),
            },
            PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    secondary_matrix.clone(),
                    "atomic secondary test penalty",
                )
                .expect("constructive secondary"),
                source: PenaltySource::DoublePenaltyNullspace,
                normalization_scale: 17.0,
                kronecker_factors: None,
                op: None,
            },
        ])
        .expect("canonical penalty filtering");

        assert_eq!(filtered.dropped.len(), 1);
        let dropped = &filtered.dropped[0];
        assert_eq!(dropped.original_index, 0);
        assert_eq!(
            dropped.source,
            PenaltySource::Other("dropped-before-active".to_string())
        );
        assert_eq!(dropped.reason, PenaltyDropReason::ZeroMatrix);
        assert_eq!(dropped.normalization_scale, 11.0);

        assert_eq!(filtered.active.len(), 2);
        let primary = &filtered.active[0];
        assert_eq!(primary.info.original_index, 1);
        assert_eq!(primary.info.source, PenaltySource::Primary);
        assert_eq!(primary.info.effective_rank, 1);
        assert_eq!(primary.info.normalization_scale, 13.0);
        assert_matrix_roundoff_equal(&primary.matrix, &primary_matrix);
        assert_eq!(primary.nullity, 2);
        assert_eq!(
            primary
                .null_eigenvectors
                .as_ref()
                .expect("rank-one primary has a null basis")
                .ncols(),
            primary.nullity
        );
        let retained_op = primary.op.as_ref().expect("primary operator retained");
        assert!(Arc::ptr_eq(retained_op, &primary_op));
        assert_eq!(retained_op.as_dense(), primary.matrix);

        let secondary = &filtered.active[1];
        assert_eq!(secondary.info.original_index, 2);
        assert_eq!(secondary.info.source, PenaltySource::DoublePenaltyNullspace);
        assert_eq!(secondary.info.effective_rank, 2);
        assert_eq!(secondary.info.normalization_scale, 17.0);
        assert_matrix_roundoff_equal(&secondary.matrix, &secondary_matrix);
        assert_eq!(secondary.nullity, 1);
        assert_eq!(
            secondary
                .null_eigenvectors
                .as_ref()
                .expect("rank-two secondary has a null basis")
                .ncols(),
            secondary.nullity
        );
        assert!(secondary.op.is_none());
    }
}

/// Re-normalize already-constrained 1-D B-spline penalty candidates to unit
/// Frobenius norm *in the constrained coordinate frame*.
///
/// The raw (pre-identifiability) wiggliness/ridge penalty is Frobenius-normalized
/// at construction, but the sum-to-zero identifiability transform `Zᵀ S Z`
/// perturbs `‖S‖_F` away from 1 (open `bs="ps"` order-2 drifts to ≈0.99967). The
/// block the REML smoothing parameter `λ` actually multiplies is the *shipped*,
/// constrained penalty, and the REML objective is evaluated entirely in
/// constrained coordinates — so the shipped penalty must carry unit Frobenius
/// norm *there*, matching `normalize_penalty_in_constrained_space` used by
/// cr / duchon / tensor (the #1364/#1365/#1366/#1401 normalization class).
/// Normalizing only the raw penalty (before the constraint) leaves `λ` on a
/// slightly basis-dependent scale; this folds the residual constraint-transform
/// factor out so `‖S‖_F = 1` in the frame that REML scores.
///
/// Fit-invariant at the REML optimum: rescaling `S → S/c` only rescales the
/// recorded `λ̂` by `c`. Scaling a block never changes its rank, so this cannot
/// alter which penalties `filter_penalty_candidates` keeps active.  The norm is
/// accumulated with a scaled sum of squares so admission has no unit-dependent
/// absolute floor and cannot overflow merely because individual entries are
/// representable.
fn stable_frobenius_norm(matrix: &ConstructiveQuadratic) -> f64 {
    let mut scale = 0.0_f64;
    let mut sum_squares = 1.0_f64;
    for magnitude in matrix.iter().map(|value| value.abs()) {
        if magnitude == 0.0 {
            continue;
        }
        if scale < magnitude {
            let ratio = scale / magnitude;
            sum_squares = 1.0 + sum_squares * ratio * ratio;
            scale = magnitude;
        } else {
            let ratio = magnitude / scale;
            sum_squares += ratio * ratio;
        }
    }
    if scale == 0.0 {
        0.0
    } else {
        scale * sum_squares.sqrt()
    }
}

fn renormalize_constrained_penalty_candidates(
    mut candidates: Vec<PenaltyCandidate>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    for candidate in &mut candidates {
        let frob = stable_frobenius_norm(&candidate.matrix);
        if !frob.is_finite() {
            crate::bail_invalid_basis!("constrained penalty Frobenius norm is not representable");
        }
        if frob > 0.0 {
            let reciprocal = 1.0 / frob;
            if !reciprocal.is_finite() {
                crate::bail_invalid_basis!(
                    "constrained penalty is too small to normalize representably"
                );
            }
            let combined_scale = candidate.normalization_scale * frob;
            if !combined_scale.is_finite()
                || (candidate.normalization_scale > 0.0 && combined_scale == 0.0)
            {
                crate::bail_invalid_basis!(
                    "constrained penalty normalization scale is not representable"
                );
            }
            candidate.matrix = candidate
                .matrix
                .scaled(reciprocal, "constrained penalty normalization")?;
            candidate.normalization_scale = combined_scale;
        }
    }
    Ok(candidates)
}

/// Restrict a complete candidate set through one composed coefficient chart.
///
/// The transform is applied to each authoritative energy factor (`A → A M`),
/// never to a rounded dense Gram. This makes PSD and the structural null space
/// invariant under the fold-specific chart by construction (#2318).
fn restrict_penalty_candidates(
    candidates: Vec<PenaltyCandidate>,
    transform: Option<&Array2<f64>>,
    context: &str,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let Some(transform) = transform else {
        return Ok(candidates);
    };
    let gauge = gam_problem::Gauge::from_block_transforms(&[transform.clone()]);
    candidates
        .into_iter()
        .map(|candidate| {
            let PenaltyCandidate {
                matrix,
                source,
                normalization_scale,
                kronecker_factors: _,
                op: _,
            } = candidate;
            Ok(PenaltyCandidate {
                matrix: matrix.restricted(&gauge, context)?,
                source,
                normalization_scale,
                kronecker_factors: None,
                op: None,
            })
        })
        .collect()
}

/// Rebuild the double-penalty null-space shrinkage ridge in the FINAL
/// (post-identifiability) coefficient chart.
///
/// `bspline_penalty_candidates` builds the function-space block
/// `R = G N(NᵀGN)⁻¹NᵀG` in the raw chart. An identifiability map `M`
/// restricts both physical penalties by congruence, `S_c=MᵀSM` and
/// `R_c=MᵀRM`. If `M` removes part of `null(S)`, merely retaining `R_c`
/// also retains metric coupling to the removed direction. Rebuilding from the
/// surviving structural null space of the retained energy factor gives the L²
/// norm of exactly the null component that remains representable in the final
/// chart.
///
/// The rebuild is METRIC-CONSISTENT (`rebuild_metric_consistent_ridge`): the
/// raw ridge `G Z (ZᵀGZ)⁻¹ ZᵀG` carries the function metric's action on the null
/// space through the congruence (`R_c v = G_c v` for `v ∈ null(S_c)`), and the
/// rebuilt block is the constrained-chart COMPLEMENTARY metric ridge
/// `N (Nᵀ G_c N) Nᵀ` (`N = null(S_c)`): its range is exactly `null(S_c)`, so
/// `S_c · R = 0` (a second REML coordinate that shrinks ONLY the null space,
/// #2372), while it still charges each null direction its function `L²` energy
/// (SPEC rule 5) — unlike a raw coefficient-space projector, which would change
/// under basis rescaling, or the raw projector `G_c N (Nᵀ G_c N)⁻¹ Nᵀ G_c`, whose
/// range `span(G_c N)` leaks into `range(S_c)` and re-penalizes curvature. The rebuilt ridge's
/// `normalization_scale` is reset to `1.0`; the subsequent
/// `renormalize_constrained_penalty_candidates` pass folds in its unit-Frobenius
/// scale just as for every other constrained block.
fn rebuild_double_penalty_nullspace_in_constrained_chart(
    mut candidates: Vec<PenaltyCandidate>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let has_ridge = candidates
        .iter()
        .any(|c| matches!(c.source, PenaltySource::DoublePenaltyNullspace));
    if !has_ridge {
        return Ok(candidates);
    }
    // Select the wiggliness penalty by `PenaltySource::Primary` EXPLICITLY rather
    // than "the first non-ridge block". `bspline_penalty_candidates` emits exactly
    // one `Primary` (the bending penalty) plus the optional ridge, so the two are
    // equivalent today. The explicit match is robust to a future per-axis
    // boundary / anchor penalty being added to the 1-D candidate set: such a block
    // would be a non-`Primary`, non-ridge candidate, and a `find(!ridge)` lookup
    // could then mis-pick it and rebuild the projector from the wrong null space.
    // Deriving the ridge from `null(S_c)` only makes sense for the genuine
    // wiggliness penalty, so we pin that selection here.
    let primary_candidate = candidates
        .iter()
        .find(|c| matches!(c.source, PenaltySource::Primary))
        .ok_or_else(|| {
            BasisError::InvalidInput(
                "double-penalty B-spline has a null-space shrinkage ridge but no primary wiggliness penalty to derive its constrained null space from".to_string(),
            )
        })?;
    let primary_constrained = primary_candidate.matrix.scaled(
        primary_candidate.normalization_scale,
        "physical constrained B-spline roughness",
    )?;
    let p = primary_constrained.nrows();
    if p == 0 {
        // A frozen chart with no columns: the collection's gauge found every
        // coefficient direction of this design carried by other terms (a
        // factor-by level with a single row). The coefficient space is empty,
        // so every candidate is already the empty quadratic and there is no
        // null space left to rebuild a ridge on.
        return Ok(candidates);
    }
    for candidate in &mut candidates {
        if matches!(candidate.source, PenaltySource::DoublePenaltyNullspace) {
            // Undo the raw-chart Frobenius normalizations before rebuilding.
            // The two physical congruence transforms are covariant under any
            // basis change; their independently normalized working matrices
            // are not.
            let ridge_constrained = candidate.matrix.scaled(
                candidate.normalization_scale,
                "physical constrained B-spline null ridge",
            )?;
            candidate.matrix =
                rebuild_metric_consistent_ridge(&primary_constrained, &ridge_constrained)?
                    .unwrap_or_else(|| ConstructiveQuadratic::zero(p));
            candidate.normalization_scale = 1.0;
            candidate.op = None;
        }
    }
    Ok(candidates)
}

pub(crate) fn validated_kronecker_factors(
    factors: Option<Vec<Array2<f64>>>,
    matrix: &Array2<f64>,
) -> Option<Vec<Array2<f64>>> {
    let factors = factors?;
    let Some((first, rest)) = factors.split_first() else {
        return None;
    };
    let mut kron = first.clone();
    for factor in rest {
        kron = gam_problem::penalty_matrix::kronecker_product(&kron, factor);
    }
    if kron.dim() != matrix.dim() {
        return None;
    }

    let scale = kron
        .iter()
        .chain(matrix.iter())
        .fold(0.0_f64, |acc, &value| acc.max(value.abs()))
        .max(1.0);
    let max_abs_diff = kron
        .iter()
        .zip(matrix.iter())
        .fold(0.0_f64, |acc, (&lhs, &rhs)| acc.max((lhs - rhs).abs()));
    (max_abs_diff <= scale * 1e-10).then_some(factors)
}

/// Assemble the raw (pre-identifiability) penalty candidates for a 1-D B-spline.
///
/// The wiggliness penalty `S_bend` is always present. When `double_penalty` is
/// enabled on a free (non-boundary-conditioned) basis we additionally emit the
/// null-space shrinkage block (Marra & Wood 2011, in the FUNCTION-SPACE form
/// `G Z (ZᵀGZ)⁻¹ ZᵀG` with `G` the exact basis Gram) as a *separate* REML
/// coordinate, so that REML can drive an unsupported term's constant/linear
/// part to `EDF → 0` independently of its wiggliness (mgcv `select = TRUE`).
///
/// Both candidates are Frobenius-normalized to unit norm exactly the way the
/// Duchon / constant-curvature / tensor-B-spline paths already normalize their
/// own primary + `DoublePenaltyNullspace` blocks. This normalization is what
/// makes the second smoothing parameter `λ_nullspace` *identifiable*: an
/// an un-normalized null-function ridge can sit on a wildly different scale
/// from the raw bending penalty, leaving the outer REML objective nearly flat
/// along the `λ_nullspace` coordinate. Under that flat coordinate REML weakened
/// the wiggliness penalty instead of shrinking the term out, which *inflated*
/// the smooth's EDF rather than reducing it (#1266). With both blocks on a
/// common (unit-Frobenius) scale the coordinate is identified and the double
/// penalty shrinks — never inflates — null-space / unsupported terms.
fn bspline_penalty_candidates(
    s_bend_raw: &ConstructiveQuadratic,
    spec: &BSplineBasisSpec,
    knots: &Array1<f64>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    // Build in the raw chart whenever requested. Endpoint conditions and
    // identifiability transforms may remove only part of the polynomial null
    // space; the metric-consistent constrained-chart rebuild below retains the
    // surviving function component and the active-candidate filter drops the
    // block only when no null direction remains.
    let want_nullspace = spec.double_penalty;
    let shrinkage = if want_nullspace {
        // Function-space shrinkage (SPEC rule 5): the ridge penalizes
        // `∫(null component of f)²` via the exact basis Gram, so the penalized
        // quantity is a property of the fitted function, invariant to how the
        // B-spline basis happens to be scaled or parameterized.
        let gram = bspline_function_gram(knots, spec.degree)?;
        function_space_nullspace_shrinkage(s_bend_raw.dense(), &gram)?
    } else {
        None
    };

    // Without an active null-space block, still Frobenius-normalize the bending
    // penalty (recording the norm in `normalization_scale`) exactly the way the
    // double-penalty branch below and the cr / duchon / constant-curvature /
    // tensor paths already do. The shipped design penalty is `β'(S/c)β`; the
    // REML smoothing parameter `λ` multiplies that *normalized* block, and the
    // outer optimizer's λ-search (log-λ brackets, seed screening, the implicit
    // prior on λ) is calibrated for a unit-Frobenius penalty. Shipping the raw
    // `S` (scale 1.0) put `λ` on a basis-dependent scale, so REML stopped at a
    // smaller effective `λ` and failed to fully shrink the penalty null space:
    // `s(x, bs="ps")` over-fit data whose signal is the null space (a straight
    // line), landing at EDF ~5 with spurious curvature while the normalized
    // `bs="cr"` correctly collapsed to EDF ≈ 2 on the same data (#1365). At the
    // REML optimum the fit is invariant to this normalization (only the recorded
    // `λ̂` rescales by `c`); it just removes the scale miscalibration of the
    // λ-search heuristics.
    let Some(shrinkage) = shrinkage else {
        let (_, bend_scale) = normalize_penalty(s_bend_raw.dense());
        return Ok(vec![PenaltyCandidate {
            matrix: s_bend_raw.scaled(1.0 / bend_scale, "normalized B-spline roughness")?,
            source: PenaltySource::Primary,
            normalization_scale: bend_scale,
            kronecker_factors: None,
            op: None,
        }]);
    };

    let (_, bend_scale) = normalize_penalty(s_bend_raw.dense());
    let (ridge_norm, ridge_scale) = normalize_penalty(&shrinkage);
    Ok(vec![
        PenaltyCandidate {
            matrix: s_bend_raw.scaled(1.0 / bend_scale, "normalized B-spline roughness")?,
            source: PenaltySource::Primary,
            normalization_scale: bend_scale,
            kronecker_factors: None,
            op: None,
        },
        PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                ridge_norm,
                "B-spline null-function ridge",
            )?,
            source: PenaltySource::DoublePenaltyNullspace,
            normalization_scale: ridge_scale,
            kronecker_factors: None,
            op: None,
        },
    ])
}

/// Exact L² Gram `G = ∫ b(x) b(x)ᵀ dx` of a piecewise-polynomial 1-D basis,
/// assembled span-by-span with a `points_per_span`-point Gauss–Legendre rule.
/// An `m`-point rule is exact for polynomial integrands of degree `≤ 2m − 1`
/// on every span, so choosing `points_per_span = degree + 1` makes the Gram of
/// a degree-`degree` spline basis exact (the integrand `b_i b_j` has degree
/// `2·degree` per span).
pub(crate) fn piecewise_polynomial_function_gram(
    breaks: &[f64],
    points_per_span: usize,
    eval: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Array2<f64>, BasisError>,
) -> Result<Array2<f64>, BasisError> {
    if points_per_span == 0 {
        crate::bail_invalid_basis!(
            "function-space Gram requires at least one quadrature point per span"
        );
    }
    if breaks.len() < 2 {
        crate::bail_invalid_basis!("function-space Gram requires at least one knot span");
    }
    if breaks.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_basis!("function-space Gram breakpoints must all be finite");
    }
    if breaks.windows(2).any(|span| span[1] < span[0]) {
        crate::bail_invalid_basis!("function-space Gram breakpoints must be nondecreasing");
    }
    let (nodes, weights) = gam_math::special::gauss_legendre(points_per_span);
    let mut quad_x = Vec::with_capacity((breaks.len() - 1) * points_per_span);
    let mut quad_w = Vec::with_capacity(quad_x.capacity());
    for span in breaks.windows(2) {
        let (a, b) = (span[0], span[1]);
        if !(b > a) {
            continue;
        }
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        for (&t, &w) in nodes.iter().zip(weights.iter()) {
            quad_x.push(mid + half * t);
            quad_w.push(half * w);
        }
    }
    if quad_x.is_empty() {
        crate::bail_invalid_basis!(
            "function-space Gram: every knot span is degenerate (zero length)"
        );
    }
    let x = Array1::from(quad_x);
    let design = eval(x.view())?;
    if design.nrows() != x.len() {
        crate::bail_dim_basis!(
            "function-space Gram evaluator returned {} rows for {} quadrature points",
            design.nrows(),
            x.len()
        );
    }
    if design.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_basis!(
            "function-space Gram evaluator returned a non-finite basis value"
        );
    }
    let mut weighted = design.clone();
    for (mut row, &w) in weighted.axis_iter_mut(Axis(0)).zip(quad_w.iter()) {
        row *= w.sqrt();
    }
    Ok(fast_ata(&weighted))
}

/// Exact Gram of the raw (free-end) B-spline basis over its modeling interval
/// `[t_d, t_{K−1−d}]` (the span where the partition of unity holds).
pub fn bspline_function_gram(
    knots: &Array1<f64>,
    degree: usize,
) -> Result<Array2<f64>, BasisError> {
    let k = knots.len();
    if k < 2 * (degree + 1) {
        crate::bail_invalid_basis!(
            "B-spline function Gram requires at least {} knots for degree {degree}, got {k}",
            2 * (degree + 1)
        );
    }
    let mut breaks = Vec::<f64>::with_capacity(k - 2 * degree);
    for i in degree..=(k - 1 - degree) {
        let t = knots[i];
        if breaks.last().is_none_or(|&prev| t > prev) {
            breaks.push(t);
        }
    }
    piecewise_polynomial_function_gram(&breaks, degree + 1, &mut |pts| {
        let (basis, _) = create_basis::<Dense>(
            pts,
            KnotSource::Provided(knots.view()),
            degree,
            BasisOptions::value(),
        )?;
        Ok((*basis).clone())
    })
}

/// Exact L² Gram of the natural cubic regression basis indexed by `knots`.
pub(crate) fn cubic_regression_function_gram(
    knots: &Array1<f64>,
) -> Result<Array2<f64>, BasisError> {
    let cr = CubicRegressionBasis::new(knots.clone())?;
    // A cubic-by-cubic product has degree six on each span, exactly integrated
    // by four Gauss–Legendre points.
    piecewise_polynomial_function_gram(&knots.to_vec(), 4, &mut |pts| Ok(cr.design(pts)))
}

/// Exact slope energy `D₁ = ∫ b'(x) b'(x)ᵀ dx` of the natural cubic regression
/// basis over its knot range, the same range [`cubic_regression_function_gram`]
/// integrates over.
pub(crate) fn cubic_regression_slope_energy(
    knots: &Array1<f64>,
) -> Result<Array2<f64>, BasisError> {
    let cr = CubicRegressionBasis::new(knots.clone())?;
    // The derivative of a cubic is quadratic, so the integrand has degree four on
    // each span, exactly integrated by three Gauss–Legendre points.
    piecewise_polynomial_function_gram(&knots.to_vec(), 3, &mut |pts| {
        cr.interior_derivative_design(pts)
    })
}

/// Exact L² Gram of a periodic cardinal B-spline basis over one full period.
pub(crate) fn periodic_bspline_function_gram(
    start: f64,
    end: f64,
    degree: usize,
    num_basis: usize,
) -> Result<Array2<f64>, BasisError> {
    if !(start.is_finite() && end.is_finite() && end > start) {
        return Err(BasisError::InvalidRange(start, end));
    }
    if num_basis <= degree {
        crate::bail_invalid_basis!(
            "periodic function Gram requires more basis functions ({num_basis}) than degree ({degree})"
        );
    }
    let breaks = Array1::linspace(start, end, num_basis + 1).to_vec();
    piecewise_polynomial_function_gram(&breaks, degree + 1, &mut |pts| {
        create_cyclic_bspline_basis_dense(pts, start, end, degree, num_basis)
            .map(|(basis, _)| basis)
    })
}

/// Generalized-null frame for `S v = μ H v`, with `H` strictly positive
/// definite. The returned columns are H-orthonormal and correspond to the zero
/// generalized eigenvalues. Whitening before classifying the spectrum is
/// essential: ordinary eigenvalue cutoffs change under a harmless rescaling of
/// the coefficient basis, while generalized eigenvalues do not.
fn generalized_nullspace_basis(
    penalty: &Array2<f64>,
    metric: &Array2<f64>,
    context: &str,
) -> Result<Option<Array2<f64>>, BasisError> {
    if penalty.dim() != metric.dim() || penalty.nrows() != penalty.ncols() {
        crate::bail_dim_basis!(
            "{context}: penalty is {}x{} but metric is {}x{}",
            penalty.nrows(),
            penalty.ncols(),
            metric.nrows(),
            metric.ncols()
        );
    }
    let p = penalty.nrows();
    if p == 0 {
        return Ok(None);
    }

    let metric_sym = symmetrize_penalty(metric);
    let factor = gam_linalg::faer_ndarray::FaerCholesky::cholesky(&metric_sym, Side::Lower)
        .map_err(|error| {
            BasisError::InvalidInput(format!(
                "{context}: function metric is not strictly positive definite: {error}"
            ))
        })?;
    let lower = factor.lower_triangular();
    let penalty_sym = symmetrize_penalty(penalty);
    let left =
        gam_linalg::triangular::forward_substitution_lower_matrix(lower.view(), penalty_sym.view());
    let whitened =
        gam_linalg::triangular::forward_substitution_lower_matrix(lower.view(), left.t());
    let whitened = symmetrize_penalty(&whitened);
    let (evals, evecs) = FaerEigh::eigh(&whitened, Side::Lower).map_err(BasisError::LinalgError)?;
    let tol = generalized_spectral_tolerance(&evals, &whitened);
    let mut zero_idx = Vec::new();
    for (index, &value) in evals.iter().enumerate() {
        if value.abs() <= tol {
            zero_idx.push(index);
            continue;
        }
        // Whitening by L^{-1} can amplify roundoff when the function metric is
        // ill-conditioned. Adjudicate every questionable eigenpair in the
        // original PSD quadratic: v=L^{-T}u and μ=vᵀSv because vᵀHv=1. The
        // `null_quadratic_band` envelope is a backward-error test on the source
        // penalty, so it accepts only curvature numerically indistinguishable
        // from zero rather than widening a global generalized-eigenvalue floor.
        let generalized = gam_linalg::triangular::back_substitution_lower_transpose(
            lower.view(),
            evecs.column(index),
        );
        let source_quadratic = generalized.dot(&penalty_sym.dot(&generalized));
        let source_tol =
            gam_linalg::roundoff::null_quadratic_band(penalty_sym.view(), generalized.view());
        if source_quadratic.abs() <= source_tol {
            zero_idx.push(index);
        } else if source_quadratic < -source_tol {
            crate::bail_invalid_basis!(
                "{context}: generalized penalty is not positive semidefinite; eigenvalue {value:.6e} has source quadratic {source_quadratic:.6e} outside its backward-error envelope {source_tol:.6e}"
            );
        }
    }
    if zero_idx.is_empty() {
        return Ok(None);
    }

    let whitened_null = evecs.select(Axis(1), &zero_idx);
    let mut null_basis = Array2::<f64>::zeros((p, zero_idx.len()));
    for column in 0..zero_idx.len() {
        let generalized = gam_linalg::triangular::back_substitution_lower_transpose(
            lower.view(),
            whitened_null.column(column),
        );
        null_basis.column_mut(column).assign(&generalized);
    }
    Ok(Some(null_basis))
}

/// Scale-relative working-precision cutoff for a generalized symmetric
/// eigensystem. Unlike the broad canonical-penalty reporting tolerance, this
/// decides a structural null space and must not erase genuine low-frequency
/// modes merely because the largest generalized frequency grows with basis
/// resolution.
pub(crate) fn generalized_spectral_tolerance(evals: &Array1<f64>, operator: &Array2<f64>) -> f64 {
    let spectral_scale = evals
        .iter()
        .copied()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    // Symmetric eigensolvers are backward stable in an operator norm, while the
    // computed eigenvalues alone can slightly underestimate that norm after the
    // two triangular whitening solves above. The maximum absolute row sum is a
    // deterministic upper bound on ||A||₂, so this is the standard O(n·eps·||A||)
    // roundoff envelope rather than a fitted absolute floor.
    let operator_scale = max_abs_row_sum(operator);
    let scale = spectral_scale.max(operator_scale);
    operator.nrows() as f64 * f64::EPSILON * scale
}

/// Function-mass components of a penalty's null space, one energy factor per
/// component, for giving each null component its own smoothing parameter.
///
/// The null space `N` of `penalty` is a space of functions, so splitting it into
/// separately penalized components has to use the function metrics, never the
/// coefficient axes. With `G = ∫ b bᵀ` the function Gram and `D₁ = ∫ b' b'ᵀ` the
/// slope energy of the same basis, take a `G`-orthonormal frame `Q` of `N` and
/// the eigenvectors `U` of `QᵀD₁Q`: the columns of `Φ = QU` are `L²`-orthonormal
/// null functions ordered by `∫φ'²`. For a polynomial null space on `[a, b]` the
/// first is the constant (`∫φ'² = 0`) and, for `m = 2`, the second is the linear
/// function centred at the interval's midpoint. Eigenvectors sharing an
/// eigenvalue are one component (their split is an eigensolver gauge, not a
/// property of the functions), so each component `g` is the span `Φ_g` of one
/// eigenspace.
///
/// Component `g` charges `Σ_{φ∈Φ_g} ⟨f, φ⟩²`, the `L²` mass of `f` along it: its
/// energy factor is `(GΦ_g)ᵀ` and its penalty `GΦ_gΦ_gᵀG`. On the null space the
/// components are mutually orthogonal and sum to the `L²` norm, so equal
/// smoothing parameters reproduce the single null-function ridge. Under a
/// change of coefficient chart `β = Tβ'` every input transforms by congruence
/// with `T`, and so does every returned penalty (`R' = TᵀRT`): the penalized fit
/// is the same function in every chart.
///
/// `slope_energy` is evaluated only when the null space has more than one
/// dimension. The penalties are not spectrally complementary to `penalty` (a
/// curved function with non-zero mass along a null component is charged), but
/// each has rank `|g|` on the `N` directions, so
/// `log|λ_S S + Σ λ_g R_g| = (p − dim N)ρ_S + Σ |g|ρ_g + const` still separates.
pub(crate) fn null_function_mass_components(
    penalty: &Array2<f64>,
    gram: &Array2<f64>,
    slope_energy: impl FnOnce() -> Result<Array2<f64>, BasisError>,
    context: &str,
) -> Result<Vec<Array2<f64>>, BasisError> {
    let Some(frame) = generalized_nullspace_basis(penalty, gram, context)? else {
        return Ok(Vec::new());
    };
    let gram_sym = symmetrize_penalty(gram);
    if frame.ncols() == 1 {
        return Ok(vec![gram_sym.dot(&frame).reversed_axes()]);
    }
    let slope = slope_energy()?;
    if slope.dim() != gram.dim() {
        crate::bail_dim_basis!(
            "{context}: slope energy is {}x{} but the function Gram is {}x{}",
            slope.nrows(),
            slope.ncols(),
            gram.nrows(),
            gram.ncols()
        );
    }
    let restricted = symmetrize_penalty(&frame.t().dot(&symmetrize_penalty(&slope).dot(&frame)));
    let (evals, evecs) =
        FaerEigh::eigh(&restricted, Side::Lower).map_err(BasisError::LinalgError)?;
    let tol = generalized_spectral_tolerance(&evals, &restricted);
    let mut order: Vec<usize> = (0..evals.len()).collect();
    order.sort_by(|&left, &right| evals[left].total_cmp(&evals[right]));
    let mut components = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && evals[order[end]] - evals[order[start]] <= tol {
            end += 1;
        }
        let functions = frame.dot(&evecs.select(Axis(1), &order[start..end]));
        components.push(gram_sym.dot(&functions).reversed_axes());
        start = end;
    }
    Ok(components)
}

fn max_abs_row_sum(matrix: &Array2<f64>) -> f64 {
    matrix
        .rows()
        .into_iter()
        .map(|row| row.iter().map(|value| value.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max)
}

/// `R = W (NᵀW)⁻¹ Wᵀ` for any full-column-rank null frame `N` and
/// metric action `W=G N`. A singular restriction means the supplied matrix is
/// not a valid function metric on the claimed null space and is an error, never
/// an invitation to substitute a coefficient-space projector.
fn ridge_from_null_metric_action(
    n: &Array2<f64>,
    w: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    let c_raw = n.t().dot(w);
    let (c_sym, evals, evecs) = spectral_summary(&c_raw)?;
    let tol = generalized_spectral_tolerance(&evals, &c_sym);
    if let Some(&invalid) = evals.iter().find(|&&value| value <= tol) {
        crate::bail_invalid_basis!(
            "function-space null metric is not strictly positive definite; eigenvalue {invalid:.6e} is at or below tolerance {tol:.6e}"
        );
    }
    let mut gz = w.dot(&evecs);
    for (mut col, &d) in gz.axis_iter_mut(Axis(1)).zip(evals.iter()) {
        col /= d.sqrt();
    }
    Ok(fast_abt(&gz, &gz))
}

/// Construct the same metric ridge from the metric's own energy FACTOR, so the
/// restricted metric is a Gram by construction and cannot come out indefinite.
///
/// `M = Nᵀ G_c N` with `G_c = A_Gᵀ A_G` is identically `(A_G N)ᵀ (A_G N)`. The
/// two expressions agree in exact arithmetic and differ sharply in floating
/// point: materializing `G_c` first squares `A_G`'s condition number and leaves
/// an absolute error `O(ε·‖G_c‖)` on entries of `M`, which is unbounded
/// *relative to `M`* whenever `N` sits where `G_c` is small. That error is
/// signed, so a Gram that cannot be indefinite comes out indefinite, and the
/// caller — having correctly observed that its input must be PSD — refuses.
///
/// Measured on the #2761 measure-jet sweep the moment the representer chart
/// stopped being truncated (`346c1b992`): four of four cases died at
/// `null-function metric is indefinite; eigenvalue -3.31e-5 below tolerance
/// -1.30e-11`. The negative eigenvalues are entirely an artifact of the dense
/// route — the same fixtures produce a strictly non-negative spectrum through
/// the factor.
///
/// So the eigenpairs are taken from an SVD of `B = A_G N` (`M = V Σ² Vᵀ`) and
/// `M` is never formed at all. This is the #2318 rule — *rank revelation acts
/// on `A`, not on `AᵀA`* — applied to the metric restriction, which is where
/// the sibling `null(S_c)` computation twenty lines up already applies it.
pub(crate) fn constructive_ridge_from_null_metric_factor(
    n: &Array2<f64>,
    metric_factor: &Array2<f64>,
    context: &str,
) -> Result<ConstructiveQuadratic, BasisError> {
    let restricted = fast_ab(metric_factor, n);
    let (_, singular, right) = restricted.svd(false, true).map_err(BasisError::LinalgError)?;
    let right = right.ok_or_else(|| {
        BasisError::LinalgError(gam_linalg::faer_ndarray::FaerLinalgError::SvdNoConvergence {
            context: "null-metric restriction: right singular vectors were not returned",
        })
    })?;
    // The rank is read on `B` itself (#2318), in singular-value units. Two
    // errors separate a computed `σᵢ` from `B`'s exact one: the SVD's backward
    // error, `factor_singular_band(rows, cols, σ_max)`, and the formation of
    // `B = A_G N`, entrywise at most `γ_k·(|A_G||N|)` with `k` the inner
    // dimension (Higham, *ASNA* 2nd ed., §3.5). By Weyl the latter moves each
    // `σᵢ` by at most its Frobenius norm. A mode at or below the sum is not
    // resolved from zero (#4045).
    let sigma_max = singular.iter().copied().fold(0.0_f64, f64::max);
    let formation_band = gam_linalg::roundoff::accumulation_growth(n.nrows())
        * fast_ab(&metric_factor.mapv(f64::abs), &n.mapv(f64::abs))
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
    let tol = gam_linalg::roundoff::factor_singular_band(
        restricted.nrows(),
        restricted.ncols(),
        sigma_max,
    ) + formation_band;
    // A SINGULAR metric is admissible. The double penalty is not obliged to
    // cover every unpenalized direction: Duchon deliberately leaves the model
    // intercept free while shrinking only the affine trend, so a null space
    // that is larger than the ridge's own subspace is the designed state, not a
    // defect. `N M Nᵀ` with PSD `M` is identically `Ñ M̃ Ñᵀ` on `M`'s positive
    // part, so dropping the null part is an identity rather than an
    // approximation, and an all-zero `M` correctly yields a zero block that the
    // candidate filter then drops. Rejecting this instead made the shipped
    // topology depend on whether the primary's numerical null space happened to
    // coincide with the ridge's support (gam#2433).
    let kept: Vec<usize> = (0..singular.len())
        .filter(|&index| singular[index] > tol)
        .collect();
    if kept.is_empty() {
        return ConstructiveQuadratic::from_energy_factor(Array2::zeros((0, n.nrows())), context);
    }
    let mut evecs = Array2::<f64>::zeros((n.ncols(), kept.len()));
    for (column, &index) in kept.iter().enumerate() {
        for row in 0..n.ncols() {
            evecs[(row, column)] = right[(index, row)];
        }
    }
    let evals = Array1::from_iter(kept.iter().map(|&index| singular[index] * singular[index]));
    // The double-penalty ridge is `R = N M Nᵀ`, NOT the metric projector
    // `W M⁻¹ Wᵀ = G_c N (Nᵀ G_c N)⁻¹ Nᵀ G_c`. Both weight the null directions by the
    // function metric `M`, but `R`'s range is `span(N) = null(S_c)` (so `S_c·R = 0`
    // exactly — spectral complementarity: the ridge shrinks ONLY the primary's null
    // space and never re-penalizes curvature), whereas the projector's range is
    // `span(G_c N) ⊄ null(S_c)`, which leaks into `range(S_c)` and couples the two
    // REML coordinates (#2372: the projector gave `‖S_c·R‖_F ≈ 0.05–0.15`). With
    // `M = V Λ Vᵀ`, `R = (N V Λ^{1/2})(N V Λ^{1/2})ᵀ`, so the energy factor columns
    // are `N V Λ^{1/2}`.
    let mut metric_columns = n.dot(&evecs);
    for (mut column, &eigenvalue) in metric_columns.axis_iter_mut(Axis(1)).zip(evals.iter()) {
        column *= eigenvalue.sqrt();
    }
    ConstructiveQuadratic::from_energy_factor(metric_columns.t().to_owned(), context)
}

/// Structural null space of a constructive quadratic.
///
/// Rank revelation acts on `A`, not on `AᵀA`: this avoids squaring the
/// condition number and, critically, there is no negative-eigenvalue class to
/// adjudicate because PSD is encoded by the type.
///
/// The null/range CUTOFF, however, is the canonical penalty-spectrum
/// convention — [`spectral_tolerance`] — not machine epsilon. This is the
/// #1425 single-classifier rule applied to the constructive representation: a
/// direction is unpenalized exactly when its penalty eigenvalue is at or below
/// `p · 1e-10 · λ_max`, which is what [`analyze_penalty_block_with_op`] reports
/// as `nullity` for the very same block. The energy factor's singular values
/// are `√λ`, so the cutoff transfers as `√tol`.
///
/// Using RRQR's machine-precision rank band here instead made this the one
/// penalty-spectrum consumer with its own convention, five decades tighter than
/// every other. The observable consequence (gam#2433) is that whether a block
/// has a null space depended on whether a `try_from_dense_psd` — which applies
/// the loose canonical tolerance and DROPS sub-tolerance modes from the factor
/// — happened to be interposed before a gauge restriction. The term collection
/// restricts an already-factored raw penalty (`try_from_dense_psd` in the RAW
/// chart, then `.restricted(Z)`), so a mode that collapses to `6.9e-13·λ_max`
/// under `Z` stayed in the factor and read as full rank; the frozen single-term
/// replay factors the dense constrained penalty (`try_from_dense_psd` in the
/// CONSTRAINED chart), so the same mode was dropped and read as nullity 1. Both
/// blocks then reported `nullity = 1` from `analyze_penalty_block`, while this
/// function told the double-penalty rebuild there was nothing to shrink in one
/// of them — a self-contradiction inside a single built term, and the origin of
/// the realized 5-vs-4 Duchon penalty-topology split.
pub(crate) fn constructive_nullspace_basis(
    quadratic: &ConstructiveQuadratic,
) -> Result<Option<Array2<f64>>, BasisError> {
    let coefficient_dim = quadratic.factor().ncols();
    if coefficient_dim == 0 {
        return Ok(None);
    }
    if quadratic.factor().nrows() == 0 {
        return Ok(Some(Array2::eye(coefficient_dim)));
    }
    // Canonical eigenvalue-unit cutoff, read off the same dense Gram and with
    // the same helper `analyze_penalty_block_with_op` uses, so the two can
    // never disagree about this block's nullity.
    let sym = symmetrize_penalty(quadratic.dense());
    let (evals, _) = FaerEigh::eigh(&sym, Side::Lower).map_err(BasisError::LinalgError)?;
    let singular_cutoff = spectral_tolerance(&evals).sqrt();
    let factor_transpose = quadratic.factor().t().to_owned();
    let (null, rank) = rrqr_nullspace_basis_with_cutoff(&factor_transpose, singular_cutoff)
        .map_err(BasisError::LinalgError)?;
    if rank >= coefficient_dim || null.ncols() == 0 {
        Ok(None)
    } else {
        Ok(Some(null))
    }
}

/// Function-space ridge for an explicitly identified coefficient subspace.
///
/// `frame` may be any full-column-rank frame for the target function subspace;
/// it need not be Euclidean-orthonormal.  With `G` the Gram matrix of the
/// represented basis under its domain measure, this returns
///
/// `R = G N (Nᵀ G N)⁻¹ Nᵀ G`.
///
/// This is the same metric projector used by
/// [`function_space_nullspace_shrinkage`], but accepting a structural frame is
/// important for penalties such as Duchon's selectable trend block: that block
/// is a known function subspace even when a separate machine-scale conditioning
/// term means it is not the numerical null space of another matrix.
pub(crate) fn function_space_subspace_shrinkage(
    frame: &Array2<f64>,
    gram: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    if gram.nrows() != gram.ncols() || frame.nrows() != gram.nrows() {
        crate::bail_dim_basis!(
            "function-space subspace shrinkage: frame is {}x{} but Gram is {}x{}",
            frame.nrows(),
            frame.ncols(),
            gram.nrows(),
            gram.ncols()
        );
    }
    if frame.ncols() == 0 {
        return Ok(Array2::<f64>::zeros(gram.raw_dim()));
    }
    let metric_action = gram.dot(frame);
    ridge_from_null_metric_action(frame, &metric_action)
}

/// Complementary function-space trend ridge for an explicitly identified
/// coefficient subspace.
///
/// `frame` `N` spans the target trend subspace (e.g. Duchon's NON-constant
/// polynomial null-space directions). With `G` the basis Gram under the domain
/// measure, this returns
///
/// `R = N (Nᵀ G N) Nᵀ`.
///
/// Unlike the metric PROJECTOR `G N (Nᵀ G N)⁻¹ Nᵀ G` (see
/// [`function_space_subspace_shrinkage`]), whose range is `span(GN)` and
/// therefore LEAKS onto every direction the metric couples to the trend — in
/// particular the constant, which then gets spuriously penalized — this ridge
/// has range exactly `span(N)`. It annihilates every coefficient orthogonal to
/// the frame (the constant and the kernel block), so the constant function
/// stays in the joint null space, while still charging each trend direction its
/// function L² energy through `NᵀGN`. This is the same complementary-ridge form
/// the constrained-chart double-penalty rebuild uses (#2372); the Duchon
/// Hilbert-scale trend block must use it on BOTH the scale-free and hybrid
/// paths so `null(Σ λ_k S_k) = span{1}` holds (gam#2372).
pub(crate) fn function_space_subspace_trend_ridge(
    frame: &Array2<f64>,
    gram: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    if gram.nrows() != gram.ncols() || frame.nrows() != gram.nrows() {
        crate::bail_dim_basis!(
            "function-space trend ridge: frame is {}x{} but Gram is {}x{}",
            frame.nrows(),
            frame.ncols(),
            gram.nrows(),
            gram.ncols()
        );
    }
    if frame.ncols() == 0 {
        return Ok(Array2::<f64>::zeros(gram.raw_dim()));
    }
    let c = frame.t().dot(gram).dot(frame);
    Ok(symmetrize_penalty(&fast_abt(&fast_ab(frame, &c), frame)))
}

/// Value + first/second `ψ`-derivatives of the complementary trend ridge
/// `R(ψ) = N (Nᵀ G(ψ) N) Nᵀ` for a FIXED structural frame `N`. Because `N` is
/// ψ-independent and `R` is linear in `G`, the jets are the same sandwich with
/// `G` replaced by its ψ-derivatives — no inverse-of-a-moving-metric terms.
/// Mirrors the shape contract of [`function_space_subspace_shrinkage_derivatives`].
pub(crate) fn function_space_subspace_trend_ridge_derivatives(
    frame: &Array2<f64>,
    gram: &Array2<f64>,
    gram_a: &Array2<f64>,
    gram_b: &Array2<f64>,
    gram_ab: &Array2<f64>,
) -> Result<FunctionSpaceSubspaceShrinkageDerivatives, BasisError> {
    let p = gram.nrows();
    if gram.ncols() != p
        || frame.nrows() != p
        || gram_a.dim() != gram.dim()
        || gram_b.dim() != gram.dim()
        || gram_ab.dim() != gram.dim()
    {
        crate::bail_dim_basis!(
            "function-space trend ridge derivative shape mismatch: frame={:?}, G={:?}",
            frame.dim(),
            gram.dim()
        );
    }
    let ridge = |g: &Array2<f64>| -> Array2<f64> {
        if frame.ncols() == 0 {
            return Array2::<f64>::zeros((p, p));
        }
        let c = frame.t().dot(g).dot(frame);
        symmetrize_penalty(&fast_abt(&fast_ab(frame, &c), frame))
    };
    Ok(FunctionSpaceSubspaceShrinkageDerivatives {
        value: ridge(gram),
        first_a: ridge(gram_a),
        first_b: ridge(gram_b),
        mixed: ridge(gram_ab),
    })
}

fn strict_metric_inverse(matrix: &Array2<f64>) -> Result<Array2<f64>, BasisError> {
    let (sym, evals, evecs) = spectral_summary(matrix)?;
    let tol = generalized_spectral_tolerance(&evals, &sym);
    if let Some(&invalid) = evals.iter().find(|&&value| value <= tol) {
        crate::bail_invalid_basis!(
            "function-space subspace metric is not strictly positive definite; eigenvalue {invalid:.6e} is at or below tolerance {tol:.6e}"
        );
    }
    let mut scaled = evecs.clone();
    for (mut col, &value) in scaled.axis_iter_mut(Axis(1)).zip(evals.iter()) {
        col /= value;
    }
    Ok(fast_abt(&scaled, &evecs))
}

/// Value, two first derivatives, and their mixed derivative for a fixed
/// structural subspace under a moving function metric.
///
/// For hyper-coordinates `a` and `b`, callers supply `(G, G_a, G_b, G_ab)`.
/// The subspace frame itself is structural and therefore fixed; only the basis
/// Gram moves.  All derivatives are closed-form product/inverse rules, so κ and
/// anisotropy optimizers remain analytic (SPEC: no production finite
/// differences or autodiff).
pub(crate) struct FunctionSpaceSubspaceShrinkageDerivatives {
    pub(crate) value: Array2<f64>,
    pub(crate) first_a: Array2<f64>,
    pub(crate) first_b: Array2<f64>,
    pub(crate) mixed: Array2<f64>,
}

pub(crate) fn function_space_subspace_shrinkage_derivatives(
    frame: &Array2<f64>,
    gram: &Array2<f64>,
    gram_a: &Array2<f64>,
    gram_b: &Array2<f64>,
    gram_ab: &Array2<f64>,
) -> Result<FunctionSpaceSubspaceShrinkageDerivatives, BasisError> {
    let p = gram.nrows();
    if gram.ncols() != p
        || frame.nrows() != p
        || gram_a.dim() != gram.dim()
        || gram_b.dim() != gram.dim()
        || gram_ab.dim() != gram.dim()
    {
        crate::bail_dim_basis!(
            "function-space subspace derivative shape mismatch: frame={:?}, G={:?}, G_a={:?}, G_b={:?}, G_ab={:?}",
            frame.dim(),
            gram.dim(),
            gram_a.dim(),
            gram_b.dim(),
            gram_ab.dim()
        );
    }
    if frame.ncols() == 0 {
        let zero = || Array2::<f64>::zeros((p, p));
        return Ok(FunctionSpaceSubspaceShrinkageDerivatives {
            value: zero(),
            first_a: zero(),
            first_b: zero(),
            mixed: zero(),
        });
    }

    let w = gram.dot(frame);
    let w_a = gram_a.dot(frame);
    let w_b = gram_b.dot(frame);
    let w_ab = gram_ab.dot(frame);
    let c = frame.t().dot(&w);
    let c_a = frame.t().dot(&w_a);
    let c_b = frame.t().dot(&w_b);
    let c_ab = frame.t().dot(&w_ab);
    let inverse = strict_metric_inverse(&c)?;
    let inverse_a = -fast_ab(&fast_ab(&inverse, &c_a), &inverse);
    let inverse_b = -fast_ab(&fast_ab(&inverse, &c_b), &inverse);
    let inverse_ab = fast_ab(
        &fast_ab(&fast_ab(&fast_ab(&inverse, &c_b), &inverse), &c_a),
        &inverse,
    ) + fast_ab(
        &fast_ab(&fast_ab(&fast_ab(&inverse, &c_a), &inverse), &c_b),
        &inverse,
    ) - fast_ab(&fast_ab(&inverse, &c_ab), &inverse);

    let sandwich = |left: &Array2<f64>, middle: &Array2<f64>, right: &Array2<f64>| {
        fast_abt(&fast_ab(left, middle), right)
    };
    let value = sandwich(&w, &inverse, &w);
    let first_a =
        sandwich(&w_a, &inverse, &w) + sandwich(&w, &inverse_a, &w) + sandwich(&w, &inverse, &w_a);
    let first_b =
        sandwich(&w_b, &inverse, &w) + sandwich(&w, &inverse_b, &w) + sandwich(&w, &inverse, &w_b);
    let mixed = sandwich(&w_ab, &inverse, &w)
        + sandwich(&w_a, &inverse_b, &w)
        + sandwich(&w_a, &inverse, &w_b)
        + sandwich(&w_b, &inverse_a, &w)
        + sandwich(&w, &inverse_ab, &w)
        + sandwich(&w, &inverse_a, &w_b)
        + sandwich(&w_b, &inverse, &w_a)
        + sandwich(&w, &inverse_b, &w_a)
        + sandwich(&w, &inverse, &w_ab);

    Ok(FunctionSpaceSubspaceShrinkageDerivatives {
        value: symmetrize_penalty(&value),
        first_a: symmetrize_penalty(&first_a),
        first_b: symmetrize_penalty(&first_b),
        mixed: symmetrize_penalty(&mixed),
    })
}

/// Function-space double-penalty ridge: shrink the *function* component that
/// the primary penalty cannot see, not the raw coefficients (SPEC rule 5).
///
/// The Euclidean Marra & Wood projector `ZZᵀ` penalizes `‖null coefficients‖²`,
/// which changes under a harmless basis rescaling/reparameterization even when
/// the represented function is identical. With the basis Gram `G = ∫ b bᵀ`, the
/// ridge `G Z (ZᵀGZ)⁻¹ ZᵀG` penalizes `∫ (null component of f)²` instead — a
/// property of the function alone, covariant under any basis change
/// (`S → MᵀSM`, `G → MᵀGM` maps the ridge to exactly `MᵀRM`).
pub fn function_space_nullspace_shrinkage(
    penalty: &Array2<f64>,
    gram: &Array2<f64>,
) -> Result<Option<Array2<f64>>, BasisError> {
    if penalty.dim() != gram.dim() || penalty.nrows() != penalty.ncols() {
        crate::bail_dim_basis!(
            "function-space shrinkage: penalty is {}x{} but Gram is {}x{}",
            penalty.nrows(),
            penalty.ncols(),
            gram.nrows(),
            gram.ncols()
        );
    }
    if penalty.nrows() == 0 {
        return Ok(None);
    }
    let Some(z) = generalized_nullspace_basis(
        penalty,
        gram,
        "function-space null-shrinkage generalized eigenproblem",
    )?
    else {
        return Ok(None);
    };
    let gz = gram.dot(&z);
    Ok(Some(fast_abt(&gz, &gz)))
}

/// Rebuild a double-penalty ridge after a coefficient reparameterization while
/// PRESERVING the function-space metric the original ridge encoded.
///
/// For any ridge of the form `R = G Z (ZᵀGZ)⁻¹ ZᵀG` (`G` SPD, `Z` spanning
/// `null(S)`) and any injective transform `M` applied as the congruences
/// `S_c = MᵀSM`, `R_c = MᵀRM`, the identity `R_c v = (MᵀGM) v` holds for every
/// `v ∈ null(S_c)`: `Mv ∈ null(S)` (PSD `S`), and the G-orthogonal projector
/// underlying `R` fixes null vectors. So the constrained-chart null-function
/// metric `M = Nᵀ G_c N` is computable from `(S_c, R_c)` alone — no Gram needs to
/// travel with the candidate:
///
///   `N = null(S_c)`,  `W = R_c N (= G_c N)`,  `ridge = N (NᵀW) Nᵀ`.
///
/// The ridge is `N M Nᵀ` (`M = Nᵀ G_c N`), NOT the metric projector
/// `W (NᵀW)⁻¹ Wᵀ = G_c N (Nᵀ G_c N)⁻¹ Nᵀ G_c`: both weight the null directions by
/// `M`, but only `N M Nᵀ` keeps `range(ridge) = null(S_c)`, so `S_c·ridge = 0`
/// exactly (spectral complementarity — the ridge is a second REML coordinate that
/// shrinks ONLY the primary's null space, never re-penalizing curvature). The
/// projector's range `span(G_c N)` leaks into `range(S_c)` (#2372).
///
/// The structural null space is revealed from the authoritative energy factor
/// `A_c` (`S_c=A_cᵀA_c`) with rank-revealing QR, rather than recovered from
/// signed eigenvalues of the rounded dense Gram.  This avoids squaring the
/// factor's condition number and makes negative-curvature classification
/// impossible by construction (#2318). Returns `Ok(None)` when the constrained
/// primary has no null space.
pub(crate) fn rebuild_metric_consistent_ridge(
    primary_constrained: &ConstructiveQuadratic,
    ridge_constrained: &ConstructiveQuadratic,
) -> Result<Option<ConstructiveQuadratic>, BasisError> {
    if primary_constrained.dim() != ridge_constrained.dim()
        || primary_constrained.nrows() != primary_constrained.ncols()
    {
        crate::bail_dim_basis!(
            "metric-consistent ridge rebuild: primary is {}x{} but ridge is {}x{}",
            primary_constrained.nrows(),
            primary_constrained.ncols(),
            ridge_constrained.nrows(),
            ridge_constrained.ncols()
        );
    }
    if primary_constrained.nrows() == 0 {
        return Ok(None);
    }
    // A DECLARED structural null frame overrides the rank test (#2445): the
    // null space of a curvature seminorm is a theorem (Duchon's polynomial
    // block), and the shipped primary deliberately contains a `√ε`-relative
    // conditioning ridge on exactly those directions (gam#880/#1816), so a
    // rank test on the shipped matrix decides the double-penalty TOPOLOGY by
    // the Gram's conditioning — and its frame rotates with ψ, which is the
    // whole of the #2444 FD residue. The declaration is transported through
    // every chart by `ConstructiveQuadratic::restricted`, so consuming it
    // here keeps `P` ψ-invariant and the emitted topology structural.
    let n = match primary_constrained.structural_null_frame() {
        Some(frame) => {
            if frame.ncols() == 0 {
                return Ok(None);
            }
            frame.to_owned()
        }
        None => {
            let Some(n) = constructive_nullspace_basis(primary_constrained)? else {
                return Ok(None);
            };
            n
        }
    };
    // The metric enters through its AUTHORITATIVE energy factor, not through
    // its dense materialization: `Nᵀ R_c N = (A_R N)ᵀ (A_R N)` is the same
    // object, PSD by construction, and does not square `A_R`'s conditioning on
    // the way (see `constructive_ridge_from_null_metric_factor`).
    Ok(Some(constructive_ridge_from_null_metric_factor(
        &n,
        ridge_constrained.factor(),
        "metric-consistent ridge rebuild",
    )?))
}

/// Auto-shrink a requested B-spline configuration to the largest feasible
/// `(num_internal_knots, degree)` that the available data can support.
///
/// Issue #340: when `n` is small (e.g. `n = 3` with a default cubic + 4
/// interior knots), the upstream auto-knot placement otherwise errors out and
/// forces the user to manually downgrade their model. This helper folds the
/// downgrade decision into the engine so cubic-by-default gracefully degrades
/// to quadratic / linear, and the interior-knot count shrinks toward zero,
/// matching what the data can express.
///
/// Constraints we must satisfy for the generated clamped knot vector to be
/// non-degenerate:
///   * `n >= num_internal_knots + 2`  (one min, one max, one strict interior
///     value per interior knot in the best case)
///   * `n >= degree + 1`              (clamped vector covers `degree + 1`
///     boundary repeats on each side; we need at least that many distinct
///     evaluation points for the basis to span)
///
/// The shrink rule (deterministic, magic-by-default):
///   1. Cap `num_internal_knots` at `n.saturating_sub(2)`.
///   2. While `degree + 1 > n` and `degree > 1`, drop the degree by one
///      (cubic → quadratic → linear).
///   3. If even linear (`degree = 1`, requiring `n >= 2`) is impossible,
///      return `None` and let the caller raise a clear "not enough points"
///      diagnostic.
///
/// Returns `(effective_num_internal_knots, effective_degree)` along with a
/// boolean flagging whether either parameter was actually reduced.
pub(crate) fn auto_shrink_bspline_config(
    n: usize,
    requested_num_internal_knots: usize,
    requested_degree: usize,
) -> Option<(usize, usize, bool)> {
    if n < 2 {
        return None;
    }
    let mut degree = requested_degree.max(1);
    while degree + 1 > n && degree > 1 {
        degree -= 1;
    }
    if degree + 1 > n {
        return None;
    }
    let max_interior = n.saturating_sub(2);
    let num_internal_knots = requested_num_internal_knots.min(max_interior);
    let shrunk =
        num_internal_knots != requested_num_internal_knots || degree != requested_degree.max(1);
    Some((num_internal_knots, degree, shrunk))
}

/// Apply [`auto_shrink_bspline_config`] to a [`BSplineBasisSpec`] when the
/// caller's `knotspec` is data-driven, returning the (possibly mutated) spec.
///
/// Touches only auto / generate-from-range knot specs; `Provided` and
/// `PeriodicUniform` are pass-through because the caller has already
/// hard-committed to a specific basis geometry.
///
/// When a shrink actually happens, an info-level log message is emitted so
/// the decision is visible in fit logs and downstream model summaries.
pub(crate) fn maybe_auto_shrink_bspline_spec(
    spec: &BSplineBasisSpec,
    n: usize,
) -> (BSplineBasisSpec, Option<String>) {
    match &spec.knotspec {
        BSplineKnotSpec::Generate {
            data_range,
            num_internal_knots,
        } => {
            let Some((eff_interior, eff_degree, shrunk)) =
                auto_shrink_bspline_config(n, *num_internal_knots, spec.degree)
            else {
                return (spec.clone(), None);
            };
            if !shrunk {
                return (spec.clone(), None);
            }
            let note = format!(
                "auto-shrink (#340): n={n} too small for requested degree={req_deg}, \
                 interior_knots={req_ki}; using degree={eff_deg}, interior_knots={eff_ki}",
                n = n,
                req_deg = spec.degree,
                req_ki = num_internal_knots,
                eff_deg = eff_degree,
                eff_ki = eff_interior,
            );
            log::debug!("B-spline {note} on Generate knotspec");
            let mut shrunk_spec = spec.clone();
            shrunk_spec.degree = eff_degree;
            shrunk_spec.knotspec = BSplineKnotSpec::Generate {
                data_range: *data_range,
                num_internal_knots: eff_interior,
            };
            (shrunk_spec, Some(note))
        }
        BSplineKnotSpec::Automatic {
            num_internal_knots,
            placement,
            adaptive,
        } => {
            let requested_interior = *num_internal_knots;
            let Some((eff_interior, eff_degree, shrunk)) =
                auto_shrink_bspline_config(n, requested_interior, spec.degree)
            else {
                return (spec.clone(), None);
            };
            if !shrunk {
                return (spec.clone(), None);
            }
            let note = format!(
                "auto-shrink (#340): n={n} too small for requested degree={req_deg}, \
                 interior_knots={req_ki}; using degree={eff_deg}, interior_knots={eff_ki}",
                n = n,
                req_deg = spec.degree,
                req_ki = requested_interior,
                eff_deg = eff_degree,
                eff_ki = eff_interior,
            );
            log::debug!("B-spline {note} on Automatic knotspec");
            let mut shrunk_spec = spec.clone();
            shrunk_spec.degree = eff_degree;
            shrunk_spec.knotspec = BSplineKnotSpec::Automatic {
                num_internal_knots: eff_interior,
                placement: *placement,
                adaptive: *adaptive,
            };
            (shrunk_spec, Some(note))
        }
        // cr/cs knots are frozen (value-at-knot), never auto-shrunk; the
        // explicitly-provided and periodic specs are likewise respected verbatim.
        BSplineKnotSpec::Provided(_)
        | BSplineKnotSpec::PeriodicUniform { .. }
        | BSplineKnotSpec::NaturalCubicRegression { .. } => (spec.clone(), None),
    }
}

/// The clamped knot vector a [`BSplineKnotSpec::Automatic`] spec realizes on
/// `data`: the one place each [`BSplineKnotPlacement`] becomes knots.
pub(crate) fn automatic_knot_vector(
    data: ArrayView1<'_, f64>,
    num_internal_knots: usize,
    placement: BSplineKnotPlacement,
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    match placement {
        BSplineKnotPlacement::Uniform => internal::generate_full_knot_vector(
            finite_data_range(data)?,
            num_internal_knots,
            degree,
        ),
        BSplineKnotPlacement::Quantile => {
            internal::generate_full_knot_vector_quantile(data, num_internal_knots, degree)
        }
        BSplineKnotPlacement::UniformRefined { root } => {
            internal::generate_full_knot_vector_refined_uniform(
                data,
                finite_data_range(data)?,
                root,
                num_internal_knots,
                degree,
            )
        }
    }
}

pub(crate) fn finite_data_range(data: ArrayView1<'_, f64>) -> Result<(f64, f64), BasisError> {
    if data.is_empty() {
        crate::bail_invalid_basis!("cannot infer knot range from empty data");
    }
    if data.iter().any(|v| !v.is_finite()) {
        crate::bail_invalid_basis!("automatic knot placement requires finite data values");
    }
    let mut minv = f64::INFINITY;
    let mut maxv = f64::NEG_INFINITY;
    for &x in data {
        if x < minv {
            minv = x;
        }
        if x > maxv {
            maxv = x;
        }
    }
    Ok((minv, maxv))
}

pub fn expand_periodic_centers(
    centers: &Array2<f64>,
    periodic: Option<&[Option<f64>]>,
) -> Result<Array2<f64>, BasisError> {
    let Some(periodic) = periodic else {
        return Ok(centers.clone());
    };
    if periodic.len() != centers.ncols() {
        crate::bail_dim_basis!(
            "period vector length {} does not match smooth dimension {}",
            periodic.len(),
            centers.ncols()
        );
    }
    let active: Vec<(usize, f64)> = periodic
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.map(|v| (i, v)))
        .collect();
    if active.is_empty() {
        return Ok(centers.clone());
    }
    for (axis, period) in &active {
        if !period.is_finite() || *period <= 0.0 {
            crate::bail_invalid_basis!(
                "period for axis {axis} must be finite and positive, got {period}"
            );
        }
    }
    let shifts = 3usize.pow(active.len() as u32);
    let mut out = Array2::<f64>::zeros((centers.nrows() * shifts, centers.ncols()));
    let mut row_out = 0usize;
    for code in 0..shifts {
        let mut tmp = code;
        let mut offsets = vec![0.0; centers.ncols()];
        for &(axis, period) in &active {
            let digit = tmp % 3;
            tmp /= 3;
            offsets[axis] = match digit {
                0 => -period,
                1 => 0.0,
                _ => period,
            };
        }
        for r in 0..centers.nrows() {
            for c in 0..centers.ncols() {
                out[[row_out, c]] = centers[[r, c]] + offsets[c];
            }
            row_out += 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod function_space_null_shrinkage_tests {
    use super::*;
    use ndarray::{Array2, array};

    fn congruence(matrix: &Array2<f64>, transform: &Array2<f64>) -> Array2<f64> {
        fast_atb(transform, &fast_ab(matrix, transform))
    }

    fn max_abs_difference(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
        left.iter()
            .zip(right.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
    }

    fn max_abs(matrix: &Array2<f64>) -> f64 {
        matrix
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max)
    }

    fn assert_matrix_close(
        label: &str,
        analytic: &Array2<f64>,
        finite_difference: &Array2<f64>,
        relative_tolerance: f64,
        absolute_tolerance: f64,
    ) {
        let error = max_abs_difference(analytic, finite_difference);
        let scale = max_abs(analytic).max(max_abs(finite_difference));
        let bound = absolute_tolerance + relative_tolerance * scale;
        assert!(
            error <= bound,
            "{label}: max error {error:.3e} exceeds {bound:.3e} (analytic scale {:.3e}, FD scale {:.3e})",
            max_abs(analytic),
            max_abs(finite_difference),
        );
    }

    fn affine_chart_gram(
        base: &Array2<f64>,
        tangent_a: &Array2<f64>,
        tangent_b: &Array2<f64>,
        coordinate_a: f64,
        coordinate_b: f64,
    ) -> Array2<f64> {
        let chart = base
            + &tangent_a.mapv(|value| coordinate_a * value)
            + &tangent_b.mapv(|value| coordinate_b * value);
        symmetrize_penalty(&fast_ata(&chart))
    }

    #[test]
    fn function_space_subspace_shrinkage_derivatives_match_independent_central_differences() {
        // G(a,b) is induced by an explicitly moving, full-rank function chart
        // B(a,b) = B0 + a Ba + b Bb.  The structural frame is deliberately
        // non-coordinate and non-orthogonal, so every product/inverse-rule term
        // contributes.  Finite differences below rebuild the VALUE projector;
        // they do not reuse the derivative implementation under test.
        let base = array![
            [1.0, 0.2, -0.3],
            [0.1, 1.1, 0.4],
            [-0.5, 0.3, 1.2],
            [0.7, -0.8, 0.2],
            [-0.2, 0.6, -0.9],
        ];
        let tangent_a = array![
            [0.2, -0.4, 0.1],
            [-0.3, 0.2, 0.5],
            [0.4, 0.1, -0.2],
            [0.1, 0.3, 0.4],
            [-0.5, 0.2, 0.3],
        ];
        let tangent_b = array![
            [-0.1, 0.3, 0.2],
            [0.5, -0.2, 0.1],
            [0.2, 0.4, -0.3],
            [-0.4, 0.1, 0.5],
            [0.3, -0.5, 0.2],
        ];
        let frame = array![[1.0, 0.25], [-0.4, 1.1], [0.7, -0.3]];

        let gram = affine_chart_gram(&base, &tangent_a, &tangent_b, 0.0, 0.0);
        let gram_a =
            symmetrize_penalty(&(fast_atb(&tangent_a, &base) + fast_atb(&base, &tangent_a)));
        let gram_b =
            symmetrize_penalty(&(fast_atb(&tangent_b, &base) + fast_atb(&base, &tangent_b)));
        let gram_ab = symmetrize_penalty(
            &(fast_atb(&tangent_a, &tangent_b) + fast_atb(&tangent_b, &tangent_a)),
        );
        let gram_aa = symmetrize_penalty(&fast_atb(&tangent_a, &tangent_a).mapv(|v| 2.0 * v));

        let analytic = function_space_subspace_shrinkage_derivatives(
            &frame, &gram, &gram_a, &gram_b, &gram_ab,
        )
        .expect("analytic mixed moving-metric projector jet");
        let value = function_space_subspace_shrinkage(&frame, &gram)
            .expect("value moving-metric projector");
        assert_matrix_close("value", &analytic.value, &value, 5.0e-13, 5.0e-14);

        let first_step = 1.0e-5;
        let value_a_plus = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, first_step, 0.0),
        )
        .expect("value at +a");
        let value_a_minus = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, -first_step, 0.0),
        )
        .expect("value at -a");
        let value_b_plus = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, 0.0, first_step),
        )
        .expect("value at +b");
        let value_b_minus = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, 0.0, -first_step),
        )
        .expect("value at -b");
        let fd_a = (&value_a_plus - &value_a_minus) / (2.0 * first_step);
        let fd_b = (&value_b_plus - &value_b_minus) / (2.0 * first_step);
        assert_matrix_close("first a", &analytic.first_a, &fd_a, 2.0e-7, 2.0e-10);
        assert_matrix_close("first b", &analytic.first_b, &fd_b, 2.0e-7, 2.0e-10);

        let second_step = 2.0e-4;
        let value_aa_plus = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, second_step, 0.0),
        )
        .expect("value at second-order +a");
        let value_aa_minus = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, -second_step, 0.0),
        )
        .expect("value at second-order -a");
        let fd_aa =
            (&value_aa_plus - &(&value * 2.0) + &value_aa_minus) / (second_step * second_step);
        let analytic_aa = function_space_subspace_shrinkage_derivatives(
            &frame, &gram, &gram_a, &gram_a, &gram_aa,
        )
        .expect("analytic diagonal moving-metric projector jet")
        .mixed;
        assert_matrix_close("second diagonal a", &analytic_aa, &fd_aa, 2.0e-5, 2.0e-7);

        let value_pp = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, second_step, second_step),
        )
        .expect("value at +a,+b");
        let value_pm = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, second_step, -second_step),
        )
        .expect("value at +a,-b");
        let value_mp = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, -second_step, second_step),
        )
        .expect("value at -a,+b");
        let value_mm = function_space_subspace_shrinkage(
            &frame,
            &affine_chart_gram(&base, &tangent_a, &tangent_b, -second_step, -second_step),
        )
        .expect("value at -a,-b");
        let fd_ab =
            (&value_pp - &value_pm - &value_mp + &value_mm) / (4.0 * second_step * second_step);
        assert_matrix_close("mixed a,b", &analytic.mixed, &fd_ab, 2.0e-5, 2.0e-7);

        // These guards make the fixture discriminating: hard-coded zero first,
        // diagonal-second, or mixed derivatives cannot satisfy the FD oracle.
        for (label, derivative, finite_difference) in [
            ("first a", &analytic.first_a, &fd_a),
            ("first b", &analytic.first_b, &fd_b),
            ("second diagonal a", &analytic_aa, &fd_aa),
            ("mixed a,b", &analytic.mixed, &fd_ab),
        ] {
            assert!(
                max_abs(derivative) > 1.0e-4 && max_abs(finite_difference) > 1.0e-4,
                "{label} fixture must have a resolved nonzero signal; analytic={:.3e}, FD={:.3e}",
                max_abs(derivative),
                max_abs(finite_difference),
            );
        }
    }

    #[test]
    fn degree_one_hat_basis_has_exact_analytic_gram() {
        let knots = array![0.0, 0.0, 1.0, 1.0];
        let gram = bspline_function_gram(&knots, 1).expect("exact hat-basis Gram");
        let expected = array![[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]];
        assert!(
            max_abs_difference(&gram, &expected) < 2.0e-15,
            "exact Gram mismatch: {gram:?}"
        );
        let ones = array![1.0, 1.0];
        assert!((ones.dot(&gram.dot(&ones)) - 1.0).abs() < 2.0e-15);
    }

    #[test]
    fn generalized_null_classification_is_covariant_under_ill_scaled_shear() {
        let penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let gram = Array2::<f64>::eye(3);
        let transform = array![[1.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 1.0e-6]];
        let ridge = function_space_nullspace_shrinkage(&penalty, &gram)
            .expect("base generalized solve")
            .expect("one-dimensional null space");
        let penalty_t = congruence(&penalty, &transform);
        let gram_t = congruence(&gram, &transform);
        let ridge_t = function_space_nullspace_shrinkage(&penalty_t, &gram_t)
            .expect("transformed generalized solve")
            .expect("transformed null space");
        let expected = congruence(&ridge, &transform);
        assert!(
            max_abs_difference(&ridge_t, &expected) < 2.0e-9,
            "function-space ridge is not congruence-covariant:\nactual={ridge_t:?}\nexpected={expected:?}"
        );
    }

    /// gam#2433: the constructive rank revelation and `analyze_penalty_block`
    /// are two views of ONE object — a candidate is filtered (and its `nullity`
    /// reported) by the second, while its double-penalty ridge is rebuilt from
    /// the first — so a private cutoff in either makes a single built term
    /// self-contradictory: `nullity = 1` and "full rank, nothing to shrink" at
    /// once. That is what dropped the Duchon trend ridge from the collection
    /// design while the frozen replay kept it.
    #[test]
    fn constructive_null_space_uses_the_canonical_penalty_spectrum_cutoff_2433() {
        // λ = (1, 1e-20). Canonically that second direction is UNPENALIZED,
        // but in singular-value units it is 1e-10 — four decades above RRQR's
        // machine-precision cutoff (100·ε·2 ≈ 4.4e-14), which is what the
        // constructive path used to ask. THAT GAP is what this test is about,
        // and it is the √ε-versus-ε gap: a Gram resolves a direction only above
        // its own band, its factor resolves the square root of the same number.
        //
        // The numbers moved with `0f72c1e70e` (#2901) and not with this test's
        // subject. `spectral_tolerance` was `dim·1e-10·λ_max` = 2e-10 when this
        // fixture was written, so λ = 1e-12 was two decades under it. It is now
        // the spectrum's rounding band `dim·ε·λ_max` = 2·2.22e-16 = 4.44e-16,
        // and 1e-12 is three decades OVER that — the direction became resolved
        // and `nullity` went 1 → 0. λ = 1e-20 is four decades under the band
        // again, with σ = 1e-10 still far above the RRQR cutoff, so the fixture
        // asks the same question of the arithmetic actually in force (#1561).
        let quadratic = ConstructiveQuadratic::from_energy_factor(
            array![[1.0, 0.0], [0.0, 1.0e-10]],
            "#2433 canonical-cutoff fixture",
        )
        .expect("finite factor");
        let block =
            analyze_penalty_block(quadratic.dense()).expect("canonical spectral classification");
        assert_eq!(
            block.nullity, 1,
            "fixture must be rank-deficient under the canonical convention"
        );
        let null = constructive_nullspace_basis(&quadratic)
            .expect("constructive null revelation")
            .expect("the sub-tolerance direction is a null direction");
        assert_eq!(
            null.ncols(),
            block.nullity,
            "the constructive null space must have the dimension the canonical \
             classifier reports for the same block"
        );
        assert!(
            null[[0, 0]].abs() < 1.0e-12,
            "the null direction must be the sub-tolerance coordinate, not the \
             penalized one; got {null:?}"
        );
    }

    /// The #2433 shape itself: one penalty, two routes into the same
    /// constrained chart, which must not disagree about its null space.
    ///
    /// `try_from_dense_psd` applies the canonical tolerance and DROPS
    /// sub-tolerance modes from the energy factor, so *where* it sits relative
    /// to the identifiability restriction decides whether a mode that only
    /// falls below tolerance under `Z` is still present when rank is revealed.
    /// The term collection factors the RAW penalty and then restricts it; the
    /// frozen single-term replay projects first and factors the CONSTRAINED
    /// penalty. With a machine-precision cutoff those two answered differently.
    #[test]
    fn constructive_null_space_is_independent_of_where_the_chart_is_applied_2433() {
        // A raw penalty whose second direction is far ABOVE the raw chart's
        // tolerance and, after an orthonormal restriction that keeps only a
        // small component of it, far BELOW the constrained chart's.
        //
        // Retuned for the tolerance actually in force (#1561). `0f72c1e70e`
        // (#2901) replaced `dim·1e-10·λ_max` with the rounding band
        // `dim·ε·λ_max`, so the raw chart's cutoff went 3e-10 → 6.66e-16 and
        // the constrained chart's 2e-10 → 4.44e-16. The old `component = 1e-2`
        // put the restricted eigenvalue at `1e-8·(1e-2)² = 1e-12`, which WAS
        // 200× under 2e-10 and is now 2250× OVER 4.44e-16, so the restricted
        // penalty stopped having a null direction at all.
        //
        // `component = 1e-5` puts it at `1e-8·(1e-5)² = 1e-18`, three decades
        // under the constrained band, while the raw direction stays at 1e-8,
        // seven decades over the raw band. Same two-sided question, current
        // arithmetic.
        let component = 1.0e-5_f64;
        let z = array![
            [1.0, 0.0],
            [0.0, (1.0 - component * component).sqrt()],
            [0.0, -component]
        ];
        let raw_dense = array![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0e-8]];
        let raw = ConstructiveQuadratic::try_from_dense_psd(raw_dense.clone(), "#2433 raw penalty")
            .expect("PSD raw penalty");

        // Route A — the term collection: restrict an already-factored penalty.
        let by_restriction = ConstructiveQuadratic::from_energy_factor(
            raw.factor().dot(&z),
            "#2433 restricted-factor route",
        )
        .expect("finite restricted factor");
        // Route B — the frozen replay: re-factor the dense congruence.
        let by_refactoring = ConstructiveQuadratic::try_from_dense_psd(
            congruence(&raw_dense, &z),
            "#2433 dense-congruence route",
        )
        .expect("PSD dense congruence");

        // The two routes describe the same penalty to the precision each one is
        // entitled to: route B re-factors the dense congruence, so it discards
        // the sub-tolerance mode that route A carries in its factor. That
        // difference is bounded by the canonical cutoff itself, and it is
        // precisely why the two used to disagree about the NULL SPACE — which
        // is the thing asserted below.
        let gap = max_abs_difference(by_restriction.dense(), by_refactoring.dense());
        assert!(
            gap < 1.0e-8,
            "the two routes must describe the same constrained penalty (gap {gap:.3e}); \
             the point of this fixture is that they disagreed about its null space, not \
             about the matrix"
        );
        for (label, quadratic) in [
            ("restricted factor", &by_restriction),
            ("dense congruence", &by_refactoring),
        ] {
            let null = constructive_nullspace_basis(quadratic)
                .expect("constructive null revelation")
                .unwrap_or_else(|| panic!("{label}: the constrained penalty has a null direction"));
            assert_eq!(
                null.ncols(),
                1,
                "{label}: exactly one direction is unpenalized in the constrained chart"
            );
        }
    }

    #[test]
    fn metric_ridge_rebuild_adjudicates_whitening_amplified_roundoff_2318() {
        // This is the rounded dense artifact that triggered #2318.  A tiny
        // negative residue in a structural null direction is magnified by an
        // ill-scaled metric into a macroscopically negative generalized value.
        // It is deliberately *not* admitted as a PenaltyCandidate: the actual
        // construction below retains A for S=AᵀA through every chart change.
        let poisoned_dense = array![[-1.0e-14, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let ridge_dense = array![[1.0e-12, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let amplified_negative =
            poisoned_dense[[0, 0]] / (poisoned_dense[[0, 0]] + ridge_dense[[0, 0]]);
        assert!(
            amplified_negative < -1.0e-3,
            "fixture must be decisively negative after whitening"
        );

        let primary = ConstructiveQuadratic::from_energy_factor(
            array![[0.0, 1.0, 0.0], [0.0, 0.0, 2.0_f64.sqrt()]],
            "#2318 constructive primary",
        )
        .expect("finite primary factor");
        let ridge = ConstructiveQuadratic::from_energy_factor(
            array![[1.0e-6, 0.0, 0.0]],
            "#2318 constructive null ridge",
        )
        .expect("finite ridge factor");
        let rebuilt = rebuild_metric_consistent_ridge(&primary, &ridge)
            .expect("constructive PSD provenance must survive the ill-scaled metric")
            .expect("the structural null direction must survive");
        assert!(rebuilt.iter().all(|value| value.is_finite()));
        assert!(
            max_abs_difference(rebuilt.dense(), ridge.dense()) < 1.0e-20,
            "metric ridge changed after constructive rebuild:\nactual={rebuilt:?}\nexpected={ridge:?}"
        );

        // The checked legacy bridge remains strict: material negative curvature
        // is a typed error, not repaired or hidden by a stabilizing ridge.
        let indefinite = array![[-1.0e-8, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let error = ConstructiveQuadratic::try_from_dense_psd(
            indefinite,
            "#2318 materially indefinite legacy penalty",
        )
        .expect_err("materially indefinite source penalty must be rejected");
        assert!(matches!(error, BasisError::IndefinitePenalty { .. }));
    }

    #[test]
    fn ridge_quadratic_is_l2_energy_of_g_orthogonal_null_component() {
        let penalty = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0]];
        let gram = array![[2.0, 0.4, 0.2], [0.4, 1.5, 0.1], [0.2, 0.1, 1.2]];
        let z = generalized_nullspace_basis(&penalty, &gram, "test")
            .expect("generalized null solve")
            .expect("two-dimensional null space");
        let ridge = function_space_nullspace_shrinkage(&penalty, &gram)
            .expect("function-space ridge")
            .expect("two-dimensional null space");
        let beta = array![0.7, -1.1, 0.9];
        let projection_coefficients = z.t().dot(&gram.dot(&beta));
        let beta_null = z.dot(&projection_coefficients);
        let ridge_energy = beta.dot(&ridge.dot(&beta));
        let function_energy = beta_null.dot(&gram.dot(&beta_null));
        assert!((ridge_energy - function_energy).abs() < 2.0e-13);
    }

    #[test]
    fn constrained_metric_rebuild_matches_direct_function_space_construction() {
        let penalty = array![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 2.0]
        ];
        let gram = array![
            [2.0, 0.2, 0.1, 0.0],
            [0.2, 1.7, 0.3, 0.1],
            [0.1, 0.3, 1.5, 0.2],
            [0.0, 0.1, 0.2, 1.3]
        ];
        let transform = array![
            [1.0, 0.2, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.3],
            [0.0, 0.0, 1.0]
        ];
        let ridge = function_space_nullspace_shrinkage(&penalty, &gram)
            .expect("raw ridge")
            .expect("raw null space");
        let raw_primary = ConstructiveQuadratic::from_energy_factor(
            array![[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 2.0_f64.sqrt()]],
            "test raw primary",
        )
        .expect("finite primary factor");
        let raw_ridge = ConstructiveQuadratic::try_from_dense_psd(ridge, "test raw ridge")
            .expect("PSD function-space ridge");
        let penalty_t = congruence(&penalty, &transform);
        let gram_t = congruence(&gram, &transform);
        let restricted_primary = ConstructiveQuadratic::from_energy_factor(
            raw_primary.factor().dot(&transform),
            "test restricted primary",
        )
        .expect("finite restricted primary factor");
        let restricted_ridge = ConstructiveQuadratic::from_energy_factor(
            raw_ridge.factor().dot(&transform),
            "test restricted ridge",
        )
        .expect("finite restricted ridge factor");
        assert!(max_abs_difference(restricted_primary.dense(), &penalty_t) < 2.0e-15);
        let rebuilt = rebuild_metric_consistent_ridge(&restricted_primary, &restricted_ridge)
            .expect("metric rebuild")
            .expect("surviving null direction");

        // #2372: the rebuilt ridge is the constrained-chart COMPLEMENTARY metric
        // ridge `N M Nᵀ` (`M = Nᵀ G_c N`), NOT the metric projector
        // `G_c N (Nᵀ G_c N)⁻¹ Nᵀ G_c` that `function_space_nullspace_shrinkage`
        // produces raw (whose range `span(G_c N)` leaks into `range(S_c)`). It must
        // satisfy the two defining invariants of a double-penalty null-space ridge:
        //   (1) spectral complementarity `S_c · R = 0` — the ridge is a SEPARATE
        //       REML coordinate that shrinks ONLY the primary's null space and never
        //       re-penalizes curvature; and
        //   (2) metric consistency `vᵀ R v = vᵀ G_c v` for every `v ∈ null(S_c)` —
        //       it still charges each null direction its exact function `L²` energy.
        let sc_r = penalty_t.dot(rebuilt.dense());
        let sc_r_norm = sc_r.iter().map(|value| value * value).sum::<f64>().sqrt();
        assert!(
            sc_r_norm < 1.0e-9,
            "rebuilt ridge must be spectrally complementary to S_c; got ‖S_c·R‖_F = {sc_r_norm:e}"
        );
        let null_basis = generalized_nullspace_basis(&penalty_t, &gram_t, "test constrained null")
            .expect("generalized null solve")
            .expect("surviving null direction");
        for column in null_basis.columns() {
            let v = column.to_owned();
            let ridge_energy = v.dot(&rebuilt.dense().dot(&v));
            let metric_energy = v.dot(&gram_t.dot(&v));
            assert!(
                (ridge_energy - metric_energy).abs() < 1.0e-10 * (1.0 + metric_energy.abs()),
                "on null(S_c) the ridge must charge the function-metric energy; \
                 got ridge={ridge_energy:e} vs metric={metric_energy:e}"
            );
        }
    }

    #[test]
    fn singular_function_metric_is_an_error_not_a_coefficient_fallback() {
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];
        let singular_gram = array![[0.0, 0.0], [0.0, 1.0]];
        let error = function_space_nullspace_shrinkage(&penalty, &singular_gram)
            .expect_err("singular Gram must be rejected");
        assert!(error.to_string().contains("not strictly positive definite"));
    }

    #[test]
    fn one_sided_clamped_constraint_keeps_surviving_constant_null_recovery() {
        let data = Array1::linspace(0.0, 1.0, 32);
        let spec = BSplineBasisSpec {
            degree: 3,
            penalty_order: 2,
            knotspec: BSplineKnotSpec::Generate {
                data_range: (0.0, 1.0),
                num_internal_knots: 5,
            },
            double_penalty: true,
            identifiability: BSplineIdentifiability::None,
            boundary: OneDimensionalBoundary::Open,
            boundary_conditions: BSplineBoundaryConditions {
                left: BSplineEndpointBoundaryCondition::Clamped,
                right: BSplineEndpointBoundaryCondition::Free,
            },
        };
        let built = build_bspline_basis_1d(data.view(), &spec)
            .expect("one-sided clamped double-penalty basis");
        assert_eq!(
            built.active_penalties.len(),
            2,
            "the slope constraint removes the linear null direction but the constant direction must remain shrinkable"
        );
        assert!(built.active_penalties.iter().any(|penalty| {
            matches!(penalty.info.source, PenaltySource::DoublePenaltyNullspace)
                && penalty.info.effective_rank == 1
        }));
    }

    #[test]
    fn cubic_regression_rejects_unimplemented_endpoint_conditions() {
        let data = Array1::linspace(0.0, 1.0, 16);
        let knots = Array1::linspace(0.0, 1.0, 6);
        let spec = BSplineBasisSpec {
            degree: 3,
            penalty_order: 2,
            knotspec: BSplineKnotSpec::NaturalCubicRegression {
                knots: knots.clone(),
            },
            double_penalty: true,
            identifiability: BSplineIdentifiability::None,
            boundary: OneDimensionalBoundary::Open,
            boundary_conditions: BSplineBoundaryConditions {
                left: BSplineEndpointBoundaryCondition::Clamped,
                right: BSplineEndpointBoundaryCondition::Free,
            },
        };
        let error = build_bspline_basis_1d(data.view(), &spec)
            .expect_err("cr endpoint conditions must not be silently ignored");
        assert!(
            error
                .to_string()
                .contains("do not support additional endpoint")
        );
    }
}

#[cfg(test)]
mod anchor_offset_tests {
    use super::*;

    fn cubic_knots() -> Array1<f64> {
        internal::generate_full_knot_vector((0.0, 1.0), 5, 3).expect("cubic knot vector")
    }

    fn endpoint(knots: &Array1<f64>, degree: usize, right: bool) -> f64 {
        bspline_boundary_endpoint(knots, degree, right).expect("endpoint")
    }

    /// The minimum-norm particular solution reproduces the endpoint pin exactly:
    /// value = anchor, first derivative = 0, for a one-sided left anchor.
    #[test]
    fn left_anchor_offset_reproduces_value_and_zero_slope() {
        let knots = cubic_knots();
        let degree = 3;
        let anchor = 1.7_f64;
        let bc = BSplineBoundaryConditions {
            left: BSplineEndpointBoundaryCondition::Anchored { value: anchor },
            right: BSplineEndpointBoundaryCondition::Free,
        };
        let beta_p = bspline_anchor_offset_coeffs(&knots, degree, bc)
            .expect("offset solve")
            .expect("non-zero anchor yields a particular solution");
        let left = endpoint(&knots, degree, false);
        let value_row = bspline_endpoint_value_row(&knots, degree, left).expect("value row");
        let deriv_row = bspline_endpoint_derivative_row(&knots, degree, left).expect("deriv row");
        assert!(
            (value_row.dot(&beta_p) - anchor).abs() < 1e-10,
            "offset value at endpoint = {} (want {anchor})",
            value_row.dot(&beta_p)
        );
        assert!(
            deriv_row.dot(&beta_p).abs() < 1e-9,
            "offset derivative at endpoint = {} (want 0)",
            deriv_row.dot(&beta_p)
        );
    }

    /// A two-sided anchor pins both endpoints independently, each with zero slope.
    #[test]
    fn two_sided_anchor_pins_both_endpoints() {
        let knots = cubic_knots();
        let degree = 3;
        let (a_left, a_right) = (2.0_f64, -0.5_f64);
        let bc = BSplineBoundaryConditions {
            left: BSplineEndpointBoundaryCondition::Anchored { value: a_left },
            right: BSplineEndpointBoundaryCondition::Anchored { value: a_right },
        };
        let beta_p = bspline_anchor_offset_coeffs(&knots, degree, bc)
            .expect("offset solve")
            .expect("non-zero anchors yield a particular solution");
        for (right, want) in [(false, a_left), (true, a_right)] {
            let x = endpoint(&knots, degree, right);
            let v = bspline_endpoint_value_row(&knots, degree, x).expect("value row");
            let d = bspline_endpoint_derivative_row(&knots, degree, x).expect("deriv row");
            assert!((v.dot(&beta_p) - want).abs() < 1e-10, "value at endpoint");
            assert!(d.dot(&beta_p).abs() < 1e-9, "slope at endpoint");
        }
    }

    /// The offset scales linearly with the anchor value (the constraint is
    /// linear in the RHS), and a zero anchor yields no offset at all.
    #[test]
    fn offset_is_linear_in_anchor_and_zero_anchor_has_no_offset() {
        let knots = cubic_knots();
        let degree = 3;
        let base = bspline_anchor_offset_coeffs(
            &knots,
            degree,
            BSplineBoundaryConditions {
                left: BSplineEndpointBoundaryCondition::Anchored { value: 1.0 },
                right: BSplineEndpointBoundaryCondition::Free,
            },
        )
        .expect("solve")
        .expect("unit anchor");
        let scaled = bspline_anchor_offset_coeffs(
            &knots,
            degree,
            BSplineBoundaryConditions {
                left: BSplineEndpointBoundaryCondition::Anchored { value: 3.5 },
                right: BSplineEndpointBoundaryCondition::Free,
            },
        )
        .expect("solve")
        .expect("scaled anchor");
        let max_dev = scaled
            .iter()
            .zip(base.iter())
            .map(|(&s, &b)| (s - 3.5 * b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dev < 1e-12,
            "offset must be linear in anchor: dev={max_dev}"
        );

        // A zero anchor is the ordinary homogeneous pin — no offset function.
        assert!(
            bspline_anchor_offset_coeffs(
                &knots,
                degree,
                BSplineBoundaryConditions {
                    left: BSplineEndpointBoundaryCondition::Anchored { value: 0.0 },
                    right: BSplineEndpointBoundaryCondition::Clamped,
                },
            )
            .expect("solve")
            .is_none(),
            "zero anchor + clamped endpoint must carry no affine offset"
        );
    }

    /// The offset lives in the raw basis and is *disjoint* from the constrained
    /// design's nullspace `Z`: `β_p` is the minimum-norm solution, hence
    /// `Zᵀ β_p = 0`. This is what makes `β = β_p + Z γ` a clean split with no
    /// double-counting of the anchored direction.
    #[test]
    fn offset_is_orthogonal_to_constrained_nullspace() {
        let knots = cubic_knots();
        let degree = 3;
        let bc = BSplineBoundaryConditions {
            left: BSplineEndpointBoundaryCondition::Anchored { value: 4.0 },
            right: BSplineEndpointBoundaryCondition::Free,
        };
        let beta_p = bspline_anchor_offset_coeffs(&knots, degree, bc)
            .expect("solve")
            .expect("anchor");
        let z = bspline_boundary_nullspace_transform(&knots, degree, bc)
            .expect("nullspace transform")
            .expect("non-trivial nullspace");
        let projected = z.t().dot(&beta_p);
        let max_abs = projected.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        assert!(
            max_abs < 1e-9,
            "min-norm offset should be orthogonal to Z, got {max_abs}"
        );
    }
}

#[cfg(test)]
mod psd_cone_projection_tests {
    use super::project_penalty_to_psd_cone;
    use super::BasisError;
    use gam_linalg::faer_ndarray::FaerEigh;
    use ndarray::Array2;

    const N: usize = 7;

    /// A symmetric matrix with a known orthonormal eigenbasis and the given
    /// spectrum.
    fn build(values: &[f64]) -> Array2<f64> {
        let seed = Array2::from_shape_fn((N, N), |(i, j)| {
            ((i * 13 + j * 7) % 11) as f64 - 5.0 + if i == j { 3.0 } else { 0.0 }
        });
        let (_, basis) = FaerEigh::eigh(&(&seed + &seed.t()), faer::Side::Lower).unwrap();
        let mut out = Array2::<f64>::zeros((N, N));
        for (k, &value) in values.iter().enumerate() {
            let v = basis.column(k);
            for i in 0..N {
                for j in 0..N {
                    out[[i, j]] += value * v[i] * v[j];
                }
            }
        }
        out
    }

    /// Noise-floor negative residue is clamped: the projection is exactly the
    /// positive-part reconstruction `Σ_{λ_k > 0} λ_k v_k v_kᵀ`, symmetric, and
    /// a PSD input comes back unchanged. The residue here (`−1e-10`, `−1e-9`
    /// against `λ_max = 4`) sits inside the noise band `7·1e-10·4 = 2.8e-9`,
    /// and its reconstruction (~1e-9 per entry) is well above the 1e-12 check,
    /// so the test sees whether it was removed.
    #[test]
    fn clamps_exactly_the_noise_floor_negative_residue() {
        let spectrum = [4.0, 2.5, 1.0, 0.5, 0.0, -1e-10, -1e-9];
        let noisy = build(&spectrum);
        let expected = build(&spectrum.map(|value: f64| value.max(0.0)));
        let projected = project_penalty_to_psd_cone(&noisy, "noise-floor fixture")
            .expect("noise-floor residue is clamped, not refused");
        for (got, want) in projected.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
        for i in 0..N {
            for j in 0..N {
                assert_eq!(projected[[i, j]], projected[[j, i]]);
            }
        }
        let psd = build(&[3.0, 2.0, 1.0, 1.0, 0.5, 0.25, 0.1]);
        let sym = (&psd + &psd.t()) * 0.5;
        let unchanged = project_penalty_to_psd_cone(&psd, "PSD fixture").expect("PSD input");
        for (got, want) in unchanged.iter().zip(sym.iter()) {
            assert!((got - want).abs() < 1e-14, "{got} vs {want}");
        }
    }

    /// Genuine negative curvature is refused (#3673). Clamping `−0.3` and
    /// `−1.2` would hand the caller a different penalty than the one it
    /// assembled, and would leave `try_from_dense_psd`'s own refusal nothing
    /// to see.
    #[test]
    fn refuses_material_negative_curvature() {
        let indefinite = build(&[4.0, 2.5, 1.0, 0.5, 0.0, -0.3, -1.2]);
        match project_penalty_to_psd_cone(&indefinite, "indefinite fixture") {
            Err(BasisError::IndefinitePenalty { min_eigenvalue, tolerance, .. }) => {
                assert!((min_eigenvalue + 1.2).abs() < 1e-12, "min eigenvalue {min_eigenvalue}");
                assert!(tolerance > 0.0 && tolerance < 1e-6, "noise tolerance {tolerance}");
            }
            other => panic!("expected IndefinitePenalty, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod psd_summary_tolerance_tests {
    use super::*;
    use ndarray::array;

    /// A summary the PSD check accepted must satisfy its own reported bound.
    ///
    /// `−1e-13` relative to `λ_max = 1` is inside the noise cutoff the check
    /// refuses beyond (`2·1e-10`) and outside the rank cutoff (`2·ε`). Before the
    /// fix the summary reported the rank cutoff, so `min ≥ −tolerance` failed on
    /// a penalty `validate_psd_penalty` had just accepted, which is what the
    /// thin-plate builder asserts after calling it: the positive control is this
    /// assertion on the old field.
    #[test]
    fn an_accepted_penalty_satisfies_the_bound_its_summary_reports() {
        let penalty = array![[1.0, 0.0], [0.0, -1.0e-13]];
        let evals = array![-1.0e-13, 1.0];
        assert!(
            -1.0e-13 < -spectral_tolerance(&evals) && -1.0e-13 > -spectral_noise_tolerance(&evals),
            "the fixture's negative eigenvalue must sit between the two cutoffs"
        );
        let summary = validate_psd_penalty(
            &penalty,
            "noise-band penalty",
            "roundoff inside the noise band is not indefiniteness",
        )
        .expect("a negative eigenvalue inside the noise cutoff is accepted");
        assert!(
            summary.min_eigenvalue >= -summary.tolerance,
            "accepted summary violates its own bound: min_eigenvalue={:e}, tolerance={:e}",
            summary.min_eigenvalue,
            summary.tolerance
        );
        assert_eq!(summary.effective_rank, 1, "the rank is still counted at the rank cutoff");
    }
}

use super::*;

use gam_linalg::faer_ndarray::{FaerQr, FaerSvd};

/// Clamped B-spline knots over [`seed_knot_range`].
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

/// `[min, max]` of the values. Where they are all but equal it is 6 wide around them, so that the
/// knots stay apart. `None` when one isn't finite or there are none.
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
        CenterStrategy::UniformGrid { points_per_dim } => {
            select_uniform_grid_centers(data, *points_per_dim)
        }
    }
}

/// Generic 1D B-spline builder returning design + penalty list.
pub fn build_bspline_basis_1d(
    data: ArrayView1<'_, f64>,
    spec: &BSplineBasisSpec,
) -> Result<BasisBuildResult<BSplineBasisSpec>, BasisError> {
    build_bspline_basis_1d_realizing(data, spec, true)
}

/// [`build_bspline_basis_1d`], without penalties where `realize_penalties` is false: a prediction
/// reads the design alone.
pub(crate) fn build_bspline_basis_1d_realizing(
    data: ArrayView1<'_, f64>,
    spec: &BSplineBasisSpec,
    realize_penalties: bool,
) -> Result<BasisBuildResult<BSplineBasisSpec>, BasisError> {
    let functions = CurveFunctions::place(data, spec)?;
    let degree = functions.degree();
    let (knots, natural) = functions.splines()?;
    let rows = functions.rows(&knots, 0)?;
    let raw = BandedRowsDesign::new(data, rows).in_chart(natural.as_ref())?;

    // The endpoint conditions `C·β = c` leave `β = β_p + Z·γ`: `Z` starts the
    // chart of the free coefficients and `B·β_p` is a fixed offset (#2297). A
    // frozen transform had `Z` composed into it when the smooth was fitted
    // (#1238, #1265).
    let endpoint_chart = match &spec.identifiability {
        BSplineIdentifiability::FrozenTransform { .. } => None,
        _ => bspline_boundary_nullspace_transform(&knots, degree, spec.boundary_conditions)?,
    };
    let anchor_offset_coeffs =
        bspline_anchor_offset_coeffs(&knots, degree, spec.boundary_conditions)?;
    let affine_offset = anchor_offset_coeffs.as_ref().map(|coeffs| raw.apply(coeffs));
    if affine_offset
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        crate::bail_invalid_basis!(
            "anchored B-spline affine offset produced a non-finite row value"
        );
    }
    let constraint = bspline_identifiability_transform(
        &raw.in_chart(endpoint_chart.as_ref())?,
        &knots,
        degree,
        &spec.identifiability,
    )?;
    let transform = match (endpoint_chart, constraint) {
        (Some(chart), Some(constraint)) => Some(fast_ab(&chart, &constraint)),
        (chart, constraint) => chart.or(constraint),
    };

    let filtered = if realize_penalties {
        functions
            .penalties(spec.penalty_order, spec.double_penalty)?
            .in_chart(transform.as_ref())?
    } else {
        filter_penalty_candidates(Vec::new())?
    };
    Ok(BasisBuildResult {
        design: raw.in_chart(transform.as_ref())?.into_design_matrix(),
        affine_offset,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        // The chart has the end conditions in it, and a build with a chart does not apply them
        // again. They stay in the spec, where an anchored end decides about the intercept (#1265).
        spec: BSplineBasisSpec {
            knotspec: functions.knotspec(),
            identifiability: transform.into(),
            ..spec.clone()
        },
    })
}

/// The row of the `order`-th derivative of the raw basis at an end of its domain.
pub(crate) fn bspline_endpoint_row(
    knots: &Array1<f64>,
    degree: usize,
    order: usize,
    right: bool,
) -> Result<Array1<f64>, BasisError> {
    let rows = BsplineRows::new(knots.view(), degree, order)?;
    let (left_end, right_end) = rows.domain();
    let end = if right { right_end } else { left_end };
    Ok(rows
        .dense(ndarray::aview1(&[end]))
        .index_axis_move(Axis(0), 0))
}

/// The endpoint conditions `C·β = c` on the raw coefficients, `None` when both
/// ends are free. A clamped end has zero slope; an anchored end has zero slope
/// and the given value, which enters only `c`.
fn bspline_boundary_constraints(
    knots: &Array1<f64>,
    degree: usize,
    boundary_conditions: BSplineBoundaryConditions,
) -> Result<Option<(Array2<f64>, Array1<f64>)>, BasisError> {
    let mut rows = Vec::<Array1<f64>>::new();
    let mut targets = Vec::<f64>::new();
    for (condition, right) in [
        (boundary_conditions.left, false),
        (boundary_conditions.right, true),
    ] {
        let anchor = match condition {
            BSplineEndpointBoundaryCondition::Free => continue,
            BSplineEndpointBoundaryCondition::Clamped => None,
            BSplineEndpointBoundaryCondition::Anchored { value } => Some(value),
        };
        if let Some(value) = anchor {
            if !value.is_finite() {
                crate::bail_invalid_basis!(
                    "anchored B-spline boundary value must be finite; got {value}"
                );
            }
            rows.push(bspline_endpoint_row(knots, degree, 0, right)?);
            targets.push(value);
        }
        rows.push(bspline_endpoint_row(knots, degree, 1, right)?);
        targets.push(0.0);
    }
    if rows.is_empty() {
        return Ok(None);
    }
    let constraints = Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j]);
    Ok(Some((constraints, Array1::from_vec(targets))))
}

/// The coefficients `β_p` that hold the values asked for at the endpoints, or `None` when all of
/// these are 0.
///
/// With the conditions `C·β = rhs` the coefficients are `β = β_p + Z·γ` for a basis `Z` of the null
/// space of `C` and free `γ`. So the smooth is the fixed function `B·β_p` plus the design `B·Z`.
/// `β_p = Cᵀ (C Cᵀ)⁻¹ rhs` is the shortest solution and orthogonal to `Z`.
pub(crate) fn bspline_anchor_offset_coeffs(
    knots: &Array1<f64>,
    degree: usize,
    boundary_conditions: BSplineBoundaryConditions,
) -> Result<Option<Array1<f64>>, BasisError> {
    let Some((c, rhs)) = bspline_boundary_constraints(knots, degree, boundary_conditions)? else {
        return Ok(None);
    };
    if rhs.iter().all(|value| *value == 0.0) {
        return Ok(None);
    }
    // The rows of values and slopes at the ends are independent for a degree of 1 or more. Knots
    // for which they are not end in an error here.
    let gram = fast_abt(&c, &c);
    let gram_inv = strict_metric_inverse(&gram)?;
    let alpha = gram_inv.dot(&rhs);
    let beta_p = c.t().dot(&alpha);
    Ok(Some(beta_p))
}

/// Orthonormal basis of the raw coefficients that meet the endpoint conditions
/// with zero right-hand side.
fn bspline_boundary_nullspace_transform(
    knots: &Array1<f64>,
    degree: usize,
    boundary_conditions: BSplineBoundaryConditions,
) -> Result<Option<Array2<f64>>, BasisError> {
    bspline_boundary_constraints(knots, degree, boundary_conditions)?
        .map(|(constraints, _)| {
            constraint_nullspace(&constraints.t(), "bspline_boundary_nullspace_transform")
        })
        .transpose()
}

/// The transform from the coefficients of `basis` to those that meet an
/// identifiability constraint, `None` without one. `knots` and `degree` are those
/// of the raw B-splines under `basis`.
fn bspline_identifiability_transform(
    basis: &BandedRowsDesign,
    knots: &Array1<f64>,
    degree: usize,
    identifiability: &BSplineIdentifiability,
) -> Result<Option<Array2<f64>>, BasisError> {
    Ok(match identifiability {
        BSplineIdentifiability::None => None,
        BSplineIdentifiability::WeightedSumToZero { weights } => {
            let n = basis.nrows();
            let sums = match weights {
                Some(weights) if weights.len() != n => {
                    return Err(BasisError::WeightsDimensionMismatch {
                        expected: n,
                        found: weights.len(),
                    });
                }
                Some(weights) => basis.apply_transpose(weights),
                None => basis.apply_transpose(&Array1::ones(n)),
            };
            Some(sum_to_zero_transform(&sums)?)
        }
        BSplineIdentifiability::RemoveLinearTrend => Some(compute_geometric_constraint_transform(
            knots,
            degree,
            basis.chart(),
        )?),
        BSplineIdentifiability::FrozenTransform { transform } => Some(transform.clone()),
    })
}

/// How far below 0 an eigenvalue of a penalty may lie, relative to the largest one, and still be
/// rounding ([`spectral_noise_tolerance`]).
pub(crate) const SPECTRAL_NOISE_RELATIVE_TOLERANCE: f64 = 1e-10;

/// The eigenvalue above which a penalty charges a direction: the error `dim·ε·max|λ|` of the
/// eigenvalues of a matrix of the order `dim`.
///
/// A wider one takes real curvature for none. With `dim·1e−10·max|λ|` a penalty on fourth
/// differences of 300 coefficients lost 20 of its directions, which no λ could shrink then
/// (gam#4057, gam#2469). A block's own rank takes its own order. A floor that has to survive in a
/// larger matrix takes the order of that one.
///
/// An eigenvalue below it cannot be told from 0 by any rule. The smallest relative one of a penalty
/// of the order `m` on `p` coefficients is about `(π/p)^{2m}`, `8.8e−16` for `m = 4` and `p = 400`,
/// where `p·ε` is `8.8e−14`. So a basis that knows its null space has to declare it (gam#3023).
pub(crate) fn spectral_tolerance_for_dim(dim: usize, evals: &Array1<f64>) -> f64 {
    gam_linalg::roundoff::symmetric_spectrum_rounding_band_at_dim(
        dim,
        evals
            .as_slice()
            .expect("a penalty spectrum is an owned contiguous Array1 from a symmetric eigensolve"),
    )
}

/// [`spectral_tolerance_for_dim`] for the spectrum of a whole matrix.
pub(crate) fn spectral_tolerance(evals: &Array1<f64>) -> f64 {
    spectral_tolerance_for_dim(evals.len(), evals)
}

/// How far below 0 an eigenvalue may lie and still be rounding.
///
/// This is another question than [`spectral_tolerance`], and it errs to the other side: a narrow
/// band here refuses good penalties, a wide one there loses real curvature. So the two have values
/// of their own (#2469, #1561).
pub(crate) fn spectral_noise_tolerance(evals: &Array1<f64>) -> f64 {
    let max_abs_ev = evals
        .iter()
        .copied()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    // The smallest number above 0 is the error of a sum that underflows. Without it a tiny penalty
    // would have no band at all.
    (evals.len().max(1) as f64)
        * (SPECTRAL_NOISE_RELATIVE_TOLERANCE * max_abs_ev + f64::from_bits(1))
}

/// The sets of coefficients that a symmetric matrix couples: it is block diagonal on them.
pub fn coupled_coefficients(sym: &Array2<f64>) -> Vec<Vec<usize>> {
    fn root(parent: &mut [usize], mut index: usize) -> usize {
        while parent[index] != index {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        index
    }
    let n = sym.nrows();
    let mut parent: Vec<usize> = (0..n).collect();
    for row in 0..n {
        for column in 0..row {
            if sym[[row, column]] != 0.0 {
                let (left, right) = (root(&mut parent, row), root(&mut parent, column));
                parent[left.max(right)] = left.min(right);
            }
        }
    }
    let mut sets = vec![Vec::new(); n];
    for index in 0..n {
        sets[root(&mut parent, index)].push(index);
    }
    sets.retain(|set| !set.is_empty());
    sets
}

/// A penalty made symmetric, its eigenvalues in ascending order and its eigenvectors.
///
/// Coefficients that the penalty does not couple are decomposed apart. The curves of the
/// levels of `bs="fs"` and the ridge of a random effect are such penalties: with `G` levels of
/// `q` coefficients that is `G·q³` work and not `(G·q)³`.
pub(crate) fn spectral_summary(
    penalty: &Array2<f64>,
) -> Result<(Array2<f64>, Array1<f64>, Array2<f64>), BasisError> {
    let sym = symmetrize(penalty);
    let n = sym.nrows();
    let sets = coupled_coefficients(&sym);
    if sets.len() == 1 && n > 1 {
        let (evals, evecs) = FaerEigh::eigh(&sym, Side::Lower).map_err(BasisError::LinalgError)?;
        return Ok((sym, evals, evecs));
    }
    let mut modes = Vec::with_capacity(n);
    let mut bases = Vec::with_capacity(sets.len());
    for (set, members) in sets.iter().enumerate() {
        let (evals, evecs) = match members.as_slice() {
            &[only] => (Array1::from_elem(1, sym[[only, only]]), Array2::eye(1)),
            members => {
                let block = sym.select(Axis(0), members).select(Axis(1), members);
                FaerEigh::eigh(&block, Side::Lower).map_err(BasisError::LinalgError)?
            }
        };
        modes.extend(evals.iter().enumerate().map(|(mode, &value)| (value, set, mode)));
        bases.push(evecs);
    }
    modes.sort_by(|left, right| left.0.total_cmp(&right.0));
    let evals = modes.iter().map(|&(value, ..)| value).collect::<Array1<f64>>();
    let mut evecs = Array2::<f64>::zeros((n, n));
    for (column, &(_, set, mode)) in modes.iter().enumerate() {
        for (row, &member) in sets[set].iter().enumerate() {
            evecs[[member, column]] = bases[set][[row, mode]];
        }
    }
    Ok((sym, evals, evecs))
}

/// The eigenvalues of [`spectral_summary`] alone, for a matrix that is symmetric already.
fn penalty_eigenvalues(sym: &Array2<f64>) -> Result<Array1<f64>, BasisError> {
    let mut evals = Vec::with_capacity(sym.nrows());
    for members in coupled_coefficients(sym) {
        if let [only] = members[..] {
            evals.push(sym[[only, only]]);
        } else {
            let block = sym.select(Axis(0), &members).select(Axis(1), &members);
            evals.extend(block.eigenvalues(Side::Lower).map_err(BasisError::LinalgError)?);
        }
    }
    evals.sort_by(f64::total_cmp);
    Ok(evals.into())
}

/// Refuse a penalty with an eigenvalue below zero by more than rounding
/// ([`spectral_noise_tolerance`]). As a free direction or a penalized one it would be another
/// penalty (#1425).
pub(crate) fn validate_psd_penalty(
    penalty: &Array2<f64>,
    context: &str,
    guidance: &str,
) -> Result<(), BasisError> {
    if penalty.nrows() != penalty.ncols() {
        crate::bail_dim_basis!("{context}: penalty matrix must be square for PSD validation");
    }
    if penalty.is_empty() {
        return Ok(());
    }
    let evals = penalty_eigenvalues(&symmetrize(penalty))?;
    let min_eigenvalue = evals.iter().copied().fold(f64::INFINITY, f64::min);
    let tolerance = spectral_noise_tolerance(&evals);
    if min_eigenvalue < -tolerance {
        return Err(BasisError::IndefinitePenalty {
            context: context.to_string(),
            min_eigenvalue,
            tolerance,
            guidance: guidance.to_string(),
        });
    }
    Ok(())
}

/// How many directions a penalty with these eigenvalues charges, leaves free and gives a negative
/// curvature.
///
/// An eigenvalue above [`spectral_tolerance`] is charged, and one below minus
/// [`spectral_noise_tolerance`] is negative; between them the direction is free. A direction of
/// negative curvature is none of the other two: it has no real root, and it is not free (#1425).
fn split_spectrum(eigenvalues: &Array1<f64>) -> (usize, usize, usize) {
    let rank_tol = spectral_tolerance(eigenvalues);
    let noise_tol = spectral_noise_tolerance(eigenvalues);
    let rank = eigenvalues.iter().filter(|&&value| value > rank_tol).count();
    let negative_dim = eigenvalues.iter().filter(|&&value| value < -noise_tol).count();
    (rank, eigenvalues.len() - rank - negative_dim, negative_dim)
}

/// The spectrum of a penalty, with the counts of [`split_spectrum`].
pub fn analyze_penalty_block(penalty: &Array2<f64>) -> Result<CanonicalPenaltyBlock, BasisError> {
    if penalty.nrows() != penalty.ncols() {
        crate::bail_dim_basis!("penalty matrix must be square when analyzing penalty");
    }
    let (sym_penalty, eigenvalues, eigenvectors) = spectral_summary(penalty)?;
    let (rank, nullity, negative_dim) = split_spectrum(&eigenvalues);
    Ok(CanonicalPenaltyBlock {
        rank_tol: spectral_tolerance(&eigenvalues),
        sym_penalty,
        eigenvalues,
        eigenvectors,
        rank,
        nullity,
        negative_dim,
    })
}

/// Split the penalties of a smooth into those that charge something and those that don't.
///
/// An [`ActivePenalty`] holds the matrix with its nullity, source and scale, so none of them can be
/// matched with another's. One without any rank stands in [`FilteredPenalties::dropped`] only.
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
        } = candidate;
        let structural_null_frame = matrix.structural_null_frame().cloned();
        let energy_factor = matrix.factor().clone();
        let sym_penalty = symmetrize(&matrix);
        let (charged, free, negative) = split_spectrum(&penalty_eigenvalues(&sym_penalty)?);
        // A declared null space as wide as the chart means that the penalty is zero on every
        // function there. The roughness of a cyclic smooth on three coefficients is one:
        // `{1, sin, cos}` are all of them. Its spectrum has nothing but alias energy, for which the
        // null space is declared (#2445). It is dropped like a zero.
        let declared_whole_chart = structural_null_frame.as_ref().is_some_and(|frame| {
            frame.nrows() == sym_penalty.nrows() && frame.ncols() >= sym_penalty.nrows()
        });
        let dropped_reason = if charged == 0 {
            Some(if negative == 0 {
                PenaltyDropReason::ZeroMatrix
            } else {
                PenaltyDropReason::NumericalRankZero
            })
        } else if declared_whole_chart {
            Some(PenaltyDropReason::DeclaredNullOnWholeChart)
        } else {
            None
        };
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
            // A declared null space overrides the spectrum of a matrix that the same builder has
            // conditioned (gam#1561). The Duchon penalty has a ridge of `√ε` on its slopes, far
            // above the band of `free`. Counted as charged they would enter `log|S|₊`.
            //
            // A declaration only takes directions away. Where the spectrum has more free ones than
            // declared, it stands: a penalty can lose rank to the data as well.
            let declared_null_dim = structural_null_frame
                .as_ref()
                .filter(|frame| frame.nrows() == sym_penalty.nrows())
                .map_or(free, |frame| frame.ncols());
            // The whole chart is not declared free here, so `removed < charged`.
            let removed = declared_null_dim.saturating_sub(free);
            let rank = charged - removed;
            let nullity = free + removed;
            log::trace!(
                "Retained penalty block source={:?} original_index={} rank={} \
                 nullity={} declared={}",
                source,
                original_index,
                rank,
                nullity,
                declared_null_dim,
            );
            active.push(ActivePenalty {
                matrix: sym_penalty,
                nullity,
                info: ActivePenaltyInfo {
                    source,
                    original_index,
                    effective_rank: rank,
                    normalization_scale,
                    structural_null_frame,
                    // The factor and not the matrix is what later ranks are read from
                    // ([`ConstructiveQuadratic`]).
                    energy_factor: Some(energy_factor),
                },
            });
        }
    }

    Ok(FilteredPenalties { active, dropped })
}

/// Exact Gram of the raw (free-end) B-spline basis over its modeling interval
/// `[t_d, t_{K−1−d}]` (the span where the partition of unity holds).
pub fn bspline_function_gram(
    knots: &Array1<f64>,
    degree: usize,
) -> Result<Array2<f64>, BasisError> {
    Ok(fast_ata(&bspline_mass_factor(knots.view(), degree)?))
}

/// The free functions of a penalty as columns of coefficients that are orthonormal in the positive
/// definite `metric`. They solve `S v = μ H v` for `μ = 0`. The eigenvalues `μ` don't change with
/// the scale of the coefficients, as those of `S` alone do.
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

    let metric_sym = symmetrize(metric);
    let factor = gam_linalg::faer_ndarray::FaerCholesky::cholesky(&metric_sym, Side::Lower)
        .map_err(|error| {
            BasisError::InvalidInput(format!(
                "{context}: function metric is not strictly positive definite: {error}"
            ))
        })?;
    let lower = factor.lower_triangular();
    let penalty_sym = symmetrize(penalty);
    let left =
        gam_linalg::triangular::forward_substitution_lower_matrix(lower.view(), penalty_sym.view());
    let whitened =
        gam_linalg::triangular::forward_substitution_lower_matrix(lower.view(), left.t());
    let whitened = symmetrize(&whitened);
    let (evals, evecs) = FaerEigh::eigh(&whitened, Side::Lower).map_err(BasisError::LinalgError)?;
    let tol = generalized_spectral_tolerance(&evals, &whitened);
    let mut zero_idx = Vec::new();
    for (index, &value) in evals.iter().enumerate() {
        if value.abs() <= tol {
            zero_idx.push(index);
            continue;
        }
        // An ill-conditioned metric magnifies the rounding of `μ`. So a doubtful one is measured
        // again on the penalty itself, as `vᵀSv` with `v = L⁻ᵀu`, against the error of that
        // product.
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

/// The error of the eigenvalues of `operator`. The whole null space depends on it, so it must not
/// reach the real low frequencies, however large the highest one is.
pub(crate) fn generalized_spectral_tolerance(evals: &Array1<f64>, operator: &Array2<f64>) -> f64 {
    let spectral_scale = evals
        .iter()
        .copied()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    // The error goes with the norm of the matrix. The largest eigenvalue can come out a little
    // below it, the largest row sum is never below it.
    let operator_scale = max_abs_row_sum(operator);
    let scale = spectral_scale.max(operator_scale);
    operator.nrows() as f64 * f64::EPSILON * scale
}

/// The parts of a penalty's null space, one energy factor for each, so that each can have a
/// strength of its own.
///
/// Which parts there are is a question about functions and not about coefficients. `G = ∫ b bᵀ` is
/// the Gram matrix of the basis and `D₁ = ∫ b' b'ᵀ` its slope energy. For a frame `Q` of the null
/// space that is orthonormal in `G`, and the eigenvectors `U` of `QᵀD₁Q`, the columns of `Φ = QU`
/// are orthonormal functions in the order of `∫φ'²`. For polynomials on `[a, b]` the first is the
/// constant and the second the line through 0 at the middle. Functions with the same eigenvalue are
/// one part, since nothing tells them apart.
///
/// Part `g` charges `Σ_{φ∈Φ_g} ⟨f, φ⟩²`, so its factor is `(GΦ_g)ᵀ`. With equal strengths the parts
/// together are the ridge on the whole null space. In other coefficients `β = Tβ'` each of them is
/// `TᵀRT`, so the fit is the same function.
///
/// A curved function with a share in a part is charged too. But each part has the rank `|g|` on the
/// null space, so `log|λ_S S + Σ λ_g R_g| = (p − dim N)ρ_S + Σ |g|ρ_g + const`.
///
/// `slope_energy` is only asked for when the null space has more than one dimension.
pub(crate) fn null_function_mass_components(
    penalty: &Array2<f64>,
    gram: &Array2<f64>,
    slope_energy: impl FnOnce() -> Result<Array2<f64>, BasisError>,
    context: &str,
) -> Result<Vec<Array2<f64>>, BasisError> {
    let Some(frame) = generalized_nullspace_basis(penalty, gram, context)? else {
        return Ok(Vec::new());
    };
    let gram_sym = symmetrize(gram);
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
    let restricted = symmetrize(&frame.t().dot(&symmetrize(&slope).dot(&frame)));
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

/// The ridge `N M Nᵀ` with `M = Nᵀ G N` on the free directions `N`, from a factor of the metric
/// `G = AᵀA`.
///
/// `M` is `(AN)ᵀ(AN)`, and its eigenpairs come from the singular values of `AN`. `G` itself has an
/// error of `ε·‖G‖`, which can be larger than all of `M` where `N` lies in a direction in which `G`
/// is small. `M` then had negative eigenvalues and the smooth was refused (#2761, #2318).
///
/// It is not the projector `GN (NᵀGN)⁻¹ NᵀG`, which weighs the free directions in the same way.
/// That one's range is not `N`, so it charges directions that the penalty charges already, and the
/// strengths of the two are no longer apart (#2372).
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
    // Two errors separate a computed `σᵢ` from the exact one: that of the decomposition, and that
    // of the product `AN`, whose entries are off by up to `γ_k·(|A||N|)` for the inner dimension
    // `k` (Higham, *ASNA* 2nd ed., §3.5). The second moves each `σᵢ` by its Frobenius norm at most
    // (#4045).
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
    // A metric without full rank is right here. A ridge need not reach every free direction: a
    // Duchon spline leaves its intercept free and shrinks the slopes alone. Leaving the others out
    // changes nothing in `N M Nᵀ`, and an empty one is dropped as a penalty (gam#2433).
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
    let mut metric_columns = n.dot(&evecs);
    for (mut column, &eigenvalue) in metric_columns.axis_iter_mut(Axis(1)).zip(evals.iter()) {
        column *= eigenvalue.sqrt();
    }
    ConstructiveQuadratic::from_energy_factor(metric_columns.t().to_owned(), context)
}

/// The null space of a penalty from its factor `A`, `None` where it is empty.
///
/// The factor has the square root of the condition number of `AᵀA`, and no eigenvalue of it can be
/// negative. What counts as free is what [`analyze_penalty_block`] counts: an eigenvalue up to
/// [`spectral_tolerance`], and so a singular value up to its root. A narrower band here once made
/// two paths to the same smooth disagree about its null space, so that one had a ridge that the
/// other had not (gam#2433).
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
    let sym = symmetrize(quadratic.dense());
    let evals = sym.eigenvalues(Side::Lower).map_err(BasisError::LinalgError)?;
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

/// A ridge on the part of the *function* that the penalty leaves free, and not on its coefficients
/// (SPEC rule 5).
///
/// `ZZᵀ` (Marra and Wood) charges the squares of the free coefficients, which change with the scale
/// of the basis. `G Z (ZᵀGZ)⁻¹ ZᵀG` with `G = ∫ b bᵀ` charges `∫ (free part of f)²`. In other
/// coefficients, `S → MᵀSM` and `G → MᵀGM`, it is `MᵀRM`.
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

/// The ridge of [`function_space_nullspace_shrinkage`] on free functions that are known, from the
/// values `D` of the basis at some places, which stand for the integral.
///
/// It is `‖QᵀDβ‖²` for an orthonormal basis `Q` of the values of the free functions, the part of a
/// function that they hold. `free` has them as columns of coefficients.
pub(crate) fn ridge_on_values(
    values: &Array2<f64>,
    free: &Array2<f64>,
    context: &str,
) -> Result<ConstructiveQuadratic, BasisError> {
    let (held, _) = fast_ab(values, free).qr().map_err(BasisError::LinalgError)?;
    ConstructiveQuadratic::from_energy_factor(fast_atb(&held, values), context)
}

/// The free directions of `primary` as orthonormal columns, `None` where there are none.
///
/// A declared frame overrides the rank (#2445). The null space of a curvature is a theorem, and the
/// penalty of a Duchon spline has a ridge of `√ε` on just those directions (gam#880, #1816). A rank
/// would let that ridge decide, on a frame that turns with the length scale (#2444).
/// [`ConstructiveQuadratic::restricted`] carries the frame into every chart.
pub(crate) fn free_functions(
    primary: &ConstructiveQuadratic,
) -> Result<Option<Array2<f64>>, BasisError> {
    match primary.structural_null_frame() {
        Some(frame) => Ok((frame.ncols() > 0).then(|| frame.clone())),
        None => constructive_nullspace_basis(primary),
    }
}

/// The ridge on the free functions of a penalty in new coefficients, from the penalty and the ridge
/// there. `None` when the penalty leaves nothing free.
///
/// For `R = G Z (ZᵀGZ)⁻¹ ZᵀG` with `Z` the null space of `S`, and `S_c = MᵀSM` and `R_c = MᵀRM` for
/// the new coefficients, `R_c v = (MᵀGM) v` for every `v` in the null space `N` of `S_c`. So
/// `Nᵀ R_c N` is the metric of the free functions, and no Gram matrix has to come along. The new
/// ridge is that of [`constructive_ridge_from_null_metric_factor`].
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
    let Some(n) = free_functions(primary_constrained)? else {
        return Ok(None);
    };
    Ok(Some(constructive_ridge_from_null_metric_factor(
        &n,
        ridge_constrained.factor(),
        "metric-consistent ridge rebuild",
    )?))
}

/// Give each null-space ridge of a smooth the null space of all its curvature.
///
/// A restriction `Zᵀ R Z` of the ridge is not the ridge of the restricted smooth: the chart `Z`
/// drops directions and does not preserve norms, so it would also charge directions that the
/// curvature charges (#1266, #1476). The curvature is the sum in their own units of all penalties
/// for which [`PenaltySource::is_curvature`] holds: `bs="sz"` has one for every level. A smooth
/// without any, such as a Wahba sphere on two centers, is null everywhere, and its ridge is right
/// as it stands. Where the curvature leaves nothing free the ridge becomes zero, which
/// [`filter_penalty_candidates`] drops.
pub(crate) fn rebuild_null_ridges(candidates: &mut [PenaltyCandidate]) -> Result<(), BasisError> {
    let Some((curvature, _)) = curvature_and_null_ridges(candidates)? else {
        return Ok(());
    };
    for candidate in candidates.iter_mut().filter(|candidate| is_null_ridge(&candidate.source)) {
        let ridge = rebuild_metric_consistent_ridge(&curvature, &in_own_units(candidate)?)?
            .unwrap_or_else(|| ConstructiveQuadratic::zero(curvature.nrows()));
        *candidate = normalize_constructive_penalty_candidate(ridge, candidate.source.clone())?;
    }
    Ok(())
}

/// Give the null-space ridges of a `bs="sz"` smooth the functions that its place leaves free.
///
/// [`rebuild_null_ridges`] charges the part of a coefficient vector along the free functions `N`
/// that is orthogonal to the rest in the coefficients. Here their lengths depend on which level is
/// the last one, so other names of the levels gave another fit. These ridges charge the mass of the
/// curves along the constant and along the line, and their sum `AᵀA` is the `L²` product with every
/// null function. So `Π = N(AN)⁺A` is the `L²` projection of the curves on the free functions, and
/// each ridge `R` becomes `ΠᵀRΠ`. That is `R` itself where the place took no function away, and
/// zero where it left none free.
pub(crate) fn project_null_ridges(candidates: &mut [PenaltyCandidate]) -> Result<(), BasisError> {
    let Some((curvature, ridges)) = curvature_and_null_ridges(candidates)? else {
        return Ok(());
    };
    let free = free_functions(&curvature)?;
    let projection = free.map(|free| projection_on(&free, ridges.factor())).transpose()?;
    for candidate in candidates.iter_mut().filter(|candidate| is_null_ridge(&candidate.source)) {
        let ridge = match &projection {
            None => ConstructiveQuadratic::zero(curvature.nrows()),
            Some(projection) => ConstructiveQuadratic::from_energy_factor(
                fast_ab(in_own_units(candidate)?.factor(), projection),
                "ridge of the free functions",
            )?,
        };
        *candidate = normalize_constructive_penalty_candidate(ridge, candidate.source.clone())?;
    }
    Ok(())
}

/// `N(AN)⁺A`, which takes each coefficient vector to the one in the span of `N` whose image
/// under `A` is nearest.
fn projection_on(n: &Array2<f64>, a: &Array2<f64>) -> Result<Array2<f64>, BasisError> {
    let image = fast_ab(a, n);
    let (Some(left), singular, Some(right)) =
        image.svd(true, true).map_err(BasisError::LinalgError)?
    else {
        crate::bail_invalid_basis!("a projection needs both sets of singular vectors");
    };
    let largest = singular.iter().copied().fold(0.0_f64, f64::max);
    let band = gam_linalg::roundoff::factor_singular_band(image.nrows(), image.ncols(), largest);
    let mut coordinates = fast_atb(&left, a);
    for (mut row, &value) in coordinates.rows_mut().into_iter().zip(&singular) {
        row *= if value > band { value.recip() } else { 0.0 };
    }
    Ok(fast_ab(n, &fast_atb(&right, &coordinates)))
}

fn is_null_ridge(source: &PenaltySource) -> bool {
    matches!(source, PenaltySource::DoublePenaltyNullspace)
}

fn in_own_units(candidate: &PenaltyCandidate) -> Result<ConstructiveQuadratic, BasisError> {
    candidate.matrix.scaled(candidate.normalization_scale, "smooth penalty in its own units")
}

/// The sum of a smooth's curvature penalties and that of its null-space ridges, each in its own
/// units, or `None` where it lacks one of the two.
fn curvature_and_null_ridges(
    candidates: &[PenaltyCandidate],
) -> Result<Option<(ConstructiveQuadratic, ConstructiveQuadratic)>, BasisError> {
    let sum = |wanted: fn(&PenaltySource) -> bool| {
        let chosen = candidates.iter().filter(|candidate| wanted(&candidate.source));
        let chosen = chosen.map(in_own_units).collect::<Result<Vec<_>, BasisError>>()?;
        if chosen.is_empty() {
            return Ok(None);
        }
        ConstructiveQuadratic::sum(&chosen, "sum of a smooth's penalties").map(Some)
    };
    Ok(sum(PenaltySource::is_curvature)?.zip(sum(is_null_ridge)?))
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
mod tests;

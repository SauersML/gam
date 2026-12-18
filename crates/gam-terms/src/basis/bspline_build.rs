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

/// [`build_bspline_basis_1d`], without penalties where `realize_penalties` is false: a prediction
/// reads the design alone.
pub(crate) fn build_bspline_basis_1d_realizing(
    data: ArrayView1<'_, f64>,
    spec: &BSplineBasisSpec,
    realize_penalties: bool,
) -> Result<BasisBuildResult, BasisError> {
    // A natural cubic regression spline is parameterized by its values at the
    // knots and carries its own metadata.
    if let BSplineKnotSpec::NaturalCubicRegression { knots } = &spec.knotspec {
        return build_cubic_regression_basis_1d(data, spec, knots, realize_penalties);
    }
    if let OneDimensionalBoundary::Cyclic { start, end } = spec.boundary
        && end <= start
    {
        return Err(BasisError::InvalidRange(start, end));
    }

    let degree = spec.degree;
    let periodic = periodic_bspline_geometry(spec)?;
    let knots = match periodic {
        Some((start, period, num_basis)) => {
            cyclic_uniform_knot_vector(start, start + period, degree, num_basis)
        }
        None => bspline_knot_vector(data, spec)?,
    };
    let rows: Arc<dyn BandedRows> = match periodic {
        Some((start, period, num_basis)) => Arc::new(PeriodicBsplineRows::new(
            start, period, degree, num_basis, 0,
        )?),
        None => Arc::new(BsplineRows::new(knots.view(), degree, 0)?.into_owned()),
    };
    let raw = BandedRowsDesign::new(data, rows);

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
        let (order, double_penalty) = (spec.penalty_order, spec.double_penalty);
        match periodic {
            Some((_, period, num_basis)) => {
                CurvePenalties::cyclic(degree, order, period, num_basis, double_penalty)?
            }
            None => CurvePenalties::open(&knots, degree, order, double_penalty, None)?,
        }
        .in_chart(transform.as_ref())?
    } else {
        filter_penalty_candidates(Vec::new())?
    };
    Ok(BasisBuildResult {
        design: raw.in_chart(transform.as_ref())?.into_design_matrix(),
        affine_offset,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        metadata: BasisMetadata::BSpline1D {
            knots,
            identifiability_transform: transform,
            periodic,
            degree: Some(degree),
            anchor_offset_coeffs,
        },
    })
}

/// `(start, period, number of functions)` of a smooth on a circle, `None` on an
/// interval.
fn periodic_bspline_geometry(
    spec: &BSplineBasisSpec,
) -> Result<Option<(f64, f64, usize)>, BasisError> {
    let boundary = spec.boundary.period().map(|(start, end, _)| (start, end));
    let (start, end, num_basis) = match (&spec.knotspec, boundary) {
        (
            BSplineKnotSpec::PeriodicUniform {
                data_range,
                num_basis,
                ..
            },
            boundary,
        ) => {
            if let Some((start, end)) = boundary {
                let tol = 1e-12 * (end - start).abs().max(1.0);
                if (data_range.0 - start).abs() > tol || (data_range.1 - end).abs() > tol {
                    crate::bail_invalid_basis!(
                        "periodic B-spline knot range ({}, {}) conflicts with cyclic boundary ({start}, {end})",
                        data_range.0,
                        data_range.1
                    );
                }
            }
            (data_range.0, data_range.1, *num_basis)
        }
        (_, None) => return Ok(None),
        (
            BSplineKnotSpec::Generate {
                num_internal_knots, ..
            }
            | BSplineKnotSpec::Automatic {
                num_internal_knots, ..
            },
            Some((start, end)),
        ) => (start, end, num_internal_knots + spec.degree + 1),
        (BSplineKnotSpec::Provided(knots), Some((start, end))) => {
            (start, end, knots.len().saturating_sub(spec.degree + 1))
        }
        (BSplineKnotSpec::NaturalCubicRegression { knots }, Some((start, end))) => {
            (start, end, knots.len())
        }
    };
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
    Ok(Some((start, end - start, num_basis)))
}

/// The full knot vector a spec realizes on `data`.
fn bspline_knot_vector(
    data: ArrayView1<'_, f64>,
    spec: &BSplineBasisSpec,
) -> Result<Array1<f64>, BasisError> {
    match &spec.knotspec {
        BSplineKnotSpec::Generate {
            data_range,
            num_internal_knots,
        } => internal::generate_full_knot_vector(*data_range, *num_internal_knots, spec.degree),
        BSplineKnotSpec::Automatic {
            num_internal_knots,
            placement,
            ..
        } => automatic_knot_vector(data, *num_internal_knots, *placement, spec.degree),
        BSplineKnotSpec::Provided(knots) | BSplineKnotSpec::NaturalCubicRegression { knots } => {
            Ok(knots.clone())
        }
        BSplineKnotSpec::PeriodicUniform {
            data_range,
            num_basis,
            ..
        } => Ok(cyclic_uniform_knot_vector(
            data_range.0,
            data_range.1,
            spec.degree,
            *num_basis,
        )),
    }
}

/// A natural cubic regression spline (`bs="cr"`, #1074).
///
/// It is a cubic B-spline smooth in the chart of [`natural_cubic_chart`]: its coefficients are its
/// values at the knots, and the stored `identifiability_transform` maps from those. `bs="cs"`
/// differs by `spec.double_penalty` alone.
pub(crate) fn build_cubic_regression_basis_1d(
    data: ArrayView1<'_, f64>,
    spec: &BSplineBasisSpec,
    knots: &Array1<f64>,
    realize_penalties: bool,
) -> Result<BasisBuildResult, BasisError> {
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

    let (spline_knots, chart) = natural_cubic_chart(knots)?;
    let rows = Arc::new(BsplineRows::new(spline_knots.view(), 3, 0)?.into_owned());
    let values = BandedRowsDesign::new(data, rows).in_chart(Some(&chart))?;
    let transform =
        bspline_identifiability_transform(&values, &spline_knots, 3, &spec.identifiability)?;
    let filtered = if realize_penalties {
        CurvePenalties::natural_cubic(knots, spec.double_penalty)?.in_chart(transform.as_ref())?
    } else {
        filter_penalty_candidates(Vec::new())?
    };
    Ok(BasisBuildResult {
        design: values.in_chart(transform.as_ref())?.into_design_matrix(),
        affine_offset: None,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        metadata: BasisMetadata::CubicRegression1D {
            knots: knots.clone(),
            identifiability_transform: transform,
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
    let n = basis.nrows();
    let or_ones = |weights: &Option<Array1<f64>>| match weights {
        Some(weights) if weights.len() != n => Err(BasisError::WeightsDimensionMismatch {
            expected: n,
            found: weights.len(),
        }),
        Some(weights) => Ok(weights.clone()),
        None => Ok(Array1::ones(n)),
    };
    Ok(match identifiability {
        BSplineIdentifiability::None => None,
        BSplineIdentifiability::WeightedSumToZero { weights } => Some(sum_to_zero_transform(
            &basis.apply_transpose(&or_ones(weights)?),
        )?),
        BSplineIdentifiability::RemoveLinearTrend => Some(compute_geometric_constraint_transform(
            knots,
            degree,
            basis.chart(),
        )?),
        BSplineIdentifiability::OrthogonalToDesignColumns { columns, weights } => {
            if columns.nrows() != n {
                return Err(BasisError::ConstraintMatrixRowMismatch {
                    basisrows: n,
                    constraintrows: columns.nrows(),
                });
            }
            if columns.ncols() == 0 {
                return Ok(Some(Array2::eye(basis.ncols())));
            }
            let weighted = columns * &or_ones(weights)?.insert_axis(Axis(1));
            Some(orthogonality_transform_from_cross_and_gram(
                &basis.cross(weighted.view()),
                &basis.gram(None),
            )?)
        }
        BSplineIdentifiability::FrozenTransform { transform } => Some(transform.clone()),
    })
}

pub(crate) fn symmetrize_penalty(penalty: &Array2<f64>) -> Array2<f64> {
    gam_linalg::matrix::symmetrize(penalty)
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
    let sym = symmetrize_penalty(penalty);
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
    let evals = penalty_eigenvalues(&symmetrize_penalty(penalty))?;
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
        let sym_penalty = symmetrize_penalty(&matrix);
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

#[cfg(test)]
mod atomic_penalty_record_tests {
    use ndarray::array;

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

    fn assert_summary_matches_dense_eigh(penalty: &Array2<f64>, distinct: &[f64]) {
        let (sym, evals, evecs) = spectral_summary(penalty).expect("spectrum");
        let (dense_evals, dense_evecs) =
            FaerEigh::eigh(&sym, Side::Lower).expect("dense eigendecomposition");
        for (closed, dense) in evals.iter().zip(dense_evals.iter()) {
            assert!((closed - dense).abs() <= 32.0 * f64::EPSILON * 6.0, "{evals} vs {dense_evals}");
        }
        assert_matrix_roundoff_equal(&evecs.t().dot(&evecs), &Array2::eye(penalty.nrows()));
        // Eigenvectors inside a repeated eigenvalue are only defined up to a
        // rotation, so compare the spectral projector of each distinct value.
        for value in distinct {
            let projector = |values: &Array1<f64>, vectors: &Array2<f64>| {
                let cols: Vec<usize> = (0..values.len())
                    .filter(|&j| (values[j] - value).abs() <= 1e-12)
                    .collect();
                assert!(!cols.is_empty(), "no eigenvalue {value} in {values}");
                let basis = vectors.select(Axis(1), &cols);
                basis.dot(&basis.t())
            };
            assert_matrix_roundoff_equal(
                &projector(&evals, &evecs),
                &projector(&dense_evals, &dense_evecs),
            );
        }
    }

    #[test]
    fn spectral_summary_of_a_diagonal_matches_dense_eigh() {
        // Unsorted, with a repeated eigenvalue and a two-dimensional null space.
        let penalty = Array2::from_diag(&array![3.0, 0.0, 1.5, 3.0, 0.0, 0.25]);
        assert_summary_matches_dense_eigh(&penalty, &[0.0, 0.25, 1.5, 3.0]);
        let block = analyze_penalty_block(&penalty).expect("diagonal block");
        assert_eq!((block.rank, block.nullity, block.negative_dim), (4, 2, 0));
    }

    /// The second differences of three neighbours have the eigenvalues 0, 0 and 6. Two such
    /// sets, one of them at half the size, and a single coefficient lie among each other.
    #[test]
    fn spectral_summary_of_uncoupled_sets_matches_dense_eigh() {
        let second = array![1.0, -2.0, 1.0];
        let mut penalty = Array2::<f64>::zeros((7, 7));
        for (members, scale) in [([0, 3, 5], 1.0), ([6, 1, 4], 0.5)] {
            for (i, &row) in members.iter().enumerate() {
                for (j, &column) in members.iter().enumerate() {
                    penalty[[row, column]] = scale * second[i] * second[j];
                }
            }
        }
        penalty[[2, 2]] = 1.0;
        assert_eq!(coupled_coefficients(&penalty), [vec![0, 3, 5], vec![1, 4, 6], vec![2]]);
        assert_summary_matches_dense_eigh(&penalty, &[0.0, 1.0, 3.0, 6.0]);
        let block = analyze_penalty_block(&penalty).expect("block");
        assert_eq!((block.rank, block.nullity, block.negative_dim), (3, 4, 0));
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
        let secondary_matrix = array![[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.0]];

        let filtered = filter_penalty_candidates(vec![
            PenaltyCandidate {
                matrix: ConstructiveQuadratic::zero(3),
                source: PenaltySource::Other("dropped-before-active".to_string()),
                normalization_scale: 11.0,
            },
            PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    primary_matrix.clone(),
                    "atomic primary test penalty",
                )
                .expect("constructive primary"),
                source: PenaltySource::Primary,
                normalization_scale: 13.0,
            },
            PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    secondary_matrix.clone(),
                    "atomic secondary test penalty",
                )
                .expect("constructive secondary"),
                source: PenaltySource::DoublePenaltyNullspace,
                normalization_scale: 17.0,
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

        let secondary = &filtered.active[1];
        assert_eq!(secondary.info.original_index, 2);
        assert_eq!(secondary.info.source, PenaltySource::DoublePenaltyNullspace);
        assert_eq!(secondary.info.effective_rank, 2);
        assert_eq!(secondary.info.normalization_scale, 17.0);
        assert_matrix_roundoff_equal(&secondary.matrix, &secondary_matrix);
        assert_eq!(secondary.nullity, 1);
    }
}

/// Exact Gram of the raw (free-end) B-spline basis over its modeling interval
/// `[t_d, t_{K−1−d}]` (the span where the partition of unity holds).
pub fn bspline_function_gram(
    knots: &Array1<f64>,
    degree: usize,
) -> Result<Array2<f64>, BasisError> {
    Ok(fast_ata(&bspline_mass_factor(knots.view(), degree)?))
}

/// Exact L² Gram of the natural cubic regression basis indexed by `knots`.
pub(crate) fn cubic_regression_function_gram(
    knots: &Array1<f64>,
) -> Result<Array2<f64>, BasisError> {
    let (spline_knots, chart) = natural_cubic_chart(knots)?;
    let gram = bspline_function_gram(&spline_knots, 3)?;
    Ok(fast_atb(&chart, &fast_ab(&gram, &chart)))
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
    Ok(fast_ata(&cyclic_mass_factor(degree, num_basis, end - start)?))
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
    let sym = symmetrize_penalty(quadratic.dense());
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
        BSplineKnotPlacement::Fullest => internal::generate_full_knot_vector_fullest(
            data,
            finite_data_range(data)?,
            num_internal_knots,
            degree,
        ),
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

    /// A penalty is filtered by the spectrum of its matrix, and its ridge is made from its factor.
    /// The two have to agree about its null space: a Duchon smooth once lost the ridge on its
    /// slopes in one of the two paths that build it (gam#2433).
    #[test]
    fn constructive_null_space_uses_the_canonical_penalty_spectrum_cutoff_2433() {
        // The eigenvalue 1e−20 is far below the band `2ε` of the matrix, and its root 1e−10 far
        // above that of the factor.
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

    /// One penalty in one chart by two ways: factored and then restricted, or restricted and then
    /// factored. A direction that the chart makes tiny is still in the first factor and no longer
    /// in the second (gam#2433).
    #[test]
    fn constructive_null_space_is_independent_of_where_the_chart_is_applied_2433() {
        // The second direction is 1e−8 before and `1e−8·(1e−5)² = 1e−18` after the restriction: far
        // above the band `3ε` of the one matrix and far below `2ε` of the other.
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

        // The second way has lost the tiny direction, which is below the band.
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

        // The ridge charges nothing that the penalty charges, `S_c·R = 0`, and gives every free `v`
        // its energy `vᵀ G_c v` (#2372).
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
        let value_row = bspline_endpoint_row(&knots, degree, 0, false).expect("value row");
        let deriv_row = bspline_endpoint_row(&knots, degree, 1, false).expect("deriv row");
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
            let v = bspline_endpoint_row(&knots, degree, 0, right).expect("value row");
            let d = bspline_endpoint_row(&knots, degree, 1, right).expect("deriv row");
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

    /// `Zᵀ β_p = 0`, so `β = β_p + Z·γ` counts no direction twice.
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
mod psd_penalty_tests {
    use super::*;
    use ndarray::array;

    /// `−1e-13` beside 1 is rounding, though it is beyond the cutoff at which the rank is counted.
    /// `−1e-3` is not.
    #[test]
    fn a_negative_eigenvalue_is_refused_beyond_rounding_alone() {
        let evals = array![-1.0e-13, 1.0];
        assert!(evals[0] < -spectral_tolerance(&evals));
        let check = |smallest: f64| {
            validate_psd_penalty(&array![[1.0, 0.0], [0.0, smallest]], "a penalty", "")
        };
        check(-1.0e-13).expect("rounding is accepted");
        assert!(matches!(check(-1.0e-3), Err(BasisError::IndefinitePenalty { .. })));
    }
}

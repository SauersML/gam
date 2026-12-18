//! The centers that radial smooths of the same columns share, and where the search of an automatic
//! length scale starts.

use super::*;
use crate::basis::center_strategy_num_centers;

/// The fewest centers a smooth can be built on.
fn fewest_centers(basis: &SmoothBasisSpec) -> usize {
    match basis {
        // The constant and one function that bends.
        SmoothBasisSpec::ThinPlate { .. } => 2,
        SmoothBasisSpec::Duchon { feature_cols, spec, .. } => {
            spec.nullspace_order.polynomials(feature_cols.len()) + 1
        }
        _ => 1,
    }
}

/// The smooths of a model, or of the formulas of one, with what the data decide before the first
/// design: smooths of the same columns get the same centers unless somebody placed them, and an
/// automatic length scale gets its start.
pub fn plan_joint_spatial_centers_for_term_blocks(
    data: ArrayView2<'_, f64>,
    term_blocks: &[Vec<SmoothTermSpec>],
) -> Result<Vec<Vec<SmoothTermSpec>>, BasisError> {
    let terms: Vec<&SmoothTermSpec> = term_blocks.iter().flatten().collect();
    let mut blocks = term_blocks.to_vec();
    let mut planned: Vec<&mut SmoothTermSpec> = blocks.iter_mut().flatten().collect();

    let alike = |a: &SmoothTermSpec, b: &SmoothTermSpec| match (a.basis.radial(), b.basis.radial()) {
        (Some(a), Some(b)) => {
            a.feature_cols == b.feature_cols
                && a.input_scale == b.input_scale
                && a.centers == b.centers
        }
        _ => false,
    };
    let mut groups = Vec::<Vec<usize>>::new();
    for (at, term) in terms.iter().enumerate() {
        let automatic = |radial: RadialTerm<'_>| matches!(radial.centers, CenterStrategy::Auto(_));
        if !term.basis.radial().is_some_and(automatic) {
            continue;
        }
        match groups.iter_mut().find(|group| alike(terms[group[0]], term)) {
            Some(group) => group.push(at),
            None => groups.push(vec![at]),
        }
    }
    for group in groups.iter().filter(|group| group.len() > 1) {
        let fewest = group.iter().map(|&at| fewest_centers(&terms[at].basis)).max().unwrap_or(1);
        let Some(radial) = terms[group[0]].basis.radial() else { continue };
        let axes = radial.feature_cols.len();
        let mut points = select_columns(data, radial.feature_cols)?;
        let scale = match radial.input_scale {
            Some(scale) => scale,
            None => estimate_isotropic_scale(points.view())?,
        };
        scale.standardize(&mut points);
        let count = radial.centers.planned_num_centers(axes).max(fewest).min(data.nrows().max(1));
        let strategy = center_strategy_with_num_centers(radial.centers, count, axes)?;
        let mut centers = select_centers_by_strategy(points.view(), &strategy)?;
        // A term without a stored scale reads given centers in the units of the data and
        // standardizes both when it is built (#2623). In the standardized frame they would be
        // divided by the scale twice (#2356).
        if radial.input_scale.is_none() {
            centers.mapv_inplace(|value| value * scale.get());
        }
        log::debug!(
            "{} smooths of the columns {:?} share {} centers",
            group.len(),
            radial.feature_cols,
            centers.nrows(),
        );
        for &at in group {
            if let Some(strategy) = planned[at].basis.centers_mut() {
                *strategy = CenterStrategy::UserProvided(centers.clone());
            }
        }
    }
    for term in planned {
        auto_init_length_scale_in_basis(data, &mut term.basis);
    }
    Ok(blocks)
}

/// The widest range of one of the columns, `None` if all are constant.
fn widest_axis(data: ArrayView2<'_, f64>, feature_cols: &[usize]) -> Option<f64> {
    let width = |&column: &usize| {
        let finite = data.column(column).into_iter().filter(|value| value.is_finite());
        let (low, high) = finite.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &value| {
            (low.min(value), high.max(value))
        });
        high - low
    };
    let columns = feature_cols.iter().filter(|&&column| column < data.ncols());
    let widest = columns.map(width).fold(0.0, f64::max);
    (widest > 0.0 && widest.is_finite()).then_some(widest)
}

/// The length of the cloud along its longest direction, whatever way the axes lie.
///
/// A uniform interval of length `L` has the variance `L²/12`, so `√(12 λ)` with the largest
/// eigenvalue `λ` of the covariance is the length of the longest side of a box. The range of a
/// column would change with a rotation, and the search of a Matérn range, which depends on its
/// start, would end elsewhere (gam#2252). The points are sorted so that the sums don't depend on
/// the order of the rows (gam#1378).
fn longest_direction(data: ArrayView2<'_, f64>, feature_cols: &[usize]) -> Option<f64> {
    use gam_linalg::faer_ndarray::FaerEigh;
    let columns: Vec<usize> =
        feature_cols.iter().copied().filter(|&column| column < data.ncols()).collect();
    let mut points: Vec<Vec<f64>> = data
        .rows()
        .into_iter()
        .map(|row| columns.iter().map(|&column| row[column]).collect())
        .filter(|point: &Vec<f64>| point.iter().all(|value| value.is_finite()))
        .collect();
    if columns.is_empty() || points.is_empty() {
        return None;
    }
    points.sort_by(|left, right| {
        let mut orders = left.iter().zip(right).map(|(a, b)| a.total_cmp(b));
        orders.find(|order| order.is_ne()).unwrap_or(std::cmp::Ordering::Equal)
    });
    let count = points.len() as f64;
    let mean = |of: &dyn Fn(&[f64]) -> f64| {
        points.iter().fold(0.0, |sum, point| sum + of(point)) / count
    };
    let axes = columns.len();
    let center: Vec<f64> = (0..axes).map(|axis| mean(&|point| point[axis])).collect();
    let covariance = Array2::from_shape_fn((axes, axes), |(row, column)| {
        let (row, column) = (row.max(column), row.min(column));
        mean(&|point| (point[row] - center[row]) * (point[column] - center[column]))
    });
    let (eigenvalues, _) = covariance
        .eigh(faer::Side::Lower)
        .expect("finite covariance must have a symmetric eigendecomposition");
    let length = (12.0 * eigenvalues[axes - 1]).sqrt();
    (length > 0.0 && length.is_finite()).then_some(length)
}

/// The spacing of `count` points along a cloud of this extent, one where it has none.
fn spacing(extent: Option<f64>, count: usize) -> f64 {
    extent.map_or(1.0, |extent| extent / (count.max(1) as f64).sqrt())
}

/// Where the search of a Matérn range starts: the spacing of the rows, or of the centers if there
/// are more of them.
///
/// From a range as long as the data the high frequencies are out of reach (gam#1629). And a range
/// that doesn't follow the number of centers makes neighbours equal once there are many, so that
/// more centers give no more functions (#1731).
pub fn auto_initial_length_scale_for_centers(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    num_centers: usize,
) -> f64 {
    spacing(longest_direction(data, feature_cols), data.nrows().max(num_centers))
}

/// The other start of a Matérn range, for long ranges: the spacing of the centers alone.
pub fn matern_low_rank_center_resolution_length_scale(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    num_centers: usize,
) -> Option<f64> {
    let extent = longest_direction(data, feature_cols).filter(|_| num_centers > 0)?;
    Some(spacing(Some(extent), num_centers))
}

/// Give an automatic length scale its start, also one inside a `by=`. One that has a value keeps
/// it.
pub(crate) fn auto_init_length_scale_in_basis(
    data: ArrayView2<'_, f64>,
    basis: &mut SmoothBasisSpec,
) {
    let search_from = |columns: &[usize], centers: &CenterStrategy, scale: &mut MaternLengthScale| {
        if scale.resolved().is_none() {
            scale.resolve_auto_once(match center_strategy_num_centers(centers) {
                Some(count) => auto_initial_length_scale_for_centers(data, columns, count),
                None => spacing(widest_axis(data, columns), data.nrows()),
            });
        }
    };
    match basis {
        SmoothBasisSpec::Matern { feature_cols, spec, .. } => {
            search_from(feature_cols, &spec.center_strategy, &mut spec.length_scale);
        }
        // Without a length scale a Duchon spline has none to search (gam#3020).
        SmoothBasisSpec::Duchon { feature_cols, spec, .. } => {
            if let Some(scale) = &mut spec.length_scale {
                search_from(feature_cols, &spec.center_strategy, scale);
            }
        }
        // Zero stands for a length scale that nobody gave. A thin plate has no range to search.
        // Its length scale only sets the unit of the kernel, and at the spacing of the centers
        // neighbours have values of order one. At that of the rows the matrix of the centers is
        // nearly diagonal, and the bending penalty a badly scaled ridge.
        SmoothBasisSpec::ThinPlate { feature_cols, spec, .. } => {
            if spec.length_scale == 0.0 {
                let count = center_strategy_num_centers(&spec.center_strategy);
                spec.length_scale =
                    spacing(widest_axis(data, feature_cols), count.unwrap_or(data.nrows()));
            }
        }
        SmoothBasisSpec::ByVariable { inner, .. } => auto_init_length_scale_in_basis(data, inner),
        SmoothBasisSpec::BSpline1D { .. }
        | SmoothBasisSpec::FactorSmooth { .. }
        | SmoothBasisSpec::Sphere { .. }
        | SmoothBasisSpec::ConstantCurvature { .. }
        | SmoothBasisSpec::Pca { .. }
        | SmoothBasisSpec::TensorBSpline { .. } => {}
    }
}

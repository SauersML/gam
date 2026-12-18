//! `curv(x, z)`: a kernel smooth on a space of constant curvature `κ`, which is estimated.
//!
//! The columns are coordinates in the stereographic chart of
//! [`gam_geometry::constant_curvature::ConstantCurvature`]. One chart holds the spheres (`κ > 0`),
//! the flat space and the hyperbolic spaces (`κ < 0`), and all of this is smooth in `κ` through 0.
//!
//! The kernel is `k(x, y) = ℓ·(exp(−d_κ(x, y)/ℓ) − 1)` with the geodesic distance `d_κ`, which is
//! `2‖x − y‖` at `κ = 0`. `−d_κ` is conditionally positive definite on all three kinds of space
//! (Schoenberg 1942, Faraut and Harzallah 1974), so with coefficients that sum to zero the kernel
//! is positive definite at every `κ` and `ℓ`. The design is `K z` at the rows and the penalty
//! `zᵀK z` at the centers, with one `z` for the sum to zero.
//!
//! `K z` is the same with and without the `−1`, and `λ` takes up the factor `ℓ`. The kernel is
//! written like this because of large ranges (#2747). There `exp(−d/ℓ)` is close to 1 and all it
//! says is in its difference to 1, of which a subtraction leaves `log₁₀(ℓ/d)` digits fewer: at the
//! top of the ranges the REML criterion was off by 79. `λ̂` had to follow `ℓ` over eleven decades
//! as well. With `expm1` nothing is lost, and as `ℓ → ∞` the kernel becomes `−d_κ`, one more
//! member of the family.
//!
//! The range is estimated beside the curvature, as `η = ln ℓ`. To first order
//! `d_κ = d_0·(1 + κ·a)`, and the mean of `a` over the pairs does what a change of `ℓ` does. With a
//! fixed `ℓ` the estimate of `κ` is therefore mostly a correction of `ℓ`: flat data gave a
//! confident `κ̂ = ±0.94`, and with both estimated `κ̂` was within 0.19 in all of nine cases.
//!
//! Neither the centers nor `z` depend on `κ` or `ℓ`, so the derivatives of design and penalty are
//! those of the kernel.

use ndarray::{Array2, Array3, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use gam_geometry::RiemannianManifold;
use gam_geometry::constant_curvature::{ConstantCurvature, distance_kappa_jet};
use gam_linalg::faer_ndarray::rrqr_nullspace_basis;
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix, symmetrize};
use gam_problem::{Gauge, PsiDerivative, PsiDerivativeMatrices};

use super::{
    BasisBuildResult, BasisError, BasisPsiDerivatives, CenterStrategy,
    ConstructiveQuadratic, DesignPsiDerivatives, PenaltyCandidate, PenaltySource,
    filter_penalty_candidates, realized_center_strategy, select_centers_by_strategy,
};

/// The coefficients of a constant-curvature smooth.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub enum ConstantCurvatureIdentifiability {
    /// One for each center, with the sum zero. The collection then takes the columns of other
    /// terms out of the smooth.
    #[default]
    CenterSumToZero,
    /// The transform that came of it in a fit, one row per center. A prediction uses it again
    /// (#532).
    FrozenTransform { transform: Array2<f64> },
}

crate::basis::frozen_chart!(ConstantCurvatureIdentifiability);

/// Constant-curvature smooth configuration (`curv(x, z, kappa = …)`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstantCurvatureBasisSpec {
    /// The centers, chosen in the coordinates of the chart whatever `κ` is.
    pub center_strategy: CenterStrategy,
    /// The curvature `κ`, or where its estimation begins.
    pub kappa: f64,
    /// `kappa=` was given, so it is not estimated (#2152).
    pub kappa_fixed: bool,
    /// The range `ℓ`, or where its estimation begins. `0.0` asks for
    /// [`realized_constant_curvature_length_scale`]'s own.
    pub length_scale: f64,
    /// `length_scale=` was given, so it is not estimated. A fit writes its range into
    /// `length_scale` and leaves this `false`, so that the next fit estimates it again.
    pub length_scale_fixed: bool,
    pub identifiability: ConstantCurvatureIdentifiability,
}

impl Default for ConstantCurvatureBasisSpec {
    fn default() -> Self {
        Self {
            center_strategy: CenterStrategy::FarthestPoint { num_centers: 50 },
            kappa: 0.0,
            kappa_fixed: false,
            length_scale: 0.0,
            length_scale_fixed: false,
            identifiability: ConstantCurvatureIdentifiability::CenterSumToZero,
        }
    }
}

/// Check that every row of `points` is finite and inside the chart, where `1 + κ‖x‖² > 0`. That is
/// the ball `‖x‖ < 1/√(−κ)` for `κ < 0` and everything for `κ ≥ 0`. Two points can still be
/// opposite each other on a sphere, at `κ‖x‖‖c‖ = 1`. The distance refuses such a pair, and
/// [`constant_curvature_kappa_bounds`](crate::smooth::constant_curvature_kappa_bounds) keeps the
/// search away from it.
fn validate_chart_points(
    points: ArrayView2<'_, f64>,
    kappa: f64,
    what: &str,
) -> Result<(), BasisError> {
    for (row, point) in points.outer_iter().enumerate() {
        let squared = point.iter().map(|value| value * value).sum::<f64>();
        if !squared.is_finite() {
            crate::bail_invalid_basis!("curv(): {what} {row} has a coordinate that is not finite");
        }
        if 1.0 + kappa * squared <= 0.0 {
            crate::bail_invalid_basis!(
                "curv(): {what} {row} is {} from the origin, and with kappa={kappa} the space ends \
                 at {}; scale the columns down or take a kappa closer to 0",
                squared.sqrt(),
                1.0 / (-kappa).sqrt()
            );
        }
    }
    Ok(())
}

/// The kernel at a distance.
#[inline]
fn kernel(distance: f64, length_scale: f64) -> f64 {
    length_scale * (-distance / length_scale).exp_m1()
}

/// Its derivatives in `κ`, `η`, twice `κ`, `κ` and `η`, and twice `η`, from the distance and the
/// two derivatives of it in `κ`.
#[inline]
fn kernel_derivatives((d, d1, d2): (f64, f64, f64), length_scale: f64) -> [f64; 5] {
    let q = d / length_scale;
    let decay = (-q).exp();
    // `e^{−q}(1 + q) − 1` and `e^{−q}(1 + q + q²) − 1`. Both begin with `q²`, so the sums of
    // terms of the size 1 have few digits for a small `q`, that is for a large range.
    let [once, twice] = if q >= 0.5 {
        [decay * (1.0 + q) - 1.0, decay * (1.0 + q + q * q) - 1.0]
    } else {
        [-exponential_tail(q, 1), exponential_tail(q, 2)]
    };
    [
        -d1 * decay,
        length_scale * once,
        decay * (d1 * d1 / length_scale - d2),
        -d1 * q * decay,
        length_scale * twice,
    ]
}

/// `Σ_{m≥2} (m−1)^power (−q)^m / m!` for `q < 1/2`, where 20 terms have all digits.
fn exponential_tail(q: f64, power: i32) -> f64 {
    let (mut term, mut factorial, mut sign, mut sum) = (q * q, 2.0, 1.0, 0.0);
    for m in 2..=20 {
        if m > 2 {
            term *= q;
            factorial *= f64::from(m);
            sign = -sign;
        }
        sum += sign * f64::from(m - 1).powi(power) * term / factorial;
    }
    sum
}

/// `entry` for every row of `data` and every center: `(rows, centers, N)`.
fn over_pairs<const N: usize, E: std::fmt::Display>(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    kappa: f64,
    entry: impl Fn(&ConstantCurvature, ArrayView1<'_, f64>, ArrayView1<'_, f64>) -> Result<[f64; N], E>
    + Sync,
) -> Result<Array3<f64>, BasisError> {
    let manifold = ConstantCurvature::new(data.ncols(), kappa);
    let mut out = Array3::<f64>::zeros((data.nrows(), centers.nrows(), N));
    out.axis_iter_mut(Axis(0)).into_par_iter().enumerate().try_for_each(|(row, mut out)| {
        for (column, center) in centers.outer_iter().enumerate() {
            let values = entry(&manifold, data.row(row), center).map_err(|error| {
                BasisError::InvalidInput(format!(
                    "curv(): no distance between row {row} and center {column}: {error}"
                ))
            })?;
            for (part, value) in values.into_iter().enumerate() {
                out[[column, part]] = value;
            }
        }
        Ok::<(), BasisError>(())
    })?;
    Ok(out)
}

/// The kernel between the rows of `data` and the centers.
pub fn constant_curvature_kernel_matrix(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    kappa: f64,
    length_scale: f64,
) -> Result<Array2<f64>, BasisError> {
    if data.ncols() != centers.ncols() {
        crate::bail_dim_basis!(
            "curv(): the rows have {} coordinates and the centers {}",
            data.ncols(),
            centers.ncols()
        );
    }
    if !(length_scale.is_finite() && length_scale > 0.0) {
        crate::bail_invalid_basis!("curv(): length_scale is positive, not {length_scale}");
    }
    validate_chart_points(data, kappa, "row")?;
    validate_chart_points(centers, kappa, "center")?;
    let values = over_pairs(data, centers, kappa, |manifold, x, center| {
        manifold.distance(x, center).map(|distance| [kernel(distance, length_scale)])
    })?;
    Ok(values.index_axis_move(Axis(2), 0))
}

/// The distance in the chart at `κ = 0`.
fn flat_distance(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    2.0 * a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt()
}

/// The range `spec_length_scale`, or for `0.0` the median distance between the centers. It doesn't
/// depend on `κ`, and neither do the bounds of the search.
pub fn realized_constant_curvature_length_scale(
    centers: ArrayView2<'_, f64>,
    spec_length_scale: f64,
) -> Result<f64, BasisError> {
    if spec_length_scale.is_finite() && spec_length_scale > 0.0 {
        return Ok(spec_length_scale);
    }
    if spec_length_scale != 0.0 {
        crate::bail_invalid_basis!(
            "curv(): length_scale is positive, or 0 for one from the data, not {spec_length_scale}"
        );
    }
    let count = centers.nrows();
    if count < 2 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: count });
    }
    let mut distances: Vec<f64> = (0..count)
        .flat_map(|i| (i + 1..count).map(move |j| flat_distance(centers.row(i), centers.row(j))))
        .collect();
    distances.sort_by(f64::total_cmp);
    let median = distances[distances.len() / 2];
    if !(median.is_finite() && median > 0.0) {
        crate::bail_invalid_basis!(
            "curv(): more than half of the distances between the centers are 0, so there is no \
             length_scale in them; give length_scale= or fewer centers"
        );
    }
    Ok(median)
}

/// The smallest and the largest distance at `κ = 0` between a row or a center and a center. Two
/// points at one place have none.
pub fn constant_curvature_evaluated_scale_span(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
) -> Result<(f64, f64), BasisError> {
    if data.ncols() != centers.ncols() {
        crate::bail_dim_basis!(
            "curv(): the rows have {} coordinates and the centers {}",
            data.ncols(),
            centers.ncols()
        );
    }
    let (mut least, mut largest) = (f64::INFINITY, 0.0_f64);
    for point in data.outer_iter().chain(centers.outer_iter()) {
        for center in centers.outer_iter() {
            let distance = flat_distance(point, center);
            if distance.is_finite() && distance > 0.0 {
                least = least.min(distance);
                largest = largest.max(distance);
            }
        }
    }
    if largest == 0.0 {
        crate::bail_invalid_basis!("curv(): all rows and centers are at one place");
    }
    Ok((least, largest))
}

/// The ranges among which `ℓ` is estimated, eight decades of them. The criterion has its minimum
/// inside, often beyond every distance in the data, so these are only the ends of what can be
/// computed (#2747).
///
/// - Below, `XᵀX` has entries down to `e^{−2d/ℓ}`, and a Cholesky factorization resolves them while
///   they are above `ε`.
/// - Above, the kernel differs from its limit `−d` by `d/(2ℓ)` of itself. Where that is `√ε` for the
///   largest distance, a larger range is no other model.
pub fn constant_curvature_length_scale_bounds(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
) -> Result<(f64, f64), BasisError> {
    let (_, largest) = constant_curvature_evaluated_scale_span(data, centers)?;
    Ok((largest / (0.5 * -f64::EPSILON.ln()), largest / (2.0 * f64::EPSILON.sqrt())))
}

/// What the design, the penalty and their derivatives have in common.
struct Realized {
    centers: Array2<f64>,
    length_scale: f64,
    transform: Array2<f64>,
    gauge: Gauge,
}

impl Realized {
    fn new(
        data: ArrayView2<'_, f64>,
        spec: &ConstantCurvatureBasisSpec,
    ) -> Result<Self, BasisError> {
        if data.ncols() == 0 {
            crate::bail_invalid_basis!("curv() needs at least one column");
        }
        if !spec.kappa.is_finite() {
            crate::bail_invalid_basis!("curv(): kappa is a finite number, not {}", spec.kappa);
        }
        validate_chart_points(data, spec.kappa, "row")?;
        let centers = constant_curvature_realized_centers(data, spec)?;
        validate_chart_points(centers.view(), spec.kappa, "center")?;
        let length_scale =
            realized_constant_curvature_length_scale(centers.view(), spec.length_scale)?;
        let transform = match &spec.identifiability {
            ConstantCurvatureIdentifiability::FrozenTransform { transform } => {
                if transform.nrows() != centers.nrows() {
                    crate::bail_dim_basis!(
                        "curv(): the saved transform has {} rows for {} centers",
                        transform.nrows(),
                        centers.nrows()
                    );
                }
                transform.clone()
            }
            ConstantCurvatureIdentifiability::CenterSumToZero => {
                let count = centers.nrows();
                let constant = Array2::from_elem((count, 1), 1.0 / (count as f64).sqrt());
                rrqr_nullspace_basis(&constant).map_err(BasisError::LinalgError)?.0
            }
        };
        let gauge = Gauge::from_block_transforms(&[transform.clone()]);
        Ok(Self { centers, length_scale, transform, gauge })
    }

    /// `zᵀKz` for a `K` at the centers. Only this has to be positive definite: the kernel itself is
    /// negative.
    fn penalty(&self, at_centers: &Array2<f64>) -> Array2<f64> {
        symmetrize(&self.gauge.restrict_penalty(at_centers))
    }
}

/// The smooth of constant curvature that `spec` describes, at the rows of `data`.
pub fn build_constant_curvature_basis(
    data: ArrayView2<'_, f64>,
    spec: &ConstantCurvatureBasisSpec,
) -> Result<BasisBuildResult<ConstantCurvatureBasisSpec>, BasisError> {
    let realized = Realized::new(data, spec)?;
    let (centers, length_scale) = (realized.centers.view(), realized.length_scale);
    let at_centers = constant_curvature_kernel_matrix(centers, centers, spec.kappa, length_scale)?;
    let penalty = ConstructiveQuadratic::try_from_dense_psd(
        realized.penalty(&at_centers),
        "constant-curvature restricted RKHS penalty",
    )?;
    let at_rows = constant_curvature_kernel_matrix(data, centers, spec.kappa, length_scale)?;
    let design = realized.gauge.restrict_design(&at_rows);
    // The penalty keeps its own size. Its eigenvalues are the squared norms of the functions, over
    // many orders of magnitude, and a division by its norm made the fit smooth away a function as
    // simple as one harmonic on the sphere.
    //
    // No function is without a penalty here, so there is no second one. One that doesn't depend on
    // `κ` would take over the fit at any curvature and drive `κ̂` to the edge of the chart (#1464).
    let filtered = filter_penalty_candidates(vec![PenaltyCandidate {
        matrix: penalty,
        source: PenaltySource::Primary,
        normalization_scale: 1.0,
    }])?;
    Ok(BasisBuildResult {
        design: DesignMatrix::Dense(DenseDesignMatrix::from(design)),
        affine_offset: None,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        spec: ConstantCurvatureBasisSpec {
            center_strategy: CenterStrategy::UserProvided(realized.centers),
            length_scale,
            identifiability: ConstantCurvatureIdentifiability::FrozenTransform {
                transform: realized.transform,
            },
            ..spec.clone()
        },
    })
}

/// The largest squared distance from the origin among the points a constant-curvature kernel
/// evaluates: the rows, and the centers that `strategy` places on them. Centers are rows or means
/// of rows, except given ones, which may be anywhere (gam#2716), and those of a grid over the
/// rows' bounding box, which has a corner up to `√d` times as far out as any row. A value that is
/// not finite is left out here; the basis refuses it by name.
pub(crate) fn constant_curvature_chart_radius2(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    strategy: &CenterStrategy,
) -> f64 {
    let squared = |value: Option<&f64>| {
        value.filter(|value| value.is_finite()).map_or(0.0, |value| value * value)
    };
    let farthest_row = data
        .outer_iter()
        .map(|row| feature_cols.iter().map(|&column| squared(row.get(column))).sum::<f64>())
        .fold(0.0, f64::max);
    let farthest_center = match realized_center_strategy(strategy) {
        CenterStrategy::UserProvided(centers) => centers
            .outer_iter()
            .map(|center| center.iter().map(|value| squared(Some(value))).sum::<f64>())
            .fold(0.0, f64::max),
        CenterStrategy::UniformGrid { .. } => feature_cols
            .iter()
            .map(|&column| {
                data.outer_iter().map(|row| squared(row.get(column))).fold(0.0, f64::max)
            })
            .sum(),
        CenterStrategy::Auto(_)
        | CenterStrategy::DuchonSpectral { .. }
        | CenterStrategy::EqualMass { .. }
        | CenterStrategy::EqualMassCovarRepresentative { .. }
        | CenterStrategy::FarthestPoint { .. } => 0.0,
    };
    f64::max(farthest_row, farthest_center)
}

/// The centers of the smooth. The one closest to the origin is moved there, unless they were given:
/// the sign of the curvature shows first in the distances from the origin, and centers far from it
/// all around would leave it to interpolation.
pub fn constant_curvature_realized_centers(
    data: ArrayView2<'_, f64>,
    spec: &ConstantCurvatureBasisSpec,
) -> Result<Array2<f64>, BasisError> {
    let mut centers = select_centers_by_strategy(data, &spec.center_strategy)?;
    if centers.nrows() < 2 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: centers.nrows() });
    }
    let given = realized_center_strategy(&spec.center_strategy);
    if !matches!(given, CenterStrategy::UserProvided(_)) {
        let squared: Vec<f64> = centers.outer_iter().map(|center| center.dot(&center)).collect();
        let closest = (0..squared.len()).min_by(|&a, &b| squared[a].total_cmp(&squared[b]));
        if let Some(closest) = closest {
            centers.row_mut(closest).fill(0.0);
        }
    }
    Ok(centers)
}

/// Derivatives of the design and the penalty of [`build_constant_curvature_basis`] in the
/// curvature `κ` itself, which can be 0 and negative, and in `η = ln ℓ`.
#[derive(Clone, Debug)]
pub struct ConstantCurvaturePsiJets {
    pub design_kappa: Array2<f64>,
    pub design_eta: Array2<f64>,
    pub design_kappa2: Array2<f64>,
    pub design_kappa_eta: Array2<f64>,
    pub design_eta2: Array2<f64>,
    pub penalty_kappa: Array2<f64>,
    pub penalty_eta: Array2<f64>,
    pub penalty_kappa2: Array2<f64>,
    pub penalty_kappa_eta: Array2<f64>,
    pub penalty_eta2: Array2<f64>,
}

pub fn build_constant_curvature_basis_psi_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &ConstantCurvatureBasisSpec,
) -> Result<ConstantCurvaturePsiJets, BasisError> {
    let realized = Realized::new(data, spec)?;
    let derivatives = |points: ArrayView2<'_, f64>| {
        over_pairs(points, realized.centers.view(), spec.kappa, |manifold, x, center| {
            distance_kappa_jet(manifold, x, center)
                .map(|distance| kernel_derivatives(distance, realized.length_scale))
        })
    };
    let (at_rows, at_centers) = (derivatives(data)?, derivatives(realized.centers.view())?);
    let design = |part: usize| {
        realized.gauge.restrict_design(&at_rows.index_axis(Axis(2), part).to_owned())
    };
    let penalty = |part: usize| realized.penalty(&at_centers.index_axis(Axis(2), part).to_owned());
    Ok(ConstantCurvaturePsiJets {
        design_kappa: design(0),
        design_eta: design(1),
        design_kappa2: design(2),
        design_kappa_eta: design(3),
        design_eta2: design(4),
        penalty_kappa: penalty(0),
        penalty_eta: penalty(1),
        penalty_kappa2: penalty(2),
        penalty_kappa_eta: penalty(3),
        penalty_eta2: penalty(4),
    })
}

/// The derivatives in `κ` alone, in the form that all spatial smooths have.
pub fn build_constant_curvature_basis_kappa_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &ConstantCurvatureBasisSpec,
) -> Result<BasisPsiDerivatives, BasisError> {
    let jets = build_constant_curvature_basis_psi_derivatives(data, spec)?;
    let (rows, columns) = jets.design_kappa.dim();
    let matrices = [
        (PsiDerivative::First(0), jets.design_kappa),
        (PsiDerivative::Second(0, 0), jets.design_kappa2),
    ];
    let matrices = PsiDerivativeMatrices::new(rows, columns, matrices)?;
    Ok(BasisPsiDerivatives {
        design: DesignPsiDerivatives::Matrices(matrices),
        penalties: vec![
            [jets.penalty_kappa, jets.penalty_kappa2].map(|penalty| vec![penalty.into()]),
        ],
        mixed_penalties: None,
    })
}

#[cfg(test)]
mod tests;

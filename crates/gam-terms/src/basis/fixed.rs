//! A basis with its knots or centers in place, outside a fit.
//!
//! A row of a design depends on its own point alone, so the design, its derivatives and the
//! penalty describe one function whatever points they are asked at.

use super::*;
use gam_linalg::matrix::dense_rowwise_kronecker;

pub enum FixedBasis {
    BSpline {
        knots: Array1<f64>,
        degree: usize,
        penalty_order: usize,
    },
    /// Splines on a circle, with evenly spaced knots.
    ClosedBSpline {
        /// Where the circle starts and ends.
        domain: (f64, f64),
        functions: usize,
        degree: usize,
        penalty_order: usize,
    },
    /// A cubic spline given by its values at the knots.
    CubicRegression(CubicRegressionBasis),
    /// The products of one function of each axis; the function of the last axis varies fastest.
    Tensor(Vec<FixedBasis>),
    Duchon(FixedDuchonBasis),
    /// One kernel function per center.
    Matern {
        centers: Array2<f64>,
        nu: MaternNu,
        length_scale: f64,
    },
    /// Functions of a latitude and a longitude. The centers of `spec` are given ones.
    Sphere {
        spec: SphericalSplineBasisSpec,
        functions: usize,
    },
}

impl FixedBasis {
    pub fn bspline(
        knots: Array1<f64>,
        degree: usize,
        penalty_order: usize,
    ) -> Result<Self, BasisError> {
        validate_knots_for_degree(knots.view(), degree)?;
        Ok(Self::BSpline {
            knots,
            degree,
            penalty_order,
        })
    }

    pub fn closed_bspline(
        domain: (f64, f64),
        functions: usize,
        degree: usize,
        penalty_order: usize,
    ) -> Result<Self, BasisError> {
        let (start, end) = domain;
        if !(start.is_finite() && end.is_finite() && start < end) {
            crate::bail_invalid_basis!(
                "a closed spline needs a positive period, got the circle from {start} to {end}"
            );
        }
        if functions <= degree {
            crate::bail_invalid_basis!(
                "a closed spline of degree {degree} needs at least {} knots, got {functions}",
                degree + 1
            );
        }
        Ok(Self::ClosedBSpline {
            domain,
            functions,
            degree,
            penalty_order,
        })
    }

    pub fn matern(
        centers: Array2<f64>,
        nu: MaternNu,
        length_scale: f64,
    ) -> Result<Self, BasisError> {
        if !(length_scale.is_finite() && length_scale > 0.0) {
            crate::bail_invalid_basis!("length_scale must be a positive number, got {length_scale}");
        }
        if centers.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("the centers must be finite numbers");
        }
        Ok(Self::Matern {
            centers,
            nu,
            length_scale,
        })
    }

    pub fn sphere(spec: SphericalSplineBasisSpec) -> Result<Self, BasisError> {
        // Given centers or a given degree have the same functions at every point.
        let anywhere = Array2::<f64>::zeros((1, 2));
        let functions = spherical_spline_partials(anywhere.view(), &spec, 0)?.len_of(Axis(1));
        Ok(Self::Sphere { spec, functions })
    }

    /// How many coordinates a point has.
    pub fn dim(&self) -> usize {
        match self {
            Self::BSpline { .. } | Self::ClosedBSpline { .. } | Self::CubicRegression(_) => 1,
            Self::Tensor(margins) => margins.len(),
            Self::Duchon(basis) => basis.dim(),
            Self::Matern { centers, .. } => centers.ncols(),
            Self::Sphere { .. } => 2,
        }
    }

    /// How many columns the design has.
    pub fn columns(&self) -> usize {
        match self {
            Self::BSpline { knots, degree, .. } => knots.len() - degree - 1,
            Self::ClosedBSpline { functions, .. } | Self::Sphere { functions, .. } => *functions,
            Self::CubicRegression(basis) => basis.knots.len(),
            Self::Tensor(margins) => margins.iter().map(Self::columns).product(),
            Self::Duchon(basis) => basis.columns(),
            Self::Matern { centers, .. } => centers.nrows(),
        }
    }

    /// Whether the design has a derivative at every point. A straight piece ends in a kink, and a
    /// kernel can have a cone point or a pole at its center.
    pub fn is_differentiable(&self) -> bool {
        match self {
            Self::BSpline { degree, .. } | Self::ClosedBSpline { degree, .. } => *degree > 1,
            Self::CubicRegression(_) => true,
            Self::Tensor(margins) => margins.iter().all(Self::is_differentiable),
            Self::Duchon(basis) => basis.is_differentiable(),
            Self::Matern { nu, .. } => !matches!(nu, MaternNu::Half),
            Self::Sphere { spec, .. } => {
                spec.method == SphereMethod::Harmonic || spec.penalty_order > 1
            }
        }
    }

    /// The matrix `S` for which `βᵀSβ` is the roughness of the function with the coefficients `β`.
    pub fn penalty(&self) -> Result<Array2<f64>, BasisError> {
        match self {
            Self::BSpline {
                knots,
                degree,
                penalty_order,
            } => bspline_derivative_penalty_matrix(knots.view(), *degree, *penalty_order),
            Self::ClosedBSpline {
                domain,
                functions,
                degree,
                penalty_order,
            } => cyclic_bspline_derivative_penalty_matrix(
                *degree,
                *functions,
                domain.1 - domain.0,
                *penalty_order,
            ),
            Self::CubicRegression(basis) => basis.penalty(),
            Self::Tensor(_) => crate::bail_invalid_basis!(
                "a tensor product has one penalty for each axis; take the penalty of a margin"
            ),
            Self::Duchon(basis) => basis.penalty(),
            Self::Matern { centers, .. } => {
                Ok(self.partials(centers.view(), 0)?.index_axis_move(Axis(2), 0))
            }
            Self::Sphere { spec, .. } => {
                let anywhere = Array2::<f64>::zeros((1, 2));
                let built = build_spherical_spline_basis(anywhere.view(), spec)?;
                let roughness = built
                    .active_penalties
                    .into_iter()
                    .find(|penalty| matches!(penalty.info.source, PenaltySource::Primary))
                    .ok_or_else(|| {
                        BasisError::InvalidInput("this sphere basis has no roughness".to_string())
                    })?;
                Ok(roughness.matrix * roughness.info.normalization_scale)
            }
        }
    }

    /// The partial derivatives of one `order` (0, 1 or 2) at the rows of `points`,
    /// `(rows, columns, dim^order)`. The base-`dim` digits of the last index are the axes.
    pub fn partials(
        &self,
        points: ArrayView2<'_, f64>,
        order: usize,
    ) -> Result<Array3<f64>, BasisError> {
        if points.ncols() != self.dim() {
            crate::bail_dim_basis!(
                "this basis takes {} coordinates, got {}",
                self.dim(),
                points.ncols()
            );
        }
        if order > 2 {
            crate::bail_invalid_basis!("a basis has derivatives up to the second, not {order}");
        }
        match self {
            Self::BSpline { knots, degree, .. } => {
                let options = match order {
                    0 => BasisOptions::value(),
                    1 => BasisOptions::first_derivative(),
                    _ => BasisOptions::second_derivative(),
                };
                let source = KnotSource::Provided(knots.view());
                let (design, _) = create_basis::<Dense>(points.column(0), source, *degree, options)?;
                Ok(std::sync::Arc::unwrap_or_clone(design).insert_axis(Axis(2)))
            }
            Self::ClosedBSpline {
                domain: (start, end),
                functions,
                degree,
                ..
            } => {
                if order > *degree {
                    crate::bail_invalid_basis!(
                        "a closed spline of degree {degree} has no derivative of order {order}"
                    );
                }
                let points = points.column(0);
                if points.iter().any(|x| !x.is_finite()) {
                    crate::bail_invalid_basis!("the points of a closed spline must be finite");
                }
                let rows =
                    PeriodicBsplineRows::new(*start, end - start, *degree, *functions, order)?;
                Ok(rows.dense(points).insert_axis(Axis(2)))
            }
            Self::CubicRegression(basis) => {
                Ok(basis.partials(points.column(0), order)?.insert_axis(Axis(2)))
            }
            Self::Tensor(margins) => {
                let dim = margins.len();
                let mut parts = Vec::with_capacity(dim);
                for (axis, margin) in margins.iter().enumerate() {
                    let point = points.slice(s![.., axis..axis + 1]);
                    let orders = (0..=order).map(|order| {
                        Ok(margin.partials(point, order)?.index_axis_move(Axis(2), 0))
                    });
                    parts.push(orders.collect::<Result<Vec<_>, BasisError>>()?);
                }
                let count = dim.pow(order as u32);
                let mut out = Array3::zeros((points.nrows(), self.columns(), count));
                for (index, mut partial) in out.axis_iter_mut(Axis(2)).enumerate() {
                    let mut orders = vec![0; dim];
                    for place in 0..order {
                        orders[index / dim.pow(place as u32) % dim] += 1;
                    }
                    let mut product = Array2::<f64>::ones((points.nrows(), 1));
                    for (part, &order) in parts.iter().zip(&orders) {
                        product = dense_rowwise_kronecker(product.view(), part[order].view());
                    }
                    partial.assign(&product);
                }
                Ok(out)
            }
            Self::Duchon(basis) => basis.partials(points, order),
            Self::Matern {
                centers,
                nu,
                length_scale,
            } => matern_partials(points, centers.view(), *length_scale, *nu, order),
            Self::Sphere { spec, .. } => spherical_spline_partials(points, spec, order),
        }
    }
}

/// The Matérn kernel between the points and the centers, or its partial derivatives of one `order`,
/// as [`FixedBasis::partials`] lays them out.
///
/// A fit drops centers that its data cannot tell apart. Here every center has a column, so a row
/// never depends on the other points.
fn matern_partials(
    points: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    order: usize,
) -> Result<Array3<f64>, BasisError> {
    let dim = centers.ncols();
    let mut out = Array3::zeros((points.nrows(), centers.nrows(), dim.pow(order as u32)));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(points.axis_iter(Axis(0)))
        .try_for_each(|(mut row, point)| -> Result<(), BasisError> {
            for (mut partials, center) in row.outer_iter_mut().zip(centers.rows()) {
                let away = &point - &center;
                let r2 = away.iter().map(|gap| gap * gap).sum::<f64>();
                let r = r2.sqrt();
                if order == 0 {
                    partials[0] = matern_kernel_from_distance(r, length_scale, nu)?;
                    continue;
                }
                let at_center = r <= 0.0;
                if order == 1 && at_center {
                    // The top of a peak.
                    continue;
                }
                let (_, slope, bend, ratio) =
                    matern_kernel_radial_tripletwith_safe_ratio(r, length_scale, nu)?;
                let ratio = if at_center { ratio } else { slope / r };
                for (index, partial) in partials.iter_mut().enumerate() {
                    if order == 1 {
                        *partial = ratio * away[index];
                        continue;
                    }
                    let (a, b) = (away[index / dim], away[index % dim]);
                    if !at_center {
                        *partial = bend * (a / r) * (b / r) - ratio * a * b * (1.0 / r2);
                    }
                    if index / dim == index % dim {
                        *partial += ratio;
                    }
                }
            }
            Ok(())
        })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scattered(rows: usize, dim: usize, phase: f64) -> Array2<f64> {
        Array2::from_shape_fn((rows, dim), |(i, a)| {
            0.5 + 0.4 * (((i * dim + a + 1) as f64) * 2.317 + phase).sin()
        })
    }

    fn sphere(degree: Option<usize>) -> FixedBasis {
        FixedBasis::sphere(SphericalSplineBasisSpec {
            center_strategy: CenterStrategy::UserProvided(scattered(7, 2, 0.6) * 2.0 - 1.0),
            penalty_order: 3,
            double_penalty: false,
            radians: true,
            method: match degree {
                Some(_) => SphereMethod::Harmonic,
                None => SphereMethod::Wahba,
            },
            max_degree: degree,
            wahba_kernel: SphereWahbaKernel::Sobolev,
            identifiability: SphericalSplineIdentifiability::CenterSumToZero,
            adaptive_degree: false,
        })
        .expect("a sphere basis")
    }

    fn matern(nu: MaternNu) -> FixedBasis {
        FixedBasis::matern(scattered(6, 2, 0.2), nu, 0.8).expect("a Matérn basis")
    }

    fn bases() -> Vec<FixedBasis> {
        let open = |degree: usize| {
            let mut knots = vec![0.0; degree + 1];
            knots.extend([0.3, 0.6]);
            knots.extend(vec![1.0; degree + 1]);
            FixedBasis::bspline(Array1::from(knots), degree, 2).expect("an open spline")
        };
        let closed =
            || FixedBasis::closed_bspline((-0.1, 1.4), 6, 3, 2).expect("a closed spline");
        // The points reach beyond these knots.
        let values = || {
            CubicRegressionBasis::new(Array1::from(vec![0.2, 0.35, 0.6, 0.75]))
                .map(FixedBasis::CubicRegression)
                .expect("a cubic regression spline")
        };
        let line = |dim: usize| vec![None; dim];
        // Every kernel of the constructor: (centers, m, periods, length_scale, power).
        let duchons = [
            (6, 1, line(1), None, None),
            (9, 2, line(1), None, None),
            (9, 3, line(1), None, None),
            (9, 2, line(2), None, None),
            (12, 3, line(2), None, None),
            (12, 2, line(4), None, None),
            (12, 2, line(5), None, None),
            (12, 2, line(2), None, Some(0.0)),
            (12, 2, line(2), Some(0.7), None),
            (8, 2, vec![Some(1.2)], None, None),
            (9, 2, vec![Some(1.2), None], None, None),
            (9, 2, vec![Some(1.2), Some(1.5)], None, None),
        ]
        .map(|(count, m, periods, length_scale, power)| {
            let centers = scattered(count, periods.len(), 0.0);
            FixedDuchonBasis::new(centers.view(), m, &periods, length_scale, power)
                .map(FixedBasis::Duchon)
                .expect("a Duchon spline")
        });
        let mut bases = vec![
            open(3),
            closed(),
            values(),
            FixedBasis::Tensor(vec![open(2), closed(), values()]),
            matern(MaternNu::Half),
            matern(MaternNu::ThreeHalves),
            matern(MaternNu::FiveHalves),
            matern(MaternNu::SevenHalves),
            matern(MaternNu::NineHalves),
            sphere(None),
            sphere(Some(3)),
        ];
        bases.extend(duchons);
        bases
    }

    #[test]
    fn each_order_is_the_central_difference_of_the_one_below() {
        for (index, basis) in bases().iter().enumerate() {
            let dim = basis.dim();
            let points = scattered(5, dim, 1.0);
            let h = 1e-5;
            let design = basis.partials(points.view(), 0).expect("the design");
            let alone = basis.partials(points.slice(s![1..2, ..]), 0).expect("one row");
            let gap = &alone.index_axis(Axis(0), 0) - &design.index_axis(Axis(0), 1);
            assert!(gap.iter().all(|gap| gap.abs() < 1e-12), "basis {index}: the rows interact");
            for order in 1..=2 {
                let exact = basis.partials(points.view(), order).expect("the derivatives");
                let below = dim.pow(order as u32 - 1);
                assert_eq!(exact.dim(), (5, basis.columns(), below * dim));
                for axis in 0..dim {
                    let shifted = |sign: f64| {
                        let mut points = points.clone();
                        points.column_mut(axis).mapv_inplace(|value| value + sign * h);
                        basis.partials(points.view(), order - 1).expect("shifted values")
                    };
                    let difference = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
                    for ((row, column, partial), &difference) in difference.indexed_iter() {
                        let exact = exact[[row, column, partial * dim + axis]];
                        assert!(
                            (exact - difference).abs() < 1e-5 * (1.0 + exact.abs()),
                            "basis {index}, order {order}, axis {axis}, row {row}, column {column}: \
                             {exact}, difference {difference}"
                        );
                    }
                }
            }
        }
    }

    /// `exp(−r)` has a cusp there and no curvature.
    #[test]
    fn a_matern_kernel_is_at_its_peak_at_its_center() {
        let center = scattered(6, 2, 0.2);
        let center = center.slice(s![2..3, ..]);
        for nu in [MaternNu::ThreeHalves, MaternNu::FiveHalves, MaternNu::NineHalves] {
            let partials = |order| matern(nu).partials(center, order).expect("the partials");
            assert_eq!(partials(0)[[0, 2, 0]], 1.0);
            assert_eq!(partials(1).slice(s![0, 2, ..]), Array1::<f64>::zeros(2));
            let bends = partials(2);
            let [xx, xz, zx, zz] = [0, 1, 2, 3].map(|part| bends[[0, 2, part]]);
            assert!(xx < 0.0 && xx == zz && xz == 0.0 && zx == 0.0, "{nu:?}: {bends}");
        }
        assert!(matern(MaternNu::Half).partials(center, 1).is_ok());
        assert!(matern(MaternNu::Half).partials(center, 2).is_err());
    }

    #[test]
    fn a_penalty_is_symmetric_and_no_function_has_a_negative_roughness() {
        for (index, basis) in bases().iter().enumerate() {
            if matches!(basis, FixedBasis::Tensor(_)) {
                assert!(basis.penalty().is_err());
                continue;
            }
            let penalty = basis.penalty().expect("the penalty");
            assert_eq!(penalty.dim(), (basis.columns(), basis.columns()));
            let size = penalty.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
            assert!((&penalty - &penalty.t()).iter().all(|gap| gap.abs() < 1e-10 * size));
            for phase in 0..4 {
                let beta =
                    Array1::from_shape_fn(basis.columns(), |j| (1.3 * j as f64 + phase as f64).cos());
                let roughness = beta.dot(&penalty.dot(&beta));
                assert!(roughness > -1e-10 * size, "basis {index}: {roughness}");
            }
        }
    }
}

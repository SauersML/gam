//! The functions of a smooth of one covariate, before any chart.

use super::*;

/// The functions placed for a smooth of one covariate, a margin of `te()` or the curve of a factor
/// smooth. Everything else about them follows from here: their rows, integrals and penalties, and
/// the specification that builds them again.
#[derive(Debug, Clone)]
pub enum CurveFunctions {
    /// B-splines on an interval, with all their knots.
    Open { knots: Array1<f64>, degree: usize },
    /// `count` equal B-splines around a circle, which starts and closes at the ends of `range`.
    Periodic { range: (f64, f64), degree: usize, count: usize },
    /// A natural cubic regression spline (`bs="cr"`, #1074). Its coefficients are its values at the
    /// knots.
    NaturalCubic { knots: Array1<f64> },
}

impl CurveFunctions {
    /// The functions `spec` asks for. Where it leaves the knots open, they are placed on `data`.
    pub(crate) fn place(
        data: ArrayView1<'_, f64>,
        spec: &BSplineBasisSpec,
    ) -> Result<Self, BasisError> {
        let degree = spec.degree;
        let circle = match spec.boundary {
            OneDimensionalBoundary::Open => None,
            OneDimensionalBoundary::Cyclic { start, end } => Some((start, end)),
        };
        let (range, count) = match (&spec.knotspec, circle) {
            (BSplineKnotSpec::NaturalCubicRegression { knots }, _) => {
                if matches!(spec.identifiability, BSplineIdentifiability::RemoveLinearTrend) {
                    crate::bail_invalid_basis!(
                        "natural cubic regression spline (bs=\"cr\"/\"cs\") does not support \
                         RemoveLinearTrend identifiability; use the default sum-to-zero centering"
                    );
                }
                if !spec.boundary_conditions.is_free() {
                    crate::bail_invalid_basis!(
                        "natural cubic regression splines do not support additional endpoint \
                         boundary conditions; their natural second-derivative conditions are \
                         structural"
                    );
                }
                return Ok(Self::NaturalCubic { knots: knots.clone() });
            }
            (BSplineKnotSpec::Generate { data_range, num_internal_knots }, None) => {
                let knots = generate_full_knot_vector(*data_range, *num_internal_knots, degree)?;
                return Ok(Self::Open { knots, degree });
            }
            (BSplineKnotSpec::Automatic { num_internal_knots, placement, .. }, None) => {
                let knots = automatic_knot_vector(data, *num_internal_knots, *placement, degree)?;
                return Ok(Self::Open { knots, degree });
            }
            (BSplineKnotSpec::Provided(knots), None) => {
                return Ok(Self::Open { knots: knots.clone(), degree });
            }
            (BSplineKnotSpec::PeriodicUniform { data_range, num_basis, .. }, circle) => {
                if let Some((start, end)) = circle {
                    let tol = 1e-12 * (end - start).abs().max(1.0);
                    if (data_range.0 - start).abs() > tol || (data_range.1 - end).abs() > tol {
                        crate::bail_invalid_basis!(
                            "periodic B-spline knot range ({}, {}) conflicts with cyclic boundary \
                             ({start}, {end})",
                            data_range.0,
                            data_range.1
                        );
                    }
                }
                (*data_range, *num_basis)
            }
            (
                BSplineKnotSpec::Generate { num_internal_knots, .. }
                | BSplineKnotSpec::Automatic { num_internal_knots, .. },
                Some(circle),
            ) => (circle, num_internal_knots + degree + 1),
            (BSplineKnotSpec::Provided(knots), Some(circle)) => {
                (circle, knots.len().saturating_sub(degree + 1))
            }
        };
        if range.1 <= range.0 {
            return Err(BasisError::InvalidRange(range.0, range.1));
        }
        if degree < 1 {
            crate::bail_invalid_basis!("cyclic P-splines require degree >= 1, got degree={degree}");
        }
        if !spec.boundary_conditions.is_free() {
            crate::bail_invalid_basis!(
                "periodic B-splines cannot also declare endpoint boundary conditions"
            );
        }
        Ok(Self::Periodic { range, degree, count })
    }

    /// How many functions there are.
    pub(crate) fn count(&self) -> usize {
        match self {
            Self::Open { knots, degree } => knots.len().saturating_sub(degree + 1),
            Self::Periodic { count, .. } => *count,
            Self::NaturalCubic { knots } => knots.len(),
        }
    }

    /// `∫ b(t)·b(t)ᵀ dt` over the interval, or once around the circle.
    pub(crate) fn mass(&self) -> Result<Array2<f64>, BasisError> {
        match self {
            Self::Open { knots, degree } => bspline_function_gram(knots, *degree),
            Self::Periodic { range: (start, end), degree, count } => {
                Ok(fast_ata(&cyclic_mass_factor(*degree, *count, end - start)?))
            }
            Self::NaturalCubic { knots } => {
                let (knots, chart) = natural_cubic_chart(knots)?;
                Ok(fast_atb(&chart, &fast_ab(&bspline_function_gram(&knots, 3)?, &chart)))
            }
        }
    }

    /// `∫ b'(t)·b'(t)ᵀ dt` over the same range.
    pub(crate) fn slope_energy(&self) -> Result<Array2<f64>, BasisError> {
        match self {
            Self::Open { knots, degree } => {
                bspline_derivative_penalty_matrix(knots.view(), *degree, 1)
            }
            Self::Periodic { range: (start, end), degree, count } => {
                cyclic_bspline_derivative_penalty_matrix(*degree, *count, end - start, 1)
            }
            Self::NaturalCubic { knots } => {
                let (knots, chart) = natural_cubic_chart(knots)?;
                let energy = bspline_derivative_penalty_matrix(knots.view(), 3, 1)?;
                Ok(fast_atb(&chart, &fast_ab(&energy, &chart)))
            }
        }
    }

    /// The roughness of the given order, which a natural cubic spline has fixed at 2, and the ridge
    /// on the functions without any.
    pub(crate) fn penalties(
        &self,
        order: usize,
        double_penalty: bool,
    ) -> Result<CurvePenalties, BasisError> {
        match self {
            Self::Open { knots, degree } => {
                CurvePenalties::open(knots, *degree, order, double_penalty, None)
            }
            Self::Periodic { range: (start, end), degree, count } => {
                CurvePenalties::cyclic(*degree, order, end - start, *count, double_penalty)
            }
            Self::NaturalCubic { knots } => CurvePenalties::natural_cubic(knots, double_penalty),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// The integrals agree with sums over the rows of the design on a fine grid, for every kind and
    /// away from the unit interval.
    #[test]
    fn mass_and_slope_energy_are_the_integrals_of_the_rows() {
        let (start, end) = (2.0, 5.0);
        let cells = 60_000;
        let step = (end - start) / cells as f64;
        let edges = Array1::from_shape_fn(cells + 1, |i| start + i as f64 * step);
        let middles = Array1::from_shape_fn(cells, |i| start + (i as f64 + 0.5) * step);
        for knotspec in [
            BSplineKnotSpec::Provided(array![
                2.0, 2.0, 2.0, 2.0, 2.4, 3.5, 3.9, 5.0, 5.0, 5.0, 5.0
            ]),
            BSplineKnotSpec::PeriodicUniform {
                data_range: (start, end),
                num_basis: 6,
                adaptive: false,
            },
            BSplineKnotSpec::NaturalCubicRegression { knots: array![2.0, 2.3, 3.1, 4.4, 5.0] },
        ] {
            let spec = BSplineBasisSpec {
                degree: 3,
                penalty_order: 2,
                knotspec,
                double_penalty: false,
                identifiability: BSplineIdentifiability::None,
                boundary: OneDimensionalBoundary::Open,
                boundary_conditions: BSplineBoundaryConditions::default(),
            };
            let built = build_bspline_basis_1d(middles.view(), &spec).unwrap();
            let BasisMetadata::Curve { functions, .. } = &built.metadata else {
                panic!("{:?} is no curve", built.metadata);
            };
            let values = built.design.to_dense();
            assert_eq!(values.ncols(), functions.count(), "{functions:?}");
            let at_edges = build_bspline_basis_1d(edges.view(), &spec).unwrap().design.to_dense();
            let slopes = (&at_edges.slice(s![1.., ..]) - &at_edges.slice(s![..cells, ..])) / step;
            for (what, exact, rows) in [
                ("mass", functions.mass().unwrap(), &values),
                ("slope energy", functions.slope_energy().unwrap(), &slopes),
            ] {
                let sum = rows.t().dot(rows) * step;
                let largest = exact.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
                for (got, want) in exact.iter().zip(&sum) {
                    assert!((got - want).abs() < 1e-6 * largest, "{what} of {functions:?}");
                }
            }
        }
    }
}

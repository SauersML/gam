//! The functions of a smooth of one covariate, before any chart.

use super::*;

/// The functions placed for a smooth of one covariate, a margin of `te()` or the curve of a factor
/// smooth. Everything else about them follows from here: their rows, integrals and penalties, and
/// the specification that builds them again.
#[derive(Debug, Clone)]
pub enum CurveFunctions {
    /// B-splines on an interval, with all their knots, and where these went if nobody gave them.
    Open { knots: Array1<f64>, degree: usize, placement: Option<RealizedKnotPlacement> },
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
        let open = |knots, placement| Ok(Self::Open { knots, degree, placement });
        let (range, count) = match &spec.knotspec {
            BSplineKnotSpec::Generate { data_range, num_internal_knots } => {
                let knots = generate_full_knot_vector(*data_range, *num_internal_knots, degree)?;
                return open(knots, Some(RealizedKnotPlacement::Uniform));
            }
            BSplineKnotSpec::Automatic { num_internal_knots, placement, .. } => {
                let knots = automatic_knot_vector(data, *num_internal_knots, *placement, degree)?;
                let placement = realized_knot_placement(*placement, &knots, degree)?;
                return open(knots, Some(placement));
            }
            BSplineKnotSpec::Provided(knots) => return open(knots.clone(), None),
            BSplineKnotSpec::Placed { knots, placement } => {
                return open(knots.clone(), Some(*placement));
            }
            BSplineKnotSpec::NaturalCubicRegression { knots } => {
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
            BSplineKnotSpec::PeriodicUniform { data_range, num_basis, .. } => {
                (*data_range, *num_basis)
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

    /// The functions of a built smooth, whose `spec` has their knots.
    pub(crate) fn of(spec: &BSplineBasisSpec) -> Result<Self, BasisError> {
        Self::place(ndarray::aview1(&[]), spec)
    }

    /// The knots that make these functions on any rows.
    pub(crate) fn knotspec(&self) -> BSplineKnotSpec {
        match self {
            Self::Open { knots, placement: None, .. } => BSplineKnotSpec::Provided(knots.clone()),
            Self::Open { knots, placement: Some(placement), .. } => {
                BSplineKnotSpec::Placed { knots: knots.clone(), placement: *placement }
            }
            Self::Periodic { range, count, .. } => BSplineKnotSpec::PeriodicUniform {
                data_range: *range,
                num_basis: *count,
                adaptive: false,
            },
            Self::NaturalCubic { knots } => {
                BSplineKnotSpec::NaturalCubicRegression { knots: knots.clone() }
            }
        }
    }

    /// How many functions there are.
    pub(crate) fn count(&self) -> usize {
        match self {
            Self::Open { knots, degree, .. } => knots.len().saturating_sub(degree + 1),
            Self::Periodic { count, .. } => *count,
            Self::NaturalCubic { knots } => knots.len(),
        }
    }

    /// The degree of the B-splines under these functions.
    pub(crate) fn degree(&self) -> usize {
        match self {
            Self::Open { degree, .. } | Self::Periodic { degree, .. } => *degree,
            Self::NaturalCubic { .. } => 3,
        }
    }

    /// The knots of those B-splines, and the chart that makes natural cubic splines of them.
    pub(crate) fn splines(&self) -> Result<(Array1<f64>, Option<Array2<f64>>), BasisError> {
        Ok(match self {
            Self::Open { knots, .. } => (knots.clone(), None),
            Self::Periodic { range: (start, end), degree, count } => {
                (cyclic_uniform_knot_vector(*start, *end, *degree, *count), None)
            }
            Self::NaturalCubic { knots } => {
                let (knots, chart) = natural_cubic_chart(knots)?;
                (knots, Some(chart))
            }
        })
    }

    /// The rows of the B-splines on `knots`, those of [`Self::splines`], after `order` derivatives.
    pub(crate) fn rows(
        &self,
        knots: &Array1<f64>,
        order: usize,
    ) -> Result<Arc<dyn BandedRows>, BasisError> {
        if let Self::Periodic { range: (start, end), degree, count } = self {
            let rows = PeriodicBsplineRows::new(*start, end - start, *degree, *count, order)?;
            return Ok(Arc::new(rows));
        }
        Ok(Arc::new(BsplineRows::new(knots.view(), self.degree(), order)?.into_owned()))
    }

    /// The derivatives of one `order` at each point, with a column for every function.
    pub(crate) fn partials(
        &self,
        points: ArrayView1<'_, f64>,
        order: usize,
    ) -> Result<Array2<f64>, BasisError> {
        if let Self::Periodic { degree, .. } = self {
            if order > *degree {
                crate::bail_invalid_basis!(
                    "a closed spline of degree {degree} has no derivative of order {order}"
                );
            }
            if points.iter().any(|x| !x.is_finite()) {
                crate::bail_invalid_basis!("the points of a closed spline must be finite");
            }
        }
        let (knots, natural) = self.splines()?;
        let splines = self.rows(&knots, order)?.dense(points);
        Ok(match natural {
            Some(chart) => fast_ab(&splines, &chart),
            None => splines,
        })
    }

    /// `∫ b(t)·b(t)ᵀ dt` over the interval, or once around the circle.
    pub(crate) fn mass(&self) -> Result<Array2<f64>, BasisError> {
        if let Self::Periodic { range: (start, end), degree, count } = self {
            return Ok(fast_ata(&cyclic_mass_factor(*degree, *count, end - start)?));
        }
        let (knots, natural) = self.splines()?;
        Ok(in_natural_chart(bspline_function_gram(&knots, self.degree())?, natural))
    }

    /// The same for the derivatives of one `order` from 1 on.
    pub(crate) fn derivative_energy(&self, order: usize) -> Result<Array2<f64>, BasisError> {
        if let Self::Periodic { range: (start, end), degree, count } = self {
            return cyclic_bspline_derivative_penalty_matrix(*degree, *count, end - start, order);
        }
        let (knots, natural) = self.splines()?;
        let energy = bspline_derivative_penalty_matrix(knots.view(), self.degree(), order)?;
        Ok(in_natural_chart(energy, natural))
    }

    /// The roughness of the given order, which a natural cubic spline has fixed at 2, and the ridge
    /// on the functions without any.
    pub(crate) fn penalties(
        &self,
        order: usize,
        double_penalty: bool,
    ) -> Result<CurvePenalties, BasisError> {
        match self {
            Self::Open { knots, degree, .. } => {
                CurvePenalties::open(knots, *degree, order, double_penalty, None)
            }
            Self::Periodic { range: (start, end), degree, count } => {
                CurvePenalties::cyclic(*degree, order, end - start, *count, double_penalty)
            }
            Self::NaturalCubic { knots } => CurvePenalties::natural_cubic(knots, double_penalty),
        }
    }
}

/// A quadratic form of B-splines as one of the natural cubic splines made of them.
fn in_natural_chart(form: Array2<f64>, natural: Option<Array2<f64>>) -> Array2<f64> {
    match natural {
        Some(chart) => fast_atb(&chart, &fast_ab(&form, &chart)),
        None => form,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// They agree with sums over the rows on a fine grid, for every kind and away from the unit
    /// interval.
    #[test]
    fn mass_and_derivative_energies_are_the_integrals_of_the_rows() {
        let (start, end) = (2.0, 5.0);
        let cells = 60_000;
        let step = (end - start) / cells as f64;
        let points = Array1::from_shape_fn(cells, |i| start + (i as f64 + 0.5) * step);
        for functions in [
            CurveFunctions::Open {
                knots: array![2.0, 2.0, 2.0, 2.0, 2.4, 3.5, 3.9, 5.0, 5.0, 5.0, 5.0],
                degree: 3,
                placement: None,
            },
            CurveFunctions::Periodic { range: (start, end), degree: 3, count: 6 },
            CurveFunctions::NaturalCubic { knots: array![2.0, 2.3, 3.1, 4.4, 5.0] },
        ] {
            for order in 0..=2 {
                let exact = match order {
                    0 => functions.mass().unwrap(),
                    _ => functions.derivative_energy(order).unwrap(),
                };
                let rows = functions.partials(points.view(), order).unwrap();
                assert_eq!(rows.ncols(), functions.count(), "{functions:?}");
                let sum = rows.t().dot(&rows) * step;
                let largest = exact.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
                assert_eq!(exact.dim(), sum.dim(), "{functions:?}");
                for (got, want) in exact.iter().zip(&sum) {
                    assert!((got - want).abs() < 1e-6 * largest, "order {order} of {functions:?}");
                }
            }
        }
    }
}

//! Natural cubic regression spline (`cr`) basis, as mgcv's `bs="cr"` and
//! `bs="cs"` (Wood 2017, *Generalized Additive Models*, §5.3.1).
//!
//! The smooth is parameterized by its values at `k` knots, `β_i = f(x*_i)`, with
//! `f''(x*_1) = f''(x*_k) = 0`. Outside the knots it continues linearly. Those are
//! the cubic B-spline smooths on the same knots that have no curvature at the
//! ends, so the basis is a coefficient chart of the B-splines and every design,
//! penalty and Gram comes from theirs. On two knots they are the straight lines.

use super::*;
use gam_linalg::faer_ndarray::FaerLu;

/// The natural cubic splines on fixed knots.
#[derive(Clone, Debug)]
pub struct CubicRegressionBasis {
    pub knots: Array1<f64>,
    /// The clamped B-spline knots and the chart of [`natural_cubic_chart`].
    splines: Array1<f64>,
    chart: Array2<f64>,
}

impl CubicRegressionBasis {
    pub fn new(knots: Array1<f64>) -> Result<Self, BasisError> {
        let (splines, chart) = natural_cubic_chart(&knots)?;
        Ok(Self {
            knots,
            splines,
            chart,
        })
    }

    /// The roughness `∫ f''(x)² dx` as a quadratic form in the values at the knots.
    pub fn penalty(&self) -> Result<Array2<f64>, BasisError> {
        let factor = bspline_derivative_penalty_factor(self.splines.view(), 3, 2)?;
        Ok(fast_ata(&fast_ab(&factor, &self.chart)))
    }

    /// The derivatives of one `order` (0, 1 or 2) of the `k` functions at each point, `n × k`.
    /// Outside the knots the functions are straight lines, as in mgcv.
    pub fn partials(
        &self,
        points: ArrayView1<'_, f64>,
        order: usize,
    ) -> Result<Array2<f64>, BasisError> {
        let rows = BsplineRows::new(self.splines.view(), 3, order)?.dense(points);
        Ok(fast_ab(&rows, &self.chart))
    }
}

/// The clamped cubic B-spline knots of the natural splines on `knots`, and the
/// `(k + 2) × k` map from a spline's values at the knots to its B-spline
/// coefficients. The knots must be strictly increasing, at least two.
pub(crate) fn natural_cubic_chart(
    knots: &Array1<f64>,
) -> Result<(Array1<f64>, Array2<f64>), BasisError> {
    let k = knots.len();
    if k < 2 {
        crate::bail_invalid_basis!("cubic regression spline requires at least 2 knots, got {k}");
    }
    for i in 1..k {
        if !(knots[i] > knots[i - 1]) {
            crate::bail_invalid_basis!(
                "cubic regression spline knots must be strictly increasing; \
                 knot[{}]={} is not greater than knot[{}]={}",
                i,
                knots[i],
                i - 1,
                knots[i - 1]
            );
        }
    }
    let ends = [knots[0], knots[k - 1]];
    let interior = knots.slice(s![1..k - 1]);
    let clamped = clamped_knots(ends.into(), interior.iter().copied(), 3);
    // The interpolation conditions on the B-spline coefficients: `k` values, then
    // the curvature at each end, brought to the values' scale.
    let values = BsplineRows::new(clamped.view(), 3, 0)?.dense(knots.view());
    let curvature = BsplineRows::new(clamped.view(), 3, 2)?.dense(ndarray::aview1(&ends));
    let conditions = faer::Mat::<f64>::from_fn(k + 2, k + 2, |row, column| {
        if row < k {
            return values[[row, column]];
        }
        let scale = curvature
            .row(row - k)
            .iter()
            .fold(0.0_f64, |scale, value| scale.max(value.abs()));
        curvature[[row - k, column]] / scale
    });
    let factor = FaerLu::new(conditions.as_ref()).map_err(|column| {
        BasisError::InvalidInput(format!(
            "cubic regression spline: the values at the knots do not determine B-spline \
             coefficient {column}"
        ))
    })?;
    let unit = faer::Mat::<f64>::from_fn(k + 2, k, |row, column| f64::from(row == column));
    let solution = factor.solve(unit.as_ref());
    let chart = Array2::from_shape_fn((k + 2, k), |(row, column)| solution[(row, column)]);
    Ok((clamped, chart))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn derivative(knots: &Array1<f64>, order: usize, xs: ArrayView1<'_, f64>) -> Array2<f64> {
        let (clamped, chart) = natural_cubic_chart(knots).unwrap();
        BsplineRows::new(clamped.view(), 3, order)
            .unwrap()
            .dense(xs)
            .dot(&chart)
    }

    /// The Lancaster–Salkauskas form `f = a₋β_j + a₊β_{j+1} + c₋δ_j + c₊δ_{j+1}` for
    /// knots `0, 1, 2` and `β = e_1`: `δ_1 = −2 / (2/3) = −3`, so `f(½) = ½ + 3/16`,
    /// the end slopes are `±3/2`, and `∫f''² = δ_1²·2/3 = 6`.
    #[test]
    fn cr_matches_the_value_curvature_form() {
        let knots = array![0.0, 1.0, 2.0];
        let xs = array![-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 4.0];
        let bump = derivative(&knots, 0, xs.view());
        for (got, want) in bump
            .column(1)
            .iter()
            .zip([-1.5, 0.0, 0.6875, 1.0, 0.6875, 0.0, -3.0])
        {
            assert!((got - want).abs() < 1e-13, "{got} against {want}");
        }
        let curvature = derivative(&knots, 2, array![0.0, 0.5, 1.0, 2.0].view());
        for (got, want) in curvature.column(1).iter().zip([0.0, -1.5, -3.0, 0.0]) {
            assert!((got - want).abs() < 1e-12, "{got} against {want}");
        }
        let (clamped, chart) = natural_cubic_chart(&knots).unwrap();
        let factor = bspline_derivative_penalty_factor(clamped.view(), 3, 2)
            .unwrap()
            .dot(&chart);
        let energy = factor.column(1).dot(&factor.column(1));
        assert!((energy - 6.0).abs() < 1e-12, "{energy}");
    }

    /// The coefficients are the values at the knots, and a line is reproduced
    /// inside and outside them, on knots of very different widths.
    #[test]
    fn cr_interpolates_its_coefficients_and_reproduces_lines() {
        let knots = array![-3.0, -2.999, 0.0, 0.25, 40.0];
        let identity = derivative(&knots, 0, knots.view());
        for ((row, column), value) in identity.indexed_iter() {
            assert!((value - f64::from(row == column)).abs() < 1e-11, "{row} {column} {value}");
        }
        let xs = array![-10.0, -2.9995, 0.13, 17.0, 60.0];
        let line = derivative(&knots, 0, xs.view()).dot(&knots.mapv(|x| 2.0 + 3.0 * x));
        for (got, x) in line.iter().zip(&xs) {
            assert!((got - (2.0 + 3.0 * x)).abs() < 1e-8, "{got} at {x}");
        }
    }

    /// On two knots the spline is the line through its two values, inside and outside them.
    #[test]
    fn cr_on_two_knots_is_the_line_through_its_values() {
        let knots = select_cr_knots(array![7.0, 5.0, 5.0, 7.0].view(), 2).unwrap();
        assert_eq!(knots, array![5.0, 7.0]);
        let xs = array![1.0, 5.0, 5.5, 7.0, 10.0];
        let line = derivative(&knots, 0, xs.view()).dot(&array![-1.0, 3.0]);
        for (got, want) in line.iter().zip([-9.0, -1.0, 0.0, 3.0, 9.0]) {
            assert!((got - want).abs() < 1e-13, "{got} against {want}");
        }
    }
}

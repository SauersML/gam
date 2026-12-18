//! The I-splines of a transformation, continued in a straight line past the knots.
//!
//! The value enters `η` and the derivative a Jacobian, a hazard or a density. Outside of the knots
//! the two describe one function only if both follow one rule, so they are made together here
//! (gam#1348, gam#2600, gam#2695, gam#2705):
//!
//! `I_k(x) = I_k(b) + (x − b)·M_k(b)` and `M_k(x) = M_k(b)` beyond an end `b`, with `M_k = I_k′`
//! from the inside.
//!
//! This is `C¹` and does not decrease, as `M_k ≥ 0`, but it leaves `[0, 1]`. The function keeps the
//! trend it had at the edge of the data, like the restricted splines of Royston & Parmar and the
//! `extrapolate` of `mlt`. [`create_basis`] and [`create_ispline_derivative_dense`] keep an I-spline
//! constant there instead.

use ndarray::{Array2, ArrayView1, aview1};
use std::sync::Arc;

use super::{
    BasisError, BasisOptions, Dense, KnotSource, create_basis, create_ispline_derivative_dense,
};

/// `[left, right] = [knots[d+1], knots[n_B]]`, where the B-splines of degree `d + 1` that make the
/// I-splines of degree `d` sum to one.
///
/// An error for too few knots, `None` for an interval that is empty or not finite.
pub fn ispline_modelling_interval(
    knots: ArrayView1<'_, f64>,
    degree: usize,
) -> Result<Option<(f64, f64)>, BasisError> {
    let bspline_degree = degree
        .checked_add(1)
        .ok_or_else(|| BasisError::InvalidInput("I-spline degree overflow".to_string()))?;
    let bspline_columns = knots.len().checked_sub(bspline_degree + 1).ok_or_else(|| {
        BasisError::InvalidInput(format!(
            "I-spline knot vector of length {} cannot carry a degree-{bspline_degree} B-spline \
             frame",
            knots.len()
        ))
    })?;
    if bspline_columns == 0 || bspline_degree >= knots.len() {
        return Ok(None);
    }
    let left = knots[bspline_degree];
    let right = knots[bspline_columns];
    if !(left.is_finite() && right.is_finite() && left < right) {
        return Ok(None);
    }
    Ok(Some((left, right)))
}

/// The I-splines at `data` and their first derivatives, both continued in a straight line outside
/// of [`ispline_modelling_interval`].
///
/// Within it, and for NaN, they are those of [`create_basis`] and
/// [`create_ispline_derivative_dense`], bit for bit.
pub fn ispline_value_and_first_derivative(
    data: ArrayView1<'_, f64>,
    knots: ArrayView1<'_, f64>,
    degree: usize,
) -> Result<(Array2<f64>, Array2<f64>), BasisError> {
    let owned_knots = knots.to_owned();
    let pair = |at: ArrayView1<'_, f64>| -> Result<(Array2<f64>, Array2<f64>), BasisError> {
        let source = KnotSource::Provided(knots);
        let (value, _) = create_basis::<Dense>(at, source, degree, BasisOptions::i_spline())?;
        let slope = create_ispline_derivative_dense(at, &owned_knots, degree, 1)?;
        Ok((Arc::unwrap_or_clone(value), slope))
    };
    let (mut value, mut slope) = pair(data)?;
    let Some((left, right)) = ispline_modelling_interval(knots, degree)? else {
        return Ok((value, slope));
    };
    if !data.iter().any(|&x| x < left || x > right) {
        return Ok((value, slope));
    }
    let (end_value, end_slope) = pair(aview1(&[left, right]))?;
    for (row, &x) in data.iter().enumerate() {
        let (end, anchor) = if x < left {
            (0, left)
        } else if x > right {
            (1, right)
        } else {
            continue;
        };
        for column in 0..value.ncols() {
            let trend = end_slope[[end, column]];
            value[[row, column]] = end_value[[end, column]] + (x - anchor) * trend;
            slope[[row, column]] = trend;
        }
    }
    Ok((value, slope))
}

/// Which I-splines take more than one value on `[lo, hi]`, continued as above. For a set of points
/// that is their range.
///
/// `I_j` is continuous and does not decrease, so it varies if its derivative `M_j` is positive on a
/// part of `(lo, hi)`. In `[left, right]` that is the open support `(t_{j+1}, t_{j+k+1})`,
/// `k = degree + 1`, of a B-spline; below it `M_j` is `M_j(left)`, and above it `M_j(right)`. So the
/// answer comes from the order of the knots and the sign of a Cox–de Boor value, and not from the
/// evaluated `I_j`, which rounding moves (#3288).
pub fn ispline_columns_varying_on(
    knots: ArrayView1<'_, f64>,
    degree: usize,
    lo: f64,
    hi: f64,
) -> Result<Vec<bool>, BasisError> {
    if !(lo.is_finite() && hi.is_finite()) {
        return Err(BasisError::InvalidInput(format!(
            "I-spline column variation needs a finite range; got [{lo}, {hi}]"
        )));
    }
    let interval = ispline_modelling_interval(knots, degree)?;
    // The knots carry the B-splines, as the interval was found.
    let order = degree + 1;
    let columns = (knots.len() - order - 1).saturating_sub(1);
    let Some((left, right)) = interval.filter(|_| lo < hi) else {
        return Ok(vec![false; columns]);
    };
    let ends = [left, right];
    let slopes =
        create_ispline_derivative_dense(aview1(&ends), &knots.to_owned(), degree, 1)?;
    let varies = |column: usize| {
        let from = knots[column + 1].max(left);
        let to = knots[column + order + 1].min(right);
        lo.max(from) < hi.min(to)
            || (lo < left && slopes[[0, column]] > 0.0)
            || (hi > right && slopes[[1, column]] > 0.0)
    };
    Ok((0..columns).map(varies).collect())
}

#[cfg(test)]
mod tests_ispline_boundary {
    use super::*;
    use ndarray::Array1;

    /// A clamped degree-3 I-spline knot vector on `[lo, hi]`: the internal
    /// B-spline frame is degree 4, so each end repeats `degree + 2 = 5` times.
    fn clamped_knots(lo: f64, hi: f64, internal: usize) -> Array1<f64> {
        let mut knots: Vec<f64> = vec![lo; 5];
        for k in 1..=internal {
            knots.push(lo + (hi - lo) * (k as f64) / ((internal + 1) as f64));
        }
        knots.extend(std::iter::repeat_n(hi, 5));
        Array1::from_vec(knots)
    }

    fn probe_points(lo: f64, hi: f64) -> Array1<f64> {
        Array1::from_vec(vec![
            lo - 4.0,
            lo - 0.7,
            lo,
            lo + 0.25 * (hi - lo),
            0.5 * (lo + hi),
            hi - 0.25 * (hi - lo),
            hi,
            hi + 0.7,
            hi + 4.0,
        ])
    }

    #[test]
    fn the_modelling_interval_is_the_frames_partition_of_unity_span() {
        let knots = clamped_knots(-1.0, 2.0, 3);
        let interval = ispline_modelling_interval(knots.view(), 3)
            .expect("interval")
            .expect("a usable interval");
        assert!(
            (interval.0 - (-1.0)).abs() < 1e-15 && (interval.1 - 2.0).abs() < 1e-15,
            "modelling interval {interval:?} is not the clamped support"
        );
    }

    #[test]
    fn inside_the_knots_the_pair_is_that_of_the_raw_evaluators() {
        let knots = clamped_knots(0.0, 1.0, 4);
        let inside = Array1::from_vec(vec![0.0, 0.1, 0.37, 0.5, 0.81, 1.0]);
        // Rows outside must not change those inside.
        let mixed = Array1::from_vec(vec![0.0, 0.1, 0.37, 0.5, 0.81, 1.0, -2.0, 3.0]);
        let (value, slope) = ispline_value_and_first_derivative(mixed.view(), knots.view(), 3)
            .expect("the pair");
        let (raw_value, _) = create_basis::<Dense>(
            inside.view(),
            KnotSource::Provided(knots.view()),
            3,
            BasisOptions::i_spline(),
        )
        .expect("the raw values");
        let raw_slope = create_ispline_derivative_dense(inside.view(), &knots, 3, 1)
            .expect("the raw derivatives");
        assert_eq!(value.slice(ndarray::s![..6, ..]), raw_value.view());
        assert_eq!(slope.slice(ndarray::s![..6, ..]), raw_slope.view());
    }

    /// The derivative is that of the value, inside the knots and on both sides of them.
    #[test]
    fn the_derivative_is_a_finite_difference_of_the_value_2705() {
        let (lo, hi) = (0.0_f64, 1.0_f64);
        let knots = clamped_knots(lo, hi, 4);
        let points = probe_points(lo, hi);
        let step = 1e-6_f64;
        for &x in points.iter() {
            // At an end the second derivative jumps.
            if (x - lo).abs() < 2.0 * step || (x - hi).abs() < 2.0 * step {
                continue;
            }
            let at = |x: f64| {
                ispline_value_and_first_derivative(aview1(&[x]), knots.view(), 3).expect("the pair")
            };
            let ((_, analytic), (above, _), (below, _)) = (at(x), at(x + step), at(x - step));
            for column in 0..analytic.ncols() {
                let difference = (above[[0, column]] - below[[0, column]]) / (2.0 * step);
                let gap = (difference - analytic[[0, column]]).abs();
                assert!(
                    gap < 1e-6,
                    "column {column} at x={x}: analytic {} vs finite difference {difference} \
                     (gap {gap:.3e})",
                    analytic[[0, column]]
                );
            }
        }
    }

    /// #3288: a column varies on `[lo, hi]` if and only if its derivative is positive somewhere in
    /// it, within the knots, over all of them and outside, with no tolerance on either side.
    #[test]
    fn the_varying_columns_are_those_with_derivative_mass_in_the_range_3288() {
        let knots = clamped_knots(0.0, 1.0, 4);
        let ranges = [
            (0.05, 0.15),
            (0.45, 0.55),
            (0.85, 0.95),
            (0.21, 0.39),
            (0.0, 1.0),
            (-2.0, -1.0),
            (2.0, 3.0),
            (-2.0, 3.0),
        ];
        let mut saw_mixed = false;
        let mut saw_exterior_only = false;
        for (lo, hi) in ranges {
            let varies = ispline_columns_varying_on(knots.view(), 3, lo, hi)
                .expect("structural column variation");
            let grid = Array1::from_iter((1..2000).map(|i| lo + (hi - lo) * (i as f64) / 2000.0));
            let (_, derivative) = ispline_value_and_first_derivative(grid.view(), knots.view(), 3)
                .expect("derivative on the range");
            assert_eq!(varies.len(), derivative.ncols());
            for (column, &flag) in varies.iter().enumerate() {
                let brute = derivative.column(column).iter().any(|&m| m > 0.0);
                assert_eq!(
                    flag, brute,
                    "on [{lo}, {hi}]: column {column} structural {flag} vs derivative mass {brute}"
                );
            }
            saw_mixed |= varies.iter().any(|&v| v) && varies.iter().any(|&v| !v);
            saw_exterior_only |= hi < 0.0 && varies.iter().any(|&v| v);
        }
        assert!(saw_mixed, "some window must keep some columns and drop others");
        assert!(
            saw_exterior_only,
            "a linear tail must make a column vary on a window below every knot"
        );
    }

    #[test]
    fn linear_tails_continue_at_the_boundary_slope_and_stay_monotone() {
        let (lo, hi) = (0.0_f64, 1.0_f64);
        let knots = clamped_knots(lo, hi, 4);
        let far = 3.0_f64;
        let points = Array1::from_vec(vec![lo - far, lo, hi, hi + far]);
        let (value, derivative) =
            ispline_value_and_first_derivative(points.view(), knots.view(), 3).expect("the pair");
        let mut left_slope_total = 0.0_f64;
        let mut right_slope_total = 0.0_f64;
        for column in 0..value.ncols() {
            let left_slope = derivative[[1, column]];
            let right_slope = derivative[[2, column]];
            left_slope_total += left_slope;
            right_slope_total += right_slope;
            assert!(
                left_slope >= 0.0 && right_slope >= 0.0,
                "column {column} boundary slopes must be non-negative: {left_slope}, {right_slope}"
            );
            assert_eq!(
                derivative[[0, column]],
                left_slope,
                "column {column} must carry its LEFT boundary slope below the support"
            );
            assert_eq!(
                derivative[[3, column]],
                right_slope,
                "column {column} must carry its RIGHT boundary slope above the support"
            );
            let expected_below = value[[1, column]] - far * left_slope;
            let expected_above = value[[2, column]] + far * right_slope;
            assert!(
                (value[[0, column]] - expected_below).abs() < 1e-12,
                "column {column} below the support: {} vs {expected_below}",
                value[[0, column]]
            );
            assert!(
                (value[[3, column]] - expected_above).abs() < 1e-12,
                "column {column} above the support: {} vs {expected_above}",
                value[[3, column]]
            );
        }
        // Non-vacuity: a tail that carries no slope at all would satisfy every
        // assertion above and would be the constant continuation.
        assert!(
            left_slope_total > 0.0 && right_slope_total > 0.0,
            "the fixture must have a nonzero boundary slope on both sides; got \
             {left_slope_total} and {right_slope_total}"
        );
    }
}

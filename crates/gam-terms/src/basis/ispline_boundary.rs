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

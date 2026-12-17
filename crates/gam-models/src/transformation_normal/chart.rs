//! The response chart of a CTN: what its coefficients mean.
//!
//! `β` is `vec(A)` for a `p_resp × p_cov` matrix `A`. With `ψ(x)` a covariate row
//! and `α_k(x) = ψ(x)ᵀ A[k, :]`, the transformation is affine in `α`:
//!
//! ```text
//! h(y, x)  = Σ_k value_k(y) · α_k(x) + offset(x) + ε·(y − median)
//! h'(y, x) = Σ_k slope_k(y) · α_k(x) + ε
//! ```
//!
//! with `value = [1, I_1(y), …]`, `slope = [0, M_1(y), …]` and the floor of
//! [`CtnResponseChart::floor`]. The shape
//! coordinates `α_k`, `k ≥ 1`, are non-negative by the monotonicity cone
//! (`TransformationNormalFamily::block_linear_constraints`).
//!
//! The fit, the saved model, the predictor and the leave-one-out replay all
//! evaluate a transformation through [`CtnResponseChart`] and
//! [`ctn_row_geometry`], so none of them can read the same `β` differently
//! (gam#2680).

use super::{
    ISplineBoundary, ispline_modelling_interval,
    ispline_value_and_first_derivative, standard_normal_quantile,
};
use gam_terms::basis::{quantile_knot_support, quantile_knots};
use ndarray::{Array1, Array2, ArrayView1};
use serde::{Deserialize, Serialize};

/// Number of leading response columns that carry the unconstrained location
/// field rather than a monotone shape coordinate.
pub const CTN_LOCATION_COLUMNS: usize = 1;

/// Fraction of its end interval by which the knots extend past an observed
/// extreme, so that every training response is inside the spline and not on the
/// boundary its affine tails start from.
const CTN_RESPONSE_SUPPORT_GUARD_FRACTION: f64 = 1.0e-3;

/// How far the monotonicity floor rises over the width of the knots. It keeps a
/// transformation increasing where its shape coordinates are zero up to rounding.
const CTN_MONOTONICITY_FLOOR_RISE: f64 = 1.0e-8;

/// The transformation and its response derivative at one row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtnRowGeometry {
    /// `h(y_i, x_i)`.
    pub h: f64,
    /// `h'(y_i, x_i)`, at least `ε` on the monotonicity cone.
    pub h_prime: f64,
}

/// Evaluate the transformation at one row from its coordinates `α_k(x_i)`, the
/// row's value and slope bases, its offset and [`CtnResponseChart::floor`].
///
/// The views may be strided: `α` is a row of a matrix product whose memory
/// order is the linear-algebra backend's choice.
#[inline]
pub fn ctn_row_geometry(
    alpha: ArrayView1<'_, f64>,
    value: ArrayView1<'_, f64>,
    slope: ArrayView1<'_, f64>,
    offset: f64,
    floor: [f64; 2],
) -> CtnRowGeometry {
    let mut h = value[0] * alpha[0] + (offset + floor[0]);
    let mut h_prime = slope[0] * alpha[0] + floor[1];
    for k in CTN_LOCATION_COLUMNS..alpha.len() {
        h += value[k] * alpha[k];
        h_prime += slope[k] * alpha[k];
    }
    CtnRowGeometry { h, h_prime }
}

/// The response side of a CTN that a saved model keeps: everything, besides the
/// coefficients and the covariate basis, that `h(y | x)` depends on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CtnResponseChart {
    knots: Array1<f64>,
    degree: usize,
    median: f64,
}

impl CtnResponseChart {
    pub fn new(knots: Array1<f64>, degree: usize, median: f64) -> Result<Self, String> {
        let chart = Self {
            knots,
            degree,
            median,
        };
        chart.validate()?;
        Ok(chart)
    }

    /// Refuse a chart that defines no transformation. A deserialized chart has
    /// not been through [`Self::new`].
    pub fn validate(&self) -> Result<(), String> {
        if self.degree < 1 {
            return Err("CTN response degree must be at least 1".to_string());
        }
        if !self.median.is_finite() {
            return Err(format!("CTN response median is not finite: {}", self.median));
        }
        if !self
            .knots
            .windows(2)
            .into_iter()
            .all(|pair| pair[0] <= pair[1] && pair[0].is_finite() && pair[1].is_finite())
        {
            return Err("CTN response knots must be finite and non-decreasing".to_string());
        }
        self.support().map(|_| ())
    }

    pub fn knots(&self) -> &Array1<f64> {
        &self.knots
    }

    /// The degree of the slope basis; the value basis is one higher.
    pub fn degree(&self) -> usize {
        self.degree
    }

    pub fn median(&self) -> f64 {
        self.median
    }

    /// Number of response columns `[1, I_1, …, I_K]`.
    pub fn p_resp(&self) -> usize {
        // A knot vector of length m carries m − degree − 2 B-splines of degree
        // `degree + 1`, and one fewer I-spline.
        self.knots.len() - self.degree - 3 + CTN_LOCATION_COLUMNS
    }

    /// The interval `[y_lo, y_hi]` outside which the transformation is affine.
    pub fn support(&self) -> Result<(f64, f64), String> {
        ispline_modelling_interval(self.knots.view(), self.degree)
            .map_err(|error| format!("CTN response knots are unusable: {error}"))?
            .ok_or_else(|| {
                format!(
                    "CTN response knots span no interval at degree {} ({} knots)",
                    self.degree,
                    self.knots.len()
                )
            })
    }

    /// The monotonicity floor and its slope, `[ε·(y − median), ε]`. `ε` has the unit
    /// of `1/y`, so the floor is as small for a response in any unit.
    pub fn floor(&self, y: f64) -> [f64; 2] {
        let slope = CTN_MONOTONICITY_FLOOR_RISE / (self.knots[self.knots.len() - 1] - self.knots[0]);
        [slope * (y - self.median), slope]
    }

    /// The distinct knots of the support, and what every response column adds to the
    /// control steps of a transformation between them ([`super::CtnTransformTable`]).
    ///
    /// Row `cell·p + j`, `p = degree + 1`, is the step from the `j`-th to the next Bernstein
    /// coefficient on the interval `[a, b]` of index `cell`. It is `(b − a)/p` times the
    /// `j`-th Bernstein coefficient of the column's slope `p·N_k/(t_{k+p} − t_k)`, `N_k` the
    /// B-spline of degree `p − 1` on the knots `t_k … t_{k+p}`. That coefficient is the
    /// blossom of `N_k` at `p − 1 − j` copies of `a` and `j` copies of `b`. De Boor's
    /// recurrence reaches it by averages with weights in `[0, 1]`, so no entry is negative.
    pub(crate) fn control_steps(&self) -> Result<(Array1<f64>, Array2<f64>), String> {
        self.support()?;
        let order = self.degree + 1;
        let t = &self.knots;
        let mut knots = t.slice(ndarray::s![order..t.len() - order]).to_vec();
        knots.dedup();
        let mut steps = Array2::<f64>::zeros(((knots.len() - 1) * order, self.p_resp()));
        let mut rows = steps.rows_mut().into_iter();
        let mut blossom = vec![0.0_f64; order];
        for last in order..t.len() - order - 1 {
            let (from, to) = (t[last], t[last + 1]);
            if from == to {
                continue;
            }
            for (copies, mut row) in rows.by_ref().take(order).enumerate() {
                blossom[0] = 1.0;
                for level in 1..order {
                    let at = if level <= copies { to } else { from };
                    let mut carried = 0.0;
                    for i in 0..level {
                        let (low, high) = (t[last + 1 + i - level], t[last + 1 + i]);
                        let share = blossom[i] / (high - low);
                        blossom[i] = carried + (high - at) * share;
                        carried = (at - low) * share;
                    }
                    blossom[level] = carried;
                }
                for (i, &weight) in blossom.iter().enumerate() {
                    let k = last + 1 + i - order;
                    row[k] = weight * (to - from) / (t[k + order] - t[k]);
                }
            }
        }
        Ok((Array1::from_vec(knots), steps))
    }

    /// The value basis `[1, I_k(y)]` and slope basis `[0, M_k(y)]` at arbitrary
    /// responses.
    ///
    /// Past the knots both continue affinely ([`ISplineBoundary::LinearTails`]).
    /// The fitted density is `φ(h)·h'` on the whole line, so `h` has to reach
    /// `±∞`; with the evaluator's default, constant continuation the tails of the
    /// model would be the numerical floor `ε·(y − median)` alone (gam#2600). The
    /// price is that a positive response can be extrapolated below zero; a model
    /// that has to respect a bound belongs on a transformed scale.
    pub fn bases_at(
        &self,
        response: ArrayView1<'_, f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), String> {
        self.support()?;
        if let Some((i, y)) = response.iter().enumerate().find(|(_, y)| !y.is_finite()) {
            return Err(format!("CTN response[{i}] is not finite: {y}"));
        }
        let (value, slope) = ispline_value_and_first_derivative(
            response,
            self.knots.view(),
            self.degree,
            ISplineBoundary::LinearTails,
        )
        .map_err(|error| format!("CTN response basis failed: {error}"))?;
        Ok((
            self.with_location(value, 1.0)?,
            self.with_location(slope, 0.0)?,
        ))
    }

    /// Prepend the location column to a shape basis.
    fn with_location(&self, shape: Array2<f64>, location: f64) -> Result<Array2<f64>, String> {
        if shape.ncols() + CTN_LOCATION_COLUMNS != self.p_resp() {
            return Err(format!(
                "CTN response basis has {} shape columns, the chart {}",
                shape.ncols(),
                self.p_resp() - CTN_LOCATION_COLUMNS
            ));
        }
        let mut basis = Array2::from_elem((shape.nrows(), self.p_resp()), location);
        basis
            .slice_mut(ndarray::s![.., CTN_LOCATION_COLUMNS..])
            .assign(&shape);
        Ok(basis)
    }
}

/// Tail probability at which a reported score is clipped, on both sides.
pub const CTN_SCORE_CLIP_PROBABILITY: f64 = 1.0e-12;

/// The latent scores `Φ⁻¹(F(y_i | x_i))` of responses whose transformation is
/// `h`. The model's CDF is `F = Φ(h)`, so a score is `h` itself; it is clipped to
/// the quantiles of [`CTN_SCORE_CLIP_PROBABILITY`] because a later stage uses it
/// as a covariate.
pub fn ctn_scores(h: &Array1<f64>) -> Result<Array1<f64>, String> {
    if let Some((i, value)) = h.iter().enumerate().find(|(_, value)| !value.is_finite()) {
        return Err(format!("CTN score at row {i} is not finite: h = {value}"));
    }
    let lower = standard_normal_quantile(CTN_SCORE_CLIP_PROBABILITY)?;
    let upper = standard_normal_quantile(1.0 - CTN_SCORE_CLIP_PROBABILITY)?;
    Ok(h.mapv(|value| value.clamp(lower, upper)))
}

/// The clamped knot vector for a response column. The interior knots sit at
/// quantiles of the distinct responses, so a skewed or heavy-tailed response
/// has its knots where its rows are. The boundary knots lie a little outside
/// the extremes. There are never more interior knots than distinct responses
/// between the extremes.
pub(crate) fn ctn_response_knots(
    response: ArrayView1<'_, f64>,
    response_degree: usize,
    response_num_internal_knots: usize,
) -> Result<Array1<f64>, String> {
    let interior = response_num_internal_knots.checked_sub(2).ok_or_else(|| {
        format!("response_num_internal_knots must be at least 2, got {response_num_internal_knots}")
    })?;
    let mut sorted = response.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (min, max) = match sorted[..] {
        [min, .., max] if max > min && (max - min).is_finite() => (min, max),
        _ => return Err("the response needs two distinct finite values".to_string()),
    };
    let support = quantile_knot_support(&sorted);
    // `0.3` and `0.1 + 0.2` are distinct, but an interval between them would be one
    // rounding wide.
    let rounding = (max - min) * f64::EPSILON.sqrt();
    let mut placed: Vec<f64> = Vec::with_capacity(interior);
    for knot in quantile_knots(&support, interior.min(support.len())) {
        if knot - placed.last().unwrap_or(&min) > rounding && max - knot > rounding {
            placed.push(knot);
        }
    }
    let first = placed.first().unwrap_or(&max) - min;
    let last = max - placed.last().unwrap_or(&min);
    // The value basis has degree `response_degree + 1`.
    let repeats = response_degree + 2;
    let mut knots = vec![min - first * CTN_RESPONSE_SUPPORT_GUARD_FRACTION; repeats];
    knots.extend(placed);
    knots.resize(knots.len() + repeats, max + last * CTN_RESPONSE_SUPPORT_GUARD_FRACTION);
    Ok(Array1::from_vec(knots))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::aview1;

    fn chart(knots: &[f64], degree: usize) -> CtnResponseChart {
        CtnResponseChart::new(Array1::from(knots.to_vec()), degree, 0.0).expect("response chart")
    }

    /// Degree 3, one interior knot, support `[-1.2, 1.2]`.
    fn tail_chart() -> CtnResponseChart {
        chart(
            &[-1.2, -1.2, -1.2, -1.2, -1.2, 0.0, 1.2, 1.2, 1.2, 1.2, 1.2],
            3,
        )
    }

    #[test]
    fn row_geometry_is_the_affine_chart() {
        let g = ctn_row_geometry(
            aview1(&[-1.5, 0.8, 1.2]),
            aview1(&[1.0, 0.25, 0.75]),
            aview1(&[0.0, 0.6, 1.1]),
            0.1,
            [0.01, 0.02],
        );
        assert!((g.h - (0.11 - 1.5 + 0.25 * 0.8 + 0.75 * 1.2)).abs() < 1e-15);
        let slope = 0.02 + 0.6 * 0.8 + 1.1 * 1.2;
        assert!((g.h_prime - slope).abs() < 1e-15);
    }

    #[test]
    fn a_score_is_the_transformation_clipped_in_the_far_tails_2600() {
        let h = Array1::from_vec(vec![-3.25, 0.0, 6.5, 37.5, -1.0e5]);
        let scores = ctn_scores(&h).expect("scores");
        assert_eq!(scores.slice(ndarray::s![..3]), h.slice(ndarray::s![..3]));
        let clip = CTN_SCORE_CLIP_PROBABILITY;
        assert_eq!(scores[3], standard_normal_quantile(1.0 - clip).expect("quantile"));
        assert_eq!(scores[4], standard_normal_quantile(clip).expect("quantile"));
        assert!(ctn_scores(&Array1::from_elem(1, f64::NAN)).is_err());
    }

    #[test]
    fn a_chart_that_defines_no_transformation_is_refused() {
        let knots = tail_chart().knots;
        let refused = |knots: Array1<f64>, degree, median| {
            CtnResponseChart::new(knots, degree, median).expect_err("must be refused")
        };
        assert!(refused(knots.clone(), 0, 0.0).contains("degree"));
        assert!(refused(knots.clone(), 3, f64::NAN).contains("median"));
        assert!(refused(knots.slice(ndarray::s![..4]).to_owned(), 3, 0.0).contains("unusable"));
        assert!(refused(Array1::zeros(11), 3, 0.0).contains("no interval"));
        let mut decreasing = knots.clone();
        decreasing[5] = -3.0;
        assert!(refused(decreasing, 3, 0.0).contains("non-decreasing"));
    }

    #[test]
    fn the_chart_of_a_response_moves_with_its_unit() {
        for unit in [1.0e-12, 1.0, 1.0e12] {
            let response = Array1::from_vec(vec![5.0, -0.2, 0.0, 0.3, -4.0]) * unit;
            let knots = ctn_response_knots(response.view(), 3, 5).expect("response knots");
            let chart = CtnResponseChart::new(knots, 3, 0.0).expect("response chart");
            let (lo, hi) = chart.support().map(|(lo, hi)| (lo / unit, hi / unit)).expect("support");
            // Knots at -0.1, 0 and 0.15: the end intervals are 3.9 and 4.85 wide.
            assert!((-4.0 - lo - 3.9e-3).abs() < 1e-12 && (hi - 5.0 - 4.85e-3).abs() < 1e-12);
            let width = 9.0 + 8.75e-3;
            let [value, slope] = chart.floor(width * unit);
            assert!((value - 1.0e-8).abs() < 1e-20 && (slope * unit * width - 1.0e-8).abs() < 1e-20);
        }
        assert!(ctn_response_knots(aview1(&[2.0; 5]), 3, 5).is_err());
    }

    #[test]
    fn the_knots_of_a_skewed_response_split_its_rows_evenly() {
        let rows = 1000;
        let response = Array1::from_shape_fn(rows, |i| {
            standard_normal_quantile((i as f64 + 0.5) / rows as f64).expect("a quantile").exp()
        });
        let knots = ctn_response_knots(response.view(), 3, 10).expect("response knots");
        let inner = &knots.as_slice().expect("contiguous")[4..knots.len() - 4];
        assert_eq!(inner.len(), 8 + 2);
        for pair in inner.windows(2) {
            let held = response.iter().filter(|&&y| pair[0] <= y && y < pair[1]).count();
            assert!(held.abs_diff(rows / 9) <= 1, "{held} rows in {pair:?}");
        }
        // Ties: one knot at the one value between the extremes, none for two values.
        let count = |y: &[f64]| ctn_response_knots(aview1(y), 3, 10).expect("knots").len() - 2 * 5;
        assert_eq!(count(&[0.0, 1.0, 1.0, 1.0, 0.0, 2.0]), 1);
        assert_eq!(count(&[0.0, 1.0, 1.0, 1.0, 0.0]), 0);
        // No interval of one rounding.
        assert_eq!(count(&[0.0, 0.3, 0.1 + 0.2, 1.0]), 1);
    }

    fn table(chart: &CtnResponseChart, alpha: &Array1<f64>) -> super::super::CtnTransformTable {
        let rows = alpha.view().insert_axis(ndarray::Axis(0)).to_owned();
        super::super::CtnTransformTable::new(chart, &rows, aview1(&[0.25])).expect("table")
    }

    #[test]
    fn the_table_is_the_transformation() {
        // Student's t with 2 degrees of freedom. Half the rows lie within 2 % of the range.
        let rows = 400;
        let response = Array1::from_shape_fn(rows, |i| {
            let p = (i as f64 + 0.5) / rows as f64;
            (2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt()
        });
        // Where the table is read: at the responses and past both ends.
        let mut at = response.clone();
        (at[0], at[rows - 1]) = (-60.0, 60.0);
        for degree in [1, 2, 3, 6] {
            let knots = ctn_response_knots(response.view(), degree, 10).expect("response knots");
            let chart = CtnResponseChart::new(knots, degree, 0.1).expect("response chart");
            // Shapes of unequal height, one of them absent, from -3 on.
            let alpha = Array1::from_shape_fn(chart.p_resp(), |k| match k {
                0 => -3.0,
                4 => 0.0,
                k => 0.2 + 0.7 * (k % 3) as f64,
            });
            let table = table(&chart, &alpha);
            let (value, slope) = chart.bases_at(at.view()).expect("bases");
            for (i, &y) in at.iter().enumerate() {
                let exact =
                    ctn_row_geometry(alpha.view(), value.row(i), slope.row(i), 0.25, chart.floor(y));
                let rounding = 1e-12 * (1.0 + exact.h.abs());
                let gap = (table.evaluate(0, y) - exact.h).abs();
                assert!(gap < rounding, "degree {degree}: h is off by {gap:e} at {y}");
                let (inverse, rate) = table.invert_with_slope(0, exact.h);
                let gap = (inverse - y).abs() * exact.h_prime;
                assert!(gap < rounding, "degree {degree}: h⁻¹ is off by {gap:e} at {y}");
                let gap = (rate * exact.h_prime - 1.0).abs();
                assert!(gap < 1e-9, "degree {degree}: its slope is off by {gap:e} at {y}");
            }
        }
    }

    #[test]
    fn a_transformation_never_falls_where_only_its_floor_rises() {
        // Three knots within a millionth of the range, beside two wide intervals. The
        // floor rises by less than a rounding between them.
        let mut knots = vec![-1.0e6; 5];
        knots.extend([-0.3, 0.1, 0.4]);
        knots.resize(13, 1.0e6);
        let chart = chart(&knots, 3);
        // Every shape alone, and every pair with a gap of zeros between them.
        for first in 1..chart.p_resp() {
            for last in first..chart.p_resp() {
                let mut alpha = Array1::<f64>::zeros(chart.p_resp());
                (alpha[0], alpha[first], alpha[last]) = (-0.35, 0.7, 1.3);
                let table = table(&chart, &alpha);
                let latent = table.latent();
                assert!(latent.row(0).windows(2).into_iter().all(|pair| pair[0] <= pair[1]));
                let mut previous = f64::NEG_INFINITY;
                for step in 0..=200 {
                    let y = table.invert(0, -4.03 + 0.04 * step as f64);
                    assert!(y > previous, "shapes {first} and {last}: {y} after {previous}");
                    previous = y;
                }
            }
        }
    }

    #[test]
    fn response_bases_carry_the_location_column_and_a_zero_derivative_column() {
        let y = Array1::from_vec(vec![-1.2, -0.3, 0.4, 1.2]);
        let (value, derivative) = tail_chart().bases_at(y.view()).expect("bases");
        assert_eq!(value.nrows(), 4);
        assert_eq!(value.ncols(), derivative.ncols());
        for i in 0..4 {
            assert_eq!(value[[i, 0]], 1.0, "location column must be 1");
            assert_eq!(derivative[[i, 0]], 0.0, "location column carries no slope");
        }
        // Anchored I-splines: every shape column is 0 at the left boundary knot
        // and 1 at the right one.
        for k in CTN_LOCATION_COLUMNS..value.ncols() {
            assert!(
                value[[0, k]].abs() < 1e-12,
                "I_{k}(y_lo) = {} is not 0",
                value[[0, k]]
            );
            assert!(
                (value[[3, k]] - 1.0).abs() < 1e-12,
                "I_{k}(y_hi) = {} is not 1",
                value[[3, k]]
            );
        }
    }

    #[test]
    fn response_bases_continue_affinely_past_the_knots_2600() {
        // The defect gam#2600 left behind: `I_k` saturated outside the knot
        // range and `M_k` was zero there, so the CTN transform's whole exterior
        // was `h(y_b) + ε·(y − y_b)` with `ε = 1e-8`. The basis must instead
        // continue at its own boundary derivative.
        let chart = tail_chart();
        let (y_lo, y_hi) = chart.support().expect("support");
        let steps = [1.0e-6_f64, 0.25, 3.0, 250.0];
        let mut points = vec![y_lo, y_hi];
        for step in steps {
            points.push(y_lo - step);
            points.push(y_hi + step);
        }
        let y = Array1::from_vec(points);
        let (value, derivative) = chart.bases_at(y.view()).expect("bases with tails");

        // Row 0 / row 1 are the two anchors; every exterior row is the anchor
        // plus its own distance times the anchor's slope, and carries exactly
        // the anchor's slope.
        for (index, &point) in y.iter().enumerate().skip(2) {
            let (anchor_row, anchor) = if point < y_lo { (0, y_lo) } else { (1, y_hi) };
            let step = point - anchor;
            for k in CTN_LOCATION_COLUMNS..value.ncols() {
                let slope = derivative[[anchor_row, k]];
                let expected = value[[anchor_row, k]] + step * slope;
                assert!(
                    (value[[index, k]] - expected).abs() <= 1.0e-12 * expected.abs().max(1.0),
                    "column {k} at y={point} is {} not the affine continuation {expected}",
                    value[[index, k]]
                );
                assert!(
                    (derivative[[index, k]] - slope).abs() <= 1.0e-15,
                    "column {k} at y={point} has slope {} not the boundary slope {slope}",
                    derivative[[index, k]]
                );
            }
        }

        // Non-degeneracy: the continuation would be vacuous if the boundary
        // derivative were zero, which is exactly the state this replaces.
        let lower_slope: f64 = derivative
            .row(0)
            .iter()
            .skip(CTN_LOCATION_COLUMNS)
            .sum::<f64>();
        let upper_slope: f64 = derivative
            .row(1)
            .iter()
            .skip(CTN_LOCATION_COLUMNS)
            .sum::<f64>();
        assert!(
            lower_slope > 1.0e-3 && upper_slope > 1.0e-3,
            "the boundary derivatives the continuation is anchored at are degenerate: \
             lower={lower_slope:.6e} upper={upper_slope:.6e}"
        );
    }

    #[test]
    fn response_bases_are_c1_across_both_boundary_knots_2600() {
        // The invariant that separates "extrapolates" from "saturates" with no
        // tolerance to argue about: `M_k` has no jump at the boundary. Before
        // this, the jump was the whole boundary derivative (O(1) inside, exactly
        // 0 outside).
        let delta = 1.0e-9_f64;
        let y = Array1::from_vec(vec![-1.2 - delta, -1.2 + delta, 1.2 - delta, 1.2 + delta]);
        let (value, derivative) =
            tail_chart().bases_at(y.view()).expect("bases across the knots");
        for (outside, inside) in [(0usize, 1usize), (3usize, 2usize)] {
            // Scale every comparison by the largest slope the interior row
            // carries: the boundary derivative lives in one column, and the
            // question is whether that column survives the crossing at all.
            let scale = derivative
                .row(inside)
                .iter()
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            assert!(
                scale > 1.0e-3,
                "the interior boundary derivative is already degenerate ({scale:.6e}); \
                 there is nothing for the continuation to match"
            );
            for k in CTN_LOCATION_COLUMNS..value.ncols() {
                let jump = (derivative[[outside, k]] - derivative[[inside, k]]).abs();
                assert!(
                    jump <= 1.0e-4 * scale,
                    "M_{k} jumps by {jump:.6e} across a boundary knot (inside {:.6e}, \
                     outside {:.6e}); before gam#2600's continuation this jump WAS the whole \
                     boundary derivative",
                    derivative[[inside, k]],
                    derivative[[outside, k]]
                );
                let value_jump = (value[[outside, k]] - value[[inside, k]]).abs();
                assert!(
                    value_jump <= 1.0e-4 * scale.max(1.0),
                    "I_{k} jumps by {value_jump:.6e} across a boundary knot"
                );
            }
        }
    }

    #[test]
    fn the_transform_is_strictly_increasing_and_unbounded_on_the_whole_line_2600() {
        // The modelling consequence, on a feasible coefficient vector: with
        // `α ≥ 0` (the Khatri-Rao monotonicity cone) the transform must run from
        // −∞ to +∞ so that `F = Φ(h)` is a proper CDF. Before this it ran
        // between two finite plateaux joined by the `1e-8` floor, so the model
        // needed `Δy ~ 1e8` to spend its tail mass.
        let chart = tail_chart();
        // `α₀ = 0` and every shape coordinate 1: a feasible, strictly monotone
        // transformation.
        let mut alpha = Array1::from_elem(chart.p_resp(), 1.0);
        alpha[0] = 0.0;
        let far = Array1::from_vec(vec![-1.0e3, -1.2, 0.0, 1.2, 1.0e3]);
        let (value, slope) = chart.bases_at(far.view()).expect("far bases");
        let mut previous = f64::NEG_INFINITY;
        let mut extremes = Vec::new();
        for row in 0..far.len() {
            let geometry = ctn_row_geometry(alpha.view(), value.row(row), slope.row(row), 0.0, [0.0; 2]);
            assert!(
                geometry.h > previous,
                "h is not strictly increasing at y={}: {} <= {previous}",
                far[row],
                geometry.h
            );
            previous = geometry.h;
            assert!(
                geometry.h_prime > 1.0e-3,
                "h' at y={} collapsed to {:.6e}; the exterior slope must be the boundary \
                 derivative, not the monotonicity floor",
                far[row],
                geometry.h_prime
            );
            if row == 0 || row + 1 == far.len() {
                extremes.push(geometry.h);
            }
        }
        // `h` really does reach the far tails of the standard normal: at
        // `|y| = 1e3` the latent is hundreds of sigma, not the `±U` plateau.
        assert!(
            extremes[0] < -1.0e2 && extremes[1] > 1.0e2,
            "the transform is still bounded outside its knots: h(-1e3)={:.6e}, h(1e3)={:.6e}",
            extremes[0],
            extremes[1]
        );
    }

    #[test]
    fn response_bases_inside_the_knots_are_untouched_by_the_continuation_2600() {
        // The fit only ever evaluates strictly inside the certified support
        // (`ctn_response_knots` guards it by 0.1 % of each end interval), so the
        // continuation must be bit-identical there or it would silently move
        // every fitted model.
        let chart = tail_chart();
        let interior = Array1::from_vec(vec![-1.2, -0.9, -0.3, 0.0, 0.4, 1.1, 1.2]);
        let (interior_value, interior_derivative) =
            chart.bases_at(interior.view()).expect("interior");
        // Same points, evaluated in a batch that also contains exterior rows, so
        // the continuation branch is definitely taken.
        let mut mixed = interior.to_vec();
        mixed.push(-9.0);
        mixed.push(9.0);
        let mixed = Array1::from_vec(mixed);
        let (mixed_value, mixed_derivative) = chart.bases_at(mixed.view()).expect("mixed");
        for row in 0..interior.len() {
            for k in 0..interior_value.ncols() {
                assert_eq!(
                    interior_value[[row, k]].to_bits(),
                    mixed_value[[row, k]].to_bits(),
                    "interior value moved at (row {row}, column {k})"
                );
                assert_eq!(
                    interior_derivative[[row, k]].to_bits(),
                    mixed_derivative[[row, k]].to_bits(),
                    "interior derivative moved at (row {row}, column {k})"
                );
            }
        }
    }
}

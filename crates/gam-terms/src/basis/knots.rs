//! Where the knots of a spline go: evenly, at quantiles of the data, evenly at first and then only
//! where there are data, or where somebody wants them.

use std::cmp::Reverse;

use super::*;

/// `interior` between `degree + 1` copies of each end of the range.
///
/// With simple knots at the ends, some functions would have most of their support outside the
/// range. Their columns would be nearly zero and the design ill-conditioned.
pub(crate) fn clamped_knots(
    (low, high): (f64, f64),
    interior: impl IntoIterator<Item = f64>,
    degree: usize,
) -> Array1<f64> {
    let mut knots = vec![low; degree + 1];
    knots.extend(interior);
    knots.resize(knots.len() + degree + 1, high);
    Array1::from(knots)
}

/// The clamped knots that a [`BSplineKnotSpec::Automatic`] has on `data`.
pub(crate) fn automatic_knot_vector(
    data: ArrayView1<'_, f64>,
    num_internal_knots: usize,
    placement: BSplineKnotPlacement,
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    match placement {
        BSplineKnotPlacement::Uniform => {
            generate_full_knot_vector(finite_data_range(data)?, num_internal_knots, degree)
        }
        BSplineKnotPlacement::Quantile | BSplineKnotPlacement::QuantileOrUniform => {
            generate_full_knot_vector_quantile(data, num_internal_knots, degree)
        }
        BSplineKnotPlacement::Refined { root } => {
            refined_knots(data, root, num_internal_knots, degree)
        }
    }
}

/// What a [`BSplineKnotSpec::Automatic`] came to with these clamped `knots`.
///
/// Refined knots are even if every interval between the first ones was halved as often. They are
/// then the same numbers as here, so no tolerance has to tell rounding from a knot elsewhere.
pub(crate) fn realized_knot_placement(
    placement: BSplineKnotPlacement,
    knots: &Array1<f64>,
    degree: usize,
) -> Result<RealizedKnotPlacement, BasisError> {
    Ok(match placement {
        BSplineKnotPlacement::Uniform => RealizedKnotPlacement::Uniform,
        BSplineKnotPlacement::Quantile | BSplineKnotPlacement::QuantileOrUniform => {
            RealizedKnotPlacement::Quantile
        }
        BSplineKnotPlacement::Refined { root } => {
            let range = (knots[0], knots[knots.len() - 1]);
            let inner = knots.len() - 2 * (degree + 1);
            let first = root.map_or(inner, |root| root.min(inner));
            let mut halved = generate_full_knot_vector(range, first, degree)?.to_vec();
            halved.drain(..degree);
            halved.truncate(first + 2);
            while halved.len() < inner + 2 {
                let halves = halved.windows(2).flat_map(|ends| [ends[0], midpoint(ends[0], ends[1])]);
                halved = halves.chain([range.1]).collect();
            }
            if halved.iter().eq(knots.iter().skip(degree).take(inner + 2)) {
                RealizedKnotPlacement::Uniform
            } else {
                RealizedKnotPlacement::Refined
            }
        }
    })
}

fn midpoint(left: f64, right: f64) -> f64 {
    left + 0.5 * (right - left)
}

/// The smallest and the largest value.
fn finite_data_range(data: ArrayView1<'_, f64>) -> Result<(f64, f64), BasisError> {
    if data.is_empty() {
        crate::bail_invalid_basis!("cannot infer knot range from empty data");
    }
    if data.iter().any(|v| !v.is_finite()) {
        crate::bail_invalid_basis!("automatic knot placement requires finite data values");
    }
    Ok(data.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &x| {
        (if x < low { x } else { low }, if x > high { x } else { high })
    }))
}

fn sorted(data: ArrayView1<'_, f64>) -> Vec<f64> {
    let mut values = data.to_vec();
    values.sort_by(f64::total_cmp);
    values
}

/// Clamped knots with evenly spaced ones between the ends.
pub fn generate_full_knot_vector(
    data_range: (f64, f64),
    num_internal_knots: usize,
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    let (low, high) = data_range;
    if low == high {
        return Err(BasisError::DegenerateRange(num_internal_knots));
    }
    let width = (high - low) / (num_internal_knots as f64 + 1.0);
    let interior = (1..=num_internal_knots).map(|i| low + i as f64 * width);
    Ok(clamped_knots(data_range, interior, degree))
}

/// The value at a `position` between the indices of `values`, linear between neighbours.
fn value_at(values: &[f64], position: f64) -> f64 {
    let (below, above) = (position.floor() as usize, position.ceil() as usize);
    if below == above {
        return values[below];
    }
    let share = position - below as f64;
    values[below] * (1.0 - share) + values[above] * share
}

/// The distinct values of `sorted` (ascending) strictly between its first and its last.
///
/// [`generate_full_knot_vector_quantile`] has its knots at quantiles of these, and never more of
/// them.
pub fn quantile_knot_support(sorted: &[f64]) -> Vec<f64> {
    let (Some(&low), Some(&high)) = (sorted.first(), sorted.last()) else {
        return Vec::new();
    };
    let mut support: Vec<f64> = sorted.iter().copied().filter(|&x| low < x && x < high).collect();
    support.dedup();
    support
}

/// `count` knots at evenly spaced quantiles of the ascending values `support`.
pub fn quantile_knots(support: &[f64], count: usize) -> impl Iterator<Item = f64> + '_ {
    let last = support.len().saturating_sub(1) as f64;
    (1..=count).map(move |j| value_at(support, j as f64 / (count + 1) as f64 * last))
}

/// Clamped knots of [`BSplineKnotPlacement::Quantile`] on the range of `data`: as many between the
/// ends as asked for, but at most one for each distinct value there.
pub fn generate_full_knot_vector_quantile(
    data: ArrayView1<'_, f64>,
    num_internal_knots: usize,
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    let (low, high) = finite_data_range(data)?;
    if low == high {
        return Err(BasisError::DegenerateRange(num_internal_knots));
    }
    let support = quantile_knot_support(&sorted(data));
    let mut interior = Vec::new();
    let mut last = low;
    for knot in quantile_knots(&support, num_internal_knots.min(support.len())) {
        // Between values that differ by rounding, two knots can fall on one number.
        if knot > last && knot < high {
            interior.push(knot);
            last = knot;
        }
    }
    Ok(clamped_knots((low, high), interior, degree))
}

/// `k` knots at evenly spaced quantiles of the distinct values of `data`, the outer ones at its
/// ends: where mgcv has those of a cubic regression spline.
pub(crate) fn select_cr_knots(
    data: ArrayView1<'_, f64>,
    k: usize,
) -> Result<Array1<f64>, BasisError> {
    if k < 2 {
        crate::bail_invalid_basis!("cubic regression spline requires k >= 2, got {k}");
    }
    finite_data_range(data)?;
    let mut distinct = sorted(data);
    distinct.dedup();
    let count = distinct.len();
    if count < k {
        crate::bail_invalid_basis!(
            "cubic regression spline with k={k} requires at least {k} distinct \
             values, got {count}"
        );
    }
    let last = (count - 1) as f64;
    let knots: Vec<f64> =
        (0..k).map(|j| value_at(&distinct, j as f64 * last / (k - 1) as f64)).collect();
    // Between values that differ by rounding, two knots can fall on one number.
    if knots.windows(2).any(|pair| pair[0] >= pair[1]) {
        crate::bail_invalid_basis!(
            "cr knot placement produced non-increasing knots (too many knots \
             for the data spread); reduce k"
        );
    }
    Ok(Array1::from(knots))
}

/// Clamped knots of [`BSplineKnotPlacement::Refined`] on the range of `data`.
///
/// A value on a knot is in the interval to its right, as where the basis is evaluated, and the
/// largest one is in the last interval.
fn refined_knots(
    data: ArrayView1<'_, f64>,
    root: Option<usize>,
    num_internal_knots: usize,
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    let data_range = finite_data_range(data)?;
    let root = root.unwrap_or(num_internal_knots);
    let even = generate_full_knot_vector(data_range, num_internal_knots.min(root), degree)?;
    if num_internal_knots <= root {
        return Ok(even);
    }
    let mut interior: Vec<f64> = even.iter().copied().skip(degree + 1).take(root).collect();
    let mut distinct = sorted(data);
    distinct.dedup();
    while interior.len() < num_internal_knots {
        // The intervals that a knot can split: how many values each holds, its place and that knot.
        let mut splits = Vec::with_capacity(interior.len() + 1);
        let mut start = 0;
        for place in 0..=interior.len() {
            let left = if place == 0 { data_range.0 } else { interior[place - 1] };
            let (right, end) = match interior.get(place) {
                Some(&right) => (right, distinct.partition_point(|&value| value < right)),
                None => (data_range.1, distinct.len()),
            };
            let held = &distinct[start..end];
            if held.len() >= 2
                && let Some(knot) = separating_dyadic_point(left, right, held)
            {
                splits.push((Reverse(held.len()), place, knot));
            }
            start = end;
        }
        if splits.is_empty() {
            crate::bail_invalid_basis!(
                "no knot interval of {} internal knots holds two separable distinct values; \
                 {} internal knots exceed what the {} distinct covariate values resolve",
                interior.len(),
                num_internal_knots,
                distinct.len()
            );
        }
        splits.sort_by_key(|&(held, place, _)| (held, place));
        splits.truncate(num_internal_knots - interior.len());
        interior.extend(splits.iter().map(|&(.., knot)| knot));
        interior.sort_by(f64::total_cmp);
    }
    Ok(clamped_knots(data_range, interior, degree))
}

/// The coarsest dyadic point of the interval with some of the ascending distinct values `held` (at
/// least two) on both sides. `None` if no number strictly inside the interval separates them.
fn separating_dyadic_point(mut left: f64, mut right: f64, held: &[f64]) -> Option<f64> {
    loop {
        let mid = midpoint(left, right);
        if !(mid > left && mid < right) {
            return None;
        }
        let below = held.partition_point(|&v| v < mid);
        if below == 0 {
            left = mid;
        } else if below == held.len() {
            right = mid;
        } else {
            return Some(mid);
        }
    }
}

/// Clamped knots with those of `knots=[...]` between the ends of the data, in any order. As in
/// mgcv, the ends are added to them, so the spline spans the data whatever knots are given.
pub(crate) fn clamped_knot_vector_from_internal_positions(
    data_range: (f64, f64),
    internal_positions: &[f64],
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    let (low, high) = data_range;
    if !(low.is_finite() && high.is_finite()) {
        crate::bail_invalid_basis!(
            "explicit knots require a finite data range, got ({low:.6e}, {high:.6e})"
        );
    }
    if low >= high {
        return Err(BasisError::InvalidRange(low, high));
    }
    let tolerance = 1e-12 * (high - low);
    for &knot in internal_positions {
        if !knot.is_finite() {
            crate::bail_invalid_basis!("explicit knot position {knot:.6e} is not finite");
        }
        if knot <= low + tolerance || knot >= high - tolerance {
            crate::bail_invalid_basis!(
                "explicit internal knot {knot:.6e} must lie strictly inside the data range \
                 ({low:.6e}, {high:.6e}); boundary knots are added automatically"
            );
        }
    }
    let interior = sorted(ndarray::aview1(internal_positions));
    if let Some(pair) = interior.windows(2).find(|pair| pair[1] - pair[0] <= tolerance) {
        crate::bail_invalid_basis!(
            "explicit internal knots must be strictly increasing; \
             found a duplicate/near-duplicate near {:.6e}",
            pair[0]
        );
    }
    Ok(clamped_knots(data_range, interior, degree))
}

#[cfg(test)]
mod knot_scale_invariance_tests {
    use super::*;
    use ndarray::Array1;

    fn clamped_cubic_knots(scale: f64) -> Array1<f64> {
        clamped_knots((0.0, scale), [0.2, 0.4, 0.6, 0.8].map(|share| share * scale), 3)
    }

    fn row_at(x: f64, knots: ArrayView1<f64>, degree: usize) -> Vec<f64> {
        let rows = BsplineRows::new(knots, degree, 0).expect("valid clamped knots");
        rows.dense(ndarray::aview1(&[x])).into_iter().collect()
    }

    /// Regression for #2292: the Cox–de Boor recurrence is scale-free (its terms
    /// are ratios `(x - t_i)/(t_{i+k} - t_i)`), so partition-of-unity must hold
    /// on a small-magnitude domain exactly as it does at unit scale. An
    /// *absolute* `1e-12` knot-span floor once zeroed distinct-but-small spans,
    /// collapsing whole basis rows to zero.
    #[test]
    fn bspline_partition_of_unity_is_scale_invariant() {
        let degree = 3;
        // Unit-scale sanity: partition of unity holds (this is the control).
        let ref_knots = clamped_cubic_knots(1.0);
        for &frac in &[0.05, 0.3, 0.55, 0.72, 0.95] {
            let s: f64 = row_at(frac, ref_knots.view(), degree).iter().sum();
            assert!(
                (s - 1.0).abs() < 1e-12,
                "unit-scale partition sum {s} != 1 at {frac}"
            );
        }

        // Tiny-scale domain (magnitude 1e-12): the smallest distinct knot span
        // here is 2e-13, below that floor.
        let scale = 1e-12;
        let tiny_knots = clamped_cubic_knots(scale);
        for &frac in &[0.05, 0.3, 0.55, 0.72, 0.95] {
            let s: f64 = row_at(frac * scale, tiny_knots.view(), degree).iter().sum();
            assert!(
                (s - 1.0).abs() < 1e-9,
                "scale-invariance broken: partition sum {s} != 1 at x={} (scale {scale})",
                frac * scale
            );
        }
    }

    /// Regression for #2315: a point on the right end of a clamped knot vector
    /// lies in no half-open span `[t_i, t_{i+1})`, yet its row must be the left
    /// limit, `B_{K−1}(t_max) = 1` with every other entry zero, not an all-zero
    /// row that drops the observation. It must hold at any scale of `x`.
    #[test]
    fn clamped_bspline_right_endpoint_row_is_nontrivial_and_scale_invariant_2315() {
        let degree = 3;
        for scale in [1e-9_f64, 1.0, 1e9] {
            let knots = clamped_cubic_knots(scale);
            let row = row_at(knots[knots.len() - 1], knots.view(), degree);
            let (last, others) = row.split_last().expect("nonempty row");
            assert!((last - 1.0).abs() < 1e-12, "B_last(t_max) = {last} at scale {scale}");
            assert!(others.iter().all(|&v| v == 0.0), "{others:?} at scale {scale}");
        }
    }

    /// Two knots are one, or a knot lies on an end, by the share of the range between them. An
    /// absolute floor of `1e-12` refused every knot of a covariate with a range below it.
    #[test]
    fn explicit_knots_are_accepted_and_refused_alike_at_every_scale() {
        for scale in [1e-13_f64, 1.0, 1e13] {
            let place = |shares: [f64; 2]| {
                let positions = shares.map(|share| share * scale);
                clamped_knot_vector_from_internal_positions((0.0, scale), &positions, 3)
            };
            let expected = clamped_knots((0.0, scale), [0.25 * scale, 0.5 * scale], 3);
            assert_eq!(place([0.5, 0.25]).expect("two knots inside the range"), expected);
            assert!(place([0.5, 0.5 + 1e-14]).is_err(), "one knot twice at scale {scale}");
            assert!(place([0.5, 1.0]).is_err(), "a knot on the end at scale {scale}");
        }
    }

    /// A narrow span is not a repeated knot, and a repeated knot is one at any
    /// scale: a basis function whose `degree + 1` span collapses to exactly
    /// zero (`t[i+degree+1] == t[i]`) still has zero support and must be
    /// rejected by `validate_knot_spans_nondegenerate`, at any scale.
    #[test]
    fn exact_repeated_knot_degeneracy_still_rejected() {
        let degree = 2;
        for &scale in &[1.0, 1e-12] {
            // t[3] == t[0] == 0 -> basis function 0 has zero support.
            let knots = Array1::from(vec![0.0, 0.0, 0.0, 0.0, scale, scale, scale]);
            let err = validate_knot_spans_nondegenerate(knots.view(), degree)
                .expect_err("zero-support basis must be rejected at scale {scale}");
            assert!(
                matches!(err, BasisError::InvalidKnotVector(_)),
                "expected InvalidKnotVector, got {err:?} at scale {scale}"
            );
        }
    }
}

#[cfg(test)]
mod quantile_knot_support_tests {
    use super::*;
    use ndarray::array;

    /// #3179 item 7: the quantile support is the exact set of distinct values
    /// strictly between the extremes, and any interior count within it places
    /// strictly increasing interior knots on tied data.
    #[test]
    fn quantile_knots_increase_strictly_within_the_exact_support_3179() {
        let data = array![3.0, 0.0, 1.0, 5.0, 1.0, 3.0, 0.0, 2.0, 1.0, 5.0, 3.0, 2.0];
        let mut sorted = data.to_vec();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(quantile_knot_support(&sorted), vec![1.0, 2.0, 3.0]);
        let degree = 2;
        for num_internal_knots in 1..=3 {
            let knots = generate_full_knot_vector_quantile(data.view(), num_internal_knots, degree)
                .expect("quantile placement within the support");
            let interior = &knots.as_slice().expect("contiguous knots")
                [degree + 1..degree + 1 + num_internal_knots];
            assert!(
                interior.windows(2).all(|w| w[0] < w[1]),
                "{num_internal_knots} interior knots must increase strictly, got {interior:?}"
            );
            assert!(interior.iter().all(|&k| k > 0.0 && k < 5.0));
        }
    }

    /// A request beyond the support ends at one knot per value of it, whatever the number of
    /// rows: two values, or three rows, are no reason to refuse it (#340).
    #[test]
    fn quantile_knots_end_at_one_per_interior_value() {
        for (data, interior) in [
            (array![0.0, 5.0, 5.0, 0.0], vec![]),
            (array![0.0, 1.0, 5.0], vec![1.0]),
            (array![0.0, 1.0, 4.0, 4.0, 5.0], vec![2.0, 3.0]),
        ] {
            let knots = generate_full_knot_vector_quantile(data.view(), 9, 3).expect("knots");
            let expected = [vec![0.0; 4], interior, vec![5.0; 4]].concat();
            assert_eq!(knots.to_vec(), expected, "{data}");
        }
    }

    #[test]
    fn quantile_support_is_empty_without_interior_values_3179() {
        assert!(quantile_knot_support(&[]).is_empty());
        assert!(quantile_knot_support(&[4.0, 4.0, 4.0]).is_empty());
        assert!(quantile_knot_support(&[1.0, 1.0, 2.0, 2.0]).is_empty());
    }

    /// Knot placement returns endpoints = min/max and strictly increasing knots.
    #[test]
    fn cr_knots_span_data_and_increase() {
        let data = Array1::from((0..50).map(|i| i as f64 / 49.0).collect::<Vec<_>>());
        let knots = select_cr_knots(data.view(), 5).unwrap();
        assert_eq!(knots.len(), 5);
        assert!((knots[0] - 0.0).abs() < 1e-12);
        assert!((knots[4] - 1.0).abs() < 1e-12);
        for i in 1..5 {
            assert!(knots[i] > knots[i - 1]);
        }
    }
}

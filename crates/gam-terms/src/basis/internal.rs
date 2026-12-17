//! Clamped knot-vector generation: uniform, quantile and refined-uniform
//! placement of the interior knots.

use super::*;

/// Generates the full knot vector with clamped boundary knots.
///
/// Standard B-spline construction: boundary values are repeated (degree + 1) times
/// to ensure the basis functions are well-supported across the entire data domain.
/// This prevents "ghost" basis functions with support mostly outside the data range,
/// which would create near-zero columns in the design matrix and ill-conditioned systems.
pub fn generate_full_knot_vector(
    data_range: (f64, f64),
    num_internal_knots: usize,
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    let (minval, maxval) = data_range;

    // Double-check for degenerate range - this should be caught by the public function
    // but we add it here as a defensive measure
    if minval == maxval {
        return Err(BasisError::DegenerateRange(num_internal_knots));
    }

    let h = (maxval - minval) / (num_internal_knots as f64 + 1.0);
    let total_knots = num_internal_knots + 2 * (degree + 1);

    let mut knots = Vec::with_capacity(total_knots);

    // Clamped start: repeat minval (degree + 1) times
    for _ in 0..=degree {
        knots.push(minval);
    }

    // Internal knots: uniformly spaced
    for i in 1..=num_internal_knots {
        knots.push(minval + i as f64 * h);
    }

    // Clamped end: repeat maxval (degree + 1) times
    for _ in 0..=degree {
        knots.push(maxval);
    }

    Ok(Array::from_vec(knots))
}

/// The support quantile interior knots are placed on: the distinct values of
/// `sorted` (ascending) that lie strictly between its first and last entries.
///
/// `generate_full_knot_vector_quantile` interpolates its knots on this set, so
/// its knots increase strictly whenever the set is non-empty. A caller that
/// sizes a quantile knot vector reads the set from here and never places more
/// interior knots than it has values.
pub fn quantile_knot_support(sorted: &[f64]) -> Vec<f64> {
    let (Some(&minval), Some(&maxval)) = (sorted.first(), sorted.last()) else {
        return Vec::new();
    };
    let mut support: Vec<f64> = Vec::with_capacity(sorted.len());
    for &x in sorted {
        if x <= minval || x >= maxval || support.last() == Some(&x) {
            continue;
        }
        support.push(x);
    }
    support
}

/// `count` knots at evenly spaced quantiles of the ascending values `support`,
/// interpolated between neighbours.
pub fn quantile_knots(support: &[f64], count: usize) -> impl Iterator<Item = f64> + '_ {
    let last = support.len().saturating_sub(1) as f64;
    (1..=count).map(move |j| {
        let pos = j as f64 / (count + 1) as f64 * last;
        let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
        if lo == hi {
            return support[lo];
        }
        let frac = pos - lo as f64;
        support[lo] * (1.0 - frac) + support[hi] * frac
    })
}

/// Generates a clamped full knot vector with internal knots placed at empirical quantiles.
pub(super) fn generate_full_knot_vector_quantile(
    data: ArrayView1<'_, f64>,
    num_internal_knots: usize,
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    if data.is_empty() {
        crate::bail_invalid_basis!("cannot generate quantile knots from empty data");
    }
    if data.iter().any(|x| !x.is_finite()) {
        crate::bail_invalid_basis!("quantile knot placement requires finite data");
    }

    // Up-front minimum-n check (issue #340): auto-knot quantile placement
    // requires enough evaluation points to span both clamped boundaries and
    // every requested interior knot.  The interior support is everything
    // strictly between min(t) and max(t), which is `len(t) - 2` points in
    // the best case (one minimum, one maximum, the rest interior).  With
    // `num_internal_knots` knots we need at least `num_internal_knots`
    // distinct interior values; we also need `len(t) >= degree + 1` so the
    // clamped knot vector defines a non-degenerate basis.  When either
    // bound is violated, emit a user-correctable diagnostic rather than
    // the cryptic "non-interior knot" / "distinct interior support"
    // messages from deeper in the algorithm.
    let min_required_for_interior = num_internal_knots.saturating_add(2);
    let min_required_for_degree = degree.saturating_add(1);
    let min_required = min_required_for_interior.max(min_required_for_degree);
    if data.len() < min_required {
        crate::bail_invalid_basis!(
            "auto-knot placement requires at least {min} evaluation point(s) for \
             degree={deg} with {ki} interior knot(s) (got n={n}). Either provide \
             more points, reduce the requested interior-knot count, or supply an \
             explicit clamped knot vector.",
            min = min_required,
            deg = degree,
            ki = num_internal_knots,
            n = data.len(),
        );
    }

    let mut sorted: Vec<f64> = data.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    let minval = sorted[0];
    let maxval = *sorted.last().unwrap_or(&minval);
    if minval == maxval {
        return Err(BasisError::DegenerateRange(num_internal_knots));
    }
    let total_knots = num_internal_knots + 2 * (degree + 1);
    let mut knots = Vec::with_capacity(total_knots);
    for _ in 0..=degree {
        knots.push(minval);
    }

    if num_internal_knots > 0 {
        let support = quantile_knot_support(&sorted);
        if support.is_empty() {
            crate::bail_invalid_basis!(
                "quantile knot placement requires distinct interior support between {:.6e} and {:.6e}",
                minval,
                maxval
            );
        }
        let mut prev_q = minval;
        for (j, q) in quantile_knots(&support, num_internal_knots).enumerate() {
            let q = q.clamp(minval, maxval);
            if q <= prev_q || q >= maxval {
                crate::bail_invalid_basis!(
                    "quantile knot placement produced a non-interior knot at index {j}: {q:.6e}"
                );
            }
            knots.push(q);
            prev_q = q;
        }
    }

    for _ in 0..=degree {
        knots.push(maxval);
    }

    Ok(Array::from_vec(knots))
}

/// The clamped knot vector of [`BSplineKnotPlacement::UniformRefined`]: the
/// uniform grid of `num_internal_knots.min(root)` internal knots on
/// `data_range`, refined level by level, where one level gives every knot
/// interval that holds at least two distinct values of `data` one knot at
/// its coarsest separating dyadic point. A partial level refines the
/// intervals holding the most distinct values first (ties left to right), so
/// the internal knots at `K` are a subset of those at `K + 1`.
///
/// Intervals are half-open `[t_j, t_{j+1})` except the last, which also holds
/// the range maximum, the same convention the basis evaluation uses.
pub(super) fn generate_full_knot_vector_refined_uniform(
    data: ArrayView1<'_, f64>,
    data_range: (f64, f64),
    root: usize,
    num_internal_knots: usize,
    degree: usize,
) -> Result<Array1<f64>, BasisError> {
    let uniform = generate_full_knot_vector(data_range, num_internal_knots.min(root), degree)?;
    if num_internal_knots <= root {
        return Ok(uniform);
    }
    let mut internal: Vec<f64> = uniform
        .slice(s![degree + 1..uniform.len() - degree - 1])
        .to_vec();
    let mut distinct: Vec<f64> = data.iter().copied().collect();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    while internal.len() < num_internal_knots {
        // (distinct values held, interval position, separating knot)
        let mut splits: Vec<(usize, usize, f64)> = Vec::with_capacity(internal.len() + 1);
        let mut lo = 0usize;
        for j in 0..=internal.len() {
            let left = if j == 0 { data_range.0 } else { internal[j - 1] };
            let last = j == internal.len();
            let right = if last { data_range.1 } else { internal[j] };
            let hi = if last {
                distinct.len()
            } else {
                lo + distinct[lo..].partition_point(|&v| v < right)
            };
            let held = &distinct[lo..hi];
            if held.len() >= 2
                && let Some(knot) = separating_dyadic_point(left, right, held)
            {
                splits.push((held.len(), j, knot));
            }
            lo = hi;
        }
        if splits.is_empty() {
            crate::bail_invalid_basis!(
                "no knot interval of {} internal knots holds two separable distinct values; \
                 {} internal knots exceed what the {} distinct covariate values resolve",
                internal.len(),
                num_internal_knots,
                distinct.len()
            );
        }
        splits.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let take = (num_internal_knots - internal.len()).min(splits.len());
        internal.extend(splits[..take].iter().map(|&(_, _, knot)| knot));
        internal.sort_by(f64::total_cmp);
    }
    let mut knots = Vec::with_capacity(num_internal_knots + 2 * (degree + 1));
    knots.extend(std::iter::repeat_n(data_range.0, degree + 1));
    knots.extend(internal);
    knots.extend(std::iter::repeat_n(data_range.1, degree + 1));
    Ok(Array::from_vec(knots))
}

/// The coarsest dyadic point of `(left, right)` that separates the sorted
/// distinct values `held` (at least two, all in `[left, right]`): bisect
/// toward the half that holds them all until a midpoint has values on both
/// sides. `None` only when no representable point strictly inside the
/// interval separates them.
fn separating_dyadic_point(mut left: f64, mut right: f64, held: &[f64]) -> Option<f64> {
    loop {
        let mid = left + 0.5 * (right - left);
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

#[cfg(test)]
mod knot_scale_invariance_tests {
    use super::*;
    use ndarray::Array1;

    /// Clamped cubic knot vector with interior knots at `frac * scale` for
    /// `frac in {0.2, 0.4, 0.6, 0.8}` on `[0, scale]`.
    fn clamped_cubic_knots(scale: f64) -> Array1<f64> {
        let interior = [0.2, 0.4, 0.6, 0.8];
        let mut v = vec![0.0; 4];
        v.extend(interior.iter().map(|f| f * scale));
        v.extend(std::iter::repeat(scale).take(4));
        Array1::from(v)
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

    #[test]
    fn quantile_support_is_empty_without_interior_values_3179() {
        assert!(quantile_knot_support(&[]).is_empty());
        assert!(quantile_knot_support(&[4.0, 4.0, 4.0]).is_empty());
        assert!(quantile_knot_support(&[1.0, 1.0, 2.0, 2.0]).is_empty());
    }
}

//! Numerically stable Cox-de Boor B-spline point evaluation and clamped
//! knot-vector generation. Internal scratch + helpers shared across the
//! spline-evaluation submodules; kept private (`pub(super)`) to `basis`.

use super::*;

/// Thread-local scratch buffers for spline evaluation. These are reused across
/// points to reduce allocation and improve cache locality.
#[derive(Clone, Debug, Default)]
pub struct BsplineScratch {
    pub(crate) left: Vec<f64>,
    pub(crate) right: Vec<f64>,
    pub(crate) n: Vec<f64>,
    pub(crate) all_prev: Vec<f64>,
    pub(crate) all_curr: Vec<f64>,
}

impl BsplineScratch {
    #[inline]
    pub fn new(degree: usize) -> Self {
        let len = degree + 1;
        Self {
            left: vec![0.0; len],
            right: vec![0.0; len],
            n: vec![0.0; len],
            all_prev: Vec::new(),
            all_curr: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn ensure_degree(&mut self, degree: usize) {
        let len = degree + 1;
        if self.left.len() != len {
            self.left.resize(len, 0.0);
            self.right.resize(len, 0.0);
            self.n.resize(len, 0.0);
        }
    }
}

/// Evaluates all B-spline basis functions using the full knot support instead
/// of clamping to the modeling interval `[t_degree, t_num_basis]`.
///
/// The ordinary value evaluator intentionally clamps for linear extension at
/// clamped boundaries. Derivative recurrences need the mathematical B-spline
/// values on the whole supplied knot vector, including the exterior support
/// spans used by cyclic fold-back constructions.
#[inline]
pub(crate) fn evaluate_splines_at_point_full_support_into(
    x: f64,
    degree: usize,
    knots: ArrayView1<f64>,
    basisvalues: &mut [f64],
    scratch: &mut BsplineScratch,
) {
    let num_knots = knots.len();
    let num_basis = num_knots - degree - 1;
    assert_eq!(basisvalues.len(), num_basis);
    basisvalues.fill(0.0);

    if !x.is_finite() || num_knots < 2 {
        return;
    }

    // A genuinely right-clamped knot vector repeats its terminal knot
    // `degree + 1` times.  The half-open degree-zero intervals beneath that
    // endpoint are therefore all degenerate, so seeding the last interval and
    // running Cox--de Boor would incorrectly collapse the endpoint row to
    // zero.  Apply the standard clamped-endpoint convention directly in the
    // final basis coordinate.  Do not extend this convention to an unclamped
    // outer knot: exterior-support evaluators still need its ordinary
    // half-open-span semantics.
    let last_knot = knots[num_knots - 1];
    let terminal_multiplicity = degree + 1;
    let right_clamped = terminal_multiplicity <= num_knots
        && (num_knots - terminal_multiplicity..num_knots).all(|index| knots[index] == last_knot);
    if x == last_knot && right_clamped {
        basisvalues[num_basis - 1] = 1.0;
        return;
    }

    let zero_degree_len = num_knots - 1;
    scratch.all_prev.resize(zero_degree_len, 0.0);
    scratch.all_prev.fill(0.0);

    for i in 0..zero_degree_len {
        if knots[i] <= x && x < knots[i + 1] {
            scratch.all_prev[i] = 1.0;
        }
    }

    if degree == 0 {
        basisvalues.copy_from_slice(&scratch.all_prev[..num_basis]);
        return;
    }

    for d in 1..=degree {
        let level_len = num_knots - d - 1;
        scratch.all_curr.resize(level_len, 0.0);
        scratch.all_curr.fill(0.0);

        for i in 0..level_len {
            let denom_left = knots[i + d] - knots[i];
            let left = if !knot_span_is_degenerate(denom_left) {
                ((x - knots[i]) / denom_left) * scratch.all_prev[i]
            } else {
                0.0
            };

            let denom_right = knots[i + d + 1] - knots[i + 1];
            let right = if !knot_span_is_degenerate(denom_right) {
                ((knots[i + d + 1] - x) / denom_right) * scratch.all_prev[i + 1]
            } else {
                0.0
            };

            scratch.all_curr[i] = left + right;
        }

        std::mem::swap(&mut scratch.all_prev, &mut scratch.all_curr);
    }

    basisvalues.copy_from_slice(&scratch.all_prev[..num_basis]);
}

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

/// Evaluates all B-spline basis functions at a single point `x`.
/// This uses a numerically stable implementation of the Cox-de Boor algorithm,
/// based on Algorithm A2.2 from "The NURBS Book" by Piegl and Tiller.
///
/// For x outside the spline domain [t_degree, tnum_basis], we apply constant
/// boundary extrapolation by clamping x to the nearest boundary before running
/// Cox-de Boor recursion.
#[inline]
pub(super) fn evaluate_splines_at_point_into(
    x: f64,
    degree: usize,
    knots: ArrayView1<f64>,
    basisvalues: &mut [f64],
    scratch: &mut BsplineScratch,
) {
    match degree {
        3 => evaluate_splines_at_point_fixed::<3>(x, knots, basisvalues, scratch),
        2 => evaluate_splines_at_point_fixed::<2>(x, knots, basisvalues, scratch),
        1 => evaluate_splines_at_point_fixed::<1>(x, knots, basisvalues, scratch),
        _ => evaluate_splines_at_point_dynamic(x, degree, knots, basisvalues, scratch),
    }
}

#[inline]
pub(crate) fn evaluate_spline_local_values(
    x: f64,
    degree: usize,
    knots: ArrayView1<f64>,
    scratch: &mut BsplineScratch,
) -> (usize, usize) {
    let knots = knots
        .as_slice()
        .expect("B-spline knot vector is contiguous");
    let num_knots = knots.len();
    let num_basis = num_knots - degree - 1;

    // Every `left`, `right` and `n` entry the recursion reads is written earlier
    // in the same call, so the scratch needs no clearing between points.
    scratch.ensure_degree(degree);

    let x_eval = x.clamp(knots[degree], knots[num_basis]);

    let mu = {
        if x_eval >= knots[num_basis] {
            num_basis - 1
        } else if x_eval < knots[degree] {
            degree
        } else {
            // Binary search to replace the linear scan
            //   while span < num_basis && x_eval >= knots[span + 1] { span += 1; }
            // The loop counts how many of knots[degree+1..=num_basis] are
            // `<= x_eval`, so `partition_point(|&k| k <= x_eval)` on that
            // slice gives the same offset from `degree`.
            degree + knots[degree + 1..=num_basis].partition_point(|&k| k <= x_eval)
        }
    };

    let left = &mut scratch.left[..=degree];
    let right = &mut scratch.right[..=degree];
    let n = &mut scratch.n[..=degree];

    n[0] = 1.0;

    for d in 1..=degree {
        left[d] = x_eval - knots[mu + 1 - d];
        right[d] = knots[mu + d] - x_eval;

        let mut saved = 0.0;
        for r in 0..d {
            let den = right[r + 1] + left[d - r];
            let temp = if !knot_span_is_degenerate(den) {
                n[r] / den
            } else {
                0.0
            };
            n[r] = saved + right[r + 1] * temp;
            saved = left[d - r] * temp;
        }
        n[d] = saved;
    }

    (mu, num_basis)
}

#[inline]
pub(crate) fn evaluate_splines_at_point_fixed<const DEGREE: usize>(
    x: f64,
    knots: ArrayView1<f64>,
    basisvalues: &mut [f64],
    scratch: &mut BsplineScratch,
) {
    let (mu, num_basis) = evaluate_spline_local_values(x, DEGREE, knots, scratch);
    assert_eq!(basisvalues.len(), num_basis);
    let n = &scratch.n;
    basisvalues.fill(0.0);
    for i in 0..=DEGREE {
        let gi = mu as isize + i as isize - DEGREE as isize;
        if gi >= 0 {
            let global_idx = gi as usize;
            if global_idx < num_basis {
                basisvalues[global_idx] = n[i];
            }
        }
    }
}

#[inline]
pub(crate) fn evaluate_splines_at_point_dynamic(
    x: f64,
    degree: usize,
    knots: ArrayView1<f64>,
    basisvalues: &mut [f64],
    scratch: &mut BsplineScratch,
) {
    let (mu, num_basis) = evaluate_spline_local_values(x, degree, knots, scratch);
    assert_eq!(basisvalues.len(), num_basis);
    let n = &scratch.n;
    basisvalues.fill(0.0);
    for i in 0..=degree {
        let gi = mu as isize + i as isize - degree as isize;
        if gi >= 0 {
            let global_idx = gi as usize;
            if global_idx < num_basis {
                basisvalues[global_idx] = n[i];
            }
        }
    }
}

/// Evaluates only the non-zero B-spline basis values at a single point `x`.
/// Returns the start column for the contiguous support.
#[inline]
pub(super) fn evaluate_splines_sparse_into(
    x: f64,
    degree: usize,
    knots: ArrayView1<f64>,
    values: &mut [f64],
    scratch: &mut BsplineScratch,
) -> usize {
    let (mu, _) = evaluate_spline_local_values(x, degree, knots, scratch);
    assert_eq!(values.len(), degree + 1);
    let n = &scratch.n;
    for i in 0..=degree {
        values[i] = n[i];
    }

    mu.saturating_sub(degree)
}

/// Evaluate the sparse B-spline support at `x` and write its right-cumulative
/// sums into `offsets`, indexed by global basis column.
///
/// This is the I-spline left-boundary anchoring kernel: column `j` receives the
/// total active mass at and to the right of `j` within the support block. The
/// caller must pre-zero `offsets` (length = number of B-spline columns) and
/// supply `local` of length `degree + 1` as scratch. Columns outside
/// `offsets.len()` are skipped.
#[inline]
pub(super) fn cumulative_bspline_offsets_into(
    x: f64,
    degree: usize,
    knots: ArrayView1<f64>,
    local: &mut [f64],
    scratch: &mut BsplineScratch,
    offsets: &mut [f64],
) {
    let support = degree + 1;
    let start = evaluate_splines_sparse_into(x, degree, knots, local, scratch);
    let mut running = 0.0_f64;
    for offset in (0..support).rev() {
        let j = start + offset;
        if j >= offsets.len() {
            continue;
        }
        running += local[offset];
        offsets[j] = running;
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

    fn partition_sum_at(x: f64, knots: ArrayView1<f64>, degree: usize) -> f64 {
        let num_basis = knots.len() - degree - 1;
        // Local (workhorse) path.
        let mut scratch = BsplineScratch::new(degree);
        let mut local = vec![0.0; degree + 1];
        let start = evaluate_splines_sparse_into(x, degree, knots, &mut local, &mut scratch);
        let local_sum: f64 = local.iter().sum();
        // Full-support path — must agree with the local path on partition of unity.
        let mut full = vec![0.0; num_basis];
        let mut full_scratch = BsplineScratch::new(degree);
        evaluate_splines_at_point_full_support_into(x, degree, knots, &mut full, &mut full_scratch);
        let full_sum: f64 = full.iter().sum();
        assert!(
            (local_sum - full_sum).abs() < 1e-9,
            "local ({local_sum}) and full-support ({full_sum}) partition sums disagree at x={x}, start={start}"
        );
        local_sum
    }

    /// Regression for #2292: the Cox–de Boor recurrence is scale-free (its terms
    /// are ratios `(x - t_i)/(t_{i+k} - t_i)`), so partition-of-unity must hold
    /// on a small-magnitude domain exactly as it does at unit scale. The old
    /// *absolute* `1e-12` knot-span floor zeroed legitimate distinct-but-small
    /// spans once the domain shrank below it, collapsing whole basis rows to
    /// zero. Exact repeated-knot detection leaves every distinct span live, so
    /// the basis values are invariant to a uniform rescaling of knots and x.
    #[test]
    fn bspline_partition_of_unity_is_scale_invariant() {
        let degree = 3;
        // Unit-scale sanity: partition of unity holds (this is the control).
        let ref_knots = clamped_cubic_knots(1.0);
        for &frac in &[0.05, 0.3, 0.55, 0.72, 0.95] {
            let s = partition_sum_at(frac, ref_knots.view(), degree);
            assert!(
                (s - 1.0).abs() < 1e-12,
                "unit-scale partition sum {s} != 1 at {frac}"
            );
        }

        // Tiny-scale domain (magnitude 1e-12): the smallest distinct knot span
        // here is 0.2e-12 = 2e-13, well below the old absolute 1e-12 floor, so
        // the pre-fix recurrence zeroed its de Boor terms and the row sums
        // collapsed. Structural equality leaves every distinct span live, so
        // the sums stay 1.
        let scale = 1e-12;
        let tiny_knots = clamped_cubic_knots(scale);
        for &frac in &[0.05, 0.3, 0.55, 0.72, 0.95] {
            let s = partition_sum_at(frac * scale, tiny_knots.view(), degree);
            assert!(
                (s - 1.0).abs() < 1e-9,
                "scale-invariance broken: partition sum {s} != 1 at x={} (scale {scale})",
                frac * scale
            );
        }
    }

    /// Regression for #2315 (same SPEC spirit as #2292's all-zero design row):
    /// at the RIGHT clamped endpoint `x == t_max` the production B-spline row
    /// must be a genuine partition of unity — the last basis function is exactly
    /// `1` under the standard clamped convention `B_{n-1}(t_max) = 1` — never an
    /// all-zero design row that would silently drop a boundary data point. The
    /// half-open `[t_i, t_{i+1})` span convention places `x == t_max` in no span;
    /// the production clamping evaluator (`evaluate_splines_at_point_into` via
    /// `evaluate_spline_local_values`) clamps into `[t_degree, t_{num_basis}]`, so
    /// the endpoint lands in the last non-degenerate span, and the full-support
    /// evaluator special-cases `x == last_knot` (issue #1239). Both must produce
    /// the identical nontrivial row, at any abscissa scale.
    #[test]
    fn clamped_bspline_right_endpoint_row_is_nontrivial_and_scale_invariant_2315() {
        let degree = 3;
        for scale in [1e-9_f64, 1.0, 1e9] {
            let knots = clamped_cubic_knots(scale);
            let num_basis = knots.len() - degree - 1;
            // The right clamped endpoint: x == t_max (== scale here).
            let x_max = knots[knots.len() - 1];

            // Production clamping evaluator (the design-matrix workhorse).
            let mut local = vec![0.0; num_basis];
            let mut scratch = BsplineScratch::new(degree);
            evaluate_splines_at_point_into(x_max, degree, knots.view(), &mut local, &mut scratch);

            // Full-support evaluator (the derivative-recurrence path).
            let mut full = vec![0.0; num_basis];
            let mut full_scratch = BsplineScratch::new(degree);
            evaluate_splines_at_point_full_support_into(
                x_max,
                degree,
                knots.view(),
                &mut full,
                &mut full_scratch,
            );

            let local_sum: f64 = local.iter().sum();
            let full_sum: f64 = full.iter().sum();

            // NOT an all-zero row: a genuine partition of unity at the endpoint.
            assert!(
                (local_sum - 1.0).abs() < 1e-12,
                "clamping evaluator row is not a partition of unity at t_max \
                 (scale {scale}): sum {local_sum}"
            );
            assert!(
                (full_sum - 1.0).abs() < 1e-12,
                "full-support evaluator row is not a partition of unity at t_max \
                 (scale {scale}): sum {full_sum}"
            );

            // Standard clamped convention: the last basis function is exactly 1,
            // and the row is therefore identical (hence scale-invariant) at every
            // abscissa scale.
            assert!(
                (local[num_basis - 1] - 1.0).abs() < 1e-12,
                "expected B_last(t_max)=1 (clamping path), got {} (scale {scale})",
                local[num_basis - 1]
            );
            assert!(
                (full[num_basis - 1] - 1.0).abs() < 1e-12,
                "expected B_last(t_max)=1 (full-support path), got {} (scale {scale})",
                full[num_basis - 1]
            );

            // The two production paths must agree entry-by-entry at the endpoint.
            for i in 0..num_basis {
                assert!(
                    (local[i] - full[i]).abs() < 1e-12,
                    "clamping vs full-support disagree at basis[{i}] on the right \
                     endpoint (scale {scale}): {} vs {}",
                    local[i],
                    full[i]
                );
            }
        }
    }

    /// The relative floor must NOT mask a genuine exactly-repeated-knot
    /// degeneracy: a basis function whose `degree + 1` span collapses to exactly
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

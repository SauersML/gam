//! I-splines on the whole line, for any knots, as a monotone warp needs them.
//!
//! `create_ispline_dense` and [`create_ispline_derivative_dense`] hold on the interval where the
//! B-splines sum to 1, and set 0 and 1 outside of it. On clamped knots that is the same function,
//! bit for bit. On others it cuts a ramp off while it rises, which is a step.
//!
//! A warp of an index that depends on `β` needs knots that are not clamped (gam#2695). The fit
//! takes three derivatives of it: the Firth term `Φ = ½Σ g(λ(Z_JᵀHZ_J))` reads `H`, which reads
//! `w‴`. At a clamped end, a knot with multiplicity `bs + 1`, `I'` steps from 0 to its value
//! inside, and `I''` by 2, 6, 12 and 20 at the degrees 2 to 5. A step in any of the three is one in
//! the objective. With simple knots at the ends there is none.

use super::*;

/// The number of knots added at each end so that the B-splines sum to 1 wherever a ramp rises.
///
/// Ramp `c` rises on `[t_{c+1}, t_{c+1+bs}]`, which ends at `t_{len-2}` at the latest, and the
/// B-splines of degree `bs` on the longer knots `τ` sum to 1 on `[τ_bs, τ_{len_pad-bs-1}]`.
/// `bs + 1` is the smallest number that does it with a span to spare.
#[inline]
fn ramp_padding(bs_degree: usize) -> usize {
    bs_degree + 1
}

/// `knot_vector` with `pad` more knots at each end, at the distance of the first and the last two
/// knots that differ. At a clamped end the outermost ones don't.
fn pad_knots(knot_vector: ArrayView1<'_, f64>, pad: usize) -> Result<Array1<f64>, BasisError> {
    let len = knot_vector.len();
    if len < 2 {
        return Err(BasisError::InvalidKnotVector(
            "I-spline ramp padding needs at least two knots".to_string(),
        ));
    }
    let first_gap = (1..len)
        .map(|i| knot_vector[i] - knot_vector[i - 1])
        .find(|gap| *gap > 0.0);
    let last_gap = (1..len)
        .rev()
        .map(|i| knot_vector[i] - knot_vector[i - 1])
        .find(|gap| *gap > 0.0);
    let (Some(low_gap), Some(high_gap)) = (first_gap, last_gap) else {
        return Err(BasisError::InvalidKnotVector(
            "I-spline ramp padding needs a knot vector with a positive span".to_string(),
        ));
    };
    let mut padded = Vec::with_capacity(len + 2 * pad);
    for step in (1..=pad).rev() {
        padded.push(knot_vector[0] - low_gap * step as f64);
    }
    padded.extend(knot_vector.iter().copied());
    for step in 1..=pad {
        padded.push(knot_vector[len - 1] + high_gap * step as f64);
    }
    Ok(Array1::from(padded))
}

/// The I-splines on the whole line, or their `derivative_order`-th derivative.
///
/// Column `c` is
///
/// ```text
/// I_c(x) = ∫_{t_{c+1}}^{x} M_{c+1}(u) du
/// ```
///
/// for the M-spline of degree `ispline_degree` on `[t_{c+1}, t_{c+1+bs}]`,
/// `bs = ispline_degree + 1`. It is exactly 0 before that interval and exactly 1 after it, never
/// falls, and has `bs − 1 − m` continuous derivatives at a knot of multiplicity `m`.
///
/// There are `knots.len() − bs − 2` columns, as in `create_ispline_dense`, and on clamped knots all
/// values are the same (`the_ramp_reproduces_the_clamped_convention`).
pub fn ispline_ramp_basis_dense(
    data: ArrayView1<'_, f64>,
    knot_vector: ArrayView1<'_, f64>,
    ispline_degree: usize,
    derivative_order: usize,
) -> Result<Array2<f64>, BasisError> {
    if ispline_degree < 1 {
        return Err(BasisError::InvalidDegree(ispline_degree));
    }
    let bs_degree = ispline_degree
        .checked_add(1)
        .ok_or_else(|| BasisError::InvalidInput("I-spline degree overflow".to_string()))?;
    validate_knots_for_degree(knot_vector, bs_degree)?;
    let num_bspline = knot_vector.len() - bs_degree - 1;
    let num_ramps = num_bspline.saturating_sub(1);
    if num_ramps == 0 {
        return Ok(Array2::zeros((data.len(), 0)));
    }

    let pad = ramp_padding(bs_degree);
    let padded = pad_knots(knot_vector, pad)?;
    let rows = BsplineRows::new(padded.view(), bs_degree, derivative_order)?;

    // At a repeated last knot the derivative has two values. `create_ispline_derivative_dense`
    // takes the one from the inside: that knot is often the largest observation, where the slope of
    // a transformation has to be positive. The longer knots would give the one from the outside, 0.
    // So a row at such a knot is read from the knots as they were given (gam#2695). At a simple
    // last knot the ramp has ended, and 0 is right.
    let top = knot_vector[knot_vector.len() - 1];
    let top_is_repeated = knot_vector.len() >= 2 && knot_vector[knot_vector.len() - 2] == top;
    let at_top = if top_is_repeated && derivative_order >= 1 {
        let mut local = vec![0.0_f64; rows.support()];
        let first =
            BsplineRows::new(knot_vector, bs_degree, derivative_order)?.row(top, &mut local);
        let mut left_limit = vec![0.0_f64; num_ramps];
        let mut running = 0.0_f64;
        // The B-spline derivatives at a point sum to zero, so a ramp whose
        // terms cover the whole row has derivative zero.
        for offset in (1..local.len()).rev() {
            running += local[offset];
            left_limit[first + offset - 1] = running;
        }
        Some(left_limit)
    } else {
        None
    };
    // Ramp `c` is `Σ_{l ≥ c+1+pad} B_l` on the longer knots, wherever these sum to 1. A sum over
    // the whole row, or more, is 1 itself.
    let settled = if derivative_order == 0 { 1.0 } else { 0.0 };
    Ok(matrix_by_rows(data, num_ramps, |entries, points| {
        let mut local = vec![0.0_f64; rows.support()];
        for (row, &x) in entries.chunks_exact_mut(num_ramps).zip(points) {
            if !x.is_finite() {
                continue;
            }
            if let Some(left_limit) = &at_top
                && x == top
            {
                row.copy_from_slice(left_limit);
                continue;
            }
            let first = rows.row(x, &mut local);
            for offset in (1..local.len()).rev() {
                local[offset - 1] += local[offset];
            }
            for (ramp, entry) in row.iter_mut().enumerate() {
                *entry = match (ramp + 1 + pad).checked_sub(first) {
                    None | Some(0) => settled,
                    Some(offset) => local.get(offset).copied().unwrap_or(0.0),
                };
            }
        }
    }))
}

/// Knots for a monotone warp: `num_internal_knots + 1` equal spans on `[low, high]`, and `degree`
/// more of the same width on each side.
///
/// So every knot is simple, and each ramp has `degree − 1` continuous derivatives at both of its
/// ends. On clamped knots the two outer ones have a step in `I'` (gam#2695). The number of columns
/// is the same, `num_internal_knots + degree`.
pub fn monotone_warp_knots(
    low: f64,
    high: f64,
    degree: usize,
    num_internal_knots: usize,
) -> Result<Array1<f64>, String> {
    if !(low.is_finite() && high.is_finite() && high > low) {
        return Err(format!(
            "monotone warp knots need a finite non-degenerate range, got [{low}, {high}]"
        ));
    }
    if degree < 1 {
        return Err("monotone warp knots need degree >= 1".to_string());
    }
    let spans = num_internal_knots + 1;
    let width = (high - low) / spans as f64;
    if !(width > 0.0) {
        return Err(format!(
            "monotone warp knot spacing is not positive for range [{low}, {high}] and \
             {num_internal_knots} internal knots"
        ));
    }
    let total = spans + 2 * degree;
    let mut knots = Vec::with_capacity(total + 1);
    for step in 0..=total {
        knots.push(low + width * (step as f64 - degree as f64));
    }
    Ok(Array1::from(knots))
}

/// [`monotone_warp_knots`] on the range of `seed` ([`seed_knot_range`]).
///
/// [`initializewiggle_knots_from_seed`] gives clamped knots on the same range, for a basis at fixed
/// points, which never cross a knot.
pub fn monotone_warp_knots_from_seed(
    seed: ArrayView1<'_, f64>,
    degree: usize,
    num_internal_knots: usize,
) -> Result<Array1<f64>, String> {
    let (low, high) = seed_knot_range(seed)
        .ok_or_else(|| "non-finite seed for monotone warp knot initialization".to_string())?;
    monotone_warp_knots(low, high, degree, num_internal_knots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, array};

    fn clamped(degree: usize, internal: &[f64], low: f64, high: f64) -> Array1<f64> {
        let mut knots = vec![low; degree + 1];
        knots.extend_from_slice(internal);
        knots.extend(std::iter::repeat_n(high, degree + 1));
        Array1::from(knots)
    }

    /// The ramp evaluator is a strict generalisation: on a clamped knot vector —
    /// the only kind the shipped I-spline convention can express — it agrees
    /// with `create_ispline_dense` and `create_ispline_derivative_dense`
    /// everywhere they are defined, INCLUDING outside the modelling interval.
    #[test]
    fn the_ramp_reproduces_the_clamped_convention() {
        for ispline_degree in 1..=4usize {
            let knots = clamped(ispline_degree + 1, &[0.0, 1.0], -1.0, 2.0);
            let x = Array1::linspace(-3.0, 4.0, 71);
            let ramp = ispline_ramp_basis_dense(x.view(), knots.view(), ispline_degree, 0)
                .expect("ramp value");
            let legacy = create_ispline_derivative_dense(x.view(), &knots, ispline_degree, 0)
                .expect("legacy value");
            assert_eq!(ramp.dim(), legacy.dim());
            for ((row, col), value) in ramp.indexed_iter() {
                assert!(
                    (value - legacy[[row, col]]).abs() <= 1e-12,
                    "value column {col} at x={} : ramp {value:.12e} vs clamped {:.12e}",
                    x[row],
                    legacy[[row, col]],
                );
            }
        }
    }

    /// The endpoint convention `create_ispline_derivative_dense` documents is
    /// kept: at the top of a CLAMPED vector — routinely the largest observed
    /// value — the derivative is the interior one-sided slope, not the
    /// right-hand limit `0`.
    #[test]
    fn a_clamped_top_knot_still_reports_its_interior_one_sided_slope() {
        for ispline_degree in 1..=4usize {
            let knots = clamped(ispline_degree + 1, &[0.0, 1.0], -1.0, 2.0);
            let at_top = array![2.0];
            let inside = array![2.0 - 1.0e-9];
            let ramp_at_top =
                ispline_ramp_basis_dense(at_top.view(), knots.view(), ispline_degree, 1)
                    .expect("ramp slope at the top");
            let ramp_inside =
                ispline_ramp_basis_dense(inside.view(), knots.view(), ispline_degree, 1)
                    .expect("ramp slope inside");
            let worst = (0..ramp_at_top.ncols())
                .map(|c| (ramp_at_top[[0, c]] - ramp_inside[[0, c]]).abs())
                .fold(0.0_f64, f64::max);
            let scale = (0..ramp_at_top.ncols())
                .map(|c| ramp_at_top[[0, c]].abs())
                .fold(0.0_f64, f64::max);
            assert!(
                scale > 0.1,
                "the clamped top must carry a real slope for this pin to bite; got {scale:.3e}"
            );
            assert!(
                worst <= 1.0e-6 * (1.0 + scale),
                "the clamped top slope must be the interior one-sided value: at-top vs \
                 inside differ by {worst:.3e}"
            );
        }
    }

    /// The same point on a SIMPLE-ended warp vector is genuinely zero — the
    /// ramp has settled there — so the convention above is a clamped-vector
    /// rule and not a blanket one.
    #[test]
    fn a_simple_top_knot_reports_zero_because_the_ramp_has_settled() {
        for degree in 2..=5usize {
            let knots = monotone_warp_knots(-1.0, 2.0, degree, 2).expect("warp knots");
            let at_top = array![knots[knots.len() - 1]];
            let slope = ispline_ramp_basis_dense(at_top.view(), knots.view(), degree - 1, 1)
                .expect("ramp slope at the top");
            for c in 0..slope.ncols() {
                assert_eq!(
                    slope[[0, c]],
                    0.0,
                    "column {c} at the simple top knot must be exactly zero"
                );
            }
        }
    }

    /// Every column is a ramp: `0` before its support, `1` after it,
    /// non-decreasing in between, on ANY knot vector.
    #[test]
    fn every_column_is_a_zero_to_one_ramp_on_a_simple_knot_vector() {
        for degree in 2..=5usize {
            let knots = monotone_warp_knots(-1.0, 2.0, degree, 2).expect("warp knots");
            let x = Array1::linspace(-8.0, 9.0, 341);
            let values = ispline_ramp_basis_dense(x.view(), knots.view(), degree - 1, 0)
                .expect("ramp value");
            for col in 0..values.ncols() {
                assert!(
                    values[[0, col]] == 0.0 && values[[values.nrows() - 1, col]] == 1.0,
                    "column {col} must run 0 -> 1, got {} -> {}",
                    values[[0, col]],
                    values[[values.nrows() - 1, col]],
                );
                for row in 1..values.nrows() {
                    assert!(
                        values[[row, col]] >= values[[row - 1, col]] - 1e-12,
                        "column {col} decreases between x={} and x={}",
                        x[row - 1],
                        x[row],
                    );
                }
            }
        }
    }

    /// The property the warp exists for (gam#2695): on a SIMPLE-ended knot
    /// vector every derivative order up to `degree - 1` is continuous
    /// everywhere, including where the shipped clamped vector steps.
    #[test]
    fn a_simple_ended_warp_basis_is_continuous_to_one_below_its_degree() {
        for degree in 2..=5usize {
            let knots = monotone_warp_knots(-1.0, 2.0, degree, 2).expect("warp knots");
            let probes: Vec<f64> = knots.iter().copied().collect();
            for order in 0..degree {
                for &knot in &probes {
                    let gap = |h: f64| -> f64 {
                        let x = array![knot - h, knot + h];
                        let table =
                            ispline_ramp_basis_dense(x.view(), knots.view(), degree - 1, order)
                                .expect("ramp derivative");
                        (0..table.ncols())
                            .map(|c| (table[[0, c]] - table[[1, c]]).abs())
                            .fold(0.0_f64, f64::max)
                    };
                    let coarse = gap(1.0e-3);
                    let fine = gap(1.0e-6);
                    assert!(
                        fine <= coarse / 100.0 + 1.0e-12,
                        "degree {degree} order {order} steps at knot {knot}: gap {coarse:.3e} \
                         at h=1e-3 and {fine:.3e} at h=1e-6, a ratio of {:.2e} against the \
                         1000x a continuous derivative must give",
                        coarse / fine.max(f64::MIN_POSITIVE),
                    );
                }
            }
        }
    }

    /// Non-vacuity for the pin above, and the measurement gam#2695 turns on: the
    /// CLAMPED vector does step, at order 2, at every degree.
    #[test]
    fn the_clamped_vector_steps_at_order_two_at_every_degree() {
        for degree in 2..=5usize {
            let knots = clamped(degree, &[0.0, 1.0], -1.0, 2.0);
            let gap = |h: f64| -> f64 {
                let x = array![2.0 - h, 2.0 + h];
                let table = ispline_ramp_basis_dense(x.view(), knots.view(), degree - 1, 2)
                    .expect("ramp derivative");
                (0..table.ncols())
                    .map(|c| (table[[0, c]] - table[[1, c]]).abs())
                    .fold(0.0_f64, f64::max)
            };
            let coarse = gap(1.0e-3);
            let fine = gap(1.0e-6);
            assert!(
                fine > coarse / 10.0,
                "degree {degree}: the clamped right edge must STEP at order 2 for the \
                 simple-ended pin to be measuring something; got {coarse:.3e} -> {fine:.3e}"
            );
        }
    }

    /// The warp knot vector keeps the column count the clamped one had, so
    /// nothing downstream changes shape.
    #[test]
    fn the_warp_knot_vector_keeps_the_clamped_column_count() {
        for degree in 2..=5usize {
            for internal in 0..=4usize {
                let internal_knots: Vec<f64> = (1..=internal)
                    .map(|i| -1.0 + 3.0 * (i as f64) / ((internal + 1) as f64))
                    .collect();
                let clamped_knots = clamped(degree, &internal_knots, -1.0, 2.0);
                let warp_knots = monotone_warp_knots(-1.0, 2.0, degree, internal).expect("knots");
                let cols = |knots: &Array1<f64>| knots.len() - degree - 2;
                assert_eq!(
                    cols(&clamped_knots),
                    cols(&warp_knots),
                    "degree {degree}, {internal} internal knots"
                );
                assert_eq!(cols(&warp_knots), internal + degree);
            }
        }
    }
}

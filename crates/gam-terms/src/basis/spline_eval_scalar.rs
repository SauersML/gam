use super::*;

/// The `derivative_order`-th derivative of the I-splines of `degree`.
///
/// With `k = degree + 1` and `N` B-splines of degree `k` on `t`, an I-spline is
/// `I_j = Σ_{m>j} B_{m,k} − const`. In the sum of the derivatives
///
/// `B′_{m,k} = k·(B_{m,k−1}/(t_{m+k} − t_m) − B_{m+1,k−1}/(t_{m+k+1} − t_{m+1}))`
///
/// all but the first and the last term cancel, and the last one is 0 up to `right = t_N`:
///
/// `I_j′ = k·B_{j+1,k−1}/(t_{j+k+1} − t_{j+1})`.
///
/// So the first derivative is a B-spline of degree `degree` on the knots without the two outermost
/// ones, times a positive number, and the order `m` is the order `m − 1` of that.
///
/// As a product of numbers that are not negative it is never negative (#3288), which a sum of the
/// `B′` is only up to rounding. Outside of `[left, right]` the I-spline is constant and the row is
/// 0 (gam#2695), as it is for NaN. At the two ends it is the derivative from the inside: `right` is
/// often the largest observation, where the slope `h'(y)` of a transformation has to be positive.
pub fn create_ispline_derivative_dense(
    data: ArrayView1<'_, f64>,
    knot_vector: &Array1<f64>,
    degree: usize,
    derivative_order: usize,
) -> Result<Array2<f64>, BasisError> {
    if derivative_order == 0 {
        return create_ispline_dense(data, knot_vector.view(), degree);
    }
    let order = degree
        .checked_add(1)
        .ok_or_else(|| BasisError::InvalidInput("I-spline degree overflow".to_string()))?;
    validate_knots_for_degree(knot_vector.view(), order)?;
    let trimmed = knot_vector.slice(s![1..knot_vector.len() - 1]);
    let rows = BsplineRows::new(trimmed, degree, derivative_order - 1)?;
    // A zero-width support carries an identically-zero B-spline, so its column
    // is zero whatever the scale; 0 keeps that from reading `0·∞`.
    let scales: Vec<f64> = (0..rows.ncols())
        .map(|j| {
            let span = trimmed[j + order] - trimmed[j];
            if span > 0.0 { order as f64 / span } else { 0.0 }
        })
        .collect();
    let (left, right) = rows.domain();
    let mut out = Array2::<f64>::zeros((data.len(), rows.ncols()));
    let mut local = vec![0.0_f64; rows.support()];
    for (row, &x) in data.iter().enumerate() {
        if !(x >= left && x <= right) {
            continue;
        }
        let first = rows.row(x, &mut local);
        for (offset, &value) in local.iter().enumerate() {
            out[[row, first + offset]] = value * scales[first + offset];
        }
    }
    Ok(out)
}

pub(crate) fn create_ispline_dense(
    data: ArrayView1<f64>,
    knot_vector: ArrayView1<f64>,
    degree: usize,
) -> Result<Array2<f64>, BasisError> {
    let bs_degree = degree
        .checked_add(1)
        .ok_or_else(|| BasisError::InvalidInput("I-spline degree overflow".to_string()))?;
    let bsplines = BsplineRows::new(knot_vector, bs_degree, 0)?;
    let num_bspline_basis = bsplines.ncols();
    let support = bsplines.support();
    let (left, right) = bsplines.domain();
    let mut out = Array2::<f64>::zeros((data.len(), num_bspline_basis - 1));
    let mut local = vec![0.0; support];

    // Left-boundary cumulative masses `R_j(left)`, for anchoring I_j(left)=0.
    let mut left_offsets = vec![0.0_f64; num_bspline_basis];
    let left_start = bsplines.row(left, &mut local);
    let mut running = 0.0_f64;
    for offset in (0..support).rev() {
        running += local[offset];
        left_offsets[left_start + offset] = running;
    }

    // The sums `R_j(right) = Σ_{m≥j} B_m(right)`, as `1 − Σ_{m<j} B_m(right)`, so that they are
    // exactly 1 for all columns that end before `right`, and for every column on clamped knots. On
    // open knots the last `bs_degree` columns have less. A column that only starts at `right`, where
    // that knot is repeated, has nothing.
    let mut right_mass = vec![0.0_f64; num_bspline_basis];
    let right_start = bsplines.row(right, &mut local);
    right_mass[..right_start].fill(1.0);
    let mut below = 0.0_f64;
    for (offset, &b) in local.iter().enumerate() {
        right_mass[right_start + offset] = 1.0 - below;
        below += b;
    }

    // Outside of the knots an I-spline is constant: 0 below `left`, and `R_j(right) − R_j(left)`
    // from `right` on. As the integral of an M-spline on `[left, right]` it can't be anything else,
    // and a straight line beyond the ends would leave `[0, 1]`. A caller that needs growth there,
    // as the log cumulative hazard does after the last time, has to add it.
    //
    // An entry is a difference of two sums, and is 0 only where that difference is within their
    // rounding. A value of de Boor's recurrence passes `bs_degree` levels of six operations each, a
    // sum has at most `support` terms, and the difference is one more (Higham, ASNA Lemma 3.1). A
    // small entry that is real, such as `(δ/h)^bs_degree` right after a knot, stays.
    let offset_growth = gam_linalg::roundoff::accumulation_growth(6 * bs_degree + support + 1);
    for (row_i, &x) in data.iter().enumerate() {
        if x < left {
            // No cumulative mass yet — I_j(x) = 0 for every column.
            continue;
        }
        if x >= right {
            for j in 1..num_bspline_basis {
                let value = right_mass[j] - left_offsets[j];
                let band = offset_growth * (right_mass[j] + left_offsets[j]);
                out[[row_i, j - 1]] = if value.abs() <= band { 0.0 } else { value };
            }
            continue;
        }
        let start = bsplines.row(x, &mut local);
        // A column up to the start of the block has all of the B-splines at `x`, whose sum is 1.
        // The computed sum misses it by a rounding that changes with `x`, and a constant column
        // would go up and down.
        for j in 1..=start {
            let value = 1.0 - left_offsets[j];
            let band = offset_growth * (1.0 + left_offsets[j]);
            out[[row_i, j - 1]] = if value.abs() <= band { 0.0 } else { value };
        }
        // The others have a part of the block. Of that part and the rest the smaller one is summed,
        // as a column near 1 would otherwise have the rounding of large terms.
        let mut below = 0.0_f64;
        for offset in 1..support {
            let j = start + offset;
            below += local[offset - 1];
            let mass = if below < 0.5 {
                1.0 - below
            } else {
                local[offset..].iter().rev().sum()
            };
            let value = mass - left_offsets[j];
            let band = offset_growth * (mass + left_offsets[j]);
            out[[row_i, j - 1]] = if value.abs() <= band { 0.0 } else { value };
        }
    }
    Ok(out)
}

use super::*;

/// Evaluate the B-splines of `degree` at one point.
///
/// The row equals the one `create_basis` gives for the same point, inside and
/// outside the knots' domain.
pub fn evaluate_bspline_basis_scalar(
    x: f64,
    knot_vector: ArrayView1<f64>,
    degree: usize,
    out: &mut [f64],
) -> Result<(), BasisError> {
    BsplineRows::new(knot_vector, degree, 0)?.full_row(x, out)
}

/// Evaluate the first derivatives of the B-splines of `degree` at one point:
/// the derivative of [`evaluate_bspline_basis_scalar`] everywhere, taken from
/// the inside at the ends of the domain.
pub fn evaluate_bspline_derivative_scalar(
    x: f64,
    knot_vector: ArrayView1<f64>,
    degree: usize,
    out: &mut [f64],
) -> Result<(), BasisError> {
    BsplineRows::new(knot_vector, degree, 1)?.full_row(x, out)
}

/// Configuration for a dense one-dimensional periodic B-spline basis.
///
/// The basis lives on a circle parameterized by `origin + [0, period)`.  It is
/// vector-valued agnostic: the same scalar periodic design can be shared by any
/// number of ambient output coordinates, so a single fitted curve
/// `u -> R^d_ambient` can trace ellipses, ovals, and skewed/distorted closed
/// loops without assuming a unit circle embedding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeriodicBSplineBasisSpec {
    /// Polynomial degree of the cardinal B-spline pieces.
    pub degree: usize,
    /// Number of periodic basis functions around the circle.
    pub num_basis: usize,
    /// Period of the parameter coordinate.
    pub period: f64,
    /// Parameter value identified with zero phase.
    pub origin: f64,
    /// Derivative order in the periodic function roughness
    /// `∮(f^(penalty_order))²` used by curve fitting.
    pub penalty_order: usize,
}

impl PeriodicBSplineBasisSpec {
    /// Construct a validated-looking spec. Full semantic validation is still
    /// performed by builders so deserialized specs receive identical checks.
    pub fn new(
        degree: usize,
        num_basis: usize,
        period: f64,
        origin: f64,
        penalty_order: usize,
    ) -> Self {
        Self {
            degree,
            num_basis,
            period,
            origin,
            penalty_order,
        }
    }
}

/// Fitted vector-valued periodic spline curve.
///
/// `coefficients` has shape `(num_basis, ambient_dim)`. Evaluation multiplies
/// the periodic scalar basis row by every output column, preserving any
/// anisotropic stretching, skew, or non-circular shape present in the training
/// coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeriodicSplineCurve {
    pub spec: PeriodicBSplineBasisSpec,
    pub coefficients: Array2<f64>,
}

impl PeriodicSplineCurve {
    /// Number of coordinates in the ambient output space.
    pub fn ambient_dim(&self) -> usize {
        self.coefficients.ncols()
    }

    /// Evaluate the fitted curve at arbitrary parameter values. Values outside
    /// the base interval are wrapped modulo `period`.
    pub fn evaluate(&self, u: ArrayView1<'_, f64>) -> Result<Array2<f64>, BasisError> {
        if self.coefficients.nrows() != self.spec.num_basis {
            crate::bail_dim_basis!(
                "curve coefficient rows ({}) must equal periodic basis size ({})",
                self.coefficients.nrows(),
                self.spec.num_basis
            );
        }
        let basis = build_periodic_bspline_basis_1d(u, &self.spec)?;
        Ok(basis.dot(&self.coefficients))
    }
}

/// Build a dense periodic cardinal B-spline design for one circular parameter.
///
/// Row `i` contains `num_basis` periodic basis functions evaluated at `u[i]`.
/// The rows form a partition of unity and are exactly periodic in `period`.
/// No output-space normalization is performed; use the same design matrix for
/// each coordinate of a vector-valued curve to preserve arbitrary anisotropic
/// stretching in ambient space.
pub fn build_periodic_bspline_basis_1d(
    u: ArrayView1<'_, f64>,
    spec: &PeriodicBSplineBasisSpec,
) -> Result<Array2<f64>, BasisError> {
    let rows =
        PeriodicBsplineRows::new(spec.origin, spec.period, spec.degree, spec.num_basis, 0)?;
    if spec.penalty_order == 0 || spec.penalty_order >= spec.num_basis {
        return Err(BasisError::InvalidPenaltyOrder {
            order: spec.penalty_order,
            num_basis: spec.num_basis,
        });
    }
    if spec.penalty_order > spec.degree {
        return Err(BasisError::InsufficientDegreeForDerivative {
            degree: spec.degree,
            derivative_order: spec.penalty_order,
            minimum_degree: spec.penalty_order,
        });
    }
    if u.iter().any(|v| !v.is_finite()) {
        crate::bail_invalid_basis!("periodic B-spline inputs must all be finite");
    }
    Ok(rows.dense(u))
}

/// The `derivative_order`-th derivative of the I-splines of `degree`.
///
/// With `k = degree + 1` and `N` degree-`k` B-splines on `t`, the I-spline is
/// `I_j = Σ_{m>j} B_{m,k} − const`, and the derivative recurrence
/// `B′_{m,k} = k·(B_{m,k−1}/(t_{m+k} − t_m) − B_{m+1,k−1}/(t_{m+k+1} − t_{m+1}))`
/// collapses the suffix sum to
///
///   `I_j′ = k·B_{j+1,k−1}/(t_{j+k+1} − t_{j+1}) − k·B_{N,k−1}/(t_{N+k} − t_N)`.
///
/// The second term is supported on `[t_N, t_{N+k}]`, at and to the right of
/// `right = t_N`, so it vanishes on the modelling interval `[left, right)` and in
/// the left limit at `right`. What remains is column `j` of the degree-`degree`
/// M-splines on `t′_i = t_{i+1}` (one knot trimmed from each end), whose domain
/// is exactly `[left, right]`: B-splines times the positive scales
/// `k/(t′_{j+k} − t′_j)`. Order `m` is therefore order `m − 1` of those
/// B-splines with the same scales.
///
/// The first derivative is a product of non-negative numbers, so it is never
/// negative (#3288); a suffix sum of mixed-sign B-spline derivatives is only
/// non-negative up to rounding. Outside `[left, right]` the I-spline value is
/// constant and every row is zero (gam#2695), as it is at a NaN point. The ends
/// themselves carry the one-sided derivative from the inside: `right` is
/// routinely the largest observed value, and the transformation-normal shape
/// derivative `h'(y)` must stay positive there.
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

    // Right-boundary cumulative masses `R_j(right) = Σ_{m≥j} B_m(right)`. They
    // are formed as the complement `1 − Σ_{m<j} B_m(right)` so a column wholly
    // left of the right support block carries exactly 1, and on a clamped knot
    // vector (whose right-boundary support is `[0, …, 0, 1]`) every column
    // carries exactly 1. On an open knot vector the last `bs_degree` columns
    // carry the partial mass of the B-splines that straddle `right`.
    let mut right_mass = vec![1.0_f64; num_bspline_basis];
    let right_start = bsplines.row(right, &mut local);
    let mut below = 0.0_f64;
    for (offset, &b) in local.iter().enumerate() {
        right_mass[right_start + offset] = 1.0 - below;
        below += b;
    }

    // Outside the knot domain the I-spline saturates: every basis is anchored
    // at 0 at `left` and reaches its right-cumulative mass `R_j(right) − L_j`
    // by `right`, so the saturated value is the left limit of the interior
    // value at `right` on every knot vector. Saturation is the definition of the
    // cumulative integral of an M-spline whose support is `[left, right]`, and
    // it preserves the I-spline value range [0, 1] — linearly extending past
    // the boundary would produce NEGATIVE basis entries for `x < left` and
    // entries `> 1` for `x > right`, violating both monotonicity inside [0, 1]
    // and the constraint that an I-spline is itself non-negative everywhere.
    // Callers that need a different out-of-domain behavior (e.g. survival
    // log-Λ that must keep growing past the right-most observation time) must
    // clamp inputs and add their own extrapolation correction — the basis
    // evaluator's contract is the same on the scalar and dense paths.
    //
    // An entry is the difference of two right-cumulative sums of de Boor
    // values, and it is set to exactly zero only when that difference is inside
    // the sums' own rounding. Each de Boor value passes through `bs_degree`
    // levels of the recurrence, and each level rounds two knot differences, a
    // sum, a quotient, a product and a second sum. A value therefore carries at
    // most `γ_{6·bs_degree}` relative error. Summing at most `support`
    // non-negative values adds `support` operations, and the subtraction adds
    // one (Higham, ASNA Lemma 3.1). A genuine small entry, like the
    // `(δ/h)^bs_degree` mass just past a knot, is kept.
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
        let total = local.iter().copied().sum::<f64>();
        // A column wholly left of the support block has accumulated the full
        // active mass, `R_j(x) = total`, and is anchored like every other column.
        for j in 1..start {
            let value = total - left_offsets[j];
            let band = offset_growth * (total + left_offsets[j]);
            out[[row_i, j - 1]] = if value.abs() <= band { 0.0 } else { value };
        }
        let mut running = 0.0f64;
        for offset in (0..support).rev() {
            let j = start + offset;
            running += local[offset];
            if j > 0 {
                let value = running - left_offsets[j];
                let band = offset_growth * (running + left_offsets[j]);
                out[[row_i, j - 1]] = if value.abs() <= band { 0.0 } else { value };
            }
        }
    }
    Ok(out)
}

/// gam#2695 — an I-spline and its own derivative tower must be ONE function.
///
/// `create_ispline_dense` saturates outside the modelling interval
/// `[knots[bs_degree], knots[num_bspline_basis]]`: the value is the all-zero row
/// below `left` and a constant row at and above `right`. That convention is
/// deliberate — a linear extension would produce negative I-spline entries below
/// `left` and entries above one past `right` — and it is written down at the
/// value site. The derivative was once built from the derivatives of a CLAMPED
/// B-spline, whose own exterior convention is linear extension, and returned
/// the boundary slope there.
///
/// The consequence #2695 measures: the survival link warp is
/// `q = q0 + Σ_j βw_j·I_j(q0)`, so every block that reaches `q` only through
/// `q0` carries `m1 = 1 + Σ_j βw_j·I'_j(q0)`. Outside the knot domain the warp
/// value is flat and `m1` was not, so the joint-Newton RHS asserted a
/// first-order change the objective does not make — invisible at `βw ≈ 0`,
/// which is the amplitude every existing oracle ran at.
#[cfg(test)]
mod ispline_exterior_derivative_2695_tests {
    use super::*;

    /// A clamped cubic knot vector, on which B-splines continue linearly.
    fn clamped_knots() -> Array1<f64> {
        Array1::from_vec(vec![
            -3.0, -3.0, -3.0, -3.0, -1.5, 0.0, 1.5, 3.0, 3.0, 3.0, 3.0,
        ])
    }

    /// I-spline degree; the internal B-spline runs at `DEGREE + 1`.
    const DEGREE: usize = 2;

    fn value_row(x: f64) -> Vec<f64> {
        let knots = clamped_knots();
        let data = Array1::from_vec(vec![x]);
        create_ispline_dense(data.view(), knots.view(), DEGREE)
            .expect("i-spline value")
            .row(0)
            .to_vec()
    }

    fn derivative_row(x: f64, order: usize) -> Vec<f64> {
        let knots = clamped_knots();
        let data = Array1::from_vec(vec![x]);
        create_ispline_derivative_dense(data.view(), &knots, DEGREE, order)
            .expect("i-spline derivative")
            .row(0)
            .to_vec()
    }

    /// The premise, stated as a measurement rather than assumed: the value
    /// really is constant out there, so its derivative really is zero.
    #[test]
    fn the_ispline_value_is_constant_outside_the_modelling_interval() {
        for (a, b) in [(-4.0, -8.0), (4.0, 9.0)] {
            let left = value_row(a);
            let right = value_row(b);
            assert_eq!(
                left.len(),
                right.len(),
                "the basis width must not depend on the evaluation point"
            );
            for (j, (lo, hi)) in left.iter().zip(right.iter()).enumerate() {
                assert_eq!(
                    lo.to_bits(),
                    hi.to_bits(),
                    "I_{j}({a}) = {lo} but I_{j}({b}) = {hi}; the I-spline value is \
                     documented as saturating outside the knot domain"
                );
            }
        }
    }

    /// Positive control: INSIDE the interval the derivative is the derivative,
    /// so the assertion below is about the exterior and not about the routine
    /// being zero everywhere.
    #[test]
    fn the_ispline_derivative_matches_a_finite_difference_inside_the_interval() {
        let x = 0.4_f64;
        let h = 1.0e-5;
        let plus = value_row(x + h);
        let minus = value_row(x - h);
        let analytic = derivative_row(x, 1);
        let mut any_nonzero = false;
        for (j, value) in analytic.iter().enumerate() {
            let fd = (plus[j] - minus[j]) / (2.0 * h);
            assert!(
                (fd - value).abs() <= 1.0e-6 * (1.0 + value.abs()),
                "interior column {j}: analytic I'_{j}({x}) = {value:.9e} but the central \
                 difference of the value is {fd:.9e}"
            );
            any_nonzero |= value.abs() > 1.0e-6;
        }
        assert!(
            any_nonzero,
            "the interior control must exercise a non-zero derivative"
        );
    }

    /// The defect. Every order, both sides.
    #[test]
    fn the_ispline_derivative_is_zero_where_its_value_saturates() {
        for x in [-4.0_f64, -3.5, 3.5, 4.0, 12.0] {
            for order in 1..=4 {
                for (j, value) in derivative_row(x, order).iter().enumerate() {
                    assert_eq!(
                        *value, 0.0,
                        "order-{order} I-spline derivative at x={x} (outside the knot domain \
                         [-3, 3], where the value is constant) reports {value:.9e} in column \
                         {j}; a constant function has zero derivative"
                    );
                }
            }
        }
    }

    /// #3288: the first derivative is the M-spline the suffix sum telescopes
    /// to. It must agree with that sum of mixed-sign B-spline derivatives up to
    /// the sum's own rounding, and — unlike the sum — be non-negative exactly,
    /// on a non-uniform knot vector and at both ends of the interval.
    #[test]
    fn the_ispline_first_derivative_is_the_telescoped_mspline_3288() {
        let knots = Array1::from_vec(vec![
            -3.0, -3.0, -3.0, -3.0, -2.6, -0.9, 0.05, 2.2, 3.0, 3.0, 3.0, 3.0,
        ]);
        let bs_degree = DEGREE + 1;
        let grid = Array1::from_iter((0..=600).map(|i| -3.0 + 6.0 * (i as f64) / 600.0));
        let mspline = create_ispline_derivative_dense(grid.view(), &knots, DEGREE, 1)
            .expect("i-spline first derivative");
        let (db_arc, _) = create_basis::<Dense>(
            grid.view(),
            KnotSource::Provided(knots.view()),
            bs_degree,
            BasisOptions::first_derivative(),
        )
        .expect("b-spline first derivative");
        let db = db_arc.as_ref();
        let growth = gam_linalg::roundoff::accumulation_growth(6 * bs_degree + db.ncols() + 1);
        let mut any_positive = false;
        for (row, &x) in grid.iter().enumerate() {
            // Each `B′_m = k·(B_{m,k−1}/Δ_m − B_{m+1,k−1}/Δ_{m+1})` is itself a
            // difference, so its evaluation error scales with its two terms,
            // not with `|B′_m|`. Summed over m those terms are `2·Σ M ≤ k·Σ|B′|`:
            // at most `k` M-splines are non-zero at x, and the total variation
            // `Σ|B′|` of the M-sequence, which starts and ends at zero, is at
            // least twice its maximum. So `k·Σ|B′|` bounds the magnitude both
            // the suffix sum's accumulation and every term's evaluation round.
            let magnitude: f64 =
                bs_degree as f64 * db.row(row).iter().map(|v| v.abs()).sum::<f64>();
            let mut running = 0.0_f64;
            for j in (1..db.ncols()).rev() {
                running += db[[row, j]];
                let direct = mspline[[row, j - 1]];
                assert!(
                    direct >= 0.0,
                    "M_{}({x}) = {direct:.3e} is negative; a Cox–de Boor value times a \
                     positive scale cannot be",
                    j - 1
                );
                assert!(
                    (direct - running).abs() <= growth * magnitude,
                    "M_{}({x}): telescoped {direct:.17e} vs suffix sum {running:.17e} \
                     exceeds the sum's rounding bound {:.3e}",
                    j - 1,
                    growth * magnitude
                );
                any_positive |= direct > 0.0;
            }
        }
        assert!(
            any_positive,
            "the fixture must exercise a non-zero derivative"
        );
    }

    /// The warp factor #2695 is about, stated in its own terms: with
    /// non-negative coefficients the monotone warp multiplier
    /// `m1 = 1 + Σ_j βw_j·I'_j(q0)` must be EXACTLY 1 wherever the warp itself
    /// is flat, or the chain rule through `q0` invents a slope.
    #[test]
    fn the_monotone_warp_multiplier_is_one_where_the_warp_is_flat() {
        let beta_w = [0.30_f64, 0.40, 0.50, 0.60, 0.70, 0.80];
        for x in [-5.0_f64, 5.0] {
            let d1 = derivative_row(x, 1);
            assert_eq!(
                d1.len(),
                beta_w.len(),
                "fixture coefficient width must match the basis"
            );
            let m1: f64 = 1.0 + d1.iter().zip(beta_w.iter()).map(|(b, c)| b * c).sum::<f64>();
            assert_eq!(
                m1, 1.0,
                "at x={x} the warp value is constant, so its multiplier must be exactly 1"
            );
        }
    }
}

/// `create_ispline_dense` on an OPEN (simple-ended, non-clamped) knot vector.
///
/// The I-spline column `j − 1` is `R_j(x) − R_j(left)` with
/// `R_j(x) = Σ_{m≥j} B_m(x)`. On a clamped knot vector the left offsets
/// `R_j(left)` vanish for `j ≥ 1` and every right mass `R_j(right)` is one, so
/// a lead column (wholly left of the support block) equal to the support total
/// and a saturated row of `1 − R_j(left)` are both right. On an open knot
/// vector neither holds: the first `bs_degree` columns carry a nonzero left
/// offset and the last `bs_degree` columns a partial right mass. Filling the
/// lead columns with the bare total made column 0 jump by `R_1(left)` the
/// moment `x` crossed into a span whose support block no longer contained
/// `B_1`, and saturating at `1 − R_j(left)` made the last columns jump at
/// `right`. The oracle here is the closed-form uniform quadratic B-spline.
#[cfg(test)]
mod ispline_open_knot_value_tests {
    use super::*;

    /// I-spline degree; the internal B-spline is quadratic.
    const DEGREE: usize = 1;
    const LEFT: f64 = 2.0;
    const RIGHT: f64 = 6.0;

    /// Open uniform knots `0, 1, …, 8`: six quadratic B-splines
    /// `B_m(x) = N_2(x − m)` whose partition of unity holds on `[2, 6]`.
    fn open_knots() -> Array1<f64> {
        Array1::from_vec((0..=8).map(|k| k as f64).collect())
    }

    /// The uniform quadratic B-spline on the knots `0, 1, 2, 3`.
    fn uniform_quadratic(x: f64) -> f64 {
        if x <= 0.0 || x >= 3.0 {
            0.0
        } else if x < 1.0 {
            0.5 * x * x
        } else if x < 2.0 {
            0.75 - (x - 1.5) * (x - 1.5)
        } else {
            0.5 * (3.0 - x) * (3.0 - x)
        }
    }

    /// `Σ_{m<j} B_m(x)`, so `R_j(x) = 1 − partial(x, j)` on `[LEFT, RIGHT]`.
    fn partial(x: f64, j: usize) -> f64 {
        (0..j)
            .map(|m| uniform_quadratic(x - m as f64))
            .sum()
    }

    /// `I_{j−1}(x) = R_j(clamp(x)) − R_j(LEFT)`, zero below `LEFT`.
    fn expected(x: f64, j: usize) -> f64 {
        if x < LEFT {
            return 0.0;
        }
        partial(LEFT, j) - partial(x.min(RIGHT), j)
    }

    #[test]
    fn open_knot_ispline_matches_the_anchored_cumulative_sum_everywhere() {
        let knots = open_knots();
        let mut points: Vec<f64> = (0..=64).map(|k| 1.0 + 6.0 * k as f64 / 64.0).collect();
        points.extend_from_slice(&[2.0, 3.0, 4.0, 4.5, 5.0, 6.0, 6.5]);
        let data = Array1::from_vec(points.clone());
        let basis = create_ispline_dense(data.view(), knots.view(), DEGREE)
            .expect("open-knot i-spline value");
        assert_eq!(basis.ncols(), 5, "six quadratic B-splines give five I-splines");
        for (row, &x) in points.iter().enumerate() {
            for col in 0..basis.ncols() {
                let want = expected(x, col + 1);
                let got = basis[[row, col]];
                assert!(
                    (got - want).abs() <= 1e-12,
                    "I-spline column {col} at x={x}: got {got:.15}, want {want:.15} \
                     (R_j(x) − R_j(left) on an open knot vector)"
                );
            }
        }
    }

    /// The same defect stated as the property it breaks: an I-spline column is
    /// a continuous, non-decreasing function of `x`, including across `right`.
    #[test]
    fn open_knot_ispline_is_continuous_across_interior_knots_and_right() {
        let knots = open_knots();
        let eps = 1e-9;
        for x0 in [3.0_f64, 4.0, 5.0, RIGHT] {
            let data = Array1::from_vec(vec![x0 - eps, x0 + eps]);
            let basis = create_ispline_dense(data.view(), knots.view(), DEGREE)
                .expect("open-knot i-spline value");
            for col in 0..basis.ncols() {
                let jump = basis[[1, col]] - basis[[0, col]];
                assert!(
                    (-1e-12..=1e-8).contains(&jump),
                    "I-spline column {col} jumps by {jump:.3e} across x={x0}"
                );
            }
        }
    }
}

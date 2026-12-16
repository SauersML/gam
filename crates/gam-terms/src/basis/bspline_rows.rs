//! The one evaluator of B-spline rows.
//!
//! A degree-`p` B-spline basis has at most `p + 1` nonzero functions at any
//! point, and they are adjacent. Every B-spline value and derivative in the
//! crate is therefore one short row plus the column it starts at
//! ([`BandedRows::row`]), computed here from the knots of one span. Dense
//! matrices, sparse matrices, penalty factors and operators are all assembled
//! from those rows, so they cannot disagree about a point.

use super::{BasisError, validate_knots_for_degree};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use ndarray::{Array2, ArrayView1};
use rayon::prelude::*;
use std::borrow::Cow;

/// Rows evaluated by one parallel task.
pub(crate) const ROWS_PER_TASK: usize = 1024;

/// `order`-th derivatives at `x` of the `degree + 1` B-splines supported on the
/// span `[knots[span], knots[span + 1]]`, which must have positive width and
/// contain `x`.
///
/// Cox–de Boor raises the values from degree 0 to `degree - order`; each of the
/// last `order` levels then differentiates while it raises the degree,
/// `B'_{i,d} = d·(B_{i,d−1}/(t_{i+d} − t_i) − B_{i+1,d−1}/(t_{i+d+1} − t_{i+1}))`.
/// Every denominator is the width of an interval that contains the span, so
/// none is zero, whatever knots are repeated.
fn span_row(x: f64, knots: &[f64], span: usize, degree: usize, order: usize, row: &mut [f64]) {
    if order > degree {
        row.fill(0.0);
        return;
    }
    row[0] = 1.0;
    for d in 1..=degree - order {
        let mut saved = 0.0;
        for r in 0..d {
            let right = knots[span + r + 1] - x;
            let left = x - knots[span + 1 + r - d];
            let share = row[r] / (right + left);
            row[r] = saved + right * share;
            saved = left * share;
        }
        row[d] = saved;
    }
    for d in degree - order + 1..=degree {
        let mut previous = 0.0;
        for r in 0..d {
            let quotient =
                d as f64 * row[r] / (knots[span + r + 1] - knots[span + 1 + r - d]);
            row[r] = previous - quotient;
            previous = quotient;
        }
        row[d] = previous;
    }
}

/// A one-dimensional basis with at most `support` nonzero functions at any
/// point, adjacent when the columns are counted modulo `ncols`.
pub(crate) trait BandedRows: std::fmt::Debug + Send + Sync {
    fn ncols(&self) -> usize;

    fn support(&self) -> usize;

    /// Write the nonzero entries at `x` into `row`, of length `support`, and
    /// return the column of the first one. A NaN point gives a NaN row.
    fn row(&self, x: f64, row: &mut [f64]) -> usize;

    /// The column `offset` places after `first`.
    #[inline]
    fn column(&self, first: usize, offset: usize) -> usize {
        let column = first + offset;
        if column < self.ncols() {
            column
        } else {
            column - self.ncols()
        }
    }

    /// The row at `x` with all `ncols` entries written out.
    fn full_row(&self, x: f64, out: &mut [f64]) -> Result<(), BasisError> {
        if out.len() != self.ncols() {
            crate::bail_dim_basis!(
                "a basis row of {} columns cannot be written to a buffer of length {}",
                self.ncols(),
                out.len()
            );
        }
        let mut row = vec![0.0; self.support()];
        let first = self.row(x, &mut row);
        out.fill(0.0);
        for (offset, &value) in row.iter().enumerate() {
            out[self.column(first, offset)] = value;
        }
        Ok(())
    }

    fn dense(&self, data: ArrayView1<'_, f64>) -> Array2<f64> {
        let ncols = self.ncols();
        let data = data.as_standard_layout();
        let points = data.as_slice().expect("standard layout is contiguous");
        let fill = |entries: &mut [f64], points: &[f64]| {
            let mut row = vec![0.0; self.support()];
            for (out, &x) in entries.chunks_exact_mut(ncols).zip(points) {
                let first = self.row(x, &mut row);
                for (offset, &value) in row.iter().enumerate() {
                    out[self.column(first, offset)] = value;
                }
            }
        };
        let mut entries = vec![0.0; points.len() * ncols];
        if points.len() <= ROWS_PER_TASK {
            fill(&mut entries, points);
        } else {
            entries
                .par_chunks_mut(ncols * ROWS_PER_TASK)
                .zip(points.par_chunks(ROWS_PER_TASK))
                .for_each(|(entries, points)| fill(entries, points));
        }
        Array2::from_shape_vec((points.len(), ncols), entries)
            .expect("one block of ncols entries per point")
    }

    /// The same matrix as [`Self::dense`], stored by columns with its exact
    /// zeros left out. Nothing of size `nrows × ncols` is allocated.
    fn sparse(&self, data: ArrayView1<'_, f64>) -> SparseColMat<usize, f64> {
        let support = self.support();
        let data = data.as_standard_layout();
        let points = data.as_slice().expect("standard layout is contiguous");
        let fill = |rows: &mut [f64], firsts: &mut [usize], points: &[f64]| {
            for ((row, first), &x) in rows.chunks_exact_mut(support).zip(firsts).zip(points) {
                *first = self.row(x, row);
            }
        };
        let mut rows = vec![0.0; points.len() * support];
        let mut firsts = vec![0usize; points.len()];
        if points.len() <= ROWS_PER_TASK {
            fill(&mut rows, &mut firsts, points);
        } else {
            rows.par_chunks_mut(support * ROWS_PER_TASK)
                .zip(firsts.par_chunks_mut(ROWS_PER_TASK))
                .zip(points.par_chunks(ROWS_PER_TASK))
                .for_each(|((rows, firsts), points)| fill(rows, firsts, points));
        }

        let mut column_starts = vec![0usize; self.ncols() + 1];
        for (row, &first) in rows.chunks_exact(support).zip(&firsts) {
            for (offset, &value) in row.iter().enumerate() {
                if value != 0.0 {
                    column_starts[self.column(first, offset) + 1] += 1;
                }
            }
        }
        for column in 0..self.ncols() {
            column_starts[column + 1] += column_starts[column];
        }
        let stored = column_starts[self.ncols()];
        let mut row_indices = vec![0usize; stored];
        let mut entries = vec![0.0; stored];
        // Rows are visited in order, so each column's row indices increase.
        let mut next = column_starts[..self.ncols()].to_vec();
        for (index, (row, &first)) in rows.chunks_exact(support).zip(&firsts).enumerate() {
            for (offset, &value) in row.iter().enumerate() {
                if value != 0.0 {
                    let slot = &mut next[self.column(first, offset)];
                    row_indices[*slot] = index;
                    entries[*slot] = value;
                    *slot += 1;
                }
            }
        }
        SparseColMat::new(
            SymbolicSparseColMat::new_checked(
                points.len(),
                self.ncols(),
                column_starts,
                None,
                row_indices,
            ),
            entries,
        )
    }
}

/// The `order`-th derivative of the B-splines of one degree on one knot vector,
/// as functions on the whole line.
///
/// On the domain `[t_p, t_K]`, where the `K` functions sum to one, these are the
/// B-splines, right-continuous at the interior knots and continuous from the
/// left at `t_K`. Outside it every function is continued by a polynomial, and
/// each derivative order is the derivative of that continuation:
///
/// * when both boundary knots are repeated `p + 1` times the functions continue
///   linearly, with value and slope matched at the boundary;
/// * on any other knot vector they keep their boundary value.
#[derive(Clone, Debug)]
pub(crate) struct BsplineRows<'a> {
    knots: Cow<'a, [f64]>,
    degree: usize,
    order: usize,
    left: f64,
    right: f64,
    /// The last span of positive width in the domain, which holds `right`.
    last_span: usize,
    continues_linearly: bool,
}

impl<'a> BsplineRows<'a> {
    pub(crate) fn new(
        knots: ArrayView1<'a, f64>,
        degree: usize,
        order: usize,
    ) -> Result<Self, BasisError> {
        validate_knots_for_degree(knots, degree)?;
        let knots = knots.to_slice().ok_or_else(|| {
            BasisError::InvalidKnotVector("knot vector is not contiguous".to_string())
        })?;
        let num_basis = knots.len() - degree - 1;
        let (left, right) = (knots[degree], knots[num_basis]);
        if left >= right {
            return Err(BasisError::InvalidKnotVector(format!(
                "the domain [{left}, {right}] of a degree-{degree} B-spline basis on these knots \
                 has no width"
            )));
        }
        Ok(Self {
            degree,
            order,
            left,
            right,
            last_span: degree + knots[degree..num_basis].partition_point(|&knot| knot < right) - 1,
            continues_linearly: knots[0] == left && knots[knots.len() - 1] == right,
            knots: Cow::Borrowed(knots),
        })
    }

    /// The same functions with a copy of the knots.
    pub(crate) fn into_owned(self) -> BsplineRows<'static> {
        BsplineRows {
            knots: Cow::Owned(self.knots.into_owned()),
            degree: self.degree,
            order: self.order,
            left: self.left,
            right: self.right,
            last_span: self.last_span,
            continues_linearly: self.continues_linearly,
        }
    }

    /// The interval `[t_p, t_K]` on which the functions sum to one.
    pub(crate) fn domain(&self) -> (f64, f64) {
        (self.left, self.right)
    }

    /// The first function that is nonzero on the span holding `x`, a point of
    /// the domain.
    #[inline]
    fn first_column(&self, x: f64) -> usize {
        if x >= self.right {
            self.last_span - self.degree
        } else {
            self.knots[self.degree + 1..=self.last_span].partition_point(|&knot| knot <= x)
        }
    }
}

impl BandedRows for BsplineRows<'_> {
    fn ncols(&self) -> usize {
        self.knots.len() - self.degree - 1
    }

    fn support(&self) -> usize {
        self.degree + 1
    }

    fn row(&self, x: f64, row: &mut [f64]) -> usize {
        if x.is_nan() {
            row.fill(f64::NAN);
            return 0;
        }
        let boundary = x.clamp(self.left, self.right);
        let first = self.first_column(boundary);
        let boundary_row = |order: usize, row: &mut [f64]| {
            span_row(boundary, &self.knots, first + self.degree, self.degree, order, row);
        };
        if x == boundary {
            boundary_row(self.order, row);
            return first;
        }
        match (self.order, self.continues_linearly) {
            (0, false) | (1, true) => boundary_row(self.order, row),
            (0, true) => {
                boundary_row(1, row);
                for slope in row.iter_mut() {
                    *slope *= x - boundary;
                }
                // At a boundary knot of full multiplicity one function is one
                // and the others are zero.
                let at_boundary = if x < boundary { 0 } else { self.degree };
                row[at_boundary] += 1.0;
            }
            _ => row.fill(0.0),
        }
        first
    }
}

/// The `order`-th derivative of the uniform B-splines on a circle.
///
/// Function `c` is the degree-`p` cardinal B-spline supported on
/// `origin + [c, c + p + 1]·period/num_basis`, wrapped around the circle.
#[derive(Clone, Debug)]
pub(crate) struct PeriodicBsplineRows {
    origin: f64,
    period: f64,
    degree: usize,
    num_basis: usize,
    order: usize,
    /// The integer knots `−p ..= p + 1` around the cell `[0, 1]`.
    cell_knots: Vec<f64>,
    /// `(num_basis/period)^order`, from the cell coordinate to the circle's.
    derivative_scale: f64,
}

impl PeriodicBsplineRows {
    pub(crate) fn new(
        origin: f64,
        period: f64,
        degree: usize,
        num_basis: usize,
        order: usize,
    ) -> Result<Self, BasisError> {
        if degree < 1 {
            return Err(BasisError::InvalidDegree(degree));
        }
        if num_basis <= degree {
            crate::bail_invalid_basis!(
                "a periodic B-spline basis of degree {degree} needs at least {} functions, got \
                 {num_basis}",
                degree + 1
            );
        }
        if !(origin.is_finite() && period.is_finite() && period > 0.0) {
            crate::bail_invalid_basis!(
                "a periodic B-spline basis needs a finite origin and a finite positive period, \
                 got origin {origin} and period {period}"
            );
        }
        Ok(Self {
            origin,
            period,
            degree,
            num_basis,
            order,
            cell_knots: (0..2 * degree + 2)
                .map(|index| index as f64 - degree as f64)
                .collect(),
            derivative_scale: (num_basis as f64 / period).powi(order as i32),
        })
    }
}

impl BandedRows for PeriodicBsplineRows {
    fn ncols(&self) -> usize {
        self.num_basis
    }

    fn support(&self) -> usize {
        self.degree + 1
    }

    fn row(&self, x: f64, row: &mut [f64]) -> usize {
        if !x.is_finite() {
            row.fill(f64::NAN);
            return 0;
        }
        let phase = (x - self.origin).rem_euclid(self.period) / self.period * self.num_basis as f64;
        // Rounding can carry a point just below the seam onto it; the functions
        // are continuous there, so it stays in the last cell.
        let cell = (phase as usize).min(self.num_basis - 1);
        span_row(
            phase - cell as f64,
            &self.cell_knots,
            self.degree,
            self.degree,
            self.order,
            row,
        );
        if self.order > 0 {
            for value in row.iter_mut() {
                *value *= self.derivative_scale;
            }
        }
        (cell + self.num_basis - self.degree) % self.num_basis
    }
}

/// Visit the entries of one row of a tensor product of banded bases.
///
/// Axis `a` has `ncols[a]` functions, of which the `supports[a]` from column
/// `firsts[a]` on are nonzero in this row. `visit` receives each row-major
/// tensor column of the block with the per-axis offsets it combines.
pub(crate) fn for_each_tensor_entry(
    ncols: &[usize],
    firsts: &[usize],
    supports: &[usize],
    mut visit: impl FnMut(usize, &[usize]),
) {
    let mut offsets = vec![0usize; ncols.len()];
    loop {
        let column = ncols
            .iter()
            .zip(firsts)
            .zip(&offsets)
            .fold(0, |column, ((&width, &first), &offset)| column * width + first + offset);
        visit(column, &offsets);
        let mut axis = ncols.len();
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            offsets[axis] += 1;
            if offsets[axis] < supports[axis] {
                break;
            }
            offsets[axis] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    /// `B_{i,degree}^{(order)}(x)` straight from the recursive definition, with
    /// no local support, span search or reused level. `from_left` takes the
    /// degree-0 functions on `(t_i, t_{i+1}]` instead of `[t_i, t_{i+1})`.
    fn by_definition(
        knots: &[f64],
        i: usize,
        degree: usize,
        order: usize,
        x: f64,
        from_left: bool,
    ) -> f64 {
        if order > degree {
            return 0.0;
        }
        if degree == 0 {
            let inside = if from_left {
                knots[i] < x && x <= knots[i + 1]
            } else {
                knots[i] <= x && x < knots[i + 1]
            };
            return if inside { 1.0 } else { 0.0 };
        }
        let over = |numerator: f64, width: f64| if width > 0.0 { numerator / width } else { 0.0 };
        let left_width = knots[i + degree] - knots[i];
        let right_width = knots[i + degree + 1] - knots[i + 1];
        if order > 0 {
            let lower = |i| by_definition(knots, i, degree - 1, order - 1, x, from_left);
            return degree as f64 * (over(lower(i), left_width) - over(lower(i + 1), right_width));
        }
        let lower = |i| by_definition(knots, i, degree - 1, 0, x, from_left);
        over((x - knots[i]) * lower(i), left_width)
            + over((knots[i + degree + 1] - x) * lower(i + 1), right_width)
    }

    struct Case {
        name: &'static str,
        degree: usize,
        knots: Array1<f64>,
    }

    fn clamped(degree: usize, interior: &[f64], left: f64, right: f64) -> Array1<f64> {
        let mut knots = vec![left; degree + 1];
        knots.extend_from_slice(interior);
        knots.extend(vec![right; degree + 1]);
        Array1::from_vec(knots)
    }

    fn cases() -> Vec<Case> {
        let mut cases = Vec::new();
        for degree in 1..=5usize {
            let open = Array1::from_iter((0..2 * degree + 6).map(|k| -1.0 + 0.5 * k as f64));
            // The last knot inside the domain coincides with its right end, as a
            // knot vector for data piled up at the maximum has it.
            let mut repeated_at_right = open.clone();
            let end = repeated_at_right.len() - degree - 1;
            repeated_at_right[end - 1] = repeated_at_right[end];
            cases.push(Case { name: "open", degree, knots: open });
            cases.push(Case {
                name: "open, repeated at the right end",
                degree,
                knots: repeated_at_right,
            });
            cases.push(Case {
                name: "clamped",
                degree,
                knots: clamped(degree, &[0.1, 0.15, 0.7], 0.0, 1.0),
            });
            cases.push(Case {
                name: "clamped, repeated interior knot",
                degree,
                knots: clamped(degree, &vec![0.4; degree], 0.0, 1.0),
            });
            cases.push(Case {
                name: "clamped, one span",
                degree,
                knots: clamped(degree, &[], -3.0, 7.0),
            });
            cases.push(Case {
                name: "clamped, narrow and wide spans",
                degree,
                knots: clamped(degree, &[1e-9, 2e-9, 5e5], 0.0, 1e6),
            });
        }
        cases
    }

    /// The knots of the domain, their neighbouring floats, and points between.
    fn domain_points(rows: &BsplineRows<'_>) -> Vec<f64> {
        let (left, right) = rows.domain();
        let mut points: Vec<f64> = rows
            .knots
            .iter()
            .flat_map(|&knot| [knot.next_down(), knot, knot.next_up()])
            .chain((0..=40).map(|step| left + (right - left) * step as f64 / 40.0))
            .filter(|&x| x >= left && x <= right)
            .collect();
        points.sort_by(f64::total_cmp);
        points.dedup();
        points
    }

    /// A value level rounds each entry by a few operations. A derivative level
    /// takes differences `b_r = q_{r−1} − q_r` of a sequence that starts and
    /// ends at zero, so `|q|` is at most `degree + 1` times the largest `|b|`
    /// and each such level can enlarge the relative rounding by that factor.
    fn assert_rows_agree(case: &Case, order: usize, x: f64, got: &[f64], want: &[f64]) {
        let scale = want.iter().fold(0.0_f64, |scale, value| scale.max(value.abs()));
        let functions = case.degree + 1;
        let band = gam_linalg::roundoff::accumulation_growth(16 * functions)
            * (functions as f64).powi(order as i32)
            * scale;
        for (column, (&got, &want)) in got.iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() <= band,
                "{} knots, degree {}, order {order}, x = {x}, column {column}: {got:e} against \
                 {want:e} from the definition",
                case.name,
                case.degree
            );
        }
    }

    #[test]
    fn rows_match_the_recursive_definition_on_the_domain() {
        for case in cases() {
            for order in 0..=case.degree + 1 {
                let rows = BsplineRows::new(case.knots.view(), case.degree, order).unwrap();
                let (_, right) = rows.domain();
                let knots = case.knots.as_slice().unwrap();
                let mut got = vec![0.0; rows.ncols()];
                for x in domain_points(&rows) {
                    rows.full_row(x, &mut got).unwrap();
                    let want: Vec<f64> = (0..rows.ncols())
                        .map(|i| by_definition(knots, i, case.degree, order, x, x == right))
                        .collect();
                    assert_rows_agree(&case, order, x, &got, &want);
                    if order == 0 {
                        let sum: f64 = got.iter().sum();
                        assert!((sum - 1.0).abs() < 1e-13, "{}: sum {sum} at {x}", case.name);
                    }
                }
            }
        }
    }

    /// Outside the domain every order is the derivative of one function: linear
    /// on clamped knots, constant on the others.
    #[test]
    fn rows_outside_the_domain_continue_the_boundary() {
        for case in cases() {
            let at = |order: usize, x: f64| {
                let rows = BsplineRows::new(case.knots.view(), case.degree, order).unwrap();
                let mut out = vec![0.0; rows.ncols()];
                rows.full_row(x, &mut out).unwrap();
                out
            };
            let linear = case.name.starts_with("clamped");
            let (left, right) = BsplineRows::new(case.knots.view(), case.degree, 0)
                .unwrap()
                .domain();
            for (boundary, x) in [(left, left - 0.3), (left, -1e7), (right, right + 2.0)] {
                let (value, slope) = (at(0, boundary), at(1, boundary));
                let continued: Vec<f64> = value
                    .iter()
                    .zip(&slope)
                    .map(|(v, s)| if linear { v + (x - boundary) * s } else { *v })
                    .collect();
                assert_rows_agree(&case, 0, x, &at(0, x), &continued);
                let first = at(1, x);
                if linear {
                    assert_eq!(first, slope, "{}: slope at {x}", case.name);
                } else {
                    assert!(first.iter().all(|&v| v == 0.0), "{}: slope at {x}", case.name);
                }
                for order in 2..=case.degree {
                    assert!(at(order, x).iter().all(|&v| v == 0.0), "{}: order {order}", case.name);
                }
            }
        }
    }

    #[test]
    fn dense_and_sparse_matrices_hold_the_same_rows() {
        let degree = 3;
        let knots = clamped(degree, &[0.1, 0.4, 0.4, 0.8], 0.0, 1.0);
        // More rows than one task, few distinct values, points on every knot
        // and outside the domain.
        let data = Array1::from_iter((0..3000).map(|i| -0.2 + 0.1 * (i * 7 % 15) as f64));
        let periodic = |order| PeriodicBsplineRows::new(0.2, 0.9, degree, 5, order).unwrap();
        for order in 0..=2 {
            let open = BsplineRows::new(knots.view(), degree, order).unwrap();
            let ring = periodic(order);
            let bases: [&dyn BandedRows; 2] = [&open, &ring];
            for rows in bases {
                let dense = rows.dense(data.view());
                let sparse = rows.sparse(data.view());
                assert_eq!((sparse.nrows(), sparse.ncols()), dense.dim());
                let (pattern, values) = sparse.parts();
                assert_eq!(values.len(), dense.iter().filter(|&&v| v != 0.0).count());
                for column in 0..sparse.ncols() {
                    for slot in pattern.col_ptr()[column]..pattern.col_ptr()[column + 1] {
                        assert_eq!(values[slot], dense[[pattern.row_idx()[slot], column]]);
                    }
                }
                let mut row = vec![0.0; rows.ncols()];
                for (index, &x) in data.iter().enumerate().step_by(41) {
                    rows.full_row(x, &mut row).unwrap();
                    assert_eq!(dense.row(index).to_vec(), row);
                }
            }
        }
        // A view with a stride reads the same points.
        let rows = periodic(0);
        let strided = data.slice(ndarray::s![..;-3]);
        assert_eq!(rows.dense(strided), rows.dense(strided.to_owned().view()));
    }

    /// The periodic rows against wrapped copies of one recursively defined
    /// cardinal B-spline, including the seam and points far around the circle.
    #[test]
    fn periodic_rows_match_wrapped_cardinal_splines() {
        for degree in 1..=4usize {
            let cardinal = Array1::from_iter((0..degree + 2).map(|k| k as f64));
            let cardinal = cardinal.as_slice().unwrap();
            for num_basis in [degree + 1, degree + 4] {
                let (origin, period) = (-0.75_f64, 5.0_f64);
                let cells_per_unit = num_basis as f64 / period;
                for order in 0..degree {
                    let rows =
                        PeriodicBsplineRows::new(origin, period, degree, num_basis, order).unwrap();
                    let mut got = vec![0.0; num_basis];
                    for step in 0..60 {
                        let phase = step as f64 * num_basis as f64 / 60.0 + 0.013;
                        let want: Vec<f64> = (0..num_basis)
                            .map(|column| {
                                (-2..=2)
                                    .map(|turn| {
                                        let x = phase - column as f64
                                            + (turn * num_basis as i64) as f64;
                                        by_definition(cardinal, 0, degree, order, x, false)
                                    })
                                    .sum::<f64>()
                                    * cells_per_unit.powi(order as i32)
                            })
                            .collect();
                        for turns in [-3.0, 0.0, 1.0] {
                            let x = origin + phase / cells_per_unit + turns * period;
                            rows.full_row(x, &mut got).unwrap();
                            for (column, (got, want)) in got.iter().zip(&want).enumerate() {
                                assert!(
                                    (got - want).abs() < 1e-11,
                                    "degree {degree}, {num_basis} functions, order {order}, \
                                     x = {x}, column {column}: {got} against {want}"
                                );
                            }
                        }
                    }
                    let mut start = vec![0.0; num_basis];
                    rows.full_row(origin, &mut start).unwrap();
                    rows.full_row(origin + period, &mut got).unwrap();
                    assert_eq!(start, got, "the seam is one point");
                }
            }
        }
    }

    #[test]
    fn undefined_points_and_domains_are_not_given_values() {
        let knots = clamped(2, &[0.5], 0.0, 1.0);
        for order in 0..=2 {
            let open = BsplineRows::new(knots.view(), 2, order).unwrap();
            let ring = PeriodicBsplineRows::new(0.0, 1.0, 2, 4, order).unwrap();
            let bases: [&dyn BandedRows; 2] = [&open, &ring];
            for rows in bases {
                let mut row = vec![0.0; rows.support()];
                rows.row(f64::NAN, &mut row);
                assert!(row.iter().all(|v| v.is_nan()));
            }
        }
        let no_width = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0]);
        assert!(matches!(
            BsplineRows::new(no_width.view(), 1, 0),
            Err(BasisError::InvalidKnotVector(_))
        ));
        assert!(PeriodicBsplineRows::new(0.0, 1.0, 3, 3, 0).is_err());
        assert!(PeriodicBsplineRows::new(0.0, 0.0, 3, 8, 0).is_err());
    }
}

//! A Gaussian moved to the nearest point that satisfies `Aβ ≥ b`.
//!
//! # The law
//!
//! A fit that ignores the constraints has the posterior `β ~ N(c, Σ)`. What a
//! constrained fit reports is the law of `Π(β)`, the feasible point nearest to
//! `β` in the metric `Σ⁻¹` (Lin and Dunson 2014; Sen, Patra and Dunson 2018).
//!
//! Conditioning `β` on `Aβ ≥ b` is the other candidate, and it answers a flat
//! stretch wrongly. Where a monotone function is constant every increment is
//! zero, conditioning moves each of them up by about `0.8` of its standard
//! deviation, and the moves add up along the stretch, the more so the more knots
//! it holds. The projection leaves a feasible `β` where it is, and it never moves
//! `β` away from a truth that satisfies the constraints: a projection onto a
//! convex set shortens every distance to a point of that set.
//!
//! # Coordinates
//!
//! With multipliers `λ ≥ 0` the nearest point is `β + ΣAᵀλ`. [`MetricBasis`] is an
//! orthonormal basis `B` of these directions in the metric, so `β = c + Bx + r` with `r`
//! out of reach of every move, `x ~ N(0, I)`, and `x` moves to the nearest point of
//! `{Rx + d ≥ 0}`, `R = AB`, `d = Ac − b`. Every constraint near the law keeps its row of
//! `R`, also where more of them meet than there are directions.
//!
//! # A wider Gaussian in the same metric
//!
//! At every smoothing parameter the nearest point is the one in the metric of that
//! fit, so what the uncertainty of the smoothing parameters adds to `Σ` widens the
//! Gaussian and leaves the metric. Measured in its own `Σ_c⁻¹`, a draw would drag
//! along every coefficient whose uncertainty merely comes from the same smoothing
//! parameter. The coordinates of a draw are then `x = Fw` with `w ~ N(0, I)` and `FFᵀ`
//! their covariance, and the draw itself is `c + Dw + r`, `D` its regression on `w`. It
//! moves to
//!
//! ```text
//! c + r + (D − BF)w + BΠ(Fw),
//! ```
//!
//! so the law is read from `w` and the moved coordinates together.

use super::{MOMENT_RELATIVE_TOLERANCE, RowNearFace};
use gam_linalg::faer_ndarray::FaerEigh;
use gam_linalg::roundoff::accumulation_growth;
use gam_problem::LinearInequalityConstraints;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis, s};

/// An orthonormal basis, in the metric `Σ⁻¹`, of the directions `ΣAᵀ` in which the
/// constraints near a law move its draws.
pub(super) struct MetricBasis {
    /// `B = ΣAᵀC`, one column per direction.
    pub(super) lift: Array2<f64>,
    /// `C`, one row per constraint. `CᵀA(β − c)` are the coordinates of `β`.
    pub(super) combination: Array2<f64>,
}

impl MetricBasis {
    /// Gram–Schmidt on `near`, the row farthest from the span of the earlier ones next.
    ///
    /// The rounding of a direction grows with the reciprocal of what its row has left
    /// outside that span. A row with too little left to resolve the moments adds no
    /// direction: it is a combination of the others.
    pub(super) fn new(near: &[RowNearFace], constraints: &LinearInequalityConstraints) -> Self {
        let p = constraints.a.ncols();
        let indices: Vec<usize> = near.iter().map(|(row, _, _)| *row).collect();
        let rows = constraints.a.select(Axis(0), &indices);
        let variances: Vec<f64> =
            near.iter().zip(rows.rows()).map(|((_, _, column), row)| row.dot(column)).collect();
        let resolved = accumulation_growth(p) / MOMENT_RELATIVE_TOLERANCE;
        let mut free = variances.clone();
        let most = near.len().min(p);
        let mut lift = Array2::<f64>::zeros((p, most));
        let mut combination = Array2::<f64>::zeros((near.len(), most));
        let mut q = 0;
        while q < most {
            let shares = free.iter().zip(&variances).map(|(free, variance)| free / variance);
            let (next, share) = shares.enumerate().fold((0, 0.0), |most, one| {
                if one.1 > most.1 { one } else { most }
            });
            if share <= resolved {
                break;
            }
            let mut functional = rows.row(next).to_owned();
            let mut direction = near[next].2.clone();
            let mut weights = Array1::<f64>::zeros(near.len());
            weights[next] = 1.0;
            // The second pass removes what rounding left of the first.
            for _ in 0..2 {
                let along = lift.slice(s![.., ..q]).t().dot(&functional);
                direction -= &lift.slice(s![.., ..q]).dot(&along);
                weights -= &combination.slice(s![.., ..q]).dot(&along);
                functional = rows.t().dot(&weights);
            }
            let length = functional.dot(&direction).sqrt();
            direction /= length;
            weights /= length;
            for (free, part) in free.iter_mut().zip(rows.dot(&direction)) {
                *free -= part * part;
            }
            free[next] = 0.0;
            lift.column_mut(q).assign(&direction);
            combination.column_mut(q).assign(&weights);
            q += 1;
        }
        Self {
            lift: lift.slice_move(s![.., ..q]),
            combination: combination.slice_move(s![.., ..q]),
        }
    }
}

/// The constraints near a posterior, in the coordinates of a [`MetricBasis`].
pub(super) struct ProjectedFace {
    /// `d = Ac − b`.
    slack: Vec<f64>,
    /// `R = AB`, one row per constraint.
    normals: Array2<f64>,
    /// `F`, where the Gaussian is wider than the metric.
    spread: Option<Array2<f64>>,
}

/// The constraints a projection holds at their bound, with the QR factors of
/// their normals.
#[derive(Default)]
pub(super) struct HeldRows {
    rows: Vec<usize>,
    multipliers: Vec<f64>,
    /// Orthonormal directions, one after the other.
    basis: Vec<f64>,
    /// The columns of the upper-triangular factor, packed.
    triangle: Vec<f64>,
    /// The normal being taken up is `basis·along + rest`, and `exchange` is what
    /// the multipliers lose for a unit of its own.
    along: Vec<f64>,
    rest: Vec<f64>,
    exchange: Vec<f64>,
    /// The point being moved, where it was.
    start: Vec<f64>,
}

impl HeldRows {
    fn clear(&mut self) {
        self.rows.clear();
        self.multipliers.clear();
        self.basis.clear();
        self.triangle.clear();
    }

    fn split(&mut self, normal: ArrayView1<'_, f64>) {
        let count = self.rows.len();
        self.rest.clear();
        self.rest.extend(normal);
        self.along.clear();
        self.along.resize(count, 0.0);
        // The second pass removes what rounding left of the first.
        for _ in 0..2 {
            for (along, direction) in
                self.along.iter_mut().zip(self.basis.chunks_exact(normal.len()))
            {
                let part: f64 = self.rest.iter().zip(direction).map(|(a, b)| a * b).sum();
                *along += part;
                for (rest, direction) in self.rest.iter_mut().zip(direction) {
                    *rest -= part * direction;
                }
            }
        }
        self.exchange.clear();
        self.exchange.extend_from_slice(&self.along);
        for column in (0..count).rev() {
            let start = column * (column + 1) / 2;
            let value = self.exchange[column] / self.triangle[start + column];
            self.exchange[column] = value;
            for (above, entry) in
                self.exchange[..column].iter_mut().zip(&self.triangle[start..start + column])
            {
                *above -= value * entry;
            }
        }
    }

    /// Hold `row`, the one last split.
    fn hold(&mut self, row: usize, multiplier: f64) {
        let length = self.rest.iter().map(|value| value * value).sum::<f64>().sqrt();
        self.basis.extend(self.rest.iter().map(|value| value / length));
        self.triangle.extend_from_slice(&self.along);
        self.triangle.push(length);
        self.rows.push(row);
        self.multipliers.push(multiplier);
    }

    fn release(&mut self, position: usize, normals: &Array2<f64>) {
        let rows = self.rows.split_off(position);
        let multipliers = self.multipliers.split_off(position);
        self.basis.truncate(position * normals.ncols());
        self.triangle.truncate(position * (position + 1) / 2);
        for (row, multiplier) in rows.into_iter().zip(multipliers).skip(1) {
            self.split(normals.row(row));
            self.hold(row, multiplier);
        }
    }

    /// The held row whose multiplier reaches zero first, and the step at which it
    /// does.
    fn first_released(&self) -> (usize, f64) {
        self.multipliers
            .iter()
            .zip(&self.exchange)
            .enumerate()
            .filter(|(_, (_, exchange))| **exchange > 0.0)
            .map(|(position, (multiplier, exchange))| (position, multiplier.max(0.0) / exchange))
            .fold((0, f64::INFINITY), |first, next| if next.1 < first.1 { next } else { first })
    }
}

impl ProjectedFace {
    /// `rows` are the constraints that can bind, `center` is `c` and `lift` is `B`.
    pub(super) fn new(
        constraints: &LinearInequalityConstraints,
        rows: &[usize],
        center: &Array1<f64>,
        lift: ArrayView2<'_, f64>,
        spread: Option<Array2<f64>>,
    ) -> Self {
        let rows_of_a = constraints.a.select(Axis(0), rows);
        let slack = rows_of_a.dot(center) - constraints.b.select(Axis(0), rows);
        Self { slack: slack.to_vec(), normals: rows_of_a.dot(&lift), spread }
    }

    /// The most by which a step of one standard deviation of the Gaussian exceeds one in
    /// the metric.
    pub(super) fn widening(&self) -> Result<f64, String> {
        let Some(spread) = &self.spread else {
            return Ok(1.0);
        };
        let (squares, _) = spread
            .t()
            .dot(spread)
            .eigh(faer::Side::Lower)
            .map_err(|error| format!("the widening of a constrained posterior: {error}"))?;
        Ok(squares.iter().fold(0.0f64, |most, &square| most.max(square)).sqrt())
    }

    /// A standard deviation whose normal tails bound, around their median, those of
    /// `lift·values` over the nodes. A move to the nearest point lengthens no distance of
    /// the metric. `width` is what [`Self::widening`] gives.
    pub(super) fn deviation(&self, lift: ArrayView1<'_, f64>, width: f64) -> f64 {
        let length = |vector: ArrayView1<'_, f64>| vector.dot(&vector).sqrt();
        let Some(spread) = &self.spread else {
            return length(lift);
        };
        let (drawn, moved) = lift.split_at(Axis(0), self.dimension());
        length((spread.t().dot(&moved) + drawn).view()) + width * length(moved)
    }

    /// The number of coordinates of a point.
    pub(super) fn dimension(&self) -> usize {
        self.normals.ncols()
    }

    /// The number of constraints that can bind.
    pub(super) fn constraints(&self) -> usize {
        self.normals.nrows()
    }

    /// How many values a node holds.
    pub(super) fn readings(&self) -> usize {
        self.dimension() * if self.spread.is_some() { 2 } else { 1 }
    }

    /// The covariance a node's values have before the move.
    pub(super) fn before(&self) -> Array2<f64> {
        let q = self.dimension();
        let Some(spread) = &self.spread else {
            return Array2::eye(q);
        };
        let mut covariance = Array2::eye(2 * q);
        covariance.slice_mut(s![q.., ..q]).assign(spread);
        covariance.slice_mut(s![..q, q..]).assign(&spread.t());
        covariance.slice_mut(s![q.., q..]).assign(&spread.dot(&spread.t()));
        covariance
    }

    /// The standard deviations a node's values have before the move.
    pub(super) fn scales(&self) -> Vec<f64> {
        self.before().diag().iter().map(|variance| variance.sqrt()).collect()
    }

    /// Write the nearest feasible point to the draw made from the standard normals `drawn`,
    /// after these normals themselves where the Gaussian is wider than the metric.
    pub(super) fn node(
        &self,
        mut drawn: Vec<f64>,
        held: &mut HeldRows,
        values: ArrayViewMut1<'_, f64>,
    ) -> Result<(), String> {
        let moved = match &self.spread {
            None => values,
            Some(spread) => {
                let (mut before, moved) = values.split_at(Axis(0), self.dimension());
                let normals = Array1::from(drawn);
                before.assign(&normals);
                drawn = spread.dot(&normals).to_vec();
                moved
            }
        };
        self.nearest(&mut drawn, held)?;
        moved.into_iter().zip(drawn).for_each(|(value, moved)| *value = moved);
        Ok(())
    }

    /// Move `point` to the nearest feasible point.
    ///
    /// The dual active-set method of Goldfarb and Idnani in the identity metric:
    /// take up the most violated row, move along the part of its normal that the
    /// held rows leave free, and release a held row when its multiplier reaches
    /// zero.
    pub(super) fn nearest(
        &self,
        point: &mut [f64],
        held: &mut HeldRows,
    ) -> Result<(), String> {
        held.clear();
        held.start.clear();
        held.start.extend_from_slice(point);
        let mut distance = 0.0;
        while let Some((row, mut value)) = self.most_violated(point, &held.rows) {
            let normal = self.normals.row(row);
            let unresolved =
                normal.dot(&normal) * accumulation_growth(4 * normal.len()).powi(2);
            let mut multiplier = 0.0;
            loop {
                held.split(normal);
                let free: f64 = held.rest.iter().map(|value| value * value).sum();
                let full = if free > unresolved { -value / free } else { f64::INFINITY };
                let (released, limit) = held.first_released();
                let step = full.min(limit);
                if step == f64::INFINITY {
                    return Err("the constraints leave no interior".to_string());
                }
                for (multiplier, exchange) in held.multipliers.iter_mut().zip(&held.exchange) {
                    *multiplier -= step * exchange;
                }
                multiplier += step;
                if free > unresolved {
                    for (coordinate, rest) in point.iter_mut().zip(&held.rest) {
                        *coordinate += step * rest;
                    }
                    value += step * free;
                }
                if full <= limit {
                    held.hold(row, multiplier);
                    break;
                }
                held.release(released, &self.normals);
            }
            // The distance rises with every row that is taken up. Where it does not,
            // what is left of the violation is rounding.
            let moved: f64 =
                point.iter().zip(&held.start).map(|(a, b)| (a - b) * (a - b)).sum();
            if !(moved > distance) {
                break;
            }
            distance = moved;
        }
        Ok(())
    }

    /// What `row` reads at `point`, and the sum of its terms' sizes.
    fn read(&self, row: usize, point: &[f64]) -> (f64, f64) {
        let slack = self.slack[row];
        self.normals.row(row).iter().zip(point).fold(
            (slack, slack.abs()),
            |(value, size), (normal, coordinate)| {
                let term = normal * coordinate;
                (value + term, size + term.abs())
            },
        )
    }

    /// The row violated by the most standard deviations, with what it reads.
    fn most_violated(&self, point: &[f64], held: &[usize]) -> Option<(usize, f64)> {
        let mut worst: Option<(usize, f64, f64)> = None;
        for (row, normal) in self.normals.outer_iter().enumerate() {
            let (value, size) = self.read(row, point);
            if value >= -accumulation_growth(normal.len() + 1) * size || held.contains(&row) {
                continue;
            }
            let depth = value * value / normal.dot(&normal);
            if worst.is_none_or(|(_, _, deepest)| depth > deepest) {
                worst = Some((row, value, depth));
            }
        }
        worst.map(|(row, value, _)| (row, value))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ConstrainedPosteriorGeometry, ConstrainedProjectionLaw};
    use super::*;
    use gam_linalg::triangular::{CholeskyGuard, cholesky_factor_in_place, cholesky_solve_matrix};
    use gam_linalg::utils::splitmix64_hash;
    use gam_math::probability::{normal_cdf, normal_pdf, standard_normal_quantile};
    use ndarray::array;

    fn face(slack: Vec<f64>, normals: Array2<f64>) -> ProjectedFace {
        ProjectedFace { slack, normals, spread: None }
    }

    fn nearest(face: &ProjectedFace, point: &[f64]) -> (Vec<f64>, HeldRows) {
        let mut moved = point.to_vec();
        let mut held = HeldRows::default();
        face.nearest(&mut moved, &mut held).expect("a feasible point");
        (moved, held)
    }

    #[test]
    fn opposite_bounds_clamp() {
        let interval = face(vec![1.0, 2.0], array![[1.0], [-1.0]]);
        for (at, expected) in [(-5.0, -1.0), (-1.0, -1.0), (0.5, 0.5), (2.0, 2.0), (9.0, 2.0)] {
            assert_eq!(nearest(&interval, &[at]).0[0], expected);
        }
    }

    /// `x ≥ 0`, `y ≥ 0` and `x + y ≥ 1`: more rows than coordinates, one of them
    /// diagonal.
    #[test]
    fn dependent_rows_keep_their_own_wall() {
        let half = 0.5f64.sqrt();
        let region =
            face(vec![0.0, 0.0, -half], array![[1.0, 0.0], [0.0, 1.0], [half, half]]);
        for (from, to) in [
            ([0.0, 0.0], [0.5, 0.5]),
            ([-1.0, 3.0], [0.0, 3.0]),
            ([3.0, -4.0], [3.0, 0.0]),
            ([-4.0, 0.5], [0.0, 1.0]),
            ([2.0, 2.0], [2.0, 2.0]),
        ] {
            let (moved, _) = nearest(&region, &from);
            for (moved, to) in moved.iter().zip(to) {
                assert!((moved - to).abs() < 1e-14, "{from:?} went to {moved:?}, not {to}");
            }
        }
    }

    #[test]
    fn an_empty_region_is_refused() {
        let empty = face(vec![-1.0, -1.0], array![[1.0], [-1.0]]);
        let outcome = empty.nearest(&mut [0.0], &mut HeldRows::default());
        assert!(outcome.expect_err("no point is feasible").contains("no interior"));
    }

    /// The optimality conditions determine the nearest point: it is feasible, it
    /// differs from where it came from by nonnegative multiples of the normals, and
    /// only rows at their bound carry one. The region is not empty because every
    /// row is satisfied at one common point.
    #[test]
    fn random_polyhedra_meet_the_optimality_conditions() {
        let mut state = 7u64;
        let mut uniform = || {
            state = splitmix64_hash(state);
            2.0 * (state >> 11) as f64 / (1u64 << 53) as f64 - 1.0
        };
        let mut releases = 0;
        for case in 0..400 {
            let q = 1 + case % 9;
            let rows = q + case % 7;
            let normals = Array2::from_shape_fn((rows, q), |_| uniform());
            let inside: Array1<f64> = (0..q).map(|_| uniform()).collect();
            let slack: Vec<f64> =
                normals.dot(&inside).iter().map(|read| uniform().abs() - read).collect();
            let region = face(slack, normals);
            let start: Vec<f64> = (0..q).map(|_| 4.0 * uniform()).collect();
            let (moved, held) = nearest(&region, &start);
            for row in 0..rows {
                let (value, _) = region.read(row, &moved);
                assert!(value > -1e-11, "case {case}: row {row} reads {value:e}");
                if held.rows.contains(&row) {
                    assert!(value < 1e-11, "case {case}: held row {row} reads {value:e}");
                }
            }
            let mut rebuilt = Array1::from(start.clone());
            for (&row, &multiplier) in held.rows.iter().zip(&held.multipliers) {
                assert!(multiplier > -1e-11, "case {case}: multiplier {multiplier:e}");
                rebuilt.scaled_add(multiplier, &region.normals.row(row));
            }
            for (rebuilt, moved) in rebuilt.iter().zip(&moved) {
                assert!((rebuilt - moved).abs() < 1e-10, "case {case}: {rebuilt} against {moved}");
            }
            let violated = (0..rows).filter(|&row| region.read(row, &start).0 < 0.0).count();
            releases += usize::from(violated > held.rows.len());
        }
        assert!(releases > 0, "no case held fewer rows than its start violated");
    }

    fn law(
        covariance: &Array2<f64>,
        center: &Array1<f64>,
        mode: &Array1<f64>,
        constraints: &LinearInequalityConstraints,
    ) -> ConstrainedPosteriorGeometry {
        ConstrainedPosteriorGeometry::new(
            constraints.clone(),
            mode.clone(),
            center.clone(),
            covariance.dot(&constraints.a.t()),
        )
        .expect("the moments of the projected law")
    }

    fn inverse(covariance: &Array2<f64>) -> Array2<f64> {
        let factor = cholesky_factor_in_place(covariance.view(), CholeskyGuard::FiniteStrict)
            .expect("a definite covariance");
        cholesky_solve_matrix(&factor, &Array2::eye(covariance.nrows()))
    }

    /// The basis spans every row, also those that depend on others, and reads its own
    /// coordinates. The last row is a combination of the first two up to `1e-9`.
    #[test]
    fn the_basis_is_orthonormal_in_the_metric() {
        let covariance = array![[4.0, 1.0, 0.0], [1.0, 2.0, -0.5], [0.0, -0.5, 3.0]];
        let constraints = LinearInequalityConstraints::new(
            array![
                [1.0, 0.0, 0.0],
                [1.0, 1e-3, 0.0],
                [0.0, -1.0, 0.0],
                [2.0, 1.0, 1e-9]
            ],
            Array1::zeros(4),
        )
        .expect("four rows");
        let near: Vec<RowNearFace> = (0..4)
            .map(|row| (row, 0.0, covariance.dot(&constraints.a.row(row))))
            .collect();
        let basis = MetricBasis::new(&near, &constraints);
        assert_eq!(basis.lift.ncols(), 2);
        let reading = constraints.a.t().dot(&basis.combination);
        for (found, wanted) in reading.t().dot(&basis.lift).iter().zip(&Array2::<f64>::eye(2)) {
            assert!((found - wanted).abs() < 1e-13, "{found} against {wanted}");
        }
        for (found, wanted) in covariance.dot(&reading).iter().zip(&basis.lift) {
            assert!((found - wanted).abs() < 1e-9, "{found} against {wanted}");
        }
        for (row, _, column) in &near {
            let along = basis.lift.dot(&basis.lift.t().dot(&constraints.a.row(*row)));
            for (found, wanted) in along.iter().zip(column) {
                assert!((found - wanted).abs() < 1e-8, "row {row}: {found} against {wanted}");
            }
        }
    }

    /// `β₀ ≥ 0` alone leaves `max(β₀, 0)`, and `β₁` follows it by the regression of
    /// `β₁` on `β₀`.
    #[test]
    fn one_bound_is_a_clamped_normal() {
        let covariance = array![[4.0, 1.0], [1.0, 2.0]];
        let constraints = LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0])
            .expect("one bound");
        let z = standard_normal_quantile(0.975).expect("a normal quantile");
        for center in [-3.0, -0.5, 0.0, 1.0, 6.0] {
            let mode = array![f64::max(center, 0.0), -0.3 + 0.25 * f64::max(-center, 0.0)];
            let geometry = law(&covariance, &array![center, -0.3], &mode, &constraints);
            let (below, density) = (normal_cdf(center / 2.0), normal_pdf(center / 2.0));
            let expected = center * below + 2.0 * density;
            let second = (center * center + 4.0) * below + 2.0 * center * density;
            let mean = geometry.posterior_mean().expect("a mean");
            assert!((mean[0] - expected).abs() < 5e-3, "{center}: {mean} against {expected}");
            assert!((mean[1] + 0.3 - 0.25 * (expected - center)).abs() < 5e-3, "{center}: {mean}");
            let moved = geometry.covariance(&covariance).expect("a covariance");
            assert!(
                (moved[[0, 0]] - (second - expected * expected)).abs() < 1e-2,
                "{center}: variance {} against {}",
                moved[[0, 0]],
                second - expected * expected
            );
            let intervals = ConstrainedProjectionLaw::new(&covariance, &geometry)
                .expect("the law")
                .equal_tailed_intervals(array![[1.0, 0.0]].view(), 0.95)
                .expect("an interval");
            for (end, at) in [(intervals[0].0, center - 2.0 * z), (intervals[0].1, center + 2.0 * z)]
            {
                if at < 0.0 {
                    assert!(end.abs() < 1e-12, "{center}: the bound carries this end, not {end}");
                } else {
                    assert!((end - at).abs() < 0.04, "{center}: {end} against {at}");
                }
            }
        }
    }

    /// A wider Gaussian moves `β₀` to `max(β₀, 0)` with its own spread, and `β₁` follows
    /// by the regression of the metric, however strongly the two are coupled in what
    /// widens it.
    #[test]
    fn a_wider_gaussian_moves_in_the_metric_of_the_fit() {
        let covariance = array![[4.0, 1.0], [1.0, 2.0]];
        let widening = array![[2.0, -3.0], [-3.0, 5.0]];
        let constraints = LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0])
            .expect("one bound");
        let (center, sd) = (-0.5, 6f64.sqrt());
        let geometry = law(&covariance, &array![center, -0.3], &array![0.0, -0.175], &constraints);
        let ambient = &covariance + &widening;
        let wider = geometry
            .under(ambient.dot(&constraints.a.t()).view())
            .expect("the law of the wider Gaussian");
        let (below, density) = (normal_cdf(center / sd), normal_pdf(center / sd));
        let expected = center * below + sd * density;
        let second = (center * center + sd * sd) * below + center * sd * density;
        // The move `m = max(−β₀, 0)`: its mean, its variance and `Cov(β₀, m)`.
        let moved = expected - center;
        let spread = center * center + sd * sd - second - moved * moved;
        let with_draw = -sd * sd * (1.0 - below);
        let mean = wider.posterior_mean().expect("a mean");
        assert!((mean[0] - expected).abs() < 5e-3, "{mean} against {expected}");
        assert!((mean[1] + 0.3 - 0.25 * moved).abs() < 5e-3, "{mean}: a move of {moved}");
        let found = wider.covariance(&ambient).expect("a covariance");
        // `β₁ + m/4`, and `Cov(β₁, m) = Cov(β₁, β₀)/Var(β₀)·Cov(β₀, m)`.
        let along = ambient[[0, 1]] / ambient[[0, 0]] * with_draw;
        let truth = array![
            [sd * sd + 2.0 * with_draw + spread, ambient[[0, 1]] + along + 0.25 * (with_draw + spread)],
            [0.0, ambient[[1, 1]] + 0.5 * along + 0.0625 * spread]
        ];
        for (i, j) in [(0, 0), (0, 1), (1, 1)] {
            assert!(
                (found[[i, j]] - truth[[i, j]]).abs() < 0.02,
                "({i},{j}): {} against {}",
                found[[i, j]],
                truth[[i, j]]
            );
        }
    }

    /// A bound six standard deviations of the fit away is two of the wider Gaussian's.
    #[test]
    fn a_wider_gaussian_reaches_a_row_the_fit_does_not() {
        let constraints = LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0])
            .expect("one bound");
        let center = array![6.0, 1.0];
        let covariance = Array2::<f64>::eye(2);
        let geometry = law(&covariance, &center, &center, &constraints);
        assert!(geometry.correction().expect("moments").is_none(), "out of the fit's reach");
        let ambient = array![[9.0, 0.0], [0.0, 1.0]];
        let wider = geometry
            .under(ambient.dot(&constraints.a.t()).view())
            .expect("the law of the wider Gaussian");
        let mean = wider.posterior_mean().expect("a mean");
        let expected = 6.0 * normal_cdf(2.0) + 3.0 * normal_pdf(2.0);
        assert!((mean[0] - expected).abs() < 3e-3, "{mean} against {expected}");
        assert!(expected > 6.02, "the bound moves the mean by more than the tolerance");
    }

    /// The wider Gaussian moves `β₀` far, and in the metric of the fit `β₁` goes along, to
    /// a bound that is ten of its standard deviations away in either Gaussian.
    #[test]
    fn a_move_reaches_a_row_that_no_draw_does() {
        let covariance = array![[1.0, -0.9], [-0.9, 1.0]];
        let constraints = LinearInequalityConstraints::new(Array2::eye(2), array![0.0, -10.0])
            .expect("two bounds");
        let geometry = law(&covariance, &array![0.0, 0.0], &array![0.0, 0.0], &constraints);
        assert_eq!(geometry.correction().expect("moments").expect("a near bound").rows, [0]);
        let ambient = array![[26.0, -0.9], [-0.9, 1.0]];
        let wider = geometry
            .under(ambient.view())
            .expect("the law of the wider Gaussian");
        let correction = wider.correction().expect("moments").expect("near bounds");
        assert_eq!(correction.rows.len(), 2, "both bounds hold draws");
    }

    /// The upper end lies `z − 2.5` standard deviations above a bound that holds 99.4 % of
    /// the mass, far outside the spread of what is left.
    #[test]
    fn an_interval_reaches_past_the_bound_that_holds_the_mass() {
        let covariance = Array2::<f64>::eye(2);
        let constraints = LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0])
            .expect("one bound");
        let geometry = law(&covariance, &array![-2.5, 0.0], &array![0.0, 0.0], &constraints);
        let (lower, upper) = ConstrainedProjectionLaw::new(&covariance, &geometry)
            .expect("the law")
            .equal_tailed_intervals(array![[1.0, 0.0]].view(), 0.999)
            .expect("an interval")[0];
        let expected = standard_normal_quantile(0.9995).expect("a normal quantile") - 2.5;
        assert!(lower.abs() < 1e-12, "{lower}");
        assert!((upper - expected).abs() < 0.04, "{upper} against {expected}");
    }

    /// A bound 4.6 standard deviations away moves no moment, and still holds the draws that
    /// pass it.
    #[test]
    fn a_draw_past_a_bound_the_moments_leave_out_is_moved() {
        let covariance = array![[4.0, 1.0], [1.0, 2.0]];
        let constraints = LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0])
            .expect("one bound");
        let center = array![9.2, -0.3];
        let geometry = law(&covariance, &center, &center, &constraints);
        assert!(geometry.correction().expect("moments").is_none(), "out of the moments' reach");
        let mut draws = array![[-1.0, 0.7], [0.5, 0.7]];
        geometry.project_draws(&inverse(&covariance), &mut draws).expect("projected draws");
        for (found, expected) in draws.iter().zip([0.0, 0.95, 0.5, 0.7]) {
            assert!((found - expected).abs() < 1e-7, "{draws}");
        }
    }

    /// Rising coefficients whose ends differ by at least one half: five rows on four
    /// independent normals. The certified moments and the interval of a contrast that
    /// no row carries agree with a hundred thousand projected draws, for the law of the
    /// fit and for that of a wider Gaussian.
    #[test]
    fn moments_and_intervals_agree_with_projected_draws() {
        const DRAWS: usize = 100_000;
        let mut state = 11u64;
        let mut normal = || {
            state = splitmix64_hash(state);
            let uniform = ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            standard_normal_quantile(uniform).expect("a normal quantile")
        };
        let root = Array2::from_shape_fn((5, 5), |(i, j)| {
            0.4 * normal() + if i == j { 0.6 } else { 0.0 }
        });
        let covariance = root.dot(&root.t());
        let center = array![0.3, 0.1, 0.4, 0.2, 0.5];
        let constraints = LinearInequalityConstraints::new(
            array![
                [-1.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, -1.0, 1.0],
                [-1.0, 0.0, 0.0, 0.0, 1.0]
            ],
            array![0.0, 0.0, 0.0, 0.0, 0.5],
        )
        .expect("five rows");
        let mut mode = center.clone().insert_axis(Axis(0));
        let precision = inverse(&covariance);
        law(&covariance, &center, &center, &constraints)
            .project_draws(&precision, &mut mode)
            .expect("the projected centre");
        let of_fit = law(&covariance, &center, &mode.row(0).to_owned(), &constraints);
        let widening = Array2::from_shape_fn((5, 2), |_| 0.5 * normal());
        let wide = &covariance + &widening.dot(&widening.t());
        let of_wide = of_fit
            .under(wide.dot(&constraints.a.t()).view())
            .expect("a wider law");
        let standard = Array2::from_shape_fn((DRAWS, 5), |_| normal());
        let draws_of_fit = standard.dot(&root.t()) + &center;
        let more = Array2::from_shape_fn((DRAWS, 2), |_| normal());
        let draws_of_wide = &draws_of_fit + &more.dot(&widening.t());
        for (geometry, covariance, mut draws) in
            [(of_fit, covariance, draws_of_fit), (of_wide, wide, draws_of_wide)]
        {
            geometry.project_draws(&precision, &mut draws).expect("projected draws");
            for draw in draws.rows() {
                let least = (constraints.a.dot(&draw) - &constraints.b)
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                assert!(least > -1e-10, "a draw violates a row by {least:e}");
            }
            let drawn_mean = draws.mean_axis(Axis(0)).expect("draws");
            let centered = &draws - &drawn_mean;
            let drawn_covariance = centered.t().dot(&centered) / DRAWS as f64;
            let mean = geometry.posterior_mean().expect("a mean");
            let moved = geometry.covariance(&covariance).expect("a covariance");
            for i in 0..5 {
                assert!((mean[i] - drawn_mean[i]).abs() < 0.02, "{mean} against {drawn_mean}");
                for j in 0..5 {
                    assert!(
                        (moved[[i, j]] - drawn_covariance[[i, j]]).abs() < 0.03,
                        "covariance ({i},{j}): {} against {}",
                        moved[[i, j]],
                        drawn_covariance[[i, j]]
                    );
                }
            }
            let contrast = array![0.2, -0.1, 0.3, 0.7, 1.0];
            let mut read = draws.dot(&contrast).to_vec();
            read.sort_by(f64::total_cmp);
            let interval = ConstrainedProjectionLaw::new(&covariance, &geometry)
                .expect("the law")
                .equal_tailed_intervals(contrast.view().insert_axis(Axis(0)), 0.9)
                .expect("an interval")[0];
            for (end, at) in [(interval.0, DRAWS / 20), (interval.1, DRAWS - DRAWS / 20)] {
                assert!((end - read[at]).abs() < 0.04, "{end} against {}", read[at]);
            }
        }
    }
}

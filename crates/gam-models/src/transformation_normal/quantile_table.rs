//! The fitted transformations of a set of rows, in the form predictions read them.
//!
//! The law of a row is `F(y | x) = Φ(h(y | x))`: a quantile is `h⁻¹(Φ⁻¹(p))`, a draw
//! `h⁻¹(Z)`, a mean `∫ y dΦ(h(y))`. [`CtnTransformTable`] answers all of them from the
//! polynomials `h` consists of, so none of them is an interpolation.
//!
//! Between two neighbouring knots `a < b`, `h` is one polynomial of degree
//! `p = degree + 1`. In the Bernstein basis of the interval, with `0 ≤ t ≤ 1`,
//!
//! ```text
//! h(a + (b − a)t) = Σ_j c_j·C(p, j)·tʲ(1 − t)ᵖ⁻ʲ,            j = 0 … p
//! dh/dt           = p·Σ_j r_j·C(p−1, j)·tʲ(1 − t)ᵖ⁻¹⁻ʲ,      j = 0 … p−1
//! ```
//!
//! with the control steps `r_j = c_{j+1} − c_j`. The table holds the steps. Each is a
//! sum of products of non-negative numbers plus its share of the monotonicity floor
//! ([`CtnResponseChart::control_steps`]), so `h` increases on every interval.
//!
//! Past the boundary knots `h` continues affinely with the slope it has there
//! (gam#2600). Every integral has a closed form on these tails.

use super::CtnResponseChart;
use gam_linalg::faer_ndarray::fast_abt;
use gam_math::probability::{normal_cdf_and_pdf, normal_pdf};
use gam_math::special::gauss_legendre;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// The transformations `h(· | x_i)` of a set of rows.
#[derive(Clone, Debug)]
pub struct CtnTransformTable {
    /// The distinct knots, from one end of the support to the other.
    knots: Array1<f64>,
    /// `h` at the knots, one row per covariate row. It never falls along a row. It
    /// stands still where only the monotonicity floor is left and rises by less than a
    /// rounding: such an interval has no probability and no quantile.
    latent: Array2<f64>,
    /// The control steps, `degree + 1` per interval, one row per covariate row.
    steps: Array2<f64>,
}

impl CtnTransformTable {
    /// The transformations with the coordinates `alpha` (`n × p_resp`) and the offsets
    /// `offset`. A row whose control steps are not all positive is refused: it need not
    /// increase, which takes a negative shape coordinate.
    pub fn new(
        chart: &CtnResponseChart,
        alpha: &Array2<f64>,
        offset: ArrayView1<'_, f64>,
    ) -> Result<Self, String> {
        let (knots, columns) = chart.control_steps()?;
        let last = knots.len() - 1;
        let order = columns.nrows() / last;
        let [floor, floor_slope] = chart.floor(knots[0]);
        let mut steps = fast_abt(alpha, &columns);
        let mut latent = Array2::<f64>::zeros((alpha.nrows(), last + 1));
        latent
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(steps.axis_iter_mut(Axis(0)))
            .enumerate()
            .try_for_each(|(i, (mut latent, mut steps))| {
                latent[0] = alpha[[i, 0]] + (offset[i] + floor);
                for cell in 0..last {
                    let share = floor_slope * (knots[cell + 1] - knots[cell]) / order as f64;
                    let mut steps = steps.slice_mut(s![cell * order..(cell + 1) * order]);
                    steps.mapv_inplace(|step| step + share);
                    latent[cell + 1] = latent[cell] + steps.sum();
                }
                if !(latent[0].is_finite() && latent[last].is_finite()) {
                    return Err(format!("the transformation of row {i} is not finite"));
                }
                if let Some(step) = steps.iter().find(|&&step| !(step > 0.0)) {
                    return Err(format!(
                        "the transformation of row {i} need not increase (control step {step:e}): \
                         a shape coordinate is negative"
                    ));
                }
                Ok(())
            })?;
        Ok(Self { knots, latent, steps })
    }

    /// Number of covariate rows the table carries.
    pub fn nrows(&self) -> usize {
        self.latent.nrows()
    }

    /// The distinct knots. The first and the last are the ends of the support, where the
    /// affine tails start.
    pub fn knots(&self) -> ArrayView1<'_, f64> {
        self.knots.view()
    }

    /// `h` at the knots (`n × knots`).
    pub fn latent(&self) -> ArrayView2<'_, f64> {
        self.latent.view()
    }

    /// `h(y | x_row)`.
    pub fn evaluate(&self, row: usize, y: f64) -> f64 {
        let last = self.knots.len() - 1;
        if y <= self.knots[0] {
            return self.latent[[row, 0]] + (y - self.knots[0]) * self.end_slopes(row)[0];
        }
        if y >= self.knots[last] {
            return self.latent[[row, last]] + (y - self.knots[last]) * self.end_slopes(row)[1];
        }
        let cell = (1..last).take_while(|&k| self.knots[k] <= y).count();
        let piece = self.piece(row, cell);
        piece.at((y - piece.left) / piece.width).0
    }

    /// `h⁻¹(target | x_row)`, the response whose latent value is `target`.
    pub fn invert(&self, row: usize, target: f64) -> f64 {
        self.invert_with_slope(row, target).0
    }

    /// `h⁻¹(target | x_row)` and its derivative in `target`, `1/h'`.
    pub(crate) fn invert_with_slope(&self, row: usize, target: f64) -> (f64, f64) {
        let last = self.knots.len() - 1;
        let latent = self.latent.row(row);
        for (knot, outside) in [(0, target <= latent[0]), (last, target >= latent[last])] {
            if outside {
                let slope = self.end_slopes(row)[usize::from(knot == last)];
                return (self.knots[knot] + (target - latent[knot]) / slope, 1.0 / slope);
            }
        }
        let cell = (1..last).take_while(|&k| latent[k] <= target).count();
        let piece = self.piece(row, cell);
        let t = piece.invert(target);
        (piece.left + piece.width * t, piece.width / piece.at(t).1)
    }

    fn piece(&self, row: usize, cell: usize) -> Piece<'_> {
        let order = self.steps.ncols() / (self.knots.len() - 1);
        Piece {
            left: self.knots[cell],
            width: self.knots[cell + 1] - self.knots[cell],
            start: self.latent[[row, cell]],
            end: self.latent[[row, cell + 1]],
            steps: self.steps.slice(s![row, cell * order..(cell + 1) * order]),
        }
    }

    /// `h'` at the two ends of the support, the slopes of the affine tails.
    fn end_slopes(&self, row: usize) -> [f64; 2] {
        let first = self.piece(row, 0);
        let last = self.piece(row, self.knots.len() - 2);
        [first.at(0.0).1 / first.width, last.at(1.0).1 / last.width]
    }

    /// The lower and the upper tail of a row's law.
    fn tails(&self, row: usize) -> [Tail; 2] {
        let slopes = self.end_slopes(row);
        [(-1.0, 0, slopes[0]), (1.0, self.knots.len() - 1, slopes[1])].map(|(side, knot, slope)| {
            // Outwards from the knot, `side·h` rises from here to infinity.
            let edge = side * self.latent[[row, knot]];
            let (mass, density) = normal_cdf_and_pdf(-edge);
            Tail {
                side,
                knot: self.knots[knot],
                slope,
                density,
                mass,
                distance: (density - edge * mass) / slope,
            }
        })
    }

    /// The quadrature every expectation under the rows' laws is taken with. An interval
    /// between knots has as many points as the row that needs most.
    pub fn predictive_quadrature(&self) -> CtnPredictiveQuadrature<'_> {
        let cells = self.knots.len() - 1;
        let counts: Vec<usize> = (0..cells)
            .into_par_iter()
            .map(|cell| {
                let needed = (0..self.nrows()).map(|row| self.piece(row, cell).gauss_points());
                needed.max().unwrap_or(0)
            })
            .collect();
        let mut rules = BTreeMap::new();
        let mut points = Vec::with_capacity(counts.iter().sum());
        for (cell, &count) in counts.iter().enumerate() {
            let (nodes, weights) = rules.entry(count).or_insert_with(|| gauss_legendre(count));
            points.extend(nodes.iter().zip(weights.iter()).map(|(&node, &weight)| Point {
                cell,
                t: 0.5 * (1.0 + node),
                weight: 0.5 * weight,
            }));
        }
        let nodes = points
            .iter()
            .map(|point| {
                let (left, right) = (self.knots[point.cell], self.knots[point.cell + 1]);
                // The sum can round past the interval.
                (left + (right - left) * point.t).min(right)
            })
            .collect();
        CtnPredictiveQuadrature { table: self, points, nodes }
    }
}

/// One affine tail of a row's law.
struct Tail {
    /// 1 above the support, −1 below it.
    side: f64,
    /// The end of the support the tail starts from.
    knot: f64,
    /// `h'` on the tail.
    slope: f64,
    /// `φ(h(knot))`.
    density: f64,
    /// The probability of the tail.
    mass: f64,
    /// `∫ |y − knot| dF(y)` over the tail.
    distance: f64,
}

/// One point of a Gauss–Legendre rule on an interval between knots.
struct Point {
    cell: usize,
    /// The position in the interval, from 0 to 1.
    t: f64,
    /// The weight; the weights of an interval sum to 1.
    weight: f64,
}

/// Integrals under the laws of a table's rows: one Gauss–Legendre rule per interval
/// between knots, shared by the rows, and closed forms on the tails.
///
/// # The number of points
///
/// On an interval every integrand is `q(t)·φ(h(t))` with a polynomial `q` of degree at
/// most `3p`: `y·dh/dt` for [`Self::mean`], and `v·h` with a variance `v` of degree `2p`
/// for [`Self::mean_correction`]. Such an integrand is entire. The rule with `n + 1`
/// points therefore errs by at most `(32/15)·M·ρ⁻²ⁿ/(ρ² − 1)` for every `ρ > 1`, with `M`
/// its largest modulus on the Bernstein ellipse of `ρ` (Trefethen, *Approximation Theory
/// and Approximation Practice*, Thm 19.3, halved because `t` runs over a unit interval).
///
/// Let `S = p·max r_j`, let `D` be the smallest `|h|` on the interval, and let
/// `α = (ρ + 1/ρ)/2` and `β = (ρ − 1/ρ)/2`. The ellipse has its foci at `t = 0` and
/// `t = 1` and the semi-axes `α/2` and `β/2`. On it
///
/// * `|q| ≤ ρ³ᵖ·max |q|`, the maximum over the interval (Bernstein and Walsh);
/// * `|t| + |1 − t| ≤ α`, hence `|dh/dt| ≤ S·αᵖ⁻¹`;
/// * every point is within `β/2` of the interval, so `h` is within `V = ½β·S·αᵖ⁻¹` of a
///   value it has there: `|Im h| ≤ V` and `|Re h| ≥ D − V`;
/// * `|φ(h)| = φ(0)·exp(½(Im h)² − ½(Re h)²) ≤ φ(D)·exp(G)` with
///   `G = ½(V² − max(0, D − V)² + D²)`.
///
/// `n` is the smallest for which the error is a rounding of the largest value the
/// integrand can have, `f64::EPSILON·max |q|·φ(D)`, at the best `ρ` of the ladder
/// `1 + 2ʲ`.
pub struct CtnPredictiveQuadrature<'a> {
    table: &'a CtnTransformTable,
    points: Vec<Point>,
    /// The responses at the points.
    nodes: Array1<f64>,
}

impl<'a> CtnPredictiveQuadrature<'a> {
    /// The table this quadrature integrates.
    pub fn table(&self) -> &'a CtnTransformTable {
        self.table
    }

    /// The responses at the points inside the support, the same for every row.
    pub fn nodes(&self) -> ArrayView1<'_, f64> {
        self.nodes.view()
    }

    /// `E[Y | x_row]`.
    pub fn mean(&self, row: usize) -> f64 {
        let inside: f64 = self
            .points
            .iter()
            .zip(&self.nodes)
            .map(|(point, y)| {
                let (h, rate) = self.table.piece(row, point.cell).at(point.t);
                point.weight * y * normal_pdf(h) * rate
            })
            .sum();
        let tails = self.table.tails(row);
        inside + tails.iter().map(|tail| tail.knot * tail.mass + tail.side * tail.distance).sum::<f64>()
    }

    /// How far `E[Y | x_row]` moves, to second order, when the transformation varies
    /// around the tabulated one with variance `v(y)`: `½∫ v·h·φ(h) dy` over the line.
    ///
    /// With `h + δ` in place of `h`, `E δ = 0` and `E δ² = v`, the distribution function
    /// is `E Φ(h + δ) = Φ(h) − ½v·h·φ(h) + …`, and a mean falls by the integral of what its
    /// distribution function gains.
    ///
    /// `variance` holds `v` at [`Self::nodes`]. On a tail `v` is quadratic in the response:
    /// `ends` holds `[v₀, v₁, v₂]` of `v = v₀ + 2v₁u + v₂u²`, `u = y − knot`, for the lower
    /// and the upper one.
    pub fn mean_correction(
        &self,
        row: usize,
        variance: ArrayView1<'_, f64>,
        ends: [[f64; 3]; 2],
    ) -> f64 {
        let inside: f64 = self
            .points
            .iter()
            .zip(variance)
            .map(|(point, v)| {
                let piece = self.table.piece(row, point.cell);
                let h = piece.at(point.t).0;
                0.5 * point.weight * piece.width * v * h * normal_pdf(h)
            })
            .sum();
        let tails = self.table.tails(row);
        let outside = tails.iter().zip(ends).map(|(tail, [v0, v1, v2])| {
            tail.side * 0.5 * v0 * tail.density / tail.slope
                + (v1 * tail.mass + tail.side * v2 * tail.distance) / (tail.slope * tail.slope)
        });
        inside + outside.sum::<f64>()
    }
}

/// A row's transformation between two neighbouring knots.
struct Piece<'a> {
    left: f64,
    width: f64,
    /// `h` at the two knots.
    start: f64,
    end: f64,
    /// The control steps, all positive.
    steps: ArrayView1<'a, f64>,
}

impl Piece<'_> {
    /// `(h, dh/dt)` at `left + width·t`, `0 ≤ t ≤ 1`. Both Bernstein sums have positive
    /// terms only, so they carry a few roundings of themselves.
    fn at(&self, t: f64) -> (f64, f64) {
        let order = self.steps.len() as f64;
        let (mut rise, mut rate, mut climbed) = (0.0_f64, 0.0_f64, 0.0_f64);
        // `C(p−1, j)·tʲ`.
        let mut weight = 1.0_f64;
        for (j, step) in self.steps.iter().enumerate() {
            let next = j as f64 + 1.0;
            climbed += step;
            rate = rate * (1.0 - t) + weight * step;
            rise = rise * (1.0 - t) + weight * t * order / next * climbed;
            weight *= t * (order - next) / next;
        }
        (self.start + rise, order * rate)
    }

    /// The `t` with `h = target`, for a target between the two ends: Newton's method
    /// inside a bracket.
    ///
    /// Each step moves one end of the bracket to `t`, and the next `t` lies strictly
    /// inside, so the loop ends.
    fn invert(&self, target: f64) -> f64 {
        let (mut low, mut high) = (0.0_f64, 1.0_f64);
        let mut t = (target - self.start) / (self.end - self.start);
        loop {
            let (value, rate) = self.at(t);
            if value > target {
                high = t;
            } else {
                low = t;
            }
            if high - low <= f64::EPSILON {
                return t;
            }
            let newton = t - (value - target) / rate;
            let next = if newton > low && newton < high { newton } else { 0.5 * (low + high) };
            if next == t {
                return t;
            }
            t = next;
        }
    }

    /// The number of Gauss–Legendre points derived on [`CtnPredictiveQuadrature`]. None
    /// where the density underflows on the whole interval.
    fn gauss_points(&self) -> usize {
        let nearest = if self.start <= 0.0 && self.end >= 0.0 {
            0.0
        } else {
            self.start.abs().min(self.end.abs())
        };
        if normal_pdf(nearest) == 0.0 {
            return 0;
        }
        let order = self.steps.len();
        let steepest = order as f64 * self.steps.iter().fold(0.0_f64, |most, &step| most.max(step));
        let rounding = (32.0 / 15.0_f64).ln() - f64::EPSILON.ln();
        // `n − 3p/2` at `ρ = 1 + 2^rung`.
        let beyond_exactness = |rung: i32| {
            let excess = 2.0_f64.powi(rung);
            let rho = 1.0 + excess;
            let square_excess = excess * (2.0 + excess);
            let major = 0.5 * (rho + rho.recip());
            let reach = 0.25 * square_excess / rho * steepest * major.powi(order as i32 - 1);
            let inner = (nearest - reach).max(0.0);
            let growth = 0.5 * (reach * reach - inner * inner + nearest * nearest);
            (rounding + growth - square_excess.ln()) / (2.0 * excess.ln_1p())
        };
        // Here `reach` is bounded whatever the steepness, so the search starts finite.
        let mut rung = -(steepest.ln_1p() / std::f64::consts::LN_2).ceil() as i32;
        let mut least = beyond_exactness(rung);
        for direction in [1, -1] {
            loop {
                let next = beyond_exactness(rung + direction);
                if !(next < least) {
                    break;
                }
                least = next;
                rung += direction;
            }
        }
        (1.5 * order as f64 + least).ceil() as usize + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Degree 3, intervals of 0.6, 0.5, 0.2 and 1.7.
    fn chart() -> CtnResponseChart {
        let mut knots = vec![-1.0; 5];
        knots.extend([-0.4, 0.1, 0.3]);
        knots.resize(13, 2.0);
        CtnResponseChart::new(Array1::from_vec(knots), 3, 0.0).expect("response chart")
    }

    fn table(chart: &CtnResponseChart, alpha: &[f64]) -> CtnTransformTable {
        let alpha = Array2::from_shape_fn((1, alpha.len()), |(_, k)| alpha[k]);
        CtnTransformTable::new(chart, &alpha, Array1::zeros(1).view()).expect("table")
    }

    const CURVED: [f64; 8] = [-1.3, 0.2, 0.9, 0.05, 0.4, 1.1, 0.0, 0.6];

    /// The coordinates of `(y − mean)/sd`, without the monotonicity floor.
    fn affine(chart: &CtnResponseChart, mean: f64, sd: f64) -> Vec<f64> {
        let (knots, order) = (chart.knots(), chart.degree() + 1);
        let mut alpha = vec![(knots[0] - mean) / sd];
        alpha.extend((1..chart.p_resp()).map(|k| (knots[k + order] - knots[k]) / order as f64 / sd));
        alpha
    }

    #[test]
    fn an_affine_transformation_is_a_normal_law() {
        let chart = chart();
        // The floor of `h` rises by 1e-8 over the support and moves it by up to 3e-7.
        for (mean, sd) in [(0.3, 1.0), (-0.9, 0.2), (0.15, 1.0e-3), (40.0, 7.0)] {
            let table = table(&chart, &affine(&chart, mean, sd));
            for z in [-8.0, -1.5, 0.0, 0.4, 8.0] {
                let (y, slope) = table.invert_with_slope(0, z);
                assert!((y - mean - sd * z).abs() < 1e-6 * sd, "N({mean}, {sd}²) at {z}: {y}");
                assert!((slope / sd - 1.0).abs() < 1e-7, "N({mean}, {sd}²) at {z}: {slope}");
            }
            let found = table.predictive_quadrature().mean(0);
            assert!((found - mean).abs() < 1e-6 * sd, "N({mean}, {sd}²): {found}");
        }
    }

    #[test]
    fn a_mean_agrees_with_its_high_precision_reference() {
        // From the Cox–de Boor definition of `h`, integrated in 40-digit arithmetic.
        let chart = chart();
        let table = table(&chart, &CURVED);
        let mean = table.predictive_quadrature().mean(0);
        assert!((mean - 0.052_034_117_782_274_66).abs() < 1e-15, "{mean:.17}");
    }

    #[test]
    fn a_rule_is_accurate_to_rounding_on_every_interval() {
        let chart = chart();
        let rows: [[f64; 8]; 5] = [
            CURVED,
            // A response with a gap, a steep start, a far tail and a narrow law.
            [-0.4, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
            [-3.0, 9.0, 0.1, 0.0, 0.1, 0.0, 0.0, 0.1],
            [4.0, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
            [-60.0, 20.0, 20.0, 10.0, 20.0, 20.0, 20.0, 20.0],
        ];
        for alpha in rows {
            let table = table(&chart, &alpha);
            for cell in 0..4 {
                let piece = table.piece(0, cell);
                let count = piece.gauss_points();
                // `q` of degree `3p`, largest at one end, at the other and in the middle.
                let factors: [fn(f64) -> f64; 3] =
                    [|t| t.powi(12), |t| (1.0 - t).powi(12), |t| (4.0 * t * (1.0 - t)).powi(6)];
                let integral = |count: usize, q: fn(f64) -> f64| -> f64 {
                    let (nodes, weights) = gauss_legendre(count);
                    let term = |(node, weight): (&f64, &f64)| {
                        let t = 0.5 * (1.0 + node);
                        0.5 * weight * q(t) * normal_pdf(piece.at(t).0)
                    };
                    nodes.iter().zip(&weights).map(term).sum()
                };
                for q in factors {
                    let gap = (integral(count, q) - integral(2 * count + 16, q)).abs();
                    assert!(gap < 1e-13, "{alpha:?}, interval {cell}, {count} points: {gap:e}");
                }
            }
        }
    }

    #[test]
    fn the_mean_correction_is_half_the_trace_of_the_covariance_with_the_means_hessian() {
        let chart = chart();
        let alpha = Array1::from_vec(vec![-1.3, 0.2, 0.9, 0.15, 0.4, 1.1, 0.1, 0.6]);
        let p = alpha.len();
        let covariance = Array2::from_shape_fn((p, p), |(i, j)| {
            0.01 * (i as f64 - j as f64).cos() + if i == j { 0.02 } else { 0.0 }
        });
        let table_at = |alpha: &Array1<f64>| table(&chart, alpha.as_slice().expect("contiguous"));
        let table = table_at(&alpha);
        let quadrature = table.predictive_quadrature();
        let nodes = chart.bases_at(quadrature.nodes()).expect("bases").0;
        let (value, slope) = chart.bases_at(ndarray::aview1(&[-1.0, 2.0])).expect("bases");
        let covary = |a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>| a.dot(&covariance.dot(&b));
        let variance: Array1<f64> = nodes.outer_iter().map(|a| covary(a, a)).collect();
        let end = |k: usize| {
            let (a, b) = (value.row(k), slope.row(k));
            [covary(a, a), covary(a, b), covary(b, b)]
        };
        let correction = quadrature.mean_correction(0, variance.view(), [end(0), end(1)]);
        // Central differences, extrapolated from two steps.
        let differences = |step: f64| -> f64 {
            let mean = |i: usize, by: f64, j: usize, and: f64| {
                let mut moved = alpha.clone();
                moved[i] += by;
                moved[j] += and;
                table_at(&moved).predictive_quadrature().mean(0)
            };
            let mut trace = 0.0;
            for ((i, j), &weight) in covariance.indexed_iter() {
                let second = mean(i, step, j, step) - mean(i, step, j, -step) - mean(i, -step, j, step)
                    + mean(i, -step, j, -step);
                trace += 0.5 * weight * second / (4.0 * step * step);
            }
            trace
        };
        let expected = (4.0 * differences(1e-3) - differences(2e-3)) / 3.0;
        assert!(expected.abs() > 1e-3, "the correction must matter: {expected:e}");
        assert!((correction / expected - 1.0).abs() < 1e-5, "{correction:e} for {expected:e}");
    }

    #[test]
    fn a_gap_in_the_response_holds_no_more_than_the_floors_probability() {
        // Degree 1: the slope of `h` is a chain of straight lines, zero from 1 to 3.
        let knots = Array1::from_vec(vec![0.0, 0.0, 0.0, 1.0, 3.0, 4.0, 4.0, 4.0]);
        let chart = CtnResponseChart::new(knots, 1, 0.0).expect("response chart");
        let table = table(&chart, &[-1.0, 1.0, 0.0, 0.0, 1.0]);
        let (below, above) = (table.invert(0, -1e-9), table.invert(0, 1e-9 + 1e-8));
        assert!((0.99..=1.0).contains(&below) && (3.0..=3.01).contains(&above), "{below}, {above}");
        // The law is symmetric about 2, but for the floor.
        let mean = table.predictive_quadrature().mean(0);
        assert!((mean - 2.0).abs() < 1e-7, "{mean}");
    }

    #[test]
    fn a_transformation_that_need_not_increase_is_refused() {
        let chart = chart();
        let refused = |alpha: Array2<f64>| {
            CtnTransformTable::new(&chart, &alpha, Array1::zeros(2).view()).expect_err("refused")
        };
        let mut alpha = Array2::from_shape_fn((2, 8), |(_, k)| CURVED[k]);
        alpha[[1, 4]] = -5.0;
        assert!(refused(alpha.clone()).contains("row 1 need not increase"));
        alpha[[1, 4]] = f64::NAN;
        assert!(refused(alpha).contains("row 1 is not finite"));
    }
}

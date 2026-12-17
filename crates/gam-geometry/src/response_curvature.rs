//! The curvature of the space that a cloud of responses lies in.
//!
//! The model of a response is `y = m + exp₀(v)`: `exp₀` is the exponential map at the origin of
//! the stereographic chart of curvature `κ`, and `v` is normal around zero with the variance
//! `σ²/w` in each of its `d` directions. With `q = ‖y − m‖²` and `T(u) = arctan(√u)/√u`, the
//! distance of `y` from the center is `2√q·T(κq)`. Minus the logarithm of the likelihood of the
//! `y`, with `σ` integrated out against `dσ/σ` and without a constant, is
//!
//! ```text
//! V(κ, m) = (nd/2)·ln Σ w q T(κq)² + Σ [ln(1 + κq) − (d − 1)·ln T(κq)],
//! ```
//!
//! where the second sum is the volume element of the chart and of the exponential map. It holds
//! the curvature in place: distances alone would shrink for as long as the sphere does.
//!
//! The center is unknown too, and is integrated out as REML integrates out a mean. Laplace's
//! value of the integral, which is exact at `κ = 0`, gives the criterion
//!
//! ```text
//! W(κ) = V(κ, m̂) + ½ ln det ½∂²V/∂m²,    m̂ the minimum of V(κ, ·).
//! ```
//!
//! `V` at `m̂` alone takes the center for known. Its intervals for wide clouds in hyperbolic
//! space miss the curvature, most of them from the same side.
//!
//! `W` grows like `(n/2)·ln κ`, so `κ` needs no upper bound. Below, the chart around `m` ends at
//! `κ = −1/max q`, and right at its end `V` can fall without bound, so the estimate is the minimum
//! next to `κ = 0`. Where the end is so near that the center may lie beyond it, the integral is no
//! longer Laplace's, and neither an estimate nor an end of an interval is taken from there.

use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_math::probability::chi_square_sf;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::curvature_estimand::{chi2_1_quantile, chi2_1_sf};

/// What [`estimate_curvature`] finds.
#[derive(Clone, Debug)]
pub struct CurvatureEstimate {
    /// Positive for a sphere, zero for flat space, negative for hyperbolic space, in one over the
    /// squared unit of the responses.
    pub curvature: f64,
    /// The likelihood-ratio interval. Its lower end is `−∞` when the responses do not bound the
    /// curvature from below.
    pub interval: (f64, f64),
    /// The likelihood-ratio test of zero curvature, on one degree of freedom.
    pub flatness_statistic: f64,
    pub flatness_p_value: f64,
    /// The point that the responses scatter around.
    pub center: Array1<f64>,
    /// The standard deviation of the distance from the center in each direction.
    pub spread: f64,
}

/// `T(u) = arctan(√u)/√u` and its first three derivatives; for `u < 0` it is `artanh(√−u)/√−u`.
fn arc_ratio(u: f64) -> [f64; 4] {
    if u.abs() < 0.05 {
        // The closed form divides by `u` three times. This is `Σ (−u)ᵏ/(2k + 1)`.
        return (0..16_i32).rev().fold([0.0; 4], |[value, first, second, third], k| {
            let coefficient = (1 - 2 * (k % 2)) as f64 / (2 * k + 1) as f64;
            [
                value * u + coefficient,
                first * u + value,
                second * u + 2.0 * first,
                third * u + 3.0 * second,
            ]
        });
    }
    let root = u.abs().sqrt();
    let value = if u > 0.0 { root.atan() } else { root.atanh() } / root;
    let first = (1.0 / (1.0 + u) - value) / (2.0 * u);
    let second = (-(1.0 + u).powi(-2) - 3.0 * first) / (2.0 * u);
    let third = (2.0 * (1.0 + u).powi(-3) - 5.0 * second) / (2.0 * u);
    [value, first, second, third]
}

/// `T(u)²` and `ln(1 + u) − across·ln T(u)`, each with its first three derivatives.
fn square_and_stretch(u: f64, across: f64) -> ([f64; 4], [f64; 4]) {
    let [t, first, second, third] = arc_ratio(u);
    let near = 1.0 / (1.0 + u);
    let [a, b, c] = [first / t, second / t, third / t];
    (
        [
            t * t,
            2.0 * t * first,
            2.0 * (first * first + t * second),
            2.0 * (3.0 * first * second + t * third),
        ],
        [
            u.ln_1p() - across * t.ln(),
            near - across * a,
            -near * near - across * (b - a * a),
            2.0 * near.powi(3) - across * (c - 3.0 * a * b + 2.0 * a.powi(3)),
        ],
    )
}

/// `V` at one curvature and one center.
struct Fit {
    kappa: f64,
    /// Measured from the mean of the responses.
    center: Array1<f64>,
    value: f64,
    /// Differences of `value` below this are rounding.
    noise: f64,
    /// `Σ w q T²`, a quarter of the weighted sum of the squared distances, and `−½` its gradient
    /// in the center.
    squares: f64,
    pull_of_squares: Array1<f64>,
    /// `−½ ∂V/∂m` and `½ ∂²V/∂m²`.
    pull: Array1<f64>,
    stiffness: Array2<f64>,
    /// The largest `q`.
    farthest: f64,
}

/// `W` at one curvature.
#[derive(Clone)]
struct Point {
    kappa: f64,
    center: Array1<f64>,
    value: f64,
    /// Differences of `value` below this are rounding.
    noise: f64,
    /// The derivative of `value`, and the second one of `V` at its best center.
    slope: f64,
    bend: f64,
    squares: f64,
    farthest: f64,
    /// The smallest over the responses: the square of the way of the center, straight away from the
    /// response, until its chart no longer holds it, over the variance of the center in that
    /// direction.
    room: f64,
}

impl Point {
    /// `kappa`, or the curvature halfway to the end of the chart if `kappa` is beyond that.
    fn toward(&self, kappa: f64) -> f64 {
        kappa.max(0.5 * (self.kappa - 1.0 / self.farthest))
    }
}

/// Where the search for a curvature between two others goes.
struct Bracket {
    low: f64,
    high: f64,
    /// The lengths of the last two steps, the older one first.
    steps: [f64; 2],
}

impl Bracket {
    fn new() -> Self {
        Self {
            low: f64::NEG_INFINITY,
            high: f64::INFINITY,
            steps: [f64::INFINITY; 2],
        }
    }

    fn is_closed(&self) -> bool {
        self.low > f64::NEG_INFINITY && self.high < f64::INFINITY
    }

    fn holds(&self, kappa: f64) -> bool {
        kappa > self.low && kappa < self.high
    }

    /// The step from `at` to `newton`, or to the middle if `newton` is not inside. Between two
    /// known ends a step may be at most half as long as the one before the last. `W` jumps where
    /// its best center does, and there Newton steps can go from side to side without end.
    fn next(&mut self, at: &Point, newton: f64) -> f64 {
        let longest = if self.is_closed() { 0.5 * self.steps[0] } else { f64::INFINITY };
        let next = at.toward(if self.holds(newton) && (newton - at.kappa).abs() <= longest {
            newton
        } else {
            0.5 * (self.low + self.high)
        });
        self.steps = [self.steps[1], (next - at.kappa).abs()];
        next
    }
}

struct Cloud {
    /// The responses, measured from their mean.
    points: Array2<f64>,
    /// Their weights, with mean one.
    weights: Array1<f64>,
    mean: Array1<f64>,
}

impl Cloud {
    fn new(values: ArrayView2<'_, f64>, weights: Option<ArrayView1<'_, f64>>) -> Result<Self, String> {
        if values.iter().any(|value| !value.is_finite()) {
            return Err("the responses must be finite numbers".to_string());
        }
        let shares = crate::normalize_weights(values.nrows(), weights)?;
        // A row of weight zero is a deleted row.
        let kept: Vec<usize> = (0..shares.len()).filter(|&row| shares[row] > 0.0).collect();
        let rows = kept.len() as f64;
        let weights = shares.select(Axis(0), &kept) * rows;
        let mut points = values.select(Axis(0), &kept);
        let mean = points.t().dot(&weights) / rows;
        points -= &mean;
        if points.iter().all(|&offset| offset == 0.0) {
            return Err("a curvature needs responses at more than one point".to_string());
        }
        Ok(Self {
            points,
            weights,
            mean,
        })
    }

    /// The value is not a number when the chart around `center` does not hold every response.
    fn at(&self, kappa: f64, center: Array1<f64>) -> Fit {
        let across = center.len() as f64 - 1.0;
        let half = 0.5 * self.points.len() as f64;
        let mut offset = center.clone();
        let (mut squares, mut volume) = (0.0, 0.0);
        let (mut volume_size, mut farthest) = (0.0, 0.0_f64);
        let mut pull_of_squares = Array1::<f64>::zeros(center.len());
        let mut pull_of_volume = pull_of_squares.clone();
        let mut stiffness_of_squares = Array2::<f64>::zeros((center.len(), center.len()));
        let mut stiffness_of_volume = stiffness_of_squares.clone();
        for (point, &weight) in self.points.outer_iter().zip(&self.weights) {
            offset.assign(&point);
            offset -= &center;
            let q = offset.dot(&offset);
            let u = kappa * q;
            let (square, stretch) = square_and_stretch(u, across);
            squares += weight * q * square[0];
            volume += stretch[0];
            volume_size += stretch[0].abs();
            farthest = farthest.max(q);
            // The first two derivatives of `w q T(κq)²` and of the volume in `q`.
            let growth = weight * (square[0] + u * square[1]);
            let growth_bend = weight * kappa * (2.0 * square[1] + u * square[2]);
            let (swell, swell_bend) = (kappa * stretch[1], kappa * kappa * stretch[2]);
            pull_of_squares.scaled_add(growth, &offset);
            pull_of_volume.scaled_add(swell, &offset);
            for ((row, column), entry) in stiffness_of_squares.indexed_iter_mut() {
                let across_both = 2.0 * offset[row] * offset[column];
                *entry += growth_bend * across_both;
                stiffness_of_volume[[row, column]] += swell_bend * across_both;
                if row == column {
                    *entry += growth;
                    stiffness_of_volume[[row, column]] += swell;
                }
            }
        }
        let log_squares = squares.ln();
        let share = half / squares;
        let mut stiffness = stiffness_of_squares * share + stiffness_of_volume;
        for ((row, column), entry) in stiffness.indexed_iter_mut() {
            *entry -= 2.0 * share / squares * pull_of_squares[row] * pull_of_squares[column];
        }
        Fit {
            kappa,
            center,
            value: half * log_squares + volume,
            noise: f64::EPSILON * (half * (1.0 + log_squares.abs()) + volume_size),
            pull: &pull_of_squares * share + pull_of_volume,
            squares,
            pull_of_squares,
            stiffness,
            farthest,
        }
    }

    /// `W` at `kappa`, from the best center there next to `near`, by Newton steps. Along a
    /// direction in which `V` bends down a step has the length for the opposite bend, and a step
    /// that does not lower `V`, or that leaves the chart, is halved.
    fn settle(&self, kappa: f64, near: &Array1<f64>) -> Result<Point, String> {
        let mut at = self.at(kappa, near.clone());
        loop {
            let (bends, axes) = at.stiffness.eigh(Side::Lower).map_err(|error| error.to_string())?;
            // A bend below this is rounding, and may be zero.
            let least = f64::EPSILON * bends.iter().fold(0.0, |most: f64, bend| most.max(bend.abs()));
            let along = axes.t().dot(&at.pull) / bends.mapv(|bend| bend.abs().max(least));
            let mut step = axes.dot(&along);
            let mut drop = at.pull.dot(&step);
            let better = loop {
                if !(drop > at.noise) {
                    let mut point = self.integrate(&at, &bends, &axes);
                    if bends.iter().any(|&bend| bend <= least) {
                        point.room = 0.0;
                    }
                    return Ok(point);
                }
                let moved = self.at(kappa, &at.center + &step);
                if moved.value < at.value {
                    break moved;
                }
                step *= 0.5;
                drop *= 0.5;
            };
            at = better;
        }
    }

    /// `W` from `V` at its best center, where `bends` and `axes` diagonalize the stiffness `K`.
    ///
    /// As `κ` moves, the best center moves by `K⁻¹ ∂(−½ ∂V/∂m)/∂κ`, and the slope of
    /// `½ ln det K` is `½ tr K⁻¹K′` with `K′` along both. A `drift` is a derivative of that kind.
    fn integrate(&self, fit: &Fit, bends: &Array1<f64>, axes: &Array2<f64>) -> Point {
        let kappa = fit.kappa;
        let across = fit.center.len() as f64 - 1.0;
        let share = 0.5 * self.points.len() as f64 / fit.squares;
        let mut offset = fit.center.clone();

        // The derivatives in `kappa` at a fixed center.
        let (mut squares_slope, mut squares_bend) = (0.0, 0.0);
        let (mut slope, mut bend) = (0.0, 0.0);
        let mut pull_slope = Array1::<f64>::zeros(offset.len());
        for (point, &weight) in self.points.outer_iter().zip(&self.weights) {
            offset.assign(&point);
            offset -= &fit.center;
            let q = offset.dot(&offset);
            let u = kappa * q;
            let (square, stretch) = square_and_stretch(u, across);
            squares_slope += weight * q * q * square[1];
            squares_bend += weight * q.powi(3) * square[2];
            slope += q * stretch[1];
            bend += q * q * stretch[2];
            pull_slope.scaled_add(
                share * weight * q * (2.0 * square[1] + u * square[2]) + stretch[1] + u * stretch[2],
                &offset,
            );
        }
        let relative = squares_slope / fit.squares;
        pull_slope.scaled_add(-share * relative, &fit.pull_of_squares);
        slope += share * squares_slope;
        bend += share * (squares_bend - squares_slope * relative);

        let flex = (axes / bends).dot(&axes.t());
        let drift = flex.dot(&pull_slope);
        bend -= 2.0 * pull_slope.dot(&drift);
        let squares_drift = squares_slope - 2.0 * fit.pull_of_squares.dot(&drift);
        let share_drift = -share * squares_drift / fit.squares;

        let flexed_drift = flex.dot(&drift);
        let flex_trace = flex.diag().sum();
        let mut pull_drift = Array1::<f64>::zeros(offset.len());
        let mut trace = 0.0;
        let mut room = f64::INFINITY;
        for (point, &weight) in self.points.outer_iter().zip(&self.weights) {
            offset.assign(&point);
            offset -= &fit.center;
            let q = offset.dot(&offset);
            let u = kappa * q;
            let (square, stretch) = square_and_stretch(u, across);
            let turn = q - 2.0 * kappa * offset.dot(&drift);
            let growth = weight * (square[0] + u * square[1]);
            let bent = weight * (2.0 * square[1] + u * square[2]);
            let bent_drift = weight * (3.0 * square[2] + u * square[3]) * turn;
            let force_drift = share_drift * growth
                + share * bent * turn
                + stretch[1]
                + kappa * stretch[2] * turn;
            let force_bend = kappa * (share * bent + kappa * stretch[2]);
            let force_bend_drift = kappa * share_drift * bent
                + share * (bent + kappa * bent_drift)
                + kappa * (2.0 * stretch[2] + kappa * stretch[3] * turn);
            let flexed = offset.dot(&flex.dot(&offset));
            trace += flex_trace * force_drift + 2.0 * force_bend_drift * flexed
                - 4.0 * force_bend * flexed_drift.dot(&offset);
            pull_drift.scaled_add(bent * turn, &offset);
            pull_drift.scaled_add(-growth, &drift);
            if kappa < 0.0 {
                // The variance of the center is `K⁻¹/2`. A response at the center gives no number,
                // which `min` passes over.
                let way = (-kappa).recip().sqrt() - q.sqrt();
                room = room.min(2.0 * q * way * way / flexed);
            }
        }
        let flexed_pull = flex.dot(&fit.pull_of_squares);
        trace += 4.0 * share / fit.squares
            * (squares_drift / fit.squares * fit.pull_of_squares.dot(&flexed_pull)
                - pull_drift.dot(&flexed_pull));

        Point {
            kappa,
            center: fit.center.clone(),
            value: fit.value + 0.5 * bends.iter().map(|bend| bend.ln()).sum::<f64>(),
            noise: fit.noise,
            slope: slope + 0.5 * trace,
            bend,
            squares: fit.squares,
            farthest: fit.farthest,
            room,
        }
    }

    /// The minimum of `W` next to `flat`, by Newton steps that stay between a curvature where `W`
    /// falls and one where it rises; or a point without `least_room`, if `W` still falls there.
    fn minimum(&self, flat: &Point, least_room: f64) -> Result<Point, String> {
        let mut bracket = Bracket::new();
        let mut at = flat.clone();
        while !(at.bend > 0.0 && 0.5 * at.slope * at.slope / at.bend <= at.noise) {
            if at.slope < 0.0 {
                bracket.low = at.kappa;
            } else {
                bracket.high = at.kappa;
            }
            if bracket.low == f64::NEG_INFINITY && at.room < least_room {
                break;
            }
            // Where `V` bends down this is on the wrong side of `at`, outside the bracket.
            let mut newton = at.kappa - at.slope / at.bend;
            if bracket.high == f64::INFINITY && !bracket.holds(newton) {
                newton = (2.0 * at.kappa).max(self.weights.len() as f64 / flat.squares);
            }
            let next = bracket.next(&at, newton);
            if !bracket.holds(next) {
                break;
            }
            at = self.settle(next, &at.center)?;
        }
        Ok(at)
    }

    /// Where `W` has risen by `rise` above its minimum `best`, above it for `side` 1 and below it
    /// for −1.
    fn end(&self, best: &Point, side: f64, rise: f64, least_room: f64) -> Result<f64, String> {
        let target = best.value + rise;
        let mut at = best.clone();
        let mut bracket = Bracket::new();
        let mut step = side / best.farthest;
        loop {
            let beyond = at.value + at.noise >= target;
            if !beyond && at.room < least_room {
                return Ok(f64::NEG_INFINITY);
            }
            if beyond == (side > 0.0) {
                bracket.high = at.kappa;
            } else {
                bracket.low = at.kappa;
            }
            let next = if bracket.is_closed() {
                bracket.next(&at, at.kappa + (target - at.value) / at.slope)
            } else {
                step *= 2.0;
                bracket.next(&at, at.kappa + 0.5 * step)
            };
            if (at.value - target).abs() <= at.noise || !bracket.holds(next) {
                return Ok(if bracket.is_closed() { at.kappa } else { side * f64::INFINITY });
            }
            at = self.settle(next, &at.center)?;
        }
    }
}

/// Estimate the curvature of the space that the rows of `values` lie in, from how they scatter
/// around one point. A row with a weight has its variance divided by it. `level` is the coverage
/// of the interval.
///
/// Moving all responses by the same vector does not change the estimate, and scaling them by `a`
/// divides it by `a²`.
///
/// Responses that reach around the sphere are refused: the model counts a response from the other
/// side of the far point as one from this side, and its estimate is then too small. So are
/// responses in hyperbolic space that reach so near the end of its chart that the region of the
/// center at `level` goes beyond it.
pub fn estimate_curvature(
    values: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    level: f64,
) -> Result<CurvatureEstimate, String> {
    if !(level > 0.0 && level < 1.0) {
        return Err(format!("the level of an interval lies between 0 and 1, not at {level}"));
    }
    let cloud = Cloud::new(values, weights)?;
    let least_room = chi2_1_quantile(level);
    let flat = cloud.settle(0.0, &Array1::zeros(cloud.mean.len()))?;
    let best = cloud.minimum(&flat, least_room)?;
    if best.room < least_room {
        return Err(format!(
            "these responses do not determine a curvature: at {:.4} they reach so near the end of \
             hyperbolic space that the place of their center is not known well enough. There may \
             be too few of them",
            best.kappa
        ));
    }

    let dimension = cloud.mean.len() as f64;
    let variance = 4.0 * best.squares / (cloud.points.len() as f64 - dimension);
    if best.kappa > 0.0 {
        let far = std::f64::consts::PI.powi(2) / (best.kappa * variance);
        let beyond: f64 =
            cloud.weights.iter().map(|weight| chi_square_sf(far * weight, dimension)).sum();
        if beyond > 1.0 {
            return Err(format!(
                "these responses reach around the sphere: about {beyond:.0} of them would lie \
                 beyond the point opposite their center, and their curvature cannot be estimated"
            ));
        }
    }

    let rise = 0.5 * least_room;
    let flatness_statistic = (2.0 * (flat.value - best.value)).max(0.0);
    Ok(CurvatureEstimate {
        curvature: best.kappa,
        interval: (
            cloud.end(&best, -1.0, rise, least_room)?,
            cloud.end(&best, 1.0, rise, least_room)?,
        ),
        flatness_statistic,
        flatness_p_value: chi2_1_sf(flatness_statistic),
        center: cloud.mean + &best.center,
        spread: variance.sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifold::RiemannianManifold;
    use crate::manifolds::constant_curvature::ConstantCurvature;
    use gam_linalg::utils::splitmix64;
    use gam_math::probability::standard_normal_quantile;
    use ndarray::{array, concatenate};

    /// `rows` draws around the origin of the space of curvature `kappa`; `scale` is half the
    /// standard deviation of the distance in each direction.
    fn draw(rows: usize, dimension: usize, kappa: f64, scale: f64, seed: u64) -> Array2<f64> {
        let space = ConstantCurvature::new(dimension, kappa);
        let origin = Array1::zeros(dimension);
        let mut state = seed;
        let mut normal = || {
            let share = ((splitmix64(&mut state) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64;
            standard_normal_quantile(share).expect("a share between 0 and 1")
        };
        let mut values = Array2::zeros((rows, dimension));
        for mut row in values.outer_iter_mut() {
            let tangent = Array1::from_shape_simple_fn(dimension, || scale * normal());
            row.assign(&space.exp_map(origin.view(), tangent.view()).expect("a point"));
        }
        values
    }

    fn directions(rows: usize, dimension: usize, seed: u64) -> Array2<f64> {
        let mut values = draw(rows, dimension, 0.0, 1.0, seed);
        for mut row in values.outer_iter_mut() {
            let length = row.dot(&row).sqrt();
            row /= length;
        }
        values
    }

    #[test]
    fn the_arc_ratio_and_its_derivatives() {
        assert_eq!(arc_ratio(0.0), [1.0, -1.0 / 3.0, 2.0 / 5.0, -6.0 / 7.0]);
        assert!((arc_ratio(1.0)[0] - std::f64::consts::FRAC_PI_4).abs() < 1.0e-15);
        assert!((arc_ratio(-0.25)[0] - 3.0_f64.ln()).abs() < 1.0e-15);
        // On both sides of the change from the series to the closed form too.
        for u in [-0.8, -0.0501, -0.0499, 0.01, 0.0499, 0.0501, 3.0, 400.0] {
            let step = 1.0e-5 * f64::max(1.0, u);
            let (below, at, above) = (arc_ratio(u - step), arc_ratio(u), arc_ratio(u + step));
            for order in 0..3 {
                let slope = (above[order] - below[order]) / (2.0 * step);
                let error = (slope - at[order + 1]).abs();
                assert!(error < 1.0e-7 * (1.0 + slope.abs()), "u = {u}, order {order}: {error:.1e}");
            }
        }
    }

    /// The density of a response is the normal density of its tangent vector over the stretch of
    /// the exponential map, times the volume element of the chart.
    #[test]
    fn the_criterion_is_the_likelihood_of_the_model() {
        let values = draw(40, 3, 0.8, 0.25, 11);
        let weights = Array1::from_shape_fn(40, |row| 0.5 + (row % 4) as f64);
        let cloud = Cloud::new(values.view(), Some(weights.view())).expect("a cloud");
        let direct = |kappa: f64| {
            let space = ConstantCurvature::new(3, kappa);
            let origin = Array1::zeros(3);
            let rows: Vec<(f64, f64, f64)> = cloud
                .points
                .outer_iter()
                .zip(&cloud.weights)
                .map(|(point, &weight)| {
                    let distance = space.distance(origin.view(), point).expect("a distance");
                    (distance, weight, point.dot(&point))
                })
                .collect();
            let variance = rows.iter().map(|(s, w, _)| w * s * s).sum::<f64>() / 120.0;
            rows.iter()
                .map(|&(s, w, q)| {
                    let turn = kappa.abs().sqrt() * s;
                    let stretch = if kappa > 0.0 { turn.sin() } else { turn.sinh() } / turn;
                    0.5 * w * s * s / variance + 1.5 * variance.ln() + 2.0 * stretch.ln()
                        - 3.0 * (2.0 / (1.0 + kappa * q)).ln()
                })
                .sum::<f64>()
        };
        let criterion = |kappa: f64| cloud.at(kappa, Array1::zeros(3)).value;
        for (a, b) in [(1.1, 0.3), (0.3, -0.15)] {
            let gap = (direct(a) - direct(b)) - (criterion(a) - criterion(b));
            assert!(gap.abs() < 1.0e-9, "from {b} to {a} the criterion is {gap:.1e} off");
        }
    }

    #[test]
    fn the_derivatives_of_the_criterion_match_its_differences() {
        let values = array![
            [0.36, -0.14],
            [-0.22, 0.32],
            [0.08, 0.42],
            [-0.3, -0.18],
            [0.18, -0.26],
            [0.41, 0.2]
        ];
        let weights = array![1.0, 2.0, 0.5, 1.0, 1.5, 0.7];
        let cloud = Cloud::new(values.view(), Some(weights.view())).expect("a cloud");
        let center = array![0.02, 0.07];
        let step = 1.0e-5;
        let near = |a: f64, b: f64, what: &str| {
            assert!((a - b).abs() < 1.0e-7 * (1.0 + b.abs()), "{what}: {a} and {b}");
        };
        for kappa in [-0.8, 0.0, 1.7] {
            let at = cloud.at(kappa, center.clone());
            for axis in 0..2 {
                let ends = [-step, step].map(|by| {
                    let mut moved = center.clone();
                    moved[axis] += by;
                    cloud.at(kappa, moved)
                });
                let slope = (ends[1].value - ends[0].value) / (2.0 * step);
                near(slope, -2.0 * at.pull[axis], "the pull");
                let bends = (&ends[0].pull - &ends[1].pull) / (2.0 * step);
                for (other, &bend) in bends.iter().enumerate() {
                    near(bend, at.stiffness[[axis, other]], "the stiffness");
                }
            }
            let settled = |kappa: f64| cloud.settle(kappa, &center).expect("a center");
            let slope = (settled(kappa + step).value - settled(kappa - step).value) / (2.0 * step);
            near(slope, settled(kappa).slope, "the slope with the center integrated out");
        }
    }

    /// With one coordinate a grid gives the integral over the center.
    #[test]
    fn the_criterion_integrates_the_center_out() {
        let values = Array2::from_shape_fn((40, 1), |(row, _)| {
            let share = (row as f64 + 0.5) / 40.0;
            (0.45 * standard_normal_quantile(share).expect("a share between 0 and 1")).tanh()
        });
        let weights = Array1::from_shape_fn(40, |row| (1 + row % 3) as f64);
        let cloud = Cloud::new(values.view(), Some(weights.view())).expect("a cloud");
        // The criterion, minus the logarithm of the integral, and the best value of `V`.
        let ways = |kappa: f64| {
            let point = cloud.settle(kappa, &Array1::zeros(1)).expect("a center");
            let best = cloud.at(kappa, point.center.clone());
            let deviation = (2.0 * best.stiffness[[0, 0]]).sqrt().recip();
            let step = deviation / 25.0;
            let integral: f64 = (-250..=250)
                .map(|at| cloud.at(kappa, &point.center + f64::from(at) * step).value)
                .filter(|value| value.is_finite())
                .map(|value| (best.value - value).exp() * step)
                .sum();
            [point.value, best.value - integral.ln(), best.value]
        };
        let flat = ways(0.0);
        for kappa in [-0.95, -0.4, 1.5] {
            let [criterion, integral, best] = ways(kappa);
            let gap = (criterion - flat[0]) - (integral - flat[1]);
            assert!(gap.abs() < 0.01, "at {kappa} the criterion is {gap:.4} off the integral");
            let gap = (best - flat[2]) - (integral - flat[1]);
            assert!(gap.abs() > 0.015, "at {kappa} the center would not matter: {gap:.4}");
        }
    }

    /// The standard deviation of the distance in each direction is 0.63 radii of curvature at
    /// curvature 2.5 and 1 at the scale 0.35 and curvature -2.
    #[test]
    fn the_intervals_hold_the_curvature() {
        for (dimension, kappa, scale) in
            [(3, -2.0, 0.35), (3, -2.0, 0.2), (3, 0.0, 0.2), (3, 2.5, 0.2), (1, 2.5, 0.2)]
        {
            let (mut held, mut curved) = (0, 0);
            for seed in 1..=20 {
                let values = draw(240, dimension, kappa, scale, seed);
                let fit = estimate_curvature(values.view(), None, 0.95).expect("an estimate");
                assert!(fit.interval.0 < fit.curvature && fit.curvature < fit.interval.1);
                held += usize::from(fit.interval.0 <= kappa && kappa <= fit.interval.1);
                curved += usize::from(fit.flatness_p_value < 0.05);
            }
            // Fewer than 16 of 20 have the probability 0.003 at a coverage of 95%.
            assert!(held >= 16, "{held} of 20 intervals hold {kappa} in {dimension} dimensions");
            if kappa == 0.0 {
                assert!(curved <= 4, "flat space is rejected {curved} times of 20");
            } else if dimension == 3 {
                assert!(curved >= 18, "flat space is rejected only {curved} times of 20");
            }
        }
    }

    /// At both minima the bend of `V` is negative, though `W` bends up. The numbers are those of
    /// a second implementation.
    #[test]
    fn a_small_cloud_has_an_interval_around_its_estimate() {
        let plane = array![
            [0.10, -0.14],
            [0.15, 0.01],
            [-0.48, 0.31],
            [-0.02, 0.16],
            [0.56, 0.08],
            [-0.29, -0.19],
            [0.31, -0.44]
        ];
        let line = array![[-0.3], [-0.07], [-0.07], [-0.06], [0.3], [0.03]];
        for (values, curvature, upper) in [(plane, -1.384829, 10.49991), (line, -1.506889, 352.5008)] {
            let fit = estimate_curvature(values.view(), None, 0.95).expect("an estimate");
            let near = |a: f64, b: f64| (a - b).abs() <= 1.0e-4 * b.abs();
            assert!(near(fit.curvature, curvature), "{fit:?}");
            assert_eq!(fit.interval.0, f64::NEG_INFINITY);
            assert!(near(fit.interval.1, upper), "{fit:?}");
        }
    }

    /// The slope changes twice as fast as the bend says, so a Newton step from either side of the
    /// jump lands just inside the other end.
    #[test]
    fn a_search_ends_where_the_slope_jumps() {
        let cloud = Cloud::new(array![[0.0], [0.01], [0.03]].view(), None).expect("a cloud");
        let mut at = cloud.settle(0.0, &Array1::zeros(1)).expect("a center");
        let (jump, inside) = (0.3, 1.0e-6);
        let mut bracket = Bracket {
            low: 0.0,
            high: 1.0,
            ..Bracket::new()
        };
        for steps in 0.. {
            assert!(steps < 120, "still between {} and {}", bracket.low, bracket.high);
            let newton = 1.0 - at.kappa + if at.kappa < jump { -inside } else { inside };
            let next = bracket.next(&at, newton);
            if !bracket.holds(next) {
                break;
            }
            at.kappa = next;
            *(if next < jump { &mut bracket.low } else { &mut bracket.high }) = next;
        }
        assert!((at.kappa - jump).abs() < 1.0e-15);
    }

    #[test]
    fn moving_and_scaling_the_responses_moves_the_estimate_with_them() {
        for values in [draw(200, 4, -1.0, 0.3, 3), draw(200, 2, 1.0, 0.35, 3)] {
            let fit = |values: Array2<f64>| {
                estimate_curvature(values.view(), None, 0.95).expect("an estimate")
            };
            let here = fit(values.clone());
            let moved = fit(&values + 10.0);
            let scaled = fit(&values * 3.0);
            let near = |a: f64, b: f64| (a - b).abs() <= 1.0e-6 * a.abs();
            for (other, area) in [(moved, 1.0), (scaled, 9.0)] {
                assert!(near(here.curvature, area * other.curvature), "{here:?} {other:?}");
                assert!(near(here.interval.0, area * other.interval.0), "{here:?} {other:?}");
                assert!(near(here.interval.1, area * other.interval.1), "{here:?} {other:?}");
                assert!(near(here.flatness_statistic, other.flatness_statistic));
            }
        }
    }

    #[test]
    fn only_the_ratios_of_the_weights_count_and_weight_zero_deletes_a_row() {
        let values = draw(120, 2, 0.8, 0.2, 5);
        let fit = |values: &Array2<f64>, weights: Array1<f64>| {
            estimate_curvature(values.view(), Some(weights.view()), 0.95)
                .expect("an estimate")
                .curvature
        };
        let plain = estimate_curvature(values.view(), None, 0.95).expect("an estimate").curvature;
        assert!((fit(&values, Array1::from_elem(120, 7.0)) - plain).abs() < 1.0e-6);
        let uneven = Array1::from_shape_fn(120, |row| 1.0 + 0.25 * (row % 4) as f64);
        assert!((fit(&values, uneven) - plain).abs() > 1.0e-3);
        let more = concatenate![Axis(0), values, array![[5.0, -3.0]]];
        let with_a_zero = Array1::from_shape_fn(121, |row| f64::from(row < 120));
        assert!((fit(&more, with_a_zero) - plain).abs() < 1.0e-6);
    }

    #[test]
    fn responses_that_do_not_determine_a_curvature_are_refused() {
        // The whole sphere, seen from its pole.
        let globe = directions(1000, 3, 9);
        let chart = Array2::from_shape_fn((1000, 2), |(row, axis)| {
            globe[[row, axis]] / (1.0 + globe[[row, 2]])
        });
        for (values, level, reason) in [
            (chart, 0.95, "reach around the sphere"),
            (array![[0.0, 0.0, 1.0], [1.0, 0.5, 0.0]], 0.95, "do not determine a curvature"),
            // At one distance from a point the responses say nothing about the distances,
            // wherever that point is (#2351).
            (directions(200, 4, 3), 0.95, "do not determine a curvature"),
            (directions(200, 4, 3) + 10.0, 0.95, "do not determine a curvature"),
            (array![[1.0, 2.0], [1.0, 2.0]], 0.95, "more than one point"),
            (Array2::zeros((0, 2)), 0.95, "more than one point"),
            (array![[1.0, 2.0], [f64::NAN, 2.0]], 0.95, "finite"),
            (array![[1.0, 2.0], [3.0, 2.0]], 1.0, "between 0 and 1"),
        ] {
            let error = estimate_curvature(values.view(), None, level).expect_err(reason);
            assert!(error.contains(reason), "{error}");
        }
    }
}

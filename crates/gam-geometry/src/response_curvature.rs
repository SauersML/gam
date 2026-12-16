//! The curvature of the space that a cloud of responses lies in.
//!
//! The model of a response is `y = m + exp₀(v)`: `exp₀` is the exponential map at the origin of
//! the stereographic chart of curvature `κ`, and `v` is normal around zero with the variance
//! `σ²/w` in each of its `d` directions. With `q = ‖y − m‖²` and `T(u) = arctan(√u)/√u`, the
//! distance of `y` from the center is `2√q·T(κq)`. Minus the log-likelihood of the `y`, with
//! `σ²` at its best value and without a constant, is
//!
//! ```text
//! V(κ, m) = (nd/2)·ln Σ w q T(κq)² + Σ [ln(1 + κq) − (d − 1)·ln T(κq)],
//! ```
//!
//! where the second sum is the volume element of the chart and of the exponential map. It holds
//! the curvature in place: distances alone would shrink for as long as the sphere does. `V` grows
//! like `(n/2)·ln κ`, so `κ` needs no upper bound. Below, the chart ends at `κ = −1/max q`, and
//! right at its end `V` can fall without bound, so the estimate is the minimum next to `κ = 0`.
//!
//! The center minimizes `V` too; at `κ = 0` it is the mean of the responses. Elsewhere the mean
//! will not do. On a sphere a response near the far point can drag it anywhere. In a wide cloud
//! in hyperbolic space the responses crowd at the end of the chart, and the chart around a mean
//! that is a little off does not hold them all at the true curvature, however many there are.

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
    /// The profile-likelihood interval. Its lower end is `−∞` when the responses do not bound the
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

/// `T(u) = arctan(√u)/√u` and its first two derivatives; for `u < 0` it is `artanh(√−u)/√−u`.
fn arc_ratio(u: f64) -> [f64; 3] {
    if u.abs() < 0.05 {
        // The closed form divides by `u` twice. This is `Σ (−u)ᵏ/(2k + 1)`.
        return (0..14_i32).rev().fold([0.0; 3], |[value, first, second], k| {
            let coefficient = (1 - 2 * (k % 2)) as f64 / (2 * k + 1) as f64;
            [value * u + coefficient, first * u + value, second * u + 2.0 * first]
        });
    }
    let root = u.abs().sqrt();
    let value = if u > 0.0 { root.atan() } else { root.atanh() } / root;
    let first = (1.0 / (1.0 + u) - value) / (2.0 * u);
    let second = (-(1.0 + u).powi(-2) - 3.0 * first) / (2.0 * u);
    [value, first, second]
}

/// `V` at one curvature and one center.
#[derive(Clone)]
struct Point {
    kappa: f64,
    /// Measured from the mean of the responses.
    center: Array1<f64>,
    value: f64,
    /// Differences of `value` below this are rounding.
    noise: f64,
    /// The first two derivatives of `value` in `kappa`.
    slope: f64,
    bend: f64,
    /// `−½ ∂V/∂m` and `½ ∂²V/∂m²`.
    pull: Array1<f64>,
    stiffness: Array2<f64>,
    /// `Σ w q T²`: a quarter of the weighted sum of the squared distances.
    squares: f64,
    /// The largest `q`.
    farthest: f64,
}

impl Point {
    /// `kappa`, or the curvature halfway to the end of the chart if `kappa` is beyond that.
    fn toward(&self, kappa: f64) -> f64 {
        kappa.max(0.5 * (self.kappa - 1.0 / self.farthest))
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
    fn at(&self, kappa: f64, center: Array1<f64>) -> Point {
        let across = center.len() as f64 - 1.0;
        let half = 0.5 * self.points.len() as f64;
        let mut offset = center.clone();
        // Each with its first two derivatives in `kappa`.
        let (mut squares, mut volume) = ([0.0; 3], [0.0; 3]);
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
            let [t, t_first, t_second] = arc_ratio(u);
            let square = [
                t * t,
                2.0 * t * t_first,
                2.0 * (t_first * t_first + t * t_second),
            ];
            let relative = t_first / t;
            let stretch = [
                u.ln_1p() - across * t.ln(),
                1.0 / (1.0 + u) - across * relative,
                -(1.0 + u).powi(-2) - across * (t_second / t - relative * relative),
            ];
            let mut power = 1.0;
            for order in 0..3 {
                squares[order] += weight * q * power * square[order];
                volume[order] += power * stretch[order];
                power *= q;
            }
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
        let relative = squares[1] / squares[0];
        let log_squares = squares[0].ln();
        let share = half / squares[0];
        let mut stiffness = stiffness_of_squares * share + stiffness_of_volume;
        for ((row, column), entry) in stiffness.indexed_iter_mut() {
            *entry -= 2.0 * share / squares[0] * pull_of_squares[row] * pull_of_squares[column];
        }
        Point {
            kappa,
            center,
            value: half * log_squares + volume[0],
            noise: f64::EPSILON * (half * (1.0 + log_squares.abs()) + volume_size),
            slope: half * relative + volume[1],
            bend: half * (squares[2] / squares[0] - relative * relative) + volume[2],
            pull: pull_of_squares * share + pull_of_volume,
            stiffness,
            squares: squares[0],
            farthest,
        }
    }

    /// The best center at `kappa` next to the one of `near`, by Newton steps. Along a direction in
    /// which `V` bends down a step has the length for the opposite bend, and a step that does not
    /// lower `V`, or that leaves the chart, is halved.
    fn settle(&self, kappa: f64, near: &Point) -> Result<Point, String> {
        let mut at = self.at(kappa, near.center.clone());
        loop {
            let (bends, axes) = at.stiffness.eigh(Side::Lower).map_err(|error| error.to_string())?;
            // A bend below this is rounding, and may be zero.
            let least = f64::EPSILON * bends.iter().fold(0.0, |most: f64, bend| most.max(bend.abs()));
            let along = axes.t().dot(&at.pull) / bends.mapv(|bend| bend.abs().max(least));
            let mut step = axes.dot(&along);
            let mut drop = at.pull.dot(&step);
            let better = loop {
                if !(drop > at.noise) {
                    return Ok(at);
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

    /// The minimum of `V`, by Newton steps that stay between a curvature where `V` falls and one
    /// where it rises.
    fn minimum(&self, flat: &Point) -> Result<Point, String> {
        let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut at = flat.clone();
        while !(at.bend > 0.0 && 0.5 * at.slope * at.slope / at.bend <= at.noise) {
            if at.slope < 0.0 {
                low = at.kappa;
            } else {
                high = at.kappa;
            }
            let newton = at.kappa - at.slope / at.bend;
            let next = if at.bend > 0.0 && newton > low && newton < high {
                newton
            } else if high == f64::INFINITY {
                (2.0 * at.kappa).max(self.weights.len() as f64 / flat.squares)
            } else {
                0.5 * (low + high)
            };
            let next = at.toward(next);
            if !(next > low && next < high) {
                return Err(
                    "these responses do not determine a curvature: the more negative it is, the \
                     better it fits them. There may be too few of them"
                        .to_string(),
                );
            }
            at = self.settle(next, &at)?;
        }
        Ok(at)
    }

    /// Where `V` has risen by `rise` above its minimum `best`, on the side that `step` points to.
    fn end(&self, best: &Point, mut step: f64, rise: f64) -> Result<f64, String> {
        let target = best.value + rise;
        let mut at = best.clone();
        let (mut within, mut beyond) = (best.kappa, None);
        loop {
            if at.value + at.noise >= target {
                beyond = Some(at.kappa);
            } else {
                within = at.kappa;
            }
            let next = if let Some(beyond) = beyond {
                let newton = at.kappa + (target - at.value) / at.slope;
                if newton > within.min(beyond) && newton < within.max(beyond) {
                    newton
                } else {
                    0.5 * (within + beyond)
                }
            } else {
                step *= 2.0;
                at.kappa + 0.5 * step
            };
            let next = at.toward(next);
            if (at.value - target).abs() <= at.noise || next == within || Some(next) == beyond {
                return Ok(if beyond.is_some() { at.kappa } else { step.signum() * f64::INFINITY });
            }
            at = self.settle(next, &at)?;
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
/// side of the far point as one from this side, and its estimate is then too small.
pub fn estimate_curvature(
    values: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    level: f64,
) -> Result<CurvatureEstimate, String> {
    if !(level > 0.0 && level < 1.0) {
        return Err(format!("the level of an interval lies between 0 and 1, not at {level}"));
    }
    let cloud = Cloud::new(values, weights)?;
    let flat = cloud.at(0.0, Array1::zeros(cloud.mean.len()));
    let best = cloud.minimum(&flat)?;

    let dimension = cloud.mean.len() as f64;
    let variance = 4.0 * best.squares / cloud.points.len() as f64;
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

    let rise = 0.5 * chi2_1_quantile(level);
    let step = (2.0 * rise / best.bend).sqrt();
    let flatness_statistic = (2.0 * (flat.value - best.value)).max(0.0);
    Ok(CurvatureEstimate {
        curvature: best.kappa,
        interval: (cloud.end(&best, -step, rise)?, cloud.end(&best, step, rise)?),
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
        assert_eq!(arc_ratio(0.0), [1.0, -1.0 / 3.0, 2.0 / 5.0]);
        assert!((arc_ratio(1.0)[0] - std::f64::consts::FRAC_PI_4).abs() < 1.0e-15);
        assert!((arc_ratio(-0.25)[0] - 3.0_f64.ln()).abs() < 1.0e-15);
        // On both sides of the change from the series to the closed form too.
        for u in [-0.8, -0.0501, -0.0499, 0.01, 0.0499, 0.0501, 3.0, 400.0] {
            let step = 1.0e-5 * f64::max(1.0, u);
            let (below, at, above) = (arc_ratio(u - step), arc_ratio(u), arc_ratio(u + step));
            for order in 0..2 {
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
        for (a, b) in [(1.1, 0.3), (0.3, -0.4)] {
            let gap = (direct(a) - direct(b)) - (criterion(a) - criterion(b));
            assert!(gap.abs() < 1.0e-9, "from {b} to {a} the criterion is {gap:.1e} off");
        }
    }

    #[test]
    fn the_derivatives_of_the_criterion_match_its_differences() {
        let values = array![[0.36, -0.14], [-0.22, 0.32], [0.08, 0.42], [-0.3, -0.18], [0.18, -0.26]];
        let weights = array![1.0, 2.0, 0.5, 1.0, 1.5];
        let cloud = Cloud::new(values.view(), Some(weights.view())).expect("a cloud");
        let center = array![0.02, 0.07];
        let step = 1.0e-5;
        for kappa in [-0.8, 0.0, 1.7] {
            let at = cloud.at(kappa, center.clone());
            let ends = [-step, step].map(|by| cloud.at(kappa + by, center.clone()));
            let slope = (ends[1].value - ends[0].value) / (2.0 * step);
            let bend = (ends[1].slope - ends[0].slope) / (2.0 * step);
            assert!((slope - at.slope).abs() < 1.0e-8, "slope at {kappa}: {slope} {}", at.slope);
            assert!((bend - at.bend).abs() < 1.0e-8, "bend at {kappa}: {bend} {}", at.bend);
            for axis in 0..2 {
                let ends = [-step, step].map(|by| {
                    let mut moved = center.clone();
                    moved[axis] += by;
                    cloud.at(kappa, moved)
                });
                let slope = (ends[1].value - ends[0].value) / (2.0 * step);
                let error = (slope + 2.0 * at.pull[axis]).abs();
                assert!(error < 1.0e-8, "axis {axis} at {kappa}: {error:.1e}");
                let bends = (&ends[0].pull - &ends[1].pull) / (2.0 * step);
                for (other, bend) in bends.iter().enumerate() {
                    let error = (bend - at.stiffness[[axis, other]]).abs();
                    assert!(error < 1.0e-8, "axes {axis} and {other} at {kappa}: {error:.1e}");
                }
            }
        }
    }

    /// At curvature 2.5 the angles from the center have a standard deviation of 0.63. An upper
    /// bound on the curvature from distances in flat space, and the mean as center, gave 1.06
    /// here, and one interval of twenty held the truth. The scale 0.7 at curvature -2 is a wide
    /// cloud, where no interval around the mean held it.
    #[test]
    fn the_intervals_hold_the_curvature() {
        for (dimension, kappa, scale) in
            [(3, -2.0, 0.7), (3, -2.0, 0.2), (3, 0.0, 0.2), (3, 2.5, 0.2), (1, 2.5, 0.2)]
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

    #[test]
    fn moving_and_scaling_the_responses_moves_the_estimate_with_them() {
        for values in [directions(200, 4, 3), draw(200, 2, 1.0, 0.35, 3)] {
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
        let values = draw(120, 2, 0.8, 0.3, 5);
        let fit = |values: &Array2<f64>, weights: Array1<f64>| {
            estimate_curvature(values.view(), Some(weights.view()), 0.95)
                .expect("an estimate")
                .curvature
        };
        let plain = estimate_curvature(values.view(), None, 0.95).expect("an estimate").curvature;
        assert!((fit(&values, Array1::from_elem(120, 7.0)) - plain).abs() < 1.0e-6);
        let uneven = Array1::from_shape_fn(120, |row| 0.5 + (row % 4) as f64);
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

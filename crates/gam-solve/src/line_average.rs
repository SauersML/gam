//! The average of a fit over one coordinate that a single best value would misrepresent: a line
//! through several inner solutions, or a smoothing parameter that runs to its limit.
//!
//! At a place `x` of the line a fit has a cost `V(x)`, minus the log of its density per unit of
//! `x`, and coefficients with mean `b(x)` and variance `C(x)`. Weighted by `e^{−V}`, the average is
//!
//! `T = −ln ∫ e^{−V} dx`, the mean `E[b]` and the variance `E[C] + Var(b)`.
//!
//! # Integration
//! [`Line`] writes the line as `x(t)` with `t` on all of ℝ and a density that dies out at both
//! ends. There a sum over equal steps converges faster than any power of the step for smooth `V`.
//! The steps are halved, and every earlier point kept, until three errors are below the stated
//! resolution: of `T`, of each mean in standard deviations, and of each variance relative to itself.
//! Each is read from the sum over every second point. The error of `T` also covers a jump in the
//! slope of `V`, which that comparison misses when the jump lies midway between two points.
//!
//! Two things are not seen: a valley of `V` much narrower than the step and between two points, and
//! a part of the density behind a ridge so high that two points in a row on it add nothing. The
//! caller names the places it knows of, and the sum covers them.

use ndarray::{Array1, Array2};
use std::collections::BTreeMap;

/// How many times stiffer than the data a hold is that keeps a fit at a place of its line. The
/// likelihood curves by at most about the number of events in the log of what is held, so at a
/// hundred times that the held quantity is normal to a hundredth of its own width and stays within a
/// hundredth of its place. The value itself cancels out of the average.
pub const HOLD_OVER_DATA: f64 = 100.0;

/// The line and the length on which the fit changes along it. The length and the centre decide how
/// many points are needed, not what the average is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Line {
    /// All of ℝ, as `x = centre + scale·t`. The sum covers `reach` whatever the density does there.
    Whole {
        centre: f64,
        scale: f64,
        reach: [f64; 2],
    },
    /// All of ℝ through two `places` in ascending order, around which the density is about as wide
    /// as `widths`: `Σ_k asinh((x − x_k)/(8w_k)) = 3t/32`. At a place, equal steps are three
    /// quarters of its width, where a sum over a normal density is good to 1e-15 and that over every
    /// second point to 1e-3. Away from both they grow with the distance, so places of very different
    /// widths, or widths stated too small, cost points only by the logarithm of the factor. The sum
    /// covers both places.
    Between { places: [f64; 2], widths: [f64; 2] },
    /// `[0, ∞)`, as `x = scale·exp(t − e^{−t})`. The density may have any slope at 0.
    Half { scale: f64 },
}

impl Line {
    /// The place at `t`, and `ln dx/dt` there.
    fn place(self, t: f64) -> (f64, f64) {
        match self {
            Self::Whole { centre, scale, .. } => (centre + scale * t, scale.ln()),
            Self::Between { places: [first, second], widths } => {
                let [near, far] = widths.map(|width| 8.0 * width);
                // With `u = e^α` for the first of the two terms `α`, and `s = 3t/32` their sum:
                // `(a + b·e^{−s})u² − 2(x₂ − x₁)u − (a + b·e^{s}) = 0`.
                let along = (0.09375 * t).exp();
                let (apart, left) = (second - first, near + far / along);
                let u = (apart + (apart * apart + left * (near + far * along)).sqrt()) / left;
                let away = 0.5 * near * (u - u.recip());
                let density = near.hypot(away).recip() + far.hypot(away - apart).recip();
                (first + away, (0.09375 / density).ln())
            }
            Self::Half { scale } => {
                let decay = (-t).exp();
                (scale * (t - decay).exp(), scale.ln() + t - decay + decay.ln_1p())
            }
        }
    }

    /// Whether a walk towards `side` still has places to cover at `place`.
    fn must_pass(self, place: f64, side: i64) -> bool {
        match self {
            Self::Whole { reach, .. } if side > 0 => place <= reach[1],
            Self::Whole { reach, .. } => place >= reach[0],
            Self::Between { places, .. } if side > 0 => place <= places[1],
            Self::Between { places, .. } => place >= places[0],
            Self::Half { .. } => false,
        }
    }
}

/// The fit at one place. `mean` and `variance` are empty where only `T` is wanted.
#[derive(Clone, Debug)]
pub struct LinePoint<P> {
    pub cost: f64,
    pub mean: Array1<f64>,
    pub variance: Array1<f64>,
    /// Whatever the caller needs from this fit once the weights are known.
    pub carried: P,
}

/// A place with its share of the average. The shares add up to one.
#[derive(Clone, Debug)]
pub struct LineNode<P> {
    pub place: f64,
    pub weight: f64,
    pub point: LinePoint<P>,
}

#[derive(Clone, Debug)]
pub struct LineAverage<P> {
    pub cost: f64,
    pub mean: Array1<f64>,
    pub variance: Array1<f64>,
    pub nodes: Vec<LineNode<P>>,
}

impl<P> LineAverage<P> {
    /// `R`, one column a node, with `R·Rᵀ` the covariance of the means between the nodes. The
    /// covariance of the coefficients is that plus the weighted sum of the nodes' own.
    pub fn root_of_the_means(&self) -> Array2<f64> {
        let mut root = Array2::zeros((self.mean.len(), self.nodes.len()));
        for (mut column, node) in root.columns_mut().into_iter().zip(&self.nodes) {
            column.assign(&((&node.point.mean - &self.mean) * node.weight.sqrt()));
        }
        root
    }
}

/// Why a line has no average.
#[derive(Clone, Debug, PartialEq)]
pub enum LineError<E> {
    /// The fit at one place failed.
    Point(E),
    /// The fit at `at` is not finite or has another number of coefficients than the others, or the
    /// density has not died out where places stop being finite.
    Unusable { at: f64 },
    /// Two halvings of the step did not lower the largest error, now `error`, or no smaller step
    /// exists.
    Unresolved { error: f64 },
}

impl<E: std::fmt::Display> std::fmt::Display for LineError<E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Point(error) => write!(formatter, "a fit on the line failed: {error}"),
            Self::Unusable { at } => write!(formatter, "the fit at {at} on the line cannot be averaged"),
            Self::Unresolved { error } => {
                write!(formatter, "the average over the line keeps an error of {error:.1e} with smaller steps")
            }
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for LineError<E> {}

struct Priced<P> {
    place: f64,
    /// The log density per unit of `t`.
    height: f64,
    point: LinePoint<P>,
}

struct Sums {
    log_integral: f64,
    weights: Vec<f64>,
    mean: Array1<f64>,
    variance: Array1<f64>,
}

impl Sums {
    fn over<'a, P: 'a>(points: impl Iterator<Item = &'a Priced<P>> + Clone, step: f64) -> Self {
        let top = points.clone().map(|priced| priced.height).fold(f64::NEG_INFINITY, f64::max);
        let mut weights: Vec<f64> = points.clone().map(|priced| (priced.height - top).exp()).collect();
        let total: f64 = weights.iter().sum();
        weights.iter_mut().for_each(|weight| *weight /= total);
        let coefficients = points.clone().next().map_or(0, |priced| priced.point.mean.len());
        let mut mean = Array1::zeros(coefficients);
        for (priced, &weight) in points.clone().zip(&weights) {
            mean.scaled_add(weight, &priced.point.mean);
        }
        let mut variance = Array1::zeros(coefficients);
        for (priced, &weight) in points.zip(&weights) {
            variance.scaled_add(weight, &second_moment(&priced.point, &mean));
        }
        Self {
            log_integral: top + (total * step).ln(),
            weights,
            mean,
            variance,
        }
    }

    /// The largest of `parts` relative to the variance of its coefficient.
    fn largest_share(&self, parts: &Array1<f64>) -> f64 {
        parts
            .iter()
            .zip(&self.variance)
            .filter(|&(_, &variance)| variance > 0.0)
            .map(|(part, variance)| part / variance)
            .fold(0.0, f64::max)
    }
}

/// What each point adds to the integral or to a variance, relative to it, whichever is more.
fn shares<P>(points: &BTreeMap<i64, Priced<P>>, step: f64) -> Vec<f64> {
    let sums = Sums::over(points.values(), step);
    points
        .values()
        .zip(&sums.weights)
        .map(|(priced, weight)| weight * sums.largest_share(&second_moment(&priced.point, &sums.mean)).max(1.0))
        .collect()
}

/// The second moment of a point's coefficients about `mean`.
fn second_moment<P>(point: &LinePoint<P>, mean: &Array1<f64>) -> Array1<f64> {
    let away = &point.mean - mean;
    &point.variance + &(&away * &away)
}

/// The largest error in the log integral that a jump in the slope of `V` causes. The two second
/// differences next to a jump add up to its size times the step, wherever between the points it
/// lies; the two outer ones take out the smooth curvature. The sum is then off by at most a twelfth
/// of that, times the weight there.
fn kink_error(heights: &[f64], weights: &[f64]) -> f64 {
    let bends: Vec<f64> = heights.windows(3).map(|h| h[0] - 2.0 * h[1] + h[2]).collect();
    bends
        .windows(4)
        .zip(weights.windows(2).skip(2))
        .map(|(bend, weight)| (bend[1] + bend[2] - bend[0] - bend[3]).abs() / 12.0 * weight[0].max(weight[1]))
        .fold(0.0, f64::max)
}

/// The average over `line` with errors below `resolution`. `price` fits at a place and is given the
/// neighbouring fit to start from; every place is asked for once.
pub fn average_over_line<P, E>(
    line: Line,
    resolution: f64,
    mut price: impl FnMut(f64, Option<&LinePoint<P>>) -> Result<LinePoint<P>, E>,
) -> Result<LineAverage<P>, LineError<E>> {
    let negligible = resolution * resolution;
    let mut points: BTreeMap<i64, Priced<P>> = BTreeMap::new();
    let mut step = 1.0;
    let mut earlier = [f64::INFINITY; 2];
    loop {
        // Out from the middle to both sides, until two points in a row add nothing at the square of
        // the resolution, but past every place to cover and every earlier point that counts.
        let counting: Vec<i64> = points
            .keys()
            .zip(shares(&points, step))
            .filter(|&(_, share)| share >= negligible)
            .map(|(&at, _)| at)
            .collect();
        let mut ends = [counting.last(), counting.first()].map(|end| end.copied().unwrap_or(0));
        for (end, side) in ends.iter_mut().zip([1_i64, -1]) {
            let (mut at, mut light) = (side.min(0), 0);
            while light < 2 || at * side <= *end * side {
                let (place, stretch) = line.place(at as f64 * step);
                if !points.contains_key(&at) {
                    if !place.is_finite() {
                        return Err(LineError::Unusable { at: place });
                    }
                    let point = price(place, points.get(&(at - side)).map(|next| &next.point))
                        .map_err(LineError::Point)?;
                    let coefficients = points
                        .values()
                        .next()
                        .map_or(point.mean.len(), |first| first.point.mean.len());
                    if !(point.cost.is_finite()
                        && point.mean.len() == coefficients
                        && point.variance.len() == coefficients
                        && point.mean.iter().chain(&point.variance).all(|value| value.is_finite()))
                    {
                        return Err(LineError::Unusable { at: place });
                    }
                    let height = stretch - point.cost;
                    points.insert(at, Priced { place, height, point });
                }
                // Two light places in a row end the walk, so before the last two up to `end` nothing
                // has to be weighed.
                let may_stop = at * side + 1 >= *end * side && !line.must_pass(place, side);
                let is_light = || shares(&points, step)[points.range(..at).count()] < negligible;
                light = if may_stop && is_light() { light + 1 } else { 0 };
                at += side;
            }
            *end = at - side;
        }

        let range = ends[1]..=ends[0];
        let summed = points.range(range.clone());
        let sums = Sums::over(summed.clone().map(|(_, priced)| priced), step);
        let every_second = summed.clone().filter(|(at, _)| **at % 2 == 0).map(|(_, priced)| priced);
        let coarse = Sums::over(every_second, 2.0 * step);
        let heights: Vec<f64> = summed.map(|(_, priced)| priced.height).collect();
        let cost_error = (sums.log_integral - coarse.log_integral)
            .abs()
            .max(kink_error(&heights, &sums.weights));
        // The largest error of a mean in standard deviations of its coefficient, and the largest of
        // a variance relative to it.
        let shift = &sums.mean - &coarse.mean;
        let mean_error = sums.largest_share(&(&shift * &shift)).sqrt();
        let variance_error = sums.largest_share(&(&sums.variance - &coarse.variance).mapv(f64::abs));
        let worst = cost_error.max(mean_error).max(variance_error);
        if worst <= resolution {
            return Ok(LineAverage {
                cost: -sums.log_integral,
                mean: sums.mean,
                variance: sums.variance,
                nodes: points
                    .into_iter()
                    .filter(|(at, _)| range.contains(at))
                    .zip(sums.weights)
                    .map(|((_, priced), weight)| LineNode {
                        place: priced.place,
                        weight,
                        point: priced.point,
                    })
                    .collect(),
            });
        }
        // While one point holds most of the weight, the steps are still too long for the density,
        // and the errors say nothing yet about how fast they fall.
        let spread_out = sums.weights.iter().all(|weight| *weight < 0.5);
        let smallest_step = line.place(0.5 * step).0 == line.place(0.0).0;
        if smallest_step || (spread_out && worst >= earlier[0]) {
            return Err(LineError::Unresolved { error: worst });
        }
        if spread_out {
            earlier = [earlier[1], worst];
        }
        points = points.into_iter().map(|(at, priced)| (2 * at, priced)).collect();
        step *= 0.5;
    }
}

#[cfg(test)]
#[path = "line_average_tests.rs"]
mod line_average_tests;

//! The average of a fit over one coordinate that a single best value would misrepresent: a line
//! through several inner solutions, or a smoothing parameter that runs to its limit.
//!
//! At a place `x` of the line a fit has a cost `V(x)`, minus the log of its density per unit of
//! `x`, and coefficients with mean `b(x)` and variance `C(x)`. Weighted by `e^{−V}`, the average is
//!
//! `T = −ln ∫ e^{−V} dx`, the mean `E[b]` and the variance `E[C] + Var(b)`.
//!
//! A density may have a factor beside `e^{−V}` that is known only once the average under `e^{−V}`
//! is. The caller forms it from the weights by cost, and all of the above is then of the whole
//! density.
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
    /// `[0, ∞)`, as `x = scale·exp(t − e^{−t})`. The density may have any slope at 0.
    Half { scale: f64 },
}

impl Line {
    /// The place at `t`, and `ln dx/dt` there.
    fn place(self, t: f64) -> (f64, f64) {
        match self {
            Self::Whole { centre, scale, .. } => (centre + scale * t, scale.ln()),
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

/// A place with its share of the average, and the share it would have by `e^{−V}` alone. Either
/// kind adds up to one.
#[derive(Clone, Debug)]
pub struct LineNode<P> {
    pub place: f64,
    pub weight: f64,
    pub weight_by_cost: f64,
    pub point: LinePoint<P>,
}

#[derive(Clone, Debug)]
pub struct LineAverage<P> {
    pub cost: f64,
    pub mean: Array1<f64>,
    pub variance: Array1<f64>,
    pub cost_error: f64,
    /// The largest error of a mean, in standard deviations of its coefficient.
    pub mean_error: f64,
    /// The largest error of a variance, relative to it.
    pub variance_error: f64,
    pub nodes: Vec<LineNode<P>>,
}

impl<P> LineAverage<P> {
    /// The covariance of the means between the nodes. The covariance of the coefficients is this
    /// plus the weighted sum of the nodes' own.
    pub fn covariance_of_means(&self) -> Array2<f64> {
        let mut total = Array2::zeros((self.mean.len(), self.mean.len()));
        for node in &self.nodes {
            let away = &node.point.mean - &self.mean;
            for (mut row, &offset) in total.rows_mut().into_iter().zip(&away) {
                row.scaled_add(node.weight * offset, &away);
            }
        }
        total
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
    /// `−V` per unit of `t`.
    height: f64,
    point: LinePoint<P>,
}

struct Sums {
    log_integral: f64,
    /// The log density per unit of `t`.
    heights: Vec<f64>,
    weights: Vec<f64>,
    weights_by_cost: Vec<f64>,
    mean: Array1<f64>,
    variance: Array1<f64>,
}

/// The log of the sum of `e^h`, and the share of each.
fn shares_of(heights: &[f64]) -> (f64, Vec<f64>) {
    let top = heights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let parts: Vec<f64> = heights.iter().map(|height| (height - top).exp()).collect();
    let total: f64 = parts.iter().sum();
    (top + total.ln(), parts.into_iter().map(|part| part / total).collect())
}

impl Sums {
    fn over<'a, P: 'a>(
        points: impl Iterator<Item = &'a Priced<P>> + Clone,
        step: f64,
        log_factor: &impl Fn(&[(f64, &LinePoint<P>)]) -> Vec<f64>,
    ) -> Self {
        let mut heights: Vec<f64> = points.clone().map(|priced| priced.height).collect();
        let (_, weights_by_cost) = shares_of(&heights);
        let by_cost: Vec<_> = weights_by_cost.iter().copied().zip(points.clone().map(|priced| &priced.point)).collect();
        for (height, factor) in heights.iter_mut().zip(log_factor(&by_cost)) {
            *height += factor;
        }
        let (log_sum, weights) = shares_of(&heights);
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
            log_integral: log_sum + step.ln(),
            heights,
            weights,
            weights_by_cost,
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

/// What each point adds to the integral, with or without the factor, or to a variance, relative to
/// it, whichever is most.
fn shares<P>(
    points: &BTreeMap<i64, Priced<P>>,
    step: f64,
    log_factor: &impl Fn(&[(f64, &LinePoint<P>)]) -> Vec<f64>,
) -> Vec<f64> {
    let sums = Sums::over(points.values(), step, log_factor);
    points
        .values()
        .zip(sums.weights.iter().zip(&sums.weights_by_cost))
        .map(|(priced, (weight, by_cost))| weight.max(*by_cost) * sums.largest_share(&second_moment(&priced.point, &sums.mean)).max(1.0))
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
/// neighbouring fit to start from; every place is asked for once. `log_factor` gives the log of the
/// density's factor beside `e^{−V}` at each point, from the points and their shares by cost.
pub fn average_over_line<P, E>(
    line: Line,
    resolution: f64,
    mut price: impl FnMut(f64, Option<&LinePoint<P>>) -> Result<LinePoint<P>, E>,
    log_factor: impl Fn(&[(f64, &LinePoint<P>)]) -> Vec<f64>,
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
            .zip(shares(&points, step, &log_factor))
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
                let share = shares(&points, step, &log_factor)[points.range(..at).count()];
                light = if share < negligible && !line.must_pass(place, side) { light + 1 } else { 0 };
                at += side;
            }
            *end = at - side;
        }

        let range = ends[1]..=ends[0];
        let summed = points.range(range.clone());
        let sums = Sums::over(summed.clone().map(|(_, priced)| priced), step, &log_factor);
        let every_second = summed.filter(|(at, _)| **at % 2 == 0).map(|(_, priced)| priced);
        let coarse = Sums::over(every_second, 2.0 * step, &log_factor);
        let cost_error = (sums.log_integral - coarse.log_integral)
            .abs()
            .max(kink_error(&sums.heights, &sums.weights));
        let shift = &sums.mean - &coarse.mean;
        let mean_error = sums.largest_share(&(&shift * &shift)).sqrt();
        let variance_error = sums.largest_share(&(&sums.variance - &coarse.variance).mapv(f64::abs));
        let worst = cost_error.max(mean_error).max(variance_error);
        if worst <= resolution {
            return Ok(LineAverage {
                cost: -sums.log_integral,
                mean: sums.mean,
                variance: sums.variance,
                cost_error,
                mean_error,
                variance_error,
                nodes: points
                    .into_iter()
                    .filter(|(at, _)| range.contains(at))
                    .zip(sums.weights.into_iter().zip(sums.weights_by_cost))
                    .map(|((_, priced), (weight, weight_by_cost))| LineNode {
                        place: priced.place,
                        weight,
                        weight_by_cost,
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

//! The law of one cell's log cumulative hazard `w`, given everything else about the coefficients.
//!
//! A constrained fit's law is a Gaussian inside linear constraints. For `w = a·β + o` and
//! `d = Σa / aᵀΣa` write `β = ρ + d·w`. Under the Gaussian `ρ` is independent of `w`, so given `ρ`
//! the index is normal with one mean and one variance, whatever `ρ` is, inside the interval that
//! the constraints leave on the line through `ρ`. Every node of a rule over the coefficients lies on
//! such a line. Taking the survival and the event density at their exact moments along it, in place
//! of their values at the node, leaves every posterior moment what it is.
//!
//! A survival in its tail needs that. Far before the first event the baseline is a line in `log t`,
//! and nearly all of the spread of `1 − S ≈ e^w` comes from the rare coefficients whose slope is
//! almost zero there. A rule has as few nodes among them as they have mass, at any node count. On
//! the lines they are always there.

use gam_linalg::roundoff::accumulation_growth;
use gam_math::special::gauss_legendre;
use gam_solve::pirls::LinearInequalityConstraints;
use ndarray::{Array1, Array2, ArrayView1};

use crate::survival::predict::PosteriorMoment;

/// Gauss-Legendre points per panel. Along the panels of [`panel_edges`] every integrand is the
/// exponential of a function that bends by order one across a panel.
const PANEL_POINTS: usize = 8;

/// Between these the survival turns from one to zero. Below, `1 − S` is `e^w` to a twentieth; above,
/// `S = exp(−e^w)` is zero in `f64`.
const TURN: (f64, f64) = (-3.0, 7.0);

/// The Gaussian of a law, and the constraints that cut it.
#[derive(Clone, Copy)]
pub(crate) struct CutGaussian<'a> {
    pub(crate) center: &'a Array1<f64>,
    pub(crate) covariance: &'a Array2<f64>,
    pub(crate) constraints: &'a LinearInequalityConstraints,
}

/// The lines on which one contrast of the coefficients changes and all that is independent of it under
/// a cut Gaussian stays. On each of them the contrast is normal with the same mean and deviation,
/// inside the stretch that the constraints leave.
pub(crate) struct CutLine {
    /// What one unit of the contrast adds to the coefficients.
    direction: Array1<f64>,
    pub(crate) deviation: f64,
    /// What one unit of the contrast adds to the slack of each constraint.
    slack_slopes: Vec<f64>,
    /// Relative rounding of an inner product of the coefficients.
    rounding: f64,
}

impl CutLine {
    /// `None` where the contrast has no spread, so that there is no line.
    pub(crate) fn new(gaussian: CutGaussian<'_>, contrast: ArrayView1<'_, f64>) -> Option<Self> {
        let covariance = gaussian.covariance.dot(&contrast);
        let variance = contrast.dot(&covariance);
        if !(variance.is_finite() && variance > 0.0) {
            return None;
        }
        let mut line = Self {
            direction: covariance / variance,
            deviation: variance.sqrt(),
            slack_slopes: Vec::new(),
            rounding: accumulation_growth(2 * contrast.len() + 2),
        };
        // What rounding leaves of a constraint that the contrast does not move would cut the line
        // anywhere.
        line.slack_slopes =
            gaussian.constraints.a.outer_iter().map(|row| line.slope(row)).collect();
        Some(line)
    }

    /// What one unit of the contrast adds to `row·β`, zero where that is rounding.
    pub(crate) fn slope(&self, row: ArrayView1<'_, f64>) -> f64 {
        let slope = row.dot(&self.direction);
        let size: f64 = row.iter().zip(&self.direction).map(|(a, d)| (a * d).abs()).sum();
        if slope.abs() <= self.rounding * size { 0.0 } else { slope }
    }

    /// Between which values of the contrast the constraints hold, on the line through a node where it
    /// is `at` and the constraints have this `slack`.
    pub(crate) fn stretch(&self, at: f64, slack: ArrayView1<'_, f64>) -> (f64, f64) {
        let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
        for (&slack, &slope) in slack.iter().zip(&self.slack_slopes) {
            // The slack of a node on its bound is zero up to rounding.
            let distance = slack.max(0.0) / slope.abs();
            if slope > 0.0 {
                low = low.max(at - distance);
            } else if slope < 0.0 {
                high = high.min(at + distance);
            }
        }
        (low, high)
    }
}

/// Integrals over a stretch of `w`, each with the normal density of `w`. With `c = w − mean`, `g` the
/// weight `e^w·S` of the event density, and `q` the survival or its distance from one:
/// `1, q, q², g, c·g, g², c·g², c²·g²`.
type Sums = [f64; 8];

fn add(total: &mut Sums, part: &Sums) {
    for (total, part) in total.iter_mut().zip(part) {
        *total += part;
    }
}

/// The law of `w` along the lines of one cell, and the moments of `S` and `f = w'·e^w·S` over it.
pub(crate) struct HazardLine {
    cut: CutLine,
    mean: f64,
    /// What one unit of `w` adds to `w'`.
    rate_slope: f64,
    /// The survival is nearer to one than to zero, so `1 − S` is what is integrated.
    early: bool,
    points: Vec<f64>,
    weights: Vec<f64>,
    edges: Vec<f64>,
    /// The integrals over each panel between two edges.
    panels: Vec<Sums>,
}

/// Panel ends over all of the normal law that is not zero in `f64`. A panel spans at most half a
/// deviation, and where `S` has a shape of its own at most the scale of that.
fn panel_edges(mean: f64, deviation: f64) -> Vec<f64> {
    let smallest = f64::MIN_POSITIVE.ln();
    let reach = deviation * (-2.0 * smallest).sqrt();
    let end = mean + reach;
    let mut edges = vec![mean - reach];
    let mut at = mean - reach;
    while at < end {
        let half = 0.5 * deviation;
        let (width, next) = if at < smallest {
            // `e^w` is zero here.
            (half, smallest)
        } else if at < TURN.0 {
            (half.min(2.0), TURN.0)
        } else if at < TURN.1 {
            (half.min(1.0), TURN.1)
        } else {
            (half, f64::INFINITY)
        };
        let to = (at + width).min(next).min(end);
        if to <= at {
            break;
        }
        edges.push(to);
        at = to;
    }
    edges
}

impl HazardLine {
    /// The lines of the cell with `w = index·β + offset` and `w' = rate·β` up to a constant.
    /// `early` says that its survival is nearer to one than to zero. `None` where `w` has no spread,
    /// so that there is no line to integrate along.
    pub(crate) fn new(
        gaussian: CutGaussian<'_>,
        index: ArrayView1<'_, f64>,
        offset: f64,
        rate: ArrayView1<'_, f64>,
        early: bool,
    ) -> Option<Self> {
        let cut = CutLine::new(gaussian, index)?;
        let (points, weights) = gauss_legendre(PANEL_POINTS);
        let mean = index.dot(gaussian.center) + offset;
        let mut line = Self {
            mean,
            rate_slope: cut.slope(rate),
            early,
            points,
            weights,
            edges: panel_edges(mean, cut.deviation),
            panels: Vec::new(),
            cut,
        };
        line.panels = line.edges.windows(2).map(|ends| line.panel(ends[0], ends[1])).collect();
        Some(line)
    }

    fn integrands(&self, w: f64) -> Sums {
        let centered = w - self.mean;
        let density = (-0.5 * (centered / self.cut.deviation).powi(2)).exp();
        let (survival, gone, weight) = if w < TURN.1 {
            let hazard = w.exp();
            let survival = (-hazard).exp();
            (survival, -(-hazard).exp_m1(), hazard * survival)
        } else {
            (0.0, 1.0, 0.0)
        };
        let distance = if self.early { gone } else { survival };
        let (once, twice) = (density * weight, density * weight * weight);
        [
            density,
            density * distance,
            density * distance * distance,
            once,
            once * centered,
            twice,
            twice * centered,
            twice * centered * centered,
        ]
    }

    /// The integrals over a stretch no longer than a panel.
    fn panel(&self, low: f64, high: f64) -> Sums {
        let (middle, half) = (0.5 * (low + high), 0.5 * (high - low));
        let mut total = [0.0; 8];
        for (point, weight) in self.points.iter().zip(&self.weights) {
            let part = self.integrands(middle + half * point).map(|value| value * weight * half);
            add(&mut total, &part);
        }
        total
    }

    /// The integrals over `[low, high]`, of which every term is a sum over the stretch itself: a
    /// difference of two running totals would lose a stretch far out in the normal law.
    fn between(&self, low: f64, high: f64) -> Sums {
        let (Some(&start), Some(&end)) = (self.edges.first(), self.edges.last()) else {
            return [0.0; 8];
        };
        let (low, high) = (low.max(start), high.min(end));
        if !(low < high) {
            return [0.0; 8];
        }
        // The edges strictly inside are `first..last`.
        let first = self.edges.partition_point(|&edge| edge <= low);
        let last = self.edges.partition_point(|&edge| edge < high);
        if first >= last {
            return self.panel(low, high);
        }
        let mut total = self.panel(low, self.edges[first]);
        for panel in &self.panels[first..last - 1] {
            add(&mut total, panel);
        }
        add(&mut total, &self.panel(self.edges[last - 1], high));
        total
    }

    /// The moments of `S` and of the event density along the line through a node with this `w`, this
    /// `w'` and this `slack` in each constraint.
    ///
    /// `None` where the constraints leave a stretch without mass in `f64`. That depends on the line
    /// and not on the place of the node on it, so the node's own values are as good there.
    pub(crate) fn moments(
        &self,
        index: f64,
        rate: f64,
        slack: ArrayView1<'_, f64>,
    ) -> Option<[PosteriorMoment; 2]> {
        let (low, high) = self.cut.stretch(index, slack);
        let sums = self.between(low, high);
        let mass = sums[0];
        if !(mass * f64::EPSILON >= f64::MIN_POSITIVE) {
            return None;
        }
        let [_, distance, distance_squared, weight, lever, square, square_lever, square_spread] =
            sums.map(|sum| sum / mass);
        let survival = PosteriorMoment::from_mean_variance(
            if self.early { 1.0 - distance } else { distance },
            (distance_squared - distance * distance).max(0.0),
        );
        // `w'` at the end of the stretch where it is smallest, and its rise from there. Both terms
        // of the mean are then non-negative wherever the constraints keep the baseline from falling.
        let slope = self.rate_slope;
        let end = if slope > 0.0 { low } else { high };
        let center = rate + slope * (self.mean - index);
        let mean = if slope == 0.0 || !end.is_finite() {
            center * weight + slope * lever
        } else {
            let step = slope * (end - index);
            let at_end = rate + step;
            let at_end =
                if at_end.abs() <= self.cut.rounding * (rate.abs() + step.abs()) { 0.0 } else { at_end };
            let rise = (lever - (end - self.mean) * weight) * slope.signum();
            at_end * weight + slope.abs() * rise.max(0.0)
        };
        let second = center * center * square
            + 2.0 * center * slope * square_lever
            + slope * slope * square_spread;
        let density = PosteriorMoment::from_mean_variance(mean, (second - mean * mean).max(0.0));
        Some([survival, density])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Along one line every point gives the same moments, and they are those of a direct sum over
    /// the stretch the constraints leave: with an early and a late survival, a stretch around the
    /// mean, one far out, one open at an end, and a constraint that `w` does not move.
    #[test]
    fn every_point_of_a_line_has_the_moments_of_a_direct_sum() {
        let center = array![-0.4, 1.1, 0.3];
        let covariance = array![[0.20, 0.03, -0.02], [0.03, 0.30, 0.05], [-0.02, 0.05, 0.10]];
        let rate = array![0.0, 1.0, 0.4];
        let constraints = LinearInequalityConstraints {
            a: array![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            b: array![0.0, 0.0],
        };
        let gaussian =
            CutGaussian { center: &center, covariance: &covariance, constraints: &constraints };
        for (index, early) in [(array![1.0, -14.0, -2.0], true), (array![1.0, 6.0, 1.0], false)] {
            let line = HazardLine::new(gaussian, index.view(), 0.2, rate.view(), early)
                .expect("a line");
            let variance = index.dot(&covariance.dot(&index));
            let direction = covariance.dot(&index) / variance;
            let mean = index.dot(&center) + 0.2;
            for node in [array![-0.3, 1.0, 0.5], array![0.6, 0.01, 0.02], array![-1.5, 3.9, 0.1]] {
                let at = |beta: &Array1<f64>| {
                    line.moments(
                        index.dot(beta) + 0.2,
                        rate.dot(beta),
                        (constraints.a.dot(beta) - &constraints.b).view(),
                    )
                    .expect("mass on the line")
                };
                let w = index.dot(&node) + 0.2;
                let (slack, gain) = (constraints.a.dot(&node), constraints.a.dot(&direction));
                let reach = 12.0 * variance.sqrt();
                let (mut low, mut high) = (mean - reach, mean + reach);
                for (slack, gain) in slack.iter().zip(&gain) {
                    let end = w - slack / gain;
                    if *gain > 0.0 { low = low.max(end) } else { high = high.min(end) }
                }
                let on_the_line = |to: f64| &node + &(&direction * (to - w));
                for end in [low, high] {
                    let slack = constraints.a.dot(&on_the_line(end));
                    assert!(slack.iter().all(|&slack| slack >= -1e-12), "{slack}");
                }
                let steps = 40_000;
                let step = (high - low) / f64::from(steps);
                let mut sums = [0.0_f64; 5];
                for i in 0..steps {
                    let to = low + step * (f64::from(i) + 0.5);
                    let survival = (-to.exp()).exp();
                    let distance = if early { -(-to.exp()).exp_m1() } else { survival };
                    let slope = rate.dot(&node) + rate.dot(&direction) * (to - w);
                    let density = slope * to.exp() * survival;
                    let mass = (-0.5 * (to - mean).powi(2) / variance).exp();
                    let values = [1.0, distance, distance * distance, density, density * density];
                    for (sum, value) in sums.iter_mut().zip(values) {
                        *sum += mass * value;
                    }
                }
                let [distance, distance_squared, density, density_squared] =
                    [1_usize, 2, 3, 4].map(|at| sums[at] / sums[0]);
                let want = [
                    (
                        if early { 1.0 - distance } else { distance },
                        distance_squared - distance * distance,
                    ),
                    (density, density_squared - density * density),
                ];
                let other = on_the_line(0.6 * w + 0.4 * low);
                for beta in [&node, &other] {
                    for (moment, (mean, variance)) in at(beta).into_iter().zip(want) {
                        let scale = 1e-4 * (variance.max(0.0).sqrt() + 1e-6 * mean.abs());
                        assert!(
                            (moment.mean() - mean).abs() <= scale + 1e-12,
                            "{beta}: mean {:e} against {mean:e}",
                            moment.mean()
                        );
                        assert!(
                            (moment.variance().sqrt() - variance.max(0.0).sqrt()).abs()
                                <= 1e-3 * variance.max(0.0).sqrt() + 1e-9,
                            "{beta}: variance {:e} against {variance:e}",
                            moment.variance()
                        );
                    }
                }
            }
        }
        let still = LinearInequalityConstraints { a: array![[1.0, 0.0]], b: array![0.0] };
        let (center, covariance) = (array![0.0, 0.0], array![[1.0, 0.0], [0.0, 1.0]]);
        let gaussian = CutGaussian { center: &center, covariance: &covariance, constraints: &still };
        let index = array![0.0, 1.0];
        let line = HazardLine::new(gaussian, index.view(), 0.0, index.view(), true).expect("a line");
        assert_eq!(line.cut.slack_slopes, vec![0.0]);
        let none = array![1.0, 0.0];
        let flat = array![[0.0, 0.0], [0.0, 1.0]];
        let gaussian = CutGaussian { center: &center, covariance: &flat, constraints: &still };
        assert!(HazardLine::new(gaussian, none.view(), 0.0, index.view(), true).is_none());
    }
}

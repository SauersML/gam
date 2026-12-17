//! The law of one projection `cᵀβ` of an inequality-truncated Gaussian as a short mixture of normals.
//!
//! Given the constraint normals `u` the projection is normal, with a mean linear in `u` and one
//! standard deviation for all of them. The certified nodes over `u` therefore make its law a mixture of
//! as many normals as there are nodes, and the posterior mean of an inverse link under it the same
//! mixture of the link's own normal posterior means. [`Panels`] replaces the nodes by about a hundred.
//!
//! The nodes over several normals end some four standard deviations out, which an unbounded link feels
//! once the truncated part of the linear predictor is wide. For `E[exp(tZ)]` with `Z` half-normal
//! such nodes leave the mean and the standard deviation of `exp(tZ)` short by 0.01 % and 0.2 % at
//! `t = 0.5`, by 0.07 % and 1.5 % at `t = 1`, and by 1.5 % and 27 % at `t = 2`. A projection that one
//! normal carries alone has nodes of its own, which reach further ([`bounded_normal`]).

use super::ConstrainedProjectionLaw;
use super::projection::{NodeSums, ProjectedLaw, ROWS_PER_GROUP};
use ndarray::{ArrayView2, Axis};

/// Panels per standard deviation of the nodes. A panel of width `h` keeps its first four moments, so a
/// smooth function's average over it is wrong by `h⁴·f⁗/4320`. At four panels the averages of the
/// logistic, probit, complementary log-log and exponential functions over half-normal, tail and
/// uniform laws agreed with those over all nodes to 1e-4 of the function's posterior standard
/// deviation for a spread of the linear predictor up to 3, and to 3e-3 for a spread of 10.
const PANELS_PER_DEVIATION: usize = 4;

/// Panels on each side of the mean, eight standard deviations. The outermost take what lies beyond.
const HALF_PANELS: usize = 8 * PANELS_PER_DEVIATION;

/// Midpoints of [`bounded_normal`]. At this many its mean is off by 1e-8 of itself with the mode
/// between the bounds and by 3e-5 with the mode a thousand standard deviations outside.
const LINE_NODES: usize = 1 << 12;

/// `Σ_k w_k·N(m_k, s²)`.
pub struct NormalMixture {
    /// `(m_k, w_k)`, with sum one. A weight is never negative, but can round to zero.
    pub components: Vec<(f64, f64)>,
    /// `s`.
    pub standard_deviation: f64,
}

impl ConstrainedProjectionLaw<'_> {
    /// The laws of the projections `contrasts.row(r)ᵀβ`, one per row.
    pub fn mixtures(&self, contrasts: ArrayView2<'_, f64>) -> Result<Vec<NormalMixture>, String> {
        let mut mixtures = Vec::with_capacity(contrasts.nrows());
        // The one constraint normal of a scalar law is the same for every row.
        let mut bounded = None;
        for group in contrasts.axis_chunks_iter(Axis(0), ROWS_PER_GROUP) {
            mixtures.extend(self.project::<Panels>(group)?.into_iter().map(|law| match law {
                ProjectedLaw::Normal { mean, sd } => NormalMixture {
                    components: vec![(mean, 1.0)],
                    standard_deviation: sd,
                },
                ProjectedLaw::Scalar { ambient_mean, lift, center, variance, upper } => {
                    let points: &Vec<(f64, f64)> =
                        bounded.get_or_insert_with(|| bounded_normal(center, variance, upper));
                    NormalMixture {
                        components: points
                            .iter()
                            .map(|&(value, weight)| (ambient_mean + lift * (value - center), weight))
                            .collect(),
                        standard_deviation: 0.0,
                    }
                }
                ProjectedLaw::Nodes { sums, residual_sd, .. } => NormalMixture {
                    components: sums.points(),
                    standard_deviation: residual_sd,
                },
            }));
        }
        Ok(mixtures)
    }
}

/// `N(center, variance)` restricted to `[0, upper]` as a discrete law on at most two points per panel,
/// from midpoints out to where the density is `ε²` of its largest, twelve standard deviations from a
/// mode between the bounds.
fn bounded_normal(center: f64, variance: f64, upper: f64) -> Vec<(f64, f64)> {
    let mode = center.clamp(0.0, upper);
    let away = mode - center;
    let reach = (-4.0 * f64::EPSILON.ln() * variance).sqrt();
    let reach = reach * reach / (away.hypot(reach) + away.abs());
    let (low, high) = ((mode - reach).max(0.0), (mode + reach).min(upper));
    let step = (high - low) / LINE_NODES as f64;
    let nodes: Vec<(f64, f64)> = (0..LINE_NODES)
        .map(|node| {
            let value = low + (node as f64 + 0.5) * step;
            let drop = (value - mode) * (value - mode + 2.0 * away);
            (value, (-0.5 * drop / variance).exp())
        })
        .collect();
    let mass: f64 = nodes.iter().map(|(_, weight)| weight).sum();
    let mean = nodes.iter().map(|(value, weight)| weight * value).sum::<f64>() / mass;
    let squares = nodes.iter().map(|(value, weight)| weight * (value - mean).powi(2));
    let mut panels = Panels::empty(mean, (squares.sum::<f64>() / mass).sqrt());
    for (value, weight) in nodes {
        panels.push(value - mean, weight / mass);
    }
    panels.points()
}

/// The mass and the first three moments of the nodes in each panel.
#[derive(Clone)]
struct Panels {
    center: f64,
    /// Zero when the nodes share one value.
    width: f64,
    moments: [[f64; 4]; 2 * HALF_PANELS],
}

impl NodeSums for Panels {
    fn empty(center: f64, spread: f64) -> Self {
        Self {
            center,
            width: spread / PANELS_PER_DEVIATION as f64,
            moments: [[0.0; 4]; 2 * HALF_PANELS],
        }
    }

    fn push(&mut self, value: f64, weight: f64) {
        let position = value / self.width + HALF_PANELS as f64;
        // The conversion takes a position below zero to the first panel.
        let panel = (position as usize).min(2 * HALF_PANELS - 1);
        let offset = position - (panel as f64 + 0.5);
        let mut term = weight;
        for moment in &mut self.moments[panel] {
            *moment += term;
            term *= offset;
        }
    }

    fn rescale(&mut self, factor: f64) {
        self.moments.iter_mut().flatten().for_each(|moment| *moment *= factor);
    }

    fn absorb(&mut self, part: &Self, factor: f64) {
        for (moment, added) in self.moments.iter_mut().flatten().zip(part.moments.iter().flatten()) {
            *moment += factor * added;
        }
    }

    fn mass(&self) -> f64 {
        self.moments.iter().map(|[mass, ..]| mass).sum()
    }
}

impl Panels {
    /// A discrete law on at most two points per panel, with the mass and the first three moments the
    /// nodes have in each. The points of a panel are its two-point Gauss rule and lie between its nodes.
    fn points(&self) -> Vec<(f64, f64)> {
        if self.width == 0.0 {
            return vec![(self.center, 1.0)];
        }
        let mut points = Vec::with_capacity(4 * HALF_PANELS);
        for (panel, &[mass, first, second, third]) in self.moments.iter().enumerate() {
            if mass <= 0.0 {
                continue;
            }
            let (first, second, third) = (first / mass, second / mass, third / mass);
            let middle = panel as f64 + 0.5 - HALF_PANELS as f64 + first;
            let at = |offset: f64| self.center + self.width * (middle + offset);
            let variance = second - first * first;
            // A panel of one node, or of nodes nearer to each other than half the digits of their offset.
            if variance <= f64::EPSILON.sqrt() * second {
                points.push((at(0.0), mass));
                continue;
            }
            let half_skew =
                0.5 * (third - 3.0 * first * second + 2.0 * first * first * first) / variance;
            let root = half_skew.hypot(variance.sqrt());
            let (low, high) = (half_skew - root, half_skew + root);
            points.push((at(low), mass * high / (high - low)));
            points.push((at(high), -mass * low / (high - low)));
        }
        points
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constrained_posterior::{
        ConstrainedPosteriorGeometry, constrained_posterior_correction_from_covariance,
    };
    use gam_math::probability::normal_cdf;
    use gam_problem::LinearInequalityConstraints;
    use ndarray::{Array1, array};

    /// For `β ~ N(m, Σ)` cut to `β₀ ≥ 0`, `E[exp(cᵀβ)]` is the untruncated value times
    /// `Φ(m₀ + (Σc)₀)/Φ(m₀)` with `Σ₀₀ = 1`. The contrasts keep a normal part, are the cut coefficient
    /// itself, do not meet the constraint, and are twice the cut coefficient, where the average owes a
    /// fortieth of itself to values beyond four standard deviations.
    #[test]
    fn the_mixture_has_the_exponential_moments_of_the_truncated_law() {
        let covariance = array![[1.0, 0.6], [0.6, 1.0]];
        let center = array![-0.5, 0.2];
        let constraints =
            LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0]).expect("a wall");
        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("the correction")
                .expect("an active wall");
        let geometry = ConstrainedPosteriorGeometry::with_moments(
            constraints,
            array![0.0, 0.5],
            center.clone(),
            Some(correction),
        );
        let law = ConstrainedProjectionLaw::new(&covariance, &geometry).expect("the law");
        let contrasts = array![[0.3, 1.1], [1.0, 0.0], [-0.6, 1.0], [2.0, 0.0]];
        let mixtures = law.mixtures(contrasts.view()).expect("the mixtures");
        for (contrast, mixture) in contrasts.outer_iter().zip(&mixtures) {
            let sigma_c = covariance.dot(&contrast);
            let untruncated = (contrast.dot(&center) + 0.5 * contrast.dot(&sigma_c)).exp();
            let expected =
                untruncated * normal_cdf(center[0] + sigma_c[0]) / normal_cdf(center[0]);
            let noise = 0.5 * mixture.standard_deviation * mixture.standard_deviation;
            let found: f64 = mixture
                .components
                .iter()
                .map(|(value, weight)| weight * (value + noise).exp())
                .sum();
            assert!(
                (found / expected - 1.0).abs() < 1e-3,
                "{contrast}: {found}, not {expected}"
            );
        }
        for bounded in [1, 3] {
            assert_eq!(mixtures[bounded].standard_deviation, 0.0);
            assert!(mixtures[bounded].components.iter().all(|&(value, _)| value > -1e-12));
        }
        assert_eq!(mixtures[2].components.len(), 1, "{}", contrasts.row(2));
    }

    /// The mean of `N(m, 1)` on `[0, b]` is `m + (φ(m) − φ(b − m))/(Φ(b − m) − Φ(−m))`, here with the
    /// mode inside, far below, and far above the interval. Far out the law is nearly exponential, with
    /// a mean of `1/|m|` that falls short by two parts in `m²`.
    #[test]
    fn a_bounded_normal_keeps_its_mean_wherever_its_mode_lies() {
        let mean = |points: &[(f64, f64)]| points.iter().map(|(u, w)| u * w).sum::<f64>();
        let density = |z: f64| (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt();
        let inside = 0.7 + (density(0.7) - density(1.3)) / (normal_cdf(1.3) - normal_cdf(-0.7));
        let found = mean(&bounded_normal(0.7, 1.0, 2.0));
        assert!((found - inside).abs() < 1e-6, "{found}, not {inside}");
        let depth = 1e3_f64;
        let exponential = (1.0 - 2.0 / (depth * depth)) / depth;
        let below = mean(&bounded_normal(-depth, 1.0, f64::INFINITY));
        assert!((below / exponential - 1.0).abs() < 1e-4, "{below}, not {exponential}");
        let above = 2.0 - mean(&bounded_normal(2.0 + depth, 1.0, 2.0));
        assert!((above / exponential - 1.0).abs() < 1e-4, "{above}, not {exponential}");
    }

    /// An exponential law is as skewed as a normal cut far in its tail.
    #[test]
    fn panels_average_a_link_as_all_nodes_do() {
        let nodes = 1 << 14;
        let share = 1.0 / nodes as f64;
        let logistic = |eta: f64| 1.0 / (1.0 + (-eta).exp());
        for (spread, tolerance) in [(0.3, 1e-6), (1.0, 1e-5), (3.0, 1e-4), (10.0, 5e-3)] {
            for sign in [1.0, -1.0] {
                let values = Array1::from_shape_fn(nodes, |node| {
                    let tail = (node as f64 + 0.5) / nodes as f64;
                    -1.0 + sign * spread * (-tail.ln() - 1.0)
                });
                let mean = values.mean().expect("nodes");
                let mut panels = Panels::empty(mean, values.std(0.0));
                values.iter().for_each(|value| panels.push(value - mean, share));
                let points = panels.points();
                let mass: f64 = points.iter().map(|(_, weight)| weight).sum();
                assert!((mass - 1.0).abs() < 1e-12);
                assert!(points.iter().all(|&(_, weight)| weight > 0.0));
                let full = values.mapv(logistic).mean().expect("nodes");
                let found: f64 = points.iter().map(|&(eta, weight)| weight * logistic(eta)).sum();
                assert!(
                    (found - full).abs() < tolerance,
                    "spread {spread}, sign {sign}: {found}, not {full}"
                );
            }
        }
        assert_eq!(Panels::empty(0.7, 0.0).points(), vec![(0.7, 1.0)]);
    }
}

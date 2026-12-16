//! The law of one projection `cᵀβ` of an inequality-constrained Gaussian as a short mixture of
//! normals.
//!
//! The projection is `cᵀβ = m + v + cᵀr`: its mean, what a node adds to it, and a normal no
//! constraint moves. So its law is a mixture of as many normals as there are nodes, all with
//! one standard deviation, and the posterior mean of an inverse link under it is the same
//! mixture of the link's own normal posterior means. [`Panels`] replaces the nodes by about a
//! hundred points.
//!
//! The nodes end some four standard deviations out, which an unbounded link feels once the
//! moved part of the linear predictor is wide. For `exp(t·max(Z, 0))` with a standard normal `Z`
//! the mean and the standard deviation over 16,384 nodes fall short by 0.002 % and 0.06 % at
//! `t = 0.5`, by 0.02 % and 0.7 % at `t = 1`, and by 0.8 % and 22 % at `t = 2`.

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

/// `Σ_k w_k·N(m_k, s²)`.
pub struct NormalMixture {
    /// `(m_k, w_k)`, the weights positive with sum one.
    pub components: Vec<(f64, f64)>,
    /// `s`.
    pub standard_deviation: f64,
}

impl ConstrainedProjectionLaw<'_> {
    /// The laws of the projections `contrasts.row(r)ᵀβ`, one per row.
    pub fn mixtures(&self, contrasts: ArrayView2<'_, f64>) -> Result<Vec<NormalMixture>, String> {
        let mut mixtures = Vec::with_capacity(contrasts.nrows());
        for group in contrasts.axis_chunks_iter(Axis(0), ROWS_PER_GROUP) {
            mixtures.extend(self.project::<Panels>(group)?.into_iter().map(|law| match law {
                ProjectedLaw::Normal { mean, sd } => {
                    NormalMixture { components: vec![(mean, 1.0)], standard_deviation: sd }
                }
                ProjectedLaw::Nodes { sums, residual_sd, mean, .. } => NormalMixture {
                    components: sums.points(mean),
                    standard_deviation: residual_sd,
                },
            }));
        }
        Ok(mixtures)
    }
}

/// The mass and the first three moments of the nodes in each panel.
#[derive(Clone)]
struct Panels {
    width: f64,
    moments: [[f64; 4]; 2 * HALF_PANELS],
}

impl NodeSums for Panels {
    fn empty(spread: f64, _: f64) -> Self {
        Self {
            width: spread / PANELS_PER_DEVIATION as f64,
            moments: [[0.0; 4]; 2 * HALF_PANELS],
        }
    }

    fn push(&mut self, value: f64) {
        let position = value / self.width + HALF_PANELS as f64;
        // The conversion takes a position below zero to the first panel.
        let panel = (position as usize).min(2 * HALF_PANELS - 1);
        let offset = position - (panel as f64 + 0.5);
        let mut term = 1.0;
        for moment in &mut self.moments[panel] {
            *moment += term;
            term *= offset;
        }
    }

    fn absorb(&mut self, part: &Self) {
        for (moment, added) in self.moments.iter_mut().flatten().zip(part.moments.iter().flatten()) {
            *moment += added;
        }
    }
}

impl Panels {
    /// A discrete law about `mean` on at most two points per panel, with the moments the nodes have
    /// in each. The points of a panel are its two-point Gauss rule and lie between its nodes.
    fn points(&self, mean: f64) -> Vec<(f64, f64)> {
        if self.width == 0.0 {
            return vec![(mean, 1.0)];
        }
        let nodes: f64 = self.moments.iter().map(|[mass, ..]| mass).sum();
        let mut points = Vec::with_capacity(4 * HALF_PANELS);
        for (panel, [mass, first, second, third]) in self.moments.into_iter().enumerate() {
            if mass == 0.0 {
                continue;
            }
            let (share, first, second, third) =
                (mass / nodes, first / mass, second / mass, third / mass);
            let center = panel as f64 + 0.5 - HALF_PANELS as f64 + first;
            let at = |offset: f64| mean + self.width * (center + offset);
            let variance = second - first * first;
            // A panel of one node, of nodes that share a bound, or of nodes nearer to each other
            // than half the digits of their offset.
            if variance <= f64::EPSILON.sqrt() * second {
                points.push((at(0.0), share));
                continue;
            }
            let half_skew =
                0.5 * (third - 3.0 * first * second + 2.0 * first * first * first) / variance;
            let root = half_skew.hypot(variance.sqrt());
            let (low, high) = (half_skew - root, half_skew + root);
            points.push((at(low), share * high / (high - low)));
            points.push((at(high), -share * low / (high - low)));
        }
        points
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constrained_posterior::ConstrainedPosteriorGeometry;
    use gam_math::probability::normal_cdf;
    use gam_problem::LinearInequalityConstraints;
    use ndarray::{Array1, array};

    /// Let `β ~ N(m, Σ)` with `Σ₀₀ = 1` move to `β₀ ≥ 0`, and let `a = (Σc)₀`. Then `E[exp(cᵀβ)]` is
    /// its value without the bound times `Φ(m₀ + a) + exp(−a·m₀ − a²/2)·Φ(−m₀)`. The contrasts
    /// keep a normal part, are the bounded coefficient itself, and do not meet the bound.
    #[test]
    fn the_mixture_has_the_exponential_moments_of_the_moved_law() {
        let covariance = array![[1.0, 0.6], [0.6, 1.0]];
        let center = array![-0.5, 0.2];
        let constraints =
            LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0]).expect("a bound");
        let normals = covariance.dot(&constraints.a.t());
        let geometry = ConstrainedPosteriorGeometry::new(
            constraints,
            array![0.0, 0.5],
            center.clone(),
            normals,
        )
        .expect("the moments");
        let law = ConstrainedProjectionLaw::new(&covariance, &geometry).expect("the law");
        let contrasts = array![[0.3, 1.1], [1.0, 0.0], [-0.6, 1.0]];
        let mixtures = law.mixtures(contrasts.view()).expect("the mixtures");
        for (contrast, mixture) in contrasts.outer_iter().zip(&mixtures) {
            let sigma_c = covariance.dot(&contrast);
            let a = sigma_c[0];
            let free = (contrast.dot(&center) + 0.5 * contrast.dot(&sigma_c)).exp();
            let expected = free
                * (normal_cdf(center[0] + a)
                    + (-a * center[0] - 0.5 * a * a).exp() * normal_cdf(-center[0]));
            let noise = 0.5 * mixture.standard_deviation * mixture.standard_deviation;
            let found: f64 = mixture
                .components
                .iter()
                .map(|(value, weight)| weight * (value + noise).exp())
                .sum();
            assert!(
                (found / expected - 1.0).abs() < 3e-3,
                "{contrast}: {found}, not {expected}"
            );
        }
        assert_eq!(mixtures[1].standard_deviation, 0.0);
        assert!(mixtures[1].components.iter().all(|&(value, _)| value > -1e-12));
        assert_eq!(mixtures[2].components.len(), 1, "{}", contrasts.row(2));
    }

    /// An exponential law has a longer tail than any moved normal, and half of the second one's
    /// values lie on a bound.
    #[test]
    fn panels_average_a_link_as_all_nodes_do() {
        let nodes = 1 << 14;
        let logistic = |eta: f64| 1.0 / (1.0 + (-eta).exp());
        for (spread, tolerance) in [(0.3, 1e-6), (1.0, 1e-5), (3.0, 1e-4), (10.0, 5e-3)] {
            for (sign, bound) in [(1.0, 0.0), (-1.0, 0.0), (1.0, 2.0f64.ln())] {
                let values = Array1::from_shape_fn(nodes, |node| {
                    let tail = (node as f64 + 0.5) / nodes as f64;
                    -1.0 + sign * spread * ((-tail.ln()).max(bound) - 1.0)
                });
                let mean = values.mean().expect("nodes");
                let mut panels = Panels::empty(values.std(0.0), values.std(0.0));
                values.iter().for_each(|value| panels.push(value - mean));
                let points = panels.points(mean);
                let mass: f64 = points.iter().map(|(_, weight)| weight).sum();
                assert!((mass - 1.0).abs() < 1e-12);
                assert!(points.iter().all(|&(_, weight)| weight > 0.0));
                let full = values.mapv(logistic).mean().expect("nodes");
                let found: f64 = points.iter().map(|&(eta, weight)| weight * logistic(eta)).sum();
                assert!(
                    (found - full).abs() < tolerance,
                    "spread {spread}, sign {sign}, bound {bound}: {found}, not {full}"
                );
            }
        }
    }
}

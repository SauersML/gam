//! The law of one projection `cᵀβ` of an inequality-truncated Gaussian as a short mixture of normals.
//!
//! Given the constraint normals `u` the projection is normal, with a mean linear in `u` and one
//! standard deviation for all of them. The certified nodes over `u` therefore make its law a mixture of
//! some ten thousand normals, and the posterior mean of an inverse link under it the same mixture of
//! the link's own normal posterior means. [`condensed`] replaces the nodes by about a hundred.
//!
//! The nodes end some four standard deviations out, which an unbounded link feels once the truncated
//! part of the linear predictor is wide. For `E[exp(tZ)]` with `Z` half-normal their mean and the
//! standard deviation of `exp(tZ)` fall short by 0.01 % and 0.2 % at `t = 0.5`, by 0.07 % and 1.5 % at
//! `t = 1`, and by 1.5 % and 27 % at `t = 2`.

use super::{ConstrainedProjectionLaw, ProjectionDecomposition};
use ndarray::{Array1, ArrayView2};
use rayon::prelude::*;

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
        let decompositions = (0..contrasts.nrows())
            .into_par_iter()
            .map(|row| self.decompose(contrasts.row(row)))
            .collect::<Result<Vec<_>, _>>()?;
        // The nodes are computed in parallel themselves, so never from within a row's task.
        let nodes = match &self.truncation {
            Some(truncation) if decompositions.iter().any(meets_a_constraint) => {
                Some(truncation.certified_nodes()?)
            }
            _ => None,
        };
        Ok(decompositions
            .into_par_iter()
            .map(|law| match (&law.truncated, nodes) {
                (Some(truncated), Some(nodes)) if meets_a_constraint(&law) => {
                    let lift = &truncated.projection_lift;
                    let values =
                        nodes.conditional_means(0..nodes.weight.len(), lift, law.ambient_mean);
                    let spread = lift.dot(&nodes.covariance.dot(lift)).sqrt();
                    NormalMixture {
                        components: condensed(
                            &values,
                            &nodes.weight,
                            truncated.posterior_mean,
                            spread,
                        ),
                        standard_deviation: truncated.residual_variance.sqrt(),
                    }
                }
                _ => NormalMixture {
                    components: vec![(law.ambient_mean, 1.0)],
                    standard_deviation: law.ambient_variance.sqrt(),
                },
            })
            .collect())
    }
}

/// Whether the projection moves with any constraint normal.
fn meets_a_constraint(law: &ProjectionDecomposition) -> bool {
    law.truncated
        .as_ref()
        .is_some_and(|truncated| truncated.residual_variance < law.ambient_variance)
}

/// A discrete law on at most two points per panel, with the mass and the first three moments the
/// nodes have in each. The points of a panel are its two-point Gauss rule and lie between its nodes.
fn condensed(
    values: &Array1<f64>,
    weights: &Array1<f64>,
    mean: f64,
    spread: f64,
) -> Vec<(f64, f64)> {
    let width = spread / PANELS_PER_DEVIATION as f64;
    if width.is_nan() || width <= 0.0 {
        return vec![(mean, 1.0)];
    }
    let mut moments = [[0.0_f64; 4]; 2 * HALF_PANELS];
    for (&value, &weight) in values.iter().zip(weights) {
        let position = (value - mean) / width + HALF_PANELS as f64;
        // The conversion takes a position below zero to the first panel.
        let panel = (position as usize).min(2 * HALF_PANELS - 1);
        let offset = position - (panel as f64 + 0.5);
        let mut term = weight;
        for moment in &mut moments[panel] {
            *moment += term;
            term *= offset;
        }
    }
    let mut components = Vec::with_capacity(4 * HALF_PANELS);
    for (panel, [mass, first, second, third]) in moments.into_iter().enumerate() {
        if mass <= 0.0 {
            continue;
        }
        let (first, second, third) = (first / mass, second / mass, third / mass);
        let center = panel as f64 + 0.5 - HALF_PANELS as f64 + first;
        let at = |offset: f64| mean + width * (center + offset);
        let variance = second - first * first;
        // A panel of one node, or of nodes nearer to each other than half the digits of their offset.
        if variance <= f64::EPSILON.sqrt() * second {
            components.push((at(0.0), mass));
            continue;
        }
        let half_skew =
            0.5 * (third - 3.0 * first * second + 2.0 * first * first * first) / variance;
        let root = half_skew.hypot(variance.sqrt());
        let (low, high) = (half_skew - root, half_skew + root);
        components.push((at(low), mass * high / (high - low)));
        components.push((at(high), -mass * low / (high - low)));
    }
    components
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constrained_posterior::{
        ConstrainedPosteriorGeometry, constrained_posterior_correction_from_covariance,
    };
    use gam_math::probability::normal_cdf;
    use gam_problem::LinearInequalityConstraints;
    use ndarray::array;

    /// For `β ~ N(m, Σ)` cut to `β₀ ≥ 0`, `E[exp(cᵀβ)]` is the untruncated value times
    /// `Φ(m₀ + (Σc)₀)/Φ(m₀)` with `Σ₀₀ = 1`. The contrasts keep a normal part, are the cut coefficient
    /// itself, and do not meet the constraint.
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
        let contrasts = array![[0.3, 1.1], [1.0, 0.0], [-0.6, 1.0]];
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
        assert_eq!(mixtures[1].standard_deviation, 0.0);
        assert!(mixtures[1].components.iter().all(|&(value, _)| value > -1e-12));
        assert_eq!(mixtures[2].components.len(), 1, "{}", contrasts.row(2));
    }

    /// An exponential law is as skewed as a normal cut far in its tail.
    #[test]
    fn condensed_nodes_average_a_link_as_all_of_them_do() {
        let nodes = 1 << 14;
        let weights = Array1::from_elem(nodes, 1.0 / nodes as f64);
        for (spread, tolerance) in [(0.3, 1e-6), (1.0, 1e-5), (3.0, 1e-4), (10.0, 5e-3)] {
            for sign in [1.0, -1.0] {
                let values = Array1::from_shape_fn(nodes, |node| {
                    let tail = (node as f64 + 0.5) / nodes as f64;
                    -1.0 + sign * spread * (-tail.ln() - 1.0)
                });
                let mean = values.dot(&weights);
                let deviation = (&values - mean).mapv(|x| x * x).dot(&weights).sqrt();
                let short = condensed(&values, &weights, mean, deviation);
                let mass: f64 = short.iter().map(|(_, weight)| weight).sum();
                assert!((mass - 1.0).abs() < 1e-12);
                assert!(short.iter().all(|&(_, weight)| weight > 0.0));
                let logistic = |eta: f64| 1.0 / (1.0 + (-eta).exp());
                let full = values.mapv(logistic).dot(&weights);
                let found: f64 = short.iter().map(|&(eta, weight)| weight * logistic(eta)).sum();
                assert!(
                    (found - full).abs() < tolerance,
                    "spread {spread}, sign {sign}: {found}, not {full}"
                );
            }
        }
        let point = condensed(&Array1::from_elem(nodes, 0.7), &weights, 0.7, 0.0);
        assert_eq!(point, vec![(0.7, 1.0)]);
    }
}

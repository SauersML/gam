//! Laws the declared-law anchor tests anchor on: a Gauss–Hermite law, on which
//! the anchor is the closed form to quadrature tolerance, and a skewed
//! two-component law nothing Gaussian describes.

use crate::latent_anchor::AnchorGridOwned;

/// Gauss–Hermite nodes and weights for the standard normal law, `m` points:
/// the finite law on which the anchor IS the Gaussian closed form to
/// quadrature tolerance. Nodes ascend, weights sum to one.
///
/// The workspace's one rule, [`gam_math::quadrature::standard_normal_gauss_hermite_rule`],
/// split into its node and weight columns.
pub(crate) fn gauss_hermite_probabilists(m: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    gam_math::quadrature::standard_normal_gauss_hermite_rule(m)
        .map(|rule| rule.into_iter().unzip())
        .map_err(|error| error.to_string())
}

/// A deliberately skewed two-component law on 41 nodes.
pub(crate) fn skewed_grid() -> AnchorGridOwned {
    let nodes: Vec<f64> = (0..41).map(|k| -2.5 + 0.15 * k as f64).collect();
    let raw: Vec<f64> = nodes
        .iter()
        .map(|&u| {
            (-0.5 * ((u + 0.9) / 0.5).powi(2)).exp()
                + 0.35 * (-0.5 * ((u - 1.4) / 0.9).powi(2)).exp()
        })
        .collect();
    let total: f64 = raw.iter().sum();
    AnchorGridOwned::new(nodes, raw.into_iter().map(|w| w / total).collect())
}

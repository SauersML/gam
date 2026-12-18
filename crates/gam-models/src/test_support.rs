//! Laws the declared-law anchor tests anchor on: a Gauss–Hermite law, on which
//! the anchor is the closed form to quadrature tolerance, and a skewed
//! two-component law nothing Gaussian describes.

use crate::custom_family::{CustomFamilyBlockPsiDerivative, build_embedded_dense_psi_operator};
use crate::latent_anchor::AnchorGridOwned;
use ndarray::Array2;

/// A block whose design moves by the matrix `first` along its hyperparameter `axis`, and `first` by
/// `second[b]` along its hyperparameter `b`. A matrix left out is zero, and no penalty moves.
pub(crate) fn design_derivative(
    axis: usize,
    first: Array2<f64>,
    second: Vec<Array2<f64>>,
) -> CustomFamilyBlockPsiDerivative {
    let width = first.ncols();
    let own = second.get(axis).cloned().unwrap_or_else(|| Array2::zeros(first.dim()));
    let others = second.into_iter().enumerate().filter(|&(other, _)| other != axis).collect();
    let operator =
        build_embedded_dense_psi_operator(&first, &own, Some(&others), 0..width, width, axis)
            .expect("matrices of one shape");
    CustomFamilyBlockPsiDerivative {
        implicit_operator: Some(operator),
        implicit_axis: axis,
        implicit_group_id: Some(0),
        ..CustomFamilyBlockPsiDerivative::default()
    }
}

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

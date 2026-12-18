//! The exact-joint setup of every family with several linear predictors: the
//! location-scale families (mean and noise, threshold and log-sigma) and the
//! marginal slopes (marginal index and slope).
//!
//! The spatial optimizer walks `theta = [rho, psi]`. The seeds and data-aware
//! bounds of `psi` are those of the predictors one after the other, the seed
//! projected onto the bounds. Families differ in the row likelihood and in what
//! a predictor means, not in this.

use crate::fit_orchestration::drivers::{
    ExactJointHyperSetup, spatial_length_scale_term_indices,
};
use gam_terms::smooth::{SpatialSearchBox, TermCollectionSpec};
use ndarray::{Array1, ArrayView2};

/// The exact-joint hyperparameter setup of a location-scale fit: the ρ seed and
/// the ρ domain the caller derived over every block that owns a ρ coordinate
/// (#2812, `realized_blocks_rho_domain`), and the κ coordinates and their
/// bounds from the data.
pub(crate) fn build_location_scale_exact_joint_setup(
    data: ArrayView2<'_, f64>,
    blocks: &[&TermCollectionSpec],
    rho0: Array1<f64>,
    rho_lower: Array1<f64>,
    rho_upper: Array1<f64>,
) -> Result<ExactJointHyperSetup, gam_terms::basis::BasisError> {
    let terms: Vec<Vec<usize>> =
        blocks.iter().map(|spec| spatial_length_scale_term_indices(spec)).collect();
    let blocks: Vec<(&TermCollectionSpec, &[usize])> =
        blocks.iter().copied().zip(terms.iter().map(Vec::as_slice)).collect();
    let search = SpatialSearchBox::new(data, &blocks)?;
    Ok(ExactJointHyperSetup::new(rho0, rho_lower, rho_upper, search))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_terms::basis::{CenterStrategy, MaternBasisSpec, MaternIdentifiability, MaternNu};
    use gam_terms::smooth::{ShapeConstraint, SmoothBasisSpec, SmoothTermSpec};
    use ndarray::{Array2, array};

    /// Build a single-term spec carrying a 1-D Matérn smooth whose learned
    /// (`Auto`) length scale is seeded at `length_scale`. Such a term supports
    /// outer hyper-optimization (an explicit `Fixed` scale would be pinned,
    /// gam#3020) and
    /// contributes exactly one log(kappa) coordinate, so a two-block setup over
    /// `[block_a, block_b]` has a fully predictable κ layout: one coordinate per
    /// block, block A before block B.
    fn one_term_block(name: &str, feature_col: usize, length_scale: f64) -> TermCollectionSpec {
        TermCollectionSpec {
            linear_terms: vec![],
            random_effect_terms: vec![],
            smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
                name: name.to_string(),
                basis: SmoothBasisSpec::Matern {
                    feature_cols: vec![feature_col],
                    spec: MaternBasisSpec {
                        periodic: None,
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 4 },
                        length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(length_scale),
                        nu: MaternNu::FiveHalves,
                        include_intercept: false,
                        identifiability: MaternIdentifiability::CenterSumToZero,
                        aniso_log_scales: None,
                    },
                    input_scale: None,
                },
                shape: ShapeConstraint::None.into(),
            }],
            level: Default::default(),
        }
    }

    /// The order in which every family with two predictors indexes its exact Hessian products:
    /// `θ = [ρ | ψ of the first predictor | ψ of the second]`, with each ρ inside the range its
    /// caller derived (#2902).
    #[test]
    fn exact_joint_block_layout_parity_across_families() {
        // Two distinct 1-D feature columns so each block's geometry — and hence
        // its data-aware κ seed/bounds — differs, making block-order errors
        // observable rather than masked by identical coordinates.
        let mut data = Array2::<f64>::zeros((6, 2));
        let col0 = array![0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
        let col1 = array![-2.0, -1.0, 0.0, 1.0, 3.0, 5.0];
        data.column_mut(0).assign(&col0);
        data.column_mut(1).assign(&col1);

        // Block A plays the location predictor (GAMLSS mean / survival
        // threshold), block B the scale predictor (GAMLSS noise / survival
        // log-sigma). Distinct length scales give distinct κ seeds.
        let block_a = one_term_block("loc", 0, 0.5);
        let block_b = one_term_block("scale", 1, 2.0);

        // A non-trivial rho seed in penalty order so the head slice is checked,
        // not just the κ tail, on a domain whose first upper edge the seed passes.
        let rho0 = array![0.3, -0.7];
        let rho_lower = array![-1.0, -1.0];
        let rho_upper = array![0.1, 2.0];

        let setup = build_location_scale_exact_joint_setup(
            data.view(),
            &[&block_a, &block_b],
            rho0.clone(),
            rho_lower.clone(),
            rho_upper.clone(),
        )
        .expect("two-block isotropic-scale geometry");

        assert_eq!((setup.rho_dim(), setup.log_kappa_dim(), setup.auxiliary_dim()), (2, 2, 0));
        let alone = [&block_a, &block_b].map(|block| {
            let terms = spatial_length_scale_term_indices(block);
            SpatialSearchBox::new(data.view(), &[(block, &terms[..])]).expect("a box")
        });
        let [first, second] = &alone;
        let joined = |rho: &Array1<f64>, a: &Array1<f64>, b: &Array1<f64>| {
            Array1::from_iter(rho.iter().chain(a).chain(b).copied())
        };
        assert_eq!(setup.theta0(), array![0.1, -0.7, -0.5_f64.ln(), -2.0_f64.ln()]);
        assert_eq!(setup.lower(), joined(&rho_lower, &first.lower, &second.lower));
        assert_eq!(setup.upper(), joined(&rho_upper, &first.upper, &second.upper));
        assert_ne!(first.lower, second.lower, "the order of the blocks can be seen");
    }
}

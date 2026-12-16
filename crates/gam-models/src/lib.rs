#[macro_use]
mod macros;
#[cfg(test)]
mod matern_collapse_1629_tests;
#[cfg(test)]
mod test_support;

pub use gam_problem::{bail_dim_custom, bail_invalid_estim};

/// Distribution functions.
pub mod probability {
    pub use gam_math::probability::*;
}

/// Quadrature rules.
pub mod quadrature {
    pub use gam_solve::quadrature::*;
}

/// Fit results, penalty specs and their finite-value checks.
pub mod model_types {
    pub use gam_solve::model_types::*;
    pub(crate) use gam_problem::validate_all_finite_estimation;
    pub use gam_problem::ensure_finite_scalar_estimation;
}

pub mod inference;
pub mod fit_orchestration;
pub mod fit_request;
pub mod report;
pub mod response_geometry;

pub mod bernoulli_link;
pub mod binomial_multi;
pub mod block_layout;
pub mod bms;
pub mod cell_moment_family;
pub mod coefficient_law;
pub mod cubic_cell_kernel;
pub mod gpu_kernels;
pub mod custom_family;
pub(crate) mod exact_mode_branch;
pub mod family_runtime;
pub(crate) mod fnv1a;
pub mod gamlss;
pub mod inverse_link;
pub(crate) mod latent_anchor;
pub mod latent_outer;
pub(crate) mod latent_law_compression;
pub(crate) mod location_scale_engine;
pub mod marginal_slope_orthogonal;
pub mod marginal_slope_shared;
pub mod monotone_root;
pub mod multinomial;
pub mod multinomial_posterior;
pub mod multinomial_predictive;
pub(crate) mod multinomial_reml;
pub use multinomial_reml::{MultinomialFamily, MultinomialLogitRowProgram};
pub mod outer_subsample;
pub mod parameter_block;
pub mod penalized_projection;
pub mod penalized_vector_glm;
pub(crate) mod row_kernel;
pub mod scale_design;
pub mod sigma_link;
pub mod spatial_psi_bridge;
pub mod survival;
pub mod transformation_normal;
pub mod vector_response;
pub mod wiggle;

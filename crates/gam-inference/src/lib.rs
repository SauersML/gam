pub use gam_data as data;
pub use gam_solve::inference::alo;
pub mod certificate_impls;
pub mod certificates;
pub mod coefficient_layout;
pub mod debiased_functional;
pub use gam_problem::diagnostics;
pub use gam_problem::dispersion_cov;
pub mod difference_smooth;
pub mod effects;
pub mod fisher_rao;
pub use gam_terms::inference::higher_order;
pub mod hmc_io;
pub mod interval_reference;
pub use gam_terms::inference::lawley;
pub use hmc_io as hmc;
pub mod model_comparison;
pub mod partial_dependence;
pub use gam_solve::inference::{pg_gate_evidence, pg_moments};
pub mod gpu_polya_gamma;
pub mod polya_gamma;
pub mod posterior;
pub use gam_models::inference::{
    ctn, full_conformal, full_conformal_glm, generative, model, model_extension,
    model_payload_builders, predict_io,
};
pub use gam_terms::inference::formula_dsl;
pub mod probability;
pub mod quadrature;
pub use gam_solve::inference::residual_factor;
pub mod rho_posterior;
pub use gam_solve::inference::riesz;
pub use gam_solve::row_sampling_measure as row_measure;
pub mod row_metric;
pub mod sample;
pub mod shared_precision;
pub mod skovgaard;
pub use gam_terms::inference::smooth_test;
pub use gam_terms::inference::structure_evidence;
pub mod truncated_gaussian;

/// Register the two computations that `gam-solve` reaches through hooks: the block correction of
/// the smoothing criterion and the check of the smoothing parameters' posterior. A fit that needs
/// one of them is refused without it. Only the first call has effect.
pub fn register_fit_hooks() {
    drop(gam_problem::laplace_sampler_contract::set_laplace_marginal_corrector(
        Box::new(hmc_io::HmcIoLaplaceMarginalCorrector),
    ));
    drop(gam_problem::rho_posterior::set_rho_posterior_escalator(
        Box::new(rho_posterior::HmcIoRhoPosteriorEscalator),
    ));
}

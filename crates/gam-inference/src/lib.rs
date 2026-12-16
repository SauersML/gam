// The encoded-dataset layer was hoisted into the `gam-data` foundation crate
// and is re-exported at the crate root as `gam::data`. It used to live here as
// `inference::data`, and a large body of integration tests (plus any external
// consumer) still names `gam::inference::data`. Keep that path valid by
// aliasing the relocated crate so the extraction does not silently drop a
// public module path it inherited.
pub use gam_data as data;

// `alo` descended into gam-solve (#1521): genuine REML-evidence numerics whose
// deps are all ≤ gam-solve. Re-exported here so `gam::inference::alo` (named by
// gam-predict/gam-inference conformal, model_comparison, the CLI) resolves
// unchanged.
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
// `hmc_io` is the post-rename home of the NUTS/HMC engine that integration
// tests and downstream callers still reach as `inference::hmc`. Keep that path
// resolvable alongside the crate-root `gam::hmc` alias.
pub use gam_terms::inference::lawley;
pub use hmc_io as hmc;
pub mod model_comparison;
pub mod partial_dependence;
// #1521: pg_gate_evidence/pg_moments descended into gam-solve (reached downward
// by gam_sae::structure_harvest); re-exported here so `gam::inference::{
// pg_gate_evidence, pg_moments}` resolves unchanged.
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
// `residual_factor` descended into gam-solve (#1521): the structured-residual
// covariance estimator (#974) whose deps are all ≤ gam-solve (`gam_problem::RowMetric`
// + `gam-linalg`). Re-exported here so `gam::inference::residual_factor` (named by
// `tests/identifiability/misc/structured_residual_974.rs`) resolves unchanged.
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

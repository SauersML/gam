//! `gam` is a formula-first generalized additive model engine.
//!
//! Models are specified with a Wilkinson-style formula DSL and fit by
//! REML / LAML over Gaussian, binomial, Poisson, and Gamma GLMs, plus
//! location-scale, survival, marginal-slope, and response-geometry
//! extensions. Smoothing parameters are selected automatically;
//! posterior sampling is exact for GLMs and survival models (Hamiltonian Monte
//! Carlo) and draws from the Gaussian Laplace approximation elsewhere.
//!
//! ## Other front ends
//!
//! - **CLI (`gam`)**: fit, predict, report, diagnose, sample, generate
//!   (the `gam-cli` crate).
//! - **Python (`gamfit`)**: PyO3 bindings (the `gam-pyffi` crate). See
//!   <https://gamfit.readthedocs.io/>.
//!
//! ## Smooth zoo
//!
//! Univariate P-splines, multivariate thin-plate, Matérn, and Duchon
//! radial bases, tensor products, and a family of **geometric smooths**
//! for predictor spaces that are not flat ℝᵈ:
//!
//! - 1-D cyclic / periodic B-splines and periodic Duchon
//! - Tensor products with one or more periodic margins (cylinder,
//!   torus, Möbius)
//! - Intrinsic S² smooths (Wahba reproducing kernel + spherical
//!   harmonics)
//! - Boundary-conditioned (clamped / anchored) 1-D B-splines
//!
//! `scripts/geometric_shapes_demo.py` showcases six topologies
//! (trefoil knot, latent-free loop, wobbly cylinder, lumpy sphere,
//! bumpy torus, Möbius strip) recovered from noisy 3-D point clouds,
//! including a self-validating quality report against analytic truth.
//!
//! ## Crate layout
//!
//! - [`families`] — likelihoods + their analytic gradients / Hessians
//! - [`solver`] — PIRLS, REML/LAML, and the joint blockwise optimiser
//! - [`terms`] — formula terms, basis construction, smooth specs
//! - [`inference`] — prediction, posterior sampling, diagnostics
//! - [`linalg`] — faer ↔ ndarray bridges + numerics helpers
//! - [`gpu`] — runtime CUDA dispatch for hot linear algebra paths

#![warn(missing_docs)]

/// Joint latent event histories, reference populations, and forecasting.
pub use gam_event_history as event_history;

/// The Rust getting-started guide, compiled as a doc test.
#[doc = include_str!("../docs/rust-library-surface.md")]
pub mod getting_started {
    pub use crate::fit_from_formula;
}

/// Register the engine's cross-crate hooks (GPU dispatch, the higher-order
/// LAML corrector, the rho-posterior escalator). Idempotent: only the first
/// call has effect. [`fit_from_formula`], [`fit_from_formula_with_notes`] and
/// [`fit_model`] do this themselves. A program that calls lower-level fits
/// calls this first.
///
/// Parallelism needs no setup. Every entry point runs its computation on the
/// process's own worker pool through [`parallel::install`], which builds the
/// pool on first use — sized by `RAYON_NUM_THREADS` when set, otherwise by the
/// available parallelism — and builds a fresh one in a `fork()`ed child. gam
/// never builds rayon's global pool, which a forked child could not rebuild.
/// It also keeps ndarray's dense products on the calling pool worker instead of
/// `matrixmultiply`'s own thread tree
/// ([`parallel::confine_matrixmultiply_to_the_pool`]), which a forked child
/// could not use either; that has to happen before the process's first
/// product, so it is done here, first.
///
/// faer's process-global parallelism is deliberately left alone (#2627). gam's
/// factorizations and products pass their degree to faer per call
/// (`gam_linalg::faer_ndarray::{decomposition_parallelism, pool_parallelism}`),
/// so a fit does not depend on how many threads the pool has, and gam sets no
/// policy another faer user in the process would inherit.
pub fn init_parallelism() {
    parallel::confine_matrixmultiply_to_the_pool();
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        gam_linalg::gpu_hook::register_gpu_dispatch(Box::new(
            crate::gpu::linalg_dispatch::CudaGemmDispatch,
        ));
        // Register the deterministic block-local higher-order LAML corrector
        // and the post-fit rho-posterior escalator into their neutral
        // problem-tier contracts. The former uses paired Gauss-Hermite rules,
        // not sampled draws: its value, analytic rho derivative, and numerical
        // error certificate are all deterministic functions of the fit.
        drop(
            gam_problem::laplace_sampler_contract::set_laplace_marginal_corrector(Box::new(
                gam_inference::hmc_io::HmcIoLaplaceMarginalCorrector,
            )),
        );
        drop(gam_problem::rho_posterior::set_rho_posterior_escalator(
            Box::new(gam_inference::rho_posterior::HmcIoRhoPosteriorEscalator),
        ));
    });
}

/// Fit `formula` on `data`.
pub fn fit_from_formula(
    formula: &str,
    data: &data::EncodedDataset,
    config: &FitConfig,
) -> Result<FitResult, WorkflowError> {
    init_parallelism();
    gam_models::fit_orchestration::fit_from_formula(formula, data, config)
}

/// [`fit_from_formula`], with what the fit chose by itself.
pub fn fit_from_formula_with_notes(
    formula: &str,
    data: &data::EncodedDataset,
    config: &FitConfig,
) -> Result<FormulaFitResult, WorkflowError> {
    init_parallelism();
    gam_models::fit_orchestration::fit_from_formula_with_notes(formula, data, config)
}

/// Fit a request, for example one from [`materialize`].
pub fn fit_model(request: FitRequest<'_>) -> Result<FitResult, WorkflowError> {
    init_parallelism();
    gam_models::fit_orchestration::fit_model(request)
}

#[cfg(test)]
mod hook_tests {
    /// Without the hooks a fit has another criterion than the program's.
    #[test]
    fn a_fit_registers_the_hooks() {
        let rows = (0..20)
            .map(|i| csv::StringRecord::from(vec![i.to_string(), (i * i % 7).to_string()]))
            .collect();
        let headers = vec!["x".to_string(), "y".to_string()];
        let data = crate::encode_recordswith_inferred_schema(headers, rows).expect("the data");
        let fit = crate::fit_from_formula("y ~ x", &data, &crate::FitConfig::default());
        assert!(fit.is_ok());
        assert!(gam_linalg::gpu_hook::gpu_dispatch().is_some());
        assert!(gam_problem::laplace_sampler_contract::laplace_marginal_corrector().is_some());
        assert!(gam_problem::rho_posterior::rho_posterior_escalator().is_some());
    }
}

pub use gam_geometry as geometry;
pub use gam_gpu as gpu;
pub use gam_identifiability as identifiability;
pub use gam_inference as inference;
pub use gam_linalg as linalg;
pub use gam_models as families;
pub use gam_models::fit_request as config_resolve;
pub use gam_models::report;
/// Prediction, uncertainty propagation, posterior bands, and conformal calibration.
pub use gam_predict as predict;
pub use gam_problem::types;
pub use gam_runtime::{parallel, resource, warm_start};
pub use gam_solve::{model_types, psis};
/// Estimation: PIRLS, REML/LAML and the outer optimizer, plus the formula-level
/// fit orchestration that sits above them.
pub mod solver {
    pub use gam_models::fit_orchestration;
    pub use gam_solve::*;
}
/// Smooth-term construction.
pub mod terms {
    pub use gam_terms::*;
}
/// Finite-difference harness, fixtures and reference-tool runners for the tests.
pub use gam_test_support as test_support;
pub use gam_test_support::gam_binary;

pub use gam_data as data;
pub use gam_data::{encode_recordswith_inferred_schema, load_csvwith_inferred_schema};
pub use gam_linalg::{faer_ndarray, matrix, utils};
pub use gam_problem::{
    ErrorCategory, FailureCategory, InverseLink, SeparableCellMeasure, StandardLink,
    TerminalInnerModeEvidence, checked_exp_log_strength, checked_log_strength,
};
pub use gam_runtime::resource::{MatrixMaterializationError, ResourcePolicy};
pub use geometry::{
    CircleManifold, EuclideanManifold, GeometryError, GeometryResult, ProductManifold,
    RiemannianManifold, RiemannianObjective, RiemannianTrustRegion, SpdManifold, SphereManifold,
    StiefelManifold, TorusManifold,
};
pub use inference::hmc_io as hmc;
pub use inference::{generative, model_comparison, probability, quadrature, sample};
pub use solver::{
    estimate, gaussian_reml, mixture_link, pirls, progress_log, topology_selector,
};
pub use terms::{basis, construction, term_builder};

/// Smooth-term specs and designs, plus the drivers that fit a term collection.
pub mod smooth {
    pub use crate::terms::smooth::*;
    pub use gam_models::fit_orchestration::drivers::{
        CurvatureInference, FittedTermCollectionWithSpec, SmoothLrCorrection, SmoothLrPValue,
        SmoothLrProfiledScale, SmoothLrReferenceDf, SmoothLrReferenceSource, SmoothLrSelection,
        SmoothLrSelectionDecline, SmoothLrUnavailable, SmoothTermLrInference, SmoothTermLrReport,
        SmoothTermLrUnavailable, SpatialLengthScaleOptimizationTiming,
        build_term_collection_designs_and_freeze_joint, build_term_collection_designs_joint,
        curvature_inference_forspec, fit_term_collection_forspec,
        fit_term_collection_with_coefficient_groups,
        fit_term_collection_with_coefficient_groups_and_penalty_block_gamma_priors,
        fit_term_collection_with_penalty_block_gamma_priors,
        fit_term_collectionwith_spatial_length_scale_optimization, get_constant_curvature_kappa,
        smooth_term_lr_inference_forspec, smooth_term_lr_unavailable_forspec,
    };
}

pub use families::custom_family;
pub use families::gamlss;
pub use families::transformation_normal;
pub use gam_models::fit_orchestration::{
    BernoulliMarginalSlopeFitRequest, CtnStage1Recipe, DispersionLocationScaleFitResult, FitConfig,
    FitRequest, FitResult, FormulaFitResult, MaterializedModel, ResidualCascadeSignature,
    StandardFitRequest, StandardFitResult, SurvivalLocationScaleFitResult,
    SurvivalTransformationFitResult, WorkflowError, fit_residual_cascade_from_formula,
    fit_spline_scan_from_formula, materialize, residual_cascade_fast_path,
    residual_cascade_structural_signature, resolve_family,
};

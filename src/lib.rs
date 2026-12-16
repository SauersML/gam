//! `gam` is a formula-first generalized additive model engine.
//!
//! Models are specified with a Wilkinson-style formula DSL and fit by
//! REML / LAML over Gaussian, binomial, Poisson, and Gamma GLMs, plus
//! location-scale, survival, marginal-slope, and response-geometry
//! extensions. Smoothing parameters are selected automatically;
//! posterior sampling uses NUTS where supported with a Gaussian Laplace
//! fallback elsewhere.
//!
//! ## Two interfaces
//!
//! - **Rust CLI (`gam`)** — fit, predict, report, diagnose, sample,
//!   generate. Built from `src/main.rs`.
//! - **Python library (`gamfit`)** — PyO3 bindings on top of this
//!   crate. See <https://gamfit.readthedocs.io/>.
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

/// A compiled copy of the [Rust getting-started guide](crate::getting_started).
///
/// Its documentation is sourced from the repository guide so the example is
/// checked as a rustdoc test; the module also exposes the formula-fit entry
/// point used by that example.
#[doc = include_str!("../docs/rust-library-surface.md")]
pub mod getting_started {
    pub use crate::fit_from_formula;
}

// `config_resolve` was extracted from `src/main/` so the CLI driver and the
// Python FFI (gam-pyffi) can share the same JSON → FitConfig resolver; pull
// the current crate in under the `gam` alias so the file can keep using
// `gam::…` paths and stay drop-in for both compilation units.
extern crate self as gam;


/// Register the engine's cross-crate hooks (GPU dispatch, the higher-order
/// LAML corrector, the rho-posterior escalator). Idempotent: only the first
/// call has effect. [`fit_from_formula`], [`fit_from_formula_with_notes`] and
/// [`fit_model`] do this themselves. A program that calls lower-level fits calls
/// this first, because without the hooks they leave the corrections out.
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
    /// Without the hooks a fit silently has another criterion than the program's.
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

pub use gam_config as config_resolve;
pub use gam_runtime::parallel;
pub use gam_geometry as geometry;
pub use gam_gpu as gpu;
pub use gam_identifiability as identifiability;
pub use gam_inference as inference;
pub use gam_linalg as linalg;
pub use gam_models as families;
/// Prediction, uncertainty propagation, posterior bands, and conformal calibration.
///
/// The implementation lives in the upper-layer `gam-predict` crate and is exposed
/// as a namespace instead of flattening its large API into the `gam` crate root.
pub use gam_predict as predict;
pub mod model_types;
pub use gam_report as report;
/// Lower-layer Pareto-smoothed importance-sampling primitive. Self-contained
/// (no solver/inference deps); descended into `gam-solve` (#1521) and
/// re-exported here so existing `crate::psis` / `gam::psis` callers (including
/// `inference::{rho_posterior, model_comparison}`) resolve it downward.
pub use gam_solve::psis;
/// `gam::solver` — the estimation-engine public surface.
///
/// Almost everything is the `gam-solve` crate, re-exported wholesale. The one
/// exception is `gam::solver::fit_orchestration`: the fit/predict orchestration
/// layer (`FitConfig`, `FitResult`, `fit_model`, `fit_from_formula`,
/// `materialize`, `WorkflowError`, …) used to live in the solver, but the #1521
/// carve lifted it up into `gam-models` (which sits ABOVE `gam-solve`, so
/// `gam-solve` cannot host it without inverting the dependency). The CLI↔FFI
/// fit-parity and warm-start regression tests still import it as
/// `gam::solver::fit_orchestration::{…}`, so preserve that path by shadowing the
/// (absent) glob entry with a compat module re-exporting the relocated layer.
pub mod solver {
    pub use gam_solve::*;
    /// Compatibility namespace for the high-level fit orchestration API.
    pub mod fit_orchestration {
        pub use gam_models::fit_orchestration::*;
    }
}
/// Smooth-term construction.
pub mod terms {
    pub use gam_terms::*;
}
/// Shared test-support helpers (FD harness, fixtures, reference-tool + CLI
/// harnesses) carved into the `gam-test-support` crate under #1521 so the
/// workspace's other crates can reach them cross-crate. Re-exported here as
/// `gam::test_support` (and the `gam_binary!` macro below) so the integration
/// tests under `tests/` keep their `gam::test_support::*` / `gam::gam_binary!`
/// paths unchanged. The `assert_central_difference_array!` derivative-check
/// macro is used only by in-crate `#[cfg(test)]` unit tests, which call it
/// through its defining-crate path
/// `gam_linalg_test_support::assert_central_difference_array!` (it lives in that
/// dev-only leaf so crates needing it no longer pull the model layer into their
/// test builds), so it is intentionally NOT re-exported onto the public surface.
pub use gam_test_support as test_support;
pub use gam_test_support::gam_binary;
pub mod types;

pub use gam_data as data;
pub use gam_data::{encode_recordswith_inferred_schema, load_csvwith_inferred_schema};
pub use geometry::{
    CircleManifold, EuclideanManifold, GeometryError, GeometryResult,
    GrassmannManifold, ManifoldSpec, ProductManifold, RiemannianManifold, RiemannianObjective,
    RiemannianTrustRegion, SpdManifold, SphereManifold, StiefelManifold, TorusManifold,
};
pub use gpu::GpuPolicy;
pub use inference::{
    alo, generative, higher_order, model_comparison, polya_gamma, probability, quadrature,
    rho_posterior, sample, smooth_test,
};
// The NUTS/HMC engine module was renamed `inference::hmc` -> `inference::hmc_io`.
// Its public types/functions (NutsConfig, NutsResult, FamilyNutsInputs,
// run_nuts_sampling_flattened_family, ...) are still consumed as `gam::hmc::*`
// by the sampling integration tests and downstream callers, so keep that path
// stable by re-exporting the renamed module under its old name.
pub use gam_linalg::{faer_ndarray, matrix, utils};
pub use inference::hmc_io as hmc;
// #931-#935 criterion calculus: the profiled-criterion abstraction
// (CriterionAtom) that kills the objective↔gradient
// desync class. Exposed as the staged public criterion-calculus interface it is
// designed to be; the #935 calculus that consumes it inside the inner REML path
// lands per the module's Migration law (one term per pass, FD-verified, old code
// deleted in the same commit). `PenaltySubspaceTrace` is the #901 spectral kernel.
pub use solver::estimate::reml::atoms::{
    BetaChannel, CriterionAtom, JeffreysLogdetAtom, PenaltyQuadAtom, StratumFingerprint,
    ThetaDirection,
};
pub use solver::estimate::reml::reml_outer_engine::PenaltySubspaceTrace;
pub use gam_problem::{
    DeclaredHessianForm, Derivative, EfsEval, ErrorCategory, FailureCategory,
    HessianMaterialization,
    HessianOperator,
    HessianValue, IndexedResponseError, ObjectiveEvalError, OuterEval, OuterStrategyError,
    SeparableCellMeasure, TerminalInnerModeEvidence, checked_exp_log_strength,
    checked_log_strength,
};
pub use gam_runtime::resource::{
    ByteLruCache, DerivativeStorageMode, MaterializationPolicy, MatrixMaterializationError,
    ProblemHints, ResidentBytes, ResourcePolicy,
};
// Also keep the module path `gam::resource::…` reachable (it was previously
// `gam::resource`, before the move into the `gam-runtime` foundation crate).
// Integration tests and downstream code import the policy surface by module
// path (e.g. `gam::resource::STRICT_POLICY_NROWS_THRESHOLD`, which is not in
// the flattened re-export above); mirror the `warm_start` module re-export
// below so both the flattened items and the module path stay stable.
pub use gam_runtime::resource;
// The warm-start store (WarmStartStore, Fingerprinter, StoreOptions, ...) was
// relocated into the `gam-runtime` foundation crate. It was previously reachable
// as `gam::warm_start`; keep that path stable by re-exporting the module from
// the crate that now owns it (a normal, non-cyclic dependency).
pub use gam_runtime::warm_start;
pub use gam_spec::{InverseLink, StandardLink};
pub use gam_problem::outer_subsample::{OuterScoreSubsample, RowSet, WeightedOuterRow};
// #986 frontier ρ-scaling: the per-atom decoupled EFS outer engine. `run_outer`
// auto-routes to it at frontier rho dimension.
pub use solver::estimate::reml::per_atom_efs::{PerAtomEfsConfig, run_per_atom_efs};
pub use solver::{
    estimate, gaussian_reml, mixture_link, pirls, progress_log, seeding, topology_selector,
};
pub use terms::{basis, construction, term_builder};

/// `gam::smooth` — the smooth-term public surface.
///
/// The basis/term-spec machinery lives in `gam_terms::smooth`; the
/// term-collection **design builders** (`build_term_collection_design` and the
/// joint variants) were relocated to `gam_models::fit_orchestration::drivers`
/// in the #1521 carve. Re-export both here so the long-standing public path
/// `gam::smooth::build_term_collection_design` — used by the design/predict call
/// sites and ~300 integration tests — keeps resolving after the move.
pub mod smooth {
    pub use crate::terms::smooth::*;
    // `build_term_collection_design` is re-exported by the `crate::terms::smooth`
    // glob above (it now lives in `gam_terms::smooth::term_design`). The
    // term-collection *fit/design drivers* — the joint builders, the per-spec
    // fit/curvature/LR-inference entry points, the coefficient-group and
    // penalty-block-gamma-prior fit variants, the spatial length-scale optimizer
    // (and its timing record), the fixed-κ profiled-REML score, and the
    // constant-curvature κ accessor — stayed in (or descended to)
    // `gam_models::fit_orchestration::drivers` in the #1521 carve and are NOT
    // surfaced by the `gam_terms::smooth` glob. Name them here so the
    // long-standing flat `gam::smooth::{…}` paths — imported across the
    // inference/curvature/coefficient-group integration tests — keep resolving.
    pub use gam_models::fit_orchestration::drivers::{
        CurvatureInference, FittedTermCollectionWithSpec, SmoothLrCorrection,
        SmoothLrProfiledScale, SmoothLrReferenceDf, SmoothLrReferenceSource, SmoothLrSelection,
        SmoothLrPValue, SmoothLrSelectionDecline, SmoothLrUnavailable, SmoothTermLrInference,
        SmoothTermLrReport, SmoothTermLrUnavailable, SpatialLengthScaleOptimizationTiming,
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
pub use families::protocol::{LatentScoreSemantics, MarginalSlopeCalibrationProtocol};
pub use families::transformation_normal;
pub use gam_models::fit_orchestration::{
    BernoulliMarginalSlopeFitRequest, BinomialLocationScaleFitRequest,
    CtnStage1Recipe, DispersionLocationScaleFitRequest, DispersionLocationScaleFitResult,
    FitConfig, FitRequest, FitResult, FormulaFitResult, GaussianLocationScaleFitRequest,
    LatentBinaryFitRequest, LatentSurvivalFitRequest, LinkWiggleConfig, MaterializedModel,
    PreparedSurvivalTimeStack, ResidualCascadeInputs, ResidualCascadeSignature, SplineScanInputs,
    StandardBinomialWiggleConfig, StandardFitRequest, StandardFitResult,
    SurvivalLocationScaleFitRequest, SurvivalLocationScaleFitResult,
    SurvivalMarginalSlopeFitRequest, SurvivalTransformationFitRequest,
    SurvivalTransformationFitResult, SurvivalTransformationTermSpec,
    TransformationNormalFitRequest, WorkflowError, fit_residual_cascade_from_formula, fit_spline_scan_from_formula, is_binary_response,
    materialize, prepare_survival_time_stack, residual_cascade_fast_path,
    residual_cascade_structural_signature, resolve_family,
    resolve_offset_column, resolve_weight_column, response_column_kind, spline_scan_fast_path,
};
pub use gpu::GpuDeviceInfo;

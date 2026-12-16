//! Penalized fits and the search for their smoothing parameters.
//!
//! Called directly, without the `gam` crate, a fit whose smoothing criterion should carry the
//! block correction (#784) gets a correction of zero, unless one is registered through
//! `gam_problem::laplace_sampler_contract::set_laplace_marginal_corrector`. `gam` registers it.

pub mod active_set;
pub mod arrow_schur;
pub mod constrained_gaussian_reml;
pub mod constrained_posterior;
pub mod cone_reduction;
pub mod continuation_path;
pub mod estimate;
pub mod evidence;
pub mod exact_jet_objective;
pub mod gauge;
pub mod gaussian_marginal;
pub mod gaussian_reml;
pub mod gaussian_reml_multi_penalty;
pub mod glm_sufficient_lane;
pub mod gpu;
pub mod gpu_kernels;
pub mod inference;
pub mod inner_status;
pub mod line_average;
pub mod strength_average;
pub mod loop_guard;
pub mod mixture_link;
pub mod model_types;
pub mod objective_base;
pub mod parallel_strategy;
pub mod penalty_invariance;
pub mod persistent_warm_start;
pub mod pirls;
pub(crate) mod priority_selection;
pub mod profiled_rank_selection;
pub mod progress_log;
pub mod psi_gram_tensor;
pub mod psis;
pub mod quadrature;
pub mod rho_prior_eval;
pub mod residual_cascade;
pub mod rho_optimizer;
pub(crate) use gam_problem::bail_invalid_estim;
pub mod row_measure;
pub mod row_sampling_measure;
pub mod seeding;
pub mod segmented_gaussian_reml;
pub mod sensitivity;
pub mod spline_scan;
pub(crate) mod startup_stats;
pub mod structure_search;
pub mod topology_selector;
pub mod topology_stack_gaussian;
pub mod warm_start_artifact;
pub mod warm_start_transfer;

pub use evidence::{
    CircularGaussianFit2d, GaussianMixtureCertificate, GaussianMixtureConfig, GaussianMixtureFit,
    RingGaussianMixtureFit,
    StackingCertificate, StackingCheckpoint, StackingConfig, StackingError, StackingWeights,
    TopologyScoreScale, UnionStructure, solve_stacking_weights,
};
pub use topology_selector::{
    AdaptiveRungError, AdaptiveRungFailureStage, AdaptiveRungKind, AdaptiveRungOrderFailure,
    AutoTopologyKind, EvidenceCertification, Headline, HeldOutDensityProvider,
    MixtureRungFit, MixtureRungResult, PredictiveCandidateKind, PredictiveRaceCandidate,
    PredictiveRaceVerdict, RingOfClustersRungFit, RingOfClustersRungResult, STACKING_CV_FOLDS,
    STACKING_CV_SEED, TopologyAutoFitEvidence, TopologyAutoRankedFit, TopologyAutoSelector,
    TopologyAutoSelectorResult, TopologyCandidateEvidence, TopologyCandidateFailure,
    TopologyCandidateFailureStage, TopologyCandidateOutcome, TopologyCandidateRanked,
    TopologyCandidateSelectionResult, TopologyRaceParallelCandidate, TopologySelectionScoreKind,
    TopologySelectionScoreScale, adjudicate_predictive_race,
    deterministic_cv_folds_seeded, fit_free_cluster_rung,
    fit_ring_of_clusters_rung, run_topology_race_parallel,
    select_topology_candidate_lifecycle, select_topology_with_fit, tk_normalized_score,
};

/// Log-barrier settings for monotonicity-constrained coefficients.
pub use estimate::reml::reml_outer_engine::BarrierConfig;

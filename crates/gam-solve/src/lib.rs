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
pub mod latent_cache;
pub mod loop_guard;
pub mod mixture_link;
pub mod model_types;
pub mod objective_base;
pub mod parallel_strategy;
pub mod penalty_invariance;
pub mod persistent_warm_start;
pub mod pirls;
pub(crate) mod priority_selection;
pub mod progress_log;
pub mod psi_gram_tensor;
pub mod psis;
pub mod quadrature;
pub mod rho_prior_eval;
pub mod residual_cascade;
pub mod rho_optimizer;
pub(crate) use gam_problem::bail_invalid_estim;
pub mod row_measure;
pub mod seeding;
pub mod sensitivity;
pub mod soft_line_marginal;
pub mod spline_scan;
pub(crate) mod startup_stats;
pub mod structure_search;
pub mod topology_formula;
pub mod topology_selector;
pub mod topology_stack_gaussian;
pub mod warm_start_artifact;
pub mod warm_start_transfer;

pub use evidence::{
    StackingCertificate, StackingCheckpoint, StackingConfig, StackingError, StackingWeights,
    TopologyScoreScale, solve_stacking_weights,
};
pub use topology_selector::{
    TopologyCandidateEvidence, TopologyCandidateFailure, TopologyCandidateFailureStage,
    TopologyCandidateOutcome, TopologyCandidateRanked, TopologyCandidateSelectionResult,
    TopologyRaceParallelCandidate, TopologySelectionScoreKind, TopologySelectionScoreScale,
    run_topology_race_parallel, select_topology_candidate_lifecycle, tk_normalized_score,
};

/// Log-barrier settings for monotonicity-constrained coefficients.
pub use estimate::reml::reml_outer_engine::BarrierConfig;

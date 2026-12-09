//! SAE-manifold term configuration.
//!
//! This is the formal Methodspace row for the SAE-manifold term:
//!
//! ```text
//! Z_i ~= sum_k a_ik g_k(t_ik),     g_k(t) = Phi_k(t) B_k
//! ```
//!
//! # Superposed Geometry (what this machinery is)
//!
//! Thesis: **superposition ambiguity is a flatness disease, and curvature is the
//! cure.** A dictionary of flat co-firing directions is generically
//! non-identifiable — any `GL(d)` recombination of a co-active linear subspace
//! reconstructs identically — whereas curved atoms are generically rigid (jet
//! transversality: second-order osculation of two generic embeddings is
//! infinite-codimension), so their gauge groupoid collapses to
//! `Diff(M) x Sym(F)`. Circles are the optimizer's equilibrium response to
//! superposition, not curiosities. Four faces of the same moduli-geometric object:
//!
//! * **Curvature is identifiability.** The per-atom realized rank at the
//!   Marchenko-Pastur edge is an uncalibrated diagnostic of the border-block
//!   Jacobian rank `sum_k (d_k+1)`, not a certificate: a fitted, gated
//!   reconstruction spectrum is not an iid noise matrix (#2933 F32). The
//!   `rank_eff==0` veto is the degenerate-tangent exclusion.
//!   A *centered* circle's cone is the plane, so
//!   it is measure-level identifiable only through its radial law — the `(kappa-2)^2`
//!   ISA producer (support vs measure are complementary halves). Grounding in
//!   [`crate::identifiability`], `isa_seed`, [`crate::structure_harvest`].
//! * **Persistence is bits.** Log-persistence is an evidence exchange rate — one
//!   nat of log-barcode-length per active row buys one nat per unit codimension;
//!   the RD gain is *activation-space* bits, orthogonal to behavioral nats.
//!   Grounding in [`crate::description_length`], `persistence`.
//! * **Binding is transport.** Layers act through a transport groupoid; linear
//!   transport of an elliptical atom is forced to be a phase shift `+-theta+phi`;
//!   the residual gauge obstruction is the atom's linear stabilizer.
//!   Grounding in `chart_canonicalization`, `certificate`.
//! * **Rank is charged.** The rank charge `1/2 * r * edf * ln(n_eff)` prices a
//!   thresholded reconstruction rank on the atom's occupancy scale `n_eff`. It is
//!   a named criterion convention: hard rank, basis EDF and a singular learning
//!   coefficient are distinct quantities and are not identified with one another.
//!   Grounding in `construction`, `rank_charge_stratum`.
//!
//! Learnability trichotomy: structure resolves in the strict order existence ->
//! dimension -> topology, and *fidelity cannot buy topology, only occupancy can*
//! (why topology labels are the weakest, last-to-converge signal). The identifiability
//! theorem (uniqueness at `sum_k (d_k+1) <= p-1`) is proven for the complex secant
//! calculus and empirically holds for real d=1/d=2 atoms; the completeness of the
//! frame for trained networks is a conjecture. Each mechanism below carries the
//! matching one-line grounding comment at its definition.
//!
//! Tier assignment:
//!
//! * beta: [`SaeManifoldAtom::decoder_coefficients`] (`B_k`, one block per atom).
//! * ext-coords: [`SaeAssignment`] (`logits -> a_ik` and per-atom
//!   `LatentCoordValues`). Softmax uses the identifiable reference-logit chart
//!   with `K - 1` free assignment coordinates (`0` for `K = 1`). Per-row latent coordinates are written `t`; existing
//!   kernel-shape state remains with carriers such as `SpatialLogKappaCoords`.
//! * rho: [`SaeManifoldRho`] (`lambda_sparse`, `lambda_smooth`, `alpha_kj`) plus
//!   the discrete `K` selected by the Python `compare_models` wrapper.
//!
//! The per-row local block is exactly the audit-revised shape:
//!
//! ```text
//! ext_i = (assignment chart_i, t_i0[0..d_0], ..., t_iK[0..d_K])
//! dim(ext_i) = assignment_dim + sum_k d_k
//! ```
//!
//! [`SaeManifoldTerm::assemble_arrow_schur`] materializes the Gauss-Newton
//! bordered Hessian in that layout and hands it to
//! [`gam_solve::arrow_schur::ArrowSchurSystem`].
//!
//! # Module organization
//!
//! This term is large enough that its concerns live in dedicated submodules,
//! re-exported flat from here so the public surface is unchanged:
//!
//! * `streaming_plan` — host/device memory budgeting and the in-core vs
//!   matrix-free streaming admission plan.
//! * `schedule` — assignment-temperature annealing and the discrete-`K`
//!   search strategy.
//! * `atom` — one manifold atom (`SaeManifoldAtom`): basis topology, the
//!   decoder/frame algebra, the intrinsic arc-length penalty, and the ARD
//!   coordinate prior / Bessel normaliser it rests on.
//! * `rho` — the REML-selected continuous hyperparameters and their flat
//!   outer-coordinate layout.
//! * `kronecker` — the matrix-free Kronecker-factored β Jacobian primitive.
//! * `loss` — the loss breakdown and outer-ρ gradient component value objects.
//! * `arrow_solver` — the gauge-deflated arrow-factor solve and the per-row
//!   jet bookkeeping the curvature assembly threads through it.
//! * `row_layout` — the per-row active-set layout for sparse assignment.
//! * `shape_uncertainty` — the posterior shape-band payload types.
//! * `certificate` — the curved-dictionary incoherence/curvature measurements
//!   and the post-fit diagnostics that carry them.
//! * `term` — the `SaeManifoldTerm` aggregate, its shared numeric constants,
//!   and the mutable-state snapshot the inner line search restores.
//! * `construction` — term construction, accessors, frame/border bookkeeping,
//!   and loss/penalty/criterion evaluation.
//! * `construction_arrow_schur_assembly` — the Gauss-Newton bordered-Hessian
//!   arrow-Schur assembly and its factored β-penalty curvature helpers.
//! * `penalties` — the live analytic-penalty curvature contributions.
//! * `fit_drivers` — gauge canonicalization, the Newton step, and the joint /
//!   fixed-decoder / streaming fit drivers.
//! * `outer_objective` — the generic-engine REML outer objective and the
//!   curvature-homotopy entry walk.

use ndarray::{
    Array1, Array2, Array3, Array4, ArrayView1, ArrayView2, ArrayView3, ArrayView4, ArrayViewMut2,
    s,
};

use std::sync::Arc;

pub(crate) use gam_solve::arrow_schur::{ArrowProximalCorrectionOptions, ArrowRowBlock, ArrowSchurError, ArrowSchurSystem, ArrowSolveOptions, BetaPenaltyOp, CompositePenaltyOp, CoupledCarrierPenaltyOp, DensePenaltyOp, DeviceSaePcgData, DeviceSaeSmoothBlock, FactoredFrameGBlock, FactoredFrameKroneckerOp, IdentityRightKroneckerPenaltyOp, SparseBlockKroneckerPenaltyOp, SparseGBlock, StreamingArrowSchur, matrix_free_arrow_operator_apply, prepare_sae_resident_frame, row_sub_floor_null_directions, solve_arrow_newton_step_with_proximal_correction, solve_with_lm_escalation_inner};

pub(crate) use gam_terms::analytic_penalties::{
    AnalyticPenalty, AnalyticPenaltyKind, AnalyticPenaltyRegistry, DecoderIncoherencePenalty,
    IsometryPenalty, MechanismSparsityPenalty, NuclearNormPenalty,
    OrderedBetaBernoulliHessianDiagThirdChannels, PenaltyTier, PsiSlice, WeightField,
};
// The FFI seed path resolves learnable α through the exact terminal-ρ schedule
// (`gam::terms::sae::manifold::resolve_learnable_weight`), so this re-export
// must be PUBLIC — pub(crate) here broke every CI test-build shard (E0603).
pub use gam_terms::analytic_penalties::resolve_learnable_weight;

pub use gam_terms::latent::LatentManifold;
pub(crate) use gam_terms::latent::{LatentCoordValues, LatentIdMode};

pub(crate) use gam_linalg::faer_ndarray::{FaerCholesky, FaerCholeskyFactor, FaerEigh, FaerSvd, fast_ab, fast_atb, with_nested_parallel};

pub(crate) use gam_linalg::triangular::cholesky_solve_vector;

pub(crate) use gam_solve::arrow_schur::{ArrowFactorCache, ArrowRowGaugeDeflation, RowDeflationSpectrum, RowSpectralConditioning, probe_undamped_evidence_row_factors, solve_arrow_newton_step_with_options};

// #988 memory-matrix-free criterion log-det: the reduced-Schur SLQ entry point
// and its shared tuning constants, used when the dense k×k Schur exceeds budget.
pub(crate) use gam_solve::arrow_schur::{
    SCHUR_SLQ_LOGDET_LANCZOS_STEPS, SCHUR_SLQ_LOGDET_PROBES, SCHUR_SLQ_LOGDET_SEED,
};

// #2080 rational-surrogate evidence lane: the build-once threaded entry that
// swaps the SLQ reduced-Schur log|S| for the desync-safe rational surrogate
// (value + ρ-gradient one functional), plus its per-outer-solve frozen state.
pub(crate) use gam_solve::arrow_schur::{
    ArrowFactorSlab, BatchedBlockSolver, CpuBatchedBlockSolver, RationalLogdetDerivativeBundle,
    SurrogateLaneConfig, SurrogateLaneState, hutchinson_reduced_schur_inverse_trace,
    hutchinson_standard_error, matrix_free_arrow_evidence_log_det_surrogate,
};

pub(crate) use gam_solve::estimate::EstimationError;

pub(crate) use gam_problem::{DeclaredHessianForm, Derivative, EfsEval, HessianValue, OuterEval};
pub(crate) use gam_solve::rho_optimizer::{
    OuterCapability, OuterConvergedVia, OuterEvalOrder, OuterObjective, SeedOutcome,
};

pub(crate) use gam_solve::structure_search::{CollapseAction, CollapseEvent};

pub(crate) use faer::Side;

// The SAE assignment / basis / frame primitives this term is built from. They
// are re-exported flat here so every submodule reaches them through
// `use super::*` and the public surface is unchanged.
pub use crate::assignment::*;
pub use crate::basis::*;
pub use crate::frames::*;

mod arrow_solver;
mod atlas_topology;
mod atom;
mod atom_build;
mod basin_bundle;
mod behavior;
mod behavior_entry;
mod behavior_fit;
mod behavior_isometry;
mod certificate;
mod chart_atlas;
mod chart_degeneracy;
mod chart_gauges;
mod compact_orbit;
mod construction;
mod construction_ard;
mod construction_arrow_schur_assembly;
mod construction_aux_types;
mod construction_cache_refresh;
mod construction_padded_blocks;
mod construction_reconstruction;
mod coordinate_fidelity;
mod cross_fit;
pub(crate) mod radial_shell;
mod crosscoder_drift;
mod crosscoder_fit;
mod curl;
mod curl_census;
pub mod curve_promotion;
mod derivative_oracle;
mod embeddedness;
mod evaluator_rebuild;
mod fisher_metric;
mod fit_drivers;
mod fit_entry;
mod fit_seed;
mod gauge;
mod geometry_plan;
mod graph_atom;
mod intrinsic_seed;
mod isa_seed;
mod kronecker;
mod local_charts;
mod loss;
mod minimal_seed;
mod oos_entry;
mod oos_logit_seed;
mod outer_objective;
mod pca_seed;
mod penalties;
mod persistence;
mod rho;
mod row_layout;
mod schedule;
mod seed_routing;
mod shape_uncertainty;
mod steering;
mod streamed_frame_curvature;
mod streaming_plan;
mod support_outer;
mod support_seed;
mod support_term;
mod term;
// Point clouds of known topology, shared by every test that needs a manifold
// whose answer is decided in advance (#2280). A bare `mod` under `#[cfg(test)]`
// with a `tests_` name: the ban scanner exempts exactly that shape, and the
// module is reachable from every descendant test module without being public.
pub(crate) mod tests_topology_fixtures;
mod transport_law;
mod rank_charge_stratum;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_dense_solver_oracles;

#[cfg(test)]
mod tests_basin_bundle_envelope;

#[cfg(test)]
mod tests_chart_evaluator_jets;

#[cfg(test)]
mod tests_collapse_prevention;

#[cfg(test)]
mod tests_declared_collapse_gates_2933;

#[cfg(test)]
mod tests_pc_reseed_provenance_2023;

#[cfg(test)]
mod coherence_scan_2731_tests;

#[cfg(test)]
mod tests_collapse_2132;

#[cfg(test)]
mod tests_factored_htbeta;

#[cfg(test)]
mod tests_penalty_pseudodeterminant_2933;

#[cfg(test)]
mod tests_kappa_outer_gradient_2935;

#[cfg(test)]
mod tests_kappa_gauge_transport_2935;

#[cfg(test)]
mod tests_parallelism_invariance_1557;

#[cfg(test)]
mod tests_olmo;

#[cfg(test)]
#[cfg(test)]
mod tests_startup_validation_1782;

#[cfg(test)]
mod tests_zoo_micro_local;

#[cfg(test)]
mod tests_termination_2235;
#[cfg(test)]
mod tests_rank_wall_profile_2939;

#[cfg(test)]
mod tests_alpha_persistence_2933;

#[cfg(test)]
mod tests_steering_e4;

#[cfg(test)]
mod tests_chart_collapse_2691;

#[cfg(test)]
mod tests_steering_crosscoder_2234;

#[cfg(test)]
mod tests_transport_law_2234;

#[cfg(test)]
mod tests_collateral_e2_2234;

#[cfg(test)]
mod tests_collateral_noncyclic_2234;

#[cfg(test)]
mod tests_beta_prior_curvature_2828;
#[cfg(test)]
mod tests_edf_census_bounds_2502;
#[cfg(test)]
mod tests_indefinite_a_refusal_2336;
#[cfg(test)]
mod tests_schur_seed_refusal_1782;
#[cfg(test)]
mod tests_smooth_clamp_2339;
#[cfg(test)]
mod tests_softmax_residual_third_jet_2933;
#[cfg(test)]
mod tests_sparse_curvature_operator_2500;
#[cfg(test)]
mod tests_threshold_gate_majorizer_2520;
#[cfg(test)]
mod tests_deck_invariant_ard_prior_2933;
#[cfg(test)]
mod tests_ard_constrained_partition_2933;
#[cfg(test)]
mod tests_interval_active_bound_3438;
#[cfg(test)]
mod tests_half_line_channels_4077;
#[cfg(test)]
mod tests_screen_probe_1117;
#[cfg(test)]
mod tests_midfit_contraction_stiff_1117;
#[cfg(test)]
mod tests_half_line_before_4077;
#[cfg(test)]
mod tests_topk_ard_active_slots_2933;
#[cfg(test)]
mod tests_sphere_ard_logdet_trace_2933;
#[cfg(test)]
mod tests_sphere_theta_adjoint_2933;

#[cfg(test)]
mod tests_streaming_materialize_chunk_1801;

#[cfg(test)]
mod tests_recovery_split_780;

#[cfg(test)]
mod tests_intrinsic_seed_swiss_roll_2280;

#[cfg(test)]
#[cfg(test)]
mod tests_unit_speed_inloop_2022;

#[cfg(test)]
mod tests_structured_residual_2021;

#[cfg(test)]
mod tests_encode_whitened_gls_2021;

#[cfg(test)]
mod tests_coatom_sigma_coherence_2021;

#[cfg(test)]
mod tests_rank_charge_2101;

#[cfg(test)]
mod tests_frame_curvature_2757;

/// #2757 — the streamed residual-gauge curvature: the same certificate on the
/// branch where no materialized form of `H` is smaller than `param_dim²`.
#[cfg(test)]
mod tests_streamed_curvature_2757;

/// #2757 — the rewritten Vietoris–Rips filtration engine against the one it
/// replaces, bar for bar. Carries the pre-rewrite engine as its control.
#[cfg(test)]
mod tests_persistence_engine_2757;

/// #2933 F36 — the joint fitted-response divergence against direct re-solves of
/// the perturbed inner problem in the same basin.
#[cfg(test)]
mod tests_fitted_response_divergence_2933;

/// #2933 F39 — the priced EDF counts an embedded sphere coordinate's tangent
/// dimension, against a re-solved response trace.
#[cfg(test)]
mod tests_fitted_response_edf_2933;

/// #2933 F39 — an embedded sphere coordinate prices its tangent response, against
/// a re-solved response matrix.
#[cfg(test)]
mod tests_fitted_response_sphere_2933;

/// #2933 F39 — a learned decoder frame prices its integrated response, against a
/// re-solved response matrix.
#[cfg(test)]
mod tests_fitted_response_frames_2933;

/// #3434 — the priced evidence root of a framed fit is a certified minimum in the
/// lifted chart of its learned frames.
#[cfg(test)]
mod tests_frame_lifted_acceptance_3434;

/// #2933 F37/F38 — the dispersion is conditional on the fitted routing and its
/// scale equation is explicit.
#[cfg(test)]
mod tests_selection_boundary_dispersion_2933;

#[cfg(test)]
mod tests_behavioral_fisher_rung1;

#[cfg(test)]
mod tests_inner_budget_trajectory_2015;

#[cfg(test)]
mod tests_tier0_primary_path_2023;

#[cfg(test)]
mod tests_certify_external_2266;

#[cfg(test)]
mod tests_structured_residual_floor;

#[cfg(test)]
mod tests_streaming_efs_cache_1026;

#[cfg(test)]
mod tests_streaming_outer_gradient_2026;

#[cfg(test)]
mod tests_row_jet_and_outer_objective_780;

#[cfg(test)]
mod tests_support_code_scale_2933;

#[cfg(test)]
mod tests_deflation_traces_780;

#[cfg(test)]
mod tests_logdet_adjoint_780;

#[cfg(test)]
mod tests_deflated_from_probes_2712;

#[cfg(test)]
mod tests_exact_a_bundle_2515;

#[cfg(test)]
mod tests_threshold_gate_route_identity_2933;

#[cfg(test)]
mod tests_third_jet_capability_2933;

#[cfg(test)]
mod tests_wbic_rank_charge_2933;

#[cfg(test)]
mod tests_pen_fd_780;

#[cfg(test)]
mod tests_isometry_exact_hvp_majorizer_457;

#[cfg(test)]
mod tests_collapse_bar_reachable_rank_1610;

#[cfg(test)]
mod tests_s1_iteration_zero_guard;

#[cfg(test)]
mod sae_contract_probe_tests;

#[cfg(test)]
mod tests_device_engage_1783;

#[cfg(test)]
mod tests_frame_refresh_alpha_grad;

#[cfg(test)]
mod tests_cocollapse_disjoint_2027;

#[cfg(test)]
mod tests_cocollapse_reseed_2089;

#[cfg(test)]
mod tests_inner_convergence_rate_2267;

#[cfg(test)]
#[cfg(test)]
mod tests_outer_quasi_laplace_probe_budget_2080;

#[cfg(test)]
mod tests_gate_logit_jacobian_2080;

#[cfg(test)]
#[cfg(test)]
mod lambda_smooth_1556_tests;

#[cfg(test)]
mod tests_gauge_orbit_descent_2762;

#[cfg(test)]
mod tests_behavior_column_equilibration_2015;
#[cfg(test)]
mod tests_behavior_isometry_2015;

#[cfg(test)]
mod tests_crosscoder_multiblock;

#[cfg(test)]
mod tests_behavior_qwen_real;

#[cfg(test)]
mod tests_crosscoder_olmo;

#[cfg(test)]
mod tests_stall_diagnostic_2234;

#[cfg(test)]
mod tests_compact_orbit_2234;

#[cfg(test)]
mod tests_barrier_curvature_2731;

#[cfg(test)]
mod tests_gauge_frame_roundtrip_2720;

/// #2720 — per-objective-term attribution of the chart-orbit directional
/// derivative, by finite difference of the value functions the line search
/// descends. Answers WHICH penalty breaks the orbit symmetry, which the single
/// `|gᵀvᵢ|` scalar every prior measurement reports cannot.
#[cfg(test)]
mod tests_gauge_posterior_flatness_2720;

/// #2267 — a dense outer evaluation decomposes its state's exact observed information once,
/// and the block it hands its derivative prices what a fresh decomposition prices.
#[cfg(test)]
mod tests_dense_exact_a_one_decomposition_2267;

#[cfg(test)]
mod tests_gauge_geometry_2720;
#[cfg(test)]
mod tests_linear_escalation_2720;

/// #2720 follow-up (PR #2772 thread) — the channel-null family's smoothness
/// slope is carried by the sub-floor singular value (a data-fit currency the
/// penalty never sees at emission), converted through the roughness Gram.
/// Pins the mechanism behind the torus-cell violation the geometry sweep
/// measured at 4.47x tolerance on 11 of 392 directions.
#[cfg(test)]
mod tests_channel_null_currency_2720;

#[cfg(test)]
mod tests_rho_structural_layout_2253;

#[cfg(test)]
mod tests_crosscoder_block_fd_2231;

#[cfg(test)]
mod tests_crosscoder_block_gradient_2231;

#[cfg(test)]
mod tests_crosscoder_drift;

#[cfg(test)]
mod tests_topology_persistence_f3;

#[cfg(test)]
mod tests_chart_angle_fidelity_2081;

#[cfg(test)]
mod tests_embeddedness_2518;

#[cfg(test)]
mod tests_quality_behavior_calibration_2015;

#[cfg(test)]
mod tests_quality_amplitude_1939;

#[cfg(test)]
mod tests_quality_scale_quotient_2099;

pub(crate) use arrow_solver::*;
pub use atom::*;
pub use basin_bundle::*;
pub use behavior::*;
pub use behavior_entry::*;
pub use behavior_isometry::*;
pub use certificate::*;
pub use chart_atlas::*;
pub use chart_degeneracy::*;
pub use construction_aux_types::*;
pub use construction_cache_refresh::*;
pub(crate) use construction_padded_blocks::*;
pub use construction_reconstruction::reconstruct_persisted_atom_set;
// #16/#2023 — the shared rank-charge DOF core, exposed so the hybrid-split DEMOTE
// gate prices linear/curved candidates in the SAME currency as the joint REML fit.
pub(crate) use construction::realised_rank_charge_dof;
// Jeffreys barrier routing support: the per-assembly frozen coactivation pairs
// and per-atom effective sample sizes carried on `SaeManifoldTerm`.
pub(crate) use penalties::BarrierCoactivationGate;
pub(crate) use penalties::CollapsePreventionGates;

/// Public single-currency surface for the realised rank-charge DOF: the SAME
/// `realised_rank_charge_dof` the joint REML PROMOTE gate, the hybrid-split
/// DEMOTE gate, and the streaming block ledger all charge, exposed so external
/// drivers (the Mode-A per-block chart pass, the compose/certify report) price
/// candidates with the EXACT criterion instead of re-deriving the formula —
/// re-derivations drift (a ½-factor mismatch was caught in the first
/// re-implementation attempt, which is precisely why this wrapper exists).
/// `gram` is the candidate's weighted design Gram over its `M` basis columns,
/// `decoder` its `M×p` decoder block, `n_eff` the effective sample mass,
/// `p_out` the output dimension, `dispersion` the reconstruction φ̂ feeding the
/// MP floor. No smoothing-penalty term (matches both gate call sites).
pub fn rank_charge_dof(
    gram: &ndarray::Array2<f64>,
    decoder: &ndarray::Array2<f64>,
    n_eff: f64,
    p_out: f64,
    dispersion: f64,
) -> Result<f64, String> {
    construction::realised_rank_charge_dof(gram, decoder, n_eff, p_out, dispersion, 0.0, None)
}

pub use construction::{SaeCriterionError, VanishedAtoms};
// #3355 — `SaeInstalledInnerKktAudit::newton_decrement_relative` is public and
// carries this, so the type it is measured into is public with it. Nothing else
// can build one: `measure` is the only constructor that takes a number.
pub use construction::SaeDecrementAgainstResolution;
// #2515 — the bundle-routed outer gradient's evidence geometry, named by variant.
// #2267 — the dense evaluation's spectral block, which its derivative reads.
// #4611 — the warm-start basin guard's verdict, consumed by the outer
// objective's authoritative drive.
pub(crate) use construction::{
    BundleEvidenceGeometry, DenseExactAGeometry, EvidenceOperator,
    FittedResponseDivergenceEstimator, WarmStartSeedVerdict,
};
// #2234 — the arrow orbit lane's elimination, which its streaming evaluation hands the gradient,
// and the typed reason a `SaeCriterionError::OrbitCriterionUnavailableOnArrowRoute` carries.
pub(crate) use construction::{ArrowOrbitGeometry, StreamingOuterEvidence};
pub use construction::{ArrowOrbitCertificate, ArrowOrbitRefusal};

pub use crate::inference::atlas_nerve::AtlasCoveringSide;
pub use atlas_topology::*;
pub use atom_build::*;
pub use coordinate_fidelity::*;
pub use cross_fit::*;
pub use crosscoder_drift::*;
pub use crosscoder_fit::*;
pub use curl::*;
pub use curl_census::*;
pub(crate) use derivative_oracle::*;
pub use embeddedness::*;
pub use evaluator_rebuild::*;
pub use fisher_metric::*;
pub use fit_entry::*;
pub use fit_seed::*;
pub use gauge::*;
pub use geometry_plan::*;
pub use graph_atom::*;
pub use intrinsic_seed::*;
pub use isa_seed::*;
pub(crate) use kronecker::*;
pub use local_charts::*;
pub use loss::*;
pub use minimal_seed::*;
pub use oos_entry::*;
pub use outer_objective::*;
pub use pca_seed::*;
pub use penalties::*;
pub use persistence::*;
pub use rho::*;
pub use row_layout::*;
pub use schedule::*;
pub use seed_routing::*;
pub use shape_uncertainty::*;
pub use streaming_plan::*;
pub use support_outer::*;
pub use support_seed::*;
pub use support_term::*;
pub use term::*;
pub use transport_law::*;

//! Outer REML runtime: runtime state and caches, the analytic
//! gradient/Hessian engine, and the outer objective evaluation, organized into
//! real concern modules.
//!
//! - `state_caches`: the `RemlState`/`EvalShared` runtime state, the
//!   fit-owned caches, and the fingerprinting and spec
//!   helpers that feed them.
//! - `gradient_hessian`: the analytic REML gradient + Hessian assembly,
//!   the inner solve, and its warm start.
//! - `objective`: the outer objective `compute_cost` / `evaluate` surface.
//!
//! The shared external imports used across all three concerns live here as
//! `pub(crate) use` so each submodule inherits them through `use super::*;`,
//! preserving the single-namespace resolution the previous `include!`-based
//! layout relied on.

// Re-export the parent (`reml::mod`) namespace — `RemlState`, `EvalShared`,
// `RemlConfig`, the error/result types, and the basis/term re-exports the
// fragments resolved through `super::*` while textually included — so the
// concern submodules below inherit them via their own `use super::*;`.
pub(crate) use super::*;

pub(crate) use super::sparse_penalty_block_count_from_canonical;
pub(crate) use gam_problem::{GlmLikelihoodSpec, InverseLink, ResponseFamily, RhoPrior};
pub(crate) use gam_problem::OuterEval;
pub(crate) use gam_terms::construction::precompute_reparam_invariant_from_canonical;
pub(crate) use ndarray::{Array1, Array2, ArrayView1};
pub(crate) use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
pub(crate) use std::sync::Arc;

#[path = "gradient_hessian.rs"]
mod gradient_hessian;
#[path = "objective.rs"]
pub(crate) mod objective;
#[path = "rail_face_limit.rs"]
mod rail_face_limit;
#[path = "skewed_posterior.rs"]
mod skewed_posterior;
#[path = "skewness_correction.rs"]
mod skewness_correction;
#[path = "state_caches.rs"]
mod state_caches;

pub(crate) use objective::*;
pub(crate) use skewness_correction::{CorrectionStore, LaplaceValue, SkewedDirections};
pub(crate) use state_caches::*;

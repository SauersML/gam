//! Inference-tier numerics that are genuine gam-solve criterion math
//! (descended #1521): leaf evidence/diagnostic computations whose dependencies
//! are all at or below the gam-solve tier (`estimate`, `pirls`, `sensitivity`,
//! `mixture_link`, `gam-linalg`, `gam-problem`). The monolith crate root
//! re-exports this subtree as `gam::inference::*`, so existing callers
//! (`gam::inference::alo`, …) resolve unchanged.

/// Approximate-leave-one-out (ALO) REML-evidence diagnostics. Descended from the
/// monolith `inference::alo` (#1521): its only dependencies are the gam-solve
/// `estimate`/`pirls`/`sensitivity`/`mixture_link` modules plus `gam-linalg`
/// and `gam-problem` — all at or below the gam-solve tier.
pub mod alo;

/// Conditional and Wood–Pya–Säfken smoothing-corrected AIC of a converged fit:
/// the single formula behind the fitted summary, `gam diagnose`, and the
/// `compare_models` ranking.
pub mod information_criteria;

/// Closed-form Pólya–Gamma moments (#1016). Pure functions of `(b, c)` with no
/// RNG. Descended from the monolith `inference::pg_moments` (#1521); the
/// monolith crate root re-exports it so `gam::inference::pg_moments` resolves
/// unchanged.
pub mod pg_moments;

/// Closed-form Riesz representers and one-step debiasing for linear functionals
/// of a fitted smooth.
pub mod riesz;

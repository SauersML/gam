//! Diagnostics and evidence computed from a converged fit.

/// Approximate leave-one-out diagnostics.
pub mod alo;

/// Conditional and Wood–Pya–Säfken smoothing-corrected AIC of a converged fit:
/// the single formula behind the fitted summary, `gam diagnose`, and the
/// `compare_models` ranking.
pub mod information_criteria;

/// `Certificate` implementations for this crate's certificate types.
pub mod certificate_impls;

/// Closed-form Pólya–Gamma moments (#1016), pure functions of `(b, c)`.
pub mod pg_moments;

/// Closed-form Riesz representers and one-step debiasing for linear functionals
/// of a fitted smooth.
pub mod riesz;

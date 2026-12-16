//! Diagnostics and evidence computed from a converged fit.

/// Approximate leave-one-out diagnostics.
pub mod alo;

/// Conditional and Wood–Pya–Säfken smoothing-corrected AIC of a converged fit:
/// the single formula behind the fitted summary, `gam diagnose`, and the
/// `compare_models` ranking.
pub mod information_criteria;

/// `Certificate` implementations for this crate's certificate types.
pub mod certificate_impls;

/// Structured residual-covariance estimator (#974) and the single producer of
/// [`MetricProvenance::WhitenedStructured`](gam_problem::MetricProvenance::WhitenedStructured).
pub mod residual_factor;

/// Deterministic Pólya–Gamma gate-block evidence (#1016): Schur-eliminates a
/// logit gate sub-block with a true PG-augmented quadratic.
pub mod pg_gate_evidence;

/// Closed-form Pólya–Gamma moments (#1016), pure functions of `(b, c)`.
pub mod pg_moments;

/// Closed-form Riesz representers and one-step debiasing for linear functionals
/// of a fitted smooth.
pub mod riesz;

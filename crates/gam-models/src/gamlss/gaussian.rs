//! The Gaussian location-scale families and the binomial mean wiggle.
//!
//! - [`joint_psi`]            — the Gaussian location-scale likelihood row and its
//!                              joint-Hessian assembly on dense or operator designs.
//! - [`location_scale`]       — `GaussianLocationScaleFamily`.
//! - [`row_coeff_operator`]   — the matrix-free `RowCoeffOperator` and the
//!                              non-wiggle Hessian workspace.
//! - [`wiggle`]               — `GaussianLocationScaleWiggleFamily`.
//! - [`binomial_mean_wiggle`] — `BinomialMeanWiggleFamily`.

// Forward the parent gamlss flat namespace down to every sub-concern so their
// `use super::*;` resolves the cross-stack symbols, exactly as this module's
// own `use super::*;` did before the split.
pub(crate) use super::*;

mod joint_psi;
pub use joint_psi::*;

mod location_scale;
pub use location_scale::*;

mod row_coeff_operator;
pub(crate) use row_coeff_operator::*;

mod wiggle;
pub use wiggle::*;

mod binomial_mean_wiggle;
pub use binomial_mean_wiggle::*;

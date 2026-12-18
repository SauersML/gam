//! The [`CustomFamily`] trait that multi-parameter likelihoods implement, the
//! evaluation payloads it returns, and the fit options passed to its solvers.

#![warn(missing_docs)]

/// The custom-family trait and its evaluation payloads.
pub mod family_trait;
/// The information of a family's Jeffreys prior.
pub mod information;
/// Default analytic joint-Newton constructions used by trait methods.
pub mod joint_newton_defaults;
/// Fit and derivative-policy configuration for custom families.
pub mod options;
/// Hyperparameter-design and exact-Hessian workspace contracts.
pub mod psi_design;

pub use family_trait::*;
pub use information::*;
pub use options::*;
pub use psi_design::*;

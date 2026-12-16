//! Which coefficients a model identifies, and the reduction to them.
//!
//! - [`audit`]: the joint cross-block verdict.
//! - [`canonical`]: block specs reduced to identified coefficients.
//! - [`residual`]: a candidate block reparameterised off its anchors' span.
//! - [`kernel`] and [`precondition`]: diagnostics of latent-variable fits.

pub mod audit;
pub mod canonical;
pub mod kernel;
pub mod precondition;
pub mod residual;

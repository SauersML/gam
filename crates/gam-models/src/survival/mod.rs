//! Survival families and survival-specific support code.
//!
//! Each submodule owns one concern; survival code is addressed through
//! `crate::survival::{submodule}` or through this module root for the
//! intentionally flattened survival-family surface.
//!
//! - [`base`]              — the core survival family (formerly `survival.rs`).
//! - [`construction`]      — survival time-basis and baseline construction.
//! - [`location_scale`]    — location-scale survival family.
//! - [`marginal_slope`]    — survival marginal-slope family.
//! - [`predict`]           — library-side survival prediction.
//! - [`latent`]            — latent survival and binary deployment families.
//! - `saved_posterior`     — the log posterior of a saved Royston-Parmar or Weibull fit.

pub mod base;
pub mod construction;
pub(crate) mod hazard_row;
pub mod latent;
pub mod location_scale;
pub mod lognormal_kernel;
pub mod marginal_slope;
pub mod predict;
mod saved_posterior;
pub mod surface;
pub(crate) mod time_constraints;
pub(crate) mod time_margin_metric;

pub use base::*;
pub use construction::*;
pub use latent::*;
pub use location_scale::*;
pub use lognormal_kernel::*;
pub use marginal_slope::*;
pub use predict::*;
pub use saved_posterior::HazardPosterior;
pub use surface::*;

//! `gamfit._rust`: requests and arrays from Python to the `gam` engine, and results and errors
//! back.
//!
//! The files brought in with `include!` share the namespace of this file. The last but one,
//! `manifold/geometry_ffi.rs`, registers everything that Python sees.

/// The interpreter of the unit tests. The extension runs inside one; a test program has to start
/// it, once. The `auto-initialize` feature of pyo3 would do that, but with it no wheel can be built
/// for an interpreter that is linked statically (manylinux cp314t).
#[cfg(test)]
mod test_support {
    use pyo3::Python;

    pub(crate) fn attach<R>(f: impl for<'py> FnOnce(Python<'py>) -> R) -> R {
        Python::initialize();
        Python::attach(f)
    }
}
mod basis;
mod event_history_ffi;
mod ffi;
mod io;
mod joint_event_ffi;
mod manifold;
mod multinomial;
mod reml;
mod response_geometry;
mod saved_model;
mod sklearn;

pub(crate) use ffi::arrays::Numbers;
pub(crate) use ffi::ffi_errors::*;
pub(crate) use ffi::ffi_prelude;
pub(crate) use ffi::ffi_prelude::*;
pub(crate) use io::{survival_prediction, survival_surface_io};
pub(crate) use saved_model::PyFittedModel;
pub(crate) use sklearn::sklearn_metadata;

include!("model/model_ffi.rs");
include!("latent/reml_latent_fit_ffi.rs");
include!("manifold/geometry_ffi.rs");
include!("manifold/manifold_and_posterior_ffi.rs");

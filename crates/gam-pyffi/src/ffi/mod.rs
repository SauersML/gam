//! FFI foundation: the shared engine/pyo3 import prelude, the typed
//! engine-error → Python-exception boundary, and the Python logging bridge.
//!
//! These are re-exported at the crate root (see `lib.rs`) under their historical
//! flat names so the `include!`-fragment entrypoint code keeps reaching them
//! through `crate::py_value_error`, `crate::GamfitError`, `crate::PyObject`,
//! etc. The Rust module *paths* gained the `ffi::`
//! prefix; the Python surface is unchanged.

pub(crate) mod arrays;

pub(crate) mod ffi_prelude;

pub(crate) mod ffi_errors;

pub(crate) mod python_log;

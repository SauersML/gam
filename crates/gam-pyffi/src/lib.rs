//! `gamfit._rust`: requests and arrays from Python to the `gam` engine, and results and errors
//! back. Each file registers what it gives to Python.

mod basis;
mod convert;
mod errors;
mod event_history_ffi;
mod fit;
mod joint_event_ffi;
mod manifolds;
mod multinomial;
mod posterior;
mod predict;
mod python_log;
mod reml;
mod response_geometry;
mod saved_model;
mod scores;
mod sklearn;
mod survival;
mod table;
mod terms;

use pyo3::prelude::*;
use pyo3::types::PyDict;

type PyObject = Py<PyAny>;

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

#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    // The version is shared by every commit between releases, so the commit
    // and the version of saved models tell two engines apart. The commit is
    // None for a build without a git tree.
    info.set_item("commit", gam_build_identity::COMMIT)?;
    info.set_item("dirty", gam_build_identity::DIRTY)?;
    info.set_item(
        "model_payload_version",
        gam::inference::model::MODEL_PAYLOAD_VERSION,
    )?;
    Ok(info.unbind())
}

#[pymodule(name = "_rust", gil_used = false)]
fn rust_extension(module: &Bound<'_, PyModule>) -> PyResult<()> {
    gam::init_parallelism();
    python_log::install();
    module.add("__doc__", "PyO3 boundary for the gam Rust engine.")?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(build_info, module)?)?;
    module.add_function(wrap_pyfunction!(python_log::sync_log_level_from_python, module)?)?;
    module.add_class::<basis::PyFixedBasis>()?;
    module.add_class::<manifolds::PyManifold>()?;
    module.add_class::<multinomial::PyMultinomialModel>()?;
    errors::register(module)?;
    event_history_ffi::register(module)?;
    fit::register(module)?;
    joint_event_ffi::register(module)?;
    posterior::register(module)?;
    predict::register(module)?;
    reml::register(module)?;
    response_geometry::register(module)?;
    saved_model::register(module)?;
    scores::register(module)?;
    sklearn::register(module)?;
    survival::register(module)?;
    table::register(module)?;
    terms::register(module)
}

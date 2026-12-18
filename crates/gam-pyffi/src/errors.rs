//! Engine errors as Python exceptions.
//!
//! There is one class per [`ErrorCategory`], the category every front end classifies an
//! engine error by; the CLI turns the same category into its exit code:
//!
//! ```text
//! GamfitError(Exception)
//! ├── FormulaError(GamfitError, ValueError)            ErrorCategory::Formula
//! │   └── ColumnNotFoundError
//! ├── DataError(GamfitError, ValueError)               ErrorCategory::Data
//! │   └── SchemaMismatchError
//! ├── ConvergenceError(GamfitError, RuntimeError)      ErrorCategory::Convergence
//! ├── NotFittedError(GamfitError, ValueError, AttributeError)
//! │                                                    ErrorCategory::NotFitted
//! └── InternalError(GamfitError, RuntimeError)         ErrorCategory::Internal
//! ```
//!
//! A bad request or bad data is a `ValueError`; a solve that did not finish and an engine
//! defect are `RuntimeError`s, since the arguments were valid. `NotFittedError` carries
//! the bases of scikit-learn's `NotFittedError`, so scikit-learn's unfitted checks accept
//! it without `import gamfit` importing scikit-learn.
//!
//! The class follows from the error's type, never from its message. Which failure
//! it was is the `variant` attribute, the name of the engine's enum variant, so a new
//! variant needs a category in its own crate and nothing here.

use gam::ErrorCategory;
use gam::families::fit_orchestration::{FitFailure, WorkflowError};
use gam::inference::model::FittedModelError;
use gam::solver::estimate::EstimationError;
use gam_inference::predict::model_frame::ModelFrameError;
use gam_problem::saved_model::SavedModelError;
use pyo3::exceptions::{
    PyAttributeError, PyBaseException, PyException, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyTuple, PyType};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Adds the classes. An error without an engine variant still answers `error.variant`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add("GamfitError", py.get_type::<GamfitError>())?;
    module.add("FormulaError", py.get_type::<FormulaError>())?;
    module.add("DataError", py.get_type::<DataError>())?;
    module.add("ConvergenceError", py.get_type::<ConvergenceError>())?;
    module.add("NotFittedError", py.get_type::<NotFittedError>())?;
    module.add("InternalError", py.get_type::<InternalError>())?;
    module.add("ColumnNotFoundError", py.get_type::<ColumnNotFoundError>())?;
    module.add("SchemaMismatchError", py.get_type::<SchemaMismatchError>())?;
    let base = py.get_type::<GamfitError>();
    base.setattr("variant", py.None())?;
    base.setattr("category", py.None())
}

/// Create an exception type with several bases.
fn new_exception_type(
    py: Python<'_>,
    name: &std::ffi::CStr,
    doc: &std::ffi::CStr,
    bases: &[Bound<'_, PyType>],
) -> Py<PyType> {
    let created = PyTuple::new(py, bases).and_then(|bases| {
        // SAFETY: `name` and `doc` are NUL-terminated and outlive the call,
        // `bases` is a live tuple of type objects, and a null dict asks for a
        // fresh one. The call returns a new reference or null with an error set.
        let raw = unsafe {
            pyo3::ffi::PyErr_NewExceptionWithDoc(
                name.as_ptr(),
                doc.as_ptr(),
                bases.as_ptr(),
                std::ptr::null_mut(),
            )
        };
        // SAFETY: `raw` is the new reference returned above, or null.
        let created = unsafe { Bound::from_owned_ptr_or_err(py, raw) }?;
        Ok(created.cast_into::<PyType>()?.unbind())
    });
    // The same contract `create_exception!` applies: the interpreter cannot
    // fail to build a class from exception bases with compatible layouts.
    created.expect("Failed to initialize new exception type.")
}

/// Define the exception class `gamfit._rust.$name`. PyO3's `create_exception!` takes one
/// base, and a category class subclasses both `GamfitError` and a Python built-in. The
/// dotted module makes the class importable, so an exception survives pickling.
macro_rules! exception_class {
    ($name:ident, [$($base:ty),+ $(,)?], $doc:expr) => {
        #[repr(transparent)]
        #[doc = $doc]
        pub struct $name(pyo3::PyAny);

        pyo3::impl_exception_boilerplate!($name);
        pyo3::pyobject_native_type_named!($name);

        // SAFETY: `type_object_raw` returns an exception type object that the
        // static below creates once and keeps alive for the interpreter's life.
        unsafe impl pyo3::type_object::PyTypeInfo for $name {
            const NAME: &'static str = stringify!($name);
            const MODULE: Option<&'static str> = Some("gamfit._rust");

            fn type_object_raw(py: Python<'_>) -> *mut pyo3::ffi::PyTypeObject {
                static TYPE_OBJECT: pyo3::sync::PyOnceLock<Py<PyType>> =
                    pyo3::sync::PyOnceLock::new();
                TYPE_OBJECT
                    .get_or_init(py, || {
                        new_exception_type(
                            py,
                            pyo3::ffi::c_str!(concat!("gamfit._rust.", stringify!($name))),
                            pyo3::ffi::c_str!($doc),
                            &[$(py.get_type::<$base>()),+],
                        )
                    })
                    .as_ptr()
                    .cast()
            }
        }
    };
}

exception_class!(
    GamfitError,
    [PyException],
    "Base class of every gamfit error. Catch a category subclass to branch on \
     the kind of failure: `FormulaError`, `DataError`, `ConvergenceError`, \
     `NotFittedError` or `InternalError`. `variant` names the engine error that \
     was raised and `category` the kind of a failed solve; each is None where \
     the failure has none."
);

exception_class!(
    FormulaError,
    [GamfitError, PyValueError],
    "The request cannot be fit as written: the formula does not parse, names a \
     column the data lacks, uses a column in a role its type does not allow \
     (a smooth over a categorical column), or selects an option or combination \
     the engine does not support."
);

exception_class!(
    DataError,
    [GamfitError, PyValueError],
    "The data cannot support the requested model: a value does not parse or is \
     out of range, a column is degenerate, prediction data does not match the \
     training schema, or the design is separated or rank-deficient."
);

exception_class!(
    ConvergenceError,
    [GamfitError, PyRuntimeError],
    "A valid problem whose solve did not finish: an optimizer ended without its \
     convergence certificate, a factorization or root solve failed, or a \
     quadrature missed its tolerance."
);

exception_class!(
    NotFittedError,
    [GamfitError, PyValueError, PyAttributeError],
    "A method that needs a fitted model was called before `fit`. Its bases \
     after `GamfitError` are those of scikit-learn's `NotFittedError`."
);

exception_class!(
    InternalError,
    [GamfitError, PyRuntimeError],
    "The engine broke its own contract: an invariant check failed or Rust \
     panicked. A defect in gamfit, not in the input; please report it."
);

exception_class!(
    ColumnNotFoundError,
    [FormulaError],
    "A formula referenced a column that does not exist in the input data. \
     `column` is the missing name as written, `role` its part in the formula or \
     None, `available` every column of the input, `similar` the close matches, \
     and `tsv_hint` is True when the input looks like a tab-separated file read \
     as CSV."
);

exception_class!(
    SchemaMismatchError,
    [DataError],
    "The data does not have the columns, or the kinds of columns, that the \
     fitted model was trained on."
);

/// The class of an [`ErrorCategory`].
pub(crate) fn category_error(category: ErrorCategory, message: String) -> PyErr {
    match category {
        ErrorCategory::Formula => FormulaError::new_err(message),
        ErrorCategory::Data => DataError::new_err(message),
        ErrorCategory::Convergence => ConvergenceError::new_err(message),
        ErrorCategory::NotFitted => NotFittedError::new_err(message),
        ErrorCategory::Internal => InternalError::new_err(message),
    }
}

/// `error` with the attributes that `set` gives it. An attribute only adds to what the
/// class and the message say, so one that cannot be set is reported as unraisable and
/// does not replace the exception.
pub(crate) fn with_attributes(
    error: PyErr,
    set: impl FnOnce(&Bound<'_, PyBaseException>) -> PyResult<()>,
) -> PyErr {
    Python::attach(|py| {
        let value = error.value(py);
        if let Err(unset) = set(value) {
            unset.write_unraisable(py, Some(value.as_any()));
        }
    });
    error
}

/// The failure of a solve that `error` reports, its own or that of the refit it ran.
fn fit_failure(error: &WorkflowError) -> Option<&FitFailure> {
    match error {
        WorkflowError::Fit(failure) => Some(failure),
        WorkflowError::SpatialUnderresolved { refit_failure, .. } => {
            refit_failure.as_deref().and_then(fit_failure)
        }
        _ => None,
    }
}

/// An engine error as the class of its category. The message of a failed solve also ends
/// with the variant and the failure category, and any message with the `help:`
/// line that the CLI prints too.
pub(crate) fn workflow_error_to_pyerr(error: WorkflowError) -> PyErr {
    let variant = error.variant_name();
    let category = error.failure_category().label();
    let mut message = error.to_string();
    if matches!(error, WorkflowError::Fit(_) | WorkflowError::SpatialUnderresolved { .. }) {
        message.push_str(&format!("\nvariant: {variant}\ncategory: {category}"));
    }
    if let Some(advice) = error.advice() {
        message.push_str("\nhelp: ");
        message.push_str(&advice);
    }
    let raised = match &error {
        WorkflowError::ColumnNotFound { .. } => ColumnNotFoundError::new_err(message),
        WorkflowError::SchemaMismatch { .. } => SchemaMismatchError::new_err(message),
        _ => category_error(error.error_category(), message),
    };
    with_attributes(raised, |value| {
        value.setattr("variant", variant)?;
        value.setattr("category", category)?;
        if let WorkflowError::ColumnNotFound {
            name,
            role,
            available,
            similar,
            tsv_hint,
        } = &error
        {
            value.setattr("column", name.as_str())?;
            value.setattr("role", role.as_deref())?;
            value.setattr("available", available)?;
            value.setattr("similar", similar)?;
            value.setattr("tsv_hint", *tsv_hint)?;
        }
        // The terminal inner solve of a fit that ended without a certified inner mode.
        if let Some(evidence) =
            fit_failure(&error).and_then(|failure| failure.terminal_inner_mode_evidence())
        {
            value.setattr("carrying_block", evidence.carrying_block)?;
            value.setattr("cycles", evidence.cycles)?;
            value.setattr("cycle_budget", evidence.cycle_budget)?;
            value.setattr("kkt_residual", evidence.kkt_residual)?;
            value.setattr("kkt_tol", evidence.kkt_tol)?;
            value.setattr("terminal_reason", evidence.terminal_reason)?;
        }
        Ok(())
    })
}

/// An estimation error raised outside a formula fit, exactly as a fit raises it.
pub(crate) fn estimation_error_to_pyerr(error: EstimationError) -> PyErr {
    workflow_error_to_pyerr(FitFailure::from(error).into())
}

/// A table that gam-data refuses to encode.
pub(crate) fn data_error_to_pyerr(error: gam::data::DataError) -> PyErr {
    workflow_error_to_pyerr(error.into())
}

/// The rows of a table that a fitted model cannot be evaluated at.
pub(crate) fn frame_error_to_pyerr(error: ModelFrameError) -> PyErr {
    match error {
        ModelFrameError::SchemaMismatch(message) => SchemaMismatchError::new_err(message),
        ModelFrameError::Input(cell) => data_error_to_pyerr(cell),
        ModelFrameError::Other(message) => DataError::new_err(message),
    }
}

/// The class for a boundary that rejects its caller's arguments with a `String`: a
/// request the engine refuses.
pub(crate) fn py_value_error(message: String) -> PyErr {
    FormulaError::new_err(message)
}

/// A saved model this binary refuses to read, naming its variant as a failed fit does.
pub(crate) fn saved_model_error_to_pyerr(error: FittedModelError) -> PyErr {
    let variant = error.variant_name();
    let raised = category_error(error.error_category(), format!("{error}\nvariant: {variant}"));
    with_attributes(raised, |value| value.setattr("variant", variant))
}

/// A saved document that could not be written or read. A filesystem refusal raises the
/// `OSError` subclass its kind names (`FileNotFoundError`, `PermissionError`, ...), with
/// the path in its message.
pub(crate) fn saved_document_error_to_pyerr(error: SavedModelError) -> PyErr {
    match error {
        SavedModelError::Io { path, source } => {
            PyErr::from(std::io::Error::new(source.kind(), format!("{path}: {source}")))
        }
        refused => category_error(refused.error_category(), refused.to_string()),
    }
}

/// A Rust panic caught at the boundary is an engine defect whatever the input,
/// so it reaches Python as `InternalError`, never as an abort.
fn py_panic_error(context: &'static str, payload: Box<dyn std::any::Any + Send>) -> PyErr {
    InternalError::new_err(format!(
        "{context} panicked inside Rust boundary: {}",
        gam_runtime::panic_payload_message(payload)
    ))
}

/// Release the GIL and run a computation on gam's process worker pool.
///
/// Every GIL-detached engine call goes through here, so the computation and
/// every parallel operation inside it run on the pool that belongs to this
/// process — the pool a `fork()`ed child builds afresh for itself.
pub(crate) trait DetachOnPool {
    fn detach_on_pool<R, F>(self, f: F) -> R
    where
        R: Send,
        F: FnOnce() -> R + Send;
}

impl DetachOnPool for Python<'_> {
    fn detach_on_pool<R, F>(self, f: F) -> R
    where
        R: Send,
        F: FnOnce() -> R + Send,
    {
        self.detach(move || gam_runtime::parallel::install(f))
    }
}

/// Run `f` on the pool without the GIL. A panic is an [`InternalError`], and an error of
/// `f` becomes the exception that `to_pyerr` makes of it.
pub(crate) fn detach_typed_py_result<T, E, F, M>(
    py: Python<'_>,
    context: &'static str,
    f: F,
    to_pyerr: M,
) -> PyResult<T>
where
    T: Send,
    E: Send,
    F: FnOnce() -> Result<T, E> + Send,
    M: FnOnce(E) -> PyErr,
{
    match py.detach_on_pool(move || catch_unwind(AssertUnwindSafe(f))) {
        Ok(result) => result.map_err(to_pyerr),
        Err(payload) => Err(py_panic_error(context, payload)),
    }
}

/// [`detach_typed_py_result`] for an engine call that reports its refusal as text.
pub(crate) fn detach_py_result<T, F>(py: Python<'_>, context: &'static str, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> Result<T, String> + Send,
{
    detach_typed_py_result(py, context, f, py_value_error)
}

/// [`detach_typed_py_result`] for an engine call that reports an [`EstimationError`].
pub(crate) fn detach_estimation_result<T, F>(
    py: Python<'_>,
    context: &'static str,
    f: F,
) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> Result<T, EstimationError> + Send,
{
    detach_typed_py_result(py, context, f, estimation_error_to_pyerr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam::FailureCategory;
    use gam::families::custom_family::CustomFamilyError;

    fn text(error: &PyErr, name: &str) -> String {
        crate::test_support::attach(|py| {
            error
                .value(py)
                .getattr(name)
                .and_then(|value| value.extract())
                .unwrap_or_else(|unread| panic!("{name}: {unread}"))
        })
    }

    #[test]
    fn a_failed_fit_raises_the_class_of_its_category_and_names_its_variant_2937() {
        crate::test_support::attach(|py| {
            let invariant = || EstimationError::FitResultInvariantViolated("broken".to_string());
            let seeds = || EstimationError::StartupSeedsRefused("no seed passed".to_string());
            for (failure, class, category) in [
                (FitFailure::from(seeds()), py.get_type::<ConvergenceError>(), "startup_seeds"),
                (
                    FitFailure::from(EstimationError::RemlOptimizationFailed("stalled".to_string())),
                    py.get_type::<ConvergenceError>(),
                    "convergence",
                ),
                (
                    FitFailure::raised(FailureCategory::Numerical, "a root solve failed"),
                    py.get_type::<ConvergenceError>(),
                    "numerical",
                ),
                (
                    FitFailure::unclassified("a helper's prose"),
                    py.get_type::<ConvergenceError>(),
                    "unclassified",
                ),
                (
                    FitFailure::raised(FailureCategory::Input, "no finite positive spread"),
                    py.get_type::<DataError>(),
                    "input",
                ),
                (
                    FitFailure::from(EstimationError::BasisError(gam::basis::BasisError::DegenerateKnots)),
                    py.get_type::<FormulaError>(),
                    "input",
                ),
                (FitFailure::from(invariant()), py.get_type::<InternalError>(), "invariant"),
            ] {
                let raised = workflow_error_to_pyerr(failure.into());
                assert!(raised.get_type(py).is(&class), "{raised}");
                assert_eq!(text(&raised, "category"), category);
            }

            let engine_text = seeds().to_string();
            let advice = seeds().advice().expect("a fit without an optimum carries advice");
            let failure = FitFailure::from(seeds()).context("CTN fold 1 failed");
            let raised = workflow_error_to_pyerr(failure.into());
            assert_eq!(text(&raised, "variant"), "EstimationError::StartupSeedsRefused");
            assert_eq!(
                raised.value(py).to_string(),
                format!(
                    "CTN fold 1 failed: {engine_text}\nvariant: \
                     EstimationError::StartupSeedsRefused\ncategory: startup_seeds\nhelp: {advice}"
                )
            );

            let direct = estimation_error_to_pyerr(invariant());
            assert!(direct.get_type(py).is(&py.get_type::<InternalError>()));
            assert_eq!(text(&direct, "variant"), "EstimationError::FitResultInvariantViolated");
        });
    }

    #[test]
    fn each_category_has_a_class_of_its_own() {
        crate::test_support::attach(|py| {
            let mut classes = Vec::new();
            for category in ErrorCategory::ALL {
                let raised = category_error(category, "msg".to_string());
                assert!(raised.is_instance_of::<GamfitError>(py));
                let class = raised.get_type(py);
                assert!(classes.iter().all(|seen: &Bound<'_, PyType>| !seen.is(&class)));
                classes.push(class);
            }
            let not_fitted = category_error(ErrorCategory::NotFitted, String::new());
            assert!(not_fitted.is_instance_of::<PyAttributeError>(py));
        });
    }

    #[test]
    fn a_fit_without_a_certified_inner_mode_carries_its_evidence_2943() {
        let unfinished = || CustomFamilyError::InnerSolveNotConverged {
            cycles: 8,
            terminal: None,
            kkt_residual: Some(1.081e3),
            kkt_tol: Some(5.352e-2),
            theta_dim: 5,
            rho_dim: 3,
            psi_dim: 2,
            cycle_budget: Some(8),
            carrying_block: Some("slope_surface".to_string()),
        };
        let ended = CustomFamilyError::fit_ended_without_certified_inner_mode(unfinished());
        crate::test_support::attach(|py| {
            // The fit boundary mints the variant on a custom-family leaf; a direct
            // estimation entry point carries it as an estimation error.
            for raised in [
                workflow_error_to_pyerr(FitFailure::from(ended.clone()).context("fold 1").into()),
                estimation_error_to_pyerr(EstimationError::CustomFamily(ended)),
            ] {
                assert!(raised.is_instance_of::<ConvergenceError>(py));
                assert_eq!(
                    text(&raised, "variant"),
                    "CustomFamilyError::FitEndedWithoutCertifiedInnerMode"
                );
                assert_eq!(text(&raised, "carrying_block"), "slope_surface");
                let value = raised.value(py);
                let read = |name: &str| value.getattr(name).expect("an evidence attribute");
                assert_eq!(read("cycles").extract::<usize>().expect("an int"), 8);
                assert_eq!(read("cycle_budget").extract::<usize>().expect("an int"), 8);
                assert_eq!(read("kkt_residual").extract::<f64>().expect("a float"), 1.081e3);
                assert_eq!(read("kkt_tol").extract::<f64>().expect("a float"), 5.352e-2);
                assert!(read("terminal_reason").is_none());
            }
            // A refusal that never ended a fit has no such evidence.
            let trial = workflow_error_to_pyerr(FitFailure::from(unfinished()).into());
            assert!(!trial.value(py).hasattr("cycles").expect("an attribute lookup"));
        });
    }

    /// A document that is not the `{kind, version, model}` envelope is a schema
    /// mismatch and names the remedy; one that is but cannot be read is corrupt.
    #[test]
    fn a_refused_saved_model_is_a_data_error_that_names_its_variant_3008() {
        use gam::inference::model::{MODEL_PAYLOAD_VERSION, SAVED_MODEL_KIND};

        let envelope = |model: &str| {
            format!(
                "{{\"kind\":\"{SAVED_MODEL_KIND}\",\"version\":{MODEL_PAYLOAD_VERSION}{model}}}"
            )
        };
        for (document, variant, says) in [
            (
                "{\"not\": \"a saved model\"}".to_string(),
                "FittedModelError::SchemaMismatch",
                "refit the model with this build",
            ),
            (
                "{".to_string(),
                "FittedModelError::PayloadCorrupt",
                "the saved model is not a model document",
            ),
            (
                envelope(""),
                "FittedModelError::PayloadCorrupt",
                "the saved model is not a model document",
            ),
            (
                envelope(",\"model\":42"),
                "FittedModelError::PayloadCorrupt",
                "the saved model is not a model document",
            ),
        ] {
            let refused = gam::inference::model::FittedModel::from_saved_bytes(document.as_bytes())
                .err()
                .expect("these bytes are not a model this build can read");
            crate::test_support::attach(|py| {
                let raised = saved_model_error_to_pyerr(refused);
                assert_eq!(text(&raised, "variant"), variant, "{document}");
                assert!(raised.get_type(py).is(&py.get_type::<DataError>()));
                let message = raised.value(py).to_string();
                assert!(message.contains(says), "{message}");
                assert!(message.ends_with(&format!("variant: {variant}")), "{message}");
            });
        }
    }
}

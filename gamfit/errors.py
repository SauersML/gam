"""Exceptions and warnings raised by gamfit.

The engine classifies every failure into one ``ErrorCategory``
(``crates/gam-problem/src/error_category.rs``). Its Python class follows from the category,
and so does the exit code of the CLI::

    GamfitError(Exception)
    ├── FormulaError(GamfitError, ValueError)       the request: formula, option, column name
    │   └── ColumnNotFoundError                     `column`, `role`, `available`, `similar`, `tsv_hint`
    ├── DataError(GamfitError, ValueError)          the data cannot support the request
    │   └── SchemaMismatchError                     not the columns the model was trained on
    ├── ConvergenceError(GamfitError, RuntimeError) a valid problem whose solve did not finish
    ├── NotFittedError(GamfitError, ValueError, AttributeError)
    └── InternalError(GamfitError, RuntimeError)    an engine defect; please report it

``error.variant`` names the engine error that was raised. See ``docs/exceptions.md``.
"""

from __future__ import annotations

from ._binding import RustExtensionUnavailableError, rust_module
from ._warnings import GamInferenceWarning

_rust = rust_module()

GamfitError = _rust.GamfitError
FormulaError = _rust.FormulaError
ColumnNotFoundError = _rust.ColumnNotFoundError
DataError = _rust.DataError
SchemaMismatchError = _rust.SchemaMismatchError
ConvergenceError = _rust.ConvergenceError
NotFittedError = _rust.NotFittedError
InternalError = _rust.InternalError

__all__ = [
    "ColumnNotFoundError",
    "ConvergenceError",
    "DataError",
    "FormulaError",
    "GamInferenceWarning",
    "GamfitError",
    "InternalError",
    "NotFittedError",
    "RustExtensionUnavailableError",
    "SchemaMismatchError",
]

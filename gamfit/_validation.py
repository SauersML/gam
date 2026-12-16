"""The result of :func:`gamfit.validate_formula`."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FormulaValidation:
    """What a formula describes on a dataset, found without fitting.

    Examples
    --------
    >>> info = gamfit.validate_formula(df, "y ~ s(x)")
    >>> info.family_name
    'Gaussian Identity'
    >>> info.model_class
    'standard'
    """

    #: The formula, with the columns that a ``.`` term stands for.
    formula: str
    #: The likelihood and link the fit would use.
    family_name: str
    #: The kind of model, e.g. ``"standard"`` or ``"survival location-scale"``.
    model_class: str
    #: ``None`` when the response is not a single named column, as in ``Surv(...)``.
    response_column: str | None
    columns: list[str]
    #: The number of rows with a weight above zero.
    n_rows: int

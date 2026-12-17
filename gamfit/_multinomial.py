"""Models of a response with several classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from numpy.typing import NDArray

from ._binding import rust_module
from ._tables import model_table
from .errors import FormulaError

if TYPE_CHECKING:
    from ._rust import _MultinomialModel


@dataclass(frozen=True, slots=True, eq=False)
class MultinomialPrediction:
    """Class probabilities and their uncertainty, from :meth:`MultinomialModel.predict` with an
    ``interval``.

    The arrays have one row for each row of the data and one column for each of ``classes``.
    ``mean`` and ``std_error`` are the mean and the standard deviation of a probability over the
    posterior distribution of the coefficients, and ``mean_lower`` and ``mean_upper`` are bounds
    with the coverage ``level``, cut off at 0 and 1. ``covariance_source`` names the covariance
    of that distribution, as in the predictions of other models. ``declined`` has ``None`` for a
    row with an interval. For a row without one it says why, and only ``mean`` has numbers there:
    the other arrays are NaN.
    """

    classes: list[str]
    mean: NDArray[np.float64] = field(repr=False)
    std_error: NDArray[np.float64] = field(repr=False)
    mean_lower: NDArray[np.float64] = field(repr=False)
    mean_upper: NDArray[np.float64] = field(repr=False)
    level: float
    covariance_source: str
    declined: list[str | None] = field(repr=False)


class MultinomialModel:
    """A fitted multinomial logit model, from ``gamfit.fit(data, formula, family="multinomial")``.

    Each class but the last has a linear predictor for its log-odds against the last one, the
    reference. Every smooth has a smoothing parameter of its own for each of these classes, and
    REML chooses all of them together. The classes are the sorted values of the response.
    """

    __slots__ = ("_model",)

    def __init__(self, native: _MultinomialModel) -> None:
        self._model = native

    def __reduce__(self) -> tuple[Any, tuple[bytes]]:
        from ._api import loads  # local import avoids cycle

        return (loads, (self.dumps(),))

    @property
    def classes_(self) -> list[str]:
        """The classes in the order of the columns of :meth:`predict`; the last one is the
        reference."""
        return self._model.class_levels

    @property
    def formula(self) -> str:
        return self._model.formula

    @property
    def family_name(self) -> str:
        return "multinomial"

    @property
    def training_table_kind(self) -> str:
        return self._model.training_table_kind

    @property
    def deviance(self) -> float:
        return self._model.deviance

    def save(self, path: str | Path) -> None:
        """Write the model to a file that :func:`gamfit.load` reads."""
        rust_module().write_saved_model_file(path, self.dumps())

    def dumps(self) -> bytes:
        """The content of that file, which :func:`gamfit.loads` reads."""
        return self._model.saved()

    def _table(self, data: Any) -> Any:
        return model_table(self._model, data)[0]

    @overload
    def predict(self, data: Any, *, interval: None = ...) -> NDArray[np.float64]: ...

    @overload
    def predict(self, data: Any, *, interval: float) -> MultinomialPrediction: ...

    def predict(
        self, data: Any, *, interval: float | None = None
    ) -> NDArray[np.float64] | MultinomialPrediction:
        """The probability of each class at new rows.

        The result has a row for each row of ``data``, which sums to 1, and a column for each of
        :attr:`classes_`. With an ``interval`` between 0 and 1 it is a
        :class:`MultinomialPrediction`, which has standard errors and bounds of that coverage too.
        """
        rows = self._table(data)
        if interval is None:
            return self._model.predict(rows)
        return MultinomialPrediction(self.classes_, *self._model.predict_intervals(rows, interval))

    def sample_replicates(
        self, data: Any, n_draws: int = 100, *, seed: int = 0
    ) -> NDArray[np.object_]:
        """New classes for the rows of ``data``, drawn with the probabilities of :meth:`predict`.

        The result is ``(n_draws, n_rows)`` and holds values of :attr:`classes_`. The same
        ``data``, ``n_draws`` and ``seed`` give the same classes.
        """
        n_draws = int(n_draws)
        if n_draws < 1:
            raise FormulaError(f"n_draws must be >= 1, got {n_draws}")
        draws = self._model.sample_replicates(self._table(data), n_draws, int(seed))
        return np.array(self.classes_, dtype=object)[draws]

    def smooth_significance(self) -> list[dict[str, Any]]:
        """The variance-component score test of every smooth term.

        A row with ``contrast="class"`` tests whether the term moves the log-odds of ``class``
        against the reference. With three or more classes a row with ``contrast="joint"`` tests
        whether the term moves the probability of any class; it does not depend on which class is
        the reference. The other keys are ``term``, ``edf``, ``ref_df``, ``statistic``,
        ``p_value`` and ``p_value_unavailable``, which says why a row has no test.
        """
        return self._model.smooth_significance()

    def summary(self) -> str:
        """The convergence of the fit, and for each class the smoothing parameters, the effective
        degrees of freedom and the tests of the smooth terms, as text."""
        return self._model.summary_text()

    def __repr__(self) -> str:
        return f"MultinomialModel(formula={self.formula!r}, classes={self.classes_!r})"

    def __str__(self) -> str:
        return self.summary()

"""A fitted model of a response on a manifold."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ._binding import rust_module
from ._tables import normalize_table, restore_output_table

if TYPE_CHECKING:
    from ._rust import _ResponseGeometryModel


@dataclass(frozen=True, slots=True)
class ResponseGeometryModel:
    """A GAM whose response lies on a manifold, from ``fit(..., response_geometry=...)``.

    The responses are taken to the tangent space at a base point and fitted there together,
    with one smoothing parameter per penalty for all directions. So the fit does not depend on
    the axes the response is written in. Predictions go back to the manifold.
    """

    _native: _ResponseGeometryModel

    @property
    def response_geometry(self) -> str:
        """The geometry with its parameter, such as ``"stiefel(k=2)"``."""
        return str(self.summary()["response_geometry"])

    @property
    def response_columns(self) -> tuple[str, ...]:
        return tuple(self.summary()["response_columns"])

    @property
    def base_point(self) -> NDArray[np.float64]:
        """The point whose tangent space the model is fitted in."""
        return np.asarray(self.summary()["base_point"])

    def predict(self, data: Any, *, return_type: str | None = None) -> Any:
        """The predicted response at the rows of ``data``, one column per response column."""
        rows, input_kind = normalize_table(
            data,
            factors=self._native.factor_columns,
            positional_headers=self._native.positional_headers,
        )
        response = self._native.predict(rows)
        return restore_output_table(
            dict(zip(self.response_columns, response.T.tolist())),
            requested=return_type,
            input_kind=input_kind,
            training_kind=self._native.training_table_kind,
        )

    def summary(self) -> dict[str, Any]:
        """The fit in plain values.

        ``sigma2`` is the variance of the residuals per direction of the tangent space, in
        squared distance on the manifold. ``penalties`` lists each penalty's ``term``,
        ``lambda`` and ``edf``, its effective degrees of freedom over all directions.
        ``criterion_error`` is how far the arithmetic of the smoothing criterion may have moved it.
        The criterion is ``reml_score`` up to a constant. This is an estimate: where covariates are
        nearly collinear the true error can be larger.
        ``notes`` says where the model differs from the request and which defaults it took.
        """
        return dict(self._native.summary())

    def dumps(self) -> bytes:
        """The saved model as bytes, for :func:`gamfit.loads`."""
        return self._native.saved()

    def save(self, path: str | Path) -> None:
        """Write the model to ``path``, for :func:`gamfit.load`. A save that fails leaves the
        file as it was."""
        rust_module().write_saved_model_file(path, self.dumps())

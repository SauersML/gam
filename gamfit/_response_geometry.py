"""A fitted model of a response on a manifold."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._binding import rust_module
from ._tables import normalize_table, restore_output_table


@dataclass(frozen=True, slots=True)
class ResponseGeometryModel:
    """A fitted response-geometry GAM.

    The tangent coordinates are fitted jointly as one vector-valued Gaussian GAM
    through the general multi-penalty REML solver, with **one smoothing
    parameter per smooth shared across every coordinate** (the penalty is
    ``Sᵇ ⊗ I_D`` with a single λ_b) and a single pooled isotropic residual
    variance, which makes the fit frame-equivariant. An optional Fisher-Rao
    precision metric couples the coordinate residuals on top of the shared
    smoothing. Fitting, prediction, the summary and persistence are the Rust
    ``gam_predict::response_geometry`` owner; this object holds its saved bytes.
    """

    _model_bytes: bytes

    def _fields(self) -> dict[str, Any]:
        return dict(rust_module().response_geometry_model_fields(self._model_bytes))

    @property
    def response_geometry(self) -> str:
        return str(self._fields()["response_geometry"])

    @property
    def response_columns(self) -> tuple[str, ...]:
        return tuple(self._fields()["response_columns"])

    @property
    def base_point(self) -> Any:
        return np.asarray(self._fields()["base_point"], dtype=float)

    @property
    def coordinates(self) -> str:
        return str(self._fields()["coordinates"])

    @property
    def reference(self) -> int:
        return int(self._fields()["reference"])

    @property
    def training_table_kind(self) -> str:
        return str(self._fields()["training_table_kind"])

    @property
    def tangent_dimension(self) -> int:
        return int(self._fields()["tangent_dimension"])

    @property
    def curvature(self) -> dict[str, Any] | None:
        """κ̂ with its profile CI, verdict and flatness test; ``None`` off a
        constant-curvature geometry."""
        curvature = self._fields()["curvature"]
        return None if curvature is None else dict(curvature)

    def predict(
        self,
        data: Any,
        *,
        return_type: str | None = None,
        include_tangent: bool = False,
    ) -> Any:
        headers, rows, input_kind = normalize_table(data)
        response, tangent = rust_module().response_geometry_predict_table(
            self._model_bytes, headers, rows
        )
        out: dict[str, list[Any]] = {
            name: response[:, idx].tolist()
            for idx, name in enumerate(self.response_columns)
        }
        if include_tangent:
            for idx in range(tangent.shape[1]):
                out[f"tangent_{idx}"] = tangent[:, idx].tolist()
        return restore_output_table(
            out,
            requested=return_type,
            input_kind=input_kind,
            training_kind=self.training_table_kind,
        )

    def summary(self) -> dict[str, Any]:
        return dict(rust_module().response_geometry_summary(self._model_bytes))

    def to_dict(self) -> dict[str, Any]:
        """The saved container as a JSON-compatible mapping."""
        return dict(json.loads(self._model_bytes))

    def dumps(self) -> bytes:
        """Return the serialized response-geometry model."""
        return bytes(self._model_bytes)

    def save(self, path: Any) -> None:
        """Serialise the fitted response-geometry model to ``path``.

        Mirrors :meth:`Model.save`, atomic and durable alike; the resulting
        file round-trips through :func:`gamfit.load`.
        """
        rust_module().write_saved_model_file(path, self._model_bytes)

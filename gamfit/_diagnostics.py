from __future__ import annotations

from dataclasses import dataclass
from html import escape

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Diagnostics:
    """How a model's predictions fit the observed responses of a table.

    - ``observed``, ``residuals``: the responses, and what is left of them after the
      prediction, ``observed - predicted[point_column]``.
    - ``predicted``: the columns of ``predict(..., return_type="dict")``. ``point_column``
      names the point on the response scale among them, and ``f"{point_column}_lower"``
      and ``_upper`` are its interval if one was asked for.
    - ``metrics``: ``n_obs``, ``mae``, ``rmse``, ``bias`` and, when the response varies,
      ``r_squared``. For a binomial model whose observed responses are all 0 or 1: ``n_obs``,
      ``auc``, ``pr_auc``, ``brier``, ``logloss``, ``nagelkerke_r2`` and ``ece``. Every row
      counts once, whatever weight the fit would give it.

    Examples
    --------
    >>> diag = model.diagnose(test)
    >>> diag.metrics["rmse"]
    0.42
    """

    formula: str
    response_name: str
    observed: list[float]
    residuals: list[float]
    predicted: dict[str, NDArray[np.float64]]
    metrics: dict[str, float]
    point_column: str

    def __repr__(self) -> str:
        metric_text = ", ".join(
            f"{name}={value:.6g}" for name, value in self.metrics.items() if name != "n_obs"
        )
        return f"Diagnostics(n_obs={len(self.observed)}, {metric_text})"

    def _repr_html_(self) -> str:
        metric_rows = "".join(
            "<tr>"
            f"<th style='text-align:left;padding:0.25rem 0.75rem 0.25rem 0;'>{escape(name)}</th>"
            f"<td style='padding:0.25rem 0;'>{value:.6g}</td>"
            "</tr>"
            for name, value in self.metrics.items()
        )
        return (
            "<div style='font-family: ui-sans-serif, system-ui, sans-serif;'>"
            "<h3 style='margin:0 0 0.5rem 0;'>Diagnostics</h3>"
            f"<p style='margin:0 0 0.5rem 0;'>{escape(self.formula)}</p>"
            f"<table style='border-collapse:collapse;'>{metric_rows}</table>"
            "</div>"
        )

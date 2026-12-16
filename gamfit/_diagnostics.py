from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Any

from ._binding import rust_module
from ._exceptions import map_exception


def _point_series(predicted: dict[str, list[float]], point_column: str) -> list[float]:
    """Return ``predicted[point_column]`` or name what is missing.

    A predict table carries one response-scale point series under a
    class-determined name; reading a different name is a schema disagreement,
    so it is reported with both the requested column and the columns present
    rather than surfacing as a bare ``KeyError``.
    """
    try:
        return predicted[point_column]
    except KeyError:
        present = ", ".join(sorted(predicted)) or "<none>"
        raise KeyError(
            f"prediction table has no '{point_column}' point column (columns present: {present})"
        ) from None


@dataclass(frozen=True, slots=True)
class Diagnostics:
    """Held-out / in-sample diagnostics for a fitted GAM.

    Bundles observed responses, model-implied predictions, residuals, and
    aggregate fit metrics (MAE, RMSE, bias, optional :math:`R^2`) into a
    single immutable record. Returned by :meth:`Model.diagnose` and rendered
    inline in notebooks via :meth:`_repr_html_`.

    Key fields:

    - ``formula``: the model formula used to produce the predictions.
    - ``response_name``: name of the response column in the input table.
    - ``observed``: actual response values aligned with
      ``predicted[point_column]``.
    - ``residuals``: ``observed - predicted[point_column]`` per row.
    - ``predicted``: the predict-table columns. ``point_column`` names the
      response-scale point series in it (``"posterior_mean"`` for standard and
      location-scale fits, ``"mean"`` for the transformation-normal and
      Bernoulli marginal-slope classes); the optional interval bounds are
      ``f"{point_column}_lower"`` / ``f"{point_column}_upper"``.
    - ``metrics``: scalar fit metrics (``n_obs``, ``mae``, ``rmse``, ``bias``,
      and ``r_squared`` when the response varies).
    - ``interval_lower`` / ``interval_upper``: optional pointwise prediction
      bands when the underlying call requested an interval.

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
    predicted: dict[str, list[float]]
    metrics: dict[str, float]
    interval_lower: list[float] | None = None
    interval_upper: list[float] | None = None
    point_column: str = "posterior_mean"

    @classmethod
    def from_predictions(
        cls,
        *,
        formula: str,
        response_name: str,
        observed: list[float],
        predicted: dict[str, list[float]],
        point_column: str = "posterior_mean",
        binary_response: bool = False,
    ) -> "Diagnostics":
        """Residuals and metrics of ``observed`` against ``predicted[point_column]``.

        ``predicted`` holds the columns of ``predict(..., return_type="dict")``; its
        ``{point_column}_lower`` and ``_upper`` become the interval. The metrics are
        MAE, RMSE, bias and, when the response varies, :math:`R^2`. For a
        ``binary_response`` the point is :math:`P(y=1)` and the metrics are ``auc``,
        ``pr_auc``, ``brier``, ``logloss``, ``nagelkerke_r2`` and ``ece``.

        Examples
        --------
        >>> Diagnostics.from_predictions(
        ...     formula="y ~ s(x)",
        ...     response_name="y",
        ...     observed=[1.0, 2.0, 3.0],
        ...     predicted={"posterior_mean": [1.1, 1.9, 3.2]},
        ... ).metrics["mae"]
        0.13333333333333336
        """
        point = _point_series(predicted, point_column)
        try:
            rust = rust_module()
            scored = rust.diagnostics_from_predictions(observed, point)
            metrics = dict(scored["metrics"])
            if binary_response:
                metrics = {
                    **rust.classification_metrics(observed, point),
                    "n_obs": metrics["n_obs"],
                }
        except Exception as exc:
            raise map_exception(exc) from exc
        return cls(
            formula=formula,
            response_name=response_name,
            observed=observed,
            residuals=list(scored["residuals"]),
            predicted=predicted,
            metrics=metrics,
            interval_lower=predicted.get(f"{point_column}_lower"),
            interval_upper=predicted.get(f"{point_column}_upper"),
            point_column=point_column,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` snapshot of the diagnostics record.

        Returns
        -------
        dict
            Mapping with copies of every field, suitable for JSON-style
            serialization or further inspection.

        Examples
        --------
        >>> diag.to_dict()["metrics"]["rmse"]
        0.42
        """
        return {
            "formula": self.formula,
            "response_name": self.response_name,
            "observed": list(self.observed),
            "residuals": list(self.residuals),
            "predicted": {key: list(value) for key, value in self.predicted.items()},
            "metrics": dict(self.metrics),
            "interval_lower": None if self.interval_lower is None else list(self.interval_lower),
            "interval_upper": None if self.interval_upper is None else list(self.interval_upper),
            "point_column": self.point_column,
        }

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

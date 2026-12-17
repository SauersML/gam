"""``Model.diagnose`` and ``Model.plot``."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np

from ._binding import rust_module
from ._diagnostics import Diagnostics
from .errors import FormulaError
from ._matplotlib import pyplot
from ._tables import table_columns

if TYPE_CHECKING:
    from ._model import Model


def diagnose(model: "Model", data: Any, *, interval: float | None) -> Diagnostics:
    rows, _ = model._table(data)
    fitted = model._prediction_model
    observed = fitted.observed_response(rows)
    response_name = fitted.response_name
    assert response_name is not None  # observed_response refuses a model without one
    predicted = model.predict(data, interval=interval, return_type="dict")
    point = predicted[fitted.point_column]
    scored = rust_module().diagnostics_from_predictions(observed, point)
    metrics = scored["metrics"]
    if fitted.predicts_classes(observed):
        metrics = {
            "n_obs": metrics["n_obs"],
            **rust_module().classification_metrics(observed, point),
        }
    return Diagnostics(
        formula=model.formula,
        response_name=response_name,
        observed=observed,
        residuals=scored["residuals"],
        predicted=predicted,
        metrics=metrics,
        point_column=fitted.point_column,
    )


def plot(model: "Model", data: Any, *, interval: float | None, kind: str, ax: Any | None) -> Any:
    plt = pyplot()
    if kind not in ("prediction", "residuals", "observed_vs_predicted"):
        raise ValueError(
            f"plot kind must be one of: prediction, residuals, observed_vs_predicted; got {kind!r}"
        )
    features = model._prediction_model.prediction_columns
    # With more features, rows sorted by one column trace a zigzag through the others' values.
    if kind == "prediction" and len(features) != 1:
        raise FormulaError(
            f"prediction plots draw the model against its one feature column, but the model "
            f"reads {len(features)} ({features}); use "
            "model.plot_terms() to draw each term's partial effect"
        )
    found = diagnose(model, data, interval=interval if kind == "prediction" else None)
    point, observed = found.predicted[found.point_column], np.asarray(found.observed)
    if ax is None:
        _, ax = plt.subplots()
    rows = {"color": "#0f172a", "s": 18, "alpha": 0.75}
    reference = {"color": "#94a3b8", "linestyle": "--", "linewidth": 1}
    if kind == "prediction":
        x = np.asarray(table_columns(data)[0][features[0]])
        order = np.argsort(x, kind="stable")
        ax.plot(x[order], point[order], color="#1d4ed8", linewidth=2, label=found.point_column)
        if f"{found.point_column}_lower" in found.predicted:
            lower = found.predicted[f"{found.point_column}_lower"]
            upper = found.predicted[f"{found.point_column}_upper"]
            ax.fill_between(
                x[order], lower[order], upper[order], color="#93c5fd", alpha=0.35, label="interval"
            )
        ax.scatter(x, observed, label="observed", **rows)
        ax.set_xlabel(features[0])
        ax.set_ylabel(found.response_name)
        ax.legend()
    elif kind == "residuals":
        ax.scatter(point, found.residuals, **rows)
        ax.axhline(0.0, **reference)
        ax.set_xlabel("predicted mean")
        ax.set_ylabel("residual")
    else:
        ax.scatter(point, observed, **rows)
        ends = [min(point.min(), observed.min()), max(point.max(), observed.max())]
        ax.plot(ends, ends, **reference)
        ax.set_xlabel("predicted mean")
        ax.set_ylabel("observed")
    ax.set_title(f"{model.family_name} ({kind.replace('_', ' ')})")
    return ax


__all__ = ["diagnose", "plot"]

"""``Model.diagnose`` and ``Model.plot``."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from ._binding import rust_module
from ._diagnostics import Diagnostics
from .errors import FormulaError
from ._matplotlib import pyplot
from ._tables import coerce_numeric_vector, table_columns

if TYPE_CHECKING:
    from ._model import Model


def diagnose(
    model: "Model",
    data: Any,
    *,
    y: str | None = None,
    interval: float | None = 0.95,
) -> Diagnostics:
    columns, _kind = table_columns(data)
    response_name = y or model.response_name
    if response_name is None:
        raise FormulaError("could not infer the response column; pass y='column_name'")
    if response_name not in columns:
        raise FormulaError(
            f"response column '{response_name}' is missing from the diagnostic data"
        )
    prediction_columns = {
        name: values for name, values in columns.items() if name != response_name
    }
    predicted = model.predict(
        prediction_columns,
        interval=interval,
        return_type="dict",
    )
    observed = coerce_numeric_vector(columns[response_name], label=response_name)
    fitted = model._prediction_model
    point = predicted[fitted.point_column]
    scored = rust_module().diagnostics_from_predictions(observed, point)
    metrics = scored["metrics"]
    if fitted.binary_response:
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


def plot(
    model: "Model",
    data: Any,
    *,
    y: str | None = None,
    interval: float | None = 0.95,
    kind: str = "prediction",
    ax: Any | None = None,
) -> Any:
    """Plot the model's behaviour on ``data`` with matplotlib."""
    plt = pyplot()

    columns, _table_kind = table_columns(data)
    diagnostics = diagnose(
        model, data, y=y, interval=interval if kind == "prediction" else None
    )
    if ax is None:
        _, ax = plt.subplots()
    if ax is None:
        raise RuntimeError("matplotlib did not return an axes object")

    if kind == "prediction":
        features = model._prediction_model.prediction_columns
        candidate_columns = [name for name in columns if name in features]
        # The full-model prediction is a curve in one column only when it is the
        # model's sole feature: with more, rows sorted by that column trace a
        # zigzag through the other features' values. A term's own effect is a
        # partial effect, which plot_terms draws.
        if len(candidate_columns) != 1:
            raise FormulaError(
                f"prediction plots draw the model against its one feature column, but the model "
                f"reads {len(candidate_columns)} ({candidate_columns}); use "
                "model.plot_terms() to draw each term's partial effect"
            )
        x_name = candidate_columns[0]
        x_values = coerce_numeric_vector(columns[x_name], label=x_name)
        ordering = sorted(range(len(x_values)), key=lambda index: x_values[index])
        x_sorted = [x_values[index] for index in ordering]
        point = diagnostics.predicted[diagnostics.point_column]
        mean_sorted = [point[index] for index in ordering]
        ax.plot(x_sorted, mean_sorted, color="#1d4ed8", linewidth=2, label=diagnostics.point_column)
        if f"{diagnostics.point_column}_lower" in diagnostics.predicted:
            lower, upper = (
                [diagnostics.predicted[f"{diagnostics.point_column}_{end}"][index] for index in ordering]
                for end in ("lower", "upper")
            )
            ax.fill_between(
                x_sorted, lower, upper, color="#93c5fd", alpha=0.35, label="interval"
            )
        if diagnostics.observed:
            observed_sorted = [diagnostics.observed[index] for index in ordering]
            ax.scatter(
                x_sorted,
                observed_sorted,
                color="#0f172a",
                s=18,
                alpha=0.7,
                label="observed",
            )
        ax.set_xlabel(x_name)
        ax.set_ylabel(diagnostics.response_name or "response")
    elif kind == "residuals":
        ax.scatter(
            diagnostics.predicted[diagnostics.point_column],
            diagnostics.residuals,
            color="#0f172a",
            s=18,
            alpha=0.75,
        )
        ax.axhline(0.0, color="#94a3b8", linestyle="--", linewidth=1)
        ax.set_xlabel("predicted mean")
        ax.set_ylabel("residual")
    elif kind == "observed_vs_predicted":
        point = diagnostics.predicted[diagnostics.point_column]
        ax.scatter(
            point,
            diagnostics.observed,
            color="#0f172a",
            s=18,
            alpha=0.75,
        )
        lo = min(min(point), min(diagnostics.observed))
        hi = max(max(point), max(diagnostics.observed))
        ax.plot([lo, hi], [lo, hi], color="#94a3b8", linestyle="--", linewidth=1)
        ax.set_xlabel("predicted mean")
        ax.set_ylabel("observed")
    else:
        raise FormulaError(
            "plot kind must be one of: prediction, residuals, observed_vs_predicted"
        )

    ax.set_title(f"{model.family_name} ({kind.replace('_', ' ')})")
    if kind == "prediction":
        ax.legend()
    return ax


__all__ = ["diagnose", "plot"]

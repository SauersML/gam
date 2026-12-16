"""Plotting entry points.

matplotlib is optional (``pip install 'gamfit[plot]'``). This module imports
without it; each function imports matplotlib when called and raises an
``ImportError`` naming the missing extra when it is not installed.

- :func:`model` -- prediction, residual, or observed-vs-predicted plot of a
  fitted :class:`gamfit.Model` on a data table (same as ``Model.plot``).
- :func:`trace` -- trace and histogram panels for posterior draws (same as
  ``PosteriorSamples.plot_trace``).
- :func:`sae_atom` -- one SAE manifold atom, either inside a fitted SAE or a
  standalone atom.
- :func:`sae_fit` -- every atom of a fitted SAE in one figure.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._model import Model
    from ._sampling import PosteriorSamples


def model(
    model: "Model",
    data: Any,
    *,
    y: str | None = None,
    interval: float | None = 0.95,
    kind: str = "prediction",
    ax: Any | None = None,
) -> Any:
    """Plot a fitted model on ``data`` and return the matplotlib axes.

    ``kind`` is one of ``"prediction"``, ``"residuals"`` or
    ``"observed_vs_predicted"``. A prediction plot is drawn against the data's
    one feature column, as :meth:`gamfit.Model.plot` does; a model with several
    features is drawn term by term with ``model.plot_terms()``. There is no
    ``x=``: the helper stopped taking one when the prediction plot was tied to
    the sole feature, and passing it raised ``TypeError`` on every call.
    """
    from ._diagnose_plot import plot as _plot

    return _plot(model, data, y=y, interval=interval, kind=kind, ax=ax)


def trace(
    samples: "PosteriorSamples",
    *,
    coefficients: Any = None,
    max_panels: int = 8,
) -> Any:
    """Plot trace and histogram panels for posterior draws; return the figure."""
    return samples.plot_trace(coefficients=coefficients, max_panels=max_panels)


__all__ = ["model", "trace"]

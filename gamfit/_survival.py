"""Survival predictions: the curves the engine computed, read at any time."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._binding import rust_module


@dataclass(frozen=True, slots=True)
class TermBlock:
    """The coefficients of one term, ``model.coefficients[start:end]``.

    ``predictor`` says which formula of a marginal-slope model has the term, ``"marginal"`` or
    ``"slope"``. It is ``None`` in a model with one formula.
    """

    name: str
    kind: str
    start: int
    end: int
    predictor: str | None


@dataclass(frozen=True, slots=True)
class CompetingRisksPrediction:
    """Rust-computed joint cause-specific competing-risks prediction."""

    model_class: str
    likelihood_mode: str
    interval_level: float | None
    covariance_source: str | None
    endpoint_names: tuple[str, ...]
    times: Any
    hazard: Any
    hazard_se: Any | None
    hazard_lower: Any | None
    hazard_upper: Any | None
    survival: Any
    survival_se: Any | None
    survival_lower: Any | None
    survival_upper: Any | None
    cumulative_hazard: Any
    cumulative_hazard_se: Any | None
    cumulative_hazard_lower: Any | None
    cumulative_hazard_upper: Any | None
    cif: Any
    cif_se: Any | None
    # Under an interval request the cumulative incidence carries no band: its
    # law depends on every cause's whole curve and no central interval is
    # derived for it, so the Rust core publishes the reason instead (gam#3560).
    cif_band_refusal: str | None
    overall_survival: Any
    overall_survival_se: Any | None
    overall_survival_lower: Any | None
    overall_survival_upper: Any | None
    linear_predictor: Any
    eta_se: Any | None
    eta_lower: Any | None
    eta_upper: Any | None
    #: One array per named per-row quantity, such as ``failure_prob_<cause>``.
    columns: dict[str, Any]
    #: The time up to which ``columns["rmst_overall"]`` is accumulated. ``None``
    #: when the time grid supports no horizon and that column is absent.
    rmst_tau: float | None
    id_column: str | None = None
    row_ids: Sequence[Any] | None = None


@dataclass(frozen=True, slots=True)
class CompetingRisksCIF:
    """Cause-specific cumulative incidence assembled by the Rust core."""

    times: Any
    cif: Any
    overall_survival: Any
    cumulative_hazard: Any
    endpoint_names: tuple[str, ...]


def competing_risks_cif(
    predictions: Mapping[str, SurvivalPrediction] | Sequence[SurvivalPrediction],
    *,
    times: Any,
    endpoint_names: Sequence[str] | None = None,
) -> CompetingRisksCIF:
    """Assemble competing-risks CIFs from cause-specific survival predictions."""
    if isinstance(predictions, Mapping):
        names = tuple(predictions)
        predictions = tuple(predictions.values())
    else:
        names = tuple(f"endpoint_{index + 1}" for index in range(len(predictions)))
    if endpoint_names is not None:
        names = tuple(endpoint_names)
    for name, prediction in zip(names, predictions):
        if not isinstance(prediction, SurvivalPrediction):
            raise TypeError(
                "competing_risks_cif expects SurvivalPrediction objects; "
                f"{name} has type {type(prediction).__name__}"
            )
    times = _query_times(times)
    cumulative_hazard = tuple(
        prediction.cumulative_hazard_at(times) for prediction in predictions
    )
    cif, overall_survival = rust_module().competing_risks_cif(
        times, cumulative_hazard, names
    )
    return CompetingRisksCIF(
        times=times,
        cif=cif,
        overall_survival=overall_survival,
        cumulative_hazard=cumulative_hazard,
        endpoint_names=names,
    )


def _query_times(times: Any) -> Any:
    return np.asarray(times, dtype=float).reshape(-1)


@dataclass(frozen=True, slots=True)
class SurvivalPrediction:
    """Per-row hazard, survival and cumulative-hazard curves on a shared time grid.

    The ``*_at`` methods read a curve at any times. The stored arrays have one row
    per predicted row and one column per entry of ``times``.
    """

    model_class: str
    times: Any
    hazard: Any
    survival: Any
    cumulative_hazard: Any
    #: The linear predictor at each row's own exit time.
    linear_predictor: Any
    #: One array per named per-row quantity: ``failure_prob`` and ``survival_prob``
    #: at the last grid time, ``rmst`` (restricted mean survival), and so on.
    columns: dict[str, Any]
    #: The time up to which ``columns["rmst"]`` is accumulated. ``None`` when the
    #: time grid supports no horizon and that column is absent.
    rmst_tau: float | None = None
    #: The central posterior interval of ``survival`` at the requested ``interval``
    #: and the posterior standard deviations. ``None`` without ``interval=``.
    survival_lower: Any | None = None
    survival_upper: Any | None = None
    survival_se: Any | None = None
    eta_se: Any | None = None
    #: The covariance behind them (#2296): ``"conditional"`` or
    #: ``"smoothing-corrected"``.
    covariance_source: str | None = None
    id_column: str | None = None
    row_ids: Sequence[Any] | None = None

    def _at(self, kind: str, curve: Any, times: Any) -> Any:
        return rust_module().survival_curve_at(kind, self.times, curve, _query_times(times))

    def survival_at(self, times: Any) -> Any:
        """``S(t)``, shape ``(n_rows, len(times))``: 1 at ``t <= 0``, 0 at infinity."""
        return self._at("survival", self.survival, times)

    def hazard_at(self, times: Any) -> Any:
        """The hazard rate, shape ``(n_rows, len(times))``."""
        return self._at("hazard", self.hazard, times)

    def cumulative_hazard_at(self, times: Any) -> Any:
        """``H(t) = -log S(t)``, shape ``(n_rows, len(times))``."""
        return self._at("cumulative_hazard", self.cumulative_hazard, times)

    def survival_se_at(self, times: Any) -> Any | None:
        """The posterior standard deviation of ``S(t)``; ``None`` without ``interval=``."""
        if self.survival_se is None:
            return None
        return self._at("survival_se", self.survival_se, times)

    def survival_interval_at(self, times: Any) -> tuple[Any, Any] | None:
        """``(lower, upper)`` of the posterior interval of ``S(t)``.

        ``None`` when the prediction was made without ``interval=``.
        """
        if self.survival_lower is None:
            return None
        return (
            self._at("survival", self.survival_lower, times),
            self._at("survival", self.survival_upper, times),
        )

    def _chunks(
        self,
        kind: str,
        curve: Any,
        times: Any,
        people_chunk: int | None,
        time_grid_chunk: int | None,
    ) -> Iterator[tuple[slice, slice, Any]]:
        times = _query_times(times)
        for row_start, row_stop, time_start, time_stop in rust_module().survival_chunk_ranges(
            len(curve), len(times), people_chunk, time_grid_chunk
        ):
            rows, columns = slice(row_start, row_stop), slice(time_start, time_stop)
            yield rows, columns, self._at(kind, curve[rows], times[columns])

    def survival_at_chunks(
        self,
        times: Any,
        *,
        people_chunk: int | None = None,
        time_grid_chunk: int | None = None,
    ) -> Iterator[tuple[slice, slice, Any]]:
        """:meth:`survival_at` as ``(row_slice, time_slice, block)`` tiles."""
        return self._chunks("survival", self.survival, times, people_chunk, time_grid_chunk)

    def hazard_at_chunks(
        self,
        times: Any,
        *,
        people_chunk: int | None = None,
        time_grid_chunk: int | None = None,
    ) -> Iterator[tuple[slice, slice, Any]]:
        """:meth:`hazard_at` as ``(row_slice, time_slice, block)`` tiles."""
        return self._chunks("hazard", self.hazard, times, people_chunk, time_grid_chunk)

    def cumulative_hazard_at_chunks(
        self,
        times: Any,
        *,
        people_chunk: int | None = None,
        time_grid_chunk: int | None = None,
    ) -> Iterator[tuple[slice, slice, Any]]:
        """:meth:`cumulative_hazard_at` as ``(row_slice, time_slice, block)`` tiles."""
        return self._chunks(
            "cumulative_hazard", self.cumulative_hazard, times, people_chunk, time_grid_chunk
        )

    def write_survival_at_csv(self, path: str | Path, times: Any) -> None:
        """Write one ``row[, id], time, survival`` line per row and time."""
        ids = None
        if self.id_column is not None and self.row_ids is not None:
            ids = (self.id_column, [str(value) for value in self.row_ids])
        rust_module().write_survival_csv(
            path, self.times, self.survival, _query_times(times), ids
        )

    def risk_score_at(self, horizon: float) -> Any:
        """The cumulative hazard of every row at ``horizon``, one number per row.

        A larger value means earlier expected failure, which is the order
        :meth:`concordance` expects of a risk score.
        """
        return self.cumulative_hazard_at(horizon)[:, 0]

    def concordance(
        self,
        event_times: Any,
        events: Any,
        *,
        risk_score: Any | None = None,
        horizon: Any | None = None,
    ) -> float:
        """Harrell's concordance index (C-index) for this prediction.

        Quantifies how well the model's risk ordering agrees with the
        observed (possibly right-censored) failure ordering: of all
        comparable subject pairs, the fraction the model ranks correctly
        (ties counted as one half). ``0.5`` is chance, ``1.0`` is perfect
        discrimination. Computed by the Rust ``survival_concordance`` routine.

        The risk score defaults to the per-row cumulative hazard at
        ``horizon`` (the largest observed event time when ``horizon`` is
        ``None``) via :meth:`risk_score_at`; higher risk means earlier
        expected failure. Pass an explicit ``risk_score`` to score an
        arbitrary linear predictor or other risk surrogate instead.

        Parameters
        ----------
        event_times : array-like of float
            Observed event / censoring time per row, aligned with this
            prediction's rows.
        events : array-like of float
            Event indicator per row (``1`` = observed failure, ``0`` =
            censored).
        risk_score : array-like of float, optional
            Explicit per-row risk score (higher = higher risk). When
            ``None`` (default) the cumulative hazard at ``horizon`` is used.
        horizon : float, optional
            Evaluation time for the default cumulative-hazard risk score.
            Ignored when ``risk_score`` is supplied. Defaults to the maximum
            observed ``event_times``.

        Returns
        -------
        float
            Harrell's C-index in ``[0, 1]``, or ``nan`` when the sample has no
            comparable pairs (e.g. every row censored) and the C-index is
            undefined.

        Examples
        --------
        >>> prediction.concordance(times, events)
        0.78
        """
        event_times = np.asarray(event_times, dtype=float).reshape(-1)
        if risk_score is None:
            risk_score = self.risk_score_at(event_times.max() if horizon is None else horizon)
        return rust_module().survival_concordance(
            event_times.tolist(),
            np.asarray(risk_score, dtype=float).reshape(-1).tolist(),
            np.asarray(events, dtype=float).reshape(-1).tolist(),
        )

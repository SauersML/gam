"""Survival predictions: the curves the engine computed, read at any time."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    cif_lower: Any | None
    cif_upper: Any | None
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
    predictions: Mapping[str, SurvivalPrediction], *, times: Any
) -> CompetingRisksCIF:
    """Assemble the cumulative incidence of each named endpoint at ``times``.

    ``predictions`` maps a name to the prediction of that endpoint's own model. All must be
    for the same rows.
    """
    for name, prediction in predictions.items():
        if not isinstance(prediction, SurvivalPrediction):
            raise TypeError(
                f"{name!r} must be a SurvivalPrediction, not {type(prediction).__name__}"
            )
    times = _query_times(times)
    cumulative_hazard = tuple(
        prediction.cumulative_hazard_at(times) for prediction in predictions.values()
    )
    cif, overall_survival = rust_module().competing_risks_cif(times, cumulative_hazard)
    return CompetingRisksCIF(
        times=times,
        cif=cif,
        overall_survival=overall_survival,
        cumulative_hazard=cumulative_hazard,
        endpoint_names=tuple(predictions),
    )


def _query_times(times: Any) -> Any:
    return np.asarray(times, dtype=float).reshape(-1)


def _outcomes(event_times: Any, events: Any) -> tuple[list[float], list[float]]:
    return _query_times(event_times).tolist(), _query_times(events).tolist()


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
    #: The covariance behind them: ``"conditional"`` or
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

    def concordance(
        self,
        event_times: Any,
        events: Any,
        *,
        risk_score: Any | None = None,
    ) -> float:
        """How well this prediction ranks its rows: Harrell's concordance index.

        Of all pairs of rows in which it is known who had the event first, the share in which that
        one had the higher predicted risk. A tie counts as one half, so ``0.5`` is chance and
        ``1.0`` a perfect order.

        Parameters
        ----------
        event_times : array-like of float
            When the event happened or follow-up ended, one time per predicted row.
        events : array-like
            1 where the event happened, 0 where follow-up ended without it.
        risk_score : array-like of float, optional
            One number per row; a larger one means an earlier expected event.
            The default is the cumulative hazard at the largest of
            ``event_times``. For another time ``t`` pass
            ``prediction.cumulative_hazard_at(t)``.

        Returns
        -------
        float
            ``nan`` when no pair can be compared, as when every row is censored.

        Examples
        --------
        >>> model.predict(test).concordance(test.time, test.dead)
        """
        event_times, events = _outcomes(event_times, events)
        if risk_score is None:
            risk_score = self.cumulative_hazard_at(max(event_times))
        risk_score = np.asarray(risk_score, dtype=float).reshape(-1).tolist()
        return rust_module().survival_concordance(event_times, risk_score, events)

    def metrics(self, event_times: Any, events: Any) -> dict[str, float]:
        """How well these curves predicted what happened to their rows.

        Use rows that the fit has not seen, and compare models on the same rows. Everybody has to
        be observed from time 0 on.

        Parameters
        ----------
        event_times : array-like of float
            When the event happened or follow-up ended, one time per predicted row.
        events : array-like
            1 where the event happened, 0 where follow-up ended without it.

        Returns
        -------
        dict
            - ``concordance``: how well the rows are ranked, see :meth:`concordance`.
            - ``brier``: the squared difference between the predicted survival and what was seen,
              1 before the event and 0 after it, as a mean over the rows and over time up to the
              largest of ``event_times``. Rows are weighted to make up for the censored ones.
              Smaller is better.
            - ``brier_skill``: by which share ``brier`` is smaller than that of the Kaplan-Meier
              curve of these rows, which knows no covariates. 1 is perfect, and a negative number
              is worse than that curve.
            - ``logloss``: the mean negative log-likelihood of the times. The hazard is taken as
              constant between at most 26 times, the same for every model. Smaller is better.

            A score that these rows do not determine is ``nan``.

        Examples
        --------
        >>> scores = model.predict(test).metrics(test.time, test.dead)
        >>> scores["brier"], scores["brier_skill"]
        """
        event_times, events = _outcomes(event_times, events)
        scores = rust_module().survival_metrics(self.times, self.survival, event_times, events)
        return {"concordance": self.concordance(event_times, events), **scores}

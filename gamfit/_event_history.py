"""Event histories: marked counting processes with smooth covariate and time
effects and an evidence-selected per-subject latent state.

The latent chain is marginalised by adaptive Gauss-Hermite filtering, and the
fit carries a certificate that its coefficients are stationary under a
refinement of the quadrature and of the time mesh. Forecasts are expectations
under the filtered state and the coefficients' posterior, every probability the
chronological integral of a killed process. See ``docs/event-history.md``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

from ._binding import rust_module
from .errors import DataError, FormulaError
from ._tables import _column_payload, _reject_unsupported_dtype, _table_column_views
from ._warnings import emit_inference_warnings

if TYPE_CHECKING:
    from . import _rust


def _positional_index(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise FormulaError(f"{name} must contain integer indices, got {value!r}")
    if value < 0:
        raise FormulaError(f"{name} indices must be nonnegative, got {value!r}")
    return int(value)


def _columns(table: Any) -> dict[str, np.ndarray]:
    """The columns of a table of any kind that :func:`gamfit.fit` takes."""
    return {name: np.asarray(view) for name, view in _table_column_views(table)[0].items()}


def _column(table: Mapping[str, np.ndarray], name: str, which: str) -> np.ndarray:
    """A column of the table that a message calls ``which``."""
    if name not in table:
        raise DataError(f"the {which} table has no column {name!r}; it has {list(table)}")
    return table[name]


def _numbers(
    table: Mapping[str, np.ndarray],
    name: str,
    which: str,
    read: Callable[[Any], float | None] = float,
) -> list[Any]:
    """The cells of a column, each through ``read``."""
    values = _column(table, name, which)
    _reject_unsupported_dtype(name, values.dtype)
    numbers = []
    for row, cell in enumerate(values, start=1):
        try:
            numbers.append(read(cell))
        except (TypeError, ValueError):
            raise DataError(
                f"the {which} table has {str(cell)!r} in row {row} of the column {name!r}, "
                "which is not a number"
            ) from None
    return numbers


def _labels(values: np.ndarray, what: str) -> list[str]:
    """Identifiers as strings, refusing two source values that are unequal
    yet spell the same string (an integer ``1`` and a string ``"1"`` name two
    subjects, and silently merging them would attach one's events to the
    other)."""
    out = [str(v) for v in values]
    first: dict[str, Any] = {}
    for raw, label in zip(values, out):
        seen = first.setdefault(label, raw)
        if seen is not raw and not _same_value(seen, raw):
            raise DataError(
                f"{what} {seen!r} and {raw!r} are different values that spell the same identifier {label!r}"
            )
    return out


def _same_value(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except Exception:
        return False


def _optional_number(value: Any) -> float | None:
    """A number, or ``None`` where a table leaves the cell empty: ``None``, NaN or
    ``pandas.NA``, of which the last two aren't equal to themselves."""
    return float(value) if value is not None and _same_value(value, value) else None


def _covariate(name: str, view: Any) -> Any:
    """A covariate column as every table hands it to the engine, but truth values as the labels
    ``"False"`` and ``"True"``: they are levels here."""
    values = np.asarray(view)
    return [str(v) for v in values] if values.dtype.kind == "b" else _column_payload(name, view)


class EventHistoryPredictor:
    """What a fitted event-history model predicts with: its marks and
    covariates, its probability law and the posterior of its coefficients. It
    holds no training subject's records, so a history brings its own.

    Every forecast is a posterior mean: the probability averaged over the
    coefficients' posterior, with its posterior standard deviation beside it.
    """

    def __init__(self, native: _rust._EventHistoryPredictor) -> None:
        self._predictor = native

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the predictor to ``path`` for :func:`gamfit.load`. Reloaded, it
        forecasts what it forecasts here. No training subject's records are in
        the file."""
        self._predictor.save(os.fspath(path))

    @property
    def mark_names(self) -> list[str]:
        return list(self._predictor.mark_names())

    @property
    def mark_kinds(self) -> dict[str, str]:
        """Kind of every mark: ``recurrent``, ``once``, ``terminal`` or ``measured``."""
        return dict(zip(self._predictor.mark_names(), self._predictor.mark_kinds()))

    @property
    def covariate_names(self) -> list[str]:
        return list(self._predictor.covariate_names())

    @property
    def covariate_levels(self) -> dict[str, list[str]]:
        """Level labels of every categorical covariate (empty for continuous)."""
        return dict(zip(self._predictor.covariate_names(), self._predictor.covariate_levels()))

    @property
    def rank(self) -> int:
        """Rank selected by the approximate structure search.
        Residuals propose rates; differentiated likelihood curvature checks
        loadings, sampled profiles propose priors, and fitted candidates
        are compared using a Laplace criterion."""
        return int(self._predictor.rank())

    def baseline_rates(self, covariates: Mapping[str, Any] | Sequence[Any], times: Sequence[float], *, stratum: int = 0) -> np.ndarray:
        """Each mark's baseline rate ``exp(η⁰)`` at the given times, times ×
        marks: its posterior mean. For a measured mark it is the mean reading, in
        the mark's own unit. The centring law defines what population
        the rate averages over; a late-start population forecast is a different
        conditional quantity."""
        return np.asarray(self._predictor.baseline_rates(
            self._covariate_values(covariates), [float(t) for t in times],
            _positional_index(stratum, "stratum"),
        ))

    def population_forecast(
        self,
        covariates: Mapping[str, Any] | Sequence[Any] | Sequence[tuple[float, Any]],
        start: float,
        horizons: Sequence[float],
        *,
        stratum: int = 0,
    ) -> dict[str, Any]:
        """Forecast from covariate values alone. A reference-centred model
        conditions its reference law on being alive and free of once-only
        diagnoses at ``start``, integrating over unobserved recurrent events.
        A prior-centred model begins with its stationary prior at ``start``.
        ``covariates`` is one record (constant over the window) or a sequence
        of ``(start, record)`` pairs whose first start is at or before
        ``start``."""
        path = self._future(covariates, float(start))
        if not path:
            raise FormulaError("population_forecast needs covariate values")
        out = self._predictor.population_forecast(
            float(start), [float(h) for h in horizons], path, _positional_index(stratum, "stratum")
        )
        return self._forecast_dict(out)

    def forecast_history(
        self,
        entry: float,
        exit: float,
        events: Sequence[tuple[float, Any] | tuple[float, Any, float]],
        covariates: Mapping[str, Any] | Sequence[Any] | Sequence[tuple[float, Any]],
        horizons: Sequence[float],
        *,
        history_start: float | None = None,
        cutoff: float | None = None,
        future: Mapping[str, Any] | Sequence[Any] | Sequence[tuple[float, Any]] | None = None,
        stratum: int = 0,
    ) -> dict[str, Any]:
        """Forecast a history that is not a training subject's, from its own
        records: ``entry`` and ``exit``, ``events`` as ``(time, mark)`` pairs
        (mark names; an event at or before the entry is prior history) and
        ``(time, mark, value)`` for a reading of a measured mark, and
        ``covariates`` as one record holding throughout or ``(start,
        record)`` pairs whose first start is at or before the entry.
        ``history_start`` is the time at or before the entry since when
        ``events`` holds everything that happened, so that a time without
        events counts too; the covariates then start by it. Without it,
        what else happened before the entry is not known. With
        ``cutoff``, the history is cut to what was known then — events at or
        before it, covariate segments begun before it, follow-up ending
        there — so the forecast is the one that could have been made at the
        cutoff, and records after it cannot change it; ``horizons`` and the
        forecast window then open at the cutoff. ``future`` is the covariate
        path over the window as in :meth:`EventHistoryModel.forecast`."""
        event_time = [float(event[0]) for event in events]
        event_marks = [str(event[1]) for event in events]
        event_values = [_optional_number(*event[2:]) if len(event) > 2 else None for event in events]
        record_start = float(entry) if history_start is None else float(history_start)
        segments = self._future(covariates, record_start)
        if not segments:
            raise FormulaError("forecast_history needs the history's covariate values")
        records = [values for _, values in segments]
        starts = [start for start, _ in segments]
        window_start = float(exit) if cutoff is None else float(cutoff)
        path = self._future(future, window_start)
        out = self._predictor.forecast_history(
            float(entry),
            float(exit),
            None if history_start is None else float(history_start),
            event_time,
            event_marks,
            event_values,
            starts,
            records,
            None if cutoff is None else float(cutoff),
            [float(h) for h in horizons],
            path,
            _positional_index(stratum, "stratum"),
        )
        return self._forecast_dict(out)

    def _covariate_values(self, covariates: Mapping[str, Any] | Sequence[Any]) -> list[Any]:
        """One covariate record in the fitted column order; the native model codes
        categorical labels against the fitted levels and refuses unknown ones."""
        if isinstance(covariates, Mapping):
            names = self.covariate_names
            missing = [c for c in names if c not in covariates]
            if missing:
                raise KeyError(f"missing covariates {missing}")
            return [covariates[c] for c in names]
        return list(covariates)

    def _future(
        self,
        future: Mapping[str, Any] | Sequence[Any] | Sequence[tuple[float, Any]] | None,
        start: float,
    ) -> list[tuple[float, list[Any]]]:
        """A covariate path over a window opening at ``start``: ``None`` (the
        current row holds), one covariate record (constant over the window),
        or a sequence of ``(start, record)`` pairs."""
        if future is None:
            return []
        if isinstance(future, Mapping):
            return [(float(start), self._covariate_values(future))]
        pairs = list(future)
        if pairs and all(isinstance(p, tuple) and len(p) == 2 for p in pairs):
            return [(float(t), self._covariate_values(record)) for t, record in pairs]
        return [(float(start), self._covariate_values(pairs))]

    @staticmethod
    def _forecast_dict(out: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "horizons": np.asarray(out["horizons"]),
            "survival": np.asarray(out["survival"]),
            "survival_sd": np.asarray(out["survival_sd"]),
            "expected_counts": np.asarray(out["expected_counts"]),
            "expected_count_sd": np.asarray(out["expected_count_sd"]),
        }


class EventHistoryModel(EventHistoryPredictor):
    """A fitted event-history model: its predictor, what the fit found, and the
    subjects it was fitted to."""

    def __init__(self, native: _rust._EventHistoryModel) -> None:
        super().__init__(native.predictor())
        self._native = native
        self._subject_index = {sid: i for i, sid in enumerate(native.subject_ids())}

    @property
    def subject_ids(self) -> list[str]:
        return list(self._native.subject_ids())

    @property
    def notes(self) -> list[str]:
        """Notes the covariate formulas recorded while this model was fit,
        advisories first.

        An *advisory* says a fitted basis differs from what the formula
        literally requested (for example a cubic-regression ``k`` capped to
        the covariate's distinct values); :func:`fit_event_history` also emits
        each one as a :class:`gamfit.errors.GamInferenceWarning`. An
        *informational* note records a default chosen on the caller's behalf.
        With one formula per mark each note names its mark.
        """
        return [*self._native.inference_notes(), *self._native.informational_notes()]

    @property
    def reference_refinements(self) -> np.ndarray:
        """For each reference grid the fit ran on, the move of any fitted
        coefficient the next grid makes at the fitted coefficients, in
        posterior standard deviations."""
        return np.asarray(self._native.reference_refinements())

    @property
    def reference_masks(self) -> int:
        """How many distinct risk sets the marks define, and so how many
        reference populations the centring ran forward."""
        return int(self._native.reference_masks())

    @property
    def reference_certificate(self) -> float | None:
        """The reference grid's certificate: the moves finer grids make the
        fitted coefficients take, closed by a geometric-tail estimate, in posterior
        standard deviations, within the certificate's tolerance. ``None`` when the
        baselines are centred on the stationary prior."""
        return self._native.reference_certificate()

    @property
    def measurement_noise(self) -> dict[str, float]:
        """For every measured mark, the standard deviation of a reading about its
        predictor and the latent state, in the mark's own unit."""
        return dict(self._native.measurement_noise())

    @property
    def atom_evidence(self) -> np.ndarray:
        """Decrease in the fitted Laplace criterion for each accepted atom.
        This is an approximate structure score, not an exact Bayes factor."""
        return np.asarray(self._native.atom_evidence())

    @property
    def rank_path(self) -> list[dict[str, Any]]:
        """Every rank step the evidence judged: the covariance score's top
        eigenvalue, the standardised gain of that direction, the proposed
        log-rate and whether it sat at the mesh's resolution limit, the
        log-precision of the loading prior the evidence chose, the evidence
        in nats under the score's model and the realised log-likelihood gain
        of the fitted candidate, whether the rate was held on a plateau,
        whether the atom was accepted, and the growth that could not be
        resolved, when the path stopped for that reason: by the quadrature,
        or because the evidence rises for ever as the loadings' prior widens."""
        return [dict(step) for step in self._native.rank_path()]

    @property
    def covariance(self) -> np.ndarray:
        """``C(0)``: the posterior mean of the covariance across marks of the
        latent log-intensity deviations at one time, shape ``(marks, marks)``.
        This is the latent object the model identifies; each atom contributes
        its mode ``a aᵀ`` plus the posterior spread of its loadings. A measured mark
        enters in standard deviations of its training readings."""
        return np.asarray(self._native.covariance())

    @property
    def eigenvalues(self) -> np.ndarray:
        """Eigenvalues of :attr:`covariance`, descending."""
        return np.asarray(self._native.eigenvalues())

    @property
    def eigenvalue_sd(self) -> np.ndarray:
        """Posterior standard deviation of each eigenvalue, from the fit's own
        posterior covariance of the loadings: what says whether a direction
        is resolved."""
        return np.asarray(self._native.eigenvalue_sd())

    @property
    def eigenvectors(self) -> np.ndarray:
        """Unit eigenvectors of :attr:`covariance` as columns."""
        return np.asarray(self._native.eigenvectors())

    @property
    def effective_rank(self) -> float:
        """The participation ratio ``(tr C)² / tr(C²)``: the continuous count
        of directions the covariance uses."""
        return float(self._native.effective_rank())

    @property
    def loadings(self) -> np.ndarray:
        """Factor coordinates of the covariance at the posterior mode, shape
        ``(marks, rank)``, in the canonical gauge: atoms ordered by rate
        (slowest first) and each column signed so its largest entry is
        positive. With distinct rates the temporal covariance identifies
        each atom up to that gauge; at equal rates only :attr:`covariance`
        is identified."""
        return np.asarray(self._native.loadings())

    @property
    def rates(self) -> np.ndarray:
        """Atom rates in the data's time unit."""
        return np.asarray(self._native.rates())

    @property
    def rate_held(self) -> np.ndarray:
        """Whether each atom's rate sits at a limit of the mesh's resolution
        (a static frailty at the slow end, the mesh's own spacing at the fast
        end), where the likelihood is flat in it, so it was held there rather
        than fitted."""
        return np.asarray(self._native.rate_held(), dtype=bool)

    @property
    def atom_log_lambdas(self) -> np.ndarray:
        """Log-precision of each atom's loading prior, chosen by the evidence
        when the atom entered."""
        return np.asarray(self._native.atom_log_lambdas())

    @property
    def log_likelihood(self) -> float:
        return float(self._native.log_likelihood())

    @property
    def reml_score(self) -> float | None:
        return self._native.reml_score()

    @property
    def quadrature(self) -> dict[str, Any]:
        """The certificate: the Gauss-Hermite order and mesh refinement of the
        fit, and the largest coefficient shift (in posterior standard
        deviations) under the next order and the next mesh."""
        return dict(self._native.quadrature())

    def coefficients(self, mark: int | str) -> np.ndarray:
        """Coefficients of one mark's population log-intensity surface: the
        latent term enters as the deviation from a population rate, so
        ``exp(η⁰)`` is the intensity averaged over the latent state."""
        if isinstance(mark, str):
            mark = self.mark_names.index(mark)
        return np.asarray(self._native.coefficients(int(mark)))

    def temporal_covariance(self, lag: float) -> np.ndarray:
        """``C(Δ) = Σ_k E[a_k a_kᵀ] exp(-r_k Δ)`` across a lag of ``lag`` time
        units."""
        return np.asarray(self._native.temporal_covariance(float(lag)))

    def latent_state(self, subject: int | str) -> dict[str, np.ndarray]:
        """The smoothed latent state of one subject: at every node of its
        history, the posterior mean of the atoms (``mean``, nodes × atoms)
        and their posterior covariance (``covariance``, nodes × atoms ×
        atoms) given the whole history, with the node ``time``. A fitted path
        is an uncertain object; its covariance is what propagates that."""
        out = self._native.latent_state(self._subject(subject))
        return {
            "time": np.asarray(out["time"]),
            "mean": np.asarray(out["mean"]),
            "covariance": np.asarray(out["covariance"]),
        }

    def _subject(self, subject: int | str) -> int:
        if isinstance(subject, str):
            return self._subject_index[subject]
        return int(subject)

    def forecast(
        self,
        subject: int | str,
        horizons: Sequence[float],
        future: Mapping[str, Any] | Sequence[Any] | Sequence[tuple[float, Any]] | None = None,
    ) -> dict[str, Any]:
        """Forecast one subject beyond its exit: ``survival`` is the
        probability that no terminal mark has fired by each horizon and
        ``expected_counts`` (horizons × marks) is the expected count of each
        mark — its cumulative incidence when terminal, its first-occurrence
        probability when once-only. ``future`` is the covariate path over the
        window: absent, the row in force at exit holds; a record holds
        constant; ``[(start, record), ...]`` changes at the given times."""
        index = self._subject(subject)
        exit_ = float(self._native.subject_exits()[index])
        path = self._future(future, exit_)
        out = self._native.forecast(index, [float(h) for h in horizons], path)
        return self._forecast_dict(out)

    def pit(self, subject: int | str) -> dict[str, Any]:
        """Predictive PIT of every spell of one subject's follow-up, in time
        order: one per event and, unless an event ended the follow-up, one
        for the censored tail after the last event. ``pit`` is
        ``1 − P(no event in the spell | history)``; ``observed`` says
        whether the spell ended with an event (an unobserved spell's PIT is
        the value its uniform is known to exceed, not a draw of it);
        ``marks`` lists the marks that fired at each spell's end (empty for
        the tail) and ``mark_probabilities`` (spells × marks) the predictive
        probability of each mark given an event then."""
        out = self._native.pit(self._subject(subject))
        names = self.mark_names
        return {
            "time": np.asarray(out["time"], dtype=float),
            "observed": np.asarray(out["observed"], dtype=bool),
            "pit": np.asarray(out["pit"], dtype=float),
            "marks": [[names[m] for m in fired] for fired in out["marks"]],
            "mark_probabilities": np.asarray(out["mark_probabilities"]),
        }

    def pit_distance(self) -> dict[str, Any]:
        """Distance of the predictive PIT distribution from the uniform law
        over the whole cohort: the largest gap between the Kaplan–Meier
        estimate of the PIT distribution — event spells as observations,
        censored tails as uniforms known to exceed their value — and the
        uniform law. Comparing the event PITs alone to the uniform law is
        wrong under censoring (they are uniform on ``[0, 1 − S(exit)]``);
        this estimate has no such floor and equals the ordinary
        Kolmogorov–Smirnov distance when nothing is censored. Returns
        ``distance`` (``None`` for no spells), ``spells`` and ``events``.
        With parameters fitted on the same data it is a summary, not a
        calibrated test."""
        return dict(self._native.pit_distance())

def fit_event_history(
    subjects: Any,
    events: Any,
    covariates: Any = None,
    formula: str | Sequence[str] = "1",
    *,
    marks: Mapping[str, str] | Sequence[str] | None = None,
    id_column: str = "id",
    reference_profiles: Sequence[int] | None = None,
    reference_stratum: Sequence[int] | None = None,
) -> EventHistoryModel:
    """Fit an event-history model.

    Each table may be of any kind that :func:`gamfit.fit` takes, with times as numbers.
    ``subjects`` has columns ``id, entry, exit`` and may have ``history_start``
    (below); ``events`` has ``id, time,
    mark``, and ``value`` when a mark is measured; ``covariates`` has ``id, start``
    and the covariate columns, one row per covariate segment (a subject's
    covariates are constant from ``start`` until its next segment), or is absent
    for a model of time alone. String, boolean or categorical covariate columns
    are categorical covariates; numeric columns are continuous. A missing cell in
    one is refused. ``events`` may be ``[]`` when ``marks`` is given. ``formula``
    is the right-hand side of a gam formula over the covariate columns and
    ``time``, e.g. ``"x + s(time)"``, or ``"1"`` for an intercept alone.

    What happened to a subject before its ``entry`` shapes the latent state it enters
    with, in the fit and in every forecast. An event at or before ``entry`` counts as
    such. ``history_start`` is the time, at or before ``entry``, since when all of the
    subject's events are in ``events``: from then on a time without events counts too,
    and the covariates start by it. Where it is empty (``None`` or NaN), or there is no
    such column, what else happened is not known, and a subject without earlier events
    enters like anybody. Listed events alone say too much of a mark that is common over
    the time they were gathered in, so give ``history_start`` where it is known.

    ``marks`` declares the mark vocabulary and each mark's kind — a mapping
    ``{"relapse": "recurrent", "death": "terminal"}``, or a sequence of names
    that are all recurrent. Without it the names are the distinct values of
    the events' ``mark`` column, all recurrent, which needs at least one event.
    A terminal mark ends follow-up (the subject's ``exit`` is its time), a
    once-only mark removes the subject from that mark's risk set, a recurrent
    mark can fire any number of times.

    A ``measured`` mark never fires. Its rows in ``events`` are readings, such as
    laboratory values: each has a ``value``, which is empty (``None`` or NaN) for
    every other mark. A reading is ``predictor + latent state + noise``: its formula
    gives the mean, the latent state is the one all marks share, so a reading moves
    the risks it goes together with, and the noise is Gaussian with a fitted standard
    deviation (``measurement_noise``). A reading nobody took is no row; readings lie
    between the subject's ``entry`` and ``exit``.

    The rank of the latent covariance is grown from zero by the evidence:
    each atom is proposed by the covariance score of the residuals, its
    loadings get the Gaussian prior whose precision maximises the marginal
    likelihood, and it enters exactly when that prior places the loading's
    posterior mode away from zero.

    ``reference_profiles`` centres the baselines on the risk sets rather than
    on the stationary prior: ``exp(baseline)`` becomes the incidence among
    those still at risk at every time, instead of the rate over the cohort as
    it started. It names one row of ``covariates`` per reference stratum — the
    covariate profile that stratum's reference population carries — and
    ``reference_stratum`` gives each subject's stratum, in the order of the
    ``subjects`` table, as integer indices into ``reference_profiles``. With one
    profile and no strata every subject shares it. The two centrings are the
    same model at rank zero, where there are no loadings to centre.
    """
    rust = rust_module()
    if isinstance(events, (list, tuple)) and not events:  # Records name the columns, and there are none.
        events = dict.fromkeys((id_column, "time", "mark"), ())
    subject_table, event_table = _columns(subjects), _columns(events)
    subject_values = _column(subject_table, id_column, "subjects")
    subject_ids = _labels(subject_values, "subject identifiers")
    if len(set(subject_ids)) != len(subject_ids):
        raise DataError("subject identifiers must be distinct")
    index = {sid: i for i, sid in enumerate(subject_ids)}
    entry = _numbers(subject_table, "entry", "subjects")
    exit_ = _numbers(subject_table, "exit", "subjects")
    history_start = (
        _numbers(subject_table, "history_start", "subjects", _optional_number)
        if "history_start" in subject_table else [None] * len(subject_ids)
    )
    mark_values = _labels(_column(event_table, "mark", "events"), "mark names")
    # The native cohort resolver owns the default vocabulary (the observed marks,
    # all recurrent) and refuses events whose mark is outside the vocabulary.
    if marks is None:
        if not mark_values:
            raise FormulaError(
                "the events table has no rows, so the mark vocabulary must be given: marks={name: kind}"
            )
        declared_marks = None
    elif isinstance(marks, Mapping):
        declared_marks = [(str(k), str(v)) for k, v in marks.items()]
    else:
        declared_marks = [(str(m), "recurrent") for m in marks]
    event_subject = []
    for v in _column(event_table, id_column, "events"):
        label = str(v)
        if label not in index:
            raise DataError(f"event subject {label!r} is not in the subjects table")
        event_subject.append(index[label])
    event_time = _numbers(event_table, "time", "events")
    event_values = (
        _numbers(event_table, "value", "events", _optional_number)
        if "value" in event_table else [None] * len(event_time)
    )
    covariate_views = (
        {id_column: subject_values, "start": [e if h is None else h for e, h in zip(entry, history_start)]}
        if covariates is None else _table_column_views(covariates)[0]
    )
    columns = [
        (name, _covariate(name, view))
        for name, view in covariate_views.items() if name not in (id_column, "start")
    ]
    covariate_table = {name: np.asarray(view) for name, view in covariate_views.items()}
    segment_start = _numbers(covariate_table, "start", "covariates")
    segment_subject = []
    for v in _column(covariate_table, id_column, "covariates"):
        label = str(v)
        if label not in index:
            raise DataError(f"covariate subject {label!r} is not in the subjects table")
        segment_subject.append(index[label])
    segment_row = list(range(len(segment_subject)))
    # The reference population: one covariate row per stratum, and each
    # subject's stratum. Without profiles the baselines keep the stationary
    # prior's centring.
    reference_rows = (
        [] if reference_profiles is None
        else [_positional_index(value, "reference_profiles") for value in reference_profiles]
    )
    if reference_profiles is not None and not reference_rows:
        raise FormulaError("reference_profiles must contain at least one profile row")
    if reference_stratum is not None and not reference_rows:
        raise FormulaError("reference_stratum needs reference_profiles to assign subjects to")
    if not reference_rows:
        subject_stratum: list[int] = []
    elif reference_stratum is None:
        if len(reference_rows) != 1:
            raise FormulaError(
                f"{len(reference_rows)} reference profiles need reference_stratum to say which subject is in which"
            )
        subject_stratum = [0] * len(subject_ids)
    else:
        subject_stratum = [_positional_index(value, "reference_stratum") for value in reference_stratum]
        if len(subject_stratum) != len(subject_ids):
            raise FormulaError(
                f"{len(subject_stratum)} subject strata for {len(subject_ids)} subjects"
            )
        if any(not 0 <= value < len(reference_rows) for value in subject_stratum):
            raise FormulaError(
                f"reference_stratum indices must be in 0..{len(reference_rows) - 1}"
            )
    for row in reference_rows:
        if not 0 <= row < len(segment_start):
            raise FormulaError(
                f"reference profile row {row} is outside the {len(segment_start)} covariate rows"
            )
    native = rust.fit_event_history(
        declared_marks,
        rust.encoded_table_from_columns(columns, []) if columns else None,
        subject_ids,
        entry,
        exit_,
        history_start,
        event_subject,
        event_time,
        mark_values,
        event_values,
        segment_subject,
        segment_start,
        segment_row,
        [str(formula)] if isinstance(formula, str) else [str(f) for f in formula],
        reference_rows,
        subject_stratum,
    )
    # A basis the formula did not literally ask for is never silent (#4002).
    emit_inference_warnings(native.inference_notes())
    return EventHistoryModel(native)

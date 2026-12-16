"""Data-driven choice between topologies.

:func:`select_topology` fits a smooth of each candidate topology and ranks their evidence;
:func:`stack_topologies` mixes the predictions of fitted models.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ._binding import rust_module
from ._exceptions import map_exception
from ._fit_request import fit_request, fit_table, jsonable
from ._model import Model
from ._tables import coerce_numeric_vector, normalize_table, table_columns
from .smooth import Smooth


__all__ = [
    "RankedTopology",
    "TopologyCandidateFailure",
    "TopologySelection",
    "TopologySelectionError",
    "TopologyStack",
    "select_topology",
    "stack_topologies",
]


@dataclass(frozen=True, slots=True)
class TopologyCandidateFailure:
    """A candidate that could not be ranked, and why.

    ``stage`` is ``"assembly"``, ``"fit"`` or ``"evidence"``. ``error`` is the
    exception of a failed fit; its ``checkpoint``, when it has one, resumes the
    fit.
    """

    name: str
    stage: str
    message: str
    evidence_at_failure: float | None
    error: BaseException | None


class TopologySelectionError(ValueError):
    """No candidate could be ranked; ``failures`` says why for each."""

    def __init__(self, failures: Sequence[TopologyCandidateFailure]) -> None:
        self.failures = tuple(failures)
        super().__init__(
            "no topology candidate produced a converged selectable fit: "
            + "; ".join(f"{f.name} [{f.stage}]: {f.message}" for f in self.failures)
        )


@dataclass(frozen=True, slots=True)
class RankedTopology:
    """One candidate's converged fit and its evidence; the lowest score wins."""

    name: str
    score: float
    raw_reml: float
    effective_dim: float
    basis_size: int
    n_obs: int
    model: Model


@dataclass(frozen=True, slots=True)
class TopologySelection:
    """What :func:`select_topology` found.

    ``ranked`` is best first. ``warnings`` says when the REML, LAML and
    Tierney-Kadane scores would order the candidates differently.
    """

    ranked: tuple[RankedTopology, ...]
    failures: tuple[TopologyCandidateFailure, ...]
    warnings: tuple[str, ...]

    @property
    def winner(self) -> RankedTopology:
        return self.ranked[0]


def select_topology(
    data: Any,
    formula: str,
    candidates: Sequence[str] | Mapping[str, str | Smooth] | None = None,
    *,
    latent: str | None = None,
    score: Literal["reml", "laml", "tk"] = "reml",
    score_scale: Literal["per_observation", "raw"] = "per_observation",
    **fit_options: Any,
) -> TopologySelection:
    """Fit every candidate topology and rank their evidence.

    Parameters
    ----------
    data:
        Table-like input accepted by :func:`gamfit.fit`.
    formula:
        A formula whose ``s(..., bs=auto)`` term each candidate fills in, or
        just a response column name: one smooth over every column that the
        response and the options (``weights=``, ``offset=``, ...) do not use.
        In that term, ``period`` and ``origin`` are for the named topologies that
        close, and ``radians`` is for the sphere.
    candidates:
        Topology names: ``"euclidean"``, ``"circle"``, ``"sphere"``,
        ``"torus"``, ``"cylinder"``. Or a mapping from names of your own to
        those or to smooths from :mod:`gamfit.smooth`. The default is every
        named topology that takes the term's number of columns.
    latent:
        With ``latents=``, the latent whose manifold is raced: each candidate's
        name becomes its ``manifold``. Needed only when there are several.
    score:
        ``"tk"`` adds the Tierney-Kadane null-space normalizer to the raw REML
        score, which matters when the candidates' null spaces differ in size.
    score_scale:
        ``"per_observation"`` or ``"raw"``.
    **fit_options:
        Options of :func:`gamfit.fit`, the same for every candidate.

    Raises
    ------
    TopologySelectionError
        If no candidate could be ranked.
    """
    request = fit_request(fit_options, caller="select_topology")
    headers, rows, table_kind = (
        fit_table(data, formula, request) if "~" in formula else normalize_table(data)
    )
    request["training_table_kind"] = table_kind
    if candidates is not None:
        if isinstance(candidates, Mapping):
            named = [(name, jsonable(topology)) for name, topology in candidates.items()]
        else:
            named = [(name, name) for name in candidates]
        if not all(isinstance(name, str) for name, _ in named):
            raise TypeError('a smooth in candidates needs a name: {"mine": smooth}')
    try:
        outcome = rust_module().select_topology_table(
            headers,
            rows,
            formula,
            json.dumps(None if candidates is None else named),
            score,
            score_scale,
            json.dumps(request),
            latent,
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    failures = tuple(TopologyCandidateFailure(**failure) for failure in outcome["failures"])
    if not outcome["ranked"]:
        raise TopologySelectionError(failures)
    ranked = []
    for row in outcome["ranked"]:
        model = Model(_model_bytes=row.pop("model"), _training_table_kind=table_kind)
        ranked.append(RankedTopology(**row, model=model))
    return TopologySelection(tuple(ranked), failures, tuple(outcome["warnings"]))


#: The coverage of the observation band that gives each prediction's standard
#: deviation: wide, but short of the tails where a clamped band is no Gaussian.
_BAND_LEVEL = 0.95


@dataclass(frozen=True, slots=True)
class TopologyStack:
    """A predictive mixture of fitted candidates, from :func:`stack_topologies`.

    ``weights`` sums to one; a candidate that the held-out rows could not score
    has weight zero. ``mean_log_score`` is the held-out mean log score at these
    weights (higher is better).
    """

    weights: dict[str, float]
    mean_log_score: float
    _models: Mapping[str, Model]

    def predict(self, data: Any) -> Any:
        """The mixture's response-scale mean at the rows of ``data``."""
        import numpy as np

        active = [name for name, weight in self.weights.items() if weight != 0.0]
        means = [
            _floats(self._models[name].predict(data, return_type="dict")["posterior_mean"])
            for name in active
        ]
        return np.asarray(
            rust_module().stacked_predictive_mean([self.weights[name] for name in active], means)
        )


def stack_topologies(models: Mapping[str, Model], holdout: Any) -> TopologyStack:
    """Mix fitted models by how well each predicts held-out rows.

    The weights maximise the mean log score of the mixture's predictive density
    on ``holdout`` (Yao, Vehtari, Simpson & Gelman 2018), instead of keeping only
    the winner of a race. Each model's density at a row is Gaussian, with the
    posterior mean and the standard deviation of its observation band; a row
    where that band has no width does not score the model.

    Parameters
    ----------
    models:
        Fitted models by name, such as
        ``{c.name: c.model for c in select_topology(...).ranked}``.
    holdout:
        Rows that none of the models was fitted on, with the response column.
    """
    if not models:
        raise ValueError("stack_topologies needs at least one model")
    response = next(iter(models.values())).response_name
    columns, _ = table_columns(holdout)
    if response not in columns:
        raise ValueError(f"response column {response!r} not found in the held-out rows")
    bands = []
    for name, model in models.items():
        band = model.predict(
            holdout, interval=_BAND_LEVEL, observation_interval=True, return_type="dict"
        )
        if "observation_lower" not in band:
            raise ValueError(f"model {name!r} has no observation interval, so it cannot be stacked")
        bands.append((band, model._class_traits()["point_column"]))
    weights, mean_log_score = rust_module().stack_topologies_gaussian(
        coerce_numeric_vector(columns[response], label=response),
        [_floats(band[point]) for band, point in bands],
        [_floats(band["observation_lower"]) for band, _ in bands],
        [_floats(band["observation_upper"]) for band, _ in bands],
        _BAND_LEVEL,
    )
    return TopologyStack(dict(zip(models, weights)), mean_log_score, dict(models))


def _floats(values: Any) -> list[float]:
    return [float(value) for value in values]

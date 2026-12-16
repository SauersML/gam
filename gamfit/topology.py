"""Topology candidates, and data-driven choice between them.

The constructors (:func:`Circle`, :func:`Cylinder`, :func:`Torus`,
:func:`Sphere`, :func:`EuclideanPatch`) return smooth descriptors for common
closed and open geometries. :func:`select_topology` fits such candidates and
ranks their evidence; :func:`stack_topologies` mixes their predictions.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ._binding import rust_module
from ._exceptions import map_exception
from ._fit_request import fit_request, fit_table
from ._model import Model
from ._tables import coerce_numeric_vector, normalize_table, table_columns
from .smooth import (
    BSpline,
    Duchon,
    PeriodicSplineCurve,
    ShapeConstraintLiteral,
    Smooth,
    Sphere as _SphereSmooth,
    TensorBSpline,
)


__all__ = [
    "Circle",
    "Cylinder",
    "EuclideanPatch",
    "RankedTopology",
    "Sphere",
    "TopologyCandidateFailure",
    "TopologySelection",
    "TopologySelectionError",
    "TopologyStack",
    "Torus",
    "select_topology",
    "stack_topologies",
]


def _periodic_tensor(
    periodic: tuple[bool, bool], n_knots: tuple[int, int], **common: Any
) -> Smooth:
    if min(n_knots) < 4:
        raise ValueError(f"a cubic spline has at least 4 functions; n_knots is {n_knots}")
    marginals = [BSpline(knots=k - 4, periodic=axis) for k, axis in zip(n_knots, periodic)]
    return TensorBSpline(marginals=marginals, **common)


def Circle(
    name: str | None = None,
    n_knots: int = 20,
    *,
    degree: int = 3,
    penalty_order: int = 2,
    output_dim: int = 1,
    by: Any | None = None,
    double_penalty: bool | None = None,
    shape_constraint: ShapeConstraintLiteral | None = None,
) -> Smooth:
    """Closed one-dimensional loop for angular scalar inputs.

    Use for phase, hue, time-of-day, or other periodic coordinates shaped
    like ``(N,)`` or one column. Set ``output_dim`` above one for a closed
    curve embedded in a higher-dimensional response.

    Returns
    -------
    Smooth
        ``PeriodicSplineCurve`` descriptor, for :func:`select_topology`
        candidates or ``smooths=`` mappings.
    """
    return PeriodicSplineCurve(
        name=name,
        n_knots=n_knots,
        degree=degree,
        penalty_order=penalty_order,
        output_dim=output_dim,
        by=by,
        double_penalty=double_penalty,
        shape_constraint=shape_constraint,
    )


def Cylinder(
    name: str | None = None,
    n_knots: tuple[int, int] = (20, 8),
    *,
    by: Any | None = None,
    double_penalty: bool | None = None,
    shape_constraint: ShapeConstraintLiteral | None = None,
) -> Smooth:
    """Tensor topology with one periodic axis and one open axis.

    Use when inputs are shaped ``(N, 2)`` and the first column wraps while
    the second remains Euclidean, such as angle by height or season by trend.

    Returns
    -------
    Smooth
        ``TensorBSpline`` descriptor with periodicity ``(True, False)``.
    """
    return _periodic_tensor(
        (True, False),
        n_knots,
        name=name,
        by=by,
        double_penalty=double_penalty,
        shape_constraint=shape_constraint,
    )


def Torus(
    name: str | None = None,
    n_knots: tuple[int, int] = (20, 20),
    *,
    by: Any | None = None,
    double_penalty: bool | None = None,
    shape_constraint: ShapeConstraintLiteral | None = None,
) -> Smooth:
    """Tensor topology with two periodic axes.

    Use when inputs are shaped ``(N, 2)`` and both columns wrap, such as
    phase by phase or longitude by time-of-day.

    Returns
    -------
    Smooth
        ``TensorBSpline`` descriptor with periodicity ``(True, True)``.
    """
    return _periodic_tensor(
        (True, True),
        n_knots,
        name=name,
        by=by,
        double_penalty=double_penalty,
        shape_constraint=shape_constraint,
    )


def Sphere(
    name: str | None = None,
    n_knots: int = 20,
    *,
    penalty_order: int = 2,
    kernel: str = "sobolev",
    radians: bool = False,
    by: Any | None = None,
    double_penalty: bool | None = None,
    shape_constraint: ShapeConstraintLiteral | None = None,
) -> Smooth:
    """Spherical topology for latitude/longitude style inputs.

    Use for directions on ``S^2`` represented as ``(N, 2)`` coordinates.

    Returns
    -------
    Smooth
        Spherical smooth descriptor.
    """
    return _SphereSmooth(
        name=name,
        n_centers=n_knots,
        penalty_order=penalty_order,
        kernel=kernel,
        radians=radians,
        by=by,
        double_penalty=double_penalty,
        shape_constraint=shape_constraint,
    )


def EuclideanPatch(
    d: int = 2,
    name: str | None = None,
    n_centers: int = 64,
    *,
    centers: Any | None = None,
    m: int = 2,
    length_scale: float | None = None,
    by: Any | None = None,
    double_penalty: bool | None = None,
    shape_constraint: ShapeConstraintLiteral | None = None,
) -> Smooth:
    """Open Euclidean baseline with no periodic axes.

    Use for inputs shaped ``(N, d)`` when no closed topology is assumed.
    For ``d > 1``, pass explicit ``centers``; ``None`` is forwarded so the
    underlying spec reports the required-center error.

    Returns
    -------
    Smooth
        Duchon smooth descriptor marked with the requested Euclidean dimension.
    """
    spec = Duchon(
        name=name,
        centers=n_centers if centers is None and d == 1 else centers,
        m=m,
        length_scale=length_scale,
        by=by,
        double_penalty=double_penalty,
        shape_constraint=shape_constraint,
    )
    spec._gamfit_topology_dim = d
    return spec


#: The topologies a race can name, each with its constructor's defaults. The
#: Euclidean one takes any number of covariates and the engine's own centers.
_BY_NAME: dict[str, Callable[[], Smooth]] = {
    "euclidean": Duchon,
    "circle": Circle,
    "sphere": Sphere,
    "torus": Torus,
    "cylinder": Cylinder,
}


@dataclass(frozen=True, slots=True)
class TopologyCandidateFailure:
    """A candidate that could not be ranked, and why.

    ``stage`` is ``"assembly"``, ``"fit"`` or ``"evidence"``. ``error`` is the
    exception of a failed fit; its ``checkpoint``, when it has one, resumes the
    fit.
    """

    name: str
    stage: str
    error_type: str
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
    candidates: Sequence[str | Smooth | tuple[str, Smooth]] | None = None,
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
        A formula whose ``s(..., type=AUTO)`` term each candidate fills in, or
        just a response column name: one smooth over every column that the
        response and the options (``weights=``, ``offset=``, ...) do not use.
    candidates:
        Topology names (``"euclidean"``, ``"circle"``, ``"sphere"``,
        ``"torus"``, ``"cylinder"``), smooths from this module, or
        ``(name, smooth)`` pairs. The default is every named topology that
        takes the term's number of covariates.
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
    try:
        outcome = rust_module().select_topology_table(
            headers,
            rows,
            formula,
            json.dumps([_candidate(item) for item in candidates or _BY_NAME]),
            candidates is None,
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


def _candidate(item: str | Smooth | tuple[str, Smooth]) -> dict[str, Any]:
    """The engine's description (``CandidateTopology``) of one candidate."""
    if isinstance(item, str):
        if item not in _BY_NAME:
            raise ValueError(f"unknown topology {item!r}; known: {', '.join(_BY_NAME)}")
        name, topology = item, _BY_NAME[item]()
    elif isinstance(item, tuple):
        name, topology = item
    else:
        name, topology = None, item
    if not isinstance(topology, Smooth):
        raise TypeError(f"a topology candidate is a gamfit smooth, not {type(topology).__name__}")
    if topology.by is not None or topology.shape_constraint is not None:
        raise ValueError(
            "a topology candidate takes no by= or shape_constraint=; write them in the "
            "formula's s(..., type=AUTO) term"
        )
    options: dict[str, Any] = {"double_penalty": topology.double_penalty}
    if isinstance(topology, PeriodicSplineCurve):
        kind = "circle"
        options |= {
            "kind": "periodic_spline_curve",
            "n_knots": int(topology.n_knots),
            "degree": int(topology.degree),
            "penalty_order": int(topology.penalty_order),
        }
    elif isinstance(topology, _SphereSmooth) and topology.centers is None:
        kind = "sphere"
        options |= {
            "kind": "sphere",
            "n_centers": int(topology.n_centers),
            "penalty_order": int(topology.penalty_order),
            "kernel": topology.kernel,
            "radians": topology.radians,
        }
    elif (
        isinstance(topology, TensorBSpline)
        and len(topology.marginals) == 2
        and all(isinstance(m.knots, int) and m.degree == 3 for m in topology.marginals)
        and any(marginal.periodic for marginal in topology.marginals)
    ):
        periodic = [marginal.periodic for marginal in topology.marginals]
        kind = "torus" if all(periodic) else "cylinder"
        options |= {
            "kind": "tensor",
            "k": [marginal.knots + 4 for marginal in topology.marginals],
            "periodic": periodic,
        }
    elif (
        isinstance(topology, Duchon)
        and isinstance(topology.centers, int | None)
        and topology.periods is topology.power is None
    ):
        kind = "euclidean"
        options |= {
            "kind": "duchon",
            "m": int(topology.m),
            "centers_int": topology.centers,
            "length_scale": topology.length_scale,
            "required_dim": topology._gamfit_topology_dim,
        }
    else:
        raise TypeError(
            f"this {type(topology).__name__} cannot be a topology candidate: use the "
            "constructors of gamfit.topology, without explicit centers, periods or power"
        )
    return {"name": name or kind, "topology": options}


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
        bands.append(band)
    weights, mean_log_score = rust_module().stack_topologies_gaussian(
        coerce_numeric_vector(columns[response], label=response),
        [_floats(band["posterior_mean"]) for band in bands],
        [_floats(band["observation_lower"]) for band in bands],
        [_floats(band["observation_upper"]) for band in bands],
        _BAND_LEVEL,
    )
    return TopologyStack(dict(zip(models, weights)), mean_log_score, dict(models))


def _floats(values: Any) -> list[float]:
    return [float(value) for value in values]

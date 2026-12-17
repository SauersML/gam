"""Data-driven choice between topologies: :func:`select_topology` fits a smooth of each candidate
topology and ranks their evidence."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._binding import rust_module
from ._fit_request import fit_request, fit_table, jsonable
from ._model import Model
from ._tables import normalize_table
from .smooth import Smooth


__all__ = [
    "RankedTopology",
    "TopologyCandidateFailure",
    "TopologySelection",
    "TopologySelectionError",
    "select_topology",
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
    """One candidate's fitted model and its score; the lowest score wins.

    ``score`` is the ``reml_score`` of ``model.summary()``: the REML or LAML cost in
    nats with the term for the unpenalized directions, which makes it comparable
    between models with different ones.
    """

    name: str
    score: float
    model: Model


@dataclass(frozen=True, slots=True)
class TopologySelection:
    """What :func:`select_topology` found; ``ranked`` is best first."""

    ranked: tuple[RankedTopology, ...]
    failures: tuple[TopologyCandidateFailure, ...]

    @property
    def winner(self) -> RankedTopology:
        return self.ranked[0]


def select_topology(
    data: Any,
    formula: str,
    candidates: Sequence[str] | Mapping[str, str | Smooth] | None = None,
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
        close, and ``radians`` is for the sphere. Without a period, a closed
        column ends where its data end.
    candidates:
        Topology names: ``"euclidean"``, ``"circle"``, ``"sphere"``,
        ``"torus"``, ``"cylinder"``. Or a mapping from names of your own to
        those or to smooths from :mod:`gamfit.smooth`. The default is every
        named topology that takes the term's number of columns. A cylinder
        closes the only column with a period, or else the first.
    **fit_options:
        Options of :func:`gamfit.fit`, the same for every candidate.

    Raises
    ------
    TopologySelectionError
        If no candidate could be ranked.
    """
    request = fit_request(fit_options, caller="select_topology")
    rows, request["training_table_kind"] = (
        fit_table(data, formula, request) if "~" in formula else normalize_table(data)
    )
    if candidates is not None:
        if isinstance(candidates, Mapping):
            named = [(name, jsonable(topology)) for name, topology in candidates.items()]
        else:
            named = [(name, name) for name in candidates]
        if not all(isinstance(name, str) for name, _ in named):
            raise TypeError('a smooth in candidates needs a name: {"mine": smooth}')
    ranked, failed = rust_module().select_topology_table(
        rows, formula, json.dumps(None if candidates is None else named), json.dumps(request)
    )
    failures = tuple(TopologyCandidateFailure(*failure) for failure in failed)
    if not ranked:
        raise TopologySelectionError(failures)
    return TopologySelection(
        tuple(RankedTopology(name, score, Model(native)) for name, score, native in ranked),
        failures,
    )

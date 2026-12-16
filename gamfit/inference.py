"""Empirical Bayes across fitted models: one precision shared by several fits."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._binding import rust_module
from ._model import Model

__all__ = ["SharedPrecisionGroup", "cross_fit_shared_precision_groups"]


@dataclass(frozen=True, slots=True)
class SharedPrecisionGroup:
    """A penalized term that has one precision in all models.

    ``name`` is the name of the term. In a model where the term has another name, ``labels``
    gives it: a mapping from the key of the model to the name there. ``penalty`` picks one
    penalty of the term, by its position from 0, when the term has several (a double-penalty
    smooth, a tensor product). ``shape`` and ``rate`` are those of the Gamma prior on the
    precision.
    """

    name: str
    shape: float = 1.0
    rate: float = 0.0
    labels: Mapping[str | int, str] = field(default_factory=dict)
    penalty: int | None = None


def cross_fit_shared_precision_groups(
    models: Sequence[Model] | Mapping[str, Model],
    groups: Sequence[SharedPrecisionGroup],
) -> dict[str, dict[str, Any]]:
    """Estimate the precisions that models fitted one by one have in common.

    Each group gives one penalized term a single precision ``tau`` across the models, with the
    term's penalty ``S`` (on the function, in each model's own basis) as its prior:
    ``beta | tau ~ N(m, c (tau nu S)^+)``, ``tau ~ Gamma(shape, rate)``. This is one EM
    (Fellner-Schall) step from the fitted models,

    ``tau = (sum_f rank(S_f) + 2 (shape - 1)) / (sum_f E_f + 2 rate)``, with
    ``E_f = nu_f ((beta_f - m_f)' S_f (beta_f - m_f) + tr(S_f Vb_f)) / c_f``,

    where ``Vb_f`` is the model's conditional coefficient covariance, ``c_f`` its scale
    (``sigma²`` for a Gaussian fit) and ``nu_f`` the number that its stored penalty was divided
    by.

    Parameters
    ----------
    models:
        Fitted models, in a sequence or under names. A model without the term of a group does
        not count for that group.
    groups:
        The terms that share a precision.

    Returns
    -------
    dict
        For the name of each group its ``lambda``, which is ``tau``, and in ``fits`` what each
        model contributes; ``implied_lambda`` there is the smoothing parameter of that model
        under the shared precision.

    Raises
    ------
    ValueError
        No models or groups, two groups of one name, a bad prior, a group that no model has,
        penalties of different ranks, or a term with several penalties without ``penalty``.
    """
    fits = dict(models) if isinstance(models, Mapping) else dict(enumerate(models))
    if not all(isinstance(model, Model) for model in fits.values()):
        raise TypeError("models must be fitted gamfit.Model objects")
    for group in groups:
        for key in group.labels:
            if key not in fits:
                raise ValueError(f"the labels of group {group.name!r} name {key!r}, which is no model")
    request = {
        "models": list(fits),
        "groups": [
            {
                "name": group.name,
                "shape": group.shape,
                "rate": group.rate,
                "labels": [group.labels.get(key, group.name) for key in fits],
                "penalty": group.penalty,
            }
            for group in groups
        ],
    }
    updates: dict[str, dict[str, Any]] = json.loads(
        rust_module().cross_fit_shared_precision_groups_json(
            [model._prediction_model for model in fits.values()], json.dumps(request)
        )
    )
    return updates

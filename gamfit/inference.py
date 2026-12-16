"""Inference utilities built on fitted models: full conformal
prediction, and shared-precision empirical Bayes across fits."""

from __future__ import annotations

from ._api import (
    SharedPrecisionGroup,
    cross_fit_shared_precision_groups,
)
from ._full_conformal import (
    glm_full_conformal,
)

__all__ = [
    "cross_fit_shared_precision_groups",
    "glm_full_conformal",
    "SharedPrecisionGroup",
]

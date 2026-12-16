"""Log-ratios, means and the curvature of responses on a manifold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._binding import rust_module

__all__ = [
    "CurvatureEstimate",
    "clr",
    "estimate_curvature",
    "simplex_frechet_mean",
    "sphere_frechet_mean",
]


@dataclass(frozen=True, slots=True)
class CurvatureEstimate:
    """What :func:`estimate_curvature` finds."""

    #: Positive for a sphere, zero for flat space, negative for hyperbolic space, in one over
    #: the squared unit of the responses. Times ``spread**2`` it has no unit.
    curvature: float
    #: The profile-likelihood interval. The lower end is ``-inf`` when the responses do not
    #: bound the curvature from below.
    interval: tuple[float, float]
    #: The likelihood-ratio test of zero curvature, on one degree of freedom.
    flatness_statistic: float
    flatness_p_value: float
    #: The point that the responses scatter around.
    center: NDArray[np.float64]
    #: The standard deviation of the distance from the center in each direction.
    spread: float


def clr(values: Any) -> Any:
    """The centered log-ratios of a composition: the logarithm of each part minus the mean of
    all of them. ``values`` is one composition of positive parts, or one per row."""
    return rust_module().clr(values)


def simplex_frechet_mean(values: Any, weights: Any = None) -> Any:
    """The mean composition in Aitchison geometry: the parts' geometric means, scaled to sum
    to one."""
    return rust_module().simplex_frechet_mean(values, weights)


def sphere_frechet_mean(values: Any, weights: Any = None) -> Any:
    """The unit vector with the least weighted sum of squared angles to the rows of ``values``."""
    return rust_module().sphere_frechet_mean(values, weights)


def estimate_curvature(values: Any, weights: Any = None, *, level: float = 0.95) -> CurvatureEstimate:
    """The curvature of the space that the rows of ``values`` lie in, from how they scatter.

    The rows are coordinates in the stereographic chart around their center, and their distances
    from it are taken as normal noise. So nothing else may move them, such as a predictor. A row
    with a weight has its variance divided by it. ``level`` is the coverage of the interval.

    Use the estimate in a fit as ``response_geometry="constant_curvature(curvature=...)"``.
    """
    return CurvatureEstimate(*rust_module().estimate_curvature(values, weights, level))

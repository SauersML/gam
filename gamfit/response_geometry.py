"""Transforms and means of compositions and directions, for the responses of a
``response_geometry`` fit.

A composition is a row of positive parts whose total means nothing. ``closure``, ``clr`` and
``alr`` take one composition or one per row, and answer in the same shape.
"""

from __future__ import annotations

from typing import Any

from ._binding import rust_module

__all__ = ["alr", "closure", "clr", "simplex_frechet_mean", "sphere_frechet_mean"]


def closure(values: Any) -> Any:
    """The compositions scaled to sum to one. A part may be zero."""
    return rust_module().closure(values)


def clr(values: Any) -> Any:
    """The centered log-ratios: the logarithm of each part minus the mean of all of them."""
    return rust_module().clr(values)


def alr(values: Any, *, reference: int = -1) -> Any:
    """The additive log-ratios: the logarithm of each other part over that of ``reference``."""
    return rust_module().alr(values, reference)


def simplex_frechet_mean(values: Any, weights: Any = None) -> Any:
    """The mean composition in Aitchison geometry: the closure of the parts' geometric means."""
    return rust_module().simplex_frechet_mean(values, weights)


def sphere_frechet_mean(values: Any, weights: Any = None) -> Any:
    """The unit vector with the least weighted sum of squared angles to the rows of ``values``."""
    return rust_module().sphere_frechet_mean(values, weights)

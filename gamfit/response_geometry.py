"""Log-ratios and means of responses on a simplex or a sphere."""

from __future__ import annotations

from typing import Any

from ._binding import rust_module

__all__ = ["clr", "simplex_frechet_mean", "sphere_frechet_mean"]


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

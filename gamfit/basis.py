"""Basis and penalty matrices as NumPy arrays, from the builders that fits use.

For a basis that torch and JAX can differentiate, see ``evaluate`` in :mod:`gamfit.smooth`;
the Duchon basis is only there.
"""

from __future__ import annotations

from ._api import (
    bspline_basis,
    bspline_basis_derivative,
    matern_basis,
    periodic_spline_curve_basis,
    smoothness_penalty,
    sphere_basis,
    sphere_basis_jet,
)

__all__ = [
    "bspline_basis",
    "bspline_basis_derivative",
    "matern_basis",
    "periodic_spline_curve_basis",
    "smoothness_penalty",
    "sphere_basis",
    "sphere_basis_jet",
]

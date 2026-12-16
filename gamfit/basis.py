"""Basis and penalty matrices as NumPy arrays, from the builders that fits use.

For a basis that torch and JAX can differentiate, see ``evaluate`` in :mod:`gamfit.smooth`.
"""

from __future__ import annotations

from ._api import (
    bspline_basis,
    bspline_basis_derivative,
    duchon_basis,
    duchon_function_norm_penalty,
    matern_basis,
    periodic_spline_curve_basis,
    smoothness_penalty,
    sphere_basis,
    sphere_basis_jet,
)

__all__ = [
    "bspline_basis",
    "bspline_basis_derivative",
    "duchon_basis",
    "duchon_function_norm_penalty",
    "matern_basis",
    "periodic_spline_curve_basis",
    "smoothness_penalty",
    "sphere_basis",
    "sphere_basis_jet",
]

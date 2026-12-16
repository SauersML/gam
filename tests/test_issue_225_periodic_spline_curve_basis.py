"""The closed cyclic spline basis and its penalty (#225)."""

from __future__ import annotations

import importlib
import typing

import numpy as np

pytest = typing.cast(typing.Any, importlib.import_module("pytest"))
pytest.importorskip("gamfit._rust")

import gamfit


def test_top_level_periodic_spline_curve_basis_returns_basis_and_penalty() -> None:
    t = np.array([0.0, 0.07, 0.25, 0.5, 0.999_999, 1.0, 1.07, -0.93], dtype=float)
    basis, penalty = gamfit.basis.periodic_spline_curve_basis(t, n_knots=12, degree=3)
    assert basis.shape == (t.size, 12)
    assert penalty.shape == (12, 12)
    # Partition of unity.
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, atol=1e-12)
    # Seam wrap: t=0 and t=1 produce the same basis row.
    np.testing.assert_allclose(basis[0], basis[5], atol=1e-12)
    # Cyclic difference penalty has the constant vector in its nullspace.
    ones = np.ones((12, 1))
    np.testing.assert_allclose(penalty @ ones, 0.0, atol=1e-10)
    # Penalty is symmetric.
    np.testing.assert_allclose(penalty, penalty.T, atol=1e-12)

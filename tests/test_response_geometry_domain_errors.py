"""A point outside a response geometry is the caller's mistake: a ``ValueError`` (#223)."""

from __future__ import annotations

import numpy as np
import pytest

from gamfit._response_geometry import (
    alr,
    closure,
    clr,
    simplex_log_map,
    sphere_exp_map,
    sphere_log_map,
)


def test_sphere_log_map_antipodal_raises_value_error() -> None:
    base = np.array([1.0, 0.0, 0.0])
    antipode = np.array([[-1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="antipodal"):
        sphere_log_map(antipode, base)


def test_sphere_log_map_dimension_mismatch_raises_value_error() -> None:
    base = np.array([1.0, 0.0])
    values = np.array([[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        sphere_log_map(values, base)


def test_sphere_exp_map_dimension_mismatch_raises_value_error() -> None:
    base = np.array([1.0, 0.0, 0.0])
    tangent = np.array([[0.5, 0.5]])
    with pytest.raises(ValueError):
        sphere_exp_map(tangent, base)


def test_closure_rejects_negative_mass_with_value_error() -> None:
    bad = np.array([[1.0, -0.5, 0.5]])
    with pytest.raises(ValueError):
        closure(bad)


def test_clr_rejects_zero_mass_with_value_error() -> None:
    bad = np.array([[0.5, 0.0, 0.5]])
    with pytest.raises(ValueError):
        clr(bad)


def test_alr_rejects_non_finite_input_with_value_error() -> None:
    bad = np.array([[0.3, 0.3, np.nan]])
    with pytest.raises(ValueError):
        alr(bad, reference=-1)


def test_simplex_log_map_rejects_non_positive_with_value_error() -> None:
    base = np.array([0.3, 0.3, 0.4])
    bad = np.array([[1.0, -0.3, 0.3]])
    with pytest.raises(ValueError):
        simplex_log_map(bad, base)

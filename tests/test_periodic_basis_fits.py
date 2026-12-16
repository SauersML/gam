"""Periodic bases and their penalties fit together (#580, #878), one segment or many (#581)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import gamfit
from gamfit import basis, reml
from gamfit.smooth import Duchon


def _r2(y: Any, fitted: Any) -> float:
    y, fitted = np.asarray(y), np.asarray(fitted).reshape(np.shape(y))
    return 1.0 - float(np.sum((y - fitted) ** 2)) / float(np.sum((y - y.mean(axis=0)) ** 2))


def test_periodic_duchon_fit_recovers_a_closed_curve_and_wraps() -> None:
    smooth = Duchon(centers=np.linspace(0.0, 1.0, 16, endpoint=False), periods=(1.0,))
    t = np.arange(600) / 600
    frame, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((16, 2)))
    angle = 2.0 * np.pi * t
    y = np.stack([np.cos(angle), np.sin(angle)], axis=1) @ frame.T
    fit = reml.gaussian_reml_fit(smooth.evaluate(t), y, smooth.penalty())
    assert _r2(y, fit["fitted"]) > 0.99
    start, stop = smooth.evaluate(np.array([0.0, 1.0])) @ np.asarray(fit["coefficients"])
    np.testing.assert_allclose(start, stop, atol=1e-9)


@pytest.mark.parametrize("functions", [12, 16, 20])
def test_periodic_spline_fit_recovers_the_truth(functions: int) -> None:
    """The basis and its penalty have one width, and the pair fits (#878)."""
    t = np.linspace(0.0, 1.0, 60, endpoint=False)
    y = np.cos(2.0 * np.pi * t) + 0.5 * np.sin(4.0 * np.pi * t)
    y = y + 0.05 * np.random.default_rng(0).standard_normal(t.size)
    design, penalty = basis.periodic_spline_curve_basis(t, n_knots=functions)
    assert design.shape == (t.size, functions) and penalty.shape == (functions, functions)
    np.testing.assert_allclose(
        design, basis.bspline_basis(t, np.linspace(0.0, 1.0, functions + 1), periodic=True)
    )
    assert _r2(y, reml.gaussian_reml_fit(design, y, penalty)["fitted"]) > 0.97


def _two_segments() -> tuple[Any, Any, Any, int]:
    n = 60
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    design, penalty = basis.periodic_spline_curve_basis(t, n_knots=10)
    noise = np.random.default_rng(7).standard_normal((2, n))
    y = np.concatenate([np.sin(2.0 * np.pi * t), np.cos(2.0 * np.pi * t)]) + 0.05 * noise.ravel()
    return np.concatenate([design, design]), y, penalty, n


@pytest.mark.parametrize("kind", ["list", "int64", "uintp", "float", "torch"])
def test_batched_fit_takes_any_whole_row_offsets(kind: str) -> None:
    """Each segment is its own fit, whatever holds the offsets (#581)."""
    design, y, penalty, n = _two_segments()
    offsets: Any = [0, n, 2 * n]
    if kind == "torch":
        offsets = pytest.importorskip("torch").tensor(offsets)
    elif kind != "list":
        offsets = np.array(offsets, dtype=kind)
    both = reml.gaussian_reml_fit_batched(design, y, offsets, penalty)
    for segment, rows in enumerate((slice(0, n), slice(n, 2 * n))):
        one = reml.gaussian_reml_fit(design[rows], y[rows], penalty)
        np.testing.assert_allclose(both["fitted"][rows], one["fitted"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(both["lambda"][segment], one["lambda"], rtol=1e-12)


@pytest.mark.parametrize("offsets", [[0.0, 60.5, 120.0], [0, -1, 120]])
def test_batched_fit_refuses_other_row_offsets(offsets: list[float]) -> None:
    design, y, penalty, _ = _two_segments()
    with pytest.raises((TypeError, ValueError), match="row_offsets"):
        gamfit.reml.gaussian_reml_fit_batched(design, y, offsets, penalty)

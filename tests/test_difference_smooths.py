"""``Model.difference_smooth``: the curve of one group minus that of another, with its bands."""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np

pytest: Any = importlib.import_module("pytest")

pytest.importorskip("gamfit._rust")

import gamfit

BY_GROUP = "y ~ g + s(x, by=g, k=10)"
GRID = 50


def _two_groups(family: str, n: int, seed: int, offset: float = 0.0) -> dict[str, Any]:
    """30% of the rows are in group A. The predictor of B is above it by 0.6 cos(pi x) + offset."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    g = np.where(rng.uniform(size=n) < 0.3, "A", "B")
    eta = 0.2 + 0.8 * np.sin(2.0 * np.pi * x)
    eta = eta + np.where(g == "B", 0.6 * np.cos(np.pi * x) + offset, 0.0)
    if family == "gaussian":
        y = eta + 0.5 * rng.standard_normal(n)
    elif family == "poisson":
        y = rng.poisson(np.exp(eta)).astype(float)
    else:
        y = rng.binomial(1, 0.5 * (1.0 + np.tanh(0.5 * eta))).astype(float)
    return {"x": x, "g": g, "y": y}


def _rows(model: Any, **options: Any) -> list[dict[str, Any]]:
    """The rows of B minus A."""
    options = {"simultaneous": True, "n": GRID, "return_type": "list", **options}
    return model.difference_smooth(view="x", group="g", pairs=[("B", "A")], **options)


def _column(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    return np.array([row[key] for row in rows], dtype=float)


@pytest.mark.parametrize("formula", [BY_GROUP, "y ~ s(x) + g"])
@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson"])
def test_difference_and_error_are_those_of_the_model(family: str, formula: str) -> None:
    """The pair (B, A) once gave A minus B, the level of a group was lost by default (#1121), and
    a model of zeros and ones was refused (#2095)."""
    model = gamfit.fit(_two_groups(family, 400, 304_001, offset=1.5), formula, family=family)
    rows = _rows(model)
    grid = _column(rows, "x")
    a, b = (model.design_matrix({"x": grid, "g": np.array([group] * GRID)}) for group in "AB")
    contrast = np.asarray(b.matrix) - np.asarray(a.matrix)
    difference = contrast @ np.asarray(b.coefficients)
    assert difference.mean() > 0.5
    covariance = np.asarray(b.covariance_smoothing_corrected)
    error = np.sqrt(np.einsum("ij,jk,ik->i", contrast, covariance, contrast))
    for found in (rows, _rows(model, marginalise_random=False)):
        assert {(row["level_1"], row["level_2"]) for row in found} == {("B", "A")}
        assert {row["covariance_kind"] for row in found} == {"smoothing-corrected"}
        assert {row["covariance_corrected"] for row in found} == {True}
        np.testing.assert_allclose(_column(found, "diff"), difference, atol=1e-10)
        np.testing.assert_allclose(_column(found, "se"), error, rtol=1e-9, atol=1e-12)


def test_every_pair_of_groups_is_the_default() -> None:
    model = gamfit.fit(_two_groups("gaussian", 200, 7), BY_GROUP)
    table = model.difference_smooth(view="x", group="g", n=12, n_sim=128, simultaneous=True)
    assert len(table) == 12
    assert {*table["level_1"], *table["level_2"]} == {"A", "B"}
    assert table["critical"].iloc[0] >= 1.0
    half = table["critical"] * table["se"]
    np.testing.assert_allclose(table["upper"] - table["diff"], half, rtol=1e-9)
    np.testing.assert_allclose(table["diff"] - table["lower"], half, rtol=1e-9)


def test_simultaneous_band_covers_the_whole_curve() -> None:
    """The full study is in ``bench/pvalue_calibration/pv-bands``."""
    replicates = 60
    level = 0.95
    covered = {True: 0, False: 0}
    for replicate in range(replicates):
        model = gamfit.fit(_two_groups("gaussian", 200, 40_000 + replicate), BY_GROUP)
        for simultaneous in covered:
            band = _rows(model, level=level, simultaneous=simultaneous)
            truth = 0.6 * np.cos(np.pi * _column(band, "x"))
            inside = (_column(band, "lower") <= truth) & (truth <= _column(band, "upper"))
            covered[simultaneous] += int(np.all(inside))
    noise = 2.0 * math.sqrt(level * (1.0 - level) / replicates)
    assert abs(covered[True] / replicates - level) <= noise, covered
    # A band for each point misses somewhere on the curve far more often.
    assert covered[False] / replicates < level - noise, covered

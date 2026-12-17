"""Constant curvature, end to end: the estimate from replicates, and fits in a named space.

The responses are exact images of tangent vectors under the exponential map of the space of
the true curvature, by the formula below.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

pytest: Any = importlib.import_module("pytest")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("gamfit._rust")

import gamfit
from gamfit.response_geometry import estimate_curvature

RESPONSES = ["y0", "y1", "y2"]


def _exp(kappa: float, tangents: Any) -> Any:
    """The exponential map at the origin of the stereographic chart."""
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    root = math.sqrt(abs(kappa))
    if kappa > 0.0:
        return np.tan(root * norms) / root * tangents / norms
    if kappa < 0.0:
        return np.tanh(root * norms) / root * tangents / norms
    return tangents


def _curve(kappa: float, x: Any) -> Any:
    return _exp(
        kappa, 0.12 * np.column_stack([np.sin(1.7 * x), x**2 - 0.33, np.tanh(2.0 * x)])
    )


def _fit(responses: Any, x: Any, geometry: str) -> Any:
    table = pd.DataFrame(responses, columns=RESPONSES).assign(x=x)
    return gamfit.fit(table, "y ~ s(x)", response_geometry=geometry, response_columns=RESPONSES)


@pytest.mark.parametrize("kappa", [-2.0, 0.0, 2.5])
def test_the_curvature_is_estimated_from_replicates(kappa: float) -> None:
    rng = np.random.default_rng(7)
    points = 3.0 + _exp(kappa, 0.2 * rng.standard_normal((600, 3)))
    estimate = estimate_curvature(points)
    low, high = estimate.interval
    assert low < estimate.curvature < high
    assert low <= kappa <= high, estimate
    assert (estimate.flatness_p_value < 0.05) == (kappa != 0.0), estimate
    # A distance is twice the length of its tangent vector in this chart.
    assert estimate.spread == pytest.approx(0.4, rel=0.1)
    np.testing.assert_allclose(estimate.center, 3.0, atol=0.05)
    narrow = estimate_curvature(points, np.full(600, 2.0), level=0.5)
    assert narrow.curvature == pytest.approx(estimate.curvature, abs=1e-6)
    assert low < narrow.interval[0] < narrow.interval[1] < high


def test_a_fit_asks_for_the_curvature() -> None:
    x = np.linspace(-1.0, 1.0, 60)
    with pytest.raises(ValueError, match=r"constant_curvature\(curvature=-1\).*estimate_curvature"):
        _fit(_curve(-2.0, x), x, "constant_curvature")


def test_a_named_curvature_is_held_beside_predictors() -> None:
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(-1.0, 1.0, 240))
    responses = _curve(-1.5, x) + 0.01 * rng.standard_normal((240, 3))
    model = _fit(responses, x, "constant_curvature(curvature=-1.5)")
    assert model.response_geometry == "constant_curvature(curvature=-1.5)"
    at = np.linspace(-0.9, 0.9, 7)
    predicted = model.predict({"x": at}, return_type="dict")
    error = np.column_stack([predicted[name] for name in RESPONSES]) - _curve(-1.5, at)
    assert np.abs(error).max() < 0.01, error

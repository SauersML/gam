"""The constant-curvature response geometry, end to end.

``response_geometry="constant_curvature"`` estimates the curvature from how the responses
spread. That is right only when nothing but noise spreads them. Beside predictors it took the
curve the responses follow for noise: true curvatures of -2, 0 and 2.5 all came out near -20,
and flatness was rejected every time. A fit with predictors has to name its curvature.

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


def _fit(responses: Any, x: Any, formula: str, geometry: str) -> Any:
    table = pd.DataFrame(responses, columns=RESPONSES).assign(x=x)
    return gamfit.fit(table, formula, response_geometry=geometry, response_columns=RESPONSES)


@pytest.mark.parametrize("kappa", [-2.0, 0.0, 2.5])
def test_the_curvature_is_estimated_without_predictors(kappa: float) -> None:
    rng = np.random.default_rng(7)
    responses = _exp(kappa, 0.14 * rng.standard_normal((600, 3)))
    summary = _fit(responses, np.zeros(600), "y ~ 1", "constant_curvature").summary()
    estimate = summary["curvature"]
    assert summary["response_geometry"].startswith("constant_curvature(")
    assert estimate["ci_lo"] <= estimate["kappa_hat"] <= estimate["ci_hi"]
    assert estimate["ci_lo"] <= kappa <= estimate["ci_hi"], estimate
    assert (estimate["flatness_pvalue"] < 0.05) == (kappa != 0.0), estimate
    verdict = "flat" if kappa == 0.0 else "spherical" if kappa > 0.0 else "hyperbolic"
    assert estimate["verdict"] == verdict, estimate


def test_the_curvature_is_not_estimated_beside_predictors() -> None:
    x = np.linspace(-1.0, 1.0, 60)
    with pytest.raises(ValueError, match=r"constant_curvature\(curvature=-1\)"):
        _fit(_curve(-2.0, x), x, "y ~ s(x)", "constant_curvature")


def test_a_named_curvature_is_held_beside_predictors() -> None:
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(-1.0, 1.0, 240))
    responses = _curve(-1.5, x) + 0.01 * rng.standard_normal((240, 3))
    model = _fit(responses, x, "y ~ s(x)", "constant_curvature(curvature=-1.5)")
    summary = model.summary()
    assert summary["response_geometry"] == "constant_curvature(curvature=-1.5)"
    assert summary["curvature"] is None
    at = np.linspace(-0.9, 0.9, 7)
    predicted = model.predict({"x": at}, return_type="dict")
    error = np.column_stack([predicted[name] for name in RESPONSES]) - _curve(-1.5, at)
    assert np.abs(error).max() < 0.01, error

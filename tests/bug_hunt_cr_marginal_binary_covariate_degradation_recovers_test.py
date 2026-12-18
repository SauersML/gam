"""A covariate with two values under `bs='cr'` and `bs='sz'` (#1541, #1542).

Both were refused, since the data hold fewer distinct values than the smooth has
functions. A cubic regression spline now has at most one function per distinct
value, and on two values it is the straight line. The curves of `sz` are
B-splines. Either way the fit has to recover the one contrast such a covariate
has, and to agree with the smooths that always fitted it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import gamfit


def _slope(model: Any, var: str = "x") -> float:
    """Predicted change in the response as ``x`` goes 0 -> 1 (the only contrast a
    binary covariate can carry)."""
    pred = np.asarray(model.predict({var: [0.0, 1.0]}), dtype=float).reshape(-1)
    return float(pred[1] - pred[0])


def _group_contrast(model: Any, group: str) -> float:
    pred = np.asarray(
        model.predict({"x": [0.0, 1.0], "g": [group, group]}), dtype=float
    ).reshape(-1)
    return float(pred[1] - pred[0])


def _binary_linear_data(seed: int, slope: float = 2.0) -> dict:
    rng = np.random.default_rng(seed)
    n = 1000
    x = rng.integers(0, 2, n).astype(float)  # binary {0, 1}
    y = slope * x + rng.normal(0.0, 0.3, n)
    return {"x": x.tolist(), "y": y.tolist()}


def test_cr_on_two_values_recovers_the_slope() -> None:
    d = _binary_linear_data(seed=1541, slope=2.0)
    model = gamfit.fit(d, "y ~ s(x, bs='cr', k=10)")
    s = _slope(model)
    assert 1.7 < s < 2.3, f"bs='cr' binary slope not recovered: {s}"

    splines = gamfit.fit(d, "y ~ s(x, bs='ps', k=10)")
    assert abs(s - _slope(splines)) < 0.15, (
        f"bs='cr' disagrees with bs='ps': {s} vs {_slope(splines)}"
    )


def test_sz_on_two_values_recovers_the_contrasts() -> None:
    # A: +1.5 at x=1, B: -1.5.
    rng = np.random.default_rng(15421)
    n = 1400
    x = rng.integers(0, 2, n).astype(float)
    g = np.where(rng.integers(0, 2, n) == 0, "A", "B")
    y = np.where(g == "A", 1.5 * x, -1.5 * x) + rng.normal(0.0, 0.3, n)
    d = {"x": x.tolist(), "g": g.tolist(), "y": y.tolist()}

    sz = gamfit.fit(d, "y ~ s(x, g, bs='sz')")
    a = _group_contrast(sz, "A")
    b = _group_contrast(sz, "B")
    assert a > 1.2, f"sz binary group A contrast not recovered: {a}"
    assert b < -1.2, f"sz binary group B contrast not recovered: {b}"
    assert a - b > 2.4, f"sz binary groups not distinguished: A={a}, B={b}"

    # The same curves, each penalized on its own.
    fs = gamfit.fit(d, "y ~ fs(x, g)")
    assert abs(a - _group_contrast(fs, "A")) < 0.5, "sz vs fs disagree (A)"
    assert abs(b - _group_contrast(fs, "B")) < 0.5, "sz vs fs disagree (B)"


def test_cr_of_default_size_fits_two_values() -> None:
    d = _binary_linear_data(seed=99, slope=-1.0)
    model = gamfit.fit(d, "y ~ s(x, bs='cr')")
    assert -1.3 < _slope(model) < -0.7, "auto-k binary cr slope not recovered"

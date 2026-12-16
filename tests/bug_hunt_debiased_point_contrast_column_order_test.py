"""``debiased_functional`` at a point or a contrast works when the response is the first training
column, and is ``predict`` there (#1621).
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd

pytest: Any = importlib.import_module("pytest")

pytest.importorskip("gamfit._rust")

import gamfit


def _fit_response_first() -> tuple[Any, pd.DataFrame]:
    rng = np.random.default_rng(20240629)
    n = 800
    x = rng.uniform(0.0, 1.0, n)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.1, n)
    # Response column FIRST — the natural order matching "y ~ s(x)".
    df = pd.DataFrame({"y": y, "x": x})
    assert list(df.columns) == ["y", "x"]
    model = gamfit.fit(df, "y ~ s(x)")
    return model, df


def _predict_at(model: Any, x0: float) -> float:
    out = model.predict(pd.DataFrame({"x": [x0]}))
    return float(np.asarray(out).ravel()[0])


def test_point_functional_works_with_response_first_columns() -> None:
    model, df = _fit_response_first()
    x0 = 0.3

    # Must not raise on the natural response-first column order (#bug).
    res = model.debiased_functional(df, target="point", x0={"x": x0})

    expected = _predict_at(model, x0)
    assert np.isfinite(res["theta_plugin"]), res
    # Plug-in point functional m(x0) == predict(x0) for Gaussian/identity.
    assert abs(res["theta_plugin"] - expected) < 1e-5, (
        f"point plug-in {res['theta_plugin']!r} != predict(x0)={expected!r}"
    )
    assert np.isfinite(res["theta_debiased"]), res


def test_contrast_functional_works_with_response_first_columns() -> None:
    model, df = _fit_response_first()
    x0, x1 = 0.25, 0.75

    res = model.debiased_functional(
        df, target="contrast", x0={"x": x0}, x1={"x": x1}
    )

    expected = _predict_at(model, x0) - _predict_at(model, x1)
    assert np.isfinite(res["theta_plugin"]), res
    # The signal sin(2*pi*x) makes m(0.25) - m(0.75) clearly non-zero, so this
    # is not a trivially-satisfiable assertion.
    assert abs(expected) > 0.5, expected
    assert abs(res["theta_plugin"] - expected) < 1e-5, (
        f"contrast plug-in {res['theta_plugin']!r} != "
        f"predict(x0)-predict(x1)={expected!r}"
    )

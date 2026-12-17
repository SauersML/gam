"""A shaped smooth has its shape everywhere, not only on a grid.

The constraint is the exact cone on the control points of the spline
(``crates/gam-terms/src/basis/shape_constraints.rs``), and only an open spline
can have one. A monotone or convex fit holds its shape on a grid far finer than
the knots, including between clustered ones, and the other smooths refuse
``shape=``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import gamfit


def _clustered_frame(seed: int = 7, n: int = 400) -> pd.DataFrame:
    # Half the data packed into [0, 0.1] so quantile knots are strongly
    # non-uniform; the truth has a sharp rise there and a flat tail.
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.uniform(0.0, 0.1, n // 2), rng.uniform(0.1, 1.0, n // 2)])
    y = np.tanh(40.0 * (x - 0.05)) + rng.normal(0.0, 0.15, x.size)
    return pd.DataFrame({"x": x, "y": y})


def _fine_grid(df: pd.DataFrame, n: int = 20001) -> pd.DataFrame:
    return pd.DataFrame({"x": np.linspace(df["x"].min(), df["x"].max(), n)})


def test_monotone_fit_is_monotone_on_a_grid_finer_than_the_knots() -> None:
    df = _clustered_frame()
    model = gamfit.fit(df, "y ~ s(x, shape=monotone_increasing)")
    pred = np.asarray(model.predict(_fine_grid(df)), dtype=float)
    scale = float(np.ptp(pred))
    assert scale > 0.5, "fit collapsed; the shape check below would be vacuous"
    # The cone certifies f' ≥ 0 on every knot span, so no step of a 20001-point
    # grid may decrease beyond floating-point rounding of the prediction.
    assert np.min(np.diff(pred)) >= -1e-10 * scale


def test_convex_fit_is_convex_on_a_grid_finer_than_the_knots() -> None:
    rng = np.random.default_rng(11)
    x = np.concatenate([rng.uniform(0.0, 0.15, 200), rng.uniform(0.15, 1.0, 200)])
    y = np.abs(x - 0.4) + 0.3 * np.sin(12.0 * x) + rng.normal(0.0, 0.05, x.size)
    df = pd.DataFrame({"x": x, "y": y})
    model = gamfit.fit(df, "y ~ s(x, shape=convex)")
    grid = _fine_grid(df)
    pred = np.asarray(model.predict(grid), dtype=float)
    h = float(grid["x"].iloc[1] - grid["x"].iloc[0])
    second = np.diff(pred, 2) / (h * h)
    curvature_scale = float(np.max(np.abs(second)))
    assert curvature_scale > 0.0
    # Rounding in a second difference is ~eps·|f|/h²; allow a few ulps of that.
    rounding = 16.0 * np.finfo(float).eps * float(np.max(np.abs(pred))) / (h * h)
    assert np.min(second) >= -rounding


@pytest.mark.parametrize("term", ["duchon(x, centers=8", "cyclic(x, period=1"])
def test_other_smooths_refuse_a_shape(term: str) -> None:
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, 200)
    df = pd.DataFrame({"x": x, "y": x + rng.normal(0.0, 0.1, x.size)})
    with pytest.raises(ValueError, match=r"(?i)shape"):
        gamfit.fit(df, f"y ~ {term}, shape=monotone_increasing)")

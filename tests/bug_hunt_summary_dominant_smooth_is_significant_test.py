"""A dominant smooth is significant in ``summary()`` (#2142).

With ``y = sin(2*pi*x1) + 0.35*x2 + noise`` the term ``s(x1)`` is almost the
entire signal. A Wald test that ordered its directions by raw coefficient
variance gave it ``chi_sq ~ 1.74``, ``p ~ 0.99``: a wiggly smooth's signal lies
in its best-determined directions, which that ordering drops first.
"""

import os

os.environ.setdefault("GAM_LOG", "off")

import numpy as np
import pandas as pd

import gamfit


def _fit(seed, n=300):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 1, n)
    x2 = rng.uniform(0, 1, n)
    y = np.sin(2 * np.pi * x1) + 0.35 * x2 + rng.normal(0, 0.3, n)
    d = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    return gamfit.fit(d, "y ~ s(x1)+s(x2)", family="gaussian")


def test_dominant_smooth_is_significant():
    for seed in (1, 3, 11, 21, 42):
        rows = {r["name"]: r for r in _fit(seed).summary().smooth_terms}
        row = rows["s(x1)"]
        assert row["p_value"] < 1e-3 and row["chi_sq"] > 50.0, f"seed {seed}: {row}"
        assert 0.0 <= rows["s(x2)"]["p_value"] <= 1.0, rows["s(x2)"]


def test_pure_noise_smooth_is_not_significant():
    rng = np.random.default_rng(0)
    n = 400
    x1, z = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    d = pd.DataFrame({"y": np.sin(2 * np.pi * x1) + rng.normal(0, 0.3, n), "x1": x1, "z": z})
    model = gamfit.fit(d, "y ~ s(x1)+s(z)", family="gaussian")
    rows = {r["name"]: r for r in model.summary().smooth_terms}
    assert rows["s(x1)"]["p_value"] < 1e-3, rows["s(x1)"]
    assert rows["s(z)"]["p_value"] > 0.02, rows["s(z)"]


def test_tensor_beside_a_factor_is_found_only_when_it_is_there():
    """gam#4563: a tensor smooth has one smoothing parameter per margin."""
    n = 240
    rng = np.random.default_rng(31)
    x, z = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    g = rng.integers(0, 3, n)
    noise = np.random.default_rng(4563).standard_normal(n)
    for surface, found in ((2.0 * np.sin(2.5 * x * z), True), (0.0, False)):
        d = pd.DataFrame({"x": x, "z": z, "g": [f"g{level}" for level in g]})
        d["y"] = 0.8 * g + surface + 0.25 * noise
        model = gamfit.fit(d, "y ~ factor(g) + te(x, z)", family="gaussian")
        (row,) = [r for r in model.summary().smooth_terms if r["name"].startswith("te(")]
        p = row["p_value"]
        assert p is not None, row
        assert p < 0.01 if found else p > 1e-6, row

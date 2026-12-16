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

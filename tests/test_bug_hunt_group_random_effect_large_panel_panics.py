"""Regression test: a ``group()`` random-effect fit must not panic on large panels.

From 256 coefficients on, a random-intercept model ``y ~ group(site)`` takes the sparse exact
solver. Its smoothing correction once read an empty placeholder instead of the penalized Hessian,
and the fit aborted. A panel of 255 groups is an ordinary size, so the test fits one and compares
the group means with those that the data were drawn from.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import gamfit


def _make_panel(n_groups: int, per_group: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    true_effect = rng.normal(0.0, 2.0, n_groups)
    intercept = 5.0
    rows = []
    for i in range(n_groups):
        for _ in range(per_group):
            rows.append((f"g{i}", intercept + true_effect[i] + rng.normal(0.0, 1.0)))
    df = pd.DataFrame(rows, columns=["site", "y"])
    true_group_mean = intercept + true_effect
    return df, true_group_mean


def test_group_random_intercept_fits_large_panel() -> None:
    # 300 groups => p = 301 >= 256: pre-fix this aborts inside the Rust boundary
    # at the empty (0x0) Hessian Cholesky solve. The same model at 254 groups
    # fits cleanly, so the only difference is the geometry-selection branch.
    n_groups = 300
    df, true_group_mean = _make_panel(n_groups, per_group=20, seed=0)

    model = gamfit.fit(df, "y ~ group(site)", family="gaussian")

    # The fit must produce a usable model with a finite corrected-AIC score.
    aic_corrected = model.summary().aic_corrected
    assert aic_corrected is not None and np.isfinite(aic_corrected)

    # And it must actually recover the group structure it was generated from:
    # one prediction per group should track the true per-group mean closely.
    one_per_group = pd.DataFrame({"site": [f"g{i}" for i in range(n_groups)]})
    pred = np.asarray(model.predict(one_per_group)).ravel()
    assert pred.shape == (n_groups,)
    assert np.all(np.isfinite(pred))

    corr = np.corrcoef(pred, true_group_mean)[0, 1]
    # The identical model at 254 groups achieves corr ~= 0.99; require a clear
    # recovery (shrinkage keeps this below 1.0) well above chance.
    assert corr > 0.9, f"random-intercept BLUPs failed to recover group means: corr={corr}"

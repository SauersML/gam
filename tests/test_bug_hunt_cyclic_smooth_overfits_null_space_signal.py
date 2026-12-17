"""A cyclic P-spline on constant-plus-noise data is the REML fit (#1366).

The constant is the null space of the cyclic bending penalty, so REML usually
sends the smoothing parameter to infinity and the curve is flat. It does not on
every sample: at seed 1 the restricted likelihood has an interior maximum and
the REML curve has an RMS wiggle of 0.026. The fit is therefore compared with a
REML fit computed here from a cyclic B-spline basis and its second-difference
penalty, not with a flat line. An un-normalized penalty (#1366) stopped short of
that optimum.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import gamfit

PERIOD = 2.0 * np.pi
GRID = np.linspace(0.05, PERIOD - 0.05, 60)


def _cyclic_basis(x: np.ndarray, k: int) -> np.ndarray:
    """Uniform periodic cubic B-splines: the distance to each knot, wrapped."""
    u = np.abs((x[:, None] * k / PERIOD - np.arange(k) + k / 2) % k - k / 2)
    return np.where(u < 1, 2 / 3 - u**2 + u**3 / 2, np.clip(2 - u, 0, None) ** 3 / 6)


def _reml_curve(x: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """The Gaussian REML fit on ``GRID``, its smoothing parameter by grid search."""
    second_difference = np.roll(np.eye(k), -1, 1) - 2 * np.eye(k) + np.roll(np.eye(k), 1, 1)
    penalty, vectors = np.linalg.eigh(second_difference.T @ second_difference)
    penalty[0] = 0.0
    design = _cyclic_basis(x, k) @ vectors
    gram, moment = design.T @ design, design.T @ y
    best = (np.inf, np.zeros(k))
    for rho in np.arange(-10.0, 25.0, 0.1):
        hessian = gram + np.exp(rho) * np.diag(penalty)
        beta = np.linalg.solve(hessian, moment)
        deviance = y @ y - moment @ beta
        score = (
            (len(y) - 1) * np.log(deviance)
            + np.linalg.slogdet(hessian)[1]
            - (k - 1) * rho
        )
        if score < best[0]:
            best = (score, beta)
    return _cyclic_basis(GRID, k) @ vectors @ best[1]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cyclic_pspline_on_flat_data_is_the_reml_fit(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, PERIOD, 400))
    y = 2.0 + 0.3 * rng.standard_normal(400)
    model = gamfit.fit(
        pd.DataFrame({"x": x, "y": y}),
        "y ~ s(x, periodic=true, period=2*pi)",
        family="gaussian",
    )
    curve = np.asarray(model.predict(pd.DataFrame({"x": GRID}))).ravel()
    distance = float(np.sqrt(np.mean((curve - _reml_curve(x, y, 20)) ** 2)))
    assert distance < 5e-3, f"RMS distance from the REML curve: {distance}"
    edf = float(model.summary().edf_total)
    assert edf < 2.5, f"EDF {edf} on data whose signal is in the penalty null space"

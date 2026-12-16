"""Posterior draws respect ``nonnegative()``, ``nonpositive()`` and ``linear(min, max)`` (#1507).

``model.sample()`` drew an unconstrained Gaussian around the bound, so about half of the
draws were on the forbidden side. A draw of the fit without the bound now moves to its
nearest feasible point. The reported coefficient is the mean of that law, so it has to be
the mean of the draws, up to their Monte Carlo error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import gamfit

# The bounds hold up to rounding.
FEASIBLE_TOL = 1e-6


def _estimate_and_draws(frame, formula, *, low, high, **options):
    model = gamfit.fit(frame, formula, **options)
    draws = model.sample(frame, samples=3000, seed=1).to_numpy()[:, 1]
    assert draws.min() >= low - FEASIBLE_TOL, f"{formula}: a draw at {draws.min()}"
    assert draws.max() <= high + FEASIBLE_TOL, f"{formula}: a draw at {draws.max()}"
    estimate = model.summary().coefficients[1]["estimate"]
    # The moments are certified to a thousandth of the spread, the draws are independent.
    error = draws.std() * (5.0 / np.sqrt(len(draws)) + 5e-3)
    assert abs(draws.mean() - estimate) <= error + FEASIBLE_TOL, (
        f"{formula}: reported {estimate}, and the draws average {draws.mean()}"
    )
    return estimate, draws


@pytest.mark.parametrize(
    ("slope", "formula", "low", "high", "bound"),
    [
        (-3.0, "y ~ nonnegative(x)", 0.0, np.inf, 0.0),
        (3.0, "y ~ nonpositive(x)", -np.inf, 0.0, 0.0),
        (-3.0, "y ~ linear(x, min=-1, max=1)", -1.0, 1.0, -1.0),
    ],
)
def test_a_bound_far_from_the_free_slope_holds_every_draw(slope, formula, low, high, bound):
    rng = np.random.default_rng(2)
    x = rng.standard_normal(200)
    frame = pd.DataFrame({"x": x, "y": slope * x + 0.5 * rng.standard_normal(200)})
    estimate, draws = _estimate_and_draws(frame, formula, low=low, high=high)
    assert abs(estimate - bound) <= FEASIBLE_TOL
    assert np.abs(draws - bound).max() <= FEASIBLE_TOL


def test_a_bound_near_the_free_slope_of_a_binomial_fit_holds_some_draws():
    rng = np.random.default_rng(11)
    x = rng.standard_normal(400)
    x = np.concatenate([x, x])
    # Every x once as a success and once as a failure: the free slope is exactly zero. A
    # shrinkage penalty would take its spread to zero as well.
    frame = pd.DataFrame({"x": x, "y": np.repeat([0, 1], 400)})
    estimate, draws = _estimate_and_draws(
        frame,
        "y ~ linear(x, min=0, double_penalty=false)",
        low=0.0,
        high=np.inf,
        family="binomial",
    )
    assert estimate > 0.0
    assert abs((draws <= FEASIBLE_TOL).mean() - 0.5) < 0.05


def test_a_bound_out_of_reach_moves_nothing():
    rng = np.random.default_rng(7)
    x = rng.standard_normal(300)
    frame = pd.DataFrame({"x": x, "y": 2.0 * x + 0.5 * rng.standard_normal(300)})
    estimate, draws = _estimate_and_draws(frame, "y ~ nonnegative(x)", low=0.0, high=np.inf)
    free = gamfit.fit(frame, "y ~ x").summary().coefficients[1]
    assert abs(estimate - free["estimate"]) <= 1e-6
    assert abs(draws.std() / free["std_error"] - 1.0) < 0.05

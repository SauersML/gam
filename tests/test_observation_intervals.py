"""The interval of a new observation that `predict` returns beside the one of the mean."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import gamfit


# A binomial model once returned no such columns, and did not say so (#811).
@pytest.mark.parametrize(
    "family, link",
    [("poisson", None), ("binomial", None), ("binomial", "probit"), ("binomial", "cloglog")],
)
def test_predict_returns_the_interval_of_a_new_observation(family: str, link: str | None) -> None:
    rng = np.random.default_rng(6)
    x = rng.uniform(0.0, 1.0, 2000)
    if family == "binomial":
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(0.5 - 2.0 * x)))
    else:
        y = rng.poisson(np.exp(0.3 + x))
    model = gamfit.fit(pd.DataFrame({"x": x, "y": y}), "y ~ s(x)", family=family, link=link)
    rows = pd.DataFrame({"x": np.linspace(0.1, 0.9, 8)})
    out = model.predict(rows, interval=0.95, observation_interval=True)
    unasked = model.predict(rows, interval=0.95)
    assert not {"observation_lower", "observation_upper"} & set(unasked.columns)
    names = ["observation_lower", "posterior_mean", "observation_upper"]
    lower, mean, upper = out[names].to_numpy().T
    assert np.all((0.0 <= lower) & (lower <= mean) & (mean <= upper)), out
    assert np.all(upper - lower >= out["posterior_mean_upper"] - out["posterior_mean_lower"]), out
    if family == "binomial":
        assert np.all(upper <= 1.0), out


# The interval holds the quantiles of a new observation, which is 0 or 1. An event of a
# probability below 2.5 % is outside a 95 % interval.
def test_the_interval_of_a_rare_event_leaves_out_the_event() -> None:
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, 4000)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(5.0 - 0.8 * x)))
    model = gamfit.fit(pd.DataFrame({"x": x, "y": y}), "y ~ s(x)", family="binomial")
    rows = pd.DataFrame({"x": np.linspace(0.1, 0.9, 8)})
    out = model.predict(rows, interval=0.95, observation_interval=True)
    assert np.all(out["posterior_mean"] < 0.025), "the event is not rare"
    assert np.all((out["observation_lower"] == 0.0) & (out["observation_upper"] == 0.0)), out


# An observation of weight 9 has a third of the standard deviation. The interval once ignored
# the weights (#2077).
def test_the_interval_of_a_new_observation_uses_its_weight() -> None:
    rng = np.random.default_rng(2077)
    x = rng.uniform(-2.0, 2.0, 2000)
    w = np.where(x < 0.0, 9.0, 1.0)
    y = 2.0 + 0.7 * x + rng.normal(0.0, 1.0 / np.sqrt(w))
    model = gamfit.fit({"x": x, "y": y, "w": w}, "y ~ s(x)", weights="w")
    out = model.predict(
        {"x": [-1.0, 1.0], "w": [9.0, 1.0]},
        interval=0.9,
        observation_interval=True,
        return_type="dict",
    )
    heavy, light = np.subtract(out["observation_upper"], out["observation_lower"])
    assert abs(heavy / light - 1.0 / 3.0) < 0.02, (heavy, light)

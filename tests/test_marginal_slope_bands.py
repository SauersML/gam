"""The bands of a marginal-slope model reach Python (#1049). Their coverage is tested in Rust."""

from __future__ import annotations

from math import erf, sqrt

import numpy as np

import gamfit


def test_a_prediction_and_the_draws_carry_the_same_band() -> None:
    rng = np.random.default_rng(1049)
    z, bmi = rng.normal(size=600), rng.normal(25.0, 3.0, 600)
    truth = [0.5 + 0.5 * erf(eta / sqrt(2.0)) for eta in -0.3 + 0.7 * z + 0.04 * (bmi - 25.0)]
    data = {"disease": (rng.uniform(size=600) < truth).astype(int), "z": z, "bmi": bmi}
    model = gamfit.fit(
        data, "disease ~ s(bmi)", family="bernoulli-marginal-slope", z_column="z", slope_formula="1"
    )
    table = model.predict(data, interval=0.95, return_type="dict")
    lower, mean, upper = (table[name] for name in ("mean_lower", "mean", "mean_upper"))
    assert np.all((0.0 <= lower) & (lower < mean) & (mean < upper) & (upper <= 1.0))
    assert np.all(table["std_error"] > 0.0)

    width = upper - lower
    half = model.predict(data, interval=0.5, return_type="dict")
    # 0.674 over 1.96 on the scale of the predictor. A level that is not read gives 1.
    ratio = (half["mean_upper"] - half["mean_lower"]) / width
    assert np.all((0.2 < ratio) & (ratio < 0.5))

    posterior = model.sample(data, samples=2000, seed=7)
    drawn = posterior.predict(data, level=0.95)
    for name, bound in (("lower", lower), ("upper", upper)):
        assert np.all(np.abs(drawn[f"posterior_mean_{name}"] - bound) < 0.15 * width)
    draws = posterior.predict_draws(data)
    assert draws.eta.shape == (draws.n_draws, 600)
    assert np.all(draws.eta.std(axis=0) > 0.0)

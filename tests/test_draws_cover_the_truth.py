"""Intervals from draws of a model that is not Gaussian cover the truth as those of ``predict`` do.

The sampler draws at fixed smoothing parameters, and the draws are then widened to the covariance
that knows the parameters are estimates. Without that they covered 91.2 % where ``predict``
covered 94.7 % (#3398).

The coverage of 95 % is an average over curves as rough as the prior expects. Smooth curves like
these are covered more often, so there is no upper limit here; how wide a band may be is tested in
``tests/inference/interval_coverage.rs``.
"""

from statistics import NormalDist

import numpy as np
import pytest

import gamfit

REPLICATES = 200
LEVEL = 0.95
# Two checks for each of two families. One of the four fails by chance in one of 100 runs.
LIMIT = NormalDist().inv_cdf(1.0 - 0.01 / 8.0)


def _mean(family, x1, x3):
    first, third = np.sin(2.0 * np.pi * x1), np.cos(2.0 * np.pi * x3)
    if family == "binomial":
        return 1.0 / (1.0 + np.exp(-1.5 * first - 0.6 * third))
    return np.exp(0.5 + 0.8 * first + 0.25 * third)


@pytest.mark.slow
@pytest.mark.parametrize("family", ["binomial", "poisson"])
def test_an_interval_from_draws_covers_like_the_band_of_the_prediction(family):
    at = dict(zip(("x1", "x2", "x3"), np.random.default_rng(60).uniform(0.02, 0.98, (3, 60))))
    truth = _mean(family, at["x1"], at["x3"])
    covered, refused = [], []
    for replicate in range(REPLICATES):
        rng = np.random.default_rng([replicate, family == "poisson"])
        data = dict(zip(("x1", "x2", "x3"), rng.uniform(0.0, 1.0, (3, 400))))
        mean = _mean(family, data["x1"], data["x3"])
        data["y"] = rng.poisson(mean) if family == "poisson" else rng.uniform(size=400) < mean
        data["y"] = data["y"].astype(float)
        try:
            model = gamfit.fit(data, "y ~ s(x1) + s(x2) + s(x3)", family=family)
        except gamfit.errors.ConvergenceError as error:
            refused.append(f"replicate {replicate}: {error}")
            continue
        band = model.predict(at, interval=LEVEL, return_type="dict")
        draws = model.sample(data, samples=1000, seed=replicate)
        assert draws.covariance_source == band.covariance_source, replicate
        covered.append(
            [
                np.mean((t["posterior_mean_lower"] <= truth) & (truth <= t["posterior_mean_upper"]))
                for t in (draws.predict(at, level=LEVEL), band)
            ]
        )
    of_draws, of_bands = np.transpose(covered)
    root = np.sqrt(len(covered))
    gap = of_draws - of_bands
    found = (of_draws.mean(), of_bands.mean(), gap.std(ddof=1) / root, len(refused))
    assert of_draws.mean() >= LEVEL - LIMIT * of_draws.std(ddof=1) / root, found
    assert abs(gap.mean()) <= LIMIT * gap.std(ddof=1) / root, found
    assert not refused, "\n".join(refused)

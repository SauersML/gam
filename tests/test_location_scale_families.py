"""``noise_formula=`` gives the dispersion of a response its own formula, in every family that has
one.
"""

import numpy as np
import pytest
from scipy.stats import norm

import gamfit


def gamma(rng, mean, precision):
    return rng.gamma(precision, mean / precision)


def negative_binomial(rng, mean, precision):
    return rng.poisson(gamma(rng, mean, precision)).astype(float)


def tweedie(rng, mean, precision):
    """The power 1.5, which is a Poisson number of exponential jumps."""
    jumps = rng.poisson(2 * np.sqrt(mean) * precision)
    return rng.gamma(np.maximum(jumps, 1), 0.5 * np.sqrt(mean) / precision) * (jumps > 0)


def beta(rng, mean, precision):
    return np.clip(rng.beta(mean * precision, (1 - mean) * precision), 1e-4, 1 - 1e-4)


@pytest.mark.parametrize(
    ("family", "name", "draw", "precision"),
    [
        ("gamma", "gamma-location-scale", gamma, 2),
        ("negative-binomial", "negbin-location-scale", negative_binomial, 2),
        ("tweedie(p=1.5)", "tweedie-location-scale", tweedie, 2),
        ("beta", "beta-location-scale", beta, 8),
    ],
)
def test_a_model_of_the_mean_and_the_dispersion(family, name, draw, precision):
    """Gamma, negative binomial and Tweedie fits had no covariance, so every prediction failed
    (#1119). The name in the summary was that of the family without the second formula (#913).
    """

    def mean(x):
        return 1 / (1 + np.exp(-0.3 - 0.6 * x)) if family == "beta" else np.exp(0.5 + 0.6 * x)

    rng = np.random.default_rng(1119)
    x = rng.uniform(-2, 2, 800)
    y = draw(rng, mean(x), precision * np.exp(0.4 * np.cos(2 * x)))
    model = gamfit.fit({"x": x, "y": y}, "y ~ s(x)", family=family, noise_formula="s(x)")
    assert name in model.family_name.lower()
    summary = model.summary()
    size = len(summary.coefficients)
    assert summary.covariance.shape == (size, size)
    assert 0 < summary.edf_total <= size + 1e-6

    grid = {"x": np.linspace(-1.5, 1.5, 40)}
    predicted = np.asarray(model.predict(grid))
    error = np.sqrt(np.mean((predicted - mean(grid["x"])) ** 2))
    assert error < 0.25 * np.mean(mean(grid["x"]))
    for options in ({}, {"observation_interval": True}):
        table = model.predict(grid, interval=0.95, **options)
        assert np.all(np.isfinite(np.asarray(table["posterior_mean"])))

    loaded = gamfit.loads(model.dumps())
    assert loaded.family_name == model.family_name
    np.testing.assert_array_equal(np.asarray(loaded.predict(grid)), predicted)


def test_a_constant_noise_formula_still_asks_for_the_second_part():
    rng = np.random.default_rng(3)
    x = np.linspace(-1, 1, 120)
    data = {"x": x, "y": gamma(rng, np.exp(0.5 + 0.8 * x), 3)}
    model = gamfit.fit(data, "y ~ x", family="gamma", noise_formula="1")
    assert "gamma-location-scale" in model.family_name.lower()


@pytest.mark.parametrize("family", ["gaussian", "gamma"])
def test_a_constant_dispersion_changes_no_number_of_the_mean(family):
    """The same model has the same means and the same deviance. With the second formula the
    deviance was once -2 log L, five to nine times as large.

    The lines are free: a penalty is weighed against the dispersion, which one fit profiles out and
    the other has as a coefficient."""
    rng = np.random.default_rng(11)
    x, z = rng.uniform(0.0, 1.0, (2, 600))
    eta = np.sin(2.0 * np.pi * x) + 0.5 * z
    if family == "gaussian":
        y = eta + 0.35 * rng.standard_normal(600)
    else:
        y = gamma(rng, np.exp(0.5 + eta), 6.0)
    data = {"x": x, "z": z, "y": y}
    lines = "y ~ linear(x, double_penalty=false) + linear(z, double_penalty=false)"
    one = gamfit.fit(data, lines, family=family)
    two = gamfit.fit(data, lines, family=family, noise_formula="1")
    means = (np.asarray(model.predict(data)) for model in (two, one))
    np.testing.assert_allclose(*means, rtol=1e-6, atol=1e-6)
    assert two.summary().deviance == pytest.approx(one.summary().deviance, rel=1e-3)


def test_counts_whose_inner_solve_once_failed():
    """The solve for both predictors ended before it converged for this sample."""
    rng = np.random.default_rng(22)
    x = rng.uniform(-1.5, 1.5, 10_000)
    mean, size = np.exp(1.0 + 0.5 * x), np.exp(1.5 - 0.7 * x)
    data = {"x": x, "y": rng.negative_binomial(size, size / (size + mean))}
    model = gamfit.fit(data, "y ~ s(x)", family="negative-binomial", noise_formula="s(x)")
    predicted = np.asarray(model.predict(data))
    assert np.sqrt(np.mean((predicted / mean - 1) ** 2)) < 0.1


def test_a_binomial_threshold_and_its_scale_2358():
    """A valid solution of this model was once refused."""
    rng = np.random.default_rng(2358)
    x = rng.uniform(-2, 2, 600)
    chance = norm.cdf((0.8 * x - 0.3) * np.exp(-0.4 * x))
    data = {"x": x, "y": (rng.random(600) < chance).astype(float)}
    model = gamfit.fit(data, "y ~ x", family="binomial", link="probit", noise_formula="x")
    predicted = np.asarray(model.predict(data))
    assert np.sqrt(np.mean((predicted - chance) ** 2)) < 0.1


def test_a_constant_scale_of_a_binomial_threshold_is_refused_3879():
    """It is the scale of the threshold itself, so there is nothing left to fit."""
    data = {"x": np.linspace(-2, 2, 60), "y": np.tile([1.0, 0.0], 30)}
    with pytest.raises(gamfit.errors.GamfitError, match="intercept-only log_sigma"):
        gamfit.fit(data, "y ~ x", family="binomial", noise_formula="1")

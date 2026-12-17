"""Draws of the coefficients (``sample``), of the predictor (``predict_draws``) and of new
responses (``sample_replicates``) follow the law that the fit reports.
"""

import numpy as np
import pytest

import gamfit


def _wave(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    return rng, x, 0.4 + np.sin(2.0 * np.pi * x)


@pytest.mark.parametrize(
    "formula, options", [("y ~ x", {}), ("y ~ s(x)", {}), ("y ~ s(x)", {"noise_formula": "s(x)"})]
)
def test_the_draws_spread_as_far_as_the_summary_says(formula, options):
    """The draws of a smooth once left out that its smoothing parameter is an estimate, which
    made them up to 43 % too narrow, and those of a location-scale fit were refused (#2786)."""
    rng, x, mean = _wave(400, 2786)
    data = {"x": x, "y": mean + np.exp(x - 1.0) * rng.standard_normal(400)}
    model = gamfit.fit(data, formula, family="gaussian", **options)
    summary = model.summary()
    posterior = model.sample(data, seed=11, samples=10_000)
    assert posterior.covariance_source == summary.covariance_kind
    reported = [row["std_error"] for row in summary.coefficients]
    # A standard deviation of 20,000 independent draws has a relative error of 0.5 %.
    np.testing.assert_allclose(posterior.std, reported, rtol=0.03)

    again, other = (model.sample(data, seed=seed, samples=100).samples for seed in (11, 12))
    np.testing.assert_array_equal(again, model.sample(data, seed=11, samples=100).samples)
    assert not np.array_equal(again, other)
    if options:
        return
    grid = {"x": np.linspace(0.05, 0.95, 9)}
    drawn, band = (
        np.mean(np.subtract(table["posterior_mean_upper"], table["posterior_mean_lower"]))
        for table in (
            posterior.predict(grid, level=0.95),
            model.predict(grid, interval=0.95, return_type="dict"),
        )
    )
    assert drawn == pytest.approx(band, rel=0.03)


def test_a_change_of_the_offset_moves_every_draw():
    """The draws of the predictor once left the offset out."""
    rng, x, _ = _wave(400, 5)
    offset = rng.uniform(1.0, 3.0, 400)
    data = {"x": x, "off": offset, "y": rng.poisson(np.exp(0.5 + x + offset))}
    moved = {**data, "off": offset + 1.0}
    model = gamfit.fit(data, "y ~ s(x)", family="poisson", offset="off")
    np.testing.assert_allclose(model.predict(moved), np.e * model.predict(data), rtol=1e-12)
    posterior = model.sample(data, samples=150, seed=1)
    before, after = posterior.predict_draws(data), posterior.predict_draws(moved)
    assert before.eta.shape == (posterior.n_draws, 400)
    np.testing.assert_allclose(after.eta, before.eta + 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(after.mean, np.e * before.mean, rtol=1e-12)


def test_new_counts_have_the_mean_of_the_prediction():
    rng, x, mean = _wave(600, 0)
    model = gamfit.fit({"x": x, "y": rng.poisson(np.exp(mean))}, "y ~ s(x)", family="poisson")
    at = {"x": np.linspace(0.05, 0.95, 12)}
    drawn = np.asarray(model.sample_replicates(at, 8000, seed=0))
    assert drawn.shape == (8000, 12)
    assert np.all(drawn >= 0.0) and np.array_equal(drawn, np.round(drawn))
    expected = np.asarray(model.predict(at))
    error = np.sqrt(expected / 8000.0)
    assert np.all(np.abs(drawn.mean(axis=0) - expected) <= 5.0 * error + 1e-3)

    first, again, other = (model.sample_replicates(at, 50, seed=seed) for seed in (7, 7, 8))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_new_gaussian_responses_spread_as_the_residuals():
    rng, x, mean = _wave(100, 1)
    data = {"x": x, "y": mean + 0.4 * rng.standard_normal(100)}
    model = gamfit.fit(data, "y ~ s(x)")
    drawn = np.asarray(model.sample_replicates(data, 4000, seed=3))
    summary = model.summary()
    noise = np.sqrt(summary.deviance / (100.0 - summary.edf_total))
    error = noise / np.sqrt(4000.0)
    assert np.all(np.abs(drawn.mean(axis=0) - np.asarray(model.predict(data))) <= 5.0 * error)
    assert np.sqrt(drawn.var(axis=0).mean()) == pytest.approx(noise, rel=0.02)


def test_new_counts_use_the_estimated_dispersion():
    """They once had theta = 1, where its estimate starts (#1124)."""
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 4.0, 2000)
    mean = np.exp(0.5 + 0.3 * x)
    data = {"x": x, "y": rng.negative_binomial(3.0, 3.0 / (3.0 + mean))}
    model = gamfit.fit(data, "y ~ s(x)", family="negative-binomial")
    drawn = np.asarray(model.sample_replicates({"x": [0.5, 1.5, 2.5, 3.5]}, 6000, seed=11))
    mean, variance = drawn.mean(axis=0), drawn.var(axis=0)
    assert np.all(variance > mean)
    theta = mean**2 / (variance - mean)
    assert np.all((1.8 < theta) & (theta < 6.0)), theta

"""Draws of the coefficients (``sample``), of the predictor (``predict_draws``) and of new
responses (``sample_replicates``) follow the law that the fit reports.
"""

import subprocess

import numpy as np
import pandas as pd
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
    # The errors of the table are about the estimates, so the distance of the draws' mean belongs to them.
    error, estimate = (
        np.array([row[name] for row in summary.coefficients]) for name in ("std_error", "estimate")
    )
    about_the_estimate = np.hypot(posterior.std, np.asarray(posterior.samples).mean(axis=0) - estimate)
    # A standard deviation of 20,000 independent draws has a relative error of 0.5 %.
    np.testing.assert_allclose(about_the_estimate, error, rtol=0.03)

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


def test_the_draws_of_a_beta_fit_are_centred_and_spread_as_its_table():
    """The information has the precision in it already. The draws were once scaled by it a second
    time and were a fifth as wide as the standard errors, with every diagnostic in order."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.0, 1.0, 4000)
    mean = 1.0 / (1.0 + np.exp(-0.2 - 0.9 * x))
    data = {"x": x, "y": rng.beta(20.0 * mean, 20.0 * (1.0 - mean))}
    model = gamfit.fit(data, "y ~ x", family="beta")
    estimate, error = (
        np.array([row[name] for row in model.summary().coefficients])
        for name in ("estimate", "std_error")
    )
    posterior = model.sample(data, samples=4000, seed=1)
    draws = np.asarray(posterior.samples)
    assert 0.0 < posterior.ess <= len(draws)
    # Four and a half Monte-Carlo errors of a mean and of a standard deviation, and 1/n for the
    # difference between the posterior and its normal approximation.
    noise = 4.5 / np.sqrt(posterior.ess)
    assert np.all(np.abs(draws.mean(axis=0) - estimate) <= noise * error)
    ratio = draws.std(axis=0, ddof=1) / error
    assert np.all(np.abs(ratio - 1.0) <= noise / np.sqrt(2.0) + 1.0 / 4000.0), ratio


@pytest.mark.parametrize(
    "family, method, exact",
    [("gaussian", "laplace", False), ("binomial", "hmc", True), ("poisson", "hmc", True)],
)
def test_the_draws_name_the_sampler_that_made_them(family, method, exact):
    """A closed form has no chains, so its ``rhat`` and ``ess`` are constants, not measurements."""
    rng, x, mean = _wave(400, 5)
    y = {
        "gaussian": mean + 0.3 * rng.standard_normal(400),
        "binomial": (rng.random(400) < 1.0 / (1.0 + np.exp(-mean))).astype(float),
        "poisson": rng.poisson(np.exp(0.4 + mean)).astype(float),
    }[family]
    data = {"x": x, "y": y}
    posterior = gamfit.fit(data, "y ~ s(x)", family=family).sample(data, seed=3, samples=800)
    assert (posterior.method, posterior.exact) == (method, exact)
    if method == "laplace":
        assert (posterior.rhat, posterior.ess) == (1.0, posterior.n_draws)
        assert posterior.acceptance_rate is None
    else:
        assert posterior.rhat != 1.0
        assert 0.0 < posterior.acceptance_rate <= 1.0


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_a_few_draws_are_refused_and_the_fewest_make_a_table(family):
    """No draws once ended in a panic, or in an empty posterior (#399). Four in each of the two
    chains are the fewest that say whether the chains agree."""
    rng, x, mean = _wave(100, 399)
    data = {"x": x, "y": (rng.random(100) < 1.0 / (1.0 + np.exp(-mean))).astype(float)}
    model = gamfit.fit(data, "y ~ x", family=family)
    for samples in range(4):
        with pytest.raises(gamfit.errors.GamfitError, match="n_samples"):
            model.sample(data, samples=samples)
    draws = model.sample(data, samples=4, seed=123)
    assert draws.samples.shape == (8, 2)
    table = draws.summary(level=0.9)
    assert list(table.index) == list(draws.coefficient_names)
    assert list(table.columns) == ["mean", "std", "lower", "upper"]
    np.testing.assert_allclose(table["mean"], np.mean(draws.samples, axis=0), atol=1e-12)
    bounds = np.quantile(draws.samples, [0.05, 0.95], axis=0).T
    np.testing.assert_allclose(table[["lower", "upper"]], bounds, rtol=1e-12)


def test_the_program_draws_coefficients_and_responses(tmp_path, gam_program):
    """``gam sample`` had no sampler for a beta fit. ``gam generate`` drew from a transformation
    model on the scale of its scores, where the mean fell as the covariate rose."""

    def run(*arguments):
        done = subprocess.run(
            [gam_program, *map(str, arguments)], capture_output=True, text=True, cwd=tmp_path
        )
        assert done.returncode == 0, done.stderr

    rng = np.random.default_rng(3)
    x = rng.uniform(-2.0, 2.0, 1500)
    chance = 1.0 / (1.0 + np.exp(-0.3 - 1.1 * x))
    share = np.clip(rng.beta(25.0 * chance, 25.0 * (1.0 - chance)), 1e-4, 1.0 - 1e-4)
    rows = pd.DataFrame({"x": x, "share": share, "y": 2.0 + 0.9 * x + rng.normal(0.0, 0.5, 1500)})
    rows.to_csv(tmp_path / "rows.csv", index=False)
    run("fit", "rows.csv", "share ~ x", "--family", "beta", "--out", "beta.gam")
    run("sample", "beta.gam", "rows.csv", "--samples", "200", "--out", "draws.csv")
    draws = pd.read_csv(tmp_path / "draws.csv").to_numpy()
    assert len(draws) >= 200 and np.all(np.isfinite(draws))
    assert np.all(draws.std(axis=0) > 0.0)

    normal = ("--family", "transformation-normal")
    run("fit", "rows.csv", "y ~ s(x, k=6)", *normal, "--out", "normal.gam")
    pd.DataFrame({"x": [-1.0, 0.0, 1.0]}).to_csv(tmp_path / "at.csv", index=False)
    run("generate", "normal.gam", "at.csv", "--n-draws", "3000", "--seed", "2", "--out", "new.csv")
    drawn = pd.read_csv(tmp_path / "new.csv")
    assert list(drawn.columns) == ["draw", "row", "value"] and len(drawn) == 9000
    np.testing.assert_allclose(drawn.groupby("row")["value"].mean(), [1.1, 2.0, 2.9], atol=0.15)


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


def test_new_responses_of_a_location_scale_fit_are_in_the_units_of_the_response():
    """Their spread once had the scale of the response in it twice (#1874, #1928)."""
    rng, x, mean = _wave(400, 1874)
    y = mean + 0.3 * np.exp(x) * rng.standard_normal(400)
    at = {"x": np.array([0.1, 0.5, 0.9])}
    spreads = []
    for unit in (1.0, 1000.0):
        model = gamfit.fit(
            {"x": x, "y": unit * y}, "y ~ s(x)", family="gaussian", noise_formula="s(x)"
        )
        spreads.append(np.std(model.sample_replicates(at, 8000, seed=5), axis=0) / unit)
    np.testing.assert_allclose(spreads[1], spreads[0], rtol=1e-3)
    np.testing.assert_allclose(spreads[0], 0.3 * np.exp(at["x"]), rtol=0.25)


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

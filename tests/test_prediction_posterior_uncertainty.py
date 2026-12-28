"""The errors and the bands of a prediction are those of the posterior.

The error of the linear predictor is ``sqrt(diag(G V G'))`` under the covariance that the table
names. The error of the mean is that of the inverse link over the same posterior and not the slope
of the link times the other error, which vanishes where a probability is close to 0 or 1. A band is
the inverse link of the quantiles of the predictor around the centre of its posterior. Draws carry
the uncertainty of the strengths too.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import gamfit

_LEVEL = 0.95
# Two-sided 95% standard-normal quantile.
_Z = 1.959963984540054


def _expit(eta: Any) -> Any:
    return 0.5 * (1.0 + np.tanh(0.5 * eta))


_INVERSE_LINK = {
    "gaussian": lambda eta: eta, "poisson": np.exp, "gamma": np.exp, "binomial": _expit
}


def _truth(x: Any) -> Any:
    return 0.3 + 0.9 * np.sin(2.0 * np.pi * x)


def _simulate(family: str, seed: int, n: int = 300) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    eta = _truth(x)
    if family == "gaussian":
        y = eta + 0.5 * rng.standard_normal(n)
    elif family == "poisson":
        y = rng.poisson(np.exp(eta)).astype(float)
    elif family == "gamma":
        y = rng.gamma(4.0, np.exp(eta) / 4.0)
    else:
        y = rng.binomial(1, _expit(eta)).astype(float)
    return {"x": x, "y": y}


def _predict(model: Any, grid: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    table = model.predict(grid, interval=_LEVEL, return_type="dict", **kwargs)
    return {key: np.asarray(table[key]) for key in table.keys()}


def _center(model: Any, grid: dict[str, Any], *, averaged: bool) -> Any:
    """The centre of the posterior of η, at the fitted smoothing parameters or averaged over them."""
    design = model.design_matrix(grid)
    center = design.posterior_center_smoothing_corrected if averaged else design.posterior_center
    return np.asarray(design.offset) + np.asarray(design.matrix) @ np.asarray(center)


def _gauss_hermite_moments(link: Any, mean: Any, sd: Any) -> tuple[Any, Any]:
    """``E[g⁻¹(η)]`` and ``Var[g⁻¹(η)]`` for ``η ~ N(mean, sd²)`` per row."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(200)
    weights = weights / weights.sum()
    values = link(mean[:, None] + sd[:, None] * nodes[None, :])
    first = values @ weights
    centred = values - first[:, None]
    return first, (centred * centred) @ weights


@pytest.mark.parametrize("family", ["gaussian", "poisson", "binomial"])
def test_eta_standard_error_is_the_covariance_quadratic_form(family: str) -> None:
    data = _simulate(family, seed=11)
    model = gamfit.fit(data, "y ~ s(x, k=10)", family=family)
    grid = {"x": np.linspace(0.02, 0.98, 25)}
    design = model.design_matrix(grid)
    gradient = np.asarray(design.matrix, dtype=float)

    for mode, covariance, source in (
        (None, design.covariance_smoothing_corrected, "smoothing-corrected"),
        ("conditional", design.covariance_conditional, "conditional"),
    ):
        table = model.predict(
            grid, interval=_LEVEL, return_type="dict", covariance_mode=mode
        )
        assert table.covariance_source == source
        expected = np.sqrt(
            np.einsum("ij,jk,ik->i", gradient, np.asarray(covariance), gradient)
        )
        np.testing.assert_allclose(
            np.asarray(table["linear_predictor_standard_error"], dtype=float),
            expected,
            rtol=1e-8,
            err_msg=f"{family}/{source}: SE(η) is not √diag(G V Gᵀ)",
        )
        eta_hat = np.asarray(design.offset) + np.asarray(design.matrix) @ np.asarray(
            design.coefficients
        )
        np.testing.assert_allclose(
            np.asarray(table["linear_predictor_plugin"], dtype=float), eta_hat, rtol=1e-10
        )


@pytest.mark.parametrize("family", ["gaussian", "poisson", "gamma", "binomial"])
def test_the_columns_name_what_they_estimate(family: str) -> None:
    """The predictor at the estimate once stood beside a mean of another estimand (#2785)."""
    model = gamfit.fit(_simulate(family, seed=10), "y ~ s(x, k=10)", family=family)
    grid = {"x": np.linspace(0.02, 0.98, 25)}
    out = _predict(model, grid)
    unclear = {"linear_predictor", "mean", "std_error", "mean_lower", "mean_upper"}
    assert unclear.isdisjoint(out)
    plugin = out["mean_plugin"].astype(float)
    np.testing.assert_allclose(
        plugin, _INVERSE_LINK[family](out["linear_predictor_plugin"].astype(float)), rtol=1e-12
    )
    # The default prediction is the posterior mean. Under a straight link it is the curve averaged
    # over the smoothing parameters, which the interval has in its middle.
    np.testing.assert_array_equal(model.predict(grid), out["posterior_mean"])
    mean = out["posterior_mean"].astype(float)
    assert np.max(np.abs(mean - plugin)) > 1e-6
    if family == "gaussian":
        np.testing.assert_allclose(mean, _center(model, grid, averaged=True), rtol=1e-9)
        ends = out["posterior_mean_lower"].astype(float) + out["posterior_mean_upper"].astype(float)
        np.testing.assert_allclose(mean, ends / 2.0, rtol=1e-9)


def test_a_conditional_band_holds_its_own_point() -> None:
    """Under a straight link the point is the mean of the posterior its band is of (#4663).

    The conditional band once lay around ``mean_plugin`` while ``posterior_mean`` was averaged over
    the smoothing parameters, up to 0.58 of a half-width beside it in this example.
    """
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 1.0, 25)
    data = {"x": x, "y": 0.3 * x + rng.normal(0.0, 0.5, 25)}
    model = gamfit.fit(data, "y ~ s(x, k=20, double_penalty=false)")
    grid = {"x": np.linspace(0.0, 1.0, 6)}
    out = _predict(model, grid, covariance_mode="conditional")
    assert out["covariance_source"] == "conditional"
    mean = out["posterior_mean"].astype(float)
    ends = out["posterior_mean_lower"].astype(float) + out["posterior_mean_upper"].astype(float)
    np.testing.assert_allclose(mean, ends / 2.0, rtol=1e-9)
    np.testing.assert_allclose(mean, out["mean_plugin"].astype(float), rtol=1e-12)
    np.testing.assert_allclose(mean, _center(model, grid, averaged=False), rtol=1e-9)
    # The point is the same without an interval.
    np.testing.assert_array_equal(model.predict(grid, covariance_mode="conditional"), mean)
    # The default is the other posterior, whose mean is beside the plug-in here.
    averaged = _predict(model, grid)["posterior_mean"].astype(float)
    assert np.max(np.abs(averaged - mean)) > 0.1


def test_the_probabilities_add_up_to_the_events() -> None:
    """An average over the coefficients around their mode is closer to one half than the mode, for
    every row, and the sum was off. The centre of the posterior is where this cancels."""
    rng = np.random.default_rng(11)
    x = rng.uniform(-3.0, 3.0, 2000)
    data = {"x": x, "y": rng.binomial(1, _expit(0.5 * np.sin(x))).astype(float)}
    model = gamfit.fit(data, "y ~ s(x)", family="binomial")
    np.testing.assert_allclose(np.sum(model.predict(data)), data["y"].sum(), rtol=1e-3)


def test_an_estimated_scale_gives_an_interval_of_student_t() -> None:
    model = gamfit.fit(_simulate("gaussian", seed=7, n=60), "y ~ s(x, k=10)", family="gaussian")
    out = _predict(model, {"x": np.linspace(0.02, 0.98, 25)})
    half_width = (out["posterior_mean_upper"] - out["posterior_mean"]).astype(float)
    multiplier = half_width / out["posterior_mean_standard_error"].astype(float)
    np.testing.assert_allclose(multiplier, multiplier[0], rtol=1e-10)
    assert 3.0 < model.summary().edf_total < 10.0
    # The quantiles for 57 and for 50 degrees of freedom. The normal one is 1.959964.
    assert 2.002465 < multiplier[0] < 2.008559


@pytest.mark.parametrize("rows", ["training_data", "calibration"])
def test_a_conformal_interval_has_the_level_that_was_asked_for(rows: str) -> None:
    """Half of the error was once spent, which gave 0.75 for a level of 0.5."""
    train, new, held = (
        _simulate("gaussian", seed=seed, n=n) for seed, n in ((3, 250), (4, 3000), (5, 250))
    )
    model = gamfit.fit(train, "y ~ s(x)", family="gaussian")
    labelled = train if rows == "training_data" else held
    out = model.predict(
        {"x": new["x"]}, interval="conformal", conformal_level=0.5, **{rows: labelled}
    )
    with pytest.raises(gamfit.errors.GamfitError, match="y"):
        model.predict({"x": new["x"]}, interval="conformal", **{rows: {"x": labelled["x"]}})
    lower, upper = (np.asarray(out[f"posterior_mean_{side}"]) for side in ("lower", "upper"))
    assert np.all(lower <= upper)
    # Over samples of 250 rows this share has a standard deviation of 0.03.
    covered = np.mean((lower <= new["y"]) & (new["y"] <= upper))
    assert abs(covered - 0.5) < 0.1, covered


def test_a_conformal_band_is_scaled_by_the_weights() -> None:
    def weighted(seed: int) -> dict[str, Any]:
        x, w = np.linspace(0.0, 6.0, 200), np.tile([1.0, 4.0], 100)
        noise = np.random.default_rng(seed).normal(0.0, 0.2, 200) / np.sqrt(w)
        return {"x": x, "y": np.sin(x) + noise, "w": w}

    model = gamfit.fit(weighted(3), "y ~ s(x)", weights="w")
    held, new = weighted(4), {"x": [3.0, 3.0], "w": [1.0, 4.0]}

    def band(rows: Any, calibration: Any) -> Any:
        return model.predict(
            rows, interval="conformal", calibration=calibration, return_type="dict"
        )

    found = band(new, held)
    wide, narrow = np.subtract(found["posterior_mean_upper"], found["posterior_mean_lower"])
    # Four times the weight is half the noise. The error of the mean, which both share, is small.
    assert 1.8 < wide / narrow < 2.0
    for rows, calibration in [(new, {"x": held["x"], "y": held["y"]}), ({"x": new["x"]}, held)]:
        with pytest.raises(gamfit.errors.GamfitError, match="'w'"):
            band(rows, calibration)


@pytest.mark.parametrize("family", ["poisson", "binomial"])
def test_response_band_is_the_inverse_link_of_the_eta_quantiles(family: str) -> None:
    model = gamfit.fit(_simulate(family, seed=12), "y ~ s(x, k=10)", family=family)
    grid = {"x": np.linspace(0.02, 0.98, 25)}
    out = _predict(model, grid)
    eta = _center(model, grid, averaged=True)
    sd = out["linear_predictor_standard_error"].astype(float)
    link = _INVERSE_LINK[family]
    np.testing.assert_allclose(out["posterior_mean_lower"], link(eta - _Z * sd), rtol=1e-9)
    np.testing.assert_allclose(out["posterior_mean_upper"], link(eta + _Z * sd), rtol=1e-9)


# A binomial prediction once ignored the mode (#812).
@pytest.mark.parametrize("family", ["poisson", "binomial"])
def test_the_smoothing_correction_widens_the_band_and_leaves_the_point(family: str) -> None:
    model = gamfit.fit(_simulate(family, seed=14, n=2000), "y ~ s(x)", family=family)
    grid = {"x": np.linspace(0.05, 0.95, 12)}
    plain = model.predict(grid, return_type="dict")
    conditional, corrected = (
        _predict(model, grid, covariance_mode=mode, observation_interval=mode == "smoothing")
        for mode in ("conditional", "smoothing")
    )
    for out in (conditional, corrected):
        for name in ("posterior_mean", "linear_predictor_plugin"):
            np.testing.assert_allclose(out[name], plain[name], rtol=0.0, atol=1e-9)
    name = "posterior_mean_standard_error"
    # It is an average over the smoothing parameters, so a single error may shrink.
    assert np.mean(corrected[name] ** 2) > np.mean(conditional[name] ** 2)


# The error was once that of η, which differs by the slope of the link (#1536).
@pytest.mark.parametrize("family", ["poisson", "gamma", "binomial"])
def test_posterior_sd_of_mean_is_the_same_integral_as_the_mean(family: str) -> None:
    model = gamfit.fit(_simulate(family, seed=13), "y ~ s(x, k=10)", family=family)
    # Conditional mode: the band and the posterior-mean point integrate one
    # covariance, so both moments come from one η posterior.
    grid = {"x": np.linspace(0.02, 0.98, 25)}
    out = _predict(model, grid, covariance_mode="conditional")
    eta = _center(model, grid, averaged=False)
    sd = out["linear_predictor_standard_error"].astype(float)
    mean, variance = _gauss_hermite_moments(_INVERSE_LINK[family], eta, sd)
    np.testing.assert_allclose(out["posterior_mean"], mean, rtol=1e-7)
    np.testing.assert_allclose(out["posterior_mean_standard_error"], np.sqrt(variance), rtol=1e-6)
    # The band is of that posterior too: on the scale of η it lies around the same centre (#4663).
    ends = [out[f"posterior_mean_{end}"].astype(float) for end in ("lower", "upper")]
    if family == "binomial":
        ends = [end / (1.0 - end) for end in ends]
    np.testing.assert_allclose(np.log(ends).mean(axis=0), eta, atol=1e-8)


def _logistic_normal_moments(mean: Any, sd: Any) -> tuple[Any, Any]:
    """``E[σ(η)]`` and ``Var[σ(η)]`` for ``η ~ N(mean, sd²)`` by composite
    Simpson on a fine standardized grid, with ``σ`` evaluated in the log domain
    so the far tail keeps full relative precision (a 200-node Gauss–Hermite
    rule is too coarse once ``sd`` is in the tens). Rows with ``mean > 0`` are
    integrated as ``1 − σ(η) = σ(−η)``, which has the same variance, so the raw
    moments never cancel against a mean near one."""
    z = np.linspace(-40.0, 40.0, 400_001)
    weights = np.full(z.size, 2.0)
    weights[1::2] = 4.0
    weights[0] = weights[-1] = 1.0
    weights *= (z[1] - z[0]) / 3.0 * np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    upper = mean > 0.0
    lower_eta = np.where(upper, -mean, mean)[:, None] + sd[:, None] * z[None, :]
    q = np.exp(-np.logaddexp(0.0, -lower_eta))
    first = q @ weights
    variance = (q * q) @ weights - first * first
    return np.where(upper, 1.0 - first, first), variance


def test_saturated_logit_posterior_sd_does_not_collapse() -> None:
    """Far outside the data (audit case ``extrapolate_logit``) η̂ runs off to
    where σ'(η̂) underflows, so the delta-method SD ``σ'(η̂)·SE(η)`` collapses
    to ~1e-176 while the posterior of μ keeps a spread from the large SE(η)."""
    rng = np.random.default_rng(20)
    x = rng.uniform(0.0, 1.0, 300)
    y = (rng.uniform(size=300) < _expit(4.0 * x - 2.0)).astype(float)
    model = gamfit.fit({"x": x, "y": y}, "y ~ s(x)", family="binomial")
    grid = {"x": np.array([-100.0, 0.5, 100.0])}
    out = _predict(model, grid, covariance_mode="conditional")
    eta = _center(model, grid, averaged=False)
    sd = out["linear_predictor_standard_error"].astype(float)
    assert np.all(sd[[0, 2]] > 10.0), sd
    mean, variance = _logistic_normal_moments(eta, sd)
    reported = out["posterior_mean_standard_error"].astype(float)
    # The SD's tail accuracy is this test's subject; the posterior-mean point's
    # deep-tail accuracy belongs to the logistic-normal mean evaluator, so the
    # mean is checked where the data are.
    np.testing.assert_allclose(out["posterior_mean"][1], mean[1], rtol=1e-6)
    np.testing.assert_allclose(reported, np.sqrt(variance), rtol=1e-6)
    slope = np.exp(-np.logaddexp(0.0, -eta) - np.logaddexp(0.0, eta))
    delta_method = slope * sd
    assert np.all(reported[[0, 2]] > 1e6 * delta_method[[0, 2]]), (reported, delta_method)


@pytest.mark.parametrize("family", ["gaussian", "poisson", "binomial"])
def test_eta_and_mean_bands_cover_the_truth_at_the_nominal_rate(family: str) -> None:
    grid_x = np.linspace(0.05, 0.95, 40)
    eta_true = _truth(grid_x)
    mu_true = _INVERSE_LINK[family](eta_true)
    eta_hits = []
    mu_hits = []
    for seed in range(200):
        model = gamfit.fit(_simulate(family, seed=1000 + seed), "y ~ s(x, k=10)", family=family)
        out = _predict(model, {"x": grid_x})
        eta = out["linear_predictor_plugin"].astype(float)
        sd = out["linear_predictor_standard_error"].astype(float)
        eta_hits.append(np.abs(eta_true - eta) <= _Z * sd)
        mu_hits.append(
            (out["posterior_mean_lower"] <= mu_true) & (mu_true <= out["posterior_mean_upper"])
        )
    eta_coverage = float(np.mean(eta_hits))
    mu_coverage = float(np.mean(mu_hits))
    # Across-the-function Bayesian coverage (Nychka 1988) averages to the
    # nominal level. The points of one fit are correlated: binomial coverage
    # varies by 0.14 to 0.17 from fit to fit, so 200 fits resolve it to about 0.01.
    assert abs(eta_coverage - _LEVEL) <= 0.04, eta_coverage
    assert abs(mu_coverage - _LEVEL) <= 0.04, mu_coverage


@pytest.mark.parametrize(("family", "seed"), [("poisson", 23), ("binomial", 21)])
def test_sample_draws_carry_the_smoothing_correction(family: str, seed: int) -> None:
    # A small sample with a rich basis can leave the smoothing parameter loosely
    # determined. With these seeds the correction widens the coefficient it moves
    # most by 60% (Poisson) and 22% (binomial).
    data = _simulate(family, seed=seed, n=150)
    model = gamfit.fit(data, "y ~ s(x, k=10)", family=family)
    design = model.design_matrix(data)
    corrected = np.asarray(design.covariance_smoothing_corrected, dtype=float)
    conditional = np.asarray(design.covariance_conditional, dtype=float)

    posterior = model.sample(data, seed=5, samples=4000)
    assert posterior.covariance_source == "smoothing-corrected"

    draws = np.asarray(posterior.samples, dtype=float)
    drawn_sd = draws.std(axis=0, ddof=1)
    np.testing.assert_allclose(np.asarray(posterior.std, dtype=float), drawn_sd, rtol=1e-10)
    corrected_sd = np.sqrt(np.diag(corrected))
    conditional_sd = np.sqrt(np.diag(conditional))
    # Wiggly-basis directions are the ones the smoothing parameter moves.
    moved = np.abs(corrected_sd / conditional_sd - 1.0) > 0.05
    assert np.any(moved)
    ratio = drawn_sd / corrected_sd
    assert np.all(np.abs(ratio - 1.0) <= 0.1), ratio
    closer = np.abs(drawn_sd - corrected_sd) < np.abs(drawn_sd - conditional_sd)
    assert np.all(closer[moved]), (drawn_sd, corrected_sd, conditional_sd)

    grid = {"x": np.linspace(0.05, 0.95, 9)}
    predictive = posterior.predict_draws(grid)
    np.testing.assert_allclose(
        predictive.mean, _INVERSE_LINK[family](predictive.eta), rtol=1e-12, atol=0.0
    )

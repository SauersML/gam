"""``design_matrix`` gives the linear predictor as ``offset + matrix @ coefficients``, with the
covariances of the same coefficients (#1602, #2299). ``eta_gradient`` is its derivative by the
coefficients. A learned link is read at an index that the other coefficients move, so there it is
not ``matrix`` (#4630)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import norm

import gamfit


def _predictor(model: gamfit.Model, data: dict[str, np.ndarray]) -> np.ndarray:
    return model.predict(data, return_type="dict")["linear_predictor_plugin"]


def _check(
    model: gamfit.Model, data: dict[str, np.ndarray], offset: Any, frame: str = "full"
) -> gamfit.results.AffineDesign:
    affine = model.design_matrix(data)
    eta, size = _predictor(model, data), affine.coefficients.size
    assert affine.coefficient_frame == frame
    assert affine.coefficient_slice == slice(0, size)
    assert affine.matrix.shape == (eta.size, size)
    np.testing.assert_array_equal(affine.offset, np.broadcast_to(offset, eta.shape))
    built = affine.offset + affine.matrix @ affine.coefficients
    np.testing.assert_allclose(built, eta, rtol=2e-12, atol=1e-11)

    gradient = affine.eta_gradient
    if frame == "full":
        assert gradient is affine.matrix
    else:
        np.testing.assert_array_equal(affine.posterior_center, affine.coefficients)
        # The first column is the intercept, so its gradient is the slope of the link.
        np.testing.assert_array_equal(affine.matrix[:, 0], 1.0)
        slope = gradient[:, 0]
        assert np.min(slope) > -1e-6, "a learned link never falls"
        assert np.ptp(slope) > 1e-3, "the link does not bend"
        for column, moved in zip(affine.matrix.T, gradient.T, strict=True):
            of_the_link = np.array_equal(moved, column)
            assert of_the_link or np.allclose(moved, slope * column, rtol=1e-12, atol=0.0)
    conditional = affine.covariance_conditional
    assert conditional is not None
    variance = np.einsum("ij,jk,ik->i", gradient, conditional, gradient)
    assert np.min(variance) >= -1e-12
    for covariance in (
        conditional,
        affine.covariance_smoothing_corrected,
        affine.covariance_frequentist,
    ):
        if covariance is not None:
            assert covariance.shape == (size, size) and np.all(np.isfinite(covariance))
    return affine


@pytest.mark.parametrize(
    "family, link",
    [
        ("gaussian", None),
        ("poisson", None),
        ("gamma", None),
        ("binomial", "logit"),
        ("binomial", "probit"),
    ],
)
def test_the_design_gives_the_linear_predictor(family: str, link: str | None) -> None:
    """A curved link once came with the predictor of other coefficients than those shown."""
    rng = np.random.default_rng(1602)
    x, offset = rng.uniform(0.0, 1.0, 500), rng.uniform(-0.5, 0.5, 500)
    eta = 0.3 + 1.2 * np.sin(2.0 * np.pi * x) + offset
    y = {
        "gaussian": lambda: eta + rng.normal(0.0, 0.2, 500),
        "poisson": lambda: rng.poisson(np.exp(eta)).astype(float),
        "gamma": lambda: rng.gamma(4.0, np.exp(eta) / 4.0),
        "binomial": lambda: (rng.uniform(size=500) < 1.0 / (1.0 + np.exp(-eta))).astype(float),
    }[family]()
    data = {"x": x, "offset": offset, "y": y}
    options = {} if link is None else {"link": link}
    model = gamfit.fit(data, "y ~ s(x)", family=family, offset="offset", **options)
    affine = _check(model, data, offset)
    shown = [row["estimate"] for row in model.summary().coefficients]
    np.testing.assert_array_equal(affine.coefficients, shown)
    if family == "poisson":
        # Draws of the coefficients give draws of the predictor in the same way.
        draws = np.asarray(model.sample(data, samples=1000, seed=11).samples)
        center = (affine.offset + draws @ affine.matrix.T).mean(axis=0)
        assert np.abs(center - _predictor(model, data)).max() < 0.03 * np.ptp(eta)


def test_an_offset_that_the_smooth_could_follow_stays_apart() -> None:
    rng = np.random.default_rng(2299)
    x = rng.uniform(-1.5, 1.5, 160)
    offset = 0.35 * np.sin(1.7 * x) - 0.1
    y = 0.6 + 1.2 * x + offset + rng.normal(0.0, 0.08, 160)
    data = {"y": y, "x": x, "offset": offset}
    _check(gamfit.fit(data, "y ~ s(x)", family="gaussian", offset="offset"), data, offset)


# These samples and settings are kept as they were. The fits stopped short of an optimum, or had
# no covariance, and neighbouring ones did not show it (#979, #1596, #2358).


@pytest.mark.parametrize("spread", [0.0, 0.15])
def test_a_flexible_link_brings_its_own_columns(spread: float) -> None:
    """The columns of the link are those at the fitted index (#2141). The true link is probit."""
    rng = np.random.default_rng(11)
    x = rng.uniform(-2.5, 2.5, 2500)
    offset = rng.uniform(-spread, spread, 2500) if spread else np.zeros(2500)
    share = np.clip(norm.cdf(-0.3 + 1.4 * x + offset), 1e-4, 1.0 - 1e-4)
    data = {"y": (rng.uniform(size=2500) < share).astype(float), "x": x, "offset": offset}
    options = {"offset": "offset"} if spread else {}
    formula = "y ~ x + link(type=flexible(logit))"
    model = gamfit.fit(data, formula, family="binomial", **options)
    _check(model, data, offset, "link_wiggle_joint")


def test_a_flexible_link_beside_a_smooth() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, 500)
    offset = 0.2 * np.sin(1.3 * x)
    share = 1.0 / (1.0 + np.exp(-(0.5 + 1.5 * x + offset)))
    data = {"y": (rng.uniform(size=500) < share).astype(float), "x": x, "offset": offset}
    options = {"family": "binomial", "link": "flexible(probit)", "offset": "offset"}
    model = gamfit.fit(data, "y ~ s(x)", **options)
    _check(model, data, offset, "link_wiggle_joint")


def test_an_array_has_the_same_design() -> None:
    rng = np.random.default_rng(23)
    x = rng.normal(size=(96, 2))
    y = 0.4 + 0.8 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(0.0, 0.05, 96)
    model = gamfit.fit(np.column_stack([x, y]), "x2 ~ x0 + x1", family="gaussian")
    from_array = model.design_matrix(x)
    from_table = _check(model, {"x0": x[:, 0], "x1": x[:, 1]}, 0.0)
    np.testing.assert_array_equal(from_array.matrix, from_table.matrix)
    np.testing.assert_array_equal(from_array.coefficients, from_table.coefficients)

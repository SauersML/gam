"""A latent REML fit estimates the coordinates, and only a stationary point is a fit."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

import gamfit
from gamfit.errors import GamfitError, RemlConvergenceError
from gamfit.reml import gaussian_reml_optimize_latent

CENTERS = np.linspace(0.0, 1.0, 14)[:, None]


def _curve(seed: int, n: int = 180) -> tuple[np.ndarray, np.ndarray]:
    """A parabola with its rows in random order, and where each row lies on it."""
    rng = np.random.default_rng(seed)
    t = rng.permutation(np.linspace(0.0, 1.0, n, endpoint=False))
    u = 2.0 * t - 1.0
    # Without noise the responses are interpolated, and REML has no finite scale.
    return np.column_stack([u, u**2 - 0.33]) + 0.01 * rng.standard_normal((n, 2)), t


def _fit(y: Any, centers: Any, **options: Any) -> dict[str, Any]:
    """The fit at the precision that ``max_iter`` iterations reach."""
    try:
        return gaussian_reml_optimize_latent(y, centers, **options)
    except RemlConvergenceError as stopped:
        reached: Any = stopped
        options |= {
            "t": reached.checkpoint_t,
            "stationarity_reference": reached.grad_t_norm_init,
            "grad_tol": np.nextafter(reached.grad_t_norm_scaled, np.inf),
            "max_iter": 0,
        }
        return gaussian_reml_optimize_latent(y, centers, **options)


def _r2(y: np.ndarray, fit: dict[str, Any]) -> float:
    return 1.0 - float(((y - fit["fitted"]) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def _rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    ranks = [np.argsort(np.argsort(np.ravel(values))) for values in (a, b)]
    return abs(float(np.corrcoef(*ranks)[0, 1]))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_order_of_the_rows_is_recovered_from_the_responses(seed: int) -> None:
    """#627: a fit that did not move ``t`` had no use for shuffled rows."""
    y, t = _curve(seed)
    fit = _fit(y, CENTERS, max_iter=120)
    assert fit["t"].shape == (len(y), 1)
    assert _r2(y, fit) >= 0.99
    assert _rank_correlation(fit["t"], t) >= 0.95


def test_a_given_start_is_where_the_solve_starts() -> None:
    y, t = _curve(3)
    near = _fit(y, CENTERS, t=t[:, None], max_iter=60)
    far = _fit(y, CENTERS, t=np.random.default_rng(99).random((len(y), 1)), max_iter=120)
    assert _r2(y, near) >= 0.99
    assert _r2(y, far) < _r2(y, near)


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_the_decoder_takes_many_coordinates(d: int) -> None:
    """#875: from four coordinates on, the kernel of the decoder did not exist."""
    rng = np.random.default_rng(0)
    side = np.linspace(0.0, 1.0, max(2, round(16 ** (1.0 / d))))
    centers = np.array(list(itertools.product(side, repeat=d)))
    t = rng.random((40, d))
    y = t @ rng.standard_normal((d, 6)) + 0.01 * rng.standard_normal((40, 6))
    assert _r2(y, _fit(y, centers, t=t, max_iter=0)) >= 0.9


def test_the_strength_of_a_prior_on_covariates_is_estimated_or_given() -> None:
    y, t = _curve(4, 60)
    covariates = np.column_stack([np.ones_like(t), t])
    options = {"t": t[:, None], "aux_u": covariates, "max_iter": 20}
    assert _fit(y, CENTERS, **options)["aux_strength"] > 0.0
    assert _fit(y, CENTERS, aux_strength=2.5, **options)["aux_strength"] == 2.5
    assert "aux_strength" not in _fit(y, CENTERS, t=t[:, None], max_iter=5)


def test_a_solve_cut_short_is_an_error_that_a_second_one_goes_on_from() -> None:
    """#879, #954: the second solve is judged on the scale of the first."""
    y, t = _curve(5, 30)
    with pytest.raises(RemlConvergenceError, match="checkpoint_t") as caught:
        gaussian_reml_optimize_latent(y, CENTERS, t=t[:, None], max_iter=0)
    error: Any = caught.value
    np.testing.assert_array_equal(error.checkpoint_t, t[:, None])
    assert np.isfinite(error.reml_score)
    scaled = error.grad_t_norm / max(error.grad_t_norm_init, 1.0)
    assert error.grad_t_norm_scaled == pytest.approx(scaled) and scaled > 1e-8
    fit = gaussian_reml_optimize_latent(
        y, CENTERS, t=error.checkpoint_t, max_iter=0, grad_tol=2.0,
        stationarity_reference=10.0 * error.grad_t_norm_init,
    )
    assert fit["grad_t_norm_init"] == 10.0 * error.grad_t_norm_init
    assert fit["reml_score"] == pytest.approx(error.reml_score, rel=1e-12)


@pytest.mark.parametrize("grad_tol", [np.inf, np.nan, 0.0, -1.0])
def test_a_tolerance_that_certifies_nothing_is_refused(grad_tol: float) -> None:
    y, t = _curve(6, 30)
    with pytest.raises(GamfitError, match="grad_tol must be finite and positive"):
        gaussian_reml_optimize_latent(y, CENTERS, t=t[:, None], grad_tol=grad_tol)


def test_a_wrong_start_or_space_is_refused() -> None:
    y, t = _curve(7, 30)
    for options, message in [
        ({"t": t[:-1, None]}, "t has shape"),
        ({"t": np.zeros((30, 1))}, "same point"),
        ({"manifold": "sphere"}, "two coordinates"),
        ({"manifold": "plane"}, "unknown latent manifold"),
        ({"aux_u": t[:, None], "aux_family": "lasso"}, "lasso"),
    ]:
        with pytest.raises(GamfitError, match=message):
            gaussian_reml_optimize_latent(y, CENTERS, **options)

"""REML with penalties that leave some directions free: a small change of the data, of the start
or of the penalty changes the fit by little, and the fit is that of the textbook formula.
"""

import numpy as np
import pytest

import gamfit
from gamfit import reml


def _second_differences(size):
    steps = np.diff(np.eye(size), n=2, axis=0)
    return steps.T @ steps


def _spline(t, centered=False):
    inside = np.quantile(t, np.linspace(0.0, 1.0, 6)[1:-1])
    knots = np.r_[np.repeat(t.min(), 4), inside, np.repeat(t.max(), 4)]
    smooth = gamfit.smooth.BSpline(knots=knots, degree=3)
    design, penalty = smooth.evaluate(t), smooth.penalty()
    if centered:
        tangent = np.linalg.qr(design.sum(axis=0)[:, None], mode="complete")[0][:, 1:]
        design, penalty = design @ tangent, tangent.T @ penalty @ tangent
    return design, penalty


def test_two_smooths_hardly_move_with_one_response_or_with_the_start():
    """A change of a millionth in one response once lost the whole fit (#2830)."""
    rng = np.random.default_rng(5)
    x, z = np.sort(rng.uniform(size=60)), rng.uniform(size=60)
    designs, penalties = zip(_spline(x), _spline(z, centered=True))
    y = np.sin(4.0 * x) + 0.5 * z**2 + 0.15 * rng.normal(size=60)
    weights = rng.uniform(0.5, 2.0, size=60)

    def fitted(y, **start):
        fit = reml.gaussian_reml_fit_blocks(
            list(designs), list(penalties), y, weights=weights, **start
        )
        return fit["fitted"]

    base = fitted(y)
    for row in range(60):
        for shift in (-1e-6, 1e-6):
            moved = fitted(y + shift * (np.arange(60) == row))
            np.testing.assert_allclose(moved, base, rtol=0.0, atol=1e-4, err_msg=f"row {row}")
    for start in (5.0, 10.0, 15.0, 20.0, 25.0, 28.0, 30.0, 32.0, 35.0, 40.0):
        moved = fitted(y, init_lambdas=np.exp([-7.37, start]))
        np.testing.assert_allclose(moved, base, rtol=0.0, atol=1e-4, err_msg=f"start {start}")


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_bound_on_any_coefficient_holds_with_equality(sign):
    """The penalty has free directions. A tiny ridge on them changes nothing (#2831)."""
    rng = np.random.default_rng(9)
    t = np.sort(rng.uniform(size=50))
    design, penalty = _spline(t)
    y, weights = np.sin(5.0 * t) + 0.2 * rng.normal(size=50), rng.uniform(0.5, 2.0, size=50)
    free = np.ravel(reml.gaussian_reml_fit(design, y, penalty, weights=weights)["coefficients"])
    for column, value in enumerate(free):
        row = sign * np.eye(free.size)[[column]]
        bound = [sign * value + 0.3]
        fit, ridged = (
            reml.gaussian_reml_fit_constrained(design, y, s, row, bound, weights=weights)
            for s in (penalty, penalty + 1e-10 * np.eye(free.size))
        )
        np.testing.assert_array_equal(fit["active_indices"], [0])
        np.testing.assert_allclose(row @ np.ravel(fit["coefficients"]), bound, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(fit["fitted"], ridged["fitted"], rtol=0.0, atol=1e-3)


def _more_columns_than_rows():
    t, knots = np.linspace(0.0, 1.0, 9)[:, None], np.linspace(0.0, 1.0, 12)
    ripple = 0.05 * np.sin(np.arange(9)[:, None] + 2.0 * np.arange(12))
    y = np.sin(2.3 * t) + 0.4 * np.sin(11.0 * t + 0.7)
    return np.exp(-((t - knots) ** 2) / 0.045) + ripple, y, 1.0 + 0.2 * np.cos(0.9 * np.arange(9))


def _a_column_that_no_row_reaches():
    t = ((np.arange(24) - 11.5) / 12.0)[:, None]
    x = t ** np.arange(7) + 0.03 * np.cos(3.0 * np.arange(24)[:, None] + np.arange(7))
    x[:, 3] = 0.0
    y = 0.3 + 0.8 * t - 0.5 * t * t + 0.15 * np.sin(9.0 * t)
    return x, y, 1.0 + 0.1 * np.sin(0.5 * np.arange(24))


@pytest.mark.parametrize("problem", [_more_columns_than_rows, _a_column_that_no_row_reaches])
def test_what_the_rows_leave_open_the_penalty_decides(problem):
    """The fit was once zero with a smoothing parameter of NaN (#3310, #3366)."""
    x, y, w = problem()
    n, p = x.shape
    penalty = _second_differences(p)
    fit = reml.gaussian_reml_fit(x, y, penalty, weights=w)
    strength = float(fit["lambda"])
    assert 0.0 < strength < np.inf
    hessian = x.T @ (w[:, None] * x) + strength * penalty
    beta = np.linalg.solve(hessian, x.T @ (w[:, None] * y))
    limit = 1e-8 * np.abs(beta).max()
    np.testing.assert_allclose(fit["coefficients"], beta, rtol=0.0, atol=limit)
    # The second differences leave two directions free.
    deviance = np.sum(w[:, None] * (y - x @ beta) ** 2) + strength * np.sum(beta * (penalty @ beta))
    logdet = np.linalg.slogdet(hessian)[1] - np.log(np.linalg.eigvalsh(penalty)[2:]).sum()
    score = 0.5 * (logdet - (p - 2) * np.log(strength) - np.log(w).sum())
    score += 0.5 * (n - 2) * (1.0 + np.log(2.0 * np.pi * deviance / (n - 2)))
    assert float(fit["reml_score"]) == pytest.approx(score, rel=1e-9, abs=1e-9)


PERIOD = 2.0 * np.pi


def _cyclic_basis(x, k):
    """Periodic cubic B-splines on even knots: the distance to each knot, around the circle."""
    u = np.abs((x[:, None] * k / PERIOD - np.arange(k) + k / 2) % k - k / 2)
    return np.where(u < 1, 2 / 3 - u**2 + u**3 / 2, np.clip(2 - u, 0, None) ** 3 / 6)


def _cyclic_curve(x, y, grid, k):
    """The REML curve, with its smoothing parameter from a grid."""
    steps = np.roll(np.eye(k), -1, 1) - 2 * np.eye(k) + np.roll(np.eye(k), 1, 1)
    penalty, vectors = np.linalg.eigh(steps.T @ steps)
    penalty[0] = 0.0
    design = _cyclic_basis(x, k) @ vectors
    gram, moment = design.T @ design, design.T @ y
    best = (np.inf, None)
    for rho in np.arange(-10.0, 25.0, 0.1):
        hessian = gram + np.exp(rho) * np.diag(penalty)
        beta = np.linalg.solve(hessian, moment)
        score = (len(y) - 1) * np.log(y @ y - moment @ beta) - (k - 1) * rho
        score += np.linalg.slogdet(hessian)[1]
        if score < best[0]:
            best = (score, beta)
    return _cyclic_basis(grid, k) @ vectors @ best[1]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_cyclic_smooth_of_noise_is_the_reml_curve(seed):
    """That is a flat line for most samples but not for all: with seed 1 it moves by 0.026. A
    penalty that was not scaled to the data stopped the search before it got there (#1366)."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, PERIOD, 400))
    y = 2.0 + 0.3 * rng.standard_normal(400)
    model = gamfit.fit({"x": x, "y": y}, "y ~ s(x, periodic=true, period=2*pi)")
    grid = np.linspace(0.05, PERIOD - 0.05, 60)
    distance = np.sqrt(np.mean((model.predict({"x": grid}) - _cyclic_curve(x, y, grid, 20)) ** 2))
    assert distance < 5e-3
    assert model.summary().edf_total < 2.5


def test_the_curve_of_all_groups_stays_when_no_group_differs():
    """It was once lost with the deviations of the groups for some samples (#2834)."""
    for seed in range(40):
        rng = np.random.default_rng(seed)
        x, group = np.sort(rng.uniform(size=120)), rng.integers(0, 3, size=120).astype(str)
        truth = np.sin(6.0 * x)
        data = {"x": x, "g": group, "y": truth + 0.3 * rng.normal(size=120)}
        model = gamfit.fit(data, "y ~ s(x) + s(x, g, bs='fs')")
        assert np.corrcoef(model.predict(data), truth)[0, 1] > 0.95, seed


@pytest.mark.parametrize(("firth", "seeds"), [(True, range(30)), (False, (0, 2, 9))])
def test_two_smooths_of_a_binary_response_are_both_found(firth, seeds):
    """With the Jeffreys prior one of them was once lost for some samples (#2835)."""
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x, z = np.sort(rng.uniform(size=120)), rng.uniform(size=120)
        chance = 1.0 / (1.0 + np.exp(-2.0 * (np.sin(5.0 * x) + 0.6 * np.cos(4.0 * z))))
        data = {"x": x, "z": z, "y": (rng.uniform(size=120) < chance).astype(float)}
        model = gamfit.fit(data, "y ~ s(x, k=8) + s(z, k=8)", family="binomial", firth=firth)
        assert np.corrcoef(model.predict(data), chance)[0, 1] > 0.80, seed

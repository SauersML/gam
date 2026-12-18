"""Every error says which covariance of the coefficients it is from, and is from that one (#2296).

There are two: the one at the chosen smoothing parameters, and the one that has their uncertainty
too. A result takes the second where the fit has it. Asked for by name, neither is replaced by the
other.
"""

import json

import numpy as np
import pytest

import gamfit


def _predict(model, rows, mode=None):
    return model.predict(rows, interval=0.9, covariance_mode=mode, return_type="dict")


def test_an_interval_has_the_uncertainty_of_the_smoothing_parameters():
    x = np.linspace(-1.0, 1.0, 96)
    y = 0.4 + 0.8 * x + 1.1 * np.sin(2.6 * x) + 0.16 * np.cos(7.0 * x) + 0.05 * np.sin(19.0 * x)
    model = gamfit.fit({"x": x, "y": y}, "y ~ s(x, k=10)")
    rows = {"x": np.linspace(-0.9, 0.9, 13)}
    default, corrected, conditional = (
        _predict(model, rows, mode) for mode in (None, "smoothing", "conditional")
    )
    assert default.covariance_source == corrected.covariance_source == "smoothing-corrected"
    assert conditional.covariance_source == "conditional"
    error = default["posterior_mean_standard_error"]
    np.testing.assert_array_equal(error, corrected["posterior_mean_standard_error"])
    # It is an average over the smoothing parameters, which promises no order for single errors.
    assert np.any(np.abs(error - conditional["posterior_mean_standard_error"]) > 1e-10)
    # The method is saved, so that another one does not come in unseen (#2627).
    inference = json.loads(model.dumps())["model"]["fit_result"]["inference"]
    assert set(inference["smoothing_correction_method"]) == {"AveragedOverStrengths"}

    summary = model.summary()
    assert summary.covariance_kind == summary.coefficient_se_source == "smoothing-corrected"
    own = np.sqrt(np.diag(model.design_matrix({"x": x}).covariance_conditional))
    assert np.max(np.abs([row["std_error"] for row in summary.coefficients] / own - 1.0)) > 1e-3
    with pytest.raises(gamfit.errors.GamfitError, match="not-a-mode"):
        _predict(model, rows, "not-a-mode")


def test_a_fit_without_that_uncertainty_says_so_and_refuses_it_by_name():
    """A constant response leaves no error and nothing to correct (#2779)."""
    x = np.linspace(0.0, 1.0, 48)
    model = gamfit.fit({"x": x, "y": np.full_like(x, 2.75)}, "y ~ s(x, k=8)")
    rows = {"x": np.array([0.2, 0.5, 0.8])}
    assert model.summary().coefficient_se_source == "conditional"
    for mode in (None, "conditional"):
        table = _predict(model, rows, mode)
        assert table.covariance_source == "conditional"
        np.testing.assert_array_equal(table["posterior_mean_standard_error"], np.zeros(3))
    effect = model.partial_dependence("s(x, k=8)", grid=rows["x"])
    assert effect.covariance_source == "conditional"
    np.testing.assert_array_equal(effect.se, np.zeros(3))
    with pytest.raises(gamfit.errors.DataError, match="not contain smoothing-corrected covariance"):
        _predict(model, rows, "smoothing")


def test_a_survival_model_without_smooths_has_one_covariance_under_both_names():
    rng = np.random.default_rng(2296)
    x = rng.uniform(0.0, 1.0, 400)
    death, end = np.exp(0.5 + x) * rng.weibull(1.3, 400), rng.exponential(6.0, 400)
    data = {"time": np.minimum(death, end), "event": (death <= end).astype(float), "x": x}
    model = gamfit.fit(data, "Surv(time, event) ~ x", survival_likelihood="location-scale")
    rows = {"time": np.full(2, 2.0), "event": np.ones(2), "x": np.array([0.2, 0.8])}
    default, corrected, conditional = (
        _predict(model, rows, mode) for mode in (None, "smoothing", "conditional")
    )
    assert default.covariance_source == corrected.covariance_source == "smoothing-corrected"
    assert conditional.covariance_source == "conditional"
    assert conditional.survival_se.shape[0] == 2 and np.all(np.isfinite(conditional.survival_se))
    for table in (default, corrected):
        np.testing.assert_array_equal(table.survival_se, conditional.survival_se)

    # The band holds the curve on the grid and between its times, and closes at time zero.
    grid = np.asarray(default.times, float)
    times = np.concatenate([[0.0], grid, 0.5 * (grid[1:] + grid[:-1])])
    lower, upper = default.survival_interval_at(times)
    curve = default.survival_at(times)
    assert np.all((0.0 <= lower) & (lower <= curve) & (curve <= upper) & (upper <= 1.0))
    np.testing.assert_array_equal(lower[:, 0], np.ones(2))
    assert np.any(upper - lower > 1e-3)

    plain = model.predict(rows)
    assert plain.covariance_source is None and plain.survival_interval_at(times) is None

"""Smooths without the second penalty: a constant added to the response only shifts a
quintic curve, and a cubic one has a significance test."""

from __future__ import annotations

import importlib
from typing import Any

pytest: Any = importlib.import_module("pytest")
np = pytest.importorskip("numpy")
pytest.importorskip("gamfit._rust")

import gamfit

FORMULA = 'y ~ s(x, bs="ps", degree=5, penalty_order=3, double_penalty=False)'
SHIFT = 1000.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_quintic_smooth_is_equivariant_under_a_constant_response_shift(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, 100))
    y = np.sin(2.0 * np.pi * x) + 0.2 * rng.standard_normal(100)
    plain = gamfit.fit({"x": x, "y": y}, FORMULA, family="gaussian")
    shifted = gamfit.fit({"x": x, "y": y + SHIFT}, FORMULA, family="gaussian")

    curve = np.asarray(plain.predict({"x": x}), dtype=float)
    back = np.asarray(shifted.predict({"x": x}), dtype=float) - SHIFT
    assert np.max(np.abs(curve - back)) < 1.0e-3 * np.ptp(curve)

    edf = float(plain.summary().edf_total)
    assert 3.0 < edf < 50.0
    assert abs(edf - float(shifted.summary().edf_total)) < 1.0e-3 * edf


def test_a_single_penalty_smooth_has_a_significance_test() -> None:
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0.0, 1.0, 200))
    data = {"x": x, "y": np.sin(2.0 * np.pi * x) + 0.2 * rng.standard_normal(200)}
    model = gamfit.fit(data, "y ~ s(x, double_penalty=False)", family="gaussian")
    (term,) = model.smooth_significance(data)
    assert term["p_value_corrected"] < 1.0e-6

"""Rust checks the table once, for Python and for ``gam fit``. A refusal is a ``DataError`` that
names the column, the rule and the first bad row, counted from 1. No row is left out silently.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import gamfit

N = 300
_RNG = np.random.default_rng(0)
X = _RNG.uniform(0.0, 1.0, N)
WAVE = np.sin(6.0 * X) + _RNG.normal(0.0, 0.3, N)
COUNTS = _RNG.poisson(3.0, N).astype(float)
BINARY = (_RNG.uniform(size=N) < 0.5).astype(float)
POSITIVE = _RNG.gamma(2.0, 1.0, N)
ONES = np.ones(N)


def _with(values: np.ndarray, row: int, value: float) -> np.ndarray:
    """``values`` with another value in ``row``, counted from 1."""
    changed = values.copy()
    changed[row - 1] = value
    return changed


def _refusal(formula: str = "y ~ s(x)", **data: Any) -> str:
    options = {name: data.pop(name) for name in ("family", "weights") if name in data}
    with pytest.raises(gamfit.errors.DataError) as caught:
        gamfit.fit({"x": X, "y": WAVE, **data}, formula, **options)
    return str(caught.value)


@pytest.mark.parametrize(
    "family, y, label, bad",
    [
        ("poisson", _with(COUNTS, 7, -1.0), "Poisson", "row 7 has value -1"),
        ("negative-binomial", _with(COUNTS, 10, 0.5), "Negative-Binomial", "row 10 has value 0.5"),
        ("binomial", _with(BINARY, 4, 2.0), "Binomial", "row 4 has value 2"),
        ("binomial", _with(BINARY, 1, -0.25), "Binomial", "row 1 has value -0.25"),
        ("gamma", _with(POSITIVE, 5, 0.0), "Gamma", "row 5 has value 0"),
        ("gamma", _with(POSITIVE, 9, -2.0), "Gamma", "row 9 has value -2"),
    ],
)
def test_a_response_outside_the_family_is_refused(
    family: str, y: np.ndarray, label: str, bad: str
) -> None:
    message = _refusal(y=y, family=family)
    assert message.startswith("column 'y' ") and f"{label} family" in message
    assert f"first offending {bad}" in message


def test_counts_with_a_fraction_belong_to_another_family() -> None:
    assert "tweedie" in _refusal(y=COUNTS + 0.5, family="negative-binomial")
    data = {"x": X, "y": COUNTS + 0.5}
    model = gamfit.fit(data, "y ~ s(x)", family="tweedie(p=1.5)")
    assert np.all(model.predict(data) > 0.0)


@pytest.mark.parametrize(
    "family, y, reason",
    [
        ("binomial", 0.0 * X, "all values are 0"),
        ("binomial", ONES, "all values are 1"),
        ("poisson", 0.0 * X, "all counts are 0"),
    ],
)
def test_a_response_without_information_is_refused(family: str, y: np.ndarray, reason: str) -> None:
    assert reason in _refusal(y=y, family=family)


def test_a_row_of_weight_zero_is_not_judged() -> None:
    weights = _with(ONES, 5, 0.0)
    data = {"x": X, "y": _with(POSITIVE, 5, 0.0), "w": weights}
    model = gamfit.fit(data, "y ~ s(x)", family="gamma", weights="w")
    assert np.all(model.predict(data) > 0.0)
    # The only zero has no weight, so the likelihood sees nothing but ones.
    message = _refusal(y=_with(ONES, 5, 0.0), w=weights, family="binomial", weights="w")
    assert "all values are 1" in message


@pytest.mark.parametrize(
    "weights, reason",
    [
        (_with(ONES, 8, -1.0), "must be non-negative; found -1 at row 8"),
        (0.0 * X, "no positive weight"),
        # Python found these and counted from 1, Rust the negative one, from 0 (#1597).
        (_with(ONES, 8, np.nan), "row 8"),
        (_with(ONES, 8, np.inf), "row 8"),
    ],
)
def test_bad_weights_are_refused(weights: np.ndarray, reason: str) -> None:
    message = _refusal(w=weights, weights="w")
    assert message.startswith("column 'w' ") and reason in message


def test_a_column_of_another_length_is_refused() -> None:
    with pytest.raises(ValueError):
        gamfit.fit({"x": X, "y": WAVE, "w": ONES[1:]}, "y ~ s(x)", weights="w")


@pytest.mark.parametrize("formula", ["y ~ 1", "y ~ x", "y ~ s(x)"])
def test_one_row_is_too_few(formula: str) -> None:
    assert "too few rows" in _refusal(formula, x=X[:1], y=WAVE[:1])


@pytest.mark.parametrize("column", ["x", "y"])
@pytest.mark.parametrize("value, text", [(np.inf, "inf"), (-np.inf, "-inf"), (np.nan, "NaN")])
def test_a_missing_or_infinite_value_is_refused(column: str, value: float, text: str) -> None:
    data = {column: _with({"x": X, "y": WAVE}[column], 10, value)}
    assert f"column '{column}' has non-finite value {text} at row 10" in _refusal(**data)


def test_none_is_a_missing_value() -> None:
    cells = X.tolist()
    cells[9] = None
    message = _refusal(x=cells)
    assert "'x'" in message and "row 10" in message


def test_an_empty_column_is_named() -> None:
    assert "column 'x' has no finite values" in _refusal(x=np.nan * X)

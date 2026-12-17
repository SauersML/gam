"""Calls on a fitted model that take its training data find the columns by name."""

from __future__ import annotations

import numpy as np
import pytest

import gamfit

_BOTH = {"weights": "w", "offset": "o"}


def _data(n: int = 200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(29)
    x, z = rng.uniform(-0.4, 0.4, n), rng.uniform(-0.4, 0.4, n)
    offset = rng.uniform(1.0, 3.0, n)
    y = offset + np.sin(6.0 * x) + 2.0 * z**2 + rng.normal(0.0, 0.1, n)
    return {"y": y, "x": x, "z": z, "w": rng.uniform(0.5, 2.0, n), "o": offset}


@pytest.mark.parametrize(
    ("formula", "options", "call"),
    [
        ("y ~ s(x) + s(z)", _BOTH, lambda model, table: model.smooth_significance(table)),
        # The curvature of a smooth is estimated without weights and offset only.
        ("y ~ curv(x, z, centers=8)", {}, lambda model, table: model.curvature(table)),
        (
            "y ~ s(x) + s(z)",
            _BOTH,
            lambda model, table: model.debiased_functional(table, "average_value"),
        ),
        (
            "y ~ s(x) + s(z)",
            _BOTH,
            lambda model, table: model.debiased_functional(
                table, "average_derivative", deriv_var="x"
            ),
        ),
    ],
    ids=["smooth_significance", "curvature", "average_value", "average_derivative"],
)
def test_the_order_of_the_training_columns_does_not_matter(formula, options, call) -> None:
    data = _data()
    model = gamfit.fit(data, formula, **options)
    reordered = {name: data[name] for name in ("o", "z", "w", "y", "x")}
    assert call(model, reordered) == call(model, data)


def test_a_debiased_functional_includes_the_offset() -> None:
    data = _data()
    model = gamfit.fit(data, "y ~ s(x)", offset="o")
    row = {"x": 0.1, "o": 2.5}
    point = model.debiased_functional(data, "point", x0=row)
    there = model.predict({name: [value] for name, value in row.items()})
    assert point["theta_plugin"] == pytest.approx(float(there[0]), rel=1e-9)
    average = model.debiased_functional(data, "average_value")
    assert average["theta_plugin"] == pytest.approx(float(np.mean(model.predict(data))), rel=1e-9)
    with pytest.raises(gamfit.errors.SchemaMismatchError, match="'o'"):
        model.debiased_functional(data, "point", x0={"x": 0.1})
    with pytest.raises(gamfit.errors.FormulaError, match="x0 is missing"):
        model.debiased_functional(data, "point", x1=row)


def test_a_fit_without_coefficients_says_how_to_get_them() -> None:
    data = _data()
    model = gamfit.fit(data, "y ~ s(x, bs=ps, double_penalty=false)")
    with pytest.raises(gamfit.errors.GamfitError, match="double_penalty=false"):
        model.smooth_significance(data)

"""A fit and all that follows it read the columns that the formula names, and no others.

What stood in another column once ended the call, with an error about a column that is in no
formula: a label that the training data did not have (#840), a hole (#2775), a date.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import gamfit

N = 120
GRID = np.linspace(0.05, 0.95, 11)


def _data() -> dict[str, Any]:
    x = np.linspace(0.0, 1.0, N)
    noise = np.random.default_rng(20260823).standard_normal(N)
    return {"x": x, "y": np.sin(2.0 * np.pi * x) + 0.15 * noise}


def _holed(cells: np.ndarray, hole: object) -> np.ndarray:
    cells[7] = hole
    return cells


def _labels(n: int) -> np.ndarray:
    return np.full(n, "a", dtype=object)


UNUSED: dict[str, Callable[[int], np.ndarray]] = {
    "a hole": lambda n: _holed(np.ones(n), np.nan),
    "an infinite value": lambda n: _holed(np.ones(n), np.inf),
    "only holes": lambda n: np.full(n, np.nan),
    "an empty label": lambda n: _holed(_labels(n), ""),
    "a missing label": lambda n: _holed(_labels(n), None),
    # No label of the training data comes back in the new rows.
    "a label for each row": lambda n: np.array([f"{i} of {n}" for i in range(n)], dtype=object),
    "dates": lambda n: np.arange(n).astype("datetime64[D]"),
}


def _arrow(columns: dict[str, Any]) -> pa.Table:
    """Holes are nulls here."""
    return pa.table({name: pa.array(cells, from_pandas=True) for name, cells in columns.items()})


def _mean(model: Any, rows: Any) -> np.ndarray:
    return np.asarray(model.predict(rows, return_type="dict")["posterior_mean"], dtype=float)


@pytest.fixture(scope="module")
def alone() -> gamfit.Model:
    return gamfit.fit(_data(), "y ~ s(x)")


@pytest.mark.parametrize("cells", UNUSED.values(), ids=UNUSED)
@pytest.mark.parametrize("table", [dict, pd.DataFrame, _arrow])
def test_an_unused_column_may_hold_anything(
    alone: gamfit.Model, table: Callable[[dict[str, Any]], Any], cells: Callable[[int], np.ndarray]
) -> None:
    rows = table({**_data(), "unused": cells(N)})
    model = gamfit.fit(rows, "y ~ s(x)")
    summary = model.summary()
    assert summary.n_obs == N
    assert summary.deviance == pytest.approx(alone.summary().deviance, rel=1e-10)
    expected = _mean(alone, {"x": GRID})
    np.testing.assert_allclose(_mean(model, {"x": GRID}), expected, rtol=1e-10, atol=1e-10)

    new = table({"x": GRID, "unused": cells(GRID.size)})
    assert model.check(new).ok
    np.testing.assert_allclose(_mean(model, new), _mean(model, {"x": GRID}), rtol=0.0, atol=1e-12)
    assert model.residuals(rows).shape == (N,)
    assert model.sample(rows, samples=4, seed=1).predict(new)["posterior_mean"].shape == GRID.shape
    assert gamfit.validate_formula(rows, "y ~ s(x)").response_column == "y"


# The variable of `by=` is no argument of the smooth, so it could be taken for an unused one.
@pytest.mark.parametrize("formula, column", [("y ~ s(x)", "x"), ("y ~ s(x, by=w)", "w")])
def test_a_used_column_is_read_and_needed(formula: str, column: str) -> None:
    data = _data()
    data["w"] = np.random.default_rng(7).uniform(0.5, 2.0, N)
    data["y"] = data["y"] * data["w"]
    model = gamfit.fit(data, formula)
    rows = {"x": GRID, "w": np.full(GRID.size, 0.6)}
    changed = {**rows, column: rows[column][::-1] + 0.1}
    assert not np.allclose(_mean(model, rows), _mean(model, changed))
    del rows[column]
    with pytest.raises(gamfit.errors.DataError, match=f"'{column}'"):
        model.predict(rows)


def test_an_intercept_needs_the_number_of_rows_only() -> None:
    """A table without a used column was once a table without a column, which is refused."""
    data = _data()
    model = gamfit.fit(data, "y ~ 1")
    for new in ({"x": GRID}, pd.DataFrame({"x": GRID})):
        np.testing.assert_allclose(_mean(model, new), np.full(11, data["y"].mean()), atol=1e-9)

"""A row of weight zero is no row, and an offset is a number whatever values it had in the fit."""

from typing import Any

import numpy as np
import pytest

import gamfit

GRID = {"x": np.linspace(0.05, 0.95, 41)}


# A column of zeros and ones was once taken for a yes-or-no column, and no other offset was
# accepted with new rows.
@pytest.mark.parametrize("ones", [0.0, 0.5])
def test_an_offset_of_zeros_and_ones_takes_any_number_later(ones: float) -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 1.0, 300)
    y = rng.poisson(np.exp(0.5 + np.sin(6.0 * x))).astype(float)
    off = (rng.uniform(size=300) < ones).astype(float)
    model = gamfit.fit({"x": x, "y": y, "off": off}, "y ~ s(x)", family="poisson", offset="off")

    def mean(offset: float) -> np.ndarray:
        return np.asarray(model.predict({**GRID, "off": np.full(41, offset)}))

    for offset in (0.5, np.log(2.0)):
        np.testing.assert_allclose(mean(offset) / mean(0.0), np.exp(offset), rtol=1e-12)


def _zero_weight_problem(family: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(8)
    n = 300
    x = rng.uniform(0.0, 1.0, n)
    w = (rng.uniform(size=n) > 0.3).astype(float)
    # The zero-weight rows include the extreme covariate values, so the
    # training range, knots and centering of the weighted fit would all see
    # rows that deletion removes.
    w[np.argmin(x)] = 0.0
    w[np.argmax(x)] = 0.0
    if family == "poisson":
        y = rng.poisson(np.exp(0.5 + np.sin(6.0 * x))).astype(float)
        y[w == 0] = 40.0
    else:
        y = np.sin(6.0 * x) + rng.normal(0.0, 0.3, n)
        y[w == 0] = 1e3
    return {"x": x, "y": y, "w": w}, w > 0


def _assert_same_fit(weighted: Any, deleted: Any, grid: dict[str, Any]) -> None:
    np.testing.assert_allclose(
        weighted.predict(grid), deleted.predict(grid), rtol=1e-10, atol=1e-12
    )
    sw, sd = weighted.summary(), deleted.summary()
    np.testing.assert_allclose(sw.lambdas, sd.lambdas, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(sw.edf_total, sd.edf_total, rtol=1e-10, atol=0.0)
    assert sw.n_obs == sd.n_obs


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
@pytest.mark.parametrize(
    "formula", ["y ~ s(x)", "y ~ s(x, knot_placement=uniform)", "y ~ s(x, bs='cr')"]
)
def test_zero_weight_rows_are_exactly_deleted_rows(family: str, formula: str) -> None:
    data, keep = _zero_weight_problem(family)
    weighted = gamfit.fit(data, formula, family=family, weights="w")
    deleted = gamfit.fit({"x": data["x"][keep], "y": data["y"][keep]}, formula, family=family)
    _assert_same_fit(weighted, deleted, GRID)


def test_zero_weight_rows_drop_factor_levels_they_alone_carry() -> None:
    data, keep = _zero_weight_problem("gaussian")
    rng = np.random.default_rng(21)
    g = np.where(rng.uniform(size=keep.size) > 0.5, "a", "b").astype(object)
    # Level "c" appears only on zero-weight rows: deleting them removes it.
    g[np.flatnonzero(~keep)[:5]] = "c"
    data["g"] = g
    formula = "y ~ s(x) + g"
    weighted = gamfit.fit(data, formula, weights="w")
    deleted = gamfit.fit(
        {"x": data["x"][keep], "y": data["y"][keep], "g": g[keep]}, formula
    )
    grid = dict(GRID, g=np.where(np.arange(GRID["x"].size) % 2 == 0, "a", "b").astype(object))
    _assert_same_fit(weighted, deleted, grid)


def test_all_zero_weights_are_refused() -> None:
    data, _ = _zero_weight_problem("gaussian")
    data["w"] = np.zeros_like(data["w"])
    with pytest.raises(gamfit.errors.DataError, match="no positive weight"):
        gamfit.fit(data, "y ~ s(x)", weights="w")

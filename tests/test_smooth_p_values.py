"""The p-value of a smooth in ``summary()``: its level, its power, and when there is none.

Smooths of one covariate under each family, groups and linear terms are in
``tests/inference/term_p_values.rs``.
"""

import zlib
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

import gamfit

TAU = 2.0 * np.pi
Draw = tuple[dict[str, np.ndarray], str, list[str]]


def _rng(name: str, draw: int) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(name.encode()), draw])


def _rows(data: object, formula: str, **options: str) -> dict[str, dict[str, float]]:
    summary = gamfit.fit(data, formula, **options).summary()
    return {row["name"]: row for row in summary.smooth_terms}


def _groups(rng: np.random.Generator, n: int, amplitude: float) -> tuple[np.ndarray, ...]:
    """A curve in the group `a` and a level in each group."""
    g = np.array(["a", "b", "c"])[rng.integers(0, 3, n)]
    x = rng.uniform(size=n)
    level = np.select([g == "a", g == "b"], [0.0, 0.5], -0.5)
    return g, x, level + np.where(g == "a", amplitude * np.sin(TAU * x), 0.0)


def _by_factor(rng: np.random.Generator) -> Draw:
    g, x, mean = _groups(rng, 300, 1.5)
    y = mean + 0.8 * rng.standard_normal(300)
    nulls = ["s(x, by=g):by=g[b]", "s(x, by=g):by=g[c]"]
    return {"y": y, "x": x, "g": g}, "y ~ s(x, by=g)", nulls


def _interaction(rng: np.random.Generator) -> Draw:
    x1, x2 = rng.uniform(size=200), rng.uniform(size=200)
    y = np.sin(TAU * x1) + 0.8 * np.cos(TAU * x2) + 0.8 * rng.standard_normal(200)
    return {"y": y, "x1": x1, "x2": x2}, "y ~ s(x1) + s(x2) + ti(x1, x2)", ["ti(x1, x2)"]


def _varying(rng: np.random.Generator) -> Draw:
    x, z = rng.uniform(size=300), rng.standard_normal(300)
    y = np.sin(TAU * x) + 0.8 * rng.standard_normal(300)
    return {"y": y, "x": x, "z": z}, "y ~ s(x) + s(x, by=z)", ["s(x, by=z)"]


# A Wald test had a lump of p-values near one, where REML made the term flat, and too many near
# zero, where it did not and the same data had chosen the rank.
@pytest.mark.parametrize(
    ("name", "draw"),
    [("by_factor", _by_factor), ("ti", _interaction), ("varying_coefficient", _varying)],
)
def test_an_interaction_without_an_effect_has_uniform_p_values(
    name: str,
    draw: Callable[[np.random.Generator], Draw],
    assert_uniform: Callable[[str, np.ndarray, float], None],
) -> None:
    found: dict[str, list[float]] = {}
    for index in range(500):
        data, formula, nulls = draw(_rng(name, index))
        rows = _rows(pd.DataFrame(data), formula)
        for term in nulls:
            found.setdefault(term, []).append(rows[term]["p_value"])
    for term, p_values in found.items():
        # Four terms with seven checks each fail together in 1 % of all samples.
        assert_uniform(term, np.array(p_values), 0.01 / 28)


# The penalty on a line shrinks most of this effect, and a test that weighted its directions by
# the penalties saw it in 4 % of the fits.
def test_a_coefficient_that_varies_is_found() -> None:
    found = 0
    for index in range(100):
        rng = _rng("varying_coefficient_power", index)
        x, z = rng.uniform(size=300), rng.standard_normal(300)
        y = np.sin(TAU * x) + 0.4 * z * np.cos(np.pi * x) + 0.8 * rng.standard_normal(300)
        rows = _rows(pd.DataFrame({"y": y, "x": x, "z": z}), "y ~ s(x) + s(x, by=z)")
        found += rows["s(x, by=z)"]["p_value"] <= 0.05
    assert found >= 90


# The direction of the line in the test was one along the ends of the range: 7 % were found.
def test_the_curve_of_one_group_is_found_in_a_yes_or_no_response() -> None:
    found, refused = 0, []
    for index in range(60):
        rng = _rng("by_factor_binomial_power", index)
        g, x, eta = _groups(rng, 600, 2.0)
        y = (rng.uniform(size=600) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
        try:
            data = pd.DataFrame({"y": y, "x": x, "g": g})
            rows = _rows(data, "y ~ s(x, by=g)", family="binomial")
        except gamfit.errors.ConvergenceError as error:
            refused.append(f"table {index}: {error}")
            continue
        found += rows["s(x, by=g):by=g[a]"]["p_value"] <= 0.05
    assert found >= 54, f"{found} found, {len(refused)} refused"
    assert not refused, "\n".join(refused)


@pytest.mark.parametrize("seed", [1, 3, 11, 21, 42])
def test_the_smooth_that_is_nearly_all_of_the_signal_is_found_2142(seed: int) -> None:
    """The test took the directions with the largest variance first, and a wave is in the others:
    p was 0.99."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(0.0, 1.0, 300), rng.uniform(0.0, 1.0, 300)
    y = np.sin(TAU * x1) + 0.35 * x2 + rng.normal(0.0, 0.3, 300)
    rows = _rows({"y": y, "x1": x1, "x2": x2}, "y ~ s(x1) + s(x2)")
    assert rows["s(x1)"]["p_value"] < 1e-3 and rows["s(x1)"]["chi_sq"] > 50.0
    assert 0.0 <= rows["s(x2)"]["p_value"] <= 1.0


@pytest.mark.parametrize("effect", [0.0, 2.0])
def test_a_surface_beside_a_factor_is_found_when_it_is_there_4563(effect: float) -> None:
    rng = np.random.default_rng(31)
    x, z = rng.uniform(-1.0, 1.0, 240), rng.uniform(-1.0, 1.0, 240)
    code = rng.integers(0, 3, 240)
    noise = np.random.default_rng(4563).standard_normal(240)
    y = 0.8 * code + effect * np.sin(2.5 * x * z) + 0.25 * noise
    data = {"x": x, "z": z, "g": [f"g{level}" for level in code], "y": y}
    p = _rows(data, "y ~ factor(g) + te(x, z)")["te(x, z)"]["p_value"]
    assert p < 0.01 if effect else p > 1e-6


SHAPES = {
    "monotone_increasing": lambda x: x,
    "monotone_decreasing": lambda x: -x,
    "convex": lambda x: (x - 0.5) ** 2,
    "concave": lambda x: -((x - 0.5) ** 2),
}


@pytest.mark.parametrize("shape", SHAPES)
def test_a_smooth_with_a_shape_says_why_it_has_no_p_value(shape: str) -> None:
    """Without an effect it is at the tip of a cone, where no law of the statistic is known. An
    empty field would read as "not significant"."""
    rng = np.random.default_rng(7)
    x1, x2 = rng.uniform(0.0, 1.0, 200), rng.uniform(0.0, 1.0, 200)
    y = np.sin(TAU * x1) + SHAPES[shape](x2) + rng.normal(0.0, 0.3, 200)
    shaped = f"s(x2, shape={shape})"
    rows = _rows({"x1": x1, "x2": x2, "y": y}, f"y ~ s(x1) + {shaped}")
    assert set(rows) == {"s(x1)", shaped}
    assert rows["s(x1)"]["p_value"] is not None
    assert "p_value_unavailable" not in rows["s(x1)"]
    assert rows[shaped].get("p_value") is None and rows[shaped].get("chi_sq") is None
    assert rows[shaped]["p_value_unavailable"] == "shape_constrained"
    assert rows[shaped]["edf"] >= 0.0

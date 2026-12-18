"""Factors: which columns are one, and what their levels do in a fit and a prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

import gamfit

LEVELS = np.array(["0", "1", "2", "3"])
MEANS = np.array([2.0, -3.0, 8.0, 1.0])


def _predict(model, rows) -> np.ndarray:
    return np.asarray(model.predict(rows), dtype=float).reshape(-1)


# The names of the levels look like numbers. They were once read as such, and the factor became
# a line or a numeric `by`: from a data frame (#1317, #1318) and from other tables (#1467, #1468).
@pytest.mark.parametrize("kind", ["frame", "dict", "records"])
def test_a_column_of_strings_is_a_factor(kind: str) -> None:
    rng = np.random.default_rng(1318)
    code = rng.integers(0, 4, 1200)
    x = rng.uniform(-3.0, 3.0, 1200)

    def table(**columns):
        columns = {name: values.tolist() for name, values in columns.items()}
        if kind == "dict":
            return columns
        frame = pd.DataFrame(columns)
        return frame if kind == "frame" else frame.to_dict("records")

    y = MEANS[code] + rng.normal(0.0, 0.25, 1200)
    model = gamfit.fit(table(g=LEVELS[code], y=y), "y ~ g")
    np.testing.assert_allclose(_predict(model, table(g=LEVELS)), MEANS, atol=0.15)

    truth = np.sin(2.0 * x)
    data = table(x=x, g=LEVELS[code], y=truth + rng.normal(0.0, 0.1, 1200))
    errors = _predict(gamfit.fit(data, "y ~ g + s(x, by=g)"), data) - truth
    for level in range(4):
        error = np.sqrt(np.mean(errors[code == level] ** 2))
        assert error < 0.1, f"level {level}: {error}"


def _names(model) -> list[str]:
    return [row["name"] for row in model.summary().coefficients]


# A group of numbers was a factor for the command line. In Python it was one for `factor(site)`
# alone, and `x:site` beside it multiplied by the number of the site.
def test_a_numbered_group_is_the_same_factor_in_every_table() -> None:
    rng = np.random.default_rng(5)
    code = np.arange(240) % 3
    x = rng.uniform(-1.0, 1.0, 240)
    y = np.array([1.0, -2.0, 0.5])[code] * x + code + rng.normal(0.0, 0.1, 240)
    columns = {"x": x, "site": np.array([3, 10, 200])[code], "y": y}
    frame = pd.DataFrame(columns)
    lists = {name: values.tolist() for name, values in columns.items()}
    tables = {
        "text": frame.astype({"site": str}),
        "int64": frame,
        "uint8": frame.astype({"site": "uint8"}),
        "float64": frame.astype({"site": "float64"}),
        "nullable": frame.astype({"site": "Int64"}),
        "arrays": columns,
        "lists": lists,
        "lists of floats": {**lists, "site": [float(site) for site in lists["site"]]},
        "records": frame.to_dict("records"),
        "polars": pl.DataFrame(lists),
    }
    models = {
        kind: gamfit.fit(table, "y ~ factor(site) + x + x:site") for kind, table in tables.items()
    }
    names = _names(models["text"])
    levels = [name for name in names if name.startswith("site[")]
    assert levels == ["site[3]", "site[10]", "site[200]"]
    expected = _predict(models["text"], tables["text"])
    assert np.sqrt(np.mean((expected - y) ** 2)) < 0.12
    for kind, model in models.items():
        assert _names(model) == names, kind
        for rows in (tables[kind], tables["float64"], tables["lists"]):
            np.testing.assert_allclose(_predict(model, rows), expected, atol=1e-7, err_msg=kind)

    array = frame.to_numpy()
    model = gamfit.fit(array, "x2 ~ factor(x1) + x0 + x0:x1")
    np.testing.assert_allclose(_predict(model, array[:, :2]), expected, atol=1e-7)


# As `float64` these two are one number.
def test_a_long_number_of_a_group_keeps_its_digits() -> None:
    ids = [2**53, 2**53 + 1]
    code = np.arange(60) % 2
    y = 5.0 * code + np.random.default_rng(6).normal(0.0, 0.1, 60)
    site = [ids[index] for index in code]
    for table in (
        pd.DataFrame({"site": np.array(site, dtype="int64"), "y": y}),
        pd.DataFrame({"site": np.array(site, dtype="uint64"), "y": y}),
        pd.DataFrame({"site": pd.array(site, dtype="Int64"), "y": y}),
        {"site": site, "y": y.tolist()},
        pl.DataFrame({"site": site, "y": y}),
    ):
        model = gamfit.fit(table, "y ~ factor(site)")
        assert _names(model) == ["Intercept", *(f"site[{number}]" for number in ids)]
        np.testing.assert_allclose(_predict(model, table)[:2], [0.0, 5.0], atol=0.2)


@pytest.fixture(scope="module")
def groups() -> pd.DataFrame:
    """Most rows have the level `a`, so the mean of the rows is not the mean of the levels."""
    rng = np.random.default_rng(2)
    code = rng.choice(3, size=2000, p=[0.8, 0.1, 0.1])
    y = 6.0 * code + rng.normal(0.0, 0.1, 2000)
    return pd.DataFrame({"g": np.array(["a", "b", "c"])[code], "year": 2000.0 + code, "y": y})


@pytest.mark.parametrize("term", ["g", "factor(g)", "group(g)"])
def test_a_factor_has_a_coefficient_for_each_level_and_one_strength(
    groups: pd.DataFrame, term: str
) -> None:
    model = gamfit.fit(groups, f"y ~ {term}")
    assert _names(model) == ["Intercept", "g[a]", "g[b]", "g[c]"]
    assert len(model.smoothing_parameters()) == 1


# A new level once got the mean of the levels without a word (#2102, #2137).
def test_only_a_random_effect_takes_a_new_level(groups: pd.DataFrame) -> None:
    levels = {"g": ["a", "b", "c", "z"], "year": [2000.0, 2001.0, 2002.0, 1999.0]}
    for term in ("g", "factor(g)", "factor(year)", "group(g)", 's(g, bs="re")'):
        column = "year" if "year" in term else "g"
        rows = pd.DataFrame({column: levels[column]})
        seen, new = rows[:3], rows[3:]
        model = gamfit.fit(groups, f"y ~ {term}")
        np.testing.assert_allclose(_predict(model, seen), [0.0, 6.0, 12.0], atol=0.2, err_msg=term)
        assert model.check(seen).ok, term
        if term in ("group(g)", 's(g, bs="re")'):
            assert model.check(new).ok, term
            assert abs(_predict(model, new)[0] - 6.0) < 1.5, term
        else:
            assert not model.check(new).ok, term
            words = "unseen level 'z'" if column == "g" else "unseen level '1999'"
            with pytest.raises(gamfit.errors.GamfitError, match=words):
                model.predict(new)


# Levels were once compared by their bits, in which the two zeros differ (#2145, #2146).
@pytest.mark.parametrize("term", ["factor(g)", 's(g, bs="re")'])
@pytest.mark.parametrize("both", [False, True])
def test_the_two_zeros_are_one_level(term: str, both: bool) -> None:
    rng = np.random.default_rng(2146)
    g = np.repeat([0.0, 1.0, 2.0], 200)
    y = np.array([4.0, -2.0, 3.0])[g.astype(int)] + rng.normal(0.0, 0.2, 600)
    if both:
        g[:100] = -0.0
    model = gamfit.fit(pd.DataFrame({"g": g, "y": y}), f"y ~ {term}")
    zeros = pd.DataFrame({"g": [0.0, -0.0]})
    first, second = _predict(model, zeros)
    assert first == second and abs(first - 4.0) < 0.3, (first, second)
    assert model.check(zeros).ok


# An interaction without main effects once left out a level: its cells fell on the intercept
# (#1159), and its slope was zero (#1158).
@pytest.mark.parametrize("terms, same", [("g:h", "g*h"), ("x:g", "x + x:g")])
def test_an_interaction_alone_has_all_levels(terms: str, same: str) -> None:
    rng = np.random.default_rng(1159)
    g, h = rng.integers(0, 2, 2400), rng.integers(0, 3, 2400)
    x = rng.uniform(-2.0, 2.0, 2400)
    cells = np.array([[0.0, 2.0, -1.0], [1.0, 6.0, -2.0]])
    truth = cells[g, h] if terms == "g:h" else np.array([1.5, -2.0])[g] * x
    y = truth + rng.normal(0.0, 0.1, 2400)
    names = {"g": np.array(["a", "b"])[g], "h": np.array(["p", "q", "r"])[h]}
    data = pd.DataFrame({**names, "x": x, "y": y})
    fitted = _predict(gamfit.fit(data, f"y ~ {terms}"), data)
    np.testing.assert_allclose(fitted, truth, atol=0.05)
    np.testing.assert_allclose(fitted, _predict(gamfit.fit(data, f"y ~ {same}"), data), atol=1e-4)


# The rows of the third level leave out the middle of the range. The basis was once divided by
# the small singular values that belong to the gap, and the design grew without a limit.
@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_a_gap_in_the_data_of_a_level_does_not_blow_up_its_smooth(family: str) -> None:
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        ends = np.concatenate([rng.uniform(0.0, 0.2, 5), rng.uniform(0.8, 1.0, 4)])
        x = np.concatenate([rng.uniform(0.0, 1.0, 80), ends])
        eta = 0.5 + 0.5 * np.sin(2.0 * np.pi * x)
        poisson = family == "poisson"
        y = rng.poisson(np.exp(eta)).astype(float) if poisson else eta + rng.normal(0.0, 0.3, 89)
        data = pd.DataFrame({"x": x, "g": ["A"] * 40 + ["B"] * 40 + ["C"] * 9, "y": y})
        model = gamfit.fit(data, "y ~ g + s(x, by=g)", family=family)
        rows = pd.DataFrame({"x": np.linspace(0.0, 1.0, 21), "g": ["C"] * 21})
        design = np.asarray(model.design_matrix(rows).matrix, dtype=float)
        assert np.abs(design).max() < 10.0
        distance = np.abs(_predict(model, rows) - y.mean()).max()
        assert distance < 2.0 * np.ptp(y), (seed, distance)

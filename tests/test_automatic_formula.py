"""``y ~ .`` and an estimator without a formula take every other column, each by what it holds:
numbers as a smooth, categories and strings as a factor, two values as a line. A column with one
value is left out, and that is said. A column without a signal ends with almost no freedom.
"""

import json
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest

import gamfit
from gamfit.sklearn import GAMClassifier, GAMRegressor

FORMULA = "y ~ s(x) + factor(grp) + factor(city) + flag + treated + s(noise)"


def _table(n=240):
    rng = np.random.default_rng(6)
    x, noise = rng.uniform(0.0, 1.0, n), rng.uniform(-1.0, 1.0, n)
    code, treated = rng.integers(0, 3, n), rng.integers(0, 2, n).astype(float)
    mean = np.sin(2.0 * np.pi * x) + np.array([0.0, 0.5, -0.5])[code] + 0.4 * treated
    rows = pd.DataFrame(
        {
            "x": x,
            "grp": pd.Categorical(np.array(["a", "b", "c"])[code]),
            "city": rng.choice(["north", "south", "east", "west"], n).astype(object),
            "flag": rng.random(n) < 0.5,
            "constant": 2.5,
            "treated": treated,
            "noise": noise,
        }
    )
    return rows, mean + rng.normal(0.0, 0.3, n)


def test_an_estimator_without_a_formula_writes_one_and_says_what_it_leaves_out():
    rows, y = _table()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = GAMRegressor().fit(rows, y)
    assert model.formula_ == model.model_.formula == FORMULA
    assert list(model.feature_names_in_) == list(rows.columns)
    said = [str(warning.message) for warning in caught]
    assert any("'constant'" in text and "single value" in text for text in said), said
    assert any(FORMULA in text for text in said), said
    with pytest.raises(ValueError, match="pass y"):
        GAMRegressor().fit(rows)


def test_the_program_writes_the_same_formula(tmp_path, gam_program):
    rows, y = _table()
    table = rows.assign(y=y)
    assert gamfit.fit(table, "y ~ .").formula == FORMULA
    data, saved = tmp_path / "rows.csv", tmp_path / "model.gam"
    table.assign(flag=table["flag"].astype(int)).to_csv(data, index=False)
    command = [gam_program, "fit", str(data), "y ~ .", "--out", str(saved)]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert FORMULA in done.stderr
    assert json.loads(saved.read_text())["model"]["formula"] == FORMULA


def test_a_term_that_is_written_out_is_not_added_again():
    rows, y = _table()
    model = gamfit.fit(rows.assign(y=y), "y ~ s(x, k=12) + .")
    assert model.formula == FORMULA.replace("s(x)", "s(x, k=12)")


def test_a_column_without_a_signal_ends_with_almost_no_freedom():
    rng = np.random.default_rng(11)
    rows = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 800), "z": rng.uniform(0.0, 1.0, 800)})
    model = GAMRegressor().fit(rows, np.sin(5.0 * rows["x"]) + rng.normal(0.0, 0.3, 800))
    assert model.formula_ == "y ~ s(x) + s(z)"
    freedom = {term["name"]: term["edf"] for term in model.model_.summary().smooth_terms}
    assert freedom["s(z)"] < 0.5 and freedom["s(x)"] > 2.0, freedom


def test_an_array_and_a_classifier_have_one_too():
    rng = np.random.default_rng(3)
    rows = np.column_stack([rng.uniform(0.0, 1.0, 400), rng.integers(0, 2, 400)])
    y = np.cos(3.0 * rows[:, 0]) + 0.5 * rows[:, 1] + rng.normal(0.0, 0.2, 400)
    assert GAMRegressor().fit(rows, y).formula_ == "y ~ s(x0) + x1"
    labels = np.where(rows[:, 0] + rng.normal(0.0, 0.2, 400) > 0.5, "yes", "no")
    model = GAMClassifier(family="binomial").fit(rows, labels)
    assert model.formula_ == "y ~ s(x0) + x1"
    assert list(model.classes_) == ["no", "yes"] and model.score(rows, labels) > 0.75

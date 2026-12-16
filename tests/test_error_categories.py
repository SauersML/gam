"""One exception hierarchy, chosen by the engine's ``ErrorCategory``.

Every failure the engine reports carries one category (formula, data,
convergence, not fitted, internal). Python raises the category's class and the
CLI exits with the category's code, so both front ends classify a failure the
same way without reading its message.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gamfit._rust")

import gamfit


def _categorical_frame(n: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    x = np.linspace(0.0, 1.0, n)
    grp = np.array(["north", "south", "east"])[np.arange(n) % 3]
    y = np.sin(4.0 * x) + (grp == "south") + rng.normal(0.0, 0.1, n)
    return pd.DataFrame({"y": y, "x": x, "grp": grp})


@pytest.mark.parametrize(
    ("category", "python_bases"),
    [
        (gamfit.errors.FormulaError, (ValueError,)),
        (gamfit.errors.DataError, (ValueError,)),
        (gamfit.errors.ConvergenceError, (RuntimeError,)),
        (gamfit.errors.NotFittedError, (ValueError, AttributeError)),
        (gamfit.errors.InternalError, (RuntimeError,)),
    ],
)
def test_each_category_base_is_a_gamfit_error_and_its_python_builtin(category, python_bases):
    assert issubclass(category, gamfit.errors.GamfitError)
    for base in python_bases:
        assert issubclass(category, base)


def test_categories_are_disjoint():
    categories = [
        gamfit.errors.FormulaError,
        gamfit.errors.DataError,
        gamfit.errors.ConvergenceError,
        gamfit.errors.NotFittedError,
        gamfit.errors.InternalError,
    ]
    for left in categories:
        for right in categories:
            if left is not right:
                assert not issubclass(left, right), (left, right)


@pytest.mark.parametrize("formula", ["y ~ s(grp)", "y ~ s(x) + s(grp)", "y ~ te(x, grp)", "y ~ linear(grp)"])
def test_a_numeric_term_on_a_string_column_is_a_formula_error_naming_the_column(formula):
    with pytest.raises(gamfit.errors.FormulaError) as caught:
        gamfit.fit(_categorical_frame(), formula)
    message = str(caught.value)
    assert "'grp'" in message
    assert "'north' at row 1" in message
    for alternative in ("factor(grp)", "group(grp)", "s(x, by=grp)", "fs(x, grp)", 's(grp, bs="re")'):
        assert alternative in message, (alternative, message)


def test_a_pandas_categorical_column_is_refused_the_same_way():
    frame = _categorical_frame()
    frame["grp"] = frame["grp"].astype("category")
    with pytest.raises(gamfit.errors.FormulaError, match="'grp'"):
        gamfit.fit(frame, "y ~ s(grp)")


def test_a_stray_string_in_a_numeric_object_column_is_reported_with_its_row():
    frame = _categorical_frame()
    values = frame["x"].astype(object)
    values.iloc[4] = "oops"
    frame["x"] = values
    with pytest.raises(gamfit.errors.FormulaError) as caught:
        gamfit.fit(frame, "y ~ s(x)")
    message = str(caught.value)
    assert "'x'" in message
    assert "'oops' at row 5" in message
    assert "meant to be numeric" in message


@pytest.mark.parametrize("formula", ["y ~ s(x, by=grp)", "y ~ fs(x, grp)", 'y ~ s(grp, bs="re")', "y ~ factor(grp) + s(x)"])
def test_the_terms_the_refusal_suggests_accept_the_same_column(formula):
    model = gamfit.fit(_categorical_frame(), formula)
    assert np.all(np.isfinite(np.asarray(model.predict(_categorical_frame()), dtype=float)))


def test_a_malformed_formula_is_a_formula_error():
    with pytest.raises(gamfit.errors.FormulaError):
        gamfit.fit(_categorical_frame(), "y ~ s(")


def test_a_missing_column_is_a_formula_error():
    with pytest.raises(gamfit.errors.ColumnNotFoundError) as caught:
        gamfit.fit(_categorical_frame(), "y ~ s(absent_column)")
    assert caught.value.column == "absent_column"
    assert caught.value.available == ["y", "x", "grp"]
    assert caught.value.variant == "WorkflowError::ColumnNotFound"


def test_non_finite_data_is_a_data_error():
    frame = _categorical_frame()
    frame.loc[7, "x"] = np.nan
    with pytest.raises(gamfit.errors.DataError, match="'x'"):
        gamfit.fit(frame, "y ~ s(x)")


def test_a_likelihood_maximum_on_the_link_feasibility_boundary_is_a_data_error():
    # An all-zero group puts the identity-Poisson maximum on eta = 0.
    group = np.repeat([0.0, 1.0], 200)
    y = np.where(group == 0.0, 0.0, np.random.default_rng(5).poisson(5.0, 400)).astype(float)
    with pytest.raises(gamfit.errors.DataError, match="feasib") as caught:
        gamfit.fit(
            {"g": group, "y": y},
            "y ~ linear(g, double_penalty=false)",
            family="poisson",
            link="identity",
        )
    assert not isinstance(caught.value, gamfit.errors.ConvergenceError)


def test_an_unpredictable_cell_is_a_data_error():
    model = gamfit.fit(_categorical_frame(), "y ~ s(x) + factor(grp)")
    new = _categorical_frame(6)
    new.loc[2, "grp"] = "west"
    with pytest.raises(gamfit.errors.DataError, match="'west'") as caught:
        model.predict(new)
    assert not isinstance(caught.value, gamfit.errors.SchemaMismatchError)


def test_every_call_on_new_rows_reports_a_missing_column_as_a_schema_mismatch():
    train = _categorical_frame()
    model = gamfit.fit(train, "y ~ s(x) + factor(grp)")
    new = train.drop(columns="x")
    calls = {
        "predict": lambda: model.predict(new),
        "conformal": lambda: model.predict(new, interval="conformal", training_data=train),
        "design_matrix": lambda: model.design_matrix(new),
        "residuals": lambda: model.residuals(new),
        "sample": lambda: model.sample(new),
        "sample_replicates": lambda: model.sample_replicates(new, 2),
    }
    raised = {}
    for name, call in calls.items():
        with pytest.raises(gamfit.errors.GamfitError, match="'x'") as caught:
            call()
        raised[name] = caught.type
    assert raised == dict.fromkeys(calls, gamfit.errors.SchemaMismatchError)


def test_an_unfinished_solve_is_a_convergence_error():
    rng = np.random.RandomState(7)
    n = 30
    t = np.sort(rng.uniform(-1.0, 1.0, n))
    y = np.c_[np.sin(2.0 * t), t**2, np.cos(1.5 * t)]
    # Without iterations the solve ends at its start.
    with pytest.raises(gamfit.errors.ConvergenceError) as caught:
        gamfit.reml.gaussian_reml_optimize_latent(
            y, np.linspace(-1.0, 1.0, 16)[:, None], t=t[:, None], max_iter=0
        )
    assert caught.value.category == "convergence"


def test_an_unfitted_estimator_raises_not_fitted_error():
    pytest.importorskip("sklearn")
    from gamfit.sklearn import GAMRegressor

    estimator = GAMRegressor(formula="y ~ s(x)")
    with pytest.raises(gamfit.errors.NotFittedError) as caught:
        estimator.predict(_categorical_frame()[["x"]])
    assert isinstance(caught.value, ValueError)
    assert isinstance(caught.value, AttributeError)
    assert "GAMRegressor" in str(caught.value)


@pytest.mark.parametrize("data", [{"x": [1.0, 2.0], "y": [1.0]}, []])
def test_a_malformed_table_is_a_data_error(data):
    with pytest.raises(gamfit.errors.DataError) as caught:
        gamfit.fit(data, "y ~ x")
    # The Python layer found it, so there is no engine error to name.
    assert caught.value.variant is None and caught.value.category is None


def test_an_option_without_its_companion_is_a_formula_error():
    with pytest.raises(gamfit.errors.FormulaError, match="response_columns is required"):
        gamfit.fit({"y": [1.0]}, "y ~ 1", response_geometry="simplex")


@pytest.mark.parametrize("option", ["weights", "offset", "noise_offset", "z_column"])
def test_an_array_in_place_of_a_column_name_is_named(option):
    frame = _categorical_frame()
    with pytest.raises(TypeError, match=f"{option} takes the name of a column .* not a ndarray"):
        gamfit.fit(frame, "y ~ s(x)", **{option: np.ones(len(frame))})


@pytest.mark.parametrize(
    ("term", "message"),
    [
        ("offset(x)", "option of the fit"),
        ("log(x)", "add a transformed column to the table"),
        ("-x", "'-x' is neither a column name nor a term"),
        ("s(x, bs=xx)", "'xx'; bs= takes ps, cr"),
    ],
)
def test_a_term_that_does_not_exist_is_refused_with_what_does(term, message):
    with pytest.raises(gamfit.errors.GamfitError, match=message):
        gamfit.validate_formula(_categorical_frame(), f"y ~ {term}")


def test_a_document_that_is_no_model_is_refused_in_words():
    with pytest.raises(gamfit.errors.SchemaMismatchError, match="names no kind"):
        gamfit.loads(b'{"a": 1}')


def test_loads_says_what_takes_a_path():
    with pytest.raises(TypeError, match="load takes the path"):
        gamfit.loads("model.gam")

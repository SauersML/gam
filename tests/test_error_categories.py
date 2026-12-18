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

import gamfit
from gamfit.sklearn import GAMRegressor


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


@pytest.mark.parametrize(
    "terms",
    [
        "s(grp)",
        "s(x) + s(grp)",
        "te(x, grp)",
        "linear(grp)",
        's(grp, bs="cyclic")',
        "tps(x, grp)",
        "matern(grp)",
    ],
)
def test_a_numeric_term_on_a_string_column_is_a_formula_error_naming_the_column(terms):
    with pytest.raises(gamfit.errors.FormulaError) as caught:
        gamfit.fit(_categorical_frame(), f"y ~ {terms}")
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


@pytest.mark.parametrize(
    "terms", ["s(x, by=grp)", "fs(x, grp)", 's(grp, bs="re")', "factor(grp) + s(x)"]
)
def test_the_terms_the_refusal_suggests_accept_the_same_column(terms):
    model = gamfit.fit(_categorical_frame(), f"y ~ {terms}")
    assert np.all(np.isfinite(np.asarray(model.predict(_categorical_frame()), dtype=float)))


# A mistyped option was once ignored.
@pytest.mark.parametrize(
    "term", ["factor(grp, foo=1)", "factor(grp, double_penalty=false)", "group(grp, k=4)"]
)
def test_the_terms_of_a_factor_take_no_options(term):
    with pytest.raises(gamfit.errors.FormulaError, match="does not accept option"):
        gamfit.fit(_categorical_frame(), f"y ~ {term}")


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


@pytest.mark.parametrize("term", ["s(x)", "cyclic(x)", "matern(x)", "s(x, bs=cr)"])
def test_a_smooth_of_a_constant_column_is_a_data_error(term):
    frame = _categorical_frame().assign(x=2.5)
    with pytest.raises(gamfit.errors.DataError, match="'x' is constant") as caught:
        gamfit.fit(frame, f"y ~ {term}")
    assert f"in term {term}" in str(caught.value)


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


def test_a_response_that_the_family_cannot_have_is_a_data_error_of_its_residuals():
    x = np.linspace(0.0, 1.0, 60)
    model = gamfit.fit({"x": x, "y": np.arange(60.0) % 5}, "y ~ x", family="poisson")
    rows = {"x": [0.2, 0.4], "y": [1.0, -1.0]}
    with pytest.raises(gamfit.errors.DataError, match="column 'y' is outside .* row 2 has value -1"):
        model.residuals(rows)
    # The difference from the mean needs no likelihood.
    assert model.residuals(rows, type="response")[1] < -1.0


def test_sampling_says_whether_the_rows_or_the_call_is_wrong():
    x = np.linspace(0.0, 1.0, 60)
    rows = {"x": x, "y": np.arange(60.0) % 5, "w": np.ones(60)}
    model = gamfit.fit(rows, "y ~ x", family="poisson", weights="w")
    with pytest.raises(gamfit.errors.DataError, match="column 'w' holds the prior weights"):
        model.sample(rows | {"w": -np.ones(60)})
    with pytest.raises(gamfit.errors.FormulaError, match="n_samples"):
        model.sample(rows, samples=1)
    draws = model.sample(rows, samples=200)
    with pytest.raises(gamfit.errors.FormulaError, match="level"):
        draws.interval(1.5)
    with pytest.raises(gamfit.errors.SchemaMismatchError, match="'w'"):
        model.sample_replicates({"x": x}, 2)


def test_a_prediction_says_whether_the_rows_or_the_call_is_wrong():
    x = np.linspace(0.0, 1.0, 60)
    model = gamfit.fit({"x": x, "y": np.arange(60.0) % 5}, "y ~ x")
    with pytest.raises(gamfit.errors.SchemaMismatchError, match="missing required column 'x'"):
        model.predict({"z": x})
    with pytest.raises(gamfit.errors.DataError, match="column 'x'") as caught:
        model.predict({"x": [0.5, np.nan]})
    assert caught.value.category == "input"
    with pytest.raises(gamfit.errors.FormulaError, match="time_grid applies to survival models"):
        model.predict({"x": x}, time_grid=[1.0])


def test_a_question_about_a_term_says_whether_the_rows_or_the_call_is_wrong():
    x = np.linspace(0.0, 1.0, 60)
    rows = {"x": x, "y": np.arange(60.0) % 5}
    model = gamfit.fit(rows, "y ~ s(x)")
    with pytest.raises(gamfit.errors.DataError, match="supply rows on which the predictor varies"):
        model.variance_share({"x": [0.5, 0.5]})
    with pytest.raises(gamfit.errors.FormulaError, match=r"s\(z\).* is not a term of this model"):
        model.partial_dependence("s(z)")
    with pytest.raises(gamfit.errors.FormulaError, match="confidence level"):
        model.partial_dependence("s(x)", level=1.0)
    with pytest.raises(gamfit.errors.FormulaError, match="unknown target"):
        model.debiased_functional(rows, target="median")


def test_a_row_that_is_no_composition_is_a_data_error():
    rows = {"x": [0.0, 0.5, 1.0], "a": [0.5, 0.0, 0.4], "b": [0.5, 1.0, 0.6]}
    with pytest.raises(gamfit.errors.DataError):
        gamfit.fit(rows, "a ~ x", response_geometry="simplex", response_columns=["a", "b"])


def test_an_unfitted_estimator_raises_not_fitted_error():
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
    with pytest.raises(TypeError, match=f"{option} must be the name of a column .* not a ndarray"):
        gamfit.fit(frame, "y ~ s(x)", **{option: np.ones(len(frame))})


@pytest.mark.parametrize(
    ("term", "message"),
    [
        ("offset(x)", "option of the fit"),
        ("log(x)", "compute the column in the data"),
        ("-x", "`-x` is not a column name"),
        ("C(grp)", r"`C\(\)` is not a term function.*factor\(grp\)"),
        ("s(x, bs=xx)", "'xx'; bs= takes ps, cr"),
    ],
)
def test_a_term_that_does_not_exist_is_refused_with_what_does(term, message):
    with pytest.raises(gamfit.errors.GamfitError, match=message):
        gamfit.validate_formula(_categorical_frame(), f"y ~ {term}")


@pytest.mark.parametrize(
    ("category", "change", "message"),
    [
        ("DataError", {"exit": ["4", "soon"]}, "subjects table has 'soon' in row 2 of the column 'exit'"),
        ("DataError", {"exit": pd.to_datetime(["2020-01-01", "2021-01-01"])}, "a date to days since"),
        ("DataError", {"exit": [0.5, 4.0]}, "after its exit"),
        ("DataError", {"leave": [4.0, 4.0]}, r"subjects table has no column 'exit'; it has \['id'"),
        ("FormulaError", {"formula": "s(time"}, ""),
        ("FormulaError", {"marks": {"visit": "often"}}, "unknown mark kind"),
    ],
)
def test_an_event_history_says_whether_a_table_or_the_call_is_wrong(category, change, message):
    subjects = {"id": ["a", "b"], "entry": [0.0, 0.0], "exit": [4.0, 4.0]}
    call = {"formula": "1", "marks": {"visit": "recurrent"}}
    for name, value in change.items():
        (call if name in call else subjects)[name] = value
    if "leave" in subjects:
        del subjects["exit"]
    with pytest.raises(getattr(gamfit.errors, category), match=message):
        gamfit.fit_event_history(subjects, [{"id": "a", "time": 1.0, "mark": "visit"}], **call)


def test_a_document_that_is_no_model_is_refused_in_words():
    with pytest.raises(gamfit.errors.DataError, match="names no kind"):
        gamfit.loads(b'{"a": 1}')


def test_loads_says_what_takes_a_path():
    with pytest.raises(TypeError, match="load takes the path"):
        gamfit.loads("model.gam")

"""Predict-time cell errors raise ``DataError`` naming the cell.

A NaN or infinite covariate, a missing categorical label and an unseen factor
level are problems with the rows handed to ``predict``, not with the fitted
model or its schema, so they raise a ``DataError`` that is no
``SchemaMismatchError``, with the column, the row and the offending level in the
message and a ``help:`` line. Before the fix they surfaced as the bare
``GamfitError`` umbrella, and a numeric-coded ``factor(g)`` level only failed deep
inside the design build without naming its column's training levels.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import gamfit
from gamfit.errors import DataError, FormulaError, SchemaMismatchError


def _training_frame():
    rng = np.random.default_rng(0)
    n = 240
    x = rng.uniform(0.0, 1.0, n)
    codes = rng.integers(0, 3, n)
    y = np.sin(6.0 * x) + codes + rng.normal(0.0, 0.3, n)
    labels = np.array([f"L{code}" for code in codes], dtype=object)
    return pd.DataFrame({"x": x, "y": y, "g": labels, "k": codes.astype(float)})


@pytest.fixture(scope="module")
def frame():
    return _training_frame()


@pytest.fixture(scope="module")
def label_model(frame):
    return gamfit.fit(frame, "y ~ s(x) + g")


def _predict_frame(x, g):
    return pd.DataFrame({"x": np.asarray(x, dtype=float), "g": np.array(g, dtype=object)})


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_covariate_raises_data_error(label_model, bad):
    with pytest.raises(DataError) as excinfo:
        label_model.predict(_predict_frame([0.5, bad], ["L0", "L1"]))
    message = str(excinfo.value)
    assert "column 'x'" in message and "row 2" in message, message
    assert "help:" in message, message
    assert not isinstance(excinfo.value, SchemaMismatchError)


def test_non_finite_covariate_in_a_dict_raises_data_error(label_model):
    with pytest.raises(DataError, match="column 'x'"):
        label_model.predict(
            {"x": np.array([0.5, np.nan]), "g": np.array(["L0", "L1"], dtype=object)}
        )


@pytest.mark.parametrize("formula", ["y ~ s(x) + g", "y ~ s(x) + factor(g)"])
def test_unseen_label_raises_data_error_naming_column_and_level(frame, formula):
    model = gamfit.fit(frame, formula)
    with pytest.raises(DataError) as excinfo:
        model.predict(_predict_frame([0.5, 0.5], ["L0", "LNEW"]))
    message = str(excinfo.value)
    assert "unseen level 'LNEW'" in message and "'g'" in message, message
    assert "L0" in message and "L2" in message, message
    assert "help:" in message, message


def test_missing_label_raises_data_error(label_model):
    with pytest.raises(DataError) as excinfo:
        label_model.predict(_predict_frame([0.5, 0.5], ["L0", None]))
    message = str(excinfo.value)
    assert "'g'" in message and "row 2" in message, message


def test_unseen_numeric_factor_level_raises_data_error(frame):
    model = gamfit.fit(frame, "y ~ s(x) + factor(k)")
    with pytest.raises(DataError) as excinfo:
        model.predict(pd.DataFrame({"x": [0.5, 0.5], "k": [1.0, 7.0]}))
    message = str(excinfo.value)
    assert "unseen level '7'" in message and "'k'" in message, message
    assert "row 2" in message, message


@pytest.mark.parametrize(
    ("column", "cells", "kind"),
    [
        ("x", None, "missing_column"),
        ("x", [0.5, np.inf], "non_finite"),
        ("x", ["low", "high"], "schema_mismatch"),
        ("g", ["L0", None], "missing_level"),
        ("g", ["L0", "LNEW"], "unseen_level"),
        ("k", [1.0, 7.0], "unseen_level"),
    ],
)
def test_check_names_what_predict_refuses(frame, column, cells, kind):
    model = gamfit.fit(frame, "y ~ s(x) + g + factor(k)")
    rows = _predict_frame([0.5, 0.5], ["L0", "L1"]).assign(k=[1.0, 2.0])
    assert model.check(rows)
    bad = rows.drop(columns=column) if cells is None else rows.assign(**{column: cells})
    check = model.check(bad)
    assert not check
    assert [(issue.kind, issue.column) for issue in check.issues] == [(kind, column)]
    with pytest.raises(DataError) as refused:
        model.predict(bad)
    assert check.issues[0].message in str(refused.value)
    with pytest.raises(SchemaMismatchError):
        check.raise_for_error()


def test_a_null_of_arrow_is_a_missing_value(label_model):
    rows = pa.table({"x": pa.array([0.1, None]), "g": ["L0", "L1"]})
    issues = label_model.check(rows).issues
    assert [(issue.kind, issue.column) for issue in issues] == [("non_finite", "x")]
    with pytest.raises(DataError, match="column 'x'"):
        label_model.predict(rows)


def test_a_random_effect_may_have_an_unknown_level(frame):
    model = gamfit.fit(frame, "y ~ s(x) + group(g)")
    rows = _predict_frame([0.5, 0.5], ["LNEW", None])
    assert model.check(rows)
    assert np.all(np.isfinite(model.predict(rows)))


@pytest.mark.parametrize("unknown", [np.nan, None, "pending"])
def test_the_response_of_a_row_to_predict_may_be_unknown(frame, unknown):
    weighted = frame.assign(w=np.linspace(0.5, 2.0, len(frame)))
    model = gamfit.fit(weighted, "y ~ s(x) + g", weights="w")
    rows = _predict_frame([0.25, 0.75], ["L0", "L1"]).assign(w=[1.0, 4.0])
    unlabelled = rows.assign(y=[unknown, unknown])
    assert model.check(unlabelled)
    options = {"interval": 0.9, "observation_interval": True}
    pd.testing.assert_frame_equal(
        model.predict(unlabelled, **options), model.predict(rows, **options)
    )
    np.testing.assert_array_equal(
        model.sample_replicates(unlabelled, 3), model.sample_replicates(rows, 3)
    )
    with pytest.raises(DataError, match="'y'"):
        model.residuals(unlabelled)


def test_seen_levels_still_predict(label_model):
    predictions = label_model.predict(_predict_frame([0.25, 0.75], ["L0", "L2"]))
    assert np.all(np.isfinite(np.asarray(predictions, dtype=float)))


def test_an_observation_band_needs_its_coverage(label_model, frame):
    with pytest.raises(FormulaError, match="observation_interval=True needs interval="):
        label_model.predict(frame, observation_interval=True)


def test_an_observation_band_of_a_weighted_model_needs_the_weights(frame):
    model = gamfit.fit(frame.assign(w=2.0), "y ~ s(x) + g", weights="w")
    rows = _predict_frame([0.25, 0.75], ["L0", "L1"])
    assert "posterior_mean_lower" in model.predict(rows, interval=0.9)
    with pytest.raises(DataError, match="'w'"):
        model.predict(rows, interval=0.9, observation_interval=True)


def test_a_conformal_set_takes_its_labelled_rows_once(label_model, frame):
    """The model does not hold them."""
    for rows in ({}, {"training_data": frame, "calibration": frame}):
        with pytest.raises(FormulaError, match="exactly one of training_data"):
            label_model.predict(frame, interval="conformal", **rows)
    with pytest.raises(FormulaError, match="training_data= applies only"):
        label_model.predict(frame, training_data=frame)


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ({"observation_interval": True}, "leave out observation_interval="),
        ({"time_grid": [1.0]}, "takes no time_grid="),
        ({"covariance_mode": "conditional"}, "uses no covariance"),
    ],
)
def test_a_conformal_set_refuses_what_it_does_not_read(label_model, frame, option, message):
    with pytest.raises(FormulaError, match=message):
        label_model.predict(frame, interval="conformal", training_data=frame, **option)

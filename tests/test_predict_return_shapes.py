"""What ``Model.predict`` returns is decided by the request, never by the payload."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import gamfit
from gamfit._tables import PredictionResult

POINT = ["linear_predictor_plugin", "mean_plugin", "posterior_mean"]
BAND = [
    "linear_predictor_standard_error",
    "posterior_mean_standard_error",
    "posterior_mean_lower",
    "posterior_mean_upper",
]


@pytest.fixture(scope="module")
def fitted() -> tuple[gamfit.Model, pd.DataFrame]:
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, 200)
    y = rng.poisson(np.exp(0.5 + 0.4 * x)).astype(float)
    model = gamfit.fit(pd.DataFrame({"x": x, "y": y}), "y ~ x", family="poisson")
    return model, pd.DataFrame({"x": [-1.0, 0.0, 1.0], "who": ["a", "b", "c"]})


def test_a_bare_prediction_is_the_point_vector(fitted) -> None:
    model, new = fitted
    point = model.predict(new)
    assert isinstance(point, np.ndarray) and point.shape == (3,)
    np.testing.assert_array_equal(point, model.predict(new, return_type="dict")["posterior_mean"])


def test_each_table_option_alone_gives_a_table(fitted) -> None:
    model, new = fitted
    as_dict = model.predict(new, return_type="dict")
    assert isinstance(as_dict, PredictionResult)
    assert [name for name in as_dict if not name.endswith("source")] == POINT
    np.testing.assert_array_equal(as_dict.posterior_mean, as_dict["posterior_mean"])

    keyed = model.predict(new, id_column="who")
    assert isinstance(keyed, pd.DataFrame)
    assert list(keyed.columns) == ["who", *POINT]
    assert keyed["who"].tolist() == ["a", "b", "c"]

    assert list(model.predict(new, interval=0.9).columns) == POINT + BAND


def test_a_table_comes_back_in_the_library_of_the_new_rows(fitted) -> None:
    model, new = fitted
    columns = {"x": new["x"].tolist()}
    expected = model.predict(columns, interval=0.9, return_type="dict")
    for rows, kind in (
        (new, pd.DataFrame),
        (pl.DataFrame(columns), pl.DataFrame),
        (pa.table(columns), pa.Table),
        # An array has no names, so the table is one with named fields.
        (new[["x"]].to_numpy(), np.ndarray),
        # A dict names no library, so it is the one of the training data.
        (columns, pd.DataFrame),
    ):
        table = model.predict(rows, interval=0.9)
        assert isinstance(table, kind)
        for name in POINT + BAND:
            values = np.asarray(table[name])
            assert values.dtype == np.float64
            np.testing.assert_array_equal(values, expected[name])
    with pytest.raises(ValueError, match="unsupported return_type 'arrowish'"):
        model.predict(new, return_type="arrowish")
    # Two columns end in `lower` for some models, so a short name is no name.
    with pytest.raises(AttributeError, match="no prediction column 'lower'"):
        _ = expected.lower


@pytest.mark.parametrize(
    "ids", [[2**53 + 1, 7, -3], list(pd.date_range("2026-01-01", periods=3)), [1.5, None, "c"]]
)
def test_row_identifiers_come_back_as_they_are(fitted, ids) -> None:
    model, new = fitted
    keyed = model.predict(new.assign(who=pd.Series(ids, dtype=object)), id_column="who")
    assert keyed["who"].tolist() == ids
    with pytest.raises(gamfit.errors.FormulaError, match="id_column 'nobody'"):
        model.predict(new, id_column="nobody")


def test_a_table_says_which_covariance_it_used(fitted) -> None:
    model, new = fitted
    conditional = model.predict(
        new, interval=0.9, covariance_mode="conditional", return_type="dict"
    )
    assert conditional.covariance_source == "conditional"
    # A curved link's posterior-mean point is conditional whatever the band uses.
    assert conditional.point_covariance_source == "conditional"
    assert model.predict(new, interval=0.9).attrs["covariance_source"] == model.predict(
        new, interval=0.9, return_type="dict"
    ).covariance_source


def test_an_expectile_fan_is_one_column_per_level(fitted) -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 1.0, 200)
    data = pd.DataFrame({"x": x, "y": x + rng.normal(0.0, 0.2, 200)})
    model = gamfit.fit(data, "y ~ x", family="expectile", expectile_tau=[0.2, 0.8])
    fan = model.predict(data)
    assert fan.shape == (200, 2)
    assert (fan[:, 0] < fan[:, 1]).all()

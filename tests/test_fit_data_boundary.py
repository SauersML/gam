import numpy as np
import pandas as pd
import pytest

import gamfit


@pytest.mark.parametrize(
    ("values", "problem"),
    [
        ([0.0, np.nan, 1.0], "non-finite value NaN"),
        ([0.0, np.inf, 1.0], "non-finite value inf"),
        ([0.0, -np.inf, 1.0], "non-finite value -inf"),
        ([np.nan, 4.0, np.nan], "only one non-missing value"),
    ],
)
def test_fit_rejects_numeric_degeneracy_with_typed_column_error(values, problem):
    frame = pd.DataFrame({"y": [0.0, 1.0, 2.0], "offender": values})
    with pytest.raises(gamfit.errors.DataError, match="column 'offender'.*" + problem):
        gamfit.fit(frame, "y ~ offender", family="gaussian")


@pytest.mark.parametrize(
    "frame, column, problem",
    [
        (pd.DataFrame([[0, 1, 2], [1, 2, 3]], columns=["y", "x", "x"]), "x", "duplicate name"),
        (pd.DataFrame({"y": [0.0, 1.0, 2.0], "group": pd.Categorical(["only"] * 3)}), "group", "fewer than two levels"),
    ],
)
def test_fit_rejects_structural_degeneracy_with_typed_column_error(frame, column, problem):
    with pytest.raises(gamfit.errors.DataError, match=f"column '{column}'.*{problem}"):
        gamfit.fit(frame, "y ~ group" if "group" in frame.columns else "y ~ x", family="gaussian")


def test_fit_refuses_a_table_without_rows():
    with pytest.raises(gamfit.errors.DataError, match="the table has no rows"):
        gamfit.fit(pd.DataFrame({"y": [], "x": []}), "y ~ x", family="gaussian")

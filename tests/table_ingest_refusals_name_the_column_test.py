"""Table-ingest refusals name the offending column and the numbers that fail.

A mapping whose columns disagree in length, a column that is not 1D, a column
that is not a vector at all, and a column the formula names but the table lacks are
each refused before the table reaches the fit. Each refusal
must say which column is wrong and by how much, and the data-shape refusals
must be the typed ``SchemaMismatchError`` the Rust encoder raises for the same
defect, so ``except gamfit.errors.DataError`` catches them.
"""

from __future__ import annotations

import numpy as np
import pytest

import gamfit
from gamfit._tables import normalize_table


def test_unequal_column_lengths_name_both_columns_and_row_counts() -> None:
    with pytest.raises(gamfit.errors.SchemaMismatchError) as exc_info:
        normalize_table({"x": [1.0, 2.0], "y": [1.0, 2.0, 3.0]})
    assert str(exc_info.value) == "column 'y' has 3 rows but column 'x' has 2"


def test_two_dimensional_column_names_the_column_and_its_shape() -> None:
    with pytest.raises(gamfit.errors.SchemaMismatchError) as exc_info:
        normalize_table({"x": np.ones((3, 2)), "y": [1.0, 2.0, 3.0]})
    assert str(exc_info.value) == "column 'x' must be 1D, got 2 dimensions (shape (3, 2))"


def test_non_vector_column_names_the_column_and_its_type() -> None:
    with pytest.raises(TypeError) as exc_info:
        normalize_table({"x": {"a": 1.0}, "y": [1.0]})
    assert str(exc_info.value) == (
        "column 'x' must be a 1D array-like sequence of cells, got dict"
    )


def test_a_missing_column_is_named_even_beside_a_column_no_fit_can_read() -> None:
    table = {
        "speed": np.linspace(0.0, 1.0, 20),
        "y": np.linspace(1.0, 2.0, 20) ** 2,
        "when": np.arange(20).astype("datetime64[D]"),
    }
    with pytest.raises(gamfit.errors.ColumnNotFoundError) as exc_info:
        gamfit.fit(table, "y ~ s(sped)")
    assert exc_info.value.column == "sped"
    assert exc_info.value.available == ["speed", "y", "when"]
    assert "speed" in exc_info.value.similar

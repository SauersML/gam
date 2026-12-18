"""The covariates of an event-history model through Python: a column of text has levels, and a
forecast takes a record by name, in order, or one for each stretch of time. What the fits
estimate is tested in Rust.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import gamfit

SUBJECTS = 120


@pytest.fixture(scope="module")
def model() -> gamfit.EventHistoryModel:
    """Four years with the log rate 0.6 g, and 0.6 more in one group and 0.4 less in the other."""
    rng = np.random.default_rng(41)
    score = rng.standard_normal(SUBJECTS)
    group = np.array(["low", "high"])[np.arange(SUBJECTS) % 2]
    rate = np.exp(0.6 * score + np.where(group == "high", 0.6, -0.4))
    ids = np.array([f"s{i}" for i in range(SUBJECTS)])
    owner = np.repeat(np.arange(SUBJECTS), rng.poisson(4.0 * rate))
    time = rng.uniform(0.0, 4.0, owner.size)
    time = time[np.lexsort((time, owner))]
    return gamfit.fit_event_history(
        pd.DataFrame({"id": ids, "entry": 0.0, "exit": 4.0}),
        pd.DataFrame({"id": ids[owner], "time": time, "mark": "event"}),
        pd.DataFrame({"id": ids, "start": 0.0, "g": score, "group": group}),
        "g + group",
    )


def _count(model: gamfit.EventHistoryModel, record: object) -> float:
    """The expected number of events in the year after the study."""
    forecast = model.population_forecast(record, start=4.0, horizons=[5.0])
    np.testing.assert_allclose(forecast["survival"], 1.0, rtol=0.0, atol=1e-12)
    return float(forecast["expected_counts"][0, 0])


def test_text_has_levels_that_a_forecast_names(model: gamfit.EventHistoryModel) -> None:
    assert model.covariate_names == ["g", "group"]
    assert model.covariate_levels == {"g": [], "group": ["high", "low"]}
    high, low = (_count(model, {"g": 0.0, "group": level}) for level in ("high", "low"))
    assert np.log(high / low) == pytest.approx(1.0, abs=0.3)
    assert np.log(_count(model, {"g": 1.0, "group": "low"}) / low) == pytest.approx(0.6, abs=0.2)
    with pytest.raises(ValueError, match="unknown level"):
        _count(model, {"g": 0.0, "group": "medium"})
    with pytest.raises(KeyError, match="group"):
        _count(model, {"g": 0.0})


def test_a_record_has_names_or_an_order_and_can_change(model: gamfit.EventHistoryModel) -> None:
    high, low = ({"g": 0.0, "group": level} for level in ("high", "low"))
    assert _count(model, [0.0, "high"]) == _count(model, high)
    halves = 0.5 * (_count(model, high) + _count(model, low))
    assert _count(model, [(4.0, high), (4.5, low)]) == pytest.approx(halves, rel=0.02)


@pytest.mark.parametrize(
    "cells",
    [[1.5, None], [1.5, np.nan], pd.Series([1, None], dtype="Int64"), ["low", None], ["low", np.nan]],
)
def test_a_missing_covariate_is_refused_and_no_level(cells) -> None:
    ids = ["a", "b"]
    with pytest.raises(gamfit.errors.DataError, match='"x" is missing or not finite in row 2'):
        gamfit.fit_event_history(
            {"id": ids, "entry": [0.0, 0.0], "exit": [4.0, 4.0]},
            [{"id": "a", "time": 1.0, "mark": "visit"}],
            {"id": ids, "start": [0.0, 0.0], "x": cells},
            "x",
        )

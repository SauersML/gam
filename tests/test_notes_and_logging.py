"""A fit says nothing on its own. It warns when the model is not the one that was asked for, keeps
its notes, and sends what the solver does to the logger ``gamfit``."""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pytest

import gamfit
from gamfit.errors import GamInferenceWarning


def _wave(n: int = 400) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    x, z = rng.uniform(0.0, 1.0, (2, n))
    return {"x": x, "z": z, "y": np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.3, n)}


def _steps(values: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1542)
    x = rng.integers(0, values, 600).astype(float)
    return {"x": x, "y": 0.5 * x + rng.normal(0.0, 0.3, 600)}


@pytest.mark.parametrize("formula", ["y ~ s(x)", "y ~ s(x, bs='cr', k=10)"])
def test_a_fit_is_quiet(capfd: Any, caplog: Any, formula: str) -> None:
    data = _wave()
    capfd.readouterr()
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING, logger="gamfit"):
        warnings.simplefilter("error")
        model = gamfit.fit(data, formula)
        # A second call would deliver what the first left in the queue.
        gamfit.fit(data, formula)
    assert tuple(capfd.readouterr()) == ("", "")
    assert [record for record in caplog.records if record.name == "gamfit"] == []
    assert not any("knots" in note or "reduced" in note for note in model.notes)
    assert formula == "y ~ s(x)" or model.notes == []


def test_the_size_chosen_for_a_tensor_product_is_a_note() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = gamfit.fit(_wave(), "y ~ te(x, z)")
    for notes in (model.notes, model.summary().notes):
        assert any("per-margin basis sizes" in note for note in notes)
    assert "Notes:" in str(model.summary())


@pytest.mark.parametrize("values", [3, 2])
def test_a_smaller_model_than_asked_for_is_a_warning(values: int) -> None:
    """Three places carry a basis of three functions, and two carry a line."""
    reason = f"from k=10 to k={values}, the number of distinct values"
    assert issubclass(GamInferenceWarning, UserWarning)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = gamfit.fit(_steps(values), "y ~ s(x, bs='cr', k=10)")
    ours = [warning for warning in caught if issubclass(warning.category, GamInferenceWarning)]
    assert any(reason in str(warning.message) for warning in ours)
    assert any(reason in note for note in model.notes)
    # The warning points at the line that asked for the fit.
    assert {warning.filename for warning in ours} == {__file__}


def test_the_log_arrives_while_the_fit_runs() -> None:
    """A fit that is stopped from outside must have delivered its log before (#3271)."""
    records: list[tuple[logging.LogRecord, bool]] = []
    returned = False

    class Arrivals(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append((record, returned))

    logger, handler = logging.getLogger("gamfit"), Arrivals()
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        gamfit.fit(_wave(), "y ~ s(x)")
        returned = True
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    assert records and records[0][1] is False
    for record, _ in records:
        assert record.levelno <= logging.DEBUG and hasattr(record, "rust_target")

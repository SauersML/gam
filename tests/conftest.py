"""Shared pytest fixtures for the Python test suite."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy import stats


def _assert_uniform(what: str, p_values: np.ndarray, level: float) -> None:
    """``p_values`` are from U(0, 1), by a Kolmogorov-Smirnov test and by the numbers below ``a``
    and above ``1 - a``. A test that rejects too seldom fails too. A true one fails each of
    these seven checks with the probability ``level``."""
    assert np.all((p_values >= 0.0) & (p_values <= 1.0)), what
    law = stats.kstest(p_values, "uniform")
    assert law.pvalue > level, f"{what}: KS D = {law.statistic:.3f}, p = {law.pvalue:.2g}"
    for a in (0.10, 0.05, 0.01):
        for side, inside in ((f"p <= {a}", p_values <= a), (f"p > {1.0 - a}", p_values > 1.0 - a)):
            count = int(np.sum(inside))
            chance = stats.binomtest(count, p_values.size, a).pvalue
            assert chance > level, f"{what}: {side} in {count} of {p_values.size}, p = {chance:.2g}"


@pytest.fixture
def assert_uniform() -> Callable[[str, np.ndarray, float], None]:
    return _assert_uniform


@pytest.fixture
def gam_program() -> str:
    """The built ``gam`` program. Without one the test fails and is not skipped."""
    target = Path(__file__).resolve().parents[1] / "target"
    places = [os.environ.get("GAM_BIN"), target / "release/gam", target / "debug/gam"]
    for place in [*places, shutil.which("gam")]:
        if place and Path(place).exists():
            return str(place)
    raise AssertionError("no `gam` program in GAM_BIN, target/ or PATH")

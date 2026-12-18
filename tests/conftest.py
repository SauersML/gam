"""Shared pytest fixtures for the Python test suite."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from importlib import import_module
from math import erf, sqrt
from pathlib import Path
from typing import Protocol, TypeVar, cast

import numpy as np
import pandas as pd
from scipy import stats

_Fixture = TypeVar("_Fixture", bound=Callable[..., object])


class _Pytest(Protocol):
    def fixture(self, fixture_function: _Fixture) -> _Fixture: ...


pytest = cast(_Pytest, import_module("pytest"))

SyntheticLargeScaleFactory = Callable[[int, int], pd.DataFrame]


def _build_synthetic_large_scale(seed: int = 0, n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    pc1 = rng.normal(0.0, 1.0, n)
    pc2 = 0.3 * pc1 + np.sqrt(1.0 - 0.3 ** 2) * rng.normal(0.0, 1.0, n)
    pc3 = rng.normal(0.0, 1.0, n)
    pc4 = rng.normal(0.0, 1.0, n)

    pgs = 0.4 * pc1 - 0.2 * pc2 + 0.15 * pc3 + rng.normal(0.0, 0.9, n)
    probs = np.array(
        [0.5 * (1.0 + erf((0.5 * z + 0.1 * p) / sqrt(2.0))) for z, p in zip(pgs, pc1)]
    )
    disease = (rng.uniform(0.0, 1.0, n) < probs).astype(np.float64)

    age_entry = rng.uniform(40.0, 70.0, n)
    lam = np.exp(-1.2 - 0.3 * pgs)
    time_to_event = rng.exponential(scale=1.0 / np.clip(lam, 1e-6, None), size=n)
    age_exit_raw = age_entry + time_to_event
    censor_age = 85.0
    age_exit = np.minimum(age_exit_raw, censor_age)
    event = (age_exit_raw < censor_age).astype(np.float64)
    eps = 0.01
    too_short = age_exit <= age_entry + eps
    age_exit = np.where(too_short, age_entry + eps, age_exit)
    event = np.where(too_short, 0.0, event)

    return pd.DataFrame(
        {
            "pc1": pc1,
            "pc2": pc2,
            "pc3": pc3,
            "pc4": pc4,
            "PGS": pgs,
            "disease": disease,
            "age_entry": age_entry,
            "age_exit": age_exit,
            "event": event,
        }
    )


@pytest.fixture
def synthetic_large_scale_factory() -> SyntheticLargeScaleFactory:
    def _factory(seed: int = 0, n: int = 200) -> pd.DataFrame:
        return _build_synthetic_large_scale(seed=seed, n=n)

    return _factory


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

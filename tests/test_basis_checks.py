"""``summary().basis_checks`` says whether a smooth has enough functions for its data.

The test is of what a finer basis would add. ``tests/smooths`` has it for a smooth of
sixteen covariates (#2774) and for the default size of ``s(x)``.
"""

import collections
import warnings
from collections.abc import Callable

import numpy as np
import pytest
from scipy import stats

import gamfit

SEED = 20260919
TESTED = "radial_enrichment"
# For counts and yes-or-no responses the law of the score is an expansion, which says itself where
# it does not hold.
NOT_KNOWN = "conditional_reference_unavailable"
# At 200 rows the finer basis has at most 25 functions, and a default smooth may have grown past it.
GROWN = "enrichment_budget_below_realized_width"


def _draw(family: str, eta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if family == "gaussian":
        return eta + rng.normal(0.0, 0.5, eta.size)
    if family == "binomial":
        return rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
    return rng.poisson(np.exp(eta)).astype(float)


def _wave(x: np.ndarray) -> np.ndarray:
    return np.sin(2.0 * np.pi * x)


def _rare(x: np.ndarray) -> np.ndarray:
    """Counts with means from 0.14 to 1, or chances from 0.12 to 0.5."""
    return _wave(x) - 1.0


# The share without a p-value was measured on other seeds: 346 of 5,000 and 286 and 433 of 2,000
# fits, and 5 of 300 Gaussian fits had grown.
@pytest.mark.parametrize(
    ("family", "truth", "draws", "not_known"),
    [
        pytest.param("gaussian", _wave, 300, 0.0, id="gaussian"),
        pytest.param("binomial", _wave, 300, 346 / 5000, id="binomial"),
        # A chi-squared law fails here, at KS p = 6.5e-6. Fewer draws do not show it.
        pytest.param("poisson", _rare, 1000, 286 / 2000, id="rare counts", marks=pytest.mark.slow),
        pytest.param("binomial", _rare, 1000, 433 / 2000, id="rare events", marks=pytest.mark.slow),
    ],
)
def test_a_basis_that_is_large_enough_has_uniform_p_values(
    family: str,
    truth: Callable[[np.ndarray], np.ndarray],
    draws: int,
    not_known: float,
    assert_uniform: Callable[[str, np.ndarray, float], None],
) -> None:
    rng = np.random.default_rng(SEED)
    p_values, reasons, refused = [], collections.Counter(), []
    for draw in range(draws):
        x = rng.uniform(0.0, 1.0, 200)
        y = _draw(family, truth(x), rng)
        try:
            (row,) = gamfit.fit({"x": x, "y": y}, "y ~ s(x)", family=family).summary().basis_checks
        except gamfit.errors.ConvergenceError as error:
            refused.append(f"draw {draw}: {error}")
            continue
        reasons[row["provenance"]] += 1
        assert (row.get("p_value") is not None) == (row["provenance"] == TESTED), row
        if row["provenance"] == TESTED:
            p_values.append(row["p_value"])
    assert set(reasons) <= {TESTED, NOT_KNOWN, GROWN}, reasons
    fits = draws - len(refused)
    assert reasons[NOT_KNOWN] <= (stats.binom.isf(1e-3, fits, not_known) if not_known else 0)
    assert reasons[GROWN] <= stats.binom.isf(1e-3, fits, 5 / 300), reasons
    assert_uniform(family, np.array(p_values), 1e-3)
    assert not refused, "\n".join(refused)


def test_a_basis_that_is_too_small_is_found_by_the_test() -> None:
    """In 500 other samples the power was 0.86."""
    rng = np.random.default_rng(SEED + 1)
    found = 0
    for _ in range(20):
        x = rng.uniform(0.0, 1.0, 2000)
        y = _draw("gaussian", np.sin(6.0 * x), rng)
        (row,) = gamfit.fit({"x": x, "y": y}, "y ~ s(x, k=4)").summary().basis_checks
        assert row["provenance"] == TESTED
        found += row["p_value"] <= 0.05
    # A test without power finds more than this once in a thousand samples.
    assert found > stats.binom.ppf(0.999, 20, 0.05)


# From 18 functions on no smooth of one covariate had a p-value, for any data.
@pytest.mark.parametrize("functions", [10, 20, 25, 30, 40])
@pytest.mark.parametrize("waves", [1.0, 15.0])
def test_a_wide_smooth_is_tested_too(functions: int, waves: float) -> None:
    for n in (1000, 4000, 8000):
        rng = np.random.default_rng(11)
        x = rng.uniform(0.0, 1.0, n)
        data = {"x": x, "y": _wave(waves * x) + 0.1 * rng.standard_normal(n)}
        (row,) = gamfit.fit(data, f"y ~ s(x, k={functions})").summary().basis_checks
        assert row["basis_dim"] == functions - 1
        assert row["provenance"] == TESTED and row["p_value"] is not None, (n, row)


def test_only_a_basis_that_is_too_small_warns() -> None:
    """The fit is certified in both cases, so without the warning nobody would look."""
    rng = np.random.default_rng(SEED)
    x = rng.uniform(0.0, 1.0, 2000)
    data = {"x": x, "y": np.sin(12.0 * np.pi * x) + rng.normal(0.0, 0.3, 2000)}
    for terms, small in (("s(x, k=6)", True), ("s(x, k=30)", False), ("x", False)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = gamfit.fit(data, f"y ~ {terms}")
        told = [
            str(warning.message)
            for warning in caught
            if issubclass(warning.category, gamfit.errors.GamInferenceWarning)
            and "basis adequacy" in str(warning.message)
        ]
        assert bool(told) == small, (terms, told)
        summary = gamfit.loads(model.dumps()).summary()
        assert summary.convergence["certified"] is True
        assert len(summary.basis_checks) == (terms != "x")
        if small:
            assert "larger basis" in told[0] and terms in told[0]
            assert "convergence certificate covers the optimizer only" in told[0]
            (row,) = summary.basis_checks
            assert row["p_value"] < 1e-3 and row["enrichment_rank"] > row["basis_dim"]
            assert 0.0 < row["edf"] <= row["basis_dim"] + 1e-6

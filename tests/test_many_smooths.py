"""Twenty smooths in one model, with more coefficients than rows too.

What a sample has to exceed is the number of directions without a penalty, which is one, the
intercept, for smooths with both of theirs. Below that, a fit is refused with the two numbers.
"""

import numpy as np
import pytest

import gamfit

TERMS = 20


def _fit(n: int, k: int, family: str = "gaussian", signal: bool = True):
    """A wave in the first covariate or nothing, and the degrees of freedom of every smooth."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 1.0, (n, TERMS))
    eta = np.sin(6.0 * x[:, 0]) * signal
    if family == "binomial":
        y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-2.0 * eta))).astype(float)
    else:
        y = eta + rng.normal(0.0, 0.3, n)
    formula = "y ~ " + " + ".join(f"s(x{j}, k={k})" for j in range(TERMS))
    data = {f"x{j}": x[:, j] for j in range(TERMS)} | {"y": y}
    summary = gamfit.fit(data, formula, family=family).summary()
    assert summary.convergence["certified"] is True, summary.convergence
    return summary, np.array([term["edf"] for term in summary.smooth_terms])


# The number of rows was once compared with a sum over the terms, which refused 40 rows.
@pytest.mark.parametrize(
    ("n", "k", "family"), [(100, 10, "gaussian"), (100, 10, "binomial"), (40, 5, "gaussian")]
)
def test_more_coefficients_than_rows_are_fitted(n: int, k: int, family: str) -> None:
    summary, edf = _fit(n, k, family)
    assert len(summary.coefficients) > n > summary.edf_total
    assert edf.shape == (TERMS,) and np.all(np.isfinite(edf))
    if n == 100:
        assert edf[0] == edf.max()


def test_noise_leaves_little_of_twenty_smooths() -> None:
    """By chance a smooth of noise keeps a few tenths of a degree of freedom, now and then one. An
    unpenalized fit would go through all of the 100 rows."""
    summary, noise = _fit(100, 10, signal=False)
    assert len(summary.coefficients) > 100 and summary.edf_total < TERMS, noise
    assert noise.max() < _fit(100, 10)[1][0], noise


@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson"])
def test_forty_strengths_are_found_with_a_certificate(family: str) -> None:
    """Most of them go to infinity, where the criterion is flat. The search once ran out of time
    on counts and on yes-or-no responses."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 1.0, (1000, TERMS))
    eta = np.sum(np.sin(2.0 * np.pi * x + np.arange(TERMS)), axis=1) / np.sqrt(TERMS)
    if family == "gaussian":
        y = eta + rng.normal(0.0, 0.5, 1000)
    elif family == "poisson":
        y = rng.poisson(np.exp(0.5 + 0.7 * eta)).astype(float)
    else:
        y = (rng.uniform(size=1000) < 1.0 / (1.0 + np.exp(-1.5 * eta))).astype(float)
    data = {f"x{j}": x[:, j] for j in range(TERMS)} | {"y": y}
    formula = "y ~ " + " + ".join(f"s(x{j})" for j in range(TERMS))
    convergence = gamfit.fit(data, formula, family=family).summary().convergence
    assert convergence["certified"] is True, convergence
    outer = convergence["outer"]
    assert outer["kind"] in {"analytic_gradient", "asymptote_rail"}
    assert outer["projected_gradient_norm"] <= outer["stationarity_bound"], outer


def test_as_many_free_directions_as_rows_are_refused_with_both_numbers() -> None:
    """With one penalty each, twelve smooths leave twelve lines free beside the intercept."""
    rng = np.random.default_rng(3)
    data = {f"x{j}": rng.uniform(size=13) for j in range(12)} | {"y": rng.normal(size=13)}
    formula = "y ~ " + " + ".join(f"s(x{j}, double_penalty=false)" for j in range(12))
    numbers = "13 positive-weight rows.*13 unpenalized coefficient directions"
    with pytest.raises(gamfit.errors.DataError, match=numbers) as refusal:
        gamfit.fit(data, formula)
    assert refusal.value.variant == "EstimationError::PrefitUnpenalizedSpaceExceedsObservations"
    longer = {name: np.append(column, rng.uniform()) for name, column in data.items()}
    assert gamfit.fit(longer, formula).summary().convergence["certified"] is True


def test_four_rows_are_enough_for_a_smooth_309() -> None:
    model = gamfit.fit({"x": [0.1, 0.4, 0.6, 0.9], "y": [0.2, 1.1, 0.8, 0.3]}, "y ~ s(x)")
    assert model.summary().convergence["certified"] is True

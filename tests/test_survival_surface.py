"""A predicted survival surface is the fitted law at any time that is asked for.

``predict`` evaluates the law on a grid and ``survival_at`` reads the grid. The grid once ended at
the time in the predicted row: later times had survival 0 (#896), and a row with a very late time
made the grid coarse (#1717). At time 0 the baseline has no logarithm: prediction once failed there
(#1024), or somebody had already failed (#1161).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pytest

import gamfit

SHAPE = 1.3


def sample(rng: np.random.Generator, x: NDArray[np.float64], slope: float) -> NDArray[np.float64]:
    """Weibull times with the scale exp(0.5 + slope x)."""
    return np.exp(0.5 + slope * x) * rng.weibull(SHAPE, x.size)


@pytest.mark.parametrize(
    "options",
    [
        {"survival_likelihood": "transformation"},
        # With a baseline that is not linear, no start of the search was once accepted (#392).
        {"survival_likelihood": "transformation", "baseline_target": "weibull"},
        {"survival_likelihood": "transformation", "baseline_target": "gompertz"},
        {"survival_likelihood": "transformation", "baseline_target": "gompertz-makeham"},
        {"survival_likelihood": "weibull"},
        {"survival_likelihood": "location-scale"},
        {"family": "royston-parmar"},
    ],
    ids=lambda options: "-".join(options.values()),
)
def test_a_surface_does_not_depend_on_the_time_in_the_row(options: dict[str, str]) -> None:
    rng = np.random.default_rng(896)
    x = rng.uniform(0.0, 1.0, 1000)
    failure, censoring = sample(rng, x, 1.0), rng.exponential(6.0, x.size)
    data = {"time": np.minimum(failure, censoring), "event": 1.0 * (failure <= censoring), "x": x}
    model = gamfit.fit(data, "Surv(time, event) ~ x", **options)

    asked = np.array([0.2, 0.8])
    times = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    early, late = (
        model.predict({"time": [end, end], "event": [1.0, 1.0], "x": asked}) for end in (0.1, 120.0)
    )
    survival = np.asarray(early.survival_at(times))
    np.testing.assert_allclose(survival, late.survival_at(times), rtol=0, atol=1e-3)
    truth = np.exp(-((times / np.exp(0.5 + asked[:, None])) ** SHAPE))
    np.testing.assert_allclose(survival, truth, rtol=0, atol=0.1)
    assert np.all(np.diff(survival, axis=1) < 0.0)
    assert np.all(survival[:, 0] == 1.0)
    assert np.all(np.asarray(early.cumulative_hazard_at([0.0])) == 0.0)

    # Behind the last time the survival was once 0 and the cumulative hazard finite (#1595).
    end = np.asarray(early.times)[-1]
    survival, last = (np.asarray(early.survival_at(at)) for at in (end + [1e-3, 5.0, 20.0], end))
    np.testing.assert_allclose(survival, np.repeat(last, 3, axis=1), rtol=0, atol=1e-4)
    cumulative = np.asarray(early.cumulative_hazard_at(end + [1e-3, 5.0, 20.0]))
    np.testing.assert_allclose(survival, np.exp(-cumulative), rtol=0, atol=1e-4)
    assert np.all(survival > 0.0)


@pytest.mark.parametrize("likelihood", ["transformation", "weibull", "location-scale"])
def test_years_and_days_give_the_same_survival(likelihood: str) -> None:
    rng = np.random.default_rng(365)
    x = rng.uniform(0.0, 1.0, 400)
    failure, censoring = sample(rng, x, 1.0), rng.exponential(6.0, x.size)
    time, event = np.minimum(failure, censoring), 1.0 * (failure <= censoring)
    surfaces = []
    for unit in (1.0, 365.25):
        data = {"time": unit * time, "event": event, "x": x}
        model = gamfit.fit(data, "Surv(time, event) ~ x", survival_likelihood=likelihood)
        rows = {"time": [unit, unit], "event": [1.0, 1.0], "x": [0.2, 0.8]}
        at = unit * np.array([0.25, 0.5, 1.0, 2.0, 4.0])
        surfaces.append(np.asarray(model.predict(rows).survival_at(at)))
    np.testing.assert_allclose(surfaces[1], surfaces[0], rtol=0, atol=1e-3)


def test_a_model_does_not_grow_with_the_number_of_lives() -> None:
    """It once had a coefficient for every row (#385)."""
    rng = np.random.default_rng(385)
    x = rng.uniform(0.0, 1.0, 1500)
    data = {"time": sample(rng, x, 1.0), "event": np.ones(1500), "x": x}
    few, many = (
        gamfit.fit({name: values[:n] for name, values in data.items()}, "Surv(time, event) ~ x")
        for n in (300, 1500)
    )
    assert len(few.coefficients) == len(many.coefficients) < 64


@pytest.mark.parametrize("likelihood", ["weibull", "transformation"])
def test_nobody_has_failed_at_time_zero_from_any_cause(likelihood: str, tmp_path: Path) -> None:
    rng = np.random.default_rng(1161)
    x = rng.uniform(0.0, 1.0, 600)
    times = np.stack([rng.exponential(12.0, x.size), sample(rng, x, 1.0), sample(rng, x, -1.0)])
    data = {"time": times.min(axis=0), "event": 1.0 * times.argmin(axis=0), "x": x}
    model = gamfit.fit(data, "Surv(time, event) ~ x", survival_likelihood=likelihood)
    rows = {"time": [5.0, 5.0], "event": [1.0, 1.0], "x": [0.2, 0.8]}
    result = model.predict(rows)
    assert isinstance(result, gamfit.results.CompetingRisksPrediction)
    assert result.endpoint_names == ("cause_1", "cause_2") and result.covariance_source is None
    assert np.asarray(result.times)[0] == 0.0
    assert np.all(np.asarray(result.overall_survival)[:, 0] == 1.0)
    for name in ("cif", "hazard", "cumulative_hazard"):
        assert np.all(np.asarray(getattr(result, name))[:, 0] == 0.0), name
    # The rows of the first cause and then those of the second. By the end these shares have
    # failed: 0.37, 0.11, 0.63 and 0.89.
    assert np.argsort(np.asarray(result.cif)[:, -1]).tolist() == [1, 0, 2, 3]

    # The mean time without a failure comes with the time at which it stops to count.
    mean = result.columns["rmst_overall"]
    assert result.rmst_tau == result.times[-1] and np.all((0.0 < mean) & (mean < result.rmst_tau))

    # Intervals take the covariance that is corrected for the smoothing parameters (#2346), and
    # each surface has its own, the share that failed from a cause too (#3560).
    banded = model.predict(rows, interval=0.9)
    assert banded.covariance_source == "smoothing-corrected"
    for name in ("cif", "hazard", "survival", "cumulative_hazard", "overall_survival"):
        curve, error, lower, upper = (
            np.asarray(getattr(banded, name + part)) for part in ("", "_se", "_lower", "_upper")
        )
        assert np.all((lower <= curve) & (curve <= upper)), name
        assert np.all(error >= 0.0) and np.any(error > 0.0), name
    assert np.all(np.asarray(banded.cif_se)[:, 1:] > 0.0)
    for name in ("cif", "overall_survival"):
        np.testing.assert_allclose(getattr(banded, name), getattr(result, name))

    # New lives end with one of the causes or are censored. A saved model draws the same ones.
    lives = np.asarray(model.sample_replicates(rows, 41, seed=2300))
    assert lives.shape == (41, 2) and set(np.unique(lives)) <= {0.0, 1.0, 2.0}
    model.save(tmp_path / "causes.gam")
    saved = gamfit.load(tmp_path / "causes.gam")
    np.testing.assert_array_equal(saved.sample_replicates(rows, 41, seed=2300), lives)


def test_a_latent_score_does_not_move_the_blocks_of_the_terms() -> None:
    rng = np.random.default_rng(7)
    x, w, score = rng.standard_normal((3, 180))
    failure, censoring = sample(rng, x + score, 0.3), rng.exponential(6.0, x.size)
    exit_time, event = np.minimum(failure, censoring), 1.0 * (failure <= censoring)
    data = {"entry": np.zeros(180), "exit": exit_time, "event": event}
    model = gamfit.fit(
        data | {"x": x, "w": w, "score": score},
        "Surv(entry, exit, event) ~ x + w",
        survival_likelihood="marginal-slope",
        z_column="score",
        slope_formula="w",
    )
    blocks = {block.name: (block.kind, block.start, block.end) for block in model.term_blocks}
    names = [row["name"] for row in model.summary().coefficients]
    kinds = {"Intercept": "intercept", "x": "linear", "w": "linear"}
    start = names.index("Intercept")  # behind the coefficients of time
    assert names[start : start + 3] == list(kinds)
    assert {name: blocks[name] for name in kinds} == {
        name: (kind, start + place, start + place + 1) for place, (name, kind) in enumerate(kinds.items())
    }

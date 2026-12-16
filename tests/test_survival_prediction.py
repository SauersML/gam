"""The curves of a survival prediction: at any time, in tiles, as CSV, as an interval."""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest

import gamfit
from gamfit.results import SurvivalPrediction


def _prediction(grid, cumulative, **fields) -> SurvivalPrediction:
    cumulative = np.asarray(cumulative, dtype=float)
    return SurvivalPrediction(
        model_class="survival",
        times=np.asarray(grid, dtype=float),
        hazard=np.ones_like(cumulative),
        survival=np.exp(-cumulative),
        cumulative_hazard=cumulative,
        linear_predictor=np.zeros(len(cumulative)),
        columns={},
        **fields,
    )


def _constant_hazard(rates, grid, **fields) -> SurvivalPrediction:
    return _prediction(grid, np.outer(rates, grid), **fields)


@pytest.fixture(scope="module")
def weibull_fit() -> tuple[gamfit.Model, pd.DataFrame]:
    rng = np.random.default_rng(42)
    age = rng.uniform(40.0, 75.0, 400)
    event_time = 20.0 * rng.weibull(1.5, 400) * np.exp(-0.03 * (age - 55.0))
    censored = rng.uniform(5.0, 40.0, 400)
    data = pd.DataFrame(
        {
            "entry": 0.0,
            "exit": np.minimum(event_time, censored),
            "event": (event_time <= censored).astype(int),
            "age": age,
            "who": [f"p{row}" for row in range(400)],
        }
    )
    model = gamfit.fit(data, "Surv(entry, exit, event) ~ age", survival_likelihood="weibull")
    return model, data


@pytest.fixture
def weibull(weibull_fit) -> tuple[gamfit.Model, pd.DataFrame]:
    model, data = weibull_fit
    return model, data.head(4)


def test_the_posterior_of_a_survival_model_reads_its_events(weibull_fit) -> None:
    model, data = weibull_fit
    draws = model.sample(data, samples=100, seed=1)
    assert draws.samples.shape[1] == len(model.coefficients)
    assert np.all(np.abs(draws.mean - model.coefficients) < 5.0 * draws.std)
    with pytest.raises(gamfit.errors.SchemaMismatchError, match="'event'"):
        model.sample(data.drop(columns="event"))


def test_every_real_time_has_a_value() -> None:
    curve = _prediction([1.0, 2.0], [[-np.log(0.8), -np.log(0.5)]])
    times = [-5.0, 0.0, 1.0, 1.5, 2.0, 100.0, np.inf]
    np.testing.assert_allclose(
        curve.survival_at(times), [[1.0, 1.0, 0.8, 0.65, 0.5, 0.5, 0.0]]
    )
    cumulative = curve.cumulative_hazard_at(times)[0]
    np.testing.assert_allclose(cumulative[[0, 1, 5]], [0.0, 0.0, -np.log(0.5)])
    assert cumulative[-1] == np.inf
    np.testing.assert_array_equal(curve.survival_at(1.5), curve.survival_at((1.5,)))
    for refused in ([np.nan], []):
        with pytest.raises(ValueError, match="NaN|at least one time"):
            curve.survival_at(refused)


def test_tiles_and_csv_hold_the_same_numbers(tmp_path) -> None:
    curves = _constant_hazard(
        [0.1, 0.2, 0.3],
        [0.0, 5.0, 10.0],
        id_column="who",
        row_ids=['plain', 'with, comma', 'with "quote"'],
    )
    times = np.linspace(0.0, 12.0, 7)
    for kind in ("survival", "hazard", "cumulative_hazard"):
        dense = getattr(curves, f"{kind}_at")(times)
        tiled = np.full_like(dense, np.nan)
        for rows, columns, block in getattr(curves, f"{kind}_at_chunks")(
            times, people_chunk=2, time_grid_chunk=3
        ):
            assert block.shape[0] <= 2 and block.shape[1] <= 3
            tiled[rows, columns] = block
        np.testing.assert_array_equal(tiled, dense)

    curves.write_survival_at_csv(tmp_path / "curves.csv", times)
    with open(tmp_path / "curves.csv", newline="") as handle:
        header, *lines = csv.reader(handle)
    assert header == ["row", "who", "time", "survival"]
    assert [line[1] for line in lines] == np.repeat(curves.row_ids, len(times)).tolist()
    written = np.array([[float(line[2]), float(line[3])] for line in lines])
    np.testing.assert_array_equal(written[:, 0], np.tile(times, 3))
    np.testing.assert_array_equal(written[:, 1], curves.survival_at(times).ravel())


def test_competing_risks_match_the_constant_hazard_closed_form() -> None:
    times = np.array([0.0, 2.0, 5.0, 10.0])
    disease, death = np.array([0.12, 0.06]), np.array([0.05, 0.02])
    result = gamfit.competing_risks_cif(
        {"disease": _constant_hazard(disease, times), "death": _constant_hazard(death, times)},
        times=times.tolist(),
    )
    assert result.endpoint_names == ("disease", "death")
    total = (disease + death)[:, None]
    failed = 1.0 - np.exp(-total * times)
    np.testing.assert_allclose(result.overall_survival, 1.0 - failed, atol=1e-12)
    for cif, rate in zip(result.cif, (disease, death)):
        np.testing.assert_allclose(cif, rate[:, None] / total * failed, atol=1e-12)


def test_competing_risks_refuse_endpoints_that_do_not_fit_together() -> None:
    one, two = _constant_hazard([0.1], [0.0, 1.0]), _constant_hazard([0.1, 0.2], [0.0, 1.0])
    cif = gamfit.competing_risks_cif
    for times in ([0.0, 1.0, 1.0], [-1.0, 1.0]):
        with pytest.raises(ValueError, match="time grid"):
            cif([one], times=times)
    with pytest.raises(ValueError, match=r"same \(n_rows, n_times\) shape"):
        cif([one, two], times=[0.0, 1.0])
    with pytest.raises(ValueError, match="endpoint_names must match"):
        cif([one, one], times=[0.0, 1.0], endpoint_names=["a"])
    with pytest.raises(ValueError, match="endpoint_names must be unique"):
        cif([one, one], times=[0.0, 1.0], endpoint_names=["a", "a"])
    with pytest.raises(TypeError, match="SurvivalPrediction"):
        cif([object()], times=[0.0, 1.0])


def test_concordance_scores_the_risk_order() -> None:
    curves = _constant_hazard([0.03, 0.015, 0.005], [10.0, 20.0, 30.0])
    events = [1.0, 1.0, 1.0]
    assert curves.concordance([5.0, 15.0, 25.0], events) == 1.0
    assert curves.concordance([25.0, 15.0, 5.0], events) == 0.0
    assert curves.concordance([5.0, 15.0, 25.0], events, risk_score=np.ones(3)) == 0.5
    assert np.isnan(curves.concordance([5.0, 15.0, 25.0], np.zeros(3)))


def test_an_interval_request_returns_the_posterior_interval(weibull, tmp_path) -> None:
    model, rows = weibull
    point = model.predict(rows)
    assert point.survival_lower is None and point.survival_interval_at([5.0]) is None
    assert point.survival_se_at([5.0]) is None

    banded = model.predict(rows, interval=0.9, id_column="who")
    np.testing.assert_allclose(banded.survival, point.survival)
    assert np.all(banded.survival_lower <= banded.survival)
    assert np.all(banded.survival <= banded.survival_upper)
    assert np.all((banded.survival_lower >= 0.0) & (banded.survival_upper <= 1.0))
    wider = model.predict(rows, interval=0.99)
    assert np.all(wider.survival_lower <= banded.survival_lower)
    assert np.all(wider.survival_upper >= banded.survival_upper)

    middle = banded.times[len(banded.times) // 2]
    lower, upper = banded.survival_interval_at(middle)
    assert np.all(lower < upper) and lower.shape == (len(rows), 1)

    banded.write_survival_at_csv(tmp_path / "fit.csv", middle)
    table = pd.read_csv(tmp_path / "fit.csv")
    assert table["who"].tolist() == rows["who"].tolist()
    np.testing.assert_allclose(table["survival"], banded.survival_at(middle)[:, 0])

"""The curves of a survival prediction: at any time and as an interval."""

from __future__ import annotations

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


def test_the_restricted_mean_names_the_time_at_which_it_stops(weibull) -> None:
    model, rows = weibull
    result = model.predict(rows)
    survival, mean = np.asarray(result.survival)[:, -1], result.columns["rmst"]
    np.testing.assert_array_equal(result.columns["survival_prob"], survival)
    np.testing.assert_allclose(result.columns["failure_prob"], 1.0 - survival)
    assert result.rmst_tau == result.times[-1] and np.all((0.0 < mean) & (mean < result.rmst_tau))


def test_a_weibull_fit_has_no_wiggle_of_time(weibull_fit) -> None:
    """The term was first an error of the search and then without any effect (#369)."""
    formula = "Surv(entry, exit, event) ~ age + timewiggle(internal_knots=4)"
    with pytest.raises(gamfit.errors.GamfitError, match=r"timewiggle\(\.\.\.\) is not defined for"):
        gamfit.fit(weibull_fit[1], formula, survival_likelihood="weibull")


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
        with pytest.raises(gamfit.errors.DataError, match="time grid"):
            cif({"a": one}, times=times)
    with pytest.raises(gamfit.errors.DataError, match="same rows and times"):
        cif({"a": one, "b": two}, times=[0.0, 1.0])
    with pytest.raises(gamfit.errors.DataError, match="at least one endpoint"):
        cif({}, times=[0.0, 1.0])
    with pytest.raises(TypeError, match="SurvivalPrediction"):
        cif({"a": object()}, times=[0.0, 1.0])


def test_concordance_scores_the_risk_order() -> None:
    curves = _constant_hazard([0.03, 0.015, 0.005], [10.0, 20.0, 30.0])
    events = [1.0, 1.0, 1.0]
    assert curves.concordance([5.0, 15.0, 25.0], events) == 1.0
    assert curves.concordance([25.0, 15.0, 5.0], events) == 0.0
    assert curves.concordance([5.0, 15.0, 25.0], events, risk_score=np.ones(3)) == 0.5
    early = curves.cumulative_hazard_at(10.0)
    assert curves.concordance([5.0, 15.0, 25.0], events, risk_score=early) == 1.0
    assert np.isnan(curves.concordance([5.0, 15.0, 25.0], np.zeros(3)))


def test_metrics_score_the_probabilities_as_well(weibull_fit) -> None:
    model, rows = weibull_fit
    curves = model.predict(rows)
    scores = curves.metrics(rows["exit"], rows["event"])
    assert scores["concordance"] == curves.concordance(rows["exit"], rows["event"])
    assert 0.0 < scores["brier_skill"] < 1.0

    # Without a censored row the Brier score is a mean square, here on the times of the score.
    curves = _constant_hazard([0.03, 0.09, 0.05, 0.2], [2.0, 5.0, 9.0])
    time = np.array([8.0, 3.0, 5.0, 2.0])
    grid = np.unique([0.0, *np.quantile(time, np.arange(1, 25) / 25), time.max()])
    alive = time[:, None] > grid

    def brier(survival: np.ndarray) -> float:
        squares = np.mean((survival - alive) ** 2, axis=0)
        return float(np.sum(np.diff(grid) * (squares[1:] + squares[:-1]) / 2.0) / grid[-1])

    scores = curves.metrics(time, [1, 1, 1, 1])
    assert scores["brier"] == pytest.approx(brier(curves.survival_at(grid)), rel=1e-12)
    without_covariates = brier(np.mean(alive, axis=0))
    assert scores["brier_skill"] == pytest.approx(1.0 - scores["brier"] / without_covariates)
    # A better guess of who dies first has the smaller scores.
    worse = _constant_hazard([0.2, 0.05, 0.09, 0.03], [2.0, 5.0, 9.0]).metrics(time, np.ones(4))
    assert worse["brier"] > scores["brier"] and worse["logloss"] > scores["logloss"]


@pytest.mark.parametrize("score", ["concordance", "metrics"])
def test_a_score_refuses_outcomes_it_would_misread(score) -> None:
    score = getattr(_constant_hazard([0.03, 0.015], [10.0, 20.0]), score)
    # The common coding 1 for censored and 2 for dead would make an event of every row.
    with pytest.raises(gamfit.errors.DataError, match="row 1 has 2"):
        score([5.0, 15.0], [1, 2])
    with pytest.raises(gamfit.errors.DataError, match="finite and positive, but row 0 has 0"):
        score([0.0, 15.0], [1, 0])
    with pytest.raises(gamfit.errors.DataError, match="finite and positive, but row 0 has NaN"):
        score([np.nan, 15.0], [1, 0])
    with pytest.raises(gamfit.errors.DataError, match="2 rows are predicted"):
        score([5.0], [1])


def test_diagnose_refuses_a_model_without_one_response_column(weibull) -> None:
    model, rows = weibull
    assert model.response_name is None
    with pytest.raises(ValueError, match="no single response column"):
        model.diagnose(rows)


def test_an_interval_request_returns_the_posterior_interval(weibull) -> None:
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
    assert list(banded.row_ids) == rows["who"].tolist()

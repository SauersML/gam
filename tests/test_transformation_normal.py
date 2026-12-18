"""A model of the whole law of a response: a transformation of it that is standard normal.

The transformed value of a raw score can take the place of the score in another model, by a recipe
that is fitted in folds or as a model that is fitted already.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import gamfit


def _reads_back(
    model: Any, path: Path, rows: pd.DataFrame, values: Callable[[Any, pd.DataFrame], np.ndarray]
) -> np.ndarray:
    """What the model says of the rows. Saved and loaded it says the same, also of the rows in
    another order and of one row alone."""
    model.save(path)
    again = gamfit.load(path)
    said = values(model, rows)
    for order in (slice(None), slice(None, None, -1), [3]):
        np.testing.assert_allclose(
            values(again, rows.iloc[order]), said[order], rtol=1e-8, atol=1e-10
        )
    return said


@pytest.fixture(scope="module")
def people() -> pd.DataFrame:
    """The part ``z`` of the raw score that ``x`` does not explain raises both risks."""
    rng = np.random.default_rng(714)
    x, z = rng.uniform(-1.0, 1.0, 160), rng.normal(size=160)
    life, followed = rng.exponential(np.exp(-0.4 * z)), rng.uniform(0.5, 2.0, 160)
    return pd.DataFrame(
        {
            "raw": 2.0 + 0.4 * x + z,
            "x": x,
            "z": z,
            "ill": (rng.normal(size=160) < -0.2 + 0.3 * x + 0.5 * z).astype(int),
            "person": np.arange(160),
            "entry": 0.0,
            "exit": np.minimum(life, followed),
            "event": (life <= followed).astype(int),
            "unused": pd.Timestamp("2020-01-01"),
        }
    )


@pytest.fixture(scope="module")
def transform(people: pd.DataFrame) -> gamfit.Model:
    config = {"transformation_normal_config": {"response_num_internal_knots": 2}}
    return gamfit.fit(people, "raw ~ x", family="transformation-normal", config=config)


def test_the_prediction_is_the_mean_of_the_response_given_the_covariates_1612() -> None:
    """It was once the score of the response in the row, which had to be there."""
    rng = np.random.default_rng(1612)
    x, z = rng.uniform(-1.0, 1.0, (2, 400))
    data = pd.DataFrame({"x": x, "z": z, "y": 2.0 + x - 0.5 * z + 0.5 * rng.normal(size=400)})
    model = gamfit.fit(data, "y ~ x + z", family="transformation-normal")
    new = data[["x", "z"]].head(50)
    assert model.check(new).ok
    mean = np.asarray(model.predict(new))
    np.testing.assert_allclose(mean, 2.0 + new["x"] - 0.5 * new["z"], rtol=0.0, atol=0.25)
    score = np.asarray(model.transformation_score(data))
    assert abs(score.mean()) < 0.1 and abs(score.std() - 1.0) < 0.1

    band = model.predict(new, interval=0.95, observation_interval=True, return_type="dict")
    np.testing.assert_array_equal(band["mean"], mean)
    low, high = (np.asarray(band[f"observation_{end}"]) for end in ("lower", "upper"))
    assert np.all((low < mean) & (mean < high))
    # Two standard deviations of 0.5 to each side.
    np.testing.assert_allclose(high - low, 1.96, rtol=0.25)
    # What the model gives is a law of the response, not an error of its mean.
    assert "std_error" not in band and "mean_lower" not in band


def test_a_score_in_units_of_a_hundred_thousandth_is_transformed(tmp_path: Path) -> None:
    rng = np.random.default_rng(8016)
    data = pd.DataFrame({f"PC{i}": rng.normal(size=240) for i in range(1, 7)})
    data["PGS"] = 1e-5 * (0.2 * data.PC1 + rng.normal(size=240))
    data["age0"] = rng.uniform(40, 70, 240)
    data["sex"] = rng.integers(0, 2, 240)
    model = gamfit.fit(
        data,
        "PGS ~ s(age0, k=5) + sex + "
        "duchon(PC1, PC2, PC3, PC4, PC5, PC6, centers=8, scale_dims=true)",
        family="transformation-normal",
        config={"transformation_normal_config": {"response_num_internal_knots": 2}},
    )
    # One person with nine raw scores.
    rows = data.iloc[[0] * 9].copy()
    rows["PGS"] = np.linspace(data.PGS.quantile(0.05), data.PGS.quantile(0.95), 9)
    score = _reads_back(
        model, tmp_path / "score.gam", rows, lambda m, r: np.asarray(m.transformation_score(r))
    )
    assert np.all(np.diff(score) > 0.0)


def test_a_score_enters_a_model_of_yes_or_no(
    people: pd.DataFrame, transform: gamfit.Model, tmp_path: Path
) -> None:
    recipe = gamfit.CtnStage1(
        "raw", "x", group_column="person", folds=2, response_num_internal_knots=2
    )
    rows = people[["raw", "x"]]
    for stage in (recipe, transform):
        options = {
            "family": "bernoulli-marginal-slope",
            "slope_formula": "1",
            "transformation_normal_stage1": stage,
        }
        gamfit.validate_formula(people, "ill ~ x", **options)
        model = gamfit.fit(people, "ill ~ x", **options)
        risk = _reads_back(
            model, tmp_path / "risk.gam", rows, lambda m, r: np.asarray(m.predict(r))
        )
        assert np.all((0.0 <= risk) & (risk <= 1.0))
        assert np.corrcoef(risk, 0.3 * people["x"] + 0.5 * people["z"])[0, 1] > 0.8
    # The last model took the fitted transformation as it is.
    taken, fitted = (m.transformation_score(rows) for m in (model, transform))
    np.testing.assert_allclose(taken, fitted, rtol=1e-8, atol=1e-10)


def test_a_score_enters_a_model_of_survival(
    people: pd.DataFrame, transform: gamfit.Model, tmp_path: Path
) -> None:
    model = gamfit.fit(
        people,
        "Surv(entry, exit, event) ~ x",
        survival_likelihood="marginal-slope",
        slope_formula="1",
        transformation_normal_stage1=transform,
        config={"time_num_internal_knots": 2},
    )
    rows = people[["raw", "x"]].assign(entry=0.0, exit=2.0, event=0)
    times = [0.1, 0.5, 1.0, 2.0]
    alive = _reads_back(
        model,
        tmp_path / "survival.gam",
        rows,
        lambda m, r: np.asarray(m.predict(r).survival_at(times)),
    )
    assert np.all((0.0 <= alive) & (alive <= 1.0))
    assert np.all(np.diff(alive, axis=1) <= 1e-10)
    assert np.corrcoef(alive[:, 2], people["z"])[0, 1] < -0.8


def test_what_the_model_cannot_say_is_refused(
    people: pd.DataFrame, transform: gamfit.Model
) -> None:
    with pytest.raises(gamfit.errors.GamfitError, match="every basis function of the response"):
        transform.term_blocks
    # A fit whose posterior has no moments is saved without them, and a score is a posterior mean.
    document = json.loads(transform.dumps())
    fit = document["model"]["fit_result"]
    posterior = fit["geometry"]["constrained_posterior"]
    assert posterior["moment_status"] == "Available"
    posterior["moment_status"] = {
        "Declined": {
            "ambient_precision_failure": "none here",
            "properness": {"CertificationFailed": {"reason": "none here"}},
            "active_rows": [],
        }
    }
    posterior["unconstrained_center"] = posterior["correction"] = None
    fit["covariance_conditional"] = fit["covariance_corrected"] = None
    without = gamfit.loads(json.dumps(document).encode())
    with pytest.raises(gamfit.errors.GamfitError, match="posterior-mean"):
        without.transformation_score(people)

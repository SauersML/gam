"""Multinomial models: the labels of the classes, the summary, and a saved model."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

import gamfit
from gamfit import MultinomialModel


def _sample(odds) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Two covariates, and classes with these log odds against the first."""
    rng = np.random.default_rng(1319)
    x, z = rng.uniform(-3.0, 3.0, (2, 700))
    weights = np.exp(np.stack(np.broadcast_arrays(0.0 * x, *odds(x, z)), axis=1))
    shares = np.cumsum(weights / weights.sum(axis=1, keepdims=True), axis=1)
    return {"x": x, "z": z}, (rng.uniform(size=(700, 1)) > shares).sum(axis=1)


@pytest.fixture(scope="module")
def three() -> tuple[pd.DataFrame, np.ndarray, MultinomialModel]:
    covariates, classes = _sample(lambda x, z: (x, 0.5 - 0.8 * x))
    frame = pd.DataFrame({**covariates, "y": classes.astype(str)})
    return frame, classes, gamfit.fit(frame, "y ~ s(x)", family="multinomial")


# Labels that look like numbers were once refused, in a data frame (#1319) and in a dict (#1469).
# The classes had the order in which the rows named them first.
def test_the_classes_are_the_sorted_labels(three) -> None:
    frame, classes, model = three
    assert list(model.classes_) == ["0", "1", "2"]
    fitted = np.asarray(model.predict(frame), dtype=float)
    assert fitted.shape == (700, 3) and fitted.min() >= 0.0
    np.testing.assert_allclose(fitted.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(fitted.mean(axis=0), np.bincount(classes) / 700, atol=0.05)

    names = np.array(["alpha", "beta", "gamma"])
    words = {"x": frame["x"].tolist(), "y": names[classes].tolist()}
    numbers = {"x": frame["x"].tolist(), "y": frame["y"].tolist()}
    whole = frame.assign(y=classes)
    shuffled = frame.sample(frac=1.0, random_state=123)
    cases = (
        (words, names, 1e-9),
        (numbers, "012", 1e-9),
        (whole, "012", 1e-9),
        (shuffled, "012", 1e-3),
    )
    for data, labels, gap in cases:
        other = gamfit.fit(data, "y ~ s(x)", family="multinomial")
        assert list(other.classes_) == list(labels)
        np.testing.assert_allclose(np.asarray(other.predict(frame[["x"]])), fitted, atol=gap)


def test_every_class_has_a_band_and_every_smooth_a_p_value(three) -> None:
    """This family once had neither, and no draws of new responses (#1101)."""
    frame, _, model = three
    band = model.predict(frame, interval=0.95)
    lower, mean, upper = (
        np.asarray(getattr(band, name)) for name in ("mean_lower", "mean", "mean_upper")
    )
    assert lower.shape == mean.shape == upper.shape == (700, 3)
    assert np.all((0.0 <= lower) & (lower < mean) & (mean < upper) & (upper <= 1.0))
    np.testing.assert_allclose(mean.sum(axis=1), 1.0, atol=1e-9)
    assert np.all(np.asarray(band.std_error) > 0.0) and band.declined == [None] * 700
    assert (band.classes, band.level) == (model.classes_, 0.95)
    assert band.covariance_source == "smoothing-corrected"

    # A row for each class but the last, the reference, and one for the smooth in all of them.
    rows = model.smooth_significance()
    assert [(row["contrast"], row["class"]) for row in rows] == [
        ("class", "0"),
        ("class", "1"),
        ("joint", None),
    ]
    for row in rows:
        assert row["p_value_unavailable"] is None and row["p_value"] < 1e-6, row
        assert row["statistic"] > 0.0 and row["ref_df"] > 0.0
    assert "smooth terms" in model.summary()


def test_new_classes_come_as_often_as_predicted(three) -> None:
    _, _, model = three
    at = pd.DataFrame({"x": np.linspace(-2.5, 2.5, 6)})
    drawn = model.sample_replicates(at, n_draws=4000, seed=7)
    assert drawn.shape == (4000, 6)
    np.testing.assert_array_equal(drawn, model.sample_replicates(at, n_draws=4000, seed=7))
    assert not np.array_equal(drawn, model.sample_replicates(at, n_draws=4000, seed=8))
    shares = np.stack([np.mean(drawn == label, axis=0) for label in model.classes_], axis=1)
    # Five standard errors of a share of one half.
    np.testing.assert_allclose(shares, np.asarray(model.predict(at)), atol=0.04)


def test_a_measurement_is_no_class(three) -> None:
    frame = three[0].assign(y=np.linspace(0.0, 1.0, 700))
    with pytest.raises(gamfit.errors.GamfitError, match="a measurement and not a class"):
        gamfit.fit(frame, "y ~ x", family="multinomial")


# A multinomial model once had no `save` and no `dumps`, and `loads` built another kind (#2078).
def test_a_saved_model_predicts_the_same(three, tmp_path: Path) -> None:
    frame, _, model = three
    model.save(tmp_path / "model.gam")
    for read in (gamfit.load(tmp_path / "model.gam"), gamfit.loads(model.dumps())):
        assert type(read) is MultinomialModel
        assert (read.classes_, read.training_table_kind) == (model.classes_, "pandas")
        np.testing.assert_allclose(read.predict(frame), model.predict(frame), atol=1e-12)


# A smooth has two smoothing parameters for each class, one for its null space. The summary once
# expected one and failed (#1544). It took the coefficients of a class from the wrong places.
def test_the_summary_shows_all_smoothing_parameters_and_the_norm_of_each_class() -> None:
    covariates, classes = _sample(
        lambda x, z: (1.2 * np.sin(x) - 0.5 * z, 0.7 * x + 0.9 * np.cos(z), 0.4 * z - 0.6 * x)
    )
    frame = pd.DataFrame({**covariates, "y": np.array(list("ABCD"))[classes]})
    model = gamfit.fit(frame, "y ~ s(x) + s(z)", family="multinomial")
    summary = model.summary()
    assert str(model) == summary
    for part in ("MultinomialModel formula", "s(x)", "s(z)", "null space"):
        assert part in summary, summary
    shown = [len(line.split(", ")) for line in re.findall(r"λ = \[(.*)\]", summary)]
    saved = json.loads(model.dumps())["model"]
    assert shown == list(saved["lambdas_per_block"]) and shown == [4, 4, 4], shown

    coefficients = np.reshape(saved["coefficients_flat"], (-1, 3))
    norms = np.linalg.norm(coefficients, axis=0)
    wrong = np.linalg.norm(coefficients.reshape(3, -1), axis=1)
    assert np.abs(norms - wrong).max() > 0.01 * norms.max(), "the two orders look alike"
    printed = [float(value) for value in re.findall(r"‖β_a‖₂ = ([-+0-9.eE]+)", summary)]
    np.testing.assert_allclose(printed, norms, rtol=5e-4)

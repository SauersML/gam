"""Responses that are classes: labels in ``fit``, and ``GAMClassifier`` with two or more of them."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle

import gamfit
from gamfit.sklearn import GAMClassifier


def _shares(eta: np.ndarray) -> np.ndarray:
    weights = np.exp(eta)
    return weights / weights.sum(axis=1, keepdims=True)


def _draw(rng: np.random.Generator, eta: np.ndarray) -> np.ndarray:
    return (eta + rng.gumbel(size=eta.shape)).argmax(axis=1)


def _assert_shares(shares: np.ndarray, classes: int) -> None:
    assert shares.shape[1] == classes and np.all(shares >= 0.0)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)


def _eta(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.zeros_like(x), 1.6 * np.sin(np.pi * x), 2.0 * x**2 - 0.8])


def test_two_labels_are_a_binomial_response() -> None:
    """They are coded in sorted order, whichever comes first, and a note says how."""
    x = np.linspace(0.0, 1.0, 240)
    event = np.arange(240) * (np.sqrt(5.0) - 1.0) / 2.0 % 1.0 < 1.0 / (1.0 + np.exp(1.5 - 3.0 * x))
    labels = np.where(event, "yes", "no")
    assert labels[0] == "yes"
    model = gamfit.fit({"x": x, "y": labels}, "y ~ s(x)")
    coded = gamfit.fit({"x": x, "y": event.astype(float)}, "y ~ s(x)", family="binomial")
    grid = {"x": np.linspace(0.0, 1.0, 11)}
    predicted = np.asarray(model.predict(grid))
    np.testing.assert_allclose(predicted, coded.predict(grid), rtol=1e-8, atol=1e-10)
    assert predicted[0] < 0.3 < 0.7 < predicted[-1]
    assert any("'no' = 0" in note and "'yes' = 1" in note for note in model.notes), model.notes

    three = np.where(np.arange(240) % 7 == 0, "maybe", labels)
    with pytest.raises(gamfit.errors.FormulaError, match="multinomial"):
        gamfit.fit({"x": x, "y": three}, "y ~ s(x)")


@pytest.mark.parametrize("labels", [("neg", "pos"), (1, 2), (-1, 1)])
def test_the_training_table_can_be_predicted(labels: tuple[object, object]) -> None:
    """Its labels were coded as 0 and 1 for the fit, and the model then refused them (#2075)."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, 200)
    second = rng.uniform(size=200) < 1.0 / (1.0 + np.exp(-x))
    frame = pd.DataFrame({"x": x, "y": np.where(second, labels[1], labels[0])})
    model = GAMClassifier(formula="y ~ s(x)", family="binomial").fit(frame, y="y")
    assert tuple(model.classes_) == labels
    assert set(model.predict(frame)) == set(labels)
    fitted = model.predict_proba(frame)
    _assert_shares(fitted, 2)
    assert np.corrcoef(fitted[:, 1], x)[0, 1] > 0.8
    assert 0.6 < model.score(frame, frame["y"]) <= 1.0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("classes, least", [(2, 0.95), (3, 0.9)])
def test_the_blobs_of_sklearns_own_check_are_fitted(
    dtype: type, classes: int, least: float
) -> None:
    """``check_classifiers_train`` makes these data. Its two classes in float32 were refused."""
    rows, y = shuffle(*make_blobs(n_samples=300, random_state=0), random_state=7)
    rows = StandardScaler().fit_transform(rows).astype(dtype)[y < classes]
    y = y[y < classes]
    model = GAMClassifier(formula="s(x0)+s(x1)").fit(rows, y)
    np.testing.assert_array_equal(model.classes_, np.arange(classes))
    assert np.mean(model.predict(rows) == y) >= least


def test_columns_follow_the_classes_beyond_ten() -> None:
    """As text the numbers of eleven classes sort 0, 1, 10, 2, ..."""
    rng = np.random.default_rng(11)
    x, slopes = rng.uniform(-1.0, 1.0, 1500), np.linspace(-3.0, 3.0, 11)
    y = 5 * _draw(rng, np.outer(x, slopes))
    model = GAMClassifier(formula="y ~ x").fit(pd.DataFrame({"x": x}), y)
    np.testing.assert_array_equal(model.classes_, 5 * np.arange(11))
    grid = np.array([-0.9, 0.0, 0.9])
    fitted = model.predict_proba(pd.DataFrame({"x": grid}))
    _assert_shares(fitted, 11)
    assert np.abs(fitted - _shares(np.outer(grid, slopes))).max() < 0.1
    assert model.predict(pd.DataFrame({"x": grid[[0, 2]]})).tolist() == [0, 50]


def test_three_labels_in_a_column_of_the_table() -> None:
    rng = np.random.default_rng(5)
    x, labels = rng.uniform(-1.0, 1.0, 600), np.array(["lo", "mid", "hi"])
    frame = pd.DataFrame({"x": x, "label": labels[_draw(rng, _eta(x))]})
    model = GAMClassifier(formula="label ~ s(x)").fit(frame, y="label")
    assert list(model.classes_) == ["hi", "lo", "mid"]
    fitted = model.predict_proba(frame)
    _assert_shares(fitted, 3)
    assert np.abs(fitted - _shares(_eta(x))[:, [2, 0, 1]]).mean() < 0.06
    predicted = model.predict(frame)
    np.testing.assert_array_equal(predicted, model.classes_[fitted.argmax(axis=1)])
    assert model.score(frame, frame["label"]) == np.mean(predicted == frame["label"])
    with pytest.raises(ValueError, match="binary classification panel"):
        model.metrics(frame, frame["label"])


def test_two_classes_give_the_binomial_fit() -> None:
    rng = np.random.default_rng(2)
    x = rng.uniform(-1.0, 1.0, 600)
    y = np.array(["a", "b"])[_draw(rng, _eta(x)[:, :2])]
    frame = pd.DataFrame({"x": x})
    binomial = GAMClassifier(formula="y ~ s(x)").fit(frame, y)
    multinomial = GAMClassifier(formula="y ~ s(x)", family="multinomial").fit(frame, y)
    np.testing.assert_array_equal(binomial.classes_, multinomial.classes_)
    fitted = multinomial.predict_proba(frame)
    _assert_shares(fitted, 2)
    assert np.abs(binomial.predict_proba(frame) - fitted).max() < 0.01


def test_wrong_numbers_of_classes_are_refused() -> None:
    frame = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 60)})
    with pytest.raises(ValueError, match="family='multinomial'"):
        GAMClassifier(formula="y ~ s(x)", family="binomial").fit(frame, np.arange(60) % 3)
    with pytest.raises(ValueError, match="at least two observed classes"):
        GAMClassifier(formula="y ~ s(x)").fit(frame, np.zeros(60, dtype=int))

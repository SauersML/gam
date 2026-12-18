"""``diagnose`` compares the predictions with the response of a table, and ``plot`` draws it."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as reference

import gamfit
from gamfit.sklearn import GAMClassifier

CLASS_SCORES = {"auc", "pr_auc", "brier", "logloss", "nagelkerke_r2", "ece"}


@pytest.fixture(scope="module")
def line():
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 1.0, 200)
    data = pd.DataFrame({"x": x, "y": 1.0 + 2.0 * x + rng.normal(0.0, 0.3, 200)})
    return gamfit.fit(data, "y ~ x"), data


@pytest.fixture(scope="module")
def cases():
    rng = np.random.default_rng(20260601)
    x = rng.uniform(-3.0, 3.0, 300)
    sick = rng.uniform(size=300) < 1.0 / (1.0 + np.exp(-2.0 * x))
    return pd.DataFrame({"x": x, "sick": sick.astype(float)})


def test_errors_follow_from_the_residuals(line):
    model, data = line
    found = model.diagnose(data)
    residuals = data["y"] - np.asarray(model.predict(data))
    np.testing.assert_allclose(found.residuals, residuals)
    assert found.metrics["n_obs"] == 200
    assert not CLASS_SCORES & set(found.metrics)
    for name, value in (
        ("mae", np.mean(np.abs(residuals))),
        ("rmse", np.sqrt(np.mean(residuals**2))),
        ("bias", np.mean(residuals)),
        ("r_squared", 1.0 - np.mean(residuals**2) / np.var(data["y"], ddof=0)),
    ):
        assert found.metrics[name] == pytest.approx(value, abs=1e-12), name


def _assert_class_scores(scores, sick, chance):
    assert CLASS_SCORES <= set(scores) and not {"rmse", "mae"} & set(scores)
    assert scores["auc"] == pytest.approx(reference.roc_auc_score(sick, chance), abs=1e-12)
    assert scores["auc"] > 0.85
    brier = reference.brier_score_loss(sick, chance)
    assert scores["brier"] == pytest.approx(brier, abs=1e-12)
    loss, share = reference.log_loss(sick, chance), np.mean(sick)
    assert scores["logloss"] == pytest.approx(loss, abs=1e-12)
    null = reference.log_loss(sick, np.full(len(sick), share))
    explained = (1.0 - np.exp(2.0 * (loss - null))) / (1.0 - np.exp(-2.0 * null))
    assert scores["nagelkerke_r2"] == pytest.approx(explained, abs=1e-10)
    assert share < scores["pr_auc"] <= 1.0 and 0.0 <= scores["ece"] < 0.1


def test_a_response_of_two_classes_has_the_scores_of_a_classifier(cases):
    model = gamfit.fit(cases, "sick ~ s(x)", family="binomial")
    _assert_class_scores(model.diagnose(cases).metrics, cases["sick"], model.predict(cases))
    labels = cases.assign(sick=np.where(cases["sick"] == 1.0, "yes", "no"))
    with_labels = gamfit.fit(labels, "sick ~ s(x)", family="binomial").diagnose(labels)
    assert with_labels.metrics == model.diagnose(cases).metrics
    assert with_labels.observed == cases["sick"].tolist()


def test_a_classifier_has_an_accuracy_and_the_same_scores(cases):
    rows, sick = cases[["x"]], np.where(cases["sick"] == 1.0, "yes", "no")
    model = GAMClassifier(formula="s(x)").fit(rows, sick)
    right = model.predict(rows) == sick
    assert model.score(rows, sick) == pytest.approx(np.mean(right), abs=1e-12)
    weights = np.where(right, 1.0, 0.0)
    assert model.score(rows, sick, sample_weight=weights) == 1.0
    _assert_class_scores(model.metrics(rows, sick), cases["sick"], model.predict_proba(rows)[:, 1])


def test_shares_have_no_classes():
    """An AUC would call every share above one half a case."""
    x = np.linspace(-1.0, 1.0, 60)
    share = np.round(20.0 / (1.0 + np.exp(-x))) / 20.0
    data = pd.DataFrame({"x": x, "share": share, "trials": 20.0})
    model = gamfit.fit(data, "share ~ x", family="binomial", weights="trials")
    found = model.diagnose(data).metrics
    assert "auc" not in found and found["rmse"] < 0.05


def test_a_table_without_the_response_is_refused(line):
    model, data = line
    with pytest.raises(gamfit.errors.SchemaMismatchError, match="'y'"):
        model.diagnose(data[["x"]])


def test_every_kind_of_plot_is_drawn(line):
    model, data = line
    kinds = ("prediction", "residuals", "observed_vs_predicted")
    fit, residuals, observed = (model.plot(data, kind=kind) for kind in kinds)
    assert fit.get_xlabel() == "x"
    assert residuals.get_ylabel() == "residual"
    assert observed.get_xlabel() == "predicted mean"
    plt.close("all")

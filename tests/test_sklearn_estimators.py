"""``GAMRegressor`` and ``GAMClassifier`` are estimators as scikit-learn describes them.

Its own suite asks what holds for every estimator: names and numbers of columns, holes, sparse and
complex tables, labels, pickling, cloning. Below stands what it does not ask, above all what a
weight means.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.utils.estimator_checks import parametrize_with_checks

import gamfit
from gamfit.sklearn import GAMClassifier, GAMRegressor

LINES = "x0 + x1"


@parametrize_with_checks(
    [
        GAMRegressor(formula=LINES),
        # Two classes are fitted as binomial and more as one multinomial model. A binary family
        # says by its tag that it takes two.
        GAMClassifier(formula=LINES),
        GAMClassifier(formula=LINES, family="binomial"),
    ]
)
def test_the_checks_of_scikit_learn_pass(estimator, check, monkeypatch) -> None:
    # Without this flag of SciPy the check of array-API input skips itself.
    monkeypatch.setenv("SCIPY_ARRAY_API", "1")
    check(estimator)


@pytest.fixture(scope="module")
def line() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.0, 1.0, size=(200, 2))
    return x, 1.5 * x[:, 0] - 0.5 * x[:, 1] + rng.normal(0.0, 0.3, size=200)


@pytest.fixture(scope="module")
def classes() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 2))
    share = 1.0 / (1.0 + np.exp(-2.0 * x[:, 0] + x[:, 1]))
    return x, (rng.uniform(size=300) < share).astype(int)


def test_the_weight_of_a_number_is_its_precision(line) -> None:
    """``y ~ N(mu, phi / w)``, as for ``weights=`` in ``gamfit.fit``. It is not a count: two rows
    say more about ``phi`` than one of weight two."""
    x, y = line
    w = np.random.default_rng(1).uniform(0.25, 3.0, size=y.size)
    table = {"x0": x[:, 0], "x1": x[:, 1]}
    weighted = GAMRegressor(formula=LINES).fit(x, y, sample_weight=w).predict(x)
    direct = gamfit.fit({**table, "y": y, "w": w}, "y ~ x0 + x1", weights="w")
    np.testing.assert_allclose(weighted, direct.predict(table), rtol=1e-12)
    assert not np.allclose(weighted, GAMRegressor(formula=LINES).fit(x, y).predict(x))


def test_the_weight_of_a_label_is_its_number_of_rows(classes) -> None:
    """Labels have no scale, so both fits have the same criterion. They differ in where the search
    for the strengths stops."""
    x, y = classes
    rng = np.random.default_rng(4)
    x3 = rng.uniform(-1.0, 1.0, size=(300, 2))
    eta = np.column_stack([np.zeros(300), 2.0 * x3[:, 0], -2.0 * x3[:, 1]])
    shares = np.exp(eta) / np.exp(eta).sum(axis=1, keepdims=True)
    y3 = np.array(["a", "b", "c"])[(rng.uniform(size=(300, 1)) > shares.cumsum(1)).sum(1)]
    for rows, labels, family, atol in ((x, y, "binomial", 1e-5), (x3, y3, None, 1e-4)):
        w = rng.integers(0, 4, size=300)
        options = {} if family is None else {"family": family}

        def fitted(*data, **weights) -> np.ndarray:
            return GAMClassifier(formula=LINES, **options).fit(*data, **weights).predict_proba(rows)

        weighted = fitted(rows, labels, sample_weight=w.astype(float))
        repeated = fitted(np.repeat(rows, w, axis=0), np.repeat(labels, w))
        np.testing.assert_allclose(weighted, repeated, atol=atol)
        assert not np.allclose(weighted, fitted(rows, labels), atol=atol)


def test_a_class_of_weight_zero_keeps_its_column_at_zero(classes) -> None:
    x, _ = classes
    y = np.array(["a", "b", "c"])[np.digitize(x[:, 0], [-0.5, 0.5])]
    noise = np.random.default_rng(5).uniform(size=y.size) < 0.3
    y[noise] = np.random.default_rng(6).permutation(y)[noise]
    model = GAMClassifier(formula=LINES).fit(x, y, sample_weight=(y != "b").astype(float))
    np.testing.assert_array_equal(model.classes_, ["a", "b", "c"])
    shares = model.predict_proba(x)
    np.testing.assert_array_equal(shares[:, 1], 0.0)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert set(model.predict(x)) == {"a", "c"}
    # "c" is the class of large x0.
    assert shares[x[:, 0] > 1.0, 2].mean() > 0.5 > shares[x[:, 0] < -1.0, 2].mean()


def test_what_cannot_be_fitted_is_refused_with_the_reason(line, classes) -> None:
    x, y = line
    labels = classes[1]
    for call, words in (
        (lambda: GAMRegressor(formula=LINES).fit(x), "requires y to be passed"),
        (
            lambda: GAMRegressor(formula=LINES).fit(x, y, sample_weight=np.zeros(200)),
            "no positive weight",
        ),
        (
            lambda: GAMRegressor(formula=LINES).fit(x, y, sample_weight=np.ones(199)),
            "one weight per row",
        ),
        (
            lambda: GAMClassifier(formula=LINES).fit(
                classes[0], labels, sample_weight=labels.astype(float)
            ),
            "two observed classes with nonzero sample_weight",
        ),
    ):
        with pytest.raises(ValueError, match=words):
            call()


def test_the_weights_reach_every_fold(classes) -> None:
    x, y = classes
    scores = cross_val_score(
        GAMClassifier(formula=LINES, family="binomial"),
        x,
        y,
        cv=3,
        params={"sample_weight": np.ones(y.size)},
    )
    assert scores.shape == (3,) and np.all((scores > 0.6) & (scores <= 1.0))


def test_an_automatic_formula_leaves_the_weights_out(line) -> None:
    x, y = line
    w = np.random.default_rng(2).uniform(0.5, 2.0, size=y.size)
    assert GAMRegressor().fit(x, y, sample_weight=w).formula_ == "y ~ s(x0) + s(x1)"


def test_a_regressor_predicts_the_mean_and_scores_by_r_squared(line) -> None:
    x, y = line
    # A transformation model has no column of plain means. The prediction is its mean all the same.
    for options in ({}, {"family": "transformation-normal"}):
        model = GAMRegressor(formula="x0", **options).fit(x, y)
        mean = model.predict(x)
        assert mean.shape == y.shape and np.corrcoef(mean, x[:, 0])[0, 1] > 0.95
        left = np.sum((y - mean) ** 2) / np.sum((y - y.mean()) ** 2)
        assert model.score(x, y) == pytest.approx(1.0 - left)


def test_columns_without_names_are_taken_in_their_order(line) -> None:
    x, y = line
    frame = pd.DataFrame(x, columns=["a", "b"])
    model = GAMRegressor(formula="a + b").fit(frame, y)
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        by_position = model.predict(x)
    np.testing.assert_allclose(by_position, model.predict(frame))
    unnamed = GAMRegressor(formula=LINES).fit(x, y)
    with pytest.raises(ValueError, match="X has 4 features, but GAMRegressor is expecting 2"):
        unnamed.predict(np.column_stack([x, x]))


def test_options_reach_the_fit(classes) -> None:
    x, y = classes
    table = {"x0": x[:, 0], "x1": x[:, 1]}
    model = GAMClassifier(formula=LINES, options={"link": "cloglog"}).fit(x, y)
    direct = gamfit.fit({**table, "y": y}, "y ~ x0 + x1", family="binomial", link="cloglog")
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], direct.predict(table), rtol=1e-12)
    logit = GAMClassifier(formula=LINES).fit(x, y)
    assert np.abs(model.predict_proba(x) - logit.predict_proba(x)).max() > 1e-3
    with pytest.raises(TypeError, match="unexpected keyword argument 'lnk'"):
        clone(model).set_params(options={"lnk": "probit"}).fit(x, y)

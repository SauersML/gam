"""A model that is saved, pickled or copied is the same model, and its file is written whole."""

import copy
import dataclasses
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import gamfit
from gamfit.sklearn import GAMClassifier, GAMRegressor

FITS = {
    "gaussian": ("y ~ s(x) + z", {"family": "gaussian"}),
    "binomial": ("sick ~ s(x) + z", {"family": "binomial"}),
    "location-scale": ("y ~ s(x) + z", {"family": "gaussian", "noise_formula": "s(x)"}),
    "multinomial": ("label ~ s(x)", {"family": "multinomial"}),
}


def _table(n: int, seed: int = 3054) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(size=(2, n))
    mean = np.sin(2.0 * np.pi * x) + 0.5 * z
    chance = 1.0 / (1.0 + np.exp(-mean))
    return pd.DataFrame(
        {
            "x": x,
            "z": z,
            "y": mean + 0.3 * rng.standard_normal(n),
            "count": rng.poisson(np.exp(mean)),
            "sick": (rng.uniform(size=n) < chance).astype(int),
            "label": np.array(["a", "b", "c"])[rng.binomial(2, chance)],
        }
    )


@pytest.fixture(scope="module")
def model() -> gamfit.Model:
    return gamfit.fit(_table(200), "y ~ s(x)")


def test_a_save_that_fails_leaves_everything_as_it_was(
    model: gamfit.Model, tmp_path: Path
) -> None:
    """The old file was once emptied before the new one was written (#3054)."""
    path = tmp_path / "model.gam"
    path.write_bytes(b"previous")
    model.save(path)
    assert path.read_bytes() == model.dumps()
    assert [p.name for p in tmp_path.iterdir()] == ["model.gam"]

    # The new file is written beside this folder and cannot take its place.
    occupied = tmp_path / "occupied.gam"
    occupied.mkdir()
    (occupied / "kept").write_bytes(b"kept")
    with pytest.raises(OSError, match="occupied.gam"):
        model.save(occupied)
    assert (occupied / "kept").read_bytes() == b"kept"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.gam", "occupied.gam"]
    with pytest.raises(FileNotFoundError, match="missing"):
        model.save(str(tmp_path / "missing" / "model.gam"))


@pytest.mark.parametrize("rows", [{"x": [0.1, 0.5]}, [{"x": 0.1}, {"x": 0.5}]])
def test_a_loaded_model_answers_with_the_same_table(
    model: gamfit.Model, tmp_path: Path, rows: object
) -> None:
    """These rows are no table of a known kind, so the answer has the kind of the training
    table, which a file once did not hold (#394)."""
    path = tmp_path / "model.gam"
    model.save(path)
    expected = model.predict(rows, interval=0.95)
    for again in (gamfit.load(path), gamfit.loads(model.dumps())):
        assert again.training_table_kind == "pandas"
        pd.testing.assert_frame_equal(again.predict(rows, interval=0.95), expected)
        shown, before = (dataclasses.asdict(fit.summary()) for fit in (again, model))
        np.testing.assert_equal(shown, before)


@pytest.mark.parametrize("kind", FITS)
def test_a_pickle_and_a_copy_are_the_model(kind: str) -> None:
    """``pickle.dumps`` once failed, and with it joblib and every search of scikit-learn."""
    formula, options = FITS[kind]
    data = _table(300)
    model = gamfit.fit(data, formula, **options)
    pickles = [
        pickle.dumps(model, protocol=protocol)
        for protocol in range(pickle.DEFAULT_PROTOCOL, pickle.HIGHEST_PROTOCOL + 1)
    ]
    for other in (*map(pickle.loads, pickles), copy.copy(model), copy.deepcopy(model)):
        assert type(other) is type(model) and other is not model
        assert other.dumps() == model.dumps()
        np.testing.assert_array_equal(other.predict(data), model.predict(data))


def test_draws_can_be_pickled(model: gamfit.Model) -> None:
    draws = model.sample(_table(200), samples=16, seed=7)
    table, again = (
        pd.DataFrame(posterior.predict({"x": [0.2, 0.7]}))
        for posterior in (draws, pickle.loads(pickle.dumps(draws)))
    )
    pd.testing.assert_frame_equal(again, table, check_exact=True)


def test_other_processes_predict_with_the_model() -> None:
    data = _table(300)
    model = gamfit.fit(data, "sick ~ s(x) + z", family="binomial")
    parts = [data.iloc[:150], data.iloc[150:]]
    call = joblib.delayed(gamfit.Model.predict)
    found = joblib.Parallel(n_jobs=2)(call(model, part, interval=0.95) for part in parts)
    for table, part in zip(found, parts, strict=True):
        pd.testing.assert_frame_equal(table, model.predict(part, interval=0.95))


@pytest.mark.parametrize(
    ("kind", "response", "method"),
    [(GAMRegressor, "y", "predict"), (GAMClassifier, "sick", "predict_proba")],
)
def test_an_estimator_can_be_pickled_and_cloned(kind: type, response: str, method: str) -> None:
    data = _table(300)
    rows = data[["x", "z"]].to_numpy()
    fitted = kind(formula="s(x0) + x1").fit(rows, data[response].to_numpy())
    for other in (pickle.loads(pickle.dumps(fitted)), copy.deepcopy(fitted)):
        assert type(other) is kind and other.get_params() == fitted.get_params()
        np.testing.assert_array_equal(getattr(other, method)(rows), getattr(fitted, method)(rows))
    assert clone(fitted).get_params() == fitted.get_params()


@pytest.mark.parametrize(("response", "family"), [("y", "gaussian"), ("count", "poisson")])
def test_a_file_does_not_grow_with_the_rows(response: str, family: str) -> None:
    """It once held the design and the response, 617 bytes for each row."""
    formula = f"{response} ~ s(x, k=8) + s(z, k=8)"
    few, many = (len(gamfit.fit(_table(n), formula, family=family).dumps()) for n in (500, 8000))
    assert many < 1.1 * few

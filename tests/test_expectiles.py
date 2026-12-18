"""Expectile fits through Python, a saved model and the command line.

Several levels in one request are curves of one location-scale fit and ordered at every
covariate value. Separate fits of the levels can cross, and do for these data.
"""

import json
import random
import subprocess

import numpy as np
import pandas as pd
import pytest

import gamfit

LEVELS = [0.1, 0.5, 0.9]
FORMULA = "y ~ s(x)"
# The range of the data, 0 to 1, and a quarter more on each side.
GRID = pd.DataFrame({"x": np.linspace(-0.25, 1.25, 601)})


def fit(data, levels):
    return gamfit.fit(data, FORMULA, family="expectile", expectile_tau=levels)


def curves(model):
    return np.asarray(model.predict(GRID))


@pytest.fixture(scope="module")
def data():
    rng = random.Random(20260919)
    x = np.arange(600) / 599
    noise = np.array([rng.gauss(0.0, 1.0) for _ in x])
    return pd.DataFrame({"x": x, "y": 1 + np.sin(3 * x) + (0.02 + 1.2 * (1 - x) ** 2) * noise})


@pytest.fixture(scope="module")
def joint(data):
    return fit(data, LEVELS)


def test_levels_of_one_fit_do_not_cross(data, joint):
    separate = np.column_stack([curves(fit(data, level)) for level in LEVELS])
    assert np.any(np.diff(separate) <= 0), "separate fits do not cross for these data"
    # The levels are far apart where the noise is large.
    assert np.all(np.diff(separate[GRID.x.between(0, 0.4)]) > 0)
    together = curves(joint)
    assert together.shape == separate.shape
    assert np.all(np.diff(together) > 0)


def test_a_level_can_stand_in_the_name_of_the_family(data):
    named = gamfit.fit(data, FORMULA, family="expectile(0.9)")
    np.testing.assert_allclose(curves(named), curves(fit(data, 0.9)), rtol=1e-12)


# A level was once ignored in every other family, and 1.5 was accepted here.
@pytest.mark.parametrize(
    ("family", "level", "words"),
    [
        ({}, 0.9, "expectile_tau"),
        ({"family": "auto"}, 0.9, "expectile_tau"),
        ({"family": "gaussian"}, 0.9, "expectile_tau"),
        ({"family": "poisson"}, 0.5, "expectile_tau"),
        *(
            ({"family": "expectile"}, level, r"strictly in \(0, 1\)")
            for level in (0.0, 1.0, 1.5, -0.2)
        ),
        # These two have no spelling in the request, which is refused as a whole.
        ({"family": "expectile"}, float("nan"), ""),
        ({"family": "expectile"}, float("inf"), ""),
    ],
)
def test_a_level_belongs_to_the_expectile_family_and_is_between_0_and_1(
    data, family, level, words
):
    counts = data.assign(y=data["y"].abs().round())
    with pytest.raises(gamfit.errors.FormulaError, match=words):
        gamfit.fit(counts, FORMULA, expectile_tau=level, **family)


def test_a_saved_fit_keeps_its_level_and_its_name(data, tmp_path):
    model = fit(data, 0.9)
    np.testing.assert_array_equal(curves(fit(data, [0.9])), curves(model))
    path = tmp_path / "expectile.gam"
    model.save(path)
    estimator = json.loads(path.read_text(encoding="utf-8"))["model"]["estimator"]
    assert estimator == {"estimator_kind": "expectile", "tau": 0.9}
    for model in (model, gamfit.load(path)):
        # Not the Gaussian law of the inner solves, which is no law of the response.
        assert model.family_name == model.summary().family_name == "Expectile(tau=0.9)"
        with pytest.raises(Exception, match="expectile.*no observation-replicate sampler"):
            model.sample_replicates(GRID, 3, seed=4)


def test_the_command_line_fits_the_same_curves(data, joint, tmp_path, gam_program):
    train, grid, saved, predicted = [
        str(tmp_path / name) for name in ("train.csv", "grid.csv", "model.gam", "curves.csv")
    ]
    data.to_csv(train, index=False)
    GRID.to_csv(grid, index=False)
    levels = ",".join(map(str, LEVELS))
    options = ["--family", "expectile", "--expectile-tau", levels, "--out", saved]
    subprocess.run([gam_program, "fit", *options, train, FORMULA], check=True)
    subprocess.run([gam_program, "predict", "--out", predicted, saved, grid], check=True)
    printed = pd.read_csv(predicted)[[f"expectile_{level}" for level in LEVELS]].to_numpy()
    np.testing.assert_allclose(printed, curves(joint), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(curves(gamfit.load(saved)), printed, rtol=1e-12, atol=1e-12)

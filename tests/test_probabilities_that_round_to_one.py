"""Yes/no models at rows so far out that a probability is 1, or all but 0, to the last digit.

What a table holds beside the probability has to come from the smaller of its two tails there:
one minus the published number is 0.
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import numpy as np
import pytest

import gamfit

FAR = 20.0
MODELS = {
    "logit": ("y ~ x", {"family": "binomial"}),
    "marginal-slope": (
        "y ~ s(age)",
        {"family": "bernoulli-marginal-slope", "z_column": "x", "slope_formula": "1"},
    ),
}


def answers() -> dict[str, np.ndarray]:
    """A yes at every ``x`` beside a no at ``-x``, so that both answers are fitted alike."""
    rng = np.random.default_rng(1)
    x, age = rng.normal(size=1000), rng.uniform(40.0, 60.0, 1000)
    y = (rng.logistic(size=1000) < 3.0 * x).astype(int)
    return {
        "x": np.concatenate([x, -x]),
        "age": np.concatenate([age, age]),
        "y": np.concatenate([y, 1 - y]),
    }


@pytest.mark.parametrize("kind", MODELS)
def test_every_column_is_a_number(kind: str, gam_program: str, tmp_path: Path) -> None:
    formula, options = MODELS[kind]
    model = gamfit.fit(answers(), formula, **options)
    rows = {"x": np.array([-FAR, 0.5, FAR]), "age": np.array([45.0, 50.0, 55.0])}
    # Of the kinds of table only the dictionary carries notes in words beside its columns.
    table = model.predict(rows, interval=0.95, observation_interval=True, return_type="numpy")
    mean = table["posterior_mean" if kind == "logit" else "mean"]
    assert mean[0] < 1e-16 and mean[2] == 1.0, mean
    for name in table.dtype.names:
        assert np.all(np.isfinite(table[name])), (name, table[name])

    saved, new, out = (tmp_path / name for name in ("model.gam", "new.csv", "out.csv"))
    model.save(saved)
    with open(new, "w", newline="") as file:
        csv.writer(file).writerows([rows, *zip(*(column.tolist() for column in rows.values()))])
    command = [gam_program, "predict", saved, new, "--uncertainty", "--observation-interval"]
    done = subprocess.run([*command, "--out", out], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    with open(out, newline="") as file:
        written = list(csv.DictReader(file))
    assert set(written[0]) == set(table.dtype.names)
    for name in table.dtype.names:
        column = [float(row[name]) for row in written]
        np.testing.assert_allclose(column, table[name], rtol=1e-9, err_msg=name)


def test_a_conformal_band_is_as_wide_at_a_sure_yes_as_at_a_sure_no() -> None:
    """Held-out rows that all said yes where a no was sure. In units of its own spread a sure yes
    may then be as wrong, and its band holds both answers, as that of the sure no does."""
    model = gamfit.fit(answers(), "y ~ x", family="binomial")
    wrong = {"x": np.full(40, -FAR), "y": np.ones(40, dtype=int)}
    band = model.predict(
        {"x": np.array([-FAR, FAR])}, interval="conformal", calibration=wrong,
        conformal_level=0.9, return_type="dict",
    )
    assert band["posterior_mean"][1] == 1.0
    np.testing.assert_allclose(band["posterior_mean_lower"], 0.0, atol=1e-3)
    np.testing.assert_allclose(band["posterior_mean_upper"], 1.0, atol=1e-3)

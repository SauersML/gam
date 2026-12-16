"""A single smooth with one penalty is fitted exactly, without a basis.

Such a model has a prediction path of its own in the binding. The path once dropped the interval for
an observation (#1047) and had no replicates (#2300).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np

pytest: Any = importlib.import_module("pytest")
pytest.importorskip("gamfit._rust")

import gamfit

SIGMA = 0.45


@pytest.fixture(scope="module")
def model() -> gamfit.Model:
    rng = np.random.default_rng(2300)
    x = np.linspace(-2.0, 2.0, 90)
    weight = np.where(np.arange(x.size) % 2 == 0, 1.0, 9.0)
    y = 0.4 + np.sin(1.3 * x) + rng.normal(0.0, SIGMA / np.sqrt(weight))
    formula = "y ~ s(x, double_penalty=false)"
    return gamfit.fit({"x": x, "y": y, "w": weight}, formula, family="gaussian", weights="w")


def test_an_observation_varies_by_the_noise_around_the_curve(model: gamfit.Model) -> None:
    rows = {"x": np.linspace(-1.9, 1.9, 20), "w": np.ones(20)}
    options: dict[str, Any] = {"interval": 0.95, "covariance_mode": "conditional"}
    curve = model.predict(rows, return_type="dict", **options)
    both = model.predict(rows, return_type="dict", observation_interval=True, **options)
    for name in ("posterior_mean", "posterior_mean_lower", "posterior_mean_upper"):
        np.testing.assert_array_equal(both[name], curve[name])

    def half(name: str) -> Any:
        return (np.asarray(both[f"{name}_upper"]) - np.asarray(both[f"{name}_lower"])) / 2.0

    noise = np.sqrt(half("observation") ** 2 - half("posterior_mean") ** 2) / 1.96
    assert noise.std() < 0.05 * noise.mean()
    assert 0.75 * SIGMA < noise.mean() < 1.3 * SIGMA


def test_replicates_have_the_noise_of_their_weight(model: gamfit.Model, tmp_path: Path) -> None:
    rows = {"x": [0.15, 0.15], "w": [1.0, 9.0]}
    first = np.asarray(model.sample_replicates(rows, 8000, seed=19))
    assert first.shape == (8000, 2)
    np.testing.assert_allclose(first.mean(axis=0), model.predict(rows), rtol=0, atol=0.03)
    assert 2.85 < first[:, 0].std() / first[:, 1].std() < 3.15
    assert not np.array_equal(first, model.sample_replicates(rows, 8000, seed=20))

    chunks = list(model.iter_replicates(rows, 8000, chunk_size=517, seed=19))
    assert [len(chunk) for chunk in chunks] == [517] * 15 + [245]
    np.testing.assert_array_equal(first, np.concatenate(chunks))
    model.save(tmp_path / "scan.gam")
    loaded = gamfit.load(tmp_path / "scan.gam")
    assert isinstance(loaded, gamfit.Model)
    np.testing.assert_array_equal(first, loaded.sample_replicates(rows, 8000, seed=19))

    with pytest.raises(Exception, match="weight"):
        model.sample_replicates({"x": [0.15]}, 4, seed=71)
    with pytest.raises(ValueError, match="chunk_size must be >= 1"):
        model.iter_replicates(rows, 4, chunk_size=0, seed=71)

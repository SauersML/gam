"""Each coefficient has the name of the term that owns it, in every kind of model."""

from __future__ import annotations

import numpy as np
import pytest

import gamfit


def _names(model: gamfit.Model) -> list[str]:
    return [row["name"] for row in model.summary().coefficients]


def test_the_names_are_those_of_terms_levels_and_columns() -> None:
    rng = np.random.default_rng(1)
    x, z = rng.uniform(size=(2, 200))
    g = rng.choice(["a", "b", "c"], 200)
    data = {"y": x + np.sin(6 * z) + (g == "b") + rng.normal(0, 0.2, 200), "x": x, "z": z, "g": g}
    model = gamfit.fit(data, "y ~ x + group(g) + s(z)")

    names = _names(model)
    # The levels are sorted. Only `b` has an effect, of one, so its name is on the right one.
    assert names[:5] == ["Intercept", "x", "g[a]", "g[b]", "g[c]"]
    effects = {row["name"]: row["estimate"] for row in model.summary().coefficients}
    assert effects["g[b]"] - max(effects["g[a]"], effects["g[c]"]) > 0.8
    assert names[5:] == [f"s(z)[{index}]" for index in range(len(names) - 5)]
    draws = model.sample(data, samples=20, seed=1)
    assert draws.coefficient_names == tuple(names)
    np.testing.assert_array_equal(draws["x"], draws.samples[:, 1])


def test_a_marginal_slope_model_names_the_formula() -> None:
    rng = np.random.default_rng(2)
    x, z = rng.uniform(-1, 1, 400), rng.normal(size=400)
    y = (rng.normal(size=400) < 0.4 * x + (0.5 + 0.2 * x) * z).astype(float)
    model = gamfit.fit(
        {"x": x, "z": z, "y": y},
        "y ~ x",
        family="bernoulli-marginal-slope",
        z_column="z",
        slope_formula="1 + x",
    )
    assert _names(model) == ["marginal.Intercept", "marginal.x", "slope.Intercept", "slope.x"]
    assert [(block.predictor, block.name) for block in model.term_blocks] == [
        ("marginal", "Intercept"),
        ("marginal", "x"),
        ("slope", "Intercept"),
        ("slope", "x"),
    ]


@pytest.mark.parametrize("likelihood", ["weibull", "transformation", "location-scale", "marginal-slope"])
def test_the_terms_of_a_survival_model_follow_its_time_basis(likelihood: str) -> None:
    rng = np.random.default_rng(3)
    age, bmi, z = rng.normal(size=(3, 240))
    latent = np.exp(-(0.4 * age - 0.3 * bmi + 0.3 * z)) * rng.weibull(1.4, 240)
    censored = rng.exponential(3.0, 240)
    data = {
        "entry": np.zeros(240),
        "exit": np.minimum(latent, censored),
        "event": (latent <= censored).astype(int),
        "age": age,
        "bmi": bmi,
        "z": z,
    }
    extra = {"z_column": "z", "slope_formula": "1"} if likelihood == "marginal-slope" else {}
    model = gamfit.fit(
        data, "Surv(entry, exit, event) ~ age + bmi", survival_likelihood=likelihood, **extra
    )

    names = _names(model)
    estimates = {row["name"]: row["estimate"] for row in model.summary().parametric_terms}
    blocks = {block.name: block for block in model.term_blocks}
    assert {"age", "bmi"} <= set(estimates) == set(blocks)
    for name, estimate in estimates.items():
        start = blocks[name].start
        assert blocks[name].end == start + 1
        assert start > 0, "the coefficients of time come first"
        assert (names[start], model.coefficients[start]) == (name, estimate)

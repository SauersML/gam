"""``validate_formula`` describes the model that ``fit`` would give, and refuses what it refuses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("gamfit._rust")

import gamfit
from gamfit.errors import GamfitError


def _data(n: int = 120) -> dict[str, Any]:
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 1.0, n)
    z = rng.uniform(0.0, 1.0, n)
    y = np.sin(5.0 * x) + z + rng.normal(0.0, 0.2, n)
    label = np.array(["a", "b", "c"])[rng.integers(0, 3, n)]
    time = rng.weibull(1.5, n) * np.exp(0.5 * x)
    cause = rng.integers(0, 3, n)
    return {
        "x": x,
        "z": z,
        "y": y,
        "label": label,
        "w": np.ones(n),
        "time": time,
        "cause": cause,
        "died": (cause > 0).astype(int),
    }


@pytest.mark.parametrize(
    ("formula", "options"),
    [
        ("Surv(time, died) ~ x", {}),
        ("Surv(time, died) ~ x", {"survival_likelihood": "weibull"}),
        ("Surv(time, cause) ~ x", {"survival_likelihood": "weibull"}),
        ("y ~ s(x)", {}),
        ("y ~ s(x)", {"family": "expectile", "expectile_tau": 0.8}),
        ("y ~ x", {"noise_formula": "x"}),
    ],
)
def test_the_description_is_that_of_the_fitted_model(
    formula: str, options: dict[str, Any]
) -> None:
    data = _data()
    found = gamfit.validate_formula(data, formula, **options)
    model = gamfit.fit(data, formula, **options)
    assert found.formula == model.formula
    assert found.family_name == model.family_name
    assert found.model_class == model.model_class


def test_a_frailty_is_described() -> None:
    found = gamfit.validate_formula(
        _data(),
        "Surv(time, died) ~ x",
        survival_likelihood="latent",
        baseline_target="weibull",
        baseline_shape=1.5,
        baseline_scale=1.3,
        frailty_kind="hazard-multiplier",
        hazard_loading="full",
    )
    assert found.model_class == "latent survival"


# The operators of R (#219).
@pytest.mark.parametrize(
    ("short", "long"),
    [
        ("x*z", "x + z + x:z"),
        ("x/z", "x + x:z"),
        ("(x + z + time)^2", "x + z + time + x:z + x:time + z:time"),
    ],
)
def test_an_operator_is_its_expansion(short: str, long: str) -> None:
    data = _data()
    one, other = (gamfit.fit(data, f"y ~ {terms}").predict(data) for terms in (short, long))
    np.testing.assert_allclose(one, other, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "terms",
    [
        "x:z:time",
        "s(x) + s(z) + x:z",
        "te(x, z) + ti(x, z) + x:time",
        "z*time + x/time + group(label)",
        # Python's own spellings of a list and of nothing (#1283).
        "te(x, z, k=(5, 4))",
        "te(x, z, periodic=[0], period=[1.0, None], k=[5, 4])",
    ],
)
def test_terms_can_be_combined(terms: str) -> None:
    assert gamfit.validate_formula(_data(), f"y ~ {terms}").model_class == "standard"


def test_the_automatic_term_is_written_out() -> None:
    data = {name: values for name, values in _data().items() if name in {"x", "z", "y", "w"}}
    found = gamfit.validate_formula(data, "y ~ .", weights="w")
    assert found.formula == gamfit.fit(data, "y ~ .", weights="w").formula
    assert "." not in found.formula


def test_a_column_that_varies_only_in_rows_of_weight_zero_is_left_out() -> None:
    data = {name: values for name, values in _data().items() if name in {"x", "label", "w"}}
    data["w"][:15] = 0.0
    data["idle"] = np.r_[np.arange(15.0), np.zeros(105)]
    options = {"weights": "w", "family": "multinomial"}
    found = gamfit.validate_formula(data, "label ~ .", **options)
    assert found.formula == gamfit.fit(data, "label ~ .", **options).formula
    assert "idle" not in found.formula


def test_a_response_with_classes_is_checked_too() -> None:
    found = gamfit.validate_formula(_data(), "label ~ s(x)", family="multinomial")
    assert (found.family_name, found.model_class) == ("multinomial", "multinomial")
    with pytest.raises(GamfitError):
        gamfit.validate_formula(_data(), "label ~ s(absent)", family="multinomial")


def test_rows_of_weight_zero_are_not_counted() -> None:
    data = _data()
    data["w"][:15] = 0.0
    found = gamfit.validate_formula(data, "y ~ s(x)", weights="w")
    assert found.n_rows == data["y"].size - 15


@pytest.mark.parametrize(
    ("formula", "options"),
    [
        ("y ~ s(absent)", {}),
        ("y ~ s(x", {}),
        ("y ~ x + + z", {}),
        ("y ~ I(x + z)", {}),
        ("y ~ s(x)", {"weights": "absent"}),
        ("y ~ s(x)", {"family": "no-such-family"}),
        ("label ~ s(absent)", {"family": "multinomial"}),
        ("y ~ s(x)", {"expectile_tau": 0.8}),
    ],
)
def test_a_refusal_is_the_one_of_the_fit(formula: str, options: dict[str, Any]) -> None:
    with pytest.raises(GamfitError) as fitted:
        gamfit.fit(_data(), formula, **options)
    with pytest.raises(GamfitError) as validated:
        gamfit.validate_formula(_data(), formula, **options)
    assert type(validated.value) is type(fitted.value)
    assert str(validated.value) == str(fitted.value)

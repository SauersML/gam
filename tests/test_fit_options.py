"""Every option of ``fit`` has one spelling, and one that is not read is refused by its name."""

import inspect
import re

import numpy as np
import pytest

import gamfit
from gamfit._fit_request import FitOptions, OUTSIDE_THE_REQUEST, fit_request
from gamfit.smooth import BSpline

DATA = {"x": np.arange(6.0), "y": np.array([0.1, 0.4, 0.2, 0.9, 0.5, 0.7])}
# A value for every option that is part of the request.
VALUES = {
    "family": "gaussian",
    "offset": "off",
    "weights": "w",
    "negative_binomial_theta": 2.5,
    "expectile_tau": (0.1, 0.9),
    "survival_likelihood": "location-scale",
    "baseline_target": "weibull",
    "baseline_scale": 2.5,
    "baseline_shape": 1.0,
    "baseline_rate": 0.1,
    "baseline_makeham": 0.05,
    "z_column": "z",
    "link": "logit",
    "slope_formula": "s(x)",
    "frailty_kind": "gaussian-shift",
    "frailty_sd": 0.4,
    "hazard_loading": "full",
    "scale_dimensions": True,
    "firth": True,
    "noise_formula": "s(x)",
    "noise_offset": "logvar",
    "precision_hyperpriors": {"block": {"shape": 2.0, "rate": 1.0}},
    "smooths": {"x": BSpline(degree=3)},
    "residual_columns": ["r"],
}


def test_the_engine_knows_every_option():
    """Two keywords of ``fit`` once died as an ``unknown field``. The error has all known ones."""
    assert set(VALUES) == set(FitOptions.__annotations__) - {
        "config",
        "transformation_normal_stage1",
    }
    with pytest.raises(gamfit.errors.GamfitError, match="unknown field `no_such_field`") as caught:
        gamfit.fit(DATA, "y ~ x", config={"no_such_field": 1})
    known = re.findall(r"`(\w+)`", str(caught.value).partition("expected one of")[2])
    request = fit_request(VALUES, caller="fit")
    assert set(request) <= set(known)
    for name in ("noise_formula", "negative_binomial_theta", "noise_offset"):
        assert request[name] == VALUES[name]
    assert request["expectile_tau"] == [0.1, 0.9]


def test_the_signature_of_fit_has_every_option():
    keywords = {
        name
        for name, parameter in inspect.signature(gamfit.fit).parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    }
    assert keywords == {*FitOptions.__annotations__, *OUTSIDE_THE_REQUEST}


@pytest.mark.parametrize(
    ("key", "keyword"),
    [
        *((name, name) for name in ("noise_formula", "family", "offset", "weights", "smooths")),
        ("ctn_stage1", "transformation_normal_stage1"),
        ("response_geometry", "response_geometry"),
    ],
)
def test_an_option_with_a_keyword_is_refused_in_config(key, keyword):
    """The keyword once won, and nothing was said."""
    with pytest.raises(ValueError, match=f"duplicates the {keyword}= keyword"):
        gamfit.fit(DATA, "y ~ x", config={key: "x"})


# The engine derives its tolerances. A folder for the cache does not change the model.
@pytest.mark.parametrize("key", ["outer_tol", "inner_tol", "persistent_warm_start_root"])
def test_what_is_no_option_is_refused(key):
    with pytest.raises(gamfit.errors.GamfitError, match=f"unknown field `{key}`"):
        gamfit.fit(DATA, "y ~ x", config={key: 1e-8})
    for call in (gamfit.fit, gamfit.validate_formula):
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{key}'"):
            call(DATA, "y ~ x", **{key: 1e-8})


def test_a_start_is_taken_from_a_model_that_has_one():
    with pytest.raises(TypeError, match="warm_start_from takes a fitted gamfit.Model"):
        gamfit.fit(DATA, "y ~ x", warm_start_from=object())
    model = gamfit.fit(DATA, "y ~ x")
    classes = {"x": np.arange(12.0), "y": list("abcacbbacbca")}
    for data, family in ((DATA, "gaussian"), (classes, "multinomial")):
        with pytest.raises(gamfit.errors.GamfitError, match="warm_start_from"):
            gamfit.fit(data, "y ~ x", family=family, warm_start_from=model)


def test_the_score_recipe_takes_its_folds_from_one_place():
    data = {"y": [0.0, 1.0] * 4, "z": [0.1 * i for i in range(8)], "fold": [0, 1] * 4}
    recipe = gamfit.CtnStage1("z", "1", fold_column="fold", folds=2)
    with pytest.raises(ValueError, match="folds and seed .* fold_column"):
        gamfit.fit(data, "y ~ 1", slope_formula="1", transformation_normal_stage1=recipe)
    recipe = {"response": "z", "covariates": "1"}
    with pytest.raises(TypeError, match=r"takes a gamfit\.CtnStage1 or a fitted Model, not a dict"):
        gamfit.fit(data, "y ~ 1", slope_formula="1", transformation_normal_stage1=recipe)


def test_a_precision_of_tangents_needs_a_geometry():
    """A multinomial fit once dropped it without a word."""
    with pytest.raises(gamfit.errors.FormulaError, match="fisher_rao_w needs response_geometry"):
        gamfit.fit(DATA, "y ~ x", family="multinomial", fisher_rao_w=np.eye(2))

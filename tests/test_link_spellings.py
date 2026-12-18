"""A link can be named in the formula, by ``link=`` or in both.

A spelling that a fit does not read, or that disagrees with another one, once made no difference
and no error (#3014, #3298).
"""

import numpy as np
import pytest

import gamfit

SURVIVAL = "Surv(time, event) ~ x"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(4)
    n = 1000
    x = rng.uniform(-2.5, 2.5, n)
    # The link of the data is cloglog, so a flexible probit link has something to bend.
    chance = 1 - np.exp(-np.exp(-0.2 + 1.1 * x))
    return {
        "x": x,
        "z": rng.normal(size=n),
        "y": (rng.uniform(size=n) < chance).astype(float),
        "label": rng.choice(["a", "b", "c"], n),
        "time": rng.weibull(1.5, n) * np.exp(-0.5 * x),
        "event": (rng.uniform(size=n) < 0.8).astype(float),
    }


@pytest.mark.parametrize(
    ("formula", "options", "words"),
    [
        (
            "y ~ x + link(type=probit)",
            {"family": "binomial", "link": "logit"},
            ["link(type=probit)", 'link="logit"'],
        ),
        (
            "y ~ x + link(type=probit)",
            {"family": "binomial", "link": "logit", "noise_formula": "z"},
            ["link(type=probit)", 'link="logit"'],
        ),
        (
            "label ~ x",
            {"family": "multinomial", "link": "probit"},
            ["multinomial", 'link="probit"'],
        ),
        (
            "label ~ x + link(type=probit)",
            {"family": "multinomial"},
            ["multinomial", "link(type=probit)"],
        ),
        (
            SURVIVAL,
            {"survival_likelihood": "weibull", "link": "logit"},
            ["weibull", 'link="logit"'],
        ),
        # These links cannot be flexible, so the error shows that the request was read.
        (
            f"{SURVIVAL} + link(type=loglog)",
            {"survival_likelihood": "location-scale", "link": "flexible(loglog)"},
            ["single-component mixture"],
        ),
        (
            f"{SURVIVAL} + link(type=flexible(cauchit))",
            {"survival_likelihood": "location-scale"},
            ["single-component mixture"],
        ),
        (
            SURVIVAL,
            {"survival_likelihood": "location-scale", "link": "flexible(loglog)"},
            ["single-component mixture"],
        ),
    ],
)
def test_a_spelling_that_cannot_be_followed_is_refused(data, formula, options, words):
    with pytest.raises(gamfit.errors.GamfitError) as refused:
        gamfit.fit(data, formula, **options)
    message = str(refused.value)
    assert all(word in message for word in words), message


# The fit once had the plain link and said nothing (#1275).
@pytest.mark.parametrize(
    ("family", "formula", "options"),
    [
        ("gaussian", "z ~ x", {"link": "flexible(identity)"}),
        ("gaussian", "z ~ x + link(type=flexible(identity))", {}),
        ("poisson", "y ~ x + link(type=flexible(log))", {}),
    ],
)
def test_only_the_link_of_a_binomial_fit_can_be_flexible(data, family, formula, options):
    with pytest.raises(gamfit.errors.FormulaError, match=r"flexible\(\.\.\.\).*non-binomial"):
        gamfit.fit(data, formula, family=family, **options)


def test_every_spelling_of_a_link_gives_the_same_fit(data):
    def fit(spelling, **options):
        model = gamfit.fit(data, f"y ~ x + link(type={spelling})", family="binomial", **options)
        return np.asarray(model.predict(data), dtype=float), model.summary().deviance

    fixed, deviance = fit("probit")
    np.testing.assert_array_equal(fit("probit", link="probit")[0], fixed)
    flexible, flexible_deviance = fit("probit", link="flexible(probit)")
    np.testing.assert_array_equal(fit("flexible(probit)")[0], flexible)
    assert np.max(np.abs(flexible - fixed)) > 1e-3, "the flexible link is the fixed one"
    assert flexible_deviance < deviance

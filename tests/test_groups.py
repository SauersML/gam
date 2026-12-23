"""Random effects of groups: their closed form, levels that are added to a fit, priors on the
precision, and one precision for several fits.
"""

import numpy as np
import pytest

import gamfit
from gamfit.inference import SharedPrecisionGroup, cross_fit_shared_precision_groups

LEVELS = np.array(["alpha", "beta", "gamma"])
X = np.array([-0.6, 0.0, 0.7])


def _table(scale=1.0, levels=3):
    rng = np.random.default_rng(7)
    code = np.arange(36) % levels
    x = rng.uniform(-1.0, 1.0, 36)
    y = 1.0 + 0.3 * x + scale * np.array([-0.5, 0.0, 0.4])[code] + rng.normal(0.0, 0.05, 36)
    return {"y": y, "x": x, "g": LEVELS[code]}


def _fit(prior=None, **table):
    return gamfit.fit(_table(**table), "y ~ x + group(g)", precision_hyperpriors=prior)


@pytest.fixture(scope="module")
def model():
    return _fit({"g": (3.0, 0.5)})


def _predictor(model, level, x=X):
    rows = {"x": x, "g": [level] * len(x)}
    return np.asarray(model.predict(rows, return_type="dict")["linear_predictor_plugin"])


def _add(model, level, **prior):
    return model.extend_with_group({"term": "g", "level": level}, prior=prior or None)


@pytest.mark.parametrize("unit", [1.0, 100.0])
def test_a_large_balanced_panel_has_its_closed_form_fit(unit):
    """The variances of a balanced panel follow from two sums of squares. A panel with more than
    254 groups once crashed. The variance of an unseen level once lacked the residual variance,
    so it was wrong in every unit but one (#674)."""
    groups, rows = 300, 20
    rng = np.random.default_rng(0)
    y = 5.0 + rng.normal(0.0, 2.0, (groups, 1)) + rng.normal(0.0, 1.0, (groups, rows))
    y *= unit
    names = [f"g{i}" for i in range(groups)]
    data = {"site": np.repeat(names, rows), "y": y.ravel()}
    panel = gamfit.fit(data, "y ~ group(site)", family="gaussian")
    assert np.isfinite(panel.summary().aic_corrected)

    means = y.mean(axis=1)
    within = np.sum((y - means[:, None]) ** 2) / (groups * (rows - 1))
    between = rows * np.var(means, ddof=1)
    expected = means.mean() + (1.0 - within / between) * (means - means.mean())
    np.testing.assert_allclose(panel.predict({"site": names}), expected, rtol=0, atol=1e-4 * unit)

    extended = panel.extend_with_group({"term": "site", "level": "new"})
    variance = extended.deployment_extensions[0]["coefficient_variance"]
    assert variance == pytest.approx((between - within) / rows, rel=1e-3)
    assert np.asarray(extended.predict({"site": ["new"]})) == pytest.approx(means.mean(), rel=1e-6)


def test_groups_without_an_effect_have_every_kind_of_interval():
    """Their precision grows without a limit. All these intervals were once refused for it."""
    y = np.random.default_rng(0).normal(size=(50, 6))
    names = [f"g{i}" for i in range(6)]
    data = {"g": np.tile(names, 50), "y": (y - y.mean(axis=0)).ravel()}
    fit = gamfit.fit(data, "y ~ group(g)", family="gaussian")
    for options in (
        {"interval": 0.95},
        {"interval": 0.95, "observation_interval": True},
        {"interval": "conformal", "calibration": data, "conformal_level": 0.9},
    ):
        table = fit.predict({"g": names}, return_type="dict", **options)
        lower, mean, upper = (
            np.asarray(table["posterior_mean" + end]) for end in ("_lower", "", "_upper")
        )
        assert np.all((lower < mean) & (mean < upper)), options
    assert fit.diagnose(data) is not None


@pytest.mark.parametrize("levels", [2, 3])
@pytest.mark.parametrize("formula", ["y ~ g", "y ~ group(g) + x", "y ~ s(x, by=g)", "y ~ fs(x, g)"])
def test_the_errors_do_not_depend_on_the_order_of_the_rows(formula, levels):
    """No row sees what the levels of a factor share beside an intercept, and rounding there must not set
    an error (#4664). With two levels it has no finite variance over their smoothing parameter, and the
    summary says so."""
    table = _table(levels=levels)
    errors = []
    for seed in range(8):
        order = np.random.default_rng(seed).permutation(36)
        summary = gamfit.fit({name: column[order] for name, column in table.items()}, formula).summary()
        errors.append([row["std_error"] for row in summary.coefficients])
        assert any("no bound" in note for note in summary.notes) == (levels == 2)
    np.testing.assert_allclose(errors, np.broadcast_to(errors[0], np.shape(errors)), rtol=1e-4)


def test_two_groups_of_counts_have_a_fit():
    """No row sees the direction that the groups share, and the average over it must end (#4664)."""
    data = {"g": np.repeat(["a", "b"], 20), "y": np.tile([0.0, 1.0, 2.0, 1.0], 10)}
    summary = gamfit.fit(data, "y ~ group(g)", family="poisson").summary()
    assert summary.coefficients[0]["std_error"] < 1.0


def test_a_new_level_has_its_prior_mean_and_changes_nothing_else(model, tmp_path):
    first = _add(_add(model, "delta", mean=0.3), "epsilon", mean=-0.4, variance=3.14)
    second = _add(_add(model, "epsilon", mean=-0.4, variance=3.14), "delta", mean=0.3)
    path = tmp_path / "extended.gam"
    first.save(path)
    intercept, slope = (row["estimate"] for row in model.summary().parametric_terms)
    for extended in (first, second, gamfit.load(path)):
        for level, mean in (("delta", 0.3), ("epsilon", -0.4)):
            expected = intercept + slope * X + mean
            np.testing.assert_allclose(_predictor(extended, level), expected, rtol=0, atol=1e-10)
        for level in LEVELS:
            expected = _predictor(model, level)
            np.testing.assert_allclose(_predictor(extended, level), expected, rtol=0, atol=1e-12)
        assert extended.smoothing_parameters() == model.smoothing_parameters()
        added = {entry["coefficient_mean"]: entry for entry in extended.deployment_extensions}
        assert set(added) == {0.3, -0.4}
        assert added[-0.4]["coefficient_variance"] == pytest.approx(3.14, rel=1e-12)
        assert all(entry["kind"] == "random-effect-level" for entry in added.values())


@pytest.mark.parametrize(
    "term, level, prior, message",
    [
        ("nowhere", "delta", None, "nowhere"),
        ("g", "alpha", None, "alpha"),
        ("g", "delta", {"mean": [0.0, 0.0]}, "prior"),
    ],
)
def test_an_extension_that_cannot_be_made_is_refused(model, term, level, prior, message):
    with pytest.raises(Exception, match=message):
        model.extend_with_group({"term": term, "level": level}, prior=prior)


def test_a_prior_on_the_precision_shrinks_the_groups(model):
    def spread(fit):
        return np.std([_predictor(fit, level)[0] for level in LEVELS])

    assert spread(_fit({"g": (5000.0, 1.0)})) < spread(_fit({"g": (1.0, 0.0)}))
    named = _fit({"g": {"shape": 3.0, "rate": 0.5}})
    np.testing.assert_array_equal(_predictor(named, "alpha"), _predictor(model, "alpha"))
    for prior, message in (((-1.0, 1.0), "shape must be"), ((2.0, -1.0), "rate must be")):
        with pytest.raises(gamfit.errors.GamfitError, match=message):
            _fit({"g": prior})


def test_what_is_known_about_the_groups_is_saved_with_the_model():
    known = {
        "alpha": {"source": "a", "batch": 7, "scores": [0.25, 0.75], "audited": True},
        "beta": {"source": "b", "tags": ["heldout", "priority"], "audited": False},
    }
    fit = gamfit.fit(_table(), "y ~ group(g)", config={"group_metadata": known})
    assert fit.group_metadata == known
    assert gamfit.loads(fit.dumps()).group_metadata == known


def test_fits_share_one_precision(model):
    """The numbers are tested in Rust; these are the ways to ask for them."""
    other = _fit(scale=0.35)
    pooled = cross_fit_shared_precision_groups(
        {"left": model, "right": other}, [SharedPrecisionGroup("g", shape=3.0, rate=0.5)]
    )["g"]
    assert (pooled["n_fits"], pooled["dimension"]) == (2, 3)
    energy = sum(fit["quadratic_contribution"] for fit in pooled["fits"])
    assert pooled["lambda"] == pytest.approx((2 * 3 + 2 * (3.0 - 1.0)) / (energy + 2 * 0.5))

    labels = {"left": "g", "right": "g"}
    by_label = SharedPrecisionGroup("level", shape=3.0, rate=0.5, labels=labels)
    fits = {"left": model, "right": other}
    renamed = cross_fit_shared_precision_groups(fits, [by_label])["level"]
    assert renamed["lambda"] == pooled["lambda"]
    in_order = cross_fit_shared_precision_groups([model], [SharedPrecisionGroup("g")])["g"]
    assert [fit["model"] for fit in in_order["fits"]] == [0]
    with pytest.raises(ValueError, match="did not match any model coefficients"):
        cross_fit_shared_precision_groups([model], [SharedPrecisionGroup("missing")])
    with pytest.raises(ValueError, match="'right', which is no model"):
        cross_fit_shared_precision_groups({"left": model}, [by_label])

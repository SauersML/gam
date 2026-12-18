"""``partial_dependence`` is the part of one term in the predictor, with its bands, and
``plot_terms`` draws it.
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

import gamfit
from gamfit.errors import GamInferenceWarning

ROWS = 600
SHIFTS = {"a": 0.0, "b": 0.8, "c": -0.5}
AXES = {"s(x)": ("x",), "v": ("v",), "g": ("g",), "te(z, w)": ("z", "w")}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(21)
    x, v, w = rng.uniform(0.0, 1.0, (3, ROWS))
    z = rng.uniform(-1.0, 1.0, ROWS)
    g = np.array(list(SHIFTS))[np.arange(ROWS) % 3]
    eta = 2.0 + np.sin(2.0 * np.pi * x) + 0.6 * v + np.vectorize(SHIFTS.get)(g) + z * w
    return {"x": x, "v": v, "z": z, "w": w, "g": g, "y": rng.poisson(np.exp(eta))}


@pytest.fixture(scope="module")
def model(data):
    return gamfit.fit(data, "y ~ s(x) + v + g + te(z, w)", family="poisson")


@pytest.fixture(scope="module")
def gaussian():
    rng = np.random.default_rng(5)
    x, z = rng.uniform(0.0, 1.0, 400), rng.uniform(0.5, 2.0, 400)
    data = {"x": x, "z": z, "y": z * np.sin(2.0 * np.pi * x) + 0.05 * rng.standard_normal(400)}
    return gamfit.fit(data, "y ~ s(x, by=z, k=8)")


def _block(model, term, rows, source="smoothing-corrected"):
    """The columns of ``term`` at ``rows``, with the mean and the covariance named ``source`` of
    its coefficients."""
    (block,) = [b for b in model.term_blocks if b.name == term]
    part = slice(block.start, block.end)
    design = model.design_matrix(rows)
    covariance = getattr(design, "covariance_" + source.replace("-", "_"))[part, part]
    corrected = source == "smoothing-corrected"
    mean = design.posterior_center_smoothing_corrected if corrected else design.posterior_center
    return design.matrix[:, part], mean[part], covariance


def _assert_effect(effect, columns, mean, covariance):
    np.testing.assert_allclose(effect.fit, columns @ mean, rtol=0.0, atol=1e-10)
    error = np.sqrt(np.einsum("ij,jk,ik->i", columns, covariance, columns))
    np.testing.assert_allclose(effect.se, error, rtol=1e-8)
    for prefix, critical in (
        ("", effect.pointwise_critical),
        ("simultaneous_", effect.simultaneous_critical),
    ):
        for side, sign in (("lower", -1.0), ("upper", 1.0)):
            bound = getattr(effect, prefix + side)
            np.testing.assert_allclose(bound, effect.fit + sign * critical * effect.se, atol=1e-9)


@pytest.mark.parametrize("term", AXES)
def test_an_effect_is_the_block_of_its_term(data, model, term):
    effect = model.partial_dependence(term, n_points=12)
    assert effect.axes == AXES[term]
    assert (effect.scale, effect.quantity) == ("linear_predictor", "term_contribution")
    assert effect.held == {}
    assert effect.covariance_source == model.summary().covariance_kind
    swept = {"g": effect.labels()} if term == "g" else dict(zip(effect.axes, effect.grid.T))
    rows = len(effect.fit)
    blocks = []
    # What the other columns hold must not matter.
    for i in (0, 1):
        others = {name: [values[i]] * rows for name, values in data.items() if name != "y"}
        blocks.append(_block(model, term, {**others, **swept}))
    np.testing.assert_array_equal(blocks[0][0], blocks[1][0])
    _assert_effect(effect, *blocks[0])
    # Points that are off together need no wider band: those of a line, which has one coefficient,
    # and the levels of a group, which share the error of the intercept.
    columns, _, covariance = blocks[0]
    correlation = columns @ covariance @ columns.T / np.outer(effect.se, effect.se)
    ratio = effect.simultaneous_critical / effect.pointwise_critical
    # The numerator is simulated.
    assert ratio > 0.97
    wider = ratio > 1.04
    assert wider == (correlation.min() < 0.9), correlation.min()
    assert wider or term in ("v", "g")
    for name, values in swept.items():
        if name != "g":
            ends = [data[name].min(), data[name].max()]
            np.testing.assert_allclose([np.min(values), np.max(values)], ends, rtol=1e-12)


def test_the_effects_add_up_to_the_predictor(data, model):
    levels = model.partial_dependence("g")
    by_level = dict(zip(levels.labels(), levels.fit))
    assert by_level["b"] - by_level["a"] == pytest.approx(SHIFTS["b"], abs=0.15)
    assert by_level["c"] - by_level["a"] == pytest.approx(SHIFTS["c"], abs=0.15)
    _, (intercept,), _ = _block(model, model.term_blocks[0].name, data)
    assert abs(intercept) > 1.0
    total = intercept + np.array([by_level[level] for level in data["g"]])
    for term, axes in AXES.items():
        if term != "g":
            grid = np.column_stack([data[name] for name in axes])
            total += model.partial_dependence(term, grid=grid).fit
    design = model.design_matrix(data)
    predictor = design.matrix @ design.posterior_center_smoothing_corrected
    np.testing.assert_allclose(total, predictor, rtol=0.0, atol=1e-9)


def test_the_shares_of_the_variance_are_covariances_with_the_predictor(data, model):
    effects = {}
    for term, axes in AXES.items():
        if term == "g":
            levels = model.partial_dependence("g")
            by_level = dict(zip(levels.labels(), levels.fit))
            effects[term] = np.array([by_level[level] for level in data["g"]])
        else:
            grid = np.column_stack([data[name] for name in axes])
            effects[term] = model.partial_dependence(term, grid=grid).fit
    predictor = sum(effects.values())
    shares = model.variance_share(data)
    assert set(shares) == set(AXES)
    for term, effect in effects.items():
        expected = np.cov(effect, predictor, ddof=0)[0, 1] / np.var(predictor)
        assert shares[term] == pytest.approx(expected, abs=1e-8), term
        assert model.variance_share(data, term=term) == shares[term]
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-8)


def test_a_surface_has_the_last_axis_fastest(model):
    effect = model.partial_dependence("te(z, w)", n_points=5)
    mesh = np.meshgrid(*effect.axis_values, indexing="ij")
    np.testing.assert_array_equal(effect.grid, np.column_stack([axis.ravel() for axis in mesh]))
    np.testing.assert_array_equal(effect.surface("se"), effect.se.reshape(5, 5))
    with pytest.raises(ValueError, match="unknown series"):
        effect.surface("estimate")
    with pytest.raises(ValueError, match="default product grid"):
        model.partial_dependence("te(z, w)", grid=effect.grid[:5]).surface()
    with pytest.raises(ValueError, match="use .grid"):
        effect.x


def test_a_smooth_by_a_number_gives_its_coefficient_function(gaussian):
    term = "s(x, by=z, k=8)"
    effect = gaussian.partial_dependence(term, n_points=21)
    assert (effect.quantity, effect.contribution) == ("coefficient_function", "z * f(x)")
    assert effect.held == {"z": 1.0}
    assert np.max(np.abs(effect.fit)) > 0.5
    _assert_effect(effect, *_block(gaussian, term, {"x": effect.x, "z": np.ones(21)}))


@pytest.mark.parametrize("levels", [("a", "b"), ("a:by=h[c", "b")])
def test_a_smooth_by_a_level_is_shown_at_that_level(levels):
    """It was once shown at the level of the first row, where most of them are zero. Then the
    level was read out of the name of the term (#2076)."""
    x, g = np.tile(np.linspace(-2.0, 2.0, 60), 2), np.repeat(levels, 60)
    noise = np.random.default_rng(0).normal(0.0, 0.05, 120)
    data = {"x": x, "g": g, "y": np.repeat([1.0, -1.0], 60) * np.sin(2.0 * x) + noise}
    fit = gamfit.fit(data, "y ~ g + s(x, by=g, k=6)")
    for level in levels:
        term = f"s(x, by=g, k=6):by=g[{level}]"
        effect = fit.partial_dependence(term, n_points=25)
        assert effect.held == {"g": level}
        assert np.max(np.abs(effect.fit)) > 0.5
        _assert_effect(effect, *_block(fit, term, {"x": effect.x, "g": [level] * 25}))


def test_a_group_without_events_has_the_spread_of_its_posterior():
    """The curvature at the coefficients, which the summary shows, gives it another one."""
    g = np.repeat(["a", "b", "c"], 40)
    y = np.concatenate([np.arange(40) % 2, np.arange(40) % 4 == 0, np.zeros(40)]).astype(float)
    model = gamfit.fit({"g": g, "y": y}, "y ~ g", family="binomial")
    effect = model.partial_dependence("g")
    columns, mean, covariance = _block(model, "g", {"g": effect.labels()}, effect.covariance_source)
    _assert_effect(effect, columns, mean, covariance)
    (block,) = [b for b in model.term_blocks if b.name == "g"]
    part = slice(block.start, block.end)
    at_coefficients = columns @ model.summary().covariance[part, part] @ columns.T
    assert abs(effect.se[2] / np.sqrt(at_coefficients[2, 2]) - 1.0) > 0.01
    (axis,) = model.plot_terms("g")
    (points,) = [line for line in axis.lines if line.get_label() == "fit"]
    np.testing.assert_array_equal(points.get_ydata(), effect.fit)
    plt.close("all")


def test_a_curve_without_a_posterior_mean_stands_alone(data, model):
    """The data can say too little for the mean that a band lies around. The curve is that of the
    coefficients then."""
    saved = json.loads(model.dumps())
    artifacts = saved["model"]["fit_result"]["artifacts"]
    artifacts["posterior_center"] = {"NotFound": "too few events"}
    bare = gamfit.loads(json.dumps(saved).encode())
    for term, axes in AXES.items():
        assert model.partial_dependence(term, n_points=15).band_missing is None
        with pytest.warns(GamInferenceWarning, match="no band: too few events"):
            effect = bare.partial_dependence(term, n_points=15)
        swept = {"g": effect.labels()} if term == "g" else dict(zip(axes, effect.grid.T))
        rows = {name: [values[0]] * len(effect.fit) for name, values in data.items() if name != "y"}
        design = model.design_matrix({**rows, **swept})
        (block,) = [b for b in model.term_blocks if b.name == term]
        part = slice(block.start, block.end)
        curve = design.matrix[:, part] @ design.coefficients[part]
        np.testing.assert_allclose(effect.fit, curve, rtol=0.0, atol=1e-10)
        assert "too few events" in effect.band_missing
        bands = [effect.lower, effect.upper, effect.simultaneous_lower, effect.simultaneous_upper]
        assert np.isnan([effect.se, *bands]).all()
        assert np.isnan([effect.pointwise_critical, effect.simultaneous_critical]).all()
    with pytest.warns(GamInferenceWarning, match="too few events"):
        axes = bare.plot_terms(list(AXES), n_points=15)
    assert [len(axis.lines) > 0 for axis in axes] == [True, True, True, False]
    plt.close("all")

    with pytest.warns(GamInferenceWarning, match="too few events"):
        table = bare.difference_smooth(view="x", group="g", n=5, return_type="dict")
        levels = bare.partial_dependence("g")
    of = dict(zip(levels.labels(), levels.fit))
    apart = [of[one] - of[two] for one, two in zip(table["level_1"], table["level_2"])]
    np.testing.assert_allclose(table["diff"], apart, rtol=0.0, atol=1e-10)
    assert np.isnan([table[name] for name in ("se", "lower", "upper", "critical")]).all()

    # The report needs no prediction. It says what it leaves out.
    page = bare.report(data=data)
    assert "Residual diagnostics omitted" in page and "too few events" in page
    assert "Plotly.newPlot('smooth_" in page


def test_a_smooth_by_a_number_is_linear_in_it_beyond_the_data(gaussian):
    """The number was once moved to the ends of its training range, here 0.5 and 2."""
    z = np.array([-0.5, 0.0, 1.0, 3.0, 4.0])
    (value,) = gaussian.partial_dependence("s(x, by=z, k=8)", grid=[0.25]).fit
    _, (intercept,), _ = _block(gaussian, gaussian.term_blocks[0].name, {"x": [0.25], "z": [0.0]})
    predicted = gaussian.predict({"x": np.full(5, 0.25), "z": z})
    np.testing.assert_allclose(predicted, intercept + z * value, rtol=0.0, atol=1e-9)


def test_the_level_and_the_estimated_scale_set_the_width(gaussian):
    effects = [gaussian.partial_dependence("s(x, by=z, k=8)", 20 * [0.5], level=0.95)] + [
        gaussian.partial_dependence("s(x, by=z, k=8)", n_points=30, level=level)
        for level in (0.95, 0.95, 0.99)
    ]
    freedom = 400.0 - gaussian.edf_total
    for effect in effects:
        expected = stats.t.ppf(0.5 + 0.5 * effect.level, freedom)
        assert effect.pointwise_critical == pytest.approx(expected, rel=1e-9)
    point, first, again, wider = effects
    # Twenty copies of one point need no more than the interval at that point.
    assert point.simultaneous_critical == pytest.approx(point.pointwise_critical, rel=0.03)
    np.testing.assert_array_equal(first.simultaneous_lower, again.simultaneous_lower)
    assert wider.simultaneous_critical > first.simultaneous_critical
    for bad in ({"level": 1.0}, {"term": "s(nope)"}):
        with pytest.raises(ValueError):
            gaussian.partial_dependence(**{"term": "s(x, by=z, k=8)", **bad})


def test_the_simultaneous_band_covers_the_whole_curve():
    rng = np.random.default_rng(20260919)
    x = (np.arange(200) + 0.5) / 200
    grid = np.linspace(x[0], x[-1], 50)
    # The effect is centered over the rows, and so is this curve.
    truth = np.sin(2.0 * np.pi * grid)
    share, whole, whole_by_points = [], [], []
    for _ in range(80):
        y = np.sin(2.0 * np.pi * x) + 0.3 * rng.standard_normal(200)
        effect = gamfit.fit({"x": x, "y": y}, "y ~ s(x)").partial_dependence("s(x)", grid=grid)
        inside = (effect.lower <= truth) & (truth <= effect.upper)
        share.append(inside.mean())
        whole_by_points.append(inside.all())
        band = (effect.simultaneous_lower <= truth) & (truth <= effect.simultaneous_upper)
        whole.append(band.all())
    allowed = 3.0 * np.sqrt(0.95 * 0.05 / 80)
    assert abs(np.mean(share) - 0.95) < allowed, np.mean(share)
    assert np.mean(whole) > 0.95 - allowed, np.mean(whole)
    assert np.mean(whole_by_points) < np.mean(whole)


def test_every_kind_of_term_is_drawn(data, model):
    names = [b.name for b in model.term_blocks if b.kind != "intercept"]
    axes = dict(zip(names, model.plot_terms(n_points=15), strict=True))
    assert set(axes) == set(AXES)
    assert [axis.get_title() for axis in axes.values()] == names
    assert len(axes["s(x)"].lines) >= 1 and len(axes["s(x)"].collections) >= 2
    drawn = [tick.get_text() for tick in axes["g"].get_xticklabels()]
    assert drawn == model.partial_dependence("g").labels()
    assert len(axes["te(z, w)"].collections) >= 1

    _, own = plt.subplots(1, 1)
    assert model.plot_terms("s(x)", axes=[own], level=0.9) == [own]
    with pytest.raises(ValueError):
        model.plot_terms(["s(x)", "g"], axes=[own])
    with pytest.raises(ValueError, match="plot_terms"):
        model.plot(data, kind="prediction")

    by_level = gamfit.fit(data, "y ~ g + s(x, by=g)", family="poisson")
    curves = [b.name for b in by_level.term_blocks if "by=" in b.name]
    assert len(by_level.plot_terms(curves, n_points=15)) == len(curves)
    plt.close("all")

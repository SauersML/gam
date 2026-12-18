"""A smooth with ``shape=`` has the shape everywhere, in all that a user reads of it.

The law of the draws, and how well shaped fits do, are in ``tests/regressions/smooths`` and
``tests/inference/misc/saved_posterior_draws.rs``.
"""

from collections.abc import Callable

import numpy as np
import pytest

import gamfit

TAU = 2.0 * np.pi
# The order of the difference and its sign.
SHAPES = {
    "monotone_increasing": (1, 1),
    "monotone_decreasing": (1, -1),
    "convex": (2, 1),
    "concave": (2, -1),
}


def _worst(curve: np.ndarray, shape: str, axis: int = -1) -> float:
    """The largest step against the shape, in units of the largest value."""
    order, sign = SHAPES[shape]
    return float(-np.min(sign * np.diff(curve, n=order, axis=axis)) / np.max(np.abs(curve)))


@pytest.mark.parametrize("shape", SHAPES)
def test_what_a_user_reads_has_the_shape(shape: str) -> None:
    """The data are a period of a sine, so every shape binds. Each kind of interval and `diagnose`
    once refused such a fit at their defaults."""
    rng = np.random.default_rng(30)
    x = rng.uniform(0.0, 1.0, 200)
    data = {"x": x, "y": 2.0 + np.sin(TAU * x) + 0.5 * x + rng.normal(0.0, 0.2, 200)}
    model = gamfit.fit(data, f"y ~ s(x, shape={shape})")
    grid = np.linspace(0.0, 1.0, 120)
    new = {"x": grid}
    plugin = model.predict(new, return_type="dict")["linear_predictor_plugin"]
    (term,) = [block.name for block in model.term_blocks if block.kind != "intercept"]
    partial = np.asarray(model.partial_dependence(term, grid=grid).fit, float)
    np.testing.assert_allclose(np.diff(partial), np.diff(plugin), rtol=0.0, atol=1e-9)
    curves = {"the plug-in curve": plugin, "the partial dependence": partial}
    for name, options in {
        "mean": {"interval": 0.95},
        "observation": {"interval": 0.95, "observation_interval": True},
        "conformal": {"interval": "conformal", "calibration": data, "conformal_level": 0.9},
    }.items():
        table = model.predict(new, return_type="dict", **options)
        low, mean, high = (
            np.asarray(table[f"posterior_mean{end}"], float) for end in ("_lower", "", "_upper")
        )
        assert np.all((low < high) & (low <= mean) & (mean <= high)), name
        curves[f"the posterior mean, {name}"] = mean
        # Every curve in the posterior is monotone, so its quantiles at a point are too.
        if name == "mean" and SHAPES[shape][0] == 1:
            curves |= {"the lower end": low, "the upper end": high}
    for name, curve in curves.items():
        assert _worst(curve, shape) <= 1e-10, name
    assert np.all(np.isfinite(model.diagnose(data).residuals))


@pytest.mark.parametrize(
    ("shape", "truth"),
    [
        ("monotone_increasing", lambda x: np.tanh(40.0 * (x - 0.05))),
        ("convex", lambda x: np.abs(x - 0.4) + 0.3 * np.sin(12.0 * x)),
    ],
)
def test_the_shape_holds_between_the_knots(
    shape: str, truth: Callable[[np.ndarray], np.ndarray]
) -> None:
    """Half of the rows are in a tenth of the range, so the knots are uneven."""
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.uniform(0.0, 0.1, 200), rng.uniform(0.1, 1.0, 200)])
    y = truth(x) + rng.normal(0.0, 0.1, 400)
    model = gamfit.fit({"x": x, "y": y}, f"y ~ s(x, shape={shape})")
    curve = np.asarray(model.predict({"x": np.linspace(x.min(), x.max(), 20001)}), float)
    assert np.ptp(curve) > 0.25
    assert _worst(curve, shape) <= 16.0 * np.finfo(float).eps


LEVELS = {
    "a": lambda x: np.log1p(4.0 * x),
    "b": lambda x: 2.0 * x**3,
    "c": lambda x: np.tanh(6.0 * (x - 0.5)),
}


# The surfaces have seven functions a side, because larger ones do not finish (#3234).
@pytest.mark.parametrize(
    ("terms", "truth", "noise", "along_x", "along_z"),
    [
        pytest.param(
            "te(x, z, k=[7, 7], shape=[monotone_increasing, none])",
            lambda x, z: np.tanh(3.0 * (x - 0.5)) * (1.0 + 0.5 * z) + 0.6 * np.sin(TAU * z),
            0.25,
            ["monotone_increasing"],
            [],
            id="one side of a surface",
        ),
        pytest.param(
            "te(x, z, k=[7, 7], shape=[convex, monotone_decreasing])",
            lambda x, z: (x - 0.4) ** 2 * (2.0 - z) + 0.5 * np.cos(3.0 * z),
            0.1,
            ["convex"],
            ["monotone_decreasing"],
            id="both sides of a surface",
        ),
        pytest.param(
            "s(x, shape=[monotone_increasing, concave])",
            lambda x, z: np.sqrt(x),
            0.15,
            ["monotone_increasing", "concave"],
            [],
            id="two shapes at once",
        ),
        # It is `f` in `z f(x)` that has the shape, and `z` is not negative here.
        pytest.param(
            "s(x, by=z, shape=monotone_increasing)",
            lambda x, z: z * np.sqrt(x),
            0.2,
            ["monotone_increasing"],
            [],
            id="times a number",
        ),
    ],
)
def test_a_shape_beyond_one_curve_holds_and_the_fit_is_right(
    terms: str,
    truth: Callable[[np.ndarray, np.ndarray], np.ndarray],
    noise: float,
    along_x: list[str],
    along_z: list[str],
) -> None:
    rng = np.random.default_rng(3)
    x, z = rng.uniform(0.0, 1.0, (2, 600))
    y = truth(x, z) + rng.normal(0.0, noise, 600)
    model = gamfit.fit({"x": x, "z": z, "y": y}, f"y ~ {terms}")
    xs, zs = np.meshgrid(np.linspace(0.0, 1.0, 41), np.linspace(0.0, 1.0, 41), indexing="ij")
    surface = np.asarray(model.predict({"x": xs.ravel(), "z": zs.ravel()}), float).reshape(xs.shape)
    for axis, shapes in enumerate((along_x, along_z)):
        for shape in shapes:
            assert _worst(surface, shape, axis) <= 5e-7, (shape, axis)
    expected = truth(xs, zs)
    assert np.sqrt(np.mean((surface - expected) ** 2)) < 0.25 * np.std(expected)


def test_the_curve_of_every_level_has_the_shape() -> None:
    rng = np.random.default_rng(21)
    x, g = rng.uniform(0.0, 1.0, 750), np.repeat(list(LEVELS), 250)
    y = np.concatenate([LEVELS[level](x[g == level]) for level in LEVELS])
    data = {"x": x, "g": g, "y": y + rng.normal(0.0, 0.3, 750)}
    model = gamfit.fit(data, "y ~ g + s(x, by=g, shape=monotone_increasing)")
    grid = np.linspace(0.0, 1.0, 301)
    for level, truth in LEVELS.items():
        curve = np.asarray(model.predict({"x": grid, "g": np.repeat(level, 301)}), float)
        assert _worst(curve, "monotone_increasing") <= 5e-7, level
        assert np.sqrt(np.mean((curve - truth(grid)) ** 2)) < 0.2, level


@pytest.mark.parametrize(
    ("term", "reason"),
    [
        ("s(x, shape=[monotone_increasing, monotone_decreasing])", "constant"),
        ("s(x, shape=[convex, concave])", "affine"),
        ("te(x, z, shape=[monotone_increasing])", "2 margins"),
        ("ti(x, z, shape=[monotone_increasing, none])", r"ti\(\) removes"),
        ("te(x, z, bs=[ps, cr], shape=[monotone_increasing, none])", "negative values"),
        ("duchon(x, centers=8, shape=monotone_increasing)", "(?i)shape"),
        ("cyclic(x, period=1, shape=monotone_increasing)", "(?i)shape"),
    ],
)
def test_a_shape_that_cannot_be_is_refused_with_the_reason(term: str, reason: str) -> None:
    x, z, y = np.random.default_rng(3).uniform(0.0, 1.0, (3, 200))
    with pytest.raises(ValueError, match=reason):
        gamfit.fit({"x": x, "z": z, "y": y}, f"y ~ {term}")

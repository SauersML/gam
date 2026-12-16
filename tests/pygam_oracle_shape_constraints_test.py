"""What a user reads of a smooth with a shape has the shape: the prediction, the partial
dependence and the ends of the band. The fit and its draws are checked in Rust.

The data are a period of a sine, so every shape binds.
"""

from __future__ import annotations

import numpy as np
import pytest

import gamfit

# The order of the difference and its sign.
SHAPES = {
    "monotone_increasing": (1, 1),
    "monotone_decreasing": (1, -1),
    "convex": (2, 1),
    "concave": (2, -1),
}


@pytest.mark.parametrize("shape", SHAPES)
def test_what_a_user_reads_has_the_shape(shape: str) -> None:
    rng = np.random.default_rng(30)
    x = rng.uniform(0.0, 1.0, 200)
    y = 2.0 + np.sin(2.0 * np.pi * x) + 0.5 * x + rng.normal(0.0, 0.2, 200)
    model = gamfit.fit({"x": x, "y": y}, f"y ~ s(x, shape={shape})")
    grid = np.linspace(0.0, 1.0, 120)
    table = model.predict({"x": grid}, interval=0.95)
    plugin = model.predict({"x": grid}, return_type="dict")["linear_predictor_plugin"]
    (term,) = [block.name for block in model.term_blocks if block.kind != "intercept"]
    partial = np.asarray(model.partial_dependence(term, grid=grid).fit, float)
    curves = {
        "the plug-in curve": plugin,
        "the partial dependence": partial,
        "the posterior mean": np.asarray(table["posterior_mean"], float),
    }
    order, sign = SHAPES[shape]
    if order == 1:
        # Every curve in the posterior is monotone, so its quantiles at a point are too.
        ends = ("posterior_mean_lower", "posterior_mean_upper")
        curves |= {end: np.asarray(table[end], float) for end in ends}
    for name, curve in curves.items():
        worst = np.min(sign * np.diff(curve, n=order))
        assert worst >= -1e-10 * np.max(np.abs(curve)), f"{name}: {worst}"
    np.testing.assert_allclose(np.diff(partial), np.diff(plugin), rtol=0.0, atol=1e-9)

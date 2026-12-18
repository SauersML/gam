"""The Poisson family takes counts with a fraction, as proportional fitting makes them (#4572).

A log-linear fit reads the response only through ``X'Wy``. Another response with the same sums has
the same fit, and so has a weight in the place of a count. Two searches for the smoothing parameter
stop where the rounding of the criterion hides any gain, so estimates are compared in units of
their standard errors.
"""

import numpy as np

import gamfit


def _table(seed):
    rng = np.random.default_rng(seed)
    x, exposure = rng.uniform(0.0, 1.0, 240), rng.uniform(1.0e3, 5.0e3, 240)
    y = rng.poisson(exposure * np.exp(-6.0 + np.sin(3.0 * x))).astype(float)
    return rng, {"x": x, "y": y, "off": np.log(exposure)}


def _gap(one, other):
    """The largest difference of the coefficients in standard errors."""
    a, b = (
        gamfit.fit(data, "y ~ x", family="poisson", offset="off", **options).summary().coefficients
        for data, options in (one, other)
    )
    gaps = [abs(p["estimate"] - q["estimate"]) / p["std_error"] for p, q in zip(a, b, strict=True)]
    return max(gaps)


def test_counts_with_the_same_sums_have_the_same_fit():
    rng, data = _table(4572)
    design = np.column_stack([np.ones(240), data["x"]])
    shift = rng.standard_normal(240)
    shift -= design @ np.linalg.lstsq(design, shift, rcond=None)[0]
    falls = shift < 0.0
    y = data["y"] + 0.5 * np.min(data["y"][falls] / -shift[falls]) * shift
    assert np.all(y >= 0.0) and np.any(y != np.round(y))
    assert _gap((data, {}), ({**data, "y": y}, {})) <= 1e-6


def test_a_weight_can_take_the_place_of_a_count():
    _, data = _table(4573)
    count = data["y"] + 0.5
    ones = {**data, "y": np.ones(240), "w": count, "off": data["off"] - np.log(count)}
    assert _gap(({**data, "y": count}, {}), (ones, {"weights": "w"})) <= 1e-4

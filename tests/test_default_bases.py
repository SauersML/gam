"""A smooth without options has a basis that is large enough for its data."""

import pathlib

import numpy as np
import pytest

import gamfit

BIKES = pathlib.Path(__file__).parents[1] / "bench" / "datasets" / "bike_sharing_torus.csv"


def _wave(rng, n):
    x = rng.uniform(0.0, 1.0, n)
    return {"x": x}, np.sin(12.0 * np.pi * x), 0.3


def _two_bumps(rng, n):
    x, z = rng.uniform(0.0, 1.0, (2, n))
    wide = 3.0 * np.exp(-((x - 0.3) ** 2 + (z - 0.6) ** 2) / 0.05)
    return {"x": x, "z": z}, wide + 2.0 * np.exp(-((x - 0.75) ** 2 + (z - 0.25) ** 2) / 0.02), 0.3


def _plane_and_curve(rng, n):
    x, z = rng.uniform(0.0, 1.0, (2, n))
    return {"x": x, "z": z}, np.sin(3.0 * x) + x * z, 0.1


@pytest.mark.parametrize(
    ("terms", "draw", "n", "limit"),
    [
        ("s(x)", _wave, 400, 0.02),
        # 7 x 7 functions whatever the number of rows, which gave 0.008.
        ("te(x, z)", _two_bumps, 3200, 0.004),
        # A tensor that shares a margin with a smooth once predicted from another basis than the
        # one it was fitted with.
        ("s(x) + te(x, z)", _plane_and_curve, 800, 0.005),
        ("s(x) + te(x, z, k=[14, 14])", _plane_and_curve, 800, 0.005),
    ],
)
def test_new_rows_are_predicted_closely(terms, draw, n, limit):
    rng = np.random.default_rng(3181)
    data, truth, noise = draw(rng, n)
    model = gamfit.fit({**data, "y": truth + rng.normal(0.0, noise, n)}, f"y ~ {terms}")
    new, truth, _ = draw(rng, 1000)
    error = np.mean((model.predict(new) - truth) ** 2)
    assert error < limit, (terms, error)


def test_a_margin_has_as_many_functions_as_its_values_allow():
    """The hour has 24 values. It once got 6 functions, and the error was 0.17 (#3181)."""
    table = np.genfromtxt(BIKES, delimiter=",", names=True)
    data = {name: table[name].astype(float) for name in ("season", "hour", "log_count")}
    held_out = np.random.default_rng(0).permutation(len(table)) < len(table) // 5
    train, new = ({name: v[rows] for name, v in data.items()} for rows in (~held_out, held_out))
    model = gamfit.fit(train, "log_count ~ te(season, hour)")
    assert np.mean((new["log_count"] - model.predict(new)) ** 2) < 0.08


def test_a_thin_plate_smooth_refuses_data_flattened_by_one_value():
    """One x of a million left a flat line for the 299 others, without a word."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 1.0, 300)
    y = np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.2, 300)
    model = gamfit.fit({"x": x, "y": y}, "y ~ s(x, bs=tps)")
    grid = np.linspace(0.05, 0.95, 19)
    assert np.mean((model.predict({"x": grid}) - np.sin(2.0 * np.pi * grid)) ** 2) < 0.01
    x[0] = 1.0e6
    with pytest.raises(gamfit.errors.FormulaError, match="cannot resolve the bulk") as caught:
        gamfit.fit({"x": x, "y": y}, "y ~ s(x, bs=tps)")
    for part in ("1.000000e6", "middle half spans", "bs='cr'"):
        assert part in str(caught.value)


def _wave_of(values):
    return np.sin(2.0 * np.pi * values)


COMPOSED = {
    "s(a) + s(b) + s(c) + d": lambda a, b, c, d, e: _wave_of(a) + _wave_of(b) + c**2 + 0.3 * d,
    "cyclic(b) + s(a) + c": lambda a, b, c, d, e: _wave_of(b) + _wave_of(a) + 0.4 * c,
    "te(a, b) + s(c) + d": lambda a, b, c, d, e: _wave_of(a) * _wave_of(b) + _wave_of(c) + 0.3 * d,
    "te(a, b) + te(c, e) + d": lambda a, b, c, d, e: (
        _wave_of(a) * _wave_of(b) + _wave_of(c) * _wave_of(e) + 0.2 * d
    ),
}


@pytest.mark.parametrize("terms", COMPOSED)
def test_every_fifth_of_the_rows_can_be_left_out(terms):
    """A penalty with a wide range of sizes failed for some subsets of the rows (#2318)."""
    rng = np.random.default_rng(2318)
    values = dict(zip("abcde", rng.uniform(0.0, 1.0, (5, 750))))
    mean = COMPOSED[terms](**values)
    y, fold = mean + rng.normal(0.0, 0.15, 750), rng.permutation(750) % 5
    for held_out in range(5):
        out = fold == held_out
        kept = {name: v[~out] for name, v in {**values, "y": y}.items()}
        model = gamfit.fit(kept, f"y ~ {terms}")
        error = model.predict({name: v[out] for name, v in values.items()}) - mean[out]
        # Nearer to the truth than one observation is.
        assert np.sqrt(np.mean(error**2)) < 0.15, held_out

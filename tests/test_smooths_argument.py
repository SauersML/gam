"""``fit(..., smooths=)`` is another way to write the options of the formula's smooth terms."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import gamfit
from gamfit.smooth import BSpline, Duchon, Matern, MeasureJet, Pca, Sphere, TensorBSpline

N = 240
CLAMPED = np.array([0.0] * 4 + [0.25, 0.5, 0.75] + [1.0] * 4)
CENTERS = np.random.default_rng(1).uniform(size=(9, 2))
PLACES = np.column_stack([np.linspace(-60.0, 70.0, 12), 137.5 * np.arange(12) % 360 - 180])


@pytest.fixture(scope="module")
def frame() -> dict[str, Any]:
    rng = np.random.default_rng(3)
    x, z = rng.uniform(size=(2, N))
    noise = 0.05 * rng.standard_normal(N)
    return {
        "x": x,
        "z": z,
        "lat": np.degrees(np.arcsin(2 * x - 1)),
        "lon": 360 * z - 180,
        "g": np.array(["a", "b", "c"])[rng.integers(0, 3, N)],
        "y": np.sin(5 * x) * z + x + noise,
    }


@pytest.mark.parametrize(
    ("term", "columns", "smooth", "written"),
    [
        (
            "s(x, shape=monotone_increasing)", "x", BSpline(knots=6),
            "s(x, bs=ps, shape=monotone_increasing, knots=6)",
        ),
        # The first level of the factor was the only one that got the settings.
        ("s(x, by=g)", "x", BSpline(degree=2), "s(x, by=g, bs=ps, degree=2)"),
        ("s(x)", "x", BSpline(knots=9, period=1.0), "s(x, bs=cyclic, k=9, period=1)"),
        # The margins were matched by their column in the table, not by their place in the term.
        (
            "te(z, x)", ("z", "x"),
            TensorBSpline([BSpline(knots=2), BSpline(knots=6, period=1.0)]),
            "te(z, x, bs=[ps, cyclic], k=[6, 6], period=[none, 1])",
        ),
        ("duchon(x, z)", ("x", "z"), Duchon(centers=14, power=0.0), "duchon(x, z, centers=14, power=0)"),
        # `nu` and `length_scale` were pinned at the defaults of the Python class.
        ("matern(x, z)", ("x", "z"), Matern(centers=12), "matern(x, z, centers=12)"),
        (
            "mjs(x, z)", ("x", "z"), MeasureJet(centers=12, length_scale=0.4),
            "mjs(x, z, centers=12, length_scale=0.4)",
        ),
        ("sphere(lat, lon)", ("lat", "lon"), Sphere(degree=4), "sphere(lat, lon, max_degree=4)"),
    ],
)
def test_a_smooth_writes_the_options_of_its_term(
    frame: dict[str, Any], term: str, columns: Any, smooth: Any, written: str
) -> None:
    ours = gamfit.fit(frame, f"y ~ {term}", smooths={columns: smooth})
    formula = gamfit.fit(frame, f"y ~ {written}")
    np.testing.assert_array_equal(ours.predict(frame), formula.predict(frame))


def test_a_smooth_can_belong_to_the_noise_formula(frame: dict[str, Any]) -> None:
    ours = gamfit.fit(
        frame, "y ~ s(x)", noise_formula="s(z)", smooths={"z": BSpline(knots=4, degree=2)}
    )
    formula = gamfit.fit(frame, "y ~ s(x)", noise_formula="s(z, bs=ps, knots=4, degree=2)")
    np.testing.assert_array_equal(ours.predict(frame), formula.predict(frame))


@pytest.mark.parametrize(
    ("term", "columns", "smooth"),
    [
        ("s(x)", ("x",), BSpline(knots=CLAMPED)),
        ("s(x)", ("x",), BSpline(knots=8, period=1.0, origin=0.0)),
        ("te(x, z)", ("x", "z"), TensorBSpline([BSpline(knots=5, period=1.0, origin=0.0)] * 2)),
        ("duchon(x, z)", ("x", "z"), Duchon(centers=CENTERS)),
        # The fit kept the fractional power that a blended kernel refuses.
        ("duchon(x, z)", ("x", "z"), Duchon(centers=CENTERS, length_scale=0.5)),
        ("duchon(x, z)", ("x", "z"), Duchon(centers=CENTERS, power=0.0)),
        ("duchon(x, z)", ("x", "z"), Duchon(centers=CENTERS, m=3)),
        ("matern(x, z)", ("x", "z"), Matern(centers=CENTERS, nu=2.5, length_scale=0.6)),
        ("sphere(lat, lon)", ("lat", "lon"), Sphere(centers=PLACES)),
        ("sphere(lat, lon)", ("lat", "lon"), Sphere(degree=3)),
    ],
)
def test_a_fit_uses_the_basis_that_the_smooth_evaluates(
    frame: dict[str, Any], term: str, columns: Any, smooth: Any
) -> None:
    model = gamfit.fit(frame, f"y ~ {term}", smooths={columns: smooth})
    design = np.column_stack([np.ones(N), smooth.evaluate(*(frame[name] for name in columns))])
    fitted = np.asarray(model.predict(frame), dtype=float)
    inside = design @ np.linalg.lstsq(design, fitted, rcond=None)[0]
    np.testing.assert_allclose(inside, fitted, atol=1e-7)


def test_a_projection_is_linear_in_what_it_projects_on(frame: dict[str, Any]) -> None:
    smooth = Pca(basis=[[1.0], [-1.0]])
    model = gamfit.fit(frame, "y ~ pca(x, z)", smooths={("x", "z"): smooth})
    fitted = np.asarray(model.predict(frame), dtype=float)
    line = np.polynomial.Polynomial.fit(frame["x"] - frame["z"], fitted, 1)
    np.testing.assert_allclose(line(frame["x"] - frame["z"]), fitted, atol=1e-9)


@pytest.mark.parametrize(
    ("term", "smooths", "error", "match"),
    [
        ("s(x, k=9)", {"x": BSpline(knots=5)}, ValueError, "already sets `k`"),
        ("s(x, bs=cr)", {"x": BSpline()}, ValueError, "asks for bs=cr"),
        ("s(x)", {"z": BSpline()}, ValueError, "z"),
        ("s(x, z)", {("z", "x"): Duchon()}, ValueError, r"\(z, x\)"),
        ("s(x)", {"x": BSpline(knots="ten")}, ValueError, "a number of knots or a list of knots"),
        ("s(x)", {"x": {"knots": 5}}, TypeError, "is a dict, not a smooth"),
        ("s(x)", [BSpline()], TypeError, "smooths must map"),
    ],
)
def test_a_smooth_that_has_no_place_in_the_formula_is_refused(
    frame: dict[str, Any], term: str, smooths: Any, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        gamfit.fit(frame, f"y ~ {term}", smooths=smooths)

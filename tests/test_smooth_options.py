"""An option of a smooth does what the documentation says, or is refused with the reason.

Each of these was once accepted and dropped. How well periodic smooths fit is in
``tests/smooths/periodic_smooths.rs``.
"""

import functools

import numpy as np
import pytest

import gamfit

TAU = 2.0 * np.pi


@functools.cache
def _data() -> dict[str, np.ndarray]:
    """A curve in `x` with a slope and a level of its own, a hump in `z`, and an hour `t`."""
    rng = np.random.default_rng(2783)
    x, z, t = rng.uniform(0.0, 1.0, (3, 500))
    y = 3.0 + 1.5 * x + np.sin(TAU * x) + 0.7 * z * z + np.sin(TAU * t)
    return {"x": x, "z": z, "t": 24.0 * t, "angle": TAU * t, "y": y + 0.2 * rng.normal(size=500)}


@functools.cache
def _fit(term: str) -> gamfit.Model:
    return gamfit.fit(_data(), f"y ~ {term}")


def _columns(term: str) -> tuple[np.ndarray, np.ndarray]:
    """The columns of the smooth at the rows of the data, and what they add to the predictor."""
    model = _fit(term)
    (block,) = [block for block in model.term_blocks if block.kind != "intercept"]
    design = model.design_matrix(_data())
    columns = np.asarray(design.matrix, float)[:, block.start : block.end]
    return columns, columns @ np.asarray(design.coefficients, float)[block.start : block.end]


def _missed(columns: np.ndarray, target: np.ndarray) -> float:
    """The share of `target` that no combination of `columns` gives."""
    fitted = columns @ np.linalg.lstsq(columns, target, rcond=None)[0]
    return float(np.sum((target - fitted) ** 2) / np.sum(target**2))


@pytest.mark.parametrize("term", ["s(x, k=10)", "cyclic(t, k=10, period=24)"])
def test_a_curve_has_mean_zero_unless_it_is_to_keep_its_level_2783(term: str) -> None:
    centered = _columns(term)[1]
    same = _columns(f"{term[:-1]}, identifiability=sum_tozero)")[1]
    free = _columns(f"{term[:-1]}, identifiability=none)")[1]
    assert abs(centered.mean()) < 1e-8
    np.testing.assert_array_equal(same, centered)
    assert np.max(np.abs(free - free.mean() - centered)) < 5e-2


def test_a_curve_can_leave_its_line_to_another_term_2783() -> None:
    line = _data()["x"] - _data()["x"].mean()
    centered = _columns("s(x, k=10)")[0]
    bent = _columns("s(x, k=10, identifiability=linear)")[0]
    assert _missed(centered, line) < 1e-12 and _missed(bent, line) > 0.5
    for columns in (centered, bent):
        assert _missed(columns, np.ones_like(line)) > 0.5
    assert bent.shape[1] == centered.shape[1] - 1


@pytest.mark.parametrize(
    "term",
    [
        "s(x, k=8)",
        "cyclic(t, k=8, period=24)",
        "te(x, z, k=5)",
        "matern(x, z, centers=12)",
        "tps(x, z, centers=12)",
    ],
)
def test_a_smooth_that_keeps_its_level_has_one_more_coefficient(term: str) -> None:
    free = _fit(f"{term[:-1]}, identifiability=none)")
    assert len(free.coefficients) == len(_fit(term).coefficients) + 1


@pytest.mark.parametrize(
    ("short", "long"),
    [
        ("s(t, period=24)", "s(t, periodic=true, period=24)"),
        (
            "te(angle, x, k=6, period=[2*pi, None])",
            "te(angle, x, k=6, periodic=[true, false], period=[2*pi, None])",
        ),
    ],
)
def test_a_period_makes_a_smooth_periodic_2781(short: str, long: str) -> None:
    data = _data()
    at = {name: data[name][:100] for name in ("t", "angle", "x")}
    here = np.asarray(_fit(short).predict(at), float)
    np.testing.assert_array_equal(_fit(long).predict(at), here)
    for turns in (-3.0, 1.0, 4.0):
        moved = at | {"t": at["t"] + 24.0 * turns, "angle": at["angle"] + TAU * turns}
        np.testing.assert_allclose(_fit(short).predict(moved), here, rtol=0.0, atol=1e-9)


def _signature(term: str) -> tuple[float, ...]:
    summary = _fit(term).summary()
    line = {"x": np.linspace(0.05, 0.95, 11), "z": np.full(11, 0.5)}
    return summary.deviance, summary.edf_total, *np.asarray(_fit(term).predict(line), float)


@pytest.mark.parametrize("kind", ["te", "ti"])
def test_a_side_of_a_surface_has_the_basis_it_asks_for_2782(kind: str) -> None:
    """The default is cubic with a penalty on the second derivative. To ask for just that changes
    nothing, and every other request makes another fit."""
    default = _signature(f"{kind}(x, z, k=5)")
    for same in ("degree=3", "penalty_order=2", "degree=3, penalty_order=2", "degree=[3,3]"):
        assert _signature(f"{kind}(x, z, k=5, {same})") == default, same
    linear = _signature(f"{kind}(x, z, k=5, degree=1)")
    assert _signature(f"{kind}(x, z, k=5, degree=[1,1])") == linear
    others = ["degree=2", "degree=4", "degree=[1,3]", "degree=[3,1]", "penalty_order=1"]
    others += ["penalty_order=3", "knot_placement=uniform", "knot_placement=quantile"]
    fits = [default, linear, *(_signature(f"{kind}(x, z, k=5, {other})") for other in others)]
    assert len(set(fits)) == len(fits), list(zip(["", "degree=1", *others], fits))


def test_a_side_of_degree_one_bends_at_its_knots_alone_2782() -> None:
    line = {"x": np.linspace(0.02, 0.98, 401), "z": np.full(401, 0.5)}
    bent = {}
    for degree in (1, 3):
        curve = np.asarray(_fit(f"te(x, z, k=5, degree={degree})").predict(line), float)
        bend = np.abs(np.diff(curve, n=2))
        bent[degree] = np.mean(bend > 0.02 * bend.max())
    assert bent[1] < 0.1 and bent[3] > 0.8, bent


@pytest.mark.parametrize(
    ("term", "reason"),
    [
        ("s(x, k=8, identifiability=frozen)", "none, sum_tozero, linear"),
        ("s(x, k=8, identifiability=nonsense)", "nonsense"),
        ("te(x, z, k=5, identifiability=nonsense)", "nonsense"),
        ("matern(x, z, centers=12, identifiability=nonsense)", "nonsense"),
        ("tps(x, z, centers=12, identifiability=nonsense)", "nonsense"),
        ("duchon(x, z, centers=12, identifiability=nonsense)", "nonsense"),
        ("s(x, bc_left=anchored, anchor_left=0, identifiability=sum_tozero)", "anchored endpoint"),
        ("s(x, periodic=true, period=1, identifiability=linear)", "periodic"),
        ("s(x, bs=cr, identifiability=linear)", "cr"),
        ("s(t, origin=0)", "declares no period"),
        ("s(t, periodic=false, period=24)", "drop one of the two"),
        ("te(angle, x, period=2*pi)", "does not say which"),
        ("te(t, x, period_start=0, period_end=24)", "period=24, origin=0"),
        ("te(angle, x, origin=[0, None])", "declares no period"),
        ("te(x, z, k=5, degree=[1,2,3])", "3 entries"),
        ("te(x, z, k=5, penalty_order=[1,2,3])", "3 entries"),
        ("te(x, z, k=5, degree=[1,banana])", "banana"),
        ("te(x, z, k=5, bc=natural)", "no end conditions"),
    ],
)
def test_an_option_that_cannot_be_followed_is_refused(term: str, reason: str) -> None:
    with pytest.raises(gamfit.errors.GamfitError, match=reason):
        _fit(term)

"""Recovery of known functions by terms no reference tool fits identically.

One rule for every case. Over the replicates, the error of the fit must match
the uncertainty it reports: the root mean square of (estimate - truth) / se is
near one. And the error must be a small part of the function's own variation,
so that a fit cannot pass by reporting wide errors.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from quality_harness import Quality, Split, fit, predict, replicates, rmse

import gamfit

PI = np.pi
WRAP = "periodic=true, period=6.283185307179586"
LONG = {"x": (0.0, 1.0)}
ANGLE = {"t": (0.0, 2 * PI)}
GLOBE = {"lat": (-1.0, 1.0), "lon": (-180.0, 180.0)}
CYLINDER = {"t": (0.0, 2 * PI), "x": (0.0, 1.0)}

Truth = Callable[[pd.DataFrame], np.ndarray]


def wave(d: pd.DataFrame) -> np.ndarray:
    return np.asarray(np.sin(2 * PI * d.x))


def hump(d: pd.DataFrame) -> np.ndarray:
    """Zero value and zero slope at both ends."""
    return np.asarray(np.sin(PI * d.x) ** 2)


def cycle(d: pd.DataFrame) -> np.ndarray:
    return np.asarray(np.sin(d.t) + 0.4 * np.cos(2 * d.t))


def globe(d: pd.DataFrame) -> np.ndarray:
    lat, lon = np.radians(d.lat), np.radians(d.lon)
    return np.asarray(np.sin(lat) + 0.7 * np.cos(lat) * np.cos(lon) + 0.5 * np.cos(lat) ** 2 * np.sin(2 * lon))


def tube(d: pd.DataFrame) -> np.ndarray:
    return np.asarray(np.sin(d.t) * (0.5 + d.x))


CASES: list[tuple[str, dict[str, tuple[float, float]], Truth]] = [
    ("s(x, bc=clamped, k=15)", LONG, hump),
    ("s(x, bc=anchored, k=15)", LONG, hump),
    ("s(x, bc_left=clamped, bc_right=anchored, k=15)", LONG, hump),
    ("s(x, bc=clamped, k=40)", LONG, hump),
    ("matern(x, nu=1/2)", LONG, wave),
    ("matern(x, nu=7/2)", LONG, wave),
    ("matern(x, nu=5/2, centers=20)", LONG, wave),
    (f"s(t, {WRAP}, k=6)", ANGLE, cycle),
    (f"s(t, {WRAP}, k=40)", ANGLE, cycle),
    (f"s(t, {WRAP}, origin=-3.141592653589793)", ANGLE, cycle),
    ("sphere(lat, lon, k=30)", GLOBE, globe),
    ("sphere(lat, lon, k=30, penalty_order=2)", GLOBE, globe),
    ("sphere(lat, lon, method=harmonic, max_degree=4)", GLOBE, globe),
    ("te(t, x, bc=['periodic', 'natural'], period=[2*pi, None], k=6)", CYLINDER, tube),
    # The default margins cannot follow this surface; the fit has to refine them.
    ("te(x, z)", {"x": (-5.0, 5.0), "z": (-5.0, 5.0)}, lambda d: np.asarray(d.x * np.sin(d.z))),
    ("s(x) + s(z) + ti(x, z)", {"x": (0.0, 1.0), "z": (0.0, 1.0)}, lambda d: np.asarray(np.sin(2 * PI * d.x) + d.z**2 + np.sin(PI * d.x) * np.cos(PI * d.z))),
    (f"s(x, k=8) + s(t, {WRAP}, k=8) + sphere(lat, lon, k=20)", {**LONG, **ANGLE, **GLOBE}, lambda d: wave(d) + cycle(d) + globe(d)),
]


def sample(ranges: dict[str, tuple[float, float]], rng: np.random.Generator, n: int) -> pd.DataFrame:
    data = pd.DataFrame({name: rng.uniform(low, high, n) for name, (low, high) in ranges.items()})
    if "lat" in data:
        data["lat"] = np.degrees(np.arcsin(data["lat"]))
    return data


def judge(quality: Quality, terms: str, splits: list[Split], target: np.ndarray) -> None:
    fits = [predict(fit(s, f"y ~ {terms}"), s.test, interval=0.95) for s in splits]
    standardized = [(p["eta"] - target) / p["linear_predictor_standard_error"] for p in fits]
    quality.bar("standardized_error", float(np.sqrt(np.mean(np.square(standardized)))), most=1.4)
    quality.bar("error_share_of_signal", float(np.mean([rmse(p["eta"], target) for p in fits]) / target.std()), most=0.25)


@pytest.mark.parametrize(("terms", "ranges", "truth"), CASES, ids=[case[0].replace(" ", "") for case in CASES])
def test_error_matches_reported_uncertainty(quality: Quality, terms: str, ranges: dict[str, tuple[float, float]], truth: Truth) -> None:
    grid = sample(ranges, np.random.default_rng(1), 400)
    target = truth(grid)

    def simulate(rng: np.random.Generator) -> Split:
        train = sample(ranges, rng, 400)
        if "x" in train:
            train.loc[:1, "x"] = [0.0, 1.0]  # an anchored end is pinned where the data end
        return Split(train.assign(y=truth(train) + rng.normal(0, 0.3, 400)), grid)

    judge(quality, terms, replicates(simulate, 6, seed=29), target)


def test_one_distant_point_leaves_the_rest_resolved(quality: Quality) -> None:
    """Evenly spaced knots would all lie between the data and the outlier, and the fit would be flat."""
    grid = pd.DataFrame({"x": np.linspace(0.05, 0.95, 200)})

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.uniform(size=300)
        x[0] = 1e6
        return Split(pd.DataFrame({"x": x, "y": np.sin(6 * x) + rng.normal(0, 0.2, 300)}), grid)

    judge(quality, "s(x)", replicates(simulate, 6, seed=41), np.sin(6 * grid.x.to_numpy()))


def test_fast_waves_are_not_taken_for_noise(quality: Quality) -> None:
    """A flat line is a second optimum here, and the search must not end in it.

    The error of the flat line is the spread of the waves. mgcv's Duchon smooth
    of the same size ends there, so it is no reference for this case.
    """
    x = np.linspace(0, 1, 200)
    grid = pd.DataFrame({"x": np.linspace(0.005, 0.995, 201)})
    truth = np.sin(16 * PI * grid.x.to_numpy())
    splits = replicates(lambda rng: Split(pd.DataFrame({"x": x, "y": np.sin(16 * PI * x) + rng.normal(0, 0.05, 200)}), grid), 4, seed=42)
    errors = [rmse(predict(fit(s, "y ~ duchon(x, k=20)"), grid)["eta"], truth) for s in splits]
    quality.bar("largest_error_share_of_signal", max(errors) / float(truth.std()), most=0.5)


def test_default_tensor_refines_its_margins(quality: Quality) -> None:
    """The first margins are too coarse for this surface: they leave a third of its spread.

    This looks at the middle one of five data sets. Whether every single one is
    refined is asked above, by `te(x, z)`.
    """
    ranges = {"x": (-5.0, 5.0), "z": (-5.0, 5.0)}
    grid = sample(ranges, np.random.default_rng(1), 400)
    truth = (grid.x * np.sin(grid.z)).to_numpy()

    def simulate(rng: np.random.Generator) -> Split:
        train = sample(ranges, rng, 1500)
        return Split(train.assign(y=train.x * np.sin(train.z) + rng.normal(0, 0.1, 1500)), grid)

    errors = [rmse(predict(fit(s, "y ~ te(x, z)"), grid)["eta"], truth) for s in replicates(simulate, 5, seed=43)]
    quality.bar("median_error_share_of_signal", float(np.median(errors)) / float(truth.std()), most=0.05)


def test_flat_function_stays_flat(quality: Quality) -> None:
    """Pure noise costs a smooth almost no degrees of freedom on average."""
    rng = np.random.default_rng(30)
    edf = []
    for _ in range(20):
        data = pd.DataFrame({"x": rng.uniform(size=200), "y": rng.normal(2, 1, 200)})
        edf.append(float(gamfit.fit(data, "y ~ s(x, k=15)").edf_total or np.nan))
    quality.bar("mean_edf", float(np.mean(edf)), most=3.0)


@pytest.mark.parametrize(
    ("terms", "change", "says"),
    [
        ("sphere(lat, lon, k=15)", {"lon": 10.0}, "(?i)constant|unique|degenerate"),
        ("sphere(lat, lon, k=15, method=mgcv)", {}, "has been removed"),
        ("sphere(lat, lon, k=15, method=pseudo)", {}, "has been removed"),
        ("sphere(lat, lon, k=15, method=sos)", {}, "has been removed"),
        ("sphere(lat, lon, k=15, penalty_order=1)", {}, "(?s)log-singular.*penalty_order|penalty_order.*log-singular"),
    ],
    ids=["constant_longitude", "method_mgcv", "method_pseudo", "method_sos", "penalty_order_1"],
)
def test_refuses_ill_posed_sphere(quality: Quality, terms: str, change: dict[str, float], says: str) -> None:
    rng = np.random.default_rng(31)
    data = sample(GLOBE, rng, 200).assign(y=rng.normal(size=200), **change)
    quality.refuses(says, lambda: gamfit.fit(data, f"y ~ {terms}"))


def test_longitude_is_meaningless_at_the_pole(quality: Quality) -> None:
    rng = np.random.default_rng(32)
    data = sample(GLOBE, rng, 400)
    data["y"] = globe(data) + rng.normal(0, 0.3, 400)
    pole = pd.DataFrame({"lat": 90.0, "lon": np.linspace(-180, 180, 13)})
    seam = pd.DataFrame({"lat": np.tile(np.linspace(-80, 80, 9), 2), "lon": np.repeat([-180.0, 180.0], 9)})
    for method in ("sobolev", "harmonic"):
        model = gamfit.fit(data, f"y ~ sphere(lat, lon, k=20, method={method})")
        quality.bar(f"{method}_pole_spread", float(np.ptp(predict(model, pole)["mean"])), most=1e-6)
        ends = predict(model, seam)["mean"].reshape(2, 9)
        quality.bar(f"{method}_seam_gap", float(np.abs(ends[0] - ends[1]).max()), most=1e-6)


def test_anchored_ends_share_a_value(quality: Quality) -> None:
    rng = np.random.default_rng(39)
    x = rng.uniform(size=300)
    model = gamfit.fit(pd.DataFrame({"x": x, "y": np.sin(PI * x) + rng.normal(0, 0.05, 300)}), "y ~ s(x, bc=anchored, k=15)")
    ends = predict(model, pd.DataFrame({"x": [x.min(), x.max()]}))["mean"]
    quality.bar("end_gap", abs(float(ends[0] - ends[1])), most=0.1)


@pytest.mark.parametrize("period", ["[2*pi, None]", "[2*pi]"])
def test_periodic_margin_wraps_data_beyond_one_period(quality: Quality, period: str) -> None:
    rng = np.random.default_rng(40)
    t, x = rng.uniform(0, 4 * PI, 300), rng.uniform(-1, 1, 300)
    data = pd.DataFrame({"t": t, "x": x, "y": np.cos(t) + 0.3 * x + rng.normal(0, 0.05, 300)})
    model = gamfit.fit(data, f"y ~ te(t, x, bc=['periodic', 'natural'], period={period}, k=6)")
    fitted = predict(model, pd.DataFrame({"t": [PI, 3 * PI], "x": 0.0}))["mean"]
    quality.bar("wrap_gap", abs(float(fitted[0] - fitted[1])), most=1e-4)
    quality.bar("error_at_pi", abs(float(fitted[0]) + 1), most=0.1)


def test_compositional_mean(quality: Quality) -> None:
    """The Aitchison center of real compositions is the closed geometric mean."""
    from quality_harness import dataset

    from gamfit.response_geometry import alr, closure, clr, simplex_frechet_mean

    parts = dataset("skye_afm_lavas.csv")[["A", "F", "M"]].to_numpy(float)
    center = np.exp(np.log(parts).mean(axis=0))
    quality.bar("frechet_mean_error", float(np.abs(simplex_frechet_mean(closure(parts)) - center / center.sum()).max()), most=1e-8)
    logs = np.log(parts)
    quality.bar("clr_error", float(np.abs(clr(parts) - (logs - logs.mean(axis=1, keepdims=True))).max()), most=1e-10)
    quality.bar("alr_error", float(np.abs(alr(parts) - (logs[:, :2] - logs[:, 2:])).max()), most=1e-10)

"""gam's smooths against mgcv's counterparts of the same rank and penalty.

Simulated cases are scored on a grid the fits never saw, against the function
the data came from. Real datasets are scored by cross-validation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from quality_harness import Quality, Split, dataset, fit, folds, predict, replicates, rmse, run_r

PI = np.pi
Truth = Callable[..., np.ndarray]


def mgcv(formula: str, family: str = "gaussian()", more: str = "") -> str:
    return (
        f'm <- gam({formula}, family = {family}, data = train, method = "REML"{more})\n'
        'out$eta <- predict(m, test, type = "link")'
    )


@dataclass(frozen=True)
class Case:
    name: str
    truth: Truth
    noise: float
    n: int
    formula: str
    reference: str
    bar: float
    ranges: tuple[tuple[float, float], ...] = ((0.0, 1.0),)
    replicates: int = 8
    # Share of the first covariate mixed into the others.
    concurvity: float = 0.0
    # Extra training points far from the rest, each with high leverage.
    isolated: tuple[float, ...] = ()


def simulated(case: Case) -> list[Split]:
    names = ["x", "z", "w"][: len(case.ranges)]
    side = {1: 200, 2: 25, 3: 9}[len(case.ranges)]
    axes = [np.linspace(low, high, side) for low, high in case.ranges]
    grid = [axis.ravel() for axis in np.meshgrid(*axes)]
    test = pd.DataFrame(dict(zip(names, grid)))

    def draw(rng: np.random.Generator) -> Split:
        columns = [rng.uniform(low, high, case.n) for low, high in case.ranges]
        columns[1:] = [case.concurvity * columns[0] + (1 - case.concurvity) * column for column in columns[1:]]
        columns[0] = np.append(columns[0], case.isolated)
        train = pd.DataFrame(dict(zip(names, columns)))
        train["y"] = case.truth(*columns) + rng.normal(0.0, case.noise, columns[0].size)
        return Split(train, test, {"mean": case.truth(*grid)})

    return replicates(draw, case.replicates, seed=1)


def sine(x: np.ndarray) -> np.ndarray:
    return np.sin(x)


def half_wave(x: np.ndarray) -> np.ndarray:
    return 0.8 * np.sin(PI * x)


def two_waves(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * PI * x) + 0.4 * np.sin(6 * PI * x)


def damped_wave(x: np.ndarray) -> np.ndarray:
    return 0.5 + np.sin(3 * PI * x) * np.exp(-x * x / 2)


def bumps(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    def bump(a: float, cx: float, cz: float, s: float) -> np.ndarray:
        return a * np.exp(-((x - cx) ** 2 + (z - cz) ** 2) / (2 * s * s))

    return bump(1.0, 0.3, 0.3, 0.15) + bump(0.8, 0.7, 0.6, 0.2) - bump(0.6, 0.4, 0.8, 0.12)


def product_wave(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sin(PI * x) * np.cos(PI * z)


def pure_interaction(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sin(2 * PI * x) * np.cos(2 * PI * z)


def three_way(x: np.ndarray, z: np.ndarray, w: np.ndarray) -> np.ndarray:
    return 0.5 * np.sin(2 * PI * x) + 0.3 * np.cos(2 * PI * z) + 0.4 * np.sin(2 * PI * x) * z * w


def line(x: np.ndarray) -> np.ndarray:
    return 1 + 2 * x


def two_smooths(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sin(2 * PI * x) + (2 * z - 1) ** 2


def smooth_and_surface(x: np.ndarray, z: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.sin(2 * PI * x) + np.sin(PI * z) * np.cos(PI * w)


def drifting_wave(x: np.ndarray) -> np.ndarray:
    return np.sin(1.7 * x) + 0.35 * x


def fast_cylinder(frequency: int) -> Truth:
    return lambda theta, z: np.sin(frequency * theta) * np.cos(PI * z)


def eight_waves(x: np.ndarray) -> np.ndarray:
    return np.sin(16 * PI * x)


def cylinder(theta: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sin(2 * theta) * (1 + z)


def torus(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return np.sin(2 * theta) * np.cos(3 * phi) + np.sin(theta + phi)


CIRCLE = (0.0, 2 * PI)
UNIT = (0.0, 1.0)
CYCLIC = f"cyclic(x, k=12, period_start=0, period_end={2 * PI!r})"
CYLINDER = "te(x, z, boundary=['periodic','clamped'], period=[2*pi, None], k=8)"
TORUS = "te(x, z, boundary=['periodic','periodic'], period=[2*pi, 2*pi], k=9)"
KNOTS = ", knots = list(x = c(0, 2 * pi))"
KNOTS_2D = ", knots = list(x = c(0, 2 * pi), z = c(0, 2 * pi))"

CASES = [
    Case("thin_plate_1d", two_waves, 0.1, 200, "y ~ s(x, bs='tps', k=20)", mgcv("y ~ s(x, bs = 'tp', k = 20)"), 0.06),
    Case("pspline_1d", two_waves, 0.1, 200, "y ~ s(x, bs='ps', k=20)", mgcv("y ~ s(x, bs = 'ps', k = 20)"), 0.06),
    Case("cyclic_1d", sine, 0.1, 100, f"y ~ {CYCLIC}", mgcv("y ~ s(x, bs = 'cc', k = 12)", more=KNOTS), 0.05, (CIRCLE,)),
    Case("duchon_1d_noisy", half_wave, 0.2, 300, "y ~ duchon(x, k=15)", mgcv("y ~ s(x, bs = 'ds', k = 15, m = c(2, 0))"), 0.08),
    Case("duchon_1d_k30", two_waves, 0.07, 300, "y ~ duchon(x, k=30)", mgcv("y ~ s(x, bs = 'ds', k = 30, m = c(2, 0))"), 0.12),
    # The default rank is part of the smoother, so it is compared as shipped.
    Case("duchon_1d_default_n400", two_waves, 0.07, 400, "y ~ duchon(x)", mgcv("y ~ s(x, bs = 'ds', k = 30, m = c(2, 0))"), 0.12),
    Case("duchon_1d_default_n1500", two_waves, 0.07, 1500, "y ~ duchon(x)", mgcv("y ~ s(x, bs = 'ds', k = 30, m = c(2, 0))"), 0.12),
    Case("duchon_1d_eight_waves_k50", eight_waves, 0.1, 500, "y ~ duchon(x, centers=50)", mgcv("y ~ s(x, bs = 'ds', k = 50, m = c(2, 0))"), 0.08),
    Case("duchon_1d_eight_waves_k20", eight_waves, 0.1, 500, "y ~ duchon(x, centers=20)", mgcv("y ~ s(x, bs = 'ds', k = 20, m = c(2, 0))"), 0.75),
    Case("duchon_1d_eight_waves_default", eight_waves, 0.1, 500, "y ~ duchon(x)", mgcv("y ~ s(x, bs = 'ds', m = c(2, 0))"), 0.75),
    Case("matern_nu1.5", damped_wave, 0.08, 160, "y ~ matern(x, nu=1.5, k=18)", mgcv("y ~ s(x, bs = 'gp', k = 18, m = 3)"), 0.045),
    Case("matern_nu2.5", damped_wave, 0.08, 160, "y ~ matern(x, nu=2.5, k=18)", mgcv("y ~ s(x, bs = 'gp', k = 18, m = 4)"), 0.045),
    Case("matern_nu3.5", damped_wave, 0.08, 160, "y ~ matern(x, nu=3.5, k=18)", mgcv("y ~ s(x, bs = 'gp', k = 18, m = 5)"), 0.045),
    Case("thin_plate_2d", product_wave, 0.05, 400, "y ~ s(x, z, bs='tps', k=30)", mgcv("y ~ s(x, z, bs = 'tp', k = 30)"), 0.05, (UNIT, UNIT)),
    Case("duchon_2d_k49", bumps, 0.1, 400, "y ~ duchon(x, z, k=49)", mgcv("y ~ s(x, z, bs = 'ds', k = 49, m = c(2, 0))"), 0.15, (UNIT, UNIT)),
    # power=0 is the thin-plate kernel, which is also mgcv's; the default is cubic.
    Case("duchon_2d_power0", bumps, 0.1, 400, "y ~ duchon(x, z, k=49, power=0)", mgcv("y ~ s(x, z, bs = 'ds', k = 49, m = c(2, 0))"), 0.15, (UNIT, UNIT)),
    Case("duchon_2d_default_n400", bumps, 0.1, 400, "y ~ duchon(x, z)", mgcv("y ~ s(x, z, bs = 'ds', k = 49, m = c(2, 0))"), 0.15, (UNIT, UNIT)),
    Case("duchon_2d_default_n1500", bumps, 0.1, 1500, "y ~ duchon(x, z)", mgcv("y ~ s(x, z, bs = 'ds', k = 49, m = c(2, 0))"), 0.15, (UNIT, UNIT), 4),
    Case("tensor_2d", product_wave, 0.1, 300, "y ~ te(x, z, k=7)", mgcv("y ~ te(x, z, k = 7)"), 0.1, (UNIT, UNIT)),
    Case("tensor_interaction", pure_interaction, 0.1, 400, "y ~ ti(x, z, k=6)", mgcv("y ~ ti(x, z, bs = 'ps', k = 6)"), 0.1, (UNIT, UNIT)),
    Case("tensor_3d", three_way, 0.1, 500, "y ~ te(x, z, w, k=5)", mgcv("y ~ te(x, z, w, k = 5)"), 0.1, (UNIT, UNIT, UNIT), 4),
    Case("thin_plate_linear_truth", line, 0.3, 200, "y ~ s(x, bs='tps', k=20, double_penalty=false)", mgcv("y ~ s(x, bs = 'tp', k = 20)"), 0.06),
    Case("smooth_plus_linear", two_waves, 0.1, 300, "y ~ s(x, bs='cr', k=15) + linear(x)", mgcv("y ~ s(x, bs = 'cr', k = 15) + x"), 0.06),
    Case("isolated_points", drifting_wave, 0.25, 120, "y ~ s(x)", mgcv("y ~ s(x)"), 0.10, isolated=(1.8, 2.4, 3.1, 3.9)),
    Case("concurvity", two_smooths, 0.2, 400, "y ~ s(x, bs='cr', k=10) + s(z, bs='cr', k=10)", mgcv("y ~ s(x, bs = 'cr', k = 10) + s(z, bs = 'cr', k = 10)"), 0.15, (UNIT, UNIT), concurvity=0.8),
    Case("concurvity_default_basis", two_smooths, 0.2, 400, "y ~ s(x) + s(z)", mgcv("y ~ s(x) + s(z)"), 0.15, (UNIT, UNIT), concurvity=0.8),
    Case("smooth_plus_tensor", smooth_and_surface, 0.1, 500, "y ~ s(x) + te(z, w, k=6)", mgcv("y ~ s(x) + te(z, w, k = 6)"), 0.08, (UNIT, UNIT, UNIT), 4),
    Case("cylinder_frequency_4", fast_cylinder(4), 0.1, 576, "y ~ te(x, z, boundary=['periodic','clamped'], period=[2*pi, None], k=12)", mgcv("y ~ te(x, z, bs = c('cc', 'ps'), k = c(12, 12))", more=KNOTS), 0.08, (CIRCLE, UNIT), 4),
    Case("cylinder_frequency_8", fast_cylinder(8), 0.1, 1296, "y ~ te(x, z, boundary=['periodic','clamped'], period=[2*pi, None], k=20)", mgcv("y ~ te(x, z, bs = c('cc', 'ps'), k = c(20, 20))", more=KNOTS), 0.08, (CIRCLE, UNIT), 2),
    Case("cylinder", cylinder, 0.1, 300, f"y ~ {CYLINDER}", mgcv("y ~ te(x, z, bs = c('cc', 'ps'), k = c(8, 8))", more=KNOTS), 0.1, (CIRCLE, UNIT)),
    Case("torus", torus, 0.1, 400, f"y ~ {TORUS}", mgcv("y ~ te(x, z, bs = c('cc', 'cc'), k = c(9, 9))", more=KNOTS_2D), 0.12, (CIRCLE, CIRCLE)),
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_recovers_function(quality: Quality, case: Case) -> None:
    splits = simulated(case)
    gam = [rmse(predict(fit(s, case.formula), s.test)["mean"], s.truth["mean"]) for s in splits]
    reference = [rmse(r["eta"], s.truth["mean"]) for r, s in zip(run_r(case.reference, splits), splits)]
    quality.bar("rmse_to_truth", float(np.mean(gam)), most=case.bar)
    quality.versus("mgcv", "rmse_to_truth", gam, reference)


@dataclass(frozen=True)
class Real:
    name: str
    data: str
    response: str
    formula: str
    reference: str
    least_r2: float


REAL = [
    Real("lidar_pspline", "lidar.csv", "logratio", "s(range, bs='ps', k=15)", "s(range, bs = 'ps', k = 15)", 0.55),
    Real("nottem_cyclic", "nottem_monthly_temp.csv", "temp", "cyclic(month, k=8, period_start=1, period_end=13)", "s(month, bs = 'cc', k = 8)", 0.85),
    Real("quakes_thin_plate", "quakes.csv", "mag", "s(long, lat, bs='tps', k=30) + s(depth)", "s(long, lat, bs = 'tp', k = 30) + s(depth)", 0.0),
    Real("quakes_matern", "quakes.csv", "mag", "matern(long, lat, nu=2.5, k=60)", "s(long, lat, bs = 'gp', k = 60, m = 4)", 0.0),
    Real("zenith_cylinder", "solar_zenith_angle.csv", "sza", "te(doy, tst, boundary=['periodic','clamped'], period=[365.0, None], k=8)", "te(doy, tst, bs = c('cc', 'ps'), k = c(8, 8))", 0.97),
    Real("sleepstudy_factor_smooth", "sleepstudy.csv", "Reaction", "s(Days, Subject, bs='fs', k=8)", "s(Days, Subject, bs = 'fs', k = 8)", 0.55),
]
REAL_KNOTS = {"nottem_cyclic": ", knots = list(month = c(1, 13))", "zenith_cylinder": ", knots = list(doy = c(0, 365))"}


@pytest.mark.parametrize("case", REAL, ids=lambda case: case.name)
def test_predicts_held_out_rows(quality: Quality, case: Real) -> None:
    data = dataset(case.data)
    if "Subject" in data:
        data["Subject"] = "S" + data["Subject"].astype(str)
    if case.name == "zenith_cylinder":
        data = zenith(data)
    splits = folds(data, 5, seed=7)
    script = mgcv(f"{case.response} ~ {case.reference}", more=REAL_KNOTS.get(case.name, ""))
    observed = [s.test[case.response].to_numpy(float) for s in splits]
    fitted = [predict(fit(s, f"{case.response} ~ {case.formula}"), s.test)["mean"] for s in splits]
    gam = [rmse(p, y) for p, y in zip(fitted, observed)]
    reference = [rmse(r["eta"], y) for r, y in zip(run_r(script, splits), observed)]
    pooled = 1 - np.sum((np.concatenate(fitted) - np.concatenate(observed)) ** 2) / np.sum(
        (np.concatenate(observed) - np.concatenate(observed).mean()) ** 2
    )
    quality.bar("held_out_r2", pooled, least=case.least_r2)
    quality.versus("mgcv", "held_out_rmse", gam, reference)


def zenith(data: pd.DataFrame) -> pd.DataFrame:
    """Daylight rows at latitude 20, with mid-month day of year and decimal hour."""
    data = data[(data["latitude"] == 20) & data["sza"].notna()]
    middle = pd.to_datetime("15 " + data["month"] + " 2001", format="%d %b %Y")
    clock = data["tst"].astype(int)
    return pd.DataFrame(
        {
            "doy": middle.dt.dayofyear.to_numpy(float),
            "tst": (clock // 100 + clock % 100 / 60).to_numpy(float),
            "sza": data["sza"].to_numpy(float),
        }
    )


@pytest.mark.parametrize(
    ("formula", "ranges", "truth"),
    [
        (f"y ~ {CYCLIC}", (CIRCLE,), sine),
        (f"y ~ {CYLINDER}", (CIRCLE, UNIT), cylinder),
        (f"y ~ {TORUS}", (CIRCLE, CIRCLE), torus),
    ],
    ids=["circle", "cylinder", "torus"],
)
def test_periodic_axes_close(quality: Quality, formula: str, ranges: tuple[tuple[float, float], ...], truth: Truth) -> None:
    """Both ends of a periodic axis are one point; a clamped axis stays open."""
    case = Case("seam", truth, 0.1, 300, formula, "", 0.0, ranges, 1)
    model = fit(simulated(case)[0], formula)
    along = np.linspace(0.05, 0.95, 9)
    for axis, (low, high) in enumerate(ranges):
        ends = []
        for end in (low, high):
            frame = {name: r[0] + along * (r[1] - r[0]) for name, r in zip(["x", "z"], ranges)}
            frame[["x", "z"][axis]] = np.full(along.size, end)
            ends.append(predict(model, pd.DataFrame(frame))["mean"])
        gap = float(np.abs(ends[0] - ends[1]).max())
        if (low, high) == CIRCLE:
            quality.bar(f"seam_gap_axis{axis}", gap, most=1e-6)
        else:
            quality.bar(f"open_gap_axis{axis}", gap, least=0.5)

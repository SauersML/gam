"""Random effects, factor smooths, shape constraints, spatial and spherical terms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quality_harness import Quality, Split, dataset, fit, folds, predict, replicates, rmse, run_r
from quality_mgcv_smooths import mgcv
from scipy.spatial.transform import Rotation

PI = np.pi
GROUPS = [f"g{i}" for i in range(8)]


def lmer(formula: str) -> str:
    return f"""
  m <- lmer({formula}, data = train, control = lmerControl(check.conv.singular = "ignore"))
  out$eta <- predict(m, newdata = test, allow.new.levels = TRUE)"""


def scam(basis: str) -> str:
    return f'm <- scam(y ~ s(x, k = 12, bs = "{basis}"), data = train); out$eta <- predict(m, newdata = test)'


KRIGING = """
  m <- spatialProcess(as.matrix(train[c("x", "z")]), train$y, cov.args = list(Covariance = "Matern", smoothness = 1.5))
  out$eta <- predict(m, xnew = as.matrix(test[c("x", "z")]))"""


@dataclass(frozen=True)
class Case:
    """A simulated Gaussian model. `effects` draws group effects, if any."""

    name: str
    mean: Callable[[pd.DataFrame, np.ndarray], np.ndarray]
    noise: float
    n: int
    formula: str
    tool: str
    reference: str
    packages: tuple[str, ...]
    bar: float
    kind: str = "group"
    effects: tuple[float, float] = (0.0, 0.0)


def group_line(d: pd.DataFrame, u: np.ndarray) -> np.ndarray:
    i = d["g"].map(GROUPS.index).to_numpy()
    return u[i, 0] + (1.0 + u[i, 1]) * d["x"].to_numpy()


def group_shift(d: pd.DataFrame, u: np.ndarray) -> np.ndarray:
    return np.sin(3 * PI * d["x"].to_numpy()) + u[d["g"].map(GROUPS.index).to_numpy(), 0]


def group_curve(d: pd.DataFrame, u: np.ndarray) -> np.ndarray:
    i = d["g"].map(GROUPS.index).to_numpy()
    return (1 + u[i, 1]) * np.sin(2 * PI * d["x"].to_numpy()) + u[i, 0]


def two_levels(d: pd.DataFrame, u: np.ndarray) -> np.ndarray:
    x = d["x"].to_numpy()
    return np.where(d["g"].isin(GROUPS[:4]), np.sin(6 * PI * x), np.cos(4 * PI * x))


def sphere(d: pd.DataFrame, u: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(d["lat"].to_numpy()), np.radians(d["lon"].to_numpy())
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    return 1.5 * x * y + z**3 - 0.8 * y * z


CASES = [
    Case("random_intercept", group_shift, 0.3, 400, "y ~ s(x) + group(g)", "mgcv", mgcv("y ~ s(x) + s(g, bs = 're')"), ("mgcv",), 0.12, effects=(1.0, 0.0)),
    Case("random_slope", group_line, 0.3, 160, "y ~ x + group(g) + s(x, g, bs='re')", "lme4", lmer("y ~ x + (x || g)"), ("lme4",), 0.12, effects=(0.8, 0.5)),
    Case("factor_smooth_fs", group_curve, 0.2, 500, "y ~ s(x, g, bs='fs')", "mgcv", mgcv("y ~ s(x, g, bs = 'fs')"), ("mgcv",), 0.12, effects=(0.7, 0.4)),
    Case("factor_smooth_sz", group_curve, 0.2, 500, "y ~ s(x) + s(g, x, bs='sz')", "mgcv", mgcv("y ~ s(x) + s(g, x, bs = 'sz')"), ("mgcv",), 0.12, effects=(0.7, 0.4)),
    Case("smooth_by_factor", two_levels, 0.2, 600, "y ~ s(x, by=g2, k=15) + g2", "mgcv", mgcv("y ~ s(x, by = g2, k = 15) + g2"), ("mgcv",), 0.10),
    Case("smooth_by_group_with_intercepts", group_shift, 0.2, 320, "y ~ s(x) + s(x, by=g) + group(g)", "mgcv", mgcv("y ~ s(x) + s(x, by = g) + s(g, bs = 're')"), ("mgcv",), 0.10, effects=(1.0, 0.0)),
    Case("convex", lambda d, u: 0.5 * d["x"].to_numpy() ** 2 - 0.3 * d["x"].to_numpy(), 0.16, 150, "y ~ s(x, k=12, shape=convex)", "scam", scam("cx"), ("scam",), 0.08, "signed"),
    Case("monotone", lambda d, u: 1 / (1 + np.exp(-10 * (d["x"].to_numpy() - 0.5))), 0.15, 200, "y ~ s(x, k=12, shape=monotone_increasing)", "scam", scam("mpi"), ("scam",), 0.07, "unit"),
    Case("kriging", lambda d, u: np.sin(2 * PI * d["x"].to_numpy()) * np.cos(2 * PI * d["z"].to_numpy()), 0.2, 300, "y ~ matern(x, z, nu=1.5, k=60)", "fields", KRIGING, ("fields",), 0.12, "plane"),
    Case("sphere", sphere, 0.2, 400, "y ~ sphere(lat, lon, k=40)", "mgcv", mgcv("y ~ s(lat, lon, bs = 'sos', k = 40)"), ("mgcv",), 0.10, "sphere"),
]


def covariates(kind: str, rng: np.random.Generator, n: int) -> pd.DataFrame:
    if kind == "sphere":
        return pd.DataFrame({"lat": np.degrees(np.arcsin(rng.uniform(-1, 1, n))), "lon": rng.uniform(-180, 180, n)})
    data = pd.DataFrame({"x": rng.uniform(-1 if kind == "signed" else 0, 1, n)})
    if kind == "plane":
        data["z"] = rng.uniform(size=n)
    if kind == "group":
        data["g"] = np.asarray(GROUPS)[np.arange(n) % 8]
        data["g2"] = np.where(np.arange(n) % 8 < 4, "low", "high")
    return data


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_recovers_mean(quality: Quality, case: Case) -> None:
    grid = covariates(case.kind, np.random.default_rng(0), 400)

    def simulate(rng: np.random.Generator) -> Split:
        effects = rng.normal(0, 1, (8, 2)) * case.effects
        train = covariates(case.kind, rng, case.n)
        train["y"] = case.mean(train, effects) + rng.normal(0, case.noise, case.n)
        return Split(train, grid, {"mean": case.mean(grid, effects)})

    splits = replicates(simulate, 8, seed=19)
    models = [fit(s, case.formula) for s in splits]
    gam = [rmse(predict(m, grid)["mean"], s.truth["mean"]) for m, s in zip(models, splits)]
    reference = [rmse(r["eta"], s.truth["mean"]) for r, s in zip(run_r(case.reference, splits, case.packages), splits)]
    quality.bar("rmse_to_truth", float(np.mean(gam)), most=case.bar)
    quality.versus(case.tool, "rmse_to_truth", gam, reference)
    if case.packages == ("scam",):
        line = pd.DataFrame({"x": np.linspace(grid["x"].min(), 1, 400)})
        order = 2 if case.name == "convex" else 1
        least = min(float(np.diff(predict(m, line)["mean"], n=order).min()) for m in models)
        quality.bar("least_shape_difference", least, least=-1e-6)


def test_sphere_is_rotation_invariant(quality: Quality) -> None:
    """Turning the globe turns the fit with it, whatever the axis."""
    rng = np.random.default_rng(20)
    data = covariates("sphere", rng, 300)
    data["y"] = sphere(data, np.empty(0)) + rng.normal(0, 0.2, 300)
    lat, lon = np.radians(data["lat"]), np.radians(data["lon"])
    points = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    x, y, z = Rotation.from_euler("zxz", [77, 65, -20], degrees=True).apply(points).T
    turned = data.assign(lat=np.degrees(np.arcsin(z)), lon=np.degrees(np.arctan2(y, x)))
    fitted = [predict(fit(Split(d, d), "y ~ sphere(lat, lon, k=30, method=harmonic)"), d)["mean"] for d in (data, turned)]
    quality.bar("rotation_change", rmse(*fitted), most=1e-3)


def test_group_deviations_sum_to_zero(quality: Quality) -> None:
    """The curves of an `sz` smooth are deviations: at every x they cancel over the groups."""
    rng = np.random.default_rng(24)
    data = covariates("group", rng, 500)
    data["y"] = group_curve(data, rng.normal(0, 1, (8, 2)) * (0.7, 0.4)) + rng.normal(0, 0.2, 500)
    grid = pd.DataFrame({"x": np.repeat(np.linspace(0, 1, 40), 8), "g": np.tile(GROUPS, 40)})
    fitted = predict(fit(Split(data, grid), "y ~ s(g, x, bs='sz')"), grid)["mean"].reshape(40, 8)
    quality.bar("spread_of_group_mean", float(np.ptp(fitted.mean(axis=1))), most=1e-6)


@dataclass(frozen=True)
class Real:
    name: str
    data: Callable[[], pd.DataFrame]
    response: str
    formula: str
    references: dict[str, tuple[str, tuple[str, ...]]]
    split: Callable[[pd.DataFrame], list[Split]]
    more: dict[str, Any] = field(default_factory=dict)


def sleep() -> pd.DataFrame:
    data = dataset("sleepstudy.csv")
    return pd.DataFrame({"y": data["Reaction"], "days": data["Days"].astype(float), "subject": "S" + data["Subject"].astype(str)})


def forecast(data: pd.DataFrame) -> list[Split]:
    """Train on each subject's first days and predict the rest."""
    return [Split(data[data.days < cut].reset_index(drop=True), data[data.days >= cut].reset_index(drop=True)) for cut in (5, 6, 7, 8)]


def cities() -> pd.DataFrame:
    return dataset("global_major_city_temp.csv")


def bikes() -> pd.DataFrame:
    return dataset("bike_sharing_torus.csv").astype(float)


# `season` is the day of the year.
TORUS = "te(season, hour, period=[365, 24], k=[8, 12])"
REAL = [
    Real(
        "sleepstudy_forecast", sleep, "y", "y ~ days + group(subject) + s(days, subject, bs='re')",
        {"lme4": (lmer("y ~ days + (days || subject)"), ("lme4",))}, forecast,
    ),
    Real(
        "city_temperature", cities, "temp", "temp ~ sphere(lat, lon, k=60)",
        {"mgcv": (mgcv("temp ~ s(lat, lon, bs = 'sos', k = 60)"), ("mgcv",))}, lambda d: folds(d, 5, seed=21),
    ),
    Real(
        "bike_torus", bikes, "log_count", f"log_count ~ {TORUS}",
        {"mgcv": (mgcv("log_count ~ te(season, hour, bs = c('cc', 'cc'), k = c(8, 12))", more=", knots = list(season = c(0, 365), hour = c(0, 24))"), ("mgcv",))},
        lambda d: folds(d, 5, seed=22),
    ),
]


@pytest.mark.parametrize("case", REAL, ids=lambda case: case.name)
def test_predicts_held_out_rows(quality: Quality, case: Real) -> None:
    splits = case.split(case.data())
    observed = [s.test[case.response].to_numpy(float) for s in splits]
    gam = [rmse(predict(fit(s, case.formula), s.test)["mean"], y) for s, y in zip(splits, observed)]
    null = [rmse(np.full(y.size, s.train[case.response].mean()), y) for s, y in zip(splits, observed)]
    quality.bar("rmse_share_of_null", float(np.mean(gam) / np.mean(null)), most=0.9)
    for tool, (body, packages) in case.references.items():
        reference = [rmse(r["eta"], y) for r, y in zip(run_r(body, splits, packages), observed)]
        quality.versus(tool, "held_out_rmse", gam, reference)


def test_gaussian_process_against_exact(quality: Quality) -> None:
    """gam's low-rank Matern smooth against an exact GP with tuned kernel."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    grid = pd.DataFrame({"x": np.linspace(0, 10, 200)})
    truth = grid.x.to_numpy() * np.sin(grid.x.to_numpy()) + grid.x.to_numpy() / 5

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.uniform(0, 10, 150)
        return Split(pd.DataFrame({"x": x, "y": x * np.sin(x) + x / 5 + rng.normal(0, 0.5, 150)}), grid)

    gam, reference = [], []
    for split in replicates(simulate, 8, seed=23):
        gam.append(rmse(predict(fit(split, "y ~ matern(x, nu=2.5, k=30)"), grid)["mean"], truth))
        kernel = ConstantKernel(10.0, (1e-2, 1e4)) * Matern(2.0, (1e-1, 1e2), nu=2.5) + WhiteKernel(0.1, (1e-4, 1e2))
        gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=3, random_state=0)
        reference.append(rmse(gp.fit(split.train[["x"]].to_numpy(), split.train["y"].to_numpy()).predict(grid.to_numpy()), truth))
    quality.bar("rmse_to_truth", float(np.mean(gam)), most=0.25)
    quality.versus("sklearn_gp", "rmse_to_truth", gam, reference)


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
def test_expectiles(quality: Quality, tau: float) -> None:
    """The fitted expectile curve under noise that grows with x."""
    from scipy import optimize, stats

    def balance(e: float) -> float:
        above = stats.norm.pdf(e) - e * stats.norm.sf(e)
        return tau * above - (1 - tau) * (above + e)

    shift = optimize.brentq(balance, -5, 5)
    grid = pd.DataFrame({"x": np.linspace(0, 1, 100)})

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.uniform(size=600)
        return Split(pd.DataFrame({"x": x, "y": np.sin(2 * PI * x) + (0.2 + 0.5 * x) * rng.normal(size=600)}), grid)

    x = grid.x.to_numpy()
    truth = np.sin(2 * PI * x) + (0.2 + 0.5 * x) * shift
    errors = []
    for split in replicates(simulate, 5, seed=24):
        model = fit(split, "y ~ s(x)", family="expectile", expectile_tau=tau)
        errors.append(rmse(predict(model, grid)["mean"], truth))
    quality.bar("rmse_to_truth", float(np.mean(errors)), most=0.12)


def test_transformation_is_calibrated(quality: Quality) -> None:
    """Held-out scores of a conditional transformation model are standard normal."""
    from scipy import stats

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.uniform(size=1000)
        y = rng.gamma(2 + np.cos(2 * PI * x), 1 + 0.8 * np.sin(2 * PI * x))
        data = pd.DataFrame({"x": x, "y": y})
        return Split(data[:750].reset_index(drop=True), data[750:].reset_index(drop=True))

    distances = []
    for split in replicates(simulate, 4, seed=25):
        model = fit(split, "y ~ s(x)", family="transformation-normal")
        scores = np.asarray(model.transformation_score(split.test), float)
        distances.append(float(stats.kstest(scores, "norm").statistic))
    # 1.63 / sqrt(n) is the 1% point of the statistic for one test set.
    quality.bar("ks_distance", float(np.mean(distances)), most=1.63 / np.sqrt(250))


@pytest.mark.parametrize("sample", ["wine_prices", "skewed"])
def test_transformation_normalizes_a_skewed_sample(quality: Quality, sample: str) -> None:
    """Held-out scores against the Yeo-Johnson transformation fitted to the same rows."""
    from scipy import stats

    if sample == "wine_prices":
        data = pd.DataFrame({"y": dataset("wine.csv")["price"].dropna().astype(float)}).reset_index(drop=True)
        splits = folds(data, 3, seed=36)
    else:

        def simulate(rng: np.random.Generator) -> Split:
            y = np.exp(rng.normal(0, 0.8, 600)) + 0.3 * rng.exponential(size=600)
            return Split(pd.DataFrame({"y": y[:400]}), pd.DataFrame({"y": y[400:]}))

        splits = replicates(simulate, 6, seed=37)
    gam, reference = [], []
    for split in splits:
        scores = np.asarray(fit(split, "y ~ 1", family="transformation-normal").transformation_score(split.test), float)
        fitted, power = stats.yeojohnson(split.train["y"].to_numpy())
        other = (stats.yeojohnson(split.test["y"].to_numpy(), power) - fitted.mean()) / fitted.std()
        gam.append(float(stats.kstest(scores, "norm").statistic))
        reference.append(float(stats.kstest(other, "norm").statistic))
    quality.bar("ks_distance", float(np.mean(gam)), most=1.63 / np.sqrt(len(splits[0].test)))
    quality.versus("scipy_yeojohnson", "ks_distance", gam, reference)

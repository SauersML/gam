"""Models of the mean and the noise: gam's `noise_formula` against gamlss,
mgcv's gaulss and gamboostLSS, each with its own smoothness selection.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quality_families import beta, gamma, logistic, negbin, tweedie
from quality_harness import (
    Quality,
    Split,
    dataset,
    fit,
    folds,
    gaussian_crps,
    gaussian_nll,
    predict,
    replicates,
    rmse,
    run_r,
)
from scipy import stats

PI = np.pi
Function = Callable[[pd.DataFrame], np.ndarray]


def gamlss(formula: str, noise: str, family: str = "NO()") -> str:
    return f"""
  m <- gamlss({formula}, sigma.formula = {noise}, family = {family}, data = train,
              control = gamlss.control(n.cyc = 200, trace = FALSE))
  out$mu <- predict(m, what = "mu", newdata = test, type = "response", data = train)
  out$sigma <- predict(m, what = "sigma", newdata = test, type = "response", data = train)"""


def gaulss(formula: str, noise: str) -> str:
    return f"""
  m <- gam(list({formula}, {noise}), family = gaulss(), data = train, method = "REML")
  p <- predict(m, test, type = "response")
  out$mu <- p[, 1]; out$sigma <- 1 / p[, 2]"""


BOOST = """
  m <- gamboostLSS(y ~ bbs(x, df = 4), data = train, families = GaussianLSS(),
                   control = boost_control(mstop = 600, nu = 0.1))
  risk <- cvrisk(m, folds = cv(model.weights(m), type = "kfold", B = 5), papply = lapply, trace = FALSE,
                 grid = make.grid(max = c(mu = 600, sigma = 600), length.out = 6, min = 20))
  mstop(m) <- mstop(risk)
  out$mu <- predict(m, newdata = test, parameter = "mu", type = "response")
  out$sigma <- predict(m, newdata = test, parameter = "sigma", type = "response")"""


@dataclass(frozen=True)
class Case:
    name: str
    mu: Function
    sigma: Function
    formula: str
    noise: str
    tool: str
    reference: str
    packages: tuple[str, ...]
    mu_bar: float
    log_sigma_bar: float
    n: int = 200
    covariates: dict[str, tuple[float, float]] = field(default_factory=lambda: {"x": (0.0, 1.0)})
    groups: bool = False
    replicates: int = 8


def by_group(a: Callable[[np.ndarray], np.ndarray], b: Callable[[np.ndarray], np.ndarray]) -> Function:
    return lambda d: np.where(d["group"] == "A", a(d["x"].to_numpy()), b(d["x"].to_numpy()))


CIRCLE = {"x": (0.0, 2 * PI)}
SQUARE = {"x": (0.0, 1.0), "z": (0.0, 1.0)}
WRAP = f"s(x, bs='cyclic', period_start=0, period_end={2 * PI!r})"

CASES = [
    Case(
        "smooth", lambda d: np.sin(2 * PI * d.x), lambda d: np.exp(-1.5 + 0.8 * np.sin(2 * PI * d.x)),
        "y ~ s(x)", "s(x)", "gamlss", gamlss("y ~ pb(x)", "~ pb(x)"), ("gamlss",), 0.10, 0.25,
    ),
    # Both formulas smooth x, so the two thin plates share their centres.
    Case(
        "thin_plate", lambda d: np.sin(2 * PI * d.x), lambda d: np.exp(-2.5 + 0.8 * d.x),
        "y ~ s(x, bs='tps')", "s(x, bs='tps')", "mgcv", gaulss("y ~ s(x, bs = 'tp')", "~ s(x, bs = 'tp')"), ("mgcv",), 0.05, 0.25,
    ),
    Case(
        "smooth_boosted", lambda d: np.sin(2 * PI * d.x), lambda d: np.exp(-0.5 + 0.8 * d.x),
        "y ~ s(x)", "s(x)", "gamboostLSS", BOOST, ("gamboostLSS",), 0.30, 0.25, replicates=3,
    ),
    Case(
        "additive", lambda d: np.sin(2 * PI * d.x) + np.cos(2 * PI * d.z), lambda d: 0.1 + 0.1 * np.sin(PI * d.x) + 0.05 * d.z,
        "y ~ s(x) + s(z)", "s(x) + s(z)", "mgcv", gaulss("y ~ s(x) + s(z)", "~ s(x) + s(z)"), ("mgcv",), 0.10, 0.30, covariates=SQUARE,
    ),
    Case(
        "tensor", lambda d: np.sin(PI * d.x) * np.cos(PI * d.z), lambda d: 0.1 + 0.15 * d.x + 0.1 * d.z,
        "y ~ te(x, z, k=5)", "te(x, z, k=5)", "mgcv", gaulss("y ~ te(x, z, k = 5)", "~ te(x, z, k = 5)"), ("mgcv",), 0.15, 0.30, covariates=SQUARE,
    ),
    Case(
        "cyclic", lambda d: np.sin(d.x) + 0.4 * np.sin(2 * d.x + 0.7), lambda d: 0.15 + 0.07 * np.cos(d.x) + 0.04 * np.cos(2 * d.x - 0.4),
        f"y ~ {WRAP}", WRAP, "gamlss", gamlss("y ~ pbc(x)", "~ pbc(x)"), ("gamlss",), 0.06, 0.30, covariates=CIRCLE,
    ),
    Case(
        "by_group",
        by_group(lambda x: np.sin(2 * PI * x), lambda x: 0.5 + 0.3 * np.sin(3 * PI * x)),
        by_group(lambda x: 0.1 + 0.1 * np.sin(PI * x), lambda x: 0.05 + 0.15 * x),
        "y ~ s(x, by=group) + group", "s(x, by=group) + group",
        "mgcv", gaulss("y ~ s(x, by = group) + group", "~ s(x, by = group) + group"), ("mgcv",), 0.07, 0.25, groups=True,
    ),
]


def frame(case: Case, columns: dict[str, np.ndarray], group: np.ndarray | None) -> pd.DataFrame:
    data = pd.DataFrame(columns)
    if group is not None:
        data["group"] = group
    return data


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_recovers_mean_and_noise(quality: Quality, case: Case) -> None:
    side = 100 if len(case.covariates) == 1 else 15
    axes = np.meshgrid(*(np.linspace(low, high, side) for low, high in case.covariates.values()))
    columns = {name: axis.ravel() for name, axis in zip(case.covariates, axes)}
    size = axes[0].size
    if case.groups:
        columns = {name: np.tile(values, 2) for name, values in columns.items()}
    grid = frame(case, columns, np.repeat(["A", "B"], size) if case.groups else None)

    def simulate(rng: np.random.Generator) -> Split:
        drawn = {name: rng.uniform(low, high, case.n) for name, (low, high) in case.covariates.items()}
        train = frame(case, drawn, np.where(np.arange(case.n) % 2 == 0, "A", "B") if case.groups else None)
        train["y"] = rng.normal(case.mu(train), case.sigma(train))
        return Split(train, grid)

    splits = replicates(simulate, case.replicates, seed=4)
    mu, log_sigma = np.asarray(case.mu(grid)), np.log(np.asarray(case.sigma(grid)))
    gam = [predict(fit(s, case.formula, family="gaussian", noise_formula=case.noise), grid) for s in splits]
    reference = run_r(case.reference, splits, case.packages)
    errors = {
        "mu": ([rmse(p["mean"], mu) for p in gam], [rmse(r["mu"], mu) for r in reference], case.mu_bar),
        "log_sigma": (
            [rmse(np.log(p["noise_scale"]), log_sigma) for p in gam],
            [rmse(np.log(r["sigma"]), log_sigma) for r in reference],
            case.log_sigma_bar,
        ),
    }
    for name, (ours, theirs, bar) in errors.items():
        quality.bar(f"{name}_rmse_to_truth", float(np.mean(ours)), most=bar)
        quality.versus(case.tool, f"{name}_rmse_to_truth", ours, theirs)


@dataclass(frozen=True)
class Real:
    name: str
    data: str
    response: str
    formula: str
    noise: str
    gamlss: tuple[str, str]
    gaulss: tuple[str, str] | None


REAL = [
    Real("gagurine", "gagurine.csv", "GAG", "GAG ~ s(Age)", "s(Age)", ("GAG ~ pb(Age)", "~ pb(Age)"), ("GAG ~ s(Age)", "~ s(Age)")),
    Real("lidar", "lidar.csv", "logratio", "logratio ~ s(range)", "s(range)", ("logratio ~ pb(range)", "~ pb(range)"), ("logratio ~ s(range)", "~ s(range)")),
    Real(
        "nottem", "nottem_monthly_temp.csv", "temp",
        "temp ~ s(month, bs='cyclic', period_start=0.5, period_end=12.5)", "s(month, bs='cyclic', period_start=0.5, period_end=12.5)",
        ("temp ~ pbc(month)", "~ pbc(month)"), None,
    ),
]


@pytest.mark.parametrize("case", REAL, ids=lambda case: case.name)
def test_predictive_distribution(quality: Quality, case: Real) -> None:
    """Held-out log score, CRPS and calibration of the predicted density."""
    data = dataset(case.data)
    used = [name for name in data if name in f"{case.formula} "]
    splits = folds(data[used], 5, seed=5)
    observed = [s.test[case.response].to_numpy(float) for s in splits]
    gam = [predict(fit(s, case.formula, family="gaussian", noise_formula=case.noise), s.test) for s in splits]
    nll = [gaussian_nll(y, p["mean"], p["noise_scale"]) for y, p in zip(observed, gam)]
    crps = [gaussian_crps(y, p["mean"], p["noise_scale"]) for y, p in zip(observed, gam)]
    constant = [
        gaussian_nll(y, p["mean"], float(np.std(s.train[case.response] - predict(fit(s, case.formula), s.train)["mean"])))
        for y, p, s in zip(observed, gam, splits)
    ]
    quality.versus("constant_noise", "held_out_nll", nll, constant, scale="difference")
    # The probability integral transform of held-out rows is uniform.
    pit = np.concatenate([stats.norm.cdf(y, p["mean"], p["noise_scale"]) for y, p in zip(observed, gam)])
    quality.bar("pit_mean", abs(float(pit.mean()) - 0.5), most=0.05)
    quality.bar("pit_spread", abs(float(pit.std()) / np.sqrt(1 / 12) - 1), most=0.15)
    tools = {"gamlss": run_r(gamlss(*case.gamlss), splits, ["gamlss"])}
    if case.gaulss is not None:
        tools["mgcv"] = run_r(gaulss(*case.gaulss), splits)
    for tool, reference in tools.items():
        quality.versus(tool, "held_out_nll", nll, [gaussian_nll(y, r["mu"], r["sigma"]) for y, r in zip(observed, reference)], scale="difference")
        quality.versus(tool, "held_out_crps", crps, [gaussian_crps(y, r["mu"], r["sigma"]) for y, r in zip(observed, reference)])


@dataclass(frozen=True)
class Dispersion:
    """A non-Gaussian family whose dispersion depends on x.

    `sd` turns gamlss's (mu, sigma) into the standard deviation of a response,
    the quantity gam reports as `noise_scale`.
    """

    name: str
    family: dict[str, Any]
    gamlss: str
    draw: Callable[[np.random.Generator, np.ndarray, np.ndarray], np.ndarray]
    level: float
    dispersion: Callable[[np.ndarray], np.ndarray]
    truth_sd: Callable[[np.ndarray, np.ndarray], np.ndarray]
    sd: Callable[[np.ndarray, np.ndarray], np.ndarray]
    inverse: Callable[[np.ndarray], np.ndarray] = np.exp


DISPERSION = [
    # gamma: Var = mu^2 / shape; gamlss GA has Var = sigma^2 mu^2.
    Dispersion(
        "gamma", {"family": "gamma"}, "GA()", lambda rng, eta, d: gamma(rng, eta, d), 1.0, lambda x: np.exp(1.0 + 1.2 * x),
        lambda mu, d: mu / np.sqrt(d), lambda mu, sigma: mu * sigma,
    ),
    # negative binomial: Var = mu + mu^2 / theta; gamlss NBI has sigma = 1 / theta.
    Dispersion(
        "negbin", {"family": "negative-binomial"}, "NBI()", lambda rng, eta, d: negbin(rng, eta, d), 1.8, lambda x: np.exp(0.4 + 1.4 * x),
        lambda mu, d: np.sqrt(mu + mu**2 / d), lambda mu, sigma: np.sqrt(mu + sigma * mu**2),
    ),
    # beta: Var = mu (1 - mu) / (1 + phi); gamlss BE has Var = sigma^2 mu (1 - mu).
    Dispersion(
        "beta", {"family": "beta"}, "BE()", lambda rng, eta, d: beta(rng, eta, d), 0.0, lambda x: np.exp(2.0 + 1.2 * x),
        lambda mu, d: np.sqrt(mu * (1 - mu) / (1 + d)), lambda mu, sigma: sigma * np.sqrt(mu * (1 - mu)), logistic,
    ),
]


@pytest.mark.parametrize("case", DISPERSION, ids=lambda case: case.name)
def test_recovers_dispersion(quality: Quality, case: Dispersion) -> None:
    grid = pd.DataFrame({"x": np.linspace(0, 1, 100)})
    mu = case.inverse(case.level + 0.6 * np.sin(2 * PI * grid.x.to_numpy()))
    log_sd = np.log(case.truth_sd(mu, case.dispersion(grid.x.to_numpy())))

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.uniform(size=500)
        eta = case.level + 0.6 * np.sin(2 * PI * x)
        return Split(pd.DataFrame({"x": x, "y": case.draw(rng, eta, case.dispersion(x))}), grid)

    splits = replicates(simulate, 8, seed=6)
    gam = [predict(fit(s, "y ~ s(x)", noise_formula="s(x)", **case.family), grid) for s in splits]
    reference = run_r(gamlss("y ~ pb(x)", "~ pb(x)", case.gamlss), splits, ["gamlss"])
    ours, theirs = [rmse(np.log(p["mean"]), np.log(mu)) for p in gam], [rmse(np.log(r["mu"]), np.log(mu)) for r in reference]
    quality.bar("log_mu_rmse_to_truth", float(np.mean(ours)), most=0.12)
    quality.versus("gamlss", "log_mu_rmse_to_truth", ours, theirs)
    ours = [rmse(np.log(p["noise_scale"]), log_sd) for p in gam]
    theirs = [rmse(np.log(case.sd(r["mu"], r["sigma"])), log_sd) for r in reference]
    quality.bar("log_sd_rmse_to_truth", float(np.mean(ours)), most=0.20)
    quality.versus("gamlss", "log_sd_rmse_to_truth", ours, theirs)


def test_recovers_tweedie_dispersion(quality: Quality) -> None:
    """No R package fits this model by penalized likelihood, so truth decides."""
    grid = pd.DataFrame({"x": np.linspace(0, 1, 100)})
    mu = np.exp(1 + 0.6 * np.sin(2 * PI * grid.x.to_numpy()))
    log_sd = 0.5 * np.log(np.exp(-0.5 + 1.2 * grid.x.to_numpy()) * mu**1.5)

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.uniform(size=800)
        y = tweedie(rng, 1 + 0.6 * np.sin(2 * PI * x), 1.5, np.exp(-0.5 + 1.2 * x))
        return Split(pd.DataFrame({"x": x, "y": y}), grid)

    fits = [predict(fit(s, "y ~ s(x)", family="tweedie(p=1.5)", noise_formula="s(x)"), grid) for s in replicates(simulate, 8, seed=7)]
    quality.bar("log_mu_rmse_to_truth", float(np.mean([rmse(np.log(p["mean"]), np.log(mu)) for p in fits])), most=0.15)
    quality.bar("log_sd_rmse_to_truth", float(np.mean([rmse(np.log(p["noise_scale"]), log_sd) for p in fits])), most=0.20)


@pytest.mark.parametrize("data", ["simulated", "prostate"])
def test_refuses_smooth_scale_for_single_trials(quality: Quality, data: str) -> None:
    """0/1 outcomes identify only location over scale, so a smooth scale is refused."""
    if data == "prostate":
        frame, terms = dataset("prostate.csv"), "s(pc1, bs='tps') + s(pc2, bs='tps')"
    else:
        rng = np.random.default_rng(33)
        x = rng.uniform(-2, 2, 100)
        frame, terms = pd.DataFrame({"x": x, "y": rng.binomial(1, logistic(0.7 * np.sin(x)))}), "s(x, bs='tps')"
    with pytest.raises(Exception, match="identify only the composite"):
        fit(Split(frame, frame), f"y ~ {terms}", family="binomial", noise_formula=terms)
    quality.bar("refused", 1.0, least=1.0)

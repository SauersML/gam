"""Response families: recovery of a known mean, and held-out prediction.

mgcv fits the same formula with the same family and REML. On real data the
other tools choose their own smoothing with the tuning their documentation
recommends.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quality_harness import (
    DATASETS,
    Quality,
    Split,
    auc,
    dataset,
    fit,
    folds,
    gamma_deviance,
    lean,
    log_loss,
    noise,
    poisson_deviance,
    predict,
    replicates,
    rmse,
    run_r,
)
from quality_mgcv_smooths import mgcv
from scipy import stats

PI = np.pi
Draw = Callable[[np.random.Generator, np.ndarray], np.ndarray]


def logistic(eta: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-eta))


def poisson(rng: np.random.Generator, eta: np.ndarray) -> np.ndarray:
    return rng.poisson(np.exp(eta))


def gamma(rng: np.random.Generator, eta: np.ndarray, shape: float = 4.0) -> np.ndarray:
    return rng.gamma(shape, np.exp(eta) / shape)


def negbin(rng: np.random.Generator, eta: np.ndarray, theta: float = 3.0) -> np.ndarray:
    return rng.poisson(rng.gamma(theta, np.exp(eta) / theta))


def tweedie(rng: np.random.Generator, eta: np.ndarray, p: float = 1.5, phi: float = 2.0) -> np.ndarray:
    """Compound Poisson-Gamma with variance phi * mu^p."""
    mu = np.exp(eta)
    counts = rng.poisson(mu ** (2 - p) / (phi * (2 - p)))
    scale = phi * (p - 1) * mu ** (p - 1)
    jumps = rng.gamma(np.where(counts > 0, counts * (2 - p) / (p - 1), 1.0), scale)
    return np.where(counts > 0, jumps, 0.0)


def beta(rng: np.random.Generator, eta: np.ndarray, phi: float = 20.0) -> np.ndarray:
    mu = logistic(eta)
    return np.clip(rng.beta(mu * phi, (1 - mu) * phi), 1e-6, 1 - 1e-6)


def bernoulli(rng: np.random.Generator, eta: np.ndarray) -> np.ndarray:
    return rng.binomial(1, logistic(eta))


def bernoulli_probit(rng: np.random.Generator, eta: np.ndarray) -> np.ndarray:
    return rng.binomial(1, stats.norm.cdf(eta))


def bernoulli_cloglog(rng: np.random.Generator, eta: np.ndarray) -> np.ndarray:
    return rng.binomial(1, -np.expm1(-np.exp(eta)))


def outliers(rng: np.random.Generator, eta: np.ndarray) -> np.ndarray:
    """Gaussian noise with 5% heavy-tailed gross errors."""
    y = eta + rng.normal(0, 0.3, eta.size)
    hit = rng.choice(eta.size, eta.size // 20, replace=False)
    y[hit] += 5 * rng.standard_t(1.5, hit.size)
    return y


@dataclass(frozen=True)
class Family:
    name: str
    draw: Draw
    options: dict[str, Any]
    reference: str
    level: float
    tensor_bar: float
    additive_bar: float
    n: int = 300


FAMILIES = [
    Family("poisson", poisson, {"family": "poisson"}, "poisson()", 1.0, 0.30, 0.20),
    Family("gamma", gamma, {"family": "gamma"}, "Gamma(link = 'log')", 2.0, 0.30, 0.20),
    Family("negbin", negbin, {"family": "negative-binomial"}, "nb()", 2.0, 0.35, 0.25),
    Family("tweedie", tweedie, {"family": "tweedie(p=1.5)"}, "Tweedie(p = 1.5, link = 'log')", 2.0, 0.40, 0.30),
    Family("beta", beta, {"family": "beta"}, "betar(link = 'logit')", 0.0, 0.20, 0.15),
    Family("binomial_logit", bernoulli, {"family": "binomial", "link": "logit"}, "binomial()", 0.0, 0.50, 0.40, 1000),
    Family("binomial_probit", bernoulli_probit, {"family": "binomial", "link": "probit"}, "binomial(link = 'probit')", 0.0, 0.40, 0.30, 1000),
    Family("binomial_cloglog", bernoulli_cloglog, {"family": "binomial", "link": "cloglog"}, "binomial(link = 'cloglog')", -0.5, 0.40, 0.30, 1000),
    Family("student_t", outliers, {"family": "student-t"}, "scat()", 0.0, 0.15, 0.12),
]


def interaction(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sin(PI * x) * np.cos(PI * z)


def additive(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return 0.7 * np.sin(2 * PI * x) + 0.4 * np.cos(PI * z)


@pytest.mark.parametrize("name", ["gamma", "tweedie"])
def test_default_smooth_recovers_curve(quality: Quality, name: str) -> None:
    """The default smooth neither spends the whole basis nor bends at the boundary."""
    family = next(one for one in FAMILIES if one.name == name)
    grid = pd.DataFrame({"x": np.linspace(0, 1, 200)})
    target = 0.5 + np.sin(2 * PI * grid["x"].to_numpy())

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.uniform(size=1500)
        return Split(pd.DataFrame({"x": x, "y": family.draw(rng, 0.5 + np.sin(2 * PI * x))}), grid)

    splits = replicates(simulate, 8, seed=38)
    gam = [rmse(predict(fit(s, "y ~ s(x)", **family.options), grid)["eta"], target) for s in splits]
    reference = [rmse(r["eta"], target) for r in run_r(mgcv("y ~ s(x)", family.reference), splits)]
    quality.bar("eta_rmse_to_truth", float(np.mean(gam)), most=0.12)
    quality.versus("mgcv", "eta_rmse_to_truth", gam, reference)


@pytest.mark.parametrize("shape", ["tensor", "additive"])
@pytest.mark.parametrize("family", FAMILIES, ids=lambda family: family.name)
def test_recovers_linear_predictor(quality: Quality, family: Family, shape: str) -> None:
    surface = interaction if shape == "tensor" else additive
    terms = "te(x, z, k=7)" if shape == "tensor" else "s(x, k=10) + s(z, k=10)"
    side = np.linspace(0, 1, 25)
    grid = pd.DataFrame({"x": np.repeat(side, 25), "z": np.tile(side, 25)})
    target = family.level + surface(grid["x"].to_numpy(), grid["z"].to_numpy())

    def simulate(rng: np.random.Generator) -> Split:
        x, z = rng.uniform(size=(2, family.n))
        y = family.draw(rng, family.level + surface(x, z))
        return Split(pd.DataFrame({"x": x, "z": z, "y": y}), grid)

    splits = replicates(simulate, 8, seed=2)
    gam = [rmse(predict(fit(s, f"y ~ {terms}", **family.options), grid)["eta"], target) for s in splits]
    reference = [rmse(r["eta"], target) for r in run_r(mgcv(f"y ~ {terms}", family.reference), splits)]
    quality.bar("eta_rmse_to_truth", float(np.mean(gam)), most=getattr(family, f"{shape}_bar"))
    quality.versus("mgcv", "eta_rmse_to_truth", gam, reference)


def test_exposure_offset(quality: Quality) -> None:
    """A log-exposure offset enters the fit with coefficient one."""
    grid = pd.DataFrame({"x": np.linspace(0, 1, 200), "log_e": 0.0})
    target = np.sin(2 * PI * grid["x"].to_numpy())

    def simulate(rng: np.random.Generator) -> Split:
        x, log_e = rng.uniform(size=300), rng.normal(0, 1, 300)
        y = rng.poisson(np.exp(np.sin(2 * PI * x) + log_e))
        return Split(pd.DataFrame({"x": x, "log_e": log_e, "y": y}), grid)

    splits = replicates(simulate, 8, seed=3)
    gam = [rmse(predict(fit(s, "y ~ s(x, k=10)", family="poisson", offset="log_e"), grid)["eta"], target) for s in splits]
    reference = [rmse(r["eta"], target) for r in run_r(mgcv("y ~ s(x, k = 10) + offset(log_e)", "poisson()"), splits)]
    quality.bar("eta_rmse_to_truth", float(np.mean(gam)), most=0.2)
    quality.versus("mgcv", "eta_rmse_to_truth", gam, reference)


@dataclass(frozen=True)
class Real:
    name: str
    data: Callable[[], pd.DataFrame]
    response: str
    terms: str
    options: dict[str, Any]
    reference: str
    loss: Callable[[np.ndarray, np.ndarray], float]
    null_share: float
    reference_terms: str = field(default="")


def crabs() -> pd.DataFrame:
    return dataset("crabs.csv")[["FL", "RW", "CW"]]


def visits() -> pd.DataFrame:
    data = dataset("badhealth.csv")
    return pd.DataFrame(
        {
            "numvisit": data["numvisit"],
            "age": data["age"].astype(float),
            "health": np.where(data["badh"] == 1, "bad", "good"),
        }
    )


REAL = [
    Real("crabs_gamma", crabs, "CW", "te(FL, RW, k=5)", {"family": "gamma"}, "Gamma(link = 'log')", gamma_deviance, 0.5),
    Real("visits_poisson", visits, "numvisit", "s(age) + health", {"family": "poisson"}, "poisson()", poisson_deviance, 0.97),
    Real("visits_poisson_by", visits, "numvisit", "s(age, by=health) + health", {"family": "poisson"}, "poisson()", poisson_deviance, 0.97),
    Real("visits_negbin", visits, "numvisit", "s(age) + health", {"family": "negative-binomial"}, "nb()", poisson_deviance, 0.97),
    Real("visits_tweedie", visits, "numvisit", "s(age) + health", {"family": "tweedie(p=1.5)"}, "Tweedie(p = 1.5, link = 'log')", poisson_deviance, 0.97),
]


@pytest.mark.parametrize("case", REAL, ids=lambda case: case.name)
def test_predicts_held_out_rows(quality: Quality, case: Real) -> None:
    splits = folds(case.data(), 5, seed=11)
    observed = [s.test[case.response].to_numpy(float) for s in splits]
    formula = f"{case.response} ~ {case.terms}"
    gam = [case.loss(y, predict(fit(s, formula, **case.options), s.test)["mean"]) for s, y in zip(splits, observed)]
    null = [case.loss(y, np.full(y.size, s.train[case.response].mean())) for s, y in zip(splits, observed)]
    reference = [case.loss(y, np.exp(r["eta"])) for r, y in zip(run_r(mgcv(formula, case.reference), splits), observed)]
    quality.bar("deviance_share_of_null", float(np.sum(gam) / np.sum(null)), most=case.null_share)
    quality.versus("mgcv", "held_out_deviance", gam, reference)


def test_recovers_probability_by_age(quality: Quality) -> None:
    """The reported probability is a posterior mean: near the truth, and with an honest band."""
    ages = pd.read_csv(DATASETS / "haberman.csv", header=None)[0].astype(float)
    data = pd.DataFrame({"age": ages})
    truth = logistic(1.4 * np.sin((ages.to_numpy() - 30) / 13) - 0.9)
    splits = replicates(lambda rng: Split(data.assign(y=rng.binomial(1, truth)), data), 25, seed=39)
    gam = [predict(fit(s, "y ~ s(age)", family="binomial"), data, interval=0.95) for s in splits]
    ours = [rmse(p["posterior_mean"], truth) for p in gam]
    body = """
  m <- gam(y ~ s(age), family = binomial(), data = train, method = "REML")
  p <- predict(m, test, se.fit = TRUE, unconditional = TRUE)
  out$p <- plogis(p$fit); out$low <- plogis(p$fit - 1.96 * p$se.fit); out$high <- plogis(p$fit + 1.96 * p$se.fit)"""
    mgcv_fits = run_r(body, splits)
    theirs = [rmse(r["p"], truth) for r in mgcv_fits]
    quality.bar("rmse_share_of_range", float(np.mean(ours) / np.ptp(truth)), most=0.25)
    bands = [(p["posterior_mean_lower"], p["posterior_mean_upper"]) for p in gam]
    quality.bar("coverage", float(np.mean([np.mean((low <= truth) & (truth <= high)) for low, high in bands])), least=0.80)
    shift = [lean(truth, *band) - lean(truth, r["low"], r["high"]) for band, r in zip(bands, mgcv_fits)]
    quality.bar("lean_beyond_mgcv", abs(float(np.mean(shift))), most=noise(shift) + 0.01)
    quality.versus("mgcv", "probability_rmse_to_truth", ours, theirs)


@pytest.mark.parametrize("source", ["simulated", "visits"])
def test_counts_against_boosted_gam(quality: Quality, source: str) -> None:
    """Poisson smooths against InterpretML's boosted GAM with the Poisson objective."""
    from interpret.glassbox import ExplainableBoostingRegressor

    def simulate(rng: np.random.Generator) -> Split:
        x, z = rng.uniform(0, 10, (2, 250))
        mean = np.exp(0.5 + 0.2 * np.sin(PI * x / 5) + 0.15 * np.cos(PI * z / 5))
        data = pd.DataFrame({"x": x, "z": z, "y": rng.poisson(mean)})
        return Split(data[:175], data[175:], {"mean": mean[175:]})

    if source == "simulated":
        splits, terms = replicates(simulate, 25, seed=40), "s(x, k=6) + s(z, k=6)"
        target = [s.truth["mean"] for s in splits]
    else:
        data = dataset("badhealth.csv").rename(columns={"numvisit": "y"})[["age", "badh", "y"]].astype(float)
        splits, terms = folds(data, 5, seed=41), "s(age, k=6) + badh"
        target = [s.test["y"].to_numpy() for s in splits]
    gam = [predict(fit(s, f"y ~ {terms}", family="poisson"), s.test)["posterior_mean"] for s in splits]
    boosted = []
    for s in splits:
        model = ExplainableBoostingRegressor(objective="poisson_deviance", interactions=0, random_state=0)
        model.fit(s.train.drop(columns="y").to_numpy(), s.train["y"].to_numpy())
        boosted.append(np.clip(model.predict(s.test.drop(columns="y").to_numpy()), 1e-8, None))
    losses = {name: [poisson_deviance(y, p) for y, p in zip(target, each)] for name, each in (("gam", gam), ("ebm", boosted))}
    null = [poisson_deviance(y, np.full(y.size, s.train["y"].mean())) for y, s in zip(target, splits)]
    quality.bar("deviance_share_of_constant", float(np.sum(losses["gam"]) / np.sum(null)), most=0.97)
    quality.versus("ebm", "deviance", losses["gam"], losses["ebm"])


def test_classifies_prostate(quality: Quality) -> None:
    """Held-out log loss and AUC against mgcv, pyGAM, a boosted GAM and a GLM."""
    from interpret.glassbox import ExplainableBoostingClassifier
    from pygam import LogisticGAM, s
    from sklearn.linear_model import LogisticRegression

    splits = folds(dataset("prostate.csv")[["pc1", "pc2", "y"]], 5, seed=13)
    formula = "y ~ s(pc1, k=5) + s(pc2, k=5)"
    probability: dict[str, list[np.ndarray]] = {
        "gam": [predict(fit(f, formula, family="binomial", link="logit"), f.test)["mean"] for f in splits],
        "mgcv": [logistic(r["eta"]) for r in run_r(mgcv(formula, "binomial()"), splits)],
    }
    for name, make in {
        "pygam": lambda x, y: LogisticGAM(s(0) + s(1)).gridsearch(x, y, progress=False),
        "ebm": lambda x, y: ExplainableBoostingClassifier(interactions=0, random_state=0).fit(x, y),
        "sklearn": lambda x, y: LogisticRegression(max_iter=1000).fit(x, y),
    }.items():
        probability[name] = []
        for f in splits:
            model = make(f.train[["pc1", "pc2"]].to_numpy(), f.train["y"].to_numpy())
            p = np.asarray(model.predict_proba(f.test[["pc1", "pc2"]].to_numpy()), float)
            probability[name].append(p if p.ndim == 1 else p[:, 1])
    observed = [f.test["y"].to_numpy() for f in splits]
    losses = {name: [log_loss(y, p) for y, p in zip(observed, ps)] for name, ps in probability.items()}
    areas = {name: [auc(y, p) for y, p in zip(observed, ps)] for name, ps in probability.items()}
    quality.bar("held_out_auc", float(np.mean(areas["gam"])), least=0.62)
    for name in ("mgcv", "pygam", "ebm", "sklearn"):
        quality.versus(name, "held_out_log_loss", losses["gam"], losses[name], scale="difference")
        quality.versus(name, "held_out_auc", areas["gam"], areas[name], scale="score")

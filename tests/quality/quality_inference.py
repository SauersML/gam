"""Uncertainty: intervals, standard errors and posterior draws."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quality_families import bernoulli, gamma, logistic, negbin, poisson
from quality_harness import Quality, Split, fit, interval_score, predict, replicates, rmse, run_r

PI = np.pi


@dataclass(frozen=True)
class Case:
    name: str
    draw: Callable[[np.random.Generator, np.ndarray], np.ndarray]
    options: dict[str, Any]
    reference: str
    truth: Callable[[np.ndarray], np.ndarray]
    k: int
    n: int
    level: float = 0.95


def gaussian(rng: np.random.Generator, eta: np.ndarray) -> np.ndarray:
    return rng.normal(eta, 0.3)


CASES = [
    Case("gaussian_95", gaussian, {}, "gaussian()", lambda x: np.sin(2 * PI * x) + 0.5 * x, 10, 200),
    Case("gaussian_90_wiggly", gaussian, {}, "gaussian()", lambda x: np.sin(6 * PI * x), 25, 500, 0.90),
    Case("binomial_95", bernoulli, {"family": "binomial"}, "binomial()", lambda x: 1.5 * np.sin(2 * PI * x), 15, 600),
    Case("poisson_95", poisson, {"family": "poisson"}, "poisson()", lambda x: 1 + np.sin(2 * PI * x), 15, 300),
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_smooth_intervals(quality: Quality, case: Case) -> None:
    """Coverage of the true curve, and sharpness against mgcv's intervals.

    Both tools use the covariance that accounts for smoothing-parameter
    uncertainty, and both intervals are formed on the link scale. gam's own
    interval for the mean has to cover as well.
    """
    grid = pd.DataFrame({"x": np.linspace(0.02, 0.98, 97)})
    truth = case.truth(grid.x.to_numpy())
    z = {0.90: 1.6448536, 0.95: 1.9599640}[case.level]

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.uniform(size=case.n)
        return Split(pd.DataFrame({"x": x, "y": case.draw(rng, case.truth(x))}), grid)

    splits = replicates(simulate, 40, seed=26)
    body = f"""
  m <- gam(y ~ s(x, k = {case.k}), family = {case.reference}, data = train, method = "REML")
  p <- predict(m, test, se.fit = TRUE, unconditional = TRUE)
  out$eta <- p$fit; out$se <- p$se.fit"""
    ours = [predict(fit(s, f"y ~ s(x, k={case.k})", **case.options), grid, interval=case.level) for s in splits]
    bands = {
        "gam": [(p["eta"], p["linear_predictor_standard_error"]) for p in ours],
        "mgcv": [(r["eta"], r["se"]) for r in run_r(body, splits)],
    }
    mean = {"binomial": logistic, "poisson": np.exp}.get(case.options.get("family", ""), np.asarray)(truth)
    for scale, covered in {
        "link": [np.mean(np.abs(eta - truth) <= z * se) for eta, se in bands["gam"]],
        "mean": [np.mean((p["posterior_mean_lower"] <= mean) & (mean <= p["posterior_mean_upper"])) for p in ours],
    }.items():
        slack = 2.576 * float(np.std(covered, ddof=1)) / np.sqrt(len(covered)) + 0.02
        quality.bar(f"{scale}_coverage_error", abs(float(np.mean(covered)) - case.level), most=slack)
    scores = {tool: [interval_score(truth, eta - z * se, eta + z * se, case.level) for eta, se in each] for tool, each in bands.items()}
    quality.versus("mgcv", "interval_score", scores["gam"], scores["mgcv"])


@pytest.mark.parametrize(
    ("name", "draw", "options", "reference"),
    [
        ("binomial", bernoulli, {"family": "binomial"}, "glm({f}, family = binomial(), data = train)"),
        ("poisson", poisson, {"family": "poisson"}, "glm({f}, family = poisson(), data = train)"),
        ("gamma", gamma, {"family": "gamma"}, "glm({f}, family = Gamma(link = 'log'), data = train)"),
        ("negbin", negbin, {"family": "negative-binomial"}, "MASS::glm.nb({f}, data = train)"),
        ("negbin_given_theta", negbin, {"family": "negative-binomial", "negative_binomial_theta": 3.0}, "glm({f}, family = MASS::negative.binomial(3), data = train)"),
    ],
    ids=lambda value: value if isinstance(value, str) and "(" not in value else "",
)
def test_unpenalized_fit_is_the_glm(quality: Quality, name: str, draw: Any, options: dict[str, Any], reference: str) -> None:
    """Without a penalty the model is a GLM: same estimates, same standard errors."""
    grid = pd.DataFrame({"x": [-1.0, 0.0, 1.0], "z": [0.5, -0.5, 0.0]})

    def simulate(rng: np.random.Generator) -> Split:
        x, z = rng.normal(size=(2, 1000))
        return Split(pd.DataFrame({"x": x, "z": z, "y": draw(rng, 0.5 + 0.6 * x - 0.4 * z)}), grid)

    splits = replicates(simulate, 1, seed=27)
    formula = "y ~ linear(x, double_penalty=false) + linear(z, double_penalty=false)"
    ours = predict(fit(splits[0], formula, **options), grid, interval=0.95)
    # R estimates a dispersion for every family it doesn't know; only the Gamma has one.
    known = "NULL" if name == "gamma" else "1"
    body = f"m <- {reference.format(f='y ~ x + z')}; p <- predict(m, test, se.fit = TRUE, dispersion = {known}); out$eta <- p$fit; out$se <- p$se.fit"
    theirs = run_r(body, splits)[0]
    quality.bar("eta_difference", float(np.abs(ours["eta"] - theirs["eta"]).max()), most=1e-3)
    # The tools differ in the dispersion estimate they plug in.
    quality.bar("relative_se_difference", float(np.abs(ours["linear_predictor_standard_error"] / theirs["se"] - 1).max()), most=0.05)


def test_posterior_draws(quality: Quality) -> None:
    """NUTS intervals against mgcv's Metropolis-Hastings sampler of the same posterior.

    The draws also check what predict() reports without sampling: the posterior
    mean, and the width of the interval at the fitted smoothing parameter.
    """
    grid = pd.DataFrame({"x": np.linspace(0.05, 0.95, 40)})
    truth = 0.3 + 1.2 * np.sin(2 * PI * grid.x.to_numpy())

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.uniform(size=300)
        return Split(pd.DataFrame({"x": x, "y": bernoulli(rng, 0.3 + 1.2 * np.sin(2 * PI * x))}), grid)

    splits = replicates(simulate, 4, seed=28)
    body = """
  m <- gam(y ~ s(x, k = 10), family = binomial(), data = train, method = "REML")
  draws <- gam.mh(m, ns = 5000, burn = 1000, thin = 5, rw.scale = 0.25)$bs
  eta <- predict(m, test, type = "lpmatrix") %*% t(draws)
  out$mean <- rowMeans(plogis(eta))
  out$low <- plogis(apply(eta, 1, quantile, 0.05)); out$high <- plogis(apply(eta, 1, quantile, 0.95))"""
    target, scores, errors, worst, shifts, widths = logistic(truth), [], [], 0.0, [], []
    for index, split in enumerate(splits):
        model = fit(split, "y ~ s(x, k=10)", family="binomial")
        posterior = model.sample(split.train, samples=1000, seed=index)
        worst = max(worst, float(posterior.rhat))
        band = posterior.predict(grid, level=0.90)
        scores.append(interval_score(target, np.asarray(band["posterior_mean_lower"]), np.asarray(band["posterior_mean_upper"]), 0.90))
        errors.append(rmse(np.asarray(band["posterior_mean"]), target))
        direct = predict(model, grid, interval=0.90, covariance_mode="conditional")
        shifts.append(rmse(np.asarray(band["posterior_mean"]), direct["posterior_mean"]))
        drawn = np.asarray(band["posterior_mean_upper"]) - np.asarray(band["posterior_mean_lower"])
        widths.append(float(np.median(drawn / (direct["posterior_mean_upper"] - direct["posterior_mean_lower"]))))
    reference = run_r(body, splits)
    quality.bar("worst_rhat", worst, most=1.05)
    quality.bar("drawn_minus_reported_mean", float(np.mean(shifts)), most=0.01)
    quality.bar("drawn_over_reported_width", abs(float(np.mean(widths)) - 1), most=0.05)
    quality.versus("mgcv_gam.mh", "interval_score", scores, [interval_score(target, r["low"], r["high"], 0.90) for r in reference])
    quality.versus("mgcv_gam.mh", "posterior_mean_rmse", errors, [rmse(r["mean"], target) for r in reference])

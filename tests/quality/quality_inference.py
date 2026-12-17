"""Uncertainty: intervals, standard errors and posterior draws."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quality_families import bernoulli, gamma, logistic, negbin, poisson
from quality_harness import Quality, Split, fit, interval_score, lean, noise, predict, replicates, rmse, run_r
from scipy.special import digamma, polygamma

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
    interval for the mean has to cover as well. Smoothing bias puts the truth on
    one side of the interval more often than on the other, for both tools alike;
    a further lean would be a shifted interval.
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
    gam = [(p["eta"] - z * p["linear_predictor_standard_error"], p["eta"] + z * p["linear_predictor_standard_error"]) for p in ours]
    mgcv = [(r["eta"] - z * r["se"], r["eta"] + z * r["se"]) for r in run_r(body, splits)]
    mean = {"binomial": logistic, "poisson": np.exp}.get(case.options.get("family", ""), np.asarray)(truth)
    for scale, target, bands in (("link", truth, gam), ("mean", mean, [(p["posterior_mean_lower"], p["posterior_mean_upper"]) for p in ours])):
        covered = [float(np.mean((low <= target) & (target <= high))) for low, high in bands]
        quality.bar(f"{scale}_coverage_error", abs(float(np.mean(covered)) - case.level), most=noise(covered) + 0.02)
        shift = [lean(target, *band) - lean(truth, *other) for band, other in zip(bands, mgcv)]
        quality.bar(f"{scale}_lean_beyond_mgcv", abs(float(np.mean(shift))), most=noise(shift) + 0.01)
    quality.versus("mgcv", "interval_score", *([interval_score(truth, *band, case.level) for band in bands] for bands in (gam, mgcv)))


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
    """Draws of a logistic smooth against mgcv's Metropolis-Hastings sampler.

    gam draws this model by Polya-Gamma Gibbs steps, and its draws carry the
    uncertainty of the smoothing parameters, which mgcv's sampler holds fixed.
    They also check what predict() reports by default without sampling: the
    posterior mean, and the width of the interval.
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
        direct = predict(model, grid, interval=0.90)
        shifts.append(rmse(np.asarray(band["posterior_mean"]), direct["posterior_mean"]))
        drawn = np.asarray(band["posterior_mean_upper"]) - np.asarray(band["posterior_mean_lower"])
        widths.append(float(np.median(drawn / (direct["posterior_mean_upper"] - direct["posterior_mean_lower"]))))
    reference = run_r(body, splits)
    quality.bar("worst_rhat", worst, most=1.05)
    quality.bar("drawn_minus_reported_mean", float(np.mean(shifts)), most=0.01)
    quality.bar("drawn_over_reported_width", abs(float(np.mean(widths)) - 1), most=0.05)
    quality.versus("mgcv_gam.mh", "interval_score", scores, [interval_score(target, r["low"], r["high"], 0.90) for r in reference])
    quality.versus("mgcv_gam.mh", "posterior_mean_rmse", errors, [rmse(r["mean"], target) for r in reference])


def test_draws_follow_a_known_posterior(quality: Quality) -> None:
    """Poisson counts in four groups, each with a free log mean, drawn by NUTS.

    Without a penalty the mean of a group with the total c over n rows has a
    Gamma(c, n) posterior. The totals run from 1 to 1000, so the posterior is
    skewed in one direction and thirty times narrower in another.
    """
    totals, rows = np.array([1, 3, 30, 1000]), 50
    rng = np.random.default_rng(44)
    group = np.repeat(np.arange(4), rows)
    counts = np.concatenate([np.bincount(rng.integers(rows, size=total), minlength=rows) for total in totals])
    data = pd.DataFrame({"y": counts, **{f"g{j}": (group == j).astype(float) for j in (1, 2, 3)}})
    terms = " + ".join(f"linear(g{j}, double_penalty=false)" for j in (1, 2, 3))
    model = fit(Split(data, data), f"y ~ {terms}", family="poisson")
    shifts, spreads = [], []
    for seed in range(6):
        draws = model.sample(data, samples=2000, seed=seed)
        beta = np.asarray(draws.samples)
        eta = np.column_stack([beta[:, 0], beta[:, [0]] + beta[:, 1:]])
        shifts.append((eta.mean(axis=0) - digamma(totals) + np.log(rows)) / np.sqrt(polygamma(1, totals)))
        spreads.append(eta.var(axis=0, ddof=1) / polygamma(1, totals))
    # Six runs of about 1,500 effective draws: a mean has the noise 0.01, a variance up to 0.025.
    quality.bar("largest_mean_shift_in_sds", float(np.abs(np.mean(shifts, axis=0)).max()), most=0.05)
    quality.bar("largest_variance_error", float(np.abs(np.mean(spreads, axis=0) - 1).max()), most=0.12)

"""Survival models: recovery of true survival curves, and held-out accuracy.

Every tool returns S(t | x) on the same time grid. gam's penalized baselines
are compared with survreg, flexsurv, rstpm2 and coxph fits of the same model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import gamfit
import numpy as np
import pandas as pd
import pytest
from quality_harness import Quality, Split, concordance, dataset, fit, folds, replicates, require, rmse, run_r
from scipy import stats

PI = np.pi


def unseen(data: pd.DataFrame, times: np.ndarray) -> pd.DataFrame:
    """`data` with its outcome hidden. gam requires the time columns, so they hold the last grid time."""
    return data.assign(t=times[-1], left=times[-1], right=times[-1], event=0)


def curves(model: Any, data: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    """S(t | x), one row per row of `data`: within [0, 1] and never increasing."""
    surface = np.asarray(model.predict(unseen(data, times), time_grid=times).survival, float)
    require(surface.shape == (len(data), times.size) and np.isfinite(surface).all(), "the survival curves are incomplete")
    require(surface.min() >= 0 and surface.max() <= 1, "a survival probability lies outside [0, 1]")
    require(np.diff(surface, axis=1).max(initial=0) <= 1e-9, "a survival curve rises")
    return surface


def censored(rng: np.random.Generator, x: pd.DataFrame, time: np.ndarray, censor: np.ndarray) -> pd.DataFrame:
    return x.assign(t=np.minimum(time, censor), event=(time <= censor).astype(int))


def r_times(times: np.ndarray) -> str:
    return "times <- c(" + ", ".join(repr(float(t)) for t in times) + ")\n"


# survreg takes no smooth-by-group term: each group gets its own copy of x, constant elsewhere.
BY_GROUP = """
  for (d in c("train", "test")) {
    frame <- get(d); first <- frame$group == levels(factor(train$group))[1]
    frame$xa <- ifelse(first, frame$x, 0); frame$xb <- ifelse(first, 0, frame$x)
    assign(d, frame)
  }"""


def survreg(formula: str, dist: str, prepare: str = "") -> str:
    return f"""{prepare}
  m <- survreg({formula}, data = train, dist = "{dist}")
  lp <- predict(m, newdata = test, type = "lp")
  out$s <- sapply(lp, function(e) 1 - psurvreg(times, mean = e, scale = m$scale, distribution = "{dist}"))"""


def flexsurv(formula: str, knots: int) -> str:
    return f"""
  m <- flexsurvspline({formula}, data = train, k = {knots}, scale = "hazard")
  s <- summary(m, newdata = test, type = "survival", t = times, ci = FALSE)
  out$s <- sapply(s, function(one) one$est)"""


def pstpm2(formula: str, smooth: str) -> str:
    return f"""
  m <- pstpm2({formula}, data = train, smooth.formula = {smooth})
  out$s <- sapply(seq_len(nrow(test)), function(i) {{
    rows <- test[rep(i, length(times)), , drop = FALSE]
    rows$t <- times
    predict(m, newdata = rows, type = "surv")
  }})"""


COXPH = """
  m <- coxph(%s, data = train)
  s <- summary(survfit(m, newdata = test), times = times, extend = TRUE)$surv
  out$s <- s"""


@dataclass(frozen=True)
class Case:
    """`quantile(u, x)` maps a uniform survival probability to an event time."""

    name: str
    covariates: Callable[[np.random.Generator, int], pd.DataFrame]
    grid: pd.DataFrame
    quantile: Callable[[np.ndarray, pd.DataFrame], np.ndarray]
    survival: Callable[[np.ndarray, pd.DataFrame], np.ndarray]
    times: np.ndarray
    formula: str
    options: dict[str, Any]
    tool: str
    reference: str
    packages: tuple[str, ...]
    bar: float
    n: int = 300


def location_scale(
    location: Callable[[pd.DataFrame], np.ndarray], scale: Callable[[pd.DataFrame], np.ndarray], law: Any
) -> dict[str, Any]:
    """log T = location(x) + scale(x) * law."""
    return {
        "quantile": lambda u, x: np.exp(np.asarray(location(x)) + np.asarray(scale(x)) * law.isf(u)),
        "survival": lambda t, x: law.sf(
            (np.log(t)[None, :] - np.asarray(location(x))[:, None]) / np.broadcast_to(np.asarray(scale(x)), len(x))[:, None]
        ),
    }


def early_and_late(t: np.ndarray) -> np.ndarray:
    """A cumulative hazard with early deaths, a quiet spell and wear. The nearest Weibull curve is 0.08 off in S(t)."""
    return 0.12 * t**3 - 0.5 * np.expm1(-6 * t)


def proportional(cumulative: Callable[[np.ndarray], np.ndarray], effect: Callable[[pd.DataFrame], pd.Series]) -> dict[str, Any]:
    """S(t | x) = exp(-cumulative(t) * exp(effect(x)))."""
    fine = np.linspace(0, 12, 20001)
    return {
        "quantile": lambda u, x: np.interp(-np.log(u) * np.exp(-effect(x)), cumulative(fine), fine),
        "survival": lambda t, x: np.exp(-np.outer(np.exp(effect(x)), cumulative(t))),
    }


def two(rng: np.random.Generator, n: int) -> pd.DataFrame:
    return pd.DataFrame({"x": rng.normal(size=n), "z": rng.uniform(-1, 1, n)})


def arm(rng: np.random.Generator, n: int) -> pd.DataFrame:
    return pd.DataFrame({"x": rng.uniform(-2, 2, n), "group": np.where(np.arange(n) % 2 == 0, "A", "B")})


TWO = pd.DataFrame({"x": np.tile([-1.0, 0.0, 1.0], 9), "z": np.repeat(np.linspace(-0.9, 0.9, 9), 3)})
ARMS = pd.DataFrame({"x": np.tile(np.linspace(-1.8, 1.8, 9), 2), "group": np.repeat(["A", "B"], 9)})
TIMES = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])


def bent(x: pd.DataFrame) -> np.ndarray:
    return np.where(x["group"] == "A", 0.5 * np.tanh(1.5 * x["x"]), -0.4 * np.tanh(1.5 * x["x"]) + 0.3)


CASES = [
    Case(
        "weibull_linear", two, TWO, **location_scale(lambda d: -(0.3 * d.x + 0.2 * d.z), lambda d: 0.6, stats.gumbel_l), times=TIMES,
        formula="Surv(t, event) ~ x + z", options={"survival_likelihood": "weibull"},
        tool="survreg", reference=survreg("Surv(t, event) ~ x + z", "weibull"), packages=("survival",), bar=0.06,
    ),
    Case(
        "weibull_smooth_by_group", arm, ARMS, **location_scale(bent, lambda d: 0.7, stats.gumbel_l), times=TIMES,
        formula="Surv(t, event) ~ s(x, by=group) + group", options={"survival_likelihood": "weibull"},
        tool="survreg", reference=survreg("Surv(t, event) ~ group + pspline(xa, df = 0) + pspline(xb, df = 0)", "weibull", BY_GROUP), packages=("survival",), bar=0.10,
    ),
    Case(
        "lognormal_smooth", two, TWO, **location_scale(lambda d: 0.5 * d.x + 0.7 * np.sin(PI * d.z), lambda d: 0.5, stats.norm), times=TIMES,
        formula="Surv(t, event) ~ x + s(z)",
        options={"survival_likelihood": "location-scale", "config": {"survival_distribution": "gaussian"}},
        tool="survreg", reference=survreg("Surv(t, event) ~ x + pspline(z, df = 0)", "lognormal"), packages=("survival",), bar=0.07,
    ),
    Case(
        "loglogistic_linear", two, TWO, **location_scale(lambda d: 0.4 * d.x - 0.3 * d.z, lambda d: 0.4, stats.logistic), times=TIMES,
        formula="Surv(t, event) ~ x + z",
        options={"survival_likelihood": "location-scale", "config": {"survival_distribution": "logistic"}},
        tool="survreg", reference=survreg("Surv(t, event) ~ x + z", "loglogistic"), packages=("survival",), bar=0.06,
    ),
    Case(
        "flexible_baseline", two, TWO, **proportional(early_and_late, lambda d: 0.4 * d.x + 0.3 * d.z), times=TIMES,
        formula="Surv(t, event) ~ x + z", options={"survival_likelihood": "transformation"},
        tool="flexsurv", reference=flexsurv("Surv(t, event) ~ x + z", 2), packages=("flexsurv",), bar=0.06,
    ),
    Case(
        "flexible_baseline_smooth", two, TWO, **location_scale(lambda d: -0.7 * np.sin(PI * d.z) - 0.3 * d.x, lambda d: 0.6, stats.gumbel_l), times=TIMES,
        formula="Surv(t, event) ~ x + s(z)", options={"survival_likelihood": "transformation"},
        tool="rstpm2", reference=pstpm2("Surv(t, event) ~ x", "~ s(log(t)) + s(z)"), packages=("rstpm2",), bar=0.08,
    ),
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_recovers_survival_curves(quality: Quality, case: Case) -> None:
    truth = np.asarray(case.survival(case.times, case.grid))

    def simulate(rng: np.random.Generator) -> Split:
        x = case.covariates(rng, case.n)
        time = case.quantile(rng.uniform(size=case.n), x)
        return Split(censored(rng, x, time, rng.exponential(3.0, case.n)), case.grid)

    splits = replicates(simulate, 6, seed=8)
    gam = [rmse(curves(fit(s, case.formula, **case.options), case.grid, case.times), truth) for s in splits]
    # R returns one column per row of the test frame.
    shape = (len(case.grid), case.times.size)
    reference = [rmse(r["s"].reshape(shape), truth) for r in run_r(r_times(case.times) + case.reference, splits, case.packages)]
    quality.bar("survival_rmse_to_truth", float(np.mean(gam)), most=case.bar)
    quality.versus(case.tool, "survival_rmse_to_truth", gam, reference)


def test_recovers_varying_scale(quality: Quality) -> None:
    """Location and log-scale of log T both depend on x."""
    grid = pd.DataFrame({"x": np.linspace(-1.8, 1.8, 40)})
    model = location_scale(lambda d: 0.3 * np.sin(PI * d.x), lambda d: np.exp(-0.7 + 0.3 * d.x), stats.norm)
    truth = np.asarray(model["survival"](TIMES, grid))

    def simulate(rng: np.random.Generator) -> Split:
        x = pd.DataFrame({"x": rng.uniform(-2, 2, 400)})
        return Split(censored(rng, x, model["quantile"](rng.uniform(size=400), x), rng.exponential(3.0, 400)), grid)

    splits = replicates(simulate, 6, seed=9)
    options = {"survival_likelihood": "location-scale", "noise_formula": "s(x)", "config": {"survival_distribution": "gaussian"}}
    gam = [rmse(curves(fit(s, "Surv(t, event) ~ s(x)", **options), grid, TIMES), truth) for s in splits]
    body = r_times(TIMES) + """
  # gen.cens() writes into its caller's frame, predict() looks the family up from outside this function
  evalq(gen.cens(LOGNO, type = "right"), globalenv())
  m <- gamlss(Surv(t, event) ~ pb(x), sigma.formula = ~ pb(x), family = LOGNOrc, data = train,
              control = gamlss.control(trace = FALSE, n.cyc = 200))
  mu <- predict(m, what = "mu", newdata = test, data = train, type = "response")
  sigma <- predict(m, what = "sigma", newdata = test, data = train, type = "response")
  out$s <- mapply(function(a, b) plnorm(times, a, b, lower.tail = FALSE), mu, sigma)"""
    reference = [rmse(r["s"].reshape(truth.shape), truth) for r in run_r(body, splits, ["gamlss", "gamlss.cens", "survival"])]
    quality.bar("survival_rmse_to_truth", float(np.mean(gam)), most=0.07)
    quality.versus("gamlss", "survival_rmse_to_truth", gam, reference)


def test_competing_risks(quality: Quality) -> None:
    """Cumulative incidence against its closed form and Aalen-Johansen by stratum."""
    grid = pd.DataFrame({"x": [0.0, 1.0]})
    dense, asked = np.linspace(0.1, 1.5, 15), [1, 3, 6, 9, 14]
    times = dense[asked]
    fine = np.linspace(0, 1.5, 3001)
    rates = np.stack([np.exp(0.2 + 0.7 * grid.x), np.exp(-0.2 - 0.7 * grid.x)], axis=1)
    shapes = np.array([1.2, 1.4])
    hazards = [shapes[k] * rates[:, k, None] * fine ** (shapes[k] - 1) for k in range(2)]
    overall = np.exp(-sum(rates[:, k, None] * fine ** shapes[k] for k in range(2)))
    step = fine[1] - fine[0]
    truth = np.stack([np.cumsum(h * overall, axis=1)[:, np.searchsorted(fine, times)] * step for h in hazards])

    def simulate(rng: np.random.Generator) -> Split:
        x = rng.integers(0, 2, 900).astype(float)
        rate = np.stack([np.exp(0.2 + 0.7 * x), np.exp(-0.2 - 0.7 * x)])
        causes = (rng.exponential(size=(2, 900)) / rate) ** (1 / shapes[:, None])
        first, censor = causes.min(axis=0), rng.exponential(2.0, 900)
        event = np.where(first <= censor, 1 + causes.argmin(axis=0), 0)
        return Split(pd.DataFrame({"x": x, "t": np.minimum(first, censor), "event": event}), grid)

    def incidence(model: Any, at: np.ndarray) -> np.ndarray:
        # One block of rows per cause, stacked.
        return np.asarray(model.predict(unseen(grid, at), time_grid=at).cif, float).reshape(2, len(grid), at.size)

    splits = replicates(simulate, 6, seed=11)
    models = [fit(s, "Surv(t, event) ~ x", survival_likelihood="transformation") for s in splits]
    cifs = [incidence(model, times) for model in models]
    gam = [rmse(cif, truth) for cif in cifs]
    # Splitting each interval's deaths by its end points alone moves these by 1e-3.
    quality.bar("depends_on_other_times", float(np.abs(incidence(models[0], dense)[..., asked] - cifs[0]).max()), most=1e-4)
    body = r_times(times) + """
  m <- survfit(Surv(t, factor(event)) ~ x, data = train)
  s <- summary(m, times = times, extend = TRUE)
  out$cif <- c(s$pstate[, 2], s$pstate[, 3])"""
    reference = [rmse(r["cif"].reshape(truth.shape), truth) for r in run_r(body, splits, ["survival"])]
    quality.bar("cif_rmse_to_truth", float(np.mean(gam)), most=0.06)
    quality.versus("aalen_johansen", "cif_rmse_to_truth", gam, reference)


def frailty_survival(times: np.ndarray, eta: np.ndarray, sd: float) -> np.ndarray:
    """E exp(-H(t) e^(eta + sd Z)) with H(t) = 0.3 t, by Gauss-Hermite quadrature."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(60)
    rate = 0.3 * times[None, :, None] * np.exp(eta[:, None, None] + sd * nodes[None, None, :])
    return (np.exp(-rate) @ weights) / np.sqrt(2 * PI)


def test_learned_frailty(quality: Quality) -> None:
    """A log-normal hazard multiplier whose spread is estimated."""
    grid = pd.DataFrame({"x": [-1.0, 0.0, 1.0]})
    times = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    truth = frailty_survival(times, 0.7 * grid.x.to_numpy(), 0.6)

    def simulate(rng: np.random.Generator) -> Split:
        x = pd.DataFrame({"x": rng.normal(size=300)})
        time = rng.exponential(size=300) / (0.3 * np.exp(0.7 * x.x + rng.normal(0, 0.6, 300)))
        return Split(censored(rng, x, time.to_numpy(), rng.uniform(4, 12, 300)), grid)

    options = {"survival_likelihood": "latent", "baseline_target": "weibull", "frailty_kind": "hazard-multiplier", "hazard_loading": "full"}
    gam = [rmse(curves(fit(s, "Surv(t, event) ~ x", **options), grid, times), truth) for s in replicates(simulate, 3, seed=12)]
    quality.bar("survival_rmse_to_truth", float(np.mean(gam)), most=0.06)


def test_interval_censoring(quality: Quality) -> None:
    """Event times known only to lie between two visits."""
    times = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 6.0])
    grid = pd.DataFrame({"unit": [0.0]})
    truth = frailty_survival(times, np.array([0.0]), 0.6)

    def simulate(rng: np.random.Generator) -> Split:
        time = rng.exponential(size=300) / (0.3 * np.exp(rng.normal(0, 0.6, 300)))
        visits = np.sort(rng.uniform(0.1, 7, (300, 5)), axis=1)
        seen = np.concatenate([np.full((300, 1), 1e-6), visits], axis=1)
        last = (seen < time[:, None]).sum(axis=1) - 1
        event = (last < 5).astype(int)
        left = seen[np.arange(300), last]
        right = np.where(event == 1, seen[np.arange(300), np.minimum(last + 1, 5)], left)
        return Split(pd.DataFrame({"left": left, "right": right, "event": event, "unit": 0.0}), grid)

    splits = replicates(simulate, 3, seed=13)
    # Without covariates the data cannot tell the frailty's spread from the baseline's shape, so it is given.
    options = {
        "survival_likelihood": "latent",
        "baseline_target": "weibull",
        "frailty_kind": "hazard-multiplier",
        "hazard_loading": "full",
        "frailty_sd": 0.6,
    }
    gam = [rmse(curves(fit(s, "SurvInterval(left, right, event) ~ 1", **options), grid, times), truth) for s in splits]
    body = r_times(times) + """
  high <- ifelse(train$event == 1, train$right, NA)
  m <- survreg(Surv(train$left, high, type = "interval2") ~ 1, dist = "weibull")
  out$s <- 1 - psurvreg(times, mean = coef(m), scale = m$scale, distribution = "weibull")"""
    reference = [rmse(r["s"][None, :], truth) for r in run_r(body, splits, ["survival"])]
    quality.bar("survival_rmse_to_truth", float(np.mean(gam)), most=0.05)
    quality.versus("survreg", "survival_rmse_to_truth", gam, reference)


def test_noise_covariate_stays_flat(quality: Quality) -> None:
    """Transplant survival with an invented covariate: log cumulative hazard should not bend with it."""
    bone = dataset("bone.csv")
    time, event = bone["t"].astype(float), bone["d"].astype(int)
    grid = pd.DataFrame({"x": np.linspace(-1.3, 1.3, 14)})
    middle = np.array([float(time[event == 1].median())])

    def simulate(rng: np.random.Generator) -> Split:
        return Split(pd.DataFrame({"t": time, "event": event, "x": rng.normal(size=len(bone))}), grid)

    splits = replicates(simulate, 8, seed=34)

    def bend(survival: np.ndarray) -> float:
        return float(np.log(-np.log(np.clip(survival, 1e-12, 1 - 1e-12))).std())

    gam = [bend(curves(fit(s, "Surv(t, event) ~ s(x)", survival_likelihood="transformation"), grid, middle)) for s in splits]
    reference = [bend(r["s"]) for r in run_r(r_times(middle) + pstpm2("Surv(t, event) ~ 1", "~ s(log(t), k = 5) + s(x)"), splits, ["rstpm2"])]
    quality.bar("log_hazard_sd", float(np.mean(gam)), most=0.5)
    # The bends of a null effect are near zero, where ratios say nothing.
    quality.versus("rstpm2", "log_hazard_sd", gam, reference, scale="difference", ceiling=1.10)


@pytest.mark.parametrize("likelihood", ["weibull", "transformation"])
def test_group_effects_are_pooled(quality: Quality, likelihood: str) -> None:
    """Random intercepts on the log hazard beat one free coefficient per group."""
    names = np.array([f"g{i:02d}" for i in range(20)])
    grid = pd.DataFrame({"x": 0.0, "g": names})

    def simulate(rng: np.random.Generator) -> Split:
        effects, g = rng.normal(0, 0.5, 20), np.arange(200) % 20
        x = pd.DataFrame({"x": rng.normal(size=200), "g": names[g]})
        time = (rng.exponential(size=200) / np.exp(0.5 * x["x"].to_numpy() + effects[g])) ** (1 / 1.5)
        truth = np.exp(-np.exp(effects)[:, None] * TIMES[None, :] ** 1.5)
        return Split(censored(rng, x, time, rng.exponential(3.0, 200)), grid, {"s": truth})

    splits = replicates(simulate, 6, seed=35)
    gam = [rmse(curves(fit(s, "Surv(t, event) ~ x + group(g)", survival_likelihood=likelihood), grid, TIMES), s.truth["s"]) for s in splits]
    results = run_r(r_times(TIMES) + survreg("Surv(t, event) ~ x + g", "weibull"), splits, ["survival"])
    reference = [rmse(r["s"].reshape(20, TIMES.size), s.truth["s"]) for r, s in zip(results, splits)]
    quality.bar("survival_rmse_to_truth", float(np.mean(gam)), most=0.12)
    quality.versus("survreg_fixed_effects", "survival_rmse_to_truth", gam, reference)


@dataclass(frozen=True)
class Real:
    name: str
    data: Callable[[], pd.DataFrame]
    formula: str
    options: dict[str, Any]
    references: dict[str, tuple[str, tuple[str, ...]]]
    least_concordance: float
    folds: int = field(default=5)


def veteran() -> pd.DataFrame:
    data = dataset("veteran_lung.csv")
    return data[["karno", "age", "celltype"]].assign(t=data["time"].astype(float), event=data["status"])


def heart() -> pd.DataFrame:
    data = dataset("heart_failure_clinical_records_dataset.csv")
    return data[["age", "ejection_fraction", "sex"]].assign(t=data["time"].astype(float), event=data["DEATH_EVENT"])


def cirrhosis() -> pd.DataFrame:
    data = dataset("cirrhosis.csv")
    out = pd.DataFrame({"age": data["Age"] / 365.25, "bilirubin": np.log(data["Bilirubin"]), "albumin": data["Albumin"]})
    return out.assign(t=data["N_Days"] / 365.25, event=(data["Status"] == "D").astype(int)).dropna().reset_index(drop=True)


REAL = [
    Real(
        "veteran_weibull", veteran, "Surv(t, event) ~ karno + age + celltype", {"survival_likelihood": "weibull"},
        {"survreg": (survreg("Surv(t, event) ~ karno + age + celltype", "weibull"), ("survival",))}, 0.62,
    ),
    Real(
        "veteran_lognormal", veteran, "Surv(t, event) ~ s(karno) + age",
        {"survival_likelihood": "location-scale", "config": {"survival_distribution": "gaussian"}},
        {"survreg": (survreg("Surv(t, event) ~ pspline(karno, df = 0) + age", "lognormal"), ("survival",))}, 0.62,
    ),
    Real(
        "veteran_flexible", veteran, "Surv(t, event) ~ karno + celltype", {"survival_likelihood": "transformation"},
        {
            "flexsurv": (flexsurv("Surv(t, event) ~ karno + celltype", 2), ("flexsurv",)),
            "coxph": (COXPH % "Surv(t, event) ~ karno + celltype", ("survival",)),
        }, 0.62,
    ),
    Real(
        "heart_flexible", heart, "Surv(t, event) ~ te(age, ejection_fraction) + group(sex)", {"survival_likelihood": "transformation"},
        {
            "coxph": (COXPH % "Surv(t, event) ~ pspline(age, df = 0) + pspline(ejection_fraction, df = 0) + sex", ("survival",)),
            "rstpm2": (pstpm2("Surv(t, event) ~ sex", "~ s(log(t)) + te(age, ejection_fraction)"), ("rstpm2",)),
        }, 0.62,
    ),
    Real(
        "cirrhosis_flexible", cirrhosis, "Surv(t, event) ~ s(bilirubin) + age + albumin", {"survival_likelihood": "transformation"},
        {
            "flexsurv": (flexsurv("Surv(t, event) ~ bilirubin + age + albumin", 3), ("flexsurv",)),
            "rstpm2": (pstpm2("Surv(t, event) ~ age + albumin", "~ s(log(t)) + s(bilirubin)"), ("rstpm2",)),
        }, 0.75,
    ),
]


def brier(train: pd.DataFrame, test: pd.DataFrame, surface: np.ndarray, times: np.ndarray) -> float:
    """Brier score averaged over `times`, weighted for censoring (Graf et al.)."""
    # On a tied day the deaths leave first, so a censoring sees only those still at risk.
    order = np.lexsort((-train["event"].to_numpy(), train["t"].to_numpy()))
    t, censor = train["t"].to_numpy()[order], 1 - train["event"].to_numpy()[order]
    at_risk = np.arange(len(t), 0, -1)
    steps = np.cumprod(1 - censor / at_risk)

    def uncensored(at: np.ndarray, before: bool) -> np.ndarray:
        index = np.searchsorted(t, at, side="left" if before else "right")
        return np.maximum(np.concatenate([[1.0], steps])[index], 0.05)

    time, event = test["t"].to_numpy()[:, None], test["event"].to_numpy()[:, None]
    died = (time <= times[None, :]) & (event == 1)
    alive = time > times[None, :]
    loss = died * surface**2 / uncensored(time, True) + alive * (1 - surface) ** 2 / uncensored(times, False)[None, :]
    return float(loss.mean())


@pytest.mark.parametrize("case", REAL, ids=lambda case: case.name)
def test_predicts_held_out_patients(quality: Quality, case: Real) -> None:
    data = case.data()
    times = np.quantile(data.loc[data["event"] == 1, "t"], [0.2, 0.4, 0.6, 0.8])
    splits = folds(data, case.folds, seed=14)
    surfaces = {"gam": [curves(fit(s, case.formula, **case.options), s.test, times) for s in splits]}
    for tool, (body, packages) in case.references.items():
        surfaces[tool] = [r["s"].reshape(len(s.test), times.size) for r, s in zip(run_r(r_times(times) + body, splits, packages), splits)]
    losses = {tool: [brier(s.train, s.test, one, times) for s, one in zip(splits, each)] for tool, each in surfaces.items()}
    ranks = {tool: [concordance(s.test["t"], s.test["event"], 1 - one[:, 1]) for s, one in zip(splits, each)] for tool, each in surfaces.items()}
    quality.bar("held_out_concordance", float(np.mean(ranks["gam"])), least=case.least_concordance)
    for tool in case.references:
        quality.versus(tool, "held_out_brier", losses["gam"], losses[tool])
        quality.versus(tool, "held_out_concordance", ranks["gam"], ranks[tool], scale="score")


def test_marginal_slope_ranks_patients(quality: Quality) -> None:
    """The marginal-slope model against a Cox model with the same covariates."""
    data = dataset("heart_failure_clinical_records_dataset.csv")
    data = data[["age", "sex", "ejection_fraction"]].assign(t=data["time"].astype(float), event=data["DEATH_EVENT"])
    splits = folds(data, 5, seed=15)
    times = np.array([100.0])
    options = {"survival_likelihood": "marginal-slope", "z_column": "ejection_fraction", "slope_formula": "s(age, k=4)", "baseline_target": "linear"}
    gam = [
        concordance(s.test["t"], s.test["event"], 1 - curves(gamfit.fit(s.train, "Surv(t, event) ~ sex + age", **options), s.test, times)[:, 0])
        for s in splits
    ]
    results = run_r("m <- coxph(Surv(t, event) ~ sex + age + ejection_fraction, data = train); out$risk <- predict(m, test)", splits, ["survival"])
    reference = [concordance(s.test["t"], s.test["event"], r["risk"]) for r, s in zip(results, splits)]
    quality.bar("held_out_concordance", float(np.mean(gam)), least=0.62)
    quality.versus("coxph", "held_out_concordance", gam, reference, scale="score")

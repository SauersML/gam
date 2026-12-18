"""Does a change that should only tidy the code leave every fitted number as it was?

    python bench/same_fits.py write OUT.json          fit every model below with the installed gamfit
    python bench/same_fits.py compare OLD.json NEW.json

The data are simulated with a fixed seed. For each model the file keeps the predictions with their intervals, the
summary, some posterior draws where they are cheap, and whether the saved model predicts the same. `compare` lists every
model whose numbers differ in any digit, with the largest relative change, and exits with 1. A last digit can also
change when sums are taken in another order, so write both files on one machine; every fit here runs on one thread.
A model that is refused is kept with the text of its error and compared like a number.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

NEW = 7  # rows predicted


def tables():
    """The rows to fit, and the first rows of a second draw to predict."""
    import numpy as np
    import pandas as pd

    def draw(seed, n):
        rng, wave = np.random.default_rng(seed), lambda t: np.sin(2 * np.pi * t)
        d = pd.DataFrame(rng.uniform(size=(n, 4)), columns=["x", "z", "w", "v"])
        d["hour"], d["score"] = rng.uniform(0, 24, n), rng.normal(size=n)
        d["lat"], d["lon"] = np.degrees(np.arcsin(rng.uniform(-1, 1, n))), rng.uniform(-180, 180, n)
        g, site = rng.integers(0, 12, n), rng.integers(0, 3, n)
        d["g"], d["site"] = [f"g{i}" for i in g], [f"s{i}" for i in site]
        f = wave(d.x) + 0.3 * site
        noise, risk, mean = rng.normal(size=n), 1 / (1 + np.exp(-1.5 * f)), np.exp(0.5 + 0.7 * f)
        d["y"] = f + 0.5 * (d.z - 0.5) + 0.2 * (g % 3) + 0.3 * noise
        d["day"] = np.cos(np.pi * d.hour / 12) + np.sin(np.radians(d.lat)) + 0.2 * noise
        d["place"] = np.exp(-6 * ((d.x - 0.4) ** 2 + (d.z - 0.5) ** 2)) + 0.3 * d.w + 0.1 * noise
        d["rise"] = np.minimum(d.x, 0.6) + (d.z - 0.4) ** 2 + 0.2 * noise
        d["spread"] = f + (0.1 + 0.4 * d.x) * noise
        d["tails"] = f + 0.3 * rng.standard_t(3, n)
        d["skewed"] = 2 * d.x + rng.gamma(2, 0.3, n)
        d["event"] = (rng.uniform(size=n) < risk).astype(float)
        d["rare"] = (rng.uniform(size=n) < 0.04 * risk).astype(float)
        d["case"] = (0.8 * d.x - 0.7 + (0.3 + 0.5 * d.z) * d.score + rng.normal(size=n) > 0).astype(float)
        d["count"], d["overdispersed"] = rng.poisson(mean), rng.negative_binomial(3, 3 / (3 + mean))
        d["cost"], d["duration"] = rng.gamma(5, mean / 5), rng.wald(np.exp(0.4 * f), 20)
        d["claim"] = np.where(rng.uniform(size=n) < 0.3, 0, rng.gamma(2, mean / 2))
        d["share"] = np.clip(rng.beta(20 * risk, 20 * (1 - risk)), 1e-6, 1 - 1e-6)
        d["kind"] = np.array(["ash", "birch", "cedar"])[np.clip((3 * d.x + 0.4 * noise).astype(int), 0, 2)]
        d["exposure"], d["weight"] = np.log(rng.uniform(1, 5, n)), rng.integers(1, 4, n).astype(float)
        first, other = 9 * rng.weibull(1.4, n) * np.exp(0.4 * f - 0.3 * d.score), rng.exponential(20, n)
        stop = rng.uniform(4, 15, n)
        d["entry"], d["time"] = 0.3 * d.v, 0.3 * d.v + np.minimum(first, stop)
        d["dead"] = (first <= stop).astype(float)
        d["cause"] = np.where(np.minimum(first, other) > stop, 0.0, np.where(first < other, 1.0, 2.0))
        d["until"] = d.time + np.where(d.dead == 1, 0.5, 0.0)
        d["sand"], d["silt"] = 0.2 + 0.08 * f / 2 + 0.01 * noise, 0.3 + 0.05 * d.z + rng.normal(0, 0.01, n)
        d["clay"] = 1 - d.sand - d.silt
        return d

    return draw(1, 300), draw(2, NEW)


SLOPE = {"family": "bernoulli-marginal-slope", "z_column": "score"}
SIMPLEX = {"response_geometry": "simplex", "response_columns": ["sand", "silt", "clay"]}

# formula: arguments of gamfit.fit; a formula that is fitted twice ends in blanks
FITS = {
    # smooths
    "y ~ s(x)": {}, "y ~ s(x, k=8, bs=cr)": {}, "y ~ s(x, k=9, degree=2, penalty_order=1)": {},
    "y ~ s(x, knots=[0.2, 0.5, 0.7], double_penalty=false)": {}, "y ~ s(x, bc=clamped)": {},
    "y ~ s(x) + s(z) + w + site": {}, "y ~ s(x, by=site) + site": {}, "y ~ fs(x, g)": {}, "y ~ s(x) + sz(site, x)": {},
    "y ~ s(x) + group(g)": {}, "y ~ s(x) + s(z, g, bs=re)": {}, "y ~ s(x, by=z)": {},
    "day ~ cyclic(hour, period=24) + sphere(lat, lon)": {}, "day ~ sphere(lat, lon, method=harmonic)": {},
    "place ~ s(x, z)": {}, "place ~ te(x, z) + s(w)": {}, "place ~ s(x) + s(z) + ti(x, z)": {}, "place ~ t2(x, z)": {},
    "place ~ matern(x, z)": {}, "place ~ matern(x, z, nu=3/2, length_scale=0.4)": {}, "place ~ duchon(x, z, w)": {},
    "place ~ duchon(x, z, w, scale_dims=true)": {}, "place ~ tps(x, z, k=15)": {},
    "place ~ curv(x, z)": {}, "place ~ pca(x, z, w, basis=[[0.6, 0], [0.8, 0], [0, 1]])": {},
    "rise ~ s(x, shape=monotone_increasing) + s(z, shape=convex)": {},
    "rise ~ linear(x, min=0) + bounded(z, min=0, max=1)": {},
    # families and links
    "y ~ s(x) ": {"weights": "weight"}, "tails ~ s(x)": {"family": "student-t"},
    "spread ~ s(x)": {"noise_formula": "s(x)"},
    "spread ~ s(x) ": {"family": "expectile", "expectile_tau": [0.1, 0.5, 0.9]},
    "event ~ s(x) + s(z)": {}, "event ~ s(x)": {"link": "probit"}, "event ~ s(x) ": {"link": "cloglog"},
    "event ~ s(x)  ": {"link": "flexible(logit)"}, "event ~ s(x)   ": {"link": "blended(logit, cloglog)"},
    "event ~ s(x, shape=monotone_decreasing)": {}, "rare ~ x + z": {"firth": True, "family": "binomial"},
    "event ~ x + z": {"family": "binomial", "noise_formula": "z"},
    "count ~ s(x) + site": {"offset": "exposure"},
    "count ~ s(x)": {"family": "negative-binomial", "noise_formula": "z"},
    "overdispersed ~ s(x)": {"family": "negative-binomial"}, "cost ~ s(x)": {"family": "gamma", "link": "log"},
    "cost ~ s(x) ": {"family": "gamma", "link": "log", "noise_formula": "x"},
    "duration ~ s(x)": {"family": "inverse-gaussian", "link": "log"}, "claim ~ s(x)": {"family": "tweedie(p=1.5)"},
    "share ~ s(x)": {"family": "beta"}, "kind ~ s(x)": {"family": "multinomial"}, "composition ~ s(x)": SIMPLEX,
    "skewed ~ x": {"family": "transformation-normal"},
    # marginal slopes
    "case ~ s(x)": SLOPE | {"slope_formula": "s(z)"},
    "case ~ x + linkwiggle()": SLOPE | {"slope_formula": "1 + z"},
    "case ~ x": SLOPE | {"slope_formula": "1", "config": {"latent_measure": "global-empirical"}},
    # survival
    "Surv(time, dead) ~ s(x) + site": {}, "Surv(entry, time, dead) ~ x": {"baseline_target": "gompertz"},
    "Surv(time, dead) ~ s(x)": {"survival_likelihood": "weibull"},
    "Surv(time, dead) ~ x": {"survival_likelihood": "location-scale", "noise_formula": "z"},
    "Surv(time, dead) ~ x ": {
        "survival_likelihood": "latent", "baseline_target": "gompertz", "frailty_kind": "hazard-multiplier",
        "hazard_loading": "full",
    },
    "Surv(time, dead) ~ x  ": {"survival_likelihood": "marginal-slope", "z_column": "score", "slope_formula": "1"},
    "Surv(entry, time, cause) ~ x": {}, "SurvInterval(time, until, dead) ~ x": {},
}  # fmt: skip
DRAWS = {"y ~ s(x) + s(z) + w + site", "event ~ s(x) + s(z)", "count ~ s(x) + site"}


def numbers(result):
    """Everything numeric that a prediction holds, by name."""
    import numpy as np

    if isinstance(result, dict):
        return {k: np.asarray(v).tolist() for k, v in sorted(result.items())}
    if getattr(result, "cif", None) is not None:
        return {"cif": np.asarray(result.cif).tolist()}
    if hasattr(result, "survival_at"):
        return {"survival": np.asarray(result.survival_at([1.0, 4.0, 9.0])).tolist()}
    return {"prediction": np.asarray(result).tolist()}


def one(formula):
    import gamfit

    data, new = tables()
    out = {}
    try:
        start = perf_counter()
        model = gamfit.fit(data, formula.strip(), **FITS[formula])
        out["seconds"] = round(perf_counter() - start, 2)
        out |= numbers(model.predict(new))
        try:
            limits = numbers(model.predict(new, interval=0.95, return_type="dict"))
            out |= {f"{k} with interval": v for k, v in limits.items()}
        except Exception as error:
            out["no interval"] = f"{type(error).__name__}: {error}"
        if hasattr(model, "summary"):
            out["summary"] = str(model.summary())
        if formula in DRAWS:
            out |= {f"draws {k}": v for k, v in numbers(model.sample(data, seed=1).to_numpy()[:5]).items()}
        if hasattr(model, "dumps"):
            saved = gamfit.loads(model.dumps())
            out["saved model predicts the same"] = numbers(saved.predict(new)) == numbers(model.predict(new))
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"
    print(json.dumps(out))


def write(path):
    env = os.environ | {"RAYON_NUM_THREADS": "1"}

    def run(formula):
        try:
            call = [sys.executable, __file__, "one", formula]
            done = subprocess.run(call, env=env, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return {"error": "not finished after 300 s"}
        if done.returncode != 0:
            return {"error": f"process ended with {done.returncode}: {done.stderr[-200:]}"}
        return json.loads(done.stdout.splitlines()[-1])

    results = {}
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for formula, result in zip(FITS, pool.map(run, FITS)):
            results[formula] = result
            print(f"{result.get('seconds', '-'):>7} s  {formula} {FITS[formula] or ''}", flush=True)
    with open(path, "w") as file:
        json.dump(results, file, indent=1)
    refused = [f for f, r in results.items() if "error" in r]
    print(f"{len(results) - len(refused)} of {len(results)} models fitted")
    for formula in refused:
        print(f"  {formula} {FITS[formula] or ''}: {results[formula]['error'][:300]}")


def change(old, new):
    """The largest relative change between two values of the same shape; None if one is text or the shapes differ."""
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        parts = [change(a, b) for a, b in zip(old, new)]
        return None if None in parts else max(parts, default=0.0)
    if old == new or (old != old and new != new):
        return 0.0
    number = all(isinstance(v, (int, float)) for v in (old, new))
    return abs(new - old) / max(abs(old), abs(new)) if number else None


def compare(old_path, new_path):
    with open(old_path) as a, open(new_path) as b:
        old, new = json.load(a), json.load(b)
    moved = 0
    for formula in old:
        a, b = old[formula], new.get(formula, {})
        parts = {k: change(a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k != "seconds"}
        parts = {k: v for k, v in parts.items() if v != 0.0}
        if parts:
            moved += 1
            print(f"{formula} {FITS.get(formula) or ''}")
            for k, v in parts.items():
                texts = f"{str(a.get(k))[:140]!r} -> {str(b.get(k))[:140]!r}"
                print(f"    {k}: " + (texts if v is None else f"{v:.1e} relative"))
    took = [sum(r.get("seconds", 0) for r in file.values()) for file in (old, new)]
    print(f"{len(old) - moved} of {len(old)} models are the same in every digit")
    print(f"fitting took {took[0]:.0f} s before, {took[1]:.0f} s now")
    return moved > 0


if __name__ == "__main__":
    task, *rest = sys.argv[1:] or ["help"]
    if task not in ("one", "write", "compare"):
        sys.exit(__doc__)
    sys.exit({"one": one, "write": write, "compare": compare}[task](*rest))

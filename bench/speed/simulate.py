"""Draw the rows of one fit, and score its predictions.

    python simulate.py make MODEL ROWS SEED DIR    write the training and test rows
    python simulate.py score DIR                   print the error of DIR/pred.bin

Everyday models: covariates are uniform on [0, 1]. The smooth truths are the four functions of
mgcv's `gamSim(1)` (the last one is zero, so some terms have no signal), each scaled to unit
variance. The linear predictor of every model has about unit variance.

Hard models: disease risk over ancestry-like principal components, rough curves on a line, and
hourly electricity demand. The risks carry noise per person that no covariate shows, so their
error has a floor above 0: compare the tools with each other, not with 0.
"""

import json
import sys
from pathlib import Path
from random import Random
from statistics import NormalDist

import numpy as np
from models import MODELS, Model

GROUPS = 200  # levels of the random intercept
ARMS = 4  # levels of the by-factor
GRID = (np.arange(1000) + 0.5) / 1000


def unit(value, reference):
    return (value - reference.mean()) / (reference.std() or 1.0)


def curve(j, x):
    return (
        2 * np.sin(np.pi * x),
        np.exp(2 * x),
        0.2 * x**11 * (10 * (1 - x)) ** 6 + 10 * (10 * x) ** 3 * (1 - x) ** 10,
        0 * x,
    )[j % 4]


def surface(x, z):
    return 1.2 * np.exp(-((x - 0.2) ** 2) / 0.09 - (z - 0.3) ** 2 / 0.16) + 0.8 * np.exp(
        -((x - 0.7) ** 2) / 0.09 - (z - 0.8) ** 2 / 0.16
    )


# Everyday truths: covariates and linear predictor of n rows.


def additive(rng, n, p):
    x = rng.uniform(size=(p, n))
    active = sum(j % 4 != 3 for j in range(p))
    return x, sum(unit(curve(j, x[j]), curve(j, GRID)) for j in range(p)) / np.sqrt(active)


def plane(rng, n, p):
    x = rng.uniform(size=(p, n))
    return x, unit(surface(*x), surface(*np.meshgrid(GRID, GRID)))


def groups(rng, n, p):
    x, g = rng.uniform(size=n), np.arange(n) // 2 % GROUPS
    return np.stack([x, g]), unit(curve(0, x), curve(0, GRID)) + rng.normal(0, 0.5, GROUPS)[g]


def arms(rng, n, p):
    x, g = rng.uniform(size=n), np.arange(n) // 2 % ARMS
    return np.stack([x, g]), np.choose(g, [unit(curve(j, x), curve(j, GRID)) for j in range(ARMS)]) + g / ARMS


# Slow truths, after the tables of the issues: covariates, mean and response.


def group_curves(rng, n, p):
    """Fifty groups, each with a level, a slope and four waves of its own."""
    x, g, turn = rng.random(n), rng.integers(0, 50, n), 2 * np.pi
    level, slope, phase = rng.normal(0, 0.5, 50), rng.normal(0, 0.5, 50), rng.random(50)
    f = 2 * np.sin(turn * x / 2) + level[g] + slope[g] * (x - 0.5) + 0.5 * np.sin(turn * (4 * x + phase[g]))
    return np.stack([x, g]), f, f + rng.normal(0, 0.4, n)


def cycle_line_sphere(rng, n, p):
    """Hour, a line, latitude and longitude, with very little noise."""
    hour, x, lon = rng.uniform(0, 24, n), rng.uniform(0, 1, n), rng.uniform(-180, 180, n)
    lat, day = np.degrees(np.arcsin(rng.uniform(-1, 1, n))), np.pi * hour / 12
    f = np.sin(day) + 0.4 * np.cos(2 * day) + np.sin(5 * x) + np.sin(np.radians(lat)) * np.cos(np.radians(lon))
    return np.stack([hour, x, lat, lon]), f, f + rng.normal(0, 0.01, n)


def waiting_times(rng, n, p):
    """Age, two skewed times, sex and a score; about 7% have the outcome."""
    age, a, b = rng.uniform(40, 80, n).round(2), rng.exponential(8, n).round(2), (12 * rng.beta(2, 3, n)).round(2)
    sex, z = rng.integers(0, 2, n), rng.normal(size=n)
    eta = -1.9 + 0.02 * (age - 60) + 0.15 * np.sin(age / 6) + 0.2 * np.log1p(a) - 0.1 * np.cos(b) + 0.1 * sex + 0.15 * z
    at = np.linspace(-9, 9, 20_001)
    risk = np.interp(eta, at, [NormalDist().cdf(v) for v in at])
    return np.stack([age, a, b, sex, z]), risk, (rng.uniform(size=n) < risk).astype(float)


def solid(rng, n, p):
    x = rng.uniform(size=(p, n))
    f = surface(x[0], x[1]) * (1 + x[2])
    f = (f - f.mean()) / f.std()
    return x, f, f + rng.normal(size=n)


def skewed_response(rng, n, p):
    """The mean and the spread move with the covariates."""
    x = rng.normal(size=(p, n))
    f = 0.6 * x[0] - 0.4 * x[1] + 0.3 * np.sin(x[2])
    return x, f, f + np.exp(0.25 * x[0]) * rng.normal(size=n)


def late_entry(rng, n, p):
    """Entry between 40 and 60, exit, a score, sex, two components; the event has a constant hazard for each person."""
    entry, score, sex, pcs = rng.uniform(40, 60, n), rng.normal(size=n), rng.integers(0, 2, n), rng.normal(size=(2, n))
    hazard = 0.03 * np.exp(0.4 * (-0.5 + 0.2 * sex + 0.3 * pcs[0] + (0.5 + 0.15 * pcs[1]) * score))
    event = entry + rng.exponential(1 / hazard)
    leave = np.minimum(event, entry + np.minimum(rng.exponential(100, n), rng.uniform(5, 25, n)))
    return np.stack([entry, leave, score, sex, *pcs]), np.exp(-20 * hazard), (leave == event).astype(float)


# Hard truths: covariates and log odds, or for the last ones covariates, mean and response.


def components(p):
    j = np.arange(p)[:, None]
    return j, 1 - 2 * (j % 2)


def disease(rng, n, p):
    """Risk by latitude and longitude, noisier in the south."""
    (lat, lon), (j, sign) = rng.uniform(-1, 1, (2, n)), components(p)
    north = 1 - abs(lat)
    eta = -1 + 2.2 * north + 0.55 * np.sin(np.pi * lon) + 0.35 * np.cos(2.25 * np.pi * lon)
    eta += 0.3 * np.sin(2 * np.pi * north * lon) + rng.normal(size=n) * (0.2 + 0.85 * np.clip(-lat, 0, 1) ** 1.35)
    x = (0.95 - 0.045 * j) * lat + (0.25 + 0.035 * j) * lon + sign * (0.1 + 0.01 * j) * lat * lon
    return x + rng.normal(size=(p, n)) * (0.15 + 0.015 * j), eta


def one_region(rng, n, p):
    """A rough risk surface inside one group, 23% of the people, and a flat low risk elsewhere."""
    inside, (j, sign) = rng.uniform(size=n) < 0.23, components(p)
    lat = np.where(inside, rng.uniform(15, 52, n), rng.uniform(-55, 70, n))
    lon = np.where(inside, rng.uniform(95, 145, n), rng.uniform(-175, 175, n))
    u, v = (lat - 33.5) / 11, (lon - 120) / 10
    risk = np.log(1 / 9) + 3.25 * np.sin(1.35 * u) - 2.85 * np.cos(1.55 * v) + 2.5 * np.sin(1.1 * u * v)
    risk += 1.9 * np.cos(1.6 * u + 0.45 * v) + rng.normal(0, 0.2, n)
    a, b = lat / 90, lon / 180
    x = (0.98 - 0.05 * j) * a + (0.26 + 0.03 * j) * b + sign * (0.12 + 0.01 * j) * a * b
    x += np.where(j >= 8, 0.22, 0.06) * inside + rng.normal(size=(p, n)) * (0.13 + 0.018 * j)
    return x, np.where(inside, risk, np.log(1 / 49) + rng.normal(0, 0.08, n))


def clusters(rng, n, p):
    """Ten clusters; the risk is 40% in the first five and 2% in the others."""
    centers = np.array([
        [2.7, -0.8, 1.7, 0.7], [3.0, -0.6, 1.5, 0.8], [2.9, -0.3, 1.9, 0.4], [3.1, -0.5, 1.6, 0.8], [2.5, -1.0, 1.8, 0.5],
        [0.4, 2.0, -0.1, 0.2], [0.7, 1.8, -0.2, 0.1], [-2.1, 0.4, 0.1, -0.2], [-1.9, -2.2, 0.5, 0.0], [-0.3, -0.9, -1.6, 0.4],
    ])  # fmt: skip
    g = rng.choice(10, n, p=[0.12, 0.08, 0.06, 0.06, 0.08, 0.17, 0.10, 0.14, 0.11, 0.08])
    z, j = centers[g].T + rng.normal(0, 0.55, (4, n)), np.arange(p)
    x = z[j % 4] + 0.35 * z[(j + 1) % 4] - 0.18 * z[(j + 2) % 4]
    x += rng.normal(size=(p, n)) * (0.2 + 0.02 * j[:, None])
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True), np.log(np.where(g < 5, 0.4 / 0.6, 0.02 / 0.98))


def cliff(rng, n, p):
    """The risk jumps along one direction of the first four components."""
    mix = np.array([[1, 0, 0, 0], [0.52, 0.8542, 0, 0], [-0.18, 0.22, 0.96, 0], [0.10, -0.15, 0.35, 0.92]])
    first, (j, sign) = mix @ rng.normal(size=(4, n)), components(p - 4)
    rest = (0.45 - 0.02 * j) * first[0] + sign * (0.18 + 0.01 * j) * first[1] + (0.12 + 0.02 * (j % 4)) * first[3]
    rest += rng.normal(size=(p - 4, n)) * (0.18 + 0.02 * j)
    eta = -1.15 + 3.8 * np.tanh(16 * np.array([1.0, 0.35, -0.2, 0.1]) @ first) + rng.normal(0, 0.15, n)
    return np.concatenate([first, rest]), eta


def populations(rng, n, p):
    """24 populations in 6 regions: components, population, region, latitude and longitude."""
    base = np.array([[2, 20], [50, 15], [35, 115], [20, 78], [-12, -72], [-8, 145]], dtype=float)
    g = rng.permutation(n) % 24
    centre = np.repeat(base, 4, axis=0) + rng.normal(size=(24, 2)) * (5, 7.5)
    lat = np.clip(centre[g, 0] + rng.normal(0, 1.2, n), -58, 72)
    lon = (centre[g, 1] + rng.normal(0, 1.8, n) + 180) % 360 - 180
    a, b, pi = lat / 90, lon / 180, np.pi
    place = np.stack([
        a, b, a * b, np.sin(pi * a), np.cos(pi * b), np.sin(pi * (a + b) / 2), a**2, b**2, np.cos(pi * a), np.sin(pi * b),
        a - b, a + b, np.sin(pi * a * b), np.cos(pi * (a - b) / 2), a**3, b**3,
    ])  # fmt: skip
    shift = 1.55 * rng.normal(0, 0.85, (6, 16))[g // 4] + 0.9 * rng.normal(0, 0.3, (24, 16))[g]
    return (shift.T + 1.2 * place + rng.normal(0, 0.18, (16, n)))[:p], g, abs(a), (b + 1) / 2


def noisy_risk(rng, risk, sd):
    return np.log(risk / (1 - risk)) + rng.normal(size=risk.size) * sd


def by_population(rng, n, p):
    x, g, _, _ = populations(rng, n, p)
    return x, noisy_risk(rng, rng.uniform(0.02, 0.4, 24)[g], rng.uniform(0.25, 0.85, 24)[g])


def by_latitude(rng, n, p):
    x, g, lat, lon = populations(rng, n, p)
    return x, noisy_risk(rng, 0.01 + 0.09 * (0.68 * lat + 0.32 * (1 - lon)), rng.uniform(0.1, 0.9, 6)[g // 4])


def by_longitude(rng, n, p):
    x, _, lat, lon = populations(rng, n, p)
    return x, noisy_risk(rng, 0.01 + 0.09 * abs(2 * lon - 1), 0.05 + 1.25 * (1 - lat))


def five_groups(rng, n, p):
    """A score, then components in five groups; the second one changes how strongly the score acts."""
    centre = np.array([[draw.gauss(0, 0.9) for _ in range(p - 1)] for draw in map(Random, range(5))]).T
    x = centre[:, rng.integers(5, size=n)] + rng.normal(0, 0.45, (p - 1, n))
    score, slope = rng.normal(size=n), 0.55 * np.exp(0.25 * x[1])
    risk = np.vectorize(NormalDist().cdf)((0.3 * x[0] - 0.52) * np.sqrt(1 + slope**2) + slope * score)
    return np.concatenate([score[None], x]), risk, (rng.uniform(size=n) < risk).astype(float)


def line(shape, sd):
    def draw(rng, n, p):
        x = np.linspace(-1, 1, n)
        f = shape(rng, x)
        f = (f - f.mean()) / f.std()
        return x[None], f, f + rng.normal(0, sd, n)

    return draw


def fractional(rng, x):
    h = np.arange(1, 33)[:, None]
    weight = rng.normal(size=h.shape) * (0.7 + h**2) ** -1.15
    return (weight * np.sin(np.pi * h * (x + 1) + rng.uniform(0, 2 * np.pi, h.shape))).sum(0)


def demand(file):
    def draw(rng, n, p):
        import pandas as pd

        d = pd.read_csv(Path(__file__).parents[1] / "datasets" / file).dropna().sample(frac=1, random_state=rng)[:n]
        hour = d.iloc[:, 1].str.extract(r" (\d+) ([ap])\.m\.")
        d.insert(1, "hour", hour[0].astype(int) % 12 + 12 * (hour[1] == "p"))
        _, x1, _, y, *rest = d.to_numpy().T
        return np.stack([x1, *rest]).astype(float), y.astype(float), y.astype(float)

    return draw


TRUTHS = {
    "additive": additive, "surface": plane, "groups": groups, "arms": arms, "disease": disease, "one region": one_region,
    "clusters": clusters, "cliff": cliff, "by population": by_population, "by latitude": by_latitude,
    "by longitude": by_longitude, "five groups": five_groups, "fractional": line(fractional, 0.2),
    "random walk": line(lambda rng, x: rng.normal(size=x.size).cumsum(), 0.3),
    "sine": line(lambda rng, x: 1.4 * np.sin(2 * np.pi * (x + 0.1)) + 0.8 * np.cos(np.pi / 2 * (x - 0.2)), 0.03),
    "demand, 5 days": demand("five_day.csv"), "demand, 31 days": demand("31_day.csv"), "group curves": group_curves,
    "cycle, line and sphere": cycle_line_sphere, "waiting times": waiting_times, "solid": solid,
    "skewed response": skewed_response, "late entry": late_entry,
}  # fmt: skip


def few(rng, y, rows):
    """Two small samples, one after the other, each with at least 4 events and 4 others."""
    events, others = rng.permutation(np.flatnonzero(y)), rng.permutation(np.flatnonzero(y == 0))
    k = int(np.clip(round(y.mean() * rows), 4, rows - 4))
    halves = np.concatenate([events[: 2 * k].reshape(2, -1), others[: 2 * (rows - k)].reshape(2, -1)], axis=1)
    return rng.permuted(halves, axis=1).T.ravel()


def make(model: Model, rows: int, seed: int, out: Path) -> None:
    rng = np.random.default_rng(seed)
    small = model.rows is not None and rows < 1000 and model.family == "binomial"
    x, eta, *given = TRUTHS[model.truth](rng, max(6000, 2 * rows) if small else 2 * rows, model.covariates)
    if given:
        mean, y = eta, given[0]
    elif model.family == "gaussian":
        mean, y = eta, eta + rng.normal(size=eta.size)
    elif model.family == "binomial":
        mean = 1 / (1 + np.exp(-eta))
        y = (rng.uniform(size=eta.size) < mean).astype(float)
    else:
        mean = np.exp(0.5 + 0.7 * eta)
        y = {
            "poisson": lambda: rng.poisson(mean),
            "gamma": lambda: rng.gamma(3, mean / 3),
            "negbin": lambda: rng.negative_binomial(2, 2 / (2 + mean)),
        }[model.family]().astype(float)
    if small:
        pick = few(rng, y, rows)
        # Choosing the number of events shifts everyone's log odds by the same amount.
        shift = np.log(y[pick].mean() / (1 - y[pick].mean())) - np.log(y.mean() / (1 - y.mean()))
        x, mean, y = x[:, pick], 1 / (1 + np.exp(-eta[pick] - shift)), y[pick]
    if model.last and model.covariates > 1:
        x = (x - x[:, ::2].mean(1, keepdims=True)) / x[:, ::2].std(1, keepdims=True)
    # Every other row trains. Column-major doubles: numpy and R both read them without a parser.
    np.concatenate([x, y[None]])[:, ::2].tofile(out / "train.bin")
    x[:, 1::2].tofile(out / "test.bin")
    mean[1::2].tofile(out / "truth.bin")


def score(folder: Path) -> None:
    """RMSE of the predicted mean on the test rows, as a share of the true mean's spread.

    For probabilities also the expected log loss of a new observation.
    """
    truth, pred = np.fromfile(folder / "truth.bin"), np.fromfile(folder / "pred.bin")
    if truth.shape != pred.shape:
        raise SystemExit(f"{pred.size} predictions for {truth.size} rows")
    result = {"error": float(np.sqrt(np.mean((pred - truth) ** 2)) / truth.std())}
    if 0 < truth.min() and truth.max() < 1 and 0 <= pred.min() and pred.max() <= 1:
        p = np.clip(pred, 1e-15, 1 - 1e-15)
        result["log_loss"] = float(-np.mean(truth * np.log(p) + (1 - truth) * np.log1p(-p)))
    print(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(MODELS[sys.argv[2]], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
    else:
        score(Path(sys.argv[2]))

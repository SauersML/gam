"""The models of the speed benchmark: one table row per model, with its formula for every tool.

    python models.py make MODEL ROWS SEED DIR    write the training and test rows of one fit
    python models.py score DIR                   print the error of DIR/pred.bin

Covariates are uniform on [0, 1]. The smooth truths are the four functions of mgcv's
`gamSim(1)` (the last one is zero, so some terms have no signal), each scaled to unit
variance. The linear predictor of every model has about unit variance.
"""

import json
import sys
from pathlib import Path
from typing import NamedTuple

GROUPS = 200  # levels of the random intercept
ARMS = 4  # levels of the by-factor


class Model(NamedTuple):
    family: str
    truth: str  # "additive", "surface", "groups" or "arms"
    smooths: int  # number of covariates
    gam: str
    mgcv: str
    pygam: str | None  # None: pyGAM has no such model


def additive(p: int) -> tuple[str, str, str]:
    terms = " + ".join(f"s(x{j})" for j in range(1, p + 1))
    return f"y ~ {terms}", f"y ~ {terms}", " + ".join(f"s({j})" for j in range(p))


MODELS = {
    "one smooth": Model("gaussian", "additive", 1, *additive(1)),
    "4 smooths": Model("gaussian", "additive", 4, *additive(4)),
    "20 smooths": Model("gaussian", "additive", 20, *additive(20)),
    "logistic, 4 smooths": Model("binomial", "additive", 4, *additive(4)),
    "Poisson, 4 smooths": Model("poisson", "additive", 4, *additive(4)),
    "gamma, 4 smooths": Model("gamma", "additive", 4, *additive(4)),
    "negative binomial, 4 smooths": Model("negbin", "additive", 4, *additive(4)[:2], None),
    "tensor product": Model("gaussian", "surface", 2, "y ~ te(x1, x2)", "y ~ te(x1, x2)", "te(0, 1)"),
    "2-D surface": Model("gaussian", "surface", 2, "y ~ s(x1, x2)", "y ~ s(x1, x2)", None),
    "random intercept": Model(
        "gaussian", "groups", 1, "y ~ s(x1) + group(g)", 'y ~ s(x1) + s(g, bs = "re")', "s(0) + f(1)"
    ),
    "smooth per group": Model(
        "gaussian", "arms", 1, "y ~ s(x1, by=g)", "y ~ g + s(x1, by = g)",
        'te(0, 1, dtype=["numerical", "categorical"])',
    ),
}  # fmt: skip


def columns(model: Model) -> list[str]:
    names = [f"x{j}" for j in range(1, model.smooths + 1)]
    return names + (["g"] if model.truth in ("groups", "arms") else [])


def make(model: Model, rows: int, seed: int, out: Path) -> None:
    import numpy as np

    def f(j, x):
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

    grid = (np.arange(1000) + 0.5) / 1000

    def unit(value, reference):
        return (value - reference.mean()) / (reference.std() or 1.0)

    rng = np.random.default_rng(seed)
    effects = rng.normal(0, 0.5, GROUPS)
    for part in ("train", "test"):
        x = rng.uniform(size=(model.smooths, rows))
        cols = list(x)
        if model.truth == "additive":
            active = sum(j % 4 != 3 for j in range(model.smooths))
            eta = sum(unit(f(j, x[j]), f(j, grid)) for j in range(model.smooths)) / np.sqrt(active)
        elif model.truth == "surface":
            eta = unit(surface(*x), surface(*np.meshgrid(grid, grid)))
        else:
            levels = GROUPS if model.truth == "groups" else ARMS
            # Every level occurs in the training rows, so every tool can predict every test row.
            g = np.arange(rows) % levels
            cols.append(g.astype(float))
            if model.truth == "groups":
                eta = unit(f(0, x[0]), f(0, grid)) + effects[g]
            else:
                eta = np.choose(g, [unit(f(j, x[0]), f(j, grid)) for j in range(ARMS)]) + g / ARMS
        if model.family == "gaussian":
            mean = eta
            y = eta + rng.normal(size=rows)
        elif model.family == "binomial":
            mean = 1 / (1 + np.exp(-1.5 * eta))
            y = (rng.uniform(size=rows) < mean).astype(float)
        else:
            mean = np.exp(0.5 + 0.7 * eta)
            y = {
                "poisson": lambda: rng.poisson(mean),
                "gamma": lambda: rng.gamma(3, mean / 3),
                "negbin": lambda: rng.negative_binomial(2, 2 / (2 + mean)),
            }[model.family]().astype(float)
        # Column-major doubles: numpy and R both read them without a parser.
        np.concatenate([*cols, y] if part == "train" else cols).tofile(out / f"{part}.bin")
    mean.tofile(out / "truth.bin")


def score(folder: Path) -> None:
    """RMSE of the predicted mean on the test rows, as a share of the true mean's spread."""
    import numpy as np

    truth, pred = np.fromfile(folder / "truth.bin"), np.fromfile(folder / "pred.bin")
    if truth.shape != pred.shape:
        raise SystemExit(f"{pred.size} predictions for {truth.size} rows")
    print(json.dumps(float(np.sqrt(np.mean((pred - truth) ** 2)) / truth.std())))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(MODELS[sys.argv[2]], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
    else:
        score(Path(sys.argv[2]))

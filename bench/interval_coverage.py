"""How often do 95% intervals hold the truth in a fit with a shape, and in one with a fitted link?

    python bench/interval_coverage.py shapes    the table in docs/formulas.md
    python bench/interval_coverage.py links     the table in docs/families-and-links.md

Each data set is simulated from its own seed and fitted with the installed gamfit, on one thread. The intervals are those
of the predicted mean with `interval=0.95`. `--sets N` changes the number of data sets for each row of the table,
`--jobs N` the number of fits at once.
"""

import argparse
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
probit = np.vectorize(NormalDist().cdf, otypes=[float])
to_probit = np.vectorize(NormalDist().inv_cdf, otypes=[float])

# 200 rows with x uniform on [0, 1] and normal noise of standard deviation 0.5.
SHAPES: dict[str, tuple[str, Callable[[Array], Array]]] = {
    "rises": ("monotone_increasing", lambda x: 3 * x**2),
    "a bowl": ("convex", lambda x: 8 * (x - 0.5) ** 2),
    "flat": ("monotone_increasing", lambda x: 0 * x),
    "a straight line": ("convex", lambda x: 2 * x),
    "a steep step, flat on both sides": ("monotone_increasing", lambda x: np.tanh(25 * (x - 0.5))),
    "a sharp corner": ("convex", lambda x: 4 * np.abs(x - 0.5)),
}
# The chance of an event at the linear predictor 1.5 x1 + 1.5 x2, both covariates uniform on [-1, 1].
LINKS: dict[str, Callable[[Array], Array]] = {
    "probit": probit,
    "steeper than probit": lambda u: probit(u + 0.8 * np.tanh(1.5 * u)),
    "cloglog": lambda u: -np.expm1(-np.exp(u)),
}
BANDS = [-1.5, -0.75, 0.0, 0.75, 1.5]


def held(train: dict[str, Array], formula: str, family: str, new: dict[str, Array], truth: Array) -> Array | None:
    """Whether the interval of each new row holds the truth, or None where gamfit refuses the fit."""
    import gamfit
    from gamfit.errors import GamfitError

    try:
        band = gamfit.fit(train, formula, family=family).predict(new, interval=0.95, return_type="dict")
    except GamfitError:
        return None
    low, high = (np.asarray(band[f"posterior_mean_{end}"]) for end in ("lower", "upper"))
    return ((low <= truth) & (truth <= high)).astype(float)


def shape_set(curve: str, constrained: bool, seed: int) -> Array | None:
    shape, truth = SHAPES[curve]
    rng = np.random.default_rng(seed)
    x, new = rng.uniform(size=200), np.linspace(0.02, 0.98, 49)
    y = truth(x) + 0.5 * rng.standard_normal(x.size)
    term = f"s(x, shape={shape})" if constrained else "s(x)"
    return held({"x": x, "y": y}, f"y ~ {term}", "gaussian", {"x": new}, truth(new))


def link_set(link: str, rows: int, seed: int) -> Array | None:
    """The share held in each band of the true probit, NaN in a band without a row."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(-1, 1, (2, rows + 400))
    chance = LINKS[link](1.5 * x1 + 1.5 * x2)
    y = (rng.uniform(size=rows) < chance[:rows]).astype(float)
    train, new = {"x1": x1[:rows], "x2": x2[:rows], "y": y}, {"x1": x1[rows:], "x2": x2[rows:]}
    formula = "y ~ x1 + x2 + link(type=flexible(probit))"
    inside = held(train, formula, "binomial", new, chance[rows:])
    if inside is None:
        return None
    band = np.digitize(to_probit(chance[rows:]), BANDS)
    return np.array([inside[band == i].mean() if (band == i).any() else np.nan for i in range(len(BANDS) + 1)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", choices=("shapes", "links"))
    parser.add_argument("--sets", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    options = parser.parse_args()
    # Read by gamfit when it is imported, which happens in the processes that fit.
    os.environ["RAYON_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(options.jobs) as pool:

        def share(one_set: Callable[[int], Array | None]) -> tuple[Array, int]:
            """The mean over all data sets that were fitted, and their number."""
            fitted = [row for row in pool.map(one_set, range(options.sets)) if row is not None]
            return np.nanmean(fitted, axis=0), len(fitted)

        if options.table == "shapes":
            print("| True curve | `shape=` | with the shape | without it | fits |\n|---|---|---|---|---|", flush=True)
            for curve, (shape, _) in SHAPES.items():
                (kept, kept_fits), (free, free_fits) = (share(partial(shape_set, curve, on)) for on in (True, False))
                fits = f"{kept_fits} and {free_fits} of {options.sets}"
                name = shape.removeprefix("monotone_")
                print(f"| {curve} | {name} | {kept.mean():.0%} | {free.mean():.0%} | {fits} |", flush=True)
            return
        ends = " | ".join(f"{low} to {high}" for low, high in zip(BANDS, BANDS[1:]))
        print(f"| True link | Rows | Fits | below {BANDS[0]} | {ends} | above {BANDS[-1]} |")
        print("|---" * (len(BANDS) + 4) + "|", flush=True)
        for link in LINKS:
            for rows in (500, 2000):
                bands, fits = share(partial(link_set, link, rows))
                cells = " | ".join(f"{band:.0%}" for band in bands)
                print(f"| {link} | {rows} | {fits} of {options.sets} | {cells} |", flush=True)


if __name__ == "__main__":
    main()

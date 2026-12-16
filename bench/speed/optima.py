"""Fits whose best smoothing lies far from where a local search first stops: does gam find it?

    python bench/speed/optima.py                all 33 fits
    python bench/speed/optima.py waves line     those whose name contains one of the words

The table holds the lowest criterion that three builds of gam found on each data set, and the error of
that fit. The exit status is 1 when a fit fails or its error is more than 25% higher; at the wrong optimum
it is 1.7 to 25 times as high. The distance to the best criterion is printed and does not decide: it
moves with every change of a penalty or a constant. Where gam grows the basis itself there is none,
because criteria of different bases do not compare. Those formulas are here a second time with the
size gam starts at (k=49 or 61), because a grown basis can hide a search that failed on the first.
Their best errors were found without gam, on a basis of the same size with the same two penalties: the
lowest restricted likelihood from a grid of smoothing parameters, or from 300 random starts for four terms.
"""

import random
import sys
from time import perf_counter

import numpy as np
from simulate import GRID, curve, unit

MARGIN = 1.25
WAVES = {
    "two waves": (lambda x: np.sin(2 * np.pi * x) + 0.4 * np.sin(6 * np.pi * x), 0.07),
    "eight waves": (lambda x: np.sin(16 * np.pi * x), 0.1),
    "line": (lambda x: 1 + 2 * x, 1.0),
}  # truth and noise
FITS = [  # data, rows, seed, terms, error, criterion
    ("two waves", 300, (1, 0), "duchon(x1, k=30)", 0.02044, -331.513947),
    ("two waves", 300, (1, 1), "duchon(x1, k=30)", 0.01793, -332.231786),
    ("two waves", 300, (1, 2), "duchon(x1, k=30)", 0.02014, -328.599362),
    ("two waves", 300, (1, 3), "duchon(x1, k=30)", 0.01434, -309.050521),
    ("two waves", 300, (1, 4), "duchon(x1, k=30)", 0.02503, -311.158591),
    ("two waves", 300, (1, 5), "duchon(x1, k=30)", 0.01895, -315.143287),
    ("two waves", 300, (1, 6), "duchon(x1, k=30)", 0.02505, -330.052591),
    ("two waves", 300, (1, 7), "duchon(x1, k=30)", 0.01766, -327.332328),
    ("eight waves", 500, (1, 0), "duchon(x1, centers=50)", 0.03937, -284.218672),
    ("eight waves", 500, (1, 1), "duchon(x1, centers=50)", 0.03517, -307.277456),
    ("eight waves", 500, (1, 2), "duchon(x1, centers=50)", 0.03563, -309.030675),
    ("eight waves", 500, (1, 3), "duchon(x1, centers=50)", 0.03563, -316.807846),
    ("eight waves", 500, (1, 4), "duchon(x1, centers=50)", 0.03223, -281.949489),
    ("eight waves", 500, (1, 5), "duchon(x1, centers=50)", 0.0345, -295.017203),
    ("eight waves", 500, (1, 6), "duchon(x1, centers=50)", 0.03057, -312.371981),
    ("eight waves", 500, (1, 7), "duchon(x1, centers=50)", 0.04104, -296.536874),
    ("line", 300, (2, 300), "duchon(x1, k=30)", 0.15223, 412.371356),
    ("line", 100_000, (2, 100_000), "s(x1)", 0.00654, None),
    ("line", 100_000, (2, 100_000), "s(x1, k=49)", 0.00637, None),
    ("one of four", 100_000, 1, "s(x2)", 0.01266, None),
    ("one of four", 100_000, 1, "s(x2, k=49)", 0.01266, None),
    ("one of four", 100_000, 2, "s(x2)", 0.00911, None),
    ("one of four", 100_000, 2, "s(x2, k=49)", 0.00912, None),
    ("one of four", 200_000, 1, "s(x2)", 0.00736, None),
    ("one of four", 200_000, 1, "s(x2, k=61)", 0.00735, None),
    ("one of four", 200_000, 2, "s(x2)", 0.00427, None),
    ("one of four", 200_000, 2, "s(x2, k=61)", 0.00426, None),
    ("four", 100_000, 1, "s(x1) + s(x2) + s(x3) + s(x4)", 0.02117, None),
    ("four", 100_000, 1, "s(x1, k=49) + s(x2, k=49) + s(x3, k=49) + s(x4, k=49)", 0.02162, None),
    ("four", 100_000, 1, "s(x1, k=40) + s(x2, k=40) + s(x3, k=40) + s(x4, k=40)", 0.02116, 141932.593053),
    ("four", 100_000, 2, "s(x1) + s(x2) + s(x3) + s(x4)", 0.01845, None),
    ("four", 100_000, 2, "s(x1, k=49) + s(x2, k=49) + s(x3, k=49) + s(x4, k=49)", 0.01853, None),
    ("four", 100_000, 2, "s(x1, k=40) + s(x2, k=40) + s(x3, k=40) + s(x4, k=40)", 0.01834, 142264.944143),
]


def part(j: int, x: np.ndarray) -> np.ndarray:
    return unit(curve(j, x), curve(j, GRID)) / np.sqrt(3)


def draw(data: str, rows: int, seed) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Covariates and response, and covariates and true mean of the points where the error is taken."""
    grid = np.linspace(0, 1, 200)
    if data in WAVES:
        (truth, noise), rng = WAVES[data], np.random.default_rng(seed)
        x = rng.uniform(0, 1, rows)
        return x[None], truth(x) + rng.normal(0, noise, rows), grid[None], truth(grid)
    rng, draws = random.Random(seed), []
    for _ in range(rows):
        draws.append([rng.random(), rng.random(), rng.random(), rng.random(), rng.gauss(0, 1)])
        rng.random()  # belongs to the stream the table was measured on
    *x, noise = np.array(draws).T
    if data == "one of four":
        return np.stack(x), part(1, x[1]) + noise, np.tile(grid, (4, 1)), part(1, grid)
    mean = sum(part(j, x[j]) for j in range(4))
    return np.stack(x), mean + noise, np.stack(x)[:, :2000], mean[:2000]


def main(words: list[str]) -> int:
    import pandas as pd

    import gamfit
    from gamfit.errors import GamfitError

    def frame(x):
        return pd.DataFrame({f"x{j}": column for j, column in enumerate(x, 1)})

    fits = [fit for fit in FITS if not words or any(word in fit[0] for word in words)]
    print("| data | rows | seed | terms | error | best known | criterion above the best | fit, s | |")
    print("|---|--:|--:|---|--:|--:|--:|--:|---|")
    wrong = 0
    for data, rows, seed, terms, best, criterion in fits:
        x, y, new, truth = draw(data, rows, seed)
        start = perf_counter()
        try:
            fitted = gamfit.fit(frame(x).assign(y=y), f"y ~ {terms}")
            seconds = perf_counter() - start
            error = float(np.sqrt(np.mean((np.asarray(fitted.predict(frame(new)), dtype=float) - truth) ** 2)))
            above = "" if criterion is None else f"{fitted.summary()['raw_reml_score'] - criterion:.3f}"
            verdict = "" if error <= MARGIN * best else "**wrong optimum**"
        except GamfitError as failure:
            error, above, seconds = float("nan"), "", perf_counter() - start
            verdict = f"**failed**: {str(failure).splitlines()[0][:200]}"
        wrong += bool(verdict)
        print(
            f"| {data} | {rows:,} | {seed} | `{terms}` | {error:.4f} | {best:.4f} | {above} | {seconds:.1f} | {verdict} |",
            flush=True,
        )
    print(f"\n{len(fits) - wrong} of {len(fits)} fits are as good as the best known one.")
    return int(wrong > 0 or not fits)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

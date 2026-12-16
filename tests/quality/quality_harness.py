"""Shared harness of the quality suite: gamfit against reference software.

A comparison is a list of `Split`s (simulated replicates, or folds of a real
dataset). gam and the reference tool see the same training rows, predict the
same test rows, and are scored by the same function. `Quality.versus` compares
the paired per-split scores.

Nothing here skips. A missing R package, a reference that errors, a non-finite
prediction and a case that measures nothing are all failures.
"""

from __future__ import annotations

import csv
import math
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import gamfit

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "bench" / "datasets"

# gam may lose to a tool of the same model class by at most this ratio on the
# mean paired log ratio, however noisy the comparison is.
CEILING = 1.10
# A smaller loss still fails once it is resolved: its one-sided 99% bound over
# the splits lies above this ratio.
MATERIAL = 1.02
RESOLVED_LEVEL = 0.99


@dataclass(frozen=True)
class Split:
    """One training set, the rows to predict, and the truth at those rows."""

    train: pd.DataFrame
    test: pd.DataFrame
    truth: Mapping[str, np.ndarray] = field(default_factory=dict)


Scores = Sequence[float]


class InvalidPrediction(AssertionError):
    """gam returned values that cannot be right, such as a negative probability."""


def require(ok: Any, what: str) -> None:
    if not ok:
        raise InvalidPrediction(what)


# --------------------------------------------------------------------- data


def dataset(name: str) -> pd.DataFrame:
    """A table of bench/datasets."""
    return pd.read_csv(DATASETS / name)


def replicates(simulate: Callable[[np.random.Generator], Split], n: int, seed: int) -> list[Split]:
    """`n` independent draws of a simulation, reproducible from `seed`."""
    return [simulate(np.random.default_rng([seed, i])) for i in range(n)]


def folds(data: pd.DataFrame, k: int, seed: int, group: str | None = None) -> list[Split]:
    """k-fold cross-validation. With `group`, whole groups are held out."""
    rng = np.random.default_rng(seed)
    if group is None:
        label = rng.permutation(len(data)) % k
    else:
        levels = rng.permutation(np.asarray(sorted(data[group].unique())))
        fold_of = {level: i % k for i, level in enumerate(levels)}
        label = data[group].map(fold_of).to_numpy()
    return [
        Split(data[label != i].reset_index(drop=True), data[label == i].reset_index(drop=True))
        for i in range(k)
    ]


# ------------------------------------------------------------------- models


def fit(split: Split, formula: str, **options: Any) -> Any:
    return gamfit.fit(split.train, formula, **options)


def predict(model: Any, data: pd.DataFrame, **options: Any) -> dict[str, np.ndarray]:
    """Every numeric prediction column of a non-survival model, as arrays.

    `eta` and `mean` alias the plug-in linear predictor and its inverse-link
    image: the estimand a reference tool's `predict()` returns.
    """
    table = model.predict(data, return_type="dict", **options)
    out = {name: finite(name, values) for name, values in dict(table).items() if np.asarray(values).dtype.kind in "fiu"}
    if "linear_predictor_plugin" in out:
        out["eta"] = out["linear_predictor_plugin"]
        out["mean"] = out["mean_plugin"]
    return out


def finite(name: str, values: Any, *, tool: bool = False) -> np.ndarray:
    """`values` as an array. `tool` says that they are the reference tool's, not gam's."""
    array = np.asarray(values, dtype=float)
    bad = int(np.sum(~np.isfinite(array)))
    what = f"{name}: {bad} of {array.size} values are not finite"
    if tool:
        assert bad == 0, what
    require(bad == 0, what)
    return array


# ---------------------------------------------------------------- reference

_R_PRELUDE = """
options(warn = 1, digits = 17)
suppressPackageStartupMessages({ %(library)s })
.read <- function(path, levels) {
  d <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  for (name in names(levels)) d[[name]] <- factor(d[[name]], levels = levels[[name]])
  d
}
.con <- file("%(out)s", "w")
.run <- function(.index, train, test) {
  out <- list()
  %(body)s
  for (name in names(out)) {
    value <- as.numeric(out[[name]])
    cat(sprintf("%%d,%%s,%%.17g\\n", .index, name, value), file = .con, sep = "")
  }
}
"""


def run_r(body: str, splits: Sequence[Split], packages: Iterable[str] = ("mgcv",)) -> list[dict[str, np.ndarray]]:
    """Run an R fit on every split, in one R process.

    `body` sees data frames `train` and `test` and stores its results as
    `out$name <- vector`. String columns arrive as factors whose levels are
    those of the training and test rows together.
    """
    with tempfile.TemporaryDirectory(prefix="gam-quality-") as folder:
        out = Path(folder) / "out.csv"
        script = [
            _R_PRELUDE
            % {
                "library": "; ".join(f"library({p})" for p in packages),
                "out": out,
                "body": body,
            }
        ]
        for i, split in enumerate(splits):
            levels: dict[str, list[str]] = {}
            for name in split.train.columns:
                column = split.train[name]
                if not pd.api.types.is_numeric_dtype(column):
                    seen = [column] + ([split.test[name]] if name in split.test else [])
                    levels[name] = sorted({str(v) for part in seen for v in part})
            r_levels = ", ".join(
                f"`{name}` = c({', '.join(_r_string(v) for v in values)})" for name, values in levels.items()
            )
            for role, frame in (("train", split.train), ("test", split.test)):
                path = Path(folder) / f"{role}{i}.csv"
                frame.to_csv(path, index=False, float_format="%.17g")
                kept = "" if role == "train" else f"[intersect(names(.l), names(read.csv('{path}', nrows = 1, check.names = FALSE)))]"
                script.append(f".l <- list({r_levels}); .{role} <- .read('{path}', .l{kept})")
            script.append(f".run({i}, .train, .test)")
        script.append("close(.con); cat('REFERENCE-COMPLETE\\n')")
        source = Path(folder) / "reference.R"
        source.write_text("\n".join(script))
        # Within the limit of a case, so that a tool that hangs is not taken for a slow gam.
        done = subprocess.run(["Rscript", "--vanilla", str(source)], capture_output=True, text=True, check=False, timeout=150)
        assert done.returncode == 0 and done.stdout.rstrip().endswith("REFERENCE-COMPLETE"), (
            f"the R reference failed (exit {done.returncode}):\n{done.stderr[-3000:]}"
        )
        results: list[dict[str, list[float]]] = [{} for _ in splits]
        with out.open() as handle:
            for index, name, value in csv.reader(handle):
                results[int(index)].setdefault(name, []).append(float(value))
    return [{name: finite(f"R {name}", values, tool=True) for name, values in result.items()} for result in results]


def _r_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


# ------------------------------------------------------------------ verdict


@dataclass
class Quality:
    """Collects what one case measured. Every check runs before the case fails."""

    records: list[dict[str, Any]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    def record(self, kind: str, metric: str, ok: bool, tool: str = "", **numbers: Any) -> None:
        """Runs are compared by these names, so a second check of the same name would hide behind the first."""
        assert all((metric, tool) != (r["metric"], r["tool"]) for r in self.records), f"two checks are called {metric!r}"
        self.records.append({"kind": kind, "metric": metric, "tool": tool, "ok": ok, **numbers})

    def bar(self, metric: str, value: float, *, most: float | None = None, least: float | None = None) -> None:
        """An absolute requirement on gam alone, such as error against the truth."""
        assert (most is None) != (least is None), "give exactly one of most= and least="
        value = float(value)
        ok = bool(math.isfinite(value) and (value <= most if most is not None else value >= least))  # type: ignore[operator]
        self.record("bar", metric, ok, gam=value, most=most, least=least)
        if not ok:
            limit = f"at most {most:.6g}" if most is not None else f"at least {least:.6g}"
            self.failures.append(f"{metric} = {value:.6g}, required {limit}")

    def refuses(self, says: str, call: Callable[[], object]) -> None:
        """gam must refuse the call with a message that matches `says`."""
        said = "nothing"
        try:
            call()
        except Exception as error:
            said = str(error)
        self.bar("refused", float(re.search(says, said) is not None), least=1.0)
        if self.failures:
            self.failures.append(f"it said: {said[:500]}")

    def versus(
        self,
        tool: str,
        metric: str,
        gam: Scores,
        reference: Scores,
        *,
        scale: str = "loss",
        ceiling: float | None = None,
    ) -> None:
        """Paired comparison of one score per split, as a log ratio.

        `scale` says what the score is: a positive "loss"; a "score" below 1
        where higher is better (AUC, concordance), whose loss is 1 - score; or
        a "difference", for a loss whose zero is arbitrary, such as a mean
        negative log-likelihood. A difference is held to log(MATERIAL), which is
        0.02 nats a row, unless the case gives a `ceiling`.
        """
        if ceiling is None:
            ceiling = MATERIAL if scale == "difference" else CEILING
        a, b = finite(f"gam {metric}", gam), finite(f"{tool} {metric}", reference, tool=True)
        assert a.shape == b.shape and a.ndim == 1 and a.size > 0, f"{metric}: unpaired scores {a.shape} {b.shape}"
        if scale == "score":
            assert a.max() < 1 and b.max() < 1, f"{metric}: a perfect score has no ratio"
            effect = np.log((1.0 - a) / (1.0 - b))
        elif scale == "difference":
            effect = a - b
        else:
            assert scale == "loss", f"unknown scale {scale!r}"
            assert a.min() > 0 and b.min() > 0, f"{metric}: a loss must be positive to form a ratio"
            effect = np.log(a / b)
        mean = float(effect.mean())
        n = effect.size
        sem = float(effect.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
        lower = mean - float(stats.t.ppf(RESOLVED_LEVEL, n - 1)) * sem if n > 1 else -math.inf
        beyond, resolved = mean > math.log(ceiling), lower > math.log(MATERIAL)
        ok = not (beyond or resolved)
        self.record(
            "versus",
            metric,
            bool(ok),
            tool,
            gam=a.tolist(),
            reference=b.tolist(),
            scale=scale,
            log_ratio=mean,
            sem=None if n == 1 else sem,
            gam_wins=int(np.sum(effect < 0)),
            splits=n,
        )
        if not ok:
            why = f"above the ceiling {math.log(ceiling):.4f}" if beyond else "a resolved loss"
            self.failures.append(
                f"{metric}: gam {a.mean():.6g} against {tool} {b.mean():.6g}, "
                f"log ratio {mean:+.4f} over {n} splits ({why})"
            )

    def finish(self) -> None:
        assert self.records, "the case measured nothing"
        assert not self.failures, "\n".join(self.failures)


# ------------------------------------------------------------------ metrics


def rmse(estimate: np.ndarray, target: np.ndarray) -> float:
    estimate, target = np.asarray(estimate, float), np.asarray(target, float)
    assert estimate.shape == target.shape, f"shapes differ: {estimate.shape} {target.shape}"
    return float(np.sqrt(np.mean((estimate - target) ** 2)))


def spread(values: np.ndarray) -> float:
    return float(np.ptp(np.asarray(values, float)))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def interval_score(target: np.ndarray, low: np.ndarray, high: np.ndarray, level: float) -> float:
    """Winkler score of a central interval: its width plus a penalty per miss."""
    miss = np.maximum(low - target, 0) + np.maximum(target - high, 0)
    return float(np.mean(high - low + 2 / (1 - level) * miss))


def lean(target: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    """How much more often the target lies above the interval than below it."""
    return float(np.mean(target > high) - np.mean(target < low))


def noise(values: Sequence[float]) -> float:
    """What the mean of the values may differ by from its expectation, at 99 %."""
    return 2.576 * float(np.std(values, ddof=1)) / math.sqrt(len(values))


def class_log_loss(labels: np.ndarray, p: np.ndarray) -> float:
    """`labels` are column indices of the probability matrix `p`."""
    chosen = p[np.arange(len(labels)), np.asarray(labels, int)]
    return float(-np.mean(np.log(np.clip(chosen, 1e-12, None))))


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    ratio = np.where(y > 0, y / mu, 1.0)
    return float(2 * np.mean(y * np.log(ratio) - (y - mu)))


def gamma_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return float(2 * np.mean((y - mu) / mu - np.log(y / mu)))


def negbin_nll(y: np.ndarray, mu: np.ndarray, theta: np.ndarray | float) -> float:
    theta = np.broadcast_to(np.asarray(theta, float), np.shape(mu))
    return float(-np.mean(stats.nbinom.logpmf(np.asarray(y).astype(int), theta, theta / (theta + mu))))


def gaussian_nll(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray | float) -> float:
    return float(-np.mean(stats.norm.logpdf(y, mu, sigma)))


def gaussian_crps(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray | float) -> float:
    z = (np.asarray(y, float) - mu) / sigma
    return float(np.mean(sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))))


def auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, bool)
    ranks = stats.rankdata(score)
    positive, negative = int(y.sum()), int((~y).sum())
    assert positive and negative, "AUC needs both classes"
    return float((ranks[y].sum() - positive * (positive + 1) / 2) / (positive * negative))


def concordance(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's C: larger `risk` should fail earlier; tied risks count half."""
    time, event, risk = np.asarray(time, float), np.asarray(event, bool), np.asarray(risk, float)
    earlier = event[:, None] & ((time[:, None] < time[None, :]) | ((time[:, None] == time[None, :]) & ~event[None, :]))
    concordant = (risk[:, None] > risk[None, :]) + 0.5 * (risk[:, None] == risk[None, :])
    assert earlier.any(), "no comparable pair"
    return float(concordant[earlier].mean())

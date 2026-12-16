"""Categorical and compositional responses."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from quality_harness import Quality, Split, class_log_loss, dataset, fit, folds, replicates, require, rmse, run_r

PI = np.pi
CLASSES = ["a", "b", "c"]


def softmax(eta: np.ndarray) -> np.ndarray:
    weights = np.exp(eta - eta.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def draw_labels(rng: np.random.Generator, p: np.ndarray, names: list[str]) -> np.ndarray:
    return np.asarray(names)[(rng.uniform(size=(len(p), 1)) > p.cumsum(axis=1)).sum(axis=1).clip(max=p.shape[1] - 1)]


def multinom(response: str, terms: str) -> str:
    """mgcv numbers the classes from 0 in level order and returns every class."""
    return f"""
  train$code <- as.integer(train${response}) - 1L
  m <- gam(list(code ~ {terms}, ~ {terms}), family = multinom(K = 2), data = train, method = "REML")
  out$p <- t(predict(m, test, type = "response"))"""


def probabilities(split: Split, formula: str, classes: list[str]) -> np.ndarray:
    model = fit(split, formula, family="multinomial")
    p = np.asarray(model.predict(split.test), float)
    require(np.abs(p.sum(axis=1) - 1).max() < 1e-9 and p.min() >= 0, "the class probabilities are negative or do not add up to one")
    return p[:, [list(model.classes_).index(name) for name in classes]]


@dataclass(frozen=True)
class Case:
    name: str
    eta: Callable[[pd.DataFrame], np.ndarray]
    formula: str
    reference: str
    bar: float
    n: int = 600


def linear(d: pd.DataFrame) -> np.ndarray:
    return np.stack([0.8 * d.x - 0.6 * d.z, -0.7 * d.x + 0.4 * d.z + 0.2, 0 * d.x], axis=1)


def smooth(d: pd.DataFrame) -> np.ndarray:
    return np.stack([1.6 * np.sin(1.65 * PI * d.x), 3 / (1 + np.exp(-3 * d.z)) - 1.5, 0 * d.x], axis=1)


def grouped(d: pd.DataFrame) -> np.ndarray:
    flip = np.where(d["group"] == "u", 1.0, -1.0)
    return np.stack([2 * np.tanh(2 * flip * d.x), 0.5 * flip + 0.8 * d.x, 0 * d.x], axis=1)


def tensor(d: pd.DataFrame) -> np.ndarray:
    return np.stack([1.5 * np.sin(PI * d.x), -0.8 * np.cos(PI * d.x) * 2 * d.z, 0 * d.x], axis=1)


CASES = [
    Case("linear", linear, "y ~ x + z", "x + z", 0.06),
    Case("smooth", smooth, "y ~ s(x, k=12) + s(z, k=6)", "s(x, k = 12) + s(z, k = 6)", 0.10),
    Case("smooth_by_group", grouped, "y ~ s(x, by=group, k=8) + group", "s(x, by = group, k = 8) + group", 0.10),
    Case("tensor", tensor, "y ~ te(x, z, k=5)", "te(x, z, k = 5)", 0.10),
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_recovers_class_probabilities(quality: Quality, case: Case) -> None:
    def covariates(rng: np.random.Generator, n: int) -> pd.DataFrame:
        return pd.DataFrame({"x": rng.uniform(-1, 1, n), "z": rng.uniform(-1, 1, n), "group": np.where(np.arange(n) % 2 == 0, "u", "v")})

    grid = covariates(np.random.default_rng(0), 400)
    truth = softmax(np.asarray(case.eta(grid)))

    def simulate(rng: np.random.Generator) -> Split:
        train = covariates(rng, case.n)
        train["y"] = draw_labels(rng, softmax(np.asarray(case.eta(train))), CLASSES)
        return Split(train, grid)

    splits = replicates(simulate, 5, seed=16)
    gam = [rmse(probabilities(s, case.formula, CLASSES), truth) for s in splits]
    reference = [rmse(r["p"].reshape(truth.shape), truth) for r in run_r(multinom("y", case.reference), splits)]
    quality.bar("probability_rmse_to_truth", float(np.mean(gam)), most=case.bar)
    quality.versus("mgcv", "probability_rmse_to_truth", gam, reference)


def test_classifies_penguins(quality: Quality) -> None:
    columns = ["species", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    data = dataset("penguins.csv")[columns].dropna().reset_index(drop=True)
    data["body_mass_g"] /= 1000
    names = sorted(data["species"].unique())
    splits = folds(data, 5, seed=17)
    labels = [s.test["species"].map(names.index).to_numpy() for s in splits]
    terms = " + ".join(f"s({name}, k=5)" for name in columns[1:])
    gam = [probabilities(s, f"species ~ {terms}", names) for s in splits]
    reference = [r["p"].reshape(-1, 3) for r in run_r(multinom("species", terms), splits)]
    chosen, true = np.concatenate([p.argmax(1) for p in gam]), np.concatenate(labels)
    quality.bar("worst_class_recall", min(float(np.mean(chosen[true == k] == k)) for k in range(len(names))), least=0.80)
    quality.bar("held_out_accuracy", float(np.mean(chosen == true)), least=0.90)
    quality.versus(
        "mgcv", "held_out_log_loss",
        [class_log_loss(y, p) for y, p in zip(labels, gam)], [class_log_loss(y, p) for y, p in zip(labels, reference)], scale="difference",
    )


def test_continuation_ratio(quality: Quality) -> None:
    """An ordinal response as stacked binary stages with a shared smooth."""
    cuts, x = np.array([-0.8, 0.1, 0.9]), np.linspace(-3, 3, 40)
    grid = pd.DataFrame({"x": np.tile(x, 3), "stage": np.repeat(["s1", "s2", "s3"], 40)})
    target = 0.9 * np.sin(PI * grid.x / 3) + np.repeat(cuts, 40)

    def simulate(rng: np.random.Generator) -> Split:
        values = rng.uniform(-3, 3, 500)
        rows = []
        for stage, cut in enumerate(cuts):
            stop = rng.uniform(size=values.size) < 1 / (1 + np.exp(-(0.9 * np.sin(PI * values / 3) + cut)))
            rows.append(pd.DataFrame({"x": values, "stage": f"s{stage + 1}", "y": stop.astype(int)}))
            values = values[~stop]
        return Split(pd.concat(rows, ignore_index=True), grid)

    splits = replicates(simulate, 8, seed=18)
    formula = "y ~ s(x, k=10) + stage"
    gam = [rmse(np.asarray(fit(s, formula, family="binomial").predict(grid, return_type="dict")["linear_predictor_plugin"]), target) for s in splits]
    body = f'm <- gam({formula}, family = binomial(), data = train, method = "REML"); out$eta <- predict(m, test)'
    reference = [rmse(r["eta"], target) for r in run_r(body, splits)]
    quality.bar("eta_rmse_to_truth", float(np.mean(gam)), most=0.25)
    quality.versus("mgcv", "eta_rmse_to_truth", gam, reference)

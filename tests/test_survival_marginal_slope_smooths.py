"""Survival marginal-slope models whose baseline and slope are smooths: their fits end, and what
they predict are survival curves that move with the score. Each of these once did not return."""

import time

import numpy as np
import pandas as pd
import pytest

import gamfit


def _fit(data: pd.DataFrame, baseline: str, slope: str, seconds: float) -> gamfit.Model:
    started = time.monotonic()
    model = gamfit.fit(
        data,
        f"Surv(entry, exit, event) ~ {baseline}",
        survival_likelihood="marginal-slope",
        z_column="score",
        slope_formula=slope,
    )
    assert time.monotonic() - started < seconds
    return model


def _survival(model: gamfit.Model, rows: pd.DataFrame, ages: np.ndarray) -> np.ndarray:
    survival = np.asarray(model.predict(rows).survival_at(ages), dtype=float)
    assert survival.shape == (len(rows), len(ages))
    assert np.all((survival >= 0.0) & (survival <= 1.0))
    assert np.all(np.diff(survival, axis=1) <= 1e-9)
    return survival


def test_smooth_slopes_of_3000_lives_are_fitted_within_a_minute() -> None:
    rng = np.random.default_rng(123)
    n = 3000
    bmi, hba1c, score = rng.normal(27.0, 4.5, n), rng.normal(5.8, 0.7, n), rng.normal(size=n)
    entry = rng.uniform(40.0, 65.0, n)
    log_scale = np.log(18.0) - 0.04 * (bmi - 27.0) - 0.3 * (hba1c - 5.8) - 0.10 * score
    death, end = np.exp(log_scale) * rng.weibull(1.45, n), rng.uniform(6.0, 32.0, n)
    data = pd.DataFrame(
        {
            "entry": entry,
            "exit": entry + np.minimum(death, end),
            "event": (death <= end).astype(float),
            "bmi": bmi,
            "hba1c": hba1c,
            "score": score,
        }
    )
    smooths = "s(bmi) + s(hba1c)"
    model = _fit(data, smooths, smooths, 60.0)
    # A higher HbA1c shortens these lives.
    ages = np.array([60.0, 70.0])
    low, high = (_survival(model, data.head(8).assign(hba1c=value), ages) for value in (5.0, 7.0))
    assert np.all((0.0 < high) & (high < low) & (low < 1.0))


def test_a_surface_over_three_clusters_is_fitted_within_90_seconds() -> None:
    """Between clusters that lie far apart many surfaces are nearly the same. The search stood
    still with a large residual, or a block of the slope was dropped (#808)."""
    rng = np.random.default_rng(0)
    clusters = []
    for center in rng.normal(0.0, 5.0, (3, 3)):
        places, score = center + rng.normal(0.0, 0.5, (70, 3)), rng.normal(size=70)
        baseline = -0.4 + 0.3 * places[:, 0] - 0.2 * places[:, 1]
        eta = baseline + np.exp(0.2 * places[:, 0] - 0.1 * places[:, 2]) * score
        entry, end = 40.0 + rng.uniform(0.0, 10.0, 70), 3.0 + rng.uniform(0.0, 7.0, 70)
        death = -np.log(1.0 - rng.uniform(size=70)) / np.maximum(0.02 * np.exp(0.5 * eta), 1e-12)
        columns = {"entry": entry, "exit": entry + np.clip(death, 0.01, end), "score": score}
        columns |= {"event": (death < end).astype(float)}
        columns |= {name: places[:, axis] for axis, name in enumerate(("PC1", "PC2", "PC3"))}
        clusters.append(pd.DataFrame(columns))
    data = pd.concat(clusters, ignore_index=True)
    surface = "matern(PC1, PC2, PC3, centers=8)"
    model = _fit(data, surface, surface, 90.0)
    ages = np.linspace(40.0, 60.0, 41)
    low, high = (_survival(model, data.assign(score=score), ages) for score in (-1.0, 1.0))
    assert np.abs(high - low).max() > 1e-6


@pytest.mark.slow
def test_the_lives_of_a_biobank_are_fitted_within_seven_minutes() -> None:
    """Every start of the search was once refused at this size."""
    rng = np.random.default_rng(0xA0B10B)
    n = 195_780
    places = np.clip(
        rng.normal([0.024, 0.081, -0.009], [0.042, 0.030, 0.036], (n, 3)),
        [-0.34, -0.19, -0.31],
        [0.12, 0.14, 0.056],
    )
    sex, score = (rng.uniform(size=n) < 0.39).astype(float), rng.normal(size=n)
    entry = np.clip(rng.normal(45.0, 18.0, n), 1.5, 122.0)
    risk = 0.34 * score + 0.15 * sex + places @ [2.4, -1.6, 1.9] + rng.normal(size=n)
    data = pd.DataFrame(places, columns=["PC1", "PC2", "PC3"]).assign(
        entry=entry,
        exit=np.maximum(np.minimum(entry + rng.gamma(1.7, 4.4, n) + 0.05, 122.5), entry + 1e-3),
        event=(risk >= np.median(risk)).astype(float),
        sex=sex,
        score=score,
    )
    surface = "duchon(PC1, PC2, PC3, centers=10, order=1)"
    model = _fit(data, f"{surface} + sex", surface, 420.0)
    ages = np.linspace(30.0, 90.0, 13)
    low, high = (_survival(model, data.head(16).assign(score=score), ages) for score in (-1.0, 1.0))
    assert np.all(high[:, -1] < low[:, -1])

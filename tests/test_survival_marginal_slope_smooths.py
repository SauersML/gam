"""A survival marginal-slope model whose baseline and slope are smooths of two covariates."""

import time

import numpy as np
import pandas as pd

import gamfit


def test_smooth_slopes_of_3000_lives_are_fitted_within_a_minute() -> None:
    """The fit once did not return."""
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
    started = time.monotonic()
    model = gamfit.fit(
        data,
        "Surv(entry, exit, event) ~ s(bmi) + s(hba1c)",
        survival_likelihood="marginal-slope",
        z_column="score",
        slope_formula="s(bmi) + s(hba1c)",
    )
    assert time.monotonic() - started < 60.0

    survival = np.asarray(model.predict(data.head(8)).survival, dtype=float)
    assert survival.shape[0] == 8
    assert np.all((survival > 0.0) & (survival < 1.0))
    # A higher HbA1c shortens these lives.
    ages = [60.0, 70.0]
    low, high = (
        np.asarray(model.predict(data.head(8).assign(hba1c=value)).survival_at(ages))
        for value in (5.0, 7.0)
    )
    assert np.all(high < low)

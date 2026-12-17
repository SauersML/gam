"""A once-only disease and death, with a covariate, and a forecast."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 100
ids = np.array([f"s{i}" for i in range(n)])
risk = rng.standard_normal(n)
death = rng.exponential(1 / 0.15, n)
disease = rng.exponential(1 / (0.25 * np.exp(0.5 * risk)))
end = np.minimum(death, 4.0)

subjects = pd.DataFrame({"id": ids, "entry": 0.0, "exit": end})
covariates = pd.DataFrame({"id": ids, "start": 0.0, "risk": risk})
events = pd.concat([
    pd.DataFrame({"id": ids[disease < end], "time": disease[disease < end], "mark": "disease"}),
    pd.DataFrame({"id": ids[death < 4.0], "time": death[death < 4.0], "mark": "death"}),
]).sort_values(["id", "time"], ignore_index=True)

model = gamfit.fit_event_history(
    subjects,
    events,
    covariates,
    ["s(time, by=risk)", "s(time)"],
    marks={"disease": "once", "death": "terminal"},
    reference_profiles=np.array([0]),
)

print(model.baseline_rates({"risk": 0.0}, times=[1.0, 2.0]))
print(model.forecast_history(entry=0.0, exit=2.0, events=[], covariates={"risk": 1.0}, horizons=[3.0], stratum=0))

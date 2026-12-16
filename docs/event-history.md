# Event histories

Use this when each person can have several kinds of events over time, some of them
repeatedly, and one of them (such as death) ends follow-up. The model gives each
kind of event its own rate, and links them through hidden traits that change over
time and are shared by all of a person's events.

```python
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
events = pd.concat([
    pd.DataFrame({"id": ids[disease < end], "time": disease[disease < end], "mark": "disease"}),
    pd.DataFrame({"id": ids[death < 4.0], "time": death[death < 4.0], "mark": "death"}),
]).sort_values(["id", "time"], ignore_index=True)
covariates = pd.DataFrame({"id": ids, "start": 0.0, "risk": risk})

model = gamfit.fit_event_history(
    subjects, events, covariates,
    ["s(time, by=risk)", "s(time)"],             # one formula per mark, in order
    marks={"disease": "once", "death": "terminal"},
    reference_profiles=np.array([0]),
)
print(model.baseline_rates({"risk": 0.0}, times=[1.0, 2.0]))
print(model.forecast_history(entry=0.0, exit=2.0, events=[], covariates={"risk": 0.0},
                             horizons=[3.0], stratum=0))
```

## The tables

| Table | Columns |
| --- | --- |
| `subjects` | `id`, `entry`, `exit` |
| `events` | `id`, `time`, `mark` |
| `covariates` | `id`, `start`, and one column per covariate. Add a row when a value changes. |

A mark is `"recurrent"`, `"once"` or `"terminal"`.

## Reading the result

- **Baseline rates.** With `reference_profiles`, the baseline is the event rate
  among people with that covariate profile who are still alive and at risk. Without
  it, it is the rate before any selection, which is not what you would observe in
  survivors.
- **Forecasts.** `forecast` continues a training subject, `forecast_history` a new
  one, and `population_forecast` the reference population. They return
  probabilities for once-only and terminal marks and expected counts for recurrent
  ones. Horizons must lie within the follow-up of the cohort.
- **Uncertainty.** These use the estimated parameters. The
  `posterior_predictive_*` versions average over the uncertainty in them, and take
  longer.
- **Number of hidden traits.** gamfit adds one at a time for as long as the
  approximate marginal likelihood improves. The cost grows quickly with each one.
- **Censoring** has to be unrelated to the future events of a person, given the
  covariates.

On the command line, use `gam fit-events`; `gam fit-events --help` lists its
options.

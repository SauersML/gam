# Survival models

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
n = 400
data = pd.DataFrame({"age": rng.uniform(40, 80, n), "bmi": rng.normal(27, 4, n)})
time = rng.exponential(10 * np.exp(-0.04 * (data.age - 60) - 0.05 * (data.bmi - 27)))
censored = rng.uniform(2, 25, n)
data["entry"] = 0.0
data["exit"] = np.minimum(time, censored)
data["event"] = (time <= censored).astype(float)

model = gamfit.fit(data, "Surv(entry, exit, event) ~ s(age) + bmi")
prediction = model.predict(data.head(5))
print(prediction.survival_at([1, 5, 10]))   # one row per person, one column per time
```

More about the returned object is under
[Survival predictions](predictions.md#survivalprediction).

## The response

| Response | Data |
| --- | --- |
| `Surv(time, event)` | Right-censored. `event` is 1 if it happened at `time`, 0 if follow-up ended. |
| `Surv(entry, exit, event)` | The same, for people who are observed only from `entry` on (left truncation). |
| `Surv(entry, exit, cause)` | Competing risks: 0 for censored, then 1, 2, ... for the causes. |
| `SurvInterval(left, right, event)` | The event is known to lie between `left` and `right`. |

If age is the time scale, `entry` is the age at recruitment. Leaving it out would
credit people with years in which their death could not have been recorded.

## Which model?

Set `survival_likelihood=`:

| Value | Model | Use it when |
| --- | --- | --- |
| `"transformation"` (default) | Flexible baseline, with covariates acting on the log cumulative hazard | You have no particular baseline in mind. |
| `"weibull"` | Weibull baseline | You want few parameters or need to extrapolate. |
| `"location-scale"` | Location and spread of log time, each with a formula | Hazards are not proportional; see [Location-scale models](location-scale.md). |
| `"marginal-slope"` | Baseline plus a score whose effect varies | You have a risk score; see [Marginal-slope models](marginal-slope.md). |
| `"latent"` | Parametric baseline with unobserved differences between people | You need frailty or interval censoring. |
| `"latent-binary"` | The same, for whether the event happened in a window | You know only yes or no per window. |

On the command line the option is `--survival-likelihood`.

## Baseline shape

`baseline_target=` starts from a parametric hazard: `"weibull"`, `"gompertz"`
(hazard rises exponentially, as adult mortality does), `"gompertz-makeham"` (the
same plus a constant), or `"linear"`. A `timewiggle` term lets the data depart
from it:

```python
model = gamfit.fit(
    data,
    "Surv(entry, exit, event) ~ s(age) + bmi + timewiggle(internal_knots=6)",
    baseline_target="gompertz",
)
```

`baseline_scale`, `baseline_shape`, `baseline_rate` and `baseline_makeham` set its
parameters; without them gamfit picks values from the data.

## Competing risks

Code the causes 1, 2, ... in the event column. The model fits one hazard per cause
and returns the cumulative incidence: the probability of each cause by each time,
given that the others can happen first.

```python
relapse, death = rng.exponential(15 * np.exp(-0.04 * (data.age - 60))), rng.exponential(25, n)
first = np.minimum(relapse, death)
data["exit"] = np.minimum(first, censored)
data["cause"] = np.where(first > censored, 0.0, np.where(relapse < death, 1.0, 2.0))

model = gamfit.fit(data, "Surv(entry, exit, cause) ~ s(age)")
people = data.head(5)
prediction = model.predict(people)
print(prediction.times)
print(prediction.cif.shape)                 # (causes x people, times)
print(prediction.overall_survival.shape)    # (people, times)
```

If the causes need different formulas, fit one model per cause and combine them:

```python
data["relapse"], data["death"] = (data.cause == 1).astype(float), (data.cause == 2).astype(float)
parts = {
    "relapse": gamfit.fit(data, "Surv(entry, exit, relapse) ~ s(age)").predict(people),
    "death": gamfit.fit(data, "Surv(entry, exit, death) ~ age").predict(people),
}
incidence = gamfit.competing_risks_cif(parts, times=[1, 5, 10])
print(incidence.cif[0])                     # relapse: one row per person
```

One minus the survival of a single cause is not its probability when other causes
compete; use the cumulative incidence.

## Uncertainty

`predict(..., interval=0.95)` adds standard errors, such as
`prediction.survival_se_at(times)` for location-scale models and `cif_se` for
competing risks. Competing risks need `covariance_mode="conditional"`, because
they have no correction for smoothing uncertainty yet.

## Frailty

People differ in ways you did not measure. `frailty_kind="hazard-multiplier"`
gives each person a log-normal multiplier on the hazard and estimates its spread:

```python
model = gamfit.fit(
    data,
    "Surv(entry, exit, event) ~ s(age) + bmi",
    survival_likelihood="latent",
    baseline_target="gompertz",
    frailty_kind="hazard-multiplier",
    hazard_loading="full",
)
```

`frailty_sd=` fixes the spread instead. Marginal-slope models accept only
`frailty_kind="gaussian-shift"` with a fixed `frailty_sd`.

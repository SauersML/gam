# Survival models

```python
import numpy as np
import pandas as pd
import gamfit

# 228 people with advanced lung cancer, in days. status is 2 for a death.
data = pd.read_csv("https://vincentarelbundock.github.io/Rdatasets/csv/survival/cancer.csv")
data = data[["time", "status", "age", "sex"]]
data["dead"] = data.status - 1

model = gamfit.fit(data, "Surv(time, dead) ~ s(age) + sex")
prediction = model.predict(data.head(5))
print(prediction.survival_at([180, 365, 730]))   # one row per person, one column per time
```

More about the returned object is under
[Survival predictions](predictions.md#survivalprediction).

To see how well the model predicts, score it on rows it has not seen:

```python
train, test = data[::2], data[1::2]
weibull = gamfit.fit(train, "Surv(time, dead) ~ s(age) + sex", survival_likelihood="weibull")
print(weibull.predict(test).metrics(test.time, test.dead))
```

`concordance` is the share of comparable pairs in which the person with the higher
predicted risk died first; 0.5 is chance. It judges the order alone. `brier` also asks
whether the probabilities are right: it is the squared error of the survival curves, and
smaller is better. `brier_skill` is the share by which it is below the error of the
Kaplan-Meier curve, which gives everybody the same chances.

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

The noise of a location-scale model is `gaussian`. Add
`survmodel(distribution=logistic)` or `survmodel(distribution=gumbel)` to the
formula to change it.

## Baseline shape

`baseline_target=` starts from a parametric hazard: `"weibull"`, `"gompertz"`
(hazard rises exponentially, as adult mortality does), `"gompertz-makeham"` (the
same plus a constant), or `"linear"`. The default model adds a smooth curve in
log time to it, so the data can depart from it:

```python
model = gamfit.fit(
    data,
    "Surv(time, dead) ~ s(age) + sex",
    baseline_target="gompertz",
)
```

In a marginal-slope model, `timewiggle(internal_knots=6)` in the formula does that
for a baseline other than `"linear"`. The other models refuse it. A location-scale
model bends log time by itself when a `noise_formula` lets the scale vary.

`baseline_scale`, `baseline_shape`, `baseline_rate` and `baseline_makeham` set its
parameters; without them gamfit picks values from the data. One that the chosen
baseline does not have is refused, and a `"weibull"` model refuses any baseline but
its own.

## Competing risks

Code the causes 1, 2, ... in the event column. The model fits one hazard per cause
and returns the cumulative incidence: the probability of each cause by each time,
given that the others can happen first.

```python
rng = np.random.default_rng(0)
n = 500
age = rng.uniform(40, 80, n)
relapse, death = rng.exponential(15 * np.exp(-0.04 * (age - 60))), rng.exponential(25, n)
first, censored = np.minimum(relapse, death), rng.uniform(2, 25, n)
cohort = pd.DataFrame({
    "age": age,
    "time": np.minimum(first, censored),
    "cause": np.where(first > censored, 0.0, np.where(relapse < death, 1.0, 2.0)),
})

model = gamfit.fit(cohort, "Surv(time, cause) ~ age")
people = cohort.head(3)
prediction = model.predict(people)
print(prediction.times)
print(prediction.cif.shape)                 # (causes x people, times)
print(prediction.overall_survival.shape)    # (people, times)
```

If the causes need different formulas, fit one model per cause and combine them:

```python
cohort["relapse"] = (cohort.cause == 1).astype(float)
cohort["death"] = (cohort.cause == 2).astype(float)
people = cohort.head(3)
parts = {
    "relapse": gamfit.fit(cohort, "Surv(time, relapse) ~ s(age)", survival_likelihood="weibull").predict(people),
    "death": gamfit.fit(cohort, "Surv(time, death) ~ age", survival_likelihood="weibull").predict(people),
}
incidence = gamfit.competing_risks_cif(parts, times=[1, 5, 10])
print(incidence.cif[0])                     # relapse: one row per person
```

One minus the survival of a single cause is not its probability when other causes
compete; use the cumulative incidence.

## Uncertainty

With `predict(..., interval=0.95)`, `prediction.survival_interval_at(times)` returns
the lower and upper limits of the survival curve. The limits are computed for each
row and each time, which can be slow; `time_grid=[1, 5, 10]` in `predict` asks for
those times only.

Competing risks have limits too: `prediction.cif_lower` and `prediction.cif_upper`,
beside the standard error `cif_se`. They have no correction for smoothing
uncertainty yet.

## Frailty

People differ in ways you did not measure. `frailty_kind="hazard-multiplier"`
gives each person a log-normal multiplier on the hazard and estimates its spread.
Expect a long fit, and try it on a small part of your data first.

```python no-exec
model = gamfit.fit(
    data,
    "Surv(time, dead) ~ s(age) + sex",
    survival_likelihood="latent",
    baseline_target="gompertz",
    frailty_kind="hazard-multiplier",
    hazard_loading="full",
)
```

`frailty_sd=` fixes the spread instead. Marginal-slope models accept only
`frailty_kind="gaussian-shift"` with a fixed `frailty_sd`.

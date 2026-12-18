# Marginal-slope models

Use this when you have a risk score and its effect differs between people: by age,
ancestry or site. An ordinary regression gives the score one slope. A
marginal-slope model has two formulas:

- the main formula is the **baseline**: the average risk at each value of the
  covariates;
- `slope_formula` is the **slope**: how strongly one standard deviation of the
  score moves risk there, on the probit scale. It may be negative.

![Risk over two covariates for a low and a high score; the gap between the two surfaces is the effect of the score](images/marginal_slope_3d.png)

## A binary outcome

```python
import numpy as np
import pandas as pd
from scipy.stats import norm
import gamfit

rng = np.random.default_rng(0)
n = 600
data = pd.DataFrame({"age": rng.uniform(40, 70, n), "score": rng.normal(0, 1, n)})
slope = 0.3 + 0.03 * (data.age - 40)
data["case"] = (rng.uniform(size=n) < norm.cdf(-0.5 + 0.03 * (data.age - 55) + slope * data.score)).astype(float)

model = gamfit.fit(
    data,
    "case ~ s(age)",
    family="bernoulli-marginal-slope",
    z_column="score",
    slope_formula="s(age)",
)
new = pd.DataFrame({"age": [45.0, 65.0], "score": [1.0, 1.0]})
print(model.predict(new))                    # probabilities
print(model.predict(new, interval=0.95))
```

On the command line:

```bash
gam fit train.csv 'case ~ s(age)' --slope-formula 's(age)' --z-column z --out model.gam
```

## Time to event

```python
time = rng.exponential(10 * np.exp(-0.04 * (data.age - 55) - 0.5 * data.score))
censored = rng.uniform(2, 25, n)
data["entry"], data["exit"], data["event"] = 0.0, np.minimum(time, censored), (time <= censored).astype(float)

model = gamfit.fit(
    data,
    "Surv(entry, exit, event) ~ s(age)",
    survival_likelihood="marginal-slope",
    z_column="score",
    slope_formula="s(age)",
)
print(model.predict(data.head(3)).survival_at([1, 5, 10]))
```

`config={"slope_time_k": 6}` also lets the slope change during follow-up.

## A score that shifts with the covariates

A raw score often has a different mean or spread at different covariate values;
polygenic scores shift with ancestry. Let gamfit standardize it first. Pass
`transformation_normal_stage1` instead of `z_column`:

```python
cohort = data.head(300).copy()
cohort["raw_score"] = 0.05 * (cohort.age - 55) + cohort.score
cohort["family"] = np.arange(300) // 2

model = gamfit.fit(
    cohort,
    "case ~ s(age)",
    family="bernoulli-marginal-slope",
    slope_formula="s(age)",
    transformation_normal_stage1=gamfit.CtnStage1(
        response="raw_score",
        covariates="age",
        group_column="family",               # relatives stay in the same fold
        folds=2,
    ),
)
print(model.transformation_score(cohort.head(3)))   # the standardized score
```

The standardization is fitted on other folds than the rows it is applied to. It is
saved with the model, so new data need only the raw score. The intervals do not
include its own uncertainty.

## What gamfit assumes about the score

The baseline is the *average* risk, so gamfit needs the distribution of the score
at each covariate value. By default it estimates that distribution and checks
whether a standard normal is good enough. To decide yourself, set
`config={"latent_measure": ...}`:

| Value | Distribution |
| --- | --- |
| `"auto"` | Normal if the data agree, otherwise estimated. The default. |
| `"gaussian"` | Normal. The fit stops if the data clearly disagree. |
| `"global-empirical"` | Estimated once for everyone. |
| `"conditional-location-scale"` | Estimated, with mean and spread that change with the covariates. |

With the last one the model uses the score less its mean, divided by its spread, both at
the person's covariates. `model.latent_conditional_residual(new)` returns that number,
and `None` for a model with another distribution. If its spread in new data is far from
one, the score behaves differently there.

## More options

- **Several scores** (survival only): write one term per score in `slope_formula`,
  such as `slope(score_a, s(age)) + slope(score_b, s(age))`. Their correlation is taken
  into account, and one distribution is chosen for all of them together.
- **Known average risk**: put `norm.ppf(prevalence)` in a column, pass it as
  `offset=`, and use `case ~ 1`. Only the slope is then estimated.
  `noise_offset=` does the same for a known part of the slope.
- **Extra genetic features**: `residual_columns=[...]` adds columns that the score
  left out, all shrunk together. Each must have mean zero given the covariates.
- **Several principal components**: use `matern(pc1, pc2, pc3)` in both formulas
  with `scale_dimensions=True`.
- **Frailty** (survival): `frailty_kind="gaussian-shift"` with a fixed
  `frailty_sd`.

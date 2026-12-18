# Location-scale models

An ordinary GAM models the mean and assumes the noise is the same everywhere. A
location-scale model gives the noise a formula too. Use it when the spread
changes with a covariate and your intervals should widen and narrow with it.

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 500)
train = pd.DataFrame({"x": x, "y": np.sin(2 * np.pi * x) + rng.normal(0, 0.1 + 0.4 * x)})
new = pd.DataFrame({"x": [0.1, 0.5, 0.9]})

model = gamfit.fit(train, "y ~ s(x)", noise_formula="s(x)")
bands = model.predict(new, interval=0.95, observation_interval=True)
print(bands[["posterior_mean", "noise_scale", "observation_lower", "observation_upper"]])
```

`noise_formula` takes terms only, with no `y ~`. On the command line it is
`--predict-noise`:

```bash
gam fit train.csv 'y ~ s(x)' --predict-noise 's(x)' --out model.gam
```

## What `noise_formula` models

| Response | Second parameter |
| --- | --- |
| Gaussian | standard deviation |
| Gamma | shape |
| Beta | precision |
| Negative binomial | size |
| Tweedie | dispersion |
| Binomial | scale of the latent variable |
| Survival, with `survival_likelihood="location-scale"` | scale of log time |

A **binomial** response says little about scale, so its noise formula has to be
linear and name at least one covariate, such as `noise_formula="x"`.

A **weight** of 2 in `weights=` means the row was seen twice. It does not narrow the
row's own interval. If you know that some rows are measured more precisely, say so in
the noise: for a Gaussian response, `noise_offset=` names a column that holds
`-0.5 * log(precision)`.

For **survival** data:

```python
n = 400
age = rng.uniform(40, 80, n)
time = 20 * rng.weibull(1 + (age - 40) / 40, n) * np.exp(-0.03 * (age - 60))
censored = rng.uniform(5, 40, n)
cohort = pd.DataFrame({"entry": 0.0, "exit": np.minimum(time, censored),
                       "event": (time <= censored).astype(float), "age": age})

model = gamfit.fit(cohort, "Surv(entry, exit, event) ~ s(age)",
                   survival_likelihood="location-scale", noise_formula="s(age)")
prediction = model.predict(cohort.head(3), interval=0.95, time_grid=[1, 5, 10])
print(prediction.survival_at([1, 5, 10]))
lower, upper = prediction.survival_interval_at([1, 5, 10])
```

A slope kept in a range and a smooth with a [`shape=`](formulas.md#shape-constrained-smooths)
hold in both formulas, unless the response is binomial or a survival time.

`noise_formula` cannot be combined with `slope_formula`, `firth` or
`family="transformation-normal"`.

## When the shape changes too

A location-scale model keeps the family's shape and moves its centre and spread.
If skewness or tails also change with the covariates, fit the whole distribution
with `family="transformation-normal"`; see
[Transformation-normal](families-and-links.md#transformation-normal).

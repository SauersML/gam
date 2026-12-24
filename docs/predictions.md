# Predictions

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 500)
data = pd.DataFrame({"x": x, "y": np.sin(x) + rng.normal(0, 0.3, 500)})
train, held_out = data[:350], data[350:]
new = pd.DataFrame({"x": [2.0, 5.0, 8.0]})

model = gamfit.fit(train, "y ~ s(x)")
print(model.predict(new))                 # 1-D array of means
print(model.predict(new, interval=0.95))  # table with bands
```

## Which interval?

| Question | Call | Columns |
| --- | --- | --- |
| Where is the mean? | `interval=0.95` | `posterior_mean_lower`, `posterior_mean_upper` |
| Where will a new observation fall? | `interval=0.95, observation_interval=True` | also `observation_lower`, `observation_upper` |
| The same, without trusting the model | `interval="conformal", calibration=held_out` | `posterior_mean_lower`, `posterior_mean_upper` hold the conformal band |

The mean interval is a pointwise credible interval. It includes the uncertainty
in the smoothing parameters whenever the fit could compute it; the result says so
in `covariance_source`. For a band that covers a whole curve at once, see
[Term effects](partial-effects.md). With `shape=` on a smooth, the interval is too
narrow at a step or a corner of the curve: see
[Shape constraints](formulas.md#shape-constrained-smooths).

Counts and yes/no outcomes take single values, and the band for a new observation ends at
two of them. So by the model it holds at least the share you asked for, and often more.

An upper limit can be `inf`. Under the links `inverse` and `inverse-squared`, the default
of the inverse Gaussian family, the mean has no upper limit where the interval of the
linear predictor reaches zero.

`predict` refuses every row when the data hardly determine the mean of one training
row, because no posterior mean can be computed then. This happens in nearly separated
yes/no models, and in others when one row lies far out. The fit and its summary still
work. In a nearly separated model, fewer columns or more events help.

## Conformal intervals

A conformal band covers a new observation at the stated rate even if the model is
wrong, provided new rows come from the same population as the labelled rows.

```python
split = model.predict(new, interval="conformal", calibration=held_out, conformal_level=0.9)
full = model.predict(new, interval="conformal", training_data=train, conformal_level=0.9)
```

- `calibration` takes labelled rows that were not used in the fit. It works for
  every standard family. If the model has weights, these rows and the new ones
  both need the weight column, because a row with a larger weight has less noise.
- `training_data` takes the training rows and needs no held-out data. It
  supports fewer models, and says so when it does not support yours. The column
  `conformal_certificate` is 0, 1 or 2 where the guarantee holds and negative
  where it does not.

## Columns

| Column | Meaning |
| --- | --- |
| `posterior_mean` | The prediction: the mean response, averaged over the uncertainty in the coefficients. |
| `mean_plugin` | The mean at the estimated coefficients. Slightly different under a curved link. |
| `linear_predictor_plugin` | The linear predictor at the estimated coefficients. |
| `posterior_mean_standard_error` | Standard error on the response scale. |
| `linear_predictor_standard_error` | Standard error of the linear predictor. |
| `noise_scale` | The fitted scale, for [location-scale models](location-scale.md). |

[Marginal-slope](marginal-slope.md) models name the prediction `mean`, and
multinomial models return one column per class.

A binomial model predicts every row, also a row of a group without a single event. For
such a row the prediction is an approximation of the posterior mean, and a probability near
zero can be many times too large or too small. Read it together with its standard error,
above all under a cloglog link.

Under a log link the prediction of a row far from the data can be much too large. Read it
together with its standard error. Where the variance is too large for a number, the
prediction and its interval are NaN, `mean_plugin` is still given, and gamfit warns with
the number of such rows. The other rows are not affected.

`return_type="dict"` (or `"pandas"`, `"polars"`, `"pyarrow"`, `"numpy"`) sets the
type of the table. `id_column="patient"` copies an identifier into it.

On the command line:

```bash
gam predict model.gam new.csv --out predictions.csv --uncertainty --level 0.95
```

## Survival predictions {#survivalprediction}

A survival model predicts curves. Ask for them at the times you need:

```python
# Time in days; status is 2 for a death.
lung = pd.read_csv("https://vincentarelbundock.github.io/Rdatasets/csv/survival/cancer.csv")
lung = lung[["time", "status", "age", "sex"]]
lung["dead"] = lung.status - 1

prediction = gamfit.fit(lung, "Surv(time, dead) ~ s(age) + sex").predict(lung.head(5))
days = [180, 365, 730]
print(prediction.survival_at(days))                 # one row per person, one column per time
print(prediction.hazard_at(days))
print(prediction.cumulative_hazard_at(days))
pd.DataFrame(prediction.survival_at(days), columns=days).to_csv("survival.csv")
```

Competing risks are under [Survival models](survival.md#competing-risks).

## The design matrix

For a contrast that gamfit does not offer, take the design and compute it
yourself:

```python
design = model.design_matrix(new)
eta = design.offset + design.matrix @ design.coefficients
variance = np.einsum("ij,jk,ik->i", design.matrix, design.covariance_conditional, design.matrix)
```

`covariance_smoothing_corrected` also includes smoothing uncertainty, and is
`None` when the fit has none. It belongs to a curve that is averaged over the smoothing
parameters, whose coefficients are `design.posterior_center_smoothing_corrected`. The
default intervals of `predict` are centred on this curve, and under a straight link it is
the estimate too. With `covariance_mode="conditional"` the interval and, under a straight
link, `posterior_mean` belong to the posterior at the best smoothing parameters instead, so
in a fit without constraints the prediction there is `mean_plugin`. `design.coefficients` are those at the best smoothing parameters, which
can flatten a bend that the data still allow; `linear_predictor_plugin` is their curve.

Under a curved link `predict` averages over the normal distribution nearest to the
posterior. The centre of the one with `covariance_conditional` is `design.posterior_center`,
and it too lies beside `design.coefficients`. The covariances here are those of these
distributions and differ from those of the summary where the data say little. A centre is
`None` when the data say too little to find it.

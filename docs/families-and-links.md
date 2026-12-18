# Families and links

Choose the family by the kind of response. If you leave `family=` out, gamfit looks
at the column.

| Response | Family | Chosen by default |
| --- | --- | --- |
| Any number | `gaussian` | yes |
| Any number, with outliers | `student-t` | |
| Any number, one part of the distribution | `expectile` | |
| 0 or 1 | `binomial` | yes |
| Two labels | `binomial`; the label that sorts last is the event | |
| Three or more labels | `multinomial` | |
| Counts: whole numbers, some above 1 | `poisson` | yes |
| Counts that vary more than Poisson | `negative-binomial` | |
| Positive | `gamma`, `inverse-gaussian` | |
| Zero or positive (claims, rainfall) | `tweedie` | |
| Strictly between 0 and 1 | `beta` | |
| Time to event | written as `Surv(...)`; see [Survival models](survival.md) | yes |

Ratings such as 1 to 5 look like counts. Pass `family="gaussian"` if you want to
model their mean.

## One example per family

Every example simulates its data, fits a model and predicts. The same models are
complete scripts in
[`examples/`](https://github.com/SauersML/gam/tree/main/examples).

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
n = 300
x = rng.uniform(0, 1, n)
curve = np.sin(2 * np.pi * x)
new = pd.DataFrame({"x": [0.25, 0.75]})


def fit(y, **options):
    model = gamfit.fit(pd.DataFrame({"x": x, "y": y}), "y ~ s(x)", **options)
    print(model.predict(new))
    return model
```

### Gaussian

```python
fit(curve + rng.normal(0, 0.3, n))
```

### Student-t: outliers

The scale and the degrees of freedom are estimated.

```python
model = fit(curve + 0.3 * rng.standard_t(3, n), family="student-t")
print(model.student_t_sigma, model.student_t_nu)
```

### Expectile: the tails

An expectile is to the mean what a quantile is to the median. Several levels fit
together and never cross.

```python
fit(curve + rng.normal(0, 0.2 + 0.3 * x), family="expectile", expectile_tau=[0.1, 0.5, 0.9])
```

For quantiles, fit the whole distribution instead: see
[Transformation-normal](#transformation-normal).

### Binomial

```python
risk = 1 / (1 + np.exp(-2 * curve))
event = rng.uniform(size=n) < risk
fit(event.astype(float))
fit(np.where(event, "yes", "no"), family="binomial")   # P(y == "yes")
```

When the outcome is rare or perfectly separated by a covariate, `firth=True` keeps
the estimates finite.

### Multinomial

`predict` returns one probability per class, in the order of `model.classes_`. The
response may be text or numbers: `0`, `1` and `2` are three classes.

```python
label = np.array(["a", "b", "c"])[np.clip((3 * x + rng.normal(0, 0.3, n)).astype(int), 0, 2)]
model = fit(label, family="multinomial")
print(model.classes_)
```

### Poisson and negative binomial

```python
fit(rng.poisson(np.exp(1 + curve)))
fit(rng.negative_binomial(3, 3 / (3 + np.exp(1 + curve))), family="negative-binomial")
```

For rates, put the log of the exposure in a column and pass its name as `offset=`.

### Gamma, inverse Gaussian and Tweedie

```python
fit(rng.gamma(5, np.exp(curve) / 5), family="gamma", link="log")
fit(rng.wald(np.exp(0.4 * curve), 20), family="inverse-gaussian", link="log")
claims = np.where(rng.uniform(size=n) < 0.3, 0, rng.gamma(2, np.exp(curve) / 2))
fit(claims, family="tweedie(p=1.5)")
```

### Beta

```python
fit(rng.beta(20 * risk, 20 * (1 - risk)), family="beta")
```

### Transformation-normal

This models the whole distribution of the response, whatever its shape, so
quantiles come from one model and never cross. `predict` returns the mean, and the
limits for a new observation if you ask for them; there is no interval for the mean.
For other quantiles, draw responses from the model. It is slower to fit than the
others, so this example uses 200 rows and a straight line.

```python
skewed = pd.DataFrame({"x": x, "y": 2 * x + rng.gamma(2, 0.3, n)}).head(200)
model = gamfit.fit(skewed, "y ~ x", family="transformation-normal")
print(model.predict(new))
print(model.predict(new, interval=0.9, observation_interval=True))
print(np.quantile(model.sample_replicates(new, 2000), [0.05, 0.5, 0.95], axis=0))   # one column per row of new
```

Outside the range of the training responses, the quantiles are extrapolated.
Model `log(y)` if the response has to stay positive.

## Links

`link=` maps the linear predictor to the mean. The default suits most models.

| Family | Links, default first |
| --- | --- |
| `gaussian` | `identity`, `log`, `sqrt`, `inverse`, `inverse-squared` |
| `poisson` | `log`, `identity`, `sqrt`, `inverse`, `inverse-squared` |
| `gamma` | `log`, `inverse`, `identity`, `sqrt`, `inverse-squared` |
| `inverse-gaussian` | `inverse-squared`, `log`, `identity`, `sqrt`, `inverse` |
| `binomial` | `logit`, `probit`, `cloglog`, `loglog`, `cauchit`, `log`, and the learned links below |
| `negative-binomial`, `tweedie` | `log` |
| `beta` | `logit` |

A link does not choose a family. `link="log"` alone is an error, because several
families allow it. Some links cannot reach every mean: `identity` for Poisson
needs a positive predictor, and `log` for binomial a negative one. If the best fit
lies on that limit, the fit stops with an error. Use the default link there.

### Learned links

For a binomial response, the link can be estimated from the data:

| Link | What is learned |
| --- | --- |
| `flexible(logit)` | A smooth correction to a base link (`logit`, `probit`, `cloglog`). |
| `blended(logit, cloglog)` | A mixture of links. |
| `sas` | Skewness and tail weight, starting from probit. |
| `beta-logistic` | Skewness and tail weight, starting from logit. |

```python
fit(event.astype(float), link="flexible(logit)")
```

Learned shapes are visible only when fitted probabilities get close to 0 or 1.
`sas` can stop with an error, or settle on a link close to a step that fits worse than
`probit`. Use `beta-logistic`, which learns the same two properties.

**The fitted link never falls.** The correction is added to the linear
predictor and is fitted together with the coefficients. It has no constant
and no straight part, so the coefficients alone set the shift and the scale
of the linear predictor. Its slope is bounded so that a larger linear
predictor never gives a smaller probability, within the data and beyond it.

**Intervals in the tails are less certain than stated.** The table gives how
often 95% intervals covered the truth in simulated data: two uniform
covariates, `y ~ x1 + x2 + link(type=flexible(probit))`, the default
covariance, and the true linear predictor on the probit scale. "Steeper" is
`u + 0.8 tanh(1.5 u)` for a probit index `u`.

| True link | Rows | Fits | Below -1.5 | Between | Above 1.5 |
|---|---|---|---|---|---|
| probit | 500 | 200 of 200 | 0.94 | 0.93 to 0.94 | 0.96 |
| steeper than probit | 500 | 200 of 200 | 0.87 | 0.91 to 0.93 | 0.78 |
| steeper than probit | 2000 | 100 of 100 | 0.76 | 0.89 to 0.92 | 0.81 |
| cloglog | 500 | 200 of 200 | no data | 0.89 to 0.95 | 0.76 |
| cloglog | 2000 | 98 of 100 | no data | 0.88 to 0.96 | 0.85 |

"Between" gives the range over four bands from -1.5 to 1.5. The other two fits
were refused. The conditional covariance covers up to 0.04 less.

Where the base link is right, the intervals hold in the tails too. Where it is
not, few rows show the shape of the link out there, and the average fit lies
0.1 to 0.3 away from the true linear predictor. The standard errors match how
much the fits vary, but they do not contain that offset. The summary of such a
fit repeats the warning. Other base links and `linkwiggle(...)` in
location-scale or survival models have not been measured.

## Offsets and weights

`offset=` names a column added to the linear predictor. `weights=` names a column
of non-negative row weights. For a binomial or Poisson response a weight of 2 means
the row was seen twice; for a Gaussian response it means half the variance. With
`noise_formula=` it means the row was seen twice whatever the response, because the
noise then has terms of its own.

```python
exposure = rng.uniform(0.5, 2, n)
rates = pd.DataFrame({"x": x, "log_exposure": np.log(exposure), "times_seen": rng.integers(1, 4, n),
                      "count": rng.poisson(exposure * np.exp(1 + curve))})
gamfit.fit(rates, "count ~ s(x)", family="poisson", offset="log_exposure", weights="times_seen")
```

## Noise that varies

`noise_formula=` models the scale with its own terms. It works for Gaussian,
binomial, Gamma, beta, negative binomial, Tweedie and survival responses. See
[Location-scale models](location-scale.md).

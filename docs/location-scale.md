# Location-scale models

A standard GAM models the conditional mean of the response. A
location-scale GAM additionally models a second parameter — the
log-scale of the response distribution — as its own smooth function of
covariates.

The engine implements two-parameter location-scale / dispersion fits for
Gaussian responses (mean and scale), Binomial responses (threshold and
scale), Gamma / Beta / negative-binomial / Tweedie responses (mean and
dispersion), and survival responses (time/threshold survival index and
scale). It is not a full arbitrary-parameter GAMLSS implementation: no
separate skewness or kurtosis submodels.

Use it when:

- The residual scale varies with covariates (heteroscedasticity).
- Prediction intervals need to widen or narrow with `x`.
- A survival model has a non-proportional shape that benefits from a
  covariate-dependent scale.

## Specifying the scale submodel

The scale formula is the `noise_formula=` keyword:

```python
import gamfit
import numpy as np

rng = np.random.default_rng(0)
x1, x2 = rng.uniform(0, 1, 400), rng.uniform(0, 1, 400)
df = {"x1": x1, "x2": x2, "y": np.sin(2 * np.pi * x1) + x2 ** 2 + rng.normal(0, 0.1 + 0.4 * x1)}

gamfit.fit(
    df,
    "y ~ s(x1) + s(x2)",
    noise_formula="s(x1)",
)
```

The main formula models the location/threshold. `noise_formula` models
the scale predictor. Pass only the right-hand side terms, not a full
`response ~ terms` formula. Both formulas refer to columns of the same
input table. The CLI flag is `--predict-noise`:

```bash
gam fit data.csv 'y ~ s(x1) + s(x2)' --predict-noise 's(x1)' --out model.gam
```

This is supported for:

- Gaussian location-scale: joint mean and scale.
- Binomial location-scale: joint threshold and scale. The default
  inverse link is logit; explicit links such as probit/cloglog use the
  same threshold-scale parameterization. Bernoulli data identify only
  `q = -threshold / sigma`, so the log-sigma level is not a parameter:
  it is fixed at `sigma = 1` where the scale covariates are zero, and
  `noise_formula` must be a parametric-linear formula with at least one
  covariate (`"1"`, smooths and random effects are refused, #3879).
- Dispersion GAMLSS: Gamma shape, Beta precision, negative-binomial
  size, and Tweedie inverse-dispersion submodels.
- Survival location-scale: pair with `survival_likelihood="location-scale"`:

```python
import gamfit
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 400
age, bmi = rng.uniform(40, 80, n), rng.normal(27, 4, n)
t = 20 * rng.weibull(1.0 + (age - 40) / 40, n) * np.exp(-0.03 * (age - 60) - 0.05 * (bmi - 27))
c = rng.uniform(5, 40, n)
df = pd.DataFrame({"entry": 0.0, "exit": np.minimum(t, c), "event": (t <= c).astype(float), "age": age, "bmi": bmi})

gamfit.fit(
    df,
    "Surv(entry, exit, event) ~ s(age) + bmi",
    survival_likelihood="location-scale",
    noise_formula="s(age)",
)
```

`--predict-noise` cannot be combined with `--slope-formula` /
`--z-column`, with `--transformation-normal`, or with `--firth`.

## Deviance and log-likelihood

`summary().deviance` on a location-scale fit is the classical family
deviance at the fitted mean, `D = 2·Σ w·d(y, μ̂)`, in the same unscaled
convention every standard fit reports: no dispersion factor and no
normalizing constants. `noise_formula="1"` is therefore the identical model
to the standard fit and reports the identical deviance (#2786); binomial
refuses it, since a constant scale there is not a free parameter (#3879). The
fitted precision channel enters only where the unit deviance depends on
it — per-row `θ̂ᵢ` for the negative binomial, per-row `φ̂ᵢ` for beta — and
not at all for the Gaussian (weighted residual sum of squares), gamma, or
Tweedie forms. `summary().extras["log_likelihood"]` is the fully
normalized log-likelihood (`log_likelihood_normalization == "UserProvided"`),
so `-2 * log_likelihood` and `deviance` differ by the saturated
log-likelihood and the constants, exactly as they do for a standard fit.

## Prediction

A Gaussian location-scale fit returns the same Python prediction columns
as a standard Gaussian fit:

```python
import gamfit
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 400)
train_df = {"x": x, "y": np.sin(2 * np.pi * x) + rng.normal(0, 0.1 + 0.4 * x)}
test_df = {"x": [0.1, 0.5, 0.9]}
model = gamfit.fit(train_df, "y ~ s(x)", noise_formula="s(x)")

preds = model.predict(test_df, interval=0.95)
# Columns: linear_predictor_plugin, mean_plugin, posterior_mean, noise_scale,
#          posterior_mean_standard_error, posterior_mean_lower, posterior_mean_upper
```

Location-scale fits publish the same estimand-explicit mean-side schema as a
standard fit (see [predictions.md](predictions.md)): `linear_predictor_plugin`
is `η̂`, `mean_plugin` its inverse-link image, and `posterior_mean` the
default point. `noise_scale` is the fitted scale / dispersion channel on the
response model's natural scale. `posterior_mean_standard_error` is the
response-scale standard error of the posterior mean, and
`posterior_mean_lower` / `posterior_mean_upper` are its pointwise bands at
the requested `interval`. Without `interval=`, standard point-payload models
return a 1-D NumPy array of response-scale point predictions.

For survival location-scale, predictions return a
[`SurvivalPrediction`](predictions.md#survivalprediction). Pass any
`interval=...` to get delta-method standard errors on the survival
surface and linear predictor:

```python
import gamfit
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 400
age, bmi = rng.uniform(40, 80, n), rng.normal(27, 4, n)
t = 20 * rng.weibull(1.0 + (age - 40) / 40, n) * np.exp(-0.03 * (age - 60) - 0.05 * (bmi - 27))
c = rng.uniform(5, 40, n)
train_df = pd.DataFrame({"entry": 0.0, "exit": np.minimum(t, c), "event": (t <= c).astype(float), "age": age, "bmi": bmi})
test_df = train_df.head(5)

model = gamfit.fit(
    train_df,
    "Surv(entry, exit, event) ~ s(age) + bmi",
    survival_likelihood="location-scale",
    noise_formula="s(age)",
)
pred = model.predict(test_df, interval=0.95)
S = pred.survival_at([1, 5, 10])
lower, upper = pred.survival_band_at([1, 5, 10])
```

## Posterior sampling

Location-scale models use the Gaussian Laplace approximation in
`Model.sample(...)` because the predictive linear predictor is non-linear
in the joint coefficient vector. The returned `PosteriorSamples` has
`method == "laplace"`, `rhat == 1.0`, and predictive bands flow through
the same `.predict(...)` interface. See
[posterior-sampling.md](posterior-sampling.md).

## Location-scale versus conditional transformation

For heteroscedastic but otherwise Gaussian-shaped residuals, use
location-scale. For residuals whose entire conditional distribution
deviates from Gaussian (skew, heavy tails), use
`transformation_normal=True` to fit a conditional transformation model
that maps the response to `N(0, 1)` given covariates; see
[marginal-slope.md](marginal-slope.md).

Guidance:

- Variance varies with `x`, residuals otherwise Gaussian:
  Gaussian location-scale.
- Mean and scale both depend on `x`: location-scale.
- The whole conditional distribution is non-Gaussian:
  transformation-normal, optionally combined with marginal-slope.

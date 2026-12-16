# Posterior sampling

`predict` already gives means and bands. Sample when you need something it does not
offer: an odds ratio, the position of a peak, or simulated data.

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 400)
data = pd.DataFrame({"x": x, "y": (rng.uniform(size=400) < 1 / (1 + np.exp(-0.8 * x))).astype(float)})
new = pd.DataFrame({"x": [-1.0, 0.0, 1.0]})
model = gamfit.fit(data, "y ~ x", family="binomial")

posterior = model.sample(data, seed=1)
print(posterior)                                   # sampler, draws, R-hat, effective size

ratio = np.exp(posterior.to_numpy()[:, 1])         # draws x coefficients; 1 is the slope
print("odds ratio", ratio.mean(), np.quantile(ratio, [0.025, 0.975]))
```

`sample` needs the training data again, because the model file does not hold it.

## Working with draws

```python
posterior.samples                                  # draws x coefficients
posterior.interval(level=0.95)                     # one row per coefficient
bands = posterior.predict(new, level=0.95)         # bands for the mean at new rows
draws = posterior.predict_draws(new)
draws.mean                                         # draws x rows, response scale
posterior.plot_trace()
```

`posterior.predict` works for ordinary models. For survival, marginal-slope and
learned-link models use `model.predict`.

## Simulated responses

`sample` draws coefficients. `sample_replicates` draws whole datasets from the
fitted model, for posterior predictive checks:

```python
replicates = model.sample_replicates(data, n_draws=200, seed=1)   # draws x rows
print(data.y.mean(), np.quantile(replicates.mean(axis=1), [0.025, 0.975]))
```

`iter_replicates(..., chunk_size=100)` returns the same draws in pieces. An
expectile model has no distribution to draw from and raises an error. A
multinomial model has `posterior_predict` instead.

```bash
gam sample model.gam train.csv --out posterior.csv
gam generate model.gam new.csv --n-draws 20 --out simulated.csv
```

## Which sampler ran?

gamfit picks it; `posterior.method` names it.

| `method` | Used for | Draws from |
| --- | --- | --- |
| `"conjugate-gaussian"` | Gaussian models | the exact posterior |
| `"polya-gamma"`, `"polya-gamma-jeffreys"` | Logistic regression, without and with the Jeffreys prior | the exact posterior |
| `"nuts"` | Other GLMs and most survival models | the exact posterior |
| `"laplace"` | Location-scale, binary marginal-slope, transformation-normal and latent survival models | a normal approximation |
| `"truncated-laplace"` | Shape-constrained smooths | a normal approximation, cut to the constraint |

All of them hold the smoothing parameters at their estimates. For ordinary models
the draws are then widened to include smoothing uncertainty where the fit has it;
see `posterior.covariance_source`.

## Has it converged?

`posterior.converged` is true when R-hat is below 1.1 and the effective sample size
is above 100. If not, raise `samples=`, or try another `seed`. For `"laplace"` and
`"conjugate-gaussian"` the draws are independent, so these numbers carry no
information.

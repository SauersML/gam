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

ratio = np.exp(posterior["x"])                     # the draws of one coefficient, by name
print("odds ratio", ratio.mean(), np.quantile(ratio, [0.025, 0.975]))
```

`sample` needs the training data again, because the model file does not hold it.

## Working with draws

```python
posterior.samples                                  # draws x coefficients
posterior.coefficient_names
posterior.interval(level=0.95)                     # one row per coefficient
bands = posterior.predict(new, level=0.95)         # bands for the mean at new rows
draws = posterior.predict_draws(new)
draws.mean                                         # draws x rows, response scale
posterior.plot_trace()
```

`posterior.predict` works for every model but a survival model, whose curves and
their bands come from `model.predict`.

## Simulated responses

`sample` draws coefficients. `sample_replicates` draws whole datasets from the
fitted model, for posterior predictive checks:

```python
replicates = model.sample_replicates(data, n_draws=200, seed=1)   # draws x rows
print(data.y.mean(), np.quantile(replicates.mean(axis=1), [0.025, 0.975]))
```

`iter_replicates(..., chunk_size=100)` returns the same draws in pieces. An
expectile model has no distribution to draw from and raises an error. A
multinomial model draws classes with `sample_replicates` and has no
`iter_replicates`.

```bash
gam sample model.gam train.csv --out posterior.csv
gam generate model.gam new.csv --n-draws 20 --out simulated.csv
```

## Which sampler ran?

gamfit picks it; `posterior.method` names it.

| `method` | Used for | Draws from |
| --- | --- | --- |
| `"hmc"` | Every GLM that is not Gaussian, also with a shape constraint, a slope kept in a range by `min=` or `max=`, or a `flexible(...)` link; models with a `bounded(...)` term; models with a `noise_formula`; marginal-slope models of a yes/no response; transformation-normal models; the default, the Weibull, the location-scale and the latent survival models, the first two also with several event types | the exact posterior |
| `"laplace"` | Gaussian models | the exact posterior, which is normal |
| `"laplace"` | Marginal-slope survival models; a joint fit of several expectiles; a survival model, a marginal slope, a `noise_formula` or a `bounded(...)` term in a fit that needed the Jeffreys prior | a normal approximation |
| `"truncated-laplace"` | Gaussian models with such a constraint | the exact posterior |
| `"truncated-laplace"` | Marginal-slope survival models with one or with a `flexible(...)` link | a normal distribution, cut to the constraint |

The default survival model stays with `"hmc"` though its time coefficients are
constrained: every draw has an increasing cumulative hazard.

All of them hold the smoothing parameters at their estimates. For ordinary models
the draws then also carry the smoothing uncertainty where the fit has it;
see `posterior.covariance_source`. Whatever else the fit estimated stays fixed too:
the dispersion or shape of the family, and the parameters of a learned link.

## Has it converged?

There are two chains of 1000 draws each; `samples=` changes the 1000.
`posterior.converged` is true when R-hat is below 1.1 and the effective sample size
is above 100. If not, raise `samples=`, or try another `seed`. For `"laplace"` the
draws are independent, so these numbers carry no information.

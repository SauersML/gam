# gamfit

Generalized additive models from a formula, in Python, on the command line and
in Rust. You name the terms; gamfit chooses how smooth each one is by REML.

```python
import numpy as np
import gamfit

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 300)
train = {"x": x, "y": np.sin(x) + rng.normal(0, 0.3, 300)}

model = gamfit.fit(train, "y ~ s(x)")
print(model.summary())
print(model.predict({"x": [2.5, 7.5]}, interval=0.95))
```

## Start here

- [Getting started](getting-started.md): fit, check, predict and save a first
  model in Python, on the command line or in Rust.
- [A tour on real data](tour.md): six short analyses of public datasets.

## Describe a model

- [Formulas](formulas.md): every term and its options.
- [Families and links](families-and-links.md): which family suits which response.
- [Location-scale models](location-scale.md): noise that varies with covariates.
- [Survival models](survival.md): truncation, censoring, competing risks.
- [Marginal-slope models](marginal-slope.md): a risk score whose effect varies.
- [Event histories](event-history.md): repeated and terminal events.
- [Smooths on circles, cylinders and spheres](manifold-smooths.md).
- [Responses on manifolds](response-geometry.md): directions, compositions, SPD
  matrices.

## Use a fitted model

- [Predictions](predictions.md): bands, observation intervals, conformal sets.
- [Term effects](partial-effects.md): curves, surfaces and group differences.
- [Checking a fit](diagnostics.md): summary, basis check, residuals, comparison.
- [p-values](pvalues.md): what each one tests and how well it is calibrated.
- [Posterior sampling](posterior-sampling.md).
- [scikit-learn](sklearn.md).
- [Saving and loading](persistence.md).

## Look something up

- [Command line](cli.md)
- [Input data](data-input.md)
- [Python API](api-reference.md)
- [Errors](exceptions.md)
- [Threads and speed](performance.md)
- [Speed against mgcv and pyGAM](benchmarks.md)
- [Accuracy against mgcv](accuracy.md)
- [Changelog](changelog.md)

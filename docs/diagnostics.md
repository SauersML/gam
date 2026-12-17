# Checking a fit

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
n = 400
data = pd.DataFrame({"x": rng.uniform(0, 10, n), "z": rng.uniform(0, 1, n)})
data["y"] = np.sin(data.x) + 0.5 * data.z + rng.normal(0, 0.3, n)

model = gamfit.fit(data, "y ~ s(x) + s(z)")
print(model.summary())
print(model.summary().basis_checks)
model.plot(data, kind="residuals")
```

A returned model has converged; a fit that does not converge raises an error. So
there are three questions left, in this order.

## 1. Is each basis large enough?

`basis_checks` tests whether the residuals still have structure that a smooth's
basis cannot represent.

| Field | Meaning |
| --- | --- |
| `p_value` | Small: the basis is too small. Drop `k=`, or raise it, and refit. |
| `edf`, `basis_dim` | Flexibility used, out of what is available. |
| `provenance` | If there is no `p_value`, the reason. |

The fit runs the same test and warns when it fails; `summary().basis_checks`
keeps the result. For binary and count data with few events (fewer than about
30), the p-value is not reliable.

## 2. Do the residuals look right?

```python
report = model.diagnose(data)
print(report.metrics)                   # mae, rmse, bias, r_squared
model.plot(data, kind="observed_vs_predicted")
```

`diagnose` compares predictions with any table that has the response, so pass
held-out rows to measure how well the model predicts. `model.residuals(data)`
returns residuals alone. For a survival model use the
[concordance](survival.md#survival-models) instead.

| You see | Try |
| --- | --- |
| A trend in the residuals | A missing term, an interaction `te(x, z)`, or a larger basis. |
| Spread that grows with the prediction | `noise_formula=`, a log link, or a Gamma response. |
| A few huge residuals | `family="student-t"`. |
| Counts that vary more than Poisson | `family="negative-binomial"`. |
| Good on training rows, bad on new rows | Leakage, or new rows from another population. A smaller `k` is not the fix; REML already penalizes needless flexibility. |

## 3. Which model is better?

```python
smaller = gamfit.fit(data, "y ~ s(x)")
comparison = gamfit.compare_models([model, smaller], names=["x and z", "x only"])
print(comparison["winner"], comparison["evidence_summary"])
```

`compare_models` ranks fits by AIC, corrected for the estimation of the smoothing
parameters. Two fits whose AICs differ by less than `2 / n` are tied, for example
when a smooth is switched off, and the one with fewer coefficients is ranked first.
The fits must use the same response, rows and kind of likelihood; it
refuses pairs that cannot be compared, such as Poisson and negative binomial.

For the evidence for a single term, see [p-values](pvalues.md).

## The summary

`print(model.summary())` shows the terms. The values are also available by name:

```python
summary = model.summary()
summary.deviance, summary.scale, summary.reml_score
summary.smooth_terms_frame()            # edf and p-value of each smooth
summary.coefficients_frame()
summary.notes                           # what gamfit changed or chose for you
model.smoothing_parameters()
```

`reml_score` is `None` when the model reproduces the response exactly, because no
finite score exists then. It is also `None` for a fit with a `shape=`, a range on a
slope or an increasing link: the score leaves out what the constraint rules out, so
it can't be compared with another model's. `compare_models` works for those fits.

`summary().convergence` describes the optimizer. It says nothing about whether
the family or the formula is right. If `certified` is `False`, numerical error leaves
the smoothing criterion known only to `outer["criterion_error"]`, which is above 0.5. The
smoothing parameters may then be off, and with them the fitted effects, their effective
degrees of freedom and their standard errors. The fit also raises a warning that says so.
If `criterion_error` is `None`, the search states no such error, and nothing checked it.

## A report to share

```python
model.report("report.html", data=data)
```

```bash
gam report model.gam train.csv report.html
```

The page is one HTML file. With data, it has diagnostics and plots too.

## Influence of single rows

```bash
gam diagnose model.gam train.csv
```

prints approximate leave-one-out diagnostics.

## Check a formula without fitting

```python
check = gamfit.validate_formula(data, "y ~ s(x) + s(z)")
print(check.model_class, check.family_name)
```

It takes the options of `gamfit.fit`, except `warm_start_from`, `fisher_rao_w` and those
that start with `response_`.

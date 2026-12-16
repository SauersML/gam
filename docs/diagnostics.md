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
print(model.basis_check(data))
model.plot(data, kind="residuals")
```

A returned model has converged; a fit that does not converge raises an error. So
there are three questions left, in this order.

## 1. Is each basis large enough?

`basis_check` tests whether the residuals still have structure that a smooth's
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

`diagnose` compares predictions with any labelled table, so pass held-out rows to
measure how well the model predicts. `model.residuals(data)` returns residuals
alone.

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
parameters. The fits must use the same response, rows and kind of likelihood; it
refuses pairs that cannot be compared, such as Poisson and negative binomial.

For the evidence for a single term, see [p-values](pvalues.md).

## The summary

`print(model.summary())` shows the terms. The values are also available by name:

```python
summary = model.summary()
summary["deviance"], summary["scale"], summary["reml_score"]
summary.smooth_terms_frame()            # edf and p-value of each smooth
summary.coefficients_frame()
summary.notes                           # what gamfit changed or chose for you
model.smoothing_parameters()
```

`reml_score` is `None` when the model reproduces the response exactly, because no
finite score exists then.

`summary()["convergence"]` describes the optimizer. It says nothing about whether
the family or the formula is right.

## A report to share

```python
model.report("report.html")
```

```bash
gam report model.gam train.csv report.html
```

The page is one HTML file. With data, the command line adds diagnostics and plots.

## Influence of single rows

```bash
gam diagnose model.gam train.csv
```

prints approximate leave-one-out diagnostics.

## Check a formula without fitting

```python
check = gamfit.validate_formula(data, "y ~ s(x) + s(z)")
print(check["model_class"], check["family_name"])
```

Accepts these parser/materialization keyword arguments from `gamfit.fit`,
with the same semantics, and does no fitting:
`family`, `negative_binomial_theta`, `expectile_tau`, `offset`, `weights`,
`transformation_normal`, `transformation_normal_stage1`,
`survival_likelihood`, `survival_time_anchor`, `baseline_target`,
`baseline_scale`, `baseline_shape`, `baseline_rate`, `baseline_makeham`,
`z_column`, `residual_columns`, `link`, `slope_formula`, `frailty_kind`, `frailty_sd`,
`hazard_loading`, `scale_dimensions`, `firth`, `noise_formula`,
`noise_offset`, `flexible_link`, `config`.

It refuses the fit-only objects `constraints`, `latents`, `penalties`, `smooths`,
`precision_hyperpriors` and `response_geometry`.

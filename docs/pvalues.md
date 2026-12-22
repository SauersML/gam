# p-values

`model.summary()` has two kinds of p-value. Each answers its own question.

| Where | Question | Small means |
| --- | --- | --- |
| The tables of terms, also in `gam summary` | Is this term zero? | The term matters. |
| `model.summary().basis_checks` | Is this smooth's basis too small? | Raise or drop `k`. |

```python
import numpy as np
import gamfit

rng = np.random.default_rng(0)
x, z = rng.uniform(0, 1, 300), rng.uniform(0, 1, 300)
data = {"x": x, "z": z, "y": np.sin(6 * x) + rng.normal(0, 0.3, 300)}

model = gamfit.fit(data, "y ~ s(x) + s(z)")
print(model.summary().smooth_terms_frame())
for row in model.summary().basis_checks:
    print(row)
```

## What the tests are

- **Smooths, factors and groups** are tested for a variance of zero, with the
  likelihood ratio averaged over the possible sizes of the effect. It does not depend
  on how strongly the term itself was smoothed. A Wald test on the fitted curve does,
  and is badly calibrated when the curve has been shrunk to nothing.
- **The other terms** hardly matter, however strongly they were smoothed. What the data say
  clearly about their curves is taken out completely, and what the term shares with it
  counts for neither. In an `s(x)`, thin-plate or `te` smooth with many functions for the
  number of rows, the roughest bends keep the strength that the fit gave them, so a large `k`
  costs the test little power. Other smooths, such as `sz`, `matern` and `sphere`, and
  those with a `shape=`, are taken out whole: beside a large one, a real effect needs more
  rows.
- **Beside `fs(x, site)`, write `s(x)` too** when the sites may share a curve. `fs` takes its
  curves for random draws around zero, and a shared curve is not one. The tests of the other
  terms allow for it, but the estimates do not: without `s(x)`, the slope of a covariate that
  follows `x` takes a part of the shared curve over, with its standard error and, for an
  unpenalized slope, its t test.
- **A covariate that is constant within groups** is judged against the variation
  between the groups. With few groups its p-value can be too small. In 3,000 simulated
  datasets of 100 rows without an effect, 7.7% of the p-values of such a smooth were
  below 0.05 with 10 groups, and 6.1% with 20. The excess comes from fits that put the
  variance between groups at zero, which you see as an `edf` near zero for the group.
  Don't rely on the p-value then. With groups of equal size, a fit to one average row
  per group avoids the problem. In a model with a second formula, few groups can make
  the p-value too small in other fits too.
- **Linear terms** are shrunk by default, so they get the same test, reported as a
  signed value. Unpenalized coefficients get the usual t or z test.
- **Student-t responses** are tested with the expected information of the fitted `sigma` and `nu`,
  because outliers can leave the observed one without a valid variance. As both are estimated from
  the same rows, the test allows for an uncertain scale, as for a Gaussian response. With few rows
  and heavy tails the p-values are still a little too small: in simulated datasets of 32 rows without
  an effect and with 2 or 3 degrees of freedom, 6.2% to 8.0% of them were below 0.05.
- **Expectile regression** has no likelihood, so its p-values are approximate. Far
  from `tau = 0.5` and with few rows they are too small.

When no valid test exists there is no p-value, and `p_value_unavailable` gives the
reason:

| Reason | Meaning |
| --- | --- |
| `shape_constrained` | The smooth has a `shape=`, so its estimate cannot fall on both sides of zero. |
| `not_identified` | The other terms already explain everything this one could, or the fit holds one of its coefficients at a bound. Some smooths of Poisson fits get this reason although neither is true ([#4645](https://github.com/SauersML/gam/issues/4645)). |
| `residual_df_unavailable` | The model has as many coefficients as there are rows. |
| `indefinite_curvature` | The likelihood curves the wrong way in this term. It happens in custom families, and rarely in Poisson fits. |
| `fit_curvature_unavailable`, `dispersion_unavailable` | The saved model does not hold what the test needs. |

A coefficient that a fit holds at a bound counts as fixed while the other terms are tested.

p-values assume that you chose the model before you looked at the data. After
trying many formulas, they are too small.

## Calibration

A p-value is calibrated if, when the term really is zero, it falls below 0.05 in
5% of datasets. The simulation in
[`bench/pvalue_calibration`](https://github.com/SauersML/gam/tree/main/bench/pvalue_calibration)
measures that, with pyGAM on the same datasets.

**The table below describes gamfit 0.1.268.** That version still used Wald tests
in `summary()` and gave groups no p-value. Most of its gamfit rows fail. The rows
"gamfit LR" are a test that gamfit no longer has. The tests described above replaced
both and have not been measured in this table yet, so it is not evidence for or
against them.

- *size@a* is the share of null datasets with p at most `a`; it should equal `a`.
- *KS D* is the distance of the null p-values from uniform.
- *power@0.05* is the share detected when there is an effect of three standard
  errors.
- *verdict* is "calibrated" only if every check passes.

To regenerate the table:

```bash
python -m bench.pvalue_calibration.run quick --out bench/pvalue_calibration/baseline/quick
python -m bench.pvalue_calibration.report bench/pvalue_calibration/baseline/quick --docs docs/pvalues.md
```

<!-- BEGIN pvalue_calibration table (generated; do not edit) -->

Plan `quick` at git `4f17dc876bda`, gamfit=0.1.268, pygam=0.12.0, pygam_gs=0.12.0.

79 rows, 413 two-sided checks (size at each level, and KS), family-wise false-alarm rate 0.001 (Bonferroni: each check at 2.4e-06).

| cell | surface | usable | size@0.10 | size@0.05 | size@0.01 | KS D (p) | power@0.05 | verdict |
|---|---|---|---|---|---|---|---|---|
| binomial/n=200/concurvity | gamfit LR (`smooth_significance`) | 100/100 | 0.090 ± 0.029 | 0.050 ± 0.022 | 0.010 ± 0.010 | 0.289 (6.5e-08) | 0.300 | **NOT UNIFORM** |
| binomial/n=200/concurvity | gamfit Wald (`summary`) | 100/100 | 0.080 ± 0.027 | 0.070 ± 0.026 | 0.020 ± 0.014 | 0.577 (3.8e-32) | 0.160 | **NOT UNIFORM** |
| binomial/n=200/concurvity | pyGAM, fixed lam | 100/100 | 0.080 ± 0.027 | 0.030 ± 0.017 | 0.000 ± 0.000 | 0.072 (0.65) | 0.130 | calibrated |
| binomial/n=200/concurvity | pyGAM, gridsearch | 100/100 | 0.110 ± 0.031 | 0.060 ± 0.024 | 0.000 ± 0.000 | 0.106 (0.2) | 0.180 | calibrated |
| binomial/n=200/factor | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| binomial/n=200/factor | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| binomial/n=200/factor | pyGAM, fixed lam | 100/100 | 0.110 ± 0.031 | 0.040 ± 0.020 | 0.000 ± 0.000 | 0.056 (0.9) | 0.720 | calibrated |
| binomial/n=200/factor | pyGAM, gridsearch | 100/100 | 0.120 ± 0.032 | 0.030 ± 0.017 | 0.000 ± 0.000 | 0.074 (0.61) | 0.730 | calibrated |
| binomial/n=200/linear | gamfit coefficient | 100/100 | 0.010 ± 0.010 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.748 (2.5e-58) | 0.670 | **NOT UNIFORM** |
| binomial/n=200/linear | pyGAM, fixed lam | 100/100 | 0.050 ± 0.022 | 0.030 ± 0.017 | 0.000 ± 0.000 | 0.106 (0.2) | 0.810 | calibrated |
| binomial/n=200/linear | pyGAM, gridsearch | 100/100 | 0.050 ± 0.022 | 0.030 ± 0.017 | 0.000 ± 0.000 | 0.124 (0.084) | 0.820 | calibrated |
| binomial/n=200/re | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| binomial/n=200/re | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| binomial/n=200/smooth | gamfit LR (`smooth_significance`) | 100/100 | 0.100 ± 0.030 | 0.050 ± 0.022 | 0.030 ± 0.017 | 0.265 (1.1e-06) | 0.700 | **NOT UNIFORM** |
| binomial/n=200/smooth | gamfit Wald (`summary`) | 100/100 | 0.060 ± 0.024 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.555 (1.5e-29) | 0.510 | **NOT UNIFORM** |
| binomial/n=200/smooth | pyGAM, fixed lam | 100/100 | 0.100 ± 0.030 | 0.050 ± 0.022 | 0.010 ± 0.010 | 0.103 (0.22) | 0.290 | calibrated |
| binomial/n=200/smooth | pyGAM, gridsearch | 100/100 | 0.070 ± 0.026 | 0.030 ± 0.017 | 0.010 ± 0.010 | 0.065 (0.76) | 0.230 | calibrated |
| gamma/n=200/concurvity | gamfit LR (`smooth_significance`) | 100/100 | 0.200 ± 0.040 | 0.140 ± 0.035 | 0.100 ± 0.030 | 0.331 (2.9e-10) | 0.420 | **ANTI-CONSERVATIVE** at 0.01; **NOT UNIFORM** |
| gamma/n=200/concurvity | gamfit Wald (`summary`) | 100/100 | 0.040 ± 0.020 | 0.020 ± 0.014 | 0.010 ± 0.010 | 0.536 (2e-27) | 0.190 | **NOT UNIFORM** |
| gamma/n=200/concurvity | pyGAM, fixed lam | 100/100 | 0.150 ± 0.036 | 0.100 ± 0.030 | 0.020 ± 0.014 | 0.123 (0.089) | 0.160 | calibrated |
| gamma/n=200/concurvity | pyGAM, gridsearch | 100/100 | 0.120 ± 0.032 | 0.060 ± 0.024 | 0.030 ± 0.017 | 0.174 (0.0041) | 0.210 | calibrated |
| gamma/n=200/factor | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| gamma/n=200/factor | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| gamma/n=200/factor | pyGAM, fixed lam | 100/100 | 0.140 ± 0.035 | 0.080 ± 0.027 | 0.010 ± 0.010 | 0.095 (0.31) | 0.730 | calibrated |
| gamma/n=200/factor | pyGAM, gridsearch | 100/100 | 0.140 ± 0.035 | 0.070 ± 0.026 | 0.020 ± 0.014 | 0.104 (0.21) | 0.720 | calibrated |
| gamma/n=200/linear | gamfit coefficient | 100/100 | 0.040 ± 0.020 | 0.030 ± 0.017 | 0.030 ± 0.017 | 0.658 (5.5e-43) | 0.760 | **NOT UNIFORM** |
| gamma/n=200/linear | pyGAM, fixed lam | 100/100 | 0.100 ± 0.030 | 0.060 ± 0.024 | 0.030 ± 0.017 | 0.078 (0.55) | 0.880 | calibrated |
| gamma/n=200/linear | pyGAM, gridsearch | 100/100 | 0.080 ± 0.027 | 0.040 ± 0.020 | 0.020 ± 0.014 | 0.067 (0.74) | 0.890 | calibrated |
| gamma/n=200/re | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| gamma/n=200/re | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| gamma/n=200/smooth | gamfit LR (`smooth_significance`) | 100/100 | 0.150 ± 0.036 | 0.120 ± 0.032 | 0.060 ± 0.024 | 0.423 (1e-16) | 0.680 | **NOT UNIFORM** |
| gamma/n=200/smooth | gamfit Wald (`summary`) | 100/100 | 0.100 ± 0.030 | 0.030 ± 0.017 | 0.000 ± 0.000 | 0.508 (2e-24) | 0.520 | **NOT UNIFORM** |
| gamma/n=200/smooth | pyGAM, fixed lam | 100/100 | 0.160 ± 0.037 | 0.070 ± 0.026 | 0.030 ± 0.017 | 0.168 (0.0061) | 0.290 | calibrated |
| gamma/n=200/smooth | pyGAM, gridsearch | 100/100 | 0.110 ± 0.031 | 0.060 ± 0.024 | 0.000 ± 0.000 | 0.064 (0.79) | 0.270 | calibrated |
| gaussian/n=200/concurvity | gamfit LR (`smooth_significance`) | 100/100 | 0.080 ± 0.027 | 0.020 ± 0.014 | 0.000 ± 0.000 | 0.435 (9.3e-18) | 0.360 | **NOT UNIFORM** |
| gaussian/n=200/concurvity | gamfit Wald (`summary`) | 100/100 | 0.040 ± 0.020 | 0.030 ± 0.017 | 0.000 ± 0.000 | 0.633 (2.6e-39) | 0.200 | **NOT UNIFORM** |
| gaussian/n=200/concurvity | pyGAM, fixed lam | 100/100 | 0.070 ± 0.026 | 0.020 ± 0.014 | 0.000 ± 0.000 | 0.081 (0.5) | 0.120 | calibrated |
| gaussian/n=200/concurvity | pyGAM, gridsearch | 100/100 | 0.120 ± 0.032 | 0.040 ± 0.020 | 0.000 ± 0.000 | 0.083 (0.47) | 0.240 | calibrated |
| gaussian/n=200/factor | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| gaussian/n=200/factor | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| gaussian/n=200/factor | pyGAM, fixed lam | 100/100 | 0.100 ± 0.030 | 0.030 ± 0.017 | 0.010 ± 0.010 | 0.060 (0.84) | 0.730 | calibrated |
| gaussian/n=200/factor | pyGAM, gridsearch | 100/100 | 0.130 ± 0.034 | 0.050 ± 0.022 | 0.010 ± 0.010 | 0.062 (0.82) | 0.750 | calibrated |
| gaussian/n=200/linear | gamfit coefficient | 100/100 | 0.030 ± 0.017 | 0.020 ± 0.014 | 0.010 ± 0.010 | 0.690 (6.5e-48) | 0.740 | **NOT UNIFORM** |
| gaussian/n=200/linear | pyGAM, fixed lam | 100/100 | 0.080 ± 0.027 | 0.050 ± 0.022 | 0.010 ± 0.010 | 0.105 (0.2) | 0.830 | calibrated |
| gaussian/n=200/linear | pyGAM, gridsearch | 100/100 | 0.070 ± 0.026 | 0.030 ± 0.017 | 0.020 ± 0.014 | 0.052 (0.93) | 0.850 | calibrated |
| gaussian/n=200/re | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| gaussian/n=200/re | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| gaussian/n=200/smooth | gamfit LR (`smooth_significance`) | 99/100 | 0.121 ± 0.033 | 0.030 ± 0.017 | 0.000 ± 0.000 | 0.434 (1.7e-17) | 0.670 | **NOT UNIFORM**; 1 unusable |
| gaussian/n=200/smooth | gamfit Wald (`summary`) | 99/100 | 0.061 ± 0.024 | 0.051 ± 0.022 | 0.000 ± 0.000 | 0.485 (6e-22) | 0.420 | **NOT UNIFORM**; 1 unusable |
| gaussian/n=200/smooth | pyGAM, fixed lam | 100/100 | 0.050 ± 0.022 | 0.010 ± 0.010 | 0.000 ± 0.000 | 0.081 (0.51) | 0.250 | calibrated |
| gaussian/n=200/smooth | pyGAM, gridsearch | 100/100 | 0.010 ± 0.010 | 0.010 ± 0.010 | 0.000 ± 0.000 | 0.142 (0.032) | 0.220 | calibrated |
| gaussian/n=200/ti | gamfit LR (`smooth_significance`) | 91/100 | 0.110 ± 0.033 | 0.044 ± 0.021 | 0.011 ± 0.011 | 0.257 (9e-06) | 0.418 | **ANTI-CONSERVATIVE** at 0.01; **NOT UNIFORM**; 9 unusable |
| gaussian/n=200/ti | gamfit Wald (`summary`) | 91/100 | 0.088 ± 0.030 | 0.033 ± 0.019 | 0.022 ± 0.015 | 0.370 (1e-11) | 0.187 | **ANTI-CONSERVATIVE** at 0.01; **NOT UNIFORM**; 9 unusable |
| negbin/n=200/concurvity | gamfit LR (`smooth_significance`) | 100/100 | 0.100 ± 0.030 | 0.060 ± 0.024 | 0.010 ± 0.010 | 0.272 (4.8e-07) | 0.350 | **NOT UNIFORM** |
| negbin/n=200/concurvity | gamfit Wald (`summary`) | 100/100 | 0.070 ± 0.026 | 0.070 ± 0.026 | 0.040 ± 0.020 | 0.698 (2.8e-49) | 0.180 | **NOT UNIFORM** |
| negbin/n=200/factor | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| negbin/n=200/factor | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| negbin/n=200/linear | gamfit coefficient | 100/100 | 0.030 ± 0.017 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.737 (3.9e-56) | 0.690 | **NOT UNIFORM** |
| negbin/n=200/re | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| negbin/n=200/re | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| negbin/n=200/smooth | gamfit LR (`smooth_significance`) | 100/100 | 0.140 ± 0.035 | 0.080 ± 0.027 | 0.030 ± 0.017 | 0.242 (1.3e-05) | 0.700 | calibrated |
| negbin/n=200/smooth | gamfit Wald (`summary`) | 100/100 | 0.070 ± 0.026 | 0.040 ± 0.020 | 0.010 ± 0.010 | 0.606 (8.9e-36) | 0.610 | **NOT UNIFORM** |
| poisson/n=200/concurvity | gamfit LR (`smooth_significance`) | 100/100 | 0.070 ± 0.026 | 0.010 ± 0.010 | 0.000 ± 0.000 | 0.226 (5.9e-05) | 0.310 | calibrated |
| poisson/n=200/concurvity | gamfit Wald (`summary`) | 100/100 | 0.080 ± 0.027 | 0.040 ± 0.020 | 0.010 ± 0.010 | 0.578 (3.3e-32) | 0.170 | **NOT UNIFORM** |
| poisson/n=200/concurvity | pyGAM, fixed lam | 100/100 | 0.060 ± 0.024 | 0.010 ± 0.010 | 0.010 ± 0.010 | 0.067 (0.74) | 0.110 | calibrated |
| poisson/n=200/concurvity | pyGAM, gridsearch | 100/100 | 0.100 ± 0.030 | 0.050 ± 0.022 | 0.000 ± 0.000 | 0.155 (0.015) | 0.220 | calibrated |
| poisson/n=200/factor | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| poisson/n=200/factor | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| poisson/n=200/factor | pyGAM, fixed lam | 100/100 | 0.120 ± 0.032 | 0.070 ± 0.026 | 0.010 ± 0.010 | 0.112 (0.15) | 0.780 | calibrated |
| poisson/n=200/factor | pyGAM, gridsearch | 100/100 | 0.120 ± 0.032 | 0.060 ± 0.024 | 0.010 ± 0.010 | 0.065 (0.76) | 0.800 | calibrated |
| poisson/n=200/linear | gamfit coefficient | 100/100 | 0.010 ± 0.010 | 0.010 ± 0.010 | 0.000 ± 0.000 | 0.648 (1.4e-41) | 0.680 | **NOT UNIFORM** |
| poisson/n=200/linear | pyGAM, fixed lam | 100/100 | 0.100 ± 0.030 | 0.020 ± 0.014 | 0.010 ± 0.010 | 0.088 (0.39) | 0.820 | calibrated |
| poisson/n=200/linear | pyGAM, gridsearch | 100/100 | 0.060 ± 0.024 | 0.030 ± 0.017 | 0.010 ± 0.010 | 0.094 (0.32) | 0.830 | calibrated |
| poisson/n=200/re | gamfit LR (`smooth_significance`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| poisson/n=200/re | gamfit Wald (`summary`) | 0/100 | - | - | - | - | - | **NO P-VALUE**; 100 unusable |
| poisson/n=200/smooth | gamfit LR (`smooth_significance`) | 100/100 | 0.120 ± 0.032 | 0.040 ± 0.020 | 0.010 ± 0.010 | 0.214 (0.00016) | 0.810 | calibrated |
| poisson/n=200/smooth | gamfit Wald (`summary`) | 100/100 | 0.070 ± 0.026 | 0.060 ± 0.024 | 0.020 ± 0.014 | 0.537 (1.6e-27) | 0.610 | **NOT UNIFORM** |
| poisson/n=200/smooth | pyGAM, fixed lam | 100/100 | 0.060 ± 0.024 | 0.030 ± 0.017 | 0.010 ± 0.010 | 0.051 (0.95) | 0.340 | calibrated |
| poisson/n=200/smooth | pyGAM, gridsearch | 100/100 | 0.050 ± 0.022 | 0.010 ± 0.010 | 0.010 ± 0.010 | 0.066 (0.75) | 0.340 | calibrated |

<!-- END pvalue_calibration table -->

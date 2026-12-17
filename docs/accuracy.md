# Accuracy against mgcv

How close the curves of gam and mgcv come to a known truth, on 34 kinds of simulated data with 60 data
sets each. The losses come first.

- **A well tuned mgcv is ahead in 19 scenarios**, by 3 to 6 %, and by 19 % on pure noise. gam is ahead in 4, and 11 are
  level.
- **Against mgcv's defaults** gam is ahead in 17, behind in 2 and level in 15. The large gains are curves that
  need more basis functions than mgcv's default of 10; gam chooses the size itself.
- **mgcv is better at removing terms that have no effect.** Where there is nothing to find, gam has 19 % more error than the
  tuned mgcv, and 34 % less than mgcv's defaults.
- **gam does not fit everything.** It gave no fit for 37 of 2,040 data sets, mgcv for none. 35 of them have a
  negative binomial response, 2 are wiggly yes/no curves that took more than 300 s.
- **gam is slower than mgcv's defaults in all 34 scenarios**, by a factor of 3 to 77. It is faster than the tuned mgcv in
  the 8 models with four smooths or a factor-by smooth.

## How to read the table

- **Names.** `s` is one smooth, `add` four smooths, `te` and `s2` a surface, `by` and `group` a smooth with a factor. `null` is
  pure noise, and `wiggly`, `tone`, `bump`, `corner` and `skew` say what is special. Then come the response and the rows.
- **Same data.** Both programs fit the same rows. Each data set has a new true curve, except in the `suite_*` scenarios.
- **Error ratio.** The root mean square error of gam divided by that of mgcv, on new points and on the scale of the link.
  It is the geometric mean over the data sets, with a range of two standard errors. Below 1 is better for gam.
- **better, worse, level.** Outside or inside two standard errors. So a small loss can hide behind "level", and about one
  verdict in twenty is wrong by chance.
- **gam** always runs with its defaults.
- **mgcv, defaults:** `gam(formula, method = "REML")`.
- **mgcv, tuned:** the same with `select = TRUE` and a larger basis: `k = 40` for `s(x)`, `k = 60` for `s(x, z)` and `k = 8`
  per axis for `te(x, z)`. The `suite_*` scenarios keep the `k` they state.
- **Missing fits.** Only data sets with a fit from both programs are compared. The missing ones are probably the harder
  ones, so the ratio can flatter gam where fits are missing.
- **Seconds** are medians on one thread. For gam they include starting the program and reading the file.

## All scenarios

| scenario | error ratio, defaults | error ratio, tuned | seconds: gam / mgcv / tuned | no fit |
|---|---|---|---|---|
| `random_s_null_n200` | 0.66 (0.56 to 0.77) **better** | 1.19 (1.08 to 1.31) **worse** | 0.19 / 0.06 / 0.09 |  |
| `random_add_poisson` | 0.99 (0.98 to 1.00) **better** | 1.06 (1.03 to 1.08) **worse** | 1.21 / 0.13 / 2.29 |  |
| `random_te_poisson` | 1.04 (1.01 to 1.07) **worse** | 1.05 (1.02 to 1.08) **worse** | 0.65 / 0.09 / 0.17 |  |
| `random_te_gaussian` | 0.97 (0.92 to 1.02) level | 1.05 (1.02 to 1.07) **worse** | 0.60 / 0.07 / 0.17 |  |
| `random_te_beta` | 0.99 (0.98 to 1.01) level | 1.05 (1.03 to 1.07) **worse** | 1.55 / 0.17 / 0.27 |  |
| `random_add_gamma` | 0.97 (0.95 to 0.99) **better** | 1.04 (1.02 to 1.07) **worse** | 1.67 / 0.18 / 4.72 |  |
| `random_s_binomial_n500` | 1.01 (0.99 to 1.02) level | 1.04 (1.02 to 1.07) **worse** | 0.35 / 0.07 / 0.21 |  |
| `random_by_gaussian` | 0.96 (0.95 to 0.98) **better** | 1.04 (1.01 to 1.07) **worse** | 0.41 / 0.10 / 1.16 |  |
| `random_s_poisson_n300` | 0.99 (0.98 to 1.01) level | 1.04 (1.02 to 1.06) **worse** | 0.28 / 0.06 / 0.10 |  |
| `random_add_binomial` | 0.97 (0.96 to 0.98) **better** | 1.04 (1.02 to 1.06) **worse** | 3.01 / 0.22 / 3.54 |  |
| `suite_te_tweedie` | 1.04 (0.99 to 1.08) level | 1.04 (0.99 to 1.08) level | 0.75 / 0.16 / 0.17 |  |
| `random_add_negbin` | 0.97 (0.95 to 0.99) **better** | 1.04 (1.02 to 1.06) **worse** | 1.88 / 0.14 / 3.13 | gam 4 |
| `random_add_gaussian` | 0.98 (0.97 to 1.00) **better** | 1.03 (1.02 to 1.05) **worse** | 0.78 / 0.13 / 2.84 |  |
| `random_add_sloped_gaussian` | 0.96 (0.93 to 0.99) **better** | 1.03 (1.02 to 1.05) **worse** | 1.02 / 0.15 / 2.82 |  |
| `random_s2_gaussian` | 1.00 (0.98 to 1.02) level | 1.03 (1.01 to 1.05) **worse** | 0.62 / 0.07 / 0.20 |  |
| `random_s_gaussian_n500` | 0.95 (0.91 to 0.99) **better** | 1.03 (1.01 to 1.05) **worse** | 0.28 / 0.06 / 0.13 |  |
| `random_corner_gaussian_n400` | 1.00 (0.99 to 1.01) level | 1.03 (1.01 to 1.04) **worse** | 0.27 / 0.05 / 0.06 |  |
| `random_te_tweedie` | 1.02 (1.00 to 1.05) **worse** | 1.03 (1.01 to 1.05) **worse** | 0.59 / 0.11 / 0.26 |  |
| `suite_te_negbin` | 1.02 (0.95 to 1.09) level | 1.03 (0.96 to 1.10) level | 12.31 / 0.16 / 0.12 | gam 31 |
| `random_bump_gaussian_n100` | 0.83 (0.77 to 0.89) **better** | 1.03 (1.00 to 1.06) **worse** | 0.36 / 0.06 / 0.04 |  |
| `random_sloped_gaussian_n200` | 1.00 (0.99 to 1.02) level | 1.03 (1.00 to 1.06) **worse** | 0.27 / 0.06 / 0.13 |  |
| `suite_te_beta` | 1.02 (0.99 to 1.04) level | 1.02 (0.99 to 1.04) level | 1.66 / 0.21 / 0.15 |  |
| `random_add_sloped_poisson` | 0.97 (0.95 to 0.99) **better** | 1.02 (0.99 to 1.04) level | 1.45 / 0.14 / 2.12 |  |
| `random_s_gaussian_n100` | 1.00 (0.99 to 1.01) level | 1.01 (0.99 to 1.03) level | 0.21 / 0.05 / 0.10 |  |
| `random_sloped_binomial_n500` | 1.00 (0.97 to 1.03) level | 1.01 (0.97 to 1.04) level | 0.36 / 0.07 / 0.08 |  |
| `random_bump_gaussian_n1000` | 0.31 (0.27 to 0.36) **better** | 1.01 (0.99 to 1.02) level | 0.32 / 0.11 / 0.11 |  |
| `random_group_gaussian` | 0.99 (0.97 to 1.01) level | 1.00 (1.00 to 1.01) level | 0.32 / 0.11 / 0.16 |  |
| `suite_te_poisson_quadratic` | 1.01 (0.98 to 1.04) level | 1.00 (0.98 to 1.03) level | 0.61 / 0.12 / 0.08 |  |
| `suite_te_gamma` | 1.00 (0.97 to 1.03) level | 0.99 (0.96 to 1.03) level | 0.76 / 0.13 / 0.16 |  |
| `random_skew_gaussian_n3000` | 0.11 (0.10 to 0.13) **better** | 0.97 (0.89 to 1.05) level | 0.93 / 0.23 / 0.62 |  |
| `suite_te_poisson` | 0.91 (0.89 to 0.94) **better** | 0.94 (0.92 to 0.96) **better** | 0.85 / 0.14 / 0.09 |  |
| `random_wiggly_binomial_n3000` | 0.41 (0.38 to 0.45) **better** | 0.93 (0.89 to 0.97) **better** | 11.99 / 0.22 / 0.65 | gam 2 |
| `random_wiggly_gaussian_n1000` | 0.25 (0.21 to 0.30) **better** | 0.85 (0.80 to 0.91) **better** | 0.86 / 0.11 / 0.17 |  |
| `random_tone_gaussian_n1000` | 0.39 (0.30 to 0.52) **better** | 0.71 (0.58 to 0.86) **better** | 0.37 / 0.10 / 0.23 |  |

## Terms that have no effect

On pure noise (`random_s_null_n200`) gam's error is 1.19 times that of the tuned mgcv (1.08 to 1.31). The models with
four smooths (`random_add_*`) contain one term without an effect each; there gam has 2 to 6 % more error.

The reason is the form of the second penalty, the one that can remove a term. gam's penalty charges the difference between
the two ends of a curve. mgcv's smooth with `select = TRUE` in effect charges the average slope at the two ends.

I compared six forms of this penalty on 8,280 data sets with eight kinds of truth and changed nothing else. The best of
the others, the slope at the ends, had 10 % less error on terms without an effect and 7 % more on curves like a sine. On
average it was 0.9 % better. No form was better without a clear loss elsewhere, so gam keeps its penalty.

If many of your terms may have no effect, compare with mgcv's `select = TRUE`.

## Repeat it

`bench/accuracy_draws.R` makes the data, runs both programs and prints the comparison:

```bash
Rscript bench/accuracy_draws.R path/to/gam 1:60 8 rows.tsv
```

Measured on 16 December 2026 with the engine of commit `6c3e7312b` and mgcv 1.9.1. Not covered: real data, survival and
location-scale models, and packages other than mgcv.

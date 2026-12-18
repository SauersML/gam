## Unreleased

<!--
One line per change that a user can notice: what is different, not how it was done.
Put it under Changed, Added or Fixed. Commit messages hold the rest.
-->

## gamfit 0.1.278 (2026-12-18)

This version repairs results that were wrong and fits many models that 0.1.277 refused. What can still go wrong is under "Known problems".

**Fit saved models again:** files from older versions are refused. Many names in formulas and options have changed. An old name is refused, and the message gives the new one.

### Fixed: results that were wrong

- **Very wide fits no longer compute with wrong matrix products.** On Intel and AMD processors with several threads, a product of two matrices could have wrong entries in a few columns, without a message, when its result was wider than a limit set by the third-level cache: from about 4,700 columns with 32 MB, 1,200 with 8 MB. The fault was in the matrix library, whose authors have withdrawn that version. gam now uses the repaired one.
- **Fits could stop before their optimum, without a warning,** and lose real effects. For counts with an offset, 0.1.277 lost 12 real slopes in 30 simulated tables of 240 rows; now none is lost. With four smooths and 100,000 rows, the error of a Gaussian fit fell from 0.075 to 0.020 of the spread of the true mean.
- **Default smooths could stop growing too early,** `te(x, z)` in particular. `mjs()` of two or more variables stayed at its small starting size.
- **Default smooths of counts could get far too large** when the counts vary more than a Poisson law allows. Predictions for new rows could then be absurdly large or infinite. The same holds for shares out of several trials. To model the extra variance as well, use `family="negative-binomial"`.
- **With few events, predictions could be far from the posterior mean** that `predict` promises: by more than 20% in 44 of 69 simulated smooth fits with at most 5 events, now in 6. A single fit can still be off by up to a factor of 4.
- Under a curved link, such as for probabilities and rates, predictions and intervals used a spread that was far too wide where the data say little, for example for a group without events.
- Binomial fits with a log link could predict probabilities above 1.
- A smooth came out too flat beside a very steep linear term, and a Gaussian fit could drop terms beside one very strong penalty. `s(x) + x:z` lost the straight line in `x`.
- With `s(x, by=g)`, the curve of a level could run flat where the level has no rows. It now goes on along its slope there. `x + s(x)` with a gap in `x` had the same fault.
- Monotone and bounded fits could report a mean outside their constraints, and bands that did not match their standard errors.
- Too narrow were the intervals of weak groups beside a slope (they held the truth in 87% of cases, now in 94%), those of constrained fits with an estimated scale, and that of `x` in `y ~ x + s(x, g, bs="re")`. The p-values of expectile fits were too small.
- Periodic smooths: a cyclic smooth fitted on very many rows predicted a shifted curve, `te(x, z, bs="cyclic")` did not wrap, and one-dimensional `duchon` smooths ignored `period=` or predicted with another kernel than they were fitted with.
- `duchon` smooths with a half-integer power in an odd number of dimensions were rounding error.
- An array was read in the wrong column order when the training columns were named `x0`, `x1` and so on. `curvature` and `debiased_functional` read columns by position, and the standard error of `debiased_functional` was too small.
- `sample()` on a survival fit drew from another model than the fitted one. On a marginal-slope fit that withholds its covariance its draws were too narrow; now it ends with an error that gives the reason.
- Event histories: forecasts of rare events were too high, and two latent factors on one mark got a wrong likelihood.
- Survival marginal-slope models with a score warp or link deviation predicted another function than the fitted one. Latent survival models left out the hazard before time 1e-9, which matters with a very small Weibull shape.
- Saved survival, location-scale, marginal-slope and transformation-normal models lost their weights. `select_topology` smoothed over the weight and offset columns.
- Fits depended on things that should not matter: `s(x, g, bs="sz")` on the names of the levels, and a transformation-normal fit on the unit of the response. `precision_hyperpriors` changed which model was fitted, and `id_column=` changed the identifiers.
- `constant_curvature` estimated the wrong curvature, and `gam diagnose` had wrong leverages for expectile fits and for links such as probit.

### Changed

Default smooths, those without `k=` or another size. Times compare both versions built alike, on four threads unless a line says otherwise. Errors are shares of the spread of the true curve.

- **They find more, mostly in less time.** They still start small and grow while the data ask for more, but the sizes are now compared on the fit in hand, without a refit at each one. In 348 simulated tables (cyclic, thin plate, `matern`, `duchon` and `sphere` smooths, and `s(x)` with many rows or a skewed `x`), 0.1.277 finds the signal in 185 and this version in at least 223. All fits together take about half as long as before (one thread each).
- **Fast waves are found.** With 60 waves in 50,000 rows, `s(x)` finds them on 3 of 3 simulated tables in about 4 s. 0.1.277 finds them on 1 of 3, in 19 s.
- **They stop growing where a single fit gets expensive,** and the fit then says that the smooth "grows no further". `s(x)` stops at 287 inner knots. A `tps`, `duchon` or `sphere` smooth grows to at most 520 centers with 2,000 rows, 355 with 50,000, 277 with 100,000 and 205 with 200,000. `matern` keeps its first size, as before. `k=` sets any size.
- What this limit can cost: a steep step in 50,000 rows had errors of 0.043, 0.041 and 0.043 on three tables, in 0.1.277 0.043, 0.040 and 0.040. The fits take 2 s instead of 20 to 113 s.
- Fits with `bounded()` beside a default smooth take about half as long, with about the same error: 77 s instead of 145 s for 42 simulated tables of `y ~ bounded(x, min=0, max=1) + s(z)` together (one thread each).
- A size of your own is often faster, but can be less accurate. On a table with 2,000 rows, `cyclic() + s() + sphere()` takes 5.7 s with an error of 0.031 (0.1.277: 5.4 s and 0.050). With `k=200` on the sphere it takes 1.3 s with an error of 0.049 ([#4649](https://github.com/SauersML/gam/issues/4649)).

Results that you read or compare:

- `summary()` has one p-value for each smooth and interaction, also for smooths without a second penalty.
- The p-value of a slope beside the curves of groups finds more real effects. In simulated tables of 100 rows, a slope of 3.5 standard errors had p < 0.05 this often (300 to 610 tables with the slope, 600 to 1,220 without):

    | Model, and the curves in the data | Slope found, before | Slope found, now | False alarms, before | False alarms, now |
    |---|---|---|---|---|
    | `s(z) + fs(z, g)`, one wave for all groups | 62% | 87% | 5.2% | 4.8% |
    | `fs(z, g)`, one wave for all groups | 40% | 69% | 5.5% | 4.2% |
    | `fs(z, g)`, a wave of its own for each group | 32% | 67% | 3.8% | 5.8% |

- `predict` gives every row a prediction, also one that the data say little about. Where the variance is too large for a number, the prediction is NaN, with a warning, and `mean_plugin` is still there ([#4648](https://github.com/SauersML/gam/issues/4648)).
- Bands are wider where the smoothing of a term is uncertain, above all where a curve was estimated as a straight line. The interval of a group that training never saw is wider too: it now includes the variance between groups.
- Don't compare `reml_score` or `raw_reml_score` with values from 0.1.277, because both are defined differently now. Fit the models you want to compare with the same version. Fits with a `shape=` or a bound have no `reml_score`.
- `compare_models` gives a tie to the model with fewer coefficients.
- `curvature` says `"undetermined"` instead of `"flat"` when its interval contains zero.

Formulas and options:

- `x*g` and `g*h`: no level of a factor is a reference any more. The slopes of the levels are deviations from their average and share one penalty.
- `s(x, g, bs="re")` is `group(g)` plus random slopes `g:x`. With numbered groups the formula has to say `group(g)`.
- `pca()` takes its projections, `pca(x1, x2, basis=...)`, instead of a file of scores.
- Settings that a fit would ignore are refused, in formulas, in `fit` and in `predict`.
- `sample()` draws 1000 per chain unless told otherwise.
- `predict(interval="conformal", calibration=...)` uses the weights of the model: the calibration rows and the new rows both need the weight column.
- `gpu="required"` without a CUDA device is refused at once. A GPU computes single large matrix products and factorizations only, never a whole fit.

These fits change as well: learned links, which can no longer fall and choose their smoothing by a corrected criterion; smooths with `bs="cr"`, cyclic smooths and `mjs(x, multiscale=true)`, whose second penalty is corrected; transformation-normal models, which predict the posterior mean; and default survival models of one cause, where some predictions move by more than 1%.

Gaussian fits need less memory: with four smooths and 100,000 rows 0.60 GB instead of 1.05.

### Changed names

An old name in a formula or an option is refused, and the error gives the new one.

| Before | Now |
| --- | --- |
| `transformation_normal=True`, `--transformation-normal` | `family="transformation-normal"` |
| `family="bernoulli"`, `"survival"`, `"softmax"`, `"categorical"` | `"binomial"`, `"royston-parmar"`, `"multinomial"`, `"multinomial"` |
| `family="gamma-log"` and the like | `family="gamma(log)"`, or `link=` |
| `flexible_link=True` | `link="flexible(probit)"` |
| `thinplate()`, `sos()`, `smooth()`, `bs="ds"` and the like | `tps()`, `sphere()`, `s()`, `bs="duchon"` |
| `shape=increasing`, `mono_inc`, `mpi`, `cvx` and the like | one name for each shape |
| `periods`, `cyclic`, `boundary`, `start_bc` as options of a smooth | `period=` with `origin=`, or `bc=` with `anchor=` |
| `k_x=5, k_z=8` | `k=[5, 8]` |
| `fit(constraints={"s(x)": "convex"})` | `s(x, shape=convex)` in the formula |
| `level_slopes(x, g)` | `g:x` |
| `s(x, g, bs="re", by=z)` | refused; write the terms one by one |
| `model.basis_check(data)` | `model.summary().basis_checks` |
| `model.smooth_significance(data)` | `model.summary().smooth_terms` |
| `summary["deviance"]`, `summary.to_dict()` | `summary.deviance`, `dataclasses.asdict(summary)` |
| `beta_0`, `beta_1` in posterior draws | coefficient names, such as `Intercept` and `s(x)[0]` |
| `GAMRegressor(config=...)` | `GAMRegressor(options=...)`, with every argument of `fit` |
| `fit_array`, `predict_array`, `design_matrix_array` | `fit`, `predict` and `design_matrix` take arrays |
| `predict(interval="confidence", level=0.95)` | `predict(interval=0.95)` |
| `eta`, `event_prob`, `failure_prob`, `risk_score` in tables of `gam predict` | the columns of `Model.predict` |
| `diagnose(y=...)`, `plot(y=...)` | the response is read from the table |
| `Diagnostics.from_predictions`, `Diagnostics.from_binary_classification` | `model.diagnose(data)` |
| `model.evidence_ratio_vs(other)` | `evidence_ratio` in the ranking of `compare_models` |
| `posterior_predict` of a multinomial model | `sample_replicates` |
| `gamfit.plot.model`, `gamfit.plot.trace` | `model.plot`, `plot_trace` of the posterior draws |
| `survival_at_chunks`, `write_survival_at_csv` | `survival_at` returns an array |
| `hazard_at_chunks`, `cumulative_hazard_at_chunks` | `hazard_at`, `cumulative_hazard_at` |
| `failure_at(t)` | `1 - survival_at(t)` |
| `risk_score_at`, `concordance(horizon=...)` | `concordance(times, events, risk_score=...)` |
| `gam joint-events`, `fit_joint_event_model`, `JointEventModel` | `gam fit-events --formula 1`, `fit_event_history`, `EventHistoryModel` |
| `load_joint_event_model` | `gamfit.load` |
| `BSpline(periodic=...)`, `Duchon(periodic_per_axis=...)` | `BSpline(period=...)`, `Duchon(periods=...)` |
| `n_centers=`, `Sphere(kernel="harmonic")` | `centers=`, `Sphere(degree=...)` |
| `gamfit.basis` | `evaluate`, `jacobian` and `penalty` of each smooth in `gamfit.smooth` |
| `TopologyAutoSelector`, `stack_topologies` | `select_topology`, `compare_models` |
| `select_topology(return_fits=True)` | every entry of `ranked` has its `model` |
| `glm_full_conformal` | `predict(interval="conformal", training_data=...)` |
| `gaussian_reml_fit_backward` and its relatives | `fit["state"].backward(...)` |
| `gaussian_reml_fit_with_constraints_forward` | `gaussian_reml_fit_constrained` |
| `format_cuda_diagnostics()`, `cuda_subprocess_library_dirs()` | `cuda_diagnostics()`, and `wheel_library_dirs` in it |
| `gamfit.geometry` | `gamfit.manifolds` |
| `spherical`, `clr`, `alr` as `response_geometry` | `sphere`, `simplex` |
| `RemlConvergenceError`, `PredictInputError` and other fine classes | `FormulaError`, `DataError`, `ConvergenceError`, `NotFittedError`, `InternalError`; `error.variant` names the cause |

These have no replacement: `survival_time_anchor=`, `fit(latents=..., penalties=...)`,
`gamfit.penalties`, `gamfit.kernels`, `gamfit.diagnostics`, `explain_error`,
`Model.used_device`, `Summary.null_space_logdet`, `FormulaValidation.supported_by_python`,
`period=` on `matern()` and `tps()`, `response_coordinates=`, `response_reference=`,
`Categorical`, `LatentCoord` and `PeriodicSplineCurve` in `gamfit.smooth`, the smoothing-parameter
posterior diagnostic, and in `gamfit.reml` `gaussian_reml_fit_formula`, `init_lambda=` of
`gaussian_reml_fit`, and the fits with latent coordinates or positions.

### Added

- Event histories take laboratory values and other measurements, with marks declared `measured`. Forecasts are posterior means with a standard deviation, and saved models can be loaded from Python.
- `gam predict` predicts competing risks, and Python predicts latent survival models. With `interval=`, competing risks have `cif_lower` and `cif_upper` again, without a correction for smoothing uncertainty yet.
- `predict(interval=0.95, observation_interval=True)` for transformation-normal models.
- `summary()` of a survival location-scale fit has p-values for its smooth terms.
- `s(x, by=g)` grows its basis as `s(x)` does.
- `bounded()` works without an intercept.
- `matern(x1, x2, x3)` fits past about 20,000 rows.
- `estimate_curvature` estimates the curvature of a response space, and `gam fit --response-geometry` fits a response on a manifold.
- Rust: `gam::Model` fits, saves and loads every model that a formula describes.

### Fixed: fits that were refused, predictions that took too long

- Predictions from the default survival model: 20 people of a lung cancer table took about 40 minutes and now take under a second.
- Additive models: of 1,206 simulated ones 0.1.277 refused 38 and had not finished one after 18 minutes. Shortly before this release one was refused, which 0.1.277 fits, and the slowest took 6 s.
- Models with 64 or more smoothing parameters: 0.1.277 fitted none of five simulated ones, now all five fit. The slowest, a yes/no model with 80, takes 273 s.
- Negative-binomial models: with a surface or several smooths, 0.1.277 refused 103 of 300 simulated tables, now none is refused. `theta` is estimated together with the smoothing, so its value can change.
- Survival models with delayed entry: of 90 simulated tables 60 are fitted, before 32. Most that are still refused have 100 rows or fewer. Many marginal-slope models fit now as well.
- `matern()` fits: 0.1.277 refused 7 of 41 simulated tables, now none is refused.
- Covariates of any size: `y ~ x + s(z)` with `x` of size 1e8, such as a position in base pairs, or of size 1e-8, and `linear(x, min=0)`, whose p-value was missing from size 1e6 on ([#4650](https://github.com/SauersML/gam/issues/4650)).
- Logit, Poisson, Tweedie, gamma and expectile fits that failed late in the search although they had a solution.
- `y ~ 0 + year` for counts and yes/no data, `y ~ g*h` with an empty combination of levels, and `s(x, by=g)` with a level that has one row.
- `predict(interval=...)` of a constrained fit with a curved link, `summary()` of a fit with a learned link, and full-conformal sets of Poisson fits, which had no upper end.
- Column names with spaces or brackets in `y ~ .` and in the response, new rows without the response, and Parquet files with factors stored as numbers.

### Known problems

Finds less, or is less accurate, than 0.1.277:

- A default `sphere(lat, lon)` can miss a fine wave. We tried twelve periods around the globe on eight simulated tables with 3,000 rows: 0.1.277 finds the wave in one, this version in none. `sphere(lat, lon, k=512)` finds it; `k=256` is not enough.
- A default `te(x, z)` has an error about 2.5% larger with normal noise and 0.9% larger for a beta response (150 simulated tables each). `te(x, z, k=10)` sets the size yourself ([#4652](https://github.com/SauersML/gam/issues/4652)).
- A default smooth of Poisson counts that follows a fast wave has an error 1 to 10% larger in our test with eight waves.
- With about five expected events, 95% intervals hold the true risk in 90% of the rows, before in 93%.

Wrong or misleading, without a warning:

- A yes/no marginal-slope model can predict wrongly, as in 0.1.277, when a smooth of its main formula learns a length scale (`matern(x, z)`, or `duchon` with `length_scale=auto`) and the mean or spread of the score depends on the covariates. By how much has not been measured. Until the next version, use `duchon(x, z)` or set the length scale yourself, such as `matern(x, z, length_scale=1)`.
- Marginal-slope models can predict wrongly for new rows outside the range of the training data, as in 0.1.277. For example, a value of `residual_columns` beyond all those seen in training counts as the nearest one seen. This is repaired for the next version.
- Default smooths of gamma, inverse Gaussian, Tweedie and log-link Gaussian fits can stay far too small, as in 0.1.277: ten waves in 400 rows come out as a flat line. Give the smooth a size, such as `s(x, k=30)`.
- Beside a `bounded()` slope, a default smooth of normal data misses fast waves, as in 0.1.277: twelve waves in 1,500 rows on all five simulated tables. A larger size of your own, such as `s(z, k=60)`, should help, but we have not tried it.
- The length scale that `matern()` learns can stop far too short, as in 0.1.277. Try fixed ones of 4, 8, 16 and 32 times the range of the data, such as `matern(x, z, length_scale=8)` for covariates between 0 and 1, and keep the fit with the lowest `reml_score` ([#2668](https://github.com/SauersML/gam/issues/2668)).
- When a covariate separates yes from no completely, a fit can count as converged without being at its optimum. Compare `summary().convergence["outer"]["projected_gradient_norm"]` with `1 / (2 * n_obs)`. If it is far larger, don't rely on the smoothing. A small value does not rule the problem out.
- In yes/no data whose few events all lie at one end of a covariate, the predicted means can be too large, as in 0.1.277: with 12 events at one end of 300 rows they add up to 17.8.
- With few events, bands from `covariance_mode="conditional"` can be very narrow, because they leave out the uncertainty of the smoothing. Use the default band.
- Under a log link, a row at the edge of the data without any events can get a mean several times too large. Its standard error is then wide as well, so read the two together ([#4648](https://github.com/SauersML/gam/issues/4648)).
- Intervals of a smooth with a `shape=` are too narrow where the true curve has a corner ([#4643](https://github.com/SauersML/gam/issues/4643)), and far too narrow for a gamma response that rises and falls but is fitted as increasing. If the response may fall, leave out the `shape=` ([#4642](https://github.com/SauersML/gam/issues/4642)).
- Beside a large `te`, `sz`, `matern`, `mjs` or `sphere` smooth, the p-value of another term can miss a real effect. Where a small surface is enough, `te(x, z, k=5)` helps.
- In survival marginal-slope models, the standard errors of predicted survivals below about 1 in a billion are too small.
- A transformation-normal model with `duchon(..., length_scale=auto, scale_dims=true)` can stop away from its optimum. Use a fixed length scale ([#4567](https://github.com/SauersML/gam/issues/4567)).
- Interval-censored survival fits with very few events can report wrong effective degrees of freedom. Don't compare such fits by their conditional AIC.
- Integer weights can give another fit than repeated rows: a multinomial fit on a small table ([#4639](https://github.com/SauersML/gam/issues/4639)), and a default `s(x, by=g)` of counts where the levels of `g` have very different weights. For the second, `s(x, by=g, k=20)` helps.

Refused, or no answer:

- A survival marginal-slope fit can be refused or run very long, also on ordinary data. Shortly before this release, 3 of 11 simulated tables with 1,200 people ended without a model ([#4644](https://github.com/SauersML/gam/issues/4644)). With few events it can also stop short of its optimum ([#3209](https://github.com/SauersML/gam/issues/3209)).
- A default survival fit in which every row enters after time 0 is still often refused on small tables, less often than in 0.1.277 ([#4593](https://github.com/SauersML/gam/issues/4593)).
- A learned link can be refused where 0.1.277 fits it: when the true link is much steeper than its base link ([#4638](https://github.com/SauersML/gam/issues/4638)), or when the best smoothing lies where the link would start to fall ([#2748](https://github.com/SauersML/gam/issues/2748)). A fixed link avoids it, but can fit such data less well.
- `link="sas"` is often refused, as in 0.1.277. Use `link="logit"` or another fixed link. The next version no longer has `sas`; `beta-logistic` learns the same two properties.
- A yes/no smooth of a very small table with a single event can be refused. Use a straight line, `y ~ x`, there.
- A yes/no model with 200 smoothing parameters and 6,000 rows had no answer after 400 s, as in 0.1.277.
- `gam predict --out` writes no table for a yes/no marginal-slope model when the probability of a single row rounds to 1, as in 0.1.277. This is common with a strong score. It is repaired for the next version.
- A fit with smooths or groups in `noise_formula` can be refused where 0.1.277 fits it: 1 of 400 simulated tables ([#4646](https://github.com/SauersML/gam/issues/4646)).
- A smooth of a Poisson fit can still come without a p-value, less often than in 0.1.277. The row in `summary()` gives the reason. `compare_models` can still compare the models with and without the smooth ([#4645](https://github.com/SauersML/gam/issues/4645)).

Slow (both versions built alike, four threads, one simulated table each unless a line says otherwise):

- Curves of many groups, `s(x) + fs(x, g)`: with 50 groups and 50,000 rows a fit took about 332 s instead of 38 s, with an error of 0.052 instead of 0.106, measured before the last changes to the size search. With 5,000 rows it is faster than in 0.1.277 ([#4655](https://github.com/SauersML/gam/issues/4655)).
- Four smooths of very skewed covariates with 50,000 rows: 20 s instead of 4 s, with an error of 0.058 instead of 0.512. `s(x, k=75, knot_placement="quantile")` for each takes 9 s, with an error of 0.041. That suits curves that change with the ranks of the covariate. For waves that are regular in `x` itself, the usual even knots are far better.
- A yes/no fit with `link(type=flexible(probit))`, two smooths and 20,000 rows: 53 s instead of 42 s. With `s(x, k=10)` for both it takes 38 s.
- A `beta-logistic` link with few events can be slow: over a minute on one table with 19 events.
- Some small survival marginal-slope fits take about twice as long as before.

## gamfit 0.1.277 (2026-12-16)

### Changed

- Sparse autoencoders and the PyTorch bridge moved to [gam-sae](https://github.com/SauersML/gam-sae): `gamfit.sae`, `gamfit.torch`, `gamfit.identifiability` and `gam crosscoder` are gone, and `gamfit.load` no longer reads saved manifold SAEs.
- `gam parameter-decomposition` and `gamfit.examples` are gone. Example scripts are in `examples/`.
- Free-threaded Python has no wheel any more. `pip` builds gamfit there from source, which needs a Rust toolchain.

### Fixed

- Multinomial models could predict new rows for the wrong factor level when the new table did not hold every level. Fit saved multinomial models again.
- `matern` smooths with an estimated length scale predicted new rows wrongly.
- Binary marginal-slope fits could end with nearly flat surfaces. Fit such models again.
- Standard errors of flexible-link fits were too large.
- Competing-risks fits left out the fixed part of an anchored smooth. Fit such models again.
- A Gaussian location-scale model lost part of the mean smooth when both formulas used the same column.
- `s(x)` stayed too small when `x` had an extreme outlier.
- The result of a fit could depend on the units of a covariate.
- `gam report` drew the wrong curve for a smooth.
- Some multinomial models with more than 24 smoothing parameters were refused. Such fits now use exact curvature, which takes longer.
- A Gaussian response without noise was refused.

### Known problems

- `te(x, z)` without a size can stay too coarse or take minutes. A size such as `te(x, z, k=15)` avoids both.
- A marginal-slope survival fit of a rare competing event can be refused.
- `y ~ x` with a Poisson response and an offset can lose a small real slope without a warning.
- A very steep trend flattens the smooth beside it without a warning.

## Shipped before gamfit 0.1.277

- Survival bands are intervals of the predicted survival probability itself. They are no longer symmetric, and they stay between 0 and 1.
- Competing risks: `cif_lower`, `cif_upper` and the `failure_prob_*_lower` and `_upper` columns are gone, because no valid band is known for them. `cif_se` remains.
- Full conformal prediction chooses the smoothing again for Poisson models and for logistic and Poisson models with several smooths, and gives the same result on every call.
- `family="poisson"` accepts non-integer responses and fractional weights when you name the family.
- Royston-Parmar smooths and linear terms have p-values in `summary()`.
- Fixed: two-dimensional `duchon` smooths could be refused or get a wrong penalty, `flexible(...)` links crashed, and `cyclic` smooths with three basis functions failed.

## gamfit 0.1.276 (2026-09-24)

- `model.predict(..., time_grid=...)` evaluates a survival model at your own times.
- `outer_start_levels` sets the starting points of a binary marginal-slope fit.
- A survival marginal-slope fit whose solution is not identified now says so.

## gamfit 0.1.272 (2026-09-22)

- On Alpine Linux without a CUDA driver, fits run on the CPU again.

## gamfit 0.1.271 (2026-09-22)

- `compare_models` refuses models that were not fitted to the same rows.

## gamfit 0.1.269 (2026-09-21)

- Binary marginal-slope predictions include the derivative of the risk in the score: `mean_score_derivative` and `probit_score_derivative`.
- Event histories: `posterior_predictive_*` forecasts average over the uncertainty in the parameters.

## Older releases

The [last long version](https://github.com/SauersML/gam/blob/21602421c3d9a5338a45cc82cdc2b21c10276099/CHANGELOG.md)
of this file, at commit `21602421c3`, has the details of these and all earlier releases.

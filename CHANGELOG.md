## Unreleased

<!--
One line per change that a user can notice: what is different, not how it was done.
Put it under Changed, Added or Fixed. Commit messages hold the rest.
-->

This version fits many models that 0.1.277 refused, and some of its fits are closer to the truth, because
the old ones had stopped too early. In simulated data:

- Additive models: of 1,206 tables 0.1.277 refused 38 and had not finished one after 18 minutes. Shortly before this release one was refused, which 0.1.277 fits, and the slowest took 6 s. The slowest that 0.1.277 finished took 8 minutes.
- Negative-binomial models with several smooths: 0.1.277 refused 103 of 300 tables, now none is refused.
- Default survival models: of 180 tables, half of them with late entry, 150 are now fitted and predicted. 0.1.277 could not fit or predict 48 of these, and was not done with 22 more in the time allowed. 30 tables with late entry are still refused, one of which 0.1.277 fitted. Where both versions predict, the curves are equally accurate.
- Counts with an offset: in 30 tables 0.1.277 lost 12 real slopes, now none is lost.
- Four smooths and 100,000 rows: the error of a Gaussian fit falls from 0.075 to 0.020. The fit takes about 11 s instead of 6.
- Weak groups beside a slope: their 95% intervals hold the truth in 94% of cases, before in 87%.

Predicting 20 people from a survival model of the `lung` data takes 0.7 s instead of 40 minutes.
What can still go wrong, and what helps, is under "Known problems" below.

Fit saved models again: files from older versions are refused.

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

### Changed

- `x*g` and `g*h`: no level of a factor is a reference any more. The slopes of the levels are deviations from their average and share one penalty.
- `s(x, g, bs="re")` is `group(g)` plus random slopes `g:x`. With numbered groups the formula has to say `group(g)`.
- `pca()` takes its projections, `pca(x1, x2, basis=...)`, instead of a file of scores.
- A group that training never saw is predicted with the variance between groups, so its interval is wider.
- Bands are wider where the smoothing of a term is uncertain, above all where a curve was estimated as a straight line.
- For groups beside a slope with `min=` or `max=`, the 95% intervals are 11 to 13% narrower. They hold the truth in 91.5 to 95.0% of cases, against 92.3 to 95.0% in 0.1.277 (four distances of the slope from its limit, 120 simulated tables each).
- With few events, `predict` returns the posterior mean it promises, and its predictions add up to the right number of events. In 69 simulated smooth fits with at most 5 events it was off from the exact posterior mean by more than 20% in 44 fits before and in 6 now; the median difference fell from 26% to 0.4%.
- The limits of that: predictions do not come closer to the true risk of a single person. With 1 to 5 events a single fit can still differ from the exact posterior mean by up to a factor of 4. At five expected events the 95% intervals cover the true risk in 90% of the rows, before in 93%.
- Under a curved link, predictions and their intervals use the spread that the posterior itself has. The curvature at the fitted coefficients gives a far wider one where the data say little, as for a group without events. `Model.design_matrix` returns these covariances; those of the summary have not changed.
- `predict` gives every row a prediction, also one that the data say little about, such as a row of a group without events. Where the variance is too large for a number, the prediction is NaN, with a warning, and `mean_plugin` is still there ([#4648](https://github.com/SauersML/gam/issues/4648)).
- Transformation-normal models predict the posterior mean, and place their knots at quantiles of the response.
- A learned link never falls. It is fitted together with the coefficients.
- The smoothing of a binomial fit with a learned link is chosen by a corrected criterion, so these fits change.
- `summary()` has one p-value for each smooth, and it hardly depends on how the other smooths were shrunk. Interactions have one, and so do smooths without a second penalty.
- Event-history fits take a third less time: 80 s instead of 120 s for 120 people with 704 events, on seven threads. The saved model is the same.
- A default smooth starts with a small basis and grows while the data ask for more. It now stops when everything still to be gained is too small to matter: about what a 1% larger error of the fit would be worth. In 5,400 simulated data sets with one smooth, this changed the error by at most 0.30% on average (standard error 0.10%) in any of 72 situations. In 20 simulated settings with several smooths it was 0.08% on average and 0.60% at worst.
- A default cyclic, thin plate, Duchon, sphere or `fs` smooth finds its size from the fit in hand, without a refit at each size. In 336 simulated tables with a signal, 0.1.277 finds it in 181 and this version in 216: 36 are won and 1 is lost.
- Marginal-slope fits for yes/no outcomes take about as long as in 0.1.277: 7 to 8 s instead of 6 for a plain fit with 6,000 rows, 182 to 184 s instead of 201 to 206 for 16,000 rows with 13 smoothing parameters. Small fits can take longer: 2.3 s instead of 1.7 with 768 rows. The search now looks for a better optimum far from its first solutions only once, from the best of its starts. Looking from every start gave a slightly lower criterion in 3 of 90 simulated tables, by 0.0064, 0.0014 and 0.0010; the error of the predicted risk differed by at most 0.0002 ([#4580](https://github.com/SauersML/gam/issues/4580)).
- 44 other survival, marginal-slope and transformation fits from our tests, all with inequality constraints, took less than half the time of 0.1.277 in total (one run each). Some small survival marginal-slope fits take about twice as long.
- Some fits take longer, because they used to stop short of their optimum. A simulated time-to-event fit of 2,000 people takes about 12 s instead of about 6.
- `compare_models` gives a tie to the model with fewer coefficients.
- Don't compare `reml_score` or `raw_reml_score` with values from 0.1.277: fit the models you want to compare with the same version. `reml_score` now charges the coefficients that no penalty shrinks, such as the intercept or `linear(x, double_penalty=false)`, once; they were charged twice. The size of a default smooth is chosen by this score, so it can change too. Both scores of a Gaussian fit are now in the units of the response. The difference in `reml_score` between two models no longer changes with the units of the response or of an unpenalized covariate. The difference in `raw_reml_score` still does if the models leave a different number of coefficients unpenalized.
- For a single-hazard survival fit, `raw_reml_score` in `model.summary()` is now the marginal likelihood criterion that the smoothing search minimizes. Until 0.1.277 it was the penalized negative log-likelihood, so values can't be compared across these versions. `reml_score` stays `None` for survival fits, and `reml_score_unavailable` gives the reason.
- Fits with a `shape=` or a bound have no `reml_score`.
- A default survival fit of one cause keeps the bounds of its baseline. This can move some default predictions by more than 1%.
- A survival fit without smoothing is refused when it ends at a point whose Hessian is not positive definite. A column that repeats another does not cause that.
- When a survival marginal-slope fit is refused because a limit without a time trend fits better, the message now says that the search found no optimum. It used to say that the data do not identify the time trend, which can be wrong.
- Smooths with `bs="cr"`, cyclic smooths and `mjs(x, multiscale=true)` have a corrected second penalty, so their fits change.
- `sample()` uses one sampler and draws 1000 per chain unless told otherwise.
- Settings that a fit would ignore are refused, in formulas, in `fit` and in `predict`.
- `predict` refuses a saved covariance that has a negative variance. It used to count as no uncertainty.
- `curvature` says `"undetermined"` instead of `"flat"` when its interval contains zero.
- Text columns of a Parquet file have the same level order as in a CSV file.
- A split-conformal band, `predict(interval="conformal", calibration=...)`, is built around the reported mean, also under a curved link. If the model has weights, the band uses them: the calibration rows and the new rows both need the weight column.
- Gaussian fits need less memory. With four smooths and 100,000 rows the peak fell from 1.05 to 0.60 GB, with 20 smooths and 10,000 rows from 0.62 to 0.43 GB. A fit with one smooth and a million rows takes about 4.6 s instead of 10, with the same prediction error (two runs each).
- `gpu="required"` without a CUDA device is refused at once. A GPU now computes single large matrix products and factorizations only, never a whole fit.
- Errors, warnings and the command-line help say what is wrong and what to do.
- The documentation is shorter, and each model family has an example script.

### Added

- Event histories take laboratory values and other measurements, with marks declared `measured`.
- Event-history forecasts are posterior means and come with a standard deviation. Saved models can be loaded from Python.
- `gam fit --response-geometry` fits a response on a manifold from the command line.
- `gam predict` predicts competing risks, and Python predicts latent survival models.
- Competing-risks predictions with `interval=` have `cif_lower` and `cif_upper` again. They have no correction for smoothing uncertainty yet. `cif_band_refusal` is gone.
- `predict(interval=0.95, observation_interval=True)` for transformation-normal models.
- `estimate_curvature` estimates the curvature of a response space.
- `summary()` of a survival location-scale fit has p-values for its smooth terms.
- `s(x, by=g)` grows its basis as `s(x)` does.
- `bounded()` works without an intercept.
- Rust: `gam::Model` fits, saves and loads every model that a formula describes.
- `matern(x1, x2, x3)` fits past about 20,000 rows.

### Fixed: results that were wrong

- Fits could stop at a point that is not the optimum, without a warning. `y ~ x` and default smooths could also lose a real slope: for a Poisson response with an offset, 0.1.277 lost 12 slopes in 30 simulated tables of 240 rows; now none is lost.
- With four smooths and 100,000 simulated rows, 0.1.277 stopped at a bad optimum. A Gaussian fit took about 6 s with an error of 0.075, and takes about 11 s with 0.020 now. A Poisson fit that 0.1.277 had not finished after 200 s takes about 68 s, with an error of 0.022 (eight threads, two runs each, measured shortly before the release). The error is the RMSE of the predicted mean on new rows, divided by the standard deviation of the true mean.
- Fits of very large data sets could stop far from the best fit.
- A Gaussian fit could drop terms beside one very strong penalty.
- Monotone and bounded fits could report a mean outside their constraints, and bands that did not match their standard errors.
- Binomial fits with a log link could predict probabilities above 1, and their search for the smoothing parameters followed a slope that was a few percent off.
- Cyclic smooths fitted on very many rows predicted a shifted curve.
- `period=` was ignored on `duchon(x, periodic=true)`, and `te(x, z, bs="cyclic")` did not wrap.
- Periodic one-dimensional `duchon` smooths predicted with another kernel than they were fitted with.
- `duchon` smooths with a half-integer power in an odd number of dimensions were rounding error.
- `s(x) + x:z` lost the straight line in `x`.
- An array was read in the wrong column order when the training columns were named `x0`, `x1` and so on.
- `curvature` and `debiased_functional` read columns by position, and the standard error of `debiased_functional` was too small.
- The effect of `x` in `y ~ x + s(x, g, bs="re")` had a standard error that was too small.
- Intervals of constrained fits with an estimated scale were too narrow.
- Intervals of weak group effects beside a slope were too narrow: the 95% intervals held the truth in 87% of cases and hold it in 94% now (100 to 120 simulated tables). For strong groups it is 95%, as before.
- p-values of expectile fits were too small.
- Forecasts of rare events in event histories were too high, and two latent factors on one mark got a wrong likelihood.
- Latent survival models left out the hazard before time 1e-9 for people without delayed entry. With a very small Weibull shape that is most of it.
- Survival marginal-slope models with a score warp or link deviation predicted another function than the fitted one.
- `sample()` on a survival fit drew from another model than the fitted one.
- `sample()` on a marginal-slope fit that withholds its covariance, because the score was estimated from the same data, returned draws that were too narrow, without a warning. It now ends with an error that gives the fit's reason, as `predict` does for an interval.
- Saved survival, location-scale, marginal-slope and transformation-normal models lost their weights.
- `gam diagnose` had wrong leverages for expectile fits and for links such as probit.
- `select_topology` smoothed over the weight and offset columns.
- `precision_hyperpriors` changed which model was fitted.
- `constant_curvature` estimated the wrong curvature.
- A smooth came out too flat beside a very steep linear term.
- Default smooths, `te(x, z)` in particular, could stop growing too early.
- Default smooths of counts could get far too large when the counts vary more than a Poisson law allows. This could ruin predictions: fitted to four fifths of the 248 firms of the [tour](https://github.com/SauersML/gam/blob/main/docs/tour.md), the default smooth took 177 coefficients in 38 of 40 fits, and some means for the firms left out were absurdly large or infinite. It now takes 22 to 37, and predicts those firms as well as `k=10` does. The fit still has the variance of a Poisson law; `family="negative-binomial"` models the extra variance. The size of smooths for shares out of several trials now allows for extra variance in the same way.
- `mjs()` of two or more variables stayed at its small starting size: 9 centers for 484 rows, now 16. A size set with `centers=` was not affected.
- `s(x, g, bs="sz")` depended on the names of the levels.
- `id_column=` changed the identifiers.
- A transformation-normal fit depended on the unit of the response.
- With `s(x, by=g)`, the curve of a level whose rows cover only part of `x` could run flat where the level has no rows. It now goes on along its slope there. `x + s(x)` with a gap in `x` had the same fault.

### Fixed: fits that were refused, predictions that took too long

- Predicting from the default survival model no longer takes minutes: 20 held-out people of a lung cancer table, on the default time grid, took about 40 minutes in 0.1.277 and take 0.7 s now (one run each). After 150 fits to simulated tables no prediction failed; in 0.1.277 it failed after 18 of 122.
- Additive models with many smooths, refused as "not stationary". A reported table with 921 rows is refused by 0.1.277 and now fits in 2.5 to 3.9 s.
- Of 1,206 simulated additive models, 0.1.277 refused 38 and had not finished one after 1,069 s; shortly before this release one was refused, which 0.1.277 fits. A repair for it has gone in since, but that model has not been run again. The longest fit took 6 s; the longest that 0.1.277 finished took 491 s.
- Negative-binomial smooths, refused with "did not certify a joint optimum". Of 300 simulated tables 0.1.277 refused 103 (89 of 150 with a surface `te(x, z)`, 14 of 150 with four smooths), now none is refused. Where both versions fit, the error is the same or slightly lower. `theta` is now estimated together with the smoothing, so its value can change.
- Many survival models with delayed entry. Of 90 simulated tables in which all rows but one enter late, 60 are fitted, against 32 in 0.1.277; from 300 rows on it is 51 of 54 against 27. Of the 30 that are still refused, 27 have 30 or 100 rows.
- Survival predictions far before the first event.
- Many survival marginal-slope models. The known problems name those that can still be refused.
- `matern()` fits: of 41 simulated tables 0.1.277 refused 7, now none is refused.
- The p-value of a smooth with a large basis, which could be missing with the reason `not_identified`, because the test lost the smaller of its penalties to rounding.
- Logit, Poisson, Tweedie, gamma and expectile fits that failed late in the search although they had a solution.
- `predict(interval=...)` of a constrained fit with a curved link, which could stop with "the posterior variance of the mean ... is not a number".
- `y ~ x + s(z)` with `x` of size 1e8, such as a position in base pairs. The slope of a plain `x` or `linear(x)` beside a smooth is the same in units from 1 to 1e8.
- Slopes with a bound or a penalty on a covariate of any size: `linear(x, min=0)` with `x` of size 1e8, and `x + s(z)` with `x` of size 1e-8. Such a column is now scaled for the solve. The model stays the same.
- A bounded slope, such as `linear(x, min=0)`, on a covariate of size 1e6 or more has a p-value, and the p-values of the other terms no longer change with its unit ([#4650](https://github.com/SauersML/gam/issues/4650)).
- `summary()` of a fit with a learned link, which could stop with "WPS PSD trace is negative beyond roundoff". The corrected AIC of these fits changes.
- `y ~ 0 + year` for counts and yes/no data, `y ~ g*h` with an empty combination of levels, and `s(x, by=g)` with a level that has one row.
- Full-conformal sets of Poisson fits had no upper end.
- Column names with spaces or brackets in `y ~ .` and in the response.
- New rows without the response, and Parquet files with factors stored as numbers.

### Known problems

Wrong or misleading, without a warning:

- Default smooths of gamma, inverse Gaussian, Tweedie and log-link Gaussian fits can stay far too small, as in 0.1.277: ten waves in 400 rows come out as a flat line. Give the smooth a size, such as `s(x, k=30)`.
- Where the true curve of a monotone smooth has a corner, the intervals are too narrow: they held the truth there in 42 and 74% of cases, against 91 and 92% with a plain `s(z)`. The 42% was measured before a repair that widens intervals beside a straight line ([#4643](https://github.com/SauersML/gam/issues/4643)).
- The length scale that `matern()` learns can stop far too short, and the fit still counts as converged, as in 0.1.277. On 33 of 41 simulated tables the best of twelve given lengths had a better criterion, by 2.3 in the median of all tables, and by far more where the noise is small. Good lengths can be much larger than the range of the data. Try 4, 8, 16 and 32 times that range, such as `matern(x, z, length_scale=8)` for covariates between 0 and 1, and keep the fit with the lowest `reml_score` ([#2668](https://github.com/SauersML/gam/issues/2668)).
- Under a log link, a row at the edge of the data without any events can get a mean several times too large when the fit is very uncertain there. Its standard error is then wide as well, so read the two together ([#4648](https://github.com/SauersML/gam/issues/4648)).
- A transformation-normal model with `duchon(..., length_scale=auto, scale_dims=true)` can stop away from its optimum, as in 0.1.277. On our test table a fixed length scale gave a sound fit ([#4567](https://github.com/SauersML/gam/issues/4567)).
- Where a gamma response rises and falls again but is fitted as increasing, the intervals are far too narrow. The 95% intervals hold the closest increasing curve in 63% of cases, and in 0.1.277 in 69%. If the response may fall, leave out the `shape=` ([#4642](https://github.com/SauersML/gam/issues/4642)).
- A default `te(x, z)` is slightly less accurate than in 0.1.277: the error is about 2.5% larger with normal noise (standard error 0.6%) and 0.9% larger for a beta response (0.3%), in 150 simulated tables each ([#4652](https://github.com/SauersML/gam/issues/4652)). Its basis more often stays at the first size. `te(x, z, k=10)` sets the size yourself.
- A default smooth of Poisson counts that follows a fast wave gets a larger basis than in 0.1.277, and is slightly less accurate. In our test with eight waves the error of the curve was on average 5% larger with 250 rows, 1% with 600 and about a tenth with 2,000 (five simulated tables each). `k=` sets the size by hand; we have not measured how much that helps here.
- A survival marginal-slope fit with few events can stop short of its optimum and still be accepted. On one simulated table the criterion ends at 1034.3, and the search can reach 1031.7. How much this changes the predictions has not been measured ([#3209](https://github.com/SauersML/gam/issues/3209)).
- Interval-censored survival fits with very few events can report wrong effective degrees of freedom, as in 0.1.277: 1.84 instead of 2.15 with five events in 200 rows. The conditional AIC is then off by twice as much.
- On small data, a multinomial fit with integer sample weights can differ from the fit with repeated rows. With 150 rows, the largest gap in a predicted probability was below 0.02 in 9 of 10 simulated data sets and 0.15 in the worst ([#4639](https://github.com/SauersML/gam/issues/4639)).
- A default smooth `s(x, by=g)` in a Poisson fit takes its size from the mean weight of the whole table. Where the levels of `g` have very different weights, a curve can get another size than the same rows written out would give it. `s(x, by=g, k=20)` sets the size yourself. It is repaired for the next version.
- Beside a large `te`, `sz`, `matern`, `mjs` or `sphere` smooth, or a large one with a `shape=`, the p-value of another term can miss a real effect, because the test takes these smooths out whole. In a simulation of the test alone, with 100 rows, it found a slope of three standard errors in 23% of the tables beside a `te` of 9 by 9 functions, and in 66% beside one of 5 by 5. Without an effect, 5.4% of the p-values beside the large one were below 0.05 (about 1,780 tables each). Whole fits still find more than in 0.1.277: beside a default `te(z, u)` a slope of 3.5 standard errors in 80% of the tables, before in 49%, and beside `fs(z, g)` in 73%, before in 60% (2,225 simulated tables of 100 rows for each, with a covariate unrelated to the smooth). Where a small surface is enough, `te(x, z, k=5)` helps.
- When the groups of `fs(z, g)` share a curve, write `s(z)` beside it. Without `s(z)`, another covariate that follows `z` can get a very small p-value without having an effect, as in 0.1.277.

Refused, or no answer:

- New in this version: a binomial fit with a learned link can stop with the internal error "link-wiggle fit reached assembly without its joint [Mean, LinkWiggle] posterior covariance" when the true link is much steeper than its base link. We saw it on one simulated table of 2,000 rows. 0.1.277 fits that table, and its probabilities are off by 0.044 (root mean square). A fixed link avoids the error, but fits such data less well: `link="probit"` was off by 0.128. It is repaired for the next version ([#4638](https://github.com/SauersML/gam/issues/4638)).
- A fit with a learned link can be refused when the best smoothing lies exactly where a monotonicity bound of the link starts to hold. We saw it on 1 of 29 tables, which 0.1.277 fits. A fixed link avoids it ([#2748](https://github.com/SauersML/gam/issues/2748)).
- A binomial fit with `link="sas"` is often refused, as in 0.1.277. With `y ~ s(x)` and 300 rows it was 8 of 10 simulated tables on the code from shortly before this release, and 7 of the same 10 in 0.1.277. A fixed link, such as `link="logit"`, avoids it.
- A fit with smooths or groups in `noise_formula` can be refused where 0.1.277 fits it. We saw it in one of 400 simulated tables of 200 rows. No way around it is known ([#4646](https://github.com/SauersML/gam/issues/4646)).
- A default survival fit in which every row enters after time 0 is still often refused on small tables. At the last count, before this release's survival repairs, 118 of 240 simulated tables with 12 to 900 rows were refused, against 239 in 0.1.277; with 900 rows it was 5 of 48 ([#4593](https://github.com/SauersML/gam/issues/4593)).
- A survival marginal-slope fit can be refused or run very long, also on ordinary data. On the code of the day before this release, of 11 simulated tables of 1,200 people 3 ended without a model, and one of 5,000 people did after 25 minutes ([#4644](https://github.com/SauersML/gam/issues/4644)). It also happens on one table with 195,780 rows and on one with 160 rows and two smooths.
- A smooth of a Poisson fit can still come without a p-value, less often than in 0.1.277. In 400 simulated tables of 150 rows it was 8 to 30 times, before 11 to 56. That count is from before the repair of the most frequent reason, `not_identified`, and has not been repeated. The row in `summary()` gives the reason. `compare_models` can still compare the models with and without the smooth ([#4645](https://github.com/SauersML/gam/issues/4645)).

Slow:

- A yes/no fit with `link(type=flexible(probit))`, two smooths and 20,000 rows takes 277 s instead of 48 s, with the same error (four threads, one run each). The size of each smooth is now checked by fitting the whole model again. With a size of your own, `s(x, k=10)` in both smooths, the fit takes 32 s instead of 38 s.
- With 50,000 rows, `s(x1, x2, x3)` takes 84 s instead of 4 s, and its error is 0.104 instead of 0.204. Four smooths of very skewed covariates take 39 s instead of 4 to 5 s, and their error is 0.308 instead of 0.512. With a size of your own, such as `s(x, k=30)`, the basis does not grow.
- `sphere(lat, lon)` with 3,000 rows takes longer: 217 s instead of 24 s for 12 simulated tables together. In one of them a strong signal was lost. With a size of your own, such as `sphere(lat, lon, k=50)`, no size is searched.
- Curves of many groups, `s(x) + fs(x, g)`, with about 50,000 rows: with 50 groups a fit took about 332 s instead of 38 s, with an error of 0.052 instead of 0.106 (four threads, two runs each, measured shortly before the release). With 5,000 rows it is faster than in 0.1.277: 11 to 13 s instead of 13 to 44 s (three tables) ([#4655](https://github.com/SauersML/gam/issues/4655)).
- Fits to normal data with several smooths and 100,000 rows take longer: with four smooths 5.7 s instead of 3.5 s. So do small fits without noise: a straight line with 4,000 rows takes 0.27 s instead of 0.13 s.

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

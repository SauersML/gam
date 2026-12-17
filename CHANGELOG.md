## Unreleased

- **Bounds and shapes hold in fits with a noise formula.** `linear(x, min=, max=)`, `nonnegative()`,
  `nonpositive()` and `s(x, shape=)` now work in location-scale fits of Gaussian, negative-binomial,
  gamma, beta and Tweedie responses, in the mean and in the noise formula. They used to be refused
  there, and before that ignored. `bounded()` and binomial fits with a noise formula still refuse
  them. In Rust, `ParameterBlockSpec` has a new field `linear_constraints`;
  `..ParameterBlockSpec::defaults()` fills it.

- **A smoothing search that starts over keeps the solution it had.** When such a search stalls
  because its evaluations depend on the ones before them, it starts every later evaluation from
  one fixed point. It then forgot the coefficients of the point it stood on, and where the fixed
  point leads to a worse solution, no step from there was accepted and the fit was refused. Both
  are tried now, and the better one counts.

- **One solver finds the coefficients of every model with several predictors.** Survival,
  marginal-slope, location-scale and multinomial models had two solvers, a joint one and one that
  went block by block, with about ten rules for giving up. There is one now. It ends at a
  certified optimum, or it says why it cannot reach one. Results that change:
  - Where the coefficients have several optima, the fit takes the lowest one before it evaluates
    the smoothing criterion there. A criterion that could not be evaluated used to hand the fit to
    a higher optimum. A search along a length scale checks its final point from every start.
  - A solve that leaves one basin for another is no longer taken for a stalled one. It was refused
    a few steps before the optimum (gam#4592).
  - Before the solver accepts an optimum, it looks once for a way down along negative curvature. A
    saddle point could pass where earlier steps had been cut short.
  - A smooth with several penalties may be smoothed further than before (gam#1561), and a search
    that starts at the smoothest fit can end there.
  - A fit at given smoothing strengths reports the complete criterion.
  - Models with `bounded()` coefficients, and location-scale models of the negative binomial, gamma,
    beta and Tweedie families, had told the solver that their curvature is constant, which it is
    not. They are now searched for several optima like the others.

- **A multi-block fit says when its outer curvature was not checked.** Some families return no
  second-order terms for a pair of length scales or warps that move two designs at once: survival
  location-scale models and flexible links among them. The missing terms used to count as zero. The
  outer Hessian is now marked incomplete, the certificate reports "curvature not checked" beside
  the gradient test, which is as strict as before, and the fit publishes no smoothing-corrected
  covariance and says why. The conditional covariance is unaffected.
  A survival marginal-slope fit with one slope per score lacked a term in the same way. It now
  chooses its smoothing on the gradient alone.
- **A default cyclic smooth, thin plate, Duchon smooth or sphere finds its size without a refit at each
  one.** Every larger size used to be a fit of its own, and the next one followed as long as the
  criterion gained anything at all. The sizes are now scored from the fit in hand, as those of
  B-splines were, and the model is refitted at the size that wins. A smooth whose ridge shapes the
  curve too, such as the harmonic sphere, is still refitted at each size.
- **A learned length scale can grow as long as the data want it.** The search for the length of a
  `matern()` smooth began at one of two short lengths and kept the limits that the smoothing
  strengths have there. At long lengths these limits are wrong, and the search stopped at them: on
  smooth surfaces with 400 rows it ended at a length near 3.5 where 8 to 32 is better. The limits now
  hold for every length that is searched, and the start is chosen among three lengths, the third one
  close to the limit of a long kernel (#2668).
- **A convex smooth with many functions is no longer refused at the start.** `s(x, k=40,
  shape=convex)` failed on 4 of 20 simulated samples of 400 rows with "EP stopped contracting after 3
  sweeps". The iteration behind the evidence of a constrained fit had tried a shortcut, found no way
  on from there and gave up. It now returns to where it was and goes on in smaller steps.
- **The p-values in a fit with `noise_formula` are read from the expected information.** The test of a
  smooth read the observed curvature of the mean and the noise together. Without its penalties that
  need not be a covariance, and such a row had no p-value (`indefinite_curvature`). The mean and the
  noise are now tested apart, as the test of a group had been. With a link wiggle nothing changes.
<!--
One line per change that a user can notice: what is different, not how it was done.
Put it under Changed, Added or Fixed. Commit messages hold the rest.
-->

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
| `survival_at_chunks`, `write_survival_at_csv` | `survival_at` returns an array |
| `failure_at(t)` | `1 - survival_at(t)` |
| `risk_score_at`, `concordance(horizon=...)` | `concordance(times, events, risk_score=...)` |
| `gam joint-events`, `fit_joint_event_model` | `gam fit-events --formula 1`, `fit_event_history` |
| `BSpline(periodic=...)`, `Duchon(periodic_per_axis=...)` | `BSpline(period=...)`, `Duchon(periods=...)` |
| `n_centers=`, `Sphere(kernel="harmonic")` | `centers=`, `Sphere(degree=...)` |
| `gamfit.basis` | `evaluate`, `jacobian` and `penalty` of each smooth in `gamfit.smooth` |
| `TopologyAutoSelector`, `stack_topologies` | `select_topology`, `compare_models` |
| `gamfit.geometry` | `gamfit.manifolds` |
| `spherical`, `clr`, `alr` as `response_geometry` | `sphere`, `simplex` |
| `RemlConvergenceError`, `PredictInputError` and other fine classes | `FormulaError`, `DataError`, `ConvergenceError`, `NotFittedError`, `InternalError`; `error.variant` names the cause |

These have no replacement: `survival_time_anchor=`, `fit(latents=..., penalties=...)`,
`gamfit.penalties`, `gamfit.kernels`, `gamfit.diagnostics`, `explain_error`,
`Model.used_device`, `period=` on `matern()` and `tps()`, and the smoothing-parameter
posterior diagnostic.

### Changed

- `x*g` and `g*h`: no level of a factor is a reference any more. The slopes of the levels are deviations from their average and share one penalty.
- `s(x, g, bs="re")` is `group(g)` plus random slopes `g:x`. With numbered groups the formula has to say `group(g)`.
- `pca()` takes its projections, `pca(x1, x2, basis=...)`, instead of a file of scores.
- A group that training never saw is predicted with the variance between groups, so its interval is wider.
- Bands are wider where the smoothing of a term is uncertain, above all where a curve was estimated as a straight line.
- With few events, `predict` returns the posterior mean it promises, and its predictions add up to the right number of events. In 69 simulated smooth fits with at most 5 events it was off from the exact posterior mean by more than 20% in 44 fits before and in 6 now; the median difference fell from 26% to 0.4%.
- The limits of that: predictions do not come closer to the true risk of a single person. With 1 to 5 events a single fit can still differ from the exact posterior mean by up to a factor of 4. At five expected events the 95% intervals cover the true risk in 90% of the rows, before in 93%.
- Transformation-normal models predict the posterior mean, and place their knots at quantiles of the response.
- A learned link never falls. It is fitted together with the coefficients.
- The smoothing of a binomial fit with a learned link is chosen by a corrected criterion, so these fits change.
- `summary()` has one p-value for each smooth, and it does not depend on how the other smooths were shrunk. Interactions have one, and so do smooths without a second penalty.
- Event-history fits take a third less time: 80 s instead of 120 s for 120 people with 704 events, on seven threads. The saved model is the same.
- A default smooth starts with a small basis and grows while the data ask for more. It now stops when everything still to be gained is too small to matter: about what a 1% larger error of the fit would be worth. In 5,400 simulated data sets with one smooth, this changed the error by at most 0.30% on average (standard error 0.10%) in any of 72 situations. In 20 simulated settings with several smooths it was 0.08% on average and 0.60% at worst.
- A surface `te(x, z)` is slightly less accurate than in 0.1.277: the error is about 2.5% larger with normal noise (standard error 0.6%) and 0.9% larger for a beta response (0.3%), in 150 simulated tables each.
- Marginal-slope fits for yes/no outcomes take about as long as in 0.1.277: 7 to 8 s instead of 6 for a plain fit with 6,000 rows, 182 to 184 s instead of 201 to 206 for 16,000 rows with 13 smoothing parameters. Small fits can take longer: 2.3 s instead of 1.7 with 768 rows. The search now looks for a better optimum far from its first solutions only once, from the best of its starts. Looking from every start gave a slightly lower criterion in 3 of 90 simulated tables, by 0.0064, 0.0014 and 0.0010; the error of the predicted risk differed by at most 0.0002 ([#4580](https://github.com/SauersML/gam/issues/4580)).
- 44 other survival, marginal-slope and transformation fits from our tests, all with inequality constraints, took less than half the time of 0.1.277 in total (one run each). Some small survival marginal-slope fits take about twice as long.
- Some fits take longer, because they used to stop short of their optimum. A simulated time-to-event fit of 2,000 people takes about 12 s instead of about 6.
- `compare_models` gives a tie to the model with fewer coefficients.
- Don't compare `reml_score` or `raw_reml_score` with values from 0.1.277: fit the models you want to compare with the same version. `reml_score` now charges the coefficients that no penalty shrinks, such as the intercept or `linear(x, double_penalty=false)`, once; they were charged twice. The size of a default smooth is chosen by this score, so it can change too. Both scores of a Gaussian fit are now in the units of the response. The difference in `reml_score` between two models no longer changes with the units of the response or of an unpenalized covariate. The difference in `raw_reml_score` still does if the models leave a different number of coefficients unpenalized.
- For a single-hazard survival fit, `raw_reml_score` in `model.summary()` is now the marginal likelihood criterion that the smoothing search minimizes. Until 0.1.277 it was the penalized negative log-likelihood, so values can't be compared across these versions. `reml_score` stays `None` for survival fits, and `reml_score_unavailable` gives the reason.
- Fits with a `shape=` or a bound have no `reml_score`.
- A survival fit without smoothing is refused when it ends at a point whose Hessian is not positive definite. A column that repeats another does not cause that.
- When a survival marginal-slope fit is refused because a limit without a time trend fits better, the message now says that the search found no optimum. It used to say that the data do not identify the time trend, which can be wrong.
- Smooths with `bs="cr"`, cyclic smooths and `mjs(x, multiscale=true)` have a corrected second penalty, so their fits change.
- `sample()` uses one sampler and draws 1000 per chain unless told otherwise.
- Settings that a fit would ignore are refused, in formulas, in `fit` and in `predict`.
- `predict` refuses a saved covariance that has a negative variance. It used to count as no uncertainty.
- `curvature` says `"undetermined"` instead of `"flat"` when its interval contains zero.
- Text columns of a Parquet file have the same level order as in a CSV file.
- Gaussian fits need less memory. With four smooths and 100,000 rows the peak fell from 1.05 to 0.60 GB, with 20 smooths and 10,000 rows from 0.62 to 0.43 GB. A fit with one smooth and a million rows takes about 4.6 s instead of 10, with the same prediction error (two runs each).
- `gpu="required"` without a CUDA device is refused at once. A GPU now computes single large matrix products and factorizations only, never a whole fit.
- Errors, warnings and the command-line help say what is wrong and what to do.
- The documentation is shorter, and each model family has an example script.

### Added

- Event histories take laboratory values and other measurements, with marks declared `measured`.
- Event-history forecasts are posterior means and come with a standard deviation. Saved models can be loaded from Python.
- `gam fit --response-geometry` fits a response on a manifold from the command line.
- `gam predict` predicts competing risks, and Python predicts latent survival models.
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
- `mjs()` of two or more variables stayed at its small starting size: 9 centers for 484 rows, now 16. A size set with `centers=` was not affected.
- `s(x, g, bs="sz")` depended on the names of the levels.
- `id_column=` changed the identifiers.
- A transformation-normal fit depended on the unit of the response.
- With `s(x, by=g)`, the curve of a level whose rows cover only part of `x` could run flat where the level has no rows. It now goes on along its slope there. `x + s(x)` with a gap in `x` had the same fault.

### Fixed: fits that were refused, predictions that took too long

- Predicting from the default survival model no longer takes minutes: 20 held-out people of a lung cancer table, on the default time grid, took about 40 minutes in 0.1.277 and take 0.7 s now (one run each).
- Additive models with many smooths, refused as "not stationary". A reported table with 921 rows is refused by 0.1.277 and now fits in 2.5 to 3.9 s.
- Of 1,206 simulated additive models, 0.1.277 refused 38 and had not finished one after 1,069 s; now all are fitted. The longest fit takes 6 s; the longest that 0.1.277 finished took 491 s.
- Negative-binomial smooths, refused with "did not certify a joint optimum". Of 300 simulated tables 0.1.277 refused 103 (89 of 150 with a surface `te(x, z)`, 14 of 150 with four smooths), now none is refused. Where both versions fit, the error is the same or slightly lower. `theta` is now estimated together with the smoothing, so its value can change.
- Many survival models with delayed entry. Of 90 simulated tables in which all rows but one enter late, 0.1.277 fitted 32; now more are fitted. Small ones are still often refused.
- Many survival marginal-slope models. The known problems name those that can still be refused.
- Logit, Poisson, Tweedie, gamma and expectile fits that failed late in the search although they had a solution.
- `y ~ x + s(z)` with `x` of size 1e8, such as a position in base pairs. The slope of a plain `x` or `linear(x)` beside a smooth is the same in units from 1 to 1e8.
- `y ~ 0 + year` for counts and yes/no data, `y ~ g*h` with an empty combination of levels, and `s(x, by=g)` with a level that has one row.
- Full-conformal sets of Poisson fits had no upper end.
- Column names with spaces or brackets in `y ~ .` and in the response.
- New rows without the response, and Parquet files with factors stored as numbers.

### Known problems

Wrong or misleading, without a warning:

- Default smooths of gamma, inverse Gaussian, Tweedie and log-link Gaussian fits can stay far too small, as in 0.1.277: ten waves in 400 rows come out as a flat line. Give the smooth a size, such as `s(x, k=30)`.
- Intervals of a model with a monotone smooth can be too narrow when another smooth comes out as a straight line, and where the true monotone curve has a corner. There they held the truth in 42 and 74% of cases, against 91 and 92% with a plain `s(z)` ([#4643](https://github.com/SauersML/gam/issues/4643)).
- The length scale that `matern()` learns can stop far too short, and the fit still counts as converged, as in 0.1.277. Give `length_scale` a value, such as `length_scale=0.5` ([#2668](https://github.com/SauersML/gam/issues/2668)).
- A transformation-normal model with `duchon(..., length_scale=auto, scale_dims=true)` can stop away from its optimum, as in 0.1.277. On our test table a fixed length scale gave a sound fit ([#4567](https://github.com/SauersML/gam/issues/4567)).
- Where a gamma response rises and falls again but is fitted as increasing, the 95% intervals hold the closest increasing curve in 63% of cases, against 69% in 0.1.277 ([#4642](https://github.com/SauersML/gam/issues/4642)).
- Interval-censored survival fits with very few events can report wrong effective degrees of freedom, as in 0.1.277: 1.84 instead of 2.15 with five events in 200 rows. The conditional AIC is then off by twice as much.
- On small data, a multinomial fit with integer sample weights can differ from the fit with repeated rows. With 150 rows, the largest gap in a predicted probability was below 0.02 in 9 of 10 simulated data sets and 0.15 in the worst ([#4639](https://github.com/SauersML/gam/issues/4639)).

Refused, or no answer:

- A binomial fit with a learned link can stop with the internal error "link-wiggle fit reached assembly without its joint [Mean, LinkWiggle] posterior covariance". We saw it with one `tps()` of 16 covariates on 4,800 rows, which 0.1.277 fits. A fixed link, such as `link="probit"`, avoids it ([#4638](https://github.com/SauersML/gam/issues/4638)).
- A fit with a learned link can be refused when the best smoothing lies exactly where a monotonicity bound of the link starts to hold. We saw it on 1 of 29 tables, which 0.1.277 fits. A fixed link avoids it ([#2748](https://github.com/SauersML/gam/issues/2748)).
- A fit with smooths or groups in `noise_formula` can be refused where 0.1.277 fits it. We saw it in one of 400 simulated tables of 200 rows. No way around it is known ([#4646](https://github.com/SauersML/gam/issues/4646)).
- A default survival fit in which every row enters after time 0 is still often refused on small tables. Of 240 simulated tables with 12 to 900 rows 118 are refused, before 239; with 900 rows it is 5 of 48 ([#4593](https://github.com/SauersML/gam/issues/4593)).
- A survival marginal-slope fit can be refused or run very long, also on ordinary data. On the code of the day before this release, of 11 simulated tables of 1,200 people 3 ended without a model, and one of 5,000 people did after 25 minutes ([#4644](https://github.com/SauersML/gam/issues/4644)). It also happens with few events ([#3209](https://github.com/SauersML/gam/issues/3209)), on one table with 195,780 rows and on one with 160 rows and two smooths.
- A smooth of a Poisson fit can come without a p-value, less often than in 0.1.277: in 400 simulated tables of 150 rows 8 to 30 times, before 11 to 56. The row in `summary()` gives the reason. `compare_models` can still compare the models with and without the smooth ([#4645](https://github.com/SauersML/gam/issues/4645)).

Slow:

- **A smooth beside a penalized slope gets the same basis in any unit of the slope's covariate.** On a
  covariate of size 1e8, such as a position in base pairs, the smooth's own penalties were taken for
  zero when the size of its basis was chosen. The size could be wrong, and the slope with it.
- **A latent survival fit whose events do not depend on time ends.** Its Weibull shape goes to 0,
  and the scale leaves the range of a double long before that. The latent models searched past that
  point, where every step is refused, and the fit was refused after many of them. They now search
  the range that the other survival models use, which ends where the scale can still be saved.

- **The check for level stretches of the criterion takes fewer trials.** Before a fit is certified,
  gam follows the criterion along every smoothing parameter that shows no minimum. It now reads from
  the terms each slope is the sum of how far no slope can show, and leaves out the way beyond a limit
  the parameter has practically reached. With an earlier form of this change a binary fit with two
  flexible blocks on 6,000 rows took 248 s instead of 1,284, with the same predictions (one run each).
- **A smooth keeps its straight line where its rows leave a gap.** In `s(x, by=g)`, a level whose rows
  cover only part of `x` lost the functions that none of its rows reach, and with them the straight
  line. Beyond its rows its curve then ran flat. In 12 simulated fits of a line that rises by 2, with
  noise 0.1 and one level seen only up to x = 0.4, the default smooth was off by 0.94 (root mean
  square) over the rest of the range, and is now off by 0.03. Where the level has rows the curves
  change little. `x + s(x)` with a gap in `x` had the same fault. A function is now left out only when
  neither the rows nor a penalty say anything about it.
- **Shaped smooths with many functions fit up to 14 times faster.** The averages over the
  coefficients that a shape allows are taken to a standard error of 0.003 of their spread, no longer
  0.001. A rising smooth with 101 functions and 400 rows takes 11 seconds instead of 150. In nearly
  all of 29 fits the ends of the 95 % band moved by less than 1 % of its width, in one by 1.7 %.
- **A smooth's basis no longer grows for a gain that cannot be seen.** A fit with default bases was
  fitted again with larger ones for any gain of evidence above the least its criterion resolves. The
  smooths of a fit may now give up log evidence of a hundredth of its degrees of freedom together:
  the fit's own error is about half a unit for each degree of freedom, and this is what 1 % more of
  that error is worth. A Gaussian fit with 20 smooths and 10,000 rows takes 8.1 seconds instead of
  21.0, a yes/no fit with four smooths 4.5 instead of 10.2, with the same error against the truth.
- **A penalized slope can be fitted in any unit of its covariate.** A fit took a column with a penalty
  of its own as it was given. `linear(x, min=...)` on a covariate of size 1e8, such as a position in
  base pairs, was refused, and so was a penalized slope beside a smooth on one of size 1e-8. The column
  and its penalty are now scaled for the solve, by a power of two.
- **A smooth beside a penalized slope gets the same basis in any unit of the slope's covariate.** On a
  covariate of size 1e8, such as a position in base pairs, the smooth's own penalties were taken for
  zero when the size of its basis was chosen, so the size could be wrong.
- **A Gaussian fit takes its coefficients from the rows and no longer from `X'WX + S`.** That matrix
  is rounded at its largest entry. Where a smooth's length scale grows beyond the range of the data,
  its functions become nearly equal, and what the data say about their differences fell below the
  rounding: the deviance came out wrong and jumped from one length scale to the next. The
  coefficients, the degrees of freedom and the residual sum of squares now come from a QR
  factorization of the rows. Designs that are stored sparse are solved as before.
- **The p-values in a fit with `noise_formula` are read from the expected information.** The test of a
  smooth read the observed curvature of the mean and the noise together. Without its penalties that
  need not be a covariance, and such a row had no p-value (`indefinite_curvature`). The mean and the
  noise are now tested apart, as the test of a group had been. With a link wiggle nothing changes.
- **The posterior of a constrained fit keeps its covariance.** The integration rule behind it takes
  the constraints one after another and used to subtract each from the covariance of the rest. With
  more constraints than free directions one of them can have next to no variance left, and the rule
  divided by it. In three interval-censored fits on 300 simulated rows the rule then worked with a
  covariance that was wrong by 0.1 to 9 variances. gam refused those fits; a smaller error of this kind
  would have gone unnoticed. The rule now turns the coordinates instead, which loses nothing.
- **A binomial fit with a learned link no longer runs into a place that is not there.** The search
  for the smoothing parameters of `link(type=flexible(...))` weighs how wide the likelihood is around
  the fitted coefficients, by its curvature at that one point. Part of that curvature comes from the
  link bending with the index. It can cancel the rest at the point though the likelihood is no
  wider, and the criterion then fell without limit. Such fits were refused, or certified on the way
  down (#2748). The criterion now leaves that part out. For given smoothing parameters the
  coefficients and their standard errors are the same; the smoothing parameters chosen, and so the
  fits with a learned link, change.
- **A survival fit with a strongly smoothed curve no longer stops short of its optimum.** The penalty
  of such a curve is a small sum of much larger terms, and adding them in plain precision gave the
  objective an error larger than the solver expects from rounding: 1e-5 in a fit to the `lung` data.
  The last step of the inner solve was then refused, and with it the fit (`LmStepSearchExhausted`).
  Whether that happened could depend on the processor. The penalty is now summed in twice the
  precision; no tolerance changes.

- **`summary()` works for every fit with a learned link.** Its corrected degrees of freedom need a
  likelihood curvature that is never negative. They took the full one, with the part that comes from
  the link's bending, and `summary()` stopped with "WPS PSD trace is negative beyond roundoff" where
  that part won. They now take the curvature the criterion reads. The corrected AIC of these fits
  changes; coefficients, standard errors and p-values do not.
- **Intervals of a constrained fit with a curved link no longer stop at some rows.** The posterior of
  such a row is a mixture of normals. Where the first of them had a weight that rounds to zero, the
  variance of the mean was divided by it, and the prediction ended with "the posterior variance of
  the mean at row … is not a number". Means were right, and no other interval changes beyond rounding.
- **Latent survival models no longer condition on surviving the first instant.** A row without
  delayed entry enters at time 0. The latent and latent-binary models read that as an entry at 1e-9
  and conditioned on surviving until then, which costs nothing at ordinary shapes but most of the
  likelihood where the fitted Weibull shape is small: at shape 0.012 four fifths of the hazard up to
  time 1 lies before 1e-9. Such a row is now followed from the start, in the fit, in predictions and
  in leave-one-out diagnostics, as in the other survival models. Latent fits with delayed entry in
  every row do not change.

- **A gamma fit that explains more scores better.** Gamma, inverse Gaussian and Tweedie fits, and
  Gaussian ones with another link than the identity, estimate their own noise, and the REML score left
  out how the noise changes the density. So the noisier of two fits had the better score. A default
  smooth stayed too small: ten waves in 400 gamma rows with 10 % noise came out as a straight line.
  The choice between topologies ranked its candidates by the same score. `compare_models` did not: it
  ranks by AIC. The score now holds the whole density. Scores of these families differ from those of
  earlier versions; the smoothing parameters of a model of given size do not.
- **A Gaussian fit takes its coefficients from the rows and no longer from `X'WX + S`.** That matrix
  is rounded at its largest entry. Where a smooth's length scale grows beyond the range of the data,
  its functions become nearly equal, and what the data say about their differences fell below the
  rounding: the deviance jumped from one length scale to the next, and the search ended as "not
  stationary". Of 16 simulated steps with 300 rows, `y ~ matern(x)` was refused for 7. The
  coefficients, the degrees of freedom and the residual sum of squares now come from a QR
  factorization of the rows. Designs that are stored sparse are solved as before.
- **The check for too small a basis runs on the final fit only** (gam#4595). It also ran on every
  size a growing smooth only tried, where nobody reads it. For yes/no and count fits it now works
  over pairs of rows where that takes less arithmetic than working over pairs of columns.
- **A prediction refuses a matrix that is no covariance.** A negative variance of a coefficient was set
  to zero before the matrix was checked, so a row along that coefficient was predicted without any
  uncertainty. The check now reads the matrix as it was saved.
- **A binomial fit with a log link searches its smoothing parameters along the right slope.** Its
  linear predictor cannot be positive. Where the criterion integrates over a skewed direction of the
  coefficients, the end of that range moves with the smoothing parameters, and its slope left that
  out: it was off by 4 % in a simulated fit with two smooths.
- **A fit is no longer refused by a decrease its criterion does not deliver.** At the end of the search
  gam asks how far the criterion could still fall by the quadratic model of its slope and curvature,
  and takes that step. Where the criterion did not fall along it, gam meant to go back to the test of
  the slope alone, but kept the bound of the model it had just set aside, which no such point can
  meet. Fits with many smooths, some of them close to their fully smoothed limit, were refused as
  "not stationary" with slopes around 1e-5. The test of the slope now decides, with its bound unchanged.

- **A measure-jet smooth of two or more variables keeps its default size.** A fit starts most smooths
  small and gives them more functions while the data ask for them. That needs every size to contain
  the one before, which no size of `mjs()` does, because it moves its centers to the middle of the
  rows nearest to them. So `mjs(x, z)` stayed at the small size: 9 centers for 484 rows, now 16. A
  size given with `centers=` was never affected.
- **`gam-geometry` no longer has a trust region.** Nothing in gam minimized over a manifold with it
  any more. `RiemannianTrustRegion`, `RiemannianObjective`, `TrustRegionTermination` and the
  methods of `RiemannianManifold` that served only them (`retract`, `retraction_is_second_order`,
  `riemannian_gradient`, `riemannian_hessian`) are gone. `opt::RiemannianTrustRegion` is the
  method itself and stays; steps along a geodesic are `exp_map`.

- **Leave-one-out diagnostics of a constrained fit use the posterior it reports.** The coefficients of
  such a fit are the mean of a normal truncated to its constraints, but a row was deleted from that
  mean with the curvature at the mode. Where a constraint binds this moved the mean across it: for 12
  rows and a location that must not be negative, the predictor without a row was off by 0.077 for a
  true change of at most 0.031, and is now within 0.006. Leverages and predictor variances of these
  fits are those of the truncated law; a constrained fit without posterior moments is refused.

- **`gam diagnose` weighs the rows of an expectile fit as the fit did.** The leverages and leave-one-out
  predictors left out the weight that depends on the side of the curve a row is on. At `tau = 0.9` the
  leverages of 40 rows summed to 4.17 for one coefficient, now 1; the predictor without a row was off
  by up to 0.247 for a true change of at most 0.155, now 0.006.

- **The band of a constrained fit uses the covariance the fit reports.** An expectile fit reports a
  sandwich covariance, and a marginal-slope fit adds the uncertainty of its estimated score. With a
  monotone or bounded term the standard errors held these and the credible band did not: it was built
  from the inverse Hessian. The band and the posterior mean now use both.

- **A constrained fit with a curved link averages over its own posterior.** The mean of a monotone or
  bounded fit under a log, logit or other curved link, its standard error and the band of a fresh
  response were taken over a normal with the posterior's mean and variance. They are now taken over
  the truncated posterior itself, as the credible band was. For a log-link coefficient with a standard
  normal posterior cut at zero the predicted mean is 2.774, where it was 2.664. Fits with an identity
  link do not change.

- **`gam diagnose` reads the right curvature under a link that is not canonical.** The leverage of a row
  of a probit, cloglog or gamma-log fit took the expected curvature of the row and the inverse of a
  Hessian made of observed ones, so the leverages did not add up to the effective degrees of freedom
  and the leave-one-out predictor was off. A single-index fit is now the one-coordinate case of the
  code the other models use. It no longer multiplies the design by a matrix with a column for every
  row, so its time grows with the number of rows and not with its square.
  Under a link such as `sas` a row can hold the fit's minimum together alone. The approximation then
  has no minimum without that row, and the diagnostics say so and name the row; they used to return
  the position of a saddle.

- **Predictions near the boundary of a link's domain are means again.** A binomial fit with the log
  link predicted probabilities above 1 (`eta = -0.1` with standard error 1 gave 1.49, now 0.34). With
  the `inverse` link a mean fell to 0 as `eta` approached 0, below its own interval, and its standard
  error dropped below the delta method's just before it became infinite. These means and those of
  `inverse-squared` now average over a posterior that stays inside the domain. Rows more than about
  six standard errors from the boundary keep their values to eight digits.

- **The published standard error of a mean is its posterior standard deviation in every model.**
  Bernoulli marginal-slope, binomial location-scale and dispersion location-scale models (gamma,
  negative binomial, beta and Tweedie) published the slope `|dμ/dη|·SE(η)`, which vanishes where the
  inverse link saturates, so their standard errors of the mean change. The band stays the image of
  the quantiles of `η`; it is not `mean ± z·SE`, and cannot leave the range of the mean.
  - A fit under inequality constraints reads its band from the truncated posterior in every class,
    and a band that cannot add the variance of an extrapolating term refuses it.
  - Rust: `predict_gam_posterior` and `with_posterior` with a `BandRequest` return one
    `PosteriorPrediction`. They replace `predict_gamwith_uncertainty`, `resolve_prediction_request`,
    `PredictableModel` and their option and result structs.

- **`gam predict` and `Model.predict` are one function** (`gam_predict::predict_table`), so they
  return the same columns in the same order. It predicts in parallel row chunks, and its memory beyond
  the table and the answer does not grow with the number of rows. What changes:
  - Transformation-normal and Bernoulli marginal-slope tables name their columns `linear_predictor`,
    `mean_plugin`, `mean`, `eta_std_error`, `std_error`, `mean_lower` and `mean_upper` in the CLI too.
    The CLI's own `eta`, `event_prob`, `failure_prob`, `survival_prob` and `risk_score` are gone.
    Latent binary tables follow the same schema, and survival tables lose `risk_score`, a copy of
    `eta`.
  - `gam predict` predicts competing-risks models, and Python predicts latent survival and latent
    binary models. Each front end refused what the other could do.
  - Survival surfaces reach Python as arrays. They went through a JSON text that was then parsed
    back, several times the memory of the surfaces, and a competing-risks prediction with an
    infinite cumulative hazard could not be read back at all.
  - Residual-cascade models predict from Python. The CLI writes their observation band, and that
    band reads the row's prior weight.
  - `gam predict --conformal` writes `conformal_lower_closed` and `conformal_upper_closed`, and no
    longer fails on a set that is unbounded or empty.

- **`Model.report(data=...)` writes the page `gam report MODEL DATA` writes.** Python left out the
  residuals, influence, calibration and smooth plots. Both call
  `gam_predict::model_report::saved_model_report`. Residuals are taken about the published posterior
  mean, and residual-cascade models get them too. `Model.sample` on a survival model reads the
  event column of its table, which was dropped before the sampler saw it.
  The "Smoothing Forensics" table is gone: its two paths were final values, its penalty split was
  blank, and its second EDF read the list of smoothing parameters by block number. The EDF table
  lists each block's smoothing parameters instead.

- **`gam predict --uncertainty` publishes a multinomial model's intervals.** It wrote standard errors
  alone, labelled them conditional on the smoothing parameters when they were not, and refused
  `--covariance-mode smoothing`. It now writes what `MultinomialModel.predict` returns, with
  `prob_lower_<class>`, `prob_upper_<class>` and `prob_decline`.

- **`gam generate` and `Model.sample_replicates` draw from every model with a response law.**
  Residual-cascade fits have a sampler now, and location-scale binomial fits of trial proportions
  draw proportions. A survival row's window is conditioned on its own entry time directly; it used to
  evaluate every row at every other row's entry time. Rust: `generative_spec_for_saved_model(model,
  table)` reads the offsets and weights itself.

- **A split-conformal band is centred on the point it is published with.** Under a curved link it was
  built around the plug-in mean while the table reported the posterior mean. Its scale now reads each
  row's prior weight, so a weighted model needs its weight column in the calibration rows and in the
  new ones. It also applies to residual-cascade models. A full-conformal set outside the
  training range is built on the same clipped covariates as its point.

- **Full-conformal sets of Poisson fits end, and binomial fits with several strengths certify.** A
  Poisson set was always `[0, inf)`: each candidate count re-selects the smoothing strengths, and
  nothing ordered the scores of counts fitted at different strengths. The strengths are now selected
  on the augmented counts capped at their second largest. That is symmetric in the rows, so coverage
  is untouched, and it stops moving once the candidate passes the largest labeled count, so the
  existing score tail ends the set. The criterion for several strengths carries its exact Hessian;
  without it the search could stop just short of its certificate and refuse the row. One strength is
  that criterion at `K = 1` and no longer has code of its own.

- **`select_topology` no longer smooths over the weight or offset column.** The formula it builds
  took every column except the response as a predictor, so `weights="w"` raced surfaces in
  `(x, w)`. The predictors are now the columns the fit does not otherwise read, the rule the
  automatic `.` term follows, and the default candidates take their dimension from the same count.
  Column names that are not identifiers are quoted, and the AUTO scan reads a quoted name as one
  covariate.

- **A calibration row with no predicted spread no longer refuses the whole conformal fold.** Its
  score `|y − μ| / s` overflows to infinity once the residual reaches 4, and an infinite score was
  an error. It now ranks last, which is what it means; the band is unbounded only when the
  conformal rank falls on such a row.

- **Competing-risks predictions integrate the posterior the fit reports** (gam#3575). A monotone
  baseline with a coefficient on its bound has a truncated posterior. Single-event prediction
  already integrated it; competing-risks prediction still shrank its nodes toward the bound, which
  put every node on the mode and reported a standard error near zero. Transformation and Weibull
  predictions of either kind now share one engine: `log H_k(t)` is linear in the coefficients, so
  a normal posterior gives closed forms for the survival, the event density, the hazard and the
  cumulative hazard, and a truncated one is integrated over feasible coefficient vectors to a
  certified accuracy. The time basis is evaluated once per time grid instead of once per row, time
  and node. The cumulative incidence is a Gauss-Legendre integral split at the baseline's knots,
  and it completes to one with the overall survival exactly.

- **A marginal-slope fit that withholds its covariance can be saved.** On data with tied scores the
  generated-regressor correction of a Bernoulli marginal-slope fit can be undefined, and the fit
  then publishes no covariance and says why. `gam fit` refused to write such a model when its
  penalized precision was kept on fewer coordinates than it has coefficients, although prediction
  lifts that precision. The model is now written and predicts its posterior mean; a standard error
  or an interval is refused with the fit's reason.

- **A constrained fit's smoothing-corrected covariance is truncated to its constraints once**
  (gam#3229). It was the average of the truncated laws at two smoothing strengths per direction, one
  standard deviation of `log λ` to each side, and its standard errors grew without limit where
  `log λ` is poorly determined. The correction is now added before the truncation, so a fit with a
  bound that is not active gives the standard errors of the fit without it.
  Beside an active bound the wider law keeps the slope its
  density has at the mode, so the centre moves with the width. The predictor, the summary and the
  survival location-scale response moments read the same law. Constrained custom-family fits with a design
  hyperparameter get a corrected covariance too. Their correction also reads the covariance before
  the truncation now; it read the truncated one. Saved models have to be fitted again.

  A projection's residual variance is floored at the rounding band of its two quadratic forms, not
  at `p·ε·max`. That floor had sent an exact half-normal law, whose lift rounded to `1 − ulp`,
  through the orthant cubature.

- **The standard fit was reviewed for wrong answers.** These results change:
  - *Shape constraints.* A constrained fit counts its degrees of freedom on the face where its
    constraints bind. `reml_score`, which compares models, is now `None` for
    every fit under inequality constraints, and the summary says why. Smoothing-corrected predictions
    beside a parametric covariate used the solver's internal columns, and an improper posterior
    could be certified as proper when the curvature was above about 1e6. A Gaussian response of
    size 1e-7 lost its shape, and one of size 1e9 was refused: the fit now runs in the response's
    own units.
    The posterior takes up the constraints that its own draws can reach. It chose them by their
    distance from the unconstrained estimate, which kept rows no draw comes near and could keep
    one of these in place of a binding one, with a posterior mean far outside the constraints.
    Constraints that meet in a corner all count. A surface that rises in both directions has more
    of them than coefficients, and those left over were ignored, so a fit against the trend of
    the data could report a mean outside them.
    A coefficient with a bound of its own never rounds past it, which refused predictions.
    Equal bounds, as in `linear(x, min=1, max=1)`, are refused in the formula: a coefficient of
    known value belongs in the offset.
    A penalized coefficient of a covariate in large units, such as a base-pair position, counted
    as lying on its bound at any distance below 1e-8, which could be several standard errors.
    Its degree of freedom was then missing.
  - *Corrected standard errors* no longer fade with the number of smooths. With 10 independent
    smooths each was 25% too small, with 20 smooths 38%.
  - *The residual standard deviation* of a Gaussian fit without standard errors is that of the
    same fit with them. It divided by the number of rows instead of the residual degrees of
    freedom.
  - *Posterior means* of wide linear predictors come from one error-controlled rule. A Cauchit
    slope was off by 8% to 68%. A link mixture with a logit part keeps its upper tail, and the
    beta-logistic mean is right when the link is close to probit.
  - *`reml_score`* is in the units of the response for every Gaussian fit, and the score that
    compares models charges the unpenalized directions once, so a difference between two models
    no longer changes with the units of the response or of a covariate.
  - *The corrected AIC* is there for a fit that pins a coefficient, such as a survival
    location-scale fit with a fixed log-scale constant. It was reported as unavailable.
  - *Stacking weights* no longer end in `NumericalFailure` next to their optimum.

- **A learned link may predict some rows with near certainty.** With a sinh-arcsinh,
  beta-logistic or blended link, a row whose predicted variance was below about 1e-81 made the
  search for the link's shape and the smoothing parameters end with "Outer Hessian contains
  non-finite entries". Such a row adds nothing to the fit and is now counted that way.

- **A negative-binomial fit estimates `theta` with the smoothing parameters, as one optimum of
  the LAML criterion** (#1448, #3349, #4560). `theta` was the maximum-likelihood value at the
  fitted mean, found in turns with the smoothing parameters, and the certificate for the pair
  could not be formed where the counts hardly inform a smoothing direction or a shape
  constraint binds. Of 30 `te(x, z, k=7)` fits on 300 simulated rows, 19 were refused after 200
  rounds. `ln theta` is now a coordinate of the outer search with exact first and second
  derivatives, under the same certificate as the smoothing parameters. **Behavior change:**
  `theta` is the LAML estimate, which charges for the degrees of freedom the mean uses, as
  mgcv's `nb()` does under REML. The likelihood-ratio test of a smooth scores the model without
  it at the same `theta`. The error `NegativeBinomialAlternationDidNotConverge` is gone.

- **Two fits of the same problem agree closely.** The search for the smoothing parameters stops
  once the criterion can fall by no more than `1/(2n)`, and two searches could stop at different
  points inside that. A row of weight 3 and three copies of it, or two starting points, gave
  predictions that differed in the fourth digit. A certified point now takes the Newton steps it
  still has, down to the rounding of the criterion. A resumed fit keeps the point it was given.

- **A survival marginal-slope fit on several scores needs less memory, and names a shape it does not
  follow** (gam#2949). The certificate that chooses the scores' law kept a covariance for every
  person, arm and fold; it now forms each when it reads it, and builds the folds in parallel. For
  50,000 people and 12 scores on seven threads that is about 265 MB instead of 1,870 MB at the peak
  and 24 s instead of 102 s, with the same laws. Where the third moment of a score still changes
  with the covariates after its mean and variance are taken out, the fit is recorded uncertified
  with that score's name, because no law of several scores follows a moving shape yet.
  The same holds where a score's mean or variance moves in a way the marginal formula's terms do
  not follow: every law compared misses it, so their comparison used to certify such a fit.

- **An event-history fit no longer diverges at a high Gauss-Hermite order** (gam#4594). The filter
  carries the latent density between nodes as a polynomial in its logarithm, whose error grows like
  `exp(x²/2)` towards the edge of the grid and is then exponentiated. At order 33 ordinary cohorts
  reached densities of 1e96. The log density relative to the stationary law is concave, which bounds
  the interpolant from both sides between and beyond the nodes, and the filter now holds it there.
  The order ladder no longer stops at a rounding bound that this makes obsolete: it stops where the
  next order does not fit in memory, and reports the rank's growth as unresolved.

- **An event-history fit takes a third less time.** The filter reads all grid points of a node in one
  batch, from one table of basis values, instead of building a table for each. A fit of 120 people
  with 704 events takes 80 s instead of 120 s on seven threads, and saves the same model to the byte.

- **An event-history model with two latent factors on one mark gets the right likelihood**
  (gam#4594). Such a mark pins the factors through their weighted sum only, so their joint law is
  a narrow ridge, and the filter's grid, laid along each factor by itself, stepped over it. The
  grid now follows the factors' joint covariance, at the same number of points.

- **Laboratory values and other measurements enter an event-history model** (gam#2961). Declare a
  mark `measured` and give its rows in the events table a `value`. Each reading is its formula's
  mean, plus the latent state that all marks share, plus Gaussian noise with a fitted standard
  deviation (`measurement_noise`). Readings then move the forecast risk of the diagnoses they go
  together with, through `gamfit.fit_event_history`, `forecast_history` and `gam fit-events` alike.

- **Event-history forecasts are posterior means.** `forecast`, `forecast_history`,
  `population_forecast` and `gam fit-events` returned the probability at the fitted coefficients.
  They now average it over the coefficients' posterior and return its standard deviation too
  (`survival_sd`, `expected_count_sd`). `baseline_rates` is the posterior mean of the rate. The
  window's mesh, its Gauss-Hermite rule and the number of draws are refined until each error is
  within 0.05 posterior standard deviations.

- **`gam joint-events`, `gamfit.fit_joint_event_model` and `gam_event_history::joint` are gone.** Call
  `gam fit-events --formula 1` or `gamfit.fit_event_history(subjects, events, marks=...)` instead,
  which fit the same constant rate per mark, also for a mark without any event. `gam fit-events
  --save-model` writes a model that `gam forecast-events` and `gamfit.load` read, and the covariate
  table is optional.

- **An event-history model fits a mark or a covariate level nobody had an event at.** Such a rate
  has no finite estimate, and the fit ran away or was refused. It now gets Jeffreys' prior, half an
  event, where the fit without it proves that it needs one. A rate with
  events of its own keeps its own estimate.

- **Event-history forecasts of rare marks were too high.** They averaged over a Gaussian posterior
  of the log-rates, whose mean rate is a factor `exp(1/(2y))` too high after `y` events: 65 % at one
  event, a tenth at five. The draws now follow the posterior's skewness, mark by mark, and the mean
  and the standard deviation of the rate are right to half a percent from one event on.

- **A saved event-history predictor can be loaded from Python** (gam#2966):
  `gamfit.load(path)` reads what `model.save(path)` wrote. In Rust the
  forecast functions are methods of `EventHistoryPredictor`. Files saved by earlier versions are
  refused.

- **An event-history rank step reads the finer order once.** Whether to add a latent factor used to
  be computed in full at two Gauss-Hermite orders, and again at every order above. It is now
  computed at the fit's order and checked against the next one at the loading where the decision
  turns. Each entry of `rank_path` carries one outcome, and `growth_unresolved` says which integral
  the step could not resolve.

- **A Gaussian fit with rows of weight zero is judged on the rows that count.** Two proofs about the
  ends of the smoothing range counted every row, while the criterion counts only those with a
  positive weight. A fit could be certified at no smoothing although the criterion falls away from
  there, and a good fit at full smoothing could be refused.

- **A learned link never falls, and it is fitted together with the coefficients** (gam#4630).
  `flexible(base)` used to hold the linear predictor fixed while it fitted the correction to the
  link, and then to start over with the new one until both settled. Often they did not, and the fit
  was refused. The straight part of the correction went into the coefficients, and what was left
  could slope down, so that a larger linear predictor gave a smaller probability. Now the correction
  has no straight part, its slope is bounded so that the link cannot fall, and one solve finds it
  with the coefficients. Coefficients, standard errors and probabilities of these fits change. In
  Python, `design_matrix(...).eta_gradient` is the derivative of the linear predictor in the
  coefficients. It is `.matrix` for every other fit; for these its mean columns carry the slope of the
  link. `coefficient_start`, `coefficient_stop` and `coefficient_slice` of that class are gone: they
  always covered all coefficients. Saved models have to be fitted again.

- **The learned link of a Gaussian or binomial location-scale fit has no corner any more** (gam#2921).
  The slope of its correction jumped at both ends of the range that the linear predictor covered in
  the first fit. The linear predictor moves during the search, and whenever a row crossed an end the
  smoothing criterion had a corner there. The correction now runs on smoothly past both ends and has
  at least degree 4, as in survival location-scale fits. Results of these fits change.

- **`compare_models` and `gam compare` give a tie to the smaller model.** A smooth that the data
  switch off leaves two models with the same fit. Their AICs then differed only by where the
  searches for the smoothing parameters had stopped, and that difference, often below 0.002, chose
  the winner. A gap of up to `2 / n`, which is as closely as the searches resolve an AIC, is now a
  tie: the model with fewer coefficients goes first, and `evidence_summary` says so. The result has
  a new field `aic_resolution` with that limit. In Rust, `ComparisonCandidate` has a new field
  `coefficients`.

- **`Model.predict` refuses an option that it would not use.** These were ignored without a word:
  `observation_interval=True` without `interval`; `observation_interval` for a survival model;
  `observation_interval` and `time_grid` with `interval="conformal"`; and `covariance_mode` with
  `training_data`, also as `gam predict --covariance-mode --training-data`. The observation band of
  a weighted model now needs the weight column in the new data; without the column every row used to
  count with weight one.

- **Every row of a summary table has the same keys.** `chi_sq`, `p_value`, `statistic`, `edf`,
  `enrichment_dim`, `enrichment_rank` and `hessian_psd` are `None` where the fit has no value; the
  key used to be missing.

- **`gam fit --response-geometry NAME --response-columns A,B,C` fits a response on a manifold**, as
  `gamfit.fit(..., response_geometry=...)` does. `gam predict` and `gam summary` read its models.
  In both, `label ~ .` takes every column but those of the response; it used to be refused. What
  such a fit changes in the request, a dropped constant column say, is now a warning and in the
  `notes` of the summary.

- **A surface fitted as a residual cascade can be printed.** Its `print(model)`, `repr(model)`,
  `Model.summary()` and `gam summary` failed with "model is missing canonical fit_result payload".
  Gaussian Duchon and Matérn surfaces are fitted that way when a dense design would be too large.
  The deviance in its report is now the residual sum of squares, without the penalty. A summary has
  `log_likelihood_unavailable`, the reason when there is no log-likelihood.

- **`Model.used_device` is gone.** It was `False` in every fit.

- **The exact curvature of the small-sample correction costs one pass over the rows per quadrature
  node.** It used to take one more pass per node for every pair of smoothing parameters, on a single
  thread. The rows are now split into fixed blocks over all threads and added up in a fixed order, so
  the numbers do not depend on the number of threads.

- **An estimated dispersion that jumps back and forth no longer ends the fit.** Gamma, Tweedie,
  Beta, negative-binomial and other fits with an estimated scale solve the mean and the scale in
  turns. When the scale jumped over its solution without coming closer, the fit was refused with
  "did not reach its converged-η fixed point". It is now searched for between the two sides. What
  is still refused says that the scale did not settle.

- **A fit is no longer certified on a level stretch of its criterion.** Far from its optimum a
  smoothing parameter's REML criterion levels off, and one e-fold then changes it by less than the
  certificate resolves, whether it rises or falls further along. A search that landed or started
  there was certified there. `y ~ s(x)` on 100,000 rows stopped 396 above the minimum, and
  `duchon(x, k=30)` and `duchon(x, centers=50)` lost the linear trend in 13 of 16 simulated data
  sets, and `y ~ x` lost a real slope in 8 of 30 simulated Poisson data sets. The
  certificate now follows the criterion both ways along every smoothing parameter whose
  slope and curvature show no minimum, all of them together, and a lower value starts the search
  again from there. A smoothing parameter whose optimum is infinite stays certified. Where the
  second search certifies nothing lower, the first point stays published and a warning says so.
  **Some fits take longer.** Four fits with a flexible link took 1.2 to 2.8 times as long with an
  earlier version of this change, because each step of their outer loop follows the criterion
  again; it found nothing lower there. A default basis is enlarged only from a fit whose
  certificate bounds its error, and more fits have that bound now: `y ~ s(x)` on 100,000 rows took
  4 and 45 s instead of 1 (one run each), with an RMSE of 0.013 and 0.009 instead of 0.073 and 0.071.
  A simulated time-to-event fit of 2,000 people takes about 12 s instead of about 6, because it used
  to stop short of its optimum. With 20,000 people it takes 351 s. An earlier version of this change
  took 20 and 543 s; the certificate now stops following the criterion as soon as a slope shows.

- **A fit whose smoothing search gets stuck says what stopped it.** When the criterion had no value
  at the points the search tried next, for example because the inner solve found no mode there, the
  error said only that the step size had reached its floor. It now also gives the number of refused
  trials since the last accepted step, and the reason for the last one. This holds for searches that
  use the exact Hessian; the gradient-only search reports as before.

- **Transformation-normal fits follow skewed and heavy-tailed responses more closely.** The knots of
  the response were evenly spaced, so a lognormal response had about three quarters of its rows
  below the first one. They now sit at quantiles. On 20 samples of 256 rows each, the summed squared
  error of the fitted scores fell from 86.6 to 62.2 for a lognormal response and from 98.7 to 67.6
  for a heavy-tailed one. For normal, uniform and two-peaked responses it changed by less than 2 %.
  Predictions tabulate the transformation in even steps between these knots, no longer over the whole
  range.

- **A smooth or a group effect whose smoothing parameter ran to its limit no longer gets the
  interval of a term that is known to be flat** (gam#4631). Where the data hardly support a bend, the
  best smoothing parameter is infinite and the curve is a straight line. The standard error then
  treated the line as certain. On simulated tables of 150 rows with a wavy truth, the 95 % band of
  such a curve held the truth in 32 % of cases with a Gaussian response and in 29 % with heavily
  censored Weibull times; where the smooth kept a bend it was 93 %. The covariance of a fit is now
  averaged over each smoothing parameter by an integral along one line, without a refit. Beforehand
  every number of degrees of freedom of the term is equally likely. The curve stays where it was, and
  its distance from the average counts as variance.
  With several smoothing parameters each is averaged with the others at their best values.
  An interval can also become narrower, where the chosen parameter smooths less than most of those
  the data allow, so a corrected standard error can lie below the conditional one. For a response
  that is not Gaussian the average rests on the quadratic approximation of the likelihood at the fit.
  The corrected AIC counts the first-order correction everywhere.

  This holds for models with one predictor and with several: location-scale, flexible-link,
  marginal-slope, multinomial and all survival models, and fits with `bounded()` coefficients.
  In a Gaussian location-scale fit with thirty weak groups the 95 % intervals held the truth in 88 %
  of cases before, and in 63 % where the group variance was estimated at zero. They now hold it in
  96 % and 94 %. With strong groups they stay at 91 %, where a fit with one predictor has 95 %: they
  are 9 % narrower there.

  **Not covered:** fits too large for a dense covariance keep the first-order correction, and so
  does what a fit learns besides its smoothing parameters, such as a length scale or the shape of
  a link. A smoothing parameter keeps it where the data say nothing about the coefficients that it
  restrains, or where the likelihood without its penalty has no maximum. So do the
  smoothing parameters of the coefficients under a constraint that posterior draws meet: a `shape=`, a
  `min=`, a `max=`, or the hazard of a survival model, which cannot be negative. The average is over
  fits without that constraint, and with it an interval could miss its own estimate. In a simulated
  fit with two competing risks 19 of 384 hazards lay above their own upper limit. The other terms of
  such a fit keep their average. The notes of the summary say which
  intervals have only the first-order correction, and for how many smoothing parameters. A fit whose
  average misses its precision is refused with the reason.

  What the 95 % band covers now, in simulations of 150 rows with Gaussian noise at three levels,
  each 1.4 times the one before:

  | Truth | before | now |
  |---|---|---|
  | a weak wave | 93, 82, 67 % | 94, 86, 79 % |
  | the same wave, fitted as a straight line (two noisier levels) | 26, 33 % | 55, 67 % |
  | a straight line | 96, 94, 92 % | 98, 97, 97 % |
  | no effect | 96, 96, 96 % | 99, 99, 99 % |
  | thirty weak groups of five rows (one level) | 89 % | 95 % |
  | such groups beside a slope (one level) | 87 % | 94 % |

  So for a weak wave in strong noise the 95 % band still covers about 80 %, and gam#4631 stays open.
  Averaged over curves as rough as the average itself expects them, the band covers 95 %; this wave is
  rare among those, and a better band for it needs another prior. Where there is nothing to find, the
  band is wider than it need be: with no effect at all it covers about 99 % instead of 96 %.

  Bands are wider than before in general. In 200 simulated tables each of a Gaussian, a binary and a
  count response with three smooths (200, 400 and 200 rows), the 95 % band covered, and was wider by:

  | Truth | Gaussian | binary | counts | wider by |
  |---|---|---|---|---|
  | the mean | 96.0 → 97.6 % | 95.2 → 96.7 % | 95.5 → 97.4 % | 9 to 10 % |
  | a clear wave | 96.6 → 97.3 % | 97.6 → 98.1 % | 96.8 → 97.2 % | 2 to 3 % |
  | a weak wave | 92.8 → 94.2 % | 90.4 → 92.6 % | 91.7 → 94.4 % | 8 to 10 % |
  | no effect | 98.5 → 99.7 % | 99.4 → 99.8 % | 99.0 → 99.7 % | 87 to 101 % |

  So the band of the mean and of a clear wave is a little too wide, that of a term without an effect
  about twice as wide as before, and that of a weak wave still a little short.

- **One smoothing-corrected covariance for constrained and free fits, truncated once to the
  constraints** (gam#3229). A constrained fit published the average of its truncated laws at two
  smoothing strengths per direction, one standard deviation of `log λ` to each side, and an
  unconstrained custom-family fit added the matching term `½ tr(V″ V_ρ)`. Both leave out the shift
  of the mean of `log λ` from its estimate, which is of the same order. The standard errors were
  too wide, and without limit where `log λ` is poorly determined. Of 594 simulated flexible-link
  fits of 500 rows, 237 had a corrected covariance, and in 30 of them a standard error was more than
  ten times the conditional one. Now 593 have one, and the largest standard error is 1.35 times the
  conditional one. At the same smoothing strengths, a bound that is not
  active no longer changes a standard error. Beside an active bound the wider law keeps the slope its
  density has at the mode, so the centre moves with the width. The predictor, the summary and the
  survival location-scale response moments read the same law. Constrained custom-family fits with a design
  hyperparameter get a corrected covariance too. Their correction also reads the covariance before
  the truncation now; it read the truncated one. Saved models have to be fitted again.

  A projection's residual variance is floored at the rounding band of its two quadratic forms, not
  at `p·ε·max`. That floor had sent an exact half-normal law, whose lift rounded to `1 − ulp`,
  through the orthant cubature.

  Without the average over the smoothing parameters described above, the narrower intervals cover
  less. On 200 simulated tables of thirty weak groups beside a bound that was not active, the 95 %
  intervals held the truth in 96.8 % of cases before and in 89.7 % with this change alone; those of
  the fit without the bound did in 89.9 %. The gap was in the tables whose group variance is
  estimated at zero, one in six, where they held it in 64 % of cases; in the others it was 95 %. The
  extra width had hidden it. With the average, on 120 new tables, they hold the truth in 93 % of
  cases where the slope is 12 standard errors above the bound, as before, and are 13 % narrower.
  Where posterior draws meet the bound, the groups are averaged in the same way. Without that they
  held the truth in 90 % of cases at 4 standard errors, in 84 % at 1, and in 89 % where the slope is
  below the bound; before this change it was 95, 92 and 93 %.

  An increasing smooth with flat stretches still covers too little (gam#4633): its 95 % band holds
  the truth in 81 % of cases, as before, where the smooth without the constraint is at 95 %. Of 400
  increasing smooths, 9 had no corrected interval before; now all have one.

- **One kernel for the exact tension and stiffness penalties of a Duchon smooth.** Smooths with a
  length scale use the exact integral where it exists. gam had several routes to it: per-axis
  metrics, smooths without a length scale and an operator form, none of which a fit could reach.
  They are gone, with `basis::closed_form_penalty`, `basis::ClosedFormPenaltyOperator` and the
  `closed_form_*` functions. Penalties agree with the old ones to rounding. The collocation
  designs that the exact integral replaces are no longer built.

- **The double penalty of a one-dimensional smooth is a penalty on the curve for every basis.** Its
  second part shrinks what the roughness leaves free, such as a straight line. For `bs="cr"`,
  cyclic smooths and P-splines of an order other than 2, it measured that part on the
  coefficients, so rescaling the basis functions changed the fit. It now uses the mean derivatives
  of the curve, as the default `s(x)` already did, and on a circle the constant and the first
  harmonic. Fits of these smooths change; those of the default `s(x)` do not.

- **A cyclic smooth fitted on more rows than fit in one in-memory matrix predicts the right curve.**
  Above the memory limit of the fitting machine the cyclic design was evaluated in chunks, with its
  columns in a different order from the in-memory design: rotated by the spline degree. New rows are
  few enough to be built in memory, so a prediction read the coefficients in the wrong order and
  returned the curve shifted around its period by three knot spacings (for the default cubic). Both
  now come from the same evaluator. **Refit any such model saved by an earlier version**: its
  coefficients are stored in the rotated order, and nothing in the saved file says so. Models whose
  cyclic design was built in memory are not affected.

- **`mjs(x, multiscale=true)` contains the straight lines, as `mjs(x)` does.** Its basis only
  approached them, so outside the data the curve went back towards the mean. Its second penalty,
  which should shrink the straight part alone, also shrank curves when the model had a linear `x`
  beside it. Fits with this option change.

- **The second penalty of a thin-plate smooth reports its strength in the right units.** Its
  scale left out the factor it had been divided by before the smooth was centered. A single fit
  does not change; a strength shared by several fits does.

- **One-dimensional splines are defined the same way at and beyond the ends of their knots.**
  Derivatives at an end are the one-sided derivative there, not the value at a
  neighbouring floating-point number. The value of a latent tensor basis on clamped knots continues
  linearly outside them, as its derivative already said. A knot vector whose domain has no width is
  refused with an error.

- **A by-factor smooth with a boundary anchor adds nothing for an unknown level.** Its fixed offset
  was still added to rows whose level the model had never seen, although the curve itself was zero
  there.

- **A fit no longer discards the point its first search reached** (gam#3400). A search that
  stopped because a trial step was refused gave up its result, and the second search started
  over. Where that found no optimum, the fit was refused, although the second search succeeds
  from the first one's result. It is now tried from there as well. Rounding could decide which
  happened: a binomial location-scale fit with a link wiggle failed for 12 of 61 changes in the
  last digit of its basis.

- **A default `s(x)` goes straight to the size its data ask for** (gam#4595). It used to double its
  knots level by level with a refit each time, and gave up at the first level that brought nothing,
  which could miss a fast wave altogether. Now every size is compared on the working data of the
  fit at hand, and the smooth is refitted at the smallest one with the best evidence.

- **A default smooth keeps growing when a smoothing parameter ends at its limit** (gam#3993). Such
  a fit recorded no error for its criterion, so it was never compared with a larger basis and
  stayed at its first, coarse one. `te(x, z)` on data of `x * sin(z)` could miss most of the
  surface, and one row far from all others could leave a whole curve nearly straight.

- **A yes/no fit no longer stops at a row whose fitted probability is nearly zero.** With `link=log`
  a row at a linear predictor of -326 has a probability of 1e-142, and its derivatives were formed
  through the cube of its inverse variance, which overflows. The beta-logistic and sinh-arcsinh
  links divided by a tail probability that was rounded to zero. Both now work far out in the tails.

- **One routine now evaluates every spline of one covariate.** A knot repeated at the right end of
  the data gave zeros there. A covariate with a single value is now refused.

- **Models with several predictors are checked for redundant columns once, by one rule.** A fit
  ran up to four checks, each with its own idea of rank, and one of them refused models whose
  columns were only correlated. Now the rows and the penalties decide together. A column that
  others reproduce yields to them, and the log names it. A fit is refused only where two blocks
  with an equal claim share a direction, or where one block repeats itself. A column that the rows
  tell apart in their last digits only, such as the cube of a calendar year beside the year and its
  square, yields with a warning to centre or rescale the covariate. In the Rust crates,
  `gam_identifiability::families`, `gam_identifiability::precondition`, `FamilyChannelHessian`,
  `AliasedPair`, `JointRankCertificate` and `MapUniquenessError` are gone.

- **A default `te(x, z)` is refitted with a larger basis only when the fit in hand gives a reason.** A
  surface whose first basis was already large enough used to be fitted up to four more times, each
  time with more columns, and then kept its first fit. A larger basis is now tried only when the
  residuals follow the columns it would add, at a p-value below 0.3. Whether it is kept is decided by
  the refit's criterion, as before. A `te(x, z)` can therefore end with another basis than before.

- **One strong penalty no longer takes other terms out of a Gaussian fit.** With two equal columns in
  the model the solver decides which directions the data and the penalties determine. It did so on
  the scale of the largest penalty, so with penalties of very different size it could drop
  coefficients that the data determine well. It now decides on each column's own scale.

- **The summary of a survival location-scale fit gives p-values for its smooth terms** (gam#3568).
  They were missing before. A coefficient that the fit holds at a bound now counts as fixed in the
  test. Where the curvature at the fit does not allow a test, the row says so and has no p-value: 17
  of 80 simulated fits without an effect.

- **A survival location-scale fit can search the length scale of a spatial term** (gam#3201). Its
  criterion now has the exact derivatives of the designs that move with the length scale.

- **Each family has one name.** `bernoulli` is `binomial`, `survival` is `royston-parmar`, `softmax`
  and `categorical` are `multinomial`, and a link goes in parentheses or in `link=`: `gamma(log)`, no longer `gamma-log`.
  Nor does a link take a family's name (`--link binomial-probit`). The error names the accepted form.

- **The benchmark runner reads every timing record of a length-scale search.** Single-block searches wrote
  the trial's coordinates in front of the elapsed time, where the runner's pattern did not allow
  them, so it dropped those records. Both searches now write one record format, and one summary.

- **The gradient of the smoothing criterion no longer counts a penalized direction once too often.**
  With several penalties on the same coefficients, one form of the gradient used the assembled sum
  of the penalties. Beside a large smoothing parameter that sum loses weak directions, and each one
  lost put 1/2 on the gradient. The check meant to catch this allowed for more the worse the sum
  was. In `te(x, z)` on 3,000 rows the gradient read 0.500 where the criterion was flat, and the
  search kept stepping there.

- **`GAMRegressor` and `GAMClassifier` take every argument of `gamfit.fit`, in `options`.** It replaces
  `config`, which refused `link`, `noise_formula`, `firth` and every other setting that has a keyword
  in `gamfit.fit`, and the estimators had no such keyword. Write `options={"link": "probit"}`.

- **Errors, warnings and the command-line help say what is wrong and what to do.** They name the
  column, the row or the option at fault. A missing column gives the same message from the data
  file and from the formula, and a fit that finds no optimum comes with advice. `gam fit` says at
  once when the data file and the formula are swapped or when the folder given in `--out` does not
  exist; the missing folder used to show only after the fit. Code that compares message texts has to
  change. In Rust, `WorkflowError::FormulaDsl` has no `context` field any more.

- **Two parts of the Rust crates that no fit called are gone**: the mixed-precision device solve
  `gam_gpu::solver::cholesky_solve_only_gpu`, and `gam_linalg::gaussian_weighted_ridge_backward`.

- **`gpu="required"` without a CUDA device is refused at once, with one message.** The refusal used
  to depend on which solver a fit reached, and an exact spline fit ran on the CPU.

- **`s(x, double_penalty=False)` with a Gaussian response is fitted like every other smooth**
  (gam#2627). It used to go to a separate exact spline scan with a knot at every row, at every size.
  The scan was slow (a median of 24 s at 200 rows), ignored `k=`, `knots=` and `domain=`, and was
  less accurate: at 10,000 rows with noise its squared error on a curve of five periods was 1.6 to
  2.2 times that of the ordinary fit. Such fits now also have coefficients, `design_matrix()`,
  `smooth_significance()` and a corrected AIC. Very wiggly curves in very large data lose accuracy
  for now: with 25 periods in a million rows (one data set) the ordinary basis stops at 102 columns,
  and its squared error is 2.4 times the scan's. A model saved from a scan must be refitted.
  `gam_solve::spline_scan`,
  `FitResult::SplineScan` and `fit_spline_scan_from_formula` are gone from the Rust crates.

- **Predictions of a marginal-slope model with a score warp or a link deviation are much faster.**
  The saved deviation block was checked again for every evaluated value, which took 94 % of the
  time. It is now checked once, when the model is loaded. A table of up to 4,096 rows was also
  predicted on one core and now uses all of them. No predicted value changes.

- **A fit searched from several starts publishes the same result on every run.** Which searches
  were released early depended on which finished first, and so could the published fit. The runs
  are now read in the order of their starts, and a confirmed optimum is replaced only by a value
  below it by more than the certificate's tolerance. A warm start from other data is searched last.

- **A binary marginal-slope fit says when it drops a requested deviation block.** A score warp or
  link deviation that the other terms already reproduce is left out of the fit. Since the fit moved
  into the library nothing reported that, so the fitted model was smaller than the requested one
  without a word. The fit's advisories now name the block and the reason, in the program's output,
  in the saved model and in its summary.

- **Left-truncated competing-risks fits choose their start per cause** (gam#4589). They had kept one
  start for all causes, where the marginal likelihood can have no value, and were then refused.

- **Survival marginal-slope fits are refused less often.** The check for a model that is "not
  identified" now reads the fitted model only. It also refused smoothing parameters that the search
  only passed through, most often its first point. And a fresh fit starts its coefficients at a
  log-normal fit without covariates; the old start ignored that events need a rising time trend. Of
  40 simulated fits with two event types and 300 or 3,000 people, 2 were accepted before, 12 with
  the first change and 17 with both. Of the other 23, 10 find no optimum of the coefficients, 7 take
  over five minutes, and 6 end at a point that is no valid fit.

- **The smoothing-parameter posterior diagnostic is gone** (#938). It drew smoothing parameters
  around the fitted ones, graded the plug-in intervals from the weights of those draws, and could go on
  to quadrature or NUTS over the smoothing parameters. It cost at least 2155 refits, ran only when a Rust
  caller cleared `skip_rho_posterior_inference`, and no command, summary or Python call showed its
  result. The uncertainty of the smoothing parameters is still in the smoothing-corrected covariance
  that `summary()`, `predict()` and `sample()` use. Gone from Rust: `inference::rho_posterior`,
  `gam_problem::rho_posterior`, the option, the two `FitArtifacts` fields, and
  `psis::{shape_standard_error, reliable_sample_size}`. `WeightTailShape` lives in `gam_solve::psis`.
  With it go the `general-mcmc` dependency and 498 of the 931 packages in the lock file. Models saved
  before this version must be refitted.

- **A debiased functional's standard error is that of the debiased estimate.** `debiased_functional`
  centred its 95% interval on the penalty-debiased estimate but took its width from the plug-in
  estimate, which leaves out the noise the correction adds. For a 20-column cubic B-spline fit of a
  sine at one point (n=150, noise sd 0.5, λ fixed at 1) the reported standard error was 0.109 against
  a true 0.121, and the interval covered 92.0%. The uncertainty of an estimated λ is still not in it.
  The low-level `gamfit._rust.debiased_functional` and `gamfit._rust.skovgaard_r_star`, which nothing
  in the package called, are gone, with the Skovgaard module behind the second.

- **Posterior draws of a survival fit describe the fitted model.** `sample()` on a Royston-Parmar or
  Weibull fit rebuilt a different likelihood from the one fitted: it dropped the prior weights and
  the offset column, left the time basis uncentred, added a Weibull fit's saved baseline to the
  coefficients that already carry it, and let time coefficients go negative, where the cumulative
  hazard decreases. The draws now come from the fitted posterior inside the fitted cone, by
  reflective Hamiltonian Monte Carlo (`method == "hmc"`). A survival fit saves its weight column.
  Competing-risks fits, which `sample()` refused, and marginal-slope fits draw their Laplace
  posterior.

- **`sample()` draws 1000 per chain unless told otherwise.** The default grew with the number of
  coefficients, to 10,000 draws per chain from ten coefficients up, on the reasoning that
  autocorrelation grows with dimension. The draws are nearly independent at any dimension, and `ess`
  reports what they are worth. `samples=` and `--samples` still set the count.

- **One sampler draws every GLM posterior.** NUTS, the Pólya-Gamma Gibbs samplers and the CUDA
  Pólya-Gamma path are gone. `sample()` runs Hamiltonian Monte Carlo split around the fit's
  Laplace approximation and corrected by a Metropolis test. On simulated fits with 500 to 20,000
  rows it gave 10 to 18 times the effective draws per second of NUTS (Poisson) and 2.5 to 50 times
  those of Pólya-Gamma Gibbs (logit). Every family and link the solver fits is now sampled exactly:
  beta regression drew from its Laplace approximation, and Student-t, inverse-Gaussian and the
  learnable binomial links were refused. `method` is `"hmc"` where it was `"nuts"`, `"polya-gamma"`
  or `"polya-gamma-jeffreys"`, and draws for a given seed change.

- **The prediction interval of a binomial row hardly slows down with the number of trials.** The
  band for a new row's observed proportion walked every count from zero to the number of trials, so
  its cost grew with the trials without limit. Above 2048 trials the tails now come from a short
  sum, 2.4 to 400 times faster at 65,536 trials. The edges are the same. The Tweedie band sums over
  the square root of the expected number of jumps where it summed over all of them. A
  negative-binomial band is right at counts of a million and more, where its distribution function
  was off by a percent near the median, and at dispersions of 1e14 and more, where rounding cut the
  band short (68 to 82 for 81 to 120 at a mean of 100 and a dispersion of 1e15).

- **Simultaneous bands keep the spread of a contrast that cancels.** With fewer curve points than
  coefficients the band was read off `C V C'`. Where the coefficients share a large variance that the
  contrast removes, rounding made that matrix indefinite and the call failed. It now reads a factor
  of `V`.

- **`sample()` refuses a direction the fit does not determine.** For a fit that stores no covariance
  and whose penalized Hessian is singular to rounding, the Laplace draws were exactly zero along
  that direction. Burn-in that would outgrow memory now ends with the effective sample size reached.

- **A 2-D or 3-D Duchon or Matérn smooth of very many rows is fitted with one exact sparse
  Cholesky factor.** This is the residual cascade, which takes over from the dense kernel for
  Gaussian responses past a certain number of rows. It had three solvers. What changes:
  - All these fits move at rounding level.
  - Many rows at few places are fitted. Rows with equal coordinates are merged, with their
    scatter kept in the residual. 700,000 rows at 30 places were refused before as not positive
    semidefinite. The rows must lie at no fewer than two more places than there are coordinates.
  - A response far from zero gets the right smoothing parameter. The residual it is chosen from
    was 2 % off at a mean of a million noise standard deviations.
  - A coordinate with a long tail or one far outlier can be refused where it was fitted. The fit
    stops when the ranges of the coordinates differ by more than a factor of 1,000, and asks
    you to rescale them. It used to compare their standard deviations.
  - A saved cascade has a new form. Models saved before have to be fitted again.
  - `gam fit` no longer prints `rel_resid`, and the Rust fit has no `certificate` field.

- **Rust code that nothing in this repository used is gone:** the arrow-Schur solver, the
  randomized eigensolver, the SO(n) maps, the constant-curvature Dirichlet penalties, the dictionary,
  ANOVA-atom, gated and interchange decoder modules, the Gaussian activation kernels, the
  constrained partition function, the structure search with its residual factor and its evidence for
  gates, the predictive race between topologies with its certificates, and the metric per row. The
  Apple-GPU matrix products and the GPU version of the sphere kernel are gone too; the CPU computes
  both.

- **A control group whose memory files cannot be read sets no limit.** gam took it for a group
  without free memory and refused every large allocation, also on machines with plenty of it. The
  limits of the other groups and the memory of the machine still hold.

- **P-IRLS runs on the CPU only; the CUDA version is deleted.** Its loop worked on a design held as
  one dense matrix, and formula fits keep theirs as an operator or a sparse matrix: in 14 binomial
  and Poisson fits with Duchon, tensor, P-spline, group and linear terms at 20,000 and 100,000 rows,
  none of the 490 inner solves had a dense design. A Gaussian fit had no such condition. On a machine
  with a GPU it took its coefficients from one factorization on the device and skipped the CPU's
  solve with all that it checks and corrects, so the two kinds of machine could give different
  answers. That comes from reading the code; it was not run on a GPU. Single dense products and
  factorizations still go to the device when that is faster. `gam_solve::gpu`,
  `gpu_kernels::pirls_row` and `gam_gpu::cuda_selected` are gone from the Rust crates.

- **Every fit gets the `gpu` setting it asks for.** The first fit of a process used to fix the setting
  for all later ones: after an ordinary fit, `gpu="required"` or `gpu="off"` was ignored without a
  word. Fits that run at the same time in one process still share the setting of the latest.

- **A Matérn smooth keeps its penalties at a very short length scale** (gam#979). Where the nearest
  centers are more than about 190 decay lengths apart, the penalty on the slope lost its
  normalization and was practically absent, and twice as far out it came back at once: the criterion
  of a search went up by 0.083 in one step of 0.0004 in the log length scale. The third-derivative
  penalty (ν of 5/2 and more) was dropped or refused there, and the derivatives of both were wrong
  or zero. The operators of these two are now formed without the decay to the nearest center,
  which all their entries share and which the normalization takes out anyway, so they hold at every
  length scale. Ordinary fits do not change.

- **A search for a Matérn length scale no longer stops at "Indefinite penalty matrix".** The
  third-derivative penalty (ν of 5/2 and more) was a sum of closed-form products, transformed
  afterwards. At a long length scale almost all of it cancels, and at a very short one its products
  are too small for double precision. What was left was judged indefinite by its rounding, or could
  pass with that rounding in it. It is now built from the operator itself, like the penalties on the
  value, the slope and the curvature.

- **A low-rank Duchon smooth treats its variables alike when its centres form a grid.** On a grid
  the kernel has repeated eigenvalues, and the search for the leading ones started from one vector,
  which can miss one function of a repeated pair. With `rank=10` on a 6 x 6 grid, exchanging the two
  variables changed the functions the smooth can represent. All leading functions are kept now.
  Fits on scattered centres move by at most 3.1e-10.

- **`matern(x1, x2)` fits many rows in half the time.** A Gaussian fit of the default size on 16
  threads went from 90 to 46 seconds at 100,000 rows (one run each), and from 13.4 and 13.5 to
  7.3 and 7.8 seconds at 20,000. The search for the length scale no longer rebuilds the design to
  differentiate it, and the design's rows are factored in parallel. Matérn and thin-plate kernels
  are now evaluated exactly in place of a fitted radial profile. The predictions moved by at most
  2.5e-8.

- **`gamfit` describes a fit and carries arrays; the engine does the rest** (gam#2899). The
  Python layer no longer has formulas, defaults or checks of its own, and what was there in two
  versions is there once. This breaks code that used the parts below.
  - **Smooths.** `smooths={"x": BSpline(knots=10)}` now writes the options of the formula's term, so
    it means what the formula means. Settings left at `None` keep the term's defaults, and an
    option in both places is refused. `by=`, `shape=` and `double_penalty=` are only in the
    formula. `BSpline(period=, origin=)` replaces `periodic=`, `PeriodicSplineCurve` and the
    knot grid of a closed spline; `Sphere(degree=)` replaces `kernel="harmonic"`; `centers=` takes
    a number or an array, so `n_centers=` is gone; `Duchon(periods=, power=)` replaces
    `periodic_per_axis=`. `Categorical`, `Matern(aniso_log_scales=)` and the lazy options of `Pca`
    are gone; `factor(g)`, `scale_dimensions=True` and `pca(..., lazy_path=)` are the ways to
    have them.
  - **Bases.** Every smooth has `evaluate`, `jacobian`, `hessian` and `penalty()`, on NumPy, torch
    and JAX arrays, and both libraries can differentiate them. They replace `gamfit.basis`.
    Knots, centers and the origin of a circle must be given: only a fit places them on data.
  - **Topology.** `select_topology(data, formula, candidates)` fills a term `s(..., bs=auto)`.
    Candidates are `"euclidean"`, `"circle"`, `"sphere"`, `"torus"` and `"cylinder"`, or a mapping
    from names to those or to smooths. The constructors in `gamfit.topology` and
    `TopologyAutoSelector` are gone. The result holds `ranked` models, `winner` and `failures`.
    Candidates rank on `Summary.reml_score`, the one score that compares models with different
    unpenalized directions. The default was the raw criterion, which does not. `score=` and
    `score_scale=` are gone, and so are `warnings` and what a `RankedTopology` repeated from its
    model's summary.
    `stack_topologies` is gone: it scored held-out rows of every family as Gaussian, with a
    standard deviation read back from the prediction band. `compare_models` ranks fitted models by
    their corrected AIC.
  - **REML on arrays.** `gamfit.reml` has one function per problem, on anything that NumPy reads as
    numbers. The `state` of a fit gives its gradient: `fit["state"].backward(grad_fitted=...)`. The
    `*_backward`, `*_positions` and `*_latent` functions are gone.
  - **Fit options with two spellings.** `link="flexible(probit)"` replaces `flexible_link=True`, and
    `family="transformation-normal"` replaces `transformation_normal=True` and the command line's
    `--transformation-normal`. `survival_time_anchor=` is gone: the likelihood and the data choose
    the anchor of a survival fit.
  - **Response geometry.** `predict(include_tangent=)` is gone; predictions are points of the space.
    Fixed: a fit ignored fourteen options that it cannot use, such as `negative_binomial_theta`; it
    refuses all of them now.
  - **Diagnostics.** `diagnose` and `plot` take no `y=`: they read the response of the model. For a
    binomial model of proportions `diagnose` reported classification scores, with every response
    above one half as a positive case; it reports the regression scores now. A binomial response of
    labels, such as `"yes"` and `"no"`, was refused although the fit reads it; it is scored now.
    `plot_terms` without matplotlib names the extra to install, as `plot` does.
  - **Tables without names.** Every model reads an array or a list of rows by what it was fitted
    from: such a table gives `x0`, `x1`, …, and a named one gives its predictors in their order.
    The names `x0`, `x1`, … won before whenever a named table had columns called so, and columns
    were swapped without a word.
  - **Refused now.** `debiased_functional("point", x1=row)` was evaluated at `x1`; `labels` of a
    `SharedPrecisionGroup` for a model that is not there were ignored; `term_blocks` gave a
    transformation-normal model the ranges of a model with one coefficient per basis function; and
    `compare_models` took such a model for a Gaussian one and ranked the two together.
  - **Survival curves.** `survival_at`, `hazard_at` and `cumulative_hazard_at` give arrays. Their
    `*_at_chunks` iterators and `write_survival_at_csv` read curves that the prediction already
    held in memory, and are gone. `concordance(horizon=)` and `risk_score_at` are gone too:
    `concordance(times, events, risk_score=pred.cumulative_hazard_at(t))` does the same.
  - **Score recipes.** `transformation_normal_stage1=` takes a `CtnStage1` or a fitted model, and no
    mapping. `folds` and `seed` were ignored beside `fold_column`; the pair is refused now.
  - **Manifolds.** `gamfit.geometry` is gone; `gamfit.manifolds` has every manifold once, with
    `Product(...)` for products and cylinders. All of them have `distance`, and torch and JAX can
    differentiate `exp` on `Poincare` too. `Poincare.project` is gone. `Poincare.distance` and
    `log` lost digits for near points, half of them at a distance of 1e-8; they keep all now.
  - **Families.** The model of a categorical response has the one name `"multinomial"`. The
    spellings `"softmax"`, `"categorical"`, `"categorical-logit"` and `"multinomial-logit"` are gone.
  - **Latent coordinates.** `fit(latents=, penalties=)`, `LatentCoord`, `gamfit.penalties` and
    `gamfit.reml.gaussian_reml_optimize_latent` are gone. The criterion of such a fit has no
    minimum: every row has a point of its own, so the points can follow the response until the
    residual, and with it the estimated scale, is zero. With 60 rows of `tanh(t)` plus noise and
    the true precision of the prior, the criterion with the prior is 21 at the true points and
    −745 next to the response. A search that stopped somewhere on the way returned that place as
    the fit.
  - **Errors.** There is one class per category that the engine and the CLI's exit codes know:
    `FormulaError` (with `ColumnNotFoundError`), `DataError` (with `SchemaMismatchError`),
    `ConvergenceError`, `NotFittedError` and `InternalError`. Thirty finer classes are gone, such as
    `RemlConvergenceError` and `PredictInputError`: `error.variant` names the engine error, also
    those that had no class of their own, and `error.category` the kind of a failed fit. The
    attributes `error_category`, `causes` and `fields` are gone; what `fields` held is in plain
    attributes. `explain_error` is gone, since the messages say more than it did. A check in the
    Python layer raises the same classes.
  - **Summaries.** `Summary.edf_rank_bound` is gone: it listed the engine's internal states. A smooth
    whose effective degrees of freedom could not be bounded says so in its row of `smooth_terms`.
  - Fixed: `validate_formula` refused the `.` term and `family="multinomial"` or described
    another model than the fit's for them and for `family="expectile"`, counted rows of weight
    zero, and called every refusal an error in the formula. It builds the request of the fit
    now and raises the fit's errors. `n_columns` is gone: it was `len(columns)`.
  - Fixed: `y ~ .` refused a table with a column such as `flipper (mm)`, and a response such as
    `` `body mass` `` worked in no fit with `.`, `noise_formula`, `slope_formula` or `ctn_stage1`,
    nor as `GAMRegressor().fit(df, "body mass")`. Names are quoted now wherever the library
    writes a formula.
  - Fixed: the `family_name` of a Weibull, location-scale, marginal-slope, latent or
    competing-risks survival model was "Royston Parmar", and that of a transformation-normal
    model "Gaussian Identity". They have names of their own, the same before the fit and after it.
  - Fixed: `predict`, `check`, `sample_replicates` and the other methods on new rows refused a
    row whose response is missing, though they do not read it. `gam predict` never did.
  - Fixed: `id_column=` turned identifiers into text, an integer 101 into "101.0", so predictions
    could not be joined to the table, and integers above 2^53 changed. They come back as they are.
  - Fixed: `sample` could not draw from a survival model, since it lost the event column.
  - Fixed: `check` refused a missing label of a `group(g)`, which `predict` takes. It lists what
    `predict` refuses in each column now. `SchemaIssue.kind` says `missing_level`, `unseen_level`
    or `schema_mismatch` where it said `schema_error`; `SchemaCheck.from_dict` is gone.
  - Fixed: only `predict` reported new rows without a needed column as a `SchemaMismatchError`;
    conformal prediction, `sample`, `sample_replicates`, `residuals` and `design_matrix` called it an
    error in the formula.
  - Fixed: `curvature` and `debiased_functional` read the columns of the training data by position, so a table with the columns in another order than in
    the fit gave wrong results without a word. They go by name now. A point or an average of
    `debiased_functional` left out the model's offset. An input that its target does not use, such
    as `weights=` for a point, is refused.
  - **Responses on a manifold.** The names are `sphere`, `simplex`, `spd`, `grassmann(k=)`,
    `stiefel(k=)`, `poincare` and `constant_curvature(curvature=)`; `spherical`, `clr` and `alr` are gone, and
    so are `response_coordinates=` and `response_reference=`, which let the answer depend on an
    arbitrary choice of reference part. `fisher_rao_w=` takes matrices; a number per row is
    `weights=`. The summary has `penalties` and `sigma2` in place of `shared_fit`, and
    `gamfit.response_geometry` keeps `clr` and the two means, and has `estimate_curvature`.
  - `gamfit.kernels`, the Sinkhorn barycenter, is gone: nothing in gam uses one.
  - **One way for each thing.** `fit`, `predict` and every other method that takes rows take a
    NumPy array, so `fit_array`, `predict_array` and `design_matrix_array` are gone. A method other
    than `predict` used to name the columns of an array `x0, x1, ...` also for a model of a named
    table. `gamfit.compare_models` has the evidence ratio of each model, so `evidence_ratio_vs` is
    gone; `Model.plot` and `PosteriorSamples.plot_trace` are what `gamfit.plot` called. Class
    probabilities get an interval with `interval=0.95`, as other predictions do, in place of
    `interval="confidence", level=0.95`. `Diagnostics` has no `from_predictions`, `to_dict`,
    `interval_lower` and `interval_upper`: the bounds are columns of `predicted`.
  - `curvature` is in the Rust library now (`gam::inference::term_reports`). It has the verdict `"undetermined"` when the interval contains zero. It said `"flat"`,
    also for an interval too wide to tell anything.
  - Posterior draws have `exact` only, no `is_exact`, and no `family_kind`.
  - Coefficients have names: `Intercept`, `x`, `g[a]`, `s(x)[0]`. The coefficients of `summary()`
    carry them, posterior draws use them in place of `beta_0`, `beta_1`, and so does `gam sample`.
  - `Model.term_blocks` gave the terms of a survival model the first coefficients of the fit,
    which belong to its time basis, and left out the slope formula of a marginal-slope model.
    Each block has a `predictor` now, and the intercept is called `Intercept`, as in the summary.
  - `Summary` has its fields as attributes only: `summary["deviance"]`, `get`, `to_dict` and
    `extras` are gone, and `dataclasses.asdict(summary)` gives a dict. `gam summary --json`
    writes every field, `null` or an empty list where it left the field out before, and the
    covariance as a list of rows in `covariance`, not in `covariance_n` and `covariance_flat`.
  - `difference_smooth` returns a table of the kind the model was fitted on, or of any
    `return_type` that `predict` knows. It gave pandas for all of them but `"list"`, which is gone.
  - `competing_risks_cif` takes a mapping from names to predictions only; the sequence with
    `endpoint_names=` is gone.
  - `summary()` of posterior draws is a `pandas.DataFrame` with the mean, the standard deviation
    and the interval of each coefficient. Everything else that it held is on the draws.
  - A multinomial model draws new classes with `sample_replicates`, as other models draw new
    responses; it was `posterior_predict`. Its `predict(..., interval=)` says in `declined` why
    a row has no interval, which was only NaN before, and names its covariance in
    `covariance_source`. `n_iter_` is gone; the summary has the number.
  - Multinomial models are saved in the same document as every other model, and files from
    before have to be fitted again. `gam fit` writes them so that a save that fails keeps the
    old file. The other commands of `gam` read which kind a saved model is from the start of
    the file, where they used to parse the whole model once before they loaded it.
  - A fitted model holds its saved bytes once, not twice. `compare_models` takes models only;
    `gamfit.loads` opens bytes. `build_info()` has no `supported_model_classes`, a list that
    lacked classes, and no `crate`, `engine_crate`, `python_module` and `abi3`.
  - `gamfit.inference` keeps `cross_fit_shared_precision_groups`, which takes its groups as
    `SharedPrecisionGroup` objects only. `glm_full_conformal`
    took a design matrix, a penalty and a linear predictor by hand. A model has all of them:
    `predict(..., interval="conformal", training_data=...)`.
  - `gamfit.diagnostics` is gone. It examined fits of latent-factor decoders, which are not in this
    package any more.
  - `FormulaValidation` has plain fields. `SurvivalPrediction` has `columns` and
    `survival_interval_at`, and no `failure_at`: that is `1 - survival_at(...)`.
  - Fixed in fits with a response on a manifold: the residual variance and the degrees of freedom
    counted the columns of the response instead of the directions it can move in, so `sigma2` was
    too small by a third for directions in space; covariance matrices were compared entry by entry,
    so a change of units changed the model; predictions of a `poincare` response stopped at a
    distance of 12.2 from the base point without a word; and responses without noise could end in
    "Cholesky factorization failed". `reml_score` counts the weights and `fisher_rao_w` as the
    likelihood does.
  - Fixed on the way: `Matern(centers=...)` in a fit pinned `nu` and `length_scale` at defaults of
    the Python class; the settings of a smooth with a factor `by=` reached only its first level;
    `te(z, x)` got the settings of its margins in the order of the table; `smooths=` was
    refused with a `noise_formula` unless both formulas had the term; a race ignored `period` in
    its term and took 2π for a torus or a cylinder; and `Duchon.evaluate` had another coefficient
    order than its own penalty.

- **The curvature of a response space is estimated by a function, and rightly.**
  `response_geometry="constant_curvature"` estimated it inside the fit and read the curve that
  the responses follow as noise: in 60 simulated fits each, true curvatures of -2, 0 and 2.5 all
  gave a median estimate near -20, no 95% interval held the truth, and flatness was always
  rejected. With `y ~ 1` too, a positive curvature came out far too low for responses that spread
  over much of the sphere: 1.06 for 2.5, held by 1 interval of 20. A fit now asks for the
  curvature, as in `constant_curvature(curvature=-1)`; before, a given one was silently replaced
  by the estimate. `gamfit.response_geometry.estimate_curvature` estimates it from responses that
  scatter around one point. It has no upper bound on the curvature, integrates the unknown center
  out of the likelihood, counts `weights`, and refuses responses that reach around the sphere or
  to the end of hyperbolic space.
  In 20 simulated settings of 4,000 samples each (20 to 240 responses in 1 to 3 dimensions,
  curvatures -2, 0 and 2.5) the 95% interval held the truth in 93.9% to 98.9% of the samples that
  it answered. The lowest is 20 responses at 2.5. The highest is 20 widely spread responses at -2,
  where it refused 2,282 of the 4,000; it refused 537 and 316 in two other settings at -2, and at
  most 171 in the rest.

- **A Gaussian fit's coefficients stay right when the smoothing is very heavy.** A direct solve
  of the penalized least-squares system loses digits of the data's part once a smoothing
  parameter is large. The coefficients then missed the minimum, and the criterion that chooses
  the smoothing was too high: by 0.12 at `ln lambda = 40` and by 0.22 at 41 on a straight line
  with 100,000 rows, where it has to be right to 5e-6. The solution is now refined with the
  factorization it came from until what is left is below rounding. Where one solve was enough,
  the coefficients don't change. A solve on a GPU is not refined yet.

- **A measure-jet smooth starts from the right range** (gam#4586). The range screen's derivative was
  wrong wherever its basis drops or damps a direction: -335 where the slope is 1.75. The screen also
  threw away the lowest range it had visited when no search could certify it. On five test curves
  the fitted range moved by at most 2% on four, and from 1.59 to 2.73 on the fifth; the error
  changed by at most 0.2%, and fell from 0.0120 to 0.0109. The fits of four more tests stopped with
  an error and now finish. The damping floor of a short range is set by the number of centers and
  can be about 20 times higher than before, so such a fit can change more; none of the five curves
  has a short range.
  Some of these fits are refused now although they finished before. Of 75 fits of `s(x, bs=mjs)` on
  25 data sets, 14 stop with an error because the search ends at a point that is not an optimum.
  Before, 12 stopped, 8 of them with a rank error that no longer occurs.

- **A Duchon smooth with a half-integer power works in an odd number of dimensions**, for example
  `duchon(x, y, z, power=0.5)`. Its kernel is `r² log r` there, and gam left out the logarithm:
  what remained was a multiple of `r²`, about 10¹⁴ times too large, which the smooth's side
  conditions remove, so its curved part was rounding error. Affected are smooths without a length
  scale in `d` = 3, 5, 7, … dimensions with `power` = 0.5, 1.5, … below `d/2`. The default power,
  whole powers and even dimensions do not change.

- **A latent-coordinate Duchon smooth follows the gradient of its own kernel in an even number of
  dimensions.** The default power is fractional there (one half in two dimensions), and the
  derivative with respect to the latent coordinates rounded the kernel's order down to an integer.
  In two dimensions the design used `r³` while its gradient was that of `r² log r`.

- **A periodic one-dimensional Duchon smooth predicts with the kernel it was fitted with.**
  `duchon(x, periodic=true)` fits with the periodic spline kernel of the requested order (2 by
  default), but the fitted model recorded order 1, so every prediction evaluated a different
  kernel under the fitted coefficients. The wrong curve still wrapped at the seam, which is all
  the existing tests checked. Models saved before this fix must be refitted.

- **A search with smoothing parameters at their lower bound keeps its best point.** With two or
  more of them held there, each accepted step lowered the criterion but was not recorded, so a
  search that had to stop resumed from its start. A Gaussian fit with four penalties went back to
  a criterion of -12888.11 after it had reached -13001.93, twice, and was refused. Such steps now
  follow the same rule as all others.

- **A K >= 2 survival marginal-slope fit keeps the law its own conditional evidence chose,
  and the saved model carries the map that law was read on** (gam#2949).
  With several scores the anchor reads the drive `rᵀz`, whose law is the joint latent law,
  so the one-score moving-law certificate could not score the arms and the fit threw the
  whole decision away: every column was forced back to the closed form and the primary
  recorded `gaussian-uncertified`, naming the moving score. An anchor reads the scores only
  through the drive, so each joint law is one law of the drive per row, and the one-score
  rule applies to it unchanged. The converged fit now certifies its arm, for the whole score
  vector, against the closed form on the scores as given, the closed form on the calibrated
  scores and the finite joint law of the calibrated scores, and re-solves where another arm is
  preferred. No arm follows a joint law whose shape moves with the covariates.
  Carrying the arm means carrying its map: `SurvivalJointLatentLaw` gains one
  `Option<LatentZConditionalCalibration>` per coordinate (`#[serde(default)]`, so every law
  written before this reads back as "no coordinate was calibrated"), prediction applies each
  coordinate's map before the law's unit map, and the single-surface payload field stays
  empty so no coordinate is mapped twice. The two save refusals move with it: a calibrated
  coordinate whose map the law does NOT carry is still refused at the point of loss, and so
  is a scalar map beside the law's.
  **Behavior change:** a K >= 2 fit whose score's conditional law moves in mean or variance
  now anchors on that law instead of the closed form. Its label is `estimated-moving-law`
  with a certificate, not `gaussian-uncertified`. It saves where the finite joint law is
  chosen; a closed form over several scores is still refused at save time.

- **`s(time, subject, bs="re")` with numbered subjects is refused unless the formula names the
  group.** Where both columns are numbers, the first one was taken for the group, so the term fitted a
  line in `subject` for every time, without a word. `group(subject)` in the formula now says which one
  it is, in either order. Without it, write the levels as text.

- **Intervals of constrained fits with an estimated scale use Student's t**, as those of free fits
  do. They used the normal quantile, so any bound, even one far out of reach, made the interval of
  the mean narrower: by 12 % on ten residual degrees of freedom and by 1 % on 135.

- **`precision_hyperpriors` no longer changes which model is fitted.** A prior on any term made the
  fit skip the search for the length scales of its spatial smooths and for the curvature of `curv()`,
  and fit a `bounded()` coefficient without its bounds. With a flexible link the prior itself was
  ignored. Length scales are now searched as in every other fit. `bounded()`, a flexible link and a
  `curv()` that estimates its geometry are refused together with a prior.

- **`bounded()` works in a model without an intercept.** Such a fit centred its columns although
  nothing took up their means, and then took the means out of the first coefficient:
  `y ~ 0 + z + bounded(x, min=0, max=2)` had a wrong slope of `z`.

- **An array is read in the order of the training table also when the columns there are named
  `x0`, `x1`, ….** `Model.predict` read an array without names as `x0`, `x1`, … whenever these
  names covered the predictors. A model of a table with the columns `x1, x0, y` got the two
  swapped, and one of `x1, y` took the second column of an array for `x1`, both without a word.
  A list of rows is now bound in the same way as an array.

- **`s(x, g, bs="sz")` beside a linear `x` no longer depends on the names of the levels.** The
  penalty on the straight part of such a smooth also shrank the curves of all levels but the one
  whose name sorts first. In one Poisson data set renaming the levels moved a prediction by 0.8
  standard deviations of the response.

- **A default tensor smooth can grow along one covariate only.** `te(x, z)` used to double the knots
  of all covariates at once, which multiplies its coefficients by four each time. Where that is
  better, each covariate is now also refined alone, and this smaller basis is taken unless the
  larger one is worth its extra coefficients.

- **A population effect beside random curves has the right standard error.** In
  `y ~ x + s(x, g, bs="re")` and `y ~ s(x) + fs(x, g)` the average of the groups' lines or curves
  was moved into `x` or `s(x)`, and with `by=arm` into the effect of the arm. Their standard errors,
  bands and p-values then left out how much the groups differ, and the errors were less than half as
  wide as they should be on data like the sleep study.

- **`y ~ 0 + year` fits for counts and for yes/no data.** Without an intercept, the first covariate
  of a model started with the coefficient that is meant for one. With values as far from zero as a
  year, the first linear predictor was in the thousands and the fit was refused.

- **`s(x, by=g)` fits when a level of `g` has a single row**, or all its rows at one `x`. Such a level
  has its mean and no curve. The whole model was refused, with "the balanced metric on the kept span
  has eigenvalue 0".

- **`pca()` takes its projections, `pca(x1, x2, basis=[[0.6, 0], [0.8, 1]])`.** It took a file with
  one row of scores for each row of the fit, and never read its variables. A prediction for as many
  new rows returned the values of the training rows, and any other number of rows was refused. The
  projections are now part of the model, and new rows are projected.
  **Breaking:** `lazy_path=`, `chunk_size=` and `k=` of `pca()` are gone, and so are `lazy_path` and
  `chunk_size` of `gamfit.smooth.Pca`.

- **The effects of an interaction share one ridge, and no level of a factor is a reference.** In
  `y ~ x*g` every level of `g` but the first had a slope with its own smoothing parameter, measured
  from the slope of the first level, so the fit depended on how the levels were named. The slopes are
  now deviations from their average, which is `x`, and one ridge finds out how much they differ. The
  cells of `g*h` are treated in the same way, and `x:g:h` leaves to `x`, `x:g` and `x:h` what those
  describe if they are in the model. In a simulation of both fits outside gam (32 settings with 2 to
  30 levels, 400 data sets each, n = 300) the error of the fitted mean fell in 24 settings, by up to
  19%, and rose in 8. It rose most, by 5% to 15%, where one level out of 3 or 10 was the only one with
  another slope. 95% intervals covered 90.5% to 95.2%, before 84.8% to 94.7%.
  In `x*g` the slopes are measured from the mean of `x`. The effects of `g` are the differences
  there, and the fit no longer changes when `x` is shifted, as a year is when it is counted from 2000.
  With the slopes measured from zero, such a shift raised the error of the fitted mean by 21% to 121%
  where the slopes differ, and hid real effects of `g` where they don't (simulated outside gam, 6
  settings, 200 data sets each).
  `s(x, by=g) + x` leaves the slopes of its curves to the same `g:x`, formerly `level_slopes(x,g)`.
  An interaction is now one row of `summary().smooth_terms`. Its p-value asks whether the levels
  differ, and that of `x` whether their average slope is zero.
  **Breaking:** `linear(x:g, double_penalty=false)` is refused when `g` is a factor.

- **`s(x, g, bs="re")` is `group(g)` and random slopes `g:x`.** Each has its own ridge, summary row and
  p-value. With `group(g)` in the formula as well, as the docs advised, the random intercept was in the
  model twice and its two ridges could not be told apart. It is now there once. The slopes are measured
  from the mean of `x` instead of the middle of its range.
  With numbered groups, `s(time, subject, bs="re")` took `time` for the group and fitted a line in
  `subject` for every time, without a word. Where both columns are numbers, `group(subject)` in the
  formula now says which one is the group, and without it the term is refused.
  **Breaking:** `by=` is refused with `bs="re"`.

- **`y ~ g*h` fits when a combination of levels has no rows.** Such a combination, or a control group
  with dose 0 in `y ~ g + dose:g`, got a column of zeros, and the whole fit was refused for it. It now
  gets no coefficient, and a warning names it.

- **The basis check of a `by=` smooth looks at the curve that is fitted.** It looked for structure in
  the covariate alone, so the misfit of one level of `s(x, by=g)` was reported for every level, and
  what `s(x, by=z)` lacked was hardly seen where `z` varies around zero.
  **Breaking:** `Model.basis_check(data)` is removed. It refitted the model to return the rows of
  `summary().basis_checks`.

- **A `by=` smooth sizes its own basis.** The default basis of `s(x, by=g)` and `s(x, by=z)` was fixed
  at about a dozen functions, while `s(x)` grew its basis for as long as the larger one fitted
  better. A `by=` smooth now grows too. Each level of a factor gets the size its own rows ask for,
  and all levels are refitted at once, so a factor with many levels costs one more fit, not one for
  each level.

- **An anchored end replaces the intercept only where it sets the level.** `s(x, by=z,
  bc_left=anchored)` with a numeric `z` lost the model's intercept, although `f(x)*z` is zero at
  `z = 0`. With a factor `g` the formula got the main effect of `g` as well, which moved every curve
  off its pinned end; write `+ g` to have it.

- **The p-value of a smooth no longer depends on how the other smooths were shrunk, and there is
  one of them.** The score test fitted the other terms with their estimated smoothing parameters.
  When two covariates are correlated, REML sometimes gives a real neighbour's effect to the null
  term and shrinks the neighbour away, and the test then rejected with certainty: at latent
  correlation 0.9 a simulated Gaussian null was rejected 13% of the time at the 5% level. The
  other terms are now projected out unpenalized; only a true random effect (`group(g)`, `fs()`,
  `bs="re"`) keeps its fitted prior. The statistic is now the likelihood ratio of the term's score
  averaged over the size of its effect, which also finds effects wigglier than a trend. In a row
  of `smooth_terms`, `chi_sq` is now the squared length of the whitened score and `ref_df` the
  number of coefficients the test can see.
  **Breaking:** `Model.smooth_significance(data)`, `gamfit.inference.lawley_bartlett_factor` and `lawley_bartlett_factor_estimated_lambda` are removed. Use `summary().smooth_terms`. The
  likelihood-ratio refit answered the same question a second time, with four p-values per term, and
  took minutes on a model with a tensor smooth (gam#4563).

- **A covariate that is constant within few groups is tested on the groups, not on the rows.** Beside
  `group(g)`, the slope or curve of such a covariate took the fitted variance between the groups as
  known. By calculation, that rejects 8% of true nulls at the 5% level with ten balanced groups.
  The test now counts how precisely the fit knows that variance; for a slope in a balanced design it
  is the `t` test of the group means. Nothing is corrected where the variance between groups is
  fitted at zero, nor in a model with a second formula, such as a location-scale model.

- **A smooth without its second penalty has a p-value.** `s(x, double_penalty=false)` and a thin plate
  smooth with one penalty had none in the summary (`unpenalized_direction`, which is gone). The
  straight line that no penalty shrinks is now tested with the rest of the curve.

- **Random effects, linear slopes and smooths share one test.** `group(g)` rows and ridged slopes had
  their own copy of the variance-component test, recorded at fit time. They now use the smooths'
  test: a balanced factor still gets the one-way ANOVA `F` test and a slope its partial `t`. A group
  nested in another random effect now gets a p-value, as do groups in binomial, dispersion and
  survival location-scale models. The reasons `random_effect_*` and `linear_term_test_not_recorded`
  are gone.

- **A smooth beside a shape-constrained one is tested from the data.** The test read its score off
  `H·β̂`, which is not `XᵀWz` when a constraint moves `β̂`, and could refuse with
  `residual_df_unavailable`. The fit now records `XᵀWz` itself.

- **The p-values and basis checks of a Firth fit are about the data.** Their score also held the
  derivative of the Jeffreys prior, which moves the estimate but is no evidence for a term.

- **A smooth in a survival model is tested from the data too.** The baseline of a transformation or
  location-scale survival model is constrained to be monotone, so the same `H·β̂` was wrong there.

- **A marginal-slope fit no longer fails when a basis column is zero on every row.** It stopped with
  "the score or its meat is not finite".

- **A `curv()` smooth has one penalty in a survival marginal-slope model too.** These fits gave it a
  second one that does not see the curvature. Their results change; how much was not measured.

- **p-values of expectile fits use the right variance.** The weights of an expectile fit are its loss's
  asymmetry, and the smooth test took them for inverse variances. At `tau = 0.9` that understates
  the score's variance by a third, so a true null was rejected about twice as often as it should be.
  The test now takes the variance from the rows' squared scores, and ridged slopes and `group(g)`
  rows, which had no p-value there, get one. A smooth's p-value in the tails is still too small:
  `docs/pvalues.md` gives the sizes.

- **A shaped smooth is the smooth without `shape=`, held to its shape.** A smooth with one shape was
  built in coefficients of its own. It now has the basis and penalties of `s(x)`, as a list of
  shapes and `te()` already had.
  **Breaking:** each shape has one name. `increasing`, `mono_inc`, `mpi`, `cvx` and the like are
  refused with the name to use. An empty entry in the list of any option, as in
  `domain=[0,,1]`, is refused instead of dropped.

- **`s(x) + x:z` keeps the straight line in `x`.** The smooth gave it up as if the formula had an `x`
  term, and no term had it; `s(x) + z:x` was right. A smooth leaves to the linear terms exactly the
  products of its own variables that they carry, and the note about it names them.

- **Smooths wrap where the formula says.** `duchon(x, periodic=true, period=2*pi)` wrapped at the
  observed range and ignored the period, and `te(x, z, bs='cyclic')` left both margins open unless
  it was written `bs=c('cyclic', 'cyclic')`. Both now wrap.
  **Breaking:** `period=` and `periodic=` are refused on `matern()`, `thinplate()` and `duchon()` of
  several variables. The first two added copies of the centers one period away, each with its own
  coefficient, so the ends of the period did not meet. The third fits a sum of one-variable functions
  and no interaction. Use `cyclic(x, period=...)` or `te(x, z, period=[...])`.

- **Breaking: one spelling for each smooth option.** A period is `period=`, `origin=` and, for an axis
  whose length comes from the data, `periodic=`; the condition at an end of a spline is `bc=`,
  `bc_left=`, `bc_right=` with `anchor=`, `anchor_left=`, `anchor_right=`. The other spellings
  (`periods`, `origins`, `cyclic`, `boundary`, `start_bc`, `nullspace_order`, `p`, `l`, ...) are
  refused with the name to use. `period_start=a, period_end=b` is now `period=b-a, origin=a`; `side=`
  is `bc_left=` or `bc_right=`; `units=radians` is `radians=true`; `k_x=5, k_z=8` is `k=[5, 8]`.
  The values of `identifiability=` and `knot_placement=` have one name each too, and an error for
  an unknown value lists the valid ones. `curv()` and `matern()` no longer take `double_penalty=`,
  which had no effect, and `gamfit.smooth.ConstantCurvature` and `Matern` refuse it when it is true.
  A `bs=` has one name for each basis: `tps`, `ps`, `duchon` and `sphere`, not `thinplate`, `bspline`,
  `p-spline`, `bs`, `ds`, `sos` or `s2`. The functions are `s()`, `tps()` and `sphere()`, not
  `smooth()`, `thinplate()`, `thin_plate()`, `sos()`, `spherical()` or `s2()`.
  `bc=` is refused on `te()`, where it only ever marked a margin as periodic or did nothing. `id=` and
  `ordered=` are refused too: both were accepted and ignored.

- **A formula says what is wrong with it, and nothing written in it is ignored.** A syntax error
  named grammar rules; it now names what is missing and shows what to write. Text that was accepted
  and dropped is refused: `s(g, bs="re", by=x)` fitted a random intercept and lost `x` (write
  `s(x, g, bs="re")`), a repeated option kept its last value, and unknown options of `link()` and
  `survmodel()`, named arguments of `Surv()` and a `bs=` that contradicts `fs()` or `sz()` were
  never read. `s(log(x))` is refused where it is written, not as a missing column named `log(x)`.
  A response in backticks works with `.`, `noise_formula`, `slope_formula` and `ctn_stage1`, and
  `.` quotes a column name that needs it. `x^2` is refused: it meant just `x`. `a*b + a*c` is
  accepted, with `a` once, and a period can start at `origin=-pi`.
  `penalty_order=` of `linkwiggle()` and `timewiggle()` takes `1`, `2`, `3` or a list such as
  `[1, 2]`, not `slope`, `curvature`, `curvature-change` or `all`.

- **A transformation-normal model predicts the posterior mean, and its observation interval works.**
  `predict` and `gam predict` returned the mean at the fitted coefficients, without the correction
  for their uncertainty. `predict(..., interval=0.95, observation_interval=True)`, which the
  documentation describes, was refused for every such model. Its limits exist at every level: they
  came from a closed form that has none past a limit where the slope of the transformation is
  uncertain. They now use the expansion the posterior mean uses, which agrees with it to the order
  of the Laplace approximation.

- **A group that training never saw is predicted with the variance between groups.** `group(g)`
  and `s(x, g, bs="re")` gave a new level the effect 0 and counted that as certain. Its interval
  held only the error of the population part, so more groups made it narrower and worse, and under
  a curved link the prediction was the value of an average group instead of the average over
  groups. The effect is now `N(0, σ_b²)` with the fitted variance between groups, the law
  `extend_with_group` gives a level that is added by hand. In simulated Gaussian data a 95 %
  interval covers the mean of 91 % of new groups after 20 groups of 10 rows, and of 94 to 95 %
  with random slopes after 40 groups of 15 rows. Standard models only; docs/formulas.md names the
  cases that still leave the variance out.
  The variance that measure-jet terms add away from their data now reaches the mean under a curved
  link too, not only the interval. A fit with such a term and a shape constraint refused every
  interval; it now gives one without that variance.

- **A coefficient solve follows a slope where the likelihood has no curvature.** The step left out
  every direction whose curvature is lost in rounding, also where the objective still fell along it,
  as in the linear part of a robust loss. Such a solve could never finish and was refused. The trust
  region now bounds the step there, and only a direction whose slope is rounding too stands still.
- **Binary marginal-slope fits with `linkwiggle()` are many times faster when the score's
  distribution is taken from the data** (gam#3290, gam#4564). Every row built derivatives of the
  deviations' full width at every node of that distribution. A node now adds to a few sums whose
  size does not depend on the width, and the columns are filled once per span of a deviation. Two
  small fits with deviations in both formulas went from 96 s to 3 s (64 rows) and from 24 s to
  0.9 s (50 rows), three runs each on the same 16 cores, with the same objective and the same mean
  fitted risk to the digits printed.

- **A constrained fit's published mean no longer leaves its constraints** (gam#3228). Truncating
  the posterior moves its mean, and could carry it across a constraint that was slack at the mode
  and had therefore been left out of the truncation. Such rows are now judged again at the
  truncated mean and join the truncation when it brings them to their wall. Means and intervals of
  those fits change.

- **A constrained survival location-scale fit predicts where rounding used to refuse it.** The
  covariance left after removing the constrained directions was formed by subtraction, and came
  out indefinite where those directions carried nearly all the variance. It is now formed as a
  Gram matrix.

- **A binomial location-scale fit refuses an intercept-only log-sigma again** (gam#3879), such as
  `noise_formula="1"`. A constant sigma is only the scale of the threshold, so there is nothing to
  fit. It is still accepted with a known log-sigma offset that varies by row.

- **A smooth beside a very steep linear term keeps its shape.** A linear term has a penalty by
  default. With a trend about 10,000 times the noise or more, the search stopped before that penalty
  was weak enough, its remainder counted as noise, and `s(z)` in `y ~ x + s(z)` came out too smooth
  or flat, without a warning. The search now goes on until the penalty no longer counts.
  The closed-form Gaussian solvers behind `gamfit.reml` had the same fault: beside a slope of 1e6
  the noise variance came out 100,000 times too large.

- **A fit is no longer refused with "composite partition breakpoints are not strictly increasing".** The
  correction for a skewed posterior splits its integral into cells, and may put a border so close to
  zero that one minus it rounds to one. A check then rejected the split that the same rule had just
  chosen, and the fit ended with an error. A binomial fit with a cauchit link did so.

- **A logit or Poisson fit is no longer refused because a row's weight might pass zero** (gam#3113).
  At its end a fit has to show that the model keeps its rank over the last uncertainty in the
  smoothing parameters. That check let each row's curvature weight move along a straight line, and a
  long step took it below zero, which no logit or Poisson weight can reach. The check now reads the
  weight itself at both ends of the step.

- **Fits with many zeros or a flexible link are no longer refused for one distant integration node.**
  The correction for a skewed posterior looks at points far from the best fit. At a linear predictor
  beyond 700, a log link had no curvature there, and a beta-logistic or sinh-arcsinh link divided by
  a probability that had become zero, so Tweedie and beta-logistic fits ended with an error. The
  curvature now comes from formulas that hold at any distance.

- **A constrained fit is no longer refused because its likelihood curves the wrong way across a
  binding constraint** (gam#3173). A monotone warp or a marginal-slope fit can sit on a constraint
  that only its multiplier holds: the curvature along the constraint's normal is negative. Below
  about -0.16 of the squared multiplier the criterion had no value there ("continued tilted variance
  is negative"), and below -1 its precision was not even positive definite, so such a fit was
  refused, often at its only starting point. Five refused points of real link-warp fits, with that
  ratio between -0.22 and -46, all have a value, a gradient and a Hessian now. The curvature is
  used as it is down to -1/72 of the squared multiplier, where the integral is still determined to
  rounding. Far below that its size is used, which stays finite where the fit leaves the constraint.
  Fits whose curvature lies above -1/72 keep their numbers.

- **`matern(x1, x2, x3)` fits past about 20,000 rows.** It was refused with "Indefinite penalty
  matrix". The symmetric eigensolver lost accuracy on matrices with small entries and returned a
  negative eigenvalue for a positive definite penalty. Every matrix is now decomposed at unit scale.

- **The penalties that only autoencoders used are gone.** `IsometryPenalty`,
  `MechanismSparsityPenalty`, `OrderedBetaBernoulliPenalty`, `SoftmaxAssignmentSparsityPenalty`,
  `SmoothThresholdPenalty` and the kinds `harmonic_roughness` and `decoder_incoherence` acted on
  decoder weights or assignment logits, which no gam fit has: a fit with `latents=` accepted some of
  them and left them out of its criterion. `gamfit._rust.register_analytic_penalties` is removed, and
  `analytic_penalty_value_grad` returns `(value, grad, grad_rho)`. The other twelve kinds are
  unchanged.

- **Every saved model keeps the weight column of its fit.** Only standard models and spline scans
  did. A weighted survival, location-scale, marginal-slope, transformation-normal or residual-cascade
  model was read back as unweighted, so its observation bands, leave-one-out diagnostics and
  generated data treated every row as having weight one. `gam generate` now reads that column;
  before, it failed for every weighted model.

- **A transformation-normal fit no longer depends on the unit of the response.** The slope of the
  transformation had a floor of 1e-8 per unit of the response, the knots reached at least 1e-3 units
  past the data, and a response with a span below 1e-8 got knots on [-3, 3]. All three are now
  relative to the span of the response. With a standard deviation of 1e9 the floor had dominated
  the fit.

- **Transformation-normal observation intervals no longer end at a level.** They were read from a
  closed form of the predictive distribution that treats the slope of the transformation as
  Gaussian. Where that slope is uncertain it reaches no level past a limit, or does not increase,
  and the prediction was refused. The limits now use the expansion the posterior mean uses, which
  agrees with the closed form to the order of the Laplace approximation. Where the slope is
  uncertain, intervals that existed before are slightly narrower. A row is still refused when its
  quantiles do not increase, which takes a covariate far outside the data.

- **Saved models have to be fitted again.** The format states each fact once, and a
  document with a field the reader does not know is refused.

- **Expectile fits at outer levels finish where they were refused.** `y ~ s(x)` at level 0.95 on
  800 rows could end after 200 iterations without its certificate. When the signs of the residuals
  cycle, the weights of the rows in question now move by steps that shrink; one could step back and
  forth between two values for ever. Each search for the smoothing parameters then also starts
  from the last one's result. Fits that do not cycle are unchanged.

- **`warm_start_from` resumes on a table with zero-weight rows.** The model recorded the rows it was
  fitted on and the refit compared the whole table with them, so the same data counted as other
  data and the search ran again.

- **A constrained term is refused where the fit does not enforce it.** `shape=`,
  `linear(x, min=, max=)`, `nonnegative()`, `nonpositive()` and `bounded()` hold in the standard
  fit only. Location-scale, transformation-normal, marginal-slope, survival, latent, link-wiggle,
  multinomial, event-history and response-geometry fits accepted the term and fitted it as if it
  were free. They now name it.

- **More settings a fit would ignore are refused.** Each of these fitted a different model than
  asked: precision priors beside `bounded()` or a link wiggle; a family other than
  `royston-parmar` beside a `Surv(...)` response; another family, or `firth`, beside
  `slope_formula` or `z_column`; survival settings, `timewiggle(...)` or precision priors beside
  `family="multinomial"`; `negative_binomial_theta` anywhere but in a standard negative-binomial
  fit, also beside a `noise_formula`, which models that parameter; and a warm start on a route
  that reads none.

- **A survival setting the fit does not read is refused.** These were accepted and ignored: a
  residual distribution (`survival_distribution` or `survmodel(distribution=...)`) outside a
  location-scale fit, or beside a link; a baseline parameter its `baseline_target` does not have; a
  `baseline_target` other than a Weibull in a Weibull fit; and a time basis in a Weibull fit or
  beside `timewiggle(...)`.

- **`timewiggle(...)` is a term of marginal-slope survival fits only.** It never moved a
  transformation or Weibull fit: the likelihood read zero columns for it, while prediction read
  the real ones. A saved model of these two kinds that carries one is refused when it is loaded. A
  transformation fit already has a penalized monotone spline in log time beside its
  `baseline_target`; a Weibull fit that needs more than a Weibull baseline is
  `survival_likelihood="transformation"`. In a location-scale fit the term did act: with a constant
  scale it was the only way to estimate the time warp. But the saved model kept none of the term's
  knots. That model is no longer offered: a location-scale fit estimates its warp when a
  `noise_formula` lets the scale vary, and with a constant scale the warp is fixed at log time.

- **A spatial smooth predicts correctly when its length-scale search keeps the starting fit.**
  With `scale_dimensions=True` that fit came back with a term specification whose anisotropy had
  moved after it was frozen, so a saved model re-centred the term on the rows being predicted.

- **A large spatial fit keeps the `centers=` and `length_scale=` it was given.** Past the memory
  budget of its default basis, a Gaussian fit of one `duchon(...)` or `matern(...)` smooth goes to
  a multilevel approximation that reads neither, and both were dropped without a word. Such a
  smooth now stays on the basis it names, and a fit that uses the approximation says so.

- **Coefficient bounds hold when the response is constant.** A constant Gaussian response was
  fitted by its intercept with every slope at zero, also where the formula excludes zero, as in
  `linear(x, min=1, max=2)`.

- **Left-truncated survival fits start their smoothing search where the criterion has a value**
  (gam#4589). With delayed entry the marginal likelihood can have no value at the seed smoothing,
  and the fit was then refused. The seed is now raised by one e-fold at a time until the criterion
  evaluates. On 208 fits of generated left-truncated cohorts (200 to 1800 rows, Weibull and
  log-normal), 61 fit before and 194 fit now. The 61 predict with the same error against the truth
  as before, and the new ones have a median survival error between 0.019 and 0.024. Of the 14 still
  refused, 8 end their search at a point that is not stationary.

- **A single-hazard survival fit reports its marginal likelihood as `reml_score`.** The field held
  the penalized negative log-likelihood, which does not compare models with different smoothing.
  `penalized_objective` still holds that number. Scores saved by older versions are not comparable.
  The marginal likelihood needs a positive definite Hessian, so a fit without smoothing is now
  refused when it ends at a point without one. A column that repeats another is no such case: the
  marginal likelihood is then the one of the fit without that column.

- **A saved survival surface whose grid starts after time zero is interpolated from the origin**,
  where survival is one. It used to read survival one all the way up to its first knot.

- **The censoring curve behind the IPCW Brier score counts a tied death as already gone.** On
  rounded times, survivors past the horizon got too small a weight.

- **Predictions of rare events add up.** A posterior-mean prediction averaged over a normal centred on
  the fitted coefficients. Those are the mode of the posterior, and with few events its mean lies
  elsewhere. In simulated binomial fits with five expected events the predictions added up to 1.57
  times the true number of events; they now add up to 1.02 times. The average, its band and the draws
  of `Model.sample` that come from a normal stand on the centre of the posterior, where the gradient
  of its logarithm has mean zero. `Model.design_matrix` returns it as `posterior_center`. The
  coefficients, `linear_predictor_plugin` and `mean_plugin` do not change.
  - Single predictions do not come closer to the true risk. In the same fits the 95% bands cover it in
    90% of the rows, where they covered it in 93%, and the log loss rises by 0.003.
  - With one or two events the data may say too little for a mean: a linear predictor with a posterior
    standard deviation above 8 would be known to no better than a factor of 3000 either way. The
    prediction then refuses and names the events, as in "no posterior mean can be computed from 1
    event in 50 rows". One such model had predicted 7e37 events. The fit itself and its summary are
    still available.
  - Fits with inequality constraints or with the Firth penalty still average around the fitted
    coefficients. Saved models have to be fitted again.

- **A survival marginal-slope model with a score warp or a link deviation predicts the function it
  was fitted with.** Prediction subtracted a projection of the flexible block onto the other blocks
  that the likelihood never used. Such models have to be fitted again.

- **A survival marginal-slope fit that withholds its covariance still predicts.** Prediction refused
  even the point, with an error that did not name the reason. The point now integrates the
  covariance given the first stage, and an interval is refused with the fit's own reason. Fewer fits
  withhold it: one whose score was calibrated on the covariates and whose latent law was compressed
  from the calibrated score has its corrected covariance, and its intervals, again.

- **A time wiggle beside a slope for each score is refused by name in a survival marginal-slope
  model.** Its coefficients got no gradient there, so a fit could not have used them.

- **A factor stored as numbers in a Parquet file can be used for prediction.** A model with
  `group(region)` could be fitted to a Parquet file with an integer column `region`, but every
  prediction, diagnosis or report from such a file was refused because "the data column is
  numeric".

- **Text columns of a Parquet file have the same level order as in a CSV file.** They kept the
  order in which the labels occur, so a factor could have another reference level than the same
  data in a CSV file. A model fitted again from Parquet can change its reference level.

- Decimal columns of Arrow tables and Parquet files are read as numbers instead of being refused.
  An empty label among the records of a prediction is a level the fit never saw, as it already is
  in a file.

- **Yes/no fits take about a quarter to a third of the time** (gam#4595). Measured on one
  machine with one thread, old and new in turn: three data sets of 3,000 rows with one smooth went
  from 28.2 to 9.4 s, from 36.3 to 10.2 s and from 111.6 to 29.5 s, and a second round agreed within
  4 %. A probit fit of 200,000 rows with three smooths, run once each, went from 4,177 to 1,106 s.
  Basis sizes are the same, and predictions differ only by rounding.

- **A grouped binomial row no longer stops a fit when its fitted mean equals the observed share.**
  With a link other than logit, that row's deviance, which is zero there, could round below zero,
  and the row was refused.

- **The summary of a flexible-link fit says that its intervals are too narrow in the tails**
  (gam#2141). There the 95% intervals cover the truth 76% to 87% of the time in simulations;
  `docs/families-and-links.md` has the numbers.

- **A steep linear term no longer makes a noisy fit count as exact.** The rule for a Gaussian
  response without noise now measures the residual against what the smooths have to explain,
  without the trend of a linear term, so a large trend no longer flattens the smooth beside it. A
  steep trend inside `s(x)` and large differences between the levels of a factor or random effect
  still count, so very small detail beside them can be lost.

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

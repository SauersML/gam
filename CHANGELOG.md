## Unreleased

- **An interval with `covariance_mode="conditional"` is centred on its prediction.** Under a straight link
  `posterior_mean` was the curve averaged over the smoothing parameters, while this interval is that of the
  posterior at the best one and lay around `mean_plugin`, up to 0.58 of its half-width away. `posterior_mean` is
  now the mean of the posterior that `covariance_mode` names, with or without an interval, which is `mean_plugin`
  in a fit without constraints; `point_covariance_source` is then absent. So the prediction changes for those who ask
  for this mode, also in a location-scale or expectile fit and in a split-conformal interval. Under a straight link
  `covariance_mode="smoothing"` without an interval is refused, as with one, when the fit has no
  smoothing-corrected covariance. The default mode and every curved link are as before
  ([#4663](https://github.com/SauersML/gam/issues/4663)).

## gamfit 0.1.280 (2026-12-20)

The 0.1.279 build did not ship. This release excludes three test fixtures from the source package.

This release brings the main branch changes since 0.1.277 to PyPI. Some changes were also included in 0.1.278, which shipped from a separate release branch.

Late-entry survival fits can still run slowly or stop with a poor smoothing choice. See [#4644](https://github.com/SauersML/gam/issues/4644). The full eight-table comparison has not been repeated on this version.


- **A multinomial fit has one objective for all data.** It was fitted once without a prior, and a second time
  with the Jeffreys prior where the first fit failed or one of its directions was weakly determined. The
  prior is now part of every fit, on the coefficients that no smoothing reaches, and fades where the data say
  enough. `firth=True` is refused, because there is nothing to switch on. Saved multinomial models have
  to be fitted again.
- **A learned link or baseline shape in a survival location-scale fit is searched with exact curvature.** With
  `link(type=beta-logistic)`, a blended link, or a Weibull, Gompertz or Gompertz-Makeham baseline, the search for
  the smoothing went by the gradient alone, and what it ended on was judged without the criterion's curvature.
  Both use the exact second derivatives now. A baseline shape beside `timewiggle()` or `linkwiggle()` is still
  searched by the gradient ([#3201](https://github.com/SauersML/gam/issues/3201)).
- **`scale_dimensions=` of `gamfit.fit` and `--scale-dimensions` of `gam fit` are gone.** Ask for one length scale
  per axis in the term: `gamfit.fit(data, "y ~ matern(x, z, scale_dims=true)")` instead of
  `gamfit.fit(data, "y ~ matern(x, z)", scale_dimensions=True)`. Thin plates of several covariates take it too, as in
  `tps(x, z, scale_dims=true)`: the term becomes the Duchon spline with the same kernel and polynomials and one
  gradient penalty per axis, as with the old switch. Beside it, a thin plate refuses `length_scale=` and
  `double_penalty=`, which the switch ignored without a word. A thin plate of one covariate refuses `scale_dims=true`.
- **`frozen_score` is gone; `latent_measure` says the same.** Write
  `config={"latent_measure": "gaussian"}` instead of `config={"frozen_score": True}`. A score made by a first
  stage (`ctn_stage1`) is still taken as Gaussian, and another `latent_measure` beside it is refused.
- **The level of an expectile fit has one place.** Instead of `family="expectile(0.9)"` write
  `family="expectile", expectile_tau=0.9`, and `expectile_tau=[0.1, 0.9]` for several levels. The old line is
  refused, with the new one in the message. The name that a fitted model prints stays as it was.
- **`difference_smooth()` has two options less.** `n_sim=` and `seed=` set how the band for the whole curve is
  simulated. The number of draws follows from the level, as in `partial_dependence()`, and a band is the same in
  every run. Its table no longer has `covariance_corrected`, which said the same as `covariance_kind`.
  `PartialEffect.simulations` and `PartialEffect.seed` are gone, also from the JSON of `gam partial-effect`.
- **A survival location that varies in time has its bound in the model.** With `threshold_time_k` the location
  can outrun the clock, and a row's survival would then rise at the time it leaves. The search met this only as
  steps that the row refused. It is now a bound on the coefficients at every row's exit time: the fit can stop
  on it, and the covariance and the smoothing criterion count it. A scale that varies in time (`sigma_time_k`)
  has no such bound yet; its fits can still be refused, with the row in the message.
- **`curv()` fits a response without a signal.** Where the data hold nothing for the smooth, the penalty switches
  it off, and its criterion no longer depends on the length scale. Rounding then decided whether the fit was
  refused, with "constant-curvature profile has no derivative". A bend too small to be measured now counts as
  none, and the fit is a constant.
- **The mean of a binomial location-scale prediction is more exact.** It is one integral over the logarithm of
  the scale now, where a rule for threshold and scale together was off by up to 0.015 when the threshold is
  uncertain against the scale. Bands, and models with a flexible link, keep that rule.
- **A term's curve is given where its band can't be.** With very few events the data can say too little for the
  mean of the posterior, which a band lies around. `partial_dependence()`, `plot_terms()`,
  `difference_smooth()` and `gam partial-effect` then give the curve alone. The standard errors and the bands
  are `NaN`, empty in a CSV file and `null` in JSON. A warning and `PartialEffect.band_missing` give the reason.
  `gam report` ended with the refusal of `predict()` for such a model. It now leaves out the residuals and says why.
- **A Duchon smooth no longer shrinks its own plane.** Its bending penalty also charged the slopes of the plane,
  with 1.5e-8 of the curvature's size. That is nothing in most fits. Where the smoothing is very strong, as for
  data that lie on a plane, it pulled the plane towards a constant. The criterion left it out and its slope in the
  length scale did not, so the search for a length scale could go the wrong way there. The slopes keep the
  penalty of their own.
- **The smoothing search without second derivatives takes fewer steps.** Some models give the search for the
  smoothing parameters only slopes. When a step reached a point where the model couldn't be fitted, that search
  tried many more steps before it went on; now such a point only shortens the step. One of its tests for
  convergence compared a value with itself and could end the search while the criterion was still falling. It now
  compares the new value with the last one.
- **Smooths that end as straight lines are found in fewer steps.** Where the data want a smoothing parameter to
  be infinite, the search went out by a factor of e per step, up to eight steps in a row, each a fit of the
  model. Once nothing else is left to gain it now goes to the end in one step. A
  yes/no model with three smooths and 50,000 rows takes 7 such fits instead of 15, with the same result.
- **Rust: a built smooth is described by the spec that builds it again.** `BasisBuildResult::spec` and
  `SmoothTerm::basis` have the knots, centers, scales and chart that the build found, in the types a model is
  specified and saved in. The enum `BasisMetadata` is gone. `SmoothTerm::placed_chart()` is the chart of the fitted
  coefficients.
- **A marginal slope that learns its frailty can be saved and predicts.** With `frailty_kind="gaussian-shift"` and
  no `frailty_sd=`, where the data can tell the two apart, the fit found the standard deviation and then ended
  with "requires a fixed GaussianShift sigma". The model now keeps the one that the fit found.
- **A smooth that the best smoothing parameter flattens keeps the bend that the data still allow.** Predictions and
  their intervals were centred on the curve at the best smoothing parameter. In weak data that is often a
  straight line, while most of the parameters that the data allow leave a bend. Predictions under a straight link,
  the default intervals of every model and `sample()` now have the mean over the smoothing
  parameters as their centre, and so have the curves of `partial_effect()`, `difference_smooth()`,
  `variance_share()` and the report. A fit too wide to store its covariance is still centred on its
  coefficients. `linear_predictor_plugin`, `mean_plugin` and the summary keep the coefficients
  at the best one. `design_matrix()` gives both centres: `posterior_center_smoothing_corrected` is new.
- **The average over a smoothing parameter gives the flat limit its share.** The standard deviation that a penalty
  gives a curve is now half-Cauchy, with its median where the term has half of its degrees of freedom. Before,
  every number of degrees of freedom was equally likely, and the limit itself had no density. Intervals
  around a weak bend hold it more often, and those around a strong one are slightly narrower.
- **A weight of 3 gives the same fit as three rows in more models.** With three or more classes the probabilities
  could differ by up to 7.6e-5 on a table with 15 rows, because the search for the smoothing started at another
  place and stopped at a resolution counted in rows. It starts now where a penalty weighs as much as the data, and
  counts weights. The resolution counts them too in models with `noise_formula=`, marginal slopes, location-scale
  and latent survival models and non-Gaussian models with `bounded()` ([#4639](https://github.com/SauersML/gam/issues/4639)).
- **The search for a length scale prices the model it hands over.** In `y ~ matern(x) + matern(x, z)`, or with any
  smooth beside a wider one that contains its variables, the wider one leaves out what the first can do. The
  search kept the columns to leave out from its start, while the fit that followed left out those at the length
  scale found. So the reported criterion belonged to a slightly different design, by up to 0.13, and the length
  scale was not quite the best one. Now the wider smooth follows at every step, and the slopes of the search
  count its motion.
- **The criterion no longer steps beside a very strong smoothing penalty.** In a model with several predictors, one
  strongly smoothed term could hide a coefficient that the data determine only weakly. The criterion then left
  that coefficient out at one strength and counted it at the next. In a yes/no marginal slope on 600 rows it
  stepped by 3.35 between two nearly equal strengths, and the search went back and forth across the step.
  Which directions count now depends on the data and on what the penalties reach, never on how strong they
  are. A saddle that such a penalty hid is refused, as it is beside a weak one.
- **A column of numbers in `group()` or `factor()` is a factor in the whole fit.** Beside `group(site)`,
  `s(x, by=site)` and `fs(x, site)` give a curve per site and `x:site` a slope per site, from every kind of
  table, as they did in the terminal. If another term needs the numbers, as in `s(year) + group(year)` or
  `year + group(year)`, the column stays numeric, in the terminal too. `s(x, by=year)` or `x:year` beside
  these could mean either and is refused; the message says how to write both. The classes of a multinomial
  response may be numbers, and whole numbers above 2^53 keep their digits as levels.
- **A survival prediction can be scored.** `model.predict(test).metrics(event_times, events)` gives the
  concordance, the Brier score, by how much that beats a Kaplan-Meier curve, and the log loss.
  `concordance()` stays.
- **Errors of `gamfit.fit_event_history` name the table, the row and the column at fault.** A missing column
  is a `DataError` and no longer a `KeyError`, and a fit that did not finish is a `ConvergenceError`.
  `gam fit` ends with the matching exit code. The tables may be of every kind that `gamfit.fit` takes, and
  date columns are refused as there.
- **Explicit knots work for a covariate whose whole range is below 1e-12.** Every one of them was refused.
- **`gam predict` writes a limit that is infinite.** Under the links `inverse` and `inverse-squared` the mean
  has no upper limit where the interval of the linear predictor reaches zero. One such row stopped the whole
  file. It now holds `inf`, as the table in Python does.
- **The bands of a term's curve and of `difference_smooth` are those of `predict`.** Under a curved link they
  used the curvature at the fitted coefficients, and `predict` the posterior itself. The two differ most where
  the data say little, as for a group without events. The curve is the mean of that posterior. Fits too wide to store their covariance have both bands too; they
  were refused.
- **Rust: a basis is described by less.** `BSplineBasisSpec` has no `boundary` and `TensorBSplineSpec` no
  `periods`: a spline goes round when its knots are `PeriodicUniform`. Saved models still load.
  `BasisWorkspace` is gone, with the `..._withworkspace` builders and the last argument of
  `build_single_local_smooth_term` and of the derivatives of a Duchon spline by its length scale.
- **Standard errors beside a bound no longer depend on the unit of the covariate.** The corrected error of a
  coefficient with a lower or upper limit adds what the uncertainty of the smoothing contributes. Where the
  data leave the coefficient near its limit, that part was computed with the curvature of another coefficient.
  For a slope three standard errors above its limit the corrected error came out between 0.045 and 0.059,
  depending on the unit; it is 0.048. Fits with shape
  constraints use the same calculation.
- **Event histories with a latent factor are far more exact for people with many events.** The density of the
  factor was held on points chosen by a person's history so far. Later events could move the person to the edge
  of these points or past it. The points now follow the whole history. For a person with twelve events the
  log-likelihood was off by 0.05; it is now off by 0.000004 at the same number of points. For two events in a
  row its curvature was wrong by a factor of twenty, and small cohorts could be refused as not converging.
- **Event histories are no longer refused over the last digits of a factor's prior.** The strength of the prior
  on a new factor's loadings is found by a search of its own. That search had to be exact to the rounding of
  its criterion, and a fit could end with "the empirical-Bayes loading prior has no certified optimum". It now
  stops where the rest is less than the data can tell, by the same measure as the search for the smoothing.
- **Beside a very strong smoothing penalty, coefficients are now solved as exactly as without one.** In a model
  with several predictors, the rounding of a penalty near the top of its range covered the information in the
  data. A solve could then stop early and depend on where it started. Its criterion was off by up to 7e-4 in
  one fit we looked at.
- **Very wide fits no longer compute with wrong matrix products.** On Intel and AMD processors with several
  threads, a product of two matrices could have wrong entries in a few columns, without a message, when its
  result was wider than a limit set by the third-level cache: from about 4,700 columns with 32 MB, 1,200 with
  8 MB. The fault was in the matrix library, whose authors have withdrawn that version. gam now uses the
  repaired one.
- **The errors of a yes/no marginal slope belong to the length scale it ended on.** When the score depends on the
  covariates, the errors carry what its standardisation adds. That part was computed on the columns the search
  for a length scale had started from. It now uses those of the finished fit. Fits without such a search are
  unchanged.
- **A saved yes/no marginal slope standardises its score as its fit did, also after a search for a length
  scale.** When the score depends on the covariates, the fit standardises it on the columns its search starts
  from. The saved model did it on the columns the search ended on, and its coefficients do not belong to that
  score. Predictions, their errors, leave-one-out results and the conditional residual of such models change.
  The saved file now carries the first columns as well, so models saved before have to be fitted again. Fits
  without such a search predict as before.
- **A value far out no longer stops a yes/no marginal slope.** The fit ended with "runaway detected" as soon as
  the predictor of one row reached 35. One row with a very large covariate does that in a sound fit, and one
  try of the smoothing search was enough to end it. Separation is told from the likelihood itself, and the fit
  then takes the Jeffreys prior. The old rule stood before that and refused such data too. Fits that ended well
  are unchanged.
- **A survival marginal slope whose length scale is searched can be saved.** When the score depends on the
  covariates and the main formula has a smooth without `length_scale=`, saving was refused, because the saved
  model could not rebuild the columns its score was standardised on. It now carries them, as the yes/no model
  does. Survival models saved before have to be fitted again; their predictions stay the same.
- **A marginal slope with residual columns no longer promises a second derivative it lacks.** Under the
  Jeffreys prior its search was told that the criterion has an exact Hessian, and each point that asked
  for one was refused. The search now runs on the exact gradient there.
- **A yes/no fit with a noise formula knows which directions its penalties leave free.** It read them off
  the eigenvalues of the stored penalty, where rounding can make a free direction look penalized. It now takes
  the number known from the construction, as every other fit with a noise formula does.
- **With few events, the smoothing is chosen by a more exact criterion.** Where the posterior of a yes/no or
  count fit is skewed, its most skewed directions are integrated instead of taken as normal. All other
  coefficients now follow along each of these directions; so far they stood still. The directions are chosen
  once per fit, so the criterion no longer steps where two of them swap places. On 300 rows with events at
  both ends it had stepped by 0.58, and the fit was reported as converged on a slope. Smoothing and
  `reml_score` of such fits can change (#2748). It holds for yes/no answers with a logit, probit, cloglog or
  loglog link; for counts, negative binomial, Gamma and Tweedie with a log link; for Gamma with an inverse
  link; and for inverse Gaussian with `1/mu^2`. In the last two the integral ends where a mean would leave its
  range.
- **Some models no longer correct the smoothing for a skewed posterior.** The new integrals need a likelihood
  with one peak along every line. These models had the old correction and now use the usual normal
  approximation: inverse Gaussian with a link other than `1/mu^2`; Gamma with an identity link; yes/no answers
  with a cauchit, log or identity link; counts with a square-root or identity link; a normal response with a
  log or inverse link; Student noise with a fixed shape; and every fit with linear constraints on its
  coefficients.
- **A bent link no longer refines its starting point at great cost.** The first fit under `linkwiggle()`, and
  the one before a search over length scales, only say where the next search starts. They still corrected their
  criterion for the shape of the posterior, and the result was thrown away. For a yes/no answer with 3,000
  rows and 120 columns one step of that took 85 seconds.
- **The rows of a survival marginal slope are always computed on the processor.** A graphics card could save at
  most 2% of such a fit. The matrix products still use one, and `config={"gpu": "required"}` no longer
  refuses a survival slope that varies along follow-up or has a declared law of the score.
- **Rust: a custom family has far fewer methods, and the curvature's derivatives have eight instead of
  fifteen.** A `CustomFamily` with coupled blocks supplies its joint Hessian or its fit is refused by name:
  `exact_newton_joint_hessian` no longer defaults to a matrix without the terms between blocks, and the marker
  `has_explicit_joint_hessian` is gone. The trait also loses the flags `inner_coefficient_hessian_hvp_available`,
  `inner_joint_workspace_gradient_available`, `inner_joint_workspace_log_likelihood_available` and
  `outer_hyper_hessian_hvp_available`, and the two workspace methods ending in `_with_options`; the solver asks
  the workspace what it holds. Whether the search uses the exact Hessian of the criterion is the option
  `use_outer_hessian` alone. The derivatives of a Hessian block are gone; the joint Hessian's serve every
  family. Derivatives in hyperparameters come only from `exact_newton_joint_psi_workspace`: the six methods
  beside it, such as `exact_newton_joint_psi_terms`, and their switch are gone. A family whose Jeffreys
  information is not that Hessian gives its motion as one `jeffreys_information_motion`, in place of five
  methods. A
  workspace gives its Hessian as one matrix and no longer as products. A `HessianDerivativeProvider` that
  leaves out how the mode's response moves with the coefficients is refused where that is needed, instead of
  being read as constant.
- **Integrals by the Gauss-Legendre rule are right in their last digits, and so move there.** Near the ends of
  the interval the weights were wrong by up to 2e-15 with 16 points, 3e-13 with 128 and 3e-12 with 384. Up to
  384 points, all of them are now within 1.5e-16 of their exact values. The rule integrates penalties of
  splines, survival predictions and several likelihoods, so the last digits of many fits can change.
- **Rust: `ResourcePolicy` is gone, and with it `resource_policy` in `FitConfig` and `FitOptions`.** Its limits
  were the memory budget of the process, which now refuses a matrix that is too large by itself.
- **Rust: `EuclideanManifold`, `CircleManifold` and `TorusManifold` are one type, `FlatManifold`.** Write
  `FlatManifold::euclidean(dim)` and `FlatManifold::torus(dim)`; the circle is `FlatManifold::torus(1)`.
- **Rust: the crate `gam-predict` is now the module `gam_inference::predict`.** Its paths through `gam` stay
  the same.
- **A smooth whose columns are nearly dependent shows its real degrees of freedom.** They were read
  from the diagonal of the influence matrix, where such columns leave only rounding. The summary of
  `y ~ matern(x)` on 20,000 rows could give 0.0 for a curve that followed a wave. The matrix now
  comes from the root of the covariance and keeps its digits, and so do the frequentist covariance and the
  reference degrees of freedom, which are read from it.
- **The slope of a separated yes/no fit no longer depends on the number of rows.** Such a fit has the
  Jeffreys prior, which stopped telling small amounts of information apart too early. With rows one unit
  apart and the events on one side of zero, the slope was 0.86 for 100 rows and 3.17 for 1,000. It is now
  the same for 100, 1,000 and 10,000 rows to one part in a thousand.
- **A separated yes/no fit averages its predictions over its own posterior.** Such a fit has the Jeffreys
  prior, and its predictions were averaged over the normal at the mode. With the last 12 of 300 rows as the
  events, the predicted probabilities added up to 17.8. They are now averaged over the normal nearest to the
  posterior, as in every other fit with a curved mean, and the prior counts in it.
- **Draws of a separated fit with a noise formula or a marginal slope, and of a separated location-scale or
  latent survival fit, follow their exact posterior.** Such a fit has the Jeffreys prior, for which the draws
  fell back to a normal law. A location-scale survival fit did not even say that it has that prior, and its
  draws left it out.
- **Draws of a model with a `bounded()` slope follow its exact posterior.** They came from a normal law for
  the slope's logit. They now also carry the uncertainty of its shrinkage, and `posterior.method` says `"hmc"`.
- **Constraints can stand beside `bounded()`.** `linear(x, min=0)`, `nonnegative(x)` and smooths with a
  `shape=` were refused in a formula with `bounded(z, min=0, max=1)`. The fit now keeps both.
- **A smooth of a Poisson fit no longer loses its p-value to rounding.** That happened when its penalties had
  very different scales, or beside a smooth with nearly equal columns. In 400 simulated tables, each fitted
  with weights and with repeated rows, 163 of 1,600 p-values were missing in 0.1.277 and none is now
  ([#4645](https://github.com/SauersML/gam/issues/4645)).
- **Draws of a survival model with late entry and few events reach a baseline that hardly rises.** The
  posterior can have a narrow corner there, which the chains seldom entered without any sign of it. With 24
  events the level of a Weibull hazard spread up to 16% too little.
- **`gamfit.reml.gaussian_reml_fit_blocks` takes several responses.** The columns of `y` share the smoothing
  parameters and each has its own variance, as in `gaussian_reml_fit`. The gradients in `state` cover them
  all.
- **`gamfit.reml.gaussian_reml_fit_blocks_orthogonal` is gone; use `gaussian_reml_fit_blocks`.** It gives the
  same fit for blocks that are orthogonal, with one array of coefficients, block after block, and a `state`
  for gradients. With hundreds of blocks it is slower.
- **A default `matern(x, z)` has as many centers as its surface needs.** It kept its first size, 14 for
  300 rows, where `duchon(x, z)` and `s(x, z)` grow. On one period of a sine wave across a cosine, with a
  noise of 0.15, its error was 0.14, three times that of `duchon(x, z)`. It now doubles its centers while its
  residuals follow finer ones and the evidence is better with them, in up to three
  variables. `centers=` still sets the number.
- **Default thin-plate, Duchon and curved smooths compare fewer sizes.** Bases twice and four times as
  large as needed were built twice, which took most of the time of a Duchon smooth of three
  variables on 5,000 rows. A test of the residuals now decides whether to look at larger sizes at all.
- **A `duchon()` on a cylinder charges as much for bending around it as along it.** With `period=` on one
  of several variables, the closed direction was penalized 24 times less than the open one under
  the strength they share, and up to 40,320 times less for higher orders. Such a smooth now changes.
- **A `matern()` fit takes about half the time.** The search for its length now follows the exact second
  derivatives of the criterion, which it computed only at the end. On 4 cores 19 fits with a normal response,
  of 300 to 20,000 rows, take 31 instead of 67 s, and 4 yes/no fits 36 instead of 58 s. The criterion ends
  at the same value in all but one of them, where it is worse by 0.3 and the error is 0.0669 instead of 0.0660.
- **The length of a `matern()` on many rows is first learned on 20,000 of them.** With at least 40,000
  rows, the search on all rows starts at the length and the smoothing found there. It is the same model.
- **A Parquet column of whole numbers used as a factor keeps all of them apart.** IDs above 2^53 that
  differ in their last digit became one group, where the same table as CSV had two. `-0.0` and `0.0` are now
  one level.
- **`mjs()` is gone.** Instead of this measure-jet smooth write `matern()` for points near a curve, a branching
  web or a rolled sheet in a larger space, `te()` for points that fill a plane, and `s()` for one covariate.
  In a comparison on seven such data sets each of these came closer to the truth than `mjs()` at its best
  size. The default `mjs()` missed the spiral, the rolled sheet and the plane by at least twice as much as
  the default `duchon()`, which is the name the refusal of a formula with `mjs` gives.
  `gamfit.smooth.MeasureJet` no longer exists, and a saved model with such a term has to be refitted.
- **The `sas` link is gone; use `beta-logistic`.** It learns the same two properties, skewness and tail
  weight. Of 18 made-up tables with 300 rows `sas` refused three, and on four its probabilities were two
  to eight times as far from the true ones as those of `probit`. Those of `beta-logistic` were never more
  than 1.5 times as far. A saved model with `sas` has to be refitted. In Rust `BetaLogisticState` takes the
  place of `SasLinkSpec` and `SasLinkState`, and the option `sas_link` is now `beta_logistic`.
- **The shape of a `beta-logistic` or `blended(...)` link is chosen by a criterion with a lower limit.**
  The old one kept falling along shapes that bend the link until the curvature of the likelihood cancels,
  and the search followed them away from the data. The criterion now reads the expected curvature, and
  the scale of the coefficients without a penalty no longer counts. The chosen shape, the smoothing and
  `reml_score` of these fits change.
- **A `beta-logistic` fit is no longer slow with few events.** Where the two ends of the link differ a lot,
  its tail probabilities came from an integral that ran to its limit of steps and was still wrong in the
  seventh digit. They now come from a series or a continued fraction. Of those 18 tables one with 27
  events took about 50 seconds and one with 19 events over a minute. Now each takes at most 0.6 seconds,
  with the same errors. On 20,000 rows `beta-logistic` takes 5 to 9 seconds, where `probit` takes one.
- **`sample()` draws from the exact posterior of a competing-risks model.** The default and the Weibull
  survival models did so with one event type and drew from a normal approximation with several. The
  types are independent given the smoothing, so each now has its own run of the same sampler, and
  `method` is `"hmc"`. A fit whose events are separated by a covariate keeps the approximation. An event
  code the model was not fitted to is refused.
- **`sample()` draws from the exact posterior of a model with a `noise_formula` and of a location-scale
  survival model.** These models drew from a normal approximation, cut at their constraints. They now
  draw from their own likelihood, with `method == "hmc"`. With few rows the approximation put the spread too
  low, because its center ignores what the mean took from the residuals. A joint expectile fit keeps the
  approximation.
- **`sample()` draws from the exact posterior of a marginal-slope model.** For a yes/no response and
  for survival times the draws came from a normal approximation, cut at the constraints of the model.
  They now come from the model's own likelihood, with `method == "hmc"`. A yes/no model without a
  warp or a link deviation has no constraints, and its draws carry the uncertainty of the score's
  estimated law, as before.
- **A survival marginal slope with several normal scores can be saved.** It could be fitted, but the saved
  model was refused, so it could neither predict nor be sampled. Scores with an estimated distribution
  were saved before too, but not with a smooth slope on each: "freeze mismatch". That is repaired as well.
- **`gam diagnose` leaves out rows of a survival marginal slope with several scores.** It refused such a
  saved model, because it could not rebuild the likelihood of its rows.
- **`sample()` draws from the exact posterior of the latent survival models.** With
  `survival_likelihood="latent"` or `"latent-binary"` the draws came from a normal approximation. They
  now come from the model's own likelihood, with `method == "hmc"`. A fit whose events are separated by
  a covariate keeps the approximation.
- **`sample()` draws from the exact posterior of a transformation-normal model.** The draws came from a
  normal distribution, cut where the transformation would fall. They now come from the model's own
  likelihood inside the same bounds, with `method == "hmc"`.
- **`threshold_time_k` and `sigma_time_k` no longer end in an internal error.** They let the location or the
  scale of a location-scale survival model vary along follow-up. The search counted the smoothing
  parameters of the covariates alone, without those of the time margin.
- **The draws of `sample()` no longer depend on the units of the data.** After sampling, the draws of a model
  without constraints are widened by the uncertainty of the smoothing. The map that did it changed with
  the units of the response and of the columns, though the covariance it gave was right. It now belongs
  to the two covariances alone.
- **`sample()` draws from the exact posterior of a GLM with constraints or a learned link.** A model with
  a shape constraint, a slope kept in a range by `min=` or `max=`, or a `flexible(...)` link drew from a
  normal distribution cut at the constraint, unless it was Gaussian, where that is exact. All of them
  now draw from their own likelihood and report `method == "hmc"`. With few events the difference is large: for two events in ten rows, the
  old draws put the intercept half a standard deviation too high, with four fifths of its spread.
- **A learned link has a sensible number of degrees of freedom.** For a link much steeper than the
  probit the total was -26, and `summary()` refused it. The count read a curvature that can be
  negative, both across a bound that holds the link up and through a term with the sign of the
  residuals. It now reads the curvature that the smoothing is chosen by. In every joint fit with
  bounds, also with a `noise_formula` or two flexible blocks, the total counts only the directions the
  bounds leave free, as in all other fits.
- **A smooth with more functions than `x` has values is no longer refused by chance.** What rounding
  leaves of a bend that no row sees was read as data, about 1e-17 of it, and the smoothing was then also
  tried at a strength of 1e-50. `s(x, bs="ps", k=5)` on two values of `x` could end in "positive-definite
  Hessian required" or in a variance of -7e52. A search that also chooses a length scale, and that of the
  survival marginal-slope model, now reads penalties on the same columns together, as all others do.
- **A B-spline smooth has the size asked for, also with fewer rows than that.** `s(x, k=20)` on 12 rows
  was built with fewer functions and `k=10` on 3 rows with a lower degree as well, without a warning.
  The penalty decides what the data can't, as for every other model with more functions than rows. Two
  requests are still cut, and now say so: `knot_placement=quantile` has at most one knot for each
  distinct value inside the range, where it was refused on two or three values, and a margin of `te()`
  has at most one function for each.
- **`s(x, bs='cr')` stays a cubic regression spline on a covariate with two values.** It was built from
  B-splines there, with a warning. On two values the spline is a straight line, and the default fit is
  the same as before. With `double_penalty=false` nothing holds that line back now. `k=2` gives it for
  any covariate, where it was raised to 3 without a word.
- **A marginal-slope model with a score warp or link deviation predicts every row.** Under a normal
  latent score, a row whose marginal index lies beyond about 38 had no gradient, so a prediction with
  its uncertainty was refused. Such rows are now computed like all others.

- **The p-value of a slope or smooth no longer loses its power beside a smooth with many knots.** The
  test removed every column of the other smooths from the data. A smooth that had grown to 27 columns
  on 40 rows left almost nothing to test with, and a slope of three standard errors came out at
  p = 0.55 instead of 0.004. The roughest bends of the other smooths now keep their fitted penalty in
  the test, in smooths of one and more covariates and in tensors. Beside smooths of the starting
  size nothing changes. The fits themselves were right.
- **A search for the smoothing no longer gives up while its steps still earn something.** Each step was
  compared with the rounding of the criterion, and two steps below it in a row ended the search.
  Steps that are kept short can stay below it although the way ahead is still long. `y ~ matern(x,
  k=12) + group(g)` was refused for that on 2 of 12 simulated tables with 200 rows; one of the
  searches had stopped 0.8 above what the same length scale reaches. The search now goes on while a
  step brings at least a tenth of what the full step promises.
- **P-values beside a bounded slope no longer depend on the unit of its covariate.** With `x` of size
  1e6 or more, `summary()` could take the slope of `linear(x, min=0)` to be zero although the fit had
  not. The slope then had no p-value, and those of the other terms were computed as if `x` were not in
  the model. The coefficients, curves and intervals were right.

- **`s(x, knot_placement=uniform)` keeps even knots at every size.** When such a smooth grew, it added knots
  only where there are rows, as `s(x)` does.
- **The knots of `s(x, k=25)` go where the rows are.** A size you give had even knots, and on a skewed variable most of them
  lay in its thin tail. They now start at quantiles, and the fit changes to as many even knots where the
  data show that those are better, as for waves of one length that reach into the tail. The number is
  always the one you gave. `knot_placement=uniform` or `quantile` settles it beforehand.

- **A learned link beside smooths of default size is no longer fitted several times over.** The whole
  model was fitted again for every size that a smooth might need, and once more at the size chosen.
  The sizes are now scored on the rows of the fit in hand, as beside any other link. Only a smooth
  that needs a larger size leads to another fit. Each fit also needs fewer passes over the rows. A
  simulated table with 20,000 rows and two smooths takes 26 s instead of 47 in 0.1.277, with the same
  error. One with a faster wave takes 66 s instead of 144, with about a third of the error (four
  threads).

- **A survival prediction long before the first event no longer fails on its accuracy.** There the
  baseline is a straight line in log time, and nearly all of the uncertainty comes from the rare
  baselines that are almost flat. The average met too few of them, however many points it took, and
  was refused with "did not certify". Such a cell is now integrated exactly along its own log
  cumulative hazard at every point. The accuracy asked for is the same.

- **A survival prediction long before the first event is no longer refused as a rising curve.** The
  fit keeps the baseline from falling. Where no such bound was near, the prediction ignored them and
  averaged over a plain normal law. Far outside the data the average can hang on just the curves that
  the fit excludes, and then the mean survival rose. The fit now keeps its bounds, and the prediction
  stays inside them wherever its average reaches them. The refusal itself is as strict as before.

- **Quantiles, means and draws of a transformation-normal model are exact.** They were read from a
  table of the transformation with 28 steps between two knots, off by about 1e-5. They now come from
  the transformation itself. In a gap of the response the uncertainty of the mean no longer loses
  digits.

<!--
One line per change that a user can notice: what is different, not how it was done.
Put it under Changed, Added or Fixed. Commit messages hold the rest.
-->

Fit saved models again: files from older versions are refused.

### Changed names

An old name in a formula or of a family is refused, and the error gives the new one. An old argument of
`gamfit.fit` is refused as an unexpected keyword, without the new name.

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

- Event histories count up to half an event more for a kind of event that few people had, not only for one that nobody had: 1 event is fitted as 1.42, 5 as 5.24 and 20 as 20.02.
- A Gaussian fit with `bounded()` coefficients chooses its residual variance together with its smoothing. It used to repeat the whole fit at each trial value of the variance.
- The prior that keeps a separated fit finite fades smoothly as the data say more about a direction. A threshold used to switch it on and off. It acts only on what no smoothing penalty reaches.
- `x*g` and `g*h`: no level of a factor is a reference any more. The slopes of the levels are deviations from their average and share one penalty.
- `s(x, g, bs="re")` is `group(g)` plus random slopes `g:x`. With numbered groups the formula has to say `group(g)`.
- `pca()` takes its projections, `pca(x1, x2, basis=...)`, instead of a file of scores.
- A group that training never saw is predicted with the variance between groups, so its interval is wider.
- Bands are wider where the smoothing of a term is uncertain, above all where a curve was estimated as a straight line.
- With few events, `predict` returns the posterior mean it promises, and its predictions add up to the right number of events. In 69 simulated smooth fits with at most 5 events it was off from the exact posterior mean by more than 20% in 44 fits before and in 6 now; the median difference fell from 26% to 0.4%.
- The limits of that: predictions do not come closer to the true risk of a single person. With 1 to 5 events a single fit can still differ from the exact posterior mean by up to a factor of 4. At five expected events the 95% intervals cover the true risk in 90% of the rows, before in 93%.
- Under a curved link, predictions and their intervals use the spread that the posterior itself has. The curvature at the fitted coefficients gives a far wider one where the data say little, as for a group without events. `Model.design_matrix` returns these covariances; those of the summary have not changed.
- Under a log link, a row whose variance is too large for a number has no posterior mean. `predict` gives NaN for it and warns; `mean_plugin` is still there ([#4648](https://github.com/SauersML/gam/issues/4648)).
- Transformation-normal models predict the posterior mean, and place their knots at quantiles of the response.
- A learned link never falls. It is fitted together with the coefficients.
- Survival, marginal-slope, location-scale and multinomial fits have one solver instead of two. Where the coefficients have several optima it takes the lowest one, so coefficients and smoothing can differ from 0.1.277.
- The smoothing of a binomial fit with a learned link is chosen by a corrected criterion, so these fits change.
- `summary()` has one p-value for each smooth, and it hardly depends on how the other smooths were shrunk. Interactions have one, and so do smooths without a second penalty.
- Event-history fits take a third less time: 80 s instead of 120 s for 120 people with 704 events, on seven threads. The saved model is the same.
- Event histories with a hidden factor: forecasts for sixty people take 1.8 s instead of 15.3 s, both in a build with debug checks. In a model of eight kinds of events with a slow factor, a solve takes about 3 Newton steps instead of 125.
- A default smooth starts with a small basis and grows while the data ask for more. It now stops when everything still to be gained is too small to matter: about what a 1% larger error of the fit would be worth. In 5,400 simulated data sets with one smooth, this changed the error by at most 0.30% on average (standard error 0.10%) in any of 72 situations. In 20 simulated settings with several smooths it was 0.08% on average and 0.60% at worst.
- A default `te(x, z)` is refined only along the covariates that its residuals ask for, with one refit for each step. Where twice the resolution is too much for the data but the residuals still show a clear pattern, it now tries a step of half that size: on three of five simulated waves across both covariates (800 rows) the error fell by a quarter to almost a half, for up to two more seconds.
- Marginal-slope fits for yes/no outcomes take about as long as in 0.1.277: 7 to 8 s instead of 6 for a plain fit with 6,000 rows, 182 to 184 s instead of 201 to 206 for 16,000 rows with 13 smoothing parameters. Small fits can take longer: 2.3 s instead of 1.7 with 768 rows. The search now looks for a better optimum far from its first solutions only once, from the best of its starts. Looking from every start gave a slightly lower criterion in 3 of 90 simulated tables, by 0.0064, 0.0014 and 0.0010; the error of the predicted risk differed by at most 0.0002 ([#4580](https://github.com/SauersML/gam/issues/4580)).
- 44 other survival, marginal-slope and transformation fits from our tests, all with inequality constraints, took less than half the time of 0.1.277 in total (one run each). Some small survival marginal-slope fits take about twice as long.
- Some fits take longer, because they used to stop short of their optimum. A simulated time-to-event fit of 2,000 people takes about 12 s instead of about 6.
- `compare_models` gives a tie to the model with fewer coefficients.
- Don't compare `reml_score` or `raw_reml_score` with values from 0.1.277: fit the models you want to compare with the same version. `reml_score` now charges the coefficients that no penalty shrinks, such as the intercept or `linear(x, double_penalty=false)`, once; they were charged twice. The size of a default smooth is chosen by this score, so it can change too. Both scores of a Gaussian fit are now in the units of the response. The difference in `reml_score` between two models no longer changes with the units of the response or of an unpenalized covariate. The difference in `raw_reml_score` still does if the models leave a different number of coefficients unpenalized.
- For a single-hazard survival fit, `raw_reml_score` in `model.summary()` is now the marginal likelihood criterion that the smoothing search minimizes. Until 0.1.277 it was the penalized negative log-likelihood, so values can't be compared across these versions. `reml_score` stays `None` for survival fits, and `reml_score_unavailable` gives the reason.
- Fits with a `shape=` or a bound have no `reml_score`.
- A fit at given smoothing strengths reports the complete criterion.
- A default survival fit in which every row enters after time 0 is now averaged over the total rise of its baseline, so it changes a little. It takes about 3 times as long in the median, and never took over 7 s in 240 simulated tables with 12 to 900 rows.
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
- `compare_models` and `gam compare` rank survival fits with smooth terms, by a corrected AIC. Where a fit with late entry has none, the summary gives the reason.
- `summary()` of a survival location-scale fit has p-values for its smooth terms.
- `s(x, by=g)` grows its basis as `s(x)` does.
- `bounded()` works without an intercept.
- `linear(x, min=, max=)`, `nonnegative()`, `nonpositive()` and `s(x, shape=)` work in location-scale fits, in the mean and in the noise formula. `bounded()` and binomial fits with a noise formula still refuse them.
- Rust: `gam::Model` fits, saves and loads every model that a formula describes.
- `matern(x1, x2, x3)` fits past about 20,000 rows.

### Fixed: results that were wrong

- `predict()` without an interval gave the most likely coefficients' prediction as `posterior_mean` where a
  constrained fit with a straight mean has no posterior mean. It now refuses such a fit with the reason, as it
  did with an interval or a curved link. `design_matrix()` and `coefficients` still give that prediction.
- Fits could stop at a point that is not the optimum, without a warning. `y ~ x` and default smooths could also lose a real slope: for a Poisson response with an offset, 0.1.277 lost 12 slopes in 30 simulated tables of 240 rows; now none is lost.
- With four smooths and 100,000 simulated rows, 0.1.277 stopped at a bad optimum. A Gaussian fit took about 6 s with an error of 0.075, and takes about 11 s with 0.020 now. A Poisson fit that 0.1.277 had not finished after 200 s takes about 68 s, with an error of 0.022 (eight threads, two runs each, measured shortly before the release). The error is the RMSE of the predicted mean on new rows, divided by the standard deviation of the true mean.
- A gamma fit of the same size takes about 95 s instead of about 60, because its smooths can now grow, and its error falls from 0.094 to 0.016. With 10,000 rows it takes about 3 s instead of 5 (two runs each).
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
- For groups beside a slope with `min=` or `max=`, the 95% intervals are 11 to 13% narrower. They hold the truth in 91.5 to 95.0% of cases, against 92.3 to 95.0% in 0.1.277 (four distances of the slope from its limit, 120 simulated tables each).
- p-values of expectile fits were too small.
- Forecasts of rare events in event histories were too high, and two latent factors on one mark got a wrong likelihood.
- Latent survival models left out the hazard before time 1e-9 for people without delayed entry. With a very small Weibull shape that is most of it.
- Survival location-scale fits counted some coefficients as free that are not: those that the model fixes to be identified, and those held by a bound. Their degrees of freedom and AIC were too high.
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
- Default smooths of gamma, inverse Gaussian, Tweedie and log-link Gaussian fits could stay far too small: ten waves in 400 rows came out as a flat line in 0.1.277, and are fitted now (eight fits to simulated data). These models estimate their own noise level, and the score left out how that level changes the density, so a fit that missed the signal could get the better score. Their scores can't be compared with those of 0.1.277 either. `compare_models` ranks by AIC, which always held the whole density, and was not affected.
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
- Default survival fits in which every row enters after time 0. Of 240 simulated tables with 12 to 900 rows 0.1.277 refused 239; now 8 are refused.
- Many survival models with delayed entry. Of 90 simulated tables in which all rows but one enter late, 0.1.277 fitted 32; now more are fitted. Small ones are still often refused.
- Many survival marginal-slope models. The known problems name those that can still be refused.
- Logit, Poisson, Tweedie, gamma and expectile fits that failed late in the search although they had a solution.
- A fit whose coefficients left one basin for another was refused a few steps before the optimum ([#4592](https://github.com/SauersML/gam/issues/4592)).
- `y ~ x + s(z)` with `x` of size 1e8, such as a position in base pairs. The slope of a plain `x` or `linear(x)` beside a smooth is the same in units from 1 to 1e8.
- Slopes with a bound or a penalty on a covariate of any size: `linear(x, min=0)` with `x` of size 1e8, and `x + s(z)` with `x` of size 1e-8. Such a column is now scaled for the solve. The model stays the same.
- `summary()` of a fit with a learned link, which could stop with "WPS PSD trace is negative beyond roundoff". The corrected AIC of these fits changes.
- `predict(interval=...)` of a constrained fit with a curved link, which could stop with "the posterior variance of the mean ... is not a number".
- Learned links that are much steeper than their base link: the posterior is cut off at the bounds that hold such a link, and `summary()` says so.
- A survival fit with `linkwiggle(...)` could settle in the less likely of two fits. The search now starts elsewhere, so these fits can change.
- Event histories with very few events, and those of one kind of event that nobody had at one level of a covariate.
- `y ~ 0 + year` for counts and yes/no data, `y ~ g*h` with an empty combination of levels, and `s(x, by=g)` with a level that has one row.
- Full-conformal sets of Poisson fits had no upper end.
- Column names with spaces or brackets in `y ~ .` and in the response.
- New rows without the response, and Parquet files with factors stored as numbers.

### Known problems

Wrong or misleading, without a warning:

- The length scale that `matern()` learns can stop far too short: near 3.5 on smooth surfaces with 400 rows, where 8 to 32 is better. `length_scale=` sets it by hand ([#2668](https://github.com/SauersML/gam/issues/2668)).
- Where the true curve of a monotone smooth has a corner, the intervals are too narrow: they held the truth there in 42 and 74% of cases, against 91 and 92% with a plain `s(z)`. The 42% was measured before a repair that widens intervals beside a straight line ([#4643](https://github.com/SauersML/gam/issues/4643)).
- A transformation-normal model with `duchon(..., length_scale=auto, scale_dims=true)` can stop away from its optimum, as in 0.1.277. On our test table a fixed length scale gave a sound fit ([#4567](https://github.com/SauersML/gam/issues/4567)).
- Where a gamma response rises and falls again but is fitted as increasing, the intervals are far too narrow. The 95% intervals hold the closest increasing curve in 63% of cases, and in 0.1.277 in 69%. If the response may fall, leave out the `shape=` ([#4642](https://github.com/SauersML/gam/issues/4642)).
- Interval-censored survival fits with very few events can report wrong effective degrees of freedom, as in 0.1.277: 1.84 instead of 2.15 with five events in 200 rows. The conditional AIC is then off by twice as much.
- On small data, a multinomial fit with integer sample weights can differ from the fit with repeated rows. With 150 rows, the largest gap in a predicted probability was below 0.02 in 9 of 10 simulated data sets and 0.15 in the worst ([#4639](https://github.com/SauersML/gam/issues/4639)).

Refused, or no answer:

- A binomial fit with a learned link can stop with the internal error "link-wiggle fit reached assembly without its joint [Mean, LinkWiggle] posterior covariance". We saw it with one `tps()` of 16 covariates on 4,800 rows, which 0.1.277 fits. A fixed link, such as `link="probit"`, avoids it ([#4638](https://github.com/SauersML/gam/issues/4638)).
- A fit with a learned link can be refused when the best smoothing lies exactly where a monotonicity bound of the link starts to hold. We saw it on 1 of 29 tables, which 0.1.277 fits. A fixed link avoids it ([#2748](https://github.com/SauersML/gam/issues/2748)).
- A fit with smooths or groups in `noise_formula` can be refused where 0.1.277 fits it. We saw it in one of 400 simulated tables of 200 rows. No way around it is known ([#4646](https://github.com/SauersML/gam/issues/4646)).
- A Weibull fit, or a fit of several causes, in which every row enters after time 0 can be refused ([#4593](https://github.com/SauersML/gam/issues/4593)).
- A survival marginal-slope fit can be refused or run very long, also on ordinary data. On the code of the day before this release, of 11 simulated tables of 1,200 people 3 ended without a model, and one of 5,000 people did after 25 minutes ([#4644](https://github.com/SauersML/gam/issues/4644)). It also happens with few events ([#3209](https://github.com/SauersML/gam/issues/3209)), on one table with 195,780 rows and on one with 160 rows and two smooths.
- A survival marginal-slope fit with the same smooth in both formulas can be refused although the data have a time trend. We saw it on 3 of 14 simulated tables that the solver before this one fits.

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

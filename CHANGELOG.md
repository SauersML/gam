## Unreleased

<!--
One line per change that a user can notice: what is different, not how it was done.
Put it under Changed, Added or Fixed. Commit messages hold the rest.
-->

### Changed

- Survival bands are now intervals of the predicted survival probability itself. They are no longer symmetric, and they stay between 0 and 1.
- Competing risks: `cif_lower`, `cif_upper` and the `failure_prob_*_lower` and `_upper` columns are gone, because no valid band is known for them. `cif_se` remains.
- Full conformal prediction now chooses the smoothing again for Poisson models and for logistic and Poisson models with several smooths, and its results are the same on every call.
- `gam parameter-decomposition` and `gamfit.examples` are removed. Example scripts are in `examples/`.
- Sparse autoencoders and the PyTorch bridge moved to [gam-sae](https://github.com/SauersML/gam-sae): `gamfit.sae`, `gamfit.torch`, `gamfit.identifiability` and `gam crosscoder` are gone, and `gamfit.load` no longer reads saved manifold SAEs.
- The documentation is shorter, and each model family has an example script.

### Added

- `family="poisson"` accepts non-integer responses and fractional weights when you name the family.
- Royston-Parmar smooths have a p-value.
- `response_geometry=` fits run in Rust.

### Fixed

- `matern` smooths with an estimated length scale predicted new rows wrongly.
- Multinomial models could predict new rows for the wrong factor level when the new table did not hold every level. Fit saved multinomial models again.
- Survival models with delayed entry were often refused before the fit started.
- Some multinomial models with more than 24 smoothing parameters were refused although they can be fitted. Such fits now use exact curvature, which takes longer.
- A Gaussian location-scale model lost part of the mean smooth when both formulas used the same column.
- `s(x)` stayed too small when `x` had an extreme outlier.
- Two-dimensional `duchon` smooths could be refused or get a wrong penalty.
- `flexible(...)` links crashed.
- `cyclic` smooths with three basis functions failed.
- The result of a fit could depend on the units of a covariate.
- `summary()` gave no p-value for linear terms.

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

The [full log up to 0.1.276](https://github.com/SauersML/gam/blob/18b0e0924/CHANGELOG.md)
has the details of these and all earlier releases.

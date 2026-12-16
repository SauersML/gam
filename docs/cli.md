# CLI reference

The Rust binary is `gam`. It reads CSV or Parquet inputs and writes saved
model blobs, prediction CSVs, posterior draws, generated responses, or HTML
reports.

```bash
gam --help
```

## Commands

| Command | Purpose |
| --- | --- |
| `gam fit DATA FORMULA --out MODEL` | Fit and save a model. |
| `gam predict MODEL NEW_DATA --out PREDICTIONS.csv` | Predict from a saved model. |
| `gam diagnose MODEL DATA` | Compute approximate leave-one-out diagnostics. |
| `gam partial-effect MODEL --term TERM [--out effect.csv]` | One term's partial effect with pointwise and simultaneous bands; see [partial-effects.md](partial-effects.md#cli). |
| `gam sample MODEL DATA [--out posterior.csv]` | Draw posterior coefficients. |
| `gam generate MODEL DATA [--out generated.csv]` | Draw synthetic responses from a fitted model. |
| `gam summary MODEL` | Print the model's text summary (the same text as `print(model.summary())`). |
| `gam compare MODEL... [--names NAME...]` | Rank saved models on the smoothing-corrected AIC and print the comparison as JSON (the document `gamfit.compare_models` returns). |
| `gam report MODEL [DATA] [OUT]` | Write a self-contained HTML report. |
| `gam crosscoder --anchor L=F --block L=F --atoms N --harmonics N --out REPORT.json` | Fit a row-aligned manifold crosscoder across activation matrices and write a GAM-SAE report. |
| `gam transformation-score MODEL DATA [--out scores.csv]` | Evaluate a fitted conditional transformation model at observed responses. |

Every subcommand also accepts `-v/--verbose`: `-v` shows the solver's
diagnostic trace (`[OUTER …]`, `[PIRLS …]`, …) on stderr, `-vv` adds the finer
trace-level records. Without it a run writes only its results, its fit
advisories and its errors.

## Fit

```bash
gam fit train.csv 'y ~ s(x) + group(site)' --out model.gam
```

Common options:

| Option | Meaning |
| --- | --- |
| `--family auto|gaussian|binomial-logit|binomial-probit|binomial-cloglog|latent-cloglog-binomial|poisson-log|negative-binomial|gamma-log|inverse-gaussian|tweedie|beta|royston-parmar|expectile|multinomial` | Explicit response family. `auto` infers from the response. |
| `--negative-binomial-theta VALUE` | Fixed size / overdispersion for negative-binomial fits. |
| `--weights-column COLUMN` | Non-negative per-row likelihood weights. |
| `--offset-column COLUMN` | Additive offset for the primary linear predictor. |
| `--predict-noise RHS` | Secondary right-hand-side formula for scale / dispersion. |
| `--noise-offset-column COLUMN` | Additive offset for the scale / dispersion predictor; under the marginal-slope families, for the slope predictor (`--offset-column` then offsets the marginal predictor). |
| `--firth` | Firth bias reduction for supported binomial-logit fits. |
| `--scale-dimensions` | Enable per-axis anisotropy for eligible spatial smooths. |
| `--transformation-normal` | Fit a conditional transformation-normal model. |

CLI links are declared in the formula with `link(type=...)`; there is no
top-level `gam fit --link` flag.

```bash
gam fit train.csv \
  'case ~ s(age) + link(type=flexible(logit)) + linkwiggle(internal_knots=8)' \
  --family binomial-logit \
  --out case.gam
```

## Survival Fit Options

Use `Surv(entry, exit, event)` on the formula left-hand side:

```bash
gam fit train.csv 'Surv(entry, exit, event) ~ s(age) + bmi' \
  --survival-likelihood transformation \
  --out survival.gam
```

| Option | Meaning |
| --- | --- |
| `--survival-likelihood transformation|weibull|location-scale|marginal-slope|latent|latent-binary` | Survival likelihood mode. CLI default is `transformation`. |
| `--baseline-target linear|weibull|gompertz|gompertz-makeham` | Parametric baseline target. |
| `--baseline-scale`, `--baseline-shape`, `--baseline-rate`, `--baseline-makeham` | Baseline parameter seeds / fixed values where applicable. |
| `--time-basis ispline|none` | Structural survival time basis. `linear` and `bspline` are rejected by the CLI. |
| `--threshold-time-k N`, `--sigma-time-k N` | Enable time-varying threshold or scale tensor blocks. |
| `--slope-time-k N` | Let the marginal-slope effect vary along follow-up: tensors the slope design against a B-spline margin in `log(time)`. |
| `--slope-formula RHS`, `--z-column COLUMN` | Marginal-slope score-effect model. |
| `--frailty-kind gaussian-shift|hazard-multiplier`, `--frailty-sd VALUE`, `--hazard-loading full|loaded-vs-unloaded` | Frailty controls. |

## Predict

```bash
gam predict model.gam new.csv --out predictions.csv
gam predict model.gam new.csv --out predictions.csv --uncertainty --level 0.95
gam predict model.gam new.csv --out predictions.csv --conformal --calibration held_out.csv --level 0.9
```

| Option | Meaning |
| --- | --- |
| `--uncertainty` | Include uncertainty columns where the model supports them. |
| `--observation-interval` | With `--uncertainty`: also write `observation_lower` and `observation_upper`, the band of a fresh response. A prior-weighted fit reads its weight column from the new data. |
| `--level VALUE` | Coverage for uncertainty or conformal intervals; default `0.95`. |
| `--conformal` | Standard models: replace the posterior band with a distribution-free conformal band. Needs exactly one of `--training-data` or `--calibration`. |
| `--training-data FILE` | With `--conformal`: the full-conformal set, which refits the model on these labeled rows plus the candidate test row and re-selects its smoothing strength (normally the training table; must include the response column). Gaussian-identity, Bernoulli-logit, Poisson-log, negative-binomial-log and Gamma-log fits without prior weights. Adds a per-row `conformal_certificate` column; see [predictions](predictions.md) for its codes. |
| `--calibration FILE` | With `--conformal`: the split-conformal band calibrated on this held-out labeled table, which must include the response column; any standard family. A prior-weighted fit reads its weight column from both tables. |
| `--covariance-mode conditional|corrected` | Conditional covariance or smoothing-corrected covariance. Absent, the definition the saved fit publishes (the one `gam summary` prices its standard errors from) is used and labeled; naming one is a requirement that refuses when the fit cannot supply it. |
| `--id-column COLUMN` | Carry an identifier column into the prediction CSV. |
| `--offset-column COLUMN`, `--noise-offset-column COLUMN` | Prediction-time offsets matching the fitted model. |

Every prediction surface publishes one point estimand, the posterior mean, and
carries the plug-in (fitted-coefficient) prediction beside it by name; there is
no mode that swaps one for the other. Standard and location-scale mean models
write `linear_predictor_plugin`, `mean_plugin`, and `posterior_mean`;
location-scale models that expose a fitted response-side scale add
`noise_scale`. With `--uncertainty`, the posterior columns are
`linear_predictor_standard_error` (posterior SD of η),
`posterior_mean_standard_error` (posterior SD of the response),
`posterior_mean_lower`, and `posterior_mean_upper`. Survival predictions write `eta`,
`survival_prob_plugin` (the plug-in `S(η̂)`), `survival_prob` (the posterior
mean `E[S(η)]`), `failure_prob`, and `risk_score`. With `--uncertainty` they
add `eta_std_error` (posterior SD of η), `std_error` (posterior SD of
`survival_prob`), `mean_lower`, and `mean_upper`; the latent-window survival
table integrates over the joint posterior of η and the window's baseline and
has no single η SD, so it omits `eta_std_error`. Transformation-normal and
Bernoulli marginal-slope predictions write `linear_predictor`, `mean_plugin` and
`mean`; with `--uncertainty` they add `eta_std_error`, `std_error`, `mean_lower`
and `mean_upper`. `Model.predict` returns the same columns in the same order.

## Sample and Generate

```bash
gam sample model.gam train.csv --samples 1000 --seed 42
gam generate model.gam new.csv --n-draws 20 --seed 42 --out generated.csv
```

`gam sample` defaults its output to `<model_stem>.posterior.csv` when
`--out` is omitted. `gam generate` defaults to
`<model_stem>.generated.csv`.

## Transformation Score

For a fitted `--transformation-normal` model, evaluate the latent score
`h(y|x)` at observed responses (rather than predicting `y` itself):

```bash
gam fit train.csv 'y ~ s(x)' --transformation-normal --out model.gam
gam transformation-score model.gam labelled.csv --out scores.csv
```

`--offset-column` and `--id-column` behave as in `predict`.

## Crosscoder

Fit a row-aligned manifold crosscoder across two or more activation
matrices (e.g. matched-row hidden states from different model layers)
and write a GAM-SAE report:

```bash
gam crosscoder \
  --anchor base=layer0.npy \
  --block  tuned=layer1.npy \
  --atoms 8 --harmonics 4 \
  --out crosscoder_report.json
```

| Option | Meaning |
| --- | --- |
| `--anchor LABEL=FILE` | Named anchor activation matrix (2-D `.npy`, floating point). |
| `--block LABEL=FILE` | Named non-anchor activation matrix, row-aligned with the anchor. Repeat once per additional layer. |
| `--atoms N` | Number of shared manifold atoms. |
| `--harmonics N` | Harmonic order of each periodic manifold atom. |
| `--random-state N` | Seed for the library's deterministic initialization. Every other fit control belongs to the library. |

## Formula Notes

The CLI and Python API share the same formula DSL:

- `s(...)`, `smooth(...)`, `cyclic(...)`, `te(...)`, `ti(...)`,
  `matern(...)`, `duchon(...)`, `thinplate(...)`, `sphere(...)`,
  `group(...)`, `linear(...)`, `bounded(...)`.
- `link(type=...)`, `linkwiggle(...)`, `timewiggle(...)`, and
  `survmodel(...)` are formula-level configuration terms.
- `--predict-noise`, `--slope-formula`, and survival options take
  RHS-only formulas. Do not include `y ~` in those arguments.

See [Formula DSL reference](formulas.md), [Families and link
functions](families-and-links.md), and [Survival models](survival.md)
for the model-level details.

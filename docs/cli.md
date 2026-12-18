# Command line

```bash
curl -fsSL https://raw.githubusercontent.com/SauersML/gam/main/install.sh | bash
```

`gam` reads CSV and Parquet files with a header row.

```bash
gam fit train.csv 'y ~ s(x) + group(site)' --out model.gam
gam summary model.gam
gam predict model.gam new.csv --out predictions.csv --uncertainty
gam report model.gam train.csv report.html
```

Put the formula in single quotes. A saved model also loads in Python with
`gamfit.load`.

## Commands

| Command | Purpose |
| --- | --- |
| `gam fit DATA FORMULA --out MODEL` | Fit and save a model. |
| `gam summary MODEL` | Print the terms and their p-values. |
| `gam predict MODEL NEW --out FILE` | Predict for new rows. |
| `gam report MODEL [DATA] [OUT]` | Write an HTML report. |
| `gam partial-effect MODEL --term TERM` | One term's curve and bands. |
| `gam residuals MODEL DATA` | Residuals for each row. |
| `gam diagnose MODEL DATA` | Approximate leave-one-out diagnostics. |
| `gam compare MODEL MODEL...` | Rank models by corrected AIC. |
| `gam sample MODEL DATA` | Draw coefficients from the posterior. |
| `gam generate MODEL DATA` | Draw simulated responses. |
| `gam transformation-score MODEL DATA` | Standard-normal scores from a `--family transformation-normal` model. |
| `gam latent-residual MODEL DATA` | The score of a [marginal-slope model](marginal-slope.md#what-gamfit-assumes-about-the-score), standardized given the covariates. |
| `gam fit-events` | Fit and forecast [event histories](event-history.md). |
| `gam forecast-events` | Forecast from a saved event-history model. |

`gam COMMAND --help` lists every option. `-v` prints what the solver is doing.

## Fit options

Terms and links are in the [formula](formulas.md). For a link, add
`link(type=probit)` to it; there is no `--link`.

| Option | Meaning |
| --- | --- |
| `--family NAME` | The [family](families-and-links.md). By default it follows from the response. |
| `--weights-column COLUMN` | Row weights. |
| `--offset-column COLUMN` | Offset for the main predictor. |
| `--predict-noise TERMS` | Formula for the noise; see [Location-scale models](location-scale.md). |
| `--noise-offset-column COLUMN` | Offset for the noise or slope predictor. |
| `--firth` | Keep a logistic fit finite under separation. |
| `--scale-dimensions` | One length scale per coordinate in `matern` and `duchon` terms. |
| `--survival-likelihood NAME` | The [survival model](survival.md#which-model). |
| `--baseline-target NAME` | Parametric baseline hazard. |
| `--slope-formula TERMS`, `--z-column COLUMN` | A [marginal-slope model](marginal-slope.md). |
| `--frailty-kind NAME`, `--frailty-sd VALUE` | Unobserved differences between people. |
| `--response-geometry NAME`, `--response-columns A,B,C` | A [response on a manifold](response-geometry.md). |

```bash
gam fit train.csv 'case ~ s(age) + link(type=probit)' --family binomial --out case.gam
gam fit train.csv 'Surv(entry, exit, event) ~ s(age) + bmi' --out survival.gam
gam fit train.csv 'y ~ s(x)' --predict-noise 's(x)' --out noise.gam
```

Options that take terms, such as `--predict-noise`, do not include `y ~`.

## Predict options

| Option | Meaning |
| --- | --- |
| `--uncertainty` | Add standard errors and the band for the mean. |
| `--observation-interval` | With `--uncertainty`, add the band for a new observation. |
| `--level VALUE` | Coverage; 0.95 by default. |
| `--conformal --calibration FILE` | Conformal band from held-out labelled rows. |
| `--conformal --training-data FILE` | Conformal band from the training rows. |
| `--id-column COLUMN` | Copy an identifier into the output. |
| `--offset-column COLUMN` | Offset for new rows, if its column has another name than in training. |

[Predictions](predictions.md) explains the columns.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success. |
| 2 | The formula or an option is wrong. |
| 3 | The data cannot support the model. |
| 4 | The fit did not converge. |
| 70 | A bug in gam. Please report it. |

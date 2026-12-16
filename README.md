# gam / gamfit

[![PyPI](https://img.shields.io/pypi/v/gamfit.svg)](https://pypi.org/project/gamfit/)
[![Python](https://img.shields.io/pypi/pyversions/gamfit.svg)](https://pypi.org/project/gamfit/)
[![Docs](https://img.shields.io/readthedocs/gamfit.svg)](https://gamfit.readthedocs.io/)
[![Rust CI](https://github.com/SauersML/gam/actions/workflows/test.yml/badge.svg)](https://github.com/SauersML/gam/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](https://github.com/SauersML/gam/blob/main/LICENSE)

Generalized additive models from a formula. You name the terms, and gamfit
chooses how smooth each one is by REML, from the data. Predictions come with
credible bands and observation intervals. One Rust engine sits behind the Python
package (`gamfit`), the command line (`gam`) and the Rust crate (`gam`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SauersML/gam/main/docs/images/readme_temperature_dark.png">
  <img alt="A single 3-D weather loop with all 3,653 daily Central Park observations from 2015–2024. Angle is calendar date, distance from the center is the measured daily high–low temperature range, and height and color are mean temperature, in Celsius. Translucent observations occupy the full 3-D volume. The periodic fitted loop combines seasonal mean temperature and seasonal mean range; its vertical ribbon is the temperature fit's 95% credible band. Perspective preserves depth, and the fitted loop wraps smoothly." src="https://raw.githubusercontent.com/SauersML/gam/main/docs/images/readme_temperature.png" width="1200">
</picture>

Docs: <https://gamfit.readthedocs.io/>

## Install

```bash
pip install "gamfit[pandas,plot]"
```

Wheels cover Linux, macOS and Windows, so no Rust toolchain is needed. For the
command line:

```bash
curl -fsSL https://raw.githubusercontent.com/SauersML/gam/main/install.sh | bash
```

## Your first model

In Python:

```python
import pandas as pd
import gamfit

# Head acceleration of a crash-test dummy, in milliseconds after impact.
data = pd.read_csv("https://vincentarelbundock.github.io/Rdatasets/csv/MASS/mcycle.csv")

model = gamfit.fit(data, "accel ~ s(times)")               # fit

print(model.summary())                                     # check the terms
print(model.basis_check(data))                             # is each basis large enough?
model.plot_terms()

new = pd.DataFrame({"times": [10.0, 20.0, 30.0]})
print(model.predict(new, interval=0.95))                   # predict, with a 95% band

model.save("mcycle.gam")
```

On the command line:

```bash
curl -fsSLO https://vincentarelbundock.github.io/Rdatasets/csv/MASS/mcycle.csv
gam fit mcycle.csv 'accel ~ s(times)' --out mcycle.gam
gam summary mcycle.gam
gam predict mcycle.gam mcycle.csv --out predictions.csv --uncertainty
gam report mcycle.gam mcycle.csv report.html
```

From Rust, see [the Rust guide](https://github.com/SauersML/gam/blob/main/docs/rust-library-surface.md).

The noise in these data changes with time too. Give it a formula of its own:

```python
model = gamfit.fit(data, "accel ~ s(times)", noise_formula="s(times)")
bands = model.predict(data, interval=0.95, observation_interval=True)
```

## What you can fit

| Response | How |
| --- | --- |
| Continuous | Gaussian (default), `family="student-t"` for outliers, `"expectile"` for tails |
| 0/1 or two labels | `family="binomial"`, with logit, probit, cloglog and learned links |
| Three or more labels | `family="multinomial"` |
| Counts | Poisson (default for counts), `family="negative-binomial"` |
| Positive | `family="gamma"`, `"inverse-gaussian"`, `"tweedie"` |
| Proportions | `family="beta"` |
| Noise that varies with covariates | `noise_formula=` |
| The whole conditional distribution | `family="transformation-normal"` |
| Time to event, with truncation, censoring or competing risks | `Surv(entry, exit, event) ~ ...` |
| A risk score whose effect varies | `slope_formula=` |
| Recurrent and repeated events | `gamfit.fit_event_history` |
| Points on a sphere, compositions, SPD matrices | `response_geometry=` |

| Term | Formula |
| --- | --- |
| Linear | `x`, `x:z`, `linear(x, min=0)` |
| Smooth of one variable | `s(x)`, `s(x, shape=monotone_increasing)` |
| Surface | `s(x, z)`, `te(space, time)`, `matern(x, y, z)`, `duchon(x, y, z)` |
| Wrapped or spherical | `cyclic(hour, period=24)`, `sphere(lat, lon)` |
| Groups | `group(site)`, `s(x, by=site)`, `fs(x, site)` |
| Every other column | `.` |

[Families](https://github.com/SauersML/gam/blob/main/docs/families-and-links.md) and
[formulas](https://github.com/SauersML/gam/blob/main/docs/formulas.md) list every option.
[`examples/`](https://github.com/SauersML/gam/blob/main/examples/) has one script per model family.

## Why use it

- **Smoothness is estimated, not searched.** REML or LAML picks every smoothing
  parameter in one optimization, and a fit is returned only if that optimization
  converged ([how to read a fit](https://github.com/SauersML/gam/blob/main/docs/diagnostics.md)).
- **Uncertainty is part of the answer.** Predictions are posterior means with
  bands; exact posterior draws and conformal intervals are one call away
  ([predictions](https://github.com/SauersML/gam/blob/main/docs/predictions.md)).
- **Speed and calibration are measured, losses included.** See the
  [benchmarks](https://github.com/SauersML/gam/blob/main/docs/benchmarks.md) and the
  [p-value calibration](https://github.com/SauersML/gam/blob/main/docs/pvalues.md).

## Contributing

This is meant to be one of the easiest projects anywhere to contribute
to — on purpose, not by neglect.

The correctness bar is high: smooths are checked against analytic oracles
and finite-difference jets, and CI is strict. But that bar is on the
merged result, and keeping it there is the maintainer's job — not a toll
you pay to take part. So the bar to *contribute* is zero:

- **Broken PRs are welcome.** Fails CI, half-finished, you're not sure
  it's right — open it anyway. A broken PR with a good idea in it beats a
  good idea that never got sent.
- **Beginners welcome.** You don't need REML, Rust, or PyO3 to help. A
  confusing error message, a typo, a docs gap, or "why does it do this?"
  is a real contribution.
- **AI is allowed.** Wrote it with Claude, Codex, or some other agent? Great.
- **Any feature request, however far-fetched.** "Can it do X?" is useful
  even when the answer is no — it shows how people want to use this.
- **No template, no checklist, no CLA, no guidelines.** Have fun.

The point is engagement. Ideas, bug reports, "here's how I'm using
this," a PR that's mostly wrong but sparks the right fix — all of it
helps. The only real failure is a good thought that never gets sent
because the friction felt too high.

Great PRs will often consider SPEC.md. Open a [pull request](https://github.com/SauersML/gam/pulls) or an
[issue](https://github.com/SauersML/gam/issues) — bugs, features,
questions, wild ideas. That's the whole process.

Note, this README was written mostly by Claude, with some feedback from the human.

## License

AGPL-3.0-or-later. See [LICENSE](https://github.com/SauersML/gam/blob/main/LICENSE).

## Live codebase city

[![Latest GAM Codebase City: files become buildings, failures become fires, and repository relationships become roads](https://raw.githubusercontent.com/SauersML/gam/main/docs/images/codebase-city-latest.png)](https://gam-codebase-city.sauerslabs.chatgpt.site)

The city is rebuilt from the repository's files, crates, issues, commits,
tests, failures, Actions runs, and measurement history. The preview is checked
and refreshed every two hours. [Explore the live 3D city.](https://gam-codebase-city.sauerslabs.chatgpt.site)

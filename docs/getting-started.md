# Getting started

A first model takes four steps: fit it, check it, predict from it, save it. Pick
Python, the command line or Rust; all three run the same engine and give the
same numbers.

## Python

```bash
pip install "gamfit[pandas,plot]"
```

The newest release is 0.1.277 (16 December 2026). These pages describe the main
branch, so the release may lack a newer option.

Wheels cover Linux (x86_64, aarch64), macOS and Windows, for Python 3.10 and later.
Free-threaded Python (such as 3.14t) has no wheel: `pip` builds from source there,
which needs a Rust toolchain. The extras are optional: `pandas`, `plot` (matplotlib),
`sklearn`, `cuda` (NVIDIA libraries for Linux x86_64), or `all`.

### Fit

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
n = 400
train = pd.DataFrame({"x": rng.uniform(0, 10, n), "site": rng.choice(["A", "B", "C"], n)})
train["y"] = np.sin(train.x) + (train.site == "B") + rng.normal(0, 0.3, n)

model = gamfit.fit(train, "y ~ s(x) + group(site)")
```

`s(x)` is a smooth curve in `x`. `group(site)` is one effect per site, pulled
toward the average when a site has few rows. The family comes from the response:
Gaussian here, binomial for 0/1 data, Poisson for counts. Set `family=` to choose
another one.

### Check

```python
print(model.summary())            # terms, effective degrees of freedom, p-values
print(model.summary().basis_checks)  # is each basis large enough?
model.plot_terms()                # each term with its band
```

Three things to read:

1. `edf` in the summary is how flexible each smooth turned out. About 1 is a
   straight line.
2. A small `p_value` in `basis_checks` means a smooth ran out of basis functions.
   Drop its `k=`, or raise it.
3. `summary().notes` lists anything the engine changed or chose for you.

[Checking a fit](diagnostics.md) goes further.

### Predict

```python
test = pd.DataFrame({"x": [2.5, 7.5], "site": ["A", "C"]})

model.predict(test)                                           # posterior means
model.predict(test, interval=0.95)                            # with a band for the mean
model.predict(test, interval=0.95, observation_interval=True) # and one for a new observation
```

### Save

```python
model.save("model.gam")
model = gamfit.load("model.gam")
```

## Command line

```bash
curl -fsSL https://raw.githubusercontent.com/SauersML/gam/main/install.sh | bash
```

`gam` reads CSV and Parquet files with a header row.

```bash
curl -fsSLO https://vincentarelbundock.github.io/Rdatasets/csv/MASS/mcycle.csv
gam fit mcycle.csv 'accel ~ s(times)' --out mcycle.gam
gam summary mcycle.gam
gam predict mcycle.gam mcycle.csv --out predictions.csv --uncertainty
gam report mcycle.gam mcycle.csv report.html
```

A model saved on the command line loads in Python, and the other way round. See
[the command line reference](cli.md).

## Rust

See [the Rust guide](rust-library-surface.md).

## If something goes wrong

Every error names what is wrong and what to change. In Python they all derive
from `gamfit.errors.GamfitError`; see [Errors](exceptions.md). To see what the
solver is doing, turn on its log:

```python
import logging

logging.basicConfig()
logging.getLogger("gamfit").setLevel(logging.DEBUG)
```

On the command line, add `-v`.

## Next

- [Formulas](formulas.md) for more terms.
- [Families and links](families-and-links.md) for other responses.
- [A tour on real data](tour.md) for complete analyses.

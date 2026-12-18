# Speed against mgcv and pyGAM

Everyday models from 1,000 to 1,000,000 rows: fit time, prediction time, peak memory and
accuracy for gam and for the other tools at their sensible defaults.

```bash
pip install gamfit pygam pandas                  # or a gamfit wheel built from this tree
Rscript -e 'install.packages("mgcv")'            # already part of most R installations
python bench/speed/run.py                        # 1,000 to 100,000 rows, report at the end
python bench/speed/run.py --rows 1000000 --repeats 1
```

A tool that is not installed is left out. `--only logistic,tensor` picks models, `--tools
gam,mgcv_bam` picks tools and `--threads 1` compares single cores. Measurements are appended
to `speed.jsonl` one per line, and `run.py --report FILE...` prints the report of one or more
such files.

## What is compared

| tool | call |
|---|---|
| `gam` | `gamfit.fit(data, formula, family=...)` |
| `mgcv_gam` | `gam(method = "REML")` |
| `mgcv_bam` | `bam(method = "fREML", discrete = TRUE)`, mgcv's mode for large data |
| `pygam_grid` | `GAM(...).gridsearch()`, pyGAM's way of choosing the smoothing |
| `pygam_fixed` | `GAM(...).fit()`; every penalty is 0.6, so the smoothing is not chosen from the data |

Basis sizes are each tool's own default. They differ (mgcv uses 10 functions per smooth,
pyGAM 20, gam grows the basis with the data), so read time and error together.
`models.py` holds the models, one row each, with the formula every tool gets, and `simulate.py`
the truths behind them.

`--hard` runs the models of `hard.tsv` instead: one smooth over 3 to 16 principal-component-like
covariates with the same basis and `k` in gam and mgcv, rough curves, real electricity demand, and
samples of 9 to 96 rows. Each row of that table is one model with its own number of rows, the basis
size mgcv really uses where that is not `k`, and the last known result, which the report shows
beside the new one. A fit that gam refuses counts as a failure of gam. Where the
column `kind` is filled in, gam also learns the link function (`flexible(probit)`) or fits a marginal
slope; mgcv has no such model, so gam runs alone.

`--slow` runs the fits that open issues call slow, typed the way an ordinary user would, gam alone.
Some of them take longer than the default limit of 300 s; without `--limit 1800` the table shows only
that. To hold a build against a release, run it once in an environment
with each and compare the two reports. `where.py --only NAME` shows where such a fit spends its
time: the share of every engine function with its callers, and how often each step runs.

`optima.py` is a check, not a timing: 33 fits whose smoothing criterion has a second
optimum with a much larger error. It fails when gam stops there. The weekly run ends with it.

## How it is measured

- Every measurement is a fresh process: load the data, fit once, predict as many new rows once.
- Time is wall time of the fit call and of the predict call. Loading the package is not counted.
- Memory is the peak resident memory of the whole process, as the operating system reports it.
- Error is the RMSE of the predicted mean against the true mean on the new rows, divided by the
  standard deviation of the true mean: 0 is perfect, 1 is no better than a constant.
  The electricity series are real data without a known mean, so there the error is against the
  observed values and includes their noise.
- All tools get the same rows and the same number of threads (all cores unless `--threads` says
  otherwise). Medians are over `--repeats` data sets; the error of the worst one is in brackets.
- A process over `--limit` seconds is stopped and reported. That tool then skips the other data sets
  and the larger sizes of that model, and the report lists each of them as not run. A failed fit is
  reported, never dropped.

The published numbers and the losses, sorted by how far gam is behind, are in
[docs/benchmarks.md](../../docs/benchmarks.md).

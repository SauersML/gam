# Convergence fuzzer

A seeded fuzzer that asks one question of the engine: **does a default fit certify?** It
draws random models, fits them with every default left alone, and records every way a fit can
fall short.

```sh
cd bench
python -m convergence_fuzz.run additive --out /tmp/fuzz/after --jobs 3
python -m convergence_fuzz.run quick --out /tmp/fuzz/quick
python -m convergence_fuzz.triage /tmp/fuzz/after                  # report by cause
python -m convergence_fuzz.triage /tmp/fuzz/before /tmp/fuzz/after # before and after
python -m convergence_fuzz.worker KIND CASE FAMILY N SEED          # rerun one fit
```

The installed `gamfit` wheel is what gets fuzzed. Workers run with only `bench/` on
`PYTHONPATH`, so the source tree's `./gamfit` is never imported by accident.

## What is drawn

| plan | generator | what varies | fits |
|---|---|---|---:|
| `additive` | `additive.py` | `y ~ s(x0) + ...` with 1 to 8 covariates; uniform, skewed, heavy-tailed, clustered, tied and outlying covariates at any location and scale; linear, sinusoid, step, spiky and flat truths; n from 30 to 10,000; Gaussian, binomial, Poisson | 3,384 |
| `terms` | `terms.py` | the term structure: tensors, `ti`, `by=`, factors with rare levels, random intercepts with 5 to 2,000 levels, cyclic, 2-D, shape-constrained and concurvity terms; n in 50, 500, 5,000 | 1,080 |
| `families` | `families.py` | every family and link, with data at the edges of its support, extreme dispersion, no signal and extreme units; n in 50, 500, 5,000 | 1,368 |
| `quick` | all three | the fixture of every cause found and fixed, and a fixed sample that covers every term kind and family | |

`test_quick.py` runs `quick` and requires zero failures. A cause that is still open shows in
the reports of the full plans and gets its fixture (`run.FIXTURES`) in the change that fixes it.

## What counts as a failure

`triage.py` names the first of: `hang`, `memcap` or `crash` (the harness's safety net, never a
solver budget), `raise:<phase>:<message>`, `uncertified`, `nonfinite`, `mean_outside_interval`
(inverse links only), `outside_unit` (a proportion below 0 or above 1), `scale_off_truth`
(families only) and `reml_mismatch` (additive only).

An additive rep fits its model a second time, on permuted rows with every covariate under a
random positive affine map. A B-spline basis on the data range is equivariant under both, so
both problems have the same optimum and the same criterion value there. A gap above
`1e-6 + 1e-6 max(|V_fit|, |V_refit|)` means one search stopped short, or the optimum is not
unique, which is a finding of its own.

The last full `additive` run on record (main at 99940493) failed in 331 of 1,692 reps, half of
them because the outer optimization did not certify a stationary optimum.

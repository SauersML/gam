# Event histories

`gam_event_history` fits shared latent marked counting processes. The Rust
API is also available as `gam::event_history`; Python exposes
`gamfit.fit_event_history`.

## Probability model

For subject `i`, mark `d`, and an at-risk indicator `Y_id`,

```text
lambda_id(t) = Y_id(t) exp(eta0_id(t) + a_d' z_i(t) - m_d(t)).
```

The latent coordinates are independent stationary unit-variance OU processes,
shared across marks through their loading vectors. Each mark has its own GAM
baseline predictor. Smooth genetic-score effects such as `s(time, by=prs)`
enter that predictor.

This is an exponential-of-linear Gaussian latent model. It is not a positive
sum of signature intensities, and a covariate is not a measurement of the latent
state; a measured mark is. Missing covariates, genetic effects on latent dynamics, and learned
disease-triggered state transitions require additional probability-model
components; this API does not implement those components. Their mathematical
target is specified in [latent-signatures.md](latent-signatures.md).

Marks can be recurrent, once-only, terminal, or measured. A once-only event
removes its own mark from the risk set. A terminal event ends follow-up. Covariate
changes are predictable: an event uses the covariate row in force immediately
before its time.

### Measured marks

A measured mark never fires. Its rows are readings of the latent state, such as
laboratory values, taken at any times within the follow-up:

```text
value = centre_d + scale_d (eta0_id(t) + a_d' z_i(t) + sigma_d e),   e ~ N(0, 1).
```

`centre_d` and `scale_d` are the mean and the standard deviation of the training
readings, so that the loadings of every mark share one prior in one unit.
`sigma_d` is fitted; `measurement_noise` returns it in the mark's own unit. The
latent state is the one the other marks share. A high value therefore raises the
risk of a diagnosis exactly as far as the two go together in the training data,
and an early diagnosis tells the model what to expect of the next value. The
readings' update of the latent state is exact, however precise they are.

The model takes the times of the readings as given. When people are measured
because they are ill, the visits carry information that this likelihood ignores.
Skewed values belong on a scale where the noise is roughly symmetric, such as
their logarithm.

The recorded follow-up is the observation window. Pre-entry diagnoses establish
risk status, but do not by themselves supply a fitted latent entry-state law.
In particular, they do not justify inventing event-free recurrent exposure
before entry.

## Reference centring

Without a reference population, `m_d = |a_d|^2 / 2`. Then `exp(eta0)` is
the mean intensity under the stationary latent prior. It is not generally
the incidence among the survivors.

With `ReferenceStrata`, the continuous-time model instead uses

```text
m_d(t) = log E[exp(a_d' z(t)) | alive and still at risk for mark d at t].
```

For the specified reference covariate profile, the mean intensity among those
at risk is then `exp(eta0_d(t))`. For one first-occurrence disease without
competing death, the continuous-time identity is

```text
S(t) = exp(-integral exp(eta0(s)) ds).
```

This identity describes the continuous model. Finite numerical steps approximate
it. Reference evolution uses symmetric OU splitting and a midpoint killing
equation, evaluated on a grid that includes both reference endpoints. The driver
certifies that grid the way the fit certifies its latent order and time mesh: at
the **same coefficients**, it measures how far each finer grid would move the
penalised mode, to first order, in posterior standard deviations. Halving the
grid shrinks these moves, so the first two, `d1` and `d2`, estimate the move to
the limit grid by their geometric tail `d1 + d2/(1 - q)` with `q = d2/d1`, each
read at the edge of its rounding band. The estimate is a bound only while the
later moves contract at least that fast, which they need not; the fit log prints
every move read. A grid is accepted when the tail is within the certificate's
tolerance. A grid that fails is not refitted one halving at a time: the
fixed-coefficient moves continue to the first finer grid whose tail is within
tolerance, and the fit, rank selection included, is repeated once on that grid.
Moves that are not resolved above their rounding, or a grid past the
materialisation budget, return a numerical error instead of a certificate. The
reference law is integrated at the fit's own Gauss-Hermite order, which the
order check already certifies. The fit log also reports how far the next grid
moves the log normalisers, in nats; nothing is gated on that number.

The reference law is a differentiable part of the objective. Its sensitivities
propagate through evolution and interpolation into the likelihood gradient,
Hessian, and directional Hessian derivatives. There is no solve under a frozen
normaliser and no compensator argument used to discard its observed score.

The normaliser and risk masses exported with a fit are evaluated at the returned
coefficient state using that fit's reference grid. Forecasting reads those
values and uses the same interpolation. `reference_refinements` records, for
each grid the fit ran on, the move the next grid makes at its fitted
coefficients; `reference_certificate` records the accepted grid's certificate: its steps to
the first finer grid whose steps contract, plus that grid's tail estimate.
Both are in posterior standard deviations.

The reference interval is the cohort's overall follow-up interval. A reference
forecast outside that interval is rejected. Endpoint clamping does not extend
the population law. Supporting a longer horizon requires fitting a reference law
over that horizon.

Reference profiles are positional. `reference_profiles[s]` is the covariate
row for stratum `s`; training and prediction both use that integer index.
Strings, booleans, fractional indices, empty profile requests, and out-of-range
indices are rejected. NumPy arrays are accepted without testing their truth
value. One profile without explicit strata assigns every subject to stratum
zero. Unused reference profiles do not reorder assignments.

The baseline's incidence interpretation belongs to the specified reference
profile and risk set. It does not establish calibration in another population.

## Automatic complexity and numerical inference

The residual covariance statistic is a **proposal heuristic** for an additional
atom's rate. Products of filtered residual means are not claimed to be the
exact curvature of the latent-marginal likelihood.

At the proposed rate, the loading boundary curvature is obtained by
differentiating the computed augmented-factor likelihood. It integrates the
existing latent process and includes derivatives of reference centring.
Sampled likelihood profiles along the resulting eigen-directions propose a
loading prior. Their product is an approximation used to initialise the joint
fit. The profiles are sampled at the fit's own Gauss-Hermite order. The next
order is read once, at the loading where the decision turns, and the order is
raised only where that reading would change whether the factor is taken. Final
candidate acceptance compares the joint solver's LAML criterion; the reported
accepted gain comes from that comparison.

LAML is a Laplace approximation, not exact Bayesian evidence. The rate search,
the prior choices, and numerical quadrature also affect the comparison.
Automatic selection is not a guarantee of globally optimal rank. If a proposed
model cannot be represented or fitted, selection is unresolved: computational
failure is not evidence against an additional factor.

### Marks and levels without events

A mark nobody had, or a level of a covariate at which nobody had it, has no
finite fitted rate: the likelihood only rises as the rate falls to zero. If the
fit proves that, Jeffreys' prior is added on the coefficients that neither a
smoothing penalty nor an event of the mark reaches. It counts half an event for
each, so the fitted rate of a mark without events is `1 / (2 E)` after an
exposure `E`, and its forecasts have a standard deviation somewhat above their
own size. A rate with events of its own keeps its own estimate. A mark with fewer
events than unpenalised coefficients gets the prior on the directions its events
leave open.

### Quadrature

The latent integral uses adaptive product Gauss-Hermite filtering. Subject
meshes refine time integration, separately from reference evolution. The
stationarity checks compare gradients at fixed coefficients, converting their
discrepancy to a coefficient shift through the fitted posterior covariance.
The default acceptable shift is `0.05` posterior standard deviations.

At the static boundary, an atom has rate zero. If every atom is static, the
whole history is integrated on one quadrature grid placed using the mode and
precision of its latent posterior. Node updates use that same grid, so moving
a recurrent event within an otherwise constant-exposure interval leaves the
likelihood and its loading curvature unchanged. Grid placement is differentiated.
This path uses no transition interpolation. Near-zero positive rates still
require the dynamic solver's convergence checks.

A moving atom's density is carried between nodes by interpolating the log of
its ratio to a Gaussian. The log density relative to the stationary law is
concave, and the interpolant is held to the bounds that gives. A predicted
density that has gained mass all the same is refused, never turned into a
likelihood. The order is raised until the check
passes. Where the next order does not fit in memory, the growth of the rank is
reported as unresolved.

The rank path reports `proposed_rate` in the data's time unit, so static
proposals are represented by zero in both Python and JSON output.

The state grid still has `G^K` points. Backward interpolation streams one
source row at a time, so it no longer allocates the `G^(2K)` all-source kernel.
This removes that quadratic memory allocation; it does not remove exponential
state growth or the backward computation's arithmetic cost. This solver is
appropriate as a small-state numerical reference, not a claim of arbitrary-rank
biobank scalability.

## Forecasting

`forecast` filters a training history; `forecast_history` takes an independent
history and covariate table. A cutoff discards later records and never invents
follow-up beyond a recorded exit. Appending records after a cutoff cannot
change the forecast at that cutoff.

For reference-centred models, `population_forecast` at a later time conditions
the reference population on being alive and free of all once-only diagnoses
at that time. Recurrent events are unobserved and integrated out. At the
reference origin it begins at the stationary law. Without reference centring,
the population forecast begins with the stationary prior at the requested start.

Conditioning on absence of *all* once-only diseases differs from conditioning
only on remaining at risk for one disease. A short-window population forecast
therefore is not a way to read that disease's marginal baseline.
`baseline_rates` reads the baseline itself.

Future terminal survival and mark counts integrate the killed latent process.
Terminal counts are cumulative incidences, once-only counts are first-event
probabilities before termination, and recurrent counts are expected numbers of
events before termination. A measured mark's count is zero: its readings move the
state a forecast opens with. Pass them to `forecast_history` as
`(time, mark, value)` among the events.

### What a forecast averages over

A forecast is a posterior mean, `E_theta[P(. | data, theta)]`. The history sets
the law of the subject's latent state, and the fit's posterior sets the law of
the coefficients: the baselines, the loadings and the atom rates. The
probability is computed at each draw of the coefficients, with its own reference
evolution and its own filtered history, and those probabilities are averaged.
They are nonlinear in the coefficients, so this is not the probability at the
fitted values or at averaged ones. The gap is largest for sparse outcomes and
weakly identified effects.

The draws come in pairs on either side of the fitted coefficients, spread as the
fit's Gaussian posterior is. The log-rate of a rare mark has a skewed posterior:
after `y` events the rate itself is Gamma distributed, and the Gaussian's mean
rate is a factor `exp(1 / (2 y))` too high. So every mark's draws are bent along
a curve that its third derivative gives. For one rate that is the Wilson-Hilferty
cube-root law, which has the Gamma's mean and standard deviation to within half a
percent from one event on.

Beside each survival and expected count stands its posterior standard deviation
(`survival_sd`, `expected_count_sd`). It is also the unit of accuracy. The time
mesh, the Gauss-Hermite rule and the number of draws are each refined until
their error is within the fit's `0.05` posterior standard deviations. The draws
are seeded, so a forecast is reproducible.

`baseline_rates` is the posterior mean of `exp(eta0)`, and for a measured mark that
of its mean value. `latent_state` and `pit`
describe the training data under the fitted coefficients.

### Saving a predictor

`model.save(path)` writes what the model predicts with: the schema, the fitted
functions, the reference law and the coefficients' posterior. None of the
training participants' records are in the file.
`gamfit.load(path)` reads it back. It serves
`forecast_history`, `population_forecast` and `baseline_rates`, bit for bit as
the model in memory does on the same build. It cannot serve `forecast`, which
names a training subject. Another kind of file, or another version, is refused.

On the command line, `gam fit-events --save-model model.json` writes the same file,
and `gam forecast-events --model model.json` forecasts the histories of a subjects,
an events and, if the model has covariates, a covariates table.

## Python example

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
n = 200
ids = [f"s{i}" for i in range(n)]
prs = rng.standard_normal(n)
death = rng.exponential(1.0 / 0.15, n)
disease = rng.exponential(1.0 / (0.25 * np.exp(0.5 * prs)))
exit_time = np.minimum(death, 4.0)            # death ends follow-up; censored at 4
subjects = pd.DataFrame({"id": ids, "entry": 0.0, "exit": exit_time})
diseased = disease < exit_time
died = death < 4.0
events = pd.concat([
    pd.DataFrame({"id": np.array(ids)[diseased], "time": disease[diseased], "mark": "disease"}),
    pd.DataFrame({"id": np.array(ids)[died], "time": death[died], "mark": "death"}),
]).sort_values(["id", "time"], ignore_index=True)
covariates = pd.DataFrame({"id": ids, "start": 0.0, "prs": prs})

model = gamfit.fit_event_history(
    subjects, events, covariates, ["s(time, by=prs)", "s(time)"],
    marks={"disease": "once", "death": "terminal"},
    reference_profiles=np.array([0]),
)
model.reference_refinements
model.reference_certificate
model.baseline_rates({"prs": 0.0}, times=[1.0, 2.0])
model.forecast_history(
    entry=0.0, exit=2.0, events=[],
    covariates={"prs": 0.0}, horizons=[3.0], stratum=0,
)
```

The reference interval must include the requested horizon.
Tables have columns `subjects: id, entry, exit`, `events: id, time, mark`,
and `covariates: id, start, ...`. With a mark declared `"measured"`, `events` also
has a column `value`, empty for every other mark. Categorical covariates retain their labels.
All declared covariates are required by this conditional model.

## Validation and interpretation

The reference regressions compare survival with an independent continuous-time
solution obtained by inverting a frailty Laplace transform. They also compare
total derivatives with finite differences of the recomputed objective, including
the single-disease case whose exact frailty score is zero. A static recurrent
event regression checks that added-factor curvature is independent of event time.

Predictive PIT spells include censored tails. `pit_uniform_distance` uses
Kaplan-Meier over event and censored spells on the covered range. It requires
conditionally independent censoring. A training-data PIT distance is a
diagnostic, not an externally calibrated goodness-of-fit test.

Numerical agreement does not establish external calibration, a uniquely best
architecture, or superiority over another model. Those require appropriate
held-out cohorts and explicit evaluation.

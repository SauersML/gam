# Event histories

Use this when each person can have several kinds of events over time, some of them
repeatedly, and one of them (such as death) ends follow-up. The model gives each
kind of event its own rate, and links them through hidden traits that change over
time and are shared by all of a person's events.

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
n = 100
ids = np.array([f"s{i}" for i in range(n)])
risk = rng.standard_normal(n)
death = rng.exponential(1 / 0.15, n)
disease = rng.exponential(1 / (0.25 * np.exp(0.5 * risk)))
end = np.minimum(death, 4.0)

subjects = pd.DataFrame({"id": ids, "entry": 0.0, "exit": end})
events = pd.concat([
    pd.DataFrame({"id": ids[disease < end], "time": disease[disease < end], "mark": "disease"}),
    pd.DataFrame({"id": ids[death < 4.0], "time": death[death < 4.0], "mark": "death"}),
]).sort_values(["id", "time"], ignore_index=True)
covariates = pd.DataFrame({"id": ids, "start": 0.0, "risk": risk})

model = gamfit.fit_event_history(
    subjects, events, covariates,
    ["s(time, by=risk)", "s(time)"],             # one formula per mark, in order
    marks={"disease": "once", "death": "terminal"},
    reference_profiles=np.array([0]),
)
print(model.baseline_rates({"risk": 0.0}, times=[1.0, 2.0]))
print(model.forecast_history(entry=0.0, exit=2.0, events=[], covariates={"risk": 0.0},
                             horizons=[3.0], stratum=0))
```

## The tables

| Table | Columns |
| --- | --- |
| `subjects` | `id`, `entry`, `exit`, and `history_start` where it is known |
| `events` | `id`, `time`, `mark`, and `value` if a mark is measured |
| `covariates` | `id`, `start`, and one column per covariate. Add a row when a value changes. |

Each may be a table of any kind that `gamfit.fit` takes. Times are numbers in one
unit, such as years since a common start; a column of dates is refused, and so is a
covariate with a missing cell.

A mark is `"recurrent"`, `"once"`, `"terminal"` or `"measured"`.

Without covariates, leave out the third table and the formulas: every kind of event
then has one constant rate.

## People who enter late

Someone who joins a study at 60 with two earlier heart attacks isn't an average
60-year-old. List what happened before `entry` in `events`, with its time. It isn't
counted as something the fit has to predict, but it shapes the hidden traits that the
person enters with, in the fit and in every forecast. A diagnosis moves only the kinds
of events that share a trait with it.

`history_start` says since when a person's record is complete:

| `history_start` | Earlier events | What the model takes from it |
| --- | --- | --- |
| a time | some | These happened, and nothing else did since that time. |
| a time | none | Nothing happened since that time, which lowers the risks somewhat. |
| empty | a `"once"` diagnosis | It was made. What else happened isn't known. |
| empty | `"recurrent"` events alone | Nothing. Three attacks in one year and three in thirty say different things. |
| empty | none | Nothing is known. The person enters like anybody. |

Give `history_start` wherever you know it: without it repeated events before entry don't
count. An earlier diagnosis counts, but the model can't tell over how long a time it could
have been made, so it reads it as it would a rare one. For a diagnosis that most people get
sooner or later that puts the risk too high.

It is one time for all kinds of events, at or before `entry`. A repeated event counts if it
came after that time and not at it, so don't set it to the date of somebody's first event.
A person's covariates have to start by then too. A term without a penalty
needs a covariate that still differs where its kind of event is fitted, after entry: where it
differs only before, the fit refuses the term. If records go back far beyond anybody's follow-up, the rates of those years
are extrapolated from the years that the fit does see. `forecast_history` takes the same
`history_start`.

The fit learns how much people differ from how well the time before entry tells the time
after it. In a small study that took in only people who had already had an event, that can
leave the strength of a trait without an upper limit. The search for traits then stops, and
the last step of `model.rank_path` says so in `growth_unresolved`.

## Laboratory values and other measurements

Declare a mark `"measured"` and give each of its rows a `value`; the other marks
leave that column empty. A high value then raises the risk of a disease as far as
the two go together in the data, and a diagnosis tells the model what to expect of
the next value. `model.measurement_noise` is the spread of the readings around a
person's true level.

Values with a long tail belong on a log scale. The model takes the times of the
readings as given, so it cannot use the fact that ill people are measured more often.

## Reading the result

- **Baseline rates.** With `reference_profiles`, the baseline is the event rate
  among people with that covariate profile who are still alive and at risk. Without
  it, it is the rate before any selection, which is not what you would observe in
  survivors.
- **Forecasts.** `forecast` continues a training subject, `forecast_history` a new
  one, and `population_forecast` the reference population. They return
  probabilities for once-only and terminal marks and expected counts for recurrent
  ones. With `reference_profiles`, horizons must lie within the follow-up of the
  cohort, and a new person's `history_start` can't lie before the earliest `history_start`
  or `entry` in it. For a measured mark, pass a person's readings as `(time, mark, value)`
  among the `events`.
- **Uncertainty.** Forecasts and baseline rates are averaged over the uncertainty in
  the estimated parameters. `survival_sd` and `expected_count_sd` are the standard
  deviations that remain.
- **Kinds of events that few or none had.** Their rate is estimated as if up to half an
  event more had happened: 0.47 events where nobody had one, 1.42 for one, 5.24 for five,
  and from about twenty on their own number. So the forecast for a kind nobody had is small
  but not zero, and its standard deviation is about as large as the forecast. The same
  holds for a level of a covariate.
- **Number of hidden traits.** gamfit adds one at a time for as long as the
  approximate marginal likelihood improves. The cost grows quickly with each one.
- **Censoring** has to be unrelated to the future events of a person, given the
  covariates.

## The hidden traits

What the kinds of events have in common beyond the covariates. Rows and columns of kinds
are in the order of `model.mark_names`; the [reference](api-reference.md#event-histories)
calls a trait an atom.

| | |
| --- | --- |
| `model.covariance` | How the logarithms of the rates vary together between people at one time. A variance of 0.25 means that a person one standard deviation above the average has 1.65 times the rate. A measured mark counts in standard deviations of its readings. |
| `model.loadings` | How strongly each trait (column) moves each kind of event (row). It has no columns if the model found no trait. |
| `model.rates` | How fast each trait changes: over a time `t` its correlation with itself falls to `exp(-rate * t)`. Where `model.rate_held` is true, the data cannot tell the rate. |
| `model.latent_state(id)` | The traits of one person over the follow-up, given all that is known of them: `time`, `mean` and `covariance`. |
| `model.rank_path` | Every trait that was tried, and whether it was accepted. |
| `model.pit_distance()` | How far the predicted waiting times are from those that happened, from 0 to 1. On the data of the fit it is a summary, not a test. |

## Saving

`model.save(path)` writes what forecasts need and none of the people's records.
`gamfit.load(path)` reads it back for `forecast_history`, `population_forecast` and
`baseline_rates`. `forecast` needs the training data and is not available then.

On the command line, `gam fit-events --save-model model.json` writes the same file and
`gam forecast-events --model model.json` forecasts from it. `--help` lists the options
of both.

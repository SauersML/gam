# Term effects

A fitted model is a sum of terms. This page looks at one term at a time: its
curve, its band, and how it differs between groups.

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
n = 600
data = pd.DataFrame({"age": rng.uniform(18, 80, n), "year": rng.uniform(2003, 2009, n),
                     "school": rng.choice(["none", "high school", "college"], n)})
data["wage"] = (80 + 20 * np.sin(data.age / 12) + 1.5 * (data.year - 2003)
                + 10 * (data.school == "college") + rng.normal(0, 6, n))

model = gamfit.fit(data, "wage ~ s(year) + s(age) + school")
axes = model.plot_terms()                       # every term
model.plot_terms(["s(age)", "school"], level=0.99)
```

## The numbers behind the plot

```python
effect = model.partial_dependence("s(age)")

effect.x                                        # 100 ages over the training range
effect.fit, effect.se
effect.lower, effect.upper                      # interval at each age
effect.simultaneous_lower, effect.simultaneous_upper   # band for the whole curve

school = model.partial_dependence("school")
print(dict(zip(school.labels(), school.fit)))
```

- **Two bands.** `lower` and `upper` cover the truth at one age. The simultaneous
  band covers the whole curve at once; use it to ask whether the curve is flat. Curve and
  bands are the mean and the spread of one posterior, averaged over the smoothing
  parameters as in [`predict`](predictions.md#the-design-matrix).
- **No band.** With very few events the data can say too little for a posterior mean, and
  `predict` refuses. The curve is still given, at the best coefficients. Its standard errors
  and bands are `NaN` (empty fields in a CSV file), and a warning gives the reason.
- **What they add up to.** The curves of all terms and the intercept of the same posterior
  add up to `design.matrix @ design.posterior_center_smoothing_corrected` of
  `design = model.design_matrix(data)`. `model.summary()` lists the coefficients at the best
  smoothing parameters, which can differ slightly.
- **Scale.** The curve is the term's part of the linear predictor, centred around
  zero. For a logit or log link it is on that scale. For effects on the response,
  compare predictions instead.
- **Names.** `model.term_blocks` lists the term names.
- **Your own grid.** `model.partial_dependence("s(age)", grid=np.linspace(20, 60, 41))`.

A term in two variables is swept over a grid:

```python
data["lon"], data["lat"] = rng.uniform(-10, 10, n), rng.uniform(40, 60, n)
data["rain"] = np.sin(data.lon / 3) * np.cos((data.lat - 50) / 4) + rng.normal(0, 0.2, n)
surface = gamfit.fit(data, "rain ~ te(lon, lat)").partial_dependence("te(lon, lat)", n_points=40)

lon, lat = surface.axis_values
height = surface.surface("fit")                 # height[i, j] is at lon[i], lat[j]
```

For `s(x, by=dose)` with a numeric `dose`, the curve is the effect of one unit of
`dose`.

On the command line:

```bash
gam partial-effect model.gam --term x --out effect.csv
```

## Group differences

`difference_smooth` subtracts one group's curve from another's and gives the band
for the difference. Two separate bands that overlap do not show that the curves
agree.

```python
data["arm"] = rng.choice(["control", "treated"], n)
data["score"] = np.sin(data.age / 12) * (1 + (data.arm == "treated")) + rng.normal(0, 0.3, n)
model = gamfit.fit(data, "score ~ s(age, by=arm)")

difference = model.difference_smooth(data=data, view="age", group="arm", simultaneous=True)
print(difference.head())
```

The difference includes the groups' offsets. Pass `group_means=False` to compare
shapes only.

## How much each term matters

`model.variance_share(data)` splits the variance of the fitted predictor among the
terms. `model.summary()` tests each of them; see [p-values](pvalues.md).

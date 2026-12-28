# Formulas

```text
response ~ term + term + ...
```

Python, the command line and Rust read the same formulas.

## Which term?

| You have | Use |
| --- | --- |
| One numeric covariate | `s(x)` |
| A covariate that wraps (hour, angle, month) | `cyclic(hour, period=24)` |
| Two coordinates in the same units | `s(x, y)` or `matern(x, y)` |
| Covariates in different units (space and time) | `te(space, time)` |
| Three or more coordinates | `duchon(x, y, z)` or `matern(x, y, z)` |
| Latitude and longitude | `sphere(lat, lon)` |
| Groups | `group(site)` |
| A curve per group | `s(x, by=site)`, or `fs(x, site)` for many small groups |
| A straight line | `x` |
| No idea yet | `y ~ .` |

If you know mgcv or pyGAM, start with [the translations](#from-mgcv-or-pygam).

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
n = 500
df = pd.DataFrame(rng.uniform(0, 1, (n, 4)), columns=["x", "z", "space", "time"])
df["hour"] = rng.uniform(0, 24, n)
df["site"] = rng.choice(["A", "B", "C"], n)
df["y"] = (np.sin(6 * df.x) + df.z + df.space * df.time + 0.5 * np.cos(2 * np.pi * df.hour / 24)
           + (df.site == "B") + rng.normal(0, 0.2, n))

model = gamfit.fit(df, "y ~ s(x) + z + te(space, time) + cyclic(hour, period=24) + group(site)")
print(model.summary())
```

## The response

`y` is a column name. Survival responses are `Surv(entry, exit, event)` or
`Surv(time, event)`; see [Survival models](survival.md). The family is inferred
from the column; see [Families and links](families-and-links.md).

## Names, operators and values

- Names with spaces, dots or a leading digit go in backticks:
  `` `body mass` ~ s(`flipper.length`) ``.
- `x:z` is an interaction, `x*z` is `x + z + x:z`, `x/z` is `x + x:z`, and
  `(x + z + w)^2` is all main effects and pairs. These work on plain columns, not
  on `s(...)`; use `te` or `s(x, z)` for a smooth interaction.
- With a factor, `x:g` and `g:h` have one effect per level or combination of levels,
  shrunk together. No level is the reference, so renaming the levels changes nothing.
  In `x*g` the slopes are measured from the mean of `x`, so the effects of `g` are the
  differences there, not at `x = 0`.
- `0 +` or `- 1` removes the intercept. It has an effect only when no other term
  can represent a constant: `0 + x` is a line through the origin, but `0 + s(x)`
  and `0 + site` are the same models as without the `0`.
- Numbers may be expressions: `period=2*pi`.
- A misspelled option, a wrong type or a value out of range is an error that
  names the term and the option. Nothing is ignored.

## Every other column: `.`

`y ~ .` adds one term for each column the model does not use yet; `y ~ s(x, k=12)
+ .` does so after your own terms. Numeric columns become smooths, two-valued
columns linear terms, and text columns factors. Constant columns and row
identifiers are dropped with a note. Every term can shrink to nothing. The
expanded formula is in `model.formula`.

## Linear terms

| Term | Meaning |
| --- | --- |
| `x`, `linear(x)` | One slope, shrunk toward zero as far as the data suggest. |
| `linear(x, double_penalty=false)` | An ordinary unpenalized slope. |
| `linear(x, min=0)`, `linear(x, min=-1, max=1)` | A slope kept in a range. |
| `nonnegative(x)`, `nonpositive(x)` | Short for `min=0` and `max=0`. |
| `bounded(x, min=0, max=1)` | A slope strictly inside a range, with a prior. |

`bounded` takes `prior=shrinkage` (the default: toward zero, or toward the
midpoint if zero is outside the range), `prior=uniform`, `prior=center`, or
`target=0.5, strength=3` for a Beta prior centred on the target.

A range on a slope, and `shape=` on a smooth, also hold beside a `noise_formula=` and
inside it, unless the response is binomial. `bounded` needs a model without one.
These models take none of the three, and the error names the term: a flexible link, a
survival or event-history response, a slope formula, a transformation, several classes
and a response on a manifold. Several expectile levels together need
`noise_formula="1"` beside a range or a shape.

## Groups

| Term | Meaning |
| --- | --- |
| `site`, `factor(site)` | One effect per level. |
| `group(site)`, `s(site, bs="re")` | The same, and an unseen level is predicted as a new group. |
| `s(x, site, bs="re")` | A random line in `x` per level: an intercept and a slope, `site` and `site:x` in the summary. When `site` is a number, add `group(site)` to say which of the two is the group. |
| `s(x, by=site)` | A separate curve per level, with its own smoothness. |
| `fs(x, site)` | A curve per level, all sharing one smoothness. Good for many small groups. |
| `s(x) + sz(site, x)` | A common curve, plus each level's deviation from it. |
| `s(x, by=dose)` | For numeric `dose`: a slope in `dose` that varies with `x`. |

Group effects are always shrunk toward their average, by an amount REML
estimates. With plenty of rows per level the shrinkage is negligible.

A column of numbers is a factor once a term says so: `factor(year)` or
`group(year)`, also beside `s(x, by=year)` or `fs(x, year)`. For an effect of `x`
that differs by year, write `factor(year) + x + x:year`. See
[column types](data-input.md#column-types).

In `y ~ x + s(x, site, bs="re")` and `y ~ s(x) + fs(x, site)`, the standard error of the
common part is for the population the groups come from, so it includes how much they
differ. For the groups in the data alone, use `sz(site, x)`.

The prediction for an unseen level is the average over the groups that could be there, and its
intervals include how much groups differ. Rows of the same new group share its effect, so
their errors are not independent. `mean_plugin` puts the effect at zero. In these cases the
whole prediction still does, and the intervals of an unseen level are **too narrow**:
location-scale, survival, marginal-slope, transformation-normal and multinomial models;
fits with a shape constraint or a flexible link; and `sample` and `sample_replicates`.

`s(x, by=site)` adds the level offsets for you. With a numeric `by=`, do not add
`dose` as a separate term, because the curve already contains its constant part.

To compare two levels' curves, see
[Group differences](partial-effects.md#group-differences).

## Smooths of one variable {#univariate-smooths}

`s(x)` is a cubic spline with a penalty on its squared second derivative. The
data set its size and its smoothness.

| Option | Default | Meaning |
| --- | --- | --- |
| `k` | from the data | Number of basis functions. |
| `knots` | from the data | Number of interior knots, or their positions `[1, 2, 5]`. Not together with `k`. |
| `knot_placement` | from the data | `uniform` or `quantile`. Without it, a size from the data starts with even knots and adds more where there are rows. The knots of a size you give go where the rows are. A curve that also bends where rows are few gets as many even ones instead, if the data show that these fit better. With a `domain`, or with more knots than `x` has values, they are even. The [summary](#knot-placement) names the one in use. |
| `degree` | 3 | Degree of the spline. |
| `penalty_order` | 2 | Which derivative is penalized: 1 for slope, 2 for curvature. |
| `double_penalty` | `true` | Lets the whole term shrink to zero. |
| `bs` | `ps` | Basis: `ps` (B-spline) or `cr` (cubic regression spline). |
| `by` | none | A curve per level, or a varying coefficient; see [Groups](#groups). |
| `shape` | none | See [Shape constraints](#shape-constrained-smooths). |
| `bc`, `bc_left`, `bc_right` | none | See [Fixed ends](#boundary-conditioned-1d-smooths). |
| `domain` | data range | `[low, high]`: build the spline on this interval, so that it does not depend on which rows you sampled. |
| `identifiability` | `sum_tozero` | `linear` also removes the straight-line part, for use next to a separate `x`. `none` keeps the constant. |

### Choosing `k` {#choosing-k}

Leave it out. The fit starts small and adds basis functions until what is still to be
gained is too small to matter: about what a 1% larger error would be worth. An explicit `k` is a ceiling on flexibility, not the
flexibility itself: REML decides how much of it to use, so a `k` that is too large
costs time, not accuracy. A `k` that is too small cannot be repaired by REML.
`model.summary().basis_checks` tests for that:

```python
x = np.sort(rng.uniform(0, 1, 1000))
wave = pd.DataFrame({"x": x, "y": np.sin(12 * np.pi * x) + rng.normal(0, 0.3, x.size)})

for formula in ["y ~ s(x, k=12)", "y ~ s(x)"]:
    check = gamfit.fit(wave, formula).summary().basis_checks[0]
    print(f"{formula:16s} edf={check['edf']:.1f} of {check['basis_dim']}, p={check['p_value']:.2g}")
```

`te`, `cyclic`, `fs`, `sz` and `sphere` grow by themselves too, as do
thin-plate, Duchon and Matérn smooths of up to three variables. With `by=site`, each level
gets the size that its own rows need. These do not grow: anything with an explicit
size, and larger radial smooths. Check those, and raise `k` when the
p-value is small.

### Which knots a fit used {#knot-placement}

`model.summary()` names the knot placement of each B-spline smooth. With that name in
the formula and the same `k`, a fit to the same data has the same basis, and one to
other data keeps the rule and does not choose again:

```python
model = gamfit.fit(wave, "y ~ s(x, k=12)")
placement = model.summary().smooth_terms[0]["knot_placement"]
again = gamfit.fit(wave, f"y ~ s(x, k=12, knot_placement={placement})")
```

Without `k`, the size comes from the data too, and a fit with the name alone can take
another one. A size from the data can also give `refined`: even knots, and more where
there are rows. No `knot_placement` gives those. With `by=` a factor, each level has a
name of its own, but `knot_placement` sets one for all of them. There is no name where the formula cannot choose
the places: with `knots=[...]`, `bs=cr`, a smooth that wraps, and `te` or `ti` with a
cubic regression side, which is their default.

### Shape constraints {#shape-constrained-smooths}

`shape=` takes `monotone_increasing`, `monotone_decreasing`, `convex`, `concave`,
or a list such as `[monotone_increasing, concave]`. The constraint holds
everywhere on the range of the data, not only at the data points.

```python
dose = rng.uniform(0, 1, 300)
trial = pd.DataFrame({"dose": dose, "y": np.sqrt(dose) + rng.normal(0, 0.1, 300)})
model = gamfit.fit(trial, "y ~ s(dose, shape=[monotone_increasing, concave])")
```

`te(x, z, shape=[monotone_increasing, none])` constrains one direction of a
surface. Shapes need a B-spline basis, so `cyclic`, `bs=cr`, `ti` and the radial
smooths refuse them. So do the models named under [Linear terms](#linear-terms).
A constrained term has no p-value.

**Its intervals are too narrow at a step or a corner.** The fitted curve is the mean of
the curves that have the shape, weighted as a fit without the shape weighs them at the
same smoothing. That mean rounds off what is sharp. In simulations with 200 rows and
normal noise (120 data sets for each curve), the 95% intervals held this share of the
true curve:

| True curve | `shape=` | held |
|---|---|---|
| rises | increasing | 95% |
| a bowl | convex | 97% |
| flat | increasing | 92% |
| a straight line | convex | 91% |
| a steep step, flat on both sides | increasing | 69% |
| a sharp corner | convex | 70% |

If your curve may have a step or a corner, take the interval from the same model without
`shape=`. Where the data contradict the shape, compare the intervals with the closest
curve that has it. A better method is being tested
([#4633](https://github.com/SauersML/gam/issues/4633)).

### Fixed ends {#boundary-conditioned-1d-smooths}

`bc=clamped` makes the curve flat at both ends. `bc=anchored` makes it flat there
and fixes its value to `anchor=` (0 by default). `bc_left=` and `bc_right=` set one end:
`s(t, bc_left=anchored)`.

### Smooths that wrap {#declaring-a-period}

`cyclic(hour, period=24)` and `s(hour, period=24)` are the same smooth: the curve
and its slope meet at 0 and 24. `origin=` moves the start. See
[Smooths on circles, cylinders and spheres](manifold-smooths.md).

## Surfaces {#multivariate-smooths}

| Term | Use it for | Main options |
| --- | --- | --- |
| `s(x, y)` | Two or three coordinates in the same units. | `k` (number of centres) |
| `te(x, z)` | Covariates in different units. One smoothness per direction. | `k=[12, 8]`, `bs=[cr, ps]`, `period=[2*pi, None]` |
| `ti(x, z)` | Only the interaction, next to `s(x) + s(z)`. | as `te` |
| `t2(x, z)` | As `te`, with separate smoothness for the main effects and the interaction. | as `te` |
| `matern(x, y, z)` | Spatial fields with a length scale. | `nu` (`1/2` to `9/2`, default `5/2`), `length_scale`, `scale_dims` |
| `duchon(x, y, z)` | Any number of coordinates, with no length scale to set. | `k`, `scale_dims` |
| `sphere(lat, lon)` | Points on a globe. Degrees unless `radians=true`. | `k`, `method=harmonic` |
| `curv(x, y)` | Estimating whether a space is curved. | `kappa` |
| `pca(x1, x2, x3, basis=[[0.6, 0], [0.8, 0], [0, 1]])` | A linear effect of a few known projections, such as principal components. `basis` has a row per variable and a column per projection. | `centered` |

- **Length scale.** `matern` learns its length scale. A number, such as
  `length_scale=0.5`, fixes it.
- **Different relevance per axis.** `scale_dims=true` on `matern`, `duchon` or
  `tps` learns how much each axis matters. A thin plate then has a slope penalty
  for each axis, and takes neither `length_scale=` nor `double_penalty=`.
- **More centres** (`k`) capture finer detail and take longer.

```python
pcs = pd.DataFrame(rng.normal(size=(500, 4)), columns=["pc1", "pc2", "pc3", "pc4"])
pcs["y"] = np.sin(pcs.pc1) + 0.5 * pcs.pc2 ** 2 + rng.normal(0, 0.3, 500)
model = gamfit.fit(pcs, "y ~ duchon(pc1, pc2, pc3, pc4, scale_dims=true)")
```

## From mgcv or pyGAM {#from-mgcv-or-pygam}

`s`, `te`, `ti`, `t2`, `by=` and `k=` are written as in mgcv. The rest:

| There | Here |
| --- | --- |
| `method = "REML"`, `gridsearch()` | Always on. |
| `select = TRUE` | The default. `double_penalty=false` turns it off for an `s` or `te` term. |
| `LogisticGAM`, `PoissonGAM` | `family="binomial"`, `family="poisson"`; a column of 0 and 1 or of counts is [recognized](families-and-links.md) without it. |
| `f(1)`, `l(2)` | `factor(site)`, `x`; terms name columns, not positions. |
| `offset(log(e))` | `gamfit.fit(df, "y ~ s(x)", offset="log_e")`, a column of the data |
| `bam(...)` | `gamfit.fit(...)`; large data has no function of its own. |
| `s(x, k = 20)`, `n_splines=20` | `s(x)`; the size [comes from the data](#choosing-k). |
| `sp =`, `fx = TRUE`, `lam=` | Not available: REML chooses the smoothness. |
| `s(x, bs = "cc")` | `cyclic(x, period=24)` |
| `s(x, y, bs = "tp")`, `"gp"`, `"ds"` | `s(x, y)`, `matern(x, y)`, `duchon(x, y)` |
| `s(lat, lon, bs = "sos")` | `sphere(lat, lon)` |
| `s(g, bs = "re")` | `group(g)` |
| `g + s(x, by = g)` | `s(x, by=g)`; it adds the levels itself. |
| `s(x, g, bs = "fs")` | `fs(x, g)` |
| `constraints='monotonic_inc'` | `s(x, shape=monotone_increasing)` |
| `family = gaulss()` | `gamfit.fit(df, "y ~ s(x)", noise_formula="s(x)")` |
| `gam.check(m)` | `model.summary().basis_checks` and `model.plot(df, kind="residuals")` |
| `plot(m)` | `model.plot_terms()` |
| `m.partial_dependence(term=0)` | `model.partial_dependence("s(x)")` |
| `coef(m)`, `residuals(m)` | `model.coefficients`, `model.residuals(df)` |
| `predict(m, new, se.fit = TRUE)` | `model.predict(new, interval=0.95)` |
| `AIC(m1, m2)` | `gamfit.compare_models([m1, m2])` |

There are no adaptive (`ad`), Markov random field (`mrf`) or soap film (`so`) smooths.

## Link terms

`link(type=probit)` in a formula is the same as `link="probit"` in Python. The
command line has no `--link` flag, so use the term there. Links are listed under
[Families and links](families-and-links.md#links).

`linkwiggle(internal_knots=8)` goes with `link(type=flexible(probit))` and sets the
size of the learned correction to the link.

## Survival terms

`timewiggle(internal_knots=8)` lets the baseline hazard of a marginal-slope
model depart from a Weibull or Gompertz shape, and
`survmodel(distribution=logistic)` sets the residual distribution of a
location-scale model. See [Survival models](survival.md).

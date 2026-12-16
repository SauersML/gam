# Response geometry

`gamfit.fit` models a response that lies on a manifold: a direction, a composition, a
covariance matrix. `response_geometry=` names the manifold and `response_columns=` the columns
of the response. The left side of the formula is then only a label.

| `response_geometry` | Response, one row of columns |
| --- | --- |
| `"sphere"` | a unit vector |
| `"simplex"` | a composition: positive parts, of which only the ratios count |
| `"spd"` | a symmetric positive-definite matrix, row by row |
| `"grassmann(k=2)"` | a subspace, as an orthonormal frame with `k` columns, row by row |
| `"stiefel(k=2)"` | an orthonormal frame with `k` columns, row by row |
| `"poincare"`, `"poincare(curvature=-0.5)"` | a point of the hyperbolic ball; the curvature is -1 unless given |
| `"constant_curvature"` | a point of a space of constant curvature, which is estimated; for a formula without terms |
| `"constant_curvature(curvature=0.5)"` | the same with a curvature that you know |

The fit takes each response to the tangent space at the base point, which is the intrinsic mean
of the responses, writes it in an orthonormal basis there, and fits all coordinates together as
one Gaussian model. They share one smoothing parameter per penalty and one residual variance, so
the fit does not depend on the axes that the response is written in: rotate the directions, or
change the units of the covariance matrices, and the predictions change the same way. The
exponential map brings predictions back to the manifold.

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
x = rng.uniform(0, 4, 300)
sand = 0.2 + 0.08 * np.sin(x) + rng.normal(0, 0.01, 300)
silt = 0.3 + 0.08 * np.cos(x) + rng.normal(0, 0.01, 300)
train = pd.DataFrame({"x": x, "sand": sand, "silt": silt, "clay": 1 - sand - silt})
test = pd.DataFrame({"x": [0.5, 2.0, 3.5]})

model = gamfit.fit(
    train,
    "composition ~ s(x)",          # LHS is a label; the RHS is reused
    response_geometry="simplex",
    response_columns=["sand", "silt", "clay"],
)

pred = model.predict(test)          # columns: sand, silt, clay; rows sum to one
summary = model.summary()
```

`model.summary()` holds

| Field | Meaning |
| --- | --- |
| `base_point` | Where the tangent space touches the manifold. |
| `sigma2` | The variance of the residuals in each direction of the tangent space, in squared distance on the manifold. For compositions that is the Aitchison distance. |
| `penalties` | For each penalty its `term`, its `lambda`, and `edf`, the effective degrees of freedom it leaves over all directions. |
| `reml_score` | The minimized negative restricted log-likelihood of the tangent coordinates. |
| `curvature` | The estimate below, for `"constant_curvature"`; otherwise `None`. |

A row with a weight in `weights=` has its residual variance divided by it.

## Estimated curvature

`response_geometry="constant_curvature"` treats the columns as coordinates in a stereographic
chart around their mean, and estimates the curvature from how the responses spread there. The
formula has to be `y ~ 1`: beside predictors part of the spread is theirs, so such a fit asks
for the curvature by name. `model.summary()["curvature"]` carries

| Field | Meaning |
| --- | --- |
| `kappa_hat` | The estimate: positive for a sphere, zero for flat space, negative for hyperbolic space. Its unit is one over the squared unit of the columns. |
| `ci_lo`, `ci_hi`, `ci_level` | The profile-likelihood interval and its coverage. |
| `ci_lo_at_bound`, `ci_hi_at_bound` | The interval ran into the end of the chart on that side, so the data do not bound the curvature there. |
| `verdict` | `"spherical"`, `"hyperbolic"`, or `"flat"` when the interval contains zero. |
| `flatness_lr`, `flatness_pvalue` | The likelihood-ratio test of zero curvature, against χ² with one degree of freedom. |
| `railed_at_resolution_limit`, `railed_at_hyperbolic_resolution_limit` | The estimate itself sits at the end of the chart: the responses fill the sphere, or the hyperbolic ball. It is then a bound and not an estimate. |
| `characteristic_radius`, `kappa_r2` | The radius of the responses in flat space, and the curvature times its square: how curved the space is at the scale of the data, free of units. |

## Fisher-Rao weights

`fisher_rao_w=` gives the precision of the residuals when it is not the same in every
direction: one symmetric `(p, p)` matrix for `p` response columns, or `(n, p, p)` with one
matrix per row. It is a quadratic form on tangent vectors in the columns of the response, and
it must be positive in the directions of the tangent space. `sigma2` is then the factor on
its inverse.

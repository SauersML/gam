# Response geometry

`gamfit.fit` models a response that lies on a manifold: a direction, a composition, a
covariance matrix. `response_geometry=` names the manifold and `response_columns=` the columns
of the response. The left side of the formula is then only a label, which may be left out, and
`composition ~ .` takes every column that is not in `response_columns`.

| `response_geometry` | Response, one row of columns |
| --- | --- |
| `"sphere"` | a unit vector |
| `"simplex"` | a composition: positive parts, of which only the ratios count |
| `"spd"` | a symmetric positive-definite matrix, row by row |
| `"grassmann(k=2)"` | a subspace, as an orthonormal frame with `k` columns, row by row |
| `"stiefel(k=2)"` | an orthonormal frame with `k` columns, row by row |
| `"poincare"`, `"poincare(curvature=-0.5)"` | a point of the hyperbolic ball; the curvature is -1 unless given |
| `"constant_curvature(curvature=0.5)"` | a point of a space of this curvature, in the stereographic chart around the mean of the responses |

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

On the command line

```bash
gam fit soil.csv 'composition ~ s(x)' --response-geometry simplex \
  --response-columns sand,silt,clay --out soil.gam
gam predict soil.gam new.csv --out predicted.csv
```

`model.summary()` holds

| Field | Meaning |
| --- | --- |
| `base_point` | Where the tangent space touches the manifold. |
| `sigma2` | The variance of the residuals in each direction of the tangent space, in squared distance on the manifold. For compositions that is the Aitchison distance. |
| `penalties` | For each penalty its `term`, its `lambda`, and `edf`, the effective degrees of freedom it leaves over all directions. |
| `reml_score` | The minimized negative restricted log-likelihood of the tangent coordinates. |
| `criterion_error` | How far the arithmetic of the smoothing criterion may have moved it at the returned `lambda`s. The criterion is `reml_score` up to a constant. The rounding of the penalties and of the reduction of the rows comes on top, and can be larger where covariates are nearly collinear. `None` for a model saved before this was recorded. |
| `notes` | Where the model differs from the request, and the defaults it took. |

A row with a weight in `weights=` has its residual variance divided by it.

## Estimating a curvature

`gamfit.response_geometry.estimate_curvature` estimates the curvature of the space from
responses that scatter around one point:

```python
import numpy as np
from gamfit.response_geometry import estimate_curvature

rng = np.random.default_rng(1)
tangents = 0.3 * rng.standard_normal((400, 2))
lengths = np.linalg.norm(tangents, axis=1, keepdims=True)
points = np.tan(lengths) / lengths * tangents   # a sphere of curvature 1

estimate = estimate_curvature(points)
estimate.curvature                              # near 1
estimate.interval                               # 95% likelihood-ratio interval
estimate.flatness_p_value                       # small: the space is not flat
```

The columns are coordinates in the stereographic chart around the center of the responses, and
the distances from the center are taken as normal noise, the same in every direction. A
predictor that moves the responses would count as noise too, so estimate the curvature from
replicates, or from a group in which the predictors do not change, and give it to the fit:
`response_geometry=f"constant_curvature(curvature={estimate.curvature})"`.

The chart of a fit is centered at the mean of all its responses. A group far from that mean
looks stretched there, and the estimate from it is another number than the curvature that the
fit needs, so take a group near the mean.

The curvature is positive for a sphere, zero for flat space and negative for hyperbolic space.
Its unit is one over the squared unit of the columns; `estimate.curvature * estimate.spread**2`
says without a unit how curved the space is at the scale of the data. A few responses may not
bound the curvature from below, and then the interval starts at `-inf`. Two kinds of responses
are refused: those that reach around the sphere, past the point opposite their center, and those
that reach so near the end of hyperbolic space that the place of their center, as far as it is
known, decides whether the space holds them all.

## Fisher-Rao weights

`fisher_rao_w=` gives the precision of the residuals when it is not the same in every
direction: one symmetric `(p, p)` matrix for `p` response columns, or `(n, p, p)` with one
matrix per row. It is a quadratic form on tangent vectors in the columns of the response, and
it must be positive in the directions of the tangent space. `sigma2` is then the factor on
its inverse.

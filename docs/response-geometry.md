# Responses on manifolds

Use this when each response is a point in a curved space: a direction, a
composition that sums to one, or a covariance matrix. Name the space and the
columns that hold the response. Predictions stay in that space.

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
x = rng.uniform(0, 4, 300)
sand = 0.2 + 0.08 * np.sin(x) + rng.normal(0, 0.01, 300)
silt = 0.3 + 0.08 * np.cos(x) + rng.normal(0, 0.01, 300)
soil = pd.DataFrame({"x": x, "sand": sand, "silt": silt, "clay": 1 - sand - silt})

model = gamfit.fit(
    soil,
    "composition ~ s(x)",                       # the left side is only a label
    response_geometry="simplex",
    response_columns=["sand", "silt", "clay"],
)
print(model.predict(pd.DataFrame({"x": [0.5, 2.0, 3.5]})))   # each row sums to one
```

| `response_geometry` | Response |
| --- | --- |
| `"sphere"` | Unit vectors: one column per coordinate. |
| `"simplex"` | Positive parts that sum to one. |
| `"alr"` | The same, as log-ratios to one part (`response_reference=`). Results depend on that part, so prefer `"simplex"`. |
| `"spd"` | Symmetric positive-definite matrices, flattened to columns. |
| `"grassmann(k=2)"` | Subspaces of dimension `k`. |
| `"stiefel(k=2)"` | Orthonormal frames of `k` vectors. |
| `"poincare(curvature=-1)"` | Points in a hyperbolic ball. |
| `"constant_curvature"` | A space whose curvature is estimated from the responses. |

**How it works.** gamfit finds the mean of the responses in that space, maps
every response to the flat tangent space there, fits an additive model to those
coordinates, and maps predictions back. The approximation is best when the
responses do not spread over a large part of the space.

**Weights.** `fisher_rao_w=` takes one weight per row, one matrix for all rows, or
one matrix per row, and weights the tangent coordinates.

**Estimated curvature.** With `"constant_curvature"`,
`model.summary()["curvature"]` holds the estimate, its interval and a verdict:
spherical, hyperbolic, flat or indistinguishable. If `kappa_hat_support` is not
`"interior"`, the estimate stopped at the edge of the search range; read its sign
and ignore its size.

If the *covariates* live on a circle or sphere, use
[these smooths](manifold-smooths.md) instead.

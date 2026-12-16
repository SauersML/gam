# Response geometry

`gamfit.fit` accepts manifold-valued responses via `response_geometry=`
and `response_columns=`. Each training response row is mapped to the
tangent space at the intrinsic Fréchet mean of the training responses.
A shared-smoothing Gaussian REML fit is then run on the tangent
coordinates, and predictions are mapped back to the response manifold
with the exponential map.

Supported geometries:

| `response_geometry` | Response space | Tangent coordinates |
| --- | --- | --- |
| `"spherical"` / `"sphere"` | unit sphere | geodesic log-map at the Karcher/Fréchet mean (lives in the ambient tangent plane; norm equals geodesic distance) |
| `"simplex"` / `"clr"` | strictly positive simplex | centered log-ratio |
| `"alr"` | strictly positive simplex | additive log-ratio, with the Aitchison Gram installed automatically unless `fisher_rao_w=` is supplied |
| `"spd"` | symmetric positive-definite matrices | SPD log map; response columns are a flattened square matrix |
| `"grassmann(k=...)"` | k-dimensional subspaces | Grassmann log map at the intrinsic mean; `n` is inferred from the column count unless supplied |
| `"stiefel(k=...)"` | orthonormal k-frames | Stiefel tangent chart; `n` is inferred from the column count unless supplied |
| `"poincare"` / `"poincare(curvature=-0.5)"` | hyperbolic ball with fixed negative curvature | Poincare log map; default curvature is `-1.0` |
| `"constant_curvature(kappa=-1)"` | space of constant curvature, of any sign | stereographic chart around the mean |
| `"constant_curvature"` | the same with the curvature estimated, for a formula without terms | reports the spherical / flat / hyperbolic verdict |

For simplex responses, the base point is the Aitchison Fréchet mean
(the closed componentwise geometric mean). For spherical responses, the
base point is computed by Karcher iteration on the sphere.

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
summary = model.summary()           # includes base_point, coordinates, and shared_fit
```

Pass `response_coordinates="alr"` (or `response_geometry="alr"`) to fit
a `D − 1` dimensional ALR chart instead of the default `D`-column CLR
representation. `response_reference=` selects the ALR denominator by
integer component index and defaults to the last response-column position.
Euclidean ALR is not Aitchison-isometric, so an ALR fit runs in the raw ALR
frame and its predictions depend on the (arbitrary) reference component unless
you pass an explicit `fisher_rao_w=` residual metric. For a reference-free
simplex fit, prefer the default CLR representation (or ILR): both are already
Aitchison-isometric (`G = I`), so the fit is invariant to the coordinate choice.

`response_geometry="constant_curvature"` with the formula `y ~ 1` estimates
`kappa_hat` from the spread of the responses, then fits and predicts on
`constant_curvature(dim=D,kappa=kappa_hat)`. With predictors that spread is not
noise alone, so such a fit asks for the curvature by name.
`model.summary()["curvature"]` carries `kappa_hat`, the profile CI, the
flatness LR test, and the verdict — plus the two PROVENANCE fields that decide
how much of it you may read:

| Field | Meaning |
| --- | --- |
| `kappa_hat` | The fitted signed sectional curvature. |
| `ci_lo`, `ci_hi`, `lo_at_bound`, `hi_at_bound` | The 95% profile-likelihood interval, and whether each endpoint is a real χ²₁ crossing or the point where the walk ran out of chart. An `*_at_bound` endpoint is a lower bound on the interval, not the interval. |
| `kappa_hat_support` | `"interior"`, `"railed_at_lower_bound"`, `"railed_at_upper_bound"`. A railed `kappa_hat` is a readout of the search box rather than of the data: its SIGN carries information, its MAGNITUDE does not, and the CI and flatness statistics are conditioned on the same box. |
| `verdict` | `"spherical"`, `"hyperbolic"`, `"flat"`, `"indistinguishable"` — the sign of the interval, not of the point estimate. |
| `flatness_lr_stat`, `flatness_p_value` | The interior `κ = 0` likelihood-ratio test against a full χ²₁ (no half-χ² correction: `κ = 0` is interior to `Sᵈ ← ℝᵈ → Hᵈ`). |
| `length_scale_hat` | The kernel range the criterion profiles to AT `kappa_hat`. Every statistic above is a profile over it. |
| `length_scale_estimated` | `false` when you pinned it with `length_scale=`, in which case `kappa_hat` is conditional on that choice rather than profiled — and a curvature fitted against a wrong range reports the range error. |
| `length_scale_support` | `"interior"`, `"distance_kernel_limit"`, or `"locally_fixed"`. The middle one is an ARRIVAL rather than a rail: as `ℓ → ∞` the kernel becomes the geodesic distance `−d_κ`, which is an ordinary non-degenerate member of the same family, so `length_scale_hat` there is a lower bound with a meaning. `"locally_fixed"` covers a pin, a stop at the numerical evaluability wall, and a solve that could not certify an interior minimizer. |

For curved matrix / subspace responses, pass response columns containing
the flattened representation expected by the corresponding geometry
helper. The returned `ResponseGeometryModel` keeps the scalar coordinate
fits, base point, coordinate chart, and geometry metadata in its summary.

## Fisher-Rao weights

`fisher_rao_w=` supplies behavioral precision blocks for response
geometry fits. It accepts:

- a length-`N` vector of scalar row weights;
- one broadcast `(p, p)` positive-semidefinite matrix;
- dense `(N, p, p)` row-specific precision blocks.

The blocks must be finite, symmetric, and have non-negative diagonal
entries. They weight the tangent-coordinate shared REML fit without
changing the response manifold.

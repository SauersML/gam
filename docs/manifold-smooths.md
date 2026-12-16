# Smooths on circles, cylinders and spheres

An hour of the day, a compass bearing or a point on the globe has no edges. An
ordinary smooth leaves a jump at midnight or at the date line. These smooths do
not, because both the curve and its penalty wrap around.

| Covariates | Term |
| --- | --- |
| A circle: hour, angle, day of year | `cyclic(hour, period=24)` |
| A cylinder: an angle and a height | `te(theta, h, period=[2*pi, None])` |
| A torus: two angles | `te(u, v, period=[2*pi, 2*pi])` |
| A sphere: latitude and longitude | `sphere(lat, lon)` |

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
n = 600
data = pd.DataFrame({"hour": rng.uniform(0, 24, n), "h": rng.uniform(0, 1, n),
                     "lat": np.degrees(np.arcsin(rng.uniform(-1, 1, n))), "lon": rng.uniform(-180, 180, n)})
angle = 2 * np.pi * data.hour / 24

data["load"] = np.cos(angle) + rng.normal(0, 0.2, n)
circle = gamfit.fit(data, "load ~ cyclic(hour, period=24)")
print(circle.predict({"hour": [0.0, 24.0]}))                # equal

data["heat"] = np.cos(angle) * data.h + rng.normal(0, 0.1, n)
cylinder = gamfit.fit(data, "heat ~ te(hour, h, period=[24, None])")

data["temperature"] = 30 * np.cos(np.radians(data.lat)) + rng.normal(0, 2, n)
globe = gamfit.fit(data, "temperature ~ sphere(lat, lon)")
print(globe.predict({"lat": [0.0, 80.0], "lon": [10.0, 10.0]}))
```

Always give the period. Data rarely reach both ends of the cycle, so the range of
the column is not the period. `sphere` reads degrees; add `radians=true` for
radians.

## Shapes in space

A closed curve or a surface in three dimensions is three models, one for each
coordinate, on the same angles. The picture shows noisy points on the left of each
pair and the fitted shape on the right.

![Six shapes recovered from noisy points: a knot, a loop, a cylinder, a sphere, a torus and a Möbius strip](images/geometric_shapes_demo.gif){ width="100%" }

[`scripts/geometric_shapes_demo.py`](https://github.com/SauersML/gam/blob/main/scripts/geometric_shapes_demo.py)
draws it.

If the *response* lives on a sphere or simplex, see
[Responses on manifolds](response-geometry.md).

"""Compositions that sum to one."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 300
x = rng.uniform(0, 4, n)
sand = 0.2 + 0.08 * np.sin(x) + rng.normal(0, 0.01, n)
silt = 0.3 + 0.08 * np.cos(x) + rng.normal(0, 0.01, n)
data = pd.DataFrame({"x": x, "sand": sand, "silt": silt, "clay": 1 - sand - silt})

model = gamfit.fit(
    data,
    "composition ~ s(x)",
    response_geometry="simplex",
    response_columns=["sand", "silt", "clay"],
)

print(model.predict(pd.DataFrame({"x": [0.5, 2.0, 3.5]})))  # every row sums to one

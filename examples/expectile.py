"""The low, middle and high part of a distribution, as expectiles that never cross."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 500
x = rng.uniform(0, 1, n)
data = pd.DataFrame({"x": x, "y": np.sin(2 * np.pi * x) + rng.normal(0, 0.1 + 0.4 * x)})

model = gamfit.fit(data, "y ~ s(x)", family="expectile", expectile_tau=[0.1, 0.5, 0.9])

print(model.predict(pd.DataFrame({"x": [0.25, 0.75]})))

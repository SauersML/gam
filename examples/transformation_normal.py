"""The whole conditional distribution of a skewed response."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 500
x = rng.uniform(0, 1, n)
data = pd.DataFrame({"x": x, "y": np.sin(2 * np.pi * x) + rng.gamma(2, 0.3, n)})

model = gamfit.fit(data, "y ~ s(x)", transformation_normal=True)

print(model.predict(pd.DataFrame({"x": [0.25, 0.75]}), interval=0.9, observation_interval=True).T)
print("scores should look standard normal:", np.std(model.transformation_score(data)))

"""Noise that changes with a covariate."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 500
x = rng.uniform(0, 1, n)
data = pd.DataFrame({"x": x, "y": np.sin(2 * np.pi * x) + rng.normal(0, 0.1 + 0.4 * x)})

model = gamfit.fit(data, "y ~ s(x)", noise_formula="s(x)")

print(model.summary())
bands = model.predict(data, interval=0.9, observation_interval=True)
print("coverage", data.y.between(bands["observation_lower"], bands["observation_upper"]).mean())

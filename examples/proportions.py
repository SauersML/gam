"""Proportions strictly between 0 and 1: beta regression."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 400
x = rng.uniform(0, 1, n)
mean = 1 / (1 + np.exp(-2 * np.sin(2 * np.pi * x)))
data = pd.DataFrame({"x": x, "share": rng.beta(20 * mean, 20 * (1 - mean))})

model = gamfit.fit(data, "share ~ s(x)", family="beta")

print(model.summary())
print(model.summary().basis_checks)
print(model.predict(pd.DataFrame({"x": [0.25, 0.75]}), interval=0.95).T)

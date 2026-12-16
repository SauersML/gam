"""A continuous response: two smooths and a group effect."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 400
data = pd.DataFrame({"x": rng.uniform(0, 10, n), "z": rng.uniform(0, 1, n), "site": rng.choice(["A", "B", "C"], n)})
data["y"] = np.sin(data.x) + data.z**2 + (data.site == "B") + rng.normal(0, 0.3, n)

model = gamfit.fit(data, "y ~ s(x) + s(z) + group(site)")

print(model.summary())
print(model.summary().basis_checks)

new = pd.DataFrame({"x": [2.5, 7.5], "z": [0.5, 0.5], "site": ["A", "B"]})
print(model.predict(new, interval=0.95, observation_interval=True).T)

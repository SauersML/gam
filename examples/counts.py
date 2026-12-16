"""Counts with an exposure: Poisson, then negative binomial for extra variation."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 600
data = pd.DataFrame({"x": rng.uniform(0, 1, n), "years": rng.uniform(0.5, 3, n)})
mean = data.years * np.exp(1 + np.sin(2 * np.pi * data.x))
data["visits"] = rng.negative_binomial(2, 2 / (2 + mean))
data["log_years"] = np.log(data.years)

for family in ["poisson", "negative-binomial"]:
    model = gamfit.fit(data, "visits ~ s(x, k=10)", family=family, offset="log_years")
    check = model.summary().basis_checks[0]
    print(f"{family}: edf={check['edf']:.1f}, basis check p={check['p_value']}")

new = pd.DataFrame({"x": [0.25, 0.75], "log_years": [0.0, 0.0]})
print(model.predict(new, interval=0.95).T)  # visits per year

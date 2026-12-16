"""Positive responses: Gamma, inverse Gaussian, and Tweedie when zeros occur."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 600
x = rng.uniform(0, 1, n)
mean = np.exp(np.sin(2 * np.pi * x))
data = pd.DataFrame({
    "x": x,
    "cost": rng.gamma(5, mean / 5),
    "duration": rng.wald(mean, 20),
    "claim": np.where(rng.uniform(size=n) < 0.3, 0, rng.gamma(2, mean / 2)),
})
new = pd.DataFrame({"x": [0.25, 0.75]})

for response, options in {
    "cost": {"family": "gamma", "link": "log"},
    "duration": {"family": "inverse-gaussian", "link": "log"},
    "claim": {"family": "tweedie(p=1.5)"},
}.items():
    model = gamfit.fit(data, f"{response} ~ s(x)", **options)
    print(response, model.summary().basis_checks[0]["p_value"], model.predict(new))

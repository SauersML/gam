"""A risk score whose effect grows with age."""

import numpy as np
import pandas as pd
from scipy.stats import norm

import gamfit

rng = np.random.default_rng(0)
n = 800
data = pd.DataFrame({"age": rng.uniform(40, 70, n), "score": rng.normal(0, 1, n)})
index = -0.5 + 0.03 * (data.age - 55) + (0.3 + 0.03 * (data.age - 40)) * data.score
data["case"] = (rng.uniform(size=n) < norm.cdf(index)).astype(float)

model = gamfit.fit(
    data,
    "case ~ s(age)",
    family="bernoulli-marginal-slope",
    z_column="score",
    slope_formula="s(age)",
)

new = pd.DataFrame({"age": [45.0, 45.0, 65.0, 65.0], "score": [-1.0, 1.0, -1.0, 1.0]})
print(new.assign(risk=model.predict(new)))

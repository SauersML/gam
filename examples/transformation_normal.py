"""The whole conditional distribution of a skewed response."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 200
x = rng.uniform(0, 1, n)
data = pd.DataFrame({"x": x, "y": 2 * x + rng.gamma(2, 0.3, n)})

model = gamfit.fit(data, "y ~ x", family="transformation-normal")

new = pd.DataFrame({"x": [0.25, 0.75]})
print("mean", model.predict(new))
print("5%, 50% and 95% quantiles")
print(np.quantile(model.sample_replicates(new, 2000), [0.05, 0.5, 0.95], axis=0))
print("scores should look standard normal:", np.std(model.transformation_score(data)))

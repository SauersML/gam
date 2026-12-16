"""A continuous response with outliers."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 400
x = rng.uniform(0, 1, n)
data = pd.DataFrame({"x": x, "y": np.sin(2 * np.pi * x) + 0.2 * rng.standard_t(2, n)})

model = gamfit.fit(data, "y ~ s(x)", family="student-t")

print(model.summary())
print("scale", model.student_t_sigma, "degrees of freedom", model.student_t_nu)
print(model.predict(pd.DataFrame({"x": [0.25, 0.75]})))

"""A yes/no response. The label that sorts last ("yes") is the event."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 600
data = pd.DataFrame({"age": rng.uniform(20, 80, n), "smoker": rng.choice(["no", "yes"], n)})
risk = 1 / (1 + np.exp(-(-1 + 0.002 * (data.age - 50) ** 2 + (data.smoker == "yes"))))
data["case"] = np.where(rng.uniform(size=n) < risk, "yes", "no")

model = gamfit.fit(data, "case ~ s(age) + smoker", family="binomial")

print(model.summary())
print(model.summary().basis_checks)

new = pd.DataFrame({"age": [30, 70], "smoker": ["no", "yes"]})
print(model.predict(new, interval=0.95).T)  # P(case == "yes")

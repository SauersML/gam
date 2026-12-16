"""Time to event with delayed entry and censoring."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 500
data = pd.DataFrame({"entry": rng.uniform(0, 3, n), "age": rng.uniform(40, 80, n)})
time = data.entry + rng.exponential(10 * np.exp(-0.04 * (data.age - 60)))
censored = data.entry + rng.uniform(2, 25, n)
data["exit"] = np.minimum(time, censored)
data["event"] = (time <= censored).astype(float)

model = gamfit.fit(data, "Surv(entry, exit, event) ~ s(age)")

print(model.summary())
new = pd.DataFrame({"entry": [0.0, 0.0], "exit": [10.0, 10.0], "age": [50.0, 70.0]})
print(model.predict(new).survival_at([1, 5, 10]))

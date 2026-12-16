"""Two causes that compete: the probability of each by a given time."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 500
age = rng.uniform(40, 80, n)
relapse = rng.exponential(15 * np.exp(-0.04 * (age - 60)))
death = rng.exponential(25, n)
censored = rng.uniform(2, 25, n)
first = np.minimum(relapse, death)
data = pd.DataFrame({
    "entry": 0.0,
    "exit": np.minimum(first, censored),
    "cause": np.where(first > censored, 0.0, np.where(relapse < death, 1.0, 2.0)),
    "age": age,
})

model = gamfit.fit(data, "Surv(entry, exit, cause) ~ s(age)")

new = pd.DataFrame({"entry": [0.0, 0.0], "exit": [10.0, 10.0], "age": [50.0, 70.0]})
prediction = model.predict(new)
print("relapse by the last time", prediction.cif[:2, -1])
print("death by the last time", prediction.cif[2:, -1])

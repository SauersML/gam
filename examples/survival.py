"""Time to event with censoring: how long people live with a disease."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 400
age = rng.uniform(40, 80, n)
sex = rng.choice(["female", "male"], n)
days = 700 * rng.weibull(1.4, n) * np.exp(-0.02 * (age - 60) - 0.4 * (sex == "male"))
follow_up = rng.uniform(200, 1000, n)
data = pd.DataFrame({
    "time": np.minimum(days, follow_up),
    "dead": (days <= follow_up).astype(float),  # 0: still alive at the end of follow-up
    "age": age,
    "sex": sex,
})

# People observed only from some later time on? Write Surv(entry, exit, event).
model = gamfit.fit(data, "Surv(time, dead) ~ s(age) + sex")

print(model.summary())
print(model.predict(data.head(3)).survival_at([180, 365, 730]))  # a row per person

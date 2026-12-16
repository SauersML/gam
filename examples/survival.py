"""Time to event with censoring: survival with advanced lung cancer."""

import pandas as pd

import gamfit

# Time in days; status is 2 for a death and 1 for the end of follow-up.
data = pd.read_csv("https://vincentarelbundock.github.io/Rdatasets/csv/survival/cancer.csv")
data = data[["time", "status", "age", "sex"]]
data["dead"] = data.status - 1

# People observed only from some later time on? Write Surv(entry, exit, event).
model = gamfit.fit(data, "Surv(time, dead) ~ s(age) + sex")

print(model.summary())
print(model.predict(data.head(3)).survival_at([180, 365, 730]))  # a row per person

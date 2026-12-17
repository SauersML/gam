"""Three or more classes."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 500
x = rng.uniform(0, 3, n)
species = np.array(["ash", "birch", "cedar"])[np.clip((x + rng.normal(0, 0.5, n)).astype(int), 0, 2)]
data = pd.DataFrame({"x": x, "species": species})

model = gamfit.fit(data, "species ~ s(x)", family="multinomial")

print(model.classes_)
print(model.predict(pd.DataFrame({"x": [0.5, 1.5, 2.5]})))  # one probability per class

# Saving and loading

```python
import numpy as np
import gamfit

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 300)
train = {"x": x, "y": np.sin(x) + rng.normal(0, 0.3, 300)}
model = gamfit.fit(train, "y ~ s(x)")

model.save("model.gam")
model = gamfit.load("model.gam")

blob = model.dumps()          # the same content as bytes
model = gamfit.loads(blob)
```

A loaded model does everything the fitted one did, and gives identical
predictions. Python and the command line read each other's files.

**What is in the file.** The formula, the basis and penalty of each term, the
coefficients and their covariance, and the column types. Training rows are not
stored, with one exception: a multinomial model keeps its design matrix, class
labels and weights, because its posterior mean needs them. Treat that file as you
would treat the data.

**Versions.** A file loads only in a gamfit version with the same file format.
Otherwise loading stops with an error that names both versions. For long-term
use, keep the gamfit version next to the file, or refit after an upgrade.

**Posterior draws** have no file format of their own. Save
`posterior.to_numpy()`, or call `model.sample(...)` again with the same seed.

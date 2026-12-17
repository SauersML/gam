# scikit-learn

`pip install "gamfit[sklearn]"` gives two estimators that work in pipelines and
cross-validation.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from gamfit.sklearn import GAMClassifier, GAMRegressor

rng = np.random.default_rng(0)
X = pd.DataFrame({"x": rng.uniform(0, 10, 300), "z": rng.uniform(0, 1, 300)})
y = np.sin(X.x) + X.z + rng.normal(0, 0.3, 300)

regressor = GAMRegressor(formula="y ~ s(x) + s(z)").fit(X, y)
print(regressor.predict(X)[:3])
print(cross_val_score(GAMRegressor(), X, y, cv=5, scoring="r2"))
```

- Without a formula the estimator fits `y ~ .`, one term per column. The formula
  it used is in `formula_`.
- The arguments are `formula`, `family`, `offset` and `options`, which holds any other
  argument of `gamfit.fit`: `GAMClassifier(options={"link": "probit"})`. Pass row weights
  to `fit(X, y, sample_weight=w)`.
- `regressor.model_` is the full gamfit model, with intervals, plots and sampling.
- Columns of a plain NumPy array are named `x0`, `x1`, ...

## Classification {#gamclassifier}

```python
labels = np.where(X.x + rng.normal(0, 2, 300) > 5, "yes", "no")
classifier = GAMClassifier(formula="y ~ s(x)").fit(X, labels)

print(classifier.classes_)                 # ['no' 'yes']
print(classifier.predict_proba(X)[:3])     # one column per class, in that order
print(classifier.metrics(X, labels))       # AUC, Brier score, log loss, ...
```

With two classes, the last label in sorted order is the event. With three or more,
the estimator fits one multinomial model.

## Pipelines

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pipeline = make_pipeline(StandardScaler(), GAMRegressor(formula="y ~ s(x0) + s(x1)"))
pipeline.fit(X.to_numpy(), y)
```

## No grid search

REML sets every smoothing parameter inside `fit`, so there is nothing to tune. To
choose between formulas, compare the fitted models:

```python
import gamfit

formulas = ["y ~ s(x)", "y ~ s(x) + z", "y ~ s(x) + s(z)"]
fits = [GAMRegressor(formula=f).fit(X, y).model_ for f in formulas]
print(gamfit.compare_models(fits, names=formulas)["winner"])
```

Survival models have no estimator, because they predict a curve per person. Use
`gamfit.fit`.

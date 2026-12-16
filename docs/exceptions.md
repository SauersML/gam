# Exceptions

Every failure has one of five categories, and `gamfit.errors` has one class for
each. The class follows from the engine's typed error, never from its message,
and the CLI exits with the code of the same category.

```
Exception
├── GamfitError
│   ├── FormulaError(GamfitError, ValueError)
│   │   └── ColumnNotFoundError
│   ├── DataError(GamfitError, ValueError)
│   │   └── SchemaMismatchError
│   ├── ConvergenceError(GamfitError, RuntimeError)
│   ├── NotFittedError(GamfitError, ValueError, AttributeError)
│   └── InternalError(GamfitError, RuntimeError)
└── ImportError
    └── RustExtensionUnavailableError
```

| Class | CLI exit code | Meaning |
| --- | --- | --- |
| `FormulaError` | 2 | The request is wrong: formula syntax, an unknown term or option, a missing column, a term applied to a column of the wrong kind. Fix the call. |
| `DataError` | 3 | The request is well formed but the data cannot support it: separation, rank deficiency, a missing or non-finite value, new rows that do not match the fitted model. Fix the data or simplify the model. |
| `ConvergenceError` | 4 | A valid problem whose numerical solve did not finish. Simplify or reparameterize the model. |
| `NotFittedError` | 5 | A method that needs a fitted model was called on a `gamfit.sklearn` estimator before `fit`. |
| `InternalError` | 70 | The engine broke its own contract. This is a bug; please report it. |

`NotFittedError` has the bases of scikit-learn's `NotFittedError`, so
scikit-learn accepts it as its own. `RustExtensionUnavailableError` means that
the compiled extension `gamfit._rust` failed to load, as in a source checkout
that was never built.

The checks that gamfit makes before it calls the engine use the same classes.
An argument of the wrong type is a plain `TypeError`, a missing key a plain
`KeyError`. The scikit-learn estimators raise the plain `ValueError` that
scikit-learn's conventions ask for.

## Which failure it was

A message that the user can act on ends with a `help:` line. Code can read
attributes:

- `variant`: the engine error that was raised, such as
  `EstimationError::StartupSeedsRefused`.
- `category`: what kind of failure stopped a fit: `convergence`,
  `startup_seeds` (no start was admissible, so no search ran), `numerical` (a
  factorization or a root solve failed), `integration` (a quadrature missed its
  tolerance), `input`, `invariant` or `unclassified`.

Both are `None` where there is nothing to name, as when the Python layer refused
an argument.

A fit that ended on a coefficient solve without a certificate also has
`carrying_block` (the block with the largest unresolved residual), `cycles`,
`cycle_budget`, `kkt_residual`, `kkt_tol` and `terminal_reason`.

```python
import numpy as np
import gamfit

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 300)
df = {"x": x, "y": np.sin(x) + rng.normal(0, 0.3, 300)}

try:
    model = gamfit.fit(df, "y ~ s(x)")
except gamfit.errors.ConvergenceError as e:
    print(e.category, e.variant)
    raise
```

## Columns and cells

`ColumnNotFoundError` names a column of the formula that the table does not
have. Its attributes are `column`, `role`, `available`, `similar` and `tsv_hint`.

A numeric term on a column of strings, such as `s(g)` or `te(x, g)`, is a
`FormulaError`. The message names the column, its first non-numeric value and
the row, and lists the terms that take a factor.

```python
import gamfit

df = {"x": [1.0, 2.0, 3.0], "y": [1.1, 1.9, 3.2]}
try:
    gamfit.fit(df, "y ~ s(z)")
except gamfit.errors.ColumnNotFoundError as e:
    print(e.column, e.available)  # z ['x', 'y']
```

`SchemaMismatchError` means that new rows lack a column the model needs, or hold
labels where it was fit on numbers. A cell that cannot be predicted from is
another `DataError`: a missing or infinite value, a missing label, or a level of
a fixed factor (`g`, `factor(g)`) that the model never saw. The message names the
column, the row and the level. A random effect `group(g)` predicts for a new
level instead of raising.

`Model.check(data)` lists such problems without raising:

```python
import gamfit
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
train = pd.DataFrame({"x": rng.uniform(0, 10, 300), "site": rng.choice(["A", "B", "C"], 300)})
train["y"] = np.sin(train.x) + (train.site == "B") + rng.normal(0, 0.3, 300)
model = gamfit.fit(train, "y ~ s(x) + group(site)")

check = model.check(pd.DataFrame({"x": [1.5, 2.5]}))  # no "site" column
for issue in check.issues:
    print(issue.kind, issue.column, issue.message)
# missing_column site missing required column 'site'
```

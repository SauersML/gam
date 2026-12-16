# Errors

Every error from gamfit says what is wrong and what to change. They all derive
from `gamfit.errors.GamfitError`, and there are five kinds:

| Class | What happened | What to do |
| --- | --- | --- |
| `FormulaError` | The formula, an option or a column name is wrong. | Fix the call. |
| `DataError` | The data cannot support the model: missing values, separation, too few rows. | Fix the data or simplify the model. |
| `ConvergenceError` | The fit did not converge. No model is returned. | Simplify the model; see below. |
| `NotFittedError` | A scikit-learn estimator was used before `fit`. | Call `fit` first. |
| `InternalError` | A bug in gamfit. | [Report it](https://github.com/SauersML/gam/issues), please. |

`FormulaError` and `DataError` are also `ValueError`, and `ConvergenceError` is also
a `RuntimeError`.

```python
import gamfit

data = {"x": [1.0, 2.0, 3.0, 4.0], "y": [1.1, 1.9, 3.2, 3.9]}
try:
    gamfit.fit(data, "y ~ s(X)")
except gamfit.errors.ColumnNotFoundError as error:
    print(error)
    print(error.column, error.similar)
```

## When a fit does not converge

The message names the part of the model that failed. In rough order, try:

1. Remove terms until it fits, then add them back one at a time.
2. Look for a covariate that separates the outcome, a level with one or two rows,
   or two columns that carry the same information.
3. Use the default link instead of a learned one, and leave out explicit `k=`.
4. For survival models, try a parametric `baseline_target=`.

If a small, clean dataset still fails, please open an issue with the message.

## Handling errors in code

Catch the class, not the text. More specific classes exist where a program may
want to react differently:

| Class | Raised when |
| --- | --- |
| `ColumnNotFoundError` | A formula names a column that is not in the data. Has `column`, `available` and `similar`. |
| `SchemaMismatchError` | New data lack a column or have the wrong type. `model.check(new)` lists every problem. |
| `PredictInputError` | A cell of the new data is missing, infinite or a level never seen. |
| `PerfectSeparationError` | A covariate predicts a binary outcome perfectly. |
| `ModelOverparameterizedError` | More coefficients than the rows can determine. |
| `FitConvergenceError` | The smoothing or coefficient search stopped early. |

`category`, `variant`, `causes` and `fields` on a fit error hold the same
information as the message in a form a program can read. All classes are in
`gamfit.errors`.

`RustExtensionUnavailableError`, an `ImportError`, means the compiled part of
gamfit did not load. Reinstall with `pip install --force-reinstall gamfit`.

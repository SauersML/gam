# Input data

`gamfit.fit` and `model.predict` take any of these tables:

| Input | Column names |
| --- | --- |
| pandas or polars `DataFrame`, pyarrow `Table` | its own |
| dict of columns | the keys |
| list of dicts | the keys; every row needs every key |
| 2-D NumPy array or list of rows | `x0`, `x1`, ... |

NumPy is the only required dependency. The other libraries are used only when you
pass their tables.

## Column types

- A numeric or boolean column is numeric.
- A column holding any string, or a pandas categorical, is a factor. Labels such
  as `"0"` and `"1"` stay labels.
- To treat a numeric column as a factor, write `factor(year)` or `group(year)` in
  the formula. It is then a factor in the whole fit, so `s(x, by=year)` and
  `x:year` have a curve and a slope per year. `3` and `3.0` are the same level.
- If another term needs its numbers, as in `s(year) + group(year)` or
  `year + group(year)`, the column stays numeric: a trend, and an effect per year
  around it. With such a column `s(x, by=year)` and `x:year` could mean either, and
  are refused. Add a second column with the years as text for the groups.
- Dates, times and complex numbers are refused in the columns the model uses.
  Turn them into numbers first.

## Missing values

`NaN`, infinite, `None` and empty cells are refused in the columns the formula
uses, with the column and row in the message. Other columns may hold anything.
gamfit does not impute, so drop or fill those rows first:

```python
import numpy as np
import pandas as pd
import gamfit

rng = np.random.default_rng(0)
data = pd.DataFrame({"x": rng.uniform(0, 10, 300)})
data["y"] = np.sin(data.x) + rng.normal(0, 0.3, 300)
data.loc[5, "x"] = np.nan

model = gamfit.fit(data.dropna(subset=["x", "y"]), "y ~ s(x)")
```

## New data

Prediction data needs the columns the formula reads; the response is optional.
`model.check(new)` lists what is missing or has the wrong type without raising:

```python
problems = model.check(pd.DataFrame({"z": [1.0]}))
print(problems.ok)
for issue in problems.issues:
    print(issue.kind, issue.column, issue.message)
```

A NumPy array has no column names. A model that was fitted on a named table reads
its columns as the predictors, in the order of the training table.

A level never seen in training is an error for `site` and `factor(site)`. For
`group(site)` it is predicted at the average of the groups.

## What you get back

`predict` returns a 1-D array of means. It returns a table when you ask for
`interval=`, `id_column=` or `return_type=`; the table has the type of your input
unless `return_type=` says `"dict"`, `"numpy"`, `"pandas"`, `"polars"` or
`"pyarrow"`.

```python
new = pd.DataFrame({"patient": ["P1", "P2"], "x": [1.5, 2.5]})
print(model.predict(new, interval=0.95, id_column="patient"))
```

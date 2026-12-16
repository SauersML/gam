# Threads and GPUs

## Threads

gamfit uses every CPU it is allowed to use, including inside containers and
cluster jobs with a CPU limit. To change that, set `RAYON_NUM_THREADS` before the
process starts:

```bash
RAYON_NUM_THREADS=4 python train.py
```

Results do not depend on the number of threads.

If you run many fits in parallel yourself, with joblib or `n_jobs=-1`, give each
process one thread:

```bash
RAYON_NUM_THREADS=1 python search.py
```

A few matrix products use a second pool of at most four threads. To keep a
process on exactly one core, also set `MATMUL_NUM_THREADS=1`.

## GPUs

On Linux x86_64 with an NVIDIA card, install the CUDA libraries:

```bash
pip install "gamfit[cuda]"
```

gamfit then uses the GPU for large problems and the CPU for the rest. Set the
choice yourself with `config`:

```python
import numpy as np
import gamfit

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 300)
data = {"x": x, "y": np.sin(x) + rng.normal(0, 0.3, 300)}

model = gamfit.fit(data, "y ~ s(x)", config={"gpu": "off"})
```

| Value | Meaning |
| --- | --- |
| `"auto"` | Use a GPU if there is one and it helps. The default. |
| `"off"` | Never look for one. Use this if the driver is broken. |
| `"required"` | Stop with an error if the GPU cannot be used. |

With `"auto"` the choice depends on timing, so the last digits of a result can
differ between runs. `"off"` and `"required"` are repeatable.

## Making a fit faster

- Fewer basis functions: an explicit `k=` on `matern`, `duchon` and `te` terms.
- Turn on the log (`-v`, or the `gamfit` logger) to see where the time goes.

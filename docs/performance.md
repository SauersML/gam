# Threads and speed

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

## Making a fit faster

- Fewer basis functions: an explicit `k=` on `matern`, `duchon` and `te` terms.
- Turn on the log (`-v`, or the `gamfit` logger) to see where the time goes.

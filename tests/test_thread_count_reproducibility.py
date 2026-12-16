"""A fit from Python has the same bits with every number of threads, as the one in Rust has.

``thread_count_reproducibility.rs`` has the other families. The 40,000 rows are its wide case:
with fewer rows nothing runs in parallel.
"""

from __future__ import annotations

import os
import subprocess
import sys

PROGRAM = """
import gamfit
import numpy as np

row = np.arange(40_000)
x1, x2, x3 = (-2.4 + 4.8 * ((row * step) % row.size) / row.size for step in (1, 7919, 104729))
mean = np.sin(2.1 * x1) + 0.5 * x2 * x2 - 0.3 * np.cos(1.7 * x3)
data = {"y": mean + 0.07 * ((row * 37 % 17) - 8.0), "x1": x1, "x2": x2, "x3": x3}
model = gamfit.fit(data, "y ~ s(x1, k=12) + s(x2, k=12) + s(x3, k=12)", family="gaussian")
summary = model.summary()
coefficients = summary.coefficients_frame()["estimate"]
for value in [*coefficients, *summary.lambdas, summary.log_likelihood]:
    print(float(value).hex())
"""


def test_the_number_of_threads_does_not_change_a_bit() -> None:
    one, eight = (
        subprocess.run(
            [sys.executable, "-c", PROGRAM],
            env={**os.environ, "RAYON_NUM_THREADS": threads},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        for threads in ("1", "8")
    )
    assert len(one) > 30 and one == eight

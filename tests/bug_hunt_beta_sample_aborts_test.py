"""``gam sample`` succeeds on a beta-regression model and returns draws with a
finite mean and a positive spread. It used to abort for want of a sampler.
"""

from __future__ import annotations

import csv
import math
import os
import subprocess
import tempfile

import numpy as np
import pytest

GAM_BIN = os.path.join(os.path.dirname(__file__), "..", "target", "release", "gam")

pytestmark = pytest.mark.skipif(
    not os.path.exists(GAM_BIN),
    reason="release `gam` CLI binary not built (target/release/gam absent)",
)


def _write_csv(path: str, cols: dict[str, np.ndarray]) -> None:
    keys = list(cols)
    n = len(cols[keys[0]])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            w.writerow([cols[k][i] for k in keys])


def test_beta_sample_returns_draws_with_spread() -> None:
    # A plain, well-identified Beta GLM (no smooth needed to exhibit the bug).
    rng = np.random.default_rng(424242)
    n = 800
    x = rng.uniform(-2.0, 2.0, n)
    mu = 1.0 / (1.0 + np.exp(-(0.3 + 1.1 * x)))
    phi_true = 25.0
    y = np.clip(rng.beta(mu * phi_true, (1.0 - mu) * phi_true), 1e-4, 1.0 - 1e-4)

    with tempfile.TemporaryDirectory() as d:
        data = os.path.join(d, "beta.csv")
        model = os.path.join(d, "beta.gam")
        draws = os.path.join(d, "beta.posterior.csv")
        _write_csv(data, {"y": y, "x": x})

        fit = subprocess.run(
            [GAM_BIN, "fit", data, "y ~ x", "--family", "beta", "--out", model],
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert fit.returncode == 0, f"beta fit failed:\n{fit.stdout}\n{fit.stderr}"

        samp = subprocess.run(
            [GAM_BIN, "sample", model, data, "--out", draws, "--samples", "200"],
            capture_output=True,
            text=True,
            timeout=600,
        )

        assert samp.returncode == 0, (
            f"gam sample failed on a beta model:\n{samp.stdout}\n{samp.stderr}"
        )
        assert os.path.exists(draws), "no posterior draws written"

        # The draws must be a real, finite posterior sample.
        with open(draws) as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = [r for r in reader if r]
        assert len(header) >= 1, "posterior draws have no coefficient columns"
        assert len(rows) >= 200, f"expected >=200 posterior draws, got {len(rows)}"
        cols = list(zip(*[[float(v) for v in r] for r in rows]))
        max_var = 0.0
        for j, col in enumerate(cols):
            assert all(math.isfinite(v) for v in col), f"non-finite draw in column {j}"
            mean = sum(col) / len(col)
            assert math.isfinite(mean), f"non-finite posterior mean in column {j}"
            var = sum((v - mean) ** 2 for v in col) / len(col)
            max_var = max(max_var, var)
        assert max_var > 0.0, (
            "degenerate posterior: every coefficient draw column has zero variance"
        )

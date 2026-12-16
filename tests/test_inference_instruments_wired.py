"""The certified GLM full-conformal set (#942) through ``gamfit.inference``."""

from __future__ import annotations

import numpy as np
import pytest

gamfit = pytest.importorskip("gamfit")
pytest.importorskip("gamfit._rust")


def test_glm_full_conformal_reaches_python_with_the_route_engine() -> None:
    # #942: the public instrument is the certified engine of the predict route.
    rng = np.random.default_rng(7)
    n = 60
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-x[:, 1]))).astype(float)
    out = gamfit.inference.glm_full_conformal(
        x, y, np.eye(2), np.array([1.0, 0.6]), "bernoulli", 0.2
    )
    assert out["alpha"] == 0.2
    assert out["set_kind"] == "conservative_enclosure"
    pieces = [tuple(piece) for piece in out["intervals"]]
    for lo, hi in pieces:
        # Bernoulli pieces are integer runs inside the support {0, 1}.
        assert 0.0 <= lo <= hi <= 1.0
        assert lo in (0.0, 1.0) and hi in (0.0, 1.0)
    assert pieces == sorted(pieces)

    counts = rng.poisson(3.0, size=n).astype(float)
    with pytest.raises(ValueError, match="theta"):
        gamfit.inference.glm_full_conformal(
            x, counts, np.eye(2), np.array([1.0, 0.0]), "negative_binomial", 0.2
        )
    with pytest.raises(ValueError, match="theta"):
        gamfit.inference.glm_full_conformal(
            x, counts, np.eye(2), np.array([1.0, 0.0]), "poisson", 0.2, theta=2.0
        )

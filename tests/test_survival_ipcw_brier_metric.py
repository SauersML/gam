"""The Brier score of survival curves reaches Python under its own name (#1563). Under censoring it
is tested in Rust, beside ``ipcw_brier_score``."""

import numpy as np
import pytest

import gamfit._rust as _rust


def test_without_censoring_the_score_is_a_mean_square() -> None:
    time, grid = np.array([2.0, 8.0, 5.0, 3.0]), np.array([0.0, 1.0, 2.0, 4.0])
    falling = grid / grid[-1]
    curves = 1.0 - np.outer(1.0 - np.array([0.3, 0.7, 0.6, 0.2]), falling)
    null = np.tile(1.0 - 0.5 * falling, (4, 1))

    def score(curves: np.ndarray) -> float:
        squares = np.mean((curves - (time[:, None] > grid)) ** 2, axis=0)
        return float(np.sum(np.diff(grid) * (squares[1:] + squares[:-1]) / 2.0) / grid[-1])

    result = _rust.survival_lifted_metrics_from_predictions(
        time.tolist(), [1.0] * 4, grid.tolist(), curves, null
    )
    assert result["brier"] == pytest.approx(score(curves), rel=1e-12)
    assert result["lifted_brier"] == pytest.approx(1.0 - score(curves) / score(null), rel=1e-12)
    # This one went by the name of the Brier score before.
    assert abs(result["hazard_quadratic_score"] - result["brier"]) > 1e-3

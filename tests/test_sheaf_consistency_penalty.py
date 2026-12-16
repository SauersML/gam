"""``gamfit.penalties.SheafConsistencyPenalty`` against its definition."""

from __future__ import annotations

import numpy as np
import pytest

from gamfit.penalties import SheafConsistencyPenalty


def test_it_is_half_the_weighted_squared_disagreement() -> None:
    rng = np.random.default_rng(7)
    edges = [(0, 1), (1, 2)]
    tail, head = rng.normal(size=(2, 4, 3))[:, :3], rng.normal(size=(2, 4, 3))[:, :3]
    t, v = rng.normal(size=(2, 3, 3))
    sheaf = SheafConsistencyPenalty(edges, [(tail[0], head[0]), tail[1]], weight=0.3)
    # The whole map t -> disagreements as one matrix; the second edge has no head map.
    delta = np.zeros((6, 9))
    delta[:3, :3], delta[:3, 3:6] = tail[0], -head[0]
    delta[3:, 3:6], delta[3:, 6:] = tail[1], -np.eye(3)
    hessian = 0.3 * delta.T @ delta
    value, grad = sheaf.value_grad(t)
    assert value == pytest.approx(0.5 * t.ravel() @ hessian @ t.ravel(), rel=1e-12)
    np.testing.assert_allclose(grad.ravel(), hessian @ t.ravel(), atol=1e-12)
    np.testing.assert_allclose(sheaf.hvp(t, v).ravel(), hessian @ v.ravel(), atol=1e-12)


def test_rows_of_unequal_length_are_stacked() -> None:
    a = np.array([[1.0, 2.0]])
    sheaf = SheafConsistencyPenalty([(0, 1)], [a], weight=2.0, stalk_dims=[2, 1])
    assert sheaf(np.array([1.0, 1.0, 3.0])) == pytest.approx(0.0, abs=1e-12)
    assert sheaf(np.array([1.0, 1.0, 0.0])) == pytest.approx(9.0)
    with pytest.raises(ValueError, match="the stalks hold 3 values, the block 4"):
        sheaf(np.zeros(4))


def test_harmonic_modes_of_two_separate_pairs() -> None:
    # Within each pair the two rows must be equal, which leaves two free values per pair.
    sheaf = SheafConsistencyPenalty([(0, 1), (2, 3)], [np.eye(2), np.eye(2)])
    assert sheaf.harmonic_modes((4, 2)) == 4

"""Transport costs and the entropic Wasserstein barycenter."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._binding import rust_module
from ._exceptions import FormulaError
from ._frame import call, to_numpy

__all__ = ["circular_cost", "euclidean_cost", "geodesic_sphere_cost", "sinkhorn_barycenter"]


def circular_cost(m: int) -> np.ndarray:
    """The squared distances between ``m`` points on a cycle: ``min(|i - j|, m - |i - j|)**2``."""
    return rust_module().sinkhorn_circular_cost(m)


def euclidean_cost(points: Any) -> np.ndarray:
    """The squared Euclidean distances between the rows of ``points``."""
    return rust_module().sinkhorn_euclidean_cost(to_numpy(points))


def geodesic_sphere_cost(directions: Any) -> np.ndarray:
    """The squared great-circle distances between unit vectors in ``R^3``, one per row.

    A row may miss unit length by up to ``1e-6``, and is scaled to it.
    """
    return rust_module().sinkhorn_geodesic_sphere_cost(to_numpy(directions))


def sinkhorn_barycenter(atoms: Any, weights: Any = None, cost: Any = None, eps: float = 0.01) -> Any:
    """The entropic Wasserstein barycenter of distributions on one support.

    Parameters
    ----------
    atoms : (K, M) array
        One non-negative distribution per row; each is scaled to sum to one. NumPy, torch or
        JAX; the result is of the same kind, and torch and JAX can differentiate it with
        respect to ``atoms`` and ``weights``.
    weights : (K,) array, optional
        How much each distribution counts, scaled to sum to one. Equal by default.
    cost : (M, M) array, optional
        The cost of moving mass between support points. The default is
        ``circular_cost(M)``.
    eps : float, default 0.01
        The strength of the entropic regularization. ``max(cost) / eps`` must stay below
        ``2**53``; past that the largest exponent is no longer exact to one unit.

    Returns
    -------
    (M,) array
        A probability vector.

    Notes
    -----
    The projections run in the log domain until their fixed point is certified to working
    precision. A solve that stops making progress before that raises. The gradient is the
    adjoint of that fixed point (Benamou, Carlier, Cuturi, Nenna, Peyre, SIAM J. Sci. Comput.
    2015).
    """
    shape = tuple(atoms.shape) if hasattr(atoms, "shape") else np.shape(atoms)
    if len(shape) != 2:
        raise FormulaError(f"atoms must have shape (K, M), not {shape}")
    count, size = shape
    weights = np.full(count, 1.0 / count) if weights is None else weights
    ground = circular_cost(size) if cost is None else to_numpy(cost)
    rust = rust_module()

    def vjp(cotangent: Any, atoms: Any, weights: Any) -> Any:
        return call(
            lambda cotangent, atoms, weights: rust.sinkhorn_barycenter_vjp(
                atoms, weights, ground, eps, cotangent
            ),
            cotangent, atoms, weights, shape=[(count, size), (count,)],
        )

    return call(
        lambda atoms, weights: rust.sinkhorn_barycenter_forward(atoms, weights, ground, eps),
        atoms, weights, shape=(size,), vjp=vjp,
    )

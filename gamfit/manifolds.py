"""Riemannian manifolds: exponential and logarithm maps, metrics and distances.

Points and tangent vectors are arrays of one point, ``(d,)``, or of one point per row,
``(n, d)``, in NumPy, torch or JAX. Matrices are flattened row by row. torch and JAX can
differentiate ``exp``; the engine has no derivative of the other maps, and a gradient through
one of them is refused.

>>> from gamfit.manifolds import Circle, Sphere, Spd
>>> Circle().dimension, Sphere(intrinsic_dim=2).dimension, Spd(n=3).dimension
(1, 2, 6)
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np

from ._binding import rust_module
from ._exceptions import FormulaError
from ._frame import call

__all__ = [
    "Circle",
    "Euclidean",
    "Grassmann",
    "Manifold",
    "Poincare",
    "Product",
    "Spd",
    "Sphere",
    "Stiefel",
    "Torus",
]


def _shape(array: Any) -> tuple[int, ...]:
    shape = tuple(array.shape) if hasattr(array, "shape") else np.shape(array)
    if len(shape) not in (1, 2):
        raise FormulaError(f"expected one point (d,) or one point per row (n, d), not {shape}")
    return shape


def _on_rows(
    function: Callable[..., Any],
    *arrays: Any,
    shape: Any,
    vjp: Callable[..., Any] | None = None,
) -> Any:
    """``function`` of arrays with one point per row, applied to rows or to single points."""

    def run(*inputs: np.ndarray) -> Any:
        result = function(*map(np.atleast_2d, inputs))
        if isinstance(shape, list):
            return tuple(array.reshape(one) for array, one in zip(result, shape))
        return result.reshape(shape)

    return call(run, *arrays, shape=shape, vjp=vjp)


@lru_cache(maxsize=32)
def _manifold(description: str) -> Any:
    return rust_module()._Manifold(description)


class Manifold:
    """What every manifold can do."""

    def __init__(self, **description: Any) -> None:
        self._description = description
        engine = self._engine()
        #: The dimension of the manifold.
        self.dimension: int = engine.dimension
        #: The length of a point.
        self.ambient_dim: int = engine.ambient_dimension

    def _engine(self) -> Any:
        return _manifold(json.dumps(self._description))

    def __repr__(self) -> str:
        fields = (f"{key}={value!r}" for key, value in self._description.items() if key != "kind")
        return f"{type(self).__name__}({', '.join(fields)})"

    def exp(self, p: Any, v: Any) -> Any:
        """The end of the geodesic that starts at ``p`` with the velocity ``v``."""
        engine = self._engine()

        def vjp(cotangent: Any, p: Any, v: Any) -> Any:
            return _on_rows(engine.exp_vjp, p, v, cotangent, shape=[_shape(p), _shape(v)])

        return _on_rows(engine.exp, p, v, shape=_shape(p), vjp=vjp)

    def log(self, p: Any, q: Any) -> Any:
        """The velocity ``v`` with ``exp(p, v) == q``."""
        return _on_rows(self._engine().log, p, q, shape=_shape(p))

    def distance(self, p: Any, q: Any) -> Any:
        """The length of the geodesic from ``p`` to ``q``."""
        return _on_rows(self._engine().distance, p, q, shape=_shape(p)[:-1])

    def metric(self, p: Any) -> Any:
        """The metric tensor at each point, on the coordinates of a point."""
        return _on_rows(self._engine().metric, p, shape=(*_shape(p), self.ambient_dim))

    def geodesic(self, p: Any, q: Any, t: Any) -> Any:
        """The point on the way from ``p`` (``t = 0``) to ``q`` (``t = 1``).

        ``t`` is one number, or an array with one number per row of ``p``.
        """
        return self.exp(p, (t[:, None] if np.ndim(t) else t) * self.log(p, q))


class Euclidean(Manifold):
    """The flat space ``R^d``."""

    def __init__(self, dim: int = 1) -> None:
        super().__init__(kind="euclidean", dim=dim)


class Circle(Manifold):
    """The circle, with the angle in radians as its one coordinate. ``exp`` returns an angle
    in ``[-pi, pi)``."""

    def __init__(self) -> None:
        super().__init__(kind="circle")


class Sphere(Manifold):
    """The sphere ``S^n`` of unit vectors in ``R^(n + 1)``."""

    def __init__(self, intrinsic_dim: int = 2) -> None:
        super().__init__(kind="sphere", intrinsic_dim=intrinsic_dim)


class Torus(Manifold):
    """The flat torus: ``dim`` angles."""

    def __init__(self, dim: int = 2) -> None:
        super().__init__(kind="torus", dim=dim)


class Grassmann(Manifold):
    """The ``k``-dimensional subspaces of ``R^n``. A point is an ``n x k`` matrix with
    orthonormal columns, and matrices with the same column span are the same point."""

    def __init__(self, k: int = 1, n: int = 2) -> None:
        super().__init__(kind="grassmann", k=k, n=n)


class Stiefel(Manifold):
    """The ``n x k`` matrices with orthonormal columns."""

    def __init__(self, k: int = 1, n: int = 2) -> None:
        super().__init__(kind="stiefel", k=k, n=n)


class Spd(Manifold):
    """The symmetric positive definite ``n x n`` matrices with the affine-invariant metric."""

    def __init__(self, n: int = 2) -> None:
        super().__init__(kind="spd", n=n)


class Poincare(Manifold):
    """Hyperbolic space as an open ball in ``R^d``, of the radius ``(-curvature) ** -0.5``."""

    def __init__(self, dim: int = 2, curvature: float = -1.0) -> None:
        super().__init__(kind="poincare", dim=dim, curvature=curvature)


class Product(Manifold):
    """The points that hold one point of each part, one after the other. A cylinder is
    ``Product(Circle(), Euclidean())``."""

    def __init__(self, *parts: Manifold) -> None:
        super().__init__(kind="product", parts=[part._description for part in parts])
        self.parts = parts

    def __repr__(self) -> str:
        return f"Product({', '.join(map(repr, self.parts))})"

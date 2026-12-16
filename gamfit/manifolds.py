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
from typing import Any

import numpy as np

from ._binding import rust_module
from ._frame import call

__all__ = [
    "Circle",
    "CylinderManifold",
    "Euclidean",
    "Grassmann",
    "Manifold",
    "Poincare",
    "Spd",
    "Sphere",
    "Stiefel",
    "Torus",
]


def _shape(array: Any) -> tuple[int, ...]:
    shape = tuple(array.shape) if hasattr(array, "shape") else np.shape(array)
    if len(shape) not in (1, 2):
        raise ValueError(f"expected one point (d,) or one point per row (n, d), not {shape}")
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


class Manifold:
    """What every manifold can do. ``m(p, v)`` is ``m.exp(p, v)``."""

    def __init__(self, **description: Any) -> None:
        #: The engine's description of the manifold.
        self.json = description
        document = json.dumps(description)
        #: The dimension of the manifold.
        self.dimension: int = rust_module().manifold_dimension(document)
        #: The length of a point.
        self.ambient_dim: int = rust_module().manifold_ambient_dimension(document)

    def __repr__(self) -> str:
        fields = ", ".join(f"{key}={value!r}" for key, value in self.json.items() if key != "kind")
        return f"{type(self).__name__}({fields})"

    def __call__(self, p: Any, v: Any) -> Any:
        return self.exp(p, v)

    def exp(self, p: Any, v: Any) -> Any:
        """The end of the geodesic that starts at ``p`` with the velocity ``v``."""
        rust, document = rust_module(), json.dumps(self.json)

        def vjp(cotangent: Any, p: Any, v: Any) -> Any:
            return _on_rows(
                lambda cotangent, p, v: rust.manifold_exp_map_vjp(document, p, v, cotangent),
                cotangent, p, v, shape=[_shape(p), _shape(v)],
            )

        return _on_rows(
            lambda p, v: rust.manifold_exp_map(document, p, v), p, v, shape=_shape(p), vjp=vjp
        )

    def log(self, p: Any, q: Any) -> Any:
        """The velocity ``v`` with ``exp(p, v) == q``."""
        rust, document = rust_module(), json.dumps(self.json)
        return _on_rows(
            lambda p, q: rust.manifold_log_map(document, p, q), p, q, shape=_shape(p)
        )

    def metric(self, p: Any) -> Any:
        """The metric tensor at each point, on the coordinates of a point."""
        rust, document = rust_module(), json.dumps(self.json)
        shape = _shape(p)
        return _on_rows(
            lambda p: np.stack([rust.manifold_metric_tensor(document, point) for point in p]),
            p, shape=(*shape, shape[-1]),
        )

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
        super().__init__(kind="torus", d=dim)


class CylinderManifold(Manifold):
    """A circle times ``R^k``: one angle, then ``open_dim`` coordinates."""

    def __init__(self, open_dim: int = 1) -> None:
        line = [{"kind": "euclidean", "dim": open_dim}] if open_dim else []
        super().__init__(kind="product", parts=[{"kind": "circle"}, *line])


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
    """Hyperbolic space as the open unit ball of ``R^d``, with a negative ``curvature``."""

    def __init__(self, dim: int = 2, curvature: float = -1.0) -> None:
        if dim < 1:
            raise ValueError(f"dim must be at least 1, not {dim}")
        if not -np.inf < curvature < 0.0:
            raise ValueError(f"curvature must be negative, not {curvature}")
        self.json = {"dim": dim, "curvature": curvature}
        self.curvature = curvature
        self.dimension = self.ambient_dim = dim

    def _map(self, name: str, *arrays: Any, shape: tuple[int, ...]) -> Any:
        function = getattr(rust_module(), f"poincare_{name}_batch")
        return _on_rows(
            lambda *rows: function(*rows, self.dimension, self.curvature), *arrays, shape=shape
        )

    def exp(self, p: Any, v: Any) -> Any:
        return self._map("exp_map", p, v, shape=_shape(p))

    def log(self, p: Any, q: Any) -> Any:
        return self._map("log_map", p, q, shape=_shape(p))

    def metric(self, p: Any) -> Any:
        shape = _shape(p)
        return self._map("metric_tensor", p, shape=(*shape, shape[-1]))

    def distance(self, a: Any, b: Any) -> Any:
        """The length of the geodesic from ``a`` to ``b``."""
        return self._map("distance", a, b, shape=_shape(a)[:-1])

    def project(self, p: Any) -> Any:
        """``p``, moved just inside the ball if it is not there yet."""
        return self._map("project_into_ball", p, shape=_shape(p))

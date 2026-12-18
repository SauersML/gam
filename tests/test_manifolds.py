"""The manifolds of ``gamfit.manifolds``: what they accept, and their maps against closed forms."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gamfit import manifolds
from gamfit.manifolds import Circle, Euclidean, Grassmann, Poincare, Product, Spd, Sphere, Stiefel, Torus

RNG = np.random.default_rng(3)


def _frames(rows: int, n: int, k: int) -> np.ndarray:
    return np.stack([np.linalg.qr(RNG.normal(size=(n, k)))[0].ravel() for _ in range(rows)])


def _positive_definite(rows: int, n: int) -> np.ndarray:
    factors = RNG.normal(size=(rows, n, n))
    return (factors @ factors.transpose(0, 2, 1) + n * np.eye(n)).reshape(rows, n * n)


CASES = [
    (Euclidean(3), 3, 3, RNG.normal(size=(5, 3))),
    (Circle(), 1, 1, RNG.uniform(-1.0, 1.0, size=(5, 1))),
    (Sphere(2), 2, 3, _frames(5, 3, 1)),
    (Torus(2), 2, 2, RNG.uniform(-1.0, 1.0, size=(5, 2))),
    (Grassmann(k=2, n=5), 6, 10, _frames(5, 5, 2)),
    (Stiefel(k=1, n=4), 3, 4, _frames(5, 4, 1)),
    (Spd(3), 6, 9, _positive_definite(5, 3)),
    (Poincare(2, curvature=-4.0), 2, 2, RNG.uniform(-0.3, 0.3, size=(5, 2))),
    (Product(Circle(), Sphere(2)), 3, 4, np.hstack([RNG.uniform(-1.0, 1.0, (5, 1)), _frames(5, 3, 1)])),
]


@pytest.mark.parametrize(("manifold", "dimension", "ambient", "points"), CASES, ids=repr)
def test_the_maps_agree_with_each_other(
    manifold: manifolds.Manifold, dimension: int, ambient: int, points: np.ndarray
) -> None:
    assert (manifold.dimension, manifold.ambient_dim) == (dimension, ambient)
    starts, ends = points[:-1], points[1:]
    velocities = 0.2 * manifold.log(starts, ends)
    near = manifold.exp(starts, velocities)
    np.testing.assert_allclose(manifold.log(starts, near), velocities, atol=1e-8)
    lengths = manifold.distance(starts, near)
    assert lengths.shape == (4,)
    np.testing.assert_allclose(lengths, 0.2 * manifold.distance(starts, ends), rtol=1e-7)
    np.testing.assert_allclose(lengths, manifold.distance(near, starts), rtol=1e-7)
    squared = np.einsum("ni,nij,nj->n", velocities, manifold.metric(starts), velocities)
    np.testing.assert_allclose(lengths, np.sqrt(squared), rtol=1e-7)


def test_a_manifold_that_does_not_exist_is_refused() -> None:
    for make, reason in [
        (lambda: Euclidean(0), "nonzero"),
        (lambda: Sphere(-1), "nonzero"),
        (lambda: Grassmann(k=6, n=5), "k"),
        (lambda: Stiefel(k=3, n=2), "k"),
        (lambda: Spd(0), "nonzero"),
        (lambda: Poincare(2, curvature=0.0), "negative"),
        (lambda: Poincare(2, curvature=math.nan), ""),
    ]:
        with pytest.raises(ValueError, match=reason):
            make()


def test_points_that_are_not_on_the_manifold_are_refused() -> None:
    ball = Poincare(2)
    for call, reason in [
        (lambda: ball.exp(np.zeros((2, 3)), np.zeros((2, 3))), "2 rows of 2 coordinates"),
        (lambda: ball.distance(np.zeros((2, 2)), np.zeros((3, 2))), "2 rows of 2 coordinates, got 3"),
        (lambda: ball.metric(np.array([1.0, 0.0])), "outside the open ball"),
        (lambda: ball.metric(np.array([np.nan, 0.0])), "NaN or infinity"),
    ]:
        with pytest.raises(ValueError, match=reason):
            call()


def test_hyperbolic_space_has_its_closed_forms() -> None:
    ball, origin = Poincare(2), np.zeros(2)
    np.testing.assert_allclose(ball.exp(origin, np.array([0.5, 0.0])), [math.tanh(0.5), 0.0], atol=1e-15)
    assert float(ball.distance(origin, np.array([0.3, 0.0]))) == pytest.approx(2.0 * math.atanh(0.3), rel=1e-14)
    p = np.array([0.3, 0.1])
    assert float(ball.distance(p, p)) == 0.0
    np.testing.assert_allclose(ball.metric(p), (2.0 / (1.0 - p @ p)) ** 2 * np.eye(2), rtol=1e-14)


def test_a_point_of_the_circle_is_its_angle() -> None:
    """It was once described as a unit vector, which was then refused (#397)."""
    assert float(Circle().exp(np.array([0.5]), np.array([0.1]))[0]) == pytest.approx(0.6, abs=1e-15)
    around = float(Circle().exp(np.array([3.0]), np.array([0.5]))[0])
    assert around == pytest.approx(3.5 - 2.0 * math.pi, abs=1e-14)


@pytest.mark.parametrize(
    ("manifold", "start", "velocity"),
    [
        (Circle(), [0.5], [0.1]),
        (Poincare(2), [0.2, -0.1], [0.15, 0.25]),
        (Grassmann(k=2, n=4), np.eye(4, 2).ravel(), [0.2, -0.1, 0.05, 0.3, 0.7, -0.2, 0.1, 1.1]),
        (Spd(2), [1.3, 0.15, 0.9], [0.1, 0.04, -0.2]),
    ],
    ids=repr,
)
def test_the_end_of_a_geodesic_is_differentiable(manifold, start, velocity) -> None:
    torch = pytest.importorskip("torch")

    def end(p, v):
        if isinstance(manifold, Spd):
            # The three numbers of a symmetric matrix.
            p, v = (torch.stack((m[0], m[1], m[1], m[2])) for m in (p, v))
        return manifold.exp(p, v)

    inputs = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in (start, velocity)]
    assert torch.autograd.gradcheck(end, inputs, eps=1e-6, atol=2e-5, rtol=2e-4)


def test_a_manifold_shows_how_it_was_made() -> None:
    assert repr(Product(Circle(), Grassmann(k=2, n=5))) == "Product(Circle(), Grassmann(k=2, n=5))"

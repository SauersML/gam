"""Engine calls accept and return NumPy, torch and JAX arrays, with correct gradients."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from gamfit import kernels, manifolds
from gamfit._frame import call, columns, library
from gamfit.penalties import ARDPenalty, MechanismSparsityPenalty, OrderedBetaBernoulliPenalty

RNG = np.random.default_rng(417)
WEIGHTS = RNG.uniform(0.3, 2.5, (4, 3))
POINT = RNG.normal(size=(4, 3))


def _jax() -> Any:
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax


def _energy(x: Any) -> Any:
    """``sum(w * x**4)`` with its first two derivatives."""

    def slope_vjp(cotangent: Any, x: Any) -> Any:
        return call(lambda c, x: 12 * WEIGHTS * x**2 * c, cotangent, x, shape=x.shape)

    def vjp(cotangent: Any, x: Any) -> Any:
        return cotangent * call(
            lambda x: 4 * WEIGHTS * x**3, x, shape=x.shape, vjp=slope_vjp
        )

    return call(lambda x: np.sum(WEIGHTS * x**4), x, shape=(), vjp=vjp)


def test_numpy_input_loads_neither_torch_nor_jax() -> None:
    code = (
        "import sys, numpy as np\n"
        "from gamfit.smooth import BSpline\n"
        "BSpline(knots=9, period=1.0).evaluate(np.linspace(0, 1, 9))\n"
        "assert not {'torch', 'jax'} & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_torch_result_type_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    assert library(torch.zeros(2), np.zeros(2)) == "torch"
    assert _energy(torch.tensor(POINT, dtype=torch.float32)).dtype == torch.float32
    assert _energy(torch.ones(4, 3, dtype=torch.int64)).dtype == torch.float64
    x = torch.tensor(POINT, requires_grad=True)
    assert torch.autograd.gradcheck(_energy, (x,))
    assert torch.autograd.gradgradcheck(_energy, (x,))
    mixed = columns((np.zeros(3), torch.ones(3)))
    assert mixed.shape == (3, 2) and mixed.dtype == torch.float32
    with pytest.raises(NotImplementedError, match="no derivative"):
        call(np.sin, x, shape=x.shape).sum().backward()


def test_jax_gradients() -> None:
    jax = _jax()
    from jax.test_util import check_grads

    x = jax.numpy.asarray(POINT)
    assert library(x) == "jax"
    check_grads(_energy, (x,), order=2, modes=["rev"], atol=1e-4, rtol=1e-4)
    with pytest.raises(NotImplementedError, match="no derivative"):
        jax.grad(lambda x: call(np.sum, x, shape=()))(x)


def test_torch_and_jax_do_not_mix() -> None:
    torch, jax = pytest.importorskip("torch"), _jax()
    with pytest.raises(TypeError, match="cannot be mixed"):
        library(torch.zeros(2), jax.numpy.zeros(2))


PENALTIES = [
    (ARDPenalty(weight=1.0), POINT),
    (MechanismSparsityPenalty(feature_groups=[[0, 1], [2]], weight=0.7), POINT),
    (ARDPenalty(weight=0.4) + OrderedBetaBernoulliPenalty(alpha=1.0, tau=1.0), POINT),
]


@pytest.mark.parametrize(("penalty", "at"), PENALTIES)
def test_penalties_in_torch(penalty: Any, at: np.ndarray) -> None:
    torch = pytest.importorskip("torch")
    value, grad = penalty.value_grad(at)
    x = torch.tensor(at, requires_grad=True)
    torch_value, torch_grad = penalty.value_grad(x)
    np.testing.assert_allclose(float(torch_value), value, rtol=1e-12)
    np.testing.assert_allclose(torch_grad.detach(), grad, rtol=1e-12)
    assert torch.autograd.gradcheck(penalty.value, (x,), atol=1e-6)
    assert torch.autograd.gradgradcheck(penalty.value, (x,), atol=1e-5)


@pytest.mark.parametrize(("penalty", "at"), PENALTIES)
def test_penalties_in_jax(penalty: Any, at: np.ndarray) -> None:
    jax = _jax()
    value, grad = penalty.value_grad(at)
    jax_value, jax_grad = penalty.value_grad(jax.numpy.asarray(at))
    np.testing.assert_allclose(jax_value, value, rtol=1e-12)
    np.testing.assert_allclose(jax_grad, grad, rtol=1e-12)
    np.testing.assert_allclose(jax.grad(penalty.value)(jax.numpy.asarray(at)), grad, rtol=1e-12)


@pytest.mark.parametrize("name", ["torch", "jax"])
def test_barycenter_gradient_matches_central_differences(name: str) -> None:
    atoms = RNG.uniform(0.01, 1.0, (2, 16))
    atoms /= atoms.sum(axis=1, keepdims=True)
    weights, target = np.array([0.4, 0.6]), RNG.normal(size=16)

    def loss(atoms: Any, weights: Any) -> Any:
        return (kernels.sinkhorn_barycenter(atoms, weights, eps=0.1) * target).sum()

    if name == "torch":
        torch = pytest.importorskip("torch")
        target = torch.tensor(target)
        inputs = [torch.tensor(array, requires_grad=True) for array in (atoms, weights)]
        grads = torch.autograd.grad(loss(*inputs), inputs)
        target = target.numpy()
    else:
        grads = _jax().grad(loss, argnums=(0, 1))(*map(_jax().numpy.asarray, (atoms, weights)))
    step = 1e-5
    for grad, array in zip(grads, (atoms, weights)):
        grad = np.asarray(grad)
        for at in list(np.ndindex(array.shape))[::7]:
            original = array[at]
            array[at] = original + step
            above = loss(atoms, weights)
            array[at] = original - step
            below = loss(atoms, weights)
            array[at] = original
            assert abs(grad[at] - (above - below) / (2 * step)) < 1e-6 * np.abs(grad).max()


def test_manifold_maps_take_one_point_or_rows() -> None:
    sphere = manifolds.Sphere(intrinsic_dim=2)
    points = RNG.normal(size=(4, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    metrics = sphere.metric(points)
    assert metrics.shape == (4, 3, 3)
    for point, metric in zip(points, metrics):
        np.testing.assert_array_equal(sphere.metric(point), metric)
    velocity = sphere.log(points[0], points[1])
    np.testing.assert_allclose(sphere.exp(points[0], velocity), points[1], atol=1e-10)
    np.testing.assert_allclose(sphere.geodesic(points, points[::-1], 1.0), points[::-1], atol=1e-10)
    # Three rows in three dimensions: a number per row, not per axis.
    way = sphere.geodesic(points[:3], points[1:], np.array([0.0, 0.5, 1.0]))
    halfway = sphere.geodesic(points[1], points[2], 0.5)
    np.testing.assert_allclose(way, [points[0], halfway, points[3]], atol=1e-10)
    with pytest.raises(ValueError, match="one point per row"):
        sphere.exp(points[None], points[None])


def test_gradients_through_maps_without_a_derivative_are_refused() -> None:
    torch = pytest.importorskip("torch")
    p = torch.tensor([0.1, 0.2], dtype=torch.float64, requires_grad=True)
    ball = manifolds.Poincare(dim=2)
    for result in (ball.metric(p), ball.distance(p, 2 * p), manifolds.Euclidean(2).log(p, 2 * p)):
        with pytest.raises(NotImplementedError, match="no derivative"):
            result.sum().backward()

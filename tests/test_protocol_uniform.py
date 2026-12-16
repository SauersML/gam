"""Uniform callable-descriptor protocol tests.

Covers three protocols:

* :class:`ManifoldDescriptor` — ``exp``, ``log``, ``metric``, ``geodesic``,
  ``dimension`` returning torch tensors with grad through inputs.
* :class:`BasisDescriptor` — ``evaluate`` (and ``__call__``) returning a
  design matrix.
* :class:`gamfit.penalties.Penalty` — ``+`` gives a penalty whose ``hvp`` is the sum of the
  parts.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import gamfit
from gamfit.manifolds import Circle as ManifoldCircle
from gamfit.manifolds import Sphere as ManifoldSphere


def test_circle_exp_returns_tensor_with_grad_through_v() -> None:
    M = ManifoldCircle()
    assert M.dimension == 1
    # Circle is parameterized by a single angle coordinate, matching the Rust
    # ``gam::geometry::Circle`` (ambient == intrinsic == 1). There is no R^2
    # unit-vector embedding; see issue #397.
    assert M.ambient_dim == 1
    # Point and tangent are both 1-D angle coordinates; exp wraps to (-pi, pi].
    p = torch.tensor([0.5], dtype=torch.float64)
    v = torch.tensor([0.1], dtype=torch.float64, requires_grad=True)
    q = M.exp(p, v)
    assert isinstance(q, torch.Tensor)
    assert q.dtype == torch.float64
    assert q.shape == (1,)
    # exp_theta(v) = wrap(theta + v); for small angles this is just theta + v.
    assert torch.allclose(q.detach(), torch.tensor([0.6], dtype=torch.float64), atol=1e-12)
    # Gradient flows back through v (the flat-circle VJP is the identity).
    q.sum().backward()
    assert v.grad is not None
    assert torch.isfinite(v.grad).all()
    assert torch.allclose(v.grad, torch.tensor([1.0], dtype=torch.float64), atol=1e-12)


def test_circle_cylinder_ambient_dim_matches_rust_source_of_truth() -> None:
    """Regression for issue #397: the Python descriptor's documented contract
    must agree with the Rust manifold, which uses the 1-D angle
    parameterization (ambient == intrinsic). Following the old ``R^2``
    "unit 2-vector" docstring raised a hard ``GamfitError``."""
    from gamfit.manifolds import CylinderManifold

    circle = ManifoldCircle()
    # The dimension is read from the Rust manifold; there is no Python cache.
    assert circle.ambient_dim == 1
    # The numpy path exercises the Rust manifold directly: the 1-D angle form
    # must succeed and wrap correctly.
    out = circle.exp(np.array([0.5]), np.array([0.1]))
    assert out.shape == (1,)
    assert math.isclose(float(out[0]), 0.6, abs_tol=1e-12)

    for open_dim in (0, 1, 3):
        cyl = CylinderManifold(open_dim)
        assert cyl.ambient_dim == 1 + open_dim
        # A point is [theta, x_1, ..., x_k] of width 1 + open_dim.
        p = np.zeros(1 + open_dim, dtype=np.float64)
        v = np.zeros(1 + open_dim, dtype=np.float64)
        p[0] = 0.5
        v[0] = 0.1
        q = cyl.exp(p, v)
        assert q.shape == (1 + open_dim,)
        assert math.isclose(float(q[0]), 0.6, abs_tol=1e-12)


def test_sphere_metric_is_symmetric_psd() -> None:
    M = ManifoldSphere(intrinsic_dim=2)
    for _ in range(5):
        p_raw = torch.randn(3, dtype=torch.float64)
        p = p_raw / torch.linalg.vector_norm(p_raw)
        g = M.metric(p)
        # Symmetric
        assert torch.allclose(g, g.T, atol=1e-10)
        # PSD on ambient R^3 (the Rust metric tensor returns the induced
        # metric on the tangent space, padded with a zero row/column for
        # the normal direction).
        eigvals = torch.linalg.eigvalsh(g)
        assert (eigvals >= -1e-10).all()


def test_periodic_harmonic_evaluate_width_and_callable_surface() -> None:
    ph = gamfit.basis.PeriodicHarmonic(harmonics=3)
    theta = torch.linspace(0.0, 2.0 * math.pi, 32, dtype=torch.float64)
    phi = ph.evaluate(theta)
    assert phi.shape == (32, 7)
    # Callable surface
    assert torch.allclose(ph(theta), phi, atol=1e-14)


def test_penalty_composition_hvp_is_sum_of_parts() -> None:
    pa = gamfit.penalties.ARDPenalty(weight=0.1)
    pb = gamfit.penalties.OrderedBetaBernoulliPenalty(alpha=1.0, tau=1.0)
    composite = sum([pa, pb])
    assert composite.parts == (pa, pb)

    t = torch.randn(4, 3, dtype=torch.float64) * 0.3
    v = torch.randn_like(t)
    hv_a = pa.hvp(t, v)
    hv_b = pb.hvp(t, v)
    hv_c = composite.hvp(t, v)
    assert torch.allclose(hv_c, hv_a + hv_b, atol=1e-10)


def test_basis_jacobian_evaluates_descriptor_once() -> None:
    class CountingBasis(gamfit.basis.BasisDescriptor):
        def __init__(self) -> None:
            self.evaluate_calls = 0

        def evaluate(self, t: Any) -> Any:
            self.evaluate_calls += 1
            return t**2

    basis = CountingBasis()
    t = torch.tensor([1.0, 2.0], dtype=torch.float64)

    jacobian = basis.jacobian(t)

    assert basis.evaluate_calls == 1
    assert torch.allclose(jacobian, torch.diag(2.0 * t))

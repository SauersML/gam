"""Every smooth evaluates, with exact derivatives, alike in NumPy, torch and JAX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import gamfit
from gamfit.smooth import BSpline, Duchon, Matern, Pca, PeriodicSplineCurve, Sphere, TensorBSpline

RNG = np.random.default_rng(0)
CLAMPED = np.array([0.0] * 4 + [0.25, 0.5, 0.75] + [1.0] * 4)
LINE = np.sort(RNG.uniform(0.05, 0.95, 11))
PLANE = RNG.uniform(0.1, 0.9, (7, 2))
CENTERS = RNG.uniform(size=(6, 2))
# Off the evaluation points: the Hessian of the order-2 Sobolev kernel diverges at a center.
SPHERE_CENTERS = np.array(
    [[0.5, 0.1], [-0.4, 1.2], [1.2, 2.9], [0.05, -1.3], [-1.0, 2.2], [0.8, -2.6]]
)
DIRECTIONS = np.column_stack([np.linspace(0.2, 1.0, 8), np.linspace(0.3, 2.5, 8)])

# Each case: a constructor, one array per coordinate, and the number of columns.
CASES: dict[str, tuple[Callable[[], Any], np.ndarray, int]] = {
    "bspline": (lambda: BSpline(knots=CLAMPED), LINE[:, None], 7),
    "bspline_placed": (BSpline, LINE[:, None], 8),
    "bspline_periodic": (lambda: BSpline(knots=6, periodic=True), LINE[:, None], 10),
    "periodic_curve": (lambda: PeriodicSplineCurve(n_knots=10), LINE[:, None], 10),
    "tensor": (
        lambda: TensorBSpline(marginals=[BSpline(knots=CLAMPED), BSpline(knots=2)]), PLANE, 42,
    ),
    "cylinder": (lambda: gamfit.topology.Cylinder(n_knots=(7, 5)), PLANE, 35),
    "torus": (lambda: gamfit.topology.Torus(n_knots=(6, 6)), PLANE, 36),
    "duchon": (lambda: Duchon(centers=np.linspace(0.0, 1.0, 6)), LINE[:, None], 6),
    "duchon_placed": (lambda: Duchon(centers=5), LINE[:, None], 5),
    "duchon_periodic": (
        lambda: Duchon(centers=np.arange(6.0), periodic_per_axis=(True,)), 3 * LINE[:, None], 6,
    ),
    "duchon_order_3": (lambda: Duchon(centers=RNG.uniform(size=(8, 2)), m=3), PLANE, 8),
    # The design of a fit drops a nearly dependent column here; its derivatives do not (#2097).
    "duchon_wide": (lambda: Duchon(centers=RNG.uniform(size=(10, 2))), PLANE, 10),
    "matern": (lambda: Matern(centers=CENTERS, nu=2.5), PLANE, 6),
    "matern_rough": (lambda: Matern(centers=CENTERS, nu=0.5, length_scale=0.5), PLANE, 6),
    # A fit drops the repeated center (#755); the columns here do not depend on the points.
    "matern_repeated": (
        lambda: Matern(centers=CENTERS[[0, 1, 2, 1]], nu=1.5, length_scale=0.6), PLANE, 4,
    ),
    "sphere": (lambda: Sphere(centers=SPHERE_CENTERS, radians=True), DIRECTIONS, 6),
    "sphere_harmonic": (
        lambda: Sphere(n_centers=3, kernel="harmonic", radians=True), DIRECTIONS, 15,
    ),
    "pca": (lambda: Pca(basis=RNG.normal(size=(5, 3))), RNG.normal(size=(6, 5)), 3),
}
every_case = pytest.mark.parametrize("name", CASES)


def _case(name: str) -> tuple[Any, np.ndarray, int]:
    build, points, width = CASES[name]
    spec = build()
    # Places automatic knots and centers, away from the points of the test.
    spec.evaluate(*np.tile(np.linspace(0.0, 1.0, 13), (points.shape[1], 1)))
    return spec, points, width


def _differences(function: Callable[..., np.ndarray], points: np.ndarray) -> np.ndarray:
    """Central differences of ``function``, with one more axis for the coordinates."""
    steps = 1e-5 * np.eye(points.shape[1])
    return np.stack(
        [(function(*(points + s).T) - function(*(points - s).T)) / 2e-5 for s in steps], axis=-1
    )


@every_case
def test_derivatives_match_central_differences(name: str) -> None:
    spec, points, width = _case(name)
    rows, d = points.shape
    design = spec.evaluate(*points.T)
    assert design.shape == (rows, width) == (rows, spec.basis_size)
    assert spec.intrinsic_dim == d
    np.testing.assert_array_equal(spec(*points.T), design)
    jacobian, hessian = spec.jacobian(*points.T), spec.hessian(*points.T)
    assert jacobian.shape == (rows, width, d)
    assert hessian.shape == (rows, width, d, d)
    np.testing.assert_allclose(
        jacobian, _differences(spec.evaluate, points), atol=1e-6 * (1 + np.abs(jacobian).max())
    )
    np.testing.assert_allclose(
        hessian, _differences(spec.jacobian, points), atol=1e-5 * (1 + np.abs(hessian).max())
    )


@every_case
def test_torch_gives_the_same_numbers_and_exact_gradients(name: str) -> None:
    torch = pytest.importorskip("torch")
    spec, points, _ = _case(name)
    coords = [torch.tensor(column, requires_grad=True) for column in points.T]
    for method in ("evaluate", "jacobian", "hessian"):
        result = getattr(spec, method)(*coords)
        assert result.dtype == torch.float64
        np.testing.assert_array_equal(result.detach(), getattr(spec, method)(*points.T))
    few = [torch.tensor(column[:4], requires_grad=True) for column in points.T]
    assert torch.autograd.gradcheck(spec.evaluate, few, atol=1e-5, rtol=1e-4)
    assert torch.autograd.gradcheck(spec.jacobian, few, atol=1e-4, rtol=1e-3)
    assert torch.autograd.gradgradcheck(spec.evaluate, few, atol=1e-4, rtol=1e-3)
    with pytest.raises(NotImplementedError, match="no derivative"):
        spec.hessian(*coords).sum().backward()


@every_case
def test_jax_gives_the_same_numbers_and_exact_gradients(name: str) -> None:
    jax = pytest.importorskip("jax")
    from jax.test_util import check_grads

    jax.config.update("jax_enable_x64", True)
    spec, points, _ = _case(name)
    expected = spec.evaluate(*points.T)
    coords = [jax.numpy.asarray(column) for column in points.T]
    np.testing.assert_array_equal(jax.jit(spec.evaluate)(*coords), expected)
    np.testing.assert_array_equal(spec.jacobian(*coords), spec.jacobian(*points.T))
    np.testing.assert_array_equal(spec.hessian(*coords), spec.hessian(*points.T))
    check_grads(spec.evaluate, coords, order=2, modes=["rev"], atol=1e-3, rtol=1e-3)


@every_case
def test_a_row_does_not_depend_on_the_other_rows(name: str) -> None:
    spec, points, _ = _case(name)
    for method in (spec.evaluate, spec.jacobian, spec.hessian):
        np.testing.assert_array_equal(method(*points[:2].T), method(*points.T)[:2])


@pytest.mark.parametrize("name", ["bspline_placed", "duchon_placed"])
def test_the_size_is_unknown_until_the_data_place_the_basis(name: str) -> None:
    spec = CASES[name][0]()
    with pytest.raises(ValueError, match="depends on the data"):
        _ = spec.basis_size


def test_few_points_lower_the_degree() -> None:
    spec = BSpline()
    design = spec.evaluate(np.linspace(0.0, 1.0, 3))
    assert design.shape == (3, spec.basis_size)
    np.testing.assert_allclose(design.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "name", ["bspline", "bspline_placed", "bspline_periodic", "periodic_curve", "tensor", "torus"]
)
def test_splines_sum_to_one(name: str) -> None:
    spec, points, _ = _case(name)
    np.testing.assert_allclose(spec.evaluate(*points.T).sum(axis=1), 1.0, atol=1e-12)


def test_a_closed_curve_repeats_after_one_turn() -> None:
    curve = PeriodicSplineCurve(n_knots=12)
    np.testing.assert_allclose(curve.evaluate(LINE + 1.0), curve.evaluate(LINE), atol=1e-9)


def test_matern_slope_is_the_textbook_formula() -> None:
    centers = RNG.uniform(size=(6, 2))
    apart = PLANE[:, None, :] - centers[None]
    r = np.sqrt(5.0) * np.linalg.norm(apart, axis=2)
    slope = -5.0 / 3.0 * np.exp(-r) * (1.0 + r)
    np.testing.assert_allclose(
        Matern(centers=centers, nu=2.5).jacobian(*PLANE.T), slope[..., None] * apart, atol=1e-9
    )


def test_matern_at_its_own_centers() -> None:
    """Order 1/2 has a cusp there: slope 0 by convention, and no second derivative (#2469)."""
    rough = Matern(centers=CENTERS, nu=0.5, length_scale=0.5)
    np.testing.assert_array_equal(np.diagonal(rough.evaluate(*CENTERS.T)), 1.0)
    slopes = rough.jacobian(*CENTERS.T)
    assert np.isfinite(slopes).all()
    np.testing.assert_array_equal(slopes[range(6), range(6)], 0.0)
    with pytest.raises(gamfit.errors.GamfitError, match="cusp"):
        rough.hessian(*CENTERS.T)
    smooth = Matern(centers=CENTERS, nu=1.5, length_scale=0.5)
    np.testing.assert_allclose(
        smooth.hessian(*CENTERS.T), _differences(smooth.jacobian, CENTERS), atol=1e-3
    )


def test_wrong_coordinates_are_named() -> None:
    with pytest.raises(ValueError, match="BSpline takes 1 coordinates, got 2"):
        BSpline().evaluate(LINE, LINE)
    with pytest.raises(ValueError, match="one-dimensional"):
        BSpline().evaluate(LINE[:, None])
    with pytest.raises(ValueError, match="explicit centers"):
        Matern().evaluate(LINE)
    with pytest.raises(NotImplementedError, match="Categorical has no basis outside a fit"):
        gamfit.smooth.Categorical().evaluate(LINE)

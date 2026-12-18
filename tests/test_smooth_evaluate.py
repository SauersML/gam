"""Every smooth evaluates, with exact derivatives, alike in NumPy, torch and JAX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import gamfit
from gamfit.smooth import BSpline, Duchon, Matern, MeasureJet, Smooth, Sphere, TensorBSpline

RNG = np.random.default_rng(0)
CLAMPED = np.array([0.0] * 4 + [0.25, 0.5, 0.75] + [1.0] * 4)
LINE = np.sort(RNG.uniform(0.05, 0.95, 11))
PLANE = RNG.uniform(0.1, 0.9, (7, 2))
CENTERS = RNG.uniform(size=(6, 2))
DUCHON_CENTERS = RNG.uniform(size=(9, 2))
# Off the evaluation points: the Hessian of the order-2 Sobolev kernel diverges at a center.
SPHERE_CENTERS = np.array(
    [[0.5, 0.1], [-0.4, 1.2], [1.2, 2.9], [0.05, -1.3], [-1.0, 2.2], [0.8, -2.6]]
)
DIRECTIONS = np.column_stack([np.linspace(0.2, 1.0, 8), np.linspace(0.3, 2.5, 8)])

# Each case: a smooth, one array per coordinate, and the number of columns.
CASES: dict[str, tuple[Smooth, np.ndarray, int]] = {
    "bspline": (BSpline(knots=CLAMPED), LINE[:, None], 7),
    "bspline_open_ends": (BSpline(knots=np.linspace(-0.6, 1.6, 12), degree=2), LINE[:, None], 9),
    "bspline_closed": (BSpline(knots=10, period=1.0, origin=0.0), LINE[:, None], 10),
    "bspline_closed_quadratic": (BSpline(knots=8, degree=2, period=1.0, origin=0.0), LINE[:, None], 8),
    "bspline_closed_from": (
        BSpline(knots=6, degree=4, period=0.7, origin=0.2), LINE[:, None], 6,
    ),
    "tensor": (
        TensorBSpline([BSpline(knots=CLAMPED), BSpline(knots=CLAMPED[1:-1], degree=2)]), PLANE, 42,
    ),
    "cylinder": (
        TensorBSpline([BSpline(knots=7, period=1.0, origin=0.0), BSpline(knots=CLAMPED)]), PLANE, 49,
    ),
    "torus": (TensorBSpline([BSpline(knots=6, period=1.0, origin=0.0)] * 2), PLANE, 36),
    "duchon": (Duchon(centers=np.linspace(0.0, 1.0, 6)), LINE[:, None], 6),
    "duchon_periodic": (
        Duchon(centers=np.linspace(0.0, 5.0, 6)[:-1], periods=(5.0,)), 7 * LINE[:, None], 5,
    ),
    # The two ends of a closed grid are one center.
    "duchon_closed_grid": (Duchon(centers=np.arange(6.0), periods=(5.0,)), 3 * LINE[:, None], 5),
    "duchon_cylinder": (Duchon(centers=DUCHON_CENTERS, periods=(1.0, None)), PLANE, 9),
    "duchon_torus": (Duchon(centers=DUCHON_CENTERS, periods=(1.0, 2.0)), PLANE, 9),
    "duchon_thin_plate": (Duchon(centers=DUCHON_CENTERS, power=0.0), PLANE, 9),
    "duchon_blended": (Duchon(centers=DUCHON_CENTERS, length_scale=0.7), PLANE, 9),
    "duchon_five_axes": (
        Duchon(centers=RNG.uniform(size=(12, 5))), RNG.uniform(size=(5, 5)), 12,
    ),
    "duchon_order_3": (Duchon(centers=RNG.uniform(size=(8, 2)), m=3), PLANE, 8),
    # The design of a fit drops a nearly dependent column here; its derivatives do not (#2097).
    "duchon_wide": (Duchon(centers=RNG.uniform(size=(10, 2))), PLANE, 10),
    "matern": (Matern(centers=CENTERS, nu=2.5, length_scale=1.0), PLANE, 6),
    "matern_rough": (Matern(centers=CENTERS, nu=0.5, length_scale=0.5), PLANE, 6),
    # A fit drops the repeated center (#755); the columns here do not depend on the points.
    "matern_repeated": (
        Matern(centers=CENTERS[[0, 1, 2, 1]], nu=1.5, length_scale=0.6), PLANE, 4,
    ),
    "sphere": (Sphere(centers=SPHERE_CENTERS, radians=True), DIRECTIONS, 6),
    "sphere_harmonic": (Sphere(degree=3, radians=True), DIRECTIONS, 15),
}
every_case = pytest.mark.parametrize("name", CASES)


def _differences(function: Callable[..., np.ndarray], points: np.ndarray) -> np.ndarray:
    """Central differences of ``function``, with one more axis for the coordinates."""
    steps = 1e-5 * np.eye(points.shape[1])
    return np.stack(
        [(function(*(points + s).T) - function(*(points - s).T)) / 2e-5 for s in steps], axis=-1
    )


@every_case
def test_derivatives_match_central_differences(name: str) -> None:
    spec, points, width = CASES[name]
    rows, d = points.shape
    design = spec.evaluate(*points.T)
    assert design.shape == (rows, width) == (rows, spec.basis_size)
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
    spec, points, _ = CASES[name]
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
    spec, points, _ = CASES[name]
    expected = spec.evaluate(*points.T)
    coords = [jax.numpy.asarray(column) for column in points.T]
    np.testing.assert_array_equal(jax.jit(spec.evaluate)(*coords), expected)
    np.testing.assert_array_equal(spec.jacobian(*coords), spec.jacobian(*points.T))
    np.testing.assert_array_equal(spec.hessian(*coords), spec.hessian(*points.T))
    check_grads(spec.evaluate, coords, order=2, modes=["rev"], atol=1e-3, rtol=1e-3)


@every_case
def test_a_row_does_not_depend_on_the_other_rows(name: str) -> None:
    spec, points, _ = CASES[name]
    for method in (spec.evaluate, spec.jacobian, spec.hessian):
        np.testing.assert_array_equal(method(*points[:2].T), method(*points.T)[:2])


@every_case
def test_no_points_give_no_rows(name: str) -> None:
    torch = pytest.importorskip("torch")
    spec, points, width = CASES[name]
    nowhere = [torch.empty(0, dtype=torch.float64, requires_grad=True) for _ in points.T]
    design = spec.evaluate(*nowhere)
    assert design.shape == (0, width)
    design.sum().backward()
    assert nowhere[0].grad.shape == (0,)


@pytest.mark.parametrize(
    "name", ["bspline", "bspline_open_ends", "bspline_closed", "bspline_closed_from", "tensor", "torus"]
)
def test_splines_sum_to_one(name: str) -> None:
    spec, points, _ = CASES[name]
    np.testing.assert_allclose(spec.evaluate(*points.T).sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_a_spline_with_open_ends_is_constant_beyond_its_domain(degree: int) -> None:
    """The slope there was that of the opposite end of the knots (#1348)."""
    knots = np.linspace(-2.0, 3.0, degree + 10)
    outside = np.r_[knots[:degree] + 0.1, knots[-degree:] - 0.1]
    spec = BSpline(knots=knots, degree=degree)
    ends = spec.evaluate(knots[[degree, -degree - 1]]).repeat(degree, axis=0)
    np.testing.assert_allclose(spec.evaluate(outside), ends, atol=1e-12)
    np.testing.assert_array_equal(spec.jacobian(outside), 0.0)


@pytest.mark.parametrize("name", ["bspline_closed", "bspline_closed_from", "duchon_periodic"])
def test_a_closed_smooth_repeats_after_one_turn(name: str) -> None:
    spec, points, _ = CASES[name]
    period = spec.periods[0] if isinstance(spec, Duchon) else spec.period
    np.testing.assert_allclose(
        spec.evaluate(points[:, 0] + period), spec.evaluate(points[:, 0]), atol=1e-9
    )


def test_matern_slope_is_the_textbook_formula() -> None:
    centers = RNG.uniform(size=(6, 2))
    apart = PLANE[:, None, :] - centers[None]
    r = np.sqrt(5.0) * np.linalg.norm(apart, axis=2)
    slope = -5.0 / 3.0 * np.exp(-r) * (1.0 + r)
    np.testing.assert_allclose(
        Matern(centers=centers, nu=2.5, length_scale=1.0).jacobian(*PLANE.T), slope[..., None] * apart, atol=1e-9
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


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_matern_is_the_closed_form_kernel(nu: float) -> None:
    r = np.sqrt(2 * nu) * np.linalg.norm(PLANE[:, None, :] - CENTERS[None], axis=2) / 0.4
    polynomial = {0.5: 1.0, 1.5: 1.0 + r, 2.5: 1.0 + r + r**2 / 3}[nu]
    design = Matern(centers=CENTERS, nu=nu, length_scale=0.4).evaluate(*PLANE.T)
    np.testing.assert_allclose(design, polynomial * np.exp(-r), atol=1e-12)


@pytest.mark.parametrize(
    ("smooth", "coords", "match"),
    [
        (CASES["bspline"][0], (LINE, LINE), "takes 1 coordinates, got 2"),
        (CASES["bspline"][0], (LINE[:, None],), "one-dimensional"),
        (BSpline(), (LINE,), "whole knot vector"),
        (BSpline(knots="ten"), (LINE,), "a number of knots or a list of knots"),
        (BSpline(knots=5, period=-1.0, origin=0.0), (LINE,), "positive period"),
        (Duchon(centers=5), (LINE,), "one row per center"),
        (Matern(centers=CENTERS), PLANE.T, "length_scale"),
        (Sphere(degree=50), PLANE.T, "between 1 and 32"),
        (Sphere(degree=4, centers=CENTERS), PLANE.T, "have no centers"),
        (MeasureJet(centers=CENTERS), PLANE.T, "only in a fit"),
    ],
)
def test_a_basis_that_cannot_be_evaluated_says_why(smooth: Any, coords: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        smooth.evaluate(*coords)


@pytest.mark.parametrize("name", ["bspline", "bspline_closed", "sphere", "sphere_harmonic", "matern"])
def test_a_penalty_is_symmetric_and_never_negative(name: str) -> None:
    spec, _, width = CASES[name]
    penalty = spec.penalty()
    assert penalty.shape == (width, width)
    np.testing.assert_allclose(penalty, penalty.T, atol=1e-12 * penalty.max())
    assert np.linalg.eigvalsh(penalty)[0] >= -1e-9 * penalty.max()
    if name.startswith("bspline"):
        np.testing.assert_allclose(penalty.sum(axis=1), 0.0, atol=1e-9 * penalty.max())


@pytest.mark.parametrize(
    ("smooth", "period"),
    [
        (Duchon(centers=np.array([0.0, 0.1, 0.35, 0.5, 0.8, 0.95])), 1.0),
        (Duchon(centers=np.array([0.0, 0.1, 0.35, 0.5, 0.8, 0.95]), periods=(1.0,)), 1.0),
        (BSpline(knots=CLAMPED), 1.0),
        (BSpline(knots=7, period=2.5, origin=0.0), 2.5),
    ],
)
def test_a_penalty_is_the_integral_of_the_squared_second_derivative(
    smooth: Any, period: float
) -> None:
    points = period * (np.arange(20000) + 0.5) / 20000
    bend = smooth.hessian(points)[:, :, 0, 0]
    penalty = smooth.penalty()
    integral = period * bend.T @ bend / len(points)
    np.testing.assert_allclose(integral, penalty, atol=1e-6 * penalty.max())


@pytest.mark.parametrize("options", [{}, {"length_scale": 1.0}, {"m": 3}, {"m": 1}])
@pytest.mark.parametrize("d", [1, 2, 3, 8, 16])
def test_a_duchon_penalty_frees_only_the_polynomials_below_the_order(
    d: int, options: dict[str, Any]
) -> None:
    """The penalty once freed other polynomials than the basis (#880), and was indefinite with a
    length scale in many dimensions (#1424).
    """
    order = options.get("m", 2)
    if order == 3 and d > 3:
        pytest.skip("more polynomials than centers")
    spec = Duchon(centers=np.random.default_rng(d).uniform(-1.0, 1.0, (4 * d + 12, d)), **options)
    penalty = spec.penalty()
    assert penalty.shape == (spec.basis_size, spec.basis_size) == (4 * d + 12, 4 * d + 12)
    np.testing.assert_array_equal(penalty, penalty.T)
    eigenvalues = np.linalg.eigvalsh(penalty)
    assert eigenvalues[0] >= -1e-9 * eigenvalues[-1]
    free = {1: 1, 2: d + 1, 3: (d + 1) * (d + 2) // 2}[order]
    # The norm of a polynomial is an exact zero: its row and column are empty.
    assert int((~penalty.any(axis=0)).sum()) == free

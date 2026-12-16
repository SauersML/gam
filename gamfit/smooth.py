"""Smooth terms: what kind of smooth to fit, and its settings.

A smooth goes into a fit, ``gamfit.fit(data, formula, smooths={"x": BSpline(knots=10)})``, or is
evaluated by itself. ``evaluate(*coordinates)`` is its design matrix, and ``jacobian`` and
``hessian`` are the exact derivatives with respect to the coordinates. The coordinates are one
array each, in NumPy, torch or JAX; the results are of the same kind, and torch and JAX can
differentiate them.

A basis that places its knots or centers from the data does so on the first evaluation and keeps
them. A fit always places its own.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import reduce
from itertools import product
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from ._binding import rust_module
from ._frame import call, columns, to_numpy


ShapeConstraintLiteral = Literal[
    "none",
    "monotone_increasing",
    "monotone_decreasing",
    "convex",
    "concave",
]

# A shape request: one atom, a conjunction of atoms (``["monotone_increasing",
# "concave"]``), or for a tensor product one entry per margin, each entry an
# atom, ``None`` or a conjunction (``["monotone_increasing", None]``).
ShapeConstraintSpec = ShapeConstraintLiteral | Sequence[Any]


def shape_constraint_text(value: Any) -> str:
    """Render a shape request as formula-DSL text (``"[a, [b, c]]"``).

    Only marshals: the grammar, its meaning for the term it is attached to,
    and every error live in Rust (``gam_terms::smooth::parse_shape_expr`` /
    ``resolve_shape_spec``).
    """
    if value is None:
        return "none"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(shape_constraint_text(v) for v in value) + "]"
    return str(value)


def _smooth_kind_name(cls: type) -> str:
    """Map a ``Smooth`` subclass to its canonical Rust ``kind`` discriminator.

    The discriminator is the same string the formula DSL uses as the
    smooth-term head (``duchon``, ``matern``, ``measurejet``, ``sphere``,
    ``bspline``, ``tensor_bspline``, ``pca``, ``periodic_spline_curve``,
    ``categorical``).
    Used by :meth:`Smooth.to_rust_descriptor` so the Rust bridge can match a
    descriptor against the formula-DSL smooth that names the same symbol.
    """
    name = cls.__name__
    if name == "TensorBSpline":
        return "tensor_bspline"
    if name == "PeriodicSplineCurve":
        return "periodic_spline_curve"
    return name.lower()


def _array_to_list(value: Any) -> Any:
    """Nested lists of numbers, as the engine reads them."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_array_to_list(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.ndim == 1:
            return [float(v) for v in value.tolist()]
        if value.ndim == 2:
            return [[float(v) for v in row] for row in value.tolist()]
        raise ValueError(
            f"smooth descriptor array must be 1-D or 2-D; got {value.ndim}-D"
        )
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return value
    return _array_to_list(arr)


def _rows(array: Any) -> np.ndarray:
    """An array of one point per row; a one-dimensional array holds points of one coordinate."""
    rows = to_numpy(array)
    return rows[:, None] if rows.ndim == 1 else rows


def _spline(
    points: np.ndarray, knots: np.ndarray, degree: int, periodic: bool, order: int
) -> np.ndarray:
    """A B-spline basis at a column of points, or its derivative with one axis per order."""
    rust, t = rust_module(), points[:, 0].copy()
    if order == 0:
        return rust.bspline_basis(t, knots, degree, periodic)
    design = rust.bspline_basis_derivative(t, knots, degree, order, periodic)
    return design.reshape(*design.shape, *(1,) * order)


@dataclass(slots=True)
class Smooth:
    """Base class for all smooth-term specs. Don't instantiate directly.

    Common fields shared by all smooth kinds:

    Parameters
    ----------
    name : optional, for diagnostics + result indexing.
    by : optional array-like of shape ``(N,)``. A per-row multiplier on
        the smooth's contribution (e.g. TopK amplitude in a sparse-coding
        layer). Mathematically equivalent to ``by · s(x)`` in the additive
        model. When the underlying basis is a column-block of the joint
        design, ``by`` multiplies every column in the block per row.
    double_penalty : optional bool. ``None`` (the default) defers to the
        Rust/formula default for the smooth kind, keeping descriptor lowering
        bit-identical to the formula DSL. Pass ``True`` or ``False`` to
        explicitly enable or disable the null-space shrinkage penalty.
    shape_constraint : optional shape constraint on the fitted function.
        One of ``None`` / ``"none"`` (unconstrained, the default),
        ``"monotone_increasing"`` (f'(x) ≥ 0 everywhere),
        ``"monotone_decreasing"`` (f'(x) ≤ 0), ``"convex"`` (f''(x) ≥ 0),
        or ``"concave"`` (f''(x) ≤ 0), or a list of those imposed jointly
        (``["monotone_increasing", "concave"]``). Contradictory pairs (both
        monotone directions, or convex with concave) are rejected because
        they force a constant or an affine function. The constraint is exact
        and involves no evaluation grid: it is a cone on the raw B-spline
        control points ``β``. The derivative of a degree-``d`` spline is a
        degree-``d-1`` spline whose control points are ``d·(β[i+1] - β[i]) /
        (t[i+d+1] - t[i+1])``, and B-splines are non-negative, so
        non-negative consecutive control-point differences certify
        ``f' ≥ 0`` on every knot span. Likewise, non-decreasing
        control-polygon slopes (divided by the knot-dependent
        Greville-abscissa gaps, so any knot placement is handled) certify
        ``f'' ≥ 0``. For a single shape the engine reparameterizes
        ``β = C·γ`` so the cone becomes the coordinate bounds ``γ_j ≥ 0`` on
        the difference coordinates, and the penalized fit solves that
        bound-constrained problem; a list of shapes enters the solver as the
        merged, de-duplicated inequality rows ``A·β ≥ 0``. Either way the
        term is centred like an unconstrained smooth (weighted sum-to-zero
        over the training rows): ``C`` drops the constant level column,
        which a clamped B-spline basis would duplicate with the intercept,
        and the rows ``A`` are written in the centred chart, which leaves
        every control-point difference unchanged. When constraints are
        active at the optimum, the REML/LAML score is evaluated on the
        subspace left free by the active face. The certificate is always
        sufficient. It is also necessary when the constrained derivative is
        piecewise linear (a monotone quadratic or a convex/concave cubic);
        for higher degrees it is slightly conservative. A tensor-product
        smooth takes one entry per margin in margin order, each an atom,
        ``None`` or a list: ``["monotone_increasing", None]`` makes the
        surface non-decreasing along the first margin at every value of the
        second (the margin's cone Kroneckered with identities on the other
        margins). Every margin of a shaped tensor must be an open B-spline
        (``ps``/``bs``); with no ``bs=`` given all margins default to ``ps``
        rather than ``cr``, whose coefficients are knot values, and ``ti()``
        is rejected because its zero-average slices have no genuine shape.
        With a factor ``by`` every level's curve carries the cone. With a
        numeric ``by`` the cone is imposed on ``f``, so the term ``z·f(x)``
        has the stated shape in ``x`` only where ``z ≥ 0`` (the mirrored
        shape where ``z < 0``). Supported on open (``periodic=False``)
        :class:`BSpline` smooths and :class:`TensorBSpline` products of
        them, with or without ``by``. :class:`Duchon`, :class:`Matern`,
        :class:`Sphere`, periodic B-splines and every other smooth kind
        reject a non-``None`` shape constraint with an error from the Rust
        core.
    """

    name: str | None = field(default=None, kw_only=True)
    by: Any | None = field(default=None, kw_only=True)
    double_penalty: bool | None = field(default=None, kw_only=True)
    shape_constraint: ShapeConstraintSpec | None = field(default=None, kw_only=True)
    _gamfit_topology_dim: int | None = field(default=None, init=False, repr=False)

    # What the first evaluation placed from its points, and the settings it did so for.
    _placed: tuple[Any, Any] | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def intrinsic_dim(self) -> int:
        """How many coordinates the basis takes."""
        raise NotImplementedError(f"{type(self).__name__} has no basis outside a fit")

    @property
    def basis_size(self) -> int:
        """How many columns the basis has."""
        raise NotImplementedError(f"{type(self).__name__} has no basis outside a fit")

    def evaluate(self, *coords: Any) -> Any:
        """The design matrix, ``(n, basis_size)``."""
        return self._at(coords, 0)

    __call__ = evaluate

    def jacobian(self, *coords: Any) -> Any:
        """The derivative of the design, ``(n, basis_size, d)``."""
        return self._at(coords, 1)

    def hessian(self, *coords: Any) -> Any:
        """The second derivative of the design, ``(n, basis_size, d, d)``."""
        return self._at(coords, 2)

    def _at(self, coords: tuple[Any, ...], order: int) -> Any:
        if len(coords) != self.intrinsic_dim:
            raise ValueError(
                f"{type(self).__name__} takes {self.intrinsic_dim} coordinates, got {len(coords)}"
            )
        points = columns(coords)
        self._place(points)
        return self._derivative_at(points, order)

    def _derivative_at(self, points: Any, order: int) -> Any:
        rows, d = points.shape

        def vjp(cotangent: Any, points: Any) -> Any:
            slope = self._derivative_at(points, order + 1)
            return (cotangent[..., None] * slope).reshape(rows, -1, d).sum(1)

        return call(
            lambda points: self._derivative(points, order),
            points,
            shape=(rows, self.basis_size) + (d,) * order,
            vjp=vjp if order < 2 else None,
        )

    def _place(self, points: Any) -> None:
        """Places the knots or centers that the caller left to the data."""

    def _derivative(self, points: np.ndarray, order: int) -> np.ndarray:
        """The design at the rows of ``points``, or its first or second derivative."""
        raise NotImplementedError

    def _from_first_points(self, settings: Any, place: Callable[[], Any] | None = None) -> Any:
        """What ``place`` returned for these settings the first time."""
        if self._placed is None or self._placed[0] != settings:
            if place is None:
                raise ValueError(
                    f"this {type(self).__name__} basis depends on the data until its first "
                    "evaluation; evaluate it once, or give explicit knots or centers"
                )
            self._placed = (settings, place())
        return self._placed[1]

    def to_rust_descriptor(self) -> dict[str, Any]:
        """Serialize this smooth descriptor for the Rust ``smooths=`` bridge.

        Returns a plain JSON-able dict consumed by ``FitConfig.smooths`` on
        the Rust side. The same canonical lowering produces a
        ``SmoothBasisSpec`` bit-identical to what the formula DSL would
        produce for the equivalent ``smooth(...)`` invocation — only the
        ``CenterStrategy::UserProvided`` array is threaded in addition.

        The base implementation handles the universal ``Smooth`` fields
        (``name``, ``shape_constraint``, ``double_penalty``). Each concrete
        subclass extends this with its own ``kind`` discriminator and
        kind-specific tunables.
        """
        out: dict[str, Any] = {"kind": _smooth_kind_name(type(self))}
        if self.name is not None:
            out["name"] = str(self.name)
        if self.shape_constraint is not None:
            out["shape_constraint"] = shape_constraint_text(self.shape_constraint)
        # Emit ``double_penalty`` only when the user explicitly pins it.
        # ``None`` means "defer to the Rust/formula default", which keeps the
        # descriptor bridge bit-identical to the formula DSL while preserving
        # issue #1565's ability to transmit an explicit ``False``.
        if self.double_penalty is not None:
            out["double_penalty"] = bool(self.double_penalty)
        if self.by is not None:
            # `by` is the per-row multiplier `by · s(x)`. On the formula
            # `smooths={}` descriptor path the data frame is available to the
            # Rust merge, so `by` travels as the *column name* of the gating
            # variable — exactly what the formula `s(x, by=g)` syntax resolves
            # to a `by_col`. The merge in `smooth_overrides.rs` resolves the
            # name against the data headers and wraps the inner basis in the
            # `SmoothBasisSpec::ByVariable` envelope. (Raw per-row `by` arrays
            # are the contract of the primitive numpy API, not this path; they
            # are rejected with a pointer in `_fit_request.smooth_documents`.)
            out["by"] = str(self.by)
        return out


@dataclass(slots=True)
class Duchon(Smooth):
    """Structural amplitude/slope/curvature smoother on a cubic (r³)
    polyharmonic radial basis. Works at any d ≥ 1.

    This is **not** the classical Duchon native seminorm. The design is the
    cubic (r³) polyharmonic radial basis on the supplied centers, and the
    penalty is *structural*: three separately REML-tuned penalties act on the
    fitted function — its amplitude (deviation from the mean), its slope, and
    its curvature — each with its own smoothing parameter ``λ``. Only the
    **global mean** is left free (unpenalized); the polynomial nullspace order
    selected by ``m`` (below) is what stays exempt from the slope/curvature
    operators. Penalizing amplitude, slope, and curvature independently lets
    REML decide, from the data, how much of each structure to keep, rather
    than collapsing them into a single native-seminorm ``λ``.

    Special cases (intuition only — the penalty here is structural, not the
    native seminorm):

    * m=2, d=1 — behaves like a natural cubic smoothing spline.
    * m=2, d=2 — thin-plate-like cubic surface.
    * m=2, d ≥ 3 — generalized thin-plate-like cubic smoother.

    Parameters
    ----------
    centers : array-like of shape ``(K, d)`` — control points in ℝ^d.
        ``d`` is inferred from ``centers.shape[1]``. For 1D smooths,
        a shape ``(K,)`` 1D array is auto-promoted to ``(K, 1)``.
    m : int, default 2. Spline ORDER — selects the polynomial nullspace the
        slope/curvature operators leave unpenalized (1 → mean only, 2 → mean +
        linear, k → degree k-1). It is the nullspace order, **not** the spectral
        power ``s``.
    length_scale : optional positive float. ``None`` selects the
        scale-free pure Duchon spectrum ``‖w‖^(2(p+s))``. A positive
        value enables the hybrid spectrum
        ``‖w‖^(2p) · (κ² + ‖w‖²)^s`` with ``κ = 1/length_scale``,
        which is closer to a Matérn for finite kernels at high d. The value
        is used exactly as given (pinned, never re-learned); in a formula,
        ``duchon(..., length_scale=auto)`` asks REML to learn it instead.
        Honored on both the formula API and the primitive numpy API
        (``gamfit.basis.duchon_basis`` / ``gamfit.basis.duchon_function_norm_penalty``);
        the hybrid kernel keeps the polynomial nullspace order **linear in
        d**, letting the same smooth scale cleanly to d=8, 16, 32, 64
        without ratcheting the nullspace to absorb the Wendland CPD
        constraint ``2s < d``.
    periodic_per_axis : optional sequence of bool of length d. Each
        axis can be periodic independently (cylinder = d=2 with
        ``(True, False)``, torus = d=2 with ``(True, True)``). The d=1
        case uses the Bernoulli-Green builder; d ≥ 2 routes through the
        mixed-periodicity radial polyharmonic kernel on cylinder/torus
        chord distance. Per-axis periods are auto-derived from the
        ``centers``' span along each periodic axis.
    """

    centers: Any = None
    m: int = 2
    length_scale: float | None = None
    periodic_per_axis: Sequence[bool] | None = None

    @property
    def intrinsic_dim(self) -> int:
        return 1 if self._auto_centers() else _rows(self.centers).shape[1]

    @property
    def basis_size(self) -> int:
        return len(self._centers())

    def _auto_centers(self) -> bool:
        return self.centers is None or isinstance(self.centers, int)

    def _centers(self, place: Callable[[], Any] | None = None) -> np.ndarray:
        if self._auto_centers():
            return self._from_first_points(self.centers, place)
        return _rows(self.centers)

    def _place(self, points: Any) -> None:
        self._centers(
            lambda: rust_module().resolve_basis_locations_1d(
                to_numpy(points)[:, 0].copy(), "duchon", self.centers
            )[0][:, None]
        )

    def _derivative(self, points: np.ndarray, order: int) -> np.ndarray:
        # The plain ``duchon_basis`` mixes its columns by the rows it is given, so it is not
        # one basis for all points. The design that comes with the derivatives is.
        return rust_module().duchon_basis_with_jets(
            points, self._centers(), m=self.m, periodic_per_axis=self.periodic_per_axis,
            length_scale=self.length_scale,
        )[order]

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(Duchon, self).to_rust_descriptor()
        if self.centers is not None:
            if isinstance(self.centers, int):
                out["n_centers"] = int(self.centers)
            else:
                out["centers"] = _array_to_list(self.centers)
        out["m"] = int(self.m)
        if self.length_scale is not None:
            out["length_scale"] = float(self.length_scale)
        if self.periodic_per_axis is not None:
            out["periodic_per_axis"] = [bool(b) for b in self.periodic_per_axis]
        return out


@dataclass(slots=True)
class BSpline(Smooth):
    """1D B-spline with exact integrated derivative roughness.

    ``knots`` is ``None``, an ``int`` or an explicit knot array, and the
    integer has ONE meaning everywhere the descriptor is consumed:
    ``knots=K`` asks for ``K`` interior knots, so an open basis of degree
    ``d`` spans ``K + d + 1`` functions and a periodic one has ``K + d + 1``
    cyclic controls — the reading the formula DSL gives ``s(x, knots=K)`` /
    ``cyclic(x, knots=K)`` and :func:`gamfit.basis.bspline_basis` gives its
    ``knots=K``. ``None`` auto-derives: direct evaluation places ``10``
    quantile interior knots from the evaluated points, while the tabular fit
    path lets the Rust engine choose the count from the fitted column
    (``clamp(unique/4, 4..8)``). An explicit array is used verbatim — a
    clamped open knot vector, or for ``periodic=True`` the uniform
    ``K + 1``-point grid ``[origin, origin + period]`` whose intervals are the
    ``K`` cyclic controls.

    For multi-dimensional inputs with DIFFERENT axis units (space × time
    being the canonical example), use :class:`TensorBSpline` instead.
    For multi-dimensional inputs with the SAME axis units (a continuous
    coordinate field), use :class:`Duchon` (isotropic radial kernel).
    """

    knots: Any = None                    # None | int (interior knots) | (K,) array
    degree: int = 3
    penalty_order: int = 2
    periodic: bool = False

    @property
    def intrinsic_dim(self) -> int:
        return 1

    @property
    def basis_size(self) -> int:
        knots, degree = self._chart()
        return len(knots) - 1 if self.periodic else len(knots) - degree - 1

    def _chart(self, place: Callable[[], Any] | None = None) -> tuple[np.ndarray, int]:
        """The knots and the degree, which is lowered when few points place the knots."""
        if self.knots is None or isinstance(self.knots, int):
            return self._from_first_points((self.knots, self.degree, self.periodic), place)
        return to_numpy(self.knots), self.degree

    def _place(self, points: Any) -> None:
        self._chart(
            lambda: rust_module().resolve_basis_locations_1d(
                to_numpy(points)[:, 0].copy(), "bspline", self.knots, self.degree, self.periodic
            )[:2]
        )

    def _derivative(self, points: np.ndarray, order: int) -> np.ndarray:
        return _spline(points, *self._chart(), self.periodic, order)

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(BSpline, self).to_rust_descriptor()
        if self.knots is not None:
            if isinstance(self.knots, int):
                out["n_knots"] = self.knots
            else:
                out["knots"] = _array_to_list(self.knots)
        out["degree"] = int(self.degree)
        out["penalty_order"] = int(self.penalty_order)
        if self.periodic:
            out["periodic"] = True
        return out


@dataclass(slots=True)
class TensorBSpline(Smooth):
    """Tensor-product B-spline (mgcv ``te()`` style).

    Use when axes have different units / scales (e.g. space × time, age ×
    treatment) and isotropic radial kernels are inappropriate. Each
    marginal is a 1D :class:`BSpline`; the joint smooth is their tensor
    product with one λ per marginal selected jointly by REML.
    """

    marginals: list[BSpline] = field(default_factory=list)

    @property
    def intrinsic_dim(self) -> int:
        return len(self.marginals)

    @property
    def basis_size(self) -> int:
        return math.prod(margin.basis_size for margin in self.marginals)

    def _place(self, points: Any) -> None:
        for axis, margin in enumerate(self.marginals):
            margin._place(points[:, axis : axis + 1])

    def _derivative(self, points: np.ndarray, order: int) -> np.ndarray:
        rows, d = points.shape
        margins = [
            [
                margin._derivative(points[:, axis : axis + 1], k).reshape(rows, -1)
                for k in range(order + 1)
            ]
            for axis, margin in enumerate(self.marginals)
        ]
        parts = [
            reduce(
                lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(rows, -1),
                (margins[axis][along.count(axis)] for axis in range(d)),
            )
            for along in product(range(d), repeat=order)
        ]
        return np.stack(parts, axis=-1).reshape(rows, -1, *(d,) * order)

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(TensorBSpline, self).to_rust_descriptor()
        out["marginals"] = [m.to_rust_descriptor() for m in self.marginals]
        return out


@dataclass(slots=True)
class Matern(Smooth):
    """Matérn covariance kernel basis. Multi-d. Optional axis anisotropy.

    As with :class:`Duchon`, the Matérn covariance Gram matrix is the
    REML-compatible penalty by Duchon's kernel-Gram identity.

    Parameters
    ----------
    centers : array-like ``(K, d)``.
    nu : smoothness order. Standard values are 0.5 (= exponential),
        1.5 (continuously differentiable once), 2.5 (twice).
    length_scale : positive float controlling the global kernel range.
    aniso_log_scales : optional length-d sequence. Per-axis log-scale
        contrasts with sum constraint Σ η_a = 0, implementing geometric
        anisotropy ``Λ = κ·diag(exp η)``. ``None`` uses isotropic.
    """

    centers: Any = None
    nu: float = 1.5
    length_scale: float = 1.0
    aniso_log_scales: Sequence[float] | None = None

    @property
    def intrinsic_dim(self) -> int:
        return self._centers().shape[1]

    @property
    def basis_size(self) -> int:
        return len(self._centers())

    def _centers(self) -> np.ndarray:
        if self.centers is None or isinstance(self.centers, int):
            raise ValueError("a Matern basis outside a fit needs explicit centers")
        return _rows(self.centers)

    def _derivative(self, points: np.ndarray, order: int) -> np.ndarray:
        rust = rust_module()
        function = (
            rust.matern_basis,
            rust.matern_input_location_first_jet,
            rust.matern_input_location_hessian,
        )[order]
        scales = self.aniso_log_scales
        return function(points, self._centers(), self.length_scale, str(Fraction(self.nu)), scales)

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(Matern, self).to_rust_descriptor()
        if self.centers is not None:
            if isinstance(self.centers, int):
                out["n_centers"] = int(self.centers)
            else:
                out["centers"] = _array_to_list(self.centers)
        out["nu"] = float(self.nu)
        out["length_scale"] = float(self.length_scale)
        if self.aniso_log_scales is not None:
            out["aniso_log_scales"] = [float(v) for v in self.aniso_log_scales]
        return out


@dataclass(slots=True)
class MeasureJet(Smooth):
    """Measure-jet spline (formula head ``mjs(x0, …, xd)``). Multi-d.

    Penalizes the multiscale local-jet-residual energy of the empirical
    measure: at every scale the fitted function is compared against its best
    local affine jet under the data's own sampling measure, so the smoother
    learns the geometry from data concentrated near an unknown
    low-dimensional (possibly stratified) set — centers as quadrature nodes,
    masses as μ-weights, local jet residuals as the roughness carrier, with
    no graph, mesh, or neighbor-set inside the statistical object. Every
    option is auto-derived from the data when omitted; set a field only to
    pin it or explicitly opt into an outer coordinate. The default uses one
    fused penalty at Duchon-class cost and REML-selects the representer
    range (a basis coordinate, like the Matérn ``kappa``); per-scale
    multiscale penalties are an explicit opt-in.

    Parameters
    ----------
    centers : optional array-like ``(K, d)`` with ``K ≥ 3`` — explicit
        center coordinates (quadrature nodes of the empirical measure).
        Routes through ``CenterStrategy::UserProvided``.
    n_centers : optional int ``≥ 3`` — number of farthest-point-sampled
        centers when ``centers`` is omitted.
    s : optional float in ``(0, 2)`` — continuous smoothness order of the
        affine-jet energy.
    alpha : optional finite float — density-normalization exponent (outer
        weight ``q^(1−2α)``).
    scales : optional int — number of scale nodes in the multiscale band.
    length_scale : optional positive float — representer (Gaussian RBF)
        range. Supplying it PINS the range: an explicit value is read as a
        request, not as a starting guess, so it also switches
        ``learn_length_scale`` off unless you pass that explicitly too.
    learn_length_scale : optional bool — REML-select the representer range.
        ``None`` defers to the engine default, which is on (and off when
        ``length_scale`` is pinned). The range decides which subspace the
        representers span, and a smoothing parameter can only shrink inside
        a span, never move one — so freezing it is an error no ``lambda``
        can repair (#2761 measured 13.4x held-out RMSE from a frozen range
        on a 1-D curve in 3-D). Pass ``False`` to drop the design-moving
        outer coordinate.
    double_penalty : optional bool — add the ridge-like shrinkage penalty
        alongside the jet-energy penalty. ``None`` defers to the engine
        default (on); pass ``False`` to disable it explicitly.
    """

    centers: Any = None
    n_centers: int | None = None
    s: float | None = None
    alpha: float | None = None
    scales: int | None = None
    length_scale: float | None = None
    learn_length_scale: bool | None = None

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(MeasureJet, self).to_rust_descriptor()
        if self.centers is not None:
            out["centers"] = _array_to_list(self.centers)
        if self.n_centers is not None:
            out["n_centers"] = int(self.n_centers)
        if self.s is not None:
            out["s"] = float(self.s)
        if self.alpha is not None:
            out["alpha"] = float(self.alpha)
        if self.scales is not None:
            out["scales"] = int(self.scales)
        if self.length_scale is not None:
            out["length_scale"] = float(self.length_scale)
        if self.learn_length_scale is not None:
            out["learn_length_scale"] = bool(self.learn_length_scale)
        # ``double_penalty`` is emitted by the base ``Smooth.to_rust_descriptor``
        # with the same ``is not None`` guard, preserving MeasureJet's tri-state
        # semantics (None => defer to engine => no key emitted).
        return out


@dataclass(slots=True)
class Pca(Smooth):
    """Precomputed-PCA linear feature projection as a first-class smooth.

    A common pattern is to manually do
    ``from _pca_basis import load_pc_basis; basis = load_pc_basis(K=64);
    X_proj = X @ basis`` and then fit gamfit on the projected ``(N, K)``
    data. Pca makes that recurring projection a GAM basis. It also captures
    the Schur elimination benefit: when ``D >> K_pca`` (for example
    ``D=7168, K=64``), gamfit projects through the cached ``(D, K_pca)``
    basis once and fits the smaller ``(N, K_pca)`` score design ``Z`` with the
    function-mass penalty ``ZᵀZ / N`` (it prices the fitted function's mean
    square, not the PCA coefficients), rather than materializing a full
    ``(N, D)`` smooth and ``(D, D)`` penalty.

    Parameters
    ----------
    K : latent rank. Required by formula use; defaults to the provided
        basis width when ``basis`` is supplied. When both ``K`` and ``basis``
        are given, every evaluation path projects through the FIRST ``K``
        basis columns (``basis[:, :K]``) and ``basis_size`` reports ``K``.
    basis : array-like of shape ``(D, K)``. A fixed precomputed projection
        matrix, e.g. ``_pca_basis.load_pc_basis(K=64)``. Every in-memory fit
        and evaluation path requires it; only the Rust formula path's
        ``lazy_path`` scores replace it.
    lazy_path : optional path to a memmap-able ``.npy`` scores matrix ``(N, K)``.
    centered : if True, subtract the training feature mean before projection.
        The mean is resolved once — from ``mean`` when supplied, otherwise
        from the rows of the FIRST evaluation (the fit/transform contract,
        like auto-resolved B-spline knots) — and cached on ``mean`` so every
        later prediction applies the same fixed affine map. Deriving the mean
        from each evaluation batch would make one row's projection depend on
        unrelated rows in the same call.
    mean : optional array-like of shape ``(D,)``. Explicit training feature
        mean for ``centered=True``; auto-resolved and cached on first
        evaluation when omitted.
    """

    K: int | None = None
    basis: Any | None = None
    lazy_path: Path | None = None
    chunk_size: int = 4096
    centered: bool = True
    mean: Any | None = None
    double_penalty: bool | None = field(default=False, kw_only=True)

    @property
    def intrinsic_dim(self) -> int:
        return len(self._projection())

    @property
    def basis_size(self) -> int:
        return self._projection().shape[1]

    def _projection(self) -> np.ndarray:
        """The first ``K`` columns of ``basis``."""
        if self.basis is None:
            raise ValueError("a Pca basis outside a fit needs its projection matrix, basis=")
        basis = _rows(self.basis)
        if self.K is not None and not 1 <= self.K <= basis.shape[1]:
            raise ValueError(f"K={self.K} must be between 1 and the {basis.shape[1]} columns of basis")
        return basis[:, : self.K]

    def _mean(self, place: Callable[[], Any] | None = None) -> np.ndarray | float:
        if not self.centered:
            return 0.0
        return self._from_first_points("mean", place) if self.mean is None else to_numpy(self.mean)

    def _place(self, points: Any) -> None:
        self._mean(lambda: to_numpy(points).mean(axis=0))

    def _derivative(self, points: np.ndarray, order: int) -> np.ndarray:
        projection = self._projection()
        if order == 0:
            return (points - self._mean()) @ projection
        if order == 1:
            return np.tile(projection.T, (len(points), 1, 1))
        d, size = projection.shape
        return np.zeros((len(points), size, d, d))

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(Pca, self).to_rust_descriptor()
        if self.K is not None:
            out["K"] = int(self.K)
        if self.basis is not None:
            out["basis"] = _array_to_list(self.basis)
        if self.lazy_path is not None:
            out["lazy_path"] = str(self.lazy_path)
        out["chunk_size"] = int(self.chunk_size)
        out["centered"] = bool(self.centered)
        return out


@dataclass(slots=True)
class Sphere(Smooth):
    """Spherical-harmonic basis on the unit sphere S².

    Input is expected to be ``(N, 2)`` (latitude, longitude) — degrees by
    default, radians when ``radians=True``.

    Parameters
    ----------
    n_centers : number of basis centers when using ``kernel="sobolev"``
        (Wahba reproducing kernel). For ``kernel="harmonic"`` (eigen
        basis) this is the truncation degree.
    penalty_order : roughness penalty order m ∈ {1, 2, 3, 4}.
        ``m=2`` is the canonical TPS-on-sphere analogue (curvature).
    kernel : one of ``"sobolev"`` (default), ``"harmonic"``.
    radians : default ``False`` (degrees, Earth/data-frame convention).
    centers : optional explicit ``(K, 2)`` center array (lat, lon) in the
        same angular convention as ``radians``, for the Wahba kernels. When
        provided, ``n_centers`` is ignored and ``K = centers.shape[0]`` drives
        the basis size. Refused with ``kernel="harmonic"``, which has no
        centers.

    Notes
    -----
    Centers are a property of the basis, not of the evaluation set. If the
    user does not supply explicit ``centers``, the descriptor resolves
    centers once, on first evaluation, by farthest-point sampling (Rust) from
    those rows. When they hold fewer than ``n_centers`` distinct directions,
    every distinct direction is kept and the set is completed to
    ``n_centers`` with Fibonacci-lattice candidates chosen farthest-point from
    it. The resolved centers are cached and reused for every later
    evaluation, at any row count.

    """

    n_centers: int = 50
    penalty_order: int = 2
    kernel: str = "sobolev"
    radians: bool = False
    centers: Any = None

    @property
    def intrinsic_dim(self) -> int:
        return 2

    @property
    def basis_size(self) -> int:
        given = self._given_centers()
        size = self.n_centers if given is None else len(given)
        return rust_module().sphere_basis_size(size, self.kernel)

    def _given_centers(self) -> np.ndarray | None:
        if self.centers is None:
            return None
        if self.kernel == "harmonic":
            raise ValueError('kernel="harmonic" has no centers; drop them or use "sobolev"')
        return _rows(self.centers)

    def _centers(self, place: Callable[[], Any] | None = None) -> np.ndarray | None:
        """The centers, or ``None`` for the harmonics, which have none."""
        given = self._given_centers()
        if given is not None or self.kernel == "harmonic":
            return given
        return self._from_first_points((self.n_centers, self.radians), place)

    def _place(self, points: Any) -> None:
        self._centers(
            lambda: rust_module().sphere_select_farthest_point_centers(
                to_numpy(points), self.n_centers, self.radians
            )
        )

    def _derivative(self, points: np.ndarray, order: int) -> np.ndarray:
        rust, centers = rust_module(), self._centers()
        settings = (self.penalty_order, self.kernel, self.radians)
        if order == 2:
            return rust.sphere_basis_hessian(points, self.n_centers, centers, *settings)
        if centers is None:
            if order == 1:
                return rust.sphere_basis_jet(points, self.n_centers, *settings)
            return rust.sphere_basis(points, self.n_centers, *settings)[0]
        if order == 1:
            return rust.sphere_basis_jet_with_centers(points, centers, *settings)
        return rust.sphere_basis_with_centers(points, centers, *settings)[0]

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(Sphere, self).to_rust_descriptor()
        out["n_centers"] = int(self.n_centers)
        out["penalty_order"] = int(self.penalty_order)
        out["kernel"] = str(self.kernel)
        out["radians"] = bool(self.radians)
        if self.centers is not None:
            out["centers"] = _array_to_list(self.centers)
        return out


@dataclass(slots=True)
class PeriodicSplineCurve(Smooth):
    """Closed parametric curve in R^d, periodic in the parameter t ∈ [0, 1].

    Use case: directly fit closed loops in a high-D space (e.g., a color
    loop in a language model's residual stream). The fit returns
    coefficients of shape (K, d) describing the curve's basis representation.

    Parameters
    ----------
    n_knots : number of basis knots along the periodic parameter.
    degree : B-spline degree (default 3 = cubic).
    output_dim : d, the dimension of the ambient space the curve lives in.
    """

    n_knots: int = 20
    degree: int = 3
    output_dim: int = 1
    penalty_order: int = 2

    @property
    def intrinsic_dim(self) -> int:
        return 1

    @property
    def basis_size(self) -> int:
        return int(self.n_knots)

    def _derivative(self, points: np.ndarray, order: int) -> np.ndarray:
        return _spline(points, np.linspace(0.0, 1.0, self.n_knots + 1), self.degree, True, order)

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(PeriodicSplineCurve, self).to_rust_descriptor()
        out["n_knots"] = int(self.n_knots)
        out["degree"] = int(self.degree)
        out["output_dim"] = int(self.output_dim)
        out["penalty_order"] = int(self.penalty_order)
        return out


@dataclass(slots=True)
class LatentCoord:
    """Per-row latent coordinates ``t ∈ ℝ^{N × d}`` as a first-class parameter.

    See ``src/terms/latent_coord.rs`` for the Rust side.

    The familiar GAM picture is

    .. code-block::

        y = Φ(x) · β + ε,   penalty(β; ρ),   x observed.

    ``LatentCoord`` promotes one of the covariates ``x`` from *observed* to
    *latent*: ``t`` is estimated per row alongside the spline coefficients
    ``β`` and the smoothing parameters ``ρ``. Mechanically this is the same
    problem the kernel-shape ``ψ`` (log-anisotropy) machinery already solves:
    both move the design matrix Φ and reuse the IFT-warm-started outer optimizer,
    except differentiating with respect to the *first* argument of the
    radial kernel rather than its scale.

    Use cases: GP-LVM, principal manifolds, identifiable nonlinear ICA via
    iVAE-style auxiliary priors, intrinsic-dimension discovery via ARD.

    Gauge fixing — required to keep the inner Hessian full-rank
    ----------------------------------------------------------------

    The bare data-fit ``½ ‖y − Φ(t) β‖²`` is invariant under any
    diffeomorphism ``t ↦ φ(t)`` (any reparameterization can be absorbed
    into a re-fit of β). This makes the inner Hessian *rank-deficient*
    along the gauge orbit and IFT breaks. Supply ``aux_prior`` or pair this
    block with an :class:`gamfit.penalties.IsometryPenalty` before fitting. ARD via
    ``dim_selection=True`` is useful for pruning axes after the gauge is
    pinned, but it is rotation-symmetric and is not itself a gauge fix.

    Parameters
    ----------
    n : int
        Number of rows ``N``. Must match the response array's row count.
    d : int
        Latent dimensionality. For ``dim_selection=True`` this is the
        ``d_max`` budget — REML will drive unused axes' precision to ∞.
    init : ``"pca"`` | ``"random"`` | array-like ``(N, d)``
        Initial values for ``t``. ``"pca"`` (default) PCA-projects the
        response down to ``d`` and centers; ``"random"`` draws uniform
        values in ``[0, 1)``; an explicit array overrides both.
    aux_prior : dict, optional
        iVAE-style identifiability fix. Keys:

        * ``u``: array-like ``(N, p)``, auxiliary covariate
          (e.g. environment label, observed RGB, …).
        * ``family``: ``"ridge"`` (default) or ``"linear"`` — choice of
          internal conditional-mean estimator ``ĥ(u)``.
        * ``strength``: ``"auto"`` (default) or a positive float, the
          penalty weight ``μ`` in ``R_id = ½ μ ‖t − ĥ(u)‖²``. ``"auto"``
          lets REML choose it as one extra outer ``ρ``-axis.

        This is the principled identifiability fix (Khemakhem et al. 2020)
        when the marginal likelihood includes the log-``μ`` normalizer,
        ``ĥ`` is at least C¹, and the conditional precision is positive
        definite on the subspace anchored by ``u``.
    dim_selection : bool, default False
        Enable ARD on each latent axis. One ridge penalty per axis with
        its own log-precision; REML drives unused axes' precision to ∞.
        Combines cleanly with ``aux_prior`` or ``IsometryPenalty``: the
        gauge fix pins which axes are interpretable, ARD prunes which axes
        are needed. ARD alone does not identify a coordinate system.
    manifold : str | dict, default ``"auto"``
        Per-row update manifold. ``"auto"`` infers from the consuming basis:
        periodic/cyclic smooths use ``"circle"``, spherical smooths use
        ``"sphere"``, tensor periodic margins form a torus/cylinder product,
        and ordinary Duchon/Matérn/TPS smooths stay Euclidean. Explicit
        values include ``"euclidean"``, ``"circle"``, ``"sphere"``,
        ``"torus"``, ``"cylinder"``, or ``{"type": "interval", "lo": ...,
        "hi": ...}``.
    retraction : str | dict | list, default ``"euclidean"``
        Per-row latent update retraction. Values are passed to the Rust
        workflow as strings such as ``"euclidean"``, ``"circle"``, or
        ``"sphere"``, or as products like ``{"type": "product", "parts": [...]}``.

    Examples
    --------
    >>> import gamfit
    >>> t = gamfit.smooth.LatentCoord(
    ...     n=N, d=4, init="pca",
    ...     aux_prior={"u": rgb, "family": "ridge", "strength": "auto"},
    ... )
    """

    n: int
    d: int
    init: Any = "pca"
    aux_prior: Mapping[str, Any] | None = None
    dim_selection: bool = False
    manifold: Any = "auto"
    retraction: Any = "euclidean"
    name: str | None = None


@dataclass(slots=True)
class Categorical(Smooth):
    """Sum-to-zero contrast for a categorical predictor.

    A "smooth" only in the gamfit-as-engine sense — really a random
    effect whose ridge prices its sum-to-zero level effects, every level
    alike. It carries no constant. Included here so additive fits can mix
    continuous smooths and categorical factors in one call.
    """

    levels: Any = None                   # (N,) integer level codes
    n_levels: int = 0

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(Categorical, self).to_rust_descriptor()
        if self.levels is not None:
            out["levels"] = _array_to_list(self.levels)
        out["n_levels"] = int(self.n_levels)
        return out


__all__ = [
    "Smooth",
    "Duchon",
    "BSpline",
    "TensorBSpline",
    "Matern",
    "MeasureJet",
    "Pca",
    "Sphere",
    "Categorical",
    "LatentCoord",
    "PeriodicSplineCurve",
]

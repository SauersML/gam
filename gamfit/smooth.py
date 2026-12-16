"""Smooth-term specs — universal across the formula path and the torch path.

A ``Smooth`` describes the *kind* of smooth a user wants (Duchon m-spline,
B-spline, Matérn covariance, spherical-harmonic, etc.) plus its
hyperparameters (centers / knots / order / periodicity / gating). Both the
tabular ``gamfit.fit(data, smooths=...)`` path and the torch
``gamfit.torch.fit(points, response, smooths=...)`` path consume the same
specs, route them through the same Rust engine, and return the same
mathematical fit. Penalty matrices and REML mechanics are an implementation
detail the user never sees.

These dataclasses have no torch dependency — ``centers``, ``knots`` etc.
are typed as ``Any`` and accept array-likes (numpy ndarray or torch tensor).
Dispatch layers do the appropriate conversion.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, Sequence

from ._basis_protocol import BasisDescriptor as _BasisDescriptor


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
    """Coerce an array-like to a plain nested list of floats.

    The Rust bridge accepts JSON-able ``Vec<Vec<f64>>`` for 2-D center
    matrices and ``Vec<f64>`` for 1-D knot vectors. Anything that does not
    look numeric round-trips as-is so downstream serialization can reject it
    with a precise error.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_array_to_list(v) for v in value]
    import numpy as np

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


@dataclass(slots=True)
class Smooth(_BasisDescriptor):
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

    name: str | None = None
    by: Any | None = None
    double_penalty: bool | None = None
    shape_constraint: ShapeConstraintSpec | None = None
    _gamfit_topology_dim: int | None = field(default=None, init=False, repr=False)
    _gamfit_tensor_k: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _gamfit_tensor_periods: tuple[str | None, str | None] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _gamfit_tensor_identifiability: str = field(
        default="sum_tozero",
        init=False,
        repr=False,
    )

    # ------------------------------------------------------------------
    # Callable-basis protocol is inherited from
    # :class:`gamfit._basis_protocol.BasisDescriptor`. Concrete subclasses
    # override at least :meth:`_evaluate_torch` plus :attr:`intrinsic_dim` /
    # :attr:`basis_size`.
    # ------------------------------------------------------------------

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
        """``d`` inferred from :attr:`centers`. Falls back to 1 when None."""
        if self.centers is None or isinstance(self.centers, int):
            return 1
        import numpy as np

        arr = np.asarray(self.centers)
        if arr.ndim == 1:
            return 1
        if arr.ndim == 2:
            return int(arr.shape[1])
        raise ValueError(
            f"Duchon.centers must be 1D or 2D; got {arr.ndim}D"
        )

    @property
    def basis_size(self) -> int:
        """``K`` (the number of centers)."""
        if self.centers is None:
            raise ValueError(
                "Duchon.basis_size: centers=None takes the formula default center count, "
                "which depends on the data; pass an int or explicit centers to fix K"
            )
        if isinstance(self.centers, int):
            return int(self.centers)
        import numpy as np

        return int(np.asarray(self.centers).shape[0])

    def _evaluate_torch(self, coords: Any) -> Any:
        from ._basis_eval import duchon_evaluate
        return duchon_evaluate(self, coords)

    def _evaluate_numpy(self, coords: Any) -> Any:
        from ._basis_eval import duchon_evaluate_numpy
        return duchon_evaluate_numpy(self, coords)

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

    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset({"torch", "numpy", "jax"})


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

    The first ``.evaluate(x)`` resolves ``None`` / ``int`` knots from ``x`` and
    caches the resolved array (and the auto-shrunk effective degree) on the
    spec so every backend evaluates the same chart and :attr:`basis_size` is
    static. That cache is an evaluation artifact: :meth:`to_rust_descriptor`
    still serializes the knot request the descriptor was built with, so
    fitting a descriptor builds the same model whether or not it was
    evaluated first.

    For multi-dimensional inputs with DIFFERENT axis units (space × time
    being the canonical example), use :class:`TensorBSpline` instead.
    For multi-dimensional inputs with the SAME axis units (a continuous
    coordinate field), use :class:`Duchon` (isotropic radial kernel).
    Streaming row-chunked evaluation activates automatically when the
    would-be dense basis buffer exceeds ~1 GiB; no opt-in is required.
    """

    knots: Any = None                    # None | int (interior knots) | (K,) array
    degree: int = 3
    penalty_order: int = 2
    periodic: bool = False
    # Evaluation cache bookkeeping (see ``_basis_eval._ensure_bspline_knots``):
    # the ``(knots, degree)`` request that was resolved, and the resolved array
    # that replaced it on ``knots``. ``None`` until the first evaluate().
    _gamfit_knot_request: tuple[Any, int] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _gamfit_resolved_knots: Any = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def intrinsic_dim(self) -> int:
        return 1

    @property
    def basis_size(self) -> int:
        from ._basis_eval import bspline_basis_size
        return bspline_basis_size(self)

    def _evaluate_torch(self, coords: Any) -> Any:
        from ._basis_eval import bspline_evaluate
        return bspline_evaluate(self, coords)

    def _evaluate_numpy(self, coords: Any) -> Any:
        from ._basis_eval import bspline_evaluate_numpy
        return bspline_evaluate_numpy(self, coords)

    def _fit_knot_request(self) -> tuple[Any, int]:
        """The ``(knots, degree)`` a fit should build from.

        ``.evaluate(x)`` caches the knot vector it resolved from ``x`` onto
        ``knots`` (and the auto-shrunk degree onto ``degree``) so later
        evaluations share one chart. A fit must not inherit that cache: the
        knots were placed from whatever ``x`` happened to be evaluated first,
        an open vector cannot promote to a periodic basis, and the shrunk
        degree is a property of the evaluation sample. So while ``knots``
        still IS the cached array, serialize the original request; once the
        caller has replaced it with something of their own, honour that.
        """
        request = self._gamfit_knot_request
        if request is not None and self.knots is self._gamfit_resolved_knots:
            return request
        return self.knots, int(self.degree)

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(BSpline, self).to_rust_descriptor()
        knots, degree = self._fit_knot_request()
        if knots is not None:
            if isinstance(knots, int):
                out["n_knots"] = int(knots)
            else:
                out["knots"] = _array_to_list(knots)
        out["degree"] = int(degree)
        out["penalty_order"] = int(self.penalty_order)
        if self.periodic:
            out["periodic"] = True
        return out

    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset({"torch", "numpy", "jax"})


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
        from ._basis_eval import bspline_basis_size
        total = 1
        for marg in self.marginals:
            total *= bspline_basis_size(marg)
        return int(total)

    def _evaluate_torch(self, coords: Any) -> Any:
        from ._basis_eval import tensor_bspline_evaluate
        return tensor_bspline_evaluate(self, coords)

    def _evaluate_numpy(self, coords: Any) -> Any:
        from ._basis_eval import tensor_bspline_evaluate_numpy
        return tensor_bspline_evaluate_numpy(self, coords)

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(TensorBSpline, self).to_rust_descriptor()
        out["marginals"] = [m.to_rust_descriptor() for m in self.marginals]
        return out

    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset({"torch", "numpy", "jax"})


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

    Notes
    -----
    Streaming row-chunked evaluation activates automatically when the
    would-be dense basis buffer exceeds ~1 GiB; no opt-in is required.
    """

    centers: Any = None
    nu: float = 1.5
    length_scale: float = 1.0
    aniso_log_scales: Sequence[float] | None = None

    @property
    def intrinsic_dim(self) -> int:
        if self.centers is None:
            raise ValueError("Matern.intrinsic_dim: centers must be provided")
        import numpy as np

        arr = np.asarray(self.centers)
        if arr.ndim == 1:
            return 1
        if arr.ndim == 2:
            return int(arr.shape[1])
        raise ValueError(f"Matern.centers must be 1D or 2D; got {arr.ndim}D")

    @property
    def basis_size(self) -> int:
        if self.centers is None:
            raise ValueError("Matern.basis_size: centers must be provided")
        import numpy as np

        return int(np.asarray(self.centers).shape[0])

    def _evaluate_torch(self, coords: Any) -> Any:
        from ._basis_eval import matern_evaluate
        return matern_evaluate(self, coords)

    def _evaluate_numpy(self, coords: Any) -> Any:
        from ._basis_eval import matern_evaluate_numpy
        return matern_evaluate_numpy(self, coords)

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

    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset({"torch", "numpy", "jax"})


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
    double_penalty: bool | None = None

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

    # MeasureJet is a formula-path smooth consumed by the Rust core (the
    # ``mjs(...)`` head plus the ``smooths=`` override bridge); it has no
    # Python-side basis evaluator. The empty set is the honest contract:
    # there are no `_evaluate_<backend>` paths to advertise.
    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset()


@dataclass(init=False, slots=True)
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

    def __init__(
        self,
        K: int | None = None,
        basis: Any | None = None,
        lazy_path: Path | None = None,
        chunk_size: int = 4096,
        centered: bool = True,
        mean: Any | None = None,
        name: str | None = None,
        by: Any | None = None,
        double_penalty: bool = False,
        shape_constraint: ShapeConstraintSpec | None = None,
    ) -> None:
        self.name = name
        self.by = by
        self.double_penalty = double_penalty
        self.shape_constraint = shape_constraint
        self.K = K
        self.basis = basis
        self.lazy_path = None if lazy_path is None else Path(lazy_path)
        self.chunk_size = int(chunk_size)
        self.centered = centered
        self.mean = mean

    @property
    def intrinsic_dim(self) -> int:
        if self.basis is None:
            raise ValueError("Pca.intrinsic_dim: basis must be provided")
        import numpy as np

        return int(np.asarray(self.basis).shape[0])

    @property
    def basis_size(self) -> int:
        if self.basis is not None:
            from ._basis_eval import pca_basis_matrix

            # The projection every evaluator applies is basis[:, :K]; the
            # advertised size must be the width of that same matrix.
            return int(pca_basis_matrix(self).shape[1])
        if self.K is None:
            raise ValueError("Pca.basis_size: K or basis must be provided")
        return int(self.K)

    def _evaluate_torch(self, coords: Any) -> Any:
        from ._basis_eval import pca_evaluate
        return pca_evaluate(self, coords)

    def _evaluate_numpy(self, coords: Any) -> Any:
        from ._basis_eval import pca_evaluate_numpy
        return pca_evaluate_numpy(self, coords)

    def hessian(self, *coords: Any) -> Any:
        """Per-row Hessian ``(B, M, d, d)``: identically zero.

        ``Φ(x) = (x − μ) · basis`` is affine in ``x``, so every second derivative
        is exactly zero. Autograd of the constant first derivative has no graph
        to differentiate, so the closed form is returned directly.
        """
        from ._basis_protocol import _stack_coords_torch, _torch

        torch = _torch()
        if len(coords) != self.intrinsic_dim:
            raise ValueError(
                f"Pca.hessian expected {self.intrinsic_dim} coordinate argument(s), "
                f"got {len(coords)}"
            )
        stacked = _stack_coords_torch(coords)
        d = self.intrinsic_dim
        return torch.zeros(
            (int(stacked.shape[0]), int(self.basis_size), d, d),
            dtype=stacked.dtype,
            device=stacked.device,
        )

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

    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset({"torch", "numpy", "jax"})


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

    Streaming row-chunked evaluation activates automatically when the
    would-be dense basis buffer exceeds ~1 GiB; no opt-in is required.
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
        """Column count of :meth:`evaluate`, read from the Rust builder's width
        rule without evaluating the basis.

        ``kernel='sobolev'`` keeps one column per center and
        ``kernel='harmonic'`` spans the ``L * (L + 2)`` harmonics of degrees
        ``1..=L`` with ``L = n_centers``. A descriptor the builder refuses (a
        degree past the harmonic cap, fewer than two centers) raises here.
        """
        from . import _api

        if self._is_harmonic() or self.centers is None:
            width = int(self.n_centers)
        else:
            import numpy as np

            width = int(np.asarray(self.centers, dtype=np.float64).shape[0])
        return int(_api.rust_module().sphere_basis_size(width, str(self.kernel)))

    def _is_harmonic(self) -> bool:
        """Whether this is the center-free truncated spherical-harmonic basis.
        Explicit ``centers`` with ``kernel='harmonic'`` are refused rather than
        silently ignored."""
        harmonic = str(self.kernel).lower() == "harmonic"
        if harmonic and self.centers is not None:
            raise ValueError(
                "Sphere(kernel='harmonic') is a truncated spherical-harmonic basis of "
                "degree n_centers and has no centers; drop `centers` or use "
                "kernel='sobolev'"
            )
        return harmonic

    def _resolve_centers(self, coords: Any) -> Any:
        """Resolve and cache the basis center matrix.

        For ``kernel='harmonic'`` no centers are needed and this returns
        ``None`` (explicit ``centers`` are refused, see
        :meth:`_is_harmonic`). For Wahba kernels the resolution order
        is:

        1. User-supplied ``centers``.
        2. Farthest-point sampling (Rust) from ``coords``, completed from the
           Fibonacci lattice when ``coords`` holds fewer than ``n_centers``
           distinct directions.
        """
        if self._is_harmonic():
            return None

        cached = getattr(self, "_cached_centers", None)
        if cached is not None:
            return cached

        import numpy as np

        if self.centers is not None:
            ctrs = np.ascontiguousarray(
                np.asarray(self.centers, dtype=np.float64)
            )
            if ctrs.ndim != 2 or ctrs.shape[1] != 2:
                raise ValueError(
                    f"Sphere.centers must have shape (K, 2); got {ctrs.shape}"
                )
        else:
            n_centers_i = int(self.n_centers)
            # A torch caller (jacobian/hessian) passes a grad-tracking tensor;
            # center resolution reads its values only.
            if hasattr(coords, "detach"):
                coords = coords.detach().cpu().numpy()
            pts = np.ascontiguousarray(np.asarray(coords, dtype=np.float64))
            from . import _api

            ctrs = np.asarray(
                _api.rust_module().sphere_select_farthest_point_centers(
                    pts, n_centers_i, bool(self.radians),
                ),
                dtype=np.float64,
            )

        object.__setattr__(self, "_cached_centers", ctrs)
        return ctrs

    def _evaluate_numpy(self, coords: Any) -> Any:
        from ._basis_eval import sphere_evaluate_numpy
        return sphere_evaluate_numpy(self, coords)

    def _evaluate_torch(self, coords: Any) -> Any:
        from ._basis_eval import sphere_evaluate
        return sphere_evaluate(self, coords)

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(Sphere, self).to_rust_descriptor()
        out["n_centers"] = int(self.n_centers)
        out["penalty_order"] = int(self.penalty_order)
        out["kernel"] = str(self.kernel)
        out["radians"] = bool(self.radians)
        if self.centers is not None:
            out["centers"] = _array_to_list(self.centers)
        return out

    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset({"torch", "numpy", "jax"})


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

    def _evaluate_torch(self, coords: Any) -> Any:
        # No modulo reduction here: the Rust cyclic kernel wraps every input
        # itself (`wrap_periodic_phase` -> `rem_euclid(period)` in
        # gam_terms::basis::spline_eval_scalar), and it handles the roundoff
        # case `t == period` that a Python `t - floor(t)` can produce.
        from ._basis_eval import _periodic_curve_basis

        return _periodic_curve_basis(coords[:, 0], int(self.n_knots), int(self.degree))

    def _evaluate_numpy(self, coords: Any) -> Any:
        import numpy as np

        from ._basis_eval import periodic_curve_evaluate_numpy

        return periodic_curve_evaluate_numpy(
            self, np.asarray(coords, dtype=np.float64)
        )

    def to_rust_descriptor(self) -> dict[str, Any]:
        out = super(PeriodicSplineCurve, self).to_rust_descriptor()
        out["n_knots"] = int(self.n_knots)
        out["degree"] = int(self.degree)
        out["output_dim"] = int(self.output_dim)
        out["penalty_order"] = int(self.penalty_order)
        return out

    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset({"torch", "numpy", "jax"})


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

    # Categorical is a level-code carrier consumed by formula compilation
    # (it materializes into sum-to-zero contrasts inside the Rust core), not
    # a descriptor with its own basis evaluator. The empty set is the honest
    # contract: there are no `_evaluate_<backend>` paths to advertise.
    SUPPORTED_BACKENDS: ClassVar[frozenset[str]] = frozenset()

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
